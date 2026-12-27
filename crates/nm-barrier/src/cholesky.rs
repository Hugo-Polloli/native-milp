//! Gen 2 Sparse Supernodal Cholesky Normal Equations Engine (`A D A^T`) with:
//! - Automatic dense-column & free-variable splitting into a low-rank Woodbury/Schur complement,
//! - Approximate Minimum Degree (AMD) fill-reducing ordering,
//! - Path-compressing elimination tree + ascending-subtree-size postordering,
//! - Exact symbolic Cholesky factorization + CHOLMOD-style relaxed supernode amalgamation
//!   (configurable explicit-zero budget `amalg_zeros`),
//! - Binary-search-free destination-grouped cache-linear `A_s D_s A_s^T` numeric assembly
//!   (with optional `std::thread::scope` parallel assembly for `m >= 500`),
//! - Supernodal left-looking numerical Cholesky with in-place contiguous AVX-512
//!   `dsyrk_lower` / `dgemm_nn`, blocked regularized diagonal Cholesky, blocked BLAS-3 TRSM,
//!   and optional multi-threaded large-panel dispatch,
//! - Batched 8-RHS AVX-512 Woodbury forward solve (`W = L^{-1} P A_u`) + `H = W^T W + D_u^{-1}`
//!   via `nm_simd::dsyrk_lower` + `cholesky_lower_in_place` (half the triangular solves!),
//! - Dynamic diagonal pivot regularization and iterative refinement.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use nm_core::CscMatrix;
use nm_simd::{
    GemmWorkspace, axpy_f64, cholesky_lower_in_place_with_workspace, dgemm_nn_with_workspace,
    dot_f64, dsyrk_lower_with_workspace, sparse_dot_f64,
};

use crate::amd::amd_order_with_deadline;
use crate::deadline_exceeded;
use crate::standard_form::StdVarKind;

const NONE: usize = usize::MAX;
const MAX_SUPERNODE_WIDTH: usize = 512;
const DEFAULT_AMALG_ZEROS: usize = 32;
const NEMIN_AMALG: usize = 32;
const CHOL_NB: usize = 48;
const TRSM_NB: usize = 48;
const MAX_SCATTER_ENTRIES: usize = 8_000_000;
const MAX_WOODBURY_COLS: usize = 256;
const BIG_PIVOT: f64 = 1e8;

/// Metadata for a single (possibly relaxed-amalgamated) supernode in `L`.
#[derive(Debug, Clone)]
struct Supernode {
    /// First permuted column index of this supernode.
    col_start: usize,
    /// Number of columns `w` in this supernode (`col_end = col_start + width`).
    width: usize,
    /// Strictly increasing permuted row indices (first `width` entries are `col_start..col_end`).
    row_idx: Vec<u32>,
    /// Starting offset of this supernode's `row_idx.len() * width` row-major panel in `l_values`.
    panel_offset: usize,
}

/// Sparse column storage for Woodbury / Schur-complement columns (`A_u`).
#[derive(Debug, Clone)]
struct SparseCol {
    orig_col: usize,
    rows: Vec<u32>,
    vals: Vec<f64>,
}

/// Permuted sparse column of `A_s` (sorted by permuted row index).
#[derive(Debug, Clone)]
struct PermCol {
    orig_col: usize,
    perm_rows: Vec<u32>,
    vals: Vec<f64>,
}

/// Intermediate supernode record during bottom-up relaxed amalgamation.
struct AmalgSup {
    col_start: usize,
    width: usize,
    row_idx: Vec<u32>,
    explicit_zeros: usize,
}

/// Normal-equations sparse supernodal Cholesky + Woodbury solver.
///
/// Reuses symbolic analysis, supernode storage, and scratch workspaces across all
/// interior-point iterations with zero steady-state allocations.
#[derive(Debug)]
pub struct NormalEqSolver {
    m: usize,
    n: usize,
    threads: usize,

    /// Permutation `perm[new_p] = orig_row` and its inverse `inv_perm[orig_row] = new_p`.
    perm: Vec<usize>,
    inv_perm: Vec<usize>,

    /// Sparse columns included directly in `A_s D_s A_s^T`.
    sparse_cols: Vec<PermCol>,
    /// Dense and free columns handled via exact Woodbury / Schur complement `A_u`.
    woodbury_cols: Vec<SparseCol>,
    /// Quick lookup: `col_to_woodbury[j] = Some(u_idx)` or `None`.
    col_to_woodbury: Vec<Option<usize>>,

    /// Supernodal symbolic structure of `L`.
    supernodes: Vec<Supernode>,
    sup_of_col: Vec<usize>,
    nnz_l: usize,

    /// Precomputed destination-grouped cache-linear assembly map for `A_s D_s A_s^T`.
    /// Grouped by supernode so every supernode writes a disjoint slice of `l_values`.
    use_asm_map: bool,
    sup_asm_range: Vec<(usize, usize)>,
    asm_dst: Vec<u32>,
    asm_ptr: Vec<u32>,
    asm_col: Vec<u32>,
    asm_prod: Vec<f64>,

    /// Numerical factor storage (`L` values in row-major supernode panels).
    l_values: Vec<f64>,

    /// Woodbury / Schur complement numerical state (`k = woodbury_cols.len()`).
    /// `w_t` stores `W^T` (`k x m` row-major), where row `q` is `w_q = L^{-1} P A_u[:, q]`.
    w_t: Vec<f64>,
    /// `h_chol` stores lower-triangle Cholesky factor `L_H` of `H = W^T W + diag(inv_d_u)` (`k x k`).
    h_chol: Vec<f64>,

    /// Reusable workspaces (zero allocations inside IPM loop).
    gemm_ws: GemmWorkspace,
    sup_head: Vec<usize>,
    sup_next: Vec<usize>,
    sup_pos: Vec<usize>,
    row_to_local: Vec<usize>,
    lc_map: Vec<usize>,
    upd_diag: Vec<f64>,
    upd_off: Vec<f64>,
    a_top_t: Vec<f64>,
    panel_buf: Vec<f64>,
    trsm_l_t: Vec<f64>,
    trsm_x_strip: Vec<f64>,
    diag_backup: Vec<f64>,
    orig_diag: Vec<f64>,
    reg_col_flags: Vec<bool>,
    perm_rhs: Vec<f64>,
    wb_rhs_blk: Vec<f64>,
    wb_tmp_blk: Vec<f64>,
    t_buf: Vec<f64>,
    ir_res_y: Vec<f64>,
    ir_res_u: Vec<f64>,
    ir_ddy: Vec<f64>,
    ir_ddx_u: Vec<f64>,

    /// Diagnostics from the most recent factorization.
    pub last_reg_pivots: usize,
    pub total_reg_pivots: usize,
}

impl NormalEqSolver {
    /// Performs one-time dense-column splitting, AMD ordering, etree, postordering,
    /// relaxed supernode amalgamation (`amalg_zeros = 32`, `threads = 1`), and assembly map build.
    pub fn analyze(csc: &CscMatrix, var_kind: &[StdVarKind]) -> Self {
        Self::analyze_with_options(csc, var_kind, DEFAULT_AMALG_ZEROS, 1)
    }

    /// Performs symbolic analysis with explicit relaxed supernode amalgamation zero budget
    /// (`amalg_zeros`) and worker thread count (`threads`, `>= 1`).
    pub fn analyze_with_options(
        csc: &CscMatrix,
        var_kind: &[StdVarKind],
        amalg_zeros: usize,
        threads: usize,
    ) -> Self {
        Self::analyze_with_deadline(csc, var_kind, amalg_zeros, threads, None)
            .expect("unbounded symbolic analysis cannot time out")
    }

    /// Deadline-aware variant of [`Self::analyze_with_options`].
    /// Returns `None` if `deadline` expires during graph construction, AMD ordering,
    /// symbolic Cholesky, supernode amalgamation, or assembly map construction.
    pub fn analyze_with_deadline(
        csc: &CscMatrix,
        var_kind: &[StdVarKind],
        amalg_zeros: usize,
        threads: usize,
        deadline: Option<Instant>,
    ) -> Option<Self> {
        if deadline_exceeded(deadline) {
            return None;
        }
        let m = csc.n_rows;
        let n = csc.n_cols;
        let threads = threads.max(1);

        // 1. Partition columns into sparse (`A_s`) and Woodbury/Schur (`A_u`: free + dense).
        let mut woodbury_indices: Vec<usize> = Vec::new();
        let mut is_wb = vec![false; n];

        // First add all free columns (up to MAX_WOODBURY_COLS).
        for (j, &vk) in var_kind.iter().enumerate() {
            if vk == StdVarKind::Free && woodbury_indices.len() < MAX_WOODBURY_COLS {
                woodbury_indices.push(j);
                is_wb[j] = true;
            }
        }

        // Next detect dense columns that would create large cliques in `A A^T`.
        if m >= 64 && woodbury_indices.len() < MAX_WOODBURY_COLS {
            let dense_thr = ((m as f64).sqrt() * 2.5)
                .max(32.0)
                .min((m as f64) * 0.25) as usize;
            let mut dense_cands: Vec<(usize, usize)> = Vec::new();
            for j in 0..n {
                if !is_wb[j] {
                    let nnz_j = csc.col_nnz(j);
                    if nnz_j > dense_thr {
                        dense_cands.push((nnz_j, j));
                    }
                }
            }
            dense_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let max_wb_total = MAX_WOODBURY_COLS.min(m / 2).max(woodbury_indices.len());
            for &(_, j) in &dense_cands {
                if woodbury_indices.len() >= max_wb_total {
                    break;
                }
                woodbury_indices.push(j);
                is_wb[j] = true;
            }
        }

        let mut col_to_woodbury = vec![None; n];
        let mut woodbury_cols = Vec::with_capacity(woodbury_indices.len());
        for (u_idx, &j) in woodbury_indices.iter().enumerate() {
            col_to_woodbury[j] = Some(u_idx);
            let (rows, vals) = csc.col(j);
            woodbury_cols.push(SparseCol {
                orig_col: j,
                rows: rows.to_vec(),
                vals: vals.to_vec(),
            });
        }

        // Build row-to-sparse-col adjacency to construct the exact pattern of `A_s A_s^T`.
        let mut row_cols: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut sparse_orig_cols: Vec<usize> = Vec::with_capacity(n - woodbury_indices.len());
        for j in 0..n {
            if is_wb[j] {
                continue;
            }
            let s_idx = sparse_orig_cols.len() as u32;
            sparse_orig_cols.push(j);
            let (rows, _) = csc.col(j);
            for &r in rows {
                row_cols[r as usize].push(s_idx);
            }
        }

        // 2. Build symmetric off-diagonal adjacency graph of `A_s A_s^T`.
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut marks = vec![0u32; m];
        let mut stamp = 0u32;
        for i in 0..m {
            if (i & 63) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            stamp += 1;
            if stamp == u32::MAX {
                marks.fill(0);
                stamp = 1;
            }
            marks[i] = stamp;
            let row_adj = &mut adj[i];
            for &s_idx in &row_cols[i] {
                let j = sparse_orig_cols[s_idx as usize];
                let (rows, _) = csc.col(j);
                for &r2 in rows {
                    let r2u = r2 as usize;
                    if marks[r2u] != stamp {
                        marks[r2u] = stamp;
                        row_adj.push(r2);
                    }
                }
            }
        }

        // 3. AMD fill-reducing ordering.
        let perm_amd = amd_order_with_deadline(m, &adj, deadline)?;
        let mut inv_amd = vec![0usize; m];
        for (new_p, &orig_r) in perm_amd.iter().enumerate() {
            inv_amd[orig_r] = new_p;
        }

        // 4. Elimination tree on AMD-permuted `A_s A_s^T`.
        let mut parent_amd = vec![NONE; m];
        let mut ancestor = vec![NONE; m];
        for i in 0..m {
            if (i & 255) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            let orig_i = perm_amd[i];
            for &nb in &adj[orig_i] {
                let k = inv_amd[nb as usize];
                if k < i {
                    let mut t = k;
                    while t != NONE && t < i {
                        let next = ancestor[t];
                        ancestor[t] = i;
                        if next == NONE {
                            parent_amd[t] = i;
                            break;
                        }
                        t = next;
                    }
                }
            }
        }

        // 5. Ascending-subtree-size postordering of etree (aligns supernodes & minimizes stack).
        let (post, inv_post) = postorder_etree_asc_subtree(m, &parent_amd);
        let mut perm = vec![0usize; m];
        let mut inv_perm = vec![0usize; m];
        for new_p in 0..m {
            let orig_r = perm_amd[post[new_p]];
            perm[new_p] = orig_r;
            inv_perm[orig_r] = new_p;
        }
        let mut parent = vec![NONE; m];
        for new_p in 0..m {
            let old_p = post[new_p];
            let old_par = parent_amd[old_p];
            if old_par != NONE {
                parent[new_p] = inv_post[old_par];
            }
        }

        // 6. Exact symbolic Cholesky pattern of `L` via row-subtree traversal (O(nnz(L))).
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut visited = vec![0u32; m];
        let mut v_stamp = 0u32;
        for i in 0..m {
            if (i & 63) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            col_rows[i].push(i as u32);
            v_stamp += 1;
            if v_stamp == u32::MAX {
                visited.fill(0);
                v_stamp = 1;
            }
            visited[i] = v_stamp;
            let orig_i = perm[i];
            for &nb in &adj[orig_i] {
                let k = inv_perm[nb as usize];
                if k < i {
                    let mut node = k;
                    while node != NONE && node < i && visited[node] != v_stamp {
                        visited[node] = v_stamp;
                        col_rows[node].push(i as u32);
                        node = parent[node];
                    }
                }
            }
        }

        // 7a. Detect fundamental supernodes (zero explicit zeros).
        let mut fund_sups: Vec<AmalgSup> = Vec::new();
        let mut c0 = 0usize;
        while c0 < m {
            let mut c1 = c0 + 1;
            while c1 < m
                && (c1 - c0) < MAX_SUPERNODE_WIDTH
                && parent[c1 - 1] == c1
                && col_rows[c1 - 1].len() == col_rows[c1].len() + 1
            {
                c1 += 1;
            }
            let width = c1 - c0;
            let rows = core::mem::take(&mut col_rows[c0]);
            fund_sups.push(AmalgSup {
                col_start: c0,
                width,
                row_idx: rows,
                explicit_zeros: 0,
            });
            c0 = c1;
        }
        drop(col_rows);

        // 7b. Relaxed supernode amalgamation (CHOLMOD / lab-native-hsl style) preserving exact
        //     supernodal etree closure (`a.row_idx[a.width..] subset b.row_idx`), so every
        //     descendant update row is guaranteed to exist in its ancestor supernode `row_idx`.
        let mut merged: Vec<AmalgSup> = Vec::with_capacity(fund_sups.len());
        for (sup_idx, mut b) in fund_sups.into_iter().enumerate() {
            if (sup_idx & 255) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            while let Some(a) = merged.last() {
                let w_ab = a.width + b.width;
                if w_ab > MAX_SUPERNODE_WIDTH {
                    break;
                }
                let a_par = parent[a.col_start + a.width - 1];
                let is_child_of_b =
                    a_par != NONE && a_par >= b.col_start && a_par < b.col_start + b.width;
                if !is_child_of_b && !is_sorted_subset(&a.row_idx[a.width..], &b.row_idx) {
                    break;
                }
                let h_ab = a.width + b.row_idx.len();
                let added_zeros = a.width * (h_ab - a.row_idx.len());
                let total_zeros = a.explicit_zeros + b.explicit_zeros + added_zeros;
                let total_entries = w_ab * h_ab - w_ab * (w_ab - 1) / 2;

                let accept = added_zeros == 0
                    || (amalg_zeros > 0
                        && ((added_zeros <= amalg_zeros
                            && total_zeros * 100 <= total_entries * 30)
                            || ((a.width < NEMIN_AMALG || b.width < NEMIN_AMALG)
                                && total_zeros * 100 <= total_entries * 22)
                            || total_zeros * 100 <= total_entries * 12));

                if !accept {
                    break;
                }
                let a = merged.pop().unwrap();
                let mut new_rows = Vec::with_capacity(h_ab);
                new_rows.extend_from_slice(&a.row_idx[..a.width]);
                new_rows.extend_from_slice(&b.row_idx);
                b = AmalgSup {
                    col_start: a.col_start,
                    width: w_ab,
                    row_idx: new_rows,
                    explicit_zeros: total_zeros,
                };
            }
            merged.push(b);
        }

        // 7c. Finalize supernodes and assign flat row-major panel offsets.
        let mut supernodes: Vec<Supernode> = Vec::with_capacity(merged.len());
        let mut sup_of_col = vec![0usize; m];
        let mut total_panel_len = 0usize;
        let mut nnz_l = 0usize;
        for (sup_id, ms) in merged.into_iter().enumerate() {
            let w = ms.width;
            let h = ms.row_idx.len();
            for c in ms.col_start..ms.col_start + w {
                sup_of_col[c] = sup_id;
            }
            nnz_l += w * h - w * (w - 1) / 2;
            let panel_len = h * w;
            supernodes.push(Supernode {
                col_start: ms.col_start,
                width: w,
                row_idx: ms.row_idx,
                panel_offset: total_panel_len,
            });
            total_panel_len += panel_len;
        }

        // 8. Build permuted sparse columns `A_s` sorted by permuted row index.
        let mut sparse_cols = Vec::with_capacity(sparse_orig_cols.len());
        let mut total_pairs = 0usize;
        let mut pair_scratch: Vec<(u32, f64)> = Vec::new();
        for (col_idx, &j) in sparse_orig_cols.iter().enumerate() {
            if (col_idx & 511) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            let (rows, vals) = csc.col(j);
            pair_scratch.clear();
            pair_scratch.reserve(rows.len());
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                pair_scratch.push((inv_perm[r as usize] as u32, v));
            }
            pair_scratch.sort_unstable_by_key(|&(pr, _)| pr);
            let k = pair_scratch.len();
            total_pairs = total_pairs.saturating_add(k * (k + 1) / 2);
            let perm_rows = pair_scratch.iter().map(|&(pr, _)| pr).collect();
            let p_vals = pair_scratch.iter().map(|&(_, v)| v).collect();
            sparse_cols.push(PermCol {
                orig_col: j,
                perm_rows,
                vals: p_vals,
            });
        }

        // 9. Build binary-search-free destination-grouped assembly map when within memory cap.
        let n_sup = supernodes.len();
        let use_asm_map =
            total_pairs <= MAX_SCATTER_ENTRIES && total_panel_len <= (u32::MAX as usize);
        let mut sup_asm_range = Vec::new();
        let mut asm_dst = Vec::new();
        let mut asm_ptr = Vec::new();
        let mut asm_col = Vec::new();
        let mut asm_prod = Vec::new();
        let mut row_to_local = vec![0usize; m];

        if use_asm_map && total_pairs > 0 {
            // Pass 1: count raw pair contributions per supernode.
            let mut sup_counts = vec![0usize; n_sup];
            for pc in &sparse_cols {
                let k = pc.perm_rows.len();
                for a in 0..k {
                    let col_p = pc.perm_rows[a] as usize;
                    sup_counts[sup_of_col[col_p]] += k - a;
                }
            }

            let mut sup_bucket_ptr = vec![0usize; n_sup + 1];
            for s in 0..n_sup {
                sup_bucket_ptr[s + 1] = sup_bucket_ptr[s] + sup_counts[s];
            }
            let mut write_pos = sup_bucket_ptr[..n_sup].to_vec();

            // Pass 2: bucket raw entries `(col_p, row_p, orig_col, prod)` by supernode (zero binary search).
            let mut b_colp = vec![0u32; total_pairs];
            let mut b_rowp = vec![0u32; total_pairs];
            let mut b_orig = vec![0u32; total_pairs];
            let mut b_prod = vec![0.0f64; total_pairs];

            for (pc_idx, pc) in sparse_cols.iter().enumerate() {
                if (pc_idx & 511) == 0 && deadline_exceeded(deadline) {
                    return None;
                }
                let orig_col = pc.orig_col as u32;
                let k = pc.perm_rows.len();
                for a in 0..k {
                    let col_p = pc.perm_rows[a];
                    let va = pc.vals[a];
                    let s_id = sup_of_col[col_p as usize];
                    let mut wp = write_pos[s_id];
                    b_colp[wp] = col_p;
                    b_rowp[wp] = col_p;
                    b_orig[wp] = orig_col;
                    b_prod[wp] = va * va;
                    wp += 1;
                    for b in (a + 1)..k {
                        b_colp[wp] = col_p;
                        b_rowp[wp] = pc.perm_rows[b];
                        b_orig[wp] = orig_col;
                        b_prod[wp] = pc.vals[b] * va;
                        wp += 1;
                    }
                    write_pos[s_id] = wp;
                }
            }

            // Pass 3: per supernode, resolve exact `dst` in O(1) via `row_to_local` and build
            //         destination-grouped gather lists. Uses O(N) counting sort for panels up to
            //         262,144 entries (eliminating O(N log N) sort overhead on dense/wide LPs!).
            sup_asm_range.reserve(n_sup);
            asm_col.reserve(total_pairs);
            asm_prod.reserve(total_pairs);
            asm_ptr.push(0);

            const COUNT_SORT_MAX_PANEL: usize = 262_144;
            let mut dst_counts: Vec<u32> = Vec::new();
            let mut dst_write: Vec<u32> = Vec::new();
            let mut local_entries: Vec<(u32, u32, f64)> = Vec::new();

            for s_id in 0..n_sup {
                if (s_id & 63) == 0 && deadline_exceeded(deadline) {
                    return None;
                }
                let s_start = sup_bucket_ptr[s_id];
                let s_end = sup_bucket_ptr[s_id + 1];
                let dst_start = asm_dst.len();
                let count_s = s_end - s_start;
                if count_s > 0 {
                    let sup = &supernodes[s_id];
                    let c0 = sup.col_start;
                    let w = sup.width;
                    let h = sup.row_idx.len();
                    let panel_len = h * w;
                    let base = sup.panel_offset;
                    for (lr, &r) in sup.row_idx.iter().enumerate() {
                        row_to_local[r as usize] = lr;
                    }

                    if panel_len <= COUNT_SORT_MAX_PANEL && panel_len <= count_s * 8 + 1024 {
                        if dst_counts.len() < panel_len {
                            dst_counts.resize(panel_len, 0);
                            dst_write.resize(panel_len, 0);
                        } else {
                            dst_counts[..panel_len].fill(0);
                        }
                        for idx in s_start..s_end {
                            let lc = (b_colp[idx] as usize) - c0;
                            let lr = row_to_local[b_rowp[idx] as usize];
                            dst_counts[lr * w + lc] += 1;
                        }
                        let col_base = asm_col.len();
                        let mut cur = col_base;
                        for local_d in 0..panel_len {
                            let cnt = dst_counts[local_d] as usize;
                            if cnt > 0 {
                                asm_dst.push((base + local_d) as u32);
                                dst_write[local_d] = cur as u32;
                                cur += cnt;
                                asm_ptr.push(cur as u32);
                            }
                        }
                        asm_col.resize(cur, 0);
                        asm_prod.resize(cur, 0.0);
                        for idx in s_start..s_end {
                            let lc = (b_colp[idx] as usize) - c0;
                            let lr = row_to_local[b_rowp[idx] as usize];
                            let local_d = lr * w + lc;
                            let wp = dst_write[local_d] as usize;
                            dst_write[local_d] = (wp + 1) as u32;
                            asm_col[wp] = b_orig[idx];
                            asm_prod[wp] = b_prod[idx];
                        }
                    } else {
                        local_entries.clear();
                        local_entries.reserve(count_s);
                        for idx in s_start..s_end {
                            let lc = (b_colp[idx] as usize) - c0;
                            let lr = row_to_local[b_rowp[idx] as usize];
                            let dst = (base + lr * w + lc) as u32;
                            local_entries.push((dst, b_orig[idx], b_prod[idx]));
                        }
                        local_entries.sort_unstable_by_key(|&(d, _, _)| d);

                        let mut idx = 0usize;
                        let len = local_entries.len();
                        while idx < len {
                            let dst = local_entries[idx].0;
                            asm_dst.push(dst);
                            while idx < len && local_entries[idx].0 == dst {
                                asm_col.push(local_entries[idx].1);
                                asm_prod.push(local_entries[idx].2);
                                idx += 1;
                            }
                            asm_ptr.push(asm_col.len() as u32);
                        }
                    }
                }
                sup_asm_range.push((dst_start, asm_dst.len()));
            }
        } else {
            sup_asm_range.resize(n_sup, (0, 0));
            asm_ptr.push(0);
        }

        let k_wb = woodbury_cols.len();
        let w_t = vec![0.0f64; k_wb * m];
        let h_chol = vec![0.0f64; k_wb * k_wb];
        let wb_rhs_blk = if k_wb > 0 { vec![0.0f64; m * 8] } else { Vec::new() };

        Some(Self {
            m,
            n,
            threads,
            perm,
            inv_perm,
            sparse_cols,
            woodbury_cols,
            col_to_woodbury,
            supernodes,
            sup_of_col,
            nnz_l,
            use_asm_map,
            sup_asm_range,
            asm_dst,
            asm_ptr,
            asm_col,
            asm_prod,
            l_values: vec![0.0f64; total_panel_len],
            w_t,
            h_chol,
            gemm_ws: GemmWorkspace::new(),
            sup_head: vec![NONE; n_sup],
            sup_next: vec![NONE; n_sup],
            sup_pos: vec![0usize; n_sup],
            row_to_local,
            lc_map: vec![0usize; MAX_SUPERNODE_WIDTH],
            upd_diag: Vec::new(),
            upd_off: Vec::new(),
            a_top_t: Vec::new(),
            panel_buf: Vec::new(),
            trsm_l_t: Vec::new(),
            trsm_x_strip: Vec::new(),
            diag_backup: Vec::new(),
            orig_diag: vec![0.0f64; m],
            reg_col_flags: vec![false; MAX_SUPERNODE_WIDTH],
            perm_rhs: vec![0.0f64; m],
            wb_rhs_blk,
            wb_tmp_blk: Vec::new(),
            t_buf: vec![0.0f64; k_wb],
            ir_res_y: vec![0.0f64; m],
            ir_res_u: vec![0.0f64; k_wb],
            ir_ddy: vec![0.0f64; m],
            ir_ddx_u: vec![0.0f64; k_wb],
            last_reg_pivots: 0,
            total_reg_pivots: 0,
        })
    }

    /// Number of rows `m`.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.m
    }

    /// Number of nonzeros in the symbolic Cholesky factor `L`.
    #[inline]
    pub fn nnz_l(&self) -> usize {
        self.nnz_l
    }

    /// Number of supernodes in `L`.
    #[inline]
    pub fn n_supernodes(&self) -> usize {
        self.supernodes.len()
    }

    /// Number of dense/free columns placed in the Woodbury/Schur border.
    #[inline]
    pub fn n_woodbury_cols(&self) -> usize {
        self.woodbury_cols.len()
    }

    /// Returns whether original column `j` is handled in the Woodbury border.
    #[inline]
    pub fn woodbury_index(&self, j: usize) -> Option<usize> {
        self.col_to_woodbury[j]
    }

    /// Original column index of Woodbury column `q`.
    #[inline]
    pub fn woodbury_orig_col(&self, q: usize) -> usize {
        self.woodbury_cols[q].orig_col
    }

    /// Numerically factors `M = A_s D_s A_s^T + delta_d I` and (when `k > 0`)
    /// the Schur complement `H = W^T W + diag(inv_d_u)` where `W = L^{-1} P A_u`.
    pub fn factorize(&mut self, d_full: &[f64], inv_d_u: &[f64], delta_d: f64) {
        let _ = self.factorize_with_deadline(d_full, inv_d_u, delta_d, None);
    }

    /// Deadline-aware variant of [`Self::factorize`].
    /// Returns `true` if factorization completed, or `false` if `deadline` expired early.
    pub fn factorize_with_deadline(
        &mut self,
        d_full: &[f64],
        inv_d_u: &[f64],
        delta_d: f64,
        deadline: Option<Instant>,
    ) -> bool {
        debug_assert_eq!(d_full.len(), self.n);
        debug_assert_eq!(inv_d_u.len(), self.woodbury_cols.len());
        if deadline_exceeded(deadline) {
            return false;
        }

        // 1. Assemble lower triangle of `P (A_s D_s A_s^T + delta_d I) P^T` into `l_values`.
        if !self.assemble_normal_matrix(d_full, delta_d, deadline) {
            return false;
        }

        let piv_floor = (delta_d * 1e-2).clamp(1e-15, 1e-14);
        let threads = self.threads;
        let allow_par_chol = threads > 1 && self.m >= 1500;
        let allow_par_wb = threads > 1 && self.m >= 500;

        // 2. Supernodal left-looking numerical Cholesky factorization.
        let n_sup = self.supernodes.len();
        self.sup_head.fill(NONE);
        self.sup_next.fill(NONE);
        self.last_reg_pivots = 0;

        for s_id in 0..n_sup {
            if ((s_id & 15) == 0 || self.supernodes[s_id].width >= 32)
                && deadline_exceeded(deadline)
            {
                return false;
            }
            let s_c0 = self.supernodes[s_id].col_start;
            let s_w = self.supernodes[s_id].width;
            let s_c1 = s_c0 + s_w;
            let s_h = self.supernodes[s_id].row_idx.len();
            let s_base = self.supernodes[s_id].panel_offset;

            // Populate `row_to_local` for O(1) scatter from descendant supernodes.
            if self.sup_head[s_id] != NONE {
                for (lr, &r) in self.supernodes[s_id].row_idx.iter().enumerate() {
                    self.row_to_local[r as usize] = lr;
                }
            }

            // Apply all descendant supernode updates queued at `s_id`.
            let mut d_id = self.sup_head[s_id];
            self.sup_head[s_id] = NONE;
            let mut upd_count = 0usize;
            while d_id != NONE {
                if (upd_count & 15) == 0 && upd_count > 0 && deadline_exceeded(deadline) {
                    return false;
                }
                upd_count += 1;
                let d_next = self.sup_next[d_id];
                let d_w = self.supernodes[d_id].width;
                let d_h = self.supernodes[d_id].row_idx.len();
                let d_base = self.supernodes[d_id].panel_offset;
                let p0 = self.sup_pos[d_id];

                // Find range `p0..p1` of descendant rows falling inside `s_c0..s_c1`.
                let mut p1 = p0;
                while p1 < d_h && (self.supernodes[d_id].row_idx[p1] as usize) < s_c1 {
                    p1 += 1;
                }
                let k1 = p1 - p0;
                let k2 = d_h - p1;

                // Disjoint borrow: `d_id < s_id` guarantees `d_base + d_h * d_w <= s_base`.
                let (left_vals, right_vals) = self.l_values.split_at_mut(s_base);
                let d_panel = &left_vals[d_base..d_base + d_h * d_w];
                let s_panel = &mut right_vals[..s_h * s_w];
                let d_rows = &self.supernodes[d_id].row_idx;

                if k1 == 1 && d_w == 1 {
                    // Ultra-fast scalar rank-1 update.
                    let lc = (d_rows[p0] as usize) - s_c0;
                    let a0 = d_panel[p0];
                    s_panel[lc * s_w + lc] -= a0 * a0;
                    for r in p1..d_h {
                        let lr = self.row_to_local[d_rows[r] as usize];
                        s_panel[lr * s_w + lc] -= d_panel[r] * a0;
                    }
                } else if k1 == 1 {
                    // Single target column, wide descendant panel: 4-row unrolled GEMV.
                    let lc = (d_rows[p0] as usize) - s_c0;
                    let a_top = &d_panel[p0 * d_w..(p0 + 1) * d_w];
                    s_panel[lc * s_w + lc] -= dot_f64(a_top, a_top);

                    let mut i = 0usize;
                    while i + 4 <= k2 {
                        let r0 = p1 + i;
                        let lr0 = self.row_to_local[d_rows[r0] as usize];
                        let lr1 = self.row_to_local[d_rows[r0 + 1] as usize];
                        let lr2 = self.row_to_local[d_rows[r0 + 2] as usize];
                        let lr3 = self.row_to_local[d_rows[r0 + 3] as usize];
                        let off0 = r0 * d_w;
                        s_panel[lr0 * s_w + lc] -=
                            dot_f64(&d_panel[off0..off0 + d_w], a_top);
                        s_panel[lr1 * s_w + lc] -=
                            dot_f64(&d_panel[off0 + d_w..off0 + 2 * d_w], a_top);
                        s_panel[lr2 * s_w + lc] -=
                            dot_f64(&d_panel[off0 + 2 * d_w..off0 + 3 * d_w], a_top);
                        s_panel[lr3 * s_w + lc] -=
                            dot_f64(&d_panel[off0 + 3 * d_w..off0 + 4 * d_w], a_top);
                        i += 4;
                    }
                    while i < k2 {
                        let r0 = p1 + i;
                        let lr = self.row_to_local[d_rows[r0] as usize];
                        let off = r0 * d_w;
                        s_panel[lr * s_w + lc] -= dot_f64(&d_panel[off..off + d_w], a_top);
                        i += 1;
                    }
                } else if k1 * d_w * (k1 + k2) < 256 {
                    // Tiny update: direct dot-product loop without BLAS-3 packing overhead.
                    for i in 0..k1 {
                        let lc_i = (d_rows[p0 + i] as usize) - s_c0;
                        let ri = &d_panel[(p0 + i) * d_w..(p0 + i + 1) * d_w];
                        for j in 0..=i {
                            let lc_j = (d_rows[p0 + j] as usize) - s_c0;
                            let rj = &d_panel[(p0 + j) * d_w..(p0 + j + 1) * d_w];
                            s_panel[lc_i * s_w + lc_j] -= dot_f64(ri, rj);
                        }
                    }
                    for i in 0..k2 {
                        let lr = self.row_to_local[d_rows[p1 + i] as usize];
                        let ri = &d_panel[(p1 + i) * d_w..(p1 + i + 1) * d_w];
                        let dst_row = lr * s_w;
                        for j in 0..k1 {
                            let lc_j = (d_rows[p0 + j] as usize) - s_c0;
                            let rj = &d_panel[(p0 + j) * d_w..(p0 + j + 1) * d_w];
                            s_panel[dst_row + lc_j] -= dot_f64(ri, rj);
                        }
                    }
                } else {
                    // BLAS-3 supernodal panel update via AVX-512 `dsyrk_lower` + `dgemm_nn`.
                    let lc0 = (d_rows[p0] as usize) - s_c0;
                    let top_contig = (d_rows[p1 - 1] - d_rows[p0]) as usize + 1 == k1;
                    let a_top = &d_panel[p0 * d_w..p1 * d_w];

                    // 2a. Diagonal triangle update `A_top * A_top^T`.
                    if k1 >= 4 {
                        if top_contig {
                            // Direct in-place update: ZERO temporary buffer and ZERO scatter!
                            dsyrk_lower_with_workspace(
                                k1,
                                d_w,
                                -1.0,
                                a_top,
                                d_w,
                                1.0,
                                &mut s_panel[lc0 * s_w + lc0..],
                                s_w,
                                &mut self.gemm_ws,
                            );
                        } else {
                            let diag_need = k1 * k1;
                            if self.upd_diag.len() < diag_need {
                                self.upd_diag.resize(diag_need, 0.0);
                            }
                            dsyrk_lower_with_workspace(
                                k1,
                                d_w,
                                1.0,
                                a_top,
                                d_w,
                                0.0,
                                &mut self.upd_diag[..diag_need],
                                k1,
                                &mut self.gemm_ws,
                            );
                            for i in 0..k1 {
                                let lc_i = (d_rows[p0 + i] as usize) - s_c0;
                                let dst_row = lc_i * s_w;
                                let src_row = i * k1;
                                for j in 0..=i {
                                    let lc_j = (d_rows[p0 + j] as usize) - s_c0;
                                    s_panel[dst_row + lc_j] -= self.upd_diag[src_row + j];
                                }
                            }
                        }
                    } else {
                        for i in 0..k1 {
                            let lc_i = (d_rows[p0 + i] as usize) - s_c0;
                            let ri = &a_top[i * d_w..(i + 1) * d_w];
                            for j in 0..=i {
                                let lc_j = (d_rows[p0 + j] as usize) - s_c0;
                                let rj = &a_top[j * d_w..(j + 1) * d_w];
                                s_panel[lc_i * s_w + lc_j] -= dot_f64(ri, rj);
                            }
                        }
                    }

                    // 2b. Trailing rectangular update `A_bot * A_top^T`.
                    if k2 > 0 {
                        let at_need = d_w * k1;
                        if self.a_top_t.len() < at_need {
                            self.a_top_t.resize(at_need, 0.0);
                        }
                        transpose_into(a_top, k1, d_w, &mut self.a_top_t[..at_need]);
                        let a_bot = &d_panel[p1 * d_w..d_h * d_w];

                        let lr0 = self.row_to_local[d_rows[p1] as usize];
                        let lr_last = self.row_to_local[d_rows[d_h - 1] as usize];
                        let bot_contig = lr_last - lr0 + 1 == k2;

                        if top_contig && bot_contig {
                            // Direct in-place DGEMM into `s_panel[lr0..lr0+k2, lc0..lc0+k1]`!
                            let flops = k2 * k1 * d_w;
                            if allow_par_chol && k2 >= 192 && flops >= 8_000_000 {
                                parallel_dgemm_nn(
                                    threads,
                                    k2,
                                    k1,
                                    d_w,
                                    -1.0,
                                    a_bot,
                                    d_w,
                                    &self.a_top_t[..at_need],
                                    k1,
                                    1.0,
                                    &mut s_panel[lr0 * s_w + lc0..],
                                    s_w,
                                );
                            } else {
                                dgemm_nn_with_workspace(
                                    k2,
                                    k1,
                                    d_w,
                                    -1.0,
                                    a_bot,
                                    d_w,
                                    &self.a_top_t[..at_need],
                                    k1,
                                    1.0,
                                    &mut s_panel[lr0 * s_w + lc0..],
                                    s_w,
                                    &mut self.gemm_ws,
                                );
                            }
                        } else {
                            let off_need = k2 * k1;
                            if self.upd_off.len() < off_need {
                                self.upd_off.resize(off_need, 0.0);
                            }
                            let flops = k2 * k1 * d_w;
                            if allow_par_chol && k2 >= 192 && flops >= 8_000_000 {
                                parallel_dgemm_nn(
                                    threads,
                                    k2,
                                    k1,
                                    d_w,
                                    1.0,
                                    a_bot,
                                    d_w,
                                    &self.a_top_t[..at_need],
                                    k1,
                                    0.0,
                                    &mut self.upd_off[..off_need],
                                    k1,
                                );
                            } else {
                                dgemm_nn_with_workspace(
                                    k2,
                                    k1,
                                    d_w,
                                    1.0,
                                    a_bot,
                                    d_w,
                                    &self.a_top_t[..at_need],
                                    k1,
                                    0.0,
                                    &mut self.upd_off[..off_need],
                                    k1,
                                    &mut self.gemm_ws,
                                );
                            }
                            if top_contig {
                                for i in 0..k2 {
                                    let lr = self.row_to_local[d_rows[p1 + i] as usize];
                                    let dst = &mut s_panel[lr * s_w + lc0..lr * s_w + lc0 + k1];
                                    let src = &self.upd_off[i * k1..(i + 1) * k1];
                                    for j in 0..k1 {
                                        dst[j] -= src[j];
                                    }
                                }
                            } else {
                                for j in 0..k1 {
                                    self.lc_map[j] = (d_rows[p0 + j] as usize) - s_c0;
                                }
                                for i in 0..k2 {
                                    let lr = self.row_to_local[d_rows[p1 + i] as usize];
                                    let dst_row = lr * s_w;
                                    let src = &self.upd_off[i * k1..(i + 1) * k1];
                                    for j in 0..k1 {
                                        s_panel[dst_row + self.lc_map[j]] -= src[j];
                                    }
                                }
                            }
                        }
                    }
                }

                // Re-link descendant `d_id` to the next supernode in its row list.
                self.sup_pos[d_id] = p1;
                if p1 < d_h {
                    let next_row = self.supernodes[d_id].row_idx[p1] as usize;
                    let next_sup = self.sup_of_col[next_row];
                    self.sup_next[d_id] = self.sup_head[next_sup];
                    self.sup_head[next_sup] = d_id;
                }

                d_id = d_next;
            }

            // 2c. Factor the `s_w x s_w` diagonal block `L_11` and blocked BLAS-3 TRSM `L_21`.
            if s_w == 1 {
                let diag = self.l_values[s_base];
                let dep_thresh = (1e-14 * self.orig_diag[s_c0].min(1.0)).max(piv_floor);
                if !(diag > dep_thresh) {
                    self.l_values[s_base] = BIG_PIVOT;
                    self.l_values[s_base + 1..s_base + s_h].fill(0.0);
                    self.last_reg_pivots += 1;
                } else {
                    let l00 = diag.sqrt();
                    self.l_values[s_base] = l00;
                    let inv = 1.0 / l00;
                    for v in &mut self.l_values[s_base + 1..s_base + s_h] {
                        *v *= inv;
                    }
                }
            } else {
                self.reg_col_flags[..s_w].fill(false);
                let Some(n_reg) = cholesky_diag_block_regularized(
                    &mut self.l_values[s_base..s_base + s_w * s_w],
                    s_w,
                    &self.orig_diag[s_c0..s_c0 + s_w],
                    piv_floor,
                    &mut self.reg_col_flags[..s_w],
                    &mut self.panel_buf,
                    &mut self.gemm_ws,
                    if allow_par_chol { threads } else { 1 },
                    deadline,
                ) else {
                    return false;
                };
                self.last_reg_pivots += n_reg;
                let any_reg = n_reg > 0;

                // Solve `L_21 = A_21 * L_11^{-T}` via blocked BLAS-3 TRSM.
                let n_trail = s_h - s_w;
                if n_trail > 0 {
                    let (l11, l21) =
                        self.l_values[s_base..s_base + s_h * s_w].split_at_mut(s_w * s_w);
                    let trsm_flops = n_trail * s_w * s_w;
                    let trsm_ok = if allow_par_chol && n_trail >= 256 && trsm_flops >= 8_000_000 {
                        parallel_trsm_panel_right_t(
                            threads,
                            n_trail,
                            s_w,
                            l11,
                            l21,
                            any_reg,
                            &self.reg_col_flags[..s_w],
                            deadline,
                        )
                    } else {
                        trsm_panel_right_t(
                            n_trail,
                            s_w,
                            l11,
                            l21,
                            any_reg,
                            &self.reg_col_flags[..s_w],
                            &mut self.trsm_l_t,
                            &mut self.trsm_x_strip,
                            &mut self.gemm_ws,
                            deadline,
                        )
                    };
                    if !trsm_ok {
                        return false;
                    }
                }
            }

            // Queue supernode `s_id` for its first off-diagonal ancestor supernode.
            self.sup_pos[s_id] = s_w;
            if s_w < s_h {
                let next_row = self.supernodes[s_id].row_idx[s_w] as usize;
                let next_sup = self.sup_of_col[next_row];
                self.sup_next[s_id] = self.sup_head[next_sup];
                self.sup_head[next_sup] = s_id;
            }
        }

        self.total_reg_pivots += self.last_reg_pivots;

        // 3. Factor Woodbury / Schur complement `H = W^T W + diag(inv_d_u)` where `W = L^{-1} P A_u`.
        let k_wb = self.woodbury_cols.len();
        if k_wb > 0 && !self.factor_woodbury_schur(inv_d_u, delta_d, allow_par_wb, deadline) {
            return false;
        }
        true
    }

    /// Assembles lower triangle of `P (A_s D_s A_s^T + delta_d I) P^T` into `self.l_values`
    /// and saves pre-elimination diagonals into `self.orig_diag`.
    /// Returns `false` if `deadline` expires before completion.
    fn assemble_normal_matrix(
        &mut self,
        d_full: &[f64],
        delta_d: f64,
        deadline: Option<Instant>,
    ) -> bool {
        self.l_values.fill(0.0);

        if self.use_asm_map {
            let n_sup = self.supernodes.len();
            if self.threads > 1 && self.m >= 1200 && self.asm_col.len() >= 150_000 && n_sup >= 4 {
                let n_threads = self.threads.min(n_sup);
                let total_work = self.asm_col.len();
                let target_per_t = total_work.div_ceil(n_threads);

                // Partition supernodes `[0..n_sup)` into contiguous ranges with balanced work.
                let mut sup_cuts: Vec<usize> = Vec::with_capacity(n_threads + 1);
                sup_cuts.push(0);
                let mut cur_work = 0usize;
                for s_id in 0..n_sup {
                    let (d0, d1) = self.sup_asm_range[s_id];
                    let w = (self.asm_ptr[d1] - self.asm_ptr[d0]) as usize;
                    cur_work += w;
                    if cur_work >= target_per_t && sup_cuts.len() < n_threads && s_id + 1 < n_sup {
                        sup_cuts.push(s_id + 1);
                        cur_work = 0;
                    }
                }
                sup_cuts.push(n_sup);

                let supernodes = &self.supernodes;
                let sup_asm_range = &self.sup_asm_range;
                let asm_dst = &self.asm_dst;
                let asm_ptr = &self.asm_ptr;
                let asm_col = &self.asm_col;
                let asm_prod = &self.asm_prod;
                let total_len = self.l_values.len();
                let timed_out = AtomicBool::new(false);
                let timed_out_ref = &timed_out;

                let mut remaining: &mut [f64] = &mut self.l_values;
                let mut prev_offset = 0usize;
                std::thread::scope(|scope| {
                    for chunk_idx in 0..sup_cuts.len() - 1 {
                        let s_lo = sup_cuts[chunk_idx];
                        let s_hi = sup_cuts[chunk_idx + 1];
                        let next_offset = if s_hi < n_sup {
                            supernodes[s_hi].panel_offset
                        } else {
                            total_len
                        };
                        let split_len = next_offset - prev_offset;
                        let (chunk_slice, rest) = remaining.split_at_mut(split_len);
                        remaining = rest;
                        let base_off = prev_offset;
                        prev_offset = next_offset;

                        let d_lo = sup_asm_range[s_lo].0;
                        let d_hi = sup_asm_range[s_hi - 1].1;
                        scope.spawn(move || {
                            if !assemble_dst_range(
                                d_lo,
                                d_hi,
                                base_off,
                                asm_dst,
                                asm_ptr,
                                asm_col,
                                asm_prod,
                                d_full,
                                chunk_slice,
                                deadline,
                                Some(timed_out_ref),
                            ) {
                                timed_out_ref.store(true, Ordering::Relaxed);
                            }
                        });
                    }
                });
                if timed_out.load(Ordering::Relaxed) {
                    return false;
                }
            } else if !assemble_dst_range(
                0,
                self.asm_dst.len(),
                0,
                &self.asm_dst,
                &self.asm_ptr,
                &self.asm_col,
                &self.asm_prod,
                d_full,
                &mut self.l_values,
                deadline,
                None,
            ) {
                return false;
            }
        } else {
            // Fallback on-the-fly scatter when pair count exceeds `MAX_SCATTER_ENTRIES`.
            for (pc_idx, pc) in self.sparse_cols.iter().enumerate() {
                if (pc_idx & 255) == 0 && deadline_exceeded(deadline) {
                    return false;
                }
                let d_val = d_full[pc.orig_col];
                if d_val == 0.0 {
                    continue;
                }
                let k = pc.perm_rows.len();
                for a in 0..k {
                    let col_p = pc.perm_rows[a] as usize;
                    let dv = d_val * pc.vals[a];
                    let sup = &self.supernodes[self.sup_of_col[col_p]];
                    let lc = col_p - sup.col_start;
                    let w = sup.width;
                    let base = sup.panel_offset;
                    self.l_values[base + lc * w + lc] += dv * pc.vals[a];
                    let mut search_from = lc + 1;
                    for b in (a + 1)..k {
                        let row_p = pc.perm_rows[b];
                        let pos = sup.row_idx[search_from..]
                            .binary_search(&row_p)
                            .expect("symbolic pattern must contain A_s A_s^T edge");
                        let lr = search_from + pos;
                        search_from = lr + 1;
                        self.l_values[base + lr * w + lc] += dv * pc.vals[b];
                    }
                }
            }
        }

        // Add base dual diagonal regularization `delta_d` and save pre-elimination diagonal.
        for sup in &self.supernodes {
            let w = sup.width;
            let base = sup.panel_offset;
            for lc in 0..w {
                let idx = base + lc * w + lc;
                self.l_values[idx] += delta_d;
                self.orig_diag[sup.col_start + lc] = self.l_values[idx];
            }
        }
        true
    }

    /// Computes `W = L^{-1} P A_u` in 8-RHS AVX-512 batches (parallelized when `allow_par`
    /// and `k_wb >= 8`), then forms and factors `H = W^T W + diag(inv_d_u)` via `dsyrk_lower`.
    /// Returns `false` if `deadline` expires before completion.
    fn factor_woodbury_schur(
        &mut self,
        inv_d_u: &[f64],
        delta_d: f64,
        allow_par: bool,
        deadline: Option<Instant>,
    ) -> bool {
        if deadline_exceeded(deadline) {
            return false;
        }
        let m = self.m;
        let k_wb = self.woodbury_cols.len();
        let n_batches = k_wb.div_ceil(8);

        if allow_par && k_wb >= 8 && n_batches >= 2 {
            let supernodes = &self.supernodes;
            let l_values = &self.l_values;
            let inv_perm = &self.inv_perm;
            let wb_cols = &self.woodbury_cols;
            let n_threads = self.threads.min(n_batches);
            let batches_per_t = n_batches.div_ceil(n_threads);
            let timed_out = AtomicBool::new(false);
            let timed_out_ref = &timed_out;

            std::thread::scope(|scope| {
                for (t_idx, w_chunk) in self.w_t.chunks_mut(batches_per_t * 8 * m).enumerate() {
                    let q_start = t_idx * batches_per_t * 8;
                    if q_start >= k_wb {
                        break;
                    }
                    let q_end = (q_start + batches_per_t * 8).min(k_wb);
                    scope.spawn(move || {
                        let mut rhs_blk = vec![0.0f64; m * 8];
                        let mut tmp_blk = Vec::new();
                        let mut ws = GemmWorkspace::new();
                        let mut q0 = q_start;
                        while q0 < q_end {
                            if timed_out_ref.load(Ordering::Relaxed)
                                || deadline_exceeded(deadline)
                            {
                                timed_out_ref.store(true, Ordering::Relaxed);
                                return;
                            }
                            let nb = (q_end - q0).min(8);
                            let dst = &mut w_chunk[(q0 - q_start) * m..(q0 - q_start + nb) * m];
                            solve_woodbury_batch_8(
                                m,
                                supernodes,
                                l_values,
                                inv_perm,
                                &wb_cols[q0..q0 + nb],
                                &mut rhs_blk,
                                &mut tmp_blk,
                                &mut ws,
                                dst,
                            );
                            q0 += nb;
                        }
                    });
                }
            });
            if timed_out.load(Ordering::Relaxed) {
                return false;
            }
        } else {
            let mut q0 = 0usize;
            while q0 < k_wb {
                if deadline_exceeded(deadline) {
                    return false;
                }
                let nb = (k_wb - q0).min(8);
                if nb == 1 {
                    // Single-RHS fast path (avoids 8x zeroing when k_wb == 1).
                    self.perm_rhs.fill(0.0);
                    let col = &self.woodbury_cols[q0];
                    for (&r, &v) in col.rows.iter().zip(col.vals.iter()) {
                        self.perm_rhs[self.inv_perm[r as usize]] = v;
                    }
                    solve_forward_in_place(&self.supernodes, &self.l_values, &mut self.perm_rhs);
                    self.w_t[q0 * m..(q0 + 1) * m].copy_from_slice(&self.perm_rhs);
                } else {
                    solve_woodbury_batch_8(
                        m,
                        &self.supernodes,
                        &self.l_values,
                        &self.inv_perm,
                        &self.woodbury_cols[q0..q0 + nb],
                        &mut self.wb_rhs_blk,
                        &mut self.wb_tmp_blk,
                        &mut self.gemm_ws,
                        &mut self.w_t[q0 * m..(q0 + nb) * m],
                    );
                }
                q0 += nb;
            }
        }

        if deadline_exceeded(deadline) {
            return false;
        }
        // Form lower triangle of `H = W^T W + diag(inv_d_u)` in one AVX-512 `dsyrk_lower` call!
        dsyrk_lower_with_workspace(
            k_wb,
            m,
            1.0,
            &self.w_t,
            m,
            0.0,
            &mut self.h_chol,
            k_wb,
            &mut self.gemm_ws,
        );
        let mut h_max_diag = 0.0f64;
        for p in 0..k_wb {
            let idx = p * k_wb + p;
            self.h_chol[idx] += inv_d_u[p];
            if self.h_chol[idx] > h_max_diag {
                h_max_diag = self.h_chol[idx];
            }
        }

        // Dense Cholesky on `H` with regularized fallback.
        let h_floor = (1e-14 * h_max_diag.clamp(1.0, 1e4)).max(1e-15);
        let h_reg = delta_d.clamp(1e-12, 1e-8);
        let mut h_ok = false;
        if k_wb >= 16 {
            let d_len = k_wb * k_wb;
            if self.diag_backup.len() < d_len {
                self.diag_backup.resize(d_len, 0.0);
            }
            self.diag_backup[..d_len].copy_from_slice(&self.h_chol[..d_len]);
            if cholesky_lower_in_place_with_workspace(
                &mut self.h_chol,
                k_wb,
                k_wb,
                &mut self.gemm_ws,
            )
            .is_ok()
            {
                h_ok = (0..k_wb).all(|i| {
                    let d = self.h_chol[i * k_wb + i];
                    d * d > h_floor
                });
            }
            if !h_ok {
                self.h_chol[..d_len].copy_from_slice(&self.diag_backup[..d_len]);
            }
        }
        if !h_ok {
            for k in 0..k_wb {
                let rk = k * k_wb;
                let dot = dot_f64(&self.h_chol[rk..rk + k], &self.h_chol[rk..rk + k]);
                let mut diag = self.h_chol[rk + k] - dot;
                if !(diag > h_floor) {
                    diag = h_reg;
                    self.last_reg_pivots += 1;
                }
                let lkk = diag.sqrt();
                self.h_chol[rk + k] = lkk;
                let inv = 1.0 / lkk;
                for i in (k + 1)..k_wb {
                    let ri = i * k_wb;
                    let s = self.h_chol[ri + k]
                        - dot_f64(&self.h_chol[ri..ri + k], &self.h_chol[rk..rk + k]);
                    self.h_chol[ri + k] = s * inv;
                }
            }
        }
        true
    }

    /// Solves the coupled system (without iterative refinement):
    /// ```text
    /// M dy + A_u dx_u = rhs_y
    /// A_u^T dy - diag(inv_d_u) dx_u = rhs_u
    /// ```
    pub fn solve_raw(
        &mut self,
        rhs_y: &[f64],
        rhs_u: &[f64],
        dy_out: &mut [f64],
        dx_u_out: &mut [f64],
    ) {
        let m = self.m;
        // Permute RHS: perm_rhs[p] = rhs_y[perm[p]]
        for p in 0..m {
            self.perm_rhs[p] = rhs_y[self.perm[p]];
        }

        // Forward solve: L z0 = P rhs_y
        solve_forward_in_place(&self.supernodes, &self.l_values, &mut self.perm_rhs);

        let k_wb = self.woodbury_cols.len();
        if k_wb > 0 {
            // t = W^T z0 - rhs_u  (since W^T z0 = A_u^T M^{-1} rhs_y)
            for q in 0..k_wb {
                let wq = &self.w_t[q * m..(q + 1) * m];
                self.t_buf[q] = dot_f64(wq, &self.perm_rhs) - rhs_u[q];
            }

            // Solve H dx_u = t using L_H L_H^T.
            for i in 0..k_wb {
                let ri = i * k_wb;
                let s = self.t_buf[i] - dot_f64(&self.h_chol[ri..ri + i], &dx_u_out[..i]);
                dx_u_out[i] = s / self.h_chol[ri + i];
            }
            for i in (0..k_wb).rev() {
                let mut s = dx_u_out[i];
                for r in (i + 1)..k_wb {
                    s -= self.h_chol[r * k_wb + i] * dx_u_out[r];
                }
                dx_u_out[i] = s / self.h_chol[i * k_wb + i];
            }

            // z = z0 - W dx_u
            for q in 0..k_wb {
                let coeff = -dx_u_out[q];
                if coeff != 0.0 {
                    let wq = &self.w_t[q * m..(q + 1) * m];
                    axpy_f64(coeff, wq, &mut self.perm_rhs);
                }
            }
        }

        // Backward solve: L^T (P dy) = z
        solve_backward_in_place(&self.supernodes, &self.l_values, &mut self.perm_rhs);

        // Unpermute back to original row order: dy_out[perm[p]] = perm_rhs[p]
        for p in 0..m {
            dy_out[self.perm[p]] = self.perm_rhs[p];
        }
    }

    /// Solves the exact (unregularized) normal equations with up to `max_ir_steps`
    /// steps of iterative refinement to remove regularization shift and cancellation error.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_refined(
        &mut self,
        csc: &CscMatrix,
        d_full: &[f64],
        inv_d_u_true: &[f64],
        rhs_y: &[f64],
        rhs_u: &[f64],
        dy_out: &mut [f64],
        dx_u_out: &mut [f64],
        max_ir_steps: usize,
    ) {
        self.solve_raw(rhs_y, rhs_u, dy_out, dx_u_out);
        if max_ir_steps == 0 {
            return;
        }

        let k_wb = self.woodbury_cols.len();
        let rhs_norm = max_abs(rhs_y).max(max_abs(rhs_u)).max(1.0);
        let mut best_res = self.compute_exact_residual(
            csc,
            d_full,
            inv_d_u_true,
            rhs_y,
            rhs_u,
            dy_out,
            dx_u_out,
        );

        for _ in 0..max_ir_steps {
            if best_res <= 1e-13 * rhs_norm {
                break;
            }
            let res_y_snap = core::mem::take(&mut self.ir_res_y);
            let res_u_snap = core::mem::take(&mut self.ir_res_u);
            let mut ddy = core::mem::take(&mut self.ir_ddy);
            let mut ddx_u = core::mem::take(&mut self.ir_ddx_u);

            self.solve_raw(&res_y_snap, &res_u_snap, &mut ddy, &mut ddx_u);

            for i in 0..self.m {
                dy_out[i] += ddy[i];
            }
            for q in 0..k_wb {
                dx_u_out[q] += ddx_u[q];
            }

            self.ir_res_y = res_y_snap;
            self.ir_res_u = res_u_snap;

            let new_res = self.compute_exact_residual(
                csc,
                d_full,
                inv_d_u_true,
                rhs_y,
                rhs_u,
                dy_out,
                dx_u_out,
            );

            if new_res < best_res * 0.95 {
                best_res = new_res;
                self.ir_ddy = ddy;
                self.ir_ddx_u = ddx_u;
            } else {
                for i in 0..self.m {
                    dy_out[i] -= ddy[i];
                }
                for q in 0..k_wb {
                    dx_u_out[q] -= ddx_u[q];
                }
                self.ir_ddy = ddy;
                self.ir_ddx_u = ddx_u;
                break;
            }
        }
    }

    /// Computes exact unregularized residual into `self.ir_res_y` and `self.ir_res_u`,
    /// returning its infinity norm.
    #[allow(clippy::too_many_arguments)]
    fn compute_exact_residual(
        &mut self,
        csc: &CscMatrix,
        d_full: &[f64],
        inv_d_u_true: &[f64],
        rhs_y: &[f64],
        rhs_u: &[f64],
        dy: &[f64],
        dx_u: &[f64],
    ) -> f64 {
        let k_wb = self.woodbury_cols.len();
        self.ir_res_y.copy_from_slice(rhs_y);

        // Subtract A_s * (D_s * (A_s^T dy))
        for pc in &self.sparse_cols {
            let j = pc.orig_col;
            let dj = d_full[j];
            if dj == 0.0 {
                continue;
            }
            let (rows, vals) = csc.col(j);
            let dot = if rows.len() >= 8 {
                sparse_dot_f64(rows, vals, dy)
            } else {
                let mut s = 0.0;
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    s += v * dy[r as usize];
                }
                s
            };
            let scaled = dj * dot;
            if scaled != 0.0 {
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    self.ir_res_y[r as usize] -= v * scaled;
                }
            }
        }

        // Subtract A_u * dx_u and compute res_u = rhs_u - (A_u^T dy - inv_d_u_true * dx_u)
        for q in 0..k_wb {
            let rows = &self.woodbury_cols[q].rows;
            let vals = &self.woodbury_cols[q].vals;
            let xq = dx_u[q];
            let mut aty = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let ru = r as usize;
                self.ir_res_y[ru] -= v * xq;
                aty += v * dy[ru];
            }
            self.ir_res_u[q] = rhs_u[q] - (aty - inv_d_u_true[q] * xq);
        }

        max_abs(&self.ir_res_y).max(max_abs(&self.ir_res_u))
    }
}

/// Cache-linear destination-grouped gather assembly over `asm_dst[d_lo..d_hi]`.
/// Returns `false` if `deadline` (or shared `cancel` flag) triggered early abort.
#[allow(clippy::too_many_arguments)]
#[inline]
fn assemble_dst_range(
    d_lo: usize,
    d_hi: usize,
    base_off: usize,
    asm_dst: &[u32],
    asm_ptr: &[u32],
    asm_col: &[u32],
    asm_prod: &[f64],
    d_full: &[f64],
    l_slice: &mut [f64],
    deadline: Option<Instant>,
    cancel: Option<&AtomicBool>,
) -> bool {
    for d_idx in d_lo..d_hi {
        if (d_idx & 4095) == 0 {
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    return false;
                }
            }
            if deadline_exceeded(deadline) {
                return false;
            }
        }
        let p0 = asm_ptr[d_idx] as usize;
        let p1 = asm_ptr[d_idx + 1] as usize;
        let len = p1 - p0;
        let sum = if len == 1 {
            d_full[asm_col[p0] as usize] * asm_prod[p0]
        } else if len >= 8 {
            sparse_dot_f64(&asm_col[p0..p1], &asm_prod[p0..p1], d_full)
        } else {
            let mut acc = 0.0f64;
            for idx in p0..p1 {
                acc += d_full[asm_col[idx] as usize] * asm_prod[idx];
            }
            acc
        };
        l_slice[(asm_dst[d_idx] as usize) - base_off] = sum;
    }
    true
}

/// Blocked regularized dense Cholesky on an `n x n` lower triangle (row-major, stride `n`).
/// Uses `CHOL_NB = 48` blocks + `nm_simd::dsyrk_lower_with_workspace` so regularized pivots
/// never force a scalar unblocked fallback on the whole supernode!
/// Returns `None` if `deadline` expires before completion.
#[allow(clippy::too_many_arguments)]
fn cholesky_diag_block_regularized(
    panel: &mut [f64],
    n: usize,
    orig_diag: &[f64],
    piv_floor: f64,
    reg_flags: &mut [bool],
    panel_buf: &mut Vec<f64>,
    gemm_ws: &mut GemmWorkspace,
    threads: usize,
    deadline: Option<Instant>,
) -> Option<usize> {
    let mut n_reg = 0usize;

    for k0 in (0..n).step_by(CHOL_NB) {
        if k0 > 0 && deadline_exceeded(deadline) {
            return None;
        }
        let kb = (n - k0).min(CHOL_NB);
        let mut any_reg_blk = false;

        // 1. Unblocked regularized Cholesky on `kb x kb` diagonal block.
        for k in 0..kb {
            let gk = k0 + k;
            let row_gk = gk * n + k0;
            let dot = dot_f64(&panel[row_gk..row_gk + k], &panel[row_gk..row_gk + k]);
            let diag = panel[gk * n + gk] - dot;
            let dep_thresh = (1e-14 * orig_diag[gk].min(1.0)).max(piv_floor);
            if !(diag > dep_thresh) {
                panel[gk * n + gk] = BIG_PIVOT;
                for i in (k + 1)..kb {
                    panel[(k0 + i) * n + gk] = 0.0;
                }
                reg_flags[gk] = true;
                any_reg_blk = true;
                n_reg += 1;
            } else {
                let lkk = diag.sqrt();
                panel[gk * n + gk] = lkk;
                let inv_lkk = 1.0 / lkk;
                for i in (k + 1)..kb {
                    let gi = k0 + i;
                    let row_gi = gi * n + k0;
                    let s = panel[gi * n + gk]
                        - dot_f64(&panel[row_gi..row_gi + k], &panel[row_gk..row_gk + k]);
                    panel[gi * n + gk] = s * inv_lkk;
                }
            }
        }

        let rem = n - (k0 + kb);
        if rem == 0 {
            break;
        }

        // 2. Solve lower strip `L_21_sub = A_21_sub * L_11_sub^{-T}` and pack into `panel_buf`.
        let need = rem * kb;
        if panel_buf.len() < need {
            panel_buf.resize(need, 0.0);
        }
        let mut inv_d = [0.0f64; CHOL_NB];
        for k in 0..kb {
            inv_d[k] = 1.0 / panel[(k0 + k) * n + (k0 + k)];
        }
        let row0 = k0 + kb;
        for i in 0..rem {
            let gi = row0 + i;
            let row_gi = gi * n + k0;
            for k in 0..kb {
                let gk = k0 + k;
                if any_reg_blk && reg_flags[gk] {
                    panel[row_gi + k] = 0.0;
                } else {
                    let row_gk = gk * n + k0;
                    let s = panel[row_gi + k]
                        - dot_f64(&panel[row_gi..row_gi + k], &panel[row_gk..row_gk + k]);
                    panel[row_gi + k] = s * inv_d[k];
                }
            }
            panel_buf[i * kb..(i + 1) * kb].copy_from_slice(&panel[row_gi..row_gi + kb]);
        }

        // 3. Trailing Schur update `A_22 -= L_21_sub * L_21_sub^T` via AVX-512 `dsyrk_lower`.
        let trailing_off = row0 * n + row0;
        let syrk_flops = rem * rem * kb;
        if threads > 1 && rem >= 256 && syrk_flops >= 8_000_000 {
            parallel_dsyrk_lower(
                threads,
                rem,
                kb,
                -1.0,
                &panel_buf[..need],
                kb,
                1.0,
                &mut panel[trailing_off..],
                n,
            );
        } else {
            dsyrk_lower_with_workspace(
                rem,
                kb,
                -1.0,
                &panel_buf[..need],
                kb,
                1.0,
                &mut panel[trailing_off..],
                n,
                gemm_ws,
            );
        }
    }

    Some(n_reg)
}

/// Blocked BLAS-3 right-looking triangular solve: `X <- X * L^{-T}`
/// where `X` is `rows x w` (stride `w`) and `L` is `w x w` lower triangular (stride `w`).
/// Returns `false` if `deadline` expires before completion.
#[allow(clippy::too_many_arguments)]
fn trsm_panel_right_t(
    rows: usize,
    w: usize,
    l: &[f64],
    x: &mut [f64],
    any_reg: bool,
    reg_flags: &[bool],
    l_sub_t: &mut Vec<f64>,
    x_strip: &mut Vec<f64>,
    gemm_ws: &mut GemmWorkspace,
    deadline: Option<Instant>,
) -> bool {
    let mut inv_d = [0.0f64; TRSM_NB];

    for k0 in (0..w).step_by(TRSM_NB) {
        if k0 > 0 && deadline_exceeded(deadline) {
            return false;
        }
        let kb = (w - k0).min(TRSM_NB);
        for k in 0..kb {
            inv_d[k] = 1.0 / l[(k0 + k) * w + (k0 + k)];
        }

        // 1. Solve `X[:, k0..k0+kb] <- X[:, k0..k0+kb] * L[k0..k0+kb, k0..k0+kb]^{-T}`.
        for r in 0..rows {
            let rx = r * w + k0;
            for k in 0..kb {
                if any_reg && reg_flags[k0 + k] {
                    x[rx + k] = 0.0;
                    continue;
                }
                let rk = (k0 + k) * w + k0;
                let s = x[rx + k] - dot_f64(&x[rx..rx + k], &l[rk..rk + k]);
                x[rx + k] = s * inv_d[k];
            }
        }

        let rem_w = w - (k0 + kb);
        if rem_w == 0 {
            break;
        }

        // 2. BLAS-3 update `X[:, k0+kb..w] -= X[:, k0..k0+kb] * L[k0+kb..w, k0..k0+kb]^T`.
        let lt_need = kb * rem_w;
        if l_sub_t.len() < lt_need {
            l_sub_t.resize(lt_need, 0.0);
        }
        for i in 0..rem_w {
            let src = &l[(k0 + kb + i) * w + k0..(k0 + kb + i) * w + k0 + kb];
            for p in 0..kb {
                l_sub_t[p * rem_w + i] = src[p];
            }
        }

        let xs_need = rows * kb;
        if x_strip.len() < xs_need {
            x_strip.resize(xs_need, 0.0);
        }
        for r in 0..rows {
            x_strip[r * kb..(r + 1) * kb].copy_from_slice(&x[r * w + k0..r * w + k0 + kb]);
        }

        dgemm_nn_with_workspace(
            rows,
            rem_w,
            kb,
            -1.0,
            &x_strip[..xs_need],
            kb,
            &l_sub_t[..lt_need],
            rem_w,
            1.0,
            &mut x[k0 + kb..],
            w,
            gemm_ws,
        );
    }
    true
}

/// Multi-threaded row-partitioned blocked BLAS-3 TRSM `X <- X * L^{-T}`.
#[allow(clippy::too_many_arguments)]
fn parallel_trsm_panel_right_t(
    threads: usize,
    rows: usize,
    w: usize,
    l: &[f64],
    x: &mut [f64],
    any_reg: bool,
    reg_flags: &[bool],
    deadline: Option<Instant>,
) -> bool {
    let n_threads = threads.min(rows / 32).max(1);
    let rows_per_t = rows.div_ceil(n_threads);
    let timed_out = AtomicBool::new(false);
    let timed_out_ref = &timed_out;

    std::thread::scope(|scope| {
        for chunk in x.chunks_mut(rows_per_t * w) {
            let rows_c = chunk.len() / w;
            scope.spawn(move || {
                let mut l_sub_t = Vec::new();
                let mut x_strip = Vec::new();
                let mut ws = GemmWorkspace::new();
                if !trsm_panel_right_t(
                    rows_c,
                    w,
                    l,
                    chunk,
                    any_reg,
                    reg_flags,
                    &mut l_sub_t,
                    &mut x_strip,
                    &mut ws,
                    deadline,
                ) {
                    timed_out_ref.store(true, Ordering::Relaxed);
                }
            });
        }
    });
    !timed_out.load(Ordering::Relaxed)
}

/// Multi-threaded row-partitioned `dgemm_nn` (`C = beta * C + alpha * A * B`).
#[allow(clippy::too_many_arguments)]
fn parallel_dgemm_nn(
    threads: usize,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    let n_threads = threads.min(m / 32).max(1);
    // Align chunk height to 8 rows so every thread hits clean 8-row AVX-512 strips.
    let rows_per_t = m.div_ceil(n_threads).div_ceil(8) * 8;

    let mut rem_c: &mut [f64] = c;
    let mut r0 = 0usize;
    std::thread::scope(|scope| {
        while r0 < m {
            let r1 = (r0 + rows_per_t).min(m);
            let mc = r1 - r0;
            let a_slice = &a[r0 * lda..(r1 - 1) * lda + k];
            let (c_slice, rest) = if r1 < m {
                rem_c.split_at_mut(mc * ldc)
            } else {
                let len = rem_c.len();
                rem_c.split_at_mut(len)
            };
            rem_c = rest;
            r0 = r1;

            scope.spawn(move || {
                let mut ws = GemmWorkspace::new();
                dgemm_nn_with_workspace(mc, n, k, alpha, a_slice, lda, b, ldb, beta, c_slice, ldc, &mut ws);
            });
        }
    });
}

/// Multi-threaded area-balanced `dsyrk_lower` (`C_lower = beta * C_lower + alpha * A * A^T`).
#[allow(clippy::too_many_arguments)]
fn parallel_dsyrk_lower(
    threads: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    let n_threads = threads.min(n / 48).max(1);
    if n_threads <= 1 {
        let mut ws = GemmWorkspace::new();
        dsyrk_lower_with_workspace(n, k, alpha, a, lda, beta, c, ldc, &mut ws);
        return;
    }

    // Equal-area triangular band splits: r_t = round(n * sqrt(t / T)), rounded to multiple of 8.
    let mut cuts: Vec<usize> = Vec::with_capacity(n_threads + 1);
    cuts.push(0);
    for t in 1..n_threads {
        let frac = (t as f64) / (n_threads as f64);
        let r = (((n as f64) * frac.sqrt()).round() as usize / 8) * 8;
        if r > *cuts.last().unwrap() && r < n {
            cuts.push(r);
        }
    }
    cuts.push(n);

    // Pre-transpose `A` (`n x k`) -> `a_t` (`k x n`) once for off-diagonal band DGEMMs.
    let mut a_t = vec![0.0f64; k * n];
    transpose_into(a, n, k, &mut a_t);
    let a_t_ref = &a_t;

    let mut rem_c: &mut [f64] = c;
    std::thread::scope(|scope| {
        for b in 0..cuts.len() - 1 {
            let r0 = cuts[b];
            let r1 = cuts[b + 1];
            let rows_c = r1 - r0;
            let (c_band, rest) = if r1 < n {
                rem_c.split_at_mut(rows_c * ldc)
            } else {
                let len = rem_c.len();
                rem_c.split_at_mut(len)
            };
            rem_c = rest;
            let a_band = &a[r0 * lda..(r1 - 1) * lda + k];

            scope.spawn(move || {
                let mut ws = GemmWorkspace::new();
                // 1. Off-diagonal rectangle `[r0..r1) x [0..r0)`: `C_band[:, 0..r0] += alpha * A_band * A[0..r0]^T`.
                if r0 > 0 {
                    dgemm_nn_with_workspace(
                        rows_c,
                        r0,
                        k,
                        alpha,
                        a_band,
                        lda,
                        a_t_ref,
                        n,
                        beta,
                        c_band,
                        ldc,
                        &mut ws,
                    );
                }
                // 2. Diagonal lower triangle `[r0..r1) x [r0..r1)`.
                dsyrk_lower_with_workspace(
                    rows_c,
                    k,
                    alpha,
                    a_band,
                    lda,
                    beta,
                    &mut c_band[r0..],
                    ldc,
                    &mut ws,
                );
            });
        }
    });
}

/// Solves a batch of `nb` (`1 <= nb <= 8`) Woodbury RHS columns `L Z = P A_u[:, q0..q0+nb]`
/// simultaneously using an interleaved `m x 8` cache-line-aligned layout and AVX-512 BLAS-3.
#[allow(clippy::too_many_arguments)]
fn solve_woodbury_batch_8(
    m: usize,
    supernodes: &[Supernode],
    l_values: &[f64],
    inv_perm: &[usize],
    cols: &[SparseCol],
    rhs_blk: &mut [f64],
    tmp_blk: &mut Vec<f64>,
    gemm_ws: &mut GemmWorkspace,
    w_t_dst: &mut [f64],
) {
    let nb = cols.len();
    debug_assert!(nb >= 1 && nb <= 8);
    rhs_blk[..m * 8].fill(0.0);

    for (b, col) in cols.iter().enumerate() {
        for (&r, &v) in col.rows.iter().zip(col.vals.iter()) {
            rhs_blk[inv_perm[r as usize] * 8 + b] = v;
        }
    }

    for sup in supernodes {
        let c0 = sup.col_start;
        let w = sup.width;
        let h = sup.row_idx.len();
        let base = sup.panel_offset;

        if w == 1 {
            let inv_l00 = 1.0 / l_values[base];
            let z_off = c0 * 8;
            let mut z0 = [0.0f64; 8];
            for b in 0..8 {
                let v = rhs_blk[z_off + b] * inv_l00;
                rhs_blk[z_off + b] = v;
                z0[b] = v;
            }
            for r in 1..h {
                let lv = l_values[base + r];
                let row_off = (sup.row_idx[r] as usize) * 8;
                let dst = &mut rhs_blk[row_off..row_off + 8];
                for b in 0..8 {
                    dst[b] -= lv * z0[b];
                }
            }
        } else {
            // Solve L_11 Z_1 = rhs_blk[c0..c0+w, 0..8].
            for k in 0..w {
                let rk = base + k * w;
                let inv_lkk = 1.0 / l_values[rk + k];
                let mut acc = [0.0f64; 8];
                let dst_k = (c0 + k) * 8;
                acc.copy_from_slice(&rhs_blk[dst_k..dst_k + 8]);
                for j in 0..k {
                    let lj = l_values[rk + j];
                    let zj = &rhs_blk[(c0 + j) * 8..(c0 + j) * 8 + 8];
                    for b in 0..8 {
                        acc[b] -= lj * zj[b];
                    }
                }
                for b in 0..8 {
                    rhs_blk[dst_k + b] = acc[b] * inv_lkk;
                }
            }

            // Update trailing rows: rhs_blk[row, 0..8] -= L_21 * Z_1.
            let rem = h - w;
            if rem >= 8 && w >= 8 {
                let need = rem * 8;
                if tmp_blk.len() < need {
                    tmp_blk.resize(need, 0.0);
                }
                dgemm_nn_with_workspace(
                    rem,
                    8,
                    w,
                    1.0,
                    &l_values[base + w * w..base + h * w],
                    w,
                    &rhs_blk[c0 * 8..(c0 + w) * 8],
                    8,
                    0.0,
                    &mut tmp_blk[..need],
                    8,
                    gemm_ws,
                );
                for i in 0..rem {
                    let row_off = (sup.row_idx[w + i] as usize) * 8;
                    let src = &tmp_blk[i * 8..(i + 1) * 8];
                    let dst = &mut rhs_blk[row_off..row_off + 8];
                    for b in 0..8 {
                        dst[b] -= src[b];
                    }
                }
            } else {
                for r in w..h {
                    let rr = base + r * w;
                    let mut acc = [0.0f64; 8];
                    for k in 0..w {
                        let lk = l_values[rr + k];
                        let zk = &rhs_blk[(c0 + k) * 8..(c0 + k) * 8 + 8];
                        for b in 0..8 {
                            acc[b] += lk * zk[b];
                        }
                    }
                    let row_off = (sup.row_idx[r] as usize) * 8;
                    let dst = &mut rhs_blk[row_off..row_off + 8];
                    for b in 0..8 {
                        dst[b] -= acc[b];
                    }
                }
            }
        }
    }

    // De-interleave `m x 8` block into `nb` contiguous rows of `W^T`.
    for b in 0..nb {
        let row_dst = &mut w_t_dst[b * m..(b + 1) * m];
        for r in 0..m {
            row_dst[r] = rhs_blk[r * 8 + b];
        }
    }
}

/// Forward triangular solve `L z = rhs` in-place in permuted coordinates.
fn solve_forward_in_place(supernodes: &[Supernode], l_values: &[f64], rhs: &mut [f64]) {
    for sup in supernodes {
        let c0 = sup.col_start;
        let w = sup.width;
        let h = sup.row_idx.len();
        let base = sup.panel_offset;

        if w == 1 {
            let z0 = rhs[c0] / l_values[base];
            rhs[c0] = z0;
            if z0 != 0.0 {
                for r in 1..h {
                    let row = sup.row_idx[r] as usize;
                    rhs[row] -= l_values[base + r] * z0;
                }
            }
        } else {
            // Solve L_11 z[c0..c0+w] = rhs[c0..c0+w]
            for k in 0..w {
                let rk = base + k * w;
                let s = rhs[c0 + k] - dot_f64(&l_values[rk..rk + k], &rhs[c0..c0 + k]);
                rhs[c0 + k] = s / l_values[rk + k];
            }
            // Update trailing rows: rhs[row] -= L_21[r, :] . z[c0..c0+w]
            let z_slice_off = c0;
            for r in w..h {
                let row = sup.row_idx[r] as usize;
                let rr = base + r * w;
                let dot = dot_f64(&l_values[rr..rr + w], &rhs[z_slice_off..z_slice_off + w]);
                rhs[row] -= dot;
            }
        }
    }
}

/// Backward triangular solve `L^T x = z` in-place in permuted coordinates.
fn solve_backward_in_place(supernodes: &[Supernode], l_values: &[f64], rhs: &mut [f64]) {
    for sup in supernodes.iter().rev() {
        let c0 = sup.col_start;
        let w = sup.width;
        let h = sup.row_idx.len();
        let base = sup.panel_offset;

        if w == 1 {
            let mut sum = rhs[c0];
            for r in 1..h {
                let row = sup.row_idx[r] as usize;
                sum -= l_values[base + r] * rhs[row];
            }
            rhs[c0] = sum / l_values[base];
        } else {
            // Accumulate -L_21^T * x[trailing] into rhs[c0..c0+w]
            for r in w..h {
                let row = sup.row_idx[r] as usize;
                let xr = rhs[row];
                if xr != 0.0 {
                    let rr = base + r * w;
                    axpy_f64(-xr, &l_values[rr..rr + w], &mut rhs[c0..c0 + w]);
                }
            }
            // Solve L_11^T x[c0..c0+w] = rhs[c0..c0+w]
            for k in (0..w).rev() {
                let mut sum = rhs[c0 + k];
                for i in (k + 1)..w {
                    sum -= l_values[base + i * w + k] * rhs[c0 + i];
                }
                rhs[c0 + k] = sum / l_values[base + k * w + k];
            }
        }
    }
}

/// Cache-friendly transpose of row-major `rows x cols` matrix `src` into `cols x rows` `dst`.
#[inline]
fn transpose_into(src: &[f64], rows: usize, cols: usize, dst: &mut [f64]) {
    const BLK: usize = 16;
    let mut r0 = 0usize;
    while r0 < rows {
        let r1 = (r0 + BLK).min(rows);
        let mut c0 = 0usize;
        while c0 < cols {
            let c1 = (c0 + BLK).min(cols);
            for i in r0..r1 {
                let s_off = i * cols;
                for j in c0..c1 {
                    dst[j * rows + i] = src[s_off + j];
                }
            }
            c0 = c1;
        }
        r0 = r1;
    }
}

/// Returns `true` iff every element of strictly sorted `sub` appears in strictly sorted `sup`
/// (with `sub` non-empty so disconnected components are never merged).
#[inline]
fn is_sorted_subset(sub: &[u32], sup: &[u32]) -> bool {
    if sub.is_empty() || sub.len() > sup.len() {
        return false;
    }
    let mut j = 0usize;
    let n_sup = sup.len();
    for &x in sub {
        while j < n_sup && sup[j] < x {
            j += 1;
        }
        if j >= n_sup || sup[j] != x {
            return false;
        }
        j += 1;
    }
    true
}

/// Ascending-subtree-size DFS postordering of the elimination forest.
fn postorder_etree_asc_subtree(n: usize, parent: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut roots: Vec<usize> = Vec::new();
    let mut sub_size = vec![1usize; n];

    for i in 0..n {
        let p = parent[i];
        if p == NONE {
            roots.push(i);
        } else {
            children[p].push(i);
            sub_size[p] += sub_size[i];
        }
    }

    for ch in &mut children {
        if ch.len() > 1 {
            ch.sort_unstable_by_key(|&c| sub_size[c]);
        }
    }
    if roots.len() > 1 {
        roots.sort_unstable_by_key(|&r| sub_size[r]);
    }

    let mut post = Vec::with_capacity(n);
    let mut stack: Vec<(usize, bool)> = Vec::with_capacity(n);
    for &r in roots.iter().rev() {
        stack.push((r, false));
    }
    while let Some((u, expanded)) = stack.pop() {
        if expanded {
            post.push(u);
        } else {
            stack.push((u, true));
            for &c in children[u].iter().rev() {
                stack.push((c, false));
            }
        }
    }
    debug_assert_eq!(post.len(), n);

    let mut inv_post = vec![0usize; n];
    for (new_p, &old_p) in post.iter().enumerate() {
        inv_post[old_p] = new_p;
    }
    (post, inv_post)
}

#[inline]
fn max_abs(v: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}
