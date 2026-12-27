//! Weisfeiler-Leman (1-WL) equitable partition refinement, bounded McKay/bliss-style
//! automorphism search, exact MILP automorphism verification, and variable orbit decomposition.

use std::collections::VecDeque;
use std::time::Instant;

use nm_core::{CscMatrix, MipProblem};

use crate::graph::{approx_eq_bound, approx_eq_val, BipartiteSymGraph};
use crate::SymmetryConfig;

/// Disjoint-set (Union-Find) data structure for maintaining variable orbits.
#[derive(Debug, Clone)]
pub struct UnionFind {
    parent: Vec<u32>,
    rank: Vec<u8>,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n as u32).collect(),
            rank: vec![0u8; n],
        }
    }

    #[inline]
    pub fn find(&mut self, mut x: u32) -> u32 {
        let mut root = x;
        while self.parent[root as usize] != root {
            root = self.parent[root as usize];
        }
        while self.parent[x as usize] != root {
            let next = self.parent[x as usize];
            self.parent[x as usize] = root;
            x = next;
        }
        root
    }

    #[inline]
    pub fn union(&mut self, a: u32, b: u32) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        let rka = self.rank[ra as usize];
        let rkb = self.rank[rb as usize];
        if rka < rkb {
            self.parent[ra as usize] = rb;
        } else if rka > rkb {
            self.parent[rb as usize] = ra;
        } else {
            self.parent[rb as usize] = ra;
            self.rank[ra as usize] = rka + 1;
        }
        true
    }

    #[inline]
    pub fn same(&mut self, a: u32, b: u32) -> bool {
        self.find(a) == self.find(b)
    }

    /// Extracts all non-trivial orbits (size >= 2) sorted deterministically by smallest member.
    pub fn non_trivial_orbits(&mut self) -> Vec<Vec<u32>> {
        let n = self.parent.len();
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..n as u32 {
            let r = self.find(i) as usize;
            buckets[r].push(i);
        }
        let mut orbits: Vec<Vec<u32>> = buckets
            .into_iter()
            .filter(|b| b.len() >= 2)
            .collect();
        orbits.sort_unstable_by_key(|o| o[0]);
        orbits
    }
}

/// Verified formulation automorphism `g = (pi_c, pi_r)` of a MILP, stored sparsely.
///
/// Only moved columns (`pi_c(j) != j`) and moved rows (`pi_r(i) != i`) are stored,
/// sorted ascending by domain index.
///
/// Left action on a primal solution `x`: `g(x)[pi_c(j)] = x[j]`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Automorphism {
    /// Sorted `(j, pi_c(j))` pairs for all `j` with `pi_c(j) != j`.
    pub col_support: Vec<(u32, u32)>,
    /// Sorted `(i, pi_r(i))` pairs for all `i` with `pi_r(i) != i`.
    pub row_support: Vec<(u32, u32)>,
}

impl Automorphism {
    /// Constructs a sparse `Automorphism` from full column and row permutation arrays.
    pub fn from_full(col_perm: &[u32], row_perm: &[u32]) -> Self {
        let mut col_support = Vec::new();
        for (j, &img) in col_perm.iter().enumerate() {
            if img != j as u32 {
                col_support.push((j as u32, img));
            }
        }
        let mut row_support = Vec::new();
        for (i, &img) in row_perm.iter().enumerate() {
            if img != i as u32 {
                row_support.push((i as u32, img));
            }
        }
        Self {
            col_support,
            row_support,
        }
    }

    /// Returns true if the column permutation is the identity.
    #[inline]
    pub fn is_col_identity(&self) -> bool {
        self.col_support.is_empty()
    }

    /// Number of columns moved by this automorphism.
    #[inline]
    pub fn col_support_len(&self) -> usize {
        self.col_support.len()
    }

    /// Returns `pi_c(j)` in `O(log |col_support|)` time.
    #[inline]
    pub fn image_col(&self, j: u32) -> u32 {
        match self.col_support.binary_search_by_key(&j, |&(k, _)| k) {
            Ok(pos) => self.col_support[pos].1,
            Err(_) => j,
        }
    }

    /// Returns `pi_r(i)` in `O(log |row_support|)` time.
    #[inline]
    pub fn image_row(&self, i: u32) -> u32 {
        match self.row_support.binary_search_by_key(&i, |&(k, _)| k) {
            Ok(pos) => self.row_support[pos].1,
            Err(_) => i,
        }
    }

    /// Returns true if `pi_c^2 == id` (every nontrivial column cycle has length 2).
    pub fn is_col_involution(&self) -> bool {
        if self.col_support.is_empty() {
            return false;
        }
        for &(j, img) in &self.col_support {
            if self.image_col(img) != j {
                return false;
            }
        }
        true
    }

    /// If this automorphism is a pure single-column transposition `(u <-> v)` fixing all
    /// other columns, returns `Some((min(u, v), max(u, v)))`.
    pub fn as_pure_col_transposition(&self) -> Option<(u32, u32)> {
        if self.col_support.len() == 2 {
            let (a, b) = self.col_support[0];
            let (c, d) = self.col_support[1];
            if b == c && d == a && a < b {
                return Some((a, b));
            }
        }
        None
    }

    /// Decomposes the nontrivial column permutation into disjoint cycles, each rotated to
    /// start at its minimum element.
    pub fn col_cycles(&self) -> Vec<Vec<u32>> {
        let m = self.col_support.len();
        let mut visited = vec![false; m];
        let mut cycles = Vec::new();
        for start_idx in 0..m {
            if visited[start_idx] {
                continue;
            }
            let start_v = self.col_support[start_idx].0;
            let mut cyc = vec![start_v];
            visited[start_idx] = true;
            let mut cur = self.col_support[start_idx].1;
            while cur != start_v {
                cyc.push(cur);
                if let Ok(idx) = self.col_support.binary_search_by_key(&cur, |&(k, _)| k) {
                    visited[idx] = true;
                    cur = self.col_support[idx].1;
                } else {
                    break;
                }
            }
            if cyc.len() >= 2 {
                cycles.push(cyc);
            }
        }
        cycles
    }

    /// Returns the inverse automorphism `g^{-1}`.
    pub fn inverse(&self) -> Self {
        let mut col_support: Vec<(u32, u32)> =
            self.col_support.iter().map(|&(a, b)| (b, a)).collect();
        col_support.sort_unstable_by_key(|&(a, _)| a);
        let mut row_support: Vec<(u32, u32)> =
            self.row_support.iter().map(|&(a, b)| (b, a)).collect();
        row_support.sort_unstable_by_key(|&(a, _)| a);
        Self {
            col_support,
            row_support,
        }
    }

    /// Computes the composition `self o other`, i.e., `(self o other)(x) = self(other(x))`.
    pub fn compose(&self, other: &Self) -> Self {
        let col_support = compose_sparse(&self.col_support, &other.col_support);
        let row_support = compose_sparse(&self.row_support, &other.row_support);
        Self {
            col_support,
            row_support,
        }
    }

    /// Computes the conjugate `by o self o by^{-1}`.
    pub fn conjugate_by(&self, by: &Self) -> Self {
        let by_inv = by.inverse();
        by.compose(&self.compose(&by_inv))
    }

    /// Applies this automorphism to a primal vector `x`, returning `y` with `y[pi_c(j)] = x[j]`.
    pub fn apply_to_primal(&self, x: &[f64]) -> Vec<f64> {
        let mut y = x.to_vec();
        for &(j, img) in &self.col_support {
            y[img as usize] = x[j as usize];
        }
        y
    }
}

fn compose_sparse(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    // Domain of a o b is a subset of union(domain(a), domain(b)).
    let mut keys = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let ka = a[i].0;
        let kb = b[j].0;
        if ka < kb {
            keys.push(ka);
            i += 1;
        } else if kb < ka {
            keys.push(kb);
            j += 1;
        } else {
            keys.push(ka);
            i += 1;
            j += 1;
        }
    }
    while i < a.len() {
        keys.push(a[i].0);
        i += 1;
    }
    while j < b.len() {
        keys.push(b[j].0);
        j += 1;
    }

    let eval = |s: &[(u32, u32)], k: u32| -> u32 {
        match s.binary_search_by_key(&k, |&(x, _)| x) {
            Ok(p) => s[p].1,
            Err(_) => k,
        }
    };

    let mut out = Vec::with_capacity(keys.len());
    for k in keys {
        let img = eval(a, eval(b, k));
        if img != k {
            out.push((k, img));
        }
    }
    out
}

/// Explicitly verifies that a full permutation pair `(col_perm, row_perm)` is an EXACT
/// formulation automorphism of `mip` under tolerance `tol`.
///
/// Verifies ALL MILP fields:
/// 1. `col_perm` is a bijection on `0..n_cols` and `row_perm` is a bijection on `0..n_rows`.
/// 2. For every column `j`: `var_types`, `obj`, `lower`, `upper` match `col_perm[j]`.
/// 3. For every row `i`: `row_sense`, `rhs`, `range_val`, and `(row_lo, row_hi)` match `row_perm[i]`.
/// 4. For every `(i, j)`: `A[row_perm[i], col_perm[j]] == A[i, j]` within `tol` (including exact
///    match of nonzero structure).
pub fn verify_full_permutation(
    mip: &MipProblem,
    col_perm: &[u32],
    row_perm: &[u32],
    tol: f64,
) -> bool {
    let n_cols = mip.n_cols();
    let n_rows = mip.n_rows();
    if col_perm.len() != n_cols || row_perm.len() != n_rows {
        return false;
    }

    // 1. Verify bijections.
    let mut seen_col = vec![false; n_cols];
    for &img in col_perm {
        let idx = img as usize;
        if idx >= n_cols || seen_col[idx] {
            return false;
        }
        seen_col[idx] = true;
    }
    let mut seen_row = vec![false; n_rows];
    for &img in row_perm {
        let idx = img as usize;
        if idx >= n_rows || seen_row[idx] {
            return false;
        }
        seen_row[idx] = true;
    }

    // 2. Verify column attributes.
    for j in 0..n_cols {
        let j2 = col_perm[j] as usize;
        if mip.var_types[j] != mip.var_types[j2] {
            return false;
        }
        if !approx_eq_val(mip.lp.obj[j], mip.lp.obj[j2], tol) {
            return false;
        }
        if !approx_eq_bound(mip.lp.lower[j], mip.lp.lower[j2], tol) {
            return false;
        }
        if !approx_eq_bound(mip.lp.upper[j], mip.lp.upper[j2], tol) {
            return false;
        }
    }

    // 3. Verify row attributes.
    for i in 0..n_rows {
        let i2 = row_perm[i] as usize;
        if mip.lp.row_sense[i] != mip.lp.row_sense[i2] {
            return false;
        }
        if !approx_eq_val(mip.lp.rhs[i], mip.lp.rhs[i2], tol) {
            return false;
        }
        if !approx_eq_val(mip.lp.range_val[i], mip.lp.range_val[i2], tol) {
            return false;
        }
        let (lo1, hi1) = mip.lp.row_bounds(i);
        let (lo2, hi2) = mip.lp.row_bounds(i2);
        if !approx_eq_bound(lo1, lo2, tol) || !approx_eq_bound(hi1, hi2, tol) {
            return false;
        }
    }

    // 4. Verify matrix entries A[row_perm[i], col_perm[j]] == A[i, j].
    let clean_owned: Option<CscMatrix> = if mip.lp.csc.is_sorted_and_unique()
        && !mip.lp.csc.values.iter().any(|&v| v == 0.0)
    {
        None
    } else {
        let mut copy = mip.lp.csc.clone();
        copy.sort_and_dedup(0.0);
        Some(copy)
    };
    let csc = clean_owned.as_ref().unwrap_or(&mip.lp.csc);

    verify_matrix_with_csc(csc, col_perm, row_perm, tol)
}

/// Fast matrix check against an already-canonicalized CSC matrix.
fn verify_matrix_with_csc(csc: &CscMatrix, col_perm: &[u32], row_perm: &[u32], tol: f64) -> bool {
    for j in 0..csc.n_cols {
        let j2 = col_perm[j] as usize;
        let (rows1, vals1) = csc.col(j);
        let (rows2, vals2) = csc.col(j2);
        if rows1.len() != rows2.len() {
            return false;
        }
        for (&r, &v) in rows1.iter().zip(vals1.iter()) {
            let r2 = row_perm[r as usize];
            match rows2.binary_search(&r2) {
                Ok(pos) => {
                    if !approx_eq_val(v, vals2[pos], tol) {
                        return false;
                    }
                }
                Err(_) => return false,
            }
        }
    }
    true
}

/// Explicitly verifies a sparse `Automorphism` against `mip` under tolerance `tol`.
pub fn verify_automorphism(mip: &MipProblem, aut: &Automorphism, tol: f64) -> bool {
    let n_cols = mip.n_cols();
    let n_rows = mip.n_rows();
    let mut col_perm: Vec<u32> = (0..n_cols as u32).collect();
    for &(j, img) in &aut.col_support {
        if (j as usize) >= n_cols || (img as usize) >= n_cols {
            return false;
        }
        col_perm[j as usize] = img;
    }
    let mut row_perm: Vec<u32> = (0..n_rows as u32).collect();
    for &(i, img) in &aut.row_support {
        if (i as usize) >= n_rows || (img as usize) >= n_rows {
            return false;
        }
        row_perm[i as usize] = img;
    }
    verify_full_permutation(mip, &col_perm, &row_perm, tol)
}

/// Statistics from 1-WL refinement and bounded automorphism search.
#[derive(Debug, Clone, Default)]
pub struct SearchStats {
    pub graph_build_us: u64,
    pub root_refine_us: u64,
    pub search_us: u64,
    pub root_num_cells: usize,
    pub root_nontrivial_col_cells: usize,
    pub nodes_visited: usize,
    pub generators_found: usize,
    pub early_exit_asymmetric: bool,
    pub budget_hit: bool,
}

/// Result of MILP symmetry detection: verified generators and variable orbits.
#[derive(Debug, Clone)]
pub struct SymmetryGroup {
    pub n_cols: usize,
    pub n_rows: usize,
    /// Verified non-identity MILP automorphism generators.
    pub generators: Vec<Automorphism>,
    /// Non-trivial variable orbits (size >= 2), each sorted ascending.
    pub orbits: Vec<Vec<u32>>,
    /// Maps each column `j` to `Some(orbit_index)` if in a non-trivial orbit, or `None`.
    pub var_to_orbit: Vec<Option<usize>>,
    /// True for each column `j` that is a `{0, 1}` binary variable (`VarType::Binary` with bounds in `[0, 1]`).
    pub is_binary_01: Vec<bool>,
    /// Timing and search diagnostics.
    pub stats: SearchStats,
}

impl SymmetryGroup {
    pub fn empty(n_cols: usize, n_rows: usize, stats: SearchStats) -> Self {
        Self {
            n_cols,
            n_rows,
            generators: Vec::new(),
            orbits: Vec::new(),
            var_to_orbit: vec![None; n_cols],
            is_binary_01: vec![false; n_cols],
            stats,
        }
    }

    #[inline]
    pub fn has_symmetry(&self) -> bool {
        !self.generators.is_empty()
    }

    /// Number of variables belonging to non-trivial orbits.
    pub fn num_symmetric_vars(&self) -> usize {
        self.orbits.iter().map(|o| o.len()).sum()
    }
}

/// McKay/bliss-style ordered partition of vertices `0..n_verts` with trail-based undo
/// and zero-allocation 1-WL edge-colored partition refinement.
struct Partition {
    n: usize,
    /// Permutation of `0..n` grouped contiguously by cell.
    elements: Vec<u32>,
    /// Inverse permutation: `elements[pos[v]] == v`.
    pos: Vec<u32>,
    /// Start index in `elements` of the cell containing vertex `v`.
    cell_start: Vec<u32>,
    /// Length of the cell starting at index `s` (`0` if `s` is not a cell start).
    cell_len: Vec<u32>,
    /// Current number of cells.
    num_cells: usize,
    /// Undo trail of `(cell_start, old_len, num_subcells)` splits.
    trail: Vec<(u32, u32, u32)>,
    /// Active splitting cells queue (stores `cell_start`).
    active_queue: VecDeque<u32>,
    /// Membership bitmap for `active_queue` indexed by `cell_start`.
    in_active: Vec<bool>,

    // Reusable scratch buffers for 1-WL refinement (zero heap allocs per node).
    touched_cells: Vec<u32>,
    cell_touched: Vec<bool>,
    hit_count: Vec<u32>,
    touched_verts: Vec<u32>,
    /// Used when `num_edge_colors > 1`: flat `(vert, edge_color)` pairs for current `W`.
    hits_vc: Vec<(u32, u32)>,
    /// Per-vertex offset and length into `flat_ecs` (for multi-edge-color refinement).
    vert_slot_start: Vec<u32>,
    vert_slot_cursor: Vec<u32>,
    flat_ecs: Vec<u32>,
    /// Per-cell scratch for sorting vertices by signature.
    cell_sort_u32: Vec<(u32, u32)>,
    cell_sort_slice: Vec<(u64, u32, u32, u32)>, // (hash, start, len, vert)
    /// Per-cell split boundaries scratch.
    split_starts: Vec<u32>,
    split_lens: Vec<u32>,
}

impl Partition {
    /// Initializes an ordered partition from `init_color` (dense IDs `0..num_colors`).
    fn from_colors(init_color: &[u32], num_colors: usize) -> Self {
        let n = init_color.len();
        let mut counts = vec![0u32; num_colors];
        for &c in init_color {
            counts[c as usize] += 1;
        }

        let mut starts = vec![0u32; num_colors];
        let mut acc = 0u32;
        for c in 0..num_colors {
            starts[c] = acc;
            acc += counts[c];
        }

        let mut elements = vec![0u32; n];
        let mut pos = vec![0u32; n];
        let mut cell_start = vec![0u32; n];
        let mut cell_len = vec![0u32; n];
        let mut cursor = starts.clone();
        let mut active_queue = VecDeque::with_capacity(num_colors);
        let mut in_active = vec![false; n];

        let mut actual_cells = 0usize;
        for c in 0..num_colors {
            if counts[c] > 0 {
                let s = starts[c];
                cell_len[s as usize] = counts[c];
                active_queue.push_back(s);
                in_active[s as usize] = true;
                actual_cells += 1;
            }
        }

        for (v, &c) in init_color.iter().enumerate() {
            let cs = starts[c as usize];
            let p = cursor[c as usize];
            elements[p as usize] = v as u32;
            pos[v] = p;
            cell_start[v] = cs;
            cursor[c as usize] = p + 1;
        }

        Self {
            n,
            elements,
            pos,
            cell_start,
            cell_len,
            num_cells: actual_cells,
            trail: Vec::with_capacity(n),
            active_queue,
            in_active,
            touched_cells: Vec::new(),
            cell_touched: vec![false; n],
            hit_count: vec![0u32; n],
            touched_verts: Vec::new(),
            hits_vc: Vec::new(),
            vert_slot_start: vec![0u32; n],
            vert_slot_cursor: vec![0u32; n],
            flat_ecs: Vec::new(),
            cell_sort_u32: Vec::new(),
            cell_sort_slice: Vec::new(),
            split_starts: Vec::new(),
            split_lens: Vec::new(),
        }
    }

    #[inline]
    fn trail_mark(&self) -> usize {
        self.trail.len()
    }

    /// Reverts all cell splits back to `mark` in LIFO order.
    fn undo_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            let (orig_start, old_len, num_subcells) = self.trail.pop().unwrap();
            let s = orig_start as usize;
            let end = s + old_len as usize;
            // Clear subcell lengths and restore cell_start for all elements in [s, end).
            for idx in s..end {
                let v = self.elements[idx] as usize;
                self.cell_start[v] = orig_start;
                self.cell_len[idx] = 0;
            }
            self.cell_len[s] = old_len;
            self.num_cells -= (num_subcells - 1) as usize;
        }
    }

    fn clear_active(&mut self) {
        while let Some(s) = self.active_queue.pop_front() {
            self.in_active[s as usize] = false;
        }
    }

    /// Individualizes vertex `v` out of its current cell `C` (which must have length >= 2),
    /// placing `{v}` as the first subcell `[c_start, c_start + 1)` and `C \ {v}` as
    /// `[c_start + 1, c_start + c_len)`, and queues `{v}` for refinement.
    fn individualize(&mut self, v: u32) {
        let cs = self.cell_start[v as usize];
        let cl = self.cell_len[cs as usize];
        debug_assert!(cl >= 2);

        // Move v to position cs.
        let vp = self.pos[v as usize];
        if vp != cs {
            let other = self.elements[cs as usize];
            self.elements[cs as usize] = v;
            self.elements[vp as usize] = other;
            self.pos[v as usize] = cs;
            self.pos[other as usize] = vp;
        }

        // Split [cs, cs + cl) into [cs, cs + 1) and [cs + 1, cs + cl).
        let new_start = cs + 1;
        self.cell_len[cs as usize] = 1;
        self.cell_len[new_start as usize] = cl - 1;
        for idx in (new_start as usize)..((cs + cl) as usize) {
            let u = self.elements[idx] as usize;
            self.cell_start[u] = new_start;
        }
        self.num_cells += 1;
        self.trail.push((cs, cl, 2));

        self.clear_active();
        self.active_queue.push_back(cs);
        self.in_active[cs as usize] = true;
    }

    /// Runs deterministic 1-WL equitable partition refinement with exact edge colors.
    ///
    /// Returns an isomorphism-invariant 64-bit signature of the refinement trace.
    fn refine(&mut self, graph: &BipartiteSymGraph) -> u64 {
        let single_edge_color = graph.num_edge_colors <= 1;
        let mut sig: u64 = 0x9e37_79b9_7f4a_7c15;

        while let Some(w_start) = self.active_queue.pop_front() {
            self.in_active[w_start as usize] = false;
            let w_len = self.cell_len[w_start as usize];
            if w_len == 0 {
                continue;
            }
            if self.num_cells == self.n {
                self.clear_active();
                break;
            }

            sig = mix64(sig, ((w_start as u64) << 32) | (w_len as u64));

            self.touched_cells.clear();
            self.touched_verts.clear();

            if w_len == 1 {
                // Fast path: splitting by a singleton cell {u}.
                // Simple bipartite graph -> each neighbor v is hit at most once with edge_color.
                let u = self.elements[w_start as usize] as usize;
                let (nbrs, ecs) = graph.neighbors(u);
                for (&v, &ec) in nbrs.iter().zip(ecs.iter()) {
                    let cs = self.cell_start[v as usize];
                    if self.cell_len[cs as usize] <= 1 {
                        continue;
                    }
                    // Store (ec + 1) in hit_count so 0 means "not adjacent to u".
                    self.hit_count[v as usize] = ec + 1;
                    self.touched_verts.push(v);
                    if !self.cell_touched[cs as usize] {
                        self.cell_touched[cs as usize] = true;
                        self.touched_cells.push(cs);
                    }
                }
                if self.touched_cells.is_empty() {
                    continue;
                }
                self.touched_cells.sort_unstable();
                sig = self.split_touched_cells_by_u32_key(sig);
            } else if single_edge_color {
                // Multi-vertex cell, single edge color -> exact signature is neighbor count in W.
                let w_end = (w_start + w_len) as usize;
                for idx in (w_start as usize)..w_end {
                    let u = self.elements[idx] as usize;
                    let (nbrs, _) = graph.neighbors(u);
                    for &v in nbrs {
                        let cs = self.cell_start[v as usize];
                        if self.cell_len[cs as usize] <= 1 {
                            continue;
                        }
                        let hc = &mut self.hit_count[v as usize];
                        if *hc == 0 {
                            self.touched_verts.push(v);
                            if !self.cell_touched[cs as usize] {
                                self.cell_touched[cs as usize] = true;
                                self.touched_cells.push(cs);
                            }
                        }
                        *hc += 1;
                    }
                }
                if self.touched_cells.is_empty() {
                    continue;
                }
                self.touched_cells.sort_unstable();
                sig = self.split_touched_cells_by_u32_key(sig);
            } else {
                // Multi-vertex cell, multiple edge colors -> exact signature is sorted multiset of edge_colors.
                self.hits_vc.clear();
                let w_end = (w_start + w_len) as usize;
                for idx in (w_start as usize)..w_end {
                    let u = self.elements[idx] as usize;
                    let (nbrs, ecs) = graph.neighbors(u);
                    for (&v, &ec) in nbrs.iter().zip(ecs.iter()) {
                        let cs = self.cell_start[v as usize];
                        if self.cell_len[cs as usize] <= 1 {
                            continue;
                        }
                        let hc = &mut self.hit_count[v as usize];
                        if *hc == 0 {
                            self.touched_verts.push(v);
                            if !self.cell_touched[cs as usize] {
                                self.cell_touched[cs as usize] = true;
                                self.touched_cells.push(cs);
                            }
                        }
                        *hc += 1;
                        self.hits_vc.push((v, ec));
                    }
                }
                if self.touched_cells.is_empty() {
                    continue;
                }
                self.touched_cells.sort_unstable();
                sig = self.split_touched_cells_by_multiset(sig);
            }

            // Reset touched vertex counts and cell flags.
            for &v in &self.touched_verts {
                self.hit_count[v as usize] = 0;
            }
            for &cs in &self.touched_cells {
                self.cell_touched[cs as usize] = false;
            }
        }

        mix64(sig, self.num_cells as u64)
    }

    /// Splits each cell in `self.touched_cells` using `self.hit_count[v]` as exact `u32` key.
    fn split_touched_cells_by_u32_key(&mut self, mut sig: u64) -> u64 {
        let num_tc = self.touched_cells.len();
        for t_idx in 0..num_tc {
            let cs = self.touched_cells[t_idx];
            let cl = self.cell_len[cs as usize];
            if cl <= 1 {
                continue;
            }
            let c_end = (cs + cl) as usize;

            // Check if all vertices in C have the same key.
            let first_key = self.hit_count[self.elements[cs as usize] as usize];
            let mut all_same = true;
            for idx in (cs as usize + 1)..c_end {
                if self.hit_count[self.elements[idx] as usize] != first_key {
                    all_same = false;
                    break;
                }
            }
            if all_same {
                continue;
            }

            // Collect (key, vert) and sort by key ascending.
            self.cell_sort_u32.clear();
            for idx in (cs as usize)..c_end {
                let v = self.elements[idx];
                self.cell_sort_u32.push((self.hit_count[v as usize], v));
            }
            self.cell_sort_u32.sort_unstable_by_key(|&(k, _)| k);

            // Rewrite elements[cs..c_end] and compute subcell boundaries.
            self.split_starts.clear();
            self.split_lens.clear();
            let mut cur_start = cs;
            let mut cur_key = self.cell_sort_u32[0].0;
            let mut cur_len = 0u32;

            for (offset, &(k, v)) in self.cell_sort_u32.iter().enumerate() {
                let dst = cs + offset as u32;
                self.elements[dst as usize] = v;
                self.pos[v as usize] = dst;
                if k != cur_key {
                    self.split_starts.push(cur_start);
                    self.split_lens.push(cur_len);
                    sig = mix64(sig, ((cur_key as u64) << 32) | (cur_len as u64));
                    cur_start = dst;
                    cur_key = k;
                    cur_len = 1;
                } else {
                    cur_len += 1;
                }
            }
            self.split_starts.push(cur_start);
            self.split_lens.push(cur_len);
            sig = mix64(sig, ((cur_key as u64) << 32) | (cur_len as u64));

            sig = self.commit_split(cs, cl, sig);
        }
        sig
    }

    /// Splits each cell in `self.touched_cells` using the exact sorted multiset of edge colors.
    fn split_touched_cells_by_multiset(&mut self, mut sig: u64) -> u64 {
        // 1. Build flat CSR of edge colors per touched vertex.
        let mut total = 0u32;
        for &v in &self.touched_verts {
            self.vert_slot_start[v as usize] = total;
            self.vert_slot_cursor[v as usize] = total;
            total += self.hit_count[v as usize];
        }
        self.flat_ecs.resize(total as usize, 0);
        for &(v, ec) in &self.hits_vc {
            let pos = self.vert_slot_cursor[v as usize];
            self.flat_ecs[pos as usize] = ec;
            self.vert_slot_cursor[v as usize] = pos + 1;
        }
        for &v in &self.touched_verts {
            let s = self.vert_slot_start[v as usize] as usize;
            let l = self.hit_count[v as usize] as usize;
            if l > 1 {
                self.flat_ecs[s..s + l].sort_unstable();
            }
        }

        // 2. For each touched cell, sort vertices by exact edge-color multiset.
        let num_tc = self.touched_cells.len();
        for t_idx in 0..num_tc {
            let cs = self.touched_cells[t_idx];
            let cl = self.cell_len[cs as usize];
            if cl <= 1 {
                continue;
            }
            let c_end = (cs + cl) as usize;

            self.cell_sort_slice.clear();
            for idx in (cs as usize)..c_end {
                let v = self.elements[idx];
                let l = self.hit_count[v as usize];
                if l == 0 {
                    self.cell_sort_slice.push((0, 0, 0, v));
                } else {
                    let s = self.vert_slot_start[v as usize];
                    let mut h = mix64(0x517c_c1b7_2722_0a95, l as u64);
                    for &ec in &self.flat_ecs[s as usize..(s + l) as usize] {
                        h = mix64(h, ec as u64 + 1);
                    }
                    self.cell_sort_slice.push((h, s, l, v));
                }
            }

            // Sort strictly by exact multiset slice (lexicographic: len, then elements)
            // so ordering is 100% isomorphism-invariant with zero hash-collision risk.
            let flat = &self.flat_ecs;
            self.cell_sort_slice.sort_unstable_by(|a, b| {
                a.2.cmp(&b.2).then_with(|| {
                    let sa = &flat[a.1 as usize..(a.1 + a.2) as usize];
                    let sb = &flat[b.1 as usize..(b.1 + b.2) as usize];
                    sa.cmp(sb)
                })
            });

            // Quick check if first and last have identical multisets.
            let first = self.cell_sort_slice[0];
            let last = *self.cell_sort_slice.last().unwrap();
            if first.2 == last.2
                && flat[first.1 as usize..(first.1 + first.2) as usize]
                    == flat[last.1 as usize..(last.1 + last.2) as usize]
            {
                continue;
            }

            // Rewrite elements and compute subcell boundaries.
            self.split_starts.clear();
            self.split_lens.clear();
            let mut cur_start = cs;
            let mut cur_rep = self.cell_sort_slice[0];
            let mut cur_len = 0u32;

            for (offset, &item) in self.cell_sort_slice.iter().enumerate() {
                let dst = cs + offset as u32;
                let v = item.3;
                self.elements[dst as usize] = v;
                self.pos[v as usize] = dst;

                let same = item.2 == cur_rep.2
                    && item.0 == cur_rep.0
                    && flat[item.1 as usize..(item.1 + item.2) as usize]
                        == flat[cur_rep.1 as usize..(cur_rep.1 + cur_rep.2) as usize];
                if !same {
                    self.split_starts.push(cur_start);
                    self.split_lens.push(cur_len);
                    sig = mix64(sig, cur_rep.0 ^ ((cur_len as u64) << 32));
                    cur_start = dst;
                    cur_rep = item;
                    cur_len = 1;
                } else {
                    cur_len += 1;
                }
            }
            self.split_starts.push(cur_start);
            self.split_lens.push(cur_len);
            sig = mix64(sig, cur_rep.0 ^ ((cur_len as u64) << 32));

            sig = self.commit_split(cs, cl, sig);
        }
        sig
    }

    /// Updates `cell_start`, `cell_len`, `num_cells`, `trail`, and `active_queue`
    /// after `self.split_starts` and `self.split_lens` are populated for cell `(cs, cl)`.
    fn commit_split(&mut self, cs: u32, cl: u32, mut sig: u64) -> u64 {
        let k = self.split_starts.len();
        debug_assert!(k >= 2);

        let was_active = self.in_active[cs as usize];
        let mut max_idx = 0usize;
        let mut max_len = self.split_lens[0];

        for i in 0..k {
            let ss = self.split_starts[i];
            let sl = self.split_lens[i];
            self.cell_len[ss as usize] = sl;
            if i > 0 {
                for idx in (ss as usize)..((ss + sl) as usize) {
                    let v = self.elements[idx] as usize;
                    self.cell_start[v] = ss;
                }
            }
            if sl > max_len {
                max_len = sl;
                max_idx = i;
            }
        }

        self.num_cells += k - 1;
        self.trail.push((cs, cl, k as u32));

        // Hopcroft's rule: if C was already active, add all new subcells (ss[0] stays active);
        // otherwise add all subcells except the largest one.
        if was_active {
            for i in 1..k {
                let ss = self.split_starts[i];
                if !self.in_active[ss as usize] {
                    self.in_active[ss as usize] = true;
                    self.active_queue.push_back(ss);
                }
            }
        } else {
            for i in 0..k {
                if i == max_idx {
                    continue;
                }
                let ss = self.split_starts[i];
                if !self.in_active[ss as usize] {
                    self.in_active[ss as usize] = true;
                    self.active_queue.push_back(ss);
                }
            }
        }

        sig = mix64(sig, ((cs as u64) << 32) | (k as u64));
        sig
    }

    /// Selects the target non-singleton column cell (smallest cell with `len >= 2`
    /// containing vertices `< n_cols`), preferring binary/integral columns if tied.
    ///
    /// Returns `Some(cell_start)` or `None` if all column cells are singletons.
    fn select_target_col_cell(&self, n_cols: usize) -> Option<u32> {
        let mut best: Option<(u32, u32)> = None; // (len, cell_start)
        let mut idx = 0usize;
        while idx < self.n {
            let cl = self.cell_len[idx];
            debug_assert!(cl > 0);
            if cl >= 2 && (self.elements[idx] as usize) < n_cols {
                let cand = (cl, idx as u32);
                if best.map_or(true, |b| cand < b) {
                    best = Some(cand);
                    if cl == 2 {
                        break;
                    }
                }
            }
            idx += cl as usize;
        }
        best.map(|(_, s)| s)
    }

    /// Counts how many column cells have size >= 2.
    fn count_nontrivial_col_cells(&self, n_cols: usize) -> usize {
        let mut count = 0usize;
        let mut idx = 0usize;
        while idx < self.n {
            let cl = self.cell_len[idx];
            if cl >= 2 && (self.elements[idx] as usize) < n_cols {
                count += 1;
            }
            idx += cl as usize;
        }
        count
    }

    /// Extracts canonical vertex ordering at a column-discrete leaf (sorting any remaining
    /// non-singleton identical-row cells by ascending vertex ID for deterministic matching).
    fn extract_leaf_elements(&self) -> Vec<u32> {
        let mut out = self.elements.clone();
        let mut idx = 0usize;
        while idx < self.n {
            let cl = self.cell_len[idx] as usize;
            if cl >= 2 {
                out[idx..idx + cl].sort_unstable();
            }
            idx += cl;
        }
        out
    }
}

#[inline]
fn mix64(mut a: u64, b: u64) -> u64 {
    a ^= b.wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(a << 6)
        .wrapping_add(a >> 2);
    a ^= a >> 30;
    a = a.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    a ^= a >> 27;
    a = a.wrapping_mul(0x94d0_49bb_1331_11eb);
    a ^ (a >> 31)
}

/// Runs 1-WL partition refinement and bounded McKay/bliss-style automorphism search
/// on `graph`, explicitly verifying every discovered generator against `mip`.
pub fn find_automorphisms(
    graph: &BipartiteSymGraph,
    mip: &MipProblem,
    config: &SymmetryConfig,
) -> SymmetryGroup {
    let mut stats = SearchStats {
        graph_build_us: graph.build_time_us,
        ..SearchStats::default()
    };

    let n_cols = graph.n_cols;
    let n_rows = graph.n_rows;
    if n_cols <= 1 {
        stats.early_exit_asymmetric = true;
        return SymmetryGroup::empty(n_cols, n_rows, stats);
    }

    // Build canonical CSC once for fast exact matrix verification during search.
    let clean_owned: Option<CscMatrix> = if mip.lp.csc.is_sorted_and_unique()
        && !mip.lp.csc.values.iter().any(|&v| v == 0.0)
    {
        None
    } else {
        let mut copy = mip.lp.csc.clone();
        copy.sort_and_dedup(0.0);
        Some(copy)
    };
    let csc = clean_owned.as_ref().unwrap_or(&mip.lp.csc);

    // 1. Root 1-WL partition refinement.
    let t_ref = Instant::now();
    let mut part = Partition::from_colors(&graph.init_color, graph.num_init_colors);
    let _root_sig = part.refine(graph);
    stats.root_refine_us = t_ref.elapsed().as_micros() as u64;
    stats.root_num_cells = part.num_cells;
    stats.root_nontrivial_col_cells = part.count_nontrivial_col_cells(n_cols);

    // Immediate exit if every column is already in a singleton cell (asymmetric!).
    if stats.root_nontrivial_col_cells == 0 {
        stats.early_exit_asymmetric = true;
        return SymmetryGroup::empty(n_cols, n_rows, stats);
    }

    // 2. Bounded individualization-refinement (IR) search.
    let t_search = Instant::now();
    let mut ctx = SearchContext {
        graph,
        mip,
        csc,
        config,
        start_time: t_search,
        nodes_visited: 0,
        budget_hit: false,
        generators: Vec::new(),
        global_orbits: UnionFind::new(n_cols),
        col_perm_buf: vec![0u32; n_cols],
        row_perm_buf: vec![0u32; n_rows],
    };

    // Build the first-leaf spine greedily (leftmost path).
    struct SpineLevel {
        target_cell_start: u32,
        candidates: Vec<u32>, // sorted ascending; candidates[0] is spine's chosen vertex
        trail_mark_before: usize,
        refinement_sig: u64,
    }

    let mut spine: Vec<SpineLevel> = Vec::new();
    while spine.len() < config.max_depth {
        let Some(tc_start) = part.select_target_col_cell(n_cols) else {
            break;
        };
        let tc_len = part.cell_len[tc_start as usize] as usize;
        let mut cands: Vec<u32> = part.elements[tc_start as usize..tc_start as usize + tc_len].to_vec();
        cands.sort_unstable();
        let chosen = cands[0];

        let mark = part.trail_mark();
        part.individualize(chosen);
        let rsig = part.refine(graph);
        ctx.nodes_visited += 1;

        spine.push(SpineLevel {
            target_cell_start: tc_start,
            candidates: cands,
            trail_mark_before: mark,
            refinement_sig: rsig,
        });

        if ctx.check_budget() {
            break;
        }
    }

    // If spine did not reach a column-discrete leaf (depth or budget hit), return what we have.
    if part.select_target_col_cell(n_cols).is_some() {
        stats.search_us = t_search.elapsed().as_micros() as u64;
        stats.nodes_visited = ctx.nodes_visited;
        stats.budget_hit = true;
        return SymmetryGroup::empty(n_cols, n_rows, stats);
    }

    let first_leaf = part.extract_leaf_elements();
    let spine_targets: Vec<u32> = spine.iter().map(|s| s.target_cell_start).collect();
    let spine_sigs: Vec<u64> = spine.iter().map(|s| s.refinement_sig).collect();

    // Maintain stabilizer orbits for G^{(d+1)} as we climb bottom-up from d = depth-1 to 0.
    // All generators discovered at levels > d fix spine[0..=d].candidates[0].
    let mut deeper_gen_start_idx = 0usize;
    let mut stab_uf = UnionFind::new(n_cols);

    for d in (0..spine.len()).rev() {
        // Restore partition to state right before spine[d] individualized candidates[0].
        part.undo_to(spine[d].trail_mark_before);

        // Incorporate generators found at level d+1 into stab_uf (they fix spine[0..=d-1] and
        //Wait: generators found at level d+1 fixed spine[0..=d], so they are in G^{(d+1)}!).
        while deeper_gen_start_idx < ctx.generators.len() {
            for &(a, b) in &ctx.generators[deeper_gen_start_idx].col_support {
                stab_uf.union(a, b);
            }
            deeper_gen_start_idx += 1;
        }

        // level_uf represents orbits of H <= G^{(d)} generated so far (starts as G^{(d+1)}).
        let mut level_uf = stab_uf.clone();
        let mut failed_stab_roots: Vec<u32> = Vec::new();
        let v0 = spine[d].candidates[0];

        for &cand in &spine[d].candidates[1..] {
            if ctx.check_budget() {
                break;
            }
            // Orbit pruning 1: already mapped from v0 by H <= G^{(d)}.
            if level_uf.same(v0, cand) {
                continue;
            }
            // Orbit pruning 2: in the same G^{(d+1)}-orbit as an already-failed candidate.
            let cand_stab_root = stab_uf.find(cand);
            if failed_stab_roots.contains(&cand_stab_root) {
                continue;
            }

            let mark = part.trail_mark();
            part.individualize(cand);
            let rsig = part.refine(graph);
            ctx.nodes_visited += 1;

            let found = if rsig == spine_sigs[d] {
                ctx.search_match_leaf(
                    &mut part,
                    &first_leaf,
                    &spine_targets,
                    &spine_sigs,
                    d + 1,
                )
            } else {
                None
            };

            part.undo_to(mark);

            if let Some(gen_idx) = found {
                for &(a, b) in &ctx.generators[gen_idx].col_support {
                    level_uf.union(a, b);
                }
            } else if !ctx.budget_hit {
                failed_stab_roots.push(cand_stab_root);
            }
        }

        if ctx.budget_hit {
            break;
        }
    }

    stats.search_us = t_search.elapsed().as_micros() as u64;
    stats.nodes_visited = ctx.nodes_visited;
    stats.generators_found = ctx.generators.len();
    stats.budget_hit = ctx.budget_hit;

    let orbits = ctx.global_orbits.non_trivial_orbits();
    let mut var_to_orbit = vec![None; n_cols];
    for (oid, orb) in orbits.iter().enumerate() {
        for &v in orb {
            var_to_orbit[v as usize] = Some(oid);
        }
    }

    let is_binary_01: Vec<bool> = (0..n_cols)
        .map(|j| {
            mip.var_types[j] == nm_core::VarType::Binary
                && mip.lp.lower[j] >= -config.coeff_tol
                && mip.lp.upper[j] <= 1.0 + config.coeff_tol
        })
        .collect();

    SymmetryGroup {
        n_cols,
        n_rows,
        generators: ctx.generators,
        orbits,
        var_to_orbit,
        is_binary_01,
        stats,
    }
}

struct SearchContext<'a> {
    graph: &'a BipartiteSymGraph,
    mip: &'a MipProblem,
    csc: &'a CscMatrix,
    config: &'a SymmetryConfig,
    start_time: Instant,
    nodes_visited: usize,
    budget_hit: bool,
    generators: Vec<Automorphism>,
    global_orbits: UnionFind,
    col_perm_buf: Vec<u32>,
    row_perm_buf: Vec<u32>,
}

impl<'a> SearchContext<'a> {
    #[inline]
    fn check_budget(&mut self) -> bool {
        if self.budget_hit {
            return true;
        }
        if self.nodes_visited >= self.config.max_search_nodes
            || self.generators.len() >= self.config.max_generators
        {
            self.budget_hit = true;
            return true;
        }
        // Check wall-clock time periodically to avoid syscall overhead on every node.
        if (self.nodes_visited & 63) == 0
            && self.start_time.elapsed().as_micros() as u64 >= self.config.max_time_us
        {
            self.budget_hit = true;
            return true;
        }
        false
    }

    /// Recursively descends a sibling branch matching `spine_targets` and `spine_sigs`
    /// until finding a verified non-identity automorphism mapping `first_leaf` to the
    /// current leaf. Returns `Some(generator_index)` on first success.
    fn search_match_leaf(
        &mut self,
        part: &mut Partition,
        first_leaf: &[u32],
        spine_targets: &[u32],
        spine_sigs: &[u64],
        depth: usize,
    ) -> Option<usize> {
        if depth == spine_targets.len() {
            // Must be column-discrete just like first_leaf.
            if part.select_target_col_cell(self.graph.n_cols).is_some() {
                return None;
            }
            return self.try_extract_automorphism(part, first_leaf);
        }

        if self.check_budget() {
            return None;
        }

        let tc_start = spine_targets[depth];
        let tc_len = part.cell_len[tc_start as usize] as usize;
        if tc_len < 2 {
            return None;
        }

        let mut cands: Vec<u32> =
            part.elements[tc_start as usize..tc_start as usize + tc_len].to_vec();
        cands.sort_unstable();

        for &cand in &cands {
            if self.check_budget() {
                return None;
            }
            let mark = part.trail_mark();
            part.individualize(cand);
            let rsig = part.refine(self.graph);
            self.nodes_visited += 1;

            let res = if rsig == spine_sigs[depth] {
                self.search_match_leaf(part, first_leaf, spine_targets, spine_sigs, depth + 1)
            } else {
                None
            };

            part.undo_to(mark);
            if res.is_some() {
                return res;
            }
        }
        None
    }

    /// Builds candidate `(col_perm, row_perm)` mapping `first_leaf[k] -> current_leaf[k]`,
    /// verifies it explicitly against ALL MILP fields, and records it if valid and nontrivial.
    fn try_extract_automorphism(
        &mut self,
        part: &Partition,
        first_leaf: &[u32],
    ) -> Option<usize> {
        let n_cols = self.graph.n_cols;
        let current_leaf = part.extract_leaf_elements();
        debug_assert_eq!(first_leaf.len(), current_leaf.len());

        let mut col_moved = false;
        for (&src, &dst) in first_leaf.iter().zip(current_leaf.iter()) {
            let s = src as usize;
            let d = dst as usize;
            if s < n_cols {
                if d >= n_cols {
                    return None;
                }
                self.col_perm_buf[s] = dst;
                if s != d {
                    col_moved = true;
                }
            } else {
                if d < n_cols {
                    return None;
                }
                self.row_perm_buf[s - n_cols] = (d - n_cols) as u32;
            }
        }

        if !col_moved {
            return None;
        }

        // Full explicit MILP verification of every field and matrix entry!
        let tol = self.config.coeff_tol;
        if !verify_attributes_and_matrix(
            self.mip,
            self.csc,
            &self.col_perm_buf,
            &self.row_perm_buf,
            tol,
        ) {
            return None;
        }

        let aut = Automorphism::from_full(&self.col_perm_buf, &self.row_perm_buf);
        if aut.is_col_identity() {
            return None;
        }

        for &(a, b) in &aut.col_support {
            self.global_orbits.union(a, b);
        }
        let idx = self.generators.len();
        self.generators.push(aut);
        Some(idx)
    }
}

/// Fast full verification reusing pre-canonicalized `csc` and checking all column/row attributes.
fn verify_attributes_and_matrix(
    mip: &MipProblem,
    csc: &CscMatrix,
    col_perm: &[u32],
    row_perm: &[u32],
    tol: f64,
) -> bool {
    let n_cols = mip.n_cols();
    let n_rows = mip.n_rows();

    for j in 0..n_cols {
        let j2 = col_perm[j] as usize;
        if mip.var_types[j] != mip.var_types[j2] {
            return false;
        }
        if !approx_eq_val(mip.lp.obj[j], mip.lp.obj[j2], tol)
            || !approx_eq_bound(mip.lp.lower[j], mip.lp.lower[j2], tol)
            || !approx_eq_bound(mip.lp.upper[j], mip.lp.upper[j2], tol)
        {
            return false;
        }
    }

    for i in 0..n_rows {
        let i2 = row_perm[i] as usize;
        if mip.lp.row_sense[i] != mip.lp.row_sense[i2]
            || !approx_eq_val(mip.lp.rhs[i], mip.lp.rhs[i2], tol)
            || !approx_eq_val(mip.lp.range_val[i], mip.lp.range_val[i2], tol)
        {
            return false;
        }
        let (lo1, hi1) = mip.lp.row_bounds(i);
        let (lo2, hi2) = mip.lp.row_bounds(i2);
        if !approx_eq_bound(lo1, lo2, tol) || !approx_eq_bound(hi1, hi2, tol) {
            return false;
        }
    }

    verify_matrix_with_csc(csc, col_perm, row_perm, tol)
}
