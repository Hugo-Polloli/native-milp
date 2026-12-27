//! Internal computational form, power-of-2 Ruiz scaling, and incremental cut-capable CSC/CSR matrix.
//!
//! Computational form (always minimization, Activity logical convention):
//!   min  c^T x + obj_offset_int
//!   s.t. A x - I s = 0
//!        l_j <= x_j <= u_j   (j in 0..n_cols)
//!        L_i <= s_i <= U_i   (i in 0..n_rows)
//!
//! Under power-of-2 scaling `A_s = D_r A D_c`:
//!   x_s = D_c^{-1} x,  s_s = D_r s
//!   A_s x_s - I s_s = 0
//!   c_s = D_c c,  l_s = D_c^{-1} l,  u_s = D_c^{-1} u
//!   L_s = D_r L,  U_s = D_r U
//!
//! Key v2 optimization:
//! - Base CSC (`col_ptr`, `csc_row`, `csc_val`) is 100% immutable across `add_cuts` / `pop_cuts`!
//! - Active cuts live in an append-only incremental cut CSC stack (`cut_col_head` + flat arenas)
//!   updated in strict `O(nnz(cut))` on push and `O(nnz(popped))` on pop, eliminating the
//!   `O(nnz(A_base))` full-matrix CSC rebuild on every B&B cut round!
//! - Square `m x m` basis extraction (`extract_basis_csc`) produces a compact, strictly-sorted
//!   `CscView` for `nm-lu::LuFactor::factorize` / `refactorize`, validating only `nnz(B)`
//!   instead of `nnz(A)`.

use nm_core::{CoreError, Cut, LpProblem, Sense};
use nm_lu::{BasisCol, CscView};

/// Sentinel indicating a variable is not currently in the basis.
pub const NOT_BASIC: u32 = u32::MAX;
const CUT_NONE: u32 = u32::MAX;

/// Dynamic CSR + immutable base CSC + O(nnz(cut)) incremental cut CSC matrix.
#[derive(Debug, Clone)]
pub struct DynamicMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub base_n_rows: usize,
    base_nnz: usize,

    // CSR representation (rows appended/popped in O(nnz(cut))).
    pub row_ptr: Vec<usize>,
    pub csr_col: Vec<u32>,
    pub csr_val: Vec<f64>,

    // Immutable base CSC representation (never rebuilt on add_cuts / pop_cuts!).
    pub col_ptr: Vec<usize>,
    pub csc_row: Vec<u32>,
    pub csc_val: Vec<f64>,

    // Incremental cut CSC stack (append/pop in O(nnz(cut)), zero base-CSC touch!).
    // Each pushed cut entry `(col, row, val)` is linked at the head of `cut_col_head[col]`.
    cut_col_head: Vec<u32>,
    cut_entry_col: Vec<u32>,
    cut_entry_row: Vec<u32>,
    cut_entry_val: Vec<f64>,
    cut_entry_prev: Vec<u32>,
}

impl DynamicMatrix {
    /// Builds from a validated `LpProblem`'s CSC matrix (applying row and column scales).
    pub fn from_lp_scaled(lp: &LpProblem, row_scale: &[f64], col_scale: &[f64]) -> Self {
        let m = lp.n_rows();
        let n = lp.n_cols();
        let nnz = lp.csc.nnz();

        let col_ptr = lp.csc.col_ptr.clone();
        let csc_row = lp.csc.row_idx.clone();
        let mut csc_val = Vec::with_capacity(nnz);
        for j in 0..n {
            let cs = col_scale[j];
            let s = col_ptr[j];
            let e = col_ptr[j + 1];
            for k in s..e {
                let r = csc_row[k] as usize;
                csc_val.push(lp.csc.values[k] * row_scale[r] * cs);
            }
        }

        // Build CSR in O(nnz + m + n).
        let mut row_counts = vec![0usize; m];
        for &r in &csc_row {
            row_counts[r as usize] += 1;
        }
        let mut row_ptr = Vec::with_capacity(m + 1);
        let mut acc = 0usize;
        row_ptr.push(0);
        for &c in &row_counts {
            acc += c;
            row_ptr.push(acc);
        }
        let mut next = row_ptr[..m].to_vec();
        let mut csr_col = vec![0u32; nnz];
        let mut csr_val = vec![0.0f64; nnz];
        for j in 0..n {
            let s = col_ptr[j];
            let e = col_ptr[j + 1];
            let j_u32 = j as u32;
            for k in s..e {
                let r = csc_row[k] as usize;
                let dst = next[r];
                csr_col[dst] = j_u32;
                csr_val[dst] = csc_val[k];
                next[r] = dst + 1;
            }
        }

        Self {
            n_rows: m,
            n_cols: n,
            base_n_rows: m,
            base_nnz: nnz,
            row_ptr,
            csr_col,
            csr_val,
            col_ptr,
            csc_row,
            csc_val,
            cut_col_head: vec![CUT_NONE; n],
            cut_entry_col: Vec::new(),
            cut_entry_row: Vec::new(),
            cut_entry_val: Vec::new(),
            cut_entry_prev: Vec::new(),
        }
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.csr_val.len()
    }

    #[inline]
    pub fn has_cuts(&self) -> bool {
        self.n_rows > self.base_n_rows
    }

    #[inline]
    pub fn row(&self, r: usize) -> (&[u32], &[f64]) {
        let s = self.row_ptr[r];
        let e = self.row_ptr[r + 1];
        (&self.csr_col[s..e], &self.csr_val[s..e])
    }

    /// No-op for API parity (base CSC is immutable and cut CSC is always up to date).
    #[inline]
    pub fn ensure_csc(&mut self) {}

    /// Base CSC slice for column `j` (contains all entries in rows `0..base_n_rows`).
    #[inline]
    pub fn base_col(&self, j: usize) -> (&[u32], &[f64]) {
        let s = self.col_ptr[j];
        let e = self.col_ptr[j + 1];
        (&self.csc_row[s..e], &self.csc_val[s..e])
    }

    /// Returns column `j` when no active cuts exist (or no cut touches column `j`).
    #[inline]
    pub fn col(&self, j: usize) -> (&[u32], &[f64]) {
        debug_assert!(
            self.cut_col_head[j] == CUT_NONE,
            "use col_with_cuts / gather_col when active cuts touch column j"
        );
        self.base_col(j)
    }

    /// Zero-copy fast path when column `j` has no cut entries; otherwise gathers base + cut
    /// entries (with cut rows ordered ascending) into `rows_buf` / `vals_buf`.
    #[inline]
    pub fn col_slice<'a>(
        &'a self,
        j: usize,
        rows_buf: &'a mut Vec<u32>,
        vals_buf: &'a mut Vec<f64>,
    ) -> (&'a [u32], &'a [f64]) {
        let head = self.cut_col_head[j];
        if head == CUT_NONE {
            return self.base_col(j);
        }
        self.gather_col_with_cuts(j, head, rows_buf, vals_buf);
        (rows_buf.as_slice(), vals_buf.as_slice())
    }

    fn gather_col_with_cuts(
        &self,
        j: usize,
        head: u32,
        rows_buf: &mut Vec<u32>,
        vals_buf: &mut Vec<f64>,
    ) {
        let (b_rows, b_vals) = self.base_col(j);
        rows_buf.clear();
        vals_buf.clear();
        rows_buf.extend_from_slice(b_rows);
        vals_buf.extend_from_slice(b_vals);
        let cut_start = rows_buf.len();
        let mut cur = head;
        while cur != CUT_NONE {
            let idx = cur as usize;
            rows_buf.push(self.cut_entry_row[idx]);
            vals_buf.push(self.cut_entry_val[idx]);
            cur = self.cut_entry_prev[idx];
        }
        // Linked list is newest-cut-first (descending row index); reverse the tiny cut suffix
        // so rows stay strictly ascending!
        rows_buf[cut_start..].reverse();
        vals_buf[cut_start..].reverse();
    }

    /// Computes dot product `A[:, j]^T vec` (including any active cuts) without allocating.
    #[inline]
    pub fn col_dot(&self, j: usize, vec: &[f64]) -> f64 {
        let (b_rows, b_vals) = self.base_col(j);
        let mut dot = nm_simd::sparse_dot_f64(b_rows, b_vals, vec);
        let mut cur = self.cut_col_head[j];
        while cur != CUT_NONE {
            let idx = cur as usize;
            let r = self.cut_entry_row[idx] as usize;
            dot = self.cut_entry_val[idx].mul_add(vec[r], dot);
            cur = self.cut_entry_prev[idx];
        }
        dot
    }

    /// Accumulates `dense[r] += scale * A[r, j]` for column `j` (including active cuts).
    #[inline]
    pub fn col_axpy(&self, j: usize, scale: f64, dense: &mut [f64]) {
        let (b_rows, b_vals) = self.base_col(j);
        for (&r, &v) in b_rows.iter().zip(b_vals.iter()) {
            dense[r as usize] = scale.mul_add(v, dense[r as usize]);
        }
        let mut cur = self.cut_col_head[j];
        while cur != CUT_NONE {
            let idx = cur as usize;
            let r = self.cut_entry_row[idx] as usize;
            dense[r] = scale.mul_add(self.cut_entry_val[idx], dense[r]);
            cur = self.cut_entry_prev[idx];
        }
    }

    /// Returns base CSC view (valid when `!self.has_cuts()`).
    #[inline]
    pub fn csc_view(&self) -> CscView<'_> {
        debug_assert!(
            !self.has_cuts(),
            "use extract_basis_csc when cuts are active"
        );
        CscView {
            m: self.n_rows,
            n: self.n_cols,
            col_ptr: &self.col_ptr,
            row_idx: &self.csc_row,
            values: &self.csc_val,
        }
    }

    /// Extracts the exact square `m x m` simplex basis CSC matrix into preallocated buffers.
    ///
    /// - Strictly `O(nnz(B))` (avoids `O(nnz(A))` validation and full-CSC rebuilds on cuts!).
    /// - Preserves ascending row order on every column so `nm-lu`'s `CleanBasis::from_csc`
    ///   takes its zero-scatter fast path.
    pub fn extract_basis_csc(
        &self,
        basic_vars: &[u32],
        out_col_ptr: &mut Vec<usize>,
        out_row_idx: &mut Vec<u32>,
        out_val: &mut Vec<f64>,
    ) {
        let m = self.n_rows;
        let n = self.n_cols;
        debug_assert_eq!(basic_vars.len(), m);

        out_col_ptr.clear();
        out_col_ptr.reserve(m + 1);
        out_row_idx.clear();
        out_val.clear();
        out_col_ptr.push(0);

        let has_cuts = self.has_cuts();
        for &bv_u32 in basic_vars {
            let bv = bv_u32 as usize;
            if bv < n {
                let (b_rows, b_vals) = self.base_col(bv);
                out_row_idx.extend_from_slice(b_rows);
                out_val.extend_from_slice(b_vals);
                if has_cuts {
                    let head = self.cut_col_head[bv];
                    if head != CUT_NONE {
                        let cut_start = out_row_idx.len();
                        let mut cur = head;
                        while cur != CUT_NONE {
                            let idx = cur as usize;
                            out_row_idx.push(self.cut_entry_row[idx]);
                            out_val.push(self.cut_entry_val[idx]);
                            cur = self.cut_entry_prev[idx];
                        }
                        out_row_idx[cut_start..].reverse();
                        out_val[cut_start..].reverse();
                    }
                }
            } else {
                out_row_idx.push((bv - n) as u32);
                out_val.push(-1.0);
            }
            out_col_ptr.push(out_row_idx.len());
        }
    }

    /// Appends a single scaled row (indices sorted & deduplicated) in strict `O(cols.len())`.
    pub fn push_row(&mut self, cols: &[u32], vals: &[f64]) {
        debug_assert_eq!(cols.len(), vals.len());
        let r_u32 = self.n_rows as u32;
        self.csr_col.extend_from_slice(cols);
        self.csr_val.extend_from_slice(vals);
        self.row_ptr.push(self.csr_col.len());
        self.n_rows += 1;

        // Incrementally link cut entries into per-column head chains.
        let extra = cols.len();
        self.cut_entry_col.reserve(extra);
        self.cut_entry_row.reserve(extra);
        self.cut_entry_val.reserve(extra);
        self.cut_entry_prev.reserve(extra);
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            let c = c_u32 as usize;
            let entry_idx = self.cut_entry_row.len() as u32;
            let prev = self.cut_col_head[c];
            self.cut_entry_col.push(c_u32);
            self.cut_entry_row.push(r_u32);
            self.cut_entry_val.push(v);
            self.cut_entry_prev.push(prev);
            self.cut_col_head[c] = entry_idx;
        }
    }

    /// Truncates back to `new_n_rows` in strict `O(nnz(popped_cuts))`!
    pub fn truncate_rows(&mut self, new_n_rows: usize) {
        assert!(new_n_rows >= self.base_n_rows && new_n_rows <= self.n_rows);
        if new_n_rows == self.n_rows {
            return;
        }
        let new_nnz = self.row_ptr[new_n_rows];
        let new_cut_nnz = new_nnz - self.base_nnz;

        // Unwind incremental cut CSC stack in reverse push order (exact LIFO!).
        let old_cut_nnz = self.cut_entry_row.len();
        for idx in (new_cut_nnz..old_cut_nnz).rev() {
            let c = self.cut_entry_col[idx] as usize;
            self.cut_col_head[c] = self.cut_entry_prev[idx];
        }
        self.cut_entry_col.truncate(new_cut_nnz);
        self.cut_entry_row.truncate(new_cut_nnz);
        self.cut_entry_val.truncate(new_cut_nnz);
        self.cut_entry_prev.truncate(new_cut_nnz);

        self.row_ptr.truncate(new_n_rows + 1);
        self.csr_col.truncate(new_nnz);
        self.csr_val.truncate(new_nnz);
        self.n_rows = new_n_rows;
    }
}

/// Complete internal model for dual simplex (scaled + unscaled mirrors for exact verification).
#[derive(Debug, Clone)]
pub struct InternalModel {
    pub sense: Sense,
    pub sense_sign: f64,
    pub obj_offset_int: f64,
    pub n_cols: usize,
    pub n_rows: usize,
    pub base_n_rows: usize,

    /// Power-of-2 row scales `D_r` (length `n_rows`).
    pub row_scale: Vec<f64>,
    /// Power-of-2 col scales `D_c` (length `n_cols`).
    pub col_scale: Vec<f64>,
    /// Whether any non-unit scaling is active.
    pub is_scaled: bool,

    /// Scaled constraint matrix `A_s = D_r A D_c`.
    pub mat: DynamicMatrix,

    /// Scaled internal minimization costs (length `n_cols + n_rows`; logicals are 0.0).
    pub cost: Vec<f64>,
    /// Scaled lower bounds for all variables `0..n_cols + n_rows`.
    pub lower: Vec<f64>,
    /// Scaled upper bounds for all variables `0..n_cols + n_rows`.
    pub upper: Vec<f64>,

    /// Unscaled internal minimization costs for structural columns (length `n_cols`).
    pub unscaled_cost: Vec<f64>,
    /// Unscaled lower bounds for all variables `0..n_cols + n_rows`.
    pub unscaled_lower: Vec<f64>,
    /// Unscaled upper bounds for all variables `0..n_cols + n_rows`.
    pub unscaled_upper: Vec<f64>,

    /// Characteristic floor for perturbing zero-cost variables without distorting real costs.
    pub zero_cost_pert_floor: f64,
}

impl InternalModel {
    /// Builds the computational model from an `LpProblem`.
    pub fn from_lp(
        lp: &LpProblem,
        enable_scaling: bool,
        scale_trigger: f64,
    ) -> Result<Self, CoreError> {
        lp.validate()?;
        let n = lp.n_cols();
        let m = lp.n_rows();
        let sense = lp.sense;
        let sense_sign = sense.sign();
        let obj_offset_int = sense_sign * lp.obj_offset;

        // Compute power-of-2 Ruiz scaling if enabled and dynamism exceeds trigger.
        let (row_scale, col_scale, is_scaled) = if enable_scaling && m > 0 && n > 0 {
            compute_ruiz_pow2_scaling(lp, scale_trigger)
        } else {
            (vec![1.0; m], vec![1.0; n], false)
        };

        let mat = DynamicMatrix::from_lp_scaled(lp, &row_scale, &col_scale);

        let total = n + m;
        let mut cost = vec![0.0; total];
        let mut lower = vec![0.0; total];
        let mut upper = vec![0.0; total];
        let mut unscaled_cost = vec![0.0; n];
        let mut unscaled_lower = vec![0.0; total];
        let mut unscaled_upper = vec![0.0; total];

        let mut nz_costs: Vec<f64> = Vec::new();
        for j in 0..n {
            let c_int = sense_sign * lp.obj[j];
            let cs = col_scale[j];
            unscaled_cost[j] = c_int;
            unscaled_lower[j] = lp.lower[j];
            unscaled_upper[j] = lp.upper[j];

            let c_s = c_int * cs;
            cost[j] = c_s;
            if c_s != 0.0 {
                nz_costs.push(c_s.abs());
            }
            lower[j] = scale_bound(lp.lower[j], 1.0 / cs);
            upper[j] = scale_bound(lp.upper[j], 1.0 / cs);
        }
        for i in 0..m {
            let (lo, hi) = lp.row_bounds(i);
            let rs = row_scale[i];
            unscaled_lower[n + i] = lo;
            unscaled_upper[n + i] = hi;
            lower[n + i] = scale_bound(lo, rs);
            upper[n + i] = scale_bound(hi, rs);
        }

        let zero_cost_pert_floor = if nz_costs.is_empty() {
            1.0
        } else {
            let mid = nz_costs.len() / 2;
            let (_, med, _) = nz_costs.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            (*med * 0.25).clamp(1e-2, 1.0)
        };

        Ok(Self {
            sense,
            sense_sign,
            obj_offset_int,
            n_cols: n,
            n_rows: m,
            base_n_rows: m,
            row_scale,
            col_scale,
            is_scaled,
            mat,
            cost,
            lower,
            upper,
            unscaled_cost,
            unscaled_lower,
            unscaled_upper,
            zero_cost_pert_floor,
        })
    }

    #[inline]
    pub fn n_vars(&self) -> usize {
        self.n_cols + self.n_rows
    }

    /// Returns the scale factor `scale(v)` mapping internal variable `v_s` to unscaled `v`:
    /// - Structural `j < n_cols`: `x[j] = col_scale[j] * x_s[j]` -> returns `col_scale[j]`.
    /// - Logical `n_cols + i`: `s[i] = (1.0 / row_scale[i]) * s_s[i]` -> returns `1.0 / row_scale[i]`.
    #[inline]
    pub fn var_unscale(&self, v: usize) -> f64 {
        if v < self.n_cols {
            self.col_scale[v]
        } else {
            1.0 / self.row_scale[v - self.n_cols]
        }
    }

    /// Updates bounds of structural column `col` (in unscaled coordinates).
    #[inline]
    pub fn set_col_bounds(&mut self, col: usize, new_lower: f64, new_upper: f64) {
        self.unscaled_lower[col] = new_lower;
        self.unscaled_upper[col] = new_upper;
        let inv_cs = 1.0 / self.col_scale[col];
        self.lower[col] = scale_bound(new_lower, inv_cs);
        self.upper[col] = scale_bound(new_upper, inv_cs);
    }

    /// Appends cutting planes as new constraint rows. Returns number of rows appended.
    pub fn append_cuts(&mut self, cuts: &[Cut]) -> usize {
        if cuts.is_empty() {
            return 0;
        }
        let n = self.n_cols;
        let mut pairs: Vec<(u32, f64)> = Vec::new();
        let mut cols: Vec<u32> = Vec::new();
        let mut vals: Vec<f64> = Vec::new();

        for cut in cuts {
            cols.clear();
            vals.clear();

            // Fast path: check if cut.indices is already strictly sorted ascending (the common GMI case).
            let mut strictly_sorted = true;
            let mut prev_idx: Option<u32> = None;
            for &idx in &cut.indices {
                if let Some(p) = prev_idx {
                    if idx <= p {
                        strictly_sorted = false;
                        break;
                    }
                }
                prev_idx = Some(idx);
            }

            let mut max_scaled = 0.0f64;
            if strictly_sorted {
                cols.reserve(cut.indices.len());
                vals.reserve(cut.indices.len());
                for (&idx, &coeff) in cut.indices.iter().zip(cut.coeffs.iter()) {
                    let c = idx as usize;
                    if c < n && coeff.is_finite() && coeff.abs() > 1e-15 {
                        let v = coeff * self.col_scale[c];
                        max_scaled = max_scaled.max(v.abs());
                        cols.push(idx);
                        vals.push(v);
                    }
                }
            } else {
                pairs.clear();
                for (&idx, &coeff) in cut.indices.iter().zip(cut.coeffs.iter()) {
                    let c = idx as usize;
                    if c < n && coeff != 0.0 && coeff.is_finite() {
                        pairs.push((idx, coeff));
                    }
                }
                pairs.sort_unstable_by_key(|&(idx, _)| idx);

                let mut k = 0;
                while k < pairs.len() {
                    let idx = pairs[k].0;
                    let mut sum = pairs[k].1;
                    k += 1;
                    while k < pairs.len() && pairs[k].0 == idx {
                        sum += pairs[k].1;
                        k += 1;
                    }
                    if sum.abs() > 1e-15 {
                        let v = sum * self.col_scale[idx as usize];
                        max_scaled = max_scaled.max(v.abs());
                        cols.push(idx);
                        vals.push(v);
                    }
                }
            }

            let rs = if self.is_scaled && max_scaled > 0.0 {
                pow2_inv(max_scaled)
            } else {
                1.0
            };
            if rs != 1.0 {
                for v in &mut vals {
                    *v *= rs;
                }
            }

            let (lo, hi) = cut.sense.bounds(cut.rhs, 0.0);
            self.mat.push_row(&cols, &vals);
            self.row_scale.push(rs);
            self.cost.push(0.0);
            self.unscaled_lower.push(lo);
            self.unscaled_upper.push(hi);
            self.lower.push(scale_bound(lo, rs));
            self.upper.push(scale_bound(hi, rs));
            self.n_rows += 1;
        }
        cuts.len()
    }

    /// Removes the last `count` cuts (never popping original base LP rows).
    pub fn pop_cuts(&mut self, count: usize) -> usize {
        let added = self.n_rows - self.base_n_rows;
        let to_pop = count.min(added);
        if to_pop == 0 {
            return 0;
        }
        let new_m = self.n_rows - to_pop;
        let new_total = self.n_cols + new_m;
        self.mat.truncate_rows(new_m);
        self.row_scale.truncate(new_m);
        self.cost.truncate(new_total);
        self.lower.truncate(new_total);
        self.upper.truncate(new_total);
        self.unscaled_lower.truncate(new_total);
        self.unscaled_upper.truncate(new_total);
        self.n_rows = new_m;
        to_pop
    }

    /// Builds `nm_lu::BasisCol` descriptor array from `basic_vars` (kept for API parity).
    pub fn fill_basis_cols(&self, basic_vars: &[u32], out: &mut Vec<BasisCol>) {
        out.clear();
        out.reserve(basic_vars.len());
        let n = self.n_cols;
        for &v in basic_vars {
            let vu = v as usize;
            if vu < n {
                out.push(BasisCol::Structural(vu));
            } else {
                out.push(BasisCol::Unit {
                    row: vu - n,
                    coeff: -1.0,
                });
            }
        }
    }
}

#[inline]
fn scale_bound(bound: f64, factor: f64) -> f64 {
    if bound.is_finite() {
        bound * factor
    } else {
        bound
    }
}

/// Returns the power of 2 closest to `1.0 / val` (clamped to `[2^-30, 2^30]`).
#[inline]
fn pow2_inv(val: f64) -> f64 {
    if !val.is_finite() || val <= 0.0 {
        return 1.0;
    }
    let exp = (-val.log2()).round().clamp(-30.0, 30.0) as i32;
    2.0f64.powi(exp)
}

/// Computes exact power-of-2 Ruiz infinity-norm equilibration `(D_r, D_c)`.
///
/// Activates when either per-column dynamism exceeds `trigger` (with overall dynamism > `trigger`)
/// OR overall matrix dynamism exceeds `1e8`. This avoids over-scaling well-conditioned network /
/// CFLP matrices (such as `ta1-UUM` where every column has uniform magnitude `max_col_dyn = 1.0`)
/// while still equilibrating ill-conditioned LP constraint matrices.
fn compute_ruiz_pow2_scaling(lp: &LpProblem, trigger: f64) -> (Vec<f64>, Vec<f64>, bool) {
    let m = lp.n_rows();
    let n = lp.n_cols();
    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0f64;
    let mut max_col_dyn = 1.0f64;
    for j in 0..n {
        let (_, vals) = lp.csc.col(j);
        let mut c_min = f64::INFINITY;
        let mut c_max = 0.0f64;
        for &v in vals {
            let av = v.abs();
            if av > 0.0 {
                if av < min_a {
                    min_a = av;
                }
                if av > max_a {
                    max_a = av;
                }
                if av < c_min {
                    c_min = av;
                }
                if av > c_max {
                    c_max = av;
                }
            }
        }
        if c_max > 0.0 && c_min.is_finite() {
            let cd = c_max / c_min;
            if cd > max_col_dyn {
                max_col_dyn = cd;
            }
        }
    }
    if max_a == 0.0 || !min_a.is_finite() {
        return (vec![1.0; m], vec![1.0; n], false);
    }
    let global_dyn = max_a / min_a;
    let need_scale = (global_dyn > trigger && max_col_dyn >= trigger * 0.5) || global_dyn > 1e8;
    if !need_scale {
        return (vec![1.0; m], vec![1.0; n], false);
    }

    let mut dr = vec![1.0f64; m];
    let mut dc = vec![1.0f64; n];
    let mut row_max = vec![0.0f64; m];
    let mut col_max = vec![0.0f64; n];

    // 8 sweeps of infinity-norm Ruiz equilibration, rounded to exact powers of 2 at the end.
    for _ in 0..8 {
        row_max.fill(0.0);
        col_max.fill(0.0);
        for j in 0..n {
            let cs = dc[j];
            let (rows, vals) = lp.csc.col(j);
            let mut cmax = 0.0f64;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let ru = r as usize;
                let av = (v * dr[ru] * cs).abs();
                if av > cmax {
                    cmax = av;
                }
                if av > row_max[ru] {
                    row_max[ru] = av;
                }
            }
            col_max[j] = cmax;
        }
        let mut max_dev = 0.0f64;
        for i in 0..m {
            let rm = row_max[i];
            if rm > 1e-30 {
                let f = 1.0 / rm.sqrt();
                dr[i] *= f;
                max_dev = max_dev.max((1.0 - rm).abs());
            }
        }
        for j in 0..n {
            let cm = col_max[j];
            if cm > 1e-30 {
                let f = 1.0 / cm.sqrt();
                dc[j] *= f;
                max_dev = max_dev.max((1.0 - cm).abs());
            }
        }
        if max_dev < 1e-2 {
            break;
        }
    }

    // Round every factor to an exact power of 2 (zero mantissa rounding error!).
    let mut any_non_unit = false;
    for s in &mut dr {
        let exp = s.log2().round().clamp(-24.0, 24.0) as i32;
        *s = 2.0f64.powi(exp);
        if *s != 1.0 {
            any_non_unit = true;
        }
    }
    for s in &mut dc {
        let exp = s.log2().round().clamp(-24.0, 24.0) as i32;
        *s = 2.0f64.powi(exp);
        if *s != 1.0 {
            any_non_unit = true;
        }
    }
    (dr, dc, any_non_unit)
}
