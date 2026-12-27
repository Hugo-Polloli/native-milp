//! Basis identification and primal superbasic crossover from an interior-point solution.
//!
//! Produces a valid, nonsingular `nm_core::Basis` (passing `Basis::is_valid(m, n)`)
//! ready for dual/primal simplex cleanup by:
//! 1. Partitioning structural and row-logical variables into free / superbasic / at-bound
//!    candidates using interior-point primal-dual indicators.
//! 2. Extracting a maximum-priority nonsingular `m x m` basis via incremental sparse
//!    threshold-pivoted LU factorization (guaranteeing exact rank `m` over `[A | -I]`).
//! 3. Pushing remaining superbasic variables to their bounds via primal ratio tests and
//!    basis exchanges while maintaining feasibility and optimality.

use std::time::Instant;

use nm_core::{Basis, BasisStatus, IndexedVec, LpProblem, Sense};

use crate::deadline_exceeded;

/// Diagnostics reported by basis crossover.
#[derive(Debug, Clone, Default)]
pub struct CrossoverStats {
    pub initial_superbasics: usize,
    pub remaining_superbasics: usize,
    pub superbasic_pushes: usize,
    pub basis_swaps: usize,
    pub basis_rank: usize,
    pub used_crossover_primal: bool,
}

/// Output of basis crossover.
#[derive(Debug, Clone)]
pub struct CrossoverOutput {
    pub basis: Basis,
    pub primal: Vec<f64>,
    pub dual: Vec<f64>,
    pub reduced_costs: Vec<f64>,
    pub obj: f64,
    pub stats: CrossoverStats,
}

/// Sparse left-looking LU factorization of the active `m x m` basis `B`
/// built incrementally over `[A | -I]` with ascending-nnz refactor ordering and reusable buffers.
struct SparseBasisLu {
    m: usize,
    /// `piv_row_of_step[k]` = row index eliminated at step `k`.
    piv_row_of_step: Vec<usize>,
    /// `step_of_row[r]` = `Some(k)` if row `r` was eliminated at step `k`.
    step_of_row: Vec<Option<usize>>,
    /// `basis_slot_of_step[k]` = index into `basic_vars` for the column factored at step `k`.
    basis_slot_of_step: Vec<usize>,
    /// Strict lower factor `L`: column `k` stores `(row, l_rk)` for rows not yet eliminated at step `k`.
    l_cols: Vec<Vec<(u32, f64)>>,
    /// Upper factor `U`: column `k` stores `(step_s, u_sk)` for `step_s < k` plus diagonal `u_diag[k]`.
    u_cols: Vec<Vec<(u32, f64)>>,
    u_diag: Vec<f64>,
    /// Reusable workspaces (zero heap churn per column / FTRAN / BTRAN).
    work: IndexedVec,
    touched_steps: Vec<usize>,
    step_mark: Vec<u32>,
    step_stamp: u32,
    dfs_stack: Vec<usize>,
    ftran_y: Vec<f64>,
    ftran_step_x: Vec<f64>,
    btran_z: Vec<f64>,
    u_col_scratch: Vec<(u32, f64)>,
    order_buf: Vec<(usize, usize)>,
}

impl SparseBasisLu {
    fn new(m: usize) -> Self {
        Self {
            m,
            piv_row_of_step: Vec::with_capacity(m),
            step_of_row: vec![None; m],
            basis_slot_of_step: Vec::with_capacity(m),
            l_cols: Vec::with_capacity(m),
            u_cols: Vec::with_capacity(m),
            u_diag: Vec::with_capacity(m),
            work: IndexedVec::new(m),
            touched_steps: Vec::with_capacity(m),
            step_mark: vec![0u32; m],
            step_stamp: 0,
            dfs_stack: Vec::with_capacity(m),
            ftran_y: vec![0.0; m],
            ftran_step_x: vec![0.0; m],
            btran_z: vec![0.0; m],
            u_col_scratch: Vec::with_capacity(64),
            order_buf: Vec::with_capacity(m),
        }
    }

    #[inline]
    fn rank(&self) -> usize {
        self.piv_row_of_step.len()
    }

    /// Attempts to append row-logical column `-e_row` to the basis at slot `basis_slot`.
    /// Fast O(1) path whenever `row` is still unpivoted!
    fn try_add_logical(&mut self, row: usize) -> bool {
        let slot = self.rank();
        self.try_add_logical_with_slot(row, slot)
    }

    fn try_add_logical_with_slot(&mut self, row: usize, basis_slot: usize) -> bool {
        if self.step_of_row[row].is_none() {
            let k = self.rank();
            self.piv_row_of_step.push(row);
            self.step_of_row[row] = Some(k);
            self.basis_slot_of_step.push(basis_slot);
            self.l_cols.push(Vec::new());
            self.u_cols.push(Vec::new());
            self.u_diag.push(-1.0);
            return true;
        }
        let r_arr = [row as u32];
        let v_arr = [-1.0f64];
        self.try_add_column_with_slot(&r_arr, &v_arr, 1e-7, basis_slot)
    }

    /// Attempts to append sparse column `(rows, vals)` to the basis.
    fn try_add_column(&mut self, rows: &[u32], vals: &[f64], piv_tol: f64) -> bool {
        let slot = self.rank();
        self.try_add_column_with_slot(rows, vals, piv_tol, slot)
    }

    /// Attempts to append sparse column `(rows, vals)` to the basis with explicit `basis_slot`.
    /// Returns `true` if linearly independent (pivot >= `piv_tol * col_scale`), `false` otherwise.
    fn try_add_column_with_slot(
        &mut self,
        rows: &[u32],
        vals: &[f64],
        piv_tol: f64,
        basis_slot: usize,
    ) -> bool {
        if self.rank() >= self.m || rows.is_empty() {
            return false;
        }

        // O(nnz) zero-fill fast path: if none of this column's rows have been pivoted yet,
        // skip `IndexedVec`, DFS reachability, and sorting completely!
        let mut any_pivoted = false;
        let mut max_abs = 0.0f64;
        let mut best_idx = 0usize;
        for (idx, (&r, &v)) in rows.iter().zip(vals.iter()).enumerate() {
            if v == 0.0 {
                continue;
            }
            if self.step_of_row[r as usize].is_some() {
                any_pivoted = true;
                break;
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
                best_idx = idx;
            }
        }
        if !any_pivoted {
            if max_abs == 0.0 || max_abs < piv_tol * max_abs.max(1.0) {
                return false;
            }
            let best_row = rows[best_idx] as usize;
            let piv_val = vals[best_idx];
            let inv_piv = 1.0 / piv_val;
            let mut l_col: Vec<(u32, f64)> = Vec::with_capacity(rows.len().saturating_sub(1));
            for (idx, (&r, &v)) in rows.iter().zip(vals.iter()).enumerate() {
                if idx != best_idx {
                    let lv = v * inv_piv;
                    if lv.abs() > 1e-13 {
                        l_col.push((r, lv));
                    }
                }
            }
            let k = self.rank();
            self.piv_row_of_step.push(best_row);
            self.step_of_row[best_row] = Some(k);
            self.basis_slot_of_step.push(basis_slot);
            self.l_cols.push(l_col);
            self.u_cols.push(Vec::new());
            self.u_diag.push(piv_val);
            return true;
        }

        self.work.clear();
        let mut col_norm = 0.0f64;
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            if v != 0.0 {
                self.work.add(r as usize, v);
                col_norm = col_norm.max(v.abs());
            }
        }
        if col_norm == 0.0 {
            return false;
        }

        self.collect_reachable_steps();
        let n_touched = self.touched_steps.len();
        self.u_col_scratch.clear();
        if n_touched * 4 >= self.rank() && self.rank() >= 64 {
            // Dense elimination sweep avoids O(k log k) sort when >25% of steps are touched.
            let stamp = self.step_stamp;
            for s in 0..self.rank() {
                if self.step_mark[s] == stamp {
                    let pr = self.piv_row_of_step[s];
                    let mult = self.work.get(pr);
                    if mult.abs() > 1e-14 {
                        self.u_col_scratch.push((s as u32, mult));
                        for &(r, lv) in &self.l_cols[s] {
                            self.work.add(r as usize, -mult * lv);
                        }
                    }
                }
            }
        } else {
            self.touched_steps.sort_unstable();
            for idx in 0..n_touched {
                let s = self.touched_steps[idx];
                let pr = self.piv_row_of_step[s];
                let mult = self.work.get(pr);
                if mult.abs() > 1e-14 {
                    self.u_col_scratch.push((s as u32, mult));
                    for &(r, lv) in &self.l_cols[s] {
                        self.work.add(r as usize, -mult * lv);
                    }
                }
            }
        }

        let mut max_unpiv = 0.0f64;
        let mut best_row = usize::MAX;
        for &r_u32 in self.work.indices() {
            let r = r_u32 as usize;
            if self.step_of_row[r].is_none() {
                let av = self.work.get(r).abs();
                if av > max_unpiv {
                    max_unpiv = av;
                    best_row = r;
                }
            }
        }

        let thresh = piv_tol * col_norm.max(1.0);
        if best_row == usize::MAX || max_unpiv < thresh {
            self.work.clear();
            return false;
        }

        let piv_val = self.work.get(best_row);
        let inv_piv = 1.0 / piv_val;
        let mut l_col: Vec<(u32, f64)> = Vec::new();
        for &r_u32 in self.work.indices() {
            let r = r_u32 as usize;
            if r != best_row && self.step_of_row[r].is_none() {
                let v = self.work.get(r) * inv_piv;
                if v.abs() > 1e-13 {
                    l_col.push((r_u32, v));
                }
            }
        }

        let k = self.rank();
        self.piv_row_of_step.push(best_row);
        self.step_of_row[best_row] = Some(k);
        self.basis_slot_of_step.push(basis_slot);
        self.l_cols.push(l_col);
        self.u_cols.push(self.u_col_scratch.clone());
        self.u_diag.push(piv_val);
        self.work.clear();
        true
    }

    /// Rebuilds the LU factorization from scratch in ascending column-nnz order (logicals
    /// and singletons first to minimize fill!), falling back to original `basic_vars` order
    /// if ascending order encounters numerical cancellation.
    /// Returns `None` if `deadline` expires before completion, `Some(true)` on full rank,
    /// or `Some(false)` if numerically rank-deficient.
    fn refactor_basis_with_deadline(
        &mut self,
        lp: &LpProblem,
        basic_vars: &[u32],
        deadline: Option<Instant>,
    ) -> Option<bool> {
        if deadline_exceeded(deadline) {
            return None;
        }
        self.order_buf.clear();
        let n = lp.n_cols();
        for (slot, &v) in basic_vars.iter().enumerate() {
            let vu = v as usize;
            let nnz = if vu < n { lp.csc.col_nnz(vu) + 1 } else { 0 };
            self.order_buf.push((nnz, slot));
        }
        self.order_buf.sort_unstable();

        if self.refactor_in_order_with_deadline(lp, basic_vars, true, 1e-12, deadline)? {
            return Some(true);
        }
        self.refactor_in_order_with_deadline(lp, basic_vars, false, 1e-13, deadline)
    }

    fn refactor_in_order_with_deadline(
        &mut self,
        lp: &LpProblem,
        basic_vars: &[u32],
        use_order_buf: bool,
        piv_tol: f64,
        deadline: Option<Instant>,
    ) -> Option<bool> {
        let m = self.m;
        let n = lp.n_cols();
        self.piv_row_of_step.clear();
        self.step_of_row.fill(None);
        self.basis_slot_of_step.clear();
        self.l_cols.clear();
        self.u_cols.clear();
        self.u_diag.clear();

        let len = basic_vars.len();
        for idx in 0..len {
            if (idx & 63) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            let slot = if use_order_buf {
                self.order_buf[idx].1
            } else {
                idx
            };
            let vu = basic_vars[slot] as usize;
            let ok = if vu < n {
                let (rows, vals) = lp.csc.col(vu);
                self.try_add_column_with_slot(rows, vals, piv_tol, slot)
            } else {
                self.try_add_logical_with_slot(vu - n, slot)
            };
            if !ok {
                return Some(false);
            }
        }
        Some(self.rank() == m)
    }

    /// Hyper-sparse FTRAN for a single sparse column RHS `(rows, vals)` scaled by `scale`.
    /// Exploits sparse DAG reachability so superbasic pushes avoid O(m) full-L sweeps.
    fn ftran_sparse(&mut self, rows: &[u32], vals: &[f64], scale: f64, x_out: &mut [f64]) {
        let m = self.m;
        debug_assert_eq!(self.rank(), m);
        self.work.clear();
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            let sv = scale * v;
            if sv != 0.0 {
                self.work.add(r as usize, sv);
            }
        }
        self.collect_reachable_steps();
        self.touched_steps.sort_unstable();

        // Forward solve L y = rhs over reachable steps only.
        for idx in 0..self.touched_steps.len() {
            let k = self.touched_steps[idx];
            let pr = self.piv_row_of_step[k];
            let yk = self.work.get(pr);
            if yk != 0.0 {
                for &(r, lv) in &self.l_cols[k] {
                    self.work.add(r as usize, -lv * yk);
                }
            }
        }

        // Scatter nonzero `y` entries into step coordinates and backward-solve U x = P y.
        self.ftran_step_x.fill(0.0);
        let mut max_step = 0usize;
        let mut any_nz = false;
        for &r_u32 in self.work.indices() {
            let r = r_u32 as usize;
            let val = self.work.get(r);
            if val != 0.0 {
                if let Some(k) = self.step_of_row[r] {
                    self.ftran_step_x[k] = val;
                    if k > max_step {
                        max_step = k;
                    }
                    any_nz = true;
                }
            }
        }
        self.work.clear();

        if !any_nz {
            x_out.fill(0.0);
            return;
        }

        for k in (0..=max_step).rev() {
            let xk_raw = self.ftran_step_x[k];
            if xk_raw != 0.0 {
                let xk = xk_raw / self.u_diag[k];
                self.ftran_step_x[k] = xk;
                for &(s, uv) in &self.u_cols[k] {
                    self.ftran_step_x[s as usize] -= uv * xk;
                }
            }
        }
        for k in 0..m {
            x_out[self.basis_slot_of_step[k]] = self.ftran_step_x[k];
        }
    }

    /// Solves `B x = rhs` where `B[:, k]` is the `k`-th basic column in `basic_vars`.
    fn ftran(&mut self, rhs: &[f64], x_out: &mut [f64]) {
        let m = self.m;
        debug_assert_eq!(self.rank(), m);
        self.ftran_y.copy_from_slice(rhs);
        for k in 0..m {
            let pr = self.piv_row_of_step[k];
            let yk = self.ftran_y[pr];
            if yk != 0.0 {
                for &(r, lv) in &self.l_cols[k] {
                    self.ftran_y[r as usize] -= lv * yk;
                }
            }
        }
        for k in 0..m {
            self.ftran_step_x[k] = self.ftran_y[self.piv_row_of_step[k]];
        }
        for k in (0..m).rev() {
            let xk = self.ftran_step_x[k] / self.u_diag[k];
            self.ftran_step_x[k] = xk;
            if xk != 0.0 {
                for &(s, uv) in &self.u_cols[k] {
                    self.ftran_step_x[s as usize] -= uv * xk;
                }
            }
        }
        for k in 0..m {
            x_out[self.basis_slot_of_step[k]] = self.ftran_step_x[k];
        }
    }

    /// Solves `B^T y = c_B` (returns `y` in original row order).
    fn btran(&mut self, c_b: &[f64], y_out: &mut [f64]) {
        let m = self.m;
        debug_assert_eq!(self.rank(), m);
        for k in 0..m {
            let mut sum = c_b[self.basis_slot_of_step[k]];
            for &(s, uv) in &self.u_cols[k] {
                sum -= uv * self.btran_z[s as usize];
            }
            self.btran_z[k] = sum / self.u_diag[k];
        }
        y_out.fill(0.0);
        for k in 0..m {
            y_out[self.piv_row_of_step[k]] = self.btran_z[k];
        }
        for k in (0..m).rev() {
            let pr = self.piv_row_of_step[k];
            let mut sum = y_out[pr];
            for &(r, lv) in &self.l_cols[k] {
                sum -= lv * y_out[r as usize];
            }
            y_out[pr] = sum;
        }
    }

    fn collect_reachable_steps(&mut self) {
        self.touched_steps.clear();
        self.step_stamp = self.step_stamp.wrapping_add(1);
        if self.step_stamp == 0 {
            self.step_mark.fill(0);
            self.step_stamp = 1;
        }
        let stamp = self.step_stamp;

        self.dfs_stack.clear();
        for &r_u32 in self.work.indices() {
            if let Some(s) = self.step_of_row[r_u32 as usize] {
                if self.step_mark[s] != stamp {
                    self.step_mark[s] = stamp;
                    self.dfs_stack.push(s);
                }
            }
        }

        while let Some(s) = self.dfs_stack.pop() {
            self.touched_steps.push(s);
            for &(r_u32, _) in &self.l_cols[s] {
                if let Some(next_s) = self.step_of_row[r_u32 as usize] {
                    if self.step_mark[next_s] != stamp {
                        self.step_mark[next_s] = stamp;
                        self.dfs_stack.push(next_s);
                    }
                }
            }
        }
    }
}

/// Identifies a valid nonsingular `nm_core::Basis` from an interior-point solution
/// and pushes remaining superbasic variables to their bounds.
pub fn run_crossover(
    lp: &LpProblem,
    primal_ipm: &[f64],
    dual_ipm: &[f64],
    rc_ipm: &[f64],
) -> CrossoverOutput {
    run_crossover_with_deadline(lp, primal_ipm, dual_ipm, rc_ipm, None)
        .expect("unbounded crossover cannot time out")
}

/// Deadline-aware variant of [`run_crossover`].
/// Returns `None` if `deadline` expires before a valid nonsingular basis can be extracted.
pub fn run_crossover_with_deadline(
    lp: &LpProblem,
    primal_ipm: &[f64],
    dual_ipm: &[f64],
    rc_ipm: &[f64],
    deadline: Option<Instant>,
) -> Option<CrossoverOutput> {
    if deadline_exceeded(deadline) {
        return None;
    }
    let m = lp.n_rows();
    let n = lp.n_cols();
    let total = n + m;
    let sense_sign = lp.sense.sign();

    if m == 0 {
        let mut col_status = Vec::with_capacity(n);
        for j in 0..n {
            col_status.push(nonbasic_status_for_var(
                primal_ipm[j],
                lp.lower[j],
                lp.upper[j],
            ));
        }
        return Some(CrossoverOutput {
            basis: Basis::new(col_status, Vec::new()),
            primal: primal_ipm.to_vec(),
            dual: Vec::new(),
            reduced_costs: rc_ipm.to_vec(),
            obj: lp.eval_obj(primal_ipm),
            stats: CrossoverStats::default(),
        });
    }

    // 1. Build unified bounds & values for all `n + m` variables (`0..n` structural, `n..n+m` row logicals `s = A x`).
    let row_act = lp.eval_row_activities(primal_ipm);
    let mut x_all = vec![0.0f64; total];
    let mut lb_all = vec![0.0f64; total];
    let mut ub_all = vec![0.0f64; total];
    // Signed minimization reduced cost: `>= 0` at lower, `<= 0` at upper.
    let mut rc_min = vec![0.0f64; total];

    for j in 0..n {
        x_all[j] = primal_ipm[j];
        lb_all[j] = lp.lower[j];
        ub_all[j] = lp.upper[j];
        rc_min[j] = sense_sign * rc_ipm[j];
    }
    for i in 0..m {
        let (lo, hi) = lp.row_bounds(i);
        x_all[n + i] = row_act[i];
        lb_all[n + i] = lo;
        ub_all[n + i] = hi;
        // For `A x - s = 0` with Min sense, reduced cost of logical `s_i` is `+y_min[i]`.
        rc_min[n + i] = sense_sign * dual_ipm[i];
    }

    // 2. Score every variable by interior-point basicness indicator.
    //    Tier 3: free variables
    //    Tier 2: strictly interior superbasics (primal distance > tol and small |rc|)
    //    Tier 1: degenerate / near-bound non-fixed variables
    //    Tier 0: fixed variables (only used if forced by rank deficiency)
    let mut candidates: Vec<(u8, f64, usize)> = Vec::with_capacity(total);
    let mut is_superbasic = vec![false; total];
    let mut initial_superbasics = 0usize;

    for v in 0..total {
        let xv = x_all[v];
        let lo = lb_all[v];
        let hi = ub_all[v];
        let rc = rc_min[v].abs();

        let is_free = !lo.is_finite() && !hi.is_finite();
        let is_fixed = lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-11;

        if is_free {
            candidates.push((3, 1e12, v));
            is_superbasic[v] = true;
            initial_superbasics += 1;
        } else if is_fixed {
            candidates.push((0, -rc, v));
        } else {
            let d_lo = if lo.is_finite() {
                (xv - lo).max(0.0)
            } else {
                f64::INFINITY
            };
            let d_hi = if hi.is_finite() {
                (hi - xv).max(0.0)
            } else {
                f64::INFINITY
            };
            let d_p = d_lo.min(d_hi);
            let scale_x = 1.0 + xv.abs();
            let bound_tol = 1e-5 * scale_x;

            let ratio_score = if d_p.is_finite() {
                d_p / (d_p + rc + 1e-12)
            } else {
                1.0 / (1.0 + rc)
            };

            if d_p > bound_tol {
                is_superbasic[v] = true;
                initial_superbasics += 1;
                // Slightly prefer structural columns over logicals at equal score,
                // and strongly prefer strictly interior variables.
                let struct_bonus = if v < n { 1e-3 } else { 0.0 };
                candidates.push((2, ratio_score + struct_bonus, v));
            } else {
                // Near bound: prefer variables with smaller |rc| and prefer inequality slacks over eqs.
                candidates.push((1, ratio_score - 1e-6 * rc, v));
            }
        }
    }

    // Sort candidates by descending priority tier, preferring sparse / logical columns FIRST
    // within clearly interior (`tier >= 2`, `score >= 0.5`) and zero-rc at-bound (`tier == 1`)
    // groups so incremental LU avoids catastrophic dense-first fill-in on large LPs!
    // Tuple: `(tier, sub_band, nnz_key, neg_score_bits_or_score, var_idx)`
    let mut ordered: Vec<(u8, u8, usize, f64, usize)> = Vec::with_capacity(candidates.len());
    for &(tier, score, v) in &candidates {
        let nnz_key = if v >= n { 0usize } else { lp.csc.col_nnz(v) + 1 };
        let sub_band = match tier {
            3 => 2,
            2 => if score >= 0.5 { 2 } else { 1 },
            1 => if rc_min[v].abs() <= 1e-6 { 2 } else { 1 },
            _ => 0,
        };
        ordered.push((tier, sub_band, nnz_key, score, v));
    }
    ordered.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| {
                // Within high-confidence interior (`tier 2, band 2`) or zero-rc at-bound (`tier 1, band 2`),
                // insert sparse/logical columns first to keep L ultra-sparse during rank extraction!
                if a.1 == 2 && (a.0 == 2 || a.0 == 1) {
                    a.2.cmp(&b.2).then_with(|| b.3.total_cmp(&a.3))
                } else {
                    b.3.total_cmp(&a.3).then_with(|| a.2.cmp(&b.2))
                }
            })
            .then_with(|| a.4.cmp(&b.4))
    });

    // 3. Extract a maximum-priority nonsingular `m x m` basis using incremental sparse LU.
    let mut lu = SparseBasisLu::new(m);
    let mut is_basic = vec![false; total];
    let mut basic_vars: Vec<u32> = Vec::with_capacity(m);

    // Pass 1: strict pivot tolerance `1e-6` for numerical conditioning.
    // After all free + interior (`tier >= 2`) candidates are processed, cap consecutive
    // linear-dependence rejections on at-bound (`tier <= 1`) candidates for large LPs so
    // Pass 2's O(1) unpivoted logical completion finishes immediately instead of probing
    // thousands of dependent structural columns.
    let max_low_tier_rejects = if m >= 256 { 128usize } else { usize::MAX };
    let mut low_tier_rejects = 0usize;

    for (cand_idx, &(tier, _, _, _, v)) in ordered.iter().enumerate() {
        if (cand_idx & 63) == 0 && deadline_exceeded(deadline) {
            return None;
        }
        if lu.rank() == m {
            break;
        }
        if tier <= 1 && low_tier_rejects >= max_low_tier_rejects {
            break;
        }
        let accepted = if v < n {
            let (rows, vals) = lp.csc.col(v);
            lu.try_add_column(rows, vals, 1e-6)
        } else {
            lu.try_add_logical(v - n)
        };
        if accepted {
            is_basic[v] = true;
            basic_vars.push(v as u32);
            if tier <= 1 {
                low_tier_rejects = 0;
            }
        } else if tier <= 1 {
            low_tier_rejects += 1;
        }
    }

    // Pass 2: fill any remaining rank using unpivoted row logicals `-e_i` (guaranteed full rank m!).
    if lu.rank() < m {
        for i in 0..m {
            if (i & 255) == 0 && deadline_exceeded(deadline) {
                return None;
            }
            if lu.rank() == m {
                break;
            }
            let v = n + i;
            if !is_basic[v] && lu.try_add_logical(i) {
                is_basic[v] = true;
                basic_vars.push(v as u32);
            }
        }
    }

    debug_assert_eq!(lu.rank(), m);
    debug_assert_eq!(basic_vars.len(), m);

    // 4. Primal superbasic push: drive every nonbasic variable that is still strictly interior
    //    to one of its bounds while maintaining `A x - s = 0` and variable bounds!
    let mut superbasics_to_push: Vec<usize> = Vec::new();
    for v in 0..total {
        if !is_basic[v] && is_superbasic[v] && (lb_all[v].is_finite() || ub_all[v].is_finite()) {
            superbasics_to_push.push(v);
        }
    }

    let mut rhs = vec![0.0f64; m];
    let mut d_b = vec![0.0f64; m];
    let mut superbasic_pushes = 0usize;
    let mut basis_swaps = 0usize;
    let max_pushes = if m > 1000 {
        128
    } else if m > 300 {
        512
    } else {
        (total * 2).min(1024)
    };
    let max_basis_swaps = if m > 1000 {
        0
    } else if m > 300 {
        8
    } else {
        32
    };

    // Refactor once in ascending-nnz order before pushing superbasics on medium bases so
    // hyper-sparse FTRAN stays fast; on very large bases (`m > 1000`) Pass 1 already inserted
    // sparse columns first so we reuse its LU directly without an extra full refactor.
    let mut can_push = !deadline_exceeded(deadline);
    if can_push && !superbasics_to_push.is_empty() && m >= 128 && m <= 1000 {
        can_push = lu
            .refactor_basis_with_deadline(lp, &basic_vars, deadline)
            .unwrap_or(false);
    }

    // Cap push iterations for large degenerate LPs so crossover stays fast (simplex cleans any leftovers).
    let mut queue_idx = 0usize;
    while can_push && queue_idx < superbasics_to_push.len() && superbasic_pushes < max_pushes {
        if (queue_idx & 7) == 0 && deadline_exceeded(deadline) {
            break;
        }
        let q = superbasics_to_push[queue_idx];
        queue_idx += 1;

        if is_basic[q] {
            continue;
        }
        let lo_q = lb_all[q];
        let hi_q = ub_all[q];
        let x_q = x_all[q];

        let d_lo = if lo_q.is_finite() {
            x_q - lo_q
        } else {
            f64::INFINITY
        };
        let d_hi = if hi_q.is_finite() {
            hi_q - x_q
        } else {
            f64::INFINITY
        };
        if d_lo <= 1e-9 || d_hi <= 1e-9 {
            // Already at a bound: snap cleanly.
            if d_lo <= d_hi && lo_q.is_finite() {
                x_all[q] = lo_q;
            } else if hi_q.is_finite() {
                x_all[q] = hi_q;
            }
            continue;
        }

        // Solve B * d_B = -a_q via hyper-sparse FTRAN!
        if q < n {
            let (rows, vals) = lp.csc.col(q);
            lu.ftran_sparse(rows, vals, -1.0, &mut d_b);
        } else {
            let r_arr = [(q - n) as u32];
            let v_arr = [1.0f64];
            lu.ftran_sparse(&r_arr, &v_arr, 1.0, &mut d_b);
        }

        // Choose push direction: prefer non-worsening objective (dir * rc_min[q] <= 0),
        // breaking ties toward the closer finite bound.
        let dir = if rc_min[q] > 1e-9 && lo_q.is_finite() {
            -1.0
        } else if rc_min[q] < -1e-9 && hi_q.is_finite() {
            1.0
        } else if d_lo <= d_hi && lo_q.is_finite() {
            -1.0
        } else if hi_q.is_finite() {
            1.0
        } else {
            -1.0
        };

        let target_step = if dir > 0.0 { d_hi } else { d_lo };
        if !target_step.is_finite() {
            continue;
        }

        // Primal ratio test along `x_B + theta * (dir * d_B)` against `[lb_all, ub_all]`.
        let mut best_theta = target_step;
        let mut leaving_pos: Option<usize> = None;
        let mut leaving_to_upper = false;
        let feas_tol = 1e-8;

        for k in 0..m {
            let step_k = dir * d_b[k];
            if step_k.abs() <= 1e-10 {
                continue;
            }
            let bv = basic_vars[k] as usize;
            let xb = x_all[bv];
            if step_k < 0.0 {
                let lb = lb_all[bv];
                if lb.is_finite() {
                    let t = ((xb - lb) + feas_tol).max(0.0) / (-step_k);
                    if t < best_theta {
                        best_theta = t;
                        leaving_pos = Some(k);
                        leaving_to_upper = false;
                    }
                }
            } else {
                let ub = ub_all[bv];
                if ub.is_finite() {
                    let t = ((ub - xb) + feas_tol).max(0.0) / step_k;
                    if t < best_theta {
                        best_theta = t;
                        leaving_pos = Some(k);
                        leaving_to_upper = true;
                    }
                }
            }
        }

        let actual_step = best_theta.min(target_step).max(0.0);
        if leaving_pos.is_none() {
            // Superbasic `q` reached its bound cleanly without any basis change!
            x_all[q] = if dir > 0.0 { hi_q } else { lo_q };
            for k in 0..m {
                let bv = basic_vars[k] as usize;
                x_all[bv] += actual_step * dir * d_b[k];
            }
            superbasic_pushes += 1;
        } else if let Some(lp_idx) = leaving_pos {
            // Basic variable `bv` hit its bound first: swap `q` in, `bv` out if pivot is stable.
            if basis_swaps < max_basis_swaps && d_b[lp_idx].abs() > 1e-7 {
                let old_bv = basic_vars[lp_idx] as usize;
                let mut trial_basis = basic_vars.clone();
                trial_basis[lp_idx] = q as u32;

                if deadline_exceeded(deadline) {
                    break;
                }
                match lu.refactor_basis_with_deadline(lp, &trial_basis, deadline) {
                    Some(true) => {
                        x_all[q] += actual_step * dir;
                        for k in 0..m {
                            let bv = basic_vars[k] as usize;
                            x_all[bv] += actual_step * dir * d_b[k];
                        }
                        x_all[old_bv] = if leaving_to_upper {
                            ub_all[old_bv]
                        } else {
                            lb_all[old_bv]
                        };
                        is_basic[old_bv] = false;
                        is_basic[q] = true;
                        basic_vars = trial_basis;
                        superbasic_pushes += 1;
                        basis_swaps += 1;
                    }
                    Some(false) => {
                        // Restore previous LU if refactor rejected the pivot.
                        if lu
                            .refactor_basis_with_deadline(lp, &basic_vars, deadline)
                            .is_none()
                        {
                            break;
                        }
                    }
                    None => break,
                }
            }
        }
    }

    // 5. Build canonical `nm_core::Basis` statuses for all columns and rows.
    let mut col_status = Vec::with_capacity(n);
    for j in 0..n {
        if is_basic[j] {
            col_status.push(BasisStatus::Basic);
        } else {
            col_status.push(nonbasic_status_for_var(x_all[j], lb_all[j], ub_all[j]));
        }
    }
    let mut row_status = Vec::with_capacity(m);
    for i in 0..m {
        let v = n + i;
        if is_basic[v] {
            row_status.push(BasisStatus::Basic);
        } else {
            row_status.push(nonbasic_status_for_var(x_all[v], lb_all[v], ub_all[v]));
        }
    }

    let mut basis = Basis {
        col_status,
        row_status,
        basic_vars: basic_vars.clone(),
    };
    basis.rebuild_basic_vars();
    debug_assert!(basis.is_valid(m, n));

    // Count any remaining superbasics.
    let mut remaining_superbasics = 0usize;
    for v in 0..total {
        if !is_basic[v] && lb_all[v].is_finite() && ub_all[v].is_finite() {
            if x_all[v] > lb_all[v] + 1e-6 && x_all[v] < ub_all[v] - 1e-6 {
                remaining_superbasics += 1;
            }
        }
    }

    // 6. Attempt exact basic primal/dual polish using the crossover basis if all nonbasics
    //    are cleanly at bounds; otherwise keep the high-precision IPM primal/dual alongside
    //    the valid crossover `Basis` (so simplex cleanup starts from a valid nonsingular basis
    //    while the returned solution preserves 1e-8 IPM precision).
    let mut used_crossover_primal = false;
    let mut final_primal = primal_ipm.to_vec();
    let mut final_dual = dual_ipm.to_vec();
    let mut final_rc = rc_ipm.to_vec();
    let mut final_obj = lp.eval_obj(primal_ipm);

    if remaining_superbasics == 0
        && !deadline_exceeded(deadline)
        && lu
            .refactor_basis_with_deadline(lp, &basis.basic_vars, deadline)
            .unwrap_or(false)
    {
        let mut x_cand = vec![0.0f64; total];
        for v in 0..total {
            if !is_basic[v] {
                let st = if v < n {
                    basis.col_status[v]
                } else {
                    basis.row_status[v - n]
                };
                x_cand[v] = match st {
                    BasisStatus::AtLower | BasisStatus::Fixed => lb_all[v],
                    BasisStatus::AtUpper => ub_all[v],
                    BasisStatus::Free => 0.0,
                    BasisStatus::Basic => x_all[v],
                };
            }
        }

        // Compute `rhs = -N x_N` for `A x - s = 0`.
        rhs.fill(0.0);
        for j in 0..n {
            if !is_basic[j] && x_cand[j] != 0.0 {
                let xj = x_cand[j];
                let (rows, vals) = lp.csc.col(j);
                for (&r, &val) in rows.iter().zip(vals.iter()) {
                    rhs[r as usize] -= val * xj;
                }
            }
        }
        for i in 0..m {
            let v = n + i;
            if !is_basic[v] && x_cand[v] != 0.0 {
                // Logical column is -e_i, so -(-e_i) * s_i = +e_i * s_i.
                rhs[i] += x_cand[v];
            }
        }

        let mut x_b = vec![0.0f64; m];
        lu.ftran(&rhs, &mut x_b);
        for (k, &bv) in basis.basic_vars.iter().enumerate() {
            x_cand[bv as usize] = x_b[k];
        }

        // Compute basic duals `y = B^{-T} c_B` (in original objective sense).
        let mut c_b = vec![0.0f64; m];
        for (k, &bv) in basis.basic_vars.iter().enumerate() {
            let bvu = bv as usize;
            if bvu < n {
                c_b[k] = lp.obj[bvu];
            }
        }
        let mut y_cand = vec![0.0f64; m];
        lu.btran(&c_b, &mut y_cand);

        let x_struct = &x_cand[..n];
        let cand_obj = lp.eval_obj(x_struct);
        let ipm_obj = final_obj;

        if is_primal_and_dual_clean(lp, x_struct, &y_cand, cand_obj, ipm_obj) {
            let mut aty = vec![0.0f64; n];
            lp.csc.mul_transpose_vec(&y_cand, &mut aty);
            let mut rc_cand = vec![0.0f64; n];
            for j in 0..n {
                rc_cand[j] = lp.obj[j] - aty[j];
            }
            final_primal = x_struct.to_vec();
            final_dual = y_cand;
            final_rc = rc_cand;
            final_obj = cand_obj;
            used_crossover_primal = true;
        }
    }

    Some(CrossoverOutput {
        basis,
        primal: final_primal,
        dual: final_dual,
        reduced_costs: final_rc,
        obj: final_obj,
        stats: CrossoverStats {
            initial_superbasics,
            remaining_superbasics,
            superbasic_pushes,
            basis_swaps,
            basis_rank: basic_vars.len(),
            used_crossover_primal,
        },
    })
}

#[inline]
fn nonbasic_status_for_var(val: f64, lower: f64, upper: f64) -> BasisStatus {
    let lo_fin = lower.is_finite();
    let hi_fin = upper.is_finite();
    if lo_fin && hi_fin {
        if (upper - lower).abs() <= 1e-11 {
            BasisStatus::Fixed
        } else if (val - lower).abs() <= (upper - val).abs() {
            BasisStatus::AtLower
        } else {
            BasisStatus::AtUpper
        }
    } else if lo_fin {
        BasisStatus::AtLower
    } else if hi_fin {
        BasisStatus::AtUpper
    } else {
        BasisStatus::Free
    }
}

fn is_primal_and_dual_clean(
    lp: &LpProblem,
    x: &[f64],
    y: &[f64],
    cand_obj: f64,
    ipm_obj: f64,
) -> bool {
    if !cand_obj.is_finite() {
        return false;
    }
    let obj_diff = (cand_obj - ipm_obj).abs() / (1.0 + ipm_obj.abs());
    if obj_diff > 1e-7 {
        return false;
    }

    // Check primal bounds.
    for j in 0..lp.n_cols() {
        let xj = x[j];
        if !xj.is_finite() {
            return false;
        }
        if lp.lower[j].is_finite() && xj < lp.lower[j] - 1e-7 * (1.0 + lp.lower[j].abs()) {
            return false;
        }
        if lp.upper[j].is_finite() && xj > lp.upper[j] + 1e-7 * (1.0 + lp.upper[j].abs()) {
            return false;
        }
    }

    // Check row activities.
    let acts = lp.eval_row_activities(x);
    for i in 0..lp.n_rows() {
        let (lo, hi) = lp.row_bounds(i);
        let a = acts[i];
        if lo.is_finite() && a < lo - 1e-7 * (1.0 + lo.abs()) {
            return false;
        }
        if hi.is_finite() && a > hi + 1e-7 * (1.0 + hi.abs()) {
            return false;
        }
    }

    // Check dual feasibility in minimization sign using strict unscaled tolerance
    // (never multiply sign tolerance by global `||c||_inf`, which would mask real
    // dual sign violations like 1e-3 on instances with large objective coefficients).
    let s = lp.sense.sign();
    let mut aty = vec![0.0f64; lp.n_cols()];
    lp.csc.mul_transpose_vec(y, &mut aty);
    let dual_tol = 1e-7f64;

    for i in 0..lp.n_rows() {
        let yi = s * y[i];
        if !yi.is_finite() {
            return false;
        }
        let (lo, hi) = lp.row_bounds(i);
        if !lo.is_finite() && hi.is_finite() && yi > dual_tol {
            return false;
        }
        if lo.is_finite() && !hi.is_finite() && yi < -dual_tol {
            return false;
        }
        if !lo.is_finite() && !hi.is_finite() && yi.abs() > dual_tol {
            return false;
        }
    }
    for j in 0..lp.n_cols() {
        let rc = s * (lp.obj[j] - aty[j]);
        if !rc.is_finite() {
            return false;
        }
        if !lp.upper[j].is_finite() && lp.lower[j].is_finite() && rc < -dual_tol {
            return false;
        }
        if !lp.lower[j].is_finite() && lp.upper[j].is_finite() && rc > dual_tol {
            return false;
        }
        if !lp.lower[j].is_finite() && !lp.upper[j].is_finite() && rc.abs() > dual_tol {
            return false;
        }
    }

    // Verify dual objective matches primal objective (strong duality).
    let d_obj = eval_original_dual_obj(lp, y, &aty);
    if !d_obj.is_finite() {
        return false;
    }
    let gap = (cand_obj - d_obj).abs() / (1.0 + cand_obj.abs() + d_obj.abs());
    if gap > 1e-7 {
        return false;
    }
    let _ = Sense::Min;
    true
}

/// Evaluates the Lagrangian dual objective for `lp` at `(y, rc = c - A^T y)`.
///
/// Tiny floating-point sign noise on unbounded sides (within `1e-7`)
/// is treated as zero rather than multiplying `1e-13 * inf = -inf`, while genuine
/// dual infeasibility returns `-inf` (Min) / `+inf` (Max).
pub fn eval_original_dual_obj(lp: &LpProblem, y: &[f64], aty: &[f64]) -> f64 {
    let s = lp.sense.sign();
    let noise_tol = 1e-7f64;

    let mut sum = s * lp.obj_offset;
    for i in 0..lp.n_rows() {
        let yi = s * y[i];
        if yi.abs() <= 1e-15 {
            continue;
        }
        let (lo, hi) = lp.row_bounds(i);
        if yi > 0.0 {
            if lo.is_finite() {
                sum += yi * lo;
            } else if yi > noise_tol {
                return s * f64::NEG_INFINITY;
            }
        } else if hi.is_finite() {
            sum += yi * hi;
        } else if -yi > noise_tol {
            return s * f64::NEG_INFINITY;
        }
    }
    for j in 0..lp.n_cols() {
        let rc = s * (lp.obj[j] - aty[j]);
        if rc.abs() <= 1e-15 {
            continue;
        }
        if rc > 0.0 {
            if lp.lower[j].is_finite() {
                sum += rc * lp.lower[j];
            } else if rc > noise_tol {
                return s * f64::NEG_INFINITY;
            }
        } else if lp.upper[j].is_finite() {
            sum += rc * lp.upper[j];
        } else if -rc > noise_tol {
            return s * f64::NEG_INFINITY;
        }
    }
    s * sum
}
