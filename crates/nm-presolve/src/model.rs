use nm_core::{
    CoreError, CscMatrix, LpProblem, MipProblem, RowSense, Sense, Triplet, UndoOp, UndoStack,
    VarType, ZERO_TOL,
};

use crate::{PresolveConfig, PresolveResult, PresolveStats, PresolveStatus};

/// Entry inside a row vector, cross-linked to its mirror entry in `cols[col]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowEntry {
    pub col: u32,
    pub val: f64,
    pub col_pos: u32,
}

/// Entry inside a column vector, cross-linked to its mirror entry in `rows[row]`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColEntry {
    pub row: u32,
    pub val: f64,
    pub row_pos: u32,
}

/// Row activity summary with separate tracking of infinite contributions and absolute term
/// magnitudes so single-infinity propagation and catastrophic-cancellation guards are exact.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowActivity {
    pub min_finite: f64,
    pub min_abs_sum: f64,
    pub min_inf_count: u32,
    pub max_finite: f64,
    pub max_abs_sum: f64,
    pub max_inf_count: u32,
    pub min_abs_a: f64,
}

/// Dynamic row/column presolve working model indexed in ORIGINAL row/column IDs.
///
/// Retaining original IDs during presolve means every `UndoOp` pushed onto `undo`
/// naturally carries original column indices without intermediate remapping.
pub(crate) struct WorkModel {
    pub name: String,
    pub sense: Sense,
    pub obj_offset: f64,
    pub obj: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub var_type: Vec<VarType>,
    pub col_active: Vec<bool>,
    pub col_names: Vec<String>,

    pub row_lhs: Vec<f64>,
    pub row_rhs: Vec<f64>,
    pub row_active: Vec<bool>,
    pub row_names: Vec<String>,

    pub rows: Vec<Vec<RowEntry>>,
    pub cols: Vec<Vec<ColEntry>>,

    pub undo: UndoStack,
    pub stats: PresolveStats,
    pub config: PresolveConfig,
    pub detected_unbounded: bool,
}

impl WorkModel {
    pub fn from_mip(problem: &MipProblem, config: &PresolveConfig) -> Result<Self, CoreError> {
        problem.validate_structure()?;
        let m = problem.n_rows();
        let n = problem.n_cols();

        let mut row_lhs = Vec::with_capacity(m);
        let mut row_rhs = Vec::with_capacity(m);
        for i in 0..m {
            let (lo, hi) = problem.lp.row_bounds(i);
            row_lhs.push(lo);
            row_rhs.push(hi);
        }

        let mut rows: Vec<Vec<RowEntry>> = vec![Vec::new(); m];
        let mut cols: Vec<Vec<ColEntry>> = vec![Vec::new(); n];

        // Reserve capacities from CSC.
        let mut row_counts = vec![0usize; m];
        for &r in &problem.lp.csc.row_idx {
            row_counts[r as usize] += 1;
        }
        for i in 0..m {
            rows[i].reserve(row_counts[i]);
        }

        for j in 0..n {
            let (r_idx, vals) = problem.lp.csc.col(j);
            cols[j].reserve(r_idx.len());
            for (&r, &v) in r_idx.iter().zip(vals.iter()) {
                if v == 0.0 {
                    continue;
                }
                let ru = r as usize;
                let rpos = rows[ru].len() as u32;
                let cpos = cols[j].len() as u32;
                rows[ru].push(RowEntry {
                    col: j as u32,
                    val: v,
                    col_pos: cpos,
                });
                cols[j].push(ColEntry {
                    row: r,
                    val: v,
                    row_pos: rpos,
                });
            }
        }

        let mut stats = PresolveStats::default();
        stats.orig_rows = m;
        stats.orig_cols = n;
        stats.orig_nnz = problem.nnz();

        Ok(Self {
            name: problem.lp.name.clone(),
            sense: problem.lp.sense,
            obj_offset: problem.lp.obj_offset,
            obj: problem.lp.obj.clone(),
            lower: problem.lp.lower.clone(),
            upper: problem.lp.upper.clone(),
            var_type: problem.var_types.clone(),
            col_active: vec![true; n],
            col_names: problem.lp.col_names.clone(),
            row_lhs,
            row_rhs,
            row_active: vec![true; m],
            row_names: problem.lp.row_names.clone(),
            rows,
            cols,
            undo: UndoStack::new(n, m),
            stats,
            config: config.clone(),
            detected_unbounded: false,
        })
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    pub fn n_cols(&self) -> usize {
        self.cols.len()
    }

    #[inline]
    pub fn is_eq_row(&self, r: usize) -> bool {
        self.row_lhs[r].is_finite()
            && self.row_rhs[r].is_finite()
            && (self.row_rhs[r] - self.row_lhs[r]).abs() <= ZERO_TOL
    }

    #[inline]
    pub fn is_le_only(&self, r: usize) -> bool {
        !self.row_lhs[r].is_finite() && self.row_rhs[r].is_finite()
    }

    #[inline]
    pub fn is_ge_only(&self, r: usize) -> bool {
        self.row_lhs[r].is_finite() && !self.row_rhs[r].is_finite()
    }

    #[inline]
    pub fn is_col_fixed(&self, j: usize) -> bool {
        if !self.lower[j].is_finite() || !self.upper[j].is_finite() {
            return false;
        }
        let span = self.upper[j] - self.lower[j];
        if span <= 0.0 {
            return true;
        }
        if self.var_type[j].is_integral() {
            return span <= 1e-10;
        }
        // For continuous variables, require the span scaled by max incident coefficient and
        // objective magnitude to be negligible so large-coefficient rows are never corrupted.
        let mut scale = self.obj[j].abs().max(1.0);
        for ce in &self.cols[j] {
            let a = ce.val.abs();
            if a > scale {
                scale = a;
            }
        }
        span * scale <= 1e-10
    }

    /// Initial bound and row normalization (binary clamping to [0, 1], integer ceil/floor,
    /// immediate infeasibility check including empty rows).
    pub fn normalize_initial_bounds(&mut self) -> Result<(), PresolveStatus> {
        let feas = self.config.tol.feas;
        let int_tol = self.config.tol.int;
        for j in 0..self.n_cols() {
            if self.lower[j] > self.upper[j] + feas
                || self.lower[j] == f64::INFINITY
                || self.upper[j] == f64::NEG_INFINITY
            {
                return Err(PresolveStatus::Infeasible);
            }
            if self.var_type[j] == VarType::Binary {
                self.lower[j] = self.lower[j].max(0.0);
                self.upper[j] = self.upper[j].min(1.0);
            }
            if self.var_type[j].is_integral() {
                if self.lower[j].is_finite() {
                    self.lower[j] = (self.lower[j] - int_tol).ceil();
                }
                if self.upper[j].is_finite() {
                    self.upper[j] = (self.upper[j] + int_tol).floor();
                }
            }
            if self.lower[j] > self.upper[j] + feas {
                return Err(PresolveStatus::Infeasible);
            }
            if self.lower[j] > self.upper[j] {
                if self.var_type[j].is_integral() {
                    let v = self.lower[j].round();
                    if (v - self.lower[j]).abs() <= int_tol && (v - self.upper[j]).abs() <= int_tol
                    {
                        self.lower[j] = v;
                        self.upper[j] = v;
                    } else {
                        return Err(PresolveStatus::Infeasible);
                    }
                } else {
                    let mid = 0.5 * (self.lower[j] + self.upper[j]);
                    self.lower[j] = mid;
                    self.upper[j] = mid;
                }
            }
        }
        for i in 0..self.n_rows() {
            if self.row_lhs[i] > self.row_rhs[i] + feas {
                return Err(PresolveStatus::Infeasible);
            }
            if self.row_lhs[i] > self.row_rhs[i] {
                let mid = 0.5 * (self.row_lhs[i] + self.row_rhs[i]);
                self.row_lhs[i] = mid;
                self.row_rhs[i] = mid;
            }
            if self.rows[i].is_empty() && (self.row_lhs[i] > feas || self.row_rhs[i] < -feas) {
                return Err(PresolveStatus::Infeasible);
            }
        }
        Ok(())
    }

    /// Exact (unskipped) bound tightening used when an elimination (row singleton or doubleton)
    /// transfers a constraint onto column `j` with multiplier magnitude `scale_factor`.
    ///
    /// Scales integer rounding tolerance by `scale_factor` so rounding can never introduce a
    /// violation exceeding `0.1 * tol.feas` on the removed constraint/variable bounds, and never
    /// skips small continuous improvements.
    pub fn tighten_col_bounds_exact(
        &mut self,
        j: usize,
        mut new_lo: f64,
        mut new_hi: f64,
        scale_factor: f64,
    ) -> Result<bool, PresolveStatus> {
        let feas = self.config.tol.feas;
        let int_tol = self.config.tol.int;
        let is_int = self.var_type[j].is_integral();
        let sf = scale_factor.abs().max(1.0);
        let eff_int_tol = int_tol.min(0.1 * feas / sf);
        // When scale_factor < 1, a raw bound violation up to feas / |a| may still satisfy the
        // original constraint within feas; relax outward slightly before integer rounding.
        let small_scale_margin = if scale_factor.abs() > 0.0 && scale_factor.abs() < 1.0 {
            0.1 * feas / scale_factor.abs()
        } else {
            0.0
        };

        if is_int {
            let tol_lo = eff_int_tol.max(small_scale_margin);
            let tol_hi = eff_int_tol.max(small_scale_margin);
            if new_lo.is_finite() {
                new_lo = (new_lo - tol_lo).ceil();
            }
            if new_hi.is_finite() {
                new_hi = (new_hi + tol_hi).floor();
            }
        }

        let old_lo = self.lower[j];
        let old_hi = self.upper[j];

        let feas_x = feas / sf;
        let feas_check = if scale_factor.abs() > 0.0 && scale_factor.abs() < 1.0 {
            feas / scale_factor.abs()
        } else {
            feas.min(feas_x).max(1e-12)
        };
        if new_lo > old_hi + feas_check
            || new_hi < old_lo - feas_check
            || new_lo > new_hi + feas_check
        {
            return Err(PresolveStatus::Infeasible);
        }

        let mut changed = false;
        if new_lo.is_finite()
            && new_lo.abs() <= self.config.max_finite_bound
            && new_lo > old_lo
        {
            self.lower[j] = new_lo;
            changed = true;
        }
        if new_hi.is_finite()
            && new_hi.abs() <= self.config.max_finite_bound
            && new_hi < old_hi
        {
            self.upper[j] = new_hi;
            changed = true;
        }

        if self.lower[j] > self.upper[j] + feas_check {
            return Err(PresolveStatus::Infeasible);
        }
        if self.lower[j] > self.upper[j] {
            if is_int {
                let v = self.lower[j].round();
                if (v - self.lower[j]).abs() <= int_tol && (v - self.upper[j]).abs() <= int_tol {
                    self.lower[j] = v;
                    self.upper[j] = v;
                } else {
                    return Err(PresolveStatus::Infeasible);
                }
            } else {
                let mid = 0.5 * (self.lower[j] + self.upper[j]);
                self.lower[j] = mid;
                self.upper[j] = mid;
            }
        }

        if changed {
            self.stats.bounds_tightened += 1;
        }
        Ok(changed)
    }

    /// Tightens column `j`'s bounds to `[new_lo, new_hi]` (intersected with existing bounds).
    /// Applies integer ceil/floor rounding and returns `Ok(true)` if either bound strictly improved.
    pub fn tighten_col_bounds(
        &mut self,
        j: usize,
        mut new_lo: f64,
        mut new_hi: f64,
    ) -> Result<bool, PresolveStatus> {
        let feas = self.config.tol.feas;
        let int_tol = self.config.tol.int;
        let is_int = self.var_type[j].is_integral();

        if is_int {
            if new_lo.is_finite() {
                new_lo = (new_lo - int_tol).ceil();
            }
            if new_hi.is_finite() {
                new_hi = (new_hi + int_tol).floor();
            }
        }

        let old_lo = self.lower[j];
        let old_hi = self.upper[j];

        // Check infeasibility against opposite bound before skipping tiny updates.
        if new_lo > old_hi + feas || new_hi < old_lo - feas || new_lo > new_hi + feas {
            return Err(PresolveStatus::Infeasible);
        }

        let mut changed = false;
        let lo_eps = if is_int {
            0.5
        } else {
            1e-9 * (1.0 + old_lo.abs().min(1e12))
        };
        if new_lo.is_finite()
            && new_lo.abs() <= self.config.max_finite_bound
            && (!old_lo.is_finite() || new_lo > old_lo + lo_eps || new_lo >= old_hi - 1e-10)
        {
            if new_lo > old_lo {
                self.lower[j] = new_lo;
                changed = true;
            }
        }

        let hi_eps = if is_int {
            0.5
        } else {
            1e-9 * (1.0 + old_hi.abs().min(1e12))
        };
        if new_hi.is_finite()
            && new_hi.abs() <= self.config.max_finite_bound
            && (!old_hi.is_finite() || new_hi < old_hi - hi_eps || new_hi <= self.lower[j] + 1e-10)
        {
            if new_hi < old_hi {
                self.upper[j] = new_hi;
                changed = true;
            }
        }

        if self.lower[j] > self.upper[j] + feas {
            return Err(PresolveStatus::Infeasible);
        }
        if self.lower[j] > self.upper[j] {
            if is_int {
                let v = self.lower[j].round();
                if (v - self.lower[j]).abs() <= int_tol && (v - self.upper[j]).abs() <= int_tol {
                    self.lower[j] = v;
                    self.upper[j] = v;
                } else {
                    return Err(PresolveStatus::Infeasible);
                }
            } else {
                let mid = 0.5 * (self.lower[j] + self.upper[j]);
                self.lower[j] = mid;
                self.upper[j] = mid;
            }
        }

        if changed {
            self.stats.bounds_tightened += 1;
        }
        Ok(changed)
    }

    /// O(1) removal of `rows[r][rpos]` and its mirrored entry in `cols[col]`.
    #[inline]
    pub fn remove_at_row_pos(&mut self, r: usize, rpos: usize) {
        let entry = self.rows[r].swap_remove(rpos);
        if rpos < self.rows[r].len() {
            let moved = self.rows[r][rpos];
            self.cols[moved.col as usize][moved.col_pos as usize].row_pos = rpos as u32;
        }
        let c = entry.col as usize;
        let cpos = entry.col_pos as usize;
        self.cols[c].swap_remove(cpos);
        if cpos < self.cols[c].len() {
            let moved = self.cols[c][cpos];
            self.rows[moved.row as usize][moved.row_pos as usize].col_pos = cpos as u32;
        }
    }

    /// O(1) update of `rows[r][rpos].val` and its mirror in `cols[col]`.
    /// Removes the entry if `|new_val| <= ZERO_TOL`.
    #[inline]
    pub fn set_at_row_pos(&mut self, r: usize, rpos: usize, new_val: f64) {
        if new_val.abs() <= ZERO_TOL {
            self.remove_at_row_pos(r, rpos);
            return;
        }
        let entry = &mut self.rows[r][rpos];
        entry.val = new_val;
        let c = entry.col as usize;
        let cpos = entry.col_pos as usize;
        self.cols[c][cpos].val = new_val;
    }

    /// Removes all entries of row `r` in O(row_nnz(r)) time and marks row `r` inactive.
    pub fn remove_row(&mut self, r: usize) {
        if !self.row_active[r] {
            return;
        }
        while let Some(entry) = self.rows[r].pop() {
            let c = entry.col as usize;
            let cpos = entry.col_pos as usize;
            self.cols[c].swap_remove(cpos);
            if cpos < self.cols[c].len() {
                let moved = self.cols[c][cpos];
                self.rows[moved.row as usize][moved.row_pos as usize].col_pos = cpos as u32;
            }
        }
        self.row_active[r] = false;
    }

    /// Removes all entries of column `c` in O(col_nnz(c)) time and marks column `c` inactive.
    pub fn remove_col(&mut self, c: usize) {
        if !self.col_active[c] {
            return;
        }
        while let Some(entry) = self.cols[c].pop() {
            let r = entry.row as usize;
            let rpos = entry.row_pos as usize;
            self.rows[r].swap_remove(rpos);
            if rpos < self.rows[r].len() {
                let moved = self.rows[r][rpos];
                self.cols[moved.col as usize][moved.col_pos as usize].row_pos = rpos as u32;
            }
        }
        self.col_active[c] = false;
    }

    /// Adds `delta` to entry `(r, c)`. Inserts if missing, updates if present, or removes on
    /// cancellation to zero.
    pub fn add_to_entry(&mut self, r: usize, c: usize, delta: f64) {
        if delta == 0.0 {
            return;
        }
        // Scan the shorter of row r and col c to locate existing entry.
        if self.rows[r].len() <= self.cols[c].len() {
            for rpos in 0..self.rows[r].len() {
                if self.rows[r][rpos].col as usize == c {
                    let old = self.rows[r][rpos].val;
                    let new_val = old + delta;
                    let cancel_tol = 1e-12 * old.abs().max(delta.abs());
                    if new_val == 0.0 || (new_val.abs() <= cancel_tol && new_val.abs() <= ZERO_TOL)
                    {
                        self.remove_at_row_pos(r, rpos);
                    } else {
                        self.rows[r][rpos].val = new_val;
                        let cpos = self.rows[r][rpos].col_pos as usize;
                        self.cols[c][cpos].val = new_val;
                    }
                    return;
                }
            }
        } else {
            for cpos in 0..self.cols[c].len() {
                if self.cols[c][cpos].row as usize == r {
                    let rpos = self.cols[c][cpos].row_pos as usize;
                    let old = self.cols[c][cpos].val;
                    let new_val = old + delta;
                    let cancel_tol = 1e-12 * old.abs().max(delta.abs());
                    if new_val == 0.0 || (new_val.abs() <= cancel_tol && new_val.abs() <= ZERO_TOL)
                    {
                        self.remove_at_row_pos(r, rpos);
                    } else {
                        self.cols[c][cpos].val = new_val;
                        self.rows[r][rpos].val = new_val;
                    }
                    return;
                }
            }
        }

        if delta.abs() <= ZERO_TOL {
            return;
        }
        let rpos = self.rows[r].len() as u32;
        let cpos = self.cols[c].len() as u32;
        self.rows[r].push(RowEntry {
            col: c as u32,
            val: delta,
            col_pos: cpos,
        });
        self.cols[c].push(ColEntry {
            row: r as u32,
            val: delta,
            row_pos: rpos,
        });
    }

    /// Fixes active column `j` to `val`, substituting it out of all rows and updating `obj_offset`.
    pub fn fix_col(&mut self, j: usize, val: f64) {
        debug_assert!(self.col_active[j]);
        debug_assert!(val.is_finite());

        if val != 0.0 {
            self.obj_offset += self.obj[j] * val;
            for entry in &self.cols[j] {
                let r = entry.row as usize;
                let shift = entry.val * val;
                if self.row_lhs[r].is_finite() {
                    self.row_lhs[r] -= shift;
                }
                if self.row_rhs[r].is_finite() {
                    self.row_rhs[r] -= shift;
                }
            }
        }
        self.remove_col(j);
        self.undo.push(UndoOp::FixedVar {
            col: j as u32,
            value: val,
        });
    }

    /// Computes min and max activity for active row `r` from current column bounds,
    /// along with absolute term sums for catastrophic-cancellation detection.
    pub fn compute_row_activity(&self, r: usize) -> RowActivity {
        let mut min_finite = 0.0;
        let mut min_abs_sum = 0.0;
        let mut min_inf_count = 0u32;
        let mut max_finite = 0.0;
        let mut max_abs_sum = 0.0;
        let mut max_inf_count = 0u32;
        let mut min_abs_a = f64::INFINITY;

        for e in &self.rows[r] {
            let j = e.col as usize;
            let a = e.val;
            let abs_a = a.abs();
            if abs_a < min_abs_a {
                min_abs_a = abs_a;
            }
            let lo = self.lower[j];
            let hi = self.upper[j];
            if a > 0.0 {
                if lo.is_finite() {
                    let t = a * lo;
                    min_finite += t;
                    min_abs_sum += t.abs();
                } else {
                    min_inf_count += 1;
                }
                if hi.is_finite() {
                    let t = a * hi;
                    max_finite += t;
                    max_abs_sum += t.abs();
                } else {
                    max_inf_count += 1;
                }
            } else if a < 0.0 {
                if hi.is_finite() {
                    let t = a * hi;
                    min_finite += t;
                    min_abs_sum += t.abs();
                } else {
                    min_inf_count += 1;
                }
                if lo.is_finite() {
                    let t = a * lo;
                    max_finite += t;
                    max_abs_sum += t.abs();
                } else {
                    max_inf_count += 1;
                }
            }
        }

        RowActivity {
            min_finite,
            min_abs_sum,
            min_inf_count,
            max_finite,
            max_abs_sum,
            max_inf_count,
            min_abs_a,
        }
    }

    /// Compacts surviving active rows and columns into a canonical `MipProblem` and finalizes
    /// the `UndoStack` maps and `PresolveStats`.
    pub fn finalize(mut self, status: PresolveStatus) -> Result<PresolveResult, CoreError> {
        let orig_m = self.n_rows();
        let orig_n = self.n_cols();

        if status == PresolveStatus::Infeasible {
            self.stats.reduced_rows = 0;
            self.stats.reduced_cols = 0;
            self.stats.reduced_nnz = 0;
            let reduced = MipProblem::from_lp(LpProblem::empty(self.name, self.sense));
            self.undo.set_maps(vec![None; orig_n], vec![None; orig_m])?;
            return Ok(PresolveResult {
                status: PresolveStatus::Infeasible,
                reduced,
                undo: self.undo,
                stats: self.stats,
            });
        }

        let mut col_map = vec![None; orig_n];
        let mut red_obj = Vec::new();
        let mut red_lower = Vec::new();
        let mut red_upper = Vec::new();
        let mut red_var_types = Vec::new();
        let mut red_col_names = Vec::new();
        let has_col_names = !self.col_names.is_empty();

        for j in 0..orig_n {
            if self.col_active[j] {
                let rj = red_obj.len() as u32;
                col_map[j] = Some(rj);
                red_obj.push(self.obj[j]);
                red_lower.push(self.lower[j]);
                red_upper.push(self.upper[j]);
                red_var_types.push(self.var_type[j]);
                if has_col_names {
                    red_col_names.push(self.col_names[j].clone());
                }
            }
        }

        let mut row_map = vec![None; orig_m];
        let mut red_row_sense = Vec::new();
        let mut red_rhs = Vec::new();
        let mut red_range_val = Vec::new();
        let mut red_row_names = Vec::new();
        let has_row_names = !self.row_names.is_empty();

        for i in 0..orig_m {
            if self.row_active[i] {
                let ri = red_row_sense.len() as u32;
                row_map[i] = Some(ri);
                let lo = self.row_lhs[i];
                let hi = self.row_rhs[i];
                let (sense, rhs, range) = match (lo.is_finite(), hi.is_finite()) {
                    (true, true) => {
                        if (hi - lo).abs() <= ZERO_TOL {
                            (RowSense::Eq, 0.5 * (lo + hi), 0.0)
                        } else {
                            (RowSense::Range, lo, hi - lo)
                        }
                    }
                    (false, true) => (RowSense::Le, hi, 0.0),
                    (true, false) => (RowSense::Ge, lo, 0.0),
                    (false, false) => {
                        // Should never happen for active rows, but handle safely.
                        (RowSense::Le, 0.0, 0.0)
                    }
                };
                red_row_sense.push(sense);
                red_rhs.push(rhs);
                red_range_val.push(range);
                if has_row_names {
                    red_row_names.push(self.row_names[i].clone());
                }
            }
        }

        let n_red_rows = red_row_sense.len();
        let n_red_cols = red_obj.len();

        let mut triplets = Vec::new();
        for i in 0..orig_m {
            if let Some(ri) = row_map[i] {
                for e in &self.rows[i] {
                    if let Some(cj) = col_map[e.col as usize] {
                        if e.val.abs() > ZERO_TOL {
                            triplets.push(Triplet::new(ri, cj, e.val));
                        }
                    }
                }
            }
        }

        let csc = CscMatrix::from_triplets(n_red_rows, n_red_cols, &triplets)?;
        self.stats.reduced_rows = n_red_rows;
        self.stats.reduced_cols = n_red_cols;
        self.stats.reduced_nnz = csc.nnz();

        let lp = LpProblem {
            name: self.name,
            sense: self.sense,
            obj_offset: self.obj_offset,
            obj: red_obj,
            lower: red_lower,
            upper: red_upper,
            row_sense: red_row_sense,
            rhs: red_rhs,
            range_val: red_range_val,
            csc,
            csr: None,
            col_names: red_col_names,
            row_names: red_row_names,
        };
        let reduced = MipProblem::new(lp, red_var_types)?;

        self.undo.set_maps(col_map, row_map)?;

        let final_status = match status {
            PresolveStatus::Reduced if n_red_cols == 0 && n_red_rows == 0 => PresolveStatus::Solved,
            other => other,
        };

        Ok(PresolveResult {
            status: final_status,
            reduced,
            undo: self.undo,
            stats: self.stats,
        })
    }

    /// Debug/test invariant verifier for paired-index sparse structure.
    #[cfg(test)]
    pub fn assert_consistent(&self) {
        let mut total_row_entries = 0usize;
        for (r, row) in self.rows.iter().enumerate() {
            if !self.row_active[r] {
                assert!(row.is_empty(), "inactive row {r} has entries");
            }
            for (rpos, e) in row.iter().enumerate() {
                assert!(self.col_active[e.col as usize], "active row {r} references inactive col {}", e.col);
                let mirror = self.cols[e.col as usize][e.col_pos as usize];
                assert_eq!(mirror.row as usize, r);
                assert_eq!(mirror.row_pos as usize, rpos);
                assert_eq!(mirror.val, e.val);
                total_row_entries += 1;
            }
        }
        let mut total_col_entries = 0usize;
        for (c, col) in self.cols.iter().enumerate() {
            if !self.col_active[c] {
                assert!(col.is_empty(), "inactive col {c} has entries");
            }
            total_col_entries += col.len();
        }
        assert_eq!(total_row_entries, total_col_entries);
    }
}
