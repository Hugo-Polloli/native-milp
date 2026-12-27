//! Compressed sub-MIP construction, exact variable fixing elimination, extra linear cuts,
//! and verified unmapping back to original problem space.

use nm_core::{
    CscMatrix, LpProblem, MipProblem, MipSolution, MipStatus, RowSense, Sense, Tolerances, Triplet,
};

use crate::{effective_var_bounds, is_effective_binary, verify_mip_feasible};

/// An extra linear constraint expressed in original variable indices:
/// `sum_k coeffs[k] * x[cols[k]] (sense) rhs` (with `range_val` for `RowSense::Range`).
#[derive(Debug, Clone)]
pub struct ExtraLinearConstraint {
    pub name: String,
    pub cols: Vec<usize>,
    pub coeffs: Vec<f64>,
    pub sense: RowSense,
    pub rhs: f64,
    pub range_val: f64,
}

impl ExtraLinearConstraint {
    /// Creates a `<=` linear constraint `sum_k coeffs[k] * x[cols[k]] <= rhs`.
    pub fn le(name: impl Into<String>, cols: Vec<usize>, coeffs: Vec<f64>, rhs: f64) -> Self {
        assert_eq!(cols.len(), coeffs.len());
        Self {
            name: name.into(),
            cols,
            coeffs,
            sense: RowSense::Le,
            rhs,
            range_val: 0.0,
        }
    }

    /// Creates a `>=` linear constraint `sum_k coeffs[k] * x[cols[k]] >= rhs`.
    pub fn ge(name: impl Into<String>, cols: Vec<usize>, coeffs: Vec<f64>, rhs: f64) -> Self {
        assert_eq!(cols.len(), coeffs.len());
        Self {
            name: name.into(),
            cols,
            coeffs,
            sense: RowSense::Ge,
            rhs,
            range_val: 0.0,
        }
    }
}

/// Result of constructing a restricted sub-MIP.
#[derive(Debug, Clone)]
pub enum SubMipBuildResult {
    /// Successfully constructed compressed sub-MIP with at least one unfixed variable.
    Built(CompressedSubMip),
    /// Every variable was fixed and the fixed assignment is feasible for all constraints.
    FullyFixedFeasible { primal: Vec<f64>, obj: f64 },
    /// Variable fixings or extra constraints are immediately inconsistent / infeasible.
    Infeasible,
}

/// A compressed sub-MIP with fixed variables eliminated and exact mapping back to original indices.
#[derive(Debug, Clone)]
pub struct CompressedSubMip {
    /// Restricted MIP over only the unfixed variables.
    pub sub_mip: MipProblem,
    /// Maps each sub-MIP column index `sub_j` to its original column index `orig_j`.
    pub sub_to_orig_col: Vec<usize>,
    /// Fixed values for original columns (`Some(val)` if eliminated, `None` if present in `sub_mip`).
    pub fixed_values: Vec<Option<f64>>,
    /// Number of original integral variables that were fixed.
    pub fixed_int_count: usize,
    /// Number of original integral variables remaining free in `sub_mip`.
    pub free_int_count: usize,
}

impl CompressedSubMip {
    /// Maps a primal vector in sub-MIP column space back into the original problem's column space,
    /// rounding integral variables that lie within `tol.int` of an integer.
    pub fn unmap_primal(&self, orig: &MipProblem, sub_x: &[f64], tol: &Tolerances) -> Option<Vec<f64>> {
        if sub_x.len() != self.sub_to_orig_col.len() {
            return None;
        }
        let n_orig = orig.n_cols();
        let mut orig_x = vec![0.0; n_orig];
        for (j, slot) in self.fixed_values.iter().enumerate() {
            if let Some(v) = *slot {
                orig_x[j] = v;
            }
        }
        for (&orig_j, &val) in self.sub_to_orig_col.iter().zip(sub_x.iter()) {
            if !val.is_finite() {
                return None;
            }
            let mut v = val;
            if orig.var_types[orig_j].is_integral() {
                let rounded = v.round();
                if (v - rounded).abs() <= tol.int {
                    v = rounded;
                }
            }
            // Snap tiny bound violations within feasibility tolerance (using effective [0, 1] bounds for Binary).
            let (lo, hi) = effective_var_bounds(
                orig.var_types[orig_j],
                orig.lp.lower[orig_j],
                orig.lp.upper[orig_j],
            );
            if v < lo && v >= lo - tol.feas {
                v = lo;
            } else if v > hi && v <= hi + tol.feas {
                v = hi;
            }
            orig_x[orig_j] = v;
        }
        Some(orig_x)
    }

    /// Unmaps a `MipSolution` returned by a `SubMipOracle`, verifies full primal and integrality
    /// feasibility on `orig`, and computes the exact objective on `orig`.
    pub fn unmap_and_verify(
        &self,
        orig: &MipProblem,
        sub_sol: &MipSolution,
        tol: &Tolerances,
    ) -> Option<MipSolution> {
        if sub_sol.primal.len() != self.sub_mip.n_cols() {
            return None;
        }
        let orig_x = self.unmap_primal(orig, &sub_sol.primal, tol)?;
        if !verify_mip_feasible(orig, &orig_x, tol) {
            return None;
        }
        let exact_obj = orig.lp.eval_obj(&orig_x);
        if !exact_obj.is_finite() {
            return None;
        }
        let status = match sub_sol.status {
            MipStatus::Optimal | MipStatus::Feasible | MipStatus::NodeLimit | MipStatus::TimeLimit => {
                MipStatus::Feasible
            }
            _ => MipStatus::Feasible,
        };
        Some(MipSolution {
            status,
            primal: orig_x,
            obj: exact_obj,
            dual_bound: match orig.lp.sense {
                Sense::Min => f64::NEG_INFINITY,
                Sense::Max => f64::INFINITY,
            },
            gap: f64::INFINITY,
            nodes: sub_sol.nodes,
            solve_time_s: sub_sol.solve_time_s,
            lp_iters: sub_sol.lp_iters,
        })
    }
}

/// Builds a compressed sub-MIP from an original `MipProblem`, a per-column fixing vector,
/// and optional extra linear constraints (expressed in original column indices).
///
/// `fixed[j] == Some(val)` fixes column `j` to `val` and eliminates it from the sub-MIP.
/// Columns already fixed in `orig` (`upper[j] - lower[j] <= tol.feas`) are also eliminated
/// when `fixed[j]` is `None` if `eliminate_orig_fixed` is true.
pub fn build_compressed_sub_mip(
    orig: &MipProblem,
    fixed_input: &[Option<f64>],
    extra_constraints: &[ExtraLinearConstraint],
    name: impl Into<String>,
    tol: &Tolerances,
) -> SubMipBuildResult {
    let n_orig = orig.n_cols();
    let m_orig = orig.n_rows();
    assert_eq!(fixed_input.len(), n_orig);

    let mut fixed_values: Vec<Option<f64>> = vec![None; n_orig];
    let mut orig_to_sub: Vec<Option<usize>> = vec![None; n_orig];
    let mut sub_to_orig_col: Vec<usize> = Vec::with_capacity(n_orig);

    let mut sub_obj_offset = orig.lp.obj_offset;
    let mut fixed_int_count = 0usize;
    let mut free_int_count = 0usize;

    for j in 0..n_orig {
        let vt = orig.var_types[j];
        let (lo, hi) = effective_var_bounds(vt, orig.lp.lower[j], orig.lp.upper[j]);
        if lo.is_nan() || hi.is_nan() || lo > hi + tol.feas {
            return SubMipBuildResult::Infeasible;
        }

        let fix_val = if let Some(raw_v) = fixed_input[j] {
            if !raw_v.is_finite() {
                return SubMipBuildResult::Infeasible;
            }
            let mut v = if vt.is_integral() {
                raw_v.round()
            } else {
                raw_v
            };
            if v < lo - tol.feas || v > hi + tol.feas {
                return SubMipBuildResult::Infeasible;
            }
            if v < lo {
                v = lo;
            } else if v > hi {
                v = hi;
            }
            if is_effective_binary(vt, lo, hi, tol) && (v < -tol.feas || v > 1.0 + tol.feas) {
                return SubMipBuildResult::Infeasible;
            }
            Some(v)
        } else if lo.is_finite() && hi.is_finite() && (hi - lo) <= tol.feas {
            let mid = 0.5 * (lo + hi);
            let v = if vt.is_integral() {
                let r = mid.round();
                if r < lo - tol.feas || r > hi + tol.feas {
                    return SubMipBuildResult::Infeasible;
                }
                if is_effective_binary(vt, lo, hi, tol) && (r < -tol.feas || r > 1.0 + tol.feas) {
                    return SubMipBuildResult::Infeasible;
                }
                r
            } else {
                mid
            };
            Some(v)
        } else {
            None
        };

        if let Some(v) = fix_val {
            fixed_values[j] = Some(v);
            sub_obj_offset += orig.lp.obj[j] * v;
            if vt.is_integral() {
                fixed_int_count += 1;
            }
        } else {
            let sub_j = sub_to_orig_col.len();
            orig_to_sub[j] = Some(sub_j);
            sub_to_orig_col.push(j);
            if vt.is_integral() {
                free_int_count += 1;
            }
        }
    }

    // Compute fixed-variable shifts for every original row in O(nnz).
    let mut row_fixed_shift = vec![0.0_f64; m_orig];
    let mut row_has_free = vec![false; m_orig];
    for j in 0..n_orig {
        let (rows, vals) = orig.lp.csc.col(j);
        if let Some(v) = fixed_values[j] {
            if v != 0.0 {
                for (&r, &a) in rows.iter().zip(vals.iter()) {
                    row_fixed_shift[r as usize] += a * v;
                }
            }
        } else {
            for (&r, &a) in rows.iter().zip(vals.iter()) {
                if a.abs() > tol.zero {
                    row_has_free[r as usize] = true;
                }
            }
        }
    }

    // Map original rows to sub-MIP rows, checking feasibility of emptied rows.
    let mut orig_to_sub_row: Vec<Option<usize>> = vec![None; m_orig];
    let mut sub_row_sense: Vec<RowSense> = Vec::with_capacity(m_orig + extra_constraints.len());
    let mut sub_rhs: Vec<f64> = Vec::with_capacity(m_orig + extra_constraints.len());
    let mut sub_range_val: Vec<f64> = Vec::with_capacity(m_orig + extra_constraints.len());
    let mut sub_row_names: Vec<String> = Vec::new();
    let keep_row_names = !orig.lp.row_names.is_empty();

    for i in 0..m_orig {
        let shift = row_fixed_shift[i];
        let (lo, hi) = orig.lp.row_bounds(i);
        let new_lo = if lo.is_finite() { lo - shift } else { lo };
        let new_hi = if hi.is_finite() { hi - shift } else { hi };

        if !row_has_free[i] {
            // Empty row after elimination: 0.0 must satisfy [new_lo, new_hi].
            if (new_lo.is_finite() && 0.0 < new_lo - tol.feas)
                || (new_hi.is_finite() && 0.0 > new_hi + tol.feas)
            {
                return SubMipBuildResult::Infeasible;
            }
            continue;
        }

        let sub_r = sub_row_sense.len();
        orig_to_sub_row[i] = Some(sub_r);
        match orig.lp.row_sense[i] {
            RowSense::Le => {
                sub_row_sense.push(RowSense::Le);
                sub_rhs.push(new_hi);
                sub_range_val.push(0.0);
            }
            RowSense::Ge => {
                sub_row_sense.push(RowSense::Ge);
                sub_rhs.push(new_lo);
                sub_range_val.push(0.0);
            }
            RowSense::Eq => {
                sub_row_sense.push(RowSense::Eq);
                sub_rhs.push(new_lo);
                sub_range_val.push(0.0);
            }
            RowSense::Range => {
                let width = (hi - lo).max(0.0);
                sub_row_sense.push(RowSense::Range);
                sub_rhs.push(new_lo);
                sub_range_val.push(width);
            }
        }
        if keep_row_names {
            sub_row_names.push(orig.lp.row_names[i].clone());
        }
    }

    // Collect triplets for original rows (for unfixed columns) and extra constraints.
    let n_sub_cols = sub_to_orig_col.len();
    let mut triplets: Vec<Triplet> = Vec::with_capacity(orig.nnz() + extra_constraints.len() * 8);

    for (sub_j, &orig_j) in sub_to_orig_col.iter().enumerate() {
        let (rows, vals) = orig.lp.csc.col(orig_j);
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            if let Some(sub_r) = orig_to_sub_row[r as usize] {
                if a.abs() > tol.zero {
                    triplets.push(Triplet::new(sub_r as u32, sub_j as u32, a));
                }
            }
        }
    }

    // Process extra constraints (substituting fixed variables).
    for ec in extra_constraints {
        let mut shift = 0.0_f64;
        let mut free_entries: Vec<(usize, f64)> = Vec::new();
        for (&orig_j, &a) in ec.cols.iter().zip(ec.coeffs.iter()) {
            if a.abs() <= tol.zero {
                continue;
            }
            if let Some(v) = fixed_values[orig_j] {
                shift += a * v;
            } else if let Some(sub_j) = orig_to_sub[orig_j] {
                free_entries.push((sub_j, a));
            }
        }
        let (lo, hi) = ec.sense.bounds(ec.rhs, ec.range_val);
        let new_lo = if lo.is_finite() { lo - shift } else { lo };
        let new_hi = if hi.is_finite() { hi - shift } else { hi };

        if free_entries.is_empty() {
            if (new_lo.is_finite() && 0.0 < new_lo - tol.feas)
                || (new_hi.is_finite() && 0.0 > new_hi + tol.feas)
            {
                return SubMipBuildResult::Infeasible;
            }
            continue;
        }

        let sub_r = sub_row_sense.len();
        match ec.sense {
            RowSense::Le => {
                sub_row_sense.push(RowSense::Le);
                sub_rhs.push(new_hi);
                sub_range_val.push(0.0);
            }
            RowSense::Ge => {
                sub_row_sense.push(RowSense::Ge);
                sub_rhs.push(new_lo);
                sub_range_val.push(0.0);
            }
            RowSense::Eq => {
                sub_row_sense.push(RowSense::Eq);
                sub_rhs.push(new_lo);
                sub_range_val.push(0.0);
            }
            RowSense::Range => {
                let width = (hi - lo).max(0.0);
                sub_row_sense.push(RowSense::Range);
                sub_rhs.push(new_lo);
                sub_range_val.push(width);
            }
        }
        if keep_row_names {
            sub_row_names.push(ec.name.clone());
        }
        for (sub_j, a) in free_entries {
            triplets.push(Triplet::new(sub_r as u32, sub_j as u32, a));
        }
    }

    if n_sub_cols == 0 {
        let primal: Vec<f64> = fixed_values.iter().map(|v| v.unwrap_or(0.0)).collect();
        if verify_mip_feasible(orig, &primal, tol) {
            let obj = orig.lp.eval_obj(&primal);
            return SubMipBuildResult::FullyFixedFeasible { primal, obj };
        }
        return SubMipBuildResult::Infeasible;
    }

    let n_sub_rows = sub_row_sense.len();
    let csc = match CscMatrix::from_triplets(n_sub_rows, n_sub_cols, &triplets) {
        Ok(m) => m,
        Err(_) => return SubMipBuildResult::Infeasible,
    };

    let mut sub_obj = Vec::with_capacity(n_sub_cols);
    let mut sub_lower = Vec::with_capacity(n_sub_cols);
    let mut sub_upper = Vec::with_capacity(n_sub_cols);
    let mut sub_var_types = Vec::with_capacity(n_sub_cols);
    let keep_col_names = !orig.lp.col_names.is_empty();
    let mut sub_col_names = if keep_col_names {
        Vec::with_capacity(n_sub_cols)
    } else {
        Vec::new()
    };

    for &orig_j in &sub_to_orig_col {
        let vt = orig.var_types[orig_j];
        let (lo, hi) = effective_var_bounds(vt, orig.lp.lower[orig_j], orig.lp.upper[orig_j]);
        sub_obj.push(orig.lp.obj[orig_j]);
        sub_lower.push(lo);
        sub_upper.push(hi);
        sub_var_types.push(vt);
        if keep_col_names {
            sub_col_names.push(orig.lp.col_names[orig_j].clone());
        }
    }

    let lp = LpProblem {
        name: name.into(),
        sense: orig.lp.sense,
        obj_offset: sub_obj_offset,
        obj: sub_obj,
        lower: sub_lower,
        upper: sub_upper,
        row_sense: sub_row_sense,
        rhs: sub_rhs,
        range_val: sub_range_val,
        csc,
        csr: None,
        col_names: sub_col_names,
        row_names: sub_row_names,
    };

    let sub_mip = match MipProblem::new(lp, sub_var_types) {
        Ok(m) => m,
        Err(_) => return SubMipBuildResult::Infeasible,
    };

    SubMipBuildResult::Built(CompressedSubMip {
        sub_mip,
        sub_to_orig_col,
        fixed_values,
        fixed_int_count,
        free_int_count,
    })
}

/// Computes a coupling score for each column measuring how many rows it shares with a set of
/// active/disagreeing columns `seed_cols`. Used to prefer unfixing variables coupled to the
/// active core when too many variables agree.
pub(crate) fn compute_row_coupling_scores(mip: &MipProblem, seed_cols: &[usize]) -> Vec<f64> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    let mut row_hits = vec![0u32; m];
    for &j in seed_cols {
        let (rows, _) = mip.lp.csc.col(j);
        for &r in rows {
            row_hits[r as usize] = row_hits[r as usize].saturating_add(1);
        }
    }
    let mut scores = vec![0.0_f64; n];
    for j in 0..n {
        let (rows, _) = mip.lp.csc.col(j);
        let mut s = 0.0;
        for &r in rows {
            let h = row_hits[r as usize];
            if h > 0 {
                s += h as f64;
            }
        }
        scores[j] = s;
    }
    scores
}
