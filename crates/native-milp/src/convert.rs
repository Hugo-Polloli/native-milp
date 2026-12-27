//! MPS/LP conversion, compensated float64 feasibility verification, and original-space
//! continuous LP polishing for `native-milp`.

use std::path::Path;

use nm_core::{
    CoreError, CscMatrix, LpProblem, MipProblem, RowSense, Sense, Tolerances, VarType,
};
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType};
use nm_presolve::verify_mip_feasible;
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};

use crate::solver::SolverError;

/// Exact float64 primal feasibility violation summary on an unpresolved `MipProblem`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FeasibilityMetrics {
    pub max_bound_viol: f64,
    pub max_int_viol: f64,
    pub max_row_viol: f64,
    pub max_row_rel_viol: f64,
    pub all_finite: bool,
}

impl FeasibilityMetrics {
    /// Maximum across bound, integrality, and row absolute violations.
    #[inline]
    pub fn max_abs_viol(&self) -> f64 {
        self.max_bound_viol
            .max(self.max_int_viol)
            .max(self.max_row_viol)
    }

    /// True if all entries are finite and all violations lie within `tol`.
    #[inline]
    pub fn is_feasible(&self, tol: &Tolerances) -> bool {
        self.all_finite
            && self.max_bound_viol <= tol.feas
            && self.max_int_viol <= tol.int
            && self.max_row_viol <= tol.feas
    }
}

/// Converts a parsed `nm_mps::MpsProblem` into a validated `nm_core::MipProblem` with CSR cached.
pub fn mps_to_mip(mps: &MpsProblem) -> Result<MipProblem, CoreError> {
    let sense = match mps.sense {
        MpsSense::Min => Sense::Min,
        MpsSense::Max => Sense::Max,
    };
    let mut row_sense = Vec::with_capacity(mps.n_rows);
    let mut rhs = Vec::with_capacity(mps.n_rows);
    let mut range_val = Vec::with_capacity(mps.n_rows);

    for i in 0..mps.n_rows {
        let lo = mps.row_lower[i];
        let hi = mps.row_upper[i];
        match mps.row_senses[i] {
            MpsRowSense::Le => {
                row_sense.push(RowSense::Le);
                rhs.push(hi);
                range_val.push(0.0);
            }
            MpsRowSense::Ge => {
                row_sense.push(RowSense::Ge);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Eq => {
                row_sense.push(RowSense::Eq);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Range => {
                row_sense.push(RowSense::Range);
                rhs.push(lo);
                range_val.push((hi - lo).max(0.0));
            }
        }
    }

    let csc = CscMatrix::from_raw(
        mps.n_rows,
        mps.n_cols,
        mps.col_starts.clone(),
        mps.row_indices.clone(),
        mps.values.clone(),
    )?;

    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|&vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

    let mut lp = LpProblem {
        name: mps.name.clone(),
        sense,
        obj_offset: mps.obj_offset,
        obj: mps.col_costs.clone(),
        lower: mps.col_lower.clone(),
        upper: mps.col_upper.clone(),
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: mps.col_names.clone(),
        row_names: mps.row_names.clone(),
    };
    lp.ensure_csr();
    MipProblem::new_allow_crossed_bounds(lp, var_types)
}

/// Loads an `.mps`, `.mps.gz`, `.lp`, or `.lp.gz` file directly into a validated `MipProblem`.
pub fn load_mip_file(path: &Path) -> Result<MipProblem, SolverError> {
    let mps = MpsProblem::from_file(path).map_err(SolverError::Parse)?;
    mps_to_mip(&mps).map_err(SolverError::Core)
}

/// Neumaier improved Kahan-Babuska compensated sum update.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Evaluates `c^T x + obj_offset` using Neumaier compensated summation to match exact float64
/// verification (`bench/verify.py`).
pub fn exact_eval_obj(mip: &MipProblem, x: &[f64]) -> f64 {
    let mut sum = mip.lp.obj_offset;
    let mut comp = 0.0;
    for (&c, &xj) in mip.lp.obj.iter().zip(x.iter()) {
        if c != 0.0 && xj != 0.0 {
            neumaier_add(&mut sum, &mut comp, c * xj);
        }
    }
    let out = sum + comp;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

/// Computes exact bound, integrality, and row-activity violations on `mip` using compensated
/// row summation.
pub fn exact_feasibility_metrics(mip: &MipProblem, x: &[f64]) -> FeasibilityMetrics {
    let n = mip.n_cols();
    let m = mip.n_rows();
    if x.len() != n {
        return FeasibilityMetrics {
            max_bound_viol: f64::INFINITY,
            max_int_viol: f64::INFINITY,
            max_row_viol: f64::INFINITY,
            max_row_rel_viol: f64::INFINITY,
            all_finite: false,
        };
    }

    let mut max_bound_viol = 0.0f64;
    let mut max_int_viol = 0.0f64;

    for j in 0..n {
        let v = x[j];
        if !v.is_finite() {
            return FeasibilityMetrics {
                max_bound_viol: f64::INFINITY,
                max_int_viol: f64::INFINITY,
                max_row_viol: f64::INFINITY,
                max_row_rel_viol: f64::INFINITY,
                all_finite: false,
            };
        }
        let mut lb = mip.lp.lower[j];
        let mut ub = mip.lp.upper[j];
        if mip.var_types[j] == VarType::Binary {
            lb = lb.max(0.0);
            ub = ub.min(1.0);
        }
        if lb.is_finite() && v < lb {
            max_bound_viol = max_bound_viol.max(lb - v);
        }
        if ub.is_finite() && v > ub {
            max_bound_viol = max_bound_viol.max(v - ub);
        }
        if mip.var_types[j].is_integral() {
            let iv = (v - v.round()).abs();
            if iv > max_int_viol {
                max_int_viol = iv;
            }
        }
    }

    let mut row_sum = vec![0.0f64; m];
    let mut row_comp = vec![0.0f64; m];
    for j in 0..n {
        let xj = x[j];
        if xj == 0.0 {
            continue;
        }
        let (rows, vals) = mip.lp.csc.col(j);
        for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
            let r = r_u32 as usize;
            neumaier_add(&mut row_sum[r], &mut row_comp[r], a * xj);
        }
    }

    let mut max_row_viol = 0.0f64;
    let mut max_row_rel_viol = 0.0f64;
    for i in 0..m {
        let act = row_sum[i] + row_comp[i];
        if !act.is_finite() {
            return FeasibilityMetrics {
                max_bound_viol,
                max_int_viol,
                max_row_viol: f64::INFINITY,
                max_row_rel_viol: f64::INFINITY,
                all_finite: false,
            };
        }
        let (lhs, rhs) = mip.lp.row_bounds(i);
        let v_lhs = if lhs.is_finite() && act < lhs {
            lhs - act
        } else {
            0.0
        };
        let v_rhs = if rhs.is_finite() && act > rhs {
            act - rhs
        } else {
            0.0
        };
        let (abs_v, ref_b) = if v_lhs >= v_rhs {
            (
                v_lhs,
                if v_lhs > 0.0 {
                    lhs
                } else if rhs.is_finite() {
                    rhs
                } else {
                    0.0
                },
            )
        } else {
            (v_rhs, rhs)
        };
        let scale = if ref_b.is_finite() {
            ref_b.abs().max(1.0)
        } else {
            1.0
        };
        if abs_v > max_row_viol {
            max_row_viol = abs_v;
        }
        let rel_v = abs_v / scale;
        if rel_v > max_row_rel_viol {
            max_row_rel_viol = rel_v;
        }
    }

    FeasibilityMetrics {
        max_bound_viol,
        max_int_viol,
        max_row_viol,
        max_row_rel_viol,
        all_finite: true,
    }
}

/// Cleans integer rounding and tiny bound drift, verifies feasibility on the original unpresolved
/// `orig_mip`, and if numerical drift exceeds `1e-7` (or `orig_mip` has continuous variables and
/// drift exceeds `1e-9` when `allow_lp_polish` is enabled), solves a fixed-integer continuous LP
/// directly on `orig_mip` to guarantee exactness (`<= 1e-9` whenever achievable).
///
/// Returns `Some((primal, exact_obj, metrics, polish_applied))` if strictly verified feasible.
pub fn polish_original_primal(
    orig_mip: &MipProblem,
    cand: &[f64],
    tol: &Tolerances,
    allow_lp_polish: bool,
    time_limit_s: Option<f64>,
) -> Option<(Vec<f64>, f64, FeasibilityMetrics, bool)> {
    let n = orig_mip.n_cols();
    if cand.len() != n || cand.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let mut clean = cand.to_vec();
    let mut has_continuous = false;
    let mut cont_clamped = false;
    let int_snap_tol = tol.int.max(1e-5);
    let cont_clamp_tol = tol.feas.max(1e-6);
    for j in 0..n {
        let mut lb = orig_mip.lp.lower[j];
        let mut ub = orig_mip.lp.upper[j];
        if orig_mip.var_types[j] == VarType::Binary {
            lb = lb.max(0.0);
            ub = ub.min(1.0);
        }
        if orig_mip.var_types[j].is_integral() {
            let r = clean[j].round();
            if (clean[j] - r).abs() > int_snap_tol {
                return None;
            }
            let lo_int = if lb.is_finite() {
                (lb - tol.int).ceil()
            } else {
                lb
            };
            let hi_int = if ub.is_finite() {
                (ub + tol.int).floor()
            } else {
                ub
            };
            if lo_int > hi_int {
                return None;
            }
            let mut clamped = r;
            if lo_int.is_finite() && clamped < lo_int && lo_int - clamped <= cont_clamp_tol {
                clamped = lo_int;
            }
            if hi_int.is_finite() && clamped > hi_int && clamped - hi_int <= cont_clamp_tol {
                clamped = hi_int;
            }
            clean[j] = if clamped == 0.0 { 0.0 } else { clamped };
        } else {
            has_continuous = true;
            if lb.is_finite() && clean[j] < lb && lb - clean[j] <= cont_clamp_tol {
                clean[j] = lb;
                cont_clamped = true;
            }
            if ub.is_finite() && clean[j] > ub && clean[j] - ub <= cont_clamp_tol {
                clean[j] = ub;
                cont_clamped = true;
            }
            if clean[j] == 0.0 {
                clean[j] = 0.0;
            }
        }
    }

    let clean_metrics = exact_feasibility_metrics(orig_mip, &clean);
    let clean_verified = verify_mip_feasible(orig_mip, &clean, tol).is_ok()
        && clean_metrics.is_feasible(tol);

    let needs_polish = !clean_verified || clean_metrics.max_abs_viol() > 1e-7;

    if allow_lp_polish && has_continuous && (needs_polish || clean_metrics.max_abs_viol() > 1e-9) {
        if let Some((pol_x, pol_obj, pol_metrics)) =
            solve_fixed_integer_lp(orig_mip, &clean, tol, time_limit_s)
        {
            if !clean_verified {
                return Some((pol_x, pol_obj, pol_metrics, true));
            }
            let clean_obj = exact_eval_obj(orig_mip, &clean);
            let sign = orig_mip.lp.sense.sign();
            let obj_ok = sign * (pol_obj - clean_obj) <= 1e-7 * (1.0 + clean_obj.abs());
            if obj_ok && (needs_polish || pol_metrics.max_abs_viol() < clean_metrics.max_abs_viol())
            {
                return Some((pol_x, pol_obj, pol_metrics, true));
            }
        }
    }

    if clean_verified {
        let obj = exact_eval_obj(orig_mip, &clean);
        return Some((clean, obj, clean_metrics, false));
    }

    // Fallback ONLY for continuous bound clamping: keep all integral coordinates strictly snapped
    // to exact integers and never bypass exact integer snapping via raw un-snapped `cand`.
    if cont_clamped {
        let mut int_snapped = clean;
        for j in 0..n {
            if !orig_mip.var_types[j].is_integral() {
                int_snapped[j] = if cand[j] == 0.0 { 0.0 } else { cand[j] };
            }
        }
        let int_metrics = exact_feasibility_metrics(orig_mip, &int_snapped);
        if verify_mip_feasible(orig_mip, &int_snapped, tol).is_ok() && int_metrics.is_feasible(tol)
        {
            let obj = exact_eval_obj(orig_mip, &int_snapped);
            return Some((int_snapped, obj, int_metrics, false));
        }
    }

    None
}

/// Solves the continuous-only LP obtained by substituting all integral variables of `orig_mip`
/// with their exact rounded values in `x_ref` via Neumaier compensated summation, returning a
/// verified primal solution if optimal.
fn solve_fixed_integer_lp(
    orig_mip: &MipProblem,
    x_ref: &[f64],
    tol: &Tolerances,
    time_limit_s: Option<f64>,
) -> Option<(Vec<f64>, f64, FeasibilityMetrics)> {
    let orig_lp = &orig_mip.lp;
    let n = orig_mip.n_cols();
    let m = orig_mip.n_rows();

    let mut fixed_x = vec![0.0f64; n];
    let mut cont_cols = Vec::new();
    let mut row_sum = vec![0.0f64; m];
    let mut row_comp = vec![0.0f64; m];
    let mut obj_sum = orig_lp.obj_offset;
    let mut obj_comp = 0.0f64;

    for j in 0..n {
        if orig_mip.var_types[j].is_integral() {
            let mut lb = orig_lp.lower[j];
            let mut ub = orig_lp.upper[j];
            if orig_mip.var_types[j] == VarType::Binary {
                lb = lb.max(0.0);
                ub = ub.min(1.0);
            }
            let mut v = x_ref[j].round();
            if lb.is_finite() {
                v = v.max((lb - tol.int).ceil());
            }
            if ub.is_finite() {
                v = v.min((ub + tol.int).floor());
            }
            if !v.is_finite() || v < lb - tol.feas || v > ub + tol.feas {
                return None;
            }
            let v = if v == 0.0 { 0.0 } else { v };
            fixed_x[j] = v;
            if v != 0.0 {
                let c = orig_lp.obj[j];
                if c != 0.0 {
                    neumaier_add(&mut obj_sum, &mut obj_comp, c * v);
                }
                let (rows, vals) = orig_lp.csc.col(j);
                for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
                    if a != 0.0 {
                        let r = r_u32 as usize;
                        neumaier_add(&mut row_sum[r], &mut row_comp[r], a * v);
                    }
                }
            }
        } else {
            cont_cols.push(j);
        }
    }

    let new_obj_offset = obj_sum + obj_comp;
    if !new_obj_offset.is_finite() || cont_cols.is_empty() {
        return None;
    }

    let mut row_has_cont = vec![false; m];
    for &j in &cont_cols {
        let (rows, vals) = orig_lp.csc.col(j);
        for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
            if a != 0.0 {
                row_has_cont[r_u32 as usize] = true;
            }
        }
    }

    let mut row_map = vec![None::<u32>; m];
    let mut new_row_sense = Vec::new();
    let mut new_rhs = Vec::new();
    let mut new_range_val = Vec::new();

    for i in 0..m {
        let fixed_act = row_sum[i] + row_comp[i];
        if !fixed_act.is_finite() {
            return None;
        }
        let (lhs, rhs) = orig_lp.row_bounds(i);
        if !row_has_cont[i] {
            if (lhs.is_finite() && fixed_act < lhs - tol.feas)
                || (rhs.is_finite() && fixed_act > rhs + tol.feas)
            {
                return None;
            }
            continue;
        }
        let new_lhs = if lhs.is_finite() {
            lhs - fixed_act
        } else {
            f64::NEG_INFINITY
        };
        let new_rhs_v = if rhs.is_finite() {
            rhs - fixed_act
        } else {
            f64::INFINITY
        };
        row_map[i] = Some(new_row_sense.len() as u32);
        match orig_lp.row_sense[i] {
            RowSense::Le => {
                new_row_sense.push(RowSense::Le);
                new_rhs.push(new_rhs_v);
                new_range_val.push(0.0);
            }
            RowSense::Ge => {
                new_row_sense.push(RowSense::Ge);
                new_rhs.push(new_lhs);
                new_range_val.push(0.0);
            }
            RowSense::Eq => {
                new_row_sense.push(RowSense::Eq);
                new_rhs.push(new_lhs);
                new_range_val.push(0.0);
            }
            RowSense::Range => {
                new_row_sense.push(RowSense::Range);
                new_rhs.push(new_lhs);
                new_range_val.push((new_rhs_v - new_lhs).max(0.0));
            }
        }
    }

    let kept_m = new_row_sense.len();
    let n_cont = cont_cols.len();
    let mut col_starts = Vec::with_capacity(n_cont + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    let mut new_obj = Vec::with_capacity(n_cont);
    let mut new_lower = Vec::with_capacity(n_cont);
    let mut new_upper = Vec::with_capacity(n_cont);
    col_starts.push(0usize);

    for &j in &cont_cols {
        new_obj.push(orig_lp.obj[j]);
        new_lower.push(orig_lp.lower[j]);
        new_upper.push(orig_lp.upper[j]);
        let (rows, vals) = orig_lp.csc.col(j);
        for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
            if a != 0.0 {
                if let Some(nr) = row_map[r_u32 as usize] {
                    row_indices.push(nr);
                    values.push(a);
                }
            }
        }
        col_starts.push(row_indices.len());
    }

    let csc = CscMatrix::from_raw(kept_m, n_cont, col_starts, row_indices, values).ok()?;
    let lp = LpProblem {
        name: orig_lp.name.clone(),
        sense: orig_lp.sense,
        obj_offset: new_obj_offset,
        obj: new_obj,
        lower: new_lower,
        upper: new_upper,
        row_sense: new_row_sense,
        rhs: new_rhs,
        range_val: new_range_val,
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };

    let mut cfg = DualSimplexConfig::default();
    cfg.tol = *tol;
    cfg.tol.feas = tol.feas.min(1e-8);
    cfg.tol.opt = tol.opt.min(1e-8);
    cfg.max_iterations = 10_000;
    cfg.time_limit_s = Some(time_limit_s.unwrap_or(1.0).clamp(0.05, 2.0));

    let mut solver = DualSimplexSolver::new(&lp, cfg).ok()?;
    let (status, sol) = solver.solve_with_status();
    if status != DualStatus::Optimal || sol.primal.len() != n_cont {
        return None;
    }

    let mut x = fixed_x;
    for (ci, &j) in cont_cols.iter().enumerate() {
        let mut v = sol.primal[ci];
        let lb = orig_lp.lower[j];
        let ub = orig_lp.upper[j];
        if lb.is_finite() && v < lb && lb - v <= 1e-9 {
            v = lb;
        }
        if ub.is_finite() && v > ub && v - ub <= 1e-9 {
            v = ub;
        }
        x[j] = if v == 0.0 { 0.0 } else { v };
    }

    let metrics = exact_feasibility_metrics(orig_mip, &x);
    if verify_mip_feasible(orig_mip, &x, tol).is_ok() && metrics.is_feasible(tol) {
        let obj = exact_eval_obj(orig_mip, &x);
        Some((x, obj, metrics))
    } else {
        None
    }
}
