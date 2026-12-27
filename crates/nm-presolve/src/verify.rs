use std::fmt;

use nm_core::{CoreError, MipProblem, PresolvePostsolve, Tolerances};

use crate::PresolveResult;

/// Summary of primal feasibility residuals for a candidate solution on a MIP.
#[derive(Debug, Clone, PartialEq)]
pub struct FeasibilityReport {
    pub max_bound_viol: f64,
    pub max_row_viol: f64,
    pub max_int_viol: f64,
    pub obj: f64,
}

/// Summary of an exact presolve-to-original postsolve verification check.
#[derive(Debug, Clone, PartialEq)]
pub struct PostsolveCheck {
    pub orig_primal: Vec<f64>,
    pub reduced_feas: FeasibilityReport,
    pub orig_feas: FeasibilityReport,
    pub obj_diff: f64,
}

/// Detailed failure reason when feasibility or postsolve verification fails.
#[derive(Debug, Clone, PartialEq)]
pub enum PostsolveVerifyError {
    Core(CoreError),
    LengthMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    NonFiniteValue {
        context: &'static str,
        col: usize,
        value: f64,
    },
    BoundViolation {
        context: &'static str,
        col: usize,
        value: f64,
        lower: f64,
        upper: f64,
        violation: f64,
    },
    IntegralityViolation {
        context: &'static str,
        col: usize,
        value: f64,
        violation: f64,
    },
    RowViolation {
        context: &'static str,
        row: usize,
        activity: f64,
        lhs: f64,
        rhs: f64,
        violation: f64,
    },
    ObjectiveMismatch {
        reduced_obj: f64,
        orig_obj: f64,
        diff: f64,
        tol: f64,
    },
}

impl From<CoreError> for PostsolveVerifyError {
    fn from(e: CoreError) -> Self {
        PostsolveVerifyError::Core(e)
    }
}

impl fmt::Display for PostsolveVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PostsolveVerifyError::Core(e) => write!(f, "core error: {e}"),
            PostsolveVerifyError::LengthMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "{context}: primal length mismatch (expected {expected}, got {actual})"
            ),
            PostsolveVerifyError::NonFiniteValue {
                context,
                col,
                value,
            } => write!(f, "{context}: non-finite primal value x[{col}] = {value}"),
            PostsolveVerifyError::BoundViolation {
                context,
                col,
                value,
                lower,
                upper,
                violation,
            } => write!(
                f,
                "{context}: bound violation at col {col}: x={value} not in [{lower}, {upper}] (viol={violation:.3e})"
            ),
            PostsolveVerifyError::IntegralityViolation {
                context,
                col,
                value,
                violation,
            } => write!(
                f,
                "{context}: integrality violation at col {col}: x={value} (viol={violation:.3e})"
            ),
            PostsolveVerifyError::RowViolation {
                context,
                row,
                activity,
                lhs,
                rhs,
                violation,
            } => write!(
                f,
                "{context}: row violation at row {row}: act={activity} not in [{lhs}, {rhs}] (viol={violation:.3e})"
            ),
            PostsolveVerifyError::ObjectiveMismatch {
                reduced_obj,
                orig_obj,
                diff,
                tol,
            } => write!(
                f,
                "objective mismatch after postsolve: reduced={reduced_obj}, orig={orig_obj}, diff={diff:.3e} > tol={tol:.3e}"
            ),
        }
    }
}

impl std::error::Error for PostsolveVerifyError {}

/// Checks that `x` satisfies all variable bounds, integrality constraints, and linear rows
/// of `problem` within `tol`.
pub fn verify_mip_feasible(
    problem: &MipProblem,
    x: &[f64],
    tol: &Tolerances,
) -> Result<FeasibilityReport, PostsolveVerifyError> {
    verify_mip_feasible_labeled("mip", problem, x, tol)
}

fn verify_mip_feasible_labeled(
    context: &'static str,
    problem: &MipProblem,
    x: &[f64],
    tol: &Tolerances,
) -> Result<FeasibilityReport, PostsolveVerifyError> {
    let n = problem.n_cols();
    if x.len() != n {
        return Err(PostsolveVerifyError::LengthMismatch {
            context,
            expected: n,
            actual: x.len(),
        });
    }

    let mut max_bound_viol = 0.0f64;
    let mut max_int_viol = 0.0f64;

    for j in 0..n {
        let xj = x[j];
        if !xj.is_finite() {
            return Err(PostsolveVerifyError::NonFiniteValue {
                context,
                col: j,
                value: xj,
            });
        }
        let lo = problem.lp.lower[j];
        let hi = problem.lp.upper[j];
        let lo_viol = if lo.is_finite() { (lo - xj).max(0.0) } else { 0.0 };
        let hi_viol = if hi.is_finite() { (xj - hi).max(0.0) } else { 0.0 };
        let b_viol = lo_viol.max(hi_viol);
        if b_viol > max_bound_viol {
            max_bound_viol = b_viol;
        }
        if b_viol > tol.feas {
            return Err(PostsolveVerifyError::BoundViolation {
                context,
                col: j,
                value: xj,
                lower: lo,
                upper: hi,
                violation: b_viol,
            });
        }

        if problem.var_types[j].is_integral() {
            let iv = (xj - xj.round()).abs();
            if iv > max_int_viol {
                max_int_viol = iv;
            }
            if iv > tol.int {
                return Err(PostsolveVerifyError::IntegralityViolation {
                    context,
                    col: j,
                    value: xj,
                    violation: iv,
                });
            }
        }
    }

    let activities = problem.lp.eval_row_activities(x);
    let mut max_row_viol = 0.0f64;
    for (i, &act) in activities.iter().enumerate() {
        let (lhs, rhs) = problem.lp.row_bounds(i);
        let lo_viol = if lhs.is_finite() { (lhs - act).max(0.0) } else { 0.0 };
        let hi_viol = if rhs.is_finite() { (act - rhs).max(0.0) } else { 0.0 };
        let r_viol = lo_viol.max(hi_viol);
        if r_viol > max_row_viol {
            max_row_viol = r_viol;
        }
        let row_tol = tol.feas * (1.0 + act.abs().max(lhs.abs().min(1e30)).max(rhs.abs().min(1e30)).min(1e6));
        if r_viol > row_tol {
            return Err(PostsolveVerifyError::RowViolation {
                context,
                row: i,
                activity: act,
                lhs,
                rhs,
                violation: r_viol,
            });
        }
    }

    let obj = problem.lp.eval_obj(x);
    Ok(FeasibilityReport {
        max_bound_viol,
        max_row_viol,
        max_int_viol,
        obj,
    })
}

/// Proves that a feasible primal solution `reduced_primal` of `result.reduced` uncrushes
/// via `result.undo.uncrush_primal` to a feasible primal solution of `orig` with identical
/// objective value within `1e-9` (relative/absolute).
pub fn verify_postsolve(
    orig: &MipProblem,
    result: &PresolveResult,
    reduced_primal: &[f64],
    tol: &Tolerances,
) -> Result<PostsolveCheck, PostsolveVerifyError> {
    let reduced_feas =
        verify_mip_feasible_labeled("reduced", &result.reduced, reduced_primal, tol)?;
    let orig_primal = result.undo.uncrush_primal(reduced_primal)?;
    let orig_feas = verify_mip_feasible_labeled("original", orig, &orig_primal, tol)?;

    let obj_diff = (reduced_feas.obj - orig_feas.obj).abs();
    let obj_tol = 1e-9 * (1.0 + reduced_feas.obj.abs().max(orig_feas.obj.abs()));
    if obj_diff > obj_tol {
        return Err(PostsolveVerifyError::ObjectiveMismatch {
            reduced_obj: reduced_feas.obj,
            orig_obj: orig_feas.obj,
            diff: obj_diff,
            tol: obj_tol,
        });
    }

    Ok(PostsolveCheck {
        orig_primal,
        reduced_feas,
        orig_feas,
        obj_diff,
    })
}
