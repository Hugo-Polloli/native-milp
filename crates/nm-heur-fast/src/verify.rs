use nm_core::{CsrMatrix, MipProblem, Sense, Tolerances, VarType};

/// Borrowed or lazily materialized CSR view of a problem's constraint matrix.
pub(crate) enum CsrView<'a> {
    Borrowed(&'a CsrMatrix),
    Owned(CsrMatrix),
}

impl<'a> CsrView<'a> {
    pub fn from_mip(mip: &'a MipProblem) -> Self {
        match mip.lp.csr() {
            Some(csr) => CsrView::Borrowed(csr),
            None => CsrView::Owned(mip.lp.csc.to_csr()),
        }
    }

    #[inline]
    pub fn as_csr(&self) -> &CsrMatrix {
        match self {
            CsrView::Borrowed(r) => r,
            CsrView::Owned(m) => m,
        }
    }
}

/// Detailed feasibility diagnostics for a candidate primal vector on a `MipProblem`.
#[derive(Debug, Clone, PartialEq)]
pub struct FeasibilityReport {
    pub feasible: bool,
    pub obj: f64,
    pub max_bound_viol: f64,
    pub max_row_viol: f64,
    pub max_int_viol: f64,
    pub worst_bound_col: Option<usize>,
    pub worst_row: Option<usize>,
    pub worst_int_col: Option<usize>,
    pub has_non_finite: bool,
    pub dimension_mismatch: bool,
}

/// Returns effective `(lower, upper)` bounds for variable `col`, enforcing `[0, 1]` on binaries
/// and integral rounding on integer variables.
#[inline]
pub fn effective_var_bounds(mip: &MipProblem, col: usize, tol: &Tolerances) -> (f64, f64) {
    let mut lo = mip.lp.lower[col];
    let mut hi = mip.lp.upper[col];
    match mip.var_types[col] {
        VarType::Binary => {
            lo = lo.max(0.0);
            hi = hi.min(1.0);
            if lo.is_finite() {
                lo = (lo - tol.int).ceil();
            }
            if hi.is_finite() {
                hi = (hi + tol.int).floor();
            }
        }
        VarType::Integer => {
            if lo.is_finite() {
                lo = (lo - tol.int).ceil();
            }
            if hi.is_finite() {
                hi = (hi + tol.int).floor();
            }
        }
        VarType::Continuous => {}
    }
    (lo, hi)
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

/// Evaluates full primal feasibility of `x` on `mip` against `tol`.
///
/// Checks:
/// 1. `x.len() == mip.n_cols()` and all entries are finite.
/// 2. Variable bounds `lower[j] - tol.feas <= x[j] <= upper[j] + tol.feas`, plus `[0, 1]` for `VarType::Binary`.
/// 3. Integrality `|x[j] - round(x[j])| <= tol.int` for all `Integer` and `Binary` variables.
/// 4. Row activity bounds `lhs[i] - tol.feas <= (A x)_i <= rhs[i] + tol.feas` for all rows `i`.
pub fn check_mip_feasibility(mip: &MipProblem, x: &[f64], tol: &Tolerances) -> FeasibilityReport {
    let n = mip.n_cols();
    let m = mip.n_rows();

    if x.len() != n {
        return FeasibilityReport {
            feasible: false,
            obj: f64::NAN,
            max_bound_viol: f64::INFINITY,
            max_row_viol: f64::INFINITY,
            max_int_viol: f64::INFINITY,
            worst_bound_col: None,
            worst_row: None,
            worst_int_col: None,
            has_non_finite: false,
            dimension_mismatch: true,
        };
    }

    let mut max_bound_viol = 0.0f64;
    let mut max_int_viol = 0.0f64;
    let mut worst_bound_col = None;
    let mut worst_int_col = None;

    for j in 0..n {
        let xj = x[j];
        if !xj.is_finite() {
            return FeasibilityReport {
                feasible: false,
                obj: f64::NAN,
                max_bound_viol: f64::INFINITY,
                max_row_viol: f64::INFINITY,
                max_int_viol: f64::INFINITY,
                worst_bound_col: Some(j),
                worst_row: None,
                worst_int_col: None,
                has_non_finite: true,
                dimension_mismatch: false,
            };
        }

        let mut lo = mip.lp.lower[j];
        let mut hi = mip.lp.upper[j];
        if mip.var_types[j] == VarType::Binary {
            lo = lo.max(0.0);
            hi = hi.min(1.0);
        }

        let mut bviol = 0.0f64;
        if lo.is_finite() && xj < lo {
            bviol = bviol.max(lo - xj);
        } else if lo == f64::INFINITY {
            bviol = f64::INFINITY;
        }
        if hi.is_finite() && xj > hi {
            bviol = bviol.max(xj - hi);
        } else if hi == f64::NEG_INFINITY {
            bviol = f64::INFINITY;
        }
        if bviol > max_bound_viol {
            max_bound_viol = bviol;
            worst_bound_col = Some(j);
        }

        if mip.var_types[j].is_integral() {
            let iviol = (xj - xj.round()).abs();
            if iviol > max_int_viol {
                max_int_viol = iviol;
                worst_int_col = Some(j);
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
    let mut worst_row = None;
    for i in 0..m {
        let ai = row_sum[i] + row_comp[i];
        if !ai.is_finite() {
            return FeasibilityReport {
                feasible: false,
                obj: f64::NAN,
                max_bound_viol,
                max_row_viol: f64::INFINITY,
                max_int_viol,
                worst_bound_col,
                worst_row: Some(i),
                worst_int_col,
                has_non_finite: true,
                dimension_mismatch: false,
            };
        }
        let (lhs, rhs) = mip.lp.row_bounds(i);
        let mut rviol = 0.0f64;
        if lhs.is_finite() && ai < lhs {
            rviol = rviol.max(lhs - ai);
        }
        if rhs.is_finite() && ai > rhs {
            rviol = rviol.max(ai - rhs);
        }
        if rviol > max_row_viol {
            max_row_viol = rviol;
            worst_row = Some(i);
        }
    }

    let mut obj_sum = mip.lp.obj_offset;
    let mut obj_comp = 0.0;
    for (&c, &xj) in mip.lp.obj.iter().zip(x.iter()) {
        if c != 0.0 && xj != 0.0 {
            neumaier_add(&mut obj_sum, &mut obj_comp, c * xj);
        }
    }
    let obj_raw = obj_sum + obj_comp;
    let obj = if obj_raw == 0.0 { 0.0 } else { obj_raw };
    let feasible = obj.is_finite()
        && max_bound_viol <= tol.feas
        && max_row_viol <= tol.feas
        && max_int_viol <= tol.int;

    FeasibilityReport {
        feasible,
        obj,
        max_bound_viol,
        max_row_viol,
        max_int_viol,
        worst_bound_col,
        worst_row,
        worst_int_col,
        has_non_finite: !obj.is_finite(),
        dimension_mismatch: false,
    }
}

/// Exact internal feasibility verifier: returns `true` iff `x` satisfies all variable bounds,
/// binary `[0, 1]` bounds, integrality tolerances, and linear row constraints of `mip`.
pub fn verify_mip_feasible(mip: &MipProblem, x: &[f64], tol: &Tolerances) -> bool {
    check_mip_feasibility(mip, x, tol).feasible
}

/// Attempts to snap integral coordinates to exact integers and clamp minor bound noise,
/// returning `Some((x_clean, obj))` ONLY if the returned vector passes `verify_mip_feasible`.
pub fn polish_and_verify(
    mip: &MipProblem,
    x: &[f64],
    tol: &Tolerances,
) -> Option<(Vec<f64>, f64)> {
    let n = mip.n_cols();
    if x.len() != n || x.iter().any(|v| !v.is_finite()) {
        return None;
    }

    // Always snap integral coordinates to exact integers; never fall back to un-snapped integers
    // (otherwise huge coefficients like 1e16 * 5e-16 can manufacture fake row slack).
    let mut snapped = x.to_vec();
    let mut cont_clamped = false;
    for j in 0..n {
        if mip.var_types[j].is_integral() {
            let r = snapped[j].round();
            if (snapped[j] - r).abs() > tol.int {
                return None;
            }
            let (lo_eff, hi_eff) = effective_var_bounds(mip, j, tol);
            if lo_eff > hi_eff {
                return None;
            }
            let mut clamped = r;
            if lo_eff.is_finite() && clamped < lo_eff && lo_eff - clamped <= tol.feas {
                clamped = lo_eff;
            }
            if hi_eff.is_finite() && clamped > hi_eff && clamped - hi_eff <= tol.feas {
                clamped = hi_eff;
            }
            snapped[j] = if clamped == 0.0 { 0.0 } else { clamped };
        } else {
            let lo = mip.lp.lower[j];
            let hi = mip.lp.upper[j];
            if lo.is_finite() && snapped[j] < lo && lo - snapped[j] <= tol.feas {
                snapped[j] = lo;
                cont_clamped = true;
            }
            if hi.is_finite() && snapped[j] > hi && snapped[j] - hi <= tol.feas {
                snapped[j] = hi;
                cont_clamped = true;
            }
            if snapped[j] == 0.0 {
                snapped[j] = 0.0;
            }
        }
    }

    let rep = check_mip_feasibility(mip, &snapped, tol);
    if rep.feasible {
        return Some((snapped, rep.obj));
    }

    // Fallback ONLY for continuous bound clamping: keep all integral coordinates strictly snapped
    // to exact integers and test whether restoring un-clamped continuous coordinates is feasible.
    if cont_clamped {
        let mut int_snapped = snapped;
        for j in 0..n {
            if !mip.var_types[j].is_integral() {
                int_snapped[j] = if x[j] == 0.0 { 0.0 } else { x[j] };
            }
        }
        let rep_int = check_mip_feasibility(mip, &int_snapped, tol);
        if rep_int.feasible {
            return Some((int_snapped, rep_int.obj));
        }
    }

    None
}

/// Returns `true` if `candidate_obj` is strictly better than `incumbent_obj` by more than `eps`
/// under optimization sense `sense`.
#[inline]
pub fn is_better_obj(sense: Sense, candidate_obj: f64, incumbent_obj: f64, eps: f64) -> bool {
    if !candidate_obj.is_finite() {
        return false;
    }
    if !incumbent_obj.is_finite() {
        return true;
    }
    match sense {
        Sense::Min => candidate_obj < incumbent_obj - eps,
        Sense::Max => candidate_obj > incumbent_obj + eps,
    }
}

/// Returns `true` if `candidate_obj` is at least as good as `other_obj` (within `eps`).
#[inline]
pub fn is_at_least_as_good(sense: Sense, candidate_obj: f64, other_obj: f64, eps: f64) -> bool {
    if !candidate_obj.is_finite() {
        return false;
    }
    if !other_obj.is_finite() {
        return true;
    }
    match sense {
        Sense::Min => candidate_obj <= other_obj + eps,
        Sense::Max => candidate_obj >= other_obj - eps,
    }
}

/// Up-lock and down-lock counts per column of a `MipProblem`.
///
/// - `up[j]`: number of constraint sides that could become violated if `x_j` is increased.
/// - `down[j]`: number of constraint sides that could become violated if `x_j` is decreased.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VarLocks {
    pub up: Vec<u32>,
    pub down: Vec<u32>,
}

impl VarLocks {
    /// Computes exact up-locks and down-locks in `O(nnz)` time.
    pub fn compute(mip: &MipProblem) -> Self {
        let n = mip.n_cols();
        let mut up = vec![0u32; n];
        let mut down = vec![0u32; n];
        let (row_lo, row_hi) = mip.lp.all_row_bounds();

        for j in 0..n {
            let (rows, vals) = mip.lp.csc.col(j);
            let mut u = 0u32;
            let mut d = 0u32;
            for (&r, &a) in rows.iter().zip(vals.iter()) {
                if a == 0.0 {
                    continue;
                }
                let ri = r as usize;
                let has_hi = row_hi[ri].is_finite();
                let has_lo = row_lo[ri].is_finite();
                if a > 0.0 {
                    if has_hi {
                        u += 1;
                    }
                    if has_lo {
                        d += 1;
                    }
                } else {
                    if has_hi {
                        d += 1;
                    }
                    if has_lo {
                        u += 1;
                    }
                }
            }
            up[j] = u;
            down[j] = d;
        }

        Self { up, down }
    }
}
