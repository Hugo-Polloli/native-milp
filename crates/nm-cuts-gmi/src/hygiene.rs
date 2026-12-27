//! Numerical hygiene and conservative coefficient cleaning for MILP cutting planes.
//!
//! Every generated cut passes through `finalize_le_cut` before being returned to the
//! solver. Tiny coefficients are only removed when their removal can be compensated
//! conservatively using finite variable bounds so integer validity is never violated.

use nm_core::{Cut, CutKind, IndexedVec, MipProblem, RowSense};

/// Numerical hygiene settings shared by GMI and c-MIR cut generators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutHygieneConfig {
    /// Minimum Euclidean efficacy `violation(x_lp) / ||a||_2` required to accept a cut.
    pub min_efficacy: f64,
    /// Maximum allowed coefficient dynamism `max(|a_j|) / min(|a_j|)`.
    pub max_dynamic_range: f64,
    /// Safety margin added to the RHS (scaled by `max(1, ||a||_2, |rhs|)`) to absorb
    /// floating-point rounding so no valid integer solution is ever cut off.
    pub rhs_relax: f64,
    /// Absolute coefficient threshold below which coefficients are conservatively cleaned
    /// using finite variable bounds.
    pub clean_tol: f64,
    /// Maximum allowed absolute RHS magnitude after scaling.
    pub max_abs_rhs: f64,
    /// Maximum allowed nonzeros in a cut (0 means unlimited).
    pub max_nnz: usize,
    /// Whether to normalize accepted cuts to unit L2 norm (`||a||_2 == 1.0`).
    pub normalize: bool,
}

impl Default for CutHygieneConfig {
    fn default() -> Self {
        Self {
            min_efficacy: 1e-4,
            max_dynamic_range: 1e5,
            rhs_relax: 1e-9,
            clean_tol: 1e-9,
            max_abs_rhs: 1e12,
            max_nnz: 0,
            normalize: true,
        }
    }
}

/// Reason a candidate cut was discarded during numerical hygiene checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    NonFinite,
    Empty,
    TooDense,
    DynamicRange,
    LargeRhs,
    LowEfficacy,
}

/// Cleans, validates, normalizes, and relaxes a candidate `<=` cut stored in `accum`.
///
/// `max_contrib` (optional slice of length `n_cols`) tracks the largest magnitude summand
/// added to each column during back-substitution, allowing exact floating-point
/// cancellation residuals (`|c_j| <= 1e-14 * max_contrib[j]`) to be recognized safely.
///
/// For all other small coefficients (`|c_j| <= clean_tol` or below `max_c / max_dynamic_range`),
/// removal is ONLY performed when the variable has a finite bound on the conservative side:
/// - `c_j > 0`: requires finite `lower[j]`, relaxes `rhs -= c_j * lower[j]`.
/// - `c_j < 0`: requires finite `upper[j]`, relaxes `rhs -= c_j * upper[j]`.
/// If the required bound is infinite, the coefficient is kept intact so integer validity
/// is strictly preserved (and the dynamism check will reject the cut if unsafe).
pub fn finalize_le_cut(
    mip: &MipProblem,
    x_lp: &[f64],
    accum: &IndexedVec,
    max_contrib: Option<&[f64]>,
    mut rhs: f64,
    kind: CutKind,
    cfg: &CutHygieneConfig,
) -> Result<Cut, RejectReason> {
    if !rhs.is_finite() {
        return Err(RejectReason::NonFinite);
    }

    let lower = &mip.lp.lower;
    let upper = &mip.lp.upper;

    // Collect nonzero entries (checking finiteness) and track max/min coefficient magnitude.
    let mut entries: Vec<(u32, f64, f64)> = Vec::with_capacity(accum.nnz());
    let mut max_coeff = 0.0_f64;
    let mut min_raw_coeff = f64::INFINITY;
    let mut max_col = 0usize;
    let mut min_col = 0usize;

    for &idx in accum.indices() {
        let j = idx as usize;
        let v = accum.get(j);
        if !v.is_finite() {
            return Err(RejectReason::NonFinite);
        }
        if v == 0.0 {
            continue;
        }
        let av = v.abs();
        let cancel_scale = max_contrib.map_or(0.0, |mc| mc[j]);
        if av > max_coeff {
            max_coeff = av;
            max_col = j;
        }
        if av < min_raw_coeff {
            min_raw_coeff = av;
            min_col = j;
        }
        entries.push((idx, v, cancel_scale));
    }

    if entries.is_empty() || max_coeff <= 1e-12 {
        return Err(RejectReason::Empty);
    }

    // Adaptive high-dynamism guard: when a base LP row touching this cut already has
    // dynamic range > cfg.max_dynamic_range (e.g. ta1-UUM with 1.1e7 capacity rows),
    // safely allow dynamic range up to 1e6 without ever dropping uncompensated coefficients.
    let mut eff_max_dyn = cfg.max_dynamic_range;
    if cfg.max_dynamic_range > 0.0
        && cfg.max_dynamic_range < 1e6
        && min_raw_coeff > 0.0
        && (max_coeff / min_raw_coeff) > cfg.max_dynamic_range
        && mip_has_high_dynamism_rows(mip, &entries, max_col, min_col, cfg.max_dynamic_range)
    {
        eff_max_dyn = 1e6;
    }

    // Conservative cleaning of tiny coefficients, cancellation residuals, and
    // dynamism-violating small coefficients.
    // NEVER drop a nonzero coefficient without conservative finite-bound compensation:
    //   c_j > 0 and l_j finite (or row-implied finite lower bound): rhs <- rhs - c_j * l_j
    //   c_j < 0 and u_j finite (or row-implied finite upper bound): rhs <- rhs - c_j * u_j
    // If the required bound is infinite or non-finite, keep the entry intact so the
    // dynamism check rejects the cut cleanly.
    let dyn_floor = if eff_max_dyn > 0.0 {
        max_coeff / eff_max_dyn
    } else {
        0.0
    };
    let clean_thresh = cfg.clean_tol.max(1e-12 * max_coeff);

    let mut cleaned: Vec<(u32, f64)> = Vec::with_capacity(entries.len());
    for &(idx, v, cancel_scale) in &entries {
        let j = idx as usize;
        let av = v.abs();
        let is_cancel_noise = cancel_scale > 0.0 && av <= 1e-14 * cancel_scale;
        if is_cancel_noise || av <= clean_thresh || av < dyn_floor {
            if v > 0.0 {
                let l_opt = if lower[j].is_finite() {
                    Some(lower[j])
                } else {
                    derive_implied_col_bound(mip, j, false)
                };
                if let Some(l) = l_opt {
                    let next_rhs = rhs - v * l;
                    if next_rhs.is_finite() {
                        rhs = next_rhs;
                        continue;
                    }
                }
            } else {
                let u_opt = if upper[j].is_finite() {
                    Some(upper[j])
                } else {
                    derive_implied_col_bound(mip, j, true)
                };
                if let Some(u) = u_opt {
                    let next_rhs = rhs - v * u;
                    if next_rhs.is_finite() {
                        rhs = next_rhs;
                        continue;
                    }
                }
            }
            // Cannot clean conservatively without a finite bound; keep entry so
            // dynamism check rejects if numerically unsafe.
        }
        cleaned.push((idx, v));
    }

    if cleaned.is_empty() {
        return Err(RejectReason::Empty);
    }
    if cfg.max_nnz > 0 && cleaned.len() > cfg.max_nnz {
        return Err(RejectReason::TooDense);
    }

    // Sort indices ascending to ensure canonical Cut format.
    cleaned.sort_unstable_by_key(|&(idx, _)| idx);

    let mut min_a = f64::INFINITY;
    let mut max_a = 0.0_f64;
    let mut indices = Vec::with_capacity(cleaned.len());
    let mut coeffs = Vec::with_capacity(cleaned.len());
    for &(idx, v) in &cleaned {
        let av = v.abs();
        if av < min_a {
            min_a = av;
        }
        if av > max_a {
            max_a = av;
        }
        indices.push(idx);
        coeffs.push(v);
    }

    if max_a == 0.0 || !min_a.is_finite() {
        return Err(RejectReason::Empty);
    }
    if eff_max_dyn > 0.0 && (max_a / min_a) > eff_max_dyn {
        return Err(RejectReason::DynamicRange);
    }

    let mut cut = Cut::new(indices, coeffs, rhs, RowSense::Le, kind);
    if !cut.norm_l2.is_finite() || cut.norm_l2 <= 1e-12 {
        return Err(RejectReason::Empty);
    }

    // When accepted via the adaptive high-dynamism relaxation (> cfg.max_dynamic_range),
    // ensure every unit-normalized nonzero stays >= 1e-6 so Dual Simplex pivot tolerances
    // never suffer numerical cycling on extreme-range models like ta1-UUM.
    if cfg.max_dynamic_range > 0.0
        && eff_max_dyn > cfg.max_dynamic_range
        && (max_a / min_a) > cfg.max_dynamic_range
        && (min_a / cut.norm_l2) < 1e-6
    {
        return Err(RejectReason::DynamicRange);
    }

    if cfg.normalize {
        cut.scale_to_unit_norm();
    }

    // Conservative RHS relaxation to guard against floating-point rounding cutoffs.
    let scale = 1.0_f64.max(cut.norm_l2).max(cut.rhs.abs());
    cut.rhs += cfg.rhs_relax * scale;

    if !cut.rhs.is_finite() || cut.rhs.abs() > cfg.max_abs_rhs {
        return Err(RejectReason::LargeRhs);
    }

    let eff = cut.efficacy(x_lp);
    if !eff.is_finite() || eff < cfg.min_efficacy {
        return Err(RejectReason::LowEfficacy);
    }

    Ok(cut)
}

/// Checks whether `val` is an exact IEEE-754 integer within safe magnitude bounds.
#[inline]
pub fn is_exact_safe_int(val: f64) -> bool {
    val.is_finite() && val.abs() <= 1e12 && val == val.round()
}

/// Returns a safe integer lower bound for an integer variable with LP lower bound `l`.
///
/// Any integer `x >= l - 1e-6` is guaranteed to satisfy `x >= safe_int_lower(l)`.
#[inline]
pub fn safe_int_lower(l: f64) -> Option<f64> {
    if !l.is_finite() || l.abs() > 1e12 {
        return None;
    }
    let r = l.round();
    if (l - r).abs() <= 1e-9 {
        Some(r)
    } else {
        Some((l - 1e-5).ceil())
    }
}

/// Returns a safe integer upper bound for an integer variable with LP upper bound `u`.
///
/// Any integer `x <= u + 1e-6` is guaranteed to satisfy `x <= safe_int_upper(u)`.
#[inline]
pub fn safe_int_upper(u: f64) -> Option<f64> {
    if !u.is_finite() || u.abs() > 1e12 {
        return None;
    }
    let r = u.round();
    if (u - r).abs() <= 1e-9 {
        Some(r)
    } else {
        Some((u + 1e-5).floor())
    }
}

/// Checks whether any base LP row incident to the cut's extreme or active columns already has
/// coefficient dynamic range strictly greater than `threshold`.
fn mip_has_high_dynamism_rows(
    mip: &MipProblem,
    entries: &[(u32, f64, f64)],
    max_col: usize,
    min_col: usize,
    threshold: f64,
) -> bool {
    let n_rows = mip.n_rows();
    if n_rows == 0 {
        return false;
    }
    if let Some(csr) = mip.lp.csr() {
        let mut checked = 0usize;
        let check_col = |col: usize, checked: &mut usize| -> bool {
            let (col_rows, _) = mip.lp.csc.col(col);
            for &r_u32 in col_rows.iter().take(32) {
                if *checked >= 64 {
                    break;
                }
                *checked += 1;
                let (_, vals) = csr.row(r_u32 as usize);
                let mut rmin = f64::INFINITY;
                let mut rmax = 0.0_f64;
                for &v in vals {
                    let av = v.abs();
                    if av > 0.0 {
                        if av < rmin {
                            rmin = av;
                        }
                        if av > rmax {
                            rmax = av;
                        }
                    }
                }
                if rmin.is_finite() && rmin > 0.0 && (rmax / rmin) > threshold {
                    return true;
                }
            }
            false
        };
        if check_col(max_col, &mut checked) {
            return true;
        }
        if min_col != max_col && check_col(min_col, &mut checked) {
            return true;
        }
        for &(idx, _, _) in entries.iter().take(16) {
            let c = idx as usize;
            if c == max_col || c == min_col {
                continue;
            }
            if checked >= 64 {
                break;
            }
            if check_col(c, &mut checked) {
                return true;
            }
        }
        return false;
    }

    // Fallback when CSR is not materialized: inspect shared rows across the cut's columns in CSC.
    let mut row_ranges: Vec<(u32, f64, f64)> = Vec::new();
    for &(idx, _, _) in entries.iter().take(64) {
        let (col_rows, col_vals) = mip.lp.csc.col(idx as usize);
        for (&r_u32, &v) in col_rows.iter().zip(col_vals.iter()).take(32) {
            let av = v.abs();
            if av == 0.0 || !av.is_finite() {
                continue;
            }
            if let Some(slot) = row_ranges.iter_mut().find(|(r, _, _)| *r == r_u32) {
                if av < slot.1 {
                    slot.1 = av;
                }
                if av > slot.2 {
                    slot.2 = av;
                }
                if (slot.2 / slot.1) > threshold {
                    return true;
                }
            } else if row_ranges.len() < 64 {
                row_ranges.push((r_u32, av, av));
            }
        }
    }
    false
}

/// Derives a globally valid, conservative 1-row activity-implied finite upper (`need_upper`)
/// or lower (`!need_upper`) bound for column `col` when its explicit bound in `mip.lp` is infinite.
///
/// Only inspects base rows with `nnz <= 128` when CSR is available, padding the derived bound
/// outward with a strict floating-point safety envelope so integer validity is never compromised.
fn derive_implied_col_bound(mip: &MipProblem, col: usize, need_upper: bool) -> Option<f64> {
    let csr = mip.lp.csr()?;
    let (col_rows, col_vals) = mip.lp.csc.col(col);
    if col_rows.is_empty() || col_rows.len() > 64 {
        return None;
    }

    let lower = &mip.lp.lower;
    let upper = &mip.lp.upper;
    let mut best: Option<f64> = None;

    for (&r_u32, &a_rj) in col_rows.iter().zip(col_vals.iter()) {
        if !a_rj.is_finite() || a_rj.abs() <= 1e-12 {
            continue;
        }
        let r = r_u32 as usize;
        let (r_cols, r_vals) = csr.row(r);
        if r_cols.len() > 128 {
            continue;
        }
        let (row_lo, row_hi) = mip.lp.row_bounds(r);

        if need_upper {
            if a_rj > 0.0 && row_hi.is_finite() {
                // a_rj * x_j <= row_hi - sum_{k != j} a_rk * x_k <= row_hi - min_other
                let mut min_other = 0.0_f64;
                let mut abs_sum = 0.0_f64;
                let mut ok = true;
                for (&c_u32, &a_rk) in r_cols.iter().zip(r_vals.iter()) {
                    let k = c_u32 as usize;
                    if k == col || a_rk == 0.0 {
                        continue;
                    }
                    let b = if a_rk > 0.0 { lower[k] } else { upper[k] };
                    if !b.is_finite() {
                        ok = false;
                        break;
                    }
                    let term = a_rk * b;
                    if !term.is_finite() {
                        ok = false;
                        break;
                    }
                    min_other += term;
                    abs_sum += term.abs();
                }
                if ok && min_other.is_finite() {
                    let num = row_hi - min_other + 1e-11 * (row_hi.abs() + abs_sum + 1.0);
                    let u_cand = num / a_rj;
                    let u_safe = u_cand + 1e-9 * (1.0 + u_cand.abs());
                    if u_safe.is_finite()
                        && u_safe.abs() <= 1e12
                        && (!lower[col].is_finite() || u_safe >= lower[col] - 1e-9)
                    {
                        best = Some(best.map_or(u_safe, |b| b.min(u_safe)));
                    }
                }
            } else if a_rj < 0.0 && row_lo.is_finite() {
                // (-a_rj) * x_j <= sum_{k != j} a_rk * x_k - row_lo <= max_other - row_lo
                let mut max_other = 0.0_f64;
                let mut abs_sum = 0.0_f64;
                let mut ok = true;
                for (&c_u32, &a_rk) in r_cols.iter().zip(r_vals.iter()) {
                    let k = c_u32 as usize;
                    if k == col || a_rk == 0.0 {
                        continue;
                    }
                    let b = if a_rk > 0.0 { upper[k] } else { lower[k] };
                    if !b.is_finite() {
                        ok = false;
                        break;
                    }
                    let term = a_rk * b;
                    if !term.is_finite() {
                        ok = false;
                        break;
                    }
                    max_other += term;
                    abs_sum += term.abs();
                }
                if ok && max_other.is_finite() {
                    let num = max_other - row_lo + 1e-11 * (row_lo.abs() + abs_sum + 1.0);
                    let u_cand = num / (-a_rj);
                    let u_safe = u_cand + 1e-9 * (1.0 + u_cand.abs());
                    if u_safe.is_finite()
                        && u_safe.abs() <= 1e12
                        && (!lower[col].is_finite() || u_safe >= lower[col] - 1e-9)
                    {
                        best = Some(best.map_or(u_safe, |b| b.min(u_safe)));
                    }
                }
            }
        } else if a_rj > 0.0 && row_lo.is_finite() {
            // a_rj * x_j >= row_lo - max_other
            let mut max_other = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            let mut ok = true;
            for (&c_u32, &a_rk) in r_cols.iter().zip(r_vals.iter()) {
                let k = c_u32 as usize;
                if k == col || a_rk == 0.0 {
                    continue;
                }
                let b = if a_rk > 0.0 { upper[k] } else { lower[k] };
                if !b.is_finite() {
                    ok = false;
                    break;
                }
                let term = a_rk * b;
                if !term.is_finite() {
                    ok = false;
                    break;
                }
                max_other += term;
                abs_sum += term.abs();
            }
            if ok && max_other.is_finite() {
                let num = row_lo - max_other - 1e-11 * (row_lo.abs() + abs_sum + 1.0);
                let l_cand = num / a_rj;
                let l_safe = l_cand - 1e-9 * (1.0 + l_cand.abs());
                if l_safe.is_finite()
                    && l_safe.abs() <= 1e12
                    && (!upper[col].is_finite() || l_safe <= upper[col] + 1e-9)
                {
                    best = Some(best.map_or(l_safe, |b| b.max(l_safe)));
                }
            }
        } else if a_rj < 0.0 && row_hi.is_finite() {
            // (-a_rj) * x_j >= min_other - row_hi
            let mut min_other = 0.0_f64;
            let mut abs_sum = 0.0_f64;
            let mut ok = true;
            for (&c_u32, &a_rk) in r_cols.iter().zip(r_vals.iter()) {
                let k = c_u32 as usize;
                if k == col || a_rk == 0.0 {
                    continue;
                }
                let b = if a_rk > 0.0 { lower[k] } else { upper[k] };
                if !b.is_finite() {
                    ok = false;
                    break;
                }
                let term = a_rk * b;
                if !term.is_finite() {
                    ok = false;
                    break;
                }
                min_other += term;
                abs_sum += term.abs();
            }
            if ok && min_other.is_finite() {
                let num = min_other - row_hi - 1e-11 * (row_hi.abs() + abs_sum + 1.0);
                let l_cand = num / (-a_rj);
                let l_safe = l_cand - 1e-9 * (1.0 + l_cand.abs());
                if l_safe.is_finite()
                    && l_safe.abs() <= 1e12
                    && (!upper[col].is_finite() || l_safe <= upper[col] + 1e-9)
                {
                    best = Some(best.map_or(l_safe, |b| b.max(l_safe)));
                }
            }
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, LpProblem, Sense, VarType};

    fn dummy_mip(lower: Vec<f64>, upper: Vec<f64>) -> MipProblem {
        let n = lower.len();
        let lp = LpProblem {
            name: "hygiene_test".to_string(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![0.0; n],
            lower,
            upper,
            row_sense: Vec::new(),
            rhs: Vec::new(),
            range_val: Vec::new(),
            csc: CscMatrix::zeros(0, n),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        MipProblem::new(lp, vec![VarType::Integer; n]).unwrap()
    }

    #[test]
    fn conservative_cleaning_adjusts_rhs_safely_for_both_signs() {
        // 1.0 * x0 + 1e-10 * x1 - 1e-10 * x2 <= 0.5
        // bounds: x0 in [0, 1], x1 in [-100, 100], x2 in [-50, 200]
        let mip = dummy_mip(vec![0.0, -100.0, -50.0], vec![1.0, 100.0, 200.0]);
        let mut accum = IndexedVec::new(3);
        accum.set(0, 1.0);
        accum.set(1, 1e-10);
        accum.set(2, -1e-10);

        let x_lp = [0.7, 0.0, 0.0];
        let mut cfg = CutHygieneConfig::default();
        cfg.normalize = false;
        cfg.rhs_relax = 0.0;

        let cut = finalize_le_cut(&mip, &x_lp, &accum, None, 0.5, CutKind::Gmi, &cfg).unwrap();
        assert_eq!(cut.indices, vec![0]);
        assert_eq!(cut.coeffs, vec![1.0]);
        // rhs = 0.5 - 1e-10*(-100) - (-1e-10)*(200) = 0.5 + 1e-8 + 2e-8 = 0.5 + 3e-8
        assert!((cut.rhs - (0.5 + 3e-8)).abs() < 1e-15);
    }

    #[test]
    fn unbounded_tiny_coeff_is_never_dropped_unsafely() {
        // 1.0 * x0 - 1e-10 * x1 <= 0.5, with x1 upper bound = +inf.
        // Cannot drop -1e-10 * x1 safely, so dynamism (1e10 > 1e5) must reject the cut.
        let mip = dummy_mip(vec![0.0, 0.0], vec![1.0, f64::INFINITY]);
        let mut accum = IndexedVec::new(2);
        accum.set(0, 1.0);
        accum.set(1, -1e-10);
        let x_lp = [0.8, 0.0];
        let cfg = CutHygieneConfig::default();

        let err = finalize_le_cut(&mip, &x_lp, &accum, None, 0.5, CutKind::Gmi, &cfg).unwrap_err();
        assert_eq!(err, RejectReason::DynamicRange);
    }
}
