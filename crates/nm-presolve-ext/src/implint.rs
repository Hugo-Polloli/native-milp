//! Implicit integer variable detection and optional integrality upgrade.
//!
//! Identifies continuous variables guaranteed to take integer values in every feasible MIP
//! solution via iterative fixed-point propagation over equality rows:
//! if a continuous variable `x_c` appears with coefficient `+/-1` (or exact divisor) in an
//! equality row where all other non-fixed variables are integral (or already implicit-int)
//! with integer coefficients and integer RHS, then `x_c` is marked `impl_int`.
//!
//! Optionally tightens fractional bounds on implicit-int variables (`ceil(lb)` / `floor(ub)`)
//! and/or upgrades `VarType::Continuous` to `VarType::Integer` (or `VarType::Binary` if bounds
//! lie in `[0, 1]`) for stronger GMI/MIR cuts without breaking variable bounds.

use nm_core::{MipProblem, Tolerances, VarType, ZERO_TOL};

/// Configuration for implicit integer detection.
#[derive(Debug, Clone)]
pub struct ImplIntConfig {
    /// Also detect implicit integers in equality rows where `|a_{r,c}| != 1` if every other
    /// coefficient and RHS divides cleanly by `a_{r,c}` to exact integers.
    pub allow_scaled_eq_rows: bool,
    /// Maximum row length inspected for scaled equality rows (`|a_{r,c}| != 1`).
    pub max_scaled_row_nnz: usize,
    /// Tighten fractional lower/upper bounds of detected implicit integers (`ceil(lb)`, `floor(ub)`).
    pub tighten_bounds: bool,
    /// Upgrade detected implicit-integer variables from `Continuous` to `Integer` / `Binary`.
    /// Disabled by default so callers keep `impl_int` as metadata unless explicitly requested.
    pub upgrade_var_types: bool,
    /// Integrality check tolerance for coefficients and RHS ratios.
    pub coeff_int_tol: f64,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for ImplIntConfig {
    fn default() -> Self {
        Self {
            allow_scaled_eq_rows: true,
            max_scaled_row_nnz: 256,
            tighten_bounds: true,
            upgrade_var_types: false,
            coeff_int_tol: 1e-10,
            tol: Tolerances::default(),
        }
    }
}

/// Statistics collected by implicit integer detection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImplIntStats {
    pub infeasible: bool,
    pub detected: usize,
    pub bounds_tightened: usize,
    pub upgraded: usize,
}

/// Result of implicit integer detection on a `MipProblem`.
#[derive(Debug, Clone)]
pub struct ImplIntResult {
    pub infeasible: bool,
    /// Per-column flag: `true` iff column `j` was `VarType::Continuous` and proven implicitly integral.
    pub impl_int: Vec<bool>,
    pub stats: ImplIntStats,
}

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

#[inline]
fn is_exact_int(val: f64, tol: f64) -> bool {
    val.is_finite() && val.abs() <= 1e12 && (val - val.round()).abs() <= tol * val.abs().max(1.0)
}

#[inline]
fn is_fixed_for_coeff(mip: &MipProblem, j: usize, coeff_abs: f64, target_abs: f64) -> bool {
    let lb = mip.lp.lower[j];
    let ub = mip.lp.upper[j];
    lb.is_finite()
        && ub.is_finite()
        && (ub - lb).abs() <= 1e-12
        && (ub - lb).abs() * coeff_abs <= 1e-12 * target_abs.max(1.0)
}

/// Detects all implicit integer variables in `mip` via O(nnz) fixed-point queue propagation.
/// Does not mutate `mip`.
pub fn detect_impl_int(mip: &MipProblem, config: &ImplIntConfig) -> ImplIntResult {
    let m = mip.n_rows();
    let n = mip.n_cols();
    let mut impl_int = vec![false; n];
    let mut stats = ImplIntStats::default();

    if m == 0
        || n == 0
        || mip.var_types.len() != n
        || mip.lp.lower.len() != n
        || mip.lp.upper.len() != n
    {
        return ImplIntResult {
            infeasible: false,
            impl_int,
            stats,
        };
    }

    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    let mut known_int: Vec<bool> = (0..n).map(|j| mip.var_types[j].is_integral()).collect();
    let mut row_width = vec![0.0f64; m];

    // Pre-screen equality rows and count unknown non-fixed continuous variables per row.
    let mut is_eq_row = vec![false; m];
    let mut row_rhs_eq = vec![0.0f64; m];
    let mut non_int_count = vec![0usize; m];
    let mut queue: Vec<usize> = Vec::new();
    let mut in_queue = vec![false; m];

    for r in 0..m {
        let (lo, hi) = mip.lp.row_bounds(r);
        if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() > ZERO_TOL {
            continue;
        }
        let (cols, vals) = csr.row(r);
        if cols.is_empty() {
            continue;
        }
        // Reject any row containing tiny nonzero coefficients (never silently drop a term).
        if vals.iter().any(|&v| v != 0.0 && v.abs() <= ZERO_TOL) {
            continue;
        }
        is_eq_row[r] = true;
        row_rhs_eq[r] = 0.5 * (lo + hi);
        row_width[r] = (hi - lo).abs();

        let mut cnt = 0usize;
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            if v == 0.0 {
                continue;
            }
            let c = c_u32 as usize;
            if !known_int[c] && !is_fixed_for_coeff(mip, c, v.abs(), 1.0) {
                cnt += 1;
            }
        }
        non_int_count[r] = cnt;
        if cnt == 1 {
            queue.push(r);
            in_queue[r] = true;
        }
    }

    let mut head = 0usize;
    while head < queue.len() {
        let r = queue[head];
        head += 1;
        in_queue[r] = false;

        if non_int_count[r] != 1 {
            continue;
        }

        let (cols, vals) = csr.row(r);
        // Find the unique non-fixed, not-yet-integral variable in equality row `r`.
        let mut target_col = None;
        let mut target_coeff = 0.0f64;
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            if v == 0.0 {
                continue;
            }
            let c = c_u32 as usize;
            if !known_int[c] && !is_fixed_for_coeff(mip, c, v.abs(), 1.0) {
                if target_col.is_some() {
                    target_col = None;
                    break;
                }
                target_col = Some(c);
                target_coeff = v;
            }
        }

        let Some(c_target) = target_col else {
            continue;
        };

        let abs_a = target_coeff.abs();
        if row_width[r] > 1e-12 * abs_a {
            continue;
        }
        // Require EXACT `+/-1.0` for the unit fast path; any approximate `1 + eps` must go
        // through exact division / FMA residual checking so unbounded integer variables cannot
        // amplify `eps`.
        let is_unit = abs_a == 1.0;
        if !is_unit {
            if !config.allow_scaled_eq_rows
                || cols.len() > config.max_scaled_row_nnz
                || !(1e-4..=1e4).contains(&abs_a)
            {
                continue;
            }
        }

        // Fold fixed variables into RHS with Neumaier compensated accumulation and track
        // absolute magnitude sum + exact FMA ratio residuals.
        let mut adj_rhs_sum = row_rhs_eq[r];
        let mut adj_rhs_comp = 0.0f64;
        let mut rhs_abs_sum = row_rhs_eq[r].abs();
        let mut max_fractional_err = 0.0f64;
        let mut all_valid = true;
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            if v == 0.0 {
                continue;
            }
            let c = c_u32 as usize;
            if c == c_target {
                continue;
            }
            if !known_int[c] {
                if is_fixed_for_coeff(mip, c, v.abs(), abs_a) {
                    let fx = 0.5 * (mip.lp.lower[c] + mip.lp.upper[c]);
                    let term = -v * fx;
                    neumaier_add(&mut adj_rhs_sum, &mut adj_rhs_comp, term);
                    rhs_abs_sum += term.abs();
                    max_fractional_err +=
                        (mip.lp.upper[c] - mip.lp.lower[c]).abs() * v.abs() / abs_a;
                    continue;
                }
                all_valid = false;
                break;
            }
            if is_fixed_for_coeff(mip, c, v.abs(), abs_a) {
                let fx = 0.5 * (mip.lp.lower[c] + mip.lp.upper[c]);
                let term = -v * fx;
                neumaier_add(&mut adj_rhs_sum, &mut adj_rhs_comp, term);
                rhs_abs_sum += term.abs();
                continue;
            }
            let ratio = if is_unit { v } else { v / target_coeff };
            if !is_exact_int(ratio, config.coeff_int_tol) {
                all_valid = false;
                break;
            }
            let k = ratio.round();
            let exact_resid = if is_unit {
                v - k
            } else {
                target_coeff.mul_add(-k, v)
            };
            if exact_resid != 0.0 {
                let lb = mip.lp.lower[c];
                let ub = mip.lp.upper[c];
                if !lb.is_finite() || !ub.is_finite() {
                    // Never accept a non-exact integer ratio on an unbounded variable.
                    all_valid = false;
                    break;
                }
                max_fractional_err += (exact_resid.abs() / abs_a) * lb.abs().max(ub.abs());
            }
        }
        if !all_valid {
            continue;
        }

        // Guard against catastrophic cancellation in folded fixed terms on the RHS.
        if rhs_abs_sum > 1e12 * abs_a {
            continue;
        }
        max_fractional_err += 1e-13 * rhs_abs_sum / abs_a;

        let adj_rhs = adj_rhs_sum + adj_rhs_comp;
        let rhs_ratio = if is_unit {
            adj_rhs
        } else {
            adj_rhs / target_coeff
        };
        if !is_exact_int(rhs_ratio, config.coeff_int_tol) {
            continue;
        }
        let rhs_k = rhs_ratio.round();
        let rhs_resid = if is_unit {
            adj_rhs - rhs_k
        } else {
            target_coeff.mul_add(-rhs_k, adj_rhs)
        };
        let rhs_err = rhs_resid.abs() / abs_a;
        if max_fractional_err + rhs_err > 1e-9 {
            continue;
        }

        // Proven: `x[c_target]` must be integral in every feasible MIP solution!
        impl_int[c_target] = true;
        known_int[c_target] = true;
        stats.detected += 1;

        // Propagate to other equality rows containing `c_target`.
        let (inc_rows, inc_vals) = mip.lp.csc.col(c_target);
        for (&r2_u32, &v2) in inc_rows.iter().zip(inc_vals.iter()) {
            if v2 == 0.0 {
                continue;
            }
            let r2 = r2_u32 as usize;
            if is_eq_row[r2] && non_int_count[r2] > 0 {
                non_int_count[r2] -= 1;
                if non_int_count[r2] == 1 && !in_queue[r2] {
                    queue.push(r2);
                    in_queue[r2] = true;
                }
            }
        }
    }

    ImplIntResult {
        infeasible: false,
        impl_int,
        stats,
    }
}

/// Detects implicit integers in `mip`, optionally tightens their fractional bounds
/// (checking for infeasibility), and optionally upgrades their `VarType` for GMI/MIR strength.
pub fn apply_impl_int(mip: &mut MipProblem, config: &ImplIntConfig) -> ImplIntResult {
    let mut res = detect_impl_int(mip, config);
    if res.stats.detected == 0 {
        return res;
    }

    let feas = config.tol.feas;
    let round_tol = 0.1 * feas;

    if config.tighten_bounds {
        for (j, &is_ii) in res.impl_int.iter().enumerate() {
            if !is_ii {
                continue;
            }
            let old_lo = mip.lp.lower[j];
            let old_hi = mip.lp.upper[j];
            let new_lo = if old_lo.is_finite() {
                (old_lo - round_tol).ceil()
            } else {
                old_lo
            };
            let new_hi = if old_hi.is_finite() {
                (old_hi + round_tol).floor()
            } else {
                old_hi
            };
            if new_lo > new_hi + feas {
                res.infeasible = true;
                res.stats.infeasible = true;
                return res;
            }
            let final_lo = new_lo.max(old_lo);
            let final_hi = new_hi.min(old_hi);
            if final_lo > final_hi {
                // Only possible if within feas of each other; snap to nearest integer if valid.
                let v = final_lo.round();
                if v >= old_lo - feas && v <= old_hi + feas {
                    mip.lp.lower[j] = v;
                    mip.lp.upper[j] = v;
                    res.stats.bounds_tightened += 1;
                } else {
                    res.infeasible = true;
                    res.stats.infeasible = true;
                    return res;
                }
            } else if final_lo > old_lo + feas || final_hi < old_hi - feas {
                mip.lp.lower[j] = final_lo;
                mip.lp.upper[j] = final_hi;
                res.stats.bounds_tightened += 1;
            }
        }
    }

    if config.upgrade_var_types {
        res.stats.upgraded = upgrade_impl_int_vars(mip, &res.impl_int, &config.tol);
    }

    res
}

/// Upgrades marked implicit-integer continuous variables to `VarType::Integer` (or `VarType::Binary`
/// when bounds already lie in `[0, 1]`) without relaxing or breaking any variable bounds.
///
/// Returns the number of variables upgraded.
pub fn upgrade_impl_int_vars(mip: &mut MipProblem, impl_int: &[bool], tol: &Tolerances) -> usize {
    let n = mip.n_cols();
    if impl_int.len() != n
        || mip.var_types.len() != n
        || mip.lp.lower.len() != n
        || mip.lp.upper.len() != n
    {
        return 0;
    }
    let bound_tol = 0.1 * tol.feas;
    let mut upgraded = 0usize;
    for (j, &is_ii) in impl_int.iter().enumerate() {
        if !is_ii || mip.var_types[j] != VarType::Continuous {
            continue;
        }
        let lb = mip.lp.lower[j];
        let ub = mip.lp.upper[j];
        if lb.is_finite() && ub.is_finite() && lb >= -bound_tol && ub <= 1.0 + bound_tol {
            mip.lp.lower[j] = lb.max(0.0);
            mip.lp.upper[j] = ub.min(1.0);
            mip.var_types[j] = VarType::Binary;
        } else {
            mip.var_types[j] = VarType::Integer;
        }
        upgraded += 1;
    }
    upgraded
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, LpProblem, RowSense, Sense, Triplet};

    #[test]
    fn detects_chained_implicit_integers_and_tightens_bounds() {
        // x0, x1: Binary; s0, s1, c_free: Continuous
        // r0: x0 + 2*x1 - s0 == 1      -> s0 is impl_int!
        // r1: s0 + x1 + s1 == 3        -> s1 is impl_int (chained from s0)!
        // r2: 0.5*x0 + c_free == 1.0   -> c_free is NOT impl_int (non-integer coeff 0.5)!
        // Bounds: s0 in [0.2, 2.8] -> tightened to [1.0, 2.0]!
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(0, 2, -1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 3, 1.0),
            Triplet::new(2, 0, 0.5),
            Triplet::new(2, 4, 1.0),
        ];
        let lp = LpProblem {
            name: "implint_chain".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0; 5],
            lower: vec![0.0, 0.0, 0.2, 0.0, 0.0],
            upper: vec![1.0, 1.0, 2.8, 10.0, 10.0],
            row_sense: vec![RowSense::Eq; 3],
            rhs: vec![1.0, 3.0, 1.0],
            range_val: vec![0.0; 3],
            csc: CscMatrix::from_triplets(3, 5, &triplets).unwrap(),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mut mip = MipProblem::new(
            lp,
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
            ],
        )
        .unwrap();

        let res = apply_impl_int(&mut mip, &ImplIntConfig::default());
        assert!(!res.infeasible);
        assert_eq!(res.impl_int, vec![false, false, true, true, false]);
        assert_eq!(res.stats.detected, 2);
        assert_eq!(res.stats.bounds_tightened, 1);
        assert_eq!(mip.lp.lower[2], 1.0);
        assert_eq!(mip.lp.upper[2], 2.0);
        // Metadata only by default.
        assert_eq!(mip.var_types[2], VarType::Continuous);

        // Optional upgrade works cleanly without breaking bounds.
        let upgraded = upgrade_impl_int_vars(&mut mip, &res.impl_int, &Tolerances::default());
        assert_eq!(upgraded, 2);
        assert_eq!(mip.var_types[2], VarType::Integer);
        assert_eq!(mip.var_types[3], VarType::Integer);
    }

    #[test]
    fn detects_infeasibility_from_empty_integer_interval() {
        // x0: Binary, s0: Continuous in [0.2, 0.8], x0 - s0 == 0 -> s0 impl_int in empty [1, 0]!
        let lp = LpProblem {
            name: "implint_infeas".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0, 1.0],
            lower: vec![0.0, 0.2],
            upper: vec![1.0, 0.8],
            row_sense: vec![RowSense::Eq],
            rhs: vec![0.0],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, -1.0)])
                .unwrap(),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mut mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Continuous]).unwrap();
        let res = apply_impl_int(&mut mip, &ImplIntConfig::default());
        assert!(res.infeasible);
    }
}
