//! Primal Continuous Polish heuristic (`polish`).
//!
//! Given any integer-feasible or rounded candidate vector `x_cand`, fixes all integer and binary
//! variables to their rounded values and solves the remaining continuous LP to exact optimality
//! via [`LpOracle`]. Every returned solution is strictly verified via
//! `nm_heur_fast::verify_mip_feasible` (0 violations).

use std::time::Instant;

use nm_core::{Basis, LpStatus, MipProblem, Tolerances};
use nm_heur_fast::{
    effective_var_bounds, is_better_obj, polish_and_verify, verify_mip_feasible, LpOracle,
    LpOracleRequest,
};

use crate::prop::bounds_row_compatible;
use crate::{AdvHeuristicKind, AdvHeuristicResult, AdvHeuristicStats};

/// Configuration for [`polish_continuous`] and [`polish_fixed_integers`].
#[derive(Debug, Clone)]
pub struct PolishConfig {
    /// Maximum simplex iterations allowed for the continuous polish LP solve.
    pub lp_iter_limit: u64,
    /// Skip the LP call if fast row-activity bounds already prove the fixed integers infeasible.
    pub precheck_rows: bool,
    /// Numerical tolerances used for bound rounding and final feasibility verification.
    pub tol: Tolerances,
}

impl Default for PolishConfig {
    fn default() -> Self {
        Self {
            lp_iter_limit: 5_000,
            precheck_rows: true,
            tol: Tolerances::default(),
        }
    }
}

/// Output of an internal polish call that also hands back the warm-start basis for reuse in
/// local search or diving loops.
#[derive(Debug, Clone)]
pub struct PolishOutcome {
    pub result: Option<AdvHeuristicResult>,
    pub basis: Option<Basis>,
    pub lp_solves: u64,
    pub lp_iters: u64,
}

/// Fixes all integral/binary variables of `mip` to their nearest valid integer values derived from
/// `x_cand`, optimizes all continuous variables to exact optimality using `oracle`, and verifies
/// the resulting solution with `nm_heur_fast::verify_mip_feasible`.
///
/// Handles:
/// - Pure-integer / pure-binary problems (0 LP solves: directly snaps and verifies).
/// - Pure-LP problems (optimizes all continuous variables directly).
/// - `Sense::Min` and `Sense::Max`, `RowSense::Range`, negative/infinite bounds, and `obj_offset`.
/// - Fallback: if `x_cand` is already feasible and the LP solve hits an iteration limit or
///   numerical issue, returns the verified `x_cand` rather than discarding it.
pub fn polish_continuous(
    mip: &MipProblem,
    x_cand: &[f64],
    oracle: &mut dyn LpOracle,
    config: &PolishConfig,
) -> Option<AdvHeuristicResult> {
    polish_continuous_with_basis(mip, x_cand, oracle, None, config).result
}

/// Variant of [`polish_continuous`] accepting an optional warm-start basis and returning the
/// updated basis + LP telemetry for reuse across repeated polish calls.
pub fn polish_continuous_with_basis(
    mip: &MipProblem,
    x_cand: &[f64],
    oracle: &mut dyn LpOracle,
    warm_start: Option<&Basis>,
    config: &PolishConfig,
) -> PolishOutcome {
    let t0 = Instant::now();
    let n = mip.n_cols();
    let tol = &config.tol;

    if x_cand.len() != n || x_cand.iter().any(|v| !v.is_finite()) {
        return PolishOutcome {
            result: None,
            basis: warm_start.cloned(),
            lp_solves: 0,
            lp_iters: 0,
        };
    }

    // Check whether x_cand itself is already feasible so we can keep it as a fallback or baseline.
    let cand_verified = polish_and_verify(mip, x_cand, tol);

    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut has_continuous = false;

    for j in 0..n {
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        if lo > hi + tol.feas {
            return PolishOutcome {
                result: None,
                basis: warm_start.cloned(),
                lp_solves: 0,
                lp_iters: 0,
            };
        }
        if mip.var_types[j].is_integral() {
            let mut val = x_cand[j].round();
            if lo.is_finite() {
                val = val.max(lo);
            }
            if hi.is_finite() {
                val = val.min(hi);
            }
            if !val.is_finite() {
                return PolishOutcome {
                    result: None,
                    basis: warm_start.cloned(),
                    lp_solves: 0,
                    lp_iters: 0,
                };
            }
            if val == -0.0 {
                val = 0.0;
            }
            lower.push(val);
            upper.push(val);
        } else {
            has_continuous = true;
            lower.push(lo);
            upper.push(hi);
        }
    }

    // Pure-integer / pure-binary problem: no continuous variables left to optimize.
    if !has_continuous {
        let res = polish_and_verify(mip, &lower, tol)
            .filter(|(x, _)| verify_mip_feasible(mip, x, tol))
            .map(|(primal, obj)| AdvHeuristicResult {
                kind: AdvHeuristicKind::ContinuousPolish,
                primal,
                obj,
                stats: AdvHeuristicStats {
                    elapsed_us: t0.elapsed().as_micros() as u64,
                    ..AdvHeuristicStats::default()
                },
            });
        return PolishOutcome {
            result: res,
            basis: warm_start.cloned(),
            lp_solves: 0,
            lp_iters: 0,
        };
    }

    let mut outcome = polish_fixed_integers(mip, &lower, &upper, oracle, warm_start, config);

    // If LP polish did not beat (or failed to match) an already-feasible `x_cand`, retain `x_cand`.
    if let Some((cx, cobj)) = cand_verified {
        if verify_mip_feasible(mip, &cx, tol) {
            let keep_cand = match &outcome.result {
                None => true,
                Some(res) => is_better_obj(mip.lp.sense, cobj, res.obj, 1e-9),
            };
            if keep_cand {
                outcome.result = Some(AdvHeuristicResult {
                    kind: AdvHeuristicKind::ContinuousPolish,
                    primal: cx,
                    obj: cobj,
                    stats: AdvHeuristicStats {
                        lp_solves: outcome.lp_solves,
                        lp_iters: outcome.lp_iters,
                        elapsed_us: t0.elapsed().as_micros() as u64,
                        ..AdvHeuristicStats::default()
                    },
                });
            }
        }
    }

    outcome
}

/// Optimizes continuous variables given explicit working variable bounds `(lower, upper)` where
/// all integral/binary variables are already fixed (`lower[j] == upper[j]` integral).
///
/// Verifies every returned solution with `nm_heur_fast::verify_mip_feasible`.
pub fn polish_fixed_integers(
    mip: &MipProblem,
    lower: &[f64],
    upper: &[f64],
    oracle: &mut dyn LpOracle,
    warm_start: Option<&Basis>,
    config: &PolishConfig,
) -> PolishOutcome {
    let t0 = Instant::now();
    let n = mip.n_cols();
    let tol = &config.tol;

    if lower.len() != n || upper.len() != n {
        return PolishOutcome {
            result: None,
            basis: warm_start.cloned(),
            lp_solves: 0,
            lp_iters: 0,
        };
    }

    // Verify all integral variables are fixed to valid integers within problem bounds,
    // and ensure continuous bounds stay intersected with the original problem bounds.
    let mut eff_lo = Vec::with_capacity(n);
    let mut eff_hi = Vec::with_capacity(n);
    let mut has_free_cont = false;

    for j in 0..n {
        if lower[j].is_nan() || upper[j].is_nan() {
            return PolishOutcome {
                result: None,
                basis: warm_start.cloned(),
                lp_solves: 0,
                lp_iters: 0,
            };
        }
        let (orig_lo, orig_hi) = effective_var_bounds(mip, j, tol);
        let lo = lower[j].max(orig_lo);
        let hi = upper[j].min(orig_hi);
        if lo.is_nan()
            || hi.is_nan()
            || lo == f64::INFINITY
            || hi == f64::NEG_INFINITY
            || lo > hi + tol.feas
        {
            return PolishOutcome {
                result: None,
                basis: warm_start.cloned(),
                lp_solves: 0,
                lp_iters: 0,
            };
        }
        if mip.var_types[j].is_integral() {
            if hi - lo > tol.int {
                return PolishOutcome {
                    result: None,
                    basis: warm_start.cloned(),
                    lp_solves: 0,
                    lp_iters: 0,
                };
            }
            let r = (0.5 * (lo + hi)).round();
            if r < orig_lo - tol.feas || r > orig_hi + tol.feas || !r.is_finite() {
                return PolishOutcome {
                    result: None,
                    basis: warm_start.cloned(),
                    lp_solves: 0,
                    lp_iters: 0,
                };
            }
            let v = if r == -0.0 { 0.0 } else { r };
            eff_lo.push(v);
            eff_hi.push(v);
        } else {
            let clamped_lo = lo.min(hi);
            let clamped_hi = hi.max(lo);
            if !clamped_lo.is_finite()
                || !clamped_hi.is_finite()
                || (clamped_hi - clamped_lo) > tol.feas
            {
                has_free_cont = true;
            }
            eff_lo.push(clamped_lo);
            eff_hi.push(clamped_hi);
        }
    }

    if !has_free_cont {
        // Every variable is already fixed! Verify directly with 0 LP solves.
        let res = polish_and_verify(mip, &eff_lo, tol)
            .filter(|(x, _)| verify_mip_feasible(mip, x, tol))
            .map(|(primal, obj)| AdvHeuristicResult {
                kind: AdvHeuristicKind::ContinuousPolish,
                primal,
                obj,
                stats: AdvHeuristicStats {
                    elapsed_us: t0.elapsed().as_micros() as u64,
                    ..AdvHeuristicStats::default()
                },
            });
        return PolishOutcome {
            result: res,
            basis: warm_start.cloned(),
            lp_solves: 0,
            lp_iters: 0,
        };
    }

    if config.precheck_rows && !bounds_row_compatible(mip, &eff_lo, &eff_hi, tol) {
        return PolishOutcome {
            result: None,
            basis: warm_start.cloned(),
            lp_solves: 0,
            lp_iters: 0,
        };
    }

    let req = LpOracleRequest {
        lower: &eff_lo,
        upper: &eff_hi,
        obj_override: None,
        sense_override: None,
        iter_limit: config.lp_iter_limit,
        warm_start,
    };
    let sol = oracle.solve_lp(&req);
    let lp_iters = sol.iterations;
    let out_basis = sol.basis.or_else(|| warm_start.cloned());

    if sol.status != LpStatus::Optimal || sol.primal.len() != n {
        return PolishOutcome {
            result: None,
            basis: out_basis,
            lp_solves: 1,
            lp_iters,
        };
    }

    let verified = polish_and_verify(mip, &sol.primal, tol)
        .filter(|(x, _)| verify_mip_feasible(mip, x, tol))
        .map(|(primal, obj)| AdvHeuristicResult {
            kind: AdvHeuristicKind::ContinuousPolish,
            primal,
            obj,
            stats: AdvHeuristicStats {
                lp_solves: 1,
                lp_iters,
                elapsed_us: t0.elapsed().as_micros() as u64,
                ..AdvHeuristicStats::default()
            },
        });

    PolishOutcome {
        result: verified,
        basis: out_basis,
        lp_solves: 1,
        lp_iters,
    }
}
