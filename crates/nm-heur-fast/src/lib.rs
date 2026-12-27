//! Fast primal heuristics for `native-milp`:
//! - Lock-based rounding, up/down lock repair, and Wallace (2010) ZI-rounding (`rounding`).
//! - Incremental domain propagation and propagation-guided diving heuristics (`diving`).
//! - Classic and Objective Feasibility Pump 2.0 with constraint propagation (`feas_pump`).
//! - Exact internal feasibility verification (`verify`) ensuring no heuristic ever returns an
//!   infeasible incumbent.
//!
//! Zero external crate dependencies (`nm-core` and `std` only).

pub mod diving;
pub mod feas_pump;
pub mod rounding;
pub mod verify;

#[cfg(test)]
mod test_lp;

use nm_core::{Basis, LpSolution, LpStatus, MipProblem, Sense, Tolerances};

pub use diving::{
    run_diving, run_diving_suite, DiveStrategy, DivingConfig, DomainPropagator, PropagationError,
    PseudocostInfo,
};
pub use feas_pump::{
    classic_feasibility_pump, feasibility_pump, objective_feasibility_pump, FeasPumpConfig,
};
pub use rounding::{
    lock_rounding, run_rounding_suite, simple_rounding, zi_rounding, RoundingConfig,
};
pub use verify::{
    check_mip_feasibility, effective_var_bounds, is_at_least_as_good, is_better_obj,
    polish_and_verify, verify_mip_feasible, FeasibilityReport, VarLocks,
};

/// Request passed to an [`LpOracle`] for a modified-bounds / modified-objective LP solve.
#[derive(Debug, Clone)]
pub struct LpOracleRequest<'a> {
    /// Modified variable lower bounds (length `n_cols`).
    pub lower: &'a [f64],
    /// Modified variable upper bounds (length `n_cols`).
    pub upper: &'a [f64],
    /// Optional replacement objective coefficients (length `n_cols`).
    /// When `None`, the oracle uses the underlying problem's `lp.obj`.
    pub obj_override: Option<&'a [f64]>,
    /// Optional replacement optimization sense.
    /// When `None`, the oracle uses the underlying problem's `lp.sense`.
    pub sense_override: Option<Sense>,
    /// Maximum simplex/barrier iterations allowed for this solve call.
    pub iter_limit: u64,
    /// Optional warm-start basis from a prior LP solve.
    pub warm_start: Option<&'a Basis>,
}

/// Target integer value and weight for an L1-distance projection term `weight * |x_col - target|`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L1Target {
    pub col: usize,
    pub target: f64,
    pub weight: f64,
}

/// Decoupled LP solver interface consumed by diving and Feasibility Pump heuristics.
///
/// Implementors wrap the problem matrix/constraints internally and solve modified LPs
/// given new variable bounds, an optional objective override, an iteration limit, and an
/// optional warm-start basis. In Generation 2 this wraps Pod B's Dual Simplex solver directly.
pub trait LpOracle {
    /// Solves the LP relaxation with the requested bounds, optional objective override,
    /// and bounded iteration budget.
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution;

    /// Solves the blended L1-distance projection LP used by Feasibility Pump 2.0:
    ///
    /// `min sum_{t in targets} t.weight * |x_{t.col} - t.target| + obj_weight^T x`
    ///
    /// subject to `lower <= x <= upper` and the problem's linear constraints.
    ///
    /// The default implementation requires only [`LpOracle::solve_lp`]:
    /// - For every target at a bound (`target <= lower` or `target >= upper`, which covers 100% of
    ///   binary variables and all boundary-valued general integers), `|x_j - target|` is exact and
    ///   purely linear.
    /// - For any strictly interior general-integer target (`lower < target < upper`), the default
    ///   clamps the variable to the side of `reference_primal` (preserving feasibility of
    ///   `reference_primal` while preventing overshoot past `target`), falling back to an unclamped
    ///   subgradient LP if the clamped LP is infeasible or fails.
    ///
    /// Oracles that support adding auxiliary `d_j >= |x_j - target_j|` variables can override this
    /// method for exact global piecewise-linear L1 projection on interior general integers.
    fn solve_l1_projection(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        targets: &[L1Target],
        linear_obj: &[f64],
        reference_primal: Option<&[f64]>,
        iter_limit: u64,
        warm_start: Option<&Basis>,
    ) -> LpSolution {
        let n = lower.len();
        let mut eff_obj = linear_obj.to_vec();
        let mut clamped_lo = lower.to_vec();
        let mut clamped_hi = upper.to_vec();
        let mut any_clamped = false;

        for t in targets {
            let j = t.col;
            if j >= n || t.weight == 0.0 {
                continue;
            }
            let lo = lower[j];
            let hi = upper[j];
            if lo.is_finite() && t.target <= lo + 1e-9 {
                // x_j >= lo >= target => |x_j - target| = x_j - target
                eff_obj[j] += t.weight;
            } else if hi.is_finite() && t.target >= hi - 1e-9 {
                // x_j <= hi <= target => |x_j - target| = target - x_j
                eff_obj[j] -= t.weight;
            } else {
                // Strictly interior general integer target.
                let ref_val = reference_primal
                    .and_then(|r| r.get(j).copied())
                    .unwrap_or(t.target);
                if ref_val >= t.target {
                    clamped_lo[j] = clamped_lo[j].max(t.target);
                    eff_obj[j] += t.weight;
                    any_clamped = true;
                } else {
                    clamped_hi[j] = clamped_hi[j].min(t.target);
                    eff_obj[j] -= t.weight;
                    any_clamped = true;
                }
            }
        }

        let req = LpOracleRequest {
            lower: &clamped_lo,
            upper: &clamped_hi,
            obj_override: Some(&eff_obj),
            sense_override: Some(Sense::Min),
            iter_limit,
            warm_start,
        };
        let sol = self.solve_lp(&req);
        if sol.status == LpStatus::Optimal || !any_clamped {
            return sol;
        }

        // Fallback without interior clamping if clamping caused infeasibility (e.g. stale reference).
        let fallback_req = LpOracleRequest {
            lower,
            upper,
            obj_override: Some(&eff_obj),
            sense_override: Some(Sense::Min),
            iter_limit,
            warm_start: None,
        };
        self.solve_lp(&fallback_req)
    }
}

/// Identifier of which fast primal heuristic produced a solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeuristicKind {
    AlreadyIntegral,
    SimpleRounding,
    LockRounding,
    ZiRounding,
    Diving(DiveStrategy),
    FeasibilityPump,
}

/// Execution telemetry for a heuristic run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeuristicStats {
    pub lp_solves: u64,
    pub lp_iters: u64,
    pub propagations: u64,
    pub backtracks: u64,
    pub fp_iters: u64,
    pub fp_restarts: u64,
    pub repair_steps: u64,
}

/// Verified feasible MIP incumbent produced by a primal heuristic.
#[derive(Debug, Clone)]
pub struct HeuristicResult {
    pub kind: HeuristicKind,
    pub primal: Vec<f64>,
    pub obj: f64,
    pub stats: HeuristicStats,
}

/// Configuration for running the complete fast primal heuristic portfolio at a node or root.
#[derive(Debug, Clone)]
pub struct FastHeuristicsConfig {
    pub run_rounding: bool,
    pub run_diving: bool,
    pub run_feas_pump: bool,
    pub rounding: RoundingConfig,
    pub diving: DivingConfig,
    pub feas_pump: FeasPumpConfig,
    pub diving_strategies: Vec<DiveStrategy>,
    pub tol: Tolerances,
}

impl Default for FastHeuristicsConfig {
    fn default() -> Self {
        Self {
            run_rounding: true,
            run_diving: true,
            run_feas_pump: true,
            rounding: RoundingConfig::default(),
            diving: DivingConfig::default(),
            feas_pump: FeasPumpConfig::default(),
            diving_strategies: vec![
                DiveStrategy::Fractional,
                DiveStrategy::Coefficient,
                DiveStrategy::Objective,
                DiveStrategy::Guided,
                DiveStrategy::Linesearch,
            ],
            tol: Tolerances::default(),
        }
    }
}

/// Runs the configured portfolio of fast primal heuristics (rounding, diving, Feasibility Pump 2.0)
/// and returns the best verified feasible solution found (or `None` if none succeeded).
///
/// Every returned solution is guaranteed to pass [`verify_mip_feasible`].
pub fn run_fast_heuristics(
    mip: &MipProblem,
    x_lp: &[f64],
    incumbent: Option<&[f64]>,
    x_root: Option<&[f64]>,
    pseudocosts: Option<&PseudocostInfo>,
    oracle: &mut dyn LpOracle,
    config: &FastHeuristicsConfig,
) -> Option<HeuristicResult> {
    let mut best: Option<HeuristicResult> = None;
    let mut best_primal_buf: Vec<f64> = Vec::new();
    let mut best_obj = match mip.lp.sense {
        Sense::Min => f64::INFINITY,
        Sense::Max => f64::NEG_INFINITY,
    };

    if let Some(inc) = incumbent {
        if let Some((clean, obj)) = polish_and_verify(mip, inc, &config.tol) {
            best_obj = obj;
            best_primal_buf = clean;
        }
    }

    let update_best = |cand: Option<HeuristicResult>,
                       best: &mut Option<HeuristicResult>,
                       best_obj: &mut f64,
                       best_primal_buf: &mut Vec<f64>| {
        if let Some(res) = cand {
            if !verify_mip_feasible(mip, &res.primal, &config.tol) {
                return;
            }
            if is_better_obj(mip.lp.sense, res.obj, *best_obj, 1e-9) || best_primal_buf.is_empty() {
                *best_obj = res.obj;
                *best_primal_buf = res.primal.clone();
            }
            if best
                .as_ref()
                .map_or(true, |cur| is_better_obj(mip.lp.sense, res.obj, cur.obj, 1e-9))
            {
                *best = Some(res);
            }
        }
    };

    if config.run_rounding {
        let mut rcfg = config.rounding.clone();
        rcfg.tol = config.tol;
        let cand = run_rounding_suite(mip, x_lp, &rcfg);
        update_best(cand, &mut best, &mut best_obj, &mut best_primal_buf);
    }

    if config.run_diving {
        let inc_slice = if best_primal_buf.is_empty() {
            incumbent
        } else {
            Some(best_primal_buf.as_slice())
        };
        let mut dcfg = config.diving.clone();
        dcfg.tol = config.tol;
        let cand = run_diving_suite(
            mip,
            x_lp,
            inc_slice,
            x_root,
            pseudocosts,
            oracle,
            &config.diving_strategies,
            &dcfg,
        );
        update_best(cand, &mut best, &mut best_obj, &mut best_primal_buf);
    }

    if config.run_feas_pump {
        let mut fcfg = config.feas_pump.clone();
        fcfg.tol = config.tol;
        let cand = feasibility_pump(mip, x_lp, oracle, &fcfg);
        update_best(cand, &mut best, &mut best_obj, &mut best_primal_buf);
    }

    best
}
