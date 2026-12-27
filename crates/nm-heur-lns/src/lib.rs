//! Large Neighborhood Search (LNS) primal improvement heuristics for `native-milp`.
//!
//! Pure Rust, zero external dependencies (`nm-core` and `std` only).
//! Exposes a decoupled `SubMipOracle` trait so Gen 2's Branch-and-Bound engine plugs directly in,
//! together with `SolutionPool`, RINS, Crossover, DINS, Local Branching, Mutation LNS, and an
//! adaptive multi-armed bandit scheduler.

pub mod crossover;
pub mod local_branching;
pub mod pool;
pub mod rins;
pub mod scheduler;
pub mod submip;

#[cfg(test)]
mod test_oracle;
#[cfg(test)]
mod tests;

pub use crossover::{run_crossover, run_dins, CrossoverConfig, DinsConfig};
pub use local_branching::{
    binary_hamming_distance, build_binary_diversification_cut, build_binary_hamming_cut,
    run_local_branching, run_mutation_lns, select_mutation_neighborhood, LocalBranchingConfig,
    LocalBranchingState, MutationLnsConfig, MutationStrategy,
};
pub use pool::{
    InsertOutcome, PoolConfig, PoolEntry, PoolError, SharedSolutionPool, SolutionPool,
};
pub use rins::{run_rins, select_rins_fixings, RinsConfig};
pub use scheduler::{
    AdaptiveLnsScheduler, ArmStats, LnsDecision, LnsKind, LnsRunner, LnsRunnerConfig,
    SchedulerConfig,
};
pub use submip::{
    build_compressed_sub_mip, CompressedSubMip, ExtraLinearConstraint, SubMipBuildResult,
};

use nm_core::{MipProblem, MipSolution, MipStatus, Sense, Tolerances, VarType};

/// Resource limits and cutoff passed to a `SubMipOracle` invocation.
#[derive(Debug, Clone)]
pub struct SubMipLimits {
    /// Maximum branch-and-bound nodes allowed for the sub-MIP solve.
    pub node_limit: u64,
    /// Wall-clock time limit in seconds for the sub-MIP solve.
    pub time_limit_s: f64,
    /// Optional objective cutoff in the problem's own sense (Min: accept `<= cutoff`, Max: `>= cutoff`).
    pub cutoff_obj: Option<f64>,
    /// Numerical tolerances for feasibility and integrality.
    pub tol: Tolerances,
    /// Deterministic PRNG seed for the sub-MIP solve.
    pub seed: u64,
}

impl Default for SubMipLimits {
    fn default() -> Self {
        Self {
            node_limit: 500,
            time_limit_s: 2.0,
            cutoff_obj: None,
            tol: Tolerances::default(),
            seed: 2026_1226,
        }
    }
}

/// Decoupled sub-MIP solver interface implemented by the Branch-and-Bound engine (Gen 2)
/// or deterministic test oracles.
pub trait SubMipOracle {
    /// Solves a restricted `MipProblem` subject to `limits`.
    /// Returns `Some(MipSolution)` when a feasible solution (or structured solve outcome) is
    /// produced, or `None` if no feasible improving solution was found.
    fn solve_sub_mip(
        &mut self,
        sub_mip: &MipProblem,
        limits: &SubMipLimits,
    ) -> Option<MipSolution>;

    /// Optional telemetry hook reporting how many nodes were explored in the most recent
    /// `solve_sub_mip` call (used when `solve_sub_mip` returns `None`).
    fn last_nodes_explored(&self) -> Option<u64> {
        None
    }
}

/// Termination classification of a single LNS heuristic invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LnsStatus {
    /// Found a verified feasible solution strictly improving the incumbent.
    Improved,
    /// Sub-MIP solved or searched without finding an improving incumbent.
    NoImprovement,
    /// Sub-MIP (with fixings, distance cut, or cutoff) was proved infeasible.
    SubMipInfeasible,
    /// Sub-MIP hit its node limit without finding an improving incumbent.
    NodeLimit,
    /// Sub-MIP hit its time limit without finding an improving incumbent.
    TimeLimit,
    /// Heuristic did not run (e.g., no eligible variables, pool too small, invalid dimensions).
    Skipped,
}

/// Detailed result returned by every LNS heuristic invocation.
#[derive(Debug, Clone)]
pub struct LnsOutcome {
    pub status: LnsStatus,
    /// Verified improving solution mapped back into original variable space (present iff `Improved`).
    pub solution: Option<MipSolution>,
    /// Number of B&B nodes spent inside the sub-MIP oracle.
    pub nodes_used: u64,
    /// Number of integral variables fixed in the sub-MIP.
    pub fixed_int_count: usize,
    /// Number of integral variables left free in the sub-MIP.
    pub free_int_count: usize,
    /// Compressed sub-MIP row count.
    pub sub_mip_rows: usize,
    /// Compressed sub-MIP column count.
    pub sub_mip_cols: usize,
}

impl LnsOutcome {
    pub fn skipped() -> Self {
        Self {
            status: LnsStatus::Skipped,
            solution: None,
            nodes_used: 0,
            fixed_int_count: 0,
            free_int_count: 0,
            sub_mip_rows: 0,
            sub_mip_cols: 0,
        }
    }
}

/// Returns effective variable bounds `(lo, hi)`, intersecting `VarType::Binary` with `[0.0, 1.0]`.
#[inline]
pub fn effective_var_bounds(vt: VarType, lower: f64, upper: f64) -> (f64, f64) {
    match vt {
        VarType::Binary => (lower.max(0.0), upper.min(1.0)),
        VarType::Continuous | VarType::Integer => (lower, upper),
    }
}

/// Returns true if variable `j` is binary either explicitly (`VarType::Binary`) or effectively
/// (`VarType::Integer` with `[0, 1]` bounds).
#[inline]
pub fn is_effective_binary(vt: VarType, lower: f64, upper: f64, tol: &Tolerances) -> bool {
    match vt {
        VarType::Binary => true,
        VarType::Integer => {
            lower.is_finite()
                && upper.is_finite()
                && lower >= -tol.feas
                && upper <= 1.0 + tol.feas
        }
        VarType::Continuous => false,
    }
}

/// Returns true if variable `j` is integral and unfixed under effective bounds.
#[inline]
pub fn is_free_integral(vt: VarType, lower: f64, upper: f64, tol: &Tolerances) -> bool {
    if !vt.is_integral() {
        return false;
    }
    let (lo, hi) = effective_var_bounds(vt, lower, upper);
    !(lo.is_finite() && hi.is_finite() && (hi - lo) <= tol.feas)
}

/// Returns true if variable `j` is effectively binary and unfixed under effective bounds.
#[inline]
pub fn is_free_binary(vt: VarType, lower: f64, upper: f64, tol: &Tolerances) -> bool {
    if !is_effective_binary(vt, lower, upper, tol) {
        return false;
    }
    let (lo, hi) = effective_var_bounds(vt, lower, upper);
    !(lo.is_finite() && hi.is_finite() && (hi - lo) <= tol.feas)
}

/// Returns true if `cand_obj` is strictly better than `best_obj` by more than `min_tol`.
#[inline]
pub fn is_better(sense: Sense, cand_obj: f64, best_obj: f64, min_tol: f64) -> bool {
    if !cand_obj.is_finite() {
        return false;
    }
    if !best_obj.is_finite() {
        return true;
    }
    match sense {
        Sense::Min => cand_obj < best_obj - min_tol,
        Sense::Max => cand_obj > best_obj + min_tol,
    }
}

/// Returns non-negative objective improvement of `cand_obj` over `best_obj`.
#[inline]
pub fn improvement(sense: Sense, cand_obj: f64, best_obj: f64) -> f64 {
    if !cand_obj.is_finite() || !best_obj.is_finite() {
        return 0.0;
    }
    match sense {
        Sense::Min => (best_obj - cand_obj).max(0.0),
        Sense::Max => (cand_obj - best_obj).max(0.0),
    }
}

/// Computes a strict objective cutoff for a sub-MIP given the current `best_obj`.
#[inline]
pub fn cutoff_for_improvement(
    sense: Sense,
    best_obj: f64,
    min_abs_imp: f64,
    min_rel_imp: f64,
) -> f64 {
    let delta = min_abs_imp.max(min_rel_imp * best_obj.abs());
    match sense {
        Sense::Min => best_obj - delta,
        Sense::Max => best_obj + delta,
    }
}

/// Exact internal feasibility verifier for a `MipProblem`.
///
/// Verifies dimension, finite entries, variable bounds, binary `{0, 1}` domain, integrality
/// within `tol.int`, and every linear constraint row (including `RowSense::Range`) within `tol.feas`.
pub fn verify_mip_feasible(mip: &MipProblem, primal: &[f64], tol: &Tolerances) -> bool {
    let n = mip.n_cols();
    if primal.len() != n {
        return false;
    }
    for j in 0..n {
        let v = primal[j];
        if !v.is_finite() {
            return false;
        }
        if !tol.within_bounds(v, mip.lp.lower[j], mip.lp.upper[j]) {
            return false;
        }
        match mip.var_types[j] {
            VarType::Continuous => {}
            VarType::Integer => {
                if !tol.is_integer(v) {
                    return false;
                }
            }
            VarType::Binary => {
                if !tol.is_integer(v) || v < -tol.feas || v > 1.0 + tol.feas {
                    return false;
                }
            }
        }
    }

    let activities = mip.lp.eval_row_activities(primal);
    for (i, &act) in activities.iter().enumerate() {
        if !act.is_finite() {
            return false;
        }
        let (lo, hi) = mip.lp.row_bounds(i);
        if lo.is_finite() && act < lo - tol.feas {
            return false;
        }
        if hi.is_finite() && act > hi + tol.feas {
            return false;
        }
    }
    true
}

/// Shared execution pipeline: dispatches a built sub-MIP to `oracle`, unmaps back to original
/// variable indices, verifies exact feasibility, and checks strict objective improvement.
pub(crate) fn solve_and_unmap(
    orig: &MipProblem,
    incumbent_obj: f64,
    build_res: SubMipBuildResult,
    limits: SubMipLimits,
    oracle: &mut dyn SubMipOracle,
    min_abs_improvement: f64,
) -> LnsOutcome {
    match build_res {
        SubMipBuildResult::Infeasible => LnsOutcome {
            status: LnsStatus::SubMipInfeasible,
            solution: None,
            nodes_used: 0,
            fixed_int_count: 0,
            free_int_count: 0,
            sub_mip_rows: 0,
            sub_mip_cols: 0,
        },
        SubMipBuildResult::FullyFixedFeasible { primal, obj } => {
            if is_better(orig.lp.sense, obj, incumbent_obj, min_abs_improvement) {
                let sol = MipSolution {
                    status: MipStatus::Feasible,
                    primal,
                    obj,
                    dual_bound: match orig.lp.sense {
                        Sense::Min => f64::NEG_INFINITY,
                        Sense::Max => f64::INFINITY,
                    },
                    gap: f64::INFINITY,
                    nodes: 0,
                    solve_time_s: 0.0,
                    lp_iters: 0,
                };
                LnsOutcome {
                    status: LnsStatus::Improved,
                    solution: Some(sol),
                    nodes_used: 0,
                    fixed_int_count: orig.n_integers(),
                    free_int_count: 0,
                    sub_mip_rows: 0,
                    sub_mip_cols: 0,
                }
            } else {
                LnsOutcome {
                    status: LnsStatus::NoImprovement,
                    solution: None,
                    nodes_used: 0,
                    fixed_int_count: orig.n_integers(),
                    free_int_count: 0,
                    sub_mip_rows: 0,
                    sub_mip_cols: 0,
                }
            }
        }
        SubMipBuildResult::Built(sub) => {
            let sub_rows = sub.sub_mip.n_rows();
            let sub_cols = sub.sub_mip.n_cols();
            let fixed_int_count = sub.fixed_int_count;
            let free_int_count = sub.free_int_count;

            let maybe_sol = oracle.solve_sub_mip(&sub.sub_mip, &limits);
            match maybe_sol {
                Some(sub_sol) => {
                    let nodes_used = sub_sol
                        .nodes
                        .max(oracle.last_nodes_explored().unwrap_or(0));
                    if sub_sol.primal.len() == sub_cols {
                        if let Some(orig_sol) = sub.unmap_and_verify(orig, &sub_sol, &limits.tol) {
                            if is_better(
                                orig.lp.sense,
                                orig_sol.obj,
                                incumbent_obj,
                                min_abs_improvement,
                            ) {
                                return LnsOutcome {
                                    status: LnsStatus::Improved,
                                    solution: Some(orig_sol),
                                    nodes_used,
                                    fixed_int_count,
                                    free_int_count,
                                    sub_mip_rows: sub_rows,
                                    sub_mip_cols: sub_cols,
                                };
                            }
                        }
                    }
                    let status = match sub_sol.status {
                        MipStatus::Infeasible => LnsStatus::SubMipInfeasible,
                        MipStatus::NodeLimit => LnsStatus::NodeLimit,
                        MipStatus::TimeLimit => LnsStatus::TimeLimit,
                        _ => LnsStatus::NoImprovement,
                    };
                    LnsOutcome {
                        status,
                        solution: None,
                        nodes_used,
                        fixed_int_count,
                        free_int_count,
                        sub_mip_rows: sub_rows,
                        sub_mip_cols: sub_cols,
                    }
                }
                None => {
                    let nodes_used = oracle.last_nodes_explored().unwrap_or(limits.node_limit);
                    LnsOutcome {
                        status: LnsStatus::NoImprovement,
                        solution: None,
                        nodes_used,
                        fixed_int_count,
                        free_int_count,
                        sub_mip_rows: sub_rows,
                        sub_mip_cols: sub_cols,
                    }
                }
            }
        }
    }
}
