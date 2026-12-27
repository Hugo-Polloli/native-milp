//! Advanced primal heuristics (`nm-heur-adv`) for `native-milp`.
//!
//! Pure Rust, zero external crate dependencies (`nm-core`, `nm-probing`, `nm-heur-fast`, and `std`
//! only). Designed for high hit rate and tight primal gaps on MIPLIB 2017 set-partitioning,
//! set-covering, fixed-charge network, variable-bound, and general MILP instances:
//! - [`clique_round`]: Clique / SOS1-aware rounding and LP-guided clique diving with immediate
//!   conflict forcing and propagation.
//! - [`polish`]: Primal continuous LP polish fixing rounded integer/binary values and optimizing
//!   continuous variables to exact optimality via [`LpOracle`].
//! - [`local_search`]: Budgeted 1-opt / 2-opt / flip-and-polish incumbent neighborhood improvement.
//! - [`undercover`]: Fractionality-guided minimal cover root fixing with propagation and LP polish.
//!
//! Every emitted solution is guaranteed to pass `nm_heur_fast::verify_mip_feasible` with 0
//! bound, integrality, or row-activity violations.

pub mod clique_round;
pub mod local_search;
pub mod polish;
pub(crate) mod prop;
pub mod undercover;

#[cfg(test)]
mod tests;

use nm_core::{MipProblem, Sense, Tolerances};
use nm_heur_fast::{is_better_obj, polish_and_verify, verify_mip_feasible, LpOracle};
use nm_probing::{CliqueTable, ImplicationGraph};

pub use clique_round::{
    clique_diving, clique_rounding, run_clique_heuristics, CliqueRoundConfig, CliqueRoundMode,
};
pub use local_search::{run_local_search, LocalSearchConfig};
pub use polish::{
    polish_continuous, polish_continuous_with_basis, polish_fixed_integers, PolishConfig,
    PolishOutcome,
};
pub use undercover::{run_undercover, select_undercover_set, UndercoverConfig, UndercoverFixRule};

use crate::prop::CliqueContext;

/// Identifier of which advanced primal heuristic produced a verified solution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdvHeuristicKind {
    AlreadyIntegral,
    ContinuousPolish,
    CliqueRounding,
    CliqueDiving,
    LocalSearch1Opt,
    LocalSearch2Opt,
    Undercover,
}

/// Execution telemetry for an advanced primal heuristic run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdvHeuristicStats {
    pub lp_solves: u64,
    pub lp_iters: u64,
    pub propagations: u64,
    pub backtracks: u64,
    pub cliques_used: u64,
    pub moves_tried: u64,
    pub moves_accepted: u64,
    pub cover_size: u64,
    pub elapsed_us: u64,
}

/// Verified feasible MIP incumbent produced by an advanced primal heuristic.
#[derive(Debug, Clone)]
pub struct AdvHeuristicResult {
    pub kind: AdvHeuristicKind,
    pub primal: Vec<f64>,
    pub obj: f64,
    pub stats: AdvHeuristicStats,
}

/// Configuration for running the complete advanced primal heuristic portfolio.
#[derive(Debug, Clone)]
pub struct AdvHeuristicsConfig {
    pub run_polish_on_incumbent: bool,
    pub run_clique_heuristics: bool,
    pub run_undercover: bool,
    pub run_local_search: bool,
    pub polish: PolishConfig,
    pub clique_round: CliqueRoundConfig,
    pub undercover: UndercoverConfig,
    pub local_search: LocalSearchConfig,
    pub tol: Tolerances,
}

impl Default for AdvHeuristicsConfig {
    fn default() -> Self {
        Self {
            run_polish_on_incumbent: true,
            run_clique_heuristics: true,
            run_undercover: true,
            run_local_search: true,
            polish: PolishConfig::default(),
            clique_round: CliqueRoundConfig::default(),
            undercover: UndercoverConfig::default(),
            local_search: LocalSearchConfig::default(),
            tol: Tolerances::default(),
        }
    }
}

/// Runs the cross-bred portfolio of advanced primal heuristics:
/// 1. Optional continuous polish on an existing `incumbent`.
/// 2. Clique / SOS1-aware rounding and LP-guided clique diving.
/// 3. Undercover / fractionality-guided root fixing.
/// 4. 1-opt / 2-opt / flip-and-polish local search on the best incumbent found.
///
/// Shares a single extracted `(CliqueTable, ImplicationGraph)` across all stages when not
/// provided by the caller. Every returned solution is guaranteed to pass
/// `nm_heur_fast::verify_mip_feasible`.
#[allow(clippy::too_many_arguments)]
pub fn run_adv_heuristics(
    mip: &MipProblem,
    x_lp: &[f64],
    reduced_costs: Option<&[f64]>,
    incumbent: Option<&[f64]>,
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    config: &AdvHeuristicsConfig,
) -> Option<AdvHeuristicResult> {
    let n = mip.n_cols();
    if x_lp.len() != n || x_lp.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let reduced_costs = reduced_costs.filter(|s| s.len() == n && s.iter().all(|v| v.is_finite()));
    let tol = &config.tol;

    let mut best: Option<AdvHeuristicResult> = None;
    let mut best_obj = match mip.lp.sense {
        Sense::Min => f64::INFINITY,
        Sense::Max => f64::NEG_INFINITY,
    };

    let consider = |cand: Option<AdvHeuristicResult>,
                    best: &mut Option<AdvHeuristicResult>,
                    best_obj: &mut f64| {
        if let Some(res) = cand {
            if !verify_mip_feasible(mip, &res.primal, tol) {
                return;
            }
            if best.is_none() || is_better_obj(mip.lp.sense, res.obj, *best_obj, 1e-9) {
                *best_obj = res.obj;
                *best = Some(res);
            }
        }
    };

    // Fast path: LP solution is already integral and feasible.
    if let Some((clean, obj)) = polish_and_verify(mip, x_lp, tol) {
        if verify_mip_feasible(mip, &clean, tol) {
            return Some(AdvHeuristicResult {
                kind: AdvHeuristicKind::AlreadyIntegral,
                primal: clean,
                obj,
                stats: AdvHeuristicStats::default(),
            });
        }
    }

    // Seed from existing incumbent (optionally polishing its continuous variables).
    if let Some(inc) = incumbent {
        if config.run_polish_on_incumbent {
            let mut pcfg = config.polish.clone();
            pcfg.tol = *tol;
            consider(
                polish_continuous(mip, inc, oracle, &pcfg),
                &mut best,
                &mut best_obj,
            );
        } else if let Some((clean, obj)) = polish_and_verify(mip, inc, tol) {
            consider(
                Some(AdvHeuristicResult {
                    kind: AdvHeuristicKind::ContinuousPolish,
                    primal: clean,
                    obj,
                    stats: AdvHeuristicStats::default(),
                }),
                &mut best,
                &mut best_obj,
            );
        }
    }

    // Extract or borrow CliqueTable + ImplicationGraph once for all downstream heuristics.
    let ctx = CliqueContext::from_optional(mip, clique_table, impl_graph, tol);
    let ct = Some(ctx.table());
    let ig = Some(ctx.impl_graph());

    // 1. Clique / SOS1-aware rounding and diving.
    if config.run_clique_heuristics {
        let mut ccfg = config.clique_round.clone();
        ccfg.tol = *tol;
        if best.is_some() {
            ccfg.cutoff_obj = Some(best_obj);
        }
        consider(
            run_clique_heuristics(mip, x_lp, ct, ig, oracle, &ccfg),
            &mut best,
            &mut best_obj,
        );
    }

    // 2. Undercover / fractionality-guided root fixing.
    if config.run_undercover {
        let mut ucfg = config.undercover.clone();
        ucfg.tol = *tol;
        if best.is_some() {
            ucfg.cutoff_obj = Some(best_obj);
        }
        consider(
            run_undercover(mip, x_lp, ct, ig, oracle, &ucfg),
            &mut best,
            &mut best_obj,
        );
    }

    // 3. 1-opt / 2-opt / flip-and-polish local search on the best incumbent found so far.
    if config.run_local_search {
        if let Some(cur_primal) = best.as_ref().map(|b| b.primal.clone()) {
            let mut lcfg = config.local_search.clone();
            lcfg.tol = *tol;
            consider(
                run_local_search(
                    mip,
                    &cur_primal,
                    Some(x_lp),
                    reduced_costs,
                    ct,
                    ig,
                    oracle,
                    &lcfg,
                ),
                &mut best,
                &mut best_obj,
            );
        }
    }

    best
}
