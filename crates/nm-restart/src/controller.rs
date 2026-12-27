//! High-level multi-restart orchestration loop enforcing monotonic dual bounds, verified
//! incumbent preservation, and exact composed `UndoChain` postsolve across restarts.

use std::sync::Arc;
use std::time::{Duration, Instant};

use nm_core::{compute_mip_gap, CoreError, MipProblem, MipStatus, Sense};

use crate::collector::{DiscoveryHarvestBuffer, LivePilotConfig};
use crate::harvest::{
    apply_harvested_with_undo, count_active_integers, is_better_incumbent, merge_dual_bound,
    trivial_dual_bound, HarvestConfig, RestartApplyStatus,
};
use crate::policy::{
    PilotBudget, PilotSnapshot, RestartDecision, RestartPolicy, RestartPolicyConfig,
    RestartTriggerReason,
};
use crate::undo::UndoChain;

/// Aggregated restart telemetry across all B&B rounds.
#[derive(Debug, Clone, Default)]
pub struct RestartStats {
    pub restarts_performed: usize,
    pub rounds_executed: usize,
    pub total_nodes: u64,
    pub total_lp_iters: u64,
    pub total_int_vars_fixed_harvested: usize,
    pub total_bounds_tightened_harvested: usize,
    pub total_cuts_harvested: usize,
    pub total_represolve_time_s: f64,
    pub trigger_history: Vec<Vec<RestartTriggerReason>>,
}

/// Result returned by a single B&B round callback inside [`RestartController::run`].
#[derive(Debug, Clone)]
pub struct RoundSearchOutcome {
    /// Status returned by the B&B engine for this round.
    pub status: MipStatus,
    /// Best primal solution found in this round's `cur_mip` coordinates, if any.
    pub primal_reduced: Option<Vec<f64>>,
    /// Best incumbent objective in original `Sense` (or `+inf` Min / `-inf` Max if none).
    pub incumbent_obj: f64,
    /// Proven global dual bound from this round in original `Sense`.
    pub dual_bound: f64,
    /// Nodes evaluated during this round.
    pub nodes_evaluated: u64,
    /// LP iterations executed during this round.
    pub lp_iters: u64,
    /// Wall-clock seconds spent in this round.
    pub solve_time_s: f64,
    /// Optional objective cutoff (in original `Sense`) if any harvested global bounds were
    /// derived using a gap-tolerance cutoff.
    pub bounds_used_cutoff: Option<f64>,
}

/// Context passed into each round of [`RestartController::run`].
pub struct RestartRoundContext<'a> {
    /// Zero-based round index (`0` = initial post-root search, `1+` = restarted searches).
    pub round_index: usize,
    /// Current reduced/tightened MIP to solve in this round.
    pub current_mip: &'a MipProblem,
    /// Verified feasible warm incumbent in `current_mip` coordinates, if available.
    pub warm_incumbent_reduced: Option<&'a [f64]>,
    /// Best known verified incumbent objective in original `Sense`, if any.
    pub known_incumbent_obj: Option<f64>,
    /// Current monotonic proven global dual bound in original `Sense`.
    pub known_dual_bound: f64,
    /// Pilot / final execution budget for this round.
    pub budget: PilotBudget,
    /// Remaining overall solve time budget (if `total_time_limit_s` was set).
    pub remaining_time: Option<Duration>,
    /// Shared discovery collector (with live pilot monitor attached when `budget.is_pilot`).
    pub harvest_buffer: Arc<DiscoveryHarvestBuffer>,
}

/// Complete output of [`RestartController::run`].
#[derive(Debug, Clone)]
pub struct RestartSolveResult {
    pub status: MipStatus,
    /// Verified feasible primal solution in original `orig_mip` coordinates, if found.
    pub primal_orig: Option<Vec<f64>>,
    /// Exact objective on `orig_mip` (`+inf` Min / `-inf` Max if no incumbent).
    pub obj: f64,
    /// Guaranteed monotonic proven global dual bound in original `Sense`.
    pub dual_bound: f64,
    /// Final relative MIP gap computed in original `Sense`.
    pub gap: f64,
    /// Final reduced MIP from the last round.
    pub final_mip: MipProblem,
    /// Complete composed `UndoChain` from `orig_mip` to `final_mip`.
    pub undo_chain: UndoChain,
    /// Detailed restart statistics.
    pub stats: RestartStats,
}

/// Master coordinator running bounded pilot search, global bound/cut harvesting, re-presolve,
/// `UndoChain` composition, and restarted B&B rounds with strict soundness invariants.
pub struct RestartController {
    policy_config: RestartPolicyConfig,
    harvest_config: HarvestConfig,
    total_time_limit_s: Option<f64>,
}

impl RestartController {
    /// Creates a new `RestartController`.
    pub fn new(
        policy_config: RestartPolicyConfig,
        harvest_config: HarvestConfig,
        total_time_limit_s: Option<f64>,
    ) -> Self {
        Self {
            policy_config,
            harvest_config,
            total_time_limit_s,
        }
    }

    /// Runs the pilot-and-restart loop starting from `initial_mip` and `initial_undo`.
    ///
    /// - `initial_incumbent_reduced`: optional warm incumbent in `initial_mip` coordinates
    ///   (validated strictly against `orig_mip` via `initial_undo`).
    /// - `initial_dual_bound`: proven root dual bound in `orig_mip.lp.sense`.
    /// - `run_round`: closure executing one B&B pass (e.g. `BbEngine` wrapping
    ///   `HarvestingEvaluator<BcNodeEvaluator>`).
    ///
    /// When `ctx.harvest_buffer` has live pilot monitoring enabled, `run_round` can pass the
    /// full `ctx.remaining_time` and `node_limit = None` to `BbEngine`: the tree stops early
    /// ONLY if a restart triggers, avoiding wasted pilot work when no high-signal discovery occurs.
    /// Alternatively, `run_round` may enforce `ctx.budget.node_limit` / `ctx.budget.time_limit`
    /// explicitly.
    pub fn run<F>(
        &self,
        orig_mip: &MipProblem,
        initial_mip: MipProblem,
        initial_undo: UndoChain,
        initial_dual_bound: f64,
        initial_incumbent_reduced: Option<Vec<f64>>,
        mut run_round: F,
    ) -> Result<RestartSolveResult, CoreError>
    where
        F: FnMut(&RestartRoundContext<'_>) -> Result<RoundSearchOutcome, CoreError>,
    {
        let start = Instant::now();
        let sense = orig_mip.lp.sense;
        let tol = self.harvest_config.tol;

        let mut policy = RestartPolicy::new(self.policy_config.clone());
        let mut current_mip = initial_mip;
        let mut undo_chain = initial_undo;
        let mut best_dual_bound = if initial_dual_bound.is_nan() {
            trivial_dual_bound(sense)
        } else {
            initial_dual_bound
        };

        let mut best_incumbent_orig: Option<(Vec<f64>, f64)> = None;
        let mut warm_incumbent_reduced: Option<Vec<f64>> = None;
        if let Some(red) = initial_incumbent_reduced {
            if let Ok((x_orig, obj_orig)) = undo_chain.uncrush_and_verify(orig_mip, &red, &tol) {
                best_incumbent_orig = Some((x_orig, obj_orig));
                warm_incumbent_reduced = Some(red);
            }
        }

        let mut stats = RestartStats::default();
        let mut round_index = 0usize;
        let mut allow_more_pilots = true;

        loop {
            let elapsed_s = start.elapsed().as_secs_f64();
            let remaining_s = self
                .total_time_limit_s
                .map(|tl| (tl - elapsed_s).max(0.0));
            let remaining_dur = remaining_s.map(Duration::from_secs_f64);

            let best_obj = best_incumbent_orig
                .as_ref()
                .map(|(_, o)| *o)
                .unwrap_or_else(|| match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                });
            let initial_gap = compute_mip_gap(best_obj, best_dual_bound, sense);

            // Early optimality check before launching a round.
            if best_incumbent_orig.is_some()
                && best_dual_bound.is_finite()
                && is_gap_closed(sense, best_dual_bound, best_obj, &tol)
            {
                return Ok(finalize_solve(
                    MipStatus::Optimal,
                    sense,
                    best_incumbent_orig,
                    best_dual_bound,
                    current_mip,
                    undo_chain,
                    stats,
                ));
            }

            if remaining_s.map_or(false, |r| r <= 0.0) {
                return Ok(finalize_solve(
                    MipStatus::TimeLimit,
                    sense,
                    best_incumbent_orig,
                    best_dual_bound,
                    current_mip,
                    undo_chain,
                    stats,
                ));
            }

            let n_active_integers = count_active_integers(&current_mip, &tol);
            let budget = if allow_more_pilots {
                policy.next_pilot_budget(
                    n_active_integers,
                    remaining_s,
                    self.total_time_limit_s,
                    initial_gap,
                )
            } else {
                PilotBudget {
                    is_pilot: false,
                    node_limit: None,
                    time_limit: remaining_dur,
                }
            };

            let mut harvest_buf = DiscoveryHarvestBuffer::for_mip(
                &current_mip,
                self.policy_config.max_conflict_cut_nnz,
                tol,
            );
            if budget.is_pilot {
                let pilot_nodes = budget
                    .node_limit
                    .unwrap_or_else(|| policy.pilot_node_limit_for_round());
                let pilot_time_s = budget
                    .time_limit
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(self.policy_config.pilot_time_s);
                harvest_buf = harvest_buf.with_live_pilot(LivePilotConfig {
                    policy: policy.clone(),
                    sense,
                    n_active_integers,
                    pilot_nodes,
                    pilot_time_s,
                    root_had_incumbent: best_incumbent_orig.is_some(),
                    initial_gap,
                    prior_elapsed_s: elapsed_s,
                    total_time_limit_s: self.total_time_limit_s,
                });
            }
            let harvest_buffer = Arc::new(harvest_buf);

            let had_incumbent_before_round = best_incumbent_orig.is_some();
            let outcome = {
                let ctx = RestartRoundContext {
                    round_index,
                    current_mip: &current_mip,
                    warm_incumbent_reduced: warm_incumbent_reduced.as_deref(),
                    known_incumbent_obj: best_incumbent_orig.as_ref().map(|(_, o)| *o),
                    known_dual_bound: best_dual_bound,
                    budget,
                    remaining_time: remaining_dur,
                    harvest_buffer: Arc::clone(&harvest_buffer),
                };
                run_round(&ctx)?
            };
            stats.rounds_executed += 1;
            stats.total_nodes = stats.total_nodes.saturating_add(outcome.nodes_evaluated);
            stats.total_lp_iters = stats.total_lp_iters.saturating_add(outcome.lp_iters);

            // Soundness invariant 1: NEVER lose a valid incumbent!
            if let Some(ref cand_red) = outcome.primal_reduced {
                if let Ok((x_orig, obj_orig)) =
                    undo_chain.uncrush_and_verify(orig_mip, cand_red, &tol)
                {
                    let cur_obj = best_incumbent_orig
                        .as_ref()
                        .map(|(_, o)| *o)
                        .unwrap_or_else(|| match sense {
                            Sense::Min => f64::INFINITY,
                            Sense::Max => f64::NEG_INFINITY,
                        });
                    if is_better_incumbent(sense, obj_orig, cur_obj) {
                        best_incumbent_orig = Some((x_orig, obj_orig));
                        warm_incumbent_reduced = Some(cand_red.clone());
                    }
                }
            }

            // Soundness invariant 2: NEVER lose the global dual bound!
            let round_dual_valid = match outcome.bounds_used_cutoff {
                Some(cutoff) if cutoff.is_finite() && outcome.dual_bound.is_finite() => {
                    match sense {
                        Sense::Min => cutoff.min(outcome.dual_bound),
                        Sense::Max => cutoff.max(outcome.dual_bound),
                    }
                }
                _ => outcome.dual_bound,
            };
            best_dual_bound = merge_dual_bound(sense, best_dual_bound, round_dual_valid);

            let updated_obj = best_incumbent_orig
                .as_ref()
                .map(|(_, o)| *o)
                .unwrap_or_else(|| match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                });

            // Check terminal statuses from this round.
            match outcome.status {
                MipStatus::Optimal => {
                    // Do NOT overwrite `best_dual_bound` with incumbent `o` here: when
                    // solving with nonzero `mip_rel_gap` / `mip_abs_gap`, `BbEngine` returns
                    // `MipStatus::Optimal` once the gap tolerance is met while `outcome.dual_bound`
                    // remains strictly below `o` (and `<= true_opt`). `outcome.dual_bound` has
                    // already been folded monotonically into `best_dual_bound` above.
                    return Ok(finalize_solve(
                        MipStatus::Optimal,
                        sense,
                        best_incumbent_orig,
                        best_dual_bound,
                        current_mip,
                        undo_chain,
                        stats,
                    ));
                }
                MipStatus::Infeasible => {
                    // If we already possess a valid incumbent (e.g. cutoff pruned the remaining
                    // restarted subproblem), the overall problem is Optimal, NEVER Infeasible!
                    let final_status = if let Some((_, o)) = best_incumbent_orig {
                        let proven = outcome.bounds_used_cutoff.unwrap_or(o);
                        best_dual_bound = merge_dual_bound(sense, best_dual_bound, proven);
                        MipStatus::Optimal
                    } else {
                        MipStatus::Infeasible
                    };
                    return Ok(finalize_solve(
                        final_status,
                        sense,
                        best_incumbent_orig,
                        best_dual_bound,
                        current_mip,
                        undo_chain,
                        stats,
                    ));
                }
                MipStatus::Unbounded | MipStatus::InfeasibleOrUnbounded => {
                    return Ok(finalize_solve(
                        outcome.status,
                        sense,
                        best_incumbent_orig,
                        best_dual_bound,
                        current_mip,
                        undo_chain,
                        stats,
                    ));
                }
                _ => {}
            }

            // If this was already the final non-pilot round, finish now.
            if !budget.is_pilot {
                let final_status = if best_incumbent_orig.is_some()
                    && best_dual_bound.is_finite()
                    && is_gap_closed(sense, best_dual_bound, updated_obj, &tol)
                {
                    MipStatus::Optimal
                } else {
                    outcome.status
                };
                return Ok(finalize_solve(
                    final_status,
                    sense,
                    best_incumbent_orig,
                    best_dual_bound,
                    current_mip,
                    undo_chain,
                    stats,
                ));
            }

            // Evaluate restart decision (prefer live monitor's decision if already taken).
            let current_gap = compute_mip_gap(updated_obj, best_dual_bound, sense);
            let total_elapsed_now = start.elapsed().as_secs_f64();
            let decision = match harvest_buffer.live_decision() {
                Some(d) => d,
                None => {
                    let snapshot = PilotSnapshot {
                        sense,
                        n_active_integers,
                        nodes_evaluated: outcome.nodes_evaluated,
                        elapsed_round_s: outcome.solve_time_s,
                        total_elapsed_s: total_elapsed_now,
                        total_time_limit_s: self.total_time_limit_s,
                        root_had_incumbent: had_incumbent_before_round,
                        initial_gap,
                        current_gap,
                        has_incumbent: best_incumbent_orig.is_some(),
                        new_global_int_fixings: harvest_buffer.int_vars_fixed(),
                        new_global_bound_tightenings: harvest_buffer.bounds_tightened(),
                        new_short_global_conflict_cuts: harvest_buffer.short_conflict_cuts(),
                        tree_exhausted: false,
                    };
                    policy.evaluate(&snapshot)
                }
            };

            match decision {
                RestartDecision::Restart { reasons } => {
                    let knowledge = harvest_buffer.to_harvested_knowledge(
                        &current_mip,
                        warm_incumbent_reduced.clone(),
                        best_dual_bound,
                        outcome.bounds_used_cutoff,
                    );

                    let applied = apply_harvested_with_undo(
                        orig_mip,
                        &current_mip,
                        &undo_chain,
                        &knowledge,
                        &self.harvest_config,
                    )?;

                    stats.total_int_vars_fixed_harvested += applied.stats.int_vars_fixed;
                    stats.total_bounds_tightened_harvested += applied.stats.bounds_tightened;
                    stats.total_cuts_harvested += applied.stats.cuts_accepted;
                    stats.total_represolve_time_s += applied.stats.presolve_time_s;

                    // Monotonic dual bound & verified incumbent updates.
                    best_dual_bound = merge_dual_bound(sense, best_dual_bound, applied.dual_bound);
                    if let Some((x_orig, obj_orig)) = applied.best_incumbent_orig {
                        let cur_obj = best_incumbent_orig
                            .as_ref()
                            .map(|(_, o)| *o)
                            .unwrap_or_else(|| match sense {
                                Sense::Min => f64::INFINITY,
                                Sense::Max => f64::NEG_INFINITY,
                            });
                        if is_better_incumbent(sense, obj_orig, cur_obj) {
                            best_incumbent_orig = Some((x_orig, obj_orig));
                        }
                    }

                    policy.record_restart(
                        outcome.nodes_evaluated,
                        start.elapsed().as_secs_f64(),
                        reasons.clone(),
                    );
                    stats.restarts_performed = policy.restarts_performed();
                    stats.trigger_history.push(reasons);

                    match applied.status {
                        RestartApplyStatus::Ready => {
                            current_mip = applied.restarted_mip;
                            if let Some(composed) = applied.composed_undo {
                                undo_chain = composed;
                            }
                            warm_incumbent_reduced = applied.warm_incumbent_reduced;
                            round_index += 1;
                        }
                        RestartApplyStatus::Solved => {
                            if let Some(composed) = applied.composed_undo {
                                undo_chain = composed;
                            }
                            return Ok(finalize_solve(
                                MipStatus::Optimal,
                                sense,
                                best_incumbent_orig,
                                best_dual_bound,
                                applied.restarted_mip,
                                undo_chain,
                                stats,
                            ));
                        }
                        RestartApplyStatus::OptimalByCutoff => {
                            return Ok(finalize_solve(
                                MipStatus::Optimal,
                                sense,
                                best_incumbent_orig,
                                best_dual_bound,
                                applied.restarted_mip,
                                undo_chain,
                                stats,
                            ));
                        }
                        RestartApplyStatus::Infeasible => {
                            return Ok(finalize_solve(
                                MipStatus::Infeasible,
                                sense,
                                best_incumbent_orig,
                                best_dual_bound,
                                applied.restarted_mip,
                                undo_chain,
                                stats,
                            ));
                        }
                        RestartApplyStatus::UnboundedOrInfeasible => {
                            // Do not discard valid state; finish on current_mip without restarting.
                            allow_more_pilots = false;
                            round_index += 1;
                        }
                    }
                }
                RestartDecision::Continue(_) => {
                    policy.record_continued(outcome.nodes_evaluated);
                    // If the live pilot already decided Continue and let the tree run to a
                    // limit, or overall time is exhausted, finish immediately.
                    let live_ran_to_end = harvest_buffer.live_decision().is_some()
                        && matches!(
                            outcome.status,
                            MipStatus::TimeLimit | MipStatus::NodeLimit | MipStatus::Feasible
                        );
                    if live_ran_to_end
                        || (outcome.status == MipStatus::TimeLimit
                            && remaining_s.map_or(false, |r| r <= 1e-6))
                    {
                        return Ok(finalize_solve(
                            outcome.status,
                            sense,
                            best_incumbent_orig,
                            best_dual_bound,
                            current_mip,
                            undo_chain,
                            stats,
                        ));
                    }
                    // Otherwise, the caller stopped at the bounded pilot limit without a restart
                    // triggering: run one final unrestricted pass to completion.
                    allow_more_pilots = false;
                    round_index += 1;
                }
            }
        }
    }
}

fn is_gap_closed(sense: Sense, dual_bound: f64, incumbent_obj: f64, tol: &nm_core::Tolerances) -> bool {
    if !dual_bound.is_finite() || !incumbent_obj.is_finite() {
        return false;
    }
    let abs_gap = match sense {
        Sense::Min => (incumbent_obj - dual_bound).max(0.0),
        Sense::Max => (dual_bound - incumbent_obj).max(0.0),
    };
    if abs_gap <= tol.mip_abs_gap {
        return true;
    }
    let rel_gap = compute_mip_gap(incumbent_obj, dual_bound, sense);
    rel_gap <= tol.mip_rel_gap
}

fn finalize_solve(
    status: MipStatus,
    sense: Sense,
    best_incumbent_orig: Option<(Vec<f64>, f64)>,
    mut dual_bound: f64,
    final_mip: MipProblem,
    undo_chain: UndoChain,
    stats: RestartStats,
) -> RestartSolveResult {
    let (primal_orig, obj) = match best_incumbent_orig {
        Some((x, o)) => (Some(x), o),
        None => (
            None,
            match sense {
                Sense::Min => f64::INFINITY,
                Sense::Max => f64::NEG_INFINITY,
            },
        ),
    };
    if obj.is_finite() && dual_bound.is_finite() {
        dual_bound = match sense {
            Sense::Min => dual_bound.min(obj),
            Sense::Max => dual_bound.max(obj),
        };
    }
    let gap = compute_mip_gap(obj, dual_bound, sense);
    RestartSolveResult {
        status,
        primal_orig,
        obj,
        dual_bound,
        gap,
        final_mip,
        undo_chain,
        stats,
    }
}
