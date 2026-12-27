//! Unified `NativeMilpSolver` pipeline orchestrating parsing, pure-LP fast path, `nm-root`,
//! `nm-lns-bridge` (post-root polish + live periodic in-tree LNS), `nm-restart` pilot-and-restart
//! loop wrapping `nm-bb-tree` + `nm-node` (`BcNodeEvaluator` with zero-re-solve root handoff),
//! composed postsolve, and exact original-space verification & continuous LP polishing.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nm_bb_tree::{BbEngine, BbNode, WorkerFootprint};
use nm_branching::{from_min_bound, to_min_bound};
use nm_core::{
    compute_mip_gap, Basis, BasisStatus, CoreError, CscMatrix, LpProblem, LpSolution, LpStatus,
    MipProblem, MipStatus, PresolvePostsolve, Sense, Tolerances, UndoStack,
};
use nm_heur_fast::polish_and_verify;
use nm_lns_bridge::{LnsController, LnsKind, LnsNodeHook};
use nm_mps::MpsError;
use nm_node::{BcNodeEvaluator, BcSharedContext, BcSolveHooks, ObjGranularity};
use nm_presolve::{presolve, PresolveStatus};
use nm_restart::{
    count_active_integers, project_primal_forward, HarvestingEvaluator, RestartController,
    RoundSearchOutcome, UndoChain,
};
use nm_root::{run_root, solve_root_lp, RootResult, RootStatus};
use nm_simplex_dual::DualStatus;

use crate::config::{SolverConfig, SolverProfile};
use crate::convert::{load_mip_file, polish_original_primal};
use crate::telemetry::{SolveReport, SolveTelemetry, StageTimings};

/// Error returned by [`NativeMilpSolver`].
#[derive(Debug)]
pub enum SolverError {
    Parse(MpsError),
    Core(CoreError),
    Io(std::io::Error),
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::Parse(e) => write!(f, "parse error: {e}"),
            SolverError::Core(e) => write!(f, "core error: {e}"),
            SolverError::Io(e) => write!(f, "I/O error: {e}"),
        }
    }
}

impl std::error::Error for SolverError {}

impl From<MpsError> for SolverError {
    fn from(e: MpsError) -> Self {
        Self::Parse(e)
    }
}

impl From<CoreError> for SolverError {
    fn from(e: CoreError) -> Self {
        Self::Core(e)
    }
}

impl From<std::io::Error> for SolverError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Unified MILP / LP solver facade.
#[derive(Debug, Clone)]
pub struct NativeMilpSolver {
    config: SolverConfig,
}

impl Default for NativeMilpSolver {
    fn default() -> Self {
        Self::new(SolverConfig::default())
    }
}

impl NativeMilpSolver {
    /// Creates a new solver with the given [`SolverConfig`].
    pub fn new(mut config: SolverConfig) -> Self {
        config.sync_subconfigs();
        Self { config }
    }

    /// Borrows the solver configuration.
    #[inline]
    pub fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// Parses an `.mps`, `.mps.gz`, `.lp`, or `.lp.gz` file and solves it end-to-end.
    pub fn solve_file(&self, path: &Path) -> Result<SolveReport, SolverError> {
        let t_parse = Instant::now();
        let mip = load_mip_file(path)?;
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1000.0;

        let mut report = self.solve(&mip)?;
        report.telemetry.timings.parse_ms = parse_ms;
        report.telemetry.timings.total_ms += parse_ms;
        if report.instance_name.is_empty() {
            report.instance_name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
        }
        Ok(report)
    }

    /// Solves an in-memory structurally valid `MipProblem` end-to-end.
    pub fn solve(&self, orig_mip: &MipProblem) -> Result<SolveReport, SolverError> {
        let t_total = Instant::now();
        orig_mip.validate_structure()?;

        let mut cfg = self.config.clone();
        cfg.sync_subconfigs();

        let deadline = cfg.time_limit_s.and_then(|s| {
            if s.is_finite() && s >= 0.0 {
                Some(t_total + Duration::from_secs_f64(s))
            } else {
                None
            }
        });

        let mut telemetry = SolveTelemetry {
            orig_rows: orig_mip.n_rows(),
            orig_cols: orig_mip.n_cols(),
            orig_nnz: orig_mip.nnz(),
            threads_requested: cfg.threads,
            profile: cfg.profile,
            seed: cfg.seed,
            ..SolveTelemetry::default()
        };

        // Immediate infeasibility check for crossed bounds (`lb > ub`) or empty integer domains
        // (e.g., integer variable with bounds `[2.2, 2.8]`), returning `Infeasible` cleanly.
        if orig_mip.has_infeasible_bounds(&cfg.tol) {
            telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            return Ok(build_report(
                orig_mip,
                MipStatus::Infeasible,
                None,
                None,
                None,
                telemetry,
            ));
        }

        // Fast path: pure LP (no integer or binary variables).
        if orig_mip.is_pure_lp() {
            return self.solve_pure_lp(orig_mip, &cfg, deadline, t_total, telemetry);
        }

        // Exact objective granularity computed once on the unpresolved formulation:
        // mathematically invariant across presolve, probing, cuts, RCF, and restarts.
        let orig_gran: Option<ObjGranularity> =
            BcSharedContext::new(orig_mip.clone(), None, cfg.node.clone()).obj_granularity;

        // ---------------------------------------------------------------------
        // Stage 1 + 2: Cascading Root RCF-Triggered In-Place Restart Loop &
        //              Adaptive Post-Root LNS Polish on Purged Root MIP
        // ---------------------------------------------------------------------
        let sense = orig_mip.lp.sense;
        let max_root_restarts = if cfg.enable_restarts {
            cfg.max_root_restarts
        } else {
            0
        };
        let root_restart_time_cap_s = match cfg.time_limit_s {
            Some(tl) if tl.is_finite() && tl > 0.0 => {
                cfg.root_restart_time_cap_s.max(0.0).min(tl * 0.25)
            }
            _ => cfg.root_restart_time_cap_s.max(0.0),
        };

        let mut undo_chain = UndoChain::identity(orig_mip.n_cols(), orig_mip.n_rows());
        let mut best_dual_orig = match sense {
            Sense::Min => f64::NEG_INFINITY,
            Sense::Max => f64::INFINITY,
        };
        let mut best_orig_primal: Option<Vec<f64>> = None;
        let mut best_orig_obj: Option<f64> = None;
        let mut best_red_primal: Option<Vec<f64>> = None;

        let mut any_rcf_applied_globally = false;
        let mut root_restarts_done: usize = 0;
        let mut root_restart_elapsed_s: f64 = 0.0;
        let mut post_root_lns_ran = false;
        let mut cols_at_first_lns: usize = 0;
        let mut lns_ctrl_opt: Option<LnsController> = None;

        let mut next_base_mip_opt: Option<MipProblem> = None;
        let mut prev_round_cols: usize = usize::MAX;
        let mut prev_round_active_ints: usize = usize::MAX;
        let mut current_root_opt: Option<RootResult> = None;
        let mut current_orbital_valid = true;

        for root_round in 0..=max_root_restarts {
            let t_rr_start = Instant::now();
            let mut round_root_cfg = cfg.root.clone();
            if root_round == 0 {
                round_root_cfg.time_limit_s = remaining_time_s(deadline);
            } else {
                let rem_restart = (root_restart_time_cap_s - root_restart_elapsed_s).max(0.0);
                let rem_total = remaining_time_s(deadline).unwrap_or(f64::INFINITY);
                let round_tl = rem_restart.min(rem_total);
                if round_tl <= 0.02 {
                    break;
                }
                round_root_cfg.time_limit_s = Some(round_tl);
                // On cascading RCF restart rounds, RCF has already broken symmetries
                // asymmetrically; focus budget on re-presolve + fresh cuts + RCF cascade.
                round_root_cfg.preprocess.enable_symmetry = false;
                round_root_cfg.preprocess.probing.max_candidates =
                    round_root_cfg.preprocess.probing.max_candidates.min(160);
                round_root_cfg.cut_loop.max_rounds = round_root_cfg.cut_loop.max_rounds.min(10);
                round_root_cfg.cut_loop.max_cut_loop_time_s = Some((round_tl * 0.65).min(0.25));
                if best_orig_obj.is_some() {
                    round_root_cfg.heuristics.enable_rounding = true;
                    round_root_cfg.heuristics.enable_feas_pump = false;
                    round_root_cfg.heuristics.enable_adv_heuristics = false;
                    round_root_cfg.heuristics.run_post_cuts = false;
                    let cur_gap = compute_mip_gap(best_orig_obj.unwrap(), best_dual_orig, sense);
                    if root_round == 1 && (!cur_gap.is_finite() || cur_gap > 0.005) {
                        round_root_cfg.heuristics.enable_diving = true;
                        round_root_cfg.heuristics.diving_iter_budget = 400;
                        round_root_cfg.heuristics.diving_time_budget_s =
                            (round_tl * 0.15).min(0.02);
                    } else {
                        round_root_cfg.heuristics.enable_diving = false;
                    }
                }
            }

            let input_mip_ref: &MipProblem = match next_base_mip_opt.as_ref() {
                Some(m) => m,
                None => orig_mip,
            };

            let mut root = run_root(input_mip_ref, &round_root_cfg)?;
            if root_round >= 1 {
                root_restart_elapsed_s += t_rr_start.elapsed().as_secs_f64();
            }

            telemetry.timings.presolve_ms += (root.stats.presolve1_time_s
                + root.stats.probing_time_s
                + root.stats.presolve2_time_s
                + root.stats.symmetry_time_s)
                * 1000.0;
            telemetry.timings.root_lp_ms += root.stats.root_lp_time_s * 1000.0;
            telemetry.timings.root_cuts_ms += root.stats.cut_loop_time_s * 1000.0;
            telemetry.timings.root_heur_ms += (root.stats.heuristics_pre_cuts_time_s
                + root.stats.heuristics_post_cuts_time_s)
                * 1000.0;
            telemetry.lp_iters = telemetry
                .lp_iters
                .saturating_add(root.stats.total_lp_iters + root.stats.heur_lp_iters);
            telemetry.cuts_added = telemetry
                .cuts_added
                .saturating_add((root.stats.cut_loop.cuts_added + root.stats.static_symmetry_cuts) as u64);
            telemetry.used_barrier |= root.stats.used_barrier;
            telemetry.nodes = telemetry.nodes.max(1);

            let prev_obj_shift = undo_chain.total_obj_shift();
            let mut candidate_chain = undo_chain.clone();
            for st in root.undo.stages() {
                candidate_chain.push_stage(st.clone());
            }

            // Helper: uncrush `root.incumbent` (which lives in `input_mip_ref` space) through
            // `undo_chain` (the chain BEFORE this round) back to `orig_mip` space, verify &
            // polish on `orig_mip`, and update `best_orig_*`.
            let mut round_inc_improved_or_tied = false;
            if let Some(ref inc) = root.incumbent {
                let x_orig_raw = if root_round == 0 {
                    Ok(inc.orig_primal.clone())
                } else {
                    undo_chain.uncrush_primal(&inc.orig_primal)
                };
                if let Ok(x_raw) = x_orig_raw {
                    let t_post = Instant::now();
                    let pol_tl = remaining_time_s(deadline).map(|r| r.max(0.1));
                    let polished = polish_original_primal(
                        orig_mip,
                        &x_raw,
                        &cfg.tol,
                        cfg.enable_exact_polish,
                        pol_tl,
                    );
                    if root.status == RootStatus::Optimal || root.status == RootStatus::TimeLimit {
                        telemetry.timings.postsolve_ms += t_post.elapsed().as_secs_f64() * 1000.0;
                    }
                    if let Some((x_orig, obj, metrics, pol_used)) = polished {
                        let better = is_strictly_better(sense, obj, best_orig_obj);
                        let tied = best_orig_obj.map_or(false, |cur| (obj - cur).abs() <= 1e-7);
                        if better || best_orig_primal.is_none() {
                            telemetry.polish_applied |= pol_used;
                            telemetry.feasibility = metrics;
                            best_orig_primal = Some(x_orig);
                            best_orig_obj = Some(obj);
                            round_inc_improved_or_tied = true;
                        } else if tied {
                            round_inc_improved_or_tied = true;
                        }
                    }
                }
            }

            match root.status {
                RootStatus::Infeasible => {
                    if !any_rcf_applied_globally && best_orig_primal.is_none() {
                        telemetry.reduced_rows = root.stats.reduced_rows;
                        telemetry.reduced_cols = root.stats.reduced_cols;
                        telemetry.reduced_nnz = root.stats.reduced_nnz;
                        telemetry.restarts = root_restarts_done as u64;
                        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        return Ok(build_report(
                            orig_mip,
                            MipStatus::Infeasible,
                            None,
                            None,
                            None,
                            telemetry,
                        ));
                    }
                    if let Some(obj) = best_orig_obj {
                        // Infeasibility of an RCF-tightened root restart proves no strictly better
                        // solution exists than our verified feasible incumbent -> Optimal!
                        if any_rcf_applied_globally {
                            let dual = sanitize_optimal_dual_bound(sense, obj, obj, &cfg.tol);
                            telemetry.restarts = root_restarts_done as u64;
                            telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                            return Ok(build_report(
                                orig_mip,
                                MipStatus::Optimal,
                                Some(obj),
                                Some(dual),
                                best_orig_primal,
                                telemetry,
                            ));
                        }
                    }
                    // Defensive fallback: keep prior valid root state and proceed to B&B.
                    break;
                }
                RootStatus::Unbounded => {
                    if root_round == 0 && !any_rcf_applied_globally {
                        telemetry.reduced_rows = root.stats.reduced_rows;
                        telemetry.reduced_cols = root.stats.reduced_cols;
                        telemetry.reduced_nnz = root.stats.reduced_nnz;
                        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        return Ok(build_report(
                            orig_mip,
                            MipStatus::InfeasibleOrUnbounded,
                            None,
                            None,
                            None,
                            telemetry,
                        ));
                    }
                    break;
                }
                RootStatus::NumericalError if root_round >= 1 => {
                    break;
                }
                RootStatus::TimeLimit => {
                    if root.dual_bound.is_finite() {
                        let cand_db =
                            round_dual_with_gran(sense, root.dual_bound + prev_obj_shift, orig_gran);
                        let safe_db = match best_orig_obj {
                            Some(obj) => clamp_dual_against_primal(sense, obj, cand_db, &cfg.tol),
                            None => cand_db,
                        };
                        best_dual_orig = tighten_dual_bound(sense, best_dual_orig, safe_db);
                    }
                    if let Some(obj) = best_orig_obj {
                        if is_gap_closed_orig(sense, obj, best_dual_orig, &cfg.tol) {
                            let dual =
                                sanitize_optimal_dual_bound(sense, obj, best_dual_orig, &cfg.tol);
                            telemetry.restarts = root_restarts_done as u64;
                            telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                            return Ok(build_report(
                                orig_mip,
                                MipStatus::Optimal,
                                Some(obj),
                                Some(dual),
                                best_orig_primal,
                                telemetry,
                            ));
                        }
                    }
                    // On root_round >= 1, TimeLimit may only be the root-restart time cap,
                    // NOT the overall solve deadline! Only return TimeLimit if overall deadline
                    // expired or root_round == 0.
                    if root_round == 0 || remaining_time_s(deadline).map_or(false, |r| r <= 0.0) {
                        telemetry.restarts = root_restarts_done as u64;
                        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        return Ok(build_report(
                            orig_mip,
                            MipStatus::TimeLimit,
                            best_orig_obj,
                            finite_opt(best_dual_orig),
                            best_orig_primal,
                            telemetry,
                        ));
                    }
                    break;
                }
                RootStatus::Optimal | RootStatus::ContinueToBb | RootStatus::NumericalError => {}
            }

            // Commit this root round's composed undo chain and monotonic dual bound.
            undo_chain = candidate_chain;
            telemetry.reduced_rows = root.stats.reduced_rows;
            telemetry.reduced_cols = root.stats.reduced_cols;
            telemetry.reduced_nnz = root.stats.reduced_nnz;
            if root_round >= 1 {
                root_restarts_done += 1;
            }
            if root.stats.cut_loop.rc_bounds_tightened > 0 {
                any_rcf_applied_globally = true;
            }

            let round_dual_raw_orig = if root.dual_bound.is_finite() {
                root.dual_bound + prev_obj_shift
            } else {
                root.dual_bound
            };
            if round_dual_raw_orig.is_finite() {
                let rounded = round_dual_with_gran(sense, round_dual_raw_orig, orig_gran);
                let safe_rounded = match best_orig_obj {
                    Some(obj) => clamp_dual_against_primal(sense, obj, rounded, &cfg.tol),
                    None => rounded,
                };
                best_dual_orig = tighten_dual_bound(sense, best_dual_orig, safe_rounded);
            }

            // Maintain `best_red_primal` in the NEW `root.reduced_mip` coordinate space:
            // prefer this round's incumbent if it improved/tied, else forward-project the
            // prior reduced incumbent through `root.undo.stages()`.
            let prev_red_for_proj = best_red_primal.take();
            if round_inc_improved_or_tied {
                if let Some(ref inc) = root.incumbent {
                    if inc.reduced_primal.len() == root.reduced_mip.n_cols() {
                        best_red_primal = Some(inc.reduced_primal.clone());
                    }
                }
            }
            if best_red_primal.is_none() {
                if let Some(ref prev_red) = prev_red_for_proj {
                    best_red_primal = project_primal_through_undo_stages(
                        root.undo.stages(),
                        prev_red,
                        &root.reduced_mip,
                        &cfg.tol,
                    );
                }
            }

            // Check if exact optimality (or gap closure) is already proven!
            if let Some(obj) = best_orig_obj {
                if is_gap_closed_orig(sense, obj, best_dual_orig, &cfg.tol) {
                    let dual = sanitize_optimal_dual_bound(sense, obj, best_dual_orig, &cfg.tol);
                    telemetry.restarts = root_restarts_done as u64;
                    telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                    return Ok(build_report(
                        orig_mip,
                        MipStatus::Optimal,
                        Some(obj),
                        Some(dual),
                        best_orig_primal,
                        telemetry,
                    ));
                }
            }

            // Apply standalone RCF immediately using our best known `best_orig_obj` (crucial
            // on restart rounds `>= 1` where `run_root` did not know our prior incumbent!).
            current_orbital_valid = true;
            let chain_obj_shift = undo_chain.total_obj_shift();
            if let Some(obj_orig) = best_orig_obj {
                if let (Some(ref lp_sol), Some(ref basis)) = (&root.root_lp, &root.basis) {
                    let inc_in_red = obj_orig - chain_obj_shift;
                    let (bt, _vf) = apply_standalone_rcf(
                        &mut root.reduced_mip,
                        lp_sol,
                        basis,
                        inc_in_red,
                        &cfg.tol,
                    );
                    if bt > 0 {
                        any_rcf_applied_globally = true;
                        current_orbital_valid = false;
                    }
                }
            }

            // Evaluate how many active integers are now fixed in `root.reduced_mip`.
            let total_ints_in_red = root.reduced_mip.n_integers();
            let active_ints_in_red = count_active_integers(&root.reduced_mip, &cfg.tol);
            let fixed_ints_in_red = total_ints_in_red.saturating_sub(active_ints_in_red);
            let fixed_ratio = if total_ints_in_red > 0 {
                (fixed_ints_in_red as f64) / (total_ints_in_red as f64)
            } else {
                0.0
            };

            let shrank_since_prev = root_round == 0
                || root.reduced_mip.n_cols() < prev_round_cols
                || active_ints_in_red < prev_round_active_ints;
            let rcf_triggers_restart = shrank_since_prev
                && total_ints_in_red > 0
                && fixed_ints_in_red > 0
                && (fixed_ratio >= 0.08
                    || fixed_ints_in_red >= 15
                    || active_ints_in_red == 0);

            let can_restart_more = root_round < max_root_restarts
                && (root_restart_time_cap_s - root_restart_elapsed_s) > 0.02
                && remaining_time_s(deadline).map_or(true, |r| r > 0.05)
                && root.reduced_mip.n_cols() > 0;

            if rcf_triggers_restart && can_restart_more {
                prev_round_cols = root.reduced_mip.n_cols();
                prev_round_active_ints = active_ints_in_red;
                next_base_mip_opt =
                    Some(strip_cuts_to_base_mip(&root.reduced_mip, root.base_n_rows));
                current_root_opt = Some(root);
                continue;
            }

            // Adaptive Post-Root LNS Polish on the purged (and RCF-shrunk) root MIP.
            // Run once when RCF cascade pauses/finishes (and allow one quick follow-up if a
            // subsequent RCF cascade shrank the problem by >= 25% cols while gap stays open).
            let allow_lns_now = cfg.enable_lns
                && cfg.lns.post_root.enabled
                && root.reduced_mip.n_cols() > 0
                && !root.reduced_mip.is_pure_lp()
                && (!post_root_lns_ran
                    || (cols_at_first_lns > 0
                        && root.reduced_mip.n_cols() * 4 <= cols_at_first_lns * 3));

            if allow_lns_now {
                let is_followup = post_root_lns_ran;
                let (lns_ctrl, lns_improved) = run_adaptive_post_root_lns(
                    orig_mip,
                    &root,
                    &undo_chain,
                    &cfg,
                    deadline,
                    best_dual_orig,
                    is_followup,
                    &mut best_orig_obj,
                    &mut best_orig_primal,
                    &mut best_red_primal,
                    &mut telemetry,
                );
                if !post_root_lns_ran {
                    post_root_lns_ran = true;
                    cols_at_first_lns = root.reduced_mip.n_cols();
                }
                lns_ctrl_opt = lns_ctrl;

                // Check if post-root LNS closed the optimality gap immediately!
                if let Some(obj) = best_orig_obj {
                    if is_gap_closed_orig(sense, obj, best_dual_orig, &cfg.tol) {
                        let dual =
                            sanitize_optimal_dual_bound(sense, obj, best_dual_orig, &cfg.tol);
                        telemetry.restarts = root_restarts_done as u64;
                        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        return Ok(build_report(
                            orig_mip,
                            MipStatus::Optimal,
                            Some(obj),
                            Some(dual),
                            best_orig_primal,
                            telemetry,
                        ));
                    }
                }

                // If post-root LNS dropped the incumbent, re-run RCF immediately: a sharper
                // primal often unlocks a brand-new cascading root RCF restart!
                if lns_improved {
                    if let Some(obj_orig) = best_orig_obj {
                        if let (Some(ref lp_sol), Some(ref basis)) = (&root.root_lp, &root.basis) {
                            let inc_in_red = obj_orig - chain_obj_shift;
                            let (bt, _vf) = apply_standalone_rcf(
                                &mut root.reduced_mip,
                                lp_sol,
                                basis,
                                inc_in_red,
                                &cfg.tol,
                            );
                            if bt > 0 {
                                any_rcf_applied_globally = true;
                                current_orbital_valid = false;
                            }
                        }
                    }
                    let active_after_lns = count_active_integers(&root.reduced_mip, &cfg.tol);
                    let fixed_after_lns = total_ints_in_red.saturating_sub(active_after_lns);
                    let ratio_after_lns = if total_ints_in_red > 0 {
                        (fixed_after_lns as f64) / (total_ints_in_red as f64)
                    } else {
                        0.0
                    };
                    let lns_triggers_restart = shrank_since_prev
                        && total_ints_in_red > 0
                        && fixed_after_lns > 0
                        && (ratio_after_lns >= 0.08
                            || fixed_after_lns >= 15
                            || active_after_lns == 0);
                    if lns_triggers_restart && can_restart_more {
                        prev_round_cols = root.reduced_mip.n_cols();
                        prev_round_active_ints = active_after_lns;
                        next_base_mip_opt =
                            Some(strip_cuts_to_base_mip(&root.reduced_mip, root.base_n_rows));
                        lns_ctrl_opt = None; // Will be rebuilt on the newly shrunk MIP.
                        current_root_opt = Some(root);
                        continue;
                    }
                }
            }

            current_root_opt = Some(root);
            break;
        }

        let root = current_root_opt.expect("root loop executes at least round 0");
        telemetry.restarts = root_restarts_done as u64;

        // If the restart loop exited early (e.g. root restart time cap) before Post-Root LNS
        // had a chance to run, run adaptive Post-Root LNS now on the final shrunken root MIP.
        if !post_root_lns_ran
            && cfg.enable_lns
            && cfg.lns.post_root.enabled
            && root.reduced_mip.n_cols() > 0
            && !root.reduced_mip.is_pure_lp()
        {
            let (lns_ctrl, _lns_improved) = run_adaptive_post_root_lns(
                orig_mip,
                &root,
                &undo_chain,
                &cfg,
                deadline,
                best_dual_orig,
                false,
                &mut best_orig_obj,
                &mut best_orig_primal,
                &mut best_red_primal,
                &mut telemetry,
            );
            lns_ctrl_opt = lns_ctrl;
            if let Some(obj) = best_orig_obj {
                if is_gap_closed_orig(sense, obj, best_dual_orig, &cfg.tol) {
                    let dual = sanitize_optimal_dual_bound(sense, obj, best_dual_orig, &cfg.tol);
                    telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                    return Ok(build_report(
                        orig_mip,
                        MipStatus::Optimal,
                        Some(obj),
                        Some(dual),
                        best_orig_primal,
                        telemetry,
                    ));
                }
            }
        }

        // If LNS controller was not constructed during post-root polish (e.g. skipped because
        // small/tiny), construct it cleanly for in-tree LNS when enabled.
        if lns_ctrl_opt.is_none()
            && cfg.enable_lns
            && cfg.lns.in_tree.enabled
            && root.reduced_mip.n_cols() > 0
            && !root.reduced_mip.is_pure_lp()
        {
            let mut lns_cfg = build_in_tree_lns_config(&cfg, &root.reduced_mip);
            lns_cfg.post_root.enabled = false;
            let mut ctrl = LnsController::new(&root.reduced_mip, lns_cfg);
            ctrl.set_root_lp_fallback(root.root_lp.clone());
            if let Some(ref red_inc) = best_red_primal {
                let _ = ctrl.submit_incumbent(&root.reduced_mip, red_inc.clone(), "root");
            }
            lns_ctrl_opt = Some(ctrl);
        }

        // ---------------------------------------------------------------------
        // Stage 3: `nm-restart` Pilot-and-Restart Loop Wrapping `nm-bb-tree` +
        //          `nm-node` (`BcNodeEvaluator` with Zero-Re-Solve Root Handoff) +
        //          `nm-lns-bridge` Live Periodic In-Tree LNS Hook
        // ---------------------------------------------------------------------
        let rem_before_bb = remaining_time_s(deadline);
        if rem_before_bb.map_or(false, |r| r <= 0.0) {
            telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            return Ok(build_report(
                orig_mip,
                MipStatus::TimeLimit,
                best_orig_obj,
                finite_opt(best_dual_orig),
                best_orig_primal,
                telemetry,
            ));
        }

        let t_bb = Instant::now();
        let root_chain_obj_shift = undo_chain.total_obj_shift();
        let mut restart_policy_bb = cfg.restart_policy.clone();
        // Smart Mid-Tree Restart Gating: disable mid-tree B&B restarts when gap < 2%.
        restart_policy_bb.near_solved_gap_tol =
            restart_policy_bb.near_solved_gap_tol.max(0.02);
        if let Some(obj) = best_orig_obj {
            let cur_gap = compute_mip_gap(obj, best_dual_orig, sense);
            if cur_gap.is_finite() && cur_gap < 0.02 {
                restart_policy_bb.enabled = false;
            }
        }
        let restart_ctrl = RestartController::new(
            restart_policy_bb,
            cfg.restart_harvest.clone(),
            rem_before_bb,
        );

        let mut round_cuts_added = 0u64;
        let mut round_conflicts_learned = 0u64;
        let mut round_in_tree_lns_imps = 0u64;
        let mut round_in_tree_lns_ms = 0.0f64;
        let mut round_eff_workers = 1usize;
        let mut last_round_primal_red: Option<Vec<f64>> = None;

        let mut initial_lns_ctrl = lns_ctrl_opt.take();

        let restart_res = restart_ctrl.run(
            orig_mip,
            root.reduced_mip.clone(),
            undo_chain,
            best_dual_orig,
            best_red_primal.clone(),
            |ctx| {
                let round_out = run_bb_round(
                    ctx,
                    if ctx.round_index == 0 {
                        Some(&root)
                    } else {
                        None
                    },
                    if ctx.round_index == 0 {
                        current_orbital_valid
                    } else {
                        false
                    },
                    if ctx.round_index == 0 {
                        root_chain_obj_shift
                    } else {
                        0.0
                    },
                    if ctx.round_index == 0 {
                        initial_lns_ctrl.take()
                    } else {
                        None
                    },
                    orig_gran,
                    &cfg,
                    deadline,
                    &mut round_cuts_added,
                    &mut round_conflicts_learned,
                    &mut round_in_tree_lns_imps,
                    &mut round_in_tree_lns_ms,
                    &mut round_eff_workers,
                )?;
                if round_out.primal_reduced.is_some() {
                    last_round_primal_red = round_out.primal_reduced.clone();
                }
                Ok(round_out)
            },
        )?;

        telemetry.timings.bb_ms = t_bb.elapsed().as_secs_f64() * 1000.0;
        telemetry.timings.lns_ms += round_in_tree_lns_ms;
        telemetry.nodes = telemetry.nodes.saturating_add(restart_res.stats.total_nodes);
        telemetry.lp_iters = telemetry
            .lp_iters
            .saturating_add(restart_res.stats.total_lp_iters);
        telemetry.cuts_added = telemetry.cuts_added.saturating_add(round_cuts_added);
        telemetry.conflicts_learned = telemetry
            .conflicts_learned
            .saturating_add(round_conflicts_learned);
        telemetry.restarts = telemetry
            .restarts
            .saturating_add(restart_res.stats.restarts_performed as u64);
        telemetry.lns_improvements = telemetry
            .lns_improvements
            .saturating_add(round_in_tree_lns_imps);
        telemetry.effective_workers = round_eff_workers;

        if restart_res.dual_bound.is_finite() {
            let rounded = round_dual_with_gran(sense, restart_res.dual_bound, orig_gran);
            best_dual_orig = tighten_dual_bound(sense, best_dual_orig, rounded);
        }

        // ---------------------------------------------------------------------
        // Stage 4: Final Postsolve & Exact Original-Space Verification / Polish
        // ---------------------------------------------------------------------
        let t_post = Instant::now();
        if let Some(ref x_cand) = restart_res.primal_orig {
            if let Some((x_orig, new_obj, metrics, pol_used)) = polish_original_primal(
                orig_mip,
                x_cand,
                &cfg.tol,
                cfg.enable_exact_polish,
                Some(0.5),
            ) {
                if is_strictly_better(sense, new_obj, best_orig_obj) || best_orig_primal.is_none() {
                    telemetry.polish_applied |= pol_used;
                    telemetry.feasibility = metrics;
                    best_orig_obj = Some(new_obj);
                    best_orig_primal = Some(x_orig);
                }
            }
        }
        // Also recover & polish the final B&B reduced incumbent directly through `undo_chain`:
        // if continuous substitution drift slightly exceeded `tol.feas` during uncrushing inside
        // `RestartController`, `polish_original_primal` repairs continuous variables via exact LP
        // polishing and verifies strict original-space feasibility!
        if let Some(ref red_x) = last_round_primal_red {
            if red_x.len() == restart_res.final_mip.n_cols() {
                if let Ok(raw_orig) = restart_res.undo_chain.uncrush_primal(red_x) {
                    if let Some((x_orig, new_obj, metrics, pol_used)) = polish_original_primal(
                        orig_mip,
                        &raw_orig,
                        &cfg.tol,
                        cfg.enable_exact_polish,
                        Some(0.5),
                    ) {
                        if is_strictly_better(sense, new_obj, best_orig_obj)
                            || best_orig_primal.is_none()
                        {
                            telemetry.polish_applied |= pol_used;
                            telemetry.feasibility = metrics;
                            best_orig_obj = Some(new_obj);
                            best_orig_primal = Some(x_orig);
                        }
                    }
                }
            }
        }
        telemetry.timings.postsolve_ms += t_post.elapsed().as_secs_f64() * 1000.0;

        if restart_res.status == MipStatus::Infeasible && any_rcf_applied_globally {
            if let Some(obj) = best_orig_obj {
                best_dual_orig = tighten_dual_bound(sense, best_dual_orig, obj);
            }
        }

        let final_status = resolve_final_mip_status(
            restart_res.status,
            sense,
            best_orig_obj,
            best_dual_orig,
            best_orig_primal.is_some(),
            &cfg.tol,
        );

        let (final_obj, final_dual, final_primal) = match final_status {
            MipStatus::Infeasible | MipStatus::Unbounded | MipStatus::InfeasibleOrUnbounded => {
                (None, None, None)
            }
            MipStatus::Optimal => {
                let obj = best_orig_obj.unwrap_or(f64::NAN);
                let db = sanitize_optimal_dual_bound(sense, obj, best_dual_orig, &cfg.tol);
                (finite_opt(obj), finite_opt(db), best_orig_primal)
            }
            _ => {
                let db = match (best_orig_obj, finite_opt(best_dual_orig)) {
                    (Some(obj), Some(d)) => {
                        Some(clamp_dual_against_primal(sense, obj, d, &cfg.tol))
                    }
                    (_, d) => d,
                };
                (best_orig_obj, db, best_orig_primal)
            }
        };

        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok(build_report(
            orig_mip,
            final_status,
            final_obj,
            final_dual,
            final_primal,
            telemetry,
        ))
    }

    /// Pure LP fast path: algebraic presolve -> adaptive LP solver (Dual Simplex or Barrier +
    /// Crossover) -> uncrush -> exact original-space verification & optional LP polish.
    fn solve_pure_lp(
        &self,
        orig_mip: &MipProblem,
        cfg: &SolverConfig,
        deadline: Option<Instant>,
        t_total: Instant,
        mut telemetry: SolveTelemetry,
    ) -> Result<SolveReport, SolverError> {
        let t_pre = Instant::now();
        let mut pre_cfg = cfg.root.preprocess.presolve.clone();
        pre_cfg.tol = cfg.tol;
        let pre = presolve(orig_mip, &pre_cfg)?;
        telemetry.timings.presolve_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

        let (work_mip, undo_opt) = match pre.status {
            PresolveStatus::Infeasible => {
                telemetry.reduced_rows = pre.reduced.n_rows();
                telemetry.reduced_cols = pre.reduced.n_cols();
                telemetry.reduced_nnz = pre.reduced.nnz();
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                return Ok(build_report(
                    orig_mip,
                    MipStatus::Infeasible,
                    None,
                    None,
                    None,
                    telemetry,
                ));
            }
            PresolveStatus::Solved => {
                let t_post = Instant::now();
                let x_raw = pre.undo.uncrush_primal(&[])?;
                let polished = polish_original_primal(
                    orig_mip,
                    &x_raw,
                    &cfg.tol,
                    cfg.enable_exact_polish,
                    remaining_time_s(deadline),
                );
                telemetry.timings.postsolve_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                if let Some((x_orig, obj, metrics, pol_used)) = polished {
                    telemetry.polish_applied = pol_used;
                    telemetry.feasibility = metrics;
                    telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                    return Ok(build_report(
                        orig_mip,
                        MipStatus::Optimal,
                        Some(obj),
                        Some(obj),
                        Some(x_orig),
                        telemetry,
                    ));
                }
                (orig_mip.clone(), None)
            }
            PresolveStatus::UnboundedOrInfeasible => (orig_mip.clone(), None),
            PresolveStatus::Reduced => (pre.reduced, Some(pre.undo)),
        };

        telemetry.reduced_rows = work_mip.n_rows();
        telemetry.reduced_cols = work_mip.n_cols();
        telemetry.reduced_nnz = work_mip.nnz();

        let t_lp = Instant::now();
        let outcome = solve_root_lp(&work_mip.lp, &cfg.root.lp, remaining_time_s(deadline))?;
        telemetry.timings.root_lp_ms = t_lp.elapsed().as_secs_f64() * 1000.0;
        telemetry.used_barrier = outcome.used_barrier;
        telemetry.lp_iters = outcome.simplex_iters + outcome.barrier_iters;

        match outcome.status {
            DualStatus::Optimal => {
                let t_post = Instant::now();
                let raw_orig = match undo_opt {
                    Some(ref undo) => undo.uncrush_primal(&outcome.solution.primal)?,
                    None => outcome.solution.primal.clone(),
                };
                if let Some((x_orig, obj, metrics, pol_used)) = polish_original_primal(
                    orig_mip,
                    &raw_orig,
                    &cfg.tol,
                    cfg.enable_exact_polish,
                    remaining_time_s(deadline),
                ) {
                    telemetry.polish_applied = pol_used;
                    telemetry.feasibility = metrics;
                    telemetry.timings.postsolve_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                    telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                    return Ok(build_report(
                        orig_mip,
                        MipStatus::Optimal,
                        Some(obj),
                        Some(obj),
                        Some(x_orig),
                        telemetry,
                    ));
                }
                let fallback =
                    solve_root_lp(&orig_mip.lp, &cfg.root.lp, remaining_time_s(deadline))?;
                telemetry.lp_iters += fallback.simplex_iters + fallback.barrier_iters;
                if fallback.status == DualStatus::Optimal {
                    if let Some((x_orig, obj, metrics, pol_used)) = polish_original_primal(
                        orig_mip,
                        &fallback.solution.primal,
                        &cfg.tol,
                        false,
                        None,
                    ) {
                        telemetry.polish_applied = pol_used;
                        telemetry.feasibility = metrics;
                        telemetry.timings.postsolve_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                        telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                        return Ok(build_report(
                            orig_mip,
                            MipStatus::Optimal,
                            Some(obj),
                            Some(obj),
                            Some(x_orig),
                            telemetry,
                        ));
                    }
                }
                telemetry.timings.postsolve_ms = t_post.elapsed().as_secs_f64() * 1000.0;
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                Ok(build_report(
                    orig_mip,
                    MipStatus::NumericalError,
                    None,
                    None,
                    None,
                    telemetry,
                ))
            }
            DualStatus::Infeasible => {
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                Ok(build_report(
                    orig_mip,
                    MipStatus::Infeasible,
                    None,
                    None,
                    None,
                    telemetry,
                ))
            }
            DualStatus::Unbounded => {
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                Ok(build_report(
                    orig_mip,
                    MipStatus::Unbounded,
                    None,
                    None,
                    None,
                    telemetry,
                ))
            }
            DualStatus::TimeLimit => {
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                Ok(build_report(
                    orig_mip,
                    MipStatus::TimeLimit,
                    None,
                    None,
                    None,
                    telemetry,
                ))
            }
            _ => {
                telemetry.timings.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
                Ok(build_report(
                    orig_mip,
                    MipStatus::NumericalError,
                    None,
                    None,
                    None,
                    telemetry,
                ))
            }
        }
    }
}

/// Executes one Branch-and-Cut round inside [`RestartController::run`], wrapping
/// `BcNodeEvaluator` with `HarvestingEvaluator` (live pilot monitoring with zero wasted nodes
/// when no restart triggers) and attaching `LnsNodeHook` + `LnsSolutionHook` for periodic
/// in-tree LNS.
#[allow(clippy::too_many_arguments)]
fn run_bb_round(
    ctx: &nm_restart::RestartRoundContext<'_>,
    root_handoff: Option<&RootResult>,
    root_orbital_valid: bool,
    root_obj_shift: f64,
    reused_lns_ctrl: Option<LnsController>,
    orig_gran: Option<ObjGranularity>,
    cfg: &SolverConfig,
    deadline: Option<Instant>,
    cuts_acc: &mut u64,
    conflicts_acc: &mut u64,
    in_tree_lns_imps: &mut u64,
    in_tree_lns_ms: &mut f64,
    eff_workers_out: &mut usize,
) -> Result<RoundSearchOutcome, CoreError> {
    let t_round = Instant::now();
    let mut work_mip = ctx.current_mip.clone();
    work_mip.lp.ensure_csr();
    let sense = work_mip.lp.sense;
    let tol = cfg.tol;

    let obj_shift = root_obj_shift;
    let mut extra_lp_iters = 0u64;

    // Determine initial LP solution, basis, probing tables, and orbital fixer for this round.
    let (base_n_rows, pre_root_lp, root_basis, clique_table, impl_graph, lifted_bounds, orbital_fixer) =
        if let Some(root) = root_handoff {
            let orbital = if cfg.node.enable_orbital_fixing
                && root_orbital_valid
                && root.stats.symmetry_generators > 0
            {
                Some(Arc::new(root.orbital_fixer.clone()))
            } else {
                None
            };
            let lp_ok = root
                .root_lp
                .clone()
                .filter(|s| s.status == LpStatus::Optimal && s.primal.len() == work_mip.n_cols());
            let basis_ok = root
                .basis
                .clone()
                .filter(|b| b.is_valid(work_mip.n_rows(), work_mip.n_cols()));
            (
                root.base_n_rows.min(work_mip.n_rows()),
                lp_ok,
                basis_ok,
                Some(Arc::new(root.clique_table.clone())),
                Some(Arc::new(root.impl_graph.clone())),
                root.lifted_bounds.clone(),
                orbital,
            )
        } else {
            // Restarted round (round >= 1): solve root LP on freshly tightened & re-presolved MIP.
            let rem_s = ctx.remaining_time.map(|d| d.as_secs_f64());
            let lp_out = solve_root_lp(&work_mip.lp, &cfg.root.lp, rem_s)?;
            extra_lp_iters = lp_out.simplex_iters + lp_out.barrier_iters;
            match lp_out.status {
                DualStatus::Infeasible => {
                    return Ok(RoundSearchOutcome {
                        status: MipStatus::Infeasible,
                        primal_reduced: None,
                        incumbent_obj: match sense {
                            Sense::Min => f64::INFINITY,
                            Sense::Max => f64::NEG_INFINITY,
                        },
                        dual_bound: match sense {
                            Sense::Min => f64::INFINITY,
                            Sense::Max => f64::NEG_INFINITY,
                        },
                        nodes_evaluated: 1,
                        lp_iters: extra_lp_iters,
                        solve_time_s: t_round.elapsed().as_secs_f64(),
                        bounds_used_cutoff: None,
                    });
                }
                DualStatus::Optimal => {
                    let is_int = lp_out.solution.primal.len() == work_mip.n_cols()
                        && work_mip.var_types.iter().enumerate().all(|(j, vt)| {
                            !vt.is_integral()
                                || (lp_out.solution.primal[j].is_finite()
                                    && tol.is_integer(lp_out.solution.primal[j]))
                        });
                    if is_int {
                        if let Some((clean, clean_obj)) =
                            polish_and_verify(&work_mip, &lp_out.solution.primal, &tol)
                        {
                            return Ok(RoundSearchOutcome {
                                status: MipStatus::Optimal,
                                primal_reduced: Some(clean),
                                incumbent_obj: clean_obj,
                                dual_bound: clean_obj,
                                nodes_evaluated: 1,
                                lp_iters: extra_lp_iters,
                                solve_time_s: t_round.elapsed().as_secs_f64(),
                                bounds_used_cutoff: None,
                            });
                        }
                    }
                    let b = lp_out.solver.basis();
                    let basis_ok = if b.is_valid(work_mip.n_rows(), work_mip.n_cols()) {
                        Some(b)
                    } else {
                        None
                    };
                    (
                        work_mip.n_rows(),
                        Some(lp_out.solution),
                        basis_ok,
                        None,
                        None,
                        Vec::new(),
                        None,
                    )
                }
                DualStatus::TimeLimit => {
                    return Ok(RoundSearchOutcome {
                        status: MipStatus::TimeLimit,
                        primal_reduced: None,
                        incumbent_obj: match sense {
                            Sense::Min => f64::INFINITY,
                            Sense::Max => f64::NEG_INFINITY,
                        },
                        dual_bound: ctx.known_dual_bound,
                        nodes_evaluated: 0,
                        lp_iters: extra_lp_iters,
                        solve_time_s: t_round.elapsed().as_secs_f64(),
                        bounds_used_cutoff: None,
                    });
                }
                _ => (work_mip.n_rows(), None, None, None, None, Vec::new(), None),
            }
        };

    // Verify warm incumbent in `work_mip` coordinates if available.
    let mut verified_inc: Option<(Vec<f64>, f64)> = None;
    if let Some(warm_x) = ctx.warm_incumbent_reduced {
        if let Some((clean, red_obj)) = polish_and_verify(&work_mip, warm_x, &tol) {
            verified_inc = Some((clean, to_min_bound(red_obj, sense)));
        }
    }

    let mut root_lb_min = if ctx.known_dual_bound.is_finite() {
        to_min_bound(ctx.known_dual_bound - obj_shift, sense)
    } else {
        f64::NEG_INFINITY
    };
    if let Some(ref rlp) = pre_root_lp {
        if rlp.obj.is_finite() {
            root_lb_min = root_lb_min.max(to_min_bound(rlp.obj, sense));
        }
    }

    // Build live in-tree LNS hooks (`LnsNodeHook` + `LnsSolutionHook`) when enabled.
    let lns_ctrl_arc: Option<Arc<Mutex<LnsController>>> =
        if cfg.enable_lns && cfg.lns.in_tree.enabled && !work_mip.is_pure_lp() {
            let mut ctrl = reused_lns_ctrl.unwrap_or_else(|| {
                let lns_cfg = build_in_tree_lns_config(cfg, &work_mip);
                LnsController::new(&work_mip, lns_cfg)
            });
            if pre_root_lp.is_some() {
                ctrl.set_root_lp_fallback(pre_root_lp.clone());
            }
            if let Some((ref inc_x, _)) = verified_inc {
                let _ = ctrl.submit_incumbent(&work_mip, inc_x.clone(), "warm");
            }
            Some(Arc::new(Mutex::new(ctrl)))
        } else {
            None
        };

    let lns_stats_before = lns_ctrl_arc.as_ref().map(|c| {
        let g = c.lock().expect("LnsController lock poisoned");
        (g.stats().in_tree_improvements, g.stats().in_tree_time_s)
    });

    let work_mip_arc = Arc::new(work_mip);
    let hooks: BcSolveHooks = match lns_ctrl_arc {
        Some(ref ctrl_arc) => {
            LnsNodeHook::build_bc_hooks(Arc::clone(&work_mip_arc), Arc::clone(ctrl_arc), deadline)
        }
        None => BcSolveHooks::default(),
    };

    let mut bb_cfg = cfg.bb.clone();
    bb_cfg.n_cols = work_mip_arc.n_cols();
    let root_lb_orig = if root_lb_min.is_finite() {
        Some(from_min_bound(root_lb_min, sense) + obj_shift)
    } else {
        None
    };
    bb_cfg.tolerances = compute_bb_gap_tolerances(
        &tol,
        obj_shift,
        ctx.known_incumbent_obj,
        root_lb_orig,
    );
    bb_cfg.worker_footprint = Some(WorkerFootprint::from_problem_dims(
        work_mip_arc.n_rows(),
        work_mip_arc.nnz(),
    ));
    // Live pilot monitoring inside `HarvestingEvaluator` interrupts the tree ONLY when a
    // restart triggers, so pass the full remaining time budget and user node limit here.
    bb_cfg.time_limit = ctx.remaining_time;
    bb_cfg.node_limit = cfg.node_limit;
    if let Some(inc_orig) = ctx.known_incumbent_obj {
        if inc_orig.is_finite() {
            bb_cfg.initial_cutoff = to_min_bound(inc_orig - obj_shift, sense);
        }
    }
    if let Some((_, inc_min)) = verified_inc {
        bb_cfg.initial_cutoff = bb_cfg.initial_cutoff.min(inc_min);
    }

    let mut node_cfg = cfg.node.clone();
    node_cfg.tolerances = tol;
    node_cfg.simplex.tol = tol;

    let mut shared_ctx_val =
        BcSharedContext::from_arc(Arc::clone(&work_mip_arc), orbital_fixer, node_cfg)
            .with_base_orig_rows(base_n_rows)
            .with_probing(clique_table, impl_graph, lifted_bounds)
            .with_pre_solved_root_lp(pre_root_lp)
            .with_initial_incumbent(verified_inc.clone())
            .with_node_hook(hooks.node_hook);
    if shared_ctx_val.obj_granularity.is_none() {
        if let Some(g) = orig_gran {
            shared_ctx_val.obj_granularity = Some(ObjGranularity {
                offset_min: g.offset_min - sense.sign() * obj_shift,
                step: g.step,
            });
        }
    }
    if let Some(g) = shared_ctx_val.obj_granularity {
        if root_lb_min.is_finite() {
            root_lb_min = g.round_dual_bound(root_lb_min);
        }
    }
    let shared_ctx = Arc::new(shared_ctx_val);
    if root_lb_min.is_finite() {
        shared_ctx.raise_global_dual_lb(root_lb_min);
    }

    let root_node = match root_basis {
        Some(b) => BbNode::root_with_basis(root_lb_min, b),
        None => BbNode::root(root_lb_min),
    };

    let mut engine = BbEngine::new(bb_cfg);
    if let Some(sol_hook) = hooks.solution_hook {
        engine = engine.with_solution_hook(sol_hook);
    }
    let harvest_buf = Arc::clone(&ctx.harvest_buffer);
    let bb_res = engine.solve_with_factory(root_node, |wid| {
        let inner = BcNodeEvaluator::new(wid, Arc::clone(&shared_ctx))
            .expect("BcNodeEvaluator initialization failed on validated MIP");
        HarvestingEvaluator::new(inner, Arc::clone(&harvest_buf))
    });

    let bc_tele = shared_ctx.telemetry_snapshot();
    *cuts_acc = cuts_acc.saturating_add(bc_tele.cuts_added + bc_tele.adv_cuts_added);
    *conflicts_acc = conflicts_acc.saturating_add(bc_tele.conflicts_learned);
    *eff_workers_out = (*eff_workers_out).max(bb_res.stats.thread_plan.effective_workers);

    if let (Some(ctrl_arc), Some((prev_imps, prev_t))) = (lns_ctrl_arc, lns_stats_before) {
        if let Ok(g) = ctrl_arc.lock() {
            let st = g.stats();
            *in_tree_lns_imps = in_tree_lns_imps
                .saturating_add(st.in_tree_improvements.saturating_sub(prev_imps));
            *in_tree_lns_ms += ((st.in_tree_time_s - prev_t).max(0.0)) * 1000.0;
        }
    }

    let bb_dual_min = bb_res.dual_bound.max(root_lb_min);
    let bb_dual_orig = if bb_dual_min.is_finite() {
        from_min_bound(bb_dual_min, sense) + obj_shift
    } else {
        match sense {
            Sense::Min => f64::NEG_INFINITY,
            Sense::Max => f64::INFINITY,
        }
    };

    let inc_obj_orig = if bb_res.incumbent_obj.is_finite() {
        from_min_bound(bb_res.incumbent_obj, sense) + obj_shift
    } else {
        match sense {
            Sense::Min => f64::INFINITY,
            Sense::Max => f64::NEG_INFINITY,
        }
    };

    // Preserve exact gap-bounded dual bound when mip_rel_gap / mip_abs_gap > 0 so
    // RestartController never inflates dual_bound above `bb_dual_orig`.
    let bounds_used_cutoff = if (tol.mip_rel_gap > 0.0 || tol.mip_abs_gap > 0.0)
        && bb_dual_orig.is_finite()
    {
        Some(bb_dual_orig)
    } else {
        None
    };

    Ok(RoundSearchOutcome {
        status: bb_res.status,
        primal_reduced: bb_res.primal,
        incumbent_obj: inc_obj_orig,
        dual_bound: bb_dual_orig,
        nodes_evaluated: bb_res.stats.nodes_evaluated,
        lp_iters: bb_res.stats.lp_iters.saturating_add(extra_lp_iters),
        solve_time_s: t_round.elapsed().as_secs_f64(),
        bounds_used_cutoff,
    })
}

#[inline]
fn round_dual_with_gran(sense: Sense, dual_bound: f64, gran: Option<ObjGranularity>) -> f64 {
    if !dual_bound.is_finite() {
        return dual_bound;
    }
    match gran {
        Some(g) => {
            let lb_min = to_min_bound(dual_bound, sense);
            let rounded_min = g.round_dual_bound(lb_min);
            from_min_bound(rounded_min, sense)
        }
        None => dual_bound,
    }
}

#[inline]
fn remaining_time_s(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|dl| dl.saturating_duration_since(Instant::now()).as_secs_f64())
}

#[inline]
fn finite_opt(v: f64) -> Option<f64> {
    if v.is_finite() {
        Some(if v == 0.0 { 0.0 } else { v })
    } else {
        None
    }
}

#[inline]
fn is_strictly_better(sense: Sense, cand: f64, current: Option<f64>) -> bool {
    if !cand.is_finite() {
        return false;
    }
    match current {
        None => true,
        Some(cur) if !cur.is_finite() => true,
        Some(cur) => match sense {
            Sense::Min => cand < cur - 1e-9,
            Sense::Max => cand > cur + 1e-9,
        },
    }
}

#[inline]
fn tighten_dual_bound(sense: Sense, a: f64, b: f64) -> f64 {
    if !a.is_finite() {
        return b;
    }
    if !b.is_finite() {
        return a;
    }
    match sense {
        Sense::Min => a.max(b),
        Sense::Max => a.min(b),
    }
}

#[inline]
pub(crate) fn is_gap_closed_orig(sense: Sense, obj: f64, dual_bound: f64, tol: &Tolerances) -> bool {
    if !obj.is_finite() || !dual_bound.is_finite() {
        return false;
    }
    let abs_gap = sense.sign() * (obj - dual_bound);
    if abs_gap <= tol.mip_abs_gap {
        return true;
    }
    compute_mip_gap(obj, dual_bound, sense) <= tol.mip_rel_gap
}

/// Computes slightly inward-tightened MIP gap tolerances for `BbEngine` so any node pruned
/// in shifted/reduced coordinates (`inc_red = inc_orig - obj_shift`) strictly satisfies
/// [`is_gap_closed_orig`] back in original space after IEEE-754 float rounding, `obj_shift`
/// re-addition, and original-space continuous LP polishing.
pub(crate) fn compute_bb_gap_tolerances(
    tol: &Tolerances,
    obj_shift: f64,
    known_incumbent_orig: Option<f64>,
    root_lb_orig: Option<f64>,
) -> Tolerances {
    const GAP_INWARD_FACTOR: f64 = 1.0 - 1e-4;
    let mut bb_tol = *tol;

    if bb_tol.mip_rel_gap > 0.0 {
        let mut rel = bb_tol.mip_rel_gap * GAP_INWARD_FACTOR;
        if obj_shift != 0.0 {
            if let Some(inc_orig) = known_incumbent_orig.filter(|v| v.is_finite()) {
                let orig_scale = inc_orig.abs().max(1e-10);
                let red_scale = (inc_orig - obj_shift).abs().max(1e-10);
                if orig_scale < red_scale {
                    rel *= orig_scale / red_scale;
                }
            } else if let Some(lb_orig) = root_lb_orig.filter(|v| v.is_finite() && v.abs() > 1e-3) {
                let orig_scale = lb_orig.abs();
                let red_scale = (lb_orig - obj_shift).abs().max(1e-10);
                if orig_scale < red_scale {
                    rel *= (orig_scale / red_scale).max(0.01);
                }
            }
        }
        bb_tol.mip_rel_gap = rel.max(0.0);
    }

    if bb_tol.mip_abs_gap > 0.0 {
        let mut abs = bb_tol.mip_abs_gap * GAP_INWARD_FACTOR;
        let ref_scale = known_incumbent_orig
            .filter(|v| v.is_finite())
            .map(|v| v.abs().max((v - obj_shift).abs()))
            .or_else(|| {
                root_lb_orig
                    .filter(|v| v.is_finite())
                    .map(|v| v.abs().max((v - obj_shift).abs()))
            })
            .unwrap_or(1.0)
            .max(1.0);
        let ulp_guard = 64.0 * f64::EPSILON * ref_scale;
        abs = (abs - ulp_guard).max(0.0);
        bb_tol.mip_abs_gap = abs;
    }

    bb_tol
}

/// Resolves the final MIP status strictly enforcing `gap <= requested_gap` (via
/// [`is_gap_closed_orig`]) before accepting `MipStatus::Optimal`.
///
/// Only when both `mip_rel_gap == 0.0` and `mip_abs_gap == 0.0` and the tree was fully
/// exhausted (`restart_status == MipStatus::Optimal`), residual LP simplex optimality
/// noise within `tol.opt * (1.0 + |obj|)` is permitted so exact continuous-variable solves
/// are not downgraded by irreducible LP solver tolerance.
pub(crate) fn resolve_final_mip_status(
    restart_status: MipStatus,
    sense: Sense,
    best_orig_obj: Option<f64>,
    best_dual_orig: f64,
    has_orig_primal: bool,
    tol: &Tolerances,
) -> MipStatus {
    match restart_status {
        MipStatus::Optimal => {
            if let Some(obj) = best_orig_obj {
                let exact_zero_tol = tol.mip_rel_gap == 0.0 && tol.mip_abs_gap == 0.0;
                let lp_noise_ok = exact_zero_tol
                    && best_dual_orig.is_finite()
                    && sense.sign() * (obj - best_dual_orig) <= tol.opt * (1.0 + obj.abs());
                if is_gap_closed_orig(sense, obj, best_dual_orig, tol) || lp_noise_ok {
                    MipStatus::Optimal
                } else {
                    MipStatus::Feasible
                }
            } else {
                MipStatus::NumericalError
            }
        }
        MipStatus::Infeasible => {
            if has_orig_primal {
                MipStatus::Optimal
            } else {
                MipStatus::Infeasible
            }
        }
        MipStatus::TimeLimit => {
            if let Some(obj) = best_orig_obj {
                if is_gap_closed_orig(sense, obj, best_dual_orig, tol) {
                    MipStatus::Optimal
                } else {
                    MipStatus::TimeLimit
                }
            } else {
                MipStatus::TimeLimit
            }
        }
        MipStatus::NodeLimit => {
            if let Some(obj) = best_orig_obj {
                if is_gap_closed_orig(sense, obj, best_dual_orig, tol) {
                    MipStatus::Optimal
                } else {
                    MipStatus::NodeLimit
                }
            } else {
                MipStatus::NodeLimit
            }
        }
        other => other,
    }
}

/// Ensures dual_bound never slightly overshoots primal obj due to floating-point rounding on
/// proven optimal solutions.
#[inline]
fn sanitize_optimal_dual_bound(sense: Sense, obj: f64, dual_bound: f64, tol: &Tolerances) -> f64 {
    if !dual_bound.is_finite() {
        return obj;
    }
    clamp_dual_against_primal(sense, obj, dual_bound, tol)
}

#[inline]
fn clamp_dual_against_primal(sense: Sense, obj: f64, dual_bound: f64, _tol: &Tolerances) -> f64 {
    if !obj.is_finite() || !dual_bound.is_finite() {
        return dual_bound;
    }
    match sense {
        Sense::Min => dual_bound.min(obj),
        Sense::Max => dual_bound.max(obj),
    }
}

fn build_report(
    orig_mip: &MipProblem,
    status: MipStatus,
    obj: Option<f64>,
    dual_bound: Option<f64>,
    primal: Option<Vec<f64>>,
    mut telemetry: SolveTelemetry,
) -> SolveReport {
    let gap = match (status, obj, dual_bound) {
        (MipStatus::Optimal, Some(o), Some(d)) => Some(compute_mip_gap(o, d, orig_mip.lp.sense)),
        (MipStatus::Optimal, Some(_), None) => Some(0.0),
        (_, Some(o), Some(d)) => finite_opt(compute_mip_gap(o, d, orig_mip.lp.sense)),
        _ => None,
    };

    if telemetry.timings.total_ms < 0.0 {
        telemetry.timings = StageTimings::default();
    }

    SolveReport {
        instance_name: orig_mip.lp.name.clone(),
        sense: orig_mip.lp.sense,
        status,
        obj,
        dual_bound,
        gap,
        primal,
        col_names: orig_mip.lp.col_names.clone(),
        telemetry,
    }
}

/// Strips appended root cuts (`base_n_rows..n_rows`) from `reduced_mip`, preserving all base
/// rows `0..base_n_rows` and all tightened variable bounds (including root RCF fixings) so a
/// cascading root restart starts cleanly without double-carrying old slack cuts.
pub(crate) fn strip_cuts_to_base_mip(reduced_mip: &MipProblem, base_n_rows: usize) -> MipProblem {
    let m = reduced_mip.n_rows();
    let keep_m = base_n_rows.min(m);
    if keep_m == m {
        let mut out = reduced_mip.clone();
        out.lp.ensure_csr();
        return out;
    }

    let n = reduced_mip.n_cols();
    let mut col_starts = Vec::with_capacity(n + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_starts.push(0usize);

    for j in 0..n {
        let (rows, vals) = reduced_mip.lp.csc.col(j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            if (r as usize) < keep_m {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_starts.push(row_indices.len());
    }

    let csc = CscMatrix::from_raw(keep_m, n, col_starts, row_indices, values)
        .expect("strip_cuts_to_base_mip produced valid CSC");
    let row_names = if reduced_mip.lp.row_names.len() >= keep_m {
        reduced_mip.lp.row_names[..keep_m].to_vec()
    } else {
        Vec::new()
    };

    let mut lp = LpProblem {
        name: reduced_mip.lp.name.clone(),
        sense: reduced_mip.lp.sense,
        obj_offset: reduced_mip.lp.obj_offset,
        obj: reduced_mip.lp.obj.clone(),
        lower: reduced_mip.lp.lower.clone(),
        upper: reduced_mip.lp.upper.clone(),
        row_sense: reduced_mip.lp.row_sense[..keep_m].to_vec(),
        rhs: reduced_mip.lp.rhs[..keep_m].to_vec(),
        range_val: reduced_mip.lp.range_val[..keep_m].to_vec(),
        csc,
        csr: None,
        col_names: reduced_mip.lp.col_names.clone(),
        row_names,
    };
    lp.ensure_csr();
    MipProblem {
        lp,
        var_types: reduced_mip.var_types.clone(),
    }
}

/// Applies exact sense-aware Reduced-Cost Fixing directly onto `mip` bounds using an optimal LP
/// solution `lp_sol` and basis `basis` against `inc_obj_in_mip_space` (expressed in `mip`'s
/// objective coordinates, i.e., `orig_inc_obj - undo_chain.total_obj_shift()`).
///
/// Returns `(bounds_tightened, int_vars_fixed)`.
pub(crate) fn apply_standalone_rcf(
    mip: &mut MipProblem,
    lp_sol: &LpSolution,
    basis: &Basis,
    inc_obj_in_mip_space: f64,
    tol: &Tolerances,
) -> (usize, usize) {
    let n = mip.n_cols();
    if lp_sol.status != LpStatus::Optimal
        || !lp_sol.obj.is_finite()
        || !inc_obj_in_mip_space.is_finite()
        || lp_sol.reduced_costs.len() != n
        || basis.col_status.len() != n
    {
        return (0, 0);
    }

    let sign = mip.lp.sense.sign();
    let gap = sign * (inc_obj_in_mip_space - lp_sol.obj);
    let scale = 1.0 + inc_obj_in_mip_space.abs().max(lp_sol.obj.abs());
    if gap < -1e-5 * scale {
        return (0, 0);
    }
    let gap_safe = gap.max(0.0) + 1e-6 * scale;
    let rc_min_tol = 1e-6;

    let mut bounds_tightened = 0usize;
    let mut int_vars_fixed = 0usize;

    for j in 0..n {
        let lo = mip.lp.lower[j];
        let hi = mip.lp.upper[j];
        if lo.is_finite() && hi.is_finite() && (hi - lo) <= tol.feas {
            continue;
        }
        let rc_min = sign * lp_sol.reduced_costs[j];
        if !rc_min.is_finite() {
            continue;
        }
        let is_int = mip.var_types[j].is_integral();

        match basis.col_status[j] {
            BasisStatus::AtLower if rc_min > rc_min_tol && lo.is_finite() => {
                let delta_max = gap_safe / rc_min;
                if !delta_max.is_finite() || delta_max < 0.0 {
                    continue;
                }
                let new_hi = if is_int {
                    let cand = (lo + delta_max).floor().max(lo);
                    if rc_min * ((cand + 1.0) - lo) <= gap_safe {
                        continue;
                    }
                    if cand < hi - 1e-9 {
                        cand
                    } else {
                        continue;
                    }
                } else {
                    let cand = lo + delta_max;
                    let improve_ok = !hi.is_finite()
                        || cand < hi - 1e-4 * (1.0 + hi.abs()).max(hi - lo).min(1e6);
                    if improve_ok && cand >= lo && cand < hi - tol.feas {
                        cand
                    } else {
                        continue;
                    }
                };
                mip.lp.upper[j] = new_hi;
                bounds_tightened += 1;
                if is_int && (new_hi - lo).abs() <= tol.feas {
                    int_vars_fixed += 1;
                }
            }
            BasisStatus::AtUpper if rc_min < -rc_min_tol && hi.is_finite() => {
                let abs_rc = -rc_min;
                let delta_max = gap_safe / abs_rc;
                if !delta_max.is_finite() || delta_max < 0.0 {
                    continue;
                }
                let new_lo = if is_int {
                    let cand = (hi - delta_max).ceil().min(hi);
                    if abs_rc * (hi - (cand - 1.0)) <= gap_safe {
                        continue;
                    }
                    if cand > lo + 1e-9 {
                        cand
                    } else {
                        continue;
                    }
                } else {
                    let cand = hi - delta_max;
                    let improve_ok = !lo.is_finite()
                        || cand > lo + 1e-4 * (1.0 + lo.abs()).max(hi - lo).min(1e6);
                    if improve_ok && cand <= hi && cand > lo + tol.feas {
                        cand
                    } else {
                        continue;
                    }
                };
                mip.lp.lower[j] = new_lo;
                bounds_tightened += 1;
                if is_int && (hi - new_lo).abs() <= tol.feas {
                    int_vars_fixed += 1;
                }
            }
            _ => {}
        }
    }

    (bounds_tightened, int_vars_fixed)
}

/// Forward-projects a feasible primal vector through a sequence of presolve `UndoStack` stages
/// onto `target_mip`, returning a strictly verified primal vector in `target_mip` coordinates if
/// it remains feasible.
fn project_primal_through_undo_stages(
    stages: &[UndoStack],
    prev_primal: &[f64],
    target_mip: &MipProblem,
    tol: &Tolerances,
) -> Option<Vec<f64>> {
    let mut cur = prev_primal.to_vec();
    for (idx, stage) in stages.iter().enumerate() {
        let next_n_cols = if idx + 1 < stages.len() {
            stages[idx + 1].orig_n_cols
        } else {
            target_mip.n_cols()
        };
        cur = project_primal_forward(stage, &cur, next_n_cols).ok()?;
    }
    if cur.len() != target_mip.n_cols() {
        return None;
    }
    polish_and_verify(target_mip, &cur, tol).map(|(clean, _)| clean)
}

/// Builds an in-tree `LnsControllerConfig` tailored to `work_mip` dimensions: enables the
/// stalled-dual-bound / tight-gap 20% LNS boost on medium/hard problems (`n_rows >= 60`) while
/// keeping tiny high-NPS pure-IP trees (`n_rows < 60`) at the lean 5% cap.
fn build_in_tree_lns_config(
    cfg: &SolverConfig,
    work_mip: &MipProblem,
) -> nm_lns_bridge::LnsControllerConfig {
    let mut lns_cfg = cfg.lns.clone();
    lns_cfg.in_tree.enable_stalled_boost = work_mip.n_rows() >= 60;
    lns_cfg
}

/// Runs adaptive post-root LNS polish on the purged root MIP:
/// - Skips when gap `<= 1e-4` or problem is tiny/nearly-closed (`opt1217`/`flugpl`/`f2gap40400`).
/// - On medium/hard models (`n_cols >= 150`, `gap > 0.05%`, `time_limit >= 3s`), allocates a
///   clean `0.25s..0.60s` budget cycling `Rins -> LocalBranching(k=10,20,30) -> Mutation/Dins`.
/// - Strictly verifies every candidate via the full composed `undo_chain` on `orig_mip`.
#[allow(clippy::too_many_arguments)]
fn run_adaptive_post_root_lns(
    orig_mip: &MipProblem,
    root: &RootResult,
    undo_chain: &UndoChain,
    cfg: &SolverConfig,
    deadline: Option<Instant>,
    best_dual_orig: f64,
    is_followup: bool,
    best_orig_obj: &mut Option<f64>,
    best_orig_primal: &mut Option<Vec<f64>>,
    best_red_primal: &mut Option<Vec<f64>>,
    telemetry: &mut SolveTelemetry,
) -> (Option<LnsController>, bool) {
    let sense = orig_mip.lp.sense;
    let mip = &root.reduced_mip;
    let n_cols = mip.n_cols();
    let n_rows = mip.n_rows();
    let active_ints = count_active_integers(mip, &cfg.tol);

    let mut lns_cfg = build_in_tree_lns_config(cfg, mip);

    let cur_gap = match *best_orig_obj {
        Some(obj) => compute_mip_gap(obj, best_dual_orig, sense),
        None => f64::INFINITY,
    };
    let gap_tol = cfg.tol.mip_rel_gap.max(1e-4);

    // Skip post-root LNS when gap is already closed (`<= 1e-4`) or problem is tiny/nearly-closed.
    let is_tiny_or_nearly_closed = active_ints < 15
        || (n_cols < 80 && cur_gap.is_finite() && cur_gap <= 0.02)
        || (n_rows <= 64
            && n_cols >= 2_000
            && mip.nnz() / n_rows.max(1) > 400);
    let skip_polish = best_red_primal.is_none()
        || (cur_gap.is_finite() && cur_gap <= gap_tol)
        || is_tiny_or_nearly_closed
        || remaining_time_s(deadline).map_or(false, |r| r <= 0.08);

    if !skip_polish {
        let eff_tl = cfg.time_limit_s.unwrap_or(15.0);
        let is_medium_hard = n_cols >= 150
            && (!cur_gap.is_finite() || cur_gap > 0.0005)
            && eff_tl >= 3.0
            && (active_ints >= 90
                || !cur_gap.is_finite()
                || cur_gap > 0.02
                || cur_gap <= 0.0015);

        if is_medium_hard && cfg.profile != SolverProfile::FastTree {
            let base_budget = if is_followup {
                0.20
            } else if cur_gap.is_finite() && cur_gap <= 0.0015 {
                // Tight primal-dominated gap (e.g. gmu-35-40): lean toward upper end of 0.25..0.60s.
                (eff_tl * 0.05).clamp(0.35, 0.60)
            } else {
                (eff_tl * 0.04).clamp(0.25, 0.60)
            };
            lns_cfg.post_root.time_budget_s = lns_cfg.post_root.time_budget_s.max(base_budget);
            lns_cfg.post_root.max_rounds = if is_followup { 3 } else { 6 };
            lns_cfg.post_root.node_limit_per_round =
                lns_cfg.post_root.node_limit_per_round.max(300);
            lns_cfg.post_root.min_gap_to_run = gap_tol;
            lns_cfg.post_root.stop_gap_tol = gap_tol;
            lns_cfg.post_root.deterministic_cycle = true;
            lns_cfg.post_root.lb_radii_schedule = vec![10, 20, 30];
            lns_cfg.post_root.allowed_kinds = vec![
                LnsKind::Rins,
                LnsKind::LocalBranching,
                LnsKind::LocalBranching,
                LnsKind::Mutation,
                LnsKind::Dins,
                LnsKind::LocalBranching,
            ];
        } else {
            // Fast/small-integer models (e.g. dcmulti 75 bins at 0.7% gap, khb05250 24 bins):
            // keep post-root LNS lean so B&B closes quickly without 500ms LNS overhead.
            let lean_cap = if active_ints < 35 { 0.04 } else { 0.10 };
            lns_cfg.post_root.time_budget_s = lns_cfg.post_root.time_budget_s.min(lean_cap);
            lns_cfg.post_root.max_rounds = lns_cfg.post_root.max_rounds.min(2);
            lns_cfg.post_root.min_gap_to_run = lns_cfg.post_root.min_gap_to_run.max(gap_tol);
        }

        if let Some(rem_s) = remaining_time_s(deadline) {
            lns_cfg.post_root.time_budget_s = lns_cfg
                .post_root
                .time_budget_s
                .min(((rem_s - 0.05).max(0.0) * 0.15).max(0.0));
        }
    }

    let mut ctrl = LnsController::new(mip, lns_cfg);
    ctrl.set_root_lp_fallback(root.root_lp.clone());
    if let Some(ref red_inc) = *best_red_primal {
        let _ = ctrl.submit_incumbent(mip, red_inc.clone(), "root");
    }

    let mut improved = false;
    if !skip_polish && ctrl.config().post_root.time_budget_s > 0.01 {
        let t_lns = Instant::now();
        let obj_shift = undo_chain.total_obj_shift();
        let dual_red = if best_dual_orig.is_finite() {
            best_dual_orig - obj_shift
        } else {
            match sense {
                Sense::Min => f64::NEG_INFINITY,
                Sense::Max => f64::INFINITY,
            }
        };
        let polish_rep = ctrl.post_root_polish(mip, root.root_lp.as_ref(), dual_red);
        telemetry.timings.lns_ms += t_lns.elapsed().as_secs_f64() * 1000.0;
        telemetry.nodes = telemetry.nodes.saturating_add(polish_rep.total_nodes);
        telemetry.lns_improvements = telemetry
            .lns_improvements
            .saturating_add(ctrl.stats().post_root_improvements);

        if polish_rep.improved {
            if let Some(ref sol) = polish_rep.best_solution {
                if let Ok(raw_orig) = undo_chain.uncrush_primal(&sol.primal) {
                    if let Some((x_orig, new_obj, metrics, pol_used)) = polish_original_primal(
                        orig_mip,
                        &raw_orig,
                        &cfg.tol,
                        cfg.enable_exact_polish,
                        remaining_time_s(deadline),
                    ) {
                        if is_strictly_better(sense, new_obj, *best_orig_obj) {
                            telemetry.polish_applied |= pol_used;
                            telemetry.feasibility = metrics;
                            *best_orig_obj = Some(new_obj);
                            *best_orig_primal = Some(x_orig);
                            *best_red_primal = Some(sol.primal.clone());
                            improved = true;
                        }
                    }
                }
            }
        }
    }

    (Some(ctrl), improved)
}
