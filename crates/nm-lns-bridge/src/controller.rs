//! High-level LNS Controller (`LnsController`) and deadlock-free B&B solution hook
//! (`LnsSolutionHook`) supporting both post-root LNS polish and budget-capped periodic
//! in-tree LNS.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nm_bb_tree::SolutionPoolHook;
use nm_branching::from_min_bound;
use nm_core::{
    compute_mip_gap, LpSolution, LpStatus, MipProblem, MipSolution, Sense, Tolerances,
};
use nm_heur_lns::{
    is_better, is_free_binary, is_free_integral, run_crossover, run_dins, run_local_branching,
    run_mutation_lns, run_rins, verify_mip_feasible, AdaptiveLnsScheduler, InsertOutcome, LnsKind,
    LnsOutcome, LnsRunner, LnsRunnerConfig, LnsStatus, PoolConfig, PoolError, SharedSolutionPool,
    SolutionPool,
};
use nm_node::{BcHookContext, BcNodeHook, BcSolveHooks};

use crate::oracle::{RealSubMipOracle, SubMipOracleConfig, SubMipOracleStats};

/// Configuration for post-root / pre-B&B LNS primal polish.
#[derive(Debug, Clone)]
pub struct PostRootPolishConfig {
    /// Enable post-root LNS polish (default `true`).
    pub enabled: bool,
    /// Minimum relative MIP gap required to run post-root polish (default `0.001` = 0.1%).
    /// If `dual_bound` is non-finite, polish runs unconditionally when an incumbent exists.
    pub min_gap_to_run: f64,
    /// Stop polishing early once relative MIP gap falls to `<= stop_gap_tol` (default `1e-4`).
    pub stop_gap_tol: f64,
    /// Maximum number of adaptive LNS polish rounds (default `3`).
    pub max_rounds: usize,
    /// Total wall-clock time budget in seconds for post-root polish (default `0.15` = 150 ms).
    pub time_budget_s: f64,
    /// Maximum sub-MIP B&B nodes per polish round (default `200`).
    pub node_limit_per_round: u64,
    /// Candidate LNS arms eligible during post-root polish
    /// (default `[Rins, LocalBranching, Mutation]`).
    pub allowed_kinds: Vec<LnsKind>,
    /// Deterministic Local Branching Hamming radius schedule cycled across successive
    /// Local Branching rounds during post-root polish (default `[10, 20, 30]`).
    pub lb_radii_schedule: Vec<usize>,
    /// When `true`, cycles deterministically through `allowed_kinds` in order (skipping
    /// ineligible arms) instead of bandit selection, while still updating scheduler statistics.
    pub deterministic_cycle: bool,
}

impl Default for PostRootPolishConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_gap_to_run: 0.001,
            stop_gap_tol: 1e-4,
            max_rounds: 3,
            time_budget_s: 0.15,
            node_limit_per_round: 200,
            allowed_kinds: vec![LnsKind::Rins, LnsKind::Mutation, LnsKind::LocalBranching],
            lb_radii_schedule: vec![10, 20, 30],
            deterministic_cycle: false,
        }
    }
}

/// Configuration for periodic in-tree LNS during Branch-and-Bound.
#[derive(Debug, Clone)]
pub struct InTreeLnsConfig {
    /// Enable periodic in-tree LNS (default `true`).
    pub enabled: bool,
    /// Run an LNS step every `node_cadence` B&B nodes explored (default `200`).
    pub node_cadence: u64,
    /// Also allow triggering when a brand-new incumbent arrives from B&B (default `true`).
    pub trigger_on_new_incumbent: bool,
    /// Minimum B&B nodes between incumbent-triggered LNS runs to avoid cascade spam (default `15`).
    pub min_nodes_between_incumbent_triggers: u64,
    /// Strict maximum fraction of total solve wall-clock time spent in in-tree LNS
    /// (default `0.05` = 5% cap so LNS never starves B&B).
    pub max_time_fraction: f64,
    /// Minimum remaining time budget (seconds) required to launch a sub-MIP step (default `0.005`).
    pub min_step_time_s: f64,
    /// Maximum wall-clock time (seconds) allowed for a single in-tree LNS step (default `0.20`).
    pub max_step_time_s: f64,
    /// Optional absolute wall-clock cap (seconds) across all in-tree LNS calls (`None` = fraction cap only).
    pub max_total_time_s: Option<f64>,
    /// Minimum relative MIP gap required to run in-tree LNS (default `1e-4`).
    pub min_gap_to_run: f64,
    /// Maximum sub-MIP node budget for a single in-tree LNS step (default `300`).
    pub max_nodes_per_step: u64,
    /// Enable stalled-dual-bound / tight-gap in-tree LNS budget boost (default `true`).
    pub enable_stalled_boost: bool,
    /// Relative gap threshold below which dual bound is already close to incumbent and primal
    /// LNS budget is boosted (default `0.0015` = 0.15%).
    pub tight_gap_boost_threshold: f64,
    /// Minimum node window over which dual-bound movement is measured for stall detection
    /// (default `2_000`).
    pub dual_stall_node_window: u64,
    /// Relative dual-bound improvement threshold below which dual bound is considered stalled
    /// over `dual_stall_node_window` nodes (default `1e-4` = 0.01%).
    pub dual_stall_rel_tol: f64,
    /// Boosted maximum wall-clock fraction for in-tree LNS when dual bound is stalled or
    /// within `tight_gap_boost_threshold` (default `0.20` = 20%).
    pub boosted_max_time_fraction: f64,
    /// Boosted maximum wall-clock time (seconds) for a single in-tree LNS step when boosted
    /// (default `0.35`).
    pub boosted_max_step_time_s: f64,
    /// Boosted maximum sub-MIP node budget per step when boosted (default `500`).
    pub boosted_max_nodes_per_step: u64,
}

impl Default for InTreeLnsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            node_cadence: 200,
            trigger_on_new_incumbent: true,
            min_nodes_between_incumbent_triggers: 15,
            max_time_fraction: 0.05,
            min_step_time_s: 0.005,
            max_step_time_s: 0.20,
            max_total_time_s: None,
            min_gap_to_run: 1e-4,
            max_nodes_per_step: 300,
            enable_stalled_boost: true,
            tight_gap_boost_threshold: 0.0015,
            dual_stall_node_window: 2_000,
            dual_stall_rel_tol: 1e-4,
            boosted_max_time_fraction: 0.20,
            boosted_max_step_time_s: 0.35,
            boosted_max_nodes_per_step: 500,
        }
    }
}

/// Complete configuration for [`LnsController`].
#[derive(Debug, Clone)]
pub struct LnsControllerConfig {
    pub pool: PoolConfig,
    pub runner: LnsRunnerConfig,
    pub oracle: SubMipOracleConfig,
    pub post_root: PostRootPolishConfig,
    pub in_tree: InTreeLnsConfig,
    pub tolerances: Tolerances,
}

impl Default for LnsControllerConfig {
    fn default() -> Self {
        let mut runner = LnsRunnerConfig::default();
        runner.scheduler.initial_nodes_per_call = 200;
        runner.scheduler.min_nodes_per_call = 60;
        runner.scheduler.max_nodes_per_call = 400;
        runner.rins.time_limit_s = 0.15;
        runner.dins.time_limit_s = 0.15;
        runner.crossover.time_limit_s = 0.15;
        runner.local_branching.time_limit_s = 0.15;
        runner.mutation.time_limit_s = 0.15;

        Self {
            pool: PoolConfig::default(),
            runner,
            oracle: SubMipOracleConfig::default(),
            post_root: PostRootPolishConfig::default(),
            in_tree: InTreeLnsConfig::default(),
            tolerances: Tolerances::default(),
        }
    }
}

/// Per-round telemetry recorded during [`LnsController::post_root_polish`].
#[derive(Debug, Clone)]
pub struct LnsRoundRecord {
    pub round: usize,
    pub kind: LnsKind,
    pub status: LnsStatus,
    pub obj_before: f64,
    pub obj_after: f64,
    pub nodes_used: u64,
    pub sub_mip_rows: usize,
    pub sub_mip_cols: usize,
    pub elapsed_s: f64,
}

/// Summary report returned by [`LnsController::post_root_polish`].
#[derive(Debug, Clone)]
pub struct LnsPolishReport {
    pub initial_obj: f64,
    pub final_obj: f64,
    pub improved: bool,
    pub initial_gap: f64,
    pub final_gap: f64,
    pub best_solution: Option<MipSolution>,
    pub rounds: Vec<LnsRoundRecord>,
    pub total_nodes: u64,
    pub elapsed_s: f64,
}

/// Summary report returned by [`LnsController::maybe_run_in_tree`] and
/// [`LnsController::run_in_tree_step`].
#[derive(Debug, Clone)]
pub struct InTreeLnsStepReport {
    pub ran: bool,
    pub kind: Option<LnsKind>,
    pub status: LnsStatus,
    pub old_obj: f64,
    pub new_obj: Option<f64>,
    pub improved: bool,
    pub solution: Option<MipSolution>,
    pub nodes_used: u64,
    pub elapsed_s: f64,
}

impl InTreeLnsStepReport {
    fn skipped(old_obj: f64) -> Self {
        Self {
            ran: false,
            kind: None,
            status: LnsStatus::Skipped,
            old_obj,
            new_obj: None,
            improved: false,
            solution: None,
            nodes_used: 0,
            elapsed_s: 0.0,
        }
    }
}

/// Aggregate telemetry tracked by [`LnsController`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LnsControllerStats {
    pub post_root_rounds: u64,
    pub post_root_improvements: u64,
    pub post_root_nodes: u64,
    pub post_root_time_s: f64,
    pub in_tree_calls: u64,
    pub in_tree_improvements: u64,
    pub in_tree_nodes: u64,
    pub in_tree_time_s: f64,
    pub total_time_s: f64,
}

/// Deadlock-free adapter connecting [`nm_bb_tree::BbEngine`] incumbents directly into
/// [`SharedSolutionPool`] in original problem sense.
///
/// `BbEngine` invokes `SolutionPoolHook::on_solution` outside its incumbent write lock and
/// passes objectives in canonical minimization space (`to_min_bound`); this hook converts
/// the objective back to `sense` and inserts into `SharedSolutionPool` without calling back
/// into `BbEngine`.
pub struct LnsSolutionHook {
    pool: SharedSolutionPool,
    sense: Sense,
    source_label: String,
}

impl LnsSolutionHook {
    /// Creates a new hook writing B&B solutions into `pool` with objective sense `sense`.
    pub fn new(pool: SharedSolutionPool, sense: Sense) -> Self {
        Self {
            pool,
            sense,
            source_label: "bb".to_string(),
        }
    }

    /// Creates a new hook with a custom source label.
    pub fn with_source(pool: SharedSolutionPool, sense: Sense, source: impl Into<String>) -> Self {
        Self {
            pool,
            sense,
            source_label: source.into(),
        }
    }
}

impl SolutionPoolHook for LnsSolutionHook {
    fn on_solution(&self, primal: &[f64], obj_min: f64, _node_id: u64, _worker_id: usize) {
        if !obj_min.is_finite() {
            return;
        }
        let orig_obj = from_min_bound(obj_min, self.sense);
        if orig_obj.is_finite() {
            self.pool
                .insert(primal.to_vec(), orig_obj, self.source_label.as_str());
        }
    }
}

/// Deadlock-free [`nm_node::BcNodeHook`] adapter running periodic budget-capped in-tree LNS
/// directly inside `nm_node::solve_mip_bc_with_hooks` or `nm_node::solve_from_root_with_hooks`.
///
/// Uses `Mutex::try_lock()` so at most one worker executes an LNS step at any time while
/// all other parallel B&B workers continue immediately with zero blocking and zero deadlocks.
pub struct LnsNodeHook {
    mip: Arc<MipProblem>,
    controller: Arc<Mutex<LnsController>>,
    solve_deadline: Option<Instant>,
}

impl LnsNodeHook {
    /// Creates a new `LnsNodeHook` driving `controller` over `mip` with an optional overall
    /// solve deadline.
    pub fn new(
        mip: Arc<MipProblem>,
        controller: Arc<Mutex<LnsController>>,
        solve_deadline: Option<Instant>,
    ) -> Self {
        Self {
            mip,
            controller,
            solve_deadline,
        }
    }

    /// Convenience helper building both `node_hook` (`LnsNodeHook`) and `solution_hook`
    /// (`LnsSolutionHook`) as a ready-to-use [`nm_node::BcSolveHooks`].
    pub fn build_bc_hooks(
        mip: Arc<MipProblem>,
        controller: Arc<Mutex<LnsController>>,
        solve_deadline: Option<Instant>,
    ) -> BcSolveHooks {
        let sense = mip.lp.sense;
        let sol_hook = {
            let guard = controller.lock().expect("LnsController lock poisoned");
            guard.solution_hook(sense)
        };
        let node_hook = Arc::new(Self::new(mip, controller, solve_deadline));
        BcSolveHooks {
            node_hook: Some(node_hook),
            solution_hook: Some(sol_hook),
        }
    }

    /// Returns a cloned handle to the underlying `Arc<Mutex<LnsController>>`.
    #[inline]
    pub fn controller(&self) -> Arc<Mutex<LnsController>> {
        Arc::clone(&self.controller)
    }
}

impl BcNodeHook for LnsNodeHook {
    fn on_node_batch(&self, ctx: &BcHookContext<'_>) -> Option<(Vec<f64>, f64)> {
        let mut ctrl = self.controller.try_lock().ok()?;
        let remaining_solve_time_s = self
            .solve_deadline
            .map(|dl| dl.saturating_duration_since(Instant::now()).as_secs_f64());

        let lp_sol_owned = if ctx.current_lp_primal.len() == self.mip.n_cols() {
            Some(LpSolution {
                status: LpStatus::Optimal,
                obj: ctx.dual_bound,
                primal: ctx.current_lp_primal.to_vec(),
                dual: Vec::new(),
                reduced_costs: Vec::new(),
                basis: None,
                iterations: 0,
                solve_time_s: 0.0,
            })
        } else {
            ctrl.root_lp_fallback.clone()
        };

        let step = ctrl.maybe_run_in_tree(
            &self.mip,
            ctx.nodes_evaluated,
            ctx.elapsed_s,
            remaining_solve_time_s,
            ctx.dual_bound,
            lp_sol_owned.as_ref(),
        );

        if step.improved {
            step.solution.map(|s| (s.primal, s.obj))
        } else {
            None
        }
    }
}

/// High-level LNS driver managing [`SharedSolutionPool`], [`LnsRunner`] (with
/// [`AdaptiveLnsScheduler`]), and [`RealSubMipOracle`] for both post-root polish and
/// budget-capped periodic in-tree LNS.
pub struct LnsController {
    config: LnsControllerConfig,
    pool: SharedSolutionPool,
    runner: LnsRunner,
    oracle: RealSubMipOracle,
    stats: LnsControllerStats,
    last_in_tree_nodes: u64,
    last_observed_incumbent: Option<f64>,
    last_trigger_incumbent: Option<f64>,
    dual_anchor_nodes: Option<u64>,
    dual_anchor_bound: Option<f64>,
    stalled_boost_active: bool,
    root_lp_fallback: Option<LpSolution>,
}

impl LnsController {
    /// Creates a new `LnsController` with a fresh [`SharedSolutionPool`] sized for `mip`.
    pub fn new(mip: &MipProblem, config: LnsControllerConfig) -> Self {
        let pool = SharedSolutionPool::for_problem(mip, config.pool.clone());
        Self::with_shared_pool(pool, config)
    }

    /// Creates a new `LnsController` backed by an existing [`SharedSolutionPool`].
    pub fn with_shared_pool(pool: SharedSolutionPool, config: LnsControllerConfig) -> Self {
        let runner = LnsRunner::new(config.runner.clone());
        let oracle = RealSubMipOracle::new(config.oracle.clone());
        let init_best = pool.best_obj();
        Self {
            config,
            pool,
            runner,
            oracle,
            stats: LnsControllerStats::default(),
            last_in_tree_nodes: 0,
            last_observed_incumbent: init_best,
            last_trigger_incumbent: init_best,
            dual_anchor_nodes: None,
            dual_anchor_bound: None,
            stalled_boost_active: false,
            root_lp_fallback: None,
        }
    }

    /// Registers an optional root LP solution used as fallback for in-tree RINS/DINS when a
    /// node hook does not provide a full-length current LP primal vector.
    pub fn set_root_lp_fallback(&mut self, lp_sol: Option<LpSolution>) {
        self.root_lp_fallback = lp_sol;
    }

    /// Returns `true` if dual-bound stall detection has activated the boosted LNS regime.
    #[inline]
    pub fn is_stalled_boost_active(&self) -> bool {
        self.stalled_boost_active
    }

    /// Returns a reference to the thread-safe [`SharedSolutionPool`].
    #[inline]
    pub fn pool(&self) -> &SharedSolutionPool {
        &self.pool
    }

    /// Builds a deadlock-free [`LnsSolutionHook`] suitable for `BbEngine::with_solution_hook`.
    pub fn solution_hook(&self, sense: Sense) -> Arc<LnsSolutionHook> {
        Arc::new(LnsSolutionHook::new(self.pool.clone(), sense))
    }

    /// Borrows the current controller configuration.
    #[inline]
    pub fn config(&self) -> &LnsControllerConfig {
        &self.config
    }

    /// Borrows the cumulative controller telemetry.
    #[inline]
    pub fn stats(&self) -> &LnsControllerStats {
        &self.stats
    }

    /// Borrows the underlying [`RealSubMipOracle`] telemetry.
    #[inline]
    pub fn oracle_stats(&self) -> &SubMipOracleStats {
        self.oracle.stats()
    }

    /// Borrows the underlying [`AdaptiveLnsScheduler`].
    #[inline]
    pub fn scheduler(&self) -> &AdaptiveLnsScheduler {
        &self.runner.scheduler
    }

    /// Validates and inserts an external feasible incumbent into [`SharedSolutionPool`].
    /// Automatically wakes scheduler cooldowns when a new global incumbent is accepted.
    pub fn submit_incumbent(
        &mut self,
        mip: &MipProblem,
        primal: Vec<f64>,
        source: impl Into<String>,
    ) -> Result<InsertOutcome, PoolError> {
        let outcome = self
            .pool
            .insert_verified(mip, primal, source, &self.config.tolerances)?;
        if outcome == InsertOutcome::NewIncumbent {
            self.runner.scheduler.notify_external_incumbent();
            self.last_observed_incumbent = self.pool.best_obj();
        }
        Ok(outcome)
    }

    /// Mode (a): **Post-root / Pre-B&B LNS Polish**.
    ///
    /// When the pool holds a feasible incumbent whose relative gap against `dual_bound`
    /// exceeds `config.post_root.min_gap_to_run` (default `0.1%`, or whenever `dual_bound`
    /// is non-finite), runs `1..=max_rounds` quick adaptive LNS rounds (`Rins`,
    /// `LocalBranching`, `Mutation` by default) within `config.post_root.time_budget_s`
    /// (default `150 ms`) to tighten the primal bound before B&B begins.
    pub fn post_root_polish(
        &mut self,
        mip: &MipProblem,
        lp_sol: Option<&LpSolution>,
        dual_bound: f64,
    ) -> LnsPolishReport {
        let t0 = Instant::now();
        let sense = mip.lp.sense;

        let initial_entry = match self.pool.best() {
            Some(e) => e,
            None => {
                let inf = match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                };
                return LnsPolishReport {
                    initial_obj: inf,
                    final_obj: inf,
                    improved: false,
                    initial_gap: f64::INFINITY,
                    final_gap: f64::INFINITY,
                    best_solution: None,
                    rounds: Vec::new(),
                    total_nodes: 0,
                    elapsed_s: 0.0,
                };
            }
        };

        let initial_obj = initial_entry.obj;
        let initial_gap = compute_mip_gap(initial_obj, dual_bound, sense);

        let should_skip = !self.config.post_root.enabled
            || self.config.post_root.max_rounds == 0
            || self.config.post_root.time_budget_s <= 1e-6
            || (dual_bound.is_finite()
                && initial_gap.is_finite()
                && initial_gap <= self.config.post_root.min_gap_to_run);

        if should_skip {
            return LnsPolishReport {
                initial_obj,
                final_obj: initial_obj,
                improved: false,
                initial_gap,
                final_gap: initial_gap,
                best_solution: None,
                rounds: Vec::new(),
                total_nodes: 0,
                elapsed_s: t0.elapsed().as_secs_f64(),
            };
        }

        let max_rounds = self.config.post_root.max_rounds;
        let total_budget_s = self.config.post_root.time_budget_s;
        let deadline = t0 + Duration::from_secs_f64(total_budget_s);
        let allowed_kinds = self.config.post_root.allowed_kinds.clone();
        let lb_radii_schedule = self.config.post_root.lb_radii_schedule.clone();
        let deterministic_cycle = self.config.post_root.deterministic_cycle;
        let node_cap = self.config.post_root.node_limit_per_round.max(1);
        let stop_gap = self
            .config
            .post_root
            .stop_gap_tol
            .max(self.config.tolerances.mip_rel_gap);

        let mut local_pool = self.pool.snapshot();
        let mut rounds = Vec::with_capacity(max_rounds);
        let mut total_nodes = 0u64;
        let mut best_solution: Option<MipSolution> = None;
        let mut cycle_cursor = 0usize;
        let mut lb_round_count = 0usize;

        // Fresh incumbent from root: clear any prior cooldowns.
        self.runner.scheduler.notify_external_incumbent();

        for round_idx in 0..max_rounds {
            let rem_s = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64();
            if rem_s <= 1e-4 {
                break;
            }

            let cur_best = match local_pool.best() {
                Some(b) => b.clone(),
                None => break,
            };
            let cur_gap = compute_mip_gap(cur_best.obj, dual_bound, sense);
            if dual_bound.is_finite() && cur_gap.is_finite() && cur_gap <= stop_gap {
                break;
            }

            let eligible =
                self.eligible_arms(mip, &local_pool, lp_sol, Some(&allowed_kinds));
            if eligible.is_empty() {
                break;
            }

            let (selected_kind, selected_node_budget) = if deterministic_cycle
                && !allowed_kinds.is_empty()
            {
                let mut picked = None;
                for offset in 0..allowed_kinds.len() {
                    let idx = (cycle_cursor + offset) % allowed_kinds.len();
                    let cand = allowed_kinds[idx];
                    if eligible.contains(&cand) {
                        cycle_cursor = (idx + 1) % allowed_kinds.len();
                        picked = Some(cand);
                        break;
                    }
                }
                match picked {
                    Some(k) => (k, node_cap),
                    None => break,
                }
            } else {
                match self.runner.scheduler.select_next(&eligible) {
                    Some(d) => (d.kind, d.node_budget.min(node_cap).max(1)),
                    None => break,
                }
            };

            if selected_kind == LnsKind::LocalBranching && !lb_radii_schedule.is_empty() {
                let target_r = lb_radii_schedule[lb_round_count % lb_radii_schedule.len()].max(1);
                if target_r < self.runner.config.local_branching.min_radius {
                    self.runner.config.local_branching.min_radius = target_r;
                }
                if target_r > self.runner.config.local_branching.max_radius {
                    self.runner.config.local_branching.max_radius = target_r;
                }
                self.runner.lb_state.radius = target_r;
                lb_round_count += 1;
            }

            let rounds_left = (max_rounds - round_idx) as f64;
            let round_time_s = (rem_s / rounds_left).min(rem_s);
            let round_budget = selected_node_budget.min(node_cap).max(1);
            let round_deadline = Instant::now() + Duration::from_secs_f64(round_time_s);

            self.oracle.set_hard_deadline(Some(round_deadline.min(deadline)));
            let t_round = Instant::now();
            let outcome = self.execute_arm(
                selected_kind,
                mip,
                &local_pool,
                lp_sol,
                round_budget,
                round_time_s,
            );
            let round_elapsed_s = t_round.elapsed().as_secs_f64();
            self.oracle.set_hard_deadline(None);

            total_nodes = total_nodes.saturating_add(outcome.nodes_used);
            self.stats.post_root_rounds += 1;
            self.stats.post_root_nodes = self
                .stats
                .post_root_nodes
                .saturating_add(outcome.nodes_used);

            let mut obj_after = cur_best.obj;
            let mut accepted_obj = None;

            if outcome.status == LnsStatus::Improved {
                if let Some(ref sol) = outcome.solution {
                    if verify_mip_feasible(mip, &sol.primal, &self.config.tolerances)
                        && is_better(sense, sol.obj, cur_best.obj, 1e-9)
                    {
                        local_pool.insert(
                            sol.primal.clone(),
                            sol.obj,
                            selected_kind.as_str(),
                        );
                        self.pool.insert(
                            sol.primal.clone(),
                            sol.obj,
                            selected_kind.as_str(),
                        );
                        obj_after = sol.obj;
                        accepted_obj = Some(sol.obj);
                        best_solution = Some(sol.clone());
                        self.stats.post_root_improvements += 1;
                    }
                }
            }

            if outcome.status != LnsStatus::Skipped {
                self.runner.scheduler.record_outcome(
                    selected_kind,
                    outcome.nodes_used,
                    cur_best.obj,
                    accepted_obj,
                    sense,
                );
            }

            rounds.push(LnsRoundRecord {
                round: round_idx + 1,
                kind: selected_kind,
                status: outcome.status,
                obj_before: cur_best.obj,
                obj_after,
                nodes_used: outcome.nodes_used,
                sub_mip_rows: outcome.sub_mip_rows,
                sub_mip_cols: outcome.sub_mip_cols,
                elapsed_s: round_elapsed_s,
            });
        }

        let elapsed_s = t0.elapsed().as_secs_f64();
        self.stats.post_root_time_s += elapsed_s;
        self.stats.total_time_s += elapsed_s;

        let final_obj = local_pool.best_obj().unwrap_or(initial_obj);
        let final_gap = compute_mip_gap(final_obj, dual_bound, sense);
        let improved = is_better(sense, final_obj, initial_obj, 1e-9);
        self.last_observed_incumbent = Some(final_obj);
        self.last_trigger_incumbent = Some(final_obj);

        LnsPolishReport {
            initial_obj,
            final_obj,
            improved,
            initial_gap,
            final_gap,
            best_solution,
            rounds,
            total_nodes,
            elapsed_s,
        }
    }

    /// Updates dual-bound stall detection state from the latest `(nodes_explored, dual_bound)`
    /// observation. Activates the boosted in-tree LNS regime when `dual_bound` moves less than
    /// `dual_stall_rel_tol` (default `0.01%`) across `dual_stall_node_window` (default `2,000`)
    /// nodes.
    pub fn update_dual_stall_state(&mut self, nodes_explored: u64, dual_bound: f64, sense: Sense) {
        if !self.config.in_tree.enable_stalled_boost || !dual_bound.is_finite() {
            return;
        }
        match (self.dual_anchor_nodes, self.dual_anchor_bound) {
            (Some(anchor_nodes), Some(anchor_db)) => {
                let delta = sense.sign() * (dual_bound - anchor_db);
                let scale = 1.0 + anchor_db.abs().max(dual_bound.abs());
                let rel_move = delta.max(0.0) / scale;
                if rel_move >= self.config.in_tree.dual_stall_rel_tol {
                    self.dual_anchor_nodes = Some(nodes_explored);
                    self.dual_anchor_bound = Some(dual_bound);
                    self.stalled_boost_active = false;
                } else if nodes_explored.saturating_sub(anchor_nodes)
                    >= self.config.in_tree.dual_stall_node_window
                {
                    self.stalled_boost_active = true;
                }
            }
            _ => {
                self.dual_anchor_nodes = Some(nodes_explored);
                self.dual_anchor_bound = Some(dual_bound);
            }
        }
    }

    /// Returns `true` if the boosted in-tree LNS regime is active given the current
    /// `(dual_bound, sense)` and pool incumbent: either dual bound is already within
    /// `tight_gap_boost_threshold` (default `0.15%`) of the incumbent while `gap > min_gap`,
    /// or dual bound has stalled (`< 0.01%` movement over `2,000` nodes).
    pub fn is_boost_active_for(&self, dual_bound: f64, sense: Sense) -> bool {
        if !self.config.in_tree.enable_stalled_boost {
            return false;
        }
        let Some(best_obj) = self.pool.best_obj() else {
            return false;
        };
        let min_gap = self
            .config
            .in_tree
            .min_gap_to_run
            .max(self.config.tolerances.mip_rel_gap);
        if dual_bound.is_finite() {
            let gap = compute_mip_gap(best_obj, dual_bound, sense);
            if gap.is_finite() && gap <= min_gap {
                return false;
            }
            if gap.is_finite() && gap <= self.config.in_tree.tight_gap_boost_threshold {
                return true;
            }
        }
        self.stalled_boost_active
    }

    /// Returns the effective in-tree LNS wall-clock fraction (default `5%`, boosted to `20%`
    /// under tight-gap or stalled-dual-bound regimes).
    #[inline]
    pub fn effective_in_tree_time_fraction(&self, dual_bound: f64, sense: Sense) -> f64 {
        let base = self.config.in_tree.max_time_fraction.clamp(0.0, 0.5);
        if self.is_boost_active_for(dual_bound, sense) {
            self.config
                .in_tree
                .boosted_max_time_fraction
                .clamp(base, 0.5)
        } else {
            base
        }
    }

    fn remaining_in_tree_budget_with_frac_s(
        &self,
        total_solve_elapsed_s: f64,
        remaining_solve_time_s: Option<f64>,
        frac: f64,
    ) -> f64 {
        let allowed_by_frac = (total_solve_elapsed_s.max(0.0)) * frac.clamp(0.0, 0.5);
        let mut rem = (allowed_by_frac - self.stats.in_tree_time_s).max(0.0);

        if let Some(cap) = self.config.in_tree.max_total_time_s {
            rem = rem.min((cap - self.stats.in_tree_time_s).max(0.0));
        }
        if let Some(solve_rem) = remaining_solve_time_s {
            // Strict deadline safety guard: never launch an in-tree sub-MIP inside the final
            // 50 ms of the overall solve time limit, and cap to <= 25% of remaining time.
            let safe_rem = (solve_rem - 0.05).max(0.0);
            rem = rem.min(safe_rem.min((solve_rem.max(0.0)) * 0.25));
        }
        rem
    }

    /// Computes how many seconds of in-tree LNS wall-clock budget remain under the strict
    /// `max_time_fraction` (default `<= 5%` of `total_solve_elapsed_s`, or boosted when
    /// `is_stalled_boost_active()`) and optional `max_total_time_s` cap.
    pub fn remaining_in_tree_budget_s(
        &self,
        total_solve_elapsed_s: f64,
        remaining_solve_time_s: Option<f64>,
    ) -> f64 {
        let base = self.config.in_tree.max_time_fraction.clamp(0.0, 0.5);
        let frac = if self.config.in_tree.enable_stalled_boost && self.stalled_boost_active {
            self.config
                .in_tree
                .boosted_max_time_fraction
                .clamp(base, 0.5)
        } else {
            base
        };
        self.remaining_in_tree_budget_with_frac_s(
            total_solve_elapsed_s,
            remaining_solve_time_s,
            frac,
        )
    }

    /// Computes remaining in-tree LNS wall-clock budget taking both dual-stall and tight-gap
    /// boost conditions into account.
    pub fn remaining_in_tree_budget_for_dual_s(
        &self,
        total_solve_elapsed_s: f64,
        remaining_solve_time_s: Option<f64>,
        dual_bound: f64,
        sense: Sense,
    ) -> f64 {
        let frac = self.effective_in_tree_time_fraction(dual_bound, sense);
        self.remaining_in_tree_budget_with_frac_s(
            total_solve_elapsed_s,
            remaining_solve_time_s,
            frac,
        )
    }

    /// Checks whether periodic in-tree LNS should fire at the current B&B state without
    /// modifying controller state.
    pub fn should_run_in_tree(
        &self,
        nodes_explored: u64,
        total_solve_elapsed_s: f64,
        remaining_solve_time_s: Option<f64>,
        dual_bound: f64,
        sense: Sense,
    ) -> bool {
        if !self.config.in_tree.enabled {
            return false;
        }
        let best_obj = match self.pool.best_obj() {
            Some(o) => o,
            None => return false,
        };
        let min_gap = self
            .config
            .in_tree
            .min_gap_to_run
            .max(self.config.tolerances.mip_rel_gap);
        let mut tight_gap_boost = false;
        if dual_bound.is_finite() {
            let gap = compute_mip_gap(best_obj, dual_bound, sense);
            if gap.is_finite() && gap <= min_gap {
                return false;
            }
            if self.config.in_tree.enable_stalled_boost
                && gap.is_finite()
                && gap <= self.config.in_tree.tight_gap_boost_threshold
            {
                tight_gap_boost = true;
            }
        }

        let rem_budget = self.remaining_in_tree_budget_for_dual_s(
            total_solve_elapsed_s,
            remaining_solve_time_s,
            dual_bound,
            sense,
        );
        if rem_budget < self.config.in_tree.min_step_time_s.max(1e-4) {
            return false;
        }

        let nodes_since = nodes_explored.saturating_sub(self.last_in_tree_nodes);
        let eff_cadence = if tight_gap_boost {
            (self.config.in_tree.node_cadence / 2).max(50)
        } else {
            self.config.in_tree.node_cadence
        };
        let cadence_due = eff_cadence > 0 && nodes_since >= eff_cadence;

        let new_incumbent_due = self.config.in_tree.trigger_on_new_incumbent
            && nodes_since >= self.config.in_tree.min_nodes_between_incumbent_triggers
            && match self.last_trigger_incumbent {
                None => true,
                Some(prev) => is_better(sense, best_obj, prev, 1e-9),
            };

        cadence_due || new_incumbent_due
    }

    /// Mode (b): **Periodic In-Tree LNS** with strict wall-clock budget enforcement (`<= 5%`
    /// of total solve time by default, boosted up to `20%` when dual bound is stalled or within
    /// `0.15%` of incumbent while gap remains open) and deadlock-free snapshot execution.
    pub fn maybe_run_in_tree(
        &mut self,
        mip: &MipProblem,
        nodes_explored: u64,
        total_solve_elapsed_s: f64,
        remaining_solve_time_s: Option<f64>,
        dual_bound: f64,
        lp_sol: Option<&LpSolution>,
    ) -> InTreeLnsStepReport {
        let sense = mip.lp.sense;
        let current_best = self.pool.best_obj();
        let old_obj = current_best.unwrap_or(match sense {
            Sense::Min => f64::INFINITY,
            Sense::Max => f64::NEG_INFINITY,
        });

        // Update dual-bound stall detector on every observation.
        self.update_dual_stall_state(nodes_explored, dual_bound, sense);

        // Detect external incumbent improvements (e.g. pushed via LnsSolutionHook) and
        // wake scheduler cooldowns immediately.
        if let Some(best_o) = current_best {
            let ext_improved = match self.last_observed_incumbent {
                None => true,
                Some(prev) => is_better(sense, best_o, prev, 1e-9),
            };
            if ext_improved {
                self.runner.scheduler.notify_external_incumbent();
                self.last_observed_incumbent = Some(best_o);
            }
        }

        if !self.should_run_in_tree(
            nodes_explored,
            total_solve_elapsed_s,
            remaining_solve_time_s,
            dual_bound,
            sense,
        ) {
            return InTreeLnsStepReport::skipped(old_obj);
        }

        let boosted = self.is_boost_active_for(dual_bound, sense);
        let rem_budget = self.remaining_in_tree_budget_for_dual_s(
            total_solve_elapsed_s,
            remaining_solve_time_s,
            dual_bound,
            sense,
        );
        let max_step = if boosted {
            self.config
                .in_tree
                .boosted_max_step_time_s
                .max(self.config.in_tree.max_step_time_s)
        } else {
            self.config.in_tree.max_step_time_s
        };
        let step_time_s = rem_budget.min(max_step.max(1e-3));
        let max_step_nodes = if boosted {
            self.config
                .in_tree
                .boosted_max_nodes_per_step
                .max(self.config.in_tree.max_nodes_per_step)
        } else {
            self.config.in_tree.max_nodes_per_step
        };

        self.last_in_tree_nodes = nodes_explored;
        self.last_trigger_incumbent = current_best;

        self.run_in_tree_step_with_nodes(mip, step_time_s, max_step_nodes, lp_sol)
    }

    /// Runs a single adaptive in-tree LNS step unconditionally within `time_budget_s`.
    ///
    /// Snapshots [`SharedSolutionPool`] before invoking [`RealSubMipOracle`] so no pool lock
    /// is held while the sub-MIP runs, guaranteeing zero contention and zero deadlocks.
    pub fn run_in_tree_step(
        &mut self,
        mip: &MipProblem,
        time_budget_s: f64,
        lp_sol: Option<&LpSolution>,
    ) -> InTreeLnsStepReport {
        let max_nodes = self.config.in_tree.max_nodes_per_step.max(1);
        self.run_in_tree_step_with_nodes(mip, time_budget_s, max_nodes, lp_sol)
    }

    fn run_in_tree_step_with_nodes(
        &mut self,
        mip: &MipProblem,
        time_budget_s: f64,
        max_step_nodes_cap: u64,
        lp_sol: Option<&LpSolution>,
    ) -> InTreeLnsStepReport {
        let sense = mip.lp.sense;
        let mut local_pool = self.pool.snapshot();
        let best = match local_pool.best() {
            Some(b) => b.clone(),
            None => {
                let inf = match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                };
                return InTreeLnsStepReport::skipped(inf);
            }
        };

        if time_budget_s <= 1e-5 {
            return InTreeLnsStepReport::skipped(best.obj);
        }

        // Propagate step time limit & tolerances into LnsRunner arm configs.
        self.runner.config.rins.time_limit_s = time_budget_s;
        self.runner.config.dins.time_limit_s = time_budget_s;
        self.runner.config.crossover.time_limit_s = time_budget_s;
        self.runner.config.local_branching.time_limit_s = time_budget_s;
        self.runner.config.mutation.time_limit_s = time_budget_s;

        self.runner.config.rins.tol = self.config.tolerances;
        self.runner.config.dins.tol = self.config.tolerances;
        self.runner.config.crossover.tol = self.config.tolerances;
        self.runner.config.local_branching.tol = self.config.tolerances;
        self.runner.config.mutation.tol = self.config.tolerances;

        let max_step_nodes = max_step_nodes_cap.max(1);
        let eligible = self.eligible_arms(mip, &local_pool, lp_sol, None);
        if eligible.is_empty() {
            return InTreeLnsStepReport::skipped(best.obj);
        }

        let decision = match self.runner.scheduler.select_next(&eligible) {
            Some(d) => d,
            None => return InTreeLnsStepReport::skipped(best.obj),
        };

        let node_budget = if max_step_nodes > self.config.in_tree.max_nodes_per_step {
            decision.node_budget.max(max_step_nodes / 2).min(max_step_nodes).max(1)
        } else {
            decision.node_budget.min(max_step_nodes).max(1)
        };
        let t0 = Instant::now();
        let step_deadline = t0 + Duration::from_secs_f64(time_budget_s);
        self.oracle.set_hard_deadline(Some(step_deadline));

        let outcome = self.execute_arm(
            decision.kind,
            mip,
            &local_pool,
            lp_sol,
            node_budget,
            time_budget_s,
        );

        let elapsed_s = t0.elapsed().as_secs_f64();
        self.oracle.set_hard_deadline(None);

        self.stats.in_tree_calls += 1;
        self.stats.in_tree_nodes = self
            .stats
            .in_tree_nodes
            .saturating_add(outcome.nodes_used);
        self.stats.in_tree_time_s += elapsed_s;
        self.stats.total_time_s += elapsed_s;

        let mut improved = false;
        let mut accepted_obj = None;
        let mut accepted_sol = None;

        if outcome.status == LnsStatus::Improved {
            if let Some(sol) = outcome.solution {
                if verify_mip_feasible(mip, &sol.primal, &self.config.tolerances)
                    && is_better(sense, sol.obj, best.obj, 1e-9)
                {
                    local_pool.insert(sol.primal.clone(), sol.obj, decision.kind.as_str());
                    self.pool
                        .insert(sol.primal.clone(), sol.obj, decision.kind.as_str());
                    self.last_observed_incumbent = self.pool.best_obj();
                    self.last_trigger_incumbent = self.last_observed_incumbent;
                    self.stats.in_tree_improvements += 1;
                    improved = true;
                    accepted_obj = Some(sol.obj);
                    accepted_sol = Some(sol);
                }
            }
        }

        if outcome.status != LnsStatus::Skipped {
            self.runner.scheduler.record_outcome(
                decision.kind,
                outcome.nodes_used,
                best.obj,
                accepted_obj,
                sense,
            );
        }

        InTreeLnsStepReport {
            ran: true,
            kind: Some(decision.kind),
            status: if improved {
                LnsStatus::Improved
            } else {
                outcome.status
            },
            old_obj: best.obj,
            new_obj: accepted_obj,
            improved,
            solution: accepted_sol,
            nodes_used: outcome.nodes_used,
            elapsed_s,
        }
    }

    fn eligible_arms(
        &self,
        mip: &MipProblem,
        pool: &SolutionPool,
        lp_sol: Option<&LpSolution>,
        whitelist: Option<&[LnsKind]>,
    ) -> Vec<LnsKind> {
        let tol = &self.config.tolerances;
        let has_lp = lp_sol
            .map(|s| s.primal.len() == mip.n_cols())
            .unwrap_or(false);
        let has_free_integers = (0..mip.n_cols()).any(|j| {
            is_free_integral(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol)
        });
        if !has_free_integers {
            return Vec::new();
        }
        let free_binaries = (0..mip.n_cols())
            .filter(|&j| is_free_binary(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol))
            .count();
        // LocalBranching fixes zero variables and appends an `O(free_binaries)`-nnz Hamming row;
        // on very wide models (`free_binaries > 1_500`, e.g. `eil33-2` with 4,516 binaries), the
        // resulting sub-MIP is larger and harder than the original MIP and risks overrunning
        // tight in-tree step deadlines. Prefer variable-fixing neighborhoods (Rins/Dins/Mutation)
        // on such wide models.
        let allow_local_branching = free_binaries > 0 && free_binaries <= 1_500;

        let candidates: &[LnsKind] = match whitelist {
            Some(list) => list,
            None => &LnsKind::ALL,
        };

        let mut eligible = Vec::with_capacity(candidates.len());
        for &kind in candidates {
            let ok = match kind {
                LnsKind::Rins | LnsKind::Dins => has_lp,
                LnsKind::Crossover => pool.len() >= 2,
                LnsKind::LocalBranching => allow_local_branching,
                LnsKind::Mutation => true,
            };
            if ok && !eligible.contains(&kind) {
                eligible.push(kind);
            }
        }
        eligible
    }

    fn execute_arm(
        &mut self,
        kind: LnsKind,
        mip: &MipProblem,
        pool: &SolutionPool,
        lp_sol: Option<&LpSolution>,
        node_budget: u64,
        time_limit_s: f64,
    ) -> LnsOutcome {
        let best = match pool.best() {
            Some(b) => b,
            None => return LnsOutcome::skipped(),
        };
        let tol = self.config.tolerances;

        match kind {
            LnsKind::Rins => {
                let lp = match lp_sol {
                    Some(s) if s.primal.len() == mip.n_cols() => s,
                    _ => return LnsOutcome::skipped(),
                };
                let mut cfg = self.runner.config.rins.clone();
                cfg.node_limit = node_budget;
                cfg.time_limit_s = time_limit_s;
                cfg.tol = tol;
                cfg.seed = self.runner.rng.next_u64();
                run_rins(
                    mip,
                    &best.primal,
                    best.obj,
                    &lp.primal,
                    &cfg,
                    &mut self.oracle,
                )
            }
            LnsKind::Dins => {
                let lp = match lp_sol {
                    Some(s) if s.primal.len() == mip.n_cols() => s,
                    _ => return LnsOutcome::skipped(),
                };
                let mut cfg = self.runner.config.dins.clone();
                cfg.node_limit = node_budget;
                cfg.time_limit_s = time_limit_s;
                cfg.tol = tol;
                cfg.seed = self.runner.rng.next_u64();
                run_dins(
                    mip,
                    &best.primal,
                    best.obj,
                    &lp.primal,
                    Some(pool),
                    &cfg,
                    &mut self.oracle,
                )
            }
            LnsKind::Crossover => {
                let mut cfg = self.runner.config.crossover.clone();
                cfg.node_limit = node_budget;
                cfg.time_limit_s = time_limit_s;
                cfg.tol = tol;
                cfg.seed = self.runner.rng.next_u64();
                run_crossover(
                    mip,
                    pool,
                    &cfg,
                    Some(&mut self.runner.rng),
                    &mut self.oracle,
                )
            }
            LnsKind::LocalBranching => {
                let mut cfg = self.runner.config.local_branching.clone();
                cfg.node_limit = node_budget;
                cfg.time_limit_s = time_limit_s;
                cfg.tol = tol;
                cfg.seed = self.runner.rng.next_u64();
                run_local_branching(
                    mip,
                    &best.primal,
                    best.obj,
                    &cfg,
                    &mut self.runner.lb_state,
                    &mut self.oracle,
                )
            }
            LnsKind::Mutation => {
                let mut cfg = self.runner.config.mutation.clone();
                cfg.node_limit = node_budget;
                cfg.time_limit_s = time_limit_s;
                cfg.tol = tol;
                cfg.seed = self.runner.rng.next_u64();
                run_mutation_lns(
                    mip,
                    &best.primal,
                    best.obj,
                    lp_sol,
                    &cfg,
                    &mut self.runner.rng,
                    &mut self.oracle,
                )
            }
        }
    }
}
