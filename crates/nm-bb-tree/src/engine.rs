use std::sync::Arc;

use nm_core::{compute_mip_gap, MipSolution, MipStatus, Sense};

use crate::config::{BbConfig, ThreadPlan};
use crate::node::{BbNode, NodeEvaluator};
use crate::pool::ParallelCoordinator;
use crate::shared::{SharedState, SolutionPoolHook, SolutionRecord, StopReason};

/// Detailed execution telemetry returned by [`BbEngine`].
#[derive(Debug, Clone, Copy)]
pub struct BbStats {
    pub thread_plan: ThreadPlan,
    pub nodes_evaluated: u64,
    pub pruned_by_bound: u64,
    pub infeasible_nodes: u64,
    pub integral_nodes: u64,
    pub branched_nodes: u64,
    pub incumbent_updates: u64,
    pub lp_iters: u64,
    pub ramp_up_nodes: u64,
    pub steals_succeeded: u64,
    pub nodes_stolen: u64,
    pub discoveries_published: u64,
    pub solve_time_s: f64,
    pub stop_reason: StopReason,
}

impl BbStats {
    /// Returns evaluated nodes per second (`0.0` if elapsed time is zero).
    #[inline]
    pub fn nodes_per_sec(&self) -> f64 {
        if self.solve_time_s > 0.0 {
            (self.nodes_evaluated as f64) / self.solve_time_s
        } else {
            0.0
        }
    }
}

/// Complete output of a parallel Branch-and-Bound solve (canonical minimization form).
#[derive(Debug, Clone)]
pub struct BbResult {
    pub status: MipStatus,
    pub incumbent_obj: f64,
    pub dual_bound: f64,
    pub gap: f64,
    pub primal: Option<Vec<f64>>,
    pub solutions: Vec<SolutionRecord>,
    pub stats: BbStats,
}

impl BbResult {
    /// Converts this minimization B&B result into an `nm_core::MipSolution`.
    pub fn to_mip_solution(&self) -> MipSolution {
        MipSolution {
            status: self.status,
            primal: self.primal.clone().unwrap_or_default(),
            obj: self.incumbent_obj,
            dual_bound: self.dual_bound,
            gap: self.gap,
            nodes: self.stats.nodes_evaluated,
            solve_time_s: self.stats.solve_time_s,
            lp_iters: self.stats.lp_iters,
        }
    }
}

/// High-throughput, cache-aware Parallel Branch-and-Bound Tree Engine.
///
/// Orchestrates:
/// 1. Physical-core & 96 MiB L3 3D V-Cache worker budgeting (`BbConfig::resolve_thread_plan`).
/// 2. Single-threaded root ramp-up (`>= 2 * n_workers` open nodes before waking workers).
/// 3. Per-worker local plunging/best-estimate queues paired with best-bound work stealing.
/// 4. Lock-free atomic incumbent tracking, race-free global dual-bound tracking, and batched
///    global bound/cut broadcast across worker threads.
pub struct BbEngine {
    config: BbConfig,
    solution_hook: Option<Arc<dyn SolutionPoolHook>>,
}

impl BbEngine {
    /// Creates a new `BbEngine` with the given configuration.
    pub fn new(config: BbConfig) -> Self {
        Self {
            config,
            solution_hook: None,
        }
    }

    /// Attaches an external `SolutionPoolHook` notified whenever any worker discovers an
    /// integer-feasible solution.
    pub fn with_solution_hook(mut self, hook: Arc<dyn SolutionPoolHook>) -> Self {
        self.solution_hook = Some(hook);
        self
    }

    /// Borrows the current engine configuration.
    #[inline]
    pub fn config(&self) -> &BbConfig {
        &self.config
    }

    /// Computes the resolved threading and L3 cache-guard plan without running a solve.
    #[inline]
    pub fn thread_plan(&self) -> ThreadPlan {
        self.config.resolve_thread_plan()
    }

    /// Runs Branch-and-Bound starting from `root`, constructing one independent `NodeEvaluator`
    /// per worker thread via `factory(worker_id)`.
    ///
    /// Each worker constructs its evaluator on its own OS thread, keeping LU workspaces and
    /// simplex buffers first-touched on that worker's core with zero lock contention.
    pub fn solve_with_factory<E, F>(&self, root: BbNode, factory: F) -> BbResult
    where
        E: NodeEvaluator,
        F: Fn(usize) -> E + Sync,
    {
        let plan = self.config.resolve_thread_plan();
        let shared = self.build_shared_state(plan.effective_workers);
        let coordinator = ParallelCoordinator::new(
            plan.effective_workers,
            self.config.node_selection,
            Arc::clone(&shared),
        );

        coordinator.run(root, &self.config, factory);

        self.finalize_result(plan, &shared, &coordinator)
    }

    /// Runs Branch-and-Bound using a pre-built vector of per-worker evaluators.
    ///
    /// Panics if `evaluators.len() != self.thread_plan().effective_workers`.
    pub fn solve_with_evaluators<E>(&self, root: BbNode, evaluators: Vec<E>) -> BbResult
    where
        E: NodeEvaluator + Send,
    {
        let plan = self.config.resolve_thread_plan();
        assert_eq!(
            evaluators.len(),
            plan.effective_workers,
            "expected {} evaluators for resolved thread plan, got {}",
            plan.effective_workers,
            evaluators.len()
        );
        let shared = self.build_shared_state(plan.effective_workers);
        let coordinator = ParallelCoordinator::new(
            plan.effective_workers,
            self.config.node_selection,
            Arc::clone(&shared),
        );

        coordinator.run_with_evaluators(root, &self.config, evaluators);

        self.finalize_result(plan, &shared, &coordinator)
    }

    /// Convenience wrapper that clones a prototype evaluator once per worker thread.
    pub fn solve_cloned<E>(&self, root: BbNode, prototype: E) -> BbResult
    where
        E: NodeEvaluator + Clone + Sync,
    {
        self.solve_with_factory(root, |_| prototype.clone())
    }

    fn build_shared_state(&self, n_workers: usize) -> Arc<SharedState> {
        Arc::new(SharedState::new(
            n_workers,
            self.config.initial_cutoff,
            self.config.tolerances,
            self.config.time_limit,
            self.config.node_limit,
            self.config.broadcast_ring_capacity,
            self.config.n_cols,
            self.config.max_stored_solutions,
            self.solution_hook.clone(),
        ))
    }

    fn finalize_result(
        &self,
        plan: ThreadPlan,
        shared: &SharedState,
        coordinator: &ParallelCoordinator,
    ) -> BbResult {
        let elapsed_s = shared.elapsed().as_secs_f64();
        let stop_reason = shared.stop_reason();
        let best = shared.best_incumbent();
        let incumbent_obj = best.as_ref().map(|r| r.obj).unwrap_or(f64::INFINITY);
        let primal = best.map(|r| r.primal);
        let dual_bound = shared.global_dual_bound();
        let gap = compute_mip_gap(incumbent_obj, dual_bound, Sense::Min);

        let status = match stop_reason {
            StopReason::TreeExhausted | StopReason::None => {
                if incumbent_obj.is_finite() {
                    MipStatus::Optimal
                } else {
                    MipStatus::Infeasible
                }
            }
            StopReason::TimeLimit => MipStatus::TimeLimit,
            StopReason::NodeLimit => MipStatus::NodeLimit,
            StopReason::EvaluatorLimit => {
                if shared.is_time_limit_reached() {
                    MipStatus::TimeLimit
                } else if self
                    .config
                    .node_limit
                    .map(|l| shared.nodes_evaluated() >= l)
                    .unwrap_or(false)
                {
                    MipStatus::NodeLimit
                } else if incumbent_obj.is_finite() {
                    MipStatus::Feasible
                } else {
                    MipStatus::TimeLimit
                }
            }
            StopReason::UserStop => {
                if incumbent_obj.is_finite() {
                    MipStatus::Feasible
                } else {
                    MipStatus::NotSolved
                }
            }
        };

        let counters = shared.stats_snapshot();
        let tele = coordinator.telemetry();

        BbResult {
            status,
            incumbent_obj,
            dual_bound,
            gap,
            primal,
            solutions: shared.stored_solutions(),
            stats: BbStats {
                thread_plan: plan,
                nodes_evaluated: counters.nodes_evaluated,
                pruned_by_bound: counters.pruned_by_bound,
                infeasible_nodes: counters.infeasible_nodes,
                integral_nodes: counters.integral_nodes,
                branched_nodes: counters.branched_nodes,
                incumbent_updates: counters.incumbent_updates,
                lp_iters: counters.lp_iters,
                ramp_up_nodes: tele.ramp_up_nodes,
                steals_succeeded: tele.steals_succeeded,
                nodes_stolen: tele.nodes_stolen,
                discoveries_published: counters.discoveries_published,
                solve_time_s: elapsed_s,
                stop_reason,
            },
        }
    }
}
