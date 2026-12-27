//! Adaptive LNS Scheduler: multi-armed bandit (UCB1 + EMA improvement-per-node tracker)
//! with exponential backoff and adaptive per-arm node budgeting, plus a unified `LnsRunner`.

use nm_core::{LpSolution, MipProblem, Sense, Xoshiro256PlusPlus};

use crate::crossover::{run_crossover, run_dins, CrossoverConfig, DinsConfig};
use crate::local_branching::{
    run_local_branching, run_mutation_lns, LocalBranchingConfig, LocalBranchingState,
    MutationLnsConfig,
};
use crate::pool::SolutionPool;
use crate::rins::{run_rins, RinsConfig};
use crate::{
    improvement, is_free_binary, is_free_integral, LnsOutcome, LnsStatus, SubMipOracle,
};

/// Identifies one of the 5 LNS improvement heuristic arms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LnsKind {
    Rins = 0,
    Dins = 1,
    Crossover = 2,
    LocalBranching = 3,
    Mutation = 4,
}

impl LnsKind {
    pub const ALL: [LnsKind; 5] = [
        LnsKind::Rins,
        LnsKind::Dins,
        LnsKind::Crossover,
        LnsKind::LocalBranching,
        LnsKind::Mutation,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            LnsKind::Rins => "rins",
            LnsKind::Dins => "dins",
            LnsKind::Crossover => "crossover",
            LnsKind::LocalBranching => "local_branching",
            LnsKind::Mutation => "mutation",
        }
    }
}

/// Per-heuristic performance statistics tracked by `AdaptiveLnsScheduler`.
#[derive(Debug, Clone)]
pub struct ArmStats {
    pub kind: LnsKind,
    pub calls: u64,
    pub successes: u64,
    pub consecutive_failures: u32,
    pub total_nodes_spent: u64,
    pub total_norm_improvement: f64,
    /// Exponential moving average of normalized improvement per node spent (scaled by 100.0).
    pub ema_reward: f64,
    /// Exponential moving average of binary improvement success rate in `[0.0, 1.0]`.
    pub ema_success_rate: f64,
    /// Round number before which this arm is skipped due to failure cooldown.
    pub cooldown_until_round: u64,
    /// Adaptive per-call node budget for this arm.
    pub node_budget: u64,
}

impl ArmStats {
    fn new(kind: LnsKind, initial_budget: u64) -> Self {
        Self {
            kind,
            calls: 0,
            successes: 0,
            consecutive_failures: 0,
            total_nodes_spent: 0,
            total_norm_improvement: 0.0,
            ema_reward: 0.0,
            ema_success_rate: 0.0,
            cooldown_until_round: 0,
            node_budget: initial_budget,
        }
    }
}

/// Configuration for `AdaptiveLnsScheduler`.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// EMA smoothing factor `alpha` in `(0.0, 1.0]` (default `0.35`).
    pub ema_alpha: f64,
    /// UCB exploration constant balancing exploitation of high-reward arms vs trying others.
    pub exploration_weight: f64,
    /// Initial per-call node budget for each arm.
    pub initial_nodes_per_call: u64,
    /// Minimum per-call node budget after repeated failures.
    pub min_nodes_per_call: u64,
    /// Maximum per-call node budget after repeated successes.
    pub max_nodes_per_call: u64,
    /// Maximum total LNS nodes allowed across the entire solve (0 = unlimited).
    pub max_total_nodes: u64,
    /// Consecutive arm failures before exponential cooldown starts.
    pub arm_backoff_threshold: u32,
    /// Maximum cooldown exponent (`2^exp` rounds).
    pub max_cooldown_exp: u32,
    /// Consecutive failures across ALL arms before global backoff skips rounds.
    pub global_backoff_threshold: u32,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            ema_alpha: 0.35,
            exploration_weight: 0.25,
            initial_nodes_per_call: 300,
            min_nodes_per_call: 75,
            max_nodes_per_call: 1500,
            max_total_nodes: 0,
            arm_backoff_threshold: 2,
            max_cooldown_exp: 5,
            global_backoff_threshold: 6,
        }
    }
}

/// Decision returned by `AdaptiveLnsScheduler::select_next`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LnsDecision {
    pub kind: LnsKind,
    pub node_budget: u64,
}

/// Multi-armed bandit + EMA adaptive scheduler for LNS heuristics.
#[derive(Debug, Clone)]
pub struct AdaptiveLnsScheduler {
    config: SchedulerConfig,
    arms: [ArmStats; 5],
    round: u64,
    total_calls: u64,
    total_nodes_spent: u64,
    global_consecutive_failures: u32,
    global_cooldown_until_round: u64,
}

impl AdaptiveLnsScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        let init_b = config
            .initial_nodes_per_call
            .clamp(config.min_nodes_per_call.max(1), config.max_nodes_per_call.max(1));
        let arms = [
            ArmStats::new(LnsKind::Rins, init_b),
            ArmStats::new(LnsKind::Dins, init_b),
            ArmStats::new(LnsKind::Crossover, init_b),
            ArmStats::new(LnsKind::LocalBranching, init_b),
            ArmStats::new(LnsKind::Mutation, init_b),
        ];
        Self {
            config,
            arms,
            round: 0,
            total_calls: 0,
            total_nodes_spent: 0,
            global_consecutive_failures: 0,
            global_cooldown_until_round: 0,
        }
    }

    #[inline]
    pub fn stats(&self, kind: LnsKind) -> &ArmStats {
        &self.arms[kind.index()]
    }

    #[inline]
    pub fn all_stats(&self) -> &[ArmStats; 5] {
        &self.arms
    }

    #[inline]
    pub fn total_nodes_spent(&self) -> u64 {
        self.total_nodes_spent
    }

    #[inline]
    pub fn round(&self) -> u64 {
        self.round
    }

    /// Resets global and per-arm cooldowns (e.g. when an external heuristic or B&B finds a
    /// brand-new incumbent that makes LNS neighborhoods fresh again).
    pub fn notify_external_incumbent(&mut self) {
        self.global_consecutive_failures = 0;
        self.global_cooldown_until_round = 0;
        for arm in &mut self.arms {
            arm.consecutive_failures = 0;
            arm.cooldown_until_round = 0;
        }
    }

    /// Advances one scheduling opportunity and selects the best eligible LNS heuristic + node
    /// budget, or returns `None` when global budget is exhausted or backoff is active.
    pub fn select_next(&mut self, available: &[LnsKind]) -> Option<LnsDecision> {
        self.round += 1;

        if available.is_empty() {
            return None;
        }
        if self.config.max_total_nodes > 0 && self.total_nodes_spent >= self.config.max_total_nodes
        {
            return None;
        }
        if self.round < self.global_cooldown_until_round {
            return None;
        }

        // Filter out arms currently in cooldown.
        let eligible: Vec<LnsKind> = available
            .iter()
            .copied()
            .filter(|&k| self.round >= self.arms[k.index()].cooldown_until_round)
            .collect();

        if eligible.is_empty() {
            return None;
        }

        // Phase 1: Ensure every eligible arm gets at least one trial in canonical order.
        for &kind in &eligible {
            if self.arms[kind.index()].calls == 0 {
                let budget = self.clamped_budget(self.arms[kind.index()].node_budget);
                return Some(LnsDecision {
                    kind,
                    node_budget: budget,
                });
            }
        }

        // Phase 2: UCB1 + EMA reward selection.
        let ln_total = ((self.total_calls + 1) as f64).ln().max(0.0);
        let max_ema = eligible
            .iter()
            .map(|&k| self.arms[k.index()].ema_reward)
            .fold(0.0_f64, f64::max);
        let expl_scale = self.config.exploration_weight * max_ema.max(0.05);

        let mut best_kind = eligible[0];
        let mut best_score = f64::NEG_INFINITY;

        for &kind in &eligible {
            let arm = &self.arms[kind.index()];
            let expl = expl_scale * (ln_total / (arm.calls as f64 + 1.0)).sqrt();
            let score = arm.ema_reward + 0.05 * arm.ema_success_rate + expl;
            if score > best_score {
                best_score = score;
                best_kind = kind;
            }
        }

        let budget = self.clamped_budget(self.arms[best_kind.index()].node_budget);
        Some(LnsDecision {
            kind: best_kind,
            node_budget: budget,
        })
    }

    /// Records the outcome of running `kind`, updating EMA reward (improvement per node spent),
    /// adaptive per-arm node budget, and per-arm / global backoff cooldowns.
    pub fn record_outcome(
        &mut self,
        kind: LnsKind,
        nodes_spent: u64,
        old_obj: f64,
        new_obj: Option<f64>,
        sense: Sense,
    ) {
        let arm = &mut self.arms[kind.index()];
        arm.calls += 1;
        self.total_calls += 1;
        arm.total_nodes_spent = arm.total_nodes_spent.saturating_add(nodes_spent);
        self.total_nodes_spent = self.total_nodes_spent.saturating_add(nodes_spent);

        let alpha = self.config.ema_alpha.clamp(0.01, 1.0);
        let denom_nodes = nodes_spent.max(1) as f64;

        let (improved, norm_imp) = match new_obj {
            Some(no) => {
                let raw = improvement(sense, no, old_obj);
                if raw > 0.0 {
                    let norm = raw / old_obj.abs().max(1.0);
                    (true, norm)
                } else {
                    (false, 0.0)
                }
            }
            None => (false, 0.0),
        };

        let reward = if improved {
            // Improvement per 100 nodes + small positive floor so tiny improvements still register.
            (norm_imp / denom_nodes) * 100.0 + (0.02 / denom_nodes)
        } else {
            0.0
        };

        if arm.calls == 1 {
            arm.ema_reward = reward;
            arm.ema_success_rate = if improved { 1.0 } else { 0.0 };
        } else {
            arm.ema_reward = (1.0 - alpha) * arm.ema_reward + alpha * reward;
            arm.ema_success_rate =
                (1.0 - alpha) * arm.ema_success_rate + alpha * if improved { 1.0 } else { 0.0 };
        }

        if improved {
            arm.successes += 1;
            arm.total_norm_improvement += norm_imp;
            arm.consecutive_failures = 0;
            arm.cooldown_until_round = 0;
            self.global_consecutive_failures = 0;
            self.global_cooldown_until_round = 0;

            let grown = (arm.node_budget.saturating_mul(3) / 2).max(arm.node_budget + 25);
            arm.node_budget = grown.min(self.config.max_nodes_per_call.max(1));
        } else {
            arm.consecutive_failures = arm.consecutive_failures.saturating_add(1);
            self.global_consecutive_failures = self.global_consecutive_failures.saturating_add(1);

            if arm.consecutive_failures >= self.config.arm_backoff_threshold {
                let exp = (arm.consecutive_failures - self.config.arm_backoff_threshold)
                    .min(self.config.max_cooldown_exp);
                let skip = 1u64 << exp;
                // `select_next` increments `self.round` before checking `round >= cooldown_until_round`,
                // so skipping `skip` full rounds makes `self.round + skip + 1` the first eligible round.
                arm.cooldown_until_round = self.round.saturating_add(skip).saturating_add(1);
            }

            let shrunk = (arm.node_budget.saturating_mul(3) / 4)
                .max(self.config.min_nodes_per_call.max(1));
            arm.node_budget = shrunk;

            if self.global_consecutive_failures >= self.config.global_backoff_threshold {
                let exp = (self.global_consecutive_failures - self.config.global_backoff_threshold)
                    .min(self.config.max_cooldown_exp);
                let skip = 1u64 << exp;
                self.global_cooldown_until_round =
                    self.round.saturating_add(skip).saturating_add(1);
            }
        }
    }

    fn clamped_budget(&self, desired: u64) -> u64 {
        let b = desired.clamp(
            self.config.min_nodes_per_call.max(1),
            self.config.max_nodes_per_call.max(1),
        );
        if self.config.max_total_nodes > 0 {
            let rem = self
                .config
                .max_total_nodes
                .saturating_sub(self.total_nodes_spent);
            b.min(rem.max(1))
        } else {
            b
        }
    }
}

/// Combined configuration for `LnsRunner`.
#[derive(Debug, Clone)]
pub struct LnsRunnerConfig {
    pub scheduler: SchedulerConfig,
    pub rins: RinsConfig,
    pub crossover: CrossoverConfig,
    pub dins: DinsConfig,
    pub local_branching: LocalBranchingConfig,
    pub mutation: MutationLnsConfig,
    pub seed: u64,
}

impl Default for LnsRunnerConfig {
    fn default() -> Self {
        Self {
            scheduler: SchedulerConfig::default(),
            rins: RinsConfig::default(),
            crossover: CrossoverConfig::default(),
            dins: DinsConfig::default(),
            local_branching: LocalBranchingConfig::default(),
            mutation: MutationLnsConfig::default(),
            seed: 0x4c4e_5352_2026_1226,
        }
    }
}

/// Unified LNS orchestrator ready to plug directly into Gen 2 Branch-and-Bound nodes.
#[derive(Debug, Clone)]
pub struct LnsRunner {
    pub config: LnsRunnerConfig,
    pub scheduler: AdaptiveLnsScheduler,
    pub lb_state: LocalBranchingState,
    pub rng: Xoshiro256PlusPlus,
}

impl LnsRunner {
    pub fn new(config: LnsRunnerConfig) -> Self {
        let scheduler = AdaptiveLnsScheduler::new(config.scheduler.clone());
        let lb_state = LocalBranchingState::new(&config.local_branching);
        let rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
        Self {
            config,
            scheduler,
            lb_state,
            rng,
        }
    }

    /// Runs one adaptively selected LNS heuristic step using the current `pool` and optional
    /// node `lp_sol`. Automatically inserts any improved incumbent back into `pool` and records
    /// telemetry into the bandit scheduler.
    pub fn run_step(
        &mut self,
        mip: &MipProblem,
        pool: &mut SolutionPool,
        lp_sol: Option<&LpSolution>,
        oracle: &mut dyn SubMipOracle,
    ) -> Option<(LnsKind, LnsOutcome)> {
        let best = pool.best()?.clone();
        let has_lp = lp_sol
            .map(|s| s.primal.len() == mip.n_cols())
            .unwrap_or(false);
        let tol = &self.config.rins.tol;
        let has_free_integers = (0..mip.n_cols()).any(|j| {
            is_free_integral(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol)
        });
        let has_free_binaries = (0..mip.n_cols()).any(|j| {
            is_free_binary(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol)
        });

        let mut available = Vec::with_capacity(5);
        if has_free_integers {
            if has_lp {
                available.push(LnsKind::Rins);
                available.push(LnsKind::Dins);
            }
            if pool.len() >= 2 {
                available.push(LnsKind::Crossover);
            }
            if has_free_binaries {
                available.push(LnsKind::LocalBranching);
            }
            available.push(LnsKind::Mutation);
        }

        let decision = self.scheduler.select_next(&available)?;
        let outcome = match decision.kind {
            LnsKind::Rins => {
                let mut cfg = self.config.rins.clone();
                cfg.node_limit = decision.node_budget;
                cfg.seed = self.rng.next_u64();
                run_rins(
                    mip,
                    &best.primal,
                    best.obj,
                    &lp_sol.unwrap().primal,
                    &cfg,
                    oracle,
                )
            }
            LnsKind::Dins => {
                let mut cfg = self.config.dins.clone();
                cfg.node_limit = decision.node_budget;
                cfg.seed = self.rng.next_u64();
                run_dins(
                    mip,
                    &best.primal,
                    best.obj,
                    &lp_sol.unwrap().primal,
                    Some(pool),
                    &cfg,
                    oracle,
                )
            }
            LnsKind::Crossover => {
                let mut cfg = self.config.crossover.clone();
                cfg.node_limit = decision.node_budget;
                cfg.seed = self.rng.next_u64();
                run_crossover(mip, pool, &cfg, Some(&mut self.rng), oracle)
            }
            LnsKind::LocalBranching => {
                let mut cfg = self.config.local_branching.clone();
                cfg.node_limit = decision.node_budget;
                cfg.seed = self.rng.next_u64();
                run_local_branching(
                    mip,
                    &best.primal,
                    best.obj,
                    &cfg,
                    &mut self.lb_state,
                    oracle,
                )
            }
            LnsKind::Mutation => {
                let mut cfg = self.config.mutation.clone();
                cfg.node_limit = decision.node_budget;
                cfg.seed = self.rng.next_u64();
                run_mutation_lns(
                    mip,
                    &best.primal,
                    best.obj,
                    lp_sol,
                    &cfg,
                    &mut self.rng,
                    oracle,
                )
            }
        };

        let new_obj = if outcome.status == LnsStatus::Improved {
            if let Some(ref sol) = outcome.solution {
                pool.insert(sol.primal.clone(), sol.obj, decision.kind.as_str());
                Some(sol.obj)
            } else {
                None
            }
        } else {
            None
        };

        if outcome.status != LnsStatus::Skipped {
            self.scheduler.record_outcome(
                decision.kind,
                outcome.nodes_used,
                best.obj,
                new_obj,
                mip.lp.sense,
            );
        }

        Some((decision.kind, outcome))
    }
}
