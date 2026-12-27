//! Restart policy and high-signal trigger logic for In-Tree Root Restarts.
//!
//! Monitors Branch-and-Bound progress during an initial bounded pilot window
//! (`pilot_nodes = 150..500`, `pilot_time_s`) and triggers a clean root restart
//! (up to `max_restarts = 2..3`) only when high-signal global discoveries occurred,
//! while strictly enforcing cooldown anti-thrashing, near-solved gap guards, and
//! remaining time-budget guards.

use std::time::Duration;

use nm_core::Sense;

/// Configuration for [`RestartPolicy`].
#[derive(Debug, Clone)]
pub struct RestartPolicyConfig {
    /// Master switch for in-tree root restarts.
    pub enabled: bool,
    /// Maximum number of root restarts permitted in a single solve (default `2`, typical `2..=3`).
    pub max_restarts: usize,
    /// Initial bounded pilot search node window (default `250`, typical `150..=500`).
    pub pilot_nodes: u64,
    /// Multiplicative growth applied to `pilot_nodes` on subsequent restarts (default `1.5`).
    pub pilot_node_growth: f64,
    /// Upper clamp for pilot search node window (default `500`).
    pub max_pilot_nodes: u64,
    /// Maximum wall-clock duration in seconds for a single pilot search window (default `3.0`).
    pub pilot_time_s: f64,
    /// Maximum fraction of remaining time budget a pilot window may consume (default `0.25`).
    pub max_pilot_time_fraction: f64,
    /// Minimum fraction of active integer/binary variables globally fixed to trigger a restart
    /// (default `0.03` = 3%).
    pub min_vars_fixed_fraction: f64,
    /// Minimum absolute count of integer/binary variables globally fixed to trigger a restart
    /// (default `10`).
    pub min_vars_fixed_count: usize,
    /// Minimum relative drop in MIP optimality gap to trigger a restart (default `0.25` = 25%).
    pub min_gap_drop_fraction: f64,
    /// Trigger a restart when the first feasible incumbent is discovered after the root had none
    /// (unlocks reduced-cost fixing and cutoff propagation; default `true`).
    pub trigger_on_first_incumbent: bool,
    /// Minimum batch size of short globally valid conflict cuts learned to trigger a restart
    /// (default `20`).
    pub min_global_conflict_cuts: usize,
    /// Maximum nonzeros for a global conflict cut to count as "short" (default `16`).
    pub max_conflict_cut_nnz: usize,
    /// Anti-thrashing cooldown: minimum nodes evaluated in a round before a subsequent restart
    /// is permitted after an earlier restart (default `150`).
    pub cooldown_nodes: u64,
    /// Anti-thrashing cooldown: minimum elapsed wall-clock seconds since the last restart before
    /// another restart is permitted (default `0.0`).
    pub cooldown_time_s: f64,
    /// Minimum remaining wall-clock time in seconds required to justify re-presolving and
    /// restarting (default `1.0`).
    pub min_remaining_time_s: f64,
    /// Minimum remaining fraction of the total time limit required to justify a restart
    /// (default `0.20` = 20%).
    pub min_remaining_time_fraction: f64,
    /// Skip restarts when the current relative MIP gap is already at or below this threshold
    /// (avoids wasting time on nearly-solved trees; default `5e-3` = 0.5%).
    pub near_solved_gap_tol: f64,
    /// Skip restarts on tiny models with fewer than this many unfixed integer/binary variables
    /// (default `10`).
    pub min_active_integers: usize,
}

impl Default for RestartPolicyConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_restarts: 2,
            pilot_nodes: 250,
            pilot_node_growth: 1.5,
            max_pilot_nodes: 500,
            pilot_time_s: 3.0,
            max_pilot_time_fraction: 0.25,
            min_vars_fixed_fraction: 0.03,
            min_vars_fixed_count: 10,
            min_gap_drop_fraction: 0.25,
            trigger_on_first_incumbent: true,
            min_global_conflict_cuts: 20,
            max_conflict_cut_nnz: 16,
            cooldown_nodes: 150,
            cooldown_time_s: 0.0,
            min_remaining_time_s: 1.0,
            min_remaining_time_fraction: 0.20,
            near_solved_gap_tol: 5e-3,
            min_active_integers: 10,
        }
    }
}

impl RestartPolicyConfig {
    /// Disabled restart policy configuration (zero restarts).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            max_restarts: 0,
            ..Self::default()
        }
    }
}

/// Bounded execution budget computed for the next B&B search segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PilotBudget {
    /// `true` if this segment is a bounded pilot monitored for restart; `false` if this is the
    /// final unrestricted search segment.
    pub is_pilot: bool,
    /// Node limit for this segment (`Some(pilot_nodes)` for bounded pilots, `None` for final).
    pub node_limit: Option<u64>,
    /// Wall-clock time limit for this segment.
    pub time_limit: Option<Duration>,
}

/// Snapshot of B&B progress and global discoveries at the end of a pilot search window.
#[derive(Debug, Clone)]
pub struct PilotSnapshot {
    /// Optimization sense of the problem.
    pub sense: Sense,
    /// Number of unfixed integer/binary variables at the start of this search round.
    pub n_active_integers: usize,
    /// Number of B&B nodes evaluated during this round.
    pub nodes_evaluated: u64,
    /// Wall-clock seconds spent in this round.
    pub elapsed_round_s: f64,
    /// Total cumulative solve wall-clock seconds elapsed so far.
    pub total_elapsed_s: f64,
    /// Overall solve wall-clock time limit in seconds, if configured.
    pub total_time_limit_s: Option<f64>,
    /// Whether an incumbent already existed before this round started.
    pub root_had_incumbent: bool,
    /// Relative MIP optimality gap at the start of this round (`f64::INFINITY` if no incumbent).
    pub initial_gap: f64,
    /// Current relative MIP optimality gap (`f64::INFINITY` if no incumbent).
    pub current_gap: f64,
    /// Whether a verified feasible incumbent currently exists.
    pub has_incumbent: bool,
    /// Count of previously unfixed integer/binary variables globally fixed during this round.
    pub new_global_int_fixings: usize,
    /// Count of global variable bound tightenings collected during this round (telemetry).
    pub new_global_bound_tightenings: usize,
    /// Count of short globally valid conflict cuts learned during this round.
    pub new_short_global_conflict_cuts: usize,
    /// `true` if the B&B tree already finished (Optimal or Infeasible).
    pub tree_exhausted: bool,
}

/// High-signal discovery reason that triggered a root restart.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RestartTriggerReason {
    /// A significant fraction or count of integer/binary variables were globally fixed.
    GlobalVarFixings {
        fixed_count: usize,
        fixed_fraction: f64,
    },
    /// First feasible incumbent was discovered after the root had none.
    FirstIncumbentFound,
    /// Relative optimality gap dropped significantly during the pilot.
    MajorGapDrop {
        old_gap: f64,
        new_gap: f64,
        drop_fraction: f64,
    },
    /// A large batch of short globally valid conflict cuts was learned.
    GlobalConflictCutBatch { cut_count: usize },
}

/// Reason why a root restart was skipped or suppressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipRestartReason {
    Disabled,
    TreeAlreadySolved,
    MaxRestartsReached,
    TooFewActiveIntegers,
    CooldownActive,
    InsufficientRemainingTime,
    NearOptimalGap,
    NoHighSignalDiscovery,
}

/// Decision produced by [`RestartPolicy::evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub enum RestartDecision {
    /// Trigger a clean root restart with all high-signal reasons that fired.
    Restart { reasons: Vec<RestartTriggerReason> },
    /// Do not restart; continue solving the current tree.
    Continue(SkipRestartReason),
}

impl RestartDecision {
    /// Returns `true` if the decision is [`RestartDecision::Restart`].
    #[inline]
    pub fn is_restart(&self) -> bool {
        matches!(self, RestartDecision::Restart { .. })
    }
}

/// Stateful controller governing in-tree root restart eligibility, pilot budgeting,
/// trigger evaluation, and anti-thrashing cooldown tracking.
#[derive(Debug, Clone)]
pub struct RestartPolicy {
    config: RestartPolicyConfig,
    restarts_performed: usize,
    total_nodes_at_last_restart: u64,
    total_time_at_last_restart_s: f64,
    cumulative_nodes: u64,
    trigger_history: Vec<Vec<RestartTriggerReason>>,
}

impl RestartPolicy {
    /// Creates a new `RestartPolicy` with the given configuration.
    pub fn new(config: RestartPolicyConfig) -> Self {
        Self {
            config,
            restarts_performed: 0,
            total_nodes_at_last_restart: 0,
            total_time_at_last_restart_s: 0.0,
            cumulative_nodes: 0,
            trigger_history: Vec::new(),
        }
    }

    /// Creates a `RestartPolicy` with [`RestartPolicyConfig::default`].
    pub fn with_default() -> Self {
        Self::new(RestartPolicyConfig::default())
    }

    /// Borrows the underlying policy configuration.
    #[inline]
    pub fn config(&self) -> &RestartPolicyConfig {
        &self.config
    }

    /// Number of root restarts already executed.
    #[inline]
    pub fn restarts_performed(&self) -> usize {
        self.restarts_performed
    }

    /// Number of remaining root restarts allowed before hitting `max_restarts`.
    #[inline]
    pub fn remaining_restarts(&self) -> usize {
        if !self.config.enabled {
            0
        } else {
            self.config
                .max_restarts
                .saturating_sub(self.restarts_performed)
        }
    }

    /// Cumulative B&B nodes recorded across prior rounds.
    #[inline]
    pub fn cumulative_nodes(&self) -> u64 {
        self.cumulative_nodes
    }

    /// History of trigger reasons for each restart executed so far.
    #[inline]
    pub fn trigger_history(&self) -> &[Vec<RestartTriggerReason>] {
        &self.trigger_history
    }

    /// Computes the bounded pilot node window for the upcoming round, scaled gently by
    /// `pilot_node_growth` and clamped to `max_pilot_nodes`.
    pub fn pilot_node_limit_for_round(&self) -> u64 {
        let base = self.config.pilot_nodes.max(1);
        let cap = self.config.max_pilot_nodes.max(base);
        let growth = self.config.pilot_node_growth.max(1.0);
        let scaled = (base as f64) * growth.powi(self.restarts_performed as i32);
        let target = if scaled.is_finite() {
            scaled.round().max(1.0) as u64
        } else {
            cap
        };
        let mut limit = target.min(cap);
        if self.restarts_performed > 0 {
            limit = limit.max(self.config.cooldown_nodes);
        }
        limit
    }

    /// Returns `true` if starting a bounded pilot search for a potential restart is worthwhile
    /// given the current problem size, gap, and remaining time budget.
    pub fn can_attempt_pilot(
        &self,
        n_active_integers: usize,
        remaining_time_s: Option<f64>,
        total_time_limit_s: Option<f64>,
        current_gap: f64,
    ) -> bool {
        if !self.config.enabled || self.restarts_performed >= self.config.max_restarts {
            return false;
        }
        if n_active_integers < self.config.min_active_integers {
            return false;
        }
        if current_gap.is_finite() && current_gap <= self.config.near_solved_gap_tol {
            return false;
        }
        if !self.has_sufficient_time_budget(remaining_time_s, total_time_limit_s) {
            return false;
        }
        true
    }

    /// Computes the next bounded [`PilotBudget`] (or final unrestricted budget when no more
    /// restarts are permitted).
    pub fn next_pilot_budget(
        &self,
        n_active_integers: usize,
        remaining_time_s: Option<f64>,
        total_time_limit_s: Option<f64>,
        current_gap: f64,
    ) -> PilotBudget {
        if !self.can_attempt_pilot(
            n_active_integers,
            remaining_time_s,
            total_time_limit_s,
            current_gap,
        ) {
            return PilotBudget {
                is_pilot: false,
                node_limit: None,
                time_limit: remaining_time_s
                    .filter(|t| t.is_finite() && *t >= 0.0)
                    .map(Duration::from_secs_f64),
            };
        }

        let node_limit = self.pilot_node_limit_for_round();
        let pilot_time_s = match remaining_time_s {
            Some(rem) if rem.is_finite() && rem > 0.0 => {
                let frac_cap = (rem * self.config.max_pilot_time_fraction.clamp(0.05, 1.0))
                    .max(0.05)
                    .min(rem);
                self.config.pilot_time_s.min(frac_cap)
            }
            Some(_) => 0.0,
            None => self.config.pilot_time_s,
        };

        let time_limit = if pilot_time_s.is_finite() && pilot_time_s > 0.0 {
            Some(Duration::from_secs_f64(pilot_time_s))
        } else {
            None
        };

        PilotBudget {
            is_pilot: true,
            node_limit: Some(node_limit),
            time_limit,
        }
    }

    /// Evaluates whether a root restart should be triggered given `snapshot`.
    ///
    /// Enforces all guards in strict priority order:
    /// 1. Enabled check
    /// 2. Tree already solved check
    /// 3. `max_restarts` limit check
    /// 4. Active integer count check (tiny-tree guard)
    /// 5. Anti-thrashing cooldown check (node & wall-clock cooldown since previous restart)
    /// 6. Near-optimal gap guard
    /// 7. Remaining time-budget guard
    /// 8. High-signal discovery triggers (global fixings, first incumbent / gap drop, conflict batch)
    pub fn evaluate(&self, snapshot: &PilotSnapshot) -> RestartDecision {
        if !self.config.enabled {
            return RestartDecision::Continue(SkipRestartReason::Disabled);
        }
        if snapshot.tree_exhausted {
            return RestartDecision::Continue(SkipRestartReason::TreeAlreadySolved);
        }
        if self.restarts_performed >= self.config.max_restarts {
            return RestartDecision::Continue(SkipRestartReason::MaxRestartsReached);
        }
        if snapshot.n_active_integers < self.config.min_active_integers {
            return RestartDecision::Continue(SkipRestartReason::TooFewActiveIntegers);
        }

        // Anti-thrashing cooldown after an earlier restart.
        if self.restarts_performed > 0 {
            if snapshot.nodes_evaluated < self.config.cooldown_nodes {
                return RestartDecision::Continue(SkipRestartReason::CooldownActive);
            }
            let elapsed_since_last =
                (snapshot.total_elapsed_s - self.total_time_at_last_restart_s).max(0.0);
            if elapsed_since_last + 1e-12 < self.config.cooldown_time_s {
                return RestartDecision::Continue(SkipRestartReason::CooldownActive);
            }
        }

        // Near-solved tree guard: do not restart when gap is already very small.
        if snapshot.current_gap.is_finite()
            && snapshot.current_gap <= self.config.near_solved_gap_tol
        {
            return RestartDecision::Continue(SkipRestartReason::NearOptimalGap);
        }

        // Remaining time-budget guard.
        let remaining_s = snapshot
            .total_time_limit_s
            .map(|tl| (tl - snapshot.total_elapsed_s).max(0.0));
        if !self.has_sufficient_time_budget(remaining_s, snapshot.total_time_limit_s) {
            return RestartDecision::Continue(SkipRestartReason::InsufficientRemainingTime);
        }

        let mut reasons = Vec::new();

        // Trigger 1: Significant global integer/binary variable fixings (>= 3% or >= 10 vars).
        if snapshot.new_global_int_fixings > 0 && snapshot.n_active_integers > 0 {
            let fixed_fraction =
                (snapshot.new_global_int_fixings as f64) / (snapshot.n_active_integers as f64);
            if snapshot.new_global_int_fixings >= self.config.min_vars_fixed_count
                || fixed_fraction + 1e-12 >= self.config.min_vars_fixed_fraction
            {
                reasons.push(RestartTriggerReason::GlobalVarFixings {
                    fixed_count: snapshot.new_global_int_fixings,
                    fixed_fraction,
                });
            }
        }

        // Trigger 2: First incumbent found after root had none, OR major primal gap drop (>= 25%).
        if self.config.trigger_on_first_incumbent
            && !snapshot.root_had_incumbent
            && snapshot.has_incumbent
        {
            reasons.push(RestartTriggerReason::FirstIncumbentFound);
        } else if snapshot.initial_gap.is_finite()
            && snapshot.current_gap.is_finite()
            && snapshot.initial_gap > 1e-12
            && snapshot.current_gap < snapshot.initial_gap
        {
            let drop_fraction =
                (snapshot.initial_gap - snapshot.current_gap) / snapshot.initial_gap;
            if drop_fraction + 1e-12 >= self.config.min_gap_drop_fraction {
                reasons.push(RestartTriggerReason::MajorGapDrop {
                    old_gap: snapshot.initial_gap,
                    new_gap: snapshot.current_gap,
                    drop_fraction,
                });
            }
        }

        // Trigger 3: Large batch of short globally valid conflict cuts learned (>= 20).
        if snapshot.new_short_global_conflict_cuts >= self.config.min_global_conflict_cuts {
            reasons.push(RestartTriggerReason::GlobalConflictCutBatch {
                cut_count: snapshot.new_short_global_conflict_cuts,
            });
        }

        if reasons.is_empty() {
            RestartDecision::Continue(SkipRestartReason::NoHighSignalDiscovery)
        } else {
            RestartDecision::Restart { reasons }
        }
    }

    /// Records that a root restart was executed after `round_nodes` nodes at `total_elapsed_s`.
    pub fn record_restart(
        &mut self,
        round_nodes: u64,
        total_elapsed_s: f64,
        reasons: Vec<RestartTriggerReason>,
    ) {
        self.cumulative_nodes = self.cumulative_nodes.saturating_add(round_nodes);
        self.total_nodes_at_last_restart = self.cumulative_nodes;
        self.total_time_at_last_restart_s = total_elapsed_s;
        self.restarts_performed += 1;
        self.trigger_history.push(reasons);
    }

    /// Records that a round continued/finished without restarting.
    pub fn record_continued(&mut self, round_nodes: u64) {
        self.cumulative_nodes = self.cumulative_nodes.saturating_add(round_nodes);
    }

    /// Total cumulative nodes at the moment the last restart fired.
    #[inline]
    pub fn total_nodes_at_last_restart(&self) -> u64 {
        self.total_nodes_at_last_restart
    }

    fn has_sufficient_time_budget(
        &self,
        remaining_time_s: Option<f64>,
        total_time_limit_s: Option<f64>,
    ) -> bool {
        let Some(rem) = remaining_time_s else {
            return true;
        };
        if !rem.is_finite() {
            return true;
        }
        if rem < self.config.min_remaining_time_s {
            return false;
        }
        if let Some(tl) = total_time_limit_s {
            if tl.is_finite() && tl > 0.0 && (rem / tl) < self.config.min_remaining_time_fraction {
                return false;
            }
        }
        true
    }
}
