//! Reliability pseudocost branching, strong branching with side-effect domain reductions,
//! and fallback strategies (Most-Fractional, Inference/Conflict, Cloud/Hybrid).

use nm_core::{Tolerances, VarType};

use crate::pseudocost::{PseudocostDelta, PseudocostManager};
use crate::{BoundChange, BranchDir};

/// Result of probing a single bound tightening via [`StrongBranchOracle`].
///
/// All objective gains are reported as non-negative degradations (worsening of the LP bound)
/// regardless of whether the original MIP is minimization or maximization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ProbeResult {
    /// The probed LP subproblem is provably infeasible.
    Infeasible,
    /// The probed LP subproblem's dual bound is provably at or worse than the incumbent cutoff
    /// (no strictly improving integer solution can exist in this branch).
    Cutoff,
    /// The probed LP subproblem remained feasible below cutoff with non-negative objective
    /// degradation `gain >= 0.0`.
    ObjGain(f64),
    /// The probe did not establish a valid bound (e.g., hit iteration limit without a valid
    /// dual bound, numerical instability, or skipped). Neither tightens bounds nor updates pseudocosts.
    Unchanged,
}

impl ProbeResult {
    /// Returns `true` if the branch is provably pruned (`Infeasible` or `Cutoff`).
    #[inline]
    pub const fn is_pruned(self) -> bool {
        matches!(self, ProbeResult::Infeasible | ProbeResult::Cutoff)
    }
}

/// Oracle interface plugged into Gen 2 Dual Simplex for strong-branching probes.
pub trait StrongBranchOracle {
    /// Probes tightening variable `var` within `iter_limit` dual simplex iterations:
    /// - `is_upper == true`: down-branch `x_var <= new_bound` (`new_bound = floor(x*_var)`).
    /// - `is_upper == false`: up-branch `x_var >= new_bound` (`new_bound = ceil(x*_var)`).
    ///
    /// Soundness contract:
    /// - Implementations MUST only return `ProbeResult::Infeasible` or `ProbeResult::Cutoff`
    ///   when backed by a dual-valid proof for the current node LP + the single probed bound change.
    /// - Returning `ProbeResult::Unchanged` is always safe when uncertain.
    fn probe_bound_change(
        &mut self,
        var: usize,
        is_upper: bool,
        new_bound: f64,
        iter_limit: u32,
    ) -> ProbeResult;
}

/// No-op oracle that always returns [`ProbeResult::Unchanged`], useful for pure pseudocost
/// or fallback modes without an active simplex oracle.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopOracle;

impl StrongBranchOracle for NoopOracle {
    #[inline]
    fn probe_bound_change(
        &mut self,
        _var: usize,
        _is_upper: bool,
        _new_bound: f64,
        _iter_limit: u32,
    ) -> ProbeResult {
        ProbeResult::Unchanged
    }
}

/// Branching strategy selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BranchingStrategy {
    /// Adaptive reliability pseudocost branching with strong-branching initialization,
    /// lookahead stall limit, and side-effect domain reductions.
    ReliabilityPseudocost,
    /// Full strong branching on up to `max_candidates` fractional variables regardless of reliability.
    FullStrongBranching,
    /// Pure pseudocost scoring (no strong-branching probes).
    Pseudocost,
    /// Most-fractional variable (`max min(f_down, f_up)`).
    MostFractional,
    /// Inference and conflict (VSIDS + propagation history) guided branching.
    InferenceConflict,
    /// Cloud + Hybrid Achterberg branching combining pseudocosts, inference, conflicts,
    /// cutoffs, and optional alternative LP optima cloud intervals.
    CloudHybrid,
}

/// Ordering rule for selecting which unreliable candidates to probe first during strong branching.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CandidateRanking {
    /// Hybrid score combining pseudocost, inference, conflict, and fractionality.
    Hybrid,
    /// Predicted pseudocost score descending.
    Pseudocost,
    /// Fractionality `min(f_down, f_up)` descending.
    MostFractional,
    /// Conflict score descending, tie-breaking by pseudocost score.
    ConflictScore,
}

/// Configuration for [`BranchingEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReliabilityConfig {
    /// Active branching strategy.
    pub strategy: BranchingStrategy,
    /// Lower bound of the adaptive reliability threshold (`eta_rel`, default `4`).
    pub eta_rel_min: u32,
    /// Upper bound of the adaptive reliability threshold (`eta_rel`, default `8`).
    pub eta_rel_max: u32,
    /// Baseline reliability threshold (`eta_rel`, default `6`, clamped to `[eta_rel_min, eta_rel_max]`).
    pub eta_rel_default: u32,
    /// Ranking order for unreliable strong-branching candidates.
    pub candidate_ranking: CandidateRanking,
    /// Lookahead stall limit: stop strong branching after `lookahead` consecutive candidates
    /// fail to improve the best score.
    pub lookahead: usize,
    /// Minimum relative improvement over `best_score` required to reset the lookahead counter.
    pub lookahead_improve_eps: f64,
    /// Maximum number of candidates to probe in one node.
    pub max_candidates: usize,
    /// Default dual simplex iteration limit per strong-branching probe.
    pub probe_iter_limit: u32,
    /// Depth above which adaptive reliability steps down from `eta_rel_max` toward `eta_rel_min`.
    pub shallow_depth_limit: u32,
    /// Target ratio of strong-branching iterations to total LP iterations before throttling `eta_rel`.
    pub sb_iter_ratio_limit: f64,
    /// If `true`, return [`BranchDecision::DomainReductions`] as soon as a candidate produces a
    /// sound bound tightening (after checking its opposite side for immediate node pruning).
    pub stop_on_domain_reduction: bool,
    /// Multiplier bonus in `CloudHybrid` for variables whose entire cloud interval lies strictly
    /// inside `(floor(x*), ceil(x*))` (cuts off all alternative optima in the cloud).
    pub cloud_interior_bonus: f64,
    /// Penalty multiplier in `CloudHybrid` when the cloud already spans both integer boundaries.
    pub cloud_span_penalty: f64,
}

impl Default for ReliabilityConfig {
    fn default() -> Self {
        Self {
            strategy: BranchingStrategy::ReliabilityPseudocost,
            eta_rel_min: 4,
            eta_rel_max: 8,
            eta_rel_default: 6,
            candidate_ranking: CandidateRanking::Hybrid,
            lookahead: 4,
            lookahead_improve_eps: 1e-6,
            max_candidates: 100,
            probe_iter_limit: 200,
            shallow_depth_limit: 8,
            sb_iter_ratio_limit: 0.5,
            stop_on_domain_reduction: true,
            cloud_interior_bonus: 2.0,
            cloud_span_penalty: 0.5,
        }
    }
}

/// Selected branching variable and child metadata.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BranchChoice {
    /// Column index to branch on.
    pub var: usize,
    /// Fractional LP relaxation value `x*_var`.
    pub lp_val: f64,
    /// Down-branch upper bound `floor(x*_var)`.
    pub down_ub: f64,
    /// Up-branch lower bound `ceil(x*_var)`.
    pub up_lb: f64,
    /// Expected or observed down-branch objective degradation.
    pub down_est_gain: f64,
    /// Expected or observed up-branch objective degradation.
    pub up_est_gain: f64,
    /// Preferred child direction for plunging (smaller expected degradation).
    pub preferred_dir: BranchDir,
    /// Final branching score.
    pub score: f64,
    /// Number of strong-branching variable candidates probed to reach this decision.
    pub candidates_probed: u32,
}

impl BranchChoice {
    /// Returns the down-branch bound change `x_var <= down_ub`.
    #[inline]
    pub fn down_bound_change(&self) -> BoundChange {
        BoundChange::upper(self.var, self.down_ub)
    }

    /// Returns the up-branch bound change `x_var >= up_lb`.
    #[inline]
    pub fn up_bound_change(&self) -> BoundChange {
        BoundChange::lower(self.var, self.up_lb)
    }

    /// Returns `(preferred_change, other_change)` ordered for plunging.
    #[inline]
    pub fn ordered_bound_changes(&self) -> (BoundChange, BoundChange) {
        match self.preferred_dir {
            BranchDir::Down => (self.down_bound_change(), self.up_bound_change()),
            BranchDir::Up => (self.up_bound_change(), self.down_bound_change()),
        }
    }
}

/// Outcome of running the branching decision engine at a Branch-and-Bound node.
#[derive(Debug, Clone, PartialEq)]
pub enum BranchDecision {
    /// All integer and binary variables are integral within tolerance (incumbent candidate).
    AllIntegral,
    /// Both branches of at least one integer variable are provably infeasible or above cutoff,
    /// or an integer variable has an empty integer domain. Prune the entire node immediately.
    Prune,
    /// One or more sound side-effect bound tightenings were discovered (one branch infeasible/cutoff).
    /// Apply these tightenings to the current node and re-solve the LP without branching.
    DomainReductions(Vec<BoundChange>),
    /// Branch on the selected integer variable.
    Branch(BranchChoice),
}

/// Borrowed node state passed to [`BranchingEngine::select_branch`].
#[derive(Debug, Clone, Copy)]
pub struct BranchContext<'a> {
    pub var_types: &'a [VarType],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub lp_primal: &'a [f64],
    pub depth: u32,
    pub total_lp_iters: u64,
    pub total_sb_iters: u64,
    pub tol: Tolerances,
    /// Optional alternative LP optimal solutions for `BranchingStrategy::CloudHybrid`.
    pub cloud_points: &'a [&'a [f64]],
}

impl<'a> BranchContext<'a> {
    /// Constructs a minimal branching context with default tolerances and empty cloud.
    pub fn new(
        var_types: &'a [VarType],
        lower: &'a [f64],
        upper: &'a [f64],
        lp_primal: &'a [f64],
        depth: u32,
    ) -> Self {
        Self {
            var_types,
            lower,
            upper,
            lp_primal,
            depth,
            total_lp_iters: 0,
            total_sb_iters: 0,
            tol: Tolerances::default(),
            cloud_points: &[],
        }
    }
}

/// Cumulative telemetry counters maintained by [`BranchingEngine`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BranchingStats {
    pub calls: u64,
    pub probes_executed: u64,
    pub candidates_probed: u64,
    pub lookahead_stops: u64,
    pub domain_reductions: u64,
    pub nodes_pruned: u64,
    pub all_integral: u64,
}

#[derive(Debug, Clone, Copy)]
struct FractionalCandidate {
    var: usize,
    lp_val: f64,
    down_ub: f64,
    up_lb: f64,
    f_down: f64,
    f_up: f64,
    l_int: f64,
    u_int: f64,
    rank_key: f64,
}

/// Computes the effective integral domain `[l_int, u_int]` for an integral variable,
/// respecting `tol.feas` so tiny floating-point noise on bounds never excludes a valid integer.
#[inline]
fn effective_integer_domain(var_type: VarType, lower: f64, upper: f64, feas_tol: f64) -> (f64, f64) {
    let mut l_int = if lower.is_finite() {
        (lower - feas_tol).ceil()
    } else {
        lower
    };
    let mut u_int = if upper.is_finite() {
        (upper + feas_tol).floor()
    } else {
        upper
    };
    if var_type == VarType::Binary {
        l_int = l_int.max(0.0);
        u_int = u_int.min(1.0);
    }
    (l_int, u_int)
}

enum PscostSink<'a> {
    Direct(&'a mut PseudocostManager),
    Delta {
        base: &'a PseudocostManager,
        delta: &'a mut PseudocostDelta,
    },
}

impl<'a> PscostSink<'a> {
    #[inline]
    fn base(&self) -> &PseudocostManager {
        match self {
            PscostSink::Direct(m) => m,
            PscostSink::Delta { base, .. } => base,
        }
    }

    #[inline]
    fn record_down(&mut self, var: usize, frac_down: f64, gain: f64) {
        match self {
            PscostSink::Direct(m) => m.update_down(var, frac_down, gain),
            PscostSink::Delta { delta, .. } => delta.record_down(var, frac_down, gain),
        }
    }

    #[inline]
    fn record_up(&mut self, var: usize, frac_up: f64, gain: f64) {
        match self {
            PscostSink::Direct(m) => m.update_up(var, frac_up, gain),
            PscostSink::Delta { delta, .. } => delta.record_up(var, frac_up, gain),
        }
    }

    #[inline]
    fn record_cutoff(&mut self, var: usize, is_up: bool) {
        match self {
            PscostSink::Direct(m) => m.record_cutoff(var, is_up),
            PscostSink::Delta { delta, .. } => delta.record_cutoff(var, is_up),
        }
    }
}

/// Decision engine implementing reliability pseudocost branching, strong branching,
/// side-effect domain reductions, and fallback branching strategies.
#[derive(Debug, Clone)]
pub struct BranchingEngine {
    config: ReliabilityConfig,
    stats: BranchingStats,
}

impl BranchingEngine {
    /// Creates a new engine with default [`ReliabilityConfig`].
    pub fn new() -> Self {
        Self::with_config(ReliabilityConfig::default())
    }

    /// Creates a new engine with custom [`ReliabilityConfig`].
    pub fn with_config(config: ReliabilityConfig) -> Self {
        Self {
            config,
            stats: BranchingStats::default(),
        }
    }

    /// Returns the active configuration.
    #[inline]
    pub fn config(&self) -> &ReliabilityConfig {
        &self.config
    }

    /// Mutably borrows the active configuration.
    #[inline]
    pub fn config_mut(&mut self) -> &mut ReliabilityConfig {
        &mut self.config
    }

    /// Returns cumulative branching statistics.
    #[inline]
    pub fn stats(&self) -> BranchingStats {
        self.stats
    }

    /// Computes the adaptive reliability threshold `eta_rel` in `[eta_rel_min, eta_rel_max]`
    /// based on tree depth and strong-branching iteration ratio.
    pub fn effective_eta_rel(&self, depth: u32, total_lp_iters: u64, total_sb_iters: u64) -> u32 {
        let lo = self.config.eta_rel_min.min(self.config.eta_rel_max);
        let hi = self.config.eta_rel_max.max(self.config.eta_rel_min);
        let base = self.config.eta_rel_default.clamp(lo, hi);

        if lo == hi {
            return lo;
        }

        // If strong-branching effort exceeds the target share of LP work, throttle down to `lo`.
        if total_lp_iters > 0 && self.config.sb_iter_ratio_limit > 0.0 {
            let ratio = (total_sb_iters as f64) / (total_lp_iters as f64);
            if ratio >= self.config.sb_iter_ratio_limit {
                return lo;
            }
        }

        // At shallow depths (root and near-root), invest up to `hi` observations for accurate
        // pseudocosts; deeper in the tree linearly taper toward `lo`.
        if depth == 0 {
            hi
        } else if depth <= self.config.shallow_depth_limit {
            base.max(hi.saturating_sub(
                ((depth as u64 * (hi - base) as u64) / (self.config.shallow_depth_limit.max(1) as u64))
                    as u32,
            ))
        } else {
            let excess = depth.saturating_sub(self.config.shallow_depth_limit);
            base.saturating_sub(excess.min(base - lo))
        }
    }

    /// Selects a branching decision and updates `pscost` directly (single-threaded or local copy).
    pub fn select_branch<O: StrongBranchOracle>(
        &mut self,
        ctx: &BranchContext<'_>,
        pscost: &mut PseudocostManager,
        oracle: &mut O,
    ) -> BranchDecision {
        let mut sink = PscostSink::Direct(pscost);
        self.select_branch_internal(ctx, &mut sink, oracle)
    }

    /// Selects a branching decision against a read-only snapshot `pscost` while recording
    /// all pseudocost and cutoff updates into `delta` for lock-free parallel worker merging.
    ///
    /// Performs zero cloning of `pscost`.
    pub fn select_branch_with_delta<O: StrongBranchOracle>(
        &mut self,
        ctx: &BranchContext<'_>,
        pscost: &PseudocostManager,
        delta: &mut PseudocostDelta,
        oracle: &mut O,
    ) -> BranchDecision {
        let mut sink = PscostSink::Delta { base: pscost, delta };
        self.select_branch_internal(ctx, &mut sink, oracle)
    }

    fn select_branch_internal<O: StrongBranchOracle>(
        &mut self,
        ctx: &BranchContext<'_>,
        sink: &mut PscostSink<'_>,
        oracle: &mut O,
    ) -> BranchDecision {
        self.stats.calls += 1;

        let n = ctx
            .var_types
            .len()
            .min(ctx.lower.len())
            .min(ctx.upper.len())
            .min(ctx.lp_primal.len())
            .min(sink.base().n_vars());

        let mut candidates: Vec<FractionalCandidate> = Vec::new();
        let mut immediate_reductions: Vec<BoundChange> = Vec::new();

        for j in 0..n {
            let vt = ctx.var_types[j];
            if !vt.is_integral() {
                continue;
            }
            let l = ctx.lower[j];
            let u = ctx.upper[j];
            if l.is_nan() || u.is_nan() {
                self.stats.nodes_pruned += 1;
                return BranchDecision::Prune;
            }
            let (l_int, u_int) = effective_integer_domain(vt, l, u, ctx.tol.feas);
            // If no integer exists in [l - feas, u + feas], the node is provably infeasible.
            if l_int > u_int {
                self.stats.nodes_pruned += 1;
                return BranchDecision::Prune;
            }

            let x = ctx.lp_primal[j];
            if !x.is_finite() {
                // Never silently accept NaN/inf as AllIntegral.
                let mut tightened = false;
                if l_int.is_finite() && l_int > l + ctx.tol.feas {
                    immediate_reductions.push(BoundChange::lower(j, l_int));
                    tightened = true;
                }
                if u_int.is_finite() && u_int < u - ctx.tol.feas {
                    immediate_reductions.push(BoundChange::upper(j, u_int));
                    tightened = true;
                }
                if tightened {
                    continue;
                }
                if l_int < u_int {
                    let split = if l_int.is_finite() && u_int.is_finite() {
                        ((l_int + u_int) * 0.5).floor().clamp(l_int, u_int - 1.0)
                    } else if l_int.is_finite() {
                        l_int
                    } else if u_int.is_finite() {
                        u_int - 1.0
                    } else {
                        0.0
                    };
                    let synth_x = split + 0.5;
                    let rank_key = self.candidate_rank_key(j, synth_x, 0.5, 0.5, sink.base());
                    candidates.push(FractionalCandidate {
                        var: j,
                        lp_val: synth_x,
                        down_ub: split,
                        up_lb: split + 1.0,
                        f_down: 0.5,
                        f_up: 0.5,
                        l_int,
                        u_int,
                        rank_key,
                    });
                    continue;
                }
                self.stats.nodes_pruned += 1;
                return BranchDecision::Prune;
            }

            if ctx.tol.is_integer(x) {
                let xr = x.round();
                if xr < l_int {
                    if l_int > l + ctx.tol.feas {
                        immediate_reductions.push(BoundChange::lower(j, l_int));
                        continue;
                    }
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                if xr > u_int {
                    if u_int < u - ctx.tol.feas {
                        immediate_reductions.push(BoundChange::upper(j, u_int));
                        continue;
                    }
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                continue;
            }

            let down_ub = x.floor();
            let up_lb = x.ceil();
            let f_down = (x - down_ub).clamp(0.0, 1.0);
            let f_up = (up_lb - x).clamp(0.0, 1.0);

            // Check if one side of the split already lies completely outside [l_int, u_int].
            let down_empty = down_ub < l_int;
            let up_empty = up_lb > u_int;
            if down_empty && up_empty {
                self.stats.nodes_pruned += 1;
                return BranchDecision::Prune;
            }
            if down_empty {
                let target_lb = up_lb.max(l_int);
                if target_lb > l + ctx.tol.feas {
                    immediate_reductions.push(BoundChange::lower(j, target_lb));
                    continue;
                }
                // Lower bound is already at `l_int`: never silently drop this fractional variable
                // into `AllIntegral`. Split `[l_int, u_int]` cleanly when unfixed.
                if l_int < u_int {
                    let split_down = l_int;
                    let split_up = l_int + 1.0;
                    let fd = 0.0;
                    let fu = (split_up - x).clamp(0.0, 1.0);
                    let rank_key = self.candidate_rank_key(j, x, fd, fu, sink.base());
                    candidates.push(FractionalCandidate {
                        var: j,
                        lp_val: x,
                        down_ub: split_down,
                        up_lb: split_up,
                        f_down: fd,
                        f_up: fu,
                        l_int,
                        u_int,
                        rank_key,
                    });
                    continue;
                }
                // Variable is already fixed at `l_int == u_int`: prune if LP value violates feas.
                if (x - l_int).abs() > ctx.tol.feas {
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                continue;
            }
            if up_empty {
                let target_ub = down_ub.min(u_int);
                if target_ub < u - ctx.tol.feas {
                    immediate_reductions.push(BoundChange::upper(j, target_ub));
                    continue;
                }
                // Upper bound is already at `u_int`: split `[l_int, u_int]` cleanly when unfixed.
                if l_int < u_int {
                    let split_down = u_int - 1.0;
                    let split_up = u_int;
                    let fd = (x - split_down).clamp(0.0, 1.0);
                    let fu = 0.0;
                    let rank_key = self.candidate_rank_key(j, x, fd, fu, sink.base());
                    candidates.push(FractionalCandidate {
                        var: j,
                        lp_val: x,
                        down_ub: split_down,
                        up_lb: split_up,
                        f_down: fd,
                        f_up: fu,
                        l_int,
                        u_int,
                        rank_key,
                    });
                    continue;
                }
                if (x - u_int).abs() > ctx.tol.feas {
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                continue;
            }

            let rank_key = self.candidate_rank_key(j, x, f_down, f_up, sink.base());
            candidates.push(FractionalCandidate {
                var: j,
                lp_val: x,
                down_ub,
                up_lb,
                f_down,
                f_up,
                l_int,
                u_int,
                rank_key,
            });
        }

        if !immediate_reductions.is_empty() {
            self.stats.domain_reductions += immediate_reductions.len() as u64;
            return BranchDecision::DomainReductions(immediate_reductions);
        }

        if candidates.is_empty() {
            self.stats.all_integral += 1;
            return BranchDecision::AllIntegral;
        }

        match self.config.strategy {
            BranchingStrategy::MostFractional => {
                self.select_most_fractional(&candidates, sink.base())
            }
            BranchingStrategy::Pseudocost => self.select_pseudocost(&candidates, sink.base()),
            BranchingStrategy::InferenceConflict => {
                self.select_inference_conflict(&candidates, sink.base())
            }
            BranchingStrategy::CloudHybrid => {
                self.select_cloud_hybrid(&candidates, ctx, sink.base())
            }
            BranchingStrategy::FullStrongBranching => self.select_reliability_or_strong(
                &candidates,
                ctx,
                sink,
                oracle,
                u32::MAX,
            ),
            BranchingStrategy::ReliabilityPseudocost => {
                let eta_rel =
                    self.effective_eta_rel(ctx.depth, ctx.total_lp_iters, ctx.total_sb_iters);
                self.select_reliability_or_strong(&candidates, ctx, sink, oracle, eta_rel)
            }
        }
    }

    fn candidate_rank_key(
        &self,
        var: usize,
        lp_val: f64,
        f_down: f64,
        f_up: f64,
        pscost: &PseudocostManager,
    ) -> f64 {
        let frac = f_down.min(f_up);
        match self.config.candidate_ranking {
            CandidateRanking::MostFractional => frac,
            CandidateRanking::Pseudocost => pscost.score_var(var, lp_val),
            CandidateRanking::ConflictScore => {
                pscost.normalized_conflict(var) + 1e-3 * pscost.score_var(var, lp_val) + 1e-6 * frac
            }
            CandidateRanking::Hybrid => {
                let (dd, du) = pscost.predict_gains(var, lp_val);
                pscost.hybrid_score(var, dd, du) + 1e-4 * frac
            }
        }
    }

    fn build_choice(
        c: &FractionalCandidate,
        d_down: f64,
        d_up: f64,
        score: f64,
        candidates_probed: u32,
    ) -> BranchChoice {
        let preferred_dir = if d_down <= d_up {
            BranchDir::Down
        } else {
            BranchDir::Up
        };
        BranchChoice {
            var: c.var,
            lp_val: c.lp_val,
            down_ub: c.down_ub,
            up_lb: c.up_lb,
            down_est_gain: d_down,
            up_est_gain: d_up,
            preferred_dir,
            score,
            candidates_probed,
        }
    }

    fn select_most_fractional(
        &self,
        candidates: &[FractionalCandidate],
        pscost: &PseudocostManager,
    ) -> BranchDecision {
        let mut best_idx = 0usize;
        let mut best_frac = -1.0_f64;
        for (i, c) in candidates.iter().enumerate() {
            let frac = c.f_down.min(c.f_up);
            if frac > best_frac + 1e-12 {
                best_frac = frac;
                best_idx = i;
            }
        }
        let c = &candidates[best_idx];
        let (dd, du) = pscost.predict_gains(c.var, c.lp_val);
        BranchDecision::Branch(Self::build_choice(c, dd, du, best_frac, 0))
    }

    fn select_pseudocost(
        &self,
        candidates: &[FractionalCandidate],
        pscost: &PseudocostManager,
    ) -> BranchDecision {
        let mut best_choice: Option<BranchChoice> = None;
        for c in candidates {
            let (dd, du) = pscost.predict_gains(c.var, c.lp_val);
            let score = pscost.score_gains(dd, du);
            let better = match best_choice {
                None => true,
                Some(ref b) => score > b.score + 1e-12,
            };
            if better {
                best_choice = Some(Self::build_choice(c, dd, du, score, 0));
            }
        }
        BranchDecision::Branch(best_choice.expect("candidates non-empty"))
    }

    fn select_inference_conflict(
        &self,
        candidates: &[FractionalCandidate],
        pscost: &PseudocostManager,
    ) -> BranchDecision {
        let mut best_choice: Option<BranchChoice> = None;
        for c in candidates {
            let (dd, du) = pscost.predict_gains(c.var, c.lp_val);
            let frac = c.f_down.min(c.f_up);
            let score = 0.55 * pscost.normalized_conflict(c.var)
                + 0.35 * pscost.normalized_inference(c.var)
                + 0.10 * pscost.normalized_cutoff(c.var)
                + 1e-4 * pscost.score_gains(dd, du)
                + 1e-6 * frac;
            let better = match best_choice {
                None => true,
                Some(ref b) => score > b.score + 1e-12,
            };
            if better {
                best_choice = Some(Self::build_choice(c, dd, du, score, 0));
            }
        }
        BranchDecision::Branch(best_choice.expect("candidates non-empty"))
    }

    fn select_cloud_hybrid(
        &self,
        candidates: &[FractionalCandidate],
        ctx: &BranchContext<'_>,
        pscost: &PseudocostManager,
    ) -> BranchDecision {
        let mut best_choice: Option<BranchChoice> = None;
        for c in candidates {
            let (dd, du) = pscost.predict_gains(c.var, c.lp_val);
            let base = pscost.hybrid_score(c.var, dd, du);
            let cloud_mult = self.cloud_multiplier(c, ctx);
            let score = base * cloud_mult;
            let better = match best_choice {
                None => true,
                Some(ref b) => score > b.score + 1e-12,
            };
            if better {
                best_choice = Some(Self::build_choice(c, dd, du, score, 0));
            }
        }
        BranchDecision::Branch(best_choice.expect("candidates non-empty"))
    }

    /// Evaluates the Cloud Branching multiplier (Berthold & Salvagnin, 2013):
    /// - If every alternative LP optimum in `cloud_points` stays strictly inside `(down_ub, up_lb)`,
    ///   branching on `c.var` cuts off the entire cloud face -> boost by `cloud_interior_bonus`.
    /// - If the cloud already reaches both `<= down_ub` and `>= up_lb`, both branches contain
    ///   alternative optima with zero degradation -> penalize by `cloud_span_penalty`.
    fn cloud_multiplier(&self, c: &FractionalCandidate, ctx: &BranchContext<'_>) -> f64 {
        if ctx.cloud_points.is_empty() {
            return 1.0;
        }
        let mut min_v = c.lp_val;
        let mut max_v = c.lp_val;
        let mut saw_any = false;
        for pt in ctx.cloud_points {
            if c.var < pt.len() && pt[c.var].is_finite() {
                let v = pt[c.var];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                saw_any = true;
            }
        }
        if !saw_any {
            return 1.0;
        }
        let hits_down = min_v <= c.down_ub + ctx.tol.int;
        let hits_up = max_v >= c.up_lb - ctx.tol.int;
        if !hits_down && !hits_up {
            self.config.cloud_interior_bonus
        } else if hits_down && hits_up {
            self.config.cloud_span_penalty
        } else {
            // One side cuts off the cloud while the other contains an alternative optimum.
            0.5 * (1.0 + self.config.cloud_span_penalty)
        }
    }

    fn select_reliability_or_strong<O: StrongBranchOracle>(
        &mut self,
        candidates: &[FractionalCandidate],
        ctx: &BranchContext<'_>,
        sink: &mut PscostSink<'_>,
        oracle: &mut O,
        eta_rel: u32,
    ) -> BranchDecision {
        let mut best_choice: Option<BranchChoice> = None;
        let mut unreliable: Vec<FractionalCandidate> = Vec::new();

        for &c in candidates {
            let base = sink.base();
            if eta_rel < u32::MAX && base.is_reliable(c.var, eta_rel) {
                let (dd, du) = base.predict_gains(c.var, c.lp_val);
                let score = base.hybrid_score(c.var, dd, du);
                let better = match best_choice {
                    None => true,
                    Some(ref b) => score > b.score + 1e-12,
                };
                if better {
                    best_choice = Some(Self::build_choice(&c, dd, du, score, 0));
                }
            } else {
                unreliable.push(c);
            }
        }

        if unreliable.is_empty() {
            return BranchDecision::Branch(best_choice.expect("candidates non-empty"));
        }

        // Deterministic sort of unreliable candidates: highest rank_key first, tie-break by var index.
        unreliable.sort_by(|a, b| {
            b.rank_key
                .total_cmp(&a.rank_key)
                .then_with(|| a.var.cmp(&b.var))
        });

        let limit = unreliable.len().min(self.config.max_candidates);
        let lookahead = self.config.lookahead;
        let mut consecutive_no_improve = 0usize;
        let mut probed_candidates = 0u32;
        let mut reductions: Vec<BoundChange> = Vec::new();

        for c in &unreliable[..limit] {
            probed_candidates += 1;
            self.stats.candidates_probed += 1;

            // Probe down-branch: x_var <= floor(x*_var) -> is_upper = true.
            let down_res =
                oracle.probe_bound_change(c.var, true, c.down_ub, self.config.probe_iter_limit);
            // Probe up-branch: x_var >= ceil(x*_var) -> is_upper = false.
            let up_res =
                oracle.probe_bound_change(c.var, false, c.up_lb, self.config.probe_iter_limit);
            self.stats.probes_executed += 2;

            // Update pseudocost / cutoff statistics from observed probes.
            let obs_down = match down_res {
                ProbeResult::ObjGain(g) if g.is_finite() => {
                    let g_clamped = g.max(0.0);
                    sink.record_down(c.var, c.f_down, g_clamped);
                    Some(g_clamped)
                }
                ProbeResult::Infeasible | ProbeResult::Cutoff => {
                    sink.record_cutoff(c.var, false);
                    None
                }
                _ => None,
            };

            let obs_up = match up_res {
                ProbeResult::ObjGain(g) if g.is_finite() => {
                    let g_clamped = g.max(0.0);
                    sink.record_up(c.var, c.f_up, g_clamped);
                    Some(g_clamped)
                }
                ProbeResult::Infeasible | ProbeResult::Cutoff => {
                    sink.record_cutoff(c.var, true);
                    None
                }
                _ => None,
            };

            // Side-effect pruning and domain reductions.
            // Soundness: Z = (-inf, floor(x*)] U [ceil(x*), +inf) partitions all integers.
            if down_res.is_pruned() && up_res.is_pruned() {
                self.stats.nodes_pruned += 1;
                return BranchDecision::Prune;
            }

            if down_res.is_pruned() {
                // Down-branch x <= floor(x*) is infeasible/cutoff -> x >= ceil(x*) is forced.
                if c.up_lb > c.u_int {
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                if c.up_lb > ctx.lower[c.var] + ctx.tol.feas {
                    reductions.push(BoundChange::lower(c.var, c.up_lb));
                    self.stats.domain_reductions += 1;
                    if self.config.stop_on_domain_reduction {
                        return BranchDecision::DomainReductions(reductions);
                    }
                }
                continue;
            }

            if up_res.is_pruned() {
                // Up-branch x >= ceil(x*) is infeasible/cutoff -> x <= floor(x*) is forced.
                if c.down_ub < c.l_int {
                    self.stats.nodes_pruned += 1;
                    return BranchDecision::Prune;
                }
                if c.down_ub < ctx.upper[c.var] - ctx.tol.feas {
                    reductions.push(BoundChange::upper(c.var, c.down_ub));
                    self.stats.domain_reductions += 1;
                    if self.config.stop_on_domain_reduction {
                        return BranchDecision::DomainReductions(reductions);
                    }
                }
                continue;
            }

            let base = sink.base();
            let d_down = obs_down.unwrap_or_else(|| c.f_down * base.psi_down(c.var));
            let d_up = obs_up.unwrap_or_else(|| c.f_up * base.psi_up(c.var));
            let score = base.hybrid_score(c.var, d_down, d_up);

            let improved = match best_choice {
                None => true,
                Some(ref b) => {
                    let threshold =
                        b.score + self.config.lookahead_improve_eps * b.score.abs().max(1.0);
                    score > threshold
                }
            };

            if improved {
                best_choice = Some(Self::build_choice(c, d_down, d_up, score, probed_candidates));
                consecutive_no_improve = 0;
            } else {
                consecutive_no_improve += 1;
                if lookahead > 0 && consecutive_no_improve >= lookahead {
                    self.stats.lookahead_stops += 1;
                    break;
                }
            }
        }

        if !reductions.is_empty() {
            return BranchDecision::DomainReductions(reductions);
        }

        // If any unprobed unreliable candidates remain and we still have no choice
        // (e.g., max_candidates == 0), fall back to pseudocost scoring across all candidates.
        match best_choice {
            Some(mut choice) => {
                choice.candidates_probed = probed_candidates;
                BranchDecision::Branch(choice)
            }
            None => self.select_pseudocost(candidates, sink.base()),
        }
    }
}

impl Default for BranchingEngine {
    fn default() -> Self {
        Self::new()
    }
}
