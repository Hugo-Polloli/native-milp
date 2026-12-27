//! Zero-contention, cache-hot per-worker Branch-and-Cut [`nm_bb_tree::NodeEvaluator`].

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use nm_bb_tree::{BbNode, GlobalDiscovery, NodeDelta, NodeEvaluator, NodeOutcome, SharedState};
use nm_branching::strong::NoopOracle;
use nm_branching::{
    compute_node_estimate, from_min_bound, to_min_bound, BranchContext, BranchDecision, BranchDir,
    BranchingEngine, PseudocostDelta, PseudocostManager, SharedPseudocostManager,
};
use nm_conflict::{
    round_integral_lower, round_integral_upper, BoundLit, ConflictAnalysisResult, ConflictEngine,
    ConflictOutcome, PropagationConflict, Reason, TightenStatus,
};
use nm_core::{
    compute_mip_gap, Basis, BasisStatus, CoreError, CscMatrix, Cut, CutKind, LpProblem,
    LpSolution, MipProblem, RowSense, Sense, VarType,
};
use nm_cuts_adv::{
    FlowCoverConfig, FlowCoverGenerator, FlowVubTable, ImpliedBoundConfig, ImpliedBoundGenerator,
    StrongCgConfig, StrongCgGenerator,
};
use nm_cuts_comb::{
    separate_cover_cuts_with_bounds, separate_zero_half_cuts_with_bounds, ZeroHalfConfig,
};
use nm_cuts_gmi::{generate_mir_cuts, GmiGenerator, MirConfig, TableauRow as GmiTableauRow};
use nm_heur_adv::{
    polish_continuous, run_clique_heuristics, run_local_search, CliqueRoundConfig,
    CliqueRoundMode, LocalSearchConfig, PolishConfig,
};
use nm_heur_fast::{
    feasibility_pump, polish_and_verify, run_diving, run_rounding_suite, DiveStrategy,
    DivingConfig, FeasPumpConfig, LpOracle, LpOracleRequest,
};
use nm_probing::{CliqueTable, ImplicationGraph, LiftedVarBound, Literal};
use nm_simplex_dual::{CrashMode, DualSimplexConfig, DualSimplexSolver, DualStatus};
use nm_symmetry::OrbitalFixer;

use crate::config::{
    AtomicBcTelemetry, BcHookContext, BcNodeConfig, BcNodeHook, BcTelemetry, BcWorkerStats,
};
use crate::oracle::DualStrongBranchOracle;

/// Exact provable objective grid `(offset_min, step_g)` in canonical minimization space.
///
/// Guarantees that every optimal solution of the MIP has minimization objective
/// `offset_min + k * step_g` for some integer `k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjGranularity {
    pub offset_min: f64,
    pub step: f64,
}

impl ObjGranularity {
    /// Rounds a valid LP lower bound `lb_min` up to the next valid objective grid point.
    ///
    /// Guards against positive simplex noise (e.g. `+1.36e-12` above true LP `0.0` on
    /// `markshare2`): requires `lb_min > grid_k + 1e-7 * (1.0 + lb_min.abs())` before
    /// rounding up to `(k + 1) * step`.
    #[inline]
    pub fn round_dual_bound(&self, lb_min: f64) -> f64 {
        if !lb_min.is_finite() || self.step <= 0.0 {
            return lb_min;
        }
        let tol = 1e-7 * (1.0 + lb_min.abs());
        if tol >= 0.5 * self.step {
            return lb_min;
        }
        let shifted = lb_min - self.offset_min;
        let k = (shifted / self.step).floor();
        let grid_k = self.offset_min + k * self.step;
        if lb_min > grid_k + tol {
            let grid_next = self.offset_min + (k + 1.0) * self.step;
            grid_next.max(lb_min)
        } else {
            grid_k
        }
    }

    /// Computes the tightest valid upper bound (in minimization space) that any solution
    /// strictly improving upon `incumbent_min` must satisfy.
    #[inline]
    pub fn strict_improve_cutoff(&self, incumbent_min: f64) -> f64 {
        if !incumbent_min.is_finite() || self.step <= 0.0 {
            return incumbent_min;
        }
        let tol = 1e-7 * (1.0 + incumbent_min.abs());
        if tol >= 0.5 * self.step {
            return incumbent_min;
        }
        let k = ((incumbent_min - self.offset_min - tol) / self.step).floor();
        self.offset_min + k * self.step
    }
}

/// Immutable + thread-safe shared context cloned across all B&B worker threads via `Arc`.
pub struct BcSharedContext {
    pub mip: Arc<MipProblem>,
    /// Original unpromoted `MipProblem` (before any epigraph implied-integer promotion),
    /// used to verify external `BcNodeHook` candidates without rejecting valid continuous solutions.
    pub verify_mip: Arc<MipProblem>,
    /// Original base row count prior to any root cuts already appended to `mip`.
    pub base_orig_rows: usize,
    pub pseudocosts: SharedPseudocostManager,
    pub orbital_fixer: Option<Arc<OrbitalFixer>>,
    pub clique_table: Option<Arc<CliqueTable>>,
    pub impl_graph: Option<Arc<ImplicationGraph>>,
    pub lifted_bounds: Arc<[LiftedVarBound]>,
    /// Pre-built flow VUB table cached once per solve (eliminates per-node rebuilds).
    pub flow_vub_table: Arc<FlowVubTable>,
    /// Cached problem structure flags to avoid repeated per-node scans.
    pub has_continuous: bool,
    pub has_binary: bool,
    pub obj_granularity: Option<ObjGranularity>,
    /// Optional pre-solved root LP relaxation (from `nm-root`), consumed once at `depth == 0`
    /// to avoid re-solving the root LP!
    pub pre_solved_root_lp: Option<Arc<LpSolution>>,
    pre_solved_root_used: AtomicBool,
    /// Optional initial verified incumbent `(primal, obj_min)` seeded into `SharedState` on
    /// the first node evaluation.
    initial_incumbent: Option<(Vec<f64>, f64)>,
    initial_incumbent_submitted: AtomicBool,
    /// Monotonically increasing proven global lower bound (minimization space) from
    /// globally valid root / objective-cutoff refutation checks.
    global_dual_lb: AtomicU64,
    /// Set to `true` if any worker published a depth-0 cutoff-dependent bound (RCF or SB)
    /// into `SharedState`, so all workers clamp `eff_lb <= cur_inc` for strict soundness.
    global_rcf_published: AtomicBool,
    /// Set to `true` once any asymmetric global bound or cut/clause is published to `SharedState`,
    /// invalidating the initial symmetry group used by `orbital_fixer`.
    orbital_invalidated: AtomicBool,
    /// Tightest `cutoff_test` already claimed by a worker for global single-objective refutation
    /// (prevents multiple workers from duplicating the same refutation check).
    refutation_claimed_cutoff: AtomicU64,
    /// Lock-free aggregated telemetry across all workers.
    telemetry: AtomicBcTelemetry,
    /// Optional live periodic callback hook (e.g., in-tree LNS incumbent injection).
    node_hook: Option<Arc<dyn BcNodeHook>>,
    /// Atomic global node count gate for `node_hook` (only one worker fires per batch).
    next_hook_node: AtomicU64,
    pub config: BcNodeConfig,
}

impl BcSharedContext {
    /// Creates a new shared B&B worker context for `mip`.
    ///
    /// Automatically ensures CSR is populated on `mip` if needed.
    pub fn new(
        mut mip: MipProblem,
        orbital_fixer: Option<Arc<OrbitalFixer>>,
        config: BcNodeConfig,
    ) -> Self {
        mip.lp.ensure_csr();
        let n_cols = mip.n_cols();
        let base_orig_rows = mip.n_rows();
        let obj_granularity = compute_objective_granularity(&mip, base_orig_rows);
        let pseudocosts = SharedPseudocostManager::from_manager(PseudocostManager::with_config(
            n_cols,
            config.pseudocost,
        ));
        let has_continuous = mip.var_types.iter().any(|&vt| vt == VarType::Continuous);
        let has_binary = mip.var_types.iter().any(|&vt| vt == VarType::Binary);
        let flow_vub_table = if has_binary {
            Arc::new(FlowVubTable::build(&mip, None, None, None))
        } else {
            Arc::new(FlowVubTable::default())
        };
        let next_hook = config.hook_node_batch_size.max(1);
        let mip_arc = Arc::new(mip);
        Self {
            verify_mip: Arc::clone(&mip_arc),
            mip: mip_arc,
            base_orig_rows,
            pseudocosts,
            orbital_fixer,
            clique_table: None,
            impl_graph: None,
            lifted_bounds: Arc::from([]),
            flow_vub_table,
            has_continuous,
            has_binary,
            obj_granularity,
            pre_solved_root_lp: None,
            pre_solved_root_used: AtomicBool::new(false),
            initial_incumbent: None,
            initial_incumbent_submitted: AtomicBool::new(false),
            global_dual_lb: AtomicU64::new(f64::NEG_INFINITY.to_bits()),
            global_rcf_published: AtomicBool::new(false),
            orbital_invalidated: AtomicBool::new(false),
            refutation_claimed_cutoff: AtomicU64::new(f64::INFINITY.to_bits()),
            telemetry: AtomicBcTelemetry::default(),
            node_hook: None,
            next_hook_node: AtomicU64::new(next_hook),
            config,
        }
    }

    /// Creates a shared context from an existing `Arc<MipProblem>` (which should already
    /// have `csr` populated for zero-overhead cut separation and propagation).
    pub fn from_arc(
        mip: Arc<MipProblem>,
        orbital_fixer: Option<Arc<OrbitalFixer>>,
        config: BcNodeConfig,
    ) -> Self {
        let n_cols = mip.n_cols();
        let base_orig_rows = mip.n_rows();
        let obj_granularity = compute_objective_granularity(&mip, base_orig_rows);
        let pseudocosts = SharedPseudocostManager::from_manager(PseudocostManager::with_config(
            n_cols,
            config.pseudocost,
        ));
        let has_continuous = mip.var_types.iter().any(|&vt| vt == VarType::Continuous);
        let has_binary = mip.var_types.iter().any(|&vt| vt == VarType::Binary);
        let flow_vub_table = if has_binary {
            Arc::new(FlowVubTable::build(&mip, None, None, None))
        } else {
            Arc::new(FlowVubTable::default())
        };
        let next_hook = config.hook_node_batch_size.max(1);
        Self {
            verify_mip: Arc::clone(&mip),
            mip,
            base_orig_rows,
            pseudocosts,
            orbital_fixer,
            clique_table: None,
            impl_graph: None,
            lifted_bounds: Arc::from([]),
            flow_vub_table,
            has_continuous,
            has_binary,
            obj_granularity,
            pre_solved_root_lp: None,
            pre_solved_root_used: AtomicBool::new(false),
            initial_incumbent: None,
            initial_incumbent_submitted: AtomicBool::new(false),
            global_dual_lb: AtomicU64::new(f64::NEG_INFINITY.to_bits()),
            global_rcf_published: AtomicBool::new(false),
            orbital_invalidated: AtomicBool::new(false),
            refutation_claimed_cutoff: AtomicU64::new(f64::INFINITY.to_bits()),
            telemetry: AtomicBcTelemetry::default(),
            node_hook: None,
            next_hook_node: AtomicU64::new(next_hook),
            config,
        }
    }

    /// Sets the original unpromoted `MipProblem` used to verify external hook candidates.
    pub fn with_verify_mip(mut self, verify_mip: Arc<MipProblem>) -> Self {
        self.verify_mip = verify_mip;
        self
    }

    /// Sets the original base row count (when root cuts are already appended to `mip`)
    /// and recomputes exact objective granularity strictly over base formulation rows.
    pub fn with_base_orig_rows(mut self, base_orig_rows: usize) -> Self {
        self.base_orig_rows = base_orig_rows.min(self.mip.n_rows());
        self.obj_granularity = compute_objective_granularity(&self.mip, self.base_orig_rows);
        self
    }

    /// Attaches probing structures (`CliqueTable`, `ImplicationGraph`, `LiftedVarBound`s)
    /// for 2WL conflict propagation, `nm-cuts-adv`, and `nm-heur-adv`.
    pub fn with_probing(
        mut self,
        clique_table: Option<Arc<CliqueTable>>,
        impl_graph: Option<Arc<ImplicationGraph>>,
        lifted_bounds: Vec<LiftedVarBound>,
    ) -> Self {
        self.clique_table = clique_table;
        self.impl_graph = impl_graph;
        self.lifted_bounds = Arc::from(lifted_bounds);
        if self.has_binary || !self.lifted_bounds.is_empty() {
            let lifted_opt = if self.lifted_bounds.is_empty() {
                None
            } else {
                Some(&*self.lifted_bounds)
            };
            let ig_opt = self.impl_graph.as_deref();
            self.flow_vub_table = Arc::new(FlowVubTable::build(
                &self.mip,
                None,
                lifted_opt,
                ig_opt,
            ));
        }
        self
    }

    /// Attaches a pre-solved root LP solution so worker 0 skips re-solving the root LP.
    pub fn with_pre_solved_root_lp(mut self, root_lp: Option<LpSolution>) -> Self {
        self.pre_solved_root_lp = root_lp.map(Arc::new);
        self
    }

    /// Attaches an initial verified incumbent `(primal, obj_min)` (minimization space) to be
    /// seeded into `SharedState` on first evaluation.
    pub fn with_initial_incumbent(mut self, incumbent: Option<(Vec<f64>, f64)>) -> Self {
        self.initial_incumbent = incumbent;
        self
    }

    /// Attaches an optional live periodic node-batch callback hook (e.g., `nm-lns-bridge`).
    pub fn with_node_hook(mut self, hook: Option<Arc<dyn BcNodeHook>>) -> Self {
        self.node_hook = hook;
        self
    }

    /// Returns a live snapshot of aggregated [`BcTelemetry`] across all workers.
    #[inline]
    pub fn telemetry_snapshot(&self) -> BcTelemetry {
        self.telemetry.snapshot()
    }

    /// Atomically claims the pre-solved root LP solution once for `depth == 0`.
    fn take_pre_solved_root_lp(&self) -> Option<Arc<LpSolution>> {
        let lp = self.pre_solved_root_lp.as_ref()?;
        if !self.pre_solved_root_used.swap(true, Ordering::AcqRel) {
            Some(Arc::clone(lp))
        } else {
            None
        }
    }

    /// Atomically seeds `initial_incumbent` into `shared` at most once.
    fn submit_initial_incumbent_once(&self, shared: &SharedState) {
        if let Some((ref primal, obj_min)) = self.initial_incumbent {
            if !self.initial_incumbent_submitted.swap(true, Ordering::AcqRel) {
                shared.submit_incumbent(primal.clone(), obj_min, 0, 0);
            }
        }
    }

    /// Atomically checks if global `nodes_evaluated` has crossed `next_hook_node` and claims
    /// the hook batch for the calling worker (preventing multi-worker LNS stampedes).
    /// Automatically widens cadence on tiny high-NPS models (`base_orig_rows <= 60`) once
    /// an incumbent is within 2% gap after 2,000 global nodes.
    fn try_claim_hook_batch(&self, global_nodes: u64, has_incumbent: bool, gap: f64) -> bool {
        if self.node_hook.is_none() {
            return false;
        }
        let base_step = self.config.hook_node_batch_size.max(1);
        let step = if self.base_orig_rows <= 60
            && has_incumbent
            && gap.is_finite()
            && gap < 0.02
            && global_nodes >= 2_000
        {
            base_step.saturating_mul(16)
        } else {
            base_step
        };
        let mut target = self.next_hook_node.load(Ordering::Acquire);
        loop {
            if global_nodes < target {
                return false;
            }
            let next = global_nodes.saturating_add(step);
            match self.next_hook_node.compare_exchange_weak(
                target,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => target = actual,
            }
        }
    }

    /// Returns the proven global dual lower bound (minimization space).
    #[inline]
    pub fn global_dual_lb(&self) -> f64 {
        f64::from_bits(self.global_dual_lb.load(Ordering::Acquire))
    }

    /// Atomically raises `global_dual_lb` via CAS-max.
    #[inline]
    pub fn raise_global_dual_lb(&self, lb: f64) {
        if lb.is_nan() {
            return;
        }
        let mut cur_bits = self.global_dual_lb.load(Ordering::Acquire);
        loop {
            let cur = f64::from_bits(cur_bits);
            if lb <= cur {
                break;
            }
            match self.global_dual_lb.compare_exchange_weak(
                cur_bits,
                lb.to_bits(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur_bits = actual,
            }
        }
    }

    /// Atomically claims a strictly tighter `cutoff_test` for one global refutation pass.
    /// Returns `true` for the single worker that wins the CAS.
    fn try_claim_refutation(&self, cutoff_test: f64) -> bool {
        if !cutoff_test.is_finite() {
            return false;
        }
        let mut cur_bits = self.refutation_claimed_cutoff.load(Ordering::Acquire);
        loop {
            let cur = f64::from_bits(cur_bits);
            if cutoff_test >= cur - 1e-6 * cur.abs().max(1.0) {
                return false;
            }
            match self.refutation_claimed_cutoff.compare_exchange_weak(
                cur_bits,
                cutoff_test.to_bits(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => cur_bits = actual,
            }
        }
    }
}

/// Parent branching record kept per worker to measure exact parent->child LP gains on plunge.
#[derive(Debug, Clone, Copy)]
struct LastBranchInfo {
    parent_id: u64,
    var: usize,
    lp_val: f64,
    down_ub: f64,
    up_lb: f64,
    parent_lp_obj_min: f64,
}

/// Per-worker Branch-and-Cut node evaluator implementing [`nm_bb_tree::NodeEvaluator`].
///
/// Owns all hot working state thread-locally (zero cross-thread locks during LP solves,
/// propagation, conflict analysis, cutting, heuristics, and strong branching):
/// - Reusable [`DualSimplexSolver`]
/// - Reusable [`ConflictEngine`] (`Trail`, 2WL learned clauses, cliques, row propagator)
/// - Reusable [`BranchingEngine`] + local [`PseudocostManager`] synced periodically via
///   [`PseudocostDelta`] to [`SharedPseudocostManager`]
/// - Optional shared immutable [`OrbitalFixer`]
/// - Reusable [`GmiGenerator`] and scratch bound/diff buffers (zero hot-path allocations)
pub struct BcNodeEvaluator {
    worker_id: usize,
    ctx: Arc<BcSharedContext>,
    config: BcNodeConfig,
    sense: Sense,
    base_n_rows: usize,
    n_cols: usize,

    // Thread-local engines (first-touched on worker core, zero lock contention).
    solver: DualSimplexSolver,
    conflict: ConflictEngine,
    branching: BranchingEngine,
    local_pscost: PseudocostManager,
    pscost_delta: PseudocostDelta,
    gmi: GmiGenerator,
    flow_cover: FlowCoverGenerator,
    impl_bound: ImpliedBoundGenerator,
    strong_cg: StrongCgGenerator,
    /// Lazily initialized warm scratch solver reused across diving / polish LP calls
    /// (eliminates per-LP `base_lp.clone() + DualSimplexSolver::new` overhead).
    dive_scratch: Option<DiveScratchSolver>,
    /// Thread-local MipProblem copy whose `lp.lower`/`lp.upper` vectors are swapped O(1)
    /// with `node_lb`/`node_ub` for GMI separation and numerical-retry solvers.
    work_mip: MipProblem,

    // Preallocated scratch buffers (reused every node with zero per-node heap allocations).
    global_lb: Vec<f64>,
    global_ub: Vec<f64>,
    cur_lb: Vec<f64>,
    cur_ub: Vec<f64>,
    node_lb: Vec<f64>,
    node_ub: Vec<f64>,
    bound_diff_buf: Vec<(usize, f64, f64)>,
    discovery_buf: Vec<GlobalDiscovery>,
    discovery_cursor: u64,
    delta_flat_buf: Vec<(u32, f64, f64)>,
    delta_spans_buf: Vec<(usize, usize)>,
    fixed_one_buf: Vec<u32>,
    fixed_zero_buf: Vec<u32>,
    local_reductions_buf: Vec<(u32, f64, f64)>,
    rc_fix_buf: Vec<(usize, bool, f64)>,
    gmi_rows_buf: Vec<GmiTableauRow>,
    frac_basic_buf: Vec<(f64, usize)>,
    fc_activities_buf: Vec<f64>,
    fc_seeds_buf: Vec<(usize, f64, f64, f64)>,
    fc_row_vals_buf: Vec<f64>,
    basis_pad_buf: Basis,
    weights_pad_buf: Vec<f64>,

    // State & telemetry.
    single_obj_col: Option<(usize, f64)>,
    global_cuts_added: usize,
    root_propagated: bool,
    root_diving_done: bool,
    last_node_id: u64,
    last_branch_info: Option<LastBranchInfo>,
    pending_lp_iters: u64,
    total_lp_iters: u64,
    total_sb_iters: u64,
    nodes_since_pscost_sync: u64,
    flushed_stats: BcWorkerStats,
    flushed_lp_iters: u64,
    stats: BcWorkerStats,
}

impl Drop for BcNodeEvaluator {
    fn drop(&mut self) {
        self.flush_telemetry();
    }
}

impl BcNodeEvaluator {
    /// Constructs a thread-local [`BcNodeEvaluator`] for `worker_id` from `ctx`.
    pub fn new(worker_id: usize, ctx: Arc<BcSharedContext>) -> Result<Self, CoreError> {
        let mip = &ctx.mip;
        let config = ctx.config.clone();
        let n_cols = mip.n_cols();
        let base_n_rows = mip.n_rows();

        let mut simplex_cfg = config.simplex.clone();
        simplex_cfg.tol = config.tolerances;
        let solver = DualSimplexSolver::new(&mip.lp, simplex_cfg)?;

        let mut conflict_cfg = config.conflict;
        conflict_cfg.feas_tol = config.tolerances.feas;
        conflict_cfg.int_tol = config.tolerances.int;
        let mut conflict = ConflictEngine::from_mip(mip, conflict_cfg, config.clauses);
        if let Some(ref ct) = ctx.clique_table {
            import_probing_cliques(ct, &mut conflict);
        } else {
            populate_cliques_from_mip(mip, &mut conflict);
        }
        if let Some(ref ig) = ctx.impl_graph {
            import_probing_implications(ig, &mip.var_types, &mut conflict);
        }

        // Detect single-variable objective `c_k * x_k + offset` for fast objective-cutoff bound tightening.
        let mut single_obj_col = None;
        let mut nz_obj_count = 0usize;
        let sense_sign = mip.lp.sense.sign();
        for j in 0..n_cols {
            let c = sense_sign * mip.lp.obj[j];
            if c.abs() > 1e-12 {
                nz_obj_count += 1;
                single_obj_col = Some((j, c));
            }
        }
        if nz_obj_count != 1 {
            single_obj_col = None;
        }

        let branching = BranchingEngine::with_config(config.branching);
        let local_pscost = ctx.pseudocosts.snapshot();
        let pscost_delta = PseudocostDelta::with_min_frac(config.pseudocost.min_frac_for_update);
        let gmi = GmiGenerator::new(config.gmi);

        let mut fc_cfg = FlowCoverConfig::default();
        fc_cfg.max_cuts = config.adv_cut_budget;
        fc_cfg.enable_two_row_agg = false;
        fc_cfg.max_agg_seeds = 16;
        let flow_cover = FlowCoverGenerator::new(fc_cfg);

        let mut ib_cfg = ImpliedBoundConfig::default();
        ib_cfg.max_cuts = config.adv_cut_budget;
        let impl_bound = ImpliedBoundGenerator::new(ib_cfg);

        let mut scg_cfg = StrongCgConfig::default();
        scg_cfg.max_cuts = config.adv_cut_budget;
        scg_cfg.max_agg_rows = 1;
        scg_cfg.max_tableau_agg_rows = 12;
        scg_cfg.max_tableau_pairs = 24;
        let strong_cg = StrongCgGenerator::new(scg_cfg);

        let mut global_lb = conflict.trail.global_lower().to_vec();
        let mut global_ub = conflict.trail.global_upper().to_vec();
        for j in 0..n_cols {
            if mip.var_types[j] == VarType::Binary {
                global_lb[j] = global_lb[j].max(0.0);
                global_ub[j] = global_ub[j].min(1.0);
            }
        }
        let cur_lb = mip.lp.lower.clone();
        let cur_ub = mip.lp.upper.clone();
        let node_lb = global_lb.clone();
        let node_ub = global_ub.clone();

        let work_mip = (**mip).clone();

        Ok(Self {
            worker_id,
            sense: mip.lp.sense,
            ctx,
            config,
            base_n_rows,
            n_cols,
            solver,
            conflict,
            branching,
            local_pscost,
            pscost_delta,
            gmi,
            flow_cover,
            impl_bound,
            strong_cg,
            dive_scratch: None,
            work_mip,
            global_lb,
            global_ub,
            cur_lb,
            cur_ub,
            node_lb,
            node_ub,
            bound_diff_buf: Vec::with_capacity(n_cols.min(256)),
            discovery_buf: Vec::with_capacity(64),
            discovery_cursor: 0,
            delta_flat_buf: Vec::with_capacity(256),
            delta_spans_buf: Vec::with_capacity(128),
            fixed_one_buf: Vec::with_capacity(64),
            fixed_zero_buf: Vec::with_capacity(64),
            local_reductions_buf: Vec::with_capacity(32),
            rc_fix_buf: Vec::with_capacity(64),
            gmi_rows_buf: Vec::with_capacity(32),
            frac_basic_buf: Vec::with_capacity(64),
            fc_activities_buf: Vec::new(),
            fc_seeds_buf: Vec::new(),
            fc_row_vals_buf: Vec::new(),
            basis_pad_buf: Basis::new(
                Vec::with_capacity(n_cols),
                Vec::with_capacity(base_n_rows),
            ),
            weights_pad_buf: Vec::with_capacity(base_n_rows),
            single_obj_col,
            global_cuts_added: 0,
            root_propagated: false,
            root_diving_done: false,
            last_node_id: 0,
            last_branch_info: None,
            pending_lp_iters: 0,
            total_lp_iters: 0,
            total_sb_iters: 0,
            nodes_since_pscost_sync: 0,
            flushed_stats: BcWorkerStats::default(),
            flushed_lp_iters: 0,
            stats: BcWorkerStats::default(),
        })
    }

    /// Returns cumulative per-worker statistics.
    #[inline]
    pub fn stats(&self) -> BcWorkerStats {
        self.stats
    }

    /// Flushes newly accumulated per-worker telemetry deltas into `self.ctx.telemetry`.
    fn flush_telemetry(&mut self) {
        let d_nodes = self
            .stats
            .nodes_evaluated
            .saturating_sub(self.flushed_stats.nodes_evaluated);
        let d_iters = self.total_lp_iters.saturating_sub(self.flushed_lp_iters);
        let cur_cuts = self.stats.local_cuts_added + self.stats.global_cuts_published;
        let prev_cuts =
            self.flushed_stats.local_cuts_added + self.flushed_stats.global_cuts_published;
        let d_cuts = cur_cuts.saturating_sub(prev_cuts);
        let d_adv_cuts = self
            .stats
            .adv_cuts_added
            .saturating_sub(self.flushed_stats.adv_cuts_added);
        let d_conflicts = self
            .stats
            .conflicts_learned
            .saturating_sub(self.flushed_stats.conflicts_learned);
        let d_orb = self
            .stats
            .orbital_fixings
            .saturating_sub(self.flushed_stats.orbital_fixings);
        let d_prop_pruned = (self.stats.pre_lp_infeasible + self.stats.orbital_infeasible)
            .saturating_sub(
                self.flushed_stats.pre_lp_infeasible + self.flushed_stats.orbital_infeasible,
            );
        let d_rc = self
            .stats
            .rc_fixings
            .saturating_sub(self.flushed_stats.rc_fixings);
        let d_sb = self
            .stats
            .sb_probes
            .saturating_sub(self.flushed_stats.sb_probes);
        let d_heur = self
            .stats
            .heuristic_incumbents
            .saturating_sub(self.flushed_stats.heuristic_incumbents);
        let d_hook = self
            .stats
            .hook_incumbents
            .saturating_sub(self.flushed_stats.hook_incumbents);

        self.ctx.telemetry.add_batch(
            d_nodes,
            d_iters,
            d_cuts,
            d_adv_cuts,
            d_conflicts,
            d_orb,
            d_prop_pruned,
            d_rc,
            d_sb,
            d_heur,
            d_hook,
        );
        self.flushed_stats = self.stats;
        self.flushed_lp_iters = self.total_lp_iters;
    }

    /// Flushes any accumulated local pseudocost deltas to `SharedPseudocostManager`,
    /// flushes telemetry deltas, and refreshes the local snapshot.
    pub fn sync_pseudocosts(&mut self) {
        self.flush_telemetry();
        if !self.pscost_delta.is_empty() {
            self.ctx.pseudocosts.merge_delta(&self.pscost_delta);
            self.pscost_delta.clear();
        }
        self.local_pscost = self.ctx.pseudocosts.snapshot();
        self.nodes_since_pscost_sync = 0;
    }

    #[inline]
    fn maybe_sync_pseudocosts(&mut self, shared: &SharedState) {
        self.nodes_since_pscost_sync += 1;
        let base_interval = self.config.pseudocost_sync_interval.max(1);
        let interval = if shared.nodes_evaluated() < 128 {
            base_interval.min(2)
        } else {
            base_interval
        };
        if self.nodes_since_pscost_sync >= interval {
            self.sync_pseudocosts();
        }
    }

    // =========================================================================
    // Step 1: Sync Global Discoveries from SharedState
    // =========================================================================

    /// Drains any new global bound tightenings and global cuts/clauses from `shared`
    /// into `global_lb`/`global_ub`, `ConflictEngine`, and `DualSimplexSolver`.
    ///
    /// Returns `false` if global infeasibility is detected.
    fn sync_global_discoveries(&mut self, shared: &SharedState) -> bool {
        // Trail must be at level 0 before applying global tightenings.
        self.conflict.propagator.clear_dirty_rows();
        self.conflict.trail.backtrack(0);

        self.discovery_buf.clear();
        let drained = shared.drain_discoveries(&mut self.discovery_cursor, &mut self.discovery_buf);
        if drained == 0 {
            return true;
        }
        // Any global bound tightening or global cut/clause may break the initial symmetry group.
        self.ctx.orbital_invalidated.store(true, Ordering::Release);

        let feas_tol = self.config.tolerances.feas;
        let int_tol = self.config.tolerances.int;

        for idx in 0..self.discovery_buf.len() {
            match self.discovery_buf[idx].clone() {
                GlobalDiscovery::BoundTightening { col, lower, upper } => {
                    let c = col as usize;
                    if c >= self.n_cols {
                        continue;
                    }
                    let vt = self.ctx.mip.var_types[c];
                    let mut lb = lower;
                    let mut ub = upper;
                    if vt.is_integral() {
                        if lb.is_finite() {
                            lb = round_integral_lower(lb, int_tol);
                        }
                        if ub.is_finite() {
                            ub = round_integral_upper(ub, int_tol);
                        }
                    }
                    if vt == VarType::Binary {
                        lb = lb.max(0.0);
                        ub = ub.min(1.0);
                    }

                    if lb.is_finite() && lb > self.global_lb[c] {
                        self.global_lb[c] = lb;
                        if self.conflict.trail.tighten_global(BoundLit::lower(col, lb)).is_err() {
                            return false;
                        }
                    }
                    if ub.is_finite() && ub < self.global_ub[c] {
                        self.global_ub[c] = ub;
                        if self.conflict.trail.tighten_global(BoundLit::upper(col, ub)).is_err() {
                            return false;
                        }
                    }
                    if self.global_lb[c] > self.global_ub[c] + feas_tol {
                        return false;
                    }
                }
                GlobalDiscovery::Cut(cut_arc) => {
                    if cut_arc.is_local {
                        continue;
                    }
                    if cut_arc.kind == CutKind::Conflict {
                        if let Some(lits) = cut_to_binary_clause(&cut_arc, &self.ctx.mip.var_types)
                        {
                            if lits.len() == 1 {
                                let lit = lits[0];
                                if !self.apply_global_bound_lit(lit) {
                                    return false;
                                }
                            } else if lits.len() >= 2 {
                                self.conflict.clauses.add_clause(
                                    lits,
                                    2,
                                    true,
                                    &self.ctx.mip.var_types,
                                );
                            }
                            continue;
                        }
                    }
                    if self.global_cuts_added < self.config.max_global_cuts_in_lp {
                        let c_owned = (*cut_arc).clone();
                        let added = self.solver.add_cuts(std::slice::from_ref(&c_owned));
                        self.append_cuts_to_work_mip(std::slice::from_ref(&c_owned));
                        self.global_cuts_added += added;
                        self.stats.global_cuts_synced += added as u64;
                    }
                }
            }
        }
        true
    }

    fn apply_global_bound_lit(&mut self, lit: BoundLit) -> bool {
        let c = lit.var as usize;
        if c >= self.n_cols {
            return true;
        }
        let vt = self.ctx.mip.var_types[c];
        let int_tol = self.config.tolerances.int;
        let b = if vt.is_integral() {
            if lit.is_lower {
                round_integral_lower(lit.bound, int_tol)
            } else {
                round_integral_upper(lit.bound, int_tol)
            }
        } else {
            lit.bound
        };
        if lit.is_lower {
            if b > self.global_lb[c] {
                self.global_lb[c] = b;
            }
        } else if b < self.global_ub[c] {
            self.global_ub[c] = b;
        }
        if self.global_lb[c] > self.global_ub[c] + self.config.tolerances.feas {
            return false;
        }
        if self.conflict.trail.decision_level() == 0 {
            self.conflict
                .trail
                .tighten_global(BoundLit::new(lit.var, lit.is_lower, b))
                .is_ok()
        } else {
            true
        }
    }

    // =========================================================================
    // Step 2: Materialize Node Path, Propagate, Conflict Analysis & Orbital Fixing
    // =========================================================================

    /// Collects all ancestor-to-leaf bound change slices from `node` into reusable scratch
    /// buffers in top-down order (`delta_spans_buf` indexes `delta_flat_buf`).
    fn collect_node_deltas(&mut self, node: &BbNode) {
        self.delta_flat_buf.clear();
        self.delta_spans_buf.clear();

        if !node.bound_changes.is_empty() {
            let start = self.delta_flat_buf.len();
            self.delta_flat_buf.extend_from_slice(&node.bound_changes);
            self.delta_spans_buf
                .push((start, self.delta_flat_buf.len()));
        }
        let mut cur = node.parent_delta.as_deref();
        while let Some(link) = cur {
            if !link.changes.is_empty() {
                let start = self.delta_flat_buf.len();
                self.delta_flat_buf.extend_from_slice(&link.changes);
                self.delta_spans_buf
                    .push((start, self.delta_flat_buf.len()));
            }
            cur = link.parent.as_deref();
        }
        // Reverse spans so iteration goes top-down (root -> leaf).
        self.delta_spans_buf.reverse();
    }

    /// Processes a conflict analysis result: updates VSIDS/pseudocost conflict scores,
    /// learns clause locally, and publishes globally valid unit bounds / conflict cuts to `shared`
    /// only when `allow_global` is true (i.e. no cutoff-dependent or symmetry-breaking local
    /// reductions participated in the conflict).
    fn handle_conflict_result(
        &mut self,
        res: &ConflictAnalysisResult,
        shared: &SharedState,
        allow_global: bool,
    ) {
        for &v in &res.bumped_vars {
            self.pscost_delta.record_conflict(v as usize, 1.0);
        }

        if !allow_global {
            return;
        }

        match &res.outcome {
            ConflictOutcome::GlobalBound(lit) => {
                self.stats.conflicts_learned += 1;
                let c = lit.var as usize;
                if c < self.n_cols {
                    let (lb, ub) = if lit.is_lower {
                        (lit.bound, f64::INFINITY)
                    } else {
                        (f64::NEG_INFINITY, lit.bound)
                    };
                    self.ctx.orbital_invalidated.store(true, Ordering::Release);
                    if shared.publish_bound_tightening(lit.var, lb, ub) {
                        self.stats.global_bounds_published += 1;
                    }
                    let _ = self.apply_global_bound_lit(*lit);
                }
            }
            ConflictOutcome::LearnedClause { is_global, .. } => {
                self.stats.conflicts_learned += 1;
                if *is_global {
                    if let Some(cut) = res.to_cut(&self.ctx.mip.var_types) {
                        if !cut.is_local {
                            self.ctx.orbital_invalidated.store(true, Ordering::Release);
                            shared.publish_cut(cut);
                            self.stats.global_cuts_published += 1;
                        }
                    }
                }
            }
            _ => {}
        }

        let _ = self.conflict.learn_and_backjump(res);
    }

    /// Materializes `node` bounds onto `ConflictEngine::trail`, runs fixpoint propagation,
    /// 1-UIP conflict analysis on wipeout, and dynamic orbital fixing.
    ///
    /// Returns `Ok((used_orbital_fixing, ancestor_has_local_reductions))` if the node survives
    /// pre-LP propagation, or `Err(())` if proven infeasible (trail already backtracked to level 0).
    fn pre_lp_propagate_and_orbital_fix(
        &mut self,
        node: &BbNode,
        shared: &SharedState,
    ) -> Result<(bool, bool), ()> {
        self.collect_node_deltas(node);
        self.fixed_one_buf.clear();
        self.fixed_zero_buf.clear();

        let feas_tol = self.config.tolerances.feas;
        let int_tol = self.config.tolerances.int;
        let mut ancestor_has_local_reductions = false;

        // Replay each ancestor-to-leaf step onto the trail at its own decision level.
        for span_idx in 0..self.delta_spans_buf.len() {
            let (start, end) = self.delta_spans_buf[span_idx];
            if end.saturating_sub(start) > 1 {
                ancestor_has_local_reductions = true;
            }
            self.conflict.trail.new_decision_level();

            // By convention, `slice[0]` is the exact branching decision of this tree level
            // (used strictly for Ostrowski Theorem 3 orbital fixing sets F_1 / F_0).
            if start < end {
                let (bcol, blb, bub) = self.delta_flat_buf[start];
                let bc = bcol as usize;
                if bc < self.n_cols && self.ctx.mip.var_types[bc] == VarType::Binary {
                    if blb >= 1.0 - int_tol && bub >= 1.0 - int_tol {
                        self.fixed_one_buf.push(bcol);
                    } else if bub <= int_tol && blb <= int_tol {
                        self.fixed_zero_buf.push(bcol);
                    }
                }
            }

            let allow_global = !ancestor_has_local_reductions
                && !self.ctx.global_rcf_published.load(Ordering::Acquire);

            for k in start..end {
                let (col, lb, ub) = self.delta_flat_buf[k];
                let c = col as usize;
                if c >= self.n_cols {
                    continue;
                }
                if lb.is_finite() {
                    if let TightenStatus::Conflict {
                        var,
                        attempted,
                        reason,
                    } = self
                        .conflict
                        .trail
                        .tighten(BoundLit::lower(col, lb), Reason::Decision)
                    {
                        if self.config.enable_conflict_analysis {
                            self.stats.prop_conflicts_analyzed += 1;
                            let res = self.conflict.analyze_propagation_conflict(
                                PropagationConflict::DomainWipeout {
                                    var,
                                    attempted,
                                    reason,
                                },
                            );
                            self.handle_conflict_result(&res, shared, allow_global);
                        }
                        self.cleanup_trail();
                        self.stats.pre_lp_infeasible += 1;
                        return Err(());
                    }
                }
                if ub.is_finite() {
                    if let TightenStatus::Conflict {
                        var,
                        attempted,
                        reason,
                    } = self
                        .conflict
                        .trail
                        .tighten(BoundLit::upper(col, ub), Reason::Decision)
                    {
                        if self.config.enable_conflict_analysis {
                            self.stats.prop_conflicts_analyzed += 1;
                            let res = self.conflict.analyze_propagation_conflict(
                                PropagationConflict::DomainWipeout {
                                    var,
                                    attempted,
                                    reason,
                                },
                            );
                            self.handle_conflict_result(&res, shared, allow_global);
                        }
                        self.cleanup_trail();
                        self.stats.pre_lp_infeasible += 1;
                        return Err(());
                    }
                }
            }
        }

        let allow_global_prop = !ancestor_has_local_reductions
            && !self.ctx.global_rcf_published.load(Ordering::Acquire);

        // Run fixpoint domain propagation (cliques + 2WL clauses + dirty linear rows).
        if self.config.enable_propagation {
            if !self.root_propagated {
                self.conflict.propagator.mark_all_rows_dirty();
                self.root_propagated = true;
            }
            if let Err(conflict) = self.conflict.propagate() {
                if self.config.enable_conflict_analysis {
                    self.stats.prop_conflicts_analyzed += 1;
                    let res = self.conflict.analyze_propagation_conflict(conflict);
                    self.handle_conflict_result(&res, shared, allow_global_prop);
                }
                self.cleanup_trail();
                self.stats.pre_lp_infeasible += 1;
                return Err(());
            }

            // At depth 0, any bounds deduced by root propagation are globally valid!
            if node.depth == 0 {
                let tl = self.conflict.trail.lower();
                let tu = self.conflict.trail.upper();
                for j in 0..self.n_cols {
                    let improved_lo = tl[j].is_finite() && tl[j] > self.global_lb[j] + feas_tol;
                    let improved_hi = tu[j].is_finite() && tu[j] < self.global_ub[j] - feas_tol;
                    if improved_lo || improved_hi {
                        if improved_lo {
                            self.global_lb[j] = tl[j];
                        }
                        if improved_hi {
                            self.global_ub[j] = tu[j];
                        }
                        self.ctx.orbital_invalidated.store(true, Ordering::Release);
                        if shared.publish_bound_tightening(
                            j as u32,
                            self.global_lb[j],
                            self.global_ub[j],
                        ) {
                            self.stats.global_bounds_published += 1;
                        }
                    }
                }
            }
        }

        // Copy propagated bounds into reusable `node_lb`/`node_ub` scratch buffers.
        self.node_lb.copy_from_slice(self.conflict.trail.lower());
        self.node_ub.copy_from_slice(self.conflict.trail.upper());

        // Dynamic Orbital Fixing (Ostrowski et al. 2011): runs ONLY on branching sets F_1/F_0
        // and only while the initial global symmetry group has not been broken by asymmetric
        // global bounds/cuts or RCF tightenings.
        let mut used_orbital_fixing = false;
        if self.config.enable_orbital_fixing
            && node.depth > 0
            && !self.fixed_zero_buf.is_empty()
            && !self.ctx.orbital_invalidated.load(Ordering::Acquire)
            && !self.ctx.global_rcf_published.load(Ordering::Acquire)
        {
            if let Some(ref fixer) = self.ctx.orbital_fixer {
                if fixer.num_generators() > 0 {
                    let orb = fixer.fix(&self.fixed_one_buf, &self.fixed_zero_buf);
                    if orb.infeasible {
                        self.cleanup_trail();
                        self.stats.orbital_infeasible += 1;
                        return Err(());
                    }
                    for &v_u32 in &orb.fixed_to_zero {
                        let v = v_u32 as usize;
                        if v < self.n_cols {
                            if self.node_lb[v] > feas_tol {
                                self.cleanup_trail();
                                self.stats.orbital_infeasible += 1;
                                return Err(());
                            }
                            if self.node_ub[v] > 0.0 {
                                self.node_ub[v] = 0.0;
                                used_orbital_fixing = true;
                                self.stats.orbital_fixings += 1;
                            }
                        }
                    }
                }
            }
        }

        Ok((used_orbital_fixing, ancestor_has_local_reductions))
    }

    #[inline]
    fn cleanup_trail(&mut self) {
        self.conflict.propagator.clear_dirty_rows();
        self.conflict.trail.backtrack(0);
    }

    // =========================================================================
    // Step 3: Incremental Warm-Start Dual Simplex + Numerical Retry
    // =========================================================================

    /// Applies ONLY the column-bound diff (`cur_lb`/`cur_ub` vs `node_lb`/`node_ub`)
    /// to `self.solver`.
    fn sync_solver_bounds(&mut self) {
        self.bound_diff_buf.clear();
        for j in 0..self.n_cols {
            let nl = self.node_lb[j];
            let nu = self.node_ub[j];
            if nl != self.cur_lb[j] || nu != self.cur_ub[j] {
                self.bound_diff_buf.push((j, nl, nu));
                self.cur_lb[j] = nl;
                self.cur_ub[j] = nu;
            }
        }
        if !self.bound_diff_buf.is_empty() {
            self.solver.change_col_bounds(&self.bound_diff_buf);
        }
    }

    /// Installs a parent `Basis` (and optional paired DSE / Devex pricing weights) into
    /// `self.solver`, padding `row_status`, `basic_vars`, and weights with unit slack entries
    /// if this worker has synced additional global cuts since the parent snapshot was recorded.
    fn install_warm_basis_hint(&mut self, parent_basis: &Basis, parent_weights: Option<&[f64]>) {
        let cur_m = self.solver.n_rows();
        let parent_m = parent_basis.row_status.len();
        if parent_basis.col_status.len() != self.n_cols {
            return;
        }
        if parent_m == cur_m {
            if self.solver.set_basis(parent_basis).is_ok() {
                if let Some(w) = parent_weights {
                    if w.len() == cur_m {
                        self.solver.set_dse_weights(w);
                    }
                }
            }
        } else if parent_m < cur_m {
            self.basis_pad_buf.col_status.clear();
            self.basis_pad_buf
                .col_status
                .extend_from_slice(&parent_basis.col_status);
            self.basis_pad_buf.row_status.clear();
            self.basis_pad_buf
                .row_status
                .extend_from_slice(&parent_basis.row_status);
            self.basis_pad_buf
                .row_status
                .resize(cur_m, BasisStatus::Basic);

            let preserve_pivot_order = parent_basis.basic_vars.len() == parent_m;
            if preserve_pivot_order {
                self.basis_pad_buf.basic_vars.clear();
                self.basis_pad_buf
                    .basic_vars
                    .extend_from_slice(&parent_basis.basic_vars);
                for r in parent_m..cur_m {
                    self.basis_pad_buf.basic_vars.push((self.n_cols + r) as u32);
                }
            } else {
                self.basis_pad_buf.rebuild_basic_vars();
            }

            if self.solver.set_basis(&self.basis_pad_buf).is_ok() {
                if preserve_pivot_order {
                    if let Some(w) = parent_weights {
                        if w.len() == parent_m {
                            self.weights_pad_buf.clear();
                            self.weights_pad_buf.extend_from_slice(w);
                            self.weights_pad_buf.resize(cur_m, 1.0);
                            self.solver.set_dse_weights(&self.weights_pad_buf);
                        }
                    }
                }
            }
        }
    }

    /// Appends `cuts` to `self.work_mip` CSR + row metadata in O(nnz(cuts)) so multi-round
    /// GMI cuts can reference previously added cuts without rebuilding CSC.
    fn append_cuts_to_work_mip(&mut self, cuts: &[Cut]) {
        if cuts.is_empty() {
            return;
        }
        let n = self.n_cols;
        let csr = self
            .work_mip
            .lp
            .csr
            .get_or_insert_with(|| self.work_mip.lp.csc.to_csr());
        let mut pairs: Vec<(u32, f64)> = Vec::new();
        for cut in cuts {
            pairs.clear();
            for (&idx, &coeff) in cut.indices.iter().zip(cut.coeffs.iter()) {
                if (idx as usize) < n && coeff != 0.0 && coeff.is_finite() {
                    pairs.push((idx, coeff));
                }
            }
            pairs.sort_unstable_by_key(|&(idx, _)| idx);
            let mut k = 0;
            while k < pairs.len() {
                let idx = pairs[k].0;
                let mut sum = pairs[k].1;
                k += 1;
                while k < pairs.len() && pairs[k].0 == idx {
                    sum += pairs[k].1;
                    k += 1;
                }
                if sum.abs() > 1e-15 {
                    csr.col_idx.push(idx);
                    csr.values.push(sum);
                }
            }
            csr.row_ptr.push(csr.col_idx.len());
            csr.n_rows += 1;
            self.work_mip.lp.csc.n_rows += 1;
            self.work_mip.lp.row_sense.push(cut.sense);
            self.work_mip.lp.rhs.push(cut.rhs);
            self.work_mip.lp.range_val.push(0.0);
        }
    }

    /// Truncates `self.work_mip` CSR + row metadata back to `new_n_rows` in O(1) time.
    fn truncate_work_mip_rows(&mut self, new_n_rows: usize) {
        if let Some(ref mut csr) = self.work_mip.lp.csr {
            if new_n_rows < csr.n_rows {
                let new_nnz = csr.row_ptr[new_n_rows];
                csr.row_ptr.truncate(new_n_rows + 1);
                csr.col_idx.truncate(new_nnz);
                csr.values.truncate(new_nnz);
                csr.n_rows = new_n_rows;
            }
        }
        self.work_mip.lp.csc.n_rows = new_n_rows;
        self.work_mip.lp.row_sense.truncate(new_n_rows);
        self.work_mip.lp.rhs.truncate(new_n_rows);
        self.work_mip.lp.range_val.truncate(new_n_rows);
    }

    /// Runs a clean fresh-logical-basis retry of the node LP on `NumericalError` or
    /// `IterationLimit` (first unscaled/unperturbed, then scaled/perturbed if still needed)
    /// so numerical glitches or degenerate cycling NEVER cause a false prune or premature abort!
    fn solve_clean_numerical_retry(
        &mut self,
        orig_obj_limit: Option<f64>,
        deadline: Option<Instant>,
    ) -> (DualStatus, LpSolution) {
        if deadline_expired(deadline) {
            return (
                DualStatus::TimeLimit,
                LpSolution::empty(nm_core::LpStatus::TimeLimit),
            );
        }
        self.stats.lp_numerical_retries += 1;

        let mut clean_lp = self.ctx.mip.lp.clone();
        clean_lp.lower.copy_from_slice(&self.node_lb);
        clean_lp.upper.copy_from_slice(&self.node_ub);

        // Pass 1: clean unscaled, unperturbed logical-basis solve.
        let mut clean_cfg = DualSimplexConfig::default();
        clean_cfg.tol = self.config.tolerances;
        clean_cfg.enable_scaling = false;
        clean_cfg.enable_perturbation = false;
        clean_cfg.crash = CrashMode::Logical;
        clean_cfg.obj_limit = orig_obj_limit;
        clean_cfg.time_limit_s = remaining_time_s(deadline);
        clean_cfg.max_iterations = self.config.simplex.max_iterations.max(50_000);

        let first = match DualSimplexSolver::new(&clean_lp, clean_cfg) {
            Ok(mut clean_solver) => {
                let out = clean_solver.solve_with_status();
                let iters = clean_solver.stats().total_iters;
                self.pending_lp_iters += iters;
                self.total_lp_iters += iters;
                out
            }
            Err(_) => (
                DualStatus::NumericalError,
                LpSolution::empty(nm_core::LpStatus::NumericalError),
            ),
        };

        if !matches!(first.0, DualStatus::NumericalError | DualStatus::IterationLimit) {
            return first;
        }
        if deadline_expired(deadline) {
            return (
                DualStatus::TimeLimit,
                LpSolution::empty(nm_core::LpStatus::TimeLimit),
            );
        }

        // Pass 2: fresh scaled + perturbed logical-basis solve to break dual degeneracy cycling.
        let mut pert_cfg = DualSimplexConfig::default();
        pert_cfg.tol = self.config.tolerances;
        pert_cfg.enable_scaling = true;
        pert_cfg.enable_perturbation = true;
        pert_cfg.crash = CrashMode::Logical;
        pert_cfg.obj_limit = orig_obj_limit;
        pert_cfg.time_limit_s = remaining_time_s(deadline);
        pert_cfg.max_iterations = self.config.simplex.max_iterations.max(100_000);

        match DualSimplexSolver::new(&clean_lp, pert_cfg) {
            Ok(mut pert_solver) => {
                let out = pert_solver.solve_with_status();
                let iters = pert_solver.stats().total_iters;
                self.pending_lp_iters += iters;
                self.total_lp_iters += iters;
                out
            }
            Err(_) => first,
        }
    }

    /// Safe branching fallback when LP fails numerically or hits iteration limit without
    /// proving infeasibility or cutoff: splits an unfixed integer variable without pruning,
    /// or resolves an all-integers-fixed leaf node directly without poisoning the global tree.
    fn safe_branch_fallback(
        &mut self,
        node: &BbNode,
        cutoff: f64,
        used_rcf: bool,
        deadline: Option<Instant>,
    ) -> NodeOutcome {
        if deadline_expired(deadline) {
            return NodeOutcome::LimitReached;
        }
        self.stats.lp_safe_fallbacks += 1;
        let feas_tol = self.config.tolerances.feas;

        // Pick an unfixed integral variable (prefer binary, else smallest finite domain).
        let mut best: Option<(usize, f64, f64, f64)> = None;
        for j in 0..self.n_cols {
            let vt = self.ctx.mip.var_types[j];
            if !vt.is_integral() {
                continue;
            }
            let l_int = if self.node_lb[j].is_finite() {
                (self.node_lb[j] - feas_tol).ceil()
            } else {
                self.node_lb[j]
            };
            let u_int = if self.node_ub[j].is_finite() {
                (self.node_ub[j] + feas_tol).floor()
            } else {
                self.node_ub[j]
            };
            if vt == VarType::Binary {
                let lb = l_int.max(0.0);
                let ub = u_int.min(1.0);
                if lb < ub {
                    best = Some((j, 0.0, 1.0, 1.0));
                    break;
                }
            } else if l_int < u_int {
                let width = if l_int.is_finite() && u_int.is_finite() {
                    u_int - l_int
                } else {
                    f64::INFINITY
                };
                let (down_ub, up_lb) = if l_int.is_finite() && u_int.is_finite() {
                    let mid = ((l_int + u_int) * 0.5).floor().clamp(l_int, u_int - 1.0);
                    (mid, mid + 1.0)
                } else if l_int.is_finite() {
                    (l_int, l_int + 1.0)
                } else if u_int.is_finite() {
                    (u_int - 1.0, u_int)
                } else {
                    (0.0, 1.0)
                };
                let replace = match best {
                    None => true,
                    Some((_, _, _, bw)) => width < bw,
                };
                if replace {
                    best = Some((j, down_ub, up_lb, width));
                }
            }
        }

        match best {
            Some((var, down_ub, up_lb, _)) => {
                let shared_delta = node.into_shared_delta();
                let lb = node.lower_bound;
                let c_down = node.child_from_shared_delta_with_weights(
                    shared_delta.clone(),
                    vec![(var as u32, self.node_lb[var], down_ub)],
                    lb,
                    lb,
                    node.basis.clone(),
                    node.warm_dse_weights.clone(),
                );
                let c_up = node.child_from_shared_delta_with_weights(
                    shared_delta,
                    vec![(var as u32, up_lb, self.node_ub[var])],
                    lb,
                    lb,
                    node.basis.clone(),
                    node.warm_dse_weights.clone(),
                );
                NodeOutcome::Branch(vec![c_down, c_up], lb)
            }
            None => {
                // All integer variables are fixed at this leaf node!
                // Case 1: every variable (including continuous) is fixed -> verify point directly.
                let all_fixed = (0..self.n_cols).all(|j| {
                    self.node_lb[j].is_finite()
                        && self.node_ub[j].is_finite()
                        && (self.node_ub[j] - self.node_lb[j]) <= feas_tol
                });
                if all_fixed {
                    let fixed_x: Vec<f64> = (0..self.n_cols)
                        .map(|j| 0.5 * (self.node_lb[j] + self.node_ub[j]))
                        .collect();
                    if let Some((clean, obj_min)) = self.check_integral_solution(&fixed_x) {
                        return NodeOutcome::Integral(clean, obj_min);
                    }
                    return if used_rcf {
                        NodeOutcome::Pruned
                    } else {
                        NodeOutcome::Infeasible
                    };
                }

                // Case 2: continuous variables remain; substitute all fixed integral variables out
                // using Neumaier compensated summation so huge integer coefficients (e.g. +-1e16)
                // cancel exactly in row RHS/LHS and cannot manufacture fake LP slack via tol.feas.
                let orig_lp = &self.ctx.mip.lp;
                let m = orig_lp.n_rows();
                let mut fixed_x = vec![0.0f64; self.n_cols];
                let mut cont_cols = Vec::new();
                let mut row_sum = vec![0.0f64; m];
                let mut row_comp = vec![0.0f64; m];
                let mut obj_sum = orig_lp.obj_offset;
                let mut obj_comp = 0.0f64;

                let neumaier_add = |sum: &mut f64, comp: &mut f64, val: f64| {
                    let t = *sum + val;
                    if sum.abs() >= val.abs() {
                        *comp += (*sum - t) + val;
                    } else {
                        *comp += (val - t) + *sum;
                    }
                    *sum = t;
                };

                for j in 0..self.n_cols {
                    if self.ctx.mip.var_types[j].is_integral() {
                        let l_int = if self.node_lb[j].is_finite() {
                            (self.node_lb[j] - feas_tol).ceil()
                        } else {
                            self.node_lb[j]
                        };
                        let u_int = if self.node_ub[j].is_finite() {
                            (self.node_ub[j] + feas_tol).floor()
                        } else {
                            self.node_ub[j]
                        };
                        if !l_int.is_finite() || !u_int.is_finite() || l_int > u_int {
                            return if used_rcf {
                                NodeOutcome::Pruned
                            } else {
                                NodeOutcome::Infeasible
                            };
                        }
                        let v = if l_int == 0.0 { 0.0 } else { l_int };
                        fixed_x[j] = v;
                        if v != 0.0 {
                            let c = orig_lp.obj[j];
                            if c != 0.0 {
                                neumaier_add(&mut obj_sum, &mut obj_comp, c * v);
                            }
                            let (rows, vals) = orig_lp.csc.col(j);
                            for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
                                if a != 0.0 {
                                    let r = r_u32 as usize;
                                    neumaier_add(&mut row_sum[r], &mut row_comp[r], a * v);
                                }
                            }
                        }
                    } else {
                        if self.node_lb[j] > self.node_ub[j] + feas_tol {
                            return if used_rcf {
                                NodeOutcome::Pruned
                            } else {
                                NodeOutcome::Infeasible
                            };
                        }
                        cont_cols.push(j);
                    }
                }

                let new_obj_offset = obj_sum + obj_comp;
                if !new_obj_offset.is_finite() {
                    return NodeOutcome::LimitReached;
                }

                let mut row_has_cont = vec![false; m];
                for &j in &cont_cols {
                    let (rows, vals) = orig_lp.csc.col(j);
                    for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
                        if a != 0.0 {
                            row_has_cont[r_u32 as usize] = true;
                        }
                    }
                }

                let mut row_map = vec![None::<u32>; m];
                let mut new_row_sense = Vec::new();
                let mut new_rhs = Vec::new();
                let mut new_range_val = Vec::new();

                for i in 0..m {
                    let fixed_act = row_sum[i] + row_comp[i];
                    if !fixed_act.is_finite() {
                        return NodeOutcome::LimitReached;
                    }
                    let (lhs, rhs) = orig_lp.row_bounds(i);
                    if !row_has_cont[i] {
                        if (lhs.is_finite() && fixed_act < lhs - feas_tol)
                            || (rhs.is_finite() && fixed_act > rhs + feas_tol)
                        {
                            return if used_rcf {
                                NodeOutcome::Pruned
                            } else {
                                NodeOutcome::Infeasible
                            };
                        }
                        continue;
                    }

                    let new_lhs = if lhs.is_finite() {
                        lhs - fixed_act
                    } else {
                        f64::NEG_INFINITY
                    };
                    let new_rhs_v = if rhs.is_finite() {
                        rhs - fixed_act
                    } else {
                        f64::INFINITY
                    };
                    row_map[i] = Some(new_row_sense.len() as u32);
                    match orig_lp.row_sense[i] {
                        RowSense::Le => {
                            new_row_sense.push(RowSense::Le);
                            new_rhs.push(new_rhs_v);
                            new_range_val.push(0.0);
                        }
                        RowSense::Ge => {
                            new_row_sense.push(RowSense::Ge);
                            new_rhs.push(new_lhs);
                            new_range_val.push(0.0);
                        }
                        RowSense::Eq => {
                            new_row_sense.push(RowSense::Eq);
                            new_rhs.push(new_lhs);
                            new_range_val.push(0.0);
                        }
                        RowSense::Range => {
                            new_row_sense.push(RowSense::Range);
                            new_rhs.push(new_lhs);
                            new_range_val.push((new_rhs_v - new_lhs).max(0.0));
                        }
                    }
                }

                let kept_m = new_row_sense.len();
                let n_cont = cont_cols.len();
                let mut col_starts = Vec::with_capacity(n_cont + 1);
                let mut row_indices = Vec::new();
                let mut values = Vec::new();
                let mut new_obj = Vec::with_capacity(n_cont);
                let mut new_lower = Vec::with_capacity(n_cont);
                let mut new_upper = Vec::with_capacity(n_cont);
                col_starts.push(0usize);

                for &j in &cont_cols {
                    new_obj.push(orig_lp.obj[j]);
                    let lb = self.node_lb[j];
                    let ub = self.node_ub[j].max(lb);
                    new_lower.push(lb);
                    new_upper.push(ub);
                    let (rows, vals) = orig_lp.csc.col(j);
                    for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
                        if a != 0.0 {
                            if let Some(nr) = row_map[r_u32 as usize] {
                                row_indices.push(nr);
                                values.push(a);
                            }
                        }
                    }
                    col_starts.push(row_indices.len());
                }

                let Ok(leaf_csc) =
                    CscMatrix::from_raw(kept_m, n_cont, col_starts, row_indices, values)
                else {
                    return NodeOutcome::LimitReached;
                };
                let leaf_lp = LpProblem {
                    name: orig_lp.name.clone(),
                    sense: orig_lp.sense,
                    obj_offset: new_obj_offset,
                    obj: new_obj,
                    lower: new_lower,
                    upper: new_upper,
                    row_sense: new_row_sense,
                    rhs: new_rhs,
                    range_val: new_range_val,
                    csc: leaf_csc,
                    csr: None,
                    col_names: Vec::new(),
                    row_names: Vec::new(),
                };

                for &(scaled, perturbed) in &[(false, false), (true, true)] {
                    if deadline_expired(deadline) {
                        return NodeOutcome::LimitReached;
                    }
                    let mut leaf_cfg = DualSimplexConfig::default();
                    leaf_cfg.tol = self.config.tolerances;
                    if !scaled {
                        leaf_cfg.tol.feas = leaf_cfg.tol.feas.min(1e-8);
                    }
                    leaf_cfg.enable_scaling = scaled;
                    leaf_cfg.enable_perturbation = perturbed;
                    leaf_cfg.crash = CrashMode::Logical;
                    leaf_cfg.obj_limit = None;
                    leaf_cfg.time_limit_s = remaining_time_s(deadline);
                    leaf_cfg.max_iterations = 200_000;
                    if let Ok(mut leaf_solver) = DualSimplexSolver::new(&leaf_lp, leaf_cfg) {
                        let (st, sol) = leaf_solver.solve_with_status();
                        let iters = leaf_solver.stats().total_iters;
                        self.pending_lp_iters += iters;
                        self.total_lp_iters += iters;
                        match st {
                            DualStatus::Optimal => {
                                if sol.primal.len() == n_cont {
                                    let mut full_x = fixed_x.clone();
                                    for (ci, &orig_j) in cont_cols.iter().enumerate() {
                                        full_x[orig_j] = sol.primal[ci];
                                    }
                                    if let Some((clean, obj_min)) =
                                        self.check_integral_solution(&full_x)
                                    {
                                        return NodeOutcome::Integral(clean, obj_min);
                                    }
                                }
                                let lb_min = to_min_bound(sol.obj, self.sense);
                                if cutoff.is_finite()
                                    && lb_min > cutoff + self.config.tolerances.opt
                                {
                                    return NodeOutcome::Pruned;
                                }
                            }
                            DualStatus::Infeasible => {
                                return if used_rcf {
                                    NodeOutcome::Pruned
                                } else {
                                    NodeOutcome::Infeasible
                                };
                            }
                            DualStatus::DualCutoff => {
                                return NodeOutcome::Pruned;
                            }
                            _ => {}
                        }
                    }
                }

                NodeOutcome::LimitReached
            }
        }
    }

    // =========================================================================
    // Step 4: Reduced-Cost Fixing & Integrality Check
    // =========================================================================

    /// Performs sound reduced-cost fixing on non-basic integer variables using the
    /// current optimal LP dual bound (`lp_obj_min`) and `cutoff`.
    ///
    /// Returns the number of bounds tightened (appended to `self.rc_fix_buf`).
    fn compute_reduced_cost_fixings(
        &mut self,
        sol: &LpSolution,
        lp_obj_min: f64,
        cutoff_min: f64,
    ) -> usize {
        self.rc_fix_buf.clear();
        if !self.config.enable_reduced_cost_fixing || !cutoff_min.is_finite() {
            return 0;
        }
        let Some(ref basis) = sol.basis else {
            return 0;
        };
        if basis.col_status.len() != self.n_cols || sol.reduced_costs.len() != self.n_cols {
            return 0;
        }

        let gap = cutoff_min - lp_obj_min;
        if gap < 0.0 {
            return 0;
        }
        // Conservative numerical safety cushion so dual noise never over-fixes a valid integer.
        let safe_gap = gap + 1e-6 * cutoff_min.abs().max(1.0);
        let sense_sign = self.sense.sign();
        let rc_min_tol = 1e-6;

        for j in 0..self.n_cols {
            let vt = self.ctx.mip.var_types[j];
            if !vt.is_integral() {
                continue;
            }
            let lo = self.node_lb[j];
            let hi = self.node_ub[j];
            if !lo.is_finite() && !hi.is_finite() {
                continue;
            }
            if lo.is_finite() && hi.is_finite() && (hi - lo) <= 0.5 {
                continue;
            }
            let rc_min = sense_sign * sol.reduced_costs[j];
            if !rc_min.is_finite() {
                continue;
            }

            match basis.col_status[j] {
                BasisStatus::AtLower if rc_min > rc_min_tol && lo.is_finite() => {
                    let max_delta = safe_gap / rc_min;
                    let raw_ub = lo + max_delta;
                    if raw_ub.is_finite() {
                        let new_ub = raw_ub.floor();
                        if new_ub < hi - 0.5 {
                            self.rc_fix_buf.push((j, true, new_ub));
                        }
                    }
                }
                BasisStatus::AtUpper if rc_min < -rc_min_tol && hi.is_finite() => {
                    let max_delta = safe_gap / (-rc_min);
                    let raw_lb = hi - max_delta;
                    if raw_lb.is_finite() {
                        let new_lb = raw_lb.ceil();
                        if new_lb > lo + 0.5 {
                            self.rc_fix_buf.push((j, false, new_lb));
                        }
                    }
                }
                _ => {}
            }
        }
        self.rc_fix_buf.len()
    }

    /// Checks whether `primal` is integer-feasible on the original MIP (snapped & verified).
    ///
    /// When root cuts are appended (`base_orig_rows < n_rows`), falls back to verifying exact
    /// feasibility against all variable bounds, integrality tolerances, and base formulation rows
    /// `0..base_orig_rows` so minor `~1e-6` cut-hygiene rounding noise on a redundant appended cut
    /// can never reject a mathematically valid MIP solution or stall a leaf node.
    fn check_integral_solution(&self, primal: &[f64]) -> Option<(Vec<f64>, f64)> {
        let tol = &self.config.tolerances;
        if primal.len() != self.n_cols {
            return None;
        }
        for j in 0..self.n_cols {
            if self.ctx.mip.var_types[j].is_integral() {
                let x = primal[j];
                if !x.is_finite() || !tol.is_integer(x) {
                    return None;
                }
            }
        }
        if let Some((clean, orig_obj)) = polish_and_verify(&self.ctx.mip, primal, tol) {
            return Some((clean, to_min_bound(orig_obj, self.sense)));
        }

        let base_m = self.ctx.base_orig_rows;
        if base_m < self.ctx.mip.n_rows() {
            if let Some(csr) = self.ctx.mip.lp.csr() {
                let mut snapped = primal.to_vec();
                let mut cont_clamped = false;
                for j in 0..self.n_cols {
                    let mut lo = self.ctx.mip.lp.lower[j];
                    let mut hi = self.ctx.mip.lp.upper[j];
                    if self.ctx.mip.var_types[j] == VarType::Binary {
                        lo = lo.max(0.0);
                        hi = hi.min(1.0);
                    }
                    if self.ctx.mip.var_types[j].is_integral() {
                        let r = snapped[j].round();
                        if (snapped[j] - r).abs() > tol.int {
                            return None;
                        }
                        let lo_eff = if lo.is_finite() {
                            (lo - tol.int).ceil()
                        } else {
                            lo
                        };
                        let hi_eff = if hi.is_finite() {
                            (hi + tol.int).floor()
                        } else {
                            hi
                        };
                        if lo_eff > hi_eff {
                            return None;
                        }
                        let mut clamped = r;
                        if lo_eff.is_finite() && clamped < lo_eff && lo_eff - clamped <= tol.feas {
                            clamped = lo_eff;
                        }
                        if hi_eff.is_finite() && clamped > hi_eff && clamped - hi_eff <= tol.feas {
                            clamped = hi_eff;
                        }
                        snapped[j] = if clamped == 0.0 { 0.0 } else { clamped };
                    } else {
                        if lo.is_finite() && snapped[j] < lo && lo - snapped[j] <= tol.feas {
                            snapped[j] = lo;
                            cont_clamped = true;
                        }
                        if hi.is_finite() && snapped[j] > hi && snapped[j] - hi <= tol.feas {
                            snapped[j] = hi;
                            cont_clamped = true;
                        }
                        if snapped[j] == 0.0 {
                            snapped[j] = 0.0;
                        }
                    }
                }

                let check_base = |cand: &[f64]| -> Option<(Vec<f64>, f64)> {
                    for j in 0..self.n_cols {
                        let x = cand[j];
                        if !x.is_finite() {
                            return None;
                        }
                        let mut lo = self.ctx.mip.lp.lower[j];
                        let mut hi = self.ctx.mip.lp.upper[j];
                        if self.ctx.mip.var_types[j] == VarType::Binary {
                            lo = lo.max(0.0);
                            hi = hi.min(1.0);
                        }
                        if (lo.is_finite() && x < lo - tol.feas)
                            || (hi.is_finite() && x > hi + tol.feas)
                        {
                            return None;
                        }
                        if self.ctx.mip.var_types[j].is_integral() && (x - x.round()).abs() > 0.0 {
                            return None;
                        }
                    }
                    for i in 0..base_m {
                        let (cols, vals) = csr.row(i);
                        let mut sum = 0.0_f64;
                        let mut comp = 0.0_f64;
                        for (&c, &v) in cols.iter().zip(vals.iter()) {
                            let term = v * cand[c as usize];
                            let t = sum + term;
                            if sum.abs() >= term.abs() {
                                comp += (sum - t) + term;
                            } else {
                                comp += (term - t) + sum;
                            }
                            sum = t;
                        }
                        let act = sum + comp;
                        let (r_lo, r_hi) = self.ctx.mip.lp.row_bounds(i);
                        if !act.is_finite()
                            || (r_lo.is_finite() && act < r_lo - tol.feas)
                            || (r_hi.is_finite() && act > r_hi + tol.feas)
                        {
                            return None;
                        }
                    }
                    let mut obj_sum = self.ctx.mip.lp.obj_offset;
                    let mut obj_comp = 0.0_f64;
                    for (&c, &xj) in self.ctx.mip.lp.obj.iter().zip(cand.iter()) {
                        if c != 0.0 && xj != 0.0 {
                            let term = c * xj;
                            let t = obj_sum + term;
                            if obj_sum.abs() >= term.abs() {
                                obj_comp += (obj_sum - t) + term;
                            } else {
                                obj_comp += (term - t) + obj_sum;
                            }
                            obj_sum = t;
                        }
                    }
                    let orig_obj = obj_sum + obj_comp;
                    if orig_obj.is_finite() {
                        Some((cand.to_vec(), to_min_bound(orig_obj, self.sense)))
                    } else {
                        None
                    }
                };

                if let Some(res) = check_base(&snapped) {
                    return Some(res);
                }
                if cont_clamped {
                    let mut int_snapped = snapped;
                    for j in 0..self.n_cols {
                        if !self.ctx.mip.var_types[j].is_integral() {
                            int_snapped[j] = if primal[j] == 0.0 { 0.0 } else { primal[j] };
                        }
                    }
                    if let Some(res) = check_base(&int_snapped) {
                        return Some(res);
                    }
                }
            }
        }
        None
    }

    // =========================================================================
    // Step 5: Shallow Local Cuts (GMI + Cover) & Fast Rounding Heuristics
    // =========================================================================

    /// Runs fast lock / ZI rounding on `x_lp` and submits any verified incumbent to `shared`.
    fn run_node_heuristics(&mut self, x_lp: &[f64], node_id: u64, shared: &SharedState) -> f64 {
        if let Some(hres) = run_rounding_suite(&self.ctx.mip, x_lp, &self.config.rounding) {
            let obj_min = to_min_bound(hres.obj, self.sense);
            if shared.submit_incumbent(hres.primal, obj_min, node_id, self.worker_id) {
                self.stats.heuristic_incumbents += 1;
            }
        }
        shared.node_cutoff()
    }

    /// Runs budgeted `nm-heur-adv` heuristics (`clique_rounding`, `polish_continuous`,
    /// 1-opt `run_local_search`) on promising nodes with strict microsecond & LP-iter caps.
    fn run_adv_node_heuristics(
        &mut self,
        sol: &LpSolution,
        node_depth: u32,
        node_id: u64,
        node_lb_val: f64,
        shared: &SharedState,
        deadline: Option<Instant>,
    ) -> f64 {
        if !self.config.enable_adv_heuristics
            || self.ctx.mip.is_pure_lp()
            || shared.is_stop_requested()
            || deadline_expired(deadline)
        {
            return shared.node_cutoff();
        }
        // Throttle node adv-heuristics on tiny high-NPS models once an incumbent exists.
        let inc_min = shared.incumbent_obj();
        if self.ctx.base_orig_rows <= 60 && node_depth > 1 && inc_min.is_finite() {
            return shared.node_cutoff();
        }
        let cadence_hit = node_depth <= self.config.adv_heur_max_depth
            || (self.config.adv_heur_node_cadence > 0
                && self.stats.nodes_evaluated % self.config.adv_heur_node_cadence == 0);
        if !cadence_hit {
            return shared.node_cutoff();
        }

        // Only invest on promising nodes (no incumbent yet, or within 15% of incumbent).
        let local_gap = if inc_min.is_finite() {
            compute_mip_gap(inc_min, node_lb_val, Sense::Min)
        } else {
            f64::INFINITY
        };
        if inc_min.is_finite() && local_gap > 0.15 && node_depth > 2 {
            return shared.node_cutoff();
        }

        let t_start = Instant::now();
        let mut budget_us = self.config.adv_heur_time_budget_us;
        if let Some(dl) = deadline {
            let rem_us = dl.saturating_duration_since(t_start).as_micros() as u64;
            if rem_us == 0 {
                return shared.node_cutoff();
            }
            budget_us = if budget_us == 0 {
                rem_us
            } else {
                budget_us.min(rem_us)
            };
        }
        let iter_cap = self.config.adv_heur_iter_budget.max(1);
        let ct = self.ctx.clique_table.as_deref();
        let ig = self.ctx.impl_graph.as_deref();

        let heur_deadline = if budget_us > 0 {
            let cap = t_start + Duration::from_micros(budget_us);
            Some(match deadline {
                Some(dl) => dl.min(cap),
                None => cap,
            })
        } else {
            deadline
        };

        let mut adv_oracle = WorkerDiveOracle {
            base_lp: &self.ctx.mip.lp,
            tol: self.config.tolerances,
            scratch: &mut self.dive_scratch,
            deadline: heur_deadline,
            iters: 0,
        };

        let mut newly_found: Option<Vec<f64>> = None;

        // 1. Ultra-fast zero-LP clique / SOS1 rounding (microseconds!).
        if budget_us == 0 || (t_start.elapsed().as_micros() as u64) < budget_us {
            let mut ccfg = CliqueRoundConfig::default();
            ccfg.modes = vec![CliqueRoundMode::MinRemainingValues, CliqueRoundMode::MaxLp];
            ccfg.run_fast_rounding = true;
            ccfg.run_clique_diving = false;
            ccfg.lp_iter_limit = iter_cap;
            ccfg.total_lp_iter_limit = iter_cap;
            ccfg.tol = self.config.tolerances;
            if inc_min.is_finite() {
                ccfg.cutoff_obj = Some(from_min_bound(inc_min, self.sense));
            }
            if let Some(cres) = run_clique_heuristics(
                &self.ctx.mip,
                &sol.primal,
                ct,
                ig,
                &mut adv_oracle,
                &ccfg,
            ) {
                let obj_min = to_min_bound(cres.obj, self.sense);
                let primal_copy = cres.primal.clone();
                if shared.submit_incumbent(cres.primal, obj_min, node_id, self.worker_id) {
                    self.stats.heuristic_incumbents += 1;
                    newly_found = Some(primal_copy);
                }
            }
        }

        // 2. Fast continuous polish on rounded LP solution when continuous variables exist,
        //    fractionality is small (`<= 4` on non-root nodes, `<= 8` at root), and gap > 1%.
        let has_cont = self.ctx.has_continuous;
        let max_polish_frac = if node_depth == 0 { 8 } else { 4 };
        let gap_allows_polish = node_depth == 0 || !inc_min.is_finite() || local_gap > 0.01;
        if has_cont
            && gap_allows_polish
            && newly_found.is_none()
            && adv_oracle.iters < iter_cap
            && (budget_us == 0 || (t_start.elapsed().as_micros() as u64) < budget_us / 2)
        {
            let mut n_frac = 0usize;
            for j in 0..self.n_cols {
                if self.ctx.mip.var_types[j].is_integral()
                    && !self.config.tolerances.is_integer(sol.primal[j])
                {
                    n_frac += 1;
                    if n_frac > max_polish_frac {
                        break;
                    }
                }
            }
            if n_frac > 0 && n_frac <= max_polish_frac {
                let mut pcfg = PolishConfig::default();
                pcfg.lp_iter_limit = iter_cap.saturating_sub(adv_oracle.iters).max(1);
                pcfg.tol = self.config.tolerances;
                if let Some(pres) =
                    polish_continuous(&self.ctx.mip, &sol.primal, &mut adv_oracle, &pcfg)
                {
                    let obj_min = to_min_bound(pres.obj, self.sense);
                    let primal_copy = pres.primal.clone();
                    if shared.submit_incumbent(pres.primal, obj_min, node_id, self.worker_id) {
                        self.stats.heuristic_incumbents += 1;
                        newly_found = Some(primal_copy);
                    }
                }
            }
        }

        // 3. Budgeted 1-opt local search on any newly discovered incumbent (zero-LP + max 2 polish LPs).
        if let Some(seed_primal) = newly_found {
            let elapsed_us = t_start.elapsed().as_micros() as u64;
            if budget_us == 0 || elapsed_us < budget_us {
                let rem_us = if budget_us > 0 {
                    budget_us.saturating_sub(elapsed_us).max(200)
                } else {
                    1_000
                };
                let mut lcfg = LocalSearchConfig::default();
                lcfg.enable_1opt = true;
                lcfg.enable_2opt = false;
                lcfg.enable_clique_swaps = false;
                lcfg.enable_flip_and_polish = has_cont && adv_oracle.iters < iter_cap;
                lcfg.time_limit_us = rem_us;
                lcfg.max_lp_solves = 2;
                lcfg.lp_iter_limit = iter_cap.saturating_sub(adv_oracle.iters).max(1);
                lcfg.max_1opt_candidates = 12;
                lcfg.max_rounds = 1;
                lcfg.tol = self.config.tolerances;

                let rc_opt = if sol.reduced_costs.len() == self.n_cols {
                    Some(sol.reduced_costs.as_slice())
                } else {
                    None
                };
                if let Some(lres) = run_local_search(
                    &self.ctx.mip,
                    &seed_primal,
                    Some(&sol.primal),
                    rc_opt,
                    ct,
                    ig,
                    &mut adv_oracle,
                    &lcfg,
                ) {
                    let obj_min = to_min_bound(lres.obj, self.sense);
                    if shared.submit_incumbent(lres.primal, obj_min, node_id, self.worker_id) {
                        self.stats.heuristic_incumbents += 1;
                    }
                }
            }
        }

        self.pending_lp_iters += adv_oracle.iters;
        self.total_lp_iters += adv_oracle.iters;
        shared.node_cutoff()
    }

    /// Separates GMI (including multi-round GMI over active cuts!), c-MIR, Zero-Half, GCD,
    /// Lifted Cover, and budgeted `nm-cuts-adv` (Flow Cover / Implied Bound / Strong CG) cuts
    /// at the current node LP optimum `sol`.
    fn separate_node_cuts(
        &mut self,
        sol: &LpSolution,
        is_local: bool,
        is_root: bool,
        run_adv_cuts: bool,
        budget: usize,
        deadline: Option<Instant>,
    ) -> Vec<Cut> {
        if budget == 0 || deadline_expired(deadline) {
            return Vec::new();
        }
        let mut candidates: Vec<(f64, Cut)> = Vec::new();

        // 1. GMI cuts from most-fractional basic integer tableau rows (using full `work_mip`
        //    which stays 1-to-1 synced with `self.solver.n_rows()`!).
        if let Some(ref basis) = sol.basis {
            if basis.row_status.len() == self.work_mip.n_rows() {
                self.frac_basic_buf.clear();
                let min_frac = self.config.gmi.min_frac;
                for j in 0..self.n_cols {
                    if self.ctx.mip.var_types[j].is_integral()
                        && basis.col_status[j] == BasisStatus::Basic
                    {
                        let x = sol.primal[j];
                        if x.is_finite() {
                            let f = x - x.floor();
                            let dist = f.min(1.0 - f);
                            if dist >= min_frac {
                                self.frac_basic_buf.push((dist, j));
                            }
                        }
                    }
                }
                self.frac_basic_buf
                    .sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                let max_rows = self
                    .config
                    .max_gmi_rows_per_round
                    .min(self.frac_basic_buf.len());

                self.gmi_rows_buf.clear();
                for idx in 0..max_rows {
                    let col = self.frac_basic_buf[idx].1;
                    if let Some(trow) = self.solver.extract_tableau_row_for_col(col) {
                        self.gmi_rows_buf.push(GmiTableauRow::new(
                            trow.basic_var,
                            trow.basic_val,
                            trow.nonbasic_vars,
                            trow.nonbasic_coeffs,
                        ));
                    }
                }

                if !self.gmi_rows_buf.is_empty() {
                    // O(1) swap of node bounds into `work_mip` for exact local/global GMI validity!
                    std::mem::swap(&mut self.work_mip.lp.lower, &mut self.node_lb);
                    std::mem::swap(&mut self.work_mip.lp.upper, &mut self.node_ub);
                    let gmi_cuts = self.gmi.generate_from_tableau(
                        &self.work_mip,
                        &sol.primal,
                        basis,
                        &self.gmi_rows_buf,
                    );
                    std::mem::swap(&mut self.work_mip.lp.lower, &mut self.node_lb);
                    std::mem::swap(&mut self.work_mip.lp.upper, &mut self.node_ub);

                    for mut cut in gmi_cuts {
                        cut.is_local = is_local;
                        let eff = cut.efficacy(&sol.primal);
                        if eff.is_finite() && eff > 1e-4 {
                            candidates.push((eff, cut));
                        }
                    }
                }
            }
        }

        // 2. Lifted Knapsack Cover cuts using current node bounds.
        if deadline_expired(deadline) {
            return Vec::new();
        }
        let cover_cuts = separate_cover_cuts_with_bounds(
            &self.ctx.mip,
            &sol.primal,
            &self.node_lb,
            &self.node_ub,
            is_local,
            &self.config.cover,
        );
        for cut in cover_cuts {
            let eff = cut.efficacy(&sol.primal);
            if eff.is_finite() && eff > 1e-4 {
                candidates.push((eff, cut));
            }
        }

        // 3. Single-row Chvatal-Gomory GCD cuts (very fast, catches tight epigraph/even-coeff rows).
        let gcd_cuts = separate_gcd_cuts(
            &self.ctx.mip,
            &sol.primal,
            &self.node_lb,
            &self.node_ub,
            is_local,
        );
        for cut in gcd_cuts {
            let eff = cut.efficacy(&sol.primal);
            if eff.is_finite() && eff > 1e-4 {
                candidates.push((eff, cut));
            }
        }

        // 4. At root (`depth == 0`), also run c-MIR and Zero-Half cuts on the base formulation
        //    (respecting current root/cutoff-tightened bounds `node_lb`/`node_ub`)!
        if is_root && !deadline_expired(deadline) {
            let dual_slice = if sol.dual.len() >= self.base_n_rows {
                Some(&sol.dual[..self.base_n_rows])
            } else {
                None
            };
            let mir_cuts = if is_local {
                let mut tmp_mip = (*self.ctx.mip).clone();
                tmp_mip.lp.lower.copy_from_slice(&self.node_lb);
                tmp_mip.lp.upper.copy_from_slice(&self.node_ub);
                generate_mir_cuts(&tmp_mip, &sol.primal, dual_slice, MirConfig::default())
            } else {
                generate_mir_cuts(
                    &self.ctx.mip,
                    &sol.primal,
                    dual_slice,
                    MirConfig::default(),
                )
            };
            for mut cut in mir_cuts {
                cut.is_local = is_local;
                let eff = cut.efficacy(&sol.primal);
                if eff.is_finite() && eff > 1e-4 {
                    candidates.push((eff, cut));
                }
            }
            let mut zh_cfg = ZeroHalfConfig::default();
            zh_cfg.max_cuts = 24;
            let zh_cuts = separate_zero_half_cuts_with_bounds(
                &self.ctx.mip,
                &sol.primal,
                &self.node_lb,
                &self.node_ub,
                is_local,
                &zh_cfg,
            );
            for cut in zh_cuts {
                let eff = cut.efficacy(&sol.primal);
                if eff.is_finite() && eff > 1e-4 {
                    candidates.push((eff, cut));
                }
            }
        }

        // 5. Budgeted `nm-cuts-adv` (Flow Cover / Implied Bound / Strong CG) at shallow nodes
        //    when relative gap > `adv_cut_min_gap` (strict microsecond cap!).
        if run_adv_cuts && self.config.adv_cut_budget > 0 && !deadline_expired(deadline) {
            let adv_start = Instant::now();
            let mut adv_budget_us = self.config.adv_cut_time_budget_us;
            if let Some(dl) = deadline {
                let rem_us = dl.saturating_duration_since(adv_start).as_micros() as u64;
                adv_budget_us = if adv_budget_us == 0 {
                    rem_us
                } else {
                    adv_budget_us.min(rem_us)
                };
            }
            let adv_cap = self.config.adv_cut_budget;
            let dual_slice = if sol.dual.len() >= self.base_n_rows {
                Some(&sol.dual[..self.base_n_rows])
            } else {
                None
            };
            let lifted_opt = if self.ctx.lifted_bounds.is_empty() {
                None
            } else {
                Some(&*self.ctx.lifted_bounds)
            };
            let ig_opt = self.ctx.impl_graph.as_deref();
            let mut adv_added = 0usize;

            // 5a. Generalized Flow Cover cuts (globally valid on `self.ctx.mip`).
            // Uses cached `FlowVubTable` in `BcSharedContext` (zero per-node rebuilds!).
            if !self.ctx.flow_vub_table.is_empty()
                && (adv_budget_us == 0 || (adv_start.elapsed().as_micros() as u64) < adv_budget_us)
            {
                self.flow_cover.config.max_cuts = adv_cap;
                if is_root {
                    self.flow_cover.config.enable_two_row_agg = true;
                    for mut cut in self.flow_cover.generate(
                        &self.ctx.mip,
                        &sol.primal,
                        dual_slice,
                        None,
                        lifted_opt,
                        ig_opt,
                    ) {
                        cut.is_local = is_local;
                        let eff = cut.efficacy(&sol.primal);
                        if eff.is_finite() && eff > 1e-4 && cut.dynamic_range() <= 1e6 {
                            candidates.push((eff, cut));
                            adv_added += 1;
                        }
                    }
                    self.flow_cover.config.enable_two_row_agg = false;
                } else if let Some(csr) = self.ctx.mip.lp.csr() {
                    let n_rows = self.ctx.mip.n_rows();
                    self.fc_activities_buf.resize(n_rows, 0.0);
                    csr.mul_vec(&sol.primal, &mut self.fc_activities_buf);
                    self.fc_seeds_buf.clear();
                    let max_row_nnz = self.flow_cover.config.max_row_nnz;
                    let max_row_slack = self.flow_cover.config.max_row_slack;
                    for i in 0..n_rows {
                        let nnz = csr.row_nnz(i);
                        if nnz < 2 || (max_row_nnz > 0 && nnz > max_row_nnz) {
                            continue;
                        }
                        let (lo, hi) = self.ctx.mip.lp.row_bounds(i);
                        let act = self.fc_activities_buf[i];
                        let dual_mag = dual_slice
                            .and_then(|d| d.get(i).copied())
                            .filter(|v| v.is_finite())
                            .map_or(0.0, f64::abs);
                        if hi.is_finite() {
                            let slack = (hi - act).max(0.0);
                            let slack_lim = max_row_slack.max(0.05 * (1.0 + hi.abs()));
                            if slack <= slack_lim {
                                self.fc_seeds_buf
                                    .push((i, 1.0, hi, dual_mag + 1.0 / (1e-3 + slack)));
                            }
                        }
                        if lo.is_finite() {
                            let slack = (act - lo).max(0.0);
                            let slack_lim = max_row_slack.max(0.05 * (1.0 + lo.abs()));
                            if slack <= slack_lim {
                                self.fc_seeds_buf
                                    .push((i, -1.0, -lo, dual_mag + 1.0 / (1e-3 + slack)));
                            }
                        }
                    }
                    self.fc_seeds_buf
                        .sort_unstable_by(|a, b| b.3.total_cmp(&a.3));
                    let mut fc_found = 0usize;
                    let is_bin = |c: usize| -> bool {
                        self.ctx.mip.var_types[c] == VarType::Binary
                            || (self.ctx.mip.var_types[c].is_integral()
                                && self.ctx.mip.lp.lower[c] >= -1e-9
                                && self.ctx.mip.lp.upper[c] <= 1.0 + 1e-9)
                    };
                    for idx in 0..self.fc_seeds_buf.len() {
                        if fc_found >= adv_cap {
                            break;
                        }
                        if adv_budget_us > 0
                            && (idx & 7) == 0
                            && (adv_start.elapsed().as_micros() as u64) >= adv_budget_us
                        {
                            break;
                        }
                        let (row_i, sign, rhs, _) = self.fc_seeds_buf[idx];
                        let (cols, vals) = csr.row(row_i);
                        if cols.len() == 2 && (is_bin(cols[0] as usize) ^ is_bin(cols[1] as usize))
                        {
                            continue;
                        }
                        let row_cuts = if sign > 0.0 {
                            self.flow_cover.separate_row(
                                &self.ctx.mip,
                                &sol.primal,
                                cols,
                                vals,
                                rhs,
                                &self.ctx.flow_vub_table,
                            )
                        } else {
                            self.fc_row_vals_buf.clear();
                            self.fc_row_vals_buf.extend(vals.iter().map(|&v| -v));
                            self.flow_cover.separate_row(
                                &self.ctx.mip,
                                &sol.primal,
                                cols,
                                &self.fc_row_vals_buf,
                                rhs,
                                &self.ctx.flow_vub_table,
                            )
                        };
                        for mut cut in row_cuts {
                            cut.is_local = is_local;
                            let eff = cut.efficacy(&sol.primal);
                            if eff.is_finite() && eff > 1e-4 && cut.dynamic_range() <= 1e6 {
                                candidates.push((eff, cut));
                                adv_added += 1;
                                fc_found += 1;
                                if fc_found >= adv_cap {
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // 5b. Implied Bound / Probing cuts (globally valid on `self.ctx.mip`).
            if (self.ctx.has_binary || !self.ctx.lifted_bounds.is_empty())
                && (adv_budget_us == 0 || (adv_start.elapsed().as_micros() as u64) < adv_budget_us)
            {
                self.impl_bound.config.max_cuts = adv_cap;
                self.impl_bound.config.use_row_implied_bounds = is_root || ig_opt.is_none();
                for mut cut in self.impl_bound.generate(
                    &self.ctx.mip,
                    &sol.primal,
                    ig_opt,
                    lifted_opt,
                    Some(&self.global_lb),
                    Some(&self.global_ub),
                ) {
                    cut.is_local = is_local;
                    let eff = cut.efficacy(&sol.primal);
                    if eff.is_finite() && eff > 1e-4 && cut.dynamic_range() <= 1e6 {
                        candidates.push((eff, cut));
                        adv_added += 1;
                    }
                }
            }

            // 5c. Strong Chvatal-Gomory (tableau + single-row base) cuts.
            if adv_budget_us == 0 || (adv_start.elapsed().as_micros() as u64) < adv_budget_us {
                self.strong_cg.config.max_cuts = adv_cap;
                if let Some(ref basis) = sol.basis {
                    if basis.row_status.len() == self.work_mip.n_rows()
                        && !self.gmi_rows_buf.is_empty()
                    {
                        std::mem::swap(&mut self.work_mip.lp.lower, &mut self.node_lb);
                        std::mem::swap(&mut self.work_mip.lp.upper, &mut self.node_ub);
                        let tab_cuts = self.strong_cg.generate_from_tableau(
                            &self.work_mip,
                            &sol.primal,
                            basis,
                            &self.gmi_rows_buf,
                        );
                        std::mem::swap(&mut self.work_mip.lp.lower, &mut self.node_lb);
                        std::mem::swap(&mut self.work_mip.lp.upper, &mut self.node_ub);
                        for mut cut in tab_cuts {
                            cut.is_local = is_local;
                            let eff = cut.efficacy(&sol.primal);
                            if eff.is_finite() && eff > 1e-4 && cut.dynamic_range() <= 1e6 {
                                candidates.push((eff, cut));
                                adv_added += 1;
                            }
                        }
                    }
                }
            }

            if adv_added > 0 {
                self.stats.adv_cuts_added += (adv_added.min(budget)) as u64;
            }
        }

        if candidates.is_empty() {
            return Vec::new();
        }

        // Rank descending by Euclidean efficacy and keep diverse (low-parallelism) top `budget`.
        candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut selected: Vec<Cut> = Vec::with_capacity(budget.min(candidates.len()));
        for (_, cut) in candidates {
            if selected.len() >= budget {
                break;
            }
            let too_parallel = selected.iter().any(|s| s.parallelism(&cut) > 0.95);
            if !too_parallel {
                selected.push(cut);
            }
        }
        selected
    }

    /// Updates local and delta pseudocosts from the observed parent->child LP gain when plunging.
    fn maybe_update_parent_pseudocost(&mut self, node: &BbNode, lp_obj_min: f64) {
        if !self.config.enable_parent_pseudocost_update {
            return;
        }
        let Some(info) = self.last_branch_info else {
            return;
        };
        if node.parent_id == 0 || node.parent_id != info.parent_id || node.bound_changes.is_empty()
        {
            return;
        }
        let (col, lb, ub) = node.bound_changes[0];
        if (col as usize) != info.var {
            return;
        }
        let gain = (lp_obj_min - info.parent_lp_obj_min).max(0.0);
        let f_down = (info.lp_val - info.down_ub).clamp(0.0, 1.0);
        let f_up = (info.up_lb - info.lp_val).clamp(0.0, 1.0);
        if (ub - info.down_ub).abs() <= 1e-9 && lb <= info.down_ub {
            self.local_pscost.update_down(info.var, f_down, gain);
            self.pscost_delta.record_down(info.var, f_down, gain);
        } else if (lb - info.up_lb).abs() <= 1e-9 && ub >= info.up_lb {
            self.local_pscost.update_up(info.var, f_up, gain);
            self.pscost_delta.record_up(info.var, f_up, gain);
        }
    }
}

impl NodeEvaluator for BcNodeEvaluator {
    fn evaluate_node(&mut self, node: &BbNode, mut cutoff: f64, shared: &SharedState) -> NodeOutcome {
        self.stats.nodes_evaluated += 1;

        // Seed any initial verified incumbent from `BcRootHandoff` once before evaluating!
        self.ctx.submit_initial_incumbent_once(shared);

        // Fast check for stop / time limit.
        if shared.is_stop_requested() || shared.is_time_limit_reached() {
            return NodeOutcome::LimitReached;
        }
        let deadline = shared_deadline(shared);

        // Step 1: Sync global bound tightenings & global cuts/clauses from SharedState.
        if !self.sync_global_discoveries(shared) {
            self.cleanup_trail();
            return NodeOutcome::Infeasible;
        }

        // Refresh pruning cutoff vs sound domain-reduction cutoff:
        // - `cutoff` (`prune_cutoff`) incorporates `mip_rel_gap` / `mip_abs_gap` and is used
        //   STRICTLY for pruning (returning `NodeOutcome::Pruned`, where `BbEngine` preserves
        //   the gap-pruned dual bound).
        // - `domain_cutoff` NEVER goes below `inc_now` (or exact `strict_improve_cutoff(inc_now)`
        //   when `obj_granularity` is provably exact), so RCF, `single_obj_col` tightening,
        //   strong-branching domain reductions, and global bound publications NEVER cut off
        //   `true_opt` and NEVER overestimate `dual_bound` when `mip_rel_gap > 0`!
        cutoff = cutoff.min(shared.node_cutoff());
        let inc_now = shared.incumbent_obj();
        let mut domain_cutoff = if inc_now.is_finite() {
            match self.ctx.obj_granularity {
                Some(gran) => gran.strict_improve_cutoff(inc_now),
                None => inc_now,
            }
        } else {
            f64::INFINITY
        };
        if let Some(gran) = self.ctx.obj_granularity {
            if inc_now.is_finite() {
                cutoff = cutoff.min(gran.strict_improve_cutoff(inc_now));
            }
        }

        // One-shot global cut refutation when a strictly better incumbent tightens a
        // single-variable objective (e.g. epigraph `x0 >= 17` on `opt1217`):
        // Uses `domain_cutoff` (NEVER gap-reduced `cutoff`), so `global_dual_lb` is 100% sound!
        if self.config.enable_local_cuts && inc_now.is_finite() && domain_cutoff.is_finite() {
            if let Some((obj_col, c_min)) = self.single_obj_col {
                if self.ctx.try_claim_refutation(domain_cutoff) {
                    self.run_global_obj_refutation(obj_col, c_min, domain_cutoff, inc_now, deadline);
                }
            }
        }

        let mut node_lb_init = node.lower_bound.max(self.ctx.global_dual_lb());
        if let Some(gran) = self.ctx.obj_granularity {
            node_lb_init = gran.round_dual_bound(node_lb_init);
        }
        if cutoff.is_finite() && node_lb_init > cutoff + self.config.tolerances.opt {
            return NodeOutcome::Pruned;
        }

        // Step 2: Materialize node bounds, run ConflictEngine::propagate + 1-UIP + OrbitalFixer.
        let (used_orbital_fixing, ancestor_has_local_reductions) =
            match self.pre_lp_propagate_and_orbital_fix(node, shared) {
                Ok(flags) => flags,
                Err(()) => {
                    self.maybe_sync_pseudocosts(shared);
                    return NodeOutcome::Infeasible;
                }
            };

        // Track node-level domain reductions discovered in-place (RCF / strong branching)
        // so emitted children inherit them without creating extra B&B nodes.
        self.local_reductions_buf.clear();
        let mut used_rcf = false;

        // Fast single-variable objective bound tightening using `domain_cutoff` (NEVER gap-reduced `cutoff`!):
        // if objective is purely `c_k * x_k + offset <= domain_cutoff`, tighten `x_k` safely!
        if domain_cutoff.is_finite() {
            if let Some((obj_col, c_min)) = self.single_obj_col {
                let offset_min = self.sense.sign() * self.ctx.mip.lp.obj_offset;
                let rhs_obj = domain_cutoff - offset_min;
                let margin = 1e-6 * domain_cutoff.abs().max(1.0);
                let vt = self.ctx.mip.var_types[obj_col];
                if c_min > 0.0 {
                    let raw_ub = (rhs_obj + margin) / c_min;
                    let new_ub = if vt.is_integral() {
                        round_integral_upper(raw_ub, self.config.tolerances.int)
                    } else {
                        raw_ub
                    };
                    if new_ub < self.node_lb[obj_col] - self.config.tolerances.feas {
                        self.cleanup_trail();
                        return NodeOutcome::Pruned;
                    }
                    if new_ub < self.node_ub[obj_col] {
                        self.node_ub[obj_col] = new_ub;
                        used_rcf = true;
                        let _ = self.conflict.trail.tighten(
                            BoundLit::upper(obj_col as u32, new_ub),
                            Reason::Decision,
                        );
                        if self.config.enable_propagation && self.conflict.propagate().is_err() {
                            self.cleanup_trail();
                            return NodeOutcome::Pruned;
                        }
                        self.node_lb.copy_from_slice(self.conflict.trail.lower());
                        self.node_ub.copy_from_slice(self.conflict.trail.upper());
                    }
                } else {
                    let raw_lb = (rhs_obj + margin) / c_min;
                    let new_lb = if vt.is_integral() {
                        round_integral_lower(raw_lb, self.config.tolerances.int)
                    } else {
                        raw_lb
                    };
                    if new_lb > self.node_ub[obj_col] + self.config.tolerances.feas {
                        self.cleanup_trail();
                        return NodeOutcome::Pruned;
                    }
                    if new_lb > self.node_lb[obj_col] {
                        self.node_lb[obj_col] = new_lb;
                        used_rcf = true;
                        let _ = self.conflict.trail.tighten(
                            BoundLit::lower(obj_col as u32, new_lb),
                            Reason::Decision,
                        );
                        if self.config.enable_propagation && self.conflict.propagate().is_err() {
                            self.cleanup_trail();
                            return NodeOutcome::Pruned;
                        }
                        self.node_lb.copy_from_slice(self.conflict.trail.lower());
                        self.node_ub.copy_from_slice(self.conflict.trail.upper());
                    }
                }
            }
        }
        let mut node_lb_val = node_lb_init;
        let mut reduction_loop = 0usize;
        let is_plunge = node.parent_id != 0 && node.parent_id == self.last_node_id;
        if is_plunge {
            self.stats.plunge_hits += 1;
        }
        let mut installed_hint = false;
        let mut used_pre_solved_root = false;

        let outcome = loop {
            if shared.is_stop_requested() || shared.is_time_limit_reached() {
                break NodeOutcome::LimitReached;
            }
            cutoff = cutoff.min(shared.node_cutoff());

            // Step 3: Incremental warm-start Dual Simplex with sound cutoff
            // (reusing pre-solved root LP from `BcRootHandoff` at depth 0 without re-solving!).
            self.sync_solver_bounds();
            if !installed_hint {
                installed_hint = true;
                if !is_plunge {
                    if let Some(ref parent_basis) = node.basis {
                        self.install_warm_basis_hint(
                            parent_basis,
                            node.warm_dse_weights.as_deref().map(Vec::as_slice),
                        );
                    }
                }
            }

            let mut pre_solved_sol: Option<LpSolution> = None;
            if node.depth == 0 && reduction_loop == 0 && self.global_cuts_added == 0 {
                if let Some(pre_arc) = self.ctx.take_pre_solved_root_lp() {
                    let feas_tol = self.config.tolerances.feas;
                    let bounds_ok = pre_arc.primal.len() == self.n_cols
                        && (0..self.n_cols).all(|j| {
                            let x = pre_arc.primal[j];
                            x.is_finite()
                                && x >= self.node_lb[j] - feas_tol
                                && x <= self.node_ub[j] + feas_tol
                        });
                    if bounds_ok {
                        if let Some(ref b) = pre_arc.basis {
                            self.install_warm_basis_hint(
                                b,
                                node.warm_dse_weights.as_deref().map(Vec::as_slice),
                            );
                        }
                        pre_solved_sol = Some((*pre_arc).clone());
                        used_pre_solved_root = true;
                    }
                }
            }

            let (mut status, mut sol) = if let Some(psol) = pre_solved_sol {
                (DualStatus::Optimal, psol)
            } else {
                let orig_obj_limit = if cutoff.is_finite() {
                    Some(from_min_bound(cutoff, self.sense))
                } else {
                    None
                };
                self.solver.set_obj_limit(orig_obj_limit);
                self.solver.config_mut().max_iterations = self.config.simplex.max_iterations;
                self.solver.config_mut().enable_perturbation =
                    self.config.simplex.enable_perturbation;
                self.solver.config_mut().time_limit_s = remaining_time_s(deadline);

                self.stats.lp_solves += 1;
                let (st, s) = self.solver.solve_with_status();
                let iters = self.solver.stats().total_iters;
                self.pending_lp_iters += iters;
                self.total_lp_iters += iters;
                (st, s)
            };

            // NumericalError / IterationLimit: clean logical-basis retry before safe fallback!
            if matches!(status, DualStatus::NumericalError | DualStatus::IterationLimit) {
                let orig_obj_limit = if cutoff.is_finite() {
                    Some(from_min_bound(cutoff, self.sense))
                } else {
                    None
                };
                let (retry_st, retry_sol) =
                    self.solve_clean_numerical_retry(orig_obj_limit, deadline);
                status = retry_st;
                sol = retry_sol;
            }

            match status {
                DualStatus::DualCutoff => {
                    self.stats.lp_dual_cutoffs += 1;
                    break NodeOutcome::Pruned;
                }
                DualStatus::Infeasible => {
                    self.stats.lp_infeasible += 1;
                    if self.config.enable_conflict_analysis
                        && !used_orbital_fixing
                        && !used_rcf
                        && !ancestor_has_local_reductions
                        && !self.ctx.global_rcf_published.load(Ordering::Acquire)
                    {
                        let base_m = self.base_n_rows;
                        let ray_opt: Option<Vec<f64>> = self
                            .solver
                            .extract_farkas_ray()
                            .filter(|f| {
                                f.bound_conflict_col.is_none()
                                    && f.row_multipliers.len() >= base_m
                                    && f.row_multipliers[base_m..]
                                        .iter()
                                        .all(|&y| y.abs() <= 1e-12)
                            })
                            .map(|f| f.row_multipliers[..base_m].to_vec());
                        if let Some(ray) = ray_opt {
                            self.stats.farkas_conflicts_analyzed += 1;
                            let res = self.conflict.analyze_farkas_conflict(&ray, true);
                            self.handle_conflict_result(&res, shared, true);
                        }
                    }
                    break if used_rcf {
                        NodeOutcome::Pruned
                    } else {
                        NodeOutcome::Infeasible
                    };
                }
                DualStatus::TimeLimit => {
                    break NodeOutcome::LimitReached;
                }
                DualStatus::NumericalError | DualStatus::IterationLimit | DualStatus::Unbounded => {
                    if self.ctx.mip.is_pure_lp() {
                        break NodeOutcome::LimitReached;
                    }
                    break self.safe_branch_fallback(node, cutoff, used_rcf, deadline);
                }
                DualStatus::Optimal => {}
            }

            let mut lp_obj_min = to_min_bound(sol.obj, self.sense);
            let cur_inc = shared.incumbent_obj();
            if lp_obj_min.is_finite() {
                let mut eff_lb = match self.ctx.obj_granularity {
                    Some(gran) => gran.round_dual_bound(lp_obj_min),
                    None => lp_obj_min,
                };
                if (used_rcf || self.ctx.global_rcf_published.load(Ordering::Acquire))
                    && cur_inc.is_finite()
                {
                    eff_lb = eff_lb.min(cur_inc);
                }
                node_lb_val = node_lb_val.max(eff_lb);
            }

            // Record parent->child LP gain on the first LP solve of this node.
            if reduction_loop == 0 {
                self.maybe_update_parent_pseudocost(node, lp_obj_min);
            }

            // Bound pruning check against freshest cutoff (and refresh sound `domain_cutoff`).
            cutoff = cutoff.min(shared.node_cutoff());
            if cur_inc.is_finite() {
                domain_cutoff = domain_cutoff.min(match self.ctx.obj_granularity {
                    Some(gran) => gran.strict_improve_cutoff(cur_inc),
                    None => cur_inc,
                });
                if let Some(gran) = self.ctx.obj_granularity {
                    cutoff = cutoff.min(gran.strict_improve_cutoff(cur_inc));
                }
            }
            if cutoff.is_finite() && node_lb_val > cutoff + self.config.tolerances.opt {
                break NodeOutcome::Pruned;
            }

            // Step 4: Integrality check (verified feasible!) + Reduced-Cost Fixing.
            if let Some((clean_primal, obj_min)) = self.check_integral_solution(&sol.primal) {
                break NodeOutcome::Integral(clean_primal, obj_min);
            }

            // Reduced-cost fixing on non-basic integer variables using sound `domain_cutoff`
            // (NEVER gap-reduced `cutoff`!).
            let n_rc_fixed = self.compute_reduced_cost_fixings(&sol, lp_obj_min, domain_cutoff);
            if n_rc_fixed > 0 {
                used_rcf = true;
                self.stats.rc_fixings += n_rc_fixed as u64;
                let mut rc_conflict = false;
                let mut primal_violated = false;
                let feas_tol = self.config.tolerances.feas;
                for idx in 0..self.rc_fix_buf.len() {
                    let (col, is_upper, new_b) = self.rc_fix_buf[idx];
                    if is_upper {
                        if new_b < self.node_lb[col] - feas_tol {
                            rc_conflict = true;
                            break;
                        }
                        if new_b < self.node_ub[col] {
                            self.node_ub[col] = new_b;
                            self.local_reductions_buf
                                .push((col as u32, self.node_lb[col], new_b));
                            if sol.primal[col] > new_b + feas_tol {
                                primal_violated = true;
                            }
                            if node.depth == 0 && !used_orbital_fixing {
                                self.ctx.global_rcf_published.store(true, Ordering::Release);
                                self.ctx.orbital_invalidated.store(true, Ordering::Release);
                                if shared.publish_bound_tightening(
                                    col as u32,
                                    f64::NEG_INFINITY,
                                    new_b,
                                ) {
                                    self.stats.global_bounds_published += 1;
                                }
                            }
                            let _ = self.conflict.trail.tighten(
                                BoundLit::upper(col as u32, new_b),
                                Reason::Decision,
                            );
                        }
                    } else {
                        if new_b > self.node_ub[col] + feas_tol {
                            rc_conflict = true;
                            break;
                        }
                        if new_b > self.node_lb[col] {
                            self.node_lb[col] = new_b;
                            self.local_reductions_buf
                                .push((col as u32, new_b, self.node_ub[col]));
                            if sol.primal[col] < new_b - feas_tol {
                                primal_violated = true;
                            }
                            if node.depth == 0 && !used_orbital_fixing {
                                self.ctx.global_rcf_published.store(true, Ordering::Release);
                                self.ctx.orbital_invalidated.store(true, Ordering::Release);
                                if shared.publish_bound_tightening(
                                    col as u32,
                                    new_b,
                                    f64::INFINITY,
                                ) {
                                    self.stats.global_bounds_published += 1;
                                }
                            }
                            let _ = self.conflict.trail.tighten(
                                BoundLit::lower(col as u32, new_b),
                                Reason::Decision,
                            );
                        }
                    }
                }
                if rc_conflict {
                    break NodeOutcome::Pruned;
                }
                // Re-propagate after reduced-cost fixing!
                if self.config.enable_propagation {
                    if self.conflict.propagate().is_err() {
                        break NodeOutcome::Pruned;
                    }
                    let tl = self.conflict.trail.lower();
                    let tu = self.conflict.trail.upper();
                    for j in 0..self.n_cols {
                        if tl[j] > self.node_lb[j] + feas_tol {
                            self.node_lb[j] = tl[j];
                            self.local_reductions_buf
                                .push((j as u32, tl[j], self.node_ub[j]));
                            if sol.primal[j] < tl[j] - feas_tol {
                                primal_violated = true;
                            }
                        }
                        if tu[j] < self.node_ub[j] - feas_tol {
                            self.node_ub[j] = tu[j];
                            self.local_reductions_buf
                                .push((j as u32, self.node_lb[j], tu[j]));
                            if sol.primal[j] > tu[j] + feas_tol {
                                primal_violated = true;
                            }
                        }
                        if self.node_lb[j] > self.node_ub[j] + feas_tol {
                            rc_conflict = true;
                            break;
                        }
                    }
                    if rc_conflict {
                        break NodeOutcome::Pruned;
                    }
                }
                if primal_violated {
                    if reduction_loop < self.config.max_node_reduction_loops {
                        reduction_loop += 1;
                        self.stats.node_reduction_loops += 1;
                        continue;
                    }
                    let snap = self.solver.basis_with_weights();
                    break self.branch_after_loop_cap(
                        node,
                        shared,
                        &sol.primal,
                        lp_obj_min,
                        node_lb_val,
                        cutoff,
                        used_rcf,
                        deadline,
                        Some(Arc::new(snap.basis)),
                        Some(Arc::new(snap.weights)),
                    );
                }
            }

            // Step 5A: Fast lock / ZI rounding heuristics to catch cheap incumbents immediately.
            let run_heur = self.config.enable_node_heuristics
                && (node.depth <= self.config.heuristic_dense_depth
                    || (self.config.heuristic_node_cadence > 0
                        && self.stats.nodes_evaluated % self.config.heuristic_node_cadence == 0));
            if run_heur && !deadline_expired(deadline) {
                cutoff = cutoff.min(self.run_node_heuristics(&sol.primal, node.id, shared));
                cutoff = cutoff.min(self.run_adv_node_heuristics(
                    &sol,
                    node.depth,
                    node.id,
                    node_lb_val,
                    shared,
                    deadline,
                ));
                if let Some(gran) = self.ctx.obj_granularity {
                    let inc = shared.incumbent_obj();
                    if inc.is_finite() {
                        cutoff = cutoff.min(gran.strict_improve_cutoff(inc));
                    }
                }
                if cutoff.is_finite() && node_lb_val > cutoff + self.config.tolerances.opt {
                    break NodeOutcome::Pruned;
                }
            }

            // Step 5B: Shallow local cuts (GMI + Cover + budgeted `nm-cuts-adv`) with clean `pop_cuts`!
            // Automatically throttle expensive local cuts below depth 1 on tiny high-NPS models (`n_rows <= 60`).
            let eff_local_cut_max_depth = if self.ctx.base_orig_rows <= 60 {
                self.config.local_cut_max_depth.min(1)
            } else {
                self.config.local_cut_max_depth
            };
            let eff_local_cut_cadence = if self.ctx.base_orig_rows <= 60 {
                0
            } else {
                self.config.local_cut_node_cadence
            };
            let mut local_cuts_added = 0usize;
            let skip_dup_root_cuts = used_pre_solved_root && node.depth == 0 && reduction_loop == 0;
            let run_cuts = self.config.enable_local_cuts
                && !skip_dup_root_cuts
                && (reduction_loop == 0 || (node.depth == 0 && reduction_loop <= 2))
                && !self.ctx.mip.is_pure_lp()
                && (node.depth <= eff_local_cut_max_depth
                    || (eff_local_cut_cadence > 0
                        && self.stats.nodes_evaluated % eff_local_cut_cadence == 0));
            let pre_local_cut_snap = if run_cuts {
                Some(self.solver.basis_with_weights())
            } else {
                None
            };

            let mut cut_early_outcome: Option<NodeOutcome> = None;
            if run_cuts {
                let use_rich_cuts = node.depth == 0;
                let cur_gap = shared.current_gap();
                let run_adv_cuts = self.config.enable_adv_cuts
                    && node.depth <= self.config.adv_cut_max_depth
                    && (!shared.has_incumbent() || cur_gap > self.config.adv_cut_min_gap);
                let max_rounds = if node.depth == 0 {
                    self.config.root_cut_max_rounds
                } else {
                    self.config.local_cut_max_rounds
                };
                let mut remaining_budget = if node.depth == 0 {
                    self.config.root_cut_budget
                } else {
                    self.config.local_cut_budget
                };
                let cuts_are_local = node.depth > 0 || used_orbital_fixing || used_rcf;

                for round in 0..max_rounds {
                    if remaining_budget == 0 || shared.is_stop_requested() || deadline_expired(deadline)
                    {
                        if deadline_expired(deadline) {
                            cut_early_outcome = Some(NodeOutcome::LimitReached);
                        }
                        break;
                    }
                    let per_round_cap = if use_rich_cuts {
                        remaining_budget.min(32)
                    } else {
                        remaining_budget
                    };
                    let cuts = self.separate_node_cuts(
                        &sol,
                        cuts_are_local,
                        use_rich_cuts,
                        run_adv_cuts && round == 0,
                        per_round_cap,
                        deadline,
                    );
                    if cuts.is_empty() {
                        break;
                    }
                    remaining_budget = remaining_budget.saturating_sub(cuts.len());

                    // At root (globally valid), publish top cuts and keep permanently up to cap.
                    if !cuts_are_local {
                        let room_global = self
                            .config
                            .max_global_cuts_in_lp
                            .saturating_sub(self.global_cuts_added);
                        let n_global = cuts.len().min(room_global);
                        if n_global > 0 {
                            let added_g = self.solver.add_cuts(&cuts[..n_global]);
                            self.append_cuts_to_work_mip(&cuts[..added_g]);
                            self.global_cuts_added += added_g;
                            for c in &cuts[..added_g] {
                                if !c.is_local {
                                    self.ctx.orbital_invalidated.store(true, Ordering::Release);
                                    shared.publish_cut(c.clone());
                                    self.stats.global_cuts_published += 1;
                                }
                            }
                        }
                        if n_global < cuts.len() {
                            let added_l = self.solver.add_cuts(&cuts[n_global..]);
                            self.append_cuts_to_work_mip(&cuts[n_global..n_global + added_l]);
                            local_cuts_added += added_l;
                            self.stats.local_cuts_added += added_l as u64;
                        }
                    } else {
                        let added_l = self.solver.add_cuts(&cuts);
                        self.append_cuts_to_work_mip(&cuts[..added_l]);
                        local_cuts_added += added_l;
                        self.stats.local_cuts_added += added_l as u64;
                    }

                    // Re-solve warm LP after adding cuts.
                    cutoff = cutoff.min(shared.node_cutoff());
                    let cut_obj_limit = if cutoff.is_finite() {
                        Some(from_min_bound(cutoff, self.sense))
                    } else {
                        None
                    };
                    self.solver.set_obj_limit(cut_obj_limit);
                    self.solver.config_mut().time_limit_s = remaining_time_s(deadline);
                    self.stats.lp_solves += 1;
                    let (cut_st, cut_sol) = self.solver.solve_with_status();
                    let cut_iters = self.solver.stats().total_iters;
                    self.pending_lp_iters += cut_iters;
                    self.total_lp_iters += cut_iters;

                    match cut_st {
                        DualStatus::TimeLimit => {
                            cut_early_outcome = Some(NodeOutcome::LimitReached);
                            break;
                        }
                        DualStatus::DualCutoff => {
                            self.stats.lp_dual_cutoffs += 1;
                            cut_early_outcome = Some(NodeOutcome::Pruned);
                            break;
                        }
                        DualStatus::Infeasible => {
                            self.stats.lp_infeasible += 1;
                            cut_early_outcome = Some(if used_rcf {
                                NodeOutcome::Pruned
                            } else {
                                NodeOutcome::Infeasible
                            });
                            break;
                        }
                        DualStatus::Optimal => {
                            let prev_raw_lp = lp_obj_min;
                            let new_obj_min = to_min_bound(cut_sol.obj, self.sense);
                            let cut_inc = shared.incumbent_obj();
                            sol = cut_sol;
                            lp_obj_min = new_obj_min;
                            if new_obj_min.is_finite() {
                                let mut eff_lb = match self.ctx.obj_granularity {
                                    Some(gran) => gran.round_dual_bound(new_obj_min),
                                    None => new_obj_min,
                                };
                                if (used_rcf
                                    || self.ctx.global_rcf_published.load(Ordering::Acquire))
                                    && cut_inc.is_finite()
                                {
                                    eff_lb = eff_lb.min(cut_inc);
                                }
                                node_lb_val = node_lb_val.max(eff_lb);
                            }

                            cutoff = cutoff.min(shared.node_cutoff());
                            if cut_inc.is_finite() {
                                domain_cutoff = domain_cutoff.min(match self.ctx.obj_granularity {
                                    Some(gran) => gran.strict_improve_cutoff(cut_inc),
                                    None => cut_inc,
                                });
                                if let Some(gran) = self.ctx.obj_granularity {
                                    cutoff = cutoff.min(gran.strict_improve_cutoff(cut_inc));
                                }
                            }
                            if cutoff.is_finite()
                                && node_lb_val > cutoff + self.config.tolerances.opt
                            {
                                cut_early_outcome = Some(NodeOutcome::Pruned);
                                break;
                            }
                            if let Some((clean_primal, obj_min)) =
                                self.check_integral_solution(&sol.primal)
                            {
                                cut_early_outcome = Some(NodeOutcome::Integral(clean_primal, obj_min));
                                break;
                            }
                            if self.config.enable_node_heuristics && node.depth == 0 {
                                cutoff = cutoff
                                    .min(self.run_node_heuristics(&sol.primal, node.id, shared));
                                if let Some(gran) = self.ctx.obj_granularity {
                                    let inc = shared.incumbent_obj();
                                    if inc.is_finite() {
                                        cutoff = cutoff.min(gran.strict_improve_cutoff(inc));
                                    }
                                }
                                if cutoff.is_finite()
                                    && node_lb_val > cutoff + self.config.tolerances.opt
                                {
                                    cut_early_outcome = Some(NodeOutcome::Pruned);
                                    break;
                                }
                            }
                            let gain = new_obj_min - prev_raw_lp;
                            if gain < 1e-5 * prev_raw_lp.abs().max(1.0) {
                                break;
                            }
                        }
                        _ => {
                            // Numerical / limit glitch after local cuts: stop cutting safely.
                            break;
                        }
                    }
                }
            }

            if let Some(early) = cut_early_outcome {
                if local_cuts_added > 0 {
                    self.solver.pop_cuts(local_cuts_added);
                    self.truncate_work_mip_rows(self.solver.n_rows());
                }
                break early;
            }

            // Root fast diving + FP portfolio when solving directly without `nm-root`
            // (skipped whenever `BcRootHandoff` supplied a pre-solved root LP, since `nm-root`
            // has already executed its configured root diving/FP2/adv-heuristics suite!).
            if self.config.enable_node_heuristics
                && node.depth == 0
                && !self.root_diving_done
                && !used_pre_solved_root
                && !shared.is_stop_requested()
                && !deadline_expired(deadline)
            {
                self.root_diving_done = true;
                let dive_cap = Instant::now() + Duration::from_millis(250);
                let dive_deadline = Some(match deadline {
                    Some(dl) => dl.min(dive_cap),
                    None => dive_cap,
                });
                let mut dive_cfg = DivingConfig::default();
                dive_cfg.tol = self.config.tolerances;
                dive_cfg.max_lp_solves = 64;
                dive_cfg.lp_iter_limit = 200;
                dive_cfg.max_backtracks = 3;

                let mut dive_oracle = WorkerDiveOracle {
                    base_lp: &self.ctx.mip.lp,
                    tol: self.config.tolerances,
                    scratch: &mut self.dive_scratch,
                    deadline: dive_deadline,
                    iters: 0,
                };
                let strats = if shared.has_incumbent() {
                    &[DiveStrategy::Objective][..]
                } else {
                    &[
                        DiveStrategy::Objective,
                        DiveStrategy::Coefficient,
                        DiveStrategy::Fractional,
                    ][..]
                };
                for &strat in strats {
                    if shared.is_stop_requested() || deadline_expired(dive_deadline) {
                        break;
                    }
                    dive_cfg.strategy = strat;
                    if let Some(dres) = run_diving(
                        &self.ctx.mip,
                        &sol.primal,
                        None,
                        Some(&sol.primal),
                        None,
                        &mut dive_oracle,
                        &dive_cfg,
                    ) {
                        let obj_min = to_min_bound(dres.obj, self.sense);
                        if shared.submit_incumbent(dres.primal, obj_min, node.id, self.worker_id) {
                            self.stats.heuristic_incumbents += 1;
                        }
                        cutoff = cutoff.min(shared.node_cutoff());
                        if let Some(gran) = self.ctx.obj_granularity {
                            let inc = shared.incumbent_obj();
                            if inc.is_finite() {
                                cutoff = cutoff.min(gran.strict_improve_cutoff(inc));
                            }
                        }
                        if cutoff.is_finite() && node_lb_val > cutoff + self.config.tolerances.opt {
                            break;
                        }
                    }
                }
                if !shared.has_incumbent()
                    && !shared.is_stop_requested()
                    && !deadline_expired(dive_deadline)
                {
                    let mut fp_cfg = FeasPumpConfig::default();
                    fp_cfg.tol = self.config.tolerances;
                    fp_cfg.max_iters = 20;
                    fp_cfg.lp_iter_limit = 200;
                    if let Some(fpres) =
                        feasibility_pump(&self.ctx.mip, &sol.primal, &mut dive_oracle, &fp_cfg)
                    {
                        let obj_min = to_min_bound(fpres.obj, self.sense);
                        if shared.submit_incumbent(fpres.primal, obj_min, node.id, self.worker_id) {
                            self.stats.heuristic_incumbents += 1;
                        }
                        cutoff = cutoff.min(shared.node_cutoff());
                        if let Some(gran) = self.ctx.obj_granularity {
                            let inc = shared.incumbent_obj();
                            if inc.is_finite() {
                                cutoff = cutoff.min(gran.strict_improve_cutoff(inc));
                            }
                        }
                    }
                }
                self.pending_lp_iters += dive_oracle.iters;
                self.total_lp_iters += dive_oracle.iters;

                if cutoff.is_finite() && node_lb_val > cutoff + self.config.tolerances.opt {
                    if local_cuts_added > 0 {
                        self.solver.pop_cuts(local_cuts_added);
                        self.truncate_work_mip_rows(self.solver.n_rows());
                    }
                    break NodeOutcome::Pruned;
                }
                // If root diving discovered an incumbent on a single-objective-var MIP,
                // tighten the objective variable using sound `domain_cutoff` and loop once!
                let dive_inc = shared.incumbent_obj();
                if dive_inc.is_finite() {
                    domain_cutoff = domain_cutoff.min(match self.ctx.obj_granularity {
                        Some(gran) => gran.strict_improve_cutoff(dive_inc),
                        None => dive_inc,
                    });
                }
                if domain_cutoff.is_finite()
                    && self.single_obj_col.is_some()
                    && reduction_loop < self.config.max_node_reduction_loops
                {
                    if let Some((obj_col, c_min)) = self.single_obj_col {
                        let offset_min = self.sense.sign() * self.ctx.mip.lp.obj_offset;
                        let rhs_obj = domain_cutoff - offset_min;
                        let margin = 1e-6 * domain_cutoff.abs().max(1.0);
                        let vt = self.ctx.mip.var_types[obj_col];
                        let mut tightened = false;
                        if c_min > 0.0 {
                            let raw_ub = (rhs_obj + margin) / c_min;
                            let new_ub = if vt.is_integral() {
                                round_integral_upper(raw_ub, self.config.tolerances.int)
                            } else {
                                raw_ub
                            };
                            if new_ub < self.node_ub[obj_col] - self.config.tolerances.feas {
                                self.node_ub[obj_col] = new_ub;
                                used_rcf = true;
                                tightened = true;
                            }
                        } else {
                            let raw_lb = (rhs_obj + margin) / c_min;
                            let new_lb = if vt.is_integral() {
                                round_integral_lower(raw_lb, self.config.tolerances.int)
                            } else {
                                raw_lb
                            };
                            if new_lb > self.node_lb[obj_col] + self.config.tolerances.feas {
                                self.node_lb[obj_col] = new_lb;
                                used_rcf = true;
                                tightened = true;
                            }
                        }
                        if tightened {
                            if local_cuts_added > 0 {
                                self.solver.pop_cuts(local_cuts_added);
                                self.truncate_work_mip_rows(self.solver.n_rows());
                            }
                            reduction_loop += 1;
                            self.stats.node_reduction_loops += 1;
                            continue;
                        }
                    }
                }
            }

            // Periodic live node-batch callback hook (e.g., `nm-lns-bridge` injecting improved
            // incumbents live during B&B; only one worker fires per global batch!).
            if let Some(hook) = self.ctx.node_hook.clone() {
                let global_nodes = shared.nodes_evaluated();
                let cur_gap_hook = if shared.has_incumbent() {
                    shared.current_gap()
                } else {
                    f64::INFINITY
                };
                if self
                    .ctx
                    .try_claim_hook_batch(global_nodes, shared.has_incumbent(), cur_gap_hook)
                {
                    self.flush_telemetry();
                    let inc_min = shared.incumbent_obj();
                    let dual_min = shared.global_dual_bound().max(self.ctx.global_dual_lb());
                    let hctx = BcHookContext {
                        worker_id: self.worker_id,
                        nodes_evaluated: global_nodes,
                        elapsed_s: shared.elapsed().as_secs_f64(),
                        incumbent_obj: inc_min
                            .is_finite()
                            .then(|| from_min_bound(inc_min, self.sense)),
                        dual_bound: if dual_min.is_finite() {
                            from_min_bound(dual_min, self.sense)
                        } else {
                            match self.sense {
                                Sense::Min => f64::NEG_INFINITY,
                                Sense::Max => f64::INFINITY,
                            }
                        },
                        gap: shared.current_gap(),
                        current_lp_primal: &sol.primal,
                        node_depth: node.depth,
                        telemetry: self.ctx.telemetry_snapshot(),
                    };
                    if let Some((cand_primal, _cand_obj)) = hook.on_node_batch(&hctx) {
                        if let Some((clean, verified_orig_obj)) = polish_and_verify(
                            &self.ctx.verify_mip,
                            &cand_primal,
                            &self.config.tolerances,
                        ) {
                            let obj_min = to_min_bound(verified_orig_obj, self.sense);
                            if shared.submit_incumbent(clean, obj_min, node.id, self.worker_id) {
                                self.stats.hook_incumbents += 1;
                            }
                            cutoff = cutoff.min(shared.node_cutoff());
                            let inc = shared.incumbent_obj();
                            if inc.is_finite() {
                                domain_cutoff = domain_cutoff.min(match self.ctx.obj_granularity {
                                    Some(gran) => gran.strict_improve_cutoff(inc),
                                    None => inc,
                                });
                                if let Some(gran) = self.ctx.obj_granularity {
                                    cutoff = cutoff.min(gran.strict_improve_cutoff(inc));
                                }
                            }
                            if cutoff.is_finite()
                                && node_lb_val > cutoff + self.config.tolerances.opt
                            {
                                if local_cuts_added > 0 {
                                    self.solver.pop_cuts(local_cuts_added);
                                    self.truncate_work_mip_rows(self.solver.n_rows());
                                }
                                break NodeOutcome::Pruned;
                            }
                        }
                    }
                }
            }

            // Ensure solver bounds reflect any RCF updates before strong branching.
            if shared.is_stop_requested() || deadline_expired(deadline) {
                if local_cuts_added > 0 {
                    self.solver.pop_cuts(local_cuts_added);
                    self.truncate_work_mip_rows(self.solver.n_rows());
                }
                break NodeOutcome::LimitReached;
            }
            self.sync_solver_bounds();

            // Refresh `domain_cutoff` before strong branching so SB domain reductions
            // NEVER use gap-reduced `cutoff` below `incumbent_obj`!
            let sb_inc = shared.incumbent_obj();
            if sb_inc.is_finite() {
                domain_cutoff = domain_cutoff.min(match self.ctx.obj_granularity {
                    Some(gran) => gran.strict_improve_cutoff(sb_inc),
                    None => sb_inc,
                });
            }

            // Step 6: Reliability Pseudocost + Strong Branching!
            let sb_parent_snap = self.solver.basis_with_weights();
            let mut step_delta =
                PseudocostDelta::with_min_frac(self.config.pseudocost.min_frac_for_update);
            let branch_decision = {
                let ctx_b = BranchContext {
                    var_types: &self.ctx.mip.var_types,
                    lower: &self.node_lb,
                    upper: &self.node_ub,
                    lp_primal: &sol.primal,
                    depth: node.depth,
                    total_lp_iters: self.total_lp_iters,
                    total_sb_iters: self.total_sb_iters,
                    tol: self.config.tolerances,
                    cloud_points: &[],
                };
                let mut oracle = DualStrongBranchOracle::new(
                    &mut self.solver,
                    &self.node_lb,
                    &self.node_ub,
                    self.sense,
                    sol.obj,
                    domain_cutoff,
                    self.config.tolerances,
                    &sb_parent_snap.basis,
                )
                .with_parent_weights(&sb_parent_snap.weights)
                .with_deadline(deadline);
                let dec = self.branching.select_branch_with_delta(
                    &ctx_b,
                    &self.local_pscost,
                    &mut step_delta,
                    &mut oracle,
                );
                self.stats.sb_probes += oracle.probes_executed;
                self.stats.sb_lp_iters += oracle.probe_lp_iters;
                self.total_sb_iters += oracle.probe_lp_iters;
                self.pending_lp_iters += oracle.probe_lp_iters;
                self.total_lp_iters += oracle.probe_lp_iters;
                oracle.finish();
                dec
            };

            if !step_delta.is_empty() {
                self.local_pscost.merge_delta(&step_delta);
                self.pscost_delta.merge_from(&step_delta);
            }

            // Always pop temporary local cuts cleanly BEFORE exiting or looping!
            let (child_basis_arc, child_weights_arc) = if local_cuts_added > 0 {
                self.solver.pop_cuts(local_cuts_added);
                self.truncate_work_mip_rows(self.solver.n_rows());
                if let Some(pre_snap) = pre_local_cut_snap {
                    (Some(Arc::new(pre_snap.basis)), Some(Arc::new(pre_snap.weights)))
                } else {
                    (None, None)
                }
            } else {
                (
                    Some(Arc::new(sb_parent_snap.basis)),
                    Some(Arc::new(sb_parent_snap.weights)),
                )
            };

            match branch_decision {
                BranchDecision::AllIntegral => {
                    if let Some((clean_primal, obj_min)) =
                        self.check_integral_solution(&sol.primal)
                    {
                        break NodeOutcome::Integral(clean_primal, obj_min);
                    }
                    break self.safe_branch_fallback(node, cutoff, used_rcf, deadline);
                }
                BranchDecision::Prune => {
                    break NodeOutcome::Pruned;
                }
                BranchDecision::DomainReductions(reductions) => {
                    if domain_cutoff.is_finite() {
                        used_rcf = true;
                    }
                    let mut conflict_found = false;
                    let feas_tol = self.config.tolerances.feas;
                    for bc in &reductions {
                        let c = bc.var_index();
                        bc.apply(&mut self.node_lb, &mut self.node_ub);
                        self.local_reductions_buf
                            .push((bc.var, self.node_lb[c], self.node_ub[c]));
                        if self.node_lb[c] > self.node_ub[c] + feas_tol {
                            conflict_found = true;
                            break;
                        }
                        if node.depth == 0 && !used_orbital_fixing {
                            if domain_cutoff.is_finite() {
                                self.ctx.global_rcf_published.store(true, Ordering::Release);
                            }
                            self.ctx.orbital_invalidated.store(true, Ordering::Release);
                            let (lb_pub, ub_pub) = if bc.is_upper {
                                (f64::NEG_INFINITY, bc.new_bound)
                            } else {
                                (bc.new_bound, f64::INFINITY)
                            };
                            if shared.publish_bound_tightening(bc.var, lb_pub, ub_pub) {
                                self.stats.global_bounds_published += 1;
                            }
                        }
                        let lit = if bc.is_upper {
                            BoundLit::upper(bc.var, bc.new_bound)
                        } else {
                            BoundLit::lower(bc.var, bc.new_bound)
                        };
                        if matches!(
                            self.conflict.trail.tighten(lit, Reason::Decision),
                            TightenStatus::Conflict { .. }
                        ) {
                            conflict_found = true;
                            break;
                        }
                    }
                    if conflict_found {
                        break NodeOutcome::Pruned;
                    }

                    // Propagate strong-branching domain reductions!
                    if self.config.enable_propagation {
                        if self.conflict.propagate().is_err() {
                            break NodeOutcome::Pruned;
                        }
                        let tl = self.conflict.trail.lower();
                        let tu = self.conflict.trail.upper();
                        for j in 0..self.n_cols {
                            if tl[j] > self.node_lb[j] + feas_tol {
                                self.node_lb[j] = tl[j];
                                self.local_reductions_buf
                                    .push((j as u32, tl[j], self.node_ub[j]));
                            }
                            if tu[j] < self.node_ub[j] - feas_tol {
                                self.node_ub[j] = tu[j];
                                self.local_reductions_buf
                                    .push((j as u32, self.node_lb[j], tu[j]));
                            }
                            if self.node_lb[j] > self.node_ub[j] + feas_tol {
                                conflict_found = true;
                                break;
                            }
                        }
                        if conflict_found {
                            break NodeOutcome::Pruned;
                        }
                    }

                    if reduction_loop < self.config.max_node_reduction_loops {
                        reduction_loop += 1;
                        self.stats.node_reduction_loops += 1;
                        continue;
                    }

                    // Hit loop cap with newly tightened `node_lb`/`node_ub`: never pass stale
                    // `sol.primal` directly to `select_branch` (which returns `Prune` whenever
                    // `lp_primal[j]` lies outside the tightened bounds).
                    break self.branch_after_loop_cap(
                        node,
                        shared,
                        &sol.primal,
                        lp_obj_min,
                        node_lb_val,
                        cutoff,
                        used_rcf,
                        deadline,
                        child_basis_arc,
                        child_weights_arc,
                    );
                }
                BranchDecision::Branch(choice) => {
                    break self.emit_children(
                        node,
                        &sol.primal,
                        lp_obj_min,
                        node_lb_val,
                        choice,
                        child_basis_arc,
                        child_weights_arc,
                    );
                }
            }
        };

        self.cleanup_trail();
        self.maybe_sync_pseudocosts(shared);
        outcome
    }

    fn take_lp_iters(&mut self) -> u64 {
        let iters = self.pending_lp_iters;
        self.pending_lp_iters = 0;
        iters
    }
}

impl BcNodeEvaluator {
    /// Runs a single, globally valid cut-refutation pass on `base_mip + {c_k * x_k <= cutoff_test}`
    /// (zero local branching bounds, zero orbital fixings).
    ///
    /// Proof of soundness: every feasible solution `x` of `mip` either satisfies
    /// `obj_min(x) > cutoff_test` (hence `obj_min(x) >= inc_min`) or satisfies
    /// `c_k * x_k + offset <= cutoff_test` (hence `obj_min(x) >= lp_bound_under_cuts`).
    /// Therefore `min(inc_min, lp_bound_under_cuts)` is a 100% globally valid lower bound
    /// (and `Infeasible`/`DualCutoff` proves `global_dual_lb >= inc_min`!).
    fn run_global_obj_refutation(
        &mut self,
        obj_col: usize,
        c_min: f64,
        cutoff_test: f64,
        inc_min: f64,
        deadline: Option<Instant>,
    ) {
        if deadline_expired(deadline) {
            return;
        }
        let mut ref_mip = (*self.ctx.mip).clone();
        ref_mip.lp.ensure_csr();
        // Intersect with worker's known global bounds (never local bounds!).
        for j in 0..self.n_cols {
            if self.global_lb[j] > ref_mip.lp.lower[j] {
                ref_mip.lp.lower[j] = self.global_lb[j];
            }
            if self.global_ub[j] < ref_mip.lp.upper[j] {
                ref_mip.lp.upper[j] = self.global_ub[j];
            }
        }

        // Determine the exact lower bound proven if `obj_min <= cutoff_test` is refuted:
        // - If `cutoff_test >= strict_improve_cutoff(inc_min)`, refutation proves no strictly
        //   improving solution exists, so `proved_lb = inc_min`.
        // - Otherwise (e.g. `mip_rel_gap > 0` lowered `cutoff_test` below `strict_improve_cutoff`),
        //   refutation only proves `obj_min >= cutoff_test`, so we NEVER overestimate `dual_bound`!
        let proved_lb = match self.ctx.obj_granularity {
            Some(gran) if cutoff_test >= gran.strict_improve_cutoff(inc_min) - 1e-9 => inc_min,
            _ => cutoff_test.min(inc_min),
        };

        let offset_min = self.sense.sign() * ref_mip.lp.obj_offset;
        let rhs_obj = cutoff_test - offset_min;
        let margin = 1e-6 * cutoff_test.abs().max(1.0);
        let vt = ref_mip.var_types[obj_col];
        if c_min > 0.0 {
            let raw_ub = (rhs_obj + margin) / c_min;
            let new_ub = if vt.is_integral() {
                round_integral_upper(raw_ub, self.config.tolerances.int)
            } else {
                raw_ub
            };
            if new_ub < ref_mip.lp.lower[obj_col] - self.config.tolerances.feas {
                self.ctx.raise_global_dual_lb(proved_lb);
                return;
            }
            ref_mip.lp.upper[obj_col] = ref_mip.lp.upper[obj_col].min(new_ub);
        } else {
            let raw_lb = (rhs_obj + margin) / c_min;
            let new_lb = if vt.is_integral() {
                round_integral_lower(raw_lb, self.config.tolerances.int)
            } else {
                raw_lb
            };
            if new_lb > ref_mip.lp.upper[obj_col] + self.config.tolerances.feas {
                self.ctx.raise_global_dual_lb(proved_lb);
                return;
            }
            ref_mip.lp.lower[obj_col] = ref_mip.lp.lower[obj_col].max(new_lb);
        }

        let mut cfg = DualSimplexConfig::default();
        cfg.tol = self.config.tolerances;
        cfg.obj_limit = Some(from_min_bound(cutoff_test, self.sense));
        cfg.time_limit_s = remaining_time_s(deadline);
        cfg.max_iterations = 2_000;
        let Ok(mut ref_solver) = DualSimplexSolver::new(&ref_mip.lp, cfg) else {
            return;
        };

        let base_ref_mip = ref_mip.clone();
        let mut gmi = GmiGenerator::new(self.config.gmi);

        for _round in 0..6 {
            if deadline_expired(deadline) {
                return;
            }
            ref_solver.config_mut().time_limit_s = remaining_time_s(deadline);
            let (st, sol) = ref_solver.solve_with_status();
            let iters = ref_solver.stats().total_iters;
            self.pending_lp_iters += iters;
            self.total_lp_iters += iters;

            match st {
                DualStatus::Infeasible | DualStatus::DualCutoff => {
                    self.ctx.raise_global_dual_lb(proved_lb);
                    return;
                }
                DualStatus::Optimal => {
                    let mut lb_min = to_min_bound(sol.obj, self.sense);
                    if let Some(gran) = self.ctx.obj_granularity {
                        lb_min = gran.round_dual_bound(lb_min);
                    }
                    if lb_min.is_finite() {
                        self.ctx.raise_global_dual_lb(lb_min.min(proved_lb));
                        if lb_min > cutoff_test + self.config.tolerances.opt {
                            self.ctx.raise_global_dual_lb(proved_lb);
                            return;
                        }
                    }

                    // Separate Cover + MIR + Zero-Half + GMI on `ref_mip`.
                    let mut cuts: Vec<Cut> = Vec::new();
                    cuts.extend(separate_cover_cuts_with_bounds(
                        &base_ref_mip,
                        &sol.primal,
                        &base_ref_mip.lp.lower,
                        &base_ref_mip.lp.upper,
                        true,
                        &nm_cuts_comb::CoverConfig::default(),
                    ));
                    let dual_slice = if sol.dual.len() >= self.base_n_rows {
                        Some(&sol.dual[..self.base_n_rows])
                    } else {
                        None
                    };
                    cuts.extend(generate_mir_cuts(
                        &base_ref_mip,
                        &sol.primal,
                        dual_slice,
                        MirConfig::default(),
                    ));
                    cuts.extend(separate_zero_half_cuts_with_bounds(
                        &base_ref_mip,
                        &sol.primal,
                        &base_ref_mip.lp.lower,
                        &base_ref_mip.lp.upper,
                        true,
                        &ZeroHalfConfig::default(),
                    ));
                    if let Some(ref basis) = sol.basis {
                        if basis.row_status.len() == ref_mip.n_rows() {
                            let mut trows = Vec::new();
                            for j in 0..self.n_cols {
                                if ref_mip.var_types[j].is_integral()
                                    && basis.col_status[j] == BasisStatus::Basic
                                {
                                    let x = sol.primal[j];
                                    let f = x - x.floor();
                                    if f.min(1.0 - f) >= 0.01 {
                                        if let Some(tr) = ref_solver.extract_tableau_row_for_col(j) {
                                            trows.push(GmiTableauRow::new(
                                                tr.basic_var,
                                                tr.basic_val,
                                                tr.nonbasic_vars,
                                                tr.nonbasic_coeffs,
                                            ));
                                        }
                                    }
                                }
                            }
                            cuts.extend(gmi.generate_from_tableau(
                                &ref_mip,
                                &sol.primal,
                                basis,
                                &trows,
                            ));
                        }
                    }

                    cuts.retain(|c| {
                        let e = c.efficacy(&sol.primal);
                        e.is_finite() && e > 1e-4
                    });
                    cuts.sort_unstable_by(|a, b| {
                        b.efficacy(&sol.primal).total_cmp(&a.efficacy(&sol.primal))
                    });
                    cuts.truncate(32);
                    if cuts.is_empty() {
                        return;
                    }

                    ref_solver.add_cuts(&cuts);
                    let csr = ref_mip
                        .lp
                        .csr
                        .get_or_insert_with(|| ref_mip.lp.csc.to_csr());
                    let n = self.n_cols;
                    for c in &cuts {
                        let mut pairs: Vec<(u32, f64)> = c
                            .indices
                            .iter()
                            .zip(c.coeffs.iter())
                            .filter(|&(&idx, &val)| (idx as usize) < n && val != 0.0 && val.is_finite())
                            .map(|(&idx, &val)| (idx, val))
                            .collect();
                        pairs.sort_unstable_by_key(|&(idx, _)| idx);
                        let mut k = 0;
                        while k < pairs.len() {
                            let idx = pairs[k].0;
                            let mut sum = pairs[k].1;
                            k += 1;
                            while k < pairs.len() && pairs[k].0 == idx {
                                sum += pairs[k].1;
                                k += 1;
                            }
                            if sum.abs() > 1e-15 {
                                csr.col_idx.push(idx);
                                csr.values.push(sum);
                            }
                        }
                        csr.row_ptr.push(csr.col_idx.len());
                        csr.n_rows += 1;
                        ref_mip.lp.csc.n_rows += 1;
                        ref_mip.lp.row_sense.push(c.sense);
                        ref_mip.lp.rhs.push(c.rhs);
                        ref_mip.lp.range_val.push(0.0);
                    }
                }
                _ => return,
            }
        }
    }

    /// Sound branching exit when in-place domain reductions hit `max_node_reduction_loops`
    /// without re-solving the node LP.
    ///
    /// Because `self.node_lb`/`self.node_ub` were tightened after `stale_primal` was computed,
    /// passing `stale_primal` raw into `BranchingEngine::select_branch` can trigger a false
    /// `BranchDecision::Prune` when a newly reduced bound cuts off `stale_primal[j]`. Instead,
    /// verify domain non-emptiness explicitly, clamp `stale_primal` into `[node_lb, node_ub]`
    /// for pure-pseudocost variable selection (`NoopOracle`), and fall back to
    /// [`Self::safe_branch_fallback`] on any non-branch outcome (never pruning on stale primal).
    #[allow(clippy::too_many_arguments)]
    fn branch_after_loop_cap(
        &mut self,
        node: &BbNode,
        shared: &SharedState,
        stale_primal: &[f64],
        lp_obj_min: f64,
        node_lb_val: f64,
        cutoff: f64,
        used_rcf: bool,
        deadline: Option<Instant>,
        parent_basis: Option<Arc<Basis>>,
        parent_weights: Option<Arc<Vec<f64>>>,
    ) -> NodeOutcome {
        let feas_tol = self.config.tolerances.feas;
        let mut clamped_primal = Vec::with_capacity(self.n_cols);
        for j in 0..self.n_cols {
            let lb = self.node_lb[j];
            let ub = self.node_ub[j];
            if lb.is_nan() || ub.is_nan() || lb > ub + feas_tol {
                return NodeOutcome::Pruned;
            }
            let vt = self.ctx.mip.var_types[j];
            if vt.is_integral() {
                let mut l_eff = lb;
                let mut u_eff = ub;
                if vt == VarType::Binary {
                    l_eff = l_eff.max(0.0);
                    u_eff = u_eff.min(1.0);
                }
                let l_int = if l_eff.is_finite() {
                    (l_eff - feas_tol).ceil()
                } else {
                    l_eff
                };
                let u_int = if u_eff.is_finite() {
                    (u_eff + feas_tol).floor()
                } else {
                    u_eff
                };
                if l_int > u_int {
                    return NodeOutcome::Pruned;
                }
            }
            let x = stale_primal.get(j).copied().unwrap_or(0.0);
            let clamped = if lb > ub {
                0.5 * (lb + ub)
            } else if x.is_finite() {
                x.clamp(lb, ub)
            } else if lb.is_finite() {
                lb
            } else if ub.is_finite() {
                ub
            } else {
                0.0
            };
            clamped_primal.push(clamped);
        }

        let ctx_b = BranchContext {
            var_types: &self.ctx.mip.var_types,
            lower: &self.node_lb,
            upper: &self.node_ub,
            lp_primal: &clamped_primal,
            depth: node.depth,
            total_lp_iters: self.total_lp_iters,
            total_sb_iters: self.total_sb_iters,
            tol: self.config.tolerances,
            cloud_points: &[],
        };
        let mut noop = NoopOracle;
        match self
            .branching
            .select_branch(&ctx_b, &mut self.local_pscost, &mut noop)
        {
            BranchDecision::Branch(choice) => self.emit_children(
                node,
                &clamped_primal,
                lp_obj_min,
                node_lb_val,
                choice,
                parent_basis,
                parent_weights,
            ),
            BranchDecision::AllIntegral => {
                if let Some((clean_primal, obj_min)) =
                    self.check_integral_solution(&clamped_primal)
                {
                    let opt_tol = self.config.tolerances.opt * (1.0 + obj_min.abs());
                    if lp_obj_min.is_finite() && obj_min <= lp_obj_min + opt_tol {
                        return NodeOutcome::Integral(clean_primal, obj_min);
                    }
                    // `clamped_primal` is feasible but NOT proven LP-optimal for this node:
                    // record it as an incumbent without fathoming the subtree!
                    shared.submit_incumbent(clean_primal, obj_min, node.id, self.worker_id);
                }
                let eff_cutoff = cutoff.min(shared.node_cutoff());
                self.safe_branch_fallback(node, eff_cutoff, used_rcf, deadline)
            }
            BranchDecision::Prune | BranchDecision::DomainReductions(_) => {
                self.safe_branch_fallback(node, cutoff, used_rcf, deadline)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_children(
        &mut self,
        node: &BbNode,
        lp_primal: &[f64],
        lp_obj_min: f64,
        node_lb_val: f64,
        choice: nm_branching::BranchChoice,
        parent_basis: Option<Arc<Basis>>,
        parent_weights: Option<Arc<Vec<f64>>>,
    ) -> NodeOutcome {
        let base_est = compute_node_estimate(
            node_lb_val,
            &self.ctx.mip.var_types,
            lp_primal,
            &self.local_pscost,
            &self.config.tolerances,
        );
        let (pred_d, pred_u) = self.local_pscost.predict_gains(choice.var, choice.lp_val);
        let rest_est = (base_est - pred_d.min(pred_u)).max(node_lb_val);
        let down_est = (rest_est + choice.down_est_gain).max(node_lb_val);
        let up_est = (rest_est + choice.up_est_gain).max(node_lb_val);

        // Share parent delta across both children; attach local reductions onto each child
        // AFTER `bound_changes[0]` so `slice[0]` is ALWAYS the exact branching decision!
        let shared_delta: Option<Arc<NodeDelta>> = node.into_shared_delta();

        let mut down_changes = Vec::with_capacity(1 + self.local_reductions_buf.len());
        down_changes.push((choice.var as u32, self.node_lb[choice.var], choice.down_ub));
        if !self.local_reductions_buf.is_empty() {
            down_changes.extend_from_slice(&self.local_reductions_buf);
        }

        let mut up_changes = Vec::with_capacity(1 + self.local_reductions_buf.len());
        up_changes.push((choice.var as u32, choice.up_lb, self.node_ub[choice.var]));
        if !self.local_reductions_buf.is_empty() {
            up_changes.extend_from_slice(&self.local_reductions_buf);
        }

        let c_down = node.child_from_shared_delta_with_weights(
            shared_delta.clone(),
            down_changes,
            node_lb_val,
            down_est,
            parent_basis.clone(),
            parent_weights.clone(),
        );
        let c_up = node.child_from_shared_delta_with_weights(
            shared_delta,
            up_changes,
            node_lb_val,
            up_est,
            parent_basis,
            parent_weights,
        );

        self.last_node_id = node.id;
        self.last_branch_info = Some(LastBranchInfo {
            parent_id: node.id,
            var: choice.var,
            lp_val: choice.lp_val,
            down_ub: choice.down_ub,
            up_lb: choice.up_lb,
            parent_lp_obj_min: lp_obj_min,
        });

        let children = match choice.preferred_dir {
            BranchDir::Down => vec![c_down, c_up],
            BranchDir::Up => vec![c_up, c_down],
        };
        NodeOutcome::Branch(children, node_lb_val)
    }
}

/// Converts a pure-binary `CutKind::Conflict` cut (`sum_{x_j<=0} x_j - sum_{x_j>=1} x_j <= n_neg - 1`)
/// back into a `Vec<BoundLit>` clause for 2WL propagation in `ConflictEngine`.
fn cut_to_binary_clause(cut: &Cut, var_types: &[VarType]) -> Option<Vec<BoundLit>> {
    if cut.sense != RowSense::Le || cut.indices.is_empty() {
        return None;
    }
    let mut lits = Vec::with_capacity(cut.indices.len());
    let mut n_neg = 0usize;
    for (&idx, &coeff) in cut.indices.iter().zip(cut.coeffs.iter()) {
        let v = idx as usize;
        if v >= var_types.len() || var_types[v] != VarType::Binary {
            return None;
        }
        if (coeff - 1.0).abs() <= 1e-9 {
            lits.push(BoundLit::bin_zero(idx));
            n_neg += 1;
        } else if (coeff + 1.0).abs() <= 1e-9 {
            lits.push(BoundLit::bin_one(idx));
        } else {
            return None;
        }
    }
    if (cut.rhs - ((n_neg as f64) - 1.0)).abs() > 1e-7 {
        return None;
    }
    Some(lits)
}

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[inline]
fn lcm_u64(a: u64, b: u64) -> u64 {
    if a == 0 || b == 0 {
        0
    } else {
        (a / gcd_u64(a, b)).saturating_mul(b)
    }
}

/// Detects provable objective granularity `(offset_min, step)` in minimization space:
/// 1. Direct all-integral objective with exact integer coefficients (`step = gcd(|c_j|)`).
/// 2. Single continuous optimizing epigraph variable `z` bounded ONLY on its optimizing side
///    by exact linear combinations of integral variables and equality-defined scaled integers
///    `q_y * y = sum int_vars` (e.g. `b-ball`'s `2 * x_k = sum y_{k,j}` -> `step = 0.5`,
///    `opt1217`'s `x0 <= sum int_vars` -> `step = 1.0`).
pub(crate) fn compute_objective_granularity(
    mip: &MipProblem,
    base_n_rows: usize,
) -> Option<ObjGranularity> {
    let n = mip.n_cols();
    if n == 0 || mip.is_pure_lp() {
        return None;
    }
    let scan_rows = base_n_rows.min(mip.n_rows());
    let sense_sign = mip.lp.sense.sign();
    let offset_min = sense_sign * mip.lp.obj_offset;
    // Bit-exact integer predicate: zero tolerance so tiny non-zero coefficients like `5e-13`
    // or `1.0 + 5e-12` on huge variables can NEVER cause dual-bound overshoot!
    let is_exact_int = |v: f64| -> bool { v.is_finite() && v.abs() <= 1e9 && v.fract() == 0.0 };

    // Case 1: All nonzero objective coefficients belong to integral variables with exact integer coeffs.
    let mut nz_cols: Vec<(usize, f64)> = Vec::new();
    let mut all_int_obj = true;
    let mut g_obj: u64 = 0;
    for j in 0..n {
        let c = sense_sign * mip.lp.obj[j];
        if c == 0.0 {
            continue;
        }
        nz_cols.push((j, c));
        if mip.var_types[j].is_integral() && is_exact_int(c) {
            let mag = (c as i64).unsigned_abs();
            g_obj = if g_obj == 0 { mag } else { gcd_u64(g_obj, mag) };
        } else {
            all_int_obj = false;
        }
    }
    if nz_cols.is_empty() {
        return None;
    }
    if all_int_obj && g_obj >= 1 {
        return Some(ObjGranularity {
            offset_min,
            step: g_obj as f64,
        });
    }

    // Case 2: Single continuous optimizing epigraph variable `z`.
    if nz_cols.len() != 1 || scan_rows == 0 {
        return None;
    }
    let (z, c_min) = nz_cols[0];
    if mip.var_types[z] != VarType::Continuous || !is_exact_int(c_min) {
        return None;
    }
    let Some(csr) = mip.lp.csr() else {
        return None;
    };

    // Pass A: compute exact denominator `denom[j]` for every variable `j` such that
    // `denom[j] * x_j` is guaranteed to be an exact integer (`0` = unknown continuous).
    let mut denom = vec![0u64; n];
    for j in 0..n {
        if mip.var_types[j].is_integral() {
            denom[j] = 1;
        }
    }
    // Detect equality-defined scaled integers strictly on base formulation rows `0..scan_rows`:
    // `q_y * y + sum_{k integral} a_k x_k == b`.
    for i in 0..scan_rows {
        let (r_lo, r_hi) = mip.lp.row_bounds(i);
        if !r_lo.is_finite() || !r_hi.is_finite() || r_hi != r_lo || !is_exact_int(r_lo) {
            continue;
        }
        let (cols, vals) = csr.row(i);
        let mut cont_var: Option<(usize, u64)> = None;
        let mut valid = true;
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            let c = c_u32 as usize;
            if !is_exact_int(v) {
                valid = false;
                break;
            }
            if denom[c] == 1 {
                continue;
            }
            if cont_var.is_some() {
                valid = false;
                break;
            }
            let mag = (v as i64).unsigned_abs();
            if mag == 0 || mag > 16 {
                valid = false;
                break;
            }
            cont_var = Some((c, mag));
        }
        if valid {
            if let Some((c, q)) = cont_var {
                if denom[c] == 0 {
                    denom[c] = q;
                }
            }
        }
    }

    // Pass B: verify `z` is strictly an optimizing epigraph over known-denominator variables
    // on base formulation rows `0..scan_rows` (appended valid cuts are redundant for integer points).
    let maximizing_z = c_min < 0.0;
    let (col_rows, col_vals) = mip.lp.csc.col(z);
    if col_rows.is_empty() {
        return None;
    }

    let mut denom_z: u64 = 1;
    let mut seen_base_rows = 0usize;
    for (&r_u32, &a_iz) in col_rows.iter().zip(col_vals.iter()) {
        let r = r_u32 as usize;
        if r >= scan_rows {
            continue;
        }
        seen_base_rows += 1;
        if !is_exact_int(a_iz) {
            return None;
        }
        let a_mag = (a_iz as i64).unsigned_abs();
        if a_mag == 0 || a_mag > 16 {
            return None;
        }
        let (r_lo, r_hi) = mip.lp.row_bounds(r);
        let bound_val = if maximizing_z {
            if a_iz > 0.0 {
                if r_lo.is_finite() || !r_hi.is_finite() {
                    return None;
                }
                r_hi
            } else {
                if r_hi.is_finite() || !r_lo.is_finite() {
                    return None;
                }
                r_lo
            }
        } else if a_iz > 0.0 {
            if r_hi.is_finite() || !r_lo.is_finite() {
                return None;
            }
            r_lo
        } else {
            if r_lo.is_finite() || !r_hi.is_finite() {
                return None;
            }
            r_hi
        };
        if !is_exact_int(bound_val) {
            return None;
        }

        let mut row_denom: u64 = 1;
        let (r_cols, r_vals) = csr.row(r);
        for (&c_u32, &v) in r_cols.iter().zip(r_vals.iter()) {
            let c = c_u32 as usize;
            if c == z {
                continue;
            }
            if denom[c] == 0 || !is_exact_int(v) {
                return None;
            }
            row_denom = lcm_u64(row_denom, denom[c]);
            if row_denom > 64 {
                return None;
            }
        }
        denom_z = lcm_u64(denom_z, a_mag.saturating_mul(row_denom));
        if denom_z == 0 || denom_z > 64 {
            return None;
        }
    }
    if seen_base_rows == 0 {
        return None;
    }

    // Check finite bound on `z` in the optimizing direction lies on `(1 / denom_z) * Z`.
    let opt_bound = if maximizing_z {
        mip.lp.upper[z]
    } else {
        mip.lp.lower[z]
    };
    if opt_bound.is_finite() {
        let scaled = opt_bound * (denom_z as f64);
        if !is_exact_int(scaled) {
            return None;
        }
    }

    let step = c_min.abs() / (denom_z as f64);
    if step.is_finite() && step > 1e-6 {
        Some(ObjGranularity { offset_min, step })
    } else {
        None
    }
}

/// Fast single-row Chvatal-Gomory GCD cut separator:
/// Absorbs continuous / singleton unit-coeff variables via conservative `[node_lb, node_ub]`
/// bounds, divides remaining exact-integer coefficients by `gcd >= 2`, and floors the RHS!
pub(crate) fn separate_gcd_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    node_lb: &[f64],
    node_ub: &[f64],
    is_local: bool,
) -> Vec<Cut> {
    let Some(csr) = mip.lp.csr() else {
        return Vec::new();
    };
    // Bit-exact integer check: near-integer coefficients like `2.0 + 5e-12` on huge variables
    // must NEVER be rounded to 2 before GCD division!
    let is_exact_int = |v: f64| -> bool { v.is_finite() && v.abs() <= 1e9 && v.fract() == 0.0 };

    let mut cuts = Vec::new();
    let mut int_terms: Vec<(u32, i64)> = Vec::new();

    for i in 0..mip.n_rows() {
        let (cols, vals) = csr.row(i);
        if cols.len() < 2 || cols.len() > 512 {
            continue;
        }
        let (r_lo, r_hi) = mip.lp.row_bounds(i);

        for &(sign, rhs_raw) in &[(1.0_f64, r_hi), (-1.0_f64, -r_lo)] {
            if !rhs_raw.is_finite() {
                continue;
            }
            int_terms.clear();
            let mut eff_rhs = rhs_raw;
            let mut abs_sum = rhs_raw.abs();
            let mut ok = true;
            let mut used_bound = false;

            for (&c_u32, &raw_a) in cols.iter().zip(vals.iter()) {
                let a = sign * raw_a;
                if a == 0.0 {
                    continue;
                }
                let c = c_u32 as usize;
                if mip.var_types[c].is_integral() && is_exact_int(a) {
                    let ai = a.round() as i64;
                    if ai != 0 {
                        int_terms.push((c_u32, ai));
                    }
                } else {
                    let b = if a > 0.0 { node_lb[c] } else { node_ub[c] };
                    if !b.is_finite() {
                        ok = false;
                        break;
                    }
                    let term = a * b;
                    eff_rhs -= term;
                    abs_sum += term.abs();
                    used_bound = true;
                }
            }
            if !ok || int_terms.is_empty() || !eff_rhs.is_finite() {
                continue;
            }

            // Compute gcd of all integer terms.
            let mut g_all: u64 = 0;
            for &(_, ai) in &int_terms {
                let mag = ai.unsigned_abs();
                g_all = if g_all == 0 { mag } else { gcd_u64(g_all, mag) };
            }

            // If g_all == 1, check if absorbing ONE non-divisible integer term (e.g. epigraph x0)
            // leaves all remaining integer terms divisible by `g_rest >= 2`!
            let mut absorb_idx: Option<usize> = None;
            let mut g_use = g_all;
            if g_all == 1 && int_terms.len() >= 2 {
                // Find any single term whose exclusion yields gcd >= 2.
                // Prefix/suffix GCD in O(k) time!
                let k = int_terms.len();
                let mut prefix = vec![0u64; k + 1];
                for t in 0..k {
                    prefix[t + 1] = gcd_u64(prefix[t], int_terms[t].1.unsigned_abs());
                }
                let mut suffix: u64 = 0;
                for t in (0..k).rev() {
                    let g_excl = gcd_u64(prefix[t], suffix);
                    if g_excl >= 2 {
                        let (c_u32, ai) = int_terms[t];
                        let c = c_u32 as usize;
                        let b = if ai > 0 { node_lb[c] } else { node_ub[c] };
                        if b.is_finite() {
                            absorb_idx = Some(t);
                            g_use = g_excl;
                            break;
                        }
                    }
                    suffix = gcd_u64(suffix, int_terms[t].1.unsigned_abs());
                }
            }

            if g_use < 2 {
                continue;
            }

            if let Some(t) = absorb_idx {
                let (c_u32, ai) = int_terms[t];
                let c = c_u32 as usize;
                let a = ai as f64;
                let b = if ai > 0 { node_lb[c] } else { node_ub[c] };
                let term = a * b;
                eff_rhs -= term;
                abs_sum += term.abs();
                used_bound = true;
            }

            let g_f = g_use as f64;
            let err_margin = 1e-9 * abs_sum.max(1.0);
            let new_rhs = ((eff_rhs + err_margin) / g_f).floor();
            if !new_rhs.is_finite() {
                continue;
            }

            let mut cut_indices = Vec::with_capacity(int_terms.len());
            let mut cut_coeffs = Vec::with_capacity(int_terms.len());
            let mut act = 0.0_f64;
            let mut norm2 = 0.0_f64;
            for (t, &(c_u32, ai)) in int_terms.iter().enumerate() {
                if absorb_idx == Some(t) {
                    continue;
                }
                let coeff = (ai / (g_use as i64)) as f64;
                cut_indices.push(c_u32);
                cut_coeffs.push(coeff);
                act += coeff * x_lp[c_u32 as usize];
                norm2 += coeff * coeff;
            }
            if cut_indices.is_empty() || norm2 <= 0.0 {
                continue;
            }
            let viol = act - new_rhs;
            let eff = viol / norm2.sqrt();
            if viol > 1e-4 && eff > 1e-4 {
                let mut cut = Cut::new(
                    cut_indices,
                    cut_coeffs,
                    new_rhs,
                    RowSense::Le,
                    CutKind::ZeroHalf,
                );
                cut.is_local = is_local || used_bound;
                cut.canonicalize(1e-12);
                cuts.push(cut);
            }
        }
    }

    cuts
}

/// Imports probing cliques from `nm_probing::CliqueTable` directly into `ConflictEngine::cliques`.
fn import_probing_cliques(ct: &CliqueTable, conflict: &mut ConflictEngine) {
    let map = ct.binary_map();
    let max_cliques = ct.n_cliques().min(4_096);
    for cid in 0..max_cliques {
        let lits_raw = ct.clique(cid);
        if lits_raw.len() < 2 || lits_raw.len() > 256 {
            continue;
        }
        let mut lits = Vec::with_capacity(lits_raw.len());
        for &lit in lits_raw {
            let (col, val) = map.lit_to_col_val(lit);
            lits.push(if val {
                BoundLit::bin_one(col)
            } else {
                BoundLit::bin_zero(col)
            });
        }
        conflict.cliques.add_clique(lits, true);
    }
}

/// Imports binary implications `u => v` from `nm_probing::ImplicationGraph` into
/// `ConflictEngine::clauses` as protected 2-literal clauses (`NOT(u) OR v`) for O(1) 2WL propagation!
fn import_probing_implications(
    ig: &ImplicationGraph,
    var_types: &[VarType],
    conflict: &mut ConflictEngine,
) {
    let map = ig.binary_map();
    let mut added = 0usize;
    const MAX_IMPORT_IMPS: usize = 2_048;

    for u_raw in 0..ig.n_literals() {
        if added >= MAX_IMPORT_IMPS {
            break;
        }
        let u = Literal::from_raw(u_raw as u32);
        let (u_col, u_val) = map.lit_to_col_val(u);
        if (u_col as usize) >= var_types.len() || var_types[u_col as usize] != VarType::Binary {
            continue;
        }
        let not_u = if u_val {
            BoundLit::bin_zero(u_col)
        } else {
            BoundLit::bin_one(u_col)
        };
        for &v in ig.implied_by(u) {
            if added >= MAX_IMPORT_IMPS {
                break;
            }
            // Deduplicate symmetric contrapositives `u => v` and `!v => !u` by canonical index.
            if u.index() > v.neg().index() {
                continue;
            }
            let (v_col, v_val) = map.lit_to_col_val(v);
            if (v_col as usize) >= var_types.len()
                || var_types[v_col as usize] != VarType::Binary
                || v_col == u_col
            {
                continue;
            }
            let lit_v = if v_val {
                BoundLit::bin_one(v_col)
            } else {
                BoundLit::bin_zero(v_col)
            };
            conflict
                .clauses
                .add_clause(vec![not_u, lit_v], 1, true, var_types);
            added += 1;
        }
    }
}

/// Extracts exact binary set-packing / set-partitioning cliques (`sum x_j <= 1` or `== 1`)
/// from `mip` and registers them in `conflict.cliques` for O(degree) propagation & 1-UIP!
fn populate_cliques_from_mip(mip: &MipProblem, conflict: &mut ConflictEngine) {
    let Some(csr) = mip.lp.csr() else {
        return;
    };
    let n = mip.n_cols();
    for i in 0..mip.n_rows() {
        let (cols, vals) = csr.row(i);
        if cols.len() < 2 || cols.len() > 256 {
            continue;
        }
        let (lo, hi) = mip.lp.row_bounds(i);
        if hi.is_finite() && (hi - 1.0).abs() <= 1e-9 {
            let mut all_pos_bin = true;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if (c as usize) >= n
                    || mip.var_types[c as usize] != VarType::Binary
                    || (v - 1.0).abs() > 1e-9
                {
                    all_pos_bin = false;
                    break;
                }
            }
            if all_pos_bin {
                let lits: Vec<BoundLit> = cols.iter().map(|&c| BoundLit::bin_one(c)).collect();
                conflict.cliques.add_clique(lits, true);
                continue;
            }
        }
        if lo.is_finite() && (lo + 1.0).abs() <= 1e-9 {
            let mut all_neg_bin = true;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                if (c as usize) >= n
                    || mip.var_types[c as usize] != VarType::Binary
                    || (v + 1.0).abs() > 1e-9
                {
                    all_neg_bin = false;
                    break;
                }
            }
            if all_neg_bin {
                let lits: Vec<BoundLit> = cols.iter().map(|&c| BoundLit::bin_one(c)).collect();
                conflict.cliques.add_clique(lits, true);
            }
        }
    }
}

#[inline]
fn shared_deadline(shared: &SharedState) -> Option<Instant> {
    shared.remaining_time().map(|rem| Instant::now() + rem)
}

#[inline]
fn deadline_expired(deadline: Option<Instant>) -> bool {
    match deadline {
        Some(dl) => Instant::now() >= dl,
        None => false,
    }
}

#[inline]
fn remaining_time_s(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|dl| {
        dl.saturating_duration_since(Instant::now())
            .as_secs_f64()
            .max(1e-4)
    })
}

/// Persistent per-worker scratch LP solver reused across diving, continuous polish, and
/// flip-and-polish heuristic calls (zero `base_lp.clone()`, zero `DualSimplexSolver::new` per LP).
struct DiveScratchSolver {
    solver: DualSimplexSolver,
    cur_lb: Vec<f64>,
    cur_ub: Vec<f64>,
    diff_buf: Vec<(usize, f64, f64)>,
}

impl DiveScratchSolver {
    fn new(base_lp: &nm_core::LpProblem, tol: nm_core::Tolerances) -> Result<Self, CoreError> {
        let mut cfg = DualSimplexConfig::default();
        cfg.tol = tol;
        let solver = DualSimplexSolver::new(base_lp, cfg)?;
        let n = base_lp.n_cols();
        Ok(Self {
            solver,
            cur_lb: base_lp.lower.clone(),
            cur_ub: base_lp.upper.clone(),
            diff_buf: Vec::with_capacity(n.min(256)),
        })
    }

    fn solve_with_bounds(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        iter_limit: u64,
        warm_start: Option<&Basis>,
        deadline: Option<Instant>,
    ) -> (LpSolution, u64) {
        if deadline_expired(deadline) {
            return (LpSolution::empty(nm_core::LpStatus::TimeLimit), 0);
        }
        let n = self.cur_lb.len();
        self.diff_buf.clear();
        for j in 0..n {
            let nl = lower[j];
            let nu = upper[j];
            if nl != self.cur_lb[j] || nu != self.cur_ub[j] {
                self.diff_buf.push((j, nl, nu));
                self.cur_lb[j] = nl;
                self.cur_ub[j] = nu;
            }
        }
        if !self.diff_buf.is_empty() {
            self.solver.change_col_bounds(&self.diff_buf);
        }
        if let Some(basis) = warm_start {
            if basis.is_valid(self.solver.n_rows(), n) {
                let _ = self.solver.set_basis(basis);
            }
        }
        self.solver.set_obj_limit(None);
        self.solver.config_mut().max_iterations = iter_limit.max(1);
        self.solver.config_mut().time_limit_s = remaining_time_s(deadline);
        let (_, sol) = self.solver.solve_with_status();
        let iters = self.solver.stats().total_iters;
        (sol, iters)
    }
}

/// Warm-reused `LpOracle` adapter for node heuristics and root-node diving.
struct WorkerDiveOracle<'a> {
    base_lp: &'a nm_core::LpProblem,
    tol: nm_core::Tolerances,
    scratch: &'a mut Option<DiveScratchSolver>,
    deadline: Option<Instant>,
    iters: u64,
}

impl<'a> LpOracle for WorkerDiveOracle<'a> {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        if deadline_expired(self.deadline) {
            return LpSolution::empty(nm_core::LpStatus::TimeLimit);
        }
        // Warm reused incremental scratch solver when objective/sense are unchanged
        // (covers 100% of diving, clique rounding, continuous polish, and 1-opt flip-and-polish).
        if req.obj_override.is_none() && req.sense_override.is_none() {
            if self.scratch.is_none() {
                if let Ok(s) = DiveScratchSolver::new(self.base_lp, self.tol) {
                    *self.scratch = Some(s);
                }
            }
            if let Some(ref mut scratch) = self.scratch {
                let (sol, iters) = scratch.solve_with_bounds(
                    req.lower,
                    req.upper,
                    req.iter_limit,
                    req.warm_start,
                    self.deadline,
                );
                self.iters += iters;
                return sol;
            }
        }

        // Fallback for objective-overridden L1 projection solves (Feasibility Pump).
        let mut lp = self.base_lp.clone();
        lp.lower.copy_from_slice(req.lower);
        lp.upper.copy_from_slice(req.upper);
        if let Some(obj) = req.obj_override {
            lp.obj.copy_from_slice(obj);
        }
        if let Some(s) = req.sense_override {
            lp.sense = s;
        }
        let mut cfg = DualSimplexConfig::default();
        cfg.tol = self.tol;
        cfg.max_iterations = req.iter_limit.max(1);
        cfg.time_limit_s = remaining_time_s(self.deadline);
        let mut solver = match req.warm_start {
            Some(basis) => DualSimplexSolver::from_basis(&lp, basis, cfg)
                .or_else(|_| DualSimplexSolver::new(&lp, DualSimplexConfig::default())),
            None => DualSimplexSolver::new(&lp, cfg),
        };
        match solver {
            Ok(ref mut s) => {
                let (_, sol) = s.solve_with_status();
                self.iters += s.stats().total_iters;
                sol
            }
            Err(_) => LpSolution::empty(nm_core::LpStatus::NumericalError),
        }
    }
}
