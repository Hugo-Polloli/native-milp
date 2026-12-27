//! Configuration, telemetry, and live callback hook types for `nm-node`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use nm_bb_tree::SolutionPoolHook;
use nm_branching::{PseudocostConfig, ReliabilityConfig};
use nm_conflict::{ClauseStoreConfig, ConflictConfig};
use nm_core::Tolerances;
use nm_cuts_comb::CoverConfig;
use nm_cuts_gmi::GmiConfig;
use nm_heur_fast::RoundingConfig;
use nm_simplex_dual::DualSimplexConfig;

/// Configuration knobs for [`crate::BcNodeEvaluator`], [`crate::solve_mip_bc`], and
/// [`crate::solve_from_root`].
#[derive(Debug, Clone)]
pub struct BcNodeConfig {
    /// Core feasibility, integrality, optimality, and MIP gap tolerances.
    pub tolerances: Tolerances,
    /// Dual simplex configuration for per-worker node LP solves.
    pub simplex: DualSimplexConfig,
    /// Reliability pseudocost and strong-branching configuration.
    pub branching: ReliabilityConfig,
    /// Pseudocost scoring and decay configuration.
    pub pseudocost: PseudocostConfig,
    /// Domain propagation and 1-UIP / Farkas conflict analysis configuration.
    pub conflict: ConflictConfig,
    /// Two-watched-literal learned clause database configuration.
    pub clauses: ClauseStoreConfig,
    /// Gomory Mixed-Integer (GMI) cut generator configuration.
    pub gmi: GmiConfig,
    /// Lifted knapsack cover cut generator configuration.
    pub cover: CoverConfig,
    /// Fast lock and Wallace ZI rounding heuristic configuration.
    pub rounding: RoundingConfig,

    /// Enable pre-LP domain propagation (linear rows, cliques, 2WL clauses).
    pub enable_propagation: bool,
    /// Enable 1-UIP propagation and Farkas LP infeasibility conflict analysis.
    pub enable_conflict_analysis: bool,
    /// Enable dynamic orbital fixing (Ostrowski et al. 2011) when symmetry is provided.
    pub enable_orbital_fixing: bool,
    /// Enable reduced-cost fixing on non-basic integer variables.
    pub enable_reduced_cost_fixing: bool,

    /// Enable shallow local cutting planes (GMI + Cover) during node evaluation.
    pub enable_local_cuts: bool,
    /// Maximum tree depth at which local cuts run unconditionally.
    pub local_cut_max_depth: u32,
    /// Optional periodic cadence (in worker nodes evaluated) for local cuts deeper in the tree.
    /// `0` disables deeper periodic cuts.
    pub local_cut_node_cadence: u64,
    /// Maximum separation rounds at root (`depth == 0`).
    pub root_cut_max_rounds: usize,
    /// Maximum separation rounds at shallow non-root nodes.
    pub local_cut_max_rounds: usize,
    /// Maximum cuts added at root (`depth == 0`).
    pub root_cut_budget: usize,
    /// Maximum temporary local cuts added per non-root node (popped before exit).
    pub local_cut_budget: usize,
    /// Maximum number of permanent global cuts kept inside each worker's LP solver.
    pub max_global_cuts_in_lp: usize,
    /// Maximum fractional basic integer rows extracted for GMI per round.
    pub max_gmi_rows_per_round: usize,

    /// Enable budgeted `nm-cuts-adv` cuts (Flow Cover / Implied Bound / Strong CG)
    /// at shallow nodes (`depth <= adv_cut_max_depth`) when relative gap exceeds `adv_cut_min_gap`.
    pub enable_adv_cuts: bool,
    /// Maximum tree depth for `nm-cuts-adv` separation (default `1`).
    pub adv_cut_max_depth: u32,
    /// Minimum relative MIP gap required to run `nm-cuts-adv` at non-root nodes (default `0.01` = 1%).
    pub adv_cut_min_gap: f64,
    /// Maximum `nm-cuts-adv` cuts kept per node separation call (default `8`).
    pub adv_cut_budget: usize,
    /// Hard wall-clock budget in microseconds per node for `nm-cuts-adv` (default `1500` us).
    pub adv_cut_time_budget_us: u64,

    /// Enable fast rounding heuristics (simple, lock, ZI) at nodes.
    pub enable_node_heuristics: bool,
    /// Depth through which rounding heuristics run on every fractional node.
    pub heuristic_dense_depth: u32,
    /// Node cadence for rounding heuristics beyond `heuristic_dense_depth`.
    pub heuristic_node_cadence: u64,

    /// Enable budgeted `nm-heur-adv` heuristics (`clique_rounding`, `polish_continuous`,
    /// 1-opt `run_local_search`) on promising nodes.
    pub enable_adv_heuristics: bool,
    /// Maximum tree depth for frequent `nm-heur-adv` invocation (default `6`).
    pub adv_heur_max_depth: u32,
    /// Node cadence for `nm-heur-adv` beyond `adv_heur_max_depth` (default `16`).
    pub adv_heur_node_cadence: u64,
    /// Per-node LP iteration budget for `nm-heur-adv` polish/local-search calls (default `120`).
    pub adv_heur_iter_budget: u64,
    /// Hard wall-clock budget in microseconds per node for `nm-heur-adv` (default `2000` us).
    pub adv_heur_time_budget_us: u64,

    /// Number of evaluated nodes between worker flushes/refreshes with `SharedPseudocostManager`
    /// and global telemetry aggregation.
    pub pseudocost_sync_interval: u64,
    /// Global node batch size between live [`BcNodeHook::on_node_batch`] callbacks (default `64`).
    pub hook_node_batch_size: u64,
    /// Maximum in-place domain-reduction re-solve loops per node before forcing a branch.
    pub max_node_reduction_loops: usize,
    /// Update pseudocosts from observed parent->child LP bound degradations while plunging.
    pub enable_parent_pseudocost_update: bool,
    /// Maximum wall-clock budget (microseconds) for automatic symmetry detection in `solve_mip_bc`.
    pub symmetry_time_limit_us: u64,
}

impl Default for BcNodeConfig {
    fn default() -> Self {
        let mut branching = ReliabilityConfig::default();
        branching.eta_rel_min = 2;
        branching.eta_rel_default = 4;
        branching.eta_rel_max = 5;
        branching.probe_iter_limit = 32;
        branching.max_candidates = 20;
        branching.lookahead = 3;
        branching.sb_iter_ratio_limit = 0.25;

        let mut gmi = GmiConfig::default();
        gmi.max_cuts = 24;

        let mut cover = CoverConfig::default();
        cover.max_cuts = 16;

        let mut rounding = RoundingConfig::default();
        rounding.max_repair_steps = 64;
        rounding.max_zi_passes = 8;

        Self {
            tolerances: Tolerances::default(),
            simplex: DualSimplexConfig::default(),
            branching,
            pseudocost: PseudocostConfig::default(),
            conflict: ConflictConfig::default(),
            clauses: ClauseStoreConfig::default(),
            gmi,
            cover,
            rounding,
            enable_propagation: true,
            enable_conflict_analysis: true,
            enable_orbital_fixing: true,
            enable_reduced_cost_fixing: true,
            enable_local_cuts: true,
            local_cut_max_depth: 4,
            local_cut_node_cadence: 0,
            root_cut_max_rounds: 8,
            local_cut_max_rounds: 1,
            root_cut_budget: 160,
            local_cut_budget: 12,
            max_global_cuts_in_lp: 160,
            max_gmi_rows_per_round: 32,
            enable_adv_cuts: true,
            adv_cut_max_depth: 1,
            adv_cut_min_gap: 0.01,
            adv_cut_budget: 8,
            adv_cut_time_budget_us: 1_500,
            enable_node_heuristics: true,
            heuristic_dense_depth: 4,
            heuristic_node_cadence: 4,
            enable_adv_heuristics: true,
            adv_heur_max_depth: 6,
            adv_heur_node_cadence: 16,
            adv_heur_iter_budget: 120,
            adv_heur_time_budget_us: 2_000,
            pseudocost_sync_interval: 16,
            hook_node_batch_size: 64,
            max_node_reduction_loops: 8,
            enable_parent_pseudocost_update: true,
            symmetry_time_limit_us: 25_000,
        }
    }
}

/// Per-worker diagnostic telemetry accumulated locally with zero cross-thread contention.
#[derive(Debug, Clone, Copy, Default)]
pub struct BcWorkerStats {
    pub nodes_evaluated: u64,
    pub pre_lp_infeasible: u64,
    pub orbital_fixings: u64,
    pub orbital_infeasible: u64,
    pub lp_solves: u64,
    pub lp_dual_cutoffs: u64,
    pub lp_infeasible: u64,
    pub lp_numerical_retries: u64,
    pub lp_safe_fallbacks: u64,
    pub farkas_conflicts_analyzed: u64,
    pub prop_conflicts_analyzed: u64,
    pub conflicts_learned: u64,
    pub global_bounds_published: u64,
    pub global_cuts_published: u64,
    pub rc_fixings: u64,
    pub local_cuts_added: u64,
    pub adv_cuts_added: u64,
    pub global_cuts_synced: u64,
    pub heuristic_incumbents: u64,
    pub hook_incumbents: u64,
    pub sb_probes: u64,
    pub sb_lp_iters: u64,
    pub node_reduction_loops: u64,
    pub plunge_hits: u64,
}

/// Aggregated Branch-and-Cut telemetry across all parallel worker threads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BcTelemetry {
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_added: u64,
    pub adv_cuts_added: u64,
    pub conflicts_learned: u64,
    pub orbital_fixings: u64,
    pub prop_pruned: u64,
    pub rc_fixed: u64,
    pub strong_branch_probes: u64,
    pub heur_hits: u64,
    pub hook_incumbents: u64,
}

/// Lock-free atomic telemetry accumulator embedded in [`crate::BcSharedContext`].
///
/// Workers flush batched local deltas every `pseudocost_sync_interval` nodes and on drop,
/// keeping per-node atomic traffic at zero.
#[derive(Debug, Default)]
pub(crate) struct AtomicBcTelemetry {
    nodes: AtomicU64,
    lp_iters: AtomicU64,
    cuts_added: AtomicU64,
    adv_cuts_added: AtomicU64,
    conflicts_learned: AtomicU64,
    orbital_fixings: AtomicU64,
    prop_pruned: AtomicU64,
    rc_fixed: AtomicU64,
    strong_branch_probes: AtomicU64,
    heur_hits: AtomicU64,
    hook_incumbents: AtomicU64,
}

impl AtomicBcTelemetry {
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) fn add_batch(
        &self,
        nodes: u64,
        lp_iters: u64,
        cuts_added: u64,
        adv_cuts_added: u64,
        conflicts_learned: u64,
        orbital_fixings: u64,
        prop_pruned: u64,
        rc_fixed: u64,
        strong_branch_probes: u64,
        heur_hits: u64,
        hook_incumbents: u64,
    ) {
        if nodes > 0 {
            self.nodes.fetch_add(nodes, Ordering::Relaxed);
        }
        if lp_iters > 0 {
            self.lp_iters.fetch_add(lp_iters, Ordering::Relaxed);
        }
        if cuts_added > 0 {
            self.cuts_added.fetch_add(cuts_added, Ordering::Relaxed);
        }
        if adv_cuts_added > 0 {
            self.adv_cuts_added
                .fetch_add(adv_cuts_added, Ordering::Relaxed);
        }
        if conflicts_learned > 0 {
            self.conflicts_learned
                .fetch_add(conflicts_learned, Ordering::Relaxed);
        }
        if orbital_fixings > 0 {
            self.orbital_fixings
                .fetch_add(orbital_fixings, Ordering::Relaxed);
        }
        if prop_pruned > 0 {
            self.prop_pruned.fetch_add(prop_pruned, Ordering::Relaxed);
        }
        if rc_fixed > 0 {
            self.rc_fixed.fetch_add(rc_fixed, Ordering::Relaxed);
        }
        if strong_branch_probes > 0 {
            self.strong_branch_probes
                .fetch_add(strong_branch_probes, Ordering::Relaxed);
        }
        if heur_hits > 0 {
            self.heur_hits.fetch_add(heur_hits, Ordering::Relaxed);
        }
        if hook_incumbents > 0 {
            self.hook_incumbents
                .fetch_add(hook_incumbents, Ordering::Relaxed);
        }
    }

    pub(crate) fn snapshot(&self) -> BcTelemetry {
        BcTelemetry {
            nodes: self.nodes.load(Ordering::Acquire),
            lp_iters: self.lp_iters.load(Ordering::Acquire),
            cuts_added: self.cuts_added.load(Ordering::Acquire),
            adv_cuts_added: self.adv_cuts_added.load(Ordering::Acquire),
            conflicts_learned: self.conflicts_learned.load(Ordering::Acquire),
            orbital_fixings: self.orbital_fixings.load(Ordering::Acquire),
            prop_pruned: self.prop_pruned.load(Ordering::Acquire),
            rc_fixed: self.rc_fixed.load(Ordering::Acquire),
            strong_branch_probes: self.strong_branch_probes.load(Ordering::Acquire),
            heur_hits: self.heur_hits.load(Ordering::Acquire),
            hook_incumbents: self.hook_incumbents.load(Ordering::Acquire),
        }
    }
}

/// Live search snapshot passed to [`BcNodeHook::on_node_batch`] during Branch-and-Bound.
#[derive(Debug, Clone)]
pub struct BcHookContext<'a> {
    pub worker_id: usize,
    pub nodes_evaluated: u64,
    pub elapsed_s: f64,
    /// Current best incumbent objective in original problem sense (`None` if none found yet).
    pub incumbent_obj: Option<f64>,
    /// Current global dual bound in original problem sense.
    pub dual_bound: f64,
    /// Current relative MIP optimality gap (`f64::INFINITY` if no incumbent yet).
    pub gap: f64,
    /// Current node's LP primal solution in `reduced_mip` space.
    pub current_lp_primal: &'a [f64],
    /// Tree depth of the current node.
    pub node_depth: u32,
    /// Live aggregated Branch-and-Cut telemetry across all workers.
    pub telemetry: BcTelemetry,
}

/// Periodic live callback hook invoked during Branch-and-Bound (e.g. by `nm-lns-bridge`
/// to run budgeted in-tree LNS or poll an external solution pool and inject improved
/// incumbents live into `SharedState`).
///
/// Returning `Some((primal_vec, orig_obj))` in `reduced_mip` coordinates submits a candidate
/// incumbent; `BcNodeEvaluator` verifies exact feasibility via `polish_and_verify` before
/// publishing to `SharedState`, guaranteeing no hook can ever inject an infeasible solution.
pub trait BcNodeHook: Send + Sync {
    fn on_node_batch(&self, ctx: &BcHookContext<'_>) -> Option<(Vec<f64>, f64)>;
}

/// Optional live callbacks wired into [`crate::solve_mip_bc_with_hooks`] and
/// [`crate::solve_from_root_with_hooks`].
#[derive(Clone, Default)]
pub struct BcSolveHooks {
    /// Periodic in-tree node-batch callback (e.g., live LNS incumbent injection).
    pub node_hook: Option<Arc<dyn BcNodeHook>>,
    /// Forwarded directly to `nm_bb_tree::BbEngine::with_solution_hook` to notify external
    /// solution pools (e.g., `SharedSolutionPool`) whenever any worker finds a feasible solution.
    pub solution_hook: Option<Arc<dyn SolutionPoolHook>>,
}
