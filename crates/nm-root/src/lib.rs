//! MILP Root Node Master Engine (`nm-root`) for `native-milp`.
//!
//! Zero external dependencies (`nm-*` local path crates and `std` only).
//! Orchestrates the full Gen 2 root-node pipeline:
//! 1. [`RootPreprocessor`]: Extended presolve (`nm-presolve-ext`: equivalence aggregation,
//!    clique merging, two-row sparsification, implicit integers; with fallback to `nm-presolve`)
//!    -> budgeted logical probing (cliques, implications, lifted VUB/VLB, bound tightenings,
//!    fixings) -> second quick presolve pass composing [`ComposedUndo`] cleanly -> symmetry
//!    detection (static lex/orbitope cuts + dynamic `OrbitalFixer`).
//! 2. Adaptive Root LP Engine ([`lp_engine`]): `DualSimplexSolver` or `nm_barrier` + crossover
//!    warm-starting `DualSimplexSolver::from_basis` on large/wide LPs.
//! 3. Root Primal Heuristic Cascade ([`DualSimplexLpOracle`] + `nm-heur-fast` + `nm-heur-adv`):
//!    lock/ZI rounding, Clique/SOS1 rounding & diving, Undercover, continuous polish, 1-opt/2-opt
//!    local search, propagation-guided diving, and Objective Feasibility Pump 2.0 with strict
//!    iteration and wall-clock budgets before and after root cuts.
//! 4. Multi-Round Root Cutting-Plane Loop ([`RootCutLoop`]): GMI (`LogicalConvention::Activity`),
//!    c-MIR (fed with probing VUB/VLB), Generalized Flow Cover, Implied Bound / Probing,
//!    Strong CG / Strengthened Tableau Aggregation (`nm-cuts-adv`), Lifted Knapsack Cover,
//!    Clique Cuts (fed with probing `CliqueTable` + `ImplicationGraph`), and Zero-Half cuts,
//!    managed via `CutPool` with orthogonality filtering and sense-aware Root Reduced-Cost Fixing.

pub mod cut_loop;
pub mod lp_engine;
pub mod oracle;
pub mod preprocess;
pub mod undo;

#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

use nm_core::{Basis, CoreError, Cut, CutKind, LpSolution, MipProblem, RowSense, Sense, Tolerances};
use nm_cuts_comb::{
    separate_cover_cuts_with_bounds, separate_zero_half_cuts_with_bounds, CoverConfig, CutPool,
    CutPoolConfig, ZeroHalfConfig,
};
use nm_cuts_gmi::{
    GmiConfig, GmiGenerator, LogicalConvention, MirConfig, MirGenerator,
    TableauRow as GmiTableauRow,
};
use nm_heur_adv::{run_adv_heuristics, AdvHeuristicKind, AdvHeuristicsConfig};
use nm_heur_fast::{
    feasibility_pump, run_diving_suite, run_rounding_suite, DiveStrategy, DivingConfig,
    FeasPumpConfig, RoundingConfig,
};
use nm_presolve::PresolveStats;
use nm_presolve_ext::ExtendedPresolveStats;
use nm_probing::{CliqueTable, ImplicationGraph, LiftedVarBound, ProbingStats};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};
use nm_symmetry::{detect_symmetries, OrbitalFixer, SearchStats, SymmetryConfig, SymmetryGroup};

pub use cut_loop::{
    append_cuts_to_mip, apply_reduced_cost_fixing, build_conflict_graph, build_var_bound_table,
    clamp_dual_bound_to_incumbent, is_gap_closed, is_lp_integral, CutLoopConfig, CutLoopStats,
    CutLoopStatus, RootCutLoop,
};
pub use lp_engine::{
    certified_dual_bound, should_use_barrier, solve_root_lp, RootLpConfig, RootLpMethod,
    RootLpOutcome,
};
pub use oracle::DualSimplexLpOracle;
pub use preprocess::{
    compute_root_obj_granularity, detect_epigraph_implied_integers, PreprocessConfig,
    PreprocessOutput, PreprocessStats, PreprocessStatus, RootObjGranularity, RootPreprocessor,
};
pub use undo::ComposedUndo;

/// High-level root node termination status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootStatus {
    /// Optimal solution proven at the root node.
    Optimal,
    /// Problem proven infeasible at the root node.
    Infeasible,
    /// Problem proven unbounded at the root node.
    Unbounded,
    /// Root processing completed; proceed to Branch-and-Bound with reduced MIP, warm basis,
    /// dual bound, cut pool, clique/implication tables, orbital fixer, and optional incumbent.
    ContinueToBb,
    /// Wall-clock time limit reached during root processing.
    TimeLimit,
    /// Unrecoverable numerical error in the root LP solver.
    NumericalError,
}

/// Verified feasible primal incumbent stored in both reduced and original coordinate spaces.
#[derive(Debug, Clone)]
pub struct RootIncumbent {
    /// Feasible solution in `RootResult::reduced_mip` space (empty when presolve eliminated all vars).
    pub reduced_primal: Vec<f64>,
    /// Verified feasible solution in the original `MipProblem` space.
    pub orig_primal: Vec<f64>,
    /// Exact objective value on the original `MipProblem`.
    pub obj: f64,
    /// Origin tag of this incumbent (`"presolve"`, `"root_lp"`, `"cut_lp"`, `"rounding"`,
    /// `"diving"`, `"feas_pump"`, `"clique_round"`, `"clique_dive"`, `"undercover"`,
    /// `"local_search"`, `"polish"`).
    pub source: &'static str,
}

/// Configuration for the root primal heuristic cascade (`nm-heur-fast` + `nm-heur-adv`).
#[derive(Debug, Clone)]
pub struct RootHeuristicsConfig {
    /// Run fast rounding (simple, lock, ZI) after root LP.
    pub enable_rounding: bool,
    /// Run Gen 2 advanced primal heuristics (`nm-heur-adv`: Clique/SOS1 rounding & diving,
    /// Undercover, continuous polish, 1-opt/2-opt local search).
    pub enable_adv_heuristics: bool,
    /// Run propagation-guided diving heuristics (`nm-heur-fast`).
    pub enable_diving: bool,
    /// Run Objective Feasibility Pump 2.0 (`nm-heur-fast`).
    pub enable_feas_pump: bool,
    /// Re-run polish heuristics after the root cutting-plane loop finishes (when cuts were added).
    pub run_post_cuts: bool,
    /// Total LP iteration budget for `nm-heur-adv` per phase.
    pub adv_iter_budget: u64,
    /// Wall-clock budget in seconds for `nm-heur-adv` per phase.
    pub adv_time_budget_s: f64,
    /// Total LP iteration budget for diving per phase.
    pub diving_iter_budget: u64,
    /// Wall-clock budget in seconds for diving per phase.
    pub diving_time_budget_s: f64,
    /// Total LP iteration budget for Feasibility Pump 2.0 per phase.
    pub fp_iter_budget: u64,
    /// Wall-clock budget in seconds for Feasibility Pump 2.0 per phase.
    pub fp_time_budget_s: f64,
    /// Diving strategies to invoke.
    pub diving_strategies: Vec<DiveStrategy>,
    /// Underlying rounding configuration.
    pub rounding: RoundingConfig,
    /// Underlying Gen 2 advanced heuristics configuration.
    pub adv_heuristics: AdvHeuristicsConfig,
    /// Underlying diving configuration.
    pub diving: DivingConfig,
    /// Underlying Feasibility Pump 2.0 configuration.
    pub feas_pump: FeasPumpConfig,
}

impl Default for RootHeuristicsConfig {
    fn default() -> Self {
        let mut adv = AdvHeuristicsConfig::default();
        adv.clique_round.total_lp_iter_limit = 1_500;
        adv.clique_round.lp_iter_limit = 350;
        adv.undercover.lp_iter_limit = 350;
        adv.local_search.time_limit_us = 15_000;
        adv.local_search.lp_iter_limit = 350;
        adv.polish.lp_iter_limit = 400;

        let mut diving = DivingConfig::default();
        diving.lp_iter_limit = 350;
        diving.total_lp_iter_limit = 2_000;
        diving.max_backtracks = 2;

        let mut feas_pump = FeasPumpConfig::objective_fp2();
        feas_pump.max_iters = 25;
        feas_pump.max_restarts = 3;
        feas_pump.lp_iter_limit = 350;
        feas_pump.total_lp_iter_limit = 2_000;

        Self {
            enable_rounding: true,
            enable_adv_heuristics: true,
            enable_diving: true,
            enable_feas_pump: true,
            run_post_cuts: true,
            adv_iter_budget: 2_000,
            adv_time_budget_s: 0.08,
            diving_iter_budget: 2_000,
            diving_time_budget_s: 0.08,
            fp_iter_budget: 2_000,
            fp_time_budget_s: 0.12,
            diving_strategies: vec![
                DiveStrategy::Fractional,
                DiveStrategy::Coefficient,
                DiveStrategy::Objective,
                DiveStrategy::Guided,
                DiveStrategy::Linesearch,
            ],
            rounding: RoundingConfig::default(),
            adv_heuristics: adv,
            diving,
            feas_pump,
        }
    }
}

/// Master configuration for [`run_root`].
#[derive(Debug, Clone)]
pub struct RootConfig {
    /// Preprocessing (extended presolve, probing, second presolve, symmetry) configuration.
    pub preprocess: PreprocessConfig,
    /// Adaptive root LP engine configuration.
    pub lp: RootLpConfig,
    /// Multi-round cutting-plane loop configuration.
    pub cut_loop: CutLoopConfig,
    /// Primal heuristic cascade configuration.
    pub heuristics: RootHeuristicsConfig,
    /// Optional overall wall-clock time limit in seconds for the entire root node.
    pub time_limit_s: Option<f64>,
    /// Relative optimality gap tolerance.
    pub mip_rel_gap_tol: f64,
    /// Absolute optimality gap tolerance.
    pub mip_abs_gap_tol: f64,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for RootConfig {
    fn default() -> Self {
        Self {
            preprocess: PreprocessConfig::default(),
            lp: RootLpConfig::default(),
            cut_loop: CutLoopConfig::default(),
            heuristics: RootHeuristicsConfig::default(),
            time_limit_s: None,
            mip_rel_gap_tol: nm_core::MIP_REL_GAP_TOL,
            mip_abs_gap_tol: nm_core::MIP_ABS_GAP_TOL,
            tol: Tolerances::default(),
        }
    }
}

/// Fine-grained stage timing and counter telemetry for the root node.
#[derive(Debug, Clone, Default)]
pub struct RootStats {
    pub total_time_s: f64,
    pub presolve1_time_s: f64,
    pub probing_time_s: f64,
    pub presolve2_time_s: f64,
    pub symmetry_time_s: f64,
    pub root_lp_time_s: f64,
    pub heuristics_pre_cuts_time_s: f64,
    pub cut_loop_time_s: f64,
    pub heuristics_post_cuts_time_s: f64,

    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub reduced_rows: usize,
    pub reduced_cols: usize,
    pub reduced_nnz: usize,

    pub presolve1: PresolveStats,
    pub extended_presolve: Option<ExtendedPresolveStats>,
    pub presolve2: Option<PresolveStats>,
    pub probing: ProbingStats,
    pub symmetry_generators: usize,
    pub static_symmetry_cuts: usize,
    pub symmetry_fixed_zeros: usize,

    pub used_barrier: bool,
    pub barrier_iters: u64,
    pub root_lp_iters: u64,
    pub total_lp_iters: u64,

    /// Root LP dual bound right after preprocessing (before root cuts).
    pub initial_lp_bound: f64,
    /// Final proven root dual bound (after preprocessing, symmetry cuts, and root cuts).
    pub final_dual_bound: f64,

    pub cut_loop: CutLoopStats,
    /// Total active integer variables fixed by root reduced-cost fixing across all root phases.
    pub rc_fixed_total: usize,
    /// Total root cuts purged during active cut-loop aging and pre-handoff compaction.
    pub cuts_purged: usize,
    pub heur_lp_solves: u64,
    pub heur_lp_iters: u64,
    pub incumbent_updates: usize,
}

/// Complete output of the MILP root node engine, ready to hand off to Branch-and-Bound.
#[derive(Debug, Clone)]
pub struct RootResult {
    pub status: RootStatus,
    /// Reduced MIP after preprocessing, global bound tightenings, and active root cuts appended.
    pub reduced_mip: MipProblem,
    /// Row count of `reduced_mip` prior to appending root cuts (`0..base_n_rows` are base rows).
    pub base_n_rows: usize,
    /// Active root cuts appended to `reduced_mip` (matching rows `base_n_rows..reduced_mip.n_rows()`).
    pub active_cuts: Vec<Cut>,
    /// Multi-stage composed undo stack uncrushing solutions to original problem space.
    pub undo: ComposedUndo,
    /// Final root LP relaxation solution (on `reduced_mip`).
    pub root_lp: Option<LpSolution>,
    /// Warm-start simplex basis corresponding to `reduced_mip`.
    pub basis: Option<Basis>,
    /// Probing clique table (in `reduced_mip` column indexing).
    pub clique_table: CliqueTable,
    /// Probing implication graph (in `reduced_mip` column indexing).
    pub impl_graph: ImplicationGraph,
    /// Probing lifted variable bounds (VUB/VLB) in `reduced_mip` column indexing.
    pub lifted_bounds: Vec<LiftedVarBound>,
    /// Per-column implicit integer flags detected by extended presolve (`reduced_mip` indexing).
    pub impl_int: Vec<bool>,
    /// Dynamic orbital fixer (in `reduced_mip` column indexing).
    pub orbital_fixer: OrbitalFixer,
    /// Initial cut pool populated during root separation.
    pub cut_pool: CutPool,
    /// Best verified incumbent found at the root, if any.
    pub incumbent: Option<RootIncumbent>,
    /// Best proven global dual bound in original objective coordinates.
    pub dual_bound: f64,
    /// Fine-grained stage timing and diagnostic statistics.
    pub stats: RootStats,
}

/// Runs the full root node pipeline with default configuration.
pub fn run_root_default(problem: &MipProblem) -> Result<RootResult, CoreError> {
    run_root(problem, &RootConfig::default())
}

/// Runs the complete MILP root node pipeline:
/// preprocessing -> adaptive root LP -> pre-cut heuristics -> multi-round cutting planes &
/// reduced-cost fixing -> post-cut heuristics.
pub fn run_root(problem: &MipProblem, config: &RootConfig) -> Result<RootResult, CoreError> {
    let total_start = Instant::now();
    problem.validate()?;

    let deadline = config.time_limit_s.and_then(|s| {
        if s.is_finite() && s >= 0.0 {
            Some(total_start + Duration::from_secs_f64(s))
        } else {
            None
        }
    });

    let sense = problem.lp.sense;
    let init_dual_bound = match sense {
        Sense::Min => f64::NEG_INFINITY,
        Sense::Max => f64::INFINITY,
    };

    let mut stats = RootStats {
        orig_rows: problem.n_rows(),
        orig_cols: problem.n_cols(),
        orig_nnz: problem.nnz(),
        initial_lp_bound: init_dual_bound,
        final_dual_bound: init_dual_bound,
        ..RootStats::default()
    };

    // -------------------------------------------------------------------------
    // Stage 1: Root Preprocessing (Extended Presolve -> Probing -> Presolve 2 -> Symmetry)
    // -------------------------------------------------------------------------
    let mut pre_cfg = config.preprocess.clone();
    pre_cfg.tol = config.tol;
    let pre = RootPreprocessor::run(problem, &pre_cfg)?;

    stats.presolve1_time_s = pre.stats.presolve1_time_s;
    stats.probing_time_s = pre.stats.probing_time_s;
    stats.presolve2_time_s = pre.stats.presolve2_time_s;
    stats.symmetry_time_s = pre.stats.symmetry_time_s;
    stats.presolve1 = pre.stats.presolve1;
    stats.extended_presolve = pre.stats.extended_presolve;
    stats.presolve2 = pre.stats.presolve2;
    stats.probing = pre.stats.probing;
    stats.symmetry_generators = pre.stats.symmetry_generators;
    stats.static_symmetry_cuts = pre.stats.static_symmetry_cuts;
    stats.symmetry_fixed_zeros = pre.stats.symmetry_fixed_zeros;

    let PreprocessOutput {
        status: pre_status,
        reduced_mip: mut base_mip,
        undo,
        clique_table,
        impl_graph,
        lifted_bounds,
        impl_int,
        mut orbital_fixer,
        static_symmetry_cuts,
        ..
    } = pre;

    stats.reduced_rows = base_mip.n_rows();
    stats.reduced_cols = base_mip.n_cols();
    stats.reduced_nnz = base_mip.nnz();

    let mut cut_pool_cfg = config.cut_loop.pool.clone();
    let target_floor = (base_mip.n_cols() / 2).max(40).min(80);
    if cut_pool_cfg.max_abs_nnz_floor > target_floor {
        cut_pool_cfg.max_abs_nnz_floor = target_floor;
    }
    if base_mip.n_rows() <= 64 {
        cut_pool_cfg.max_density = 1.0;
    } else if cut_pool_cfg.max_density > 0.25 {
        cut_pool_cfg.max_density = 0.25;
    }
    cut_pool_cfg.max_age_inactive = cut_pool_cfg.max_age_inactive.min(2).max(1);
    let mut cut_pool = CutPool::new(base_mip.n_cols(), cut_pool_cfg);

    match pre_status {
        PreprocessStatus::Infeasible => {
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            let base_n_rows = base_mip.n_rows();
            return Ok(RootResult {
                status: RootStatus::Infeasible,
                reduced_mip: base_mip,
                base_n_rows,
                active_cuts: Vec::new(),
                undo,
                root_lp: None,
                basis: None,
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                },
                stats,
            });
        }
        PreprocessStatus::Solved { orig_primal, obj } => {
            stats.initial_lp_bound = obj;
            stats.final_dual_bound = obj;
            stats.incumbent_updates = 1;
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            let base_n_rows = base_mip.n_rows();
            return Ok(RootResult {
                status: RootStatus::Optimal,
                reduced_mip: base_mip,
                base_n_rows,
                active_cuts: Vec::new(),
                undo,
                root_lp: None,
                basis: None,
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: Some(RootIncumbent {
                    reduced_primal: Vec::new(),
                    orig_primal,
                    obj,
                    source: "presolve",
                }),
                dual_bound: obj,
                stats,
            });
        }
        PreprocessStatus::Reduced => {}
    }

    // Apply static symmetry-breaking cuts into working_mip so they strengthen the root LP
    // directly while keeping base_mip clean for combinatorial separators.
    let base_n_rows = base_mip.n_rows();
    let mut working_mip = base_mip.clone();
    let mut active_cuts: Vec<Cut> = Vec::new();
    let mut applied_static_sym_cuts: Vec<Cut> = Vec::new();
    if !static_symmetry_cuts.is_empty() {
        let mut clean_sym_cuts = Vec::with_capacity(static_symmetry_cuts.len());
        for mut c in static_symmetry_cuts {
            c.to_le();
            c.canonicalize(config.tol.zero);
            if c.nnz() > 0 && c.rhs.is_finite() {
                clean_sym_cuts.push(c);
            }
        }
        if !clean_sym_cuts.is_empty() {
            append_cuts_to_mip(&mut working_mip, &clean_sym_cuts);
            applied_static_sym_cuts.extend(clean_sym_cuts.iter().cloned());
            active_cuts.extend(clean_sym_cuts);
        }
    }

    let static_sym_count = active_cuts.len();

    // Never mix static symmetry breaking with broken dynamic OrbitalFixer generators:
    // if fixed_zeros or static lex/orbitope cuts were applied, rebuild orbital_fixer strictly
    // from generators verified on the post-static-breaking problem!
    let mut orbital_fixer_dirty =
        stats.symmetry_fixed_zeros > 0 || !applied_static_sym_cuts.is_empty();
    if orbital_fixer_dirty && orbital_fixer.num_generators() > 0 {
        orbital_fixer = rebuild_verified_orbital_fixer(
            &base_mip,
            &applied_static_sym_cuts,
            &config.preprocess.symmetry,
        );
        orbital_fixer_dirty = false;
    }

    // -------------------------------------------------------------------------
    // Stage 2: Adaptive Root LP Relaxation Solve
    // -------------------------------------------------------------------------
    let t_lp = Instant::now();
    let rem_tl = remaining_time_s(deadline);
    if rem_tl.map_or(false, |r| r <= 0.0) {
        stats.total_time_s = total_start.elapsed().as_secs_f64();
        return Ok(RootResult {
            status: RootStatus::TimeLimit,
            reduced_mip: working_mip,
            base_n_rows,
            active_cuts,
            undo,
            root_lp: None,
            basis: None,
            clique_table,
            impl_graph,
            lifted_bounds,
            impl_int,
            orbital_fixer,
            cut_pool,
            incumbent: None,
            dual_bound: init_dual_bound,
            stats,
        });
    }

    let lp_outcome = solve_root_lp(&working_mip.lp, &config.lp, rem_tl)?;
    stats.root_lp_time_s = t_lp.elapsed().as_secs_f64();
    stats.used_barrier = lp_outcome.used_barrier;
    stats.barrier_iters = lp_outcome.barrier_iters;
    stats.root_lp_iters = lp_outcome.simplex_iters;
    stats.total_lp_iters += lp_outcome.simplex_iters;

    let mut solver = lp_outcome.solver;
    let mut sol = lp_outcome.solution;
    let mut basis = solver.basis();
    let obj_shift = undo.total_obj_shift();

    match lp_outcome.status {
        DualStatus::Optimal => {}
        DualStatus::Infeasible => {
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::Infeasible,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                },
                stats,
            });
        }
        DualStatus::Unbounded => {
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::Unbounded,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: init_dual_bound,
                stats,
            });
        }
        DualStatus::TimeLimit => {
            let tl_dual = certified_dual_bound(&working_mip.lp, &sol)
                .map(|b| b + obj_shift)
                .filter(|b| b.is_finite())
                .unwrap_or(init_dual_bound);
            stats.final_dual_bound = tl_dual;
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::TimeLimit,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: tl_dual,
                stats,
            });
        }
        DualStatus::IterationLimit | DualStatus::NumericalError | DualStatus::DualCutoff => {
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::NumericalError,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: init_dual_bound,
                stats,
            });
        }
    }

    // Compute bit-exact objective granularity on original and reduced base rows.
    let gran_orig = compute_root_obj_granularity(problem, problem.n_rows(), 0.0);
    let gran_base = compute_root_obj_granularity(&base_mip, base_n_rows, obj_shift);
    let root_gran: Option<RootObjGranularity> = match (gran_orig, gran_base) {
        (Some(go), Some(gb)) => {
            if gb.step > go.step {
                Some(gb)
            } else {
                Some(go)
            }
        }
        (Some(go), None) => Some(go),
        (None, Some(gb)) => Some(gb),
        (None, None) => None,
    };

    let single_obj_col = detect_single_obj_col(&base_mip);

    let initial_raw_lp_bound = sol.obj + obj_shift;
    let mut dual_bound = match root_gran {
        Some(gran) if initial_raw_lp_bound.is_finite() => {
            sense.sign() * gran.round_dual_bound(sense.sign() * initial_raw_lp_bound)
        }
        _ => initial_raw_lp_bound,
    };
    let initial_dual_bound_before_cuts = dual_bound;
    stats.initial_lp_bound = initial_raw_lp_bound;
    stats.final_dual_bound = dual_bound;

    let mut incumbent: Option<RootIncumbent> = None;

    // Check if root LP solution is already integer feasible (covers pure LPs and integral LPs!).
    if working_mip.is_pure_lp() || is_lp_integral(&working_mip, &sol.primal, &config.tol) {
        if cut_loop::try_update_incumbent(
            problem,
            &working_mip,
            &undo,
            &sol.primal,
            "root_lp",
            &config.tol,
            &mut incumbent,
        ) {
            stats.incumbent_updates += 1;
            dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, incumbent.as_ref());
            stats.final_dual_bound = dual_bound;
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::Optimal,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent,
                dual_bound,
                stats,
            });
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: Pre-Cut Root Primal Heuristic Cascade + 1-Shot Single-Obj Refutation
    // -------------------------------------------------------------------------
    // Keep a sparse base-LP warm-start basis for fast heuristic LP solves (when no
    // static cuts expanded row count beyond base_mip).
    let base_warm_basis: Option<Basis> = if working_mip.n_rows() == base_mip.n_rows() {
        Some(basis.clone())
    } else {
        None
    };

    let x_root_lp = sol.primal.clone();
    let mut tried_single_obj_refutation = false;

    // Step 3a: Ultra-fast rounding first (< 1ms) so single-obj epigraph refutation and
    // gap-gated heuristic skipping have an immediate incumbent.
    if config.heuristics.enable_rounding && !base_mip.is_pure_lp() && base_mip.n_cols() > 0 {
        let t_r = Instant::now();
        let mut rcfg = config.heuristics.rounding.clone();
        rcfg.tol = config.tol;
        if let Some(hres) = run_rounding_suite(&base_mip, &sol.primal, &rcfg) {
            if cut_loop::try_update_incumbent(
                problem,
                &base_mip,
                &undo,
                &hres.primal,
                "rounding",
                &config.tol,
                &mut incumbent,
            ) {
                stats.incumbent_updates += 1;
            }
        }
        stats.heuristics_pre_cuts_time_s += t_r.elapsed().as_secs_f64();
    }

    dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, incumbent.as_ref());

    // Step 3b: 1-shot single-objective refutation at root (e.g. opt1217 closes in ~20-40ms!).
    if !is_gap_closed(
        sense,
        dual_bound,
        incumbent.as_ref(),
        config.mip_abs_gap_tol,
        config.mip_rel_gap_tol,
    ) {
        if let (Some((obj_col, c_min)), Some(ref inc), Some(gran)) =
            (single_obj_col, &incumbent, root_gran)
        {
            tried_single_obj_refutation = true;
            let t_ref = Instant::now();
            let (ref_lb, ref_iters) = run_root_single_obj_refutation(
                &base_mip,
                obj_col,
                c_min,
                obj_shift,
                gran,
                inc.obj,
                dual_bound,
                &config.tol,
                deadline,
            );
            stats.cut_loop_time_s += t_ref.elapsed().as_secs_f64();
            stats.total_lp_iters += ref_iters;
            if let Some(lb_orig) = ref_lb {
                let safe_lb = clamp_dual_bound_to_incumbent(sense, lb_orig, Some(inc));
                dual_bound = match sense {
                    Sense::Min => dual_bound.max(safe_lb),
                    Sense::Max => dual_bound.min(safe_lb),
                };
                dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, Some(inc));
                stats.final_dual_bound = dual_bound;
            }
        }
    }

    if is_gap_closed(
        sense,
        dual_bound,
        incumbent.as_ref(),
        config.mip_abs_gap_tol,
        config.mip_rel_gap_tol,
    ) {
        if config.cut_loop.enable_reduced_cost_fixing {
            if let Some(ref inc) = incumbent {
                let (bt, vf, ivf) = cut_loop::apply_reduced_cost_fixing_detailed(
                    &mut working_mip,
                    &mut base_mip,
                    &mut solver,
                    &sol,
                    &basis,
                    dual_bound,
                    inc.obj,
                    &config.tol,
                );
                stats.cut_loop.rc_bounds_tightened += bt;
                stats.cut_loop.rc_vars_fixed += vf;
                stats.cut_loop.rc_int_vars_fixed += ivf;
                stats.rc_fixed_total += ivf;
            }
        }
        stats.final_dual_bound = dual_bound;
        stats.total_time_s = total_start.elapsed().as_secs_f64();
        return Ok(RootResult {
            status: RootStatus::Optimal,
            reduced_mip: working_mip,
            base_n_rows,
            active_cuts,
            undo,
            root_lp: Some(sol),
            basis: Some(basis),
            clique_table,
            impl_graph,
            lifted_bounds,
            impl_int,
            orbital_fixer,
            cut_pool,
            incumbent,
            dual_bound,
            stats,
        });
    }

    // Step 3c: Pre-cut adv heuristics / diving / FP2 (skipped automatically if cheap rounding
    // already achieved gap <= 2%!).
    {
        let t_h1 = Instant::now();
        run_heuristic_phase(
            problem,
            &base_mip,
            &undo,
            &sol.primal,
            Some(&sol.reduced_costs),
            Some(&x_root_lp),
            base_warm_basis.as_ref(),
            &clique_table,
            &impl_graph,
            &config.lp.dual_simplex,
            &config.heuristics,
            dual_bound,
            false,
            true, // rounding already ran in Step 3a
            single_obj_col.is_some() && root_gran.is_some(),
            &config.tol,
            deadline,
            &mut incumbent,
            &mut stats.incumbent_updates,
            &mut stats.heur_lp_solves,
            &mut stats.heur_lp_iters,
        );
        stats.heuristics_pre_cuts_time_s += t_h1.elapsed().as_secs_f64();
    }

    dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, incumbent.as_ref());

    // Step 3d: If Step 3c found an incumbent on a single-obj epigraph model (e.g. opt1217),
    // run 1-shot single-obj refutation immediately BEFORE entering the generic root cut loop.
    if !tried_single_obj_refutation
        && !is_gap_closed(
            sense,
            dual_bound,
            incumbent.as_ref(),
            config.mip_abs_gap_tol,
            config.mip_rel_gap_tol,
        )
    {
        if let (Some((obj_col, c_min)), Some(ref inc), Some(gran)) =
            (single_obj_col, &incumbent, root_gran)
        {
            tried_single_obj_refutation = true;
            let t_ref = Instant::now();
            let (ref_lb, ref_iters) = run_root_single_obj_refutation(
                &base_mip,
                obj_col,
                c_min,
                obj_shift,
                gran,
                inc.obj,
                dual_bound,
                &config.tol,
                deadline,
            );
            stats.cut_loop_time_s += t_ref.elapsed().as_secs_f64();
            stats.total_lp_iters += ref_iters;
            if let Some(lb_orig) = ref_lb {
                let safe_lb = clamp_dual_bound_to_incumbent(sense, lb_orig, Some(inc));
                dual_bound = match sense {
                    Sense::Min => dual_bound.max(safe_lb),
                    Sense::Max => dual_bound.min(safe_lb),
                };
                dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, Some(inc));
                stats.final_dual_bound = dual_bound;
            }
        }
    }

    if is_gap_closed(
        sense,
        dual_bound,
        incumbent.as_ref(),
        config.mip_abs_gap_tol,
        config.mip_rel_gap_tol,
    ) {
        if config.cut_loop.enable_reduced_cost_fixing {
            if let Some(ref inc) = incumbent {
                let (bt, vf, ivf) = cut_loop::apply_reduced_cost_fixing_detailed(
                    &mut working_mip,
                    &mut base_mip,
                    &mut solver,
                    &sol,
                    &basis,
                    dual_bound,
                    inc.obj,
                    &config.tol,
                );
                stats.cut_loop.rc_bounds_tightened += bt;
                stats.cut_loop.rc_vars_fixed += vf;
                stats.cut_loop.rc_int_vars_fixed += ivf;
                stats.rc_fixed_total += ivf;
            }
        }
        stats.final_dual_bound = dual_bound;
        stats.total_time_s = total_start.elapsed().as_secs_f64();
        return Ok(RootResult {
            status: RootStatus::Optimal,
            reduced_mip: working_mip,
            base_n_rows,
            active_cuts,
            undo,
            root_lp: Some(sol),
            basis: Some(basis),
            clique_table,
            impl_graph,
            lifted_bounds,
            impl_int,
            orbital_fixer,
            cut_pool,
            incumbent,
            dual_bound,
            stats,
        });
    }

    // Apply initial reduced-cost fixing before cuts if pre-cut heuristics found an incumbent.
    let mut pre_cut_rc_tightened = false;
    if config.cut_loop.enable_reduced_cost_fixing {
        if let Some(ref inc) = incumbent {
            let (bt, vf, ivf) = cut_loop::apply_reduced_cost_fixing_detailed(
                &mut working_mip,
                &mut base_mip,
                &mut solver,
                &sol,
                &basis,
                dual_bound,
                inc.obj,
                &config.tol,
            );
            stats.cut_loop.rc_bounds_tightened += bt;
            stats.cut_loop.rc_vars_fixed += vf;
            stats.cut_loop.rc_int_vars_fixed += ivf;
            stats.rc_fixed_total += ivf;
            if bt > 0 {
                pre_cut_rc_tightened = true;
                orbital_fixer_dirty = true;
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 4: Multi-Round Root Cutting-Plane Loop + Reduced-Cost Fixing
    // -------------------------------------------------------------------------
    let mut cl_cfg = config.cut_loop.clone();
    cl_cfg.mip_abs_gap_tol = config.mip_abs_gap_tol;
    cl_cfg.mip_rel_gap_tol = config.mip_rel_gap_tol;
    cl_cfg.tol = config.tol;

    let (cl_status, cl_stats) = RootCutLoop::run_with_granularity(
        problem,
        &mut base_mip,
        &mut working_mip,
        &mut solver,
        &undo,
        &clique_table,
        &impl_graph,
        &lifted_bounds,
        &mut active_cuts,
        &mut cut_pool,
        &mut sol,
        &mut basis,
        &mut dual_bound,
        &mut incumbent,
        &mut stats.incumbent_updates,
        pre_cut_rc_tightened,
        root_gran,
        &cl_cfg,
        deadline,
    );

    if cl_stats.rc_bounds_tightened > 0 {
        orbital_fixer_dirty = true;
    }

    stats.cut_loop_time_s += cl_stats.time_s;
    stats.total_lp_iters += cl_stats.cut_reopt_iters;
    stats.cut_loop.rounds = cl_stats.rounds;
    stats.cut_loop.gmi_generated = cl_stats.gmi_generated;
    stats.cut_loop.mir_generated = cl_stats.mir_generated;
    stats.cut_loop.cover_generated = cl_stats.cover_generated;
    stats.cut_loop.clique_generated = cl_stats.clique_generated;
    stats.cut_loop.zero_half_generated = cl_stats.zero_half_generated;
    stats.cut_loop.flow_cover_generated = cl_stats.flow_cover_generated;
    stats.cut_loop.impl_bound_generated = cl_stats.impl_bound_generated;
    stats.cut_loop.strong_cg_generated = cl_stats.strong_cg_generated;
    stats.cut_loop.pool_added = cl_stats.pool_added;
    stats.cut_loop.pool_rejected = cl_stats.pool_rejected;
    stats.cut_loop.cuts_added = cl_stats.cuts_added;
    stats.cut_loop.cuts_purged += cl_stats.cuts_purged;
    stats.cuts_purged += cl_stats.cuts_purged;
    stats.cut_loop.cut_reopt_iters = cl_stats.cut_reopt_iters;
    stats.cut_loop.rc_bounds_tightened += cl_stats.rc_bounds_tightened;
    stats.cut_loop.rc_vars_fixed += cl_stats.rc_vars_fixed;
    stats.cut_loop.rc_int_vars_fixed += cl_stats.rc_int_vars_fixed;
    stats.rc_fixed_total += cl_stats.rc_int_vars_fixed;
    stats.cut_loop.stall_stopped = cl_stats.stall_stopped;
    stats.cut_loop.time_s = cl_stats.time_s;
    dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, incumbent.as_ref());
    stats.final_dual_bound = dual_bound;
    let raw_lp_bound_after_cuts = sol.obj + obj_shift;

    match cl_status {
        CutLoopStatus::Optimal => {
            if orbital_fixer_dirty && orbital_fixer.num_generators() > 0 {
                orbital_fixer = rebuild_verified_orbital_fixer(
                    &base_mip,
                    &applied_static_sym_cuts,
                    &config.preprocess.symmetry,
                );
            }
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::Optimal,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent,
                dual_bound,
                stats,
            });
        }
        CutLoopStatus::Infeasible if incumbent.is_none() => {
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::Infeasible,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent: None,
                dual_bound: match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                },
                stats,
            });
        }
        CutLoopStatus::TimeLimit => {
            if orbital_fixer_dirty && orbital_fixer.num_generators() > 0 {
                orbital_fixer = rebuild_verified_orbital_fixer(
                    &base_mip,
                    &applied_static_sym_cuts,
                    &config.preprocess.symmetry,
                );
            }
            stats.total_time_s = total_start.elapsed().as_secs_f64();
            return Ok(RootResult {
                status: RootStatus::TimeLimit,
                reduced_mip: working_mip,
                base_n_rows,
                active_cuts,
                undo,
                root_lp: Some(sol),
                basis: Some(basis),
                clique_table,
                impl_graph,
                lifted_bounds,
                impl_int,
                orbital_fixer,
                cut_pool,
                incumbent,
                dual_bound,
                stats,
            });
        }
        CutLoopStatus::Infeasible | CutLoopStatus::Finished | CutLoopStatus::NumericalError => {}
    }

    // -------------------------------------------------------------------------
    // Stage 5: Post-Cut Root Primal Heuristic Cascade (on strengthened LP)
    // -------------------------------------------------------------------------
    if config.heuristics.run_post_cuts
        && stats.cut_loop.cuts_added > 0
        && remaining_time_s(deadline).map_or(true, |r| r > 1e-4)
    {
        let t_h2 = Instant::now();
        run_heuristic_phase(
            problem,
            &base_mip,
            &undo,
            &sol.primal,
            Some(&sol.reduced_costs),
            Some(&x_root_lp),
            base_warm_basis.as_ref(),
            &clique_table,
            &impl_graph,
            &config.lp.dual_simplex,
            &config.heuristics,
            dual_bound,
            true,
            false,
            false,
            &config.tol,
            deadline,
            &mut incumbent,
            &mut stats.incumbent_updates,
            &mut stats.heur_lp_solves,
            &mut stats.heur_lp_iters,
        );
        stats.heuristics_post_cuts_time_s = t_h2.elapsed().as_secs_f64();

        if config.cut_loop.enable_reduced_cost_fixing {
            if let Some(ref inc) = incumbent {
                let (bt, vf, ivf) = cut_loop::apply_reduced_cost_fixing_detailed(
                    &mut working_mip,
                    &mut base_mip,
                    &mut solver,
                    &sol,
                    &basis,
                    dual_bound,
                    inc.obj,
                    &config.tol,
                );
                stats.cut_loop.rc_bounds_tightened += bt;
                stats.cut_loop.rc_vars_fixed += vf;
                stats.cut_loop.rc_int_vars_fixed += ivf;
                stats.rc_fixed_total += ivf;
                if bt > 0 {
                    orbital_fixer_dirty = true;
                }
            }
        }
    }

    // If an incumbent was found during cuts or post-cut heuristics on a single-obj epigraph
    // model and refutation has not yet run, run 1-shot single-obj refutation now.
    if !tried_single_obj_refutation
        && !is_gap_closed(
            sense,
            dual_bound,
            incumbent.as_ref(),
            config.mip_abs_gap_tol,
            config.mip_rel_gap_tol,
        )
    {
        if let (Some((obj_col, c_min)), Some(ref inc), Some(gran)) =
            (single_obj_col, &incumbent, root_gran)
        {
            let t_ref = Instant::now();
            let (ref_lb, ref_iters) = run_root_single_obj_refutation(
                &base_mip,
                obj_col,
                c_min,
                obj_shift,
                gran,
                inc.obj,
                dual_bound,
                &config.tol,
                deadline,
            );
            stats.cut_loop_time_s += t_ref.elapsed().as_secs_f64();
            stats.total_lp_iters += ref_iters;
            if let Some(lb_orig) = ref_lb {
                let safe_lb = clamp_dual_bound_to_incumbent(sense, lb_orig, Some(inc));
                dual_bound = match sense {
                    Sense::Min => dual_bound.max(safe_lb),
                    Sense::Max => dual_bound.min(safe_lb),
                };
            }
        }
    }

    if orbital_fixer_dirty && orbital_fixer.num_generators() > 0 {
        orbital_fixer = rebuild_verified_orbital_fixer(
            &base_mip,
            &applied_static_sym_cuts,
            &config.preprocess.symmetry,
        );
    }

    dual_bound = clamp_dual_bound_to_incumbent(sense, dual_bound, incumbent.as_ref());

    let final_status = if is_gap_closed(
        sense,
        dual_bound,
        incumbent.as_ref(),
        config.mip_abs_gap_tol,
        config.mip_rel_gap_tol,
    ) {
        RootStatus::Optimal
    } else if remaining_time_s(deadline).map_or(false, |r| r <= 0.0) {
        RootStatus::TimeLimit
    } else {
        RootStatus::ContinueToBb
    };

    // -------------------------------------------------------------------------
    // Stage 6: Mandatory Pre-Handoff Root Cut Purging & Basis Compaction
    // -------------------------------------------------------------------------
    if final_status == RootStatus::ContinueToBb && active_cuts.len() > static_sym_count {
        let comp = cut_loop::purge_root_cuts_for_handoff(
            &base_mip,
            &mut working_mip,
            &mut solver,
            &mut active_cuts,
            &mut cut_pool,
            &mut sol,
            &mut basis,
            static_sym_count,
            initial_raw_lp_bound,
            raw_lp_bound_after_cuts,
            initial_dual_bound_before_cuts,
            dual_bound,
            &config.lp.dual_simplex,
            deadline,
        );
        stats.cut_loop.cuts_purged += comp.purged_count;
        stats.cuts_purged += comp.purged_count;
        stats.total_lp_iters += comp.reopt_iters;
    }

    stats.final_dual_bound = dual_bound;
    stats.total_time_s = total_start.elapsed().as_secs_f64();

    Ok(RootResult {
        status: final_status,
        reduced_mip: working_mip,
        base_n_rows,
        active_cuts,
        undo,
        root_lp: Some(sol),
        basis: Some(basis),
        clique_table,
        impl_graph,
        lifted_bounds,
        impl_int,
        orbital_fixer,
        cut_pool,
        incumbent,
        dual_bound,
        stats,
    })
}

#[inline]
fn remaining_time_s(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|dl| {
        let now = Instant::now();
        if now >= dl {
            0.0
        } else {
            (dl - now).as_secs_f64()
        }
    })
}

/// Rebuilds an `OrbitalFixer` strictly verified on `base_mip` (including any static `fixed_zeros`
/// and reduced-cost bound tightenings) plus any appended `static_sym_cuts`.
///
/// Guarantees that every generator retained in `RootResult::orbital_fixer` is a true automorphism
/// of the post-static-breaking / post-RCF reduced problem, so dynamic orbital fixing in B&B can
/// never conflict with static symmetry cuts or asymmetric RCF fixings.
fn rebuild_verified_orbital_fixer(
    base_mip: &MipProblem,
    static_sym_cuts: &[Cut],
    sym_cfg: &SymmetryConfig,
) -> OrbitalFixer {
    let n_cols = base_mip.n_cols();
    let n_rows = base_mip.n_rows() + static_sym_cuts.len();
    if n_cols <= 1 || n_rows == 0 {
        return OrbitalFixer::new(&SymmetryGroup::empty(
            n_cols,
            n_rows,
            SearchStats::default(),
        ));
    }

    let mut check_mip = base_mip.clone();
    if !static_sym_cuts.is_empty() {
        append_cuts_to_mip(&mut check_mip, static_sym_cuts);
    }
    match detect_symmetries(&check_mip, sym_cfg) {
        Ok(group) if group.has_symmetry() => OrbitalFixer::with_expanded_involutions(
            &check_mip,
            &group,
            sym_cfg.coeff_tol,
            sym_cfg.breaking.max_expanded_involutions.min(128),
        ),
        _ => OrbitalFixer::new(&SymmetryGroup::empty(
            n_cols,
            n_rows,
            SearchStats::default(),
        )),
    }
}

#[inline]
fn adv_kind_tag(kind: AdvHeuristicKind) -> &'static str {
    match kind {
        AdvHeuristicKind::AlreadyIntegral => "root_lp",
        AdvHeuristicKind::ContinuousPolish => "polish",
        AdvHeuristicKind::CliqueRounding => "clique_round",
        AdvHeuristicKind::CliqueDiving => "clique_dive",
        AdvHeuristicKind::LocalSearch1Opt | AdvHeuristicKind::LocalSearch2Opt => "local_search",
        AdvHeuristicKind::Undercover => "undercover",
    }
}

#[allow(clippy::too_many_arguments)]
fn run_heuristic_phase(
    orig_mip: &MipProblem,
    heur_mip: &MipProblem,
    undo: &ComposedUndo,
    x_lp: &[f64],
    reduced_costs: Option<&[f64]>,
    x_root: Option<&[f64]>,
    warm_basis: Option<&Basis>,
    clique_table: &CliqueTable,
    impl_graph: &ImplicationGraph,
    simplex_cfg: &nm_simplex_dual::DualSimplexConfig,
    hcfg: &RootHeuristicsConfig,
    dual_bound: f64,
    is_post_cuts: bool,
    skip_rounding: bool,
    defer_diving_if_incumbent: bool,
    tol: &Tolerances,
    deadline: Option<Instant>,
    incumbent: &mut Option<RootIncumbent>,
    incumbent_updates: &mut usize,
    heur_lp_solves: &mut u64,
    heur_lp_iters: &mut u64,
) {
    if heur_mip.is_pure_lp() || heur_mip.n_cols() == 0 {
        return;
    }

    let sense = heur_mip.lp.sense;
    let current_gap = |inc: &Option<RootIncumbent>| -> f64 {
        match inc {
            Some(i) if dual_bound.is_finite() => nm_core::compute_mip_gap(i.obj, dual_bound, sense),
            _ => f64::INFINITY,
        }
    };

    // 1. Fast lock & ZI rounding suite (`nm-heur-fast`).
    if hcfg.enable_rounding && !skip_rounding {
        let mut rcfg = hcfg.rounding.clone();
        rcfg.tol = *tol;
        if let Some(hres) = run_rounding_suite(heur_mip, x_lp, &rcfg) {
            if cut_loop::try_update_incumbent(
                orig_mip,
                heur_mip,
                undo,
                &hres.primal,
                "rounding",
                tol,
                incumbent,
            ) {
                *incumbent_updates += 1;
            }
        }
    }

    // Gap-gated pre-cut heuristic skip: if cheap rounding already achieved gap <= 2%
    // (e.g. f2gap40400 at 0.58%, mod010 at 0.24%), skip expensive pre-cut nm-heur-adv
    // and diving completely and go straight to root cuts.
    let gap_before_adv = current_gap(incumbent);
    if !is_post_cuts && incumbent.is_some() && gap_before_adv <= 0.02 {
        return;
    }

    // Tighten pre-cut budgets on small/medium instances so root heuristics stay fast
    // (e.g. opt1217, mod010) without starving larger hard-primal models.
    let is_small = heur_mip.n_cols() <= 1_500;
    let is_med = heur_mip.n_cols() <= 3_000;
    let tight_polish_only = is_post_cuts && incumbent.is_some() && gap_before_adv <= 0.005;

    let (adv_iters, adv_time_s) = if tight_polish_only {
        (
            hcfg.adv_iter_budget.min(600),
            hcfg.adv_time_budget_s.min(0.020),
        )
    } else if is_post_cuts && incumbent.is_some() {
        (
            hcfg.adv_iter_budget.min(1_000),
            hcfg.adv_time_budget_s.min(0.040),
        )
    } else if !is_post_cuts && is_small {
        (
            hcfg.adv_iter_budget.min(1_200),
            hcfg.adv_time_budget_s.min(0.030),
        )
    } else if !is_post_cuts && is_med {
        (
            hcfg.adv_iter_budget.min(1_600),
            hcfg.adv_time_budget_s.min(0.060),
        )
    } else {
        (hcfg.adv_iter_budget, hcfg.adv_time_budget_s)
    };

    let (dive_iters, dive_time_s) = if is_post_cuts && incumbent.is_some() {
        (
            hcfg.diving_iter_budget.min(800),
            hcfg.diving_time_budget_s.min(0.035),
        )
    } else if !is_post_cuts && is_med {
        (
            hcfg.diving_iter_budget.min(1_200),
            hcfg.diving_time_budget_s.min(0.035),
        )
    } else {
        (hcfg.diving_iter_budget, hcfg.diving_time_budget_s)
    };

    // Run nm-heur-adv with its OWN strict time cap so it cannot consume diving's budget
    // (fixes mod010 burning 160ms in pre-cut heuristics).
    let eff_adv_time_s = match remaining_time_s(deadline) {
        Some(rem) if rem <= 1e-4 => 0.0,
        Some(rem) => adv_time_s.min(rem),
        None => adv_time_s,
    };
    if hcfg.enable_adv_heuristics && adv_iters > 0 && eff_adv_time_s > 1e-4 {
        let mut adv_oracle = DualSimplexLpOracle::new(
            heur_mip.lp.clone(),
            warm_basis.cloned(),
            simplex_cfg.clone(),
            adv_iters,
            Some(eff_adv_time_s),
        );
        let mut acfg = hcfg.adv_heuristics.clone();
        acfg.tol = *tol;
        if tight_polish_only {
            acfg.run_clique_heuristics = false;
            acfg.run_undercover = false;
        }
        acfg.clique_round.total_lp_iter_limit =
            acfg.clique_round.total_lp_iter_limit.min(adv_iters);
        acfg.undercover.lp_iter_limit = acfg.undercover.lp_iter_limit.min(adv_iters);
        acfg.local_search.lp_iter_limit = acfg.local_search.lp_iter_limit.min(adv_iters);
        acfg.local_search.time_limit_us = acfg
            .local_search
            .time_limit_us
            .min((eff_adv_time_s * 500_000.0) as u64);

        let inc_red = incumbent
            .as_ref()
            .filter(|inc| inc.reduced_primal.len() == heur_mip.n_cols())
            .map(|inc| inc.reduced_primal.as_slice());

        if let Some(hres) = run_adv_heuristics(
            heur_mip,
            x_lp,
            reduced_costs,
            inc_red,
            Some(clique_table),
            Some(impl_graph),
            &mut adv_oracle,
            &acfg,
        ) {
            if cut_loop::try_update_incumbent(
                orig_mip,
                heur_mip,
                undo,
                &hres.primal,
                adv_kind_tag(hres.kind),
                tol,
                incumbent,
            ) {
                *incumbent_updates += 1;
            }
        }
        *heur_lp_solves += adv_oracle.total_solves();
        *heur_lp_iters += adv_oracle.used_iters();
    }

    // 3. Propagation-guided diving suite (`nm-heur-fast`).
    // Skip diving when an incumbent is already within 2% (pre-cut) or 1% (post-cut) of DB.
    let gap_after_adv = current_gap(incumbent);
    let dive_skip_gap = if is_post_cuts { 0.01 } else { 0.02 };
    let eff_dive_time_s = match remaining_time_s(deadline) {
        Some(rem) if rem <= 1e-4 => 0.0,
        Some(rem) => dive_time_s.min(rem),
        None => dive_time_s,
    };
    let run_diving = hcfg.enable_diving
        && dive_iters > 0
        && eff_dive_time_s > 1e-4
        && !tight_polish_only
        && !(defer_diving_if_incumbent && incumbent.is_some())
        && (incumbent.is_none() || gap_after_adv > dive_skip_gap);

    if run_diving {
        let mut dive_oracle = DualSimplexLpOracle::new(
            heur_mip.lp.clone(),
            warm_basis.cloned(),
            simplex_cfg.clone(),
            dive_iters,
            Some(eff_dive_time_s),
        );
        let mut dcfg = hcfg.diving.clone();
        dcfg.tol = *tol;
        dcfg.total_lp_iter_limit = dcfg.total_lp_iter_limit.min(dive_iters);
        let inc_red = incumbent
            .as_ref()
            .filter(|inc| inc.reduced_primal.len() == heur_mip.n_cols())
            .map(|inc| inc.reduced_primal.as_slice());

        if let Some(hres) = run_diving_suite(
            heur_mip,
            x_lp,
            inc_red,
            x_root,
            None,
            &mut dive_oracle,
            &hcfg.diving_strategies,
            &dcfg,
        ) {
            if cut_loop::try_update_incumbent(
                orig_mip,
                heur_mip,
                undo,
                &hres.primal,
                "diving",
                tol,
                incumbent,
            ) {
                *incumbent_updates += 1;
            }
        }
        *heur_lp_solves += dive_oracle.total_solves();
        *heur_lp_iters += dive_oracle.used_iters();
    }

    // 4. Objective Feasibility Pump 2.0 (`nm-heur-fast`).
    // Run whenever no incumbent exists yet.
    let run_fp = hcfg.enable_feas_pump && hcfg.fp_iter_budget > 0 && incumbent.is_none();
    if run_fp {
        let budget_s = match remaining_time_s(deadline) {
            Some(rem) if rem <= 1e-4 => 0.0,
            Some(rem) => hcfg.fp_time_budget_s.min(rem),
            None => hcfg.fp_time_budget_s,
        };
        if budget_s > 1e-4 {
            let mut oracle = DualSimplexLpOracle::new(
                heur_mip.lp.clone(),
                warm_basis.cloned(),
                simplex_cfg.clone(),
                hcfg.fp_iter_budget,
                Some(budget_s),
            );
            let mut fcfg = hcfg.feas_pump.clone();
            fcfg.tol = *tol;
            fcfg.total_lp_iter_limit = fcfg.total_lp_iter_limit.min(hcfg.fp_iter_budget);

            if let Some(hres) = feasibility_pump(heur_mip, x_lp, &mut oracle, &fcfg) {
                if cut_loop::try_update_incumbent(
                    orig_mip,
                    heur_mip,
                    undo,
                    &hres.primal,
                    "feas_pump",
                    tol,
                    incumbent,
                ) {
                    *incumbent_updates += 1;
                }
            }
            *heur_lp_solves += oracle.total_solves();
            *heur_lp_iters += oracle.used_iters();
        }
    }
}

/// Detects whether `mip` has exactly one nonzero objective column (using exact `c != 0.0` check),
/// returning `Some((col_idx, c_min))` in canonical minimization space.
fn detect_single_obj_col(mip: &MipProblem) -> Option<(usize, f64)> {
    let sign = mip.lp.sense.sign();
    let mut found: Option<(usize, f64)> = None;
    for j in 0..mip.n_cols() {
        let c = sign * mip.lp.obj[j];
        if c != 0.0 {
            if found.is_some() {
                return None;
            }
            found = Some((j, c));
        }
    }
    found
}

#[inline]
fn gcd_u64_ref(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Fast single-row exact Chvatal-Gomory GCD cut separator used inside 1-shot root refutation.
/// Conservatively absorbs continuous/fixed variables via finite bounds, divides remaining exact
/// integer coefficients by `gcd >= 2`, and floors the RHS.
fn separate_root_gcd_cuts(mip: &MipProblem, x_lp: &[f64]) -> Vec<Cut> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    if n == 0 || m == 0 || x_lp.len() != n {
        return Vec::new();
    }
    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };
    let is_exact_int = |v: f64| -> bool { v.is_finite() && v.abs() <= 1e9 && v.fract() == 0.0 };
    let mut cuts = Vec::new();

    for i in 0..m {
        let (cols, vals) = csr.row(i);
        if cols.len() < 2 || cols.len() > 512 {
            continue;
        }
        let (r_lo, r_hi) = mip.lp.row_bounds(i);
        let dirs: [(bool, f64); 2] = [(true, r_hi), (false, r_lo)];
        for (is_le, bound) in dirs {
            if !bound.is_finite() {
                continue;
            }
            let mult = if is_le { 1.0 } else { -1.0 };
            let mut rhs = mult * bound;
            let mut int_terms: Vec<(u32, i64)> = Vec::new();
            let mut g: u64 = 0;
            let mut ok = true;

            for (&c_u32, &raw_a) in cols.iter().zip(vals.iter()) {
                let c = c_u32 as usize;
                let a = mult * raw_a;
                let lo = mip.lp.lower[c];
                let hi = mip.lp.upper[c];

                // Absorb fixed variables or singleton unit/non-integer terms conservatively.
                if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-12 {
                    rhs -= a * lo;
                    continue;
                }
                if !mip.var_types[c].is_integral() || !is_exact_int(a) {
                    // Absorb conservatively using the bound that minimizes a * x_c.
                    if a > 0.0 && lo.is_finite() {
                        rhs -= a * lo;
                    } else if a < 0.0 && hi.is_finite() {
                        rhs -= a * hi;
                    } else {
                        ok = false;
                        break;
                    }
                    continue;
                }
                let a_int = a as i64;
                if a_int == 0 {
                    continue;
                }
                let mag = a_int.unsigned_abs();
                // Try absorbing a unit-coefficient integral variable if it has a tight finite bound
                // and all remaining coefficients share gcd >= 2 (e.g. opt1217: x_0 - 4 sum y_j <= 0
                // with x_0 >= 17!).
                if mag == 1 && ((a > 0.0 && lo.is_finite()) || (a < 0.0 && hi.is_finite())) {
                    // Check if another term has |coeff| >= 2.
                    let has_gt1 = vals.iter().any(|&v| v.abs() >= 2.0);
                    if has_gt1 {
                        if a > 0.0 {
                            rhs -= a * lo;
                        } else {
                            rhs -= a * hi;
                        }
                        continue;
                    }
                }
                g = if g == 0 { mag } else { gcd_u64_ref(g, mag) };
                int_terms.push((c_u32, a_int));
            }

            if !ok || g < 2 || int_terms.is_empty() || !rhs.is_finite() {
                continue;
            }
            let g_f = g as f64;
            let scaled_rhs = rhs / g_f;
            let new_rhs = (scaled_rhs + 1e-9).floor();
            if scaled_rhs - new_rhs <= 1e-5 {
                continue;
            }
            let mut indices = Vec::with_capacity(int_terms.len());
            let mut coeffs = Vec::with_capacity(int_terms.len());
            let mut act = 0.0;
            for (col, a_int) in int_terms {
                let nc = (a_int as f64) / g_f;
                act += nc * x_lp[col as usize];
                indices.push(col);
                coeffs.push(nc);
            }
            if act > new_rhs + 1e-4 {
                let mut cut = Cut::new(indices, coeffs, new_rhs, RowSense::Le, CutKind::Mir);
                cut.canonicalize(1e-12);
                if cut.nnz() > 0 && cut.violation(x_lp) > 1e-4 {
                    cuts.push(cut);
                }
            }
        }
    }
    cuts
}

/// Runs a 1-shot globally valid single-objective refutation check at root when `base_mip` has
/// a single nonzero objective column `(obj_col, c_min)`, a verified incumbent `inc_obj`, and
/// bit-exact `RootObjGranularity`.
///
/// Proof of soundness: every feasible solution either has `obj_min > cutoff_test` (hence
/// `obj_min >= inc_min` because `cutoff_test = gran.strict_improve_cutoff(inc_min)`) or
/// satisfies `c_min * x[obj_col] + offset_min <= cutoff_test`. Refuting the latter via valid
/// cuts proves `dual_bound >= inc_obj`!
#[allow(clippy::too_many_arguments)]
fn run_root_single_obj_refutation(
    base_mip: &MipProblem,
    obj_col: usize,
    c_min: f64,
    obj_shift: f64,
    gran: RootObjGranularity,
    inc_obj: f64,
    cur_dual_bound: f64,
    tol: &Tolerances,
    deadline: Option<Instant>,
) -> (Option<f64>, u64) {
    let sense = base_mip.lp.sense;
    let inc_min = sense.sign() * inc_obj;
    let db_min = sense.sign() * cur_dual_bound;
    let cutoff_test = gran.strict_improve_cutoff(inc_min);
    if !cutoff_test.is_finite() || cutoff_test >= inc_min - 1e-9 || db_min >= cutoff_test - 1e-6 {
        return (None, 0);
    }

    let mut ref_mip = base_mip.clone();
    ref_mip.lp.ensure_csr();

    let offset_min = sense.sign() * (ref_mip.lp.obj_offset + obj_shift);
    let rhs_obj = cutoff_test - offset_min;
    let margin = 1e-7 * cutoff_test.abs().max(1.0);
    let vt = ref_mip.var_types[obj_col];

    if c_min > 0.0 {
        let raw_ub = (rhs_obj + margin) / c_min;
        let new_ub = if vt.is_integral() {
            (raw_ub + tol.int).floor()
        } else {
            raw_ub
        };
        if new_ub < ref_mip.lp.lower[obj_col] - tol.feas {
            return (Some(inc_obj), 0);
        }
        ref_mip.lp.upper[obj_col] = ref_mip.lp.upper[obj_col].min(new_ub);
    } else {
        let raw_lb = (rhs_obj + margin) / c_min;
        let new_lb = if vt.is_integral() {
            (raw_lb - tol.int).ceil()
        } else {
            raw_lb
        };
        if new_lb > ref_mip.lp.upper[obj_col] + tol.feas {
            return (Some(inc_obj), 0);
        }
        ref_mip.lp.lower[obj_col] = ref_mip.lp.lower[obj_col].max(new_lb);
    }

    let ref_start = Instant::now();
    let ref_budget_s = match remaining_time_s(deadline) {
        Some(rem) if rem <= 1e-3 => return (None, 0),
        Some(rem) => rem.min(0.06),
        None => 0.06,
    };

    let mut cfg = DualSimplexConfig::default();
    cfg.tol = *tol;
    cfg.obj_limit = Some(sense.sign() * (cutoff_test - sense.sign() * obj_shift));
    cfg.max_iterations = 2_000;
    cfg.time_limit_s = Some(ref_budget_s);

    let Ok(mut ref_solver) = DualSimplexSolver::new(&ref_mip.lp, cfg) else {
        return (None, 0);
    };

    let base_ref_mip = ref_mip.clone();
    let base_ref_rows = base_ref_mip.n_rows();
    let mut gmi_cfg = GmiConfig::default();
    gmi_cfg.logical_convention = LogicalConvention::Activity;
    gmi_cfg.max_cuts = 40;
    let mut gmi_gen = GmiGenerator::new(gmi_cfg);
    let mut mir_cfg = MirConfig::default();
    mir_cfg.max_cuts = 40;
    let mut mir_gen = MirGenerator::new(mir_cfg);
    let mut pool_cfg = CutPoolConfig::default();
    pool_cfg.max_cuts_per_round = 40;
    let mut ref_pool = CutPool::new(ref_mip.n_cols(), pool_cfg);

    let mut total_iters = 0u64;
    let mut best_lb_min = db_min;

    for _round in 0..6 {
        let elapsed = ref_start.elapsed().as_secs_f64();
        if elapsed >= ref_budget_s {
            break;
        }
        ref_solver.config_mut().time_limit_s = Some((ref_budget_s - elapsed).max(1e-4));
        let (st, sol) = ref_solver.solve_with_status();
        total_iters += ref_solver.stats().total_iters;

        match st {
            DualStatus::Infeasible | DualStatus::DualCutoff => {
                return (Some(inc_obj), total_iters);
            }
            DualStatus::Optimal => {
                let raw_lb_min = sense.sign() * (sol.obj + obj_shift);
                let lb_min = gran.round_dual_bound(raw_lb_min);
                if lb_min.is_finite() {
                    best_lb_min = best_lb_min.max(lb_min.min(inc_min));
                    if lb_min > cutoff_test + tol.opt {
                        return (Some(inc_obj), total_iters);
                    }
                }

                let mut cands = separate_root_gcd_cuts(&base_ref_mip, &sol.primal);
                if cands.is_empty() {
                    let dual_slice = if sol.dual.len() >= base_ref_rows {
                        Some(&sol.dual[..base_ref_rows])
                    } else {
                        None
                    };
                    cands.extend(mir_gen.generate(&base_ref_mip, &sol.primal, dual_slice, None));
                    cands.extend(separate_cover_cuts_with_bounds(
                        &base_ref_mip,
                        &sol.primal,
                        &base_ref_mip.lp.lower,
                        &base_ref_mip.lp.upper,
                        false,
                        &CoverConfig::default(),
                    ));
                    cands.extend(separate_zero_half_cuts_with_bounds(
                        &base_ref_mip,
                        &sol.primal,
                        &base_ref_mip.lp.lower,
                        &base_ref_mip.lp.upper,
                        false,
                        &ZeroHalfConfig::default(),
                    ));
                    let basis = ref_solver.basis();
                    let mut trows = Vec::new();
                    for (row_idx, &bv) in basis.basic_vars.iter().enumerate() {
                        let col = bv as usize;
                        if col < ref_mip.n_cols() && ref_mip.var_types[col].is_integral() {
                            let v = sol.primal[col];
                            let f = v - v.floor();
                            if f.min(1.0 - f) >= 1e-4 {
                                if let Some(tr) = ref_solver.extract_tableau_row(row_idx) {
                                    if (tr.basic_var as usize) < ref_mip.n_cols() {
                                        trows.push(GmiTableauRow::new(
                                            tr.basic_var,
                                            tr.basic_val,
                                            tr.nonbasic_vars,
                                            tr.nonbasic_coeffs,
                                        ));
                                        if trows.len() >= 32 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !trows.is_empty() {
                        cands.extend(gmi_gen.generate_from_tableau(
                            &ref_mip,
                            &sol.primal,
                            &basis,
                            &trows,
                        ));
                    }
                }

                ref_pool.add_cuts(cands);
                let sel = ref_pool.select_cuts(
                    &sol.primal,
                    &ref_mip.lp.obj,
                    &ref_mip.var_types,
                    None,
                    40,
                );
                if sel.is_empty() {
                    break;
                }
                let batch: Vec<Cut> = sel.into_iter().map(|s| s.cut).collect();
                ref_solver.add_cuts(&batch);
                append_cuts_to_mip(&mut ref_mip, &batch);
            }
            _ => break,
        }
    }

    if best_lb_min > db_min + 1e-9 {
        (Some(sense.sign() * best_lb_min), total_iters)
    } else {
        (None, total_iters)
    }
}
