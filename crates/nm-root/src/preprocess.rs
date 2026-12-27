//! Root Preprocessing Pipeline (`RootPreprocessor`):
//! Multi-round algebraic or extended presolve (`nm-presolve-ext`: equivalence aggregation,
//! clique merging, two-row sparsification, implicit integer detection) -> budgeted logical
//! probing (cliques, implications, lifted VUB/VLB, bound tightenings, binary fixings) ->
//! optional second quick presolve pass composing `ComposedUndo` cleanly -> symmetry analysis
//! (static lex/orbitope cuts + dynamic `OrbitalFixer`).

use std::time::Instant;

use nm_core::{CoreError, Cut, MipProblem, Tolerances, VarType};
use nm_presolve::{presolve, PresolveConfig, PresolveStats, PresolveStatus};
use nm_presolve_ext::{
    presolve_extended, ExtendedPresolveConfig, ExtendedPresolveStats,
};
use nm_probing::{
    probe_problem, BinaryMap, CliqueTable, ImplicationGraph, LiftedVarBound, ProbingConfig,
    ProbingStats, ProbingStatus,
};
use nm_symmetry::{analyze_symmetries, OrbitalFixer, SearchStats, SymmetryConfig, SymmetryGroup};

use crate::undo::ComposedUndo;

/// Configuration for `RootPreprocessor`.
#[derive(Debug, Clone)]
pub struct PreprocessConfig {
    /// Enable initial presolve pass.
    pub enable_presolve: bool,
    /// Use Gen 2 extended presolve (`nm-presolve-ext`: binary equivalence aggregation,
    /// clique merging, two-row sparsification, implicit integer detection) by default,
    /// falling back cleanly to algebraic `nm-presolve` when disabled.
    pub use_extended_presolve: bool,
    /// Enable binary probing, clique extraction, implication graph, and VUB/VLB lifting.
    pub enable_probing: bool,
    /// Enable second quick presolve pass when probing tightens bounds or fixes variables.
    pub enable_second_presolve: bool,
    /// Enable symmetry detection, static symmetry-breaking cuts, and dynamic `OrbitalFixer`.
    pub enable_symmetry: bool,
    /// Maximum number of static symmetry-breaking cuts to retain for root LP strengthening.
    pub max_static_symmetry_cuts: usize,
    /// Configuration for algebraic presolve pass (and fallback when `use_extended_presolve = false`).
    pub presolve: PresolveConfig,
    /// Configuration for Gen 2 extended presolve (`nm-presolve-ext`).
    pub extended_presolve: ExtendedPresolveConfig,
    /// Maximum rounds for the second quick presolve pass.
    pub second_presolve_max_rounds: usize,
    /// Configuration for logical probing.
    pub probing: ProbingConfig,
    /// Configuration for symmetry detection and breaking.
    pub symmetry: SymmetryConfig,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        let mut ext = ExtendedPresolveConfig::default();
        ext.max_outer_rounds = 3;
        ext.probing.max_rounds = 1;
        ext.probing.max_candidates = 250;
        ext.probing.max_total_prop_steps = 150_000;
        ext.probing.max_branch_prop_steps = 5_000;
        ext.probing.extend_cliques = false;
        ext.probing.detect_vub_vlb = false;
        ext.probing.run_transitive_closure = true;
        ext.probing.max_closure_edges_per_lit = 24;
        ext.probing.clique_config.max_lifted_cliques = 256;
        ext.probing.clique_config.max_pairwise_seeds = 512;

        let mut probing = ProbingConfig::default();
        probing.max_rounds = 1;
        probing.max_candidates = 250;
        probing.max_total_prop_steps = 150_000;
        probing.max_branch_prop_steps = 5_000;
        probing.max_closure_edges_per_lit = 24;
        probing.clique_config.max_lifted_cliques = 512;
        probing.clique_config.max_pairwise_seeds = 1_024;

        let mut symmetry = SymmetryConfig::default();
        symmetry.max_time_us = 25_000; // 25 ms root symmetry cap

        Self {
            enable_presolve: true,
            use_extended_presolve: true,
            enable_probing: true,
            enable_second_presolve: true,
            enable_symmetry: true,
            max_static_symmetry_cuts: 256,
            presolve: PresolveConfig::default(),
            extended_presolve: ext,
            second_presolve_max_rounds: 6,
            probing,
            symmetry,
            tol: Tolerances::default(),
        }
    }
}

/// Outcome of root preprocessing.
#[derive(Debug, Clone, PartialEq)]
pub enum PreprocessStatus {
    /// Reduced problem ready for root LP, cuts, and heuristics.
    Reduced,
    /// Preprocessing solved the problem completely to optimality.
    Solved { orig_primal: Vec<f64>, obj: f64 },
    /// Preprocessing proved the problem infeasible.
    Infeasible,
}

/// Fine-grained telemetry from `RootPreprocessor`.
#[derive(Debug, Clone, Default)]
pub struct PreprocessStats {
    pub presolve1_time_s: f64,
    pub probing_time_s: f64,
    pub presolve2_time_s: f64,
    pub symmetry_time_s: f64,
    pub presolve1: PresolveStats,
    pub extended_presolve: Option<ExtendedPresolveStats>,
    pub presolve2: Option<PresolveStats>,
    pub probing: ProbingStats,
    pub probing_bounds_applied: usize,
    pub symmetry_generators: usize,
    pub symmetry_orbits: usize,
    pub static_symmetry_cuts: usize,
    pub symmetry_fixed_zeros: usize,
    pub fell_back_from_unbounded_or_infeas: bool,
}

/// Complete output of `RootPreprocessor::run`.
#[derive(Debug, Clone)]
pub struct PreprocessOutput {
    pub status: PreprocessStatus,
    pub reduced_mip: MipProblem,
    pub undo: ComposedUndo,
    pub clique_table: CliqueTable,
    pub impl_graph: ImplicationGraph,
    pub lifted_bounds: Vec<LiftedVarBound>,
    pub impl_int: Vec<bool>,
    pub orbital_fixer: OrbitalFixer,
    pub static_symmetry_cuts: Vec<Cut>,
    pub stats: PreprocessStats,
}

/// Root preprocessing orchestrator.
pub struct RootPreprocessor;

impl RootPreprocessor {
    /// Runs the full root preprocessing pipeline on `orig_mip`.
    pub fn run(
        orig_mip: &MipProblem,
        config: &PreprocessConfig,
    ) -> Result<PreprocessOutput, CoreError> {
        orig_mip.validate()?;

        let mut stats = PreprocessStats::default();
        let mut undo = ComposedUndo::identity(orig_mip.n_cols(), orig_mip.n_rows());
        let mut current_mip = orig_mip.clone();
        let mut impl_int: Vec<bool> = vec![false; orig_mip.n_cols()];

        // ---------------------------------------------------------------------
        // Stage 1: Multi-round presolve (Gen 2 extended or algebraic fallback)
        // ---------------------------------------------------------------------
        if config.enable_presolve && orig_mip.n_cols() > 0 {
            let t0 = Instant::now();
            if config.use_extended_presolve {
                let mut ext_cfg = config.extended_presolve.clone();
                ext_cfg.presolve.tol = config.tol;
                ext_cfg.probing.tolerances = config.tol;
                // Adapt inner probing cap for very wide/dense instances so presolve stays fast.
                if orig_mip.n_cols() > 1_500 || orig_mip.nnz() > 8_000 {
                    ext_cfg.max_outer_rounds = ext_cfg.max_outer_rounds.min(2);
                    ext_cfg.probing.max_candidates = ext_cfg.probing.max_candidates.min(64);
                    ext_cfg.probing.max_total_prop_steps =
                        ext_cfg.probing.max_total_prop_steps.min(40_000);
                    ext_cfg.probing.run_transitive_closure = false;
                }
                let ext_res = presolve_extended(orig_mip, &ext_cfg)?;
                stats.presolve1_time_s = t0.elapsed().as_secs_f64();
                stats.extended_presolve = Some(ext_res.stats.clone());
                stats.presolve1.rounds = ext_res.stats.algebraic_rounds;
                stats.presolve1.orig_rows = ext_res.stats.orig_rows;
                stats.presolve1.orig_cols = ext_res.stats.orig_cols;
                stats.presolve1.orig_nnz = ext_res.stats.orig_nnz;
                stats.presolve1.reduced_rows = ext_res.stats.reduced_rows;
                stats.presolve1.reduced_cols = ext_res.stats.reduced_cols;
                stats.presolve1.reduced_nnz = ext_res.stats.reduced_nnz;

                match ext_res.status {
                    PresolveStatus::Infeasible => {
                        return Ok(Self::terminal_output(
                            PreprocessStatus::Infeasible,
                            ext_res.reduced,
                            undo,
                            stats,
                            &config.tol,
                        ));
                    }
                    PresolveStatus::Solved => {
                        undo.push_stage(ext_res.undo);
                        let (orig_primal, obj) =
                            undo.uncrush_and_verify(orig_mip, &[], &config.tol)?;
                        return Ok(Self::terminal_output(
                            PreprocessStatus::Solved { orig_primal, obj },
                            ext_res.reduced,
                            undo,
                            stats,
                            &config.tol,
                        ));
                    }
                    PresolveStatus::UnboundedOrInfeasible => {
                        stats.fell_back_from_unbounded_or_infeas = true;
                    }
                    PresolveStatus::Reduced => {
                        undo.push_stage(ext_res.undo);
                        impl_int = ext_res.impl_int;
                        current_mip = ext_res.reduced;
                    }
                }
            } else {
                let mut p1_cfg = config.presolve.clone();
                p1_cfg.tol = config.tol;
                let res1 = presolve(orig_mip, &p1_cfg)?;
                stats.presolve1_time_s = t0.elapsed().as_secs_f64();
                stats.presolve1 = res1.stats.clone();

                match res1.status {
                    PresolveStatus::Infeasible => {
                        return Ok(Self::terminal_output(
                            PreprocessStatus::Infeasible,
                            res1.reduced,
                            undo,
                            stats,
                            &config.tol,
                        ));
                    }
                    PresolveStatus::Solved => {
                        undo.push_stage(res1.undo);
                        let (orig_primal, obj) =
                            undo.uncrush_and_verify(orig_mip, &[], &config.tol)?;
                        return Ok(Self::terminal_output(
                            PreprocessStatus::Solved { orig_primal, obj },
                            res1.reduced,
                            undo,
                            stats,
                            &config.tol,
                        ));
                    }
                    PresolveStatus::UnboundedOrInfeasible => {
                        stats.fell_back_from_unbounded_or_infeas = true;
                    }
                    PresolveStatus::Reduced => {
                        undo.push_stage(res1.undo);
                        current_mip = res1.reduced;
                        impl_int = vec![false; current_mip.n_cols()];
                    }
                }
            }
        }

        // Ensure CSR is cached for probing, symmetry, and cuts.
        current_mip.lp.ensure_csr();

        // ---------------------------------------------------------------------
        // Stage 2: Budgeted binary probing, clique extraction, implication graph, VUB/VLB
        // ---------------------------------------------------------------------
        let mut clique_table = CliqueTable::new(BinaryMap::from_mip(&current_mip, &config.tol));
        let mut impl_graph = ImplicationGraph::from_mip(&current_mip, &config.tol);
        let mut lifted_bounds: Vec<LiftedVarBound> = Vec::new();
        let mut should_run_pass2 = false;

        if config.enable_probing
            && !current_mip.is_pure_lp()
            && current_mip.n_cols() > 0
            && current_mip.n_rows() > 0
        {
            let t0 = Instant::now();
            let probe_cfg = Self::adaptive_probing_config(&current_mip, config);
            let probe_res = probe_problem(&current_mip, &probe_cfg);
            stats.probing_time_s += t0.elapsed().as_secs_f64();
            stats.probing = probe_res.stats.clone();

            if probe_res.status == ProbingStatus::Infeasible {
                return Ok(Self::terminal_output(
                    PreprocessStatus::Infeasible,
                    current_mip,
                    undo,
                    stats,
                    &config.tol,
                ));
            }

            let bounds_applied = probe_res.apply_bounds_to_mip(&mut current_mip);
            stats.probing_bounds_applied = bounds_applied;
            should_run_pass2 = !probe_res.fixed_vars.is_empty() || bounds_applied > 0;

            clique_table = probe_res.clique_table;
            impl_graph = probe_res.impl_graph;
            lifted_bounds = probe_res.lifted_bounds;
        }

        // ---------------------------------------------------------------------
        // Stage 3: Second quick presolve pass if probing fixed variables or tightened bounds
        // ---------------------------------------------------------------------
        if config.enable_presolve
            && config.enable_second_presolve
            && should_run_pass2
            && current_mip.n_cols() > 0
        {
            let t0 = Instant::now();
            let mut p2_cfg = config.presolve.clone();
            p2_cfg.max_rounds = config.second_presolve_max_rounds.max(1);
            p2_cfg.tol = config.tol;
            let res2 = presolve(&current_mip, &p2_cfg)?;
            stats.presolve2_time_s = t0.elapsed().as_secs_f64();
            stats.presolve2 = Some(res2.stats.clone());

            match res2.status {
                PresolveStatus::Infeasible => {
                    return Ok(Self::terminal_output(
                        PreprocessStatus::Infeasible,
                        res2.reduced,
                        undo,
                        stats,
                        &config.tol,
                    ));
                }
                PresolveStatus::Solved => {
                    undo.push_stage(res2.undo);
                    let (orig_primal, obj) = undo.uncrush_and_verify(orig_mip, &[], &config.tol)?;
                    return Ok(Self::terminal_output(
                        PreprocessStatus::Solved { orig_primal, obj },
                        res2.reduced,
                        undo,
                        stats,
                        &config.tol,
                    ));
                }
                PresolveStatus::UnboundedOrInfeasible => {}
                PresolveStatus::Reduced => {
                    let dims_changed = res2.reduced.n_cols() < current_mip.n_cols()
                        || res2.reduced.n_rows() < current_mip.n_rows();
                    if dims_changed || res2.stats.total_reductions() > 0 {
                        // Remap impl_int flags across Stage 3 column compaction.
                        let mut new_impl_int = vec![false; res2.reduced.n_cols()];
                        for (old_j, mapped) in res2.undo.col_map.iter().enumerate() {
                            if let Some(new_j) = *mapped {
                                if old_j < impl_int.len() && (new_j as usize) < new_impl_int.len() {
                                    new_impl_int[new_j as usize] = impl_int[old_j];
                                }
                            }
                        }
                        impl_int = new_impl_int;

                        undo.push_stage(res2.undo);
                        current_mip = res2.reduced;
                        current_mip.lp.ensure_csr();

                        // If column indices changed, re-extract probing structures so CliqueTable,
                        // ImplicationGraph, and LiftedVarBound match the final column indexing.
                        if dims_changed {
                            if config.enable_probing
                                && !current_mip.is_pure_lp()
                                && current_mip.n_cols() > 0
                                && current_mip.n_rows() > 0
                            {
                                let t_re = Instant::now();
                                let mut re_cfg = Self::adaptive_probing_config(&current_mip, config);
                                re_cfg.max_rounds = 1;
                                re_cfg.max_candidates = re_cfg.max_candidates.min(150);
                                re_cfg.max_total_prop_steps =
                                    re_cfg.max_total_prop_steps.min(80_000);
                                let re_probe = probe_problem(&current_mip, &re_cfg);
                                stats.probing_time_s += t_re.elapsed().as_secs_f64();

                                if re_probe.status == ProbingStatus::Infeasible {
                                    return Ok(Self::terminal_output(
                                        PreprocessStatus::Infeasible,
                                        current_mip,
                                        undo,
                                        stats,
                                        &config.tol,
                                    ));
                                }
                                let extra = re_probe.apply_bounds_to_mip(&mut current_mip);
                                stats.probing_bounds_applied += extra;
                                clique_table = re_probe.clique_table;
                                impl_graph = re_probe.impl_graph;
                                lifted_bounds = re_probe.lifted_bounds;
                            } else {
                                let bmap = BinaryMap::from_mip(&current_mip, &config.tol);
                                clique_table = CliqueTable::new(bmap.clone());
                                impl_graph = ImplicationGraph::new(bmap);
                                lifted_bounds.clear();
                            }
                        }
                    }
                }
            }
        }

        // ---------------------------------------------------------------------
        // Stage 4: Symmetry detection, static lex/orbitope cuts, and OrbitalFixer
        // ---------------------------------------------------------------------
        let mut orbital_fixer = OrbitalFixer::new(&SymmetryGroup::empty(
            current_mip.n_cols(),
            current_mip.n_rows(),
            SearchStats::default(),
        ));
        let mut static_symmetry_cuts: Vec<Cut> = Vec::new();

        if config.enable_symmetry
            && !current_mip.is_pure_lp()
            && current_mip.n_cols() > 1
            && current_mip.n_rows() > 0
        {
            let t0 = Instant::now();
            let sym = analyze_symmetries(&current_mip, &config.symmetry)?;
            stats.symmetry_time_s = t0.elapsed().as_secs_f64();
            stats.symmetry_generators = sym.group.generators.len();
            stats.symmetry_orbits = sym.group.orbits.len();

            // Apply upper-triangle packing-orbitope zero fixings safely.
            let mut fixed_zero_cnt = 0usize;
            for &col in &sym.static_plan.fixed_zeros {
                let j = col as usize;
                if j < current_mip.n_cols()
                    && current_mip.lp.lower[j] <= 0.0 + config.tol.feas
                    && current_mip.lp.upper[j] > 0.0
                {
                    current_mip.lp.upper[j] = 0.0;
                    fixed_zero_cnt += 1;
                }
            }
            stats.symmetry_fixed_zeros = fixed_zero_cnt;

            if config.max_static_symmetry_cuts > 0 {
                for cut in sym.static_plan.cuts {
                    if static_symmetry_cuts.len() >= config.max_static_symmetry_cuts {
                        break;
                    }
                    if cut.nnz() == 1
                        && cut.rhs.abs() <= config.tol.zero
                        && cut.coeffs[0] > 0.0
                        && current_mip.lp.upper[cut.indices[0] as usize] <= config.tol.zero
                    {
                        continue;
                    }
                    static_symmetry_cuts.push(cut);
                }
            }
            stats.static_symmetry_cuts = static_symmetry_cuts.len();
            orbital_fixer = sym.orbital_fixer;
        }

        current_mip.lp.ensure_csr();
        if impl_int.len() != current_mip.n_cols() {
            impl_int.resize(current_mip.n_cols(), false);
        }

        // Exact bit-level epigraph implied-integer promotion on base rows `0..base_n_rows`.
        let base_rows = current_mip.n_rows();
        detect_epigraph_implied_integers(&mut current_mip, &mut impl_int, base_rows);

        Ok(PreprocessOutput {
            status: PreprocessStatus::Reduced,
            reduced_mip: current_mip,
            undo,
            clique_table,
            impl_graph,
            lifted_bounds,
            impl_int,
            orbital_fixer,
            static_symmetry_cuts,
            stats,
        })
    }

    /// Adapts probing budgets cleanly to problem dimensions so large/wide binary models
    /// (such as `mod010`, `air05`, `swath1`) finish probing in milliseconds rather than seconds.
    fn adaptive_probing_config(mip: &MipProblem, config: &PreprocessConfig) -> ProbingConfig {
        let mut cfg = config.probing.clone();
        cfg.tolerances = config.tol;
        let n = mip.n_cols();
        let nnz = mip.nnz();
        let has_non_binary = mip
            .var_types
            .iter()
            .any(|&vt| vt != VarType::Binary);

        if !has_non_binary || n > 2_500 {
            cfg.detect_vub_vlb = false;
        }
        if n > 1_500 || nnz > 8_000 {
            cfg.max_rounds = 1;
            cfg.max_candidates = cfg.max_candidates.min(96);
            cfg.max_total_prop_steps = cfg.max_total_prop_steps.min(60_000);
            cfg.max_branch_prop_steps = cfg.max_branch_prop_steps.min(3_000);
            cfg.extend_cliques = false;
            cfg.run_transitive_closure = false;
            cfg.clique_config.max_lifted_cliques = cfg.clique_config.max_lifted_cliques.min(128);
            cfg.clique_config.max_pairwise_seeds = cfg.clique_config.max_pairwise_seeds.min(256);
        } else if n > 500 || nnz > 3_000 {
            cfg.max_rounds = 1;
            cfg.max_candidates = cfg.max_candidates.min(180);
            cfg.max_total_prop_steps = cfg.max_total_prop_steps.min(120_000);
            cfg.max_branch_prop_steps = cfg.max_branch_prop_steps.min(4_000);
            cfg.clique_config.max_lifted_cliques = cfg.clique_config.max_lifted_cliques.min(256);
            cfg.clique_config.max_pairwise_seeds = cfg.clique_config.max_pairwise_seeds.min(512);
        }
        cfg
    }

    fn terminal_output(
        status: PreprocessStatus,
        reduced_mip: MipProblem,
        undo: ComposedUndo,
        stats: PreprocessStats,
        tol: &Tolerances,
    ) -> PreprocessOutput {
        let n_cols = reduced_mip.n_cols();
        let bmap = BinaryMap::from_mip(&reduced_mip, tol);
        let orbital_fixer = OrbitalFixer::new(&SymmetryGroup::empty(
            n_cols,
            reduced_mip.n_rows(),
            SearchStats::default(),
        ));
        PreprocessOutput {
            status,
            reduced_mip,
            undo,
            clique_table: CliqueTable::new(bmap.clone()),
            impl_graph: ImplicationGraph::new(bmap),
            lifted_bounds: Vec::new(),
            impl_int: vec![false; n_cols],
            orbital_fixer,
            static_symmetry_cuts: Vec::new(),
            stats,
        }
    }
}

/// Exact provable objective granularity `(offset_min, step)` in canonical minimization space.
///
/// Guarantees that every optimal solution of the MIP has minimization objective
/// `offset_min + k * step` for some integer `k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RootObjGranularity {
    pub offset_min: f64,
    pub step: f64,
}

impl RootObjGranularity {
    /// Safely rounds a valid LP lower bound `lb_min` up to the next valid objective grid point
    /// only when `lb_min > k * step + offset_min + eps` (with `eps >= 1e-7`, never rounding
    /// tiny floating-point simplex noise such as `+1e-12` at `0.0` up to `1.0`).
    #[inline]
    pub fn round_dual_bound(&self, lb_min: f64) -> f64 {
        if !lb_min.is_finite() || self.step <= 0.0 {
            return lb_min;
        }
        let eps = 1e-7 * self.step.max(1.0) + 1e-11 * lb_min.abs();
        let k = ((lb_min - self.offset_min - eps) / self.step).ceil();
        let rounded = self.offset_min + k * self.step;
        rounded.max(lb_min)
    }

    /// Computes the tightest valid upper bound (in minimization space) that any solution
    /// strictly improving upon `incumbent_min` must satisfy.
    #[inline]
    pub fn strict_improve_cutoff(&self, incumbent_min: f64) -> f64 {
        if !incumbent_min.is_finite() || self.step <= 0.0 {
            return incumbent_min;
        }
        let eps = 1e-7 * self.step.max(1.0) + 1e-11 * incumbent_min.abs();
        let k = ((incumbent_min - self.offset_min - eps) / self.step).floor();
        self.offset_min + k * self.step
    }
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
        return 0;
    }
    (a / gcd_u64(a, b)).saturating_mul(b)
}

/// Bit-exact epigraph implied-integer detection on base formulation rows `0..base_n_rows`.
///
/// Promotes a `VarType::Continuous` variable `z` to `VarType::Integer` ONLY when it is
/// mathematically provable (using exact bit checks `c == 0.0`, `v.fract() == 0.0`,
/// `a_iz.abs() == 1.0`, never loose tolerances) that for every feasible assignment to the
/// other variables, the optimal value of `z` is an exact integer.
pub fn detect_epigraph_implied_integers(
    mip: &mut MipProblem,
    impl_int: &mut [bool],
    base_n_rows: usize,
) -> usize {
    let n = mip.n_cols();
    let scan_rows = base_n_rows.min(mip.n_rows());
    if n == 0 || scan_rows == 0 || mip.is_pure_lp() {
        return 0;
    }
    mip.lp.ensure_csr();
    let Some(csr) = mip.lp.csr().cloned() else {
        return 0;
    };
    let sense_sign = mip.lp.sense.sign();
    let is_exact_int = |v: f64| -> bool { v.is_finite() && v.abs() <= 1e12 && v.fract() == 0.0 };

    let mut promoted = Vec::new();
    for z in 0..n {
        if mip.var_types[z] != VarType::Continuous {
            continue;
        }
        let c_min = sense_sign * mip.lp.obj[z];
        if c_min == 0.0 {
            continue;
        }
        let maximizing_z = c_min < 0.0;
        if maximizing_z {
            if mip.lp.upper[z].is_finite() && !is_exact_int(mip.lp.upper[z]) {
                continue;
            }
        } else if mip.lp.lower[z].is_finite() && !is_exact_int(mip.lp.lower[z]) {
            continue;
        }

        let (col_rows, col_vals) = mip.lp.csc.col(z);
        if col_rows.is_empty() {
            continue;
        }

        let mut all_valid = true;
        let mut seen_base_rows = 0usize;
        for (&r_u32, &a_iz) in col_rows.iter().zip(col_vals.iter()) {
            let r = r_u32 as usize;
            if r >= scan_rows {
                continue;
            }
            seen_base_rows += 1;
            if a_iz.abs() != 1.0 {
                all_valid = false;
                break;
            }
            let (r_lo, r_hi) = mip.lp.row_bounds(r);
            let bound_val = if maximizing_z {
                if a_iz > 0.0 {
                    if r_lo.is_finite() || !r_hi.is_finite() {
                        all_valid = false;
                        break;
                    }
                    r_hi
                } else {
                    if r_hi.is_finite() || !r_lo.is_finite() {
                        all_valid = false;
                        break;
                    }
                    r_lo
                }
            } else if a_iz > 0.0 {
                if r_hi.is_finite() || !r_lo.is_finite() {
                    all_valid = false;
                    break;
                }
                r_lo
            } else {
                if r_lo.is_finite() || !r_hi.is_finite() {
                    all_valid = false;
                    break;
                }
                r_hi
            };

            if !is_exact_int(bound_val) {
                all_valid = false;
                break;
            }

            let (r_cols, r_vals) = csr.row(r);
            for (&c_u32, &v) in r_cols.iter().zip(r_vals.iter()) {
                let c = c_u32 as usize;
                if c == z {
                    continue;
                }
                if !mip.var_types[c].is_integral() || !is_exact_int(v) {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                break;
            }
        }

        if all_valid && seen_base_rows > 0 {
            promoted.push(z);
        }
    }

    let count = promoted.len();
    for z in promoted {
        mip.var_types[z] = VarType::Integer;
        if z < impl_int.len() {
            impl_int[z] = true;
        }
    }
    count
}

/// Bit-exact objective granularity detection on base formulation rows `0..base_n_rows`:
/// 1. All-integral objective with exact integer coefficients (`step = gcd(|c_j|)`).
/// 2. Single continuous optimizing epigraph variable `z` bounded ONLY on its optimizing side
///    by exact linear combinations of integral variables and equality-defined scaled integers
///    `q_y * y + sum a_k x_k == b` (strict exact bit checks: `c == 0.0`, `v.fract() == 0.0`,
///    `r_hi == r_lo`).
pub fn compute_root_obj_granularity(
    mip: &MipProblem,
    base_n_rows: usize,
    extra_obj_shift: f64,
) -> Option<RootObjGranularity> {
    let n = mip.n_cols();
    if n == 0 || mip.is_pure_lp() {
        return None;
    }
    let scan_rows = base_n_rows.min(mip.n_rows());
    let sense_sign = mip.lp.sense.sign();
    let offset_min = sense_sign * (mip.lp.obj_offset + extra_obj_shift);
    if !offset_min.is_finite() {
        return None;
    }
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
        return Some(RootObjGranularity {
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
    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    // Pass A: compute exact denominator `denom[j]` (`0` = unknown continuous).
    let mut denom = vec![0u64; n];
    for j in 0..n {
        if mip.var_types[j].is_integral() {
            denom[j] = 1;
        }
    }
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

    // Pass B: verify `z` is strictly an optimizing epigraph over known-denominator variables.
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
        Some(RootObjGranularity { offset_min, step })
    } else {
        None
    }
}
