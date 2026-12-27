//! Gen 2 multi-stage fused MILP presolve extensions (`nm-presolve-ext`) with 100% exact postsolve.
//!
//! Pure Rust, zero external crate dependencies (`nm-core`, `nm-presolve`, `nm-probing`, and `std`).
//!
//! Modules:
//! - [`equiv_agg`]: Binary equivalence aggregation (`x_k = x_j`, `x_k = 1 - x_j`) via parity DSU
//!   with safe duplicate merging and exact `UndoOp::DoubletonEq` postsolve.
//! - [`clique_merge`]: Maximal clique merging / set-packing strengthening via
//!   `nm_probing::CliqueTable::extend_cliques`.
//! - [`implint`]: Iterative O(nnz) implicit integer detection and optional bound tightening /
//!   `VarType` upgrading for stronger GMI/MIR cuts.
//! - [`sparsify`]: Budgeted two-row sparsification (`r2' = r2 - alpha * r1`) with strict dynamic
//!   range (`<= 1e4`) and cancellation guards.

pub mod clique_merge;
pub mod equiv_agg;
pub mod implint;
pub mod sparsify;

use nm_core::{
    CoreError, LpSolution, MipProblem, MipSolution, PresolvePostsolve, Tolerances, UndoOp,
    UndoStack,
};
use nm_presolve::{
    presolve, verify_postsolve, PostsolveCheck, PostsolveVerifyError, PresolveConfig,
    PresolveResult, PresolveStats, PresolveStatus,
};
use nm_probing::{probe_problem, ProbingConfig, ProbingStatus};

pub use clique_merge::{
    merge_cliques, merge_cliques_with_table, CliqueMergeConfig, CliqueMergeResult, CliqueMergeStats,
};
pub use equiv_agg::{aggregate_equivalences, EquivAggConfig, EquivAggResult, EquivAggStats};
pub use implint::{
    apply_impl_int, detect_impl_int, upgrade_impl_int_vars, ImplIntConfig, ImplIntResult,
    ImplIntStats,
};
pub use sparsify::{sparsify, SparsifyConfig, SparsifyResult, SparsifyStats};

/// Configuration for the fused fixed-point extended presolve driver.
#[derive(Debug, Clone)]
pub struct ExtendedPresolveConfig {
    /// Maximum outer fixed-point rounds alternating algebraic presolve, probing, clique merging,
    /// binary equivalence aggregation, two-row sparsification, and implicit integer detection.
    pub max_outer_rounds: usize,
    /// Enable binary probing pass (bound tightenings, conflicts, cliques, equivalences).
    pub enable_probing: bool,
    /// Enable binary equivalence aggregation pass.
    pub enable_equiv_agg: bool,
    /// Enable maximal clique merging / set-packing strengthening pass.
    pub enable_clique_merge: bool,
    /// Enable two-row sparsification pass.
    pub enable_sparsify: bool,
    /// Enable implicit integer detection pass.
    pub enable_implint: bool,
    /// Skip probing if reduced matrix nnz exceeds this budget cap.
    pub max_probing_nnz: usize,
    /// Algebraic presolve configuration.
    pub presolve: PresolveConfig,
    /// Probing configuration used inside each outer round.
    pub probing: ProbingConfig,
    /// Binary equivalence aggregation configuration.
    pub equiv_agg: EquivAggConfig,
    /// Clique merging configuration.
    pub clique_merge: CliqueMergeConfig,
    /// Two-row sparsification configuration.
    pub sparsify: SparsifyConfig,
    /// Implicit integer detection configuration.
    pub implint: ImplIntConfig,
}

impl Default for ExtendedPresolveConfig {
    fn default() -> Self {
        let mut probing = ProbingConfig::default();
        // Outer fixed-point loop already iterates across rounds, so 1 inner probing round
        // with tight deterministic budgets gives strong reductions quickly.
        // Clique extension is deferred to `clique_merge` so it only runs when mergeable
        // set-packing rows are present, and VUB/VLB cut lifting is disabled during presolve
        // (avoids quadratic lifted-bound scans on large dense instances like swath1).
        probing.max_rounds = 1;
        probing.max_candidates = 1_000;
        probing.max_total_prop_steps = 500_000;
        probing.max_branch_prop_steps = 25_000;
        probing.extend_cliques = false;
        probing.detect_vub_vlb = false;
        probing.clique_config.max_lifted_cliques = 512;
        probing.clique_config.max_pairwise_seeds = 1_024;
        probing.clique_config.tolerances.zero = 0.0;

        Self {
            max_outer_rounds: 4,
            enable_probing: true,
            enable_equiv_agg: true,
            enable_clique_merge: true,
            enable_sparsify: true,
            enable_implint: true,
            max_probing_nnz: 500_000,
            presolve: PresolveConfig::default(),
            probing,
            equiv_agg: EquivAggConfig::default(),
            clique_merge: CliqueMergeConfig::default(),
            sparsify: SparsifyConfig::default(),
            implint: ImplIntConfig::default(),
        }
    }
}

/// Aggregated statistics across all stages of extended presolve.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExtendedPresolveStats {
    pub outer_rounds: usize,
    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub reduced_rows: usize,
    pub reduced_cols: usize,
    pub reduced_nnz: usize,
    pub algebraic_rounds: usize,
    pub algebraic_reductions: usize,
    pub probing_runs: usize,
    pub probing_fixed_vars: usize,
    pub probing_bound_tightenings: usize,
    pub equiv_vars_aggregated: usize,
    pub equiv_empty_rows_removed: usize,
    pub cliques_merged: usize,
    pub clique_single_rows_lifted: usize,
    pub clique_rows_subsumed: usize,
    pub sparsify_ops: usize,
    pub sparsify_nnz_removed: usize,
    pub impl_int_detected: usize,
    pub impl_int_bounds_tightened: usize,
    pub impl_int_upgraded: usize,
}

/// Unified result of the Gen 2 fused extended presolver with exact composed postsolve.
#[derive(Debug, Clone)]
pub struct ExtendedPresolveResult {
    pub status: PresolveStatus,
    pub reduced: MipProblem,
    /// Composed exact undo stack mapping `reduced` back to the original problem space.
    pub undo: UndoStack,
    /// Per-column implicit integer metadata for `reduced` (`true` iff continuous and proven integral).
    pub impl_int: Vec<bool>,
    pub stats: ExtendedPresolveStats,
}

impl ExtendedPresolveResult {
    /// Uncrushes a reduced-space primal vector into the exact original-space primal vector.
    pub fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError> {
        if reduced_primal.len() != self.reduced.n_cols() {
            return Err(CoreError::DimensionMismatch {
                context: "ExtendedPresolveResult::uncrush_primal",
                expected: self.reduced.n_cols(),
                actual: reduced_primal.len(),
            });
        }
        self.undo.uncrush_primal(reduced_primal)
    }

    /// Uncrushes a reduced LP solution into the exact original-space LP solution.
    pub fn uncrush_lp(&self, reduced: &LpSolution) -> Result<LpSolution, CoreError> {
        self.undo.uncrush_lp(reduced)
    }

    /// Uncrushes a reduced MIP solution into the exact original-space MIP solution.
    pub fn uncrush_mip(&self, reduced: &MipSolution) -> Result<MipSolution, CoreError> {
        self.undo.uncrush_mip(reduced)
    }

    /// Converts this result into a standard `nm_presolve::PresolveResult` for downstream tooling.
    pub fn to_presolve_result(&self) -> PresolveResult {
        let mut pstats = PresolveStats::default();
        pstats.rounds = self.stats.algebraic_rounds;
        pstats.orig_rows = self.stats.orig_rows;
        pstats.orig_cols = self.stats.orig_cols;
        pstats.orig_nnz = self.stats.orig_nnz;
        pstats.reduced_rows = self.stats.reduced_rows;
        pstats.reduced_cols = self.stats.reduced_cols;
        pstats.reduced_nnz = self.stats.reduced_nnz;
        PresolveResult {
            status: self.status,
            reduced: self.reduced.clone(),
            undo: self.undo.clone(),
            stats: pstats,
        }
    }
}

impl PresolvePostsolve for ExtendedPresolveResult {
    fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError> {
        ExtendedPresolveResult::uncrush_primal(self, reduced_primal)
    }

    fn uncrush_lp(&self, reduced: &LpSolution) -> Result<LpSolution, CoreError> {
        self.undo.uncrush_lp(reduced)
    }

    fn uncrush_mip(&self, reduced: &MipSolution) -> Result<MipSolution, CoreError> {
        self.undo.uncrush_mip(reduced)
    }
}

/// Verifies that a feasible primal solution `reduced_primal` of `result.reduced` uncrushes
/// via `result.uncrush_primal` to a feasible primal solution of `orig` with identical objective.
pub fn verify_extended_postsolve(
    orig: &MipProblem,
    result: &ExtendedPresolveResult,
    reduced_primal: &[f64],
    tol: &Tolerances,
) -> Result<PostsolveCheck, PostsolveVerifyError> {
    let as_presolve = result.to_presolve_result();
    verify_postsolve(orig, &as_presolve, reduced_primal, tol)
}

/// Runs the fused extended presolver with default configuration.
pub fn presolve_extended_default(
    problem: &MipProblem,
) -> Result<ExtendedPresolveResult, CoreError> {
    presolve_extended(problem, &ExtendedPresolveConfig::default())
}

/// Runs the fused fixed-point extended presolve pipeline on `problem`:
/// alternates `nm_presolve` <-> `sparsify` <-> `nm_probing` <-> `clique_merge` <->
/// `equiv_agg` <-> `implint` with strict budget caps and exact composed postsolve.
pub fn presolve_extended(
    problem: &MipProblem,
    config: &ExtendedPresolveConfig,
) -> Result<ExtendedPresolveResult, CoreError> {
    problem.validate()?;
    let orig_m = problem.n_rows();
    let orig_n = problem.n_cols();

    let mut stats = ExtendedPresolveStats {
        orig_rows: orig_m,
        orig_cols: orig_n,
        orig_nnz: problem.nnz(),
        ..ExtendedPresolveStats::default()
    };

    let mut cur = problem.clone();
    let mut cur_col_to_orig: Vec<usize> = (0..orig_n).collect();
    let mut cur_row_to_orig: Vec<Option<usize>> = (0..orig_m).map(Some).collect();
    let mut composed_ops: Vec<UndoOp> = Vec::new();

    let finalize = |status: PresolveStatus,
                    reduced: MipProblem,
                    col_to_orig: &[usize],
                    row_to_orig: &[Option<usize>],
                    ops: Vec<UndoOp>,
                    impl_int: Vec<bool>,
                    mut stats: ExtendedPresolveStats|
     -> Result<ExtendedPresolveResult, CoreError> {
        let mut final_col_map = vec![None; orig_n];
        for (cur_j, &orig_j) in col_to_orig.iter().enumerate() {
            final_col_map[orig_j] = Some(cur_j as u32);
        }
        let mut final_row_map = vec![None; orig_m];
        for (cur_i, &orig_opt) in row_to_orig.iter().enumerate() {
            if let Some(orig_i) = orig_opt {
                final_row_map[orig_i] = Some(cur_i as u32);
            }
        }
        let mut undo = UndoStack::new(orig_n, orig_m);
        undo.set_maps(final_col_map, final_row_map)?;
        undo.ops = ops;

        stats.reduced_rows = reduced.n_rows();
        stats.reduced_cols = reduced.n_cols();
        stats.reduced_nnz = reduced.nnz();

        let final_status = match status {
            PresolveStatus::Reduced if reduced.n_cols() == 0 && reduced.n_rows() == 0 => {
                PresolveStatus::Solved
            }
            other => other,
        };

        Ok(ExtendedPresolveResult {
            status: final_status,
            reduced,
            undo,
            impl_int,
            stats,
        })
    };

    let mut last_round_changed = false;

    for outer in 0..config.max_outer_rounds.max(1) {
        stats.outer_rounds = outer + 1;
        let mut round_changed = false;

        // Stage 1: Algebraic multi-round presolve (`nm-presolve`).
        let pres = presolve(&cur, &config.presolve)?;
        stats.algebraic_rounds += pres.stats.rounds;
        stats.algebraic_reductions += pres.stats.total_reductions();
        compose_stage(
            &mut cur_col_to_orig,
            &mut cur_row_to_orig,
            &mut composed_ops,
            &pres.undo,
            pres.reduced.n_cols(),
            pres.reduced.n_rows(),
        );
        cur = pres.reduced;

        if pres.status != PresolveStatus::Reduced {
            let impl_int = vec![false; cur.n_cols()];
            return finalize(
                pres.status,
                cur,
                &cur_col_to_orig,
                &cur_row_to_orig,
                composed_ops,
                impl_int,
                stats,
            );
        }

        if outer > 0 && pres.stats.total_reductions() > 0 {
            round_changed = true;
        }

        // Stage 2: Two-row sparsification (`r2' = r2 - alpha * r1`).
        if config.enable_sparsify && cur.n_rows() >= 2 && cur.n_cols() > 0 {
            let sp = sparsify(&cur, &config.sparsify)?;
            stats.sparsify_ops += sp.stats.sparsifications_applied;
            stats.sparsify_nnz_removed += sp.stats.nnz_removed;
            if sp.infeasible {
                let impl_int = vec![false; cur.n_cols()];
                return finalize(
                    PresolveStatus::Infeasible,
                    cur,
                    &cur_col_to_orig,
                    &cur_row_to_orig,
                    composed_ops,
                    impl_int,
                    stats,
                );
            }
            if sp.stats.sparsifications_applied > 0 {
                apply_row_map(&mut cur_row_to_orig, &sp.row_map, sp.reduced.n_rows());
                cur = sp.reduced;
                round_changed = true;
            }
        }

        // Stage 3: Logical probing (`nm-probing`), followed immediately by clique merging
        // and binary equivalence aggregation in the exact same column space.
        let has_binary_candidates = has_any_binary(&cur, &config.probing.tolerances);
        let mut probing_equivalences = Vec::new();
        let mut probing_table_and_graph = None;

        if config.enable_probing
            && has_binary_candidates
            && cur.nnz() <= config.max_probing_nnz
            && cur.n_cols() > 0
            && cur.n_rows() > 0
        {
            let mut probe_cfg = config.probing.clone();
            // Ensure tiny nonzero coefficients on unbounded vars are never silently skipped
            // during clique extraction.
            probe_cfg.clique_config.tolerances.zero = 0.0;
            let pres_probe = probe_problem(&cur, &probe_cfg);
            stats.probing_runs += 1;
            if pres_probe.status == ProbingStatus::Infeasible {
                let impl_int = vec![false; cur.n_cols()];
                return finalize(
                    PresolveStatus::Infeasible,
                    cur,
                    &cur_col_to_orig,
                    &cur_row_to_orig,
                    composed_ops,
                    impl_int,
                    stats,
                );
            }
            let tightened = pres_probe.apply_bounds_to_mip(&mut cur);
            stats.probing_fixed_vars += pres_probe.stats.fixed_vars;
            stats.probing_bound_tightenings += tightened;
            if tightened > 0 {
                // Verify tightened bounds remain consistent.
                for j in 0..cur.n_cols() {
                    if cur.lp.lower[j] > cur.lp.upper[j] + config.presolve.tol.feas {
                        let impl_int = vec![false; cur.n_cols()];
                        return finalize(
                            PresolveStatus::Infeasible,
                            cur,
                            &cur_col_to_orig,
                            &cur_row_to_orig,
                            composed_ops,
                            impl_int,
                            stats,
                        );
                    }
                }
                round_changed = true;
            }
            probing_equivalences = pres_probe.equivalences;
            probing_table_and_graph = Some((pres_probe.clique_table, pres_probe.impl_graph));
        }

        // Stage 4: Maximal clique merging / set-packing strengthening.
        if config.enable_clique_merge && has_binary_candidates && cur.n_rows() >= 2 {
            let cm = if let Some((mut table, ig)) = probing_table_and_graph {
                merge_cliques_with_table(&cur, &mut table, &ig, &config.clique_merge)?
            } else {
                merge_cliques(&cur, &config.clique_merge)?
            };
            if cm.infeasible {
                let impl_int = vec![false; cur.n_cols()];
                return finalize(
                    PresolveStatus::Infeasible,
                    cur,
                    &cur_col_to_orig,
                    &cur_row_to_orig,
                    composed_ops,
                    impl_int,
                    stats,
                );
            }
            if cm.stats.cliques_merged > 0 || cm.stats.single_rows_lifted > 0 {
                stats.cliques_merged += cm.stats.cliques_merged;
                stats.clique_single_rows_lifted += cm.stats.single_rows_lifted;
                stats.clique_rows_subsumed += cm.stats.rows_subsumed;
                apply_row_map(&mut cur_row_to_orig, &cm.row_map, cm.reduced.n_rows());
                cur = cm.reduced;
                round_changed = true;
            }
        }

        // Stage 5: Binary equivalence aggregation.
        if config.enable_equiv_agg && !probing_equivalences.is_empty() {
            let ea = aggregate_equivalences(&cur, &probing_equivalences, &config.equiv_agg)?;
            if ea.infeasible {
                let impl_int = vec![false; cur.n_cols()];
                return finalize(
                    PresolveStatus::Infeasible,
                    cur,
                    &cur_col_to_orig,
                    &cur_row_to_orig,
                    composed_ops,
                    impl_int,
                    stats,
                );
            }
            if ea.stats.vars_aggregated > 0 {
                stats.equiv_vars_aggregated += ea.stats.vars_aggregated;
                stats.equiv_empty_rows_removed += ea.stats.empty_rows_removed;
                compose_stage(
                    &mut cur_col_to_orig,
                    &mut cur_row_to_orig,
                    &mut composed_ops,
                    &ea.undo,
                    ea.reduced.n_cols(),
                    ea.reduced.n_rows(),
                );
                cur = ea.reduced;
                round_changed = true;
            }
        }

        // Stage 6: Implicit integer detection (bound tightening + optional upgrade).
        if config.enable_implint && cur.n_rows() > 0 && cur.n_cols() > 0 {
            let ii = apply_impl_int(&mut cur, &config.implint);
            if ii.infeasible {
                let impl_int = vec![false; cur.n_cols()];
                return finalize(
                    PresolveStatus::Infeasible,
                    cur,
                    &cur_col_to_orig,
                    &cur_row_to_orig,
                    composed_ops,
                    impl_int,
                    stats,
                );
            }
            stats.impl_int_bounds_tightened += ii.stats.bounds_tightened;
            stats.impl_int_upgraded += ii.stats.upgraded;
            if ii.stats.bounds_tightened > 0 || ii.stats.upgraded > 0 {
                round_changed = true;
            }
        }

        last_round_changed = round_changed;
        if !round_changed {
            break;
        }
    }

    // Final algebraic cleanup pass if the last outer round modified the problem.
    if last_round_changed && cur.n_cols() > 0 {
        let pres = presolve(&cur, &config.presolve)?;
        stats.algebraic_rounds += pres.stats.rounds;
        stats.algebraic_reductions += pres.stats.total_reductions();
        compose_stage(
            &mut cur_col_to_orig,
            &mut cur_row_to_orig,
            &mut composed_ops,
            &pres.undo,
            pres.reduced.n_cols(),
            pres.reduced.n_rows(),
        );
        cur = pres.reduced;
        if pres.status != PresolveStatus::Reduced {
            let impl_int = vec![false; cur.n_cols()];
            return finalize(
                pres.status,
                cur,
                &cur_col_to_orig,
                &cur_row_to_orig,
                composed_ops,
                impl_int,
                stats,
            );
        }
    }

    // Compute final implicit-integer metadata aligned with the returned `reduced` problem.
    let final_impl_int = if config.enable_implint && cur.n_rows() > 0 && cur.n_cols() > 0 {
        let ii = detect_impl_int(&cur, &config.implint);
        stats.impl_int_detected = ii.stats.detected;
        ii.impl_int
    } else {
        vec![false; cur.n_cols()]
    };

    finalize(
        PresolveStatus::Reduced,
        cur,
        &cur_col_to_orig,
        &cur_row_to_orig,
        composed_ops,
        final_impl_int,
        stats,
    )
}

#[inline]
fn has_any_binary(mip: &MipProblem, tol: &Tolerances) -> bool {
    for j in 0..mip.n_cols() {
        if mip.var_types[j].is_integral() {
            let lb = mip.lp.lower[j];
            let ub = mip.lp.upper[j];
            if lb.is_finite()
                && ub.is_finite()
                && lb >= -tol.int
                && ub <= 1.0 + tol.int
                && lb <= ub + tol.feas
            {
                return true;
            }
        }
    }
    false
}

/// Composes a stage's `UndoStack` (indexed in current space) into the accumulated original-space
/// `composed_ops` and updates `cur_col_to_orig` and `cur_row_to_orig`.
fn compose_stage(
    cur_col_to_orig: &mut Vec<usize>,
    cur_row_to_orig: &mut Vec<Option<usize>>,
    composed_ops: &mut Vec<UndoOp>,
    stage_undo: &UndoStack,
    next_n_cols: usize,
    next_n_rows: usize,
) {
    for op in &stage_undo.ops {
        let remapped = match op {
            UndoOp::FixedVar { col, value } => UndoOp::FixedVar {
                col: cur_col_to_orig[*col as usize] as u32,
                value: *value,
            },
            UndoOp::SubstitutedVar {
                col,
                rhs,
                pivot_coeff,
                indices,
                coeffs,
            } => UndoOp::SubstitutedVar {
                col: cur_col_to_orig[*col as usize] as u32,
                rhs: *rhs,
                pivot_coeff: *pivot_coeff,
                indices: indices
                    .iter()
                    .map(|&idx| cur_col_to_orig[idx as usize] as u32)
                    .collect(),
                coeffs: coeffs.clone(),
            },
            UndoOp::DoubletonEq {
                col_elim,
                col_keep,
                scale,
                shift,
            } => UndoOp::DoubletonEq {
                col_elim: cur_col_to_orig[*col_elim as usize] as u32,
                col_keep: cur_col_to_orig[*col_keep as usize] as u32,
                scale: *scale,
                shift: *shift,
            },
            UndoOp::MergedParallelCols {
                col_elim,
                col_keep,
                ratio,
                lower_elim,
                upper_elim,
                lower_keep,
                upper_keep,
            } => UndoOp::MergedParallelCols {
                col_elim: cur_col_to_orig[*col_elim as usize] as u32,
                col_keep: cur_col_to_orig[*col_keep as usize] as u32,
                ratio: *ratio,
                lower_elim: *lower_elim,
                upper_elim: *upper_elim,
                lower_keep: *lower_keep,
                upper_keep: *upper_keep,
            },
            UndoOp::ScaledCol { col, factor } => UndoOp::ScaledCol {
                col: cur_col_to_orig[*col as usize] as u32,
                factor: *factor,
            },
            UndoOp::FlippedCol { col, offset } => UndoOp::FlippedCol {
                col: cur_col_to_orig[*col as usize] as u32,
                offset: *offset,
            },
            UndoOp::ShiftedObj { delta } => UndoOp::ShiftedObj { delta: *delta },
            UndoOp::TightenedBound {
                col,
                old_lower,
                old_upper,
            } => UndoOp::TightenedBound {
                col: cur_col_to_orig[*col as usize] as u32,
                old_lower: *old_lower,
                old_upper: *old_upper,
            },
            UndoOp::Custom {
                tag,
                indices,
                payload,
            } => UndoOp::Custom {
                tag: *tag,
                indices: indices
                    .iter()
                    .map(|&idx| cur_col_to_orig[idx as usize] as u32)
                    .collect(),
                payload: payload.clone(),
            },
        };
        composed_ops.push(remapped);
    }

    let mut next_col_to_orig = vec![0usize; next_n_cols];
    for (cur_j, mapped) in stage_undo.col_map.iter().enumerate() {
        if let Some(next_j) = *mapped {
            next_col_to_orig[next_j as usize] = cur_col_to_orig[cur_j];
        }
    }
    *cur_col_to_orig = next_col_to_orig;

    apply_row_map(cur_row_to_orig, &stage_undo.row_map, next_n_rows);
}

fn apply_row_map(
    cur_row_to_orig: &mut Vec<Option<usize>>,
    row_map: &[Option<u32>],
    next_n_rows: usize,
) {
    let mut next_row_to_orig = vec![None; next_n_rows];
    for (cur_i, mapped) in row_map.iter().enumerate() {
        if let Some(next_i) = *mapped {
            next_row_to_orig[next_i as usize] = cur_row_to_orig[cur_i];
        }
    }
    *cur_row_to_orig = next_row_to_orig;
}

#[cfg(test)]
mod tests;
