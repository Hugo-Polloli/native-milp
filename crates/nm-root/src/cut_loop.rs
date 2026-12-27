//! Multi-Round Root Cutting-Plane Loop (`RootCutLoop`) and Root Reduced-Cost Fixing.
//!
//! At each root cut round:
//! 1. Extracts simplex tableau rows for fractional basic integer variables -> GMI cuts
//!    (`LogicalConvention::Activity`) + Strong CG / Strengthened Tableau Aggregation cuts
//!    (`nm-cuts-adv`) + c-MIR cuts (fed with VUB/VLB from `nm-probing`).
//! 2. Runs combinatorial and advanced separators: Lifted Knapsack Cover, Clique Cuts (backed by
//!    `CliqueTable` + `ImplicationGraph`), Zero-Half cuts, Generalized Flow Cover cuts, and
//!    Implied Bound / Probing cuts (`nm-cuts-adv`).
//! 3. Filters and scores all candidates through `CutPool` (efficacy, directed cutoff distance,
//!    objective parallelism, integer support, orthogonality `|cos| <= 0.90`, dynamic range guard).
//! 4. Appends the top cut batch to both `DualSimplexSolver` and `working_mip` and warm-reoptimizes.
//! 5. Runs fast rounding heuristics after every round and checks LP integrality.
//! 6. Applies sense-aware Root Reduced-Cost Fixing whenever an incumbent exists.

use std::time::Instant;

use nm_core::{
    Basis, BasisStatus, CscMatrix, CsrMatrix, Cut, LpSolution, LpStatus, MipProblem, RowSense,
    Sense, Tolerances,
};
use nm_cuts_adv::{
    AdvCutConfig, FlowCoverGenerator, ImpliedBoundGenerator, StrongCgGenerator,
};
use nm_cuts_comb::{
    separate_clique_cuts_from_graph, separate_cover_cuts_with_bounds,
    separate_zero_half_cuts_with_bounds, BinaryLit, CliqueConfig, ConflictGraph, CoverConfig,
    CutId, CutPool, CutPoolConfig, ZeroHalfConfig,
};
use nm_cuts_gmi::{
    GmiConfig, GmiGenerator, LogicalConvention, MirConfig, MirGenerator,
    TableauRow as GmiTableauRow, VarBound, VarBoundKind, VarBoundTable,
};
use nm_heur_fast::{is_better_obj, polish_and_verify, run_rounding_suite, RoundingConfig};
use nm_probing::{BoundType, CliqueTable, ImplicationGraph, LiftedVarBound};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};

use crate::preprocess::RootObjGranularity;
use crate::undo::ComposedUndo;
use crate::RootIncumbent;

/// Configuration for the root cutting-plane loop (`RootCutLoop`).
#[derive(Debug, Clone)]
pub struct CutLoopConfig {
    /// Maximum number of root cutting-plane rounds (default `16`).
    pub max_rounds: usize,
    /// Maximum cuts added per round (default `100`).
    pub max_cuts_per_round: usize,
    /// Hard cap on total root cuts added across all rounds (default `1200`).
    pub max_total_cuts: usize,
    /// Maximum fractional basic integer tableau rows extracted per round for GMI/StrongCG.
    pub max_tableau_rows_per_round: usize,
    /// Relative bound improvement threshold below which a round counts as stalled (default `1e-4`).
    pub stall_rel_tol: f64,
    /// Number of consecutive stalled rounds before stopping early (default `2`).
    pub max_stall_rounds: usize,
    /// Soft wall-clock budget in seconds for the root cutting-plane loop (default `0.40s`,
    /// ignored if `None`). Keeps root latency tight on large/dense instances.
    pub max_cut_loop_time_s: Option<f64>,
    /// Enable GMI cut generation.
    pub enable_gmi: bool,
    /// Enable c-MIR cut generation (with probing VUB/VLB).
    pub enable_mir: bool,
    /// Enable Lifted Knapsack Cover cuts.
    pub enable_cover: bool,
    /// Enable Clique cuts (using probing `CliqueTable` + `ImplicationGraph`).
    pub enable_clique: bool,
    /// Enable Zero-Half cuts.
    pub enable_zero_half: bool,
    /// Enable Gen 2 advanced cuts (`nm-cuts-adv`: Generalized Flow Cover, Implied Bound, Strong CG).
    pub enable_adv_cuts: bool,
    /// Enable root reduced-cost bound tightening / fixing when an incumbent exists.
    pub enable_reduced_cost_fixing: bool,
    /// Enable fast rounding heuristics after every cutting-plane round.
    pub enable_round_heuristics: bool,
    /// Underlying GMI generator configuration (`LogicalConvention::Activity` enforced).
    pub gmi: GmiConfig,
    /// Underlying c-MIR generator configuration.
    pub mir: MirConfig,
    /// Underlying Cover cut configuration.
    pub cover: CoverConfig,
    /// Underlying Clique cut configuration.
    pub clique: CliqueConfig,
    /// Underlying Zero-Half cut configuration.
    pub zero_half: ZeroHalfConfig,
    /// Underlying Gen 2 advanced cut configuration (`nm-cuts-adv`).
    pub adv_cuts: AdvCutConfig,
    /// Underlying `CutPool` configuration.
    pub pool: CutPoolConfig,
    /// Fast rounding configuration run after each cut round.
    pub rounding: RoundingConfig,
    /// Maximum clique size expanded into pairwise edges in `ConflictGraph`.
    pub max_clique_expand_size: usize,
    /// Maximum rows scanned when building fallback matrix `ConflictGraph`.
    pub max_conflict_row_nnz: usize,
    /// Relative optimality gap tolerance for early root optimality termination.
    pub mip_rel_gap_tol: f64,
    /// Absolute optimality gap tolerance for early root optimality termination.
    pub mip_abs_gap_tol: f64,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for CutLoopConfig {
    fn default() -> Self {
        let mut gmi = GmiConfig::default();
        gmi.logical_convention = LogicalConvention::Activity;
        gmi.max_cuts = 120;

        let mut mir = MirConfig::default();
        mir.max_cuts = 80;

        let mut adv_cuts = AdvCutConfig::all_enabled();
        adv_cuts.strong_cg.logical_convention = LogicalConvention::Activity;
        adv_cuts.flow_cover.max_cuts = 80;
        adv_cuts.impl_bound.max_cuts = 80;
        adv_cuts.strong_cg.max_cuts = 80;

        let mut pool = CutPoolConfig::default();
        pool.max_cuts_per_round = 100;
        pool.max_parallelism = 0.90;
        pool.max_abs_nnz_floor = 80;
        pool.max_density = 0.25;
        pool.max_age_inactive = 2;

        Self {
            max_rounds: 25,
            max_cuts_per_round: 100,
            max_total_cuts: 2_000,
            max_tableau_rows_per_round: 200,
            stall_rel_tol: 5e-4,
            max_stall_rounds: 2,
            max_cut_loop_time_s: Some(1.2),
            enable_gmi: true,
            enable_mir: true,
            enable_cover: true,
            enable_clique: true,
            enable_zero_half: true,
            enable_adv_cuts: true,
            enable_reduced_cost_fixing: true,
            enable_round_heuristics: true,
            gmi,
            mir,
            cover: CoverConfig::default(),
            clique: CliqueConfig::default(),
            zero_half: ZeroHalfConfig::default(),
            adv_cuts,
            pool,
            rounding: RoundingConfig::default(),
            max_clique_expand_size: 48,
            max_conflict_row_nnz: 192,
            mip_rel_gap_tol: nm_core::MIP_REL_GAP_TOL,
            mip_abs_gap_tol: nm_core::MIP_ABS_GAP_TOL,
            tol: Tolerances::default(),
        }
    }
}

/// Telemetry counters from `RootCutLoop`.
#[derive(Debug, Clone, Default)]
pub struct CutLoopStats {
    pub rounds: usize,
    pub gmi_generated: usize,
    pub mir_generated: usize,
    pub cover_generated: usize,
    pub clique_generated: usize,
    pub zero_half_generated: usize,
    pub flow_cover_generated: usize,
    pub impl_bound_generated: usize,
    pub strong_cg_generated: usize,
    pub pool_added: usize,
    pub pool_rejected: usize,
    pub cuts_added: usize,
    pub cuts_purged: usize,
    pub cut_reopt_iters: u64,
    pub rc_bounds_tightened: usize,
    pub rc_vars_fixed: usize,
    pub rc_int_vars_fixed: usize,
    pub stall_stopped: bool,
    pub time_s: f64,
}

/// Outcome of the root cutting-plane loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CutLoopStatus {
    /// Loop completed normally (stall, round limit, cut limit, or no more violated cuts).
    Finished,
    /// LP became integer optimal or optimality gap closed against verified incumbent.
    Optimal,
    /// Problem proved infeasible by valid root cuts.
    Infeasible,
    /// Wall-clock time limit reached.
    TimeLimit,
    /// Numerical issue during cut LP re-optimization.
    NumericalError,
}

/// Builds a `nm_cuts_gmi::VarBoundTable` from probing's `LiftedVarBound` list.
pub fn build_var_bound_table(mip: &MipProblem, lifted: &[LiftedVarBound]) -> VarBoundTable {
    let n_cols = mip.n_cols();
    let mut table = VarBoundTable::new(n_cols);
    for lb in lifted {
        let c = lb.var as usize;
        let b = lb.bin_col as usize;
        if c >= n_cols || b >= n_cols || c == b {
            continue;
        }
        if mip.var_types[c].is_integral() || !mip.var_types[b].is_integral() {
            continue;
        }
        if !lb.slope.is_finite() || !lb.base.is_finite() {
            continue;
        }
        let kind = match lb.bound_type {
            BoundType::Lower => VarBoundKind::Lower,
            BoundType::Upper => VarBoundKind::Upper,
        };
        table.add(VarBound {
            cont_col: lb.var,
            int_col: lb.bin_col,
            coeff: lb.slope,
            offset: lb.base,
            kind,
        });
    }
    table
}

/// Builds a `nm_cuts_comb::ConflictGraph` combining matrix-extracted conflicts with
/// probing's `CliqueTable` and `ImplicationGraph`.
pub fn build_conflict_graph(
    mip: &MipProblem,
    clique_table: &CliqueTable,
    impl_graph: &ImplicationGraph,
    max_row_nnz: usize,
    max_clique_expand: usize,
) -> ConflictGraph {
    let mut g = ConflictGraph::from_mip(mip, max_row_nnz);
    let bmap = clique_table.binary_map();
    let to_comb = |lit: nm_probing::Literal| -> BinaryLit {
        let (col, val) = bmap.lit_to_col_val(lit);
        if val {
            BinaryLit::pos(col)
        } else {
            BinaryLit::neg(col)
        }
    };

    for cl in clique_table.iter_cliques() {
        if cl.len() < 2 || cl.len() > max_clique_expand {
            continue;
        }
        for i in 0..cl.len() {
            let li = to_comb(cl[i]);
            for &lj_raw in &cl[(i + 1)..] {
                g.add_lit_conflict(li, to_comb(lj_raw));
            }
        }
    }

    let imap = impl_graph.binary_map();
    for u_raw in 0..impl_graph.n_literals() {
        let u = nm_probing::Literal::from_raw(u_raw as u32);
        let (uc, uv) = imap.lit_to_col_val(u);
        let lu = if uv {
            BinaryLit::pos(uc)
        } else {
            BinaryLit::neg(uc)
        };
        for &v in impl_graph.implied_by(u) {
            let (vc, vv) = imap.lit_to_col_val(v.neg());
            let lv = if vv {
                BinaryLit::pos(vc)
            } else {
                BinaryLit::neg(vc)
            };
            g.add_lit_conflict(lu, lv);
        }
    }

    g.finalize();
    g
}

/// Appends canonicalized `cuts` directly as new rows to `mip` (updating both CSC and CSR).
///
/// Guarantees `mip.n_rows()` grows by exactly `cuts.len()` and matches `DualSimplexSolver::add_cuts`.
pub fn append_cuts_to_mip(mip: &mut MipProblem, cuts: &[Cut]) {
    if cuts.is_empty() {
        return;
    }
    let old_m = mip.n_rows();
    let n = mip.n_cols();
    let k = cuts.len();
    let new_m = old_m + k;

    let mut add_col_cnt = vec![0usize; n];
    let mut added_nnz = 0usize;
    for cut in cuts {
        for (&idx, &val) in cut.indices.iter().zip(cut.coeffs.iter()) {
            let c = idx as usize;
            if c < n && val != 0.0 && val.is_finite() {
                add_col_cnt[c] += 1;
                added_nnz += 1;
            }
        }
    }

    let old_csc = &mip.lp.csc;
    let total_nnz = old_csc.nnz() + added_nnz;
    let mut new_col_ptr = Vec::with_capacity(n + 1);
    let mut new_row_idx = vec![0u32; total_nnz];
    let mut new_vals = vec![0.0f64; total_nnz];

    let mut offset = 0usize;
    new_col_ptr.push(0);
    let mut col_write_pos = vec![0usize; n];
    for j in 0..n {
        let old_len = old_csc.col_nnz(j);
        let (orows, ovals) = old_csc.col(j);
        new_row_idx[offset..offset + old_len].copy_from_slice(orows);
        new_vals[offset..offset + old_len].copy_from_slice(ovals);
        col_write_pos[j] = offset + old_len;
        offset += old_len + add_col_cnt[j];
        new_col_ptr.push(offset);
    }

    for (ci, cut) in cuts.iter().enumerate() {
        let r = (old_m + ci) as u32;
        for (&idx, &val) in cut.indices.iter().zip(cut.coeffs.iter()) {
            let c = idx as usize;
            if c < n && val != 0.0 && val.is_finite() {
                let dst = col_write_pos[c];
                new_row_idx[dst] = r;
                new_vals[dst] = val;
                col_write_pos[c] = dst + 1;
            }
        }
    }

    mip.lp.csc = CscMatrix {
        n_rows: new_m,
        n_cols: n,
        col_ptr: new_col_ptr,
        row_idx: new_row_idx,
        values: new_vals,
    };

    if let Some(ref mut csr) = mip.lp.csr {
        csr.n_rows = new_m;
        csr.row_ptr.reserve(k);
        csr.col_idx.reserve(added_nnz);
        csr.values.reserve(added_nnz);
        for cut in cuts {
            let mut pairs: Vec<(u32, f64)> = cut
                .indices
                .iter()
                .copied()
                .zip(cut.coeffs.iter().copied())
                .filter(|&(idx, val)| (idx as usize) < n && val != 0.0 && val.is_finite())
                .collect();
            pairs.sort_unstable_by_key(|&(idx, _)| idx);
            for (idx, val) in pairs {
                csr.col_idx.push(idx);
                csr.values.push(val);
            }
            csr.row_ptr.push(csr.col_idx.len());
        }
    } else {
        let csr: CsrMatrix = mip.lp.csc.to_csr();
        mip.lp.csr = Some(csr);
    }

    let has_names = !mip.lp.row_names.is_empty();
    for (ci, cut) in cuts.iter().enumerate() {
        mip.lp.row_sense.push(cut.sense);
        mip.lp.rhs.push(cut.rhs);
        mip.lp.range_val.push(0.0);
        if has_names {
            mip.lp.row_names.push(format!("root_cut_{}", old_m + ci));
        }
    }
}

/// Applies sense-aware Root Reduced-Cost Fixing using an optimal LP solution and a verified
/// incumbent objective `inc_obj` (both in original objective space).
///
/// Updates `working_mip`, `base_mip`, and `solver` bounds in place. Returns
/// `(bounds_tightened, vars_fixed)`.
pub fn apply_reduced_cost_fixing(
    working_mip: &mut MipProblem,
    base_mip: &mut MipProblem,
    solver: &mut DualSimplexSolver,
    sol: &LpSolution,
    basis: &Basis,
    dual_bound: f64,
    inc_obj: f64,
    tol: &Tolerances,
) -> (usize, usize) {
    let (bt, vf, _) = apply_reduced_cost_fixing_detailed(
        working_mip,
        base_mip,
        solver,
        sol,
        basis,
        dual_bound,
        inc_obj,
        tol,
    );
    (bt, vf)
}

/// Detailed Root Reduced-Cost Fixing returning `(bounds_tightened, vars_fixed, int_vars_fixed)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_reduced_cost_fixing_detailed(
    working_mip: &mut MipProblem,
    base_mip: &mut MipProblem,
    solver: &mut DualSimplexSolver,
    sol: &LpSolution,
    basis: &Basis,
    dual_bound: f64,
    inc_obj: f64,
    tol: &Tolerances,
) -> (usize, usize, usize) {
    if sol.status != LpStatus::Optimal
        || !dual_bound.is_finite()
        || !inc_obj.is_finite()
        || sol.reduced_costs.len() != working_mip.n_cols()
        || basis.col_status.len() != working_mip.n_cols()
    {
        return (0, 0, 0);
    }

    let sign = working_mip.lp.sense.sign();
    let gap = sign * (inc_obj - dual_bound);
    let scale = 1.0 + inc_obj.abs().max(dual_bound.abs());
    if gap < -1e-5 * scale {
        return (0, 0, 0);
    }
    let gap_safe = gap.max(0.0) + 1e-6 * scale;
    let rc_min_tol = 1e-6;

    let n = working_mip.n_cols();
    let mut changes: Vec<(usize, f64, f64)> = Vec::new();
    let mut bounds_tightened = 0usize;
    let mut vars_fixed = 0usize;
    let mut int_vars_fixed = 0usize;

    for j in 0..n {
        let lo = working_mip.lp.lower[j];
        let hi = working_mip.lp.upper[j];
        if lo.is_finite() && hi.is_finite() && (hi - lo) <= tol.feas {
            continue;
        }
        let rc_min = sign * sol.reduced_costs[j];
        if !rc_min.is_finite() {
            continue;
        }
        let is_int = working_mip.var_types[j].is_integral();

        match basis.col_status[j] {
            BasisStatus::AtLower if rc_min > rc_min_tol && lo.is_finite() => {
                let delta_max = gap_safe / rc_min;
                if !delta_max.is_finite() || delta_max < 0.0 {
                    continue;
                }
                let new_hi = if is_int {
                    let cand = (lo + delta_max).floor().max(lo);
                    if rc_min * ((cand + 1.0) - lo) <= gap_safe {
                        continue;
                    }
                    if cand < hi - 1e-9 {
                        cand
                    } else {
                        continue;
                    }
                } else {
                    let cand = lo + delta_max;
                    let improve_ok = !hi.is_finite()
                        || cand < hi - 1e-4 * (1.0 + hi.abs()).max(hi - lo).min(1e6);
                    if improve_ok && cand >= lo && cand < hi - tol.feas {
                        cand
                    } else {
                        continue;
                    }
                };
                working_mip.lp.upper[j] = new_hi;
                base_mip.lp.upper[j] = new_hi;
                changes.push((j, lo, new_hi));
                bounds_tightened += 1;
                if (new_hi - lo).abs() <= tol.feas {
                    vars_fixed += 1;
                    if is_int {
                        int_vars_fixed += 1;
                    }
                }
            }
            BasisStatus::AtUpper if rc_min < -rc_min_tol && hi.is_finite() => {
                let abs_rc = -rc_min;
                let delta_max = gap_safe / abs_rc;
                if !delta_max.is_finite() || delta_max < 0.0 {
                    continue;
                }
                let new_lo = if is_int {
                    let cand = (hi - delta_max).ceil().min(hi);
                    if abs_rc * (hi - (cand - 1.0)) <= gap_safe {
                        continue;
                    }
                    if cand > lo + 1e-9 {
                        cand
                    } else {
                        continue;
                    }
                } else {
                    let cand = hi - delta_max;
                    let improve_ok = !lo.is_finite()
                        || cand > lo + 1e-4 * (1.0 + lo.abs()).max(hi - lo).min(1e6);
                    if improve_ok && cand <= hi && cand > lo + tol.feas {
                        cand
                    } else {
                        continue;
                    }
                };
                working_mip.lp.lower[j] = new_lo;
                base_mip.lp.lower[j] = new_lo;
                changes.push((j, new_lo, hi));
                bounds_tightened += 1;
                if (hi - new_lo).abs() <= tol.feas {
                    vars_fixed += 1;
                    if is_int {
                        int_vars_fixed += 1;
                    }
                }
            }
            _ => {}
        }
    }

    if !changes.is_empty() {
        solver.change_col_bounds(&changes);
    }
    (bounds_tightened, vars_fixed, int_vars_fixed)
}

/// Summary of an active cut compaction pass on `working_mip` + `DualSimplexSolver`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CutCompactionResult {
    pub purged_count: usize,
    pub reopt_iters: u64,
}

/// Projects `old_basis` onto a compacted subset of rows `kept_rows` (`0..base_n_rows` plus
/// kept cuts), balancing basic variable count cleanly when any dropped cut row was non-basic.
fn project_basis_for_compacted_rows(
    compacted_mip: &MipProblem,
    old_basis: &Basis,
    old_primal: &[f64],
    kept_rows: &[usize],
) -> Basis {
    let n = compacted_mip.n_cols();
    let new_m = compacted_mip.n_rows();
    debug_assert_eq!(kept_rows.len(), new_m);

    let mut col_status = if old_basis.col_status.len() == n {
        old_basis.col_status.clone()
    } else {
        vec![BasisStatus::AtLower; n]
    };
    let mut row_status = Vec::with_capacity(new_m);
    for &r in kept_rows {
        let st = old_basis
            .row_status
            .get(r)
            .copied()
            .unwrap_or(BasisStatus::Basic);
        row_status.push(st);
    }

    let mut n_basic: usize = col_status
        .iter()
        .filter(|&&s| s == BasisStatus::Basic)
        .count()
        + row_status
            .iter()
            .filter(|&&s| s == BasisStatus::Basic)
            .count();

    if n_basic > new_m {
        // Excess basic variables occur only when a dropped cut row was non-basic (e.g. cap or
        // zero-gain purge). Demote the basic variables closest to a finite bound.
        let excess = n_basic - new_m;
        let mut cands: Vec<(bool, usize, f64, BasisStatus)> = Vec::with_capacity(n_basic);
        for j in 0..n {
            if col_status[j] != BasisStatus::Basic {
                continue;
            }
            let x = old_primal.get(j).copied().unwrap_or(0.0);
            let lo = compacted_mip.lp.lower[j];
            let hi = compacted_mip.lp.upper[j];
            let d_lo = if lo.is_finite() {
                (x - lo).abs()
            } else {
                f64::INFINITY
            };
            let d_hi = if hi.is_finite() {
                (hi - x).abs()
            } else {
                f64::INFINITY
            };
            let (dist, st) = if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-12 {
                (0.0, BasisStatus::Fixed)
            } else if d_lo <= d_hi && lo.is_finite() {
                (d_lo, BasisStatus::AtLower)
            } else if hi.is_finite() {
                (d_hi, BasisStatus::AtUpper)
            } else {
                (f64::INFINITY, BasisStatus::Free)
            };
            cands.push((false, j, dist, st));
        }
        let csr_owned;
        let csr = match compacted_mip.lp.csr() {
            Some(c) => c,
            None => {
                csr_owned = compacted_mip.lp.csc.to_csr();
                &csr_owned
            }
        };
        for i in 0..new_m {
            if row_status[i] != BasisStatus::Basic {
                continue;
            }
            let (cols, vals) = csr.row(i);
            let mut act = 0.0;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                act += v * old_primal.get(c as usize).copied().unwrap_or(0.0);
            }
            let (r_lo, r_hi) = compacted_mip.lp.row_bounds(i);
            let d_lo = if r_lo.is_finite() {
                (act - r_lo).abs()
            } else {
                f64::INFINITY
            };
            let d_hi = if r_hi.is_finite() {
                (r_hi - act).abs()
            } else {
                f64::INFINITY
            };
            let (dist, st) = if r_lo.is_finite() && r_hi.is_finite() && (r_hi - r_lo).abs() <= 1e-12
            {
                (0.0, BasisStatus::Fixed)
            } else if d_lo <= d_hi && r_lo.is_finite() {
                (d_lo, BasisStatus::AtLower)
            } else if r_hi.is_finite() {
                (d_hi, BasisStatus::AtUpper)
            } else {
                (f64::INFINITY, BasisStatus::Free)
            };
            cands.push((true, i, dist, st));
        }
        cands.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
        for &(is_row, idx, _, st) in cands.iter().take(excess) {
            if is_row {
                row_status[idx] = st;
            } else {
                col_status[idx] = st;
            }
            n_basic -= 1;
        }
    }

    if n_basic < new_m {
        for st in row_status.iter_mut().rev() {
            if n_basic == new_m {
                break;
            }
            if *st != BasisStatus::Basic {
                *st = BasisStatus::Basic;
                n_basic += 1;
            }
        }
        for st in col_status.iter_mut() {
            if n_basic == new_m {
                break;
            }
            if *st != BasisStatus::Basic {
                *st = BasisStatus::Basic;
                n_basic += 1;
            }
        }
    }

    let mut proj = Basis {
        col_status,
        row_status,
        basic_vars: Vec::with_capacity(new_m),
    };
    proj.rebuild_basic_vars();
    proj
}

/// Rebuilds `working_mip` and `solver` keeping only cuts where `keep_mask[k]` is `true`
/// (always preserving `0..protected_prefix` static symmetry cuts). Refreshes `sol` and `basis`
/// via exact row-basis projection + warm Dual Simplex re-optimization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compact_root_cuts(
    base_mip: &MipProblem,
    working_mip: &mut MipProblem,
    solver: &mut DualSimplexSolver,
    active_cuts: &mut Vec<Cut>,
    mut active_cut_ids: Option<&mut Vec<Option<CutId>>>,
    cut_pool: &mut CutPool,
    sol: &mut LpSolution,
    basis: &mut Basis,
    protected_prefix: usize,
    keep_mask: &[bool],
    simplex_cfg: &DualSimplexConfig,
    deadline: Option<Instant>,
) -> CutCompactionResult {
    let base_n_rows = base_mip.n_rows();
    if active_cuts.len() <= protected_prefix || keep_mask.len() != active_cuts.len() {
        return CutCompactionResult::default();
    }

    let purged = keep_mask
        .iter()
        .enumerate()
        .filter(|&(k, &keep)| k >= protected_prefix && !keep)
        .count();
    if purged == 0 {
        return CutCompactionResult::default();
    }

    let kept_cut_cnt = active_cuts.len() - purged;
    let mut new_cuts = Vec::with_capacity(kept_cut_cnt);
    let mut new_ids: Vec<Option<CutId>> = Vec::with_capacity(kept_cut_cnt);
    let mut dropped_ids: Vec<CutId> = Vec::with_capacity(purged);
    let mut kept_rows = Vec::with_capacity(base_n_rows + kept_cut_cnt);
    for r in 0..base_n_rows {
        kept_rows.push(r);
    }

    for k in 0..active_cuts.len() {
        let keep = k < protected_prefix || keep_mask[k];
        if keep {
            kept_rows.push(base_n_rows + k);
            new_cuts.push(active_cuts[k].clone());
            if let Some(ref ids) = active_cut_ids {
                new_ids.push(ids.get(k).copied().flatten());
            }
        } else if let Some(ref ids) = active_cut_ids {
            if let Some(Some(cid)) = ids.get(k) {
                dropped_ids.push(*cid);
            }
        }
    }

    let mut compacted_mip = base_mip.clone();
    append_cuts_to_mip(&mut compacted_mip, &new_cuts);

    let proj_basis = project_basis_for_compacted_rows(
        &compacted_mip,
        basis,
        &sol.primal,
        &kept_rows,
    );

    let mut ds_cfg = simplex_cfg.clone();
    ds_cfg.obj_limit = None;
    if let Some(dl) = deadline {
        let rem = dl.saturating_duration_since(Instant::now()).as_secs_f64();
        if rem <= 1e-4 {
            return CutCompactionResult::default();
        }
        ds_cfg.time_limit_s = Some(rem);
    }

    let mut total_iters = 0u64;
    let refreshed = match DualSimplexSolver::from_basis(&compacted_mip.lp, &proj_basis, ds_cfg.clone()) {
        Ok(mut s) => {
            let (st, new_sol) = s.solve_with_status();
            total_iters += s.stats().total_iters;
            if st == DualStatus::Optimal {
                Some((s, new_sol))
            } else if st != DualStatus::TimeLimit {
                // Clean cold fallback if projected basis was singular.
                if let Some(dl) = deadline {
                    let rem = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                    ds_cfg.time_limit_s = Some(rem.max(1e-4));
                }
                DualSimplexSolver::new(&compacted_mip.lp, ds_cfg)
                    .ok()
                    .and_then(|mut s2| {
                        let (st2, sol2) = s2.solve_with_status();
                        total_iters += s2.stats().total_iters;
                        if st2 == DualStatus::Optimal {
                            Some((s2, sol2))
                        } else {
                            None
                        }
                    })
            } else {
                None
            }
        }
        Err(_) => DualSimplexSolver::new(&compacted_mip.lp, ds_cfg)
            .ok()
            .and_then(|mut s2| {
                let (st2, sol2) = s2.solve_with_status();
                total_iters += s2.stats().total_iters;
                if st2 == DualStatus::Optimal {
                    Some((s2, sol2))
                } else {
                    None
                }
            }),
    };

    let Some((new_solver, new_sol)) = refreshed else {
        return CutCompactionResult {
            purged_count: 0,
            reopt_iters: total_iters,
        };
    };

    for cid in dropped_ids {
        cut_pool.mark_inactive(cid);
    }

    *working_mip = compacted_mip;
    *solver = new_solver;
    *active_cuts = new_cuts;
    *sol = new_sol;
    *basis = solver.basis();
    if let Some(ref mut ids) = active_cut_ids {
        **ids = new_ids;
    }

    CutCompactionResult {
        purged_count: purged,
        reopt_iters: total_iters,
    }
}

/// Computes the cut row slack (`>= 0` when feasible, `<= 1e-5` when binding/tight).
#[inline]
pub(crate) fn cut_slack(cut: &Cut, x: &[f64]) -> f64 {
    let act = cut.activity(x);
    match cut.sense {
        RowSense::Le | RowSense::Range => cut.rhs - act,
        RowSense::Ge => act - cut.rhs,
        RowSense::Eq => (cut.rhs - act).abs(),
    }
}

/// Purges inactive/slack root cuts before B&B/LNS handoff:
/// - If total root DB gain `< 1e-5 * (1 + |z0|)` (both raw LP gain and rounded DB gain),
///   purges ALL root cuts (e.g. `pk1`).
/// - Otherwise retains ONLY binding/tight cuts (`slack <= 1e-5` or `|dual| > 1e-8`), capped
///   at `min(max(120, base_n_rows), 400)` sorted by `(|dual| desc, slack asc)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn purge_root_cuts_for_handoff(
    base_mip: &MipProblem,
    working_mip: &mut MipProblem,
    solver: &mut DualSimplexSolver,
    active_cuts: &mut Vec<Cut>,
    cut_pool: &mut CutPool,
    sol: &mut LpSolution,
    basis: &mut Basis,
    protected_prefix: usize,
    initial_lp_bound: f64,
    final_raw_lp_bound: f64,
    initial_dual_bound: f64,
    final_dual_bound: f64,
    simplex_cfg: &DualSimplexConfig,
    deadline: Option<Instant>,
) -> CutCompactionResult {
    if active_cuts.len() <= protected_prefix || sol.status != LpStatus::Optimal {
        return CutCompactionResult::default();
    }
    let base_n_rows = base_mip.n_rows();
    let sense = base_mip.lp.sense;
    let z0 = initial_lp_bound.abs();
    let raw_gain = if initial_lp_bound.is_finite() && final_raw_lp_bound.is_finite() {
        sense.sign() * (final_raw_lp_bound - initial_lp_bound)
    } else {
        f64::INFINITY
    };
    let db_gain = if initial_dual_bound.is_finite() && final_dual_bound.is_finite() {
        sense.sign() * (final_dual_bound - initial_dual_bound)
    } else {
        f64::INFINITY
    };
    let gain_tol = 1e-5 * (1.0 + z0);
    let zero_gain = raw_gain < gain_tol && db_gain < gain_tol;

    let mut keep_mask = vec![false; active_cuts.len()];
    for item in keep_mask.iter_mut().take(protected_prefix) {
        *item = true;
    }

    if !zero_gain {
        let mut binding: Vec<(usize, f64, f64)> = Vec::new();
        for (k, cut) in active_cuts.iter().enumerate().skip(protected_prefix) {
            let r = base_n_rows + k;
            let dual_abs = sol.dual.get(r).copied().unwrap_or(0.0).abs();
            let slack = cut_slack(cut, &sol.primal);
            if slack <= 1e-5 || dual_abs > 1e-8 {
                binding.push((k, dual_abs, slack));
            }
        }

        let cap = base_n_rows.max(120).min(400);
        if binding.len() > cap {
            binding.sort_unstable_by(|a, b| {
                b.1.total_cmp(&a.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            binding.truncate(cap);
        }

        for &(k, _, _) in &binding {
            keep_mask[k] = true;
        }
    }

    // Also update CutPool active flags for any purged cuts (matching via cut pool entries when
    // CutIds were not threaded out of RootCutLoop).
    let comp = compact_root_cuts(
        base_mip,
        working_mip,
        solver,
        active_cuts,
        None,
        cut_pool,
        sol,
        basis,
        protected_prefix,
        &keep_mask,
        simplex_cfg,
        deadline,
    );
    if comp.purged_count > 0 && zero_gain {
        let active_ids: Vec<CutId> = cut_pool
            .entries()
            .iter()
            .filter(|e| e.active)
            .map(|e| e.id)
            .collect();
        for cid in active_ids {
            cut_pool.mark_inactive(cid);
        }
    }
    comp
}

/// Checks whether a candidate reduced primal solution uncrushes to an exact feasible original
/// solution and improves the current `incumbent`. Returns `true` if `incumbent` was updated.
pub fn try_update_incumbent(
    orig_mip: &MipProblem,
    working_mip: &MipProblem,
    undo: &ComposedUndo,
    reduced_cand: &[f64],
    source: &'static str,
    tol: &Tolerances,
    incumbent: &mut Option<RootIncumbent>,
) -> bool {
    let Some((polished_red, _)) = polish_and_verify(working_mip, reduced_cand, tol) else {
        return false;
    };
    let Ok((orig_primal, orig_obj)) = undo.uncrush_and_verify(orig_mip, &polished_red, tol) else {
        return false;
    };
    let better = match incumbent {
        None => true,
        Some(cur) => is_better_obj(orig_mip.lp.sense, orig_obj, cur.obj, 1e-9),
    };
    if better {
        *incumbent = Some(RootIncumbent {
            reduced_primal: polished_red,
            orig_primal,
            obj: orig_obj,
            source,
        });
        true
    } else {
        false
    }
}

/// Clamps a candidate dual bound so it never crosses a verified feasible incumbent objective.
#[inline]
pub fn clamp_dual_bound_to_incumbent(
    sense: Sense,
    bound: f64,
    incumbent: Option<&RootIncumbent>,
) -> f64 {
    let Some(inc) = incumbent else {
        return bound;
    };
    if !bound.is_finite() || !inc.obj.is_finite() {
        return bound;
    }
    match sense {
        Sense::Min => bound.min(inc.obj),
        Sense::Max => bound.max(inc.obj),
    }
}

/// Checks whether `dual_bound` and `incumbent` prove global optimality within configured tolerances.
#[inline]
pub fn is_gap_closed(
    sense: Sense,
    dual_bound: f64,
    incumbent: Option<&RootIncumbent>,
    abs_tol: f64,
    rel_tol: f64,
) -> bool {
    let Some(inc) = incumbent else {
        return false;
    };
    if !dual_bound.is_finite() || !inc.obj.is_finite() {
        return false;
    }
    let gap_signed = sense.sign() * (inc.obj - dual_bound);
    if gap_signed <= abs_tol {
        return true;
    }
    let rel = nm_core::compute_mip_gap(inc.obj, dual_bound, sense);
    rel <= rel_tol
}

/// Evaluates whether a primal LP solution is integer feasible within `tol.int`.
#[inline]
pub fn is_lp_integral(mip: &MipProblem, x: &[f64], tol: &Tolerances) -> bool {
    if x.len() != mip.n_cols() {
        return false;
    }
    for j in 0..mip.n_cols() {
        if mip.var_types[j].is_integral() && !tol.is_integer(x[j]) {
            return false;
        }
    }
    true
}

/// Multi-round root cutting-plane loop driver.
pub struct RootCutLoop;

impl RootCutLoop {
    /// Executes the multi-round cutting-plane loop on `(working_mip, solver)`, updating
    /// `working_mip`, `base_mip`, `active_cuts`, `cut_pool`, `sol`, `basis`, `dual_bound`,
    /// and `incumbent` in place.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        orig_mip: &MipProblem,
        base_mip: &mut MipProblem,
        working_mip: &mut MipProblem,
        solver: &mut DualSimplexSolver,
        undo: &ComposedUndo,
        clique_table: &CliqueTable,
        impl_graph: &ImplicationGraph,
        lifted_bounds: &[LiftedVarBound],
        active_cuts: &mut Vec<Cut>,
        cut_pool: &mut CutPool,
        sol: &mut LpSolution,
        basis: &mut Basis,
        dual_bound: &mut f64,
        incumbent: &mut Option<RootIncumbent>,
        incumbent_updates: &mut usize,
        prior_rc_tightened: bool,
        config: &CutLoopConfig,
        deadline: Option<Instant>,
    ) -> (CutLoopStatus, CutLoopStats) {
        Self::run_with_granularity(
            orig_mip,
            base_mip,
            working_mip,
            solver,
            undo,
            clique_table,
            impl_graph,
            lifted_bounds,
            active_cuts,
            cut_pool,
            sol,
            basis,
            dual_bound,
            incumbent,
            incumbent_updates,
            prior_rc_tightened,
            None,
            config,
            deadline,
        )
    }

    /// Internal cutting-plane loop with optional bit-exact `RootObjGranularity` rounding.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_with_granularity(
        orig_mip: &MipProblem,
        base_mip: &mut MipProblem,
        working_mip: &mut MipProblem,
        solver: &mut DualSimplexSolver,
        undo: &ComposedUndo,
        clique_table: &CliqueTable,
        impl_graph: &ImplicationGraph,
        lifted_bounds: &[LiftedVarBound],
        active_cuts: &mut Vec<Cut>,
        cut_pool: &mut CutPool,
        sol: &mut LpSolution,
        basis: &mut Basis,
        dual_bound: &mut f64,
        incumbent: &mut Option<RootIncumbent>,
        incumbent_updates: &mut usize,
        prior_rc_tightened: bool,
        obj_granularity: Option<RootObjGranularity>,
        config: &CutLoopConfig,
        deadline: Option<Instant>,
    ) -> (CutLoopStatus, CutLoopStats) {
        let t0 = Instant::now();
        let mut stats = CutLoopStats::default();

        if config.max_rounds == 0
            || config.max_total_cuts == 0
            || config.max_cuts_per_round == 0
            || working_mip.is_pure_lp()
            || working_mip.n_cols() == 0
        {
            stats.time_s = t0.elapsed().as_secs_f64();
            return (CutLoopStatus::Finished, stats);
        }

        let obj_shift = undo.total_obj_shift();
        let sense = working_mip.lp.sense;
        let base_n_rows = base_mip.n_rows();
        let n_cols = base_mip.n_cols();
        let has_cont = base_mip.var_types.iter().any(|&vt| !vt.is_integral());
        let is_shallow = base_n_rows <= 64;
        let protected_prefix = active_cuts.len();
        let mut active_cut_ids: Vec<Option<CutId>> = vec![None; protected_prefix];

        // Enforce true density guard and 2-round activity aging on CutPool.
        let target_floor = (n_cols / 2).max(40).min(80);
        {
            let pcfg = cut_pool.config_mut();
            if pcfg.max_abs_nnz_floor > target_floor {
                pcfg.max_abs_nnz_floor = target_floor;
            }
            if is_shallow {
                // Shallow models (n_rows <= 64, e.g. eil33-2, mas76, gt2) have dense base rows
                // relative to n_cols and need relaxed density/row-nnz thresholds to separate cuts.
                pcfg.max_density = 1.0;
            } else if pcfg.max_density > 0.25 {
                pcfg.max_density = 0.25;
            }
            pcfg.max_age_inactive = pcfg.max_age_inactive.min(2).max(1);
        }

        // Prepare reusable cut generators & probing tables.
        let mut gmi_cfg = config.gmi;
        gmi_cfg.logical_convention = LogicalConvention::Activity;
        let mut gmi_gen = GmiGenerator::new(gmi_cfg);

        let mut mir_cfg = config.mir;
        let mut cover_cfg = config.cover.clone();
        let mut clique_cfg = config.clique.clone();
        let zh_cfg = config.zero_half.clone();
        let mut scg_cfg = config.adv_cuts.strong_cg;
        scg_cfg.logical_convention = LogicalConvention::Activity;

        if is_shallow {
            let wide_cap = n_cols.min(2_048);
            mir_cfg.max_base_nnz = mir_cfg.max_base_nnz.max(wide_cap);
            scg_cfg.max_base_nnz = scg_cfg.max_base_nnz.max(wide_cap);
            cover_cfg.max_row_nnz = cover_cfg.max_row_nnz.max(wide_cap);
            clique_cfg.max_row_nnz = clique_cfg.max_row_nnz.max(wide_cap);
        }

        let mut mir_gen = MirGenerator::new(mir_cfg);
        let mut fc_gen = FlowCoverGenerator::new(config.adv_cuts.flow_cover);
        let mut ib_gen = ImpliedBoundGenerator::new(config.adv_cuts.impl_bound);
        let mut scg_gen = StrongCgGenerator::new(scg_cfg);

        let vbounds = if has_cont {
            build_var_bound_table(base_mip, lifted_bounds)
        } else {
            VarBoundTable::new(n_cols)
        };
        let conflict_graph = if config.enable_clique && base_mip.n_cols() <= 10_000 {
            Some(build_conflict_graph(
                base_mip,
                clique_table,
                impl_graph,
                config.max_conflict_row_nnz,
                config.max_clique_expand_size,
            ))
        } else {
            None
        };

        let mut stall_rounds = 0usize;
        let mut status = CutLoopStatus::Finished;

        for round in 0..config.max_rounds {
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    status = CutLoopStatus::TimeLimit;
                    break;
                }
            }
            if let Some(soft_s) = config.max_cut_loop_time_s {
                if round > 0 && t0.elapsed().as_secs_f64() >= soft_s {
                    break;
                }
            }
            if stats.cuts_added >= config.max_total_cuts {
                break;
            }
            if is_gap_closed(
                sense,
                *dual_bound,
                incumbent.as_ref(),
                config.mip_abs_gap_tol,
                config.mip_rel_gap_tol,
            ) {
                status = CutLoopStatus::Optimal;
                break;
            }
            if sol.status != LpStatus::Optimal {
                break;
            }

            let prev_bound = *dual_bound;
            let prev_raw_bound = sol.obj + obj_shift;
            let mut candidates: Vec<Cut> = Vec::new();
            let base_dual = if sol.dual.len() >= base_n_rows {
                Some(&sol.dual[..base_n_rows])
            } else {
                None
            };

            // 1. Extract simplex tableau rows once for both GMI and Strong CG tableau cuts.
            let need_tableau = config.enable_gmi
                || (config.enable_adv_cuts && config.adv_cuts.enable_strong_cg_tableau);
            let trows: Vec<GmiTableauRow> = if need_tableau {
                let mut frac_basic_rows: Vec<(usize, f64)> = Vec::new();
                for (row_idx, &bv) in basis.basic_vars.iter().enumerate() {
                    let col = bv as usize;
                    if col < working_mip.n_cols() && working_mip.var_types[col].is_integral() {
                        let v = sol.primal[col];
                        if v.is_finite() {
                            let f = v - v.floor();
                            let frac_dist = f.min(1.0 - f);
                            if frac_dist >= gmi_cfg.min_frac {
                                frac_basic_rows.push((row_idx, (f - 0.5).abs()));
                            }
                        }
                    }
                }
                frac_basic_rows.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
                frac_basic_rows.truncate(config.max_tableau_rows_per_round);

                let mut out = Vec::with_capacity(frac_basic_rows.len());
                for (row_idx, _) in frac_basic_rows {
                    if let Some(tr) = solver.extract_tableau_row(row_idx) {
                        if (tr.basic_var as usize) < working_mip.n_cols() {
                            out.push(GmiTableauRow::new(
                                tr.basic_var,
                                tr.basic_val,
                                tr.nonbasic_vars,
                                tr.nonbasic_coeffs,
                            ));
                        }
                    }
                }
                out
            } else {
                Vec::new()
            };

            if config.enable_gmi && !trows.is_empty() {
                let gmi_cuts =
                    gmi_gen.generate_from_tableau(working_mip, &sol.primal, basis, &trows);
                stats.gmi_generated += gmi_cuts.len();
                candidates.extend(gmi_cuts);
            }

            // 2. c-MIR cuts on base rows (with probing VUB/VLB and updated global bounds).
            if config.enable_mir && base_n_rows > 0 {
                let mir_cuts =
                    mir_gen.generate(base_mip, &sol.primal, base_dual, Some(&vbounds));
                stats.mir_generated += mir_cuts.len();
                candidates.extend(mir_cuts);
            }

            // 3. Gen 2 Advanced Cuts (`nm-cuts-adv`): Flow Cover, Implied Bound, Strong CG.
            // Skip FlowCover and ImpliedBound automatically on pure-integer/binary MIPs (n_cont == 0).
            if config.enable_adv_cuts {
                if has_cont && config.adv_cuts.enable_flow_cover && base_n_rows > 0 {
                    let fc_cuts = fc_gen.generate(
                        base_mip,
                        &sol.primal,
                        base_dual,
                        Some(&vbounds),
                        Some(lifted_bounds),
                        Some(impl_graph),
                    );
                    stats.flow_cover_generated += fc_cuts.len();
                    candidates.extend(fc_cuts);
                }

                if has_cont && config.adv_cuts.enable_impl_bound && base_n_rows > 0 {
                    let ib_cuts = ib_gen.generate(
                        base_mip,
                        &sol.primal,
                        Some(impl_graph),
                        Some(lifted_bounds),
                        Some(&working_mip.lp.lower),
                        Some(&working_mip.lp.upper),
                    );
                    stats.impl_bound_generated += ib_cuts.len();
                    candidates.extend(ib_cuts);
                }

                if config.adv_cuts.enable_strong_cg_base && base_n_rows > 0 {
                    let scg_base = scg_gen.generate_from_base_rows(
                        base_mip,
                        &sol.primal,
                        base_dual,
                        Some(&vbounds),
                        Some(lifted_bounds),
                    );
                    stats.strong_cg_generated += scg_base.len();
                    candidates.extend(scg_base);
                }

                if config.adv_cuts.enable_strong_cg_tableau && !trows.is_empty() {
                    let scg_tab =
                        scg_gen.generate_from_tableau(working_mip, &sol.primal, basis, &trows);
                    stats.strong_cg_generated += scg_tab.len();
                    candidates.extend(scg_tab);
                }
            }

            // 4. Lifted Knapsack Cover cuts.
            if config.enable_cover && base_n_rows > 0 {
                let cover_cuts = separate_cover_cuts_with_bounds(
                    base_mip,
                    &sol.primal,
                    &working_mip.lp.lower,
                    &working_mip.lp.upper,
                    false,
                    &cover_cfg,
                );
                stats.cover_generated += cover_cuts.len();
                candidates.extend(cover_cuts);
            }

            // 5. Clique cuts: direct violated probing cliques + ConflictGraph separation.
            if config.enable_clique {
                let bmap = clique_table.binary_map();
                for cid in 0..clique_table.n_cliques() {
                    let cl = clique_table.clique(cid);
                    let mut sum = 0.0;
                    for &lit in cl {
                        let (col, val) = bmap.lit_to_col_val(lit);
                        let xv = sol.primal[col as usize].clamp(0.0, 1.0);
                        sum += if val { xv } else { 1.0 - xv };
                    }
                    if sum > 1.0 + config.pool.min_violation {
                        let cut = clique_table.clique_to_cut(cid);
                        stats.clique_generated += 1;
                        candidates.push(cut);
                    }
                }

                if let Some(ref cg) = conflict_graph {
                    let cg_cuts = separate_clique_cuts_from_graph(cg, &sol.primal, &clique_cfg);
                    stats.clique_generated += cg_cuts.len();
                    candidates.extend(cg_cuts);
                }
            }

            // 6. Zero-Half ({0, 1/2}) cuts.
            if config.enable_zero_half && base_n_rows > 0 {
                let zh_cuts = separate_zero_half_cuts_with_bounds(
                    base_mip,
                    &sol.primal,
                    &working_mip.lp.lower,
                    &working_mip.lp.upper,
                    false,
                    &zh_cfg,
                );
                stats.zero_half_generated += zh_cuts.len();
                candidates.extend(zh_cuts);
            }

            // 7. Push into CutPool and select orthogonal high-scoring batch.
            let add_stats = cut_pool.add_cuts(candidates);
            stats.pool_added += add_stats.added + add_stats.replaced;
            stats.pool_rejected += add_stats.rejected;

            let rem_budget = config.max_total_cuts.saturating_sub(stats.cuts_added);
            let batch_limit = config.max_cuts_per_round.min(rem_budget);
            let inc_red = incumbent
                .as_ref()
                .filter(|inc| inc.reduced_primal.len() == working_mip.n_cols())
                .map(|inc| inc.reduced_primal.as_slice());

            let selected = cut_pool.select_cuts(
                &sol.primal,
                &working_mip.lp.obj,
                &working_mip.var_types,
                inc_red,
                batch_limit,
            );
            if selected.is_empty() {
                break;
            }

            let mut round_cuts: Vec<Cut> = Vec::with_capacity(selected.len());
            let mut round_ids: Vec<Option<CutId>> = Vec::with_capacity(selected.len());
            for sc in selected {
                round_cuts.push(sc.cut);
                round_ids.push(Some(sc.id));
            }
            let n_new = round_cuts.len();

            // 8. Add cuts to both DualSimplexSolver and working_mip, then warm-reoptimize.
            let added_to_solver = solver.add_cuts(&round_cuts);
            debug_assert_eq!(added_to_solver, n_new);
            append_cuts_to_mip(working_mip, &round_cuts);
            debug_assert_eq!(working_mip.n_rows(), solver.n_rows());
            active_cuts.extend(round_cuts);
            active_cut_ids.extend(round_ids);
            stats.cuts_added += n_new;
            stats.rounds += 1;

            if let Some(dl) = deadline {
                let rem = dl.saturating_duration_since(Instant::now()).as_secs_f64();
                solver.config_mut().time_limit_s = Some(rem.max(1e-6));
            }
            let (ds_status, new_sol) = solver.solve_with_status();
            stats.cut_reopt_iters += solver.stats().total_iters;

            let any_rcf = prior_rc_tightened || stats.rc_bounds_tightened > 0;
            match ds_status {
                DualStatus::Optimal => {
                    *sol = new_sol;
                    *basis = solver.basis();
                    let raw_bound = sol.obj + obj_shift;
                    if raw_bound.is_finite() {
                        let rounded_bound = match obj_granularity {
                            Some(gran) => {
                                let lb_min = sense.sign() * raw_bound;
                                sense.sign() * gran.round_dual_bound(lb_min)
                            }
                            None => raw_bound,
                        };
                        // When reduced-cost fixing tightened bounds conditioned on inc.obj,
                        // raw_bound may exceed inc.obj; clamp strictly to inc.obj so the global
                        // dual bound never overshoots a verified feasible incumbent (or true_opt).
                        let safe_bound = clamp_dual_bound_to_incumbent(
                            sense,
                            rounded_bound,
                            incumbent.as_ref(),
                        );
                        *dual_bound = match sense {
                            Sense::Min => dual_bound.max(safe_bound),
                            Sense::Max => dual_bound.min(safe_bound),
                        };
                        *dual_bound =
                            clamp_dual_bound_to_incumbent(sense, *dual_bound, incumbent.as_ref());

                        // If RCF-conditioned LP bound already reached or crossed inc.obj,
                        // optimality of inc.obj is proven immediately.
                        if any_rcf {
                            if let Some(ref inc) = incumbent {
                                if sense.sign() * (rounded_bound - inc.obj)
                                    >= -config.mip_abs_gap_tol
                                {
                                    *dual_bound = inc.obj;
                                    status = CutLoopStatus::Optimal;
                                    break;
                                }
                            }
                        }
                    }

                    // 8b. Update CutPool activity every cut round and compact deactivated slack
                    // cuts in-loop when they accumulate so multi-round LPs stay compact and fast.
                    let mut active_duals: Vec<(CutId, f64)> =
                        Vec::with_capacity(active_cut_ids.len());
                    for (k, cid_opt) in active_cut_ids.iter().enumerate().skip(protected_prefix) {
                        if let Some(cid) = *cid_opt {
                            let r = base_n_rows + k;
                            if r < sol.dual.len() {
                                active_duals.push((cid, sol.dual[r]));
                            }
                        }
                    }
                    let _aging = cut_pool.update_activity(&sol.primal, Some(&active_duals));

                    let n_root_cuts = active_cuts.len().saturating_sub(protected_prefix);
                    if n_root_cuts >= 48 && round + 1 < config.max_rounds {
                        let mut keep_mask = vec![true; active_cuts.len()];
                        let mut inactive_cnt = 0usize;
                        for (k, cid_opt) in
                            active_cut_ids.iter().enumerate().skip(protected_prefix)
                        {
                            if let Some(cid) = *cid_opt {
                                let still_active =
                                    cut_pool.get(cid).map_or(false, |entry| entry.active);
                                if !still_active {
                                    keep_mask[k] = false;
                                    inactive_cnt += 1;
                                }
                            }
                        }
                        if inactive_cnt >= 32 && inactive_cnt * 3 >= n_root_cuts {
                            let simplex_cfg = solver.config().clone();
                            let comp = compact_root_cuts(
                                base_mip,
                                working_mip,
                                solver,
                                active_cuts,
                                Some(&mut active_cut_ids),
                                cut_pool,
                                sol,
                                basis,
                                protected_prefix,
                                &keep_mask,
                                &simplex_cfg,
                                deadline,
                            );
                            stats.cuts_purged += comp.purged_count;
                            stats.cut_reopt_iters += comp.reopt_iters;
                        }
                    }
                }
                DualStatus::Infeasible => {
                    if let Some(ref inc) = incumbent {
                        if any_rcf {
                            *dual_bound = inc.obj;
                            status = CutLoopStatus::Optimal;
                        } else {
                            status = CutLoopStatus::Finished;
                        }
                    } else {
                        status = CutLoopStatus::Infeasible;
                    }
                    break;
                }
                DualStatus::TimeLimit => {
                    status = CutLoopStatus::TimeLimit;
                    break;
                }
                DualStatus::DualCutoff => {
                    if let Some(ref inc) = incumbent {
                        *dual_bound = inc.obj;
                        status = CutLoopStatus::Optimal;
                    } else {
                        status = CutLoopStatus::Finished;
                    }
                    break;
                }
                DualStatus::IterationLimit => {
                    status = CutLoopStatus::Finished;
                    break;
                }
                DualStatus::Unbounded | DualStatus::NumericalError => {
                    status = CutLoopStatus::NumericalError;
                    break;
                }
            }

            // 9. Check if updated LP solution became integer feasible.
            if is_lp_integral(working_mip, &sol.primal, &config.tol) {
                if try_update_incumbent(
                    orig_mip,
                    working_mip,
                    undo,
                    &sol.primal,
                    "cut_lp",
                    &config.tol,
                    incumbent,
                ) {
                    *incumbent_updates += 1;
                }
                if is_gap_closed(
                    sense,
                    *dual_bound,
                    incumbent.as_ref(),
                    config.mip_abs_gap_tol,
                    config.mip_rel_gap_tol,
                ) {
                    status = CutLoopStatus::Optimal;
                    break;
                }
            } else if config.enable_round_heuristics {
                let mut rcfg = config.rounding.clone();
                rcfg.tol = config.tol;
                if let Some(hres) = run_rounding_suite(working_mip, &sol.primal, &rcfg) {
                    if try_update_incumbent(
                        orig_mip,
                        working_mip,
                        undo,
                        &hres.primal,
                        "rounding",
                        &config.tol,
                        incumbent,
                    ) {
                        *incumbent_updates += 1;
                    }
                }
            }

            // 10. Root Reduced-Cost Fixing whenever an incumbent exists.
            if config.enable_reduced_cost_fixing {
                if let Some(ref inc) = incumbent {
                    let (bt, vf, ivf) = apply_reduced_cost_fixing_detailed(
                        working_mip,
                        base_mip,
                        solver,
                        sol,
                        basis,
                        *dual_bound,
                        inc.obj,
                        &config.tol,
                    );
                    stats.rc_bounds_tightened += bt;
                    stats.rc_vars_fixed += vf;
                    stats.rc_int_vars_fixed += ivf;
                }
            }

            if is_gap_closed(
                sense,
                *dual_bound,
                incumbent.as_ref(),
                config.mip_abs_gap_tol,
                config.mip_rel_gap_tol,
            ) {
                status = CutLoopStatus::Optimal;
                break;
            }

            // 11. Progress-gated stall check: `< stall_rel_tol * (1 + |z|)` over `max_stall_rounds`.
            // Measure max of rounded dual-bound gain and raw LP bound gain so discrete
            // ObjGranularity steps never trigger false stall stops while raw LP is climbing.
            let db_imp = sense.sign() * (*dual_bound - prev_bound);
            let cur_raw_bound = sol.obj + obj_shift;
            let raw_imp = if cur_raw_bound.is_finite() && prev_raw_bound.is_finite() {
                sense.sign() * (cur_raw_bound - prev_raw_bound)
            } else {
                0.0
            };
            let imp = db_imp.max(raw_imp);
            let threshold = config.stall_rel_tol * (1.0 + prev_bound.abs());
            if imp < threshold {
                stall_rounds += 1;
                if stall_rounds >= config.max_stall_rounds {
                    stats.stall_stopped = true;
                    break;
                }
            } else {
                stall_rounds = 0;
            }
        }

        stats.time_s = t0.elapsed().as_secs_f64();
        (status, stats)
    }
}
