//! 1-Opt / 2-Opt / Flip-and-Polish Local Search (`local_search`).
//!
//! Fast incumbent neighborhood improvement within a tight microsecond and LP-solve budget:
//! 1. Direct 1-opt binary flips / +-1 integer steps (O(col_nnz), zero LP calls).
//! 2. Direct 2-opt swaps inside cliques, set-partitioning rows, and binding constraints (zero LP calls).
//! 3. Flip-and-polish 1-opt for mixed-binary/continuous problems (ranks candidates by cost,
//!    LP disagreement, and reduced cost; screens row compatibility in O(nnz); polishes continuous
//!    variables via warm-started `LpOracle`).
//! 4. Clique / equality 2-opt swap + continuous polish.
//!
//! Every returned solution is strictly verified via `nm_heur_fast::verify_mip_feasible`.

use std::time::Instant;

use nm_core::{Basis, CsrMatrix, MipProblem, Tolerances, VarType};
use nm_heur_fast::{
    effective_var_bounds, is_better_obj, polish_and_verify, verify_mip_feasible, LpOracle,
};
use nm_probing::{CliqueTable, ImplicationGraph};

use crate::polish::{polish_continuous_with_basis, polish_fixed_integers, PolishConfig};
use crate::prop::{extract_set_rows, CliqueContext, CsrView};
use crate::{AdvHeuristicKind, AdvHeuristicResult, AdvHeuristicStats};

/// Configuration for 1-opt / 2-opt / flip-and-polish local search.
#[derive(Debug, Clone)]
pub struct LocalSearchConfig {
    /// Enable zero-LP direct 1-opt moves.
    pub enable_1opt: bool,
    /// Enable zero-LP direct 2-opt swaps.
    pub enable_2opt: bool,
    /// Enable clique and set-partitioning swap generation.
    pub enable_clique_swaps: bool,
    /// Enable flip-and-polish 1-opt and 2-opt (using `LpOracle`) when continuous variables exist.
    pub enable_flip_and_polish: bool,
    /// Tight wall-clock budget in microseconds (`0` disables the wall-clock limit).
    pub time_limit_us: u64,
    /// Maximum LP polish calls across the entire local search invocation.
    pub max_lp_solves: usize,
    /// Per-call LP simplex iteration limit.
    pub lp_iter_limit: u64,
    /// Maximum 1-opt flip-and-polish candidates tested per round.
    pub max_1opt_candidates: usize,
    /// Maximum 2-opt swap pairs tested per round.
    pub max_2opt_pairs: usize,
    /// Maximum hill-climbing rounds.
    pub max_rounds: usize,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for LocalSearchConfig {
    fn default() -> Self {
        Self {
            enable_1opt: true,
            enable_2opt: true,
            enable_clique_swaps: true,
            enable_flip_and_polish: true,
            time_limit_us: 50_000, // 50 ms default ceiling
            max_lp_solves: 32,
            lp_iter_limit: 1_500,
            max_1opt_candidates: 32,
            max_2opt_pairs: 48,
            max_rounds: 3,
            tol: Tolerances::default(),
        }
    }
}

#[inline]
fn is_binary_col(mip: &MipProblem, col: usize, lo: f64, hi: f64, tol: &Tolerances) -> bool {
    match mip.var_types[col] {
        VarType::Binary => true,
        VarType::Integer => {
            lo.is_finite() && hi.is_finite() && lo >= -tol.int && hi <= 1.0 + tol.int
        }
        VarType::Continuous => false,
    }
}

/// Checks if applying `x[col] += delta` keeps every incident row within `[row_lo, row_hi]`.
#[inline]
fn direct_1opt_feasible(
    mip: &MipProblem,
    act: &[f64],
    row_lo: &[f64],
    row_hi: &[f64],
    col: usize,
    delta: f64,
    tol: &Tolerances,
) -> bool {
    let (rows, vals) = mip.lp.csc.col(col);
    for (&r, &a) in rows.iter().zip(vals.iter()) {
        if a == 0.0 {
            continue;
        }
        let ri = r as usize;
        let new_a = act[ri] + a * delta;
        if row_lo[ri].is_finite() && new_a < row_lo[ri] - tol.feas {
            return false;
        }
        if row_hi[ri].is_finite() && new_a > row_hi[ri] + tol.feas {
            return false;
        }
    }
    true
}

/// Applies `x[col] += delta` to `x` and `act`.
#[inline]
fn apply_1opt(mip: &MipProblem, x: &mut [f64], act: &mut [f64], col: usize, delta: f64) {
    x[col] += delta;
    if x[col] == -0.0 {
        x[col] = 0.0;
    }
    let (rows, vals) = mip.lp.csc.col(col);
    for (&r, &a) in rows.iter().zip(vals.iter()) {
        act[r as usize] += a * delta;
    }
}

/// Checks if applying `(x[c1] += d1, x[c2] += d2)` simultaneously keeps every touched row feasible.
/// Uses a stamped scratch buffer `row_delta` / `row_stamp` for zero per-pair allocations.
#[allow(clippy::too_many_arguments)]
fn direct_2opt_feasible(
    mip: &MipProblem,
    act: &[f64],
    row_lo: &[f64],
    row_hi: &[f64],
    c1: usize,
    d1: f64,
    c2: usize,
    d2: f64,
    row_delta: &mut [f64],
    row_stamp: &mut [u32],
    touched: &mut Vec<usize>,
    stamp: u32,
    tol: &Tolerances,
) -> bool {
    touched.clear();
    let (r1, v1) = mip.lp.csc.col(c1);
    for (&r, &a) in r1.iter().zip(v1.iter()) {
        if a == 0.0 {
            continue;
        }
        let ri = r as usize;
        row_stamp[ri] = stamp;
        row_delta[ri] = a * d1;
        touched.push(ri);
    }
    let (r2, v2) = mip.lp.csc.col(c2);
    for (&r, &a) in r2.iter().zip(v2.iter()) {
        if a == 0.0 {
            continue;
        }
        let ri = r as usize;
        if row_stamp[ri] == stamp {
            row_delta[ri] += a * d2;
        } else {
            row_stamp[ri] = stamp;
            row_delta[ri] = a * d2;
            touched.push(ri);
        }
    }
    for &ri in touched.iter() {
        let new_a = act[ri] + row_delta[ri];
        if row_lo[ri].is_finite() && new_a < row_lo[ri] - tol.feas {
            return false;
        }
        if row_hi[ri].is_finite() && new_a > row_hi[ri] + tol.feas {
            return false;
        }
    }
    true
}

/// Generates candidate 2-opt binary swap pairs `(col_a, da, col_b, db)` from cliques,
/// set-partitioning rows, and shared constraint rows.
#[allow(clippy::too_many_arguments)]
fn build_2opt_swap_candidates(
    mip: &MipProblem,
    csr: &CsrMatrix,
    x: &[f64],
    x_lp: Option<&[f64]>,
    reduced_costs: Option<&[f64]>,
    table: &CliqueTable,
    eff_lo: &[f64],
    eff_hi: &[f64],
    enable_clique_swaps: bool,
    has_continuous: bool,
    max_pairs: usize,
    tol: &Tolerances,
) -> Vec<(f64, usize, f64, usize, f64)> {
    let sense_sign = mip.lp.sense.sign();
    let mut pairs: Vec<(f64, usize, f64, usize, f64)> = Vec::new();

    // 1. Clique and set-partitioning swaps: active literal (true -> false) paired with inactive
    //    literal (false -> true) in the same clique or SOS1 row.
    if enable_clique_swaps {
        let set_rows = extract_set_rows(mip, csr, table, tol);
        let mut add_lit_group = |lits: &[nm_probing::Literal]| {
            if lits.len() < 2 || lits.len() > 256 {
                return;
            }
            // Find active literal(s) in group.
            for &la in lits {
                let (ca_u, va) = table.binary_map().lit_to_col_val(la);
                let ca = ca_u as usize;
                if eff_hi[ca] - eff_lo[ca] <= tol.int {
                    continue;
                }
                let is_true_a = (x[ca] >= 0.5) == va;
                if !is_true_a {
                    continue;
                }
                let da = if va { -1.0 } else { 1.0 };

                for &lb in lits {
                    if lb.bin_var() == la.bin_var() {
                        continue;
                    }
                    let (cb_u, vb) = table.binary_map().lit_to_col_val(lb);
                    let cb = cb_u as usize;
                    if eff_hi[cb] - eff_lo[cb] <= tol.int {
                        continue;
                    }
                    let is_true_b = (x[cb] >= 0.5) == vb;
                    if is_true_b {
                        continue;
                    }
                    let db = if vb { 1.0 } else { -1.0 };

                    let obj_delta = sense_sign * (mip.lp.obj[ca] * da + mip.lp.obj[cb] * db);
                    let lp_bonus = x_lp.map_or(0.0, |xlp| {
                        let v_b = if vb { xlp[cb] } else { 1.0 - xlp[cb] };
                        let v_a = if va { xlp[ca] } else { 1.0 - xlp[ca] };
                        (v_b - v_a).max(0.0)
                    });
                    let rc_bonus = reduced_costs.map_or(0.0, |rc| {
                        let d_rc = sense_sign * (rc[ca] * da + rc[cb] * db);
                        if d_rc < 0.0 {
                            -d_rc
                        } else {
                            0.0
                        }
                    });
                    // For pure integer problems, require direct objective improvement.
                    // For mixed-binary, allow swaps with strong LP/RC signal too because
                    // continuous flow re-optimization can lower the total objective!
                    if obj_delta < -1e-9 || (has_continuous && (lp_bonus > 0.1 || rc_bonus > 1e-6)) {
                        let score = obj_delta - 0.5 * lp_bonus * (1.0 + obj_delta.abs()) - rc_bonus;
                        pairs.push((score, ca, da, cb, db));
                    }
                }
            }
        };

        for sr in &set_rows {
            add_lit_group(&sr.lits);
        }
        let clique_cap = table.n_cliques().min(2_048);
        for cid in 0..clique_cap {
            add_lit_group(table.clique(cid));
        }
    }

    // 2. General row-coupled binary swaps (pairs sharing a row with same sign: one at 1 -> 0,
    //    one at 0 -> 1, or opposite sign both moving together).
    let row_cap = mip.n_rows().min(2_048);
    let mut ones_in_row: Vec<(usize, f64)> = Vec::new();
    let mut zeros_in_row: Vec<(usize, f64)> = Vec::new();

    for r in 0..row_cap {
        let (cols, vals) = csr.row(r);
        if cols.len() < 2 || cols.len() > 64 {
            continue;
        }
        ones_in_row.clear();
        zeros_in_row.clear();
        for (&cu, &a) in cols.iter().zip(vals.iter()) {
            if a.abs() <= tol.zero {
                continue;
            }
            let c = cu as usize;
            if eff_hi[c] - eff_lo[c] <= tol.int || !is_binary_col(mip, c, eff_lo[c], eff_hi[c], tol) {
                continue;
            }
            if x[c] >= 0.5 {
                ones_in_row.push((c, a));
            } else {
                zeros_in_row.push((c, a));
            }
        }
        if ones_in_row.is_empty() || zeros_in_row.is_empty() {
            continue;
        }
        // Keep only the top few by cost in this row to stay O(row_len).
        ones_in_row.sort_unstable_by(|&(c1, _), &(c2, _)| {
            (sense_sign * mip.lp.obj[c2])
                .total_cmp(&(sense_sign * mip.lp.obj[c1]))
                .then_with(|| c1.cmp(&c2))
        });
        zeros_in_row.sort_unstable_by(|&(c1, _), &(c2, _)| {
            (sense_sign * mip.lp.obj[c1])
                .total_cmp(&(sense_sign * mip.lp.obj[c2]))
                .then_with(|| c1.cmp(&c2))
        });

        let lim_o = ones_in_row.len().min(6);
        let lim_z = zeros_in_row.len().min(6);
        for &(ca, aa) in &ones_in_row[..lim_o] {
            for &(cb, ab) in &zeros_in_row[..lim_z] {
                if aa * ab <= 0.0 {
                    continue; // Same-sign pair cancels when ca: 1->0 and cb: 0->1.
                }
                let obj_delta = sense_sign * (-mip.lp.obj[ca] + mip.lp.obj[cb]);
                let lp_bonus = x_lp.map_or(0.0, |xlp| (xlp[cb] - xlp[ca]).max(0.0));
                if obj_delta < -1e-9 || (has_continuous && lp_bonus > 0.15) {
                    let score = obj_delta - 0.5 * lp_bonus * (1.0 + obj_delta.abs());
                    pairs.push((score, ca, -1.0, cb, 1.0));
                }
            }
        }
    }

    // 3. For mixed-binary/continuous problems (fixed-charge network design / CFLP / lot sizing),
    //    binaries are often coupled 2 hops apart through continuous flow rows. Pair top expensive
    //    active binaries (1 -> 0) with top LP-favored / low-cost inactive binaries (0 -> 1).
    if has_continuous {
        let max_c = mip.lp.obj.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));
        let mut active_bins: Vec<(f64, usize)> = Vec::new();
        let mut inactive_bins: Vec<(f64, usize)> = Vec::new();
        for j in 0..mip.n_cols() {
            if eff_hi[j] - eff_lo[j] <= tol.int || !is_binary_col(mip, j, eff_lo[j], eff_hi[j], tol)
            {
                continue;
            }
            let c_norm = (sense_sign * mip.lp.obj[j]) / max_c;
            if x[j] >= 0.5 {
                let lp_low = x_lp.map_or(0.0, |xlp| (1.0 - xlp[j]).clamp(0.0, 1.0));
                // Higher score = better candidate to close (1 -> 0).
                active_bins.push((c_norm + 0.75 * lp_low, j));
            } else {
                let lp_hi = x_lp.map_or(0.0, |xlp| xlp[j].clamp(0.0, 1.0));
                // Higher score = better candidate to open (0 -> 1).
                inactive_bins.push((-c_norm + 1.0 * lp_hi, j));
            }
        }
        active_bins.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        inactive_bins.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let top_a = active_bins.len().min(6);
        let top_b = inactive_bins.len().min(6);
        for &(sa, ca) in &active_bins[..top_a] {
            for &(sb, cb) in &inactive_bins[..top_b] {
                let obj_delta = sense_sign * (-mip.lp.obj[ca] + mip.lp.obj[cb]);
                let score = obj_delta / max_c - 0.5 * (sa + sb);
                pairs.push((score, ca, -1.0, cb, 1.0));
            }
        }
    }

    // Sort by best score (lowest first) and deduplicate pairs deterministically.
    pairs.sort_unstable_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.3.cmp(&b.3))
    });
    pairs.dedup_by(|a, b| (a.1 == b.1 && a.3 == b.3) || (a.1 == b.3 && a.3 == b.1));
    pairs.truncate(max_pairs.saturating_mul(4).max(max_pairs));
    pairs
}

/// Runs 1-opt / 2-opt / flip-and-polish local search starting from `incumbent`.
///
/// Returns `Some(AdvHeuristicResult)` if a strictly better verified feasible incumbent was found
/// (or if `incumbent` was unpolished/slightly infeasible and continuous polish produced a valid
/// solution), or `None` if no improvement was found within the configured budget.
///
/// Every returned solution is guaranteed to pass `nm_heur_fast::verify_mip_feasible`.
#[allow(clippy::too_many_arguments)]
pub fn run_local_search(
    mip: &MipProblem,
    incumbent: &[f64],
    x_lp: Option<&[f64]>,
    reduced_costs: Option<&[f64]>,
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    config: &LocalSearchConfig,
) -> Option<AdvHeuristicResult> {
    let t0 = Instant::now();
    let n = mip.n_cols();
    let m = mip.n_rows();
    let tol = &config.tol;

    if incumbent.len() != n || incumbent.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let x_lp = x_lp.filter(|s| s.len() == n && s.iter().all(|v| v.is_finite()));
    let reduced_costs = reduced_costs.filter(|s| s.len() == n && s.iter().all(|v| v.is_finite()));

    let time_exceeded = |t0: &Instant| {
        config.time_limit_us > 0 && (t0.elapsed().as_micros() as u64) >= config.time_limit_us
    };

    let has_continuous = mip.var_types.iter().any(|&vt| vt == VarType::Continuous);
    let mut stats = AdvHeuristicStats::default();
    let mut basis: Option<Basis> = None;

    // Establish verified starting point and baseline objective.
    let orig_verified = polish_and_verify(mip, incumbent, tol);
    let (mut best_x, mut best_obj, orig_obj) = match orig_verified {
        Some((x0, o0)) => (x0, o0, Some(o0)),
        None => {
            // Try repairing continuous variables first via polish_continuous.
            if !has_continuous || config.max_lp_solves == 0 {
                return None;
            }
            let pcfg = PolishConfig {
                lp_iter_limit: config.lp_iter_limit,
                precheck_rows: true,
                tol: *tol,
            };
            let out = polish_continuous_with_basis(mip, incumbent, oracle, None, &pcfg);
            stats.lp_solves += out.lp_solves;
            stats.lp_iters += out.lp_iters;
            basis = out.basis;
            let res = out.result?;
            (res.primal, res.obj, None)
        }
    };

    let mut improved = orig_obj.is_none();
    let mut last_kind = AdvHeuristicKind::ContinuousPolish;

    // If continuous variables exist and we started from a raw incumbent, polish continuous vars once.
    if has_continuous
        && orig_obj.is_some()
        && config.enable_flip_and_polish
        && (stats.lp_solves as usize) < config.max_lp_solves
        && !time_exceeded(&t0)
    {
        let pcfg = PolishConfig {
            lp_iter_limit: config.lp_iter_limit,
            precheck_rows: true,
            tol: *tol,
        };
        let out = polish_continuous_with_basis(mip, &best_x, oracle, basis.as_ref(), &pcfg);
        stats.lp_solves += out.lp_solves;
        stats.lp_iters += out.lp_iters;
        if out.basis.is_some() {
            basis = out.basis;
        }
        if let Some(res) = out.result {
            if is_better_obj(mip.lp.sense, res.obj, best_obj, 1e-9)
                && verify_mip_feasible(mip, &res.primal, tol)
            {
                best_x = res.primal;
                best_obj = res.obj;
                improved = true;
                stats.moves_accepted += 1;
                last_kind = AdvHeuristicKind::ContinuousPolish;
            }
        }
    }

    let csr_view = CsrView::from_mip(mip);
    let csr = csr_view.as_csr();
    let ctx = CliqueContext::from_optional(mip, clique_table, impl_graph, tol);
    stats.cliques_used = ctx.table().n_cliques() as u64;

    let (row_lo, row_hi) = mip.lp.all_row_bounds();
    let mut eff_lo = Vec::with_capacity(n);
    let mut eff_hi = Vec::with_capacity(n);
    for j in 0..n {
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        eff_lo.push(lo);
        eff_hi.push(hi);
    }

    let sense_sign = mip.lp.sense.sign();
    let mut act = mip.lp.eval_row_activities(&best_x);
    let mut row_delta = vec![0.0f64; m];
    let mut row_stamp = vec![0u32; m];
    let mut touched = Vec::with_capacity(64);
    let mut stamp = 0u32;

    let mut work_lo = vec![0.0f64; n];
    let mut work_hi = vec![0.0f64; n];

    for _round in 0..config.max_rounds {
        if time_exceeded(&t0) {
            break;
        }
        let mut round_improved = false;

        // ------------------------------------------------------------------
        // Phase 1: Zero-LP Direct 1-Opt (binary flip / integer +-1 step).
        // ------------------------------------------------------------------
        if config.enable_1opt {
            let mut cands: Vec<(f64, usize, f64)> = Vec::new();
            for j in 0..n {
                if !mip.var_types[j].is_integral() || eff_hi[j] - eff_lo[j] <= tol.int {
                    continue;
                }
                let c_min = sense_sign * mip.lp.obj[j];
                if c_min.abs() <= 1e-12 {
                    continue;
                }
                let delta = if c_min > 0.0 { -1.0 } else { 1.0 };
                let target = best_x[j] + delta;
                if target < eff_lo[j] - tol.feas || target > eff_hi[j] + tol.feas {
                    continue;
                }
                cands.push((c_min * delta, j, delta));
            }
            cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let mut trial_x = best_x.clone();
            let mut trial_act = act.clone();
            let mut accepted_in_pass = false;

            for &(_, j, delta) in &cands {
                if time_exceeded(&t0) {
                    break;
                }
                stats.moves_tried += 1;
                if direct_1opt_feasible(mip, &trial_act, &row_lo, &row_hi, j, delta, tol) {
                    apply_1opt(mip, &mut trial_x, &mut trial_act, j, delta);
                    accepted_in_pass = true;
                }
            }

            if accepted_in_pass {
                if let Some((clean, obj)) = polish_and_verify(mip, &trial_x, tol) {
                    if is_better_obj(mip.lp.sense, obj, best_obj, 1e-9)
                        && verify_mip_feasible(mip, &clean, tol)
                    {
                        best_x = clean;
                        best_obj = obj;
                        act = mip.lp.eval_row_activities(&best_x);
                        improved = true;
                        round_improved = true;
                        stats.moves_accepted += 1;
                        last_kind = AdvHeuristicKind::LocalSearch1Opt;
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 2: Zero-LP Direct 2-Opt Swaps (cliques, SOS1, shared rows).
        // ------------------------------------------------------------------
        if config.enable_2opt && !time_exceeded(&t0) {
            let pairs = build_2opt_swap_candidates(
                mip,
                csr,
                &best_x,
                x_lp,
                reduced_costs,
                ctx.table(),
                &eff_lo,
                &eff_hi,
                config.enable_clique_swaps,
                false, // Direct 2-opt requires strict direct obj improvement.
                config.max_2opt_pairs,
                tol,
            );
            let mut trial_x = best_x.clone();
            let mut trial_act = act.clone();
            let mut accepted_in_pass = false;

            for &(_, c1, d1, c2, d2) in pairs.iter().take(config.max_2opt_pairs.saturating_mul(2)) {
                if time_exceeded(&t0) {
                    break;
                }
                // Guard against stale coordinates after an earlier swap in this same pass.
                let n1 = trial_x[c1] + d1;
                let n2 = trial_x[c2] + d2;
                if n1 < eff_lo[c1] - tol.feas
                    || n1 > eff_hi[c1] + tol.feas
                    || n2 < eff_lo[c2] - tol.feas
                    || n2 > eff_hi[c2] + tol.feas
                {
                    continue;
                }
                let obj_delta = sense_sign * (mip.lp.obj[c1] * d1 + mip.lp.obj[c2] * d2);
                if obj_delta >= -1e-9 {
                    continue;
                }
                stamp = stamp.wrapping_add(1);
                if stamp == 0 {
                    row_stamp.fill(0);
                    stamp = 1;
                }
                stats.moves_tried += 1;
                if direct_2opt_feasible(
                    mip,
                    &trial_act,
                    &row_lo,
                    &row_hi,
                    c1,
                    d1,
                    c2,
                    d2,
                    &mut row_delta,
                    &mut row_stamp,
                    &mut touched,
                    stamp,
                    tol,
                ) {
                    apply_1opt(mip, &mut trial_x, &mut trial_act, c1, d1);
                    apply_1opt(mip, &mut trial_x, &mut trial_act, c2, d2);
                    accepted_in_pass = true;
                }
            }

            if accepted_in_pass {
                if let Some((clean, obj)) = polish_and_verify(mip, &trial_x, tol) {
                    if is_better_obj(mip.lp.sense, obj, best_obj, 1e-9)
                        && verify_mip_feasible(mip, &clean, tol)
                    {
                        best_x = clean;
                        best_obj = obj;
                        act = mip.lp.eval_row_activities(&best_x);
                        improved = true;
                        round_improved = true;
                        stats.moves_accepted += 1;
                        last_kind = AdvHeuristicKind::LocalSearch2Opt;
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 3: Flip-and-Polish 1-Opt (for mixed-binary/continuous MIPs).
        // ------------------------------------------------------------------
        if has_continuous
            && config.enable_1opt
            && config.enable_flip_and_polish
            && (stats.lp_solves as usize) < config.max_lp_solves
            && !time_exceeded(&t0)
        {
            let mut flip_cands: Vec<(f64, usize, f64)> = Vec::new();
            let max_c = mip.lp.obj.iter().fold(1.0f64, |acc, &v| acc.max(v.abs()));

            for j in 0..n {
                if !is_binary_col(mip, j, eff_lo[j], eff_hi[j], tol)
                    || eff_hi[j] - eff_lo[j] <= tol.int
                {
                    continue;
                }
                let cur_one = best_x[j] >= 0.5;
                let target = if cur_one { 0.0 } else { 1.0 };
                let delta = target - best_x[j];
                let norm_obj_delta = (sense_sign * mip.lp.obj[j] * delta) / max_c;

                let lp_pull = x_lp.map_or(0.0, |xlp| {
                    // Positive if LP pulls `j` toward `target`.
                    if cur_one {
                        (1.0 - xlp[j]).clamp(0.0, 1.0)
                    } else {
                        xlp[j].clamp(0.0, 1.0)
                    }
                });
                let rc_pull = reduced_costs.map_or(0.0, |rc| {
                    let d_rc = sense_sign * rc[j] * delta;
                    if d_rc < 0.0 {
                        (-d_rc / max_c).min(2.0)
                    } else {
                        0.0
                    }
                });

                // Rank favorably when closing an expensive variable (1->0), opening a cheap/LP-favored
                // variable (0->1), or matching strong reduced-cost/LP pull.
                let promising = norm_obj_delta < -1e-9 || lp_pull > 0.1 || rc_pull > 1e-6;
                if promising {
                    let score = norm_obj_delta - 0.75 * lp_pull - 0.5 * rc_pull;
                    flip_cands.push((score, j, target));
                }
            }
            flip_cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let pcfg = PolishConfig {
                lp_iter_limit: config.lp_iter_limit,
                precheck_rows: true,
                tol: *tol,
            };

            for &(_, j, target) in flip_cands.iter().take(config.max_1opt_candidates) {
                if (stats.lp_solves as usize) >= config.max_lp_solves || time_exceeded(&t0) {
                    break;
                }
                // Skip if an earlier move in this pass already set `j` to `target`.
                if (best_x[j].round() - target).abs() <= 0.5 {
                    continue;
                }
                // Populate working bounds from `best_x` with column `j` flipped.
                for k in 0..n {
                    if mip.var_types[k].is_integral() {
                        let v = if k == j { target } else { best_x[k].round() };
                        work_lo[k] = v;
                        work_hi[k] = v;
                    } else {
                        work_lo[k] = eff_lo[k];
                        work_hi[k] = eff_hi[k];
                    }
                }
                stats.moves_tried += 1;
                let out = polish_fixed_integers(
                    mip,
                    &work_lo,
                    &work_hi,
                    oracle,
                    basis.as_ref(),
                    &pcfg,
                );
                stats.lp_solves += out.lp_solves;
                stats.lp_iters += out.lp_iters;
                if out.basis.is_some() {
                    basis = out.basis;
                }
                if let Some(res) = out.result {
                    if is_better_obj(mip.lp.sense, res.obj, best_obj, 1e-9)
                        && verify_mip_feasible(mip, &res.primal, tol)
                    {
                        best_x = res.primal;
                        best_obj = res.obj;
                        act = mip.lp.eval_row_activities(&best_x);
                        // Free zero-LP sweep: close any newly redundant open binaries after
                        // continuous flow re-optimization.
                        let mut swept = false;
                        let mut trial_x = best_x.clone();
                        let mut trial_act = act.clone();
                        for k in 0..n {
                            if !mip.var_types[k].is_integral() || eff_hi[k] - eff_lo[k] <= tol.int {
                                continue;
                            }
                            let c_min = sense_sign * mip.lp.obj[k];
                            if c_min.abs() <= 1e-12 {
                                continue;
                            }
                            let d = if c_min > 0.0 { -1.0 } else { 1.0 };
                            let t = trial_x[k] + d;
                            if t >= eff_lo[k] - tol.feas
                                && t <= eff_hi[k] + tol.feas
                                && direct_1opt_feasible(
                                    mip,
                                    &trial_act,
                                    &row_lo,
                                    &row_hi,
                                    k,
                                    d,
                                    tol,
                                )
                            {
                                apply_1opt(mip, &mut trial_x, &mut trial_act, k, d);
                                swept = true;
                            }
                        }
                        if swept {
                            if let Some((clean, obj)) = polish_and_verify(mip, &trial_x, tol) {
                                if is_better_obj(mip.lp.sense, obj, best_obj, 1e-9)
                                    && verify_mip_feasible(mip, &clean, tol)
                                {
                                    best_x = clean;
                                    best_obj = obj;
                                    act = mip.lp.eval_row_activities(&best_x);
                                }
                            }
                        }
                        improved = true;
                        round_improved = true;
                        stats.moves_accepted += 1;
                        last_kind = AdvHeuristicKind::LocalSearch1Opt;
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Phase 4: 2-Opt Swap + Continuous Polish (mixed-binary/continuous).
        // ------------------------------------------------------------------
        if has_continuous
            && config.enable_2opt
            && config.enable_flip_and_polish
            && (stats.lp_solves as usize) < config.max_lp_solves
            && !time_exceeded(&t0)
        {
            let pairs = build_2opt_swap_candidates(
                mip,
                csr,
                &best_x,
                x_lp,
                reduced_costs,
                ctx.table(),
                &eff_lo,
                &eff_hi,
                config.enable_clique_swaps,
                true,
                config.max_2opt_pairs,
                tol,
            );
            let pcfg = PolishConfig {
                lp_iter_limit: config.lp_iter_limit,
                precheck_rows: true,
                tol: *tol,
            };

            for &(_, c1, d1, c2, d2) in pairs.iter().take(config.max_2opt_pairs) {
                if (stats.lp_solves as usize) >= config.max_lp_solves || time_exceeded(&t0) {
                    break;
                }
                let n1 = (best_x[c1] + d1).round();
                let n2 = (best_x[c2] + d2).round();
                if n1 < eff_lo[c1] - tol.feas
                    || n1 > eff_hi[c1] + tol.feas
                    || n2 < eff_lo[c2] - tol.feas
                    || n2 > eff_hi[c2] + tol.feas
                {
                    continue;
                }
                for k in 0..n {
                    if mip.var_types[k].is_integral() {
                        let v = if k == c1 {
                            n1
                        } else if k == c2 {
                            n2
                        } else {
                            best_x[k].round()
                        };
                        work_lo[k] = v;
                        work_hi[k] = v;
                    } else {
                        work_lo[k] = eff_lo[k];
                        work_hi[k] = eff_hi[k];
                    }
                }
                stats.moves_tried += 1;
                let out = polish_fixed_integers(
                    mip,
                    &work_lo,
                    &work_hi,
                    oracle,
                    basis.as_ref(),
                    &pcfg,
                );
                stats.lp_solves += out.lp_solves;
                stats.lp_iters += out.lp_iters;
                if out.basis.is_some() {
                    basis = out.basis;
                }
                if let Some(res) = out.result {
                    if is_better_obj(mip.lp.sense, res.obj, best_obj, 1e-9)
                        && verify_mip_feasible(mip, &res.primal, tol)
                    {
                        best_x = res.primal;
                        best_obj = res.obj;
                        act = mip.lp.eval_row_activities(&best_x);
                        improved = true;
                        round_improved = true;
                        stats.moves_accepted += 1;
                        last_kind = AdvHeuristicKind::LocalSearch2Opt;
                    }
                }
            }
        }

        if !round_improved {
            break;
        }
    }

    if !improved || !verify_mip_feasible(mip, &best_x, tol) {
        return None;
    }

    stats.elapsed_us = t0.elapsed().as_micros() as u64;
    Some(AdvHeuristicResult {
        kind: last_kind,
        primal: best_x,
        obj: best_obj,
        stats,
    })
}
