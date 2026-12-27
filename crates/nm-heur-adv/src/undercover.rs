//! Undercover / Fractionality-Guided Root Fixing heuristic (`undercover`).
//!
//! Greedily selects a minimal cover `C` of fractional integer variables whose fixing disconnects
//! coupled integer constraints (so every row retains at most one unfixed fractional integer) or
//! covers variable-bound/fixed-charge rows, fixes `C` toward LP / lock-guided integer values with
//! full clique + implication + row-activity propagation, solves the simplified LP, and iteratively
//! polishes/rounds any residual fractional variables to discover verified feasible incumbents.

use std::time::Instant;

use nm_core::{Basis, CsrMatrix, LpStatus, MipProblem, Tolerances};
use nm_heur_fast::{
    is_better_obj, polish_and_verify, verify_mip_feasible, LpOracle, LpOracleRequest, VarLocks,
};
use nm_probing::{CliqueTable, ImplicationGraph};

use crate::clique_round::{clique_rounding_internal, CliqueRoundConfig, CliqueRoundMode};
use crate::polish::{polish_fixed_integers, PolishConfig};
use crate::prop::{
    extract_set_rows, CliqueContext, CliquePropCheckpoint, CliquePropagator, CsrView, SetRow,
};
use crate::{AdvHeuristicKind, AdvHeuristicResult, AdvHeuristicStats};

/// Strategy determining which integer value each cover variable is fixed to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UndercoverFixRule {
    /// Round each cover variable to its nearest integer (`round(x_lp[j])`).
    NearestLp,
    /// Round each cover variable toward the direction with fewer constraint locks (highly
    /// effective on variable-bound, fixed-charge, and set-covering problems).
    FewerLocks,
    /// Round binaries with positive LP mass (`>= 0.15`) and non-excessive up-locks UP to `1.0`,
    /// preserving capacity for continuous flows in network-design / CFLP / lot-sizing MIPs.
    UpBiased,
    /// Bias rounding toward the favorable objective direction unless `x_lp[j]` is very close to
    /// the opposite integer.
    ObjectiveGuided,
}

/// Configuration for the Undercover / Fractionality-Guided Root Fixing heuristic.
#[derive(Debug, Clone)]
pub struct UndercoverConfig {
    /// Fixing value rules to try in sequence.
    pub fix_rules: Vec<UndercoverFixRule>,
    /// Maximum iterative cover-and-solve rounds per fixing rule.
    pub max_rounds: usize,
    /// Minimum fraction of currently fractional variables to include in a cover when the
    /// coupled-row cover is empty or tiny (e.g. pure variable-bound fixed-charge rows).
    pub fallback_cover_frac: f64,
    /// Maximum LP oracle calls per fixing rule.
    pub max_lp_solves: usize,
    /// Per-call LP simplex iteration limit.
    pub lp_iter_limit: u64,
    /// Maximum row pops per propagation call.
    pub max_prop_pops: usize,
    /// Run a quick zero-LP clique rounding attempt on intermediate simplified LP solutions.
    pub run_residual_clique_round: bool,
    /// Optional objective cutoff in original problem sense.
    pub cutoff_obj: Option<f64>,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for UndercoverConfig {
    fn default() -> Self {
        Self {
            fix_rules: vec![
                UndercoverFixRule::FewerLocks,
                UndercoverFixRule::UpBiased,
                UndercoverFixRule::NearestLp,
                UndercoverFixRule::ObjectiveGuided,
            ],
            max_rounds: 8,
            fallback_cover_frac: 0.5,
            max_lp_solves: 20,
            lp_iter_limit: 3_000,
            max_prop_pops: 4_096,
            run_residual_clique_round: true,
            cutoff_obj: None,
            tol: Tolerances::default(),
        }
    }
}

/// Greedily selects a minimal cover of fractional unfixed integer variables whose fixing
/// leaves every constraint row with at most one unfixed fractional integer variable.
///
/// If no constraint couples `>= 2` fractional integers (e.g. variable-bound fixed-charge models
/// where each binary appears alone in capacity rows), falls back to selecting the highest-degree /
/// closest-to-integer fractional variables covering active fractional rows (up to
/// `fallback_cover_frac` of the fractional set, at least 1).
pub fn select_undercover_set(
    mip: &MipProblem,
    csr: &CsrMatrix,
    x_lp: &[f64],
    prop_lo: &[f64],
    prop_hi: &[f64],
    fallback_cover_frac: f64,
    tol: &Tolerances,
) -> Vec<usize> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    if x_lp.len() != n || prop_lo.len() != n || prop_hi.len() != n {
        return Vec::new();
    }

    let mut is_frac = vec![false; n];
    let mut frac_cols: Vec<usize> = Vec::new();
    for j in 0..n {
        if !mip.var_types[j].is_integral() {
            continue;
        }
        let lo = prop_lo[j];
        let hi = prop_hi[j];
        if hi - lo <= tol.int {
            continue;
        }
        let val = x_lp[j].clamp(lo, hi);
        if val.is_finite() && !tol.is_integer(val) {
            is_frac[j] = true;
            frac_cols.push(j);
        }
    }

    if frac_cols.is_empty() {
        return Vec::new();
    }

    // Count fractional integer variables per row and compute fractional distance per column.
    let mut row_frac_count = vec![0usize; m];
    let mut frac_dist = vec![0.0f64; n];
    for &j in &frac_cols {
        let val = x_lp[j].clamp(prop_lo[j], prop_hi[j]);
        let fd = (val - val.floor()).min(val.ceil() - val).max(0.0);
        frac_dist[j] = fd;
        let (rows, vals) = mip.lp.csc.col(j);
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            if a.abs() > tol.zero {
                row_frac_count[r as usize] += 1;
            }
        }
    }

    // Stage 1: Greedy vertex cover of all rows with >= 2 fractional integers.
    let mut in_cover = vec![false; n];
    let mut cover: Vec<usize> = Vec::new();

    // Precompute how many coupled rows (count >= 2) each fractional column touches.
    let mut coupled_deg = vec![0usize; n];
    let mut total_coupled_rows = 0usize;
    for r in 0..m {
        if row_frac_count[r] >= 2 {
            total_coupled_rows += 1;
            let (cols, vals) = csr.row(r);
            for (&cu, &a) in cols.iter().zip(vals.iter()) {
                let c = cu as usize;
                if a.abs() > tol.zero && is_frac[c] {
                    coupled_deg[c] += 1;
                }
            }
        }
    }

    while total_coupled_rows > 0 {
        let mut best: Option<(f64, usize)> = None;
        for &j in &frac_cols {
            if in_cover[j] || coupled_deg[j] == 0 {
                continue;
            }
            // Prefer high coupled-row coverage and values close to an integer.
            let score = (coupled_deg[j] as f64) / (0.15 + frac_dist[j]);
            let better = match best {
                None => true,
                Some((bs, bj)) => score > bs + 1e-12 || ((score - bs).abs() <= 1e-12 && j < bj),
            };
            if better {
                best = Some((score, j));
            }
        }
        let Some((_, chosen)) = best else {
            break;
        };

        in_cover[chosen] = true;
        cover.push(chosen);

        let (rows, vals) = mip.lp.csc.col(chosen);
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            if a.abs() <= tol.zero {
                continue;
            }
            let ri = r as usize;
            if row_frac_count[ri] == 0 {
                continue;
            }
            let prev = row_frac_count[ri];
            row_frac_count[ri] -= 1;
            if prev == 2 {
                // Row `ri` just dropped from 2 -> 1 fractional variables (now decoupled!).
                total_coupled_rows -= 1;
                let (rcols, rvals) = csr.row(ri);
                for (&cu, &ra) in rcols.iter().zip(rvals.iter()) {
                    let c = cu as usize;
                    if ra.abs() > tol.zero && is_frac[c] && !in_cover[c] {
                        coupled_deg[c] = coupled_deg[c].saturating_sub(1);
                    }
                }
            }
        }
    }

    // Stage 2: If no coupled rows existed (e.g. pure VUB / fixed-charge rows with 1 binary each),
    // select the top fraction of fractional variables ranked by column degree / closeness.
    if cover.is_empty() {
        let target_n = ((frac_cols.len() as f64) * fallback_cover_frac.clamp(0.1, 1.0))
            .ceil()
            .max(1.0) as usize;
        let mut ranked: Vec<(f64, usize)> = frac_cols
            .iter()
            .map(|&j| {
                let deg = mip.lp.csc.col(j).0.len().max(1) as f64;
                let score = deg / (0.15 + frac_dist[j]);
                (score, j)
            })
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, j) in ranked.iter().take(target_n) {
            cover.push(j);
        }
    }

    cover
}

/// Computes `(primary_val, alt_val)` integer fixing targets for column `col` under `rule`.
fn choose_fix_values(
    mip: &MipProblem,
    col: usize,
    val: f64,
    lo: f64,
    hi: f64,
    locks: &VarLocks,
    rule: UndercoverFixRule,
) -> (f64, f64) {
    let floor_v = val.floor().max(lo);
    let ceil_v = val.ceil().min(hi);
    if (ceil_v - floor_v).abs() <= 0.5 {
        return (floor_v, floor_v);
    }
    let f_down = (val - floor_v).max(0.0);
    let f_up = (ceil_v - val).max(0.0);
    let sense_sign = mip.lp.sense.sign();
    let is_bin = lo >= -1e-6 && hi <= 1.0 + 1e-6;

    let round_up = match rule {
        UndercoverFixRule::NearestLp => {
            if (f_up - f_down).abs() <= 1e-9 {
                locks.up[col] < locks.down[col]
                    || (locks.up[col] == locks.down[col] && sense_sign * mip.lp.obj[col] < 0.0)
            } else {
                f_up < f_down
            }
        }
        UndercoverFixRule::FewerLocks => {
            if locks.up[col] < locks.down[col] {
                true
            } else if locks.down[col] < locks.up[col] {
                false
            } else {
                f_up < f_down
            }
        }
        UndercoverFixRule::UpBiased => {
            if is_bin && val >= 0.15 && locks.up[col] <= locks.down[col].saturating_add(1) {
                true
            } else if locks.up[col] == 0 {
                true
            } else if locks.down[col] == 0 {
                false
            } else {
                f_up < f_down
            }
        }
        UndercoverFixRule::ObjectiveGuided => {
            if f_down < 0.08 {
                false
            } else if f_up < 0.08 {
                true
            } else {
                let c_min = sense_sign * mip.lp.obj[col];
                if c_min.abs() > 1e-12 {
                    c_min < 0.0
                } else {
                    f_up < f_down
                }
            }
        }
    };

    if round_up {
        (ceil_v, floor_v)
    } else {
        (floor_v, ceil_v)
    }
}

/// Runs a single Undercover pass with one [`UndercoverFixRule`].
#[allow(clippy::too_many_arguments)]
fn run_undercover_pass(
    mip: &MipProblem,
    csr: &CsrMatrix,
    x_lp_init: &[f64],
    table: &CliqueTable,
    impl_graph: &ImplicationGraph,
    set_rows: &[SetRow],
    locks: &VarLocks,
    oracle: &mut dyn LpOracle,
    rule: UndercoverFixRule,
    config: &UndercoverConfig,
) -> Option<AdvHeuristicResult> {
    let t0 = Instant::now();
    let n = mip.n_cols();
    let tol = &config.tol;
    let passes_cutoff = |obj: f64| {
        config
            .cutoff_obj
            .map_or(true, |cut| is_better_obj(mip.lp.sense, obj, cut, 1e-9))
    };

    let mut prop = CliquePropagator::new(mip, table, impl_graph, *tol).ok()?;
    if prop.propagate_all(mip, csr, config.max_prop_pops).is_err() {
        return None;
    }

    let mut x_cur = x_lp_init.to_vec();
    let mut basis: Option<Basis> = None;
    let mut stats = AdvHeuristicStats {
        cliques_used: table.n_cliques() as u64,
        ..AdvHeuristicStats::default()
    };
    let mut best: Option<AdvHeuristicResult> = None;

    let consider = |primal: Vec<f64>,
                    obj: f64,
                    st: &AdvHeuristicStats,
                    best: &mut Option<AdvHeuristicResult>| {
        if !verify_mip_feasible(mip, &primal, tol) || !passes_cutoff(obj) {
            return;
        }
        let better = best
            .as_ref()
            .map_or(true, |cur| is_better_obj(mip.lp.sense, obj, cur.obj, 1e-9));
        if better {
            let mut s = st.clone();
            s.elapsed_us = t0.elapsed().as_micros() as u64;
            *best = Some(AdvHeuristicResult {
                kind: AdvHeuristicKind::Undercover,
                primal,
                obj,
                stats: s,
            });
        }
    };

    // For `UpBiased`, probe thresholded lock-safe rounding directly on `x_lp_init`
    // (1 LP solve per threshold, stopping at the tightest feasible threshold).
    if rule == UndercoverFixRule::UpBiased {
        let pcfg = PolishConfig {
            lp_iter_limit: config.lp_iter_limit,
            precheck_rows: true,
            tol: *tol,
        };
        for &thresh in &[0.25, 0.08, 0.02, 1e-4] {
            if (stats.lp_solves as usize) >= config.max_lp_solves {
                break;
            }
            let mut rounded_lo = prop.dom.lower.clone();
            let mut rounded_hi = prop.dom.upper.clone();
            let mut ok_round = true;
            for j in 0..n {
                if mip.var_types[j].is_integral() && rounded_hi[j] - rounded_lo[j] > tol.int {
                    let lo = rounded_lo[j];
                    let hi = rounded_hi[j];
                    let val = x_cur[j].clamp(lo, hi);
                    if !val.is_finite() {
                        ok_round = false;
                        break;
                    }
                    let is_bin = lo >= -1e-6 && hi <= 1.0 + 1e-6;
                    let v = if tol.is_integer(val) {
                        val.round().clamp(lo, hi)
                    } else if is_bin && locks.up[j] == 0 && val > thresh {
                        1.0
                    } else if is_bin && locks.down[j] == 0 && val < 1.0 - thresh {
                        0.0
                    } else if is_bin
                        && val >= thresh
                        && locks.up[j] <= locks.down[j].saturating_add(1)
                    {
                        1.0
                    } else {
                        val.round().clamp(lo, hi)
                    };
                    rounded_lo[j] = v;
                    rounded_hi[j] = v;
                }
            }
            if ok_round {
                let out = polish_fixed_integers(
                    mip,
                    &rounded_lo,
                    &rounded_hi,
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
                    consider(res.primal, res.obj, &stats, &mut best);
                    break;
                }
            }
        }
    }

    for _round in 0..config.max_rounds {
        if (stats.lp_solves as usize) >= config.max_lp_solves {
            break;
        }

        let cover = select_undercover_set(
            mip,
            csr,
            &x_cur,
            &prop.dom.lower,
            &prop.dom.upper,
            config.fallback_cover_frac,
            tol,
        );

        if cover.is_empty() {
            // No fractional unfixed integers left in `x_cur`. Verify or polish!
            if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
                consider(clean, obj, &stats, &mut best);
                break;
            }
            // Fix remaining already-integral unfixed integers and polish continuous variables.
            let mut all_ok = true;
            for j in 0..n {
                if mip.var_types[j].is_integral() && prop.dom.upper[j] - prop.dom.lower[j] > tol.int {
                    let v = x_cur[j].clamp(prop.dom.lower[j], prop.dom.upper[j]).round();
                    if prop.fix_col(mip, csr, j, v).is_err() {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                let pcfg = PolishConfig {
                    lp_iter_limit: config.lp_iter_limit,
                    precheck_rows: true,
                    tol: *tol,
                };
                let out = polish_fixed_integers(
                    mip,
                    &prop.dom.lower,
                    &prop.dom.upper,
                    oracle,
                    basis.as_ref(),
                    &pcfg,
                );
                stats.lp_solves += out.lp_solves;
                stats.lp_iters += out.lp_iters;
                if let Some(res) = out.result {
                    consider(res.primal, res.obj, &stats, &mut best);
                }
            }
            break;
        }

        stats.cover_size += cover.len() as u64;

        // Fix each variable in the cover with immediate clique/row propagation and record
        // checkpoints so we can partially relax if the resulting LP turns infeasible.
        let mut applied_cps: Vec<CliquePropCheckpoint> = Vec::with_capacity(cover.len());
        let mut any_fixed = false;

        for &col in &cover {
            let lo = prop.dom.lower[col];
            let hi = prop.dom.upper[col];
            if hi - lo <= tol.int {
                continue;
            }
            let val = x_cur[col].clamp(lo, hi);
            let (primary, alt) = choose_fix_values(mip, col, val, lo, hi, locks, rule);

            let cp = prop.checkpoint();
            let ok = prop.fix_col(mip, csr, col, primary).is_ok()
                && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
            if ok {
                applied_cps.push(cp);
                any_fixed = true;
            } else {
                prop.rollback(mip, csr, cp);
                stats.backtracks += 1;
                if (alt - primary).abs() > 0.5 {
                    let alt_cp = prop.checkpoint();
                    let alt_ok = prop.fix_col(mip, csr, col, alt).is_ok()
                        && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                    if alt_ok {
                        applied_cps.push(alt_cp);
                        any_fixed = true;
                    } else {
                        prop.rollback(mip, csr, alt_cp);
                    }
                }
            }
        }

        stats.propagations = prop.total_propagations();
        if !any_fixed {
            break;
        }

        // Solve the simplified LP; if infeasible, halve the cover fixings up to twice to salvage.
        let mut lp_solved_ok = false;
        let mut relax_attempts = 0usize;

        while (stats.lp_solves as usize) < config.max_lp_solves {
            let req = LpOracleRequest {
                lower: &prop.dom.lower,
                upper: &prop.dom.upper,
                obj_override: None,
                sense_override: None,
                iter_limit: config.lp_iter_limit,
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            if sol.basis.is_some() {
                basis = sol.basis;
            }

            if sol.status == LpStatus::Optimal
                && sol.primal.len() == n
                && sol.primal.iter().all(|v| v.is_finite())
            {
                x_cur.copy_from_slice(&sol.primal);
                lp_solved_ok = true;
                break;
            }

            // Relax the tail half of this round's fixings and retry LP once or twice.
            if relax_attempts >= 2 || applied_cps.len() <= 1 {
                break;
            }
            relax_attempts += 1;
            stats.backtracks += 1;
            let keep = applied_cps.len() / 2;
            let rollback_cp = applied_cps[keep];
            prop.rollback(mip, csr, rollback_cp);
            applied_cps.truncate(keep);
        }

        if !lp_solved_ok {
            break;
        }

        // Check if the simplified LP solution is already integral and feasible!
        if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
            consider(clean, obj, &stats, &mut best);
            break;
        }

        // Fast residual clique-rounding + polish probe from the simplified LP solution.
        if config.run_residual_clique_round && (stats.lp_solves as usize) < config.max_lp_solves {
            let mut rcfg = CliqueRoundConfig::default();
            rcfg.lp_iter_limit = config.lp_iter_limit;
            rcfg.max_prop_pops = config.max_prop_pops;
            rcfg.cutoff_obj = best.as_ref().map(|b| b.obj).or(config.cutoff_obj);
            rcfg.tol = *tol;
            if let Some(res) = clique_rounding_internal(
                mip,
                csr,
                &x_cur,
                table,
                impl_graph,
                set_rows,
                locks,
                oracle,
                basis.as_ref(),
                CliqueRoundMode::MaxLp,
                &rcfg,
            ) {
                stats.lp_solves += res.stats.lp_solves;
                stats.lp_iters += res.stats.lp_iters;
                consider(res.primal, res.obj, &stats, &mut best);
            }
        }

        // Also try thresholded lock-safe rounding + continuous LP polish on `x_cur`
        // (1 LP solve per threshold; rapidly discovers tight feasible incumbents on
        // fixed-charge / VUB / lot-sizing models where LP sets binaries to small positives).
        if matches!(
            rule,
            UndercoverFixRule::FewerLocks | UndercoverFixRule::UpBiased
        ) {
            let thresholds: &[f64] = if rule == UndercoverFixRule::UpBiased {
                &[0.25, 0.08, 0.02, 1e-4]
            } else {
                &[0.10, 1e-4]
            };
            let pcfg = PolishConfig {
                lp_iter_limit: config.lp_iter_limit,
                precheck_rows: true,
                tol: *tol,
            };
            for &thresh in thresholds {
                if (stats.lp_solves as usize) >= config.max_lp_solves {
                    break;
                }
                let mut rounded_lo = prop.dom.lower.clone();
                let mut rounded_hi = prop.dom.upper.clone();
                let mut ok_round = true;
                for j in 0..n {
                    if mip.var_types[j].is_integral() && rounded_hi[j] - rounded_lo[j] > tol.int {
                        let lo = rounded_lo[j];
                        let hi = rounded_hi[j];
                        let val = x_cur[j].clamp(lo, hi);
                        if !val.is_finite() {
                            ok_round = false;
                            break;
                        }
                        let is_bin = lo >= -1e-6 && hi <= 1.0 + 1e-6;
                        let v = if tol.is_integer(val) {
                            val.round().clamp(lo, hi)
                        } else if is_bin && locks.up[j] == 0 && val > thresh {
                            1.0
                        } else if is_bin && locks.down[j] == 0 && val < 1.0 - thresh {
                            0.0
                        } else if is_bin
                            && val >= thresh
                            && locks.up[j] <= locks.down[j].saturating_add(1)
                        {
                            1.0
                        } else {
                            val.round().clamp(lo, hi)
                        };
                        rounded_lo[j] = v;
                        rounded_hi[j] = v;
                    }
                }
                if ok_round {
                    let out = polish_fixed_integers(
                        mip,
                        &rounded_lo,
                        &rounded_hi,
                        oracle,
                        basis.as_ref(),
                        &pcfg,
                    );
                    stats.lp_solves += out.lp_solves;
                    stats.lp_iters += out.lp_iters;
                    if let Some(res) = out.result {
                        consider(res.primal, res.obj, &stats, &mut best);
                        break; // Tightest feasible threshold succeeded; no need to try looser ones!
                    }
                }
            }
        }
    }

    best
}

/// Runs the Undercover / Fractionality-Guided Root Fixing heuristic across all configured
/// fixing rules and returns the best verified feasible incumbent found (or `None`).
///
/// Every returned solution is guaranteed to pass `nm_heur_fast::verify_mip_feasible`.
pub fn run_undercover(
    mip: &MipProblem,
    x_lp: &[f64],
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    config: &UndercoverConfig,
) -> Option<AdvHeuristicResult> {
    let n = mip.n_cols();
    if x_lp.len() != n || x_lp.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let tol = &config.tol;

    if let Some((clean, obj)) = polish_and_verify(mip, x_lp, tol) {
        if verify_mip_feasible(mip, &clean, tol)
            && config
                .cutoff_obj
                .map_or(true, |cut| is_better_obj(mip.lp.sense, obj, cut, 1e-9))
        {
            return Some(AdvHeuristicResult {
                kind: AdvHeuristicKind::AlreadyIntegral,
                primal: clean,
                obj,
                stats: AdvHeuristicStats::default(),
            });
        }
    }

    let csr_view = CsrView::from_mip(mip);
    let csr = csr_view.as_csr();
    let ctx = CliqueContext::from_optional(mip, clique_table, impl_graph, tol);
    let set_rows = extract_set_rows(mip, csr, ctx.table(), tol);
    let locks = VarLocks::compute(mip);

    let mut best: Option<AdvHeuristicResult> = None;
    let mut best_cutoff = config.cutoff_obj;

    for &rule in &config.fix_rules {
        let mut rcfg = config.clone();
        rcfg.cutoff_obj = best_cutoff;
        if let Some(res) = run_undercover_pass(
            mip,
            csr,
            x_lp,
            ctx.table(),
            ctx.impl_graph(),
            &set_rows,
            &locks,
            oracle,
            rule,
            &rcfg,
        ) {
            if verify_mip_feasible(mip, &res.primal, tol)
                && best
                    .as_ref()
                    .map_or(true, |cur| is_better_obj(mip.lp.sense, res.obj, cur.obj, 1e-9))
            {
                best_cutoff = Some(res.obj);
                best = Some(res);
            }
        }
    }

    best
}
