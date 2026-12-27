//! Clique and SOS1-Aware Rounding and Diving heuristics (`clique_round`).
//!
//! Exploits `nm_probing::CliqueTable`, `nm_probing::ImplicationGraph`, set-partitioning
//! (`sum l_i == 1`), and set-covering (`sum l_i >= 1`) rows: instead of rounding binary
//! variables independently, rounds the highest-`x_lp` (or MRV / objective-guided) literal
//! of each fractional clique or SOS1 row to `1` and immediately forces all conflicting
//! literals to `0` with full clique, implication, and row-activity propagation.

use std::time::Instant;

use nm_core::{Basis, CsrMatrix, LpStatus, MipProblem, Tolerances};
use nm_heur_fast::{
    is_better_obj, polish_and_verify, verify_mip_feasible, LpOracle, LpOracleRequest, VarLocks,
};
use nm_probing::{CliqueTable, ImplicationGraph, Literal};

use crate::polish::{polish_fixed_integers, PolishConfig};
use crate::prop::{
    extract_set_rows, literal_lp_val, literal_state, CliqueContext, CliquePropCheckpoint,
    CliquePropagator, CsrView, LitState, SetRow, SetRowKind,
};
use crate::{AdvHeuristicKind, AdvHeuristicResult, AdvHeuristicStats};

/// Selection strategy for Clique / SOS1 rounding and diving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CliqueRoundMode {
    /// Pick the unfixed literal with the highest LP relaxation value inside fractional cliques
    /// and unsatisfied set-partitioning / set-covering rows.
    MaxLp,
    /// Minimum Remaining Values: prioritize unsatisfied set-partitioning / set-covering rows
    /// with the fewest remaining unfixed candidates, then pick the highest-`x_lp` candidate.
    MinRemainingValues,
    /// Blend `x_lp(lit)` with normalized objective favorability inside fractional cliques and
    /// SOS1 rows to find lower-cost incumbents.
    ObjectiveGuided,
}

/// Configuration for Clique / SOS1 rounding and LP-guided clique diving.
#[derive(Debug, Clone)]
pub struct CliqueRoundConfig {
    /// Ordering strategies to try (in order).
    pub modes: Vec<CliqueRoundMode>,
    /// Run the ultra-fast zero-LP propagation rounding pass before LP-guided diving.
    pub run_fast_rounding: bool,
    /// Run LP-guided clique diving with backtracking when needed (or to seek a better incumbent).
    pub run_clique_diving: bool,
    /// Number of clique/variable decisions between LP re-solves during diving (`>= 1`).
    pub lp_solve_freq: usize,
    /// Maximum backtracks per dive.
    pub max_backtracks: usize,
    /// Maximum decision depth per dive.
    pub max_depth: usize,
    /// Maximum LP oracle calls per dive.
    pub max_lp_solves: usize,
    /// Per-call LP iteration limit.
    pub lp_iter_limit: u64,
    /// Total LP iteration budget per dive.
    pub total_lp_iter_limit: u64,
    /// Maximum row pops per propagation call.
    pub max_prop_pops: usize,
    /// Optional objective cutoff in original problem sense.
    pub cutoff_obj: Option<f64>,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for CliqueRoundConfig {
    fn default() -> Self {
        Self {
            modes: vec![
                CliqueRoundMode::MinRemainingValues,
                CliqueRoundMode::MaxLp,
                CliqueRoundMode::ObjectiveGuided,
            ],
            run_fast_rounding: true,
            run_clique_diving: true,
            lp_solve_freq: 2,
            max_backtracks: 12,
            max_depth: 512,
            max_lp_solves: 64,
            lp_iter_limit: 2_500,
            total_lp_iter_limit: 30_000,
            max_prop_pops: 4_096,
            cutoff_obj: None,
            tol: Tolerances::default(),
        }
    }
}

/// Decision selected by [`select_next_clique_decision`].
#[derive(Debug, Clone, Copy)]
enum NextDecision {
    /// Fix a binary literal to true (its backtrack alternative is `lit.neg()`).
    FixLiteral(Literal),
    /// Branch on a general integer variable `col` with guaranteed strict bound tightening on
    /// both primary and backtrack branches (never a no-op).
    BranchInt {
        col: usize,
        prim_is_lower: bool,
        prim_val: f64,
        alt_is_lower: bool,
        alt_val: f64,
        round_target: f64,
        round_alt: f64,
    },
    /// Dead-end detected (e.g. an unsatisfied set-partitioning or set-covering row has 0 unfixed literals).
    DeadEnd,
}

/// Normalizes a column objective delta into `[-1, 1]` where negative means favorable.
#[inline]
fn literal_cost_penalty(
    mip: &MipProblem,
    table: &CliqueTable,
    lit: Literal,
    inv_max_obj: f64,
) -> f64 {
    let (col, val) = table.binary_map().lit_to_col_val(lit);
    let c_min = mip.lp.sense.sign() * mip.lp.obj[col as usize];
    let delta = if val { c_min } else { -c_min };
    (delta * inv_max_obj).clamp(-1.0, 1.0)
}

/// Selects the next clique/SOS1/set-covering literal or fractional integer decision.
#[allow(clippy::too_many_arguments)]
fn select_next_clique_decision(
    mip: &MipProblem,
    x_lp: &[f64],
    prop: &CliquePropagator<'_>,
    table: &CliqueTable,
    set_rows: &[SetRow],
    locks: &VarLocks,
    mode: CliqueRoundMode,
    inv_max_obj: f64,
    tol: &Tolerances,
) -> Option<NextDecision> {
    // 1. Unsatisfied set-partitioning rows (`sum l == 1`) have top priority because every
    //    unsatisfied partitioning row MUST pick exactly one literal, and fixing it to 1
    //    immediately zeroes all conflicting literals in the row and overlapping cliques.
    let mut best_part: Option<(f64, Literal)> = None;
    let mut best_cov: Option<(f64, Literal)> = None;

    for sr in set_rows {
        let mut satisfied = false;
        let mut unfixed_count = 0usize;
        let mut best_row_lit: Option<(f64, Literal)> = None;

        for &lit in &sr.lits {
            match literal_state(table, &prop.dom, lit, tol) {
                LitState::True => {
                    satisfied = true;
                    break;
                }
                LitState::False => {}
                LitState::Unfixed => {
                    unfixed_count += 1;
                    let lv = literal_lp_val(table, x_lp, lit);
                    let lit_score = match mode {
                        CliqueRoundMode::MaxLp | CliqueRoundMode::MinRemainingValues => {
                            lv - 1e-4 * literal_cost_penalty(mip, table, lit, inv_max_obj)
                        }
                        CliqueRoundMode::ObjectiveGuided => {
                            lv - 0.25 * literal_cost_penalty(mip, table, lit, inv_max_obj)
                        }
                    };
                    let better = match best_row_lit {
                        None => true,
                        Some((bs, bl)) => {
                            lit_score > bs + 1e-12
                                || ((lit_score - bs).abs() <= 1e-12 && lit.0 < bl.0)
                        }
                    };
                    if better {
                        best_row_lit = Some((lit_score, lit));
                    }
                }
            }
        }

        if satisfied {
            continue;
        }
        if unfixed_count == 0 {
            return Some(NextDecision::DeadEnd);
        }
        let Some((lit_score, lit)) = best_row_lit else {
            continue;
        };
        if unfixed_count == 1 {
            // Forced literal in unsatisfied partitioning/covering row: pick immediately!
            return Some(NextDecision::FixLiteral(lit));
        }

        let row_score = match mode {
            CliqueRoundMode::MinRemainingValues => {
                // Smaller remaining candidate count wins; tie-break by higher literal score.
                -(unfixed_count as f64) * 10.0 + lit_score
            }
            CliqueRoundMode::MaxLp | CliqueRoundMode::ObjectiveGuided => {
                // Higher literal score wins; slight bonus for tighter rows.
                lit_score + 0.05 / (unfixed_count as f64)
            }
        };

        let target = match sr.kind {
            SetRowKind::Partitioning => &mut best_part,
            SetRowKind::Covering => &mut best_cov,
        };
        let better = match *target {
            None => true,
            Some((bs, bl)) => {
                row_score > bs + 1e-12 || ((row_score - bs).abs() <= 1e-12 && lit.0 < bl.0)
            }
        };
        if better {
            *target = Some((row_score, lit));
        }
    }

    if let Some((_, lit)) = best_part {
        return Some(NextDecision::FixLiteral(lit));
    }

    // 2. Fractional cliques in `CliqueTable` (`sum l <= 1`) where no member is fixed true yet
    //    and LP places substantial mass on the clique (`sum_lp >= 0.45` or `max_lp >= 0.35`).
    let mut best_clique: Option<(f64, Literal)> = None;
    for cid in 0..table.n_cliques() {
        let clique = table.clique(cid);
        let mut has_true = false;
        let mut unfixed = 0usize;
        let mut sum_lp = 0.0f64;
        let mut max_lp = 0.0f64;
        let mut best_lit: Option<(f64, Literal)> = None;

        for &lit in clique {
            match literal_state(table, &prop.dom, lit, tol) {
                LitState::True => {
                    has_true = true;
                    break;
                }
                LitState::False => {}
                LitState::Unfixed => {
                    unfixed += 1;
                    let lv = literal_lp_val(table, x_lp, lit);
                    sum_lp += lv;
                    if lv > max_lp {
                        max_lp = lv;
                    }
                    let lit_score = match mode {
                        CliqueRoundMode::ObjectiveGuided => {
                            lv - 0.25 * literal_cost_penalty(mip, table, lit, inv_max_obj)
                        }
                        _ => lv - 1e-4 * literal_cost_penalty(mip, table, lit, inv_max_obj),
                    };
                    let better = match best_lit {
                        None => true,
                        Some((bs, bl)) => {
                            lit_score > bs + 1e-12
                                || ((lit_score - bs).abs() <= 1e-12 && lit.0 < bl.0)
                        }
                    };
                    if better {
                        best_lit = Some((lit_score, lit));
                    }
                }
            }
        }

        if has_true || unfixed == 0 {
            continue;
        }
        if sum_lp < 0.45 && max_lp < 0.35 {
            continue;
        }
        if let Some((ls, lit)) = best_lit {
            let c_score = match mode {
                CliqueRoundMode::MinRemainingValues => sum_lp + ls + 0.1 / (unfixed as f64),
                _ => ls + 0.25 * sum_lp,
            };
            let better = match best_clique {
                None => true,
                Some((bs, bl)) => {
                    c_score > bs + 1e-12 || ((c_score - bs).abs() <= 1e-12 && lit.0 < bl.0)
                }
            };
            if better {
                best_clique = Some((c_score, lit));
            }
        }
    }

    if let Some((_, lit)) = best_clique {
        return Some(NextDecision::FixLiteral(lit));
    }

    // 3. Unsatisfied set-covering rows (`sum l >= 1`).
    if let Some((_, lit)) = best_cov {
        return Some(NextDecision::FixLiteral(lit));
    }

    // 4. Any remaining unfixed integral variable (preferring fractional ones closest to integer
    //    or with fewer locks, then already-integral unfixed variables).
    let n = mip.n_cols();
    let sense_sign = mip.lp.sense.sign();
    let mut best_frac: Option<(f64, NextDecision)> = None;
    let mut best_unfixed_int: Option<(f64, NextDecision)> = None;

    for j in 0..n {
        if !mip.var_types[j].is_integral() {
            continue;
        }
        let lo = prop.dom.lower[j];
        let hi = prop.dom.upper[j];
        if hi - lo <= tol.int {
            continue;
        }
        let val = x_lp[j].clamp(lo, hi);
        if !val.is_finite() {
            continue;
        }

        if let Some(b) = table.binary_map().col_to_bin(j as u32) {
            let f_down = val;
            let f_up = 1.0 - val;
            let is_frac = !tol.is_integer(val);
            let round_up = if mode == CliqueRoundMode::ObjectiveGuided {
                let c_min = sense_sign * mip.lp.obj[j] * inv_max_obj;
                (val - 0.15 * c_min) >= 0.5
            } else if (f_up - f_down).abs() <= 1e-9 {
                locks.up[j] < locks.down[j]
                    || (locks.up[j] == locks.down[j] && sense_sign * mip.lp.obj[j] < 0.0)
            } else {
                f_up < f_down
            };
            let lit = Literal::new(b, round_up);
            let dist = if round_up { f_up } else { f_down };
            let lock_cnt = if round_up {
                locks.up[j] as f64
            } else {
                locks.down[j] as f64
            };
            // Lower score is better.
            let score = dist + 1e-3 * lock_cnt;
            let slot = if is_frac {
                &mut best_frac
            } else {
                &mut best_unfixed_int
            };
            if slot.as_ref().map_or(true, |(bs, _)| score < *bs - 1e-12) {
                *slot = Some((score, NextDecision::FixLiteral(lit)));
            }
        } else {
            let is_frac = !tol.is_integer(val);
            let (dec, dist, lock_cnt) = if is_frac {
                let floor_v = val.floor().max(lo);
                let ceil_v = val.ceil().min(hi);
                let f_down = (val - floor_v).max(0.0);
                let f_up = (ceil_v - val).max(0.0);
                let round_up = if (f_up - f_down).abs() <= 1e-9 {
                    locks.up[j] <= locks.down[j]
                } else {
                    f_up < f_down
                };
                let (prim_is_lower, prim_val, alt_is_lower, alt_val, round_target, round_alt) =
                    if round_up {
                        (true, ceil_v, false, floor_v, ceil_v, floor_v)
                    } else {
                        (false, floor_v, true, ceil_v, floor_v, ceil_v)
                    };
                let d = if round_up { f_up } else { f_down };
                let lc = if round_up {
                    locks.up[j] as f64
                } else {
                    locks.down[j] as f64
                };
                (
                    NextDecision::BranchInt {
                        col: j,
                        prim_is_lower,
                        prim_val,
                        alt_is_lower,
                        alt_val,
                        round_target,
                        round_alt,
                    },
                    d,
                    lc,
                )
            } else {
                // Already integral `v` on an unfixed general integer (`hi - lo > tol.int`).
                // Emit strictly domain-reducing complementary branches so diving never loops.
                let v = val.round().clamp(lo, hi);
                let at_lo = lo.is_finite() && (v - lo).abs() <= tol.int;
                let at_hi = hi.is_finite() && (hi - v).abs() <= tol.int;
                let (prim_is_lower, prim_val, alt_is_lower, alt_val, round_alt) = if at_lo {
                    (false, lo, true, lo + 1.0, (lo + 1.0).min(hi))
                } else if at_hi {
                    (true, hi, false, hi - 1.0, (hi - 1.0).max(lo))
                } else {
                    let r_alt = if locks.up[j] < locks.down[j] {
                        (v + 1.0).min(hi)
                    } else {
                        (v - 1.0).max(lo)
                    };
                    (false, v, true, v + 1.0, r_alt)
                };
                (
                    NextDecision::BranchInt {
                        col: j,
                        prim_is_lower,
                        prim_val,
                        alt_is_lower,
                        alt_val,
                        round_target: v,
                        round_alt,
                    },
                    0.0,
                    locks.up[j].min(locks.down[j]) as f64,
                )
            };
            let score = dist + 1e-3 * lock_cnt;
            let slot = if is_frac {
                &mut best_frac
            } else {
                &mut best_unfixed_int
            };
            if slot.as_ref().map_or(true, |(bs, _)| score < *bs - 1e-12) {
                *slot = Some((score, dec));
            }
        }
    }

    best_frac.or(best_unfixed_int).map(|(_, d)| d)
}

/// Attempts a fast zero-LP clique/SOS1 propagation rounding pass starting from `x_lp`,
/// followed by a single continuous LP polish if the problem has continuous variables.
///
/// Every returned solution is guaranteed to pass `nm_heur_fast::verify_mip_feasible`.
pub fn clique_rounding(
    mip: &MipProblem,
    x_lp: &[f64],
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    mode: CliqueRoundMode,
    config: &CliqueRoundConfig,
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

    clique_rounding_internal(
        mip,
        csr,
        x_lp,
        ctx.table(),
        ctx.impl_graph(),
        &set_rows,
        &locks,
        oracle,
        None,
        mode,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn clique_rounding_internal(
    mip: &MipProblem,
    csr: &CsrMatrix,
    x_lp: &[f64],
    table: &CliqueTable,
    impl_graph: &ImplicationGraph,
    set_rows: &[SetRow],
    locks: &VarLocks,
    oracle: &mut dyn LpOracle,
    warm_start: Option<&Basis>,
    mode: CliqueRoundMode,
    config: &CliqueRoundConfig,
) -> Option<AdvHeuristicResult> {
    let t0 = Instant::now();
    let tol = &config.tol;
    let max_obj = mip
        .lp
        .obj
        .iter()
        .fold(0.0f64, |acc, &c| acc.max(c.abs()));
    let inv_max_obj = if max_obj > 1e-12 { 1.0 / max_obj } else { 0.0 };

    let mut prop = CliquePropagator::new(mip, table, impl_graph, *tol).ok()?;
    if prop.propagate_all(mip, csr, config.max_prop_pops).is_err() {
        return None;
    }

    let mut stats = AdvHeuristicStats {
        cliques_used: table.n_cliques() as u64,
        ..AdvHeuristicStats::default()
    };

    let max_steps = mip.n_integers().saturating_mul(2).max(16);
    for _ in 0..max_steps {
        let Some(dec) = select_next_clique_decision(
            mip,
            x_lp,
            &prop,
            table,
            set_rows,
            locks,
            mode,
            inv_max_obj,
            tol,
        ) else {
            break;
        };

        let cp = prop.checkpoint();
        match dec {
            NextDecision::DeadEnd => return None,
            NextDecision::FixLiteral(lit) => {
                let first_ok = prop.fix_literal(mip, csr, lit).is_ok()
                    && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                if !first_ok {
                    prop.rollback(mip, csr, cp);
                    stats.backtracks += 1;
                    if prop.fix_literal(mip, csr, lit.neg()).is_err()
                        || prop.propagate_all(mip, csr, config.max_prop_pops).is_err()
                    {
                        return None;
                    }
                }
            }
            NextDecision::BranchInt {
                col,
                round_target,
                round_alt,
                ..
            } => {
                let first_ok = prop.fix_col(mip, csr, col, round_target).is_ok()
                    && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                if !first_ok {
                    prop.rollback(mip, csr, cp);
                    stats.backtracks += 1;
                    if prop.fix_col(mip, csr, col, round_alt).is_err()
                        || prop.propagate_all(mip, csr, config.max_prop_pops).is_err()
                    {
                        return None;
                    }
                }
            }
        }
    }

    stats.propagations = prop.total_propagations();

    // All integral variables are now fixed in `prop.dom`. Run continuous polish (or direct verify
    // for pure integer problems).
    let polish_cfg = PolishConfig {
        lp_iter_limit: config.lp_iter_limit,
        precheck_rows: true,
        tol: *tol,
    };
    let outcome = polish_fixed_integers(
        mip,
        &prop.dom.lower,
        &prop.dom.upper,
        oracle,
        warm_start,
        &polish_cfg,
    );
    stats.lp_solves += outcome.lp_solves;
    stats.lp_iters += outcome.lp_iters;
    stats.elapsed_us = t0.elapsed().as_micros() as u64;

    let res = outcome.result?;
    if !verify_mip_feasible(mip, &res.primal, tol) {
        return None;
    }
    if let Some(cut) = config.cutoff_obj {
        if !is_better_obj(mip.lp.sense, res.obj, cut, 1e-9) {
            return None;
        }
    }

    Some(AdvHeuristicResult {
        kind: AdvHeuristicKind::CliqueRounding,
        primal: res.primal,
        obj: res.obj,
        stats,
    })
}

#[derive(Debug, Clone, Copy)]
enum DiveBranch {
    Literal {
        lit: Literal,
        cp: CliquePropCheckpoint,
        tried_alt: bool,
    },
    GeneralInt {
        col: usize,
        cp: CliquePropCheckpoint,
        alt_is_lower: bool,
        alt_val: f64,
        tried_alt: bool,
    },
}

/// LP-guided Clique / SOS1 diving heuristic with immediate conflict propagation, warm-started
/// LP re-optimization, and bounded backtracking.
///
/// Every returned solution is guaranteed to pass `nm_heur_fast::verify_mip_feasible`.
pub fn clique_diving(
    mip: &MipProblem,
    x_lp_init: &[f64],
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    mode: CliqueRoundMode,
    config: &CliqueRoundConfig,
) -> Option<AdvHeuristicResult> {
    let n = mip.n_cols();
    if x_lp_init.len() != n || x_lp_init.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let tol = &config.tol;

    if let Some((clean, obj)) = polish_and_verify(mip, x_lp_init, tol) {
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

    clique_diving_internal(
        mip,
        csr,
        x_lp_init,
        ctx.table(),
        ctx.impl_graph(),
        &set_rows,
        &locks,
        oracle,
        mode,
        config,
    )
}

#[allow(clippy::too_many_arguments)]
fn clique_diving_internal(
    mip: &MipProblem,
    csr: &CsrMatrix,
    x_lp_init: &[f64],
    table: &CliqueTable,
    impl_graph: &ImplicationGraph,
    set_rows: &[SetRow],
    locks: &VarLocks,
    oracle: &mut dyn LpOracle,
    mode: CliqueRoundMode,
    config: &CliqueRoundConfig,
) -> Option<AdvHeuristicResult> {
    let t0 = Instant::now();
    let n = mip.n_cols();
    let tol = &config.tol;
    let passes_cutoff = |obj: f64| {
        config
            .cutoff_obj
            .map_or(true, |cut| is_better_obj(mip.lp.sense, obj, cut, 1e-9))
    };

    let max_obj = mip
        .lp
        .obj
        .iter()
        .fold(0.0f64, |acc, &c| acc.max(c.abs()));
    let inv_max_obj = if max_obj > 1e-12 { 1.0 / max_obj } else { 0.0 };

    let mut prop = CliquePropagator::new(mip, table, impl_graph, *tol).ok()?;
    if prop.propagate_all(mip, csr, config.max_prop_pops).is_err() {
        return None;
    }

    let mut stats = AdvHeuristicStats {
        cliques_used: table.n_cliques() as u64,
        ..AdvHeuristicStats::default()
    };
    let mut x_cur = x_lp_init.to_vec();
    let mut basis: Option<Basis> = None;
    let mut stack: Vec<DiveBranch> = Vec::new();
    let mut fixings_since_lp = 0usize;
    let freq = config.lp_solve_freq.max(1);
    let mut need_backtrack = false;
    let mut best_found: Option<AdvHeuristicResult> = None;

    let mut record_cand = |primal: Vec<f64>, obj: f64, stats: &AdvHeuristicStats| {
        if !verify_mip_feasible(mip, &primal, tol) || !passes_cutoff(obj) {
            return false;
        }
        let better = best_found
            .as_ref()
            .map_or(true, |cur| is_better_obj(mip.lp.sense, obj, cur.obj, 1e-9));
        if better {
            let mut st = stats.clone();
            st.elapsed_us = t0.elapsed().as_micros() as u64;
            best_found = Some(AdvHeuristicResult {
                kind: AdvHeuristicKind::CliqueDiving,
                primal,
                obj,
                stats: st,
            });
            true
        } else {
            false
        }
    };

    loop {
        if need_backtrack {
            need_backtrack = false;
            if stats.backtracks >= config.max_backtracks as u64 {
                break;
            }
            let mut backtracked = false;
            while let Some(mut top) = stack.pop() {
                match &mut top {
                    DiveBranch::Literal {
                        lit,
                        cp,
                        tried_alt,
                    } => {
                        prop.rollback(mip, csr, *cp);
                        if !*tried_alt {
                            stats.backtracks += 1;
                            let alt_lit = lit.neg();
                            let alt_cp = prop.checkpoint();
                            let ok = prop.fix_literal(mip, csr, alt_lit).is_ok()
                                && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                            if ok {
                                stack.push(DiveBranch::Literal {
                                    lit: alt_lit,
                                    cp: alt_cp,
                                    tried_alt: true,
                                });
                                fixings_since_lp = freq; // Force LP refresh after backtrack.
                                backtracked = true;
                                break;
                            } else {
                                prop.rollback(mip, csr, alt_cp);
                            }
                        }
                    }
                    DiveBranch::GeneralInt {
                        col,
                        cp,
                        alt_is_lower,
                        alt_val,
                        tried_alt,
                    } => {
                        prop.rollback(mip, csr, *cp);
                        if !*tried_alt {
                            stats.backtracks += 1;
                            let alt_cp = prop.checkpoint();
                            let ok = (if *alt_is_lower {
                                prop.dom.tighten_lower(mip, csr, *col, *alt_val).is_ok()
                            } else {
                                prop.dom.tighten_upper(mip, csr, *col, *alt_val).is_ok()
                            }) && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                            if ok {
                                stack.push(DiveBranch::GeneralInt {
                                    col: *col,
                                    cp: alt_cp,
                                    alt_is_lower: *alt_is_lower,
                                    alt_val: *alt_val,
                                    tried_alt: true,
                                });
                                fixings_since_lp = freq;
                                backtracked = true;
                                break;
                            } else {
                                prop.rollback(mip, csr, alt_cp);
                            }
                        }
                    }
                }
            }
            if !backtracked {
                break;
            }
        }

        // Solve LP when due (and within budget).
        if fixings_since_lp >= freq
            && stats.lp_solves < config.max_lp_solves as u64
            && stats.lp_iters < config.total_lp_iter_limit
        {
            fixings_since_lp = 0;
            let rem_iters = config
                .total_lp_iter_limit
                .saturating_sub(stats.lp_iters)
                .min(config.lp_iter_limit);
            let req = LpOracleRequest {
                lower: &prop.dom.lower,
                upper: &prop.dom.upper,
                obj_override: None,
                sense_override: None,
                iter_limit: rem_iters.max(1),
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            stats.propagations = prop.total_propagations();
            if sol.basis.is_some() {
                basis = sol.basis;
            }

            match sol.status {
                LpStatus::Optimal if sol.primal.len() == n && sol.primal.iter().all(|v| v.is_finite()) => {
                    x_cur.copy_from_slice(&sol.primal);
                    // Dual bound pruning against cutoff (valid because LP is a relaxation of
                    // the current dive subproblem).
                    if let Some(cut) = config.cutoff_obj {
                        let lp_obj = mip.lp.eval_obj(&x_cur);
                        if !is_better_obj(mip.lp.sense, lp_obj, cut, -1e-7) {
                            need_backtrack = true;
                            continue;
                        }
                    }
                    // Check if the LP solution is already integral and feasible!
                    if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
                        if record_cand(clean, obj, &stats) {
                            return best_found;
                        }
                    }
                }
                LpStatus::Infeasible => {
                    need_backtrack = true;
                    continue;
                }
                _ => {
                    // Iteration limit / numerical issue: stop LP calls in this dive or backtrack.
                    need_backtrack = true;
                    continue;
                }
            }
        }

        if stack.len() >= config.max_depth {
            break;
        }

        // Select next clique / SOS1 / integer decision.
        let Some(dec) = select_next_clique_decision(
            mip,
            &x_cur,
            &prop,
            table,
            set_rows,
            locks,
            mode,
            inv_max_obj,
            tol,
        ) else {
            // Every integral variable is fixed! Optimize continuous variables and verify.
            let polish_cfg = PolishConfig {
                lp_iter_limit: config.lp_iter_limit,
                precheck_rows: true,
                tol: *tol,
            };
            let outcome = polish_fixed_integers(
                mip,
                &prop.dom.lower,
                &prop.dom.upper,
                oracle,
                basis.as_ref(),
                &polish_cfg,
            );
            stats.lp_solves += outcome.lp_solves;
            stats.lp_iters += outcome.lp_iters;
            stats.propagations = prop.total_propagations();
            if outcome.basis.is_some() {
                basis = outcome.basis;
            }
            if let Some(res) = outcome.result {
                if record_cand(res.primal, res.obj, &stats) {
                    return best_found;
                }
            }
            need_backtrack = true;
            continue;
        };

        match dec {
            NextDecision::DeadEnd => {
                need_backtrack = true;
            }
            NextDecision::FixLiteral(lit) => {
                let cp = prop.checkpoint();
                let ok = prop.fix_literal(mip, csr, lit).is_ok()
                    && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                if ok {
                    stack.push(DiveBranch::Literal {
                        lit,
                        cp,
                        tried_alt: false,
                    });
                    fixings_since_lp += 1;
                } else {
                    prop.rollback(mip, csr, cp);
                    // Try opposite literal immediately before full backtrack.
                    let alt_lit = lit.neg();
                    let alt_cp = prop.checkpoint();
                    let alt_ok = prop.fix_literal(mip, csr, alt_lit).is_ok()
                        && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                    if alt_ok {
                        stats.backtracks += 1;
                        stack.push(DiveBranch::Literal {
                            lit: alt_lit,
                            cp: alt_cp,
                            tried_alt: true,
                        });
                        fixings_since_lp += 1;
                    } else {
                        prop.rollback(mip, csr, alt_cp);
                        need_backtrack = true;
                    }
                }
            }
            NextDecision::BranchInt {
                col,
                prim_is_lower,
                prim_val,
                alt_is_lower,
                alt_val,
                ..
            } => {
                let cp = prop.checkpoint();
                let prim_ok = (if prim_is_lower {
                    prop.dom.tighten_lower(mip, csr, col, prim_val).is_ok()
                } else {
                    prop.dom.tighten_upper(mip, csr, col, prim_val).is_ok()
                }) && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                if prim_ok {
                    stack.push(DiveBranch::GeneralInt {
                        col,
                        cp,
                        alt_is_lower,
                        alt_val,
                        tried_alt: false,
                    });
                    fixings_since_lp += 1;
                } else {
                    prop.rollback(mip, csr, cp);
                    let alt_cp = prop.checkpoint();
                    let alt_ok = (if alt_is_lower {
                        prop.dom.tighten_lower(mip, csr, col, alt_val).is_ok()
                    } else {
                        prop.dom.tighten_upper(mip, csr, col, alt_val).is_ok()
                    }) && prop.propagate_all(mip, csr, config.max_prop_pops).is_ok();
                    if alt_ok {
                        stats.backtracks += 1;
                        stack.push(DiveBranch::GeneralInt {
                            col,
                            cp: alt_cp,
                            alt_is_lower,
                            alt_val,
                            tried_alt: true,
                        });
                        fixings_since_lp += 1;
                    } else {
                        prop.rollback(mip, csr, alt_cp);
                        need_backtrack = true;
                    }
                }
            }
        }
    }

    best_found
}

/// Runs the configured suite of Clique / SOS1 rounding and diving modes, returning the best
/// verified feasible solution found (or `None`).
pub fn run_clique_heuristics(
    mip: &MipProblem,
    x_lp: &[f64],
    clique_table: Option<&CliqueTable>,
    impl_graph: Option<&ImplicationGraph>,
    oracle: &mut dyn LpOracle,
    config: &CliqueRoundConfig,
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

    let consider = |cand: Option<AdvHeuristicResult>,
                    best: &mut Option<AdvHeuristicResult>,
                    best_cutoff: &mut Option<f64>| {
        if let Some(res) = cand {
            if !verify_mip_feasible(mip, &res.primal, tol) {
                return;
            }
            let better = best
                .as_ref()
                .map_or(true, |cur| is_better_obj(mip.lp.sense, res.obj, cur.obj, 1e-9));
            if better {
                *best_cutoff = Some(res.obj);
                *best = Some(res);
            }
        }
    };

    if config.run_fast_rounding {
        for &mode in &config.modes {
            let mut mcfg = config.clone();
            mcfg.cutoff_obj = best_cutoff;
            let cand = clique_rounding_internal(
                mip,
                csr,
                x_lp,
                ctx.table(),
                ctx.impl_graph(),
                &set_rows,
                &locks,
                oracle,
                None,
                mode,
                &mcfg,
            );
            consider(cand, &mut best, &mut best_cutoff);
        }
    }

    if config.run_clique_diving {
        for &mode in &config.modes {
            let mut mcfg = config.clone();
            mcfg.cutoff_obj = best_cutoff;
            if mip.n_cols() >= 5_000 {
                mcfg.lp_solve_freq = mcfg.lp_solve_freq.max(4);
                if best.is_some() {
                    mcfg.max_lp_solves = (config.max_lp_solves / 2).max(12);
                }
            }
            let cand = clique_diving_internal(
                mip,
                csr,
                x_lp,
                ctx.table(),
                ctx.impl_graph(),
                &set_rows,
                &locks,
                oracle,
                mode,
                &mcfg,
            );
            consider(cand, &mut best, &mut best_cutoff);
        }
    }

    best
}
