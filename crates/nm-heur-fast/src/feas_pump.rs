use std::collections::HashSet;

use nm_core::{CsrMatrix, LpStatus, MipProblem, Tolerances, Xoshiro256PlusPlus};

use crate::diving::DomainPropagator;
use crate::verify::{polish_and_verify, CsrView};
use crate::{HeuristicKind, HeuristicResult, HeuristicStats, L1Target, LpOracle, LpOracleRequest};

/// Configuration for Feasibility Pump (Classic FGL 2005 and Objective FP 2.0 with propagation).
#[derive(Debug, Clone)]
pub struct FeasPumpConfig {
    /// Maximum pump iterations (rounding + L1 projection rounds).
    pub max_iters: usize,
    /// Maximum restart perturbations when cycling persists.
    pub max_restarts: usize,
    /// Initial objective blending weight `alpha in [0, 1]`.
    /// Set to `0.0` for Classic Feasibility Pump; `0.5` (or `0.8`) for Objective FP 2.0.
    pub alpha_init: f64,
    /// Multiplicative decay factor applied to `alpha` each iteration (`0 < decay < 1`).
    pub alpha_decay: f64,
    /// Whether to apply incremental constraint propagation during rounding (FP 2.0).
    pub use_propagation: bool,
    /// Maximum row pops per propagation call during FP 2.0 rounding.
    pub max_prop_pops: usize,
    /// Per-call LP iteration limit.
    pub lp_iter_limit: u64,
    /// Total LP iteration budget across the Feasibility Pump run.
    pub total_lp_iter_limit: u64,
    /// Deterministic PRNG seed for perturbation and restart flips.
    pub seed: u64,
    /// Numerical tolerances for feasibility and integrality verification.
    pub tol: Tolerances,
}

impl Default for FeasPumpConfig {
    fn default() -> Self {
        Self::objective_fp2()
    }
}

impl FeasPumpConfig {
    /// Preset for Classic Fischetti-Glover-Lodi (2005) Feasibility Pump (`alpha = 0`, simple rounding).
    pub fn classic() -> Self {
        Self {
            max_iters: 100,
            max_restarts: 15,
            alpha_init: 0.0,
            alpha_decay: 0.85,
            use_propagation: false,
            max_prop_pops: 2_048,
            lp_iter_limit: 2_000,
            total_lp_iter_limit: 50_000,
            seed: 2026_1226,
            tol: Tolerances::default(),
        }
    }

    /// Preset for Objective Feasibility Pump 2.0 (Bertacco-Fischetti-Lodi / Fischetti-Salvagnin):
    /// constraint-propagated rounding + objective-blended L1 projection.
    pub fn objective_fp2() -> Self {
        Self {
            max_iters: 100,
            max_restarts: 15,
            alpha_init: 0.5,
            alpha_decay: 0.85,
            use_propagation: true,
            max_prop_pops: 4_096,
            lp_iter_limit: 2_000,
            total_lp_iter_limit: 50_000,
            seed: 2026_1226,
            tol: Tolerances::default(),
        }
    }
}

/// Extracts an exact integer-valued key for cycle detection over all integral columns.
#[inline]
fn extract_int_key(x_tilde: &[f64], int_cols: &[usize]) -> Vec<i64> {
    int_cols
        .iter()
        .map(|&j| x_tilde[j].round().clamp(i64::MIN as f64, i64::MAX as f64) as i64)
        .collect()
}

/// Rounds `x_lp` to an integer vector `x_tilde` using FP 2.0 constraint propagation when enabled.
///
/// Returns `(x_tilde, zero_conflicts)` where `zero_conflicts` is `true` iff every integer
/// variable was fixed without triggering a single propagation conflict.
fn round_with_propagation(
    mip: &MipProblem,
    csr: &CsrMatrix,
    prop: &mut DomainPropagator,
    x_lp: &[f64],
    int_cols: &[usize],
    eff_lo: &[f64],
    eff_hi: &[f64],
    config: &FeasPumpConfig,
) -> (Vec<f64>, bool) {
    let mut x_tilde = x_lp.to_vec();

    if !config.use_propagation {
        for &j in int_cols {
            x_tilde[j] = x_lp[j].round().clamp(eff_lo[j], eff_hi[j]);
        }
        return (x_tilde, false);
    }

    // Order integer variables by closest distance to an integer (already-integral vars first).
    let mut order = int_cols.to_vec();
    order.sort_by(|&a, &b| {
        let fa = (x_lp[a] - x_lp[a].round()).abs();
        let fb = (x_lp[b] - x_lp[b].round()).abs();
        fa.total_cmp(&fb).then_with(|| a.cmp(&b))
    });

    let root_cp = prop.checkpoint();
    let mut zero_conflicts = true;

    for &j in &order {
        let lo = prop.lower[j];
        let hi = prop.upper[j];
        let clamped = x_lp[j].clamp(lo, hi);
        let r1 = clamped.round().clamp(lo, hi);

        let cp = prop.checkpoint();
        let ok1 = prop.fix_var(mip, csr, j, r1).is_ok()
            && prop.propagate(mip, csr, config.max_prop_pops).is_ok();
        if ok1 {
            x_tilde[j] = r1;
            continue;
        }

        // Preferred rounding conflicted: rollback and try nearest alternate integer inside [lo, hi].
        prop.rollback(mip, csr, cp);
        let alt = if clamped >= r1 {
            if r1 + 1.0 <= hi {
                Some(r1 + 1.0)
            } else if r1 - 1.0 >= lo {
                Some(r1 - 1.0)
            } else {
                None
            }
        } else if r1 - 1.0 >= lo {
            Some(r1 - 1.0)
        } else if r1 + 1.0 <= hi {
            Some(r1 + 1.0)
        } else {
            None
        };

        let mut ok2 = false;
        if let Some(r2) = alt {
            let cp2 = prop.checkpoint();
            if prop.fix_var(mip, csr, j, r2).is_ok()
                && prop.propagate(mip, csr, config.max_prop_pops).is_ok()
            {
                x_tilde[j] = r2;
                ok2 = true;
            } else {
                prop.rollback(mip, csr, cp2);
            }
        }

        if !ok2 {
            // Both directions conflicted under prior fixings; record unpropagated rounding target
            // and keep propagating remaining variables without corrupting the domain state.
            zero_conflicts = false;
            x_tilde[j] = r1;
        }
    }

    prop.rollback(mip, csr, root_cp);
    (x_tilde, zero_conflicts)
}

/// Flips integer variable `j` away from its current rounded value `x_tilde[j]`, respecting bounds.
/// Returns `true` if `x_tilde[j]` actually changed.
fn flip_int_var(x_tilde: &mut [f64], x_lp: &[f64], j: usize, lo: f64, hi: f64) -> bool {
    let cur = x_tilde[j].round();
    let cand = if lo.is_finite() && cur <= lo + 0.5 {
        cur + 1.0
    } else if hi.is_finite() && cur >= hi - 0.5 {
        cur - 1.0
    } else if x_lp[j] >= cur {
        cur + 1.0
    } else {
        cur - 1.0
    };
    let clamped = cand.clamp(lo, hi);
    if (clamped - cur).abs() >= 0.5 {
        x_tilde[j] = clamped;
        true
    } else {
        false
    }
}

/// Applies smart perturbation flips to break a short cycle in Feasibility Pump:
/// flips `t` variables with largest fractionality `|x_lp[j] - x_tilde[j]|`.
fn smart_perturb(
    x_tilde: &mut [f64],
    x_lp: &[f64],
    int_cols: &[usize],
    eff_lo: &[f64],
    eff_hi: &[f64],
    rng: &mut Xoshiro256PlusPlus,
) {
    let n_int = int_cols.len();
    if n_int == 0 {
        return;
    }

    let mut ranked: Vec<(f64, usize)> = int_cols
        .iter()
        .map(|&j| ((x_lp[j] - x_tilde[j]).abs(), j))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let base_t = (n_int / 4).clamp(2, 20).min(n_int);
    let lo_t = (base_t / 2).max(1);
    let hi_t = ((3 * base_t) / 2).min(n_int).max(lo_t);
    let target_flips = if hi_t > lo_t {
        rng.gen_range_usize(lo_t, hi_t + 1)
    } else {
        lo_t
    };

    let mut flipped = 0usize;
    for &(_, j) in &ranked {
        if flipped >= target_flips {
            break;
        }
        if flip_int_var(x_tilde, x_lp, j, eff_lo[j], eff_hi[j]) {
            flipped += 1;
        }
    }
}

/// Applies a stronger stochastic restart perturbation when smart perturbation still hits a visited point.
fn restart_perturb(
    x_tilde: &mut [f64],
    x_lp: &[f64],
    int_cols: &[usize],
    eff_lo: &[f64],
    eff_hi: &[f64],
    rng: &mut Xoshiro256PlusPlus,
) {
    let n_int = int_cols.len();
    if n_int == 0 {
        return;
    }

    let mut flipped = 0usize;
    for &j in int_cols {
        let sigma = (x_lp[j] - x_tilde[j]).abs().min(1.0);
        let prob = (0.3 + 0.5 * sigma).min(0.85);
        if rng.next_f64() < prob && flip_int_var(x_tilde, x_lp, j, eff_lo[j], eff_hi[j]) {
            flipped += 1;
        }
    }

    // Guarantee at least one flip so the restart actually moves.
    if flipped == 0 {
        let mut shuffled = int_cols.to_vec();
        rng.shuffle(&mut shuffled);
        for j in shuffled {
            if flip_int_var(x_tilde, x_lp, j, eff_lo[j], eff_hi[j]) {
                break;
            }
        }
    }
}

/// Runs Feasibility Pump (Classic FGL or Objective Feasibility Pump 2.0 with constraint propagation).
///
/// Alternates:
/// 1. Rounding `x_lp` to an integer point `x_tilde` (with optional incremental domain propagation).
/// 2. Cycle detection via an exact hash set of visited integer vectors, applying smart
///    fractionality-guided perturbation flips and restarts when cycling is detected.
/// 3. Blended L1-distance LP projection `min (1 - alpha) * sum_j |x_j - x_tilde_j| + alpha * c_scaled^T x`
///    with exponentially decaying `alpha`.
///
/// Every returned solution is guaranteed to pass [`verify_mip_feasible`].
pub fn feasibility_pump(
    mip: &MipProblem,
    x_lp_init: &[f64],
    oracle: &mut dyn LpOracle,
    config: &FeasPumpConfig,
) -> Option<HeuristicResult> {
    let n = mip.n_cols();
    if x_lp_init.len() != n || x_lp_init.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tol = &config.tol;
    if let Some((clean, obj)) = polish_and_verify(mip, x_lp_init, tol) {
        return Some(HeuristicResult {
            kind: HeuristicKind::AlreadyIntegral,
            primal: clean,
            obj,
            stats: HeuristicStats::default(),
        });
    }

    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| mip.var_types[j].is_integral())
        .collect();
    if int_cols.is_empty() {
        return None;
    }
    let has_continuous = int_cols.len() < n;

    let csr_view = CsrView::from_mip(mip);
    let csr = csr_view.as_csr();

    let mut prop = DomainPropagator::new(mip, *tol).ok()?;
    if prop.propagate(mip, csr, config.max_prop_pops).is_err() {
        return None;
    }

    let eff_lo = prop.lower.clone();
    let eff_hi = prop.upper.clone();
    for j in 0..n {
        if eff_lo[j] > eff_hi[j] + tol.feas {
            return None;
        }
    }

    // Prepare scaled original objective direction (always minimization).
    let sense_sign = mip.lp.sense.sign();
    let c_dir: Vec<f64> = mip.lp.obj.iter().map(|&c| sense_sign * c).collect();
    let norm_c = c_dir.iter().map(|&v| v * v).sum::<f64>().sqrt();
    let norm_d = (int_cols.len() as f64).sqrt();
    let obj_scale = if norm_c > 1e-12 {
        norm_d / norm_c
    } else {
        0.0
    };

    let mut x_lp = x_lp_init.to_vec();
    let mut basis = None;
    let mut visited: HashSet<Vec<i64>> = HashSet::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);
    let mut alpha = config.alpha_init.clamp(0.0, 0.99);
    let mut stats = HeuristicStats::default();
    let mut targets: Vec<L1Target> = Vec::with_capacity(int_cols.len());
    let mut linear_obj = vec![0.0f64; n];

    let is_valid_lp = |sol: &nm_core::LpSolution| {
        sol.status == LpStatus::Optimal
            && sol.primal.len() == n
            && sol.primal.iter().all(|v| v.is_finite())
    };

    for _iter in 0..config.max_iters {
        stats.fp_iters += 1;

        // Step 1: Round x_lp -> x_tilde (with FP 2.0 propagation if enabled).
        let (mut x_tilde, zero_conflicts) =
            round_with_propagation(mip, csr, &mut prop, &x_lp, &int_cols, &eff_lo, &eff_hi, config);
        stats.propagations = prop.prop_count;

        // Check immediately if x_tilde is already feasible.
        if let Some((clean, obj)) = polish_and_verify(mip, &x_tilde, tol) {
            return Some(HeuristicResult {
                kind: HeuristicKind::FeasibilityPump,
                primal: clean,
                obj,
                stats,
            });
        }

        // If continuous variables exist and propagated rounding found a conflict-free integer
        // assignment, solve one LP with integers fixed to x_tilde to complete continuous vars.
        if has_continuous
            && zero_conflicts
            && stats.lp_iters < config.total_lp_iter_limit
        {
            let mut fix_lo = eff_lo.clone();
            let mut fix_hi = eff_hi.clone();
            for &j in &int_cols {
                fix_lo[j] = x_tilde[j];
                fix_hi[j] = x_tilde[j];
            }
            let remaining = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
            let req = LpOracleRequest {
                lower: &fix_lo,
                upper: &fix_hi,
                obj_override: None,
                sense_override: None,
                iter_limit: config.lp_iter_limit.min(remaining),
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            if is_valid_lp(&sol) {
                if let Some((clean, obj)) = polish_and_verify(mip, &sol.primal, tol) {
                    return Some(HeuristicResult {
                        kind: HeuristicKind::FeasibilityPump,
                        primal: clean,
                        obj,
                        stats,
                    });
                }
            }
        }

        // Step 2: Cycle detection + smart perturbation / restart flips.
        let mut key = extract_int_key(&x_tilde, &int_cols);
        if visited.contains(&key) {
            smart_perturb(&mut x_tilde, &x_lp, &int_cols, &eff_lo, &eff_hi, &mut rng);
            if let Some((clean, obj)) = polish_and_verify(mip, &x_tilde, tol) {
                return Some(HeuristicResult {
                    kind: HeuristicKind::FeasibilityPump,
                    primal: clean,
                    obj,
                    stats,
                });
            }
            key = extract_int_key(&x_tilde, &int_cols);

            if visited.contains(&key) {
                if stats.fp_restarts as usize >= config.max_restarts {
                    return None;
                }
                stats.fp_restarts += 1;
                // Prioritize feasibility strongly after restarts.
                alpha = if stats.fp_restarts >= 2 {
                    0.0
                } else {
                    alpha * 0.5
                };
                for _attempt in 0..6 {
                    restart_perturb(&mut x_tilde, &x_lp, &int_cols, &eff_lo, &eff_hi, &mut rng);
                    if let Some((clean, obj)) = polish_and_verify(mip, &x_tilde, tol) {
                        return Some(HeuristicResult {
                            kind: HeuristicKind::FeasibilityPump,
                            primal: clean,
                            obj,
                            stats,
                        });
                    }
                    key = extract_int_key(&x_tilde, &int_cols);
                    if !visited.contains(&key) {
                        break;
                    }
                }
            }
        }
        visited.insert(key);

        // Step 3: Blended L1-distance LP projection.
        if stats.lp_iters >= config.total_lp_iter_limit {
            return None;
        }
        let dist_weight = 1.0 - alpha;
        let obj_weight = alpha * obj_scale;

        targets.clear();
        for &j in &int_cols {
            targets.push(L1Target {
                col: j,
                target: x_tilde[j],
                weight: dist_weight,
            });
        }
        for j in 0..n {
            linear_obj[j] = obj_weight * c_dir[j];
        }

        let remaining = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
        let sol = oracle.solve_l1_projection(
            &eff_lo,
            &eff_hi,
            &targets,
            &linear_obj,
            Some(&x_lp),
            config.lp_iter_limit.min(remaining),
            basis.as_ref(),
        );
        stats.lp_solves += 1;
        stats.lp_iters += sol.iterations;

        if !is_valid_lp(&sol) {
            // If blended objective caused numerical/unbounded trouble, drop alpha to 0 and retry once.
            if alpha > 0.0 && stats.lp_iters < config.total_lp_iter_limit {
                alpha = 0.0;
                targets.clear();
                for &j in &int_cols {
                    targets.push(L1Target {
                        col: j,
                        target: x_tilde[j],
                        weight: 1.0,
                    });
                }
                linear_obj.fill(0.0);
                let rem2 = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
                let retry = oracle.solve_l1_projection(
                    &eff_lo,
                    &eff_hi,
                    &targets,
                    &linear_obj,
                    Some(&x_lp),
                    config.lp_iter_limit.min(rem2),
                    None,
                );
                stats.lp_solves += 1;
                stats.lp_iters += retry.iterations;
                if !is_valid_lp(&retry) {
                    return None;
                }
                x_lp = retry.primal;
                basis = retry.basis;
            } else {
                return None;
            }
        } else {
            x_lp = sol.primal;
            basis = sol.basis;
        }

        // Check if projected LP point is now integer-feasible!
        if let Some((clean, obj)) = polish_and_verify(mip, &x_lp, tol) {
            return Some(HeuristicResult {
                kind: HeuristicKind::FeasibilityPump,
                primal: clean,
                obj,
                stats,
            });
        }

        // Exponentially decay objective blending weight so feasibility dominates over iterations.
        alpha *= config.alpha_decay;
        if alpha < 1e-3 {
            alpha = 0.0;
        }
    }

    None
}

/// Runs Classic Fischetti-Glover-Lodi Feasibility Pump (`alpha = 0`, no propagation).
pub fn classic_feasibility_pump(
    mip: &MipProblem,
    x_lp_init: &[f64],
    oracle: &mut dyn LpOracle,
    tol: Tolerances,
) -> Option<HeuristicResult> {
    let mut cfg = FeasPumpConfig::classic();
    cfg.tol = tol;
    feasibility_pump(mip, x_lp_init, oracle, &cfg)
}

/// Runs Objective Feasibility Pump 2.0 (constraint-propagated rounding + objective-blended L1 projection).
pub fn objective_feasibility_pump(
    mip: &MipProblem,
    x_lp_init: &[f64],
    oracle: &mut dyn LpOracle,
    tol: Tolerances,
) -> Option<HeuristicResult> {
    let mut cfg = FeasPumpConfig::objective_fp2();
    cfg.tol = tol;
    feasibility_pump(mip, x_lp_init, oracle, &cfg)
}
