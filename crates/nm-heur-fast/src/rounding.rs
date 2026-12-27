use nm_core::{MipProblem, Tolerances};

use crate::verify::{
    effective_var_bounds, is_better_obj, polish_and_verify, CsrView, VarLocks,
};
use crate::{HeuristicKind, HeuristicResult, HeuristicStats};

/// Configuration for lock-based rounding, lock repair, and ZI-rounding heuristics.
#[derive(Debug, Clone)]
pub struct RoundingConfig {
    /// Maximum repair steps in up/down lock repair (`lock_rounding`).
    pub max_repair_steps: usize,
    /// Maximum shifting passes in Wallace (2010) ZI-rounding (`zi_rounding`).
    pub max_zi_passes: usize,
    /// Whether to run an objective-improving feasible polishing pass after feasibility is reached.
    pub polish_objective: bool,
    /// Numerical tolerances for feasibility and integrality verification.
    pub tol: Tolerances,
}

impl Default for RoundingConfig {
    fn default() -> Self {
        Self {
            max_repair_steps: 256,
            max_zi_passes: 24,
            polish_objective: true,
            tol: Tolerances::default(),
        }
    }
}

/// Simple zero-lock rounding heuristic.
///
/// Rounds every fractional integer variable strictly in a zero-lock direction (a direction
/// that cannot violate any linear constraint). Succeeds only when every fractional integer
/// variable has `up_locks == 0` or `down_locks == 0`.
pub fn simple_rounding(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &RoundingConfig,
) -> Option<HeuristicResult> {
    let n = mip.n_cols();
    if x_lp.len() != n || x_lp.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tol = &config.tol;
    if let Some((clean, obj)) = polish_and_verify(mip, x_lp, tol) {
        return Some(HeuristicResult {
            kind: HeuristicKind::AlreadyIntegral,
            primal: clean,
            obj,
            stats: HeuristicStats::default(),
        });
    }

    let locks = VarLocks::compute(mip);
    let sense_sign = mip.lp.sense.sign();
    let mut x = x_lp.to_vec();

    for j in 0..n {
        if !mip.var_types[j].is_integral() || tol.is_integer(x[j]) {
            continue;
        }
        let up = locks.up[j];
        let down = locks.down[j];
        if up > 0 && down > 0 {
            return None;
        }
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        if lo > hi {
            return None;
        }
        let floor_v = x[j].floor().clamp(lo, hi);
        let ceil_v = x[j].ceil().clamp(lo, hi);

        x[j] = if down == 0 && up == 0 {
            if sense_sign * mip.lp.obj[j] >= 0.0 {
                floor_v
            } else {
                ceil_v
            }
        } else if down == 0 {
            floor_v
        } else {
            ceil_v
        };
    }

    let (clean, obj) = polish_and_verify(mip, &x, tol)?;
    Some(HeuristicResult {
        kind: HeuristicKind::SimpleRounding,
        primal: clean,
        obj,
        stats: HeuristicStats::default(),
    })
}

/// Computes violation of a single row activity `act` against `[lo, hi]`.
#[inline]
fn row_violation(act: f64, lo: f64, hi: f64) -> f64 {
    let mut v = 0.0f64;
    if lo.is_finite() && act < lo {
        v = v.max(lo - act);
    }
    if hi.is_finite() && act > hi {
        v = v.max(act - hi);
    }
    v
}

/// Evaluates the change in total constraint violation if column `col` is shifted by `delta`.
fn col_shift_viol_delta(
    mip: &MipProblem,
    col: usize,
    delta: f64,
    act: &[f64],
    row_lo: &[f64],
    row_hi: &[f64],
) -> (f64, usize) {
    let (rows, vals) = mip.lp.csc.col(col);
    let mut delta_viol = 0.0f64;
    let mut newly_violated = 0usize;
    for (&r, &a) in rows.iter().zip(vals.iter()) {
        let ri = r as usize;
        let old_v = row_violation(act[ri], row_lo[ri], row_hi[ri]);
        let new_v = row_violation(act[ri] + a * delta, row_lo[ri], row_hi[ri]);
        delta_viol += new_v - old_v;
        if old_v <= 1e-9 && new_v > 1e-9 {
            newly_violated += 1;
        }
    }
    (delta_viol, newly_violated)
}

/// Applies `x[col] += delta` and incrementally updates `act = A * x`.
#[inline]
fn apply_col_shift(mip: &MipProblem, col: usize, delta: f64, x: &mut [f64], act: &mut [f64]) {
    x[col] += delta;
    let (rows, vals) = mip.lp.csc.col(col);
    for (&r, &a) in rows.iter().zip(vals.iter()) {
        act[r as usize] += a * delta;
    }
}

/// Greedy objective-improving feasible polishing pass over integer variables (keeps all rows feasible).
fn greedy_objective_polish(
    mip: &MipProblem,
    x: &mut [f64],
    act: &mut [f64],
    row_lo: &[f64],
    row_hi: &[f64],
    eff_lo: &[f64],
    eff_hi: &[f64],
    tol: &Tolerances,
) {
    let n = mip.n_cols();
    let sense_sign = mip.lp.sense.sign();

    // Order variables by largest potential objective improvement per unit step.
    let mut order: Vec<usize> = (0..n)
        .filter(|&j| mip.var_types[j].is_integral() && (sense_sign * mip.lp.obj[j]).abs() > tol.opt)
        .collect();
    order.sort_by(|&a, &b| {
        let ca = (sense_sign * mip.lp.obj[a]).abs();
        let cb = (sense_sign * mip.lp.obj[b]).abs();
        cb.total_cmp(&ca).then_with(|| a.cmp(&b))
    });

    for _pass in 0..4 {
        let mut improved = false;
        for &j in &order {
            let c_min = sense_sign * mip.lp.obj[j];
            let dir = if c_min < 0.0 { 1.0 } else { -1.0 };

            // Compute maximum feasible step in direction `dir` (only finite steps).
            let mut max_step = if dir > 0.0 {
                eff_hi[j] - x[j]
            } else {
                x[j] - eff_lo[j]
            };
            if max_step < 1.0 - tol.int || !max_step.is_finite() {
                // Avoid unbounded shifts if variable is unbounded in improving direction.
                if !max_step.is_finite() {
                    max_step = 100.0;
                } else {
                    continue;
                }
            }

            let (rows, vals) = mip.lp.csc.col(j);
            for (&r, &a) in rows.iter().zip(vals.iter()) {
                let ri = r as usize;
                let coeff = a * dir;
                if coeff > tol.zero {
                    if row_hi[ri].is_finite() {
                        let slack = (row_hi[ri] - act[ri]).max(0.0);
                        max_step = max_step.min(slack / coeff);
                    }
                } else if coeff < -tol.zero {
                    if row_lo[ri].is_finite() {
                        let slack = (act[ri] - row_lo[ri]).max(0.0);
                        max_step = max_step.min(slack / (-coeff));
                    }
                }
            }

            let int_step = (max_step + tol.feas).floor();
            if int_step >= 1.0 {
                let target = (x[j] + dir * int_step).clamp(eff_lo[j], eff_hi[j]);
                let actual_delta = target - x[j];
                if actual_delta.abs() >= 0.5 {
                    // Verify no row becomes violated before committing.
                    let (dv, _) = col_shift_viol_delta(mip, j, actual_delta, act, row_lo, row_hi);
                    if dv <= tol.feas * 0.1 {
                        apply_col_shift(mip, j, actual_delta, x, act);
                        improved = true;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
}

/// Lock-guided rounding followed by iterative up/down lock violation repair.
///
/// Phase 1: Rounds fractional integer variables ordered by minimum lock count, choosing the
/// feasible rounding direction whenever possible, or the direction minimizing new row violations
/// and lock count otherwise.
/// Phase 2: Iteratively repairs violated rows by shifting incident variables (preferring zero-lock
/// or low-lock moves that strictly decrease total constraint violation, with short-term tabu
/// cycle avoidance).
pub fn lock_rounding(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &RoundingConfig,
) -> Option<HeuristicResult> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    if x_lp.len() != n || x_lp.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tol = &config.tol;
    if let Some((clean, obj)) = polish_and_verify(mip, x_lp, tol) {
        return Some(HeuristicResult {
            kind: HeuristicKind::AlreadyIntegral,
            primal: clean,
            obj,
            stats: HeuristicStats::default(),
        });
    }

    let locks = VarLocks::compute(mip);
    let (row_lo, row_hi) = mip.lp.all_row_bounds();
    let sense_sign = mip.lp.sense.sign();

    let mut eff_lo = Vec::with_capacity(n);
    let mut eff_hi = Vec::with_capacity(n);
    for j in 0..n {
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        if lo > hi {
            return None;
        }
        eff_lo.push(lo);
        eff_hi.push(hi);
    }

    let mut x = x_lp.to_vec();
    // Snap near-integers and clamp bounds first.
    for j in 0..n {
        if mip.var_types[j].is_integral() && tol.is_integer(x[j]) {
            x[j] = x[j].round();
        }
        x[j] = x[j].clamp(eff_lo[j], eff_hi[j]);
    }

    let mut act = vec![0.0f64; m];
    mip.lp.csc.mul_vec(&x, &mut act);

    // Phase 1: Order fractional integer variables by smallest min(up_locks, down_locks),
    // tie-breaking by smallest fractionality and column index.
    let mut frac_vars: Vec<usize> = (0..n)
        .filter(|&j| mip.var_types[j].is_integral() && !tol.is_integer(x[j]))
        .collect();
    frac_vars.sort_by(|&a, &b| {
        let la = locks.up[a].min(locks.down[a]);
        let lb = locks.up[b].min(locks.down[b]);
        let fa = (x[a] - x[a].round()).abs();
        let fb = (x[b] - x[b].round()).abs();
        la.cmp(&lb)
            .then_with(|| fa.total_cmp(&fb))
            .then_with(|| a.cmp(&b))
    });

    for &j in &frac_vars {
        let floor_v = x[j].floor().clamp(eff_lo[j], eff_hi[j]);
        let ceil_v = x[j].ceil().clamp(eff_lo[j], eff_hi[j]);
        let d_down = floor_v - x[j];
        let d_up = ceil_v - x[j];

        if (floor_v - ceil_v).abs() < 0.5 {
            apply_col_shift(mip, j, d_down, &mut x, &mut act);
            continue;
        }

        let (dv_down, nv_down) = col_shift_viol_delta(mip, j, d_down, &act, &row_lo, &row_hi);
        let (dv_up, nv_up) = col_shift_viol_delta(mip, j, d_up, &act, &row_lo, &row_hi);

        let down_feas = dv_down <= tol.feas * 0.5 && nv_down == 0;
        let up_feas = dv_up <= tol.feas * 0.5 && nv_up == 0;

        let chosen_delta = if down_feas && !up_feas {
            d_down
        } else if up_feas && !down_feas {
            d_up
        } else if down_feas && up_feas {
            // Both feasible: prefer better objective, then fewer locks, then closer to LP value.
            let obj_down = sense_sign * mip.lp.obj[j] * d_down;
            let obj_up = sense_sign * mip.lp.obj[j] * d_up;
            if (obj_down - obj_up).abs() > tol.opt {
                if obj_down < obj_up {
                    d_down
                } else {
                    d_up
                }
            } else if locks.down[j] != locks.up[j] {
                if locks.down[j] < locks.up[j] {
                    d_down
                } else {
                    d_up
                }
            } else if d_down.abs() <= d_up.abs() {
                d_down
            } else {
                d_up
            }
        } else {
            // Neither keeps all rows feasible: prefer fewer locks first when one side has 0 locks,
            // otherwise smaller violation increase, then fewer locks, then objective.
            if locks.down[j] == 0 && locks.up[j] > 0 {
                d_down
            } else if locks.up[j] == 0 && locks.down[j] > 0 {
                d_up
            } else if (dv_down - dv_up).abs() > tol.feas {
                if dv_down < dv_up {
                    d_down
                } else {
                    d_up
                }
            } else if locks.down[j] != locks.up[j] {
                if locks.down[j] < locks.up[j] {
                    d_down
                } else {
                    d_up
                }
            } else if sense_sign * mip.lp.obj[j] * d_down <= sense_sign * mip.lp.obj[j] * d_up {
                d_down
            } else {
                d_up
            }
        };

        apply_col_shift(mip, j, chosen_delta, &mut x, &mut act);
    }

    // Phase 2: Up/down lock repair for violated rows.
    let csr_view = CsrView::from_mip(mip);
    let csr = csr_view.as_csr();
    let mut stats = HeuristicStats::default();
    let mut last_dir = vec![0i8; n];
    let mut last_step = vec![0usize; n];

    for step in 1..=config.max_repair_steps {
        // Find the most violated row.
        let mut worst_row = None;
        let mut worst_viol = tol.feas;
        for i in 0..m {
            let v = row_violation(act[i], row_lo[i], row_hi[i]);
            if v > worst_viol {
                worst_viol = v;
                worst_row = Some(i);
            }
        }
        let Some(ri) = worst_row else {
            break;
        };

        let need_decrease = row_hi[ri].is_finite() && act[ri] > row_hi[ri] + tol.feas;
        let viol = if need_decrease {
            act[ri] - row_hi[ri]
        } else {
            row_lo[ri] - act[ri]
        };

        let (cols, vals) = csr.row(ri);
        // Best move: (delta_viol, newly_violated, dir_locks, obj_delta, col, delta)
        let mut best_move: Option<(f64, usize, u32, f64, usize, f64)> = None;

        for (&c_u32, &a) in cols.iter().zip(vals.iter()) {
            if a.abs() <= tol.zero {
                continue;
            }
            let j = c_u32 as usize;
            // To decrease activity: need a * delta < 0 => sign(delta) = -sign(a).
            // To increase activity: need a * delta > 0 => sign(delta) = +sign(a).
            let dir: f64 = if need_decrease {
                if a > 0.0 {
                    -1.0
                } else {
                    1.0
                }
            } else if a > 0.0 {
                1.0
            } else {
                -1.0
            };
            let dir_i8: i8 = if dir > 0.0 { 1 } else { -1 };

            // Avoid immediate reversal of a recent step (tabu tenure 4).
            if last_step[j] > 0 && step.saturating_sub(last_step[j]) <= 4 && last_dir[j] == -dir_i8
            {
                continue;
            }

            let raw_mag = viol / a.abs();
            let mut candidates = [0.0f64; 2];
            let mut n_cand = 0usize;

            if mip.var_types[j].is_integral() {
                let target1 = (x[j] + dir).clamp(eff_lo[j], eff_hi[j]);
                let d1 = target1 - x[j];
                if d1.abs() >= 0.5 {
                    candidates[n_cand] = d1;
                    n_cand += 1;
                }
                let multi = raw_mag.ceil();
                if multi > 1.5 && multi <= 1e6 {
                    let target2 = (x[j] + dir * multi).clamp(eff_lo[j], eff_hi[j]);
                    let d2 = target2 - x[j];
                    if d2.abs() >= 0.5 && (d2 - d1).abs() >= 0.5 {
                        candidates[n_cand] = d2;
                        n_cand += 1;
                    }
                }
            } else {
                let target = (x[j] + dir * raw_mag).clamp(eff_lo[j], eff_hi[j]);
                let d = target - x[j];
                if d.abs() > tol.zero {
                    candidates[n_cand] = d;
                    n_cand += 1;
                }
            }

            let dir_locks = if dir > 0.0 {
                locks.up[j]
            } else {
                locks.down[j]
            };

            for &delta in &candidates[..n_cand] {
                let (dv, nv) = col_shift_viol_delta(mip, j, delta, &act, &row_lo, &row_hi);
                let obj_d = sense_sign * mip.lp.obj[j] * delta;
                let better = match best_move {
                    None => true,
                    Some((bdv, bnv, bl, bobj, _, _)) => {
                        if (dv - bdv).abs() > 1e-9 {
                            dv < bdv
                        } else if nv != bnv {
                            nv < bnv
                        } else if dir_locks != bl {
                            dir_locks < bl
                        } else {
                            obj_d < bobj
                        }
                    }
                };
                if better {
                    best_move = Some((dv, nv, dir_locks, obj_d, j, delta));
                }
            }
        }

        let Some((dv, _, _, _, col, delta)) = best_move else {
            break;
        };
        // Require progress or bounded exploration on plateaus (avoid exploding violations).
        if dv > worst_viol * 0.5 {
            break;
        }
        apply_col_shift(mip, col, delta, &mut x, &mut act);
        last_dir[col] = if delta > 0.0 { 1 } else { -1 };
        last_step[col] = step;
        stats.repair_steps += 1;
    }

    if config.polish_objective {
        // Recompute activities cleanly before polishing to avoid any accumulated drift.
        mip.lp.csc.mul_vec(&x, &mut act);
        let all_rows_ok = (0..m).all(|i| row_violation(act[i], row_lo[i], row_hi[i]) <= tol.feas);
        if all_rows_ok {
            greedy_objective_polish(mip, &mut x, &mut act, &row_lo, &row_hi, &eff_lo, &eff_hi, tol);
        }
    }

    let (clean, obj) = polish_and_verify(mip, &x, tol)?;
    Some(HeuristicResult {
        kind: HeuristicKind::LockRounding,
        primal: clean,
        obj,
        stats,
    })
}

/// Wallace (2010) ZI-Rounding heuristic.
///
/// Shifts fractional integer variables strictly within remaining row and variable slack bounds
/// so LP feasibility is never lost. Even when a variable cannot immediately reach an integer
/// bound, partial shifts reduce fractionality and free slack in shared constraints for other
/// variables in subsequent passes.
pub fn zi_rounding(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &RoundingConfig,
) -> Option<HeuristicResult> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    if x_lp.len() != n || x_lp.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tol = &config.tol;
    if let Some((clean, obj)) = polish_and_verify(mip, x_lp, tol) {
        return Some(HeuristicResult {
            kind: HeuristicKind::AlreadyIntegral,
            primal: clean,
            obj,
            stats: HeuristicStats::default(),
        });
    }

    let (row_lo, row_hi) = mip.lp.all_row_bounds();
    let sense_sign = mip.lp.sense.sign();

    let mut eff_lo = Vec::with_capacity(n);
    let mut eff_hi = Vec::with_capacity(n);
    for j in 0..n {
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        if lo > hi {
            return None;
        }
        eff_lo.push(lo);
        eff_hi.push(hi);
    }

    let mut x = x_lp.to_vec();
    let mut act = vec![0.0f64; m];
    mip.lp.csc.mul_vec(&x, &mut act);

    // Require starting point to be LP-feasible (within tolerance).
    for i in 0..m {
        if row_violation(act[i], row_lo[i], row_hi[i]) > tol.feas * 10.0 {
            return None;
        }
    }

    let mut stats = HeuristicStats::default();

    for _pass in 0..config.max_zi_passes {
        let mut frac_vars: Vec<usize> = (0..n)
            .filter(|&j| mip.var_types[j].is_integral() && !tol.is_integer(x[j]))
            .collect();
        if frac_vars.is_empty() {
            break;
        }

        // Order by smallest fractional distance to an integer first.
        frac_vars.sort_by(|&a, &b| {
            let fa = (x[a] - x[a].round()).abs();
            let fb = (x[b] - x[b].round()).abs();
            fa.total_cmp(&fb).then_with(|| a.cmp(&b))
        });

        let mut total_shift = 0.0f64;

        for &j in &frac_vars {
            let xj = x[j];
            let f_down = xj - xj.floor();
            let f_up = xj.ceil() - xj;
            if f_down <= tol.int || f_up <= tol.int {
                continue;
            }

            // Compute exact maximum upward and downward shifts preserving all row and var bounds.
            let mut delta_up = (eff_hi[j] - xj).max(0.0);
            let mut delta_down = (xj - eff_lo[j]).max(0.0);

            let (rows, vals) = mip.lp.csc.col(j);
            for (&r, &a) in rows.iter().zip(vals.iter()) {
                if a.abs() <= tol.zero {
                    continue;
                }
                let ri = r as usize;
                let slack_hi = if row_hi[ri].is_finite() {
                    (row_hi[ri] - act[ri]).max(0.0)
                } else {
                    f64::INFINITY
                };
                let slack_lo = if row_lo[ri].is_finite() {
                    (act[ri] - row_lo[ri]).max(0.0)
                } else {
                    f64::INFINITY
                };
                if a > 0.0 {
                    delta_up = delta_up.min(slack_hi / a);
                    delta_down = delta_down.min(slack_lo / a);
                } else {
                    let abs_a = -a;
                    delta_up = delta_up.min(slack_lo / abs_a);
                    delta_down = delta_down.min(slack_hi / abs_a);
                }
            }

            let can_up_int = delta_up + tol.feas >= f_up && xj.ceil() <= eff_hi[j] + tol.feas;
            let can_down_int = delta_down + tol.feas >= f_down && xj.floor() >= eff_lo[j] - tol.feas;

            let chosen_delta = if can_up_int && can_down_int {
                let c_min = sense_sign * mip.lp.obj[j];
                if c_min < -tol.opt {
                    xj.ceil() - xj
                } else if c_min > tol.opt {
                    xj.floor() - xj
                } else if f_up <= f_down {
                    xj.ceil() - xj
                } else {
                    xj.floor() - xj
                }
            } else if can_up_int {
                xj.ceil() - xj
            } else if can_down_int {
                xj.floor() - xj
            } else {
                // Partial slack-preserving shift (Wallace ZI-roundability):
                // pick the direction yielding the strictly larger fractionality reduction.
                let step_up = delta_up.min(f_up);
                let step_down = delta_down.min(f_down);
                let frac_before = f_down.min(f_up);

                let new_up = xj + step_up;
                let frac_up = (new_up - new_up.round()).abs();
                let gain_up = frac_before - frac_up;

                let new_down = xj - step_down;
                let frac_down = (new_down - new_down.round()).abs();
                let gain_down = frac_before - frac_down;

                if gain_up > 1e-9 && gain_up >= gain_down {
                    step_up
                } else if gain_down > 1e-9 {
                    -step_down
                } else if step_up > 1e-9 && step_down <= 1e-9 && frac_up <= frac_before + 1e-12 {
                    step_up
                } else if step_down > 1e-9 && step_up <= 1e-9 && frac_down <= frac_before + 1e-12 {
                    -step_down
                } else {
                    0.0
                }
            };

            if chosen_delta.abs() > 1e-12 {
                apply_col_shift(mip, j, chosen_delta, &mut x, &mut act);
                total_shift += chosen_delta.abs();
                stats.repair_steps += 1;
            }
        }

        if total_shift <= 1e-9 {
            break;
        }
    }

    if config.polish_objective {
        mip.lp.csc.mul_vec(&x, &mut act);
        let all_int = (0..n).all(|j| !mip.var_types[j].is_integral() || tol.is_integer(x[j]));
        let all_rows_ok = (0..m).all(|i| row_violation(act[i], row_lo[i], row_hi[i]) <= tol.feas);
        if all_int && all_rows_ok {
            for j in 0..n {
                if mip.var_types[j].is_integral() {
                    x[j] = x[j].round();
                }
            }
            mip.lp.csc.mul_vec(&x, &mut act);
            greedy_objective_polish(mip, &mut x, &mut act, &row_lo, &row_hi, &eff_lo, &eff_hi, tol);
        }
    }

    let (clean, obj) = polish_and_verify(mip, &x, tol)?;
    Some(HeuristicResult {
        kind: HeuristicKind::ZiRounding,
        primal: clean,
        obj,
        stats,
    })
}

/// Runs simple rounding, ZI-rounding, and lock-repair rounding and returns the best verified
/// feasible solution found.
pub fn run_rounding_suite(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &RoundingConfig,
) -> Option<HeuristicResult> {
    let mut best: Option<HeuristicResult> = None;
    let sense = mip.lp.sense;

    for cand in [
        simple_rounding(mip, x_lp, config),
        zi_rounding(mip, x_lp, config),
        lock_rounding(mip, x_lp, config),
    ] {
        if let Some(res) = cand {
            let take = match &best {
                None => true,
                Some(cur) => is_better_obj(sense, res.obj, cur.obj, 1e-9),
            };
            if take {
                best = Some(res);
            }
        }
    }
    best
}
