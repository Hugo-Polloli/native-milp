use std::collections::HashMap;

use nm_core::{UndoOp, VarType, ZERO_TOL};

use crate::model::WorkModel;
use crate::PresolveStatus;

/// SplitMix64 mixer for deterministic canonical row/column hashing.
#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn is_near_integer(val: f64, tol: f64) -> bool {
    val.is_finite() && (val - val.round()).abs() <= tol
}

#[inline]
fn scale_bound(bound: f64, factor: f64) -> f64 {
    if !bound.is_finite() {
        if (bound.is_sign_positive() && factor > 0.0)
            || (bound.is_sign_negative() && factor < 0.0)
        {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        bound * factor
    }
}

#[inline]
fn add_bounds(a: f64, b: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a + b
    } else if a == f64::NEG_INFINITY || b == f64::NEG_INFINITY {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

impl WorkModel {
    /// Pass 1: Removes empty rows, substitutes fixed variables, and fixes empty columns.
    pub fn pass_empty_and_fixed(&mut self) -> Result<bool, PresolveStatus> {
        let mut changed = false;
        let feas = self.config.tol.feas;
        let int_tol = self.config.tol.int;
        let sense_sign = self.sense.sign();

        // 1a. Fixed variables first (can create empty rows/columns).
        for j in 0..self.n_cols() {
            if !self.col_active[j] {
                continue;
            }
            if self.is_col_fixed(j) {
                let val = if self.var_type[j].is_integral() {
                    let r = self.lower[j].round();
                    if (r - self.lower[j]).abs() > int_tol || (r - self.upper[j]).abs() > int_tol {
                        return Err(PresolveStatus::Infeasible);
                    }
                    r
                } else {
                    0.5 * (self.lower[j] + self.upper[j])
                };
                self.fix_col(j, val);
                self.stats.fixed_vars_removed += 1;
                changed = true;
            }
        }

        // 1b. Empty rows.
        for r in 0..self.n_rows() {
            if !self.row_active[r] {
                continue;
            }
            if self.rows[r].is_empty() {
                if self.row_lhs[r] > feas || self.row_rhs[r] < -feas {
                    return Err(PresolveStatus::Infeasible);
                }
                self.row_active[r] = false;
                self.stats.empty_rows_removed += 1;
                changed = true;
            }
        }

        // 1c. Empty columns.
        for j in 0..self.n_cols() {
            if !self.col_active[j] {
                continue;
            }
            if self.cols[j].is_empty() {
                let eff_c = sense_sign * self.obj[j];
                if eff_c > ZERO_TOL {
                    if self.lower[j].is_finite() {
                        let val = self.lower[j];
                        self.fix_col(j, val);
                        self.stats.empty_cols_removed += 1;
                        changed = true;
                    } else {
                        self.detected_unbounded = true;
                    }
                } else if eff_c < -ZERO_TOL {
                    if self.upper[j].is_finite() {
                        let val = self.upper[j];
                        self.fix_col(j, val);
                        self.stats.empty_cols_removed += 1;
                        changed = true;
                    } else {
                        self.detected_unbounded = true;
                    }
                } else {
                    // Zero objective: pick any feasible point (prefer 0.0 if within bounds).
                    let val = if self.lower[j] <= 0.0 && 0.0 <= self.upper[j] {
                        0.0
                    } else if self.lower[j].is_finite() {
                        self.lower[j]
                    } else if self.upper[j].is_finite() {
                        self.upper[j]
                    } else {
                        0.0
                    };
                    let val = if self.var_type[j].is_integral() {
                        val.round()
                    } else {
                        val
                    };
                    self.fix_col(j, val);
                    self.stats.empty_cols_removed += 1;
                    changed = true;
                }
            }
        }

        Ok(changed)
    }

    /// Pass 2: Eliminates row singletons by tightening the variable bound directly.
    pub fn pass_row_singletons(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_row_singleton {
            return Ok(false);
        }
        let mut changed = false;
        let feas = self.config.tol.feas;

        for r in 0..self.n_rows() {
            if !self.row_active[r] || self.rows[r].len() != 1 {
                continue;
            }
            let e = self.rows[r][0];
            let j = e.col as usize;
            let a = e.val;
            if a.abs() <= ZERO_TOL {
                self.remove_row(r);
                if self.row_lhs[r] > feas || self.row_rhs[r] < -feas {
                    return Err(PresolveStatus::Infeasible);
                }
                self.stats.empty_rows_removed += 1;
                changed = true;
                continue;
            }

            let lhs = self.row_lhs[r];
            let rhs = self.row_rhs[r];
            let (new_lo, new_hi) = if a > 0.0 {
                (
                    if lhs.is_finite() {
                        lhs / a
                    } else {
                        f64::NEG_INFINITY
                    },
                    if rhs.is_finite() {
                        rhs / a
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if rhs.is_finite() {
                        rhs / a
                    } else {
                        f64::NEG_INFINITY
                    },
                    if lhs.is_finite() {
                        lhs / a
                    } else {
                        f64::INFINITY
                    },
                )
            };

            self.tighten_col_bounds_exact(j, new_lo, new_hi, a.abs())?;

            // Post-verify that the updated bounds on column j strictly imply the singleton row
            // within 0.1 * feas before removing row r.
            let lo_ok = if lhs.is_finite() {
                if a > 0.0 {
                    self.lower[j].is_finite() && a * self.lower[j] >= lhs - 0.1 * feas
                } else {
                    self.upper[j].is_finite() && a * self.upper[j] >= lhs - 0.1 * feas
                }
            } else {
                true
            };
            let hi_ok = if rhs.is_finite() {
                if a > 0.0 {
                    self.upper[j].is_finite() && a * self.upper[j] <= rhs + 0.1 * feas
                } else {
                    self.lower[j].is_finite() && a * self.lower[j] <= rhs + 0.1 * feas
                }
            } else {
                true
            };

            if lo_ok && hi_ok {
                self.remove_row(r);
                self.stats.row_singletons_removed += 1;
                changed = true;
            }
        }

        Ok(changed)
    }

    /// Pass 3: Detects infeasible, redundant, and forcing rows using min/max row activities.
    pub fn pass_forcing_and_redundant(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_forcing_redundant {
            return Ok(false);
        }
        let mut changed = false;
        let feas = self.config.tol.feas;

        for r in 0..self.n_rows() {
            if !self.row_active[r] || self.rows[r].is_empty() {
                continue;
            }
            let act = self.compute_row_activity(r);
            let lhs = self.row_lhs[r];
            let rhs = self.row_rhs[r];
            let err_scale = ((self.rows[r].len() as f64) * 8.0 * f64::EPSILON).max(1e-14);
            let min_err = err_scale * act.min_abs_sum;
            let max_err = err_scale * act.max_abs_sum;

            // 1. Infeasibility checks (guarded against catastrophic cancellation).
            if act.min_inf_count == 0 && rhs.is_finite() && act.min_finite - min_err > rhs + feas {
                return Err(PresolveStatus::Infeasible);
            }
            if act.max_inf_count == 0 && lhs.is_finite() && act.max_finite + max_err < lhs - feas {
                return Err(PresolveStatus::Infeasible);
            }

            // 2. Forcing rows.
            // Lower-forcing: min_act == rhs (within strict tolerance scaled by smallest |a_ij|,
            // and only when floating-point summation error min_err cannot mask real slack).
            let force_tol = (1e-12 * act.min_abs_a).min(1e-12);
            if act.min_inf_count == 0
                && rhs.is_finite()
                && min_err <= 0.25 * force_tol
                && (rhs - (act.min_finite - min_err)) <= force_tol
                && (act.min_finite + min_err - rhs) <= feas
            {
                let entries: Vec<(usize, f64)> =
                    self.rows[r].iter().map(|e| (e.col as usize, e.val)).collect();
                let all_safe = entries.iter().all(|&(j, a)| {
                    let f = if a > 0.0 { self.lower[j] } else { self.upper[j] };
                    f.is_finite() && f.abs() <= self.config.max_finite_bound
                });
                if all_safe {
                    for &(j, a) in &entries {
                        let forced = if a > 0.0 {
                            self.lower[j]
                        } else {
                            self.upper[j]
                        };
                        self.tighten_col_bounds_exact(j, forced, forced, a.abs())?;
                    }
                    // Check other side (lhs) is satisfied by the forced activity.
                    if lhs.is_finite() && act.min_finite + min_err < lhs - feas {
                        return Err(PresolveStatus::Infeasible);
                    }
                    self.remove_row(r);
                    self.stats.forcing_rows_applied += 1;
                    changed = true;
                    continue;
                }
            }

            // Upper-forcing: max_act == lhs.
            if act.max_inf_count == 0
                && lhs.is_finite()
                && max_err <= 0.25 * force_tol
                && ((act.max_finite + max_err) - lhs) <= force_tol
                && (lhs - (act.max_finite - max_err)) <= feas
            {
                let entries: Vec<(usize, f64)> =
                    self.rows[r].iter().map(|e| (e.col as usize, e.val)).collect();
                let all_safe = entries.iter().all(|&(j, a)| {
                    let f = if a > 0.0 { self.upper[j] } else { self.lower[j] };
                    f.is_finite() && f.abs() <= self.config.max_finite_bound
                });
                if all_safe {
                    for &(j, a) in &entries {
                        let forced = if a > 0.0 {
                            self.upper[j]
                        } else {
                            self.lower[j]
                        };
                        self.tighten_col_bounds_exact(j, forced, forced, a.abs())?;
                    }
                    if rhs.is_finite() && act.max_finite - max_err > rhs + feas {
                        return Err(PresolveStatus::Infeasible);
                    }
                    self.remove_row(r);
                    self.stats.forcing_rows_applied += 1;
                    changed = true;
                    continue;
                }
            }

            // 3. Redundant sides / redundant row (conservative against cancellation).
            let mut side_relaxed = false;
            if act.max_inf_count == 0
                && rhs.is_finite()
                && act.max_finite + max_err <= rhs + ZERO_TOL
            {
                self.row_rhs[r] = f64::INFINITY;
                side_relaxed = true;
            }
            if act.min_inf_count == 0
                && lhs.is_finite()
                && act.min_finite - min_err >= lhs - ZERO_TOL
            {
                self.row_lhs[r] = f64::NEG_INFINITY;
                side_relaxed = true;
            }
            if !self.row_lhs[r].is_finite() && !self.row_rhs[r].is_finite() {
                self.remove_row(r);
                self.stats.redundant_rows_removed += 1;
                changed = true;
            } else if side_relaxed {
                changed = true;
            }
        }

        Ok(changed)
    }

    /// Pass 4: Domain propagation (bound strengthening) across all active rows,
    /// with inner dirty-row propagation sweeps for fast fixed-point convergence.
    pub fn pass_bound_strengthening(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_bound_strengthening {
            return Ok(false);
        }
        let mut changed = false;
        let feas = self.config.tol.feas;
        let m = self.n_rows();
        let mut dirty = vec![true; m];
        let mut next_dirty = vec![false; m];

        for sweep in 0..4usize {
            let mut sweep_changed = false;
            if sweep > 0 {
                next_dirty.fill(false);
            }

            for r in 0..m {
                if !dirty[r] || !self.row_active[r] || self.rows[r].len() < 2 {
                    continue;
                }
                let mut act = self.compute_row_activity(r);
                let lhs = self.row_lhs[r];
                let rhs = self.row_rhs[r];

                let len = self.rows[r].len();
                for idx in 0..len {
                    let e = self.rows[r][idx];
                    let j = e.col as usize;
                    let a = e.val;
                    if a.abs() <= 1e-9 {
                        continue;
                    }
                    let lo_j = self.lower[j];
                    let hi_j = self.upper[j];

                    let mut imp_lo = f64::NEG_INFINITY;
                    let mut imp_hi = f64::INFINITY;
                    let small_a_slack = if a.abs() < 1.0 { 0.1 * feas } else { 0.0 };

                    // Propagate from a^T x <= rhs using min activity of other terms.
                    if rhs.is_finite() {
                        let err_min = 1e-13 * (act.min_abs_sum + rhs.abs());
                        if err_min / a.abs() <= 1e-8 {
                            if a > 0.0 {
                                let other_min = if act.min_inf_count == 0 {
                                    Some(act.min_finite - a * lo_j)
                                } else if act.min_inf_count == 1 && !lo_j.is_finite() {
                                    Some(act.min_finite)
                                } else {
                                    None
                                };
                                if let Some(om) = other_min {
                                    let numer = rhs - om + err_min + small_a_slack;
                                    if act.min_abs_sum <= 1e10 * numer.abs().max(1.0) {
                                        imp_hi = imp_hi.min(numer / a);
                                    }
                                }
                            } else {
                                let other_min = if act.min_inf_count == 0 {
                                    Some(act.min_finite - a * hi_j)
                                } else if act.min_inf_count == 1 && !hi_j.is_finite() {
                                    Some(act.min_finite)
                                } else {
                                    None
                                };
                                if let Some(om) = other_min {
                                    // Dividing by negative a flips +err_min into a conservative lower bound.
                                    let numer = rhs - om + err_min + small_a_slack;
                                    if act.min_abs_sum <= 1e10 * numer.abs().max(1.0) {
                                        imp_lo = imp_lo.max(numer / a);
                                    }
                                }
                            }
                        }
                    }

                    // Propagate from a^T x >= lhs using max activity of other terms.
                    if lhs.is_finite() {
                        let err_max = 1e-13 * (act.max_abs_sum + lhs.abs());
                        if err_max / a.abs() <= 1e-8 {
                            if a > 0.0 {
                                let other_max = if act.max_inf_count == 0 {
                                    Some(act.max_finite - a * hi_j)
                                } else if act.max_inf_count == 1 && !hi_j.is_finite() {
                                    Some(act.max_finite)
                                } else {
                                    None
                                };
                                if let Some(om) = other_max {
                                    let numer = lhs - om - err_max - small_a_slack;
                                    if act.max_abs_sum <= 1e10 * numer.abs().max(1.0) {
                                        imp_lo = imp_lo.max(numer / a);
                                    }
                                }
                            } else {
                                let other_max = if act.max_inf_count == 0 {
                                    Some(act.max_finite - a * lo_j)
                                } else if act.max_inf_count == 1 && !lo_j.is_finite() {
                                    Some(act.max_finite)
                                } else {
                                    None
                                };
                                if let Some(om) = other_max {
                                    // Dividing by negative a flips -err_max into a conservative upper bound.
                                    let numer = lhs - om - err_max - small_a_slack;
                                    if act.max_abs_sum <= 1e10 * numer.abs().max(1.0) {
                                        imp_hi = imp_hi.min(numer / a);
                                    }
                                }
                            }
                        }
                    }

                    if imp_lo.is_finite() || imp_hi.is_finite() {
                        if self.tighten_col_bounds(j, imp_lo, imp_hi)? {
                            changed = true;
                            sweep_changed = true;
                            // Mark all rows touching column j dirty for the next inner sweep,
                            // and refresh current row activity immediately so remaining entries
                            // in row r propagate in the same sweep.
                            for ce in &self.cols[j] {
                                next_dirty[ce.row as usize] = true;
                            }
                            act = self.compute_row_activity(r);
                        }
                    }
                }
            }

            if !sweep_changed {
                break;
            }
            std::mem::swap(&mut dirty, &mut next_dirty);
        }

        Ok(changed)
    }

    /// Pass 5: Coefficient tightening for binary and bounded integer variables in one-sided
    /// `Le` and `Ge` inequalities, with scale-aware cancellation and rounding guards.
    pub fn pass_coeff_tightening(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_coeff_tightening {
            return Ok(false);
        }
        let mut changed = false;
        let feas_guard = 0.01 * self.config.tol.feas;

        for r in 0..self.n_rows() {
            if !self.row_active[r] || self.rows[r].len() < 2 {
                continue;
            }

            if self.is_le_only(r) {
                let act = self.compute_row_activity(r);
                if act.max_inf_count != 0 {
                    continue;
                }
                let err_scale = ((self.rows[r].len() as f64) * 8.0 * f64::EPSILON).max(1e-14);
                let max_err = err_scale * (act.max_abs_sum + self.row_rhs[r].abs());
                let mut max_act = act.max_finite;
                let mut rhs = self.row_rhs[r];
                if max_act - max_err <= rhs + 1e-9 {
                    continue;
                }

                for rpos in 0..self.rows[r].len() {
                    let e = self.rows[r][rpos];
                    let j = e.col as usize;
                    if !self.var_type[j].is_integral() {
                        continue;
                    }
                    let lo = self.lower[j];
                    let hi = self.upper[j];
                    if !lo.is_finite() || !hi.is_finite() || hi - lo < 0.5 {
                        continue;
                    }
                    let a = e.val;
                    if a > 0.0 && max_act + max_err - a < rhs - 1e-9 {
                        let delta = rhs - (max_act + max_err - a);
                        let shift = delta * hi;
                        let shift_err = 4.0 * f64::EPSILON * ((a * hi).abs() + shift.abs() + rhs.abs());
                        if delta > 1e-9 * a.max(1.0)
                            && delta < a - 1e-12
                            && max_err <= 1e-6 * delta
                            && act.max_abs_sum <= 1e10 * (rhs - (max_act - a)).abs().max(1.0)
                            && shift_err <= feas_guard
                        {
                            let new_a = a - delta;
                            rhs -= shift;
                            max_act -= shift;
                            self.set_at_row_pos(r, rpos, new_a);
                            self.row_rhs[r] = rhs;
                            self.stats.coeffs_tightened += 1;
                            changed = true;
                        }
                    } else if a < 0.0 && max_act + max_err + a < rhs - 1e-9 {
                        let delta = rhs - (max_act + max_err + a);
                        let abs_a = -a;
                        let shift = delta * lo;
                        let shift_err = 4.0 * f64::EPSILON * ((abs_a * lo).abs() + shift.abs() + rhs.abs());
                        if delta > 1e-9 * abs_a.max(1.0)
                            && delta < abs_a - 1e-12
                            && max_err <= 1e-6 * delta
                            && act.max_abs_sum <= 1e10 * (rhs - (max_act + a)).abs().max(1.0)
                            && shift_err <= feas_guard
                        {
                            let new_a = a + delta;
                            rhs += shift;
                            max_act += shift;
                            self.set_at_row_pos(r, rpos, new_a);
                            self.row_rhs[r] = rhs;
                            self.stats.coeffs_tightened += 1;
                            changed = true;
                        }
                    }
                }
            } else if self.is_ge_only(r) {
                let act = self.compute_row_activity(r);
                if act.min_inf_count != 0 {
                    continue;
                }
                let err_scale = ((self.rows[r].len() as f64) * 8.0 * f64::EPSILON).max(1e-14);
                let min_err = err_scale * (act.min_abs_sum + self.row_lhs[r].abs());
                let mut min_act = act.min_finite;
                let mut lhs = self.row_lhs[r];
                if min_act + min_err >= lhs - 1e-9 {
                    continue;
                }

                for rpos in 0..self.rows[r].len() {
                    let e = self.rows[r][rpos];
                    let j = e.col as usize;
                    if !self.var_type[j].is_integral() {
                        continue;
                    }
                    let lo = self.lower[j];
                    let hi = self.upper[j];
                    if !lo.is_finite() || !hi.is_finite() || hi - lo < 0.5 {
                        continue;
                    }
                    let a = e.val;
                    if a > 0.0 && min_act - min_err + a > lhs + 1e-9 {
                        let delta = (min_act - min_err + a) - lhs;
                        let shift = delta * lo;
                        let shift_err = 4.0 * f64::EPSILON * ((a * lo).abs() + shift.abs() + lhs.abs());
                        if delta > 1e-9 * a.max(1.0)
                            && delta < a - 1e-12
                            && min_err <= 1e-6 * delta
                            && act.min_abs_sum <= 1e10 * ((min_act + a) - lhs).abs().max(1.0)
                            && shift_err <= feas_guard
                        {
                            let new_a = a - delta;
                            lhs -= shift;
                            min_act -= shift;
                            self.set_at_row_pos(r, rpos, new_a);
                            self.row_lhs[r] = lhs;
                            self.stats.coeffs_tightened += 1;
                            changed = true;
                        }
                    } else if a < 0.0 && min_act - min_err - a > lhs + 1e-9 {
                        let delta = (min_act - min_err - a) - lhs;
                        let abs_a = -a;
                        let shift = delta * hi;
                        let shift_err = 4.0 * f64::EPSILON * ((abs_a * hi).abs() + shift.abs() + lhs.abs());
                        if delta > 1e-9 * abs_a.max(1.0)
                            && delta < abs_a - 1e-12
                            && min_err <= 1e-6 * delta
                            && act.min_abs_sum <= 1e10 * ((min_act - a) - lhs).abs().max(1.0)
                            && shift_err <= feas_guard
                        {
                            let new_a = a + delta;
                            lhs += shift;
                            min_act += shift;
                            self.set_at_row_pos(r, rpos, new_a);
                            self.row_lhs[r] = lhs;
                            self.stats.coeffs_tightened += 1;
                            changed = true;
                        }
                    }
                }
            }
        }

        Ok(changed)
    }

    /// Pass 6: Column singleton elimination (free, implied-free, and continuous slack-like
    /// singletons in equality or binding inequality rows).
    pub fn pass_col_singletons(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_col_singleton {
            return Ok(false);
        }
        let mut changed = false;
        let sense_sign = self.sense.sign();

        for j in 0..self.n_cols() {
            if !self.col_active[j] || self.cols[j].len() != 1 {
                continue;
            }
            let ce = self.cols[j][0];
            let r = ce.row as usize;
            let a_rj = ce.val;
            if !self.row_active[r] || a_rj.abs() < self.config.min_pivot_abs {
                continue;
            }
            // If row r is also a row singleton, let pass_row_singletons handle it cleanly.
            if self.rows[r].len() < 2 {
                continue;
            }
            if self.rows[r].len() > self.config.max_subst_row_nnz {
                continue;
            }

            let is_cont = self.var_type[j] == VarType::Continuous;
            let eff_c = sense_sign * self.obj[j];

            // For one-sided inequality rows, check if a continuous column singleton is forced
            // tight at optimality (or completely free with zero objective). Keep `b` local so we
            // do not mutate row bounds if a later numerical guard skips the elimination.
            let b = if self.is_eq_row(r) {
                0.5 * (self.row_lhs[r] + self.row_rhs[r])
            } else {
                if !is_cont {
                    continue;
                }
                let lo_j = self.lower[j];
                let hi_j = self.upper[j];

                if self.is_le_only(r) {
                    let rhs = self.row_rhs[r];
                    let act = self.compute_row_activity(r);
                    let other_min = if a_rj > 0.0 {
                        if act.min_inf_count == 0 {
                            Some(act.min_finite - a_rj * lo_j)
                        } else if act.min_inf_count == 1 && !lo_j.is_finite() {
                            Some(act.min_finite)
                        } else {
                            None
                        }
                    } else if act.min_inf_count == 0 {
                        Some(act.min_finite - a_rj * hi_j)
                    } else if act.min_inf_count == 1 && !hi_j.is_finite() {
                        Some(act.min_finite)
                    } else {
                        None
                    };

                    let err_min = 1e-13 * (act.min_abs_sum + rhs.abs());
                    let can_make_eq = if eff_c.abs() <= ZERO_TOL {
                        !lo_j.is_finite() && !hi_j.is_finite()
                    } else if a_rj > 0.0 && eff_c < -ZERO_TOL {
                        !hi_j.is_finite()
                            || other_min.map_or(false, |om| {
                                (rhs - om + err_min) / a_rj <= hi_j + 1e-12
                            })
                    } else if a_rj < 0.0 && eff_c > ZERO_TOL {
                        !lo_j.is_finite()
                            || other_min.map_or(false, |om| {
                                (rhs - om + err_min) / a_rj >= lo_j - 1e-12
                            })
                    } else {
                        false
                    };

                    if can_make_eq {
                        rhs
                    } else {
                        continue;
                    }
                } else if self.is_ge_only(r) {
                    let lhs = self.row_lhs[r];
                    let act = self.compute_row_activity(r);
                    let other_max = if a_rj > 0.0 {
                        if act.max_inf_count == 0 {
                            Some(act.max_finite - a_rj * hi_j)
                        } else if act.max_inf_count == 1 && !hi_j.is_finite() {
                            Some(act.max_finite)
                        } else {
                            None
                        }
                    } else if act.max_inf_count == 0 {
                        Some(act.max_finite - a_rj * lo_j)
                    } else if act.max_inf_count == 1 && !lo_j.is_finite() {
                        Some(act.max_finite)
                    } else {
                        None
                    };

                    let err_max = 1e-13 * (act.max_abs_sum + lhs.abs());
                    let can_make_eq = if eff_c.abs() <= ZERO_TOL {
                        !lo_j.is_finite() && !hi_j.is_finite()
                    } else if a_rj > 0.0 && eff_c > ZERO_TOL {
                        !lo_j.is_finite()
                            || other_max.map_or(false, |om| {
                                (lhs - om - err_max) / a_rj >= lo_j - 1e-12
                            })
                    } else if a_rj < 0.0 && eff_c < -ZERO_TOL {
                        !hi_j.is_finite()
                            || other_max.map_or(false, |om| {
                                (lhs - om - err_max) / a_rj <= hi_j + 1e-12
                            })
                    } else {
                        false
                    };

                    if can_make_eq {
                        lhs
                    } else {
                        continue;
                    }
                } else {
                    continue;
                }
            };

            // Check pivot ratio stability if objective is nonzero.
            let c_j = self.obj[j];
            if c_j.abs() > ZERO_TOL {
                let mut ok_ratio = true;
                for e in &self.rows[r] {
                    if e.col as usize != j && (e.val / a_rj).abs() > self.config.max_pivot_ratio {
                        ok_ratio = false;
                        break;
                    }
                }
                if !ok_ratio {
                    continue;
                }
            }

            // If x_j is integral, every other variable in row r must be integral and every ratio
            // b/a_rj and a_rk/a_rj must be an exact integer so postsolve x_j is guaranteed integer.
            if !is_cont {
                if !is_near_integer(b / a_rj, 1e-12) {
                    // Check if all other vars are integral and ratios are integral -> infeasible!
                    let all_other_int_ratio = self.rows[r].iter().all(|e| {
                        e.col as usize == j
                            || (self.var_type[e.col as usize].is_integral()
                                && is_near_integer(e.val / a_rj, 1e-12))
                    });
                    if all_other_int_ratio && !is_near_integer(b / a_rj, self.config.tol.int) {
                        return Err(PresolveStatus::Infeasible);
                    }
                    continue;
                }
                let ok_int = self.rows[r].iter().all(|e| {
                    e.col as usize == j
                        || (self.var_type[e.col as usize].is_integral()
                            && is_near_integer(e.val / a_rj, 1e-12))
                });
                if !ok_int {
                    continue;
                }
            }

            // Compute implied bounds on x_j from the other entries in row r to see if x_j is
            // free / implied-free (row removed completely) or bounded (row becomes range/ineq).
            let lo_j = self.lower[j];
            let hi_j = self.upper[j];

            let mut other_min = 0.0;
            let mut other_min_abs = 0.0;
            let mut other_min_inf = false;
            let mut other_max = 0.0;
            let mut other_max_abs = 0.0;
            let mut other_max_inf = false;
            for e in &self.rows[r] {
                let k = e.col as usize;
                if k == j {
                    continue;
                }
                let a = e.val;
                let lk = self.lower[k];
                let uk = self.upper[k];
                if a > 0.0 {
                    if lk.is_finite() {
                        let t = a * lk;
                        other_min += t;
                        other_min_abs += t.abs();
                    } else {
                        other_min_inf = true;
                    }
                    if uk.is_finite() {
                        let t = a * uk;
                        other_max += t;
                        other_max_abs += t.abs();
                    } else {
                        other_max_inf = true;
                    }
                } else {
                    if uk.is_finite() {
                        let t = a * uk;
                        other_min += t;
                        other_min_abs += t.abs();
                    } else {
                        other_min_inf = true;
                    }
                    if lk.is_finite() {
                        let t = a * lk;
                        other_max += t;
                        other_max_abs += t.abs();
                    } else {
                        other_max_inf = true;
                    }
                }
            }

            let err_min = 1e-13 * (other_min_abs + b.abs());
            let err_max = 1e-13 * (other_max_abs + b.abs());
            let (imp_lo, imp_hi) = if a_rj > 0.0 {
                (
                    if !other_max_inf {
                        (b - other_max - err_max) / a_rj
                    } else {
                        f64::NEG_INFINITY
                    },
                    if !other_min_inf {
                        (b - other_min + err_min) / a_rj
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if !other_min_inf {
                        (b - other_min + err_min) / a_rj
                    } else {
                        f64::NEG_INFINITY
                    },
                    if !other_max_inf {
                        (b - other_max - err_max) / a_rj
                    } else {
                        f64::INFINITY
                    },
                )
            };

            let free_lo = !lo_j.is_finite() || (imp_lo.is_finite() && imp_lo >= lo_j - 1e-12);
            let free_hi = !hi_j.is_finite() || (imp_hi.is_finite() && imp_hi <= hi_j + 1e-12);
            let implied_free = free_lo && free_hi;

            // Compute new row bounds for S = sum_{k != j} a_rk x_k = b - a_rj * x_j.
            let (new_row_lhs, new_row_rhs) = if implied_free {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else if a_rj > 0.0 {
                (
                    if hi_j.is_finite() {
                        b - a_rj * hi_j
                    } else {
                        f64::NEG_INFINITY
                    },
                    if lo_j.is_finite() {
                        b - a_rj * lo_j
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if lo_j.is_finite() {
                        b - a_rj * lo_j
                    } else {
                        f64::NEG_INFINITY
                    },
                    if hi_j.is_finite() {
                        b - a_rj * hi_j
                    } else {
                        f64::INFINITY
                    },
                )
            };

            if (new_row_lhs.is_finite() && new_row_lhs.abs() > self.config.max_finite_bound)
                || (new_row_rhs.is_finite() && new_row_rhs.abs() > self.config.max_finite_bound)
            {
                continue;
            }

            // Record UndoOp::SubstitutedVar BEFORE mutating row r.
            let mut indices = Vec::with_capacity(self.rows[r].len() - 1);
            let mut coeffs = Vec::with_capacity(self.rows[r].len() - 1);
            for e in &self.rows[r] {
                if e.col as usize != j {
                    indices.push(e.col);
                    coeffs.push(e.val);
                }
            }

            // Substitute x_j = (b - sum a_rk x_k) / a_rj into the objective.
            if c_j != 0.0 {
                let ratio_c = c_j / a_rj;
                self.obj_offset += ratio_c * b;
                for (&k, &a_rk) in indices.iter().zip(coeffs.iter()) {
                    self.obj[k as usize] -= ratio_c * a_rk;
                }
            }

            // Remove column j from the matrix.
            self.remove_col(j);

            // Update or delete row r.
            if !new_row_lhs.is_finite() && !new_row_rhs.is_finite() {
                self.remove_row(r);
            } else {
                self.row_lhs[r] = new_row_lhs;
                self.row_rhs[r] = new_row_rhs;
            }

            self.undo.push(UndoOp::SubstitutedVar {
                col: j as u32,
                rhs: b,
                pivot_coeff: a_rj,
                indices,
                coeffs,
            });
            self.stats.col_singletons_removed += 1;
            changed = true;
        }

        Ok(changed)
    }

    /// Pass 7: Doubleton equality substitution `a*x + b*y = c`.
    pub fn pass_doubleton_eq(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_doubleton_eq {
            return Ok(false);
        }
        let mut changed = false;

        for r in 0..self.n_rows() {
            if !self.row_active[r] || !self.is_eq_row(r) || self.rows[r].len() != 2 {
                continue;
            }

            let e0 = self.rows[r][0];
            let e1 = self.rows[r][1];
            let c0 = e0.col as usize;
            let c1 = e1.col as usize;
            let a0 = e0.val;
            let a1 = e1.val;
            let rhs = 0.5 * (self.row_lhs[r] + self.row_rhs[r]);

            if a0.abs() <= ZERO_TOL || a1.abs() <= ZERO_TOL {
                continue;
            }

            // Evaluate candidate (col_elim, col_keep, pivot, other_coeff).
            let cand0 = self.check_doubleton_candidate(c0, c1, a0, a1, rhs)?;
            let cand1 = self.check_doubleton_candidate(c1, c0, a1, a0, rhs)?;

            let chosen = match (cand0, cand1) {
                (Some(x), Some(y)) => {
                    // Prefer fewer fill-in rows, then smaller |scale|.
                    let nnz_x = self.cols[x.0].len();
                    let nnz_y = self.cols[y.0].len();
                    if nnz_x < nnz_y || (nnz_x == nnz_y && x.2.abs() <= y.2.abs()) {
                        Some(x)
                    } else {
                        Some(y)
                    }
                }
                (Some(x), None) => Some(x),
                (None, Some(y)) => Some(y),
                (None, None) => None,
            };

            let Some((col_elim, col_keep, scale, shift)) = chosen else {
                continue;
            };

            // Transfer bounds from col_elim to col_keep:
            // l_elim <= scale * x_keep + shift <= u_elim.
            let l_e = self.lower[col_elim];
            let u_e = self.upper[col_elim];
            let (keep_lo, keep_hi) = if scale > 0.0 {
                (
                    if l_e.is_finite() {
                        (l_e - shift) / scale
                    } else {
                        f64::NEG_INFINITY
                    },
                    if u_e.is_finite() {
                        (u_e - shift) / scale
                    } else {
                        f64::INFINITY
                    },
                )
            } else {
                (
                    if u_e.is_finite() {
                        (u_e - shift) / scale
                    } else {
                        f64::NEG_INFINITY
                    },
                    if l_e.is_finite() {
                        (l_e - shift) / scale
                    } else {
                        f64::INFINITY
                    },
                )
            };

            let old_keep_lo = self.lower[col_keep];
            let old_keep_hi = self.upper[col_keep];
            let old_bounds_tightened = self.stats.bounds_tightened;

            self.tighten_col_bounds_exact(col_keep, keep_lo, keep_hi, scale.abs())?;

            // Post-verify that every x_keep in [lower[col_keep], upper[col_keep]] maps to a
            // valid x_elim = scale * x_keep + shift in [l_e - 0.1*feas, u_e + 0.1*feas].
            let feas = self.config.tol.feas;
            let new_lo = self.lower[col_keep];
            let new_hi = self.upper[col_keep];
            let lo_safe = if new_lo.is_finite() {
                let xe = scale * new_lo + shift;
                (!l_e.is_finite() || xe >= l_e - 0.1 * feas)
                    && (!u_e.is_finite() || xe <= u_e + 0.1 * feas)
            } else if scale > 0.0 {
                !l_e.is_finite()
            } else {
                !u_e.is_finite()
            };
            let hi_safe = if new_hi.is_finite() {
                let xe = scale * new_hi + shift;
                (!l_e.is_finite() || xe >= l_e - 0.1 * feas)
                    && (!u_e.is_finite() || xe <= u_e + 0.1 * feas)
            } else if scale > 0.0 {
                !u_e.is_finite()
            } else {
                !l_e.is_finite()
            };

            if !lo_safe || !hi_safe {
                self.lower[col_keep] = old_keep_lo;
                self.upper[col_keep] = old_keep_hi;
                self.stats.bounds_tightened = old_bounds_tightened;
                continue;
            }

            // Remove the doubleton equality row r first.
            self.remove_row(r);

            // Substitute into objective: c_elim * (scale * x_keep + shift).
            let c_elim = self.obj[col_elim];
            if c_elim != 0.0 {
                self.obj_offset += c_elim * shift;
                self.obj[col_keep] += c_elim * scale;
            }

            // Collect remaining incident rows of col_elim, remove col_elim, and update each row.
            let incident: Vec<(usize, f64)> = self.cols[col_elim]
                .iter()
                .map(|ce| (ce.row as usize, ce.val))
                .collect();
            self.remove_col(col_elim);

            for (row_i, d) in incident {
                if !self.row_active[row_i] {
                    continue;
                }
                if shift != 0.0 {
                    let s = d * shift;
                    if self.row_lhs[row_i].is_finite() {
                        self.row_lhs[row_i] -= s;
                    }
                    if self.row_rhs[row_i].is_finite() {
                        self.row_rhs[row_i] -= s;
                    }
                }
                self.add_to_entry(row_i, col_keep, d * scale);
            }

            self.undo.push(UndoOp::DoubletonEq {
                col_elim: col_elim as u32,
                col_keep: col_keep as u32,
                scale,
                shift,
            });
            self.stats.doubleton_eqs_eliminated += 1;
            changed = true;
        }

        Ok(changed)
    }

    /// Checks whether eliminating `col_elim` in terms of `col_keep` from
    /// `pivot * x_elim + other * x_keep = rhs` is type-valid and numerically safe.
    /// Returns `Ok(Some((col_elim, col_keep, scale, shift)))`.
    fn check_doubleton_candidate(
        &self,
        col_elim: usize,
        col_keep: usize,
        pivot: f64,
        other: f64,
        rhs: f64,
    ) -> Result<Option<(usize, usize, f64, f64)>, PresolveStatus> {
        if pivot.abs() < self.config.min_pivot_abs {
            return Ok(None);
        }
        if self.cols[col_elim].len() > self.config.max_fill_in + 1 {
            return Ok(None);
        }

        let mut scale = -other / pivot;
        let mut shift = rhs / pivot;
        if !scale.is_finite()
            || !shift.is_finite()
            || scale.abs() > self.config.max_pivot_ratio
            || scale.abs() < 1e-9
            || shift.abs() > self.config.max_finite_bound
        {
            return Ok(None);
        }

        let elim_int = self.var_type[col_elim].is_integral();
        let keep_int = self.var_type[col_keep].is_integral();

        match (elim_int, keep_int) {
            (false, _) => {
                // Continuous eliminated in terms of Continuous or Integral: always valid.
                Ok(Some((col_elim, col_keep, scale, shift)))
            }
            (true, false) => {
                // Never eliminate an integral variable in terms of a continuous variable.
                Ok(None)
            }
            (true, true) => {
                // Both integral: valid iff scale and shift are both exact integers.
                if is_near_integer(scale, 1e-12) {
                    if is_near_integer(shift, 1e-12) {
                        scale = scale.round();
                        shift = shift.round();
                        Ok(Some((col_elim, col_keep, scale, shift)))
                    } else if !is_near_integer(shift, self.config.tol.int) {
                        // x_elim - round(scale) * x_keep = shift has integer LHS and fractional RHS!
                        Err(PresolveStatus::Infeasible)
                    } else {
                        Ok(None)
                    }
                } else {
                    Ok(None)
                }
            }
        }
    }

    /// Pass 7b: Implied-free variable substitution from sparse equality rows (`len >= 3`).
    ///
    /// Eliminates a variable `x_j` whose bounds `[l_j, u_j]` are implied by its incident rows
    /// (including `r` itself and/or other kept rows `r2 != r`), substituting `x_j` out of all
    /// other rows containing `j` with bounded fill-in, strict pivot ratio `<= 1e3`, unbounded
    /// exactness guards, and exact `UndoOp::SubstitutedVar` postsolve.
    pub fn pass_implied_free_subst(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_implied_free_subst {
            return Ok(false);
        }
        let mut changed = false;
        let max_row_len = self.config.max_subst_row_nnz.min(32);
        let max_ratio = self.config.max_pivot_ratio.min(1e3);

        for r in 0..self.n_rows() {
            if !self.row_active[r] || !self.is_eq_row(r) {
                continue;
            }
            let r_len = self.rows[r].len();
            if r_len < 3 || r_len > max_row_len {
                continue;
            }
            let rhs = 0.5 * (self.row_lhs[r] + self.row_rhs[r]);
            if !rhs.is_finite() {
                continue;
            }

            // Pick the best implied-free candidate in row r:
            // minimize (col_deg, net_fill, max_coeff_ratio).
            let mut best: Option<(usize, f64, usize, isize, f64)> = None;

            for rpos in 0..r_len {
                let e = self.rows[r][rpos];
                let j = e.col as usize;
                let a_rj = e.val;
                if !self.col_active[j] || a_rj.abs() < self.config.min_pivot_abs {
                    continue;
                }
                let col_deg = self.cols[j].len();
                if col_deg < 2 || col_deg > 4 {
                    continue;
                }
                // Focus on continuous implied-free variables so binary implication chains
                // stay intact for probing/clique analysis and doubleton/equiv passes.
                let is_int_j = self.var_type[j].is_integral();
                if is_int_j {
                    continue;
                }
                if col_deg == 3 && r_len > 10 {
                    continue;
                }
                if col_deg == 4 && r_len > 8 {
                    continue;
                }
                if (rhs / a_rj).abs() > self.config.max_finite_bound {
                    continue;
                }

                // Check pivot ratios across row r.
                let mut max_r_ratio = 0.0f64;
                let mut row_ok = true;
                for re in &self.rows[r] {
                    let k = re.col as usize;
                    if k == j {
                        continue;
                    }
                    let ratio = re.val / a_rj;
                    if !ratio.is_finite() || ratio.abs() > max_ratio {
                        row_ok = false;
                        break;
                    }
                    if ratio.abs() > max_r_ratio {
                        max_r_ratio = ratio.abs();
                    }
                }
                if !row_ok {
                    continue;
                }

                // Check objective substitution numerical safety.
                let c_j = self.obj[j];
                if c_j != 0.0 {
                    let ratio_c = c_j / a_rj;
                    if !ratio_c.is_finite()
                        || !(ratio_c * rhs).is_finite()
                        || (ratio_c * rhs).abs() > 1e15
                    {
                        continue;
                    }
                    let obj_ok = self.rows[r].iter().all(|re| {
                        re.col as usize == j
                            || ((ratio_c * re.val).is_finite()
                                && (ratio_c * re.val).abs() <= 1e14)
                    });
                    if !obj_ok {
                        continue;
                    }
                }

                // Verify j is implied-free: both lower[j] and upper[j] must be either infinite
                // or strictly implied by at least one incident active row of j (including r).
                if !self.is_col_implied_free(j, false) {
                    continue;
                }

                // Validate fill-in and numerical conditioning on every target row r2 != r.
                let Some(net_fill) = self.eval_subst_fill_and_safety(r, j, a_rj, rhs, max_ratio)
                else {
                    continue;
                };

                let fill_ok = col_deg == 2
                    || (col_deg == 3 && net_fill <= 4)
                    || (col_deg == 4 && net_fill <= 0);
                if !fill_ok {
                    continue;
                }

                let better = match best {
                    None => true,
                    Some((_, _, b_deg, b_fill, b_rat)) => {
                        (col_deg, net_fill) < (b_deg, b_fill)
                            || ((col_deg, net_fill) == (b_deg, b_fill) && max_r_ratio < b_rat)
                    }
                };
                if better {
                    best = Some((j, a_rj, col_deg, net_fill, max_r_ratio));
                }
            }

            let Some((j, a_rj, _, _, _)) = best else {
                continue;
            };

            // Snapshot row r entries (excluding j) for UndoOp::SubstitutedVar and substitution.
            let mut indices = Vec::with_capacity(r_len - 1);
            let mut coeffs = Vec::with_capacity(r_len - 1);
            for e in &self.rows[r] {
                if e.col as usize != j {
                    indices.push(e.col);
                    coeffs.push(e.val);
                }
            }

            // Snapshot other incident rows of j before mutating matrix.
            let other_rows: Vec<(usize, f64)> = self.cols[j]
                .iter()
                .filter(|ce| ce.row as usize != r)
                .map(|ce| (ce.row as usize, ce.val))
                .collect();

            // Substitute into objective.
            let c_j = self.obj[j];
            if c_j != 0.0 {
                let ratio_c = c_j / a_rj;
                self.obj_offset += ratio_c * rhs;
                for (&k, &a_rk) in indices.iter().zip(coeffs.iter()) {
                    self.obj[k as usize] -= ratio_c * a_rk;
                }
            }

            // Remove equality row r and column j, then substitute into every other row r2.
            self.remove_row(r);
            self.remove_col(j);

            for (r2, d) in other_rows {
                if !self.row_active[r2] {
                    continue;
                }
                let alpha = -d / a_rj;
                let rhs_shift = (d / a_rj) * rhs;
                if rhs_shift != 0.0 {
                    if self.row_lhs[r2].is_finite() {
                        self.row_lhs[r2] -= rhs_shift;
                    }
                    if self.row_rhs[r2].is_finite() {
                        self.row_rhs[r2] -= rhs_shift;
                    }
                }
                for (&k, &a_rk) in indices.iter().zip(coeffs.iter()) {
                    self.add_to_entry(r2, k as usize, alpha * a_rk);
                }
            }

            self.undo.push(UndoOp::SubstitutedVar {
                col: j as u32,
                rhs,
                pivot_coeff: a_rj,
                indices,
                coeffs,
            });
            self.stats.implied_free_substs += 1;
            changed = true;
        }

        Ok(changed)
    }

    /// Returns true if column `j`'s finite bounds `[lower[j], upper[j]]` are conservatively
    /// implied by its active incident rows.
    fn is_col_implied_free(&self, j: usize, guaranteed_int: bool) -> bool {
        let lo_j = self.lower[j];
        let hi_j = self.upper[j];
        let mut free_lo = !lo_j.is_finite();
        let mut free_hi = !hi_j.is_finite();
        if free_lo && free_hi {
            return true;
        }

        for ce in &self.cols[j] {
            let r_cand = ce.row as usize;
            if !self.row_active[r_cand] {
                continue;
            }
            let a = ce.val;
            if a.abs() < self.config.min_pivot_abs {
                continue;
            }
            let act = self.compute_row_activity(r_cand);
            let err_scale = ((self.rows[r_cand].len() as f64) * 8.0 * f64::EPSILON).max(1e-14);
            let lhs = self.row_lhs[r_cand];
            let rhs = self.row_rhs[r_cand];

            // Bound from a^T x <= rhs.
            if rhs.is_finite() {
                let (other_min, other_min_abs) = if a > 0.0 {
                    if act.min_inf_count == 0 {
                        let t = a * lo_j;
                        (Some(act.min_finite - t), act.min_abs_sum - t.abs())
                    } else if act.min_inf_count == 1 && !lo_j.is_finite() {
                        (Some(act.min_finite), act.min_abs_sum)
                    } else {
                        (None, 0.0)
                    }
                } else if act.min_inf_count == 0 {
                    let t = a * hi_j;
                    (Some(act.min_finite - t), act.min_abs_sum - t.abs())
                } else if act.min_inf_count == 1 && !hi_j.is_finite() {
                    (Some(act.min_finite), act.min_abs_sum)
                } else {
                    (None, 0.0)
                };
                if let Some(om) = other_min {
                    let err_min = err_scale * (other_min_abs.max(0.0) + rhs.abs());
                    let numer = rhs - om;
                    if err_min / a.abs() <= 1e-10
                        && other_min_abs <= 1e10 * numer.abs().max(1.0)
                    {
                        if a > 0.0 && !free_hi {
                            let imp_hi = (numer + err_min) / a;
                            if imp_hi <= hi_j + 1e-12
                                || (guaranteed_int && (imp_hi + 1e-9).floor() <= hi_j)
                            {
                                free_hi = true;
                            }
                        } else if a < 0.0 && !free_lo {
                            let imp_lo = (numer + err_min) / a;
                            if imp_lo >= lo_j - 1e-12
                                || (guaranteed_int && (imp_lo - 1e-9).ceil() >= lo_j)
                            {
                                free_lo = true;
                            }
                        }
                    }
                }
            }

            // Bound from a^T x >= lhs.
            if lhs.is_finite() && (!free_lo || !free_hi) {
                let (other_max, other_max_abs) = if a > 0.0 {
                    if act.max_inf_count == 0 {
                        let t = a * hi_j;
                        (Some(act.max_finite - t), act.max_abs_sum - t.abs())
                    } else if act.max_inf_count == 1 && !hi_j.is_finite() {
                        (Some(act.max_finite), act.max_abs_sum)
                    } else {
                        (None, 0.0)
                    }
                } else if act.max_inf_count == 0 {
                    let t = a * lo_j;
                    (Some(act.max_finite - t), act.max_abs_sum - t.abs())
                } else if act.max_inf_count == 1 && !lo_j.is_finite() {
                    (Some(act.max_finite), act.max_abs_sum)
                } else {
                    (None, 0.0)
                };
                if let Some(om) = other_max {
                    let err_max = err_scale * (other_max_abs.max(0.0) + lhs.abs());
                    let numer = lhs - om;
                    if err_max / a.abs() <= 1e-10
                        && other_max_abs <= 1e10 * numer.abs().max(1.0)
                    {
                        if a > 0.0 && !free_lo {
                            let imp_lo = (numer - err_max) / a;
                            if imp_lo >= lo_j - 1e-12
                                || (guaranteed_int && (imp_lo - 1e-9).ceil() >= lo_j)
                            {
                                free_lo = true;
                            }
                        } else if a < 0.0 && !free_hi {
                            let imp_hi = (numer - err_max) / a;
                            if imp_hi <= hi_j + 1e-12
                                || (guaranteed_int && (imp_hi + 1e-9).floor() <= hi_j)
                            {
                                free_hi = true;
                            }
                        }
                    }
                }
            }

            if free_lo && free_hi {
                return true;
            }
        }
        false
    }

    /// Simulates substituting `x_j` from equality row `r` into every other row `r2 != r`
    /// containing `j`. Returns `Some(net_nnz_change)` if numerically well-conditioned and safe,
    /// or `None` if any cancellation, unbounded-var rounding, dynamic-range, or row-length guard
    /// would be violated.
    fn eval_subst_fill_and_safety(
        &self,
        r: usize,
        j: usize,
        a_rj: f64,
        rhs: f64,
        max_ratio: f64,
    ) -> Option<isize> {
        let r_len = self.rows[r].len();
        let col_deg = self.cols[j].len();
        let max_target_len = if col_deg == 2 { 128 } else { 64 };
        let mut net_fill: isize = -(r_len as isize);

        for ce in &self.cols[j] {
            let r2 = ce.row as usize;
            if r2 == r || !self.row_active[r2] {
                continue;
            }
            let d = ce.val;
            let alpha = -d / a_rj;
            if !alpha.is_finite() || alpha.abs() > max_ratio || alpha.abs() < 1e-6 {
                return None;
            }
            let rhs_shift = (d / a_rj) * rhs;
            if !rhs_shift.is_finite() {
                return None;
            }
            let lhs2 = self.row_lhs[r2];
            let rhs2 = self.row_rhs[r2];
            let ref_rhs = [lhs2, rhs2]
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(f64::abs)
                .fold(1.0f64, f64::max);
            if rhs_shift.abs() > 1e8 * ref_rhs {
                return None;
            }
            if (lhs2.is_finite() && (lhs2 - rhs_shift).abs() > self.config.max_finite_bound)
                || (rhs2.is_finite() && (rhs2 - rhs_shift).abs() > self.config.max_finite_bound)
            {
                return None;
            }

            let mut orig_max = 0.0f64;
            let mut orig_min = f64::INFINITY;
            for e2 in &self.rows[r2] {
                let av = e2.val.abs();
                if av > orig_max {
                    orig_max = av;
                }
                if av < orig_min {
                    orig_min = av;
                }
            }
            let orig_dyn = if orig_min > 0.0 && orig_min.is_finite() {
                orig_max / orig_min
            } else {
                1.0
            };

            let mut new_max = 0.0f64;
            let mut new_min = f64::INFINITY;
            let mut added = 0isize;
            let mut cancelled = 0isize;
            let mut dropped_act_err = 0.0f64;

            // Untouched entries of r2 (neither j nor in row r).
            for e2 in &self.rows[r2] {
                let c2 = e2.col as usize;
                if c2 == j {
                    continue;
                }
                if !self.rows[r].iter().any(|re| re.col as usize == c2) {
                    let av = e2.val.abs();
                    if av > new_max {
                        new_max = av;
                    }
                    if av < new_min {
                        new_min = av;
                    }
                }
            }

            // Entries from row r (excluding j) merged into r2.
            let alpha_exact = a_rj.mul_add(-alpha, -d) == 0.0;
            for re in &self.rows[r] {
                let k = re.col as usize;
                if k == j {
                    continue;
                }
                let a_rk = re.val;
                let delta = alpha * a_rk;
                if !delta.is_finite() {
                    return None;
                }
                let prod_lo = alpha.mul_add(a_rk, -delta);
                let lo_k = self.lower[k];
                let hi_k = self.upper[k];
                let bound_scale = if lo_k.is_finite() && hi_k.is_finite() {
                    lo_k.abs().max(hi_k.abs())
                } else {
                    f64::INFINITY
                };

                let existing = self.rows[r2]
                    .iter()
                    .find(|e2| e2.col as usize == k)
                    .map(|e2| e2.val);

                match existing {
                    Some(old_v) => {
                        let new_v = old_v + delta;
                        let cancel_tol = 1e-12 * old_v.abs().max(delta.abs());
                        if !bound_scale.is_finite() {
                            // Never accept inexact rounding or cancellation on an unbounded var.
                            let bb = new_v - old_v;
                            let sum_lo = (old_v - (new_v - bb)) + (delta - bb);
                            if !alpha_exact || prod_lo != 0.0 || sum_lo != 0.0 {
                                return None;
                            }
                            if new_v == 0.0 {
                                cancelled += 1;
                            } else {
                                let av = new_v.abs();
                                if av > new_max {
                                    new_max = av;
                                }
                                if av < new_min {
                                    new_min = av;
                                }
                            }
                        } else if new_v == 0.0
                            || (new_v.abs() <= cancel_tol && new_v.abs() <= ZERO_TOL)
                        {
                            dropped_act_err += new_v.abs() * bound_scale;
                            if dropped_act_err > 1e-10 {
                                return None;
                            }
                            cancelled += 1;
                        } else {
                            let av = new_v.abs();
                            if av > new_max {
                                new_max = av;
                            }
                            if av < new_min {
                                new_min = av;
                            }
                        }
                    }
                    None => {
                        if !bound_scale.is_finite() && (!alpha_exact || prod_lo != 0.0) {
                            return None;
                        }
                        if delta.abs() > ZERO_TOL {
                            added += 1;
                            let av = delta.abs();
                            if av > new_max {
                                new_max = av;
                            }
                            if av < new_min {
                                new_min = av;
                            }
                        }
                    }
                }
            }

            let new_len = (self.rows[r2].len() as isize) - 1 + added - cancelled;
            if new_len > max_target_len {
                return None;
            }
            if new_len > 0 && new_min.is_finite() && new_min > 0.0 {
                let new_dyn = new_max / new_min;
                let dyn_cap = 1e6_f64.max(orig_dyn * 100.0);
                if new_dyn > dyn_cap || new_min < 1e-9 {
                    return None;
                }
            }

            net_fill += added - cancelled - 1;
        }

        Some(net_fill)
    }

    /// Pass 8a: Parallel row detection via canonical support hashing.
    pub fn pass_parallel_rows(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_parallel_rows {
            return Ok(false);
        }
        let mut changed = false;
        let feas = self.config.tol.feas;

        // Bucket rows by (len, support_hash).
        // Store sorted (col, val) for active rows with len >= 2.
        let mut buckets: HashMap<(usize, u64), Vec<(usize, Vec<(u32, f64)>)>> = HashMap::new();
        let mut scratch: Vec<(u32, f64)> = Vec::new();

        for r in 0..self.n_rows() {
            if !self.row_active[r] || self.rows[r].len() < 2 {
                continue;
            }
            scratch.clear();
            scratch.extend(self.rows[r].iter().map(|e| (e.col, e.val)));
            scratch.sort_unstable_by_key(|&(c, _)| c);

            let mut h = 0x517c_c1b7_2722_0a95u64;
            for &(c, _) in &scratch {
                h = mix64(h ^ (c as u64));
            }
            let key = (scratch.len(), h);

            let bucket = buckets.entry(key).or_default();
            let mut merged = false;
            for (rep_r, rep_entries) in bucket.iter() {
                if !self.row_active[*rep_r] {
                    continue;
                }
                if let Some(ratio) = parallel_ratio(rep_entries, &scratch) {
                    // Row r == ratio * Row rep_r.
                    let lhs_r = self.row_lhs[r];
                    let rhs_r = self.row_rhs[r];
                    let (lo_from_r, hi_from_r) = if ratio > 0.0 {
                        (
                            if lhs_r.is_finite() {
                                lhs_r / ratio
                            } else {
                                f64::NEG_INFINITY
                            },
                            if rhs_r.is_finite() {
                                rhs_r / ratio
                            } else {
                                f64::INFINITY
                            },
                        )
                    } else {
                        (
                            if rhs_r.is_finite() {
                                rhs_r / ratio
                            } else {
                                f64::NEG_INFINITY
                            },
                            if lhs_r.is_finite() {
                                lhs_r / ratio
                            } else {
                                f64::INFINITY
                            },
                        )
                    };

                    let new_lo = self.row_lhs[*rep_r].max(lo_from_r);
                    let new_hi = self.row_rhs[*rep_r].min(hi_from_r);
                    if new_lo > new_hi + feas {
                        return Err(PresolveStatus::Infeasible);
                    }
                    if new_lo > new_hi {
                        let mid = 0.5 * (new_lo + new_hi);
                        self.row_lhs[*rep_r] = mid;
                        self.row_rhs[*rep_r] = mid;
                    } else {
                        self.row_lhs[*rep_r] = new_lo;
                        self.row_rhs[*rep_r] = new_hi;
                    }
                    self.remove_row(r);
                    self.stats.parallel_rows_removed += 1;
                    changed = true;
                    merged = true;
                    break;
                }
            }
            if !merged && bucket.len() < 16 {
                bucket.push((r, scratch.clone()));
            }
        }

        Ok(changed)
    }

    /// Pass 8b: Parallel column detection.
    ///
    /// - Continuous parallel columns with proportional objectives (`c_elim == ratio * c_keep`)
    ///   are merged via `UndoOp::MergedParallelCols` (`x_merged = x_keep + ratio * x_elim`).
    /// - Continuous or integral parallel columns where an unbounded column strictly dominates
    ///   a parallel partner in objective fix the dominated column via `UndoOp::FixedVar`.
    pub fn pass_parallel_cols(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_parallel_cols {
            return Ok(false);
        }
        let mut changed = false;
        let sense_sign = self.sense.sign();

        // Bucket by (var_type_u8, col_nnz, support_hash).
        let mut buckets: HashMap<(u8, usize, u64), Vec<(usize, Vec<(u32, f64)>)>> = HashMap::new();
        let mut scratch: Vec<(u32, f64)> = Vec::new();

        for j in 0..self.n_cols() {
            if !self.col_active[j] || self.cols[j].is_empty() {
                continue;
            }
            scratch.clear();
            scratch.extend(self.cols[j].iter().map(|e| (e.row, e.val)));
            scratch.sort_unstable_by_key(|&(r, _)| r);

            let mut h = 0x94d0_49bb_1331_11ebu64;
            for &(r, _) in &scratch {
                h = mix64(h ^ (r as u64));
            }
            let vt_key = match self.var_type[j] {
                VarType::Continuous => 0u8,
                VarType::Integer | VarType::Binary => 1u8,
            };
            let key = (vt_key, scratch.len(), h);

            let bucket = buckets.entry(key).or_default();
            let mut handled = false;

            for (rep_j_ref, rep_entries) in bucket.iter() {
                let rep_j = *rep_j_ref;
                if !self.col_active[rep_j] {
                    continue;
                }
                let Some(ratio) = parallel_ratio(rep_entries, &scratch) else {
                    continue;
                };
                if ratio.abs() < 1e-6 || ratio.abs() > 1e6 {
                    continue;
                }

                // Check objective proportionality: obj[j] == ratio * obj[rep_j].
                let c_keep = self.obj[rep_j];
                let c_elim = self.obj[j];
                let c_diff = (c_elim - ratio * c_keep).abs();
                let c_tol = 1e-11 * (c_elim.abs() + (ratio * c_keep).abs() + 1.0);

                if vt_key == 0 && c_diff <= c_tol {
                    // Exact continuous parallel column merge:
                    // x_merged = x_keep + ratio * x_elim, stored in col rep_j.
                    let l_k = self.lower[rep_j];
                    let u_k = self.upper[rep_j];
                    let l_e = self.lower[j];
                    let u_e = self.upper[j];

                    let (new_lo, new_hi) = if ratio > 0.0 {
                        (
                            add_bounds(l_k, scale_bound(l_e, ratio)),
                            add_bounds(u_k, scale_bound(u_e, ratio)),
                        )
                    } else {
                        (
                            add_bounds(l_k, scale_bound(u_e, ratio)),
                            add_bounds(u_k, scale_bound(l_e, ratio)),
                        )
                    };

                    if (new_lo.is_finite() && new_lo.abs() > self.config.max_finite_bound)
                        || (new_hi.is_finite() && new_hi.abs() > self.config.max_finite_bound)
                    {
                        continue;
                    }

                    self.lower[rep_j] = new_lo;
                    self.upper[rep_j] = new_hi;
                    self.remove_col(j);
                    self.undo.push(UndoOp::MergedParallelCols {
                        col_elim: j as u32,
                        col_keep: rep_j as u32,
                        ratio,
                        lower_elim: l_e,
                        upper_elim: u_e,
                        lower_keep: l_k,
                        upper_keep: u_k,
                    });
                    self.stats.parallel_cols_merged += 1;
                    changed = true;
                    handled = true;
                    break;
                }

                // Parallel column dominance (works for both Continuous and Integer/Binary
                // when `ratio` is integer-compatible for integral vars):
                // If eff_c(j) > ratio * eff_c(rep_j), we want to decrease x_j and increase
                // x_rep_j by ratio * delta (if ratio > 0) or decrease x_rep_j (if ratio < 0).
                let ratio_ok_type = vt_key == 0 || is_near_integer(ratio, 1e-12);
                if ratio_ok_type {
                    let eff_k = sense_sign * c_keep;
                    let eff_e = sense_sign * c_elim;
                    let diff_eff = eff_e - ratio * eff_k;
                    if diff_eff > 1e-10 * (eff_e.abs() + (ratio * eff_k).abs() + 1.0) {
                        // Prefer decreasing x_j to lower[j] while shifting x_keep by +ratio*(x_j - lower[j]).
                        let keep_can_absorb = if ratio > 0.0 {
                            !self.upper[rep_j].is_finite()
                        } else {
                            !self.lower[rep_j].is_finite()
                        };
                        if keep_can_absorb && self.lower[j].is_finite() {
                            let val = self.lower[j];
                            self.fix_col(j, val);
                            self.stats.dual_fixed_vars += 1;
                            changed = true;
                            handled = true;
                            break;
                        }
                    } else if diff_eff < -1e-10 * (eff_e.abs() + (ratio * eff_k).abs() + 1.0) {
                        // Prefer increasing x_j to upper[j] while shifting x_keep by -ratio*(upper[j] - x_j).
                        let keep_can_absorb = if ratio > 0.0 {
                            !self.lower[rep_j].is_finite()
                        } else {
                            !self.upper[rep_j].is_finite()
                        };
                        if keep_can_absorb && self.upper[j].is_finite() {
                            let val = self.upper[j];
                            self.fix_col(j, val);
                            self.stats.dual_fixed_vars += 1;
                            changed = true;
                            handled = true;
                            break;
                        }
                    }
                }
            }

            if !handled && bucket.len() < 16 {
                bucket.push((j, scratch.clone()));
            }
        }

        Ok(changed)
    }

    /// Pass 9: Dominated columns / dual fixing (zero-lock variable fixing).
    pub fn pass_dual_fixing(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_dual_fixing {
            return Ok(false);
        }
        let mut changed = false;
        let sense_sign = self.sense.sign();

        for j in 0..self.n_cols() {
            if !self.col_active[j] || self.cols[j].is_empty() {
                continue;
            }
            let mut up_locks = 0usize;
            let mut down_locks = 0usize;
            for ce in &self.cols[j] {
                let r = ce.row as usize;
                let a = ce.val;
                let has_lhs = self.row_lhs[r].is_finite();
                let has_rhs = self.row_rhs[r].is_finite();
                if a > 0.0 {
                    if has_rhs {
                        up_locks += 1;
                    }
                    if has_lhs {
                        down_locks += 1;
                    }
                } else if a < 0.0 {
                    if has_lhs {
                        up_locks += 1;
                    }
                    if has_rhs {
                        down_locks += 1;
                    }
                }
                if up_locks > 0 && down_locks > 0 {
                    break;
                }
            }

            let eff_c = sense_sign * self.obj[j];
            if down_locks == 0 && eff_c >= -ZERO_TOL {
                if self.lower[j].is_finite() {
                    let val = self.lower[j];
                    self.fix_col(j, val);
                    self.stats.dual_fixed_vars += 1;
                    changed = true;
                } else if eff_c > ZERO_TOL {
                    self.detected_unbounded = true;
                }
            } else if up_locks == 0 && eff_c <= ZERO_TOL {
                if self.upper[j].is_finite() {
                    let val = self.upper[j];
                    self.fix_col(j, val);
                    self.stats.dual_fixed_vars += 1;
                    changed = true;
                } else if eff_c < -ZERO_TOL {
                    self.detected_unbounded = true;
                }
            }
        }

        Ok(changed)
    }

    /// Pass 9b: Merges duplicate binary indicator column singletons bound to the same variable.
    ///
    /// If binary column singletons `y1` and `y2` (with `eff_c(y1) >= 0`, `eff_c(y2) >= 0`) each
    /// appear only in a 2-variable VUB/VLB row enforcing:
    /// - `a1 * (x - lower[x]) <= M1 * y1` and `a2 * (x - lower[x]) <= M2 * y2` (upper indicator), or
    /// - `a1 * (upper[x] - x) <= M1 * y1` and `a2 * (upper[x] - x) <= M2 * y2` (lower indicator),
    /// then in every optimal solution `y1 == y2` (both 0 when `x` sits at its bound, both 1 when
    /// `x` moves strictly away). Merging `y_elim = y_keep` keeps the tighter bound (`min M/a`),
    /// adds `obj[y_elim]` to `obj[y_keep]`, removes the redundant row and column, and records
    /// exact `UndoOp::DoubletonEq`.
    pub fn pass_vub_singleton_merge(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_dual_fixing || !self.config.enable_vub_singleton_merge {
            return Ok(false);
        }
        let mut changed = false;
        let sense_sign = self.sense.sign();
        let min_piv = self.config.min_pivot_abs;

        // Key: (target_col_x, is_upper_indicator) -> list of (y_col, row_r, u_cap, abs_alpha).
        let mut groups: HashMap<(usize, bool), Vec<(usize, usize, f64, f64)>> = HashMap::new();

        for y in 0..self.n_cols() {
            if !self.col_active[y]
                || self.cols[y].len() != 1
                || !self.var_type[y].is_integral()
            {
                continue;
            }
            if (self.lower[y] - 0.0).abs() > 1e-12 || (self.upper[y] - 1.0).abs() > 1e-12 {
                continue;
            }
            let eff_c = sense_sign * self.obj[y];
            if eff_c < 0.0 {
                continue;
            }
            let ce = self.cols[y][0];
            let r = ce.row as usize;
            if !self.row_active[r] || self.rows[r].len() != 2 {
                continue;
            }
            let is_le = self.is_le_only(r);
            let is_ge = self.is_ge_only(r);
            if !is_le && !is_ge {
                continue;
            }

            let e0 = self.rows[r][0];
            let e1 = self.rows[r][1];
            let (x, ax_raw, ay_raw) = if e0.col as usize == y {
                (e1.col as usize, e1.val, e0.val)
            } else {
                (e0.col as usize, e0.val, e1.val)
            };
            if !self.col_active[x] {
                continue;
            }

            // Canonical Le form: alpha * x + beta * y <= gamma.
            let (alpha, beta, gamma) = if is_le {
                (ax_raw, ay_raw, self.row_rhs[r])
            } else {
                (-ax_raw, -ay_raw, -self.row_lhs[r])
            };
            if beta >= -min_piv {
                continue;
            }
            let m_val = -beta;
            if alpha > min_piv {
                let lx = self.lower[x];
                if !lx.is_finite() {
                    continue;
                }
                let expected = alpha * lx;
                if (gamma - expected).abs() > 1e-12 * (gamma.abs() + expected.abs() + 1.0) {
                    continue;
                }
                let u_cap = m_val / alpha;
                if u_cap.is_finite() && u_cap > 0.0 {
                    groups
                        .entry((x, true))
                        .or_default()
                        .push((y, r, u_cap, alpha));
                }
            } else if alpha < -min_piv {
                let ux = self.upper[x];
                if !ux.is_finite() {
                    continue;
                }
                let expected = alpha * ux;
                if (gamma - expected).abs() > 1e-12 * (gamma.abs() + expected.abs() + 1.0) {
                    continue;
                }
                let u_cap = m_val / (-alpha);
                if u_cap.is_finite() && u_cap > 0.0 {
                    groups
                        .entry((x, false))
                        .or_default()
                        .push((y, r, u_cap, -alpha));
                }
            }
        }

        // Process keys in deterministic order.
        let mut keys: Vec<(usize, bool)> = groups.keys().copied().collect();
        keys.sort_unstable();

        for key in keys {
            let list = groups.get_mut(&key).unwrap();
            if list.len() < 2 {
                continue;
            }
            // Sort by tightest U_cap first, then largest |alpha|, then smallest column index.
            list.sort_unstable_by(|a, b| {
                a.2.total_cmp(&b.2)
                    .then_with(|| b.3.total_cmp(&a.3))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let (y_keep, _r_keep, u_keep, alpha_keep) = list[0];
            if !self.col_active[y_keep] {
                continue;
            }

            for &(y_elim, r_elim, u_elim, alpha_elim) in &list[1..] {
                if !self.col_active[y_elim] || !self.row_active[r_elim] {
                    continue;
                }
                // Guard row scaling ratio so feasible tolerance on r_keep implies r_elim cleanly.
                if u_keep > u_elim + 1e-12 * u_elim.max(1.0) || alpha_elim > 10.0 * alpha_keep {
                    continue;
                }
                self.obj[y_keep] += self.obj[y_elim];
                self.remove_row(r_elim);
                self.remove_col(y_elim);
                self.undo.push(UndoOp::DoubletonEq {
                    col_elim: y_elim as u32,
                    col_keep: y_keep as u32,
                    scale: 1.0,
                    shift: 0.0,
                });
                self.stats.vub_singletons_merged += 1;
                changed = true;
            }
        }

        Ok(changed)
    }

    /// Pass 9c: Dual-implied equality forcing on single-lock one-sided inequalities.
    ///
    /// If a variable `x_j` in a one-sided row `r` (`Le` or `Ge`) has:
    /// 1. Only ONE lock in the direction that tightens row `r` (at row `r` itself),
    /// 2. Non-worsening objective in that direction (`eff_c <= 0` for increasing, `>= 0` for decreasing),
    /// 3. Variable bound in that direction implied by row `r` (or infinite), and
    /// 4. Exact integrality preservation if `x_j` is integral (all other vars in `r` integral with
    ///    exact integer ratios `a_{r,k} / a_{r,j}` and `rhs / a_{r,j}`),
    /// then any feasible solution can be shifted along `x_j` until row `r` holds at equality
    /// without worsening the objective or violating any other row. Converting `r` to `Eq` preserves
    /// feasibility and optimal value while unlocking `pass_doubleton_eq` and `sparsify`.
    pub fn pass_dual_implied_eq(&mut self) -> Result<bool, PresolveStatus> {
        if !self.config.enable_dual_fixing || !self.config.enable_dual_implied_eq {
            return Ok(false);
        }
        let mut changed = false;
        let sense_sign = self.sense.sign();
        let min_piv = self.config.min_pivot_abs;

        for r in 0..self.n_rows() {
            if !self.row_active[r] {
                continue;
            }
            let r_len = self.rows[r].len();
            if r_len < 2 || r_len > 16 {
                continue;
            }
            let is_le = self.is_le_only(r);
            let is_ge = self.is_ge_only(r);
            if !is_le && !is_ge {
                continue;
            }

            let act = self.compute_row_activity(r);
            let err_scale = ((r_len as f64) * 8.0 * f64::EPSILON).max(1e-14);
            let bound_val = if is_le {
                self.row_rhs[r]
            } else {
                self.row_lhs[r]
            };

            let mut make_eq = false;

            for rpos in 0..r_len {
                let e = self.rows[r][rpos];
                let j = e.col as usize;
                let a = e.val;
                if !self.col_active[j] || a.abs() < min_piv {
                    continue;
                }
                let is_int_j = self.var_type[j].is_integral();
                // For rows of length > 2, restrict to integral variables (e.g. cliques / set packing).
                if r_len > 2 && !is_int_j {
                    continue;
                }
                // Degree-1 continuous columns are handled directly by pass_col_singletons.
                if self.cols[j].len() < 2 {
                    continue;
                }

                // Determine whether tightening row r requires increasing or decreasing x_j.
                // Le (a*x_j + S <= rhs): a > 0 => increase x_j (need up_locks == 1, eff_c <= 0);
                //                        a < 0 => decrease x_j (need down_locks == 1, eff_c >= 0).
                // Ge (a*x_j + S >= lhs): a > 0 => decrease x_j (need down_locks == 1, eff_c >= 0);
                //                        a < 0 => increase x_j (need up_locks == 1, eff_c <= 0).
                let need_increase = (is_le && a > 0.0) || (is_ge && a < 0.0);
                let eff_c = sense_sign * self.obj[j];
                if need_increase {
                    if eff_c > 0.0 {
                        continue;
                    }
                } else if eff_c < 0.0 {
                    continue;
                }

                // Count locks in the tightening direction dynamically from current row bounds.
                let mut dir_locks = 0usize;
                for ce in &self.cols[j] {
                    let rc = ce.row as usize;
                    if !self.row_active[rc] {
                        continue;
                    }
                    let ac = ce.val;
                    let locks_here = if need_increase {
                        (ac > 0.0 && self.row_rhs[rc].is_finite())
                            || (ac < 0.0 && self.row_lhs[rc].is_finite())
                    } else {
                        (ac > 0.0 && self.row_lhs[rc].is_finite())
                            || (ac < 0.0 && self.row_rhs[rc].is_finite())
                    };
                    if locks_here {
                        dir_locks += 1;
                        if dir_locks > 1 {
                            break;
                        }
                    }
                }
                if dir_locks != 1 {
                    continue;
                }

                // If x_j is integral, verify shifted value (bound_val - S) / a is always integral.
                if is_int_j {
                    let b_rat = bound_val / a;
                    if !is_near_integer(b_rat, 1e-12)
                        || a.mul_add(-b_rat.round(), bound_val).abs() > 1e-12 * a.abs().max(1.0)
                    {
                        continue;
                    }
                    let mut int_ok = true;
                    for re in &self.rows[r] {
                        let k = re.col as usize;
                        if k == j {
                            continue;
                        }
                        if !self.var_type[k].is_integral() {
                            int_ok = false;
                            break;
                        }
                        let rat = re.val / a;
                        if !is_near_integer(rat, 1e-12) {
                            int_ok = false;
                            break;
                        }
                        let resid = a.mul_add(-rat.round(), re.val);
                        let unb_k = !self.lower[k].is_finite() || !self.upper[k].is_finite();
                        if (unb_k && resid != 0.0)
                            || (!unb_k && resid.abs() > 1e-12 * a.abs().max(1.0))
                        {
                            int_ok = false;
                            break;
                        }
                    }
                    if !int_ok {
                        continue;
                    }
                }

                // Verify shifted x_j' respects upper[j] (if increasing) or lower[j] (if decreasing).
                let lo_j = self.lower[j];
                let hi_j = self.upper[j];
                let bound_ok = if need_increase {
                    if !hi_j.is_finite() {
                        true
                    } else if is_le {
                        // a > 0, x_j' = (rhs - S)/a <= (rhs - other_min + err)/a <= hi_j
                        let (om, om_abs) = if act.min_inf_count == 0 {
                            let t = a * lo_j;
                            (Some(act.min_finite - t), act.min_abs_sum - t.abs())
                        } else if act.min_inf_count == 1 && !lo_j.is_finite() {
                            (Some(act.min_finite), act.min_abs_sum)
                        } else {
                            (None, 0.0)
                        };
                        om.map_or(false, |v| {
                            let err = err_scale * (om_abs.max(0.0) + bound_val.abs());
                            let numer = bound_val - v;
                            err / a.abs() <= 1e-10
                                && om_abs <= 1e10 * numer.abs().max(1.0)
                                && (numer + err) / a <= hi_j + 1e-12
                        })
                    } else {
                        // Ge, a < 0, x_j' = (lhs - S)/a <= (lhs - other_max - err)/a <= hi_j
                        let (om, om_abs) = if act.max_inf_count == 0 {
                            let t = a * lo_j;
                            (Some(act.max_finite - t), act.max_abs_sum - t.abs())
                        } else if act.max_inf_count == 1 && !lo_j.is_finite() {
                            (Some(act.max_finite), act.max_abs_sum)
                        } else {
                            (None, 0.0)
                        };
                        om.map_or(false, |v| {
                            let err = err_scale * (om_abs.max(0.0) + bound_val.abs());
                            let numer = bound_val - v;
                            err / a.abs() <= 1e-10
                                && om_abs <= 1e10 * numer.abs().max(1.0)
                                && (numer - err) / a <= hi_j + 1e-12
                        })
                    }
                } else if !lo_j.is_finite() {
                    true
                } else if is_le {
                    // Le, a < 0, x_j' = (rhs - S)/a >= (rhs - other_min + err)/a >= lo_j
                    let (om, om_abs) = if act.min_inf_count == 0 {
                        let t = a * hi_j;
                        (Some(act.min_finite - t), act.min_abs_sum - t.abs())
                    } else if act.min_inf_count == 1 && !hi_j.is_finite() {
                        (Some(act.min_finite), act.min_abs_sum)
                    } else {
                        (None, 0.0)
                    };
                    om.map_or(false, |v| {
                        let err = err_scale * (om_abs.max(0.0) + bound_val.abs());
                        let numer = bound_val - v;
                        err / a.abs() <= 1e-10
                            && om_abs <= 1e10 * numer.abs().max(1.0)
                            && (numer + err) / a >= lo_j - 1e-12
                    })
                } else {
                    // Ge, a > 0, x_j' = (lhs - S)/a >= (lhs - other_max - err)/a >= lo_j
                    let (om, om_abs) = if act.max_inf_count == 0 {
                        let t = a * hi_j;
                        (Some(act.max_finite - t), act.max_abs_sum - t.abs())
                    } else if act.max_inf_count == 1 && !hi_j.is_finite() {
                        (Some(act.max_finite), act.max_abs_sum)
                    } else {
                        (None, 0.0)
                    };
                    om.map_or(false, |v| {
                        let err = err_scale * (om_abs.max(0.0) + bound_val.abs());
                        let numer = bound_val - v;
                        err / a.abs() <= 1e-10
                            && om_abs <= 1e10 * numer.abs().max(1.0)
                            && (numer - err) / a >= lo_j - 1e-12
                    })
                };

                if bound_ok {
                    make_eq = true;
                    break;
                }
            }

            if make_eq {
                if is_le {
                    self.row_lhs[r] = self.row_rhs[r];
                } else {
                    self.row_rhs[r] = self.row_lhs[r];
                }
                self.stats.dual_implied_eqs += 1;
                changed = true;
            }
        }

        Ok(changed)
    }

    /// Re-verifies whether any surviving active column still exhibits an unbounded zero-lock
    /// or empty-column ray after all primal reductions have converged.
    pub fn has_active_unbounded_ray(&self) -> bool {
        let sense_sign = self.sense.sign();
        for j in 0..self.n_cols() {
            if !self.col_active[j] {
                continue;
            }
            let eff_c = sense_sign * self.obj[j];
            if eff_c.abs() <= ZERO_TOL {
                continue;
            }
            let mut up_locks = 0usize;
            let mut down_locks = 0usize;
            for ce in &self.cols[j] {
                let r = ce.row as usize;
                let a = ce.val;
                if a > 0.0 {
                    if self.row_rhs[r].is_finite() {
                        up_locks += 1;
                    }
                    if self.row_lhs[r].is_finite() {
                        down_locks += 1;
                    }
                } else if a < 0.0 {
                    if self.row_lhs[r].is_finite() {
                        up_locks += 1;
                    }
                    if self.row_rhs[r].is_finite() {
                        down_locks += 1;
                    }
                }
            }
            if down_locks == 0 && eff_c > ZERO_TOL && !self.lower[j].is_finite() {
                return true;
            }
            if up_locks == 0 && eff_c < -ZERO_TOL && !self.upper[j].is_finite() {
                return true;
            }
        }
        false
    }
}

/// Checks if two sorted sparse vectors `a` and `b` have identical index support and
/// `b[k] == ratio * a[k]` for all `k` within strict relative tolerance `1e-11`.
fn parallel_ratio(a: &[(u32, f64)], b: &[(u32, f64)]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut best_k = 0usize;
    let mut best_abs = 0.0f64;
    for k in 0..a.len() {
        if a[k].0 != b[k].0 {
            return None;
        }
        let abs_v = a[k].1.abs();
        if abs_v > best_abs {
            best_abs = abs_v;
            best_k = k;
        }
    }
    if best_abs <= ZERO_TOL {
        return None;
    }
    let ratio = b[best_k].1 / a[best_k].1;
    if !ratio.is_finite() || ratio.abs() <= ZERO_TOL {
        return None;
    }
    for k in 0..a.len() {
        let diff = (b[k].1 - ratio * a[k].1).abs();
        let tol = 1e-11 * (b[k].1.abs() + (ratio * a[k].1).abs() + 1.0);
        if diff > tol {
            return None;
        }
    }
    Some(ratio)
}
