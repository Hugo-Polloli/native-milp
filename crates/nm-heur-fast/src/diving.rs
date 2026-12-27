use std::collections::VecDeque;

use nm_core::{CsrMatrix, LpStatus, MipProblem, Tolerances};

use crate::rounding::{simple_rounding, RoundingConfig};
use crate::verify::{
    effective_var_bounds, is_better_obj, polish_and_verify, CsrView, VarLocks,
};
use crate::{HeuristicKind, HeuristicResult, HeuristicStats, LpOracle, LpOracleRequest};

/// Conflict detected during incremental domain propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropagationError {
    /// A variable domain became empty (`lower > upper + tol`).
    EmptyDomain { col: usize },
    /// A row's minimum activity exceeded its upper bound or maximum activity fell below its lower bound.
    RowInfeasible { row: usize },
}

#[derive(Debug, Clone, Copy)]
struct BoundChange {
    col: u32,
    is_upper: bool,
    old_val: f64,
}

/// Fast incremental domain propagator maintaining row min/max activity bounds with an exact
/// trail-based rollback stack.
///
/// Tracks infinite term counts (`min_inf_count`, `max_inf_count`) per row so unbounded
/// variables (`-inf` / `+inf`) are propagated exactly without `0 * inf` NaNs or loss of
/// single-infinity deductions.
#[derive(Debug, Clone)]
pub struct DomainPropagator {
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    row_lo: Vec<f64>,
    row_hi: Vec<f64>,
    min_act: Vec<f64>,
    max_act: Vec<f64>,
    min_inf_count: Vec<u32>,
    max_inf_count: Vec<u32>,
    trail: Vec<BoundChange>,
    queue: VecDeque<u32>,
    in_queue: Vec<bool>,
    tol: Tolerances,
    pub prop_count: u64,
}

#[inline]
fn min_contrib(a: f64, lo: f64, hi: f64) -> f64 {
    if a > 0.0 {
        if lo.is_finite() {
            a * lo
        } else {
            f64::NEG_INFINITY
        }
    } else if hi.is_finite() {
        a * hi
    } else {
        f64::NEG_INFINITY
    }
}

#[inline]
fn max_contrib(a: f64, lo: f64, hi: f64) -> f64 {
    if a > 0.0 {
        if hi.is_finite() {
            a * hi
        } else {
            f64::INFINITY
        }
    } else if lo.is_finite() {
        a * lo
    } else {
        f64::INFINITY
    }
}

impl DomainPropagator {
    /// Initializes a propagator from `mip`'s effective variable bounds and row bounds.
    ///
    /// Returns `Err(PropagationError)` if any initial domain is already empty.
    pub fn new(mip: &MipProblem, tol: Tolerances) -> Result<Self, PropagationError> {
        let n = mip.n_cols();
        let m = mip.n_rows();

        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        for j in 0..n {
            let (lo, hi) = effective_var_bounds(mip, j, &tol);
            if lo > hi + tol.feas {
                return Err(PropagationError::EmptyDomain { col: j });
            }
            lower.push(lo);
            upper.push(hi);
        }

        let (row_lo, row_hi) = mip.lp.all_row_bounds();
        let mut min_act = vec![0.0f64; m];
        let mut max_act = vec![0.0f64; m];
        let mut min_inf_count = vec![0u32; m];
        let mut max_inf_count = vec![0u32; m];

        for j in 0..n {
            let lo = lower[j];
            let hi = upper[j];
            let (rows, vals) = mip.lp.csc.col(j);
            for (&r, &a) in rows.iter().zip(vals.iter()) {
                if a == 0.0 {
                    continue;
                }
                let ri = r as usize;
                let mc = min_contrib(a, lo, hi);
                if mc.is_finite() {
                    min_act[ri] += mc;
                } else {
                    min_inf_count[ri] += 1;
                }
                let xc = max_contrib(a, lo, hi);
                if xc.is_finite() {
                    max_act[ri] += xc;
                } else {
                    max_inf_count[ri] += 1;
                }
            }
        }

        let mut queue = VecDeque::with_capacity(m);
        let mut in_queue = vec![false; m];
        for i in 0..m {
            queue.push_back(i as u32);
            in_queue[i] = true;
        }

        Ok(Self {
            lower,
            upper,
            row_lo,
            row_hi,
            min_act,
            max_act,
            min_inf_count,
            max_inf_count,
            trail: Vec::new(),
            queue,
            in_queue,
            tol,
            prop_count: 0,
        })
    }

    /// Returns a rollback checkpoint token representing the current trail depth.
    #[inline]
    pub fn checkpoint(&self) -> usize {
        self.trail.len()
    }

    /// Recomputes exact row activity bounds for a single row (catastrophic cancellation guard).
    fn recompute_row(&mut self, csr: &CsrMatrix, row: usize) {
        let (cols, vals) = csr.row(row);
        let mut mn = 0.0f64;
        let mut mx = 0.0f64;
        let mut mn_inf = 0u32;
        let mut mx_inf = 0u32;
        for (&c, &a) in cols.iter().zip(vals.iter()) {
            if a == 0.0 {
                continue;
            }
            let j = c as usize;
            let mc = min_contrib(a, self.lower[j], self.upper[j]);
            if mc.is_finite() {
                mn += mc;
            } else {
                mn_inf += 1;
            }
            let xc = max_contrib(a, self.lower[j], self.upper[j]);
            if xc.is_finite() {
                mx += xc;
            } else {
                mx_inf += 1;
            }
        }
        self.min_act[row] = mn;
        self.max_act[row] = mx;
        self.min_inf_count[row] = mn_inf;
        self.max_inf_count[row] = mx_inf;
    }

    /// Incrementally updates incident row min/max activities when column `col`'s bounds change
    /// from `(old_lo, old_hi)` to `(new_lo, new_hi)`.
    fn update_activities(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        col: usize,
        old_lo: f64,
        old_hi: f64,
        new_lo: f64,
        new_hi: f64,
        enqueue: bool,
    ) {
        let (rows, vals) = mip.lp.csc.col(col);
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            if a == 0.0 {
                continue;
            }
            let ri = r as usize;
            let mut need_recompute = false;

            let old_min = min_contrib(a, old_lo, old_hi);
            let new_min = min_contrib(a, new_lo, new_hi);
            match (old_min.is_finite(), new_min.is_finite()) {
                (true, true) => {
                    self.min_act[ri] += new_min - old_min;
                    if (old_min.abs() + new_min.abs()) > 1e6 * (self.min_act[ri].abs() + 1.0) {
                        need_recompute = true;
                    }
                }
                (false, true) => {
                    self.min_inf_count[ri] -= 1;
                    self.min_act[ri] += new_min;
                }
                (true, false) => {
                    self.min_inf_count[ri] += 1;
                    self.min_act[ri] -= old_min;
                }
                (false, false) => {}
            }

            let old_max = max_contrib(a, old_lo, old_hi);
            let new_max = max_contrib(a, new_lo, new_hi);
            match (old_max.is_finite(), new_max.is_finite()) {
                (true, true) => {
                    self.max_act[ri] += new_max - old_max;
                    if (old_max.abs() + new_max.abs()) > 1e6 * (self.max_act[ri].abs() + 1.0) {
                        need_recompute = true;
                    }
                }
                (false, true) => {
                    self.max_inf_count[ri] -= 1;
                    self.max_act[ri] += new_max;
                }
                (true, false) => {
                    self.max_inf_count[ri] += 1;
                    self.max_act[ri] -= old_max;
                }
                (false, false) => {}
            }

            if need_recompute {
                self.recompute_row(csr, ri);
            }

            if enqueue && !self.in_queue[ri] {
                self.in_queue[ri] = true;
                self.queue.push_back(r);
            }
        }
    }

    /// Rolls back all bound tightenings recorded after `checkpoint` and clears the pending queue.
    pub fn rollback(&mut self, mip: &MipProblem, csr: &CsrMatrix, checkpoint: usize) {
        while self.trail.len() > checkpoint {
            let ch = self.trail.pop().expect("trail len > checkpoint");
            let col = ch.col as usize;
            let old_lo = self.lower[col];
            let old_hi = self.upper[col];
            if ch.is_upper {
                self.upper[col] = ch.old_val;
            } else {
                self.lower[col] = ch.old_val;
            }
            let new_lo = self.lower[col];
            let new_hi = self.upper[col];
            self.update_activities(mip, csr, col, old_lo, old_hi, new_lo, new_hi, false);
        }
        while let Some(r) = self.queue.pop_front() {
            self.in_queue[r as usize] = false;
        }
    }

    /// Tightens `lower[col] >= val` (rounding up for integral variables).
    /// Returns `Ok(true)` if the bound actually tightened, `Ok(false)` if unchanged.
    pub fn tighten_lower(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        col: usize,
        val: f64,
    ) -> Result<bool, PropagationError> {
        if !val.is_finite() {
            return Ok(false);
        }
        let mut new_lo = val;
        if mip.var_types[col].is_integral() {
            new_lo = (new_lo - self.tol.int).ceil();
        }
        let old_lo = self.lower[col];
        let old_hi = self.upper[col];

        if new_lo > old_hi + self.tol.feas {
            return Err(PropagationError::EmptyDomain { col });
        }
        if new_lo > old_hi {
            new_lo = old_hi;
        }

        let min_step = if mip.var_types[col].is_integral() {
            0.5
        } else {
            1e-9 + 1e-7 * old_lo.abs()
        };
        if old_lo.is_finite() && new_lo <= old_lo + min_step {
            return Ok(false);
        }

        self.trail.push(BoundChange {
            col: col as u32,
            is_upper: false,
            old_val: old_lo,
        });
        self.lower[col] = new_lo;
        self.update_activities(mip, csr, col, old_lo, old_hi, new_lo, old_hi, true);
        Ok(true)
    }

    /// Tightens `upper[col] <= val` (rounding down for integral variables).
    /// Returns `Ok(true)` if the bound actually tightened, `Ok(false)` if unchanged.
    pub fn tighten_upper(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        col: usize,
        val: f64,
    ) -> Result<bool, PropagationError> {
        if !val.is_finite() {
            return Ok(false);
        }
        let mut new_hi = val;
        if mip.var_types[col].is_integral() {
            new_hi = (new_hi + self.tol.int).floor();
        }
        let old_lo = self.lower[col];
        let old_hi = self.upper[col];

        if new_hi < old_lo - self.tol.feas {
            return Err(PropagationError::EmptyDomain { col });
        }
        if new_hi < old_lo {
            new_hi = old_lo;
        }

        let min_step = if mip.var_types[col].is_integral() {
            0.5
        } else {
            1e-9 + 1e-7 * old_hi.abs()
        };
        if old_hi.is_finite() && new_hi >= old_hi - min_step {
            return Ok(false);
        }

        self.trail.push(BoundChange {
            col: col as u32,
            is_upper: true,
            old_val: old_hi,
        });
        self.upper[col] = new_hi;
        self.update_activities(mip, csr, col, old_lo, old_hi, old_lo, new_hi, true);
        Ok(true)
    }

    /// Fixes `lower[col] = upper[col] = val`.
    pub fn fix_var(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        col: usize,
        val: f64,
    ) -> Result<(), PropagationError> {
        self.tighten_lower(mip, csr, col, val)?;
        self.tighten_upper(mip, csr, col, val)?;
        Ok(())
    }

    /// Runs iterative row-activity bound propagation until fixpoint, conflict, or `max_row_pops`.
    pub fn propagate(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        max_row_pops: usize,
    ) -> Result<usize, PropagationError> {
        let mut tightened_total = 0usize;
        let mut pops = 0usize;

        while let Some(r_u32) = self.queue.pop_front() {
            let ri = r_u32 as usize;
            self.in_queue[ri] = false;
            pops += 1;
            if pops > max_row_pops {
                // Drain queue flags cleanly so future calls start fresh.
                while let Some(q) = self.queue.pop_front() {
                    self.in_queue[q as usize] = false;
                }
                break;
            }

            let rlo = self.row_lo[ri];
            let rhi = self.row_hi[ri];

            // Row infeasibility check.
            if self.min_inf_count[ri] == 0 && rhi.is_finite() && self.min_act[ri] > rhi + self.tol.feas
            {
                return Err(PropagationError::RowInfeasible { row: ri });
            }
            if self.max_inf_count[ri] == 0 && rlo.is_finite() && self.max_act[ri] < rlo - self.tol.feas
            {
                return Err(PropagationError::RowInfeasible { row: ri });
            }

            let can_prop_hi = rhi.is_finite() && self.min_inf_count[ri] <= 1;
            let can_prop_lo = rlo.is_finite() && self.max_inf_count[ri] <= 1;
            if !can_prop_hi && !can_prop_lo {
                continue;
            }

            let (cols, vals) = csr.row(ri);
            for k in 0..cols.len() {
                let j = cols[k] as usize;
                let a = vals[k];
                if a.abs() <= self.tol.zero {
                    continue;
                }

                // Propagate from row upper bound `rhi` using `min_act`.
                if rhi.is_finite() && self.min_inf_count[ri] <= 1 {
                    let mc = min_contrib(a, self.lower[j], self.upper[j]);
                    let res_min = if self.min_inf_count[ri] == 0 {
                        Some(self.min_act[ri] - mc)
                    } else if !mc.is_finite() {
                        Some(self.min_act[ri])
                    } else {
                        None
                    };
                    if let Some(rm) = res_min {
                        let bound = (rhi - rm) / a;
                        if bound.is_finite() {
                            let changed = if a > 0.0 {
                                self.tighten_upper(mip, csr, j, bound)?
                            } else {
                                self.tighten_lower(mip, csr, j, bound)?
                            };
                            if changed {
                                tightened_total += 1;
                                self.prop_count += 1;
                            }
                        }
                    }
                }

                // Propagate from row lower bound `rlo` using `max_act`.
                if rlo.is_finite() && self.max_inf_count[ri] <= 1 {
                    let xc = max_contrib(a, self.lower[j], self.upper[j]);
                    let res_max = if self.max_inf_count[ri] == 0 {
                        Some(self.max_act[ri] - xc)
                    } else if !xc.is_finite() {
                        Some(self.max_act[ri])
                    } else {
                        None
                    };
                    if let Some(rx) = res_max {
                        let bound = (rlo - rx) / a;
                        if bound.is_finite() {
                            let changed = if a > 0.0 {
                                self.tighten_lower(mip, csr, j, bound)?
                            } else {
                                self.tighten_upper(mip, csr, j, bound)?
                            };
                            if changed {
                                tightened_total += 1;
                                self.prop_count += 1;
                            }
                        }
                    }
                }
            }
        }

        Ok(tightened_total)
    }

    /// Current minimum activity of row `row` (or `-inf` if any variable contributes `-inf`).
    #[inline]
    pub fn row_min_activity(&self, row: usize) -> f64 {
        if self.min_inf_count[row] > 0 {
            f64::NEG_INFINITY
        } else {
            self.min_act[row]
        }
    }

    /// Current maximum activity of row `row` (or `+inf` if any variable contributes `+inf`).
    #[inline]
    pub fn row_max_activity(&self, row: usize) -> f64 {
        if self.max_inf_count[row] > 0 {
            f64::INFINITY
        } else {
            self.max_act[row]
        }
    }
}

/// Variable selection and rounding rule for propagation-guided diving.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DiveStrategy {
    /// Round the fractional variable closest to an integer.
    Fractional,
    /// Round fractional variables with fewest constraint locks in the chosen direction.
    Coefficient,
    /// Round fractional variables toward a known feasible incumbent.
    Guided,
    /// Round based on objective cost / pseudocost estimates (favoring low degradation).
    Objective,
    /// Round the first fractional variable whose ray from root LP hits an integer hyperplane.
    Linesearch,
}

/// Optional per-column branching pseudocosts `(down_cost, up_cost)` for `DiveStrategy::Objective`.
#[derive(Debug, Clone)]
pub struct PseudocostInfo {
    /// Estimated objective degradation per unit downward move for column `j`.
    pub down: Vec<f64>,
    /// Estimated objective degradation per unit upward move for column `j`.
    pub up: Vec<f64>,
}

/// Configuration for propagation-guided diving heuristics.
#[derive(Debug, Clone)]
pub struct DivingConfig {
    pub strategy: DiveStrategy,
    /// Number of bound fixings between LP re-solves (`k >= 1`).
    pub lp_solve_freq: usize,
    /// Maximum backtracks allowed upon propagation or LP infeasibility.
    pub max_backtracks: usize,
    /// Maximum branching depth (decisions pushed on the dive stack).
    pub max_depth: usize,
    /// Maximum number of LP oracle calls per dive.
    pub max_lp_solves: usize,
    /// Per-call LP iteration limit.
    pub lp_iter_limit: u64,
    /// Total LP iteration budget across the entire dive.
    pub total_lp_iter_limit: u64,
    /// Maximum row pops per propagation call.
    pub max_prop_pops: usize,
    /// Optional objective cutoff (in original problem sense): abort branches worse than cutoff.
    pub cutoff_obj: Option<f64>,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for DivingConfig {
    fn default() -> Self {
        Self {
            strategy: DiveStrategy::Fractional,
            lp_solve_freq: 2,
            max_backtracks: 8,
            max_depth: 256,
            max_lp_solves: 64,
            lp_iter_limit: 2_000,
            total_lp_iter_limit: 20_000,
            max_prop_pops: 4_096,
            cutoff_obj: None,
            tol: Tolerances::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct DiveDecision {
    col: usize,
    checkpoint: usize,
    /// Alternative bound to apply on backtrack: `(is_lower, val)`.
    alt_is_lower: bool,
    alt_val: f64,
    tried_alt: bool,
}

/// Selects the next fractional integer variable and branching direction `(col, round_up)`
/// according to `strategy`.
fn select_dive_candidate(
    mip: &MipProblem,
    x_lp: &[f64],
    prop: &DomainPropagator,
    locks: &VarLocks,
    strategy: DiveStrategy,
    incumbent: Option<&[f64]>,
    x_root: Option<&[f64]>,
    pseudocosts: Option<&PseudocostInfo>,
    already_branched: &[bool],
    tol: &Tolerances,
) -> Option<(usize, bool)> {
    let n = mip.n_cols();
    let sense_sign = mip.lp.sense.sign();
    let mut best: Option<(f64, usize, bool)> = None; // lower score is better

    for j in 0..n {
        if !mip.var_types[j].is_integral() || already_branched[j] {
            continue;
        }
        // Skip already-fixed variables.
        if prop.upper[j] - prop.lower[j] <= tol.int {
            continue;
        }
        let val = x_lp[j].clamp(prop.lower[j], prop.upper[j]);
        if tol.is_integer(val) {
            continue;
        }
        let floor_v = val.floor();
        let ceil_v = val.ceil();
        let f_down = val - floor_v;
        let f_up = ceil_v - val;

        let (score, round_up) = match strategy {
            DiveStrategy::Fractional => {
                if f_up < f_down {
                    (f_up, true)
                } else if f_down < f_up {
                    (f_down, false)
                } else {
                    // Tie-break by objective direction.
                    (f_down, sense_sign * mip.lp.obj[j] < 0.0)
                }
            }
            DiveStrategy::Coefficient => {
                let up_l = locks.up[j] as f64;
                let down_l = locks.down[j] as f64;
                let s_up = up_l + 0.5 * f_up;
                let s_down = down_l + 0.5 * f_down;
                if s_up < s_down {
                    (s_up, true)
                } else {
                    (s_down, false)
                }
            }
            DiveStrategy::Guided => {
                if let Some(inc) = incumbent {
                    let target = inc[j];
                    let round_up = if (target - val).abs() > tol.int {
                        target > val
                    } else {
                        f_up < f_down
                    };
                    let dist = (target - val).abs();
                    (dist, round_up)
                } else {
                    // Fallback to fractional when no incumbent is available.
                    if f_up < f_down {
                        (f_up, true)
                    } else {
                        (f_down, false)
                    }
                }
            }
            DiveStrategy::Objective => {
                let c_min = sense_sign * mip.lp.obj[j];
                let (deg_down, deg_up) = if let Some(pc) = pseudocosts {
                    let pd = pc.down.get(j).copied().unwrap_or(1.0).max(0.0);
                    let pu = pc.up.get(j).copied().unwrap_or(1.0).max(0.0);
                    (pd * f_down, pu * f_up)
                } else {
                    let d_down = (-c_min).max(0.0) * f_down + 1e-3 * f_down;
                    let d_up = c_min.max(0.0) * f_up + 1e-3 * f_up;
                    (d_down, d_up)
                };
                if deg_up < deg_down {
                    (deg_up / (deg_down + 1e-6), true)
                } else {
                    (deg_down / (deg_up + 1e-6), false)
                }
            }
            DiveStrategy::Linesearch => {
                if let Some(root) = x_root {
                    let dir = val - root[j];
                    if dir.abs() > 1e-6 {
                        let round_up = dir > 0.0;
                        let step = if round_up {
                            f_up / dir
                        } else {
                            f_down / (-dir)
                        };
                        (step, round_up)
                    } else if let Some(inc) = incumbent {
                        let dir_inc = inc[j] - val;
                        if dir_inc.abs() > 1e-6 {
                            let round_up = dir_inc > 0.0;
                            let step = if round_up {
                                f_up / dir_inc
                            } else {
                                f_down / (-dir_inc)
                            };
                            (100.0 + step, round_up)
                        } else {
                            (1000.0 + f_down.min(f_up), f_up < f_down)
                        }
                    } else {
                        (1000.0 + f_down.min(f_up), f_up < f_down)
                    }
                } else if let Some(inc) = incumbent {
                    let dir_inc = inc[j] - val;
                    if dir_inc.abs() > 1e-6 {
                        let round_up = dir_inc > 0.0;
                        let step = if round_up {
                            f_up / dir_inc
                        } else {
                            f_down / (-dir_inc)
                        };
                        (step, round_up)
                    } else {
                        (1000.0 + f_down.min(f_up), f_up < f_down)
                    }
                } else {
                    (f_down.min(f_up), f_up < f_down)
                }
            }
        };

        let better = match best {
            None => true,
            Some((bs, bj, _)) => score < bs - 1e-12 || ((score - bs).abs() <= 1e-12 && j < bj),
        };
        if better {
            best = Some((score, j, round_up));
        }
    }

    best.map(|(_, j, ru)| (j, ru))
}

/// Runs a propagation-guided diving heuristic using the specified [`DiveStrategy`] and [`LpOracle`].
///
/// Tightens integer variable bounds in batches of `lp_solve_freq`, incrementally propagates
/// row activity bounds after every fixing, backtracks upon domain conflicts or LP infeasibility
/// (up to `max_backtracks`), and verifies any candidate solution via [`polish_and_verify`].
pub fn run_diving(
    mip: &MipProblem,
    x_lp_init: &[f64],
    incumbent: Option<&[f64]>,
    x_root: Option<&[f64]>,
    pseudocosts: Option<&PseudocostInfo>,
    oracle: &mut dyn LpOracle,
    config: &DivingConfig,
) -> Option<HeuristicResult> {
    let n = mip.n_cols();
    if x_lp_init.len() != n || x_lp_init.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let tol = &config.tol;
    let passes_cutoff = |obj: f64| {
        config
            .cutoff_obj
            .map_or(true, |cut| is_better_obj(mip.lp.sense, obj, cut, 1e-9))
    };
    let is_valid_lp = |sol: &nm_core::LpSolution| {
        sol.status == LpStatus::Optimal
            && sol.primal.len() == n
            && sol.primal.iter().all(|v| v.is_finite())
    };

    if let Some((clean, obj)) = polish_and_verify(mip, x_lp_init, tol) {
        if passes_cutoff(obj) {
            return Some(HeuristicResult {
                kind: HeuristicKind::AlreadyIntegral,
                primal: clean,
                obj,
                stats: HeuristicStats::default(),
            });
        }
        return None;
    }

    let csr_view = CsrView::from_mip(mip);
    let csr = csr_view.as_csr();
    let locks = VarLocks::compute(mip);

    let mut prop = DomainPropagator::new(mip, *tol).ok()?;
    if prop.propagate(mip, csr, config.max_prop_pops).is_err() {
        return None;
    }

    let mut stats = HeuristicStats::default();
    let mut x_cur = x_lp_init.to_vec();
    let mut basis = None;
    let mut stack: Vec<DiveDecision> = Vec::new();
    let mut already_branched = vec![false; n];
    let mut fixings_since_lp = 0usize;
    let freq = config.lp_solve_freq.max(1);
    let mut fallback_sol: Option<HeuristicResult> = None;

    let mut need_backtrack = false;

    let finish_or_fallback = |fallback: Option<HeuristicResult>, stats: HeuristicStats| {
        fallback.map(|mut res| {
            res.kind = HeuristicKind::Diving(config.strategy);
            res.stats = stats;
            res
        })
    };

    loop {
        if need_backtrack {
            need_backtrack = false;
            stats.backtracks += 1;
            if stats.backtracks as usize > config.max_backtracks {
                stats.propagations = prop.prop_count;
                return finish_or_fallback(fallback_sol, stats);
            }

            let mut recovered = false;
            while let Some(mut dec) = stack.pop() {
                prop.rollback(mip, csr, dec.checkpoint);
                already_branched[dec.col] = false;
                if dec.tried_alt {
                    continue;
                }
                dec.tried_alt = true;
                dec.checkpoint = prop.checkpoint();
                let res = if dec.alt_is_lower {
                    prop.tighten_lower(mip, csr, dec.col, dec.alt_val)
                } else {
                    prop.tighten_upper(mip, csr, dec.col, dec.alt_val)
                };
                if res.is_ok() && prop.propagate(mip, csr, config.max_prop_pops).is_ok() {
                    stack.push(dec);
                    already_branched[dec.col] = true;
                    recovered = true;
                    break;
                } else {
                    prop.rollback(mip, csr, dec.checkpoint);
                }
            }
            if !recovered {
                stats.propagations = prop.prop_count;
                return finish_or_fallback(fallback_sol, stats);
            }

            // Always re-solve LP after a backtrack to synchronize x_cur with the new branch.
            if stats.lp_solves as usize >= config.max_lp_solves
                || stats.lp_iters >= config.total_lp_iter_limit
            {
                stats.propagations = prop.prop_count;
                return finish_or_fallback(fallback_sol, stats);
            }
            let remaining = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
            let req = LpOracleRequest {
                lower: &prop.lower,
                upper: &prop.upper,
                obj_override: None,
                sense_override: None,
                iter_limit: config.lp_iter_limit.min(remaining),
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            stats.propagations = prop.prop_count;

            if !is_valid_lp(&sol) {
                need_backtrack = true;
                continue;
            }
            if let Some(cut) = config.cutoff_obj {
                if !is_better_obj(mip.lp.sense, sol.obj, cut, -tol.opt) {
                    need_backtrack = true;
                    continue;
                }
            }
            x_cur = sol.primal;
            basis = sol.basis;
            already_branched.fill(false);
            fixings_since_lp = 0;

            if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
                if passes_cutoff(obj) {
                    return Some(HeuristicResult {
                        kind: HeuristicKind::Diving(config.strategy),
                        primal: clean,
                        obj,
                        stats,
                    });
                }
                need_backtrack = true;
                continue;
            }
            continue;
        }

        // Check if current LP point is already MIP-feasible.
        if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
            if passes_cutoff(obj) {
                stats.propagations = prop.prop_count;
                return Some(HeuristicResult {
                    kind: HeuristicKind::Diving(config.strategy),
                    primal: clean,
                    obj,
                    stats,
                });
            }
            need_backtrack = true;
            continue;
        }

        // Record opportunistic zero-lock rounding along the dive as a fallback if the dive
        // later hits its backtrack or LP budget, without cutting the dive short prematurely.
        if fixings_since_lp == 0 && !stack.is_empty() {
            let rcfg = RoundingConfig {
                tol: *tol,
                ..RoundingConfig::default()
            };
            if let Some(res) = simple_rounding(mip, &x_cur, &rcfg) {
                if passes_cutoff(res.obj) {
                    let better_fb = fallback_sol
                        .as_ref()
                        .map_or(true, |cur| is_better_obj(mip.lp.sense, res.obj, cur.obj, 1e-9));
                    if better_fb {
                        fallback_sol = Some(res);
                    }
                }
            }
        }

        if stack.len() >= config.max_depth {
            stats.propagations = prop.prop_count;
            return finish_or_fallback(fallback_sol, stats);
        }

        // Pick next fractional candidate.
        let cand = select_dive_candidate(
            mip,
            &x_cur,
            &prop,
            &locks,
            config.strategy,
            incumbent,
            x_root,
            pseudocosts,
            &already_branched,
            tol,
        );

        let Some((col, round_up)) = cand else {
            // Either no unbranched fractional vars left in this batch, or all integer vars fixed.
            // Re-solve LP under current propagated bounds to get exact primal completion.
            if stats.lp_solves as usize >= config.max_lp_solves
                || stats.lp_iters >= config.total_lp_iter_limit
            {
                stats.propagations = prop.prop_count;
                return finish_or_fallback(fallback_sol, stats);
            }
            let remaining = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
            let req = LpOracleRequest {
                lower: &prop.lower,
                upper: &prop.upper,
                obj_override: None,
                sense_override: None,
                iter_limit: config.lp_iter_limit.min(remaining),
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            stats.propagations = prop.prop_count;

            if !is_valid_lp(&sol) {
                need_backtrack = true;
                continue;
            }
            if let Some(cut) = config.cutoff_obj {
                if !is_better_obj(mip.lp.sense, sol.obj, cut, -tol.opt) {
                    need_backtrack = true;
                    continue;
                }
            }
            x_cur = sol.primal;
            basis = sol.basis;
            already_branched.fill(false);
            fixings_since_lp = 0;

            if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
                if passes_cutoff(obj) {
                    return Some(HeuristicResult {
                        kind: HeuristicKind::Diving(config.strategy),
                        primal: clean,
                        obj,
                        stats,
                    });
                }
                need_backtrack = true;
                continue;
            }

            // If after re-solving there are still no fractional candidates, we cannot progress.
            if select_dive_candidate(
                mip,
                &x_cur,
                &prop,
                &locks,
                config.strategy,
                incumbent,
                x_root,
                pseudocosts,
                &already_branched,
                tol,
            )
            .is_none()
            {
                return finish_or_fallback(fallback_sol, stats);
            }
            continue;
        };

        let val = x_cur[col].clamp(prop.lower[col], prop.upper[col]);
        let floor_v = val.floor();
        let ceil_v = val.ceil();

        let cp = prop.checkpoint();
        let (apply_res, alt_is_lower, alt_val) = if round_up {
            (
                prop.tighten_lower(mip, csr, col, ceil_v),
                false,
                floor_v,
            )
        } else {
            (
                prop.tighten_upper(mip, csr, col, floor_v),
                true,
                ceil_v,
            )
        };

        if apply_res.is_ok() && prop.propagate(mip, csr, config.max_prop_pops).is_ok() {
            stack.push(DiveDecision {
                col,
                checkpoint: cp,
                alt_is_lower,
                alt_val,
                tried_alt: false,
            });
            already_branched[col] = true;
            fixings_since_lp += 1;
            stats.propagations = prop.prop_count;
        } else {
            // Immediate propagation conflict on preferred side: try alternate side right away.
            prop.rollback(mip, csr, cp);
            let cp2 = prop.checkpoint();
            let alt_res = if alt_is_lower {
                prop.tighten_lower(mip, csr, col, alt_val)
            } else {
                prop.tighten_upper(mip, csr, col, alt_val)
            };
            if alt_res.is_ok() && prop.propagate(mip, csr, config.max_prop_pops).is_ok() {
                stack.push(DiveDecision {
                    col,
                    checkpoint: cp2,
                    alt_is_lower: !alt_is_lower,
                    alt_val: if alt_is_lower { floor_v } else { ceil_v },
                    tried_alt: true,
                });
                already_branched[col] = true;
                fixings_since_lp += 1;
                stats.propagations = prop.prop_count;
            } else {
                prop.rollback(mip, csr, cp2);
                need_backtrack = true;
                continue;
            }
        }

        // Re-solve LP every `freq` fixings (or when all integer variables are now fixed).
        let all_ints_fixed = (0..n).all(|j| {
            !mip.var_types[j].is_integral() || (prop.upper[j] - prop.lower[j] <= tol.int)
        });

        if fixings_since_lp >= freq || all_ints_fixed {
            if stats.lp_solves as usize >= config.max_lp_solves
                || stats.lp_iters >= config.total_lp_iter_limit
            {
                stats.propagations = prop.prop_count;
                return finish_or_fallback(fallback_sol, stats);
            }
            let remaining = config.total_lp_iter_limit.saturating_sub(stats.lp_iters);
            let req = LpOracleRequest {
                lower: &prop.lower,
                upper: &prop.upper,
                obj_override: None,
                sense_override: None,
                iter_limit: config.lp_iter_limit.min(remaining),
                warm_start: basis.as_ref(),
            };
            let sol = oracle.solve_lp(&req);
            stats.lp_solves += 1;
            stats.lp_iters += sol.iterations;
            stats.propagations = prop.prop_count;

            if !is_valid_lp(&sol) {
                need_backtrack = true;
                continue;
            }
            if let Some(cut) = config.cutoff_obj {
                if !is_better_obj(mip.lp.sense, sol.obj, cut, -tol.opt) {
                    need_backtrack = true;
                    continue;
                }
            }

            x_cur = sol.primal;
            basis = sol.basis;
            already_branched.fill(false);
            fixings_since_lp = 0;

            if let Some((clean, obj)) = polish_and_verify(mip, &x_cur, tol) {
                if passes_cutoff(obj) {
                    return Some(HeuristicResult {
                        kind: HeuristicKind::Diving(config.strategy),
                        primal: clean,
                        obj,
                        stats,
                    });
                }
                need_backtrack = true;
                continue;
            }
        }
    }
}

/// Runs multiple diving strategies and returns the best verified feasible incumbent found.
pub fn run_diving_suite(
    mip: &MipProblem,
    x_lp_init: &[f64],
    incumbent: Option<&[f64]>,
    x_root: Option<&[f64]>,
    pseudocosts: Option<&PseudocostInfo>,
    oracle: &mut dyn LpOracle,
    strategies: &[DiveStrategy],
    base_config: &DivingConfig,
) -> Option<HeuristicResult> {
    let mut best: Option<HeuristicResult> = None;
    let mut cur_inc_buf: Vec<f64> = incumbent.map(|s| s.to_vec()).unwrap_or_default();

    for &strat in strategies {
        if strat == DiveStrategy::Guided && cur_inc_buf.is_empty() {
            continue;
        }
        let mut cfg = base_config.clone();
        cfg.strategy = strat;
        if let Some(ref b) = best {
            cfg.cutoff_obj = Some(b.obj);
        }
        let inc_ref = if cur_inc_buf.is_empty() {
            None
        } else {
            Some(cur_inc_buf.as_slice())
        };
        if let Some(res) = run_diving(mip, x_lp_init, inc_ref, x_root, pseudocosts, oracle, &cfg) {
            let take = match &best {
                None => true,
                Some(cur) => is_better_obj(mip.lp.sense, res.obj, cur.obj, 1e-9),
            };
            if take {
                cur_inc_buf = res.primal.clone();
                best = Some(res);
            }
        }
    }

    best
}
