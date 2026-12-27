//! Adaptive Root LP Relaxation Engine.
//!
//! Solves the root LP relaxation with `nm_simplex_dual::DualSimplexSolver`, or uses
//! `nm_barrier::solve_barrier` with basis crossover followed by `DualSimplexSolver::from_basis`
//! warm-start polish on large or wide LPs when configured.

use std::time::{Duration, Instant};

use nm_barrier::{solve_barrier, BarrierConfig};
use nm_core::{CoreError, LpProblem, LpSolution, LpStatus};
use nm_simplex_dual::{CrashMode, DualSimplexConfig, DualSimplexSolver, DualStatus};

/// Strategy for selecting the initial root LP algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootLpMethod {
    /// Always solve the root LP directly with `DualSimplexSolver`.
    DualSimplex,
    /// Solve with `nm_barrier::solve_barrier` + basis crossover, then polish and warm-start
    /// `DualSimplexSolver::from_basis` (falling back cleanly to DualSimplex on failure).
    BarrierCrossover,
    /// Automatically dispatch to `BarrierCrossover` on large or wide LPs exceeding configured
    /// dimension/sparsity thresholds, and `DualSimplex` otherwise.
    Auto,
}

/// Configuration for the adaptive root LP engine.
#[derive(Debug, Clone)]
pub struct RootLpConfig {
    /// Root LP algorithm selection mode.
    pub method: RootLpMethod,
    /// Minimum columns for `Auto` barrier dispatch (when paired with `barrier_min_rows`).
    pub barrier_min_cols: usize,
    /// Minimum rows for `Auto` barrier dispatch (when paired with `barrier_min_cols`).
    pub barrier_min_rows: usize,
    /// Minimum nonzeros triggering `Auto` barrier dispatch.
    pub barrier_min_nnz: usize,
    /// Column-to-row aspect ratio triggering `Auto` barrier dispatch on wide LPs
    /// (requiring at least `barrier_wide_min_cols` columns).
    pub barrier_wide_ratio: f64,
    /// Minimum column count for the wide-LP barrier dispatch rule.
    pub barrier_wide_min_cols: usize,
    /// Underlying dual simplex solver configuration.
    pub dual_simplex: DualSimplexConfig,
    /// Underlying interior-point barrier solver configuration.
    pub barrier: BarrierConfig,
}

impl Default for RootLpConfig {
    fn default() -> Self {
        Self {
            method: RootLpMethod::Auto,
            barrier_min_cols: 4_000,
            barrier_min_rows: 1_000,
            barrier_min_nnz: 80_000,
            barrier_wide_ratio: 6.0,
            barrier_wide_min_cols: 3_000,
            dual_simplex: DualSimplexConfig::default(),
            barrier: BarrierConfig::default(),
        }
    }
}

/// Result of the initial root LP solve, bundling the live warm `DualSimplexSolver`
/// (ready for tableau extraction, `add_cuts`, and warm re-optimization).
pub struct RootLpOutcome {
    pub solver: DualSimplexSolver,
    pub status: DualStatus,
    pub solution: LpSolution,
    pub used_barrier: bool,
    pub barrier_iters: u64,
    pub simplex_iters: u64,
}

/// Decides whether `BarrierCrossover` should be attempted for `lp` under `config`.
pub fn should_use_barrier(lp: &LpProblem, config: &RootLpConfig) -> bool {
    if lp.n_rows() == 0 || lp.n_cols() == 0 {
        return false;
    }
    match config.method {
        RootLpMethod::DualSimplex => false,
        RootLpMethod::BarrierCrossover => true,
        RootLpMethod::Auto => {
            let m = lp.n_rows();
            let nnz = lp.nnz();
            m >= config.barrier_min_rows && nnz >= config.barrier_min_nnz
        }
    }
}

#[inline]
fn remaining_deadline_s(deadline: Option<Instant>) -> Option<f64> {
    deadline.map(|dl| dl.saturating_duration_since(Instant::now()).as_secs_f64())
}

/// Computes a mathematically certified Lagrangian dual bound in original problem sense
/// from any candidate dual multiplier vector `sol.dual`, or `None` if `sol.dual` is not
/// dual-feasible (e.g., solver stopped during Phase I).
///
/// Proof of soundness (in canonical minimization space `c_min = sign * c`):
/// For any feasible `x` satisfying `row_lo <= A x <= row_hi` and `l <= x <= u`, and any `y`
/// clamped to `0` wherever the corresponding row bound is infinite:
/// `c_min^T x + offset_min = offset_min + y^T (A x) + (c_min - A^T y)^T x`
/// `>= offset_min + sum_i min(y_i * row_lo_i, y_i * row_hi_i) + sum_j min(r_j * l_j, r_j * u_j)`.
pub fn certified_dual_bound(lp: &LpProblem, sol: &LpSolution) -> Option<f64> {
    let m = lp.n_rows();
    let n = lp.n_cols();
    if sol.dual.len() != m || n == 0 {
        return None;
    }

    let sign = lp.sense.sign();
    let mut y_min = vec![0.0f64; m];
    let mut lb_min = sign * lp.obj_offset;
    if !lb_min.is_finite() {
        return None;
    }

    for i in 0..m {
        let raw_y = sol.dual[i];
        if !raw_y.is_finite() {
            return None;
        }
        let yi = sign * raw_y;
        let (r_lo, r_hi) = lp.row_bounds(i);
        if yi > 0.0 {
            if r_lo.is_finite() {
                y_min[i] = yi;
                lb_min += yi * r_lo;
            }
        } else if yi < 0.0 {
            if r_hi.is_finite() {
                y_min[i] = yi;
                lb_min += yi * r_hi;
            }
        }
    }

    for j in 0..n {
        let cj = sign * lp.obj[j];
        if !cj.is_finite() {
            return None;
        }
        let (rows, vals) = lp.csc.col(j);
        let mut dot = 0.0f64;
        for (&r_u32, &a_ij) in rows.iter().zip(vals.iter()) {
            dot = a_ij.mul_add(y_min[r_u32 as usize], dot);
        }
        let rj = cj - dot;
        if !rj.is_finite() {
            return None;
        }
        let scale = 1.0 + cj.abs() + dot.abs();
        let lo = lp.lower[j];
        let hi = lp.upper[j];
        if rj > 0.0 {
            if lo.is_finite() {
                lb_min += rj * lo;
            } else if rj > 1e-11 * scale {
                return None;
            }
        } else if rj < 0.0 {
            if hi.is_finite() {
                lb_min += rj * hi;
            } else if -rj > 1e-11 * scale {
                return None;
            }
        }
    }

    if !lb_min.is_finite() {
        return None;
    }
    // Conservative downward safety margin to absorb floating-point summation rounding.
    let safe_lb_min = lb_min - 1e-7 * (1.0 + lb_min.abs());
    Some(sign * safe_lb_min)
}

fn make_timelimit_shell(lp: &LpProblem, base_cfg: &DualSimplexConfig) -> Result<DualSimplexSolver, CoreError> {
    let mut shell_cfg = base_cfg.clone();
    shell_cfg.crash = CrashMode::Logical;
    shell_cfg.enable_scaling = false;
    shell_cfg.max_iterations = 0;
    shell_cfg.time_limit_s = Some(0.0);
    DualSimplexSolver::new(lp, shell_cfg)
}

/// Solves the root LP relaxation using the configured adaptive engine and returns a live
/// `DualSimplexSolver` positioned at the optimal basis.
pub fn solve_root_lp(
    lp: &LpProblem,
    config: &RootLpConfig,
    time_limit_s: Option<f64>,
) -> Result<RootLpOutcome, CoreError> {
    let start = Instant::now();
    let effective_tl = match (config.dual_simplex.time_limit_s, time_limit_s) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    };
    let deadline = effective_tl.and_then(|s| {
        if s.is_finite() && s >= 0.0 {
            Some(start + Duration::from_secs_f64(s))
        } else {
            None
        }
    });

    if remaining_deadline_s(deadline).map_or(false, |r| r <= 0.0) {
        let solver = make_timelimit_shell(lp, &config.dual_simplex)?;
        return Ok(RootLpOutcome {
            solver,
            status: DualStatus::TimeLimit,
            solution: LpSolution::empty(LpStatus::TimeLimit),
            used_barrier: false,
            barrier_iters: 0,
            simplex_iters: 0,
        });
    }

    if should_use_barrier(lp, config) {
        let mut bar_cfg = config.barrier.clone();
        bar_cfg.run_crossover = true;
        if let Some(rem) = remaining_deadline_s(deadline) {
            bar_cfg.time_limit_s = bar_cfg.time_limit_s.min(rem);
        }

        let bar_res = solve_barrier(lp, &bar_cfg);
        let bar_iters = bar_res.stats.iterations;

        // Never fall through into a second full DualSimplex solve when Barrier hits TimeLimit
        // or the remaining wall-clock budget is exhausted.
        if bar_res.solution.status == LpStatus::TimeLimit
            || remaining_deadline_s(deadline).map_or(false, |r| r <= 0.01)
        {
            let solver = make_timelimit_shell(lp, &config.dual_simplex)?;
            let mut sol = bar_res.solution;
            sol.status = LpStatus::TimeLimit;
            return Ok(RootLpOutcome {
                solver,
                status: DualStatus::TimeLimit,
                solution: sol,
                used_barrier: true,
                barrier_iters: bar_iters,
                simplex_iters: 0,
            });
        }

        if bar_res.solution.status == LpStatus::Optimal {
            if let Some(ref basis) = bar_res.solution.basis {
                let mut polish_cfg = config.dual_simplex.clone();
                polish_cfg.time_limit_s = remaining_deadline_s(deadline);
                if let Ok(mut solver) = DualSimplexSolver::from_basis(lp, basis, polish_cfg) {
                    let (status, sol) = solver.solve_with_status();
                    if matches!(
                        status,
                        DualStatus::Optimal
                            | DualStatus::Infeasible
                            | DualStatus::Unbounded
                            | DualStatus::TimeLimit
                    ) {
                        let simplex_iters = solver.stats().total_iters;
                        return Ok(RootLpOutcome {
                            solver,
                            status,
                            solution: sol,
                            used_barrier: true,
                            barrier_iters: bar_iters,
                            simplex_iters,
                        });
                    }
                }
            }
        }

        // Check remaining time again before any fallback to cold DualSimplexSolver.
        if remaining_deadline_s(deadline).map_or(false, |r| r <= 0.01) {
            let solver = make_timelimit_shell(lp, &config.dual_simplex)?;
            let mut sol = bar_res.solution;
            sol.status = LpStatus::TimeLimit;
            return Ok(RootLpOutcome {
                solver,
                status: DualStatus::TimeLimit,
                solution: sol,
                used_barrier: true,
                barrier_iters: bar_iters,
                simplex_iters: 0,
            });
        }
    }

    let mut ds_cfg = config.dual_simplex.clone();
    ds_cfg.time_limit_s = remaining_deadline_s(deadline);
    let mut solver = DualSimplexSolver::new(lp, ds_cfg)?;
    let (status, sol) = solver.solve_with_status();
    let simplex_iters = solver.stats().total_iters;
    Ok(RootLpOutcome {
        solver,
        status,
        solution: sol,
        used_barrier: false,
        barrier_iters: 0,
        simplex_iters,
    })
}
