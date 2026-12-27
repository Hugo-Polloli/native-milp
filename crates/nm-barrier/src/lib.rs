//! `nm-barrier`: Gen 2 zero-dependency pure-Rust Supernodal AVX-512 Mehrotra
//! Predictor-Corrector Interior-Point LP Solver and Basis Crossover engine for `native-milp`.
//!
//! Architecture:
//! - [`standard_form`]: Converts `nm_core::LpProblem` (free, boxed, range, inequality, fixed vars)
//!   into canonical primal-dual form with native finite upper bounds and Ruiz equilibration.
//! - [`amd`]: Approximate Minimum Degree fill-reducing ordering with dense-row isolation.
//! - [`cholesky`]: Relaxed-amalgamation sparse supernodal Cholesky normal equations (`A D A^T`)
//!   with binary-search-free destination-grouped assembly, batched multi-RHS AVX-512 Woodbury
//!   Schur complement (`W^T W` via `dsyrk_lower`), blocked BLAS-3 panel Cholesky and TRSM,
//!   optional `std::thread::scope` multi-threading, dynamic pivot regularization, and IR.
//! - [`ipm`]: Mehrotra predictor-corrector with Gondzio multiple centrality correctors and
//!   Farkas/primal-ray infeasibility & unboundedness certificates.
//! - [`crossover`]: Interior-point basis identification, sparse LU rank-`m` basis extraction,
//!   and primal superbasic push producing a valid `nm_core::Basis`.

pub mod amd;
pub mod cholesky;
pub mod crossover;
pub mod ipm;
pub mod standard_form;

#[cfg(test)]
mod tests;

use std::time::{Duration, Instant};

use nm_core::{LpProblem, LpSolution, LpStatus};

pub use crossover::{CrossoverStats, eval_original_dual_obj};
use standard_form::{BuildOutcome, StandardForm};

/// Computes an absolute wall-clock deadline from `start` and `time_limit_s`.
/// Returns `None` for non-finite limits (`f64::INFINITY`) or overflow.
#[inline]
pub(crate) fn compute_deadline(start: Instant, time_limit_s: f64) -> Option<Instant> {
    if !time_limit_s.is_finite() {
        return None;
    }
    if time_limit_s <= 0.0 {
        return Some(start);
    }
    Duration::try_from_secs_f64(time_limit_s)
        .ok()
        .and_then(|d| start.checked_add(d))
}

/// Returns `true` when `deadline` is `Some(d)` and `Instant::now() >= d`.
#[inline]
pub(crate) fn deadline_exceeded(deadline: Option<Instant>) -> bool {
    matches!(deadline, Some(d) if Instant::now() >= d)
}

/// Configuration for the interior-point barrier LP solver and crossover.
#[derive(Debug, Clone)]
pub struct BarrierConfig {
    /// Stopping tolerance for relative primal, dual, and duality-gap residuals.
    pub tol: f64,
    /// Maximum number of interior-point iterations.
    pub max_iters: u64,
    /// Wall-clock time limit in seconds (`f64::INFINITY` for no limit).
    pub time_limit_s: f64,
    /// Fraction-to-boundary step damping factor (default `0.9995`).
    pub step_fraction: f64,
    /// Maximum iterative refinement steps per normal-equations solve (default `2`).
    pub max_ir_steps: usize,
    /// Maximum Gondzio multiple centrality corrector steps per iteration (default `2`).
    pub max_gondzio_correctors: usize,
    /// Enable Ruiz L_inf equilibration scaling (default `true`).
    pub enable_scaling: bool,
    /// Run basis identification and superbasic crossover after optimal convergence (default `true`).
    pub run_crossover: bool,
    /// Explicit-zero fill budget per merge for relaxed supernode amalgamation (default `32`).
    pub amalg_zeros: usize,
    /// Number of worker threads for large LPs (`m >= 500`). `1` runs strictly single-threaded;
    /// `0` auto-selects physical cores capped at 8 (default `1`).
    pub threads: usize,
}

impl Default for BarrierConfig {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iters: 200,
            time_limit_s: f64::INFINITY,
            step_fraction: 0.9995,
            max_ir_steps: 2,
            max_gondzio_correctors: 2,
            enable_scaling: true,
            run_crossover: true,
            amalg_zeros: 32,
            threads: 1,
        }
    }
}

impl BarrierConfig {
    /// Resolves `self.threads` (`0` -> auto physical cores capped at 8, otherwise clamped to `>= 1`).
    #[inline]
    pub fn effective_threads(&self) -> usize {
        if self.threads == 0 {
            let logical = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1);
            // Physical cores on SMT CPUs, capped at 8 (Zen 5 single-CCD roofline).
            (logical / 2).clamp(1, 8)
        } else {
            self.threads.clamp(1, 16)
        }
    }
}

/// Telemetry from a barrier solve.
#[derive(Debug, Clone, Default)]
pub struct BarrierStats {
    pub iterations: u64,
    pub primal_res: f64,
    pub dual_res: f64,
    pub rel_gap: f64,
    pub mu: f64,
    pub nnz_l: usize,
    pub n_supernodes: usize,
    pub n_woodbury_cols: usize,
    pub total_reg_pivots: usize,
    pub gondzio_accepted: u64,
    pub barrier_time_s: f64,
    pub crossover_time_s: f64,
    pub crossover: CrossoverStats,
}

/// Complete output of [`solve_barrier`], bundling `nm_core::LpSolution` with barrier diagnostics.
#[derive(Debug, Clone)]
pub struct BarrierResult {
    pub solution: LpSolution,
    pub stats: BarrierStats,
}

/// Solves `lp` with the Mehrotra interior-point barrier solver (and optional basis crossover),
/// returning both `LpSolution` and detailed `BarrierStats`.
pub fn solve_barrier(lp: &LpProblem, config: &BarrierConfig) -> BarrierResult {
    let start = Instant::now();
    let deadline = compute_deadline(start, config.time_limit_s);

    if deadline_exceeded(deadline) {
        let elapsed = start.elapsed().as_secs_f64();
        let mut sol = LpSolution::empty(LpStatus::TimeLimit);
        sol.solve_time_s = elapsed;
        return BarrierResult {
            solution: sol,
            stats: BarrierStats {
                barrier_time_s: elapsed,
                ..BarrierStats::default()
            },
        };
    }

    let sf = match StandardForm::build_for_ipm(lp, config.enable_scaling) {
        Ok(BuildOutcome::Standard(sf)) => sf,
        Ok(BuildOutcome::Trivial {
            status,
            primal,
            dual,
            reduced_costs,
            obj,
        }) => {
            let basis = if status == LpStatus::Optimal && config.run_crossover {
                match crossover::run_crossover_with_deadline(
                    lp,
                    &primal,
                    &dual,
                    &reduced_costs,
                    deadline,
                ) {
                    Some(co) => Some(co.basis),
                    None => {
                        let elapsed = start.elapsed().as_secs_f64();
                        let mut sol = LpSolution::empty(LpStatus::TimeLimit);
                        sol.solve_time_s = elapsed;
                        return BarrierResult {
                            solution: sol,
                            stats: BarrierStats {
                                barrier_time_s: elapsed,
                                ..BarrierStats::default()
                            },
                        };
                    }
                }
            } else {
                None
            };
            let elapsed = start.elapsed().as_secs_f64();
            return BarrierResult {
                solution: LpSolution {
                    status,
                    obj,
                    primal,
                    dual,
                    reduced_costs,
                    basis,
                    iterations: 0,
                    solve_time_s: elapsed,
                },
                stats: BarrierStats {
                    barrier_time_s: elapsed,
                    ..BarrierStats::default()
                },
            };
        }
        Err(status) => {
            let elapsed = start.elapsed().as_secs_f64();
            let mut sol = LpSolution::empty(status);
            sol.solve_time_s = elapsed;
            return BarrierResult {
                solution: sol,
                stats: BarrierStats {
                    barrier_time_s: elapsed,
                    ..BarrierStats::default()
                },
            };
        }
    };

    if deadline_exceeded(deadline) {
        let elapsed = start.elapsed().as_secs_f64();
        let mut sol = LpSolution::empty(LpStatus::TimeLimit);
        sol.solve_time_s = elapsed;
        return BarrierResult {
            solution: sol,
            stats: BarrierStats {
                barrier_time_s: elapsed,
                ..BarrierStats::default()
            },
        };
    }

    let ipm_out = ipm::run_mehrotra_ipm_with_deadline(&sf, config, start, deadline);
    let barrier_time_s = start.elapsed().as_secs_f64();

    if ipm_out.status != LpStatus::Optimal {
        let mut sol = LpSolution::empty(ipm_out.status);
        sol.iterations = ipm_out.iterations;
        sol.solve_time_s = barrier_time_s;
        return BarrierResult {
            solution: sol,
            stats: BarrierStats {
                iterations: ipm_out.iterations,
                primal_res: ipm_out.primal_res,
                dual_res: ipm_out.dual_res,
                rel_gap: ipm_out.rel_gap,
                mu: ipm_out.mu,
                nnz_l: ipm_out.nnz_l,
                n_supernodes: ipm_out.n_supernodes,
                n_woodbury_cols: ipm_out.n_woodbury_cols,
                total_reg_pivots: ipm_out.total_reg_pivots,
                gondzio_accepted: ipm_out.gondzio_accepted,
                barrier_time_s,
                crossover_time_s: 0.0,
                crossover: CrossoverStats::default(),
            },
        };
    }

    let (primal_ipm, dual_ipm, rc_ipm, obj_ipm) =
        sf.postsolve_original(lp, &ipm_out.x_raw, &ipm_out.y_raw);

    let (primal, dual, reduced_costs, obj, basis, crossover_stats, crossover_time_s) =
        if config.run_crossover {
            let t_cross = Instant::now();
            match crossover::run_crossover_with_deadline(
                lp,
                &primal_ipm,
                &dual_ipm,
                &rc_ipm,
                deadline,
            ) {
                Some(co) => {
                    let dt = t_cross.elapsed().as_secs_f64();
                    (
                        co.primal,
                        co.dual,
                        co.reduced_costs,
                        co.obj,
                        Some(co.basis),
                        co.stats,
                        dt,
                    )
                }
                None => {
                    let dt = t_cross.elapsed().as_secs_f64();
                    let total_time = start.elapsed().as_secs_f64();
                    let mut sol = LpSolution::empty(LpStatus::TimeLimit);
                    sol.iterations = ipm_out.iterations;
                    sol.solve_time_s = total_time;
                    return BarrierResult {
                        solution: sol,
                        stats: BarrierStats {
                            iterations: ipm_out.iterations,
                            primal_res: ipm_out.primal_res,
                            dual_res: ipm_out.dual_res,
                            rel_gap: ipm_out.rel_gap,
                            mu: ipm_out.mu,
                            nnz_l: ipm_out.nnz_l,
                            n_supernodes: ipm_out.n_supernodes,
                            n_woodbury_cols: ipm_out.n_woodbury_cols,
                            total_reg_pivots: ipm_out.total_reg_pivots,
                            gondzio_accepted: ipm_out.gondzio_accepted,
                            barrier_time_s,
                            crossover_time_s: dt,
                            crossover: CrossoverStats::default(),
                        },
                    };
                }
            }
        } else {
            (
                primal_ipm,
                dual_ipm,
                rc_ipm,
                obj_ipm,
                None,
                CrossoverStats::default(),
                0.0,
            )
        };

    let total_time = start.elapsed().as_secs_f64();

    BarrierResult {
        solution: LpSolution {
            status: LpStatus::Optimal,
            obj,
            primal,
            dual,
            reduced_costs,
            basis,
            iterations: ipm_out.iterations,
            solve_time_s: total_time,
        },
        stats: BarrierStats {
            iterations: ipm_out.iterations,
            primal_res: ipm_out.primal_res,
            dual_res: ipm_out.dual_res,
            rel_gap: ipm_out.rel_gap,
            mu: ipm_out.mu,
            nnz_l: ipm_out.nnz_l,
            n_supernodes: ipm_out.n_supernodes,
            n_woodbury_cols: ipm_out.n_woodbury_cols,
            total_reg_pivots: ipm_out.total_reg_pivots,
            gondzio_accepted: ipm_out.gondzio_accepted,
            barrier_time_s,
            crossover_time_s,
            crossover: crossover_stats,
        },
    }
}

/// Convenience wrapper returning `nm_core::LpSolution` directly.
pub fn solve_lp_barrier(lp: &LpProblem, config: &BarrierConfig) -> LpSolution {
    solve_barrier(lp, config).solution
}
