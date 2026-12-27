//! Core AVX-512 hyper-sparse Primal Simplex engine (Phase I + Phase II).
//!
//! Architecture:
//! - Unified variable space `0..n_cols` (structural) and `n_cols..n_cols + n_rows` (logical `s = A x`),
//!   representing `A x - I s = 0` with explicit `[lower, upper]` bounds on both structural and logical vars.
//! - Dynamic Phase I minimizing sum of primal bound infeasibilities with long-step piecewise-linear
//!   ratio test and sparse incremental reduced-cost updates (no artificial columns).
//! - Phase II with Harris (1973) Devex steepest-edge pricing (full + cyclic partial pricing for wide LPs),
//!   AVX-512 weight updates (`nm_simd::update_devex_weights_dense` / sparse), AVX-512 two-pass Harris
//!   primal ratio test (`nm_simd::primal_ratio_test_dense`) with bound-to-bound flip, hyper-sparse
//!   FTRAN/BTRAN and Forrest-Tomlin updates via `nm_lu::LuFactor`, primal bound perturbation + Bland
//!   fallback anti-cycling, exact primal ray extraction on unbounded LPs, and power-of-2 Ruiz
//!   equilibration with automatic unscaled verification/polish.

use std::time::Instant;

use nm_core::{
    Basis, BasisStatus, CoreError, CscMatrix, CsrMatrix, IndexedVec, LpProblem, LpSolution,
    LpStatus, Sense, Xoshiro256PlusPlus,
};
use nm_lu::{BasisCol, CscView, LuError, LuFactor, LuWorkspace};
use nm_simd::{
    FLAG_AT_LOWER, FLAG_AT_UPPER, FLAG_FREE, FLAG_NONE, WEIGHT_FLOOR,
};

use crate::config::{PricingStrategy, PrimalSimplexConfig, PrimalSimplexStats, PrimalSolveResult};
use crate::scaling::ScalingFactors;

const DEVEX_MIN_WEIGHT: f64 = 1e-4;
const DEVEX_RESET_MIN_PIVOTS: usize = 50;
const DEVEX_BAD_WEIGHT_LIMIT: usize = 25;
const MAX_FINAL_RECHECKS: usize = 6;
const MAX_NUMERICAL_RETRIES: usize = 12;

/// Reusable stateful Primal Simplex LP solver.
///
/// Supports cold starts, warm starts from any valid `nm_core::Basis`, and fast
/// in-place objective/bound updates (`set_objective`, `set_col_bounds`, `resolve`)
/// for Feasibility Pump L1 projections and barrier crossover clean-up.
pub struct PrimalSimplexSolver {
    // Original unscaled problem snapshot (for exact unscaled verification, objective eval, and polish).
    orig_sense: Sense,
    orig_obj_offset: f64,
    orig_obj: Vec<f64>,
    orig_lower_col: Vec<f64>,
    orig_upper_col: Vec<f64>,
    orig_lower_row: Vec<f64>,
    orig_upper_row: Vec<f64>,
    orig_csc: CscMatrix,

    // Problem dimensions.
    n_rows: usize,
    n_cols: usize,
    n_total: usize,

    // Scaling & scaled matrices.
    scaling: ScalingFactors,
    csc: CscMatrix,
    csr: CsrMatrix,

    // Configuration.
    config: PrimalSimplexConfig,

    // Unified scaled problem data (length n_total).
    cost: Vec<f64>,
    lower_orig: Vec<f64>,
    upper_orig: Vec<f64>,
    lower_work: Vec<f64>,
    upper_work: Vec<f64>,

    // Basis and primal/dual state.
    status: Vec<BasisStatus>,
    nb_flags: Vec<u8>,
    basic_pos: Vec<i32>,
    basic_vars: Vec<u32>,
    x_nonbasic: Vec<f64>,
    x_basic: Vec<f64>,
    l_basic: Vec<f64>,
    u_basic: Vec<f64>,
    pi: Vec<f64>,
    reduced_costs: Vec<f64>,
    phase1_cost: Vec<f64>,

    // Devex pricing state.
    devex_weights: Vec<f64>,
    in_ref_frame: Vec<u8>,
    devex_pivots_since_reset: usize,
    devex_bad_weights: usize,
    partial_cursor: usize,

    // Anti-cycling / perturbation state.
    rng: Xoshiro256PlusPlus,
    perturbed: bool,
    degenerate_streak: usize,
    bland_mode: bool,
    bland_iters_remaining: usize,

    // LU factorization and zero-allocation reusable workspaces.
    lu: Option<LuFactor>,
    lu_ftran_work: LuWorkspace,
    lu_btran_work: LuWorkspace,
    lu_update_work: LuWorkspace,
    basis_cols_buf: Vec<BasisCol>,
    rhs_buf: Vec<f64>,
    dir_buf: Vec<f64>,
    pivot_row_acc: IndexedVec,
    pivot_row_dense: Vec<f64>,
    soft_breaks: Vec<(f64, usize, f64, BasisStatus)>,
    delta_c_idx: Vec<u32>,
    delta_c_val: Vec<f64>,

    // State validity flags for fast warm resolve.
    basis_initialized: bool,
    primal_dirty: bool,
    dual_dirty: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RatioOutcome {
    /// Standard pivot: leaving basic position `p`, step length, leaving status, signed pivot `alpha_pq`.
    Pivot {
        leaving_pos: usize,
        step: f64,
        leaving_status: BasisStatus,
        alpha_pq: f64,
    },
    /// Entering variable flips from lower to upper (or upper to lower) without basis change.
    BoundFlip { step: f64 },
    /// No blocking bound found (unbounded in Phase II, or numerical drift in Phase I).
    Unbounded,
}

impl PrimalSimplexSolver {
    /// Constructs a new Primal Simplex solver for `lp`.
    /// Validates `lp`, computes optional power-of-2 Ruiz equilibration, and preallocates all workspaces.
    pub fn new(lp: &LpProblem, config: PrimalSimplexConfig) -> Result<Self, CoreError> {
        lp.validate()?;
        let n_rows = lp.n_rows();
        let n_cols = lp.n_cols();
        let n_total = n_cols + n_rows;

        let (orig_lower_row, orig_upper_row) = lp.all_row_bounds();

        let scaling = if config.equilibrate && n_rows > 0 && n_cols > 0 {
            ScalingFactors::compute_ruiz(&lp.csc)
        } else {
            ScalingFactors::identity(n_rows, n_cols)
        };

        let csc = scaling.scale_csc(&lp.csc);
        let csr = csc.to_csr();

        let mut cost = vec![0.0; n_total];
        let mut lower_orig = vec![0.0; n_total];
        let mut upper_orig = vec![0.0; n_total];

        let sense_sign = lp.sense.sign();
        for j in 0..n_cols {
            let cs = scaling.col_scale[j];
            cost[j] = sense_sign * cs * lp.obj[j];
            lower_orig[j] = if lp.lower[j].is_finite() {
                lp.lower[j] / cs
            } else {
                lp.lower[j]
            };
            upper_orig[j] = if lp.upper[j].is_finite() {
                lp.upper[j] / cs
            } else {
                lp.upper[j]
            };
        }
        for i in 0..n_rows {
            let rs = scaling.row_scale[i];
            let v = n_cols + i;
            cost[v] = 0.0;
            lower_orig[v] = if orig_lower_row[i].is_finite() {
                orig_lower_row[i] * rs
            } else {
                orig_lower_row[i]
            };
            upper_orig[v] = if orig_upper_row[i].is_finite() {
                orig_upper_row[i] * rs
            } else {
                orig_upper_row[i]
            };
        }

        let lower_work = lower_orig.clone();
        let upper_work = upper_orig.clone();
        let rng = Xoshiro256PlusPlus::seed_from_u64(config.seed);

        Ok(Self {
            orig_sense: lp.sense,
            orig_obj_offset: lp.obj_offset,
            orig_obj: lp.obj.clone(),
            orig_lower_col: lp.lower.clone(),
            orig_upper_col: lp.upper.clone(),
            orig_lower_row,
            orig_upper_row,
            orig_csc: lp.csc.clone(),
            n_rows,
            n_cols,
            n_total,
            scaling,
            csc,
            csr,
            config,
            cost,
            lower_orig,
            upper_orig,
            lower_work,
            upper_work,
            status: vec![BasisStatus::AtLower; n_total],
            nb_flags: vec![FLAG_NONE; n_total],
            basic_pos: vec![-1; n_total],
            basic_vars: vec![0; n_rows],
            x_nonbasic: vec![0.0; n_total],
            x_basic: vec![0.0; n_rows],
            l_basic: vec![0.0; n_rows],
            u_basic: vec![0.0; n_rows],
            pi: vec![0.0; n_rows],
            reduced_costs: vec![0.0; n_total],
            phase1_cost: vec![0.0; n_rows],
            devex_weights: vec![1.0; n_total],
            in_ref_frame: vec![0; n_total],
            devex_pivots_since_reset: 0,
            devex_bad_weights: 0,
            partial_cursor: 0,
            rng,
            perturbed: false,
            degenerate_streak: 0,
            bland_mode: false,
            bland_iters_remaining: 0,
            lu: None,
            lu_ftran_work: LuWorkspace::new(n_rows),
            lu_btran_work: LuWorkspace::new(n_rows),
            lu_update_work: LuWorkspace::new(n_rows),
            basis_cols_buf: vec![BasisCol::Unit { row: 0, coeff: -1.0 }; n_rows],
            rhs_buf: vec![0.0; n_rows],
            dir_buf: vec![0.0; n_rows],
            pivot_row_acc: IndexedVec::new(n_total),
            pivot_row_dense: vec![0.0; n_total],
            soft_breaks: Vec::with_capacity(n_rows.min(256)),
            delta_c_idx: Vec::with_capacity(64),
            delta_c_val: Vec::with_capacity(64),
            basis_initialized: false,
            primal_dirty: true,
            dual_dirty: true,
        })
    }

    /// Borrows the current solver configuration.
    #[inline]
    pub fn config(&self) -> &PrimalSimplexConfig {
        &self.config
    }

    /// Mutably borrows the solver configuration.
    #[inline]
    pub fn config_mut(&mut self) -> &mut PrimalSimplexConfig {
        &mut self.config
    }

    /// Updates objective coefficients, offset, and sense in place while preserving the current
    /// primal-feasible basis, LU factorization, basic primal values, and Devex weights.
    ///
    /// Designed for Feasibility Pump L1 objective updates where each re-solve starts directly
    /// in Phase II with 0 Phase I iterations.
    pub fn set_objective(
        &mut self,
        obj: &[f64],
        obj_offset: f64,
        sense: Sense,
    ) -> Result<(), CoreError> {
        if obj.len() != self.n_cols {
            return Err(CoreError::DimensionMismatch {
                context: "PrimalSimplexSolver::set_objective",
                expected: self.n_cols,
                actual: obj.len(),
            });
        }
        if !obj_offset.is_finite() || obj.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidMatrix {
                reason: "objective contains non-finite value",
            });
        }
        self.orig_sense = sense;
        self.orig_obj_offset = obj_offset;
        self.orig_obj.copy_from_slice(obj);
        let sense_sign = sense.sign();
        for j in 0..self.n_cols {
            self.cost[j] = sense_sign * self.scaling.col_scale[j] * obj[j];
        }
        self.dual_dirty = true;
        Ok(())
    }

    /// Updates the lower and upper bounds of structural column `col` in place.
    /// Preserves the current basis and LU factorization; marks primal values dirty if needed.
    pub fn set_col_bounds(
        &mut self,
        col: usize,
        lower: f64,
        upper: f64,
    ) -> Result<(), CoreError> {
        if col >= self.n_cols {
            return Err(CoreError::IndexOutOfBounds {
                context: "PrimalSimplexSolver::set_col_bounds",
                index: col,
                limit: self.n_cols,
            });
        }
        if lower.is_nan() || upper.is_nan() {
            return Err(CoreError::InvalidBounds {
                col,
                lower: lower.to_string(),
                upper: upper.to_string(),
            });
        }
        self.orig_lower_col[col] = lower;
        self.orig_upper_col[col] = upper;
        let cs = self.scaling.col_scale[col];
        let sl = if lower.is_finite() { lower / cs } else { lower };
        let su = if upper.is_finite() { upper / cs } else { upper };
        self.lower_orig[col] = sl;
        self.upper_orig[col] = su;
        self.lower_work[col] = sl;
        self.upper_work[col] = su;

        if self.basis_initialized {
            let p = self.basic_pos[col];
            if p >= 0 {
                self.l_basic[p as usize] = sl;
                self.u_basic[p as usize] = su;
            } else {
                let (new_st, new_x) = self.normalize_nonbasic_status(col, self.status[col]);
                if new_st != self.status[col] || new_x != self.x_nonbasic[col] {
                    self.set_nonbasic(col, new_st, new_x);
                    self.primal_dirty = true;
                    self.dual_dirty = true;
                }
            }
        }
        Ok(())
    }

    /// Exports the current simplex basis as `nm_core::Basis`.
    pub fn current_basis(&self) -> Basis {
        Basis {
            col_status: self.status[..self.n_cols].to_vec(),
            row_status: self.status[self.n_cols..self.n_total].to_vec(),
            basic_vars: self.basic_vars.clone(),
        }
    }

    /// Solves the LP from `initial_basis` (or an all-logical starting basis if `None`).
    pub fn solve(&mut self, initial_basis: Option<&Basis>) -> PrimalSolveResult {
        let start = Instant::now();
        self.unperturb_bounds();
        self.degenerate_streak = 0;
        self.bland_mode = self.config.pricing == PricingStrategy::Bland;
        self.bland_iters_remaining = 0;

        if let Some(early) = self.check_trivial_or_empty(start) {
            return early;
        }

        self.install_basis(initial_basis);
        self.run_solve_loop(start)
    }

    /// Re-solves the LP starting from the current internal basis and factorization.
    /// If no basis has been installed yet, starts from an all-logical basis.
    pub fn resolve(&mut self) -> PrimalSolveResult {
        let start = Instant::now();
        self.unperturb_bounds();
        self.degenerate_streak = 0;
        self.bland_mode = self.config.pricing == PricingStrategy::Bland;
        self.bland_iters_remaining = 0;

        if let Some(early) = self.check_trivial_or_empty(start) {
            return early;
        }

        if !self.basis_initialized || self.lu.is_none() {
            self.install_basis(None);
        }
        self.run_solve_loop(start)
    }

    // =========================================================================
    // Trivial / degenerate dimension handling (m == 0, n == 0, invalid bounds)
    // =========================================================================

    fn check_trivial_or_empty(&mut self, start: Instant) -> Option<PrimalSolveResult> {
        let mut stats = PrimalSimplexStats {
            scaled: self.scaling.active,
            simd_backend: nm_simd::active_backend_name(),
            ..Default::default()
        };

        // Check for contradictory column or row bounds.
        for j in 0..self.n_cols {
            if self.orig_lower_col[j] > self.orig_upper_col[j] + self.config.feas_tol {
                let mut sol = LpSolution::empty(LpStatus::Infeasible);
                sol.solve_time_s = start.elapsed().as_secs_f64();
                return Some(PrimalSolveResult {
                    solution: sol,
                    primal_ray: None,
                    stats,
                });
            }
        }
        for i in 0..self.n_rows {
            if self.orig_lower_row[i] > self.orig_upper_row[i] + self.config.feas_tol {
                let mut sol = LpSolution::empty(LpStatus::Infeasible);
                sol.solve_time_s = start.elapsed().as_secs_f64();
                return Some(PrimalSolveResult {
                    solution: sol,
                    primal_ray: None,
                    stats,
                });
            }
        }

        // Pure box-constrained LP (0 rows).
        if self.n_rows == 0 {
            let mut x = vec![0.0; self.n_cols];
            let mut rc = vec![0.0; self.n_cols];
            let mut col_status = vec![BasisStatus::AtLower; self.n_cols];
            let sense_sign = self.orig_sense.sign();
            for j in 0..self.n_cols {
                let c = sense_sign * self.orig_obj[j];
                let l = self.orig_lower_col[j];
                let u = self.orig_upper_col[j];
                if (u - l).abs() <= self.config.feas_tol && l.is_finite() {
                    x[j] = l;
                    col_status[j] = BasisStatus::Fixed;
                    rc[j] = self.orig_obj[j];
                } else if c > self.config.opt_tol {
                    if l.is_finite() {
                        x[j] = l;
                        col_status[j] = BasisStatus::AtLower;
                        rc[j] = self.orig_obj[j];
                    } else {
                        let mut ray = vec![0.0; self.n_cols];
                        ray[j] = -1.0;
                        let mut sol = LpSolution::empty(LpStatus::Unbounded);
                        sol.solve_time_s = start.elapsed().as_secs_f64();
                        return Some(PrimalSolveResult {
                            solution: sol,
                            primal_ray: Some(ray),
                            stats,
                        });
                    }
                } else if c < -self.config.opt_tol {
                    if u.is_finite() {
                        x[j] = u;
                        col_status[j] = BasisStatus::AtUpper;
                        rc[j] = self.orig_obj[j];
                    } else {
                        let mut ray = vec![0.0; self.n_cols];
                        ray[j] = 1.0;
                        let mut sol = LpSolution::empty(LpStatus::Unbounded);
                        sol.solve_time_s = start.elapsed().as_secs_f64();
                        return Some(PrimalSolveResult {
                            solution: sol,
                            primal_ray: Some(ray),
                            stats,
                        });
                    }
                } else if l.is_finite() {
                    x[j] = l;
                    col_status[j] = BasisStatus::AtLower;
                    rc[j] = self.orig_obj[j];
                } else if u.is_finite() {
                    x[j] = u;
                    col_status[j] = BasisStatus::AtUpper;
                    rc[j] = self.orig_obj[j];
                } else {
                    x[j] = 0.0;
                    col_status[j] = BasisStatus::Free;
                    rc[j] = self.orig_obj[j];
                }
            }
            let obj = self.eval_orig_obj(&x);
            let basis = Basis {
                col_status,
                row_status: Vec::new(),
                basic_vars: Vec::new(),
            };
            let sol = LpSolution {
                status: LpStatus::Optimal,
                obj,
                primal: x,
                dual: Vec::new(),
                reduced_costs: rc,
                basis: Some(basis),
                iterations: 0,
                solve_time_s: start.elapsed().as_secs_f64(),
            };
            return Some(PrimalSolveResult {
                solution: sol,
                primal_ray: None,
                stats,
            });
        }

        // 0 structural columns, m > 0 rows.
        if self.n_cols == 0 {
            let mut max_infeas = 0.0f64;
            for i in 0..self.n_rows {
                let viol = (self.orig_lower_row[i] - 0.0)
                    .max(0.0 - self.orig_upper_row[i])
                    .max(0.0);
                if viol > max_infeas {
                    max_infeas = viol;
                }
            }
            stats.max_primal_infeas = max_infeas;
            if max_infeas > self.config.feas_tol {
                let mut sol = LpSolution::empty(LpStatus::Infeasible);
                sol.solve_time_s = start.elapsed().as_secs_f64();
                return Some(PrimalSolveResult {
                    solution: sol,
                    primal_ray: None,
                    stats,
                });
            }
            let sol = LpSolution {
                status: LpStatus::Optimal,
                obj: self.orig_obj_offset,
                primal: Vec::new(),
                dual: vec![0.0; self.n_rows],
                reduced_costs: Vec::new(),
                basis: Some(Basis::all_logical(self.n_rows, 0)),
                iterations: 0,
                solve_time_s: start.elapsed().as_secs_f64(),
            };
            return Some(PrimalSolveResult {
                solution: sol,
                primal_ray: None,
                stats,
            });
        }

        None
    }

    // =========================================================================
    // Basis installation, factorization, and exact state recomputation
    // =========================================================================

    #[inline]
    fn default_nonbasic_status(&self, v: usize) -> (BasisStatus, f64) {
        let l = self.lower_work[v];
        let u = self.upper_work[v];
        if l.is_finite() && u.is_finite() {
            if (u - l).abs() <= 1e-15 {
                (BasisStatus::Fixed, l)
            } else if l.abs() <= u.abs() {
                (BasisStatus::AtLower, l)
            } else {
                (BasisStatus::AtUpper, u)
            }
        } else if l.is_finite() {
            (BasisStatus::AtLower, l)
        } else if u.is_finite() {
            (BasisStatus::AtUpper, u)
        } else {
            (BasisStatus::Free, 0.0)
        }
    }

    #[inline]
    fn normalize_nonbasic_status(&self, v: usize, desired: BasisStatus) -> (BasisStatus, f64) {
        let l = self.lower_work[v];
        let u = self.upper_work[v];
        if l.is_finite() && u.is_finite() && (u - l).abs() <= 1e-15 {
            return (BasisStatus::Fixed, l);
        }
        match desired {
            BasisStatus::AtLower if l.is_finite() => (BasisStatus::AtLower, l),
            BasisStatus::AtUpper if u.is_finite() => (BasisStatus::AtUpper, u),
            BasisStatus::Free if !l.is_finite() && !u.is_finite() => (BasisStatus::Free, 0.0),
            BasisStatus::Fixed if l.is_finite() => (BasisStatus::AtLower, l),
            _ => self.default_nonbasic_status(v),
        }
    }

    #[inline]
    fn status_to_flag(st: BasisStatus) -> u8 {
        match st {
            BasisStatus::Basic | BasisStatus::Fixed => FLAG_NONE,
            BasisStatus::AtLower => FLAG_AT_LOWER,
            BasisStatus::AtUpper => FLAG_AT_UPPER,
            BasisStatus::Free => FLAG_FREE,
        }
    }

    #[inline]
    fn set_nonbasic(&mut self, v: usize, st: BasisStatus, val: f64) {
        self.status[v] = st;
        self.nb_flags[v] = Self::status_to_flag(st);
        self.basic_pos[v] = -1;
        self.x_nonbasic[v] = val;
    }

    fn install_all_logical_basis(&mut self) {
        for j in 0..self.n_cols {
            let (st, x) = self.default_nonbasic_status(j);
            self.set_nonbasic(j, st, x);
        }
        for i in 0..self.n_rows {
            let v = self.n_cols + i;
            self.status[v] = BasisStatus::Basic;
            self.nb_flags[v] = FLAG_NONE;
            self.basic_pos[v] = i as i32;
            self.basic_vars[i] = v as u32;
            self.l_basic[i] = self.lower_work[v];
            self.u_basic[i] = self.upper_work[v];
            self.x_nonbasic[v] = 0.0;
        }
        self.basis_initialized = true;
        self.primal_dirty = true;
        self.dual_dirty = true;
        self.lu = None;
        self.reset_devex();
    }

    fn install_basis(&mut self, initial_basis: Option<&Basis>) {
        if let Some(b) = initial_basis {
            if b.is_valid(self.n_rows, self.n_cols) {
                let mut basic_vars = b.basic_vars.clone();
                if basic_vars.is_empty() {
                    basic_vars.reserve(self.n_rows);
                    for (j, &st) in b.col_status.iter().enumerate() {
                        if st == BasisStatus::Basic {
                            basic_vars.push(j as u32);
                        }
                    }
                    for (i, &st) in b.row_status.iter().enumerate() {
                        if st == BasisStatus::Basic {
                            basic_vars.push((self.n_cols + i) as u32);
                        }
                    }
                }
                if basic_vars.len() == self.n_rows {
                    self.basic_pos.fill(-1);
                    for j in 0..self.n_cols {
                        if b.col_status[j] != BasisStatus::Basic {
                            let (st, x) = self.normalize_nonbasic_status(j, b.col_status[j]);
                            self.set_nonbasic(j, st, x);
                        }
                    }
                    for i in 0..self.n_rows {
                        let v = self.n_cols + i;
                        if b.row_status[i] != BasisStatus::Basic {
                            let (st, x) = self.normalize_nonbasic_status(v, b.row_status[i]);
                            self.set_nonbasic(v, st, x);
                        }
                    }
                    for (p, &v_u32) in basic_vars.iter().enumerate() {
                        let v = v_u32 as usize;
                        self.status[v] = BasisStatus::Basic;
                        self.nb_flags[v] = FLAG_NONE;
                        self.basic_pos[v] = p as i32;
                        self.basic_vars[p] = v_u32;
                        self.l_basic[p] = self.lower_work[v];
                        self.u_basic[p] = self.upper_work[v];
                        self.x_nonbasic[v] = 0.0;
                    }
                    self.basis_initialized = true;
                    self.primal_dirty = true;
                    self.dual_dirty = true;
                    self.lu = None;
                    self.reset_devex();
                    return;
                }
            }
        }
        self.install_all_logical_basis();
    }

    fn reset_devex(&mut self) {
        for v in 0..self.n_total {
            self.devex_weights[v] = 1.0;
            self.in_ref_frame[v] = if self.status[v] == BasisStatus::Basic {
                0
            } else {
                1
            };
        }
        self.devex_pivots_since_reset = 0;
        self.devex_bad_weights = 0;
    }

    fn factorize_current_basis(&mut self, stats: &mut PrimalSimplexStats) -> Result<(), LuError> {
        let m = self.n_rows;
        for p in 0..m {
            let v = self.basic_vars[p] as usize;
            self.basis_cols_buf[p] = if v < self.n_cols {
                BasisCol::Structural(v)
            } else {
                BasisCol::Unit {
                    row: v - self.n_cols,
                    coeff: -1.0,
                }
            };
        }
        let a_view = CscView {
            m: self.csc.n_rows,
            n: self.csc.n_cols,
            col_ptr: &self.csc.col_ptr,
            row_idx: &self.csc.row_idx,
            values: &self.csc.values,
        };
        let factor = LuFactor::factorize_basis(m, &a_view, &self.basis_cols_buf, &self.config.lu_config)?;
        self.lu = Some(factor);
        stats.refactorizations += 1;
        Ok(())
    }

    /// Recomputes `x_basic` from `B x_B = -N x_N` using the current LU factorization.
    fn recompute_primal(&mut self) {
        self.rhs_buf.fill(0.0);
        for j in 0..self.n_cols {
            if self.status[j] != BasisStatus::Basic {
                let xj = self.x_nonbasic[j];
                if xj != 0.0 {
                    let (rows, vals) = self.csc.col(j);
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        self.rhs_buf[r as usize] -= v * xj;
                    }
                }
            }
        }
        for i in 0..self.n_rows {
            let v = self.n_cols + i;
            if self.status[v] != BasisStatus::Basic {
                let si = self.x_nonbasic[v];
                if si != 0.0 {
                    self.rhs_buf[i] += si;
                }
            }
        }
        let lu = self.lu.as_ref().expect("LU must exist before recompute_primal");
        lu.ftran_dense(&self.rhs_buf, &mut self.x_basic, &mut self.lu_ftran_work);
        self.primal_dirty = false;
    }

    /// Computes Phase I basic costs (`-1`, `0`, `+1`) and returns `(max_infeas, sum_infeas, n_infeas)`.
    fn compute_phase1_costs(&mut self, use_work_bounds: bool) -> (f64, f64, usize) {
        let tol = self.config.feas_tol;
        let mut max_infeas = 0.0f64;
        let mut sum_infeas = 0.0f64;
        let mut n_infeas = 0usize;
        for p in 0..self.n_rows {
            let v = self.basic_vars[p] as usize;
            let (l, u) = if use_work_bounds {
                (self.l_basic[p], self.u_basic[p])
            } else {
                (self.lower_orig[v], self.upper_orig[v])
            };
            let x = self.x_basic[p];
            if x < l - tol {
                let viol = l - x;
                self.phase1_cost[p] = -1.0;
                sum_infeas += viol;
                if viol > max_infeas {
                    max_infeas = viol;
                }
                n_infeas += 1;
            } else if x > u + tol {
                let viol = x - u;
                self.phase1_cost[p] = 1.0;
                sum_infeas += viol;
                if viol > max_infeas {
                    max_infeas = viol;
                }
                n_infeas += 1;
            } else {
                self.phase1_cost[p] = 0.0;
            }
        }
        (max_infeas, sum_infeas, n_infeas)
    }

    /// Computes `pi = B^{-T} c_B` and `reduced_costs` for Phase I (dynamic `phase1_cost`).
    fn recompute_phase1_duals(&mut self) {
        self.delta_c_idx.clear();
        self.delta_c_val.clear();
        for p in 0..self.n_rows {
            let c = self.phase1_cost[p];
            if c != 0.0 {
                self.delta_c_idx.push(p as u32);
                self.delta_c_val.push(c);
            }
        }
        let lu = self.lu.as_ref().expect("LU must exist");
        lu.btran_sparse(&self.delta_c_idx, &self.delta_c_val, &mut self.lu_btran_work);
        self.lu_btran_work.extract_dense(&mut self.pi);

        if self.lu_btran_work.is_sparse()
            && self.lu_btran_work.indices().len() * 8 < self.n_rows.max(1)
        {
            self.reduced_costs.fill(0.0);
            let pi_vals = self.lu_btran_work.values();
            for &i_u32 in self.lu_btran_work.indices() {
                let i = i_u32 as usize;
                let pi_i = pi_vals[i];
                if pi_i != 0.0 {
                    let lv = self.n_cols + i;
                    if self.status[lv] != BasisStatus::Basic {
                        self.reduced_costs[lv] = pi_i;
                    }
                    let (cols, vals) = self.csr.row(i);
                    for (&col_u32, &a_ij) in cols.iter().zip(vals.iter()) {
                        let c = col_u32 as usize;
                        if self.status[c] != BasisStatus::Basic {
                            self.reduced_costs[c] -= pi_i * a_ij;
                        }
                    }
                }
            }
        } else {
            for j in 0..self.n_cols {
                if self.status[j] == BasisStatus::Basic {
                    self.reduced_costs[j] = 0.0;
                } else {
                    let (rows, vals) = self.csc.col(j);
                    self.reduced_costs[j] = -nm_simd::sparse_dot_f64(rows, vals, &self.pi);
                }
            }
            for i in 0..self.n_rows {
                let lv = self.n_cols + i;
                if self.status[lv] == BasisStatus::Basic {
                    self.reduced_costs[lv] = 0.0;
                } else {
                    self.reduced_costs[lv] = self.pi[i];
                }
            }
        }
        self.dual_dirty = false;
    }

    /// Computes `pi = B^{-T} c_B` and `reduced_costs` for Phase II (true objective `cost`).
    fn recompute_phase2_duals(&mut self) {
        self.rhs_buf.fill(0.0);
        for p in 0..self.n_rows {
            let v = self.basic_vars[p] as usize;
            self.rhs_buf[p] = self.cost[v];
        }
        let lu = self.lu.as_ref().expect("LU must exist");
        lu.btran_dense(&self.rhs_buf, &mut self.pi, &mut self.lu_btran_work);

        for j in 0..self.n_cols {
            if self.status[j] == BasisStatus::Basic {
                self.reduced_costs[j] = 0.0;
            } else {
                let (rows, vals) = self.csc.col(j);
                let dot = nm_simd::sparse_dot_f64(rows, vals, &self.pi);
                self.reduced_costs[j] = self.cost[j] - dot;
            }
        }
        for i in 0..self.n_rows {
            let lv = self.n_cols + i;
            if self.status[lv] == BasisStatus::Basic {
                self.reduced_costs[lv] = 0.0;
            } else {
                self.reduced_costs[lv] = self.pi[i];
            }
        }
        self.dual_dirty = false;
    }

    // =========================================================================
    // Bound perturbation (anti-cycling)
    // =========================================================================

    fn activate_perturbation(&mut self, stats: &mut PrimalSimplexStats) {
        if self.perturbed {
            return;
        }
        let mag = self.config.perturb_scale.max(self.config.feas_tol * 2.0);
        for v in 0..self.n_total {
            let l = self.lower_orig[v];
            let u = self.upper_orig[v];
            let r1 = self.rng.gen_range_f64(0.5, 1.0);
            let r2 = self.rng.gen_range_f64(0.5, 1.0);
            if l.is_finite() {
                let eps = mag * (1.0 + l.abs()) * r1;
                self.lower_work[v] = l - eps;
            } else {
                self.lower_work[v] = l;
            }
            if u.is_finite() {
                let eps = mag * (1.0 + u.abs()) * r2;
                self.upper_work[v] = u + eps;
            } else {
                self.upper_work[v] = u;
            }
        }
        for p in 0..self.n_rows {
            let v = self.basic_vars[p] as usize;
            self.l_basic[p] = self.lower_work[v];
            self.u_basic[p] = self.upper_work[v];
        }
        self.perturbed = true;
        stats.perturbations += 1;
    }

    fn unperturb_bounds(&mut self) {
        if !self.perturbed {
            return;
        }
        self.lower_work.copy_from_slice(&self.lower_orig);
        self.upper_work.copy_from_slice(&self.upper_orig);
        for v in 0..self.n_total {
            if self.status[v] != BasisStatus::Basic {
                let (st, x) = self.normalize_nonbasic_status(v, self.status[v]);
                self.set_nonbasic(v, st, x);
            }
        }
        for p in 0..self.n_rows {
            let v = self.basic_vars[p] as usize;
            self.l_basic[p] = self.lower_work[v];
            self.u_basic[p] = self.upper_work[v];
        }
        self.perturbed = false;
        self.primal_dirty = true;
    }

    // =========================================================================
    // Pricing (Devex / Partial Devex / Dantzig / Bland)
    // =========================================================================

    #[inline]
    fn use_partial_pricing(&self) -> bool {
        match self.config.pricing {
            PricingStrategy::PartialDevex => true,
            PricingStrategy::Auto => self.n_total > self.config.partial_pricing_threshold,
            _ => false,
        }
    }

    /// Selects entering variable `(var_idx, dir_sign, d_q)` where `dir_sign * d_q < -tol`.
    fn select_entering(&mut self, tol: f64) -> Option<(usize, i8, f64)> {
        if self.bland_mode || self.config.pricing == PricingStrategy::Bland {
            return self.price_bland(tol);
        }
        if self.config.pricing == PricingStrategy::Dantzig {
            return self.price_dantzig(tol);
        }
        if self.use_partial_pricing() {
            return self.price_partial_devex(tol);
        }
        self.price_full_devex(tol)
    }

    fn price_bland(&self, tol: f64) -> Option<(usize, i8, f64)> {
        for v in 0..self.n_total {
            let f = self.nb_flags[v];
            if f == FLAG_NONE {
                continue;
            }
            let d = self.reduced_costs[v];
            if (f & FLAG_AT_LOWER) != 0 && d < -tol {
                return Some((v, 1, d));
            }
            if (f & FLAG_AT_UPPER) != 0 && d > tol {
                return Some((v, -1, d));
            }
        }
        None
    }

    fn price_dantzig(&self, tol: f64) -> Option<(usize, i8, f64)> {
        let mut best_v = usize::MAX;
        let mut best_dir = 0i8;
        let mut best_viol = tol;
        for v in 0..self.n_total {
            let f = self.nb_flags[v];
            if f == FLAG_NONE {
                continue;
            }
            let d = self.reduced_costs[v];
            if (f & FLAG_AT_LOWER) != 0 && -d > best_viol {
                best_viol = -d;
                best_v = v;
                best_dir = 1;
            } else if (f & FLAG_AT_UPPER) != 0 && d > best_viol {
                best_viol = d;
                best_v = v;
                best_dir = -1;
            }
        }
        if best_v == usize::MAX {
            None
        } else {
            Some((best_v, best_dir, self.reduced_costs[best_v]))
        }
    }

    fn price_devex_range(&self, start: usize, end: usize, tol: f64) -> Option<(usize, i8, f64)> {
        let mut best_v = usize::MAX;
        let mut best_dir = 0i8;
        let mut best_score = 0.0f64;

        let flags = &self.nb_flags;
        let rc = &self.reduced_costs;
        let weights = &self.devex_weights;

        for v in start..end {
            let f = flags[v];
            if f == FLAG_NONE {
                continue;
            }
            let d = rc[v];
            let (viol, dir) = if f == FLAG_AT_LOWER {
                if -d > tol {
                    (-d, 1i8)
                } else {
                    continue;
                }
            } else if f == FLAG_AT_UPPER {
                if d > tol {
                    (d, -1i8)
                } else {
                    continue;
                }
            } else {
                // Free variable: eligible in either direction, slight priority boost.
                if -d > tol {
                    (-d, 1i8)
                } else if d > tol {
                    (d, -1i8)
                } else {
                    continue;
                }
            };
            let w = weights[v].max(WEIGHT_FLOOR);
            let mut score = (viol * viol) / w;
            if f == FLAG_FREE {
                score *= 1.5;
            }
            if score > best_score {
                best_score = score;
                best_v = v;
                best_dir = dir;
            }
        }

        if best_v == usize::MAX {
            None
        } else {
            Some((best_v, best_dir, rc[best_v]))
        }
    }

    fn price_full_devex(&self, tol: f64) -> Option<(usize, i8, f64)> {
        self.price_devex_range(0, self.n_total, tol)
    }

    fn price_partial_devex(&mut self, tol: f64) -> Option<(usize, i8, f64)> {
        let n = self.n_total;
        let block = self.config.partial_block_size.max(64).min(n);
        let n_blocks = (n + block - 1) / block;
        let mut cur = self.partial_cursor % n_blocks;
        for _ in 0..n_blocks {
            let s = cur * block;
            let e = (s + block).min(n);
            let next = (cur + 1) % n_blocks;
            if let Some(hit) = self.price_devex_range(s, e, tol) {
                self.partial_cursor = next;
                return Some(hit);
            }
            cur = next;
        }
        None
    }

    // =========================================================================
    // FTRAN for entering column & Ratio Tests (Phase II and Phase I)
    // =========================================================================

    fn ftran_entering_col(&mut self, q: usize) {
        let lu = self.lu.as_ref().expect("LU must exist");
        if q < self.n_cols {
            let (rows, vals) = self.csc.col(q);
            lu.ftran_sparse(rows, vals, &mut self.lu_ftran_work);
        } else {
            let row = q - self.n_cols;
            lu.ftran_unit(row, -1.0, &mut self.lu_ftran_work);
        }
    }

    #[inline]
    fn entering_bound_flip_distance(&self, q: usize, dir_sign: i8) -> f64 {
        let l = self.lower_work[q];
        let u = self.upper_work[q];
        if dir_sign > 0 && u.is_finite() {
            (u - self.x_nonbasic[q]).max(0.0)
        } else if dir_sign < 0 && l.is_finite() {
            (self.x_nonbasic[q] - l).max(0.0)
        } else {
            f64::INFINITY
        }
    }

    /// Phase II primal ratio test: AVX-512 Harris two-pass (`nm_simd::primal_ratio_test_dense`)
    /// with bound-to-bound flip, plus exact Bland single-pass fallback when anti-cycling is active.
    fn ratio_test_phase2(&mut self, q: usize, dir_sign: i8, piv_tol: f64) -> RatioOutcome {
        let m = self.n_rows;
        let delta_max = self.entering_bound_flip_distance(q, dir_sign);
        let sign_f = dir_sign as f64;
        let alpha_vals = self.lu_ftran_work.values();

        if self.bland_mode {
            // Exact Bland single-pass ratio test: smallest basic_vars[p] among minimum ratio ties.
            let mut theta_min = f64::INFINITY;
            let mut best_p = usize::MAX;
            let mut best_var = u32::MAX;
            let mut best_leave_st = BasisStatus::AtLower;

            for p in 0..m {
                let d = sign_f * alpha_vals[p];
                let (eligible, slack, abs_d, lst) = if d > piv_tol && self.l_basic[p].is_finite() {
                    (true, (self.x_basic[p] - self.l_basic[p]).max(0.0), d, BasisStatus::AtLower)
                } else if d < -piv_tol && self.u_basic[p].is_finite() {
                    (true, (self.u_basic[p] - self.x_basic[p]).max(0.0), -d, BasisStatus::AtUpper)
                } else {
                    (false, 0.0, 0.0, BasisStatus::AtLower)
                };
                if eligible {
                    let ratio = slack / abs_d;
                    let bv = self.basic_vars[p];
                    if ratio < theta_min - 1e-12
                        || ((ratio - theta_min).abs() <= 1e-12 && bv < best_var)
                    {
                        theta_min = ratio;
                        best_p = p;
                        best_var = bv;
                        best_leave_st = lst;
                    }
                }
            }

            if delta_max.is_finite() && delta_max <= theta_min {
                return RatioOutcome::BoundFlip { step: delta_max };
            }
            if best_p == usize::MAX {
                return RatioOutcome::Unbounded;
            }
            let lst = if self.l_basic[best_p].is_finite()
                && self.u_basic[best_p].is_finite()
                && (self.u_basic[best_p] - self.l_basic[best_p]).abs() <= 1e-15
            {
                BasisStatus::Fixed
            } else {
                best_leave_st
            };
            return RatioOutcome::Pivot {
                leaving_pos: best_p,
                step: theta_min,
                leaving_status: lst,
                alpha_pq: alpha_vals[best_p],
            };
        }

        // Standard Harris Two-Pass Primal Ratio Test.
        // Hyper-sparse fast path when FTRAN output is very sparse; AVX-512 dense path otherwise.
        let use_sparse = self.lu_ftran_work.is_sparse()
            && self.lu_ftran_work.indices().len() * 8 < m;

        let res = if use_sparse {
            let idxs = self.lu_ftran_work.indices();
            let feas_tol = self.config.feas_tol;
            let mut theta_max = f64::INFINITY;
            let mut min_p = usize::MAX;

            for &p_u32 in idxs {
                let p = p_u32 as usize;
                let d = sign_f * alpha_vals[p];
                let (eligible, slack, abs_d) = if d > piv_tol && self.l_basic[p].is_finite() {
                    (true, self.x_basic[p] - self.l_basic[p], d)
                } else if d < -piv_tol && self.u_basic[p].is_finite() {
                    (true, self.u_basic[p] - self.x_basic[p], -d)
                } else {
                    (false, 0.0, 0.0)
                };
                if eligible {
                    let ratio = (slack + feas_tol).max(0.0) / abs_d;
                    if ratio < theta_max {
                        theta_max = ratio;
                        min_p = p;
                    }
                }
            }

            if min_p == usize::MAX {
                None
            } else {
                let mut best_p = usize::MAX;
                let mut best_abs_d = -1.0f64;
                for &p_u32 in idxs {
                    let p = p_u32 as usize;
                    let d = sign_f * alpha_vals[p];
                    let (eligible, slack, abs_d) = if d > piv_tol && self.l_basic[p].is_finite() {
                        (true, self.x_basic[p] - self.l_basic[p], d)
                    } else if d < -piv_tol && self.u_basic[p].is_finite() {
                        (true, self.u_basic[p] - self.x_basic[p], -d)
                    } else {
                        (false, 0.0, 0.0)
                    };
                    if eligible && slack <= theta_max * abs_d && abs_d > best_abs_d {
                        best_abs_d = abs_d;
                        best_p = p;
                    }
                }
                if best_p == usize::MAX {
                    best_p = min_p;
                }
                let piv_d = sign_f * alpha_vals[best_p];
                let slack = if piv_d > 0.0 {
                    self.x_basic[best_p] - self.l_basic[best_p]
                } else {
                    self.u_basic[best_p] - self.x_basic[best_p]
                };
                let step = (slack / piv_d.abs()).max(0.0);
                Some(nm_simd::RatioTestResult {
                    index: best_p,
                    step,
                    pivot: piv_d,
                    theta_max,
                })
            }
        } else {
            if dir_sign > 0 {
                nm_simd::primal_ratio_test_dense(
                    &self.x_basic,
                    &self.l_basic,
                    &self.u_basic,
                    alpha_vals,
                    piv_tol,
                    self.config.feas_tol,
                )
            } else {
                for p in 0..m {
                    self.dir_buf[p] = -alpha_vals[p];
                }
                nm_simd::primal_ratio_test_dense(
                    &self.x_basic,
                    &self.l_basic,
                    &self.u_basic,
                    &self.dir_buf,
                    piv_tol,
                    self.config.feas_tol,
                )
            }
        };

        match res {
            None => {
                if delta_max.is_finite() {
                    RatioOutcome::BoundFlip { step: delta_max }
                } else {
                    RatioOutcome::Unbounded
                }
            }
            Some(r) => {
                // Bound-to-bound flip if entering variable reaches its opposite bound
                // within the Harris relaxed step bound (preserves feasibility of all basic vars).
                if delta_max.is_finite() && delta_max <= r.theta_max {
                    return RatioOutcome::BoundFlip { step: delta_max };
                }
                let p = r.index;
                let lst = if self.l_basic[p].is_finite()
                    && self.u_basic[p].is_finite()
                    && (self.u_basic[p] - self.l_basic[p]).abs() <= 1e-15
                {
                    BasisStatus::Fixed
                } else if r.pivot > 0.0 {
                    BasisStatus::AtLower
                } else {
                    BasisStatus::AtUpper
                };
                RatioOutcome::Pivot {
                    leaving_pos: p,
                    step: r.step,
                    leaving_status: lst,
                    alpha_pq: alpha_vals[p],
                }
            }
        }
    }

    /// Phase I piecewise-linear convex ratio test minimizing sum of primal bound infeasibilities.
    /// Supports long steps crossing multiple infeasible rows into feasibility while keeping
    /// all currently feasible rows within Harris tolerance.
    fn ratio_test_phase1(
        &mut self,
        q: usize,
        dir_sign: i8,
        d_q: f64,
        piv_tol: f64,
    ) -> RatioOutcome {
        let m = self.n_rows;
        let sign_f = dir_sign as f64;
        let delta_max = self.entering_bound_flip_distance(q, dir_sign);
        let feas_tol = self.config.feas_tol;
        let alpha_vals = self.lu_ftran_work.values();
        let is_sparse = self.lu_ftran_work.is_sparse() && self.lu_ftran_work.indices().len() * 4 < m;

        // Pass 1: hard blocking bound (feasible vars hitting bounds + infeasible vars hitting opposite bound).
        let mut theta_hard_max = f64::INFINITY;
        let mut min_hard_p = usize::MAX;

        if is_sparse {
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                let d = sign_f * alpha_vals[p];
                let c1 = self.phase1_cost[p];
                let (eligible, slack, abs_d) = if d > piv_tol && c1 >= 0.0 && self.l_basic[p].is_finite() {
                    (true, self.x_basic[p] - self.l_basic[p], d)
                } else if d < -piv_tol && c1 <= 0.0 && self.u_basic[p].is_finite() {
                    (true, self.u_basic[p] - self.x_basic[p], -d)
                } else {
                    (false, 0.0, 0.0)
                };
                if eligible {
                    let ratio = (slack + feas_tol).max(0.0) / abs_d;
                    if ratio < theta_hard_max {
                        theta_hard_max = ratio;
                        min_hard_p = p;
                    }
                }
            }
        } else {
            for p in 0..m {
                let d = sign_f * alpha_vals[p];
                let c1 = self.phase1_cost[p];
                let (eligible, slack, abs_d) = if d > piv_tol && c1 >= 0.0 && self.l_basic[p].is_finite() {
                    (true, self.x_basic[p] - self.l_basic[p], d)
                } else if d < -piv_tol && c1 <= 0.0 && self.u_basic[p].is_finite() {
                    (true, self.u_basic[p] - self.x_basic[p], -d)
                } else {
                    (false, 0.0, 0.0)
                };
                if eligible {
                    let ratio = (slack + feas_tol).max(0.0) / abs_d;
                    if ratio < theta_hard_max {
                        theta_hard_max = ratio;
                        min_hard_p = p;
                    }
                }
            }
        }

        // Collect soft breakpoints (infeasible basic vars moving toward feasibility) with theta <= hard cap.
        let hard_cap = theta_hard_max.min(delta_max);
        self.soft_breaks.clear();
        if is_sparse {
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                let c1 = self.phase1_cost[p];
                if c1 == 0.0 {
                    continue;
                }
                let d = sign_f * alpha_vals[p];
                if c1 < 0.0 && d < -piv_tol {
                    let abs_d = -d;
                    let theta = (self.l_basic[p] - self.x_basic[p]).max(0.0) / abs_d;
                    if theta <= hard_cap {
                        self.soft_breaks.push((theta, p, abs_d, BasisStatus::AtLower));
                    }
                } else if c1 > 0.0 && d > piv_tol {
                    let abs_d = d;
                    let theta = (self.x_basic[p] - self.u_basic[p]).max(0.0) / abs_d;
                    if theta <= hard_cap {
                        self.soft_breaks.push((theta, p, abs_d, BasisStatus::AtUpper));
                    }
                }
            }
        } else {
            for p in 0..m {
                let c1 = self.phase1_cost[p];
                if c1 == 0.0 {
                    continue;
                }
                let d = sign_f * alpha_vals[p];
                if c1 < 0.0 && d < -piv_tol {
                    let abs_d = -d;
                    let theta = (self.l_basic[p] - self.x_basic[p]).max(0.0) / abs_d;
                    if theta <= hard_cap {
                        self.soft_breaks.push((theta, p, abs_d, BasisStatus::AtLower));
                    }
                } else if c1 > 0.0 && d > piv_tol {
                    let abs_d = d;
                    let theta = (self.x_basic[p] - self.u_basic[p]).max(0.0) / abs_d;
                    if theta <= hard_cap {
                        self.soft_breaks.push((theta, p, abs_d, BasisStatus::AtUpper));
                    }
                }
            }
        }

        // Sort soft breakpoints by step length ascending (break ties by larger |d|).
        if self.soft_breaks.len() > 1 {
            self.soft_breaks.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0).then_with(|| b.2.total_cmp(&a.2))
            });
        }

        // Walk soft breakpoints while Phase I slope F'(theta) remains negative.
        let mut slope = sign_f * d_q; // < 0
        if self.bland_mode {
            // In Bland mode take the first soft breakpoint if it beats the hard bound.
            if let Some(&(theta_s, p_s, _, lst)) = self.soft_breaks.first() {
                if theta_s < theta_hard_max && theta_s < delta_max {
                    let lst_final = if self.l_basic[p_s].is_finite()
                        && self.u_basic[p_s].is_finite()
                        && (self.u_basic[p_s] - self.l_basic[p_s]).abs() <= 1e-15
                    {
                        BasisStatus::Fixed
                    } else {
                        lst
                    };
                    return RatioOutcome::Pivot {
                        leaving_pos: p_s,
                        step: theta_s,
                        leaving_status: lst_final,
                        alpha_pq: alpha_vals[p_s],
                    };
                }
            }
        } else {
            for &(theta_s, p_s, abs_d, lst) in &self.soft_breaks {
                let is_eq = self.l_basic[p_s].is_finite()
                    && self.u_basic[p_s].is_finite()
                    && (self.u_basic[p_s] - self.l_basic[p_s]).abs() <= 1e-15;
                let slope_jump = if is_eq { 2.0 * abs_d } else { abs_d };
                let next_slope = slope + slope_jump;
                if next_slope >= -self.config.opt_tol || is_eq {
                    return RatioOutcome::Pivot {
                        leaving_pos: p_s,
                        step: theta_s,
                        leaving_status: if is_eq { BasisStatus::Fixed } else { lst },
                        alpha_pq: alpha_vals[p_s],
                    };
                }
                slope = next_slope;
            }
        }

        // Slope is still negative at hard_cap: check bound flip vs hard leaving pivot.
        if delta_max.is_finite() && delta_max <= theta_hard_max {
            return RatioOutcome::BoundFlip { step: delta_max };
        }

        if min_hard_p == usize::MAX {
            return RatioOutcome::Unbounded;
        }

        // Pass 2 on hard bounds: largest |d| within theta_hard_max (or smallest var in Bland mode).
        let mut best_p = usize::MAX;
        let mut best_metric = -1.0f64;
        let mut best_var = u32::MAX;
        let mut best_exact_ratio = f64::INFINITY;

        if is_sparse {
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                let d = sign_f * alpha_vals[p];
                let c1 = self.phase1_cost[p];
                let (eligible, slack, abs_d) = if d > piv_tol && c1 >= 0.0 && self.l_basic[p].is_finite() {
                    (true, self.x_basic[p] - self.l_basic[p], d)
                } else if d < -piv_tol && c1 <= 0.0 && self.u_basic[p].is_finite() {
                    (true, self.u_basic[p] - self.x_basic[p], -d)
                } else {
                    (false, 0.0, 0.0)
                };
                if !eligible {
                    continue;
                }
                if self.bland_mode {
                    let ratio = slack.max(0.0) / abs_d;
                    let bv = self.basic_vars[p];
                    if ratio < best_exact_ratio - 1e-12
                        || ((ratio - best_exact_ratio).abs() <= 1e-12 && bv < best_var)
                    {
                        best_exact_ratio = ratio;
                        best_var = bv;
                        best_p = p;
                    }
                } else if slack <= theta_hard_max * abs_d && abs_d > best_metric {
                    best_metric = abs_d;
                    best_p = p;
                }
            }
        } else {
            for p in 0..m {
                let d = sign_f * alpha_vals[p];
                let c1 = self.phase1_cost[p];
                let (eligible, slack, abs_d) = if d > piv_tol && c1 >= 0.0 && self.l_basic[p].is_finite() {
                    (true, self.x_basic[p] - self.l_basic[p], d)
                } else if d < -piv_tol && c1 <= 0.0 && self.u_basic[p].is_finite() {
                    (true, self.u_basic[p] - self.x_basic[p], -d)
                } else {
                    (false, 0.0, 0.0)
                };
                if !eligible {
                    continue;
                }
                if self.bland_mode {
                    let ratio = slack.max(0.0) / abs_d;
                    let bv = self.basic_vars[p];
                    if ratio < best_exact_ratio - 1e-12
                        || ((ratio - best_exact_ratio).abs() <= 1e-12 && bv < best_var)
                    {
                        best_exact_ratio = ratio;
                        best_var = bv;
                        best_p = p;
                    }
                } else if slack <= theta_hard_max * abs_d && abs_d > best_metric {
                    best_metric = abs_d;
                    best_p = p;
                }
            }
        }

        if best_p == usize::MAX {
            best_p = min_hard_p;
        }
        let d_piv = sign_f * alpha_vals[best_p];
        let slack = if d_piv > 0.0 {
            self.x_basic[best_p] - self.l_basic[best_p]
        } else {
            self.u_basic[best_p] - self.x_basic[best_p]
        };
        let step = (slack / d_piv.abs()).max(0.0);
        let lst = if self.l_basic[best_p].is_finite()
            && self.u_basic[best_p].is_finite()
            && (self.u_basic[best_p] - self.l_basic[best_p]).abs() <= 1e-15
        {
            BasisStatus::Fixed
        } else if d_piv > 0.0 {
            BasisStatus::AtLower
        } else {
            BasisStatus::AtUpper
        };

        RatioOutcome::Pivot {
            leaving_pos: best_p,
            step,
            leaving_status: lst,
            alpha_pq: alpha_vals[best_p],
        }
    }

    // =========================================================================
    // Pivot execution: BTRAN, pivot row, AVX-512 RC & Devex updates, FT update
    // =========================================================================

    /// Computes exact Devex weight for entering column `q` using current `lu_ftran_work` (`alpha_q`).
    fn compute_exact_devex_weight(&self, q: usize) -> f64 {
        let mut w = if self.in_ref_frame[q] != 0 { 1.0 } else { 0.0 };
        let vals = self.lu_ftran_work.values();
        if self.lu_ftran_work.is_sparse() {
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                let bv = self.basic_vars[p] as usize;
                if self.in_ref_frame[bv] != 0 {
                    let a = vals[p];
                    w += a * a;
                }
            }
        } else {
            for p in 0..self.n_rows {
                let bv = self.basic_vars[p] as usize;
                if self.in_ref_frame[bv] != 0 {
                    let a = vals[p];
                    w += a * a;
                }
            }
        }
        w.max(DEVEX_MIN_WEIGHT)
    }

    /// Updates `x_basic -= (dir_sign * step) * alpha_q`.
    fn update_x_basic(&mut self, dir_sign: i8, step: f64) {
        if step == 0.0 {
            return;
        }
        let scale = -(dir_sign as f64) * step;
        if self.lu_ftran_work.is_sparse()
            && self.lu_ftran_work.indices().len() * 4 < self.n_rows
        {
            let vals = self.lu_ftran_work.values();
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                self.x_basic[p] += scale * vals[p];
            }
        } else {
            nm_simd::axpy_f64(scale, self.lu_ftran_work.values(), &mut self.x_basic);
        }
    }

    /// Computes pivot row `row_p = rho_p^T [A | -I]` from `lu_btran_work` (`rho_p = B^{-T} e_p`).
    /// Returns `true` if `pivot_row_acc` holds the sparse pivot row, `false` if `pivot_row_dense` is populated.
    fn compute_pivot_row(&mut self, leaving_var: usize) -> bool {
        let rho_vals = self.lu_btran_work.values();
        let rho_sparse = self.lu_btran_work.is_sparse()
            && self.lu_btran_work.indices().len() * 8 < self.n_rows.max(1);

        if rho_sparse {
            self.pivot_row_acc.clear();
            for &i_u32 in self.lu_btran_work.indices() {
                let i = i_u32 as usize;
                let ri = rho_vals[i];
                if ri != 0.0 {
                    self.pivot_row_acc.add(self.n_cols + i, -ri);
                    let (cols, vals) = self.csr.row(i);
                    for (&c_u32, &a_ij) in cols.iter().zip(vals.iter()) {
                        self.pivot_row_acc.add(c_u32 as usize, ri * a_ij);
                    }
                }
            }
            // Ensure leaving variable has exact pivot-row entry 1.0.
            let cur_lv = self.pivot_row_acc.get(leaving_var);
            if cur_lv != 1.0 {
                self.pivot_row_acc.add(leaving_var, 1.0 - cur_lv);
            }
            if self.pivot_row_acc.nnz() * 6 < self.n_total {
                return true;
            }
            // Scatter sparse accumulator into dense buffer for AVX-512 updates.
            self.pivot_row_dense.fill(0.0);
            for &idx_u32 in self.pivot_row_acc.indices() {
                let idx = idx_u32 as usize;
                self.pivot_row_dense[idx] = self.pivot_row_acc.get(idx);
            }
            self.pivot_row_dense[leaving_var] = 1.0;
            return false;
        }

        // Dense rho_p path: accumulate row-wise via CSR (skipping zero rho_p entries).
        self.pivot_row_dense.fill(0.0);
        for i in 0..self.n_rows {
            let ri = rho_vals[i];
            if ri != 0.0 {
                self.pivot_row_dense[self.n_cols + i] = -ri;
                let (cols, vals) = self.csr.row(i);
                for (&c_u32, &a_ij) in cols.iter().zip(vals.iter()) {
                    self.pivot_row_dense[c_u32 as usize] += ri * a_ij;
                }
            }
        }
        self.pivot_row_dense[leaving_var] = 1.0;
        false
    }

    /// Computes `rho_p^T a_q` directly for Harris FTRAN-BTRAN pivot agreement verification.
    #[inline]
    fn btran_pivot_dot(&self, q: usize) -> f64 {
        let rho = self.lu_btran_work.values();
        if q < self.n_cols {
            let (rows, vals) = self.csc.col(q);
            nm_simd::sparse_dot_f64(rows, vals, rho)
        } else {
            -rho[q - self.n_cols]
        }
    }

    /// Applies incremental Phase I cost changes `delta_c_B` (already in `delta_c_idx` / `delta_c_val`)
    /// to `reduced_costs` via a single hyper-sparse BTRAN on the current `lu`.
    fn apply_phase1_delta_c(&mut self) {
        if self.delta_c_idx.is_empty() {
            return;
        }
        let lu = self.lu.as_ref().expect("LU must exist");
        lu.btran_sparse(&self.delta_c_idx, &self.delta_c_val, &mut self.lu_btran_work);
        let dpi_vals = self.lu_btran_work.values();
        if self.lu_btran_work.is_sparse()
            && self.lu_btran_work.indices().len() * 6 < self.n_rows.max(1)
        {
            for &i_u32 in self.lu_btran_work.indices() {
                let i = i_u32 as usize;
                let dpi = dpi_vals[i];
                if dpi != 0.0 {
                    let lv = self.n_cols + i;
                    if self.status[lv] != BasisStatus::Basic {
                        self.reduced_costs[lv] += dpi;
                    }
                    let (cols, vals) = self.csr.row(i);
                    for (&c_u32, &a_ij) in cols.iter().zip(vals.iter()) {
                        let c = c_u32 as usize;
                        if self.status[c] != BasisStatus::Basic {
                            self.reduced_costs[c] -= dpi * a_ij;
                        }
                    }
                }
            }
        } else {
            for i in 0..self.n_rows {
                let dpi = dpi_vals[i];
                if dpi != 0.0 {
                    let lv = self.n_cols + i;
                    if self.status[lv] != BasisStatus::Basic {
                        self.reduced_costs[lv] += dpi;
                    }
                    let (cols, vals) = self.csr.row(i);
                    for (&c_u32, &a_ij) in cols.iter().zip(vals.iter()) {
                        let c = c_u32 as usize;
                        if self.status[c] != BasisStatus::Basic {
                            self.reduced_costs[c] -= dpi * a_ij;
                        }
                    }
                }
            }
        }
    }

    /// Refreshes `phase1_cost` for basic positions after `x_basic` changed, collecting
    /// `delta_c_idx` / `delta_c_val` for all positions `k != skip_pos` whose Phase I cost flipped.
    fn collect_phase1_cost_changes(&mut self, skip_pos: Option<usize>) {
        self.delta_c_idx.clear();
        self.delta_c_val.clear();
        let tol = self.config.feas_tol;
        let check_all = !self.lu_ftran_work.is_sparse()
            || self.lu_ftran_work.indices().len() * 4 >= self.n_rows;

        if check_all {
            for p in 0..self.n_rows {
                if Some(p) == skip_pos {
                    continue;
                }
                let x = self.x_basic[p];
                let new_c = if x < self.l_basic[p] - tol {
                    -1.0
                } else if x > self.u_basic[p] + tol {
                    1.0
                } else {
                    0.0
                };
                let old_c = self.phase1_cost[p];
                if new_c != old_c {
                    self.phase1_cost[p] = new_c;
                    self.delta_c_idx.push(p as u32);
                    self.delta_c_val.push(new_c - old_c);
                }
            }
        } else {
            for &p_u32 in self.lu_ftran_work.indices() {
                let p = p_u32 as usize;
                if Some(p) == skip_pos {
                    continue;
                }
                let x = self.x_basic[p];
                let new_c = if x < self.l_basic[p] - tol {
                    -1.0
                } else if x > self.u_basic[p] + tol {
                    1.0
                } else {
                    0.0
                };
                let old_c = self.phase1_cost[p];
                if new_c != old_c {
                    self.phase1_cost[p] = new_c;
                    self.delta_c_idx.push(p as u32);
                    self.delta_c_val.push(new_c - old_c);
                }
            }
        }
    }

    // =========================================================================
    // Main Two-Phase Primal Simplex Driver
    // =========================================================================

    fn run_solve_loop(&mut self, start: Instant) -> PrimalSolveResult {
        let mut stats = PrimalSimplexStats {
            scaled: self.scaling.active,
            simd_backend: nm_simd::active_backend_name(),
            ..Default::default()
        };

        // Ensure LU factorization exists (repair singular warm-start basis if needed).
        if self.lu.is_none() {
            if self.factorize_current_basis(&mut stats).is_err() {
                self.install_all_logical_basis();
                if self.factorize_current_basis(&mut stats).is_err() {
                    return self.build_error_result(LpStatus::NumericalError, start, stats);
                }
            }
            self.primal_dirty = true;
            self.dual_dirty = true;
        }

        if self.primal_dirty {
            self.recompute_primal();
        }

        // Determine initial phase based on primal feasibility.
        let (max_inf, _, n_inf) = self.compute_phase1_costs(false);
        let mut in_phase1 = n_inf > 0 && max_inf > self.config.feas_tol;
        if in_phase1 {
            self.recompute_phase1_duals();
        } else if self.dual_dirty {
            self.recompute_phase2_duals();
        } else {
            // Recompute Phase II duals to ensure exact alignment with current cost.
            self.recompute_phase2_duals();
        }

        let mut total_iters = 0u64;
        let mut pivots_since_refactor = 0usize;
        let mut final_rechecks = 0usize;
        let mut numerical_retries = 0usize;
        let mut piv_tol_cur = self.config.pivot_tol;

        loop {
            // Check iteration and time limits.
            if total_iters >= self.config.max_iterations {
                return self.build_solution_result(LpStatus::IterationLimit, None, start, total_iters, stats);
            }
            if (total_iters & 63) == 0 && self.config.time_limit_s.is_finite() {
                if start.elapsed().as_secs_f64() >= self.config.time_limit_s {
                    return self.build_solution_result(LpStatus::TimeLimit, None, start, total_iters, stats);
                }
            }

            // In Phase I, check if we have achieved primal feasibility.
            if in_phase1 {
                let (m_inf, _, count_inf) = self.compute_phase1_costs(true);
                if count_inf == 0 || m_inf <= self.config.feas_tol {
                    if self.perturbed {
                        self.unperturb_bounds();
                        if self.factorize_current_basis(&mut stats).is_err() {
                            return self.build_error_result(LpStatus::NumericalError, start, stats);
                        }
                        pivots_since_refactor = 0;
                        self.recompute_primal();
                        let (m_inf_orig, _, count_orig) = self.compute_phase1_costs(false);
                        if count_orig > 0 && m_inf_orig > self.config.feas_tol {
                            self.recompute_phase1_duals();
                            continue;
                        }
                    }
                    // Clean handoff Phase I -> Phase II!
                    in_phase1 = false;
                    self.degenerate_streak = 0;
                    if self.config.pricing != PricingStrategy::Bland {
                        self.bland_mode = false;
                    }
                    self.recompute_phase2_duals();
                }
            }

            // 1. Price entering variable.
            let entering = self.select_entering(self.config.opt_tol);
            let (q, dir_sign, d_q) = match entering {
                Some(e) => e,
                None => {
                    // Candidate termination! Verify on unperturbed, freshly factorized basis.
                    let had_perturbation = self.perturbed;
                    if self.perturbed {
                        self.unperturb_bounds();
                    }
                    let need_fresh = had_perturbation
                        || pivots_since_refactor > 0
                        || self.lu.as_ref().map_or(true, |lu| lu.num_updates() > 0)
                        || self.primal_dirty;

                    if need_fresh && final_rechecks < MAX_FINAL_RECHECKS {
                        final_rechecks += 1;
                        if self.factorize_current_basis(&mut stats).is_err() {
                            return self.build_error_result(LpStatus::NumericalError, start, stats);
                        }
                        pivots_since_refactor = 0;
                        self.recompute_primal();
                        let (m_inf, _, count_inf) = self.compute_phase1_costs(false);
                        if count_inf > 0 && m_inf > self.config.feas_tol {
                            in_phase1 = true;
                            self.recompute_phase1_duals();
                            if self.select_entering(self.config.opt_tol).is_some() {
                                continue;
                            }
                            // Proven primal infeasible on fresh unperturbed basis!
                            stats.max_primal_infeas = m_inf;
                            return self.build_solution_result(
                                LpStatus::Infeasible,
                                None,
                                start,
                                total_iters,
                                stats,
                            );
                        } else {
                            in_phase1 = false;
                            self.recompute_phase2_duals();
                            if self.select_entering(self.config.opt_tol).is_some() {
                                continue;
                            }
                        }
                    } else if in_phase1 {
                        // Already fresh and unperturbed: verify Phase I infeasibility.
                        let (m_inf, _, count_inf) = self.compute_phase1_costs(false);
                        if count_inf > 0 && m_inf > self.config.feas_tol {
                            stats.max_primal_infeas = m_inf;
                            return self.build_solution_result(
                                LpStatus::Infeasible,
                                None,
                                start,
                                total_iters,
                                stats,
                            );
                        }
                        in_phase1 = false;
                        self.recompute_phase2_duals();
                        continue;
                    }

                    // Optimal on scaled problem! Ensure pi & reduced_costs are freshly computed.
                    self.recompute_phase2_duals();
                    return self.finalize_optimal(start, total_iters, stats);
                }
            };

            // Reset final recheck counter once we make real pivot attempts.
            final_rechecks = 0;

            // 2. FTRAN entering column: alpha_q = B^{-1} a_q.
            self.ftran_entering_col(q);

            // 3. Ratio test.
            let outcome = if in_phase1 {
                self.ratio_test_phase1(q, dir_sign, d_q, piv_tol_cur)
            } else {
                self.ratio_test_phase2(q, dir_sign, piv_tol_cur)
            };

            match outcome {
                RatioOutcome::Unbounded => {
                    // Guard against numerical drift or perturbation causing false unboundedness.
                    let was_dirty = self.perturbed
                        || pivots_since_refactor > 0
                        || self.lu.as_ref().map_or(true, |lu| lu.num_updates() > 0);
                    if was_dirty && numerical_retries < MAX_NUMERICAL_RETRIES {
                        numerical_retries += 1;
                        self.unperturb_bounds();
                        if self.factorize_current_basis(&mut stats).is_err() {
                            return self.build_error_result(LpStatus::NumericalError, start, stats);
                        }
                        pivots_since_refactor = 0;
                        self.recompute_primal();
                        let (m_inf, _, count_inf) = self.compute_phase1_costs(false);
                        in_phase1 = count_inf > 0 && m_inf > self.config.feas_tol;
                        if in_phase1 {
                            self.recompute_phase1_duals();
                        } else {
                            self.recompute_phase2_duals();
                        }
                        continue;
                    }
                    if in_phase1 {
                        // Phase I objective is bounded below by 0; try tightening pivot tol slightly.
                        if piv_tol_cur > 1e-12 && numerical_retries < MAX_NUMERICAL_RETRIES {
                            numerical_retries += 1;
                            piv_tol_cur *= 0.1;
                            continue;
                        }
                        return self.build_error_result(LpStatus::NumericalError, start, stats);
                    }
                    // Verify unboundedness with tighter pivot tolerance 1e-12 before declaring Unbounded.
                    if piv_tol_cur > 1e-12 {
                        let check = self.ratio_test_phase2(q, dir_sign, 1e-12);
                        if !matches!(check, RatioOutcome::Unbounded) {
                            piv_tol_cur = 1e-12;
                            continue;
                        }
                    }
                    // Extract exact unscaled primal ray!
                    let ray = self.extract_primal_ray(q, dir_sign);
                    return self.build_solution_result(
                        LpStatus::Unbounded,
                        Some(ray),
                        start,
                        total_iters,
                        stats,
                    );
                }

                RatioOutcome::BoundFlip { step } => {
                    // Bound-to-bound flip: no basis change, no LU update!
                    self.update_x_basic(dir_sign, step);
                    let new_st = if dir_sign > 0 {
                        BasisStatus::AtUpper
                    } else {
                        BasisStatus::AtLower
                    };
                    let new_x = if dir_sign > 0 {
                        self.upper_work[q]
                    } else {
                        self.lower_work[q]
                    };
                    self.set_nonbasic(q, new_st, new_x);

                    if in_phase1 {
                        self.collect_phase1_cost_changes(None);
                        self.apply_phase1_delta_c();
                    }

                    stats.bound_flips += 1;
                    total_iters += 1;
                    if in_phase1 {
                        stats.phase1_iters += 1;
                    } else {
                        stats.phase2_iters += 1;
                    }
                    if step > 1e-12 {
                        self.degenerate_streak = 0;
                        numerical_retries = 0;
                        piv_tol_cur = self.config.pivot_tol;
                    } else {
                        self.degenerate_streak += 1;
                    }
                    continue;
                }

                RatioOutcome::Pivot {
                    leaving_pos,
                    step,
                    leaving_status,
                    alpha_pq,
                } => {
                    let leaving_var = self.basic_vars[leaving_pos] as usize;

                    // 4. BTRAN for pivot row: rho_p = B^{-T} e_p.
                    {
                        let lu = self.lu.as_ref().expect("LU must exist");
                        lu.btran_unit(leaving_pos, 1.0, &mut self.lu_btran_work);
                    }

                    // Harris FTRAN-BTRAN pivot agreement check to catch LU numerical drift early!
                    let alpha_pq_btran = self.btran_pivot_dot(q);
                    let piv_scale = alpha_pq.abs().max(alpha_pq_btran.abs()).max(1.0);
                    let piv_err = (alpha_pq - alpha_pq_btran).abs();
                    if !alpha_pq.is_finite()
                        || !alpha_pq_btran.is_finite()
                        || piv_err > 1e-5 * piv_scale
                    {
                        let had_updates = pivots_since_refactor > 0
                            || self.lu.as_ref().map_or(false, |lu| lu.num_updates() > 0);
                        if had_updates && numerical_retries < MAX_NUMERICAL_RETRIES {
                            numerical_retries += 1;
                            if self.factorize_current_basis(&mut stats).is_err() {
                                return self.build_error_result(
                                    LpStatus::NumericalError,
                                    start,
                                    stats,
                                );
                            }
                            pivots_since_refactor = 0;
                            self.recompute_primal();
                            if in_phase1 {
                                self.compute_phase1_costs(true);
                                self.recompute_phase1_duals();
                            } else {
                                self.recompute_phase2_duals();
                            }
                            continue;
                        }
                    }

                    // 5. Compute exact Devex weight for entering column `q` before mutating basis.
                    let exact_w_q = self.compute_exact_devex_weight(q);
                    let stored_w_q = self.devex_weights[q];
                    if exact_w_q > 4.0 * stored_w_q || stored_w_q > 4.0 * exact_w_q {
                        self.devex_bad_weights += 1;
                    }

                    // 6. Compute pivot row `row_p = rho_p^T [A | -I]`.
                    let row_is_sparse = self.compute_pivot_row(leaving_var);

                    // 7. Update primal values: x_basic -= (dir_sign * step) * alpha_q, x_q += dir_sign * step.
                    self.update_x_basic(dir_sign, step);
                    let x_q_new = self.x_nonbasic[q] + (dir_sign as f64) * step;
                    let x_leave_new = match leaving_status {
                        BasisStatus::AtLower | BasisStatus::Fixed => self.lower_work[leaving_var],
                        BasisStatus::AtUpper => self.upper_work[leaving_var],
                        BasisStatus::Free => 0.0,
                        BasisStatus::Basic => unreachable!(),
                    };

                    let old_phase1_c_p = self.phase1_cost[leaving_pos];

                    // 8. Update LU factorization (Forrest-Tomlin / PFI) for column replacement.
                    let prev_q_status = self.status[q];
                    let prev_q_x = self.x_nonbasic[q];
                    let update_res = {
                        let lu = self.lu.as_mut().expect("LU must exist");
                        if q < self.n_cols {
                            let (rows, vals) = self.csc.col(q);
                            lu.update(leaving_pos, rows, vals, &mut self.lu_update_work)
                        } else {
                            let r_arr = [(q - self.n_cols) as u32];
                            let v_arr = [-1.0f64];
                            lu.update(leaving_pos, &r_arr, &v_arr, &mut self.lu_update_work)
                        }
                    };

                    // Commit basis swap in state vectors.
                    self.set_nonbasic(leaving_var, leaving_status, x_leave_new);
                    self.status[q] = BasisStatus::Basic;
                    self.nb_flags[q] = FLAG_NONE;
                    self.basic_pos[q] = leaving_pos as i32;
                    self.basic_vars[leaving_pos] = q as u32;
                    self.x_basic[leaving_pos] = x_q_new;
                    self.l_basic[leaving_pos] = self.lower_work[q];
                    self.u_basic[leaving_pos] = self.upper_work[q];
                    self.x_nonbasic[q] = 0.0;
                    self.phase1_cost[leaving_pos] = 0.0;

                    // 9. Update reduced costs and Devex weights (AVX-512 dense or sparse).
                    let rc_step = d_q / alpha_pq;
                    if row_is_sparse {
                        let idxs = self.pivot_row_acc.indices();
                        let vals_dense = self.pivot_row_acc.dense_values();
                        let nnz = idxs.len();
                        for k in 0..nnz {
                            self.pivot_row_dense[k] = vals_dense[idxs[k] as usize];
                        }
                        nm_simd::update_reduced_costs_sparse(
                            idxs,
                            &self.pivot_row_dense[..nnz],
                            &mut self.reduced_costs,
                            rc_step,
                        );
                        nm_simd::update_devex_weights_sparse(
                            idxs,
                            &self.pivot_row_dense[..nnz],
                            &mut self.devex_weights,
                            leaving_var,
                            alpha_pq,
                            exact_w_q,
                            DEVEX_MIN_WEIGHT,
                        );
                    } else {
                        nm_simd::update_reduced_costs_dense(
                            &mut self.reduced_costs,
                            &self.pivot_row_dense,
                            rc_step,
                        );
                        nm_simd::update_devex_weights_dense(
                            &mut self.devex_weights,
                            &self.pivot_row_dense,
                            leaving_var,
                            alpha_pq,
                            exact_w_q,
                            DEVEX_MIN_WEIGHT,
                        );
                    }

                    // Exact leaving & entering reduced costs.
                    self.reduced_costs[q] = 0.0;
                    if in_phase1 && old_phase1_c_p != 0.0 {
                        // Leaving var was infeasible in basis (cost = old_phase1_c_p) and is now feasible nonbasic (cost = 0).
                        self.reduced_costs[leaving_var] -= old_phase1_c_p;
                    }

                    // 10. Handle LU refactorization if update failed or monitor requested it.
                    pivots_since_refactor += 1;
                    let need_refactor = match update_res {
                        Ok(info) => {
                            info.needs_refactor
                                || pivots_since_refactor >= self.config.refactor_freq
                        }
                        Err(_) => true,
                    };

                    if need_refactor {
                        if self.factorize_current_basis(&mut stats).is_err() {
                            // Roll back singular pivot to previous valid basis and retry with tighter pivot tol.
                            self.set_nonbasic(q, prev_q_status, prev_q_x);
                            self.status[leaving_var] = BasisStatus::Basic;
                            self.nb_flags[leaving_var] = FLAG_NONE;
                            self.basic_pos[leaving_var] = leaving_pos as i32;
                            self.basic_vars[leaving_pos] = leaving_var as u32;
                            self.l_basic[leaving_pos] = self.lower_work[leaving_var];
                            self.u_basic[leaving_pos] = self.upper_work[leaving_var];
                            self.x_nonbasic[leaving_var] = 0.0;
                            if self.factorize_current_basis(&mut stats).is_err()
                                || numerical_retries >= MAX_NUMERICAL_RETRIES
                            {
                                return self.build_error_result(
                                    LpStatus::NumericalError,
                                    start,
                                    stats,
                                );
                            }
                            pivots_since_refactor = 0;
                            numerical_retries += 1;
                            piv_tol_cur = (piv_tol_cur * 10.0).min(1e-5);
                            self.recompute_primal();
                            if in_phase1 {
                                self.compute_phase1_costs(true);
                                self.recompute_phase1_duals();
                            } else {
                                self.recompute_phase2_duals();
                            }
                            continue;
                        }
                        pivots_since_refactor = 0;
                        self.recompute_primal();
                        if in_phase1 {
                            self.compute_phase1_costs(true);
                            self.recompute_phase1_duals();
                        } else {
                            // Check if numerical drift pushed a basic variable out of bounds.
                            let (m_inf, _, count_inf) = self.compute_phase1_costs(true);
                            if count_inf > 0 && m_inf > 10.0 * self.config.feas_tol {
                                in_phase1 = true;
                                self.recompute_phase1_duals();
                            } else {
                                self.recompute_phase2_duals();
                            }
                        }
                    } else if in_phase1 {
                        // Apply sparse incremental Phase I cost changes for any basic rows that crossed bounds.
                        self.collect_phase1_cost_changes(Some(leaving_pos));
                        self.apply_phase1_delta_c();
                    }

                    // 11. Devex reference framework maintenance.
                    self.devex_pivots_since_reset += 1;
                    let reset_interval = DEVEX_RESET_MIN_PIVOTS.max(self.n_rows);
                    if self.devex_bad_weights >= DEVEX_BAD_WEIGHT_LIMIT
                        || self.devex_pivots_since_reset >= reset_interval
                    {
                        self.reset_devex();
                        stats.devex_resets += 1;
                    }

                    // 12. Iteration accounting and anti-cycling tracking.
                    total_iters += 1;
                    if in_phase1 {
                        stats.phase1_iters += 1;
                    } else {
                        stats.phase2_iters += 1;
                    }
                    if self.bland_mode {
                        stats.bland_pivots += 1;
                    }

                    if step > 1e-11 {
                        self.degenerate_streak = 0;
                        numerical_retries = 0;
                        piv_tol_cur = self.config.pivot_tol;
                        if self.bland_mode && self.config.pricing != PricingStrategy::Bland {
                            if self.bland_iters_remaining == 0 {
                                self.bland_mode = false;
                            } else {
                                self.bland_iters_remaining -= 1;
                            }
                        }
                    } else {
                        self.degenerate_streak += 1;
                        if !self.perturbed
                            && self.config.perturb_trigger > 0
                            && self.degenerate_streak >= self.config.perturb_trigger
                            && !self.bland_mode
                        {
                            self.activate_perturbation(&mut stats);
                        } else if !self.bland_mode
                            && self.config.bland_trigger > 0
                            && self.degenerate_streak >= self.config.bland_trigger
                        {
                            self.bland_mode = true;
                            self.bland_iters_remaining = 20;
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Solution extraction, unscaling, verification, and unscaled polish
    // =========================================================================

    fn extract_unscaled_vectors(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut primal = vec![0.0; self.n_cols];
        for j in 0..self.n_cols {
            let p = self.basic_pos[j];
            let x_scaled = if p >= 0 {
                self.x_basic[p as usize]
            } else {
                self.x_nonbasic[j]
            };
            primal[j] = x_scaled * self.scaling.col_scale[j];
        }

        let sense_sign = self.orig_sense.sign();
        let mut dual = vec![0.0; self.n_rows];
        for i in 0..self.n_rows {
            dual[i] = sense_sign * self.pi[i] * self.scaling.row_scale[i];
        }

        let mut rc = vec![0.0; self.n_cols];
        for j in 0..self.n_cols {
            if self.status[j] == BasisStatus::Basic {
                rc[j] = 0.0;
            } else {
                rc[j] = sense_sign * self.reduced_costs[j] / self.scaling.col_scale[j];
            }
        }
        (primal, dual, rc)
    }

    fn extract_primal_ray(&self, q: usize, dir_sign: i8) -> Vec<f64> {
        let mut ray = vec![0.0; self.n_cols];
        let sign_f = dir_sign as f64;
        if q < self.n_cols {
            ray[q] = sign_f * self.scaling.col_scale[q];
        }
        let alpha = self.lu_ftran_work.values();
        for p in 0..self.n_rows {
            let v = self.basic_vars[p] as usize;
            if v < self.n_cols {
                ray[v] = -sign_f * alpha[p] * self.scaling.col_scale[v];
            }
        }
        ray
    }

    #[inline]
    fn eval_orig_obj(&self, primal: &[f64]) -> f64 {
        let mut sum = self.orig_obj_offset;
        for (&c, &x) in self.orig_obj.iter().zip(primal.iter()) {
            sum += c * x;
        }
        sum
    }

    /// Computes exact unscaled `(max_primal_infeas, max_dual_infeas)` on the original problem.
    fn compute_unscaled_errors(&self, primal: &[f64], dual: &[f64]) -> (f64, f64) {
        let mut max_p = 0.0f64;
        for j in 0..self.n_cols {
            let x = primal[j];
            let v = (self.orig_lower_col[j] - x)
                .max(x - self.orig_upper_col[j])
                .max(0.0);
            if v > max_p {
                max_p = v;
            }
        }
        let mut ax = vec![0.0; self.n_rows];
        self.orig_csc.mul_vec(primal, &mut ax);
        for i in 0..self.n_rows {
            let v = (self.orig_lower_row[i] - ax[i])
                .max(ax[i] - self.orig_upper_row[i])
                .max(0.0);
            if v > max_p {
                max_p = v;
            }
        }

        let sense_sign = self.orig_sense.sign();
        let mut max_d = 0.0f64;
        for j in 0..self.n_cols {
            let st = self.status[j];
            if st == BasisStatus::Basic || st == BasisStatus::Fixed {
                continue;
            }
            let (rows, vals) = self.orig_csc.col(j);
            let rc_min = sense_sign * (self.orig_obj[j] - nm_simd::sparse_dot_f64(rows, vals, dual));
            let viol = match st {
                BasisStatus::AtLower => (-rc_min).max(0.0),
                BasisStatus::AtUpper => rc_min.max(0.0),
                BasisStatus::Free => rc_min.abs(),
                BasisStatus::Basic | BasisStatus::Fixed => 0.0,
            };
            if viol > max_d {
                max_d = viol;
            }
        }
        for i in 0..self.n_rows {
            let st = self.status[self.n_cols + i];
            if st == BasisStatus::Basic || st == BasisStatus::Fixed {
                continue;
            }
            let pi_min = sense_sign * dual[i];
            let viol = match st {
                BasisStatus::AtLower => (-pi_min).max(0.0),
                BasisStatus::AtUpper => pi_min.max(0.0),
                BasisStatus::Free => pi_min.abs(),
                BasisStatus::Basic | BasisStatus::Fixed => 0.0,
            };
            if viol > max_d {
                max_d = viol;
            }
        }
        (max_p, max_d)
    }

    fn finalize_optimal(
        &mut self,
        start: Instant,
        total_iters: u64,
        mut stats: PrimalSimplexStats,
    ) -> PrimalSolveResult {
        let (primal, dual, rc) = self.extract_unscaled_vectors();
        let (max_p, max_d) = self.compute_unscaled_errors(&primal, &dual);

        // If scaling magnified a tiny scaled error past unscaled tolerances, polish directly on
        // the unscaled problem warm-started from our exact scaled optimal basis!
        if self.scaling.active
            && (max_p > self.config.feas_tol * 2.0 || max_d > self.config.opt_tol * 2.0)
        {
            let basis = self.current_basis();
            let mut unscaled_cfg = self.config.clone();
            unscaled_cfg.equilibrate = false;
            unscaled_cfg.max_iterations = self.config.max_iterations.saturating_sub(total_iters).max(1000);

            let orig_lp = LpProblem {
                name: String::new(),
                sense: self.orig_sense,
                obj_offset: self.orig_obj_offset,
                obj: self.orig_obj.clone(),
                lower: self.orig_lower_col.clone(),
                upper: self.orig_upper_col.clone(),
                row_sense: vec![nm_core::RowSense::Range; self.n_rows],
                rhs: self.orig_lower_row.clone(),
                range_val: (0..self.n_rows)
                    .map(|i| {
                        let l = self.orig_lower_row[i];
                        let u = self.orig_upper_row[i];
                        if l.is_finite() && u.is_finite() {
                            u - l
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                csc: self.orig_csc.clone(),
                csr: None,
                col_names: Vec::new(),
                row_names: Vec::new(),
            };
            let mut polish_lp = orig_lp;
            for i in 0..self.n_rows {
                let l = self.orig_lower_row[i];
                let u = self.orig_upper_row[i];
                if l.is_finite() && u.is_finite() {
                    if (u - l).abs() == 0.0 {
                        polish_lp.row_sense[i] = nm_core::RowSense::Eq;
                        polish_lp.rhs[i] = l;
                        polish_lp.range_val[i] = 0.0;
                    } else {
                        polish_lp.row_sense[i] = nm_core::RowSense::Range;
                        polish_lp.rhs[i] = l;
                        polish_lp.range_val[i] = u - l;
                    }
                } else if l.is_finite() {
                    polish_lp.row_sense[i] = nm_core::RowSense::Ge;
                    polish_lp.rhs[i] = l;
                    polish_lp.range_val[i] = 0.0;
                } else if u.is_finite() {
                    polish_lp.row_sense[i] = nm_core::RowSense::Le;
                    polish_lp.rhs[i] = u;
                    polish_lp.range_val[i] = 0.0;
                } else {
                    polish_lp.row_sense[i] = nm_core::RowSense::Le;
                    polish_lp.rhs[i] = 1e30;
                    polish_lp.range_val[i] = 0.0;
                }
            }

            if let Ok(mut polisher) = PrimalSimplexSolver::new(&polish_lp, unscaled_cfg) {
                let mut res = polisher.solve(Some(&basis));
                if res.solution.status == LpStatus::Optimal {
                    let polish_iters = res.solution.iterations;
                    if polish_iters > 0 {
                        if let Some(ref b) = res.solution.basis {
                            self.install_basis(Some(b));
                        }
                    }
                    res.solution.iterations = total_iters + polish_iters;
                    res.solution.solve_time_s = start.elapsed().as_secs_f64();
                    stats.unscaled_polish_iters = polish_iters;
                    stats.max_primal_infeas = res.stats.max_primal_infeas;
                    stats.max_dual_infeas = res.stats.max_dual_infeas;
                    stats.refactorizations += res.stats.refactorizations;
                    res.stats = stats;
                    return res;
                }
            }
        }

        stats.max_primal_infeas = max_p;
        stats.max_dual_infeas = max_d;
        let obj = self.eval_orig_obj(&primal);
        let sol = LpSolution {
            status: LpStatus::Optimal,
            obj,
            primal,
            dual,
            reduced_costs: rc,
            basis: Some(self.current_basis()),
            iterations: total_iters,
            solve_time_s: start.elapsed().as_secs_f64(),
        };
        PrimalSolveResult {
            solution: sol,
            primal_ray: None,
            stats,
        }
    }

    fn build_solution_result(
        &self,
        status: LpStatus,
        primal_ray: Option<Vec<f64>>,
        start: Instant,
        iterations: u64,
        mut stats: PrimalSimplexStats,
    ) -> PrimalSolveResult {
        let (primal, dual, rc) = self.extract_unscaled_vectors();
        let (max_p, max_d) = self.compute_unscaled_errors(&primal, &dual);
        stats.max_primal_infeas = max_p;
        stats.max_dual_infeas = max_d;
        let obj = match status {
            LpStatus::Optimal | LpStatus::IterationLimit | LpStatus::TimeLimit => {
                self.eval_orig_obj(&primal)
            }
            LpStatus::Unbounded => match self.orig_sense {
                Sense::Min => f64::NEG_INFINITY,
                Sense::Max => f64::INFINITY,
            },
            _ => f64::NAN,
        };
        let sol = LpSolution {
            status,
            obj,
            primal,
            dual,
            reduced_costs: rc,
            basis: Some(self.current_basis()),
            iterations,
            solve_time_s: start.elapsed().as_secs_f64(),
        };
        PrimalSolveResult {
            solution: sol,
            primal_ray,
            stats,
        }
    }

    fn build_error_result(
        &self,
        status: LpStatus,
        start: Instant,
        stats: PrimalSimplexStats,
    ) -> PrimalSolveResult {
        let mut sol = LpSolution::empty(status);
        sol.solve_time_s = start.elapsed().as_secs_f64();
        PrimalSolveResult {
            solution: sol,
            primal_ray: None,
            stats,
        }
    }
}
