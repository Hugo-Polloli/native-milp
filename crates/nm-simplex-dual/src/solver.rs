//! Gen 2 Roofline-Optimized AVX-512 Hyper-Sparse Dual Simplex Engine (`DualSimplexSolver`).

use std::time::{Duration, Instant};

use nm_core::{
    Basis, BasisStatus, CoreError, Cut, IndexedVec, LpProblem, LpSolution, LpStatus,
    Xoshiro256PlusPlus,
};
use nm_lu::{CscView, LuError, LuFactor, LuWorkspace};
use nm_simd::{
    FLAG_AT_LOWER, FLAG_AT_UPPER, FLAG_FREE, FLAG_NONE, WEIGHT_FLOOR, price_dual_steepest,
    primal_ratio_test_dense, update_devex_weights_dense, update_devex_weights_sparse,
    update_dse_weights_dense, update_dse_weights_sparse, update_reduced_costs_dense,
    update_reduced_costs_sparse,
};

use crate::bfrt::{BfrtWorkspace, dual_ratio_test_dense, dual_ratio_test_sparse};
use crate::crash::{build_crash_basis, build_logical_basis, default_nonbasic_status};
use crate::model::{InternalModel, NOT_BASIC};
use crate::price::compute_dense_pivot_row;
use crate::{
    BasisWithWeights, DualSimplexConfig, DualSimplexStats, DualStatus, FarkasRay, PricingStrategy,
    TableauRow,
};

/// Internal loop termination result for a single phase run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PhaseOutcome {
    Optimal,
    Infeasible,
    DualCutoff,
    IterationLimit,
    TimeLimit,
    NumericalError,
}

/// High-throughput, warm-startable AVX-512 Hyper-Sparse Dual Simplex Solver (Gen 2 v2).
#[derive(Debug, Clone)]
pub struct DualSimplexSolver {
    model: InternalModel,
    config: DualSimplexConfig,

    // Basis representation & status arrays (length n_vars = n_cols + n_rows, or m = n_rows).
    basic_vars: Vec<u32>,
    var_status: Vec<BasisStatus>,
    var_pos: Vec<u32>,
    flags: Vec<u8>,

    // Primal, dual, reduced cost, and steepest-edge arrays (all in scaled coordinates).
    x_val: Vec<f64>,
    x_basic: Vec<f64>,
    l_basic: Vec<f64>,
    u_basic: Vec<f64>,
    weights: Vec<f64>,
    pi: Vec<f64>,
    rc: Vec<f64>,

    // Active cost and bound views (swapped cleanly for Phase I P_aux, perturbation, or c=0 check).
    active_cost: Vec<f64>,
    active_lower: Vec<f64>,
    active_upper: Vec<f64>,
    current_obj: f64,
    is_perturbed: bool,
    perturbation_level: u32,
    pert_seed: u64,

    // LU factorization and preallocated zero-alloc hot workspaces.
    lu: LuFactor,
    lu_work_btran: LuWorkspace,
    lu_work_ftran: LuWorkspace,
    lu_work_v: LuWorkspace,
    lu_work_tau: LuWorkspace,
    lu_work_update: LuWorkspace,
    pivot_row_sparse: IndexedVec,
    pivot_row_indices: Vec<u32>,
    pivot_row_vals: Vec<f64>,
    pivot_row_dense: Vec<f64>,
    signed_rho_scratch: Vec<f64>,
    alpha_vals_scratch: Vec<f64>,
    tau_rhs_indices: Vec<u32>,
    tau_rhs_vals: Vec<f64>,
    rhs_scratch: Vec<f64>,
    col_rows_scratch: Vec<u32>,
    col_vals_scratch: Vec<f64>,
    basis_csc_col_ptr: Vec<usize>,
    basis_csc_row_idx: Vec<u32>,
    basis_csc_val: Vec<f64>,
    weights_remap_scratch: Vec<f64>,
    bfrt_work: BfrtWorkspace,

    // Incremental dirty flags, lazy-cleanup guards & solver telemetry.
    basis_dirty: bool,
    primal_dirty: bool,
    dual_dirty: bool,
    weights_dirty: bool,
    active_cost_dirty: bool,
    active_bounds_dirty: bool,
    duals_verified_feasible: bool,
    adaptive_devex_active: bool,
    incremental_bound_updates: usize,
    max_piv_err_since_refac: f64,
    bound_conflict_col: Option<usize>,
    last_farkas: Option<FarkasRay>,
    last_status: DualStatus,
    stats: DualSimplexStats,
}

impl DualSimplexSolver {
    /// Creates a new dual simplex solver from an `LpProblem` and configuration.
    pub fn new(lp: &LpProblem, mut config: DualSimplexConfig) -> Result<Self, CoreError> {
        let model = InternalModel::from_lp(lp, config.enable_scaling, config.scale_trigger)?;
        config.lu_config.max_updates = config.refactor_frequency.max(1);

        let m = model.n_rows;
        let n = model.n_cols;
        let total = model.n_vars();
        let init_basis = build_crash_basis(&model, config.crash);

        let mut basis_csc_col_ptr = Vec::with_capacity(m + 1);
        let mut basis_csc_row_idx = Vec::with_capacity(m * 4);
        let mut basis_csc_val = Vec::with_capacity(m * 4);
        model.mat.extract_basis_csc(
            &init_basis.basic_vars,
            &mut basis_csc_col_ptr,
            &mut basis_csc_row_idx,
            &mut basis_csc_val,
        );

        let view = CscView {
            m,
            n: m,
            col_ptr: &basis_csc_col_ptr,
            row_idx: &basis_csc_row_idx,
            values: &basis_csc_val,
        };
        let (basis, lu) = match LuFactor::factorize(&view, &config.lu_config) {
            Ok(f) => (init_basis, f),
            Err(_) => {
                let logical = build_logical_basis(&model);
                model.mat.extract_basis_csc(
                    &logical.basic_vars,
                    &mut basis_csc_col_ptr,
                    &mut basis_csc_row_idx,
                    &mut basis_csc_val,
                );
                let lview = CscView {
                    m,
                    n: m,
                    col_ptr: &basis_csc_col_ptr,
                    row_idx: &basis_csc_row_idx,
                    values: &basis_csc_val,
                };
                let f = LuFactor::factorize(&lview, &config.lu_config).map_err(|_| {
                    CoreError::InvalidMatrix {
                        reason: "failed to factorize all-logical basis",
                    }
                })?;
                (logical, f)
            }
        };

        let is_all_logical = basis.basic_vars.iter().enumerate().all(|(i, &bv)| bv == (n + i) as u32);
        let active_cost = model.cost.clone();
        let active_lower = model.lower.clone();
        let active_upper = model.upper.clone();

        let mut solver = Self {
            model,
            config,
            basic_vars: vec![0; m],
            var_status: vec![BasisStatus::AtLower; total],
            var_pos: vec![NOT_BASIC; total],
            flags: vec![FLAG_NONE; total],
            x_val: vec![0.0; total],
            x_basic: vec![0.0; m],
            l_basic: vec![0.0; m],
            u_basic: vec![0.0; m],
            weights: vec![1.0; m],
            pi: vec![0.0; m],
            rc: vec![0.0; total],
            active_cost,
            active_lower,
            active_upper,
            current_obj: 0.0,
            is_perturbed: false,
            perturbation_level: 0,
            pert_seed: 0xD0A1_5100_2026_0001,
            lu,
            lu_work_btran: LuWorkspace::new(m),
            lu_work_ftran: LuWorkspace::new(m),
            lu_work_v: LuWorkspace::new(m),
            lu_work_tau: LuWorkspace::new(m),
            lu_work_update: LuWorkspace::new(m),
            pivot_row_sparse: IndexedVec::new(total),
            pivot_row_indices: Vec::with_capacity(total.min(512)),
            pivot_row_vals: Vec::with_capacity(total.min(512)),
            pivot_row_dense: vec![0.0; total],
            signed_rho_scratch: vec![0.0; m],
            alpha_vals_scratch: Vec::with_capacity(m.min(512)),
            tau_rhs_indices: Vec::with_capacity(m.min(512)),
            tau_rhs_vals: Vec::with_capacity(m.min(512)),
            rhs_scratch: vec![0.0; m],
            col_rows_scratch: Vec::with_capacity(64),
            col_vals_scratch: Vec::with_capacity(64),
            basis_csc_col_ptr,
            basis_csc_row_idx,
            basis_csc_val,
            weights_remap_scratch: Vec::with_capacity(m),
            bfrt_work: BfrtWorkspace::new(),
            basis_dirty: false,
            primal_dirty: true,
            dual_dirty: true,
            weights_dirty: !is_all_logical,
            active_cost_dirty: false,
            active_bounds_dirty: false,
            duals_verified_feasible: false,
            adaptive_devex_active: false,
            incremental_bound_updates: 0,
            max_piv_err_since_refac: 0.0,
            bound_conflict_col: None,
            last_farkas: None,
            last_status: DualStatus::Optimal,
            stats: DualSimplexStats::default(),
        };

        solver.install_basis_arrays(&basis);
        solver.bound_conflict_col = solver.find_bound_conflict();
        Ok(solver)
    }

    /// Creates a new solver initialized directly from a caller-provided warm-start `Basis`.
    pub fn from_basis(
        lp: &LpProblem,
        basis: &Basis,
        config: DualSimplexConfig,
    ) -> Result<Self, CoreError> {
        let mut solver = Self::new(lp, config)?;
        solver.set_basis(basis)?;
        Ok(solver)
    }

    /// Creates a new solver initialized from a warm-start `BasisWithWeights` snapshot
    /// (preserving parent DSE weights directly without tree-jump reset).
    pub fn from_basis_with_weights(
        lp: &LpProblem,
        snapshot: &BasisWithWeights,
        config: DualSimplexConfig,
    ) -> Result<Self, CoreError> {
        let mut solver = Self::new(lp, config)?;
        solver.set_basis_with_weights(snapshot)?;
        Ok(solver)
    }

    /// Returns a reference to the active solver configuration.
    #[inline]
    pub fn config(&self) -> &DualSimplexConfig {
        &self.config
    }

    /// Returns a mutable reference to the active solver configuration (e.g., to update `obj_limit`).
    #[inline]
    pub fn config_mut(&mut self) -> &mut DualSimplexConfig {
        &mut self.config
    }

    /// Sets or clears the dual objective cutoff limit (in original problem sense).
    #[inline]
    pub fn set_obj_limit(&mut self, obj_limit: Option<f64>) {
        self.config.obj_limit = obj_limit;
    }

    /// Returns the number of structural columns.
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.model.n_cols
    }

    /// Returns the current number of constraint rows (base rows + active cuts).
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.model.n_rows
    }

    /// Returns the number of original base LP rows (excluding added cuts).
    #[inline]
    pub fn base_n_rows(&self) -> usize {
        self.model.base_n_rows
    }

    /// Returns telemetry from the most recent `solve()` call.
    #[inline]
    pub fn stats(&self) -> &DualSimplexStats {
        &self.stats
    }

    /// Returns the detailed termination status from the most recent `solve()` call.
    #[inline]
    pub fn last_status(&self) -> DualStatus {
        self.last_status
    }

    /// Returns the current simplex `Basis` snapshot (for B&B warm-starting).
    pub fn basis(&self) -> Basis {
        let n = self.model.n_cols;
        Basis {
            col_status: self.var_status[..n].to_vec(),
            row_status: self.var_status[n..].to_vec(),
            basic_vars: self.basic_vars.clone(),
        }
    }

    /// Returns the current simplex `Basis` paired with its DSE / Devex pricing weights.
    pub fn basis_with_weights(&self) -> BasisWithWeights {
        BasisWithWeights {
            basis: self.basis(),
            weights: self.weights.clone(),
        }
    }

    /// Returns a read-only slice of current DSE / Devex pricing weights (length `n_rows`).
    #[inline]
    pub fn dse_weights(&self) -> &[f64] {
        &self.weights
    }

    /// Installs caller-provided DSE / Devex pricing weights (must match `n_rows` and be finite).
    pub fn set_dse_weights(&mut self, weights: &[f64]) {
        if weights.len() == self.model.n_rows && weights.iter().all(|w| w.is_finite()) {
            for (dst, &w) in self.weights.iter_mut().zip(weights.iter()) {
                *dst = w.max(WEIGHT_FLOOR);
            }
            self.weights_dirty = false;
        }
    }

    /// Installs a warm-start `Basis` into the solver.
    ///
    /// v2 optimizations:
    /// - If `basis.basic_vars` matches the active basis and LU is clean, keeps LU, duals, reduced
    ///   costs, and DSE weights 100% intact (avoiding redundant refactorization on sibling nodes).
    /// - Otherwise, automatically remaps existing DSE weights onto every basic variable that was
    ///   already basic, eliminating the 1.4x-3.6x tree-jump iteration inflation!
    pub fn set_basis(&mut self, basis: &Basis) -> Result<(), CoreError> {
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        if !basis.is_valid(m, n) {
            return Err(CoreError::InvalidMatrix {
                reason: "warm-start basis failed validation for current LP dimensions",
            });
        }
        let mut owned = basis.clone();
        if owned.basic_vars.len() != m {
            owned.rebuild_basic_vars();
        }

        // Fast path: identical basic columns and clean unperturbed LU/duals -> keep LU, duals, rc, and DSE weights!
        if !self.basis_dirty
            && !self.dual_dirty
            && !self.is_perturbed
            && !self.active_cost_dirty
            && self.basic_vars == owned.basic_vars
        {
            let mut nonbasic_changed = false;
            for j in 0..n {
                let raw_st = owned.col_status[j];
                if raw_st != BasisStatus::Basic {
                    let st = sanitize_nonbasic_status(
                        raw_st,
                        self.model.lower[j],
                        self.model.upper[j],
                        self.rc[j],
                    );
                    let nv = nonbasic_value(st, self.model.lower[j], self.model.upper[j]);
                    if self.var_status[j] != st || self.x_val[j] != nv {
                        self.var_status[j] = st;
                        self.flags[j] = status_to_flag(st);
                        self.x_val[j] = nv;
                        nonbasic_changed = true;
                    }
                }
            }
            for i in 0..m {
                let v = n + i;
                let raw_st = owned.row_status[i];
                if raw_st != BasisStatus::Basic {
                    let st = sanitize_nonbasic_status(
                        raw_st,
                        self.model.lower[v],
                        self.model.upper[v],
                        self.rc[v],
                    );
                    let nv = nonbasic_value(st, self.model.lower[v], self.model.upper[v]);
                    if self.var_status[v] != st || self.x_val[v] != nv {
                        self.var_status[v] = st;
                        self.flags[v] = status_to_flag(st);
                        self.x_val[v] = nv;
                        nonbasic_changed = true;
                    }
                }
            }
            if nonbasic_changed {
                self.primal_dirty = true;
                self.duals_verified_feasible = false;
            }
            self.last_farkas = None;
            return Ok(());
        }

        // Preserve DSE weights on unchanged basic variables before overwriting basis arrays!
        let mut preserve_weights = false;
        if !self.weights_dirty && self.weights.len() == m && m > 0 {
            self.weights_remap_scratch.clear();
            self.weights_remap_scratch.reserve(m);
            let mut overlap = 0usize;
            for &bv in &owned.basic_vars {
                let old_pos = self.var_pos[bv as usize];
                if old_pos != NOT_BASIC {
                    let w = self.weights[old_pos as usize];
                    self.weights_remap_scratch.push(if w.is_finite() {
                        w.max(WEIGHT_FLOOR)
                    } else {
                        1.0
                    });
                    overlap += 1;
                } else {
                    self.weights_remap_scratch.push(1.0);
                }
            }
            if overlap * 2 >= m || (overlap > 0 && m > 256) {
                self.weights.copy_from_slice(&self.weights_remap_scratch);
                preserve_weights = true;
            }
        }

        self.install_basis_arrays(&owned);
        self.basis_dirty = true;
        self.primal_dirty = true;
        self.dual_dirty = true;
        self.weights_dirty = !preserve_weights;
        self.duals_verified_feasible = false;
        self.last_farkas = None;
        Ok(())
    }

    /// Installs a warm-start `BasisWithWeights` snapshot, restoring exact DSE / Devex weights.
    pub fn set_basis_with_weights(&mut self, snapshot: &BasisWithWeights) -> Result<(), CoreError> {
        self.set_basis(&snapshot.basis)?;
        if snapshot.weights.len() == self.model.n_rows
            && snapshot.weights.iter().all(|w| w.is_finite())
        {
            for (dst, &w) in self.weights.iter_mut().zip(snapshot.weights.iter()) {
                *dst = w.max(WEIGHT_FLOOR);
            }
            self.weights_dirty = false;
        }
        Ok(())
    }

    // =========================================================================
    // Incremental B&B Hooks: Bounds, Cuts, Tableau Rows, Farkas Rays
    // =========================================================================

    /// Modifies bounds of a single structural variable while preserving the current basis and LU.
    pub fn change_col_bound(&mut self, col: usize, new_lower: f64, new_upper: f64) {
        self.change_col_bounds(&[(col, new_lower, new_upper)]);
    }

    /// Batch-modifies bounds of structural variables `(col, new_lower, new_upper)` for fast B&B
    /// warm-start re-optimization.
    pub fn change_col_bounds(&mut self, changes: &[(usize, f64, f64)]) {
        if changes.is_empty() {
            return;
        }
        self.last_farkas = None;
        let feas_tol = self.config.tol.feas;
        let dual_tol = self.config.tol.opt;
        let mut nonbasic_deltas: Vec<(usize, f64)> = Vec::new();
        let mut large_delta = false;

        for &(col, lo_u, hi_u) in changes {
            debug_assert!(col < self.model.n_cols);
            self.model.set_col_bounds(col, lo_u, hi_u);
            let lo = self.model.lower[col];
            let hi = self.model.upper[col];
            self.active_lower[col] = lo;
            self.active_upper[col] = hi;

            if lo_u.is_nan() || hi_u.is_nan() || lo_u > hi_u + feas_tol {
                self.bound_conflict_col = Some(col);
                continue;
            }

            let st = self.var_status[col];
            if st == BasisStatus::Basic {
                let pos = self.var_pos[col] as usize;
                self.l_basic[pos] = lo;
                self.u_basic[pos] = hi;
            } else {
                let old_x = self.x_val[col];
                let d = self.rc[col];
                let new_st = default_nonbasic_status(lo, hi, d);
                let new_x = nonbasic_value(new_st, lo, hi);
                self.var_status[col] = new_st;
                self.flags[col] = status_to_flag(new_st);
                self.x_val[col] = new_x;
                if (new_st == BasisStatus::AtLower && d < -dual_tol)
                    || (new_st == BasisStatus::AtUpper && d > dual_tol)
                    || (new_st == BasisStatus::Free && d.abs() > dual_tol)
                {
                    self.duals_verified_feasible = false;
                }
                let dx = new_x - old_x;
                if dx != 0.0 {
                    if dx.abs() > 1e3 * (1.0 + old_x.abs()) || dx.abs() > 1e4 {
                        large_delta = true;
                    }
                    nonbasic_deltas.push((col, dx));
                }
            }
        }

        // Re-check whether an earlier bound conflict was resolved by subsequent bound relaxations.
        if let Some(c) = self.bound_conflict_col {
            if self.model.unscaled_lower[c] <= self.model.unscaled_upper[c] + feas_tol {
                self.bound_conflict_col = self.find_bound_conflict();
            }
        }

        if !nonbasic_deltas.is_empty() {
            if !self.basis_dirty
                && !self.primal_dirty
                && !large_delta
                && self.incremental_bound_updates < 16
                && nonbasic_deltas.len() <= 16
                && self.model.n_rows > 0
            {
                // Single combined FTRAN update: x_B -= B^{-1} (sum dx_j * A[:, j]).
                self.lu_work_tau.clear();
                for &(col, dx) in &nonbasic_deltas {
                    self.current_obj += self.rc[col] * dx;
                    self.model.mat.col_axpy(col, dx, self.lu_work_tau.values_mut());
                }
                self.lu_work_tau.set_dense();
                self.lu.ftran(&mut self.lu_work_tau);
                let delta_b = self.lu_work_tau.values();
                for i in 0..self.model.n_rows {
                    let nv = self.x_basic[i] - delta_b[i];
                    self.x_basic[i] = nv;
                    self.x_val[self.basic_vars[i] as usize] = nv;
                }
                self.incremental_bound_updates += 1;
            } else {
                self.primal_dirty = true;
            }
        }
    }

    /// Appends cutting planes as new rows whose logicals enter the basis immediately,
    /// preserving dual feasibility of all existing non-basic variables!
    ///
    /// Uses incremental O(nnz(cut)) cut CSC updates (zero full-matrix CSC rebuild!).
    pub fn add_cuts(&mut self, cuts: &[Cut]) -> usize {
        if cuts.is_empty() {
            return 0;
        }
        let old_m = self.model.n_rows;
        let n = self.model.n_cols;
        let added = self.model.append_cuts(cuts);
        let new_m = self.model.n_rows;
        let new_total = self.model.n_vars();

        // Extend state vectors for the new basic cut logicals.
        self.var_status.resize(new_total, BasisStatus::Basic);
        self.var_pos.resize(new_total, NOT_BASIC);
        self.flags.resize(new_total, FLAG_NONE);
        self.x_val.resize(new_total, 0.0);
        self.rc.resize(new_total, 0.0);
        self.active_cost.resize(new_total, 0.0);
        self.active_lower.resize(new_total, 0.0);
        self.active_upper.resize(new_total, 0.0);

        self.basic_vars.reserve(added);
        self.x_basic.reserve(added);
        self.l_basic.reserve(added);
        self.u_basic.reserve(added);
        self.weights.reserve(added);
        self.pi.resize(new_m, 0.0);

        for r in old_m..new_m {
            let v = n + r;
            let lo = self.model.lower[v];
            let hi = self.model.upper[v];
            self.active_lower[v] = lo;
            self.active_upper[v] = hi;
            self.var_status[v] = BasisStatus::Basic;
            self.var_pos[v] = r as u32;
            self.flags[v] = FLAG_NONE;
            self.rc[v] = 0.0;
            self.basic_vars.push(v as u32);
            self.l_basic.push(lo);
            self.u_basic.push(hi);
            self.weights.push(1.0);

            // Activity of the new cut at current x: s_r = a_r^T x.
            let (cols, vals) = self.model.mat.row(r);
            let mut act = 0.0f64;
            for (&c, &val) in cols.iter().zip(vals.iter()) {
                act = val.mul_add(self.x_val[c as usize], act);
            }
            self.x_val[v] = act;
            self.x_basic.push(act);
        }

        self.resize_workspaces(new_m, new_total);
        self.basis_dirty = true;
        self.last_farkas = None;
        added
    }

    /// Removes the last `count` added cuts (clamped to never remove base LP rows)
    /// in strict O(nnz(popped_cuts)) without rebuilding base CSC!
    pub fn pop_cuts(&mut self, count: usize) -> usize {
        let popped = self.model.pop_cuts(count);
        if popped == 0 {
            return 0;
        }
        let new_m = self.model.n_rows;
        let n = self.model.n_cols;
        let new_total = self.model.n_vars();

        // Keep only basic variables that still exist (< new_total) and preserve their weights!
        let mut kept_basic: Vec<u32> = Vec::with_capacity(new_m);
        let mut kept_weights: Vec<f64> = Vec::with_capacity(new_m);
        for (pos, &bv) in self.basic_vars.iter().enumerate() {
            if (bv as usize) < new_total {
                kept_basic.push(bv);
                kept_weights.push(self.weights[pos]);
            }
        }

        // Truncate variable-indexed vectors.
        self.var_status.truncate(new_total);
        self.var_pos.truncate(new_total);
        self.flags.truncate(new_total);
        self.x_val.truncate(new_total);
        self.rc.truncate(new_total);
        self.active_cost.truncate(new_total);
        self.active_lower.truncate(new_total);
        self.active_upper.truncate(new_total);

        // If any popped cut logical was non-basic, drop excess basic variables closest to bounds.
        let mut dropped_any = false;
        while kept_basic.len() > new_m {
            dropped_any = true;
            let mut drop_idx = kept_basic.len() - 1;
            let mut best_dist = f64::INFINITY;
            for (idx, &bv) in kept_basic.iter().enumerate() {
                let v = bv as usize;
                let x = self.x_val[v];
                let d_lo = if self.model.lower[v].is_finite() {
                    (x - self.model.lower[v]).abs()
                } else {
                    f64::INFINITY
                };
                let d_hi = if self.model.upper[v].is_finite() {
                    (self.model.upper[v] - x).abs()
                } else {
                    f64::INFINITY
                };
                let dist = d_lo.min(d_hi);
                if dist < best_dist {
                    best_dist = dist;
                    drop_idx = idx;
                }
            }
            let dropped = kept_basic.swap_remove(drop_idx) as usize;
            kept_weights.swap_remove(drop_idx);
            let st = default_nonbasic_status(
                self.model.lower[dropped],
                self.model.upper[dropped],
                self.rc[dropped],
            );
            self.var_status[dropped] = st;
            self.var_pos[dropped] = NOT_BASIC;
            self.flags[dropped] = status_to_flag(st);
            self.x_val[dropped] =
                nonbasic_value(st, self.model.lower[dropped], self.model.upper[dropped]);
        }

        // Rebuild basic arrays from `kept_basic`.
        self.basic_vars = kept_basic;
        self.weights = kept_weights;
        self.var_pos.fill(NOT_BASIC);
        self.x_basic.resize(new_m, 0.0);
        self.l_basic.resize(new_m, 0.0);
        self.u_basic.resize(new_m, 0.0);
        self.pi.resize(new_m, 0.0);
        for (pos, &bv) in self.basic_vars.iter().enumerate() {
            let v = bv as usize;
            self.var_status[v] = BasisStatus::Basic;
            self.var_pos[v] = pos as u32;
            self.flags[v] = FLAG_NONE;
            self.l_basic[pos] = self.model.lower[v];
            self.u_basic[pos] = self.model.upper[v];
        }
        for i in 0..new_m {
            let v = n + i;
            if self.var_status[v] != BasisStatus::Basic {
                self.flags[v] = status_to_flag(self.var_status[v]);
            }
        }

        self.resize_workspaces(new_m, new_total);
        self.basis_dirty = true;
        self.primal_dirty = true;
        self.dual_dirty = true;
        self.weights_dirty = dropped_any && new_m <= 256;
        self.duals_verified_feasible = false;
        self.last_farkas = None;
        popped
    }

    /// Extracts the exact simplex tableau row for basic row slot `basic_row_idx in 0..n_rows`
    /// in original **unscaled** coordinates (ready for GMI cut generation).
    pub fn extract_tableau_row(&mut self, basic_row_idx: usize) -> Option<TableauRow> {
        let m = self.model.n_rows;
        if basic_row_idx >= m {
            return None;
        }
        if self.basis_dirty && self.refactorize_current().is_err() {
            return None;
        }
        if self.primal_dirty {
            self.recompute_basic_primal();
        }

        let n = self.model.n_cols;
        let basic_var = self.basic_vars[basic_row_idx];
        let basic_scale = self.model.var_unscale(basic_var as usize);
        let basic_val = self.x_basic[basic_row_idx] * basic_scale;

        // Hyper-sparse BTRAN: B^T rho = e_{basic_row_idx}.
        self.lu.btran_unit(basic_row_idx, 1.0, &mut self.lu_work_btran);

        self.pivot_row_sparse.clear();
        if self.lu_work_btran.is_sparse() {
            let vals = self.lu_work_btran.values();
            for &r_u32 in self.lu_work_btran.indices() {
                let r = r_u32 as usize;
                let rho_r = vals[r];
                if rho_r == 0.0 {
                    continue;
                }
                let log_v = n + r;
                if self.var_status[log_v] != BasisStatus::Basic {
                    self.pivot_row_sparse.add(log_v, -rho_r);
                }
                let (cols, cvals) = self.model.mat.row(r);
                for (&c_u32, &av) in cols.iter().zip(cvals.iter()) {
                    let c = c_u32 as usize;
                    if self.var_status[c] != BasisStatus::Basic {
                        self.pivot_row_sparse.add(c, rho_r * av);
                    }
                }
            }
        } else {
            let vals = self.lu_work_btran.values();
            for r in 0..m {
                let rho_r = vals[r];
                if rho_r == 0.0 {
                    continue;
                }
                let log_v = n + r;
                if self.var_status[log_v] != BasisStatus::Basic {
                    self.pivot_row_sparse.add(log_v, -rho_r);
                }
                let (cols, cvals) = self.model.mat.row(r);
                for (&c_u32, &av) in cols.iter().zip(cvals.iter()) {
                    let c = c_u32 as usize;
                    if self.var_status[c] != BasisStatus::Basic {
                        self.pivot_row_sparse.add(c, rho_r * av);
                    }
                }
            }
        }

        self.pivot_row_sparse.sort_indices();
        let drop_tol = self.config.tol.zero;
        let mut nonbasic_vars = Vec::with_capacity(self.pivot_row_sparse.nnz());
        let mut nonbasic_coeffs = Vec::with_capacity(self.pivot_row_sparse.nnz());
        for (v_u32, alpha_s) in self.pivot_row_sparse.iter() {
            let v = v_u32 as usize;
            let unscaled_alpha = alpha_s * (basic_scale / self.model.var_unscale(v));
            // Keep entries that are non-negligible in scaled space even when unscaling by a
            // huge row scale (e.g. 1e16) makes |unscaled_alpha| <= drop_tol: dropping such a
            // logical slack corrupts the tableau row and can produce invalid GMI cuts.
            if (alpha_s.abs() > drop_tol || unscaled_alpha.abs() > drop_tol)
                && unscaled_alpha != 0.0
                && unscaled_alpha.is_finite()
            {
                nonbasic_vars.push(v_u32);
                nonbasic_coeffs.push(unscaled_alpha);
            }
        }

        Some(TableauRow {
            basic_var,
            basic_row: basic_row_idx,
            basic_val,
            nonbasic_vars,
            nonbasic_coeffs,
        })
    }

    /// Convenience helper: extracts the tableau row for a structural column `col` if it is basic.
    pub fn extract_tableau_row_for_col(&mut self, col: usize) -> Option<TableauRow> {
        if col >= self.model.n_cols {
            return None;
        }
        let pos = self.var_pos[col];
        if pos == NOT_BASIC {
            return None;
        }
        self.extract_tableau_row(pos as usize)
    }

    /// Returns the exact dual infeasibility certificate (Farkas ray) from the last infeasible solve.
    #[inline]
    pub fn extract_farkas_ray(&self) -> Option<&FarkasRay> {
        self.last_farkas.as_ref()
    }

    // =========================================================================
    // Main Solve Entry Points
    // =========================================================================

    /// Solves the current LP (warm-starting from the active basis) and returns `(DualStatus, LpSolution)`.
    pub fn solve_with_status(&mut self) -> (DualStatus, LpSolution) {
        let t0 = Instant::now();
        let deadline = Self::compute_deadline(t0, self.config.time_limit_s);
        self.stats = DualSimplexStats::default();
        self.last_farkas = None;
        self.perturbation_level = 0;

        if self.is_perturbed || self.active_cost_dirty {
            self.is_perturbed = false;
            self.active_cost.copy_from_slice(&self.model.cost);
            self.active_cost_dirty = false;
            self.dual_dirty = true;
            self.primal_dirty = true;
            self.duals_verified_feasible = false;
        }
        if self.active_bounds_dirty {
            self.active_lower.copy_from_slice(&self.model.lower);
            self.active_upper.copy_from_slice(&self.model.upper);
            self.active_bounds_dirty = false;
            self.primal_dirty = true;
            self.duals_verified_feasible = false;
        }

        if Self::deadline_exceeded(deadline) {
            self.last_status = DualStatus::TimeLimit;
            self.stats.solve_time_s = t0.elapsed().as_secs_f64();
            return (
                DualStatus::TimeLimit,
                self.build_solution_with_bound(DualStatus::TimeLimit, None),
            );
        }

        // 0. Check direct variable bound conflicts (O(1) cached check!) or trivial m == 0 / n == 0 cases.
        if let Some(col) = self.bound_conflict_col {
            if self.model.unscaled_lower[col].is_nan()
                || self.model.unscaled_upper[col].is_nan()
                || self.model.unscaled_lower[col]
                    > self.model.unscaled_upper[col] + self.config.tol.feas
            {
                self.last_farkas = Some(FarkasRay {
                    row_multipliers: vec![0.0; self.model.n_rows],
                    col_multipliers: vec![0.0; self.model.n_cols],
                    proof_value: self.model.unscaled_upper[col] - self.model.unscaled_lower[col],
                    bound_conflict_col: Some(col),
                });
                self.last_status = DualStatus::Infeasible;
                self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                let mut sol = LpSolution::empty(LpStatus::Infeasible);
                sol.solve_time_s = self.stats.solve_time_s;
                return (DualStatus::Infeasible, sol);
            } else {
                self.bound_conflict_col = self.find_bound_conflict();
            }
        }

        if self.model.n_rows == 0 {
            let status = self.solve_empty_rows();
            self.last_status = status;
            self.stats.solve_time_s = t0.elapsed().as_secs_f64();
            return (status, self.build_solution(status));
        }
        if self.model.n_cols == 0 {
            let status = self.solve_empty_cols();
            self.last_status = status;
            self.stats.solve_time_s = t0.elapsed().as_secs_f64();
            return (status, self.build_solution(status));
        }

        // 1. Ensure LU factorization and fresh duals/primals.
        if self.basis_dirty {
            if Self::deadline_exceeded(deadline) {
                self.last_status = DualStatus::TimeLimit;
                self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                return (
                    DualStatus::TimeLimit,
                    self.build_solution_with_bound(DualStatus::TimeLimit, None),
                );
            }
            if self.refactorize_or_repair().is_err() {
                self.last_status = DualStatus::NumericalError;
                self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                return (
                    DualStatus::NumericalError,
                    LpSolution::empty(LpStatus::NumericalError),
                );
            }
        }
        if self.dual_dirty {
            if Self::deadline_exceeded(deadline) {
                self.last_status = DualStatus::TimeLimit;
                self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                return (
                    DualStatus::TimeLimit,
                    self.build_solution_with_bound(DualStatus::TimeLimit, None),
                );
            }
            self.recompute_duals();
            self.duals_verified_feasible = false;
        }
        if self.weights_dirty {
            if !self.init_pricing_weights_with_deadline(deadline) {
                self.last_status = DualStatus::TimeLimit;
                self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                return (
                    DualStatus::TimeLimit,
                    self.build_solution_with_bound(DualStatus::TimeLimit, None),
                );
            }
        }

        // 2. Warm-start O(1) preamble bypass when duals are already verified feasible!
        if !self.duals_verified_feasible {
            let flipped_box = self.align_box_nonbasics_to_rc();
            if self.primal_dirty || flipped_box {
                self.recompute_basic_primal();
            }

            // 3. Check if starting basis is dual feasible; if not, run Dual Phase I (P_aux).
            if self.has_dual_infeasibility(self.config.tol.opt) {
                match self.run_dual_phase1(deadline) {
                    DualStatus::Optimal => {
                        self.duals_verified_feasible = true;
                    }
                    DualStatus::Unbounded => {
                        let disamb = self.disambiguate_dual_infeasible(deadline);
                        self.last_status = disamb;
                        self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                        return (disamb, self.build_solution_with_bound(disamb, None));
                    }
                    other => {
                        self.last_status = other;
                        self.stats.solve_time_s = t0.elapsed().as_secs_f64();
                        return (other, self.build_solution_with_bound(other, None));
                    }
                }
            } else {
                self.duals_verified_feasible = true;
            }
        } else if self.primal_dirty {
            self.recompute_basic_primal();
        }

        // 4. Dual Phase II (with guarded lazy clean-up verification and unscaled tolerance polish).
        let (final_status, phase2_dual_bound) = self.run_dual_phase2_with_cleanup(deadline);
        self.last_status = final_status;
        self.stats.solve_time_s = t0.elapsed().as_secs_f64();
        (
            final_status,
            self.build_solution_with_bound(final_status, phase2_dual_bound),
        )
    }

    /// Solves the current LP and returns `nm_core::LpSolution`.
    pub fn solve(&mut self) -> LpSolution {
        self.solve_with_status().1
    }

    // =========================================================================
    // Dual Phase I (Auxiliary Box Bounds P_aux) & Unbounded/Infeasible Disambiguation
    // =========================================================================

    fn run_dual_phase1(&mut self, deadline: Option<Instant>) -> DualStatus {
        let total = self.model.n_vars();
        for v in 0..total {
            let lo_fin = self.model.lower[v].is_finite();
            let hi_fin = self.model.upper[v].is_finite();
            let (al, au) = match (lo_fin, hi_fin) {
                (true, true) => (0.0, 0.0),
                (true, false) => (0.0, 1.0),
                (false, true) => (-1.0, 0.0),
                (false, false) => (-1.0, 1.0),
            };
            self.active_lower[v] = al;
            self.active_upper[v] = au;
        }
        self.active_bounds_dirty = true;
        if self.active_cost_dirty || self.is_perturbed {
            self.active_cost.copy_from_slice(&self.model.cost);
            self.active_cost_dirty = false;
            self.is_perturbed = false;
            self.perturbation_level = 0;
        }

        for v in 0..total {
            if self.var_status[v] != BasisStatus::Basic {
                let st = default_nonbasic_status(
                    self.active_lower[v],
                    self.active_upper[v],
                    self.rc[v],
                );
                self.var_status[v] = st;
                self.flags[v] = status_to_flag(st);
                self.x_val[v] = nonbasic_value(st, self.active_lower[v], self.active_upper[v]);
            }
        }
        self.recompute_basic_primal();

        let outcome = self.dual_simplex_loop(deadline, true, false);
        match outcome {
            PhaseOutcome::TimeLimit => {
                self.restore_original_bounds_and_costs();
                return DualStatus::TimeLimit;
            }
            PhaseOutcome::IterationLimit => {
                self.restore_original_bounds_and_costs();
                return DualStatus::IterationLimit;
            }
            PhaseOutcome::NumericalError => {
                self.restore_original_bounds_and_costs();
                return DualStatus::NumericalError;
            }
            PhaseOutcome::Infeasible | PhaseOutcome::DualCutoff => {
                if Self::deadline_exceeded(deadline) {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::TimeLimit;
                }
                self.is_perturbed = false;
                self.perturbation_level = 0;
                self.active_cost.copy_from_slice(&self.model.cost);
                self.active_cost_dirty = false;
                if self.refactorize_or_repair().is_err() {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::NumericalError;
                }
                self.recompute_duals();
                self.recompute_basic_primal();
                let retry = self.dual_simplex_loop(deadline, true, false);
                if retry == PhaseOutcome::TimeLimit {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::TimeLimit;
                }
                if retry == PhaseOutcome::IterationLimit {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::IterationLimit;
                }
                if retry != PhaseOutcome::Optimal {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::NumericalError;
                }
            }
            PhaseOutcome::Optimal => {}
        }

        // Remove any Phase I perturbation and refresh exact unperturbed duals and objective.
        if self.is_perturbed || self.lu.num_updates() > 0 {
            if Self::deadline_exceeded(deadline) {
                self.restore_original_bounds_and_costs();
                return DualStatus::TimeLimit;
            }
            self.is_perturbed = false;
            self.perturbation_level = 0;
            self.active_cost.copy_from_slice(&self.model.cost);
            self.active_cost_dirty = false;
            if self.lu.num_updates() > 0 {
                let _ = self.refactorize_or_repair();
            }
            self.recompute_duals();
            for v in 0..total {
                if self.var_status[v] != BasisStatus::Basic {
                    let st = default_nonbasic_status(
                        self.active_lower[v],
                        self.active_upper[v],
                        self.rc[v],
                    );
                    self.var_status[v] = st;
                    self.flags[v] = status_to_flag(st);
                    self.x_val[v] = nonbasic_value(st, self.active_lower[v], self.active_upper[v]);
                }
            }
            self.recompute_basic_primal();
            if price_dual_steepest(
                &self.x_basic,
                &self.l_basic,
                &self.u_basic,
                &self.weights,
                self.config.tol.feas,
            )
            .is_some()
            {
                let polish = self.dual_simplex_loop(deadline, true, false);
                if polish == PhaseOutcome::TimeLimit {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::TimeLimit;
                }
                if polish == PhaseOutcome::IterationLimit {
                    self.restore_original_bounds_and_costs();
                    return DualStatus::IterationLimit;
                }
            }
        }

        let mut z_aux = 0.0f64;
        for v in 0..total {
            if self.var_status[v] != BasisStatus::Basic {
                z_aux += self.rc[v] * self.x_val[v];
            }
        }

        self.restore_original_bounds_and_costs();

        let dual_tol = self.config.tol.opt;
        if z_aux < -dual_tol * 10.0 && self.has_dual_infeasibility(dual_tol) {
            return DualStatus::Unbounded;
        }

        for v in 0..total {
            if self.var_status[v] != BasisStatus::Basic {
                let st = default_nonbasic_status(
                    self.model.lower[v],
                    self.model.upper[v],
                    self.rc[v],
                );
                self.var_status[v] = st;
                self.flags[v] = status_to_flag(st);
                self.x_val[v] = nonbasic_value(st, self.model.lower[v], self.model.upper[v]);
            }
        }
        self.recompute_basic_primal();

        if self.has_dual_infeasibility(dual_tol * 10.0) {
            return DualStatus::Unbounded;
        }
        DualStatus::Optimal
    }

    fn disambiguate_dual_infeasible(&mut self, deadline: Option<Instant>) -> DualStatus {
        let total = self.model.n_vars();
        self.active_cost.fill(0.0);
        self.active_cost_dirty = true;
        self.active_lower.copy_from_slice(&self.model.lower);
        self.active_upper.copy_from_slice(&self.model.upper);
        self.active_bounds_dirty = false;
        self.is_perturbed = false;
        self.perturbation_level = 0;
        self.pi.fill(0.0);
        self.rc.fill(0.0);

        for v in 0..total {
            if self.var_status[v] != BasisStatus::Basic {
                let st = default_nonbasic_status(self.model.lower[v], self.model.upper[v], 0.0);
                self.var_status[v] = st;
                self.flags[v] = status_to_flag(st);
                self.x_val[v] = nonbasic_value(st, self.model.lower[v], self.model.upper[v]);
            }
        }
        self.recompute_basic_primal();

        let outcome = self.dual_simplex_loop(deadline, false, false);
        self.active_cost.copy_from_slice(&self.model.cost);
        self.active_cost_dirty = false;
        self.dual_dirty = true;
        self.primal_dirty = true;
        self.duals_verified_feasible = false;

        match outcome {
            PhaseOutcome::Optimal => DualStatus::Unbounded,
            PhaseOutcome::Infeasible => DualStatus::Infeasible,
            PhaseOutcome::TimeLimit => DualStatus::TimeLimit,
            PhaseOutcome::IterationLimit => DualStatus::IterationLimit,
            _ => DualStatus::NumericalError,
        }
    }

    // =========================================================================
    // Dual Phase II + Guarded Lazy End-of-Solve Clean-up Verification
    // =========================================================================

    fn run_dual_phase2_with_cleanup(&mut self, deadline: Option<Instant>) -> (DualStatus, Option<f64>) {
        let mut cleanup_rounds = 0usize;
        let max_cleanup_rounds = 8;

        loop {
            let allow_cutoff = self.config.obj_limit.is_some();
            let outcome = self.dual_simplex_loop(deadline, false, allow_cutoff);

            match outcome {
                PhaseOutcome::Infeasible => {
                    if self.lu.num_updates() > 0 || self.is_perturbed {
                        if Self::deadline_exceeded(deadline) {
                            let bound = self.compute_safe_unperturbed_dual_bound();
                            if self.is_perturbed || self.active_cost_dirty {
                                self.duals_verified_feasible = false;
                                self.dual_dirty = true;
                                self.primal_dirty = true;
                            }
                            return (DualStatus::TimeLimit, bound);
                        }
                        self.is_perturbed = false;
                        self.perturbation_level = 0;
                        self.active_cost.copy_from_slice(&self.model.cost);
                        self.active_cost_dirty = false;
                        if self.refactorize_or_repair().is_err() {
                            return (DualStatus::NumericalError, None);
                        }
                        self.recompute_duals();
                        self.align_box_nonbasics_to_rc();
                        self.recompute_basic_primal();
                        if self.has_valid_farkas_ray() {
                            self.duals_verified_feasible = false;
                            return (DualStatus::Infeasible, None);
                        }
                        cleanup_rounds += 1;
                        if cleanup_rounds <= max_cleanup_rounds {
                            if self.has_dual_infeasibility(self.config.tol.opt) {
                                match self.run_dual_phase1(deadline) {
                                    DualStatus::Optimal => {}
                                    DualStatus::Unbounded => {
                                        return (self.disambiguate_dual_infeasible(deadline), None);
                                    }
                                    other => return (other, None),
                                }
                            }
                            continue;
                        }
                    }
                    if self.has_valid_farkas_ray() {
                        self.duals_verified_feasible = false;
                        return (DualStatus::Infeasible, None);
                    }
                    self.last_farkas = None;
                    self.duals_verified_feasible = false;
                    return (DualStatus::NumericalError, None);
                }
                PhaseOutcome::DualCutoff => {
                    if self.verify_exact_dual_cutoff() {
                        self.stats.obj_limit_reached = true;
                        self.duals_verified_feasible =
                            !self.has_dual_infeasibility(self.config.tol.opt);
                        return (DualStatus::DualCutoff, None);
                    }
                    cleanup_rounds += 1;
                    if cleanup_rounds > max_cleanup_rounds {
                        let bound = self.compute_safe_unperturbed_dual_bound();
                        return (DualStatus::IterationLimit, bound);
                    }
                    continue;
                }
                PhaseOutcome::TimeLimit => {
                    let bound = self.compute_safe_unperturbed_dual_bound();
                    if self.is_perturbed || self.active_cost_dirty {
                        self.duals_verified_feasible = false;
                        self.dual_dirty = true;
                        self.primal_dirty = true;
                    }
                    return (DualStatus::TimeLimit, bound);
                }
                PhaseOutcome::IterationLimit => {
                    let bound = self.compute_safe_unperturbed_dual_bound();
                    if self.is_perturbed || self.active_cost_dirty {
                        self.duals_verified_feasible = false;
                        self.dual_dirty = true;
                        self.primal_dirty = true;
                    }
                    return (DualStatus::IterationLimit, bound);
                }
                PhaseOutcome::NumericalError => {
                    self.duals_verified_feasible = false;
                    self.dual_dirty = true;
                    self.primal_dirty = true;
                    return (DualStatus::NumericalError, None);
                }
                PhaseOutcome::Optimal => {
                    let was_perturbed = self.is_perturbed;
                    if was_perturbed {
                        self.is_perturbed = false;
                        self.perturbation_level = 0;
                        self.active_cost.copy_from_slice(&self.model.cost);
                        self.active_cost_dirty = false;
                    }

                    // Guarded Lazy End-of-Solve Cleanup:
                    // When unperturbed and the FT eta chain is short & numerically tight,
                    // verify unscaled primal & dual feasibility directly without a full
                    // refactorization + O(nnz) recompute! Falls through immediately on any drift.
                    let n_upd = self.lu.num_updates();
                    let lazy_eligible = !was_perturbed
                        && (n_upd == 0
                            || (!self.lu.needs_refactor()
                                && n_upd <= (self.config.refactor_frequency / 2)
                                && self.lu.stats().growth_factor <= 1e3
                                && self.max_piv_err_since_refac <= 1e-7));

                    if lazy_eligible {
                        let primal_ok =
                            self.max_unscaled_primal_infeas() <= self.config.tol.feas * 10.0;
                        let dual_ok =
                            self.max_unscaled_dual_infeas() <= self.config.tol.opt * 10.0;
                        if primal_ok && dual_ok {
                            self.duals_verified_feasible = true;
                            return (DualStatus::Optimal, None);
                        }
                    }

                    if Self::deadline_exceeded(deadline) {
                        let bound = self.compute_safe_unperturbed_dual_bound();
                        if was_perturbed {
                            self.duals_verified_feasible = false;
                            self.dual_dirty = true;
                            self.primal_dirty = true;
                        }
                        return (DualStatus::TimeLimit, bound);
                    }

                    // Full unperturbed cleanup: refactor if updates accumulated, recompute duals & primals.
                    if self.lu.num_updates() > 0 && self.refactorize_or_repair().is_err() {
                        return (DualStatus::NumericalError, None);
                    }
                    self.recompute_duals();
                    self.recompute_basic_primal();

                    let primal_ok =
                        self.max_unscaled_primal_infeas() <= self.config.tol.feas * 10.0;
                    let dual_ok = self.max_unscaled_dual_infeas() <= self.config.tol.opt * 10.0;

                    if primal_ok && dual_ok {
                        self.duals_verified_feasible = true;
                        return (DualStatus::Optimal, None);
                    }

                    cleanup_rounds += 1;
                    if cleanup_rounds > max_cleanup_rounds {
                        if self.max_unscaled_primal_infeas() <= 1e-4
                            && self.max_unscaled_dual_infeas() <= 1e-4
                        {
                            self.duals_verified_feasible = true;
                            return (DualStatus::Optimal, None);
                        }
                        return (DualStatus::NumericalError, None);
                    }

                    if !dual_ok {
                        // Step A: If already primal feasible (typical right after unperturbing!),
                        // run Primal Simplex clean-up FIRST so we stay at the primal-feasible
                        // optimal vertex instead of flipping box variables and destroying primal
                        // feasibility!
                        if self.max_unscaled_primal_infeas() <= self.config.tol.feas * 10.0 {
                            match self.run_primal_cleanup(deadline, 2_000) {
                                DualStatus::Optimal => {
                                    if self.lu.num_updates() > 0 {
                                        let _ = self.refactorize_or_repair();
                                        self.recompute_duals();
                                        self.recompute_basic_primal();
                                    }
                                    if self.max_unscaled_primal_infeas()
                                        <= self.config.tol.feas * 10.0
                                        && self.max_unscaled_dual_infeas()
                                            <= self.config.tol.opt * 10.0
                                    {
                                        self.duals_verified_feasible = true;
                                        return (DualStatus::Optimal, None);
                                    }
                                }
                                DualStatus::Unbounded => return (DualStatus::Unbounded, None),
                                DualStatus::TimeLimit => {
                                    let bound = self.compute_safe_unperturbed_dual_bound();
                                    return (DualStatus::TimeLimit, bound);
                                }
                                _ => {}
                            }
                        }
                        // Step B: Flip any remaining box-bounded variables with wrong rc sign.
                        if self.has_dual_infeasibility(self.config.tol.opt) {
                            let flipped = self.align_box_nonbasics_to_rc();
                            if flipped {
                                self.recompute_basic_primal();
                            }
                            if self.has_dual_infeasibility(self.config.tol.opt) {
                                match self.run_dual_phase1(deadline) {
                                    DualStatus::Optimal => {}
                                    DualStatus::Unbounded => {
                                        return (self.disambiguate_dual_infeasible(deadline), None);
                                    }
                                    other => return (other, None),
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Hot Dual Simplex Iteration Loop (Zero Per-Iteration Heap Allocations)
    // =========================================================================

    fn dual_simplex_loop(
        &mut self,
        deadline: Option<Instant>,
        is_phase1: bool,
        allow_cutoff: bool,
    ) -> PhaseOutcome {
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        let feas_tol = self.config.tol.feas;
        let dual_tol = self.config.tol.opt;
        let base_piv_tol = self.config.tol.pivot;
        let zero_tol = self.config.tol.zero;
        let cutoff_int = if allow_cutoff {
            self.config.obj_limit.map(|lim| self.model.sense_sign * lim)
        } else {
            None
        };

        // Adaptive DSE -> Devex switching for tall bases with persistently dense tau-FTRAN.
        // Persisted across warm-start solves on the same solver instance!
        let mut active_pricing = if self.config.pricing == PricingStrategy::SteepestEdge
            && self.adaptive_devex_active
        {
            PricingStrategy::Devex
        } else {
            self.config.pricing
        };
        let allow_adaptive_devex =
            active_pricing == PricingStrategy::SteepestEdge && m >= 500 && n <= 3 * m;
        let mut tau_window_total: u32 = 0;
        let mut tau_window_dense: u32 = 0;

        let mut consecutive_degen: usize = 0;
        let mut consecutive_rejects: usize = 0;
        let mut dse_drift_count: usize = 0;
        let mut active_piv_tol = base_piv_tol;
        let mut loop_ticks: u64 = 0;

        loop {
            // 0. Iteration & time limit checks (every 16 ticks, including rejected pivots).
            if self.stats.total_iters >= self.config.max_iterations {
                return PhaseOutcome::IterationLimit;
            }
            if (loop_ticks & 15) == 0 && Self::deadline_exceeded(deadline) {
                return PhaseOutcome::TimeLimit;
            }
            loop_ticks += 1;

            // 1. Dual objective cutoff check.
            if let Some(lim_int) = cutoff_int {
                let margin = if self.is_perturbed {
                    1e-3 * lim_int.abs().max(1.0)
                } else {
                    dual_tol * 10.0
                };
                if self.current_obj > lim_int + margin {
                    return PhaseOutcome::DualCutoff;
                }
            }

            // 2. AVX-512 Dual Steepest-Edge / Devex / Dantzig pricing scan!
            let Some((leave_row, _score)) = price_dual_steepest(
                &self.x_basic,
                &self.l_basic,
                &self.u_basic,
                &self.weights,
                feas_tol,
            ) else {
                return PhaseOutcome::Optimal;
            };

            let x_p = self.x_basic[leave_row];
            let l_p = self.l_basic[leave_row];
            let u_p = self.u_basic[leave_row];
            let (delta_p, sign_leave, target_bound) = if x_p < l_p - feas_tol {
                (x_p - l_p, -1.0f64, l_p)
            } else {
                (x_p - u_p, 1.0f64, u_p)
            };
            let infeas_mag = delta_p.abs();

            // 3. Hyper-sparse BTRAN: solve B^T rho_p = e_{leave_row}.
            self.lu.btran_unit(leave_row, 1.0, &mut self.lu_work_btran);

            let rho_is_sparse = self.lu_work_btran.is_sparse();
            let rho_p_norm2 = if rho_is_sparse {
                self.stats.hyper_sparse_btrans += 1;
                let vals = self.lu_work_btran.values();
                let mut sum = 0.0f64;
                for &r in self.lu_work_btran.indices() {
                    let v = vals[r as usize];
                    sum = v.mul_add(v, sum);
                }
                sum
            } else {
                self.stats.dense_btrans += 1;
                let vals = self.lu_work_btran.values();
                nm_simd::dot_f64(vals, vals)
            };

            // Check DSE weight drift (HiGHS self-correction rule).
            if active_pricing == PricingStrategy::SteepestEdge {
                let w_p = self.weights[leave_row];
                if w_p < 0.25 * rho_p_norm2 || w_p > 4.0 * rho_p_norm2 {
                    self.weights[leave_row] = rho_p_norm2.max(WEIGHT_FLOOR);
                    dse_drift_count += 1;
                }
            }

            // 4. Hyper-sparse vs AVX-512 Dense PRICE (L1D CSC dot or branchless CSR scatter)
            //    + Division-Free AVX-512 Thresholded Bucket-BFRT!
            let use_sparse_price = rho_is_sparse && self.lu_work_btran.indices().len() * 8 < m;

            let ratio_outcome = if use_sparse_price {
                self.pivot_row_sparse.clear();
                let rho_vals = self.lu_work_btran.values();
                for &r_u32 in self.lu_work_btran.indices() {
                    let r = r_u32 as usize;
                    let w = sign_leave * rho_vals[r];
                    if w == 0.0 {
                        continue;
                    }
                    let log_v = n + r;
                    if self.var_status[log_v] != BasisStatus::Basic {
                        self.pivot_row_sparse.add(log_v, -w);
                    }
                    let (cols, cvals) = self.model.mat.row(r);
                    for (&c_u32, &av) in cols.iter().zip(cvals.iter()) {
                        let c = c_u32 as usize;
                        if self.var_status[c] != BasisStatus::Basic {
                            self.pivot_row_sparse.add(c, w * av);
                        }
                    }
                }

                let gather_tol = zero_tol.min(active_piv_tol * 0.01).min(1e-14);
                self.pivot_row_indices.clear();
                self.pivot_row_vals.clear();
                for (idx, val) in self.pivot_row_sparse.iter() {
                    if val.abs() > gather_tol {
                        self.pivot_row_indices.push(idx);
                        self.pivot_row_vals.push(val);
                    }
                }

                dual_ratio_test_sparse(
                    &self.pivot_row_indices,
                    &self.pivot_row_vals,
                    &self.rc,
                    &self.flags,
                    &self.active_lower,
                    &self.active_upper,
                    infeas_mag,
                    active_piv_tol,
                    dual_tol,
                    feas_tol,
                    self.config.enable_bfrt,
                    self.config.max_bfrt_flips_per_iter,
                    &mut self.bfrt_work,
                )
            } else {
                compute_dense_pivot_row(
                    m,
                    n,
                    sign_leave,
                    self.lu_work_btran.values(),
                    rho_is_sparse,
                    self.lu_work_btran.indices(),
                    &self.model.mat,
                    &self.basic_vars,
                    &self.var_status,
                    &mut self.signed_rho_scratch,
                    &mut self.pivot_row_dense,
                );

                dual_ratio_test_dense(
                    &self.pivot_row_dense,
                    &self.rc,
                    &self.flags,
                    &self.active_lower,
                    &self.active_upper,
                    infeas_mag,
                    active_piv_tol,
                    dual_tol,
                    feas_tol,
                    self.config.enable_bfrt,
                    self.config.max_bfrt_flips_per_iter,
                    &mut self.bfrt_work,
                )
            };

            let Some(outcome) = ratio_outcome else {
                if active_piv_tol > base_piv_tol {
                    active_piv_tol = base_piv_tol;
                    continue;
                }
                if !is_phase1 {
                    self.record_farkas_ray_from_btran(sign_leave);
                    if self.has_valid_farkas_ray() {
                        return PhaseOutcome::Infeasible;
                    }
                    self.last_farkas = None;
                    if self.lu.num_updates() > 0 {
                        if Self::deadline_exceeded(deadline) {
                            return PhaseOutcome::TimeLimit;
                        }
                        if self.refactorize_or_repair().is_err() {
                            return PhaseOutcome::NumericalError;
                        }
                        self.recompute_duals();
                        self.align_box_nonbasics_to_rc();
                        self.recompute_basic_primal();
                        continue;
                    }
                    if active_piv_tol > 1e-13 {
                        active_piv_tol = (active_piv_tol * 0.1).max(1e-13);
                        continue;
                    }
                    return PhaseOutcome::NumericalError;
                } else {
                    if active_piv_tol > 1e-13 {
                        active_piv_tol = (active_piv_tol * 0.1).max(1e-13);
                        continue;
                    }
                    return PhaseOutcome::Infeasible;
                }
            };

            let enter_var = outcome.entering_var;
            let theta = outcome.dual_step;
            let pivot_btran = sign_leave * outcome.signed_pivot;

            // 5. Split FTRAN saving `v = F * P * a_q` into `lu_work_v` for zero-redundancy LU update!
            self.ftran_var_col_with_v(enter_var);
            let pivot_ftran = self.lu_work_ftran.values()[leave_row];

            let piv_scale = pivot_ftran.abs().max(pivot_btran.abs()).max(1.0);
            let piv_err = (pivot_ftran - pivot_btran).abs();
            let rel_piv_err = piv_err / piv_scale;
            if rel_piv_err > self.max_piv_err_since_refac {
                self.max_piv_err_since_refac = rel_piv_err;
            }
            if !pivot_ftran.is_finite()
                || pivot_ftran.abs() < active_piv_tol * 0.5
                || piv_err > 1e-4 * piv_scale
            {
                if self.lu.num_updates() > 0 {
                    if Self::deadline_exceeded(deadline) {
                        return PhaseOutcome::TimeLimit;
                    }
                    if self.refactorize_or_repair().is_err() {
                        return PhaseOutcome::NumericalError;
                    }
                    self.recompute_duals();
                    self.recompute_basic_primal();
                    active_piv_tol = base_piv_tol;
                    continue;
                }
                consecutive_rejects += 1;
                if consecutive_rejects <= 4 && active_piv_tol < 1e-5 {
                    active_piv_tol *= 10.0;
                    continue;
                }
                if pivot_ftran.abs() < 1e-13 {
                    return PhaseOutcome::NumericalError;
                }
            }
            consecutive_rejects = 0;
            active_piv_tol = base_piv_tol;

            // 6. Apply BFRT bound flips BEFORE computing `tau` (both reuse `lu_work_tau` on old `B`!).
            let mut delta_p_eff = delta_p;
            if outcome.n_flips > 0 {
                self.apply_bfrt_flips(outcome.n_flips, leave_row, target_bound, &mut delta_p_eff);
                self.stats.bound_flips += outcome.n_flips as u64;
            }

            // 7. Compute DSE `tau = B^{-1} rho_p` into `lu_work_tau` BEFORE updating LU.
            if active_pricing == PricingStrategy::SteepestEdge {
                self.compute_dse_tau();
                if allow_adaptive_devex {
                    tau_window_total += 1;
                    if !self.lu_work_tau.is_sparse()
                        || self.lu_work_tau.indices().len() * 5 >= m
                    {
                        tau_window_dense += 1;
                    }
                    if tau_window_total == 32 {
                        if tau_window_dense >= 24 {
                            active_pricing = PricingStrategy::Devex;
                            self.adaptive_devex_active = true;
                        }
                        tau_window_total = 0;
                        tau_window_dense = 0;
                    }
                }
            }

            // 8. Update LU factorization via `update_ft_with_v`, reusing `v = F * P * a_q`!
            let update_res = self.lu.update_ft_with_v(
                leave_row,
                &self.lu_work_v,
                &mut self.lu_work_update,
            );
            let lu_needs_refactor = match update_res {
                Ok(info) => info.needs_refactor,
                Err(LuError::SingularUpdate { .. }) => {
                    if self.lu.num_updates() > 0 {
                        if Self::deadline_exceeded(deadline) {
                            return PhaseOutcome::TimeLimit;
                        }
                        if self.refactorize_or_repair().is_err() {
                            return PhaseOutcome::NumericalError;
                        }
                        self.recompute_duals();
                        self.align_box_nonbasics_to_rc();
                        self.recompute_basic_primal();
                        continue;
                    }
                    return PhaseOutcome::NumericalError;
                }
                Err(_) => return PhaseOutcome::NumericalError,
            };

            // 9. Update DSE / Devex weights using AVX-512 kernels!
            match active_pricing {
                PricingStrategy::SteepestEdge => {
                    if self.lu_work_ftran.is_sparse() {
                        self.gather_ftran_sparse_vals();
                        update_dse_weights_sparse(
                            self.lu_work_ftran.indices(),
                            &self.alpha_vals_scratch,
                            self.lu_work_tau.values(),
                            &mut self.weights,
                            leave_row,
                            pivot_ftran,
                            rho_p_norm2,
                            WEIGHT_FLOOR,
                        );
                    } else {
                        update_dse_weights_dense(
                            &mut self.weights,
                            self.lu_work_tau.values(),
                            self.lu_work_ftran.values(),
                            leave_row,
                            pivot_ftran,
                            rho_p_norm2,
                            WEIGHT_FLOOR,
                        );
                    }
                }
                PricingStrategy::Devex => {
                    let piv_w = self.weights[leave_row].max(1.0);
                    if self.lu_work_ftran.is_sparse() {
                        self.gather_ftran_sparse_vals();
                        update_devex_weights_sparse(
                            self.lu_work_ftran.indices(),
                            &self.alpha_vals_scratch,
                            &mut self.weights,
                            leave_row,
                            pivot_ftran,
                            piv_w,
                            WEIGHT_FLOOR,
                        );
                    } else {
                        update_devex_weights_dense(
                            &mut self.weights,
                            self.lu_work_ftran.values(),
                            leave_row,
                            pivot_ftran,
                            piv_w,
                            WEIGHT_FLOOR,
                        );
                    }
                }
                PricingStrategy::Dantzig => {}
            }

            // 10. Update basic primal solution `x_basic` & entering variable value.
            let leave_var = self.basic_vars[leave_row] as usize;
            let delta_x_q = delta_p_eff / pivot_ftran;
            let new_x_q = self.x_val[enter_var] + delta_x_q;

            if self.lu_work_ftran.is_sparse() {
                let a_vals = self.lu_work_ftran.values();
                for &i_u32 in self.lu_work_ftran.indices() {
                    let i = i_u32 as usize;
                    if i != leave_row {
                        let nv = self.x_basic[i] - delta_x_q * a_vals[i];
                        self.x_basic[i] = nv;
                        self.x_val[self.basic_vars[i] as usize] = nv;
                    }
                }
            } else {
                let a_vals = self.lu_work_ftran.values();
                for i in 0..m {
                    if i != leave_row {
                        let nv = self.x_basic[i] - delta_x_q * a_vals[i];
                        self.x_basic[i] = nv;
                        self.x_val[self.basic_vars[i] as usize] = nv;
                    }
                }
            }
            self.x_basic[leave_row] = new_x_q;
            self.x_val[enter_var] = new_x_q;
            self.x_val[leave_var] = target_bound;

            // 11. Update reduced costs `rc` and duals `pi` via AVX-512 kernels!
            let delta_obj = delta_p_eff.abs() * theta;
            if theta != 0.0 {
                if use_sparse_price {
                    update_reduced_costs_sparse(
                        &self.pivot_row_indices,
                        &self.pivot_row_vals,
                        &mut self.rc,
                        theta,
                    );
                } else {
                    update_reduced_costs_dense(&mut self.rc, &self.pivot_row_dense, theta);
                }
                let step_pi = sign_leave * theta;
                if rho_is_sparse {
                    let rvals = self.lu_work_btran.values();
                    for &r_u32 in self.lu_work_btran.indices() {
                        let r = r_u32 as usize;
                        self.pi[r] += step_pi * rvals[r];
                    }
                } else {
                    nm_simd::axpy_f64(step_pi, self.lu_work_btran.values(), &mut self.pi);
                }
                self.current_obj += delta_obj;
            }

            // 12. Commit basis swap (leaving `leave_var`, entering `enter_var` at slot `leave_row`).
            // Koberstein / HiGHS cost-shift invariant: if Harris tolerance let `enter_var` enter
            // with slightly negative slack (clamping theta to 0), shift `active_cost[enter_var]`
            // by `-rc[enter_var]` so `B_new^T pi = active_cost_B` stays exact across refactors.
            let resid_enter_rc = self.rc[enter_var];
            if resid_enter_rc.abs() > 1e-11 && resid_enter_rc.abs() <= 1e-2 {
                self.active_cost[enter_var] -= resid_enter_rc;
                self.is_perturbed = true;
                self.active_cost_dirty = true;
            }
            self.basic_vars[leave_row] = enter_var as u32;
            self.var_pos[enter_var] = leave_row as u32;
            self.var_pos[leave_var] = NOT_BASIC;
            self.var_status[enter_var] = BasisStatus::Basic;
            self.flags[enter_var] = FLAG_NONE;
            self.rc[enter_var] = 0.0;
            self.l_basic[leave_row] = self.active_lower[enter_var];
            self.u_basic[leave_row] = self.active_upper[enter_var];

            let leave_lo = self.active_lower[leave_var];
            let leave_hi = self.active_upper[leave_var];
            let leave_status = if leave_lo.is_finite()
                && leave_hi.is_finite()
                && (leave_hi - leave_lo).abs() <= 1e-14
            {
                BasisStatus::Fixed
            } else if sign_leave < 0.0 {
                BasisStatus::AtLower
            } else {
                BasisStatus::AtUpper
            };
            self.var_status[leave_var] = leave_status;
            self.flags[leave_var] = status_to_flag(leave_status);
            self.rc[leave_var] = -sign_leave * theta;

            // 13. Counters, zero-step BFRT-aware anti-cycling & scale-aware perturbation, refactorization.
            self.stats.total_iters += 1;
            if is_phase1 {
                self.stats.phase1_iters += 1;
            } else {
                self.stats.phase2_iters += 1;
            }

            if theta <= 1e-12 {
                consecutive_degen += 1;
                let trigger = if self.perturbation_level == 0 {
                    self.config.stall_perturbation_trigger
                } else {
                    (self.config.stall_perturbation_trigger * 40).max(500)
                };
                if self.config.enable_perturbation
                    && self.perturbation_level < 3
                    && consecutive_degen >= trigger
                {
                    self.apply_cost_perturbation();
                    consecutive_degen = 0;
                }
            } else {
                consecutive_degen = 0;
            }

            let need_refac = lu_needs_refactor
                || self.lu.num_updates() >= self.config.refactor_frequency
                || (self.stats.total_iters % 50 == 0
                    && self.check_primal_residual() > self.config.residual_refactor_tol);

            if need_refac {
                if Self::deadline_exceeded(deadline) {
                    return PhaseOutcome::TimeLimit;
                }
                if self.refactorize_or_repair().is_err() {
                    return PhaseOutcome::NumericalError;
                }
                self.recompute_duals();
                self.recompute_basic_primal();

                if active_pricing == PricingStrategy::SteepestEdge && dse_drift_count >= 10 {
                    if m <= 1024 {
                        if !self.reset_dse_weights_exact_with_deadline(deadline) {
                            return PhaseOutcome::TimeLimit;
                        }
                    } else {
                        self.weights.fill(1.0);
                    }
                    dse_drift_count = 0;
                } else if active_pricing == PricingStrategy::Devex
                    && self.stats.total_iters % 250 == 0
                {
                    self.weights.fill(1.0);
                }
            }

            if !self.x_basic[leave_row].is_finite() || !self.current_obj.is_finite() {
                if Self::deadline_exceeded(deadline) {
                    return PhaseOutcome::TimeLimit;
                }
                if self.refactorize_or_repair().is_err() {
                    return PhaseOutcome::NumericalError;
                }
                self.recompute_duals();
                self.recompute_basic_primal();
                if self.x_basic.iter().any(|v| !v.is_finite()) {
                    return PhaseOutcome::NumericalError;
                }
            }
        }
    }

    // =========================================================================
    // Primal Simplex Clean-up (for rare post-unperturbation dual infeasibility)
    // =========================================================================

    fn run_primal_cleanup(&mut self, deadline: Option<Instant>, max_iters: usize) -> DualStatus {
        let m = self.model.n_rows;
        let total = self.model.n_vars();
        let feas_tol = self.config.tol.feas;
        let dual_tol = self.config.tol.opt;
        let piv_tol = self.config.tol.pivot;
        let mut dir_vec = vec![0.0f64; m];

        for _ in 0..max_iters {
            if self.stats.total_iters >= self.config.max_iterations {
                return DualStatus::IterationLimit;
            }
            if Self::deadline_exceeded(deadline) {
                return DualStatus::TimeLimit;
            }

            let mut enter_var = usize::MAX;
            let mut best_viol = dual_tol;
            let mut dir_sign = 0.0f64;
            for v in 0..total {
                let d = self.rc[v];
                match self.var_status[v] {
                    BasisStatus::AtLower if d < -best_viol => {
                        best_viol = -d;
                        enter_var = v;
                        dir_sign = 1.0;
                    }
                    BasisStatus::AtUpper if d > best_viol => {
                        best_viol = d;
                        enter_var = v;
                        dir_sign = -1.0;
                    }
                    BasisStatus::Free if d.abs() > best_viol => {
                        best_viol = d.abs();
                        enter_var = v;
                        dir_sign = if d < 0.0 { 1.0 } else { -1.0 };
                    }
                    _ => {}
                }
            }

            if enter_var == usize::MAX {
                return DualStatus::Optimal;
            }

            self.ftran_var_col_with_v(enter_var);
            let a_vals = self.lu_work_ftran.values();
            for i in 0..m {
                dir_vec[i] = dir_sign * a_vals[i];
            }

            let lo_q = self.active_lower[enter_var];
            let hi_q = self.active_upper[enter_var];
            let max_step_q = if lo_q.is_finite() && hi_q.is_finite() {
                hi_q - lo_q
            } else {
                f64::INFINITY
            };

            let ratio = primal_ratio_test_dense(
                &self.x_basic,
                &self.l_basic,
                &self.u_basic,
                &dir_vec,
                piv_tol,
                feas_tol,
            );

            match ratio {
                None => {
                    if !max_step_q.is_finite() {
                        return DualStatus::Unbounded;
                    }
                    let new_st = if dir_sign > 0.0 {
                        BasisStatus::AtUpper
                    } else {
                        BasisStatus::AtLower
                    };
                    self.var_status[enter_var] = new_st;
                    self.flags[enter_var] = status_to_flag(new_st);
                    self.x_val[enter_var] = nonbasic_value(new_st, lo_q, hi_q);
                    for i in 0..m {
                        let nv = self.x_basic[i] - max_step_q * dir_vec[i];
                        self.x_basic[i] = nv;
                        self.x_val[self.basic_vars[i] as usize] = nv;
                    }
                    self.stats.bound_flips += 1;
                    self.stats.cleanup_iters += 1;
                    self.stats.total_iters += 1;
                }
                Some(res) => {
                    if max_step_q <= res.step {
                        let new_st = if dir_sign > 0.0 {
                            BasisStatus::AtUpper
                        } else {
                            BasisStatus::AtLower
                        };
                        self.var_status[enter_var] = new_st;
                        self.flags[enter_var] = status_to_flag(new_st);
                        self.x_val[enter_var] = nonbasic_value(new_st, lo_q, hi_q);
                        for i in 0..m {
                            let nv = self.x_basic[i] - max_step_q * dir_vec[i];
                            self.x_basic[i] = nv;
                            self.x_val[self.basic_vars[i] as usize] = nv;
                        }
                        self.stats.bound_flips += 1;
                        self.stats.cleanup_iters += 1;
                        self.stats.total_iters += 1;
                        continue;
                    }

                    let leave_row = res.index;
                    let leave_var = self.basic_vars[leave_row] as usize;
                    let step = res.step;

                    if self
                        .lu
                        .update_ft_with_v(leave_row, &self.lu_work_v, &mut self.lu_work_update)
                        .is_err()
                    {
                        if self.refactorize_or_repair().is_err() {
                            return DualStatus::NumericalError;
                        }
                        self.recompute_duals();
                        self.recompute_basic_primal();
                        continue;
                    }

                    let new_x_q = self.x_val[enter_var] + dir_sign * step;
                    for i in 0..m {
                        if i != leave_row {
                            let nv = self.x_basic[i] - step * dir_vec[i];
                            self.x_basic[i] = nv;
                            self.x_val[self.basic_vars[i] as usize] = nv;
                        }
                    }
                    let leave_lo = self.active_lower[leave_var];
                    let leave_hi = self.active_upper[leave_var];
                    let leave_st = if leave_lo.is_finite()
                        && leave_hi.is_finite()
                        && (leave_hi - leave_lo).abs() <= 1e-14
                    {
                        BasisStatus::Fixed
                    } else if res.pivot > 0.0 {
                        BasisStatus::AtLower
                    } else {
                        BasisStatus::AtUpper
                    };
                    self.x_val[leave_var] = nonbasic_value(leave_st, leave_lo, leave_hi);
                    self.x_basic[leave_row] = new_x_q;
                    self.x_val[enter_var] = new_x_q;

                    self.basic_vars[leave_row] = enter_var as u32;
                    self.var_pos[enter_var] = leave_row as u32;
                    self.var_pos[leave_var] = NOT_BASIC;
                    self.var_status[enter_var] = BasisStatus::Basic;
                    self.flags[enter_var] = FLAG_NONE;
                    self.var_status[leave_var] = leave_st;
                    self.flags[leave_var] = status_to_flag(leave_st);
                    self.l_basic[leave_row] = lo_q;
                    self.u_basic[leave_row] = hi_q;

                    if self.lu.needs_refactor()
                        || self.lu.num_updates() >= self.config.refactor_frequency
                    {
                        let _ = self.refactorize_or_repair();
                        self.recompute_basic_primal();
                    }
                    self.recompute_duals();
                    self.stats.cleanup_iters += 1;
                    self.stats.total_iters += 1;
                }
            }
        }

        DualStatus::IterationLimit
    }

    // =========================================================================
    // Internal Linear Algebra, BFRT Flip, Perturbation, and Verification Helpers
    // =========================================================================

    fn apply_bfrt_flips(
        &mut self,
        n_flips: usize,
        leave_row: usize,
        target_bound: f64,
        delta_p_eff: &mut f64,
    ) {
        let n = self.model.n_cols;
        let m = self.model.n_rows;
        self.tau_rhs_indices.clear();
        self.tau_rhs_vals.clear();

        let mut touched_any = false;
        for t in 0..n_flips {
            let j = self.bfrt_work.flips[t] as usize;
            let lo = self.active_lower[j];
            let hi = self.active_upper[j];
            let old_x = self.x_val[j];
            let (new_st, new_x) = match self.var_status[j] {
                BasisStatus::AtLower => (BasisStatus::AtUpper, hi),
                BasisStatus::AtUpper => (BasisStatus::AtLower, lo),
                _ => continue,
            };
            let dx = new_x - old_x;
            self.var_status[j] = new_st;
            self.flags[j] = status_to_flag(new_st);
            self.x_val[j] = new_x;
            self.current_obj += self.rc[j] * dx;

            if dx != 0.0 {
                touched_any = true;
                if j < n {
                    let (rows, vals) = self.model.mat.col_slice(
                        j,
                        &mut self.col_rows_scratch,
                        &mut self.col_vals_scratch,
                    );
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        self.tau_rhs_indices.push(r);
                        self.tau_rhs_vals.push(dx * v);
                    }
                } else {
                    let r = (j - n) as u32;
                    self.tau_rhs_indices.push(r);
                    self.tau_rhs_vals.push(-dx);
                }
            }
        }

        if touched_any {
            self.lu.ftran_sparse(
                &self.tau_rhs_indices,
                &self.tau_rhs_vals,
                &mut self.lu_work_tau,
            );
            if self.lu_work_tau.is_sparse() {
                let dx_b = self.lu_work_tau.values();
                for &i_u32 in self.lu_work_tau.indices() {
                    let i = i_u32 as usize;
                    let nv = self.x_basic[i] - dx_b[i];
                    self.x_basic[i] = nv;
                    self.x_val[self.basic_vars[i] as usize] = nv;
                }
            } else {
                let dx_b = self.lu_work_tau.values();
                for i in 0..m {
                    let nv = self.x_basic[i] - dx_b[i];
                    self.x_basic[i] = nv;
                    self.x_val[self.basic_vars[i] as usize] = nv;
                }
            }
            *delta_p_eff = self.x_basic[leave_row] - target_bound;
        }
    }

    /// Computes BOTH `v = F * P * a_q` into `self.lu_work_v` AND `alpha_q = B^{-1} a_q`
    /// into `self.lu_work_ftran`, eliminating redundant `ftran_l` during `update_ft_with_v`!
    #[inline]
    fn ftran_var_col_with_v(&mut self, var: usize) {
        let n = self.model.n_cols;
        if var < n {
            let (rows, vals) = self.model.mat.col_slice(
                var,
                &mut self.col_rows_scratch,
                &mut self.col_vals_scratch,
            );
            self.lu.ftran_l_sparse(rows, vals, &mut self.lu_work_v);
        } else {
            self.lu.ftran_l_unit(var - n, -1.0, &mut self.lu_work_v);
        }
        self.lu.ftran_u_from_v(&self.lu_work_v, &mut self.lu_work_ftran);
    }

    /// Computes `tau = B^{-1} rho_p` into `self.lu_work_tau` from `self.lu_work_btran`.
    #[inline]
    fn compute_dse_tau(&mut self) {
        if self.lu_work_btran.is_sparse() {
            self.tau_rhs_indices.clear();
            self.tau_rhs_vals.clear();
            let b_vals = self.lu_work_btran.values();
            for &r in self.lu_work_btran.indices() {
                let v = b_vals[r as usize];
                if v != 0.0 {
                    self.tau_rhs_indices.push(r);
                    self.tau_rhs_vals.push(v);
                }
            }
            self.lu.ftran_sparse(
                &self.tau_rhs_indices,
                &self.tau_rhs_vals,
                &mut self.lu_work_tau,
            );
        } else {
            self.lu_work_tau.load_dense(self.lu_work_btran.values());
            self.lu.ftran(&mut self.lu_work_tau);
        }
    }

    #[inline]
    fn gather_ftran_sparse_vals(&mut self) {
        self.alpha_vals_scratch.clear();
        let vals = self.lu_work_ftran.values();
        for &idx in self.lu_work_ftran.indices() {
            self.alpha_vals_scratch.push(vals[idx as usize]);
        }
    }

    /// Deterministic scale-aware anti-cycling cost perturbation.
    ///
    /// - Level 0 (first stall): perturbs all nonbasic `AtLower` / `AtUpper` variables strictly
    ///   above Harris `dual_tol` (`>= 10x dual_tol`) with `1 + |c_v|` scaling.
    /// - Subsequent stalls (level 1-2, only after 500+ stagnant pivots): gently nudges ONLY
    ///   nonbasic variables still on the degenerate face (`slack <= 4 * scale`) without
    ///   accumulating large distortions on `AtUpper` or zero-cost variables.
    fn apply_cost_perturbation(&mut self) {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(self.pert_seed);
        self.pert_seed = self.pert_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

        let dual_tol = self.config.tol.opt;
        let base = self.config.perturbation_scale.max(dual_tol * 10.0);
        let mult = match self.perturbation_level {
            0 => 1.0,
            1 => 2.5,
            _ => 6.0,
        };
        let scale = (base * mult).min(2e-5);
        let targeted = self.perturbation_level > 0;
        let target_band = 4.0 * scale;

        let total = self.model.n_vars();
        for v in 0..total {
            match self.var_status[v] {
                BasisStatus::AtLower => {
                    if targeted && self.rc[v] > target_band {
                        continue;
                    }
                    let eps = scale * (1.0 + self.model.cost[v].abs()) * rng.gen_range_f64(0.5, 1.5);
                    self.active_cost[v] += eps;
                    self.rc[v] += eps;
                }
                BasisStatus::AtUpper => {
                    if targeted && -self.rc[v] > target_band {
                        continue;
                    }
                    let eps = scale * (1.0 + self.model.cost[v].abs()) * rng.gen_range_f64(0.5, 1.5);
                    self.active_cost[v] -= eps;
                    self.rc[v] -= eps;
                }
                _ => {}
            }
        }
        self.is_perturbed = true;
        self.active_cost_dirty = true;
        self.perturbation_level = self.perturbation_level.saturating_add(1);
        self.stats.perturbations_applied += 1;
    }

    fn restore_original_bounds_and_costs(&mut self) {
        self.active_cost.copy_from_slice(&self.model.cost);
        self.active_lower.copy_from_slice(&self.model.lower);
        self.active_upper.copy_from_slice(&self.model.upper);
        self.active_cost_dirty = false;
        self.active_bounds_dirty = false;
        self.is_perturbed = false;
        self.perturbation_level = 0;
        for (pos, &bv) in self.basic_vars.iter().enumerate() {
            let v = bv as usize;
            self.l_basic[pos] = self.model.lower[v];
            self.u_basic[pos] = self.model.upper[v];
        }
    }

    fn verify_exact_dual_cutoff(&mut self) -> bool {
        let Some(lim_orig) = self.config.obj_limit else {
            return false;
        };
        let lim_int = self.model.sense_sign * lim_orig;

        if self.is_perturbed {
            self.is_perturbed = false;
            self.perturbation_level = 0;
            self.active_cost.copy_from_slice(&self.model.cost);
            self.active_cost_dirty = false;
        }
        if self.lu.num_updates() > 0 && self.refactorize_or_repair().is_err() {
            return false;
        }
        self.recompute_duals();
        self.recompute_basic_primal();

        let dual_tol = self.config.tol.opt;
        let total = self.model.n_vars();
        let mut bound_slack_correction = 0.0f64;
        for v in 0..total {
            let d = self.rc[v];
            let lo = self.model.lower[v];
            let hi = self.model.upper[v];
            match self.var_status[v] {
                BasisStatus::AtLower if d < 0.0 => {
                    if hi.is_finite() {
                        bound_slack_correction += (-d) * (hi - lo);
                    } else if d < -dual_tol {
                        return false;
                    }
                }
                BasisStatus::AtUpper if d > 0.0 => {
                    if lo.is_finite() {
                        bound_slack_correction += d * (hi - lo);
                    } else if d > dual_tol {
                        return false;
                    }
                }
                BasisStatus::Free if d.abs() > dual_tol => {
                    return false;
                }
                _ => {}
            }
        }

        let safe_dual_bound_int = self.current_obj - bound_slack_correction;
        safe_dual_bound_int > lim_int + dual_tol
    }

    /// Computes an exact, unscaled, unperturbed, provably valid dual objective bound in original
    /// problem sense (`<= opt` for `Sense::Min`, `>= opt` for `Sense::Max`) from the current basis.
    ///
    /// Uses exact Lagrangian weak duality over all structural columns and row activities,
    /// accounting conservatively for any finite-bound box dual violations and rejecting
    /// (returning `None`) if any unbounded variable or row side has a dual violation exceeding
    /// `self.config.tol.opt`.
    fn compute_safe_unperturbed_dual_bound(&mut self) -> Option<f64> {
        if self.basis_dirty || self.active_bounds_dirty {
            return None;
        }
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        let dual_tol = self.config.tol.opt;

        // Solve exact unperturbed B_s^T pi_s = model.cost_B using current LU factorization.
        for pos in 0..m {
            self.rhs_scratch[pos] = self.model.cost[self.basic_vars[pos] as usize];
        }
        let mut pi_unpert = vec![0.0f64; m];
        self.lu
            .btran_dense(&self.rhs_scratch, &mut pi_unpert, &mut self.lu_work_btran);

        let mut dual_lb_int = self.model.obj_offset_int;
        let mut rc_s_unpert = vec![0.0f64; n + m];

        for j in 0..n {
            let dot_s = self.model.mat.col_dot(j, &pi_unpert);
            let cs = self.model.col_scale[j];
            let r_j = self.model.unscaled_cost[j] - dot_s / cs;
            if !r_j.is_finite() {
                return None;
            }
            rc_s_unpert[j] = if self.var_status[j] == BasisStatus::Basic {
                0.0
            } else {
                r_j * cs
            };
            let lo = self.model.unscaled_lower[j];
            let hi = self.model.unscaled_upper[j];
            if r_j > 0.0 {
                if lo.is_finite() {
                    dual_lb_int += r_j * lo;
                } else if r_j > dual_tol {
                    return None;
                }
            } else if r_j < 0.0 {
                if hi.is_finite() {
                    dual_lb_int += r_j * hi;
                } else if -r_j > dual_tol {
                    return None;
                }
            }
        }

        for i in 0..m {
            let y_i = pi_unpert[i] * self.model.row_scale[i];
            if !y_i.is_finite() {
                return None;
            }
            rc_s_unpert[n + i] = if self.var_status[n + i] == BasisStatus::Basic {
                0.0
            } else {
                pi_unpert[i]
            };
            let lo = self.model.unscaled_lower[n + i];
            let hi = self.model.unscaled_upper[n + i];
            if y_i > 0.0 {
                if lo.is_finite() {
                    dual_lb_int += y_i * lo;
                } else if y_i > dual_tol {
                    return None;
                }
            } else if y_i < 0.0 {
                if hi.is_finite() {
                    dual_lb_int += y_i * hi;
                } else if -y_i > dual_tol {
                    return None;
                }
            }
        }

        if !dual_lb_int.is_finite() {
            return None;
        }

        // Sync `self.pi` and `self.rc` to the certified unperturbed duals so `LpSolution.dual`
        // and `LpSolution.reduced_costs` match the exact dual bound in `LpSolution.obj`.
        self.pi.copy_from_slice(&pi_unpert);
        self.rc.copy_from_slice(&rc_s_unpert);
        Some(self.model.sense_sign * dual_lb_int)
    }

    #[inline]
    fn compute_deadline(t0: Instant, time_limit_s: Option<f64>) -> Option<Instant> {
        let lim = time_limit_s?;
        if !lim.is_finite() {
            return None;
        }
        if lim <= 0.0 {
            return Some(t0);
        }
        Duration::try_from_secs_f64(lim)
            .ok()
            .and_then(|d| t0.checked_add(d))
    }

    #[inline]
    fn deadline_exceeded(deadline: Option<Instant>) -> bool {
        matches!(deadline, Some(d) if Instant::now() >= d)
    }

    fn record_farkas_ray_from_btran(&mut self, sign_leave: f64) {
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        let rho = self.lu_work_btran.values();

        let mut y_orig = vec![0.0f64; m];
        for i in 0..m {
            y_orig[i] = self.model.row_scale[i] * sign_leave * rho[i];
        }

        let mut r_orig = vec![0.0f64; n];
        let mut r_abs_scale = vec![0.0f64; n];
        for j in 0..n {
            let (rows, vals) = self.model.mat.col_slice(
                j,
                &mut self.col_rows_scratch,
                &mut self.col_vals_scratch,
            );
            let mut dot = 0.0f64;
            let mut abs_dot = 0.0f64;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let term = v * (sign_leave * rho[r as usize]);
                dot += term;
                abs_dot += term.abs();
            }
            let inv_cs = 1.0 / self.model.col_scale[j];
            r_orig[j] = dot * inv_cs;
            r_abs_scale[j] = abs_dot * inv_cs;
        }

        let mut proof = 0.0f64;
        for j in 0..n {
            let rj = r_orig[j];
            let r_tol = 1e-13 * r_abs_scale[j];
            if rj > r_tol {
                let ub = self.model.unscaled_upper[j];
                if !ub.is_finite() {
                    proof = f64::INFINITY;
                    break;
                }
                proof += rj * ub;
            } else if rj < -r_tol {
                let lb = self.model.unscaled_lower[j];
                if !lb.is_finite() {
                    proof = f64::INFINITY;
                    break;
                }
                proof += rj * lb;
            }
        }
        if proof.is_finite() {
            let y_max = y_orig.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let y_tol = 1e-13 * y_max;
            for i in 0..m {
                let yi = y_orig[i];
                if yi > y_tol {
                    let lo = self.model.unscaled_lower[n + i];
                    if !lo.is_finite() {
                        proof = f64::INFINITY;
                        break;
                    }
                    proof -= yi * lo;
                } else if yi < -y_tol {
                    let hi = self.model.unscaled_upper[n + i];
                    if !hi.is_finite() {
                        proof = f64::INFINITY;
                        break;
                    }
                    proof -= yi * hi;
                }
            }
        }

        self.last_farkas = Some(FarkasRay {
            row_multipliers: y_orig,
            col_multipliers: r_orig,
            proof_value: proof,
            bound_conflict_col: None,
        });
    }

    #[inline]
    fn has_valid_farkas_ray(&self) -> bool {
        self.last_farkas
            .as_ref()
            .is_some_and(|r| r.proof_value.is_finite() && r.proof_value < -self.config.tol.feas)
    }

    // =========================================================================
    // Factorization, Basis Sync, Recompute, and Residual Checks
    // =========================================================================

    fn install_basis_arrays(&mut self, basis: &Basis) {
        let n = self.model.n_cols;
        let m = self.model.n_rows;
        self.basic_vars.clear();
        self.basic_vars.extend_from_slice(&basis.basic_vars);
        self.var_pos.fill(NOT_BASIC);

        for j in 0..n {
            let raw_st = basis.col_status[j];
            let st = if raw_st == BasisStatus::Basic {
                BasisStatus::Basic
            } else {
                sanitize_nonbasic_status(
                    raw_st,
                    self.model.lower[j],
                    self.model.upper[j],
                    self.model.cost[j],
                )
            };
            self.var_status[j] = st;
            self.flags[j] = status_to_flag(st);
            if st != BasisStatus::Basic {
                self.x_val[j] = nonbasic_value(st, self.model.lower[j], self.model.upper[j]);
            }
        }
        for i in 0..m {
            let v = n + i;
            let raw_st = basis.row_status[i];
            let st = if raw_st == BasisStatus::Basic {
                BasisStatus::Basic
            } else {
                sanitize_nonbasic_status(raw_st, self.model.lower[v], self.model.upper[v], 0.0)
            };
            self.var_status[v] = st;
            self.flags[v] = status_to_flag(st);
            if st != BasisStatus::Basic {
                self.x_val[v] = nonbasic_value(st, self.model.lower[v], self.model.upper[v]);
            }
        }
        for (pos, &bv) in self.basic_vars.iter().enumerate() {
            let v = bv as usize;
            self.var_pos[v] = pos as u32;
            self.var_status[v] = BasisStatus::Basic;
            self.flags[v] = FLAG_NONE;
            self.l_basic[pos] = self.active_lower[v];
            self.u_basic[pos] = self.active_upper[v];
        }
    }

    fn refactorize_current(&mut self) -> Result<(), LuError> {
        let m = self.model.n_rows;
        self.model.mat.extract_basis_csc(
            &self.basic_vars,
            &mut self.basis_csc_col_ptr,
            &mut self.basis_csc_row_idx,
            &mut self.basis_csc_val,
        );
        let view = CscView {
            m,
            n: m,
            col_ptr: &self.basis_csc_col_ptr,
            row_idx: &self.basis_csc_row_idx,
            values: &self.basis_csc_val,
        };
        let res = self.lu.refactorize(&view);
        if res.is_ok() {
            self.basis_dirty = false;
            self.max_piv_err_since_refac = 0.0;
            self.stats.refactorizations += 1;
        }
        res
    }

    fn refactorize_or_repair(&mut self) -> Result<(), LuError> {
        match self.refactorize_current() {
            Ok(()) => Ok(()),
            Err(LuError::Singular { .. }) => {
                let logical = build_logical_basis(&self.model);
                self.install_basis_arrays(&logical);
                self.weights.fill(1.0);
                self.refactorize_current()
            }
            Err(e) => Err(e),
        }
    }

    fn recompute_basic_primal(&mut self) {
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        self.rhs_scratch.fill(0.0);

        for j in 0..n {
            if self.var_status[j] != BasisStatus::Basic {
                let xj = self.x_val[j];
                if xj != 0.0 {
                    self.model.mat.col_axpy(j, -xj, &mut self.rhs_scratch);
                }
            }
        }
        for i in 0..m {
            let v = n + i;
            if self.var_status[v] != BasisStatus::Basic {
                let si = self.x_val[v];
                if si != 0.0 {
                    self.rhs_scratch[i] += si;
                }
            }
        }

        self.lu
            .ftran_dense(&self.rhs_scratch, &mut self.x_basic, &mut self.lu_work_tau);

        let mut obj = self.model.obj_offset_int;
        for pos in 0..m {
            let bv = self.basic_vars[pos] as usize;
            let xb = self.x_basic[pos];
            self.x_val[bv] = xb;
            self.l_basic[pos] = self.active_lower[bv];
            self.u_basic[pos] = self.active_upper[bv];
            obj += self.active_cost[bv] * xb;
        }
        for v in 0..(n + m) {
            if self.var_status[v] != BasisStatus::Basic {
                obj += self.active_cost[v] * self.x_val[v];
            }
        }
        self.current_obj = obj;
        self.primal_dirty = false;
        self.incremental_bound_updates = 0;
    }

    fn recompute_duals(&mut self) {
        let m = self.model.n_rows;
        let n = self.model.n_cols;

        for pos in 0..m {
            self.rhs_scratch[pos] = self.active_cost[self.basic_vars[pos] as usize];
        }
        self.lu
            .btran_dense(&self.rhs_scratch, &mut self.pi, &mut self.lu_work_btran);

        for j in 0..n {
            if self.var_status[j] == BasisStatus::Basic {
                self.rc[j] = 0.0;
            } else {
                let dot = self.model.mat.col_dot(j, &self.pi);
                self.rc[j] = self.active_cost[j] - dot;
            }
        }
        for i in 0..m {
            let v = n + i;
            if self.var_status[v] == BasisStatus::Basic {
                self.rc[v] = 0.0;
            } else {
                // Logical column is -e_i, so exact reduced cost is active_cost[v] - (-e_i)^T pi.
                self.rc[v] = self.active_cost[v] + self.pi[i];
            }
        }
        self.dual_dirty = false;
    }

    fn check_primal_residual(&mut self) -> f64 {
        let m = self.model.n_rows;
        let n = self.model.n_cols;
        self.rhs_scratch.fill(0.0);
        for j in 0..n {
            let xj = self.x_val[j];
            if xj != 0.0 {
                self.model.mat.col_axpy(j, xj, &mut self.rhs_scratch);
            }
        }
        let mut max_res = 0.0f64;
        for i in 0..m {
            let res = (self.rhs_scratch[i] - self.x_val[n + i]).abs();
            if res > max_res {
                max_res = res;
            }
        }
        max_res
    }

    fn init_pricing_weights_with_deadline(&mut self, deadline: Option<Instant>) -> bool {
        let m = self.model.n_rows;
        if self.config.pricing == PricingStrategy::SteepestEdge && m <= 256 {
            if !self.reset_dse_weights_exact_with_deadline(deadline) {
                return false;
            }
        } else {
            self.weights.fill(1.0);
        }
        self.weights_dirty = false;
        true
    }

    /// Computes exact DSE weights `weights[i] = ||B^{-T} e_i||_2^2` for all rows `0..m`.
    pub fn reset_dse_weights_exact(&mut self) {
        let _ = self.reset_dse_weights_exact_with_deadline(None);
    }

    fn reset_dse_weights_exact_with_deadline(&mut self, deadline: Option<Instant>) -> bool {
        let m = self.model.n_rows;
        for i in 0..m {
            if (i & 63) == 0 && Self::deadline_exceeded(deadline) {
                return false;
            }
            self.lu.btran_unit(i, 1.0, &mut self.lu_work_btran);
            let norm2 = if self.lu_work_btran.is_sparse() {
                let vals = self.lu_work_btran.values();
                let mut sum = 0.0f64;
                for &r in self.lu_work_btran.indices() {
                    let v = vals[r as usize];
                    sum = v.mul_add(v, sum);
                }
                sum
            } else {
                let vals = self.lu_work_btran.values();
                nm_simd::dot_f64(vals, vals)
            };
            self.weights[i] = norm2.max(WEIGHT_FLOOR);
        }
        true
    }

    fn align_box_nonbasics_to_rc(&mut self) -> bool {
        let total = self.model.n_vars();
        let mut flipped = false;
        let tol = self.config.tol.opt;
        for v in 0..total {
            if self.var_status[v] == BasisStatus::Basic {
                continue;
            }
            let lo = self.active_lower[v];
            let hi = self.active_upper[v];
            if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() <= 1e-14 {
                continue;
            }
            let d = self.rc[v];
            if self.var_status[v] == BasisStatus::AtLower && d < -tol {
                self.var_status[v] = BasisStatus::AtUpper;
                self.flags[v] = FLAG_AT_UPPER;
                self.x_val[v] = hi;
                flipped = true;
            } else if self.var_status[v] == BasisStatus::AtUpper && d > tol {
                self.var_status[v] = BasisStatus::AtLower;
                self.flags[v] = FLAG_AT_LOWER;
                self.x_val[v] = lo;
                flipped = true;
            }
        }
        flipped
    }

    fn has_dual_infeasibility(&self, tol: f64) -> bool {
        for v in 0..self.model.n_vars() {
            let d = self.rc[v];
            match self.var_status[v] {
                BasisStatus::AtLower if d < -tol => return true,
                BasisStatus::AtUpper if d > tol => return true,
                BasisStatus::Free if d.abs() > tol => return true,
                _ => {}
            }
        }
        false
    }

    fn max_unscaled_primal_infeas(&self) -> f64 {
        let mut max_inf = 0.0f64;
        for pos in 0..self.model.n_rows {
            let bv = self.basic_vars[pos] as usize;
            let x_u = self.x_basic[pos] * self.model.var_unscale(bv);
            let lo_u = self.model.unscaled_lower[bv];
            let hi_u = self.model.unscaled_upper[bv];
            let inf = (lo_u - x_u).max(x_u - hi_u).max(0.0);
            if inf > max_inf {
                max_inf = inf;
            }
        }
        max_inf
    }

    fn max_unscaled_dual_infeas(&self) -> f64 {
        let n = self.model.n_cols;
        let mut max_inf = 0.0f64;
        for v in 0..self.model.n_vars() {
            let d_u = if v < n {
                self.rc[v] / self.model.col_scale[v]
            } else {
                self.rc[v] * self.model.row_scale[v - n]
            };
            let inf = match self.var_status[v] {
                BasisStatus::AtLower => (-d_u).max(0.0),
                BasisStatus::AtUpper => d_u.max(0.0),
                BasisStatus::Free => d_u.abs(),
                _ => 0.0,
            };
            if inf > max_inf {
                max_inf = inf;
            }
        }
        max_inf
    }

    fn find_bound_conflict(&self) -> Option<usize> {
        let feas_tol = self.config.tol.feas;
        for j in 0..self.model.n_cols {
            let lo = self.model.unscaled_lower[j];
            let hi = self.model.unscaled_upper[j];
            if lo.is_nan() || hi.is_nan() || lo > hi + feas_tol {
                return Some(j);
            }
        }
        None
    }

    fn resize_workspaces(&mut self, new_m: usize, new_total: usize) {
        self.lu_work_btran.ensure_size(new_m);
        self.lu_work_ftran.ensure_size(new_m);
        self.lu_work_v.ensure_size(new_m);
        self.lu_work_tau.ensure_size(new_m);
        self.lu_work_update.ensure_size(new_m);
        self.pivot_row_sparse.resize(new_total);
        self.pivot_row_dense.resize(new_total, 0.0);
        self.signed_rho_scratch.resize(new_m, 0.0);
        self.rhs_scratch.resize(new_m, 0.0);
    }

    // =========================================================================
    // Edge-Case Solvers (m == 0 or n == 0) & Solution Construction
    // =========================================================================

    fn solve_empty_rows(&mut self) -> DualStatus {
        let n = self.model.n_cols;
        let dual_tol = self.config.tol.opt;
        let mut obj = self.model.obj_offset_int;
        for j in 0..n {
            let c = self.model.unscaled_cost[j];
            let lo = self.model.unscaled_lower[j];
            let hi = self.model.unscaled_upper[j];
            let (st, val) = if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-14 {
                (BasisStatus::Fixed, lo)
            } else if c > dual_tol {
                if lo.is_finite() {
                    (BasisStatus::AtLower, lo)
                } else {
                    return DualStatus::Unbounded;
                }
            } else if c < -dual_tol {
                if hi.is_finite() {
                    (BasisStatus::AtUpper, hi)
                } else {
                    return DualStatus::Unbounded;
                }
            } else if lo.is_finite() {
                (BasisStatus::AtLower, lo)
            } else if hi.is_finite() {
                (BasisStatus::AtUpper, hi)
            } else {
                (BasisStatus::Free, 0.0)
            };
            self.var_status[j] = st;
            self.flags[j] = status_to_flag(st);
            self.x_val[j] = val / self.model.col_scale[j];
            self.rc[j] = c * self.model.col_scale[j];
            obj += c * val;
        }
        self.current_obj = obj;
        DualStatus::Optimal
    }

    fn solve_empty_cols(&mut self) -> DualStatus {
        let m = self.model.n_rows;
        let feas_tol = self.config.tol.feas;
        for i in 0..m {
            let lo = self.model.unscaled_lower[i];
            let hi = self.model.unscaled_upper[i];
            if lo > feas_tol {
                let mut y = vec![0.0; m];
                y[i] = 1.0;
                self.last_farkas = Some(FarkasRay {
                    row_multipliers: y,
                    col_multipliers: Vec::new(),
                    proof_value: -lo,
                    bound_conflict_col: None,
                });
                return DualStatus::Infeasible;
            }
            if hi < -feas_tol {
                let mut y = vec![0.0; m];
                y[i] = -1.0;
                self.last_farkas = Some(FarkasRay {
                    row_multipliers: y,
                    col_multipliers: Vec::new(),
                    proof_value: hi,
                    bound_conflict_col: None,
                });
                return DualStatus::Infeasible;
            }
            self.x_basic[i] = 0.0;
            self.x_val[i] = 0.0;
        }
        self.current_obj = self.model.obj_offset_int;
        DualStatus::Optimal
    }

    fn build_solution(&self, status: DualStatus) -> LpSolution {
        self.build_solution_with_bound(status, None)
    }

    fn build_solution_with_bound(
        &self,
        status: DualStatus,
        phase2_dual_bound: Option<f64>,
    ) -> LpSolution {
        let n = self.model.n_cols;
        let m = self.model.n_rows;
        let sign = self.model.sense_sign;

        let mut primal = Vec::with_capacity(n);
        let mut obj_exact = sign * self.model.obj_offset_int;
        for j in 0..n {
            let xj = self.x_val[j] * self.model.col_scale[j];
            primal.push(xj);
            obj_exact += (sign * self.model.unscaled_cost[j]) * xj;
        }

        let mut dual = Vec::with_capacity(m);
        for i in 0..m {
            dual.push(sign * self.pi[i] * self.model.row_scale[i]);
        }

        let mut reduced_costs = Vec::with_capacity(n);
        for j in 0..n {
            reduced_costs.push(sign * self.rc[j] / self.model.col_scale[j]);
        }

        let obj = match status {
            DualStatus::Optimal | DualStatus::DualCutoff => obj_exact,
            DualStatus::Infeasible | DualStatus::Unbounded | DualStatus::NumericalError => f64::NAN,
            DualStatus::TimeLimit | DualStatus::IterationLimit => {
                phase2_dual_bound.unwrap_or(sign * f64::NEG_INFINITY)
            }
        };

        LpSolution {
            status: status.to_lp_status(),
            obj,
            primal,
            dual,
            reduced_costs,
            basis: Some(self.basis()),
            iterations: self.stats.total_iters,
            solve_time_s: self.stats.solve_time_s,
        }
    }
}

#[inline]
fn sanitize_nonbasic_status(st: BasisStatus, lower: f64, upper: f64, cost: f64) -> BasisStatus {
    let lo_fin = lower.is_finite();
    let hi_fin = upper.is_finite();
    if lo_fin && hi_fin && (upper - lower).abs() <= 1e-14 {
        return BasisStatus::Fixed;
    }
    match st {
        BasisStatus::AtLower if lo_fin => BasisStatus::AtLower,
        BasisStatus::AtUpper if hi_fin => BasisStatus::AtUpper,
        BasisStatus::Free if !lo_fin && !hi_fin => BasisStatus::Free,
        _ => default_nonbasic_status(lower, upper, cost),
    }
}

#[inline]
fn status_to_flag(st: BasisStatus) -> u8 {
    match st {
        BasisStatus::AtLower => FLAG_AT_LOWER,
        BasisStatus::AtUpper => FLAG_AT_UPPER,
        BasisStatus::Free => FLAG_FREE,
        BasisStatus::Basic | BasisStatus::Fixed => FLAG_NONE,
    }
}

#[inline]
fn nonbasic_value(st: BasisStatus, lower: f64, upper: f64) -> f64 {
    match st {
        BasisStatus::AtLower | BasisStatus::Fixed => lower,
        BasisStatus::AtUpper => upper,
        BasisStatus::Free | BasisStatus::Basic => 0.0,
    }
}
