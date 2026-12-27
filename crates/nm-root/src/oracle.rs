//! `DualSimplexLpOracle` implementing `nm_heur_fast::LpOracle`.
//!
//! Bridges `nm_simplex_dual::DualSimplexSolver` directly into `nm_heur_fast` diving and
//! Feasibility Pump 2.0 heuristics with incremental bound diffs, warm-start basis reuse,
//! and strict total iteration and wall-clock time budgets.

use std::time::{Duration, Instant};

use nm_core::{Basis, LpProblem, LpSolution, LpStatus};
use nm_heur_fast::{LpOracle, LpOracleRequest};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

/// Fast warm-startable `LpOracle` backed by `DualSimplexSolver` with strict resource budgets.
pub struct DualSimplexLpOracle {
    base_lp: LpProblem,
    solver: Option<DualSimplexSolver>,
    base_config: DualSimplexConfig,
    base_basis: Option<Basis>,
    cur_lower: Vec<f64>,
    cur_upper: Vec<f64>,
    changes_scratch: Vec<(usize, f64, f64)>,
    total_iter_budget: u64,
    used_iters: u64,
    total_solves: u64,
    deadline: Option<Instant>,
}

impl DualSimplexLpOracle {
    /// Creates a new `DualSimplexLpOracle` from a base `LpProblem`, optional warm-start basis,
    /// simplex configuration, total LP iteration budget, and optional wall-clock time budget.
    pub fn new(
        base_lp: LpProblem,
        base_basis: Option<Basis>,
        mut base_config: DualSimplexConfig,
        total_iter_budget: u64,
        time_budget_s: Option<f64>,
    ) -> Self {
        base_config.obj_limit = None;
        let cur_lower = base_lp.lower.clone();
        let cur_upper = base_lp.upper.clone();
        let deadline = time_budget_s.and_then(|s| {
            if s.is_finite() && s >= 0.0 {
                Some(Instant::now() + Duration::from_secs_f64(s))
            } else {
                None
            }
        });
        Self {
            base_lp,
            solver: None,
            base_config,
            base_basis,
            cur_lower,
            cur_upper,
            changes_scratch: Vec::new(),
            total_iter_budget,
            used_iters: 0,
            total_solves: 0,
            deadline,
        }
    }

    /// Total simplex iterations consumed across all oracle calls so far.
    #[inline]
    pub fn used_iters(&self) -> u64 {
        self.used_iters
    }

    /// Total LP solves invoked through this oracle.
    #[inline]
    pub fn total_solves(&self) -> u64 {
        self.total_solves
    }

    /// Remaining wall-clock seconds until deadline, if configured.
    #[inline]
    fn remaining_time_s(&self) -> Option<f64> {
        self.deadline.map(|dl| {
            let now = Instant::now();
            if now >= dl {
                0.0
            } else {
                (dl - now).as_secs_f64()
            }
        })
    }

    /// Returns true if the oracle's iteration or time budget is exhausted.
    #[inline]
    pub fn is_exhausted(&self) -> bool {
        if self.used_iters >= self.total_iter_budget {
            return true;
        }
        if let Some(rem) = self.remaining_time_s() {
            if rem <= 1e-6 {
                return true;
            }
        }
        false
    }

    fn ensure_solver(&mut self) -> Result<&mut DualSimplexSolver, ()> {
        if self.solver.is_none() {
            let s = match self.base_basis.as_ref() {
                Some(b) => DualSimplexSolver::from_basis(&self.base_lp, b, self.base_config.clone())
                    .or_else(|_| DualSimplexSolver::new(&self.base_lp, self.base_config.clone())),
                None => DualSimplexSolver::new(&self.base_lp, self.base_config.clone()),
            };
            match s {
                Ok(solv) => {
                    self.cur_lower.copy_from_slice(&self.base_lp.lower);
                    self.cur_upper.copy_from_slice(&self.base_lp.upper);
                    self.solver = Some(solv);
                }
                Err(_) => return Err(()),
            }
        }
        Ok(self.solver.as_mut().expect("solver initialized"))
    }
}

impl LpOracle for DualSimplexLpOracle {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        let n = self.base_lp.n_cols();
        if req.lower.len() != n || req.upper.len() != n {
            return LpSolution::empty(LpStatus::NumericalError);
        }

        if let Some(rem) = self.remaining_time_s() {
            if rem <= 1e-6 {
                return LpSolution::empty(LpStatus::TimeLimit);
            }
        }
        if self.used_iters >= self.total_iter_budget {
            return LpSolution::empty(LpStatus::IterationLimit);
        }

        let rem_iters = self.total_iter_budget - self.used_iters;
        let eff_iters = req.iter_limit.max(1).min(rem_iters);
        let rem_time = self.remaining_time_s();

        // Fast incremental path: objective and sense unchanged (used by all diving strategies).
        if req.obj_override.is_none() && req.sense_override.is_none() {
            if self.ensure_solver().is_err() {
                return LpSolution::empty(LpStatus::NumericalError);
            }

            // Compute minimal bound diff against the live solver state.
            self.changes_scratch.clear();
            for j in 0..n {
                let lo = req.lower[j];
                let hi = req.upper[j];
                if lo.to_bits() != self.cur_lower[j].to_bits()
                    || hi.to_bits() != self.cur_upper[j].to_bits()
                {
                    self.changes_scratch.push((j, lo, hi));
                    self.cur_lower[j] = lo;
                    self.cur_upper[j] = hi;
                }
            }

            let solver = self.solver.as_mut().expect("solver present");
            if let Some(ws) = req.warm_start {
                if ws.is_valid(solver.n_rows(), solver.n_cols()) {
                    // Only reinstall basis if it differs from the live solver basis;
                    // avoiding redundant set_basis preserves the warm LU factorization.
                    let cur_b = solver.basis();
                    if cur_b.col_status != ws.col_status || cur_b.row_status != ws.row_status {
                        let _ = solver.set_basis(ws);
                    }
                }
            }

            if !self.changes_scratch.is_empty() {
                solver.change_col_bounds(&self.changes_scratch);
            }
            solver.config_mut().max_iterations = eff_iters;
            solver.config_mut().time_limit_s = rem_time;

            let sol = solver.solve();
            self.used_iters = self.used_iters.saturating_add(sol.iterations);
            self.total_solves += 1;
            return sol;
        }

        // Objective / sense override path (used by Feasibility Pump 2.0 L1 projections).
        let mut mod_lp = self.base_lp.clone();
        mod_lp.lower.copy_from_slice(req.lower);
        mod_lp.upper.copy_from_slice(req.upper);
        if let Some(obj) = req.obj_override {
            if obj.len() != n {
                return LpSolution::empty(LpStatus::NumericalError);
            }
            mod_lp.obj.copy_from_slice(obj);
            mod_lp.obj_offset = 0.0;
        }
        if let Some(sense) = req.sense_override {
            mod_lp.sense = sense;
        }

        let mut cfg = self.base_config.clone();
        cfg.max_iterations = eff_iters;
        cfg.time_limit_s = rem_time;
        cfg.obj_limit = None;

        let wb = req.warm_start.or(self.base_basis.as_ref());
        let solver_res = match wb {
            Some(b) if b.is_valid(mod_lp.n_rows(), mod_lp.n_cols()) => {
                DualSimplexSolver::from_basis(&mod_lp, b, cfg.clone())
                    .or_else(|_| DualSimplexSolver::new(&mod_lp, cfg))
            }
            _ => DualSimplexSolver::new(&mod_lp, cfg),
        };

        let mut tmp_solver = match solver_res {
            Ok(s) => s,
            Err(_) => return LpSolution::empty(LpStatus::NumericalError),
        };
        let sol = tmp_solver.solve();
        self.used_iters = self.used_iters.saturating_add(sol.iterations);
        self.total_solves += 1;
        sol
    }
}
