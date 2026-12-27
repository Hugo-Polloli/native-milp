//! Strong-branching LP probe oracle backed directly by a worker's `DualSimplexSolver`.

use std::time::Instant;

use nm_branching::{bound_degradation, from_min_bound, to_min_bound, ProbeResult, StrongBranchOracle};
use nm_core::{Basis, Sense, Tolerances};
use nm_simplex_dual::{DualSimplexSolver, DualStatus};

/// Sound, bounded-iteration strong-branching oracle operating directly on a worker's
/// thread-local [`DualSimplexSolver`].
///
/// Each probe:
/// 1. Tightens a single variable bound via `DualSimplexSolver::change_col_bound`.
/// 2. Solves with a bounded dual simplex iteration cap (`iter_limit`) and sound `obj_limit`.
/// 3. Immediately restores the variable's original node bounds, and restores the parent
///    basis cleanly after destructive outcomes or when probing completes (`finish()`).
pub struct DualStrongBranchOracle<'a> {
    solver: &'a mut DualSimplexSolver,
    node_lb: &'a [f64],
    node_ub: &'a [f64],
    sense: Sense,
    parent_obj_orig: f64,
    cutoff_min: f64,
    tol: Tolerances,
    parent_basis: &'a Basis,
    parent_weights: Option<&'a [f64]>,
    deadline: Option<Instant>,
    orig_max_iters: u64,
    orig_obj_limit: Option<f64>,
    orig_enable_perturbation: bool,
    orig_time_limit_s: Option<f64>,
    basis_moved: bool,
    pub probes_executed: u64,
    pub probe_lp_iters: u64,
}

impl<'a> DualStrongBranchOracle<'a> {
    /// Creates a new strong-branching probe oracle borrowing the worker's `DualSimplexSolver`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        solver: &'a mut DualSimplexSolver,
        node_lb: &'a [f64],
        node_ub: &'a [f64],
        sense: Sense,
        parent_obj_orig: f64,
        cutoff_min: f64,
        tol: Tolerances,
        parent_basis: &'a Basis,
    ) -> Self {
        let orig_max_iters = solver.config().max_iterations;
        let orig_obj_limit = solver.config().obj_limit;
        let orig_enable_perturbation = solver.config().enable_perturbation;
        let orig_time_limit_s = solver.config().time_limit_s;
        Self {
            solver,
            node_lb,
            node_ub,
            sense,
            parent_obj_orig,
            cutoff_min,
            tol,
            parent_basis,
            parent_weights: None,
            deadline: None,
            orig_max_iters,
            orig_obj_limit,
            orig_enable_perturbation,
            orig_time_limit_s,
            basis_moved: false,
            probes_executed: 0,
            probe_lp_iters: 0,
        }
    }

    /// Attaches parent DSE / Devex pricing weights to restore alongside `parent_basis`.
    #[inline]
    pub fn with_parent_weights(mut self, weights: &'a [f64]) -> Self {
        self.parent_weights = Some(weights);
        self
    }

    /// Attaches an optional wall-clock deadline so probing aborts cleanly without overrunning
    /// the B&B time limit on wide models.
    #[inline]
    pub fn with_deadline(mut self, deadline: Option<Instant>) -> Self {
        self.deadline = deadline;
        self
    }

    /// Restores the solver's original iteration cap, cutoff limit, perturbation setting,
    /// time limit, and parent basis (plus DSE weights when provided) cleanly after probing finishes.
    pub fn finish(self) {
        self.solver.config_mut().max_iterations = self.orig_max_iters;
        self.solver.config_mut().obj_limit = self.orig_obj_limit;
        self.solver.config_mut().enable_perturbation = self.orig_enable_perturbation;
        self.solver.config_mut().time_limit_s = self.orig_time_limit_s;
        if self.basis_moved {
            if self.solver.set_basis(self.parent_basis).is_ok() {
                if let Some(weights) = self.parent_weights {
                    self.solver.set_dse_weights(weights);
                }
            }
        }
    }
}

impl<'a> StrongBranchOracle for DualStrongBranchOracle<'a> {
    fn probe_bound_change(
        &mut self,
        var: usize,
        is_upper: bool,
        new_bound: f64,
        iter_limit: u32,
    ) -> ProbeResult {
        if var >= self.node_lb.len() || !new_bound.is_finite() {
            return ProbeResult::Unchanged;
        }
        if let Some(dl) = self.deadline {
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return ProbeResult::Unchanged;
            }
            self.solver.config_mut().time_limit_s = Some(rem.as_secs_f64().max(1e-4));
        }
        let orig_lo = self.node_lb[var];
        let orig_ub = self.node_ub[var];
        let (probe_lo, probe_ub) = if is_upper {
            (orig_lo, orig_ub.min(new_bound))
        } else {
            (orig_lo.max(new_bound), orig_ub)
        };

        if probe_lo > probe_ub + self.tol.feas {
            return ProbeResult::Infeasible;
        }

        self.probes_executed += 1;

        // Configure bounded dual simplex probe with sound objective cutoff.
        self.solver.config_mut().max_iterations = u64::from(iter_limit.max(1));
        self.solver.config_mut().obj_limit = if self.cutoff_min.is_finite() {
            Some(from_min_bound(self.cutoff_min, self.sense))
        } else {
            None
        };
        // Keep probes deterministic and clean; avoid perturbation overhead on short probes.
        self.solver.config_mut().enable_perturbation = false;

        self.solver.change_col_bound(var, probe_lo, probe_ub);
        let (status, sol) = self.solver.solve_with_status();
        let iters = self.solver.stats().total_iters;
        self.probe_lp_iters += iters;
        if iters > 0 {
            self.basis_moved = true;
        }

        // Restore original column bounds immediately.
        self.solver.change_col_bound(var, orig_lo, orig_ub);

        // If the probe exited abnormally or moved far from parent basis, restore parent basis
        // immediately so the next candidate probe starts from the exact parent LP basis.
        let need_restore = match status {
            DualStatus::NumericalError
            | DualStatus::Infeasible
            | DualStatus::Unbounded
            | DualStatus::TimeLimit
            | DualStatus::IterationLimit => true,
            DualStatus::Optimal | DualStatus::DualCutoff => iters > 16,
        };
        if need_restore && self.basis_moved {
            if self.solver.set_basis(self.parent_basis).is_ok() {
                if let Some(weights) = self.parent_weights {
                    self.solver.set_dse_weights(weights);
                }
            }
            self.basis_moved = false;
        }

        match status {
            DualStatus::Infeasible => ProbeResult::Infeasible,
            DualStatus::DualCutoff => ProbeResult::Cutoff,
            DualStatus::Optimal => {
                if !sol.obj.is_finite() {
                    return ProbeResult::Unchanged;
                }
                let probe_obj_min = to_min_bound(sol.obj, self.sense);
                if self.cutoff_min.is_finite() {
                    let margin = self.tol.opt.max(1e-7 * self.cutoff_min.abs().max(1.0));
                    if probe_obj_min > self.cutoff_min + margin {
                        return ProbeResult::Cutoff;
                    }
                }
                let gain = bound_degradation(self.parent_obj_orig, sol.obj, self.sense);
                ProbeResult::ObjGain(gain)
            }
            DualStatus::IterationLimit
            | DualStatus::TimeLimit
            | DualStatus::NumericalError
            | DualStatus::Unbounded => ProbeResult::Unchanged,
        }
    }
}
