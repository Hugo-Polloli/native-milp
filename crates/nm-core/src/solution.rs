use crate::basis::Basis;
use crate::problem::Sense;

/// Termination status of an LP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LpStatus {
    Optimal = 0,
    Infeasible = 1,
    Unbounded = 2,
    InfeasibleOrUnbounded = 3,
    TimeLimit = 4,
    IterationLimit = 5,
    NumericalError = 6,
    NotSolved = 7,
}

/// Complete solution returned by an LP solver (simplex or barrier + crossover).
#[derive(Debug, Clone)]
pub struct LpSolution {
    pub status: LpStatus,
    pub obj: f64,
    pub primal: Vec<f64>,
    pub dual: Vec<f64>,
    pub reduced_costs: Vec<f64>,
    pub basis: Option<Basis>,
    pub iterations: u64,
    pub solve_time_s: f64,
}

impl LpSolution {
    /// Creates an empty/unsolved LP solution with the given status.
    pub fn empty(status: LpStatus) -> Self {
        Self {
            status,
            obj: f64::NAN,
            primal: Vec::new(),
            dual: Vec::new(),
            reduced_costs: Vec::new(),
            basis: None,
            iterations: 0,
            solve_time_s: 0.0,
        }
    }
}

/// Termination status of a MILP solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MipStatus {
    Optimal = 0,
    Feasible = 1,
    Infeasible = 2,
    Unbounded = 3,
    InfeasibleOrUnbounded = 4,
    TimeLimit = 5,
    NodeLimit = 6,
    NumericalError = 7,
    NotSolved = 8,
}

/// Complete solution returned by the MILP solver.
#[derive(Debug, Clone)]
pub struct MipSolution {
    pub status: MipStatus,
    pub primal: Vec<f64>,
    pub obj: f64,
    pub dual_bound: f64,
    pub gap: f64,
    pub nodes: u64,
    pub solve_time_s: f64,
    pub lp_iters: u64,
}

impl MipSolution {
    /// Creates an empty MIP solution with the given status.
    pub fn empty(status: MipStatus, sense: Sense) -> Self {
        let (obj, dual_bound) = match sense {
            Sense::Min => (f64::INFINITY, f64::NEG_INFINITY),
            Sense::Max => (f64::NEG_INFINITY, f64::INFINITY),
        };
        Self {
            status,
            primal: Vec::new(),
            obj,
            dual_bound,
            gap: f64::INFINITY,
            nodes: 0,
            solve_time_s: 0.0,
            lp_iters: 0,
        }
    }
}

/// Computes standard relative MIP optimality gap:
/// `max(0, signed_diff) / max(1e-10, |primal_obj|)`.
///
/// Returns `f64::INFINITY` if either bound is non-finite, and `0.0` if bounds meet within `1e-12`.
pub fn compute_mip_gap(primal_obj: f64, dual_bound: f64, sense: Sense) -> f64 {
    if !primal_obj.is_finite() || !dual_bound.is_finite() {
        return f64::INFINITY;
    }
    let diff = match sense {
        Sense::Min => primal_obj - dual_bound,
        Sense::Max => dual_bound - primal_obj,
    };
    if diff <= 1e-12 {
        return 0.0;
    }
    diff / primal_obj.abs().max(1e-10)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_gap_min_and_max() {
        assert_eq!(compute_mip_gap(100.0, 100.0, Sense::Min), 0.0);
        assert!((compute_mip_gap(100.0, 90.0, Sense::Min) - 0.1).abs() < 1e-12);
        assert!((compute_mip_gap(100.0, 110.0, Sense::Max) - 0.1).abs() < 1e-12);
        assert_eq!(compute_mip_gap(f64::INFINITY, 50.0, Sense::Min), f64::INFINITY);
        assert_eq!(compute_mip_gap(0.0, 0.0, Sense::Min), 0.0);
    }
}
