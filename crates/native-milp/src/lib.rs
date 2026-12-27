//! Unified `native-milp` 1.0 MILP/LP solver library.
//!
//! Pure Rust with zero external crate dependencies (only local `nm-*` crates and `std`).
//! Orchestrates parsing, presolve, probing, symmetry breaking, adaptive root LP (Dual Simplex
//! or Barrier + Crossover), cutting planes, primal heuristics, post-root LNS, parallel
//! Branch-and-Cut, composed postsolve, and exact original-space verification / polish.

pub mod config;
pub mod convert;
pub mod solver;
pub mod telemetry;

#[cfg(test)]
mod tests;

pub use config::{SolverConfig, SolverProfile};
pub use convert::{
    exact_eval_obj, exact_feasibility_metrics, load_mip_file, mps_to_mip, polish_original_primal,
    FeasibilityMetrics,
};
pub use solver::{NativeMilpSolver, SolverError};
pub use telemetry::{status_to_canonical, SolveReport, SolveTelemetry, StageTimings};
