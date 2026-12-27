//! Live, deadlock-free LNS Sub-MIP Improvement Engine (`nm-lns-bridge`) for `native-milp`.
//!
//! Pure Rust with zero external crate dependencies (local `nm-*` path crates and `std` only).
//! Bridges `nm-heur-lns` (`Rins`, `Dins`, `Crossover`, `LocalBranching`, `Mutation`,
//! `AdaptiveLnsScheduler`, `SharedSolutionPool`) to a fast presolved, single-threaded,
//! node- and time-budgeted `nm-node` + `nm-bb-tree` sub-MIP solver.
//!
//! # Main Components
//! - [`RealSubMipOracle`]: implements [`nm_heur_lns::SubMipOracle`] via fast 1-2 round
//!   `nm_presolve::presolve` (instant bail on `Infeasible`/`Solved`), single-threaded
//!   `nm_node::solve_mip_bc` with strict node/time/cutoff limits, exact `UndoStack` uncrushing,
//!   and feasibility verification.
//! - [`LnsController`]: high-level driver supporting both:
//!   1. **Post-root / Pre-B&B LNS Polish**: quick 1-3 round adaptive LNS (`Rins`,
//!      `LocalBranching`, `Mutation`) under a tight wall-clock budget (e.g. 50-150 ms) to
//!      crush primal gap before B&B starts.
//!   2. **Periodic In-Tree LNS**: callable from B&B every `K` nodes or on new incumbents
//!      with strict wall-clock budget caps (`<= 5%` of total solve time) and lock-free
//!      snapshot solving against [`SharedSolutionPool`].
//! - [`LnsSolutionHook`]: deadlock-free [`nm_bb_tree::SolutionPoolHook`] adapter that feeds
//!   B&B worker incumbents directly into [`SharedSolutionPool`] in original problem sense.

pub mod controller;
pub mod oracle;

#[cfg(test)]
mod tests;

pub use controller::{
    InTreeLnsConfig, InTreeLnsStepReport, LnsController, LnsControllerConfig, LnsControllerStats,
    LnsNodeHook, LnsPolishReport, LnsRoundRecord, LnsSolutionHook, PostRootPolishConfig,
};
pub use oracle::{RealSubMipOracle, SubMipOracleConfig, SubMipOracleStats};

pub use nm_heur_lns::{
    verify_mip_feasible, AdaptiveLnsScheduler, CrossoverConfig, DinsConfig, InsertOutcome,
    LnsDecision, LnsKind, LnsOutcome, LnsRunner, LnsRunnerConfig, LnsStatus, LocalBranchingConfig,
    MutationLnsConfig, MutationStrategy, PoolConfig, PoolEntry, PoolError, RinsConfig,
    SchedulerConfig, SharedSolutionPool, SolutionPool, SubMipLimits, SubMipOracle,
};
