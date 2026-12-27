//! In-Tree Root Restart and Global Bound Harvesting Controller (`nm-restart`) for `native-milp`.
//!
//! Pure Rust, zero external crate dependencies (`nm-core`, `nm-presolve`, `nm-presolve-ext`,
//! `nm-probing`, `nm-bb-tree`, and `std` only).
//!
//! # Architecture
//! - [`policy`]: [`RestartPolicy`] & [`RestartPolicyConfig`] monitoring bounded B&B pilot
//!   windows (`pilot_nodes = 150..500`, `pilot_time_s`) with high-signal triggers (global
//!   integer fixings, first incumbent / major gap drop, short global conflict cut batches),
//!   anti-thrashing cooldowns, near-solved gap guards, and remaining time-budget guards.
//! - [`harvest`]: [`HarvestedKnowledge`], [`apply_harvested_to_mip`], and
//!   [`apply_harvested_with_undo`] strictly intersecting global bounds, filtering short global
//!   cuts, re-applying `nm-presolve` / `nm-presolve-ext`, preserving verified warm incumbents,
//!   and enforcing dual-bound monotonicity (`max` for `Min`, `min` for `Max`).
//! - [`undo`]: [`compose_undo_stacks`], [`UndoChain`], and [`project_primal_forward`] for exact
//!   multi-restart postsolve back to the original MIP space.
//! - [`collector`]: [`DiscoveryHarvestBuffer`] and [`HarvestingEvaluator`] wrapping any
//!   `nm_bb_tree::NodeEvaluator` with lock-free fast-path discovery collection and optional live
//!   pilot monitoring (zero wasted nodes when no restart triggers).
//! - [`controller`]: [`RestartController`] orchestrating multi-round pilot-and-restart solving.

pub mod collector;
pub mod controller;
pub mod harvest;
pub mod policy;
pub mod undo;

#[cfg(test)]
mod tests;

pub use collector::{DiscoveryHarvestBuffer, HarvestingEvaluator, LivePilotConfig};
pub use controller::{
    RestartController, RestartRoundContext, RestartSolveResult, RestartStats, RoundSearchOutcome,
};
pub use harvest::{
    apply_harvested_to_mip, apply_harvested_with_undo, count_active_integers, from_min_sense_bound,
    infeasible_dual_bound, is_better_incumbent, merge_dual_bound, to_min_sense_bound,
    trivial_dual_bound, HarvestApplyStats, HarvestConfig, HarvestPresolveMode, HarvestedIncumbent,
    HarvestedKnowledge, RestartApplyResult, RestartApplyStatus,
};
pub use policy::{
    PilotBudget, PilotSnapshot, RestartDecision, RestartPolicy, RestartPolicyConfig,
    RestartTriggerReason, SkipRestartReason,
};
pub use undo::{compose_undo_stacks, project_primal_forward, UndoChain};
