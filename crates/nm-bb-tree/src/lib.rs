//! High-throughput, cache-aware Work-Stealing Parallel Branch-and-Bound Tree Engine
//! for `native-milp`.
//!
//! Zero external crate dependencies (`nm-core` and `std` only). Tuned for the AMD Ryzen 7
//! 9800X3D (8 physical cores, 96 MiB shared 3D V-Cache, 80 MiB active worker L3 guard).
//!
//! # Architecture
//! - [`BbConfig`] / [`WorkerFootprint`] / [`ThreadPlan`]: physical-core default capping and
//!   automatic L3 3D V-Cache worker throttling (`max(1, floor(80 MiB / worker_bytes))`).
//! - [`BbNode`] / [`NodeDelta`] / [`NodeEvaluator`] / [`NodeOutcome`]: compact delta-encoded
//!   tree nodes with shared `Arc<Basis>` warm starts and zero-lock per-worker evaluators.
//! - [`SharedState`]: lock-free atomic incumbent objective, `RwLock`-protected best primal and
//!   [`SolutionPoolHook`], race-free global dual-bound tracker with steal-epoch handshake, and
//!   lock-free fast-check broadcast ring buffer for global bound tightenings and cuts.
//! - [`BbEngine`]: single-threaded root ramp-up (`>= 2 * n_workers` open nodes) followed by
//!   per-worker plunging/best-estimate search with best-bound work stealing and provably
//!   race-free termination detection.

pub mod config;
pub mod engine;
pub mod node;
pub mod pool;
pub mod queue;
pub mod shared;

pub use config::{
    BbConfig, NodeSelectionPolicy, ThreadPlan, WorkerFootprint, DEFAULT_L3_BUDGET_BYTES,
    DEFAULT_PHYSICAL_CORES, DEFAULT_WORKER_SPIN_NS,
};
pub use engine::{BbEngine, BbResult, BbStats};
pub use node::{BbNode, NodeDelta, NodeEvaluator, NodeOutcome};
pub use shared::{GlobalDiscovery, SharedState, SolutionPoolHook, SolutionRecord, StopReason};

#[cfg(test)]
mod tests;
