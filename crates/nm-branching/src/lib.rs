//! Branching strategies, reliability pseudocosts, strong branching, and node selection
//! for `native-milp`.
//!
//! Zero external crate dependencies (`nm-core` and `std` only). Designed for deterministic
//! single-threaded and parallel Branch-and-Bound execution.

pub mod node_select;
pub mod pseudocost;
pub mod strong;

use nm_core::Sense;

pub use node_select::{
    BoundTrailStore, NodeBranchInfo, NodeDescriptor, NodeSelectionPolicy, NodeSelector,
    NodeSelectorConfig, NodeSelectorStats, SelectReason, TrailRef,
};
pub use pseudocost::{
    compute_node_estimate, HybridWeights, PseudocostConfig, PseudocostDelta, PseudocostManager,
    ScoreRule, SharedPseudocostManager, VarPseudocostDelta,
};
pub use strong::{
    BranchChoice, BranchContext, BranchDecision, BranchingEngine, BranchingStats,
    BranchingStrategy, CandidateRanking, ProbeResult, ReliabilityConfig, StrongBranchOracle,
};

/// Branching direction for an integer variable split at LP value `x*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BranchDir {
    /// Down-branch: tighten upper bound `x_j <= floor(x*_j)`.
    Down = 0,
    /// Up-branch: tighten lower bound `x_j >= ceil(x*_j)`.
    Up = 1,
}

impl BranchDir {
    /// Returns the opposite branching direction.
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            BranchDir::Down => BranchDir::Up,
            BranchDir::Up => BranchDir::Down,
        }
    }

    /// Returns `true` if this direction tightens an upper bound (`Down`).
    #[inline]
    pub const fn is_upper_bound(self) -> bool {
        matches!(self, BranchDir::Down)
    }
}

/// Compact single-variable bound tightening applied at a Branch-and-Bound node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundChange {
    /// Column index of the tightened variable.
    pub var: u32,
    /// `true` tightens upper bound (`x_var <= new_bound`); `false` tightens lower bound (`x_var >= new_bound`).
    pub is_upper: bool,
    /// New tightened bound value.
    pub new_bound: f64,
}

impl BoundChange {
    /// Creates a lower-bound tightening `x_var >= new_bound`.
    #[inline]
    pub fn lower(var: usize, new_bound: f64) -> Self {
        let var_u32 = u32::try_from(var).expect("variable index exceeds u32::MAX");
        Self {
            var: var_u32,
            is_upper: false,
            new_bound,
        }
    }

    /// Creates an upper-bound tightening `x_var <= new_bound`.
    #[inline]
    pub fn upper(var: usize, new_bound: f64) -> Self {
        let var_u32 = u32::try_from(var).expect("variable index exceeds u32::MAX");
        Self {
            var: var_u32,
            is_upper: true,
            new_bound,
        }
    }

    /// Returns the variable index as `usize`.
    #[inline]
    pub const fn var_index(self) -> usize {
        self.var as usize
    }

    /// Applies this bound change in place to `(lower, upper)` bound slices,
    /// only tightening (never loosening) existing bounds.
    #[inline]
    pub fn apply(self, lower: &mut [f64], upper: &mut [f64]) {
        let idx = self.var as usize;
        if self.is_upper {
            if self.new_bound < upper[idx] {
                upper[idx] = self.new_bound;
            }
        } else if self.new_bound > lower[idx] {
            lower[idx] = self.new_bound;
        }
    }
}

/// Computes the non-negative LP relaxation degradation (worsening) from `parent_obj` to `child_obj`
/// according to the problem optimization `sense`.
///
/// Small negative values caused by numerical tolerances are clamped to `0.0`.
#[inline]
pub fn bound_degradation(parent_obj: f64, child_obj: f64, sense: Sense) -> f64 {
    if !parent_obj.is_finite() || !child_obj.is_finite() {
        return 0.0;
    }
    let diff = match sense {
        Sense::Min => child_obj - parent_obj,
        Sense::Max => parent_obj - child_obj,
    };
    diff.max(0.0)
}

/// Converts a problem-sense objective/bound value into minimization space
/// (where smaller values are better dual bounds / better estimates).
#[inline]
pub fn to_min_bound(val: f64, sense: Sense) -> f64 {
    match sense {
        Sense::Min => val,
        Sense::Max => -val,
    }
}

/// Converts a minimization-space bound value back to the original problem `sense`.
#[inline]
pub fn from_min_bound(min_val: f64, sense: Sense) -> f64 {
    match sense {
        Sense::Min => min_val,
        Sense::Max => -min_val,
    }
}

#[cfg(test)]
mod tests;
