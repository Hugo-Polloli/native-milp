use std::sync::Arc;

use nm_core::Basis;

use crate::shared::SharedState;

/// Compact shared ancestor-chain node storing variable bound tightenings `(col, lower, upper)`.
///
/// Using an `Arc<NodeDelta>` parent chain allows branching to create children in `O(1)` time
/// and memory (typically 1 bound change per child) without cloning ancestor bound vectors.
/// Implements an iterative `Drop` so deep trees (tens of thousands of levels) never overflow
/// the thread stack when a branch is pruned.
#[derive(Debug, Clone)]
pub struct NodeDelta {
    pub parent: Option<Arc<NodeDelta>>,
    /// Bound updates applied at this node: `(col_idx, lower, upper)`.
    pub changes: Vec<(u32, f64, f64)>,
}

impl NodeDelta {
    /// Creates a new delta link attached to an optional parent chain.
    pub fn new(parent: Option<Arc<NodeDelta>>, changes: Vec<(u32, f64, f64)>) -> Arc<Self> {
        Arc::new(Self { parent, changes })
    }
}

impl Drop for NodeDelta {
    fn drop(&mut self) {
        let mut cur = self.parent.take();
        while let Some(arc) = cur {
            match Arc::try_unwrap(arc) {
                Ok(mut inner) => {
                    cur = inner.parent.take();
                }
                Err(_) => break,
            }
        }
    }
}

/// Compact Branch-and-Bound tree node (canonical minimization convention).
///
/// Supports both:
/// - **Delta-encoded ancestor chains** (`parent_delta` + local `bound_changes`) via
///   [`BbNode::make_child`] for `O(1)` memory per node on deep trees, and
/// - **Explicit flat bound lists** (`parent_delta: None`, `bound_changes: Vec<(u32, f64, f64)>`).
///
/// Warm-start simplex bases are wrapped in `Option<Arc<Basis>>` so sibling children share
/// one immutable parent basis without duplicating memory.
#[derive(Debug, Clone)]
pub struct BbNode {
    /// Unique monotonic node identifier (assigned by the engine when `0`).
    pub id: u64,
    /// Parent node identifier (`0` for root).
    pub parent_id: u64,
    /// Tree depth (`0` for root).
    pub depth: u32,
    /// Valid LP relaxation lower bound for this subtree (minimization form).
    pub lower_bound: f64,
    /// Estimated best integer objective in this subtree (used for plunging / best-estimate).
    pub estimate: f64,
    /// Optional shared parent bound-delta chain.
    pub parent_delta: Option<Arc<NodeDelta>>,
    /// Bound changes introduced at this node: `(col_idx, new_lower, new_upper)`.
    pub bound_changes: Vec<(u32, f64, f64)>,
    /// Optional warm-start simplex basis hint (shared via `Arc` across siblings).
    pub basis: Option<Arc<Basis>>,
    /// Optional warm-start DSE / Devex pricing weights paired with `basis` (shared via `Arc`
    /// across siblings) to eliminate tree-jump LP iteration inflation.
    pub warm_dse_weights: Option<Arc<Vec<f64>>>,
}

impl BbNode {
    /// Creates a root node with the given initial lower bound (e.g. `f64::NEG_INFINITY` or
    /// root LP bound).
    pub fn root(lower_bound: f64) -> Self {
        Self {
            id: 1,
            parent_id: 0,
            depth: 0,
            lower_bound,
            estimate: lower_bound,
            parent_delta: None,
            bound_changes: Vec::new(),
            basis: None,
            warm_dse_weights: None,
        }
    }

    /// Creates a root node with an explicit initial basis hint.
    pub fn root_with_basis(lower_bound: f64, basis: Basis) -> Self {
        let mut node = Self::root(lower_bound);
        node.basis = Some(Arc::new(basis));
        node
    }

    /// Creates a root node with an explicit initial basis and paired DSE / Devex weights.
    pub fn root_with_basis_and_weights(
        lower_bound: f64,
        basis: Basis,
        weights: Vec<f64>,
    ) -> Self {
        let mut node = Self::root(lower_bound);
        node.basis = Some(Arc::new(basis));
        node.warm_dse_weights = Some(Arc::new(weights));
        node
    }

    /// Attaches optional warm-start DSE / Devex weights to this node.
    #[inline]
    pub fn with_warm_dse_weights(mut self, weights: Option<Arc<Vec<f64>>>) -> Self {
        self.warm_dse_weights = weights;
        self
    }

    /// Creates a node with explicit bound changes (flat representation, no parent chain).
    pub fn with_bounds(
        depth: u32,
        lower_bound: f64,
        estimate: f64,
        bound_changes: Vec<(u32, f64, f64)>,
        basis: Option<Arc<Basis>>,
    ) -> Self {
        Self {
            id: 0,
            parent_id: 0,
            depth,
            lower_bound,
            estimate,
            parent_delta: None,
            bound_changes,
            basis,
            warm_dse_weights: None,
        }
    }

    /// Packs `self`'s delta chain and local `bound_changes` into an `Arc<NodeDelta>` that
    /// multiple children can share without duplicating ancestor changes.
    pub fn into_shared_delta(&self) -> Option<Arc<NodeDelta>> {
        if self.bound_changes.is_empty() {
            self.parent_delta.clone()
        } else {
            Some(NodeDelta::new(
                self.parent_delta.clone(),
                self.bound_changes.clone(),
            ))
        }
    }

    /// Constructs a child node inheriting all ancestor bound changes via an `O(1)` shared
    /// `NodeDelta` link. Call [`BbNode::into_shared_delta`] once and pass it to
    /// [`BbNode::child_from_shared_delta`] when creating multiple siblings to share a single
    /// parent allocation.
    pub fn make_child(
        &self,
        bound_changes: Vec<(u32, f64, f64)>,
        lower_bound: f64,
        estimate: f64,
        basis: Option<Arc<Basis>>,
    ) -> Self {
        let shared_delta = self.into_shared_delta();
        self.child_from_shared_delta(shared_delta, bound_changes, lower_bound, estimate, basis)
    }

    /// Constructs a child node sharing a pre-built parent `NodeDelta` across siblings.
    pub fn child_from_shared_delta(
        &self,
        parent_delta: Option<Arc<NodeDelta>>,
        bound_changes: Vec<(u32, f64, f64)>,
        lower_bound: f64,
        estimate: f64,
        basis: Option<Arc<Basis>>,
    ) -> Self {
        self.child_from_shared_delta_with_weights(
            parent_delta,
            bound_changes,
            lower_bound,
            estimate,
            basis,
            None,
        )
    }

    /// Constructs a child node sharing a pre-built parent `NodeDelta`, warm-start basis,
    /// and paired DSE / Devex pricing weights across siblings.
    pub fn child_from_shared_delta_with_weights(
        &self,
        parent_delta: Option<Arc<NodeDelta>>,
        bound_changes: Vec<(u32, f64, f64)>,
        lower_bound: f64,
        estimate: f64,
        basis: Option<Arc<Basis>>,
        warm_dse_weights: Option<Arc<Vec<f64>>>,
    ) -> Self {
        let lb = lower_bound.max(self.lower_bound);
        Self {
            id: 0,
            parent_id: self.id,
            depth: self.depth.saturating_add(1),
            lower_bound: lb,
            estimate: estimate.max(lb),
            parent_delta,
            bound_changes,
            basis,
            warm_dse_weights,
        }
    }

    /// Collects all bound changes along the root-to-node path in top-down order
    /// (oldest ancestor first, local `bound_changes` last).
    pub fn collect_bound_changes(&self) -> Vec<(u32, f64, f64)> {
        let mut chain: Vec<&[(u32, f64, f64)]> = Vec::new();
        if !self.bound_changes.is_empty() {
            chain.push(&self.bound_changes);
        }
        let mut cur = self.parent_delta.as_deref();
        while let Some(link) = cur {
            if !link.changes.is_empty() {
                chain.push(&link.changes);
            }
            cur = link.parent.as_deref();
        }
        let total: usize = chain.iter().map(|s| s.len()).sum();
        let mut out = Vec::with_capacity(total);
        for slice in chain.into_iter().rev() {
            out.extend_from_slice(slice);
        }
        out
    }

    /// Materializes effective variable bounds `[out_lower, out_upper]` for this node starting
    /// from `(root_lower, root_upper)`, applying ancestor-to-leaf tightenings monotonically.
    ///
    /// Returns `false` if any variable domain becomes empty (`out_lower[c] > out_upper[c]`),
    /// allowing immediate domain-infeasibility pruning without solving an LP.
    pub fn materialize_bounds(
        &self,
        root_lower: &[f64],
        root_upper: &[f64],
        out_lower: &mut [f64],
        out_upper: &mut [f64],
    ) -> bool {
        debug_assert_eq!(root_lower.len(), out_lower.len());
        debug_assert_eq!(root_upper.len(), out_upper.len());
        out_lower.copy_from_slice(root_lower);
        out_upper.copy_from_slice(root_upper);

        let mut chain: Vec<&[(u32, f64, f64)]> = Vec::new();
        if !self.bound_changes.is_empty() {
            chain.push(&self.bound_changes);
        }
        let mut cur = self.parent_delta.as_deref();
        while let Some(link) = cur {
            if !link.changes.is_empty() {
                chain.push(&link.changes);
            }
            cur = link.parent.as_deref();
        }

        for slice in chain.into_iter().rev() {
            for &(col, lb, ub) in slice {
                let c = col as usize;
                if lb > out_lower[c] {
                    out_lower[c] = lb;
                }
                if ub < out_upper[c] {
                    out_upper[c] = ub;
                }
                if out_lower[c] > out_upper[c] {
                    return false;
                }
            }
        }
        true
    }
}

/// Outcome returned by [`NodeEvaluator::evaluate_node`] for a single Branch-and-Bound node.
#[derive(Debug, Clone)]
pub enum NodeOutcome {
    /// Node was pruned by bound (`lp_lower_bound >= cutoff`) or domain logic.
    Pruned,
    /// Node LP relaxation or domain propagation proved infeasibility.
    Infeasible,
    /// Node LP solution is integer-feasible with `(primal_vector, objective_value)`.
    Integral(Vec<f64>, f64),
    /// Node LP is fractional and produced child subproblems along with its tightened LP
    /// relaxation lower bound.
    ///
    /// The engine clamps each child's `lower_bound` to at least `tightened_lb.max(node.lower_bound)`
    /// to preserve dual-bound soundness against minor floating-point noise.
    Branch(Vec<BbNode>, f64),
    /// Evaluation hit a time, iteration, or resource limit before finishing the node.
    /// The engine preserves `node.lower_bound` in the global dual bound and stops cleanly.
    LimitReached,
}

/// Per-worker Branch-and-Bound node evaluator trait.
///
/// Each worker thread owns its own `NodeEvaluator` instance (holding a thread-local reusable
/// LP solver, LU factorization workspace, cut separator, and domain propagator), guaranteeing
/// zero cross-thread lock contention during LP solves.
pub trait NodeEvaluator {
    /// Evaluates a single `node` against the current minimization `cutoff` and `shared` state.
    ///
    /// Implementations may read global bound tightenings/cuts from `shared` and publish new
    /// globally valid bound tightenings or cuts back to `shared`.
    fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, shared: &SharedState) -> NodeOutcome;

    /// Optional hook returning LP simplex/barrier iterations executed since the previous call.
    /// Aggregated into [`crate::BbStats::lp_iters`].
    fn take_lp_iters(&mut self) -> u64 {
        0
    }
}
