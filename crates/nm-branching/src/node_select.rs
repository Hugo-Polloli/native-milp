//! Branch-and-Bound node representation, path-compressed bound trail storage,
//! and hybrid Plunging + Best-Estimate / Best-Bound open-tree priority queue.
//!
//! All bounds and estimates in [`NodeSelector`] follow minimization convention
//! (smaller `lower_bound` is a better/looser dual bound; nodes with `lower_bound >= cutoff`
//! are pruned). For maximization problems, convert bounds with [`crate::to_min_bound`]
//! and [`crate::from_min_bound`].

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use nm_core::Basis;

use crate::{BoundChange, BranchDir};

/// Total-order wrapper around `f64` canonicalizing `-0.0` to `+0.0`.
#[derive(Debug, Clone, Copy)]
struct OrdF64(f64);

impl OrdF64 {
    #[inline]
    fn new(v: f64) -> Self {
        debug_assert!(!v.is_nan(), "OrdF64 cannot hold NaN");
        let c = if v == 0.0 { 0.0 } else { v };
        Self(c)
    }

    #[inline]
    fn get(self) -> f64 {
        self.0
    }
}

impl PartialEq for OrdF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Handle to a path-compressed node bound trail in [`BoundTrailStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TrailRef(u32);

impl TrailRef {
    /// Empty root trail with no bound changes.
    pub const ROOT: Self = Self(0);

    /// Returns the raw segment index.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

#[derive(Debug, Clone, Copy)]
struct TrailSegment {
    parent: TrailRef,
    start: u32,
    len: u32,
    chain_len: u16,
}

/// Arena storing path-compressed parent-linked bound-change trails for deep B&B trees.
///
/// Every `compress_interval` ancestor hops, a new segment is flattened into a deduplicated
/// tightest-bound checkpoint anchored at [`TrailRef::ROOT`], bounding path reconstruction cost.
#[derive(Debug, Clone)]
pub struct BoundTrailStore {
    segments: Vec<TrailSegment>,
    changes: Vec<BoundChange>,
    compress_interval: u16,
}

impl Default for BoundTrailStore {
    fn default() -> Self {
        Self::new(64)
    }
}

impl BoundTrailStore {
    /// Creates an empty store that checkpoints ancestor chains every `compress_interval` hops
    /// (`0` disables automatic checkpoint compression).
    pub fn new(compress_interval: u16) -> Self {
        Self {
            segments: vec![TrailSegment {
                parent: TrailRef::ROOT,
                start: 0,
                len: 0,
                chain_len: 0,
            }],
            changes: Vec::new(),
            compress_interval,
        }
    }

    /// Number of stored trail nodes (including [`TrailRef::ROOT`]).
    #[inline]
    pub fn len(&self) -> usize {
        self.segments.len()
    }

    /// Returns `true` if only the root segment exists.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.segments.len() <= 1
    }

    /// Total number of [`BoundChange`] entries stored in the arena.
    #[inline]
    pub fn total_changes(&self) -> usize {
        self.changes.len()
    }

    /// Appends a child trail segment with `deltas` relative to `parent`.
    pub fn push_node(&mut self, parent: TrailRef, deltas: &[BoundChange]) -> TrailRef {
        assert!(
            parent.index() < self.segments.len(),
            "invalid parent TrailRef"
        );
        if deltas.is_empty() {
            return parent;
        }
        let parent_chain = self.segments[parent.index()].chain_len;
        let next_chain = parent_chain.saturating_add(1);

        if self.compress_interval > 0 && next_chain >= self.compress_interval {
            let mut full = self.compress_path(parent);
            full.extend_from_slice(deltas);
            let compacted = compact_bound_changes(&full);
            let start = u32::try_from(self.changes.len()).expect("trail store overflow");
            let len = u32::try_from(compacted.len()).expect("segment overflow");
            self.changes.extend_from_slice(&compacted);
            let id = u32::try_from(self.segments.len()).expect("trail segment overflow");
            self.segments.push(TrailSegment {
                parent: TrailRef::ROOT,
                start,
                len,
                chain_len: 1,
            });
            TrailRef(id)
        } else {
            let start = u32::try_from(self.changes.len()).expect("trail store overflow");
            let len = u32::try_from(deltas.len()).expect("segment overflow");
            self.changes.extend_from_slice(deltas);
            let id = u32::try_from(self.segments.len()).expect("trail segment overflow");
            self.segments.push(TrailSegment {
                parent,
                start,
                len,
                chain_len: next_chain,
            });
            TrailRef(id)
        }
    }

    /// Materializes all bound changes from root to `trail` in root-to-leaf order.
    pub fn materialize_path(&self, trail: TrailRef, out: &mut Vec<BoundChange>) {
        out.clear();
        let mut chain = Vec::new();
        let mut cur = trail;
        while cur != TrailRef::ROOT {
            chain.push(cur);
            cur = self.segments[cur.index()].parent;
        }
        for &seg_ref in chain.iter().rev() {
            let seg = self.segments[seg_ref.index()];
            let s = seg.start as usize;
            let e = s + seg.len as usize;
            out.extend_from_slice(&self.changes[s..e]);
        }
    }

    /// Compresses the full root-to-`trail` path into a canonical minimal list containing at most
    /// one tightest lower bound and one tightest upper bound per touched variable.
    pub fn compress_path(&self, trail: TrailRef) -> Vec<BoundChange> {
        let mut raw = Vec::new();
        self.materialize_path(trail, &mut raw);
        compact_bound_changes(&raw)
    }

    /// Applies all bound changes along `trail` onto `(lower, upper)` bound slices.
    /// Returns `true` if every touched variable remains feasible (`lower <= upper + feas_tol`).
    pub fn apply_to_bounds(
        &self,
        trail: TrailRef,
        lower: &mut [f64],
        upper: &mut [f64],
        feas_tol: f64,
    ) -> bool {
        let mut raw = Vec::new();
        self.materialize_path(trail, &mut raw);
        let mut feasible = true;
        for bc in raw {
            bc.apply(lower, upper);
            let idx = bc.var_index();
            if lower[idx] > upper[idx] + feas_tol {
                feasible = false;
            }
        }
        feasible
    }
}

/// Deduplicates a sequence of [`BoundChange`]s keeping only the tightest bound per `(var, is_upper)`.
fn compact_bound_changes(changes: &[BoundChange]) -> Vec<BoundChange> {
    let mut tightest: BTreeMap<(u32, bool), f64> = BTreeMap::new();
    for &bc in changes {
        tightest
            .entry((bc.var, bc.is_upper))
            .and_modify(|cur| {
                if bc.is_upper {
                    if bc.new_bound < *cur {
                        *cur = bc.new_bound;
                    }
                } else if bc.new_bound > *cur {
                    *cur = bc.new_bound;
                }
            })
            .or_insert(bc.new_bound);
    }
    tightest
        .into_iter()
        .map(|((var, is_upper), new_bound)| BoundChange {
            var,
            is_upper,
            new_bound,
        })
        .collect()
}

/// Branching provenance recorded on a child node for delayed pseudocost updates after LP solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeBranchInfo {
    pub var: u32,
    pub dir: BranchDir,
    pub parent_lp_val: f64,
    pub branch_bound: f64,
    pub parent_lp_obj: f64,
}

/// Compact open-tree Branch-and-Bound node descriptor.
#[derive(Debug, Clone)]
pub struct NodeDescriptor {
    pub node_id: u64,
    pub parent_id: Option<u64>,
    pub depth: u32,
    /// Valid dual lower bound (in minimization space) inherited from the parent or probe.
    pub lower_bound: f64,
    /// Estimated best integer objective in this subtree (in minimization space).
    pub estimate: f64,
    /// Local bound-change delta list applied relative to the parent node.
    pub bound_changes: Vec<BoundChange>,
    /// Optional path-compressed trail handle in a [`BoundTrailStore`].
    pub trail_ref: Option<TrailRef>,
    /// Optional branching decision that created this node.
    pub branch_info: Option<NodeBranchInfo>,
    /// Optional warm-start simplex basis from the parent LP solve.
    pub warm_basis: Option<Basis>,
}

impl NodeDescriptor {
    /// Creates a new root node descriptor at depth `0`.
    pub fn root(node_id: u64, lower_bound: f64, estimate: f64) -> Self {
        assert!(!lower_bound.is_nan(), "node lower_bound must not be NaN");
        let safe_est = if estimate.is_nan() {
            lower_bound
        } else {
            estimate
        };
        Self {
            node_id,
            parent_id: None,
            depth: 0,
            lower_bound,
            estimate: safe_est,
            bound_changes: Vec::new(),
            trail_ref: Some(TrailRef::ROOT),
            branch_info: None,
            warm_basis: None,
        }
    }

    /// Creates a child node descriptor with a single branching bound change.
    pub fn child(
        node_id: u64,
        parent_id: u64,
        depth: u32,
        lower_bound: f64,
        estimate: f64,
        bound_changes: Vec<BoundChange>,
        branch_info: Option<NodeBranchInfo>,
    ) -> Self {
        assert!(!lower_bound.is_nan(), "node lower_bound must not be NaN");
        let safe_est = if estimate.is_nan() {
            lower_bound
        } else {
            estimate
        };
        Self {
            node_id,
            parent_id: Some(parent_id),
            depth,
            lower_bound,
            estimate: safe_est,
            bound_changes,
            trail_ref: None,
            branch_info,
            warm_basis: None,
        }
    }
}

/// High-level node selection policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeSelectionPolicy {
    /// SCIP/HiGHS-style hybrid: plunge down preferred children up to `max_plunge_depth`,
    /// restart plunges at Best-Estimate (or Best-Bound), and periodically pull global Best-Bound.
    HybridPlunge,
    /// Pure global Best-Bound (minimum `lower_bound`).
    BestBound,
    /// Pure global Best-Estimate (minimum `estimate`).
    BestEstimate,
    /// Pure Depth-First Search (LIFO plunge stack, falling back to deepest node).
    DepthFirst,
}

/// Reason why [`NodeSelector::pop_with_reason`] selected a particular node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SelectReason {
    Plunge,
    BestBound,
    BestEstimate,
    DepthFirst,
}

/// Configuration for [`NodeSelector`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NodeSelectorConfig {
    /// Active node selection policy.
    pub policy: NodeSelectionPolicy,
    /// Maximum consecutive plunge steps before restarting at Best-Estimate / Best-Bound.
    pub max_plunge_depth: u32,
    /// In `HybridPlunge`, force a global Best-Bound pull every `best_bound_freq` pops
    /// (`0` disables periodic Best-Bound pulls).
    pub best_bound_freq: u64,
    /// When restarting after a plunge finishes, use Best-Estimate if `true`, else Best-Bound.
    pub use_best_estimate_on_restart: bool,
    /// If the number of stored open nodes reaches this threshold, bias toward Best-Bound
    /// more aggressively (`0` disables threshold override).
    pub open_nodes_bb_threshold: usize,
    /// Tolerance deducted from `cutoff` when pruning (`lower_bound >= cutoff - cutoff_tol`).
    /// Default `0.0` (exact pruning: only prune nodes with `lower_bound >= cutoff`).
    pub cutoff_tol: f64,
}

impl Default for NodeSelectorConfig {
    fn default() -> Self {
        Self {
            policy: NodeSelectionPolicy::HybridPlunge,
            max_plunge_depth: 20,
            best_bound_freq: 10,
            use_best_estimate_on_restart: true,
            open_nodes_bb_threshold: 0,
            cutoff_tol: 0.0,
        }
    }
}

/// Telemetry counters for [`NodeSelector`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeSelectorStats {
    pub pushed: u64,
    pub popped: u64,
    pub popped_plunge: u64,
    pub popped_best_bound: u64,
    pub popped_best_estimate: u64,
    pub popped_depth_first: u64,
    pub pruned_on_push: u64,
    pub pruned_lazy: u64,
    pub pruned_eager: u64,
}

/// Open-tree priority queue with exact global lower-bound tracking and O(1) lazy cutoff pruning.
///
/// Maintains synchronized `BTreeSet` indices by `lower_bound`, by `estimate`, and by `depth`
/// plus a plunge stack, ensuring that:
/// - Every live open node (including plunge-stack nodes) is represented in `by_bound`.
/// - [`Self::min_lower_bound`] is always exact across all surviving open nodes (`lower_bound < cutoff - cutoff_tol`).
/// - [`Self::update_cutoff`] runs in O(1) time without scanning the queue.
#[derive(Debug, Clone)]
pub struct NodeSelector {
    config: NodeSelectorConfig,
    nodes: HashMap<u64, NodeDescriptor>,
    /// Exact index ordered by `(lower_bound, estimate, node_id)`.
    by_bound: BTreeSet<(OrdF64, OrdF64, u64)>,
    /// Exact index ordered by `(estimate, lower_bound, node_id)`.
    by_estimate: BTreeSet<(OrdF64, OrdF64, u64)>,
    /// Exact index ordered by `(Reverse(depth), lower_bound, node_id)` via `u32::MAX - depth`.
    by_depth: BTreeSet<(u32, OrdF64, u64)>,
    /// Plunge preference stack of `node_id`s (nodes also stay in `nodes`/`by_bound`/`by_estimate`).
    plunge_stack: Vec<u64>,
    cutoff: f64,
    current_plunge_steps: u32,
    pops_since_best_bound: u64,
    stats: NodeSelectorStats,
}

impl NodeSelector {
    /// Creates a new selector with default configuration (`HybridPlunge`).
    pub fn new() -> Self {
        Self::with_config(NodeSelectorConfig::default())
    }

    /// Creates a new selector with custom [`NodeSelectorConfig`].
    pub fn with_config(config: NodeSelectorConfig) -> Self {
        Self {
            config,
            nodes: HashMap::new(),
            by_bound: BTreeSet::new(),
            by_estimate: BTreeSet::new(),
            by_depth: BTreeSet::new(),
            plunge_stack: Vec::new(),
            cutoff: f64::INFINITY,
            current_plunge_steps: 0,
            pops_since_best_bound: 0,
            stats: NodeSelectorStats::default(),
        }
    }

    /// Returns the active configuration.
    #[inline]
    pub fn config(&self) -> &NodeSelectorConfig {
        &self.config
    }

    /// Returns cumulative selector statistics.
    #[inline]
    pub fn stats(&self) -> NodeSelectorStats {
        self.stats
    }

    /// Returns the current primal cutoff value (in minimization space).
    #[inline]
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// Effective cutoff threshold `cutoff - cutoff_tol` (or `+inf` when no incumbent exists).
    #[inline]
    fn cutoff_threshold(&self) -> f64 {
        if self.cutoff.is_finite() {
            self.cutoff - self.config.cutoff_tol.max(0.0)
        } else {
            self.cutoff
        }
    }

    /// Returns `true` if a node with `lower_bound` is pruned by the current cutoff.
    #[inline]
    pub fn is_pruned_by_cutoff(&self, lower_bound: f64) -> bool {
        lower_bound >= self.cutoff_threshold()
    }

    /// Tightens the global cutoff in O(1) time (lazy pruning).
    ///
    /// Never loosens an existing tighter cutoff. Returns `true` if the cutoff strictly improved.
    #[inline]
    pub fn update_cutoff(&mut self, new_cutoff: f64) -> bool {
        if new_cutoff.is_nan() {
            return false;
        }
        if new_cutoff < self.cutoff {
            self.cutoff = new_cutoff;
            true
        } else {
            false
        }
    }

    /// Returns the exact global minimum `lower_bound` across all surviving open nodes
    /// (`lower_bound < cutoff - cutoff_tol`), or `None` if no surviving open nodes remain.
    ///
    /// Runs in O(log N) (first element lookup in `by_bound`) with zero stale entries and
    /// includes all nodes on the plunge stack.
    #[inline]
    pub fn min_lower_bound(&self) -> Option<f64> {
        let (lb, _, _) = self.by_bound.first()?;
        let val = lb.get();
        if self.is_pruned_by_cutoff(val) {
            None
        } else {
            Some(val)
        }
    }

    /// Returns `true` if there are no surviving open nodes below the current cutoff.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min_lower_bound().is_none()
    }

    /// Total number of nodes currently stored in the queue (including lazily pruned nodes
    /// not yet evicted by [`Self::prune_above_cutoff`]).
    #[inline]
    pub fn raw_len(&self) -> usize {
        self.nodes.len()
    }

    /// Exact count of surviving open nodes strictly below the current cutoff threshold.
    pub fn surviving_len(&self) -> usize {
        let thresh = self.cutoff_threshold();
        if thresh == f64::INFINITY {
            return self.nodes.len();
        }
        self.by_bound
            .iter()
            .take_while(|&&(lb, _, _)| lb.get() < thresh)
            .count()
    }

    /// Peeks at the global Best-Bound surviving open node without popping it.
    pub fn peek_best_bound(&self) -> Option<&NodeDescriptor> {
        let &(lb, _, id) = self.by_bound.first()?;
        if self.is_pruned_by_cutoff(lb.get()) {
            return None;
        }
        self.nodes.get(&id)
    }

    /// Peeks at the global Best-Estimate surviving open node without popping it.
    pub fn peek_best_estimate(&self) -> Option<&NodeDescriptor> {
        for &(_, lb, id) in &self.by_estimate {
            if !self.is_pruned_by_cutoff(lb.get()) {
                return self.nodes.get(&id);
            }
        }
        None
    }

    /// Inserts a node into the open tree.
    ///
    /// Returns `false` if the node is immediately pruned by the current cutoff.
    pub fn push(&mut self, node: NodeDescriptor) -> bool {
        assert!(!node.lower_bound.is_nan(), "node lower_bound must not be NaN");
        if self.is_pruned_by_cutoff(node.lower_bound) {
            self.stats.pruned_on_push += 1;
            return false;
        }
        let id = node.node_id;
        assert!(
            !self.nodes.contains_key(&id),
            "duplicate node_id {id} inserted into NodeSelector"
        );
        let lb = OrdF64::new(node.lower_bound);
        let est = OrdF64::new(if node.estimate.is_nan() {
            node.lower_bound
        } else {
            node.estimate
        });
        let inv_depth = u32::MAX - node.depth;
        self.by_bound.insert((lb, est, id));
        self.by_estimate.insert((est, lb, id));
        self.by_depth.insert((inv_depth, lb, id));
        self.nodes.insert(id, node);
        self.stats.pushed += 1;
        true
    }

    /// Inserts a node into the open tree AND pushes it onto the top of the plunge stack
    /// (when the active policy uses plunging/DFS).
    pub fn push_plunge(&mut self, node: NodeDescriptor) -> bool {
        let id = node.node_id;
        if self.push(node) {
            if matches!(
                self.config.policy,
                NodeSelectionPolicy::HybridPlunge | NodeSelectionPolicy::DepthFirst
            ) {
                self.plunge_stack.push(id);
            }
            true
        } else {
            false
        }
    }

    /// Inserts a branched child pair `(preferred, other)` into the open tree.
    ///
    /// Both children enter the global indices (`by_bound`, `by_estimate`, `by_depth`),
    /// and `other` then `preferred` are pushed onto `plunge_stack` so plunging explores
    /// `preferred` first and falls back to `other` if `preferred` is pruned.
    pub fn push_children(
        &mut self,
        preferred: NodeDescriptor,
        other: NodeDescriptor,
    ) -> (bool, bool) {
        let other_kept = self.push_plunge(other);
        let pref_kept = self.push_plunge(preferred);
        (pref_kept, other_kept)
    }

    /// Removes and returns a specific node by `node_id` from all indices.
    fn remove_by_id(&mut self, id: u64) -> Option<NodeDescriptor> {
        let node = self.nodes.remove(&id)?;
        let lb = OrdF64::new(node.lower_bound);
        let est = OrdF64::new(if node.estimate.is_nan() {
            node.lower_bound
        } else {
            node.estimate
        });
        let inv_depth = u32::MAX - node.depth;
        self.by_bound.remove(&(lb, est, id));
        self.by_estimate.remove(&(est, lb, id));
        self.by_depth.remove(&(inv_depth, lb, id));
        Some(node)
    }

    /// Eagerly evicts all stored nodes with `lower_bound >= cutoff - cutoff_tol`, reclaiming memory.
    /// Returns the number of evicted nodes.
    pub fn prune_above_cutoff(&mut self) -> usize {
        if self.by_bound.is_empty() {
            return 0;
        }
        let thresh = self.cutoff_threshold();
        if thresh.is_nan() {
            return 0;
        }
        let split_key = (OrdF64::new(thresh), OrdF64::new(f64::NEG_INFINITY), 0u64);
        let pruned_entries = self.by_bound.split_off(&split_key);
        let count = pruned_entries.len();
        for (lb, est, id) in pruned_entries {
            if let Some(node) = self.nodes.remove(&id) {
                let inv_depth = u32::MAX - node.depth;
                self.by_estimate.remove(&(est, lb, id));
                self.by_depth.remove(&(inv_depth, lb, id));
            }
        }
        if count > 0 {
            self.stats.pruned_eager += count as u64;
            let nodes_ref = &self.nodes;
            self.plunge_stack.retain(|id| nodes_ref.contains_key(id));
        }
        count
    }

    /// Pops the global Best-Bound surviving node directly (bypassing plunging).
    pub fn pop_best_bound(&mut self) -> Option<NodeDescriptor> {
        let &(lb, _, id) = self.by_bound.first()?;
        if self.is_pruned_by_cutoff(lb.get()) {
            // Every remaining node in the tree is above cutoff.
            self.prune_above_cutoff();
            return None;
        }
        self.remove_by_id(id)
    }

    /// Pops the global Best-Estimate surviving node directly (lazily discarding pruned entries).
    pub fn pop_best_estimate(&mut self) -> Option<NodeDescriptor> {
        loop {
            let &(est, lb, id) = self.by_estimate.first()?;
            if self.is_pruned_by_cutoff(lb.get()) {
                // Lazy prune this entry.
                self.by_estimate.remove(&(est, lb, id));
                if let Some(node) = self.nodes.remove(&id) {
                    let inv_depth = u32::MAX - node.depth;
                    self.by_bound.remove(&(lb, est, id));
                    self.by_depth.remove(&(inv_depth, lb, id));
                    self.stats.pruned_lazy += 1;
                }
                continue;
            }
            return self.remove_by_id(id);
        }
    }

    /// Pops the deepest surviving node (from `plunge_stack` first, then `by_depth`).
    fn pop_depth_first(&mut self) -> Option<NodeDescriptor> {
        if let Some(node) = self.pop_from_plunge_stack() {
            return Some(node);
        }
        loop {
            let &(inv_depth, lb, id) = self.by_depth.first()?;
            if self.is_pruned_by_cutoff(lb.get()) {
                self.by_depth.remove(&(inv_depth, lb, id));
                if let Some(node) = self.nodes.remove(&id) {
                    let est = OrdF64::new(if node.estimate.is_nan() {
                        node.lower_bound
                    } else {
                        node.estimate
                    });
                    self.by_bound.remove(&(lb, est, id));
                    self.by_estimate.remove(&(est, lb, id));
                    self.stats.pruned_lazy += 1;
                }
                continue;
            }
            return self.remove_by_id(id);
        }
    }

    /// Pops the next live, unpruned node from `plunge_stack`, discarding dead or pruned entries.
    fn pop_from_plunge_stack(&mut self) -> Option<NodeDescriptor> {
        while let Some(id) = self.plunge_stack.pop() {
            let Some(node) = self.remove_by_id(id) else {
                continue;
            };
            if self.is_pruned_by_cutoff(node.lower_bound) {
                self.stats.pruned_lazy += 1;
                continue;
            }
            return Some(node);
        }
        None
    }

    /// Pops the next node according to the configured [`NodeSelectionPolicy`].
    pub fn pop(&mut self) -> Option<NodeDescriptor> {
        self.pop_with_reason().map(|(node, _)| node)
    }

    /// Pops the next node along with the [`SelectReason`] explaining why it was selected.
    pub fn pop_with_reason(&mut self) -> Option<(NodeDescriptor, SelectReason)> {
        if self.is_empty() {
            self.prune_above_cutoff();
            return None;
        }

        let result = match self.config.policy {
            NodeSelectionPolicy::BestBound => {
                self.pop_best_bound().map(|n| (n, SelectReason::BestBound))
            }
            NodeSelectionPolicy::BestEstimate => self
                .pop_best_estimate()
                .map(|n| (n, SelectReason::BestEstimate)),
            NodeSelectionPolicy::DepthFirst => {
                self.pop_depth_first().map(|n| (n, SelectReason::DepthFirst))
            }
            NodeSelectionPolicy::HybridPlunge => self.pop_hybrid_plunge(),
        };

        if let Some((_, reason)) = &result {
            self.stats.popped += 1;
            match reason {
                SelectReason::Plunge => self.stats.popped_plunge += 1,
                SelectReason::BestBound => self.stats.popped_best_bound += 1,
                SelectReason::BestEstimate => self.stats.popped_best_estimate += 1,
                SelectReason::DepthFirst => self.stats.popped_depth_first += 1,
            }
        }
        result
    }

    fn pop_hybrid_plunge(&mut self) -> Option<(NodeDescriptor, SelectReason)> {
        // Periodic global Best-Bound pull to drive dual bound upward cleanly.
        let freq = self.config.best_bound_freq;
        let open_pressure = if self.config.open_nodes_bb_threshold > 0
            && self.nodes.len() >= self.config.open_nodes_bb_threshold
        {
            self.prune_above_cutoff();
            self.nodes.len() >= self.config.open_nodes_bb_threshold
        } else {
            false
        };
        let force_bb =
            (freq > 0 && self.pops_since_best_bound.saturating_add(1) >= freq) || open_pressure;

        if force_bb {
            self.pops_since_best_bound = 0;
            self.current_plunge_steps = 0;
            self.plunge_stack.clear();
            return self.pop_best_bound().map(|n| (n, SelectReason::BestBound));
        }

        // Continue plunging down preferred children up to `max_plunge_depth`.
        if self.current_plunge_steps < self.config.max_plunge_depth {
            if let Some(node) = self.pop_from_plunge_stack() {
                self.current_plunge_steps += 1;
                self.pops_since_best_bound += 1;
                return Some((node, SelectReason::Plunge));
            }
        }

        // Plunge finished or reached max depth: restart at Best-Estimate (or Best-Bound).
        self.current_plunge_steps = 0;
        self.plunge_stack.clear();
        if self.config.use_best_estimate_on_restart {
            self.pops_since_best_bound += 1;
            self.pop_best_estimate()
                .map(|n| (n, SelectReason::BestEstimate))
        } else {
            self.pops_since_best_bound = 0;
            self.pop_best_bound().map(|n| (n, SelectReason::BestBound))
        }
    }
}

impl Default for NodeSelector {
    fn default() -> Self {
        Self::new()
    }
}
