use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::config::NodeSelectionPolicy;
use crate::node::BbNode;

/// Total-order `f64` wrapper for `BTreeMap` keys.
///
/// Normalizes `-0.0` to `+0.0` and maps `NaN` defensively to `f64::NEG_INFINITY` so
/// dual-bound ordering can never panic or overestimate a lower bound.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OrderedF64(pub(crate) f64);

impl OrderedF64 {
    #[inline]
    pub(crate) fn new(v: f64) -> Self {
        if v.is_nan() {
            Self(f64::NEG_INFINITY)
        } else if v == 0.0 {
            Self(0.0)
        } else {
            Self(v)
        }
    }
}

impl PartialEq for OrderedF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.total_cmp(&other.0) == Ordering::Equal
    }
}

impl Eq for OrderedF64 {}

impl PartialOrd for OrderedF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Per-worker priority queue supporting:
/// - Exact `O(1)` amortized minimum `lower_bound` queries (`BTreeMap::first_key_value`),
/// - Best-bound batch work stealing (`pop_best_bound_batch`),
/// - Local node selection by best-bound or best-estimate (`pop_local`),
/// - Exact `O(log N)` bulk cutoff pruning (`prune_above`).
pub(crate) struct WorkerQueue {
    /// Primary index keyed by `(lower_bound, insert_seq)` for exact best-bound stealing,
    /// exact `min_lower_bound()`, and fast cutoff splitting. Using an internal monotonic
    /// `insert_seq` guarantees two nodes can never collide even if a caller reuses `BbNode::id`.
    by_lb: BTreeMap<(OrderedF64, u64), BbNode>,
    /// Optional secondary index keyed by `(estimate, insert_seq) -> lower_bound` enabled only
    /// when the local policy selects by `estimate` (`BestEstimate` or `Hybrid`).
    by_est: Option<BTreeMap<(OrderedF64, u64), OrderedF64>>,
    /// Per-queue monotonic sequence number guaranteeing unique map keys.
    next_seq: u64,
}

impl WorkerQueue {
    pub(crate) fn new(policy: NodeSelectionPolicy) -> Self {
        let use_estimate_index = matches!(
            policy,
            NodeSelectionPolicy::BestEstimate | NodeSelectionPolicy::Hybrid { .. }
        );
        Self {
            by_lb: BTreeMap::new(),
            by_est: if use_estimate_index {
                Some(BTreeMap::new())
            } else {
                None
            },
            next_seq: 0,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.by_lb.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.by_lb.is_empty()
    }

    /// Returns the exact minimum `lower_bound` among all nodes currently in this queue,
    /// or `f64::INFINITY` if the queue is empty.
    #[inline]
    pub(crate) fn min_lower_bound(&self) -> f64 {
        self.by_lb
            .first_key_value()
            .map(|((lb, _), _)| lb.0)
            .unwrap_or(f64::INFINITY)
    }

    /// Inserts a node into the queue.
    pub(crate) fn push(&mut self, node: BbNode) {
        let lb_key = OrderedF64::new(node.lower_bound);
        let qseq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        if let Some(ref mut est_map) = self.by_est {
            let est_key = OrderedF64::new(node.estimate);
            est_map.insert((est_key, qseq), lb_key);
        }
        self.by_lb.insert((lb_key, qseq), node);
    }

    /// Pops the node with the globally lowest `(lower_bound, insert_seq)`.
    pub(crate) fn pop_best_bound(&mut self) -> Option<BbNode> {
        let ((_, qseq), node) = self.by_lb.pop_first()?;
        if let Some(ref mut est_map) = self.by_est {
            let est_key = OrderedF64::new(node.estimate);
            est_map.remove(&(est_key, qseq));
        }
        Some(node)
    }

    /// Pops up to `count` lowest-`lower_bound` nodes for work stealing or ramp-up distribution.
    pub(crate) fn pop_best_bound_batch(&mut self, count: usize, out: &mut Vec<BbNode>) {
        for _ in 0..count {
            match self.pop_best_bound() {
                Some(n) => out.push(n),
                None => break,
            }
        }
    }

    /// Pops the node with the lowest `(estimate, insert_seq)` when the estimate index is active,
    /// otherwise falls back to best-bound.
    pub(crate) fn pop_best_estimate(&mut self) -> Option<BbNode> {
        let Some(ref mut est_map) = self.by_est else {
            return self.pop_best_bound();
        };
        let ((_, qseq), lb_key) = est_map.pop_first()?;
        self.by_lb.remove(&(lb_key, qseq))
    }

    /// Pops the next local node according to `policy` and `pop_counter`.
    pub(crate) fn pop_local(&mut self, policy: NodeSelectionPolicy, pop_counter: u64) -> Option<BbNode> {
        match policy {
            NodeSelectionPolicy::BestBound | NodeSelectionPolicy::PlungingBestBound { .. } => {
                self.pop_best_bound()
            }
            NodeSelectionPolicy::BestEstimate => self.pop_best_estimate(),
            NodeSelectionPolicy::Hybrid {
                best_bound_period, ..
            } => {
                let period = best_bound_period.max(1) as u64;
                if pop_counter % period == 0 {
                    self.pop_best_bound()
                } else {
                    self.pop_best_estimate()
                }
            }
        }
    }

    /// Bulk-prunes all queued nodes with `lower_bound >= cutoff`.
    ///
    /// Returns `(pruned_count, min_pruned_lower_bound)` where `min_pruned_lower_bound` is
    /// `f64::INFINITY` if no nodes were pruned.
    pub(crate) fn prune_above(&mut self, cutoff: f64) -> (usize, f64) {
        if !cutoff.is_finite() || self.by_lb.is_empty() {
            return (0, f64::INFINITY);
        }
        // Fast check against the highest bound in the queue.
        if let Some(((max_lb, _), _)) = self.by_lb.last_key_value() {
            if max_lb.0 < cutoff {
                return (0, f64::INFINITY);
            }
        }
        let split_key = (OrderedF64::new(cutoff), 0u64);
        let pruned = self.by_lb.split_off(&split_key);
        let count = pruned.len();
        if count == 0 {
            return (0, f64::INFINITY);
        }
        let min_pruned_lb = pruned
            .first_key_value()
            .map(|((lb, _), _)| lb.0)
            .unwrap_or(f64::INFINITY);
        if let Some(ref mut est_map) = self.by_est {
            for ((_, id), node) in pruned {
                est_map.remove(&(OrderedF64::new(node.estimate), id));
            }
        }
        (count, min_pruned_lb)
    }
}

/// Selects the index of the best child to plunge into (lowest `(estimate, lower_bound, id)`).
pub(crate) fn select_plunge_child(children: &[BbNode]) -> usize {
    let mut best_idx = 0usize;
    let mut best_est = OrderedF64::new(children[0].estimate);
    let mut best_lb = OrderedF64::new(children[0].lower_bound);
    let mut best_id = children[0].id;
    for (i, c) in children.iter().enumerate().skip(1) {
        let est = OrderedF64::new(c.estimate);
        let lb = OrderedF64::new(c.lower_bound);
        if (est, lb, c.id) < (best_est, best_lb, best_id) {
            best_idx = i;
            best_est = est;
            best_lb = lb;
            best_id = c.id;
        }
    }
    best_idx
}
