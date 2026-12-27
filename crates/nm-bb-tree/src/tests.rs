use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nm_core::{Basis, Cut, CutKind, MipStatus, RowSense};

use crate::config::{
    BbConfig, NodeSelectionPolicy, WorkerFootprint, DEFAULT_L3_BUDGET_BYTES, DEFAULT_PHYSICAL_CORES,
};
use crate::engine::BbEngine;
use crate::node::{BbNode, NodeEvaluator, NodeOutcome};
use crate::shared::{GlobalDiscovery, SharedState, SolutionPoolHook, StopReason};

/// Deterministic SplitMix64 hash for constructing order-independent synthetic B&B trees.
#[inline]
fn hash_u64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_unit_f64(x: u64) -> f64 {
    const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
    ((hash_u64(x) >> 11) as f64) * SCALE
}

/// Deterministic synthetic Branch-and-Bound tree keyed purely by a binary path code
/// `(code: u64)` stored in `bound_changes[0].0` (plus `depth`), so the exact same tree
/// is explored regardless of worker count or thread scheduling order.
#[derive(Clone)]
struct SyntheticTreeSpec {
    seed: u64,
    max_depth: u32,
    /// Path code of a guaranteed optimal integer leaf (if `Some`).
    planted_opt_path: Option<(u32, u64, f64)>,
    /// If true, all leaves are infeasible (pure infeasibility test).
    all_infeasible: bool,
    /// Make tree strongly unbalanced (left branch dies early, right branch goes deep).
    unbalanced: bool,
    /// Optional artificial spin iterations per node to emulate light LP solve work.
    work_iters: u32,
    /// Optional shared atomic flag set if `global_dual_bound() > true_opt + 1e-9` is ever observed.
    dual_bound_ceiling: Option<(f64, Arc<AtomicBool>, Arc<AtomicU64>)>,
    /// If true, intentionally emit colliding `BbNode::id = 777` on all children.
    collide_ids: bool,
    /// Optional evaluator-side limit after `N` local calls.
    local_limit: Option<u64>,
}

struct SyntheticEvaluator {
    spec: SyntheticTreeSpec,
    local_calls: u64,
    pending_lp_iters: u64,
}

impl SyntheticEvaluator {
    fn new(spec: SyntheticTreeSpec) -> Self {
        Self {
            spec,
            local_calls: 0,
            pending_lp_iters: 0,
        }
    }

    #[inline]
    fn path_code(node: &BbNode) -> u64 {
        if node.bound_changes.is_empty() {
            1
        } else {
            let col = node.bound_changes[0].0 as u64;
            let hi = node.bound_changes[0].1.to_bits();
            // Encode full 64-bit path code in `(col, lb)` if needed, or just use `hi` directly.
            let _ = col;
            hi
        }
    }

    #[inline]
    fn make_path_node(
        parent: &BbNode,
        code: u64,
        lower_bound: f64,
        estimate: f64,
        collide_ids: bool,
    ) -> BbNode {
        let mut child = BbNode::with_bounds(
            parent.depth + 1,
            lower_bound,
            estimate,
            vec![(0, f64::from_bits(code), 1.0)],
            None,
        );
        if collide_ids {
            child.id = 777;
        }
        child
    }
}

impl NodeEvaluator for SyntheticEvaluator {
    fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, shared: &SharedState) -> NodeOutcome {
        self.local_calls += 1;
        self.pending_lp_iters += 7;

        // Continuously audit dual-bound soundness from inside concurrent workers.
        if let Some((true_opt, ref violated, ref checks)) = self.spec.dual_bound_ceiling {
            let db = shared.global_dual_bound();
            checks.fetch_add(1, Ordering::Relaxed);
            if db > true_opt + 1e-9 {
                violated.store(true, Ordering::SeqCst);
            }
        }

        if let Some(limit) = self.spec.local_limit {
            if self.local_calls > limit {
                return NodeOutcome::LimitReached;
            }
        }

        // Optional deterministic CPU work to simulate light LP solve.
        if self.spec.work_iters > 0 {
            let mut acc = hash_u64(self.spec.seed ^ self.local_calls);
            for _ in 0..self.spec.work_iters {
                acc = hash_u64(acc);
            }
            std::hint::black_box(acc);
        }

        let code = Self::path_code(node);
        let depth = node.depth;
        let h = hash_u64(self.spec.seed ^ code.wrapping_mul(0x517c_c1b7_2722_0a95) ^ (depth as u64));

        // Check if this node is on the path to the planted optimal leaf.
        let is_planted_exact = match self.spec.planted_opt_path {
            Some((opt_d, opt_code, _)) => depth == opt_d && code == opt_code,
            None => false,
        };
        let is_planted_ancestor = match self.spec.planted_opt_path {
            Some((opt_d, opt_code, _)) if depth < opt_d => (opt_code >> (opt_d - depth)) == code,
            _ => false,
        };

        if is_planted_exact {
            let (_, _, opt_val) = self.spec.planted_opt_path.unwrap();
            if opt_val >= cutoff {
                return NodeOutcome::Pruned;
            }
            return NodeOutcome::Integral(vec![opt_val, code as f64, depth as f64], opt_val);
        }

        // Tighten LP lower bound monotonically at this node.
        let step_increase = if is_planted_ancestor {
            let (opt_d, _, opt_val) = self.spec.planted_opt_path.unwrap();
            let rem = (opt_d - depth).max(1) as f64;
            let headroom = (opt_val - node.lower_bound).max(0.0);
            (headroom / (rem + 1.0)) * (0.2 + 0.5 * hash_unit_f64(h))
        } else {
            0.2 + 0.9 * hash_unit_f64(h)
        };
        let lp_lb = node.lower_bound + step_increase;

        if lp_lb >= cutoff {
            return NodeOutcome::Pruned;
        }

        // Infeasible interior/leaf pruning (never prune planted ancestor).
        if !is_planted_ancestor {
            if self.spec.all_infeasible && depth >= self.spec.max_depth {
                return NodeOutcome::Infeasible;
            }
            if depth >= 4 && (h & 0x1F) == 0 {
                return NodeOutcome::Infeasible;
            }
            if self.spec.unbalanced && (code & 1) == 0 && depth >= 4 && (h % 3 != 0) {
                return NodeOutcome::Infeasible;
            }
        }

        // Minimum objective floor for non-planted integral solutions so that a planted
        // optimum is mathematically guaranteed to be the unique global optimum.
        let min_non_planted_obj = self
            .spec
            .planted_opt_path
            .map(|(_, _, opt_val)| opt_val + 0.5)
            .unwrap_or(f64::NEG_INFINITY);

        // Leaf handling at max_depth.
        if depth >= self.spec.max_depth {
            if self.spec.all_infeasible {
                return NodeOutcome::Infeasible;
            }
            let leaf_obj = (lp_lb + 1.0 + 10.0 * hash_unit_f64(h ^ 0xA5A5)).max(min_non_planted_obj);
            if leaf_obj >= cutoff {
                return NodeOutcome::Pruned;
            }
            return NodeOutcome::Integral(vec![leaf_obj, code as f64, depth as f64], leaf_obj);
        }

        // Occasional interior integral solutions (strictly worse than planted opt if planted).
        if !self.spec.all_infeasible && !is_planted_ancestor && depth >= 6 && (h % 37 == 0) {
            let int_obj =
                (lp_lb + 5.0 + 15.0 * hash_unit_f64(h ^ 0x1357)).max(min_non_planted_obj + 1.0);
            if int_obj < cutoff {
                return NodeOutcome::Integral(vec![int_obj, code as f64, depth as f64], int_obj);
            }
            return NodeOutcome::Pruned;
        }

        // Branch into 2 children (`2*code` and `2*code + 1`).
        let left_code = code << 1;
        let right_code = (code << 1) | 1;

        let mut left_est = lp_lb + 2.0 + 8.0 * hash_unit_f64(h ^ 0x1111);
        let mut right_est = lp_lb + 2.0 + 8.0 * hash_unit_f64(h ^ 0x2222);

        // If planted opt is a deep child, intentionally give it a WORSE estimate so plunging
        // visits many other branches first (late-incumbent stress!).
        if let Some((opt_d, opt_code, _)) = self.spec.planted_opt_path {
            if depth + 1 <= opt_d {
                let shift = opt_d - (depth + 1);
                if (opt_code >> shift) == left_code {
                    left_est += 250.0;
                } else if (opt_code >> shift) == right_code {
                    right_est += 250.0;
                }
            }
        }

        let c_left = Self::make_path_node(node, left_code, lp_lb, left_est, self.spec.collide_ids);
        let c_right =
            Self::make_path_node(node, right_code, lp_lb, right_est, self.spec.collide_ids);
        NodeOutcome::Branch(vec![c_left, c_right], lp_lb)
    }

    fn take_lp_iters(&mut self) -> u64 {
        let v = self.pending_lp_iters;
        self.pending_lp_iters = 0;
        v
    }
}

/// Helper building a root node for `SyntheticEvaluator`.
fn synthetic_root(initial_lb: f64) -> BbNode {
    BbNode::with_bounds(
        0,
        initial_lb,
        initial_lb,
        vec![(0, f64::from_bits(1u64), 1.0)],
        None,
    )
}

#[test]
fn l3_cache_guard_and_physical_core_capping_match_roofline() {
    // 1. Default auto config caps at physical cores (8 on 9800X3D).
    let mut cfg = BbConfig::default();
    cfg.threads = 16;
    let plan_default = cfg.resolve_thread_plan();
    assert_eq!(plan_default.physical_core_cap, DEFAULT_PHYSICAL_CORES);
    assert_eq!(plan_default.effective_workers, 8);
    assert!(!plan_default.was_l3_throttled);

    // Explicit SMT override allows > 8 threads.
    cfg.allow_smt_override = true;
    assert_eq!(cfg.resolve_thread_plan().effective_workers, 16);
    cfg.allow_smt_override = false;

    // 2. Verify exact byte math from docs/ROOFLINE_AND_HSL_NOTES.md Section 4.2.
    let fp_small = WorkerFootprint::new(100, 1_000);
    assert_eq!(fp_small.estimated_bytes(), 38_400); // 37.5 KiB

    let fp_med = WorkerFootprint::new(10_000, 300_000);
    assert_eq!(fp_med.estimated_bytes(), 8_640_000); // 8.24 MiB
    cfg.worker_footprint = Some(fp_med);
    cfg.threads = 8;
    let plan_med = cfg.resolve_thread_plan();
    assert_eq!(plan_med.l3_budget_bytes, DEFAULT_L3_BUDGET_BYTES);
    assert_eq!(plan_med.effective_workers, 8);
    assert!(!plan_med.was_l3_throttled);

    // 3. Large model (m=20,000, nnz_lu=700,000 -> 18.77 MiB/worker) caps to 4 workers in 80 MiB.
    let fp_large = WorkerFootprint::new(20_000, 700_000);
    assert_eq!(fp_large.estimated_bytes(), 19_680_000);
    cfg.worker_footprint = Some(fp_large);
    let plan_large = cfg.resolve_thread_plan();
    assert_eq!(plan_large.l3_worker_cap, 4);
    assert_eq!(plan_large.effective_workers, 4);
    assert!(plan_large.was_l3_throttled);

    // 4. Huge model (m=50,000, nnz_lu=2,000,000 -> 52.64 MiB/worker) caps to 1 worker.
    let fp_huge = WorkerFootprint::new(50_000, 2_000_000);
    assert_eq!(fp_huge.estimated_bytes(), 55_200_000);
    cfg.worker_footprint = Some(fp_huge);
    let plan_huge = cfg.resolve_thread_plan();
    assert_eq!(plan_huge.l3_worker_cap, 1);
    assert_eq!(plan_huge.effective_workers, 1);
    assert!(plan_huge.was_l3_throttled);
}

#[test]
fn delta_encoded_node_materialization_and_deep_drop() {
    let basis = Arc::new(Basis::all_logical(3, 4));
    let root = BbNode::root(10.0);
    let c1 = root.make_child(vec![(0, 1.0, 5.0), (2, 0.0, 3.0)], 12.0, 14.0, Some(basis.clone()));
    let delta1 = c1.into_shared_delta();
    let c2a = c1.child_from_shared_delta(
        delta1.clone(),
        vec![(0, 2.0, 4.0)],
        13.0,
        15.0,
        Some(basis.clone()),
    );
    let c2b = c1.child_from_shared_delta(
        delta1,
        vec![(0, 6.0, 6.0)], // conflicts with ancestor upper bound 5.0
        13.0,
        15.0,
        Some(basis),
    );

    let root_lo = [0.0, 0.0, 0.0, 0.0];
    let root_hi = [10.0, 10.0, 10.0, 10.0];
    let mut lo = [0.0; 4];
    let mut hi = [0.0; 4];

    assert!(c2a.materialize_bounds(&root_lo, &root_hi, &mut lo, &mut hi));
    assert_eq!(lo, [2.0, 0.0, 0.0, 0.0]);
    assert_eq!(hi, [4.0, 10.0, 3.0, 10.0]);
    assert_eq!(c2a.depth, 2);
    assert_eq!(c2a.collect_bound_changes().len(), 3);

    // c2b violates ancestor bound (lb=6 > ub=5) -> immediately domain-infeasible.
    assert!(!c2b.materialize_bounds(&root_lo, &root_hi, &mut lo, &mut hi));

    // Deep chain (25,000 levels) must drop iteratively without stack overflow.
    let mut cur = BbNode::root(0.0);
    for d in 0..25_000u32 {
        cur = cur.make_child(vec![(d % 4, 0.0, 10.0)], 0.0, 0.0, None);
    }
    assert_eq!(cur.depth, 25_000);
    drop(cur);
}

#[test]
fn broadcast_ring_bound_dedup_and_solution_pool_hook() {
    struct CountingHook {
        count: AtomicUsize,
        best_seen: Mutex<f64>,
    }
    impl SolutionPoolHook for CountingHook {
        fn on_solution(&self, _primal: &[f64], obj: f64, _node_id: u64, _worker_id: usize) {
            self.count.fetch_add(1, Ordering::Relaxed);
            let mut g = self.best_seen.lock().unwrap();
            if obj < *g {
                *g = obj;
            }
        }
    }

    struct BroadcastEval {
        cursor: u64,
        received: Vec<GlobalDiscovery>,
        worker_id: usize,
        published_once: bool,
    }
    impl NodeEvaluator for BroadcastEval {
        fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, shared: &SharedState) -> NodeOutcome {
            if shared.discovery_seq() > self.cursor {
                shared.drain_discoveries(&mut self.cursor, &mut self.received);
            }
            if !self.published_once {
                self.published_once = true;
                let col = (self.worker_id % 4) as u32;
                let _ = shared.publish_bound_tightening(col, 1.0, 9.0);
                // Redundant tightening on the same column should be deduplicated.
                assert!(!shared.publish_bound_tightening(col, 0.5, 9.5));
                let cut = Cut::new(vec![0, 1], vec![1.0, 1.0], 5.0, RowSense::Le, CutKind::Gmi);
                shared.publish_cut(cut);
            }
            if node.depth >= 10 {
                let obj = node.lower_bound + ((node.id % 17) as f64);
                if obj < cutoff {
                    return NodeOutcome::Integral(vec![obj], obj);
                }
                return NodeOutcome::Pruned;
            }
            let lb = node.lower_bound + 0.25;
            let c1 = node.make_child(vec![], lb, lb + 1.0, None);
            let c2 = node.make_child(vec![], lb + 0.5, lb + 1.5, None);
            NodeOutcome::Branch(vec![c1, c2], lb)
        }
    }

    let hook = Arc::new(CountingHook {
        count: AtomicUsize::new(0),
        best_seen: Mutex::new(f64::INFINITY),
    });

    let mut cfg = BbConfig::exact();
    cfg.threads = 4;
    cfg.n_cols = 8;
    cfg.broadcast_ring_capacity = 64;
    let engine = BbEngine::new(cfg).with_solution_hook(hook.clone());
    let res = engine.solve_with_factory(BbNode::root(0.0), |wid| BroadcastEval {
        cursor: 0,
        received: Vec::new(),
        worker_id: wid,
        published_once: false,
    });

    assert_eq!(res.status, MipStatus::Optimal);
    assert!(hook.count.load(Ordering::Relaxed) >= 1);
    assert!((*hook.best_seen.lock().unwrap() - res.incumbent_obj).abs() < 1e-9);
    assert!(res.stats.discoveries_published >= 2);
}

#[test]
fn deterministic_1t_vs_4t_vs_8t_exact_optimum_on_10k_node_tree() {
    // Depth 14 binary tree = up to 32,767 nodes, with a planted optimal leaf at depth 14
    // whose estimate is intentionally degraded so it is discovered late in the search.
    let planted_depth = 14u32;
    let planted_code = (1u64 << planted_depth) | 0b10_1101_0110_1011u64;
    let true_opt = 18.25;

    let base_spec = SyntheticTreeSpec {
        seed: 2026_1226,
        max_depth: 14,
        planted_opt_path: Some((planted_depth, planted_code, true_opt)),
        all_infeasible: false,
        unbalanced: false,
        work_iters: 0,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };

    // 1T reference solve
    let mut cfg_1t = BbConfig::exact();
    cfg_1t.threads = 1;
    let res_1t = BbEngine::new(cfg_1t)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(base_spec.clone()));

    assert_eq!(res_1t.status, MipStatus::Optimal);
    assert!((res_1t.incumbent_obj - true_opt).abs() < 1e-9);
    assert!((res_1t.dual_bound - true_opt).abs() < 1e-9);
    assert_eq!(res_1t.gap, 0.0);
    assert!(
        res_1t.stats.nodes_evaluated >= 10_000,
        "expected >= 10,000 nodes evaluated, got {}",
        res_1t.stats.nodes_evaluated
    );

    // 4T and 8T solves with continuous dual-bound validity checking inside every worker!
    for &threads in &[4usize, 8usize] {
        let violated = Arc::new(AtomicBool::new(false));
        let checks = Arc::new(AtomicU64::new(0));
        let mut spec = base_spec.clone();
        spec.dual_bound_ceiling = Some((true_opt, violated.clone(), checks.clone()));

        let mut cfg = BbConfig::exact();
        cfg.threads = threads;
        let res = BbEngine::new(cfg)
            .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec.clone()));

        assert_eq!(res.status, MipStatus::Optimal, "threads={threads}");
        assert!(
            (res.incumbent_obj - res_1t.incumbent_obj).abs() < 1e-9,
            "1T={} vs {}T={}",
            res_1t.incumbent_obj,
            threads,
            res.incumbent_obj
        );
        assert!(res.dual_bound <= true_opt + 1e-9);
        assert!((res.dual_bound - true_opt).abs() < 1e-9);
        assert!(
            !violated.load(Ordering::SeqCst),
            "global_dual_bound exceeded true_opt at threads={threads}"
        );
        assert!(checks.load(Ordering::Relaxed) >= 5_000);
        assert!(res.stats.ramp_up_nodes >= 1);
        assert_eq!(res.to_mip_solution().status, MipStatus::Optimal);
    }
}

#[test]
fn unbalanced_infeasible_shallow_and_colliding_id_trees() {
    // 1. Deep unbalanced tree with colliding child IDs (tests queue uniqueness + heavy stealing).
    let opt_d = 15u32;
    let opt_code = (1u64 << opt_d) | ((1u64 << opt_d) - 1); // rightmost deep spine
    let true_opt = 24.5;
    let violated = Arc::new(AtomicBool::new(false));
    let checks = Arc::new(AtomicU64::new(0));

    let spec_unbal = SyntheticTreeSpec {
        seed: 99991,
        max_depth: 15,
        planted_opt_path: Some((opt_d, opt_code, true_opt)),
        all_infeasible: false,
        unbalanced: true,
        work_iters: 0,
        dual_bound_ceiling: Some((true_opt, violated.clone(), checks.clone())),
        collide_ids: true,
        local_limit: None,
    };

    let mut cfg1 = BbConfig::exact();
    cfg1.threads = 1;
    let r1 = BbEngine::new(cfg1)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec_unbal.clone()));

    let mut cfg8 = BbConfig::exact();
    cfg8.threads = 8;
    let r8 = BbEngine::new(cfg8)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec_unbal.clone()));

    assert_eq!(r1.status, MipStatus::Optimal);
    assert_eq!(r8.status, MipStatus::Optimal);
    assert!((r1.incumbent_obj - true_opt).abs() < 1e-9);
    assert!((r8.incumbent_obj - true_opt).abs() < 1e-9);
    assert!(!violated.load(Ordering::SeqCst));
    assert!(r8.stats.steals_succeeded >= 1);

    // 2. Completely infeasible tree (1T vs 8T).
    let spec_infeas = SyntheticTreeSpec {
        seed: 7777,
        max_depth: 13,
        planted_opt_path: None,
        all_infeasible: true,
        unbalanced: false,
        work_iters: 0,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };
    let mut cfg_inf_1 = BbConfig::exact();
    cfg_inf_1.threads = 1;
    let ri1 = BbEngine::new(cfg_inf_1).solve_with_factory(synthetic_root(0.0), |_| {
        SyntheticEvaluator::new(spec_infeas.clone())
    });
    let mut cfg_inf_8 = BbConfig::exact();
    cfg_inf_8.threads = 8;
    let ri8 = BbEngine::new(cfg_inf_8).solve_with_factory(synthetic_root(0.0), |_| {
        SyntheticEvaluator::new(spec_infeas.clone())
    });

    assert_eq!(ri1.status, MipStatus::Infeasible);
    assert_eq!(ri8.status, MipStatus::Infeasible);
    assert!(ri1.primal.is_none());
    assert!(ri8.primal.is_none());
    assert!(ri8.incumbent_obj.is_infinite());
    assert_eq!(ri1.stats.nodes_evaluated, ri8.stats.nodes_evaluated);

    // 3. Shallow root-solved tree finishes during ramp-up with 0 steals.
    struct RootIntegralEval;
    impl NodeEvaluator for RootIntegralEval {
        fn evaluate_node(&mut self, _node: &BbNode, _cutoff: f64, _shared: &SharedState) -> NodeOutcome {
            NodeOutcome::Integral(vec![1.0, 2.0], 42.0)
        }
    }
    let mut cfg_root = BbConfig::exact();
    cfg_root.threads = 8;
    let r_root = BbEngine::new(cfg_root).solve_with_factory(BbNode::root(10.0), |_| RootIntegralEval);
    assert_eq!(r_root.status, MipStatus::Optimal);
    assert_eq!(r_root.incumbent_obj, 42.0);
    assert_eq!(r_root.dual_bound, 42.0);
    assert_eq!(r_root.stats.nodes_evaluated, 1);
    assert_eq!(r_root.stats.steals_succeeded, 0);
}

#[test]
fn strict_node_limit_time_limit_evaluator_limit_and_mip_gap_soundness() {
    let opt_d = 16u32;
    let opt_code = (1u64 << opt_d) | 0b1010_1100_1010_1101u64;
    let true_opt = 35.0;

    // 1. Exact node_limit across 8T must never overshoot node_limit and must preserve dual_bound <= true_opt.
    let spec_big = SyntheticTreeSpec {
        seed: 424242,
        max_depth: 16,
        planted_opt_path: Some((opt_d, opt_code, true_opt)),
        all_infeasible: false,
        unbalanced: false,
        work_iters: 20,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };
    let mut cfg_nl = BbConfig::exact();
    cfg_nl.threads = 8;
    cfg_nl.node_limit = Some(500);
    let r_nl = BbEngine::new(cfg_nl)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec_big.clone()));
    assert_eq!(r_nl.status, MipStatus::NodeLimit);
    assert_eq!(r_nl.stats.stop_reason, StopReason::NodeLimit);
    assert!(r_nl.stats.nodes_evaluated <= 500);
    assert!(r_nl.dual_bound <= true_opt + 1e-9);
    assert!(r_nl.dual_bound.is_finite());

    // 2. Tight wall-clock time_limit across 8T stops promptly and preserves dual_bound <= true_opt.
    let mut cfg_tl = BbConfig::exact();
    cfg_tl.threads = 8;
    cfg_tl.time_limit = Some(Duration::from_millis(25));
    let mut spec_slow = spec_big.clone();
    spec_slow.max_depth = 20;
    spec_slow.planted_opt_path = Some((20, (1u64 << 20) | 0b1010_1100_1010_1101_0101u64, true_opt));
    spec_slow.work_iters = 2_500;
    let t0 = Instant::now();
    let r_tl = BbEngine::new(cfg_tl)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec_slow.clone()));
    let wall = t0.elapsed();
    assert_eq!(r_tl.status, MipStatus::TimeLimit);
    assert!(wall < Duration::from_secs(2), "time limit overran: {wall:?}");
    assert!(r_tl.dual_bound <= true_opt + 1e-9);
    assert!(r_tl.dual_bound.is_finite());

    // 3. Evaluator-returned LimitReached preserves unsolved node lower bound.
    let mut spec_evlim = spec_big.clone();
    spec_evlim.work_iters = 0;
    spec_evlim.local_limit = Some(25);
    let mut cfg_ev = BbConfig::exact();
    cfg_ev.threads = 8;
    let r_ev = BbEngine::new(cfg_ev)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec_evlim.clone()));
    assert_eq!(r_ev.stats.stop_reason, StopReason::EvaluatorLimit);
    assert!(r_ev.dual_bound <= true_opt + 1e-9);

    // 4. Non-zero MIP gap tolerance must NEVER let dual_bound exceed true_opt even when
    //    the true optimum is pruned inside the gap tolerance window.
    struct GapTrapEval;
    impl NodeEvaluator for GapTrapEval {
        fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, _shared: &SharedState) -> NodeOutcome {
            match node.depth {
                0 => {
                    // Left child yields incumbent 100.0 immediately; right child has lb=99.5
                    // and hides true optimum 99.7 inside a 1% relative gap (cutoff = 99.0).
                    let c_left = BbNode::with_bounds(1, 90.0, 90.0, vec![(0, 0.0, 0.0)], None);
                    let c_right = BbNode::with_bounds(1, 99.5, 99.5, vec![(0, 1.0, 1.0)], None);
                    NodeOutcome::Branch(vec![c_left, c_right], 90.0)
                }
                1 => {
                    if node.bound_changes[0].1 == 0.0 {
                        NodeOutcome::Integral(vec![0.0], 100.0)
                    } else if 99.5 >= cutoff {
                        NodeOutcome::Pruned
                    } else {
                        NodeOutcome::Integral(vec![1.0], 99.7)
                    }
                }
                _ => NodeOutcome::Infeasible,
            }
        }
    }
    let mut cfg_gap = BbConfig::default();
    cfg_gap.threads = 1;
    cfg_gap.tolerances.mip_rel_gap = 0.01; // 1% gap -> cutoff = 99.0 once incumbent=100.0
    cfg_gap.tolerances.mip_abs_gap = 0.0;
    let r_gap = BbEngine::new(cfg_gap).solve_with_factory(BbNode::root(80.0), |_| GapTrapEval);
    assert_eq!(r_gap.status, MipStatus::Optimal);
    assert_eq!(r_gap.incumbent_obj, 100.0);
    assert!(
        r_gap.dual_bound <= 99.7 + 1e-9,
        "gap-pruned dual bound {} exceeded true_opt 99.7!",
        r_gap.dual_bound
    );
    assert!((r_gap.dual_bound - 99.5).abs() < 1e-9);
}

#[test]
fn all_node_selection_policies_agree_between_1t_and_8t() {
    let opt_d = 12u32;
    let opt_code = (1u64 << opt_d) | 0b0101_1011_0011u64;
    let true_opt = 14.75;

    let spec = SyntheticTreeSpec {
        seed: 1337,
        max_depth: 12,
        planted_opt_path: Some((opt_d, opt_code, true_opt)),
        all_infeasible: false,
        unbalanced: false,
        work_iters: 0,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };

    let policies = [
        NodeSelectionPolicy::BestBound,
        NodeSelectionPolicy::PlungingBestBound {
            max_plunge_depth: 8,
        },
        NodeSelectionPolicy::BestEstimate,
        NodeSelectionPolicy::Hybrid {
            max_plunge_depth: 6,
            best_bound_period: 4,
        },
    ];

    for policy in policies {
        for &threads in &[1usize, 8usize] {
            let mut cfg = BbConfig::exact();
            cfg.threads = threads;
            cfg.node_selection = policy;
            let res = BbEngine::new(cfg)
                .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec.clone()));
            assert_eq!(res.status, MipStatus::Optimal, "policy={policy:?} threads={threads}");
            assert!(
                (res.incumbent_obj - true_opt).abs() < 1e-9,
                "policy={policy:?} threads={threads} got {}",
                res.incumbent_obj
            );
            assert!((res.dual_bound - true_opt).abs() < 1e-9);
        }
    }
}

#[test]
fn fifty_repeated_8t_stress_runs_zero_deadlocks_and_valid_dual_bound() {
    // 50 repeated 8T parallel stress runs spanning tiny, unbalanced, wide, infeasible, and
    // late-incumbent trees with worker_spin_ns varied (including 0ns pure-Condvar park stress!)
    // to aggressively exercise termination detection and steal/wakeup handshakes.
    for run in 0..50u64 {
        let mode = run % 5;
        let max_depth = match mode {
            0 => 5,  // tiny tree (high termination race density)
            1 => 11, // medium balanced
            2 => 12, // unbalanced heavy work-stealing
            3 => 10, // all infeasible
            _ => 12, // late incumbent
        };
        let all_infeasible = mode == 3;
        let unbalanced = mode == 2;
        let planted_opt_path = if all_infeasible {
            None
        } else {
            let mask = (1u64 << max_depth) - 1;
            let path_bits = hash_u64(run * 7919 + 17) & mask;
            let code = (1u64 << max_depth) | path_bits;
            let val = 8.0 + (run % 11) as f64 * 0.5;
            Some((max_depth, code, val))
        };

        let violated = Arc::new(AtomicBool::new(false));
        let checks = Arc::new(AtomicU64::new(0));
        let dual_bound_ceiling = planted_opt_path
            .map(|(_, _, opt_v)| (opt_v, violated.clone(), checks.clone()));

        let spec = SyntheticTreeSpec {
            seed: 5000 + run,
            max_depth,
            planted_opt_path,
            all_infeasible,
            unbalanced,
            work_iters: 0,
            dual_bound_ceiling,
            collide_ids: (run % 2 == 0),
            local_limit: None,
        };

        let mut cfg = BbConfig::exact();
        cfg.threads = 8;
        // Alternate between 0ns spin (maximum Condvar park/wake pressure) and 50us hybrid spin.
        cfg.worker_spin_ns = if run % 2 == 0 { 0 } else { 50_000 };
        cfg.steal_batch_size = if run % 3 == 0 { 1 } else { 4 };
        cfg.ramp_up_target = Some(if run % 4 == 0 { 2 } else { 16 });

        let res = BbEngine::new(cfg)
            .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec.clone()));

        if all_infeasible {
            assert_eq!(res.status, MipStatus::Infeasible, "run={run}");
        } else {
            let (_, _, expected_opt) = planted_opt_path.unwrap();
            assert_eq!(res.status, MipStatus::Optimal, "run={run}");
            assert!(
                (res.incumbent_obj - expected_opt).abs() < 1e-9,
                "run={run}: expected {expected_opt}, got {}",
                res.incumbent_obj
            );
            assert!(
                (res.dual_bound - expected_opt).abs() < 1e-9,
                "run={run}: dual_bound {} != expected {expected_opt}",
                res.dual_bound
            );
            assert!(
                !violated.load(Ordering::SeqCst),
                "run={run}: global_dual_bound exceeded true_opt"
            );
        }
    }
}

#[test]
fn pure_framework_and_simulated_lp_throughput_1t_vs_8t() {
    // Part A: Pure framework throughput (0 synthetic LP work) on a 65k-node tree.
    let pure_spec = SyntheticTreeSpec {
        seed: 202601,
        max_depth: 16,
        planted_opt_path: None,
        all_infeasible: true,
        unbalanced: false,
        work_iters: 0,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };

    let mut cfg1 = BbConfig::exact();
    cfg1.threads = 1;
    let r1_pure = BbEngine::new(cfg1)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(pure_spec.clone()));

    let mut cfg8 = BbConfig::exact();
    cfg8.threads = 8;
    cfg8.steal_batch_size = 8;
    let r8_pure = BbEngine::new(cfg8)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(pure_spec.clone()));

    assert_eq!(r1_pure.status, MipStatus::Infeasible);
    assert_eq!(r8_pure.status, MipStatus::Infeasible);
    assert_eq!(r1_pure.stats.nodes_evaluated, r8_pure.stats.nodes_evaluated);

    // Part B: Light simulated LP node workload (~3-5 us/node) on a ~15k-node tree.
    let lp_spec = SyntheticTreeSpec {
        seed: 202602,
        max_depth: 14,
        planted_opt_path: None,
        all_infeasible: true,
        unbalanced: false,
        work_iters: 800,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };

    let mut cfg1_lp = BbConfig::exact();
    cfg1_lp.threads = 1;
    let r1_lp = BbEngine::new(cfg1_lp)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(lp_spec.clone()));

    let mut cfg8_lp = BbConfig::exact();
    cfg8_lp.threads = 8;
    cfg8_lp.steal_batch_size = 8;
    let r8_lp = BbEngine::new(cfg8_lp)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(lp_spec.clone()));

    assert_eq!(r1_lp.stats.nodes_evaluated, r8_lp.stats.nodes_evaluated);

    println!(
        "[nm-bb-tree throughput] pure framework ({} nodes): 1T = {:.0} nodes/s ({:.3}s), 8T = {:.0} nodes/s ({:.3}s), speedup = {:.2}x, steals = {}",
        r1_pure.stats.nodes_evaluated,
        r1_pure.stats.nodes_per_sec(),
        r1_pure.stats.solve_time_s,
        r8_pure.stats.nodes_per_sec(),
        r8_pure.stats.solve_time_s,
        r8_pure.stats.nodes_per_sec() / r1_pure.stats.nodes_per_sec().max(1.0),
        r8_pure.stats.steals_succeeded,
    );
    println!(
        "[nm-bb-tree throughput] light LP sim ({} nodes): 1T = {:.0} nodes/s ({:.3}s), 8T = {:.0} nodes/s ({:.3}s), speedup = {:.2}x, steals = {}",
        r1_lp.stats.nodes_evaluated,
        r1_lp.stats.nodes_per_sec(),
        r1_lp.stats.solve_time_s,
        r8_lp.stats.nodes_per_sec(),
        r8_lp.stats.solve_time_s,
        r8_lp.stats.nodes_per_sec() / r1_lp.stats.nodes_per_sec().max(1.0),
        r8_lp.stats.steals_succeeded,
    );
}

#[test]
fn solve_with_evaluators_solve_cloned_and_initial_cutoff() {
    let opt_d = 10u32;
    let opt_code = (1u64 << opt_d) | 0b10_1101_0011u64;
    let true_opt = 12.5;
    let spec = SyntheticTreeSpec {
        seed: 8888,
        max_depth: opt_d,
        planted_opt_path: Some((opt_d, opt_code, true_opt)),
        all_infeasible: false,
        unbalanced: false,
        work_iters: 0,
        dual_bound_ceiling: None,
        collide_ids: false,
        local_limit: None,
    };

    // 1. solve_with_evaluators at 4T
    let mut cfg4 = BbConfig::exact();
    cfg4.threads = 4;
    let engine4 = BbEngine::new(cfg4);
    let evals: Vec<SyntheticEvaluator> = (0..engine4.thread_plan().effective_workers)
        .map(|_| SyntheticEvaluator::new(spec.clone()))
        .collect();
    let r_evals = engine4.solve_with_evaluators(synthetic_root(0.0), evals);
    assert_eq!(r_evals.status, MipStatus::Optimal);
    assert!((r_evals.incumbent_obj - true_opt).abs() < 1e-9);

    // 2. solve_cloned with Clone evaluator at 4T
    #[derive(Clone)]
    struct CloneableEval(SyntheticTreeSpec);
    impl NodeEvaluator for CloneableEval {
        fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, shared: &SharedState) -> NodeOutcome {
            SyntheticEvaluator::new(self.0.clone()).evaluate_node(node, cutoff, shared)
        }
    }
    let r_cloned = engine4.solve_cloned(synthetic_root(0.0), CloneableEval(spec.clone()));
    assert_eq!(r_cloned.status, MipStatus::Optimal);
    assert!((r_cloned.incumbent_obj - true_opt).abs() < 1e-9);

    // 3. Tight initial_cutoff below true_opt prunes everything -> Infeasible (no primal found)
    let mut cfg_cut = BbConfig::exact();
    cfg_cut.threads = 4;
    cfg_cut.initial_cutoff = 5.0;
    let r_cut = BbEngine::new(cfg_cut)
        .solve_with_factory(synthetic_root(0.0), |_| SyntheticEvaluator::new(spec.clone()));
    assert_eq!(r_cut.status, MipStatus::Infeasible);
    assert!(r_cut.primal.is_none());
    assert!(r_cut.dual_bound >= 5.0 - 1e-9);

    // 4. WorkerFootprint helper constructors
    let fp_dims = WorkerFootprint::from_problem_dims(20_000, 100_000);
    assert!(fp_dims.estimated_bytes() > 15 * 1024 * 1024);
    let fp_bytes = WorkerFootprint::from_bytes(25 * 1024 * 1024);
    assert_eq!(fp_bytes.estimated_bytes(), 25 * 1024 * 1024);
    let mut cfg_l3 = BbConfig::default();
    cfg_l3.threads = 8;
    cfg_l3.worker_footprint = Some(fp_bytes);
    let plan = cfg_l3.resolve_thread_plan();
    assert_eq!(plan.l3_worker_cap, 3); // floor(80 / 25) = 3
    assert_eq!(plan.effective_workers, 3);
    assert!(plan.was_l3_throttled);
}

#[test]
fn request_stop_wakes_parked_workers_without_deadlock() {
    // Reproduces bug #1: time_limit == None, worker_spin_ns == 0, 6+ workers parked on
    // park_cv.wait(), and an active worker calls shared.request_stop() then returns
    // NodeOutcome::Infeasible while extra nodes remain queued (total_unfinished_nodes > 1).
    struct StopWithParkedWorkers {
        triggered: Arc<AtomicBool>,
    }
    impl NodeEvaluator for StopWithParkedWorkers {
        fn evaluate_node(
            &mut self,
            node: &BbNode,
            _cutoff: f64,
            shared: &SharedState,
        ) -> NodeOutcome {
            if node.depth == 0 {
                // Produce exactly 2 children during ramp-up so 6 of 8 workers park immediately.
                let c0 = node.make_child(vec![(0, 0.0, 0.0)], 1.0, 1.0, None);
                let c1 = node.make_child(vec![(0, 1.0, 1.0)], 2.0, 2.0, None);
                return NodeOutcome::Branch(vec![c0, c1], 1.0);
            }
            if node.depth == 1 && !self.triggered.swap(true, Ordering::SeqCst) {
                // Keep extra nodes queued by branching once first? Even simpler: depth 1
                // spawns 2 children (so total_unfinished_nodes > 1 when depth 2 runs).
                let a = node.make_child(vec![(1, 0.0, 0.0)], 3.0, 3.0, None);
                let b = node.make_child(vec![(1, 1.0, 1.0)], 4.0, 4.0, None);
                return NodeOutcome::Branch(vec![a, b], 3.0);
            }
            if node.depth == 2 {
                // Give idle peers time to enter park_cv.wait(guard) with time_limit == None.
                std::thread::sleep(Duration::from_millis(8));
                shared.request_stop();
                return NodeOutcome::Infeasible;
            }
            std::thread::sleep(Duration::from_millis(12));
            NodeOutcome::Infeasible
        }
    }

    for _ in 0..10 {
        let triggered = Arc::new(AtomicBool::new(false));
        let mut cfg = BbConfig::exact();
        cfg.threads = 8;
        cfg.time_limit = None;
        cfg.worker_spin_ns = 0;
        cfg.ramp_up_target = Some(2);

        let t0 = Instant::now();
        let res = BbEngine::new(cfg).solve_with_factory(BbNode::root(0.0), |_| {
            StopWithParkedWorkers {
                triggered: triggered.clone(),
            }
        });
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "request_stop hung or took too long"
        );
        assert_eq!(res.stats.stop_reason, StopReason::UserStop);
    }
}

#[test]
fn concurrent_incumbent_drop_pruned_dual_bound_soundness_with_mip_rel_gap() {
    // Reproduces bug #2 for both cases:
    // - Case A: inc drops 100.0 -> 92.0 (cutoff 90.0 -> 82.8); Node X (lb=80.0, lp_lb=85.0,
    //   true_opt=86.0) prunes against fresh shared.node_cutoff() == 82.8.
    //   Dual bound MUST be <= 82.8 <= 86.0 (never 90.0!).
    // - Case B: inc drops 100.0 -> 89.0 (cutoff 90.0 -> 80.1); Node X (lb=80.0, lp_lb=85.0,
    //   true_opt=86.0) prunes against fresh shared.node_cutoff() == 80.1.
    //   Dual bound MUST be <= 80.1 <= 86.0 (never 89.0!).
    for &(second_inc, expected_max_dual) in &[(92.0_f64, 82.8_f64), (89.0_f64, 80.1_f64)] {
        let node_x_entered = Arc::new(AtomicBool::new(false));
        let second_inc_submitted = Arc::new(AtomicBool::new(false));

        struct GapRaceEval {
            second_inc: f64,
            node_x_entered: Arc<AtomicBool>,
            second_inc_submitted: Arc<AtomicBool>,
        }

        impl NodeEvaluator for GapRaceEval {
            fn evaluate_node(
                &mut self,
                node: &BbNode,
                _cutoff: f64,
                shared: &SharedState,
            ) -> NodeOutcome {
                match node.depth {
                    0 => {
                        // Establish initial incumbent 100.0 during ramp-up so both children
                        // start with initial cutoff = 90.0 (10% relative gap).
                        shared.submit_incumbent(vec![100.0], 100.0, node.id, 0);
                        // Tag Node X with col=1, Node B with col=2.
                        let node_x = BbNode::with_bounds(1, 80.0, 80.0, vec![(1, 0.0, 1.0)], None);
                        let node_b = BbNode::with_bounds(1, 80.0, 80.0, vec![(2, 0.0, 1.0)], None);
                        NodeOutcome::Branch(vec![node_x, node_b], 80.0)
                    }
                    1 => {
                        let tag = node.bound_changes[0].0;
                        if tag == 1 {
                            // Node X: received stale cutoff=90.0 before entering evaluate_node.
                            self.node_x_entered.store(true, Ordering::SeqCst);
                            while !self.second_inc_submitted.load(Ordering::SeqCst) {
                                std::thread::yield_now();
                            }
                            // Wait until shared incumbent reflects second_inc.
                            while shared.incumbent_obj() > self.second_inc + 1e-12 {
                                std::thread::yield_now();
                            }
                            // LP bound is 85.0 (hiding true_opt = 86.0); fresh cutoff is
                            // 0.9 * second_inc (82.8 or 80.1) <= 85.0 -> prunes!
                            let fresh_cutoff = shared.node_cutoff();
                            assert!(85.0 >= fresh_cutoff);
                            NodeOutcome::Pruned
                        } else {
                            // Node B: wait for Node X to snapshot cutoff=90.0, then improve incumbent.
                            while !self.node_x_entered.load(Ordering::SeqCst) {
                                std::thread::yield_now();
                            }
                            shared.submit_incumbent(vec![self.second_inc], self.second_inc, node.id, 1);
                            self.second_inc_submitted.store(true, Ordering::SeqCst);
                            NodeOutcome::Integral(vec![self.second_inc], self.second_inc)
                        }
                    }
                    _ => NodeOutcome::Infeasible,
                }
            }
        }

        let mut cfg = BbConfig::default();
        cfg.threads = 2;
        cfg.ramp_up_target = Some(2);
        cfg.tolerances.mip_rel_gap = 0.1;
        cfg.tolerances.mip_abs_gap = 0.0;

        let res = BbEngine::new(cfg).solve_with_factory(BbNode::root(75.0), |_| GapRaceEval {
            second_inc,
            node_x_entered: node_x_entered.clone(),
            second_inc_submitted: second_inc_submitted.clone(),
        });

        assert_eq!(res.status, MipStatus::Optimal);
        assert!((res.incumbent_obj - second_inc).abs() < 1e-9);
        assert!(
            res.dual_bound <= 86.0 + 1e-9,
            "second_inc={second_inc}: dual_bound {} exceeded true_opt 86.0!",
            res.dual_bound
        );
        assert!(
            res.dual_bound <= expected_max_dual + 1e-9,
            "second_inc={second_inc}: dual_bound {} exceeded expected_max_dual {expected_max_dual}",
            res.dual_bound
        );
    }
}

#[test]
fn adaptive_best_bound_switches_majority_workers_when_stale_and_resets_on_improvement() {
    use std::sync::atomic::AtomicU32;

    // 8T tree with incumbent = 100.0 and subtree lower_bound = 98.5 (gap = 1.5% < 2.0%).
    // After 3,000 stale nodes without incumbent improvement, adaptive Best-Bound MUST activate,
    // clamping workers `wid >= 2` to plunge depth <= 2 while keeping `wid < 2` plunging deeply.
    // Then a strict incumbent improvement at global node >= 5,000 MUST reset the latch!
    let saw_active = Arc::new(AtomicBool::new(false));
    let saw_reset = Arc::new(AtomicBool::new(false));
    let improved_submitted = Arc::new(AtomicBool::new(false));
    let post_switch_samples = Arc::new(AtomicU32::new(0));
    let max_plunge_post_switch: Arc<Vec<AtomicU32>> =
        Arc::new((0..8).map(|_| AtomicU32::new(0)).collect());

    struct AdaptiveSwitchEval {
        wid: usize,
        last_node_id: u64,
        plunge_streak: u32,
        active_settled: bool,
        saw_active: Arc<AtomicBool>,
        saw_reset: Arc<AtomicBool>,
        improved_submitted: Arc<AtomicBool>,
        post_switch_samples: Arc<AtomicU32>,
        max_plunge_post_switch: Arc<Vec<AtomicU32>>,
    }

    impl NodeEvaluator for AdaptiveSwitchEval {
        fn evaluate_node(&mut self, node: &BbNode, _cutoff: f64, shared: &SharedState) -> NodeOutcome {
            if node.depth == 0 {
                // Seed initial incumbent = 100.0 at root (gap = 1.5% against lb = 98.5).
                shared.submit_incumbent(vec![100.0], 100.0, node.id, self.wid);
            }

            let is_plunge = node.parent_id != 0 && node.parent_id == self.last_node_id;
            if is_plunge {
                self.plunge_streak += 1;
            } else {
                self.plunge_streak = 0;
            }
            self.last_node_id = node.id;

            let active = shared.is_adaptive_best_bound_active();
            if active {
                self.saw_active.store(true, Ordering::Release);
                // Wait until THIS worker has finished any pre-activation in-flight plunge
                // and popped a fresh non-plunge node while adaptive Best-Bound is active.
                if !is_plunge {
                    self.active_settled = true;
                }
                if self.active_settled && !self.improved_submitted.load(Ordering::Acquire) {
                    if self.wid >= 2 {
                        self.post_switch_samples.fetch_add(1, Ordering::Relaxed);
                    }
                    self.max_plunge_post_switch[self.wid]
                        .fetch_max(self.plunge_streak, Ordering::Relaxed);
                }
                // Under heavy parallel test load, let non-switching workers (0, 1) yield
                // briefly until switching workers (2..8) have recorded post-switch samples.
                if self.wid < 2
                    && !self.improved_submitted.load(Ordering::Acquire)
                    && self.post_switch_samples.load(Ordering::Relaxed) < 200
                {
                    std::thread::yield_now();
                }
            } else {
                self.active_settled = false;
            }

            // Trigger strict incumbent improvement once adaptive mode has been active for a while.
            let n_eval = shared.nodes_evaluated();
            if self.saw_active.load(Ordering::Acquire)
                && ((n_eval >= 5_000 && self.post_switch_samples.load(Ordering::Relaxed) >= 200)
                    || n_eval >= 6_500)
                && !self.improved_submitted.swap(true, Ordering::AcqRel)
            {
                let improved = shared.submit_incumbent(vec![99.5], 99.5, node.id, self.wid);
                // node_limit is 7_000 and trigger is at >= 5_000, so after reset
                // nodes_since_last_incumbent() is strictly < 2_500 (vs >= 5_000 without reset).
                if improved
                    && !shared.is_adaptive_best_bound_active()
                    && shared.nodes_since_last_incumbent() < 2_500
                {
                    self.saw_reset.store(true, Ordering::Release);
                }
            }

            if node.depth >= 24 {
                return NodeOutcome::Infeasible;
            }

            // Strictly increase child lower_bound slightly with depth (still <= 98.5024, gap < 2%)
            // so Best-Bound pops from the local queue always pick shallower/older nodes over
            // freshly pushed children.
            let child_lb = 98.5 + 1e-4 * (node.depth + 1) as f64;
            let c0 = node.make_child(vec![(0, 0.0, 1.0)], child_lb, child_lb, None);
            let c1 = node.make_child(vec![(0, 0.0, 1.0)], child_lb, child_lb + 0.1, None);
            NodeOutcome::Branch(vec![c0, c1], node.lower_bound)
        }
    }

    let mut cfg = BbConfig::default();
    cfg.threads = 8;
    cfg.node_selection = NodeSelectionPolicy::PlungingBestBound {
        max_plunge_depth: 16,
    };
    cfg.adaptive_best_bound = true;
    cfg.adaptive_best_bound_gap = 0.02;
    cfg.adaptive_best_bound_stale_nodes = 3_000;
    cfg.adaptive_best_bound_plunge_depth = 2;
    cfg.node_limit = Some(7_000);
    cfg.tolerances.mip_rel_gap = 0.0;
    cfg.tolerances.mip_abs_gap = 0.0;

    let res = BbEngine::new(cfg).solve_with_factory(BbNode::root(98.5), |wid| AdaptiveSwitchEval {
        wid,
        last_node_id: 0,
        plunge_streak: 0,
        active_settled: false,
        saw_active: Arc::clone(&saw_active),
        saw_reset: Arc::clone(&saw_reset),
        improved_submitted: Arc::clone(&improved_submitted),
        post_switch_samples: Arc::clone(&post_switch_samples),
        max_plunge_post_switch: Arc::clone(&max_plunge_post_switch),
    });

    assert_eq!(res.status, MipStatus::NodeLimit);
    assert!(
        saw_active.load(Ordering::Acquire),
        "adaptive Best-Bound must activate after 3,000 stale nodes at gap < 2%"
    );
    assert!(
        saw_reset.load(Ordering::Acquire),
        "strict incumbent improvement must reset adaptive Best-Bound latch and stale counter"
    );
    let sampled = post_switch_samples.load(Ordering::Relaxed);
    assert!(
        sampled >= 200,
        "expected >= 200 settled post-switch evaluations across workers 2..8, got {sampled}"
    );
    for wid in 2..8 {
        let max_p = max_plunge_post_switch[wid].load(Ordering::Relaxed);
        assert!(
            max_p <= 2,
            "worker {wid} exceeded adaptive Best-Bound plunge depth 2 (observed {max_p})"
        );
    }
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn parallel_queue_drop_preserves_dual_bound_and_fast_teardown_on_large_tree() {
    // High-branching 8T tree building ~150k+ queued nodes (each carrying shared warm_dse_weights
    // and delta chains) hitting TimeLimit: verifies parallel worker-thread queue draining keeps
    // dual_bound sound and eliminates main-thread drop pauses.
    struct WideTreeEval {
        shared_weights: Arc<Vec<f64>>,
    }

    impl NodeEvaluator for WideTreeEval {
        fn evaluate_node(&mut self, node: &BbNode, _cutoff: f64, _shared: &SharedState) -> NodeOutcome {
            let shared_delta = node.into_shared_delta();
            let base_lb = node.lower_bound;
            let c0 = node.child_from_shared_delta_with_weights(
                shared_delta.clone(),
                vec![(0, 0.0, 1.0)],
                base_lb + 0.01,
                base_lb + 0.01,
                None,
                Some(Arc::clone(&self.shared_weights)),
            );
            let c1 = node.child_from_shared_delta_with_weights(
                shared_delta.clone(),
                vec![(1, 0.0, 1.0)],
                base_lb + 0.02,
                base_lb + 0.02,
                None,
                Some(Arc::clone(&self.shared_weights)),
            );
            let c2 = node.child_from_shared_delta_with_weights(
                shared_delta,
                vec![(2, 0.0, 1.0)],
                base_lb + 0.03,
                base_lb + 0.03,
                None,
                Some(Arc::clone(&self.shared_weights)),
            );
            NodeOutcome::Branch(vec![c0, c1, c2], base_lb)
        }
    }

    let weights_proto = Arc::new(vec![1.0_f64; 32]);
    let mut cfg = BbConfig::exact();
    cfg.threads = 8;
    cfg.time_limit = Some(Duration::from_millis(120));

    let t0 = Instant::now();
    let res = BbEngine::new(cfg).solve_with_factory(BbNode::root(10.0), |_| WideTreeEval {
        shared_weights: Arc::clone(&weights_proto),
    });
    let total_wall = t0.elapsed();

    assert_eq!(res.status, MipStatus::TimeLimit);
    assert!(
        res.stats.nodes_evaluated >= 20_000,
        "expected >= 20k evaluated nodes in 120ms, got {}",
        res.stats.nodes_evaluated
    );
    assert!(
        res.dual_bound >= 10.0 - 1e-9 && res.dual_bound.is_finite(),
        "parallel queue drop corrupted dual_bound: {}",
        res.dual_bound
    );
    assert!(
        total_wall < Duration::from_millis(400),
        "teardown overran budget: total_wall={:?} for {} nodes",
        total_wall,
        res.stats.nodes_evaluated
    );
    // All queued BbNodes must have been dropped inside worker threads; only weights_proto remains.
    assert_eq!(
        Arc::strong_count(&weights_proto),
        1,
        "queued BbNodes still alive after BbEngine returned"
    );
}
