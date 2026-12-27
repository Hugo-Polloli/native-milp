use std::collections::HashMap;
use std::thread;

use nm_core::{Sense, Tolerances, VarType, Xoshiro256PlusPlus};

use crate::node_select::{
    BoundTrailStore, NodeBranchInfo, NodeDescriptor, NodeSelectionPolicy, NodeSelector,
    NodeSelectorConfig, SelectReason, TrailRef,
};
use crate::pseudocost::{
    compute_node_estimate, PseudocostConfig, PseudocostDelta, PseudocostManager, ScoreRule,
    SharedPseudocostManager,
};
use crate::strong::{
    BranchContext, BranchDecision, BranchingEngine, BranchingStrategy, CandidateRanking,
    NoopOracle, ProbeResult, ReliabilityConfig, StrongBranchOracle,
};
use crate::{bound_degradation, from_min_bound, to_min_bound, BoundChange};

/// Scripted mock oracle for deterministic strong-branching unit tests.
struct ScriptedOracle {
    /// Map `(var, is_upper)` -> `ProbeResult`.
    responses: HashMap<(usize, bool), ProbeResult>,
    /// Log of `(var, is_upper, new_bound, iter_limit)` calls received.
    log: Vec<(usize, bool, f64, u32)>,
}

impl ScriptedOracle {
    fn new() -> Self {
        Self {
            responses: HashMap::new(),
            log: Vec::new(),
        }
    }

    fn set(&mut self, var: usize, is_upper: bool, res: ProbeResult) {
        self.responses.insert((var, is_upper), res);
    }

    fn set_pair(&mut self, var: usize, down: ProbeResult, up: ProbeResult) {
        self.set(var, true, down);
        self.set(var, false, up);
    }
}

impl StrongBranchOracle for ScriptedOracle {
    fn probe_bound_change(
        &mut self,
        var: usize,
        is_upper: bool,
        new_bound: f64,
        iter_limit: u32,
    ) -> ProbeResult {
        self.log.push((var, is_upper, new_bound, iter_limit));
        self.responses
            .get(&(var, is_upper))
            .copied()
            .unwrap_or(ProbeResult::Unchanged)
    }
}

#[test]
fn pseudocost_averages_and_global_fallback() {
    let mut pm = PseudocostManager::new(4);
    assert!((pm.psi_down(0) - 1.0).abs() < 1e-12);
    assert!((pm.psi_up(0) - 1.0).abs() < 1e-12);

    // Var 0 down: delta = 2.0, frac = 0.5 -> unit = 4.0
    pm.update_down(0, 0.5, 2.0);
    // Var 1 down: delta = 3.0, frac = 0.25 -> unit = 12.0
    pm.update_down(1, 0.25, 3.0);

    assert_eq!(pm.n_down(0), 1);
    assert_eq!(pm.n_down(1), 1);
    assert!((pm.psi_down(0) - 4.0).abs() < 1e-12);
    assert!((pm.psi_down(1) - 12.0).abs() < 1e-12);
    // Global down average = (4 + 12) / 2 = 8.0
    assert!((pm.global_psi_down() - 8.0).abs() < 1e-12);
    // Uninitialized var 2 falls back to global down average = 8.0
    assert!((pm.psi_down(2) - 8.0).abs() < 1e-12);
    // Up has no observations yet -> falls back to down global average = 8.0
    assert!((pm.psi_up(2) - 8.0).abs() < 1e-12);

    // Add up observation on var 0: delta = 1.5, frac = 0.5 -> unit = 3.0
    pm.update_up(0, 0.5, 1.5);
    assert!((pm.psi_up(0) - 3.0).abs() < 1e-12);
    assert!((pm.psi_up(2) - 3.0).abs() < 1e-12);

    // Guard against tiny fractionality, negative noise, and NaN
    pm.update_down(0, 1e-9, 100.0); // ignored
    pm.update_down(0, 0.5, f64::NAN); // ignored
    pm.update_down(0, 0.5, -1e-8); // clamped to 0.0 -> unit = 0.0
    assert_eq!(pm.n_down(0), 2);
    assert!((pm.psi_down(0) - 2.0).abs() < 1e-12);
}

#[test]
fn pseudocost_achterberg_product_and_weighted_scores() {
    let prod = ScoreRule::Product { eps: 1e-6 };
    assert!((prod.evaluate(2.0, 3.0) - 6.0).abs() < 1e-12);
    assert!((prod.evaluate(0.0, 10.0) - 1e-5).abs() < 1e-15);
    assert!(prod.evaluate(0.0, 10.0) > prod.evaluate(0.0, 1.0));

    let weighted = ScoreRule::weighted_default(); // mu = 1/6
    // (5/6)*2 + (1/6)*8 = 18/6 = 3.0
    assert!((weighted.evaluate(2.0, 8.0) - 3.0).abs() < 1e-12);
    assert!((weighted.evaluate(8.0, 2.0) - 3.0).abs() < 1e-12);
    assert!((weighted.evaluate(-5.0, 6.0) - 1.0).abs() < 1e-12);
}

#[test]
fn pseudocost_parallel_delta_merge_and_thread_safety() {
    let n_vars = 32;
    let shared = SharedPseudocostManager::new(n_vars);

    let mut handles = Vec::new();
    for tid in 0..8usize {
        let shared_clone = shared.clone();
        handles.push(thread::spawn(move || {
            let mut delta = PseudocostDelta::new();
            for k in 0..50usize {
                let var = (tid * 7 + k) % n_vars;
                let f = 0.2 + 0.01 * ((k % 60) as f64);
                let g_down = ((tid + 1) * (k + 1)) as f64 * 0.1;
                let g_up = ((tid + 2) * (k + 1)) as f64 * 0.15;
                delta.record_down(var, f, g_down);
                delta.record_up(var, 1.0 - f, g_up);
                delta.record_inference(var, false, 2.0);
                delta.record_conflict(var, 1.5);
                if k % 10 == 0 {
                    delta.record_cutoff(var, true);
                }
            }
            shared_clone.merge_delta(&delta);
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    // Recompute exact sequential reference.
    let mut seq = PseudocostManager::new(n_vars);
    for tid in 0..8usize {
        for k in 0..50usize {
            let var = (tid * 7 + k) % n_vars;
            let f = 0.2 + 0.01 * ((k % 60) as f64);
            let g_down = ((tid + 1) * (k + 1)) as f64 * 0.1;
            let g_up = ((tid + 2) * (k + 1)) as f64 * 0.15;
            seq.update_down(var, f, g_down);
            seq.update_up(var, 1.0 - f, g_up);
            seq.record_inference(var, false, 2.0);
            seq.bump_conflict(var, 1.5);
            if k % 10 == 0 {
                seq.record_cutoff(var, true);
            }
        }
    }

    let merged = shared.snapshot();
    assert!((merged.global_psi_down() - seq.global_psi_down()).abs() < 1e-10);
    assert!((merged.global_psi_up() - seq.global_psi_up()).abs() < 1e-10);
    for v in 0..n_vars {
        assert_eq!(merged.n_down(v), seq.n_down(v));
        assert_eq!(merged.n_up(v), seq.n_up(v));
        assert!((merged.psi_down(v) - seq.psi_down(v)).abs() < 1e-10);
        assert!((merged.psi_up(v) - seq.psi_up(v)).abs() < 1e-10);
        assert!((merged.inference_score(v) - seq.inference_score(v)).abs() < 1e-10);
        assert!((merged.conflict_score(v) - seq.conflict_score(v)).abs() < 1e-10);
        assert!((merged.cutoff_score(v) - seq.cutoff_score(v)).abs() < 1e-10);
    }
}

#[test]
fn pseudocost_vsids_decay_rescales_without_overflow() {
    let mut pm = PseudocostManager::new(4);
    pm.bump_conflict(0, 1.0);
    for _ in 0..6000 {
        pm.decay_conflicts();
        pm.bump_conflict(1, 1.0);
    }
    assert!(pm.conflict_score(0).is_finite());
    assert!(pm.conflict_score(1).is_finite());
    assert!(pm.conflict_score(1) > pm.conflict_score(0));
    assert!((pm.normalized_conflict(1) - 1.0).abs() < 1e-12);
}

#[test]
fn compute_node_estimate_uses_fractional_integers_only() {
    let mut pm = PseudocostManager::new(4);
    pm.update_down(0, 0.5, 2.0); // psi_down = 4.0
    pm.update_up(0, 0.5, 5.0); // psi_up = 10.0
    pm.update_down(2, 0.5, 3.0); // psi_down = 6.0
    pm.update_up(2, 0.5, 1.0); // psi_up = 2.0

    let var_types = [
        VarType::Binary,
        VarType::Continuous,
        VarType::Integer,
        VarType::Binary,
    ];
    let x = [0.25, 0.5, 3.4, 1.0];
    // Var 0: min(0.25*4, 0.75*10) = min(1.0, 7.5) = 1.0
    // Var 1: continuous -> 0
    // Var 2: min(0.4*6, 0.6*2) = min(2.4, 1.2) = 1.2
    // Var 3: integral -> 0
    let est = compute_node_estimate(10.0, &var_types, &x, &pm, &Tolerances::default());
    assert!((est - 12.2).abs() < 1e-12);
}

#[test]
fn reliability_transition_stops_probing_once_reliable() {
    let mut config = ReliabilityConfig::default();
    config.eta_rel_min = 4;
    config.eta_rel_max = 4;
    config.eta_rel_default = 4;
    config.lookahead = 10; // probe all unreliable candidates each round

    let mut engine = BranchingEngine::with_config(config);
    let mut pm = PseudocostManager::new(3);
    let mut oracle = ScriptedOracle::new();
    oracle.set_pair(0, ProbeResult::ObjGain(1.0), ProbeResult::ObjGain(1.0));
    oracle.set_pair(1, ProbeResult::ObjGain(4.0), ProbeResult::ObjGain(3.0));
    oracle.set_pair(2, ProbeResult::ObjGain(0.5), ProbeResult::ObjGain(2.0));

    let var_types = [VarType::Binary; 3];
    let lower = [0.0; 3];
    let upper = [1.0; 3];
    let x = [0.5, 0.5, 0.5];
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 1);

    // First 4 calls: all 3 vars unreliable -> 3 candidates probed (6 oracle probes) per call.
    for round in 1..=4 {
        let probes_before = oracle.log.len();
        let dec = engine.select_branch(&ctx, &mut pm, &mut oracle);
        let BranchDecision::Branch(choice) = dec else {
            panic!("expected Branch on round {round}");
        };
        assert_eq!(choice.var, 1);
        assert_eq!(choice.candidates_probed, 3);
        assert_eq!(oracle.log.len() - probes_before, 6);
    }

    // All 3 variables now have 4 down and 4 up observations -> reliable!
    assert!(pm.is_reliable(0, 4));
    assert!(pm.is_reliable(1, 4));
    assert!(pm.is_reliable(2, 4));

    // 5th call: ZERO oracle probes, still selects var 1 via pseudocost!
    let probes_before = oracle.log.len();
    let dec = engine.select_branch(&ctx, &mut pm, &mut oracle);
    let BranchDecision::Branch(choice) = dec else {
        panic!("expected Branch on reliable round");
    };
    assert_eq!(choice.var, 1);
    assert_eq!(choice.candidates_probed, 0);
    assert_eq!(oracle.log.len(), probes_before);
}

#[test]
fn adaptive_eta_rel_scales_with_depth_and_sb_budget() {
    let engine = BranchingEngine::new(); // min=4, default=6, max=8, shallow_depth_limit=8
    assert_eq!(engine.effective_eta_rel(0, 0, 0), 8);
    assert_eq!(engine.effective_eta_rel(4, 1000, 100), 7);
    assert_eq!(engine.effective_eta_rel(8, 1000, 100), 6);
    assert_eq!(engine.effective_eta_rel(20, 1000, 100), 4);
    // High SB iteration share (>= 0.5) immediately throttles to eta_rel_min = 4 even at root.
    assert_eq!(engine.effective_eta_rel(0, 1000, 600), 4);
}

#[test]
fn lookahead_stall_limit_stops_probing_early() {
    let mut config = ReliabilityConfig::default();
    config.strategy = BranchingStrategy::FullStrongBranching;
    config.candidate_ranking = CandidateRanking::MostFractional;
    config.lookahead = 3;

    let mut engine = BranchingEngine::with_config(config);
    let mut pm = PseudocostManager::new(10);
    let mut oracle = ScriptedOracle::new();
    // Candidate 0 is most fractional (0.5) and has huge gain (10, 10).
    // Candidates 1..9 are progressively less fractional and have small gain (0.5, 0.5).
    oracle.set_pair(0, ProbeResult::ObjGain(10.0), ProbeResult::ObjGain(10.0));
    for v in 1..10 {
        oracle.set_pair(v, ProbeResult::ObjGain(0.5), ProbeResult::ObjGain(0.5));
    }

    let var_types = [VarType::Binary; 10];
    let lower = [0.0; 10];
    let upper = [1.0; 10];
    let x: Vec<f64> = (0..10).map(|i| 0.5 - (i as f64) * 0.04).collect();
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 0);

    let dec = engine.select_branch(&ctx, &mut pm, &mut oracle);
    let BranchDecision::Branch(choice) = dec else {
        panic!("expected Branch");
    };
    assert_eq!(choice.var, 0);
    // 1 initial best + 3 non-improving lookahead probes = 4 candidates (8 oracle calls).
    assert_eq!(choice.candidates_probed, 4);
    assert_eq!(oracle.log.len(), 8);
    assert_eq!(engine.stats().lookahead_stops, 1);
}

#[test]
fn strong_branching_side_effect_fixings_and_node_pruning() {
    let mut engine = BranchingEngine::new();
    let mut pm = PseudocostManager::new(3);
    let var_types = [VarType::Integer, VarType::Integer, VarType::Binary];
    let lower = [-10.0, 0.0, 0.0];
    let upper = [10.0, 10.0, 1.0];
    let x = [-2.3, 3.4, 0.6];
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 0);

    // Case 1: Down-branch on var 0 (x0 <= -3) is Infeasible, Up-branch (x0 >= -2) is ObjGain(1.5).
    // Must emit BoundChange::lower(0, -2.0) and NOT branch.
    let mut oracle = ScriptedOracle::new();
    oracle.set_pair(0, ProbeResult::Infeasible, ProbeResult::ObjGain(1.5));
    let dec = engine.select_branch(&ctx, &mut pm, &mut oracle);
    assert_eq!(
        dec,
        BranchDecision::DomainReductions(vec![BoundChange::lower(0, -2.0)])
    );
    assert_eq!(pm.n_up(0), 1);
    assert_eq!(pm.n_down(0), 0);
    assert_eq!(pm.cutoff_score(0), 1.0);

    // Case 2: Up-branch on var 0 (x0 >= -2) is Cutoff, Down-branch (x0 <= -3) is ObjGain(2.0).
    // Must emit BoundChange::upper(0, -3.0).
    let mut oracle2 = ScriptedOracle::new();
    oracle2.set_pair(0, ProbeResult::ObjGain(2.0), ProbeResult::Cutoff);
    let dec2 = engine.select_branch(&ctx, &mut pm, &mut oracle2);
    assert_eq!(
        dec2,
        BranchDecision::DomainReductions(vec![BoundChange::upper(0, -3.0)])
    );

    // Case 3: All four pruned combinations (Infeasible/Cutoff x Infeasible/Cutoff) prune the node.
    for &(d, u) in &[
        (ProbeResult::Infeasible, ProbeResult::Infeasible),
        (ProbeResult::Infeasible, ProbeResult::Cutoff),
        (ProbeResult::Cutoff, ProbeResult::Infeasible),
        (ProbeResult::Cutoff, ProbeResult::Cutoff),
    ] {
        let mut o = ScriptedOracle::new();
        o.set_pair(0, d, u);
        assert_eq!(
            engine.select_branch(&ctx, &mut pm, &mut o),
            BranchDecision::Prune
        );
    }
}

#[test]
fn strong_branching_boundary_tolerances_and_unchanged_safety() {
    let mut engine = BranchingEngine::new();
    let mut pm = PseudocostManager::new(2);

    // Noisy integer bounds [2.0 + 1e-12, 3.0 - 1e-12] with x* = 2.5 MUST NOT falsely prune x = 2 or x = 3.
    let var_types = [VarType::Integer, VarType::Continuous];
    let lower = [2.0 + 1e-12, 0.0];
    let upper = [3.0 - 1e-12, 10.0];
    let x = [2.5, 0.5];
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 0);
    let mut oracle = ScriptedOracle::new();
    oracle.set_pair(0, ProbeResult::Unchanged, ProbeResult::ObjGain(f64::NAN));
    let dec = engine.select_branch(&ctx, &mut pm, &mut oracle);
    match dec {
        BranchDecision::Branch(c) => {
            assert_eq!(c.var, 0);
            assert_eq!(c.down_ub, 2.0);
            assert_eq!(c.up_lb, 3.0);
            assert!(c.score.is_finite());
        }
        other => panic!("expected safe Branch, got {other:?}"),
    }
    // Neither Unchanged nor NaN should record bogus pseudocosts.
    assert_eq!(pm.n_down(0), 0);
    assert_eq!(pm.n_up(0), 0);

    // Truly empty integer domain [2.3, 2.7] MUST immediately prune without calling oracle.
    let lower_empty = [2.3, 0.0];
    let upper_empty = [2.7, 10.0];
    let ctx_empty = BranchContext::new(&var_types, &lower_empty, &upper_empty, &x, 0);
    let mut oracle_unused = ScriptedOracle::new();
    assert_eq!(
        engine.select_branch(&ctx_empty, &mut pm, &mut oracle_unused),
        BranchDecision::Prune
    );
    assert!(oracle_unused.log.is_empty());

    // One-sided non-integral bound [2.3, 4.0] at x* = 2.5 -> immediate tightening l_0 = 3.0.
    let lower_one = [2.3, 0.0];
    let upper_one = [4.0, 10.0];
    let ctx_one = BranchContext::new(&var_types, &lower_one, &upper_one, &x, 0);
    assert_eq!(
        engine.select_branch(&ctx_one, &mut pm, &mut oracle_unused),
        BranchDecision::DomainReductions(vec![BoundChange::lower(0, 3.0)])
    );
    assert!(oracle_unused.log.is_empty());
}

#[test]
fn fallback_strategies_most_fractional_inference_conflict_and_cloud_hybrid() {
    let var_types = [VarType::Continuous, VarType::Binary, VarType::Binary, VarType::Integer];
    let lower = [0.0, 0.0, 0.0, 0.0];
    let upper = [1.0, 1.0, 1.0, 5.0];
    // Continuous var 0 is 0.5 (must be ignored!). Var 1 is 0.48 (most fractional integer).
    let x = [0.5, 0.48, 0.2, 2.3];

    let mut pm = PseudocostManager::new(4);
    // Give identical pseudocosts to vars 1, 2, 3 so strategy differences are cleanly isolated.
    for v in 1..4 {
        pm.update_down(v, 0.5, 1.0);
        pm.update_up(v, 0.5, 1.0);
    }

    // 1. MostFractional picks var 1 (ignores continuous var 0).
    let mut mf_cfg = ReliabilityConfig::default();
    mf_cfg.strategy = BranchingStrategy::MostFractional;
    let mut mf = BranchingEngine::with_config(mf_cfg);
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 0);
    let BranchDecision::Branch(c_mf) = mf.select_branch(&ctx, &mut pm, &mut NoopOracle) else {
        panic!("expected Branch");
    };
    assert_eq!(c_mf.var, 1);

    // 2. InferenceConflict picks var 2 when var 2 has dominant conflict + inference scores.
    pm.bump_conflict(2, 10.0);
    pm.record_inference(2, false, 8.0);
    let mut ic_cfg = ReliabilityConfig::default();
    ic_cfg.strategy = BranchingStrategy::InferenceConflict;
    let mut ic = BranchingEngine::with_config(ic_cfg);
    let BranchDecision::Branch(c_ic) = ic.select_branch(&ctx, &mut pm, &mut NoopOracle) else {
        panic!("expected Branch");
    };
    assert_eq!(c_ic.var, 2);

    // 3. CloudHybrid: compare two equal-pseudocost fractional vars (1 and 3 at 0.5 and 2.5).
    // Cloud shows var 1 spans [0.0, 1.0] (dual-degenerate across both integer sides),
    // whereas var 3 stays strictly inside [2.4, 2.6] (branching cuts off entire cloud face!).
    let mut pm_cloud = PseudocostManager::new(4);
    for v in 1..4 {
        pm_cloud.update_down(v, 0.5, 2.0);
        pm_cloud.update_up(v, 0.5, 2.0);
    }
    let x_cloud = [0.5, 0.5, 0.0, 2.5];
    let pt1 = [0.5, 0.0, 0.0, 2.4];
    let pt2 = [0.5, 1.0, 0.0, 2.6];
    let cloud_refs: [&[f64]; 2] = [&pt1, &pt2];
    let mut ctx_cloud = BranchContext::new(&var_types, &lower, &upper, &x_cloud, 0);
    ctx_cloud.cloud_points = &cloud_refs;

    let mut ch_cfg = ReliabilityConfig::default();
    ch_cfg.strategy = BranchingStrategy::CloudHybrid;
    let mut ch = BranchingEngine::with_config(ch_cfg);
    let BranchDecision::Branch(c_ch) = ch.select_branch(&ctx_cloud, &mut pm_cloud, &mut NoopOracle)
    else {
        panic!("expected Branch");
    };
    assert_eq!(c_ch.var, 3);
}

#[test]
fn select_branch_with_delta_does_not_mutate_snapshot_and_merges_identically() {
    let var_types = [VarType::Binary; 3];
    let lower = [0.0; 3];
    let upper = [1.0; 3];
    let x = [0.4, 0.5, 0.6];
    let ctx = BranchContext::new(&var_types, &lower, &upper, &x, 0);

    let base = PseudocostManager::new(3);
    let mut direct = base.clone();
    let mut delta = PseudocostDelta::new();

    let mut o1 = ScriptedOracle::new();
    let mut o2 = ScriptedOracle::new();
    for o in [&mut o1, &mut o2] {
        o.set_pair(0, ProbeResult::ObjGain(1.2), ProbeResult::ObjGain(2.4));
        o.set_pair(1, ProbeResult::ObjGain(3.0), ProbeResult::ObjGain(3.5));
        o.set_pair(2, ProbeResult::ObjGain(0.5), ProbeResult::ObjGain(1.0));
    }

    let mut e1 = BranchingEngine::new();
    let mut e2 = BranchingEngine::new();
    let d1 = e1.select_branch(&ctx, &mut direct, &mut o1);
    let d2 = e2.select_branch_with_delta(&ctx, &base, &mut delta, &mut o2);

    assert_eq!(d1, d2);
    // Snapshot `base` was untouched.
    assert_eq!(base.n_down(0), 0);
    assert_eq!(base.n_up(1), 0);

    // After merging `delta` into a clone of `base`, state matches `direct` identically.
    let mut merged = base.clone();
    merged.merge_delta(&delta);
    for v in 0..3 {
        assert_eq!(merged.n_down(v), direct.n_down(v));
        assert_eq!(merged.n_up(v), direct.n_up(v));
        assert!((merged.psi_down(v) - direct.psi_down(v)).abs() < 1e-12);
        assert!((merged.psi_up(v) - direct.psi_up(v)).abs() < 1e-12);
    }
}

/// Exact 2-variable linear programming relaxation solver (vertex enumeration over box + linear
/// constraints) used purely in tests to verify end-to-end soundness of strong-branching
/// side-effect fixings, node pruning, and `NodeSelector` lower-bound tracking.
struct Small2dMip {
    sense: Sense,
    c: [f64; 2],
    /// Constraints `a0*x0 + a1*x1 <= b`.
    constraints: Vec<([f64; 2], f64)>,
}

impl Small2dMip {
    fn solve_lp(&self, lo: [f64; 2], hi: [f64; 2]) -> Option<(f64, [f64; 2])> {
        if lo[0] > hi[0] + 1e-9 || lo[1] > hi[1] + 1e-9 {
            return None;
        }
        // Build all halfspaces a0*x0 + a1*x1 <= b including box bounds.
        let mut lines: Vec<([f64; 2], f64)> = self.constraints.clone();
        lines.push(([1.0, 0.0], hi[0]));
        lines.push(([-1.0, 0.0], -lo[0]));
        lines.push(([0.0, 1.0], hi[1]));
        lines.push(([0.0, -1.0], -lo[1]));

        let mut best_obj_min = f64::INFINITY;
        let mut best_pt: Option<[f64; 2]> = None;

        for i in 0..lines.len() {
            for j in (i + 1)..lines.len() {
                let (a, ba) = lines[i];
                let (d, bd) = lines[j];
                let det = a[0] * d[1] - a[1] * d[0];
                if det.abs() < 1e-12 {
                    continue;
                }
                let x0 = (ba * d[1] - a[1] * bd) / det;
                let x1 = (a[0] * bd - ba * d[0]) / det;
                // Check feasibility against all halfspaces.
                let feas = lines
                    .iter()
                    .all(|&(coeff, rhs)| coeff[0] * x0 + coeff[1] * x1 <= rhs + 1e-8);
                if !feas {
                    continue;
                }
                let raw_obj = self.c[0] * x0 + self.c[1] * x1;
                let min_obj = to_min_bound(raw_obj, self.sense);
                if min_obj < best_obj_min - 1e-12 {
                    best_obj_min = min_obj;
                    best_pt = Some([x0, x1]);
                }
            }
        }
        best_pt.map(|pt| (from_min_bound(best_obj_min, self.sense), pt))
    }

    fn exact_integer_optimum(&self, lo: [i32; 2], hi: [i32; 2]) -> Option<f64> {
        let mut best_min = f64::INFINITY;
        for x0 in lo[0]..=hi[0] {
            for x1 in lo[1]..=hi[1] {
                let fx0 = x0 as f64;
                let fx1 = x1 as f64;
                if self
                    .constraints
                    .iter()
                    .all(|&(a, b)| a[0] * fx0 + a[1] * fx1 <= b + 1e-9)
                {
                    let obj = to_min_bound(self.c[0] * fx0 + self.c[1] * fx1, self.sense);
                    if obj < best_min {
                        best_min = obj;
                    }
                }
            }
        }
        if best_min.is_finite() {
            Some(from_min_bound(best_min, self.sense))
        } else {
            None
        }
    }
}

struct Exact2dOracle<'a> {
    mip: &'a Small2dMip,
    lo: [f64; 2],
    hi: [f64; 2],
    parent_obj: f64,
    cutoff_min: f64,
}

impl<'a> StrongBranchOracle for Exact2dOracle<'a> {
    fn probe_bound_change(
        &mut self,
        var: usize,
        is_upper: bool,
        new_bound: f64,
        _iter_limit: u32,
    ) -> ProbeResult {
        let mut lo = self.lo;
        let mut hi = self.hi;
        if is_upper {
            hi[var] = hi[var].min(new_bound);
        } else {
            lo[var] = lo[var].max(new_bound);
        }
        match self.mip.solve_lp(lo, hi) {
            None => ProbeResult::Infeasible,
            Some((child_obj, _)) => {
                let child_min = to_min_bound(child_obj, self.mip.sense);
                if child_min >= self.cutoff_min - 1e-9 {
                    ProbeResult::Cutoff
                } else {
                    ProbeResult::ObjGain(bound_degradation(self.parent_obj, child_obj, self.mip.sense))
                }
            }
        }
    }
}

#[test]
fn strong_branching_side_effect_soundness_end_to_end_milp() {
    // Test multiple 2D integer programs (Min, Max, negative bounds, infeasible) to prove
    // side-effect domain reductions and node pruning NEVER cut off the true integer optimum.
    let instances = vec![
        (
            Small2dMip {
                sense: Sense::Max,
                c: [5.0, 4.0],
                constraints: vec![([6.0, 4.0], 24.0), ([1.0, 2.0], 6.0), ([-1.0, 1.0], 1.0)],
            },
            [0, 0],
            [5, 5],
        ),
        (
            Small2dMip {
                sense: Sense::Min,
                c: [3.0, -7.0],
                constraints: vec![([2.0, 3.0], 7.0), ([-2.0, 1.0], 2.0), ([1.0, -2.0], 4.0)],
            },
            [-3, -2],
            [4, 4],
        ),
        (
            // Tightly coupled polytope triggering frequent side-effect fixings & prunings.
            Small2dMip {
                sense: Sense::Min,
                c: [1.0, 2.0],
                constraints: vec![
                    ([2.0, 2.0], 7.0),
                    ([-2.0, -2.0], -5.0),
                    ([3.0, -2.0], 2.0),
                    ([-3.0, 2.0], 2.0),
                ],
            },
            [0, 0],
            [5, 5],
        ),
        (
            // Integer-infeasible polytope whose LP relaxation is feasible (e.g. x0 = 0.5, x1 = 0.5).
            Small2dMip {
                sense: Sense::Min,
                c: [1.0, 1.0],
                constraints: vec![
                    ([1.0, 1.0], 1.2),
                    ([-1.0, -1.0], -0.8),
                    ([1.0, -1.0], 0.2),
                    ([-1.0, 1.0], 0.2),
                ],
            },
            [0, 0],
            [2, 2],
        ),
    ];

    for (mip, lo_i, hi_i) in instances {
        let exact_opt = mip.exact_integer_optimum(lo_i, hi_i);
        let root_lo = [lo_i[0] as f64, lo_i[1] as f64];
        let root_hi = [hi_i[0] as f64, hi_i[1] as f64];

        let mut trails = BoundTrailStore::new(4);
        let mut selector = NodeSelector::new();
        let mut pscost = PseudocostManager::new(2);
        let mut cfg = ReliabilityConfig::default();
        cfg.strategy = BranchingStrategy::FullStrongBranching;
        let mut engine = BranchingEngine::with_config(cfg);

        let mut next_id = 1u64;
        let mut best_incumbent_min = f64::INFINITY;
        let tol = Tolerances::default();
        let var_types = [VarType::Integer; 2];

        selector.push(NodeDescriptor::root(0, f64::NEG_INFINITY, f64::NEG_INFINITY));

        while let Some(node) = selector.pop() {
            let mut lo = root_lo;
            let mut hi = root_hi;
            let trail = node.trail_ref.unwrap_or(TrailRef::ROOT);
            if !trails.apply_to_bounds(trail, &mut lo, &mut hi, tol.feas) {
                continue;
            }
            for bc in &node.bound_changes {
                bc.apply(&mut lo, &mut hi);
            }

            // Inner loop handles side-effect DomainReductions without branching!
            loop {
                let Some((lp_obj, x)) = mip.solve_lp(lo, hi) else {
                    break;
                };
                let lp_min = to_min_bound(lp_obj, mip.sense);
                if lp_min >= best_incumbent_min - 1e-9 {
                    break;
                }

                // Verify global lower bound never exceeds true optimum.
                if let Some(opt) = exact_opt {
                    if let Some(open_lb) = selector.min_lower_bound() {
                        let global_lb = open_lb.min(lp_min);
                        assert!(
                            global_lb <= to_min_bound(opt, mip.sense) + 1e-7,
                            "global lower bound {global_lb} exceeded exact optimum"
                        );
                    }
                }

                let ctx = BranchContext::new(&var_types, &lo, &hi, &x, node.depth);
                let mut oracle = Exact2dOracle {
                    mip: &mip,
                    lo,
                    hi,
                    parent_obj: lp_obj,
                    cutoff_min: best_incumbent_min,
                };
                match engine.select_branch(&ctx, &mut pscost, &mut oracle) {
                    BranchDecision::AllIntegral => {
                        if lp_min < best_incumbent_min {
                            best_incumbent_min = lp_min;
                            selector.update_cutoff(best_incumbent_min);
                        }
                        break;
                    }
                    BranchDecision::Prune => break,
                    BranchDecision::DomainReductions(changes) => {
                        assert!(!changes.is_empty());
                        for bc in changes {
                            bc.apply(&mut lo, &mut hi);
                        }
                        // Re-solve LP with tightened bounds at the same node.
                        continue;
                    }
                    BranchDecision::Branch(choice) => {
                        let (pref_bc, other_bc) = choice.ordered_bound_changes();
                        let cur_trail = trails.push_node(
                            trail,
                            &[
                                BoundChange::lower(0, lo[0]),
                                BoundChange::upper(0, hi[0]),
                                BoundChange::lower(1, lo[1]),
                                BoundChange::upper(1, hi[1]),
                            ],
                        );
                        let pref_trail = trails.push_node(cur_trail, &[pref_bc]);
                        let other_trail = trails.push_node(cur_trail, &[other_bc]);
                        let base_est = compute_node_estimate(lp_min, &var_types, &x, &pscost, &tol);

                        let mut n_pref = NodeDescriptor::child(
                            next_id,
                            node.node_id,
                            node.depth + 1,
                            lp_min,
                            base_est + choice.down_est_gain.min(choice.up_est_gain),
                            Vec::new(),
                            Some(NodeBranchInfo {
                                var: choice.var as u32,
                                dir: choice.preferred_dir,
                                parent_lp_val: choice.lp_val,
                                branch_bound: pref_bc.new_bound,
                                parent_lp_obj: lp_min,
                            }),
                        );
                        n_pref.trail_ref = Some(pref_trail);
                        next_id += 1;

                        let mut n_other = NodeDescriptor::child(
                            next_id,
                            node.node_id,
                            node.depth + 1,
                            lp_min,
                            base_est + choice.down_est_gain.max(choice.up_est_gain),
                            Vec::new(),
                            Some(NodeBranchInfo {
                                var: choice.var as u32,
                                dir: choice.preferred_dir.opposite(),
                                parent_lp_val: choice.lp_val,
                                branch_bound: other_bc.new_bound,
                                parent_lp_obj: lp_min,
                            }),
                        );
                        n_other.trail_ref = Some(other_trail);
                        next_id += 1;

                        selector.push_children(n_pref, n_other);
                        break;
                    }
                }
            }
        }

        match exact_opt {
            None => assert!(best_incumbent_min.is_infinite()),
            Some(opt) => {
                let found = from_min_bound(best_incumbent_min, mip.sense);
                assert!(
                    (found - opt).abs() < 1e-7,
                    "found {found}, expected exact optimum {opt}"
                );
            }
        }
    }
}

#[test]
fn bound_trail_store_compression_and_bound_reconstruction() {
    let mut store = BoundTrailStore::new(16);
    let mut cur = TrailRef::ROOT;
    let mut ref_lo = vec![0.0_f64; 8];
    let mut ref_hi = vec![1000.0_f64; 8];

    // Build a 200-deep chain triggering multiple automatic checkpoint compressions,
    // tightening both lower and upper bounds repeatedly on every variable.
    for step in 1..=200usize {
        let v = step % 8;
        let bc = if (step / 8) % 2 == 0 {
            BoundChange::lower(v, step as f64)
        } else {
            BoundChange::upper(v, 1000.0 - step as f64)
        };
        bc.apply(&mut ref_lo, &mut ref_hi);
        cur = store.push_node(cur, &[bc]);
    }

    let mut lo = vec![0.0_f64; 8];
    let mut hi = vec![1000.0_f64; 8];
    assert!(store.apply_to_bounds(cur, &mut lo, &mut hi, 1e-7));
    assert_eq!(lo, ref_lo);
    assert_eq!(hi, ref_hi);

    // Compressed path has at most 2 entries per variable (one lower, one upper) -> <= 16 entries.
    let compressed = store.compress_path(cur);
    assert!(compressed.len() <= 16);

    // Pushing a contradicting bound causes `apply_to_bounds` to report infeasible (`false`).
    let bad = store.push_node(cur, &[BoundChange::lower(0, 950.0)]);
    let mut lo2 = vec![0.0_f64; 8];
    let mut hi2 = vec![1000.0_f64; 8];
    assert!(!store.apply_to_bounds(bad, &mut lo2, &mut hi2, 1e-7));
}

#[test]
fn node_selector_hybrid_plunge_vs_best_bound_and_best_estimate() {
    let mut cfg = NodeSelectorConfig::default();
    cfg.policy = NodeSelectionPolicy::HybridPlunge;
    cfg.max_plunge_depth = 2;
    cfg.best_bound_freq = 4;
    cfg.use_best_estimate_on_restart = true;

    let mut sel = NodeSelector::with_config(cfg);

    // Seed global open nodes with distinct lower_bounds and estimates:
    // node 1: best lower_bound (1.0), poor estimate (90.0)
    // node 2: moderate lower_bound (5.0), best estimate (10.0)
    sel.push(NodeDescriptor::child(1, 0, 1, 1.0, 90.0, vec![], None));
    sel.push(NodeDescriptor::child(2, 0, 1, 5.0, 10.0, vec![], None));
    assert_eq!(sel.min_lower_bound(), Some(1.0));

    // Push plunge children: preferred = 10 (est 12), other = 11 (est 30)
    sel.push_children(
        NodeDescriptor::child(10, 0, 2, 6.0, 12.0, vec![], None),
        NodeDescriptor::child(11, 0, 2, 7.0, 30.0, vec![], None),
    );

    // Pop 1: Plunge takes preferred child 10.
    let (n1, r1) = sel.pop_with_reason().unwrap();
    assert_eq!((n1.node_id, r1), (10, SelectReason::Plunge));

    // Push children of 10: preferred = 20 (est 14), other = 21 (est 40).
    sel.push_children(
        NodeDescriptor::child(20, 10, 3, 8.0, 14.0, vec![], None),
        NodeDescriptor::child(21, 10, 3, 9.0, 40.0, vec![], None),
    );

    // Pop 2: Plunge takes preferred child 20 (reaches max_plunge_depth = 2).
    let (n2, r2) = sel.pop_with_reason().unwrap();
    assert_eq!((n2.node_id, r2), (20, SelectReason::Plunge));

    // Push children of 20: preferred = 30, other = 31.
    sel.push_children(
        NodeDescriptor::child(30, 20, 4, 9.5, 15.0, vec![], None),
        NodeDescriptor::child(31, 20, 4, 9.8, 50.0, vec![], None),
    );

    // Pop 3: max_plunge_depth (2) reached -> restarts at global Best-Estimate (node 2, est 10.0)!
    let (n3, r3) = sel.pop_with_reason().unwrap();
    assert_eq!((n3.node_id, r3), (2, SelectReason::BestEstimate));

    // Pop 4: best_bound_freq (4) reached -> forces global Best-Bound (node 1, lb 1.0)!
    let (n4, r4) = sel.pop_with_reason().unwrap();
    assert_eq!((n4.node_id, r4), (1, SelectReason::BestBound));

    // After popping node 1 (lb 1.0) and node 2 (lb 5.0), min_lower_bound must immediately advance
    // to 7.0 (node 11, which sat in the tree after plunging moved elsewhere)!
    assert_eq!(sel.min_lower_bound(), Some(7.0));
}

#[test]
fn node_selector_exact_min_lower_bound_randomized_stress() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xB4A4_C414_2026);
    let mut cfg = NodeSelectorConfig::default();
    cfg.policy = NodeSelectionPolicy::HybridPlunge;
    cfg.max_plunge_depth = 4;
    cfg.best_bound_freq = 5;
    cfg.cutoff_tol = 1e-6;

    let mut sel = NodeSelector::with_config(cfg);
    let mut reference: HashMap<u64, (f64, f64)> = HashMap::new(); // id -> (lb, est)
    let mut ref_cutoff = f64::INFINITY;
    let mut next_id = 1u64;

    let check_invariants = |sel: &NodeSelector, reference: &HashMap<u64, (f64, f64)>, cut: f64| {
        let thresh = if cut.is_finite() { cut - 1e-6 } else { cut };
        let mut expected_min: Option<f64> = None;
        let mut expected_surviving = 0usize;
        for &(lb, _) in reference.values() {
            if lb < thresh {
                expected_surviving += 1;
                expected_min = Some(match expected_min {
                    None => lb,
                    Some(cur) => cur.min(lb),
                });
            }
        }
        assert_eq!(sel.min_lower_bound(), expected_min);
        assert_eq!(sel.is_empty(), expected_min.is_none());
        assert_eq!(sel.surviving_len(), expected_surviving);
    };

    for step in 0..2000 {
        let op = rng.next_usize(100);
        if op < 35 {
            // Push general node
            let lb = rng.gen_range_f64(-50.0, 200.0);
            let est = lb + rng.gen_range_f64(0.0, 50.0);
            let depth = rng.next_usize(30) as u32;
            let id = next_id;
            next_id += 1;
            let kept = sel.push(NodeDescriptor::child(id, 0, depth, lb, est, vec![], None));
            let thresh = if ref_cutoff.is_finite() {
                ref_cutoff - 1e-6
            } else {
                ref_cutoff
            };
            assert_eq!(kept, lb < thresh);
            if kept {
                reference.insert(id, (lb, est));
            }
        } else if op < 60 {
            // Push plunge children pair
            let lb1 = rng.gen_range_f64(-50.0, 200.0);
            let lb2 = rng.gen_range_f64(-50.0, 200.0);
            let est1 = lb1 + rng.gen_range_f64(0.0, 20.0);
            let est2 = lb2 + rng.gen_range_f64(20.0, 60.0);
            let id1 = next_id;
            let id2 = next_id + 1;
            next_id += 2;
            let (k1, k2) = sel.push_children(
                NodeDescriptor::child(id1, 0, 5, lb1, est1, vec![], None),
                NodeDescriptor::child(id2, 0, 5, lb2, est2, vec![], None),
            );
            if k1 {
                reference.insert(id1, (lb1, est1));
            }
            if k2 {
                reference.insert(id2, (lb2, est2));
            }
        } else if op < 90 {
            // Pop next node
            let popped = sel.pop();
            let thresh = if ref_cutoff.is_finite() {
                ref_cutoff - 1e-6
            } else {
                ref_cutoff
            };
            match popped {
                None => {
                    assert!(reference.values().all(|&(lb, _)| lb >= thresh));
                    reference.clear();
                }
                Some(n) => {
                    assert!(
                        n.lower_bound < thresh,
                        "popped pruned node lb={} >= thresh={thresh}",
                        n.lower_bound
                    );
                    let removed = reference.remove(&n.node_id);
                    assert!(removed.is_some(), "popped unknown node {}", n.node_id);
                }
            }
        } else if op < 96 && step > 200 {
            // Tighten cutoff gradually
            let candidate = rng.gen_range_f64(-10.0, 180.0);
            let improved = sel.update_cutoff(candidate);
            if candidate < ref_cutoff {
                assert!(improved);
                ref_cutoff = candidate;
            } else {
                assert!(!improved);
            }
        } else {
            // Eagerly reclaim pruned nodes
            let evicted = sel.prune_above_cutoff();
            let thresh = if ref_cutoff.is_finite() {
                ref_cutoff - 1e-6
            } else {
                ref_cutoff
            };
            let before = reference.len();
            reference.retain(|_, &mut (lb, _)| lb < thresh);
            assert_eq!(evicted, before - reference.len());
            assert_eq!(sel.raw_len(), reference.len());
        }

        check_invariants(&sel, &reference, ref_cutoff);
    }
}

#[test]
fn node_selector_cutoff_edge_cases_and_sense_helpers() {
    let mut sel = NodeSelector::new();
    assert!(sel.push(NodeDescriptor::root(1, -0.0, 0.0)));
    assert!(sel.push(NodeDescriptor::child(2, 1, 1, 10.0, 12.0, vec![], None)));
    assert!(sel.push(NodeDescriptor::child(3, 1, 1, 5.0, 6.0, vec![], None)));

    // Monotonic cutoff
    assert!(sel.update_cutoff(10.0));
    assert!(!sel.update_cutoff(15.0));
    assert_eq!(sel.cutoff(), 10.0);
    // Node 2 (lb == 10.0) is lazily pruned; nodes 1 (-0.0) and 3 (5.0) survive.
    assert_eq!(sel.surviving_len(), 2);
    assert_eq!(sel.min_lower_bound(), Some(0.0));

    // Exact cutoff at 0.0 prunes -0.0 too!
    assert!(sel.update_cutoff(0.0));
    assert_eq!(sel.min_lower_bound(), None);
    assert!(sel.is_empty());

    // NEG_INFINITY cutoff + eager prune cleans everything.
    let mut sel2 = NodeSelector::new();
    sel2.push(NodeDescriptor::root(1, -100.0, -50.0));
    sel2.push(NodeDescriptor::child(2, 1, 1, 0.0, 0.0, vec![], None));
    assert!(sel2.update_cutoff(f64::NEG_INFINITY));
    assert_eq!(sel2.min_lower_bound(), None);
    assert_eq!(sel2.prune_above_cutoff(), 2);
    assert_eq!(sel2.raw_len(), 0);

    // Sense helpers
    assert!((bound_degradation(10.0, 13.5, Sense::Min) - 3.5).abs() < 1e-12);
    assert_eq!(bound_degradation(10.0, 9.5, Sense::Min), 0.0);
    assert!((bound_degradation(10.0, 6.5, Sense::Max) - 3.5).abs() < 1e-12);
    assert_eq!(bound_degradation(10.0, 10.5, Sense::Max), 0.0);
    assert_eq!(from_min_bound(to_min_bound(42.0, Sense::Max), Sense::Max), 42.0);
    assert_eq!(from_min_bound(to_min_bound(42.0, Sense::Min), Sense::Min), 42.0);
    assert_eq!(PseudocostConfig::default().default_pseudocost, 1.0);
}

#[test]
fn regression_out_of_domain_integral_and_boundary_fractional_never_false_all_integral() {
    let mut engine = BranchingEngine::new();
    let mut pm = PseudocostManager::new(2);

    // Repro A: unclamped VarType::Binary with upper = +inf and integral LP value x = 2.0
    // MUST tighten upper bound to u_int = 1.0 instead of returning AllIntegral.
    let vt_bin = [VarType::Binary];
    let ctx_a = BranchContext::new(&vt_bin, &[0.0], &[f64::INFINITY], &[2.0], 0);
    assert_eq!(
        engine.select_branch(&ctx_a, &mut pm, &mut NoopOracle),
        BranchDecision::DomainReductions(vec![BoundChange::upper(0, 1.0)])
    );

    // Repro A (tight bound already at [0, 1], integral x = 2.0): MUST Prune, never AllIntegral.
    let ctx_a_tight = BranchContext::new(&vt_bin, &[0.0], &[1.0], &[2.0], 0);
    assert_eq!(
        engine.select_branch(&ctx_a_tight, &mut pm, &mut NoopOracle),
        BranchDecision::Prune
    );

    // Repro B: non-integer lower = 2.0000002 with x = 2.0000002 (default feas=1e-7, int=1e-6).
    // l_int = 3.0, xr = 2.0 < l_int -> MUST emit BoundChange::lower(0, 3.0), never AllIntegral.
    let vt_int = [VarType::Integer];
    let ctx_b = BranchContext::new(&vt_int, &[2.0000002], &[5.0], &[2.0000002], 0);
    assert_eq!(
        engine.select_branch(&ctx_b, &mut pm, &mut NoopOracle),
        BranchDecision::DomainReductions(vec![BoundChange::lower(0, 3.0)])
    );

    // Binary with unclamped upper = 5.0 and fractional x = 2.5 MUST tighten directly to u_int = 1.0
    // (not 2.0), and symmetrically lower = -5.0 with x = -2.5 tightens directly to l_int = 0.0.
    let ctx_bin_hi = BranchContext::new(&vt_bin, &[0.0], &[5.0], &[2.5], 0);
    assert_eq!(
        engine.select_branch(&ctx_bin_hi, &mut pm, &mut NoopOracle),
        BranchDecision::DomainReductions(vec![BoundChange::upper(0, 1.0)])
    );
    let ctx_bin_lo = BranchContext::new(&vt_bin, &[-5.0], &[1.0], &[-2.5], 0);
    assert_eq!(
        engine.select_branch(&ctx_bin_lo, &mut pm, &mut NoopOracle),
        BranchDecision::DomainReductions(vec![BoundChange::lower(0, 0.0)])
    );

    // Repro 2 (lower boundary): lower = 2.0, upper = 5.0, tol.feas = 1e-5 > tol.int = 1e-6,
    // x = 1.999995 is primal-feasible and fractional. MUST NOT silently drop into AllIntegral;
    // MUST branch cleanly on [2, 2] vs [3, 5].
    let mut ctx_lo_bd = BranchContext::new(&vt_int, &[2.0], &[5.0], &[1.999995], 0);
    ctx_lo_bd.tol.feas = 1e-5;
    ctx_lo_bd.tol.int = 1e-6;
    match engine.select_branch(&ctx_lo_bd, &mut pm, &mut NoopOracle) {
        BranchDecision::Branch(c) => {
            assert_eq!(c.var, 0);
            assert_eq!(c.down_ub, 2.0);
            assert_eq!(c.up_lb, 3.0);
        }
        other => panic!("expected Branch at lower boundary, got {other:?}"),
    }

    // Repro 2 (upper boundary): x = 5.000005 with lower = 2.0, upper = 5.0 -> MUST branch [2, 4] vs [5, 5].
    let mut ctx_hi_bd = BranchContext::new(&vt_int, &[2.0], &[5.0], &[5.000005], 0);
    ctx_hi_bd.tol.feas = 1e-5;
    ctx_hi_bd.tol.int = 1e-6;
    match engine.select_branch(&ctx_hi_bd, &mut pm, &mut NoopOracle) {
        BranchDecision::Branch(c) => {
            assert_eq!(c.var, 0);
            assert_eq!(c.down_ub, 4.0);
            assert_eq!(c.up_lb, 5.0);
        }
        other => panic!("expected Branch at upper boundary, got {other:?}"),
    }

    // Non-finite primal values (NaN / +inf) MUST NEVER return AllIntegral.
    let ctx_nan = BranchContext::new(&vt_bin, &[0.0], &[1.0], &[f64::NAN], 0);
    assert_ne!(
        engine.select_branch(&ctx_nan, &mut pm, &mut NoopOracle),
        BranchDecision::AllIntegral
    );
    let ctx_inf = BranchContext::new(&vt_bin, &[0.0], &[f64::INFINITY], &[f64::INFINITY], 0);
    assert_eq!(
        engine.select_branch(&ctx_inf, &mut pm, &mut NoopOracle),
        BranchDecision::DomainReductions(vec![BoundChange::upper(0, 1.0)])
    );
    let ctx_nan_fixed = BranchContext::new(&vt_int, &[2.0], &[2.0], &[f64::NAN], 0);
    assert_eq!(
        engine.select_branch(&ctx_nan_fixed, &mut pm, &mut NoopOracle),
        BranchDecision::Prune
    );
}
