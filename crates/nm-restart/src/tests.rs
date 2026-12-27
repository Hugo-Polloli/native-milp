use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use nm_bb_tree::{BbConfig, BbEngine, BbNode, NodeEvaluator, NodeOutcome, SharedState};
use nm_core::{
    CscMatrix, Cut, CutKind, LpProblem, MipProblem, MipStatus, PresolvePostsolve, RowSense, Sense,
    Tolerances, Triplet, UndoOp, UndoStack, VarType, Xoshiro256PlusPlus,
};
use nm_mps::{parse_mps, MpsProblem, ObjSense, RowSense as MpsRowSense, VarType as MpsVarType};
use nm_presolve::{presolve_default, verify_mip_feasible, PresolveStatus};
use nm_presolve_ext::presolve_extended_default;

use crate::{
    apply_harvested_to_mip, apply_harvested_with_undo, compose_undo_stacks, merge_dual_bound,
    project_primal_forward, DiscoveryHarvestBuffer, HarvestConfig, HarvestPresolveMode,
    HarvestedKnowledge, HarvestingEvaluator, LivePilotConfig, PilotSnapshot, RestartApplyStatus,
    RestartController, RestartDecision, RestartPolicy, RestartPolicyConfig, RestartTriggerReason,
    RoundSearchOutcome, SkipRestartReason, UndoChain,
};

fn mps_to_mip(mps: MpsProblem) -> MipProblem {
    let sense = match mps.sense {
        ObjSense::Min => Sense::Min,
        ObjSense::Max => Sense::Max,
    };
    let row_sense: Vec<RowSense> = mps
        .row_senses
        .into_iter()
        .map(|s| match s {
            MpsRowSense::Le => RowSense::Le,
            MpsRowSense::Eq => RowSense::Eq,
            MpsRowSense::Ge => RowSense::Ge,
            MpsRowSense::Range => RowSense::Range,
        })
        .collect();
    let var_types: Vec<VarType> = mps
        .var_types
        .into_iter()
        .map(|vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();
    // Convert Range rows to canonical (RowSense::Range, row_lower, row_upper - row_lower).
    let mut rhs = mps.rhs;
    let mut range_val = mps.range_vals;
    for i in 0..mps.n_rows {
        if row_sense[i] == RowSense::Range {
            rhs[i] = mps.row_lower[i];
            range_val[i] = mps.row_upper[i] - mps.row_lower[i];
        }
    }
    let csc = CscMatrix {
        n_rows: mps.n_rows,
        n_cols: mps.n_cols,
        col_ptr: mps.col_starts,
        row_idx: mps.row_indices,
        values: mps.values,
    };
    let lp = LpProblem {
        name: mps.name,
        sense,
        obj_offset: mps.obj_offset,
        obj: mps.col_costs,
        lower: mps.col_lower,
        upper: mps.col_upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: mps.col_names,
        row_names: mps.row_names,
    };
    MipProblem::new(lp, var_types).unwrap()
}

fn make_mip(
    sense: Sense,
    obj_offset: f64,
    obj: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    var_types: Vec<VarType>,
    rows: Vec<(Vec<(usize, f64)>, RowSense, f64, f64)>,
) -> MipProblem {
    let m = rows.len();
    let n = obj.len();
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);
    for (i, (entries, rs, b, rv)) in rows.into_iter().enumerate() {
        for (j, v) in entries {
            triplets.push(Triplet::new(i as u32, j as u32, v));
        }
        row_sense.push(rs);
        rhs.push(b);
        range_val.push(rv);
    }
    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let lp = LpProblem {
        name: "restart_test".to_string(),
        sense,
        obj_offset,
        obj,
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    };
    MipProblem::new(lp, var_types).unwrap()
}

fn base_snapshot() -> PilotSnapshot {
    PilotSnapshot {
        sense: Sense::Min,
        n_active_integers: 100,
        nodes_evaluated: 250,
        elapsed_round_s: 0.4,
        total_elapsed_s: 1.0,
        total_time_limit_s: Some(30.0),
        root_had_incumbent: true,
        initial_gap: 0.40,
        current_gap: 0.38,
        has_incumbent: true,
        new_global_int_fixings: 0,
        new_global_bound_tightenings: 0,
        new_short_global_conflict_cuts: 0,
        tree_exhausted: false,
    }
}

// =========================================================================
// 1. Restart Policy Trigger Thresholds & Cooldown Anti-Thrashing Tests
// =========================================================================

#[test]
fn policy_triggers_on_fixings_fraction_and_count() {
    let policy = RestartPolicy::with_default();

    // 2 / 100 = 2% (< 3% and < 10) -> no restart.
    let mut snap = base_snapshot();
    snap.new_global_int_fixings = 2;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::NoHighSignalDiscovery)
    );

    // 3 / 100 = 3% (>= 3%) -> restart!
    snap.new_global_int_fixings = 3;
    match policy.evaluate(&snap) {
        RestartDecision::Restart { reasons } => {
            assert_eq!(reasons.len(), 1);
            assert!(matches!(
                reasons[0],
                RestartTriggerReason::GlobalVarFixings {
                    fixed_count: 3,
                    ..
                }
            ));
        }
        other => panic!("expected Restart on 3% fixings, got {other:?}"),
    }

    // Large model: 10 / 1000 = 1% (< 3% but >= 10 count) -> restart!
    snap.n_active_integers = 1_000;
    snap.new_global_int_fixings = 10;
    assert!(policy.evaluate(&snap).is_restart());

    // 9 / 1000 = 0.9% (< 3% and < 10) -> no restart.
    snap.new_global_int_fixings = 9;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::NoHighSignalDiscovery)
    );
}

#[test]
fn policy_triggers_on_first_incumbent_gap_drop_and_conflict_cuts() {
    let policy = RestartPolicy::with_default();

    // First incumbent found when root had none.
    let mut snap = base_snapshot();
    snap.root_had_incumbent = false;
    snap.initial_gap = f64::INFINITY;
    snap.current_gap = 0.50;
    snap.has_incumbent = true;
    match policy.evaluate(&snap) {
        RestartDecision::Restart { reasons } => {
            assert!(reasons.contains(&RestartTriggerReason::FirstIncumbentFound));
        }
        other => panic!("expected FirstIncumbentFound restart, got {other:?}"),
    }

    // Gap drop of 24% (< 25%) -> no restart.
    let mut snap_gap = base_snapshot();
    snap_gap.initial_gap = 0.40;
    snap_gap.current_gap = 0.40 * 0.76;
    assert_eq!(
        policy.evaluate(&snap_gap),
        RestartDecision::Continue(SkipRestartReason::NoHighSignalDiscovery)
    );

    // Gap drop of 25% -> restart!
    snap_gap.current_gap = 0.40 * 0.75;
    match policy.evaluate(&snap_gap) {
        RestartDecision::Restart { reasons } => {
            assert!(matches!(
                reasons[0],
                RestartTriggerReason::MajorGapDrop { .. }
            ));
        }
        other => panic!("expected MajorGapDrop restart, got {other:?}"),
    }

    // Conflict cuts: 19 -> Continue, 20 -> Restart!
    let mut snap_cuts = base_snapshot();
    snap_cuts.new_short_global_conflict_cuts = 19;
    assert_eq!(
        policy.evaluate(&snap_cuts),
        RestartDecision::Continue(SkipRestartReason::NoHighSignalDiscovery)
    );
    snap_cuts.new_short_global_conflict_cuts = 20;
    match policy.evaluate(&snap_cuts) {
        RestartDecision::Restart { reasons } => {
            assert!(reasons.contains(&RestartTriggerReason::GlobalConflictCutBatch {
                cut_count: 20
            }));
        }
        other => panic!("expected GlobalConflictCutBatch restart, got {other:?}"),
    }
}

#[test]
fn policy_enforces_cooldown_max_restarts_time_and_tiny_tree_guards() {
    let mut cfg = RestartPolicyConfig::default();
    cfg.max_restarts = 2;
    cfg.cooldown_nodes = 200;
    cfg.cooldown_time_s = 1.5;
    cfg.min_remaining_time_s = 2.0;
    cfg.min_remaining_time_fraction = 0.25;
    cfg.near_solved_gap_tol = 0.01;
    cfg.min_active_integers = 10;

    let mut policy = RestartPolicy::new(cfg.clone());

    // Tree already solved -> never restart.
    let mut snap = base_snapshot();
    snap.new_global_int_fixings = 15;
    snap.tree_exhausted = true;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::TreeAlreadySolved)
    );

    // Tiny model (< min_active_integers) -> never restart.
    snap.tree_exhausted = false;
    snap.n_active_integers = 8;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::TooFewActiveIntegers)
    );
    snap.n_active_integers = 100;

    // Near-optimal gap -> never restart.
    snap.current_gap = 0.008;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::NearOptimalGap)
    );
    snap.current_gap = 0.35;

    // Insufficient remaining time (fraction < 25% or absolute < 2.0s).
    snap.total_time_limit_s = Some(10.0);
    snap.total_elapsed_s = 8.0; // remaining 2.0s = 20% < 25%
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::InsufficientRemainingTime)
    );
    snap.total_time_limit_s = Some(40.0);
    snap.total_elapsed_s = 5.0;

    // First restart succeeds.
    assert!(policy.evaluate(&snap).is_restart());
    policy.record_restart(250, 5.0, vec![RestartTriggerReason::FirstIncumbentFound]);
    assert_eq!(policy.restarts_performed(), 1);
    assert_eq!(policy.remaining_restarts(), 1);

    // Immediately after restart 1: node cooldown active (120 < 200).
    snap.nodes_evaluated = 120;
    snap.total_elapsed_s = 8.0;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::CooldownActive)
    );

    // Enough nodes, but time cooldown still active (5.5 - 5.0 = 0.5 < 1.5).
    snap.nodes_evaluated = 250;
    snap.total_elapsed_s = 5.5;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::CooldownActive)
    );

    // Both cooldowns satisfied -> second restart succeeds!
    snap.total_elapsed_s = 7.0;
    assert!(policy.evaluate(&snap).is_restart());
    policy.record_restart(250, 7.0, vec![RestartTriggerReason::FirstIncumbentFound]);
    assert_eq!(policy.restarts_performed(), 2);
    assert_eq!(policy.remaining_restarts(), 0);

    // Max restarts reached -> third restart blocked!
    snap.total_elapsed_s = 12.0;
    assert_eq!(
        policy.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::MaxRestartsReached)
    );

    // Disabled policy -> Disabled.
    let disabled = RestartPolicy::new(RestartPolicyConfig::disabled());
    assert_eq!(
        disabled.evaluate(&snap),
        RestartDecision::Continue(SkipRestartReason::Disabled)
    );
}

// =========================================================================
// 2. Min/Max + obj_offset + Range Rows + Dual-Bound Monotonicity Tests
// =========================================================================

#[test]
fn dual_bound_monotonicity_min_and_max_with_nan_safety() {
    // Min: dual bound can only increase.
    assert_eq!(merge_dual_bound(Sense::Min, 10.0, 12.5), 12.5);
    assert_eq!(merge_dual_bound(Sense::Min, 12.5, 9.0), 12.5);
    assert_eq!(merge_dual_bound(Sense::Min, f64::NEG_INFINITY, -5.0), -5.0);
    assert_eq!(merge_dual_bound(Sense::Min, 12.5, f64::NAN), 12.5);
    assert_eq!(merge_dual_bound(Sense::Min, f64::NAN, 12.5), 12.5);

    // Max: dual bound can only decrease.
    assert_eq!(merge_dual_bound(Sense::Max, 50.0, 42.0), 42.0);
    assert_eq!(merge_dual_bound(Sense::Max, 42.0, 48.0), 42.0);
    assert_eq!(merge_dual_bound(Sense::Max, f64::INFINITY, 100.0), 100.0);
    assert_eq!(merge_dual_bound(Sense::Max, 42.0, f64::NAN), 42.0);
}

#[test]
fn harvest_min_and_max_with_obj_offset_and_positive_negative_range_rows() {
    let tol = Tolerances::default();

    for &(sense, obj_offset, range_rhs, range_val) in &[
        (Sense::Min, 17.5, 2.0, 3.0),   // Range [2, 5]
        (Sense::Max, -11.25, 5.0, -3.0), // Range [2, 5] via negative range_val
    ] {
        // 5 variables: x0..x3 binary, x4 continuous in [0, 4]
        // r0 (Range [2, 5]): x0 + x1 + x2 + x3 + x4 in [2, 5]
        // r1 (Le): 2*x0 + x1 + 3*x2 + x3 <= 4
        // r2 (Eq): x1 + x2 - x4 = 0  (so x4 = x1 + x2)
        let mip = make_mip(
            sense,
            obj_offset,
            vec![3.0, -2.0, 4.0, -1.0, 1.5],
            vec![0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 1.0, 4.0],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
            ],
            vec![
                (
                    vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
                    RowSense::Range,
                    range_rhs,
                    range_val,
                ),
                (
                    vec![(0, 2.0), (1, 1.0), (2, 3.0), (3, 1.0)],
                    RowSense::Le,
                    4.0,
                    0.0,
                ),
                (vec![(1, 1.0), (2, 1.0), (4, -1.0)], RowSense::Eq, 0.0, 0.0),
            ],
        );

        // Known feasible point: x = [0, 1, 0, 1, 1]:
        // r0 act = 0+1+0+1+1 = 3 in [2, 5]
        // r1 act = 0+1+0+1 = 2 <= 4
        // r2 act = 1+0-1 = 0 == 0
        let x_inc = vec![0.0, 1.0, 0.0, 1.0, 1.0];
        let inc_obj = mip.lp.eval_obj(&x_inc);
        assert!(verify_mip_feasible(&mip, &x_inc, &tol).is_ok());

        let mut hk = HarvestedKnowledge::for_mip(&mip);
        // Globally fix x0 = 0 (consistent with x_inc!) and add a valid short conflict cut x0 + x2 <= 1.
        hk.record_bound(0, 0.0, 0.0);
        let conflict = Cut::new(vec![0, 2], vec![1.0, 1.0], 1.0, RowSense::Le, CutKind::Conflict);
        assert!(hk.record_cut(conflict));
        // Also try adding a local cut (must be ignored!) and a long cut (must be rejected!).
        let mut local_cut = Cut::new(vec![1, 3], vec![1.0, 1.0], 1.0, RowSense::Le, CutKind::Gmi);
        local_cut.is_local = true;
        hk.global_cuts.push(local_cut); // force into vec directly to test apply_harvested_to_mip filter!

        assert!(hk.record_incumbent(&mip, x_inc.clone(), &tol));
        let init_dual = match sense {
            Sense::Min => inc_obj - 5.0,
            Sense::Max => inc_obj + 5.0,
        };
        hk.merge_dual_bound(sense, init_dual);

        let mut hcfg = HarvestConfig::default();
        hcfg.presolve_mode = HarvestPresolveMode::Extended;
        let outer = UndoChain::identity(mip.n_cols(), mip.n_rows());
        let applied = apply_harvested_with_undo(&mip, &mip, &outer, &hk, &hcfg).unwrap();

        assert_eq!(applied.stats.cuts_rejected_local, 1);
        assert!(applied.stats.int_vars_fixed >= 1);
        assert!(applied.best_incumbent_orig.is_some());
        let (orig_x, orig_obj) = applied.best_incumbent_orig.as_ref().unwrap();
        assert!((orig_obj - inc_obj).abs() < 1e-12);
        assert!(verify_mip_feasible(&mip, orig_x, &tol).is_ok());

        // Dual bound must NEVER regress!
        match sense {
            Sense::Min => assert!(applied.dual_bound >= init_dual - 1e-12),
            Sense::Max => assert!(applied.dual_bound <= init_dual + 1e-12),
        }

        // If Ready and warm incumbent survived into reduced space, uncrushing MUST match orig exactly!
        if applied.status == RestartApplyStatus::Ready {
            if let Some(ref warm_red) = applied.warm_incumbent_reduced {
                let chain = applied.composed_undo.as_ref().unwrap();
                let (uncrushed, u_obj) = chain.uncrush_and_verify(&mip, warm_red, &tol).unwrap();
                let red_obj = applied.restarted_mip.lp.eval_obj(warm_red) + chain.total_obj_shift();
                assert!((u_obj - red_obj).abs() < 1e-9);
                assert!(verify_mip_feasible(&mip, &uncrushed, &tol).is_ok());

                // Flattened UndoStack must produce identical uncrushed primal!
                let flat = chain.flatten().unwrap();
                let flat_x = flat.uncrush_primal(warm_red).unwrap();
                for j in 0..mip.n_cols() {
                    assert!((flat_x[j] - uncrushed[j]).abs() < 1e-10);
                }
            }
        }
    }
}

// =========================================================================
// 3. Multi-Restart Composed UndoStack Exactness Tests
// =========================================================================

#[test]
fn multi_restart_composed_undo_chain_and_flattened_stack_exactness() {
    let tol = Tolerances::default();
    // 10-variable MIP with obj_offset, doubletons, continuous dependent vars, Range row, and binaries.
    // x0..x6 binary, x7..x9 continuous
    // r0: x7 - 2*x0 - x1 = 3.0       (eliminable continuous eq)
    // r1: x8 + x2 + x3 = 2.0         (eliminable continuous eq)
    // r2: x9 - x4 - 3*x5 = 1.0       (eliminable continuous eq)
    // r3 (Range [2, 6]): x0 + x1 + x2 + x3 + x4 + x5 + x6 in [2, 6]
    // r4: x0 + x2 + x4 <= 2
    // r5: x1 + x3 + x5 + x6 >= 1
    // r6: 2*x3 + x4 + x6 <= 3
    let orig_mip = make_mip(
        Sense::Min,
        42.25,
        vec![2.0, -1.5, 3.0, 1.0, -2.5, 4.0, 0.5, 1.0, -0.5, 2.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0],
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
        ],
        vec![
            (vec![(7, 1.0), (0, -2.0), (1, -1.0)], RowSense::Eq, 3.0, 0.0),
            (vec![(8, 1.0), (2, 1.0), (3, 1.0)], RowSense::Eq, 2.0, 0.0),
            (vec![(9, 1.0), (4, -1.0), (5, -3.0)], RowSense::Eq, 1.0, 0.0),
            (
                vec![
                    (0, 1.0),
                    (1, 1.0),
                    (2, 1.0),
                    (3, 1.0),
                    (4, 1.0),
                    (5, 1.0),
                    (6, 1.0),
                ],
                RowSense::Range,
                2.0,
                4.0,
            ),
            (vec![(0, 1.0), (2, 1.0), (4, 1.0)], RowSense::Le, 2.0, 0.0),
            (
                vec![(1, 1.0), (3, 1.0), (5, 1.0), (6, 1.0)],
                RowSense::Ge,
                1.0,
                0.0,
            ),
            (vec![(3, 2.0), (4, 1.0), (6, 1.0)], RowSense::Le, 3.0, 0.0),
        ],
    );

    // Feasible reference point on orig_mip:
    // x0=1, x1=1, x2=0, x3=0, x4=1, x5=0, x6=1 => x7=6, x8=2, x9=2
    // sum(x0..x6)=4 in [2,6]; x0+x2+x4=2<=2; x1+x3+x5+x6=2>=1; 2*0+1+1=2<=3.
    let x_ref = vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 6.0, 2.0, 2.0];
    let ref_obj = orig_mip.lp.eval_obj(&x_ref);
    assert!(verify_mip_feasible(&orig_mip, &x_ref, &tol).is_ok());

    // Stage 0: Initial presolve
    let p0 = presolve_default(&orig_mip).unwrap();
    assert_eq!(p0.status, PresolveStatus::Reduced);
    let mut cur_mip = p0.reduced;
    let mut chain = UndoChain::from_single(p0.undo.clone());
    let mut cur_x = project_primal_forward(&p0.undo, &x_ref, cur_mip.n_cols()).unwrap();
    assert!(verify_mip_feasible(&cur_mip, &cur_x, &tol).is_ok());

    // Perform 3 consecutive restarts, each fixing an unfixed surviving variable to its x_ref value
    // and re-presolving (alternating Algebraic and Extended modes).
    for restart_idx in 0..3 {
        if cur_mip.n_cols() == 0 {
            break;
        }
        let mut hk = HarvestedKnowledge::for_mip(&cur_mip);
        assert!(hk.record_incumbent(&cur_mip, cur_x.clone(), &tol));

        // Fix first unfixed binary column to its value in cur_x.
        for j in 0..cur_mip.n_cols() {
            if cur_mip.var_types[j].is_integral() && (cur_mip.lp.upper[j] - cur_mip.lp.lower[j]) > 0.5 {
                let v = cur_x[j].round();
                hk.record_bound(j, v, v);
                break;
            }
        }
        // Also add a valid short global conflict cut satisfied by cur_x if >= 2 cols survive.
        if cur_mip.n_cols() >= 2 {
            let v0 = cur_x[0];
            let v1 = cur_x[1];
            let cut = Cut::new(
                vec![0, 1],
                vec![1.0, 1.0],
                (v0 + v1).ceil() + 1.0,
                RowSense::Le,
                CutKind::Conflict,
            );
            assert!(hk.record_cut(cut));
        }

        let mut hcfg = HarvestConfig::default();
        hcfg.presolve_mode = if restart_idx % 2 == 0 {
            HarvestPresolveMode::Algebraic
        } else {
            HarvestPresolveMode::Extended
        };

        let applied = apply_harvested_with_undo(&orig_mip, &cur_mip, &chain, &hk, &hcfg).unwrap();
        chain = applied.composed_undo.unwrap();
        cur_mip = applied.restarted_mip;

        match applied.status {
            RestartApplyStatus::Ready => {
                cur_x = applied
                    .warm_incumbent_reduced
                    .expect("valid incumbent must survive consistent fixings");
                let (u_orig, u_obj) = chain.uncrush_and_verify(&orig_mip, &cur_x, &tol).unwrap();
                let red_obj = cur_mip.lp.eval_obj(&cur_x) + chain.total_obj_shift();
                assert!((u_obj - red_obj).abs() < 1e-9);
                assert!(verify_mip_feasible(&orig_mip, &u_orig, &tol).is_ok());

                // Flattened UndoStack must match UndoChain exactly!
                let flat = chain.flatten().unwrap();
                let flat_orig = flat.uncrush_primal(&cur_x).unwrap();
                assert_eq!(flat_orig.len(), orig_mip.n_cols());
                for j in 0..orig_mip.n_cols() {
                    assert!(
                        (flat_orig[j] - u_orig[j]).abs() < 1e-9,
                        "restart {restart_idx} col {j}: flat={} vs chain={}",
                        flat_orig[j],
                        u_orig[j]
                    );
                }
            }
            RestartApplyStatus::Solved => {
                let (u_orig, u_obj) = chain.uncrush_and_verify(&orig_mip, &[], &tol).unwrap();
                assert!(verify_mip_feasible(&orig_mip, &u_orig, &tol).is_ok());
                assert!(u_obj <= ref_obj + 1e-8);
                let flat = chain.flatten().unwrap();
                let flat_orig = flat.uncrush_primal(&[]).unwrap();
                for j in 0..orig_mip.n_cols() {
                    assert!((flat_orig[j] - u_orig[j]).abs() < 1e-9);
                }
                break;
            }
            other => panic!("unexpected restart status {other:?}"),
        }
    }
    assert!(chain.n_stages() >= 2);
}

#[test]
fn compose_undo_stacks_handles_scaled_flipped_merged_and_shifted_ops() {
    // Stage 1: 4 -> 2 cols
    // x_orig[3] = (10 - x[1] + x[2]) / 2
    // x[2] = 0.5 * x[0] + 1.0
    // x_merged_0 = x[0] + 2 * x[1] (MergedParallelCols)
    // x[0] scaled by 2.0, ShiftedObj +5.0
    let mut s1 = UndoStack::new(4, 2);
    s1.set_maps(vec![Some(0), None, None, None], vec![Some(0), None])
        .unwrap();
    s1.push(UndoOp::SubstitutedVar {
        col: 3,
        rhs: 10.0,
        pivot_coeff: 2.0,
        indices: vec![1, 2],
        coeffs: vec![1.0, -1.0],
    });
    s1.push(UndoOp::DoubletonEq {
        col_elim: 2,
        col_keep: 0,
        scale: 0.5,
        shift: 1.0,
    });
    s1.push(UndoOp::MergedParallelCols {
        col_elim: 1,
        col_keep: 0,
        ratio: 2.0,
        lower_elim: 0.0,
        upper_elim: 4.0,
        lower_keep: 0.0,
        upper_keep: 10.0,
    });
    s1.push(UndoOp::ScaledCol {
        col: 0,
        factor: 2.0,
    });
    s1.push(UndoOp::ShiftedObj { delta: 5.0 });

    // Stage 2: 1 -> 1 col, FlippedCol(0, offset=10.0) + ShiftedObj(-1.5)
    let mut s2 = UndoStack::new(1, 1);
    s2.set_maps(vec![Some(0)], vec![Some(0)]).unwrap();
    s2.push(UndoOp::FlippedCol {
        col: 0,
        offset: 10.0,
    });
    s2.push(UndoOp::ShiftedObj { delta: -1.5 });

    let chain = UndoChain::from_stages(4, 2, vec![s1.clone(), s2.clone()]);
    let flat = compose_undo_stacks(&s1, &s2).unwrap();

    let x_red = [6.0];
    let from_chain = chain.uncrush_primal(&x_red).unwrap();
    let from_flat = flat.uncrush_primal(&x_red).unwrap();
    assert_eq!(from_chain.len(), 4);
    assert_eq!(from_flat.len(), 4);
    for j in 0..4 {
        assert!((from_chain[j] - from_flat[j]).abs() < 1e-12);
    }
    assert!((chain.total_obj_shift() - 3.5).abs() < 1e-12);
    assert!((flat.total_obj_shift() - 3.5).abs() < 1e-12);
}

// =========================================================================
// 4. Infeasible Detection Upon Harvesting Global Fixings & Cutoff Tests
// =========================================================================

#[test]
fn infeasible_detection_on_domain_cross_integer_empty_and_represolve_conflict() {
    let mip = make_mip(
        Sense::Min,
        0.0,
        vec![1.0, 2.0, 3.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 5.0, 1.0],
        vec![VarType::Binary, VarType::Integer, VarType::Binary],
        vec![
            (vec![(0, 1.0), (2, 1.0)], RowSense::Ge, 1.0, 0.0),
            (vec![(1, 1.0), (2, 1.0)], RowSense::Le, 4.0, 0.0),
        ],
    );

    // Case A: Direct domain cross on harvested global bounds (x0 lb=1, ub=0).
    let mut hk_cross = HarvestedKnowledge::for_mip(&mip);
    hk_cross.record_bound(0, 1.0, 0.0);
    let res_a = apply_harvested_to_mip(&mip, &hk_cross, &HarvestConfig::default()).unwrap();
    assert_eq!(res_a.status, RestartApplyStatus::Infeasible);
    assert_eq!(res_a.dual_bound, f64::INFINITY);

    // Case B: Non-integer open interval (0.2 <= x1 <= 0.8 for Integer x1 -> ceil=1 > floor=0).
    let mut hk_int = HarvestedKnowledge::for_mip(&mip);
    hk_int.record_bound(1, 0.2, 0.8);
    let res_b = apply_harvested_to_mip(&mip, &hk_int, &HarvestConfig::default()).unwrap();
    assert_eq!(res_b.status, RestartApplyStatus::Infeasible);

    // Case C: Individually feasible fixings (x0=0, x2=0) violate row x0 + x2 >= 1 in re-presolve!
    let mut hk_row = HarvestedKnowledge::for_mip(&mip);
    hk_row.record_bound(0, 0.0, 0.0);
    hk_row.record_bound(2, 0.0, 0.0);
    let res_c = apply_harvested_to_mip(&mip, &hk_row, &HarvestConfig::default()).unwrap();
    assert_eq!(res_c.status, RestartApplyStatus::Infeasible);

    // Case D: Same infeasible tightening when a verified incumbent ALREADY exists + cutoff bound
    // -> MUST return OptimalByCutoff (NEVER Infeasible!) and preserve incumbent & safe dual bound!
    let mut hk_cutoff = HarvestedKnowledge::for_mip(&mip);
    assert!(hk_cutoff.record_incumbent(&mip, vec![1.0, 0.0, 0.0], &Tolerances::default()));
    hk_cutoff.merge_dual_bound(Sense::Min, 0.5);
    hk_cutoff.bounds_used_cutoff = Some(0.9); // e.g. 10% gap cutoff
    hk_cutoff.record_bound(0, 0.0, 0.0);
    hk_cutoff.record_bound(2, 0.0, 0.0);
    let res_d = apply_harvested_to_mip(&mip, &hk_cutoff, &HarvestConfig::default()).unwrap();
    assert_eq!(res_d.status, RestartApplyStatus::OptimalByCutoff);
    let inc = res_d
        .best_incumbent_pre
        .expect("verified incumbent must NEVER be dropped");
    assert_eq!(inc.primal, vec![1.0, 0.0, 0.0]);
    assert!((inc.obj - 1.0).abs() < 1e-12);
    // Dual bound is conservatively bounded by bounds_used_cutoff (0.9), NOT overstated to 1.0!
    assert!((res_d.dual_bound - 0.9).abs() < 1e-12);

    // Case E: Contradictory global conflict cut makes MIP infeasible in re-presolve.
    let mut hk_cut = HarvestedKnowledge::for_mip(&mip);
    // Row 0 says x0 + x2 >= 1; global cut says x0 + x2 <= 0!
    assert!(hk_cut.record_cut(Cut::new(
        vec![0, 2],
        vec![1.0, 1.0],
        0.0,
        RowSense::Le,
        CutKind::Conflict,
    )));
    let res_e = apply_harvested_to_mip(&mip, &hk_cut, &HarvestConfig::default()).unwrap();
    assert_eq!(res_e.status, RestartApplyStatus::Infeasible);
}

#[test]
fn cut_filtering_rejects_local_long_ill_conditioned_and_duplicate_cuts() {
    let mip = make_mip(
        Sense::Min,
        0.0,
        vec![1.0; 20],
        vec![0.0; 20],
        vec![1.0; 20],
        vec![VarType::Binary; 20],
        vec![(
            (0..20).map(|j| (j, 1.0)).collect(),
            RowSense::Ge,
            2.0,
            0.0,
        )],
    );

    let mut hk = HarvestedKnowledge::for_mip(&mip);

    // 1. Local cut (rejected).
    let mut c_local = Cut::new(vec![0, 1], vec![1.0, 1.0], 1.0, RowSense::Le, CutKind::Conflict);
    c_local.is_local = true;
    hk.global_cuts.push(c_local);

    // 2. Long cut (nnz = 18 > max_cut_nnz = 16 -> rejected).
    let c_long = Cut::new(
        (0..18).map(|j| j as u32).collect(),
        vec![1.0; 18],
        10.0,
        RowSense::Le,
        CutKind::Gmi,
    );
    hk.global_cuts.push(c_long);

    // 3. Ill-conditioned cut (dynamic range 1e6 > 1e4 -> rejected).
    let c_bad = Cut::new(
        vec![0, 1],
        vec![1e6, 1.0],
        1e6,
        RowSense::Le,
        CutKind::Mir,
    );
    hk.global_cuts.push(c_bad);

    // 4. Two identical valid short conflict cuts (one accepted, one rejected as duplicate).
    let c_ok1 = Cut::new(vec![0, 1], vec![1.0, 1.0], 1.0, RowSense::Le, CutKind::Conflict);
    let c_ok2 = Cut::new(vec![0, 1], vec![2.0, 2.0], 2.0, RowSense::Le, CutKind::Conflict);
    hk.global_cuts.push(c_ok1);
    hk.global_cuts.push(c_ok2);

    let mut cfg = HarvestConfig::default();
    cfg.presolve_mode = HarvestPresolveMode::None;
    let res = apply_harvested_to_mip(&mip, &hk, &cfg).unwrap();
    assert_eq!(res.status, RestartApplyStatus::Ready);
    assert_eq!(res.stats.cuts_accepted, 1);
    assert_eq!(res.stats.cuts_rejected_local, 1);
    assert_eq!(res.stats.cuts_rejected_nnz, 1);
    assert_eq!(res.stats.cuts_rejected_numerical, 1);
    assert_eq!(res.stats.cuts_rejected_duplicate, 1);
    assert_eq!(res.restarted_mip.n_rows(), mip.n_rows() + 1);
}

// =========================================================================
// 5. End-to-End Parallel BbEngine + HarvestingEvaluator + RestartController
// =========================================================================

/// Synthetic B&B evaluator simulating a deep tree that publishes global bound tightenings and
/// conflict cuts into `SharedState`, so we can test live pilot monitoring and parallel harvesting
/// directly against `nm_bb_tree::BbEngine`.
#[derive(Clone)]
struct SyntheticPilotEvaluator {
    n_cols: usize,
    publish_fixings: usize,
    publish_conflicts: usize,
    max_depth: u32,
    published: Arc<AtomicUsize>,
}

impl NodeEvaluator for SyntheticPilotEvaluator {
    fn evaluate_node(&mut self, node: &BbNode, _cutoff: f64, shared: &SharedState) -> NodeOutcome {
        let count = self.published.fetch_add(1, Ordering::Relaxed);
        if count < self.publish_fixings && count < self.n_cols {
            shared.publish_bound_tightening(count as u32, 0.0, 0.0);
        }
        if count < self.publish_conflicts && self.n_cols >= 2 {
            let a = (count % (self.n_cols - 1)) as u32;
            let b = (a + 1) % (self.n_cols as u32);
            let cut = Cut::new(
                vec![a, b],
                vec![1.0, 1.0],
                1.0,
                RowSense::Le,
                CutKind::Conflict,
            );
            shared.publish_cut(cut);
        }

        if node.depth >= self.max_depth {
            let mut x = vec![0.0; self.n_cols];
            // Put 1s on the last two variables so x is feasible and unaffected by 0-fixings on 0..publish_fixings.
            if self.n_cols >= 2 {
                x[self.n_cols - 1] = 1.0;
                x[self.n_cols - 2] = 1.0;
            }
            return NodeOutcome::Integral(x, 2.0);
        }

        let lb = node.lower_bound + 0.01;
        let c1 = node.make_child(vec![], lb, lb + 0.5, None);
        let c2 = node.make_child(vec![], lb + 0.005, lb + 0.6, None);
        NodeOutcome::Branch(vec![c1, c2], lb)
    }
}

#[test]
fn live_pilot_monitor_stops_parallel_bb_only_when_high_signal_triggers() {
    let n = 24;
    let mip = make_mip(
        Sense::Min,
        0.0,
        vec![1.0; n],
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![(
            (0..n).map(|j| (j, 1.0)).collect(),
            RowSense::Ge,
            2.0,
            0.0,
        )],
    );

    let mut pcfg = RestartPolicyConfig::default();
    pcfg.pilot_nodes = 40;
    pcfg.min_active_integers = 10;
    pcfg.min_vars_fixed_count = 10;

    // Run 1: High-signal discoveries (12 global fixings + 22 conflict cuts) -> live monitor MUST
    // trigger Restart and call shared.request_stop() well before tree exhaustion!
    let buf_trigger = Arc::new(
        DiscoveryHarvestBuffer::for_mip(&mip, 16, Tolerances::default()).with_live_pilot(
            LivePilotConfig {
                policy: RestartPolicy::new(pcfg.clone()),
                sense: Sense::Min,
                n_active_integers: n,
                pilot_nodes: 40,
                pilot_time_s: 10.0,
                root_had_incumbent: true,
                initial_gap: 0.5,
                prior_elapsed_s: 0.0,
                total_time_limit_s: Some(60.0),
            },
        ),
    );

    let mut bb_cfg = BbConfig::default();
    bb_cfg.threads = 4;
    bb_cfg.n_cols = n;
    let engine = BbEngine::new(bb_cfg.clone());
    let published = Arc::new(AtomicUsize::new(0));
    let res1 = engine.solve_with_factory(BbNode::root(0.0), |_| {
        let inner = SyntheticPilotEvaluator {
            n_cols: n,
            publish_fixings: 12,
            publish_conflicts: 22,
            max_depth: 10, // 2^10 = 1024 leaves if not stopped
            published: Arc::clone(&published),
        };
        HarvestingEvaluator::new(inner, Arc::clone(&buf_trigger))
    });

    assert!(buf_trigger.live_restart_triggered());
    assert!(buf_trigger.int_vars_fixed() >= 10);
    assert!(buf_trigger.short_conflict_cuts() >= 20);
    assert!(
        res1.stats.nodes_evaluated < 500,
        "live monitor should stop early; evaluated {}",
        res1.stats.nodes_evaluated
    );

    // Run 2: Zero discoveries -> live monitor returns Continue and does NOT stop BbEngine!
    let buf_no_trigger = Arc::new(
        DiscoveryHarvestBuffer::for_mip(&mip, 16, Tolerances::default()).with_live_pilot(
            LivePilotConfig {
                policy: RestartPolicy::new(pcfg),
                sense: Sense::Min,
                n_active_integers: n,
                pilot_nodes: 20,
                pilot_time_s: 10.0,
                root_had_incumbent: true,
                initial_gap: 0.5,
                prior_elapsed_s: 0.0,
                total_time_limit_s: Some(60.0),
            },
        ),
    );
    let published2 = Arc::new(AtomicUsize::new(0));
    let res2 = engine.solve_with_factory(BbNode::root(0.0), |_| {
        let inner = SyntheticPilotEvaluator {
            n_cols: n,
            publish_fixings: 0,
            publish_conflicts: 0,
            max_depth: 6, // 2^7 - 1 = 127 nodes -> finishes completely!
            published: Arc::clone(&published2),
        };
        HarvestingEvaluator::new(inner, Arc::clone(&buf_no_trigger))
    });

    assert!(!buf_no_trigger.live_restart_triggered());
    assert_eq!(
        buf_no_trigger.live_decision(),
        Some(RestartDecision::Continue(
            SkipRestartReason::NoHighSignalDiscovery
        ))
    );
    assert_eq!(res2.status, MipStatus::Optimal);
}

#[test]
fn restart_controller_end_to_end_preserves_incumbent_and_monotonic_dual_bound() {
    let n = 16;
    let orig_mip = make_mip(
        Sense::Max,
        10.0,
        vec![2.0; n],
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![(
            (0..n).map(|j| (j, 1.0)).collect(),
            RowSense::Le,
            6.0,
            0.0,
        )],
    );

    let mut pcfg = RestartPolicyConfig::default();
    pcfg.max_restarts = 2;
    pcfg.pilot_nodes = 100;
    pcfg.cooldown_nodes = 50;
    pcfg.min_active_integers = 6;
    pcfg.min_vars_fixed_count = 4;

    let mut hcfg = HarvestConfig::default();
    hcfg.presolve_mode = HarvestPresolveMode::Algebraic;

    let ctrl = RestartController::new(pcfg, hcfg, Some(30.0));
    let initial_undo = UndoChain::identity(orig_mip.n_cols(), orig_mip.n_rows());

    // Initial incumbent: 3 ones => obj = 10 + 6 = 16, initial dual bound (Max) = 22.0.
    let mut init_x = vec![0.0; n];
    init_x[n - 1] = 1.0;
    init_x[n - 2] = 1.0;
    init_x[n - 3] = 1.0;

    let result = ctrl
        .run(
            &orig_mip,
            orig_mip.clone(),
            initial_undo,
            22.0,
            Some(init_x),
            |ctx| {
                if ctx.round_index == 0 {
                    // Round 0: harvest 4 global fixings x0..x3 = 0 and find a better incumbent (4 ones => obj=18)
                    // and report tighter Max dual bound 21.0!
                    for j in 0..4 {
                        ctx.harvest_buffer.record_bound_tightening(j, 0.0, 0.0);
                    }
                    let mut x = vec![0.0; ctx.current_mip.n_cols()];
                    for j in (ctx.current_mip.n_cols() - 4)..ctx.current_mip.n_cols() {
                        x[j] = 1.0;
                    }
                    Ok(RoundSearchOutcome {
                        status: MipStatus::NodeLimit,
                        primal_reduced: Some(x),
                        incumbent_obj: 18.0,
                        dual_bound: 21.0,
                        nodes_evaluated: 100,
                        lp_iters: 300,
                        solve_time_s: 0.05,
                        bounds_used_cutoff: None,
                    })
                } else {
                    // Round 1 (restarted MIP has 4 fewer vars!):
                    // Intentionally return a WORSE Max dual bound (25.0 > 21.0) and NO primal
                    // (hit TimeLimit) to verify monotonicity and incumbent preservation!
                    assert_eq!(ctx.current_mip.n_cols(), n - 4);
                    assert!(
                        ctx.warm_incumbent_reduced.is_some(),
                        "warm incumbent must be carried forward into restarted MIP"
                    );
                    assert!((ctx.known_dual_bound - 21.0).abs() < 1e-12);
                    Ok(RoundSearchOutcome {
                        status: MipStatus::TimeLimit,
                        primal_reduced: None,
                        incumbent_obj: f64::NEG_INFINITY,
                        dual_bound: 25.0, // worse than 21.0 for Max!
                        nodes_evaluated: 80,
                        lp_iters: 200,
                        solve_time_s: 0.04,
                        bounds_used_cutoff: None,
                    })
                }
            },
        )
        .unwrap();

    assert_eq!(result.stats.restarts_performed, 1);
    // Monotonicity: Max dual bound stayed at 21.0 (NOT degraded to 25.0)!
    assert!((result.dual_bound - 21.0).abs() < 1e-12);
    // Incumbent preservation: best incumbent from round 0 (obj=18.0) was NEVER lost!
    assert!((result.obj - 18.0).abs() < 1e-12);
    let orig_x = result.primal_orig.expect("must keep verified incumbent");
    assert!(verify_mip_feasible(&orig_mip, &orig_x, &Tolerances::default()).is_ok());
    assert!((orig_mip.lp.eval_obj(&orig_x) - 18.0).abs() < 1e-12);
}

// =========================================================================
// 6. MPS Roundtrip & Randomized Brute-Force Soundness Stress Test
// =========================================================================

#[test]
fn mps_parsed_range_and_offset_multi_restart_postsolve() {
    let mps_text = "\
NAME          RESTART_MPS
OBJSENSE
 MIN
ROWS
 N  OBJ
 L  R1
 G  R2
 E  R3
COLUMNS
    MARKER1   'MARKER'                 'INTORG'
    X0        OBJ                2.0   R1                 1.0
    X0        R2                 1.0   R3                 1.0
    X1        OBJ                3.0   R1                 1.0
    X1        R2                 1.0
    X2        OBJ                1.0   R1                 2.0
    X2        R2                 1.0   R3                 1.0
    X3        OBJ                4.0   R1                 1.0
    X3        R2                 2.0
    MARKER2   'MARKER'                 'INTEND'
    C0        OBJ                0.5   R3                -1.0
RHS
    RHS1      OBJ              -10.0   R1                 4.0
    RHS1      R2                 2.0   R3                 0.0
RANGES
    RNG1      R2                 3.0
BOUNDS
 BV BND1      X0
 BV BND1      X1
 BV BND1      X2
 BV BND1      X3
 LO BND1      C0                 0.0
 UP BND1      C0                 5.0
ENDATA
";
    let orig_mip = mps_to_mip(parse_mps(mps_text).unwrap());
    let tol = Tolerances::default();

    // Feasible solution: X0=1, X1=0, X2=1, X3=0, C0=2
    // R1: 1+0+2+0 = 3 <= 4
    // R2: 1+0+1+0 = 2 in [2, 5]
    // R3: 1+1-2 = 0 == 0
    let x_feas = vec![1.0, 0.0, 1.0, 0.0, 2.0];
    let feas_obj = orig_mip.lp.eval_obj(&x_feas);
    assert!(verify_mip_feasible(&orig_mip, &x_feas, &tol).is_ok());

    let p0 = presolve_extended_default(&orig_mip).unwrap();
    let chain0 = UndoChain::from_single(p0.undo.clone());
    let x_red0 = project_primal_forward(&p0.undo, &x_feas, p0.reduced.n_cols()).unwrap();
    assert!(verify_mip_feasible(&p0.reduced, &x_red0, &tol).is_ok());

    let mut hk = HarvestedKnowledge::for_mip(&p0.reduced);
    assert!(hk.record_incumbent(&p0.reduced, x_red0.clone(), &tol));
    if p0.reduced.n_cols() > 0 {
        let v = x_red0[0].round();
        hk.record_bound(0, v, v);
    }

    let applied = apply_harvested_with_undo(
        &orig_mip,
        &p0.reduced,
        &chain0,
        &hk,
        &HarvestConfig::default(),
    )
    .unwrap();
    let chain1 = applied.composed_undo.unwrap();
    let flat = chain1.flatten().unwrap();

    match applied.status {
        RestartApplyStatus::Ready => {
            let warm = applied.warm_incumbent_reduced.unwrap();
            let (u_orig, u_obj) = chain1.uncrush_and_verify(&orig_mip, &warm, &tol).unwrap();
            assert!((u_obj - feas_obj).abs() < 1e-9);
            let u_flat = flat.uncrush_primal(&warm).unwrap();
            for j in 0..orig_mip.n_cols() {
                assert!((u_orig[j] - u_flat[j]).abs() < 1e-9);
            }
        }
        RestartApplyStatus::Solved => {
            let (u_orig, u_obj) = chain1.uncrush_and_verify(&orig_mip, &[], &tol).unwrap();
            assert!(verify_mip_feasible(&orig_mip, &u_orig, &tol).is_ok());
            assert!(u_obj <= feas_obj + 1e-9);
        }
        other => panic!("unexpected status {other:?}"),
    }
}

fn enumerate_binary_mip(mip: &MipProblem) -> Vec<(Vec<f64>, f64)> {
    let n = mip.n_cols();
    let tol = Tolerances::default();
    let mut out = Vec::new();
    for mask in 0usize..(1usize << n) {
        let mut x = vec![0.0; n];
        for j in 0..n {
            x[j] = ((mask >> j) & 1) as f64;
        }
        if let Ok(rep) = verify_mip_feasible(mip, &x, &tol) {
            out.push((x, rep.obj));
        }
    }
    out
}

#[test]
fn randomized_bruteforce_soundness_50_mips_multi_restart() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226);
    let tol = Tolerances::default();
    let mut tested_feasible = 0usize;

    for inst in 0..50 {
        let n = 6;
        let m = 4;
        let sense = if inst % 2 == 0 { Sense::Min } else { Sense::Max };
        let obj_offset = rng.gen_range_f64(-10.0, 10.0);
        let obj: Vec<f64> = (0..n).map(|_| rng.gen_range_f64(-5.0, 5.0).round()).collect();

        let mut rows = Vec::with_capacity(m);
        let plant_feasible = inst < 40;
        let x_seed: Vec<f64> = (0..n).map(|_| rng.next_usize(2) as f64).collect();
        for _ in 0..m {
            let mut entries = Vec::new();
            let mut seed_act = 0.0;
            for j in 0..n {
                if rng.next_usize(2) == 0 {
                    let c = (rng.next_usize(7) as i64 - 3) as f64;
                    if c != 0.0 {
                        entries.push((j, c));
                        seed_act += c * x_seed[j];
                    }
                }
            }
            if entries.is_empty() {
                entries.push((0, 1.0));
                seed_act = x_seed[0];
            }
            let (rs, rhs, rv) = if plant_feasible {
                match rng.next_usize(4) {
                    0 => (RowSense::Le, seed_act + rng.next_usize(3) as f64, 0.0),
                    1 => (RowSense::Ge, seed_act - rng.next_usize(3) as f64, 0.0),
                    2 => (RowSense::Eq, seed_act, 0.0),
                    _ => {
                        let lo = seed_act - rng.next_usize(2) as f64;
                        let w = (rng.next_usize(3) + 2) as f64;
                        if rng.next_usize(2) == 0 {
                            (RowSense::Range, lo, w)
                        } else {
                            (RowSense::Range, lo + w, -w)
                        }
                    }
                }
            } else {
                match rng.next_usize(4) {
                    0 => (RowSense::Le, rng.gen_range_f64(0.0, 5.0).round(), 0.0),
                    1 => (RowSense::Ge, rng.gen_range_f64(-2.0, 2.0).round(), 0.0),
                    2 => (RowSense::Eq, rng.gen_range_f64(0.0, 3.0).round(), 0.0),
                    _ => {
                        let lo = rng.gen_range_f64(-2.0, 2.0).round();
                        let w = rng.gen_range_f64(1.0, 4.0).round();
                        if rng.next_usize(2) == 0 {
                            (RowSense::Range, lo, w)
                        } else {
                            (RowSense::Range, lo + w, -w)
                        }
                    }
                }
            };
            rows.push((entries, rs, rhs, rv));
        }

        let mip = make_mip(
            sense,
            obj_offset,
            obj,
            vec![0.0; n],
            vec![1.0; n],
            vec![VarType::Binary; n],
            rows,
        );
        let feas = enumerate_binary_mip(&mip);
        if feas.is_empty() {
            continue;
        }
        tested_feasible += 1;

        // Find true optimal point on orig mip.
        let (opt_x, opt_obj) = feas
            .iter()
            .min_by(|a, b| match sense {
                Sense::Min => a.1.total_cmp(&b.1),
                Sense::Max => b.1.total_cmp(&a.1),
            })
            .cloned()
            .unwrap();

        // Pick any suboptimal feasible point as initial incumbent, plus a valid global fixing
        // shared by ALL optimal points (here we fix 1 variable to opt_x[k], which is valid for
        // optimality!).
        let init_inc = feas[0].0.clone();

        let p0 = presolve_default(&mip).unwrap();
        if p0.status != PresolveStatus::Reduced {
            continue;
        }
        let chain0 = UndoChain::from_single(p0.undo.clone());
        let opt_red = project_primal_forward(&p0.undo, &opt_x, p0.reduced.n_cols()).unwrap();
        if verify_mip_feasible(&p0.reduced, &opt_red, &tol).is_err() {
            continue;
        }

        let mut hk = HarvestedKnowledge::for_mip(&p0.reduced);
        if let Ok(inc_red) = project_primal_forward(&p0.undo, &init_inc, p0.reduced.n_cols()) {
            let _ = hk.record_incumbent(&p0.reduced, inc_red, &tol);
        }
        // Harvest a valid bound consistent with opt_red.
        if p0.reduced.n_cols() > 0 {
            let v = opt_red[0].round();
            hk.record_bound(0, v, v);
        }
        // Harvest a valid dual bound in original sense.
        let valid_dual = match sense {
            Sense::Min => opt_obj - 1.0,
            Sense::Max => opt_obj + 1.0,
        };
        hk.merge_dual_bound(sense, valid_dual);

        let mut hcfg = HarvestConfig::default();
        hcfg.presolve_mode = if inst % 2 == 0 {
            HarvestPresolveMode::Extended
        } else {
            HarvestPresolveMode::Algebraic
        };
        let applied = apply_harvested_with_undo(&mip, &p0.reduced, &chain0, &hk, &hcfg).unwrap();

        // Must NEVER be declared Infeasible when opt_red is feasible!
        assert_ne!(
            applied.status,
            RestartApplyStatus::Infeasible,
            "inst {inst}: falsely declared feasible MIP infeasible"
        );

        // Dual bound must stay valid and monotonic!
        match sense {
            Sense::Min => {
                assert!(applied.dual_bound >= valid_dual - 1e-9);
                assert!(applied.dual_bound <= opt_obj + 1e-7);
            }
            Sense::Max => {
                assert!(applied.dual_bound <= valid_dual + 1e-9);
                assert!(applied.dual_bound >= opt_obj - 1e-7);
            }
        }

        // Every surviving feasible point in restarted_mip must uncrush cleanly to a feasible
        // point of orig mip with identical objective!
        let chain1 = applied.composed_undo.unwrap();
        let flat1 = chain1.flatten().unwrap();
        match applied.status {
            RestartApplyStatus::Solved => {
                let (u, u_obj) = chain1.uncrush_and_verify(&mip, &[], &tol).unwrap();
                assert!((u_obj - opt_obj).abs() < 1e-7);
                let u_flat = flat1.uncrush_primal(&[]).unwrap();
                for j in 0..n {
                    assert!((u[j] - u_flat[j]).abs() < 1e-8);
                }
            }
            RestartApplyStatus::Ready => {
                let red_feas = enumerate_binary_mip(&applied.restarted_mip);
                assert!(
                    !red_feas.is_empty(),
                    "inst {inst}: restarted_mip lost all feasible solutions"
                );
                let best_red_obj = red_feas
                    .iter()
                    .map(|(_, o)| *o + chain1.total_obj_shift())
                    .reduce(|a, b| match sense {
                        Sense::Min => a.min(b),
                        Sense::Max => a.max(b),
                    })
                    .unwrap();
                assert!(
                    (best_red_obj - opt_obj).abs() < 1e-7,
                    "inst {inst}: opt obj drifted: got {best_red_obj}, expected {opt_obj}"
                );
                for (rx, ro) in &red_feas {
                    let (ux, uo) = chain1.uncrush_and_verify(&mip, rx, &tol).unwrap();
                    assert!((uo - (*ro + chain1.total_obj_shift())).abs() < 1e-7);
                    let u_flat = flat1.uncrush_primal(rx).unwrap();
                    for j in 0..n {
                        assert!((ux[j] - u_flat[j]).abs() < 1e-8);
                    }
                }
            }
            RestartApplyStatus::OptimalByCutoff => {
                assert!(applied.best_incumbent_orig.is_some());
            }
            RestartApplyStatus::Infeasible | RestartApplyStatus::UnboundedOrInfeasible => {
                panic!("inst {inst}: unexpected status {:?}", applied.status);
            }
        }
    }

    assert!(tested_feasible >= 35, "expected >= 35 feasible random MIPs");
}

#[test]
fn restart_controller_handles_represolve_infeasible_and_optimal_by_cutoff() {
    // Max x0 + x1 + ... + x11 + 5.0 s.t. x0 + x1 >= 1, x_j in {0, 1}
    let n = 12;
    let orig_mip = make_mip(
        Sense::Max,
        5.0,
        vec![1.0; n],
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![(vec![(0, 1.0), (1, 1.0)], RowSense::Ge, 1.0, 0.0)],
    );

    let mut pcfg = RestartPolicyConfig::default();
    pcfg.pilot_nodes = 50;
    pcfg.min_active_integers = 6;
    pcfg.min_vars_fixed_count = 2;

    let ctrl = RestartController::new(pcfg.clone(), HarvestConfig::default(), Some(30.0));

    // Subtest A: No incumbent, harvested fixings x0=0, x1=0 contradict x0 + x1 >= 1 -> Infeasible!
    let res_infeas = ctrl
        .run(
            &orig_mip,
            orig_mip.clone(),
            UndoChain::identity(n, 1),
            f64::INFINITY,
            None,
            |ctx| {
                ctx.harvest_buffer.record_bound_tightening(0, 0.0, 0.0);
                ctx.harvest_buffer.record_bound_tightening(1, 0.0, 0.0);
                Ok(RoundSearchOutcome {
                    status: MipStatus::NodeLimit,
                    primal_reduced: None,
                    incumbent_obj: f64::NEG_INFINITY,
                    dual_bound: 17.0,
                    nodes_evaluated: 50,
                    lp_iters: 50,
                    solve_time_s: 0.01,
                    bounds_used_cutoff: None,
                })
            },
        )
        .unwrap();
    assert_eq!(res_infeas.status, MipStatus::Infeasible);
    assert!(res_infeas.primal_orig.is_none());

    // Subtest B: Verified incumbent exists (all ones => obj=17.0), harvested cutoff fixings make
    // tightened MIP infeasible -> OptimalByCutoff -> returns Optimal with preserved incumbent!
    let res_opt = ctrl
        .run(
            &orig_mip,
            orig_mip.clone(),
            UndoChain::identity(n, 1),
            20.0,
            Some(vec![1.0; n]),
            |ctx| {
                ctx.harvest_buffer.record_bound_tightening(0, 0.0, 0.0);
                ctx.harvest_buffer.record_bound_tightening(1, 0.0, 0.0);
                Ok(RoundSearchOutcome {
                    status: MipStatus::NodeLimit,
                    primal_reduced: None,
                    incumbent_obj: 17.0,
                    dual_bound: 18.0,
                    nodes_evaluated: 50,
                    lp_iters: 50,
                    solve_time_s: 0.01,
                    bounds_used_cutoff: Some(17.0),
                })
            },
        )
        .unwrap();
    assert_eq!(res_opt.status, MipStatus::Optimal);
    assert!((res_opt.obj - 17.0).abs() < 1e-12);
    assert!((res_opt.dual_bound - 17.0).abs() < 1e-12);
    assert_eq!(res_opt.primal_orig, Some(vec![1.0; n]));
}

// =========================================================================
// 7. Adversarial Regression Tests (#126)
// =========================================================================

#[test]
fn regression_optimal_under_nonzero_mip_rel_gap_never_overshoots_dual_bound() {
    // Min 100*x0 + 104*x1 s.t. x0 + x1 >= 1, x0, x1 binary -> true_opt = 100.0!
    // Suppose BbEngine runs with mip_rel_gap = 0.05 and stops with MipStatus::Optimal,
    // incumbent x = [0, 1] (obj = 104.0), and proven dual_bound = 99.0 (<= true_opt = 100.0).
    // RestartController MUST preserve dual_bound = 99.0 (NOT overwrite it to 104.0)!
    let orig_min = make_mip(
        Sense::Min,
        0.0,
        vec![100.0, 104.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![(vec![(0, 1.0), (1, 1.0)], RowSense::Ge, 1.0, 0.0)],
    );

    let mut hcfg = HarvestConfig::default();
    hcfg.tol.mip_rel_gap = 0.05;
    let ctrl = RestartController::new(RestartPolicyConfig::default(), hcfg.clone(), Some(30.0));
    let res_min = ctrl
        .run(
            &orig_min,
            orig_min.clone(),
            UndoChain::identity(2, 1),
            95.0,
            None,
            |_ctx| {
                Ok(RoundSearchOutcome {
                    status: MipStatus::Optimal,
                    primal_reduced: Some(vec![0.0, 1.0]),
                    incumbent_obj: 104.0,
                    dual_bound: 99.0,
                    nodes_evaluated: 10,
                    lp_iters: 20,
                    solve_time_s: 0.001,
                    bounds_used_cutoff: None,
                })
            },
        )
        .unwrap();

    assert_eq!(res_min.status, MipStatus::Optimal);
    assert!((res_min.obj - 104.0).abs() < 1e-12);
    assert!(
        (res_min.dual_bound - 99.0).abs() < 1e-12,
        "dual_bound must stay 99.0 (<= true_opt 100.0), got {}",
        res_min.dual_bound
    );
    assert!(res_min.dual_bound <= 100.0 + 1e-12);

    // Mirror test for Sense::Max: true_opt = 100.0, incumbent = 96.0, dual_bound = 101.0 (>= 100.0).
    let orig_max = make_mip(
        Sense::Max,
        0.0,
        vec![100.0, 96.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![(vec![(0, 1.0), (1, 1.0)], RowSense::Le, 1.0, 0.0)],
    );
    let ctrl_max = RestartController::new(RestartPolicyConfig::default(), hcfg, Some(30.0));
    let res_max = ctrl_max
        .run(
            &orig_max,
            orig_max.clone(),
            UndoChain::identity(2, 1),
            105.0,
            None,
            |_ctx| {
                Ok(RoundSearchOutcome {
                    status: MipStatus::Optimal,
                    primal_reduced: Some(vec![0.0, 1.0]),
                    incumbent_obj: 96.0,
                    dual_bound: 101.0,
                    nodes_evaluated: 10,
                    lp_iters: 20,
                    solve_time_s: 0.001,
                    bounds_used_cutoff: None,
                })
            },
        )
        .unwrap();

    assert_eq!(res_max.status, MipStatus::Optimal);
    assert!((res_max.obj - 96.0).abs() < 1e-12);
    assert!(
        (res_max.dual_bound - 101.0).abs() < 1e-12,
        "Max dual_bound must stay 101.0 (>= true_opt 100.0), got {}",
        res_max.dual_bound
    );
    assert!(res_max.dual_bound >= 100.0 - 1e-12);
}

#[test]
fn regression_apply_harvested_with_undo_explicit_shifted_obj_dual_bound_exact() {
    // orig_mip: Min 2*x0 + 3*x1 (obj_offset = 0.0), x0, x1 binary, x0 + x1 >= 1 -> true_opt = 2.0.
    // Simulate an outer UndoStack carrying explicit UndoOp::ShiftedObj { delta: -50.0 } where
    // cur_mip has obj_offset = +50.0, so cur_mip.eval_obj(x) + (-50.0) == orig_mip.eval_obj(x).
    let orig_mip = make_mip(
        Sense::Min,
        0.0,
        vec![2.0, 3.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![(vec![(0, 1.0), (1, 1.0)], RowSense::Ge, 1.0, 0.0)],
    );
    let mut cur_mip = orig_mip.clone();
    cur_mip.lp.obj_offset = 50.0;

    let mut outer_stage = UndoStack::new(2, 1);
    outer_stage.push(UndoOp::ShiftedObj { delta: -50.0 });
    let outer_chain = UndoChain::from_single(outer_stage);
    assert!((outer_chain.total_obj_shift() - (-50.0)).abs() < 1e-12);

    // Case 1: Re-presolve solves directly after harvesting x0 = 1 (x1 dual-fixed to 0 -> orig_obj = 2.0).
    let mut hk_solved = HarvestedKnowledge::for_mip(&cur_mip);
    hk_solved.record_bound(0, 1.0, 1.0);
    hk_solved.merge_dual_bound(Sense::Min, 1.0); // orig_mip coordinates!

    let res_solved = apply_harvested_with_undo(
        &orig_mip,
        &cur_mip,
        &outer_chain,
        &hk_solved,
        &HarvestConfig::default(),
    )
    .unwrap();
    assert_eq!(res_solved.status, RestartApplyStatus::Solved);
    assert!(
        (res_solved.dual_bound - 2.0).abs() < 1e-12,
        "expected orig_mip-space dual_bound = 2.0, got {}",
        res_solved.dual_bound
    );
    let (x_orig, obj_orig) = res_solved.best_incumbent_orig.unwrap();
    assert_eq!(x_orig, vec![1.0, 0.0]);
    assert!((obj_orig - 2.0).abs() < 1e-12);

    // Case 2: OptimalByCutoff with incumbent [1, 0] (orig_obj = 2.0, cur_obj = 52.0) and
    // orig_mip-space bounds_used_cutoff = Some(1.8) -> dual_bound MUST be 1.8 (NOT 51.8 or 52.0!).
    let mut hk_cutoff = HarvestedKnowledge::for_mip(&cur_mip);
    assert!(hk_cutoff.record_incumbent(&cur_mip, vec![1.0, 0.0], &Tolerances::default()));
    hk_cutoff.merge_dual_bound(Sense::Min, 1.5); // orig_mip coordinates!
    hk_cutoff.bounds_used_cutoff = Some(1.8); // orig_mip coordinates!
    hk_cutoff.record_bound(0, 0.0, 0.0);
    hk_cutoff.record_bound(1, 0.0, 0.0); // contradicts x0 + x1 >= 1

    let res_cutoff = apply_harvested_with_undo(
        &orig_mip,
        &cur_mip,
        &outer_chain,
        &hk_cutoff,
        &HarvestConfig::default(),
    )
    .unwrap();
    assert_eq!(res_cutoff.status, RestartApplyStatus::OptimalByCutoff);
    assert!(
        (res_cutoff.dual_bound - 1.8).abs() < 1e-12,
        "expected orig_mip-space dual_bound = 1.8, got {}",
        res_cutoff.dual_bound
    );
    let (_, inc_orig_obj) = res_cutoff.best_incumbent_orig.unwrap();
    assert!((inc_orig_obj - 2.0).abs() < 1e-12);
}

#[test]
fn regression_discovery_harvest_buffer_ring_wraparound_with_lagged_worker_cursor() {
    // Reproduces ring-buffer wraparound where worker A has folded seqs 1..=30 into
    // `DiscoveryHarvestBuffer`, then 10 new cuts (31..=40) are published on a ring of
    // capacity 16, and lagged worker B (cursor = 0) drains after wraparound.
    // All 10 new cuts (31..=40) MUST be captured with zero drops and zero duplicates!
    let n = 60;
    let mip = make_mip(
        Sense::Min,
        0.0,
        vec![1.0; n],
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![(
            (0..n).map(|j| (j, 1.0)).collect(),
            RowSense::Ge,
            2.0,
            0.0,
        )],
    );

    let buffer = Arc::new(DiscoveryHarvestBuffer::for_mip(
        &mip,
        16,
        Tolerances::default(),
    ));

    // Single-threaded BbEngine with tiny broadcast_ring_capacity = 16 so 40 cuts wrap the ring.
    struct WraparoundDriver {
        buffer: Arc<DiscoveryHarvestBuffer>,
        n: usize,
    }
    impl NodeEvaluator for WraparoundDriver {
        fn evaluate_node(
            &mut self,
            _node: &BbNode,
            _cutoff: f64,
            shared: &SharedState,
        ) -> NodeOutcome {
            let mut cursor_a = 0u64;
            let mut cursor_b = 0u64; // stays lagged at 0 until after wraparound!
            let mut scratch = Vec::new();

            // Publish cuts 1..=30 in batches of 10, with worker A draining after each batch
            // so none wrap before worker A sees them.
            for batch in 0..3usize {
                for k in 0..10usize {
                    let col = (batch * 10 + k) as u32;
                    let cut = Cut::new(
                        vec![col, col + 1],
                        vec![1.0, 1.0],
                        1.0,
                        RowSense::Le,
                        CutKind::Conflict,
                    );
                    shared.publish_cut(cut);
                }
                self.buffer
                    .drain_from_shared(shared, &mut cursor_a, &mut scratch);
            }
            assert_eq!(cursor_a, 30);
            assert_eq!(self.buffer.short_conflict_cuts(), 30);

            // Now publish 10 more cuts (31..=40). Ring capacity is 16, so head = 40 and the
            // ring holds seqs 25..=40. Lagged worker B (cursor_b = 0) drains FIRST!
            for k in 30..40usize {
                let col = k as u32;
                let cut = Cut::new(
                    vec![col, col + 1],
                    vec![1.0, 1.0],
                    1.0,
                    RowSense::Le,
                    CutKind::Conflict,
                );
                shared.publish_cut(cut);
            }

            self.buffer
                .drain_from_shared(shared, &mut cursor_b, &mut scratch);
            assert_eq!(cursor_b, 40);
            // Worker B MUST have captured all 10 new cuts (31..=40) without skipping them
            // AND without duplicating cuts 25..=30!
            assert_eq!(self.buffer.short_conflict_cuts(), 40);

            // Worker A draining afterwards MUST NOT duplicate cuts 31..=40 either!
            self.buffer
                .drain_from_shared(shared, &mut cursor_a, &mut scratch);
            assert_eq!(cursor_a, 40);
            assert_eq!(self.buffer.short_conflict_cuts(), 40);

            NodeOutcome::Integral(vec![1.0; self.n], self.n as f64)
        }
    }

    let mut bb_cfg = BbConfig::default();
    bb_cfg.threads = 1;
    bb_cfg.broadcast_ring_capacity = 16;
    bb_cfg.n_cols = n;

    let engine = BbEngine::new(bb_cfg);
    let res = engine.solve_with_factory(BbNode::root(0.0), |_| WraparoundDriver {
        buffer: Arc::clone(&buffer),
        n,
    });
    assert_eq!(res.status, MipStatus::Optimal);
    assert_eq!(buffer.short_conflict_cuts(), 40);
    assert_eq!(buffer.total_global_cuts(), 40);
}
