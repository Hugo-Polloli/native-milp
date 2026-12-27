use nm_core::{CscMatrix, LpProblem, MipProblem, RowSense, Sense, Triplet, VarType, Xoshiro256PlusPlus};

use crate::analysis::{
    ConflictAnalyzer, ConflictConfig, ConflictOutcome, FarkasExplanation, PropagationConflict,
    VsidsActivity,
};
use crate::clauses::{
    AddClauseResult, Clause, ClausePropStatus, ClauseStore, ClauseStoreConfig,
};
use crate::trail::{
    round_integral_lower, round_integral_upper, BoundLit, Reason, TightenStatus, Trail,
};
use crate::ConflictEngine;

// ---------------------------------------------------------------------------
// 1. Unit tests: BoundLit, rounding, Trail O(changes) backtracking
// ---------------------------------------------------------------------------

#[test]
fn bound_lit_binary_and_negation_involution() {
    let b0 = BoundLit::bin_zero(5);
    let b1 = BoundLit::bin_one(5);
    assert!(b0.is_binary_lit(VarType::Binary));
    assert!(b1.is_binary_lit(VarType::Binary));
    assert!(!b0.is_binary_lit(VarType::Integer));
    assert_eq!(b0.negate(VarType::Binary), b1);
    assert_eq!(b1.negate(VarType::Binary), b0);

    let c0 = b0.to_binary_code(VarType::Binary).unwrap();
    let c1 = b1.to_binary_code(VarType::Binary).unwrap();
    assert_eq!(c0 ^ 1, c1);
    assert_eq!(BoundLit::from_binary_code(c0), b0);
    assert_eq!(BoundLit::from_binary_code(c1), b1);

    // General integer involution: NOT(x >= 3) = (x <= 2), NOT(x <= 2) = (x >= 3).
    let il = BoundLit::lower(2, 3.0);
    let iu = il.negate(VarType::Integer);
    assert_eq!(iu, BoundLit::upper(2, 2.0));
    assert_eq!(iu.negate(VarType::Integer), il);

    // Negative integer bounds: NOT(x >= -2) = (x <= -3).
    let neg_l = BoundLit::lower(1, -2.0);
    let neg_u = neg_l.negate(VarType::Integer);
    assert_eq!(neg_u, BoundLit::upper(1, -3.0));
    assert_eq!(neg_u.negate(VarType::Integer), neg_l);

    // Continuous involution: NOT(y >= 4.5) = (y < 4.5) stored as upper(4.5), and back.
    let cl = BoundLit::lower(7, 4.5);
    let cu = cl.negate(VarType::Continuous);
    assert_eq!(cu, BoundLit::upper(7, 4.5));
    assert_eq!(cu.negate(VarType::Continuous), cl);
}

#[test]
fn integral_rounding_safety() {
    let tol = 1e-6;
    // Never over-tighten due to positive float noise on lower bound.
    assert_eq!(round_integral_lower(2.0 + 1e-12, tol), 2.0);
    assert_eq!(round_integral_lower(2.0 - 1e-12, tol), 2.0);
    assert_eq!(round_integral_lower(2.0 + 5e-7, tol), 2.0);
    assert_eq!(round_integral_lower(2.0001, tol), 3.0);
    assert_eq!(round_integral_lower(2.9999999, tol), 3.0);
    assert_eq!(round_integral_lower(-3.0 + 1e-12, tol), -3.0);
    assert_eq!(round_integral_lower(-3.0 - 1e-12, tol), -3.0);
    assert_eq!(round_integral_lower(-2.5, tol), -2.0);
    assert_eq!(round_integral_lower(f64::NEG_INFINITY, tol), f64::NEG_INFINITY);

    // Never over-tighten due to negative float noise on upper bound.
    assert_eq!(round_integral_upper(2.0 - 1e-12, tol), 2.0);
    assert_eq!(round_integral_upper(2.0 + 1e-12, tol), 2.0);
    assert_eq!(round_integral_upper(2.0 - 5e-7, tol), 2.0);
    assert_eq!(round_integral_upper(1.9999, tol), 1.0);
    assert_eq!(round_integral_upper(2.0000001, tol), 2.0);
    assert_eq!(round_integral_upper(-3.0 - 1e-12, tol), -3.0);
    assert_eq!(round_integral_upper(-2.5, tol), -3.0);
    assert_eq!(round_integral_upper(f64::INFINITY, tol), f64::INFINITY);
}

#[test]
fn trail_incremental_tightening_and_backtrack_with_infinities() {
    let mut trail = Trail::new(
        vec![0.0, f64::NEG_INFINITY, -5.0],
        vec![1.0, f64::INFINITY, 10.0],
        vec![VarType::Binary, VarType::Continuous, VarType::Integer],
        1e-7,
        1e-6,
    );

    assert_eq!(trail.decision_level(), 0);
    // Level 1: x0 >= 1, y1 >= -2.5, z2 >= 0
    assert!(matches!(
        trail.push_decision(BoundLit::bin_one(0)),
        TightenStatus::Tightened { .. }
    ));
    assert!(matches!(
        trail.tighten(BoundLit::lower(1, -2.5), Reason::RowPropagation(0)),
        TightenStatus::Tightened { .. }
    ));
    assert!(matches!(
        trail.tighten(BoundLit::lower(2, 0.0), Reason::RowPropagation(1)),
        TightenStatus::Tightened { .. }
    ));

    // Level 2: y1 <= 7.5, z2 >= 4, z2 <= 8
    assert!(matches!(
        trail.push_decision(BoundLit::upper(1, 7.5)),
        TightenStatus::Tightened { .. }
    ));
    assert!(matches!(
        trail.tighten(BoundLit::lower(2, 4.0), Reason::RowPropagation(2)),
        TightenStatus::Tightened { .. }
    ));
    assert!(matches!(
        trail.tighten(BoundLit::upper(2, 8.0), Reason::RowPropagation(3)),
        TightenStatus::Tightened { .. }
    ));

    // Contradicting bound on z2: z2 >= 9 must return Conflict and NOT mutate bounds.
    assert!(matches!(
        trail.tighten(BoundLit::lower(2, 9.0), Reason::RowPropagation(4)),
        TightenStatus::Conflict { var: 2, .. }
    ));
    assert_eq!(trail.lower()[2], 4.0);
    assert_eq!(trail.upper()[2], 8.0);

    // Earliest trail entry lookup on z2:
    // z2 >= 2 was already implied at level 1? No, level 1 only set z2 >= 0; level 2 set z2 >= 4.
    let t_ge2 = trail.earliest_trail_entry_implying(2, true, 2.0).unwrap();
    assert_eq!(trail.entries()[t_ge2 as usize].level, 2);
    // z2 >= 0 was already implied at level 1!
    let t_ge0 = trail.earliest_trail_entry_implying(2, true, 0.0).unwrap();
    assert_eq!(trail.entries()[t_ge0 as usize].level, 1);
    // z2 >= -5 is globally implied at level 0 -> None.
    assert_eq!(trail.earliest_trail_entry_implying(2, true, -5.0), None);

    // Backtrack to level 1.
    trail.backtrack(1);
    assert_eq!(trail.decision_level(), 1);
    assert_eq!(trail.lower(), &[1.0, -2.5, 0.0]);
    assert_eq!(trail.upper(), &[1.0, f64::INFINITY, 10.0]);

    // Backtrack to level 0: exact restoration including infinities.
    trail.backtrack(0);
    assert_eq!(trail.decision_level(), 0);
    assert_eq!(trail.lower(), &[0.0, f64::NEG_INFINITY, -5.0]);
    assert_eq!(trail.upper(), &[1.0, f64::INFINITY, 10.0]);
    assert!(trail.is_empty());
}

// ---------------------------------------------------------------------------
// 2. Unit tests: 2WL ClauseStore, continuous strictness, Cut export, reduce_db, Cliques
// ---------------------------------------------------------------------------

#[test]
fn clause_store_binary_fastpath_2wl_and_backtrack() {
    let var_types = vec![VarType::Binary; 5];
    let mut trail = Trail::new(vec![0.0; 5], vec![1.0; 5], var_types.clone(), 1e-7, 1e-6);
    let mut store = ClauseStore::new(5, ClauseStoreConfig::default());

    // Binary clause 0: (x0 <= 0) OR (x1 >= 1)   [x0 == 1 => x1 == 1]
    assert!(matches!(
        store.add_clause(
            vec![BoundLit::bin_zero(0), BoundLit::bin_one(1)],
            2,
            true,
            &var_types
        ),
        AddClauseResult::Stored(_)
    ));
    // Binary clause 1: (x1 <= 0) OR (x2 <= 0)   [x1 == 1 => x2 == 0]
    assert!(matches!(
        store.add_clause(
            vec![BoundLit::bin_zero(1), BoundLit::bin_zero(2)],
            2,
            true,
            &var_types
        ),
        AddClauseResult::Stored(_)
    ));
    // 3-lit clause 2: (x0 <= 0) OR (x2 >= 1) OR (x3 >= 1)  [x0==1 AND x2==0 => x3==1]
    assert!(matches!(
        store.add_clause(
            vec![
                BoundLit::bin_zero(0),
                BoundLit::bin_one(2),
                BoundLit::bin_one(3)
            ],
            3,
            true,
            &var_types
        ),
        AddClauseResult::Stored(_)
    ));
    // 3-lit clause 3: (x1 <= 0) OR (x3 <= 0) OR (x4 >= 1)  [x1==1 AND x3==1 => x4==1]
    assert!(matches!(
        store.add_clause(
            vec![
                BoundLit::bin_zero(1),
                BoundLit::bin_zero(3),
                BoundLit::bin_one(4)
            ],
            3,
            true,
            &var_types
        ),
        AddClauseResult::Stored(_)
    ));

    // Decide x0 = 1 -> chain propagates x1 = 1, x2 = 0, x3 = 1, x4 = 1.
    trail.push_decision(BoundLit::bin_one(0));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    assert_eq!(trail.lower(), &[1.0, 1.0, 0.0, 1.0, 1.0]);
    assert_eq!(trail.upper(), &[1.0, 1.0, 0.0, 1.0, 1.0]);
    assert!(store.stats.binary_propagations >= 2);

    // Backtrack to 0, decide x4 = 0, then x0 = 1 -> must hit clause conflict!
    trail.backtrack(0);
    trail.push_decision(BoundLit::bin_zero(4));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    trail.push_decision(BoundLit::bin_one(0));
    let mut hit_conflict = false;
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        if matches!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Conflict { .. }
        ) {
            hit_conflict = true;
            break;
        }
    }
    assert!(hit_conflict, "expected 2WL clause conflict after backtrack");
}

#[test]
fn continuous_strict_clause_boundary_soundness() {
    // x0 binary, y continuous in [0, 10].
    // Suppose (x0 >= 1 AND y >= 5.0) => FALSE, so learned clause is (x0 <= 0) OR (y < 5.0).
    let var_types = vec![VarType::Binary, VarType::Continuous];
    let mut trail = Trail::new(
        vec![0.0, 0.0],
        vec![1.0, 10.0],
        var_types.clone(),
        1e-7,
        1e-6,
    );
    let mut store = ClauseStore::new(2, ClauseStoreConfig::default());
    let lits = vec![
        BoundLit::bin_one(0).negate(VarType::Binary),       // x0 <= 0
        BoundLit::lower(1, 5.0).negate(VarType::Continuous), // y < 5.0 (upper(5.0))
    ];
    store.add_clause(lits, 2, true, &var_types);

    // Case A: y >= 4.99999999 (< 5.0) MUST NOT falsify (y < 5.0), so x0 stays [0, 1]!
    trail.push_decision(BoundLit::lower(1, 5.0 - 1e-8));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    assert_eq!(
        trail.upper()[0],
        1.0,
        "y = 5.0 - 1e-8 must NOT falsely trigger y < 5.0"
    );

    // Case B: y >= 5.0 DOES falsify (y < 5.0), propagating x0 <= 0!
    trail.backtrack(0);
    trail.push_decision(BoundLit::lower(1, 5.0));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    assert_eq!(trail.upper()[0], 0.0);

    // Case C: x0 >= 1 propagates u[y] <= 5.0, then later l[y] >= 5.0 MUST trigger conflict!
    trail.backtrack(0);
    trail.push_decision(BoundLit::bin_one(0));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    assert_eq!(trail.upper()[1], 5.0);

    // Now push l[y] >= 5.0 -> must wake up watch on y < 5.0 and report Conflict!
    trail.push_decision(BoundLit::lower(1, 5.0));
    let mut conflict = false;
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        if matches!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Conflict { .. }
        ) {
            conflict = true;
            break;
        }
    }
    assert!(conflict, "x0 = 1 and y = 5.0 must conflict with (x0 <= 0 OR y < 5.0)");
}

#[test]
fn binary_clause_to_cut_exactness() {
    let var_types = vec![VarType::Binary; 4];
    let clauses_to_test = vec![
        vec![BoundLit::bin_zero(0), BoundLit::bin_zero(1)],
        vec![BoundLit::bin_one(0), BoundLit::bin_zero(1)],
        vec![BoundLit::bin_one(0), BoundLit::bin_one(1), BoundLit::bin_zero(2)],
        vec![BoundLit::bin_zero(0)],
        vec![BoundLit::bin_one(3)],
    ];

    for lits in clauses_to_test {
        let cl = Clause::new(lits.clone(), 2, true, 2);
        let cut = cl.to_cut(&var_types).expect("binary clause must convert to Cut");
        assert!(!cut.is_local);

        // Exhaustively verify on all 2^4 = 16 binary points.
        for mask in 0u32..16 {
            let x: Vec<f64> = (0..4).map(|j| f64::from((mask >> j) & 1)).collect();
            let cl_sat = cl.is_satisfied_by_point(&x, &var_types, 1e-6);
            let cut_sat = cut.violation(&x) <= 1e-9;
            assert_eq!(
                cl_sat, cut_sat,
                "Cut mismatch on x={x:?} for clause {lits:?} -> cut {cut:?}"
            );
        }
    }

    // Non-binary clause must return None.
    let mixed = vec![VarType::Binary, VarType::Integer];
    let cl_mixed = Clause::new(
        vec![BoundLit::bin_zero(0), BoundLit::lower(1, 2.0)],
        2,
        true,
        2,
    );
    assert!(cl_mixed.to_cut(&mixed).is_none());
}

#[test]
fn clause_store_reduce_db_preserves_trail_locked_clauses() {
    let n = 12;
    let var_types = vec![VarType::Binary; n];
    let mut trail = Trail::new(vec![0.0; n], vec![1.0; n], var_types.clone(), 1e-7, 1e-6);
    let mut store = ClauseStore::new(
        n,
        ClauseStoreConfig {
            max_learned_clauses: 20,
            hard_clause_limit: 60,
            glue_lbd: 2,
            clause_decay: 0.999,
            reduce_fraction: 0.5,
        },
    );

    // Add a 4-lit unprotected clause (LBD = 4) and use it to propagate on trail.
    let locked_cid = match store.add_clause(
        vec![
            BoundLit::bin_zero(0),
            BoundLit::bin_zero(1),
            BoundLit::bin_zero(2),
            BoundLit::bin_one(3),
        ],
        4,
        true,
        &var_types,
    ) {
        AddClauseResult::Stored(id) => id,
        other => panic!("expected Stored, got {other:?}"),
    };

    trail.push_decision(BoundLit::bin_one(0));
    trail.push_decision(BoundLit::bin_one(1));
    trail.push_decision(BoundLit::bin_one(2));
    while let Some((_, e)) = trail.pop_next_unpropagated() {
        assert_eq!(
            store.propagate_bound_change(e.var as usize, e.is_lower, &mut trail),
            ClausePropStatus::Ok
        );
    }
    assert_eq!(trail.lower()[3], 1.0);

    // Add 100 junk unprotected clauses with high LBD.
    for k in 0..100u32 {
        let a = (k % 8) as u32;
        let b = ((k + 1) % 8) as u32;
        let c = ((k + 2) % 8) as u32;
        let d = ((k + 3) % 8) as u32;
        store.add_clause(
            vec![
                BoundLit::bin_zero(a),
                BoundLit::bin_zero(b),
                BoundLit::bin_zero(c),
                BoundLit::bin_zero(d),
            ],
            5,
            true,
            &var_types,
        );
    }
    assert!(store.needs_reduction());
    let deleted = store.reduce_db(&trail);
    assert!(deleted > 0);
    assert!(
        !store.clause(locked_cid).deleted,
        "trail-locked reason clause MUST NEVER be deleted by reduce_db"
    );
    assert!(store.active_count() <= 65);
}

// ---------------------------------------------------------------------------
// 3. Unit tests: 1-UIP Diamond, Minimal Cover Relaxation, Cliques, Farkas Rays
// ---------------------------------------------------------------------------

#[test]
fn one_uip_stops_at_first_uip_and_relaxes_non_essential_row_bounds() {
    // Variables x0..x5 binary.
    // Row 0: x0 + x1 <= 1          (if x0=1 -> x1=0)
    // Row 1: -x1 + x2 <= 0         (if x1=0 -> x2=0? No: x2 <= x1, so x1=0 -> x2=0)
    // Row 2: -x1 + x3 <= 0         (x3 <= x1, so x1=0 -> x3=0)
    // Row 3: x2 + x3 + x4 >= 1     (if x2=0, x3=0 -> x4=1)
    // Row 4: x0 + x4 + 0.1*x5 <= 1.5 (with x0=1, x4=1 -> 2.0 > 1.5; x5 is irrelevant!)
    // Actually let's make x1 the 1-UIP!
    // Level 1: decide x5 = 1 (irrelevant to conflict!)
    // Level 2: decide x0 = 1 -> Row 0 forces x1 = 0 -> Row 1 forces x2 = 0 -> Row 2 forces x3 = 0
    //          Row 3: -x2 - x3 <= -1 (i.e. x2 + x3 >= 1) -> RowInfeasible!
    // Conflict graph at level 2:
    //   Decision x0=1 -> x1=0 -> {x2=0, x3=0} -> conflict!
    //   1-UIP is x1=0 (NOT x0=1!), so learned clause is unit (x1 >= 1) -> GlobalBound(x1 >= 1)!
    let csc = CscMatrix::from_triplets(
        4,
        6,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 1, -1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(2, 1, -1.0),
            Triplet::new(2, 3, 1.0),
            Triplet::new(3, 2, 1.0),
            Triplet::new(3, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "diamond_1uip".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 6],
        lower: vec![0.0; 6],
        upper: vec![1.0; 6],
        row_sense: vec![RowSense::Le, RowSense::Le, RowSense::Le, RowSense::Ge],
        rhs: vec![1.0, 0.0, 0.0, 1.0],
        range_val: vec![0.0; 4],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 6]).unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());

    engine.trail.push_decision(BoundLit::bin_one(5));
    assert!(engine.propagate().is_ok());

    engine.trail.push_decision(BoundLit::bin_one(0));
    let conflict = engine.propagate().expect_err("expected conflict on Row 3");
    let res = engine.analyze_propagation_conflict(conflict);

    // 1-UIP is x1 <= 0, whose negation is GlobalBound(x1 >= 1)!
    assert_eq!(res.outcome, ConflictOutcome::GlobalBound(BoundLit::bin_one(1)));
    assert!(res.resolution_steps >= 1);
    assert!(res.bumped_vars.contains(&1));
    assert!(engine.vsids.score(1) > 0.0);
}

#[test]
fn minimal_cover_relaxation_drops_non_essential_knapsack_vars() {
    // 10*x0 + 1*x1 + 1*x2 + 1*x3 <= 5.
    // Decide x1=1 (L1), x2=1 (L2), x3=1 (L3), x0=1 (L4) -> RowInfeasible (min_act=13 > 5).
    // Minimal cover drops x1, x2, x3 (total cost 3 <= slack 7), leaving ONLY x0=1!
    // Therefore learns GlobalBound(x0 <= 0)!
    let csc = CscMatrix::from_triplets(
        1,
        4,
        &[
            Triplet::new(0, 0, 10.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(0, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "cover_relax".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![RowSense::Le],
        rhs: vec![5.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());

    engine.trail.push_decision(BoundLit::bin_one(1));
    engine.trail.push_decision(BoundLit::bin_one(2));
    engine.trail.push_decision(BoundLit::bin_one(3));
    engine.trail.push_decision(BoundLit::bin_one(0));

    let res = engine.analyze_propagation_conflict(PropagationConflict::RowInfeasible {
        row_idx: 0,
        is_upper_side: true,
    });
    assert_eq!(res.outcome, ConflictOutcome::GlobalBound(BoundLit::bin_zero(0)));
}

#[test]
fn clique_propagation_and_1uip_resolution() {
    // Clique 0: {x0=1, x1=1, x2=1} (x0 + x1 + x2 <= 1)
    // Row 0: x1 + x2 >= 1 (at least one of x1, x2 must be 1)
    // Decide x0 = 1 -> clique forces x1=0, x2=0 -> Row 0 infeasible!
    // 1-UIP resolves x1=0 and x2=0 through CliquePropagation(0) -> learns GlobalBound(x0 <= 0)!
    let csc = CscMatrix::from_triplets(
        1,
        3,
        &[Triplet::new(0, 1, 1.0), Triplet::new(0, 2, 1.0)],
    )
    .unwrap();
    let lp = LpProblem {
        name: "clique_1uip".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 3],
        lower: vec![0.0; 3],
        upper: vec![1.0; 3],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 3]).unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());
    engine.cliques.add_clique(
        vec![BoundLit::bin_one(0), BoundLit::bin_one(1), BoundLit::bin_one(2)],
        true,
    );

    engine.trail.push_decision(BoundLit::bin_one(0));
    let conflict = engine.propagate().expect_err("expected conflict");
    let res = engine.analyze_propagation_conflict(conflict);
    assert_eq!(res.outcome, ConflictOutcome::GlobalBound(BoundLit::bin_zero(0)));
}

#[test]
fn farkas_ray_both_orientations_global_bound_and_invalid_rejection() {
    // Row 0:  x0 + x1 + x2 <= 1
    // Row 1: -x0 + x1      >= 1  (i.e. x1 - x0 >= 1)
    // Farkas ray y = [+1, -1]:
    //   row0 * (+1) + row1 * (-1):
    //   (x0 + x1 + x2) - (-x0 + x1) <= 1 - 1
    //   2*x0 + x2 <= 0!
    // Under local bounds x0 >= 1, x2 >= 0 (global [0, 1]):
    //   min_act = 2*(1) + 0 = 2 > 0!
    // Only 1 local bound (x0 >= 1) contributes -> GlobalBound(x0 <= 0)!
    let csc = CscMatrix::from_triplets(
        2,
        3,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(1, 0, -1.0),
            Triplet::new(1, 1, 1.0),
        ],
    )
    .unwrap();
    let csr = csc.to_csr();
    let row_lhs = vec![f64::NEG_INFINITY, 1.0];
    let row_rhs = vec![1.0, f64::INFINITY];
    let global_lower = vec![0.0, 0.0, 0.0];
    let global_upper = vec![1.0, 1.0, 1.0];
    let local_lower = vec![1.0, 0.0, 0.0];
    let local_upper = vec![1.0, 1.0, 1.0];
    let var_types = vec![VarType::Binary; 3];

    let mut analyzer = ConflictAnalyzer::new(3, ConflictConfig::default());

    // Positive orientation y = [+1, -1]
    let exp_pos = analyzer.explain_farkas_ray(
        &[1.0, -1.0],
        &csr,
        &row_lhs,
        &row_rhs,
        &local_lower,
        &local_upper,
        &global_lower,
        &global_upper,
        &var_types,
        true,
    );
    assert_eq!(exp_pos, FarkasExplanation::GlobalBound(BoundLit::bin_zero(0)));

    // Negated orientation y = [-1, +1] (opposite dual simplex convention) must ALSO work!
    let exp_neg = analyzer.explain_farkas_ray(
        &[-1.0, 1.0],
        &csr,
        &row_lhs,
        &row_rhs,
        &local_lower,
        &local_upper,
        &global_lower,
        &global_upper,
        &var_types,
        true,
    );
    assert_eq!(exp_neg, FarkasExplanation::GlobalBound(BoundLit::bin_zero(0)));

    // Bogus ray y = [1, 1] (cannot combine <= and >= with same sign) -> InvalidRay!
    let exp_bad = analyzer.explain_farkas_ray(
        &[1.0, 1.0],
        &csr,
        &row_lhs,
        &row_rhs,
        &local_lower,
        &local_upper,
        &global_lower,
        &global_upper,
        &var_types,
        true,
    );
    assert_eq!(exp_bad, FarkasExplanation::InvalidRay);

    // Zero ray -> InvalidRay!
    let exp_zero = analyzer.explain_farkas_ray(
        &[0.0, 0.0],
        &csr,
        &row_lhs,
        &row_rhs,
        &local_lower,
        &local_upper,
        &global_lower,
        &global_upper,
        &var_types,
        true,
    );
    assert_eq!(exp_zero, FarkasExplanation::InvalidRay);
}

#[test]
fn range_row_negative_range_val_soundness() {
    // RowSense::Range with negative range_val = -2.0 and rhs = 5.0 means:
    //   3.0 <= x0 + 2*x1 + 2*x2 + 2*x3 <= 5.0
    // With x0..x3 binary:
    //   - If x1=0 (L1): max_act = 1 + 2 + 2 = 5 >= 3 (no propagation yet)
    //   - If x2=0 (L2): max_act = 1 + 2 = 3 >= 3 (forces x0=1, x3=1)
    //   - If x3=0 instead at L2: max_act = 1 + 2 = 3; or if x0=0 (L1), x1=0 (L2), x2=0 (L3) -> max_act = 2 < 3 -> conflict!
    let csc = CscMatrix::from_triplets(
        1,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(0, 2, 2.0),
            Triplet::new(0, 3, 2.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "neg_range".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![RowSense::Range],
        rhs: vec![5.0],
        range_val: vec![-2.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());

    // Branch x1=0 (L1), x2=0 (L2) -> forces x0=1, x3=1; wait: let's branch x0=0 (L1), x1=0 (L2),
    // which forces x2=1, x3=1 -> still feasible (act=4). Instead branch x1=0 (L1), x2=0 (L2)
    // forces x0=1, x3=1; so instead let's test direct row lower conflict with x1=0 (L1), x2=0 (L2), x3=0 (L3)
    // by setting x0=0 at L1 (max=6), x1=0 at L2 (max=4 -> forces x2=1, x3=1), wait: to force a conflict
    // on Row 0 lower side, push x1=0 (L1), then x2=0 and x0=0 without intermediate prop, or add a second row!
    // Actually: at L1 push x1=0 (max=5 >= 3, no tightening!). At L2 push x0=0 (max=4 >= 3, no tightening!).
    // Wait: if x1=0 and x0=0, max is 2+2=4 >= 3, so neither x2 nor x3 is forced to 1 yet (if x2=0 -> max=2 < 3 -> x2>=1 forced!).
    // Indeed! So at L2, x0=0 forces x2=1 and x3=1; then if we have a second constraint or test x2=0 directly:
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_zero(1)),
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_zero(0)),
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    // Now x2=1 and x3=1 were propagated at L2! Check that x2=0 contradicts L2, or test RowInfeasible directly:
    // Let's backtrack to L1 and push x2=0 -> forces x0=1, x3=1; wait: better yet, check Range conflict with x1=0, x2=0, x3=0 on a second row x2+x3<=1!
    engine.trail.backtrack(0);
    // Test with 2 rows: Row 0 is Range [3, 5] with negative range_val=-2; Row 1 is x2 + x3 <= 1.
    // Branch x1=0 (L1), x0=0 (L2) -> Row 0 forces x2=1, x3=1 -> Row 1 conflicts!
    let csc2 = CscMatrix::from_triplets(
        2,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(0, 2, 2.0),
            Triplet::new(0, 3, 2.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(1, 3, 1.0),
        ],
    )
    .unwrap();
    let lp2 = LpProblem {
        name: "neg_range_2".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![RowSense::Range, RowSense::Le],
        rhs: vec![5.0, 1.0],
        range_val: vec![-2.0, 0.0],
        csc: csc2,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(lp2, vec![VarType::Binary; 4]).unwrap();
    let mut engine2 =
        ConflictEngine::from_mip(&mip2, ConflictConfig::default(), ClauseStoreConfig::default());
    assert!(matches!(
        engine2.trail.push_decision(BoundLit::bin_zero(1)),
        TightenStatus::Tightened { .. }
    ));
    assert!(engine2.propagate().is_ok());
    assert!(matches!(
        engine2.trail.push_decision(BoundLit::bin_zero(0)),
        TightenStatus::Tightened { .. }
    ));
    let conflict = engine2.propagate().expect_err("expected conflict from Range lower side");
    let res = engine2.analyze_propagation_conflict(conflict);

    match &res.outcome {
        ConflictOutcome::LearnedClause { lits, .. } => {
            let cl = Clause::new(lits.clone(), 2, true, 2);
            for mask in 0u32..16 {
                let x: Vec<f64> = (0..4).map(|j| f64::from((mask >> j) & 1)).collect();
                let act0 = x[0] + 2.0 * x[1] + 2.0 * x[2] + 2.0 * x[3];
                let act1 = x[2] + x[3];
                if (3.0 - 1e-7..=5.0 + 1e-7).contains(&act0) && act1 <= 1.0 + 1e-7 {
                    assert!(
                        cl.is_satisfied_by_point(&x, &mip2.var_types, 1e-6),
                        "feasible point {x:?} violated clause {lits:?}"
                    );
                }
            }
            // Infeasible point (0,0,1,1) violates Row 1 and (0,0,0,1) violates Row 0; (x0=0, x1=0) must violate learned clause!
            assert!(!cl.is_satisfied_by_point(&[0.0, 0.0, 1.0, 0.0], &mip2.var_types, 1e-6));
        }
        other => panic!("expected LearnedClause, got {other:?}"),
    }
}

#[test]
fn vsids_activity_bump_and_rescale() {
    let mut vsids = VsidsActivity::new(4, 0.5);
    vsids.bump_and_decay(&[1, 3]);
    assert_eq!(vsids.score(1), 1.0);
    assert_eq!(vsids.score(3), 1.0);
    assert_eq!(vsids.score(0), 0.0);
    vsids.bump_and_decay(&[1]);
    assert_eq!(vsids.score(1), 3.0);
    assert!(vsids.score(1) > vsids.score(3));
}

// ---------------------------------------------------------------------------
// 4. Test-Only Self-Contained Phase-I Simplex LP Feasibility & Farkas Ray Extractor
// ---------------------------------------------------------------------------

/// Solves LP feasibility for `row_lhs <= A x <= row_rhs`, `lo <= x <= hi` using a
/// self-contained Phase-I tableau simplex (Bland's rule for anti-cycling) and returns:
/// - `Ok(x)` if LP feasible (primal point `x`),
/// - `Err(Some(y))` if LP infeasible with a genuine Farkas dual ray `y` (length `m`),
/// - `Err(None)` if Phase-I hit iteration/numerical limit.
///
/// Used ONLY in tests to produce genuine dual-simplex Farkas rays on random MILPs.
fn test_lp_feasibility_and_farkas(
    csr: &nm_core::CsrMatrix,
    row_lhs: &[f64],
    row_rhs: &[f64],
    lo: &[f64],
    hi: &[f64],
) -> Result<Vec<f64>, Option<Vec<f64>>> {
    let m_orig = csr.n_rows;
    let n = csr.n_cols;

    // Quick bound check.
    for j in 0..n {
        if lo[j] > hi[j] + 1e-9 {
            return Err(None);
        }
        if !lo[j].is_finite() || !hi[j].is_finite() {
            return Err(None);
        }
    }

    // Shift variables: z_j = x_j - lo[j], so 0 <= z_j <= cap_j = hi[j] - lo[j].
    // Build canonical <= constraints:
    //   1) Row upper sides (row_rhs < +inf):   a_i^T z <= row_rhs[i] - a_i^T lo   (tag = +(i+1))
    //   2) Row lower sides (row_lhs > -inf):  -a_i^T z <= -row_lhs[i] + a_i^T lo  (tag = -(i+1))
    //   3) Variable upper bounds:              z_j     <= hi[j] - lo[j]           (tag = 0)
    let mut ineq_rows: Vec<(Vec<f64>, f64, isize)> = Vec::new();

    for i in 0..m_orig {
        let (cols, vals) = csr.row(i);
        let mut a_lo = 0.0;
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            a_lo += v * lo[c as usize];
        }
        if row_rhs[i].is_finite() {
            let mut row = vec![0.0; n];
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                row[c as usize] = v;
            }
            ineq_rows.push((row, row_rhs[i] - a_lo, (i as isize) + 1));
        }
        if row_lhs[i].is_finite() {
            let mut row = vec![0.0; n];
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                row[c as usize] = -v;
            }
            ineq_rows.push((row, -row_lhs[i] + a_lo, -((i as isize) + 1)));
        }
    }
    for j in 0..n {
        let mut row = vec![0.0; n];
        row[j] = 1.0;
        ineq_rows.push((row, hi[j] - lo[j], 0));
    }

    let m = ineq_rows.len();
    if m == 0 {
        return Ok(lo.to_vec());
    }

    // Check if z = 0 is already feasible.
    if ineq_rows.iter().all(|(_, b, _)| *b >= -1e-9) {
        return Ok(lo.to_vec());
    }

    // Standard form for each inequality k:
    //   If b_k >= 0:  r_k^T z + s_k = b_k               (s_k basic!)
    //   If b_k <  0: -r_k^T z - s_k + a_k = -b_k > 0    (a_k basic, cost +1 in Phase I!)
    // Variables:
    //   0..n              : z_j >= 0
    //   n..(n + m)        : slacks s_k >= 0
    //   (n + m)..total_v  : artificials a_p >= 0
    let mut art_of_row: Vec<Option<usize>> = vec![None; m];
    let mut n_art = 0usize;
    for k in 0..m {
        if ineq_rows[k].1 < -1e-12 {
            art_of_row[k] = Some(n_art);
            n_art += 1;
        }
    }
    let total_v = n + m + n_art;
    // Tableau: (m + 1) rows x (total_v + 1) cols. Last row is reduced cost row for min sum(a).
    let cols_t = total_v + 1;
    let mut tab = vec![0.0f64; (m + 1) * cols_t];
    let mut basis = vec![0usize; m];

    for k in 0..m {
        let (ref r, b, _) = ineq_rows[k];
        if let Some(a_idx) = art_of_row[k] {
            let sign = -1.0;
            for j in 0..n {
                tab[k * cols_t + j] = sign * r[j];
            }
            tab[k * cols_t + (n + k)] = -1.0;
            let col_a = n + m + a_idx;
            tab[k * cols_t + col_a] = 1.0;
            tab[k * cols_t + total_v] = -b;
            basis[k] = col_a;
            // Objective min sum(a): initial obj row has c_j; subtract basic artificial row so c_B = 0.
            // Row m stores (c - c_B^T B^{-1} A) in cols 0..total_v, and -obj in col total_v.
            for col in 0..cols_t {
                tab[m * cols_t + col] -= tab[k * cols_t + col];
            }
            tab[m * cols_t + col_a] = 0.0;
        } else {
            for j in 0..n {
                tab[k * cols_t + j] = r[j];
            }
            tab[k * cols_t + (n + k)] = 1.0;
            tab[k * cols_t + total_v] = b.max(0.0);
            basis[k] = n + k;
        }
    }

    // Simplex iterations with Bland's rule.
    let max_iters = 2000;
    for _ in 0..max_iters {
        // Choose first entering variable with negative reduced cost (Bland's rule).
        let mut enter = None;
        for col in 0..total_v {
            if tab[m * cols_t + col] < -1e-9 {
                enter = Some(col);
                break;
            }
        }
        let Some(enter_col) = enter else {
            break; // Optimal!
        };

        // Minimum ratio test with Bland's tie-breaking on basis index.
        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for r in 0..m {
            let a_re = tab[r * cols_t + enter_col];
            if a_re > 1e-10 {
                let ratio = tab[r * cols_t + total_v] / a_re;
                let better = if ratio < best_ratio - 1e-12 {
                    true
                } else if (ratio - best_ratio).abs() <= 1e-12 {
                    leave.map_or(true, |lr: usize| basis[r] < basis[lr])
                } else {
                    false
                };
                if better {
                    best_ratio = ratio;
                    leave = Some(r);
                }
            }
        }
        let Some(leave_row) = leave else {
            return Err(None);
        };

        // Pivot on (leave_row, enter_col).
        let piv = tab[leave_row * cols_t + enter_col];
        let inv_piv = 1.0 / piv;
        for col in 0..cols_t {
            tab[leave_row * cols_t + col] *= inv_piv;
        }
        tab[leave_row * cols_t + enter_col] = 1.0;

        for r in 0..=m {
            if r == leave_row {
                continue;
            }
            let factor = tab[r * cols_t + enter_col];
            if factor.abs() > 1e-15 {
                for col in 0..cols_t {
                    tab[r * cols_t + col] -= factor * tab[leave_row * cols_t + col];
                }
                tab[r * cols_t + enter_col] = 0.0;
            }
        }
        basis[leave_row] = enter_col;
    }

    let phase1_obj = -tab[m * cols_t + total_v];
    if phase1_obj <= 1e-7 {
        // Feasible! Reconstruct x = lo + z.
        let mut x = lo.to_vec();
        for r in 0..m {
            let bcol = basis[r];
            if bcol < n {
                x[bcol] = lo[bcol] + tab[r * cols_t + total_v];
            }
        }
        return Ok(x);
    }

    // LP is INFEASIBLE! Extract exact Farkas dual ray for original rows from slack reduced costs!
    // In row m, slack s_k (col n + k) had cost 0 and original column (+1 if b_k>=0, -1 if b_k<0).
    // The reduced cost rc[n + k] >= 0 is the nonnegative dual multiplier lambda_k >= 0 on
    // inequality k: r_k^T z <= b_k (i.e. sum_k lambda_k r_k^T z <= sum_k lambda_k b_k)!
    // Check: for z_j >= 0, rc[j] = 0 - sum_k lambda_k r_{k,j} >= 0 => sum_k lambda_k r_{k,j} <= 0?
    // Wait: in row m, we subtracted artificial rows (where s_k had -1, so s_k started with +1 in row m).
    // Thus row m = c_orig^T - pi^T M, where for row k:
    //   - if b_k >= 0: M_k = (+r_k, +e_k), so s_k has coeff +1 -> rc[s_k] = -pi_k >= 0 => lambda_k = rc[s_k] >= 0!
    //   - if b_k <  0: M_k = (-r_k, -e_k), so s_k has coeff -1 -> rc[s_k] = +pi_k >= 0 => lambda_k = rc[s_k] >= 0!
    // In BOTH cases, lambda_k = tab[m * cols_t + (n + k)] >= 0 multiplies inequality k: r_k^T z <= b_k!
    // Because in row m: sum_k lambda_k * (+r_k) has reduced cost rc[z_j] = sum_k lambda_k * r_{k,j} >= 0,
    // wait: for z_j, coeff in M_k is +r_k (when b_k>=0) and -r_k (when b_k<0), so
    //   rc[z_j] = -sum_{b_k>=0} pi_k r_{k,j} - sum_{b_k<0} pi_k (-r_{k,j})
    //           = sum_{b_k>=0} lambda_k r_{k,j} + sum_{b_k<0} lambda_k r_{k,j}
    //           = sum_k lambda_k r_{k,j} >= 0!
    // And -phase1_obj = -pi^T b_M = sum_k lambda_k b_k < 0!
    // Therefore: (sum_k lambda_k r_k)^T z >= 0 > sum_k lambda_k b_k!
    // Converting back to original rows (dropping the variable upper-bound rows tag == 0,
    // which are captured automatically by `upper[j]` in Farkas min_act!):
    //   - tag = +(i+1): row i upper side (+a_i^T x <= row_rhs[i]) -> y[i] += lambda_k
    //   - tag = -(i+1): row i lower side (-a_i^T x <= -row_lhs[i]) -> y[i] -= lambda_k
    let mut y = vec![0.0f64; m_orig];
    for k in 0..m {
        let lambda = tab[m * cols_t + (n + k)];
        if lambda <= 1e-12 {
            continue;
        }
        let tag = ineq_rows[k].2;
        if tag > 0 {
            y[(tag - 1) as usize] += lambda;
        } else if tag < 0 {
            y[(-tag - 1) as usize] -= lambda;
        }
    }
    Err(Some(y))
}

// ---------------------------------------------------------------------------
// 5. Brute-Force Soundness Suite: 150+ Random Binary / Integer / Mixed MILPs
// ---------------------------------------------------------------------------

fn generate_random_milp(
    rng: &mut Xoshiro256PlusPlus,
    n_bin: usize,
    n_int: usize,
    n_cont: usize,
    m: usize,
) -> MipProblem {
    let n = n_bin + n_int + n_cont;
    let mut var_types = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    for _ in 0..n_bin {
        var_types.push(VarType::Binary);
        lower.push(0.0);
        upper.push(1.0);
    }
    for _ in 0..n_int {
        var_types.push(VarType::Integer);
        let lo = (rng.next_usize(3) as i32 - 1) as f64; // -1, 0, or 1
        let hi = lo + (rng.next_usize(3) as f64) + 1.0; // span 1..=3
        lower.push(lo);
        upper.push(hi);
    }
    for _ in 0..n_cont {
        var_types.push(VarType::Continuous);
        let lo = (rng.next_usize(3) as i32 - 1) as f64;
        let hi = lo + (rng.next_usize(4) as f64) + 1.5;
        lower.push(lo);
        upper.push(hi);
    }

    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);

    // Optional reference point to keep ~65% of instances feasible with multiple solutions.
    let make_feasible = rng.next_f64() < 0.7;
    let ref_x: Vec<f64> = (0..n)
        .map(|j| match var_types[j] {
            VarType::Binary => (rng.next_usize(2)) as f64,
            VarType::Integer => {
                let span = (upper[j] - lower[j]) as usize + 1;
                lower[j] + (rng.next_usize(span) as f64)
            }
            VarType::Continuous => rng.gen_range_f64(lower[j], upper[j]),
        })
        .collect();

    for i in 0..m {
        let mut row_act_ref = 0.0;
        let mut min_act = 0.0;
        let mut max_act = 0.0;
        let mut nnz_row = 0;

        for j in 0..n {
            if rng.next_f64() < 0.5 {
                let raw = (rng.next_usize(7) as i32 - 3) as f64;
                let coeff = if raw == 0.0 {
                    1.0
                } else if var_types[j] == VarType::Continuous {
                    raw * 0.5
                } else {
                    raw
                };
                triplets.push(Triplet::new(i as u32, j as u32, coeff));
                row_act_ref += coeff * ref_x[j];
                if coeff > 0.0 {
                    min_act += coeff * lower[j];
                    max_act += coeff * upper[j];
                } else {
                    min_act += coeff * upper[j];
                    max_act += coeff * lower[j];
                }
                nnz_row += 1;
            }
        }
        if nnz_row == 0 {
            let j = rng.next_usize(n);
            triplets.push(Triplet::new(i as u32, j as u32, 1.0));
            row_act_ref = ref_x[j];
            min_act = lower[j];
            max_act = upper[j];
        }

        let sense_roll = rng.next_usize(10);
        let (s, b, rv) = if sense_roll < 4 {
            // Le
            let b = if make_feasible {
                row_act_ref + (rng.next_usize(3) as f64)
            } else {
                min_act + 0.52 * (max_act - min_act)
            };
            (RowSense::Le, b.round(), 0.0)
        } else if sense_roll < 8 {
            // Ge
            let b = if make_feasible {
                row_act_ref - (rng.next_usize(3) as f64)
            } else {
                min_act + 0.48 * (max_act - min_act)
            };
            (RowSense::Ge, b.round(), 0.0)
        } else if sense_roll == 8 {
            // Range (positive or negative range_val)
            let width = (rng.next_usize(4) + 2) as f64;
            if rng.next_usize(2) == 0 {
                let lo_r = if make_feasible {
                    (row_act_ref - rng.gen_range_f64(0.0, width)).floor()
                } else {
                    (min_act + 0.35 * (max_act - min_act)).floor()
                };
                (RowSense::Range, lo_r, width)
            } else {
                let hi_r = if make_feasible {
                    (row_act_ref + rng.gen_range_f64(0.0, width)).ceil()
                } else {
                    (min_act + 0.65 * (max_act - min_act)).ceil()
                };
                (RowSense::Range, hi_r, -width)
            }
        } else {
            // Eq (only when feasible-seeded on integer-dominated rows, else Le)
            if make_feasible && n_cont == 0 {
                (RowSense::Eq, row_act_ref.round(), 0.0)
            } else {
                (RowSense::Le, (min_act + 0.52 * (max_act - min_act)).round(), 0.0)
            }
        };

        row_sense.push(s);
        rhs.push(b);
        range_val.push(rv);
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let lp = LpProblem {
        name: "rand_milp".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: (0..n).map(|_| (rng.next_usize(9) as i32 - 4) as f64).collect(),
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    MipProblem::new(lp, var_types).unwrap()
}

/// Enumerates ALL feasible solutions for pure-integer/binary MILPs, or for mixed MILPs
/// enumerates all integer assignments and verifies LP feasibility over continuous vars.
fn brute_force_feasible_solutions(mip: &MipProblem) -> Vec<Vec<f64>> {
    let n = mip.n_cols();
    let csr = mip.lp.csc.to_csr();
    let (row_lhs, row_rhs) = mip.lp.all_row_bounds();

    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| mip.var_types[j].is_integral())
        .collect();
    let has_cont = int_cols.len() < n;

    let mut cur_lo = mip.lp.lower.clone();
    let mut cur_hi = mip.lp.upper.clone();
    let mut sols = Vec::new();

    fn dfs(
        idx: usize,
        int_cols: &[usize],
        has_cont: bool,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        cur_lo: &mut [f64],
        cur_hi: &mut [f64],
        sols: &mut Vec<Vec<f64>>,
    ) {
        if idx == int_cols.len() {
            if !has_cont {
                // Direct row check on integer vector `cur_lo`.
                let mut ok = true;
                for i in 0..csr.n_rows {
                    let (cols, vals) = csr.row(i);
                    let mut act = 0.0;
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        act += v * cur_lo[c as usize];
                    }
                    if act < row_lhs[i] - 1e-7 || act > row_rhs[i] + 1e-7 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    sols.push(cur_lo.to_vec());
                }
            } else if let Ok(x) =
                test_lp_feasibility_and_farkas(csr, row_lhs, row_rhs, cur_lo, cur_hi)
            {
                // Double check exact feasibility of returned primal point `x`.
                let mut ok = true;
                for i in 0..csr.n_rows {
                    let (cols, vals) = csr.row(i);
                    let mut act = 0.0;
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        act += v * x[c as usize];
                    }
                    if act < row_lhs[i] - 1e-6 || act > row_rhs[i] + 1e-6 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    sols.push(x);
                }
            }
            return;
        }

        let col = int_cols[idx];
        let lo = mip.lp.lower[col] as i64;
        let hi = mip.lp.upper[col] as i64;
        for val in lo..=hi {
            cur_lo[col] = val as f64;
            cur_hi[col] = val as f64;
            dfs(
                idx + 1,
                int_cols,
                has_cont,
                mip,
                csr,
                row_lhs,
                row_rhs,
                cur_lo,
                cur_hi,
                sols,
            );
        }
        cur_lo[col] = mip.lp.lower[col];
        cur_hi[col] = mip.lp.upper[col];
    }

    dfs(
        0,
        &int_cols,
        has_cont,
        mip,
        &csr,
        &row_lhs,
        &row_rhs,
        &mut cur_lo,
        &mut cur_hi,
        &mut sols,
    );
    sols
}

/// Verifies a learned conflict outcome against EVERY feasible solution in `feasible_sols`.
fn assert_outcome_sound(
    outcome: &ConflictOutcome,
    var_types: &[VarType],
    feasible_sols: &[Vec<f64>],
    context: &str,
) {
    match outcome {
        ConflictOutcome::GlobalInfeasible => {
            assert!(
                feasible_sols.is_empty(),
                "{context}: learned GlobalInfeasible but problem has {} feasible solutions (e.g. {:?})",
                feasible_sols.len(),
                feasible_sols[0]
            );
        }
        ConflictOutcome::GlobalBound(lit) => {
            let cl = Clause::new(vec![*lit], 0, true, 2);
            for x in feasible_sols {
                assert!(
                    cl.is_satisfied_by_point(x, var_types, 1e-5),
                    "{context}: GlobalBound {lit:?} cut off feasible solution {x:?}"
                );
            }
            if let Some(cut) = cl.to_cut(var_types) {
                for x in feasible_sols {
                    assert!(
                        cut.violation(x) <= 1e-5,
                        "{context}: binary Cut {cut:?} cut off feasible solution {x:?}"
                    );
                }
            }
        }
        ConflictOutcome::LearnedClause {
            lits,
            is_global,
            lbd,
            ..
        } => {
            if *is_global {
                let cl = Clause::new(lits.clone(), *lbd, true, 2);
                for x in feasible_sols {
                    assert!(
                        cl.is_satisfied_by_point(x, var_types, 1e-5),
                        "{context}: learned clause {lits:?} cut off feasible solution {x:?}"
                    );
                }
                if let Some(cut) = cl.to_cut(var_types) {
                    for x in feasible_sols {
                        assert!(
                            cut.violation(x) <= 1e-5,
                            "{context}: binary Cut {cut:?} cut off feasible solution {x:?}"
                        );
                    }
                }
            }
        }
        ConflictOutcome::Aborted => {}
    }
}

/// Runs a complete recursive branch-and-propagate + LP-Farkas solver on `mip` with conflict
/// learning enabled, asserting soundness of EVERY learned propagation clause AND EVERY
/// Farkas dual-ray clause against `feasible_sols`, and counting nodes explored.
struct SearchStats {
    nodes: u64,
    prop_clauses_learned: u64,
    farkas_lp_infeasible: u64,
    farkas_lp_err_none: u64,
    farkas_clauses_learned: u64,
    farkas_global_infeas: u64,
    farkas_aborted: u64,
    global_bounds_learned: u64,
    found_feasible: bool,
}

fn run_soundness_search(
    mip: &MipProblem,
    feasible_sols: &[Vec<f64>],
    use_learning: bool,
    use_farkas_lp: bool,
    rng: &mut Xoshiro256PlusPlus,
) -> SearchStats {
    let mut engine =
        ConflictEngine::from_mip(mip, ConflictConfig::default(), ClauseStoreConfig::default());
    let mut stats = SearchStats {
        nodes: 0,
        prop_clauses_learned: 0,
        farkas_lp_infeasible: 0,
        farkas_lp_err_none: 0,
        farkas_clauses_learned: 0,
        farkas_global_infeas: 0,
        farkas_aborted: 0,
        global_bounds_learned: 0,
        found_feasible: false,
    };

    // Initial root propagation.
    engine.propagator.mark_all_rows_dirty();
    if let Err(conflict) = engine.propagate() {
        let res = engine.analyze_propagation_conflict(conflict);
        assert_outcome_sound(&res.outcome, &mip.var_types, feasible_sols, "root-prop");
        assert!(
            feasible_sols.is_empty(),
            "root propagation proved infeasibility on a feasible MILP!"
        );
        return stats;
    }

    // Recursive DFS with conflict learning & non-chronological clause pruning.
    fn dfs(
        engine: &mut ConflictEngine,
        mip: &MipProblem,
        feasible_sols: &[Vec<f64>],
        use_learning: bool,
        use_farkas_lp: bool,
        rng: &mut Xoshiro256PlusPlus,
        stats: &mut SearchStats,
    ) -> Result<(), ()> {
        stats.nodes += 1;
        if stats.nodes > 5_000 {
            return Ok(());
        }

        // Propagate current node.
        if let Err(conflict) = engine.propagate() {
            if use_learning {
                let res = engine.analyze_propagation_conflict(conflict);
                assert_outcome_sound(&res.outcome, &mip.var_types, feasible_sols, "dfs-prop");
                match &res.outcome {
                    ConflictOutcome::GlobalInfeasible => return Err(()),
                    ConflictOutcome::GlobalBound(lit) => {
                        stats.global_bounds_learned += 1;
                        stats.prop_clauses_learned += 1;
                        // Store as unit/global clause if valid; don't disturb caller's stack level here.
                        let _ = engine.clauses.add_clause(
                            vec![*lit],
                            0,
                            true,
                            engine.trail.var_types(),
                        );
                    }
                    ConflictOutcome::LearnedClause {
                        lits,
                        lbd,
                        is_global,
                        ..
                    } => {
                        stats.prop_clauses_learned += 1;
                        engine.clauses.add_clause(
                            lits.clone(),
                            *lbd,
                            *is_global,
                            engine.trail.var_types(),
                        );
                        if engine.clauses.needs_reduction() {
                            engine.clauses.reduce_db(&engine.trail);
                        }
                    }
                    ConflictOutcome::Aborted => {}
                }
            }
            return Ok(());
        }

        // Check LP relaxation for Farkas dual-ray conflict!
        if use_farkas_lp {
            match test_lp_feasibility_and_farkas(
                &engine.propagator.csr,
                &engine.propagator.row_lhs,
                &engine.propagator.row_rhs,
                engine.trail.lower(),
                engine.trail.upper(),
            ) {
                Ok(_lp_x) => {}
                Err(Some(farkas_ray)) => {
                    stats.farkas_lp_infeasible += 1;
                    if use_learning {
                        // Test standalone Farkas explanation first.
                        let standalone = engine.analyzer.explain_farkas_ray(
                            &farkas_ray,
                            &engine.propagator.csr,
                            &engine.propagator.row_lhs,
                            &engine.propagator.row_rhs,
                            engine.trail.lower(),
                            engine.trail.upper(),
                            engine.trail.global_lower(),
                            engine.trail.global_upper(),
                            engine.trail.var_types(),
                            true,
                        );
                        match &standalone {
                            FarkasExplanation::GlobalInfeasible => {
                                assert!(
                                    feasible_sols.is_empty(),
                                    "standalone Farkas proved GlobalInfeasible on feasible MILP"
                                );
                            }
                            FarkasExplanation::GlobalBound(lit) => {
                                let cl = Clause::new(vec![*lit], 0, true, 2);
                                for x in feasible_sols {
                                    assert!(
                                        cl.is_satisfied_by_point(x, &mip.var_types, 1e-5),
                                        "standalone Farkas GlobalBound {lit:?} cut off {x:?}"
                                    );
                                }
                            }
                            FarkasExplanation::ConflictClause { lits, is_global } if *is_global => {
                                let cl = Clause::new(lits.clone(), 0, true, 2);
                                for x in feasible_sols {
                                    assert!(
                                        cl.is_satisfied_by_point(x, &mip.var_types, 1e-5),
                                        "standalone Farkas clause {lits:?} cut off {x:?}"
                                    );
                                }
                                if let Some(cut) = standalone.to_cut(&mip.var_types) {
                                    for x in feasible_sols {
                                        assert!(
                                            cut.violation(x) <= 1e-5,
                                            "standalone Farkas Cut {cut:?} cut off {x:?}"
                                        );
                                    }
                                }
                            }
                            _ => {}
                        }

                        // Test full trail-integrated 1-UIP Farkas conflict analysis!
                        let res = engine.analyze_farkas_conflict(&farkas_ray, true);
                        assert_outcome_sound(
                            &res.outcome,
                            &mip.var_types,
                            feasible_sols,
                            "dfs-farkas",
                        );
                        match &res.outcome {
                            ConflictOutcome::GlobalInfeasible => {
                                stats.farkas_global_infeas += 1;
                                return Err(());
                            }
                            ConflictOutcome::GlobalBound(lit) => {
                                stats.global_bounds_learned += 1;
                                stats.farkas_clauses_learned += 1;
                                let _ = engine.clauses.add_clause(
                                    vec![*lit],
                                    0,
                                    true,
                                    engine.trail.var_types(),
                                );
                            }
                            ConflictOutcome::LearnedClause {
                                lits,
                                lbd,
                                is_global,
                                ..
                            } => {
                                stats.farkas_clauses_learned += 1;
                                engine.clauses.add_clause(
                                    lits.clone(),
                                    *lbd,
                                    *is_global,
                                    engine.trail.var_types(),
                                );
                            }
                            ConflictOutcome::Aborted => {
                                stats.farkas_aborted += 1;
                            }
                        }
                    }
                    return Ok(());
                }
                Err(None) => {
                    stats.farkas_lp_err_none += 1;
                }
            }
        }

        // Pick an unfixed integral variable to branch on.
        let unfixed: Vec<usize> = (0..mip.n_cols())
            .filter(|&j| {
                mip.var_types[j].is_integral()
                    && engine.trail.upper()[j] - engine.trail.lower()[j] > 0.5
            })
            .collect();
        if unfixed.is_empty() {
            // Leaf: check true feasibility!
            if let Ok(_) = test_lp_feasibility_and_farkas(
                &engine.propagator.csr,
                &engine.propagator.row_lhs,
                &engine.propagator.row_rhs,
                engine.trail.lower(),
                engine.trail.upper(),
            ) {
                stats.found_feasible = true;
            }
            return Ok(());
        }

        let pick = unfixed[rng.next_usize(unfixed.len())];
        let lo = engine.trail.lower()[pick];
        let hi = engine.trail.upper()[pick];
        let mid = ((lo + hi) * 0.5).floor();

        let saved_level = engine.trail.decision_level();
        // Branch 1: x[pick] <= mid
        let (first_lit, second_lit) = if rng.next_usize(2) == 0 {
            (
                BoundLit::upper(pick as u32, mid),
                BoundLit::lower(pick as u32, mid + 1.0),
            )
        } else {
            (
                BoundLit::lower(pick as u32, mid + 1.0),
                BoundLit::upper(pick as u32, mid),
            )
        };

        if let TightenStatus::Tightened { .. } = engine.trail.push_decision(first_lit) {
            dfs(
                engine,
                mip,
                feasible_sols,
                use_learning,
                use_farkas_lp,
                rng,
                stats,
            )?;
        }
        engine.propagator.clear_dirty_rows();
        engine.trail.backtrack(saved_level);

        // Branch 2: opposite side
        if let TightenStatus::Tightened { .. } = engine.trail.push_decision(second_lit) {
            dfs(
                engine,
                mip,
                feasible_sols,
                use_learning,
                use_farkas_lp,
                rng,
                stats,
            )?;
        }
        engine.propagator.clear_dirty_rows();
        engine.trail.backtrack(saved_level);
        Ok(())
    }

    let _ = dfs(
        &mut engine,
        mip,
        feasible_sols,
        use_learning,
        use_farkas_lp,
        rng,
        &mut stats,
    );
    stats
}

#[test]
fn brute_force_soundness_150_random_milps_prop_and_farkas() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226_05);

    let mut total_prop_clauses = 0u64;
    let mut total_farkas_infeas = 0u64;
    let mut total_farkas_err_none = 0u64;
    let mut total_farkas_clauses = 0u64;
    let mut total_farkas_global = 0u64;
    let mut total_farkas_aborted = 0u64;
    let mut total_global_bounds = 0u64;
    let mut total_nodes_learned = 0u64;
    let mut total_nodes_plain = 0u64;

    // 1) 60 random pure-binary MILPs (n = 7..9, m = 7..12)
    for case in 0..60 {
        let n = 7 + (case % 3);
        let m = 7 + (case % 6);
        let mip = generate_random_milp(&mut rng, n, 0, 0, m);
        let sols = brute_force_feasible_solutions(&mip);

        let mut rng_cdcl = Xoshiro256PlusPlus::seed_from_u64(10_000 + case as u64);
        let mut rng_plain = Xoshiro256PlusPlus::seed_from_u64(10_000 + case as u64);

        let st_cdcl = run_soundness_search(&mip, &sols, true, true, &mut rng_cdcl);
        let st_plain = run_soundness_search(&mip, &sols, false, true, &mut rng_plain);

        assert_eq!(
            st_cdcl.found_feasible,
            !sols.is_empty(),
            "binary case {case}: CDCL feasibility disagreement (true sols={})",
            sols.len()
        );
        total_prop_clauses += st_cdcl.prop_clauses_learned;
        total_farkas_infeas += st_cdcl.farkas_lp_infeasible;
        total_farkas_err_none += st_cdcl.farkas_lp_err_none;
        total_farkas_clauses += st_cdcl.farkas_clauses_learned;
        total_farkas_global += st_cdcl.farkas_global_infeas;
        total_farkas_aborted += st_cdcl.farkas_aborted;
        total_global_bounds += st_cdcl.global_bounds_learned;
        total_nodes_learned += st_cdcl.nodes;
        total_nodes_plain += st_plain.nodes;
    }

    // 2) 50 random general-integer MILPs (n = 4..5, bounds in [-1, 4], m = 6..10)
    for case in 0..50 {
        let n_bin = 1 + (case % 2);
        let n_int = 3 + (case % 2);
        let m = 6 + (case % 5);
        let mip = generate_random_milp(&mut rng, n_bin, n_int, 0, m);
        let sols = brute_force_feasible_solutions(&mip);

        let mut rng_cdcl = Xoshiro256PlusPlus::seed_from_u64(20_000 + case as u64);
        let st_cdcl = run_soundness_search(&mip, &sols, true, true, &mut rng_cdcl);

        assert_eq!(
            st_cdcl.found_feasible,
            !sols.is_empty(),
            "integer case {case}: CDCL feasibility disagreement (true sols={})",
            sols.len()
        );
        total_prop_clauses += st_cdcl.prop_clauses_learned;
        total_farkas_infeas += st_cdcl.farkas_lp_infeasible;
        total_farkas_err_none += st_cdcl.farkas_lp_err_none;
        total_farkas_clauses += st_cdcl.farkas_clauses_learned;
        total_farkas_global += st_cdcl.farkas_global_infeas;
        total_farkas_aborted += st_cdcl.farkas_aborted;
        total_global_bounds += st_cdcl.global_bounds_learned;
    }

    // 3) 40 random mixed binary + integer + continuous MILPs!
    for case in 0..40 {
        let n_bin = 3;
        let n_int = 1 + (case % 2);
        let n_cont = 2;
        let m = 6 + (case % 5);
        let mip = generate_random_milp(&mut rng, n_bin, n_int, n_cont, m);
        let sols = brute_force_feasible_solutions(&mip);

        let mut rng_cdcl = Xoshiro256PlusPlus::seed_from_u64(30_000 + case as u64);
        let st_cdcl = run_soundness_search(&mip, &sols, true, true, &mut rng_cdcl);

        assert_eq!(
            st_cdcl.found_feasible,
            !sols.is_empty(),
            "mixed continuous case {case}: CDCL feasibility disagreement (true sols={})",
            sols.len()
        );
        total_prop_clauses += st_cdcl.prop_clauses_learned;
        total_farkas_infeas += st_cdcl.farkas_lp_infeasible;
        total_farkas_err_none += st_cdcl.farkas_lp_err_none;
        total_farkas_clauses += st_cdcl.farkas_clauses_learned;
        total_farkas_global += st_cdcl.farkas_global_infeas;
        total_farkas_aborted += st_cdcl.farkas_aborted;
        total_global_bounds += st_cdcl.global_bounds_learned;
    }

    // 4) 120 coupled multi-row MILPs with continuous linking variables where single-row
    //    propagation sees zero conflict, forcing genuine multi-row Farkas dual rays!
    for case in 0..120 {
        let mip = generate_coupled_farkas_milp(&mut rng, 8, 2, 5 + (case % 3));
        let sols = brute_force_feasible_solutions(&mip);

        let mut rng_cdcl = Xoshiro256PlusPlus::seed_from_u64(40_000 + case as u64);
        let mut rng_plain = Xoshiro256PlusPlus::seed_from_u64(40_000 + case as u64);

        let st_cdcl = run_soundness_search(&mip, &sols, true, true, &mut rng_cdcl);
        let st_plain = run_soundness_search(&mip, &sols, false, true, &mut rng_plain);

        assert_eq!(
            st_cdcl.found_feasible,
            !sols.is_empty(),
            "coupled Farkas case {case}: CDCL feasibility disagreement (true sols={})",
            sols.len()
        );
        total_prop_clauses += st_cdcl.prop_clauses_learned;
        total_farkas_infeas += st_cdcl.farkas_lp_infeasible;
        total_farkas_err_none += st_cdcl.farkas_lp_err_none;
        total_farkas_clauses += st_cdcl.farkas_clauses_learned;
        total_farkas_global += st_cdcl.farkas_global_infeas;
        total_farkas_aborted += st_cdcl.farkas_aborted;
        total_global_bounds += st_cdcl.global_bounds_learned;
        total_nodes_learned += st_cdcl.nodes;
        total_nodes_plain += st_plain.nodes;
    }

    eprintln!(
        "270 random MILPs: prop_clauses={total_prop_clauses}, farkas_infeas={total_farkas_infeas}, farkas_err_none={total_farkas_err_none}, farkas_clauses={total_farkas_clauses}, farkas_global={total_farkas_global}, farkas_aborted={total_farkas_aborted}, global_bounds={total_global_bounds}, nodes_cdcl={total_nodes_learned}, nodes_plain={total_nodes_plain}"
    );
    assert!(
        total_prop_clauses >= 100,
        "expected >= 100 propagation conflict clauses learned, got {total_prop_clauses}"
    );
    assert!(
        total_farkas_clauses + total_farkas_global >= 100,
        "expected >= 100 Farkas dual-ray conflicts verified, got {} clauses + {} global",
        total_farkas_clauses,
        total_farkas_global
    );
    assert!(
        total_farkas_clauses >= 50,
        "expected >= 50 Farkas dual-ray conflict clauses learned, got {total_farkas_clauses}"
    );
    assert!(
        total_nodes_learned < total_nodes_plain,
        "expected CDCL conflict learning to strictly prune nodes ({total_nodes_learned} vs {total_nodes_plain})"
    );
}

/// Generates a MILP with `n_bin` binary variables and `n_link` wide continuous linking
/// variables `y_k in [-10, 10]` paired in opposite-sign row pairs:
///   row 2p:   +a_p^T x + sum_k c_{p,k} y_k <= b_{2p}
///   row 2p+1: +d_p^T x - sum_k c_{p,k} y_k <= b_{2p+1}
/// Because `y_k in [-10, 10]`, single-row propagation cannot deduce infeasibility from
/// either row alone, while combining the pair cancels `y_k` via a genuine Farkas dual ray!
fn generate_coupled_farkas_milp(
    rng: &mut Xoshiro256PlusPlus,
    n_bin: usize,
    n_link: usize,
    n_pairs: usize,
) -> MipProblem {
    let n = n_bin + n_link;
    let m = 2 * n_pairs;
    let mut var_types = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    for _ in 0..n_bin {
        var_types.push(VarType::Binary);
        lower.push(0.0);
        upper.push(1.0);
    }
    for _ in 0..n_link {
        var_types.push(VarType::Continuous);
        lower.push(-10.0);
        upper.push(10.0);
    }

    let make_feasible = rng.next_f64() < 0.7;
    let mut ref_x = Vec::with_capacity(n);
    for _ in 0..n_bin {
        ref_x.push(rng.next_usize(2) as f64);
    }
    for _ in 0..n_link {
        ref_x.push(rng.gen_range_f64(-2.0, 2.0));
    }

    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);

    for p in 0..n_pairs {
        let r0 = (2 * p) as u32;
        let r1 = (2 * p + 1) as u32;
        let mut act0 = 0.0;
        let mut act1 = 0.0;

        for j in 0..n_bin {
            if rng.next_f64() < 0.55 {
                let c0 = (rng.next_usize(5) as i32 - 2) as f64;
                if c0 != 0.0 {
                    triplets.push(Triplet::new(r0, j as u32, c0));
                    act0 += c0 * ref_x[j];
                }
            }
            if rng.next_f64() < 0.55 {
                let c1 = (rng.next_usize(5) as i32 - 2) as f64;
                if c1 != 0.0 {
                    triplets.push(Triplet::new(r1, j as u32, c1));
                    act1 += c1 * ref_x[j];
                }
            }
        }
        // Opposite-sign coupling on linking continuous variables.
        let mut link_act = 0.0;
        for k in 0..n_link {
            let col = (n_bin + k) as u32;
            let ck = (rng.next_usize(2) as f64) + 1.0;
            triplets.push(Triplet::new(r0, col, ck));
            triplets.push(Triplet::new(r1, col, -ck));
            link_act += ck * ref_x[col as usize];
        }

        let slack = if make_feasible {
            (rng.next_usize(2)) as f64
        } else {
            -1.0
        };
        let b0 = (act0 + link_act + slack * 0.5).floor();
        let b1 = (act1 - link_act + slack * 0.5).floor();

        // Mix <= and >= (negating row 1 occasionally) to test both orientations.
        row_sense.push(RowSense::Le);
        rhs.push(b0);
        range_val.push(0.0);

        if p % 2 == 0 {
            row_sense.push(RowSense::Le);
            rhs.push(b1);
            range_val.push(0.0);
        } else {
            // Flip row r1 into Ge by negating all its triplets and RHS.
            for t in &mut triplets {
                if t.row == r1 {
                    t.value = -t.value;
                }
            }
            row_sense.push(RowSense::Ge);
            rhs.push(-b1);
            range_val.push(0.0);
        }
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let lp = LpProblem {
        name: "coupled_farkas".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; n],
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    MipProblem::new(lp, var_types).unwrap()
}

#[test]
fn cdcl_learn_and_backjump_full_loop_soundness_on_120_random_milps() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_7777);
    let mut learned_total = 0u64;
    let mut backjumps_total = 0u64;

    for case in 0..120 {
        let mip = if case < 50 {
            generate_random_milp(&mut rng, 8, 0, 0, 7 + (case % 5))
        } else if case < 80 {
            generate_random_milp(&mut rng, 2, 3, 0, 6 + (case % 4))
        } else {
            generate_coupled_farkas_milp(&mut rng, 8, 2, 5)
        };
        let sols = brute_force_feasible_solutions(&mip);

        // Full non-chronological CDCL loop using `ConflictEngine::learn_and_backjump`.
        let mut engine = ConflictEngine::from_mip(
            &mip,
            ConflictConfig::default(),
            ClauseStoreConfig {
                max_learned_clauses: 32, // exercise reduce_db frequently!
                ..ClauseStoreConfig::default()
            },
        );
        engine.propagator.mark_all_rows_dirty();

        let mut cdcl_feasible = None;
        for _step in 0..2_000 {
            match engine.propagate() {
                Ok(()) => {
                    // Also check LP relaxation for Farkas conflicts!
                    if let Err(Some(ray)) = test_lp_feasibility_and_farkas(
                        &engine.propagator.csr,
                        &engine.propagator.row_lhs,
                        &engine.propagator.row_rhs,
                        engine.trail.lower(),
                        engine.trail.upper(),
                    ) {
                        let res = engine.analyze_farkas_conflict(&ray, true);
                        assert_outcome_sound(&res.outcome, &mip.var_types, &sols, "cdcl-farkas");
                        if matches!(res.outcome, ConflictOutcome::Aborted) {
                            // Borderline LP infeasibility below `farkas_tol`: safely fall back
                            // to branching on remaining integers instead of learning a noisy clause.
                        } else {
                            if matches!(
                                res.outcome,
                                ConflictOutcome::LearnedClause { .. }
                                    | ConflictOutcome::GlobalBound(_)
                            ) {
                                learned_total += 1;
                                backjumps_total += 1;
                            }
                            if engine.learn_and_backjump(&res).is_err() {
                                cdcl_feasible = Some(false);
                                break;
                            }
                            continue;
                        }
                    }

                    // Branch on highest-VSIDS unfixed integral variable.
                    let next_var = (0..mip.n_cols())
                        .filter(|&j| {
                            mip.var_types[j].is_integral()
                                && engine.trail.upper()[j] - engine.trail.lower()[j] > 0.5
                        })
                        .max_by(|&a, &b| {
                            engine
                                .vsids
                                .score(a)
                                .total_cmp(&engine.vsids.score(b))
                                .then_with(|| b.cmp(&a))
                        });

                    let Some(v) = next_var else {
                        // All integral vars fixed: re-verify exact LP feasibility!
                        if test_lp_feasibility_and_farkas(
                            &engine.propagator.csr,
                            &engine.propagator.row_lhs,
                            &engine.propagator.row_rhs,
                            engine.trail.lower(),
                            engine.trail.upper(),
                        )
                        .is_ok()
                        {
                            cdcl_feasible = Some(true);
                            break;
                        }
                        // Rare leaf with borderline LP infeasibility: learn decision-only no-good.
                        let mut nogood = Vec::new();
                        for e in engine.trail.entries() {
                            if e.reason == Reason::Decision && e.level > 0 {
                                let vt = mip.var_types[e.var as usize];
                                nogood.push(e.lit().negate(vt));
                            }
                        }
                        if nogood.is_empty() {
                            cdcl_feasible = Some(false);
                            break;
                        }
                        let max_lvl = engine.trail.decision_level();
                        let bj = max_lvl.saturating_sub(1);
                        nogood.reverse();
                        let fallback = crate::analysis::ConflictAnalysisResult {
                            outcome: if nogood.len() == 1 {
                                ConflictOutcome::GlobalBound(nogood[0])
                            } else {
                                ConflictOutcome::LearnedClause {
                                    lits: nogood,
                                    backjump_level: bj,
                                    lbd: max_lvl,
                                    is_global: true,
                                }
                            },
                            bumped_vars: vec![],
                            resolution_steps: 0,
                            active_level: max_lvl,
                        };
                        if engine.learn_and_backjump(&fallback).is_err() {
                            cdcl_feasible = Some(false);
                            break;
                        }
                        continue;
                    };

                    let lo = engine.trail.lower()[v];
                    let hi = engine.trail.upper()[v];
                    let mid = ((lo + hi) * 0.5).floor();
                    assert!(matches!(
                        engine.trail.push_decision(BoundLit::upper(v as u32, mid)),
                        TightenStatus::Tightened { .. }
                    ));
                }
                Err(conflict) => {
                    let res = engine.analyze_propagation_conflict(conflict);
                    assert_outcome_sound(&res.outcome, &mip.var_types, &sols, "cdcl-prop");
                    if matches!(
                        res.outcome,
                        ConflictOutcome::LearnedClause { .. } | ConflictOutcome::GlobalBound(_)
                    ) {
                        learned_total += 1;
                        backjumps_total += 1;
                    }
                    if engine.learn_and_backjump(&res).is_err() {
                        cdcl_feasible = Some(false);
                        break;
                    }
                }
            }
        }

        assert_eq!(
            cdcl_feasible,
            Some(!sols.is_empty()),
            "CDCL backjump loop mismatch on case {case} (true sols={})",
            sols.len()
        );
    }

    assert!(learned_total >= 40, "expected >= 40 learned conflicts, got {learned_total}");
    assert!(backjumps_total >= 40);
}

#[test]
fn continuous_variable_1uip_and_farkas_unbounded_global_bounds() {
    // x0, x1, x2 binary in [0, 1], y continuous in (-inf, +inf).
    // Row 0:  y + 2*x0 <= 5.0                  (x0=1 => y <= 3.0)
    // Row 1: -y + 2*x1 + 2*x2 <= -1.0          (x1=1, x2=1 => y >= 5.0!)
    // Sum Row 0 + Row 1 = 2*x0 + 2*x1 + 2*x2 <= 4.0 => x0 + x1 + x2 <= 2!
    // Notice y has INFINITE global bounds (-inf, +inf)!
    // 1) Decide x0 = 1 (L1) -> Row 0 forces y <= 3.0 (Row 1: -3 + 2*x1 + 2*x2 <= -1 => x1+x2<=1, no single var forced!)
    // 2) Decide x1 = 1 (L2) -> Row 1 forces x2 <= 0! Wait: let's add x3 so neither is forced until L3,
    //    or check that at L1 (x0=1) -> y<=3.0; at L2 (x1=1) -> Row 1 forces x2<=0; and if x2=1 was decided at L1:
    //    L1: x2 = 1 (Row 1 still has y unbounded above -> zero propagation!)
    //    L2: x0 = 1 -> Row 0 forces y <= 3.0; Row 1: -3 + 2*x1 + 2 <= -1 => x1 <= 0!
    //    Now make Row 1: -y + 2*x1 + 2*x2 <= -0.5 -> if x0=1, x1=1, x2=1: -3 + 4 = 1 > -0.5 -> wipeout!
    //    Even simpler:
    //    Row 0:  y + 2*x0 <= 5.0
    //    Row 1: -y + 2*x1 + 2*x2 <= -0.5   (if x0=1: y<=3; if x2=1: -y + 2*x1 <= -2.5 => x1 <= 0.25 => x1=0)
    //    Row 2:  x1 + x3 >= 1              (with x3=0 at L1 -> forces x1=1!)
    //    Let's trace:
    //      L1: decide x3 = 0 -> Row 2 forces x1 = 1! (y still unbounded -> no row 0/1 prop)
    //      L2: decide x2 = 1 -> Row 1 forces y >= 4.5! (still no conflict with Row 0 since x0 in [0,1] allows y <= 5)
    //      L3: decide x0 = 1 -> Row 0 forces y <= 3.0 -> DomainWipeout on continuous y (4.5 > 3.0)!
    //    1-UIP resolves y <= 3.0 (Row 0, L3) and y >= 4.5 (Row 1, L2) -> learns (x0 <= 0 OR x2 <= 0 OR x1 <= 0)!
    let csc = CscMatrix::from_triplets(
        3,
        5,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 4, 1.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, 2.0),
            Triplet::new(1, 4, -1.0),
            Triplet::new(2, 1, 1.0),
            Triplet::new(2, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "cont_inf_1uip".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 5],
        lower: vec![0.0, 0.0, 0.0, 0.0, f64::NEG_INFINITY],
        upper: vec![1.0, 1.0, 1.0, 1.0, f64::INFINITY],
        row_sense: vec![RowSense::Le, RowSense::Le, RowSense::Ge],
        rhs: vec![5.0, -0.5, 1.0],
        range_val: vec![0.0; 3],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());

    // L1: x3 = 0 -> forces x1 = 1
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_zero(3)),
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert_eq!(engine.trail.lower()[1], 1.0);

    // L2: x2 = 1 -> Row 1 forces y >= 4.5 (x0 still in [0,1] so Row 0 allows y <= 5 -> forces x0 <= 0!)
    // Actually Row 0 with y >= 4.5 gives 2*x0 <= 0.5 => x0 <= 0!
    // So let's push x0 = 1 FIRST at L2 (forces y <= 3.0), then x2 = 1 at L3?
    // Wait: at L1 x1 = 1. If at L2 x0 = 1 -> y <= 3.0 -> Row 1 gives -3 + 2 + 2*x2 <= -0.5 => 2*x2 <= 0.5 => x2 <= 0!
    // That means Row 1 ALREADY sees the conflict at L2 if x0=1!
    // Let's verify THAT propagation conflict by pushing x2=1 AND x0=1 at L2 via a 3rd row x0 >= x2!
    // Even cleaner: test continuous wipeout directly by setting x2=1 at L2 -> forces x0<=0 ->
    // conflict happens if we had Row 3: x0 + x4_bin >= 1 with x4_bin=0!
    // Wait: here at L2 x2=1 forces y >= 4.5 AND x0 <= 0. That's already super clean!
    // Let's also check direct continuous wipeout when `x0=1` is pushed without prior prop:
    engine.trail.backtrack(0);
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_zero(3)), // L1: x3=0 -> x1=1
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_one(2)), // L2: x2=1 -> y>=4.5 -> x0<=0
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert!((engine.trail.lower()[4] - 4.5).abs() < 1e-6);
    assert_eq!(engine.trail.upper()[0], 0.0);

    // Now test `Row 3` conflict or Farkas ray y = [1.0, 1.0, 0.0] with infinite global bounds on y!
    // Row 0 + Row 1: 2*x0 + 2*x1 + 2*x2 <= 4.5 => with x0=x1=x2=1, min_act = 6.0 > 4.5!
    // Because y cancels out in y^T A (d[4] == 0.0), Farkas must learn (x0<=0 OR x1<=0 OR x2<=0)!
    let farkas = engine.analyzer.explain_farkas_ray(
        &[1.0, 1.0, 0.0],
        &engine.propagator.csr,
        &engine.propagator.row_lhs,
        &engine.propagator.row_rhs,
        &[1.0, 1.0, 1.0, 0.0, f64::NEG_INFINITY],
        &[1.0, 1.0, 1.0, 1.0, f64::INFINITY],
        &[0.0, 0.0, 0.0, 0.0, f64::NEG_INFINITY],
        &[1.0, 1.0, 1.0, 1.0, f64::INFINITY],
        &mip.var_types,
        true,
    );
    match &farkas {
        FarkasExplanation::ConflictClause { lits, is_global } => {
            assert!(*is_global);
            assert_eq!(lits.len(), 3);
            assert!(lits.contains(&BoundLit::bin_zero(0)));
            assert!(lits.contains(&BoundLit::bin_zero(1)));
            assert!(lits.contains(&BoundLit::bin_zero(2)));
            // Must convert cleanly to Cut: x0 + x1 + x2 <= 2!
            let cut = farkas.to_cut(&mip.var_types).expect("binary Farkas clause must yield Cut");
            assert!(cut.violation(&[1.0, 1.0, 0.0, 0.0, 3.0]) <= 1e-9);
            assert!(cut.violation(&[1.0, 1.0, 1.0, 0.0, 4.0]) > 0.5);
        }
        other => panic!("expected Farkas ConflictClause, got {other:?}"),
    }

    // And test 1-UIP propagation conflict through continuous y with infinite global bounds:
    // Add a conflict on x0=1 (L2: x2=1 forced y>=4.5 -> forced x0<=0; if x0=1 was already decided at L1!):
    engine.trail.backtrack(0);
    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_one(0)), // L1: x0=1 -> y<=3.0
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert!((engine.trail.upper()[4] - 3.0).abs() < 1e-6);

    assert!(matches!(
        engine.trail.push_decision(BoundLit::bin_zero(3)), // L2: x3=0 -> x1=1 -> Row 1 forces x2<=0
        TightenStatus::Tightened { .. }
    ));
    assert!(engine.propagate().is_ok());
    assert_eq!(engine.trail.upper()[2], 0.0);

    // Direct 1-UIP test: push x2=1 at L2 via a 4th row (x2 >= 1 - x3):
    // Better: resolve DomainWipeout on x2 directly using `analyze_propagation_conflict`!
    let res = engine.analyze_propagation_conflict(PropagationConflict::DomainWipeout {
        var: 0,
        attempted: BoundLit::bin_zero(0),
        reason: Reason::RowPropagation(0),
    });
    // Wait: at L2, x2<=0 was forced, NOT x0<=0. Test exact wipeout where x2=1 is decided at L2
    // when x3=0 is ALSO at L1 (and Row 0 + Row 1 trigger wipeout on continuous y when x2=1):
    let _ = res;
    let csc2 = CscMatrix::from_triplets(
        2,
        4,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 3, 1.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, 2.0),
            Triplet::new(1, 3, -1.0),
        ],
    )
    .unwrap();
    let lp2 = LpProblem {
        name: "cont_wipeout_direct".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![0.0, 0.0, 0.0, f64::NEG_INFINITY],
        upper: vec![1.0, 1.0, 1.0, f64::INFINITY],
        row_sense: vec![RowSense::Le, RowSense::Le],
        rhs: vec![5.0, -0.5],
        range_val: vec![0.0; 2],
        csc: csc2,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(
        lp2,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let mut eng2 =
        ConflictEngine::from_mip(&mip2, ConflictConfig::default(), ClauseStoreConfig::default());
    // L1: x1=1, L2: x2=1 (forces y>=4.5 and x0<=0? Wait: check with x0=1 at L1, x1=1 at L2 -> forces x2<=0,
    // instead simulate simultaneous decision x0=1 (L1) -> y<=3.0, then x1=1 (L2) and Row 1 forces x2<=0;
    // then add clause (x2 >= 1 OR x1 <= 0) so at L2 x1=1 forces BOTH x2>=1 (clause) AND x2<=0 (Row 1 via y<=3.0)!):
    eng2.clauses.add_clause(
        vec![BoundLit::bin_one(2), BoundLit::bin_zero(1)],
        2,
        true,
        &mip2.var_types,
    );
    assert!(matches!(
        eng2.trail.push_decision(BoundLit::bin_one(0)), // L1: x0=1 -> y<=3.0
        TightenStatus::Tightened { .. }
    ));
    assert!(eng2.propagate().is_ok());
    assert!(matches!(
        eng2.trail.push_decision(BoundLit::bin_one(1)), // L2: x1=1 -> clause forces x2=1 -> Row 1 forces y>=4.5 -> wipeout on continuous y!
        TightenStatus::Tightened { .. }
    ));
    let conflict = eng2.propagate().expect_err("expected wipeout on continuous y");
    let res2 = eng2.analyze_propagation_conflict(conflict);
    match &res2.outcome {
        ConflictOutcome::LearnedClause {
            lits,
            backjump_level,
            is_global,
            ..
        } => {
            // 1-UIP stops at L2 (`x1 = 1`) and retains the L1 continuous bound `y <= 3.0`,
            // learning the stronger mixed clause `(x1 <= 0 OR y > 3.0)`!
            assert!(*is_global);
            assert_eq!(*backjump_level, 1);
            assert_eq!(lits.len(), 2);
            assert_eq!(lits[0], BoundLit::bin_zero(1));
            assert_eq!(lits[1].var, 3);
            assert!(lits[1].is_lower);
            assert!((lits[1].bound - 3.0).abs() < 1e-6);
            // Verify soundness on feasible points:
            let cl = Clause::new(lits.clone(), 2, true, 2);
            assert!(cl.is_satisfied_by_point(&[1.0, 0.0, 0.0, 3.0], &mip2.var_types, 1e-6));
            assert!(cl.is_satisfied_by_point(&[0.0, 1.0, 1.0, 4.5], &mip2.var_types, 1e-6));
            // Verify backjump immediately asserts `x1 <= 0` at L1!
            assert!(eng2.learn_and_backjump(&res2).is_ok());
            assert_eq!(eng2.trail.decision_level(), 1);
            assert_eq!(eng2.trail.upper()[1], 0.0);
        }
        other => panic!("expected 2-lit LearnedClause (x1<=0 OR y>3), got {other:?}"),
    }
}

#[test]
fn cdcl_non_chronological_backjump_prunes_pigeonhole_infeasible_tree() {
    // Pigeonhole-style infeasible binary MILP (4 pigeons, 3 holes: 12 binary vars)
    // where pure chronological branching explores many nodes, while CDCL backjumping
    // learns conflict clauses and proves global infeasibility quickly!
    // Variables x_{p,h} = p * 3 + h for p in 0..4, h in 0..3.
    // Rows 0..4: sum_h x_{p,h} >= 1 (each pigeon in >= 1 hole)
    // Rows 4..7: sum_p x_{p,h} <= 1 (each hole holds <= 1 pigeon)
    let n = 12;
    let m = 7;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();
    for p in 0..4u32 {
        for h in 0..3u32 {
            triplets.push(Triplet::new(p, p * 3 + h, 1.0));
        }
        row_sense.push(RowSense::Ge);
        rhs.push(1.0);
    }
    for h in 0..3u32 {
        for p in 0..4u32 {
            triplets.push(Triplet::new(4 + h, p * 3 + h, 1.0));
        }
        row_sense.push(RowSense::Le);
        rhs.push(1.0);
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let lp = LpProblem {
        name: "php_4_3".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; n],
        lower: vec![0.0; n],
        upper: vec![1.0; n],
        row_sense,
        rhs,
        range_val: vec![0.0; m],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; n]).unwrap();

    // True CDCL loop using learn_and_backjump!
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());
    engine.propagator.mark_all_rows_dirty();

    let mut conflicts = 0u64;
    let mut proved_unsat = false;
    for _ in 0..500 {
        match engine.propagate() {
            Ok(()) => {
                // Pick highest-VSIDS unfixed variable.
                let next_var = (0..n)
                    .filter(|&j| engine.trail.upper()[j] - engine.trail.lower()[j] > 0.5)
                    .max_by(|&a, &b| {
                        engine
                            .vsids
                            .score(a)
                            .total_cmp(&engine.vsids.score(b))
                            .then_with(|| b.cmp(&a))
                    });
                let Some(v) = next_var else {
                    panic!("PHP(4,3) cannot have a feasible assignment!");
                };
                assert!(matches!(
                    engine.trail.push_decision(BoundLit::bin_one(v as u32)),
                    TightenStatus::Tightened { .. }
                ));
            }
            Err(conflict) => {
                conflicts += 1;
                let res = engine.analyze_propagation_conflict(conflict);
                if engine.learn_and_backjump(&res).is_err() {
                    proved_unsat = true;
                    break;
                }
            }
        }
    }
    assert!(proved_unsat, "CDCL loop must prove PHP(4,3) globally infeasible");
    assert!(
        conflicts <= 50,
        "CDCL with 1-UIP + VSIDS should prove PHP(4,3) quickly, took {conflicts} conflicts"
    );
}

// ---------------------------------------------------------------------------
// 6. Adversarial Regression Tests (Verif Pod E Soundness Traps #1-#4)
// ---------------------------------------------------------------------------

#[test]
fn regression_farkas_cancellation_to_zero_never_emits_invalid_global_bound() {
    // Verif Bug #1 repro:
    //   Row 0:  1e16 * s - 1e16 * t <= 0
    //   Row 1:  x0 - 0.5 * s        <= 0
    //   Row 2: -1e16 * s + 1e16 * t <= 0
    // Point (x0 = 1, s = 10, t = 10) is 100% EXACTLY FEASIBLE!
    // Naive summation gives (1e16 - 0.5) - 1e16 == 0.0 for s, falsely emitting GlobalBound(x0 <= 0).
    let csc = CscMatrix::from_triplets(
        3,
        3,
        &[
            Triplet::new(0, 1, 1e16),
            Triplet::new(0, 2, -1e16),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, -0.5),
            Triplet::new(2, 1, -1e16),
            Triplet::new(2, 2, 1e16),
        ],
    )
    .unwrap();
    let csr = csc.to_csr();
    let row_lhs = vec![f64::NEG_INFINITY; 3];
    let row_rhs = vec![0.0; 3];
    let var_types = vec![VarType::Binary, VarType::Continuous, VarType::Continuous];
    let mut analyzer = ConflictAnalyzer::new(3, ConflictConfig::default());

    let exp = analyzer.explain_farkas_ray(
        &[1.0, 1.0, 1.0],
        &csr,
        &row_lhs,
        &row_rhs,
        &[1.0, 0.0, 0.0],
        &[1.0, 10.0, 10.0],
        &[0.0, 0.0, 0.0],
        &[1.0, 10.0, 10.0],
        &var_types,
        true,
    );
    assert_eq!(
        exp,
        FarkasExplanation::InvalidRay,
        "catastrophic cancellation in Farkas ray must be rejected, never cut off (1, 10, 10)"
    );

    // Even stronger 3-way cancellation trap (swallows -0.5 even beyond single double-double):
    //   Row 0:  1e34 * s <= 0
    //   Row 1:  1e17 * s <= 0
    //   Row 2:  x0 - 0.5 * s <= 0
    //   Row 3: -1e34 * s <= 0
    //   Row 4: -1e17 * s <= 0
    // Point (x0 = 1, s = 10) is feasible for all 5 rows? Row 0+3 sum is 0, wait: make Row 0+3 use s-t!
    let csc3 = CscMatrix::from_triplets(
        5,
        3,
        &[
            Triplet::new(0, 1, 1e34),
            Triplet::new(0, 2, -1e34),
            Triplet::new(1, 1, 1e17),
            Triplet::new(1, 2, -1e17),
            Triplet::new(2, 0, 1.0),
            Triplet::new(2, 1, -0.5),
            Triplet::new(3, 1, -1e34),
            Triplet::new(3, 2, 1e34),
            Triplet::new(4, 1, -1e17),
            Triplet::new(4, 2, 1e17),
        ],
    )
    .unwrap();
    let csr3 = csc3.to_csr();
    let exp3 = analyzer.explain_farkas_ray(
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        &csr3,
        &[f64::NEG_INFINITY; 5],
        &[0.0; 5],
        &[1.0, 0.0, 0.0],
        &[1.0, 10.0, 10.0],
        &[0.0, 0.0, 0.0],
        &[1.0, 10.0, 10.0],
        &var_types,
        true,
    );
    assert_eq!(exp3, FarkasExplanation::InvalidRay);

    // Also test relaxation from small b_loc=0 to huge b_glob=-1e12 with huge col_abs:
    //   Row 0: x0 + 1e8 * s <= 0
    //   Row 1: -(1e8 - 1e-7) * s <= 0  (so dj[s] = +1e-7 > 0, col_abs = 2e8)
    // At local bounds x0 in [1,1], s in [0, 0]: min_act = 1.0 > 0.0.
    // Dropping s to b_glob = -1e12 would make dj * b_glob = -1e5 and col_abs error = 2e7,
    // so s MUST NOT be dropped (cannot emit GlobalBound(x0 <= 0)).
    let csc_rel = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1e8),
            Triplet::new(1, 1, -(1e8 - 1e-7)),
        ],
    )
    .unwrap();
    let csr_rel = csc_rel.to_csr();
    let vt2 = vec![VarType::Binary, VarType::Continuous];
    let mut an2 = ConflictAnalyzer::new(2, ConflictConfig::default());
    let exp_rel = an2.explain_farkas_ray(
        &[1.0, 1.0],
        &csr_rel,
        &[f64::NEG_INFINITY; 2],
        &[0.0, 0.0],
        &[1.0, 0.0],
        &[1.0, 0.0],
        &[0.0, -1e12],
        &[1.0, 0.0],
        &vt2,
        true,
    );
    assert_ne!(
        exp_rel,
        FarkasExplanation::GlobalBound(BoundLit::bin_zero(0)),
        "must not drop s to b_glob=-1e12 when col_abs error / dj*b_glob invalidates drop"
    );

    // And test locally-zero [0, 0] variable with huge global range [-1e12, 1e12] and
    // 3-way inexact cancellation to dj == 0.0: must reject using global bounds!
    let exp_glob_cancel = analyzer.explain_farkas_ray(
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        &csr3,
        &[f64::NEG_INFINITY; 5],
        &[0.0; 5],
        &[1.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[0.0, -1e12, -1e12],
        &[1.0, 1e12, 1e12],
        &var_types,
        true,
    );
    assert_eq!(exp_glob_cancel, FarkasExplanation::InvalidRay);
}

#[test]
fn regression_farkas_unbounded_tiny_nonzero_coeff_rejected() {
    // Verif Bug #2 repro:
    //   x0 in [0, 1] Binary, s in [0, +inf) Cont, t in [0, +inf) Cont.
    //   Row 0: x0 + 100.0 * s - 100.0 * t <= 0
    //   Row 1: x0 - (100.0 + 5e-13) * s + 100.0 * t <= 0
    // Point (x0 = 1, s = 1e13, t = 1e13 + 0.02) is 100% EXACTLY FEASIBLE:
    //   Row 0: 1 + 1e15 - (1e15 + 2) = -1 <= 0
    //   Row 1: 1 - (1e15 + 5) + (1e15 + 2) = -2 <= 0
    // Ray y = [1, 1] gives dj[s] = -5e-13 != 0 on upper[s] = +inf; MUST return InvalidRay!
    let csc = CscMatrix::from_triplets(
        2,
        3,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 100.0),
            Triplet::new(0, 2, -100.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, -(100.0 + 5e-13)),
            Triplet::new(1, 2, 100.0),
        ],
    )
    .unwrap();
    let csr = csc.to_csr();
    let var_types = vec![VarType::Binary, VarType::Continuous, VarType::Continuous];
    let mut analyzer = ConflictAnalyzer::new(3, ConflictConfig::default());

    let exp = analyzer.explain_farkas_ray(
        &[1.0, 1.0],
        &csr,
        &[f64::NEG_INFINITY, f64::NEG_INFINITY],
        &[0.0, 0.0],
        &[1.0, 0.0, 0.0],
        &[1.0, f64::INFINITY, f64::INFINITY],
        &[0.0, 0.0, 0.0],
        &[1.0, f64::INFINITY, f64::INFINITY],
        &var_types,
        true,
    );
    assert_eq!(
        exp,
        FarkasExplanation::InvalidRay,
        "nonzero dj on unbounded variable must NEVER be dropped"
    );
}

#[test]
fn regression_continuous_trail_tighten_never_inverts_bounds() {
    // Verif Bug #3 repro:
    // Continuous var in [0.0, 1.0], feas_tol = 1e-7.
    // Tightening lower bound to 1.0 + 5e-8 (within feas_tol of upper 1.0) must clamp to 1.0,
    // NEVER writing lower = 1.0 + 5e-8 > upper = 1.0!
    let mut trail = Trail::new(
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Continuous, VarType::Continuous],
        1e-7,
        1e-6,
    );

    trail.new_decision_level();
    let st1 = trail.tighten(BoundLit::lower(0, 1.0 + 5e-8), Reason::RowPropagation(0));
    assert!(matches!(st1, TightenStatus::Tightened { .. }));
    assert!(
        trail.lower()[0] <= trail.upper()[0],
        "bounds inverted: [{}, {}]",
        trail.lower()[0],
        trail.upper()[0]
    );
    assert_eq!(trail.lower()[0], 1.0);
    assert_eq!(trail.upper()[0], 1.0);

    // Repeating the same tolerance-band tightening must be NoChange and stay non-inverted.
    let st2 = trail.tighten(BoundLit::lower(0, 1.0 + 5e-8), Reason::RowPropagation(0));
    assert_eq!(st2, TightenStatus::NoChange);
    assert_eq!(trail.lower()[0], 1.0);

    // Symmetrically for upper bound below lower within feas_tol:
    let st3 = trail.tighten(BoundLit::upper(1, -5e-8), Reason::RowPropagation(1));
    assert!(matches!(st3, TightenStatus::Tightened { .. }));
    assert!(trail.lower()[1] <= trail.upper()[1]);
    assert_eq!(trail.upper()[1], 0.0);

    // Clause literal on non-inverted [1.0, 1.0] can NEVER be simultaneously satisfied & falsified.
    let lit = BoundLit::upper(0, 1.0 + 2e-8);
    let sat = lit.is_satisfied_in_clause(trail.lower()[0], trail.upper()[0], VarType::Continuous, 1e-6);
    let fal = lit.is_falsified_in_clause(trail.lower()[0], trail.upper()[0], VarType::Continuous, 1e-6);
    assert!(!(sat && fal), "literal must never be both satisfied and falsified");

    // Also verify tighten_global at level 0 clamps cleanly without inverting.
    trail.backtrack(0);
    assert!(trail.tighten_global(BoundLit::lower(0, 1.0 + 5e-8)).is_ok());
    assert!(trail.lower()[0] <= trail.upper()[0]);
    assert!(trail.global_lower()[0] <= trail.global_upper()[0]);
}

#[test]
fn regression_local_unit_and_non_asserting_multi_decision_guarded() {
    // Verif Bug #4 repro:
    // (A) Local-only clause producing a single-literal conflict MUST return Aborted,
    //     never asserting a local bound at root level 0!
    let csc = CscMatrix::zeros(0, 2);
    let lp = LpProblem {
        name: "local_unit".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0, 0.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 1.0],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Binary]).unwrap();
    let mut engine =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());

    // Add two LOCAL clauses (is_global = false):
    //   C0: (x0 <= 0 OR x1 >= 1)
    //   C1: (x0 <= 0 OR x1 <= 0)
    // Decide x0 = 1 at L1 -> C0 propagates x1 = 1 -> C1 conflicts -> 1-UIP resolves to unit (x0 <= 0) with is_global = false!
    engine.clauses.add_clause(
        vec![BoundLit::bin_zero(0), BoundLit::bin_one(1)],
        2,
        false,
        &mip.var_types,
    );
    engine.clauses.add_clause(
        vec![BoundLit::bin_zero(0), BoundLit::bin_zero(1)],
        2,
        false,
        &mip.var_types,
    );
    engine.trail.push_decision(BoundLit::bin_one(0));
    let conflict = engine.propagate().expect_err("expected local clause conflict");
    let res = engine.analyze_propagation_conflict(conflict);
    assert_eq!(
        res.outcome,
        ConflictOutcome::Aborted,
        "local-only unit conflict must return Aborted rather than assert at level 0"
    );
    assert!(engine.learn_and_backjump(&res).is_ok());
    assert_eq!(engine.trail.global_upper()[0], 1.0, "root bound must remain untouched");

    // (B) Non-standard trail with TWO Reason::Decision entries at the same level L1:
    //     Both x0=1 and x1=1 are Decisions at L1, falsifying global clause (x0 <= 0 OR x1 <= 0).
    //     Because neither decision can be resolved, backjump_level == active_level == 1 ->
    //     must return Aborted instead of asserting non-asserting lits[0] at L1!
    let mut engine2 =
        ConflictEngine::from_mip(&mip, ConflictConfig::default(), ClauseStoreConfig::default());
    let cid = match engine2.clauses.add_clause(
        vec![BoundLit::bin_zero(0), BoundLit::bin_zero(1)],
        2,
        true,
        &mip.var_types,
    ) {
        AddClauseResult::Stored(id) => id,
        other => panic!("expected Stored, got {other:?}"),
    };
    engine2.trail.new_decision_level();
    engine2.trail.tighten(BoundLit::bin_one(0), Reason::Decision);
    engine2.trail.tighten(BoundLit::bin_one(1), Reason::Decision);
    let res2 = engine2.analyze_propagation_conflict(PropagationConflict::ClauseFalsified {
        clause_id: cid,
    });
    assert_eq!(
        res2.outcome,
        ConflictOutcome::Aborted,
        "multi-decision same-level conflict without unique 1-UIP must return Aborted"
    );
}
