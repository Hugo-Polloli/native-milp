use std::thread;

use nm_core::{
    CscMatrix, LpProblem, LpSolution, LpStatus, MipProblem, MipStatus, RowSense, Sense, Tolerances,
    Triplet, VarType, Xoshiro256PlusPlus,
};

use crate::test_oracle::{solve_small_lp, SmallBnbOracle};
use crate::*;

/// Helper: builds a 0-1 multi-dimensional knapsack / coupled binary MILP (Max sense) with optional
/// continuous slack/recourse variable and non-zero objective offset.
fn build_coupled_knapsack_milp() -> MipProblem {
    // 10 binary variables x_0..x_9 + 1 continuous variable y (x_10 in [0, 4]).
    // Maximize: 10 x0 + 9 x1 + 8 x2 + 7 x3 + 6 x4 + 11 x5 + 10 x6 + 9 x7 + 8 x8 + 7 x9 + 1.5 y - 5.0
    // Subject to:
    //   r0: 4 x0 + 4 x1 + 3 x2 + 3 x3 + 3 x4 <= 10           (cluster A capacity)
    //   r1: 5 x5 + 4 x6 + 4 x7 + 3 x8 + 3 x9 <= 11           (cluster B capacity)
    //   r2: 2 x0 + 2 x1 + 2 x5 + 2 x6 + y <= 7               (linking + continuous resource)
    //   r3: x2 + x3 + x7 + x8 >= 1                           (coverage requirement)
    //   r4: x0 + x1 + x2 + x5 + x6 + x7 in [2, 5] (Range row)
    let triplets = vec![
        // r0
        Triplet::new(0, 0, 4.0),
        Triplet::new(0, 1, 4.0),
        Triplet::new(0, 2, 3.0),
        Triplet::new(0, 3, 3.0),
        Triplet::new(0, 4, 3.0),
        // r1
        Triplet::new(1, 5, 5.0),
        Triplet::new(1, 6, 4.0),
        Triplet::new(1, 7, 4.0),
        Triplet::new(1, 8, 3.0),
        Triplet::new(1, 9, 3.0),
        // r2
        Triplet::new(2, 0, 2.0),
        Triplet::new(2, 1, 2.0),
        Triplet::new(2, 5, 2.0),
        Triplet::new(2, 6, 2.0),
        Triplet::new(2, 10, 1.0),
        // r3
        Triplet::new(3, 2, 1.0),
        Triplet::new(3, 3, 1.0),
        Triplet::new(3, 7, 1.0),
        Triplet::new(3, 8, 1.0),
        // r4 (Range [2, 5])
        Triplet::new(4, 0, 1.0),
        Triplet::new(4, 1, 1.0),
        Triplet::new(4, 2, 1.0),
        Triplet::new(4, 5, 1.0),
        Triplet::new(4, 6, 1.0),
        Triplet::new(4, 7, 1.0),
    ];
    let csc = CscMatrix::from_triplets(5, 11, &triplets).unwrap();
    let lp = LpProblem {
        name: "coupled_knapsack_milp".to_string(),
        sense: Sense::Max,
        obj_offset: -5.0,
        obj: vec![10.0, 9.0, 8.0, 7.0, 6.0, 11.0, 10.0, 9.0, 8.0, 7.0, 1.5],
        lower: vec![0.0; 11],
        upper: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 4.0],
        row_sense: vec![
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Ge,
            RowSense::Range,
        ],
        rhs: vec![10.0, 11.0, 7.0, 1.0, 2.0],
        range_val: vec![0.0, 0.0, 0.0, 0.0, 3.0],
        csc,
        csr: None,
        col_names: (0..11).map(|j| format!("x{j}")).collect(),
        row_names: (0..5).map(|i| format!("r{i}")).collect(),
    };
    let mut vt = vec![VarType::Binary; 10];
    vt.push(VarType::Continuous);
    MipProblem::new(lp, vt).unwrap()
}

/// Helper: builds a minimization facility-opening / assignment MILP with 3 separable blocks +
/// linking constraint, ideal for Crossover, Mutation LNS, and Local Branching.
fn build_min_block_milp() -> MipProblem {
    // 12 binary variables in 3 blocks of 4:
    // Block 0: x0..x3 (costs 12, 8, 5, 4), demand: 2 x0 + 2 x1 + 3 x2 + 3 x3 >= 5
    // Block 1: x4..x7 (costs 11, 7, 6, 3), demand: 2 x4 + 2 x5 + 3 x6 + 3 x7 >= 5
    // Block 2: x8..x11 (costs 10, 9, 4, 3), demand: 2 x8 + 2 x9 + 3 x10 + 3 x11 >= 5
    // Plus general integer variable z (x12 in [0, 5], cost 2.0) and continuous c (x13 in [0, 10], cost 0.5):
    // Linking row: x2 + x3 + x6 + x7 + x10 + x11 - z <= 4
    // Recourse row: x0 + x4 + x8 + c >= 1
    let triplets = vec![
        // Block 0 demand
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 2.0),
        Triplet::new(0, 2, 3.0),
        Triplet::new(0, 3, 3.0),
        // Block 1 demand
        Triplet::new(1, 4, 2.0),
        Triplet::new(1, 5, 2.0),
        Triplet::new(1, 6, 3.0),
        Triplet::new(1, 7, 3.0),
        // Block 2 demand
        Triplet::new(2, 8, 2.0),
        Triplet::new(2, 9, 2.0),
        Triplet::new(2, 10, 3.0),
        Triplet::new(2, 11, 3.0),
        // Linking row
        Triplet::new(3, 2, 1.0),
        Triplet::new(3, 3, 1.0),
        Triplet::new(3, 6, 1.0),
        Triplet::new(3, 7, 1.0),
        Triplet::new(3, 10, 1.0),
        Triplet::new(3, 11, 1.0),
        Triplet::new(3, 12, -1.0),
        // Recourse row
        Triplet::new(4, 0, 1.0),
        Triplet::new(4, 4, 1.0),
        Triplet::new(4, 8, 1.0),
        Triplet::new(4, 13, 1.0),
    ];
    let csc = CscMatrix::from_triplets(5, 14, &triplets).unwrap();
    let lp = LpProblem {
        name: "min_block_milp".to_string(),
        sense: Sense::Min,
        obj_offset: 3.5,
        obj: vec![
            12.0, 8.0, 5.0, 4.0, 11.0, 7.0, 6.0, 3.0, 10.0, 9.0, 4.0, 3.0, 2.0, 0.5,
        ],
        lower: vec![0.0; 14],
        upper: vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, 10.0,
        ],
        row_sense: vec![
            RowSense::Ge,
            RowSense::Ge,
            RowSense::Ge,
            RowSense::Le,
            RowSense::Ge,
        ],
        rhs: vec![5.0, 5.0, 5.0, 4.0, 1.0],
        range_val: vec![0.0; 5],
        csc,
        csr: None,
        col_names: (0..14).map(|j| format!("v{j}")).collect(),
        row_names: (0..5).map(|i| format!("c{i}")).collect(),
    };
    let mut vt = vec![VarType::Binary; 12];
    vt.push(VarType::Integer);
    vt.push(VarType::Continuous);
    MipProblem::new(lp, vt).unwrap()
}

#[test]
fn test_oracle_solves_min_and_max_milps_accurately() {
    let tol = Tolerances::default();
    let mut oracle = SmallBnbOracle::new();

    let max_mip = build_coupled_knapsack_milp();
    let limits = SubMipLimits {
        node_limit: 5_000,
        ..SubMipLimits::default()
    };
    let sol = oracle.solve_sub_mip(&max_mip, &limits).unwrap();
    assert_eq!(sol.status, MipStatus::Optimal);
    assert!(verify_mip_feasible(&max_mip, &sol.primal, &tol));
    assert!((sol.obj - max_mip.lp.eval_obj(&sol.primal)).abs() < 1e-9);

    let min_mip = build_min_block_milp();
    let sol2 = oracle.solve_sub_mip(&min_mip, &limits).unwrap();
    assert_eq!(sol2.status, MipStatus::Optimal);
    assert!(verify_mip_feasible(&min_mip, &sol2.primal, &tol));
    // Verify global optimum by checking a known feasible solution is >= optimal.
    let known = vec![
        0.0, 0.0, 1.0, 1.0, // block 0: 9
        0.0, 0.0, 1.0, 1.0, // block 1: 9
        0.0, 0.0, 1.0, 1.0, // block 2: 7
        2.0, // z = 2 (cost 4)
        1.0, // c = 1 (cost 0.5)
    ];
    assert!(verify_mip_feasible(&min_mip, &known, &tol));
    assert!(sol2.obj <= min_mip.lp.eval_obj(&known) + 1e-8);
}

#[test]
fn solution_pool_dedup_hamming_diversity_merge_and_thread_safety() {
    let mip = build_min_block_milp();
    let tol = Tolerances::default();

    let cfg = PoolConfig {
        max_size: 4,
        elite_count: 2,
        diversity_weight: 0.6,
        obj_tol: 1e-8,
    };
    let mut pool = SolutionPool::for_problem(&mip, cfg.clone());

    // Solution A (suboptimal): block0=[1,1,0,1] (2+2+3=7>=5), block1=[1,1,0,1], block2=[1,1,0,1], z=0, c=0
    let mut sol_a = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    assert_eq!(
        pool.insert_verified(&mip, sol_a.clone(), "init_a", &tol).unwrap(),
        InsertOutcome::NewIncumbent
    );

    // Same integer assignment with worse continuous variable c=2.0 -> Duplicate!
    sol_a[13] = 2.0;
    assert_eq!(
        pool.insert_verified(&mip, sol_a.clone(), "dup_worse", &tol).unwrap(),
        InsertOutcome::Duplicate
    );

    // Same integer assignment with better continuous variable (start from c=3 then improve to c=0):
    let mut sol_b = vec![0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0];
    assert_eq!(
        pool.insert_verified(&mip, sol_b.clone(), "init_b_worse_c", &tol).unwrap(),
        InsertOutcome::NewIncumbent
    );
    sol_b[13] = 1.0; // Strictly improves continuous variable for same integer fingerprint!
    assert_eq!(
        pool.insert_verified(&mip, sol_b.clone(), "init_b_better_c", &tol).unwrap(),
        InsertOutcome::NewIncumbent
    );
    assert_eq!(pool.len(), 2);

    // Verify Hamming distance between sol_a and sol_b:
    // ints 0..12: sol_a = [1,1,0,1, 1,1,0,1, 1,1,0,1, 0], sol_b = [0,1,1,0, 0,1,1,0, 0,1,1,0, 0]
    // Differ on 9 integer coordinates (0,2,3, 4,6,7, 8,10,11).
    assert_eq!(pool.hamming_distance(0, 1), 9);

    // Add more diverse feasible solutions to test top-K eviction and diverse subset selection.
    let sol_c = vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
    let sol_d = vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0];
    let sol_e = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 1.0];
    pool.insert_verified(&mip, sol_c.clone(), "c", &tol).unwrap();
    pool.insert_verified(&mip, sol_d.clone(), "d", &tol).unwrap();
    pool.insert_verified(&mip, sol_e.clone(), "e", &tol).unwrap();
    assert_eq!(pool.len(), 4); // Capped at max_size = 4.
    assert!((pool.best_obj().unwrap() - mip.lp.eval_obj(&sol_e)).abs() < 1e-9);

    // Diverse subset selection returns 3 distinct indices with best incumbent included.
    let subset = pool.select_diverse_subset(3, None);
    assert_eq!(subset.len(), 3);
    assert_eq!(subset[0], 0);

    // Pool merge determinism.
    let mut pool2 = SolutionPool::for_problem(&mip, cfg.clone());
    pool2.insert_verified(&mip, sol_c, "other_c", &tol).unwrap();
    let merged = pool2.merge(&pool);
    assert!(merged >= 3);
    assert!((pool2.best_obj().unwrap() - pool.best_obj().unwrap()).abs() < 1e-9);

    // Thread-safe SharedSolutionPool concurrent inserts.
    let shared = SharedSolutionPool::for_problem(&mip, cfg);
    let sols = vec![sol_a, sol_b, sol_d, sol_e];
    thread::scope(|s| {
        for (idx, sol) in sols.into_iter().enumerate() {
            let shared_ref = &shared;
            let mip_ref = &mip;
            s.spawn(move || {
                let _ = shared_ref.insert_verified(mip_ref, sol, format!("t{idx}"), &tol);
            });
        }
    });
    assert!(shared.len() >= 3);
    assert!(shared.best_obj().is_some());
}

#[test]
fn submip_builder_preserves_exact_objective_range_rows_and_unmapping() {
    let tol = Tolerances::default();
    let mut mip = build_coupled_knapsack_milp();
    // Flip r4 to negative range_val encoding of the exact same [2, 5] range: rhs = 5.0, range_val = -3.0.
    mip.lp.rhs[4] = 5.0;
    mip.lp.range_val[4] = -3.0;
    assert_eq!(mip.lp.row_bounds(4), (2.0, 5.0));

    // Fix x0=1, x1=0, x5=1, x9=0; leave all other binaries + continuous y free.
    let mut fixed = vec![None; mip.n_cols()];
    fixed[0] = Some(1.0);
    fixed[1] = Some(0.0);
    fixed[5] = Some(1.0);
    fixed[9] = Some(0.0);

    let built = match build_compressed_sub_mip(&mip, &fixed, &[], "test_sub", &tol) {
        SubMipBuildResult::Built(b) => b,
        other => panic!("expected Built sub-MIP, got {other:?}"),
    };
    assert_eq!(built.sub_mip.n_cols(), 11 - 4);
    assert_eq!(built.fixed_int_count, 4);
    assert_eq!(built.free_int_count, 6);

    let mut oracle = SmallBnbOracle::new();
    let sub_sol = oracle
        .solve_sub_mip(&built.sub_mip, &SubMipLimits::default())
        .unwrap();
    assert_eq!(sub_sol.status, MipStatus::Optimal);

    let orig_sol = built.unmap_and_verify(&mip, &sub_sol, &tol).unwrap();
    assert!(verify_mip_feasible(&mip, &orig_sol.primal, &tol));
    // Exact objective preservation across fixed-variable elimination & obj_offset shifting!
    assert!(
        (orig_sol.obj - sub_sol.obj).abs() < 1e-9,
        "orig_obj={} vs sub_obj={}",
        orig_sol.obj,
        sub_sol.obj
    );
    // Fixed columns must match exactly.
    assert_eq!(orig_sol.primal[0], 1.0);
    assert_eq!(orig_sol.primal[1], 0.0);
    assert_eq!(orig_sol.primal[5], 1.0);
    assert_eq!(orig_sol.primal[9], 0.0);
}

#[test]
fn rins_improves_suboptimal_incumbent_and_enforces_adaptive_fix_rates() {
    let tol = Tolerances::default();
    let mip = build_coupled_knapsack_milp();
    let lp_rel = solve_small_lp(&mip.lp, &mip.lp.lower, &mip.lp.upper, &tol);
    assert!(lp_rel.feasible);

    // Suboptimal feasible incumbent:
    // r0: x2=1, x3=1, x4=1 -> 9 <= 10; r1: x7=1, x8=1, x9=1 -> 10 <= 11
    // r2: 0 + y=4 <= 7; r3: x2+x3+x7+x8=4 >= 1; r4: x2+x7=2 in [2, 5].
    let incumbent = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 4.0];
    assert!(verify_mip_feasible(&mip, &incumbent, &tol));
    let inc_obj = mip.lp.eval_obj(&incumbent);

    let mut oracle = SmallBnbOracle::new();
    let cfg = RinsConfig {
        min_fix_rate: 0.30,
        max_fix_rate: 0.80,
        node_limit: 1_000,
        ..RinsConfig::default()
    };

    let outcome = run_rins(&mip, &incumbent, inc_obj, &lp_rel.primal, &cfg, &mut oracle);
    assert_eq!(outcome.status, LnsStatus::Improved);
    let improved = outcome.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &improved.primal, &tol));
    assert!(improved.obj > inc_obj + 1e-6);
    // Check adaptive fix rate bounds (10 free binaries -> 3..=8 fixed).
    assert!(outcome.fixed_int_count >= 3 && outcome.fixed_int_count <= 8);

    // Test adaptive clamping when 0% agree (lp_primal is exact opposite of incumbent):
    let opposite_lp: Vec<f64> = incumbent
        .iter()
        .enumerate()
        .map(|(j, &v)| if j < 10 { 1.0 - v } else { 0.0 })
        .collect();
    let (_, fixed_low, free_low) =
        select_rins_fixings(&mip, &incumbent, &opposite_lp, &cfg).unwrap();
    assert_eq!(fixed_low, 3); // Clamped UP to 30% of 10.
    assert_eq!(free_low, 7);

    // Test adaptive clamping when 100% agree (lp_primal == incumbent):
    let (_, fixed_high, free_high) =
        select_rins_fixings(&mip, &incumbent, &incumbent, &cfg).unwrap();
    assert_eq!(fixed_high, 8); // Clamped DOWN to 80% of 10.
    assert_eq!(free_high, 2);
}

#[test]
fn crossover_recombines_diverse_pool_solutions_to_improve_incumbent() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();
    let mut pool = SolutionPool::for_problem(&mip, PoolConfig::default());

    // Three suboptimal parents, each optimal in a DIFFERENT block while suboptimal in others:
    // Parent 1: Block 0 optimal [0,0,1,1] (cost 9), Block 1 bad [1,1,0,1] (22), Block 2 bad [1,1,0,1] (22), z=0, c=0
    let p1 = vec![0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    // Parent 2: Block 0 bad [1,1,0,1] (24), Block 1 optimal [0,0,1,1] (9), Block 2 bad [1,1,0,1] (22), z=0, c=0
    let p2 = vec![1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    // Parent 3: Block 0 bad [1,1,0,1] (24), Block 1 bad [1,1,0,1] (22), Block 2 optimal [0,0,1,1] (7), z=0, c=0
    let p3 = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];

    pool.insert_verified(&mip, p1, "p1", &tol).unwrap();
    pool.insert_verified(&mip, p2, "p2", &tol).unwrap();
    pool.insert_verified(&mip, p3, "p3", &tol).unwrap();
    let best_before = pool.best_obj().unwrap();

    let mut oracle = SmallBnbOracle::new();
    let cfg = CrossoverConfig {
        num_parents: 3,
        min_fix_rate: 0.20,
        max_fix_rate: 0.80,
        node_limit: 2_000,
        ..CrossoverConfig::default()
    };
    let outcome = run_crossover(&mip, &pool, &cfg, None, &mut oracle);
    assert_eq!(outcome.status, LnsStatus::Improved);
    let improved = outcome.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &improved.primal, &tol));
    assert!(
        improved.obj < best_before - 1.0,
        "expected strong crossover improvement: before={best_before}, after={}",
        improved.obj
    );
}

#[test]
fn dins_combines_soft_fixing_and_hamming_cut_to_improve_incumbent() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();
    let lp_rel = solve_small_lp(&mip.lp, &mip.lp.lower, &mip.lp.upper, &tol);
    assert!(lp_rel.feasible);

    // Suboptimal incumbent (all 3 blocks use expensive x0/x1, x4/x5, x8/x9).
    let inc = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    assert!(verify_mip_feasible(&mip, &inc, &tol));
    let inc_obj = mip.lp.eval_obj(&inc);

    let mut pool = SolutionPool::for_problem(&mip, PoolConfig::default());
    pool.insert_verified(&mip, inc.clone(), "inc", &tol).unwrap();

    let mut oracle = SmallBnbOracle::new();
    let cfg = DinsConfig {
        max_hard_fix_rate: 0.40,
        min_hard_fix_rate: 0.15,
        distance_radius: 4,
        min_distance_radius: 2,
        node_limit: 2_000,
        ..DinsConfig::default()
    };

    let outcome = run_dins(
        &mip,
        &inc,
        inc_obj,
        &lp_rel.primal,
        Some(&pool),
        &cfg,
        &mut oracle,
    );
    assert_eq!(outcome.status, LnsStatus::Improved);
    let improved = outcome.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &improved.primal, &tol));
    assert!(improved.obj < inc_obj - 1e-6);
    // The Hamming distance cut on unfixed binaries must be respected by the returned solution!
    let dist = binary_hamming_distance(&mip, &inc, &improved.primal, &tol);
    assert!(dist >= 1 && dist <= cfg.distance_radius, "dist={dist}");
    // Sub-MIP should have included the extra Hamming distance row.
    assert!(outcome.sub_mip_rows >= 1);
}

#[test]
fn local_branching_hamming_cut_exactness_and_adaptive_radius() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();

    // Incumbent: expensive block 0/1/2. Note flipping 1 binary in a block keeps infeasibility or
    // increases cost, while flipping 2+ binaries (e.g. x0=1->0, x1=1->0, x2=0->1 -> dist=3) improves!
    let inc = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    assert!(verify_mip_feasible(&mip, &inc, &tol));
    let inc_obj = mip.lp.eval_obj(&inc);

    // Verify algebraic exactness of Hamming cut `sum_{x*=1} (1 - x_j) + sum_{x*=0} x_j <= k`:
    let cut = build_binary_hamming_cut(&mip, &inc, None, 3, &tol).unwrap();
    assert_eq!(cut.cols.len(), 12);
    // Count of 1s in inc[0..12] is 9 -> rhs = 3 - 9 = -6.
    assert_eq!(cut.rhs, -6.0);
    // Activity at `inc` itself is -9 <= -6 (distance 0).
    let act_inc: f64 = cut
        .cols
        .iter()
        .zip(cut.coeffs.iter())
        .map(|(&j, &c)| c * inc[j])
        .sum();
    assert!((act_inc - (-9.0)).abs() < 1e-12);

    // Diversification cut `Delta(x, x*) >= k + 1`:
    let div_cut = build_binary_diversification_cut(&mip, &inc, None, 3, &tol).unwrap();
    assert_eq!(div_cut.sense, RowSense::Ge);
    assert_eq!(div_cut.rhs, -5.0);

    // Adaptive radius expansion test: start with radius=1 where improving move requires distance>=2.
    let mut oracle = SmallBnbOracle::new();
    let cfg = LocalBranchingConfig {
        min_radius: 1,
        initial_radius: 1,
        max_radius: 6,
        radius_step: 2,
        node_limit: 2_000,
        ..LocalBranchingConfig::default()
    };
    let mut state = LocalBranchingState::new(&cfg);

    // First call at k=1: flipping 1 binary can drop x0 or x1 (e.g., 2+3=5>=5! Wait: 2*0+2*1+3*1=5 IS feasible at dist=1!).
    // So test strict distance=1 improvement AND verify exact distance bound <= 1!
    let out1 = run_local_branching(&mip, &inc, inc_obj, &cfg, &mut state, &mut oracle);
    assert_eq!(out1.status, LnsStatus::Improved);
    let sol1 = out1.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &sol1.primal, &tol));
    assert_eq!(binary_hamming_distance(&mip, &inc, &sol1.primal, &tol), 1);
    assert!(sol1.obj < inc_obj - 1e-6);

    // Now test expansion on SubMipInfeasible and shrinking on NodeLimit via state.update:
    let mut state2 = LocalBranchingState::new(&LocalBranchingConfig {
        min_radius: 10,
        initial_radius: 20,
        max_radius: 30,
        radius_step: 5,
        ..LocalBranchingConfig::default()
    });
    assert_eq!(state2.radius, 20);
    let std_cfg = LocalBranchingConfig::default();
    state2.update(LnsStatus::NodeLimit, &std_cfg);
    assert_eq!(state2.radius, 15);
    state2.update(LnsStatus::NodeLimit, &std_cfg);
    assert_eq!(state2.radius, 10);
    state2.update(LnsStatus::SubMipInfeasible, &std_cfg);
    assert_eq!(state2.radius, 15);
    state2.update(LnsStatus::SubMipInfeasible, &std_cfg);
    assert_eq!(state2.radius, 20);
    state2.update(LnsStatus::SubMipInfeasible, &std_cfg);
    assert_eq!(state2.radius, 25);
    state2.update(LnsStatus::Improved, &std_cfg);
    assert_eq!(state2.radius, 20); // Resets to initial_radius on improvement.
}

#[test]
fn mutation_lns_cluster_and_random_improve_suboptimal_incumbent() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();
    let inc = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let inc_obj = mip.lp.eval_obj(&inc);

    // Fake LP reduced-cost / dual guidance highlighting block 0 and block 2.
    let mut lp_sol = LpSolution::empty(LpStatus::Optimal);
    lp_sol.primal = vec![0.0; mip.n_cols()];
    lp_sol.dual = vec![5.0, 0.5, 4.0, 1.0, 0.5];
    lp_sol.reduced_costs = vec![
        6.0, 4.0, 2.0, 1.0, 0.2, 0.1, 0.1, 0.1, 5.0, 3.0, 1.0, 1.0, 0.5, 0.1,
    ];

    let mut oracle = SmallBnbOracle::new();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);

    // Constraint-Cluster Mutation LNS:
    let cluster_cfg = MutationLnsConfig {
        strategy: MutationStrategy::ConstraintCluster,
        unfix_rate: 0.45,
        min_unfix: 4,
        max_unfix: 8,
        node_limit: 2_000,
        ..MutationLnsConfig::default()
    };
    let out_cluster = run_mutation_lns(
        &mip,
        &inc,
        inc_obj,
        Some(&lp_sol),
        &cluster_cfg,
        &mut rng,
        &mut oracle,
    );
    assert_eq!(out_cluster.status, LnsStatus::Improved);
    let sol_c = out_cluster.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &sol_c.primal, &tol));
    assert!(sol_c.obj < inc_obj - 1e-6);
    assert!(out_cluster.free_int_count >= 4 && out_cluster.free_int_count <= 8);

    // Random Mutation LNS:
    let rand_cfg = MutationLnsConfig {
        strategy: MutationStrategy::Random,
        unfix_rate: 0.50,
        min_unfix: 5,
        max_unfix: 8,
        node_limit: 2_000,
        ..MutationLnsConfig::default()
    };
    let out_rand = run_mutation_lns(
        &mip,
        &inc,
        inc_obj,
        None,
        &rand_cfg,
        &mut rng,
        &mut oracle,
    );
    assert_eq!(out_rand.status, LnsStatus::Improved);
    let sol_r = out_rand.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &sol_r.primal, &tol));
    assert!(sol_r.obj < inc_obj - 1e-6);
}

#[test]
fn adaptive_scheduler_favors_productive_arm_and_backs_off_when_stalled() {
    let mut sched = AdaptiveLnsScheduler::new(SchedulerConfig {
        ema_alpha: 0.4,
        exploration_weight: 0.2,
        initial_nodes_per_call: 200,
        min_nodes_per_call: 50,
        max_nodes_per_call: 1000,
        max_total_nodes: 0,
        arm_backoff_threshold: 2,
        max_cooldown_exp: 4,
        global_backoff_threshold: 5,
    });

    let arms = [LnsKind::Rins, LnsKind::Dins, LnsKind::LocalBranching];

    // Simulate 25 rounds where ONLY RINS finds big improvements per node spent.
    let mut cur_obj = 1000.0;
    for _ in 0..25 {
        if let Some(dec) = sched.select_next(&arms) {
            if dec.kind == LnsKind::Rins {
                let new_obj = cur_obj - 25.0;
                sched.record_outcome(dec.kind, 40, cur_obj, Some(new_obj), Sense::Min);
                cur_obj = new_obj;
            } else {
                sched.record_outcome(dec.kind, dec.node_budget, cur_obj, None, Sense::Min);
            }
        }
    }

    let rins = sched.stats(LnsKind::Rins);
    let dins = sched.stats(LnsKind::Dins);
    let lb = sched.stats(LnsKind::LocalBranching);
    assert!(
        rins.calls > dins.calls && rins.calls > lb.calls,
        "expected RINS to dominate calls: rins={}, dins={}, lb={}",
        rins.calls,
        dins.calls,
        lb.calls
    );
    assert!(
        rins.node_budget > dins.node_budget && rins.node_budget > lb.node_budget,
        "expected RINS to receive higher node budget: rins={}, dins={}, lb={}",
        rins.node_budget,
        dins.node_budget,
        lb.node_budget
    );

    // Now simulate stalling (no heuristic improves): scheduler must back off (return None).
    let mut skipped_rounds = 0usize;
    for _ in 0..30 {
        match sched.select_next(&arms) {
            Some(dec) => {
                sched.record_outcome(dec.kind, dec.node_budget, cur_obj, None, Sense::Min);
            }
            None => {
                skipped_rounds += 1;
            }
        }
    }
    assert!(
        skipped_rounds >= 10,
        "expected scheduler to back off when stalled, only skipped {skipped_rounds}/30 rounds"
    );

    // External incumbent resets backoff immediately.
    sched.notify_external_incumbent();
    assert!(sched.select_next(&arms).is_some());
}

#[test]
fn lns_runner_end_to_end_drives_suboptimal_incumbent_to_optimum() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();

    // First compute true global optimum via oracle for ground truth.
    let mut truth_oracle = SmallBnbOracle::new();
    let global_opt = truth_oracle
        .solve_sub_mip(
            &mip,
            &SubMipLimits {
                node_limit: 5_000,
                ..SubMipLimits::default()
            },
        )
        .unwrap();
    assert_eq!(global_opt.status, MipStatus::Optimal);

    // Compute root LP relaxation to supply to RINS / DINS / Mutation LNS.
    let lp_out = solve_small_lp(&mip.lp, &mip.lp.lower, &mip.lp.upper, &tol);
    assert!(lp_out.feasible);
    let mut lp_sol = LpSolution::empty(LpStatus::Optimal);
    lp_sol.primal = lp_out.primal;
    lp_sol.obj = lp_out.obj;

    // Seed SolutionPool with two poor feasible incumbents.
    let mut pool = SolutionPool::for_problem(&mip, PoolConfig::default());
    let poor1 = vec![1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let poor2 = vec![1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    pool.insert_verified(&mip, poor1, "poor1", &tol).unwrap();
    pool.insert_verified(&mip, poor2, "poor2", &tol).unwrap();
    let initial_obj = pool.best_obj().unwrap();
    assert!(initial_obj > global_opt.obj + 20.0);

    let mut runner = LnsRunner::new(LnsRunnerConfig {
        scheduler: SchedulerConfig {
            initial_nodes_per_call: 500,
            max_nodes_per_call: 1500,
            ..SchedulerConfig::default()
        },
        local_branching: LocalBranchingConfig {
            min_radius: 3,
            initial_radius: 6,
            max_radius: 10,
            radius_step: 2,
            ..LocalBranchingConfig::default()
        },
        ..LnsRunnerConfig::default()
    });

    let mut oracle = SmallBnbOracle::new();
    let mut improvement_steps = 0usize;
    for _ in 0..15 {
        if let Some((_kind, out)) = runner.run_step(&mip, &mut pool, Some(&lp_sol), &mut oracle) {
            if out.status == LnsStatus::Improved {
                improvement_steps += 1;
            }
        }
    }

    let final_best = pool.best().unwrap();
    assert!(verify_mip_feasible(&mip, &final_best.primal, &tol));
    assert!(improvement_steps >= 1);
    assert!(
        (final_best.obj - global_opt.obj).abs() < 1e-6,
        "LnsRunner reached {} vs true optimum {} (started at {})",
        final_best.obj,
        global_opt.obj,
        initial_obj
    );
}

#[test]
fn submip_builder_detects_infeasible_fixings_and_extra_constraints() {
    let tol = Tolerances::default();
    let mip = build_min_block_milp();

    // Fix block 0 variables all to 0 -> violates row 0 (sum >= 5) immediately.
    let mut fixed = vec![None; mip.n_cols()];
    fixed[0] = Some(0.0);
    fixed[1] = Some(0.0);
    fixed[2] = Some(0.0);
    fixed[3] = Some(0.0);
    assert!(matches!(
        build_compressed_sub_mip(&mip, &fixed, &[], "infeas_row", &tol),
        SubMipBuildResult::Infeasible
    ));

    // Out-of-bounds fixing -> immediate Infeasible.
    let mut bad_bound = vec![None; mip.n_cols()];
    bad_bound[0] = Some(2.0);
    assert!(matches!(
        build_compressed_sub_mip(&mip, &bad_bound, &[], "infeas_bound", &tol),
        SubMipBuildResult::Infeasible
    ));

    // Contradictory extra constraint after fixing: x0 = 1, extra cut x0 <= 0.
    let mut fixed_x0 = vec![None; mip.n_cols()];
    fixed_x0[0] = Some(1.0);
    let ec = ExtraLinearConstraint::le("bad_cut", vec![0], vec![1.0], 0.0);
    assert!(matches!(
        build_compressed_sub_mip(&mip, &fixed_x0, &[ec], "infeas_extra", &tol),
        SubMipBuildResult::Infeasible
    ));
}

#[test]
fn local_branching_expands_radius_when_tight_neighborhood_is_infeasible() {
    let tol = Tolerances::default();
    // Construct a 6-binary minimization problem where x* = [1, 1, 1, 0, 0, 0] (obj = 30)
    // and the ONLY other feasible point is [0, 0, 0, 1, 1, 1] (obj = 6) at exact Hamming distance 6:
    // Constraints:
    //   x0 == x1, x1 == x2, x3 == x4, x4 == x5, x0 + x3 == 1.
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, -1.0),
        Triplet::new(1, 1, 1.0),
        Triplet::new(1, 2, -1.0),
        Triplet::new(2, 3, 1.0),
        Triplet::new(2, 4, -1.0),
        Triplet::new(3, 4, 1.0),
        Triplet::new(3, 5, -1.0),
        Triplet::new(4, 0, 1.0),
        Triplet::new(4, 3, 1.0),
    ];
    let csc = CscMatrix::from_triplets(5, 6, &triplets).unwrap();
    let lp = LpProblem {
        name: "hamming_jump_6".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![10.0, 10.0, 10.0, 2.0, 2.0, 2.0],
        lower: vec![0.0; 6],
        upper: vec![1.0; 6],
        row_sense: vec![RowSense::Eq; 5],
        rhs: vec![0.0, 0.0, 0.0, 0.0, 1.0],
        range_val: vec![0.0; 5],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 6]).unwrap();

    // Add 2 dummy binaries (x6, x7) so free_bin_count = 8 > 6, allowing radius=6 to stay nontrivial!
    let mut triplets2 = triplets;
    triplets2.push(Triplet::new(5, 6, 1.0));
    triplets2.push(Triplet::new(5, 7, 1.0));
    let csc2 = CscMatrix::from_triplets(6, 8, &triplets2).unwrap();
    let lp2 = LpProblem {
        name: "hamming_jump_8".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![10.0, 10.0, 10.0, 2.0, 2.0, 2.0, 0.0, 0.0],
        lower: vec![0.0; 8],
        upper: vec![1.0; 8],
        row_sense: vec![
            RowSense::Eq,
            RowSense::Eq,
            RowSense::Eq,
            RowSense::Eq,
            RowSense::Eq,
            RowSense::Le,
        ],
        rhs: vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
        range_val: vec![0.0; 6],
        csc: csc2,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let _ = mip;
    let mip2 = MipProblem::new(lp2, vec![VarType::Binary; 8]).unwrap();

    let inc = vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(verify_mip_feasible(&mip2, &inc, &tol));
    let inc_obj = mip2.lp.eval_obj(&inc);

    let cfg = LocalBranchingConfig {
        min_radius: 2,
        initial_radius: 4,
        max_radius: 7,
        radius_step: 2,
        node_limit: 500,
        ..LocalBranchingConfig::default()
    };
    let mut state = LocalBranchingState::new(&cfg);
    let mut oracle = SmallBnbOracle::new();

    // Call 1 at radius=4: no improving solution exists within Hamming distance 4 -> SubMipInfeasible!
    let out1 = run_local_branching(&mip2, &inc, inc_obj, &cfg, &mut state, &mut oracle);
    assert_eq!(out1.status, LnsStatus::SubMipInfeasible);
    assert_eq!(state.radius, 6); // Expanded from 4 to 6!

    // Call 2 at radius=6: finds [0, 0, 0, 1, 1, 1, 0, 0] with obj = 6.0!
    let out2 = run_local_branching(&mip2, &inc, inc_obj, &cfg, &mut state, &mut oracle);
    assert_eq!(out2.status, LnsStatus::Improved);
    let sol2 = out2.solution.unwrap();
    assert!((sol2.obj - 6.0).abs() < 1e-9);
    assert_eq!(binary_hamming_distance(&mip2, &inc, &sol2.primal, &tol), 6);
    assert_eq!(state.radius, 4); // Reset to initial_radius on improvement.
}

#[test]
fn heuristics_handle_negative_bounds_already_fixed_vars_and_general_integers() {
    let tol = Tolerances::default();
    // Minimize: 3*x0 + 2*x1 + 5*x2 - 4*y0 + 1*y1 + 2.0
    // where:
    //   x0 in [-3, 3] (Integer)
    //   x1 in [2, 2]  (Integer, already fixed!)
    //   x2 in [0, 1]  (Integer, effective binary!)
    //   y0 in [-2, 4] (Integer)
    //   y1 in [-5, 5] (Continuous)
    // Constraints:
    //   x0 + x1 + y0 >= 1
    //   x0 + x2 + y1 == 2
    //   2*y0 + x2 <= 5
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(0, 3, 1.0),
        Triplet::new(1, 0, 1.0),
        Triplet::new(1, 2, 1.0),
        Triplet::new(1, 4, 1.0),
        Triplet::new(2, 3, 2.0),
        Triplet::new(2, 2, 1.0),
    ];
    let csc = CscMatrix::from_triplets(3, 5, &triplets).unwrap();
    let lp = LpProblem {
        name: "neg_bounds_gen_int".to_string(),
        sense: Sense::Min,
        obj_offset: 2.0,
        obj: vec![3.0, 2.0, 5.0, -4.0, 1.0],
        lower: vec![-3.0, 2.0, 0.0, -2.0, -5.0],
        upper: vec![3.0, 2.0, 1.0, 4.0, 5.0],
        row_sense: vec![RowSense::Ge, RowSense::Eq, RowSense::Le],
        rhs: vec![1.0, 2.0, 5.0],
        range_val: vec![0.0; 3],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
        ],
    )
    .unwrap();

    // Suboptimal incumbent: x0=2, x1=2, x2=1, y0=0, y1=-1
    let inc = vec![2.0, 2.0, 1.0, 0.0, -1.0];
    assert!(verify_mip_feasible(&mip, &inc, &tol));
    let inc_obj = mip.lp.eval_obj(&inc);

    let lp_rel = solve_small_lp(&mip.lp, &mip.lp.lower, &mip.lp.upper, &tol);
    assert!(lp_rel.feasible);

    let mut oracle = SmallBnbOracle::new();
    let rins_out = run_rins(
        &mip,
        &inc,
        inc_obj,
        &lp_rel.primal,
        &RinsConfig {
            min_fix_rate: 0.2,
            max_fix_rate: 0.6,
            min_free_integers: 2,
            ..RinsConfig::default()
        },
        &mut oracle,
    );
    assert_eq!(rins_out.status, LnsStatus::Improved);
    let sol = rins_out.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &sol.primal, &tol));
    assert_eq!(sol.primal[1], 2.0); // Already-fixed col preserved accurately!
    assert!(sol.obj < inc_obj - 1e-6);

    // Effective binary check: x2 is VarType::Integer with [0, 1] bounds.
    assert!(is_effective_binary(
        mip.var_types[2],
        mip.lp.lower[2],
        mip.lp.upper[2],
        &tol
    ));
    assert!(!is_effective_binary(
        mip.var_types[0],
        mip.lp.lower[0],
        mip.lp.upper[0],
        &tol
    ));
}

#[test]
fn pure_lp_and_small_pool_gracefully_skip() {
    let csc = CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)])
        .unwrap();
    let lp = LpProblem {
        name: "pure_lp".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 10.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let pure_lp = MipProblem::from_lp(lp);
    let inc = vec![1.0, 0.0];
    let mut oracle = SmallBnbOracle::new();

    let r = run_rins(&pure_lp, &inc, 1.0, &inc, &RinsConfig::default(), &mut oracle);
    assert_eq!(r.status, LnsStatus::Skipped);
    assert_eq!(oracle.total_calls, 0);

    let mut pool = SolutionPool::for_problem(&pure_lp, PoolConfig::default());
    pool.insert(inc.clone(), 1.0, "only_one");
    let c = run_crossover(&pure_lp, &pool, &CrossoverConfig::default(), None, &mut oracle);
    assert_eq!(c.status, LnsStatus::Skipped);
    assert_eq!(oracle.total_calls, 0);

    // PoolError checks.
    assert_eq!(
        pool.insert_verified(&pure_lp, vec![1.0], "bad_dim", &Tolerances::default()),
        Err(PoolError::DimensionMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        pool.insert_verified(&pure_lp, vec![0.0, 0.0], "infeas", &Tolerances::default()),
        Err(PoolError::InfeasibleSolution)
    );
}

#[test]
fn scheduler_cooldown_exact_skip_counts() {
    // Test arm cooldown exact skip counts: arm_backoff_threshold = 2 ->
    // 1st fail: no cooldown
    // 2nd fail (exp=0, skip=1): skips EXACTLY 1 subsequent round
    // 3rd fail (exp=1, skip=2): skips EXACTLY 2 subsequent rounds
    // 4th fail (exp=2, skip=4): skips EXACTLY 4 subsequent rounds
    let mut sched = AdaptiveLnsScheduler::new(SchedulerConfig {
        arm_backoff_threshold: 2,
        global_backoff_threshold: 100, // isolate arm cooldown first
        max_cooldown_exp: 5,
        ..SchedulerConfig::default()
    });
    let arms = [LnsKind::Rins];

    // Failure 1 -> immediately eligible next round (0 skipped).
    assert!(sched.select_next(&arms).is_some());
    sched.record_outcome(LnsKind::Rins, 10, 100.0, None, Sense::Min);

    // Failure 2 -> exp=0 -> skip=1 round.
    assert!(sched.select_next(&arms).is_some());
    sched.record_outcome(LnsKind::Rins, 10, 100.0, None, Sense::Min);
    assert!(sched.select_next(&arms).is_none()); // skipped round 1
    assert!(sched.select_next(&arms).is_some()); // eligible again!
    sched.record_outcome(LnsKind::Rins, 10, 100.0, None, Sense::Min);

    // Failure 3 -> exp=1 -> skip=2 rounds.
    assert!(sched.select_next(&arms).is_none()); // skipped 1
    assert!(sched.select_next(&arms).is_none()); // skipped 2
    assert!(sched.select_next(&arms).is_some()); // eligible again!
    sched.record_outcome(LnsKind::Rins, 10, 100.0, None, Sense::Min);

    // Failure 4 -> exp=2 -> skip=4 rounds.
    for _ in 0..4 {
        assert!(sched.select_next(&arms).is_none());
    }
    assert!(sched.select_next(&arms).is_some());

    // Now test global cooldown exact skip counts with 2 arms so arm cooldown does not mask global.
    let mut gsched = AdaptiveLnsScheduler::new(SchedulerConfig {
        arm_backoff_threshold: 100,
        global_backoff_threshold: 2,
        max_cooldown_exp: 4,
        ..SchedulerConfig::default()
    });
    let two_arms = [LnsKind::Rins, LnsKind::Dins];
    let d1 = gsched.select_next(&two_arms).unwrap();
    gsched.record_outcome(d1.kind, 10, 100.0, None, Sense::Min);
    let d2 = gsched.select_next(&two_arms).unwrap();
    gsched.record_outcome(d2.kind, 10, 100.0, None, Sense::Min);
    // Global failure 2 -> exp=0 -> skip=1 round.
    assert!(gsched.select_next(&two_arms).is_none());
    let d3 = gsched.select_next(&two_arms).unwrap();
    gsched.record_outcome(d3.kind, 10, 100.0, None, Sense::Min);
    // Global failure 3 -> exp=1 -> skip=2 rounds.
    assert!(gsched.select_next(&two_arms).is_none());
    assert!(gsched.select_next(&two_arms).is_none());
    assert!(gsched.select_next(&two_arms).is_some());
}

#[test]
fn lns_runner_returns_none_on_pure_lp_and_all_fixed_integers() {
    let tol = Tolerances::default();
    let csc = CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)])
        .unwrap();
    let lp = LpProblem {
        name: "pure_lp_runner".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 10.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc: csc.clone(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let pure_lp = MipProblem::from_lp(lp);
    let mut pool = SolutionPool::for_problem(&pure_lp, PoolConfig::default());
    pool.insert_verified(&pure_lp, vec![2.0, 0.0], "s1", &tol).unwrap();
    pool.insert_verified(&pure_lp, vec![0.0, 2.0], "s2", &tol).unwrap();
    let mut lp_sol = LpSolution::empty(LpStatus::Optimal);
    lp_sol.primal = vec![1.0, 0.0];

    let mut runner = LnsRunner::new(LnsRunnerConfig::default());
    let mut oracle = SmallBnbOracle::new();
    for _ in 0..5 {
        assert!(runner
            .run_step(&pure_lp, &mut pool, Some(&lp_sol), &mut oracle)
            .is_none());
    }
    assert_eq!(oracle.total_calls, 0);

    // Also test a MIP where all integer/binary variables are fixed (including Binary with [-5, 0] -> fixed at 0).
    let lp_fixed = LpProblem {
        name: "all_fixed_int".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![-5.0, 0.0],
        upper: vec![0.0, 10.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let fixed_mip = MipProblem::new(lp_fixed, vec![VarType::Binary, VarType::Continuous]).unwrap();
    let mut pool2 = SolutionPool::for_problem(&fixed_mip, PoolConfig::default());
    pool2.insert_verified(&fixed_mip, vec![0.0, 2.0], "f1", &tol).unwrap();
    pool2.insert_verified(&fixed_mip, vec![0.0, 3.0], "f2", &tol).unwrap();
    let mut lp_sol2 = LpSolution::empty(LpStatus::Optimal);
    lp_sol2.primal = vec![0.0, 1.0];

    assert!(runner
        .run_step(&fixed_mip, &mut pool2, Some(&lp_sol2), &mut oracle)
        .is_none());
    assert_eq!(oracle.total_calls, 0);
}

#[test]
fn submip_and_heuristics_clamp_unclamped_binary_bounds() {
    let tol = Tolerances::default();
    // Binary vars with unclamped LP bounds:
    //   x0: Binary with [0, +inf) -> clamped to [0, 1]
    //   x1: Binary with [-5, 5]   -> clamped to [0, 1]
    //   x2: Binary with [-5, 0]   -> effectively fixed at [0, 0]
    //   x3: Continuous with [0, 10]
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(0, 2, 1.0),
        Triplet::new(0, 3, 1.0),
    ];
    let csc = CscMatrix::from_triplets(1, 4, &triplets).unwrap();
    let lp = LpProblem {
        name: "unclamped_binary".to_string(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![10.0, 8.0, 100.0, 1.0],
        lower: vec![0.0, -5.0, -5.0, 0.0],
        upper: vec![f64::INFINITY, 5.0, 0.0, 10.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![5.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();

    // x2 is effectively fixed at 0, so only x0 and x1 are free binaries.
    assert!(is_free_binary(mip.var_types[0], mip.lp.lower[0], mip.lp.upper[0], &tol));
    assert!(is_free_binary(mip.var_types[1], mip.lp.lower[1], mip.lp.upper[1], &tol));
    assert!(!is_free_binary(mip.var_types[2], mip.lp.lower[2], mip.lp.upper[2], &tol));

    let inc = vec![0.0, 0.0, 0.0, 1.0];
    let cut = build_binary_hamming_cut(&mip, &inc, None, 1, &tol).unwrap();
    assert_eq!(cut.cols, vec![0, 1]);

    // Build sub-MIP with no explicit fixings: x2 is eliminated at 0, x0/x1 clamped to [0, 1].
    let built = match build_compressed_sub_mip(&mip, &[None; 4], &[], "clamped_sub", &tol) {
        SubMipBuildResult::Built(b) => b,
        other => panic!("expected Built, got {other:?}"),
    };
    assert_eq!(built.sub_mip.n_cols(), 3); // x0, x1, x3
    assert_eq!(built.sub_mip.lp.lower[0], 0.0);
    assert_eq!(built.sub_mip.lp.upper[0], 1.0);
    assert_eq!(built.sub_mip.lp.lower[1], 0.0);
    assert_eq!(built.sub_mip.lp.upper[1], 1.0);
    assert_eq!(built.fixed_values[2], Some(0.0));

    // Solve sub-MIP and verify x0, x1 stay within [0, 1] despite original [0, +inf) / [-5, 5].
    let mut oracle = SmallBnbOracle::new();
    let sol = oracle
        .solve_sub_mip(&built.sub_mip, &SubMipLimits::default())
        .unwrap();
    let orig_sol = built.unmap_and_verify(&mip, &sol, &tol).unwrap();
    assert!(verify_mip_feasible(&mip, &orig_sol.primal, &tol));
    assert_eq!(orig_sol.primal, vec![1.0, 1.0, 0.0, 3.0]);

    // Invalid fixed binary bounds [2, 2] or [-3, -1] must immediately produce Infeasible.
    let mut bad_mip = mip.clone();
    bad_mip.lp.lower[0] = 2.0;
    bad_mip.lp.upper[0] = 2.0;
    assert!(matches!(
        build_compressed_sub_mip(&bad_mip, &[None; 4], &[], "bad_bin_hi", &tol),
        SubMipBuildResult::Infeasible
    ));
    let mut bad_mip_lo = mip;
    bad_mip_lo.lp.lower[1] = -3.0;
    bad_mip_lo.lp.upper[1] = -1.0;
    assert!(matches!(
        build_compressed_sub_mip(&bad_mip_lo, &[None; 4], &[], "bad_bin_lo", &tol),
        SubMipBuildResult::Infeasible
    ));
}
