use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use nm_bb_tree::{BbConfig, BbNode};
use nm_core::{
    CscMatrix, LpProblem, MipProblem, MipStatus, RowSense, Sense, Tolerances, Triplet, VarType,
};
use nm_heur_fast::verify_mip_feasible;
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType};

use crate::{solve_mip_bc, BcNodeConfig, BcNodeEvaluator, BcSharedContext};

fn bench_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("miplib")
}

fn mps_to_mip(mps: &MpsProblem) -> MipProblem {
    let sense = match mps.sense {
        MpsSense::Min => Sense::Min,
        MpsSense::Max => Sense::Max,
    };
    let mut row_sense = Vec::with_capacity(mps.n_rows);
    let mut rhs = Vec::with_capacity(mps.n_rows);
    let mut range_val = Vec::with_capacity(mps.n_rows);

    for i in 0..mps.n_rows {
        let lo = mps.row_lower[i];
        let hi = mps.row_upper[i];
        match mps.row_senses[i] {
            MpsRowSense::Le => {
                row_sense.push(RowSense::Le);
                rhs.push(hi);
                range_val.push(0.0);
            }
            MpsRowSense::Ge => {
                row_sense.push(RowSense::Ge);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Eq => {
                row_sense.push(RowSense::Eq);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Range => {
                row_sense.push(RowSense::Range);
                rhs.push(lo);
                range_val.push(hi - lo);
            }
        }
    }

    let csc = CscMatrix::from_raw(
        mps.n_rows,
        mps.n_cols,
        mps.col_starts.clone(),
        mps.row_indices.clone(),
        mps.values.clone(),
    )
    .expect("valid CSC from MpsProblem");

    let mut lp = LpProblem {
        name: mps.name.clone(),
        sense,
        obj_offset: mps.obj_offset,
        obj: mps.col_costs.clone(),
        lower: mps.col_lower.clone(),
        upper: mps.col_upper.clone(),
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: mps.col_names.clone(),
        row_names: mps.row_names.clone(),
    };
    lp.ensure_csr();

    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

    MipProblem::new(lp, var_types).expect("valid MipProblem from MPS")
}

fn load_mip(rel_path: &str) -> MipProblem {
    let path = bench_root().join(rel_path);
    let mps = MpsProblem::from_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    mps_to_mip(&mps)
}

fn assert_obj_close(name: &str, got: f64, expected: f64, rel_tol: f64) {
    let scale = expected.abs().max(1.0);
    let diff = (got - expected).abs();
    assert!(
        diff <= rel_tol * scale,
        "{name}: objective mismatch got={got:.10}, expected={expected:.10}, diff={diff:.3e}"
    );
}

fn build_dense_mip(
    name: &str,
    sense: Sense,
    rows: &[Vec<f64>],
    row_sense: Vec<RowSense>,
    rhs: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    obj: Vec<f64>,
    var_types: Vec<VarType>,
) -> MipProblem {
    let m = rows.len();
    let n = var_types.len();
    let mut triplets = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        for (j, &v) in r.iter().enumerate() {
            if v != 0.0 {
                triplets.push(Triplet::new(i as u32, j as u32, v));
            }
        }
    }
    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut lp = LpProblem {
        name: name.to_string(),
        sense,
        obj_offset: 0.0,
        obj,
        lower,
        upper,
        row_sense,
        rhs,
        range_val: vec![0.0; m],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    MipProblem::new(lp, var_types).unwrap()
}

// =============================================================================
// 1. Pipeline Unit Tests (Pre-LP Propagation, Symmetry, Cuts, Exactness)
// =============================================================================

#[test]
fn pre_lp_propagation_prunes_without_touching_simplex() {
    // 2 x0 + 2 x1 <= 1 (binary) -> propagation forces x0 = 0, x1 = 0.
    // A child node with x0 >= 1 must be pruned by ConflictEngine::propagate with ZERO LP solves!
    let mip = build_dense_mip(
        "prop_unit",
        Sense::Min,
        &[vec![2.0, 2.0]],
        vec![RowSense::Le],
        vec![1.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![-1.0, -1.0],
        vec![VarType::Binary, VarType::Binary],
    );

    let ctx = Arc::new(BcSharedContext::new(mip, None, BcNodeConfig::default()));
    let eval = BcNodeEvaluator::new(0, ctx).unwrap();
    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    let engine = nm_bb_tree::BbEngine::new(bb_cfg);
    let root = BbNode::with_bounds(1, f64::NEG_INFINITY, f64::NEG_INFINITY, vec![(0, 1.0, 1.0)], None);
    let res = engine.solve_with_evaluators(root, vec![eval]);
    assert_eq!(res.status, MipStatus::Infeasible);
    assert_eq!(res.stats.lp_iters, 0, "infeasible child must be pruned pre-LP with 0 LP iters");
}

#[test]
fn symmetric_pigeonhole_infeasible_with_orbital_fixing() {
    // 5 identical items packed into 4 identical bins with capacity 1, each item must be placed:
    // Infeasible MIP with strong column symmetry; OrbitalFixer collapses symmetry tree!
    // x_{i,b} binary, i in 0..5, b in 0..4 (20 binary vars).
    let n_items = 5;
    let n_bins = 4;
    let n = n_items * n_bins;
    let mut rows = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();

    // Each item in exactly 1 bin: sum_b x_{i,b} == 1
    for i in 0..n_items {
        let mut r = vec![0.0; n];
        for b in 0..n_bins {
            r[i * n_bins + b] = 1.0;
        }
        rows.push(r);
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    // Each bin holds at most 1 item: sum_i x_{i,b} <= 1
    for b in 0..n_bins {
        let mut r = vec![0.0; n];
        for i in 0..n_items {
            r[i * n_bins + b] = 1.0;
        }
        rows.push(r);
        row_sense.push(RowSense::Le);
        rhs.push(1.0);
    }

    let mip = build_dense_mip(
        "pigeonhole_5_4",
        Sense::Min,
        &rows,
        row_sense,
        rhs,
        vec![0.0; n],
        vec![1.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
    );

    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    let res = solve_mip_bc(&mip, bb_cfg, BcNodeConfig::default()).unwrap();
    assert_eq!(res.status, MipStatus::Infeasible);
}

#[test]
fn symmetric_optimization_preserves_exact_optimum_with_orbital_fixing() {
    // 4 identical bins, 4 items of weights [3, 3, 2, 2], bin capacity 5:
    // Minimize number of bins used (open bin y_b in {0,1}, assign x_{i,b} <= y_b).
    // Exact optimal objective = 2 bins!
    // Vars: y_0..y_3 (0..4), x_{i,b} (4 + i*4 + b), total = 20 binary vars.
    let weights = [3.0, 3.0, 2.0, 2.0];
    let cap = 5.0;
    let n_bins = 4;
    let n_items = 4;
    let n = n_bins + n_items * n_bins;

    let mut rows = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();

    // Assign each item once: sum_b x_{i,b} == 1
    for i in 0..n_items {
        let mut r = vec![0.0; n];
        for b in 0..n_bins {
            r[n_bins + i * n_bins + b] = 1.0;
        }
        rows.push(r);
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    // Capacity: sum_i w_i x_{i,b} - cap * y_b <= 0
    for b in 0..n_bins {
        let mut r = vec![0.0; n];
        r[b] = -cap;
        for i in 0..n_items {
            r[n_bins + i * n_bins + b] = weights[i];
        }
        rows.push(r);
        row_sense.push(RowSense::Le);
        rhs.push(0.0);
    }

    let mut obj = vec![0.0; n];
    for b in 0..n_bins {
        obj[b] = 1.0;
    }

    let mip = build_dense_mip(
        "binpack_sym",
        Sense::Min,
        &rows,
        row_sense,
        rhs,
        vec![0.0; n],
        vec![1.0; n],
        obj,
        vec![VarType::Binary; n],
    );

    for threads in [1usize, 4usize] {
        let mut bb_cfg = BbConfig::exact();
        bb_cfg.threads = threads;
        let res = solve_mip_bc(&mip, bb_cfg, BcNodeConfig::default()).unwrap();
        assert_eq!(res.status, MipStatus::Optimal);
        assert_obj_close("binpack_sym", res.obj, 2.0, 1e-9);
        let primal = res.primal.as_ref().expect("optimal primal");
        assert!(verify_mip_feasible(&mip, primal, &Tolerances::default()));
    }
}

// =============================================================================
// 2. All 10 Synthetic MPS Problems (1T and 8T, Exact Ref Match & 1T == 8T)
// =============================================================================

#[test]
fn synthetic_10_problems_1t_and_8t_exact() {
    let cases: &[(&str, MipStatus, Option<f64>)] = &[
        ("synthetic/syn_01_pure_lp.mps", MipStatus::Optimal, Some(6.6)),
        ("synthetic/syn_02_pure_ip.mps", MipStatus::Optimal, Some(-22.0)),
        ("synthetic/syn_03_milp.mps", MipStatus::Optimal, Some(23.5)),
        ("synthetic/syn_04_objsense_max.mps", MipStatus::Optimal, Some(24.0)),
        ("synthetic/syn_05_ranges.mps", MipStatus::Optimal, Some(-1.0)),
        ("synthetic/syn_06_bounds.mps", MipStatus::Optimal, Some(-16.5)),
        ("synthetic/syn_07_infeasible_lp.mps", MipStatus::Infeasible, None),
        ("synthetic/syn_08_infeasible_mip.mps", MipStatus::Infeasible, None),
        ("synthetic/syn_09_unbounded_lp.mps", MipStatus::Unbounded, None),
        ("synthetic/syn_10_beale_cycling.mps", MipStatus::Optimal, Some(-1.25)),
    ];

    let tol = Tolerances::default();

    for &(rel_path, expected_status, expected_obj) in cases {
        let mip = load_mip(rel_path);

        let mut cfg_1t = BbConfig::exact();
        cfg_1t.threads = 1;
        let res_1t = solve_mip_bc(&mip, cfg_1t, BcNodeConfig::default()).unwrap();

        let mut cfg_8t = BbConfig::exact();
        cfg_8t.threads = 8;
        let res_8t = solve_mip_bc(&mip, cfg_8t, BcNodeConfig::default()).unwrap();

        assert_eq!(
            res_1t.status, expected_status,
            "{rel_path} (1T): expected {:?}, got {:?}",
            expected_status, res_1t.status
        );
        assert_eq!(
            res_8t.status, expected_status,
            "{rel_path} (8T): expected {:?}, got {:?}",
            expected_status, res_8t.status
        );

        if let Some(ref_obj) = expected_obj {
            assert_obj_close(&format!("{rel_path} 1T"), res_1t.obj, ref_obj, 1e-7);
            assert_obj_close(&format!("{rel_path} 8T"), res_8t.obj, ref_obj, 1e-7);
            assert_obj_close(&format!("{rel_path} 1T==8T"), res_1t.obj, res_8t.obj, 1e-9);

            let p1 = res_1t.primal.as_ref().expect("1T primal missing");
            let p8 = res_8t.primal.as_ref().expect("8T primal missing");
            assert!(
                verify_mip_feasible(&mip, p1, &tol),
                "{rel_path} 1T primal failed feasibility check"
            );
            assert!(
                verify_mip_feasible(&mip, p8, &tol),
                "{rel_path} 8T primal failed feasibility check"
            );
        }
    }
}

// =============================================================================
// 3. Tier 1 MIPLIB 2017 Integration Suite (8 Instances, 1T and 8T, Exact Ref Match)
// =============================================================================

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn tier1_miplib_8_instances_1t_and_8t_exact() {
    let cases: &[(&str, &str, f64)] = &[
        ("flugpl", "flugpl.mps.gz", 1_201_500.0),
        ("gr4x6", "gr4x6.mps.gz", 202.35),
        ("b-ball", "b-ball.mps.gz", -1.5),
        ("gt2", "gt2.mps.gz", 21_166.0),
        ("p0201", "p0201.mps.gz", 7_615.0),
        ("khb05250", "khb05250.mps.gz", 106_940_226.0),
        ("opt1217", "opt1217.mps.gz", -16.0),
        ("f2gap40400", "f2gap40400.mps.gz", 20_772.0),
    ];

    let tol = Tolerances::default();
    let mut summary_lines = Vec::new();
    let mut failures = Vec::new();

    for &(name, file, ref_obj) in cases {
        let mip = load_mip(file);

        let mut cfg_1t = BbConfig::exact();
        cfg_1t.threads = 1;
        cfg_1t.time_limit = Some(Duration::from_secs(10));
        let res_1t = solve_mip_bc(&mip, cfg_1t, BcNodeConfig::default()).unwrap();

        let mut cfg_8t = BbConfig::exact();
        cfg_8t.threads = 8;
        cfg_8t.time_limit = Some(Duration::from_secs(10));
        let res_8t = solve_mip_bc(&mip, cfg_8t, BcNodeConfig::default()).unwrap();

        let line = format!(
            "{name:<12} | 1T: {:?} obj={:.4} dual={:.4} nodes={} iters={} time={:.4}s | 8T: {:?} obj={:.4} dual={:.4} nodes={} iters={} time={:.4}s",
            res_1t.status,
            res_1t.obj,
            res_1t.dual_bound,
            res_1t.stats.nodes_evaluated,
            res_1t.stats.lp_iters,
            res_1t.stats.solve_time_s,
            res_8t.status,
            res_8t.obj,
            res_8t.dual_bound,
            res_8t.stats.nodes_evaluated,
            res_8t.stats.lp_iters,
            res_8t.stats.solve_time_s,
        );
        eprintln!("{line}");
        summary_lines.push(line);

        if res_1t.status != MipStatus::Optimal || res_8t.status != MipStatus::Optimal {
            failures.push(format!("{name}: 1T={:?}, 8T={:?}", res_1t.status, res_8t.status));
            continue;
        }

        assert_obj_close(&format!("{name} 1T"), res_1t.obj, ref_obj, 1e-6);
        assert_obj_close(&format!("{name} 8T"), res_8t.obj, ref_obj, 1e-6);
        assert_obj_close(&format!("{name} 1T==8T"), res_1t.obj, res_8t.obj, 1e-8);

        let p1 = res_1t.primal.as_ref().expect("1T primal missing");
        let p8 = res_8t.primal.as_ref().expect("8T primal missing");
        assert!(
            verify_mip_feasible(&mip, p1, &tol),
            "{name} 1T primal failed feasibility check"
        );
        assert!(
            verify_mip_feasible(&mip, p8, &tol),
            "{name} 8T primal failed feasibility check"
        );
    }

    assert!(failures.is_empty(), "Tier 1 failures: {:?}", failures);
}

#[test]
fn strong_branch_oracle_restores_bounds_and_basis_cleanly() {
    use nm_branching::{ProbeResult, StrongBranchOracle};
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

    let mip = load_mip("synthetic/syn_03_milp.mps");
    let mut solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (_, root_sol) = solver.solve_with_status();
    let parent_basis = solver.basis();

    let mut oracle = crate::DualStrongBranchOracle::new(
        &mut solver,
        &mip.lp.lower,
        &mip.lp.upper,
        mip.lp.sense,
        root_sol.obj,
        f64::INFINITY,
        Tolerances::default(),
        &parent_basis,
    );
    // Probe every fractional binary/integer variable in both directions.
    for j in 0..mip.n_cols() {
        if mip.var_types[j].is_integral() {
            let x = root_sol.primal[j];
            if !Tolerances::default().is_integer(x) {
                let r_down = oracle.probe_bound_change(j, true, x.floor(), 64);
                let r_up = oracle.probe_bound_change(j, false, x.ceil(), 64);
                assert!(
                    !matches!(r_down, ProbeResult::Unchanged)
                        || !matches!(r_up, ProbeResult::Unchanged)
                );
            }
        }
    }
    oracle.finish();

    // After finish(), re-solving must recover the exact parent LP optimum and basis dimensions!
    let (_, after_sol) = solver.solve_with_status();
    assert_obj_close("oracle_restore", after_sol.obj, root_sol.obj, 1e-10);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn max_sense_with_nonzero_offset_and_nonzero_gap_soundness() {
    // max 2*x0 + 4*x1 + 3*x2 + 10.5
    // s.t. x0 + 2*x1 + x2 <= 2.5, x in {0, 1}^3
    // Feasible integer points: (0,0,0)->10.5, (1,0,0)->12.5, (0,0,1)->13.5,
    // (1,0,1)->15.5, (0,1,0)->14.5. Optimal = 15.5 at (1, 0, 1)!
    let mut mip = build_dense_mip(
        "max_offset",
        Sense::Max,
        &[vec![1.0, 2.0, 1.0]],
        vec![RowSense::Le],
        vec![2.5],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![2.0, 4.0, 3.0],
        vec![VarType::Binary; 3],
    );
    mip.lp.obj_offset = 10.5;

    for threads in [1usize, 4usize] {
        let mut cfg = BbConfig::exact();
        cfg.threads = threads;
        let res = solve_mip_bc(&mip, cfg, BcNodeConfig::default()).unwrap();
        assert_eq!(res.status, MipStatus::Optimal);
        assert_obj_close("max_offset", res.obj, 15.5, 1e-9);
        assert_obj_close("max_offset dual", res.dual_bound, 15.5, 1e-9);
        let p = res.primal.as_ref().unwrap();
        assert!(verify_mip_feasible(&mip, p, &Tolerances::default()));
    }

    // Verify dual-bound soundness with non-zero MIP relative gap (5%) on opt1217!
    let opt1217 = load_mip("opt1217.mps.gz");
    let mut gap_cfg = BbConfig::default();
    gap_cfg.threads = 4;
    gap_cfg.tolerances.mip_rel_gap = 0.05;
    gap_cfg.tolerances.mip_abs_gap = 0.0;
    let gap_res = solve_mip_bc(&opt1217, gap_cfg, BcNodeConfig::default()).unwrap();
    assert_eq!(gap_res.status, MipStatus::Optimal);
    // True optimal is -16.0: dual bound MUST NEVER exceed -16.0 + tol!
    assert!(
        gap_res.dual_bound <= -16.0 + 1e-5,
        "dual bound overestimated true optimum: {}",
        gap_res.dual_bound
    );
    assert!(
        gap_res.obj >= -16.0 - 1e-5,
        "primal better than true optimum: {}",
        gap_res.obj
    );
    assert!(verify_mip_feasible(
        &opt1217,
        gap_res.primal.as_ref().unwrap(),
        &Tolerances::default()
    ));
}

#[test]
fn farkas_and_local_cuts_keep_solver_clean_and_solve_infeasible_odd_holes() {
    // Odd-hole + knapsack infeasible MIP forcing Farkas + 1-UIP conflict analysis across B&B!
    // x0 + x1 <= 1, x1 + x2 <= 1, x2 + x0 <= 1, x0 + x1 + x2 >= 2 (plus x3, x4 binary).
    // Disable local cuts so LP infeasible nodes hit Farkas conflict analysis directly!
    let mip = build_dense_mip(
        "farkas_odd_hole",
        Sense::Min,
        &[
            vec![1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 1.0, 0.0, 0.0],
            vec![1.0, 0.0, 1.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 2.0, 2.0],
        ],
        vec![
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Ge,
            RowSense::Le,
        ],
        vec![1.0, 1.0, 1.0, 2.0, 3.0],
        vec![0.0; 5],
        vec![1.0; 5],
        vec![1.0, 1.0, 1.0, -1.0, -1.0],
        vec![VarType::Binary; 5],
    );

    let mut ncfg = BcNodeConfig::default();
    ncfg.enable_local_cuts = false;
    let mut cfg = BbConfig::exact();
    cfg.threads = 1;
    let res = solve_mip_bc(&mip, cfg, ncfg).unwrap();
    assert_eq!(res.status, MipStatus::Infeasible);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn solve_from_root_handoff_reuses_root_lp_probing_and_closes_immediately() {
    use nm_probing::{probe_problem, ProbingConfig};
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

    // 1. Real MIPLIB 2017 handoff with pre-solved LP + basis + probing tables (`p0201`, `khb05250`).
    for &(name, file, ref_obj) in &[
        ("p0201", "p0201.mps.gz", 7_615.0),
        ("khb05250", "khb05250.mps.gz", 106_940_226.0),
    ] {
        let mut mip = load_mip(file);
        mip.lp.ensure_csr();
        let probe = probe_problem(&mip, &ProbingConfig::default());
        let mut root_solver =
            DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
        let (_, root_sol) = root_solver.solve_with_status();

        let mut handoff = crate::BcRootHandoff::from_mip(mip.clone());
        handoff.root_dual_bound = root_sol.obj;
        handoff.basis = root_sol.basis.clone();
        handoff.root_lp = Some(root_sol);
        handoff.clique_table = Some(probe.clique_table);
        handoff.impl_graph = Some(probe.impl_graph);
        handoff.lifted_bounds = probe.lifted_bounds;

        for threads in [1usize, 8usize] {
            let mut bb_cfg = BbConfig::exact();
            bb_cfg.threads = threads;
            let res = crate::solve_from_root(&handoff, bb_cfg, BcNodeConfig::default()).unwrap();
            assert_eq!(res.status, MipStatus::Optimal, "{name} ({threads}T) failed");
            assert_obj_close(&format!("{name} handoff {threads}T"), res.obj, ref_obj, 1e-6);
            assert!(verify_mip_feasible(
                &mip,
                res.primal.as_ref().unwrap(),
                &Tolerances::default()
            ));
            assert!(res.telemetry.nodes >= 1);
            assert!(res.telemetry.lp_iters > 0);
        }
    }

    // 2. Immediate 0-node optimal exit when handoff already carries optimal incumbent + dual bound!
    let syn = load_mip("synthetic/syn_02_pure_ip.mps");
    let mut handoff_done = crate::BcRootHandoff::from_mip(syn.clone());
    handoff_done.root_dual_bound = -22.0;
    handoff_done.initial_incumbent = Some((vec![2.0, 0.0, 2.0], -22.0));
    let res_zero =
        crate::solve_from_root(&handoff_done, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(res_zero.status, MipStatus::Optimal);
    assert_eq!(res_zero.stats.nodes_evaluated, 0);
    assert_eq!(res_zero.stats.lp_iters, 0);
    assert_obj_close("handoff_zero_node", res_zero.obj, -22.0, 1e-12);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn live_node_hook_and_telemetry_soundness() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestHook {
        calls: AtomicUsize,
        valid_primal: Vec<f64>,
        valid_obj: f64,
    }

    impl crate::BcNodeHook for TestHook {
        fn on_node_batch(&self, ctx: &crate::BcHookContext<'_>) -> Option<(Vec<f64>, f64)> {
            let n = self.calls.fetch_add(1, Ordering::AcqRel);
            if n == 0 {
                // Deliberately return a bogus infeasible vector on first batch: MUST be rejected!
                Some((vec![999_999.0; ctx.current_lp_primal.len()], -1e12))
            } else {
                Some((self.valid_primal.clone(), self.valid_obj))
            }
        }
    }

    // First solve `flugpl` normally to grab a verified feasible primal vector.
    let flugpl = load_mip("flugpl.mps.gz");
    let ref_res = solve_mip_bc(&flugpl, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(ref_res.status, MipStatus::Optimal);
    let valid_primal = ref_res.primal.clone().unwrap();

    let hook = Arc::new(TestHook {
        calls: AtomicUsize::new(0),
        valid_primal,
        valid_obj: ref_res.obj,
    });
    let mut ncfg = BcNodeConfig::default();
    ncfg.hook_node_batch_size = 5;
    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 4;

    let res = crate::solve_mip_bc_with_hooks(
        &flugpl,
        bb_cfg,
        ncfg,
        crate::BcSolveHooks {
            node_hook: Some(Arc::clone(&hook) as Arc<dyn crate::BcNodeHook>),
            solution_hook: None,
        },
    )
    .unwrap();

    assert_eq!(res.status, MipStatus::Optimal);
    assert_obj_close("hook_flugpl", res.obj, 1_201_500.0, 1e-7);
    assert!(verify_mip_feasible(
        &flugpl,
        res.primal.as_ref().unwrap(),
        &Tolerances::default()
    ));
    assert!(
        hook.calls.load(Ordering::Acquire) >= 1,
        "expected BcNodeHook to be invoked during B&B"
    );
    assert!(res.telemetry.nodes >= 1);
    assert!(res.telemetry.lp_iters > 0);
}

// =============================================================================
// 4. Soundness & Integration Regression Tests (#121 and #124)
// =============================================================================

#[test]
fn regression_mip_rel_gap_rcf_and_sb_never_overshoot_dual_bound() {
    // Case A: General MIP with true_opt = 100.0, root LP = 95.0, initial incumbent = 104.0,
    // and mip_rel_gap = 0.05 (so shared.node_cutoff() ~= 99.0476 < 100.0).
    // RCF, strong branching, and depth-0 global bound publications MUST use sound `domain_cutoff`
    // and NEVER let `dual_bound` overshoot `true_opt = 100.0`!
    //
    // Min 100*x0 + 101*x1 + 104*x2 + 10*y0 + 10*y1
    // s.t. x0 + x1 + x2 >= 1
    //      2*x0 + 2*y0 >= 1
    //      2*x1 + 2*y1 >= 1
    //      x0, x1, x2 in {0, 1}, y0, y1 in [0, 1] Cont
    // Wait: make fractional LP at ~95.0 with integer opt = 100.0:
    //   Min 100*x0 + 101*x1 + 104*x2 + 0*s
    //   s.t. 2*x0 + 2*x1 + 2*x2 >= 1.9  (LP gives x0=0.95 -> obj=95.0; any int needs sum >= 1 -> opt=100.0!)
    //        x0 + x1 + x2 <= 2
    // Plus 3 auxiliary binaries z0, z1, z2 with positive reduced costs + fractional coupling so
    // RCF & strong branching fire actively at depth 0!
    let mip = build_dense_mip(
        "rcf_gap_soundness",
        Sense::Min,
        &[
            vec![2.0, 2.0, 2.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        ],
        vec![RowSense::Ge, RowSense::Le, RowSense::Ge],
        vec![1.9, 2.0, 0.0],
        vec![0.0; 6],
        vec![1.0; 6],
        vec![100.0, 101.0, 104.0, 3.0, 4.0, 6.0],
        vec![VarType::Binary; 6],
    );

    let mut handoff = crate::BcRootHandoff::from_mip(mip.clone());
    handoff.initial_incumbent = Some((vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0], 104.0));

    for threads in [1usize, 4usize] {
        let mut bb_cfg = BbConfig::default();
        bb_cfg.threads = threads;
        bb_cfg.tolerances.mip_rel_gap = 0.05;
        bb_cfg.tolerances.mip_abs_gap = 0.0;
        let mut ncfg = BcNodeConfig::default();
        ncfg.enable_local_cuts = false; // Force branching + RCF + SB!
        let res = crate::solve_from_root(&handoff, bb_cfg, ncfg).unwrap();
        assert_eq!(res.status, MipStatus::Optimal);
        assert!(
            res.dual_bound <= 100.0 + 1e-6,
            "Case A ({threads}T) dual_bound {} overshot true_opt 100.0!",
            res.dual_bound
        );
        assert!(
            res.obj >= 100.0 - 1e-6,
            "Case A ({threads}T) obj {} beat true_opt 100.0!",
            res.obj
        );
        assert!(verify_mip_feasible(
            &mip,
            res.primal.as_ref().unwrap(),
            &Tolerances::default()
        ));
    }

    // Case B: Single-variable epigraph objective `Min z` (triggers `single_obj_col` +
    // `run_global_obj_refutation`!) with true_opt = 100.0, initial_incumbent = 104.0,
    // mip_rel_gap = 0.05.
    let epi_mip = build_dense_mip(
        "epi_gap_soundness",
        Sense::Min,
        &[
            vec![1.0, -100.0, -101.0, -104.0],
            vec![0.0, 2.0, 2.0, 2.0],
        ],
        vec![RowSense::Ge, RowSense::Ge],
        vec![0.0, 1.9],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![1000.0, 1.0, 1.0, 1.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
        ],
    );
    let mut epi_handoff = crate::BcRootHandoff::from_mip(epi_mip.clone());
    epi_handoff.initial_incumbent = Some((vec![104.0, 0.0, 0.0, 1.0], 104.0));

    for threads in [1usize, 4usize] {
        let mut bb_cfg = BbConfig::default();
        bb_cfg.threads = threads;
        bb_cfg.tolerances.mip_rel_gap = 0.05;
        bb_cfg.tolerances.mip_abs_gap = 0.0;
        let res = crate::solve_from_root(&epi_handoff, bb_cfg, BcNodeConfig::default()).unwrap();
        assert_eq!(res.status, MipStatus::Optimal);
        assert!(
            res.dual_bound <= 100.0 + 1e-6,
            "Case B ({threads}T) dual_bound {} overshot true_opt 100.0!",
            res.dual_bound
        );
        assert!(res.obj >= 100.0 - 1e-6);
        assert!(verify_mip_feasible(
            &epi_mip,
            res.primal.as_ref().unwrap(),
            &Tolerances::default()
        ));
    }
}

#[test]
fn regression_objective_granularity_and_epigraph_require_bit_exact_coeffs() {
    // Repro 2a: Min 1.0*x + 5e-13*y, x in {0,1} Bin, y in [1e12, 1e13] Cont.
    // True optimal = 0.5 (x=0, y=1e12). Must NOT treat 5e-13 as zero -> granularity None!
    let mut mip_2a = build_dense_mip(
        "repro_2a",
        Sense::Min,
        &[vec![1.0, 0.0]],
        vec![RowSense::Ge],
        vec![0.0],
        vec![0.0, 1e12],
        vec![1.0, 1e13],
        vec![1.0, 5e-13],
        vec![VarType::Binary, VarType::Continuous],
    );
    mip_2a.lp.ensure_csr();
    assert!(
        crate::evaluator::compute_objective_granularity(&mip_2a, mip_2a.n_rows()).is_none(),
        "Repro 2a: tiny nonzero continuous objective coeff 5e-13 must disable granularity"
    );
    let res_2a = solve_mip_bc(&mip_2a, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(res_2a.status, MipStatus::Optimal);
    assert_obj_close("repro_2a", res_2a.obj, 0.5, 1e-9);
    assert!(res_2a.dual_bound <= 0.5 + 1e-9);

    // Repro 2b: Min (1.0 + 5e-12)*x, x in [1e11, 1e11 + 1] Int.
    // True optimal = 1e11 + 0.5. Must NOT treat 1.0 + 5e-12 as exact integer!
    let mut mip_2b = build_dense_mip(
        "repro_2b",
        Sense::Min,
        &[vec![1.0]],
        vec![RowSense::Ge],
        vec![1e11],
        vec![1e11],
        vec![1e11 + 1.0],
        vec![1.0 + 5e-12],
        vec![VarType::Integer],
    );
    mip_2b.lp.ensure_csr();
    assert!(
        crate::evaluator::compute_objective_granularity(&mip_2b, mip_2b.n_rows()).is_none(),
        "Repro 2b: near-integer objective coeff 1.0 + 5e-12 must disable granularity"
    );
    let res_2b = solve_mip_bc(&mip_2b, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(res_2b.status, MipStatus::Optimal);
    assert_obj_close("repro_2b", res_2b.obj, 1e11 + 0.5, 1e-4);
    assert!(res_2b.dual_bound <= res_2b.obj + 1e-6);

    // Repro 2c: Min -z, z in [0, +inf) Cont, x in [1e12, 1e12] Int, (1.0 + 5e-13)*z - x <= 0.
    // True optimal: z = 1e12 / (1.0 + 5e-13) ~= 999_999_999_999.5, obj ~= -999_999_999_999.5.
    // Must NOT promote z to VarType::Integer (which would cut off z = ...999.5 to ...999.0)!
    let mut mip_2c = build_dense_mip(
        "repro_2c",
        Sense::Min,
        &[vec![1.0 + 5e-13, -1.0]],
        vec![RowSense::Le],
        vec![0.0],
        vec![0.0, 1e12],
        vec![f64::INFINITY, 1e12],
        vec![-1.0, 0.0],
        vec![VarType::Continuous, VarType::Integer],
    );
    mip_2c.lp.ensure_csr();
    let base_m = mip_2c.n_rows();
    crate::detect_epigraph_implied_integers(&mut mip_2c, base_m);
    assert_eq!(
        mip_2c.var_types[0],
        VarType::Continuous,
        "Repro 2c: near-unit coeff (1.0 + 5e-13) must NOT promote z to Integer"
    );
    assert!(
        crate::evaluator::compute_objective_granularity(&mip_2c, base_m).is_none(),
        "Repro 2c: near-unit coeff must disable epigraph granularity"
    );
    let res_2c = solve_mip_bc(&mip_2c, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(res_2c.status, MipStatus::Optimal);
    let expected_2c = -(1e12_f64 / (1.0 + 5e-13));
    assert!(
        (res_2c.obj - expected_2c).abs() <= 1e-3,
        "Repro 2c: got obj {} expected ~{} (must not truncate to -999999999999.0)",
        res_2c.obj,
        expected_2c
    );

    // Repro 2d: BcNodeHook injecting a valid continuous non-tight epigraph solution (z = 1.5)
    // on a MIP where z IS validly epigraph-promoted MUST be accepted via `verify_mip`!
    struct NonTightEpigraphHook;
    impl crate::BcNodeHook for NonTightEpigraphHook {
        fn on_node_batch(&self, _ctx: &crate::BcHookContext<'_>) -> Option<(Vec<f64>, f64)> {
            // z = 1.5 (non-integral, valid for Continuous z >= x0 + x1 with x0=1, x1=0)
            Some((vec![1.5, 1.0, 0.0], 1.5))
        }
    }
    let epi_hook_mip = build_dense_mip(
        "epi_hook_verify",
        Sense::Min,
        &[
            vec![1.0, -1.0, -1.0],
            vec![0.0, 2.0, 2.0],
        ],
        vec![RowSense::Ge, RowSense::Ge],
        vec![0.0, 1.5],
        vec![0.0, 0.0, 0.0],
        vec![10.0, 1.0, 1.0],
        vec![1.0, 0.0, 0.0],
        vec![VarType::Continuous, VarType::Binary, VarType::Binary],
    );
    let mut ncfg = BcNodeConfig::default();
    ncfg.enable_local_cuts = false;
    ncfg.enable_node_heuristics = false;
    ncfg.hook_node_batch_size = 1;
    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    let res_hook = crate::solve_mip_bc_with_hooks(
        &epi_hook_mip,
        bb_cfg,
        ncfg,
        crate::BcSolveHooks {
            node_hook: Some(Arc::new(NonTightEpigraphHook)),
            solution_hook: None,
        },
    )
    .unwrap();
    assert_eq!(res_hook.status, MipStatus::Optimal);
    assert_obj_close("epi_hook_verify", res_hook.obj, 1.0, 1e-9);
    assert!(
        res_hook.telemetry.hook_incumbents >= 1,
        "valid continuous non-tight epigraph hook candidate (z=1.5) must be accepted!"
    );
}

#[test]
fn regression_gcd_cuts_reject_near_integer_coefficients() {
    // Repro 3: (2.0 + 5e-12)*x + 2.0*y <= 3.0, x, y in [-1e12, 1e12 + 10] Int, Min -(x + y).
    // Feasible integer point: x = -1e12, y = 1e12 + 4 gives LHS = -5.0 + 8.0 = 3.0 <= 3.0
    // with x + y = 4 (obj = -4.0)!
    // If `separate_gcd_cuts` rounds `2.0 + 5e-12` to `2.0`, it emits `x + y <= 1`, cutting off
    // (-1e12, 1e12 + 4)!
    let mut mip = build_dense_mip(
        "repro_3_gcd",
        Sense::Min,
        &[vec![2.0 + 5e-12, 2.0]],
        vec![RowSense::Le],
        vec![3.0],
        vec![-1e12, -1e12],
        vec![1e12 + 10.0, 1e12 + 10.0],
        vec![-1.0, -1.0],
        vec![VarType::Integer, VarType::Integer],
    );
    mip.lp.ensure_csr();

    let feas_pt = [-1e12_f64, 1e12_f64 + 4.0];
    assert!(verify_mip_feasible(&mip, &feas_pt, &Tolerances::default()));

    // Directly test `separate_gcd_cuts` at fractional LP point `(-1e12, 1e12 + 4.0)` and `(-1e12, 1e12 + 3.5)`:
    let x_lp = [-1e12_f64, 1e12_f64 + 3.5];
    let cuts = crate::evaluator::separate_gcd_cuts(&mip, &x_lp, &mip.lp.lower, &mip.lp.upper, false);
    for c in &cuts {
        let mut lhs = 0.0;
        for (&idx, &coeff) in c.indices.iter().zip(c.coeffs.iter()) {
            lhs += coeff * feas_pt[idx as usize];
        }
        assert!(
            lhs <= c.rhs + 1e-6,
            "GCD cut {:?} violated valid feasible integer point {:?} (lhs={lhs} > rhs={})",
            c,
            feas_pt,
            c.rhs
        );
    }

    // End-to-end solve: optimal objective MUST be <= -4.0 (never cut off to -1.0)!
    let res = solve_mip_bc(&mip, BbConfig::exact(), BcNodeConfig::default()).unwrap();
    assert_eq!(res.status, MipStatus::Optimal);
    assert!(
        res.obj <= -3.99,
        "Repro 3: expected obj <= -4.0, got {} (valid optimum was cut off!)",
        res.obj
    );
    assert!(verify_mip_feasible(
        &mip,
        res.primal.as_ref().unwrap(),
        &Tolerances::default()
    ));
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_solve_from_root_base_rows_preserves_bball_epigraph_granularity() {
    use nm_core::{Cut, CutKind};
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

    // Reproduce #124 finding 1: `b-ball` handed to `solve_from_root` AFTER `nm-root` appends
    // fractional valid cuts involving the epigraph variable at `r >= base_n_rows`.
    let mut mip = load_mip("b-ball.mps.gz");
    mip.lp.ensure_csr();
    let orig_n_rows = mip.n_rows();

    // Find the objective column of `b-ball` and append a redundant fractional valid cut on it.
    let obj_col = mip
        .lp
        .obj
        .iter()
        .position(|&c| c != 0.0)
        .expect("b-ball has nonzero objective col");
    let dummy_frac_cut = Cut::new(
        vec![obj_col as u32],
        vec![0.3333333],
        1000.0,
        RowSense::Le,
        CutKind::Gmi,
    );

    let mut cut_mip = mip.clone();
    crate::append_cuts_to_mip_csc(&mut cut_mip, &[dummy_frac_cut]).unwrap();
    assert_eq!(cut_mip.n_rows(), orig_n_rows + 1);

    let gran = crate::evaluator::compute_objective_granularity(&cut_mip, orig_n_rows)
        .expect("b-ball granularity must still be detected when scanning base_n_rows");
    assert!(
        (gran.step - 0.5).abs() <= 1e-12,
        "expected b-ball granularity step 0.5, got {}",
        gran.step
    );

    let mut root_solver = DualSimplexSolver::new(&cut_mip.lp, DualSimplexConfig::default()).unwrap();
    let (_, root_sol) = root_solver.solve_with_status();

    let mut handoff = crate::BcRootHandoff::from_mip(cut_mip);
    handoff.base_n_rows = orig_n_rows;
    handoff.root_dual_bound = root_sol.obj;
    handoff.basis = root_sol.basis.clone();
    handoff.root_lp = Some(root_sol);

    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    let res = crate::solve_from_root(&handoff, bb_cfg, BcNodeConfig::default()).unwrap();
    assert_eq!(res.status, MipStatus::Optimal);
    assert_obj_close("b-ball_handoff_cuts", res.obj, -1.5, 1e-6);
    assert!(
        res.stats.nodes_evaluated <= 5,
        "b-ball regressed to {} nodes!",
        res.stats.nodes_evaluated
    );
    assert!(
        res.stats.solve_time_s < 1.0,
        "b-ball regressed to {:.3}s!",
        res.stats.solve_time_s
    );
}

#[test]
fn regression_leaf_iteration_limit_fallback_never_aborts_tree() {
    // Reproduce #124 finding 2: when Dual Simplex hits `IterationLimit` at a leaf node where
    // all integer variables are already fixed, clean logical-basis retry / leaf fallback MUST
    // resolve the leaf cleanly instead of returning `NodeOutcome::LimitReached` and aborting
    // the entire B&B tree with premature `MipStatus::Feasible` (`StopReason::EvaluatorLimit`)!
    let mip = load_mip("synthetic/syn_03_milp.mps");
    let mut ncfg = BcNodeConfig::default();
    ncfg.simplex.max_iterations = 1; // Deliberately force IterationLimit on warm solves!

    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 4;
    let res = solve_mip_bc(&mip, bb_cfg, ncfg).unwrap();
    assert_eq!(
        res.status,
        MipStatus::Optimal,
        "must not abort prematurely with EvaluatorLimit; got {:?}",
        res.status
    );
    assert_ne!(res.stats.stop_reason, nm_bb_tree::StopReason::EvaluatorLimit);
    assert!(verify_mip_feasible(
        &mip,
        res.primal.as_ref().unwrap(),
        &Tolerances::default()
    ));
}

#[test]
fn regression_obj_granularity_markshare2_positive_lp_noise_guard() {
    // 1. Direct unit check of `ObjGranularity::round_dual_bound` against positive `+1.36e-12`
    //    simplex noise (as observed on `markshare2` where true LP = 0.0).
    let unit_gran = crate::ObjGranularity {
        offset_min: 0.0,
        step: 1.0,
    };
    assert_eq!(
        unit_gran.round_dual_bound(1.3642420526593924e-12),
        0.0,
        "+1.36e-12 LP noise above 0.0 must NEVER round up to 1.0"
    );
    assert_eq!(
        unit_gran.round_dual_bound(5e-8),
        0.0,
        "noise within 1e-7 * (1 + |lb|) must stay at 0.0"
    );
    assert_eq!(
        unit_gran.round_dual_bound(1e-4),
        1.0,
        "genuinely fractional LP bound 1e-4 > 1e-7 must round up to 1.0"
    );
    assert_eq!(
        unit_gran.round_dual_bound(-16.0 + 1.3642420526593924e-12),
        -16.0,
        "+1.36e-12 LP noise above -16.0 must stay at -16.0"
    );
    assert_eq!(
        unit_gran.round_dual_bound(-16.0 - 1e-12),
        -16.0,
        "-1e-12 below -16.0 must round cleanly to -16.0"
    );
    // At huge magnitude (1e8) where 1e-7 * (1 + |lb|) >= 0.5 * step, return unrounded conservatively.
    let big_lb = 1e8 + 0.01;
    assert_eq!(unit_gran.round_dual_bound(big_lb), big_lb);

    // 2. End-to-end pure-integer minimization MIP with true optimal objective = 0.0 and
    //    adversarial +1.36e-12 noise injected in `BcRootHandoff::root_dual_bound`:
    //    MUST find exact optimal 0.0 and MUST NOT falsely round dual_bound to 1.0 or prune!
    let mip = build_dense_mip(
        "zero_opt_noise_guard",
        Sense::Min,
        &[
            vec![2.0, 2.0, 2.0],
            vec![1.0, 1.0, 1.0],
        ],
        vec![RowSense::Ge, RowSense::Le],
        vec![2.0, 2.0],
        vec![0.0; 3],
        vec![1.0; 3],
        vec![0.0, 1.0, 2.0],
        vec![VarType::Binary; 3],
    );
    let mut handoff = crate::BcRootHandoff::from_mip(mip.clone());
    handoff.root_dual_bound = 1.3642420526593924e-12;

    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    let res = crate::solve_from_root(&handoff, bb_cfg, BcNodeConfig::default()).unwrap();
    assert_eq!(res.status, MipStatus::Optimal);
    assert_obj_close("zero_opt_noise_guard", res.obj, 0.0, 1e-9);
    assert!(
        res.dual_bound <= 1e-9,
        "dual_bound {} falsely rounded above true optimal 0.0!",
        res.dual_bound
    );
    assert!(verify_mip_feasible(
        &mip,
        res.primal.as_ref().unwrap(),
        &Tolerances::default()
    ));
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_basis_with_weights_propagated_and_restored_on_tree_jumps() {
    use nm_bb_tree::{BbNode, NodeEvaluator, NodeOutcome};
    use nm_branching::StrongBranchOracle;
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

    // 1. Verify DualStrongBranchOracle::with_parent_weights restores exact parent DSE weights.
    let mip = load_mip("p0201.mps.gz");
    let mut solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (_, root_sol) = solver.solve_with_status();
    let snap = solver.basis_with_weights();
    assert_eq!(snap.weights.len(), mip.n_rows());
    assert!(snap.weights.iter().all(|w| w.is_finite() && *w > 0.0));

    {
        let mut oracle = crate::DualStrongBranchOracle::new(
            &mut solver,
            &mip.lp.lower,
            &mip.lp.upper,
            mip.lp.sense,
            root_sol.obj,
            f64::INFINITY,
            Tolerances::default(),
            &snap.basis,
        )
        .with_parent_weights(&snap.weights);
        for j in 0..mip.n_cols() {
            if mip.var_types[j].is_integral() && !Tolerances::default().is_integer(root_sol.primal[j])
            {
                let v = root_sol.primal[j];
                let _ = oracle.probe_bound_change(j, true, v.floor(), 16);
                let _ = oracle.probe_bound_change(j, false, v.ceil(), 16);
                break;
            }
        }
        oracle.finish();
    }
    assert_eq!(solver.dse_weights().len(), snap.weights.len());
    for (got, expected) in solver.dse_weights().iter().zip(snap.weights.iter()) {
        assert!(
            (got - expected).abs() <= 1e-12 * expected.abs().max(1.0),
            "DSE weight mismatch after oracle finish: got {got}, expected {expected}"
        );
    }

    // 2. Verify BcNodeEvaluator populates shared Arc<Vec<f64>> warm_dse_weights on emitted
    //    children and consumes them cleanly on non-plunge tree jumps!
    let mut ncfg = BcNodeConfig::default();
    ncfg.enable_local_cuts = false;
    let ctx = Arc::new(crate::BcSharedContext::new(mip.clone(), None, ncfg));
    let eval = crate::BcNodeEvaluator::new(0, Arc::clone(&ctx)).unwrap();

    // Run a tiny 1-node branch via BbEngine? Better: drive evaluator directly via 1-node BbEngine
    // or verify emitted children through a wrapper NodeEvaluator!
    let saw_shared_weights = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let saw_jump_with_weights = Arc::new(std::sync::atomic::AtomicBool::new(false));

    struct SpyEval {
        inner: crate::BcNodeEvaluator,
        last_id: u64,
        saw_shared_weights: Arc<std::sync::atomic::AtomicBool>,
        saw_jump_with_weights: Arc<std::sync::atomic::AtomicBool>,
    }

    impl NodeEvaluator for SpyEval {
        fn evaluate_node(
            &mut self,
            node: &BbNode,
            cutoff: f64,
            shared: &nm_bb_tree::SharedState,
        ) -> NodeOutcome {
            let is_jump = node.depth > 0 && node.parent_id != self.last_id;
            if is_jump && node.warm_dse_weights.is_some() {
                self.saw_jump_with_weights
                    .store(true, std::sync::atomic::Ordering::Release);
            }
            self.last_id = node.id;
            let outcome = self.inner.evaluate_node(node, cutoff, shared);
            if let NodeOutcome::Branch(ref children, _) = outcome {
                if children.len() == 2 {
                    if let (Some(ref w0), Some(ref w1)) =
                        (&children[0].warm_dse_weights, &children[1].warm_dse_weights)
                    {
                        if Arc::ptr_eq(w0, w1) && !w0.is_empty() && w0.iter().all(|v| v.is_finite())
                        {
                            self.saw_shared_weights
                                .store(true, std::sync::atomic::Ordering::Release);
                        }
                    }
                }
            }
            outcome
        }
    }

    let mut bb_cfg = BbConfig::exact();
    bb_cfg.threads = 1;
    bb_cfg.node_selection = nm_bb_tree::NodeSelectionPolicy::BestBound;
    bb_cfg.node_limit = Some(15);
    let root = BbNode::root_with_basis_and_weights(
        root_sol.obj,
        snap.basis,
        snap.weights,
    );
    let _res = nm_bb_tree::BbEngine::new(bb_cfg).solve_with_evaluators(
        root,
        vec![SpyEval {
            inner: eval,
            last_id: 0,
            saw_shared_weights: Arc::clone(&saw_shared_weights),
            saw_jump_with_weights: Arc::clone(&saw_jump_with_weights),
        }],
    );

    assert!(
        saw_shared_weights.load(std::sync::atomic::Ordering::Acquire),
        "BcNodeEvaluator must attach shared Arc<Vec<f64>> warm_dse_weights to sibling children"
    );
    assert!(
        saw_jump_with_weights.load(std::sync::atomic::Ordering::Acquire),
        "tree-jump nodes must receive warm_dse_weights"
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_swath1_wide_node_strict_deadline_compliance() {
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

    // Repro #169: wide model `swath1` (`884x6805`) handed via `BcRootHandoff` with a pre-solved
    // root LP and NO initial incumbent MUST NOT re-run un-budgeted root diving/FP2 or overrun
    // `time_limit` inside `BcNodeEvaluator`!
    let mut mip = load_mip("swath1.mps.gz");
    mip.lp.ensure_csr();
    let mut root_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (_, root_sol) = root_solver.solve_with_status();
    assert!(root_sol.obj.is_finite());

    let mut handoff = crate::BcRootHandoff::from_mip(mip);
    handoff.root_dual_bound = root_sol.obj;
    handoff.basis = root_sol.basis.clone();
    handoff.root_lp = Some(root_sol);
    handoff.initial_incumbent = None;

    let mut bb_cfg = BbConfig::default();
    bb_cfg.threads = 8;
    bb_cfg.time_limit = Some(Duration::from_secs(2));

    let t0 = std::time::Instant::now();
    let res = crate::solve_from_root(&handoff, bb_cfg, BcNodeConfig::default()).unwrap();
    let wall = t0.elapsed().as_secs_f64();

    assert!(
        wall <= 2.6,
        "swath1 8T tl=2.0s overran deadline: wall={wall:.3}s, nodes={}",
        res.stats.nodes_evaluated
    );
    assert!(
        res.dual_bound.is_finite() && res.dual_bound <= 379.072,
        "swath1 dual_bound invalid: {}",
        res.dual_bound
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn bench_w4b_node_throughput_and_teardown() {
    let instances: &[(&str, &str, u64)] = &[
        ("gen-ip054", "gen-ip054.mps.gz", 2),
        ("gen-ip002", "gen-ip002.mps.gz", 2),
        ("mas76", "mas76.mps.gz", 2),
        ("markshare_4_0", "markshare_4_0.mps.gz", 2),
        ("markshare2", "markshare2.mps.gz", 2),
        ("dcmulti", "dcmulti.mps.gz", 5),
    ];

    for &(name, file, secs) in instances {
        let mip = load_mip(file);
        let mut cfg = BbConfig::default();
        cfg.threads = 8;
        cfg.time_limit = Some(Duration::from_secs(secs));
        let t0 = std::time::Instant::now();
        let res = solve_mip_bc(&mip, cfg, BcNodeConfig::default()).unwrap();
        let wall = t0.elapsed().as_secs_f64();
        let nps = (res.stats.nodes_evaluated as f64) / res.stats.solve_time_s.max(1e-6);
        let overrun = (wall - (secs as f64)).max(0.0);
        eprintln!(
            "{name:<14} | 8T {:?} obj={:.4} dual={:.4} gap={:.4}% nodes={} nps={:.0}/s solve={:.3}s wall={:.3}s overrun={:.3}s",
            res.status,
            res.obj,
            res.dual_bound,
            res.gap * 100.0,
            res.stats.nodes_evaluated,
            nps,
            res.stats.solve_time_s,
            wall,
            overrun,
        );
    }
}
