//! End-to-end library, profile, polishing, and serialization tests for `native-milp`.

use std::path::PathBuf;

use nm_core::{MipStatus, Tolerances};
use nm_presolve::verify_mip_feasible;

use crate::{
    exact_eval_obj, exact_feasibility_metrics, load_mip_file, polish_original_primal,
    status_to_canonical, NativeMilpSolver, SolverConfig, SolverProfile,
};

fn bench_miplib_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("miplib")
}

#[test]
fn synthetic_suite_exact_match_1t_and_8t() {
    let cases: [(&str, MipStatus, Option<f64>); 10] = [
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
    for threads in [1usize, 8usize] {
        let mut cfg = SolverConfig::default();
        cfg.threads = threads;
        cfg.time_limit_s = Some(10.0);
        cfg.mip_rel_gap = 0.0;
        cfg.mip_abs_gap = 0.0;
        let solver = NativeMilpSolver::new(cfg);

        for (rel_path, expected_status, expected_obj) in &cases {
            let path = bench_miplib_dir().join(rel_path);
            let mip = load_mip_file(&path).expect("load synthetic MPS");
            let report = solver.solve(&mip).expect("solve synthetic");
            assert_eq!(
                report.status, *expected_status,
                "{rel_path} (T={threads}): expected {expected_status:?}, got {:?}",
                report.status
            );
            if let Some(ref_obj) = expected_obj {
                let obj = report.obj.expect("optimal must have obj");
                assert!(
                    (obj - ref_obj).abs() <= 1e-6 * (1.0 + ref_obj.abs()),
                    "{rel_path} (T={threads}): obj={obj} != ref={ref_obj}"
                );
                let primal = report.primal.as_ref().expect("optimal must have primal");
                verify_mip_feasible(&mip, primal, &tol)
                    .unwrap_or_else(|e| panic!("{rel_path} (T={threads}) infeasible: {e}"));
                let metrics = exact_feasibility_metrics(&mip, primal);
                assert!(
                    metrics.max_abs_viol() <= 1e-7,
                    "{rel_path} (T={threads}) drift {:?}",
                    metrics
                );
                let recomp = exact_eval_obj(&mip, primal);
                assert!((recomp - obj).abs() <= 1e-9 * (1.0 + obj.abs()));
            } else {
                assert!(
                    report.primal.is_none(),
                    "{rel_path} (T={threads}): non-primal status must not carry primal"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn all_five_strategy_profiles_solve_cleanly() {
    let path = bench_miplib_dir().join("flugpl.mps.gz");
    let mip = load_mip_file(&path).expect("load flugpl");
    let tol = Tolerances::default();

    for profile in [
        SolverProfile::Default,
        SolverProfile::CutsHeavy,
        SolverProfile::HeurHeavy,
        SolverProfile::FastTree,
        SolverProfile::BarrierRoot,
    ] {
        let mut cfg = SolverConfig::from_profile(profile);
        cfg.threads = 1;
        cfg.time_limit_s = Some(10.0);
        let solver = NativeMilpSolver::new(cfg);
        let report = solver.solve(&mip).expect("solve flugpl");
        assert_eq!(
            report.status,
            MipStatus::Optimal,
            "profile {} failed to prove optimal on flugpl",
            profile.as_str()
        );
        let obj = report.obj.expect("obj");
        assert!(
            (obj - 1_201_500.0).abs() <= 1e-4 * 1_201_500.0,
            "profile {} obj={obj} != 1201500",
            profile.as_str()
        );
        let primal = report.primal.as_ref().expect("primal");
        verify_mip_feasible(&mip, primal, &tol).expect("feasible");

        let summary_json = report.to_summary_json();
        assert!(summary_json.starts_with('{') && summary_json.ends_with('}'));
        assert!(summary_json.contains("\"status\":\"Optimal\""));
        assert!(summary_json.contains("\"parse_ms\":"));
        assert!(summary_json.contains("\"presolve_ms\":"));
        assert!(summary_json.contains("\"root_lp_ms\":"));
        assert!(summary_json.contains("\"root_cuts_ms\":"));
        assert!(summary_json.contains("\"root_heur_ms\":"));
        assert!(summary_json.contains("\"lns_ms\":"));
        assert!(summary_json.contains("\"bb_ms\":"));
        assert!(summary_json.contains("\"postsolve_ms\":"));
        assert!(summary_json.contains("\"total_ms\":"));
        assert!(summary_json.contains("\"restarts\":"));
        assert!(summary_json.contains("\"conflicts_learned\":"));

        let sol_json = report.to_solution_json();
        assert!(sol_json.contains("\"values\":{"));
        let sol_txt = report.to_sol_text();
        assert!(sol_txt.contains("=obj="));
        assert_eq!(status_to_canonical(report.status), "Optimal");
    }
}

#[test]
fn original_space_continuous_lp_polish_repairs_drift() {
    let path = bench_miplib_dir().join("synthetic/syn_03_milp.mps");
    let mip = load_mip_file(&path).expect("load syn_03");
    let solver = NativeMilpSolver::default();
    let report = solver.solve(&mip).expect("solve syn_03");
    assert_eq!(report.status, MipStatus::Optimal);
    let mut drifted = report.primal.expect("primal");

    // Inject numerical drift > 1e-5 into continuous variable(s) while keeping integers intact.
    for j in 0..mip.n_cols() {
        if !mip.var_types[j].is_integral() {
            drifted[j] += 5e-4;
        }
    }
    let before = exact_feasibility_metrics(&mip, &drifted);
    assert!(before.max_abs_viol() > 1e-7);

    let tol = Tolerances::default();
    let (repaired, obj, after, pol_used) =
        polish_original_primal(&mip, &drifted, &tol, true, Some(1.0))
            .expect("polish should repair continuous drift");
    assert!(pol_used);
    assert!(after.max_abs_viol() <= 1e-9, "after polish: {after:?}");
    assert!((obj - 23.5).abs() <= 1e-9);
    verify_mip_feasible(&mip, &repaired, &tol).expect("verified feasible");
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn tier1_core_miplib_exact_and_verified() {
    let cases: [(&str, f64); 8] = [
        ("gr4x6.mps.gz", 202.35),
        ("gt2.mps.gz", 21_166.0),
        ("f2gap40400.mps.gz", 20_772.0),
        ("flugpl.mps.gz", 1_201_500.0),
        ("b-ball.mps.gz", -1.5),
        ("opt1217.mps.gz", -16.0),
        ("khb05250.mps.gz", 106_940_226.0),
        ("p0201.mps.gz", 7_615.0),
    ];
    let tol = Tolerances::default();
    let mut cfg = SolverConfig::default();
    cfg.threads = 4;
    cfg.time_limit_s = Some(15.0);
    let solver = NativeMilpSolver::new(cfg);

    for (fname, ref_obj) in &cases {
        let path = bench_miplib_dir().join(fname);
        let report = solver.solve_file(&path).expect("solve file");
        assert_eq!(
            report.status,
            MipStatus::Optimal,
            "{fname} did not reach Optimal: {:?}",
            report.status
        );
        let obj = report.obj.expect("obj");
        assert!(
            (obj - ref_obj).abs() <= 1e-4 * (1.0 + ref_obj.abs()),
            "{fname}: obj={obj} != ref={ref_obj}"
        );
        let dual = report.dual_bound.expect("dual_bound");
        assert!(
            dual <= obj + 1e-6 * (1.0 + obj.abs()),
            "{fname}: dual={dual} > obj={obj}"
        );
        let mip = load_mip_file(&path).expect("reload");
        let primal = report.primal.as_ref().expect("primal");
        verify_mip_feasible(&mip, primal, &tol).expect("feasible");
    }
}

#[test]
fn profile_parser_handles_all_variants() {
    assert_eq!(SolverProfile::from_str_name("default"), Some(SolverProfile::Default));
    assert_eq!(SolverProfile::from_str_name("cuts-heavy"), Some(SolverProfile::CutsHeavy));
    assert_eq!(SolverProfile::from_str_name("heur_heavy"), Some(SolverProfile::HeurHeavy));
    assert_eq!(SolverProfile::from_str_name("FAST-TREE"), Some(SolverProfile::FastTree));
    assert_eq!(SolverProfile::from_str_name("barrier-root"), Some(SolverProfile::BarrierRoot));
    assert_eq!(SolverProfile::from_str_name("nonexistent"), None);
}

#[test]
fn mid_tree_restart_disabled_below_two_percent_gap() {
    let mut cfg = SolverConfig::default();
    cfg.sync_subconfigs();
    assert!(
        cfg.restart_policy.near_solved_gap_tol >= 0.02 - 1e-12,
        "mid-tree restart near_solved_gap_tol should be >= 2%, got {}",
        cfg.restart_policy.near_solved_gap_tol
    );
    assert_eq!(cfg.max_root_restarts, 8);
    assert!((cfg.root_restart_time_cap_s - 1.5).abs() < 1e-12);
}

#[test]
fn cascading_root_rcf_restart_exactness_min_max_and_offset() {
    use nm_core::{CscMatrix, LpProblem, MipProblem, RowSense, Sense, Triplet, VarType};
    use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};

    use crate::solver::{apply_standalone_rcf, strip_cuts_to_base_mip};

    let tol = Tolerances::default();

    // Build a coupled fixed-charge style MILP with 40 binaries + 40 continuous VUB vars where
    // 25 expensive binaries have high reduced costs (triggering RCF >= 15 fixings!) while 15
    // cheap binaries compete over a knapsack/capacity constraint with nonzero obj_offset.
    let build_rcf_mip = |sense: Sense, obj_offset: f64| -> MipProblem {
        let n_bin = 40usize;
        let n_cont = 40usize;
        let n = n_bin + n_cont;
        let mut obj = vec![0.0; n];
        let mut lower = vec![0.0; n];
        let mut upper = vec![1.0; n];
        let mut var_types = Vec::with_capacity(n);
        for j in 0..n_bin {
            var_types.push(VarType::Binary);
            // 15 cheap binaries (cost 10..24), 25 expensive binaries (cost 500..740).
            let c = if j < 15 {
                10.0 + (j as f64)
            } else {
                500.0 + 10.0 * ((j - 15) as f64)
            };
            obj[j] = match sense {
                Sense::Min => c,
                Sense::Max => -c,
            };
        }
        for j in 0..n_cont {
            var_types.push(VarType::Continuous);
            lower[n_bin + j] = 0.0;
            upper[n_bin + j] = 10.0;
            obj[n_bin + j] = match sense {
                Sense::Min => 1.0,
                Sense::Max => -1.0,
            };
        }

        let mut triplets = Vec::new();
        let mut row_sense = Vec::new();
        let mut rhs = Vec::new();
        let mut range_val = Vec::new();

        // Row 0: demand sum_j y_j >= 43.0 (requires at least 5 binaries since each y_j <= 10*x_j).
        for j in 0..n_cont {
            triplets.push(Triplet::new(0, (n_bin + j) as u32, 1.0));
        }
        row_sense.push(RowSense::Ge);
        rhs.push(43.0);
        range_val.push(0.0);

        // Row 1: coupling sum_{j=0..15} (1 + (j % 3)) x_j + sum_{j>=15} x_j >= 7
        for j in 0..n_bin {
            let w = if j < 15 { 1.0 + ((j % 3) as f64) } else { 1.0 };
            triplets.push(Triplet::new(1, j as u32, w));
        }
        row_sense.push(RowSense::Ge);
        rhs.push(7.0);
        range_val.push(0.0);

        // Rows 2..42: VUB rows y_j - 10 * x_j <= 0
        for j in 0..n_bin {
            let r = (2 + j) as u32;
            triplets.push(Triplet::new(r, (n_bin + j) as u32, 1.0));
            triplets.push(Triplet::new(r, j as u32, -10.0));
            row_sense.push(RowSense::Le);
            rhs.push(0.0);
            range_val.push(0.0);
        }

        let m = row_sense.len();
        let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
        let mut lp = LpProblem {
            name: format!("rcf_cascade_{sense:?}"),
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
        lp.ensure_csr();
        MipProblem::new(lp, var_types).unwrap()
    };

    for (sense, offset) in [(Sense::Min, 123.5), (Sense::Max, -77.25)] {
        let mip = build_rcf_mip(sense, offset);

        // 1. Direct unit check on `apply_standalone_rcf` and `strip_cuts_to_base_mip`.
        let mut rcf_mip = mip.clone();
        let mut ds = DualSimplexSolver::new(&rcf_mip.lp, DualSimplexConfig::default()).unwrap();
        let (ds_st, lp_sol) = ds.solve_with_status();
        assert_eq!(ds_st, DualStatus::Optimal);
        let basis = ds.basis();
        // A valid feasible solution picks cheap binaries {0,1,2,3,4} -> sum x_cost = 60, y=43 -> raw = 103.
        let feasible_inc_obj = match sense {
            Sense::Min => offset + 103.0,
            Sense::Max => offset - 103.0,
        };
        let (bt, vf) = apply_standalone_rcf(&mut rcf_mip, &lp_sol, &basis, feasible_inc_obj, &tol);
        assert!(
            vf >= 20,
            "{sense:?}: expected standalone RCF to fix >= 20 expensive binaries, fixed {vf} (bt={bt})"
        );
        let stripped = strip_cuts_to_base_mip(&rcf_mip, 10);
        assert_eq!(stripped.n_rows(), 10);
        assert_eq!(stripped.n_cols(), rcf_mip.n_cols());
        assert_eq!(stripped.lp.upper, rcf_mip.lp.upper);
        assert_eq!(stripped.lp.obj_offset, offset);

        // 2. End-to-end solve with cascading root restarts enabled vs disabled: exact match!
        let mut cfg_on = SolverConfig::default();
        cfg_on.threads = 2;
        cfg_on.time_limit_s = Some(10.0);
        cfg_on.mip_rel_gap = 0.0;
        cfg_on.mip_abs_gap = 0.0;
        cfg_on.enable_restarts = true;
        cfg_on.max_root_restarts = 8;

        let mut cfg_off = cfg_on.clone();
        cfg_off.enable_restarts = false;
        cfg_off.max_root_restarts = 0;

        let rep_on = NativeMilpSolver::new(cfg_on).solve(&mip).expect("solve on");
        let rep_off = NativeMilpSolver::new(cfg_off).solve(&mip).expect("solve off");

        assert_eq!(rep_on.status, MipStatus::Optimal, "{sense:?} on failed");
        assert_eq!(rep_off.status, MipStatus::Optimal, "{sense:?} off failed");

        let obj_on = rep_on.obj.expect("obj_on");
        let obj_off = rep_off.obj.expect("obj_off");
        assert!(
            (obj_on - obj_off).abs() <= 1e-7 * (1.0 + obj_off.abs()),
            "{sense:?}: cascading RCF obj={obj_on} != baseline obj={obj_off}"
        );

        let dual_on = rep_on.dual_bound.expect("dual_on");
        match sense {
            Sense::Min => assert!(
                dual_on <= obj_on + 1e-7 * (1.0 + obj_on.abs()),
                "Min dual overshoot: dual={dual_on} > obj={obj_on}"
            ),
            Sense::Max => assert!(
                dual_on >= obj_on - 1e-7 * (1.0 + obj_on.abs()),
                "Max dual overshoot: dual={dual_on} < obj={obj_on}"
            ),
        }

        let primal_on = rep_on.primal.as_ref().expect("primal_on");
        verify_mip_feasible(&mip, primal_on, &tol).expect("original feasibility");
        let metrics = exact_feasibility_metrics(&mip, primal_on);
        assert!(metrics.max_abs_viol() <= 1e-7, "drift: {metrics:?}");
        let recomp = exact_eval_obj(&mip, primal_on);
        assert!((recomp - obj_on).abs() <= 1e-8 * (1.0 + obj_on.abs()));
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn dcmulti_and_p200x1188c_cascading_rcf_and_postsolve_exactness() {
    let tol = Tolerances::default();

    // 1. dcmulti across 1T and 8T (Default): exact gap closure, verified original
    //    feasibility, and ZERO dual-bound overshoot above 188182.0.
    let dcmulti_path = bench_miplib_dir().join("dcmulti.mps.gz");
    let dcmulti_mip = load_mip_file(&dcmulti_path).expect("load dcmulti");
    for threads in [1usize, 8usize] {
        let mut cfg = SolverConfig::from_profile(SolverProfile::Default);
        cfg.threads = threads;
        cfg.time_limit_s = Some(15.0);
        let rep = NativeMilpSolver::new(cfg)
            .solve(&dcmulti_mip)
            .expect("solve dcmulti");
        assert_eq!(
            rep.status,
            MipStatus::Optimal,
            "dcmulti Default T={threads} status={:?} obj={:?} db={:?} gap={:?}",
            rep.status,
            rep.obj,
            rep.dual_bound,
            rep.gap
        );
        let obj = rep.obj.expect("obj");
        let db = rep.dual_bound.expect("dual_bound");
        let gap = rep.gap.expect("gap");
        assert!(
            gap <= 1e-4 + 1e-7,
            "dcmulti Default T={threads}: Optimal claimed with gap={gap}"
        );
        assert!(
            (obj - 188_182.0).abs() <= 1.1e-4 * 188_182.0,
            "dcmulti Default T={threads}: obj={obj} != 188182"
        );
        assert!(
            db <= 188_182.0 + 1e-4 * 188_182.0,
            "dcmulti Default T={threads}: dual overshoot db={db} > 188182"
        );
        let primal = rep.primal.as_ref().expect("primal");
        verify_mip_feasible(&dcmulti_mip, primal, &tol).expect("feasible");
    }

    // 2. p200x1188c: cascading root RCF restarts close to proven Optimal 15078 cleanly!
    let p200_path = bench_miplib_dir().join("p200x1188c.mps.gz");
    let p200_mip = load_mip_file(&p200_path).expect("load p200x1188c");
    let mut cfg = SolverConfig::default();
    cfg.threads = 4;
    cfg.time_limit_s = Some(15.0);
    let rep = NativeMilpSolver::new(cfg)
        .solve(&p200_mip)
        .expect("solve p200x1188c");
    assert_eq!(
        rep.status,
        MipStatus::Optimal,
        "p200x1188c failed Optimal: {:?} obj={:?} db={:?}",
        rep.status,
        rep.obj,
        rep.dual_bound
    );
    let obj = rep.obj.expect("obj");
    let db = rep.dual_bound.expect("db");
    assert!(
        (obj - 15_078.0).abs() <= 1.1e-4 * 15_078.0,
        "p200x1188c: obj={obj} != 15078"
    );
    assert!(
        db <= 15_078.0 + 1e-4 * 15_078.0,
        "p200x1188c: dual overshoot db={db} > 15078"
    );
    assert!(
        rep.telemetry.restarts >= 1,
        "p200x1188c: expected cascading root RCF restarts >= 1, got {}",
        rep.telemetry.restarts
    );
    let primal = rep.primal.as_ref().expect("primal");
    verify_mip_feasible(&p200_mip, primal, &tol).expect("p200x1188c feasible");
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn eil33_2_strict_deadline_compliance_1t_and_8t() {
    let path = bench_miplib_dir().join("eil33-2.mps.gz");
    let mip = load_mip_file(&path).expect("load eil33-2");
    let tol = Tolerances::default();

    for threads in [1usize, 8usize] {
        let mut cfg = SolverConfig::default();
        cfg.threads = threads;
        cfg.time_limit_s = Some(5.0);
        let t0 = std::time::Instant::now();
        let rep = NativeMilpSolver::new(cfg).solve(&mip).expect("solve eil33-2");
        let wall_s = t0.elapsed().as_secs_f64();
        assert!(
            wall_s <= 5.5,
            "eil33-2 T={threads} tl=5.0s overran deadline: wall={wall_s:.3}s lns_ms={:.1}",
            rep.telemetry.timings.lns_ms
        );
        if let Some(ref primal) = rep.primal {
            verify_mip_feasible(&mip, primal, &tol).expect("eil33-2 primal feasible");
        }
        if let Some(db) = rep.dual_bound {
            assert!(
                db <= 934.008 + 1e-2,
                "eil33-2 T={threads} dual bound overshoot: {db}"
            );
        }
    }
}

#[test]
fn crossed_bounds_and_empty_integer_domains_return_infeasible_not_error() {
    use nm_mps::parse_mps;
    use crate::mps_to_mip;

    // 1. Crossed continuous bounds (LO 3, UP 2) via MPS -> mps_to_mip -> solve.
    let crossed_mps = "\
NAME CROSSED
ROWS
 N  obj
 L  r1
COLUMNS
    x         obj       -1
    x         r1        1
RHS
    R         r1        100
BOUNDS
 LO B         x         3
 UP B         x         2
ENDATA
";
    let parsed_crossed = parse_mps(crossed_mps).expect("MPS parse should accept crossed bounds");
    let mip_crossed = mps_to_mip(&parsed_crossed).expect("mps_to_mip should accept crossed bounds");
    let solver = NativeMilpSolver::default();
    let rep_crossed = solver
        .solve(&mip_crossed)
        .expect("crossed bounds must return Ok(Infeasible), not Err");
    assert_eq!(rep_crossed.status, MipStatus::Infeasible);
    assert!(rep_crossed.obj.is_none());
    assert!(rep_crossed.primal.is_none());
    assert_eq!(status_to_canonical(rep_crossed.status), "Infeasible");

    // 2. Empty integer domain (integer x in [2.2, 2.8]) via MPS -> mps_to_mip -> solve.
    let empty_int_mps = "\
NAME EMPTYINT
ROWS
 N  obj
 L  r1
COLUMNS
    M1        'MARKER'                 'INTORG'
    x         obj       -1
    x         r1        1
    M2        'MARKER'                 'INTEND'
RHS
    R         r1        100
BOUNDS
 LO B         x         2.2
 UP B         x         2.8
ENDATA
";
    let parsed_empty = parse_mps(empty_int_mps).expect("MPS parse should accept [2.2, 2.8]");
    let mip_empty = mps_to_mip(&parsed_empty).expect("mps_to_mip should accept [2.2, 2.8]");
    let rep_empty = solver
        .solve(&mip_empty)
        .expect("empty integer domain must return Ok(Infeasible), not Err");
    assert_eq!(rep_empty.status, MipStatus::Infeasible);
    assert!(rep_empty.obj.is_none());
    assert!(rep_empty.primal.is_none());

    // 3. Crossed integer bounds (LO 5, UP 2) and fixed fractional integer (FX 2.5) via solve_file.
    let tmp_dir = std::env::temp_dir().join("native_milp_infeas_bounds_test");
    std::fs::create_dir_all(&tmp_dir).expect("create temp dir");
    let crossed_path = tmp_dir.join("crossed.mps");
    let empty_path = tmp_dir.join("empty_int.mps");
    let fixed_frac_path = tmp_dir.join("fixed_frac.mps");
    std::fs::write(&crossed_path, crossed_mps).expect("write crossed.mps");
    std::fs::write(&empty_path, empty_int_mps).expect("write empty_int.mps");
    std::fs::write(
        &fixed_frac_path,
        "\
NAME FIXFRAC
ROWS
 N  obj
 L  r1
COLUMNS
    M1        'MARKER'                 'INTORG'
    x         obj       1
    x         r1        1
    M2        'MARKER'                 'INTEND'
RHS
    R         r1        10
BOUNDS
 FX B         x         2.5
ENDATA
",
    )
    .expect("write fixed_frac.mps");

    for p in [&crossed_path, &empty_path, &fixed_frac_path] {
        let rep = solver
            .solve_file(p)
            .unwrap_or_else(|e| panic!("solve_file({}) returned Err: {e}", p.display()));
        assert_eq!(
            rep.status,
            MipStatus::Infeasible,
            "{} expected Infeasible, got {:?}",
            p.display(),
            rep.status
        );
        assert!(rep.primal.is_none());
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn optimal_status_strictly_enforces_requested_mip_rel_gap_no_overshoot() {
    use nm_core::{compute_mip_gap, Sense};
    use crate::solver::{is_gap_closed_orig, resolve_final_mip_status};

    let mut tol = Tolerances::default();
    tol.mip_rel_gap = 1e-4;
    tol.mip_abs_gap = 1e-6;

    // Case 1: swath1-style overshoot: gap = 1.00001e-4 > requested 1e-4 (obj = 100.0).
    let obj_min = 100.0;
    let overshoot_gap = 1.00001e-4;
    let db_overshoot_min = obj_min * (1.0 - overshoot_gap);
    let actual_gap_min = compute_mip_gap(obj_min, db_overshoot_min, Sense::Min);
    assert!(actual_gap_min > tol.mip_rel_gap);
    assert!(
        !is_gap_closed_orig(Sense::Min, obj_min, db_overshoot_min, &tol),
        "gap={actual_gap_min} > 1e-4 must NOT be considered closed"
    );
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(obj_min),
            db_overshoot_min,
            true,
            &tol,
        ),
        MipStatus::Feasible,
        "solution at gap=1.00001e-4 vs requested 1e-4 must NOT be accepted as Optimal"
    );

    // Case 2: tiny overshoot gap = requested_gap + 1e-9 (Min & Max).
    let tiny_overshoot = tol.mip_rel_gap + 1e-9;
    let db_tiny_min = 1000.0 * (1.0 - tiny_overshoot);
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(1000.0),
            db_tiny_min,
            true,
            &tol,
        ),
        MipStatus::Feasible,
        "Min gap = requested_gap + 1e-9 must NOT be accepted as Optimal"
    );
    let db_tiny_max = 1000.0 * (1.0 + tiny_overshoot);
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Max,
            Some(1000.0),
            db_tiny_max,
            true,
            &tol,
        ),
        MipStatus::Feasible,
        "Max gap = requested_gap + 1e-9 must NOT be accepted as Optimal"
    );

    // Case 3: strictly within requested_gap IS accepted as Optimal (Min & Max).
    let within_gap = 0.9999e-4;
    let db_ok_min = 1000.0 * (1.0 - within_gap);
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(1000.0),
            db_ok_min,
            true,
            &tol,
        ),
        MipStatus::Optimal
    );
    let db_ok_max = 1000.0 * (1.0 + within_gap);
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Max,
            Some(1000.0),
            db_ok_max,
            true,
            &tol,
        ),
        MipStatus::Optimal
    );

    // Case 4: small nonzero requested gap (1e-8) strictly rejects 1e-8 + 1e-9 overshoot;
    // exact zero gap (0.0, 0.0) rejects 1e-6 > tol.opt while accepting irreducible LP noise
    // (<= tol.opt) on a tree-exhausted Optimal proof.
    let mut tight_tol = Tolerances::default();
    tight_tol.mip_rel_gap = 1e-8;
    tight_tol.mip_abs_gap = 0.0;
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(1e6),
            1e6 * (1.0 - (1e-8 + 1e-9)),
            true,
            &tight_tol,
        ),
        MipStatus::Feasible
    );

    let mut exact_tol = Tolerances::default();
    exact_tol.mip_rel_gap = 0.0;
    exact_tol.mip_abs_gap = 0.0;
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(1e6),
            1e6 * (1.0 - 1e-6),
            true,
            &exact_tol,
        ),
        MipStatus::Feasible
    );
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::Optimal,
            Sense::Min,
            Some(3179.75),
            3179.7499936257873,
            true,
            &exact_tol,
        ),
        MipStatus::Optimal
    );
    assert_eq!(
        resolve_final_mip_status(
            MipStatus::TimeLimit,
            Sense::Min,
            Some(3179.75),
            3179.7499936257873,
            true,
            &exact_tol,
        ),
        MipStatus::TimeLimit
    );

    // Case 5: BbEngine inward gap tolerances prevent float ULP / obj_shift overshoot
    // so pruned nodes strictly satisfy original-space `is_gap_closed_orig`.
    let bb_tol = crate::solver::compute_bb_gap_tolerances(&tol, 0.0, Some(106_940_226.0), None);
    assert!(bb_tol.mip_rel_gap < tol.mip_rel_gap);
    assert!(bb_tol.mip_rel_gap >= tol.mip_rel_gap * 0.9998);
    assert!(bb_tol.mip_abs_gap < tol.mip_abs_gap);
    // Shifted coordinates where |inc_red| > |inc_orig| shrink bb mip_rel_gap proportionally.
    let bb_shifted = crate::solver::compute_bb_gap_tolerances(&tol, -900.0, Some(100.0), None);
    assert!(bb_shifted.mip_rel_gap <= tol.mip_rel_gap * 0.1);
    // Exact zero gap stays zero.
    let bb_exact = crate::solver::compute_bb_gap_tolerances(&exact_tol, -900.0, Some(100.0), None);
    assert_eq!(bb_exact.mip_rel_gap, 0.0);
    assert_eq!(bb_exact.mip_abs_gap, 0.0);
}

#[test]
fn reduction_loop_cap_with_stale_primal_never_falsely_prunes_optimal() {
    use nm_core::{CscMatrix, LpProblem, MipProblem, RowSense, Sense, Triplet, VarType};

    // Multi-row binary set-partitioning-like MIP where strong branching produces domain
    // reductions; setting `max_node_reduction_loops = 0` exercises `branch_after_loop_cap`
    // immediately on every reduction without re-solving the LP.
    let n = 16usize;
    let obj: Vec<f64> = (0..n).map(|j| 10.0 + 1.37 * (j as f64) + ((j * 7) % 5) as f64).collect();
    let lower = vec![0.0; n];
    let upper = vec![1.0; n];
    let var_types = vec![VarType::Binary; n];
    let mut triplets = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();
    let mut range_val = Vec::new();
    // 4 covering/partitioning rows with overlapping subsets
    let subsets: [&[usize]; 4] = [
        &[0, 1, 2, 3, 4, 8, 12],
        &[2, 3, 4, 5, 6, 9, 13],
        &[4, 5, 6, 7, 10, 11, 14],
        &[0, 6, 7, 8, 9, 10, 15],
    ];
    for (r, cols) in subsets.iter().enumerate() {
        for &c in *cols {
            triplets.push(Triplet::new(r as u32, c as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
        range_val.push(0.0);
    }
    // Additional cardinality / knapsack cut forcing branching
    for j in 0..n {
        let w = 1.0 + ((j * 3) % 4) as f64;
        triplets.push(Triplet::new(4, j as u32, w));
    }
    row_sense.push(RowSense::Ge);
    rhs.push(5.0);
    range_val.push(0.0);

    let csc = CscMatrix::from_triplets(row_sense.len(), n, &triplets).unwrap();
    let mut lp = LpProblem {
        name: "loop_cap_soundness".to_string(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..5).map(|i| format!("r{i}")).collect(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(lp, var_types).unwrap();

    // Baseline exact solve with normal loop cap.
    let mut cfg_ref = SolverConfig::default();
    cfg_ref.threads = 1;
    cfg_ref.mip_rel_gap = 0.0;
    cfg_ref.mip_abs_gap = 0.0;
    cfg_ref.enable_restarts = false;
    let rep_ref = NativeMilpSolver::new(cfg_ref).solve(&mip).expect("ref solve");
    assert_eq!(rep_ref.status, MipStatus::Optimal);
    let ref_obj = rep_ref.obj.expect("ref obj");

    // Stress solve with `max_node_reduction_loops = 0` and propagation disabled (maximum
    // loop-cap fallback triggers on stale primal).
    let mut cfg_cap0 = SolverConfig::default();
    cfg_cap0.threads = 4;
    cfg_cap0.mip_rel_gap = 0.0;
    cfg_cap0.mip_abs_gap = 0.0;
    cfg_cap0.enable_restarts = false;
    cfg_cap0.node.max_node_reduction_loops = 0;
    cfg_cap0.node.enable_propagation = false;
    let rep_cap0 = NativeMilpSolver::new(cfg_cap0)
        .solve(&mip)
        .expect("cap0 solve");
    assert_eq!(rep_cap0.status, MipStatus::Optimal);
    let cap0_obj = rep_cap0.obj.expect("cap0 obj");
    let cap0_db = rep_cap0.dual_bound.expect("cap0 db");
    assert!(
        (cap0_obj - ref_obj).abs() <= 1e-7 * (1.0 + ref_obj.abs()),
        "cap0_obj={cap0_obj} != ref_obj={ref_obj}"
    );
    assert!(
        cap0_db <= ref_obj + 1e-7 * (1.0 + ref_obj.abs()),
        "dual bound overshoot: cap0_db={cap0_db} > ref_obj={ref_obj}"
    );
}
