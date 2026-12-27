use std::path::PathBuf;

use nm_core::{
    Basis, BasisStatus, CscMatrix, Cut, CutKind, LpProblem, LpSolution, LpStatus, MipProblem,
    RowSense, Sense, Triplet, VarType,
};
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense};
use nm_presolve::{PresolveConfig, PresolveStatus, presolve};

use crate::{
    CrashMode, DualSimplexConfig, DualSimplexSolver, DualStatus, PricingStrategy, solve_lp,
};

fn bench_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("miplib")
}

/// Converts an `nm_mps::MpsProblem` directly into an `nm_core::LpProblem` (LP relaxation).
fn mps_to_lp(mps: &MpsProblem) -> LpProblem {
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

    LpProblem {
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
    }
}

fn load_lp(rel_path: &str) -> LpProblem {
    let path = bench_root().join(rel_path);
    let mps = MpsProblem::from_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    mps_to_lp(&mps)
}

/// Verifies primal feasibility, dual feasibility, objective accuracy, and KKT optimality.
fn assert_lp_optimal_kkt(lp: &LpProblem, sol: &LpSolution, expected_obj: f64, tol: f64) {
    assert_eq!(
        sol.status,
        LpStatus::Optimal,
        "{}: expected Optimal, got {:?}",
        lp.name,
        sol.status
    );
    let obj_scale = expected_obj.abs().max(1.0);
    assert!(
        (sol.obj - expected_obj).abs() <= tol * obj_scale,
        "{}: obj mismatch got {:.10}, expected {:.10} (diff={:.3e})",
        lp.name,
        sol.obj,
        expected_obj,
        (sol.obj - expected_obj).abs()
    );

    let eval = lp.eval_obj(&sol.primal);
    assert!(
        (eval - sol.obj).abs() <= 1e-6 * obj_scale,
        "{}: eval_obj {:.10} != sol.obj {:.10}",
        lp.name,
        eval,
        sol.obj
    );

    let p_tol = 1e-5;
    for j in 0..lp.n_cols() {
        let xj = sol.primal[j];
        assert!(
            xj >= lp.lower[j] - p_tol && xj <= lp.upper[j] + p_tol,
            "{}: col {j} primal {xj} outside [{}, {}]",
            lp.name,
            lp.lower[j],
            lp.upper[j]
        );
    }

    let acts = lp.eval_row_activities(&sol.primal);
    for i in 0..lp.n_rows() {
        let (lo, hi) = lp.row_bounds(i);
        let a = acts[i];
        let r_scale = lo.abs().min(hi.abs());
        let r_tol = p_tol * if r_scale.is_finite() { r_scale.max(1.0) } else { 1.0 };
        assert!(
            a >= lo - r_tol && a <= hi + r_tol,
            "{}: row {i} activity {a} outside [{lo}, {hi}]",
            lp.name
        );
    }

    let mut aty = vec![0.0; lp.n_cols()];
    lp.csc.mul_transpose_vec(&sol.dual, &mut aty);
    let sign = lp.sense.sign();
    let d_tol = 1e-4;
    for j in 0..lp.n_cols() {
        let rc_expected = lp.obj[j] - aty[j];
        let rc_scale = lp.obj[j].abs().max(aty[j].abs()).max(1.0);
        assert!(
            (sol.reduced_costs[j] - rc_expected).abs() <= 1e-5 * rc_scale,
            "{}: col {j} rc mismatch got {}, expected {}",
            lp.name,
            sol.reduced_costs[j],
            rc_expected
        );
        let d_min = sign * rc_expected;
        let xj = sol.primal[j];
        let at_lo = lp.lower[j].is_finite() && (xj - lp.lower[j]).abs() <= 1e-4;
        let at_hi = lp.upper[j].is_finite() && (xj - lp.upper[j]).abs() <= 1e-4;
        if !at_lo && !at_hi {
            assert!(
                d_min.abs() <= d_tol * rc_scale,
                "{}: interior col {j} (x={xj} in [{}, {}]) has nonzero rc {d_min}",
                lp.name,
                lp.lower[j],
                lp.upper[j]
            );
        } else if at_lo && !at_hi {
            assert!(
                d_min >= -d_tol * rc_scale,
                "{}: col {j} at lower bound has negative min-rc {d_min}",
                lp.name
            );
        } else if at_hi && !at_lo {
            assert!(
                d_min <= d_tol * rc_scale,
                "{}: col {j} at upper bound has positive min-rc {d_min}",
                lp.name
            );
        }
    }
}

#[test]
fn synthetic_all_10_lp_relaxations() {
    let cases: &[(&str, LpStatus, f64)] = &[
        ("synthetic/syn_01_pure_lp.mps", LpStatus::Optimal, 6.6),
        ("synthetic/syn_02_pure_ip.mps", LpStatus::Optimal, -24.0),
        ("synthetic/syn_03_milp.mps", LpStatus::Optimal, 22.5),
        ("synthetic/syn_04_objsense_max.mps", LpStatus::Optimal, 24.0),
        ("synthetic/syn_05_ranges.mps", LpStatus::Optimal, -1.0),
        ("synthetic/syn_06_bounds.mps", LpStatus::Optimal, -17.9),
        ("synthetic/syn_07_infeasible_lp.mps", LpStatus::Infeasible, f64::NAN),
        ("synthetic/syn_08_infeasible_mip.mps", LpStatus::Optimal, 1.5),
        ("synthetic/syn_09_unbounded_lp.mps", LpStatus::Unbounded, f64::NAN),
        ("synthetic/syn_10_beale_cycling.mps", LpStatus::Optimal, -1.25),
    ];

    for &(rel, exp_status, exp_obj) in cases {
        let lp = load_lp(rel);
        let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
        let sol = solver.solve();
        assert_eq!(sol.status, exp_status, "failed on {rel}");

        match exp_status {
            LpStatus::Optimal => assert_lp_optimal_kkt(&lp, &sol, exp_obj, 1e-6),
            LpStatus::Infeasible => {
                let ray = solver
                    .extract_farkas_ray()
                    .expect("infeasible LP must provide Farkas ray");
                assert!(
                    ray.verify_against_lp(&lp, 1e-7),
                    "{rel}: Farkas ray failed independent verification: {ray:?}"
                );
            }
            LpStatus::Unbounded => {}
            _ => unreachable!(),
        }
    }
}

#[test]
fn beale_cycling_terminates_across_all_pricing_and_crash_modes() {
    let lp = load_lp("synthetic/syn_10_beale_cycling.mps");
    for pricing in [
        PricingStrategy::SteepestEdge,
        PricingStrategy::Devex,
        PricingStrategy::Dantzig,
    ] {
        for crash in [CrashMode::Logical, CrashMode::Triangular, CrashMode::Auto] {
            for enable_bfrt in [true, false] {
                let mut cfg = DualSimplexConfig::default();
                cfg.pricing = pricing;
                cfg.crash = crash;
                cfg.enable_bfrt = enable_bfrt;
                cfg.stall_perturbation_trigger = 2;
                let sol = solve_lp(&lp, &cfg);
                assert_lp_optimal_kkt(&lp, &sol, -1.25, 1e-7);
                assert!(
                    sol.iterations < 500,
                    "Beale took too many iters ({}) for {pricing:?}/{crash:?}/bfrt={enable_bfrt}",
                    sol.iterations
                );
            }
        }
    }
}

#[test]
fn warm_start_bound_tightening_and_branching_infeasibility() {
    let lp = load_lp("synthetic/syn_03_milp.mps");
    let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
    let root_sol = solver.solve();
    assert_lp_optimal_kkt(&lp, &root_sol, 22.5, 1e-6);

    let root_basis = solver.basis();
    let root_snap = solver.basis_with_weights();
    assert!(root_basis.is_valid(lp.n_rows(), lp.n_cols()));

    let y1 = lp.col_names.iter().position(|s| s == "Y1").unwrap();
    let y2 = lp.col_names.iter().position(|s| s == "Y2").unwrap();

    solver.change_col_bound(y1, 1.0, 1.0);
    let sol_y1_1 = solver.solve();
    assert_eq!(sol_y1_1.status, LpStatus::Optimal);
    assert!(sol_y1_1.obj >= 22.5 - 1e-7);
    assert!((sol_y1_1.primal[y1] - 1.0).abs() < 1e-7);
    assert!(
        sol_y1_1.iterations <= 10,
        "warm-start bound tightening should take very few iters, took {}",
        sol_y1_1.iterations
    );

    let mut lp_tight = lp.clone();
    lp_tight.lower[y1] = 1.0;
    lp_tight.upper[y1] = 1.0;
    let cold_sol = solve_lp(&lp_tight, &DualSimplexConfig::default());
    assert!((sol_y1_1.obj - cold_sol.obj).abs() < 1e-6);

    solver.change_col_bounds(&[(y1, 0.0, 0.0), (y2, 0.0, 0.0)]);
    let sol_inf = solver.solve();
    assert_eq!(sol_inf.status, LpStatus::Infeasible);
    let ray = solver.extract_farkas_ray().expect("must produce Farkas ray");
    let mut lp_inf = lp.clone();
    lp_inf.lower[y1] = 0.0;
    lp_inf.upper[y1] = 0.0;
    lp_inf.lower[y2] = 0.0;
    lp_inf.upper[y2] = 0.0;
    assert!(ray.verify_against_lp(&lp_inf, 1e-7));

    let mut ws =
        DualSimplexSolver::from_basis(&lp, &root_basis, DualSimplexConfig::default()).unwrap();
    let sol_ws = ws.solve();
    assert_lp_optimal_kkt(&lp, &sol_ws, 22.5, 1e-6);
    assert_eq!(sol_ws.iterations, 0);

    let mut ws_w =
        DualSimplexSolver::from_basis_with_weights(&lp, &root_snap, DualSimplexConfig::default())
            .unwrap();
    let sol_ws_w = ws_w.solve();
    assert_lp_optimal_kkt(&lp, &sol_ws_w, 22.5, 1e-6);
    assert_eq!(sol_ws_w.iterations, 0);
}

#[test]
fn incremental_add_cuts_and_pop_cuts() {
    let lp = load_lp("synthetic/syn_08_infeasible_mip.mps");
    let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
    let sol0 = solver.solve();
    assert_lp_optimal_kkt(&lp, &sol0, 1.5, 1e-7);

    let cut_inf = Cut::new(
        vec![0, 1, 2],
        vec![1.0, 1.0, 1.0],
        2.0,
        RowSense::Ge,
        CutKind::Gmi,
    );
    assert_eq!(solver.add_cuts(&[cut_inf]), 1);
    assert_eq!(solver.n_rows(), lp.n_rows() + 1);
    let sol_cut_inf = solver.solve();
    assert_eq!(sol_cut_inf.status, LpStatus::Infeasible);
    assert!(solver.extract_farkas_ray().is_some());
    assert!(sol_cut_inf.iterations <= 5);

    assert_eq!(solver.pop_cuts(1), 1);
    assert_eq!(solver.n_rows(), lp.n_rows());
    let sol_back = solver.solve();
    assert_lp_optimal_kkt(&lp, &sol_back, 1.5, 1e-7);

    let lp2 = load_lp("synthetic/syn_02_pure_ip.mps");
    let mut solver2 = DualSimplexSolver::new(&lp2, DualSimplexConfig::default()).unwrap();
    let s0 = solver2.solve();
    assert_lp_optimal_kkt(&lp2, &s0, -24.0, 1e-7);

    let cut2 = Cut::new(
        vec![0, 1, 2],
        vec![2.0, 2.0, 3.0],
        10.0,
        RowSense::Le,
        CutKind::Gmi,
    );
    solver2.add_cuts(&[cut2]);
    let s1 = solver2.solve();
    assert_eq!(s1.status, LpStatus::Optimal);
    assert!(s1.obj > -24.0 + 1e-4, "cut should strictly tighten LP bound, got {}", s1.obj);
    assert!(s1.iterations <= 10);

    solver2.pop_cuts(1);
    let s2 = solver2.solve();
    assert_lp_optimal_kkt(&lp2, &s2, -24.0, 1e-7);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn tableau_row_extraction_exact_identity_scaled_and_unscaled() {
    for (rel, scaling) in [
        ("synthetic/syn_03_milp.mps", false),
        ("synthetic/syn_03_milp.mps", true),
        ("gr4x6.mps.gz", false),
        ("gr4x6.mps.gz", true),
        ("flugpl.mps.gz", true),
    ] {
        let lp = load_lp(rel);
        let mut cfg = DualSimplexConfig::default();
        cfg.enable_scaling = scaling;
        cfg.scale_trigger = 1.5;
        let mut solver = DualSimplexSolver::new(&lp, cfg).unwrap();
        let sol = solver.solve();
        assert_eq!(sol.status, LpStatus::Optimal, "failed on {rel}");

        let n = lp.n_cols();
        let m = lp.n_rows();
        let acts = lp.eval_row_activities(&sol.primal);

        let mut v_star = Vec::with_capacity(n + m);
        v_star.extend_from_slice(&sol.primal);
        v_star.extend_from_slice(&acts);

        let x_rand: Vec<f64> = (0..n).map(|j| ((j * 17 + 3) % 11) as f64 - 5.0).collect();
        let s_rand = lp.eval_row_activities(&x_rand);
        let mut v_rand = Vec::with_capacity(n + m);
        v_rand.extend_from_slice(&x_rand);
        v_rand.extend_from_slice(&s_rand);

        let basis = solver.basis();
        for r in 0..m {
            let trow = solver
                .extract_tableau_row(r)
                .expect("valid basic row must return TableauRow");
            let bv = trow.basic_var as usize;
            assert_eq!(bv, basis.basic_vars[r] as usize);

            assert!(
                (trow.basic_val - v_star[bv]).abs() <= 1e-6 * v_star[bv].abs().max(1.0),
                "{rel} row {r}: basic_val {} != v_star {}",
                trow.basic_val,
                v_star[bv]
            );

            let mut sum_unshifted = v_rand[bv];
            let mut sum_shifted = v_rand[bv];
            for (&nb, &alpha) in trow.nonbasic_vars.iter().zip(trow.nonbasic_coeffs.iter()) {
                let nb_u = nb as usize;
                sum_unshifted += alpha * v_rand[nb_u];
                sum_shifted += alpha * (v_rand[nb_u] - v_star[nb_u]);
            }
            let scale = v_rand[bv].abs().max(trow.basic_val.abs()).max(1.0);
            assert!(
                sum_unshifted.abs() <= 1e-5 * scale,
                "{rel} (scaling={scaling}) row {r}: tableau unshifted residual {:.3e}",
                sum_unshifted
            );
            assert!(
                (sum_shifted - trow.basic_val).abs() <= 1e-5 * scale,
                "{rel} (scaling={scaling}) row {r}: tableau shifted residual {:.3e}",
                (sum_shifted - trow.basic_val).abs()
            );
        }
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn obj_limit_early_termination_soundness_min_and_max() {
    let lp_min = load_lp("dcmulti.mps.gz");
    let mut cfg_cut = DualSimplexConfig::default();
    cfg_cut.obj_limit = Some(150_000.0);
    let mut solver_cut = DualSimplexSolver::new(&lp_min, cfg_cut).unwrap();
    let (st_cut, sol_cut) = solver_cut.solve_with_status();
    assert_eq!(st_cut, DualStatus::DualCutoff);
    assert!(solver_cut.stats().obj_limit_reached);
    assert!(
        sol_cut.obj > 150_000.0 && sol_cut.obj <= 183_975.55,
        "proven dual bound {} must lie in (150000, 183975.55]",
        sol_cut.obj
    );

    let mut cfg_ok = DualSimplexConfig::default();
    cfg_ok.obj_limit = Some(200_000.0);
    let mut solver_ok = DualSimplexSolver::new(&lp_min, cfg_ok).unwrap();
    let (st_ok, sol_ok) = solver_ok.solve_with_status();
    assert_eq!(st_ok, DualStatus::Optimal);
    assert!(!solver_ok.stats().obj_limit_reached);
    assert_lp_optimal_kkt(&lp_min, &sol_ok, 183_975.5396931752, 1e-5);
    assert!(sol_cut.iterations < sol_ok.iterations);

    let lp_max = load_lp("synthetic/syn_04_objsense_max.mps");
    let mut cfg_max_cut = DualSimplexConfig::default();
    cfg_max_cut.obj_limit = Some(30.0);
    let mut solver_max_cut = DualSimplexSolver::new(&lp_max, cfg_max_cut).unwrap();
    let (st_mc, sol_mc) = solver_max_cut.solve_with_status();
    assert_eq!(st_mc, DualStatus::DualCutoff);
    assert!(sol_mc.obj < 30.0);

    let mut cfg_max_ok = DualSimplexConfig::default();
    cfg_max_ok.obj_limit = Some(20.0);
    let mut solver_max_ok = DualSimplexSolver::new(&lp_max, cfg_max_ok).unwrap();
    let (st_mo, sol_mo) = solver_max_ok.solve_with_status();
    assert_eq!(st_mo, DualStatus::Optimal);
    assert_lp_optimal_kkt(&lp_max, &sol_mo, 24.0, 1e-7);
}

#[test]
fn edge_cases_dual_and_primal_infeasible_empty_rows_empty_cols() {
    let csc = CscMatrix::from_triplets(
        2,
        3,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, 1.0),
        ],
    )
    .unwrap();
    let lp_both_inf = LpProblem {
        name: "primal_and_dual_infeasible".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0, 0.0, -1.0],
        lower: vec![0.0, 0.0, 0.0],
        upper: vec![f64::INFINITY; 3],
        row_sense: vec![RowSense::Le, RowSense::Ge],
        rhs: vec![1.0, 3.0],
        range_val: vec![0.0, 0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mut solver = DualSimplexSolver::new(&lp_both_inf, DualSimplexConfig::default()).unwrap();
    let sol = solver.solve();
    assert_eq!(sol.status, LpStatus::Infeasible);
    let ray = solver.extract_farkas_ray().expect("must extract Farkas ray");
    assert!(ray.verify_against_lp(&lp_both_inf, 1e-7));

    let lp_m0 = LpProblem {
        name: "m0_opt".into(),
        sense: Sense::Min,
        obj_offset: 5.0,
        obj: vec![2.0, -3.0],
        lower: vec![1.0, 0.0],
        upper: vec![10.0, 4.0],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc: CscMatrix::zeros(0, 2),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let sol_m0 = solve_lp(&lp_m0, &DualSimplexConfig::default());
    assert_lp_optimal_kkt(&lp_m0, &sol_m0, 5.0 + 2.0 - 12.0, 1e-9);

    let mut lp_m0_unb = lp_m0.clone();
    lp_m0_unb.upper[1] = f64::INFINITY;
    assert_eq!(
        solve_lp(&lp_m0_unb, &DualSimplexConfig::default()).status,
        LpStatus::Unbounded
    );

    let lp_n0_ok = LpProblem {
        name: "n0_ok".into(),
        sense: Sense::Min,
        obj_offset: 3.5,
        obj: vec![],
        lower: vec![],
        upper: vec![],
        row_sense: vec![RowSense::Le, RowSense::Ge],
        rhs: vec![2.0, -1.0],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::zeros(2, 0),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let sol_n0 = solve_lp(&lp_n0_ok, &DualSimplexConfig::default());
    assert_eq!(sol_n0.status, LpStatus::Optimal);
    assert!((sol_n0.obj - 3.5).abs() < 1e-12);

    let mut lp_n0_inf = lp_n0_ok.clone();
    lp_n0_inf.rhs[1] = 2.0;
    let mut s_n0_inf = DualSimplexSolver::new(&lp_n0_inf, DualSimplexConfig::default()).unwrap();
    assert_eq!(s_n0_inf.solve().status, LpStatus::Infeasible);
    assert!(s_n0_inf.extract_farkas_ray().unwrap().verify_against_lp(&lp_n0_inf, 1e-7));
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_2017_lp_relaxations_match_highs() {
    let instances: &[(&str, f64)] = &[
        ("flugpl.mps.gz", 1_167_185.7255923203),
        ("gr4x6.mps.gz", 185.55),
        ("b-ball.mps.gz", -1.8181818182),
        ("gt2.mps.gz", 13_460.2330744119),
        ("neos-5192052-neckar.mps.gz", -11_980_000.0),
        ("pk1.mps.gz", 0.0),
        ("gen-ip054.mps.gz", 6_765.2090427277),
        ("supportcase16.mps.gz", 272.0),
        ("opt1217.mps.gz", -20.0213903743),
        ("khb05250.mps.gz", 95_919_464.0),
        ("dcmulti.mps.gz", 183_975.5396931752),
        ("p0201.mps.gz", 6_875.0),
        ("mod010.mps.gz", 6_532.0833333333),
        ("f2gap40400.mps.gz", 20_650.8981539632),
    ];

    for &(file, expected_obj) in instances {
        let lp = load_lp(file);
        let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
        let sol = solver.solve();
        assert_lp_optimal_kkt(&lp, &sol, expected_obj, 1e-5);
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_devex_and_triangular_crash_match_dse() {
    let instances: &[(&str, f64)] = &[
        ("flugpl.mps.gz", 1_167_185.7255923203),
        ("gt2.mps.gz", 13_460.2330744119),
        ("dcmulti.mps.gz", 183_975.5396931752),
        ("f2gap40400.mps.gz", 20_650.8981539632),
    ];

    for &(file, expected_obj) in instances {
        let lp = load_lp(file);

        let mut cfg_devex = DualSimplexConfig::default();
        cfg_devex.pricing = PricingStrategy::Devex;
        let sol_devex = solve_lp(&lp, &cfg_devex);
        assert_lp_optimal_kkt(&lp, &sol_devex, expected_obj, 1e-5);

        let mut cfg_crash = DualSimplexConfig::default();
        cfg_crash.crash = CrashMode::Triangular;
        let sol_crash = solve_lp(&lp, &cfg_crash);
        assert_lp_optimal_kkt(&lp, &sol_crash, expected_obj, 1e-5);
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_2017_medium_and_large_stress_suite() {
    let instances: &[(&str, f64)] = &[
        ("markshare_4_0.mps.gz", 0.0),
        ("markshare2.mps.gz", 0.0),
        ("noswot.mps.gz", -43.0),
        ("stein45inf.mps.gz", 22.0),
        ("mas74.mps.gz", 10_482.7952803312),
        ("mas76.mps.gz", 38_893.9036405227),
        ("gen-ip002.mps.gz", -4_840.5419613009),
        ("sp150x300d.mps.gz", 4.8911118399),
        ("nexp-50-20-1-1.mps.gz", 12.0303030303),
        ("mik-250-20-75-4.mps.gz", -61_651.2270975332),
        ("p200x1188c.mps.gz", 5_678.6070886076),
        ("timtab1.mps.gz", 28_694.0),
        ("beasleyC3.mps.gz", 40.4268292683),
        ("tr12-30.mps.gz", 14_210.4265210326),
        ("pg5_34.mps.gz", -16_646.5860173796),
        ("air05.mps.gz", 25_877.6092678514),
        ("gmu-35-40.mps.gz", -2_406_943.556342883),
        ("eil33-2.mps.gz", 811.2788461538),
        ("swath1.mps.gz", 334.4968581434),
        ("ta1-UUM.mps.gz", 3_693_674.5567718274),
        ("breastcancer-regularized.mps.gz", 0.0004665581267),
        ("fhnw-binpack4-4.mps.gz", 0.0),
        ("glass4.mps.gz", 800_002_400.0),
        ("neos859080.mps.gz", 1.0),
        ("neos-1112787.mps.gz", 4.999999999e11),
    ];

    for &(file, expected_obj) in instances {
        let lp = load_lp(file);
        let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
        let sol = solver.solve();
        assert_lp_optimal_kkt(&lp, &sol, expected_obj, 1e-4);
    }
}

#[test]
fn regression_warm_start_sanitizes_stale_nonbasic_statuses() {
    let lp_a = LpProblem {
        name: "stale_fixed_warmstart".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![-1.0, 0.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 20.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![20.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let stale_basis_a = Basis::new(
        vec![BasisStatus::Fixed, BasisStatus::AtLower],
        vec![BasisStatus::Basic],
    );
    let mut solver_a =
        DualSimplexSolver::from_basis(&lp_a, &stale_basis_a, DualSimplexConfig::default()).unwrap();
    let sol_a = solver_a.solve();
    assert_lp_optimal_kkt(&lp_a, &sol_a, -10.0, 1e-9);
    assert!((sol_a.primal[0] - 10.0).abs() < 1e-9);

    let lp_b = LpProblem {
        name: "stale_inf_and_free_warmstart".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![-1.0, -2.0],
        lower: vec![f64::NEG_INFINITY, 0.0],
        upper: vec![10.0, 5.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![20.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let stale_basis_b = Basis::new(
        vec![BasisStatus::AtLower, BasisStatus::Free],
        vec![BasisStatus::Basic],
    );
    let mut solver_b =
        DualSimplexSolver::from_basis(&lp_b, &stale_basis_b, DualSimplexConfig::default()).unwrap();
    let sol_b = solver_b.solve();
    assert_lp_optimal_kkt(&lp_b, &sol_b, -20.0, 1e-9);
    assert!((sol_b.primal[0] - 10.0).abs() < 1e-9);
    assert!((sol_b.primal[1] - 5.0).abs() < 1e-9);
}

#[test]
fn regression_small_coeff_unscaled_lp_not_false_infeasible() {
    let lp = LpProblem {
        name: "small_coeff_feasible".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![0.0, 0.0],
        upper: vec![f64::INFINITY, 0.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1e-10), Triplet::new(0, 1, 1.0)],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mut cfg = DualSimplexConfig::default();
    cfg.enable_scaling = false;
    let mut solver = DualSimplexSolver::new(&lp, cfg.clone()).unwrap();
    let (status, sol) = solver.solve_with_status();
    assert_eq!(status, DualStatus::Optimal);
    assert_eq!(sol.status, LpStatus::Optimal);
    assert!((sol.obj - 1e10).abs() <= 1e-6 * 1e10);
    assert!((sol.primal[0] - 1e10).abs() <= 1e-6 * 1e10);
    assert!(sol.primal[1].abs() <= 1e-9);

    let mut lp_extreme = lp.clone();
    lp_extreme.csc = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1e-15), Triplet::new(0, 1, 1.0)],
    )
    .unwrap();
    let mut solver_ext = DualSimplexSolver::new(&lp_extreme, cfg).unwrap();
    let (st_ext, sol_ext) = solver_ext.solve_with_status();
    assert_ne!(st_ext, DualStatus::Infeasible);
    assert_ne!(sol_ext.status, LpStatus::Infeasible);
    assert!(solver_ext.extract_farkas_ray().is_none());
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_nm_presolve_swath1_no_zero_step_bfrt_cycling() {
    let lp = load_lp("swath1.mps.gz");
    let mip = MipProblem {
        lp: lp.clone(),
        var_types: vec![VarType::Continuous; lp.n_cols()],
    };
    let pr = presolve(&mip, &PresolveConfig::default()).expect("presolve swath1");
    assert_eq!(pr.status, PresolveStatus::Reduced);
    let mut solver =
        DualSimplexSolver::new(&pr.reduced.lp, DualSimplexConfig::default()).unwrap();
    let sol = solver.solve();
    let st = solver.stats();
    assert_lp_optimal_kkt(&pr.reduced.lp, &sol, 334.4968581434, 1e-4);
    assert!(
        st.total_iters < 2_000,
        "nm-presolve(swath1) must not cycle (iters={}, time={:.2}ms)",
        st.total_iters,
        st.solve_time_s * 1e3
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_dano3_3_optimal_exact_kkt() {
    let lp = load_lp("dano3_3.mps.gz");
    let mut cfg = DualSimplexConfig::default();
    cfg.time_limit_s = Some(45.0);
    let mut solver = DualSimplexSolver::new(&lp, cfg).unwrap();
    let sol = solver.solve();
    let st = solver.stats();
    eprintln!(
        "dano3_3: status={:?} obj={:.10} iters={} refac={} perts={} time={:.2}ms",
        sol.status,
        sol.obj,
        st.total_iters,
        st.refactorizations,
        st.perturbations_applied,
        st.solve_time_s * 1e3
    );
    assert_lp_optimal_kkt(&lp, &sol, 576.2316202892, 1e-4);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_lazy_cleanup_bb_children_strict_kkt_and_farkas() {
    // Verify that lazy end-of-solve cleanup, O(1) warm preamble, and DSE weight preservation
    // NEVER return an infeasible or suboptimal solution across repeated B&B child solves!
    for &(file, expected_root_obj) in &[
        ("flugpl.mps.gz", 1_167_185.7255923203),
        ("p0201.mps.gz", 6_875.0),
        ("dcmulti.mps.gz", 183_975.5396931752),
        ("tr12-30.mps.gz", 14_210.4265210326),
        ("mod010.mps.gz", 6_532.0833333333),
    ] {
        let lp = load_lp(file);
        let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
        let root = solver.solve();
        assert_lp_optimal_kkt(&lp, &root, expected_root_obj, 1e-5);
        let root_snap = solver.basis_with_weights();

        // Pick up to 8 fractional bounded columns to branch down and up.
        let mut chosen = Vec::new();
        for j in 0..lp.n_cols() {
            let x = root.primal[j];
            let frac = (x - x.floor()).min(x.ceil() - x);
            if frac > 0.05 && lp.lower[j].is_finite() && lp.upper[j].is_finite() {
                chosen.push((j, x));
                if chosen.len() >= 8 {
                    break;
                }
            }
        }

        // In-place sequential diving + backtracking (exercises lazy cleanup heavily!).
        for &(j, xj) in &chosen {
            let (lo, hi) = (lp.lower[j], lp.upper[j]);
            for (new_lo, new_hi) in [(lo, xj.floor()), (xj.ceil(), hi)] {
                solver.change_col_bound(j, new_lo, new_hi);
                let child = solver.solve();
                let mut child_lp = lp.clone();
                child_lp.lower[j] = new_lo;
                child_lp.upper[j] = new_hi;
                match child.status {
                    LpStatus::Optimal => {
                        // Cross-check exact KKT on modified child_lp AND verify bound >= root_obj!
                        assert!(
                            child.obj >= expected_root_obj - 1e-4 * expected_root_obj.abs().max(1.0),
                            "{file} col {j}: child obj {} < root {}",
                            child.obj,
                            expected_root_obj
                        );
                        assert_lp_optimal_kkt(&child_lp, &child, child.obj, 1e-5);
                    }
                    LpStatus::Infeasible => {
                        let ray = solver
                            .extract_farkas_ray()
                            .expect("infeasible child must have Farkas ray");
                        assert!(
                            ray.verify_against_lp(&child_lp, 1e-6),
                            "{file} col {j}: child Farkas ray invalid"
                        );
                    }
                    other => panic!("{file} col {j}: unexpected child status {other:?}"),
                }
                solver.change_col_bound(j, lo, hi);
                let restored = solver.solve();
                assert_lp_optimal_kkt(&lp, &restored, expected_root_obj, 1e-5);
            }
        }

        // Tree-jump restore with BasisWithWeights
        solver.set_basis_with_weights(&root_snap).unwrap();
        let sol_back = solver.solve();
        assert_lp_optimal_kkt(&lp, &sol_back, expected_root_obj, 1e-5);
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_incremental_cut_csc_multi_round_push_pop() {
    let lp = load_lp("dcmulti.mps.gz");
    let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
    let root = solver.solve();
    assert_lp_optimal_kkt(&lp, &root, 183_975.5396931752, 1e-5);

    // Build 10 sparse cuts (mixing sorted and unsorted/duplicate indices to exercise both paths).
    let mut cuts = Vec::new();
    for k in 0..10usize {
        let c0 = (k * 7) % lp.n_cols();
        let c1 = (k * 7 + 3) % lp.n_cols();
        let c2 = (k * 7 + 11) % lp.n_cols();
        let act = root.primal[c0] + 0.5 * root.primal[c1] + 0.25 * root.primal[c2];
        let (indices, coeffs) = if k % 2 == 0 {
            // Unsorted with duplicate index!
            (vec![c2 as u32, c0 as u32, c1 as u32, c0 as u32], vec![0.25, 0.4, 0.5, 0.6])
        } else {
            let mut idxs = vec![c0 as u32, c1 as u32, c2 as u32];
            idxs.sort_unstable();
            idxs.dedup();
            let cs = vec![1.0; idxs.len()];
            (idxs, cs)
        };
        let rhs = if k % 2 == 0 {
            act + 10.0
        } else {
            indices.iter().map(|&c| root.primal[c as usize]).sum::<f64>() + 10.0
        };
        cuts.push(Cut::new(indices, coeffs, rhs, RowSense::Le, CutKind::Gmi));
    }

    assert_eq!(solver.add_cuts(&cuts[..6]), 6);
    assert_eq!(solver.n_rows(), lp.n_rows() + 6);
    let s1 = solver.solve();
    assert_eq!(s1.status, LpStatus::Optimal);
    assert!((s1.obj - 183_975.5396931752).abs() <= 1e-3);

    assert_eq!(solver.pop_cuts(3), 3);
    assert_eq!(solver.n_rows(), lp.n_rows() + 3);
    assert_eq!(solver.add_cuts(&cuts[6..]), 4);
    assert_eq!(solver.n_rows(), lp.n_rows() + 7);
    let s2 = solver.solve();
    assert_eq!(s2.status, LpStatus::Optimal);
    assert!((s2.obj - 183_975.5396931752).abs() <= 1e-3);

    assert_eq!(solver.pop_cuts(20), 7);
    assert_eq!(solver.n_rows(), lp.n_rows());
    let s3 = solver.solve();
    assert_lp_optimal_kkt(&lp, &s3, 183_975.5396931752, 1e-5);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_perturbed_iter_limit_then_warm_solve_and_set_basis_exact_kkt() {
    // Repro for Bug #1: Perturbation triggers during a bounded solve (e.g. B&B strong branching
    // probe), exits on IterationLimit while perturbed, then resumes with unlimited iterations
    // (both after identical-basic_vars set_basis and directly). Must recompute exact unperturbed
    // duals/primals and reach true KKT Optimal!
    let lp = load_lp("mod010.mps.gz");

    // Path A: identical-basic_vars set_basis right after perturbed IterationLimit, then full solve.
    let mut cfg_a = DualSimplexConfig::default();
    cfg_a.stall_perturbation_trigger = 1;
    cfg_a.perturbation_scale = 1e-2;
    cfg_a.max_iterations = 25;
    let mut solver_a = DualSimplexSolver::new(&lp, cfg_a).unwrap();
    let (sta1, _) = solver_a.solve_with_status();
    assert_eq!(sta1, DualStatus::IterationLimit);
    assert!(
        solver_a.stats().perturbations_applied > 0,
        "expected perturbation to activate before IterationLimit"
    );
    let mid_basis = solver_a.basis();
    solver_a.set_basis(&mid_basis).unwrap();
    solver_a.config_mut().max_iterations = 50_000;
    let (sta2, sola2) = solver_a.solve_with_status();
    assert_eq!(sta2, DualStatus::Optimal);
    assert_lp_optimal_kkt(&lp, &sola2, 6_532.0833333333, 1e-5);

    // Path B: direct warm solve after perturbed IterationLimit (without set_basis).
    let mut cfg_b = DualSimplexConfig::default();
    cfg_b.stall_perturbation_trigger = 1;
    cfg_b.perturbation_scale = 1e-2;
    cfg_b.max_iterations = 25;
    let mut solver_b = DualSimplexSolver::new(&lp, cfg_b).unwrap();
    let (stb1, _) = solver_b.solve_with_status();
    assert_eq!(stb1, DualStatus::IterationLimit);
    assert!(
        solver_b.stats().perturbations_applied > 0,
        "expected perturbation to activate before IterationLimit"
    );
    solver_b.config_mut().max_iterations = 50_000;
    let (stb2, solb2) = solver_b.solve_with_status();
    assert_eq!(stb2, DualStatus::Optimal);
    assert_lp_optimal_kkt(&lp, &solb2, 6_532.0833333333, 1e-5);
}

#[test]
fn regression_large_bound_delta_cancellation_keeps_exact_primal_residual() {
    // Repro for Bug #2: solve feasible LP (n_upd == 0), bounce a nonbasic column to 1e12 and back
    // to 0.0. Incremental FTRAN would suffer ~1e-4 catastrophic cancellation; must trigger clean
    // recompute_basic_primal so ||A x - s|| <= 1e-8 and KKT holds!
    let csc = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
    )
    .unwrap();
    let lp = LpProblem {
        name: "cancel_bound_test".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 10.0],
        row_sense: vec![RowSense::Eq],
        rhs: vec![5.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mut solver = DualSimplexSolver::new(&lp, DualSimplexConfig::default()).unwrap();
    let s0 = solver.solve();
    assert_lp_optimal_kkt(&lp, &s0, 5.0, 1e-9);

    // Column 1 is nonbasic at lower bound 0.0; bounce it to 1e12 and back to 0.0!
    solver.change_col_bound(1, 1e12, 1e12);
    solver.change_col_bound(1, 0.0, 10.0);
    let s1 = solver.solve();
    assert_lp_optimal_kkt(&lp, &s1, 5.0, 1e-9);
    let act = lp.eval_row_activities(&s1.primal)[0];
    assert!(
        (act - 5.0).abs() <= 1e-8,
        "catastrophic cancellation leaked into primal residual: |Ax - b| = {:.3e}",
        (act - 5.0).abs()
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_dual_cutoff_with_box_slack_correction_then_exact_solve() {
    // Repro for Bug #3: trigger DualCutoff when obj_limit is tight (and perturbed so unperturbing
    // in verify_exact_dual_cutoff can leave tiny box dual violations accounted for via
    // bound_slack_correction), then clear obj_limit and solve to exact KKT optimality!
    let lp = load_lp("dcmulti.mps.gz");
    let mut cfg = DualSimplexConfig::default();
    cfg.stall_perturbation_trigger = 1;
    cfg.perturbation_scale = 1e-4;
    cfg.obj_limit = Some(150_000.0);
    let mut solver = DualSimplexSolver::new(&lp, cfg).unwrap();
    let (st1, sol1) = solver.solve_with_status();
    assert_eq!(st1, DualStatus::DualCutoff);
    assert!(sol1.obj > 150_000.0);

    // Clear cutoff and continue warm-started solve -> must reach exact KKT Optimal!
    solver.set_obj_limit(None);
    let (st2, sol2) = solver.solve_with_status();
    assert_eq!(st2, DualStatus::Optimal);
    assert_lp_optimal_kkt(&lp, &sol2, 183_975.5396931752, 1e-5);
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn regression_dano3_3_time_limit_compliance_and_valid_dual_bound() {
    let lp = load_lp("dano3_3.mps.gz");

    let mut cfg = DualSimplexConfig::default();
    cfg.time_limit_s = Some(1.0);
    let mut solver = DualSimplexSolver::new(&lp, cfg).unwrap();

    let t0 = std::time::Instant::now();
    let (status, sol) = solver.solve_with_status();
    let wall = t0.elapsed().as_secs_f64();
    let st = solver.stats();
    eprintln!(
        "nm-simplex-dual dano3_3 (tl=1.0s): status={:?} wall={:.4}s obj={:.6} iters={} refac={} perts={}",
        status, wall, sol.obj, st.total_iters, st.refactorizations, st.perturbations_applied
    );

    assert_eq!(status, DualStatus::TimeLimit);
    assert_eq!(sol.status, LpStatus::TimeLimit);
    assert!(
        wall < 1.25,
        "nm-simplex-dual dano3_3 overran 1.0s deadline: wall={:.4}s >= 1.25s",
        wall
    );
    assert!(
        sol.obj.is_finite(),
        "expected finite valid Phase-2 dual bound on dano3_3 TimeLimit, got {}",
        sol.obj
    );
    assert!(
        sol.obj > 100.0 && sol.obj <= 576.231621,
        "expected valid dano3_3 dual bound in (100.0, 576.231621], got {:.6}",
        sol.obj
    );

    // Independently verify weak duality of `sol.dual` on the original unscaled `LpProblem`!
    let mut aty = vec![0.0f64; lp.n_cols()];
    lp.csc.mul_transpose_vec(&sol.dual, &mut aty);
    let mut lagrangian_lb = lp.obj_offset;
    for j in 0..lp.n_cols() {
        let rc = lp.obj[j] - aty[j];
        if rc > 0.0 {
            if lp.lower[j].is_finite() {
                lagrangian_lb += rc * lp.lower[j];
            } else {
                assert!(rc <= 1e-7, "unbounded col {j} dual violation rc={rc}");
            }
        } else if rc < 0.0 {
            if lp.upper[j].is_finite() {
                lagrangian_lb += rc * lp.upper[j];
            } else {
                assert!(-rc <= 1e-7, "unbounded col {j} dual violation rc={rc}");
            }
        }
    }
    for i in 0..lp.n_rows() {
        let yi = sol.dual[i];
        let (lo, hi) = lp.row_bounds(i);
        if yi > 0.0 {
            if lo.is_finite() {
                lagrangian_lb += yi * lo;
            } else {
                assert!(yi <= 1e-7, "unbounded row {i} dual violation y={yi}");
            }
        } else if yi < 0.0 {
            if hi.is_finite() {
                lagrangian_lb += yi * hi;
            } else {
                assert!(-yi <= 1e-7, "unbounded row {i} dual violation y={yi}");
            }
        }
    }
    assert!(
        (lagrangian_lb - sol.obj).abs() <= 1e-6 * (1.0 + sol.obj.abs()),
        "sol.obj {:.6} != independent Lagrangian bound {:.6}",
        sol.obj,
        lagrangian_lb
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_time_and_iter_limit_dual_bound_soundness_min_max_and_phase1() {
    // 1. Min LP exiting on IterationLimit in Phase II produces finite valid lower bound <= opt.
    let lp_min = load_lp("dcmulti.mps.gz");
    let mut cfg_min = DualSimplexConfig::default();
    cfg_min.max_iterations = 50;
    let mut s_min = DualSimplexSolver::new(&lp_min, cfg_min).unwrap();
    let (st_min, sol_min) = s_min.solve_with_status();
    assert_eq!(st_min, DualStatus::IterationLimit);
    assert!(
        sol_min.obj.is_finite() && sol_min.obj <= 183_975.5397 + 1e-4,
        "Min Phase-2 IterationLimit bound invalid: {}",
        sol_min.obj
    );

    // 2. Max LP exiting on IterationLimit in Phase II produces finite valid upper bound >= opt.
    let mut lp_max = lp_min.clone();
    lp_max.sense = Sense::Max;
    for c in &mut lp_max.obj {
        *c = -*c;
    }
    let mut cfg_max = DualSimplexConfig::default();
    cfg_max.max_iterations = 50;
    let mut s_max = DualSimplexSolver::new(&lp_max, cfg_max).unwrap();
    let (st_max, sol_max) = s_max.solve_with_status();
    assert_eq!(st_max, DualStatus::IterationLimit);
    assert!(
        sol_max.obj.is_finite() && sol_max.obj >= -183_975.5397 - 1e-4,
        "Max Phase-2 IterationLimit bound invalid: {}",
        sol_max.obj
    );

    // 3. Phase-I IterationLimit (dual-infeasible starting basis with unbounded columns)
    //    must NEVER return an unsound finite bound: must return -inf (Min) / +inf (Max).
    let csc = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(1, 1, 1.0),
        ],
    )
    .unwrap();
    let lp_p1_min = LpProblem {
        name: "phase1_min_unsound_guard".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![-10.0, -5.0],
        lower: vec![0.0, 0.0],
        upper: vec![f64::INFINITY, f64::INFINITY],
        row_sense: vec![RowSense::Le, RowSense::Le],
        rhs: vec![4.0, 6.0],
        range_val: vec![0.0, 0.0],
        csc: csc.clone(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mut cfg_p1 = DualSimplexConfig::default();
    cfg_p1.crash = CrashMode::Logical;
    cfg_p1.max_iterations = 1;
    let mut s_p1_min = DualSimplexSolver::new(&lp_p1_min, cfg_p1.clone()).unwrap();
    let (st_p1_min, sol_p1_min) = s_p1_min.solve_with_status();
    assert_eq!(st_p1_min, DualStatus::IterationLimit);
    assert_eq!(
        sol_p1_min.obj,
        f64::NEG_INFINITY,
        "Phase-I Min exit must return NEG_INFINITY, got {}",
        sol_p1_min.obj
    );

    let mut lp_p1_max = lp_p1_min;
    lp_p1_max.sense = Sense::Max;
    lp_p1_max.obj = vec![10.0, 5.0];
    let mut s_p1_max = DualSimplexSolver::new(&lp_p1_max, cfg_p1).unwrap();
    let (st_p1_max, sol_p1_max) = s_p1_max.solve_with_status();
    assert_eq!(st_p1_max, DualStatus::IterationLimit);
    assert_eq!(
        sol_p1_max.obj,
        f64::INFINITY,
        "Phase-I Max exit must return INFINITY, got {}",
        sol_p1_max.obj
    );
}
