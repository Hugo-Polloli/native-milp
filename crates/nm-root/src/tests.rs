use std::path::PathBuf;

use nm_core::{
    CscMatrix, LpProblem, MipProblem, PresolvePostsolve, RowSense, Sense, Tolerances, Triplet,
    UndoOp, UndoStack, VarType,
};
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType};
use nm_presolve::verify_mip_feasible;
use nm_simplex_dual::{solve_lp, DualSimplexConfig};

use crate::{run_root, run_root_default, ComposedUndo, RootConfig, RootLpMethod, RootStatus};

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
    .expect("valid CSC from MPS");

    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|&vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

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
    MipProblem::new(lp, var_types).expect("valid MipProblem from MPS")
}

fn load_mip(rel_path: &str) -> MipProblem {
    let path = bench_root().join(rel_path);
    let mps = MpsProblem::from_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    mps_to_mip(&mps)
}

#[test]
fn composed_undo_multi_stage_exact_reverse_uncrush() {
    // Stage 1: orig 4 cols -> mid 2 cols (col 1 fixed to 3.0, col 3 = 2*col0 + col2 + 1)
    let mut s1 = UndoStack::new(4, 2);
    s1.set_maps(vec![Some(0), None, Some(1), None], vec![Some(0), None])
        .unwrap();
    s1.push(UndoOp::SubstitutedVar {
        col: 3,
        rhs: -1.0,
        pivot_coeff: -1.0,
        indices: vec![0, 2],
        coeffs: vec![2.0, 1.0],
    });
    s1.push(UndoOp::FixedVar { col: 1, value: 3.0 });

    // Stage 2: mid 2 cols -> final 1 col (mid_col 1 = 0.5 * mid_col 0 + 2.0)
    let mut s2 = UndoStack::new(2, 1);
    s2.set_maps(vec![Some(0), None], vec![Some(0)]).unwrap();
    s2.push(UndoOp::DoubletonEq {
        col_elim: 1,
        col_keep: 0,
        scale: 0.5,
        shift: 2.0,
    });

    let mut composed = ComposedUndo::from_single(s1);
    composed.push_stage(s2);
    assert_eq!(composed.n_stages(), 2);

    // Final reduced x_0 = 4.0:
    // After s2 reverse: mid = [4.0, 4.0]
    // After s1 reverse: orig = [4.0, 3.0, 4.0, 2*4 + 4 + 1 = 13.0]
    let x_orig = composed.uncrush_primal(&[4.0]).unwrap();
    assert_eq!(x_orig, vec![4.0, 3.0, 4.0, 13.0]);
}

#[test]
fn root_pipeline_on_all_10_synthetic_mps_instances() {
    let tol = Tolerances::default();
    let cases: &[(&str, &str, Option<f64>)] = &[
        ("synthetic/syn_01_pure_lp.mps", "optimal", Some(6.6)),
        ("synthetic/syn_02_pure_ip.mps", "optimal", Some(-22.0)),
        ("synthetic/syn_03_milp.mps", "optimal", Some(23.5)),
        ("synthetic/syn_04_objsense_max.mps", "optimal", Some(24.0)),
        ("synthetic/syn_05_ranges.mps", "optimal", Some(-1.0)),
        ("synthetic/syn_06_bounds.mps", "optimal", Some(-16.5)),
        ("synthetic/syn_07_infeasible_lp.mps", "infeasible", None),
        ("synthetic/syn_08_infeasible_mip.mps", "infeasible", None),
        ("synthetic/syn_09_unbounded_lp.mps", "unbounded", None),
        ("synthetic/syn_10_beale_cycling.mps", "optimal", Some(-1.25)),
    ];

    for &(rel_path, expected_status, ref_obj_opt) in cases {
        let mip = load_mip(rel_path);
        let res = run_root_default(&mip)
            .unwrap_or_else(|e| panic!("{rel_path}: run_root failed: {e}"));

        match expected_status {
            "infeasible" => {
                assert_eq!(
                    res.status,
                    RootStatus::Infeasible,
                    "{rel_path}: expected Infeasible at root, got {:?}",
                    res.status
                );
            }
            "unbounded" => {
                assert_eq!(
                    res.status,
                    RootStatus::Unbounded,
                    "{rel_path}: expected Unbounded at root, got {:?}",
                    res.status
                );
            }
            "optimal" => {
                let ref_obj = ref_obj_opt.unwrap();
                assert!(
                    matches!(res.status, RootStatus::Optimal | RootStatus::ContinueToBb),
                    "{rel_path}: unexpected status {:?}",
                    res.status
                );

                // Dual bound MUST NEVER overestimate optimal objective (sense-aware)!
                let scale = 1.0 + ref_obj.abs();
                match mip.lp.sense {
                    Sense::Min => {
                        assert!(
                            res.dual_bound <= ref_obj + 1e-5 * scale,
                            "{rel_path}: Min dual_bound {:.8} > ref_obj {:.8}!",
                            res.dual_bound,
                            ref_obj
                        );
                    }
                    Sense::Max => {
                        assert!(
                            res.dual_bound >= ref_obj - 1e-5 * scale,
                            "{rel_path}: Max dual_bound {:.8} < ref_obj {:.8}!",
                            res.dual_bound,
                            ref_obj
                        );
                    }
                }

                // Pure LPs must be solved directly to Optimal at root!
                if mip.is_pure_lp() {
                    assert_eq!(res.status, RootStatus::Optimal, "{rel_path}: pure LP must be Optimal");
                    assert!(
                        (res.dual_bound - ref_obj).abs() <= 1e-5 * scale,
                        "{rel_path}: LP obj {:.8} != ref {:.8}",
                        res.dual_bound,
                        ref_obj
                    );
                }

                // Any incumbent MUST pass exact feasibility on original problem and not beat ref_obj!
                if let Some(ref inc) = res.incumbent {
                    verify_mip_feasible(&mip, &inc.orig_primal, &tol).unwrap_or_else(|e| {
                        panic!("{rel_path}: incumbent failed original feasibility: {e}")
                    });
                    let eval = mip.lp.eval_obj(&inc.orig_primal);
                    assert!(
                        (eval - inc.obj).abs() <= 1e-6 * scale,
                        "{rel_path}: inc.obj {} != eval {}",
                        inc.obj,
                        eval
                    );
                    match mip.lp.sense {
                        Sense::Min => assert!(
                            inc.obj >= ref_obj - 1e-5 * scale,
                            "{rel_path}: Min inc.obj {:.8} < ref_obj {:.8}!",
                            inc.obj,
                            ref_obj
                        ),
                        Sense::Max => assert!(
                            inc.obj <= ref_obj + 1e-5 * scale,
                            "{rel_path}: Max inc.obj {:.8} > ref_obj {:.8}!",
                            inc.obj,
                            ref_obj
                        ),
                    }
                }

                if res.status == RootStatus::Optimal {
                    let inc = res
                        .incumbent
                        .as_ref()
                        .unwrap_or_else(|| panic!("{rel_path}: Optimal without incumbent"));
                    assert!(
                        (inc.obj - ref_obj).abs() <= 1e-4 * scale,
                        "{rel_path}: root Optimal obj {:.8} != ref_obj {:.8}",
                        inc.obj,
                        ref_obj
                    );
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn root_pipeline_on_10_tier1_miplib2017_instances_with_gap_closure() {
    let tol = Tolerances::default();
    let instances: &[(&str, f64)] = &[
        ("flugpl.mps.gz", 1201500.0),
        ("gr4x6.mps.gz", 202.3499999999979),
        ("b-ball.mps.gz", -1.50000000000001),
        ("gt2.mps.gz", 21165.99999999978),
        ("p0201.mps.gz", 7614.999999999997),
        ("khb05250.mps.gz", 106940225.9999999),
        ("dcmulti.mps.gz", 188182.0),
        ("opt1217.mps.gz", -16.00000000000012),
        ("f2gap40400.mps.gz", 20771.99999999983),
        ("mod010.mps.gz", 6548.0),
    ];

    let mut total_gap_closed = 0.0;
    let mut measured_instances = 0usize;
    let mut incumbents_found = 0usize;
    let mut solved_at_root = 0usize;

    eprintln!(
        "\n{:<14} {:>12} {:>12} {:>12} {:>12} {:>7} {:>6} {:>6} {:>10} {:>8}",
        "Instance", "RawLP", "PreLP", "RootDB", "RefObj", "GapCl%", "Cuts", "Rnds", "IncObj", "TimeMs"
    );

    for &(file, ref_obj) in instances {
        let mip = load_mip(file);

        // Compute raw (un-presolved) LP relaxation objective as baseline for total root gap closure.
        let raw_lp_sol = solve_lp(&mip.lp, &DualSimplexConfig::default());
        let raw_lp_obj = raw_lp_sol.obj;

        let res = run_root_default(&mip)
            .unwrap_or_else(|e| panic!("{file}: run_root failed: {e}"));

        assert!(
            matches!(res.status, RootStatus::Optimal | RootStatus::ContinueToBb),
            "{file}: unexpected status {:?}",
            res.status
        );

        let scale = 1.0 + ref_obj.abs();

        // CRITICAL SOUNDNESS CHECK 1: Dual bound NEVER overestimates optimal objective!
        assert!(
            res.dual_bound <= ref_obj + 1e-5 * scale,
            "{file}: INVALID ROOT DUAL BOUND {:.8} > ref_obj {:.8} (excess={:.3e})",
            res.dual_bound,
            ref_obj,
            res.dual_bound - ref_obj
        );

        // CRITICAL SOUNDNESS CHECK 2: Any incumbent uncrushed via ComposedUndo is 100% feasible
        // on the original problem and has obj >= ref_obj - 1e-5!
        let inc_str = if let Some(ref inc) = res.incumbent {
            incumbents_found += 1;
            verify_mip_feasible(&mip, &inc.orig_primal, &tol)
                .unwrap_or_else(|e| panic!("{file}: incumbent failed original feasibility: {e}"));
            let eval = mip.lp.eval_obj(&inc.orig_primal);
            assert!(
                (eval - inc.obj).abs() <= 1e-6 * scale,
                "{file}: inc.obj {:.8} != eval {:.8}",
                inc.obj,
                eval
            );
            assert!(
                inc.obj >= ref_obj - 1e-5 * scale,
                "{file}: INVALID INCUMBENT obj {:.8} < ref_obj {:.8}",
                inc.obj,
                ref_obj
            );
            // Also verify explicit ComposedUndo roundtrip when reduced_primal is non-empty.
            if !inc.reduced_primal.is_empty() {
                let (re_orig, re_obj) = res
                    .undo
                    .uncrush_and_verify(&mip, &inc.reduced_primal, &tol)
                    .unwrap_or_else(|e| panic!("{file}: ComposedUndo re-verify failed: {e}"));
                assert!((re_obj - inc.obj).abs() <= 1e-6 * scale);
                assert_eq!(re_orig.len(), mip.n_cols());
            }
            format!("{:.2}", inc.obj)
        } else {
            "-".to_string()
        };

        if res.status == RootStatus::Optimal {
            solved_at_root += 1;
            let inc = res
                .incumbent
                .as_ref()
                .expect("RootStatus::Optimal must carry incumbent");
            assert!(
                (inc.obj - ref_obj).abs() <= 1e-4 * scale,
                "{file}: Optimal inc.obj {:.6} != ref_obj {:.6}",
                inc.obj,
                ref_obj
            );
        }

        // Verify basis dimensions match reduced_mip whenever basis is returned.
        if let Some(ref b) = res.basis {
            assert!(
                b.is_valid(res.reduced_mip.n_rows(), res.reduced_mip.n_cols()),
                "{file}: returned basis invalid for reduced_mip ({}x{})",
                res.reduced_mip.n_rows(),
                res.reduced_mip.n_cols()
            );
            assert_eq!(
                res.reduced_mip.n_rows(),
                res.base_n_rows + res.active_cuts.len()
            );
        }

        let initial_gap = ref_obj - raw_lp_obj;
        let gap_closed_pct = if initial_gap > 1e-7 * scale {
            let pct = ((res.dual_bound - raw_lp_obj) / initial_gap * 100.0).clamp(0.0, 100.0);
            total_gap_closed += pct;
            measured_instances += 1;
            pct
        } else {
            100.0
        };

        let name = file.trim_end_matches(".mps.gz");
        eprintln!(
            "{:<14} {:>12.2} {:>12.2} {:>12.2} {:>12.2} {:>6.1}% {:>6} {:>6} {:>10} {:>7.1}ms | kept={} purged={} rc_int={} | pre={:.1} prob={:.1} sym={:.1} lp={:.1} h1={:.1} cut={:.1} h2={:.1} | gmi={} mir={} fc={} ib={} scg={} cov={} clq={} zh={}",
            name,
            raw_lp_obj,
            res.stats.initial_lp_bound,
            res.dual_bound,
            ref_obj,
            gap_closed_pct,
            res.stats.cut_loop.cuts_added,
            res.stats.cut_loop.rounds,
            inc_str,
            res.stats.total_time_s * 1000.0,
            res.active_cuts.len(),
            res.stats.cuts_purged,
            res.stats.rc_fixed_total,
            (res.stats.presolve1_time_s + res.stats.presolve2_time_s) * 1000.0,
            res.stats.probing_time_s * 1000.0,
            res.stats.symmetry_time_s * 1000.0,
            res.stats.root_lp_time_s * 1000.0,
            res.stats.heuristics_pre_cuts_time_s * 1000.0,
            res.stats.cut_loop_time_s * 1000.0,
            res.stats.heuristics_post_cuts_time_s * 1000.0,
            res.stats.cut_loop.gmi_generated,
            res.stats.cut_loop.mir_generated,
            res.stats.cut_loop.flow_cover_generated,
            res.stats.cut_loop.impl_bound_generated,
            res.stats.cut_loop.strong_cg_generated,
            res.stats.cut_loop.cover_generated,
            res.stats.cut_loop.clique_generated,
            res.stats.cut_loop.zero_half_generated,
        );
    }

    let avg_gap_closed = if measured_instances > 0 {
        total_gap_closed / (measured_instances as f64)
    } else {
        0.0
    };
    eprintln!(
        "\nTier 1 Summary: avg_gap_closed={:.1}% ({} measured), incumbents={}/10, solved_at_root={}/10",
        avg_gap_closed, measured_instances, incumbents_found, solved_at_root
    );

    // Ensure root pipeline achieves substantial gap closure and finds real incumbents!
    assert!(
        avg_gap_closed >= 25.0,
        "expected meaningful average root gap closure (>= 25%), got {:.1}%",
        avg_gap_closed
    );
    assert!(
        incumbents_found >= 5,
        "expected root heuristics to find incumbents on at least 5/10 Tier 1 instances, got {}",
        incumbents_found
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn barrier_crossover_root_lp_engine_path_works_end_to_end() {
    let mip = load_mip("gr4x6.mps.gz");
    let mut cfg = RootConfig::default();
    cfg.lp.method = RootLpMethod::BarrierCrossover;
    let res = run_root(&mip, &cfg).expect("root with BarrierCrossover");
    assert!(matches!(
        res.status,
        RootStatus::Optimal | RootStatus::ContinueToBb
    ));
    assert!(res.stats.used_barrier, "expected BarrierCrossover path to run");
    assert!(res.dual_bound <= 202.35 + 1e-3);
    if let Some(ref inc) = res.incumbent {
        verify_mip_feasible(&mip, &inc.orig_primal, &Tolerances::default()).unwrap();
        assert!(inc.obj >= 202.35 - 1e-3);
    }
}

#[test]
fn reduced_cost_fixing_fixes_expensive_nonbasic_binaries_for_min_and_max() {
    // Min: 1*x0 + 100*x1 + 1*x2 s.t. x0 + x1 + x2 >= 1, x0, x1, x2 in {0, 1}
    // Optimal LP: x0 = 1, x1 = 0 (rc = 100), x2 = 0, obj = 1.
    // Wait: make LP fractional so root enters cut/rc-fixing loop:
    // 2*x0 + 2*x2 >= 1 (x0 = 0.5, x2 = 0 -> LP obj = 0.5), x1 free in {0, 1} with cost 50!
    // Incumbent x = (1, 0, 0) has obj = 1.0, gap = 0.5, rc(x1) = 50 > 0.5 -> x1 fixed to 0!
    let triplets = vec![
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 0.5),
        Triplet::new(0, 2, 2.0),
        Triplet::new(1, 0, 1.0),
        Triplet::new(1, 2, 1.0),
    ];
    let lp = LpProblem {
        name: "rc_fix_min".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 50.0, 1.0],
        lower: vec![0.0, 0.0, 0.0],
        upper: vec![1.0, 1.0, 1.0],
        row_sense: vec![RowSense::Ge, RowSense::Le],
        rhs: vec![1.0, 1.5],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(2, 3, &triplets).unwrap(),
        csr: None,
        col_names: vec!["x0".into(), "x1".into(), "x2".into()],
        row_names: vec!["r0".into(), "r1".into()],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 3]).unwrap();

    let mut cfg = RootConfig::default();
    cfg.preprocess.enable_presolve = false;
    cfg.preprocess.enable_probing = false;
    cfg.preprocess.enable_symmetry = false;
    let res = run_root(&mip, &cfg).unwrap();
    assert!(matches!(
        res.status,
        RootStatus::Optimal | RootStatus::ContinueToBb
    ));
    assert!(
        res.stats.cut_loop.rc_vars_fixed >= 1 || res.reduced_mip.lp.upper[1] == 0.0,
        "expected expensive x1 to be fixed to 0 by reduced-cost fixing"
    );
    let inc = res.incumbent.expect("expected incumbent");
    assert!((inc.obj - 1.0).abs() < 1e-6);
    verify_mip_feasible(&mip, &inc.orig_primal, &Tolerances::default()).unwrap();

    // Maximization counterpart: max -1*x0 - 50*x1 - 1*x2 + 100 s.t. same constraints.
    // Optimal value = 99.0 at (1, 0, 0); LP value = 99.5 at (0.5, 0, 0); rc(x1) = -50 -> fixes x1 = 0!
    let mut lp_max = mip.lp.clone();
    lp_max.name = "rc_fix_max".into();
    lp_max.sense = Sense::Max;
    lp_max.obj_offset = 100.0;
    lp_max.obj = vec![-1.0, -50.0, -1.0];
    let mip_max = MipProblem::new(lp_max, vec![VarType::Binary; 3]).unwrap();
    let res_max = run_root(&mip_max, &cfg).unwrap();
    assert!(matches!(
        res_max.status,
        RootStatus::Optimal | RootStatus::ContinueToBb
    ));
    assert!(res_max.dual_bound >= 99.0 - 1e-5);
    assert!(
        res_max.stats.cut_loop.rc_vars_fixed >= 1 || res_max.reduced_mip.lp.upper[1] == 0.0,
        "expected expensive x1 fixed to 0 in Max sense"
    );
    let inc_max = res_max.incumbent.expect("expected Max incumbent");
    assert!((inc_max.obj - 99.0).abs() < 1e-6);
    verify_mip_feasible(&mip_max, &inc_max.orig_primal, &Tolerances::default()).unwrap();
}

#[test]
fn symmetric_packing_orbitope_detects_symmetry_and_preserves_exact_optimum() {
    // 4 identical items placed in 3 identical bins (sum_b x_{i,b} == 1, sum_i x_{i,b} <= 2).
    // Objective: minimize number of bins used? Even simpler: max sum_{i,b} x_{i,b} with
    // packing sum_b x_{i,b} <= 1 and bin cap sum_i x_{i,b} <= 1 (3 bins, 4 items -> opt = 3).
    // Has full S_3 column symmetry + S_4 row symmetry!
    let n_items = 4usize;
    let n_bins = 3usize;
    let n_cols = n_items * n_bins;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();
    let mut r = 0u32;
    for i in 0..n_items {
        for b in 0..n_bins {
            triplets.push(Triplet::new(r, (i * n_bins + b) as u32, 1.0));
        }
        row_sense.push(RowSense::Le);
        rhs.push(1.0);
        r += 1;
    }
    for b in 0..n_bins {
        for i in 0..n_items {
            triplets.push(Triplet::new(r, (i * n_bins + b) as u32, 1.0));
        }
        row_sense.push(RowSense::Le);
        rhs.push(1.0);
        r += 1;
    }
    let m = r as usize;
    let lp = LpProblem {
        name: "sym_pack".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0; n_cols],
        lower: vec![0.0; n_cols],
        upper: vec![1.0; n_cols],
        row_sense,
        rhs,
        range_val: vec![0.0; m],
        csc: CscMatrix::from_triplets(m, n_cols, &triplets).unwrap(),
        csr: None,
        col_names: (0..n_cols).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap();
    let res = run_root_default(&mip).unwrap();
    assert_eq!(res.status, RootStatus::Optimal);
    assert!(res.stats.symmetry_generators > 0);
    let inc = res.incumbent.expect("expected optimal incumbent");
    assert!((inc.obj - 3.0).abs() < 1e-6);
    verify_mip_feasible(&mip, &inc.orig_primal, &Tolerances::default()).unwrap();
}

#[test]
fn regression_static_symmetry_cuts_and_orbital_fixer_never_conflict() {
    // Min x0 + x1 s.t. x0 + x1 >= 1, x0, x1 in {0, 1}.
    // Static symmetry breaking adds x0 >= x1 (-x0 + x1 <= 0), leaving (1, 0) as the sole
    // surviving optimum. OrbitalFixer MUST NOT retain the broken swap (x0 <-> x1):
    // if B&B branches x1 = 0, OrbitalFixer::fix(&[], &[1]) must NOT fix x0 = 0!
    let lp = LpProblem {
        name: "sym_lex_conflict".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 1.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(2 - 1, 2, &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)])
            .unwrap(),
        csr: None,
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["r0".into()],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 2]).unwrap();

    let mut cfg = RootConfig::default();
    cfg.preprocess.enable_presolve = false;
    cfg.preprocess.enable_probing = false;
    cfg.preprocess.enable_symmetry = true;
    cfg.cut_loop.max_rounds = 0;
    cfg.heuristics.enable_rounding = false;
    cfg.heuristics.enable_adv_heuristics = false;
    cfg.heuristics.enable_diving = false;
    cfg.heuristics.enable_feas_pump = false;

    let res = run_root(&mip, &cfg).unwrap();
    assert!(res.stats.symmetry_generators > 0);
    assert!(
        res.stats.static_symmetry_cuts > 0,
        "expected static lex cut x0 >= x1"
    );

    // Branching x1 = 0 must NOT fix x0 = 0!
    let fix_res = res.orbital_fixer.fix(&[], &[1]);
    assert!(
        !fix_res.fixed_to_zero.contains(&0),
        "OrbitalFixer retained broken generator after static lex cut and fixed x0=0, cutting off (1,0)!"
    );
    // Point (1, 0) must remain strictly feasible on reduced_mip!
    verify_mip_feasible(&res.reduced_mip, &[1.0, 0.0], &Tolerances::default()).unwrap();

    // Also verify when static cuts are disabled (`max_static_symmetry_cuts = 0`),
    // orbital_fixer keeps the valid unbroken swap (x0 <-> x1).
    let mut cfg_dyn = cfg.clone();
    cfg_dyn.preprocess.max_static_symmetry_cuts = 0;
    let res_dyn = run_root(&mip, &cfg_dyn).unwrap();
    assert_eq!(res_dyn.stats.static_symmetry_cuts, 0);
    assert!(res_dyn.orbital_fixer.num_generators() > 0);
}

#[test]
fn regression_pre_cut_rcf_never_returns_false_infeasible_or_dual_bound_overshoot() {
    use crate::{CutLoopConfig, CutLoopStatus, RootCutLoop, RootIncumbent};
    use nm_cuts_comb::{CutPool, CutPoolConfig};
    use nm_probing::{BinaryMap, CliqueTable, ImplicationGraph};
    use nm_simplex_dual::DualSimplexSolver;

    // Feasible MIP: min x0 + 10*x1 s.t. 2*x0 + 2*x1 >= 1, x0, x1 in {0, 1}.
    // True optimum = 1.0 at (1, 0). Suppose we have verified incumbent (0, 1) with obj = 10.0,
    // or verified incumbent (1, 0) with obj = 1.0, and pre-cut RCF tightened bounds such that
    // subsequent cutting-plane LP becomes infeasible or has LP bound > inc.obj!
    let lp = LpProblem {
        name: "rcf_infeas_overshoot".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 10.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 1.0],
        row_sense: vec![RowSense::Ge, RowSense::Le],
        rhs: vec![1.0, 1.5],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(
            2,
            2,
            &[
                Triplet::new(0, 0, 2.0),
                Triplet::new(0, 1, 2.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, 1.0),
            ],
        )
        .unwrap(),
        csr: None,
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["r0".into(), "r1".into()],
    };
    let orig_mip = MipProblem::new(lp, vec![VarType::Binary; 2]).unwrap();

    // Case A: Pre-cut RCF fixed x0 = 0 and x1 = 0 (strictly excluding incumbent's value or
    // making cut-LP infeasible after adding x0 + x1 >= 1). With prior_rc_tightened = true and
    // verified incumbent (1, 0) obj = 1.0, RootCutLoop MUST return Optimal with dual_bound == 1.0
    // (NEVER Infeasible and NEVER dual_bound > 1.0!).
    let mut base_mip = orig_mip.clone();
    base_mip.lp.upper[1] = 0.0; // simulates pre-cut RCF fixing x1 = 0
    // Also simulate a tighter RCF bound on x0 that makes the cut LP infeasible when x0 >= 1 is cut!
    base_mip.lp.upper[0] = 0.6; // fractional LP x0=0.5 is feasible, GMI cut x0 >= 1 makes cut-LP Infeasible!
    let mut working_mip = base_mip.clone();
    let mut solver = DualSimplexSolver::new(&working_mip.lp, DualSimplexConfig::default()).unwrap();
    let mut sol = solver.solve();
    let mut basis = solver.basis();
    let mut dual_bound = sol.obj; // 0.5
    let mut incumbent = Some(RootIncumbent {
        reduced_primal: vec![1.0, 0.0],
        orig_primal: vec![1.0, 0.0],
        obj: 1.0,
        source: "rounding",
    });
    let mut inc_updates = 1usize;
    let mut active_cuts = Vec::new();
    let mut pool = CutPool::new(2, CutPoolConfig::default());
    let bmap = BinaryMap::from_mip(&base_mip, &Tolerances::default());
    let ct = CliqueTable::new(bmap.clone());
    let ig = ImplicationGraph::new(bmap);
    let undo = ComposedUndo::identity(2, 2);

    let (cl_status, _) = RootCutLoop::run(
        &orig_mip,
        &mut base_mip,
        &mut working_mip,
        &mut solver,
        &undo,
        &ct,
        &ig,
        &[],
        &mut active_cuts,
        &mut pool,
        &mut sol,
        &mut basis,
        &mut dual_bound,
        &mut incumbent,
        &mut inc_updates,
        true, // prior_rc_tightened = true!
        &CutLoopConfig::default(),
        None,
    );
    assert_eq!(
        cl_status,
        CutLoopStatus::Optimal,
        "pre-cut RCF causing cut-LP infeasibility must prove Optimal, NEVER Infeasible!"
    );
    assert!(
        dual_bound <= 1.0 + 1e-9,
        "dual_bound {:.8} overshot inc.obj 1.0!",
        dual_bound
    );

    // Case B: Cut LP stays Optimal with raw LP obj > inc.obj (e.g. RCF bound pushed LP obj
    // to 2.0 > inc.obj = 1.0): dual_bound MUST be clamped to <= inc.obj = 1.0!
    let mut lp_over = orig_mip.lp.clone();
    lp_over.lower[0] = 0.0;
    lp_over.upper[0] = 1.0;
    lp_over.lower[1] = 0.15; // pushes LP obj above 1.5 > inc.obj = 1.0 after cut
    let mut base_b = MipProblem::new(lp_over, vec![VarType::Binary; 2]).unwrap();
    let mut work_b = base_b.clone();
    let mut solver_b = DualSimplexSolver::new(&work_b.lp, DualSimplexConfig::default()).unwrap();
    let mut sol_b = solver_b.solve();
    let mut basis_b = solver_b.basis();
    let mut db_b = 0.5;
    let mut inc_b = Some(RootIncumbent {
        reduced_primal: vec![1.0, 0.0],
        orig_primal: vec![1.0, 0.0],
        obj: 1.0,
        source: "rounding",
    });
    let mut active_b = Vec::new();
    let mut pool_b = CutPool::new(2, CutPoolConfig::default());
    let bmap_b = BinaryMap::from_mip(&base_b, &Tolerances::default());
    let (st_b, _) = RootCutLoop::run(
        &orig_mip,
        &mut base_b,
        &mut work_b,
        &mut solver_b,
        &undo,
        &CliqueTable::new(bmap_b.clone()),
        &ImplicationGraph::new(bmap_b),
        &[],
        &mut active_b,
        &mut pool_b,
        &mut sol_b,
        &mut basis_b,
        &mut db_b,
        &mut inc_b,
        &mut inc_updates,
        true,
        &CutLoopConfig::default(),
        None,
    );
    assert_ne!(st_b, CutLoopStatus::Infeasible);
    assert!(
        db_b <= 1.0 + 1e-9,
        "dual_bound {:.8} overshot inc.obj 1.0 after RCF!",
        db_b
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn time_limit_and_oracle_budget_are_strictly_respected() {
    use crate::DualSimplexLpOracle;
    use nm_core::LpStatus;
    use nm_heur_fast::{LpOracle, LpOracleRequest};

    let mip = load_mip("p0201.mps.gz");

    // Zero time limit returns TimeLimit cleanly without panicking.
    let mut cfg = RootConfig::default();
    cfg.time_limit_s = Some(0.0);
    let res = run_root(&mip, &cfg).unwrap();
    assert_eq!(res.status, RootStatus::TimeLimit);

    // Zero iteration budget on DualSimplexLpOracle immediately returns IterationLimit.
    let mut oracle = DualSimplexLpOracle::new(
        mip.lp.clone(),
        None,
        DualSimplexConfig::default(),
        0,
        Some(1.0),
    );
    let req = LpOracleRequest {
        lower: &mip.lp.lower,
        upper: &mip.lp.upper,
        obj_override: None,
        sense_override: None,
        iter_limit: 100,
        warm_start: None,
    };
    let sol = oracle.solve_lp(&req);
    assert_eq!(sol.status, LpStatus::IterationLimit);
    assert!(oracle.is_exhausted());
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn algebraic_presolve_fallback_mode_matches_soundness() {
    let mip = load_mip("gt2.mps.gz");
    let mut cfg = RootConfig::default();
    cfg.preprocess.use_extended_presolve = false;
    let res = run_root(&mip, &cfg).unwrap();
    assert!(matches!(
        res.status,
        RootStatus::Optimal | RootStatus::ContinueToBb
    ));
    assert!(res.stats.extended_presolve.is_none());
    assert!(res.dual_bound <= 21166.0 + 1e-3);
    if let Some(ref inc) = res.incumbent {
        verify_mip_feasible(&mip, &inc.orig_primal, &Tolerances::default()).unwrap();
        assert!(inc.obj >= 21166.0 - 1e-3);
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn root_pipeline_on_tier1_extra_and_tier2_miplib2017_instances() {
    let tol = Tolerances::default();
    let instances: &[(&str, f64)] = &[
        ("sp150x300d.mps.gz", 69.0),
        ("p200x1188c.mps.gz", 15078.0),
        ("mik-250-20-75-4.mps.gz", -52301.0),
        ("tr12-30.mps.gz", 130595.9999999999),
        ("beasleyC3.mps.gz", 753.9999999999128),
        ("pg5_34.mps.gz", -14339.35345),
        ("mas76.mps.gz", 40005.05398999999),
        ("eil33-2.mps.gz", 934.007915999999),
    ];

    let mut total_gap_closed = 0.0;
    let mut measured = 0usize;
    let mut incumbents_found = 0usize;

    eprintln!(
        "\n{:<16} {:>12} {:>12} {:>12} {:>7} {:>6} {:>5} {:>11} {:>8}",
        "T1+/T2 Instance", "RawLP", "RootDB", "RefObj", "GapCl%", "Cuts", "Rnds", "IncObj", "TimeMs"
    );

    for &(file, ref_obj) in instances {
        let mip = load_mip(file);
        let raw_lp_obj = solve_lp(&mip.lp, &DualSimplexConfig::default()).obj;
        let res = run_root_default(&mip)
            .unwrap_or_else(|e| panic!("{file}: run_root failed: {e}"));

        assert!(
            matches!(res.status, RootStatus::Optimal | RootStatus::ContinueToBb),
            "{file}: unexpected status {:?}",
            res.status
        );
        let scale = 1.0 + ref_obj.abs();
        assert!(
            res.dual_bound <= ref_obj + 1e-5 * scale,
            "{file}: INVALID ROOT DUAL BOUND {:.8} > ref_obj {:.8}",
            res.dual_bound,
            ref_obj
        );

        let inc_str = if let Some(ref inc) = res.incumbent {
            incumbents_found += 1;
            verify_mip_feasible(&mip, &inc.orig_primal, &tol)
                .unwrap_or_else(|e| panic!("{file}: incumbent failed original feasibility: {e}"));
            assert!(
                inc.obj >= ref_obj - 1e-5 * scale,
                "{file}: INVALID INCUMBENT {:.8} < ref_obj {:.8}",
                inc.obj,
                ref_obj
            );
            format!("{:.2}", inc.obj)
        } else {
            "-".to_string()
        };

        let init_gap = ref_obj - raw_lp_obj;
        let gap_pct = if init_gap > 1e-7 * scale {
            let p = ((res.dual_bound - raw_lp_obj) / init_gap * 100.0).clamp(0.0, 100.0);
            total_gap_closed += p;
            measured += 1;
            p
        } else {
            100.0
        };

        let name = file.trim_end_matches(".mps.gz");
        eprintln!(
            "{:<16} {:>12.2} {:>12.2} {:>12.2} {:>6.1}% {:>6} {:>5} {:>11} {:>7.1}ms | kept={} purged={} rc_int={} | pre={:.1} prob={:.1} lp={:.1} h1={:.1} cut={:.1} h2={:.1} | fc={} ib={} scg={} gmi={}",
            name,
            raw_lp_obj,
            res.dual_bound,
            ref_obj,
            gap_pct,
            res.stats.cut_loop.cuts_added,
            res.stats.cut_loop.rounds,
            inc_str,
            res.stats.total_time_s * 1000.0,
            res.active_cuts.len(),
            res.stats.cuts_purged,
            res.stats.rc_fixed_total,
            (res.stats.presolve1_time_s + res.stats.presolve2_time_s) * 1000.0,
            res.stats.probing_time_s * 1000.0,
            res.stats.root_lp_time_s * 1000.0,
            res.stats.heuristics_pre_cuts_time_s * 1000.0,
            res.stats.cut_loop_time_s * 1000.0,
            res.stats.heuristics_post_cuts_time_s * 1000.0,
            res.stats.cut_loop.flow_cover_generated,
            res.stats.cut_loop.impl_bound_generated,
            res.stats.cut_loop.strong_cg_generated,
            res.stats.cut_loop.gmi_generated,
        );
    }

    let avg = if measured > 0 {
        total_gap_closed / (measured as f64)
    } else {
        0.0
    };
    eprintln!(
        "\nT1+/T2 Summary: avg_gap_closed={:.1}% ({} measured), incumbents={}/{}",
        avg,
        measured,
        incumbents_found,
        instances.len()
    );
    assert!(avg >= 30.0, "expected strong T1+/T2 gap closure, got {:.1}%", avg);
    assert!(incumbents_found >= 6, "expected >= 6/8 incumbents, got {}", incumbents_found);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_root_cut_purging_zero_gain_and_handoff_cap() {
    // 1. Zero-gain purge on pk1: root cuts yield 0 DB gain, so ALL root cuts must be purged
    // before B&B handoff!
    let pk1 = load_mip("pk1.mps.gz");
    let res_pk1 = run_root_default(&pk1).expect("pk1 root");
    assert_eq!(res_pk1.status, RootStatus::ContinueToBb);
    assert_eq!(
        res_pk1.active_cuts.len(),
        0,
        "pk1 zero-gain root cuts must be purged to 0 before handoff, got {}",
        res_pk1.active_cuts.len()
    );
    assert_eq!(res_pk1.reduced_mip.n_rows(), res_pk1.base_n_rows);
    assert!(res_pk1
        .basis
        .as_ref()
        .expect("pk1 basis")
        .is_valid(res_pk1.reduced_mip.n_rows(), res_pk1.reduced_mip.n_cols()));
    assert!(res_pk1.dual_bound <= 11.0 + 1e-5);
    eprintln!(
        "pk1 purge: added={} purged={} kept={} time={:.1}ms",
        res_pk1.stats.cut_loop.cuts_added,
        res_pk1.stats.cuts_purged,
        res_pk1.active_cuts.len(),
        res_pk1.stats.total_time_s * 1000.0
    );

    // 2. Active cut purging + cap on mik-250-20-75-4 and dcmulti.
    for &(file, ref_obj) in &[
        ("mik-250-20-75-4.mps.gz", -52301.0f64),
        ("dcmulti.mps.gz", 188182.0f64),
        ("p0201.mps.gz", 7615.0f64),
    ] {
        let mip = load_mip(file);
        let res = run_root_default(&mip).expect(file);
        let scale = 1.0 + ref_obj.abs();
        assert!(res.dual_bound <= ref_obj + 1e-5 * scale);
        let cap = res.base_n_rows.max(120).min(400);
        assert!(
            res.active_cuts.len() <= cap + res.stats.static_symmetry_cuts,
            "{file}: kept {} cuts > cap {}",
            res.active_cuts.len(),
            cap
        );
        assert_eq!(
            res.reduced_mip.n_rows(),
            res.base_n_rows + res.active_cuts.len()
        );
        assert!(res
            .basis
            .as_ref()
            .unwrap()
            .is_valid(res.reduced_mip.n_rows(), res.reduced_mip.n_cols()));
        assert!(
            res.stats.cuts_purged > 0 || res.stats.cut_loop.cuts_added <= cap,
            "{file}: expected slack/excess cuts to be purged (added={}, kept={}, purged={})",
            res.stats.cut_loop.cuts_added,
            res.active_cuts.len(),
            res.stats.cuts_purged
        );
    }
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn regression_opt1217_root_epigraph_and_refutation_speed() {
    let tol = Tolerances::default();
    let mip = load_mip("opt1217.mps.gz");
    let res = run_root_default(&mip).expect("opt1217 root");
    eprintln!(
        "opt1217: status={:?} db={:.4} inc={:?} time={:.1}ms cuts={} rounds={}",
        res.status,
        res.dual_bound,
        res.incumbent.as_ref().map(|i| i.obj),
        res.stats.total_time_s * 1000.0,
        res.stats.cut_loop.cuts_added,
        res.stats.cut_loop.rounds
    );
    assert_eq!(
        res.status,
        RootStatus::Optimal,
        "opt1217 must close to Optimal at root via epigraph ImplInt + single-obj refutation"
    );
    assert!((res.dual_bound - (-16.0)).abs() <= 1e-5);
    let inc = res.incumbent.as_ref().expect("opt1217 incumbent");
    assert!((inc.obj - (-16.0)).abs() <= 1e-5);
    verify_mip_feasible(&mip, &inc.orig_primal, &tol).unwrap();
    assert!(
        res.stats.total_time_s < 0.25,
        "opt1217 root took {:.1}ms, expected < 250ms",
        res.stats.total_time_s * 1000.0
    );

    // Pure-binary MIPs skip FlowCover/ImplBound and gap-gated pre-cut heuristics keep f2gap40400 fast.
    let f2 = load_mip("f2gap40400.mps.gz");
    let res_f2 = run_root_default(&f2).expect("f2gap40400 root");
    assert_eq!(res_f2.status, RootStatus::Optimal);
    assert_eq!(res_f2.stats.cut_loop.flow_cover_generated, 0);
    assert_eq!(res_f2.stats.cut_loop.impl_bound_generated, 0);
    assert!(res_f2.stats.rc_fixed_total > 0);
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn regression_air05_auto_barrier_dispatch_and_root_lp_speed() {
    use crate::{should_use_barrier, solve_root_lp, RootLpConfig};
    use nm_simplex_dual::DualStatus;

    let mip = load_mip("air05.mps.gz");
    let cfg = RootLpConfig::default();
    assert!(
        !should_use_barrier(&mip.lp, &cfg),
        "Auto must NOT dispatch Barrier on air05 (m={} < 1000)",
        mip.n_rows()
    );

    let t0 = std::time::Instant::now();
    let out = solve_root_lp(&mip.lp, &cfg, Some(5.0)).expect("air05 root LP");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "air05 root LP: status={:?} used_barrier={} obj={:.4} iters={} time={:.1}ms",
        out.status, out.used_barrier, out.solution.obj, out.simplex_iters, ms
    );
    assert!(!out.used_barrier);
    assert_eq!(out.status, DualStatus::Optimal);
    assert!((out.solution.obj - 25877.609).abs() < 0.05);
    assert!(ms < 500.0, "air05 root LP took {:.1}ms, expected < 500ms", ms);
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn regression_dano3_3_strict_deadline_and_certified_dual_bound() {
    use crate::{solve_root_lp, RootLpConfig};
    use nm_simplex_dual::DualStatus;

    let mip = load_mip("dano3_3.mps.gz");

    // 1. Auto path with tight 0.5s deadline must respect wall clock and never overshoot ref_obj.
    let mut cfg = RootConfig::default();
    cfg.time_limit_s = Some(0.5);
    let t0 = std::time::Instant::now();
    let res = run_root(&mip, &cfg).expect("dano3_3 root");
    let wall_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "dano3_3 Auto(0.5s): status={:?} wall={:.3}s db={:.4} used_barrier={} iters={}",
        res.status, wall_s, res.dual_bound, res.stats.used_barrier, res.stats.root_lp_iters
    );
    assert!(
        wall_s < 1.25,
        "dano3_3 Auto(0.5s) overran deadline: wall={:.3}s",
        wall_s
    );
    if res.dual_bound.is_finite() {
        assert!(
            res.dual_bound <= 576.344633 + 1e-3,
            "dano3_3 dual_bound {:.6} overshot ref_obj 576.344633!",
            res.dual_bound
        );
    }

    // 2. Forced BarrierCrossover path with tight 0.5s time limit must NEVER fall through into
    // a second full DualSimplexSolver solve on Barrier TimeLimit!
    let mut bcfg = RootLpConfig::default();
    bcfg.method = RootLpMethod::BarrierCrossover;
    let t1 = std::time::Instant::now();
    let bout = solve_root_lp(&mip.lp, &bcfg, Some(0.5)).expect("dano3_3 barrier LP");
    let bwall_s = t1.elapsed().as_secs_f64();
    eprintln!(
        "dano3_3 Barrier(0.5s): status={:?} wall={:.3}s used_barrier={} bar_iters={} ds_iters={}",
        bout.status, bwall_s, bout.used_barrier, bout.barrier_iters, bout.simplex_iters
    );
    if bout.status == DualStatus::TimeLimit {
        assert_eq!(
            bout.simplex_iters, 0,
            "Barrier TimeLimit must not fall through into a second DualSimplex solve"
        );
    }
}

#[test]
fn regression_obj_granularity_exact_bit_checks_and_no_noise_overshoot() {
    use crate::{compute_root_obj_granularity, RootObjGranularity};

    // 1. Safe granularity rounding must NEVER round +1.36e-12 simplex noise at 0.0 up to 1.0!
    let gran = RootObjGranularity {
        offset_min: 0.0,
        step: 1.0,
    };
    assert!(
        gran.round_dual_bound(1.3642420526593924e-12) < 1e-6,
        "tiny positive simplex noise at 0.0 falsely rounded up to 1.0!"
    );
    assert!(gran.round_dual_bound(5e-8) < 1e-6);
    assert_eq!(gran.round_dual_bound(1e-5), 1.0);
    assert_eq!(gran.round_dual_bound(-17.99), -17.0);
    assert!(gran.round_dual_bound(-18.0 + 5e-8) < -17.99);

    // 2. Exact bit check: tiny non-zero cost 1e-12 must return None (never loose tolerance!).
    let lp = LpProblem {
        name: "tiny_cost_no_gran".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1e-12],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 1e9],
        row_sense: vec![RowSense::Le],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 1.0)]).unwrap(),
        csr: None,
        col_names: vec!["x0".into(), "x1".into()],
        row_names: vec!["r0".into()],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Continuous]).unwrap();
    assert!(
        compute_root_obj_granularity(&mip, 1, 0.0).is_none(),
        "tiny nonzero cost 1e-12 must reject ObjGranularity!"
    );
}
