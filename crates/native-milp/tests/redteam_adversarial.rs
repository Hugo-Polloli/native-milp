//! Gen 3 Step 3A Adversarial Red-Team Test Suite for `native-milp` 1.0.
//!
//! Pure Rust, zero external dependencies. Exercises `NativeMilpSolver` end-to-end
//! across 1T and 8T and `Default` / `FastTree` / `CutsHeavy` / `BarrierRoot` profiles
//! on pathological model shapes, sense/offset/range/bounds torture, infeasible and
//! unbounded edge cases, numerical cancellation and scaling traps, granularity rounding
//! guards, certified simplex dual bounds under TimeLimit, and 1T == 8T soundness.

use std::path::PathBuf;

use native_milp::{
    exact_eval_obj, exact_feasibility_metrics, load_mip_file, NativeMilpSolver, SolveReport,
    SolverConfig, SolverProfile,
};
use nm_core::{
    CscMatrix, LpProblem, MipProblem, MipStatus, RowSense, Sense, Tolerances, Triplet, VarType,
};
use nm_node::{BcNodeConfig, BcSharedContext, ObjGranularity};
use nm_presolve::verify_mip_feasible;
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};

const PROFILES: [SolverProfile; 4] = [
    SolverProfile::Default,
    SolverProfile::FastTree,
    SolverProfile::CutsHeavy,
    SolverProfile::BarrierRoot,
];

const THREAD_COUNTS: [usize; 2] = [1, 8];

fn bench_miplib_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("miplib")
}

/// Deterministic zero-dependency Xorshift64 PRNG.
struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn gen_range_usize(&mut self, lo: usize, hi_excl: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi_excl - lo)
    }

    fn gen_range_i64(&mut self, lo: i64, hi_incl: i64) -> i64 {
        let span = (hi_incl - lo + 1) as u64;
        lo + (self.next_u64() % span) as i64
    }

    fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct RowSpec {
    entries: Vec<(usize, f64)>,
    sense: RowSense,
    rhs: f64,
    range_val: f64,
}

impl RowSpec {
    fn le(entries: Vec<(usize, f64)>, rhs: f64) -> Self {
        Self {
            entries,
            sense: RowSense::Le,
            rhs,
            range_val: 0.0,
        }
    }

    fn ge(entries: Vec<(usize, f64)>, rhs: f64) -> Self {
        Self {
            entries,
            sense: RowSense::Ge,
            rhs,
            range_val: 0.0,
        }
    }

    fn eq(entries: Vec<(usize, f64)>, rhs: f64) -> Self {
        Self {
            entries,
            sense: RowSense::Eq,
            rhs,
            range_val: 0.0,
        }
    }

    fn range(entries: Vec<(usize, f64)>, rhs: f64, range_val: f64) -> Self {
        Self {
            entries,
            sense: RowSense::Range,
            rhs,
            range_val,
        }
    }
}

fn build_mip(
    name: &str,
    sense: Sense,
    obj_offset: f64,
    obj: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    var_types: Vec<VarType>,
    rows: Vec<RowSpec>,
) -> MipProblem {
    let n = obj.len();
    let m = rows.len();
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);

    for (i, row) in rows.into_iter().enumerate() {
        row_sense.push(row.sense);
        rhs.push(row.rhs);
        range_val.push(row.range_val);
        for (j, val) in row.entries {
            triplets.push(Triplet::new(i as u32, j as u32, val));
        }
    }

    let csc = if triplets.is_empty() {
        CscMatrix::zeros(m, n)
    } else {
        CscMatrix::from_triplets(m, n, &triplets).expect("valid triplets")
    };

    let mut lp = LpProblem {
        name: name.to_string(),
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
    MipProblem::new(lp, var_types).expect("valid MipProblem")
}

fn solve_exact(
    mip: &MipProblem,
    profile: SolverProfile,
    threads: usize,
    time_limit_s: f64,
) -> SolveReport {
    let mut cfg = SolverConfig::from_profile(profile);
    cfg.threads = threads;
    cfg.time_limit_s = Some(time_limit_s);
    cfg.mip_rel_gap = 0.0;
    cfg.mip_abs_gap = 0.0;
    NativeMilpSolver::new(cfg)
        .solve(mip)
        .unwrap_or_else(|e| panic!("solve failed on {} ({:?}, T={threads}): {e}", mip.lp.name, profile))
}

fn assert_dual_no_overshoot(
    label: &str,
    sense: Sense,
    dual_bound: f64,
    ref_obj: f64,
    rel_tol: f64,
) {
    let eps = rel_tol * (1.0 + ref_obj.abs());
    match sense {
        Sense::Min => assert!(
            dual_bound <= ref_obj + eps,
            "{label}: Min dual bound overshoot: dual_bound={dual_bound:.12} > ref_obj={ref_obj:.12} (eps={eps:.3e})"
        ),
        Sense::Max => assert!(
            dual_bound >= ref_obj - eps,
            "{label}: Max dual bound overshoot: dual_bound={dual_bound:.12} < ref_obj={ref_obj:.12} (eps={eps:.3e})"
        ),
    }
}

fn assert_optimal_verified(
    label: &str,
    mip: &MipProblem,
    report: &SolveReport,
    expected_obj: f64,
    obj_rel_tol: f64,
    max_viol_tol: f64,
) {
    assert_eq!(
        report.status,
        MipStatus::Optimal,
        "{label}: expected Optimal, got {:?} (obj={:?}, db={:?})",
        report.status,
        report.obj,
        report.dual_bound
    );
    let obj = report
        .obj
        .unwrap_or_else(|| panic!("{label}: Optimal missing obj"));
    let obj_eps = obj_rel_tol * (1.0 + expected_obj.abs());
    assert!(
        (obj - expected_obj).abs() <= obj_eps,
        "{label}: obj={obj:.12} != expected={expected_obj:.12} (diff={:.3e}, eps={obj_eps:.3e})",
        (obj - expected_obj).abs()
    );
    let db = report
        .dual_bound
        .unwrap_or_else(|| panic!("{label}: Optimal missing dual_bound"));
    assert_dual_no_overshoot(label, mip.lp.sense, db, obj, obj_rel_tol.max(1e-6));
    assert_dual_no_overshoot(label, mip.lp.sense, db, expected_obj, obj_rel_tol.max(1e-6));

    let primal = report
        .primal
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: Optimal missing primal"));
    assert_eq!(primal.len(), mip.n_cols(), "{label}: primal len mismatch");
    let tol = Tolerances::default();
    verify_mip_feasible(mip, primal, &tol)
        .unwrap_or_else(|e| panic!("{label}: verify_mip_feasible failed: {e}"));
    let metrics = exact_feasibility_metrics(mip, primal);
    assert!(
        metrics.all_finite && metrics.max_abs_viol() <= max_viol_tol,
        "{label}: exact_feasibility_metrics exceeded {max_viol_tol:.1e}: {metrics:?}"
    );
    let recomp = exact_eval_obj(mip, primal);
    assert!(
        (recomp - obj).abs() <= 1e-6 * (1.0 + obj.abs()),
        "{label}: exact_eval_obj={recomp:.12} != reported obj={obj:.12}"
    );
}

/// Exact brute-force MIP oracle for small models where every integral variable has finite
/// bounds. Enumerates every integer tuple and solves the remaining continuous LP (if any)
/// via `DualSimplexSolver`. Returns `Ok(Some(opt_obj))`, `Ok(None)` if infeasible, or
/// `Err("unbounded")` if an assignment yields an unbounded continuous LP.
fn brute_force_mip_opt(mip: &MipProblem) -> Result<Option<f64>, &'static str> {
    let n = mip.n_cols();
    let mut int_cols = Vec::new();
    let mut int_ranges = Vec::new();
    let mut has_cont = false;
    for j in 0..n {
        if mip.var_types[j].is_integral() {
            let mut lb = mip.lp.lower[j];
            let mut ub = mip.lp.upper[j];
            if mip.var_types[j] == VarType::Binary {
                lb = lb.max(0.0);
                ub = ub.min(1.0);
            }
            assert!(lb.is_finite() && ub.is_finite(), "brute_force requires finite int bounds");
            let lo = lb.ceil() as i64;
            let hi = ub.floor() as i64;
            if lo > hi {
                return Ok(None);
            }
            int_cols.push(j);
            int_ranges.push((lo, hi));
        } else {
            has_cont = true;
        }
    }

    let mut cur_vals: Vec<i64> = int_ranges.iter().map(|&(lo, _)| lo).collect();
    let mut best: Option<f64> = None;
    let sense = mip.lp.sense;
    let tol = Tolerances::default();

    loop {
        if !has_cont {
            let mut x = vec![0.0; n];
            for (&col, &v) in int_cols.iter().zip(cur_vals.iter()) {
                x[col] = v as f64;
            }
            let metrics = exact_feasibility_metrics(mip, &x);
            if metrics.all_finite && metrics.max_abs_viol() <= 1e-9 {
                let val = exact_eval_obj(mip, &x);
                best = Some(match best {
                    None => val,
                    Some(b) => match sense {
                        Sense::Min => b.min(val),
                        Sense::Max => b.max(val),
                    },
                });
            }
        } else {
            let mut lp = mip.lp.clone();
            for (&col, &v) in int_cols.iter().zip(cur_vals.iter()) {
                let vf = v as f64;
                lp.lower[col] = vf;
                lp.upper[col] = vf;
            }
            let mut dcfg = DualSimplexConfig::default();
            dcfg.tol = tol;
            dcfg.tol.feas = 1e-9;
            dcfg.tol.opt = 1e-9;
            let mut ds = DualSimplexSolver::new(&lp, dcfg).expect("brute_force LP init");
            let (st, sol) = ds.solve_with_status();
            match st {
                DualStatus::Optimal => {
                    let metrics = exact_feasibility_metrics(mip, &sol.primal);
                    if metrics.all_finite && metrics.max_abs_viol() <= 1e-7 {
                        let val = exact_eval_obj(mip, &sol.primal);
                        best = Some(match best {
                            None => val,
                            Some(b) => match sense {
                                Sense::Min => b.min(val),
                                Sense::Max => b.max(val),
                            },
                        });
                    }
                }
                DualStatus::Infeasible => {}
                DualStatus::Unbounded => return Err("unbounded"),
                other => panic!("brute_force LP unexpected status {other:?}"),
            }
        }

        // Advance odometer.
        let mut pos = int_cols.len();
        while pos > 0 {
            pos -= 1;
            if cur_vals[pos] < int_ranges[pos].1 {
                cur_vals[pos] += 1;
                for k in (pos + 1)..int_cols.len() {
                    cur_vals[k] = int_ranges[k].0;
                }
                break;
            }
            if pos == 0 {
                return Ok(best);
            }
        }
        if int_cols.is_empty() {
            return Ok(best);
        }
    }
}

// =============================================================================
// 1. Degenerate / Boundary / Pathological Model Shapes
// =============================================================================

#[test]
fn redteam_01_empty_0x0_min_and_max_with_offsets() {
    for sense in [Sense::Min, Sense::Max] {
        for offset in [0.0, -42.5, 1e5] {
            let mut lp = LpProblem::empty(format!("empty_0x0_{sense:?}_{offset}"), sense);
            lp.obj_offset = offset;
            let mip = MipProblem::from_lp(lp);

            for profile in PROFILES {
                for threads in THREAD_COUNTS {
                    let rep = solve_exact(&mip, profile, threads, 5.0);
                    let label = format!("0x0 {sense:?} off={offset} {profile:?} T={threads}");
                    assert_optimal_verified(&label, &mip, &rep, offset, 1e-9, 1e-9);
                }
            }
        }
    }
}

#[test]
fn redteam_02_zero_rows_0xn_finite_and_unbounded() {
    // 2a. 0xn finite bounds (mixed binary + integer + continuous), Min and Max, nonzero offset.
    for sense in [Sense::Min, Sense::Max] {
        let offset = match sense {
            Sense::Min => -123.5,
            Sense::Max => 456.25,
        };
        let mip = build_mip(
            &format!("0xn_finite_{sense:?}"),
            sense,
            offset,
            vec![3.0, -5.0, 2.5, -4.0, 0.0],
            vec![0.0, -7.0, -3.5, 0.0, -10.0],
            vec![1.0, -2.0, 4.5, 1.0, f64::INFINITY],
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Continuous,
                VarType::Binary,
                VarType::Integer,
            ],
            vec![],
        );
        // x0 in [0,1] c=3; x1 in [-7,-2] c=-5; x2 in [-3.5,4.5] c=2.5; x3 in [0,1] c=-4; x4 c=0.
        let expected = match sense {
            // Min: x0=0, x1=-2 (+10), x2=-3.5 (-8.75), x3=1 (-4), x4=any (0) => -2.75
            Sense::Min => offset + (0.0 + 10.0 - 8.75 - 4.0),
            // Max: x0=1 (+3), x1=-7 (+35), x2=4.5 (+11.25), x3=0 (0), x4=any => +49.25
            Sense::Max => offset + (3.0 + 35.0 + 11.25 + 0.0),
        };
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(&mip, profile, threads, 5.0);
                let label = format!("0xn_finite {sense:?} {profile:?} T={threads}");
                assert_optimal_verified(&label, &mip, &rep, expected, 1e-7, 1e-7);
            }
        }
    }

    // 2b. 0xn unbounded (both continuous and integer unbounded directions, Min & Max).
    let unbounded_cases = [
        (
            "0xn_unb_cont_min",
            Sense::Min,
            vec![-2.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, 1.0],
            vec![VarType::Continuous, VarType::Binary],
        ),
        (
            "0xn_unb_int_min",
            Sense::Min,
            vec![-3.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, 1.0],
            vec![VarType::Integer, VarType::Binary],
        ),
        (
            "0xn_unb_int_neg_dir_min",
            Sense::Min,
            vec![2.0, 1.0],
            vec![f64::NEG_INFINITY, 0.0],
            vec![5.0, 1.0],
            vec![VarType::Integer, VarType::Binary],
        ),
        (
            "0xn_unb_int_max",
            Sense::Max,
            vec![4.0, -1.0],
            vec![-5.0, 0.0],
            vec![f64::INFINITY, 1.0],
            vec![VarType::Integer, VarType::Binary],
        ),
    ];

    for (name, sense, obj, lb, ub, vt) in unbounded_cases {
        let mip = build_mip(name, sense, 10.0, obj, lb, ub, vt, vec![]);
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(&mip, profile, threads, 5.0);
                assert!(
                    matches!(
                        rep.status,
                        MipStatus::Unbounded | MipStatus::InfeasibleOrUnbounded
                    ),
                    "{name} {profile:?} T={threads}: expected Unbounded, got {:?}",
                    rep.status
                );
                assert!(
                    rep.primal.is_none(),
                    "{name} {profile:?} T={threads}: unbounded must not return primal"
                );
            }
        }
    }
}

#[test]
fn redteam_03_zero_cols_mx0_feasible_and_infeasible() {
    for sense in [Sense::Min, Sense::Max] {
        let mip_feas = build_mip(
            &format!("mx0_feas_{sense:?}"),
            sense,
            17.25,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![
                RowSpec::le(vec![], 1.0),
                RowSpec::ge(vec![], -2.5),
                RowSpec::eq(vec![], 0.0),
                RowSpec::range(vec![], -1.0, 3.0), // [-1, 2]
                RowSpec::range(vec![], 2.0, -3.0), // [-1, 2] via negative range_val
            ],
        );

        let mip_infeas_ge = build_mip(
            &format!("mx0_infeas_ge_{sense:?}"),
            sense,
            0.0,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![RowSpec::le(vec![], 1.0), RowSpec::ge(vec![], 1.0)],
        );

        let mip_infeas_range = build_mip(
            &format!("mx0_infeas_range_{sense:?}"),
            sense,
            0.0,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![RowSpec::range(vec![], 2.0, -1.0)], // [1, 2], violated by 0
        );

        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep_f = solve_exact(&mip_feas, profile, threads, 5.0);
                assert_optimal_verified(
                    &format!("mx0_feas {sense:?} {profile:?} T={threads}"),
                    &mip_feas,
                    &rep_f,
                    17.25,
                    1e-9,
                    1e-9,
                );

                for (tag, mip_inf) in [("ge", &mip_infeas_ge), ("range", &mip_infeas_range)] {
                    let rep_i = solve_exact(mip_inf, profile, threads, 5.0);
                    assert_eq!(
                        rep_i.status,
                        MipStatus::Infeasible,
                        "mx0_infeas_{tag} {sense:?} {profile:?} T={threads}: expected Infeasible, got {:?}",
                        rep_i.status
                    );
                    assert!(rep_i.primal.is_none());
                }
            }
        }
    }
}

#[test]
fn redteam_04_all_fixed_feasible_and_infeasible() {
    for sense in [Sense::Min, Sense::Max] {
        let offset = -50.0;
        // x0=1 (bin), x1=-3 (int), x2=2.5 (cont), x3=0 (bin)
        // obj = offset + 4*1 + (-2)*(-3) + 6*2.5 + 9*0 = -50 + 4 + 6 + 15 = -25
        let mip_feas = build_mip(
            &format!("all_fixed_feas_{sense:?}"),
            sense,
            offset,
            vec![4.0, -2.0, 6.0, 9.0],
            vec![1.0, -3.0, 2.5, 0.0],
            vec![1.0, -3.0, 2.5, 0.0],
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Continuous,
                VarType::Binary,
            ],
            vec![
                RowSpec::le(vec![(0, 2.0), (1, -1.0), (2, 1.0)], 7.5), // 2 + 3 + 2.5 = 7.5 <= 7.5
                RowSpec::eq(vec![(0, 1.0), (1, 1.0), (2, 2.0)], 3.0),  // 1 - 3 + 5 = 3
                RowSpec::range(vec![(1, 2.0), (2, 4.0)], 5.0, -2.0),   // [3, 5], act = -6 + 10 = 4
            ],
        );

        let mip_infeas = build_mip(
            &format!("all_fixed_infeas_{sense:?}"),
            sense,
            offset,
            vec![4.0, -2.0, 6.0, 9.0],
            vec![1.0, -3.0, 2.5, 0.0],
            vec![1.0, -3.0, 2.5, 0.0],
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Continuous,
                VarType::Binary,
            ],
            vec![RowSpec::le(vec![(0, 2.0), (1, -1.0), (2, 1.0)], 7.0)], // 7.5 <= 7.0 infeasible
        );

        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep_f = solve_exact(&mip_feas, profile, threads, 5.0);
                assert_optimal_verified(
                    &format!("all_fixed_feas {sense:?} {profile:?} T={threads}"),
                    &mip_feas,
                    &rep_f,
                    -25.0,
                    1e-7,
                    1e-7,
                );

                let rep_i = solve_exact(&mip_infeas, profile, threads, 5.0);
                assert_eq!(
                    rep_i.status,
                    MipStatus::Infeasible,
                    "all_fixed_infeas {sense:?} {profile:?} T={threads}: got {:?}",
                    rep_i.status
                );
                assert!(rep_i.primal.is_none());
            }
        }
    }
}

#[test]
fn redteam_05_single_var_binary_integer_continuous() {
    for sense in [Sense::Min, Sense::Max] {
        // 5a. Feasible single-var binary, integer, continuous.
        let cases: [(&str, VarType, f64, f64, f64, f64, RowSpec, f64); 3] = [
            (
                "single_bin",
                VarType::Binary,
                0.0,
                1.0,
                -3.0,
                10.0,
                RowSpec::ge(vec![(0, 2.0)], 1.0), // forces x=1
                7.0,
            ),
            (
                "single_int",
                VarType::Integer,
                -10.0,
                -2.0,
                match sense {
                    Sense::Min => 2.5,
                    Sense::Max => -2.5,
                },
                5.0,
                RowSpec::range(vec![(0, 2.0)], -11.0, 6.0), // 2x in [-11, -5] => x in [-5, -3]
                match sense {
                    Sense::Min => 5.0 + 2.5 * (-5.0),
                    Sense::Max => 5.0 + (-2.5) * (-5.0),
                },
            ),
            (
                "single_cont",
                VarType::Continuous,
                -5.0,
                5.0,
                match sense {
                    Sense::Min => 3.0,
                    Sense::Max => -3.0,
                },
                1.25,
                RowSpec::eq(vec![(0, 2.0)], 1.0), // x = 0.5
                match sense {
                    Sense::Min => 1.25 + 1.5,
                    Sense::Max => 1.25 - 1.5,
                },
            ),
        ];

        for (tag, vt, lb, ub, c, off, row, expected) in cases {
            let mip = build_mip(
                &format!("{tag}_{sense:?}"),
                sense,
                off,
                vec![c],
                vec![lb],
                vec![ub],
                vec![vt],
                vec![row],
            );
            for profile in PROFILES {
                for threads in THREAD_COUNTS {
                    let rep = solve_exact(&mip, profile, threads, 5.0);
                    assert_optimal_verified(
                        &format!("{tag} {sense:?} {profile:?} T={threads}"),
                        &mip,
                        &rep,
                        expected,
                        1e-7,
                        1e-7,
                    );
                }
            }
        }

        // 5b. Infeasible single-var binary and integer (2x == 1).
        for (tag, vt) in [("single_bin_inf", VarType::Binary), ("single_int_inf", VarType::Integer)]
        {
            let mip = build_mip(
                &format!("{tag}_{sense:?}"),
                sense,
                0.0,
                vec![1.0],
                vec![0.0],
                vec![1.0],
                vec![vt],
                vec![RowSpec::eq(vec![(0, 2.0)], 1.0)],
            );
            for profile in PROFILES {
                for threads in THREAD_COUNTS {
                    let rep = solve_exact(&mip, profile, threads, 5.0);
                    assert_eq!(
                        rep.status,
                        MipStatus::Infeasible,
                        "{tag} {sense:?} {profile:?} T={threads}: got {:?}",
                        rep.status
                    );
                }
            }
        }
    }
}

#[test]
fn redteam_06_duplicate_redundant_rows_and_near_zero_extreme_coeffs() {
    // Mix duplicate rows, scaled duplicate rows, redundant zero rows, near-zero 1e-8 coeffs,
    // and 1e8 coeffs in one valid MIP verified against brute-force ground truth.
    // Analytical exact ground truth for redteam_06:
    // Row 5: 1e8*x3 + 1e-8*x0 + 1e8*x4 >= 1.5e8 => x3 + x4 >= 1.5 - 1e-16*x0
    // Row 6: x4 <= 2*x1 + 1.0
    // Row 0: x0 + x1 + x2 >= 2
    // Row 7: x2 + 1e-8*x4 <= 2.0 => integer x2 <= 2 (for x4 > 0, x2=2 gives 5e-9 <= 1e-6 feas tol;
    //   wait: exact mathematical feasibility has x2 <= 2 - 1e-8*x4, so x2 <= 1 if strictly exact!).
    // Avoid ambiguous tolerance boundary at 1e-8 by making RHS 2.0001 on row 7 so x2=2 is strictly feasible!
    let mip = build_mip(
        "dup_redundant_extreme_coeffs",
        Sense::Min,
        12.5,
        vec![5.0, 3.0, 2.0, 1.0, 4.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![1.0, 1.0, 3.0, 1.0, 5.0],
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Integer,
            VarType::Binary,
            VarType::Continuous,
        ],
        vec![
            // Duplicate exact rows: x0 + x1 + x2 >= 2
            RowSpec::ge(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 2.0),
            RowSpec::ge(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 2.0),
            // Scaled duplicate row: 1000*(x0 + x1 + x2) >= 2000
            RowSpec::ge(vec![(0, 1000.0), (1, 1000.0), (2, 1000.0)], 2000.0),
            // Redundant weaker row: x0 + x1 + x2 >= 1
            RowSpec::ge(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 1.0),
            // Redundant zero row: 0 <= 10
            RowSpec::le(vec![], 10.0),
            // Near-zero 1e-8 mixed with 1e8:
            // 1e8 * x3 + 1e-8 * x0 + 1e8 * x4 >= 1.5e8 (forces x3 + x4 >= 1.5)
            RowSpec::ge(vec![(0, 1e-8), (3, 1e8), (4, 1e8)], 1.5e8),
            // Coupling: x4 <= 2*x1 + 1.0
            RowSpec::le(vec![(4, 1.0), (1, -2.0)], 1.0),
            // Near-zero coeff 1e-8 on active constraint: x2 + 1e-8 * x4 <= 2.0001 (allows x2 = 2 strictly!)
            RowSpec::le(vec![(2, 1.0), (4, 1e-8)], 2.0001),
        ],
    );

    // Analytical exact optimum:
    // Best (x0, x1, x2) with x0+x1+x2 >= 2, x2 <= 2: (0, 0, 2) costs 4.0 (allows x4 <= 1.0).
    // With x4 <= 1.0, need x3 + x4 >= 1.5 => x3 = 1, x4 = 0.5, costs 1.0 + 4.0*0.5 = 3.0.
    // Total exact optimum = 12.5 + 4.0 + 3.0 = 19.5.
    let bf_opt = 19.5;

    for profile in PROFILES {
        for threads in THREAD_COUNTS {
            let rep = solve_exact(&mip, profile, threads, 10.0);
            let label = format!("dup_extreme {profile:?} T={threads}");
            assert_optimal_verified(&label, &mip, &rep, bf_opt, 1e-5, 1e-6);
        }
    }
}

// =============================================================================
// 2. Sense, Offset, Range & Bounds Torture
// =============================================================================

#[test]
fn redteam_07_max_sense_large_offsets_pos_neg_range_neg_int_free_vars() {
    // Mixed binary + negative-bounded integer [-10, -2] + free continuous (-inf, +inf) +
    // bounded continuous, with BOTH positive and negative RowSense::Range range_val,
    // tested for Sense::Max and Sense::Min with obj_offset in {-1e5, +1e5}.
    for sense in [Sense::Max, Sense::Min] {
        for offset in [-1e5, 1e5] {
            // x0: Binary [0, 1]
            // x1: Integer [-10, -2]
            // x2: Integer [-8, -3]
            // x3: Continuous (-inf, +inf) (free!)
            // x4: Continuous [-5.0, 12.0]
            // x5: Binary [0, 1]
            let mip = build_mip(
                &format!("torture_bounds_{sense:?}_{offset}"),
                sense,
                offset,
                vec![7.0, -3.5, 4.25, 2.0, -1.5, 9.0],
                vec![0.0, -10.0, -8.0, f64::NEG_INFINITY, -5.0, 0.0],
                vec![1.0, -2.0, -3.0, f64::INFINITY, 12.0, 1.0],
                vec![
                    VarType::Binary,
                    VarType::Integer,
                    VarType::Integer,
                    VarType::Continuous,
                    VarType::Continuous,
                    VarType::Binary,
                ],
                vec![
                    // Positive range_val: -12.0 <= x1 + x2 <= -12.0 + 4.5 = -7.5
                    RowSpec::range(vec![(1, 1.0), (2, 1.0)], -12.0, 4.5),
                    // Negative range_val: -2.0 - 5.0 = -7.0 <= 2*x0 + x1 + x3 <= -2.0
                    // (bounds the free variable x3 cleanly!)
                    RowSpec::range(vec![(0, 2.0), (1, 1.0), (3, 1.0)], -2.0, -5.0),
                    // Negative range_val: 10.0 - 6.0 = 4.0 <= x4 - x2 - 2*x5 <= 10.0
                    RowSpec::range(vec![(4, 1.0), (2, -1.0), (5, -2.0)], 10.0, -6.0),
                    // Equality linking free var x3 and x4 with integers:
                    // x3 - 0.5*x4 + 2*x5 - x0 == -1.0
                    RowSpec::eq(vec![(3, 1.0), (4, -0.5), (5, 2.0), (0, -1.0)], -1.0),
                    // Coupling inequality: 3*x0 + 2*x5 + x1 <= -3.0
                    RowSpec::le(vec![(0, 3.0), (5, 2.0), (1, 1.0)], -3.0),
                ],
            );

            let bf_opt = brute_force_mip_opt(&mip)
                .expect("brute force finite")
                .expect("brute force feasible");

            for profile in PROFILES {
                for threads in THREAD_COUNTS {
                    let rep = solve_exact(&mip, profile, threads, 10.0);
                    let label = format!("torture {sense:?} off={offset} {profile:?} T={threads}");
                    assert_optimal_verified(&label, &mip, &rep, bf_opt, 1e-6, 1e-7);
                }
            }
        }
    }
}

#[test]
fn redteam_08_cascading_root_rcf_multistage_undochain_sense_offset_range_bounds() {
    // Designed to trigger cascading root RCF restarts (>= 15 fixed binaries) AND multi-stage
    // UndoChain postsolve under Sense::Max + large +/-1e5 obj_offset + BOTH positive and
    // negative RowSense::Range + negative integer bounds [-10, -2] + free continuous var.
    let build_cascade_torture = |sense: Sense, obj_offset: f64| -> MipProblem {
        let n_bin = 36usize; // 12 cheap/active binaries, 24 expensive binaries for RCF
        let n_neg_int = 2usize; // negative integer vars in [-10, -2]
        let n_cont_vub = 36usize; // VUB continuous flows 0 <= y_j <= 8 * x_j
        let n_free = 1usize; // free continuous variable (-inf, +inf)
        let n = n_bin + n_neg_int + n_cont_vub + n_free;
        let idx_int = n_bin;
        let idx_vub = n_bin + n_neg_int;
        let idx_free = idx_vub + n_cont_vub;

        let sign = sense.sign();
        let mut obj = vec![0.0; n];
        let mut lower = vec![0.0; n];
        let mut upper = vec![1.0; n];
        let mut var_types = vec![VarType::Binary; n];

        for j in 0..n_bin {
            let c = if j < 12 {
                12.0 + (j as f64) * 1.5
            } else {
                600.0 + (j - 12) as f64 * 15.0
            };
            obj[j] = sign * c;
        }
        for k in 0..n_neg_int {
            let col = idx_int + k;
            var_types[col] = VarType::Integer;
            lower[col] = -10.0;
            upper[col] = -2.0;
            obj[col] = sign * (5.0 + 2.0 * k as f64);
        }
        for j in 0..n_cont_vub {
            let col = idx_vub + j;
            var_types[col] = VarType::Continuous;
            lower[col] = 0.0;
            upper[col] = 8.0;
            obj[col] = sign * 1.25;
        }
        var_types[idx_free] = VarType::Continuous;
        lower[idx_free] = f64::NEG_INFINITY;
        upper[idx_free] = f64::INFINITY;
        obj[idx_free] = sign * 3.0;

        let mut rows = Vec::new();

        // Row 0 (positive Range): 35.0 <= sum y_j <= 45.0 (forces >= 5 binaries active)
        rows.push(RowSpec::range(
            (0..n_cont_vub).map(|j| (idx_vub + j, 1.0)).collect(),
            35.0,
            10.0,
        ));

        // Row 1 (negative Range): -14.0 <= z0 + z1 <= -9.0 encoded via rhs=-9.0, range_val=-5.0
        rows.push(RowSpec::range(
            vec![(idx_int, 1.0), (idx_int + 1, 1.0)],
            -9.0,
            -5.0,
        ));

        // Row 2 (negative Range bounding free var):
        // 1.0 <= x_free - z0 + 0.5*x0 <= 6.0 encoded via rhs=6.0, range_val=-5.0
        rows.push(RowSpec::range(
            vec![(idx_free, 1.0), (idx_int, -1.0), (0, 0.5)],
            6.0,
            -5.0,
        ));

        // Row 3: coupling knapsack on binaries + negative int
        // sum_{j<12} (1 + j%3) x_j + sum_{j>=12} x_j - z1 >= 10.0
        let mut r3: Vec<(usize, f64)> = (0..n_bin)
            .map(|j| (j, if j < 12 { 1.0 + (j % 3) as f64 } else { 1.0 }))
            .collect();
        r3.push((idx_int + 1, -1.0));
        rows.push(RowSpec::ge(r3, 10.0));

        // VUB rows: y_j - 8 * x_j <= 0
        for j in 0..n_bin {
            rows.push(RowSpec::le(vec![(idx_vub + j, 1.0), (j, -8.0)], 0.0));
        }

        build_mip(
            &format!("cascade_rcf_{sense:?}_{obj_offset}"),
            sense,
            obj_offset,
            obj,
            lower,
            upper,
            var_types,
            rows,
        )
    };

    for (sense, offset) in [
        (Sense::Max, -1e5),
        (Sense::Max, 1e5),
        (Sense::Min, -1e5),
        (Sense::Min, 1e5),
    ] {
        let mip = build_cascade_torture(sense, offset);

        // Baseline without restarts (1T) to establish exact reference objective.
        let mut cfg_base = SolverConfig::from_profile(SolverProfile::Default);
        cfg_base.threads = 1;
        cfg_base.time_limit_s = Some(15.0);
        cfg_base.mip_rel_gap = 0.0;
        cfg_base.mip_abs_gap = 0.0;
        cfg_base.enable_restarts = false;
        cfg_base.max_root_restarts = 0;
        let rep_base = NativeMilpSolver::new(cfg_base)
            .solve(&mip)
            .expect("baseline solve");
        assert_eq!(rep_base.status, MipStatus::Optimal);
        let ref_obj = rep_base.obj.expect("ref_obj");
        assert_optimal_verified("cascade baseline", &mip, &rep_base, ref_obj, 1e-6, 1e-7);

        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let mut cfg = SolverConfig::from_profile(profile);
                cfg.threads = threads;
                cfg.time_limit_s = Some(15.0);
                cfg.mip_rel_gap = 0.0;
                cfg.mip_abs_gap = 0.0;
                cfg.enable_restarts = true;
                cfg.max_root_restarts = 8;
                let rep = NativeMilpSolver::new(cfg).solve(&mip).expect("cascade solve");
                let label = format!("cascade {sense:?} off={offset} {profile:?} T={threads}");
                assert_optimal_verified(&label, &mip, &rep, ref_obj, 1e-6, 1e-7);
            }
        }
    }
}

// =============================================================================
// 3. Infeasible & Unbounded Edge Cases
// =============================================================================

fn build_pigeonhole(pigeons: usize, holes: usize) -> MipProblem {
    let n = pigeons * holes;
    let obj = vec![1.0; n];
    let lower = vec![0.0; n];
    let upper = vec![1.0; n];
    let var_types = vec![VarType::Binary; n];
    let mut rows = Vec::new();
    // Each pigeon assigned to exactly 1 hole.
    for p in 0..pigeons {
        let entries = (0..holes).map(|h| (p * holes + h, 1.0)).collect();
        rows.push(RowSpec::eq(entries, 1.0));
    }
    // Each hole holds at most 1 pigeon.
    for h in 0..holes {
        let entries = (0..pigeons).map(|p| (p * holes + h, 1.0)).collect();
        rows.push(RowSpec::le(entries, 1.0));
    }
    build_mip(
        &format!("pigeonhole_{pigeons}_{holes}"),
        Sense::Min,
        0.0,
        obj,
        lower,
        upper,
        var_types,
        rows,
    )
}

#[test]
fn redteam_09_infeasible_edge_cases_lp_oddhole_pigeonhole_gcd_parity() {
    // 9a. LP-infeasible mixed MIP.
    let lp_inf = build_mip(
        "lp_infeasible_mip",
        Sense::Min,
        0.0,
        vec![1.0, 2.0, 3.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 5.0, 10.0],
        vec![VarType::Binary, VarType::Integer, VarType::Continuous],
        vec![
            RowSpec::le(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 2.0),
            RowSpec::ge(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 3.0),
        ],
    );

    // 9b. Odd 5-hole: LP feasible (x_i = 0.5, sum = 2.5 >= 2.5), MIP infeasible (max independent set = 2 < 3).
    let odd_5_hole = build_mip(
        "odd_5_hole_infeasible",
        Sense::Max,
        100.0,
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.0; 5],
        vec![1.0; 5],
        vec![VarType::Binary; 5],
        vec![
            RowSpec::le(vec![(0, 1.0), (1, 1.0)], 1.0),
            RowSpec::le(vec![(1, 1.0), (2, 1.0)], 1.0),
            RowSpec::le(vec![(2, 1.0), (3, 1.0)], 1.0),
            RowSpec::le(vec![(3, 1.0), (4, 1.0)], 1.0),
            RowSpec::le(vec![(4, 1.0), (0, 1.0)], 1.0),
            RowSpec::ge(
                vec![(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)],
                2.5,
            ),
        ],
    );

    // 9c. Pigeonhole PHP(4, 3): 4 pigeons into 3 holes.
    let php_4_3 = build_pigeonhole(4, 3);

    // 9d. GCD parity infeasible: 2*x0 + 4*x1 + 6*x2 == 3 (LP feasible, MIP infeasible).
    let gcd_parity = build_mip(
        "gcd_parity_infeasible",
        Sense::Min,
        0.0,
        vec![1.0, 2.0, 3.0],
        vec![0.0, 0.0, 0.0],
        vec![5.0, 5.0, 5.0],
        vec![VarType::Integer; 3],
        vec![RowSpec::eq(vec![(0, 2.0), (1, 4.0), (2, 6.0)], 3.0)],
    );

    // 9e. Negative-bound GCD parity infeasible: 2*x0 + 2*x1 == -5 with x0, x1 in [-5, -1].
    let neg_gcd_parity = build_mip(
        "neg_gcd_parity_infeasible",
        Sense::Max,
        -25.0,
        vec![3.0, -1.0],
        vec![-5.0, -5.0],
        vec![-1.0, -1.0],
        vec![VarType::Integer; 2],
        vec![RowSpec::eq(vec![(0, 2.0), (1, 2.0)], -5.0)],
    );

    let cases = [lp_inf, odd_5_hole, php_4_3, gcd_parity, neg_gcd_parity];
    for mip in &cases {
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(mip, profile, threads, 10.0);
                assert_eq!(
                    rep.status,
                    MipStatus::Infeasible,
                    "{} {profile:?} T={threads}: expected Infeasible, got {:?}",
                    mip.lp.name,
                    rep.status
                );
                assert!(
                    rep.primal.is_none(),
                    "{} {profile:?} T={threads}: Infeasible must not return primal",
                    mip.lp.name
                );
            }
        }
    }
}

#[test]
fn redteam_10_unbounded_and_dual_primal_infeasible_edge_cases() {
    // 10a. LP-unbounded-with-integer-vars where the MIP truly IS unbounded (Min and Max).
    let unb_mip_min = build_mip(
        "unb_mip_min",
        Sense::Min,
        0.0,
        vec![-2.0, -1.0, 1.0],
        vec![0.0, 0.0, 0.0],
        vec![f64::INFINITY, f64::INFINITY, 1.0],
        vec![VarType::Integer, VarType::Continuous, VarType::Binary],
        vec![
            // x0 - x1 == 0, so ray (t, t, 0) is integer-feasible with obj -3t -> -inf.
            RowSpec::eq(vec![(0, 1.0), (1, -1.0)], 0.0),
            RowSpec::ge(vec![(0, 1.0), (2, 1.0)], 1.0),
        ],
    );

    let unb_mip_max = build_mip(
        "unb_mip_max",
        Sense::Max,
        50.0,
        vec![3.0, 1.0, -2.0],
        vec![0.0, 0.0, 0.0],
        vec![f64::INFINITY, f64::INFINITY, 1.0],
        vec![VarType::Integer, VarType::Continuous, VarType::Binary],
        vec![
            RowSpec::le(vec![(1, 1.0), (0, -2.0)], 0.0),
            RowSpec::ge(vec![(0, 1.0), (2, 1.0)], 1.0),
        ],
    );

    for mip in [&unb_mip_min, &unb_mip_max] {
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(mip, profile, threads, 5.0);
                assert!(
                    matches!(
                        rep.status,
                        MipStatus::Unbounded | MipStatus::InfeasibleOrUnbounded
                    ),
                    "{} {profile:?} T={threads}: expected Unbounded/InfOrUnb, got {:?}",
                    mip.lp.name,
                    rep.status
                );
                assert!(
                    rep.primal.is_none(),
                    "{} {profile:?} T={threads}: must not emit primal",
                    mip.lp.name
                );
            }
        }
    }

    // 10b. LP-unbounded-with-integer-vars that is INFEASIBLE on the integer restriction!
    // 2*x0 + 2*x1 == 1 (x0, x1 in {0,1} -> LP feasible at (0.5, 0), MIP infeasible!)
    // + independent unbounded continuous y >= 0 with cost -1.
    // LP relaxation is unbounded, MIP is strictly infeasible (never Optimal!).
    let lp_unb_mip_inf = build_mip(
        "lp_unb_but_mip_infeasible",
        Sense::Min,
        0.0,
        vec![0.0, 0.0, -1.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 1.0, f64::INFINITY],
        vec![VarType::Binary, VarType::Binary, VarType::Continuous],
        vec![RowSpec::eq(vec![(0, 2.0), (1, 2.0)], 1.0)],
    );

    // 10c. Dual-infeasible AND primal-infeasible simultaneous pure LP:
    // x0 - x1 >= 1 and x0 - x1 <= 0 (primal infeasible), min -x0 - x1 with x0, x1 >= 0 (dual infeasible!).
    let primal_and_dual_inf_lp = build_mip(
        "primal_and_dual_infeasible_lp",
        Sense::Min,
        0.0,
        vec![-1.0, -1.0],
        vec![0.0, 0.0],
        vec![f64::INFINITY, f64::INFINITY],
        vec![VarType::Continuous, VarType::Continuous],
        vec![
            RowSpec::ge(vec![(0, 1.0), (1, -1.0)], 1.0),
            RowSpec::le(vec![(0, 1.0), (1, -1.0)], 0.0),
        ],
    );

    // 10d. Dual-infeasible AND primal-infeasible simultaneous MIP:
    let primal_and_dual_inf_mip = build_mip(
        "primal_and_dual_infeasible_mip",
        Sense::Min,
        0.0,
        vec![-1.0, -1.0, -5.0],
        vec![0.0, 0.0, 0.0],
        vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
        vec![VarType::Integer, VarType::Continuous, VarType::Integer],
        vec![
            RowSpec::ge(vec![(0, 1.0), (1, -1.0)], 1.0),
            RowSpec::le(vec![(0, 1.0), (1, -1.0)], 0.0),
        ],
    );

    for mip in [&lp_unb_mip_inf, &primal_and_dual_inf_lp, &primal_and_dual_inf_mip] {
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(mip, profile, threads, 5.0);
                assert!(
                    matches!(
                        rep.status,
                        MipStatus::Infeasible | MipStatus::InfeasibleOrUnbounded
                    ),
                    "{} {profile:?} T={threads}: expected Infeasible or InfeasibleOrUnbounded, got {:?}",
                    mip.lp.name,
                    rep.status
                );
                assert!(
                    rep.primal.is_none(),
                    "{} {profile:?} T={threads}: must not emit primal",
                    mip.lp.name
                );
            }
        }
    }
}

// =============================================================================
// 4. Numerical & Cancellation Red-Team
// =============================================================================

#[test]
fn redteam_11_cancellation_trap_1e16_end_to_end() {
    // Classic catastrophic cancellation trap:
    //   1e16 * x0 + 1.0 * x1 - 1e16 * x2 <= 0
    // With x0, x2 binary and x1 in [-10, 10] integer (or continuous), plus auxiliary rows
    // that force presolve/probing/cuts/B&B/postsolve to touch all variables.
    //
    // Variant A (Min): x0 + x2 >= 2 forces x0 = x2 = 1, so the row reduces to 1.0 * x1 <= 0;
    // combined with x1 >= -5 and extra binary x3 with x1 + 2*x3 >= -3:
    // min -10*x1 + x3 => optimal x0=1, x2=1, x1=0, x3=0 -> obj = 0.0.
    // A naive activity bound or cancellation bug can wrongly fix x1 <= -1e16 or claim infeasible!
    let trap_a = build_mip(
        "cancel_1e16_trap_a",
        Sense::Min,
        0.0,
        vec![1.0, -10.0, 1.0, 1.0],
        vec![0.0, -5.0, 0.0, 0.0],
        vec![1.0, 5.0, 1.0, 1.0],
        vec![
            VarType::Binary,
            VarType::Integer,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![
            RowSpec::le(vec![(0, 1e16), (1, 1.0), (2, -1e16)], 0.0),
            RowSpec::ge(vec![(0, 1.0), (2, 1.0)], 2.0),
            RowSpec::ge(vec![(1, 1.0), (3, 2.0)], -3.0),
        ],
    );

    // Variant B (Max): x0 and x2 are NOT pre-fixed; x0=1, x2=1 lets x1=0, while x0=0, x2=1
    // lets x1=5 (since -1e16 + 5 <= 0), and x0=1, x2=0 is infeasible (1e16 + x1 > 0).
    // Objective: max 20*x0 + 3*x1 - 5*x2 + 2*x3
    // With x0 + x3 <= 1:
    // - (x0=1, x2=1, x1=0, x3=0): obj = 15
    // - (x0=0, x2=1, x1=5, x3=1): obj = 0 + 15 - 5 + 2 = 12
    // - (x0=0, x2=0, x1=0, x3=1): obj = 2
    // True optimum is (x0=1, x2=1, x1=0, x3=0) -> obj = 15.0!
    // If presolve/probing erroneously treats `1e16*x0 + x1 - 1e16*x2 <= 0` as cutting off x0=1,x2=1,
    // it would drop to 12.0!
    let trap_b = build_mip(
        "cancel_1e16_trap_b",
        Sense::Max,
        -10.0,
        vec![20.0, 3.0, -5.0, 2.0],
        vec![0.0, -5.0, 0.0, 0.0],
        vec![1.0, 5.0, 1.0, 1.0],
        vec![
            VarType::Binary,
            VarType::Integer,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![
            RowSpec::le(vec![(0, 1e16), (1, 1.0), (2, -1e16)], 0.0),
            RowSpec::le(vec![(0, 1.0), (3, 1.0)], 1.0),
        ],
    );

    // Variant C (Min, continuous x1): 1e16*x0 + x1 - 1e16*x2 <= 0 with x0, x2 in [0, 2] int,
    // x1 in [0, 10] continuous, x0 + x2 >= 3 (so x0=2,x2=2 or x0=1,x2=2).
    let trap_c = build_mip(
        "cancel_1e16_trap_c_cont",
        Sense::Min,
        5.0,
        vec![4.0, -2.0, 7.0],
        vec![0.0, 0.0, 0.0],
        vec![2.0, 10.0, 2.0],
        vec![VarType::Integer, VarType::Continuous, VarType::Integer],
        vec![
            RowSpec::le(vec![(0, 1e16), (1, 1.0), (2, -1e16)], 0.0),
            RowSpec::ge(vec![(0, 1.0), (2, 1.0)], 3.0),
            RowSpec::le(vec![(1, 1.0), (0, -3.0)], 1.0),
        ],
    );

    let mut trap_failures = Vec::new();
    for (i, mip) in [&trap_a, &trap_b, &trap_c].iter().enumerate() {
        let bf_opt = brute_force_mip_opt(mip)
            .expect("brute force finite")
            .expect("brute force feasible");
        for profile in PROFILES {
            for threads in THREAD_COUNTS {
                let rep = solve_exact(mip, profile, threads, 10.0);
                if rep.status != MipStatus::Optimal
                    || rep.obj.map_or(true, |o| (o - bf_opt).abs() > 1e-6 * (1.0 + bf_opt.abs()))
                {
                    trap_failures.push(format!(
                        "trap[{i}] {} {profile:?} T={threads}: status={:?} obj={:?} db={:?} expected={bf_opt} nodes={}",
                        mip.lp.name, rep.status, rep.obj, rep.dual_bound, rep.telemetry.nodes
                    ));
                } else {
                    let label = format!("{} {profile:?} T={threads}", mip.lp.name);
                    assert_optimal_verified(&label, mip, &rep, bf_opt, 1e-6, 1e-7);
                }
            }
        }
    }
    assert!(
        trap_failures.is_empty(),
        "Cancellation trap failures ({}):\n{}",
        trap_failures.len(),
        trap_failures.join("\n")
    );
}

#[test]
fn redteam_12_high_dynamism_1e6_ta1_uum_and_30_vub_flow_networks() {
    // Part A: High-dynamism 1e6 row scaling trap (ta1-UUM-like: unbounded continuous flow vars
    // [0, +inf) + general integer capacity vars + binary routing vars, coefficient dynamism 1e6).
    let ta1_like = build_mip(
        "ta1_uum_like_1e6_dynamism",
        Sense::Min,
        0.0,
        // 3 integer capacity vars, 4 unbounded continuous flow vars, 2 binary setup vars
        vec![150.0, 220.0, 180.0, 1.0, 2.5, 1.5, 3.0, 500.0, 400.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![
            4.0,
            4.0,
            4.0,
            f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY,
            1.0,
            1.0,
        ],
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![
            // High-dynamism demand row (1e6 * flow_0 + 1.0 * flow_1 >= 1.5e6)
            RowSpec::ge(vec![(3, 1e6), (4, 1.0)], 1.5e6),
            // Flow balance with 1e6 scaling: 1e6*f0 + 1e6*f2 - 1e6*f3 == 5e5
            RowSpec::eq(vec![(3, 1e6), (5, 1e6), (6, -1e6)], 5e5),
            // Unscaled demand: f1 + f2 + f3 >= 25.0
            RowSpec::ge(vec![(4, 1.0), (5, 1.0), (6, 1.0)], 25.0),
            // Integer capacity VUBs:
            // f0 <= 1.2 * z0 (continuous <= int)
            RowSpec::le(vec![(3, 1.0), (0, -1.2)], 0.0),
            // f1 <= 10.0 * z1 + 1e6 * b0 -> high dynamism big-M VUB!
            RowSpec::le(vec![(4, 1.0), (1, -10.0), (7, -1e6)], 0.0),
            // f2 <= 8.0 * z2
            RowSpec::le(vec![(5, 1.0), (2, -8.0)], 0.0),
            // f3 <= 15.0 * b1 + 4.0 * z0
            RowSpec::le(vec![(6, 1.0), (8, -15.0), (0, -4.0)], 0.0),
            // Coupling on binaries & ints: b0 + b1 <= 1
            RowSpec::le(vec![(7, 1.0), (8, 1.0)], 1.0),
        ],
    );

    let ta1_bf = brute_force_mip_opt(&ta1_like)
        .expect("ta1_like brute force finite")
        .expect("ta1_like feasible");
    for profile in PROFILES {
        for threads in THREAD_COUNTS {
            let rep = solve_exact(&ta1_like, profile, threads, 10.0);
            let label = format!("ta1_like_1e6 {profile:?} T={threads}");
            assert_optimal_verified(&label, &ta1_like, &rep, ta1_bf, 1e-5, 1e-6);
        }
    }

    // Part B: 30 random multi-node fixed-charge VUB-arc flow network MIPs (k = 2..=6 arcs/binaries).
    // Every single instance is checked against exact brute-force enumeration over all 2^k binary
    // assignments! Must NEVER cut off the true optimum.
    let mut rng = Rng64::new(0x5eed_cafe_1234_5678);
    let mut solved_count = 0usize;

    let mut vub_failures = Vec::new();
    for inst in 0..30usize {
        let k = 2 + (inst % 5); // k in 2..=6 binary VUB arcs
        let n_nodes = (k / 2).max(2); // 2 or 3 transit/demand nodes
        // Variables: 0..k binary arc-open y_e, k..2k continuous flow f_e >= 0
        // plus 1 continuous emergency slack arc s >= 0 with high cost (guarantees feasibility
        // on every random graph while still letting real flow networks dominate).
        let n = 2 * k + 1;
        let slack_col = 2 * k;
        let sense = if inst % 5 == 0 {
            Sense::Max
        } else {
            Sense::Min
        };
        let sign = sense.sign();
        let scale = if inst % 6 == 0 { 1e5 } else { 1.0 };

        let mut obj = vec![0.0; n];
        let mut lower = vec![0.0; n];
        let mut upper = vec![0.0; n];
        let mut var_types = Vec::with_capacity(n);

        let mut caps = Vec::with_capacity(k);
        for e in 0..k {
            var_types.push(VarType::Binary);
            lower[e] = 0.0;
            upper[e] = 1.0;
            let fixed_cost = rng.gen_range_i64(5, 45) as f64;
            obj[e] = sign * fixed_cost;
        }
        for e in 0..k {
            var_types.push(VarType::Continuous);
            lower[k + e] = 0.0;
            // Some instances leave continuous flow upper bound at +inf (relying purely on VUB row!)
            let cap = (rng.gen_range_i64(4, 18) as f64) + 0.5 * (rng.gen_range_i64(0, 1) as f64);
            caps.push(cap);
            upper[k + e] = if inst % 3 == 0 { f64::INFINITY } else { cap };
            let var_cost = 1.0 + (rng.gen_range_i64(1, 12) as f64) * 0.25;
            obj[k + e] = sign * var_cost;
        }
        var_types.push(VarType::Continuous);
        lower[slack_col] = 0.0;
        upper[slack_col] = f64::INFINITY;
        obj[slack_col] = sign * 500.0;

        let mut rows = Vec::new();

        // Assign each arc e to a demand node (covering every node).
        let mut node_arcs: Vec<Vec<usize>> = vec![Vec::new(); n_nodes];
        for e in 0..k {
            let nd = if e < n_nodes {
                e
            } else {
                rng.gen_range_usize(0, n_nodes)
            };
            node_arcs[nd].push(e);
        }

        // Per-node demand rows (flow_in + slack >= demand), with optional 1e5 row scaling on some instances.
        let mut total_demand = 0.0;
        for (nd, arcs) in node_arcs.iter().enumerate() {
            let max_nd_cap: f64 = arcs.iter().map(|&e| caps[e]).sum();
            let dem = ((0.35 + 0.45 * rng.gen_f64()) * max_nd_cap)
                .max(1.0)
                .round();
            total_demand += dem;
            let row_scale = if nd == 0 { scale } else { 1.0 };
            let mut entries: Vec<(usize, f64)> =
                arcs.iter().map(|&e| (k + e, row_scale)).collect();
            entries.push((slack_col, row_scale));
            rows.push(RowSpec::ge(entries, dem * row_scale));
        }

        // Global flow balance range row: total_demand <= sum f_e + s <= total_demand + 20.0
        let mut all_flow: Vec<(usize, f64)> = (0..k).map(|e| (k + e, 1.0)).collect();
        all_flow.push((slack_col, 1.0));
        if inst % 2 == 0 {
            rows.push(RowSpec::range(all_flow, total_demand, 20.0));
        } else {
            rows.push(RowSpec::range(all_flow, total_demand + 20.0, -20.0));
        }

        // VUB rows: f_e - cap_e * y_e <= 0 (with optional scaling on arc 0)
        for e in 0..k {
            let r_scale = if e == 0 { scale } else { 1.0 };
            rows.push(RowSpec::le(
                vec![(k + e, r_scale), (e, -caps[e] * r_scale)],
                0.0,
            ));
        }

        // Optional random cardinality / conflict row between binaries when k >= 3.
        if k >= 3 && inst % 2 == 1 {
            let mut card: Vec<(usize, f64)> = Vec::new();
            for e in 0..k {
                if rng.next_u64() % 2 == 0 || card.len() < 2 {
                    card.push((e, 1.0));
                }
            }
            let rhs = (card.len() - 1).max(1) as f64;
            rows.push(RowSpec::le(card, rhs));
        }

        let offset = if inst % 4 == 0 { -250.0 } else { 75.5 };
        let mip = build_mip(
            &format!("vub_flow_net_{inst:02}_k{k}"),
            sense,
            offset,
            obj,
            lower,
            upper,
            var_types,
            rows,
        );

        let bf_opt = brute_force_mip_opt(&mip)
            .expect("vub network brute force finite")
            .expect("vub network feasible");

        // Test Default at 1T & 8T on all 30, plus FastTree/CutsHeavy/BarrierRoot on a strided subset.
        for threads in THREAD_COUNTS {
            let rep = solve_exact(&mip, SolverProfile::Default, threads, 10.0);
            let label = format!("vub_net_{inst:02} k={k} Default T={threads}");
            if rep.status != MipStatus::Optimal {
                vub_failures.push(format!(
                    "{label}: status={:?} obj={:?} db={:?} expected={bf_opt} gap={:?}",
                    rep.status, rep.obj, rep.dual_bound, rep.gap
                ));
            } else {
                assert_optimal_verified(&label, &mip, &rep, bf_opt, 1e-5, 1e-6);
            }
        }
        let extra_profile = PROFILES[1 + (inst % 3)];
        let rep_p = solve_exact(&mip, extra_profile, 1, 10.0);
        let label_p = format!("vub_net_{inst:02} k={k} {extra_profile:?} T=1");
        if rep_p.status != MipStatus::Optimal {
            vub_failures.push(format!(
                "{label_p}: status={:?} obj={:?} db={:?} expected={bf_opt} gap={:?}",
                rep_p.status, rep_p.obj, rep_p.dual_bound, rep_p.gap
            ));
        } else {
            assert_optimal_verified(&label_p, &mip, &rep_p, bf_opt, 1e-5, 1e-6);
        }

        solved_count += 1;
    }
    assert_eq!(solved_count, 30);
    assert!(
        vub_failures.is_empty(),
        "VUB network failures ({}):\n{}",
        vub_failures.len(),
        vub_failures.join("\n")
    );
}

#[test]
fn redteam_13_positive_1e12_lp_noise_granularity_guard() {
    // 13a. Direct unit verification of `ObjGranularity::round_dual_bound` against positive +1e-12
    // LP noise at 0.0 and shifted grid points.
    let g0 = ObjGranularity {
        offset_min: 0.0,
        step: 1.0,
    };
    for &noisy in &[0.0, 1e-15, 1e-12, 1.36e-12, 5e-11, 1e-9, 5e-8, -1e-12] {
        let rounded = g0.round_dual_bound(noisy);
        assert!(
            rounded <= 0.0 + 1e-12,
            "ObjGranularity falsely rounded noise {noisy:.3e} up to {rounded}"
        );
    }
    // Genuine fractional bound well above tolerance MUST round up to 1.0.
    assert!((g0.round_dual_bound(1e-5) - 1.0).abs() < 1e-12);
    assert!((g0.round_dual_bound(0.25) - 1.0).abs() < 1e-12);

    // Nonzero offset and non-unit step.
    let g_shift = ObjGranularity {
        offset_min: -100.0,
        step: 2.0,
    };
    assert!((g_shift.round_dual_bound(-100.0 + 1e-12) - (-100.0)).abs() < 1e-12);
    assert!((g_shift.round_dual_bound(-98.0 + 1e-12) - (-98.0)).abs() < 1e-12);
    assert!((g_shift.round_dual_bound(-98.0 + 1e-4) - (-96.0)).abs() < 1e-12);

    // 13b. End-to-end MIP where optimal objective is EXACTLY 0.0 (integer granularity step = 1.0),
    // and LP relaxation also achieves 0.0 with potential tiny positive simplex noise (like markshare).
    // Variables: s0, s1 >= 0 continuous slack vars with obj coeff 1.0 (or integer slacks),
    // plus 8 binaries x0..x7 such that exact subset sums exist with s0 = s1 = 0!
    // Row 0: 3*x0 + 5*x1 + 7*x2 + 11*x3 + 13*x4 + 17*x5 + 19*x6 + 23*x7 - s0 + s1 == 34
    //   Exact 0-slack solution: x3(11) + x7(23) = 34 (or x1(5)+x2(7)+x4(13)+...; e.g., 11+23=34).
    // Row 1: 4*x0 + 6*x1 + 9*x2 + 12*x3 + 14*x4 + 18*x5 + 21*x6 + 25*x7 - s2 + s3 == 37
    //   Exact 0-slack solution: x3(12) + x7(25) = 37!
    // Objective: min s0 + s1 + s2 + s3 (true optimum = 0.0, LP opt = 0.0).
    let mip_zero = build_mip(
        "markshare_zero_opt_noise_trap",
        Sense::Min,
        0.0,
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
        vec![0.0; 12],
        vec![
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 50.0, 50.0, 50.0, 50.0,
        ],
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
        ],
        vec![
            RowSpec::eq(
                vec![
                    (0, 3.0),
                    (1, 5.0),
                    (2, 7.0),
                    (3, 11.0),
                    (4, 13.0),
                    (5, 17.0),
                    (6, 19.0),
                    (7, 23.0),
                    (8, -1.0),
                    (9, 1.0),
                ],
                34.0,
            ),
            RowSpec::eq(
                vec![
                    (0, 4.0),
                    (1, 6.0),
                    (2, 9.0),
                    (3, 12.0),
                    (4, 14.0),
                    (5, 18.0),
                    (6, 21.0),
                    (7, 25.0),
                    (10, -1.0),
                    (11, 1.0),
                ],
                37.0,
            ),
        ],
    );

    // Confirm BcSharedContext actually detects granularity step = 1.0 on this MIP!
    let shared = BcSharedContext::new(mip_zero.clone(), None, BcNodeConfig::default());
    assert_eq!(
        shared.obj_granularity,
        Some(ObjGranularity {
            offset_min: 0.0,
            step: 1.0
        })
    );

    for profile in PROFILES {
        for threads in THREAD_COUNTS {
            let rep = solve_exact(&mip_zero, profile, threads, 10.0);
            let label = format!("zero_opt_granularity {profile:?} T={threads}");
            assert_optimal_verified(&label, &mip_zero, &rep, 0.0, 1e-7, 1e-7);
            let db = rep.dual_bound.expect("dual_bound");
            assert!(
                db <= 1e-7,
                "{label}: false granularity rounding! dual_bound={db} > 0.0"
            );
        }
    }
}

/// Independently verifies that a dual solution `(y, rc)` returned by `DualSimplexSolver`
/// certifies a valid unperturbed dual bound `sol.obj` for `lp`.
fn assert_certified_unperturbed_dual_bound(
    label: &str,
    lp: &LpProblem,
    sol_obj: f64,
    y: &[f64],
    rc: &[f64],
    true_opt: f64,
) {
    assert!(sol_obj.is_finite(), "{label}: expected finite certified dual bound");
    assert_dual_no_overshoot(label, lp.sense, sol_obj, true_opt, 1e-6);

    let m = lp.n_rows();
    let n = lp.n_cols();
    assert_eq!(y.len(), m, "{label}: dual len mismatch");
    assert_eq!(rc.len(), n, "{label}: rc len mismatch");

    let sign = lp.sense.sign(); // +1 Min, -1 Max
    let dual_tol = 1e-5;
    let mut recomputed_min = sign * lp.obj_offset;

    // For internal Min problem `min (sign*c)^T x`, dual bound from `y_int = sign * y`:
    //   rc_int_j = sign*c_j - (A^T y_int)_j
    //   bound_min = sum_j (rc_int_j > 0 ? rc_int_j * l_j : rc_int_j * u_j)
    //             + sum_i (y_int_i > 0 ? y_int_i * L_i : y_int_i * U_i) + sign*offset
    for j in 0..n {
        let (rows, vals) = lp.csc.col(j);
        let mut aty = 0.0;
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            aty += a * (sign * y[r as usize]);
        }
        let rc_int = sign * lp.obj[j] - aty;
        let reported_rc_int = sign * rc[j];
        assert!(
            (rc_int - reported_rc_int).abs() <= 1e-5 * (1.0 + lp.obj[j].abs() + aty.abs()),
            "{label}: col {j} rc mismatch: recomputed={rc_int} vs reported={reported_rc_int}"
        );
        if rc_int > dual_tol {
            assert!(
                lp.lower[j].is_finite(),
                "{label}: col {j} has rc_int={rc_int} > 0 with lower=-inf"
            );
            recomputed_min += rc_int * lp.lower[j];
        } else if rc_int < -dual_tol {
            assert!(
                lp.upper[j].is_finite(),
                "{label}: col {j} has rc_int={rc_int} < 0 with upper=+inf"
            );
            recomputed_min += rc_int * lp.upper[j];
        }
    }

    for i in 0..m {
        let yi = sign * y[i];
        let (lo, hi) = lp.row_bounds(i);
        if yi > dual_tol {
            assert!(
                lo.is_finite(),
                "{label}: row {i} has y_int={yi} > 0 with row_lo=-inf"
            );
            recomputed_min += yi * lo;
        } else if yi < -dual_tol {
            assert!(
                hi.is_finite(),
                "{label}: row {i} has y_int={yi} < 0 with row_hi=+inf"
            );
            recomputed_min += yi * hi;
        }
    }

    let recomputed_orig = sign * recomputed_min;
    assert!(
        (recomputed_orig - sol_obj).abs() <= 1e-4 * (1.0 + sol_obj.abs() + recomputed_orig.abs()),
        "{label}: certified dual obj mismatch: recomputed={recomputed_orig} vs sol.obj={sol_obj}"
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn redteam_14_simplex_dual_timelimit_certified_unperturbed_dual_bound() {
    // 14a. Highly degenerate LP (multi-copy Beale + range rows) solved under Min and Max
    // with aggressive perturbation (`stall_perturbation_trigger = 1`) and early stops via
    // `max_iterations` and `time_limit_s = Some(0.0)`.
    let build_degenerate_lp = |sense: Sense, offset: f64| -> LpProblem {
        let copies = 12usize;
        let n = copies * 4;
        let sign = sense.sign();
        let mut obj = Vec::with_capacity(n);
        let mut lower = vec![0.0; n];
        let mut upper = vec![10.0; n];
        let mut rows = Vec::new();

        for k in 0..copies {
            let b = k * 4;
            let w = 1.0 + 0.05 * (k as f64);
            // Beale's classic degenerate costs scaled slightly per block.
            obj.push(sign * (-0.75 * w));
            obj.push(sign * (20.0 * w));
            obj.push(sign * (-0.5 * w));
            obj.push(sign * (6.0 * w));

            // Degenerate zero-RHS rows forcing repeated 0-step pivots & cost perturbation!
            rows.push(RowSpec::le(
                vec![(b, 0.25), (b + 1, -8.0), (b + 2, -1.0), (b + 3, 9.0)],
                0.0,
            ));
            rows.push(RowSpec::le(
                vec![(b, 0.5), (b + 1, -12.0), (b + 2, -0.5), (b + 3, 3.0)],
                0.0,
            ));
            // Range row (alternating positive and negative range_val).
            if k % 2 == 0 {
                rows.push(RowSpec::range(vec![(b + 2, 1.0)], 0.0, 1.0));
            } else {
                rows.push(RowSpec::range(vec![(b + 2, 1.0)], 1.0, -1.0));
            }
            // Coupling across adjacent blocks.
            if k > 0 {
                rows.push(RowSpec::le(vec![(b, 1.0), (b - 4, 1.0)], 3.0));
            }
            // Keep one var unbounded above on even blocks to exercise unbounded-col dual checks.
            if k % 2 == 0 {
                upper[b + 1] = f64::INFINITY;
            }
            lower[b + 3] = 0.0;
        }
        build_mip(
            &format!("degen_lp_{sense:?}"),
            sense,
            offset,
            obj,
            lower,
            upper,
            vec![VarType::Continuous; n],
            rows,
        )
        .lp
    };

    for (sense, offset) in [(Sense::Min, -150.0), (Sense::Max, 250.0)] {
        let lp = build_degenerate_lp(sense, offset);

        // First solve to exact optimality to know true_opt.
        let mut opt_cfg = DualSimplexConfig::default();
        opt_cfg.enable_perturbation = true;
        opt_cfg.stall_perturbation_trigger = 1;
        let mut opt_solver = DualSimplexSolver::new(&lp, opt_cfg).expect("init opt");
        let (st_opt, sol_opt) = opt_solver.solve_with_status();
        assert_eq!(st_opt, DualStatus::Optimal, "degenerate LP must solve to Optimal");
        let true_opt = sol_opt.obj;

        // Test tiny iteration limits and immediate TimeLimit = 0.0 with aggressive perturbation.
        for max_it in [1u64, 3, 7, 15, 30] {
            let mut cfg = DualSimplexConfig::default();
            cfg.enable_perturbation = true;
            cfg.stall_perturbation_trigger = 1;
            cfg.perturbation_scale = 1e-4; // exaggerated perturbation to catch any un-unperturbed leak!
            cfg.max_iterations = max_it;
            let mut ds = DualSimplexSolver::new(&lp, cfg).expect("init iter-limited");
            let (st, sol) = ds.solve_with_status();
            match st {
                DualStatus::IterationLimit | DualStatus::TimeLimit => {
                    if sol.obj.is_finite() {
                        assert_certified_unperturbed_dual_bound(
                            &format!("degen {sense:?} max_it={max_it}"),
                            &lp,
                            sol.obj,
                            &sol.dual,
                            &sol.reduced_costs,
                            true_opt,
                        );
                    }
                }
                DualStatus::Optimal => {
                    assert!((sol.obj - true_opt).abs() <= 1e-6 * (1.0 + true_opt.abs()));
                }
                other => panic!("unexpected status {other:?} on degen {sense:?} max_it={max_it}"),
            }
        }

        // Immediate TimeLimit (0.0s) check.
        let mut tl_cfg = DualSimplexConfig::default();
        tl_cfg.time_limit_s = Some(0.0);
        let mut tl_solver = DualSimplexSolver::new(&lp, tl_cfg).expect("init tl=0");
        let (st_tl, sol_tl) = tl_solver.solve_with_status();
        assert_eq!(st_tl, DualStatus::TimeLimit);
        if sol_tl.obj.is_finite() {
            assert_certified_unperturbed_dual_bound(
                &format!("degen {sense:?} tl=0"),
                &lp,
                sol_tl.obj,
                &sol_tl.dual,
                &sol_tl.reduced_costs,
                true_opt,
            );
        }
    }

    // 14b. Real larger degenerate MIPLIB LP relaxation (`dano3_3`) stopped via short `time_limit_s`
    // to force real mid-Phase-2 `DualStatus::TimeLimit` with perturbation active.
    let dano_path = bench_miplib_dir().join("dano3_3.mps.gz");
    let dano_lp = load_mip_file(&dano_path).expect("load dano3_3").lp;
    // Reference LP optimum of dano3_3 is <= MIP optimum 576.34463303.
    for tl_s in [0.0005, 0.002, 0.005] {
        let mut cfg = DualSimplexConfig::default();
        cfg.enable_perturbation = true;
        cfg.stall_perturbation_trigger = 2;
        cfg.time_limit_s = Some(tl_s);
        let mut ds = DualSimplexSolver::new(&dano_lp, cfg).expect("init dano3_3");
        let (st, sol) = ds.solve_with_status();
        match st {
            DualStatus::TimeLimit => {
                if sol.obj.is_finite() {
                    assert_certified_unperturbed_dual_bound(
                        &format!("dano3_3 tl={tl_s}"),
                        &dano_lp,
                        sol.obj,
                        &sol.dual,
                        &sol.reduced_costs,
                        576.34463303,
                    );
                }
            }
            DualStatus::Optimal => {
                assert_dual_no_overshoot("dano3_3 opt", Sense::Min, sol.obj, 576.34463303, 1e-5);
            }
            other => panic!("unexpected status {other:?} on dano3_3 tl={tl_s}"),
        }
    }

    // 14c. Unbounded LP with unbounded rays under TimeLimit / IterationLimit:
    // MUST NEVER emit a finite certified dual bound (an unbounded Min LP has dual bound -inf,
    // an unbounded Max LP has dual bound +inf)!
    for sense in [Sense::Min, Sense::Max] {
        let sign = sense.sign();
        let unb_lp = build_mip(
            &format!("unb_ray_lp_{sense:?}"),
            sense,
            10.0,
            vec![sign * (-2.0), sign * (-3.0), sign * 1.0, sign * (-1.0)],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY, 10.0, f64::INFINITY],
            vec![VarType::Continuous; 4],
            vec![
                RowSpec::le(vec![(0, 1.0), (1, -1.0)], 2.0),
                RowSpec::ge(vec![(0, 1.0), (1, 1.0), (2, 1.0)], 1.0),
                RowSpec::le(vec![(3, 1.0), (0, -2.0)], 0.0),
            ],
        )
        .lp;

        for (max_it, tl) in [(1u64, None), (2, None), (1000, Some(0.0))] {
            let mut cfg = DualSimplexConfig::default();
            cfg.max_iterations = max_it;
            cfg.time_limit_s = tl;
            let mut ds = DualSimplexSolver::new(&unb_lp, cfg).expect("init unb_lp");
            let (st, sol) = ds.solve_with_status();
            match st {
                DualStatus::Unbounded => {}
                DualStatus::TimeLimit | DualStatus::IterationLimit => {
                    assert!(
                        !sol.obj.is_finite(),
                        "unbounded {sense:?} LP emitted bogus finite dual bound {} on {st:?}!",
                        sol.obj
                    );
                    match sense {
                        Sense::Min => assert!(sol.obj == f64::NEG_INFINITY),
                        Sense::Max => assert!(sol.obj == f64::INFINITY),
                    }
                }
                other => panic!("unbounded {sense:?} LP returned invalid status {other:?}"),
            }
        }
    }
}

// =============================================================================
// 5. Multi-Thread 1T == 8T Determinism / Soundness (10 Tricky MIPs)
// =============================================================================

/// Symmetric bin-packing MIP: `n_bins` identical bins of capacity `cap` packing `n_items`
/// items of given weights. Heavy orbital symmetry across all bin permutations!
fn build_symmetric_bin_packing(n_bins: usize, cap: f64, weights: &[f64]) -> MipProblem {
    let n_items = weights.len();
    // Variables: y_b (0..n_bins) bin used, x_{i,b} (n_bins + i*n_bins + b) item i in bin b.
    let n = n_bins + n_items * n_bins;
    let mut obj = vec![0.0; n];
    for b in 0..n_bins {
        obj[b] = 1.0;
    }
    let lower = vec![0.0; n];
    let upper = vec![1.0; n];
    let var_types = vec![VarType::Binary; n];

    let mut rows = Vec::new();
    // Each item assigned to exactly 1 bin.
    for i in 0..n_items {
        let entries = (0..n_bins).map(|b| (n_bins + i * n_bins + b, 1.0)).collect();
        rows.push(RowSpec::eq(entries, 1.0));
    }
    // Bin capacity: sum_i w_i * x_{i,b} - cap * y_b <= 0.
    for b in 0..n_bins {
        let mut entries: Vec<(usize, f64)> = (0..n_items)
            .map(|i| (n_bins + i * n_bins + b, weights[i]))
            .collect();
        entries.push((b, -cap));
        rows.push(RowSpec::le(entries, 0.0));
    }

    build_mip(
        "symmetric_bin_packing",
        Sense::Min,
        0.0,
        obj,
        lower,
        upper,
        var_types,
        rows,
    )
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn redteam_15_multithread_1t_vs_8t_determinism_and_soundness_10_tricky_mips() {
    let tol = Tolerances::default();

    // 1. Symmetric bin-packing: 5 identical bins of cap 10, 8 items (weights sum = 31 -> opt = 4 bins).
    // (6+4, 5+5, 4+3+3, 1 -> actually 6+4=10, 5+5=10, 4+3+3=10, 2 -> 4 bins!)
    let sym_bp = build_symmetric_bin_packing(5, 10.0, &[6.0, 5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0]);

    // 2. Max + Range (pos & neg) + offset + negative integer bounds + free variable.
    let max_range_offset = build_mip(
        "mt_max_range_offset",
        Sense::Max,
        -25_000.0,
        vec![8.0, -4.0, 5.0, 3.0, -2.0, 11.0, 1.5],
        vec![0.0, -8.0, -6.0, f64::NEG_INFINITY, -4.0, 0.0, 0.0],
        vec![1.0, -2.0, -2.0, f64::INFINITY, 10.0, 1.0, 3.0],
        vec![
            VarType::Binary,
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Integer,
        ],
        vec![
            RowSpec::range(vec![(1, 1.0), (2, 1.0)], -10.0, 4.0),
            RowSpec::range(vec![(0, 2.0), (1, 1.0), (3, 1.0)], -1.0, -5.0),
            RowSpec::range(vec![(4, 1.0), (2, -1.0), (5, -2.0)], 9.0, -5.0),
            RowSpec::eq(vec![(3, 1.0), (4, -0.5), (5, 2.0), (6, 1.0)], 0.0),
            RowSpec::le(vec![(0, 2.0), (5, 3.0), (6, 1.0)], 5.0),
        ],
    );

    // 3. Infeasible pigeonhole PHP(4, 3).
    let php_inf = build_pigeonhole(4, 3);

    // 4. Coupled fixed-charge VUB network with cascading RCF.
    let mut fc_rows = Vec::new();
    let n_arc = 24usize;
    let mut fc_obj = vec![0.0; 2 * n_arc];
    let mut fc_lb = vec![0.0; 2 * n_arc];
    let mut fc_ub = vec![0.0; 2 * n_arc];
    let mut fc_vt = Vec::with_capacity(2 * n_arc);
    for j in 0..n_arc {
        fc_vt.push(VarType::Binary);
        fc_lb[j] = 0.0;
        fc_ub[j] = 1.0;
        fc_obj[j] = if j < 10 {
            15.0 + 2.0 * (j as f64)
        } else {
            400.0 + 10.0 * ((j - 10) as f64)
        };
    }
    for j in 0..n_arc {
        fc_vt.push(VarType::Continuous);
        fc_lb[n_arc + j] = 0.0;
        fc_ub[n_arc + j] = 10.0;
        fc_obj[n_arc + j] = 1.0 + 0.1 * ((j % 4) as f64);
        fc_rows.push(RowSpec::le(vec![(n_arc + j, 1.0), (j, -10.0)], 0.0));
    }
    fc_rows.push(RowSpec::ge(
        (0..n_arc).map(|j| (n_arc + j, 1.0)).collect(),
        37.0,
    ));
    fc_rows.push(RowSpec::ge(
        (0..n_arc)
            .map(|j| (j, if j < 10 { 1.0 + (j % 2) as f64 } else { 1.0 }))
            .collect(),
        5.0,
    ));
    let fc_vub_mip = build_mip(
        "mt_fixed_charge_rcf",
        Sense::Min,
        500.0,
        fc_obj,
        fc_lb,
        fc_ub,
        fc_vt,
        fc_rows,
    );

    // 5. High-dynamism + cancellation mixed-integer MIP.
    let cancel_dyn_mip = build_mip(
        "mt_cancel_and_dynamism",
        Sense::Min,
        -10.0,
        vec![3.0, -5.0, 2.0, 4.0, 1.5],
        vec![0.0, -4.0, 0.0, 0.0, 0.0],
        vec![1.0, 4.0, 1.0, 5.0, f64::INFINITY],
        vec![
            VarType::Binary,
            VarType::Integer,
            VarType::Binary,
            VarType::Integer,
            VarType::Continuous,
        ],
        vec![
            RowSpec::le(vec![(0, 1e16), (1, 1.0), (2, -1e16)], 0.0),
            RowSpec::ge(vec![(0, 1.0), (2, 1.0)], 2.0),
            RowSpec::ge(vec![(3, 1e6), (4, 1e6)], 2.5e6),
            RowSpec::le(vec![(4, 1.0), (3, -2.0)], 1.0),
            RowSpec::ge(vec![(1, 1.0), (3, 1.0)], 0.0),
        ],
    );

    // 6-10. Real MIPLIB instances.
    let miplib_specs: [(&str, MipStatus, Option<f64>); 5] = [
        ("flugpl.mps.gz", MipStatus::Optimal, Some(1_201_500.0)),
        ("gr4x6.mps.gz", MipStatus::Optimal, Some(202.35)),
        ("b-ball.mps.gz", MipStatus::Optimal, Some(-1.5)),
        ("gt2.mps.gz", MipStatus::Optimal, Some(21_166.0)),
        ("neos859080.mps.gz", MipStatus::Infeasible, None),
    ];

    let mut all_cases: Vec<(String, MipProblem, MipStatus, Option<f64>, bool)> = vec![
        ("sym_bin_packing".into(), sym_bp, MipStatus::Optimal, Some(4.0), true),
        ("max_range_offset".into(), max_range_offset, MipStatus::Optimal, None, true),
        ("pigeonhole_4_3".into(), php_inf, MipStatus::Infeasible, None, true),
        ("fixed_charge_rcf".into(), fc_vub_mip, MipStatus::Optimal, None, true),
        ("cancel_and_dynamism".into(), cancel_dyn_mip, MipStatus::Optimal, None, true),
    ];

    for (fname, exp_status, exp_obj) in miplib_specs {
        let mip = load_mip_file(&bench_miplib_dir().join(fname))
            .unwrap_or_else(|e| panic!("failed to load {fname}: {e}"));
        all_cases.push((fname.into(), mip, exp_status, exp_obj, false));
    }
    assert_eq!(all_cases.len(), 10);

    for (name, mip, expected_status, expected_obj, exact_gap_zero) in &all_cases {
        let mut reports = Vec::with_capacity(2);
        for threads in THREAD_COUNTS {
            let mut cfg = SolverConfig::from_profile(SolverProfile::Default);
            cfg.threads = threads;
            cfg.time_limit_s = Some(20.0);
            if *exact_gap_zero {
                cfg.mip_rel_gap = 0.0;
                cfg.mip_abs_gap = 0.0;
            } else {
                // Tight gap so 1T and 8T must match within 1e-6!
                cfg.mip_rel_gap = 1e-8;
                cfg.mip_abs_gap = 1e-8;
            }
            let rep = NativeMilpSolver::new(cfg)
                .solve(mip)
                .unwrap_or_else(|e| panic!("{name} T={threads} error: {e}"));

            assert_eq!(
                rep.status, *expected_status,
                "{name} T={threads}: expected {expected_status:?}, got {:?}",
                rep.status
            );

            if *expected_status == MipStatus::Optimal {
                let obj = rep.obj.expect("Optimal must have obj");
                let db = rep.dual_bound.expect("Optimal must have dual_bound");
                assert_dual_no_overshoot(
                    &format!("{name} T={threads}"),
                    mip.lp.sense,
                    db,
                    obj,
                    1e-6,
                );
                if let Some(ref_obj) = expected_obj {
                    assert!(
                        (obj - ref_obj).abs() <= 1e-4 * (1.0 + ref_obj.abs()),
                        "{name} T={threads}: obj={obj} != ref_obj={ref_obj}"
                    );
                    assert_dual_no_overshoot(
                        &format!("{name} T={threads} vs ref"),
                        mip.lp.sense,
                        db,
                        *ref_obj,
                        1e-5,
                    );
                }
                let primal = rep.primal.as_ref().expect("Optimal must have primal");
                verify_mip_feasible(mip, primal, &tol)
                    .unwrap_or_else(|e| panic!("{name} T={threads} infeasible: {e}"));
                let metrics = exact_feasibility_metrics(mip, primal);
                assert!(
                    metrics.all_finite && metrics.max_abs_viol() <= 1e-7,
                    "{name} T={threads}: feasibility drift {metrics:?}"
                );
            } else {
                assert!(
                    rep.primal.is_none(),
                    "{name} T={threads}: infeasible must not carry primal"
                );
            }

            reports.push(rep);
        }

        // Exact 1T == 8T agreement check!
        let r1 = &reports[0];
        let r8 = &reports[1];
        assert_eq!(
            r1.status, r8.status,
            "{name}: 1T status {:?} != 8T status {:?}",
            r1.status, r8.status
        );
        if *expected_status == MipStatus::Optimal {
            let o1 = r1.obj.expect("o1");
            let o8 = r8.obj.expect("o8");
            assert!(
                (o1 - o8).abs() <= 1e-6 * (1.0 + o1.abs()),
                "{name}: 1T obj={o1:.12} != 8T obj={o8:.12} (diff={:.3e})",
                (o1 - o8).abs()
            );
        }
    }

    // Bonus profile matrix across FastTree, CutsHeavy, BarrierRoot at 1T & 8T on key MIPLIB + synthetic.
    for idx in [0usize, 1, 2, 5, 6, 7] {
        let (name, mip, expected_status, expected_obj, _) = &all_cases[idx];
        for profile in [
            SolverProfile::FastTree,
            SolverProfile::CutsHeavy,
            SolverProfile::BarrierRoot,
        ] {
            for threads in THREAD_COUNTS {
                let mut cfg = SolverConfig::from_profile(profile);
                cfg.threads = threads;
                cfg.time_limit_s = Some(20.0);
                let rep = NativeMilpSolver::new(cfg)
                    .solve(mip)
                    .unwrap_or_else(|e| panic!("{name} {profile:?} T={threads} error: {e}"));
                assert_eq!(
                    rep.status, *expected_status,
                    "{name} {profile:?} T={threads}: expected {expected_status:?}, got {:?}",
                    rep.status
                );
                if *expected_status == MipStatus::Optimal {
                    let obj = rep.obj.expect("obj");
                    let db = rep.dual_bound.expect("db");
                    assert_dual_no_overshoot(
                        &format!("{name} {profile:?} T={threads}"),
                        mip.lp.sense,
                        db,
                        obj,
                        1e-4,
                    );
                    if let Some(ref_obj) = expected_obj {
                        assert!(
                            (obj - ref_obj).abs() <= 1e-3 * (1.0 + ref_obj.abs()),
                            "{name} {profile:?} T={threads}: obj={obj} != ref={ref_obj}"
                        );
                    }
                    let primal = rep.primal.as_ref().expect("primal");
                    verify_mip_feasible(mip, primal, &tol)
                        .unwrap_or_else(|e| panic!("{name} {profile:?} T={threads} infeasible: {e}"));
                }
            }
        }
    }
}
