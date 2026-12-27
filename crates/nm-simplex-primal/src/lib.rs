//! AVX-512 Hyper-Sparse Primal Simplex LP Solver (`nm-simplex-primal`).
//!
//! Pure-Rust, zero external dependencies (`nm-core`, `nm-lu`, `nm-simd` path deps only).
//! Implements two-phase Primal Revised Simplex with:
//! - Dynamic Phase I bound-infeasibility minimization (no artificial columns, long-step ratio test)
//! - Harris (1973) Devex steepest-edge pricing with AVX-512 weight updates and cyclic partial pricing
//! - AVX-512 Harris two-pass primal ratio test with bound-to-bound flips
//! - Hyper-sparse FTRAN/BTRAN and Forrest-Tomlin LU updates via `nm-lu`
//! - Primal bound perturbation and Bland fallback anti-cycling
//! - Exact primal ray extraction for unbounded LPs
//! - Warm-start from `nm_core::Basis` and fast in-place objective/bound re-solves.

pub mod config;
pub mod scaling;
pub mod solver;

pub use config::{PricingStrategy, PrimalSimplexConfig, PrimalSimplexStats, PrimalSolveResult};
pub use scaling::ScalingFactors;
pub use solver::PrimalSimplexSolver;

use nm_core::{Basis, LpProblem, LpSolution, LpStatus};

/// Solves `lp` using the AVX-512 Primal Simplex solver and returns `nm_core::LpSolution`.
///
/// Accepts an optional warm-start `initial_basis`.
pub fn solve_lp(
    lp: &LpProblem,
    initial_basis: Option<&Basis>,
    config: &PrimalSimplexConfig,
) -> LpSolution {
    solve_lp_detailed(lp, initial_basis, config).solution
}

/// Solves `lp` and returns the full `PrimalSolveResult` (including optional unbounded primal ray
/// and iteration/refactorization telemetry).
pub fn solve_lp_detailed(
    lp: &LpProblem,
    initial_basis: Option<&Basis>,
    config: &PrimalSimplexConfig,
) -> PrimalSolveResult {
    match PrimalSimplexSolver::new(lp, config.clone()) {
        Ok(mut solver) => solver.solve(initial_basis),
        Err(_) => PrimalSolveResult {
            solution: LpSolution::empty(LpStatus::NumericalError),
            primal_ray: None,
            stats: PrimalSimplexStats {
                simd_backend: nm_simd::active_backend_name(),
                ..Default::default()
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, RowSense, Sense, Triplet, Xoshiro256PlusPlus};
    use nm_mps::MpsProblem;
    use std::path::{Path, PathBuf};

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn mps_to_lp(mps: &MpsProblem) -> LpProblem {
        let sense = match mps.sense {
            nm_mps::ObjSense::Min => Sense::Min,
            nm_mps::ObjSense::Max => Sense::Max,
        };
        let mut row_sense = Vec::with_capacity(mps.n_rows);
        let mut rhs = Vec::with_capacity(mps.n_rows);
        let mut range_val = Vec::with_capacity(mps.n_rows);
        for i in 0..mps.n_rows {
            let l = mps.row_lower[i];
            let u = mps.row_upper[i];
            if l.is_finite() && u.is_finite() {
                if (u - l).abs() == 0.0 {
                    row_sense.push(RowSense::Eq);
                    rhs.push(l);
                    range_val.push(0.0);
                } else {
                    row_sense.push(RowSense::Range);
                    rhs.push(l);
                    range_val.push(u - l);
                }
            } else if l.is_finite() {
                row_sense.push(RowSense::Ge);
                rhs.push(l);
                range_val.push(0.0);
            } else {
                row_sense.push(RowSense::Le);
                rhs.push(u);
                range_val.push(0.0);
            }
        }
        let csc = CscMatrix::from_raw(
            mps.n_rows,
            mps.n_cols,
            mps.col_starts.clone(),
            mps.row_indices.clone(),
            mps.values.clone(),
        )
        .expect("valid MPS CSC");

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

    fn load_mps_lp(rel: &str) -> LpProblem {
        let path = repo_root().join(rel);
        let mps = MpsProblem::from_file(&path)
            .unwrap_or_else(|e| panic!("failed to load {}: {}", path.display(), e));
        mps_to_lp(&mps)
    }

    /// Independent KKT + strong duality verifier for an optimal LP solution.
    fn verify_optimal_kkt(lp: &LpProblem, sol: &LpSolution, tol: f64) {
        assert_eq!(sol.status, LpStatus::Optimal, "expected Optimal for {}", lp.name);
        assert_eq!(sol.primal.len(), lp.n_cols());
        assert_eq!(sol.dual.len(), lp.n_rows());
        assert_eq!(sol.reduced_costs.len(), lp.n_cols());

        let basis = sol.basis.as_ref().expect("optimal solution must carry a basis");
        assert!(basis.is_valid(lp.n_rows(), lp.n_cols()), "invalid basis for {}", lp.name);

        // 1. Variable bound feasibility.
        let mut max_bound_viol = 0.0f64;
        for j in 0..lp.n_cols() {
            let x = sol.primal[j];
            assert!(x.is_finite(), "non-finite primal at col {j}");
            let v = (lp.lower[j] - x).max(x - lp.upper[j]).max(0.0);
            max_bound_viol = max_bound_viol.max(v);
        }
        assert!(
            max_bound_viol <= tol,
            "{}: primal bound violation {:e} > {:e}",
            lp.name,
            max_bound_viol,
            tol
        );

        // 2. Row activity feasibility.
        let ax = lp.eval_row_activities(&sol.primal);
        let mut max_row_viol = 0.0f64;
        for i in 0..lp.n_rows() {
            let (l, u) = lp.row_bounds(i);
            let v = (l - ax[i]).max(ax[i] - u).max(0.0);
            max_row_viol = max_row_viol.max(v);
        }
        assert!(
            max_row_viol <= tol,
            "{}: row feasibility violation {:e} > {:e}",
            lp.name,
            max_row_viol,
            tol
        );

        // 3. Objective consistency.
        let eval_obj = lp.eval_obj(&sol.primal);
        let obj_scale = eval_obj.abs().max(1.0);
        assert!(
            (eval_obj - sol.obj).abs() <= 1e-9 * obj_scale,
            "{}: reported obj {} != eval_obj {}",
            lp.name,
            sol.obj,
            eval_obj
        );

        // 4. Dual feasibility & reduced cost identity rc = c - A^T y.
        let sign = lp.sense.sign();
        let mut aty = vec![0.0; lp.n_cols()];
        lp.csc.mul_transpose_vec(&sol.dual, &mut aty);

        let mut max_dual_viol = 0.0f64;
        for j in 0..lp.n_cols() {
            let rc_exact = lp.obj[j] - aty[j];
            let rc_min = sign * rc_exact;
            let x = sol.primal[j];
            let at_lo = lp.lower[j].is_finite() && (x - lp.lower[j]).abs() <= tol * (1.0 + lp.lower[j].abs());
            let at_hi = lp.upper[j].is_finite() && (lp.upper[j] - x).abs() <= tol * (1.0 + lp.upper[j].abs());
            let viol = if at_lo && at_hi {
                0.0
            } else if at_lo {
                (-rc_min).max(0.0)
            } else if at_hi {
                rc_min.max(0.0)
            } else {
                rc_min.abs()
            };
            max_dual_viol = max_dual_viol.max(viol);
        }
        for i in 0..lp.n_rows() {
            let (l, u) = lp.row_bounds(i);
            let y_min = sign * sol.dual[i];
            let at_lo = l.is_finite() && (ax[i] - l).abs() <= tol * (1.0 + l.abs());
            let at_hi = u.is_finite() && (u - ax[i]).abs() <= tol * (1.0 + u.abs());
            let viol = if at_lo && at_hi {
                0.0
            } else if at_lo {
                (-y_min).max(0.0)
            } else if at_hi {
                y_min.max(0.0)
            } else {
                y_min.abs()
            };
            max_dual_viol = max_dual_viol.max(viol);
        }
        let dual_scale = lp.obj.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        assert!(
            max_dual_viol <= tol * dual_scale,
            "{}: dual/complementarity violation {:e} > {:e}",
            lp.name,
            max_dual_viol,
            tol * dual_scale
        );

        // 5. Strong duality: c^T x + offset == dual_obj + offset.
        let mut dual_obj = lp.obj_offset;
        for i in 0..lp.n_rows() {
            let (l, u) = lp.row_bounds(i);
            let y = sol.dual[i];
            if sign * y > 1e-10 {
                assert!(l.is_finite(), "{}: dual[{i}]={y} on -inf row", lp.name);
                dual_obj += y * l;
            } else if sign * y < -1e-10 {
                assert!(u.is_finite(), "{}: dual[{i}]={y} on +inf row", lp.name);
                dual_obj += y * u;
            }
        }
        for j in 0..lp.n_cols() {
            let rc_exact = lp.obj[j] - aty[j];
            if sign * rc_exact > 1e-10 {
                assert!(lp.lower[j].is_finite(), "{}: rc[{j}]={rc_exact} on -inf col", lp.name);
                dual_obj += rc_exact * lp.lower[j];
            } else if sign * rc_exact < -1e-10 {
                assert!(lp.upper[j].is_finite(), "{}: rc[{j}]={rc_exact} on +inf col", lp.name);
                dual_obj += rc_exact * lp.upper[j];
            }
        }
        assert!(
            (eval_obj - dual_obj).abs() <= tol * obj_scale * 10.0,
            "{}: strong duality mismatch primal={} dual={}",
            lp.name,
            eval_obj,
            dual_obj
        );
    }

    fn verify_primal_ray(lp: &LpProblem, ray: &[f64]) {
        assert_eq!(ray.len(), lp.n_cols());
        let ray_norm = ray.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        assert!(ray_norm > 1e-9, "primal ray must be non-zero");

        for j in 0..lp.n_cols() {
            if ray[j] > 1e-8 {
                assert!(
                    !lp.upper[j].is_finite(),
                    "ray[{j}] > 0 but col has finite upper bound {}",
                    lp.upper[j]
                );
            } else if ray[j] < -1e-8 {
                assert!(
                    !lp.lower[j].is_finite(),
                    "ray[{j}] < 0 but col has finite lower bound {}",
                    lp.lower[j]
                );
            }
        }
        let ar = lp.eval_row_activities(ray);
        for i in 0..lp.n_rows() {
            let (l, u) = lp.row_bounds(i);
            if ar[i] > 1e-8 {
                assert!(!u.is_finite(), "A*ray[{i}] > 0 but row upper bound is finite ({u})");
            } else if ar[i] < -1e-8 {
                assert!(!l.is_finite(), "A*ray[{i}] < 0 but row lower bound is finite ({l})");
            }
        }
        let c_ray: f64 = lp.obj.iter().zip(ray.iter()).map(|(&c, &r)| c * r).sum();
        let improving = lp.sense.sign() * c_ray;
        assert!(
            improving < -1e-8,
            "primal ray must strictly improve objective: sense*c^T r = {improving}"
        );
    }

    #[test]
    fn synthetic_all_10_mps_lp_relaxations() {
        let cfg = PrimalSimplexConfig::default();

        // 01: Pure LP (exact opt = 6.6)
        let lp1 = load_mps_lp("bench/miplib/synthetic/syn_01_pure_lp.mps");
        let r1 = solve_lp_detailed(&lp1, None, &cfg);
        verify_optimal_kkt(&lp1, &r1.solution, 1e-6);
        assert!((r1.solution.obj - 6.6).abs() < 1e-6, "syn_01 obj={}", r1.solution.obj);

        // 02: Pure IP (LP relaxation)
        let lp2 = load_mps_lp("bench/miplib/synthetic/syn_02_pure_ip.mps");
        let r2 = solve_lp_detailed(&lp2, None, &cfg);
        verify_optimal_kkt(&lp2, &r2.solution, 1e-6);

        // 03: MILP (LP relaxation)
        let lp3 = load_mps_lp("bench/miplib/synthetic/syn_03_milp.mps");
        let r3 = solve_lp_detailed(&lp3, None, &cfg);
        verify_optimal_kkt(&lp3, &r3.solution, 1e-6);

        // 04: OBJSENSE MAX (LP relaxation >= 24.0)
        let lp4 = load_mps_lp("bench/miplib/synthetic/syn_04_objsense_max.mps");
        let r4 = solve_lp_detailed(&lp4, None, &cfg);
        verify_optimal_kkt(&lp4, &r4.solution, 1e-6);
        assert!(r4.solution.obj >= 24.0 - 1e-6, "syn_04 max LP obj={}", r4.solution.obj);

        // 05: RANGES (exact opt = -1.0)
        let lp5 = load_mps_lp("bench/miplib/synthetic/syn_05_ranges.mps");
        let r5 = solve_lp_detailed(&lp5, None, &cfg);
        verify_optimal_kkt(&lp5, &r5.solution, 1e-6);
        assert!((r5.solution.obj - (-1.0)).abs() < 1e-6, "syn_05 obj={}", r5.solution.obj);

        // 06: BOUNDS (LO, UP, FX, FR, MI, PL, BV, LI, UI; exact LP opt = -17.9, MIP opt = -16.5)
        let lp6 = load_mps_lp("bench/miplib/synthetic/syn_06_bounds.mps");
        let r6 = solve_lp_detailed(&lp6, None, &cfg);
        verify_optimal_kkt(&lp6, &r6.solution, 1e-6);
        assert!((r6.solution.obj - (-17.9)).abs() < 1e-6, "syn_06 obj={}", r6.solution.obj);

        // 07: Infeasible LP
        let lp7 = load_mps_lp("bench/miplib/synthetic/syn_07_infeasible_lp.mps");
        let r7 = solve_lp_detailed(&lp7, None, &cfg);
        assert_eq!(r7.solution.status, LpStatus::Infeasible);

        // 08: Infeasible MIP (check LP relaxation runs cleanly: either Optimal or Infeasible)
        let lp8 = load_mps_lp("bench/miplib/synthetic/syn_08_infeasible_mip.mps");
        let r8 = solve_lp_detailed(&lp8, None, &cfg);
        assert!(
            matches!(r8.solution.status, LpStatus::Optimal | LpStatus::Infeasible),
            "syn_08 unexpected status {:?}",
            r8.solution.status
        );
        if r8.solution.status == LpStatus::Optimal {
            verify_optimal_kkt(&lp8, &r8.solution, 1e-6);
        }

        // 09: Unbounded LP + primal ray verification
        let lp9 = load_mps_lp("bench/miplib/synthetic/syn_09_unbounded_lp.mps");
        let r9 = solve_lp_detailed(&lp9, None, &cfg);
        assert_eq!(r9.solution.status, LpStatus::Unbounded);
        let ray = r9.primal_ray.as_ref().expect("unbounded LP must return primal ray");
        verify_primal_ray(&lp9, ray);

        // 10: Beale's 1955 cycling LP (exact opt = -1.25)
        let lp10 = load_mps_lp("bench/miplib/synthetic/syn_10_beale_cycling.mps");
        let r10 = solve_lp_detailed(&lp10, None, &cfg);
        verify_optimal_kkt(&lp10, &r10.solution, 1e-6);
        assert!((r10.solution.obj - (-1.25)).abs() < 1e-6, "beale obj={}", r10.solution.obj);
        assert!(r10.solution.iterations < 50, "beale took too many iters: {}", r10.solution.iterations);
    }

    #[test]
    fn beale_cycling_breaks_under_dantzig_and_bland() {
        let lp = load_mps_lp("bench/miplib/synthetic/syn_10_beale_cycling.mps");

        // Force Dantzig pricing (which cycles forever without anti-cycling!) with low triggers.
        let mut cfg_dantzig = PrimalSimplexConfig::default();
        cfg_dantzig.pricing = PricingStrategy::Dantzig;
        cfg_dantzig.perturb_trigger = 10;
        cfg_dantzig.bland_trigger = 30;
        cfg_dantzig.max_iterations = 500;
        let r_d = solve_lp_detailed(&lp, None, &cfg_dantzig);
        verify_optimal_kkt(&lp, &r_d.solution, 1e-6);
        assert!((r_d.solution.obj - (-1.25)).abs() < 1e-6);

        // Also test pure Bland with perturbation disabled.
        let mut cfg_bland = PrimalSimplexConfig::default();
        cfg_bland.pricing = PricingStrategy::Dantzig;
        cfg_bland.perturb_trigger = 0; // disable perturbation so Bland alone breaks the cycle
        cfg_bland.bland_trigger = 12;
        cfg_bland.max_iterations = 500;
        let r_b = solve_lp_detailed(&lp, None, &cfg_bland);
        verify_optimal_kkt(&lp, &r_b.solution, 1e-6);
        assert!((r_b.solution.obj - (-1.25)).abs() < 1e-6);
    }

    #[test]
    fn bound_to_bound_flip_and_empty_edge_cases() {
        // Boxed LP where entering variables flip directly from 0 to 10 without basis change.
        let csc = CscMatrix::from_triplets(
            1,
            3,
            &[
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, 1.0),
            ],
        )
        .unwrap();
        let lp = LpProblem {
            name: "bound_flip".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![-5.0, -3.0, -1.0],
            lower: vec![0.0, 0.0, 0.0],
            upper: vec![2.0, 2.0, 2.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![5.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let r = solve_lp_detailed(&lp, None, &PrimalSimplexConfig::default());
        verify_optimal_kkt(&lp, &r.solution, 1e-7);
        // x0=2 (-10), x1=2 (-6), x2=1 (-1) => -17.0
        assert!((r.solution.obj - (-17.0)).abs() < 1e-7);
        assert!(r.stats.bound_flips >= 1, "expected at least 1 bound flip");

        // 0-row box LP: optimal, unbounded, infeasible.
        let lp_box = LpProblem {
            name: "box_only".into(),
            sense: Sense::Max,
            obj_offset: 2.0,
            obj: vec![3.0, -4.0],
            lower: vec![-1.0, 2.0],
            upper: vec![5.0, 10.0],
            row_sense: vec![],
            rhs: vec![],
            range_val: vec![],
            csc: CscMatrix::zeros(0, 2),
            csr: None,
            col_names: vec![],
            row_names: vec![],
            };
        let rb = solve_lp_detailed(&lp_box, None, &PrimalSimplexConfig::default());
        assert_eq!(rb.solution.status, LpStatus::Optimal);
        // max 3*5 - 4*2 + 2 = 9
        assert!((rb.solution.obj - 9.0).abs() < 1e-9);
    }

    #[test]
    #[ignore = "requires bench/fetch_miplib.py"]
    fn warm_start_and_feasibility_pump_objective_updates() {
        let lp = load_mps_lp("bench/miplib/flugpl.mps.gz");
        let cfg = PrimalSimplexConfig::default();

        let mut solver = PrimalSimplexSolver::new(&lp, cfg.clone()).unwrap();
        let r0 = solver.solve(None);
        verify_optimal_kkt(&lp, &r0.solution, 1e-6);
        let opt_basis = r0.solution.basis.clone().unwrap();

        // Warm-start from optimal basis should finish in 0 iterations!
        let r_warm = solve_lp_detailed(&lp, Some(&opt_basis), &cfg);
        verify_optimal_kkt(&lp, &r_warm.solution, 1e-6);
        assert_eq!(r_warm.solution.iterations, 0, "warm-start from optimal basis must take 0 iters");

        // Simulate 10 Feasibility Pump L1-distance objective updates on the same solver.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
        let mut fp_obj = vec![0.0; lp.n_cols()];
        let mut cur_lp = lp.clone();
        cur_lp.sense = Sense::Min;
        cur_lp.obj_offset = 0.0;

        for round in 0..10 {
            for j in 0..lp.n_cols() {
                // Random L1 projection direction in {-1, 0, +1}
                let r = rng.next_usize(3);
                fp_obj[j] = match r {
                    0 => -1.0,
                    1 => 0.0,
                    _ => 1.0,
                };
            }
            solver.set_objective(&fp_obj, 0.0, Sense::Min).unwrap();
            let res = solver.resolve();
            cur_lp.obj = fp_obj.clone();
            assert_eq!(
                res.stats.phase1_iters, 0,
                "FP round {round} should stay primal feasible (0 Phase I iters)"
            );
            if res.solution.status == LpStatus::Optimal {
                verify_optimal_kkt(&cur_lp, &res.solution, 1e-6);
            } else if res.solution.status == LpStatus::Unbounded {
                verify_primal_ray(&cur_lp, res.primal_ray.as_ref().unwrap());
            } else {
                panic!("unexpected status {:?} on FP round {round}", res.solution.status);
            }
        }
    }

    #[test]
    #[ignore = "requires bench/fetch_miplib.py"]
    fn tier1_miplib_2017_lp_relaxations() {
        let instances: [(&str, f64); 15] = [
            ("f2gap40400", 20650.898153846155),
            ("gr4x6", 185.55),
            ("opt1217", -20.02139037433155),
            ("flugpl", 1167185.7255924172),
            ("gt2", 13460.23307435118),
            ("supportcase16", 272.0),
            ("sp150x300d", 4.891111840310599),
            ("neos-5192052-neckar", -11980000.0),
            ("b-ball", -1.8181818181818181),
            ("nexp-50-20-1-1", 12.030303030303031),
            ("khb05250", 95919464.0),
            ("mod010", 6532.083333333333),
            ("p200x1188c", 5678.607089412764),
            ("p0201", 6875.0),
            ("dcmulti", 183975.5396934866),
        ];

        let cfg = PrimalSimplexConfig::default();
        println!(
            "\n[Tier 1] {:<22} {:>6} {:>6} {:>8} {:>7} {:>7} {:>6} {:>9} {:>16} {:>9} {:>9}",
            "Instance",
            "Rows",
            "Cols",
            "Iters",
            "Ph1",
            "Ph2",
            "Flips",
            "Time(ms)",
            "LP Obj",
            "MaxPInf",
            "MaxDInf"
        );
        for (name, ref_obj) in instances {
            let rel = format!("bench/miplib/{name}.mps.gz");
            let lp = load_mps_lp(&rel);
            let res = solve_lp_detailed(&lp, None, &cfg);
            println!(
                "[Tier 1] {:<22} {:>6} {:>6} {:>8} {:>7} {:>7} {:>6} {:>9.2} {:>16.6} {:>9.2e} {:>9.2e}",
                name,
                lp.n_rows(),
                lp.n_cols(),
                res.solution.iterations,
                res.stats.phase1_iters,
                res.stats.phase2_iters,
                res.stats.bound_flips,
                res.solution.solve_time_s * 1000.0,
                res.solution.obj,
                res.stats.max_primal_infeas,
                res.stats.max_dual_infeas
            );
            verify_optimal_kkt(&lp, &res.solution, 1e-6);
            let tol = 1e-6 * ref_obj.abs().max(1.0);
            assert!(
                (res.solution.obj - ref_obj).abs() <= tol,
                "{name}: obj {} != HiGHS ref {}",
                res.solution.obj,
                ref_obj
            );
        }
    }

    #[test]
    #[ignore = "requires bench/fetch_miplib.py"]
    fn tier2_miplib_2017_lp_relaxations() {
        let instances: [(&str, f64); 16] = [
            ("gen-ip054", 6765.209043),
            ("gen-ip002", -4840.541961),
            ("pk1", 0.0),
            ("markshare_4_0", 0.0),
            ("mas76", 38893.90364),
            ("mas74", 10482.79528),
            ("mik-250-20-75-4", -61651.2271),
            ("air05", 25877.60927),
            ("eil33-2", 811.2789961),
            ("swath1", 334.4968581),
            ("beasleyC3", 40.42682927),
            ("tr12-30", 14210.42652),
            ("pg5_34", -16646.58602),
            ("timtab1", 28694.0),
            ("gmu-35-40", -2406943.556),
            ("stein45inf", 22.0),
        ];

        let cfg = PrimalSimplexConfig::default();
        println!(
            "\n[Tier 2] {:<22} {:>6} {:>6} {:>8} {:>7} {:>7} {:>6} {:>9} {:>16} {:>9} {:>9}",
            "Instance",
            "Rows",
            "Cols",
            "Iters",
            "Ph1",
            "Ph2",
            "Flips",
            "Time(ms)",
            "LP Obj",
            "MaxPInf",
            "MaxDInf"
        );
        for (name, ref_obj) in instances {
            let rel = format!("bench/miplib/{name}.mps.gz");
            let lp = load_mps_lp(&rel);
            let res = solve_lp_detailed(&lp, None, &cfg);
            println!(
                "[Tier 2] {:<22} {:>6} {:>6} {:>8} {:>7} {:>7} {:>6} {:>9.2} {:>16.6} {:>9.2e} {:>9.2e}",
                name,
                lp.n_rows(),
                lp.n_cols(),
                res.solution.iterations,
                res.stats.phase1_iters,
                res.stats.phase2_iters,
                res.stats.bound_flips,
                res.solution.solve_time_s * 1000.0,
                res.solution.obj,
                res.stats.max_primal_infeas,
                res.stats.max_dual_infeas
            );
            verify_optimal_kkt(&lp, &res.solution, 1e-5);
            let tol = 1e-5 * ref_obj.abs().max(1.0);
            assert!(
                (res.solution.obj - ref_obj).abs() <= tol,
                "{name}: obj {} != HiGHS ref {}",
                res.solution.obj,
                ref_obj
            );
        }
    }

    #[test]
    #[ignore = "requires bench/fetch_miplib.py"]
    fn limits_and_singular_warm_start_recovery() {
        let lp = load_mps_lp("bench/miplib/mod010.mps.gz");

        // Iteration limit cleanly stops and returns IterationLimit.
        let mut cfg_lim = PrimalSimplexConfig::default();
        cfg_lim.max_iterations = 5;
        let r_lim = solve_lp_detailed(&lp, None, &cfg_lim);
        assert_eq!(r_lim.solution.status, LpStatus::IterationLimit);
        assert_eq!(r_lim.solution.iterations, 5);

        // Time limit = 0.0 stops promptly.
        let mut cfg_time = PrimalSimplexConfig::default();
        cfg_time.time_limit_s = 0.0;
        let r_time = solve_lp_detailed(&lp, None, &cfg_time);
        assert_eq!(r_time.solution.status, LpStatus::TimeLimit);

        // Singular / invalid warm-start basis cleanly falls back and still reaches Optimal.
        let lp_small = load_mps_lp("bench/miplib/gr4x6.mps.gz");
        let bad_basis = Basis::new(
            vec![nm_core::BasisStatus::Basic; lp_small.n_cols()],
            vec![nm_core::BasisStatus::AtLower; lp_small.n_rows()],
        );
        let r_rec = solve_lp_detailed(&lp_small, Some(&bad_basis), &PrimalSimplexConfig::default());
        verify_optimal_kkt(&lp_small, &r_rec.solution, 1e-6);
        assert!((r_rec.solution.obj - 185.55).abs() < 1e-6);

        // In-place bound tightening + warm resolve (simulating diving / barrier crossover).
        let mut solver = PrimalSimplexSolver::new(&lp_small, PrimalSimplexConfig::default()).unwrap();
        let r_base = solver.solve(None);
        verify_optimal_kkt(&lp_small, &r_base.solution, 1e-6);
        // Pick a variable with fractional/interior value and fix it to its upper bound.
        let mut fixed_col = None;
        for j in 0..lp_small.n_cols() {
            let x = r_base.solution.primal[j];
            if lp_small.upper[j].is_finite() && (lp_small.upper[j] - x) > 0.1 {
                fixed_col = Some(j);
                break;
            }
        }
        if let Some(col) = fixed_col {
            let u = lp_small.upper[col];
            solver.set_col_bounds(col, u, u).unwrap();
            let r_tight = solver.resolve();
            let mut lp_mod = lp_small.clone();
            lp_mod.lower[col] = u;
            lp_mod.upper[col] = u;
            if r_tight.solution.status == LpStatus::Optimal {
                verify_optimal_kkt(&lp_mod, &r_tight.solution, 1e-6);
                assert!(r_tight.solution.obj >= r_base.solution.obj - 1e-6);
            } else {
                assert_eq!(r_tight.solution.status, LpStatus::Infeasible);
            }
        }
    }

    #[test]
    #[ignore = "requires bench/fetch_miplib.py"]
    fn partial_pricing_matches_full_devex() {
        let lp = load_mps_lp("bench/miplib/mod010.mps.gz");
        let mut cfg_full = PrimalSimplexConfig::default();
        cfg_full.pricing = PricingStrategy::Devex;
        let r_full = solve_lp_detailed(&lp, None, &cfg_full);
        verify_optimal_kkt(&lp, &r_full.solution, 1e-6);

        let mut cfg_part = PrimalSimplexConfig::default();
        cfg_part.pricing = PricingStrategy::PartialDevex;
        cfg_part.partial_block_size = 256;
        let r_part = solve_lp_detailed(&lp, None, &cfg_part);
        verify_optimal_kkt(&lp, &r_part.solution, 1e-6);

        let scale = r_full.solution.obj.abs().max(1.0);
        assert!(
            (r_full.solution.obj - r_part.solution.obj).abs() <= 1e-6 * scale,
            "full {} vs partial {}",
            r_full.solution.obj,
            r_part.solution.obj
        );
    }

    #[test]
    fn regression_unfix_fixed_variable_and_warm_start_fixed_status() {
        // Repro 1: unfixing a previously Fixed variable via set_col_bounds + resolve().
        let csc = CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
        )
        .unwrap();
        let lp_fixed = LpProblem {
            name: "unfix_repro".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![-1.0, 0.0],
            lower: vec![0.0, 0.0],
            upper: vec![0.0, 20.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![20.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mut solver =
            PrimalSimplexSolver::new(&lp_fixed, PrimalSimplexConfig::default()).unwrap();
        let r0 = solver.solve(None);
        verify_optimal_kkt(&lp_fixed, &r0.solution, 1e-7);
        assert!((r0.solution.obj - 0.0).abs() < 1e-7);
        assert_eq!(r0.solution.basis.as_ref().unwrap().col_status[0], nm_core::BasisStatus::Fixed);

        // Unfix x0 to [0, 10] and resolve: must reach obj = -10.0, x0 = 10.0.
        solver.set_col_bounds(0, 0.0, 10.0).unwrap();
        let r1 = solver.resolve();
        let mut lp_unfixed = lp_fixed.clone();
        lp_unfixed.upper[0] = 10.0;
        verify_optimal_kkt(&lp_unfixed, &r1.solution, 1e-7);
        assert!((r1.solution.obj - (-10.0)).abs() < 1e-7, "got obj={}", r1.solution.obj);
        assert!((r1.solution.primal[0] - 10.0).abs() < 1e-7, "got x0={}", r1.solution.primal[0]);

        // Also unfix to (-inf, 15] (lower infinite) and (-inf, +inf) (free).
        solver.set_col_bounds(0, 0.0, 0.0).unwrap();
        let _ = solver.resolve();
        solver.set_col_bounds(0, f64::NEG_INFINITY, 15.0).unwrap();
        let r_mi = solver.resolve();
        let mut lp_mi = lp_fixed.clone();
        lp_mi.lower[0] = f64::NEG_INFINITY;
        lp_mi.upper[0] = 15.0;
        verify_optimal_kkt(&lp_mi, &r_mi.solution, 1e-7);
        assert!((r_mi.solution.obj - (-15.0)).abs() < 1e-7);

        // Repro 2: warm-starting solve(Some(&basis)) where a non-fixed col is marked Fixed.
        let fixed_basis = Basis::new(
            vec![nm_core::BasisStatus::Fixed, nm_core::BasisStatus::AtLower],
            vec![nm_core::BasisStatus::Basic],
        );
        let r2 = solve_lp_detailed(&lp_unfixed, Some(&fixed_basis), &PrimalSimplexConfig::default());
        verify_optimal_kkt(&lp_unfixed, &r2.solution, 1e-7);
        assert!((r2.solution.obj - (-10.0)).abs() < 1e-7, "warm Fixed got obj={}", r2.solution.obj);
        assert!((r2.solution.primal[0] - 10.0).abs() < 1e-7);
    }
}
