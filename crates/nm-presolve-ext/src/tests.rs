use std::path::PathBuf;
use std::time::Instant;

use nm_core::{
    CscMatrix, LpProblem, LpStatus, MipProblem, MipSolution, MipStatus, PresolvePostsolve,
    RowSense, Sense, Tolerances, Triplet, VarType, Xoshiro256PlusPlus,
};
use nm_mps::{
    MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType,
};
use nm_presolve::{presolve_default, verify_mip_feasible, PresolveStatus};
use nm_simplex_dual::{solve_lp, DualSimplexConfig};

use crate::{
    presolve_extended, presolve_extended_default, verify_extended_postsolve,
    ExtendedPresolveConfig,
};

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

    let lp = LpProblem {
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

    let var_types = mps
        .var_types
        .iter()
        .map(|&vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

    MipProblem::new(lp, var_types).expect("valid MipProblem from MpsProblem")
}

/// Brute-force enumerates all feasible integer solutions of a small MIP with bounded integer vars
/// (and optional implicit-integer continuous vars whose exact value is uniquely determined by
/// equality rows or checked over integer grid).
fn enumerate_integer_points(mip: &MipProblem) -> Vec<Vec<f64>> {
    let n = mip.n_cols();
    if n == 0 {
        // Check empty rows.
        let tol = Tolerances::default();
        if verify_mip_feasible(mip, &[], &tol).is_ok() {
            return vec![vec![]];
        } else {
            return vec![];
        }
    }

    let mut ranges = Vec::with_capacity(n);
    for j in 0..n {
        let lo = mip.lp.lower[j].ceil() as i64;
        let hi = mip.lp.upper[j].floor() as i64;
        if lo > hi {
            return Vec::new();
        }
        ranges.push((lo, hi));
    }

    let tol = Tolerances::default();
    let mut cur = vec![0.0; n];
    let mut out = Vec::new();

    fn dfs(
        idx: usize,
        ranges: &[(i64, i64)],
        mip: &MipProblem,
        tol: &Tolerances,
        cur: &mut [f64],
        out: &mut Vec<Vec<f64>>,
    ) {
        if idx == ranges.len() {
            if verify_mip_feasible(mip, cur, tol).is_ok() {
                out.push(cur.to_vec());
            }
            return;
        }
        let (lo, hi) = ranges[idx];
        for v in lo..=hi {
            cur[idx] = v as f64;
            dfs(idx + 1, ranges, mip, tol, cur, out);
        }
    }

    dfs(0, &ranges, mip, &tol, &mut cur, &mut out);
    out
}

fn best_obj(mip: &MipProblem, pts: &[Vec<f64>]) -> Option<(f64, Vec<f64>)> {
    if pts.is_empty() {
        return None;
    }
    let mut best_val = mip.lp.eval_obj(&pts[0]);
    let mut best_pt = pts[0].clone();
    for p in &pts[1..] {
        let v = mip.lp.eval_obj(p);
        let better = match mip.lp.sense {
            Sense::Min => v < best_val,
            Sense::Max => v > best_val,
        };
        if better {
            best_val = v;
            best_pt = p.clone();
        }
    }
    Some((best_val, best_pt))
}

#[test]
fn fused_pipeline_synergy_probing_equiv_clique_sparsify_implint_and_lp_tightening() {
    // Craft a rich MIP where EVERY pass fires in concert:
    // Binary vars: x0, x1, x2, x3, x4, x5
    // Continuous var: s (implicit integer via equality row!)
    // - Pairwise set-packing triangle on x0, x1, x2:
    //   x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1  --> clique_merge lifts to x0 + x1 + x2 <= 1!
    // - Hidden binary equivalence via implication cycle:
    //   x3 - x4 <= 0 and x4 - x5 <= 0 and x5 - x3 <= 0 --> x3 == x4 == x5 (equiv_agg eliminates 2!)
    // - Dense block equality + dependent inequality for sparsification:
    //   x0 + x1 + x2 + s == 2   (also makes s implicit-int with bounds [0.2, 2.8] -> [1, 2]!)
    //   2*x0 + 2*x1 + 2*x2 + 2*s + x3 <= 5  --> sparsify reduces to x3 <= 1!
    // Objective: max x0 + x1 + x2 + 0.5*x3 + 0.5*x4 + 0.5*x5 - 0.1*s + 3.0
    let triplets = vec![
        // r0..r2: triangle pairwise set-packing
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(1, 1, 1.0),
        Triplet::new(1, 2, 1.0),
        Triplet::new(2, 0, 1.0),
        Triplet::new(2, 2, 1.0),
        // r3..r5: 3-cycle implication x3 <= x4 <= x5 <= x3 => x3 == x4 == x5
        Triplet::new(3, 3, 1.0),
        Triplet::new(3, 4, -1.0),
        Triplet::new(4, 4, 1.0),
        Triplet::new(4, 5, -1.0),
        Triplet::new(5, 5, 1.0),
        Triplet::new(5, 3, -1.0),
        // r6: equality making s implicit-int and serving as sparsify reducer
        Triplet::new(6, 0, 1.0),
        Triplet::new(6, 1, 1.0),
        Triplet::new(6, 2, 1.0),
        Triplet::new(6, 6, 1.0),
        // r7: dense inequality containing 2*r6
        Triplet::new(7, 0, 2.0),
        Triplet::new(7, 1, 2.0),
        Triplet::new(7, 2, 2.0),
        Triplet::new(7, 6, 2.0),
        Triplet::new(7, 3, 1.0),
        // r8: second up-lock on x3, x4, x5 so dual_implied_eq does not bypass probing/equiv_agg
        Triplet::new(8, 0, 1.0),
        Triplet::new(8, 1, 1.0),
        Triplet::new(8, 3, 1.0),
        Triplet::new(8, 4, 1.0),
        Triplet::new(8, 5, 1.0),
    ];

    let lp = LpProblem {
        name: "fused_synergy".into(),
        sense: Sense::Max,
        obj_offset: 3.0,
        obj: vec![1.0, 1.0, 1.0, 0.5, 0.5, 0.5, -0.1],
        lower: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
        upper: vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.8],
        row_sense: vec![
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
            RowSense::Eq,
            RowSense::Le,
            RowSense::Le,
        ],
        rhs: vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 5.0, 4.0],
        range_val: vec![0.0; 9],
        csc: CscMatrix::from_triplets(9, 7, &triplets).unwrap(),
        csr: None,
        col_names: (0..7).map(|j| format!("v{j}")).collect(),
        row_names: (0..9).map(|i| format!("c{i}")).collect(),
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();

    // Solve LP relaxation before and after extended presolve to verify LP tightening!
    let lp_cfg = DualSimplexConfig::default();
    let lp_orig = solve_lp(&mip.lp, &lp_cfg);
    assert_eq!(lp_orig.status, LpStatus::Optimal);

    let base_res = presolve_default(&mip).unwrap();
    let lp_base = solve_lp(&base_res.reduced.lp, &lp_cfg);
    assert_eq!(lp_base.status, LpStatus::Optimal);

    let ext_res = presolve_extended_default(&mip).unwrap();
    assert!(
        ext_res.status == PresolveStatus::Reduced || ext_res.status == PresolveStatus::Solved
    );
    assert!(ext_res.stats.sparsify_ops >= 1, "sparsify should fire");
    assert!(ext_res.stats.cliques_merged >= 1, "clique_merge should fire");
    assert!(ext_res.stats.equiv_vars_aggregated >= 2, "equiv_agg should fire");
    assert!(
        ext_res.reduced.n_cols() < base_res.reduced.n_cols(),
        "extended presolve should eliminate strictly more cols than base presolve"
    );

    // Check LP relaxation tightened strictly (Max problem: LP upper bound decreases!).
    let ext_lp_obj = if ext_res.status == PresolveStatus::Solved {
        ext_res.reduced.lp.obj_offset
    } else {
        let s = solve_lp(&ext_res.reduced.lp, &lp_cfg);
        assert_eq!(s.status, LpStatus::Optimal);
        s.obj
    };
    // Orig LP allows x0=x1=x2=0.5 (sum=1.5), x3=x4=x5=1.0, s=0.5 -> obj = 3 + 1.5 + 1.5 - 0.05 = 5.95
    // Tightened LP enforces x0+x1+x2 <= 1, s >= 1 -> obj <= 3 + 1.0 + 1.5 - 0.1 = 5.4!
    assert!(
        ext_lp_obj < lp_base.obj - 0.4,
        "expected strict LP tightening: ext_lp_obj={ext_lp_obj} vs base={}",
        lp_base.obj
    );

    // Exact postsolve check via brute-force optimal solution!
    let tol = Tolerances::default();
    if ext_res.status == PresolveStatus::Solved {
        let check = verify_extended_postsolve(&mip, &ext_res, &[], &tol).unwrap();
        assert!((check.orig_feas.obj - 5.4).abs() < 1e-9);
    } else {
        let red_pts = enumerate_integer_points(&ext_res.reduced);
        let (red_opt, red_x) = best_obj(&ext_res.reduced, &red_pts).unwrap();
        let check = verify_extended_postsolve(&mip, &ext_res, &red_x, &tol).unwrap();
        assert!((red_opt - 5.4).abs() < 1e-9);
        assert!(check.obj_diff < 1e-9);
        // Verify uncrush_mip via PresolvePostsolve trait too.
        let mip_sol = MipSolution {
            status: MipStatus::Optimal,
            primal: red_x,
            obj: red_opt,
            dual_bound: red_opt,
            gap: 0.0,
            nodes: 1,
            solve_time_s: 0.0,
            lp_iters: 0,
        };
        let uncrushed = <crate::ExtendedPresolveResult as PresolvePostsolve>::uncrush_mip(
            &ext_res, &mip_sol,
        )
        .unwrap();
        assert!((uncrushed.obj - 5.4).abs() < 1e-9);
        assert!(verify_mip_feasible(&mip, &uncrushed.primal, &tol).is_ok());
    }
}

#[test]
fn brute_force_verify_150_random_structured_mips() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2026_1226_A55A_5A5A);
    let tol = Tolerances::default();

    let mut feasible_count = 0usize;
    let mut infeasible_count = 0usize;
    let mut solved_by_presolve = 0usize;
    let mut total_equiv_agg = 0usize;
    let mut total_cliques_merged = 0usize;
    let mut total_sparsify_ops = 0usize;
    let mut total_impl_int = 0usize;
    let mut total_probing_fixed = 0usize;

    for inst in 0..150 {
        let n_bin = rng.gen_range_usize(4, 7);
        let n_gen = rng.gen_range_usize(0, 2);
        let has_impl_cont = inst % 3 == 0;
        let n_cols = n_bin + n_gen + usize::from(has_impl_cont);

        let mut var_types = Vec::with_capacity(n_cols);
        let mut lower = Vec::with_capacity(n_cols);
        let mut upper = Vec::with_capacity(n_cols);

        for _j in 0..n_bin {
            // Mix Binary and [0, 1] Integer.
            var_types.push(if rng.next_usize(4) == 0 {
                VarType::Integer
            } else {
                VarType::Binary
            });
            lower.push(0.0);
            upper.push(1.0);
        }
        for _ in 0..n_gen {
            var_types.push(VarType::Integer);
            let lo = (rng.next_usize(3) as i64 - 1) as f64;
            let hi = lo + rng.gen_range_usize(1, 3) as f64;
            lower.push(lo);
            upper.push(hi);
        }
        if has_impl_cont {
            var_types.push(VarType::Continuous);
            // Fractional bounds: on inst % 6 == 3 (upgrade_var_types == false), lower=-0.4 is not
            // implied-free so `s` survives algebraic presolve and exercises implint metadata;
            // on other instances `s` exercises implied-free substitution and/or upgrade!
            lower.push(if inst % 6 == 3 { -0.4 } else { -3.4 });
            upper.push(5.6);
        }

        let mut triplets: Vec<Triplet> = Vec::new();
        let mut row_sense: Vec<RowSense> = Vec::new();
        let mut rhs: Vec<f64> = Vec::new();
        let mut range_val: Vec<f64> = Vec::new();
        let mut next_row = 0u32;

        // 1. Inject pairwise clique clusters (so clique_merge activates frequently).
        if inst % 2 == 0 && n_bin >= 3 {
            let k = if n_bin >= 4 && rng.next_usize(2) == 0 { 4 } else { 3 };
            let mut neg_flags = Vec::with_capacity(k);
            for _ in 0..k {
                neg_flags.push(rng.next_usize(3) == 0);
            }
            for a in 0..k {
                for b in (a + 1)..k {
                    let mut b_rhs = 1.0;
                    let ca = if neg_flags[a] {
                        b_rhs -= 1.0;
                        -1.0
                    } else {
                        1.0
                    };
                    let cb = if neg_flags[b] {
                        b_rhs -= 1.0;
                        -1.0
                    } else {
                        1.0
                    };
                    triplets.push(Triplet::new(next_row, a as u32, ca));
                    triplets.push(Triplet::new(next_row, b as u32, cb));
                    row_sense.push(RowSense::Le);
                    rhs.push(b_rhs);
                    range_val.push(0.0);
                    next_row += 1;
                }
            }
        }

        // 2. Inject hidden 2-step or 3-step binary implication cycles (so equiv_agg activates).
        if inst % 3 != 2 && n_bin >= 4 {
            let a = n_bin - 3;
            let b = n_bin - 2;
            let c = n_bin - 1;
            let neg_b = rng.next_usize(2) == 0;
            // If !neg_b: x_a <= x_b <= x_c <= x_a  => x_a == x_b == x_c
            // If neg_b:  x_a + x_b <= 1, x_a + x_b >= 1 (wait: use 3-step with x_c)
            if !neg_b {
                for &(u, v) in &[(a, b), (b, c), (c, a)] {
                    triplets.push(Triplet::new(next_row, u as u32, 1.0));
                    triplets.push(Triplet::new(next_row, v as u32, -1.0));
                    row_sense.push(RowSense::Le);
                    rhs.push(0.0);
                    range_val.push(0.0);
                    next_row += 1;
                }
            } else {
                // x_a + x_b <= 1, x_b + x_c >= 1, x_c <= x_a => x_c = x_a and x_b = 1 - x_a!
                triplets.push(Triplet::new(next_row, a as u32, 1.0));
                triplets.push(Triplet::new(next_row, b as u32, 1.0));
                row_sense.push(RowSense::Le);
                rhs.push(1.0);
                range_val.push(0.0);
                next_row += 1;

                triplets.push(Triplet::new(next_row, b as u32, 1.0));
                triplets.push(Triplet::new(next_row, c as u32, 1.0));
                row_sense.push(RowSense::Ge);
                rhs.push(1.0);
                range_val.push(0.0);
                next_row += 1;

                triplets.push(Triplet::new(next_row, c as u32, 1.0));
                triplets.push(Triplet::new(next_row, a as u32, -1.0));
                row_sense.push(RowSense::Le);
                rhs.push(0.0);
                range_val.push(0.0);
                next_row += 1;
            }
        }

        // 3. Inject an equality row + dependent row (so sparsify and implint both activate).
        if has_impl_cont {
            let cont_col = (n_cols - 1) as u32;
            let eq_rhs = rng.gen_range_usize(1, 3) as f64;
            // r_eq: x0 + x1 + x2 - s == eq_rhs
            triplets.push(Triplet::new(next_row, 0, 1.0));
            triplets.push(Triplet::new(next_row, 1, 1.0));
            triplets.push(Triplet::new(next_row, 2, 1.0));
            triplets.push(Triplet::new(next_row, cont_col, -1.0));
            row_sense.push(RowSense::Eq);
            rhs.push(eq_rhs);
            range_val.push(0.0);
            next_row += 1;

            // r_dep: 2*(x0 + x1 + x2 - s) + x3 <= 2*eq_rhs + 1
            triplets.push(Triplet::new(next_row, 0, 2.0));
            triplets.push(Triplet::new(next_row, 1, 2.0));
            triplets.push(Triplet::new(next_row, 2, 2.0));
            triplets.push(Triplet::new(next_row, cont_col, -2.0));
            triplets.push(Triplet::new(next_row, 3, 1.0));
            row_sense.push(RowSense::Le);
            rhs.push(2.0 * eq_rhs + 1.0);
            range_val.push(0.0);
            next_row += 1;

    // r_keep: s + x3 <= 4 (keeps s multi-row so it survives algebraic presolve
            // and gets detected by implint!)
            // Use a non-redundant bound (<= 1.0) so nm-presolve cannot drop it as redundant!
            triplets.push(Triplet::new(next_row, cont_col, 1.0));
            triplets.push(Triplet::new(next_row, 3, 1.0));
            row_sense.push(RowSense::Le);
            rhs.push(1.0);
            range_val.push(0.0);
            next_row += 1;
        }

        // 4. Add random linear constraints (Le, Ge, Eq, Range).
        let n_rand_rows = rng.gen_range_usize(2, 5);
        for _ in 0..n_rand_rows {
            let n_int_cols = n_bin + n_gen;
            let nnz_r = rng.gen_range_usize(2, n_int_cols.min(4) + 1);
            let mut cols: Vec<usize> = (0..n_int_cols).collect();
            rng.shuffle(&mut cols);
            cols.truncate(nnz_r);

            let mut min_a = 0.0;
            let mut max_a = 0.0;
            for &c in &cols {
                let raw = (rng.next_usize(7) as i64 - 3) as f64;
                let coeff = if raw == 0.0 { 1.0 } else { raw };
                triplets.push(Triplet::new(next_row, c as u32, coeff));
                if coeff > 0.0 {
                    min_a += coeff * lower[c];
                    max_a += coeff * upper[c];
                } else {
                    min_a += coeff * upper[c];
                    max_a += coeff * lower[c];
                }
            }
            let span = (max_a - min_a).max(1.0);
            match rng.next_usize(4) {
                0 => {
                    row_sense.push(RowSense::Le);
                    rhs.push((min_a + rng.gen_range_f64(0.2, 0.85) * span).round());
                    range_val.push(0.0);
                }
                1 => {
                    row_sense.push(RowSense::Ge);
                    rhs.push((min_a + rng.gen_range_f64(0.15, 0.8) * span).round());
                    range_val.push(0.0);
                }
                2 => {
                    row_sense.push(RowSense::Eq);
                    rhs.push((min_a + rng.gen_range_f64(0.25, 0.75) * span).round());
                    range_val.push(0.0);
                }
                _ => {
                    row_sense.push(RowSense::Range);
                    let lo = (min_a + rng.gen_range_f64(0.15, 0.5) * span).round();
                    let w = rng.gen_range_usize(1, 4) as f64;
                    if rng.next_usize(2) == 0 {
                        rhs.push(lo);
                        range_val.push(w);
                    } else {
                        rhs.push(lo + w);
                        range_val.push(-w);
                    }
                }
            }
            next_row += 1;
        }

        let n_rows = next_row as usize;
        let obj: Vec<f64> = (0..n_cols)
            .map(|_| (rng.next_usize(19) as i64 - 9) as f64)
            .collect();
        let lp = LpProblem {
            name: format!("rand_ext_{inst}"),
            sense: if inst % 2 == 0 { Sense::Min } else { Sense::Max },
            obj_offset: (rng.next_usize(11) as i64 - 5) as f64,
            obj,
            lower,
            upper,
            row_sense,
            rhs,
            range_val,
            csc: CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap(),
            csr: None,
            col_names: (0..n_cols).map(|j| format!("x{j}")).collect(),
            row_names: (0..n_rows).map(|i| format!("r{i}")).collect(),
        };
        let mip = MipProblem::new(lp, var_types).unwrap();

        // Notice: when `has_impl_cont` is true, the continuous variable `s` is uniquely forced to
        // `x0 + x1 + x2 - eq_rhs` (which is always an integer in `[-3, 5]`), so enumerating over
        // integer points gives the EXACT full set of feasible MIP solutions!
        let orig_pts = enumerate_integer_points(&mip);
        let orig_best = best_obj(&mip, &orig_pts);

        let mut cfg = ExtendedPresolveConfig::default();
        // Exercise optional upgrade on half of instances.
        cfg.implint.upgrade_var_types = inst % 6 == 0;
        let res = presolve_extended(&mip, &cfg).unwrap();

        total_equiv_agg += res.stats.equiv_vars_aggregated;
        total_cliques_merged += res.stats.cliques_merged + res.stats.clique_single_rows_lifted;
        total_sparsify_ops += res.stats.sparsify_ops;
        total_impl_int += res.stats.impl_int_detected
            + res.stats.impl_int_bounds_tightened
            + res.stats.impl_int_upgraded;
        total_probing_fixed += res.stats.probing_fixed_vars;

        match orig_best {
            None => {
                infeasible_count += 1;
                if res.status == PresolveStatus::Infeasible {
                    continue;
                }
                assert_ne!(
                    res.status,
                    PresolveStatus::Solved,
                    "inst {inst}: presolve claimed Solved on infeasible MIP!"
                );
                let red_pts = enumerate_integer_points(&res.reduced);
                assert!(
                    red_pts.is_empty(),
                    "inst {inst}: reduced MIP has {} feasible pts while orig is infeasible!",
                    red_pts.len()
                );
            }
            Some((orig_opt, _)) => {
                feasible_count += 1;
                assert!(
                    res.status == PresolveStatus::Reduced || res.status == PresolveStatus::Solved,
                    "inst {inst}: presolve falsely declared feasible MIP {:?}!",
                    res.status
                );

                if res.status == PresolveStatus::Solved {
                    solved_by_presolve += 1;
                    let check = verify_extended_postsolve(&mip, &res, &[], &tol)
                        .unwrap_or_else(|e| panic!("inst {inst} Solved postsolve failed: {e}"));
                    assert!(
                        (check.orig_feas.obj - orig_opt).abs() < 1e-8,
                        "inst {inst}: Solved obj {} != brute-force opt {}",
                        check.orig_feas.obj,
                        orig_opt
                    );
                } else {
                    let red_pts = enumerate_integer_points(&res.reduced);
                    assert!(
                        !red_pts.is_empty(),
                        "inst {inst}: reduced MIP lost all feasible solutions!"
                    );

                    // Verify every impl_int variable is truly integral on all reduced feasible points!
                    for (j, &is_ii) in res.impl_int.iter().enumerate() {
                        if is_ii {
                            for p in &red_pts {
                                assert!(
                                    (p[j] - p[j].round()).abs() <= 1e-6,
                                    "inst {inst}: impl_int var {j} took fractional value {}",
                                    p[j]
                                );
                            }
                        }
                    }

                    // Verify optimal objective matches brute-force exact optimum!
                    let (red_opt, red_best_x) = best_obj(&res.reduced, &red_pts).unwrap();
                    assert!(
                        (red_opt - orig_opt).abs() < 1e-8,
                        "inst {inst}: reduced opt {red_opt} != orig opt {orig_opt}!"
                    );

                    // Verify exact postsolve on optimal point AND up to 16 distinct feasible points!
                    let best_check = verify_extended_postsolve(&mip, &res, &red_best_x, &tol)
                        .unwrap_or_else(|e| panic!("inst {inst} best postsolve failed: {e}"));
                    assert!(best_check.obj_diff < 1e-8);

                    for p in red_pts.iter().take(16) {
                        let chk = verify_extended_postsolve(&mip, &res, p, &tol)
                            .unwrap_or_else(|e| panic!("inst {inst} postsolve failed: {e}"));
                        assert!(chk.obj_diff < 1e-8);
                    }
                }
            }
        }
    }

    assert!(feasible_count >= 50, "too few feasible instances: {feasible_count}");
    assert!(infeasible_count >= 10, "too few infeasible instances: {infeasible_count}");
    assert!(total_equiv_agg > 0, "equiv_agg never fired");
    assert!(total_cliques_merged > 0, "clique_merge never fired");
    assert!(total_sparsify_ops > 0, "sparsify never fired");
    assert!(total_impl_int > 0, "implint never fired");
    assert!(total_probing_fixed > 0, "probing never fixed vars");
    eprintln!(
        "[brute-force 150 MIPs] feasible={feasible_count} infeasible={infeasible_count} \
         solved_by_presolve={solved_by_presolve} equiv_agg={total_equiv_agg} \
         cliques_merged={total_cliques_merged} sparsify_ops={total_sparsify_ops} \
         impl_int={total_impl_int} probing_fixed={total_probing_fixed}"
    );
}

#[test]
fn synthetic_mps_suite_zero_regressions() {
    let syn_dir = bench_root().join("synthetic");
    if !syn_dir.exists() {
        return;
    }

    let cases = [
        ("syn_01_pure_lp.mps", false, false),
        ("syn_02_pure_ip.mps", false, false),
        ("syn_03_milp.mps", false, false),
        ("syn_04_objsense_max.mps", false, false),
        ("syn_05_ranges.mps", false, false),
        ("syn_06_bounds.mps", false, false),
        ("syn_07_infeasible_lp.mps", true, false),
        ("syn_08_infeasible_mip.mps", true, false),
        ("syn_09_unbounded_lp.mps", false, true),
        ("syn_10_beale_cycling.mps", false, false),
    ];

    let lp_cfg = DualSimplexConfig::default();
    let tol = Tolerances::default();

    for &(fname, expect_infeas, expect_unb) in &cases {
        let path = syn_dir.join(fname);
        let mps = MpsProblem::from_file(&path).unwrap();
        let mip = mps_to_mip(&mps);

        let res = presolve_extended_default(&mip).unwrap();
        if expect_infeas {
            if res.status == PresolveStatus::Reduced {
                let lp = solve_lp(&res.reduced.lp, &lp_cfg);
                assert!(
                    lp.status == LpStatus::Infeasible || mip.n_integers() > 0,
                    "{fname}: expected infeasible"
                );
            } else {
                assert_eq!(res.status, PresolveStatus::Infeasible, "{fname}");
            }
        } else if expect_unb {
            assert!(
                res.status == PresolveStatus::UnboundedOrInfeasible
                    || res.status == PresolveStatus::Reduced,
                "{fname}: unexpected status {:?}",
                res.status
            );
        } else {
            assert!(
                res.status == PresolveStatus::Reduced || res.status == PresolveStatus::Solved,
                "{fname}: unexpected status {:?}",
                res.status
            );
            if res.status == PresolveStatus::Solved {
                verify_extended_postsolve(&mip, &res, &[], &tol).unwrap();
            } else if mip.is_pure_lp() {
                let s_orig = solve_lp(&mip.lp, &lp_cfg);
                let s_red = solve_lp(&res.reduced.lp, &lp_cfg);
                assert_eq!(s_orig.status, LpStatus::Optimal, "{fname}");
                assert_eq!(s_red.status, LpStatus::Optimal, "{fname}");
                assert!(
                    (s_orig.obj - s_red.obj).abs() <= 1e-6 * s_orig.obj.abs().max(1.0),
                    "{fname}: LP obj mismatch orig={} red={}",
                    s_orig.obj,
                    s_red.obj
                );
                let check = verify_extended_postsolve(&mip, &res, &s_red.primal, &tol).unwrap();
                assert!(check.obj_diff <= 1e-6 * s_orig.obj.abs().max(1.0));
            }
        }
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_tier1_and_tier2_benchmark_and_lp_relaxation_audit() {
    let dir = bench_root();
    if !dir.exists() {
        return;
    }

    // Tier 1 (all 15) + Tier 2 (all 15) from bench/results/highs_baseline_tier1_tier2.csv
    // Tuple: (instance_name, tier, known_feasible_ref_obj_for_min_or_none)
    let instances: &[(&str, &str, Option<f64>)] = &[
        // Tier 1
        ("f2gap40400", "T1", Some(20772.0)),
        ("gr4x6", "T1", Some(202.35)),
        ("opt1217", "T1", Some(-16.0)),
        ("flugpl", "T1", Some(1201500.0)),
        ("gt2", "T1", Some(21166.0)),
        ("supportcase16", "T1", Some(288.0)),
        ("sp150x300d", "T1", Some(69.0)),
        ("neos-5192052-neckar", "T1", Some(-11670000.0)),
        ("b-ball", "T1", Some(-1.5)),
        ("nexp-50-20-1-1", "T1", Some(29.0)),
        ("khb05250", "T1", Some(106940226.0)),
        ("mod010", "T1", Some(6548.0)),
        ("p200x1188c", "T1", Some(15078.0)),
        ("p0201", "T1", Some(7615.0)),
        ("dcmulti", "T1", Some(188182.0)),
        // Tier 2
        ("gen-ip054", "T2", Some(6840.96564179)),
        ("gen-ip002", "T2", Some(-4783.733392)),
        ("pk1", "T2", Some(11.0)),
        ("markshare_4_0", "T2", Some(1.0)),
        ("mas76", "T2", Some(40005.05399)),
        ("mas74", "T2", Some(11801.18572)),
        ("mik-250-20-75-4", "T2", Some(-52301.0)),
        ("air05", "T2", Some(26374.0)),
        ("eil33-2", "T2", Some(934.007916)),
        ("swath1", "T2", Some(379.07129575)),
        ("beasleyC3", "T2", Some(754.0)),
        ("tr12-30", "T2", Some(130596.0)),
        ("pg5_34", "T2", Some(-14339.35345)),
        ("timtab1", "T2", Some(764772.0)),
        ("gmu-35-40", "T2", Some(-2406733.3688)),
    ];

    let mut lp_cfg = DualSimplexConfig::default();
    lp_cfg.time_limit_s = Some(2.0);
    lp_cfg.max_iterations = 50_000;
    let tol = Tolerances::default();

    let mut sum_orig_rows = 0usize;
    let mut sum_base_rows = 0usize;
    let mut sum_ext_rows = 0usize;
    let mut sum_orig_cols = 0usize;
    let mut sum_base_cols = 0usize;
    let mut sum_ext_cols = 0usize;
    let mut sum_orig_nnz = 0usize;
    let mut sum_base_nnz = 0usize;
    let mut sum_ext_nnz = 0usize;

    let mut sum_equiv = 0usize;
    let mut sum_clq_merged = 0usize;
    let mut sum_clq_lifted = 0usize;
    let mut sum_sparsify = 0usize;
    let mut sum_sparsify_nnz = 0usize;
    let mut sum_implint = 0usize;
    let mut sum_probe_fix = 0usize;
    let mut lp_tightened_count = 0usize;
    let mut tested = 0usize;

    eprintln!(
        "\n{:<22} {:<3} {:>15} {:>15} {:>15} | {:>4} {:>4} {:>4} {:>4} {:>5} | {:>12} -> {:>12} {:>6}",
        "instance",
        "tr",
        "rows(o/b/e)",
        "cols(o/b/e)",
        "nnz(o/b/e)",
        "eqv",
        "clq",
        "spr",
        "imp",
        "prbf",
        "LP_base",
        "LP_ext",
        "ms"
    );

    for &(name, tier, ref_obj_opt) in instances {
        let path = dir.join(format!("{name}.mps.gz"));
        if !path.exists() {
            continue;
        }
        tested += 1;
        let mps = MpsProblem::from_file(&path).unwrap();
        let mip = mps_to_mip(&mps);

        let base = presolve_default(&mip).unwrap();
        let t0 = Instant::now();
        let ext = presolve_extended_default(&mip).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

        // Every Tier 1 + Tier 2 instance is feasible! Zero false infeasibility allowed!
        assert!(
            ext.status == PresolveStatus::Reduced || ext.status == PresolveStatus::Solved,
            "{name}: extended presolve falsely returned {:?}!",
            ext.status
        );

        if ext.status == PresolveStatus::Solved {
            let chk = verify_extended_postsolve(&mip, &ext, &[], &tol)
                .unwrap_or_else(|e| panic!("{name}: Solved postsolve failed: {e}"));
            if let Some(ref_obj) = ref_obj_opt {
                assert!(
                    (chk.orig_feas.obj - ref_obj).abs() <= 1e-4 * ref_obj.abs().max(1.0),
                    "{name}: Solved obj {} != ref {}",
                    chk.orig_feas.obj,
                    ref_obj
                );
            }
        }

        sum_orig_rows += mip.n_rows();
        sum_base_rows += base.reduced.n_rows();
        sum_ext_rows += ext.reduced.n_rows();
        sum_orig_cols += mip.n_cols();
        sum_base_cols += base.reduced.n_cols();
        sum_ext_cols += ext.reduced.n_cols();
        sum_orig_nnz += mip.nnz();
        sum_base_nnz += base.reduced.nnz();
        sum_ext_nnz += ext.reduced.nnz();

        sum_equiv += ext.stats.equiv_vars_aggregated;
        sum_clq_merged += ext.stats.cliques_merged;
        sum_clq_lifted += ext.stats.clique_single_rows_lifted;
        sum_sparsify += ext.stats.sparsify_ops;
        sum_sparsify_nnz += ext.stats.sparsify_nnz_removed;
        sum_implint += ext.stats.impl_int_detected;
        sum_probe_fix += ext.stats.probing_fixed_vars;

        // Audit LP relaxation bound on Tier 1 + smaller Tier 2 instances (<= 5000 cols).
        let (lp_base_str, lp_ext_str) = if ext.reduced.n_cols() <= 5_000 {
            let b_val = if base.status == PresolveStatus::Solved {
                Some(base.reduced.lp.obj_offset)
            } else {
                let s = solve_lp(&base.reduced.lp, &lp_cfg);
                if s.status == LpStatus::Optimal {
                    Some(s.obj)
                } else {
                    None
                }
            };
            let e_val = if ext.status == PresolveStatus::Solved {
                Some(ext.reduced.lp.obj_offset)
            } else {
                let s = solve_lp(&ext.reduced.lp, &lp_cfg);
                if s.status == LpStatus::Optimal {
                    Some(s.obj)
                } else {
                    None
                }
            };

            if let (Some(bv), Some(ev)) = (b_val, e_val) {
                // Verify LP relaxation NEVER regressed (weakened) and NEVER cut off known MIP optimum!
                let scale = bv.abs().max(ev.abs()).max(1.0);
                match mip.lp.sense {
                    Sense::Min => {
                        assert!(
                            ev >= bv - 1e-4 * scale,
                            "{name}: LP bound regressed! base={bv} ext={ev}"
                        );
                        if ev > bv + 1e-5 * scale {
                            lp_tightened_count += 1;
                        }
                        if let Some(ref_obj) = ref_obj_opt {
                            assert!(
                                ev <= ref_obj + 1e-3 * ref_obj.abs().max(1.0),
                                "{name}: LP relaxation {ev} exceeded known optimal MIP obj {ref_obj}!"
                            );
                        }
                    }
                    Sense::Max => {
                        assert!(
                            ev <= bv + 1e-4 * scale,
                            "{name}: LP bound regressed! base={bv} ext={ev}"
                        );
                        if ev < bv - 1e-5 * scale {
                            lp_tightened_count += 1;
                        }
                        if let Some(ref_obj) = ref_obj_opt {
                            assert!(
                                ev >= ref_obj - 1e-3 * ref_obj.abs().max(1.0),
                                "{name}: LP relaxation {ev} cut off known optimal MIP obj {ref_obj}!"
                            );
                        }
                    }
                }
                (format!("{bv:.2}"), format!("{ev:.2}"))
            } else {
                ("-".into(), "-".into())
            }
        } else {
            ("skip".into(), "skip".into())
        };

        eprintln!(
            "{:<22} {:<3} {:>5}/{:>4}/{:<4} {:>5}/{:>4}/{:<4} {:>6}/{:>5}/{:<5} | {:>4} {:>4} {:>4} {:>4} {:>5} | {:>12} -> {:>12} {:>6.1}",
            name,
            tier,
            mip.n_rows(),
            base.reduced.n_rows(),
            ext.reduced.n_rows(),
            mip.n_cols(),
            base.reduced.n_cols(),
            ext.reduced.n_cols(),
            mip.nnz(),
            base.reduced.nnz(),
            ext.reduced.nnz(),
            ext.stats.equiv_vars_aggregated,
            ext.stats.cliques_merged + ext.stats.clique_single_rows_lifted,
            ext.stats.sparsify_ops,
            ext.stats.impl_int_detected,
            ext.stats.probing_fixed_vars,
            lp_base_str,
            lp_ext_str,
            elapsed_ms,
        );
    }

    assert!(tested >= 25, "expected at least 25 MIPLIB instances, got {tested}");
    let row_red_base = 100.0 * (1.0 - sum_base_rows as f64 / sum_orig_rows as f64);
    let row_red_ext = 100.0 * (1.0 - sum_ext_rows as f64 / sum_orig_rows as f64);
    let col_red_base = 100.0 * (1.0 - sum_base_cols as f64 / sum_orig_cols as f64);
    let col_red_ext = 100.0 * (1.0 - sum_ext_cols as f64 / sum_orig_cols as f64);
    let nnz_red_base = 100.0 * (1.0 - sum_base_nnz as f64 / sum_orig_nnz as f64);
    let nnz_red_ext = 100.0 * (1.0 - sum_ext_nnz as f64 / sum_orig_nnz as f64);

    eprintln!(
        "\n[MIPLIB Summary ({tested} T1+T2 instances)]"
    );
    eprintln!(
        "  Rows: orig={sum_orig_rows} -> base={sum_base_rows} (-{row_red_base:.2}%) -> ext={sum_ext_rows} (-{row_red_ext:.2}%)"
    );
    eprintln!(
        "  Cols: orig={sum_orig_cols} -> base={sum_base_cols} (-{col_red_base:.2}%) -> ext={sum_ext_cols} (-{col_red_ext:.2}%)"
    );
    eprintln!(
        "  NNZ : orig={sum_orig_nnz} -> base={sum_base_nnz} (-{nnz_red_base:.2}%) -> ext={sum_ext_nnz} (-{nnz_red_ext:.2}%)"
    );
    eprintln!(
        "  Passes: equiv_agg={sum_equiv} clq_merged={sum_clq_merged} clq_lifted={sum_clq_lifted} \
         sparsify_ops={sum_sparsify} (nnz_rm={sum_sparsify_nnz}) impl_int={sum_implint} \
         probing_fixed={sum_probe_fix} lp_tightened={lp_tightened_count}"
    );
}

#[test]
fn adversarial_equiv_agg_catastrophic_1e16_cancellation_and_tight_bound() {
    // Trap 1: 1e16*x0 + 1.0*x1 - 1e16*x2 <= 0 with x0 == x1 == x2 -> true row is 1.0*x0 <= 0!
    // Naive floating-point summation ((1e16 + 1.0) - 1e16) swallows 1.0 to 0.0!
    // Neumaier compensated accumulation preserves 1.0*x0 <= 0 exactly!
    let lp = LpProblem {
        name: "equiv_1e16".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 0.0, 0.0],
        lower: vec![0.0, 0.0, 0.0],
        upper: vec![1.0, 1.0, 1.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![0.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            3,
            &[
                Triplet::new(0, 0, 1e16),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, -1e16),
            ],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 3]).unwrap();
    let eqs = vec![
        nm_probing::BinaryEquivalence {
            col: 1,
            target: 0,
            negated: false,
        },
        nm_probing::BinaryEquivalence {
            col: 2,
            target: 0,
            negated: false,
        },
    ];
    let res = crate::aggregate_equivalences(&mip, &eqs, &crate::EquivAggConfig::default()).unwrap();
    assert!(!res.infeasible);
    assert_eq!(res.reduced.n_rows(), 1, "1.0*x0 <= 0 must NOT be dropped as empty!");
    let tol = Tolerances::default();
    assert!(verify_mip_feasible(&res.reduced, &[1.0], &tol).is_err());
    assert!(verify_mip_feasible(&res.reduced, &[0.0], &tol).is_ok());

    // Trap 2: Integer var with lower = 5e-7 (> FEAS_TOL = 1e-7, inside INT_TOL = 1e-6).
    // x = 0 violates lower bound by 5e-7 > FEAS_TOL -> must be rounded UP to 1.0, never 0.0!
    let lp2 = LpProblem {
        name: "equiv_tight_lb".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![5e-7, 0.0],
        upper: vec![1.0, 1.0],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc: CscMatrix::zeros(0, 2),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(lp2, vec![VarType::Integer, VarType::Binary]).unwrap();
    let eq2 = vec![nm_probing::BinaryEquivalence {
        col: 1,
        target: 0,
        negated: false,
    }];
    let res2 =
        crate::aggregate_equivalences(&mip2, &eq2, &crate::EquivAggConfig::default()).unwrap();
    assert!(!res2.infeasible);
    assert_eq!(res2.reduced.lp.lower[0], 1.0);
    assert_eq!(res2.reduced.lp.upper[0], 1.0);
}

#[test]
fn adversarial_clique_merge_rejects_tiny_unbounded_term() {
    // Row 0: x0 + x1 + 1e-13 * u <= 1  (u unbounded continuous -> u = -1e20 makes x0=x1=1 feasible!)
    // Row 1: x1 + x2 <= 1
    // Row 2: x0 + x2 <= 1
    // Clique merge MUST NOT treat Row 0 as a pure set-packing row `x0 + x1 <= 1`!
    let lp = LpProblem {
        name: "clq_tiny_unb".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0, 1.0, 0.0],
        lower: vec![0.0, 0.0, 0.0, f64::NEG_INFINITY],
        upper: vec![1.0, 1.0, 1.0, f64::INFINITY],
        row_sense: vec![RowSense::Le; 3],
        rhs: vec![1.0; 3],
        range_val: vec![0.0; 3],
        csc: CscMatrix::from_triplets(
            3,
            4,
            &[
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 3, 1e-13),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 2, 1.0),
                Triplet::new(2, 0, 1.0),
                Triplet::new(2, 2, 1.0),
            ],
        )
        .unwrap(),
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
            VarType::Continuous,
        ],
    )
    .unwrap();
    let res = crate::merge_cliques(&mip, &crate::CliqueMergeConfig::default()).unwrap();
    assert!(!res.infeasible);
    // Point (x0=1, x1=1, x2=0, u=-1e14) MUST remain feasible!
    let pt = [1.0, 1.0, 0.0, -1e14];
    assert!(verify_mip_feasible(&mip, &pt, &Tolerances::default()).is_ok());
    assert!(verify_mip_feasible(&res.reduced, &pt, &Tolerances::default()).is_ok());
}

#[test]
fn adversarial_implint_rejects_near_fixed_huge_coeff_and_tiny_unbounded_term() {
    // Trap 1: x_f in [0, 1e-12] continuous with coeff 1e12: 1e12*x_f + x0 - s == 0
    //   s = x0 + 1e12*x_f can be 0.5 (NON-INTEGER!) -> s MUST NOT be marked impl_int!
    // Trap 2: u unbounded continuous with coeff 1e-13: 1e-13*u + x0 - t == 0
    //   t = x0 + 1e-13*u can be 0.5 (NON-INTEGER!) -> t MUST NOT be marked impl_int!
    let lp = LpProblem {
        name: "implint_traps".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 5],
        lower: vec![0.0, 0.0, f64::NEG_INFINITY, -10.0, -10.0],
        upper: vec![1.0, 1e-12, f64::INFINITY, 10.0, 10.0],
        row_sense: vec![RowSense::Eq, RowSense::Eq],
        rhs: vec![0.0, 0.0],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(
            2,
            5,
            &[
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1e12),
                Triplet::new(0, 3, -1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 2, 1e-13),
                Triplet::new(1, 4, -1.0),
            ],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let res = crate::detect_impl_int(&mip, &crate::ImplIntConfig::default());
    assert_eq!(res.stats.detected, 0);
    assert!(!res.impl_int[3]);
    assert!(!res.impl_int[4]);
}

#[test]
fn adversarial_sparsify_never_drops_nonzero_residual_on_unbounded_var() {
    // r0 (Eq): x0 + x1 + u == 0
    // r1 (Le): x0 + x1 + (1.0 + 5e-15)*u + x2 <= 0
    // With u = -1e16, x0=x1=0, x2=10:
    //   r0: -1e16 + 1e16? Set x0=0, x1=0, u unbounded:
    //   Better: r0: x0 + u - v == 0 (u, v unbounded -> u = v = 1e16, x0 = 0!)
    //   r1: x0 + (1.0 + 5e-15)*u - v + x2 <= 0
    //   At (x0=0, u=1e16, v=1e16, x2=-60): r0 = 0, r1 = 50 - 60 = -10 <= 0 (feasible!).
    //   At (x0=0, u=1e16, v=1e16, x2=0): r0 = 0, r1 = +50 > 0 (INFEASIBLE!).
    //   If sparsify wrongly drops `5e-15 * u`, r1 becomes `x2 <= 0` which falsely accepts x2=0!
    let lp = LpProblem {
        name: "sparsify_unb_resid".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![0.0, f64::NEG_INFINITY, f64::NEG_INFINITY, -100.0],
        upper: vec![1.0, f64::INFINITY, f64::INFINITY, 100.0],
        row_sense: vec![RowSense::Eq, RowSense::Le],
        rhs: vec![0.0, 0.0],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(
            2,
            4,
            &[
                Triplet::new(0, 0, 1.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(0, 2, -1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, 1.0 + 5e-15),
                Triplet::new(1, 2, -1.0),
                Triplet::new(1, 3, 1.0),
            ],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let res = crate::sparsify(&mip, &crate::SparsifyConfig::default()).unwrap();
    assert!(!res.infeasible);
    let tol = Tolerances::default();
    let p_infeas = [0.0, 1e16, 1e16, 0.0];
    assert!(verify_mip_feasible(&mip, &p_infeas, &tol).is_err());
    assert!(
        verify_mip_feasible(&res.reduced, &p_infeas, &tol).is_err(),
        "sparsify dropped nonzero residual on unbounded variable!"
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_swath1_impl_int_detection_on_raw_model() {
    let path = bench_root().join("swath1.mps.gz");
    if !path.exists() {
        return;
    }
    let mps = MpsProblem::from_file(&path).unwrap();
    let mip = mps_to_mip(&mps);
    let res = crate::detect_impl_int(&mip, &crate::ImplIntConfig::default());
    assert!(!res.infeasible);
    assert!(
        res.stats.detected >= 200,
        "expected >= 200 implicit integers on raw swath1, got {}",
        res.stats.detected
    );
}

#[test]
fn regression_equiv_agg_objective_and_offset_1e16_cancellation() {
    // Repro 1a: x0 = x1 = x2 binary, obj = [1e16, 1.0, -1e16] -> new_obj[0] must be 1.0!
    let lp1 = LpProblem {
        name: "equiv_obj_1e16".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1e16, 1.0, -1e16],
        lower: vec![0.0; 3],
        upper: vec![1.0; 3],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc: CscMatrix::zeros(0, 3),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip1 = MipProblem::new(lp1, vec![VarType::Binary; 3]).unwrap();
    let eqs1 = vec![
        nm_probing::BinaryEquivalence {
            col: 1,
            target: 0,
            negated: false,
        },
        nm_probing::BinaryEquivalence {
            col: 2,
            target: 0,
            negated: false,
        },
    ];
    let r1 = crate::aggregate_equivalences(&mip1, &eqs1, &crate::EquivAggConfig::default()).unwrap();
    assert!(!r1.infeasible);
    assert_eq!(r1.reduced.n_cols(), 1);
    assert!(
        (r1.reduced.lp.obj[0] - 1.0).abs() < 1e-12,
        "expected new_obj[0] == 1.0, got {}",
        r1.reduced.lp.obj[0]
    );

    // Repro 1b: x1 = 1-x0, x2 = 1-x0, x3 = 1-x0, obj = [0, 1e16, 1.0, -1e16]
    // -> obj_offset must be 1.0 and new_obj[0] must be -1.0!
    let lp2 = LpProblem {
        name: "equiv_offset_1e16".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0, 1e16, 1.0, -1e16],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc: CscMatrix::zeros(0, 4),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(lp2, vec![VarType::Binary; 4]).unwrap();
    let eqs2 = vec![
        nm_probing::BinaryEquivalence {
            col: 1,
            target: 0,
            negated: true,
        },
        nm_probing::BinaryEquivalence {
            col: 2,
            target: 0,
            negated: true,
        },
        nm_probing::BinaryEquivalence {
            col: 3,
            target: 0,
            negated: true,
        },
    ];
    let r2 = crate::aggregate_equivalences(&mip2, &eqs2, &crate::EquivAggConfig::default()).unwrap();
    assert!(!r2.infeasible);
    assert_eq!(r2.reduced.n_cols(), 1);
    assert!(
        (r2.reduced.lp.obj_offset - 1.0).abs() < 1e-12,
        "expected obj_offset == 1.0, got {}",
        r2.reduced.lp.obj_offset
    );
    assert!(
        (r2.reduced.lp.obj[0] - (-1.0)).abs() < 1e-12,
        "expected new_obj[0] == -1.0, got {}",
        r2.reduced.lp.obj[0]
    );
}

#[test]
fn regression_sparsify_inexact_one_third_on_unbounded_vars() {
    // Repro #2: r0 (Eq): 3*x0 + 3*x1 + 2*u - 3*v == 0
    //           r1 (Le): 1*x0 + 1*x1 + (2/3)*u - 1*v + x2 <= 0
    // Point (x0=0, x1=0, x2=1, u=3e17, v=2e17) is feasible in original!
    let lp = LpProblem {
        name: "sparsify_one_third".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![0.0, 0.0, 1.0, 0.0, 0.0],
        lower: vec![0.0, 0.0, 0.0, 0.0, 0.0],
        upper: vec![1.0, 1.0, 1.0, f64::INFINITY, f64::INFINITY],
        row_sense: vec![RowSense::Eq, RowSense::Le],
        rhs: vec![0.0, 0.0],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(
            2,
            5,
            &[
                Triplet::new(0, 0, 3.0),
                Triplet::new(0, 1, 3.0),
                Triplet::new(0, 3, 2.0),
                Triplet::new(0, 4, -3.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, 1.0),
                Triplet::new(1, 2, 1.0),
                Triplet::new(1, 3, 2.0_f64 / 3.0),
                Triplet::new(1, 4, -1.0),
            ],
        )
        .unwrap(),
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
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let res = crate::sparsify(&mip, &crate::SparsifyConfig::default()).unwrap();
    assert!(!res.infeasible);
    let tol = Tolerances::default();
    let pt = [0.0, 0.0, 1.0, 3e17, 2e17];
    assert!(verify_mip_feasible(&mip, &pt, &tol).is_ok());
    assert!(
        verify_mip_feasible(&res.reduced, &pt, &tol).is_ok(),
        "sparsify cut off feasible point (0,0,1,3e17,2e17)!"
    );
}

#[test]
fn regression_implint_adj_rhs_1e16_cancellation_and_approx_unit_unbounded() {
    // Repro #3: 0.5*f2 + 1e16*f1 + 1.0*x0 + 1.0*s == 1e16 with f2=f1=1, s in [-0.8, -0.2]
    // Feasible point (1, 1, 0, -0.5) MUST NOT be declared infeasible!
    let lp1 = LpProblem {
        name: "implint_rhs_1e16".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0; 4],
        lower: vec![1.0, 1.0, 0.0, -0.8],
        upper: vec![1.0, 1.0, 1.0, -0.2],
        row_sense: vec![RowSense::Eq],
        rhs: vec![1e16],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            4,
            &[
                Triplet::new(0, 0, 0.5),
                Triplet::new(0, 1, 1e16),
                Triplet::new(0, 2, 1.0),
                Triplet::new(0, 3, 1.0),
            ],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mut mip1 = MipProblem::new(
        lp1,
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let r1 = crate::apply_impl_int(&mut mip1, &crate::ImplIntConfig::default());
    assert!(!r1.infeasible, "feasible MIP falsely declared infeasible!");
    assert!(!r1.impl_int[3], "s = -0.5 must NOT be marked impl_int!");

    // Repro #4: (1.0 + 1e-11)*s + 1.0*x0 == 0 with x0 unbounded integer [0, +inf)
    // At x0 = 5e10, s = -49999999999.5 (non-integer!) -> s MUST NOT be marked impl_int!
    let lp2 = LpProblem {
        name: "implint_approx_unit".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0, 0.0],
        lower: vec![0.0, f64::NEG_INFINITY],
        upper: vec![f64::INFINITY, f64::INFINITY],
        row_sense: vec![RowSense::Eq],
        rhs: vec![0.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0 + 1e-11)],
        )
        .unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(lp2, vec![VarType::Integer, VarType::Continuous]).unwrap();
    let r2 = crate::detect_impl_int(&mip2, &crate::ImplIntConfig::default());
    assert!(
        !r2.impl_int[1],
        "approx-unit (1+1e-11) with unbounded integer must NOT mark s as impl_int!"
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn wave4b_presolve_five_target_miplib_audit() {
    let targets = ["sp150x300d", "dcmulti", "beasleyC3", "neos859080", "p200x1188c"];
    let lp_cfg = DualSimplexConfig::default();
    let tol = Tolerances::default();

    for name in targets {
        let path = bench_root().join(format!("{name}.mps.gz"));
        if !path.exists() {
            continue;
        }
        let mps = MpsProblem::from_file(&path).unwrap();
        let mip = mps_to_mip(&mps);

        let t0 = Instant::now();
        let base = presolve_default(&mip).unwrap();
        let base_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let lp_base = solve_lp(&base.reduced.lp, &lp_cfg);
        assert_eq!(lp_base.status, LpStatus::Optimal, "{name} base LP failed");
        // Verify LP relaxation solution uncrushes with exact objective and linear feasibility!
        let orig_x_base = base.undo.uncrush_primal(&lp_base.primal).unwrap();
        let orig_obj_base = mip.lp.eval_obj(&orig_x_base);
        assert!(
            (orig_obj_base - lp_base.obj).abs() <= 1e-6 * (1.0 + orig_obj_base.abs()),
            "{name} base LP postsolve obj mismatch: orig={orig_obj_base} red={}",
            lp_base.obj
        );

        let t1 = Instant::now();
        let ext = presolve_extended_default(&mip).unwrap();
        let ext_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let lp_ext = solve_lp(&ext.reduced.lp, &lp_cfg);
        assert_eq!(lp_ext.status, LpStatus::Optimal, "{name} ext LP failed");
        let orig_x_ext = ext.undo.uncrush_primal(&lp_ext.primal).unwrap();
        let orig_obj_ext = mip.lp.eval_obj(&orig_x_ext);
        assert!(
            (orig_obj_ext - lp_ext.obj).abs() <= 1e-6 * (1.0 + orig_obj_ext.abs()),
            "{name} ext LP postsolve obj mismatch: orig={orig_obj_ext} red={}",
            lp_ext.obj
        );

        // Check max linear row & bound violation on uncrushed LP solution!
        let acts = mip.lp.eval_row_activities(&orig_x_ext);
        let mut max_rv = 0.0f64;
        for (i, &act) in acts.iter().enumerate() {
            let (lo, hi) = mip.lp.row_bounds(i);
            let v = (if lo.is_finite() { (lo - act).max(0.0) } else { 0.0 })
                .max(if hi.is_finite() { (act - hi).max(0.0) } else { 0.0 });
            if v > max_rv {
                max_rv = v;
            }
        }
        let mut max_bv = 0.0f64;
        for j in 0..mip.n_cols() {
            let xj = orig_x_ext[j];
            let lo = mip.lp.lower[j];
            let hi = mip.lp.upper[j];
            let v = (if lo.is_finite() { (lo - xj).max(0.0) } else { 0.0 })
                .max(if hi.is_finite() { (xj - hi).max(0.0) } else { 0.0 });
            if v > max_bv {
                max_bv = v;
            }
        }
        assert!(
            max_rv <= 1e-4 && max_bv <= 1e-5,
            "{name} uncrushed LP viol: row={max_rv:.3e} bnd={max_bv:.3e} (tol={:.1e})",
            tol.feas
        );

        eprintln!(
            "[W4B {name:11}] orig={}x{}({}) | base={}x{}({}) LP={:.4} ({:.1}ms, dbl={}, ifs={}, vub={}, die={}, bnd={}, cff={}) | ext={}x{}({}) LP={:.4} ({:.1}ms, spr={}, prbf={}) | maxRV={:.2e} maxBV={:.2e}",
            mip.n_rows(), mip.n_cols(), mip.nnz(),
            base.reduced.n_rows(), base.reduced.n_cols(), base.reduced.nnz(), lp_base.obj, base_ms,
            base.stats.doubleton_eqs_eliminated,
            base.stats.implied_free_substs,
            base.stats.vub_singletons_merged,
            base.stats.dual_implied_eqs,
            base.stats.bounds_tightened,
            base.stats.coeffs_tightened,
            ext.reduced.n_rows(), ext.reduced.n_cols(), ext.reduced.nnz(), lp_ext.obj, ext_ms,
            ext.stats.sparsify_ops, ext.stats.probing_fixed_vars,
            max_rv, max_bv
        );

        match name {
            "sp150x300d" => {
                assert!(ext.reduced.n_rows() <= 280 && ext.reduced.n_cols() <= 430);
                assert!(lp_ext.obj >= 34.13);
            }
            "dcmulti" => {
                assert!(ext.reduced.n_rows() <= 230 && ext.reduced.n_cols() <= 505);
                assert!(lp_ext.obj >= 184_400.0);
            }
            "beasleyC3" => {
                assert!(base.reduced.n_rows() <= 1153 && base.reduced.n_cols() <= 1704);
                assert!(lp_base.obj >= 237.98);
            }
            "neos859080" => {
                assert_eq!(base.reduced.n_rows(), 120);
                assert_eq!(base.reduced.n_cols(), 120);
                assert!(ext.reduced.nnz() <= 1000);
            }
            "p200x1188c" => {
                assert!(lp_ext.obj >= 5678.60);
            }
            _ => {}
        }
    }
}
