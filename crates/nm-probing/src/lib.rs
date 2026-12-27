//! Logical probing, clique table, literal implication graph, and matrix scaling
//! for `native-milp`.
//!
//! Zero external crate dependencies (`nm-core` and `std` only).
//!
//! Modules:
//! - [`implication`]: Binary literal representation (`2 * n_bin` literals), `ImplicationGraph`,
//!   variable bound implications, transitive closure, and Tarjan SCC equivalence detection.
//! - [`clique`]: Compact CSR `CliqueTable` with inverted literal-to-cliques index, set-packing /
//!   set-partitioning / complemented / knapsack row clique extraction, greedy maximal clique
//!   lifting, and `nm_core::Cut` (`CutKind::Clique`) export for Pod C and Pod E.
//! - [`probing`]: Budgeted binary variable probing (`ProbeEngine`, `probe_problem`) with
//!   zero-allocation bit-exact rollback trail deducing fixings, infeasibility, common bound
//!   tightenings, binary equivalences, conflict pairs, and lifted VUB/VLB bounds.
//! - [`scaling`]: Ruiz L-infinity equilibration, Geometric Mean scaling, combined
//!   Ruiz-Geometric scaling, and bit-lossless IEEE 754 power-of-2 scaling with exact primal,
//!   dual, reduced-cost, objective, and cut unscaling.

pub mod clique;
pub mod implication;
pub mod probing;
pub mod scaling;

pub use clique::{CliqueConfig, CliqueExtractStats, CliqueTable};
pub use implication::{
    BinaryEquivalence, BinaryMap, BoundImplication, BoundType, ClosureResult, CsrImplicationGraph,
    ImplicationGraph, Literal,
};
pub use probing::{
    probe_problem, BoundTightening, LiftedVarBound, ProbeEngine, ProbingConfig, ProbingResult,
    ProbingStats, ProbingStatus,
};
pub use scaling::{
    is_exact_pow2, pow2_f64, round_pow2, MatrixStats, ScalingConfig, ScalingFactors, ScalingMethod,
    ScalingReport,
};

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{
        CscMatrix, Cut, CutKind, LpProblem, LpSolution, LpStatus, MipProblem, MipSolution,
        MipStatus, RowSense, Sense, Triplet, VarType, Xoshiro256PlusPlus,
    };

    fn is_mip_feasible(mip: &MipProblem, x: &[f64], tol: f64) -> bool {
        for j in 0..mip.n_cols() {
            if x[j] < mip.lp.lower[j] - tol || x[j] > mip.lp.upper[j] + tol {
                return false;
            }
            if mip.var_types[j].is_integral() && (x[j] - x[j].round()).abs() > tol {
                return false;
            }
        }
        let acts = mip.lp.eval_row_activities(x);
        for (i, &act) in acts.iter().enumerate() {
            let (lo, hi) = mip.lp.row_bounds(i);
            if act < lo - tol || act > hi + tol {
                return false;
            }
        }
        true
    }

    fn enumerate_all_feasible_integer_points(mip: &MipProblem) -> Vec<Vec<f64>> {
        let n = mip.n_cols();
        let mut ranges: Vec<(i64, i64)> = Vec::with_capacity(n);
        for j in 0..n {
            let lo = mip.lp.lower[j].ceil() as i64;
            let hi = mip.lp.upper[j].floor() as i64;
            if lo > hi {
                return Vec::new();
            }
            ranges.push((lo, hi));
        }
        let mut cur = vec![0.0; n];
        let mut out = Vec::new();

        fn dfs(
            idx: usize,
            ranges: &[(i64, i64)],
            mip: &MipProblem,
            cur: &mut [f64],
            out: &mut Vec<Vec<f64>>,
        ) {
            if idx == ranges.len() {
                if is_mip_feasible(mip, cur, 1e-7) {
                    out.push(cur.to_vec());
                }
                return;
            }
            let (lo, hi) = ranges[idx];
            for v in lo..=hi {
                cur[idx] = v as f64;
                dfs(idx + 1, ranges, mip, cur, out);
            }
        }

        dfs(0, &ranges, mip, &mut cur, &mut out);
        out
    }

    #[test]
    fn adversarial_bruteforce_soundness_over_150_random_mips() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226);
        let mut total_feasible_instances = 0usize;
        let mut total_infeasible_detected = 0usize;
        let mut total_fixings = 0usize;
        let mut total_tightenings = 0usize;
        let mut total_cliques = 0usize;
        let mut total_equivalences = 0usize;
        let mut total_vubs = 0usize;

        for inst in 0..150 {
            let n_bin = rng.gen_range_usize(3, 6);
            let n_gen = rng.gen_range_usize(1, 3);
            let n_cols = n_bin + n_gen;
            let n_rows = rng.gen_range_usize(3, 8);

            let mut var_types = Vec::with_capacity(n_cols);
            let mut lower = Vec::with_capacity(n_cols);
            let mut upper = Vec::with_capacity(n_cols);
            for j in 0..n_cols {
                if j < n_bin {
                    // Mix explicit Binary and [0, 1] Integer (implied binary).
                    if rng.next_usize(3) == 0 {
                        var_types.push(VarType::Integer);
                    } else {
                        var_types.push(VarType::Binary);
                    }
                    lower.push(0.0);
                    upper.push(1.0);
                } else {
                    var_types.push(VarType::Integer);
                    let lo = (rng.next_usize(5) as i64 - 2) as f64; // -2..=2
                    let hi = lo + rng.gen_range_usize(1, 4) as f64;
                    lower.push(lo);
                    upper.push(hi);
                }
            }

            let mut triplets = Vec::new();
            let mut row_sense = Vec::with_capacity(n_rows);
            let mut rhs = Vec::with_capacity(n_rows);
            let mut range_val = Vec::with_capacity(n_rows);

            for r in 0..n_rows {
                let nnz_row = rng.gen_range_usize(1, n_cols + 1);
                let mut cols: Vec<usize> = (0..n_cols).collect();
                rng.shuffle(&mut cols);
                cols.truncate(nnz_row);

                let mut min_a = 0.0;
                let mut max_a = 0.0;
                for &c in &cols {
                    let raw = (rng.next_usize(9) as i64 - 4) as f64; // -4..=4
                    let coeff = if raw == 0.0 { 1.0 } else { raw };
                    triplets.push(Triplet::new(r as u32, c as u32, coeff));
                    if coeff > 0.0 {
                        min_a += coeff * lower[c];
                        max_a += coeff * upper[c];
                    } else {
                        min_a += coeff * upper[c];
                        max_a += coeff * lower[c];
                    }
                }
                let span = (max_a - min_a).max(1.0);
                let s_pick = rng.next_usize(4);
                match s_pick {
                    0 => {
                        row_sense.push(RowSense::Le);
                        let b = (min_a + rng.gen_range_f64(0.15, 0.85) * span).round();
                        rhs.push(b);
                        range_val.push(0.0);
                    }
                    1 => {
                        row_sense.push(RowSense::Ge);
                        let b = (min_a + rng.gen_range_f64(0.15, 0.85) * span).round();
                        rhs.push(b);
                        range_val.push(0.0);
                    }
                    2 => {
                        row_sense.push(RowSense::Eq);
                        let b = (min_a + rng.gen_range_f64(0.25, 0.75) * span).round();
                        rhs.push(b);
                        range_val.push(0.0);
                    }
                    _ => {
                        row_sense.push(RowSense::Range);
                        let lo = (min_a + rng.gen_range_f64(0.1, 0.5) * span).round();
                        let width = rng.gen_range_usize(1, 5) as f64;
                        // Test both positive and negative range_val conventions!
                        if rng.next_usize(2) == 0 {
                            rhs.push(lo);
                            range_val.push(width);
                        } else {
                            rhs.push(lo + width);
                            range_val.push(-width);
                        }
                    }
                }
            }

            let obj: Vec<f64> = (0..n_cols)
                .map(|_| rng.gen_range_f64(-10.0, 10.0))
                .collect();
            let lp = LpProblem {
                name: format!("rand_mip_{inst}"),
                sense: if inst % 2 == 0 { Sense::Min } else { Sense::Max },
                obj_offset: rng.gen_range_f64(-5.0, 5.0),
                obj,
                lower,
                upper,
                row_sense,
                rhs,
                range_val,
                csc: CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap(),
                csr: None,
                col_names: Vec::new(),
                row_names: Vec::new(),
            };
            let mip = MipProblem::new(lp, var_types).unwrap();
            let feas_points = enumerate_all_feasible_integer_points(&mip);

            let res = probe_problem(&mip, &ProbingConfig::default());

            if feas_points.is_empty() {
                if res.status == ProbingStatus::Infeasible {
                    total_infeasible_detected += 1;
                }
                continue;
            }

            total_feasible_instances += 1;
            assert_eq!(
                res.status,
                ProbingStatus::Ok,
                "instance {inst}: probing falsely declared feasible MIP infeasible! feas_count={}",
                feas_points.len()
            );

            total_fixings += res.stats.fixed_vars;
            total_tightenings += res.stats.bound_tightenings;
            total_cliques += res.clique_table.n_cliques();
            total_equivalences += res.equivalences.len();
            total_vubs += res.lifted_bounds.len();

            // EVERY feasible point MUST satisfy EVERY deduction from probing!
            for x in &feas_points {
                for j in 0..n_cols {
                    assert!(
                        x[j] >= res.lower[j] - 1e-6 && x[j] <= res.upper[j] + 1e-6,
                        "instance {inst}: probing bound [{}, {}] cut off feasible x[{j}]={}!",
                        res.lower[j],
                        res.upper[j],
                        x[j]
                    );
                }

                // Every clique in CliqueTable must be valid.
                for cid in 0..res.clique_table.n_cliques() {
                    let cut = res.clique_table.clique_to_cut(cid);
                    assert!(
                        cut.violation(x) <= 1e-6,
                        "instance {inst}: invalid clique {cid} cut {:?} violated by {:?} (viol={})",
                        cut,
                        x,
                        cut.violation(x)
                    );
                }

                // Every binary implication u => v must hold.
                let map = res.impl_graph.binary_map();
                for u_raw in 0..res.impl_graph.n_literals() {
                    let u = Literal::from_raw(u_raw as u32);
                    let (uc, uv) = map.lit_to_col_val(u);
                    let u_holds = (x[uc as usize] - f64::from(u8::from(uv))).abs() < 1e-6;
                    if u_holds {
                        for &v in res.impl_graph.implied_by(u) {
                            let (vc, vv) = map.lit_to_col_val(v);
                            let v_holds = (x[vc as usize] - f64::from(u8::from(vv))).abs() < 1e-6;
                            assert!(
                                v_holds,
                                "instance {inst}: invalid implication x[{uc}]={uv} => x[{vc}]={vv} on x={x:?}"
                            );
                        }
                        for &bimp in res.impl_graph.bound_implications(u) {
                            match bimp.bound_type {
                                BoundType::Lower => assert!(
                                    x[bimp.col as usize] >= bimp.value - 1e-5,
                                    "instance {inst}: invalid VLB imp {:?} on x={x:?}",
                                    bimp
                                ),
                                BoundType::Upper => assert!(
                                    x[bimp.col as usize] <= bimp.value + 1e-5,
                                    "instance {inst}: invalid VUB imp {:?} on x={x:?}",
                                    bimp
                                ),
                            }
                        }
                    }
                }

                // Every binary equivalence must hold.
                for eq in &res.equivalences {
                    let lhs = x[eq.col as usize];
                    let expected = if eq.negated {
                        1.0 - x[eq.target as usize]
                    } else {
                        x[eq.target as usize]
                    };
                    assert!(
                        (lhs - expected).abs() <= 1e-6,
                        "instance {inst}: invalid equivalence {:?} on x={x:?}",
                        eq
                    );
                }

                // Every lifted VUB/VLB cut must hold.
                for lb in &res.lifted_bounds {
                    let cut = lb.to_cut();
                    assert!(
                        cut.violation(x) <= 1e-5,
                        "instance {inst}: invalid lifted bound {:?} violated on x={x:?}",
                        lb
                    );
                }
            }
        }

        // Ensure the stress suite actually exercised all deduction types!
        assert!(total_feasible_instances >= 30);
        assert!(total_infeasible_detected >= 5);
        assert!(total_fixings > 0);
        assert!(total_tightenings > 0);
        assert!(total_cliques > 0);
        assert!(total_equivalences > 0 || total_vubs > 0);
    }

    #[test]
    fn probing_discovers_conflicts_and_lifts_into_stronger_clique() {
        // 3 binaries x0, x1, x2 plus helper binaries y0, y1, y2, y3, y4, y5.
        // No single row directly has x0+x1<=1, x0+x2<=1, or x1+x2<=1!
        // Instead, hidden 2-step chains force each pair to conflict:
        // Pair (x0, x1): x0 + y0 <= 1, x1 + y1 <= 1, y0 + y1 >= 1 (if x0=1 and x1=1 -> y0=0, y1=0 -> violates y0+y1>=1!)
        // Wait: when probing x0=1 -> y0=0 -> y1=1 -> x1=0! So probing discovers x0=1 => x1=0!
        // Pair (x0, x2): x0 + y2 <= 1, x2 + y3 <= 1, y2 + y3 >= 1 => probing discovers x0=1 => x2=0!
        // Pair (x1, x2): x1 + y4 <= 1, x2 + y5 <= 1, y4 + y5 >= 1 => probing discovers x1=1 => x2=0!
        // Greedy maximal clique lifting then merges the 3 pairwise conflicts into {x0=1, x1=1, x2=1}!
        let triplets = vec![
            // Pair (x0, x1) via y0=3, y1=4
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 3, 1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 4, 1.0),
            Triplet::new(2, 3, 1.0),
            Triplet::new(2, 4, 1.0),
            // Pair (x0, x2) via y2=5, y3=6
            Triplet::new(3, 0, 1.0),
            Triplet::new(3, 5, 1.0),
            Triplet::new(4, 2, 1.0),
            Triplet::new(4, 6, 1.0),
            Triplet::new(5, 5, 1.0),
            Triplet::new(5, 6, 1.0),
            // Pair (x1, x2) via y4=7, y5=8
            Triplet::new(6, 1, 1.0),
            Triplet::new(6, 7, 1.0),
            Triplet::new(7, 2, 1.0),
            Triplet::new(7, 8, 1.0),
            Triplet::new(8, 7, 1.0),
            Triplet::new(8, 8, 1.0),
        ];
        let lp = LpProblem {
            name: "hidden_triangle_clique".into(),
            sense: Sense::Max,
            obj_offset: 3.0,
            obj: vec![1.0; 9],
            lower: vec![0.0; 9],
            upper: vec![1.0; 9],
            row_sense: vec![
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
            ],
            rhs: vec![1.0; 9],
            range_val: vec![0.0; 9],
            csc: CscMatrix::from_triplets(9, 9, &triplets).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary; 9]).unwrap();
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);

        let x0_1 = res.clique_table.binary_map().col_to_lit(0, true).unwrap();
        let x1_1 = res.clique_table.binary_map().col_to_lit(1, true).unwrap();
        let x2_1 = res.clique_table.binary_map().col_to_lit(2, true).unwrap();

        let has_triangle = res
            .clique_table
            .iter_cliques()
            .any(|cl| cl.contains(&x0_1) && cl.contains(&x1_1) && cl.contains(&x2_1));
        assert!(
            has_triangle,
            "expected lifted clique containing x0=1, x1=1, x2=1; got {:?}",
            res.clique_table.iter_cliques().collect::<Vec<_>>()
        );
    }

    #[test]
    fn free_variables_negative_bounds_and_ill_conditioned_rows_stay_sound() {
        // x0, x1 binary; y free [-inf, +inf]; z in [-10, -2] continuous.
        // Row 0: x0 + x1 - y <= 1  (y free -> MUST NOT extract clique {x0=1, x1=1}!)
        // Row 1: y + 5 x0 <= 20 and y - 5 x0 >= -10 -> tightens free y into [-10, 20]!
        // Row 2: z + 4 x0 >= -6 -> x0=0 => z >= -6; x0=1 => z >= -10 -> lifted VLB!
        // Row 3: 1e8 * x0 + 1e-6 * y <= 1e8 + 1e-4 -> ill-conditioned, must NOT falsely prove infeas!
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, -1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(1, 0, 5.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(2, 0, -5.0),
            Triplet::new(3, 3, 1.0),
            Triplet::new(3, 0, 4.0),
            Triplet::new(4, 0, 1e8),
            Triplet::new(4, 2, 1e-6),
        ];
        let lp = LpProblem {
            name: "edge_cases".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0, 1.0, 0.0, 0.0],
            lower: vec![0.0, 0.0, f64::NEG_INFINITY, -10.0],
            upper: vec![1.0, 1.0, f64::INFINITY, -2.0],
            row_sense: vec![
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
                RowSense::Ge,
                RowSense::Le,
            ],
            rhs: vec![1.0, 20.0, -10.0, -6.0, 1e8 + 1e-4],
            range_val: vec![0.0; 5],
            csc: CscMatrix::from_triplets(5, 4, &triplets).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::new(
            lp,
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
            ],
        )
        .unwrap();

        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);

        // Point x0=1, x1=1, y=1, z=-10 is feasible for all 5 rows!
        let feas = [1.0, 1.0, 1.0, -10.0];
        assert!(is_mip_feasible(&mip, &feas, 1e-7));
        for j in 0..4 {
            assert!(feas[j] >= res.lower[j] - 1e-6 && feas[j] <= res.upper[j] + 1e-6);
        }
        // Free variable y: Row 0 (x0 + x1 - y <= 1) tightens lb from -inf to -1,
        // and Row 1 (y + 5 x0 <= 20) tightens ub from +inf to 20!
        assert!((res.lower[2] - (-1.0)).abs() < 1e-6, "got lb {}", res.lower[2]);
        assert!((res.upper[2] - 20.0).abs() < 1e-6, "got ub {}", res.upper[2]);
        // x0=1 and x1=1 MUST NOT conflict!
        let x0_1 = res.clique_table.binary_map().col_to_lit(0, true).unwrap();
        let x1_1 = res.clique_table.binary_map().col_to_lit(1, true).unwrap();
        assert!(!res.clique_table.are_conflicting(x0_1, x1_1, &res.impl_graph));
        // Lifted VLB on z: z >= -6 - 4 * x0!
        let vlb = res
            .lifted_bounds
            .iter()
            .find(|b| b.var == 3 && b.bin_col == 0 && b.bound_type == BoundType::Lower)
            .expect("expected lifted VLB on negative-bounded variable z");
        let cut = vlb.to_cut();
        assert!(cut.violation(&[0.0, 0.0, 0.0, -6.0]) <= 1e-6);
        assert!(cut.violation(&[1.0, 0.0, 0.0, -10.0]) <= 1e-6);
        assert!((cut.violation(&[0.0, 0.0, 0.0, -9.0]) - 3.0).abs() < 1e-6);
    }

    #[test]
    fn weighted_clique_lifting_prefers_high_lp_weight_members() {
        // x0 conflicts with x1 and x2; x1 and x2 do NOT conflict with each other.
        // Lifting seed {x0=1} with LP weights w(x1=1)=0.2, w(x2=1)=0.9 must pick x2=1!
        let map = BinaryMap::from_binary_cols(3, &[0, 1, 2]);
        let mut ig = ImplicationGraph::new(map.clone());
        let x0 = Literal::new(0, true);
        let x1 = Literal::new(1, true);
        let x2 = Literal::new(2, true);
        ig.add_conflict(x0, x1);
        ig.add_conflict(x0, x2);
        let mut ct = CliqueTable::new(map);
        ct.add_clique(vec![x0, x1]);
        ct.add_clique(vec![x0, x2]);
        ct.rebuild_index();

        let mut weights = vec![0.0; 6];
        weights[x0.index()] = 0.6;
        weights[x1.index()] = 0.2;
        weights[x2.index()] = 0.9;
        let lifted = ct.extend_clique_with_weights(&[x0], &ig, Some(&weights));
        assert_eq!(lifted, vec![x0, x2]);
    }

    #[test]
    fn scaling_empty_and_none_method_are_identity() {
        let lp = LpProblem::empty("empty", Sense::Min);
        let (sf, rep) = ScalingFactors::compute_for_lp(&lp, &ScalingConfig::ruiz_pow2());
        assert_eq!(sf.n_rows(), 0);
        assert_eq!(sf.n_cols(), 0);
        assert_eq!(rep.before.dynamic_range, 1.0);
        assert_eq!(rep.after.dynamic_range, 1.0);
        assert!(rep.is_pow2_exact);

        let lp2 = LpProblem {
            name: "noop".into(),
            sense: Sense::Max,
            obj_offset: 5.0,
            obj: vec![2.0, -3.0],
            lower: vec![0.0, -1.0],
            upper: vec![1.0, 4.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![10.0],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 1e6), Triplet::new(0, 1, 1e-4)]).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let (sf2, rep2) = ScalingFactors::compute_for_lp(&lp2, &ScalingConfig::none());
        assert_eq!(sf2.row_scale, vec![1.0]);
        assert_eq!(sf2.col_scale, vec![1.0, 1.0]);
        assert_eq!(rep2.dynamic_range_improvement, 1.0);
    }

    #[test]
    fn pure_lp_infeasible_empty_row_does_not_panic() {
        let lp = LpProblem {
            name: "empty_infeas".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0],
            lower: vec![0.0],
            upper: vec![10.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![-1.0],
            range_val: vec![0.0],
            csc: CscMatrix::zeros(1, 1),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::from_lp(lp);
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Infeasible);
    }

    #[test]
    fn scaling_random_stress_and_solution_cut_roundtrips() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(987654321);
        for trial in 0..40 {
            let m = rng.gen_range_usize(4, 15);
            let n = rng.gen_range_usize(4, 15);
            let mut triplets = Vec::new();
            let row_exp: Vec<f64> = (0..m).map(|_| 10f64.powf(rng.gen_range_f64(-4.0, 4.0))).collect();
            let col_exp: Vec<f64> = (0..n).map(|_| 10f64.powf(rng.gen_range_f64(-4.0, 4.0))).collect();
            for i in 0..m {
                for j in 0..n {
                    if rng.next_usize(3) == 0 || i == j {
                        let base = rng.gen_range_f64(-5.0, 5.0);
                        let v = if base.abs() < 0.2 { 1.0 } else { base } * row_exp[i] * col_exp[j];
                        triplets.push(Triplet::new(i as u32, j as u32, v));
                    }
                }
            }
            let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
            let lp = LpProblem {
                name: format!("scale_stress_{trial}"),
                sense: if trial % 2 == 0 { Sense::Min } else { Sense::Max },
                obj_offset: rng.gen_range_f64(-100.0, 100.0),
                obj: (0..n).map(|j| rng.gen_range_f64(-10.0, 10.0) * col_exp[j]).collect(),
                lower: (0..n).map(|_| rng.gen_range_f64(-5.0, 0.0)).collect(),
                upper: (0..n).map(|_| rng.gen_range_f64(1.0, 10.0)).collect(),
                row_sense: (0..m)
                    .map(|i| match i % 4 {
                        0 => RowSense::Le,
                        1 => RowSense::Ge,
                        2 => RowSense::Eq,
                        _ => RowSense::Range,
                    })
                    .collect(),
                rhs: (0..m).map(|i| rng.gen_range_f64(-10.0, 10.0) * row_exp[i]).collect(),
                range_val: (0..m)
                    .map(|i| {
                        if i % 4 == 3 {
                            let s = if i % 8 == 3 { 1.0 } else { -1.0 };
                            s * rng.gen_range_f64(1.0, 5.0) * row_exp[i]
                        } else {
                            0.0
                        }
                    })
                    .collect(),
                csc,
                csr: None,
                col_names: Vec::new(),
                row_names: Vec::new(),
            };

            let x: Vec<f64> = (0..n).map(|_| rng.gen_range_f64(-3.0, 3.0)).collect();
            let y: Vec<f64> = (0..m).map(|_| rng.gen_range_f64(-3.0, 3.0)).collect();
            let mut aty = vec![0.0; n];
            lp.csc.mul_transpose_vec(&y, &mut aty);
            let rc: Vec<f64> = lp.obj.iter().zip(aty.iter()).map(|(&c, &a)| c - a).collect();

            let cfg = match trial % 4 {
                0 => ScalingConfig::ruiz(),
                1 => ScalingConfig::ruiz_pow2(),
                2 => ScalingConfig::geometric(),
                _ => ScalingConfig {
                    scale_obj: true,
                    ..ScalingConfig::ruiz_geometric_pow2()
                },
            };
            let (sf, report) = ScalingFactors::compute_for_lp(&lp, &cfg);
            assert!(report.after.dynamic_range <= report.before.dynamic_range * 1.05);

            let lp_s = sf.scale_lp(&lp);
            lp_s.validate().unwrap();

            let x_s = sf.scale_primal(&x);
            let y_s = sf.scale_dual(&y);
            let rc_s = sf.scale_reduced_costs(&rc);

            let sol_s = LpSolution {
                status: LpStatus::Optimal,
                obj: lp_s.eval_obj(&x_s),
                primal: x_s.clone(),
                dual: y_s.clone(),
                reduced_costs: rc_s.clone(),
                basis: None,
                iterations: 10,
                solve_time_s: 0.001,
            };
            let sol_u = sf.unscale_lp_solution(&sol_s);
            let obj_orig = lp.eval_obj(&x);
            assert!((sol_u.obj - obj_orig).abs() <= 1e-12 * (1.0 + obj_orig.abs()));
            for j in 0..n {
                assert!((sol_u.primal[j] - x[j]).abs() <= 1e-13 * (1.0 + x[j].abs()));
                assert!((sol_u.reduced_costs[j] - rc[j]).abs() <= 1e-13 * (1.0 + rc[j].abs()));
            }
            for i in 0..m {
                assert!((sol_u.dual[i] - y[i]).abs() <= 1e-13 * (1.0 + y[i].abs()));
            }

            // Test MipSolution unscaling.
            let msol_s = MipSolution {
                status: MipStatus::Optimal,
                primal: x_s.clone(),
                obj: lp_s.eval_obj(&x_s),
                dual_bound: lp_s.eval_obj(&x_s),
                gap: 0.0,
                nodes: 1,
                solve_time_s: 0.001,
                lp_iters: 10,
            };
            let msol_u = sf.unscale_mip_solution(&msol_s);
            assert!((msol_u.obj - obj_orig).abs() <= 1e-12 * (1.0 + obj_orig.abs()));
            assert!((msol_u.dual_bound - obj_orig).abs() <= 1e-12 * (1.0 + obj_orig.abs()));

            // Test cut scaling & unscaling invariance: a_hat^T x_hat == a^T x.
            let cut = Cut::new(vec![0, 1, 2], vec![2.5, -1.5, 4.0], 7.0, RowSense::Le, CutKind::Clique);
            let cut_s = sf.scale_cut(&cut);
            let cut_back = sf.unscale_cut(&cut_s);
            assert!((cut_s.activity(&x_s) - cut.activity(&x)).abs() <= 1e-12 * (1.0 + cut.activity(&x).abs()));
            for k in 0..3 {
                assert!((cut_back.coeffs[k] - cut.coeffs[k]).abs() <= 1e-13 * (1.0 + cut.coeffs[k].abs()));
            }
        }
    }

    #[test]
    fn regression_catastrophic_cancellation_in_row_activity_never_cuts_feasible_point() {
        // Repro from adversarial verifier:
        // x0 in [1, 2], x1 in [-1, 1], x2 in [0, 1] (all Int)
        // Row: 1e16 * x0 + 1.0 * x1 - 1e16 * x2 <= 0.0
        // Feasible point x0=1, x1=0, x2=1 satisfies 1e16 + 0 - 1e16 = 0 <= 0.
        // Without abs_sum tracking, 1e16 + (-1.0) - 1e16 cancels to 0.0 and falsely tightens x1 <= -1.
        let triplets = vec![
            Triplet::new(0, 0, 1e16),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, -1e16),
        ];
        let lp = LpProblem {
            name: "cancel_repro".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![0.0, -1.0, 0.0],
            lower: vec![1.0, -1.0, 0.0],
            upper: vec![2.0, 1.0, 1.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![0.0],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 3, &triplets).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::new(lp, vec![VarType::Integer; 3]).unwrap();
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);
        assert!(
            res.lower[1] <= 0.0 && res.upper[1] >= 0.0,
            "x1 bounds [{}, {}] cut off 0.0!",
            res.lower[1],
            res.upper[1]
        );
    }

    #[test]
    fn regression_small_coefficient_integer_rounding_respects_feas_tol() {
        // Repro from adversarial verifier:
        // Binary x0 in {0, 1}, row: 1e-6 * x0 >= 1.000002e-6.
        // At x0 = 1, violation is 2e-12 << FEAS_TOL (1e-7), so x0 = 1 is feasible!
        let lp = LpProblem {
            name: "small_coeff_repro".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0],
            lower: vec![0.0],
            upper: vec![1.0],
            row_sense: vec![RowSense::Ge],
            rhs: vec![1.000002e-6],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1e-6)]).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary]).unwrap();
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);
        assert_eq!(res.lower[0], 1.0);
        assert_eq!(res.upper[0], 1.0);

        // Also check continuous variable with same small-coefficient row stays feasible at x0=1.
        let lp_cont = LpProblem {
            name: "small_coeff_cont".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0],
            lower: vec![0.0],
            upper: vec![1.0],
            row_sense: vec![RowSense::Ge],
            rhs: vec![1.000002e-6],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1e-6)]).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip_cont = MipProblem::from_lp(lp_cont);
        let res_cont = probe_problem(&mip_cont, &ProbingConfig::default());
        assert_eq!(res_cont.status, ProbingStatus::Ok);
        assert!(res_cont.lower[0] <= 1.0 && res_cont.upper[0] >= 1.0);

        // And check a genuinely infeasible small-coeff row (violation 1e-6 > FEAS_TOL) IS caught.
        let lp_infeas = LpProblem {
            name: "small_coeff_infeas".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0],
            lower: vec![0.0],
            upper: vec![1.0],
            row_sense: vec![RowSense::Ge],
            rhs: vec![2.0e-6],
            range_val: vec![0.0],
            csc: CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1e-6)]).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip_infeas = MipProblem::new(lp_infeas, vec![VarType::Binary]).unwrap();
        let res_infeas = probe_problem(&mip_infeas, &ProbingConfig::default());
        assert_eq!(res_infeas.status, ProbingStatus::Infeasible);
    }

    #[test]
    fn unscale_mip_solution_recomputes_gap_when_obj_near_zero_and_scaled() {
        let sf = ScalingFactors {
            row_scale: vec![1.0],
            col_scale: vec![1.0],
            obj_scale: 1e-6,
            is_pow2: false,
        };
        let scaled = MipSolution {
            status: MipStatus::Feasible,
            primal: vec![0.0],
            obj: 0.0,
            dual_bound: -1e-6,
            gap: 1e4, // 1e-6 / 1e-10 in scaled space
            nodes: 5,
            solve_time_s: 0.01,
            lp_iters: 10,
        };
        let orig = sf.unscale_mip_solution(&scaled);
        assert_eq!(orig.obj, 0.0);
        assert!((orig.dual_bound - (-1.0)).abs() < 1e-12);
        assert!((orig.gap - 1e10).abs() / 1e10 < 1e-12);
    }
}
