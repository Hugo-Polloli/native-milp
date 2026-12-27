use std::path::Path;

use nm_core::{
    CscMatrix, Cut, LpProblem, LpStatus, MipProblem, RowSense, Sense, Triplet, VarType,
    Xoshiro256PlusPlus,
};
use nm_cuts_adv::{
    separate_advanced_cuts, separate_flow_cover_cuts, separate_implication_cuts,
    separate_implied_bound_cuts, separate_strong_cg_base_rows, separate_strong_cg_tableau,
    strong_cg_int_coeff, strong_cg_k, AdvCutConfig, AdvCutContext, FlowCoverConfig,
    FlowCoverGenerator, ImpliedBoundConfig, StrongCgConfig, StrongCgGenerator,
};
use nm_cuts_comb::{CutPool, CutPoolConfig};
use nm_cuts_gmi::{LogicalConvention, TableauRow};
use nm_mps::MpsProblem;
use nm_probing::{probe_problem, BinaryMap, ImplicationGraph, Literal, ProbingConfig};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

fn build_mip(
    rows: &[Vec<f64>],
    row_sense: Vec<RowSense>,
    rhs: Vec<f64>,
    range_val: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    var_types: Vec<VarType>,
    obj: Vec<f64>,
    sense: Sense,
) -> MipProblem {
    let m = rows.len();
    let n = var_types.len();
    let mut triplets = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r.len(), n);
        for (j, &v) in r.iter().enumerate() {
            if v != 0.0 {
                triplets.push(Triplet::new(i as u32, j as u32, v));
            }
        }
    }
    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut lp = LpProblem {
        name: "test_mip".to_string(),
        sense,
        obj_offset: 0.0,
        obj,
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    MipProblem::new(lp, var_types).unwrap()
}

fn mps_to_mip(mps: &MpsProblem) -> MipProblem {
    let sense = match mps.sense {
        nm_mps::ObjSense::Min => Sense::Min,
        nm_mps::ObjSense::Max => Sense::Max,
    };
    let row_sense: Vec<RowSense> = mps
        .row_senses
        .iter()
        .map(|s| match s {
            nm_mps::RowSense::Le => RowSense::Le,
            nm_mps::RowSense::Eq => RowSense::Eq,
            nm_mps::RowSense::Ge => RowSense::Ge,
            nm_mps::RowSense::Range => RowSense::Range,
        })
        .collect();
    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|t| match t {
            nm_mps::VarType::Continuous => VarType::Continuous,
            nm_mps::VarType::Integer => VarType::Integer,
            nm_mps::VarType::Binary => VarType::Binary,
        })
        .collect();
    let csc = CscMatrix::from_raw(
        mps.n_rows,
        mps.n_cols,
        mps.col_starts.clone(),
        mps.row_indices.clone(),
        mps.values.clone(),
    )
    .unwrap();
    let mut lp = LpProblem {
        name: mps.name.clone(),
        sense,
        obj_offset: mps.obj_offset,
        obj: mps.col_costs.clone(),
        lower: mps.col_lower.clone(),
        upper: mps.col_upper.clone(),
        row_sense,
        rhs: mps.rhs.clone(),
        range_val: mps.range_vals.clone(),
        csc,
        csr: None,
        col_names: mps.col_names.clone(),
        row_names: mps.row_names.clone(),
    };
    lp.ensure_csr();
    MipProblem::new(lp, var_types).unwrap()
}

fn extract_gmi_tableau_rows(
    solver: &mut DualSimplexSolver,
    mip: &MipProblem,
    x_lp: &[f64],
    max_rows: usize,
) -> Vec<TableauRow> {
    let basis = solver.basis();
    let n_cols = mip.n_cols();
    let mut cands: Vec<(f64, usize, u32)> = Vec::new();
    for (basic_row, &bvar) in basis.basic_vars.iter().enumerate() {
        let bv = bvar as usize;
        if bv < n_cols && mip.var_types[bv].is_integral() {
            let val = x_lp[bv];
            let frac = (val - val.floor()).min(val.ceil() - val);
            if frac > 1e-4 {
                cands.push(((val - val.floor() - 0.5).abs(), basic_row, bvar));
            }
        }
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out = Vec::new();
    for &(_, basic_row, _) in cands.iter().take(max_rows) {
        if let Some(tr) = solver.extract_tableau_row(basic_row) {
            if (tr.basic_var as usize) < n_cols {
                out.push(TableauRow::new(
                    tr.basic_var,
                    tr.basic_val,
                    tr.nonbasic_vars,
                    tr.nonbasic_coeffs,
                ));
            }
        }
    }
    out
}

/// Exact verifier for mixed-integer MILPs: enumerates EVERY feasible integer assignment `x_I`
/// and for each feasible `x_I`, maximizes EVERY generated cut's LHS over the continuous variables
/// via `DualSimplexSolver` to prove `max_{x_C feasible for x_I} a^T x <= rhs + 1e-6`!
fn verify_cuts_exact_over_all_integer_assignments(
    mip: &MipProblem,
    cuts: &[Cut],
    ctx: &str,
) -> usize {
    if cuts.is_empty() {
        return 0;
    }
    let n = mip.n_cols();
    let int_cols: Vec<usize> = (0..n).filter(|&j| mip.var_types[j].is_integral()).collect();
    let has_cont = int_cols.len() < n;

    let mut ranges: Vec<(i64, i64)> = Vec::with_capacity(int_cols.len());
    for &j in &int_cols {
        let lo = mip.lp.lower[j].ceil() as i64;
        let hi = mip.lp.upper[j].floor() as i64;
        if lo > hi {
            return 0;
        }
        ranges.push((lo, hi));
    }

    let mut cur_int = vec![0i64; int_cols.len()];
    let mut feasible_int_configs = 0usize;

    fn dfs(
        pos: usize,
        int_cols: &[usize],
        ranges: &[(i64, i64)],
        has_cont: bool,
        mip: &MipProblem,
        cuts: &[Cut],
        ctx: &str,
        cur_int: &mut [i64],
        feasible_count: &mut usize,
    ) {
        if pos == int_cols.len() {
            if !has_cont {
                let mut x = vec![0.0; mip.n_cols()];
                for (k, &col) in int_cols.iter().enumerate() {
                    x[col] = cur_int[k] as f64;
                }
                let acts = mip.lp.eval_row_activities(&x);
                for (r, &act) in acts.iter().enumerate() {
                    let (lo, hi) = mip.lp.row_bounds(r);
                    if act < lo - 1e-7 || act > hi + 1e-7 {
                        return;
                    }
                }
                *feasible_count += 1;
                for (ci, cut) in cuts.iter().enumerate() {
                    let viol = cut.violation(&x);
                    assert!(
                        viol <= 1e-6,
                        "INVALID CUT ({ctx}) cut#{ci} {:?}: violated by {viol} at feasible integer point {:?}",
                        cut,
                        x
                    );
                }
            } else {
                // Build fixed-integer sub-LP to check feasibility and maximize each cut over continuous vars.
                let mut sub_lp = mip.lp.clone();
                sub_lp.sense = Sense::Max;
                sub_lp.obj_offset = 0.0;
                sub_lp.obj.fill(0.0);
                for (k, &col) in int_cols.iter().enumerate() {
                    let v = cur_int[k] as f64;
                    sub_lp.lower[col] = v;
                    sub_lp.upper[col] = v;
                }
                let cfg = DualSimplexConfig::default();
                let feas_sol = nm_simplex_dual::solve_lp(&sub_lp, &cfg);
                if feas_sol.status != LpStatus::Optimal {
                    return;
                }
                *feasible_count += 1;

                // First check feasibility point directly.
                for (ci, cut) in cuts.iter().enumerate() {
                    let viol = cut.violation(&feas_sol.primal);
                    assert!(
                        viol <= 1e-6,
                        "INVALID CUT ({ctx}) cut#{ci} {:?}: violated by {viol} at feasible MIP point {:?}",
                        cut,
                        feas_sol.primal
                    );
                }

                // Now maximize EVERY cut's LHS over the continuous polytope!
                for (ci, cut) in cuts.iter().enumerate() {
                    sub_lp.obj.fill(0.0);
                    let sign = match cut.sense {
                        RowSense::Ge => -1.0,
                        _ => 1.0,
                    };
                    for (&idx, &c) in cut.indices.iter().zip(cut.coeffs.iter()) {
                        sub_lp.obj[idx as usize] += sign * c;
                    }
                    let max_sol = nm_simplex_dual::solve_lp(&sub_lp, &cfg);
                    if max_sol.status == LpStatus::Optimal {
                        let viol = cut.violation(&max_sol.primal);
                        assert!(
                            viol <= 1e-6,
                            "INVALID CUT ({ctx}) cut#{ci} {:?}: violated by {viol} at adversarial continuous optimum {:?} (int={:?})",
                            cut,
                            max_sol.primal,
                            cur_int
                        );
                    } else if max_sol.status == LpStatus::Unbounded {
                        panic!(
                            "INVALID CUT ({ctx}) cut#{ci} {:?}: unbounded violation over continuous vars for int={:?}!",
                            cut, cur_int
                        );
                    }
                }
            }
            return;
        }
        let (lo, hi) = ranges[pos];
        for v in lo..=hi {
            cur_int[pos] = v;
            dfs(
                pos + 1,
                int_cols,
                ranges,
                has_cont,
                mip,
                cuts,
                ctx,
                cur_int,
                feasible_count,
            );
        }
    }

    dfs(
        0,
        &int_cols,
        &ranges,
        has_cont,
        mip,
        cuts,
        ctx,
        &mut cur_int,
        &mut feasible_int_configs,
    );
    feasible_int_configs
}

// =============================================================================
// 1. Targeted Unit Tests for Flow Cover, Implied Bound, and Strong CG
// =============================================================================

#[test]
fn flow_cover_sgfc_with_c_minus_and_l_minus_cuts_fractional_lp() {
    // Fixed-charge single-node flow with both inflow (N+) and outflow (N-):
    //   y0 + y1 - y2 - y3 <= 3
    //   0 <= y0 <= 5 x0, 0 <= y1 <= 5 x1, 0 <= y2 <= 4 x2, 0 <= y3 <= 10 x3
    // LP point: y0=5, x0=1; y1=2, x1=0.4; y2=4, x2=1; y3=0, x3=0.
    // Cover C+={0,1}, C-={2}: lambda = 5 + 5 - 4 - 3 = 3 > 0!
    // SGFC: y0 + 2(1-x0) + y1 + 2(1-x1) <= 3 + 4 + min(10,3) x3 (or y3)
    // At LP: 5 + 0 + 2 + 2(0.6) = 8.2 > 7.0 -> violated by 1.2!
    let rows = vec![
        // Flow row: y0 + y1 - y2 - y3 <= 3
        vec![1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
        // VUBs: y_j - u_j x_j <= 0
        vec![1.0, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -4.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -10.0],
    ];
    let mip = build_mip(
        &rows,
        vec![RowSense::Le; 5],
        vec![3.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0; 5],
        vec![0.0; 8],
        vec![5.0, 5.0, 4.0, 10.0, 1.0, 1.0, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0; 8],
        Sense::Min,
    );
    let x_lp = vec![5.0, 2.0, 4.0, 0.0, 1.0, 0.4, 1.0, 0.0];
    let mut cfg = FlowCoverConfig::default();
    cfg.hygiene.normalize = false;
    let cuts = separate_flow_cover_cuts(&mip, &x_lp, &cfg);
    assert!(!cuts.is_empty(), "expected violated SGFC cut");
    assert!(
        cuts.iter().any(|c| c.violation(&x_lp) >= 1.19),
        "expected SGFC violation ~1.2, got {:?}",
        cuts
    );
    let n_feas = verify_cuts_exact_over_all_integer_assignments(&mip, &cuts, "sgfc_c_minus");
    assert!(n_feas > 0);
}

#[test]
fn flow_cover_extended_efc_and_two_row_aggregation() {
    // Two-stage flow connected by uncapacitated continuous inventory s (col 3):
    //   Row 0: y0 + y1 - s <= 4
    //   Row 1: y2 + s <= 4
    //   Sum (canceling s!): y0 + y1 + y2 <= 8
    //   VUBs: y0 <= 6 x0, y1 <= 5 x1, y2 <= 6 x2
    // LP point: y0=6, x0=1; y1=2, x1=0.4; y2=0, x2=0; s=4 (strictly interior!).
    // Aggregated row y0 + y1 + y2 <= 8 gives cover C+={0,1}, lambda=3, cut violated by 1.2!
    let rows = vec![
        vec![1.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0, -6.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, -5.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -6.0],
    ];
    let mip = build_mip(
        &rows,
        vec![RowSense::Le; 5],
        vec![4.0, 4.0, 0.0, 0.0, 0.0],
        vec![0.0; 5],
        vec![0.0; 7],
        vec![6.0, 5.0, 6.0, 20.0, 1.0, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0; 7],
        Sense::Min,
    );
    let x_lp = vec![6.0, 2.0, 0.0, 4.0, 1.0, 0.4, 0.0];
    let mut fc = FlowCoverGenerator::with_defaults();
    let cuts = fc.generate(&mip, &x_lp, None, None, None, None);
    assert!(!cuts.is_empty(), "2-row flow aggregation should separate cut");
    assert!(fc.stats.agg_rows_examined > 0);
    assert!(cuts.iter().any(|c| c.violation(&x_lp) > 1e-3));
    verify_cuts_exact_over_all_integer_assignments(&mip, &cuts, "two_row_flow_agg");
}

#[test]
fn implied_bound_separates_lifted_bounds_implications_and_row_bounds() {
    // 2-variable binary implications in ImplicationGraph (all 4 literal combinations)
    // + probing-lifted VUB/VLB + standalone row implied bound.
    // Variables: x0, x1, x2, x3 binary; y4 in [0, 10] continuous.
    // Row 0: y4 + 6 x0 <= 10  (x0=1 => y4 <= 4; x0=0 => y4 <= 10 => y4 + 6 x0 <= 10, already in row)
    // Row 1: y4 + 4 x0 + 2 x1 <= 10 -> when x0=1, y4 <= 6 (global ub=10 => y4 + 4 x0 <= 10!
    //   Wait: at x0=0.5, x1=0, y4=8: row1 is 8 + 2 + 0 = 10 <= 10, while y4 + 4 x0 = 10 <= 10.
    //   Make Row 1: y4 + 6 x0 - 2 x1 <= 10, x1 in [0,1] => min(-2 x1) = -2!
    //   Wait: try Row 1: y4 + 8 x0 + 5 x1 <= 12, y4 in [0, 10]:
    //   When x0 = 1: y4 <= 12 - 8 - 0 = 4! So y4 <= 10 - 6 x0 <=> y4 + 6 x0 <= 10!
    //   At x_lp: x0 = 0.5, x1 = 0.0, y4 = 8.0 -> Row 1: 8 + 4 + 0 = 12 <= 12 (LP feasible!),
    //   while implied bound y4 + 6 x0 <= 10 has activity 8 + 3 = 11 > 10 -> VIOLATED by 1.0!)
    let rows = vec![vec![8.0, 5.0, 0.0, 0.0, 1.0]];
    let mip = build_mip(
        &rows,
        vec![RowSense::Le],
        vec![12.0],
        vec![0.0],
        vec![0.0; 5],
        vec![1.0, 1.0, 1.0, 1.0, 10.0],
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
        vec![0.0; 5],
        Sense::Min,
    );

    // Build an ImplicationGraph with all 4 pairwise implication types:
    //   x0=1 => x1=0 (x0 + x1 <= 1)
    //   x1=1 => x2=1 (x1 - x2 <= 0)
    //   x2=0 => x3=1 (-x2 - x3 <= -1)
    let map = BinaryMap::from_binary_cols(5, &[0, 1, 2, 3]);
    let mut ig = ImplicationGraph::new(map);
    ig.add_implication(Literal::new(0, true), Literal::new(1, false));
    ig.add_implication(Literal::new(1, true), Literal::new(2, true));
    ig.add_implication(Literal::new(2, false), Literal::new(3, true));

    // x_lp violates ALL three binary implications AND the standalone row implied bound!
    let x_lp = vec![0.6, 0.6, 0.2, 0.2, 7.0]; // Row 0: 4.8 + 3.0 + 7.0? Make x0=0.5, x1=0.6?
    // Check standalone row cut at x0=0.5, x1=0.0, y4=8.0:
    let x_lp_row = vec![0.5, 0.0, 0.0, 0.0, 8.0];
    let row_cuts = separate_implied_bound_cuts(&mip, &x_lp_row, None, &ImpliedBoundConfig::default());
    assert!(
        !row_cuts.is_empty(),
        "expected standalone row implied bound cut y4 + 6 x0 <= 10"
    );
    verify_cuts_exact_over_all_integer_assignments(&mip, &row_cuts, "standalone_row_impl_bound");

    // Check binary implication cuts (disable row cuts to isolate graph cuts):
    let mut ig_cfg = ImpliedBoundConfig::default();
    ig_cfg.use_row_implied_bounds = false;
    let ig_cuts = separate_implication_cuts(&mip, &x_lp, Some(&ig), None, &ig_cfg);
    assert_eq!(
        ig_cuts.len(),
        3,
        "expected exactly 3 deduplicated binary implication cuts, got {:?}",
        ig_cuts
    );
    // Check validity on every binary assignment satisfying the 3 implications:
    for mask in 0u32..16 {
        let x0 = ((mask >> 0) & 1) as f64;
        let x1 = ((mask >> 1) & 1) as f64;
        let x2 = ((mask >> 2) & 1) as f64;
        let x3 = ((mask >> 3) & 1) as f64;
        if x0 + x1 > 1.0 || x1 > x2 || (1.0 - x2) > x3 {
            continue;
        }
        let pt = vec![x0, x1, x2, x3, 0.0];
        for c in &ig_cuts {
            assert!(c.violation(&pt) <= 1e-6);
        }
    }
}

#[test]
fn strong_cg_exact_facets_beat_mir_and_cancel_continuous_in_tableau() {
    // 1. Letchford-Lodi Strong CG exact facet check:
    //    0.6 y0 + 0.6 y1 <= 1.5, y0, y1 in Z_{>= 0} (upper bound 5)
    //    f0 = 0.5, k = 1 => Strong CG gives 0.5 y0 + 0.5 y1 <= 1.0  (y0 + y1 <= 2)!
    //    Whereas MIR only gives 0.2 y0 + 0.2 y1 <= 1.0 (y0 + y1 <= 5)!
    assert_eq!(strong_cg_k(0.5, 16), Some(1));
    assert!((strong_cg_int_coeff(0.6, 0.5, 1) - 0.5).abs() < 1e-12);
    assert_eq!(strong_cg_k(0.4, 16), Some(2));
    assert!((strong_cg_int_coeff(0.45, 0.4, 2) - (1.0 / 3.0)).abs() < 1e-12);

    let mip = build_mip(
        &[vec![0.6, 0.6]],
        vec![RowSense::Le],
        vec![1.5],
        vec![0.0],
        vec![0.0, 0.0],
        vec![5.0, 5.0],
        vec![VarType::Integer, VarType::Integer],
        vec![-1.0, -1.0],
        Sense::Min,
    );
    let x_lp = vec![1.25, 1.25]; // 0.75 + 0.75 = 1.5 <= 1.5, y0 + y1 = 2.5 > 2!
    let mut cfg = StrongCgConfig::default();
    cfg.hygiene.normalize = false;
    let cuts = separate_strong_cg_base_rows(&mip, &x_lp, None, &cfg);
    assert!(!cuts.is_empty(), "expected Strong CG facet y0 + y1 <= 2");
    // Efficacy of exact facet y0 + y1 <= 2 at (1.25, 1.25) is 0.5 / sqrt(2) = 0.3535!
    assert!(
        cuts.iter().any(|c| c.efficacy(&x_lp) >= 0.35),
        "expected Strong CG facet efficacy ~0.3535, got {:?}",
        cuts
    );
    verify_cuts_exact_over_all_integer_assignments(&mip, &cuts, "strong_cg_facet");

    // 2. Multi-row tableau continuous-canceling aggregation:
    //    Two fractional basic integer rows sharing a HUGE continuous non-basic variable c (col 2):
    //      Row 0: x0 - 100 c + 0.5 y3 = 0.5
    //      Row 1: x1 + 100 c + 0.5 y3 = 0.5? (sum = 1.0 integer, not fractional!)
    //    Make RHS 0.3 and 0.4 so sum = 0.7 (fractional!) while -100 c + 100 c = 0 cancels c!
    //      x0 - 100 c + 0.3 y3 = 0.3
    //      x1 + 100 c + 0.4 y3 = 0.4
    //    Sum: (x0 + x1) + 0.7 y3 = 0.7 -> c is COMPLETELY ELIMINATED!
    let rows = vec![
        vec![1.0, 0.0, -100.0, 0.3],
        vec![0.0, 1.0, 100.0, 0.4],
    ];
    let mip_tab = build_mip(
        &rows,
        vec![RowSense::Eq, RowSense::Eq],
        vec![0.3, 0.4],
        vec![0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![5.0, 5.0, 100.0, 5.0],
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
            VarType::Integer,
        ],
        vec![0.0, 0.0, 10.0, 1.0],
        Sense::Min,
    );
    let mut solver = DualSimplexSolver::new(&mip_tab.lp, DualSimplexConfig::default()).unwrap();
    let sol = solver.solve();
    assert_eq!(sol.status, LpStatus::Optimal);
    let basis = solver.basis();
    let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip_tab, &sol.primal, 10);
    assert!(tab_rows.len() >= 2);

    let mut scg = StrongCgGenerator::with_defaults();
    let tab_cuts = scg.generate_from_tableau(&mip_tab, &sol.primal, &basis, &tab_rows);
    assert!(
        !tab_cuts.is_empty(),
        "expected continuous-canceling tableau aggregation cut"
    );
    assert!(
        scg.stats.tableau_agg_cuts > 0 || scg.stats.tableau_strong_cg_cuts > 0,
        "stats={:?}",
        scg.stats
    );
    verify_cuts_exact_over_all_integer_assignments(&mip_tab, &tab_cuts, "tableau_cont_cancel");
}

// =============================================================================
// 2. Brute-Force Soundness Audit over 240 Random Mixed-Integer MILPs
// =============================================================================

#[test]
fn bruteforce_soundness_audit_over_240_random_milps() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226_03);

    let mut total_instances_with_cuts = 0usize;
    let mut total_flow_cover_cuts = 0usize;
    let mut total_impl_bound_cuts = 0usize;
    let mut total_strong_cg_base_cuts = 0usize;
    let mut total_strong_cg_tab_cuts = 0usize;
    let mut total_feasible_int_configs_checked = 0usize;

    // -------------------------------------------------------------------------
    // Class A: 80 Random Fixed-Charge Single-Node & Two-Node Network Flow MILPs
    // -------------------------------------------------------------------------
    for inst in 0..80 {
        let n_arcs = rng.gen_range_usize(3, 6); // 3..=5 arcs (binary x_e + continuous y_e)
        let has_trans = inst % 2 == 0;
        let n_cols = 2 * n_arcs + usize::from(has_trans);

        let mut lower = vec![0.0; n_cols];
        let mut upper = vec![0.0; n_cols];
        let mut var_types = vec![VarType::Continuous; n_cols];
        let mut obj = vec![0.0; n_cols];
        let mut caps = Vec::with_capacity(n_arcs);

        for e in 0..n_arcs {
            let cap = rng.gen_range_usize(3, 12) as f64;
            caps.push(cap);
            // Continuous flow y_e
            let l_y = if inst % 5 == 0 && e == 0 { 1.0 } else { 0.0 };
            lower[e] = l_y;
            upper[e] = l_y + cap;
            var_types[e] = VarType::Continuous;
            obj[e] = rng.gen_range_f64(-3.0, 2.0);
            // Binary indicator x_e
            lower[n_arcs + e] = 0.0;
            upper[n_arcs + e] = 1.0;
            var_types[n_arcs + e] = VarType::Binary;
            obj[n_arcs + e] = rng.gen_range_f64(2.0, 15.0);
        }
        if has_trans {
            let t = 2 * n_arcs;
            lower[t] = 0.0;
            upper[t] = 25.0;
            var_types[t] = VarType::Continuous;
            obj[t] = rng.gen_range_f64(-0.5, 0.5);
        }

        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut senses: Vec<RowSense> = Vec::new();
        let mut rhs: Vec<f64> = Vec::new();

        // VUB rows: y_e - l_e <= cap_e * x_e  (occasionally complemented y_e - l_e <= cap_e * (1 - x_e))
        for e in 0..n_arcs {
            let mut r = vec![0.0; n_cols];
            r[e] = 1.0;
            let comp = inst % 7 == 0 && e == 1;
            if comp {
                r[n_arcs + e] = caps[e];
                rows.push(r);
                senses.push(RowSense::Le);
                rhs.push(lower[e] + caps[e]);
            } else {
                r[n_arcs + e] = -caps[e];
                rows.push(r);
                senses.push(RowSense::Le);
                rhs.push(lower[e]);
            }
        }

        // Flow conservation / capacity rows (1 or 2 nodes)
        let mut r1 = vec![0.0; n_cols];
        let mut sum_pos = 0.0;
        let mut sum_neg = 0.0;
        for e in 0..n_arcs {
            let coeff = if rng.next_usize(3) == 0 && e > 0 { -1.0 } else { 1.0 };
            r1[e] = coeff;
            if coeff > 0.0 {
                sum_pos += caps[e] + lower[e];
            } else {
                sum_neg += caps[e];
            }
        }
        if has_trans {
            r1[2 * n_arcs] = -1.0;
        }
        let d1 = (rng.gen_range_f64(0.35, 0.75) * sum_pos - 0.25 * sum_neg).round();
        rows.push(r1);
        senses.push(match inst % 3 {
            0 => RowSense::Ge,
            1 => RowSense::Eq,
            _ => RowSense::Le,
        });
        rhs.push(d1);

        if has_trans {
            let mut r2 = vec![0.0; n_cols];
            r2[2 * n_arcs] = 1.0;
            r2[0] = 1.0;
            rows.push(r2);
            senses.push(RowSense::Ge);
            rhs.push((0.5 * caps[0]).ceil());
        }

        let range_val = vec![0.0; rows.len()];
        let mip = build_mip(
            &rows,
            senses,
            rhs,
            range_val,
            lower,
            upper,
            var_types,
            obj,
            Sense::Min,
        );

        let Ok(mut solver) = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()) else {
            continue;
        };
        let sol = solver.solve();
        if sol.status != LpStatus::Optimal {
            continue;
        }

        let probing = probe_problem(&mip, &ProbingConfig::default());
        let basis = solver.basis();
        let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip, &sol.primal, 12);

        let ctx = AdvCutContext {
            dual: Some(&sol.dual),
            basis: Some(&basis),
            tableau_rows: Some(&tab_rows),
            probing: Some(&probing),
            extra_vbounds: None,
        };
        let (cuts, stats) = separate_advanced_cuts(&mip, &sol.primal, &ctx, &AdvCutConfig::all_enabled());
        if !cuts.is_empty() {
            total_instances_with_cuts += 1;
            total_flow_cover_cuts += stats.flow_cover.sgfc_cuts + stats.flow_cover.efc_cuts;
            total_impl_bound_cuts += stats.impl_bound.lifted_bound_cuts
                + stats.impl_bound.binary_implication_cuts
                + stats.impl_bound.graph_bound_implication_cuts
                + stats.impl_bound.row_implied_bound_cuts;
            total_strong_cg_base_cuts +=
                stats.strong_cg.base_strong_cg_cuts + stats.strong_cg.base_mir_cuts;
            total_strong_cg_tab_cuts += stats.strong_cg.tableau_strong_cg_cuts
                + stats.strong_cg.tableau_scaled_gmi_cuts
                + stats.strong_cg.tableau_agg_cuts;

            for c in &cuts {
                assert!(
                    c.violation(&sol.primal) > 1e-7,
                    "Class A inst {inst}: emitted non-violated cut"
                );
            }
            total_feasible_int_configs_checked += verify_cuts_exact_over_all_integer_assignments(
                &mip,
                &cuts,
                &format!("class_a_netflow_{inst}"),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Class B: 80 Random Capacitated Facility Location (CFLP) MILPs
    // -------------------------------------------------------------------------
    for inst in 0..80 {
        let n_fac = rng.gen_range_usize(3, 6); // 3..=5 facilities (binary x_i)
        let n_cust = rng.gen_range_usize(2, 5); // 2..=4 customers
        let n_cols = n_fac + n_fac * n_cust;

        let mut lower = vec![0.0; n_cols];
        let mut upper = vec![0.0; n_cols];
        let mut var_types = vec![VarType::Continuous; n_cols];
        let mut obj = vec![0.0; n_cols];

        let mut fac_cap = Vec::with_capacity(n_fac);
        for i in 0..n_fac {
            let cap = rng.gen_range_usize(6, 16) as f64;
            fac_cap.push(cap);
            lower[i] = 0.0;
            upper[i] = 1.0;
            var_types[i] = VarType::Binary;
            obj[i] = rng.gen_range_f64(15.0, 50.0);
        }
        let mut demand = Vec::with_capacity(n_cust);
        for _j in 0..n_cust {
            demand.push(rng.gen_range_usize(3, 9) as f64);
        }

        for i in 0..n_fac {
            for j in 0..n_cust {
                let col = n_fac + i * n_cust + j;
                lower[col] = 0.0;
                upper[col] = demand[j].min(fac_cap[i]);
                var_types[col] = VarType::Continuous;
                obj[col] = rng.gen_range_f64(1.0, 10.0);
            }
        }

        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut senses: Vec<RowSense> = Vec::new();
        let mut rhs: Vec<f64> = Vec::new();

        // Demand rows: sum_i y_{ij} == demand[j]
        for j in 0..n_cust {
            let mut r = vec![0.0; n_cols];
            for i in 0..n_fac {
                r[n_fac + i * n_cust + j] = 1.0;
            }
            rows.push(r);
            senses.push(RowSense::Eq);
            rhs.push(demand[j]);
        }

        // Facility capacity rows: sum_j y_{ij} - cap_i * x_i <= 0
        for i in 0..n_fac {
            let mut r = vec![0.0; n_cols];
            for j in 0..n_cust {
                r[n_fac + i * n_cust + j] = 1.0;
            }
            r[i] = -fac_cap[i];
            rows.push(r);
            senses.push(RowSense::Le);
            rhs.push(0.0);
        }

        // Weak formulation vs strong VUB formulation (mix both!)
        if inst % 2 == 0 {
            for i in 0..n_fac {
                for j in 0..n_cust {
                    let mut r = vec![0.0; n_cols];
                    r[n_fac + i * n_cust + j] = 1.0;
                    r[i] = -demand[j].min(fac_cap[i]);
                    rows.push(r);
                    senses.push(RowSense::Le);
                    rhs.push(0.0);
                }
            }
        }

        let range_val = vec![0.0; rows.len()];
        let mip = build_mip(
            &rows,
            senses,
            rhs,
            range_val,
            lower,
            upper,
            var_types,
            obj,
            Sense::Min,
        );

        let Ok(mut solver) = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()) else {
            continue;
        };
        let sol = solver.solve();
        if sol.status != LpStatus::Optimal {
            continue;
        }

        let probing = probe_problem(&mip, &ProbingConfig::default());
        let basis = solver.basis();
        let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip, &sol.primal, 12);

        let ctx = AdvCutContext {
            dual: Some(&sol.dual),
            basis: Some(&basis),
            tableau_rows: Some(&tab_rows),
            probing: Some(&probing),
            extra_vbounds: None,
        };
        let (cuts, stats) = separate_advanced_cuts(&mip, &sol.primal, &ctx, &AdvCutConfig::all_enabled());
        if !cuts.is_empty() {
            total_instances_with_cuts += 1;
            total_flow_cover_cuts += stats.flow_cover.sgfc_cuts + stats.flow_cover.efc_cuts;
            total_impl_bound_cuts += stats.impl_bound.lifted_bound_cuts
                + stats.impl_bound.binary_implication_cuts
                + stats.impl_bound.graph_bound_implication_cuts
                + stats.impl_bound.row_implied_bound_cuts;
            total_strong_cg_base_cuts +=
                stats.strong_cg.base_strong_cg_cuts + stats.strong_cg.base_mir_cuts;
            total_strong_cg_tab_cuts += stats.strong_cg.tableau_strong_cg_cuts
                + stats.strong_cg.tableau_scaled_gmi_cuts
                + stats.strong_cg.tableau_agg_cuts;

            for c in &cuts {
                assert!(c.violation(&sol.primal) > 1e-7);
            }
            total_feasible_int_configs_checked += verify_cuts_exact_over_all_integer_assignments(
                &mip,
                &cuts,
                &format!("class_b_cflp_{inst}"),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Class C: 80 Random General Mixed-Integer MILPs (negative bounds, ranges, eqs, free cont)
    // -------------------------------------------------------------------------
    for inst in 0..80 {
        let n_bin = rng.gen_range_usize(2, 5);
        let n_gen = rng.gen_range_usize(1, 3);
        let n_cont = rng.gen_range_usize(0, 3);
        let n_cols = n_bin + n_gen + n_cont;
        let n_rows = rng.gen_range_usize(3, 7);

        let mut lower = Vec::with_capacity(n_cols);
        let mut upper = Vec::with_capacity(n_cols);
        let mut var_types = Vec::with_capacity(n_cols);
        let mut obj = Vec::with_capacity(n_cols);

        for j in 0..n_cols {
            if j < n_bin {
                var_types.push(VarType::Binary);
                lower.push(0.0);
                upper.push(1.0);
            } else if j < n_bin + n_gen {
                var_types.push(VarType::Integer);
                let lo = (rng.next_usize(3) as i64 - 1) as f64; // -1..=1
                let hi = lo + rng.gen_range_usize(1, 3) as f64;
                lower.push(lo);
                upper.push(hi);
            } else {
                var_types.push(VarType::Continuous);
                if inst % 8 == 0 && j == n_cols - 1 {
                    // Test unbounded continuous variable!
                    lower.push(0.0);
                    upper.push(f64::INFINITY);
                } else {
                    let lo = (rng.next_usize(3) as i64 - 1) as f64;
                    let hi = lo + rng.gen_range_usize(2, 8) as f64;
                    lower.push(lo);
                    upper.push(hi);
                }
            }
            obj.push(rng.gen_range_f64(-10.0, 10.0));
        }

        let mut rows: Vec<Vec<f64>> = Vec::with_capacity(n_rows);
        let mut senses: Vec<RowSense> = Vec::with_capacity(n_rows);
        let mut rhs: Vec<f64> = Vec::with_capacity(n_rows);
        let mut range_val: Vec<f64> = Vec::with_capacity(n_rows);

        for _ in 0..n_rows {
            let mut r = vec![0.0; n_cols];
            let mut min_a = 0.0;
            let mut max_a = 0.0;
            for j in 0..n_cols {
                if rng.next_usize(3) == 0 {
                    continue;
                }
                let raw = (rng.next_usize(9) as i64 - 4) as f64;
                if raw == 0.0 {
                    continue;
                }
                let coeff = if inst % 4 == 0 { raw * 0.5 } else { raw };
                r[j] = coeff;
                let lo = if lower[j].is_finite() { lower[j] } else { -5.0 };
                let hi = if upper[j].is_finite() { upper[j] } else { 5.0 };
                if coeff > 0.0 {
                    min_a += coeff * lo;
                    max_a += coeff * hi;
                } else {
                    min_a += coeff * hi;
                    max_a += coeff * lo;
                }
            }
            if r.iter().all(|&v| v == 0.0) {
                r[0] = 1.0;
                min_a = 0.0;
                max_a = 1.0;
            }
            let span = (max_a - min_a).max(1.0);
            match rng.next_usize(4) {
                0 => {
                    senses.push(RowSense::Le);
                    rhs.push((min_a + rng.gen_range_f64(0.25, 0.85) * span).round() + 0.5 * (inst % 2) as f64);
                    range_val.push(0.0);
                }
                1 => {
                    senses.push(RowSense::Ge);
                    rhs.push((min_a + rng.gen_range_f64(0.15, 0.75) * span).round());
                    range_val.push(0.0);
                }
                2 => {
                    senses.push(RowSense::Eq);
                    rhs.push((min_a + rng.gen_range_f64(0.3, 0.7) * span).round());
                    range_val.push(0.0);
                }
                _ => {
                    senses.push(RowSense::Range);
                    let lo = (min_a + rng.gen_range_f64(0.15, 0.5) * span).round();
                    let w = rng.gen_range_usize(1, 5) as f64;
                    rhs.push(lo);
                    range_val.push(w);
                }
            }
            rows.push(r);
        }

        let mip = build_mip(
            &rows,
            senses,
            rhs,
            range_val,
            lower,
            upper,
            var_types,
            obj,
            if inst % 2 == 0 { Sense::Min } else { Sense::Max },
        );

        let Ok(mut solver) = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()) else {
            continue;
        };
        let sol = solver.solve();
        if sol.status != LpStatus::Optimal {
            continue;
        }

        let probing = probe_problem(&mip, &ProbingConfig::default());
        let basis = solver.basis();
        let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip, &sol.primal, 12);

        let ctx = AdvCutContext {
            dual: Some(&sol.dual),
            basis: Some(&basis),
            tableau_rows: Some(&tab_rows),
            probing: Some(&probing),
            extra_vbounds: None,
        };
        let (cuts, stats) = separate_advanced_cuts(&mip, &sol.primal, &ctx, &AdvCutConfig::all_enabled());
        if !cuts.is_empty() {
            total_instances_with_cuts += 1;
            total_flow_cover_cuts += stats.flow_cover.sgfc_cuts + stats.flow_cover.efc_cuts;
            total_impl_bound_cuts += stats.impl_bound.lifted_bound_cuts
                + stats.impl_bound.binary_implication_cuts
                + stats.impl_bound.graph_bound_implication_cuts
                + stats.impl_bound.row_implied_bound_cuts;
            total_strong_cg_base_cuts +=
                stats.strong_cg.base_strong_cg_cuts + stats.strong_cg.base_mir_cuts;
            total_strong_cg_tab_cuts += stats.strong_cg.tableau_strong_cg_cuts
                + stats.strong_cg.tableau_scaled_gmi_cuts
                + stats.strong_cg.tableau_agg_cuts;

            for c in &cuts {
                assert!(c.violation(&sol.primal) > 1e-7);
            }
            total_feasible_int_configs_checked += verify_cuts_exact_over_all_integer_assignments(
                &mip,
                &cuts,
                &format!("class_c_mixed_{inst}"),
            );
        }
    }

    eprintln!(
        "Brute-force audit PASSED (0 violations): instances_with_cuts={total_instances_with_cuts}, \
         feasible_int_configs_verified={total_feasible_int_configs_checked}, \
         flow_cover={total_flow_cover_cuts}, impl_bound={total_impl_bound_cuts}, \
         strong_cg_base={total_strong_cg_base_cuts}, strong_cg_tab={total_strong_cg_tab_cuts}"
    );

    assert!(total_instances_with_cuts >= 80, "expected >= 80 instances with violated cuts");
    assert!(total_flow_cover_cuts >= 20, "expected >= 20 flow cover cuts");
    assert!(total_impl_bound_cuts >= 10, "expected >= 10 implied bound cuts");
    assert!(total_strong_cg_base_cuts >= 20, "expected >= 20 strong CG base cuts");
    assert!(total_strong_cg_tab_cuts >= 10, "expected >= 10 strong CG tableau cuts");
}

// =============================================================================
// 3. Real MIPLIB 2017 Separation & Root LP Gap Closure Audit
// =============================================================================

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib2017_root_lp_gap_closure_and_soundness_audit() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let miplib_dir = manifest_dir.join("..").join("..").join("bench").join("miplib");

    let benchmarks: &[(&str, f64)] = &[
        ("khb05250.mps.gz", 106_940_226.0),
        ("dcmulti.mps.gz", 188_182.0),
        ("tr12-30.mps.gz", 130_596.0),
        ("beasleyC3.mps.gz", 754.0),
        ("mik-250-20-75-4.mps.gz", -52_301.0),
        ("p200x1188c.mps.gz", 15_078.0),
        ("sp150x300d.mps.gz", 69.0),
        ("pg5_34.mps.gz", -14_339.35345),
    ];

    let mut total_gap_closed_instances = 0usize;

    for &(fname, ref_obj) in benchmarks {
        let path = miplib_dir.join(fname);
        if !path.exists() {
            continue;
        }
        let mps = MpsProblem::from_file(&path).expect("parse MPS");
        let mip = mps_to_mip(&mps);

        let mut solver =
            DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).expect("dual init");
        let sol0 = solver.solve();
        assert_eq!(sol0.status, LpStatus::Optimal, "{fname}: root LP failed");
        let z0 = sol0.obj;

        // Run budgeted probing once at root.
        let mut p_cfg = ProbingConfig::default();
        p_cfg.max_candidates = 400;
        p_cfg.max_total_prop_steps = 300_000;
        p_cfg.max_rounds = 1;
        let probing = probe_problem(&mip, &p_cfg);

        let mut pool_cfg = CutPoolConfig::default();
        pool_cfg.max_cuts_per_round = 80;
        let mut pool = CutPool::new(mip.n_cols(), pool_cfg);

        let mut fc_total = 0usize;
        let mut ib_total = 0usize;
        let mut scg_base_total = 0usize;
        let mut scg_tab_total = 0usize;
        let mut applied_total = 0usize;

        let mut cur_sol = sol0;
        let mut adv_cfg = AdvCutConfig::all_enabled();
        adv_cfg.strong_cg.logical_convention = LogicalConvention::Activity;

        for _round in 0..5 {
            let basis = solver.basis();
            // Extract tableau rows ONLY on base LP basis (before cuts shift row count beyond mip.n_rows()).
            let tab_rows = if solver.n_rows() == mip.n_rows() {
                extract_gmi_tableau_rows(&mut solver, &mip, &cur_sol.primal, 48)
            } else {
                Vec::new()
            };
            let dual_slice = if cur_sol.dual.len() >= mip.n_rows() {
                Some(&cur_sol.dual[..mip.n_rows()])
            } else {
                None
            };
            let ctx = AdvCutContext {
                dual: dual_slice,
                basis: if solver.n_rows() == mip.n_rows() {
                    Some(&basis)
                } else {
                    None
                },
                tableau_rows: if tab_rows.is_empty() {
                    None
                } else {
                    Some(&tab_rows)
                },
                probing: Some(&probing),
                extra_vbounds: None,
            };

            let (cuts, stats) = separate_advanced_cuts(&mip, &cur_sol.primal, &ctx, &adv_cfg);
            fc_total += stats.flow_cover.sgfc_cuts + stats.flow_cover.efc_cuts;
            ib_total += stats.impl_bound.lifted_bound_cuts
                + stats.impl_bound.binary_implication_cuts
                + stats.impl_bound.graph_bound_implication_cuts
                + stats.impl_bound.row_implied_bound_cuts;
            scg_base_total += stats.strong_cg.base_strong_cg_cuts + stats.strong_cg.base_mir_cuts;
            scg_tab_total += stats.strong_cg.tableau_strong_cg_cuts
                + stats.strong_cg.tableau_scaled_gmi_cuts
                + stats.strong_cg.tableau_agg_cuts;

            if cuts.is_empty() {
                break;
            }
            pool.add_cuts(cuts);
            let selected = pool.select_cuts(
                &cur_sol.primal,
                &mip.lp.obj,
                &mip.var_types,
                None,
                80,
            );
            if selected.is_empty() {
                break;
            }
            let batch: Vec<Cut> = selected.into_iter().map(|s| s.cut).collect();
            applied_total += solver.add_cuts(&batch);
            cur_sol = solver.solve();
            assert_eq!(
                cur_sol.status,
                LpStatus::Optimal,
                "{fname}: LP became non-optimal after adding advanced cuts!"
            );
        }

        let z_after = cur_sol.obj;
        // CRITICAL SOUNDNESS CHECK: dual bound after cuts MUST NEVER overshoot optimal MIP objective!
        let overshoot_tol = 1e-4 * (1.0 + ref_obj.abs());
        assert!(
            z_after <= ref_obj + overshoot_tol,
            "{fname}: INVALID CUTS OVERSHOT OPTIMUM! z_after={z_after} > ref_obj={ref_obj}"
        );

        let gap_init = (ref_obj - z0).max(0.0);
        let closed_pct = if gap_init > 1e-6 {
            100.0 * (z_after - z0) / gap_init
        } else {
            100.0
        };
        if closed_pct > 1.0 {
            total_gap_closed_instances += 1;
        }

        eprintln!(
            "MIPLIB {fname:22} | z0={z0:14.4} -> z_cut={z_after:14.4} (opt={ref_obj:14.4}) | \
             gap_closed={closed_pct:6.2}% | applied={applied_total:3} \
             (FC={fc_total}, IB={ib_total}, SCG_base={scg_base_total}, SCG_tab={scg_tab_total})"
        );
    }

    assert!(
        total_gap_closed_instances >= 5,
        "expected meaningful root LP gap closure on >= 5 MIPLIB instances, got {total_gap_closed_instances}"
    );
}

#[test]
fn tableau_strong_cg_works_on_pure_binary_fractional_lp() {
    // Odd-cycle / set-packing fractional LP vertex where tableau rows have f0 = 0.5:
    //   x0 + x1 <= 1, x1 + x2 <= 1, x0 + x2 <= 1, min -(x0 + x1 + x2)
    // Optimal LP: x = (0.5, 0.5, 0.5), obj = -1.5; optimal IP: obj = -1.0.
    let mip = build_mip(
        &[
            vec![1.0, 1.0, 0.0],
            vec![0.0, 1.0, 1.0],
            vec![1.0, 0.0, 1.0],
        ],
        vec![RowSense::Le; 3],
        vec![1.0, 1.0, 1.0],
        vec![0.0; 3],
        vec![0.0; 3],
        vec![1.0; 3],
        vec![VarType::Binary; 3],
        vec![-1.0, -1.0, -1.0],
        Sense::Min,
    );
    let mut solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let sol = solver.solve();
    assert_eq!(sol.status, LpStatus::Optimal);
    let basis = solver.basis();
    let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip, &sol.primal, 10);
    let cuts = separate_strong_cg_tableau(
        &mip,
        &sol.primal,
        &basis,
        &tab_rows,
        &StrongCgConfig::default(),
    );
    assert!(!cuts.is_empty(), "expected tableau Strong CG cut on odd triangle");
    verify_cuts_exact_over_all_integer_assignments(&mip, &cuts, "odd_triangle_tab_scg");
    solver.add_cuts(&cuts);
    let sol2 = solver.solve();
    assert_eq!(sol2.status, LpStatus::Optimal);
    assert!((sol2.obj - (-1.0)).abs() < 1e-6, "expected 100% gap closure to -1.0, got {}", sol2.obj);
}

#[test]
fn demand_reverse_flow_cover_and_adversarial_edge_cases() {
    // 1. Demand / Reverse Flow Cover:
    //    y0 + y1 + y2 >= 10, 0 <= y_i <= 7 x_i, x_i binary.
    //    LP: y0=7, x0=1.0; y1=3, x1=3/7; y2=0, x2=0 -> S={0}, D_R=3 => x1 + x2 >= 1!
    let rows = vec![
        vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, -7.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, -7.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, -7.0],
    ];
    let mip_dem = build_mip(
        &rows,
        vec![RowSense::Ge, RowSense::Le, RowSense::Le, RowSense::Le],
        vec![10.0, 0.0, 0.0, 0.0],
        vec![0.0; 4],
        vec![0.0; 6],
        vec![7.0, 7.0, 7.0, 1.0, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        Sense::Min,
    );
    let x_dem = vec![7.0, 3.0, 0.0, 1.0, 3.0 / 7.0, 0.0];
    let cuts_dem = separate_flow_cover_cuts(&mip_dem, &x_dem, &FlowCoverConfig::default());
    assert!(
        !cuts_dem.is_empty(),
        "expected violated demand/reverse flow cover cut x1 + x2 >= 1"
    );
    verify_cuts_exact_over_all_integer_assignments(&mip_dem, &cuts_dem, "demand_flow_cover");

    // 2. Adversarial tiny-coefficient integer rounding in row implied bounds:
    //    1e-8 * x_int + 1e-8 * x_bin <= 1.000002e-8, x_int in {0, 1, 2}, x_bin in {0, 1}.
    //    Point (x_int=1, x_bin=1) has row violation 0.999998e-8 << FEAS_TOL (1e-7) so is feasible!
    let mip_tiny = build_mip(
        &[vec![1e-8, 1e-8]],
        vec![RowSense::Le],
        vec![1.000002e-8],
        vec![0.0],
        vec![0.0, 0.0],
        vec![2.0, 1.0],
        vec![VarType::Integer, VarType::Binary],
        vec![-1.0, -1.0],
        Sense::Min,
    );
    let cuts_tiny =
        separate_implied_bound_cuts(&mip_tiny, &[1.0, 0.5], None, &ImpliedBoundConfig::default());
    for c in &cuts_tiny {
        assert!(
            c.violation(&[1.0, 1.0]) <= 1e-6,
            "tiny-coeff implied bound cut {:?} cut off FEAS_TOL-feasible (1, 1)!",
            c
        );
    }

    // 3. Adversarial VUB with positive offset at x=0 (`y <= 1 + 10 x`) MUST NOT be treated
    //    as `0 <= y <= 10 x` (which would cut off feasible x=0, y=1)!
    let mip_off = build_mip(
        &[
            vec![1.0, 1.0, 0.0, 0.0],
            vec![1.0, 0.0, -5.0, 0.0],
            vec![0.0, 1.0, 0.0, -5.0],
        ],
        vec![RowSense::Le; 3],
        vec![6.0, 1.0, 0.0],
        vec![0.0; 3],
        vec![0.0; 4],
        vec![6.0, 5.0, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0; 4],
        Sense::Min,
    );
    let cuts_off =
        separate_flow_cover_cuts(&mip_off, &[4.0, 2.0, 0.6, 0.4], &FlowCoverConfig::default());
    verify_cuts_exact_over_all_integer_assignments(&mip_off, &cuts_off, "vub_positive_offset");

    // 4. Adversarial Strong CG boundary: `0.5 y0 + 0.5 y1 <= 1.5` (fj == f0 == 0.5 exact!).
    //    Point (3, 0) is feasible (1.5 <= 1.5); Strong CG must NOT assign p=1 to fj == f0!
    let mip_bnd = build_mip(
        &[vec![0.5, 0.5]],
        vec![RowSense::Le],
        vec![1.5],
        vec![0.0],
        vec![0.0, 0.0],
        vec![5.0, 5.0],
        vec![VarType::Integer, VarType::Integer],
        vec![-1.0, -1.0],
        Sense::Min,
    );
    let cuts_bnd =
        separate_strong_cg_base_rows(&mip_bnd, &[1.5, 1.5], None, &StrongCgConfig::default());
    verify_cuts_exact_over_all_integer_assignments(&mip_bnd, &cuts_bnd, "strong_cg_boundary_f0");

    // 5. Adversarial free continuous variable in flow row MUST NOT emit any invalid cut.
    let mip_free = build_mip(
        &[
            vec![1.0, 1.0, -1.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0, -5.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, -5.0],
        ],
        vec![RowSense::Le; 3],
        vec![6.0, 0.0, 0.0],
        vec![0.0; 3],
        vec![0.0, 0.0, f64::NEG_INFINITY, 0.0, 0.0],
        vec![5.0, 5.0, f64::INFINITY, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0; 5],
        Sense::Min,
    );
    let cuts_free = separate_flow_cover_cuts(
        &mip_free,
        &[5.0, 1.0, 0.0, 1.0, 0.2],
        &FlowCoverConfig::default(),
    );
    assert!(
        cuts_free.is_empty(),
        "free continuous variable in flow row must abort safely"
    );
}

#[test]
fn regression_strong_cg_catastrophic_cancellation_and_fma_residual_traps() {
    // Regression 1 (Bug #1 from adversarial audit):
    // 3-row power-of-2 (`mult = 1.0`) catastrophic cancellation in `run_cont_canceling_base_agg`:
    //   Row 0:  2*x0 + 1e16*s - 1e16*t + y1 <= 1
    //   Row 1: -y1 - 1.0*s + y2 <= 0
    //   Row 2: -y2 - 1e16*s + 1e16*t <= 0
    // Point x = [1, 1, 1, -1, 0] is 100% EXACTLY FEASIBLE!
    for unbounded_st in [false, true] {
        let upper = if unbounded_st {
            vec![1.0, f64::INFINITY, f64::INFINITY, 10.0, 10.0]
        } else {
            vec![1.0, 1.0, 1.0, 10.0, 10.0]
        };
        let vtypes = if unbounded_st {
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Integer,
                VarType::Continuous,
                VarType::Continuous,
            ]
        } else {
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
            ]
        };
        let mip1 = build_mip(
            &[
                vec![2.0, 1e16, -1e16, 1.0, 0.0],
                vec![0.0, -1.0, 0.0, -1.0, 1.0],
                vec![0.0, -1e16, 1e16, 0.0, -1.0],
            ],
            vec![RowSense::Le; 3],
            vec![1.0, 0.0, 0.0],
            vec![0.0; 3],
            vec![0.0, 0.0, 0.0, -10.0, -10.0],
            upper,
            vtypes,
            vec![-1.0, 0.0, 0.0, 0.0, 0.0],
            Sense::Min,
        );
        let feas1 = [1.0, 1.0, 1.0, -1.0, 0.0];
        let x_lp1 = [0.5, 0.0, 0.0, 0.0, 0.0];
        let cuts1 =
            separate_strong_cg_base_rows(&mip1, &x_lp1, None, &StrongCgConfig::default());
        for c in &cuts1 {
            assert!(
                c.violation(&feas1) <= 1e-6,
                "Bug #1 regression (unbounded_st={unbounded_st}): cut {:?} cut off feasible {:?}!",
                c,
                feas1
            );
        }
    }

    // Also test scaled-down 3-row cancellation (1e11 instead of 1e16, below 1e12 cap!)
    // so TwoSum recovery + agg_inexact compensation is directly exercised!
    let mip1_scaled = build_mip(
        &[
            vec![2.0, 1e11, -1e11, 1.0, 0.0],
            vec![0.0, -1.0, 0.0, -1.0, 1.0],
            vec![0.0, -1e11, 1e11, 0.0, -1.0],
        ],
        vec![RowSense::Le; 3],
        vec![1.0, 0.0, 0.0],
        vec![0.0; 3],
        vec![0.0, 0.0, 0.0, -10.0, -10.0],
        vec![1.0, 1.0, 1.0, 10.0, 10.0],
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
        ],
        vec![-1.0, 0.0, 0.0, 0.0, 0.0],
        Sense::Min,
    );
    let feas1 = [1.0, 1.0, 1.0, -1.0, 0.0];
    let cuts1_s = separate_strong_cg_base_rows(
        &mip1_scaled,
        &[0.5, 0.0, 0.0, 0.0, 0.0],
        None,
        &StrongCgConfig::default(),
    );
    for c in &cuts1_s {
        assert!(
            c.violation(&feas1) <= 1e-6,
            "Bug #1 scaled regression: cut {:?} cut off feasible {:?}!",
            c,
            feas1
        );
    }

    // Regression 2 (Bug #2 from adversarial audit):
    // Single-row `separate_base_with_policy` catastrophic cancellation via VLB/VUB substitution:
    //   Row 0: 2*x0 + 1e16*y1 - 1.0*x1 - 1e16*y2 <= 1
    //   Row 1: y1 - x1 >= 0  (VLB y1 >= x1)
    //   Row 2: y2 - x1 <= 0  (VUB y2 <= x1)
    // Point x = [1, 1, 1, 1] is 100% EXACTLY FEASIBLE!
    for big in [1e16_f64, 1e11_f64] {
        let mip2 = build_mip(
            &[
                vec![2.0, -1.0, big, -big],
                vec![0.0, -1.0, 1.0, 0.0],
                vec![0.0, -1.0, 0.0, 1.0],
            ],
            vec![RowSense::Le, RowSense::Ge, RowSense::Le],
            vec![1.0, 0.0, 0.0],
            vec![0.0; 3],
            vec![0.0; 4],
            vec![1.0; 4],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
            ],
            vec![-1.0, 0.0, 0.0, 0.0],
            Sense::Min,
        );
        let mut cfg2 = StrongCgConfig::default();
        cfg2.max_agg_rows = 1;
        let feas2 = [1.0, 1.0, 1.0, 1.0];
        let cuts2 = separate_strong_cg_base_rows(&mip2, &[0.5, 0.0, 0.0, 0.0], None, &cfg2);
        for c in &cuts2 {
            assert!(
                c.violation(&feas2) <= 1e-6,
                "Bug #2 regression (big={big}): cut {:?} cut off feasible {:?}!",
                c,
                feas2
            );
        }
    }

    // Regression 3 (Bug #3 from adversarial audit):
    // `merge_tableau_terms` FMA residual trap on an unbounded continuous non-basic variable:
    //   a = 1e8 + 1.0, b = -a / 3.0 -> 1.0 * a + 3.0 * b == 0.0 in f64 while exact FMA
    //   residual is -3.725290298461914e-9 < 0!
    //   Tableau row 0: x0 + a * y_c + 0.5 * x2 = 0.25
    //   Tableau row 1: x1 + b * y_c + 0.0 * x2 = 0.08333333333333333
    //   Combined (m1=1, m2=3): x0 + 3*x1 + (-3.725e-9)*y_c + 0.5*x2 = 0.5
    //   Feasible point with huge y_c = 1e9, x2 = 0:
    //     Row 0: x0 + (1e8 + 1)*1e9 = 0.25 -> pick integer x0, x1 directly satisfying both rows!
    let a = 1e8_f64 + 1.0;
    let b = -a / 3.0;
    let exact_res = b.mul_add(3.0, a);
    assert!(exact_res < 0.0 && (a + 3.0 * b) == 0.0);

    // Construct MIP with exact equality rows matching those tableau rows and unbounded y_c >= 0:
    //   x0 + a * y_c + 0.5 * x2 = 0.25
    //   x1 + b * y_c            = 0.25 / 3.0  (Wait: choose exact rational RHS = 0.25, 0.25/3?
    //   Even cleaner: pick x2 = 0, y_c = 3.0 / (-exact_res) -> x0 + 3*x1 + exact_res * y_c = 0.5
    //   => x0 + 3*x1 = 0.5 + 3.0 = 3.5? No, pick y_c = 0.5 / (-exact_res) => x0 + 3*x1 = 1 (integer!).
    let y_c_feas = 0.5 / (-exact_res);
    // Construct a synthetic Basis & TableauRow directly for `generate_from_tableau`!
    // Variables: x0 (Int, Basic, free), x1 (Int, Basic, free), x2 (Int, AtLower=0), y_c (Cont, AtLower=0, upper=+inf).
    // Row 0: x0 + a * y_c + 0.5 * x2 == 0.25
    // Row 1: x1 + b * y_c            == 0.08333333333333333 (1/12, so 1*0.25 + 3*(1/12) = 0.5!)
    let mip3 = build_mip(
        &[vec![1.0, 0.0, 0.5, a], vec![0.0, 1.0, 0.0, b]],
        vec![RowSense::Eq, RowSense::Eq],
        vec![0.25, 1.0 / 12.0],
        vec![0.0, 0.0],
        vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 0.0],
        vec![f64::INFINITY, f64::INFINITY, 10.0, f64::INFINITY],
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
        ],
        vec![0.0, 0.0, 1.0, 1.0],
        Sense::Min,
    );
    let x_lp3 = vec![0.25, 1.0 / 12.0, 0.0, 0.0];
    let basis3 = nm_core::Basis {
        col_status: vec![
            nm_core::BasisStatus::Basic,
            nm_core::BasisStatus::Basic,
            nm_core::BasisStatus::AtLower,
            nm_core::BasisStatus::AtLower,
        ],
        row_status: vec![nm_core::BasisStatus::Fixed, nm_core::BasisStatus::Fixed],
        basic_vars: vec![0, 1],
    };
    let tr0 = TableauRow::new(0, 0.25, vec![2, 3], vec![0.5, a]);
    let tr1 = TableauRow::new(1, 1.0 / 12.0, vec![3], vec![b]);

    let cuts3 = separate_strong_cg_tableau(
        &mip3,
        &x_lp3,
        &basis3,
        &[tr0, tr1],
        &StrongCgConfig::default(),
    );
    // For ANY cut emitted, verify it does NOT cut off the exact feasible integer point
    // with x2 = 0, y_c = y_c_feas (where x0 + 3*x1 == 1 is integer, and x0, x1 are chosen
    // to satisfy row 0 and row 1; specifically for any x2=0, the combined row has x0+3*x1 = 1
    // so if a cut omits y_c and says x2 >= 1 it would cut off (x0, x1, x2=0, y_c=y_c_feas)!).
    let x0_f = (0.25 - a * y_c_feas).round();
    let x1_f = (1.0 / 12.0 - b * y_c_feas).round();
    let feas3 = [x0_f, x1_f, 0.0, y_c_feas];
    for c in &cuts3 {
        assert!(
            c.violation(&feas3) <= 1e-5,
            "Bug #3 FMA residual regression: cut {:?} omitted negative residual on unbounded y_c and violated at {:?}!",
            c,
            feas3
        );
    }
}

#[test]
fn flow_cover_multi_node_vub_cutset_k2_to_k6_and_cancellation_traps() {
    // 1. 4-node directed fixed-charge chain (k = 4 rows) where EVERY arc has a binary VUB!
    //    Node 0: y_01 - y_in0 - y_in1 = 0     (transshipment)
    //    Node 1: y_12 - y_01          = -1    (demand 1)
    //    Node 2: y_23 - y_12          = -1    (demand 1)
    //    Node 3:      - y_23          = -2    (demand 2)
    //    Sum of nodes {0, 1, 2, 3}: -(y_in0 + y_in1) = -4 => y_in0 + y_in1 >= 4!
    //    VUBs: EVERY arc y_e <= 3 * x_e (so ALL 5 continuous arcs have VUBs!).
    //    At LP: y_in0=2, y_in1=2, y_01=4? Wait: cap=3 on internal arcs? Give internal arcs cap=5
    //    and entry arcs cap=3:
    //    y_in0 <= 3 x0, y_in1 <= 3 x1, y_01 <= 5 x2, y_12 <= 5 x3, y_23 <= 5 x4.
    //    LP: y_in0 = 2 (x0=2/3), y_in1 = 2 (x1=2/3), y_01 = 4 (x2=0.8), y_12 = 3 (x3=0.6), y_23 = 2 (x4=0.4).
    //    4-node cut-set {0,1,2,3}: y_in0 + y_in1 >= 4 with u=3 => x0 + x1 >= ceil(4/3) = 2!
    //    At LP: x0 + x1 = 4/3 = 1.333 < 2 => VIOLATED by 0.667!
    //    Cols: 0..5 continuous (y_in0, y_in1, y_01, y_12, y_23), 5..10 binary (x0..x4).
    let mut rows = vec![
        // Flow conservation equalities
        vec![-1.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        // VUBs on EVERY continuous arc
        vec![1.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -5.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -5.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -5.0],
    ];
    let senses = vec![
        RowSense::Eq,
        RowSense::Eq,
        RowSense::Eq,
        RowSense::Eq,
        RowSense::Le,
        RowSense::Le,
        RowSense::Le,
        RowSense::Le,
        RowSense::Le,
    ];
    let rhs = vec![0.0, -1.0, -1.0, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let mip = build_mip(
        &rows,
        senses,
        rhs,
        vec![0.0; 9],
        vec![0.0; 10],
        vec![3.0, 3.0, 5.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
        ],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        Sense::Min,
    );
    let x_lp = vec![2.0, 2.0, 4.0, 3.0, 2.0, 2.0 / 3.0, 2.0 / 3.0, 0.8, 0.6, 0.4];
    let mut fc = FlowCoverGenerator::with_defaults();
    let cuts = fc.generate(&mip, &x_lp, None, None, None, None);
    assert!(
        fc.stats.agg_rows_examined > 0,
        "VUB-arc multi-node aggregation must examine aggregated cut-sets when all arcs have VUBs!"
    );
    assert!(
        !cuts.is_empty(),
        "expected violated multi-node cut-set flow cover cut on 4-node VUB-arc chain"
    );
    // Verify cut actually tightens the LP and cuts off (x0=2/3, x1=2/3) while keeping all valid integer solutions!
    let n_feas = verify_cuts_exact_over_all_integer_assignments(&mip, &cuts, "k4_vub_chain");
    assert!(n_feas > 0);

    // 2. 1e16 cancellation trap inside FlowCoverGenerator multi-row (k = 3) chain with unbounded vars!
    rows = vec![
        vec![1.0, 1.0, 1e16, -1e16, 1.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, -1.0, 0.0, -1.0, 1.0, 0.0, 0.0],
        vec![0.0, 0.0, -1e16, 1e16, 0.0, -1.0, 0.0, 0.0],
        vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0, 0.0],
        vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0],
    ];
    for unbounded in [false, true] {
        let u_st = if unbounded { f64::INFINITY } else { 1.0 };
        let mip_trap = build_mip(
            &rows,
            vec![RowSense::Le; 5],
            vec![3.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0; 5],
            vec![0.0, 0.0, 0.0, 0.0, -10.0, -10.0, 0.0, 0.0],
            vec![5.0, 5.0, u_st, u_st, 10.0, 10.0, 1.0, 1.0],
            vec![
                VarType::Continuous,
                VarType::Continuous,
                VarType::Integer,
                VarType::Integer,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Binary,
                VarType::Binary,
            ],
            vec![0.0; 8],
            Sense::Min,
        );
        // Exact feasible point: y0=3, y1=1, s=1, t=1, u1=-1, u2=0, x0=1, x1=1!
        // Row 0: 3 + 1 + 1e16 - 1e16 - 1 = 3 <= 3
        // Row 1: -1 - (-1) + 0 = 0 <= 0
        // Row 2: -1e16 + 1e16 - 0 = 0 <= 0
        let feas = [3.0, 1.0, 1.0, 1.0, -1.0, 0.0, 1.0, 1.0];
        let x_lp_trap = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.0];
        let cuts_trap =
            separate_flow_cover_cuts(&mip_trap, &x_lp_trap, &FlowCoverConfig::default());
        for c in &cuts_trap {
            assert!(
                c.violation(&feas) <= 1e-6,
                "FlowCover 1e16 cancellation trap (unbounded={unbounded}): cut {:?} violated feasible {:?}!",
                c,
                feas
            );
        }
    }

    // 3. Random brute-force soundness audit over 80 fixed-charge multi-node network & chain MILPs
    //    (k = 2..6 chains, ALL arcs with binary VUBs, non-binary VUBs, and unbounded continuous vars!).
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xCAFE_BABE_2026_4B01);
    let mut total_cuts = 0usize;
    let mut total_feas_verified = 0usize;
    let mut instances_with_cuts = 0usize;

    for inst in 0..80 {
        let n_nodes = rng.gen_range_usize(3, 6); // 3 to 6 connected nodes!
        let n_arcs = rng.gen_range_usize(n_nodes, n_nodes + 3).min(7);
        let n_cols = 2 * n_arcs; // 0..n_arcs continuous flow, n_arcs..2*n_arcs binary or general int
        let mut r_mat: Vec<Vec<f64>> = Vec::new();
        let mut r_sense: Vec<RowSense> = Vec::new();
        let mut r_rhs: Vec<f64> = Vec::new();

        // Build connected flow-conservation rows (chain + random chords)
        let mut node_rows = vec![vec![0.0; n_cols]; n_nodes];
        for e in 0..n_arcs {
            if e < n_nodes - 1 {
                // Spanning path edge e -> e+1
                node_rows[e][e] = -1.0;
                node_rows[e + 1][e] = 1.0;
            } else if e == n_nodes - 1 {
                // External supply into node 0
                node_rows[0][e] = 1.0;
            } else {
                // Random chord u -> v (or external entry)
                let u = rng.next_usize(n_nodes);
                let v = rng.next_usize(n_nodes);
                if u != v {
                    node_rows[u][e] = -1.0;
                    node_rows[v][e] = 1.0;
                } else {
                    node_rows[u][e] = 1.0;
                }
            }
        }
        for i in 0..n_nodes {
            if node_rows[i].iter().all(|&v| v == 0.0) {
                continue;
            }
            let b = (rng.next_usize(9) as i64 - 4) as f64;
            r_mat.push(node_rows[i].clone());
            r_sense.push(match rng.next_usize(3) {
                0 => RowSense::Eq,
                1 => RowSense::Le,
                _ => RowSense::Ge,
            });
            r_rhs.push(b);
        }

        let mut lower = vec![0.0; n_cols];
        let mut upper = vec![0.0; n_cols];
        let mut vtypes = vec![VarType::Continuous; n_cols];
        let mut obj = vec![0.0; n_cols];

        for e in 0..n_arcs {
            let cap = rng.gen_range_usize(2, 7) as f64;
            let non_bin_vub = inst % 5 == 0 && e == 0;
            let unbounded_cont = inst % 7 == 0 && e == n_arcs - 1;
            lower[e] = 0.0;
            upper[e] = if unbounded_cont { f64::INFINITY } else { cap };
            vtypes[e] = VarType::Continuous;
            obj[e] = rng.gen_range_f64(0.0, 0.5);

            let bcol = n_arcs + e;
            lower[bcol] = 0.0;
            upper[bcol] = if non_bin_vub { 2.0 } else { 1.0 };
            vtypes[bcol] = if non_bin_vub {
                VarType::Integer
            } else {
                VarType::Binary
            };
            obj[bcol] = rng.gen_range_f64(1.0, 10.0);

            if !unbounded_cont {
                let mut vub_row = vec![0.0; n_cols];
                vub_row[e] = 1.0;
                vub_row[bcol] = -cap;
                r_mat.push(vub_row);
                r_sense.push(RowSense::Le);
                r_rhs.push(0.0);
            }
        }

        let m = r_mat.len();
        let mip_rand = build_mip(
            &r_mat,
            r_sense,
            r_rhs,
            vec![0.0; m],
            lower,
            upper,
            vtypes,
            obj,
            Sense::Min,
        );
        let Ok(mut solver) = DualSimplexSolver::new(&mip_rand.lp, DualSimplexConfig::default())
        else {
            continue;
        };
        let sol = solver.solve();
        if sol.status != LpStatus::Optimal {
            continue;
        }
        let mut fc_gen = FlowCoverGenerator::with_defaults();
        let fc_cuts = fc_gen.generate(&mip_rand, &sol.primal, Some(&sol.dual), None, None, None);
        let mir_cuts = nm_cuts_gmi::generate_mir_cuts(
            &mip_rand,
            &sol.primal,
            Some(&sol.dual),
            nm_cuts_gmi::MirConfig::default(),
        );
        let mut all_cuts = fc_cuts;
        all_cuts.extend(mir_cuts);
        if !all_cuts.is_empty() {
            instances_with_cuts += 1;
            total_cuts += all_cuts.len();
            total_feas_verified += verify_cuts_exact_over_all_integer_assignments(
                &mip_rand,
                &all_cuts,
                &format!("rand_network_k6_{inst}"),
            );
        }
    }
    eprintln!(
        "Multi-node VUB network audit PASSED (0 violations): instances_with_cuts={instances_with_cuts}, \
         total_cuts={total_cuts}, feasible_int_configs_verified={total_feas_verified}"
    );
    assert!(instances_with_cuts >= 10);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn wave4b_miplib2017_full_root_lp_gap_closure_and_ta1_uum_audit() {
    use std::time::Instant;

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let miplib_dir = manifest_dir.join("..").join("..").join("bench").join("miplib");

    let benchmarks: &[(&str, f64)] = &[
        ("sp150x300d.mps.gz", 69.0),
        ("p200x1188c.mps.gz", 15_078.0),
        ("tr12-30.mps.gz", 130_596.0),
        ("beasleyC3.mps.gz", 754.0),
        ("pg5_34.mps.gz", -14_339.35345),
        ("mik-250-20-75-4.mps.gz", -52_301.0),
        ("timtab1.mps.gz", 764_772.0),
        ("ta1-UUM.mps.gz", 7_518_328.2),
    ];

    for &(fname, ref_obj) in benchmarks {
        let path = miplib_dir.join(fname);
        if !path.exists() {
            continue;
        }
        let mps = MpsProblem::from_file(&path).expect("parse MPS");
        let mip = mps_to_mip(&mps);

        let mut solver =
            DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).expect("dual init");
        let sol0 = solver.solve();
        assert_eq!(sol0.status, LpStatus::Optimal, "{fname}: root LP failed");
        let z0 = sol0.obj;

        let mut p_cfg = ProbingConfig::default();
        p_cfg.max_candidates = 400;
        p_cfg.max_total_prop_steps = 300_000;
        p_cfg.max_rounds = 1;
        let probing = probe_problem(&mip, &p_cfg);

        let mut pool_cfg = CutPoolConfig::default();
        pool_cfg.max_cuts_per_round = 100;
        let mut pool = CutPool::new(mip.n_cols(), pool_cfg);

        let mut gmi_cfg = nm_cuts_gmi::GmiConfig::default();
        gmi_cfg.logical_convention = LogicalConvention::Activity;
        let mut gmi_gen = nm_cuts_gmi::GmiGenerator::new(gmi_cfg);
        let mut mir_gen = nm_cuts_gmi::MirGenerator::with_defaults();
        let mut adv_cfg = AdvCutConfig::all_enabled();
        adv_cfg.strong_cg.logical_convention = LogicalConvention::Activity;

        let mut cur_sol = sol0;
        let mut gmi_total = 0usize;
        let mut mir_total = 0usize;
        let mut fc_total = 0usize;
        let mut applied_total = 0usize;
        let mut fc_ms_total = 0.0_f64;
        let mut mir_ms_total = 0.0_f64;

        for round in 0..12 {
            let mut batch_cands: Vec<Cut> = Vec::new();
            let dual_slice = if cur_sol.dual.len() >= mip.n_rows() {
                Some(&cur_sol.dual[..mip.n_rows()])
            } else {
                None
            };

            // GMI on round 0 (when solver row count matches mip.n_rows())
            if solver.n_rows() == mip.n_rows() {
                let basis = solver.basis();
                let tab_rows = extract_gmi_tableau_rows(&mut solver, &mip, &cur_sol.primal, 64);
                let gmi_cuts =
                    gmi_gen.generate_from_tableau(&mip, &cur_sol.primal, &basis, &tab_rows);
                gmi_total += gmi_cuts.len();
                batch_cands.extend(gmi_cuts);
            }

            let t_mir = Instant::now();
            let mir_cuts = mir_gen.generate(&mip, &cur_sol.primal, dual_slice, None);
            mir_ms_total += t_mir.elapsed().as_secs_f64() * 1000.0;
            mir_total += mir_cuts.len();
            batch_cands.extend(mir_cuts);

            let t_fc = Instant::now();
            let mut fc_gen = FlowCoverGenerator::new(adv_cfg.flow_cover);
            let fc_cuts = fc_gen.generate(
                &mip,
                &cur_sol.primal,
                dual_slice,
                None,
                Some(&probing.lifted_bounds),
                Some(&probing.impl_graph),
            );
            fc_ms_total += t_fc.elapsed().as_secs_f64() * 1000.0;
            fc_total += fc_cuts.len();
            batch_cands.extend(fc_cuts);

            // Also run ImplBound + StrongCG
            let mut adv_rest = adv_cfg.clone();
            adv_rest.enable_flow_cover = false;
            let basis_opt = if solver.n_rows() == mip.n_rows() {
                Some(solver.basis())
            } else {
                None
            };
            let tab_rows = if solver.n_rows() == mip.n_rows() {
                extract_gmi_tableau_rows(&mut solver, &mip, &cur_sol.primal, 48)
            } else {
                Vec::new()
            };
            let ctx = AdvCutContext {
                dual: dual_slice,
                basis: basis_opt.as_ref(),
                tableau_rows: if tab_rows.is_empty() {
                    None
                } else {
                    Some(&tab_rows)
                },
                probing: Some(&probing),
                extra_vbounds: None,
            };
            let (other_cuts, _) = separate_advanced_cuts(&mip, &cur_sol.primal, &ctx, &adv_rest);
            batch_cands.extend(other_cuts);

            if batch_cands.is_empty() {
                break;
            }
            pool.add_cuts(batch_cands);
            let selected = pool.select_cuts(
                &cur_sol.primal,
                &mip.lp.obj,
                &mip.var_types,
                None,
                100,
            );
            if selected.is_empty() {
                break;
            }
            let batch: Vec<Cut> = selected.into_iter().map(|s| s.cut).collect();
            applied_total += solver.add_cuts(&batch);
            let prev_obj = cur_sol.obj;
            cur_sol = solver.solve();
            assert_eq!(
                cur_sol.status,
                LpStatus::Optimal,
                "{fname}: LP became non-optimal at round {round}!"
            );
            if round >= 3 && (cur_sol.obj - prev_obj).abs() <= 1e-6 * (1.0 + prev_obj.abs()) {
                break;
            }
        }

        let z_after = cur_sol.obj;
        let overshoot_tol = 1e-4 * (1.0 + ref_obj.abs());
        assert!(
            z_after <= ref_obj + overshoot_tol,
            "{fname}: INVALID CUTS OVERSHOT OPTIMUM! z_after={z_after} > ref_obj={ref_obj}"
        );

        let gap_init = (ref_obj - z0).max(0.0);
        let closed_pct = if gap_init > 1e-6 {
            100.0 * (z_after - z0) / gap_init
        } else {
            100.0
        };
        eprintln!(
            "W4B {fname:22} | z0={z0:12.2} -> z_cut={z_after:12.2} (opt={ref_obj:12.2}) | \
             closed={closed_pct:6.2}% | applied={applied_total:4} (GMI={gmi_total}, MIR={mir_total}, FC={fc_total}) | \
             fc_ms={fc_ms_total:5.1} mir_ms={mir_ms_total:5.1}"
        );

        if fname == "ta1-UUM.mps.gz" {
            assert!(
                applied_total > 0,
                "ta1-UUM must no longer produce 0 cuts!"
            );
        }
    }
}
