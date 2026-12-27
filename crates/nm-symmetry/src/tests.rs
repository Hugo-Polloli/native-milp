//! Rigorous soundness and performance test suite for `nm-symmetry`.
//!
//! Verifies:
//! 1. Zero false symmetries on every field (obj, lower, upper, var_type, row_sense, rhs,
//!    range_val with positive/negative signs, matrix coefficients, asymmetric topology).
//! 2. Exact automorphism verification on every discovered generator across pigeonhole,
//!    bin packing, graph coloring, identical-machine scheduling, cyclic graphs, and
//!    general non-packing binary symmetries (both Sense::Min and Sense::Max).
//! 3. Exact optimal objective preservation AND dramatic feasible-set reduction from static
//!    lex-leader and Kaibel-Pfetsch packing/partitioning orbitope cuts (via exact enumeration
//!    and exact branch-and-bound).
//! 4. Exact optimal objective preservation AND dramatic B&B node reduction from dynamic
//!    orbital fixing (both fast generator-subset mode and exact setwise-stabilizer mode).
//! 5. Fast early exit (< 2 ms) on asymmetric random MILPs.

use std::time::Instant;

use nm_core::{
    CscMatrix, Cut, LpProblem, MipProblem, RowSense, Sense, Triplet, VarType, Xoshiro256PlusPlus,
    FEAS_TOL,
};

use crate::{
    analyze_symmetries, detect_symmetries, generate_static_breaking, verify_automorphism,
    verify_full_permutation, BreakingConfig, OrbitalFixer, SymmetryConfig,
};

// ---------------------------------------------------------------------------
// Exact Test Oracles (Brute-Force Binary Enumerator & Exact Binary B&B)
// ---------------------------------------------------------------------------

fn is_primal_feasible_with_cuts(mip: &MipProblem, x: &[f64], cuts: &[Cut]) -> bool {
    let n = mip.n_cols();
    for j in 0..n {
        if x[j] < mip.lp.lower[j] - FEAS_TOL || x[j] > mip.lp.upper[j] + FEAS_TOL {
            return false;
        }
    }
    let acts = mip.lp.eval_row_activities(x);
    for (i, &act) in acts.iter().enumerate() {
        let (lo, hi) = mip.lp.row_bounds(i);
        if act < lo - FEAS_TOL || act > hi + FEAS_TOL {
            return false;
        }
    }
    for cut in cuts {
        if cut.violation(x) > FEAS_TOL {
            return false;
        }
    }
    true
}

/// Exhaustively enumerates all `{0, 1}^n` solutions for pure binary MILPs (`n <= 20`).
/// Returns `(feasible_count, best_opt_obj, best_solution)`.
fn brute_force_binary_mip(mip: &MipProblem, cuts: &[Cut]) -> (usize, Option<f64>, Option<Vec<f64>>) {
    let n = mip.n_cols();
    assert!(n <= 20, "brute_force_binary_mip only for n <= 20");
    assert!(mip.var_types.iter().all(|&t| t == VarType::Binary));

    let mut count = 0usize;
    let mut best_obj: Option<f64> = None;
    let mut best_x: Option<Vec<f64>> = None;
    let mut x = vec![0.0; n];

    for mask in 0u32..(1u32 << n) {
        for j in 0..n {
            x[j] = if ((mask >> j) & 1) != 0 { 1.0 } else { 0.0 };
        }
        if is_primal_feasible_with_cuts(mip, &x, cuts) {
            count += 1;
            let obj = mip.lp.eval_obj(&x);
            let better = match best_obj {
                None => true,
                Some(b) => match mip.lp.sense {
                    Sense::Min => obj < b - 1e-9,
                    Sense::Max => obj > b + 1e-9,
                },
            };
            if better {
                best_obj = Some(obj);
                best_x = Some(x.clone());
            }
        }
    }

    (count, best_obj, best_x)
}

/// Simple exact recursive Branch-and-Bound for pure binary MILPs (using interval constraint
/// propagation for pruning) to test dynamic Orbital Fixing end-to-end on real B&B trees!
///
/// Tracks `branch_ones` (only 1-branches) and `branch_zeros` (only 0-branches) separately from
/// `fixed` (which also includes orbital/bound propagations), obeying Ostrowski et al. (2011).
fn solve_binary_bnb(
    mip: &MipProblem,
    fixer: Option<&OrbitalFixer>,
    use_exact_stabilizer: bool,
    config: &SymmetryConfig,
) -> (usize, Option<f64>) {
    let n = mip.n_cols();
    let csr = mip.lp.csc.to_csr();
    let row_bounds: Vec<(f64, f64)> = (0..mip.n_rows()).map(|i| mip.lp.row_bounds(i)).collect();

    struct State<'a> {
        mip: &'a MipProblem,
        csr: &'a nm_core::CsrMatrix,
        row_bounds: &'a [(f64, f64)],
        fixer: Option<&'a OrbitalFixer>,
        use_exact: bool,
        config: &'a SymmetryConfig,
        nodes: usize,
        best_obj: Option<f64>,
    }

    fn dfs(
        st: &mut State<'_>,
        lb: &mut [u8],
        ub: &mut [u8],
        branch_ones: &mut Vec<u32>,
        branch_zeros: &mut Vec<u32>,
    ) {
        st.nodes += 1;
        let n = st.mip.n_cols();

        // Check linear feasibility bounds of every row under [lb, ub].
        for i in 0..st.mip.n_rows() {
            let (cols, vals) = st.csr.row(i);
            let mut min_act = 0.0;
            let mut max_act = 0.0;
            for (&c, &a) in cols.iter().zip(vals.iter()) {
                let ci = c as usize;
                if a >= 0.0 {
                    min_act += a * (lb[ci] as f64);
                    max_act += a * (ub[ci] as f64);
                } else {
                    min_act += a * (ub[ci] as f64);
                    max_act += a * (lb[ci] as f64);
                }
            }
            let (rlo, rhi) = st.row_bounds[i];
            if max_act < rlo - FEAS_TOL || min_act > rhi + FEAS_TOL {
                return;
            }
        }

        // Apply dynamic orbital fixing at this node using ONLY branch_ones and branch_zeros!
        let mut undo_ub: Vec<usize> = Vec::new();
        if let Some(fixer) = st.fixer {
            if !branch_zeros.is_empty() {
                let res = if st.use_exact {
                    fixer.fix_exact(st.mip, branch_ones, branch_zeros, st.config)
                } else {
                    fixer.fix(branch_ones, branch_zeros)
                };
                if res.infeasible {
                    return;
                }
                for v in res.fixed_to_zero {
                    let vi = v as usize;
                    if lb[vi] == 1 {
                        // Contradiction: variable fixed to 1 cannot be fixed to 0 -> prune!
                        for idx in undo_ub {
                            ub[idx] = 1;
                        }
                        return;
                    }
                    if ub[vi] == 1 {
                        ub[vi] = 0;
                        undo_ub.push(vi);
                    }
                }
            }
        }

        // Re-check row bounds after orbital fixings.
        if !undo_ub.is_empty() {
            let mut feas = true;
            for i in 0..st.mip.n_rows() {
                let (cols, vals) = st.csr.row(i);
                let mut min_act = 0.0;
                let mut max_act = 0.0;
                for (&c, &a) in cols.iter().zip(vals.iter()) {
                    let ci = c as usize;
                    if a >= 0.0 {
                        min_act += a * (lb[ci] as f64);
                        max_act += a * (ub[ci] as f64);
                    } else {
                        min_act += a * (ub[ci] as f64);
                        max_act += a * (lb[ci] as f64);
                    }
                }
                let (rlo, rhi) = st.row_bounds[i];
                if max_act < rlo - FEAS_TOL || min_act > rhi + FEAS_TOL {
                    feas = false;
                    break;
                }
            }
            if !feas {
                for idx in undo_ub {
                    ub[idx] = 1;
                }
                return;
            }
        }

        // Pick first unfixed variable.
        let mut branch_var = None;
        for j in 0..n {
            if lb[j] < ub[j] {
                branch_var = Some(j);
                break;
            }
        }

        if let Some(j) = branch_var {
            // Left branch: x_j = 1.
            lb[j] = 1;
            branch_ones.push(j as u32);
            dfs(st, lb, ub, branch_ones, branch_zeros);
            branch_ones.pop();
            lb[j] = 0;

            // Right branch: x_j = 0.
            ub[j] = 0;
            branch_zeros.push(j as u32);
            dfs(st, lb, ub, branch_ones, branch_zeros);
            branch_zeros.pop();
            ub[j] = 1;
        } else {
            // Leaf: evaluate exact feasible solution.
            let x: Vec<f64> = lb.iter().map(|&v| v as f64).collect();
            let obj = st.mip.lp.eval_obj(&x);
            let better = match st.best_obj {
                None => true,
                Some(b) => match st.mip.lp.sense {
                    Sense::Min => obj < b - 1e-9,
                    Sense::Max => obj > b + 1e-9,
                },
            };
            if better {
                st.best_obj = Some(obj);
            }
        }

        for idx in undo_ub {
            ub[idx] = 1;
        }
    }

    let mut lb: Vec<u8> = (0..n)
        .map(|j| if mip.lp.lower[j] > 0.5 { 1 } else { 0 })
        .collect();
    let mut ub: Vec<u8> = (0..n)
        .map(|j| if mip.lp.upper[j] < 0.5 { 0 } else { 1 })
        .collect();
    let mut branch_ones = Vec::new();
    let mut branch_zeros = Vec::new();

    let mut st = State {
        mip,
        csr: &csr,
        row_bounds: &row_bounds,
        fixer,
        use_exact: use_exact_stabilizer,
        config,
        nodes: 0,
        best_obj: None,
    };
    dfs(&mut st, &mut lb, &mut ub, &mut branch_ones, &mut branch_zeros);
    (st.nodes, st.best_obj)
}

// ---------------------------------------------------------------------------
// Benchmark Instance Builders
// ---------------------------------------------------------------------------

/// Pigeonhole MILP: `p` pigeons into `q` holes.
/// Variables `x_{i, h}` at index `i * q + h` (`Binary`).
/// Constraints:
/// - Each pigeon in exactly 1 hole: `sum_h x_{i, h} == 1`
/// - Each hole holds at most 1 pigeon: `sum_i x_{i, h} <= 1`
fn build_pigeonhole(p: usize, q: usize) -> MipProblem {
    let n_cols = p * q;
    let n_rows = p + q;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(n_rows);
    let mut rhs = Vec::with_capacity(n_rows);

    for i in 0..p {
        for h in 0..q {
            triplets.push(Triplet::new(i as u32, (i * q + h) as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    for h in 0..q {
        for i in 0..p {
            triplets.push(Triplet::new((p + h) as u32, (i * q + h) as u32, 1.0));
        }
        row_sense.push(RowSense::Le);
        rhs.push(1.0);
    }

    let csc = CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap();
    let lp = LpProblem {
        name: format!("pigeonhole_{p}_{q}"),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0; n_cols],
        lower: vec![0.0; n_cols],
        upper: vec![1.0; n_cols],
        row_sense,
        rhs,
        range_val: vec![0.0; n_rows],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap()
}

/// Bin Packing MILP: items with weights `weights` into `n_bins` identical bins of capacity `cap`.
/// Variables:
/// - `y_b` at `0..n_bins` (bin open indicator, obj = 1.0)
/// - `x_{i, b}` at `n_bins + i * n_bins + b` (item `i` assigned to bin `b`, obj = 0.0)
/// Constraints:
/// - Each item assigned to exactly 1 bin: `sum_b x_{i, b} == 1`
/// - Bin capacity: `sum_i weights[i] * x_{i, b} - cap * y_b <= 0`
fn build_bin_packing(weights: &[f64], n_bins: usize, cap: f64) -> MipProblem {
    let n_items = weights.len();
    let n_cols = n_bins + n_items * n_bins;
    let n_rows = n_items + n_bins;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(n_rows);
    let mut rhs = Vec::with_capacity(n_rows);

    for i in 0..n_items {
        for b in 0..n_bins {
            let x_col = n_bins + i * n_bins + b;
            triplets.push(Triplet::new(i as u32, x_col as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    for b in 0..n_bins {
        let r = n_items + b;
        triplets.push(Triplet::new(r as u32, b as u32, -cap));
        for i in 0..n_items {
            let x_col = n_bins + i * n_bins + b;
            triplets.push(Triplet::new(r as u32, x_col as u32, weights[i]));
        }
        row_sense.push(RowSense::Le);
        rhs.push(0.0);
    }

    let mut obj = vec![0.0; n_cols];
    for b in 0..n_bins {
        obj[b] = 1.0;
    }

    let csc = CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap();
    let lp = LpProblem {
        name: format!("bin_packing_{n_items}_{n_bins}"),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower: vec![0.0; n_cols],
        upper: vec![1.0; n_cols],
        row_sense,
        rhs,
        range_val: vec![0.0; n_rows],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap()
}

/// Graph Coloring MILP: color `n_verts` vertices with `n_colors` identical colors.
/// Variables:
/// - `w_c` at `0..n_colors` (color used indicator, obj = 1.0)
/// - `x_{v, c}` at `n_colors + v * n_colors + c` (vertex `v` has color `c`)
/// Constraints:
/// - Each vertex gets 1 color: `sum_c x_{v, c} == 1`
/// - Edge conflict: for each `(u, v)` and `c`: `x_{u, c} + x_{v, c} - w_c <= 0`
fn build_graph_coloring(n_verts: usize, edges: &[(usize, usize)], n_colors: usize) -> MipProblem {
    let n_cols = n_colors + n_verts * n_colors;
    let n_rows = n_verts + edges.len() * n_colors;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(n_rows);
    let mut rhs = Vec::with_capacity(n_rows);

    for v in 0..n_verts {
        for c in 0..n_colors {
            triplets.push(Triplet::new(v as u32, (n_colors + v * n_colors + c) as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }

    let mut r = n_verts;
    for &(u, v) in edges {
        for c in 0..n_colors {
            triplets.push(Triplet::new(r as u32, (n_colors + u * n_colors + c) as u32, 1.0));
            triplets.push(Triplet::new(r as u32, (n_colors + v * n_colors + c) as u32, 1.0));
            triplets.push(Triplet::new(r as u32, c as u32, -1.0));
            row_sense.push(RowSense::Le);
            rhs.push(0.0);
            r += 1;
        }
    }

    let mut obj = vec![0.0; n_cols];
    for c in 0..n_colors {
        obj[c] = 1.0;
    }

    let csc = CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap();
    let lp = LpProblem {
        name: format!("graph_coloring_{n_verts}_{n_colors}"),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower: vec![0.0; n_cols],
        upper: vec![1.0; n_cols],
        row_sense,
        rhs,
        range_val: vec![0.0; n_rows],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap()
}

/// Identical-Machine Makespan Scheduling MILP (`min C_max`):
/// - `C_max` at col 0 (`Continuous`, `[0, +inf)`, obj = 1.0)
/// - `x_{j, m}` at col `1 + j * n_machines + m` (`Binary`, obj = 0.0)
/// Constraints:
/// - Each job assigned to 1 machine: `sum_m x_{j, m} == 1`
/// - Machine load <= C_max: `sum_j p_j * x_{j, m} - C_max <= 0`
fn build_identical_machine_scheduling(proc_times: &[f64], n_machines: usize) -> MipProblem {
    let n_jobs = proc_times.len();
    let n_cols = 1 + n_jobs * n_machines;
    let n_rows = n_jobs + n_machines;
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(n_rows);
    let mut rhs = Vec::with_capacity(n_rows);

    for j in 0..n_jobs {
        for m in 0..n_machines {
            triplets.push(Triplet::new(j as u32, (1 + j * n_machines + m) as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    for m in 0..n_machines {
        let r = n_jobs + m;
        triplets.push(Triplet::new(r as u32, 0, -1.0)); // -C_max
        for j in 0..n_jobs {
            triplets.push(Triplet::new(
                r as u32,
                (1 + j * n_machines + m) as u32,
                proc_times[j],
            ));
        }
        row_sense.push(RowSense::Le);
        rhs.push(0.0);
    }

    let mut obj = vec![0.0; n_cols];
    obj[0] = 1.0;
    let mut upper = vec![1.0; n_cols];
    upper[0] = f64::INFINITY;
    let mut var_types = vec![VarType::Binary; n_cols];
    var_types[0] = VarType::Continuous;

    let csc = CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap();
    let lp = LpProblem {
        name: format!("scheduling_{n_jobs}_{n_machines}"),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower: vec![0.0; n_cols],
        upper,
        row_sense,
        rhs,
        range_val: vec![0.0; n_rows],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    MipProblem::new(lp, var_types).unwrap()
}

/// Randomly permutes all column indices of a `MipProblem` (for testing index-order invariance).
fn permute_mip_columns(mip: &MipProblem, seed: u64) -> MipProblem {
    let n = mip.n_cols();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut perm: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut perm); // old_col j -> new_col perm[j]

    let mut inv = vec![0usize; n];
    for (old_j, &new_j) in perm.iter().enumerate() {
        inv[new_j] = old_j;
    }

    let mut triplets = Vec::with_capacity(mip.nnz());
    for old_j in 0..n {
        let new_j = perm[old_j] as u32;
        let (rows, vals) = mip.lp.csc.col(old_j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            triplets.push(Triplet::new(r, new_j, v));
        }
    }
    let csc = CscMatrix::from_triplets(mip.n_rows(), n, &triplets).unwrap();
    let lp = LpProblem {
        name: format!("{}_scrambled", mip.lp.name),
        sense: mip.lp.sense,
        obj_offset: mip.lp.obj_offset,
        obj: (0..n).map(|j| mip.lp.obj[inv[j]]).collect(),
        lower: (0..n).map(|j| mip.lp.lower[inv[j]]).collect(),
        upper: (0..n).map(|j| mip.lp.upper[inv[j]]).collect(),
        row_sense: mip.lp.row_sense.clone(),
        rhs: mip.lp.rhs.clone(),
        range_val: mip.lp.range_val.clone(),
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let var_types = (0..n).map(|j| mip.var_types[inv[j]]).collect();
    MipProblem::new(lp, var_types).unwrap()
}

fn assert_all_generators_exact(mip: &MipProblem, group: &crate::SymmetryGroup, tol: f64) {
    for (idx, g) in group.generators.iter().enumerate() {
        assert!(
            !g.is_col_identity(),
            "generator {idx} is column identity"
        );
        assert!(
            verify_automorphism(mip, g, tol),
            "generator {idx} failed exact MILP automorphism verification: {g:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Adversarial Field-Sensitivity Tests (ZERO False Symmetries!)
// ---------------------------------------------------------------------------

#[test]
fn adversarial_no_false_symmetries_across_all_fields() {
    let cfg = SymmetryConfig::default();

    // Base symmetric 2-variable, 2-row MILP:
    // min x0 + x1, s.t. 2 x0 + 3 x1 <= 4, 3 x0 + 2 x1 <= 4, x0, x1 in {0, 1}.
    let make_base = || -> MipProblem {
        let csc = CscMatrix::from_triplets(
            2,
            2,
            &[
                Triplet::new(0, 0, 2.0),
                Triplet::new(0, 1, 3.0),
                Triplet::new(1, 0, 3.0),
                Triplet::new(1, 1, 2.0),
            ],
        )
        .unwrap();
        let lp = LpProblem {
            name: "sym2".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0, 1.0],
            lower: vec![0.0, 0.0],
            upper: vec![1.0, 1.0],
            row_sense: vec![RowSense::Le, RowSense::Le],
            rhs: vec![4.0, 4.0],
            range_val: vec![0.0, 0.0],
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        MipProblem::new(lp, vec![VarType::Binary, VarType::Binary]).unwrap()
    };

    // Sanity check: unmodified base HAS exact symmetry (0 <-> 1).
    let base = make_base();
    let g_base = detect_symmetries(&base, &cfg).unwrap();
    assert_eq!(g_base.generators.len(), 1);
    assert_eq!(g_base.orbits, vec![vec![0, 1]]);
    assert_all_generators_exact(&base, &g_base, cfg.coeff_tol);

    // Case 1: Objective differs slightly (1e-8 > 1e-12).
    let mut m = make_base();
    m.lp.obj[1] = 1.0 + 1e-8;
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "distinct obj must not merge");
    assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));

    // Case 2: Lower bound differs.
    let mut m = make_base();
    m.lp.lower[1] = 0.0 + 1e-7;
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "distinct lower bound must not merge");
    assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));

    // Case 3: Upper bound differs (e.g. fixed binary [0, 0] vs free [0, 1]).
    let mut m = make_base();
    m.lp.upper[1] = 0.0;
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "distinct upper bound must not merge");
    assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));

    // Case 4: Infinite vs finite bound.
    let mut m = make_base();
    m.var_types = vec![VarType::Integer, VarType::Integer];
    m.lp.upper[0] = f64::INFINITY;
    m.lp.upper[1] = 1e9;
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "inf vs finite bound must not merge");

    // Case 5: VarType differs (Binary vs Integer vs Continuous, all with bounds [0, 1]).
    for &(t0, t1) in &[
        (VarType::Binary, VarType::Integer),
        (VarType::Binary, VarType::Continuous),
        (VarType::Integer, VarType::Continuous),
    ] {
        let mut m = make_base();
        m.var_types = vec![t0, t1];
        let g = detect_symmetries(&m, &cfg).unwrap();
        assert!(!g.has_symmetry(), "distinct var_types ({t0:?}, {t1:?}) must not merge");
        assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));
    }

    // Case 6: RowSense differs (Le vs Eq vs Ge vs Range).
    for &s1 in &[RowSense::Eq, RowSense::Ge, RowSense::Range] {
        let mut m = make_base();
        m.lp.row_sense[1] = s1;
        let g = detect_symmetries(&m, &cfg).unwrap();
        assert!(!g.has_symmetry(), "distinct row_sense (Le vs {s1:?}) must not merge");
        assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));
    }

    // Case 7: RHS differs slightly.
    let mut m = make_base();
    m.lp.rhs[1] = 4.0 + 1e-8;
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "distinct rhs must not merge");

    // Case 8: Range row with different range_val (including positive vs negative sign!).
    let mut m = make_base();
    m.lp.row_sense = vec![RowSense::Range, RowSense::Range];
    m.lp.range_val = vec![2.0, -2.0];
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "Range +2 vs -2 must not merge");
    assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));

    let mut m = make_base();
    m.lp.row_sense = vec![RowSense::Range, RowSense::Range];
    m.lp.range_val = vec![2.0, 2.0 + 1e-7];
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "Range 2.0 vs 2.0+1e-7 must not merge");

    // Case 9: Matching Range rows with negative range_val DO match symmetrically.
    let mut m = make_base();
    m.lp.row_sense = vec![RowSense::Range, RowSense::Range];
    m.lp.range_val = vec![-2.5, -2.5];
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert_eq!(g.orbits, vec![vec![0, 1]]);
    assert_all_generators_exact(&m, &g, cfg.coeff_tol);

    // Case 10: Matrix coefficient differs slightly.
    let mut m = make_base();
    m.lp.csc = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 3.0),
            Triplet::new(1, 0, 3.0 + 1e-8),
            Triplet::new(1, 1, 2.0),
        ],
    )
    .unwrap();
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "distinct matrix coeff must not merge");
    assert!(!verify_full_permutation(&m, &[1, 0], &[1, 0], cfg.coeff_tol));

    // Case 11: Matrix sign flip (2.0 vs -2.0).
    let mut m = make_base();
    m.lp.csc = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 3.0),
            Triplet::new(1, 0, 3.0),
            Triplet::new(1, 1, -2.0),
        ],
    )
    .unwrap();
    let g = detect_symmetries(&m, &cfg).unwrap();
    assert!(!g.has_symmetry(), "opposite sign matrix coeff must not merge");
}

// ---------------------------------------------------------------------------
// 2. Pigeonhole Principle (Feasible & Infeasible, Static Orbitope + Orbital Fixing)
// ---------------------------------------------------------------------------

#[test]
fn pigeonhole_feasible_and_infeasible_soundness() {
    let cfg = SymmetryConfig::default();

    // Feasible 3 pigeons x 3 holes: 3! = 6 symmetric optimal solutions -> 1 with orbitope cuts!
    let ph33 = build_pigeonhole(3, 3);
    let analysis = analyze_symmetries(&ph33, &cfg).unwrap();
    assert_all_generators_exact(&ph33, &analysis.group, cfg.coeff_tol);
    assert_eq!(analysis.group.orbits.len(), 1);
    assert_eq!(analysis.group.orbits[0].len(), 9);
    assert!(
        !analysis.static_plan.orbitopes.is_empty(),
        "must detect pigeonhole orbitope"
    );
    assert!(!analysis.static_plan.cuts.is_empty());

    let (raw_count, raw_opt, _) = brute_force_binary_mip(&ph33, &[]);
    let (cut_count, cut_opt, _) = brute_force_binary_mip(&ph33, &analysis.static_plan.cuts);
    assert_eq!(raw_count, 6);
    assert_eq!(raw_opt, Some(3.0));
    assert_eq!(cut_opt, raw_opt, "static orbitope cuts must preserve exact optimum");
    assert_eq!(cut_count, 1, "orbitope cuts should reduce 3! = 6 copies to 1");

    // Infeasible 4 pigeons x 3 holes: verify orbital fixing dramatically cuts B&B nodes!
    let ph43 = build_pigeonhole(4, 3);
    let analysis43 = analyze_symmetries(&ph43, &cfg).unwrap();
    assert_all_generators_exact(&ph43, &analysis43.group, cfg.coeff_tol);

    let (raw_nodes, raw_opt43) = solve_binary_bnb(&ph43, None, false, &cfg);
    let (orb_nodes, orb_opt43) =
        solve_binary_bnb(&ph43, Some(&analysis43.orbital_fixer), false, &cfg);
    assert_eq!(raw_opt43, None);
    assert_eq!(orb_opt43, None);
    assert!(
        orb_nodes < raw_nodes,
        "orbital fixing should prune pigeonhole B&B nodes ({orb_nodes} vs {raw_nodes})"
    );
}

// ---------------------------------------------------------------------------
// 3. Bin Packing (Distinct & Identical Items, Packing Orbitope + Scrambled Indices)
// ---------------------------------------------------------------------------

#[test]
fn bin_packing_orbitope_and_orbital_fixing_exact_optimum() {
    let cfg = SymmetryConfig::default();

    // 4 items of weights [6, 5, 4, 3] into 3 identical bins of capacity 10 -> opt = 2 bins.
    // Variables: 3 (y_b) + 12 (x_{i,b}) = 15 binary vars -> brute-forceable in < 2 ms!
    let bp = build_bin_packing(&[6.0, 5.0, 4.0, 3.0], 3, 10.0);
    let analysis = analyze_symmetries(&bp, &cfg).unwrap();
    assert_all_generators_exact(&bp, &analysis.group, cfg.coeff_tol);

    // Must detect the 5x3 bin-swap column orbitope with 4 verified packing rows (x_{i,*})
    // and 1 non-packing binary row (y_*), emitting Kaibel-Pfetsch cuts ONLY on packing rows!
    assert_eq!(analysis.static_plan.orbitopes.len(), 1);
    let orb = &analysis.static_plan.orbitopes[0];
    assert_eq!(orb.n_cols(), 3);
    assert_eq!(orb.packing_rows.len(), 4);
    assert_eq!(orb.other_binary_rows.len(), 1);

    let (raw_count, raw_opt, _) = brute_force_binary_mip(&bp, &[]);
    let (cut_count, cut_opt, _) = brute_force_binary_mip(&bp, &analysis.static_plan.cuts);
    assert_eq!(raw_opt, Some(2.0));
    assert_eq!(cut_opt, raw_opt, "bin packing orbitope cuts must preserve exact optimum");
    assert!(
        cut_count * 4 <= raw_count,
        "expected >= 4x feasible-set reduction on 3-bin packing: raw={raw_count}, cut={cut_count}"
    );

    // Dynamic orbital fixing (both fast and exact stabilizer modes) preserves exact optimum
    // and reduces B&B nodes!
    let (raw_nodes, bnb_raw_opt) = solve_binary_bnb(&bp, None, false, &cfg);
    let (fast_nodes, bnb_fast_opt) =
        solve_binary_bnb(&bp, Some(&analysis.orbital_fixer), false, &cfg);
    let (exact_nodes, bnb_exact_opt) =
        solve_binary_bnb(&bp, Some(&analysis.orbital_fixer), true, &cfg);
    assert_eq!(bnb_raw_opt, Some(2.0));
    assert_eq!(bnb_fast_opt, Some(2.0));
    assert_eq!(bnb_exact_opt, Some(2.0));
    assert!(
        fast_nodes < raw_nodes && exact_nodes < raw_nodes,
        "orbital fixing must reduce B&B nodes: raw={raw_nodes}, fast={fast_nodes}, exact={exact_nodes}"
    );

    // Scrambled column indices: conjugation expansion must still recover the full 3-column orbitope!
    let bp_scrambled = permute_mip_columns(&bp, 0xBEEF_CAFE);
    let analysis_scr = analyze_symmetries(&bp_scrambled, &cfg).unwrap();
    assert_all_generators_exact(&bp_scrambled, &analysis_scr.group, cfg.coeff_tol);
    assert_eq!(analysis_scr.static_plan.orbitopes.len(), 1);
    assert_eq!(analysis_scr.static_plan.orbitopes[0].n_cols(), 3);
    let (scr_count, scr_opt, _) =
        brute_force_binary_mip(&bp_scrambled, &analysis_scr.static_plan.cuts);
    assert_eq!(scr_opt, Some(2.0));
    assert_eq!(scr_count, cut_count);
}

// ---------------------------------------------------------------------------
// 4. Graph Coloring (Color Symmetry + Vertex Symmetry, Both Static & Dynamic)
// ---------------------------------------------------------------------------

#[test]
fn graph_coloring_soundness_and_reduction() {
    let cfg = SymmetryConfig::default();

    // 4-vertex house-minus-edge (triangle + tail): vertices 0-1-2 form K3, 2-3 is a tail.
    // Chromatic number = 3. With 3 colors: 3 (w_c) + 12 (x_{v,c}) = 15 binary vars.
    let edges = [(0, 1), (1, 2), (0, 2), (2, 3)];
    let gc = build_graph_coloring(4, &edges, 3);
    let analysis = analyze_symmetries(&gc, &cfg).unwrap();
    assert_all_generators_exact(&gc, &analysis.group, cfg.coeff_tol);
    assert!(
        !analysis.static_plan.orbitopes.is_empty(),
        "must detect 3-color orbitope"
    );

    let (raw_count, raw_opt, _) = brute_force_binary_mip(&gc, &[]);
    let (cut_count, cut_opt, _) = brute_force_binary_mip(&gc, &analysis.static_plan.cuts);
    assert_eq!(raw_opt, Some(3.0));
    assert_eq!(cut_opt, raw_opt, "graph coloring cuts must preserve exact chromatic number");
    assert!(
        cut_count * 6 <= raw_count,
        "3! = 6x reduction expected: raw={raw_count}, cut={cut_count}"
    );

    // Dynamic orbital fixing check.
    let (raw_nodes, bnb_raw) = solve_binary_bnb(&gc, None, false, &cfg);
    let (orb_nodes, bnb_orb) = solve_binary_bnb(&gc, Some(&analysis.orbital_fixer), false, &cfg);
    assert_eq!(bnb_raw, Some(3.0));
    assert_eq!(bnb_orb, Some(3.0));
    assert!(orb_nodes < raw_nodes, "orb_nodes={orb_nodes} raw_nodes={raw_nodes}");
}

// ---------------------------------------------------------------------------
// 5. Identical-Machine Scheduling (Mixed Continuous Makespan + Binary Assignments)
// ---------------------------------------------------------------------------

#[test]
fn identical_machine_scheduling_mixed_continuous_binary() {
    let cfg = SymmetryConfig::default();
    // 5 jobs with processing times [7, 5, 4, 4, 3] on 3 identical machines.
    // Total work = 23 -> optimal makespan C_max = 8 (e.g. {5,3}=8, {4,4}=8, {7}=7).
    let proc_times = [7.0, 5.0, 4.0, 4.0, 3.0];
    let sched = build_identical_machine_scheduling(&proc_times, 3);
    let analysis = analyze_symmetries(&sched, &cfg).unwrap();
    assert_all_generators_exact(&sched, &analysis.group, cfg.coeff_tol);

    // C_max (col 0) is continuous and unique -> must be fixed by every generator!
    for g in &analysis.group.generators {
        assert_eq!(g.image_col(0), 0, "continuous makespan C_max must not move");
    }
    assert!(analysis.group.var_to_orbit[0].is_none());

    // Must detect the 3-machine packing orbitope on the 5x3 assignment variables!
    assert_eq!(analysis.static_plan.orbitopes.len(), 1);
    let orb = &analysis.static_plan.orbitopes[0];
    assert_eq!(orb.n_cols(), 3);
    assert_eq!(orb.packing_rows.len(), 5);

    // Verify by enumerating all 3^5 = 243 job-to-machine assignments that static cuts
    // preserve exact optimal makespan = 8.0 and reduce the 243 feasible assignments!
    let mut raw_best = f64::INFINITY;
    let mut cut_best = f64::INFINITY;
    let mut raw_feas = 0usize;
    let mut cut_feas = 0usize;
    let mut x = vec![0.0; sched.n_cols()];
    for code in 0usize..243 {
        x.fill(0.0);
        let mut loads = [0.0; 3];
        let mut tmp = code;
        for j in 0..5 {
            let m = tmp % 3;
            tmp /= 3;
            x[1 + j * 3 + m] = 1.0;
            loads[m] += proc_times[j];
        }
        let cmax = loads[0].max(loads[1]).max(loads[2]);
        x[0] = cmax;
        if is_primal_feasible_with_cuts(&sched, &x, &[]) {
            raw_feas += 1;
            raw_best = raw_best.min(cmax);
        }
        if is_primal_feasible_with_cuts(&sched, &x, &analysis.static_plan.cuts) {
            cut_feas += 1;
            cut_best = cut_best.min(cmax);
        }
    }
    assert_eq!(raw_feas, 243);
    assert!((raw_best - 8.0).abs() < 1e-9);
    assert!(
        (cut_best - raw_best).abs() < 1e-9,
        "scheduling orbitope cuts changed optimum: raw={raw_best}, cut={cut_best}"
    );
    assert!(
        cut_feas < raw_feas / 4,
        "expected >4x reduction in assignments: raw={raw_feas}, cut={cut_feas}"
    );
}

// ---------------------------------------------------------------------------
// 6. Pure Transposition Components, General Non-Packing Matrix, Sense::Max, Non-Pack Trap
// ---------------------------------------------------------------------------

#[test]
fn pure_transpositions_and_sense_max_exact_optimum() {
    let cfg = SymmetryConfig::default();

    // Pure symmetric knapsack (Sense::Max):
    // max 5(x0+x1+x2+x3) + 3(x4+x5+x6) + 2*x7
    // s.t. 4(x0+x1+x2+x3) + 2(x4+x5+x6) + 1*x7 <= 11
    // Pure transposition groups: S_4 on {0,1,2,3} and S_3 on {4,5,6}, x7 fixed!
    let csc = CscMatrix::from_triplets(
        1,
        8,
        &[
            Triplet::new(0, 0, 4.0),
            Triplet::new(0, 1, 4.0),
            Triplet::new(0, 2, 4.0),
            Triplet::new(0, 3, 4.0),
            Triplet::new(0, 4, 2.0),
            Triplet::new(0, 5, 2.0),
            Triplet::new(0, 6, 2.0),
            Triplet::new(0, 7, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "sym_knapsack_max".into(),
        sense: Sense::Max,
        obj_offset: 10.0,
        obj: vec![5.0, 5.0, 5.0, 5.0, 3.0, 3.0, 3.0, 2.0],
        lower: vec![0.0; 8],
        upper: vec![1.0; 8],
        row_sense: vec![RowSense::Le],
        rhs: vec![11.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 8]).unwrap();
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);

    assert_eq!(analysis.static_plan.pure_components.len(), 2);
    assert_eq!(analysis.static_plan.pure_components[0].vars, vec![0, 1, 2, 3]);
    assert_eq!(analysis.static_plan.pure_components[1].vars, vec![4, 5, 6]);
    // 3 cuts for S_4 + 2 cuts for S_3 = 5 lex-chain cuts.
    assert_eq!(analysis.static_plan.cuts.len(), 5);

    let (raw_count, raw_opt, _) = brute_force_binary_mip(&mip, &[]);
    let (cut_count, cut_opt, _) = brute_force_binary_mip(&mip, &analysis.static_plan.cuts);
    assert_eq!(cut_opt, raw_opt, "Sense::Max pure lex cuts must preserve exact optimum");
    assert!(
        cut_count * 4 <= raw_count,
        "expected >=4x reduction: raw={raw_count}, cut={cut_count}"
    );
}

#[test]
fn non_packing_column_symmetry_does_not_apply_invalid_packing_cuts() {
    let cfg = SymmetryConfig::default();

    // Adversarial test for the classic coupled-swap soundness trap!
    // 2x2 binary matrix [[x0, x1], [x2, x3]] with column swap (x0 <-> x1)(x2 <-> x3),
    // where BOTH rows are NOT packing (in fact, unique optimum has x2 = 1 AND x3 = 1,
    // OR x0 = 1, x1 = 0, x2 = 0, x3 = 1)!
    //
    // Constraints:
    //   x0 + x1 == 1   (packing!)
    //   x2 + x3 == 2   (NOT packing! both must be 1!)
    // Wait: let's also test WITHOUT any packing row at all:
    //   x0 + x2 == 1, x1 + x3 == 1   (swapping cols swaps row 0 <-> row 1!)
    //   x0 + x1 == 1                 (fixed row, Wait: if we make it x0 + x1 <= 2 and
    //                                 x0 + x2 == 1, x1 + x3 == 1, x0 + x1 + x2 + x3 == 2,
    //                                 and force x0=0, x1=0, x2=1, x3=1 via obj = [10, 10, 1, 1]!)
    // Unique optimal solution is x = [0, 0, 1, 1] (obj = 2), where row 1 has BOTH x2=1, x3=1!
    // A buggy solver that emits packing SCI `x3 <= x0` would cut off [0, 0, 1, 1]!
    let csc = CscMatrix::from_triplets(
        2,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "non_packing_2x2".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![10.0, 10.0, 1.0, 1.0],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![RowSense::Eq, RowSense::Eq],
        rhs: vec![1.0, 1.0],
        range_val: vec![0.0, 0.0],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);

    // Must NOT classify either row as a packing row!
    for orb in &analysis.static_plan.orbitopes {
        assert!(orb.packing_rows.is_empty(), "neither row is a packing row");
    }
    assert!(analysis.static_plan.fixed_zeros.is_empty());

    let (raw_count, raw_opt, _) = brute_force_binary_mip(&mip, &[]);
    let (cut_count, cut_opt, _) = brute_force_binary_mip(&mip, &analysis.static_plan.cuts);
    assert_eq!(raw_count, 4);
    assert_eq!(raw_opt, Some(2.0));
    assert_eq!(cut_opt, Some(2.0), "general column-lex cuts must preserve [0,0,1,1]!");
    assert_eq!(cut_count, 3, "should cut off [0,1,1,0] leaving [0,0,1,1], [1,0,0,1], [1,1,0,0]");
}

#[test]
fn packing_row_with_unbounded_slack_is_not_falsely_classified_packing() {
    let cfg = SymmetryConfig::default();
    // x0 + x1 - z <= 1 with z in [0, 10] does NOT imply x0 + x1 <= 1!
    // Coupled swap: (x0 <-> x1)(x2 <-> x3), with:
    //   row 0: x0 + x1 - z <= 1
    //   row 1: x2 + x3 <= 2
    //   row 2: x0 + x2 <= 2
    //   row 3: x1 + x3 <= 2
    //   obj: max x0 + x1 + x2 + x3 - 0.1 z -> unique opt has x0=x1=x2=x3=1, z=1 (obj = 3.9).
    let csc = CscMatrix::from_triplets(
        4,
        5,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 4, -1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(1, 3, 1.0),
            Triplet::new(2, 0, 1.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(3, 1, 1.0),
            Triplet::new(3, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "fake_packing_with_slack".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0, 1.0, 1.0, -0.1],
        lower: vec![0.0; 5],
        upper: vec![1.0, 1.0, 1.0, 1.0, 10.0],
        row_sense: vec![RowSense::Le; 4],
        rhs: vec![1.0, 2.0, 2.0, 2.0],
        range_val: vec![0.0; 4],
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
            VarType::Binary,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);
    for orb in &analysis.static_plan.orbitopes {
        assert!(
            orb.packing_rows.is_empty(),
            "row with -z (z >= 0) must NOT be classified as packing!"
        );
    }
    // Verify optimal solution x = [1, 1, 1, 1, 1] satisfies ALL emitted cuts!
    let opt_x = [1.0, 1.0, 1.0, 1.0, 1.0];
    assert!(is_primal_feasible_with_cuts(&mip, &opt_x, &analysis.static_plan.cuts));
}

// ---------------------------------------------------------------------------
// 7. Cyclic / Dihedral Symmetry (Non-Transposition Group D_5) & Orbital Fixing
// ---------------------------------------------------------------------------

#[test]
fn cyclic_ring_d5_generators_and_orbital_fixing() {
    let cfg = SymmetryConfig::default();

    // Maximum Independent Set on C_5 (5-cycle):
    // max sum_{i=0..4} x_i, s.t. x_i + x_{(i+1)%5} <= 1.
    // Aut(C_5) = D_5 (order 10, transitive on 5 vertices, NO pure transpositions!).
    let mut triplets = Vec::new();
    for i in 0..5 {
        triplets.push(Triplet::new(i as u32, i as u32, 1.0));
        triplets.push(Triplet::new(i as u32, ((i + 1) % 5) as u32, 1.0));
    }
    let csc = CscMatrix::from_triplets(5, 5, &triplets).unwrap();
    let lp = LpProblem {
        name: "mis_c5".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0; 5],
        lower: vec![0.0; 5],
        upper: vec![1.0; 5],
        row_sense: vec![RowSense::Le; 5],
        rhs: vec![1.0; 5],
        range_val: vec![0.0; 5],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 5]).unwrap();
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);

    // Must discover full single orbit {0, 1, 2, 3, 4}!
    assert_eq!(analysis.group.orbits, vec![vec![0, 1, 2, 3, 4]]);
    // No pure transpositions exist in D_5!
    assert!(analysis.static_plan.pure_components.is_empty());

    // Dynamic orbital fixing at root 0-branch x_0 = 0 fixes ALL of {1, 2, 3, 4} to 0!
    let root_fix = analysis.orbital_fixer.fix(&[], &[0]);
    assert!(!root_fix.infeasible);
    assert_eq!(root_fix.fixed_to_zero, vec![1, 2, 3, 4]);

    // Stabilizer of F_1 = {0}: reflection (1 <-> 4)(2 <-> 3).
    // Branching x_1 = 0 under F_1 = {0} fixes x_4 = 0!
    let stab_fix = analysis.orbital_fixer.fix_exact(&mip, &[0], &[1], &cfg);
    assert!(!stab_fix.infeasible);
    assert_eq!(stab_fix.fixed_to_zero, vec![4]);

    // Full B&B with orbital fixing preserves exact MIS = 2 and prunes tree!
    let (raw_nodes, raw_opt) = solve_binary_bnb(&mip, None, false, &cfg);
    let (orb_nodes, orb_opt) = solve_binary_bnb(&mip, Some(&analysis.orbital_fixer), true, &cfg);
    assert_eq!(raw_opt, Some(2.0));
    assert_eq!(orb_opt, Some(2.0));
    assert!(orb_nodes < raw_nodes, "orb_nodes={orb_nodes} raw_nodes={raw_nodes}");
}

// ---------------------------------------------------------------------------
// 8. Large Asymmetric Random MILPs: Zero False Symmetries & Fast Early Exit (< 2 ms)
// ---------------------------------------------------------------------------

#[test]
fn asymmetric_random_milps_exit_fast_with_zero_symmetries() {
    let cfg = SymmetryConfig::default();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226);

    // Test 10 diverse random asymmetric MILPs (including uniform-objective hard-for-1WL instances
    // where ALL variables have identical obj/bounds/type and ONLY the sparse graph breaks symmetry!).
    let mut max_elapsed_us = 0u64;
    for case in 0..10 {
        let n_cols = 150 + case * 25;
        let n_rows = 120 + case * 20;
        let uniform_attrs = case % 2 == 0;
        let mut triplets = Vec::with_capacity(n_cols * 5);

        for j in 0..n_cols {
            let deg = 3 + rng.next_usize(4);
            for _ in 0..deg {
                let r = rng.next_usize(n_rows) as u32;
                let v = if uniform_attrs {
                    1.0
                } else {
                    (rng.next_usize(9) as f64) - 4.0 + 0.5
                };
                triplets.push(Triplet::new(r, j as u32, v));
            }
        }
        let csc = CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap();
        let obj: Vec<f64> = if uniform_attrs {
            vec![1.0; n_cols]
        } else {
            (0..n_cols).map(|_| rng.gen_range_f64(-10.0, 10.0)).collect()
        };
        let rhs: Vec<f64> = if uniform_attrs {
            vec![3.0; n_rows]
        } else {
            (0..n_rows).map(|_| rng.gen_range_f64(1.0, 20.0)).collect()
        };

        let lp = LpProblem {
            name: format!("asym_rand_{case}"),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj,
            lower: vec![0.0; n_cols],
            upper: vec![1.0; n_cols],
            row_sense: vec![RowSense::Le; n_rows],
            rhs,
            range_val: vec![0.0; n_rows],
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap();

        let t0 = Instant::now();
        let group = detect_symmetries(&mip, &cfg).unwrap();
        let elapsed_us = t0.elapsed().as_micros() as u64;
        max_elapsed_us = max_elapsed_us.max(elapsed_us);

        assert!(
            !group.has_symmetry(),
            "random asymmetric instance {case} produced spurious symmetry"
        );
        assert!(
            elapsed_us < 2_000,
            "asymmetric instance {case} (n={n_cols}, m={n_rows}) took {elapsed_us} us (limit 2000 us)"
        );
    }
    eprintln!("asymmetric_random_milps max_elapsed_us = {max_elapsed_us} us");
}

// ---------------------------------------------------------------------------
// 9. Edge Cases: Empty, Zero-Row Unconstrained, Non-Canonical CSC, Contradictory Orbital Fix
// ---------------------------------------------------------------------------

#[test]
fn edge_cases_empty_unconstrained_and_non_canonical_csc() {
    let cfg = SymmetryConfig::default();

    // Empty MILP.
    let empty = MipProblem::from_lp(LpProblem::empty("empty", Sense::Min));
    let g_empty = detect_symmetries(&empty, &cfg).unwrap();
    assert!(!g_empty.has_symmetry());

    // Zero-row unconstrained MILP with 4 identical binary variables -> S_4!
    let lp0 = LpProblem {
        name: "zero_rows".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![2.0; 4],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: Vec::new(),
        rhs: Vec::new(),
        range_val: Vec::new(),
        csc: CscMatrix::zeros(0, 4),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip0 = MipProblem::new(lp0, vec![VarType::Binary; 4]).unwrap();
    let a0 = analyze_symmetries(&mip0, &cfg).unwrap();
    assert_all_generators_exact(&mip0, &a0.group, cfg.coeff_tol);
    assert_eq!(a0.group.orbits, vec![vec![0, 1, 2, 3]]);
    assert_eq!(a0.static_plan.pure_components.len(), 1);
    assert_eq!(a0.static_plan.cuts.len(), 3);

    // Non-canonical CSC (unsorted row indices + explicit 0.0 entry).
    let raw_csc = CscMatrix::from_raw(
        2,
        2,
        vec![0, 3, 5],
        vec![1, 0, 0, 1, 0],
        vec![3.0, 2.0, 0.0, 2.0, 3.0],
    )
    .unwrap();
    let lp_raw = LpProblem {
        name: "raw_csc".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 1.0],
        row_sense: vec![RowSense::Le, RowSense::Le],
        rhs: vec![5.0, 5.0],
        range_val: vec![0.0, 0.0],
        csc: raw_csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip_raw = MipProblem::new(lp_raw, vec![VarType::Binary; 2]).unwrap();
    let g_raw = detect_symmetries(&mip_raw, &cfg).unwrap();
    assert_all_generators_exact(&mip_raw, &g_raw, cfg.coeff_tol);
    assert_eq!(g_raw.orbits, vec![vec![0, 1]]);

    // Contradictory orbital fixing input (fixed_one and fixed_zero overlap) -> infeasible = true.
    let res = a0.orbital_fixer.fix(&[1], &[1]);
    assert!(res.infeasible);
    assert!(res.fixed_to_zero.is_empty());

    // Large symmetric group S_30 scales in O(k) nodes and < 2 ms!
    let t0 = Instant::now();
    let ph_big = build_pigeonhole(10, 10);
    let g_big = detect_symmetries(&ph_big, &cfg).unwrap();
    let dt_us = t0.elapsed().as_micros() as u64;
    assert_all_generators_exact(&ph_big, &g_big, cfg.coeff_tol);
    assert_eq!(g_big.orbits.len(), 1);
    assert_eq!(g_big.orbits[0].len(), 100);
    let plan_big = generate_static_breaking(&ph_big, &g_big, &BreakingConfig::default());
    assert!(!plan_big.orbitopes.is_empty());
    assert_eq!(plan_big.orbitopes[0].n_cols(), 10);
    eprintln!(
        "pigeonhole 10x10 (100 vars): {} generators, {} nodes, {} us",
        g_big.generators.len(),
        g_big.stats.nodes_visited,
        dt_us
    );
}

// ---------------------------------------------------------------------------
// 10. Setwise Stabilizer, Branch-Order Invariance, Non-Binary Guard, Exact Zero Tol
// ---------------------------------------------------------------------------

#[test]
fn orbital_fixing_setwise_stabilizer_and_arbitrary_branch_orders() {
    let cfg = SymmetryConfig::default();

    // 4 identical binary vars in a 2x2 block symmetry:
    // Swap pair (0,1) <-> (2,3) via g = (0<->1)(2<->3) (so g stabilizes F_1 = {0, 1} SETWISE
    // by swapping 0 <-> 1, NOT pointwise, while moving 2 <-> 3!).
    // Constraints:
    //   x0 + x2 <= 1, x1 + x3 <= 1, x0 + x1 + x2 + x3 <= 3,
    //   obj: max 2*x0 + 2*x1 + 3*x2 + 3*x3.
    let csc = CscMatrix::from_triplets(
        3,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 3, 1.0),
            Triplet::new(2, 0, 1.0),
            Triplet::new(2, 1, 1.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(2, 3, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "setwise_stab".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![2.0, 2.0, 3.0, 3.0],
        lower: vec![0.0; 4],
        upper: vec![1.0; 4],
        row_sense: vec![RowSense::Le; 3],
        rhs: vec![1.0, 1.0, 3.0],
        range_val: vec![0.0; 3],
        csc,
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);

    // With F_1 = {0, 1} and F_0 = {2}: g = (0<->1)(2<->3) stabilizes F_1 setwise!
    // So orbital fixing MUST fix 3 to 0!
    let res = analysis.orbital_fixer.fix(&[0, 1], &[2]);
    assert!(!res.infeasible);
    assert_eq!(res.fixed_to_zero, vec![3]);

    // Check exact B&B soundness across 5 scrambled variable orderings of bin packing!
    let bp = build_bin_packing(&[5.0, 5.0, 4.0, 3.0], 3, 9.0);
    let (_, true_opt, _) = brute_force_binary_mip(&bp, &[]);
    assert_eq!(true_opt, Some(2.0));

    for seed in 1u64..=5 {
        let scr = permute_mip_columns(&bp, seed * 997);
        let a = analyze_symmetries(&scr, &cfg).unwrap();
        assert_all_generators_exact(&scr, &a.group, cfg.coeff_tol);
        let (_, opt_fast) = solve_binary_bnb(&scr, Some(&a.orbital_fixer), false, &cfg);
        let (_, opt_exact) = solve_binary_bnb(&scr, Some(&a.orbital_fixer), true, &cfg);
        assert_eq!(opt_fast, true_opt, "fast orbital fixing lost opt on seed {seed}");
        assert_eq!(opt_exact, true_opt, "exact orbital fixing lost opt on seed {seed}");
    }
}

#[test]
fn orbital_fixer_ignores_non_binary_variables_and_exact_zero_tol() {
    // 3 identical general integer variables with bounds [-2, 2]:
    // Symmetries exist (S_3), static pure lex cuts are valid (x0 >= x1 >= x2),
    // but OrbitalFixer must NEVER fix non-binary variables to 0!
    let lp = LpProblem {
        name: "general_ints".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0, 1.0],
        lower: vec![-2.0, -2.0, -2.0],
        upper: vec![2.0, 2.0, 2.0],
        row_sense: Vec::new(),
        rhs: Vec::new(),
        range_val: Vec::new(),
        csc: CscMatrix::zeros(0, 3),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer; 3]).unwrap();
    let cfg = SymmetryConfig {
        coeff_tol: 0.0, // exact IEEE-754 bit equality mode
        ..SymmetryConfig::default()
    };
    let analysis = analyze_symmetries(&mip, &cfg).unwrap();
    assert_all_generators_exact(&mip, &analysis.group, 0.0);
    assert_eq!(analysis.group.orbits, vec![vec![0, 1, 2]]);
    assert_eq!(analysis.static_plan.pure_components.len(), 1);
    assert_eq!(analysis.static_plan.cuts.len(), 2);

    // Non-binary vars must NOT be orbitally fixed to 0!
    let res = analysis.orbital_fixer.fix(&[], &[0]);
    assert!(!res.infeasible);
    assert!(
        res.fixed_to_zero.is_empty(),
        "OrbitalFixer must not fix non-binary variables to 0"
    );

    // Exact zero-tol distinguishes 1.0 from 1.0 + 1e-15, while -0.0 == +0.0 still matches!
    let mut lp2 = mip.lp.clone();
    lp2.obj = vec![-0.0, 0.0, 1e-15];
    let mip2 = MipProblem::new(lp2, vec![VarType::Binary; 3]).unwrap();
    let mut mip2 = mip2;
    mip2.lp.lower = vec![0.0; 3];
    mip2.lp.upper = vec![1.0; 3];
    let g2 = detect_symmetries(&mip2, &cfg).unwrap();
    assert_all_generators_exact(&mip2, &g2, 0.0);
    assert_eq!(g2.orbits, vec![vec![0, 1]], "-0.0 and +0.0 match; 1e-15 stays separate under tol=0.0");
}

#[test]
fn regression_packing_row_catastrophic_cancellation_row_hi_and_row_lo() {
    let cfg = SymmetryConfig::default();

    // 2x2 column-symmetric binary matrix:
    //   col 0 = (x00=0, x10=2), col 1 = (x01=1, x11=3)
    //   plus non-orbit vars: y=4 in [1, 2], w=5 in [0, 1], z=6 in [0, 1].
    //
    // Upper-bound trap (row_hi):
    //   Row 0: 1.0*x00 + 1.0*x01 + 1e16*y - 0.5*w - 1e16*z <= 1.5
    //   Row 1: x00 + x10 <= 2
    //   Row 2: x01 + x11 <= 2
    // At x = [1, 1, 1, 1, 1, 1, 1]: exact Row 0 LHS is 1 + 1 + 1e16 - 0.5 - 1e16 = 1.5 <= 1.5!
    // Naive f64 summation computes min_other = (1e16 + (-0.5)) - 1e16 = 0.0 and falsely
    // classifies Row 0 as packing (emitting x01 <= 0, cutting off x00 = x01 = 1!).
    let make_case = |negated: bool| -> MipProblem {
        let s = if negated { -1.0 } else { 1.0 };
        let csc = CscMatrix::from_triplets(
            3,
            7,
            &[
                Triplet::new(0, 0, s * 1.0),
                Triplet::new(0, 1, s * 1.0),
                Triplet::new(0, 4, s * 1e16),
                Triplet::new(0, 5, s * -0.5),
                Triplet::new(0, 6, s * -1e16),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 2, 1.0),
                Triplet::new(2, 1, 1.0),
                Triplet::new(2, 3, 1.0),
            ],
        )
        .unwrap();
        let lp = LpProblem {
            name: if negated {
                "cancel_row_lo".into()
            } else {
                "cancel_row_hi".into()
            },
            sense: Sense::Max,
            obj_offset: 0.0,
            obj: vec![10.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            lower: vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            upper: vec![1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0],
            row_sense: vec![
                if negated { RowSense::Ge } else { RowSense::Le },
                RowSense::Le,
                RowSense::Le,
            ],
            rhs: vec![s * 1.5, 2.0, 2.0],
            range_val: vec![0.0; 3],
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        MipProblem::new(
            lp,
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
            ],
        )
        .unwrap()
    };

    for negated in [false, true] {
        let mip = make_case(negated);
        let analysis = analyze_symmetries(&mip, &cfg).unwrap();
        assert_all_generators_exact(&mip, &analysis.group, cfg.coeff_tol);
        assert_eq!(analysis.static_plan.orbitopes.len(), 1);
        assert!(
            analysis.static_plan.orbitopes[0].packing_rows.is_empty(),
            "catastrophic cancellation row (negated={negated}) must NOT be classified as packing!"
        );
        assert!(
            analysis.static_plan.fixed_zeros.is_empty(),
            "must NOT emit upper-triangle zero fixing x01 <= 0 (negated={negated})"
        );

        // The exact optimum x = [1, 1, 1, 1, 1, 1, 1] (obj = 22.0) must satisfy all emitted cuts!
        let opt_x = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        for cut in &analysis.static_plan.cuts {
            assert!(
                cut.violation(&opt_x) <= FEAS_TOL,
                "cut {cut:?} violated at exact optimum (negated={negated})"
            );
        }
    }
}
