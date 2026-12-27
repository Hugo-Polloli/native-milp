use std::path::{Path, PathBuf};

use nm_core::{CscMatrix, LpProblem, LpStatus, RowSense, Sense, Triplet};
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense};

use crate::amd::amd_order;
use crate::cholesky::NormalEqSolver;
use crate::crossover::eval_original_dual_obj;
use crate::standard_form::StdVarKind;
use crate::{BarrierConfig, solve_barrier};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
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
    let full = repo_root().join(rel_path);
    let mps = MpsProblem::from_file(&full).unwrap_or_else(|e| {
        panic!("failed to load {}: {}", full.display(), e);
    });
    mps_to_lp(&mps)
}

/// Verifies primal feasibility, dual feasibility, strong duality, and valid crossover basis
/// directly on the original unscaled `LpProblem` within `tol`.
fn assert_kkt_optimal(lp: &LpProblem, res: &crate::BarrierResult, tol: f64) {
    let sol = &res.solution;
    assert_eq!(
        sol.status,
        LpStatus::Optimal,
        "{}: expected Optimal, got {:?} (p={:.2e}, d={:.2e}, gap={:.2e})",
        lp.name,
        sol.status,
        res.stats.primal_res,
        res.stats.dual_res,
        res.stats.rel_gap
    );
    assert_eq!(sol.primal.len(), lp.n_cols());
    assert_eq!(sol.dual.len(), lp.n_rows());
    assert_eq!(sol.reduced_costs.len(), lp.n_cols());

    // 1. Check objective evaluation matches primal.
    let eval_p = lp.eval_obj(&sol.primal);
    assert!(
        (eval_p - sol.obj).abs() <= 1e-8 * (1.0 + eval_p.abs()),
        "{}: obj mismatch {} vs {}",
        lp.name,
        sol.obj,
        eval_p
    );

    // 2. Primal variable bounds.
    let mut max_bound_viol = 0.0f64;
    for j in 0..lp.n_cols() {
        let xj = sol.primal[j];
        assert!(xj.is_finite(), "{}: non-finite x[{}]", lp.name, j);
        if lp.lower[j].is_finite() {
            let v = (lp.lower[j] - xj) / (1.0 + lp.lower[j].abs());
            max_bound_viol = max_bound_viol.max(v);
        }
        if lp.upper[j].is_finite() {
            let v = (xj - lp.upper[j]) / (1.0 + lp.upper[j].abs());
            max_bound_viol = max_bound_viol.max(v);
        }
    }
    assert!(
        max_bound_viol <= tol,
        "{}: primal bound violation {:.3e} > {:.1e}",
        lp.name,
        max_bound_viol,
        tol
    );

    // 3. Primal row activities.
    let acts = lp.eval_row_activities(&sol.primal);
    let mut max_row_viol = 0.0f64;
    for i in 0..lp.n_rows() {
        let (lo, hi) = lp.row_bounds(i);
        let a = acts[i];
        if lo.is_finite() {
            let v = (lo - a) / (1.0 + lo.abs());
            max_row_viol = max_row_viol.max(v);
        }
        if hi.is_finite() {
            let v = (a - hi) / (1.0 + hi.abs());
            max_row_viol = max_row_viol.max(v);
        }
    }
    assert!(
        max_row_viol <= tol,
        "{}: primal row violation {:.3e} > {:.1e}",
        lp.name,
        max_row_viol,
        tol
    );

    // 4. Dual feasibility & reduced cost identity `rc = c - A^T y`.
    let s = lp.sense.sign();
    let mut aty = vec![0.0f64; lp.n_cols()];
    lp.csc.mul_transpose_vec(&sol.dual, &mut aty);
    let mut c_scale = 1.0f64;
    for &c in &lp.obj {
        c_scale = c_scale.max(c.abs());
    }

    let mut max_dual_viol = 0.0f64;
    let mut max_dual_abs_viol = 0.0f64;
    for i in 0..lp.n_rows() {
        let yi = s * sol.dual[i];
        let (lo, hi) = lp.row_bounds(i);
        if !lo.is_finite() && hi.is_finite() {
            max_dual_viol = max_dual_viol.max(yi / c_scale);
            max_dual_abs_viol = max_dual_abs_viol.max(yi);
        }
        if lo.is_finite() && !hi.is_finite() {
            max_dual_viol = max_dual_viol.max(-yi / c_scale);
            max_dual_abs_viol = max_dual_abs_viol.max(-yi);
        }
    }
    for j in 0..lp.n_cols() {
        let expected_rc = lp.obj[j] - aty[j];
        assert!(
            (sol.reduced_costs[j] - expected_rc).abs() <= 1e-8 * (1.0 + c_scale),
            "{}: reduced_costs[{}] mismatch",
            lp.name,
            j
        );
        let rc = s * expected_rc;
        if !lp.upper[j].is_finite() && lp.lower[j].is_finite() {
            max_dual_viol = max_dual_viol.max(-rc / c_scale);
            max_dual_abs_viol = max_dual_abs_viol.max(-rc);
        }
        if !lp.lower[j].is_finite() && lp.upper[j].is_finite() {
            max_dual_viol = max_dual_viol.max(rc / c_scale);
            max_dual_abs_viol = max_dual_abs_viol.max(rc);
        }
        if !lp.lower[j].is_finite() && !lp.upper[j].is_finite() {
            max_dual_viol = max_dual_viol.max(rc.abs() / c_scale);
            max_dual_abs_viol = max_dual_abs_viol.max(rc.abs());
        }
    }
    assert!(
        max_dual_viol <= tol && max_dual_abs_viol <= tol.max(1e-6),
        "{}: dual feasibility violation rel={:.3e} abs={:.3e} > {:.1e}",
        lp.name,
        max_dual_viol,
        max_dual_abs_viol,
        tol
    );

    // 5. Strong duality (mathematical certificate of optimality!).
    let dual_obj = eval_original_dual_obj(lp, &sol.dual, &aty);
    assert!(
        dual_obj.is_finite(),
        "{}: dual objective is not finite ({})",
        lp.name,
        dual_obj
    );
    let rel_gap = (sol.obj - dual_obj).abs() / (1.0 + sol.obj.abs() + dual_obj.abs());
    assert!(
        rel_gap <= tol,
        "{}: strong duality gap {:.3e} > {:.1e} (p={:.8}, d={:.8})",
        lp.name,
        rel_gap,
        tol,
        sol.obj,
        dual_obj
    );

    // 6. Crossover basis validity.
    if let Some(ref basis) = sol.basis {
        assert!(
            basis.is_valid(lp.n_rows(), lp.n_cols()),
            "{}: crossover basis failed Basis::is_valid({}, {})",
            lp.name,
            lp.n_rows(),
            lp.n_cols()
        );
        assert_eq!(res.stats.crossover.basis_rank, lp.n_rows());
    }
}

#[test]
fn amd_ordering_reduces_fill_on_2d_grid_and_arrow() {
    // 1. 12x12 2D grid graph (n = 144).
    let side = 12usize;
    let n = side * side;
    let mut adj = vec![Vec::new(); n];
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if r > 0 {
                adj[u].push(((r - 1) * side + c) as u32);
            }
            if r + 1 < side {
                adj[u].push(((r + 1) * side + c) as u32);
            }
            if c > 0 {
                adj[u].push((r * side + (c - 1)) as u32);
            }
            if c + 1 < side {
                adj[u].push((r * side + (c + 1)) as u32);
            }
        }
    }

    let perm = amd_order(n, &adj);
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &v in &perm {
        assert!(!seen[v], "duplicate vertex in AMD perm");
        seen[v] = true;
    }

    // 2. Arrow matrix (vertex 0 connected to all 1..n-1): AMD must push vertex 0 to the end!
    let na = 80usize;
    let mut arrow = vec![Vec::new(); na];
    for i in 1..na {
        arrow[0].push(i as u32);
        arrow[i].push(0);
    }
    let perm_a = amd_order(na, &arrow);
    assert_eq!(perm_a.len(), na);
    assert_eq!(
        *perm_a.last().unwrap(),
        0,
        "dense apex of arrow graph should be ordered last"
    );
}

#[test]
fn cholesky_woodbury_and_iterative_refinement_exact() {
    // Build a 100 x 140 matrix with sparse tridiagonal-like cols + 3 dense linking cols + 2 free cols.
    let m = 100usize;
    let n_sparse = 135usize;
    let n_dense = 3usize;
    let n_free = 2usize;
    let n = n_sparse + n_dense + n_free;

    let mut triplets = Vec::new();
    for j in 0..n_sparse {
        let r0 = j % m;
        let r1 = (j + 1) % m;
        let r2 = (j * 7 + 3) % m;
        triplets.push(Triplet::new(r0 as u32, j as u32, 2.0 + 0.01 * (j as f64)));
        if r1 != r0 {
            triplets.push(Triplet::new(r1 as u32, j as u32, -0.7));
        }
        if r2 != r0 && r2 != r1 {
            triplets.push(Triplet::new(r2 as u32, j as u32, 0.3));
        }
    }
    // 3 dense columns hitting every row.
    for k in 0..n_dense {
        let col = n_sparse + k;
        for r in 0..m {
            let v = ((r + 1 + k * 13) % 11) as f64 * 0.1 - 0.5;
            if v.abs() > 1e-9 {
                triplets.push(Triplet::new(r as u32, col as u32, v));
            }
        }
    }
    // 2 free columns.
    for k in 0..n_free {
        let col = n_sparse + n_dense + k;
        for r in (k..m).step_by(5) {
            triplets.push(Triplet::new(r as u32, col as u32, 1.2 - 0.3 * (k as f64)));
        }
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut var_kind = vec![StdVarKind::LowerOnly; n];
    var_kind[n - 2] = StdVarKind::Free;
    var_kind[n - 1] = StdVarKind::Free;

    let mut solver = NormalEqSolver::analyze(&csc, &var_kind);
    assert!(
        solver.n_woodbury_cols() >= n_dense + n_free,
        "expected dense+free columns in Woodbury border, got {}",
        solver.n_woodbury_cols()
    );

    let k_wb = solver.n_woodbury_cols();
    let mut d_full = vec![0.0f64; n];
    for j in 0..n {
        d_full[j] = if var_kind[j] == StdVarKind::Free {
            1e10
        } else {
            0.5 + ((j * 17) % 19) as f64 * 0.25
        };
    }
    let mut inv_d_u = vec![0.0f64; k_wb];
    let mut inv_d_u_true = vec![0.0f64; k_wb];
    for q in 0..k_wb {
        let j = solver.woodbury_orig_col(q);
        if var_kind[j] == StdVarKind::Free {
            inv_d_u_true[q] = 0.0;
            inv_d_u[q] = 1e-11;
        } else {
            inv_d_u_true[q] = 1.0 / d_full[j];
            inv_d_u[q] = 1.0 / d_full[j];
        }
    }

    solver.factorize(&d_full, &inv_d_u, 1e-11);

    // Plant exact solution (dy_true, dx_u_true) and compute exact RHS.
    let dy_true: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.13).sin()).collect();
    let dx_u_true: Vec<f64> = (0..k_wb).map(|q| 0.5 - 0.2 * (q as f64)).collect();

    let mut rhs_y = vec![0.0f64; m];
    let mut rhs_u = vec![0.0f64; k_wb];
    for j in 0..n {
        if let Some(q) = solver.woodbury_index(j) {
            let (rows, vals) = csc.col(j);
            let mut aty = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                rhs_y[r as usize] += v * dx_u_true[q];
                aty += v * dy_true[r as usize];
            }
            rhs_u[q] = aty - inv_d_u_true[q] * dx_u_true[q];
        } else {
            let (rows, vals) = csc.col(j);
            let mut aty = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                aty += v * dy_true[r as usize];
            }
            let s = d_full[j] * aty;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                rhs_y[r as usize] += v * s;
            }
        }
    }

    let mut dy = vec![0.0f64; m];
    let mut dx_u = vec![0.0f64; k_wb];
    solver.solve_refined(&csc, &d_full, &inv_d_u_true, &rhs_y, &rhs_u, &mut dy, &mut dx_u, 3);

    let err_y = dy
        .iter()
        .zip(dy_true.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let err_u = dx_u
        .iter()
        .zip(dx_u_true.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        err_y < 1e-10 && err_u < 1e-10,
        "Cholesky+Woodbury+IR solve error too large: err_y={:.3e}, err_u={:.3e}",
        err_y,
        err_u
    );
}

#[test]
fn synthetic_corner_cases_free_max_redundant_and_dense() {
    // 1. Maximization LP with free variable, upper-only variable, boxed variable,
    //    fixed variable, negative obj_offset, Range row, and a redundant duplicate row!
    //    max  2 x0 - 3 x1 + 4 x2 + 5 x3 - 10
    //    s.t. x0 + x1 + x2 + x3 = 10      (Eq)
    //         2 x0 + 2 x1 + 2 x2 + 2 x3 = 20  (redundant duplicate Eq row!)
    //         1 <= x0 - x1 <= 6           (Range)
    //         x2 <= 4                     (Le)
    //         x0 free, x1 in (-inf, 2], x2 in [0, 5], x3 fixed = 1
    let csc = CscMatrix::from_triplets(
        4,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(0, 3, 1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, 2.0),
            Triplet::new(1, 3, 2.0),
            Triplet::new(2, 0, 1.0),
            Triplet::new(2, 1, -1.0),
            Triplet::new(3, 2, 1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "corner_max_free_redundant".into(),
        sense: Sense::Max,
        obj_offset: -10.0,
        obj: vec![2.0, -3.0, 4.0, 5.0],
        lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 0.0, 1.0],
        upper: vec![f64::INFINITY, 2.0, 5.0, 1.0],
        row_sense: vec![RowSense::Eq, RowSense::Eq, RowSense::Range, RowSense::Le],
        rhs: vec![10.0, 20.0, 1.0, 4.0],
        range_val: vec![0.0, 0.0, 5.0, 0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };

    let res = solve_barrier(&lp, &BarrierConfig::default());
    assert_kkt_optimal(&lp, &res, 1e-7);
    // Analytic optimum: x3=1, x2=4, x0+x1=5, x0-x1<=6 -> x0=5.5, x1=-0.5
    // obj = 2(5.5) - 3(-0.5) + 4(4) + 5(1) - 10 = 11 + 1.5 + 16 + 5 - 10 = 23.5
    assert!(
        (res.solution.obj - 23.5).abs() < 1e-6,
        "expected obj 23.5, got {}",
        res.solution.obj
    );

    // 2. Negative `range_val` directly on `RowSense::Range` (`[rhs + range_val, rhs]`).
    let csc_neg_rng = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
    )
    .unwrap();
    let lp_neg_rng = LpProblem {
        name: "neg_range_val".into(),
        sense: Sense::Min,
        obj_offset: 3.0,
        obj: vec![2.0, 5.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 10.0],
        row_sense: vec![RowSense::Range],
        rhs: vec![8.0],
        range_val: vec![-3.0], // [5.0, 8.0]
        csc: csc_neg_rng,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let res_nr = solve_barrier(&lp_neg_rng, &BarrierConfig::default());
    assert_kkt_optimal(&lp_neg_rng, &res_nr, 1e-7);
    // Min 2*x0 + 5*x1 + 3 s.t. 5 <= x0+x1 <= 8, x >= 0 -> x0=5, x1=0, obj=13.
    assert!((res_nr.solution.obj - 13.0).abs() < 1e-6);

    // 3. Zero-row LP (Min optimal + unbounded check).
    let lp_zero_rows = LpProblem {
        name: "zero_rows_opt".into(),
        sense: Sense::Min,
        obj_offset: 1.5,
        obj: vec![3.0, -2.0],
        lower: vec![1.0, 0.0],
        upper: vec![f64::INFINITY, 4.0],
        row_sense: vec![],
        rhs: vec![],
        range_val: vec![],
        csc: CscMatrix::zeros(0, 2),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let res_zr = solve_barrier(&lp_zero_rows, &BarrierConfig::default());
    assert_kkt_optimal(&lp_zero_rows, &res_zr, 1e-7);
    // x0=1, x1=4 -> 3 - 8 + 1.5 = -3.5
    assert!((res_zr.solution.obj - (-3.5)).abs() < 1e-7);

    // 4. Empty infeasible row after fixed-variable substitution.
    let lp_empty_inf = LpProblem {
        name: "empty_row_infeas".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0],
        lower: vec![2.0],
        upper: vec![2.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![5.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1.0)]).unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let res_ei = solve_barrier(&lp_empty_inf, &BarrierConfig::default());
    assert_eq!(res_ei.solution.status, LpStatus::Infeasible);
}

#[test]
fn end_to_end_woodbury_dense_and_free_columns_lp() {
    // 100 rows, 180 sparse boxed vars + 4 completely dense linking columns + 3 free vars.
    let m = 100usize;
    let n_sparse = 180usize;
    let n_dense = 4usize;
    let n_free = 3usize;
    let n = n_sparse + n_dense + n_free;

    let mut triplets = Vec::new();
    let mut obj = vec![0.0f64; n];
    let mut lower = vec![0.0f64; n];
    let mut upper = vec![10.0f64; n];

    for j in 0..n_sparse {
        let r0 = j % m;
        let r1 = (j + 11) % m;
        triplets.push(Triplet::new(r0 as u32, j as u32, 1.5));
        if r1 != r0 {
            triplets.push(Triplet::new(r1 as u32, j as u32, 0.5));
        }
        obj[j] = 1.0 + ((j * 7) % 13) as f64 * 0.2;
    }
    // 4 dense columns hitting all 100 rows (triggers Woodbury dense-column splitting!).
    for k in 0..n_dense {
        let j = n_sparse + k;
        for r in 0..m {
            triplets.push(Triplet::new(
                r as u32,
                j as u32,
                0.2 + 0.05 * ((r + k) % 5) as f64,
            ));
        }
        obj[j] = -2.0 - (k as f64);
        lower[j] = 0.0;
        upper[j] = 2.0;
    }
    // 3 free columns coupled to rows (triggers Woodbury free-column handling!).
    for k in 0..n_free {
        let j = n_sparse + n_dense + k;
        for r in (k..m).step_by(4) {
            let sign = if (r / 4) % 2 == 0 { 1.0 } else { -1.0 };
            triplets.push(Triplet::new(r as u32, j as u32, sign * 0.4));
        }
        obj[j] = 0.1 * ((k as f64) - 1.0);
        lower[j] = f64::NEG_INFINITY;
        upper[j] = f64::INFINITY;
    }

    // Build RHS from a strictly interior feasible point `x_feas` so feasibility is guaranteed.
    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut x_feas = vec![1.0f64; n];
    for k in 0..n_free {
        x_feas[n_sparse + n_dense + k] = -0.5 + 0.5 * (k as f64);
    }
    let mut rhs = vec![0.0f64; m];
    csc.mul_vec(&x_feas, &mut rhs);

    let lp = LpProblem {
        name: "woodbury_dense_and_free".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower,
        upper,
        row_sense: vec![RowSense::Eq; m],
        rhs,
        range_val: vec![0.0; m],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };

    let res = solve_barrier(&lp, &BarrierConfig::default());
    assert!(
        res.stats.n_woodbury_cols >= n_dense + n_free,
        "expected >= {} Woodbury columns, got {}",
        n_dense + n_free,
        res.stats.n_woodbury_cols
    );
    assert_kkt_optimal(&lp, &res, 1e-7);

    // Also verify unscaled mode and no-crossover mode agree to 1e-7!
    let mut cfg_unscaled = BarrierConfig::default();
    cfg_unscaled.enable_scaling = false;
    cfg_unscaled.run_crossover = false;
    let res_unscaled = solve_barrier(&lp, &cfg_unscaled);
    assert_kkt_optimal(&lp, &res_unscaled, 1e-7);
    assert!(res_unscaled.solution.basis.is_none());
    assert!(
        (res.solution.obj - res_unscaled.solution.obj).abs() <= 1e-7 * (1.0 + res.solution.obj.abs()),
        "scaled ({}) vs unscaled ({}) objective mismatch",
        res.solution.obj,
        res_unscaled.solution.obj
    );
}

#[test]
fn all_synthetic_mps_instances() {
    let cfg = BarrierConfig::default();

    // Exact pure-LP optimal synthetic instances:
    let exact_lps = [
        ("bench/miplib/synthetic/syn_01_pure_lp.mps", 6.6),
        ("bench/miplib/synthetic/syn_05_ranges.mps", -1.0),
        ("bench/miplib/synthetic/syn_08_infeasible_mip.mps", 1.5),
        ("bench/miplib/synthetic/syn_10_beale_cycling.mps", -1.25),
    ];
    for (path, expected_obj) in exact_lps {
        let lp = load_lp(path);
        let res = solve_barrier(&lp, &cfg);
        assert_kkt_optimal(&lp, &res, 1e-7);
        assert!(
            (res.solution.obj - expected_obj).abs() <= 1e-7 * (1.0 + expected_obj.abs()),
            "{}: expected {}, got {}",
            lp.name,
            expected_obj,
            res.solution.obj
        );
        eprintln!(
            "  [SYN] {:24} status={:?} obj={:12.6} iters={:2} time={:.3}ms",
            lp.name,
            res.solution.status,
            res.solution.obj,
            res.stats.iterations,
            res.solution.solve_time_s * 1e3
        );
    }

    // Feasible MILP synthetic LP relaxations (check KKT optimality + relaxation bound vs MIP ref):
    let mip_relaxations = [
        ("bench/miplib/synthetic/syn_02_pure_ip.mps", Sense::Min, -22.0),
        ("bench/miplib/synthetic/syn_03_milp.mps", Sense::Min, 23.5),
        ("bench/miplib/synthetic/syn_04_objsense_max.mps", Sense::Max, 24.0),
        ("bench/miplib/synthetic/syn_06_bounds.mps", Sense::Min, -16.5),
    ];
    for (path, sense, mip_ref) in mip_relaxations {
        let lp = load_lp(path);
        assert_eq!(lp.sense, sense);
        let res = solve_barrier(&lp, &cfg);
        assert_kkt_optimal(&lp, &res, 1e-7);
        match sense {
            Sense::Min => assert!(
                res.solution.obj <= mip_ref + 1e-5,
                "{}: LP relaxation {} > MIP opt {}",
                lp.name,
                res.solution.obj,
                mip_ref
            ),
            Sense::Max => assert!(
                res.solution.obj >= mip_ref - 1e-5,
                "{}: LP relaxation {} < MIP opt {}",
                lp.name,
                res.solution.obj,
                mip_ref
            ),
        }
        eprintln!(
            "  [SYN] {:24} status={:?} obj={:12.6} iters={:2} time={:.3}ms",
            lp.name,
            res.solution.status,
            res.solution.obj,
            res.stats.iterations,
            res.solution.solve_time_s * 1e3
        );
    }

    // Infeasible LP:
    let lp_inf = load_lp("bench/miplib/synthetic/syn_07_infeasible_lp.mps");
    let res_inf = solve_barrier(&lp_inf, &cfg);
    assert_eq!(
        res_inf.solution.status,
        LpStatus::Infeasible,
        "syn_07_infeasible_lp should be Infeasible, got {:?}",
        res_inf.solution.status
    );

    // Unbounded LP:
    let lp_unb = load_lp("bench/miplib/synthetic/syn_09_unbounded_lp.mps");
    let res_unb = solve_barrier(&lp_unb, &cfg);
    assert_eq!(
        res_unb.solution.status,
        LpStatus::Unbounded,
        "syn_09_unbounded_lp should be Unbounded, got {:?}",
        res_unb.solution.status
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn real_miplib2017_lp_relaxations() {
    let cfg = BarrierConfig::default();

    // 23 real MIPLIB 2017 instances spanning 18..1750 rows and 18..7195 columns
    // (including Tier 2 regression cases `gmu-35-40`, `swath1`, `timtab1`).
    let instances: [(&str, f64); 23] = [
        ("bench/miplib/flugpl.mps.gz", 1201500.0),
        ("bench/miplib/gr4x6.mps.gz", 202.35),
        ("bench/miplib/b-ball.mps.gz", -1.5),
        ("bench/miplib/gt2.mps.gz", 21166.0),
        ("bench/miplib/f2gap40400.mps.gz", 20772.0),
        ("bench/miplib/neos-5192052-neckar.mps.gz", -11670000.0),
        ("bench/miplib/opt1217.mps.gz", -16.0),
        ("bench/miplib/supportcase16.mps.gz", 288.0),
        ("bench/miplib/p0201.mps.gz", 7615.0),
        ("bench/miplib/dcmulti.mps.gz", 188182.0),
        ("bench/miplib/sp150x300d.mps.gz", 69.0),
        ("bench/miplib/nexp-50-20-1-1.mps.gz", 29.0),
        ("bench/miplib/khb05250.mps.gz", 106940226.0),
        ("bench/miplib/mod010.mps.gz", 6548.0),
        ("bench/miplib/eil33-2.mps.gz", 934.007916),
        ("bench/miplib/pg5_34.mps.gz", -14339.35345),
        ("bench/miplib/tr12-30.mps.gz", 130596.0),
        ("bench/miplib/p200x1188c.mps.gz", 15078.0),
        ("bench/miplib/beasleyC3.mps.gz", 754.0),
        ("bench/miplib/air05.mps.gz", 26374.0),
        ("bench/miplib/gmu-35-40.mps.gz", -2406733.3688),
        ("bench/miplib/swath1.mps.gz", 379.07129575),
        ("bench/miplib/timtab1.mps.gz", 764772.0),
    ];

    eprintln!("\nMIPLIB 2017 LP Relaxation Barrier + Crossover Results:");
    for (path, mip_ref_obj) in instances {
        let lp = load_lp(path);
        let res = solve_barrier(&lp, &cfg);
        eprintln!(
            "  {:16} {:4}x{:<4} nnz={:<5} iters={:2} ipm={:6.2}ms xover={:5.2}ms nnzL={:<6} sup={:<4} wb={:<2} reg={:<3} obj={:14.4} gap={:.1e} p={:.1e} d={:.1e} xclean={}",
            lp.name,
            lp.n_rows(),
            lp.n_cols(),
            lp.nnz(),
            res.stats.iterations,
            res.stats.barrier_time_s * 1e3,
            res.stats.crossover_time_s * 1e3,
            res.stats.nnz_l,
            res.stats.n_supernodes,
            res.stats.n_woodbury_cols,
            res.stats.total_reg_pivots,
            res.solution.obj,
            res.stats.rel_gap,
            res.stats.primal_res,
            res.stats.dual_res,
            res.stats.crossover.used_crossover_primal,
        );
        assert_kkt_optimal(&lp, &res, 1e-7);
        assert!(
            res.solution.obj <= mip_ref_obj + 1e-4 * (1.0 + mip_ref_obj.abs()),
            "{}: LP relaxation {} exceeds MIP reference {}",
            lp.name,
            res.solution.obj,
            mip_ref_obj
        );
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn regression_gmu3540_swath1_timtab1_verif_pod_b() {
    let cfg = BarrierConfig::default();

    // 1. `gmu-35-40`: strict unscaled dual sign feasibility with crossover enabled.
    let lp_gmu = load_lp("bench/miplib/gmu-35-40.mps.gz");
    let res_gmu = solve_barrier(&lp_gmu, &cfg);
    assert_kkt_optimal(&lp_gmu, &res_gmu, 1e-7);
    assert!(res_gmu.stats.iterations < 50);
    for i in 0..lp_gmu.n_rows() {
        let (lo, hi) = lp_gmu.row_bounds(i);
        let yi = res_gmu.solution.dual[i];
        if !lo.is_finite() && hi.is_finite() {
            assert!(
                yi <= 1e-7,
                "gmu-35-40 Le row {} has positive dual {:.3e}",
                i,
                yi
            );
        }
        if lo.is_finite() && !hi.is_finite() {
            assert!(
                yi >= -1e-7,
                "gmu-35-40 Ge row {} has negative dual {:.3e}",
                i,
                yi
            );
        }
    }

    // Also verify `eval_original_dual_obj` rejects a 1e-3 wrong-sign dual even when ||c||_inf = 1e6.
    let lp_bigc = LpProblem {
        name: "bigc_dual_sign".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1e6],
        lower: vec![0.0],
        upper: vec![10.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![5.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1.0)]).unwrap(),
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let bad_y = [7e-3f64]; // invalid positive dual on Le row!
    let mut aty = [0.0f64];
    lp_bigc.csc.mul_transpose_vec(&bad_y, &mut aty);
    assert_eq!(eval_original_dual_obj(&lp_bigc, &bad_y, &aty), f64::NEG_INFINITY);

    // 2. `swath1`: converges cleanly well below 50 iters and matches HiGHS `334.4968581`.
    let lp_swath = load_lp("bench/miplib/swath1.mps.gz");
    let res_swath = solve_barrier(&lp_swath, &cfg);
    assert_kkt_optimal(&lp_swath, &res_swath, 1e-7);
    assert!(
        res_swath.stats.iterations < 50,
        "swath1 took too many iters: {}",
        res_swath.stats.iterations
    );
    let swath_ref = 334.4968581f64;
    assert!(
        (res_swath.solution.obj - swath_ref).abs() <= 1e-6 * (1.0 + swath_ref.abs()),
        "swath1 obj {} != {}",
        res_swath.solution.obj,
        swath_ref
    );

    // 3. `timtab1`: converges cleanly well below 50 iters and matches HiGHS `28694.0`.
    let lp_timtab = load_lp("bench/miplib/timtab1.mps.gz");
    let res_timtab = solve_barrier(&lp_timtab, &cfg);
    assert_kkt_optimal(&lp_timtab, &res_timtab, 1e-7);
    assert!(
        res_timtab.stats.iterations < 50,
        "timtab1 took too many iters: {}",
        res_timtab.stats.iterations
    );
    let timtab_ref = 28694.0f64;
    assert!(
        (res_timtab.solution.obj - timtab_ref).abs() <= 1e-6 * (1.0 + timtab_ref.abs()),
        "timtab1 obj {} != {}",
        res_timtab.solution.obj,
        timtab_ref
    );
}

#[test]
fn relaxed_amalgamation_and_multithreaded_woodbury_parity() {
    // 600-row LP with 24 dense linking columns + 4 free columns so `m >= 500` activates
    // parallel multi-RHS Woodbury solve (`W = L^{-1} P A_u` in 8-RHS batches + `dsyrk_lower`)
    // and exercises relaxed supernode amalgamation (`amalg_zeros = 0` vs `32`).
    let m = 520usize;
    let n_sparse = 700usize;
    let n_dense = 20usize;
    let n_free = 4usize;
    let n = n_sparse + n_dense + n_free;

    let mut triplets = Vec::new();
    let mut obj = vec![0.0f64; n];
    let mut lower = vec![0.0f64; n];
    let mut upper = vec![10.0f64; n];

    for j in 0..n_sparse {
        let r0 = j % m;
        let r1 = (j + 1) % m;
        let r2 = (j + 17) % m;
        triplets.push(Triplet::new(r0 as u32, j as u32, 2.0));
        if r1 != r0 {
            triplets.push(Triplet::new(r1 as u32, j as u32, -0.5));
        }
        if r2 != r0 && r2 != r1 {
            triplets.push(Triplet::new(r2 as u32, j as u32, 0.25));
        }
        obj[j] = 1.0 + ((j * 11) % 17) as f64 * 0.15;
    }
    for k in 0..n_dense {
        let j = n_sparse + k;
        for r in (0..m).step_by(2) {
            triplets.push(Triplet::new(
                r as u32,
                j as u32,
                0.15 + 0.03 * ((r + k) % 7) as f64,
            ));
        }
        obj[j] = -1.5 - 0.1 * (k as f64);
        upper[j] = 1.5;
    }
    for k in 0..n_free {
        let j = n_sparse + n_dense + k;
        for r in (k..m).step_by(7) {
            let sgn = if (r / 7) % 2 == 0 { 1.0 } else { -1.0 };
            triplets.push(Triplet::new(r as u32, j as u32, sgn * 0.3));
        }
        obj[j] = 0.05 * ((k as f64) - 1.5);
        lower[j] = f64::NEG_INFINITY;
        upper[j] = f64::INFINITY;
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut x_feas = vec![0.8f64; n];
    for k in 0..n_free {
        x_feas[n_sparse + n_dense + k] = -0.2 + 0.15 * (k as f64);
    }
    let mut rhs = vec![0.0f64; m];
    csc.mul_vec(&x_feas, &mut rhs);

    let lp = LpProblem {
        name: "mt_woodbury_520".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj,
        lower,
        upper,
        row_sense: vec![RowSense::Eq; m],
        rhs,
        range_val: vec![0.0; m],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };

    let mut cfg_1t = BarrierConfig::default();
    cfg_1t.threads = 1;
    cfg_1t.amalg_zeros = 32;
    let res_1t = solve_barrier(&lp, &cfg_1t);
    assert_kkt_optimal(&lp, &res_1t, 1e-7);
    assert!(res_1t.stats.n_woodbury_cols >= n_dense + n_free);

    let mut cfg_4t = BarrierConfig::default();
    cfg_4t.threads = 4;
    cfg_4t.amalg_zeros = 32;
    let res_4t = solve_barrier(&lp, &cfg_4t);
    assert_kkt_optimal(&lp, &res_4t, 1e-7);
    assert!(
        (res_1t.solution.obj - res_4t.solution.obj).abs() <= 1e-7 * (1.0 + res_1t.solution.obj.abs()),
        "1T ({}) vs 4T ({}) objective mismatch",
        res_1t.solution.obj,
        res_4t.solution.obj
    );

    let mut cfg_no_amalg = BarrierConfig::default();
    cfg_no_amalg.amalg_zeros = 0;
    let res_no_amalg = solve_barrier(&lp, &cfg_no_amalg);
    assert_kkt_optimal(&lp, &res_no_amalg, 1e-7);
    assert!(
        res_1t.stats.n_supernodes <= res_no_amalg.stats.n_supernodes,
        "relaxed amalgamation should not increase supernode count ({} vs {})",
        res_1t.stats.n_supernodes,
        res_no_amalg.stats.n_supernodes
    );
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn all_40_miplib2017_tier1_tier2_tier3_plus_dano3_3() {
    // All 40 MIPLIB 2017 LP relaxations with exact HiGHS 1.16.1 optimal LP reference objectives!
    let instances: [(&str, f64); 40] = [
        // Tier 1 (15)
        ("bench/miplib/f2gap40400.mps.gz", 20650.89815),
        ("bench/miplib/gr4x6.mps.gz", 185.55),
        ("bench/miplib/opt1217.mps.gz", -20.02139037),
        ("bench/miplib/flugpl.mps.gz", 1167185.726),
        ("bench/miplib/gt2.mps.gz", 13460.23307),
        ("bench/miplib/supportcase16.mps.gz", 272.0),
        ("bench/miplib/sp150x300d.mps.gz", 4.89111184),
        ("bench/miplib/neos-5192052-neckar.mps.gz", -11980000.0),
        ("bench/miplib/b-ball.mps.gz", -1.818181818),
        ("bench/miplib/nexp-50-20-1-1.mps.gz", 12.03030303),
        ("bench/miplib/khb05250.mps.gz", 95919464.0),
        ("bench/miplib/mod010.mps.gz", 6532.083333),
        ("bench/miplib/p200x1188c.mps.gz", 5678.607089),
        ("bench/miplib/p0201.mps.gz", 6875.0),
        ("bench/miplib/dcmulti.mps.gz", 183975.5397),
        // Tier 2 (15)
        ("bench/miplib/gen-ip054.mps.gz", 6765.209043),
        ("bench/miplib/gen-ip002.mps.gz", -4840.541961),
        ("bench/miplib/pk1.mps.gz", 0.0),
        ("bench/miplib/markshare_4_0.mps.gz", 0.0),
        ("bench/miplib/mas76.mps.gz", 38893.90364),
        ("bench/miplib/mas74.mps.gz", 10482.79528),
        ("bench/miplib/mik-250-20-75-4.mps.gz", -61651.2271),
        ("bench/miplib/air05.mps.gz", 25877.60927),
        ("bench/miplib/eil33-2.mps.gz", 811.2789961),
        ("bench/miplib/swath1.mps.gz", 334.4968581),
        ("bench/miplib/beasleyC3.mps.gz", 40.42682927),
        ("bench/miplib/tr12-30.mps.gz", 14210.42652),
        ("bench/miplib/pg5_34.mps.gz", -16646.58602),
        ("bench/miplib/timtab1.mps.gz", 28694.0),
        ("bench/miplib/gmu-35-40.mps.gz", -2406943.556),
        // Tier 3 (10)
        ("bench/miplib/neos859080.mps.gz", 1.0),
        ("bench/miplib/fhnw-binpack4-4.mps.gz", 0.0),
        ("bench/miplib/stein45inf.mps.gz", 22.0),
        ("bench/miplib/glass4.mps.gz", 800002400.0),
        ("bench/miplib/neos-1112787.mps.gz", 499999999900.0),
        ("bench/miplib/ta1-UUM.mps.gz", 3693674.557),
        ("bench/miplib/breastcancer-regularized.mps.gz", 0.0004665581267),
        ("bench/miplib/markshare2.mps.gz", 0.0),
        ("bench/miplib/noswot.mps.gz", -43.0),
        ("bench/miplib/dano3_3.mps.gz", 576.2316203),
    ];

    let cfg = BarrierConfig::default();
    for (path, ref_obj) in instances {
        let lp = load_lp(path);
        let res = solve_barrier(&lp, &cfg);
        assert_kkt_optimal(&lp, &res, 1e-6);
        let rel_err = (res.solution.obj - ref_obj).abs() / (1.0 + ref_obj.abs());
        assert!(
            rel_err < 1e-6,
            "{}: obj {:.10} differs from HiGHS ref {:.10} (rel_err={:.3e})",
            lp.name,
            res.solution.obj,
            ref_obj,
            rel_err
        );
    }
}

#[test]
#[ignore = "timing-sensitive benchmark"]
fn regression_dano3_3_strict_deadline_compliance() {
    let lp = load_lp("bench/miplib/dano3_3.mps.gz");

    // 1. Immediate zero-budget deadline exits immediately with TimeLimit.
    let mut cfg_zero = BarrierConfig::default();
    cfg_zero.time_limit_s = 0.0;
    let t_zero = std::time::Instant::now();
    let res_zero = solve_barrier(&lp, &cfg_zero);
    let wall_zero = t_zero.elapsed().as_secs_f64();
    assert_eq!(res_zero.solution.status, LpStatus::TimeLimit);
    assert!(
        wall_zero < 0.05,
        "dano3_3 zero time_limit overran: wall={:.3}s",
        wall_zero
    );

    // 2. Ultra-short 10ms deadline hits during symbolic analysis / initial Cholesky and exits promptly.
    let mut cfg_short = BarrierConfig::default();
    cfg_short.time_limit_s = 0.01;
    let t_short = std::time::Instant::now();
    let res_short = solve_barrier(&lp, &cfg_short);
    let wall_short = t_short.elapsed().as_secs_f64();
    assert_eq!(res_short.solution.status, LpStatus::TimeLimit);
    assert!(
        wall_short < 0.10,
        "dano3_3 10ms time_limit overran symbolic/initial setup: wall={:.4}s",
        wall_short
    );

    // 3. Direct crossover deadline check with already-expired deadline returns None immediately.
    let zeros_n = vec![0.0f64; lp.n_cols()];
    let zeros_m = vec![0.0f64; lp.n_rows()];
    assert!(
        crate::crossover::run_crossover_with_deadline(
            &lp,
            &zeros_n,
            &zeros_m,
            &zeros_n,
            Some(std::time::Instant::now())
        )
        .is_none()
    );

    // 4. Tight 0.5s deadline on dano3_3 exits cleanly in < 0.75s with TimeLimit
    //    (and verifies symbolic analysis / Cholesky / IPM / crossover all honor deadline).
    let mut cfg = BarrierConfig::default();
    cfg.time_limit_s = 0.5;
    let t0 = std::time::Instant::now();
    let res = solve_barrier(&lp, &cfg);
    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "nm-barrier dano3_3 (tl=0.5s): status={:?} wall={:.4}s barrier={:.4}s cross={:.4}s iters={}",
        res.solution.status,
        wall,
        res.stats.barrier_time_s,
        res.stats.crossover_time_s,
        res.stats.iterations
    );
    assert_eq!(
        res.solution.status,
        LpStatus::TimeLimit,
        "expected TimeLimit on dano3_3 at tl=0.5s, got {:?} in {:.4}s",
        res.solution.status,
        wall
    );
    assert!(
        wall < 0.75,
        "nm-barrier dano3_3 overran 0.5s deadline: wall={:.4}s >= 0.75s",
        wall
    );
}
