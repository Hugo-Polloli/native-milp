use nm_core::{
    Basis, BasisStatus, CscMatrix, Cut, CutKind, LpProblem, MipProblem, RowSense, Sense, Triplet,
    VarType, Xoshiro256PlusPlus,
};
use nm_cuts_gmi::{
    finalize_le_cut, generate_gmi_cut, generate_gmi_cuts, generate_mir_cuts, gmi_multiplier_cont,
    gmi_multiplier_int, mir_function, CutHygieneConfig, GmiConfig, GmiGenerator, LogicalConvention,
    MirConfig, MirGenerator, RejectReason, TableauRow, VarBound, VarBoundKind, VarBoundTable,
};

// ============================================================================
// Small exact dense LP helper for tests (solves bounded LPs & extracts exact
// simplex bases + tableau rows under Activity, NegActivity, and StandardSlack)
// ============================================================================

/// Solves a linear system `A * x = b` via Gaussian elimination with partial pivoting.
fn solve_dense(a_in: &[Vec<f64>], b_in: &[f64]) -> Option<Vec<f64>> {
    let m = a_in.len();
    if m == 0 {
        return Some(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..m {
        let mut piv_row = col;
        let mut piv_abs = a[col][col].abs();
        for r in (col + 1)..m {
            let v = a[r][col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if piv_abs < 1e-10 {
            return None;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..m {
            let factor = a[r][col] / diag;
            if factor == 0.0 {
                continue;
            }
            a[r][col] = 0.0;
            for c in (col + 1)..m {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; m];
    for r in (0..m).rev() {
        let mut s = b[r];
        for c in (r + 1)..m {
            s -= a[r][c] * x[c];
        }
        x[r] = s / a[r][r];
    }
    Some(x)
}

/// Computes `B^{-1}` for an `m x m` matrix `B`.
fn invert_dense(b: &[Vec<f64>]) -> Option<Vec<Vec<f64>>> {
    let m = b.len();
    let mut inv = vec![vec![0.0; m]; m];
    for j in 0..m {
        let mut e = vec![0.0; m];
        e[j] = 1.0;
        let col = solve_dense(b, &e)?;
        for i in 0..m {
            inv[i][j] = col[i];
        }
    }
    Some(inv)
}

struct TestLpVertex {
    x: Vec<f64>,
    dual: Vec<f64>,
    basis_activity: Basis,
    tableau_activity: Vec<TableauRow>,
    basis_neg_activity: Basis,
    tableau_neg_activity: Vec<TableauRow>,
    basis_std_slack: Basis,
    tableau_std_slack: Vec<TableauRow>,
}

/// Finds a feasible basic vertex (minimizing `obj^T x` by enumerating/scanning candidate
/// bounded bases on small test problems) and builds exact simplex tableaux under all three
/// `LogicalConvention`s.
fn find_optimal_basic_vertex(mip: &MipProblem) -> Option<TestLpVertex> {
    let m = mip.n_rows();
    let n = mip.n_cols();
    let total = n + m;
    let csr = mip.lp.csc.to_csr();

    // Extended system in Activity form: A x - I s = 0, with bounds:
    //   0..n:   [lower[j], upper[j]]
    //   n..n+m: [row_lo[k], row_hi[k]]
    let mut lo = vec![0.0; total];
    let mut hi = vec![0.0; total];
    for j in 0..n {
        lo[j] = mip.lp.lower[j];
        hi[j] = mip.lp.upper[j];
    }
    for k in 0..m {
        let (rl, rh) = mip.lp.row_bounds(k);
        lo[n + k] = rl;
        hi[n + k] = rh;
    }

    // Build full m x (n + m) matrix M = [A, -I].
    let mut mat = vec![vec![0.0; total]; m];
    for i in 0..m {
        let (cols, vals) = csr.row(i);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            mat[i][c as usize] = v;
        }
        mat[i][n + i] = -1.0;
    }

    // Enumerate combinations of m basic variables from total <= 12 (fast for small test LPs).
    let mut best_obj = f64::INFINITY;
    let mut best_state: Option<(Vec<usize>, Vec<BasisStatus>, Vec<f64>, Vec<Vec<f64>>)> = None;

    let mut comb = vec![0usize; m];
    fn next_comb(comb: &mut [usize], total: usize) -> bool {
        let m = comb.len();
        for i in (0..m).rev() {
            if comb[i] < total - (m - i) {
                comb[i] += 1;
                for j in (i + 1)..m {
                    comb[j] = comb[j - 1] + 1;
                }
                return true;
            }
        }
        false
    }
    for i in 0..m {
        comb[i] = i;
    }

    let mut has_next = m <= total;
    let mut nonbasic_vars = Vec::with_capacity(n);

    while has_next {
        let mut is_basic = vec![false; total];
        for &b in &comb {
            is_basic[b] = true;
        }

        // Build B matrix and invert.
        let mut b_mat = vec![vec![0.0; m]; m];
        for r in 0..m {
            for (c_pos, &b_var) in comb.iter().enumerate() {
                b_mat[r][c_pos] = mat[r][b_var];
            }
        }

        if let Some(b_inv) = invert_dense(&b_mat) {
            nonbasic_vars.clear();
            for v in 0..total {
                if !is_basic[v] {
                    nonbasic_vars.push(v);
                }
            }

            // Enumerate non-basic bound assignments (AtLower / AtUpper / Fixed).
            let mut choices: Vec<Vec<(BasisStatus, f64)>> = Vec::with_capacity(nonbasic_vars.len());
            let mut valid_nb = true;
            for &v in &nonbasic_vars {
                let mut opts = Vec::new();
                if lo[v].is_finite() && hi[v].is_finite() && (hi[v] - lo[v]).abs() == 0.0 {
                    opts.push((BasisStatus::Fixed, lo[v]));
                } else {
                    if lo[v].is_finite() {
                        opts.push((BasisStatus::AtLower, lo[v]));
                    }
                    if hi[v].is_finite() {
                        opts.push((BasisStatus::AtUpper, hi[v]));
                    }
                    if !lo[v].is_finite() && !hi[v].is_finite() {
                        opts.push((BasisStatus::Free, 0.0));
                    }
                }
                if opts.is_empty() {
                    valid_nb = false;
                    break;
                }
                choices.push(opts);
            }

            if valid_nb {
                let total_assigns: usize = choices.iter().map(Vec::len).product();
                for mask in 0..total_assigns {
                    let mut rem = mask;
                    let mut x_full = vec![0.0; total];
                    let mut statuses = vec![BasisStatus::Basic; total];
                    for (idx, &v) in nonbasic_vars.iter().enumerate() {
                        let k = choices[idx].len();
                        let pick = rem % k;
                        rem /= k;
                        let (st, val) = choices[idx][pick];
                        statuses[v] = st;
                        x_full[v] = val;
                    }

                    // Solve B * x_B = -N * x_N.
                    let mut rhs = vec![0.0; m];
                    for r in 0..m {
                        let mut s = 0.0;
                        for &v in &nonbasic_vars {
                            s -= mat[r][v] * x_full[v];
                        }
                        rhs[r] = s;
                    }
                    let mut feasible = true;
                    for (b_pos, &b_var) in comb.iter().enumerate() {
                        let mut val = 0.0;
                        for r in 0..m {
                            val += b_inv[b_pos][r] * rhs[r];
                        }
                        if val < lo[b_var] - 1e-8 || val > hi[b_var] + 1e-8 {
                            feasible = false;
                            break;
                        }
                        x_full[b_var] = val;
                    }

                    if feasible {
                        // Prefer vertices with fractional integer variables so cut tests are non-trivial,
                        // breaking ties by objective value.
                        let obj: f64 = (0..n).map(|j| mip.lp.obj[j] * x_full[j]).sum();
                        let obj_signed = mip.lp.sense.sign() * obj;
                        if obj_signed < best_obj - 1e-9 {
                            best_obj = obj_signed;
                            best_state = Some((comb.clone(), statuses, x_full, b_inv.clone()));
                        }
                    }
                }
            }
        }

        has_next = next_comb(&mut comb, total);
    }

    let (basic_list, statuses_act, x_full, b_inv) = best_state?;
    let x = x_full[..n].to_vec();

    // Compute dual multipliers y^T = c_B^T B^{-1}.
    let mut dual = vec![0.0; m];
    for r in 0..m {
        let mut s = 0.0;
        for (b_pos, &b_var) in basic_list.iter().enumerate() {
            let cb = if b_var < n { mip.lp.obj[b_var] } else { 0.0 };
            s += cb * b_inv[b_pos][r];
        }
        dual[r] = s;
    }

    // Build Activity basis & tableau rows.
    let mut basis_activity = Basis::new(statuses_act[..n].to_vec(), statuses_act[n..].to_vec());
    basis_activity.basic_vars = basic_list.iter().map(|&v| v as u32).collect();

    let mut tableau_activity = Vec::new();
    let mut tableau_neg_activity = Vec::new();
    let mut tableau_std_slack = Vec::new();

    // Build NegActivity basis (s_k' = -s_k flips AtLower <-> AtUpper for row statuses).
    let mut row_status_neg = Vec::with_capacity(m);
    for k in 0..m {
        row_status_neg.push(match statuses_act[n + k] {
            BasisStatus::AtLower => BasisStatus::AtUpper,
            BasisStatus::AtUpper => BasisStatus::AtLower,
            other => other,
        });
    }
    let mut basis_neg_activity = Basis::new(statuses_act[..n].to_vec(), row_status_neg);
    basis_neg_activity.basic_vars = basic_list.iter().map(|&v| v as u32).collect();

    // Build StandardSlack basis:
    // - Le: s_std = U - s_act -> AtUpper(act) becomes AtLower(std)
    // - Ge: s_std = s_act - L -> AtLower(act) stays AtLower(std)
    // - Eq: Fixed
    // - Range: s_std = s_act - L in [0, U - L] -> AtLower stays AtLower, AtUpper stays AtUpper
    let mut row_status_std = Vec::with_capacity(m);
    for k in 0..m {
        let st = match mip.lp.row_sense[k] {
            RowSense::Le => match statuses_act[n + k] {
                BasisStatus::AtUpper => BasisStatus::AtLower,
                other => other,
            },
            RowSense::Ge | RowSense::Range => statuses_act[n + k],
            RowSense::Eq => {
                if statuses_act[n + k] == BasisStatus::Basic {
                    BasisStatus::Basic
                } else {
                    BasisStatus::Fixed
                }
            }
        };
        row_status_std.push(st);
    }
    let mut basis_std_slack = Basis::new(statuses_act[..n].to_vec(), row_status_std);
    basis_std_slack.basic_vars = basic_list.iter().map(|&v| v as u32).collect();

    for (b_pos, &b_var) in basic_list.iter().enumerate() {
        if b_var >= n {
            continue;
        }
        let mut nb_vars = Vec::new();
        let mut nb_act = Vec::new();
        let mut nb_neg = Vec::new();
        let mut nb_std = Vec::new();

        for v in 0..total {
            if statuses_act[v] == BasisStatus::Basic {
                continue;
            }
            // alpha_v = (B^{-1} M_{:, v})[b_pos]
            let mut alpha = 0.0;
            for r in 0..m {
                alpha += b_inv[b_pos][r] * mat[r][v];
            }
            if alpha.abs() <= 1e-15 {
                continue;
            }
            nb_vars.push(v as u32);
            nb_act.push(alpha);
            if v < n {
                nb_neg.push(alpha);
                nb_std.push(alpha);
            } else {
                let k = v - n;
                // In NegActivity: s_neg = -s_act => alpha * (s_act - s_act*) = (-alpha) * (s_neg - s_neg*)
                nb_neg.push(-alpha);
                // In StandardSlack:
                // Le: s_std = U - s_act => s_act - s_act* = -(s_std - s_std*) => coeff is -alpha
                // Ge/Range/Eq: s_std = s_act - L => s_act - s_act* = +(s_std - s_std*) => coeff is +alpha
                let std_alpha = match mip.lp.row_sense[k] {
                    RowSense::Le => -alpha,
                    RowSense::Ge | RowSense::Range | RowSense::Eq => alpha,
                };
                nb_std.push(std_alpha);
            }
        }

        tableau_activity.push(TableauRow::new(
            b_var as u32,
            x_full[b_var],
            nb_vars.clone(),
            nb_act,
        ));
        tableau_neg_activity.push(TableauRow::new(
            b_var as u32,
            x_full[b_var],
            nb_vars.clone(),
            nb_neg,
        ));
        tableau_std_slack.push(TableauRow::new(
            b_var as u32,
            x_full[b_var],
            nb_vars,
            nb_std,
        ));
    }

    Some(TestLpVertex {
        x,
        dual,
        basis_activity,
        tableau_activity,
        basis_neg_activity,
        tableau_neg_activity,
        basis_std_slack,
        tableau_std_slack,
    })
}

/// Checks if a full primal vector `x` satisfies all variable bounds and row constraints of `mip`.
fn is_mip_point_feasible(mip: &MipProblem, x: &[f64], tol: f64) -> bool {
    let n = mip.n_cols();
    for j in 0..n {
        if x[j] < mip.lp.lower[j] - tol || x[j] > mip.lp.upper[j] + tol {
            return false;
        }
        if mip.var_types[j].is_integral() && (x[j] - x[j].round()).abs() > tol {
            return false;
        }
    }
    let acts = mip.lp.eval_row_activities(x);
    for i in 0..mip.n_rows() {
        let (lo, hi) = mip.lp.row_bounds(i);
        if acts[i] < lo - tol || acts[i] > hi + tol {
            return false;
        }
    }
    true
}

/// Enumerates all feasible integer solutions (for pure-integer MILPs) or all vertices of the
/// continuous slice for every integer assignment (for mixed-integer MILPs with 1-2 continuous vars).
fn enumerate_feasible_points(mip: &MipProblem) -> Vec<Vec<f64>> {
    let n = mip.n_cols();
    let int_cols: Vec<usize> = (0..n)
        .filter(|&j| mip.var_types[j].is_integral())
        .collect();
    let cont_cols: Vec<usize> = (0..n)
        .filter(|&j| !mip.var_types[j].is_integral())
        .collect();

    let mut ranges: Vec<(i32, i32)> = Vec::with_capacity(int_cols.len());
    for &j in &int_cols {
        let l = mip.lp.lower[j].ceil() as i32;
        let u = mip.lp.upper[j].floor() as i32;
        if l > u {
            return Vec::new();
        }
        ranges.push((l, u));
    }

    let mut pts = Vec::new();
    let mut cur_x = vec![0.0; n];
    let csr = mip.lp.csc.to_csr();

    fn recurse_int(
        depth: usize,
        int_cols: &[usize],
        cont_cols: &[usize],
        ranges: &[(i32, i32)],
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        cur_x: &mut [f64],
        pts: &mut Vec<Vec<f64>>,
    ) {
        if depth == int_cols.len() {
            if cont_cols.is_empty() {
                if is_mip_point_feasible(mip, cur_x, 1e-8) {
                    pts.push(cur_x.to_vec());
                }
            } else if cont_cols.len() == 1 {
                // Exact 1D interval for the single continuous variable: check both endpoints!
                let c0 = cont_cols[0];
                let mut lo = mip.lp.lower[c0];
                let mut hi = mip.lp.upper[c0];
                for i in 0..mip.n_rows() {
                    let (cols, vals) = csr.row(i);
                    let mut fixed_sum = 0.0;
                    let mut a_c = 0.0;
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        if c as usize == c0 {
                            a_c = v;
                        } else {
                            fixed_sum += v * cur_x[c as usize];
                        }
                    }
                    let (rlo, rhi) = mip.lp.row_bounds(i);
                    if a_c.abs() <= 1e-12 {
                        if fixed_sum < rlo - 1e-8 || fixed_sum > rhi + 1e-8 {
                            return;
                        }
                    } else if a_c > 0.0 {
                        if rlo.is_finite() {
                            lo = lo.max((rlo - fixed_sum) / a_c);
                        }
                        if rhi.is_finite() {
                            hi = hi.min((rhi - fixed_sum) / a_c);
                        }
                    } else {
                        if rlo.is_finite() {
                            hi = hi.min((rlo - fixed_sum) / a_c);
                        }
                        if rhi.is_finite() {
                            lo = lo.max((rhi - fixed_sum) / a_c);
                        }
                    }
                }
                if lo <= hi + 1e-8 {
                    let lo_c = lo.min(hi);
                    let hi_c = hi.max(lo);
                    if lo_c.is_finite() {
                        cur_x[c0] = lo_c;
                        if is_mip_point_feasible(mip, cur_x, 1e-7) {
                            pts.push(cur_x.to_vec());
                        }
                    }
                    if hi_c.is_finite() && (hi_c - lo_c).abs() > 1e-9 {
                        cur_x[c0] = hi_c;
                        if is_mip_point_feasible(mip, cur_x, 1e-7) {
                            pts.push(cur_x.to_vec());
                        }
                    }
                }
            } else if cont_cols.len() == 2 {
                // Exact 2D vertex enumeration: intersect every pair of linear bounds/rows.
                let c0 = cont_cols[0];
                let c1 = cont_cols[1];
                let mut lines: Vec<(f64, f64, f64)> = Vec::new(); // p*y0 + q*y1 = r
                if mip.lp.lower[c0].is_finite() {
                    lines.push((1.0, 0.0, mip.lp.lower[c0]));
                }
                if mip.lp.upper[c0].is_finite() {
                    lines.push((1.0, 0.0, mip.lp.upper[c0]));
                }
                if mip.lp.lower[c1].is_finite() {
                    lines.push((0.0, 1.0, mip.lp.lower[c1]));
                }
                if mip.lp.upper[c1].is_finite() {
                    lines.push((0.0, 1.0, mip.lp.upper[c1]));
                }
                for i in 0..mip.n_rows() {
                    let (cols, vals) = csr.row(i);
                    let mut fixed_sum = 0.0;
                    let mut p = 0.0;
                    let mut q = 0.0;
                    for (&c, &v) in cols.iter().zip(vals.iter()) {
                        let cu = c as usize;
                        if cu == c0 {
                            p = v;
                        } else if cu == c1 {
                            q = v;
                        } else {
                            fixed_sum += v * cur_x[cu];
                        }
                    }
                    let (rlo, rhi) = mip.lp.row_bounds(i);
                    if p.abs() <= 1e-12 && q.abs() <= 1e-12 {
                        if fixed_sum < rlo - 1e-8 || fixed_sum > rhi + 1e-8 {
                            return;
                        }
                    } else {
                        if rlo.is_finite() {
                            lines.push((p, q, rlo - fixed_sum));
                        }
                        if rhi.is_finite() && (rhi - rlo).abs() > 1e-12 {
                            lines.push((p, q, rhi - fixed_sum));
                        }
                    }
                }
                for i in 0..lines.len() {
                    for j in (i + 1)..lines.len() {
                        let (p1, q1, r1) = lines[i];
                        let (p2, q2, r2) = lines[j];
                        let det = p1 * q2 - p2 * q1;
                        if det.abs() < 1e-10 {
                            continue;
                        }
                        let y0 = (r1 * q2 - r2 * q1) / det;
                        let y1 = (p1 * r2 - p2 * r1) / det;
                        cur_x[c0] = y0;
                        cur_x[c1] = y1;
                        if is_mip_point_feasible(mip, cur_x, 1e-7) {
                            pts.push(cur_x.to_vec());
                        }
                    }
                }
            }
            return;
        }
        let col = int_cols[depth];
        let (lo, hi) = ranges[depth];
        for v in lo..=hi {
            cur_x[col] = v as f64;
            recurse_int(depth + 1, int_cols, cont_cols, ranges, mip, csr, cur_x, pts);
        }
    }

    recurse_int(0, &int_cols, &cont_cols, &ranges, mip, &csr, &mut cur_x, &mut pts);
    pts
}

/// Asserts every cut satisfies numerical hygiene, violates `x_lp`, and NEVER cuts off any valid feasible point.
fn assert_cuts_valid_and_violated(
    label: &str,
    cuts: &[Cut],
    x_lp: &[f64],
    feasible_pts: &[Vec<f64>],
    max_dyn_range: f64,
    min_efficacy: f64,
) {
    for (ci, cut) in cuts.iter().enumerate() {
        assert_eq!(cut.sense, RowSense::Le, "{label} cut {ci} not in Le sense");
        assert!(!cut.indices.is_empty(), "{label} cut {ci} is empty");
        assert!(
            cut.indices.windows(2).all(|w| w[0] < w[1]),
            "{label} cut {ci} indices not strictly sorted"
        );
        assert!(cut.rhs.is_finite(), "{label} cut {ci} non-finite rhs");
        assert!(
            cut.coeffs.iter().all(|c| c.is_finite()),
            "{label} cut {ci} non-finite coeff"
        );
        assert!(
            cut.dynamic_range() <= max_dyn_range * (1.0 + 1e-9),
            "{label} cut {ci} dynamic range {} exceeds {}",
            cut.dynamic_range(),
            max_dyn_range
        );
        let eff = cut.efficacy(x_lp);
        assert!(
            eff >= min_efficacy - 1e-12,
            "{label} cut {ci} efficacy {eff} < {min_efficacy} at x_lp={x_lp:?}"
        );
        assert!(
            cut.violation(x_lp) > 0.0,
            "{label} cut {ci} does not strictly violate x_lp"
        );

        for (pi, pt) in feasible_pts.iter().enumerate() {
            let act = cut.activity(pt);
            assert!(
                act <= cut.rhs + 1e-7,
                "INVALID CUT DETECTED in {label} cut {ci} ({:?}): point #{pi} {pt:?} has activity {act} > rhs {} (violation = {}). Cut: idx={:?} coeffs={:?} rhs={}",
                cut.kind,
                cut.rhs,
                act - cut.rhs,
                cut.indices,
                cut.coeffs,
                cut.rhs
            );
        }
    }
}

// ============================================================================
// 1. Textbook GMI & c-MIR Unit Tests
// ============================================================================

#[test]
fn gmi_textbook_2var_all_three_logical_conventions() {
    // Classic 2-var integer program:
    //   2 x0 + 2 x1 <= 3   (Row 0: Le)
    //   x0 - x1 >= -1      (Row 1: Ge)
    //   x0, x1 in Z, x0, x1 >= 0 (upper 10)
    // LP vertex: x0 = 1/4, x1 = 5/4
    // Exact GMI cut from x0 row: x0 + 2 x1 <= 2 (facet of integer hull {(0,0), (1,0), (0,1)})
    let csc = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, -1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "textbook_gmi".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![10.0, 10.0],
        row_sense: vec![RowSense::Le, RowSense::Ge],
        rhs: vec![3.0, -1.0],
        range_val: vec![0.0, 0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Integer]).unwrap();
    let feas = enumerate_feasible_points(&mip);
    assert_eq!(feas.len(), 3); // (0,0), (1,0), (0,1)

    let x_lp = [0.25, 1.25];

    // 1. Activity convention: s0 = 2x0 + 2x1 <= 3 (AtUpper), s1 = x0 - x1 >= -1 (AtLower)
    //    x0 - 0.25 s0 - 0.5 s1 = 0
    let basis_act = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::Basic],
        vec![BasisStatus::AtUpper, BasisStatus::AtLower],
    );
    let row_act = TableauRow::new(0, 0.25, vec![2, 3], vec![-0.25, -0.5]);

    // 2. NegActivity convention: s0 = -(2x0 + 2x1) >= -3 (AtLower), s1 = -(x0 - x1) <= 1 (AtUpper)
    //    x0 + 0.25 s0 + 0.5 s1 = 0
    let basis_neg = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::Basic],
        vec![BasisStatus::AtLower, BasisStatus::AtUpper],
    );
    let row_neg = TableauRow::new(0, 0.25, vec![2, 3], vec![0.25, 0.5]);

    // 3. StandardSlack convention: s0 = 3 - (2x0 + 2x1) >= 0 (AtLower), s1 = (x0 - x1) + 1 >= 0 (AtLower)
    //    x0 + 0.25 s0 - 0.5 s1 = 0.25
    let basis_std = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::Basic],
        vec![BasisStatus::AtLower, BasisStatus::AtLower],
    );
    let row_std = TableauRow::new(0, 0.25, vec![2, 3], vec![0.25, -0.5]);

    let cases = [
        (LogicalConvention::Activity, &basis_act, &row_act),
        (LogicalConvention::NegActivity, &basis_neg, &row_neg),
        (LogicalConvention::StandardSlack, &basis_std, &row_std),
    ];

    let mut generated = Vec::new();
    for (conv, basis, row) in cases {
        let mut cfg = GmiConfig::default();
        cfg.logical_convention = conv;
        let cut = generate_gmi_cut(&mip, &x_lp, basis, row, cfg).expect("expected GMI cut");
        assert_eq!(cut.kind, CutKind::Gmi);
        assert_cuts_valid_and_violated("textbook", &[cut.clone()], &x_lp, &feas, 1e5, 1e-4);

        // Verify exact normalized facet x0 + 2 x1 <= 2 (norm = sqrt(5))
        let inv_sqrt5 = 1.0 / 5.0_f64.sqrt();
        assert_eq!(cut.indices, vec![0, 1]);
        assert!((cut.coeffs[0] - inv_sqrt5).abs() < 1e-10);
        assert!((cut.coeffs[1] - 2.0 * inv_sqrt5).abs() < 1e-10);
        assert!((cut.rhs - 2.0 * inv_sqrt5).abs() < 1e-7);
        generated.push(cut);
    }

    // All three conventions must produce identical cuts.
    for i in 1..3 {
        assert!((generated[0].parallelism(&generated[i]) - 1.0).abs() < 1e-12);
        assert!((generated[0].rhs - generated[i].rhs).abs() < 1e-12);
    }
}

#[test]
fn gmi_mixed_integer_at_upper_negative_bounds_and_free_guard() {
    // Mixed-integer problem:
    //   x0 (Int, [-3, 5]) basic at x0* = 1.4
    //   x1 (Int, [-2, 3]) non-basic AtUpper at u1 = 3
    //   x2 (Cont, [-4, 2]) non-basic AtLower at l2 = -4
    //   x3 (Cont, (-inf, +inf)) free variable
    // Equality row: x0 + 0.7*(x1 - 3) - 0.6*(x2 + 4) + 0*x3 = 1.4
    //   <=> x0 + 0.7 x1 - 0.6 x2 = 1.4 + 2.1 + 2.4 = 5.9
    let csc = CscMatrix::from_triplets(
        1,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 0.7),
            Triplet::new(0, 2, -0.6),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "mixed_gmi".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 0.0, 0.0, 0.0],
        lower: vec![-3.0, -2.0, -4.0, f64::NEG_INFINITY],
        upper: vec![5.0, 3.0, 2.0, f64::INFINITY],
        row_sense: vec![RowSense::Eq],
        rhs: vec![5.9],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();

    let x_lp = [1.4, 3.0, -4.0, 0.0];
    let basis = Basis::new(
        vec![
            BasisStatus::Basic,
            BasisStatus::AtUpper,
            BasisStatus::AtLower,
            BasisStatus::Free,
        ],
        vec![BasisStatus::Fixed],
    );

    // Case A: free variable has nonzero coefficient -> MUST ABORT!
    let mut gen = GmiGenerator::with_defaults();
    let bad_row = TableauRow::new(0, 1.4, vec![1, 2, 3], vec![0.7, -0.6, 1e-6]);
    assert!(gen.generate_from_row(&mip, &x_lp, &basis, &bad_row).is_none());
    assert_eq!(gen.stats.aborted_free_var, 1);

    // Case B: free variable has zero coefficient -> valid GMI cut!
    let good_row = TableauRow::new(0, 1.4, vec![1, 2, 3], vec![0.7, -0.6, 0.0]);
    let cut = gen
        .generate_from_row(&mip, &x_lp, &basis, &good_row)
        .expect("expected valid mixed-integer GMI cut");
    assert_eq!(cut.kind, CutKind::Gmi);
    assert!(cut.efficacy(&x_lp) > 0.1);

    // Verify against EVERY feasible (x0, x1 in Z, x2 in [-4, 2]) satisfying x0 + 0.7 x1 - 0.6 x2 == 5.9.
    let mut checked = 0;
    for x0 in -3..=5 {
        for x1 in -2..=3 {
            // x2 = (x0 + 0.7 x1 - 5.9) / 0.6
            let x2 = (x0 as f64 + 0.7 * x1 as f64 - 5.9) / 0.6;
            if (-4.0 - 1e-8..=2.0 + 1e-8).contains(&x2) {
                let pt = [x0 as f64, x1 as f64, x2, 12345.0];
                assert!(
                    cut.activity(&pt) <= cut.rhs + 1e-7,
                    "Cut violated feasible mixed point {pt:?}: act={} > rhs={}",
                    cut.activity(&pt),
                    cut.rhs
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 10);
}

#[test]
fn gmi_non_integer_bound_on_integer_var_stays_valid() {
    // Integer x0 in [0, 5], Integer x1 with fractional lower bound [0.5, 5] (possible before tightening).
    // Row: x0 + 0.6 x1 == 1.8 => at x1 = 0.5, x0 = 1.5 (fractional).
    // Note: x1 - 0.5 is NOT integer! GMI must fall back to continuous formula on x1 so no integer point is cut off.
    let csc = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 0.6)],
    )
    .unwrap();
    let lp = LpProblem {
        name: "frac_bound".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![0.0, 0.5],
        upper: vec![5.0, 5.0],
        row_sense: vec![RowSense::Eq],
        rhs: vec![1.8],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Integer]).unwrap();
    let x_lp = [1.5, 0.5];
    let basis = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::AtLower],
        vec![BasisStatus::Fixed],
    );
    let row = TableauRow::new(0, 1.5, vec![1], vec![0.6]);
    let cut = generate_gmi_cut(&mip, &x_lp, &basis, &row, GmiConfig::default())
        .expect("expected valid cut");
    // Only integer solution: x1 = 3, x0 = 0 (0 + 0.6*3 = 1.8)
    let pt = [0.0, 3.0];
    assert!(cut.activity(&pt) <= cut.rhs + 1e-7);
    assert!(cut.violation(&x_lp) > 0.0);
}

#[test]
fn mir_flow_cover_via_automatic_vub_extraction() {
    // Classic fixed-charge flow model (Marchand & Wolsey 2001):
    //   x0 + x1 <= 15
    //   x0 - 10 y0 <= 0   (VUB: x0 <= 10 y0)
    //   x1 - 10 y1 <= 0   (VUB: x1 <= 10 y1)
    //   x0, x1 continuous in [0, 10]; y0, y1 binary in [0, 1]
    // Fractional LP point: x0 = 10, x1 = 5, y0 = 1, y1 = 0.5
    // Exact c-MIR cut: x0 + x1 - 5 y0 - 5 y1 <= 5!
    let csc = CscMatrix::from_triplets(
        3,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 2, -10.0),
            Triplet::new(2, 1, 1.0),
            Triplet::new(2, 3, -10.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "flow_cover".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![0.0, 0.0, 1.0, 1.0],
        lower: vec![0.0, 0.0, 0.0, 0.0],
        upper: vec![10.0, 10.0, 1.0, 1.0],
        row_sense: vec![RowSense::Le, RowSense::Le, RowSense::Le],
        rhs: vec![15.0, 0.0, 0.0],
        range_val: vec![0.0, 0.0, 0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Continuous,
            VarType::Continuous,
            VarType::Binary,
            VarType::Binary,
        ],
    )
    .unwrap();

    let vbounds = VarBoundTable::extract_from_mip(&mip);
    assert_eq!(vbounds.vubs(0).len(), 1);
    assert_eq!(vbounds.vubs(1).len(), 1);

    let x_lp = [10.0, 5.0, 1.0, 0.5];
    let cuts = generate_mir_cuts(&mip, &x_lp, None, MirConfig::default());
    assert!(!cuts.is_empty(), "c-MIR should derive flow cover cut via VUB substitution");

    let feas = enumerate_feasible_points(&mip);
    assert!(!feas.is_empty());
    assert_cuts_valid_and_violated("flow_cover", &cuts, &x_lp, &feas, 1e5, 1e-4);
}

#[test]
fn mir_multi_row_aggregation_eliminates_interior_continuous_var() {
    // Two rows sharing a FREE continuous variable x2:
    //   Row 0:  2 x0 + 2 x1 + x2 <= 5   (tight at LP)
    //   Row 1:  2 x0 + 2 x1 - x2 <= 5   (tight at LP)
    //   Wait: let's make their sum odd!
    //   Row 0:  2 x0 + 2 x1 + x2 <= 4   (x0=1.25, x1=0.5, x2=0.5 => 2.5 + 1.0 + 0.5 = 4.0)
    //   Row 1:  2 x0 + 2 x1 - x2 <= 3   (2.5 + 1.0 - 0.5 = 3.0)
    // Notice: NEITHER row alone can yield an MIR cut because x2 is FREE (-inf, +inf)!
    // Aggregating Row 0 + Row 1 eliminates x2:
    //   4 x0 + 4 x1 <= 7  => scaled by 4 => x0 + x1 <= 1.75 => MIR => x0 + x1 <= 1!
    // At LP (x0=1.25, x1=0.5, x2=0.5): x0 + x1 = 1.75 > 1 (violated by 0.75)!
    let csc = CscMatrix::from_triplets(
        2,
        3,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, -1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "agg_free_cont".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0, 0.0],
        lower: vec![0.0, 0.0, f64::NEG_INFINITY],
        upper: vec![5.0, 5.0, f64::INFINITY],
        row_sense: vec![RowSense::Le, RowSense::Le],
        rhs: vec![4.0, 3.0],
        range_val: vec![0.0, 0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![VarType::Integer, VarType::Integer, VarType::Continuous],
    )
    .unwrap();

    let x_lp = [1.25, 0.5, 0.5];

    // Without aggregation, single-row c-MIR MUST return 0 cuts (x2 is free!).
    let mut cfg_no_agg = MirConfig::default();
    cfg_no_agg.use_aggregation = false;
    let cuts_no_agg = generate_mir_cuts(&mip, &x_lp, None, cfg_no_agg);
    assert!(
        cuts_no_agg.is_empty(),
        "Single-row c-MIR must not emit cuts when free continuous var is present"
    );

    // With aggregation, c-MIR eliminates x2 and produces x0 + x1 <= 1!
    let mut gen = MirGenerator::with_defaults();
    let cuts_agg = gen.generate(&mip, &x_lp, None, None);
    assert!(
        !cuts_agg.is_empty(),
        "Aggregated c-MIR must eliminate free continuous x2 and cut (1.25, 0.5, 0.5)"
    );
    assert!(gen.stats.agg_rows_tried > 0);

    // Check against all feasible integer (x0, x1) with any valid x2 in [2x0+2x1-3, 4-2x0-2x1].
    let mut feas = Vec::new();
    for x0 in 0..=5 {
        for x1 in 0..=5 {
            let s = 2.0 * (x0 + x1) as f64;
            let lo = s - 3.0;
            let hi = 4.0 - s;
            if lo <= hi + 1e-8 {
                feas.push(vec![x0 as f64, x1 as f64, lo]);
                feas.push(vec![x0 as f64, x1 as f64, hi]);
            }
        }
    }
    assert_cuts_valid_and_violated("agg_free_cont", &cuts_agg, &x_lp, &feas, 1e5, 1e-4);
}

#[test]
fn mir_complementation_with_negative_bounds() {
    // 2 x0 + 2 x1 <= 1, with x0 in [-2, 1], x1 in [-1, 2], both Integer.
    // LP point: x0 = 0.75 (near u0 = 1 -> complemented!), x1 = -0.25 (near l1 = -1 -> lower shifted!).
    // Note: 2(0.75) + 2(-0.25) = 1.0 (tight).
    // Any integer x0, x1 satisfies 2(x0 + x1) <= 1 => x0 + x1 <= 0!
    // At LP: x0 + x1 = 0.5 > 0!
    let csc = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 2.0), Triplet::new(0, 1, 2.0)],
    )
    .unwrap();
    let lp = LpProblem {
        name: "comp_neg".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![-2.0, -1.0],
        upper: vec![1.0, 2.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Integer]).unwrap();
    let x_lp = [0.75, -0.25];
    let cuts = generate_mir_cuts(&mip, &x_lp, None, MirConfig::default());
    assert!(!cuts.is_empty(), "Expected c-MIR cut with complemented negative-bound vars");
    let feas = enumerate_feasible_points(&mip);
    assert!(!feas.is_empty());
    assert_cuts_valid_and_violated("comp_neg", &cuts, &x_lp, &feas, 1e5, 1e-4);
}

#[test]
fn multiplier_and_mir_function_continuity_at_integers() {
    let f0 = 0.37;
    for k in -5..=5 {
        let kf = k as f64;
        assert!(gmi_multiplier_int(kf, f0).abs() < 1e-12);
        assert!(gmi_multiplier_int(kf + 1e-12, f0) < 1e-10);
        assert!(gmi_multiplier_int(kf - 1e-12, f0) < 1e-10);
        assert!((mir_function(kf, f0) - kf).abs() < 1e-12);
        assert!((mir_function(kf + 1e-12, f0) - kf).abs() < 1e-10);
        assert!((mir_function(kf - 1e-12, f0) - kf).abs() < 1e-10);
    }
    // Continuous multiplier always dominates integer multiplier.
    for s in -200..=200 {
        let a = s as f64 * 0.037;
        assert!(gmi_multiplier_cont(a, f0) + 1e-12 >= gmi_multiplier_int(a, f0));
    }
}

// ============================================================================
// 2. Randomized Brute-Force Audit: 250 Random Small MILPs
// ============================================================================

fn build_random_milp(rng: &mut Xoshiro256PlusPlus, idx: usize) -> MipProblem {
    // Mix of pure-integer (150) and mixed-integer (100) instances with:
    // - Le, Ge, Eq, and Range rows
    // - Negative lower bounds, binary vars, general integer vars, continuous vars
    // - Integer and non-integer constraint coefficients
    // - Occasional 2-variable VUB/VLB linking rows
    let mixed = idx % 5 >= 2; // 60% mixed-integer, 40% pure-integer
    let n_int = rng.gen_range_usize(2, 5); // 2..=4 integer vars
    let n_cont = if mixed { rng.gen_range_usize(1, 3) } else { 0 }; // 1..=2 continuous vars
    let n = n_int + n_cont;
    let m = rng.gen_range_usize(2, 5); // 2..=4 rows

    let mut var_types = Vec::with_capacity(n);
    let mut lower = Vec::with_capacity(n);
    let mut upper = Vec::with_capacity(n);
    let mut obj = Vec::with_capacity(n);

    for j in 0..n {
        obj.push(rng.gen_range_f64(-5.0, 5.0));
        if j < n_int {
            if rng.next_usize(3) == 0 {
                var_types.push(VarType::Binary);
                lower.push(0.0);
                upper.push(1.0);
            } else {
                var_types.push(VarType::Integer);
                let l = (rng.next_usize(4) as i32 - 2) as f64; // -2..=1
                let span = rng.gen_range_usize(2, 5) as f64; // 2..=4
                lower.push(l);
                upper.push(l + span);
            }
        } else {
            var_types.push(VarType::Continuous);
            let l = (rng.next_usize(3) as i32 - 1) as f64; // -1..=1
            let span = rng.gen_range_usize(2, 7) as f64;
            lower.push(l);
            upper.push(l + span);
        }
    }

    // Pick a guaranteed feasible anchor point x_anchor inside bounds so the MILP is almost always feasible!
    let mut anchor = vec![0.0; n];
    for j in 0..n {
        if var_types[j].is_integral() {
            let l = lower[j] as i32;
            let u = upper[j] as i32;
            anchor[j] = rng.gen_range_usize(0, (u - l + 1) as usize) as f64 + lower[j];
        } else {
            anchor[j] = rng.gen_range_f64(lower[j], upper[j]);
        }
    }

    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);

    for i in 0..m {
        // Occasionally insert a clean VUB/VLB linking row when mixed.
        if mixed && i == m - 1 && rng.next_usize(2) == 0 {
            let c_col = n_int + rng.next_usize(n_cont);
            let i_col = rng.next_usize(n_int);
            let cap = rng.gen_range_usize(2, 6) as f64;
            let val = anchor[c_col] - cap * anchor[i_col];
            triplets.push(Triplet::new(i as u32, c_col as u32, 1.0));
            triplets.push(Triplet::new(i as u32, i_col as u32, -cap));
            row_sense.push(RowSense::Le);
            rhs.push((val.max(0.0) + rng.gen_range_f64(0.0, 1.5)).round());
            range_val.push(0.0);
            continue;
        }

        let use_frac_coeffs = rng.next_usize(3) == 0;
        let mut act_anchor = 0.0;
        let mut row_nnz = 0;
        for j in 0..n {
            if rng.next_usize(4) == 0 && row_nnz > 0 {
                continue;
            }
            let coeff = if use_frac_coeffs {
                // Half-integer or quarter-integer coefficients
                let k = rng.next_usize(17) as i32 - 8;
                if k == 0 {
                    continue;
                }
                (k as f64) * 0.5
            } else {
                let k = rng.next_usize(11) as i32 - 5;
                if k == 0 {
                    continue;
                }
                k as f64
            };
            triplets.push(Triplet::new(i as u32, j as u32, coeff));
            act_anchor += coeff * anchor[j];
            row_nnz += 1;
        }
        if row_nnz == 0 {
            let j = rng.next_usize(n);
            triplets.push(Triplet::new(i as u32, j as u32, 2.0));
            act_anchor = 2.0 * anchor[j];
        }

        let sense_pick = rng.next_usize(10);
        if sense_pick < 5 {
            // Le
            row_sense.push(RowSense::Le);
            let slack = rng.gen_range_f64(0.2, 3.5);
            let b = ((act_anchor + slack) * 2.0).round() * 0.5;
            rhs.push(b);
            range_val.push(0.0);
        } else if sense_pick < 8 {
            // Ge
            row_sense.push(RowSense::Ge);
            let slack = rng.gen_range_f64(0.2, 3.5);
            let b = ((act_anchor - slack) * 2.0).round() * 0.5;
            rhs.push(b);
            range_val.push(0.0);
        } else if sense_pick == 8 {
            // Range (both positive and negative range_val tested!)
            row_sense.push(RowSense::Range);
            let slack_lo = rng.gen_range_f64(0.2, 2.5);
            let slack_hi = rng.gen_range_f64(0.2, 2.5);
            let lo_b = ((act_anchor - slack_lo) * 2.0).round() * 0.5;
            let hi_b = ((act_anchor + slack_hi) * 2.0).round() * 0.5;
            let width = (hi_b - lo_b).max(1.0);
            if rng.next_usize(2) == 0 {
                rhs.push(lo_b);
                range_val.push(width);
            } else {
                rhs.push(lo_b + width);
                range_val.push(-width);
            }
        } else {
            // Eq (only when anchor is exact so problem remains feasible)
            row_sense.push(RowSense::Eq);
            rhs.push(act_anchor);
            range_val.push(0.0);
        }
    }

    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let sense = if rng.next_usize(2) == 0 {
        Sense::Min
    } else {
        Sense::Max
    };
    let lp = LpProblem {
        name: format!("rand_milp_{idx}"),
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
        col_names: vec![],
        row_names: vec![],
    };
    MipProblem::new(lp, var_types).unwrap()
}

#[test]
fn brute_force_audit_250_random_milps_gmi_and_mir() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2026_1226_C0DE);

    let mut instances_with_fractional_lp = 0usize;
    let mut total_gmi_act = 0usize;
    let mut total_gmi_neg = 0usize;
    let mut total_gmi_std = 0usize;
    let mut total_mir_cuts = 0usize;
    let mut total_feasible_checks = 0usize;

    let mut cfg_act = GmiConfig::default();
    cfg_act.logical_convention = LogicalConvention::Activity;

    let mut cfg_neg = GmiConfig::default();
    cfg_neg.logical_convention = LogicalConvention::NegActivity;

    let mut cfg_std = GmiConfig::default();
    cfg_std.logical_convention = LogicalConvention::StandardSlack;

    let mir_cfg = MirConfig::default();

    let mut tested = 0usize;
    let mut attempt = 0usize;
    while tested < 250 && attempt < 1500 {
        attempt += 1;
        let mip = build_random_milp(&mut rng, attempt);
        let Some(vertex) = find_optimal_basic_vertex(&mip) else {
            continue;
        };

        // Check if LP vertex has at least one fractional integer variable.
        let has_frac_int = (0..mip.n_cols()).any(|j| {
            mip.var_types[j].is_integral() && {
                let f = vertex.x[j] - vertex.x[j].floor();
                f >= 0.01 && f <= 0.99
            }
        });
        if !has_frac_int {
            continue;
        }

        let feas = enumerate_feasible_points(&mip);
        if feas.is_empty() {
            continue;
        }

        tested += 1;
        instances_with_fractional_lp += 1;
        let label = format!("milp#{tested}(attempt={attempt})");

        // 1. GMI under Activity convention
        let cuts_act = generate_gmi_cuts(
            &mip,
            &vertex.x,
            &vertex.basis_activity,
            &vertex.tableau_activity,
            cfg_act,
        );
        assert_cuts_valid_and_violated(
            &format!("{label}:gmi_act"),
            &cuts_act,
            &vertex.x,
            &feas,
            cfg_act.hygiene.max_dynamic_range,
            cfg_act.hygiene.min_efficacy,
        );
        total_gmi_act += cuts_act.len();
        total_feasible_checks += cuts_act.len() * feas.len();

        // 2. GMI under NegActivity convention
        let cuts_neg = generate_gmi_cuts(
            &mip,
            &vertex.x,
            &vertex.basis_neg_activity,
            &vertex.tableau_neg_activity,
            cfg_neg,
        );
        assert_cuts_valid_and_violated(
            &format!("{label}:gmi_neg"),
            &cuts_neg,
            &vertex.x,
            &feas,
            cfg_neg.hygiene.max_dynamic_range,
            cfg_neg.hygiene.min_efficacy,
        );
        total_gmi_neg += cuts_neg.len();
        total_feasible_checks += cuts_neg.len() * feas.len();

        // 3. GMI under StandardSlack convention
        let cuts_std = generate_gmi_cuts(
            &mip,
            &vertex.x,
            &vertex.basis_std_slack,
            &vertex.tableau_std_slack,
            cfg_std,
        );
        assert_cuts_valid_and_violated(
            &format!("{label}:gmi_std"),
            &cuts_std,
            &vertex.x,
            &feas,
            cfg_std.hygiene.max_dynamic_range,
            cfg_std.hygiene.min_efficacy,
        );
        total_gmi_std += cuts_std.len();
        total_feasible_checks += cuts_std.len() * feas.len();

        // Cross-check: all three GMI conventions must generate the exact same number of cuts!
        assert_eq!(
            cuts_act.len(),
            cuts_neg.len(),
            "{label}: Activity vs NegActivity count mismatch"
        );
        assert_eq!(
            cuts_act.len(),
            cuts_std.len(),
            "{label}: Activity vs StandardSlack count mismatch"
        );

        // 4. c-MIR (single-row + multi-row aggregated + VUB/VLB)
        let cuts_mir = generate_mir_cuts(&mip, &vertex.x, Some(&vertex.dual), mir_cfg);
        assert_cuts_valid_and_violated(
            &format!("{label}:mir"),
            &cuts_mir,
            &vertex.x,
            &feas,
            mir_cfg.hygiene.max_dynamic_range,
            mir_cfg.hygiene.min_efficacy,
        );
        total_mir_cuts += cuts_mir.len();
        total_feasible_checks += cuts_mir.len() * feas.len();
    }

    assert_eq!(
        instances_with_fractional_lp, 250,
        "Expected 250 fractional MILP instances tested"
    );
    assert!(
        total_gmi_act >= 200,
        "Too few GMI cuts generated across 250 MILPs: {total_gmi_act}"
    );
    assert_eq!(total_gmi_act, total_gmi_neg);
    assert_eq!(total_gmi_act, total_gmi_std);
    assert!(
        total_mir_cuts >= 100,
        "Too few c-MIR cuts generated across 250 MILPs: {total_mir_cuts}"
    );
    assert!(total_feasible_checks > 10_000);
}

#[test]
fn gmi_and_mir_hygiene_dynamism_and_cleaning_stress() {
    // Verify dynamism guard rejects ill-conditioned GMI tableau rows (> 1e5 dynamic range)
    // when variables are unbounded on the side that would require conservative cleaning.
    let csc = CscMatrix::from_triplets(
        1,
        3,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1e-7),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "ill_cond".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0, 1.0],
        lower: vec![0.0, 0.0, 0.0],
        upper: vec![10.0, 10.0, f64::INFINITY],
        row_sense: vec![RowSense::Eq],
        rhs: vec![1.5],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(
        lp,
        vec![VarType::Integer, VarType::Continuous, VarType::Continuous],
    )
    .unwrap();

    // x0 = 1.5, x1 = 0 (AtLower), x2 = 0 (AtLower)
    // GMI gives: -psi_1 * x1 - psi_2 * x2 <= -1 with psi_1 = 2.0, psi_2 = 2e-7
    // Here c_2 = -2e-7 < 0, and upper[2] = +inf => CANNOT clean c_2 safely!
    // Dynamic range = 2.0 / 2e-7 = 1e7 > 1e5 => MUST REJECT!
    let x_lp = [1.5, 0.0, 0.0];
    let basis = Basis::new(
        vec![BasisStatus::Basic, BasisStatus::AtLower, BasisStatus::AtLower],
        vec![BasisStatus::Fixed],
    );
    let row = TableauRow::new(0, 1.5, vec![1, 2], vec![1.0, 1e-7]);
    let mut cfg = GmiConfig::default();
    cfg.hygiene = CutHygieneConfig::default();
    let mut gen = GmiGenerator::new(cfg);
    assert!(gen.generate_from_row(&mip, &x_lp, &basis, &row).is_none());
    assert_eq!(gen.stats.rejected_hygiene, 1);

    // Now give x2 a finite upper bound [0, 5]: c_2 = -2e-7 can be cleaned conservatively
    // (rhs -= (-2e-7) * 5 = +1e-6), yielding a clean, valid cut!
    let mut mip_bounded = mip.clone();
    mip_bounded.lp.upper[2] = 5.0;
    let cut = gen
        .generate_from_row(&mip_bounded, &x_lp, &basis, &row)
        .expect("Expected cleaned cut when upper bound is finite");
    assert_eq!(cut.indices, vec![1]);
    assert!(cut.dynamic_range() <= 1e5);
    assert!(cut.violation(&x_lp) > 0.0);
    // Check feasible point x0 = 1, x2 = 5, x1 = 0.5 - 5e-7
    let pt = [1.0, 0.5 - 5e-7, 5.0];
    assert!(cut.activity(&pt) <= cut.rhs + 1e-7);
}

#[test]
fn gmi_range_rows_positive_and_negative_range_val_both_sides() {
    // Test Range rows with both positive and negative range_val, active at both AtLower and AtUpper.
    // Row 0 (Range, rhs=1, range_val=2 => [1, 3]): 2 x0 + 2 x1 in [1, 3]
    // Row 1 (Range, rhs=3, range_val=-4 => [-1, 3]): x0 - x1 in [-1, 3]
    // Maximize x0 + 2 x1 => LP optimal at Row 0 AtUpper (3) and Row 1 AtLower (-1): x0 = 0.25, x1 = 1.25.
    let csc = CscMatrix::from_triplets(
        2,
        2,
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, -1.0),
        ],
    )
    .unwrap();
    let lp = LpProblem {
        name: "range_gmi".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![5.0, 5.0],
        row_sense: vec![RowSense::Range, RowSense::Range],
        rhs: vec![1.0, 3.0],
        range_val: vec![2.0, -4.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Integer]).unwrap();
    let vertex = find_optimal_basic_vertex(&mip).expect("vertex");
    let feas = enumerate_feasible_points(&mip);
    assert!(!feas.is_empty());

    for (conv, basis, tab) in [
        (
            LogicalConvention::Activity,
            &vertex.basis_activity,
            &vertex.tableau_activity,
        ),
        (
            LogicalConvention::NegActivity,
            &vertex.basis_neg_activity,
            &vertex.tableau_neg_activity,
        ),
        (
            LogicalConvention::StandardSlack,
            &vertex.basis_std_slack,
            &vertex.tableau_std_slack,
        ),
    ] {
        let mut cfg = GmiConfig::default();
        cfg.logical_convention = conv;
        let cuts = generate_gmi_cuts(&mip, &vertex.x, basis, tab, cfg);
        assert!(!cuts.is_empty(), "Expected GMI cut on ranged rows for {conv:?}");
        assert_cuts_valid_and_violated("range_gmi", &cuts, &vertex.x, &feas, 1e5, 1e-4);
    }
}

#[test]
fn mir_free_integer_var_guard_and_duplicate_indices() {
    // Free integer x0 in (-inf, +inf), integer x1 in [0, 5].
    // Row 0: 1.5 x0 + 2 x1 <= 3.5 -> dividing by 1 leaves 1.5 on free x0 (NOT integer -> MUST NOT cut);
    // dividing by 1.5 leaves 1.0 on free x0 (exact integer!) and 4/3 on x1, rhs = 7/3 (f=1/3).
    // Valid MIR cut: x0 + (1 + 0) x1 <= 2 (since 1.5 x0 + 2 x1 <= 3.5 => x0 + 4/3 x1 <= 7/3;
    // MIR G_{1/3}(4/3) = 1 + (1/3 - 1/3)/(2/3) = 1 => x0 + x1 <= 2)!
    // Check: for any x0 in Z, x1 in {0..5} with 1.5 x0 + 2 x1 <= 3.5:
    //   x1 = 0 => 1.5 x0 <= 3.5 => x0 <= 2 => x0 + x1 <= 2 (tight at x0=2, x1=0)
    //   x1 = 1 => 1.5 x0 <= 1.5 => x0 <= 1 => x0 + x1 <= 2 (tight at x0=1, x1=1)
    //   x1 = 2 => 1.5 x0 <= -0.5 => x0 <= -1 => x0 + x1 <= 1 <= 2
    //   x1 = 3 => 1.5 x0 <= -2.5 => x0 <= -2 => x0 + x1 <= 1 <= 2
    //   x1 = 4 => 1.5 x0 <= -4.5 => x0 <= -3 => x0 + x1 <= 1 <= 2
    //   x1 = 5 => 1.5 x0 <= -6.5 => x0 <= -5 => x0 + x1 <= 0 <= 2
    // At LP point x0 = 2.3333333, x1 = 0.0: x0 + x1 = 2.3333 > 2 (VIOLATED)!
    let csc = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1.5), Triplet::new(0, 1, 2.0)],
    )
    .unwrap();
    let lp = LpProblem {
        name: "free_int_mir".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![f64::NEG_INFINITY, 0.0],
        upper: vec![f64::INFINITY, 5.0],
        row_sense: vec![RowSense::Le],
        rhs: vec![3.5],
        range_val: vec![0.0],
        csc,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Integer]).unwrap();
    let x_lp = [7.0 / 3.0, 0.0];
    let cuts = generate_mir_cuts(&mip, &x_lp, None, MirConfig::default());
    assert!(!cuts.is_empty(), "Expected valid MIR cut using divisor 1.5 on free integer var");
    let mut feas = Vec::new();
    for x0 in -10..=5 {
        for x1 in 0..=5 {
            if 1.5 * (x0 as f64) + 2.0 * (x1 as f64) <= 3.5 + 1e-8 {
                feas.push(vec![x0 as f64, x1 as f64]);
            }
        }
    }
    assert_cuts_valid_and_violated("free_int_mir", &cuts, &x_lp, &feas, 1e5, 1e-4);

    // Also test direct separate_base_row with duplicate indices [0, 1, 0]: 1.0*x0 + 2.0*x1 + 0.5*x0 <= 3.5
    let mut gen = MirGenerator::with_defaults();
    let vbounds = VarBoundTable::new(2);
    let cut_dup = gen
        .separate_base_row(&mip, &x_lp, &[0, 1, 0], &[1.0, 2.0, 0.5], 3.5, &vbounds)
        .expect("Expected valid cut with duplicate input indices");
    assert_cuts_valid_and_violated("dup_indices", &[cut_dup], &x_lp, &feas, 1e5, 1e-4);

    // Now test a row where NO divisor makes both free integer vars exact integers simultaneously:
    // 1.5 x0 + 1.0 x1 <= 2.3 with BOTH x0 and x1 free integers -> delta=1 makes x0 fractional;
    // delta=1.5 makes x1 = 2/3 fractional! Must produce 0 cuts (never an invalid cut!).
    let csc2 = CscMatrix::from_triplets(
        1,
        2,
        &[Triplet::new(0, 0, 1.5), Triplet::new(0, 1, 1.0)],
    )
    .unwrap();
    let lp2 = LpProblem {
        name: "two_free_ints".into(),
        sense: Sense::Max,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![f64::NEG_INFINITY, f64::NEG_INFINITY],
        upper: vec![f64::INFINITY, f64::INFINITY],
        row_sense: vec![RowSense::Le],
        rhs: vec![2.3],
        range_val: vec![0.0],
        csc: csc2,
        csr: None,
        col_names: vec![],
        row_names: vec![],
    };
    let mip2 = MipProblem::new(lp2, vec![VarType::Integer, VarType::Integer]).unwrap();
    let x_lp2 = [1.0, 0.8];
    let cuts2 = generate_mir_cuts(&mip2, &x_lp2, None, MirConfig::default());
    assert!(
        cuts2.is_empty(),
        "Two free integers with incommensurable coefficients at delta in {{1, 1.5}} must not emit an invalid cut"
    );
}

#[test]
fn regression_verif_pod_c_three_soundness_fixes() {
    // Regression 1: hygiene::finalize_le_cut must NEVER drop a tiny cancellation residual
    // on an unbounded variable without finite-bound compensation.
    {
        let lp = LpProblem {
            name: "reg1_unbounded_cancel".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![0.0, 0.0],
            lower: vec![0.0, 0.0],
            upper: vec![1.0, f64::INFINITY],
            row_sense: vec![],
            rhs: vec![],
            range_val: vec![],
            csc: CscMatrix::zeros(0, 2),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Continuous]).unwrap();
        let mut accum = nm_core::IndexedVec::new(2);
        accum.set(0, 1.0);
        accum.set(1, -5e-15);
        let max_contrib = [1.0, 1.0];
        let x_lp = [0.8, 0.0];
        let err = finalize_le_cut(
            &mip,
            &x_lp,
            &accum,
            Some(&max_contrib),
            0.5,
            CutKind::Gmi,
            &CutHygieneConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err, RejectReason::DynamicRange);
    }

    // Regression 2: GMI must reject Fixed when l < u and reject AtLower/AtUpper when x_lp
    // does not match the active bound (or when x_lp.len() != n_cols).
    {
        let csc = CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 3.0)],
        )
        .unwrap();
        let lp = LpProblem {
            name: "reg2_inconsistent_bounds".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0, 1.0],
            lower: vec![0.0, 0.0],
            upper: vec![5.0, 10.0],
            row_sense: vec![RowSense::Eq],
            rhs: vec![2.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Continuous]).unwrap();
        let x_lp = [1.55, 0.15];
        let row = TableauRow::new(0, 1.55, vec![1], vec![3.0]);

        // Marked Fixed despite l=0 < u=10 -> must abort.
        let basis_fixed = Basis::new(
            vec![BasisStatus::Basic, BasisStatus::Fixed],
            vec![BasisStatus::Fixed],
        );
        let mut gen = GmiGenerator::with_defaults();
        assert!(gen.generate_from_row(&mip, &x_lp, &basis_fixed, &row).is_none());
        assert_eq!(gen.stats.aborted_invalid_bound, 1);

        // Marked AtLower despite x_lp[1] = 0.15 != lower[1] = 0.0 -> must abort.
        let basis_lo = Basis::new(
            vec![BasisStatus::Basic, BasisStatus::AtLower],
            vec![BasisStatus::Fixed],
        );
        assert!(gen.generate_from_row(&mip, &x_lp, &basis_lo, &row).is_none());
        assert_eq!(gen.stats.aborted_invalid_bound, 2);

        // Wrong x_lp length -> must abort cleanly without panic.
        assert!(gen.generate_from_row(&mip, &[1.55], &basis_lo, &row).is_none());
    }

    // Regression 3: MirGenerator must ignore invalid extra_vbounds linking to a Continuous
    // (or out-of-bounds) column, and handle x_lp.len() != n_cols safely.
    {
        let csc = CscMatrix::from_triplets(1, 2, &[Triplet::new(0, 0, 2.0)]).unwrap();
        let lp = LpProblem {
            name: "reg3_invalid_vbounds".into(),
            sense: Sense::Max,
            obj_offset: 0.0,
            obj: vec![1.0, 0.0],
            lower: vec![0.0, 0.0],
            upper: vec![10.0, 10.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![1.5],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Continuous, VarType::Continuous]).unwrap();
        let mut extra = VarBoundTable::new(2);
        extra.add(VarBound {
            cont_col: 0,
            int_col: 1, // Continuous, NOT integral!
            coeff: 1.0,
            offset: 0.0,
            kind: VarBoundKind::Upper,
        });
        extra.add(VarBound {
            cont_col: 0,
            int_col: 99, // Out of bounds!
            coeff: 1.0,
            offset: 0.0,
            kind: VarBoundKind::Upper,
        });
        let x_lp = [0.75, 0.75];
        let mut gen = MirGenerator::with_defaults();
        let cuts = gen.generate(&mip, &x_lp, None, Some(&extra));
        assert!(
            cuts.is_empty(),
            "Pure LP must not emit cuts from invalid extra_vbounds targeting continuous cols"
        );
        // Wrong x_lp length -> empty without panic.
        assert!(gen.generate(&mip, &[0.75], None, Some(&extra)).is_empty());
    }
}

#[test]
fn hygiene_high_dynamism_implied_bounds_and_mir_cancellation_soundness() {
    // 1. High-dynamism base LP row (like ta1-UUM: 1.1e7 capacity row, NO finite upper bounds!).
    //    Row 0: 1.0 * y_cont - 504000 * x0 - 11088000 * x1 <= 0
    //    Cut with dynamic range ~5e5 (<= 1e6): MUST be accepted without dropping uncompensated terms!
    //    Cut with dynamic range 5e6 (> 1e6) and unbounded neg coeff: MUST still be rejected!
    {
        let csc = CscMatrix::from_triplets(
            1,
            3,
            &[
                Triplet::new(0, 0, -504_000.0),
                Triplet::new(0, 1, -11_088_000.0),
                Triplet::new(0, 2, 1.0),
            ],
        )
        .unwrap();
        let mut lp = LpProblem {
            name: "ta1_uum_like".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0, 20.0, 0.0],
            lower: vec![0.0, 0.0, 0.0],
            upper: vec![f64::INFINITY, f64::INFINITY, f64::INFINITY],
            row_sense: vec![RowSense::Le],
            rhs: vec![0.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        lp.ensure_csr();
        let mip = MipProblem::new(
            lp,
            vec![VarType::Integer, VarType::Integer, VarType::Continuous],
        )
        .unwrap();

        // Cut with dyn = 1.0 / 2e-6 = 5e5 <= 1e6 -> accepted!
        let mut acc_ok = nm_core::IndexedVec::new(3);
        acc_ok.set(0, -1.0);
        acc_ok.set(2, -2e-6);
        let cut_ok = finalize_le_cut(
            &mip,
            &[0.5, 0.0, 0.0],
            &acc_ok,
            None,
            -1.0,
            CutKind::Gmi,
            &CutHygieneConfig::default(),
        )
        .expect("High-dynamism base LP should allow valid cuts up to 1e6 dynamic range");
        assert_eq!(
            cut_ok.indices,
            vec![0, 2],
            "Unbounded continuous column must NEVER be dropped without finite bound!"
        );

        // Cut with dyn = 1.0 / 2e-7 = 5e6 > 1e6 -> STILL rejected!
        let mut acc_bad = nm_core::IndexedVec::new(3);
        acc_bad.set(0, -1.0);
        acc_bad.set(2, -2e-7);
        let err_bad = finalize_le_cut(
            &mip,
            &[0.5, 0.0, 0.0],
            &acc_bad,
            None,
            -1.0,
            CutKind::Gmi,
            &CutHygieneConfig::default(),
        )
        .unwrap_err();
        assert_eq!(err_bad, RejectReason::DynamicRange);
    }

    // 2. Conservative 1-row activity-implied finite upper bound cleaning:
    //    Row 0: x0 + x1 <= 10, x0 >= 0, x1 >= 0, upper = [+inf, +inf].
    //    Implied global upper bound on x1 is 10.0!
    //    Candidate cut: 1.0 * x0 - 1e-10 * x1 <= 0.5 -> cleans -1e-10 * x1 conservatively
    //    by adding +1e-10 * (10 + margin) to rhs, staying 100% valid at (x0=0.5, x1=9.5)!
    {
        let csc = CscMatrix::from_triplets(
            1,
            2,
            &[Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)],
        )
        .unwrap();
        let mut lp = LpProblem {
            name: "implied_ub_clean".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![0.0, 0.0],
            lower: vec![0.0, 0.0],
            upper: vec![f64::INFINITY, f64::INFINITY],
            row_sense: vec![RowSense::Le],
            rhs: vec![10.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        lp.ensure_csr();
        let mip = MipProblem::new(lp, vec![VarType::Integer, VarType::Continuous]).unwrap();
        let mut acc = nm_core::IndexedVec::new(2);
        acc.set(0, 1.0);
        acc.set(1, -1e-10);
        let mut cfg = CutHygieneConfig::default();
        cfg.normalize = false;
        cfg.rhs_relax = 0.0;
        let cut = finalize_le_cut(&mip, &[0.8, 0.0], &acc, None, 0.5, CutKind::Gmi, &cfg)
            .expect("Activity-implied finite upper bound should enable safe cleaning");
        assert_eq!(cut.indices, vec![0]);
        assert!(cut.rhs >= 0.5 + 1e-9);
        assert!(cut.violation(&[0.5, 9.5]) <= 0.0);
    }

    // 3. MirGenerator 3-row 1e16 cancellation trap with unbounded variables -> 0 invalid cuts!
    {
        let csc = CscMatrix::from_triplets(
            3,
            5,
            &[
                Triplet::new(0, 0, 2.0),
                Triplet::new(0, 1, 1e16),
                Triplet::new(0, 2, -1e16),
                Triplet::new(0, 3, 1.0),
                Triplet::new(1, 1, -1.0),
                Triplet::new(1, 3, -1.0),
                Triplet::new(1, 4, 1.0),
                Triplet::new(2, 1, -1e16),
                Triplet::new(2, 2, 1e16),
                Triplet::new(2, 4, -1.0),
            ],
        )
        .unwrap();
        let mut lp = LpProblem {
            name: "mir_1e16_trap".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![-1.0, 0.0, 0.0, 0.0, 0.0],
            lower: vec![0.0, 0.0, 0.0, -10.0, -10.0],
            upper: vec![1.0, f64::INFINITY, f64::INFINITY, 10.0, 10.0],
            row_sense: vec![RowSense::Le; 3],
            rhs: vec![1.0, 0.0, 0.0],
            range_val: vec![0.0; 3],
            csc,
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        lp.ensure_csr();
        let mip = MipProblem::new(
            lp,
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Integer,
                VarType::Continuous,
                VarType::Continuous,
            ],
        )
        .unwrap();
        let feas = [1.0, 1.0, 1.0, -1.0, 0.0];
        let cuts = generate_mir_cuts(&mip, &[0.5, 0.0, 0.0, 0.0, 0.0], None, MirConfig::default());
        for c in &cuts {
            assert!(
                c.violation(&feas) <= 1e-6,
                "MirGenerator 1e16 cancellation trap emitted invalid cut {:?}!",
                c
            );
        }
    }
}

