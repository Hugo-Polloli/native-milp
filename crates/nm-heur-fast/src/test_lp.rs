//! Self-contained exact two-phase Simplex test LP oracle and comprehensive unit tests
//! for `nm-heur-fast`.

use nm_core::{
    CscMatrix, LpProblem, LpSolution, LpStatus, MipProblem, RowSense, Sense, Tolerances, Triplet,
    VarType,
};

use crate::diving::{
    run_diving, run_diving_suite, DiveStrategy, DivingConfig, DomainPropagator, PropagationError,
    PseudocostInfo,
};
use crate::feas_pump::{
    classic_feasibility_pump, feasibility_pump, objective_feasibility_pump, FeasPumpConfig,
};
use crate::rounding::{lock_rounding, run_rounding_suite, simple_rounding, zi_rounding, RoundingConfig};
use crate::verify::{check_mip_feasibility, polish_and_verify, verify_mip_feasible, VarLocks};
use crate::{
    run_fast_heuristics, FastHeuristicsConfig, HeuristicKind, L1Target, LpOracle, LpOracleRequest,
};

/// Lightweight, deterministic dense two-phase Simplex LP solver with Bland's anti-cycling rule
/// used strictly inside unit tests to validate all heuristics on real LP relaxations.
struct SimplexTestOracle {
    mip: MipProblem,
    pub calls: u64,
}

impl SimplexTestOracle {
    fn new(mip: MipProblem) -> Self {
        Self { mip, calls: 0 }
    }

    fn solve_root_lp(&mut self) -> LpSolution {
        let req = LpOracleRequest {
            lower: &self.mip.lp.lower.clone(),
            upper: &self.mip.lp.upper.clone(),
            obj_override: None,
            sense_override: None,
            iter_limit: 50_000,
            warm_start: None,
        };
        self.solve_lp(&req)
    }
}

/// Core dense two-phase simplex solver minimizing `obj_min^T x` subject to
/// `row_lo[i] <= (A x)_i <= row_hi[i]` and `lower[j] <= x_j <= upper[j]`.
fn solve_dense_lp_min(
    n: usize,
    rows: &[(Vec<(usize, f64)>, f64, f64)], // (terms, row_lo, row_hi)
    lower: &[f64],
    upper: &[f64],
    obj_min: &[f64],
    iter_limit: u64,
) -> (LpStatus, Vec<f64>, u64) {
    const EPS: f64 = 1e-9;

    for j in 0..n {
        if lower[j] > upper[j] + 1e-7 {
            return (LpStatus::Infeasible, Vec::new(), 0);
        }
    }

    // Map each original variable x_j to nonnegative decision variables y_k >= 0.
    enum VarMap {
        Fixed(f64),
        LowerShifted { base: f64, col: usize },
        UpperShifted { base: f64, col: usize },
        Free { pos_col: usize, neg_col: usize },
    }

    let mut maps = Vec::with_capacity(n);
    let mut n_dec = 0usize;
    let mut ub_rows: Vec<(usize, f64)> = Vec::new();

    for j in 0..n {
        let lo = lower[j];
        let hi = upper[j];
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-11 {
            maps.push(VarMap::Fixed(0.5 * (lo + hi)));
        } else if lo.is_finite() {
            let col = n_dec;
            n_dec += 1;
            if hi.is_finite() {
                ub_rows.push((col, (hi - lo).max(0.0)));
            }
            maps.push(VarMap::LowerShifted { base: lo, col });
        } else if hi.is_finite() {
            let col = n_dec;
            n_dec += 1;
            maps.push(VarMap::UpperShifted { base: hi, col });
        } else {
            let pos_col = n_dec;
            let neg_col = n_dec + 1;
            n_dec += 2;
            maps.push(VarMap::Free { pos_col, neg_col });
        }
    }

    // Build equality rows in standard form over y >= 0, slacks >= 0.
    struct StdRow {
        coeffs: Vec<(usize, f64)>,
        rhs: f64,
        slack_sign: f64, // +1.0 for <=, -1.0 for >=, 0.0 for ==
    }

    let mut std_rows: Vec<StdRow> = Vec::new();
    for (terms, rlo, rhi) in rows {
        let mut base_shift = 0.0f64;
        let mut y_terms: Vec<(usize, f64)> = Vec::new();
        for &(j, a) in terms {
            if a == 0.0 {
                continue;
            }
            match maps[j] {
                VarMap::Fixed(v) => base_shift += a * v,
                VarMap::LowerShifted { base, col, .. } => {
                    base_shift += a * base;
                    y_terms.push((col, a));
                }
                VarMap::UpperShifted { base, col } => {
                    base_shift += a * base;
                    y_terms.push((col, -a));
                }
                VarMap::Free { pos_col, neg_col } => {
                    y_terms.push((pos_col, a));
                    y_terms.push((neg_col, -a));
                }
            }
        }

        if rlo.is_finite() && rhi.is_finite() && (rhi - rlo).abs() <= 1e-11 {
            std_rows.push(StdRow {
                coeffs: y_terms,
                rhs: 0.5 * (rlo + rhi) - base_shift,
                slack_sign: 0.0,
            });
        } else {
            if rhi.is_finite() {
                std_rows.push(StdRow {
                    coeffs: y_terms.clone(),
                    rhs: rhi - base_shift,
                    slack_sign: 1.0,
                });
            }
            if rlo.is_finite() {
                std_rows.push(StdRow {
                    coeffs: y_terms,
                    rhs: rlo - base_shift,
                    slack_sign: -1.0,
                });
            }
        }
    }

    for (col, gap) in ub_rows {
        std_rows.push(StdRow {
            coeffs: vec![(col, 1.0)],
            rhs: gap,
            slack_sign: 1.0,
        });
    }

    // Handle 0-row case directly.
    if std_rows.is_empty() {
        let mut x = vec![0.0; n];
        for j in 0..n {
            let c = obj_min[j];
            if c < -EPS && !upper[j].is_finite() {
                return (LpStatus::Unbounded, Vec::new(), 0);
            }
            if c > EPS && !lower[j].is_finite() {
                return (LpStatus::Unbounded, Vec::new(), 0);
            }
            x[j] = if c < -EPS {
                upper[j]
            } else if c > EPS {
                lower[j]
            } else if lower[j].is_finite() {
                lower[j]
            } else if upper[j].is_finite() {
                upper[j]
            } else {
                0.0
            };
        }
        return (LpStatus::Optimal, x, 0);
    }

    let n_rows = std_rows.len();
    let mut n_slacks = 0usize;
    let mut slack_col_of_row: Vec<Option<usize>> = vec![None; n_rows];
    for (r, row) in std_rows.iter().enumerate() {
        if row.slack_sign != 0.0 {
            slack_col_of_row[r] = Some(n_dec + n_slacks);
            n_slacks += 1;
        }
    }
    let n_real = n_dec + n_slacks;

    // Flip negative RHS rows so b >= 0, and determine which rows need artificial variables.
    let mut basis = vec![0usize; n_rows];
    let mut art_cols: Vec<(usize, usize)> = Vec::new(); // (row, col)
    let mut n_art = 0usize;
    let mut flipped = vec![false; n_rows];

    for (r, row) in std_rows.iter_mut().enumerate() {
        if row.rhs < -1e-12 {
            flipped[r] = true;
            row.rhs = -row.rhs;
            for (_, v) in &mut row.coeffs {
                *v = -*v;
            }
            row.slack_sign = -row.slack_sign;
        } else if row.rhs < 0.0 {
            row.rhs = 0.0;
        }

        if row.slack_sign > 0.0 {
            basis[r] = slack_col_of_row[r].unwrap();
        } else {
            let acol = n_real + n_art;
            n_art += 1;
            basis[r] = acol;
            art_cols.push((r, acol));
        }
    }

    let n_total = n_real + n_art;
    let stride = n_total + 1;
    let mut tab = vec![0.0f64; (n_rows + 1) * stride];

    for (r, row) in std_rows.iter().enumerate() {
        let base = r * stride;
        for &(c, v) in &row.coeffs {
            tab[base + c] += v;
        }
        if let Some(sc) = slack_col_of_row[r] {
            tab[base + sc] = row.slack_sign;
        }
        tab[base + n_total] = row.rhs;
    }
    for &(r, acol) in &art_cols {
        tab[r * stride + acol] = 1.0;
    }

    let pivot = |tab: &mut [f64], basis: &mut [usize], leave: usize, enter: usize| {
        let p = tab[leave * stride + enter];
        let inv_p = 1.0 / p;
        let lbase = leave * stride;
        for c in 0..stride {
            tab[lbase + c] *= inv_p;
        }
        tab[lbase + enter] = 1.0;

        for r in 0..=n_rows {
            if r == leave {
                continue;
            }
            let rbase = r * stride;
            let factor = tab[rbase + enter];
            if factor.abs() <= 1e-15 {
                continue;
            }
            for c in 0..stride {
                tab[rbase + c] -= factor * tab[lbase + c];
            }
            tab[rbase + enter] = 0.0;
        }
        basis[leave] = enter;
    };

    let run_simplex = |tab: &mut [f64],
                       basis: &mut [usize],
                       active_cols: usize,
                       max_iters: u64|
     -> (LpStatus, u64) {
        let mut iters = 0u64;
        let obj_base = n_rows * stride;
        loop {
            // Bland's rule: pick first column with reduced cost < -EPS.
            let mut enter = None;
            for c in 0..active_cols {
                if tab[obj_base + c] < -EPS {
                    enter = Some(c);
                    break;
                }
            }
            let Some(ec) = enter else {
                return (LpStatus::Optimal, iters);
            };
            if iters >= max_iters {
                return (LpStatus::IterationLimit, iters);
            }

            // Minimum ratio test with Bland's tie-breaking on smallest basis variable index.
            let mut leave: Option<(usize, f64, usize)> = None;
            for r in 0..n_rows {
                let a = tab[r * stride + ec];
                if a > 1e-10 {
                    let rhs = tab[r * stride + n_total].max(0.0);
                    let ratio = rhs / a;
                    let bvar = basis[r];
                    let better = match leave {
                        None => true,
                        Some((_, best_ratio, best_bvar)) => {
                            ratio < best_ratio - 1e-11
                                || ((ratio - best_ratio).abs() <= 1e-11 && bvar < best_bvar)
                        }
                    };
                    if better {
                        leave = Some((r, ratio, bvar));
                    }
                }
            }
            let Some((lr, _, _)) = leave else {
                return (LpStatus::Unbounded, iters);
            };
            pivot(tab, basis, lr, ec);
            iters += 1;
        }
    };

    let mut total_iters = 0u64;

    // Phase I: minimize sum of artificials if any exist.
    if n_art > 0 {
        let obj_base = n_rows * stride;
        for c in 0..stride {
            tab[obj_base + c] = 0.0;
        }
        for c in n_real..n_total {
            tab[obj_base + c] = 1.0;
        }
        // Eliminate basic artificials from reduced-cost row.
        for &(r, _) in &art_cols {
            let rbase = r * stride;
            for c in 0..stride {
                tab[obj_base + c] -= tab[rbase + c];
            }
        }

        let (st1, it1) = run_simplex(&mut tab, &mut basis, n_total, iter_limit);
        total_iters += it1;
        if st1 != LpStatus::Optimal {
            return (st1, Vec::new(), total_iters);
        }
        let phase1_val = -tab[n_rows * stride + n_total];
        if phase1_val > 1e-6 {
            return (LpStatus::Infeasible, Vec::new(), total_iters);
        }

        // Pivot any degenerate artificial variable out of the basis if possible.
        for r in 0..n_rows {
            if basis[r] >= n_real {
                let mut pivot_col = None;
                let mut best_abs = 1e-8;
                for c in 0..n_real {
                    let v = tab[r * stride + c].abs();
                    if v > best_abs {
                        best_abs = v;
                        pivot_col = Some(c);
                    }
                }
                if let Some(ec) = pivot_col {
                    pivot(&mut tab, &mut basis, r, ec);
                }
            }
        }
    }

    // Phase II: build true objective vector over y and slacks (cost 0 on slacks and artificials).
    let mut c_full = vec![0.0f64; n_total];
    for j in 0..n {
        let cj = obj_min[j];
        match maps[j] {
            VarMap::Fixed(_) => {}
            VarMap::LowerShifted { col, .. } => c_full[col] = cj,
            VarMap::UpperShifted { col, .. } => c_full[col] = -cj,
            VarMap::Free { pos_col, neg_col } => {
                c_full[pos_col] = cj;
                c_full[neg_col] = -cj;
            }
        }
    }

    let obj_base = n_rows * stride;
    for c in 0..n_total {
        tab[obj_base + c] = c_full[c];
    }
    tab[obj_base + n_total] = 0.0;
    for r in 0..n_rows {
        let cb = c_full[basis[r]];
        if cb != 0.0 {
            let rbase = r * stride;
            for c in 0..stride {
                tab[obj_base + c] -= cb * tab[rbase + c];
            }
        }
    }

    let rem_iters = iter_limit.saturating_sub(total_iters);
    let (st2, it2) = run_simplex(&mut tab, &mut basis, n_real, rem_iters);
    total_iters += it2;
    if st2 != LpStatus::Optimal {
        return (st2, Vec::new(), total_iters);
    }

    // Extract decision variable values y[0..n_dec].
    let mut y = vec![0.0f64; n_real];
    for r in 0..n_rows {
        if basis[r] < n_real {
            y[basis[r]] = tab[r * stride + n_total].max(0.0);
        }
    }

    let mut x = vec![0.0f64; n];
    for j in 0..n {
        x[j] = match maps[j] {
            VarMap::Fixed(v) => v,
            VarMap::LowerShifted { base, col, .. } => base + y[col],
            VarMap::UpperShifted { base, col } => base - y[col],
            VarMap::Free { pos_col, neg_col } => y[pos_col] - y[neg_col],
        };
    }

    (LpStatus::Optimal, x, total_iters)
}

impl LpOracle for SimplexTestOracle {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        self.calls += 1;
        let n = self.mip.n_cols();
        let m = self.mip.n_rows();
        let sense = req.sense_override.unwrap_or(self.mip.lp.sense);
        let obj_raw = req.obj_override.unwrap_or(&self.mip.lp.obj);
        let sign = sense.sign();
        let obj_min: Vec<f64> = obj_raw.iter().map(|&c| sign * c).collect();

        let csr = self.mip.lp.csc.to_csr();
        let mut rows = Vec::with_capacity(m);
        for i in 0..m {
            let (cols, vals) = csr.row(i);
            let terms: Vec<(usize, f64)> = cols
                .iter()
                .zip(vals.iter())
                .map(|(&c, &v)| (c as usize, v))
                .collect();
            let (rlo, rhi) = self.mip.lp.row_bounds(i);
            rows.push((terms, rlo, rhi));
        }

        let (status, primal, iters) =
            solve_dense_lp_min(n, &rows, req.lower, req.upper, &obj_min, req.iter_limit);

        if status != LpStatus::Optimal {
            let mut sol = LpSolution::empty(status);
            sol.iterations = iters;
            return sol;
        }

        let obj = if req.obj_override.is_some() {
            obj_raw.iter().zip(primal.iter()).map(|(&c, &x)| c * x).sum()
        } else {
            self.mip.lp.eval_obj(&primal)
        };

        LpSolution {
            status: LpStatus::Optimal,
            obj,
            primal,
            dual: Vec::new(),
            reduced_costs: Vec::new(),
            basis: None,
            iterations: iters,
            solve_time_s: 0.0,
        }
    }

    /// Exact piecewise-linear L1 projection adding auxiliary `d_k >= |x_j - target_j|` variables
    /// for strictly interior general integers (Bertacco-Fischetti-Lodi 2007).
    fn solve_l1_projection(
        &mut self,
        lower: &[f64],
        upper: &[f64],
        targets: &[L1Target],
        linear_obj: &[f64],
        _reference_primal: Option<&[f64]>,
        iter_limit: u64,
        _warm_start: Option<&nm_core::Basis>,
    ) -> LpSolution {
        self.calls += 1;
        let n = self.mip.n_cols();
        let m = self.mip.n_rows();

        let csr = self.mip.lp.csc.to_csr();
        let mut rows = Vec::with_capacity(m + 2 * targets.len());
        for i in 0..m {
            let (cols, vals) = csr.row(i);
            let terms: Vec<(usize, f64)> = cols
                .iter()
                .zip(vals.iter())
                .map(|(&c, &v)| (c as usize, v))
                .collect();
            let (rlo, rhi) = self.mip.lp.row_bounds(i);
            rows.push((terms, rlo, rhi));
        }

        let mut ext_lo = lower.to_vec();
        let mut ext_hi = upper.to_vec();
        let mut ext_obj = linear_obj.to_vec();
        let mut n_ext = n;

        for t in targets {
            let j = t.col;
            if j >= n || t.weight == 0.0 {
                continue;
            }
            if lower[j].is_finite() && t.target <= lower[j] + 1e-9 {
                ext_obj[j] += t.weight;
            } else if upper[j].is_finite() && t.target >= upper[j] - 1e-9 {
                ext_obj[j] -= t.weight;
            } else {
                // Interior target: add d >= 0 with x_j - d <= target and -x_j - d <= -target.
                let d_col = n_ext;
                n_ext += 1;
                ext_lo.push(0.0);
                ext_hi.push(f64::INFINITY);
                ext_obj.push(t.weight);
                rows.push((vec![(j, 1.0), (d_col, -1.0)], f64::NEG_INFINITY, t.target));
                rows.push((vec![(j, -1.0), (d_col, -1.0)], f64::NEG_INFINITY, -t.target));
            }
        }

        let (status, primal_ext, iters) =
            solve_dense_lp_min(n_ext, &rows, &ext_lo, &ext_hi, &ext_obj, iter_limit);
        if status != LpStatus::Optimal {
            let mut sol = LpSolution::empty(status);
            sol.iterations = iters;
            return sol;
        }
        let primal = primal_ext[..n].to_vec();
        let obj = self.mip.lp.eval_obj(&primal);
        LpSolution {
            status: LpStatus::Optimal,
            obj,
            primal,
            dual: Vec::new(),
            reduced_costs: Vec::new(),
            basis: None,
            iterations: iters,
            solve_time_s: 0.0,
        }
    }
}

/// Wrapper implementing ONLY `solve_lp` (inheriting the default `solve_l1_projection`)
/// so we verify the default `LpOracle::solve_l1_projection` works cleanly on general integers too.
struct BasicOnlyOracle {
    inner: SimplexTestOracle,
}

impl LpOracle for BasicOnlyOracle {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        self.inner.solve_lp(req)
    }
}

// ---------------------------------------------------------------------------
// Test problem builders
// ---------------------------------------------------------------------------

fn build_mip(
    name: &str,
    sense: Sense,
    obj_offset: f64,
    obj: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    var_types: Vec<VarType>,
    row_sense: Vec<RowSense>,
    rhs: Vec<f64>,
    range_val: Vec<f64>,
    triplets: &[Triplet],
) -> MipProblem {
    let m = row_sense.len();
    let n = obj.len();
    let csc = CscMatrix::from_triplets(m, n, triplets).unwrap();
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
    MipProblem::new(lp, var_types).unwrap()
}

/// 0-1 Knapsack (Maximization with obj_offset = 10.0) with fractional LP optimum.
/// max 10 + 16 x0 + 19 x1 + 23 x2 + 28 x3 + 12 x4 + 15 x5
/// s.t. 2 x0 + 3 x1 + 4 x2 + 5 x3 + 3 x4 + 4 x5 <= 11
fn problem_knapsack() -> MipProblem {
    let weights = [2.0, 3.0, 4.0, 5.0, 3.0, 4.0];
    let values = vec![16.0, 19.0, 23.0, 28.0, 12.0, 15.0];
    let n = values.len();
    let triplets: Vec<Triplet> = weights
        .iter()
        .enumerate()
        .map(|(j, &w)| Triplet::new(0, j as u32, w))
        .collect();
    build_mip(
        "knapsack_01",
        Sense::Max,
        10.0,
        values,
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![RowSense::Le],
        vec![11.0],
        vec![0.0],
        &triplets,
    )
}

/// 2D Multidimensional 0-1 Knapsack (Maximization) with tight interacting budgets.
fn problem_multidim_knapsack() -> MipProblem {
    let n = 8;
    let obj = vec![12.0, 18.0, 15.0, 22.0, 14.0, 25.0, 19.0, 11.0];
    let w0 = [4.0, 6.0, 5.0, 8.0, 3.0, 9.0, 7.0, 4.0];
    let w1 = [7.0, 4.0, 6.0, 5.0, 8.0, 6.0, 3.0, 5.0];
    let mut triplets = Vec::new();
    for j in 0..n {
        triplets.push(Triplet::new(0, j as u32, w0[j]));
        triplets.push(Triplet::new(1, j as u32, w1[j]));
    }
    build_mip(
        "md_knapsack",
        Sense::Max,
        0.0,
        obj,
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![RowSense::Le, RowSense::Le],
        vec![19.0, 18.0],
        vec![0.0, 0.0],
        &triplets,
    )
}

/// Set Covering (Minimization, all Ge constraints -> zero up-locks on every variable!).
/// Contains two coupled odd-cycle cores so the LP relaxation is strictly fractional (0.5s),
/// while integer covers have higher cost and heuristics beat the trivial all-ones cover.
fn problem_set_covering() -> MipProblem {
    let n = 8;
    let m = 8;
    let obj = vec![4.0, 4.0, 4.0, 5.0, 5.0, 5.0, 6.0, 7.0];
    // Rows 0..3: odd cycle on {0,1,2} (LP opt = 0.5 each, sum = 6.0; IP needs 2, cost = 8.0)
    // Rows 3..6: odd cycle on {3,4,5} (LP opt = 0.5 each)
    // Rows 6..8: coupling constraints involving {6,7}
    let covers: [&[usize]; 8] = [
        &[0, 1],
        &[1, 2],
        &[0, 2],
        &[3, 4],
        &[4, 5],
        &[3, 5],
        &[0, 3, 6],
        &[2, 5, 7],
    ];
    let mut triplets = Vec::new();
    for (i, cols) in covers.iter().enumerate() {
        for &j in *cols {
            triplets.push(Triplet::new(i as u32, j as u32, 1.0));
        }
    }
    build_mip(
        "set_covering",
        Sense::Min,
        0.0,
        obj,
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![RowSense::Ge; m],
        vec![1.0; m],
        vec![0.0; m],
        &triplets,
    )
}

/// Generalized Assignment Problem (GAP): 4 jobs assigned to 3 machines.
/// Each job assigned to exactly 1 machine (`Eq` rows) subject to machine capacities (`Le` rows).
/// Every variable has BOTH up-locks and down-locks!
fn problem_generalized_assignment() -> MipProblem {
    let n_jobs = 4;
    let n_mach = 3;
    let n = n_jobs * n_mach;
    // var index = job * n_mach + mach
    let cost = [
        // job 0
        10.0, 14.0, 18.0, // job 1
        12.0, 9.0, 15.0, // job 2
        17.0, 13.0, 8.0, // job 3
        11.0, 16.0, 10.0,
    ];
    let res = [
        // job 0
        5.0, 4.0, 3.0, // job 1
        4.0, 6.0, 3.0, // job 2
        3.0, 5.0, 6.0, // job 3
        6.0, 3.0, 5.0,
    ];
    let cap = [8.0, 8.0, 8.0];

    let mut triplets = Vec::new();
    let mut row_sense = Vec::new();
    let mut rhs = Vec::new();

    // Job assignment equalities: sum_m x_{j,m} == 1
    for j in 0..n_jobs {
        for m in 0..n_mach {
            triplets.push(Triplet::new(j as u32, (j * n_mach + m) as u32, 1.0));
        }
        row_sense.push(RowSense::Eq);
        rhs.push(1.0);
    }
    // Machine capacity inequalities: sum_j res_{j,m} x_{j,m} <= cap_m
    for m in 0..n_mach {
        for j in 0..n_jobs {
            triplets.push(Triplet::new(
                (n_jobs + m) as u32,
                (j * n_mach + m) as u32,
                res[j * n_mach + m],
            ));
        }
        row_sense.push(RowSense::Le);
        rhs.push(cap[m]);
    }

    let n_rows = row_sense.len();
    build_mip(
        "gap_4x3",
        Sense::Min,
        0.0,
        cost.to_vec(),
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        row_sense,
        rhs,
        vec![0.0; n_rows],
        &triplets,
    )
}

/// Multi-constraint Mixed-Integer LP with general integers, binary variables, continuous variables,
/// negative lower bounds, and a two-sided `Range` constraint.
///
/// Variables:
/// - x0, x1: general integers in [0, 8]
/// - x2: general integer in [-3, 5]
/// - x3, x4: binary in {0, 1}
/// - x5: continuous in [0, 20]
fn problem_general_milp() -> MipProblem {
    let triplets = vec![
        // r0 (Le): 2 x0 + 3 x1 + x2 - 2 x3 <= 13
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 3.0),
        Triplet::new(0, 2, 1.0),
        Triplet::new(0, 3, -2.0),
        // r1 (Ge): x0 + 2 x1 + x5 >= 7.5
        Triplet::new(1, 0, 1.0),
        Triplet::new(1, 1, 2.0),
        Triplet::new(1, 5, 1.0),
        // r2 (Range [3.0, 9.0]): x0 + x1 + x2 + 2 x4 in [3, 9]
        Triplet::new(2, 0, 1.0),
        Triplet::new(2, 1, 1.0),
        Triplet::new(2, 2, 1.0),
        Triplet::new(2, 4, 2.0),
        // r3 (Le): x5 - 4 x3 - 5 x4 <= 2.0
        Triplet::new(3, 5, 1.0),
        Triplet::new(3, 3, -4.0),
        Triplet::new(3, 4, -5.0),
    ];

    build_mip(
        "general_milp",
        Sense::Min,
        5.0,
        vec![3.0, 2.0, -1.5, 4.0, 3.5, 1.2],
        vec![0.0, 0.0, -3.0, 0.0, 0.0, 0.0],
        vec![8.0, 8.0, 5.0, 1.0, 1.0, 20.0],
        vec![
            VarType::Integer,
            VarType::Integer,
            VarType::Integer,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
        ],
        vec![RowSense::Le, RowSense::Ge, RowSense::Range, RowSense::Le],
        vec![13.0, 7.5, 3.0, 2.0],
        vec![0.0, 0.0, 6.0, 0.0],
        &triplets,
    )
}

/// LP-feasible but strictly MIP-infeasible problem:
/// `2 x0 + 2 x1 == 1`, `x0, x1 in {0, 1}` (LP optimal has x0 = 0.5, x1 = 0).
fn problem_infeasible_mip() -> MipProblem {
    let triplets = vec![Triplet::new(0, 0, 2.0), Triplet::new(0, 1, 2.0)];
    build_mip(
        "infeasible_mip",
        Sense::Min,
        0.0,
        vec![1.0, 2.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![RowSense::Eq],
        vec![1.0],
        vec![0.0],
        &triplets,
    )
}

/// Tight binary equality/cardinality problem where rounding directly fails and FP / diving
/// must coordinate multiple variables (often triggering FP perturbation / cycle breaking).
/// min  x0 + 2 x1 + 3 x2 + 4 x3 + 5 x4 + 6 x5
/// s.t. 2 x0 + 3 x1 + 4 x2 + 5 x3 + 6 x4 + 7 x5 == 10
///      x0 + x1 + x2 <= 1
///      x3 + x4 + x5 <= 2
fn problem_tight_equality_mip() -> MipProblem {
    let n = 6;
    let triplets = vec![
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 3.0),
        Triplet::new(0, 2, 4.0),
        Triplet::new(0, 3, 5.0),
        Triplet::new(0, 4, 6.0),
        Triplet::new(0, 5, 7.0),
        Triplet::new(1, 0, 1.0),
        Triplet::new(1, 1, 1.0),
        Triplet::new(1, 2, 1.0),
        Triplet::new(2, 3, 1.0),
        Triplet::new(2, 4, 1.0),
        Triplet::new(2, 5, 1.0),
    ];
    build_mip(
        "tight_eq_mip",
        Sense::Min,
        0.0,
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![0.0; n],
        vec![1.0; n],
        vec![VarType::Binary; n],
        vec![RowSense::Eq, RowSense::Le, RowSense::Le],
        vec![10.0, 1.0, 2.0],
        vec![0.0, 0.0, 0.0],
        &triplets,
    )
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[test]
fn verifier_catches_all_violation_types_and_polishes_cleanly() {
    let mip = problem_general_milp();
    let tol = Tolerances::default();

    // Feasible integer point: x0=2, x1=2, x2=0, x3=0, x4=1, x5=2.0
    // r0: 2*2 + 3*2 + 0 - 0 = 10 <= 13 (ok)
    // r1: 2 + 4 + 2 = 8 >= 7.5 (ok)
    // r2: 2 + 2 + 0 + 2 = 6 in [3, 9] (ok)
    // r3: 2 - 0 - 5 = -3 <= 2 (ok)
    let good = vec![2.0, 2.0, 0.0, 0.0, 1.0, 2.0];
    assert!(verify_mip_feasible(&mip, &good, &tol));

    // Slightly noisy integer within INT_TOL snaps cleanly.
    let noisy = vec![2.0 + 1e-8, 2.0 - 2e-8, 0.0, 0.0, 1.0 - 5e-8, 2.0];
    let (clean, obj) = polish_and_verify(&mip, &noisy, &tol).expect("should polish cleanly");
    assert_eq!(clean[0], 2.0);
    assert_eq!(clean[1], 2.0);
    assert_eq!(clean[4], 1.0);
    assert!((obj - mip.lp.eval_obj(&good)).abs() < 1e-12);

    // Fractional integer fails.
    let frac = vec![2.5, 2.0, 0.0, 0.0, 1.0, 2.0];
    let rep_frac = check_mip_feasibility(&mip, &frac, &tol);
    assert!(!rep_frac.feasible);
    assert_eq!(rep_frac.worst_int_col, Some(0));

    // Bound violation fails (x2 = -4 < -3).
    let bad_bnd = vec![2.0, 2.0, -4.0, 0.0, 1.0, 2.0];
    let rep_bnd = check_mip_feasibility(&mip, &bad_bnd, &tol);
    assert!(!rep_bnd.feasible);
    assert_eq!(rep_bnd.worst_bound_col, Some(2));

    // Row violation fails (x5 = 0 => r1 = 6 < 7.5).
    let bad_row = vec![2.0, 2.0, 0.0, 0.0, 1.0, 0.0];
    let rep_row = check_mip_feasibility(&mip, &bad_row, &tol);
    assert!(!rep_row.feasible);
    assert_eq!(rep_row.worst_row, Some(1));

    // Non-finite and dimension mismatch fail.
    let nan_vec = vec![f64::NAN, 2.0, 0.0, 0.0, 1.0, 2.0];
    assert!(!verify_mip_feasible(&mip, &nan_vec, &tol));
    assert!(!verify_mip_feasible(&mip, &[1.0, 2.0], &tol));
}

#[test]
fn domain_propagator_incremental_bounds_infinities_and_rollback() {
    // 2 x0 - x1 <= 4, x0 >= 0 (unbounded above!), x1 in [0, 2]
    // Single-infinity deduction: x0 <= (4 + 2) / 2 = 3!
    let triplets = vec![Triplet::new(0, 0, 2.0), Triplet::new(0, 1, -1.0)];
    let mip = build_mip(
        "inf_prop",
        Sense::Min,
        0.0,
        vec![1.0, 1.0],
        vec![0.0, 0.0],
        vec![f64::INFINITY, 2.0],
        vec![VarType::Integer, VarType::Integer],
        vec![RowSense::Le],
        vec![4.0],
        vec![0.0],
        &triplets,
    );
    let csr = mip.lp.csr().unwrap();
    let mut prop = DomainPropagator::new(&mip, Tolerances::default()).unwrap();

    // Initially max_act is +inf because x0 has +inf upper bound.
    assert_eq!(prop.row_max_activity(0), f64::INFINITY);
    assert_eq!(prop.row_min_activity(0), -2.0);

    let cp0 = prop.checkpoint();
    let tightened = prop.propagate(&mip, csr, 100).unwrap();
    assert!(tightened >= 1);
    assert_eq!(prop.upper[0], 3.0);
    assert_eq!(prop.row_max_activity(0), 6.0);

    // Fix x1 = 0 => 2 x0 <= 4 => x0 <= 2.
    let cp1 = prop.checkpoint();
    prop.fix_var(&mip, csr, 1, 0.0).unwrap();
    prop.propagate(&mip, csr, 100).unwrap();
    assert_eq!(prop.upper[0], 2.0);
    assert_eq!(prop.row_min_activity(0), 0.0);
    assert_eq!(prop.row_max_activity(0), 4.0);

    // Rollback to cp1 restores x1 in [0, 2] and x0 in [0, 3].
    prop.rollback(&mip, csr, cp1);
    assert_eq!(prop.upper[1], 2.0);
    assert_eq!(prop.upper[0], 3.0);
    assert_eq!(prop.row_min_activity(0), -2.0);
    assert_eq!(prop.row_max_activity(0), 6.0);

    // Rollback to cp0 restores x0 upper bound = +inf and max_act = +inf!
    prop.rollback(&mip, csr, cp0);
    assert_eq!(prop.upper[0], f64::INFINITY);
    assert_eq!(prop.row_max_activity(0), f64::INFINITY);

    // Conflict detection: forcing x0 >= 4 with x1 in [0, 2] makes min_act = 6 > 4.
    prop.tighten_lower(&mip, csr, 0, 4.0).unwrap();
    let err = prop.propagate(&mip, csr, 100).unwrap_err();
    assert_eq!(err, PropagationError::RowInfeasible { row: 0 });
}

#[test]
fn knapsack_all_heuristics_find_valid_solutions_and_handle_max_offset() {
    let mip = problem_knapsack();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);
    // LP relaxation must be fractional on this knapsack.
    assert!(lp_sol.primal.iter().any(|&v| !tol.is_integer(v)));

    let rcfg = RoundingConfig::default();

    // 1. Simple rounding (all down_locks == 0 on 0-1 knapsack with positive weights!).
    let locks = VarLocks::compute(&mip);
    assert!(locks.down.iter().all(|&d| d == 0));
    let r_simple = simple_rounding(&mip, &lp_sol.primal, &rcfg).expect("simple rounding");
    assert_eq!(r_simple.kind, HeuristicKind::SimpleRounding);
    assert!(verify_mip_feasible(&mip, &r_simple.primal, &tol));
    assert!(r_simple.obj >= 10.0); // includes obj_offset = 10.0

    // 2. ZI-rounding.
    let r_zi = zi_rounding(&mip, &lp_sol.primal, &rcfg).expect("zi rounding");
    assert_eq!(r_zi.kind, HeuristicKind::ZiRounding);
    assert!(verify_mip_feasible(&mip, &r_zi.primal, &tol));

    // 3. Lock rounding + polish.
    let r_lock = lock_rounding(&mip, &lp_sol.primal, &rcfg).expect("lock rounding");
    assert_eq!(r_lock.kind, HeuristicKind::LockRounding);
    assert!(verify_mip_feasible(&mip, &r_lock.primal, &tol));

    // 4. All 5 diving strategies.
    let pc = PseudocostInfo {
        down: vec![2.0; mip.n_cols()],
        up: vec![2.0; mip.n_cols()],
    };
    let mut shifted_root = lp_sol.primal.clone();
    shifted_root[0] = 0.0;
    for strat in [
        DiveStrategy::Fractional,
        DiveStrategy::Coefficient,
        DiveStrategy::Guided,
        DiveStrategy::Objective,
        DiveStrategy::Linesearch,
    ] {
        let mut dcfg = DivingConfig::default();
        dcfg.strategy = strat;
        let res = run_diving(
            &mip,
            &lp_sol.primal,
            Some(&r_simple.primal),
            Some(&shifted_root),
            Some(&pc),
            &mut oracle,
            &dcfg,
        )
        .unwrap_or_else(|| panic!("diving {strat:?} should find feasible knapsack solution"));
        assert!(verify_mip_feasible(&mip, &res.primal, &tol));
        assert!(res.stats.lp_solves >= 1, "diving {strat:?} should perform LP re-solves");
        assert!(res.obj <= lp_sol.obj + 1e-6); // Maximization: integer obj <= LP bound
    }

    // 5. Classic FP & Objective FP 2.0.
    let fp_classic =
        classic_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("classic FP");
    assert!(verify_mip_feasible(&mip, &fp_classic.primal, &tol));

    let fp_obj =
        objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("objective FP");
    assert!(verify_mip_feasible(&mip, &fp_obj.primal, &tol));
    // Objective FP 2.0 should produce a strong knapsack objective (true IP opt is 10 + 73 = 83:
    // items {0,1,2} w=9 v=58 or {0,1,3} w=10 v=63 -> 73, or {0,2,3} w=11 v=67 -> 77).
    assert!(fp_obj.obj >= 60.0, "expected strong objective, got {}", fp_obj.obj);
}

#[test]
fn set_covering_all_heuristics_find_valid_covers_and_improve_objective() {
    let mip = problem_set_covering();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);
    assert!(lp_sol.primal.iter().any(|&v| !tol.is_integer(v)));

    // Trivial all-ones cover has cost sum(obj) = 45.5.
    let trivial_cover = vec![1.0; mip.n_cols()];
    assert!(verify_mip_feasible(&mip, &trivial_cover, &tol));
    let trivial_obj = mip.lp.eval_obj(&trivial_cover);

    let rcfg = RoundingConfig::default();
    let r_simple = simple_rounding(&mip, &lp_sol.primal, &rcfg).expect("simple rounding");
    assert!(verify_mip_feasible(&mip, &r_simple.primal, &tol));
    assert!(r_simple.obj < trivial_obj);

    let r_zi = zi_rounding(&mip, &lp_sol.primal, &rcfg).expect("zi rounding");
    assert!(verify_mip_feasible(&mip, &r_zi.primal, &tol));
    assert!(r_zi.obj < trivial_obj);

    let r_lock = lock_rounding(&mip, &lp_sol.primal, &rcfg).expect("lock rounding");
    assert!(verify_mip_feasible(&mip, &r_lock.primal, &tol));
    assert!(r_lock.obj < trivial_obj);

    let d_res = run_diving_suite(
        &mip,
        &lp_sol.primal,
        Some(&trivial_cover),
        Some(&lp_sol.primal),
        None,
        &mut oracle,
        &[
            DiveStrategy::Fractional,
            DiveStrategy::Coefficient,
            DiveStrategy::Objective,
            DiveStrategy::Guided,
            DiveStrategy::Linesearch,
        ],
        &DivingConfig::default(),
    )
    .expect("diving suite");
    assert!(verify_mip_feasible(&mip, &d_res.primal, &tol));
    assert!(d_res.obj < trivial_obj);

    let fp_res =
        objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("objective FP");
    assert!(verify_mip_feasible(&mip, &fp_res.primal, &tol));
    assert!(fp_res.obj < trivial_obj);
}

#[test]
fn generalized_assignment_equality_and_capacity_constraints() {
    let mip = problem_generalized_assignment();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);
    assert!(lp_sol.primal.iter().any(|&v| !tol.is_integer(v)));

    // Simple rounding MUST return None because equality rows create both up and down locks!
    let locks = VarLocks::compute(&mip);
    assert!(locks.up.iter().all(|&u| u >= 1));
    assert!(locks.down.iter().all(|&d| d >= 1));
    assert!(simple_rounding(&mip, &lp_sol.primal, &RoundingConfig::default()).is_none());

    // Lock rounding + repair, diving, and FP 2.0 should all find feasible assignments.
    if let Some(rl) = lock_rounding(&mip, &lp_sol.primal, &RoundingConfig::default()) {
        assert!(verify_mip_feasible(&mip, &rl.primal, &tol));
    }

    let d_frac = run_diving(
        &mip,
        &lp_sol.primal,
        None,
        None,
        None,
        &mut oracle,
        &DivingConfig {
            strategy: DiveStrategy::Fractional,
            lp_solve_freq: 1,
            max_backtracks: 16,
            ..DivingConfig::default()
        },
    )
    .expect("fractional diving on GAP");
    assert!(verify_mip_feasible(&mip, &d_frac.primal, &tol));

    let d_coeff = run_diving(
        &mip,
        &lp_sol.primal,
        None,
        None,
        None,
        &mut oracle,
        &DivingConfig {
            strategy: DiveStrategy::Coefficient,
            lp_solve_freq: 1,
            max_backtracks: 16,
            ..DivingConfig::default()
        },
    )
    .expect("coefficient diving on GAP");
    assert!(verify_mip_feasible(&mip, &d_coeff.primal, &tol));

    let fp_res =
        objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("FP 2.0 on GAP");
    assert!(verify_mip_feasible(&mip, &fp_res.primal, &tol));
    assert!(fp_res.obj >= lp_sol.obj - 1e-6);
}

#[test]
fn general_integer_mixed_milp_with_range_negative_bounds_and_default_oracle() {
    let mip = problem_general_milp();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);

    // Rounding suite.
    if let Some(rr) = run_rounding_suite(&mip, &lp_sol.primal, &RoundingConfig::default()) {
        assert!(verify_mip_feasible(&mip, &rr.primal, &tol));
    }

    // Diving suite.
    let d_res = run_diving_suite(
        &mip,
        &lp_sol.primal,
        None,
        Some(&lp_sol.primal),
        None,
        &mut oracle,
        &[
            DiveStrategy::Fractional,
            DiveStrategy::Coefficient,
            DiveStrategy::Objective,
            DiveStrategy::Linesearch,
        ],
        &DivingConfig::default(),
    )
    .expect("diving on general MILP");
    assert!(verify_mip_feasible(&mip, &d_res.primal, &tol));

    // Objective FP 2.0 with exact auxiliary L1 oracle.
    let fp_exact = objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol)
        .expect("FP 2.0 with exact L1 oracle");
    assert!(verify_mip_feasible(&mip, &fp_exact.primal, &tol));

    // Objective FP 2.0 with BasicOnlyOracle (tests default `LpOracle::solve_l1_projection`!).
    let mut basic_oracle = BasicOnlyOracle {
        inner: SimplexTestOracle::new(mip.clone()),
    };
    let fp_basic = objective_feasibility_pump(&mip, &lp_sol.primal, &mut basic_oracle, tol)
        .expect("FP 2.0 with default solve_l1_projection");
    assert!(verify_mip_feasible(&mip, &fp_basic.primal, &tol));
}

#[test]
fn tight_equality_mip_exercises_fp_propagation_and_cycle_breaking() {
    let mip = problem_tight_equality_mip();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);
    assert!(lp_sol.primal.iter().any(|&v| !tol.is_integer(v)));

    // Classic FP (no propagation) must still succeed via cycle detection + perturbation.
    let fp_classic =
        classic_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("classic FP");
    assert!(verify_mip_feasible(&mip, &fp_classic.primal, &tol));

    // Objective FP 2.0 (with propagation) succeeds and finds a valid solution.
    let fp_2 =
        objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).expect("FP 2.0");
    assert!(verify_mip_feasible(&mip, &fp_2.primal, &tol));

    // Diving with backtracking succeeds as well.
    let dive = run_diving(
        &mip,
        &lp_sol.primal,
        None,
        None,
        None,
        &mut oracle,
        &DivingConfig {
            strategy: DiveStrategy::Objective,
            lp_solve_freq: 1,
            max_backtracks: 16,
            ..DivingConfig::default()
        },
    )
    .expect("objective diving");
    assert!(verify_mip_feasible(&mip, &dive.primal, &tol));
}

#[test]
fn infeasible_mip_never_returns_infeasible_incumbent() {
    let mip = problem_infeasible_mip();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);

    let rcfg = RoundingConfig::default();
    assert!(simple_rounding(&mip, &lp_sol.primal, &rcfg).is_none());
    assert!(lock_rounding(&mip, &lp_sol.primal, &rcfg).is_none());
    assert!(zi_rounding(&mip, &lp_sol.primal, &rcfg).is_none());

    for strat in [
        DiveStrategy::Fractional,
        DiveStrategy::Coefficient,
        DiveStrategy::Guided,
        DiveStrategy::Objective,
        DiveStrategy::Linesearch,
    ] {
        let mut dcfg = DivingConfig::default();
        dcfg.strategy = strat;
        assert!(run_diving(&mip, &lp_sol.primal, None, None, None, &mut oracle, &dcfg).is_none());
    }

    assert!(classic_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).is_none());
    assert!(objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).is_none());

    let port = run_fast_heuristics(
        &mip,
        &lp_sol.primal,
        None,
        Some(&lp_sol.primal),
        None,
        &mut oracle,
        &FastHeuristicsConfig::default(),
    );
    assert!(port.is_none());
}

#[test]
fn portfolio_improves_suboptimal_incumbent_on_multidim_knapsack() {
    let mip = problem_multidim_knapsack();
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);

    // Weak feasible incumbent: only item 7 selected (obj = 11.0).
    let weak_inc = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    assert!(verify_mip_feasible(&mip, &weak_inc, &tol));
    let weak_obj = mip.lp.eval_obj(&weak_inc);
    assert_eq!(weak_obj, 11.0);

    let best = run_fast_heuristics(
        &mip,
        &lp_sol.primal,
        Some(&weak_inc),
        Some(&lp_sol.primal),
        None,
        &mut oracle,
        &FastHeuristicsConfig::default(),
    )
    .expect("portfolio should find improved incumbent");

    assert!(verify_mip_feasible(&mip, &best.primal, &tol));
    assert!(
        best.obj > weak_obj + 20.0,
        "expected strong improvement over 11.0, got {}",
        best.obj
    );
    assert!(best.obj <= lp_sol.obj + 1e-6);
}

#[test]
fn zi_rounding_partial_shifts_succeed_on_coupled_fractional_point() {
    // Coupled staircase: |x0 - x1| <= 0.15, x0, x1 in {0, 1}, min 2 x0 + 3 x1.
    // Starting from fractional LP-feasible point (0.4, 0.4), NEITHER variable can reach
    // 0 or 1 in a single step (max shift per step is 0.15 < 0.4). Wallace's multi-pass
    // partial ZI-shifts walk down (0.4, 0.4) -> (0.25, 0.1) -> (0.0, 0.0) without ever
    // violating a constraint!
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, -1.0),
        Triplet::new(1, 0, -1.0),
        Triplet::new(1, 1, 1.0),
    ];
    let mip = build_mip(
        "zi_staircase",
        Sense::Min,
        0.0,
        vec![2.0, 3.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![RowSense::Le, RowSense::Le],
        vec![0.15, 0.15],
        vec![0.0, 0.0],
        &triplets,
    );
    let tol = Tolerances::default();
    let x_lp = vec![0.4, 0.4];

    // Simple rounding cannot run here because both vars have up_locks = 1 and down_locks = 1.
    assert!(simple_rounding(&mip, &x_lp, &RoundingConfig::default()).is_none());

    // ZI-rounding succeeds via multiple partial slack-preserving shifts.
    let res = zi_rounding(&mip, &x_lp, &RoundingConfig::default()).expect("zi_rounding succeeds");
    assert_eq!(res.kind, HeuristicKind::ZiRounding);
    assert!(res.stats.repair_steps >= 4, "expected multi-pass partial shifts");
    assert!(verify_mip_feasible(&mip, &res.primal, &tol));
    assert_eq!(res.primal, vec![0.0, 0.0]);
    assert_eq!(res.obj, 0.0);
}

#[test]
fn pure_lp_and_already_integral_edge_cases() {
    let triplets = vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)];
    let mip = build_mip(
        "pure_lp",
        Sense::Min,
        2.0,
        vec![1.0, 2.0],
        vec![0.0, 0.0],
        vec![5.0, 5.0],
        vec![VarType::Continuous, VarType::Continuous],
        vec![RowSense::Ge],
        vec![3.5],
        vec![0.0],
        &triplets,
    );
    let tol = Tolerances::default();
    let mut oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = oracle.solve_root_lp();
    assert_eq!(lp_sol.status, LpStatus::Optimal);

    let r1 = simple_rounding(&mip, &lp_sol.primal, &RoundingConfig::default()).unwrap();
    assert_eq!(r1.kind, HeuristicKind::AlreadyIntegral);
    assert!(verify_mip_feasible(&mip, &r1.primal, &tol));

    let r2 = run_diving(
        &mip,
        &lp_sol.primal,
        None,
        None,
        None,
        &mut oracle,
        &DivingConfig::default(),
    )
    .unwrap();
    assert_eq!(r2.kind, HeuristicKind::AlreadyIntegral);

    let r3 = objective_feasibility_pump(&mip, &lp_sol.primal, &mut oracle, tol).unwrap();
    assert_eq!(r3.kind, HeuristicKind::AlreadyIntegral);
}

#[test]
fn random_milp_stress_test_zero_infeasible_incumbents() {
    let tol = Tolerances::default();
    let mut rng = nm_core::Xoshiro256PlusPlus::seed_from_u64(2026_9999);
    let mut solved_any = 0usize;

    for inst in 0..20 {
        let n = 6 + (inst % 5);
        let m = 3 + (inst % 4);
        let sense = if inst % 2 == 0 { Sense::Min } else { Sense::Max };
        let obj_offset = (inst as f64) * 0.5 - 3.0;
        let obj: Vec<f64> = (0..n).map(|_| rng.gen_range_f64(-10.0, 10.0).round()).collect();
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        let mut vtypes = Vec::with_capacity(n);
        for j in 0..n {
            match j % 3 {
                0 => {
                    lower.push(0.0);
                    upper.push(1.0);
                    vtypes.push(VarType::Binary);
                }
                1 => {
                    lower.push(-2.0);
                    upper.push(4.0);
                    vtypes.push(VarType::Integer);
                }
                _ => {
                    lower.push(0.0);
                    upper.push(8.0);
                    vtypes.push(VarType::Continuous);
                }
            }
        }

        // Generate a guaranteed feasible witness x_wit so the instance is feasible,
        // then set row bounds around A * x_wit.
        let mut x_wit = vec![0.0; n];
        for j in 0..n {
            x_wit[j] = match vtypes[j] {
                VarType::Binary => (rng.next_usize(2)) as f64,
                VarType::Integer => (rng.gen_range_usize(0, 5) as f64) - 1.0,
                VarType::Continuous => rng.gen_range_f64(0.5, 4.0),
            };
        }

        let mut triplets = Vec::new();
        let mut row_sense = Vec::with_capacity(m);
        let mut rhs = Vec::with_capacity(m);
        let mut range_val = Vec::with_capacity(m);

        for i in 0..m {
            let mut act = 0.0;
            for j in 0..n {
                if rng.next_f64() < 0.65 {
                    let a = rng.gen_range_f64(-4.0, 4.0).round();
                    if a != 0.0 {
                        triplets.push(Triplet::new(i as u32, j as u32, a));
                        act += a * x_wit[j];
                    }
                }
            }
            match i % 3 {
                0 => {
                    row_sense.push(RowSense::Le);
                    rhs.push(act + rng.gen_range_f64(0.0, 2.5));
                    range_val.push(0.0);
                }
                1 => {
                    row_sense.push(RowSense::Ge);
                    rhs.push(act - rng.gen_range_f64(0.0, 2.5));
                    range_val.push(0.0);
                }
                _ => {
                    let slack_lo = rng.gen_range_f64(0.5, 2.0);
                    let slack_hi = rng.gen_range_f64(0.5, 2.0);
                    row_sense.push(RowSense::Range);
                    rhs.push(act - slack_lo);
                    range_val.push(slack_lo + slack_hi);
                }
            }
        }

        let mip = build_mip(
            &format!("rand_milp_{inst}"),
            sense,
            obj_offset,
            obj,
            lower,
            upper,
            vtypes,
            row_sense,
            rhs,
            range_val,
            &triplets,
        );
        assert!(verify_mip_feasible(&mip, &x_wit, &tol));

        let mut oracle = SimplexTestOracle::new(mip.clone());
        let lp_sol = oracle.solve_root_lp();
        assert_eq!(lp_sol.status, LpStatus::Optimal);

        if let Some(res) = run_fast_heuristics(
            &mip,
            &lp_sol.primal,
            None,
            Some(&lp_sol.primal),
            None,
            &mut oracle,
            &FastHeuristicsConfig::default(),
        ) {
            assert!(
                verify_mip_feasible(&mip, &res.primal, &tol),
                "instance {inst} produced infeasible incumbent!"
            );
            solved_any += 1;
        }
    }

    assert!(
        solved_any >= 18,
        "expected heuristics to solve nearly all feasible random MILPs, solved {solved_any}/20"
    );
}

#[test]
fn diving_respects_cutoff_obj_min_and_max() {
    let tol = Tolerances::default();

    // Case 1 (Min): min x0 + 10 x1, s.t. x0 + x1 >= 1, x0, x1 in {0, 1}.
    let triplets = vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)];
    let mip_min = build_mip(
        "cutoff_min",
        Sense::Min,
        0.0,
        vec![1.0, 10.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![RowSense::Ge],
        vec![1.0],
        vec![0.0],
        &triplets,
    );
    let mut oracle_min = SimplexTestOracle::new(mip_min.clone());

    // Depth 0: x_lp_init = [0, 1] has obj = 10.0, worse than or equal to cutoff -> must return None.
    for cut in [5.0, 10.0] {
        let cfg = DivingConfig {
            cutoff_obj: Some(cut),
            ..DivingConfig::default()
        };
        assert!(
            run_diving(&mip_min, &[0.0, 1.0], None, None, None, &mut oracle_min, &cfg).is_none(),
            "depth-0 Min should reject obj=10 with cutoff={cut}"
        );
    }
    let ok_d0 = run_diving(
        &mip_min,
        &[0.0, 1.0],
        None,
        None,
        None,
        &mut oracle_min,
        &DivingConfig {
            cutoff_obj: Some(11.0),
            ..DivingConfig::default()
        },
    )
    .expect("obj=10 strictly beats cutoff=11");
    assert_eq!(ok_d0.obj, 10.0);

    // Inside dive: x_lp_init = [0.4, 0.6], cutoff = 10.0.
    // Fractional picks x0=0.4 -> x0<=0 -> x1=1 (obj=10.0 == cutoff), MUST backtrack to x0>=1 (obj=1.0)!
    let improved_min = run_diving(
        &mip_min,
        &[0.4, 0.6],
        None,
        None,
        None,
        &mut oracle_min,
        &DivingConfig {
            strategy: DiveStrategy::Fractional,
            lp_solve_freq: 1,
            max_backtracks: 4,
            cutoff_obj: Some(10.0),
            ..DivingConfig::default()
        },
    )
    .expect("should backtrack past obj=10 to find obj=1");
    assert!(verify_mip_feasible(&mip_min, &improved_min.primal, &tol));
    assert_eq!(improved_min.primal, vec![1.0, 0.0]);
    assert_eq!(improved_min.obj, 1.0);
    assert!(improved_min.stats.backtracks >= 1);

    // Case 2 (Max + obj_offset = 100.0): max 100 + 10 x0 + x1, s.t. x0 + x1 <= 1, x0, x1 in {0, 1}.
    let mip_max = build_mip(
        "cutoff_max",
        Sense::Max,
        100.0,
        vec![10.0, 1.0],
        vec![0.0, 0.0],
        vec![1.0, 1.0],
        vec![VarType::Binary, VarType::Binary],
        vec![RowSense::Le],
        vec![1.0],
        vec![0.0],
        &triplets,
    );
    let mut oracle_max = SimplexTestOracle::new(mip_max.clone());

    // Depth 0: x_lp_init = [0, 1] has obj = 101.0; cutoff 105.0 and 101.0 must return None.
    for cut in [105.0, 101.0] {
        let cfg = DivingConfig {
            cutoff_obj: Some(cut),
            ..DivingConfig::default()
        };
        assert!(
            run_diving(&mip_max, &[0.0, 1.0], None, None, None, &mut oracle_max, &cfg).is_none(),
            "depth-0 Max should reject obj=101 with cutoff={cut}"
        );
    }

    // Inside dive: x_lp_init = [0.4, 0.6], cutoff = 101.0.
    // Fractional picks x0<=0 -> [0, 1] (obj=101.0 == cutoff), MUST backtrack to x0>=1 -> [1, 0] (obj=110.0)!
    let improved_max = run_diving(
        &mip_max,
        &[0.4, 0.6],
        None,
        None,
        None,
        &mut oracle_max,
        &DivingConfig {
            strategy: DiveStrategy::Fractional,
            lp_solve_freq: 1,
            max_backtracks: 4,
            cutoff_obj: Some(101.0),
            ..DivingConfig::default()
        },
    )
    .expect("should backtrack past Max obj=101 to find obj=110");
    assert!(verify_mip_feasible(&mip_max, &improved_max.primal, &tol));
    assert_eq!(improved_max.primal, vec![1.0, 0.0]);
    assert_eq!(improved_max.obj, 110.0);
    assert!(improved_max.stats.backtracks >= 1);
}

#[test]
fn corrupt_nan_lp_oracle_handled_safely_in_diving_and_fp() {
    struct NanOracle {
        calls: u64,
    }
    impl LpOracle for NanOracle {
        fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
            self.calls += 1;
            LpSolution {
                status: LpStatus::Optimal,
                obj: 0.0,
                primal: vec![f64::NAN; req.lower.len()],
                dual: Vec::new(),
                reduced_costs: Vec::new(),
                basis: None,
                iterations: 1,
                solve_time_s: 0.0,
            }
        }
    }

    let mip = problem_general_milp();
    let tol = Tolerances::default();
    let mut real_oracle = SimplexTestOracle::new(mip.clone());
    let lp_sol = real_oracle.solve_root_lp();

    // Diving must reject NaN LP solutions and return None (while calling the oracle).
    let mut nan_oracle = NanOracle { calls: 0 };
    assert!(run_diving(
        &mip,
        &lp_sol.primal,
        None,
        None,
        None,
        &mut nan_oracle,
        &DivingConfig::default(),
    )
    .is_none());
    assert!(nan_oracle.calls >= 1);

    // Classic FP and Objective FP 2.0 on 3-var odd-parity MIP (2 x0 + 2 x1 + 2 x2 == 3):
    // root propagation does not prune (0 <= 3 <= 6), no integer point is feasible, so both
    // MUST invoke the NaN oracle, reject the NaN primal, and return None.
    let parity_mip = build_mip(
        "parity_3",
        Sense::Min,
        0.0,
        vec![1.0, 2.0, 3.0],
        vec![0.0; 3],
        vec![1.0; 3],
        vec![VarType::Binary; 3],
        vec![RowSense::Eq],
        vec![3.0],
        vec![0.0],
        &[
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 1, 2.0),
            Triplet::new(0, 2, 2.0),
        ],
    );
    let mut nan_fp = NanOracle { calls: 0 };
    assert!(classic_feasibility_pump(&parity_mip, &[0.5, 0.5, 0.5], &mut nan_fp, tol).is_none());
    let calls_after_classic = nan_fp.calls;
    assert!(calls_after_classic >= 1);
    assert!(objective_feasibility_pump(&parity_mip, &[0.5, 0.5, 0.5], &mut nan_fp, tol).is_none());
    assert!(nan_fp.calls > calls_after_classic);
}

#[test]
fn determinism_and_iteration_budget_enforcement() {
    let mip = problem_generalized_assignment();
    let tol = Tolerances::default();
    let mut o1 = SimplexTestOracle::new(mip.clone());
    let lp_sol = o1.solve_root_lp();

    let cfg = FeasPumpConfig {
        seed: 99_123,
        ..FeasPumpConfig::objective_fp2()
    };
    let r1 = feasibility_pump(&mip, &lp_sol.primal, &mut o1, &cfg).expect("run 1");

    let mut o2 = SimplexTestOracle::new(mip.clone());
    let r2 = feasibility_pump(&mip, &lp_sol.primal, &mut o2, &cfg).expect("run 2");

    assert_eq!(r1.primal, r2.primal);
    assert_eq!(r1.obj, r2.obj);
    assert_eq!(r1.stats, r2.stats);
    assert!(verify_mip_feasible(&mip, &r1.primal, &tol));

    // Tiny LP iteration budget must terminate cleanly without violating limits or returning invalid solutions.
    let mut o3 = SimplexTestOracle::new(mip.clone());
    let tight_cfg = FeasPumpConfig {
        lp_iter_limit: 2,
        total_lp_iter_limit: 4,
        ..FeasPumpConfig::classic()
    };
    if let Some(r3) = feasibility_pump(&mip, &lp_sol.primal, &mut o3, &tight_cfg) {
        assert!(verify_mip_feasible(&mip, &r3.primal, &tol));
    }
}
