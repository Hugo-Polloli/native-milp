//! Deterministic small-MIP Branch-and-Bound test oracle with exact two-phase simplex LP solver.
//!
//! Used exclusively in `#[cfg(test)]` to prove that every LNS heuristic builds valid sub-MIPs,
//! obeys cutoffs/distance constraints/node limits, unmaps solutions back to original indices
//! accurately, and improves suboptimal incumbents.

use nm_core::{LpProblem, MipProblem, MipSolution, MipStatus, RowSense, Sense, Tolerances};

use crate::{is_better, verify_mip_feasible, SubMipLimits, SubMipOracle};

#[derive(Debug, Clone)]
pub(crate) struct LpSolveOut {
    pub feasible: bool,
    pub unbounded: bool,
    pub obj: f64,
    pub primal: Vec<f64>,
    pub iters: u64,
}

/// Solves a small dense LP relaxation via exact two-phase tableau simplex with Bland's anti-cycling.
pub fn solve_small_lp(lp: &LpProblem, lower: &[f64], upper: &[f64], tol: &Tolerances) -> LpSolveOut {
    let n_orig = lp.n_cols();
    let m_orig = lp.n_rows();

    // Quick bound sanity check.
    for j in 0..n_orig {
        if lower[j] > upper[j] + tol.feas {
            return LpSolveOut {
                feasible: false,
                unbounded: false,
                obj: f64::NAN,
                primal: Vec::new(),
                iters: 0,
            };
        }
    }

    // Variable mapping into non-negative variables y >= 0:
    // Each original x_j is represented as:
    // - ShiftedLo { col, lo } -> x_j = lo + y_col (with optional upper bound row y_col <= hi - lo)
    // - ShiftedHi { col, hi } -> x_j = hi - y_col
    // - Free { pos, neg }     -> x_j = y_pos - y_neg
    // - Fixed { val }         -> x_j = val
    enum VarMap {
        Fixed(f64),
        ShiftedLo { col: usize, lo: f64 },
        ShiftedHi { col: usize, hi: f64 },
        Free { pos: usize, neg: usize },
    }

    let sign = lp.sense.sign(); // +1 for Min, -1 for Max (we always minimize sign * obj^T x)
    let mut var_maps = Vec::with_capacity(n_orig);
    let mut y_cost: Vec<f64> = Vec::new();
    let mut extra_ub_rows: Vec<(usize, f64)> = Vec::new();
    let mut const_obj_shift = 0.0_f64;

    for j in 0..n_orig {
        let lo = lower[j];
        let hi = upper[j];
        let cj = sign * lp.obj[j];
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= tol.feas {
            let v = 0.5 * (lo + hi);
            const_obj_shift += cj * v;
            var_maps.push(VarMap::Fixed(v));
        } else if lo.is_finite() {
            let col = y_cost.len();
            y_cost.push(cj);
            const_obj_shift += cj * lo;
            if hi.is_finite() {
                extra_ub_rows.push((col, (hi - lo).max(0.0)));
            }
            var_maps.push(VarMap::ShiftedLo { col, lo });
        } else if hi.is_finite() {
            let col = y_cost.len();
            y_cost.push(-cj);
            const_obj_shift += cj * hi;
            var_maps.push(VarMap::ShiftedHi { col, hi });
        } else {
            let pos = y_cost.len();
            y_cost.push(cj);
            let neg = y_cost.len();
            y_cost.push(-cj);
            var_maps.push(VarMap::Free { pos, neg });
        }
    }

    // Build rows in equality form: A_row * y + slack/surplus = rhs.
    // Represent each row as (Vec<(col, coeff)>, sense_kind: -1 Le, 0 Eq, +1 Ge, rhs).
    let csr = lp.csc.to_csr();
    let mut raw_rows: Vec<(Vec<(usize, f64)>, i8, f64)> = Vec::new();

    for i in 0..m_orig {
        let (cols, vals) = csr.row(i);
        let mut entries: Vec<(usize, f64)> = Vec::new();
        let mut shift = 0.0_f64;
        for (&c_u32, &a) in cols.iter().zip(vals.iter()) {
            let j = c_u32 as usize;
            match var_maps[j] {
                VarMap::Fixed(v) => shift += a * v,
                VarMap::ShiftedLo { col, lo } => {
                    shift += a * lo;
                    entries.push((col, a));
                }
                VarMap::ShiftedHi { col, hi } => {
                    shift += a * hi;
                    entries.push((col, -a));
                }
                VarMap::Free { pos, neg } => {
                    entries.push((pos, a));
                    entries.push((neg, -a));
                }
            }
        }
        let (lo, hi) = lp.row_bounds(i);
        match lp.row_sense[i] {
            RowSense::Le => raw_rows.push((entries, -1, hi - shift)),
            RowSense::Ge => raw_rows.push((entries, 1, lo - shift)),
            RowSense::Eq => raw_rows.push((entries, 0, lo - shift)),
            RowSense::Range => {
                raw_rows.push((entries.clone(), 1, lo - shift));
                raw_rows.push((entries, -1, hi - shift));
            }
        }
    }

    for (col, ub) in extra_ub_rows {
        raw_rows.push((vec![(col, 1.0)], -1, ub));
    }

    // Check any empty rows early.
    let mut active_rows: Vec<(Vec<(usize, f64)>, i8, f64)> = Vec::with_capacity(raw_rows.len());
    for (entries, kind, rhs) in raw_rows {
        if entries.is_empty() {
            let ok = match kind {
                -1 => 0.0 <= rhs + tol.feas,
                1 => 0.0 >= rhs - tol.feas,
                _ => rhs.abs() <= tol.feas,
            };
            if !ok {
                return LpSolveOut {
                    feasible: false,
                    unbounded: false,
                    obj: f64::NAN,
                    primal: Vec::new(),
                    iters: 0,
                };
            }
            continue;
        }
        active_rows.push((entries, kind, rhs));
    }

    let n_struct = y_cost.len();
    let m = active_rows.len();

    if m == 0 {
        // Trivial LP with no constraints: y_k = 0 if cost >= 0, else unbounded.
        for &c in &y_cost {
            if c < -tol.opt {
                return LpSolveOut {
                    feasible: true,
                    unbounded: true,
                    obj: match lp.sense {
                        Sense::Min => f64::NEG_INFINITY,
                        Sense::Max => f64::INFINITY,
                    },
                    primal: Vec::new(),
                    iters: 0,
                };
            }
        }
        let mut x = vec![0.0; n_orig];
        for (j, vm) in var_maps.iter().enumerate() {
            x[j] = match *vm {
                VarMap::Fixed(v) => v,
                VarMap::ShiftedLo { lo, .. } => lo,
                VarMap::ShiftedHi { hi, .. } => hi,
                VarMap::Free { .. } => 0.0,
            };
        }
        let obj = lp.eval_obj(&x);
        return LpSolveOut {
            feasible: true,
            unbounded: false,
            obj,
            primal: x,
            iters: 0,
        };
    }

    // Add slack/surplus columns and artificial columns to form initial identity basis.
    let mut n_cols_tot = n_struct;
    let mut row_slack_col: Vec<Option<(usize, f64)>> = vec![None; m];
    for (i, (_, kind, _)) in active_rows.iter().enumerate() {
        if *kind == -1 {
            row_slack_col[i] = Some((n_cols_tot, 1.0));
            n_cols_tot += 1;
        } else if *kind == 1 {
            row_slack_col[i] = Some((n_cols_tot, -1.0));
            n_cols_tot += 1;
        }
    }
    let n_non_art = n_cols_tot;

    // Normalize rows so rhs >= 0 and determine which rows need artificial variables.
    let mut basis = vec![0usize; m];
    let mut art_cols: Vec<usize> = Vec::new();
    let mut row_needs_art = vec![false; m];

    for (i, (entries, _, rhs)) in active_rows.iter_mut().enumerate() {
        let mut flip = false;
        if *rhs < 0.0 {
            *rhs = -*rhs;
            flip = true;
        }
        if flip {
            for (_, a) in entries.iter_mut() {
                *a = -*a;
            }
            if let Some((_, ref mut s_sign)) = row_slack_col[i] {
                *s_sign = -*s_sign;
            }
        }
        // If row has a +1 slack column, use it directly in basis; otherwise add artificial.
        if let Some((sc, s_sign)) = row_slack_col[i] {
            if s_sign > 0.0 {
                basis[i] = sc;
                continue;
            }
        }
        let art_c = n_cols_tot;
        n_cols_tot += 1;
        art_cols.push(art_c);
        row_needs_art[i] = true;
        basis[i] = art_c;
    }

    // Dense tableau: (m + 1) rows x (n_cols_tot + 1) columns.
    // Row `m` holds reduced costs (minimization: pivot when entry < -tol.opt; RHS holds -obj).
    let width = n_cols_tot + 1;
    let mut tab = vec![0.0_f64; (m + 1) * width];

    for (i, (entries, _, rhs)) in active_rows.iter().enumerate() {
        let row_off = i * width;
        for &(col, a) in entries {
            tab[row_off + col] += a;
        }
        if let Some((sc, s_sign)) = row_slack_col[i] {
            tab[row_off + sc] += s_sign;
        }
        if row_needs_art[i] {
            tab[row_off + basis[i]] = 1.0;
        }
        tab[row_off + n_cols_tot] = *rhs;
    }

    let mut total_iters = 0u64;

    // Phase I (if any artificial variables exist).
    if !art_cols.is_empty() {
        let mut phase1_cost = vec![0.0; n_cols_tot];
        for &ac in &art_cols {
            phase1_cost[ac] = 1.0;
        }
        set_objective_row(&mut tab, m, width, &basis, &phase1_cost);
        let (unb, iters) = run_simplex_tableau(&mut tab, m, width, n_cols_tot, &mut basis, tol);
        total_iters += iters;
        if unb {
            return LpSolveOut {
                feasible: false,
                unbounded: false,
                obj: f64::NAN,
                primal: Vec::new(),
                iters: total_iters,
            };
        }
        let phase1_obj = -tab[m * width + n_cols_tot];
        if phase1_obj > 1e-6 {
            return LpSolveOut {
                feasible: false,
                unbounded: false,
                obj: f64::NAN,
                primal: Vec::new(),
                iters: total_iters,
            };
        }

        // Pivot any degenerate basic artificials (at 0) out of basis if possible.
        for r in 0..m {
            if basis[r] >= n_non_art {
                let mut enter = None;
                let mut best_abs = 1e-9;
                for c in 0..n_non_art {
                    let v = tab[r * width + c].abs();
                    if v > best_abs {
                        best_abs = v;
                        enter = Some(c);
                    }
                }
                if let Some(c) = enter {
                    pivot(&mut tab, m, width, r, c);
                    basis[r] = c;
                }
            }
        }
    }

    // Phase II: minimize original shifted objective over columns 0..n_non_art.
    let mut phase2_cost = vec![0.0; n_cols_tot];
    for (c, &cost) in y_cost.iter().enumerate() {
        phase2_cost[c] = cost;
    }
    set_objective_row(&mut tab, m, width, &basis, &phase2_cost);
    let (unb, iters) = run_simplex_tableau(&mut tab, m, width, n_non_art, &mut basis, tol);
    total_iters += iters;

    if unb {
        return LpSolveOut {
            feasible: true,
            unbounded: true,
            obj: match lp.sense {
                Sense::Min => f64::NEG_INFINITY,
                Sense::Max => f64::INFINITY,
            },
            primal: Vec::new(),
            iters: total_iters,
        };
    }

    // Extract y solution.
    let mut y = vec![0.0; n_cols_tot];
    for r in 0..m {
        let b = basis[r];
        if b < n_cols_tot {
            y[b] = tab[r * width + n_cols_tot].max(0.0);
        }
    }

    // Reconstruct original x.
    let mut x = vec![0.0; n_orig];
    for (j, vm) in var_maps.iter().enumerate() {
        x[j] = match *vm {
            VarMap::Fixed(v) => v,
            VarMap::ShiftedLo { col, lo } => lo + y[col],
            VarMap::ShiftedHi { col, hi } => hi - y[col],
            VarMap::Free { pos, neg } => y[pos] - y[neg],
        };
    }
    let _ = const_obj_shift;
    let obj = lp.eval_obj(&x);

    LpSolveOut {
        feasible: true,
        unbounded: false,
        obj,
        primal: x,
        iters: total_iters,
    }
}

fn set_objective_row(
    tab: &mut [f64],
    m: usize,
    width: usize,
    basis: &[usize],
    cost: &[f64],
) {
    let n_cols = width - 1;
    let obj_off = m * width;
    for c in 0..n_cols {
        tab[obj_off + c] = cost[c];
    }
    tab[obj_off + n_cols] = 0.0;

    // Eliminate basic variable costs: row_m -= cost[basis[r]] * row_r.
    for r in 0..m {
        let cb = cost[basis[r]];
        if cb != 0.0 {
            let r_off = r * width;
            for c in 0..width {
                tab[obj_off + c] -= cb * tab[r_off + c];
            }
        }
    }
}

fn pivot(tab: &mut [f64], m: usize, width: usize, piv_r: usize, piv_c: usize) {
    let piv_off = piv_r * width;
    let piv_val = tab[piv_off + piv_c];
    let inv = 1.0 / piv_val;
    for c in 0..width {
        tab[piv_off + c] *= inv;
    }
    tab[piv_off + piv_c] = 1.0;

    for r in 0..=m {
        if r == piv_r {
            continue;
        }
        let r_off = r * width;
        let factor = tab[r_off + piv_c];
        if factor.abs() > 1e-15 {
            for c in 0..width {
                tab[r_off + c] -= factor * tab[piv_off + c];
            }
            tab[r_off + piv_c] = 0.0;
        }
    }
}

fn run_simplex_tableau(
    tab: &mut [f64],
    m: usize,
    width: usize,
    active_cols: usize,
    basis: &mut [usize],
    tol: &Tolerances,
) -> (bool, u64) {
    let rhs_col = width - 1;
    let obj_off = m * width;
    let max_iters = 5_000u64;
    let mut iters = 0u64;

    while iters < max_iters {
        // Use Dantzig's rule initially, switching to Bland's rule after 200 pivots to guarantee termination.
        let use_bland = iters >= 200;
        let mut enter = None;
        let mut most_neg = -tol.opt;
        for c in 0..active_cols {
            let rc = tab[obj_off + c];
            if rc < -tol.opt {
                if use_bland {
                    enter = Some(c);
                    break;
                } else if rc < most_neg {
                    most_neg = rc;
                    enter = Some(c);
                }
            }
        }

        let piv_c = match enter {
            Some(c) => c,
            None => return (false, iters),
        };

        // Ratio test with Bland tie-breaking (smallest basic variable index).
        let mut leave = None;
        let mut best_ratio = f64::INFINITY;
        for r in 0..m {
            let a = tab[r * width + piv_c];
            if a > 1e-10 {
                let rhs = tab[r * width + rhs_col].max(0.0);
                let ratio = rhs / a;
                let better = if ratio < best_ratio - 1e-12 {
                    true
                } else if (ratio - best_ratio).abs() <= 1e-12 {
                    match leave {
                        None => true,
                        Some(prev_r) => basis[r] < basis[prev_r],
                    }
                } else {
                    false
                };
                if better {
                    best_ratio = ratio;
                    leave = Some(r);
                }
            }
        }

        let piv_r = match leave {
            Some(r) => r,
            None => return (true, iters), // Unbounded
        };

        pivot(tab, m, width, piv_r, piv_c);
        basis[piv_r] = piv_c;
        iters += 1;
    }

    (false, iters)
}

/// Deterministic small-MIP Branch-and-Bound `SubMipOracle` for testing all LNS heuristics.
#[derive(Debug, Default)]
pub struct SmallBnbOracle {
    pub last_nodes: u64,
    pub last_sub_mip_rows: usize,
    pub last_sub_mip_cols: usize,
    pub total_calls: u64,
}

impl SmallBnbOracle {
    pub fn new() -> Self {
        Self::default()
    }
}

impl SubMipOracle for SmallBnbOracle {
    fn solve_sub_mip(
        &mut self,
        sub_mip: &MipProblem,
        limits: &SubMipLimits,
    ) -> Option<MipSolution> {
        self.total_calls += 1;
        self.last_sub_mip_rows = sub_mip.n_rows();
        self.last_sub_mip_cols = sub_mip.n_cols();
        self.last_nodes = 0;

        let sense = sub_mip.lp.sense;
        let tol = limits.tol;
        let n = sub_mip.n_cols();

        let mut best_primal: Option<Vec<f64>> = None;
        let mut best_obj = match sense {
            Sense::Min => f64::INFINITY,
            Sense::Max => f64::NEG_INFINITY,
        };

        // Effective cutoff bound: we only accept solutions satisfying cutoff_obj (if provided).
        let cutoff = limits.cutoff_obj;

        // Deterministic stack of (lower, upper) nodes (DFS with best-child first).
        let mut stack: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
        stack.push((sub_mip.lp.lower.clone(), sub_mip.lp.upper.clone()));

        let mut nodes = 0u64;
        let mut lp_iters = 0u64;
        let mut hit_node_limit = false;

        while let Some((lo, hi)) = stack.pop() {
            if nodes >= limits.node_limit {
                hit_node_limit = true;
                break;
            }
            nodes += 1;

            let lp_res = solve_small_lp(&sub_mip.lp, &lo, &hi, &tol);
            lp_iters += lp_res.iters;
            if !lp_res.feasible || lp_res.unbounded {
                continue;
            }

            // Prune by cutoff or current best incumbent.
            let prune_by_best = if best_primal.is_some() {
                match sense {
                    Sense::Min => lp_res.obj >= best_obj - tol.feas,
                    Sense::Max => lp_res.obj <= best_obj + tol.feas,
                }
            } else {
                false
            };
            if prune_by_best {
                continue;
            }
            if let Some(c) = cutoff {
                let prune_by_cut = match sense {
                    Sense::Min => lp_res.obj > c + tol.feas,
                    Sense::Max => lp_res.obj < c - tol.feas,
                };
                if prune_by_cut {
                    continue;
                }
            }

            // Find most fractional integral variable.
            let mut branch_col = None;
            let mut best_frac = 0.0_f64;
            for j in 0..n {
                if !sub_mip.var_types[j].is_integral() {
                    continue;
                }
                let v = lp_res.primal[j];
                let frac = (v - v.round()).abs();
                if frac > tol.int && frac > best_frac + 1e-12 {
                    best_frac = frac;
                    branch_col = Some(j);
                }
            }

            match branch_col {
                None => {
                    // Integer-feasible candidate! Round integer vars cleanly and verify.
                    let mut cand = lp_res.primal;
                    for j in 0..n {
                        if sub_mip.var_types[j].is_integral() {
                            cand[j] = cand[j].round();
                        }
                    }
                    if verify_mip_feasible(sub_mip, &cand, &tol) {
                        let obj = sub_mip.lp.eval_obj(&cand);
                        let passes_cutoff = match cutoff {
                            None => true,
                            Some(c) => match sense {
                                Sense::Min => obj <= c + tol.feas,
                                Sense::Max => obj >= c - tol.feas,
                            },
                        };
                        if passes_cutoff && is_better(sense, obj, best_obj, tol.feas) {
                            best_obj = obj;
                            best_primal = Some(cand);
                        }
                    }
                }
                Some(j) => {
                    let v = lp_res.primal[j];
                    let fl = v.floor();
                    let ce = v.ceil();

                    // Push children deterministically.
                    if ce <= hi[j] + tol.feas {
                        let mut lo_r = lo.clone();
                        lo_r[j] = ce.max(lo_r[j]);
                        stack.push((lo_r, hi.clone()));
                    }
                    if fl >= lo[j] - tol.feas {
                        let mut hi_l = hi.clone();
                        hi_l[j] = fl.min(hi_l[j]);
                        stack.push((lo, hi_l));
                    }
                }
            }
        }

        self.last_nodes = nodes;

        if let Some(primal) = best_primal {
            let status = if hit_node_limit {
                MipStatus::Feasible
            } else {
                MipStatus::Optimal
            };
            Some(MipSolution {
                status,
                primal,
                obj: best_obj,
                dual_bound: if hit_node_limit {
                    match sense {
                        Sense::Min => f64::NEG_INFINITY,
                        Sense::Max => f64::INFINITY,
                    }
                } else {
                    best_obj
                },
                gap: if hit_node_limit { f64::INFINITY } else { 0.0 },
                nodes,
                solve_time_s: 0.0,
                lp_iters,
            })
        } else {
            let status = if hit_node_limit {
                MipStatus::NodeLimit
            } else {
                MipStatus::Infeasible
            };
            let mut empty = MipSolution::empty(status, sense);
            empty.nodes = nodes;
            empty.lp_iters = lp_iters;
            Some(empty)
        }
    }

    fn last_nodes_explored(&self) -> Option<u64> {
        Some(self.last_nodes)
    }
}
