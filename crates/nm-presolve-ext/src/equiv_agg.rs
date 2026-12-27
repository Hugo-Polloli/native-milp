//! Binary equivalence aggregation (`x_k = x_j` and `x_k = 1 - x_j`).
//!
//! Resolves equivalence chains and parity cycles using a signed Union-Find (parity DSU),
//! intersects variable bounds across each equivalence class, substitutes eliminated binary
//! variables out of the constraint matrix and objective (combining duplicate entries safely
//! and folding constant shifts directly into `obj_offset`), and records exact
//! `UndoOp::DoubletonEq` operations so postsolve restores every eliminated variable bit-exact.

use nm_core::{
    CoreError, CscMatrix, LpProblem, MipProblem, RowSense, Tolerances, Triplet, UndoOp, UndoStack,
    VarType, ZERO_TOL,
};
use nm_probing::BinaryEquivalence;

/// Configuration for binary equivalence aggregation.
#[derive(Debug, Clone)]
pub struct EquivAggConfig {
    /// Numerical tolerances used for feasibility and binary integrality checks.
    pub tol: Tolerances,
    /// Relative cancellation threshold when two terms in the same row sum near zero.
    pub cancel_rel_tol: f64,
    /// Absolute cancellation threshold when two terms in the same row sum near zero.
    pub cancel_abs_tol: f64,
}

impl Default for EquivAggConfig {
    fn default() -> Self {
        Self {
            tol: Tolerances::default(),
            cancel_rel_tol: 1e-12,
            cancel_abs_tol: 1e-12,
        }
    }
}

/// Statistics collected by a binary equivalence aggregation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EquivAggStats {
    pub infeasible: bool,
    pub equivalences_input: usize,
    pub vars_aggregated: usize,
    pub bounds_tightened: usize,
    pub empty_rows_removed: usize,
    pub entries_cancelled: usize,
}

/// Output of binary equivalence aggregation.
#[derive(Debug, Clone)]
pub struct EquivAggResult {
    pub infeasible: bool,
    pub reduced: MipProblem,
    pub undo: UndoStack,
    pub stats: EquivAggStats,
}

/// Signed Union-Find (parity DSU) tracking `x_i = x_{parent[i]}` (`parity = false`)
/// or `x_i = 1 - x_{parent[i]}` (`parity = true`).
struct ParityDsu {
    parent: Vec<usize>,
    parity: Vec<bool>,
    degree: Vec<usize>,
}

impl ParityDsu {
    fn new(n: usize, degree: Vec<usize>) -> Self {
        Self {
            parent: (0..n).collect(),
            parity: vec![false; n],
            degree,
        }
    }

    /// Returns `(root, parity_to_root)` with path compression.
    fn find(&mut self, x: usize) -> (usize, bool) {
        if self.parent[x] == x {
            return (x, false);
        }
        let p = self.parent[x];
        let (root, par) = self.find(p);
        self.parent[x] = root;
        self.parity[x] ^= par;
        (root, self.parity[x])
    }

    /// Unites `a` and `b` with relation `x_a = (negated ? 1 - x_b : x_b)`.
    /// Returns `Err(())` if this creates an odd parity cycle (contradiction `x_r = 1 - x_r`).
    fn union(&mut self, a: usize, b: usize, negated: bool) -> Result<(), ()> {
        let (ra, pa) = self.find(a);
        let (rb, pb) = self.find(b);
        let rel = pa ^ pb ^ negated;
        if ra == rb {
            return if rel { Err(()) } else { Ok(()) };
        }
        // Keep the higher-degree column as canonical root (tie-break by smaller index)
        // to minimize row modifications during substitution.
        let keep_ra = self.degree[ra] > self.degree[rb]
            || (self.degree[ra] == self.degree[rb] && ra < rb);
        if keep_ra {
            self.parent[rb] = ra;
            self.parity[rb] = rel;
        } else {
            self.parent[ra] = rb;
            self.parity[ra] = rel;
        }
        Ok(())
    }
}

/// Neumaier compensated addition `sum + comp += val`.
#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let t = *sum + val;
    if sum.abs() >= val.abs() {
        *comp += (*sum - t) + val;
    } else {
        *comp += (val - t) + *sum;
    }
    *sum = t;
}

/// Returns true if column `j` is an integral variable with bounds within `[0, 1]`.
#[inline]
fn is_binary_col(mip: &MipProblem, j: usize, tol: &Tolerances) -> bool {
    if !mip.var_types[j].is_integral() {
        return false;
    }
    let lb = mip.lp.lower[j];
    let ub = mip.lp.upper[j];
    let bound_tol = 0.1 * tol.feas;
    lb.is_finite()
        && ub.is_finite()
        && lb >= -bound_tol
        && ub <= 1.0 + bound_tol
        && lb <= ub + tol.feas
}

/// Applies binary equivalences `x_k = x_j` and `x_k = 1 - x_j` to `mip`, substituting
/// eliminated columns out of the constraint matrix and objective while recording exact
/// `UndoOp::DoubletonEq` operations in `result.undo`.
pub fn aggregate_equivalences(
    mip: &MipProblem,
    equivalences: &[BinaryEquivalence],
    config: &EquivAggConfig,
) -> Result<EquivAggResult, CoreError> {
    mip.validate()?;
    let m = mip.n_rows();
    let n = mip.n_cols();
    let tol = &config.tol;

    let mut stats = EquivAggStats {
        equivalences_input: equivalences.len(),
        ..EquivAggStats::default()
    };

    if equivalences.is_empty() || n == 0 {
        return Ok(EquivAggResult {
            infeasible: false,
            reduced: mip.clone(),
            undo: UndoStack::new(n, m),
            stats,
        });
    }

    let degrees: Vec<usize> = (0..n).map(|j| mip.lp.csc.col(j).0.len()).collect();
    let mut dsu = ParityDsu::new(n, degrees);
    let mut any_valid_eq = false;

    for eq in equivalences {
        let a = eq.col as usize;
        let b = eq.target as usize;
        if a >= n || b >= n {
            continue;
        }
        if !is_binary_col(mip, a, tol) || !is_binary_col(mip, b, tol) {
            continue;
        }
        if a == b {
            if eq.negated {
                stats.infeasible = true;
                return Ok(EquivAggResult {
                    infeasible: true,
                    reduced: mip.clone(),
                    undo: UndoStack::new(n, m),
                    stats,
                });
            }
            continue;
        }
        if dsu.union(a, b, eq.negated).is_err() {
            stats.infeasible = true;
            return Ok(EquivAggResult {
                infeasible: true,
                reduced: mip.clone(),
                undo: UndoStack::new(n, m),
                stats,
            });
        }
        any_valid_eq = true;
    }

    if !any_valid_eq {
        return Ok(EquivAggResult {
            infeasible: false,
            reduced: mip.clone(),
            undo: UndoStack::new(n, m),
            stats,
        });
    }

    // Compress DSU so every column directly points to its canonical root.
    let mut root_of = vec![0usize; n];
    let mut neg_of = vec![false; n];
    let mut class_size = vec![0usize; n];
    for j in 0..n {
        let (r, neg) = dsu.find(j);
        root_of[j] = r;
        neg_of[j] = neg;
        class_size[r] += 1;
    }

    let total_elim: usize = (0..n).filter(|&j| root_of[j] != j).count();
    if total_elim == 0 {
        return Ok(EquivAggResult {
            infeasible: false,
            reduced: mip.clone(),
            undo: UndoStack::new(n, m),
            stats,
        });
    }

    // Intersect bounds across every nontrivial equivalence class using a tight rounding
    // tolerance (`0.1 * tol.feas`) so an integer bound like `5e-7` (violating FEAS_TOL at 0)
    // is never relaxed downward to `0.0`.
    let round_tol = 0.1 * tol.feas;
    let mut lower = mip.lp.lower.clone();
    let mut upper = mip.lp.upper.clone();
    let mut var_types = mip.var_types.clone();

    for j in 0..n {
        let r = root_of[j];
        if class_size[r] < 2 {
            continue;
        }
        let j_lo = (lower[j] - round_tol).ceil().max(0.0);
        let j_hi = (upper[j] + round_tol).floor().min(1.0);
        if j_lo > j_hi {
            stats.infeasible = true;
            return Ok(EquivAggResult {
                infeasible: true,
                reduced: mip.clone(),
                undo: UndoStack::new(n, m),
                stats,
            });
        }
        let (imp_lo, imp_hi) = if neg_of[j] {
            (1.0 - j_hi, 1.0 - j_lo)
        } else {
            (j_lo, j_hi)
        };
        let old_lo = lower[r];
        let old_hi = upper[r];
        let new_lo = old_lo.max(imp_lo).max(0.0);
        let new_hi = old_hi.min(imp_hi).min(1.0);
        if new_lo > new_hi + tol.feas {
            stats.infeasible = true;
            return Ok(EquivAggResult {
                infeasible: true,
                reduced: mip.clone(),
                undo: UndoStack::new(n, m),
                stats,
            });
        }
        let clamped_lo = (new_lo - round_tol).ceil().max(0.0);
        let clamped_hi = (new_hi + round_tol).floor().min(1.0);
        if clamped_lo > clamped_hi {
            stats.infeasible = true;
            return Ok(EquivAggResult {
                infeasible: true,
                reduced: mip.clone(),
                undo: UndoStack::new(n, m),
                stats,
            });
        }
        if clamped_lo > old_lo + tol.feas || clamped_hi < old_hi - tol.feas {
            stats.bounds_tightened += 1;
        }
        lower[r] = clamped_lo;
        upper[r] = clamped_hi;
        var_types[r] = VarType::Binary;
    }

    // Build surviving column compaction map and update objective + undo stack.
    let mut col_map: Vec<Option<u32>> = vec![None; n];
    let mut new_obj = Vec::with_capacity(n - total_elim);
    let mut new_lower = Vec::with_capacity(n - total_elim);
    let mut new_upper = Vec::with_capacity(n - total_elim);
    let mut new_var_types = Vec::with_capacity(n - total_elim);
    let has_col_names = !mip.lp.col_names.is_empty();
    let mut new_col_names = if has_col_names {
        Vec::with_capacity(n - total_elim)
    } else {
        Vec::new()
    };

    for j in 0..n {
        if root_of[j] == j {
            let new_j = new_obj.len() as u32;
            col_map[j] = Some(new_j);
            new_obj.push(mip.lp.obj[j]);
            new_lower.push(lower[j]);
            new_upper.push(upper[j]);
            new_var_types.push(var_types[j]);
            if has_col_names {
                new_col_names.push(mip.lp.col_names[j].clone());
            }
        }
    }

    let mut undo = UndoStack::new(n, m);
    let mut new_obj_comp = vec![0.0f64; new_obj.len()];
    let mut obj_offset = mip.lp.obj_offset;
    let mut obj_offset_comp = 0.0f64;
    for j in 0..n {
        let r = root_of[j];
        if r == j {
            continue;
        }
        let neg = neg_of[j];
        let scale = if neg { -1.0 } else { 1.0 };
        let shift = if neg { 1.0 } else { 0.0 };
        let new_r = col_map[r].expect("root column must survive") as usize;
        neumaier_add(&mut new_obj[new_r], &mut new_obj_comp[new_r], scale * mip.lp.obj[j]);
        if neg {
            neumaier_add(&mut obj_offset, &mut obj_offset_comp, mip.lp.obj[j]);
        }
        undo.push(UndoOp::DoubletonEq {
            col_elim: j as u32,
            col_keep: r as u32,
            scale,
            shift,
        });
        stats.vars_aggregated += 1;
    }
    for (o, c) in new_obj.iter_mut().zip(new_obj_comp.iter()) {
        *o += *c;
    }
    obj_offset += obj_offset_comp;

    // Substitute into all constraint rows, combining duplicate entries safely.
    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    let n_new_cols = new_obj.len();
    // Neumaier compensated accumulation prevents catastrophic cancellation (e.g. 1e16 + 1 - 1e16).
    let mut accum_val = vec![0.0f64; n_new_cols];
    let mut accum_comp = vec![0.0f64; n_new_cols];
    let mut accum_abs = vec![0.0f64; n_new_cols];
    let mut accum_count = vec![0u32; n_new_cols];
    let mut accum_stamp = vec![0u32; n_new_cols];
    let mut touched: Vec<u32> = Vec::with_capacity(64);
    let mut stamp = 0u32;

    let mut row_map: Vec<Option<u32>> = vec![None; m];
    let mut new_row_sense = Vec::with_capacity(m);
    let mut new_rhs = Vec::with_capacity(m);
    let mut new_range_val = Vec::with_capacity(m);
    let has_row_names = !mip.lp.row_names.is_empty();
    let mut new_row_names = if has_row_names {
        Vec::with_capacity(m)
    } else {
        Vec::new()
    };
    let mut triplets: Vec<Triplet> = Vec::with_capacity(mip.nnz());

    for r in 0..m {
        let (cols, vals) = csr.row(r);
        let (orig_lo, orig_hi) = mip.lp.row_bounds(r);
        let mut rhs_shift_sum = 0.0f64;
        let mut rhs_shift_comp = 0.0f64;

        stamp += 1;
        touched.clear();

        for (&col_u32, &val) in cols.iter().zip(vals.iter()) {
            if val == 0.0 {
                continue;
            }
            let c = col_u32 as usize;
            let root = root_of[c];
            let neg = neg_of[c];
            let new_c = col_map[root].expect("root column must survive");
            let new_cu = new_c as usize;

            let coeff = if neg {
                // val * (1 - x_root) = val - val * x_root
                neumaier_add(&mut rhs_shift_sum, &mut rhs_shift_comp, val);
                -val
            } else {
                val
            };

            if accum_stamp[new_cu] != stamp {
                accum_stamp[new_cu] = stamp;
                accum_val[new_cu] = coeff;
                accum_comp[new_cu] = 0.0;
                accum_abs[new_cu] = coeff.abs();
                accum_count[new_cu] = 1;
                touched.push(new_c);
            } else {
                neumaier_add(&mut accum_val[new_cu], &mut accum_comp[new_cu], coeff);
                accum_abs[new_cu] += coeff.abs();
                accum_count[new_cu] += 1;
            }
        }

        let rhs_shift = rhs_shift_sum + rhs_shift_comp;
        let row_lo = if orig_lo.is_finite() {
            orig_lo - rhs_shift
        } else {
            f64::NEG_INFINITY
        };
        let row_hi = if orig_hi.is_finite() {
            orig_hi - rhs_shift
        } else {
            f64::INFINITY
        };

        touched.sort_unstable();

        // Filter out cancelled entries while preserving any untouched nonzero coefficient.
        let mut row_nnz = 0usize;
        let new_r_idx = new_row_sense.len() as u32;
        let triplets_before = triplets.len();
        for &new_c in &touched {
            let cu = new_c as usize;
            let v = accum_val[cu] + accum_comp[cu];
            let count = accum_count[cu];
            let is_cancelled = if count > 1 {
                v == 0.0
                    || (v.abs() <= config.cancel_abs_tol
                        && v.abs() <= config.cancel_rel_tol * accum_abs[cu].max(1.0))
            } else {
                v == 0.0
            };
            if is_cancelled {
                if count > 1 {
                    stats.entries_cancelled += 1;
                }
                continue;
            }
            triplets.push(Triplet::new(new_r_idx, new_c, v));
            row_nnz += 1;
        }

        if row_nnz == 0 {
            triplets.truncate(triplets_before);
            if (row_lo.is_finite() && row_lo > tol.feas)
                || (row_hi.is_finite() && row_hi < -tol.feas)
            {
                stats.infeasible = true;
                return Ok(EquivAggResult {
                    infeasible: true,
                    reduced: mip.clone(),
                    undo: UndoStack::new(n, m),
                    stats,
                });
            }
            stats.empty_rows_removed += 1;
            continue;
        }

        if row_lo.is_finite() && row_hi.is_finite() && row_lo > row_hi + tol.feas {
            stats.infeasible = true;
            return Ok(EquivAggResult {
                infeasible: true,
                reduced: mip.clone(),
                undo: UndoStack::new(n, m),
                stats,
            });
        }

        let (sense, rhs, range) = bounds_to_row_sense(row_lo, row_hi);
        row_map[r] = Some(new_r_idx);
        new_row_sense.push(sense);
        new_rhs.push(rhs);
        new_range_val.push(range);
        if has_row_names {
            new_row_names.push(mip.lp.row_names[r].clone());
        }
    }

    let n_new_rows = new_row_sense.len();
    let csc = CscMatrix::from_triplets(n_new_rows, n_new_cols, &triplets)?;
    let lp = LpProblem {
        name: mip.lp.name.clone(),
        sense: mip.lp.sense,
        obj_offset,
        obj: new_obj,
        lower: new_lower,
        upper: new_upper,
        row_sense: new_row_sense,
        rhs: new_rhs,
        range_val: new_range_val,
        csc,
        csr: None,
        col_names: new_col_names,
        row_names: new_row_names,
    };
    let reduced = MipProblem::new(lp, new_var_types)?;
    undo.set_maps(col_map, row_map)?;

    Ok(EquivAggResult {
        infeasible: false,
        reduced,
        undo,
        stats,
    })
}

#[inline]
pub(crate) fn bounds_to_row_sense(lo: f64, hi: f64) -> (RowSense, f64, f64) {
    match (lo.is_finite(), hi.is_finite()) {
        (true, true) => {
            if (hi - lo).abs() <= ZERO_TOL {
                (RowSense::Eq, 0.5 * (lo + hi), 0.0)
            } else if lo > hi {
                (RowSense::Eq, 0.5 * (lo + hi), 0.0)
            } else {
                (RowSense::Range, lo, hi - lo)
            }
        }
        (false, true) => (RowSense::Le, hi, 0.0),
        (true, false) => (RowSense::Ge, lo, 0.0),
        (false, false) => (RowSense::Le, 0.0, 0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{PresolvePostsolve, Sense};
    use nm_presolve::verify_mip_feasible;

    fn build_mip(
        n_rows: usize,
        n_cols: usize,
        obj: Vec<f64>,
        obj_offset: f64,
        lower: Vec<f64>,
        upper: Vec<f64>,
        var_types: Vec<VarType>,
        row_sense: Vec<RowSense>,
        rhs: Vec<f64>,
        triplets: &[Triplet],
    ) -> MipProblem {
        let lp = LpProblem {
            name: "equiv_test".into(),
            sense: Sense::Min,
            obj_offset,
            obj,
            lower,
            upper,
            row_sense,
            rhs,
            range_val: vec![0.0; n_rows],
            csc: CscMatrix::from_triplets(n_rows, n_cols, triplets).unwrap(),
            csr: None,
            col_names: (0..n_cols).map(|j| format!("x{j}")).collect(),
            row_names: (0..n_rows).map(|i| format!("r{i}")).collect(),
        };
        MipProblem::new(lp, var_types).unwrap()
    }

    #[test]
    fn aggregates_chain_with_negations_and_combines_duplicates() {
        // min 5*x0 + 7*x1 - 3*x2 + 2*x3 + 10
        // r0: 2*x0 + 3*x1 + 4*x2 + x3 <= 6
        // r1: x0 - x1 + x2 <= 2
        // Equivalences: x1 = 1 - x0, x2 = x1 (= 1 - x0)
        // Substituting x1 = 1 - x0, x2 = 1 - x0:
        // obj = 5*x0 + 7*(1 - x0) - 3*(1 - x0) + 2*x3 + 10 = 1*x0 + 2*x3 + 14
        // r0: 2*x0 + 3*(1-x0) + 4*(1-x0) + x3 <= 6 <=> -5*x0 + x3 <= -1
        // r1: x0 - (1-x0) + (1-x0) <= 2 <=> x0 <= 2
        let mip = build_mip(
            2,
            4,
            vec![5.0, 7.0, -3.0, 2.0],
            10.0,
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 5.0],
            vec![VarType::Binary, VarType::Binary, VarType::Binary, VarType::Integer],
            vec![RowSense::Le, RowSense::Le],
            vec![6.0, 2.0],
            &[
                Triplet::new(0, 0, 2.0),
                Triplet::new(0, 1, 3.0),
                Triplet::new(0, 2, 4.0),
                Triplet::new(0, 3, 1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, -1.0),
                Triplet::new(1, 2, 1.0),
            ],
        );

        let eqs = vec![
            BinaryEquivalence {
                col: 1,
                target: 0,
                negated: true,
            },
            BinaryEquivalence {
                col: 2,
                target: 1,
                negated: false,
            },
        ];

        let res = aggregate_equivalences(&mip, &eqs, &EquivAggConfig::default()).unwrap();
        assert!(!res.infeasible);
        assert_eq!(res.stats.vars_aggregated, 2);
        assert_eq!(res.reduced.n_cols(), 2);

        // Test exact postsolve on feasible reduced points.
        let tol = Tolerances::default();
        for &(x0, x3) in &[(1.0, 0.0), (1.0, 4.0)] {
            let x_red = vec![x0, x3];
            let red_feas = verify_mip_feasible(&res.reduced, &x_red, &tol).unwrap();
            let x_orig = res.undo.uncrush_primal(&x_red).unwrap();
            assert_eq!(x_orig, vec![x0, 1.0 - x0, 1.0 - x0, x3]);
            let orig_feas = verify_mip_feasible(&mip, &x_orig, &tol).unwrap();
            assert!((red_feas.obj - orig_feas.obj).abs() < 1e-12);
        }
    }

    #[test]
    fn detects_odd_parity_cycle_infeasibility() {
        let mip = build_mip(
            0,
            3,
            vec![1.0, 1.0, 1.0],
            0.0,
            vec![0.0; 3],
            vec![1.0; 3],
            vec![VarType::Binary; 3],
            vec![],
            vec![],
            &[],
        );
        // x0 = x1, x1 = x2, x2 = 1 - x0 -> contradiction!
        let eqs = vec![
            BinaryEquivalence { col: 1, target: 0, negated: false },
            BinaryEquivalence { col: 2, target: 1, negated: false },
            BinaryEquivalence { col: 0, target: 2, negated: true },
        ];
        let res = aggregate_equivalences(&mip, &eqs, &EquivAggConfig::default()).unwrap();
        assert!(res.infeasible);
    }

    #[test]
    fn detects_conflicting_fixed_bounds_in_class() {
        let mip = build_mip(
            0,
            2,
            vec![1.0, 1.0],
            0.0,
            vec![1.0, 0.0],
            vec![1.0, 0.0],
            vec![VarType::Binary; 2],
            vec![],
            vec![],
            &[],
        );
        // x0 == 1, x1 == 0, equivalence x1 == x0 -> infeasible!
        let eqs = vec![BinaryEquivalence {
            col: 1,
            target: 0,
            negated: false,
        }];
        let res = aggregate_equivalences(&mip, &eqs, &EquivAggConfig::default()).unwrap();
        assert!(res.infeasible);
    }
}
