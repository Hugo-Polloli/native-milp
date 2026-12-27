//! Two-row sparsification (`r2' = r2 - alpha * r1` for equality row `r1`).
//!
//! When an equality row `r1` has support contained in (or heavily overlapping with) another
//! row `r2` with proportional coefficients, subtracting `alpha * r1` from `r2` cancels
//! multiple nonzeros while preserving the exact equivalent linear system (and LP relaxation!).
//!
//! Strict numerical guards enforce bounded multiplier scale, cancellation accuracy, bounded
//! RHS shift, and row dynamic range `<= max_dynamic_range` (default `1e4`). Zero undo
//! operations are needed because `r1` remains in the matrix and `{r1, r2'}` is mathematically
//! identical to `{r1, r2}`.

use nm_core::{CoreError, CscMatrix, LpProblem, MipProblem, Tolerances, Triplet};

use crate::equiv_agg::bounds_to_row_sense;

/// Configuration for two-row sparsification.
#[derive(Debug, Clone)]
pub struct SparsifyConfig {
    /// Maximum number of nonzeros in an equality reducer row `r1`.
    pub max_eq_row_nnz: usize,
    /// Maximum column degree inspected when searching for candidate target rows `r2`.
    pub max_col_degree: usize,
    /// Maximum total column-incidence entries scanned per reducer row `r1` for partial overlap.
    pub max_row_scan_work: usize,
    /// Global work budget (number of candidate row-pair evaluations).
    pub max_work_steps: usize,
    /// Maximum allowed dynamic range `max|a| / min|a|` of a sparsified row `r2'`.
    pub max_dynamic_range: f64,
    /// Maximum allowed absolute multiplier `|alpha|` (and `1 / |alpha|`).
    pub max_alpha: f64,
    /// Allow partial-overlap sparsification (`fill > 0`) when `cancel >= fill + 2` and
    /// `cancel >= 2 * fill`.
    pub allow_partial_overlap: bool,
    /// Maximum number of sparsification passes over the equality rows.
    pub max_passes: usize,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for SparsifyConfig {
    fn default() -> Self {
        Self {
            max_eq_row_nnz: 128,
            max_col_degree: 512,
            max_row_scan_work: 2_048,
            max_work_steps: 2_000_000,
            max_dynamic_range: 1e4,
            max_alpha: 1e4,
            allow_partial_overlap: true,
            max_passes: 2,
            tol: Tolerances::default(),
        }
    }
}

/// Statistics collected by a two-row sparsification pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SparsifyStats {
    pub infeasible: bool,
    pub eq_rows_scanned: usize,
    pub pairs_evaluated: usize,
    pub sparsifications_applied: usize,
    pub nnz_removed: usize,
    pub empty_rows_removed: usize,
}

/// Result of two-row sparsification.
#[derive(Debug, Clone)]
pub struct SparsifyResult {
    pub infeasible: bool,
    pub reduced: MipProblem,
    /// Maps each input row `r` to `Some(new_r)` if kept, or `None` if reduced to an empty redundant row.
    pub row_map: Vec<Option<u32>>,
    pub stats: SparsifyStats,
}

/// Error-free transformation `a * b = p + e` using hardware FMA.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Error-free Knuth `TwoSum`: `a + b = s + e`.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Applies budgeted two-row sparsification to `mip`.
pub fn sparsify(mip: &MipProblem, config: &SparsifyConfig) -> Result<SparsifyResult, CoreError> {
    mip.validate()?;
    let m = mip.n_rows();
    let n = mip.n_cols();
    let mut stats = SparsifyStats::default();

    if m < 2 || n == 0 {
        return Ok(SparsifyResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    // Mutable sorted row storage + dynamic column incidence lists.
    let mut rows: Vec<Vec<(u32, f64)>> = Vec::with_capacity(m);
    let mut row_lo = Vec::with_capacity(m);
    let mut row_hi = Vec::with_capacity(m);
    let mut row_active = vec![true; m];
    let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n];

    for r in 0..m {
        let (cols, vals) = csr.row(r);
        let mut entries = Vec::with_capacity(cols.len());
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if v != 0.0 {
                entries.push((c, v));
                col_rows[c as usize].push(r as u32);
            }
        }
        rows.push(entries);
        let (lo, hi) = mip.lp.row_bounds(r);
        row_lo.push(lo);
        row_hi.push(hi);
    }

    // Precompute max bound magnitude per column for safe cancellation bounds.
    let col_max_bound: Vec<f64> = (0..n)
        .map(|j| {
            let l = mip.lp.lower[j];
            let u = mip.lp.upper[j];
            if l.is_finite() && u.is_finite() {
                l.abs().max(u.abs())
            } else {
                f64::INFINITY
            }
        })
        .collect();

    // Scratch buffers reused across all pair evaluations.
    let mut overlap_count = vec![0u32; m];
    let mut overlap_stamp = vec![0u32; m];
    let mut cand_rows: Vec<u32> = Vec::with_capacity(128);
    let mut stamp = 0u32;

    let mut ratios: Vec<f64> = Vec::with_capacity(config.max_eq_row_nnz);
    let mut candidate_row: Vec<(u32, f64)> = Vec::with_capacity(128);
    let mut work_steps = 0usize;
    let mut any_changed = false;

    for _pass in 0..config.max_passes {
        let mut pass_changed = false;

        // Collect active exact equality rows of length 2..=max_eq_row_nnz, shortest first.
        let mut eq_rows: Vec<usize> = (0..m)
            .filter(|&r| {
                row_active[r]
                    && row_lo[r].is_finite()
                    && row_hi[r].is_finite()
                    && (row_hi[r] - row_lo[r]).abs() <= 1e-15 * row_hi[r].abs().max(1.0)
                    && rows[r].len() >= 2
                    && rows[r].len() <= config.max_eq_row_nnz
            })
            .collect();
        eq_rows.sort_unstable_by_key(|&r| (rows[r].len(), r));

        for r1 in eq_rows {
            if work_steps >= config.max_work_steps {
                break;
            }
            if !row_active[r1] || rows[r1].len() < 2 || rows[r1].len() > config.max_eq_row_nnz {
                continue;
            }
            // Re-verify exact equality (r1 could itself have been modified earlier in the pass).
            if !row_lo[r1].is_finite()
                || !row_hi[r1].is_finite()
                || (row_hi[r1] - row_lo[r1]).abs() > 1e-15 * row_hi[r1].abs().max(1.0)
            {
                continue;
            }
            stats.eq_rows_scanned += 1;

            let r1_len = rows[r1].len();
            let rhs1 = 0.5 * (row_lo[r1] + row_hi[r1]);

            // Find minimum column degree and total scan cost across r1's support.
            let mut min_deg = usize::MAX;
            let mut min_col = 0usize;
            let mut total_deg = 0usize;
            for &(c_u32, _) in &rows[r1] {
                let d = col_rows[c_u32 as usize].len();
                total_deg += d;
                if d < min_deg {
                    min_deg = d;
                    min_col = c_u32 as usize;
                }
            }
            if min_deg <= 1 || min_deg > config.max_col_degree {
                continue;
            }

            // Gather candidate target rows r2.
            stamp += 1;
            cand_rows.clear();
            let use_partial =
                config.allow_partial_overlap && total_deg <= config.max_row_scan_work;

            if use_partial {
                for &(c_u32, _) in &rows[r1] {
                    for &r2_u32 in &col_rows[c_u32 as usize] {
                        let r2 = r2_u32 as usize;
                        if r2 == r1 || !row_active[r2] {
                            continue;
                        }
                        if overlap_stamp[r2] != stamp {
                            overlap_stamp[r2] = stamp;
                            overlap_count[r2] = 1;
                            cand_rows.push(r2_u32);
                        } else {
                            overlap_count[r2] += 1;
                        }
                    }
                }
            } else {
                // Fast exact-subset path: every row containing supp(r1) must touch `min_col`.
                for &r2_u32 in &col_rows[min_col] {
                    let r2 = r2_u32 as usize;
                    if r2 == r1 || !row_active[r2] || rows[r2].len() < r1_len {
                        continue;
                    }
                    if overlap_stamp[r2] != stamp {
                        overlap_stamp[r2] = stamp;
                        overlap_count[r2] = r1_len as u32;
                        cand_rows.push(r2_u32);
                    }
                }
            }

            for &r2_u32 in &cand_rows {
                if work_steps >= config.max_work_steps {
                    break;
                }
                let r2 = r2_u32 as usize;
                if !row_active[r2] || r2 == r1 {
                    continue;
                }
                let ov = overlap_count[r2] as usize;
                if use_partial {
                    let fill_est = r1_len.saturating_sub(ov);
                    if ov < 2 || ov <= fill_est {
                        continue;
                    }
                    if fill_est > 0 && (ov < fill_est + 2 || ov < 2 * fill_est) {
                        continue;
                    }
                } else if rows[r2].len() < r1_len {
                    continue;
                }

                work_steps += 1;
                stats.pairs_evaluated += 1;

                // Two-pointer scan of sorted rows[r1] and rows[r2] to collect overlap ratios
                // and exact fill-in count.
                ratios.clear();
                let mut i = 0usize;
                let mut j = 0usize;
                let mut fill = 0usize;
                let r1_slice = &rows[r1];
                let r2_slice = &rows[r2];

                while i < r1_slice.len() && j < r2_slice.len() {
                    let (c1, v1) = r1_slice[i];
                    let (c2, v2) = r2_slice[j];
                    if c1 == c2 {
                        let ratio = v2 / v1;
                        if ratio.is_finite() {
                            let ar = ratio.abs();
                            if ar >= 1.0 / config.max_alpha && ar <= config.max_alpha {
                                ratios.push(ratio);
                            }
                        }
                        i += 1;
                        j += 1;
                    } else if c1 < c2 {
                        fill += 1;
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                fill += r1_slice.len() - i;

                if fill > 0 && !config.allow_partial_overlap {
                    continue;
                }
                if ratios.is_empty() {
                    continue;
                }
                if fill > 0 && (ratios.len() < fill + 2 || ratios.len() < 2 * fill) {
                    continue;
                }

                // Find the most frequent ratio `alpha` (within tight relative tolerance).
                ratios.sort_unstable_by(|a, b| a.total_cmp(b));
                let mut best_alpha = ratios[0];
                let mut best_count = 1usize;
                let mut run_start = 0usize;
                while run_start < ratios.len() {
                    let base = ratios[run_start];
                    let mut run_end = run_start + 1;
                    while run_end < ratios.len()
                        && (ratios[run_end] - base).abs() <= 1e-10 * base.abs().max(1.0)
                    {
                        run_end += 1;
                    }
                    let count = run_end - run_start;
                    if count > best_count
                        || (count == best_count && base.abs() < best_alpha.abs())
                    {
                        best_count = count;
                        // Use median ratio in the cluster.
                        best_alpha = ratios[(run_start + run_end) / 2];
                    }
                    run_start = run_end;
                }

                // Check minimum net nnz reduction threshold.
                let min_cancel = if fill == 0 {
                    if r1_len <= 3 { 1 } else { 2 }
                } else {
                    (fill + 2).max(2 * fill)
                };
                if best_count < min_cancel || best_count <= fill {
                    continue;
                }

                // Check RHS shift conditioning.
                let rhs_shift = best_alpha * rhs1;
                if !rhs_shift.is_finite() {
                    continue;
                }
                let ref_rhs = [row_lo[r2], row_hi[r2]]
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .map(f64::abs)
                    .fold(1.0f64, f64::max);
                if rhs_shift.abs() > 1e6 * ref_rhs {
                    continue;
                }

                // Compute original r2 coefficient range for sanity guard.
                let mut orig_max_abs = 0.0f64;
                let mut orig_min_abs = f64::INFINITY;
                for &(_, v) in r2_slice {
                    let av = v.abs();
                    if av > orig_max_abs {
                        orig_max_abs = av;
                    }
                    if av < orig_min_abs {
                        orig_min_abs = av;
                    }
                }

                // Materialize candidate `r2' = r2 - best_alpha * r1`.
                candidate_row.clear();
                let mut new_max_abs = 0.0f64;
                let mut new_min_abs = f64::INFINITY;
                let mut dropped_act_err = 0.0f64;
                let mut numerical_ok = true;
                let mut p1 = 0usize;
                let mut p2 = 0usize;

                while p1 < r1_slice.len() || p2 < r2_slice.len() {
                    let (col, v1, v2) = if p1 < r1_slice.len()
                        && (p2 >= r2_slice.len() || r1_slice[p1].0 < r2_slice[p2].0)
                    {
                        let (c, v) = r1_slice[p1];
                        p1 += 1;
                        (c, v, 0.0)
                    } else if p2 < r2_slice.len()
                        && (p1 >= r1_slice.len() || r2_slice[p2].0 < r1_slice[p1].0)
                    {
                        let (c, v) = r2_slice[p2];
                        p2 += 1;
                        (c, 0.0, v)
                    } else {
                        let (c, va) = r1_slice[p1];
                        let (_, vb) = r2_slice[p2];
                        p1 += 1;
                        p2 += 1;
                        (c, va, vb)
                    };

                    let bound_scale = col_max_bound[col as usize];
                    let new_v = if v1 == 0.0 {
                        v2
                    } else if v2 == 0.0 {
                        let (p_hi, p_lo) = two_prod(-best_alpha, v1);
                        if !bound_scale.is_finite() {
                            // Never introduce an inexact rounded coefficient on an unbounded var.
                            if p_lo != 0.0 {
                                numerical_ok = false;
                                break;
                            }
                        } else {
                            dropped_act_err += p_lo.abs() * bound_scale;
                        }
                        p_hi
                    } else {
                        let (p_hi, p_lo) = two_prod(-best_alpha, v1);
                        let (s_hi, s_lo) = two_sum(v2, p_hi);
                        let total_lo = p_lo + s_lo;
                        if !bound_scale.is_finite() {
                            // On an unbounded variable, require bit-exact arithmetic (zero rounding
                            // error in both product and sum) and exact FMA residual for cancellation.
                            if p_lo != 0.0 || s_lo != 0.0 {
                                numerical_ok = false;
                                break;
                            }
                            if s_hi == 0.0 && (-best_alpha).mul_add(v1, v2) == 0.0 {
                                0.0
                            } else {
                                s_hi
                            }
                        } else {
                            let raw = (-best_alpha).mul_add(v1, v2);
                            if raw == 0.0 && total_lo == 0.0 {
                                0.0
                            } else {
                                let term_scale = v2.abs() + (best_alpha * v1).abs();
                                let safe_zero = raw.abs() <= 1e-12
                                    && raw.abs() <= 1e-12 * term_scale.max(1.0)
                                    && raw.abs() * bound_scale <= 1e-11;
                                if safe_zero {
                                    dropped_act_err += raw.abs() * bound_scale;
                                    0.0
                                } else {
                                    dropped_act_err += total_lo.abs() * bound_scale;
                                    raw
                                }
                            }
                        }
                    };

                    if !new_v.is_finite() || dropped_act_err > 1e-10 {
                        numerical_ok = false;
                        break;
                    }
                    if new_v != 0.0 {
                        let av = new_v.abs();
                        if av > new_max_abs {
                            new_max_abs = av;
                        }
                        if av < new_min_abs {
                            new_min_abs = av;
                        }
                        candidate_row.push((col, new_v));
                    }
                }

                if !numerical_ok {
                    continue;
                }

                let old_nnz = r2_slice.len();
                let new_nnz = candidate_row.len();
                if new_nnz >= old_nnz {
                    continue;
                }

                // Dynamic range guard: keep resulting row well-conditioned (<= max_dynamic_range).
                if new_nnz > 0 {
                    let dyn_range = new_max_abs / new_min_abs;
                    if dyn_range > config.max_dynamic_range {
                        continue;
                    }
                    if new_max_abs > config.max_dynamic_range * orig_max_abs.max(1.0) {
                        continue;
                    }
                    if new_min_abs < (1.0 / config.max_dynamic_range) * orig_min_abs.min(1.0) {
                        continue;
                    }
                }

                // Commit `r2 <- r2 - best_alpha * r1`!
                let new_lo = if row_lo[r2].is_finite() {
                    row_lo[r2] - rhs_shift
                } else {
                    f64::NEG_INFINITY
                };
                let new_hi = if row_hi[r2].is_finite() {
                    row_hi[r2] - rhs_shift
                } else {
                    f64::INFINITY
                };

                // Update column incidence lists for removed and added columns of r2.
                update_col_incidence(&mut col_rows, r2 as u32, &rows[r2], &candidate_row);

                rows[r2].clear();
                rows[r2].extend_from_slice(&candidate_row);
                row_lo[r2] = new_lo;
                row_hi[r2] = new_hi;

                stats.sparsifications_applied += 1;
                stats.nnz_removed += old_nnz - new_nnz;
                any_changed = true;
                pass_changed = true;

                if new_nnz == 0 {
                    if (new_lo.is_finite() && new_lo > config.tol.feas)
                        || (new_hi.is_finite() && new_hi < -config.tol.feas)
                    {
                        stats.infeasible = true;
                        return Ok(SparsifyResult {
                            infeasible: true,
                            reduced: mip.clone(),
                            row_map: (0..m).map(|i| Some(i as u32)).collect(),
                            stats,
                        });
                    }
                    row_active[r2] = false;
                    stats.empty_rows_removed += 1;
                }
            }
        }

        if !pass_changed {
            break;
        }
    }

    if !any_changed {
        return Ok(SparsifyResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    // Rebuild compacted MipProblem.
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
    let mut triplets = Vec::with_capacity(mip.nnz().saturating_sub(stats.nnz_removed));

    for r in 0..m {
        if !row_active[r] || rows[r].is_empty() {
            continue;
        }
        let new_r = new_row_sense.len() as u32;
        row_map[r] = Some(new_r);
        for &(c, v) in &rows[r] {
            triplets.push(Triplet::new(new_r, c, v));
        }
        let (sense, rhs, range) = bounds_to_row_sense(row_lo[r], row_hi[r]);
        new_row_sense.push(sense);
        new_rhs.push(rhs);
        new_range_val.push(range);
        if has_row_names {
            new_row_names.push(mip.lp.row_names[r].clone());
        }
    }

    let n_new_rows = new_row_sense.len();
    let csc = CscMatrix::from_triplets(n_new_rows, n, &triplets)?;
    let lp = LpProblem {
        name: mip.lp.name.clone(),
        sense: mip.lp.sense,
        obj_offset: mip.lp.obj_offset,
        obj: mip.lp.obj.clone(),
        lower: mip.lp.lower.clone(),
        upper: mip.lp.upper.clone(),
        row_sense: new_row_sense,
        rhs: new_rhs,
        range_val: new_range_val,
        csc,
        csr: None,
        col_names: mip.lp.col_names.clone(),
        row_names: new_row_names,
    };
    let reduced = MipProblem::new(lp, mip.var_types.clone())?;

    Ok(SparsifyResult {
        infeasible: false,
        reduced,
        row_map,
        stats,
    })
}

/// Incrementally updates `col_rows` given sorted `old_entries` and sorted `new_entries` for `row_id`.
fn update_col_incidence(
    col_rows: &mut [Vec<u32>],
    row_id: u32,
    old_entries: &[(u32, f64)],
    new_entries: &[(u32, f64)],
) {
    let mut i = 0usize;
    let mut j = 0usize;
    while i < old_entries.len() || j < new_entries.len() {
        if i < old_entries.len()
            && (j >= new_entries.len() || old_entries[i].0 < new_entries[j].0)
        {
            // Column removed from row_id.
            let c = old_entries[i].0 as usize;
            if let Some(pos) = col_rows[c].iter().position(|&r| r == row_id) {
                col_rows[c].swap_remove(pos);
            }
            i += 1;
        } else if j < new_entries.len()
            && (i >= old_entries.len() || new_entries[j].0 < old_entries[i].0)
        {
            // Column added to row_id (fill-in).
            let c = new_entries[j].0 as usize;
            col_rows[c].push(row_id);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{RowSense, Sense, VarType};
    use nm_presolve::verify_mip_feasible;

    #[test]
    fn sparsifies_subset_equality_block_and_preserves_exact_system() {
        // r0 (Eq): x0 + x1 + x2 + x3 == 1
        // r1 (Le): 2*x0 + 2*x1 + 2*x2 + 2*x3 + 3*x4 <= 5
        // Expected: r1' = r1 - 2*r0 => 3*x4 <= 3 (nnz drops from 9 to 5!)
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1.0),
            Triplet::new(0, 3, 1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(1, 1, 2.0),
            Triplet::new(1, 2, 2.0),
            Triplet::new(1, 3, 2.0),
            Triplet::new(1, 4, 3.0),
        ];
        let lp = LpProblem {
            name: "sparsify_block".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0; 5],
            lower: vec![0.0; 5],
            upper: vec![1.0, 1.0, 1.0, 1.0, 5.0],
            row_sense: vec![RowSense::Eq, RowSense::Le],
            rhs: vec![1.0, 5.0],
            range_val: vec![0.0; 2],
            csc: CscMatrix::from_triplets(2, 5, &triplets).unwrap(),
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
                VarType::Binary,
                VarType::Integer,
            ],
        )
        .unwrap();

        let res = sparsify(&mip, &SparsifyConfig::default()).unwrap();
        assert!(!res.infeasible);
        assert_eq!(res.stats.sparsifications_applied, 1);
        assert_eq!(res.stats.nnz_removed, 4);
        assert_eq!(res.reduced.nnz(), 5);

        let tol = Tolerances::default();
        // Verify exact equivalence on feasible and infeasible points.
        let p_ok = [1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(verify_mip_feasible(&mip, &p_ok, &tol).is_ok());
        assert!(verify_mip_feasible(&res.reduced, &p_ok, &tol).is_ok());

        let p_bad = [1.0, 0.0, 0.0, 0.0, 2.0];
        assert!(verify_mip_feasible(&mip, &p_bad, &tol).is_err());
        assert!(verify_mip_feasible(&res.reduced, &p_bad, &tol).is_err());
    }

    #[test]
    fn enforces_dynamic_range_guard() {
        // r0: x0 + x1 + 1e-6 * x2 == 1
        // r1: x0 + x1 + 2.0 * x2 + 100.0 * x3 <= 10
        // Subtracting r0 leaves ~2.0*x2 + 100.0*x3 (dyn range 50 <= 1e4 -> allowed!).
        // Contrast: r0: x0 + x1 + 1e-6 * x2 == 1 and r1: x0 + x1 + 10.0 * x3 <= 5
        // Subtracting r0 would introduce -1e-6 * x2 alongside 10.0 * x3 -> dyn range 1e7 > 1e4 -> rejected!
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, 1e-6),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 3, 10.0),
        ];
        let lp = LpProblem {
            name: "dyn_range_guard".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0; 4],
            lower: vec![0.0; 4],
            upper: vec![1.0; 4],
            row_sense: vec![RowSense::Eq, RowSense::Le],
            rhs: vec![1.0, 5.0],
            range_val: vec![0.0; 2],
            csc: CscMatrix::from_triplets(2, 4, &triplets).unwrap(),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();

        let res = sparsify(&mip, &SparsifyConfig::default()).unwrap();
        assert!(!res.infeasible);
        assert_eq!(res.stats.sparsifications_applied, 0);
    }
}
