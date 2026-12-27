//! Lifted Knapsack Cover Cuts with exact sequential DP up-lifting and down-lifting.
//!
//! Implements conservative mixed-binary knapsack extraction, minimal cover separation
//! (exact quantized DP on small/medium rows + greedy fractional-weight heuristic),
//! cover minimization, and Gu-Nemhauser-Savelsbergh (1998) exact sequential lifting
//! (up-lifting of fractional/zero variables and down-lifting of variables fixed to 1).

use nm_core::{Cut, CutKind, MipProblem, RowSense, ZERO_TOL};

use crate::knapsack::{reduce_row_to_knapsack, ReducedKnapsack};

/// Configuration for Lifted Knapsack Cover Cut separation.
#[derive(Debug, Clone)]
pub struct CoverConfig {
    /// Minimum cut violation `a^T x* - b` required to emit a cut.
    pub min_violation: f64,
    /// Minimum Euclidean efficacy `violation / ||a||_2` required to emit a cut.
    pub min_efficacy: f64,
    /// Skip rows with more than this many nonzeros to bound separation time.
    pub max_row_nnz: usize,
    /// Maximum number of candidate items for exact quantized-cost DP cover separation.
    pub max_dp_items: usize,
    /// Quantization resolution `Q` for `1 - y*_k` in DP cover separation.
    pub dp_cost_scale: usize,
    /// Maximum integer profit sum `sum alpha_j` allowed in the lifting DP table.
    pub max_lifting_val: usize,
    /// Maximum number of cover cuts returned per separation call.
    pub max_cuts: usize,
    /// Whether to attempt Gu-Nemhauser-Savelsbergh down-lifting of variables at `y* = 1`.
    pub enable_down_lifting: bool,
}

impl Default for CoverConfig {
    fn default() -> Self {
        Self {
            min_violation: 1e-4,
            min_efficacy: 1e-4,
            max_row_nnz: 512,
            max_dp_items: 48,
            dp_cost_scale: 200,
            max_lifting_val: 1024,
            max_cuts: 200,
            enable_down_lifting: true,
        }
    }
}

/// Separates globally valid lifted knapsack cover cuts from `mip` at LP solution `x_lp`.
pub fn separate_cover_cuts(mip: &MipProblem, x_lp: &[f64], config: &CoverConfig) -> Vec<Cut> {
    separate_cover_cuts_with_bounds(
        mip,
        x_lp,
        &mip.lp.lower,
        &mip.lp.upper,
        false,
        config,
    )
}

/// Separates lifted knapsack cover cuts using explicit variable bounds `(lower, upper)`.
///
/// Set `is_local = true` when `(lower, upper)` reflect branch-and-bound node bounds
/// tighter than global bounds.
pub fn separate_cover_cuts_with_bounds(
    mip: &MipProblem,
    x_lp: &[f64],
    lower: &[f64],
    upper: &[f64],
    is_local: bool,
    config: &CoverConfig,
) -> Vec<Cut> {
    let n = mip.n_cols();
    assert_eq!(x_lp.len(), n, "x_lp length must match n_cols");
    assert_eq!(lower.len(), n, "lower length must match n_cols");
    assert_eq!(upper.len(), n, "upper length must match n_cols");

    if mip.n_rows() == 0 || mip.is_pure_lp() || config.max_cuts == 0 {
        return Vec::new();
    }

    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    let mut cuts = Vec::new();

    for row in 0..mip.n_rows() {
        if cuts.len() >= config.max_cuts {
            break;
        }
        let (cols, vals) = csr.row(row);
        if cols.len() < 2 || cols.len() > config.max_row_nnz {
            continue;
        }

        let (lhs_bound, rhs_bound) = mip.lp.row_bounds(row);

        // Try `<=` side: a^T x <= rhs_bound
        if rhs_bound.is_finite() {
            if let Some(ks) = reduce_row_to_knapsack(
                cols, vals, 1.0, rhs_bound, mip, lower, upper, x_lp, 2,
            ) {
                if let Some(mut cut) = separate_from_knapsack(&ks, x_lp, config) {
                    cut.is_local = is_local;
                    cuts.push(cut);
                    if cuts.len() >= config.max_cuts {
                        break;
                    }
                }
            }
        }

        // Try `>=` side negated: -a^T x <= -lhs_bound
        if lhs_bound.is_finite() {
            if let Some(ks) = reduce_row_to_knapsack(
                cols, vals, -1.0, -lhs_bound, mip, lower, upper, x_lp, 2,
            ) {
                if let Some(mut cut) = separate_from_knapsack(&ks, x_lp, config) {
                    cut.is_local = is_local;
                    cuts.push(cut);
                }
            }
        }
    }

    cuts
}

/// Conservative downward-rounded weight for DP lower bounds so lifting never over-lifts.
#[inline]
fn safe_weight(w: f64) -> f64 {
    w * (1.0 - 1e-11)
}

/// Attempts both Strategy A (GNS partition with down-lifting) and Strategy B (standard full cover + up-lifting)
/// on a single reduced knapsack and returns the highest-efficacy violated cut.
fn separate_from_knapsack(
    ks: &ReducedKnapsack,
    x_lp: &[f64],
    config: &CoverConfig,
) -> Option<Cut> {
    let m = ks.terms.len();
    if m < 2 {
        return None;
    }

    let safe_w: Vec<f64> = ks.terms.iter().map(|t| safe_weight(t.weight)).collect();
    let safe_cap = ks.capacity + ks.eps;

    // Quick necessary condition: sum of all weights must exceed safe_cap + eps.
    let total_w: f64 = safe_w.iter().sum();
    if total_w <= safe_cap + ks.eps {
        return None;
    }

    let mut best_cut: Option<(f64, Cut)> = None;

    // Strategy A: Gu-Nemhauser-Savelsbergh partition with down-lifting of y*_k == 1 variables.
    if config.enable_down_lifting {
        let mut ones: Vec<usize> = (0..m)
            .filter(|&k| ks.terms[k].y_val >= 1.0 - 1e-6)
            .collect();
        if !ones.is_empty() {
            // Sort by decreasing weight so heavy fixed-at-1 items tighten C_rem first.
            ones.sort_unstable_by(|&a, &b| safe_w[b].total_cmp(&safe_w[a]));

            let frac_sum_w: f64 = (0..m)
                .filter(|&k| ks.terms[k].y_val > 1e-6 && ks.terms[k].y_val < 1.0 - 1e-6)
                .map(|k| safe_w[k])
                .sum();

            let mut fixed_ones = Vec::new();
            let mut sum_fixed_w = 0.0;
            for &idx in &ones {
                let next_cap = safe_cap - (sum_fixed_w + safe_w[idx]);
                if next_cap >= 0.0 {
                    sum_fixed_w += safe_w[idx];
                    fixed_ones.push(idx);
                }
            }

            let c_rem = safe_cap - sum_fixed_w;
            if !fixed_ones.is_empty() && frac_sum_w > c_rem + ks.eps {
                let mut is_fixed = vec![false; m];
                for &idx in &fixed_ones {
                    is_fixed[idx] = true;
                }
                let pool: Vec<usize> = (0..m).filter(|&k| !is_fixed[k]).collect();
                if let Some(cover) = find_minimal_cover(ks, &safe_w, &pool, c_rem, config) {
                    if let Some(cut) =
                        lift_and_build_cut(ks, &safe_w, safe_cap, &cover, &fixed_ones, x_lp, config)
                    {
                        let eff = cut.efficacy(x_lp);
                        best_cut = Some((eff, cut));
                    }
                }
            }
        }
    }

    // Strategy B: Full knapsack cover separation (F = empty) + exact up-lifting.
    let all_indices: Vec<usize> = (0..m).collect();
    if let Some(cover) = find_minimal_cover(ks, &safe_w, &all_indices, safe_cap, config) {
        if let Some(cut) = lift_and_build_cut(ks, &safe_w, safe_cap, &cover, &[], x_lp, config) {
            let eff = cut.efficacy(x_lp);
            let take = match &best_cut {
                Some((best_eff, _)) => eff > *best_eff + 1e-12,
                None => true,
            };
            if take {
                best_cut = Some((eff, cut));
            }
        }
    }

    best_cut.map(|(_, c)| c)
}

/// Finds a minimal cover `K subset candidates` with `sum_{k in K} safe_w[k] > cap + eps`,
/// combining exact quantized DP (for small/medium candidate sets) and greedy `(1 - y*_k) / w_k`
/// sorting, then minimizes the cover to remove any redundant elements.
fn find_minimal_cover(
    ks: &ReducedKnapsack,
    safe_w: &[f64],
    candidates: &[usize],
    cap: f64,
    config: &CoverConfig,
) -> Option<Vec<usize>> {
    let target = cap + ks.eps;

    // 1. Greedy cover sorted by ascending `(1 - y_k) / w_k` (variables at y_k == 1 first,
    //    ordered by decreasing weight).
    let greedy_cover = greedy_cover_separation(ks, safe_w, candidates, target);

    // 2. Exact quantized-cost DP on candidates with `y_val > 1e-6` when size <= max_dp_items.
    let dp_cover = dp_cover_separation(ks, safe_w, candidates, target, config);

    // Pick whichever cover has smaller `sum_{k in K} (1 - y*_k)` after minimization.
    let mut best: Option<(f64, Vec<usize>)> = None;
    for cand in [greedy_cover, dp_cover].into_iter().flatten() {
        if let Some(min_cov) = minimize_cover(ks, safe_w, cand, target) {
            let cost: f64 = min_cov.iter().map(|&k| 1.0 - ks.terms[k].y_val).sum();
            let replace = match &best {
                Some((best_cost, _)) => cost < *best_cost - 1e-12,
                None => true,
            };
            if replace {
                best = Some((cost, min_cov));
            }
        }
    }

    best.map(|(_, cov)| cov)
}

fn greedy_cover_separation(
    ks: &ReducedKnapsack,
    safe_w: &[f64],
    candidates: &[usize],
    target: f64,
) -> Option<Vec<usize>> {
    let mut order: Vec<usize> = candidates.to_vec();
    order.sort_unstable_by(|&a, &b| {
        let ca = (1.0 - ks.terms[a].y_val).max(0.0);
        let cb = (1.0 - ks.terms[b].y_val).max(0.0);
        let ra = ca / safe_w[a];
        let rb = cb / safe_w[b];
        ra.total_cmp(&rb)
            .then_with(|| safe_w[b].total_cmp(&safe_w[a]))
    });

    let mut cover = Vec::new();
    let mut sum_w = 0.0;
    for &idx in &order {
        cover.push(idx);
        sum_w += safe_w[idx];
        if sum_w > target {
            return Some(cover);
        }
    }
    None
}

fn dp_cover_separation(
    ks: &ReducedKnapsack,
    safe_w: &[f64],
    candidates: &[usize],
    target: f64,
    config: &CoverConfig,
) -> Option<Vec<usize>> {
    // Filter to items with y_val > 1e-6 (items at y_val == 0 cost 1.0 each and cannot
    // help an unlifted cover violate < 1.0).
    let active: Vec<usize> = candidates
        .iter()
        .copied()
        .filter(|&k| ks.terms[k].y_val > 1e-6)
        .collect();
    if active.is_empty() || active.len() > config.max_dp_items {
        return None;
    }

    let sum_active: f64 = active.iter().map(|&k| safe_w[k]).sum();
    if sum_active <= target {
        return None;
    }

    let q_scale = config.dp_cost_scale.max(20);
    // Allow total quantized cost up to 1.25 * Q so covers that become violated after
    // lifting are still discovered.
    let q_max = q_scale + q_scale / 4;
    let n_items = active.len();

    // max_w[q] = maximum weight achievable using a subset of items processed so far with
    // quantized cost <= q.
    let mut max_w = vec![f64::NEG_INFINITY; q_max + 1];
    max_w[0] = 0.0;

    // Track choices for reconstruction: took[item_pos][q] = true if item_pos was chosen
    // to achieve max_w[q].
    let stride = q_max + 1;
    let mut took = vec![false; n_items * stride];
    let mut q_costs = Vec::with_capacity(n_items);

    for (pos, &idx) in active.iter().enumerate() {
        let c = (1.0 - ks.terms[idx].y_val).clamp(0.0, 1.0);
        let qc = ((c * (q_scale as f64)).floor() as usize).min(q_max);
        q_costs.push(qc);
        let w = safe_w[idx];
        let row_off = pos * stride;

        if qc == 0 {
            // Zero-cost item (y_val == 1): always beneficial to include at every reachable q.
            for q in 0..=q_max {
                if max_w[q].is_finite() {
                    max_w[q] += w;
                    took[row_off + q] = true;
                }
            }
        } else {
            for q in (qc..=q_max).rev() {
                let prev = max_w[q - qc];
                if prev.is_finite() {
                    let cand_w = prev + w;
                    if cand_w > max_w[q] {
                        max_w[q] = cand_w;
                        took[row_off + q] = true;
                    }
                }
            }
        }
    }

    // Pick smallest quantized cost q with max_w[q] > target.
    let best_q = (0..=q_max).find(|&q| max_w[q] > target)?;

    let mut cover = Vec::new();
    let mut cur_q = best_q;
    for pos in (0..n_items).rev() {
        if took[pos * stride + cur_q] {
            cover.push(active[pos]);
            cur_q -= q_costs[pos];
        }
    }

    let check_w: f64 = cover.iter().map(|&k| safe_w[k]).sum();
    if check_w > target {
        Some(cover)
    } else {
        None
    }
}

/// Drops redundant elements from a cover in order of decreasing `1 - y*_k` (tie-breaking by
/// increasing weight) so the resulting cover is minimal and maximizes initial violation.
fn minimize_cover(
    ks: &ReducedKnapsack,
    safe_w: &[f64],
    mut cover: Vec<usize>,
    target: f64,
) -> Option<Vec<usize>> {
    let mut sum_w: f64 = cover.iter().map(|&k| safe_w[k]).sum();
    if sum_w <= target {
        return None;
    }

    // Sort candidates to drop first: largest (1 - y_k), then smallest weight.
    cover.sort_unstable_by(|&a, &b| {
        let ca = 1.0 - ks.terms[a].y_val;
        let cb = 1.0 - ks.terms[b].y_val;
        cb.total_cmp(&ca)
            .then_with(|| safe_w[a].total_cmp(&safe_w[b]))
    });

    let mut minimal = Vec::with_capacity(cover.len());
    for idx in cover {
        if sum_w - safe_w[idx] > target {
            sum_w -= safe_w[idx];
        } else {
            minimal.push(idx);
        }
    }

    if minimal.is_empty() {
        None
    } else {
        Some(minimal)
    }
}

/// Performs exact sequential lifting (up-lifting fractional vars, down-lifting `fixed_ones`,
/// up-lifting remaining zero vars) using exact weight-minimization DP over integer coefficients,
/// un-complements back to original `x` variables, and validates violation/efficacy.
fn lift_and_build_cut(
    ks: &ReducedKnapsack,
    safe_w: &[f64],
    safe_cap: f64,
    cover: &[usize],
    fixed_ones: &[usize],
    x_lp: &[f64],
    config: &CoverConfig,
) -> Option<Cut> {
    let m = ks.terms.len();
    let k_len = cover.len();
    if k_len == 0 {
        return None;
    }

    let mut state = vec![0u8; m]; // 0 = R (unassigned/fixed 0), 1 = in S, 2 = in F (fixed 1)
    let mut alphas = vec![0usize; m];

    for &idx in cover {
        state[idx] = 1;
        alphas[idx] = 1;
    }
    for &idx in fixed_ones {
        debug_assert_eq!(state[idx], 0);
        state[idx] = 2;
    }

    let mut beta: usize = k_len - 1;
    let mut cur_sum_alpha: usize = k_len;
    let mut remaining_f: Vec<usize> = fixed_ones.to_vec();

    // Recompute current capacity directly from safe_cap - sum_{f in remaining_f} safe_w[f]
    // to prevent floating-point cancellation drift.
    let compute_c_curr = |rem_f: &[usize]| -> f64 {
        let sum_f: f64 = rem_f.iter().map(|&idx| safe_w[idx]).sum();
        safe_cap - sum_f
    };

    // Initialize min_w DP table for S = cover (every item in cover has alpha = 1).
    // min_w[v] = minimum sum of safe_w[j] over j in S achieving sum alpha_j y_j >= v.
    if k_len > config.max_lifting_val {
        if !remaining_f.is_empty() {
            return None;
        }
        // Skip lifting when cover itself exceeds DP budget; emit the valid minimal cover cut.
        return build_cover_cut(ks, &alphas, beta, x_lp, config);
    }

    let mut cover_weights: Vec<f64> = cover.iter().map(|&idx| safe_w[idx]).collect();
    cover_weights.sort_unstable_by(|a, b| a.total_cmp(b));

    let mut min_w = Vec::with_capacity(config.max_lifting_val.min(k_len * 4) + 1);
    min_w.push(0.0);
    let mut prefix = 0.0;
    for w in cover_weights {
        prefix += w;
        min_w.push(prefix);
    }

    // Partition remaining R variables into fractional (y_val > 1e-6) and zero (y_val <= 1e-6).
    let mut r_frac: Vec<usize> = (0..m)
        .filter(|&k| state[k] == 0 && ks.terms[k].y_val > 1e-6)
        .collect();
    let mut r_zero: Vec<usize> = (0..m)
        .filter(|&k| state[k] == 0 && ks.terms[k].y_val <= 1e-6)
        .collect();

    // Up-lift fractional variables in decreasing y*_k (tie-break decreasing weight) first,
    // since lifting them directly increases cut violation at y*.
    r_frac.sort_unstable_by(|&a, &b| {
        ks.terms[b]
            .y_val
            .total_cmp(&ks.terms[a].y_val)
            .then_with(|| safe_w[b].total_cmp(&safe_w[a]))
    });

    // Up-lift zero variables in decreasing weight to strengthen into a facet.
    r_zero.sort_unstable_by(|&a, &b| safe_w[b].total_cmp(&safe_w[a]));

    let eps = ks.eps;

    // Phase 1: Up-lift r_frac.
    let mut deferred_for_after_downlift = Vec::new();
    let c_curr_phase1 = compute_c_curr(&remaining_f);
    for &idx in &r_frac {
        let cap = c_curr_phase1 - safe_w[idx];
        let alpha_k = if cap < -eps {
            // y_idx = 1 is strictly infeasible on the current fixed slice.
            beta + 1
        } else {
            let cap_pos = cap.max(0.0);
            let zeta = dp_max_value(&min_w, cap_pos + eps, beta);
            beta.saturating_sub(zeta)
        };

        if alpha_k > 0 {
            if !remaining_f.is_empty() && cur_sum_alpha + alpha_k > config.max_lifting_val {
                // Defer lifting until after down-lifting so min_w stays exact up to cur_sum_alpha.
                deferred_for_after_downlift.push(idx);
                continue;
            }
            let cap_v = if remaining_f.is_empty() {
                beta
            } else {
                cur_sum_alpha + alpha_k
            };
            dp_insert_item(&mut min_w, alpha_k, safe_w[idx], cap_v);
            alphas[idx] = alpha_k;
            cur_sum_alpha += alpha_k;
            state[idx] = 1;
        } else {
            state[idx] = 1;
        }
    }

    // Phase 2: Down-lift remaining_f (decreasing weight).
    remaining_f.sort_unstable_by(|&a, &b| safe_w[b].total_cmp(&safe_w[a]));
    while !remaining_f.is_empty() {
        let idx = remaining_f.remove(0);
        let c_new = compute_c_curr(&remaining_f);
        // min_w covers the full exact range 0..=cur_sum_alpha.
        debug_assert_eq!(min_w.len(), cur_sum_alpha + 1);
        let eta = dp_max_value(&min_w, c_new.max(0.0) + eps, cur_sum_alpha);
        let alpha_k = eta.saturating_sub(beta);

        if cur_sum_alpha + alpha_k > config.max_lifting_val {
            // If there are still more variables in remaining_f, abort Strategy A cleanly
            // rather than truncating the DP range (Strategy B will still run).
            if !remaining_f.is_empty() {
                return None;
            }
        }

        beta += alpha_k;
        alphas[idx] = alpha_k;
        state[idx] = 1;
        if alpha_k > 0 {
            let cap_v = if remaining_f.is_empty() {
                beta
            } else {
                cur_sum_alpha + alpha_k
            };
            dp_insert_item(&mut min_w, alpha_k, safe_w[idx], cap_v);
            cur_sum_alpha += alpha_k;
        }
    }

    // Now F is empty: C_curr == safe_cap, and up-lifting only ever queries v <= beta.
    if min_w.len() > beta + 1 {
        min_w.truncate(beta + 1);
    }

    // Phase 3: Up-lift any deferred fractional variables and all zero variables.
    for &idx in deferred_for_after_downlift.iter().chain(r_zero.iter()) {
        let cap = safe_cap - safe_w[idx];
        let alpha_k = if cap < -eps {
            beta + 1
        } else {
            let cap_pos = cap.max(0.0);
            let zeta = dp_max_value(&min_w, cap_pos + eps, beta);
            beta.saturating_sub(zeta)
        };

        if alpha_k > 0 {
            dp_insert_item(&mut min_w, alpha_k, safe_w[idx], beta);
            alphas[idx] = alpha_k;
        }
        state[idx] = 1;
    }

    build_cover_cut(ks, &alphas, beta, x_lp, config)
}

/// Un-complements `sum alpha_k y_k <= beta` back to original `x` variables and validates
/// violation and efficacy thresholds.
fn build_cover_cut(
    ks: &ReducedKnapsack,
    alphas: &[usize],
    beta: usize,
    x_lp: &[f64],
    config: &CoverConfig,
) -> Option<Cut> {
    let mut indices = Vec::new();
    let mut coeffs = Vec::new();
    let mut rhs = beta as i64;

    for (k, &a_u) in alphas.iter().enumerate() {
        if a_u == 0 {
            continue;
        }
        let a = a_u as i64;
        let term = ks.terms[k];
        if term.complemented {
            indices.push(term.col);
            coeffs.push(-(a as f64));
            rhs -= a;
        } else {
            indices.push(term.col);
            coeffs.push(a as f64);
        }
    }

    if indices.is_empty() {
        return None;
    }

    let mut cut = Cut::new(indices, coeffs, rhs as f64, RowSense::Le, CutKind::Cover);
    cut.canonicalize(ZERO_TOL);
    if cut.nnz() == 0 || cut.norm_l2 <= ZERO_TOL {
        return None;
    }

    let viol = cut.violation(x_lp);
    let eff = cut.efficacy(x_lp);
    if viol >= config.min_violation && eff >= config.min_efficacy {
        Some(cut)
    } else {
        None
    }
}

/// Returns the largest `v in 0..=max_v` such that `min_w[v] <= cap`.
#[inline]
fn dp_max_value(min_w: &[f64], cap: f64, max_v: usize) -> usize {
    let limit = max_v.min(min_w.len() - 1);
    for v in (0..=limit).rev() {
        if min_w[v] <= cap {
            return v;
        }
    }
    0
}

/// Inserts an item `(alpha, weight)` into the `min_w` DP table up to index `max_v`.
/// Preserves `min_w[v] = min weight to achieve profit >= v`.
fn dp_insert_item(min_w: &mut Vec<f64>, alpha: usize, weight: f64, max_v: usize) {
    if alpha == 0 {
        return;
    }
    let old_len = min_w.len();
    let new_len = (old_len + alpha).min(max_v + 1);
    if new_len > old_len {
        min_w.resize(new_len, f64::INFINITY);
    }
    for v in (1..new_len).rev() {
        let prev = if v >= alpha { min_w[v - alpha] } else { 0.0 };
        let cand = prev + weight;
        if cand < min_w[v] {
            min_w[v] = cand;
        }
    }
}
