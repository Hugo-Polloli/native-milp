//! Zero-Half (`{0, 1/2}`) Chvatal-Gomory Cuts via bit-packed GF(2) Gaussian elimination.
//!
//! Converts valid MILP rows into exact integer-coefficient inequalities (conservatively
//! eliminating continuous variables via finite bounds and safely scaling near-integer rows),
//! shifts bounded integer variables to `y_j >= 0` at their nearest bound so parity is linear
//! over GF(2), runs bit-packed GF(2) Gauss-Jordan elimination targeting odd RHS and low LP
//! slack, and extracts `{0, 1/2}` cuts using exact `i128` Euclidean rounding.

use std::collections::HashSet;

use nm_core::{Cut, CutKind, MipProblem, RowSense, ZERO_TOL};

/// Configuration for Zero-Half (`{0, 1/2}`) Cut separation.
#[derive(Debug, Clone)]
pub struct ZeroHalfConfig {
    /// Minimum cut violation `a^T x* - b` required to emit a cut.
    pub min_violation: f64,
    /// Minimum Euclidean efficacy `violation / ||a||_2` required to emit a cut.
    pub min_efficacy: f64,
    /// Maximum LP slack `s*_i` for a row to enter the GF(2) parity matrix (default 0.90).
    pub max_row_slack: f64,
    /// Maximum combined row slack allowed during pivoting/combination (default 0.98).
    pub max_comb_slack: f64,
    /// Maximum number of candidate rows included in the GF(2) elimination matrix.
    pub max_rows: usize,
    /// Maximum nonzeros per row considered for integer extraction.
    pub max_row_nnz: usize,
    /// Maximum absolute coefficient allowed in extracted integer rows and emitted cuts.
    pub max_abs_coeff: i64,
    /// Maximum coefficient dynamic range `max|a| / min|a|` allowed for emitted cuts.
    pub max_dynamic_range: f64,
    /// Maximum number of zero-half cuts returned per separation call.
    pub max_cuts: usize,
}

impl Default for ZeroHalfConfig {
    fn default() -> Self {
        Self {
            min_violation: 1e-4,
            min_efficacy: 1e-4,
            max_row_slack: 0.90,
            max_comb_slack: 0.98,
            max_rows: 512,
            max_row_nnz: 512,
            max_abs_coeff: 1_000_000_000,
            max_dynamic_range: 1e6,
            max_cuts: 200,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShiftMode {
    /// `y_j = x_j - l >= 0`, `x_j = y_j + l`
    Lower(i64),
    /// `y_j = u - x_j >= 0`, `x_j = u - y_j`
    Upper(i64),
    /// Unbounded integer variable (`y_j = x_j`); combined parity MUST be even.
    Free,
    /// Continuous variable (not present in extracted integer rows).
    Continuous,
}

#[derive(Debug, Clone)]
struct ShiftedIntRow {
    cols: Vec<u32>,
    coeffs: Vec<i64>,
    rhs: i128,
    slack: f64,
}

/// Separates globally valid `{0, 1/2}` Chvatal-Gomory cuts from `mip` at LP solution `x_lp`.
pub fn separate_zero_half_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &ZeroHalfConfig,
) -> Vec<Cut> {
    separate_zero_half_cuts_with_bounds(
        mip,
        x_lp,
        &mip.lp.lower,
        &mip.lp.upper,
        false,
        config,
    )
}

/// Separates `{0, 1/2}` Chvatal-Gomory cuts using explicit variable bounds `(lower, upper)`.
///
/// Set `is_local = true` when `(lower, upper)` reflect branch-and-bound node bounds
/// tighter than global bounds.
pub fn separate_zero_half_cuts_with_bounds(
    mip: &MipProblem,
    x_lp: &[f64],
    lower: &[f64],
    upper: &[f64],
    is_local: bool,
    config: &ZeroHalfConfig,
) -> Vec<Cut> {
    let n = mip.n_cols();
    assert_eq!(x_lp.len(), n, "x_lp length must match n_cols");
    assert_eq!(lower.len(), n, "lower length must match n_cols");
    assert_eq!(upper.len(), n, "upper length must match n_cols");

    if mip.n_rows() == 0 || mip.is_pure_lp() || config.max_cuts == 0 {
        return Vec::new();
    }

    // Step 1: Determine conservative integer shift mode for every integral variable.
    let mut shifts = vec![ShiftMode::Continuous; n];
    let mut y_val = vec![0.0f64; n];
    let mut int_bounds: Vec<(Option<i64>, Option<i64>)> = vec![(None, None); n];

    for j in 0..n {
        if !mip.var_types[j].is_integral() {
            continue;
        }
        let lb = lower[j];
        let ub = upper[j];
        let l_int = if lb.is_finite() && lb.abs() <= 1e12 {
            // Conservative floor/ceil: for integer x_j >= lb, x_j >= ceil(lb - 1e-7).
            Some((lb - 1e-7).ceil() as i64)
        } else {
            None
        };
        let u_int = if ub.is_finite() && ub.abs() <= 1e12 {
            // Conservative: for integer x_j <= ub, x_j <= floor(ub + 1e-7).
            Some((ub + 1e-7).floor() as i64)
        } else {
            None
        };
        if let (Some(l), Some(u)) = (l_int, u_int) {
            if l > u {
                // Infeasible bounds on this variable; avoid generating cuts.
                return Vec::new();
            }
        }
        int_bounds[j] = (l_int, u_int);

        match (l_int, u_int) {
            (Some(l), Some(u)) => {
                let d_l = x_lp[j] - (l as f64);
                let d_u = (u as f64) - x_lp[j];
                if d_l <= d_u {
                    shifts[j] = ShiftMode::Lower(l);
                    y_val[j] = d_l.max(0.0);
                } else {
                    shifts[j] = ShiftMode::Upper(u);
                    y_val[j] = d_u.max(0.0);
                }
            }
            (Some(l), None) => {
                shifts[j] = ShiftMode::Lower(l);
                y_val[j] = (x_lp[j] - (l as f64)).max(0.0);
            }
            (None, Some(u)) => {
                shifts[j] = ShiftMode::Upper(u);
                y_val[j] = ((u as f64) - x_lp[j]).max(0.0);
            }
            (None, None) => {
                shifts[j] = ShiftMode::Free;
                y_val[j] = f64::INFINITY;
            }
        }
    }

    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    // Step 2: Extract valid integer-only rows (with conservative continuous bound absorption).
    let mut rows: Vec<ShiftedIntRow> = Vec::new();
    for row in 0..mip.n_rows() {
        let (cols, vals) = csr.row(row);
        if cols.is_empty() || cols.len() > config.max_row_nnz {
            continue;
        }
        let (lhs_bound, rhs_bound) = mip.lp.row_bounds(row);

        if rhs_bound.is_finite() {
            if let Some(r) = extract_shifted_int_row(
                cols,
                vals,
                1.0,
                rhs_bound,
                mip,
                lower,
                upper,
                &shifts,
                &int_bounds,
                x_lp,
                config,
            ) {
                rows.push(r);
            }
        }
        if lhs_bound.is_finite() {
            if let Some(r) = extract_shifted_int_row(
                cols,
                vals,
                -1.0,
                -lhs_bound,
                mip,
                lower,
                upper,
                &shifts,
                &int_bounds,
                x_lp,
                config,
            ) {
                rows.push(r);
            }
        }
    }

    if rows.is_empty() {
        return Vec::new();
    }

    // Sort by ascending LP slack so tightest rows are kept and chosen as pivots first.
    rows.sort_unstable_by(|a, b| a.slack.total_cmp(&b.slack));
    if rows.len() > config.max_rows {
        rows.truncate(config.max_rows);
    }

    let m = rows.len();
    let mut cuts = Vec::new();
    let mut seen_cuts: HashSet<(Vec<u32>, Vec<i64>, i64)> = HashSet::new();

    // Scratch accumulators for exact i128 cut reconstruction.
    let mut acc = vec![0i128; n];
    let mut acc_touched: Vec<u32> = Vec::new();

    // Step 3: Direct single-row `{0, 1/2}` check before elimination.
    for (r_idx, row) in rows.iter().enumerate() {
        if cuts.len() >= config.max_cuts {
            break;
        }
        if (row.rhs & 1) == 0 {
            continue;
        }
        let mut free_odd = false;
        let mut odd_var_slack = 0.0;
        for (&col, &c) in row.cols.iter().zip(row.coeffs.iter()) {
            if (c & 1) != 0 {
                let j = col as usize;
                if shifts[j] == ShiftMode::Free {
                    free_odd = true;
                    break;
                }
                odd_var_slack += y_val[j];
            }
        }
        if !free_odd && row.slack + odd_var_slack < 1.0 - 2.0 * config.min_violation {
            let mut single_comb = vec![0u64; (m + 63) / 64];
            single_comb[r_idx / 64] |= 1u64 << (r_idx % 64);
            if let Some(mut cut) = build_zero_half_cut(
                &single_comb,
                &rows,
                &shifts,
                x_lp,
                config,
                &mut acc,
                &mut acc_touched,
                &mut seen_cuts,
            ) {
                cut.is_local = is_local;
                cuts.push(cut);
            }
        }
    }

    if m < 2 || cuts.len() >= config.max_cuts {
        return cuts;
    }

    // Step 4: Identify parity columns (Free columns + interior variables with y_val > 1e-6)
    // that actually appear with an odd coefficient in at least one candidate row.
    let mut col_has_odd = vec![false; n];
    for row in &rows {
        for (&col, &c) in row.cols.iter().zip(row.coeffs.iter()) {
            if (c & 1) != 0 {
                let j = col as usize;
                if shifts[j] == ShiftMode::Free || y_val[j] > 1e-6 {
                    col_has_odd[j] = true;
                }
            }
        }
    }

    let mut parity_cols: Vec<usize> = (0..n).filter(|&j| col_has_odd[j]).collect();
    if parity_cols.is_empty() {
        // Every remaining row already has zero interior odd columns; no elimination needed
        // (and all single-row cuts with odd RHS were already checked above).
        return cuts;
    }

    // Order parity columns: Free variables first (must be zeroed), then decreasing y_val[j].
    parity_cols.sort_unstable_by(|&a, &b| {
        let fa = shifts[a] == ShiftMode::Free;
        let fb = shifts[b] == ShiftMode::Free;
        fb.cmp(&fa)
            .then_with(|| y_val[b].total_cmp(&y_val[a]))
            .then_with(|| a.cmp(&b))
    });

    let n_pcols = parity_cols.len();
    let n_free_pcols = parity_cols
        .iter()
        .take_while(|&&j| shifts[j] == ShiftMode::Free)
        .count();

    let mut col_to_pcol = vec![u32::MAX; n];
    for (p, &j) in parity_cols.iter().enumerate() {
        col_to_pcol[j] = p as u32;
    }
    let pcol_yval: Vec<f64> = parity_cols.iter().map(|&j| y_val[j]).collect();

    let n_col_words = (n_pcols + 63) / 64;
    let n_row_words = (m + 63) / 64;

    // Step 5: Build bit-packed GF(2) matrix.
    let mut parity = vec![vec![0u64; n_col_words]; m];
    let mut comb = vec![vec![0u64; n_row_words]; m];
    let mut rhs_odd = vec![false; m];
    let mut comb_slack = vec![0.0f64; m];

    for (r, row) in rows.iter().enumerate() {
        comb[r][r / 64] = 1u64 << (r % 64);
        rhs_odd[r] = (row.rhs & 1) != 0;
        comb_slack[r] = row.slack;
        for (&col, &c) in row.cols.iter().zip(row.coeffs.iter()) {
            if (c & 1) != 0 {
                let p = col_to_pcol[col as usize];
                if p != u32::MAX {
                    let pu = p as usize;
                    parity[r][pu / 64] |= 1u64 << (pu % 64);
                }
            }
        }
    }

    let slack_limit = 1.0 - 2.0 * config.min_violation;

    // Step 6: Bit-packed GF(2) Gauss-Jordan elimination.
    let mut used_pivot = vec![false; m];

    for pcol in 0..n_pcols {
        if cuts.len() >= config.max_cuts {
            break;
        }
        let word = pcol / 64;
        let bit = 1u64 << (pcol % 64);
        let is_free = pcol < n_free_pcols;

        // Choose unused pivot row with bit `pcol` set and minimum combined slack.
        let mut best_pivot: Option<(usize, f64, u32)> = None;
        for r in 0..m {
            if used_pivot[r] || (parity[r][word] & bit) == 0 {
                continue;
            }
            let s = comb_slack[r];
            let pop: u32 = parity[r].iter().map(|w| w.count_ones()).sum();
            let better = match best_pivot {
                None => true,
                Some((_, bs, bp)) => s < bs - 1e-12 || ((s - bs).abs() <= 1e-12 && pop < bp),
            };
            if better {
                best_pivot = Some((r, s, pop));
            }
        }

        let Some((piv, piv_slack, _)) = best_pivot else {
            continue;
        };

        // For non-free columns, skip pivoting if even the tightest pivot exceeds max_comb_slack.
        if !is_free && piv_slack >= config.max_comb_slack {
            continue;
        }

        used_pivot[piv] = true;

        // Clone pivot slices once to eliminate cleanly across all other rows.
        let piv_parity = parity[piv].clone();
        let piv_comb = comb[piv].clone();
        let piv_rhs_odd = rhs_odd[piv];

        for r in 0..m {
            if r == piv || (parity[r][word] & bit) == 0 {
                continue;
            }
            // Before mutating r, check if r already gives a valid violated cut.
            if rhs_odd[r]
                && comb_slack[r] < slack_limit
                && !has_free_bits(&parity[r], n_free_pcols)
                && comb_slack[r] + odd_col_slack(&parity[r], &pcol_yval, n_free_pcols) < slack_limit
            {
                if let Some(mut cut) = build_zero_half_cut(
                    &comb[r],
                    &rows,
                    &shifts,
                    x_lp,
                    config,
                    &mut acc,
                    &mut acc_touched,
                    &mut seen_cuts,
                ) {
                    cut.is_local = is_local;
                    cuts.push(cut);
                    if cuts.len() >= config.max_cuts {
                        return cuts;
                    }
                }
            }

            // Bit-packed XOR across parity and combination bitsets.
            for w in 0..n_col_words {
                parity[r][w] ^= piv_parity[w];
            }
            for w in 0..n_row_words {
                comb[r][w] ^= piv_comb[w];
            }
            rhs_odd[r] ^= piv_rhs_odd;
            comb_slack[r] = recompute_comb_slack(&comb[r], &rows);

            // Check newly formed row r for an immediate violated `{0, 1/2}` cut.
            if rhs_odd[r]
                && comb_slack[r] < slack_limit
                && !has_free_bits(&parity[r], n_free_pcols)
                && comb_slack[r] + odd_col_slack(&parity[r], &pcol_yval, n_free_pcols) < slack_limit
            {
                if let Some(mut cut) = build_zero_half_cut(
                    &comb[r],
                    &rows,
                    &shifts,
                    x_lp,
                    config,
                    &mut acc,
                    &mut acc_touched,
                    &mut seen_cuts,
                ) {
                    cut.is_local = is_local;
                    cuts.push(cut);
                    if cuts.len() >= config.max_cuts {
                        return cuts;
                    }
                }
            }
        }
    }

    // Step 7: Final scan of all post-elimination rows.
    for r in 0..m {
        if cuts.len() >= config.max_cuts {
            break;
        }
        if !rhs_odd[r] || comb_slack[r] >= slack_limit {
            continue;
        }
        if has_free_bits(&parity[r], n_free_pcols) {
            continue;
        }
        let total_s = comb_slack[r] + odd_col_slack(&parity[r], &pcol_yval, n_free_pcols);
        if total_s < slack_limit {
            if let Some(mut cut) = build_zero_half_cut(
                &comb[r],
                &rows,
                &shifts,
                x_lp,
                config,
                &mut acc,
                &mut acc_touched,
                &mut seen_cuts,
            ) {
                cut.is_local = is_local;
                cuts.push(cut);
            }
        }
    }

    // Step 8: Lightweight pairwise XOR check among low-slack reduced rows with opposite rhs_odd
    // (catches cases where two rows still share an un-eliminated fractional parity column).
    if cuts.len() < config.max_cuts {
        let low_slack_rows: Vec<usize> = (0..m)
            .filter(|&r| comb_slack[r] < slack_limit && !has_free_bits(&parity[r], n_free_pcols))
            .take(64)
            .collect();
        let mut xor_parity = vec![0u64; n_col_words];
        let mut xor_comb = vec![0u64; n_row_words];

        'outer: for i in 0..low_slack_rows.len() {
            let r1 = low_slack_rows[i];
            for j in (i + 1)..low_slack_rows.len() {
                let r2 = low_slack_rows[j];
                if rhs_odd[r1] == rhs_odd[r2] {
                    continue;
                }
                if comb_slack[r1] + comb_slack[r2] >= slack_limit {
                    continue;
                }
                for w in 0..n_col_words {
                    xor_parity[w] = parity[r1][w] ^ parity[r2][w];
                }
                let var_s = odd_col_slack(&xor_parity, &pcol_yval, n_free_pcols);
                if comb_slack[r1] + comb_slack[r2] + var_s >= slack_limit {
                    continue;
                }
                for w in 0..n_row_words {
                    xor_comb[w] = comb[r1][w] ^ comb[r2][w];
                }
                let exact_row_s = recompute_comb_slack(&xor_comb, &rows);
                if exact_row_s + var_s < slack_limit {
                    if let Some(mut cut) = build_zero_half_cut(
                        &xor_comb,
                        &rows,
                        &shifts,
                        x_lp,
                        config,
                        &mut acc,
                        &mut acc_touched,
                        &mut seen_cuts,
                    ) {
                        cut.is_local = is_local;
                        cuts.push(cut);
                        if cuts.len() >= config.max_cuts {
                            break 'outer;
                        }
                    }
                }
            }
        }
    }

    cuts
}

/// Converts a single `<=` linear row `sign * a^T x <= rhs_raw` into a valid shifted
/// exact-integer inequality `sum a'_j y_j <= b'`, conservatively absorbing bounded
/// continuous variables and rejecting rows that cannot be made exact integers safely.
#[allow(clippy::too_many_arguments)]
fn extract_shifted_int_row(
    cols: &[u32],
    vals: &[f64],
    sign: f64,
    rhs_raw: f64,
    mip: &MipProblem,
    lower: &[f64],
    upper: &[f64],
    shifts: &[ShiftMode],
    int_bounds: &[(Option<i64>, Option<i64>)],
    x_lp: &[f64],
    config: &ZeroHalfConfig,
) -> Option<ShiftedIntRow> {
    if !rhs_raw.is_finite() {
        return None;
    }

    let mut rhs = rhs_raw;
    let mut cont_mag = rhs_raw.abs();
    let mut int_terms: Vec<(u32, f64)> = Vec::with_capacity(cols.len());

    for (&col, &raw_a) in cols.iter().zip(vals.iter()) {
        let a = sign * raw_a;
        if a == 0.0 {
            continue;
        }
        let j = col as usize;
        if mip.var_types[j].is_integral() {
            int_terms.push((col, a));
        } else {
            // Conservatively eliminate continuous variable via its finite bound (NEVER drop nonzero).
            if a > 0.0 {
                let lb = lower[j];
                if !lb.is_finite() {
                    return None;
                }
                let shift = a * lb;
                if !shift.is_finite() {
                    return None;
                }
                rhs -= shift;
                cont_mag += shift.abs();
            } else {
                let ub = upper[j];
                if !ub.is_finite() {
                    return None;
                }
                let shift = a * ub;
                if !shift.is_finite() {
                    return None;
                }
                rhs -= shift;
                cont_mag += shift.abs();
            }
        }
    }

    if int_terms.is_empty() || !rhs.is_finite() {
        return None;
    }

    // Find a small positive multiplier that makes all integer-variable coefficients exact integers.
    const MULTIPLIERS: [f64; 11] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 20.0, 100.0];
    let max_c = config.max_abs_coeff as f64;

    let mut chosen_mult = None;
    let mut scaled_coeffs: Vec<i64> = Vec::with_capacity(int_terms.len());
    let mut rounding_rhs_pad = 0.0_f64;

    'mult_loop: for &mult in &MULTIPLIERS {
        scaled_coeffs.clear();
        let mut pad = 0.0_f64;
        for &(col, a) in &int_terms {
            let ma = mult * a;
            if !ma.is_finite() || ma.abs() > max_c {
                continue 'mult_loop;
            }
            let r = ma.round();
            let err = (ma - r).abs();
            if err > 1e-11 * (1.0 + r.abs()) {
                continue 'mult_loop;
            }
            if err > 0.0 {
                // Compensate rhs conservatively for any tiny rounding delta (r - ma) * x_j.
                let delta = r - ma;
                let (l_opt, u_opt) = int_bounds[col as usize];
                match (l_opt, u_opt) {
                    (Some(l), Some(u)) => {
                        let d1 = delta * (l as f64);
                        let d2 = delta * (u as f64);
                        pad += d1.max(d2).max(0.0);
                    }
                    (Some(l), None) if delta < 0.0 => {
                        pad += (delta * (l as f64)).max(0.0);
                    }
                    (None, Some(u)) if delta > 0.0 => {
                        pad += (delta * (u as f64)).max(0.0);
                    }
                    _ => {
                        // Unbounded side could amplify rounding error: reject this multiplier.
                        continue 'mult_loop;
                    }
                }
            }
            scaled_coeffs.push(r as i64);
        }
        chosen_mult = Some(mult);
        rounding_rhs_pad = pad;
        break;
    }

    let mult = chosen_mult?;
    let rhs_scaled = rhs * mult + rounding_rhs_pad;
    if !rhs_scaled.is_finite() || rhs_scaled.abs() > 1e12 {
        return None;
    }

    // Conservative integer RHS: since sum r_j x_j is integer and <= rhs_scaled <= rhs_scaled + eps,
    // floor(rhs_scaled + eps) is guaranteed valid and never falsely tightens an exact integer.
    let rhs_eps = 1e-9 * (1.0 + rhs_scaled.abs() + cont_mag * mult);
    let rhs_int = (rhs_scaled + rhs_eps).floor() as i128;

    // Shift to y_j >= 0 coordinates and compute exact LP slack.
    let mut out_cols = Vec::with_capacity(int_terms.len());
    let mut out_coeffs = Vec::with_capacity(int_terms.len());
    let mut b_shifted: i128 = rhs_int;
    let mut lhs_val_orig = 0.0_f64;

    for (&(col, _), &r_coeff) in int_terms.iter().zip(scaled_coeffs.iter()) {
        if r_coeff == 0 {
            continue;
        }
        let j = col as usize;
        lhs_val_orig += (r_coeff as f64) * x_lp[j];
        let r128 = r_coeff as i128;
        match shifts[j] {
            ShiftMode::Lower(l) => {
                // x_j = y_j + l => r_j y_j <= b - r_j l
                out_cols.push(col);
                out_coeffs.push(r_coeff);
                b_shifted -= r128 * (l as i128);
            }
            ShiftMode::Upper(u) => {
                // x_j = u - y_j => -r_j y_j <= b - r_j u
                out_cols.push(col);
                out_coeffs.push(-r_coeff);
                b_shifted -= r128 * (u as i128);
            }
            ShiftMode::Free => {
                out_cols.push(col);
                out_coeffs.push(r_coeff);
            }
            ShiftMode::Continuous => return None,
        }
    }

    if out_cols.is_empty() {
        return None;
    }

    // LP slack of the integer inequality `sum r_j x_j <= rhs_int` (identical in shifted coords).
    let slack = (rhs_int as f64) - lhs_val_orig;
    if slack >= config.max_row_slack {
        return None;
    }

    Some(ShiftedIntRow {
        cols: out_cols,
        coeffs: out_coeffs,
        rhs: b_shifted,
        slack: slack.max(0.0),
    })
}

#[inline]
fn has_free_bits(parity_row: &[u64], n_free_pcols: usize) -> bool {
    if n_free_pcols == 0 {
        return false;
    }
    let full_words = n_free_pcols / 64;
    for &w in &parity_row[..full_words] {
        if w != 0 {
            return true;
        }
    }
    let rem = n_free_pcols % 64;
    if rem > 0 {
        let mask = (1u64 << rem) - 1;
        if (parity_row[full_words] & mask) != 0 {
            return true;
        }
    }
    false
}

#[inline]
fn odd_col_slack(parity_row: &[u64], pcol_yval: &[f64], n_free_pcols: usize) -> f64 {
    let mut sum = 0.0;
    for (w_idx, &word_val) in parity_row.iter().enumerate() {
        let mut w = word_val;
        let base = w_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let pcol = base + bit;
            if pcol >= n_free_pcols {
                sum += pcol_yval[pcol];
            }
            w &= w - 1;
        }
    }
    sum
}

#[inline]
fn recompute_comb_slack(comb_row: &[u64], rows: &[ShiftedIntRow]) -> f64 {
    let mut sum = 0.0;
    for (w_idx, &word_val) in comb_row.iter().enumerate() {
        let mut w = word_val;
        let base = w_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            sum += rows[base + bit].slack;
            w &= w - 1;
        }
    }
    sum
}

/// Reconstructs the exact `i128` sum of shifted rows selected by `comb_bits`, verifies
/// every `Free` variable has an even combined coefficient, performs Euclidean `div_euclid(2)`
/// rounding, un-shifts back to original `x`, and validates violation/efficacy/conditioning.
#[allow(clippy::too_many_arguments)]
fn build_zero_half_cut(
    comb_bits: &[u64],
    rows: &[ShiftedIntRow],
    shifts: &[ShiftMode],
    x_lp: &[f64],
    config: &ZeroHalfConfig,
    acc: &mut [i128],
    touched: &mut Vec<u32>,
    seen: &mut HashSet<(Vec<u32>, Vec<i64>, i64)>,
) -> Option<Cut> {
    touched.clear();
    let mut rhs_sum: i128 = 0;
    let mut count_rows = 0usize;
    let mut overflowed = false;

    'accum: for (w_idx, &word_val) in comb_bits.iter().enumerate() {
        let mut w = word_val;
        let base = w_idx * 64;
        while w != 0 {
            let bit = w.trailing_zeros() as usize;
            let row = &rows[base + bit];
            match rhs_sum.checked_add(row.rhs) {
                Some(v) => rhs_sum = v,
                None => {
                    overflowed = true;
                    break 'accum;
                }
            }
            for (&col, &c) in row.cols.iter().zip(row.coeffs.iter()) {
                let j = col as usize;
                if acc[j] == 0 {
                    touched.push(col);
                }
                match acc[j].checked_add(c as i128) {
                    Some(v) => acc[j] = v,
                    None => {
                        overflowed = true;
                        break 'accum;
                    }
                }
            }
            count_rows += 1;
            w &= w - 1;
        }
    }

    if overflowed || count_rows == 0 || (rhs_sum & 1) == 0 {
        // Always clear accumulator before returning.
        for &col in touched.iter() {
            acc[col as usize] = 0;
        }
        return None;
    }

    // Exact Euclidean floor(rhs_sum / 2).
    let mut final_rhs: i128 = rhs_sum.div_euclid(2);
    let mut valid = true;

    touched.sort_unstable();
    touched.dedup();
    let mut indices = Vec::with_capacity(touched.len());
    let mut int_coeffs = Vec::with_capacity(touched.len());

    for &col in touched.iter() {
        let j = col as usize;
        let a_sum = acc[j];
        acc[j] = 0; // Always clear accumulator slot!

        if a_sum == 0 {
            continue;
        }

        // Critical soundness check: Free integer variables MUST have an even combined coeff.
        if shifts[j] == ShiftMode::Free && (a_sum & 1) != 0 {
            valid = false;
            continue;
        }

        let c_shifted = a_sum.div_euclid(2);
        if c_shifted == 0 {
            continue;
        }

        // Un-shift back to original x_j:
        // - Lower(l): c' * (x_j - l) <= rhs'  =>  +c' * x_j <= rhs' + c' * l
        // - Upper(u): c' * (u - x_j) <= rhs'  =>  -c' * x_j <= rhs' - c' * u
        // - Free:     c' * x_j <= rhs'        =>  +c' * x_j <= rhs'
        let orig_c: i128 = match shifts[j] {
            ShiftMode::Lower(l) => {
                match c_shifted.checked_mul(l as i128).and_then(|d| final_rhs.checked_add(d)) {
                    Some(v) => final_rhs = v,
                    None => {
                        valid = false;
                        continue;
                    }
                }
                c_shifted
            }
            ShiftMode::Upper(u) => {
                match c_shifted.checked_mul(u as i128).and_then(|d| final_rhs.checked_sub(d)) {
                    Some(v) => final_rhs = v,
                    None => {
                        valid = false;
                        continue;
                    }
                }
                -c_shifted
            }
            ShiftMode::Free => c_shifted,
            ShiftMode::Continuous => {
                valid = false;
                continue;
            }
        };

        const MAX_EXACT_F64_INT: i128 = 1i128 << 53;
        let coeff_cap = (config.max_abs_coeff as i128).min(MAX_EXACT_F64_INT);
        if orig_c.abs() > coeff_cap {
            valid = false;
            continue;
        }
        indices.push(col);
        int_coeffs.push(orig_c as i64);
    }

    const MAX_EXACT_F64_INT: i128 = 1i128 << 53;
    let rhs_cap = (config.max_abs_coeff as i128)
        .saturating_mul(1000)
        .min(MAX_EXACT_F64_INT);
    if !valid || indices.is_empty() || final_rhs.abs() > rhs_cap {
        return None;
    }

    // Divide out any common GCD > 1 across coefficients and tighten RHS via div_euclid(g)
    // (still 100% exact because all remaining variables are integral!).
    let mut g = 0i64;
    for &c in &int_coeffs {
        g = gcd_i64(g, c.abs());
        if g == 1 {
            break;
        }
    }
    if g > 1 {
        for c in &mut int_coeffs {
            *c /= g;
        }
        final_rhs = final_rhs.div_euclid(g as i128);
    }

    let final_rhs_i64 = i64::try_from(final_rhs).ok()?;

    // Deduplicate identical integer cuts.
    if !seen.insert((indices.clone(), int_coeffs.clone(), final_rhs_i64)) {
        return None;
    }

    let coeffs: Vec<f64> = int_coeffs.iter().map(|&c| c as f64).collect();
    let mut cut = Cut::new(
        indices,
        coeffs,
        final_rhs_i64 as f64,
        RowSense::Le,
        CutKind::ZeroHalf,
    );
    cut.canonicalize(ZERO_TOL);
    if cut.nnz() == 0 || cut.norm_l2 <= ZERO_TOL {
        return None;
    }
    if cut.dynamic_range() > config.max_dynamic_range {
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

#[inline]
fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}
