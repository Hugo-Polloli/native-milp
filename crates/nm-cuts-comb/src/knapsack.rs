//! Shared conservative reduction from linear MILP rows to 0-1 knapsack form.
//!
//! Every reduction in this module is mathematically conservative: any feasible
//! solution of the original MILP row is guaranteed to satisfy the reduced 0-1
//! knapsack inequality `sum_k weight[k] * y_k <= capacity`.

use nm_core::{MipProblem, VarType, INT_TOL, ZERO_TOL};

/// A single term in a reduced 0-1 knapsack inequality `sum_k weight * y_k <= capacity`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KnapsackTerm {
    /// Original column index in `MipProblem`.
    pub col: u32,
    /// Strictly positive weight `w_k > 0`.
    pub weight: f64,
    /// If false: `y_k = x_col`. If true: `y_k = 1 - x_col`.
    pub complemented: bool,
    /// Value of `y_k` at the current LP solution `x*`, clamped to `[0.0, 1.0]`.
    pub y_val: f64,
}

/// Reduced 0-1 knapsack `sum_k terms[k].weight * y_k <= capacity` with all `weight > 0`.
#[derive(Debug, Clone)]
pub(crate) struct ReducedKnapsack {
    pub terms: Vec<KnapsackTerm>,
    pub capacity: f64,
    /// Conservative absolute error margin for strict inequality checks (`sum w > capacity + eps`).
    pub eps: f64,
}

/// Returns true if variable `j` is strictly a 0-1 binary variable under `(lower, upper)`.
#[inline]
pub(crate) fn is_unfixed_binary(
    var_type: VarType,
    lower: f64,
    upper: f64,
) -> bool {
    if !var_type.is_integral() {
        return false;
    }
    lower.is_finite()
        && upper.is_finite()
        && lower.abs() <= INT_TOL
        && (upper - 1.0).abs() <= INT_TOL
}

/// Attempts to conservatively reduce a `<=` linear inequality
/// `sign * (sum_k vals[k] * x[cols[k]]) <= rhs` (where `sign` is `+1.0` or `-1.0`)
/// into a 0-1 knapsack `sum w_k y_k <= capacity` with `w_k > 0`.
///
/// Non-binary (continuous, general integer, or fixed) variables are absorbed
/// conservatively using their bounds:
/// - `a_j > 0`: uses finite `lower[j]`, adding `-a_j * lower[j]` to `capacity`.
/// - `a_j < 0`: uses finite `upper[j]`, adding `-a_j * upper[j]` to `capacity`.
///
/// Negative coefficients on binary variables are complemented (`y = 1 - x`).
/// Returns `None` if any non-binary variable lacks the required finite bound,
/// if fewer than `min_terms` binary terms remain, or if numerical magnitudes are unsafe.
pub(crate) fn reduce_row_to_knapsack(
    cols: &[u32],
    vals: &[f64],
    sign: f64,
    rhs: f64,
    mip: &MipProblem,
    lower: &[f64],
    upper: &[f64],
    x_lp: &[f64],
    min_terms: usize,
) -> Option<ReducedKnapsack> {
    if !rhs.is_finite() || cols.len() < min_terms {
        return None;
    }

    let mut capacity = rhs;
    let mut mag_accum = rhs.abs();
    let mut terms = Vec::with_capacity(cols.len());

    for (&col_u32, &raw_a) in cols.iter().zip(vals.iter()) {
        let a = sign * raw_a;
        if a == 0.0 {
            continue;
        }
        let j = col_u32 as usize;
        let lb = lower[j];
        let ub = upper[j];

        if is_unfixed_binary(mip.var_types[j], lb, ub) {
            if a.abs() <= ZERO_TOL {
                // Conservatively absorb tiny binary coeff over [0, 1] without dropping silently:
                // a > 0 => a * x >= 0 (relax by dropping); a < 0 => a * x >= a (shift capacity).
                if a < 0.0 {
                    let w = -a;
                    capacity += w;
                    mag_accum += w;
                }
                continue;
            }
            let xj = x_lp[j].clamp(0.0, 1.0);
            if a > 0.0 {
                terms.push(KnapsackTerm {
                    col: col_u32,
                    weight: a,
                    complemented: false,
                    y_val: xj,
                });
                mag_accum += a;
            } else {
                // a < 0: a * x = a * (1 - y) = a + (-a) * y  =>  (-a) * y <= rhs - a
                let w = -a;
                capacity += w;
                mag_accum += w;
                terms.push(KnapsackTerm {
                    col: col_u32,
                    weight: w,
                    complemented: true,
                    y_val: (1.0 - xj).clamp(0.0, 1.0),
                });
            }
        } else {
            // Conservatively absorb non-binary or fixed variable (NEVER skip nonzero coeff!):
            // rest <= b - a * x <= b - min_{x in [lb, ub]} (a * x)
            if a > 0.0 {
                if !lb.is_finite() {
                    return None;
                }
                let shift = a * lb;
                if !shift.is_finite() {
                    return None;
                }
                capacity -= shift;
                mag_accum += shift.abs();
            } else {
                if !ub.is_finite() {
                    return None;
                }
                let shift = a * ub;
                if !shift.is_finite() {
                    return None;
                }
                capacity -= shift;
                mag_accum += shift.abs();
            }
        }
    }

    if terms.len() < min_terms || !capacity.is_finite() {
        return None;
    }

    // Conservative tolerance scaled to accumulated magnitudes so rounding error
    // can never manufacture an invalid cover or conflict.
    let eps = 1e-7 * (1.0 + capacity.abs() + mag_accum);

    // If capacity is strictly negative beyond eps, the row is infeasible on binary vars;
    // skip cut generation here rather than emitting degenerate cuts.
    if capacity < -eps {
        return None;
    }
    let capacity = capacity.max(0.0);

    Some(ReducedKnapsack {
        terms,
        capacity,
        eps,
    })
}
