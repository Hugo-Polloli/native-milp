//! Pure-Rust scalar reference implementations for all nm-simd microkernels.
//!
//! Every SIMD kernel in `avx2` and `avx512` is validated against this module.

use crate::{FLAG_AT_LOWER, FLAG_AT_UPPER, RatioTestResult, WEIGHT_FLOOR};

/// Dense dot product `sum_i a[i] * b[i]`.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_f64: slice length mismatch");
    let n = a.len();
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let chunks = n / 4;
    let mut i = 0;
    for _ in 0..chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Dense AXPY: `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "axpy_f64: slice length mismatch");
    if alpha == 0.0 {
        return;
    }
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Sparse-dense dot product `sum_k values[k] * dense[indices[k]]`.
#[inline]
pub fn sparse_dot_f64(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    assert_eq!(
        indices.len(),
        values.len(),
        "sparse_dot_f64: indices/values length mismatch"
    );
    let n = indices.len();
    let dlen = dense.len();
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut k = 0;
    while k + 4 <= n {
        let i0 = indices[k] as usize;
        let i1 = indices[k + 1] as usize;
        let i2 = indices[k + 2] as usize;
        let i3 = indices[k + 3] as usize;
        assert!(
            i0 < dlen && i1 < dlen && i2 < dlen && i3 < dlen,
            "sparse_dot_f64: index out of bounds"
        );
        // SAFETY: all 4 indices checked < dense.len() above.
        unsafe {
            s0 += values[k] * *dense.get_unchecked(i0);
            s1 += values[k + 1] * *dense.get_unchecked(i1);
            s2 += values[k + 2] * *dense.get_unchecked(i2);
            s3 += values[k + 3] * *dense.get_unchecked(i3);
        }
        k += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while k < n {
        let idx = indices[k] as usize;
        sum += values[k] * dense[idx];
        k += 1;
    }
    sum
}

/// Sparse AXPY: `dense[indices[k]] += alpha * values[k]`.
#[inline]
pub fn sparse_axpy_f64(alpha: f64, indices: &[u32], values: &[f64], dense: &mut [f64]) {
    assert_eq!(
        indices.len(),
        values.len(),
        "sparse_axpy_f64: indices/values length mismatch"
    );
    if alpha == 0.0 {
        return;
    }
    for (&idx, &val) in indices.iter().zip(values.iter()) {
        dense[idx as usize] += alpha * val;
    }
}

/// Dual simplex steepest-edge pricing scan.
///
/// Finds the row `i` with `infeas = max(lower[i] - primal[i], primal[i] - upper[i]) > tol`
/// that maximizes `score = (infeas * infeas) / weights[i].max(WEIGHT_FLOOR)`.
/// Ties are broken by smallest index.
#[inline]
pub fn price_dual_steepest(
    primal: &[f64],
    lower: &[f64],
    upper: &[f64],
    weights: &[f64],
    tol: f64,
) -> Option<(usize, f64)> {
    let n = primal.len();
    assert_eq!(lower.len(), n, "price_dual_steepest: lower length mismatch");
    assert_eq!(upper.len(), n, "price_dual_steepest: upper length mismatch");
    assert_eq!(
        weights.len(),
        n,
        "price_dual_steepest: weights length mismatch"
    );

    let mut best_idx = usize::MAX;
    let mut best_score = -1.0f64;

    for i in 0..n {
        let x = primal[i];
        let below = lower[i] - x;
        let above = x - upper[i];
        let infeas = if below > above { below } else { above };
        if infeas > tol {
            let w = if weights[i] > WEIGHT_FLOOR {
                weights[i]
            } else {
                WEIGHT_FLOOR
            };
            let score = (infeas * infeas) / w;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
    }

    if best_idx == usize::MAX {
        None
    } else {
        Some((best_idx, best_score))
    }
}

/// Dual simplex two-pass Harris ratio test (dense).
///
/// Eligible entries:
/// - `(flags[j] & FLAG_AT_LOWER) != 0 && alpha[j] > piv_tol`: `slack = reduced_costs[j]`, `abs_a = alpha[j]`
/// - `(flags[j] & FLAG_AT_UPPER) != 0 && alpha[j] < -piv_tol`: `slack = -reduced_costs[j]`, `abs_a = -alpha[j]`
///
/// Pass 1 computes `theta_max = min_j { (slack_j + dual_tol).max(0.0) / abs_a_j }`.
/// Pass 2 picks eligible `j` with `slack_j <= theta_max * abs_a_j` maximizing `abs_a_j`.
#[inline]
pub fn ratio_test_dense(
    reduced_costs: &[f64],
    alpha: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    let n = reduced_costs.len();
    assert_eq!(alpha.len(), n, "ratio_test_dense: alpha length mismatch");
    assert_eq!(flags.len(), n, "ratio_test_dense: flags length mismatch");

    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;

    // Pass 1: Harris relaxed upper bound on dual step.
    for j in 0..n {
        let f = flags[j];
        if f == 0 {
            continue;
        }
        let a = alpha[j];
        let (eligible, slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (true, reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (true, -reduced_costs[j], -a)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible {
            let num = (slack + dual_tol).max(0.0);
            let ratio = num / abs_a;
            if ratio < theta_max {
                theta_max = ratio;
                min_idx = j;
            }
        }
    }

    if min_idx == usize::MAX {
        return None;
    }

    // Pass 2: pick largest |alpha[j]| among candidates within Harris bound.
    let mut best_idx = usize::MAX;
    let mut best_abs_a = -1.0f64;

    for j in 0..n {
        let f = flags[j];
        if f == 0 {
            continue;
        }
        let a = alpha[j];
        let (eligible, slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (true, reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (true, -reduced_costs[j], -a)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible && slack <= theta_max * abs_a && abs_a > best_abs_a {
            best_abs_a = abs_a;
            best_idx = j;
        }
    }

    if best_idx == usize::MAX {
        best_idx = min_idx;
    }

    let piv = alpha[best_idx];
    let slack = if piv > 0.0 {
        reduced_costs[best_idx]
    } else {
        -reduced_costs[best_idx]
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_idx,
        step,
        pivot: piv,
        theta_max,
    })
}

/// Dual simplex two-pass Harris ratio test (sparse pivot row).
#[inline]
pub fn ratio_test_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    assert_eq!(
        indices.len(),
        alpha_values.len(),
        "ratio_test_sparse: indices/alpha_values length mismatch"
    );
    assert_eq!(
        reduced_costs.len(),
        flags.len(),
        "ratio_test_sparse: reduced_costs/flags length mismatch"
    );

    let nnz = indices.len();
    let mut theta_max = f64::INFINITY;
    let mut min_k = usize::MAX;

    for k in 0..nnz {
        let j = indices[k] as usize;
        let f = flags[j];
        if f == 0 {
            continue;
        }
        let a = alpha_values[k];
        let (eligible, slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (true, reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (true, -reduced_costs[j], -a)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible {
            let num = (slack + dual_tol).max(0.0);
            let ratio = num / abs_a;
            if ratio < theta_max {
                theta_max = ratio;
                min_k = k;
            }
        }
    }

    if min_k == usize::MAX {
        return None;
    }

    let mut best_k = usize::MAX;
    let mut best_abs_a = -1.0f64;

    for k in 0..nnz {
        let j = indices[k] as usize;
        let f = flags[j];
        if f == 0 {
            continue;
        }
        let a = alpha_values[k];
        let (eligible, slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (true, reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (true, -reduced_costs[j], -a)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible && slack <= theta_max * abs_a && abs_a > best_abs_a {
            best_abs_a = abs_a;
            best_k = k;
        }
    }

    if best_k == usize::MAX {
        best_k = min_k;
    }

    let best_col = indices[best_k] as usize;
    let piv = alpha_values[best_k];
    let slack = if piv > 0.0 {
        reduced_costs[best_col]
    } else {
        -reduced_costs[best_col]
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_col,
        step,
        pivot: piv,
        theta_max,
    })
}

/// Primal simplex two-pass Harris ratio test (dense).
///
/// For `x_new = primal - theta * direction`:
/// - `direction[i] > piv_tol` and `lower[i].is_finite()`: hits lower bound, `slack = primal[i] - lower[i]`.
/// - `direction[i] < -piv_tol` and `upper[i].is_finite()`: hits upper bound, `slack = upper[i] - primal[i]`.
#[inline]
pub fn primal_ratio_test_dense(
    primal: &[f64],
    lower: &[f64],
    upper: &[f64],
    direction: &[f64],
    piv_tol: f64,
    feas_tol: f64,
) -> Option<RatioTestResult> {
    let n = primal.len();
    assert_eq!(lower.len(), n, "primal_ratio_test_dense: lower mismatch");
    assert_eq!(upper.len(), n, "primal_ratio_test_dense: upper mismatch");
    assert_eq!(
        direction.len(),
        n,
        "primal_ratio_test_dense: direction mismatch"
    );

    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;

    for i in 0..n {
        let d = direction[i];
        let (eligible, slack, abs_d) = if d > piv_tol && lower[i].is_finite() {
            (true, primal[i] - lower[i], d)
        } else if d < -piv_tol && upper[i].is_finite() {
            (true, upper[i] - primal[i], -d)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible {
            let ratio = (slack + feas_tol).max(0.0) / abs_d;
            if ratio < theta_max {
                theta_max = ratio;
                min_idx = i;
            }
        }
    }

    if min_idx == usize::MAX {
        return None;
    }

    let mut best_idx = usize::MAX;
    let mut best_abs_d = -1.0f64;

    for i in 0..n {
        let d = direction[i];
        let (eligible, slack, abs_d) = if d > piv_tol && lower[i].is_finite() {
            (true, primal[i] - lower[i], d)
        } else if d < -piv_tol && upper[i].is_finite() {
            (true, upper[i] - primal[i], -d)
        } else {
            (false, 0.0, 0.0)
        };
        if eligible && slack <= theta_max * abs_d && abs_d > best_abs_d {
            best_abs_d = abs_d;
            best_idx = i;
        }
    }

    if best_idx == usize::MAX {
        best_idx = min_idx;
    }

    let piv = direction[best_idx];
    let slack = if piv > 0.0 {
        primal[best_idx] - lower[best_idx]
    } else {
        upper[best_idx] - primal[best_idx]
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_idx,
        step,
        pivot: piv,
        theta_max,
    })
}

/// Dense reduced-cost update: `reduced_costs[j] -= step * pivot_row[j]`.
#[inline]
pub fn update_reduced_costs_dense(reduced_costs: &mut [f64], pivot_row: &[f64], step: f64) {
    assert_eq!(
        reduced_costs.len(),
        pivot_row.len(),
        "update_reduced_costs_dense: slice length mismatch"
    );
    if step == 0.0 {
        return;
    }
    for (rc, &a) in reduced_costs.iter_mut().zip(pivot_row.iter()) {
        *rc -= step * a;
    }
}

/// Sparse reduced-cost update: `reduced_costs[indices[k]] -= step * alpha_values[k]`.
#[inline]
pub fn update_reduced_costs_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    reduced_costs: &mut [f64],
    step: f64,
) {
    assert_eq!(
        indices.len(),
        alpha_values.len(),
        "update_reduced_costs_sparse: indices/alpha_values length mismatch"
    );
    if step == 0.0 {
        return;
    }
    for (&idx, &a) in indices.iter().zip(alpha_values.iter()) {
        reduced_costs[idx as usize] -= step * a;
    }
}

/// Dual steepest-edge (Forrest-Goldfarb) dense weight update.
///
/// For `i != pivot_row`:
///   `r_i = alpha_col[i] / pivot_val`
///   `weights[i] = max(min_weight, weights[i] - 2 * r_i * tau[i] + r_i^2 * rho_p_norm2)`
/// For `i == pivot_row`:
///   `weights[pivot_row] = max(min_weight, rho_p_norm2 / (pivot_val * pivot_val))`
#[inline]
pub fn update_dse_weights_dense(
    weights: &mut [f64],
    tau: &[f64],
    alpha_col: &[f64],
    pivot_row: usize,
    pivot_val: f64,
    rho_p_norm2: f64,
    min_weight: f64,
) {
    let m = weights.len();
    assert_eq!(tau.len(), m, "update_dse_weights_dense: tau length mismatch");
    assert_eq!(
        alpha_col.len(),
        m,
        "update_dse_weights_dense: alpha_col length mismatch"
    );
    assert!(
        pivot_row < m,
        "update_dse_weights_dense: pivot_row out of bounds"
    );

    let inv_piv = 1.0 / pivot_val;
    let two_inv_piv = 2.0 * inv_piv;
    let piv_scale = rho_p_norm2 * inv_piv * inv_piv;

    for i in 0..m {
        let a = alpha_col[i];
        let updated = weights[i] - (two_inv_piv * a) * tau[i] + (a * a) * piv_scale;
        weights[i] = if updated > min_weight {
            updated
        } else {
            min_weight
        };
    }

    weights[pivot_row] = if piv_scale > min_weight {
        piv_scale
    } else {
        min_weight
    };
}

/// Dual steepest-edge sparse weight update (only rows with nonzero `alpha_col`).
#[inline]
pub fn update_dse_weights_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    tau: &[f64],
    weights: &mut [f64],
    pivot_row: usize,
    pivot_val: f64,
    rho_p_norm2: f64,
    min_weight: f64,
) {
    assert_eq!(
        indices.len(),
        alpha_values.len(),
        "update_dse_weights_sparse: indices/alpha_values length mismatch"
    );
    assert_eq!(
        tau.len(),
        weights.len(),
        "update_dse_weights_sparse: tau/weights length mismatch"
    );
    assert!(
        pivot_row < weights.len(),
        "update_dse_weights_sparse: pivot_row out of bounds"
    );

    let inv_piv = 1.0 / pivot_val;
    let two_inv_piv = 2.0 * inv_piv;
    let piv_scale = rho_p_norm2 * inv_piv * inv_piv;

    for (&idx, &a) in indices.iter().zip(alpha_values.iter()) {
        let i = idx as usize;
        if i == pivot_row {
            continue;
        }
        let updated = weights[i] - (two_inv_piv * a) * tau[i] + (a * a) * piv_scale;
        weights[i] = if updated > min_weight {
            updated
        } else {
            min_weight
        };
    }

    weights[pivot_row] = if piv_scale > min_weight {
        piv_scale
    } else {
        min_weight
    };
}

/// Devex dense weight update.
///
/// For `i != pivot_row`: `weights[i] = max(weights[i], (alpha_col[i] / pivot_val)^2 * pivot_weight)`
/// For `i == pivot_row`: `weights[pivot_row] = max(min_weight, pivot_weight / (pivot_val * pivot_val))`
#[inline]
pub fn update_devex_weights_dense(
    weights: &mut [f64],
    alpha_col: &[f64],
    pivot_row: usize,
    pivot_val: f64,
    pivot_weight: f64,
    min_weight: f64,
) {
    let m = weights.len();
    assert_eq!(
        alpha_col.len(),
        m,
        "update_devex_weights_dense: alpha_col length mismatch"
    );
    assert!(
        pivot_row < m,
        "update_devex_weights_dense: pivot_row out of bounds"
    );

    let inv_piv = 1.0 / pivot_val;
    let scale = pivot_weight * inv_piv * inv_piv;

    for i in 0..m {
        let a = alpha_col[i];
        let cand = (a * a) * scale;
        let w = if weights[i] > cand { weights[i] } else { cand };
        weights[i] = if w > min_weight { w } else { min_weight };
    }

    weights[pivot_row] = if scale > min_weight { scale } else { min_weight };
}

/// Devex sparse weight update.
#[inline]
pub fn update_devex_weights_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    weights: &mut [f64],
    pivot_row: usize,
    pivot_val: f64,
    pivot_weight: f64,
    min_weight: f64,
) {
    assert_eq!(
        indices.len(),
        alpha_values.len(),
        "update_devex_weights_sparse: indices/alpha_values length mismatch"
    );
    assert!(
        pivot_row < weights.len(),
        "update_devex_weights_sparse: pivot_row out of bounds"
    );

    let inv_piv = 1.0 / pivot_val;
    let scale = pivot_weight * inv_piv * inv_piv;

    for (&idx, &a) in indices.iter().zip(alpha_values.iter()) {
        let i = idx as usize;
        if i == pivot_row {
            continue;
        }
        let cand = (a * a) * scale;
        let w = if weights[i] > cand { weights[i] } else { cand };
        weights[i] = if w > min_weight { w } else { min_weight };
    }

    weights[pivot_row] = if scale > min_weight { scale } else { min_weight };
}

/// Scalar 8x8 DGEMM microkernel: `C[0..8, 0..8] = beta * C + alpha * A_packed * B_packed`.
///
/// - `a_packed`: column-major by K-panel (`a_packed[p * 8 + r] = A[r, p]`), len >= `8 * k`.
/// - `b_packed`: row-major by K-panel (`b_packed[p * 8 + j] = B[p, j]`), len >= `8 * k`.
/// - `c`: row-major with leading dimension `ldc >= 8`.
#[inline]
pub fn dgemm_microkernel_8x8(
    k: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    assert!(ldc >= 8, "dgemm_microkernel_8x8: ldc < 8");
    assert!(a_packed.len() >= k * 8, "dgemm_microkernel_8x8: a_packed too short");
    assert!(b_packed.len() >= k * 8, "dgemm_microkernel_8x8: b_packed too short");
    assert!(c.len() >= 7 * ldc + 8, "dgemm_microkernel_8x8: c too short");

    let mut acc = [[0.0f64; 8]; 8];
    for p in 0..k {
        let ap = &a_packed[p * 8..p * 8 + 8];
        let bp = &b_packed[p * 8..p * 8 + 8];
        for r in 0..8 {
            let ar = ap[r];
            for j in 0..8 {
                acc[r][j] += ar * bp[j];
            }
        }
    }

    if beta == 0.0 {
        for r in 0..8 {
            let row = &mut c[r * ldc..r * ldc + 8];
            for j in 0..8 {
                row[j] = alpha * acc[r][j];
            }
        }
    } else {
        for r in 0..8 {
            let row = &mut c[r * ldc..r * ldc + 8];
            for j in 0..8 {
                row[j] = beta * row[j] + alpha * acc[r][j];
            }
        }
    }
}
