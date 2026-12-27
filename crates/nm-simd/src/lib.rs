//! `nm-simd`: Zero-dependency AVX-512, AVX2, and scalar SIMD microkernels for `native-milp`.
//!
//! Runtime CPU dispatch selects the fastest supported backend (`Avx512` -> `Avx2` -> `Scalar`)
//! via a cached `OnceLock` check using `is_x86_feature_detected!`.
//! All public functions are safe Rust with strict bounds validation.

pub mod gemm;
pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;
#[cfg(target_arch = "x86_64")]
pub mod avx512;

#[cfg(test)]
mod tests;

use std::sync::OnceLock;

/// Minimum steepest-edge / Devex weight floor to prevent division by zero.
pub const WEIGHT_FLOOR: f64 = 1e-12;

/// Ratio-test variable bound flags (bitmask stored as `u8` per column).
pub const FLAG_NONE: u8 = 0;
/// Nonbasic at lower bound (dual reduced cost >= 0, eligible when `alpha > piv_tol`).
pub const FLAG_AT_LOWER: u8 = 1;
/// Nonbasic at upper bound (dual reduced cost <= 0, eligible when `alpha < -piv_tol`).
pub const FLAG_AT_UPPER: u8 = 2;
/// Free variable (eligible for both `alpha > piv_tol` and `alpha < -piv_tol`).
pub const FLAG_FREE: u8 = FLAG_AT_LOWER | FLAG_AT_UPPER;

/// Detected SIMD execution tier at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    Scalar,
    Avx2,
    Avx512,
}

impl SimdLevel {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            SimdLevel::Scalar => "scalar",
            SimdLevel::Avx2 => "avx2+fma",
            SimdLevel::Avx512 => "avx512f+fma",
        }
    }
}

/// Result of a two-pass Harris primal or dual ratio test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatioTestResult {
    /// Winning column (dual ratio test) or row (primal ratio test) index.
    pub index: usize,
    /// Actual step length `max(0.0, slack[index] / |pivot|)`.
    pub step: f64,
    /// Signed pivot element (`alpha[index]` or `direction[index]`).
    pub pivot: f64,
    /// Pass-1 Harris relaxed upper bound on step length.
    pub theta_max: f64,
}

static DETECTED: OnceLock<SimdLevel> = OnceLock::new();

/// Returns the cached runtime SIMD level for the current CPU.
#[inline]
pub fn detected_level() -> SimdLevel {
    *DETECTED.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SimdLevel::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SimdLevel::Avx2;
            }
        }
        SimdLevel::Scalar
    })
}

/// Human-readable name of the active SIMD backend.
#[inline]
pub fn active_backend_name() -> &'static str {
    detected_level().as_str()
}

/// Dense dot product `sum_i a[i] * b[i]`.
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::dot_f64(a, b) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::dot_f64(a, b) },
        SimdLevel::Scalar => scalar::dot_f64(a, b),
    }
}

/// Dense AXPY: `y[i] += alpha * x[i]`.
#[inline]
pub fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::axpy_f64(alpha, x, y) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::axpy_f64(alpha, x, y) },
        SimdLevel::Scalar => scalar::axpy_f64(alpha, x, y),
    }
}

/// Sparse-dense dot product `sum_k values[k] * dense[indices[k]]`.
#[inline]
pub fn sparse_dot_f64(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::sparse_dot_f64(indices, values, dense) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::sparse_dot_f64(indices, values, dense) },
        SimdLevel::Scalar => scalar::sparse_dot_f64(indices, values, dense),
    }
}

/// Sparse-dense dot product explicitly using AVX-512 `vgatherdpd` when available.
#[inline]
pub fn sparse_dot_f64_gather(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::sparse_dot_f64_gather(indices, values, dense) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::sparse_dot_f64(indices, values, dense) },
        SimdLevel::Scalar => scalar::sparse_dot_f64(indices, values, dense),
    }
}

/// Sparse-dense dot product explicitly using software-pipelined loads + SIMD FMA.
#[inline]
pub fn sparse_dot_f64_pipelined(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { avx512::sparse_dot_f64_pipelined(indices, values, dense) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { avx2::sparse_dot_f64(indices, values, dense) },
        SimdLevel::Scalar => scalar::sparse_dot_f64(indices, values, dense),
    }
}

/// Sparse AXPY: `dense[indices[k]] += alpha * values[k]`.
#[inline]
pub fn sparse_axpy_f64(alpha: f64, indices: &[u32], values: &[f64], dense: &mut [f64]) {
    scalar::sparse_axpy_f64(alpha, indices, values, dense);
}

/// Dual simplex steepest-edge pricing scan.
///
/// Finds the row `i` with `infeas = max(lower[i] - primal[i], primal[i] - upper[i]) > tol`
/// that maximizes `infeas^2 / weights[i].max(WEIGHT_FLOOR)`.
#[inline]
pub fn price_dual_steepest(
    primal: &[f64],
    lower: &[f64],
    upper: &[f64],
    weights: &[f64],
    tol: f64,
) -> Option<(usize, f64)> {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::price_dual_steepest(primal, lower, upper, weights, tol)
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::price_dual_steepest(primal, lower, upper, weights, tol)
        },
        SimdLevel::Scalar => scalar::price_dual_steepest(primal, lower, upper, weights, tol),
    }
}

/// Dual simplex two-pass Harris ratio test (dense pivot row).
#[inline]
pub fn ratio_test_dense(
    reduced_costs: &[f64],
    alpha: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::ratio_test_dense(reduced_costs, alpha, flags, piv_tol, dual_tol)
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::ratio_test_dense(reduced_costs, alpha, flags, piv_tol, dual_tol)
        },
        SimdLevel::Scalar => {
            scalar::ratio_test_dense(reduced_costs, alpha, flags, piv_tol, dual_tol)
        }
    }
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
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::ratio_test_sparse(indices, alpha_values, reduced_costs, flags, piv_tol, dual_tol)
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => {
            avx2::ratio_test_sparse(indices, alpha_values, reduced_costs, flags, piv_tol, dual_tol)
        }
        SimdLevel::Scalar => {
            scalar::ratio_test_sparse(indices, alpha_values, reduced_costs, flags, piv_tol, dual_tol)
        }
    }
}

/// Primal simplex two-pass Harris ratio test (dense pivot column).
#[inline]
pub fn primal_ratio_test_dense(
    primal: &[f64],
    lower: &[f64],
    upper: &[f64],
    direction: &[f64],
    piv_tol: f64,
    feas_tol: f64,
) -> Option<RatioTestResult> {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::primal_ratio_test_dense(primal, lower, upper, direction, piv_tol, feas_tol)
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::primal_ratio_test_dense(primal, lower, upper, direction, piv_tol, feas_tol)
        },
        SimdLevel::Scalar => {
            scalar::primal_ratio_test_dense(primal, lower, upper, direction, piv_tol, feas_tol)
        }
    }
}

/// Dense reduced-cost update: `reduced_costs[j] -= step * pivot_row[j]`.
#[inline]
pub fn update_reduced_costs_dense(reduced_costs: &mut [f64], pivot_row: &[f64], step: f64) {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::update_reduced_costs_dense(reduced_costs, pivot_row, step);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::update_reduced_costs_dense(reduced_costs, pivot_row, step);
        },
        SimdLevel::Scalar => {
            scalar::update_reduced_costs_dense(reduced_costs, pivot_row, step);
        }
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
    scalar::update_reduced_costs_sparse(indices, alpha_values, reduced_costs, step);
}

/// Dual steepest-edge (Forrest-Goldfarb) dense weight update.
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
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::update_dse_weights_dense(
                weights,
                tau,
                alpha_col,
                pivot_row,
                pivot_val,
                rho_p_norm2,
                min_weight,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::update_dse_weights_dense(
                weights,
                tau,
                alpha_col,
                pivot_row,
                pivot_val,
                rho_p_norm2,
                min_weight,
            );
        },
        SimdLevel::Scalar => {
            scalar::update_dse_weights_dense(
                weights,
                tau,
                alpha_col,
                pivot_row,
                pivot_val,
                rho_p_norm2,
                min_weight,
            );
        }
    }
}

/// Dual steepest-edge sparse weight update.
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
    scalar::update_dse_weights_sparse(
        indices,
        alpha_values,
        tau,
        weights,
        pivot_row,
        pivot_val,
        rho_p_norm2,
        min_weight,
    );
}

/// Devex dense weight update.
#[inline]
pub fn update_devex_weights_dense(
    weights: &mut [f64],
    alpha_col: &[f64],
    pivot_row: usize,
    pivot_val: f64,
    pivot_weight: f64,
    min_weight: f64,
) {
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::update_devex_weights_dense(
                weights,
                alpha_col,
                pivot_row,
                pivot_val,
                pivot_weight,
                min_weight,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::update_devex_weights_dense(
                weights,
                alpha_col,
                pivot_row,
                pivot_val,
                pivot_weight,
                min_weight,
            );
        },
        SimdLevel::Scalar => {
            scalar::update_devex_weights_dense(
                weights,
                alpha_col,
                pivot_row,
                pivot_val,
                pivot_weight,
                min_weight,
            );
        }
    }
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
    scalar::update_devex_weights_sparse(
        indices,
        alpha_values,
        weights,
        pivot_row,
        pivot_val,
        pivot_weight,
        min_weight,
    );
}

pub use gemm::{
    GemmWorkspace, cholesky_lower_in_place, cholesky_lower_in_place_with_workspace,
    dgemm_microkernel_8x8, dgemm_nn, dgemm_nn_with_workspace, dsyrk_lower,
    dsyrk_lower_with_workspace,
};
