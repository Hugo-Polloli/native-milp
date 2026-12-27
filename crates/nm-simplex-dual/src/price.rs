//! Roofline-optimized Dense PRICE kernels (`a_signed = sign_leave * rho_p^T N`).
//!
//! Two outer-dispatched AVX-512F+FMA kernels (with scalar fallback):
//! 1. **L1D-Resident CSC Dot (`price_dense_csc_l1`)**: when `rho_p` is dense, `m <= 4096`,
//!    `n >= 2 * m`, and no cuts are active (`air05`, `eil33-2`, `mod010`, `dano3_3`, `ta1-UUM`),
//!    keeps `signed_rho` (`<= 32 KiB`) hot in L1D, skips all `m` basic columns once per column,
//!    computes 4x-unrolled FMA dots (`vfmadd231sd`), and streams `pivot_row_dense` sequentially!
//! 2. **Branchless CSR Scatter (`price_dense_csr_branchless`)**: when `rho_p` is partially sparse
//!    or cuts are active, removes the inner `if var_status[c] != Basic` branch across all `nnz`,
//!    runs 4x-unrolled FMA scatter, and zeroes only the `m` basic entries afterwards.

use nm_core::BasisStatus;
use nm_simd::{SimdLevel, detected_level};

use crate::model::DynamicMatrix;

/// Computes `pivot_row_dense[v] = sign_leave * (rho_p^T A_bar[:, v])` for all non-basic `v`
/// (and `0.0` for all basic `v`), choosing automatically between L1D-resident CSC dot and
/// branchless CSR scatter.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn compute_dense_pivot_row(
    m: usize,
    n: usize,
    sign_leave: f64,
    rho_vals: &[f64],
    rho_is_sparse: bool,
    rho_indices: &[u32],
    mat: &DynamicMatrix,
    basic_vars: &[u32],
    var_status: &[BasisStatus],
    signed_rho_scratch: &mut [f64],
    pivot_row_dense: &mut [f64],
) {
    // Use L1D-resident CSC dot when rho is dense, fits in L1D (m <= 4096), matrix is wide,
    // and no active cuts complicate column slices.
    if !rho_is_sparse && m <= 4096 && n >= 2 * m && !mat.has_cuts() {
        price_dense_csc_l1(
            m,
            n,
            sign_leave,
            rho_vals,
            mat,
            var_status,
            signed_rho_scratch,
            pivot_row_dense,
        );
    } else {
        price_dense_csr_branchless(
            m,
            n,
            sign_leave,
            rho_vals,
            rho_is_sparse,
            rho_indices,
            mat,
            basic_vars,
            var_status,
            pivot_row_dense,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn price_dense_csc_l1(
    m: usize,
    n: usize,
    sign_leave: f64,
    rho_vals: &[f64],
    mat: &DynamicMatrix,
    var_status: &[BasisStatus],
    signed_rho: &mut [f64],
    pivot_row_dense: &mut [f64],
) {
    assert!(rho_vals.len() >= m, "price_dense_csc_l1: rho_vals too short");
    assert!(signed_rho.len() >= m, "price_dense_csc_l1: signed_rho too short");
    assert!(var_status.len() >= n + m, "price_dense_csc_l1: var_status too short");
    assert!(pivot_row_dense.len() >= n + m, "price_dense_csc_l1: pivot_row_dense too short");
    assert!(mat.col_ptr.len() > n, "price_dense_csc_l1: col_ptr too short");

    for r in 0..m {
        signed_rho[r] = sign_leave * rho_vals[r];
    }

    #[cfg(target_arch = "x86_64")]
    if detected_level() == SimdLevel::Avx512 {
        unsafe {
            csc_dot_all_avx512(
                n,
                mat.col_ptr.as_ptr(),
                mat.csc_row.as_ptr(),
                mat.csc_val.as_ptr(),
                signed_rho.as_ptr(),
                var_status.as_ptr(),
                pivot_row_dense.as_mut_ptr(),
            );
        }
        fill_logicals(m, n, signed_rho, var_status, pivot_row_dense);
        return;
    }

    unsafe {
        csc_dot_all_scalar(
            n,
            mat.col_ptr.as_ptr(),
            mat.csc_row.as_ptr(),
            mat.csc_val.as_ptr(),
            signed_rho.as_ptr(),
            var_status.as_ptr(),
            pivot_row_dense.as_mut_ptr(),
        );
    }
    fill_logicals(m, n, signed_rho, var_status, pivot_row_dense);
}

#[inline(always)]
fn fill_logicals(
    m: usize,
    n: usize,
    signed_rho: &[f64],
    var_status: &[BasisStatus],
    pivot_row_dense: &mut [f64],
) {
    for i in 0..m {
        let log_v = n + i;
        pivot_row_dense[log_v] = if var_status[log_v] == BasisStatus::Basic {
            0.0
        } else {
            -signed_rho[i]
        };
    }
}

macro_rules! def_csc_dot_all {
    ($name:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            n: usize,
            col_ptr: *const usize,
            csc_row: *const u32,
            csc_val: *const f64,
            srho: *const f64,
            var_status: *const BasisStatus,
            out: *mut f64,
        ) {
            unsafe {
                for j in 0..n {
                    if *var_status.add(j) == BasisStatus::Basic {
                        *out.add(j) = 0.0;
                        continue;
                    }
                    let s = *col_ptr.add(j);
                    let e = *col_ptr.add(j + 1);
                    let len = e - s;
                    let pi = csc_row.add(s);
                    let pv = csc_val.add(s);
                    let mut s0 = 0.0f64;
                    let mut s1 = 0.0f64;
                    let mut s2 = 0.0f64;
                    let mut s3 = 0.0f64;
                    let mut k = 0usize;
                    while k + 4 <= len {
                        let r0 = *pi.add(k) as usize;
                        let r1 = *pi.add(k + 1) as usize;
                        let r2 = *pi.add(k + 2) as usize;
                        let r3 = *pi.add(k + 3) as usize;
                        s0 = (*pv.add(k)).mul_add(*srho.add(r0), s0);
                        s1 = (*pv.add(k + 1)).mul_add(*srho.add(r1), s1);
                        s2 = (*pv.add(k + 2)).mul_add(*srho.add(r2), s2);
                        s3 = (*pv.add(k + 3)).mul_add(*srho.add(r3), s3);
                        k += 4;
                    }
                    let mut sum = (s0 + s1) + (s2 + s3);
                    while k < len {
                        let r0 = *pi.add(k) as usize;
                        sum = (*pv.add(k)).mul_add(*srho.add(r0), sum);
                        k += 1;
                    }
                    *out.add(j) = sum;
                }
            }
        }
    };
}

def_csc_dot_all!(csc_dot_all_scalar);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn csc_dot_all_avx512(
    n: usize,
    col_ptr: *const usize,
    csc_row: *const u32,
    csc_val: *const f64,
    srho: *const f64,
    var_status: *const BasisStatus,
    out: *mut f64,
) {
    use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_load_sd, _mm_setzero_pd};
    unsafe {
        for j in 0..n {
            if *var_status.add(j) == BasisStatus::Basic {
                *out.add(j) = 0.0;
                continue;
            }
            let s = *col_ptr.add(j);
            let e = *col_ptr.add(j + 1);
            let len = e - s;
            let pi = csc_row.add(s);
            let pv = csc_val.add(s);
            // Explicit scalar FMA (_mm_fmadd_sd) prevents LLVM's SLP vectorizer under
            // -C target-cpu=native (Zen 5) from emitting microcoded vgatherdpd!
            let mut s0 = _mm_setzero_pd();
            let mut s1 = _mm_setzero_pd();
            let mut s2 = _mm_setzero_pd();
            let mut s3 = _mm_setzero_pd();
            let mut k = 0usize;
            while k + 4 <= len {
                let r0 = *pi.add(k) as usize;
                let r1 = *pi.add(k + 1) as usize;
                let r2 = *pi.add(k + 2) as usize;
                let r3 = *pi.add(k + 3) as usize;
                s0 = _mm_fmadd_sd(_mm_load_sd(pv.add(k)), _mm_load_sd(srho.add(r0)), s0);
                s1 = _mm_fmadd_sd(_mm_load_sd(pv.add(k + 1)), _mm_load_sd(srho.add(r1)), s1);
                s2 = _mm_fmadd_sd(_mm_load_sd(pv.add(k + 2)), _mm_load_sd(srho.add(r2)), s2);
                s3 = _mm_fmadd_sd(_mm_load_sd(pv.add(k + 3)), _mm_load_sd(srho.add(r3)), s3);
                k += 4;
            }
            let mut sum = (_mm_cvtsd_f64(s0) + _mm_cvtsd_f64(s1))
                + (_mm_cvtsd_f64(s2) + _mm_cvtsd_f64(s3));
            while k < len {
                let r0 = *pi.add(k) as usize;
                sum = (*pv.add(k)).mul_add(*srho.add(r0), sum);
                k += 1;
            }
            *out.add(j) = sum;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn price_dense_csr_branchless(
    m: usize,
    n: usize,
    sign_leave: f64,
    rho_vals: &[f64],
    rho_is_sparse: bool,
    rho_indices: &[u32],
    mat: &DynamicMatrix,
    basic_vars: &[u32],
    var_status: &[BasisStatus],
    pivot_row_dense: &mut [f64],
) {
    assert!(rho_vals.len() >= m, "price_dense_csr_branchless: rho_vals too short");
    assert!(var_status.len() >= n + m, "price_dense_csr_branchless: var_status too short");
    assert!(pivot_row_dense.len() >= n + m, "price_dense_csr_branchless: pivot_row_dense too short");
    assert!(mat.row_ptr.len() > m, "price_dense_csr_branchless: row_ptr too short");
    pivot_row_dense.fill(0.0);

    #[cfg(target_arch = "x86_64")]
    if detected_level() == SimdLevel::Avx512 {
        unsafe {
            if rho_is_sparse {
                csr_scatter_sparse_rho_avx512(
                    n,
                    sign_leave,
                    rho_vals.as_ptr(),
                    rho_indices,
                    mat.row_ptr.as_ptr(),
                    mat.csr_col.as_ptr(),
                    mat.csr_val.as_ptr(),
                    var_status.as_ptr(),
                    pivot_row_dense.as_mut_ptr(),
                );
            } else {
                csr_scatter_dense_rho_avx512(
                    m,
                    n,
                    sign_leave,
                    rho_vals.as_ptr(),
                    mat.row_ptr.as_ptr(),
                    mat.csr_col.as_ptr(),
                    mat.csr_val.as_ptr(),
                    var_status.as_ptr(),
                    pivot_row_dense.as_mut_ptr(),
                );
            }
        }
        // Clear the m basic entries once at the end (eliminates O(nnz) inner branches!).
        for &bv in basic_vars {
            pivot_row_dense[bv as usize] = 0.0;
        }
        return;
    }

    unsafe {
        if rho_is_sparse {
            csr_scatter_sparse_rho_scalar(
                n,
                sign_leave,
                rho_vals.as_ptr(),
                rho_indices,
                mat.row_ptr.as_ptr(),
                mat.csr_col.as_ptr(),
                mat.csr_val.as_ptr(),
                var_status.as_ptr(),
                pivot_row_dense.as_mut_ptr(),
            );
        } else {
            csr_scatter_dense_rho_scalar(
                m,
                n,
                sign_leave,
                rho_vals.as_ptr(),
                mat.row_ptr.as_ptr(),
                mat.csr_col.as_ptr(),
                mat.csr_val.as_ptr(),
                var_status.as_ptr(),
                pivot_row_dense.as_mut_ptr(),
            );
        }
    }
    for &bv in basic_vars {
        pivot_row_dense[bv as usize] = 0.0;
    }
}

macro_rules! def_csr_scatter_kernels {
    ($dense_name:ident, $sparse_name:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $dense_name(
            m: usize,
            n: usize,
            sign_leave: f64,
            rho_vals: *const f64,
            row_ptr: *const usize,
            csr_col: *const u32,
            csr_val: *const f64,
            var_status: *const BasisStatus,
            out: *mut f64,
        ) {
            unsafe {
                for r in 0..m {
                    let w = sign_leave * *rho_vals.add(r);
                    if w == 0.0 {
                        continue;
                    }
                    let log_v = n + r;
                    if *var_status.add(log_v) != BasisStatus::Basic {
                        *out.add(log_v) = -w;
                    }
                    let s = *row_ptr.add(r);
                    let e = *row_ptr.add(r + 1);
                    let len = e - s;
                    let pc = csr_col.add(s);
                    let pv = csr_val.add(s);
                    let mut k = 0usize;
                    while k + 4 <= len {
                        let c0 = *pc.add(k) as usize;
                        let c1 = *pc.add(k + 1) as usize;
                        let c2 = *pc.add(k + 2) as usize;
                        let c3 = *pc.add(k + 3) as usize;
                        *out.add(c0) = w.mul_add(*pv.add(k), *out.add(c0));
                        *out.add(c1) = w.mul_add(*pv.add(k + 1), *out.add(c1));
                        *out.add(c2) = w.mul_add(*pv.add(k + 2), *out.add(c2));
                        *out.add(c3) = w.mul_add(*pv.add(k + 3), *out.add(c3));
                        k += 4;
                    }
                    while k < len {
                        let c0 = *pc.add(k) as usize;
                        *out.add(c0) = w.mul_add(*pv.add(k), *out.add(c0));
                        k += 1;
                    }
                }
            }
        }

        $(#[$attr])*
        unsafe fn $sparse_name(
            n: usize,
            sign_leave: f64,
            rho_vals: *const f64,
            rho_indices: &[u32],
            row_ptr: *const usize,
            csr_col: *const u32,
            csr_val: *const f64,
            var_status: *const BasisStatus,
            out: *mut f64,
        ) {
            unsafe {
                for &r_u32 in rho_indices {
                    let r = r_u32 as usize;
                    let w = sign_leave * *rho_vals.add(r);
                    if w == 0.0 {
                        continue;
                    }
                    let log_v = n + r;
                    if *var_status.add(log_v) != BasisStatus::Basic {
                        *out.add(log_v) = -w;
                    }
                    let s = *row_ptr.add(r);
                    let e = *row_ptr.add(r + 1);
                    let len = e - s;
                    let pc = csr_col.add(s);
                    let pv = csr_val.add(s);
                    let mut k = 0usize;
                    while k + 4 <= len {
                        let c0 = *pc.add(k) as usize;
                        let c1 = *pc.add(k + 1) as usize;
                        let c2 = *pc.add(k + 2) as usize;
                        let c3 = *pc.add(k + 3) as usize;
                        *out.add(c0) = w.mul_add(*pv.add(k), *out.add(c0));
                        *out.add(c1) = w.mul_add(*pv.add(k + 1), *out.add(c1));
                        *out.add(c2) = w.mul_add(*pv.add(k + 2), *out.add(c2));
                        *out.add(c3) = w.mul_add(*pv.add(k + 3), *out.add(c3));
                        k += 4;
                    }
                    while k < len {
                        let c0 = *pc.add(k) as usize;
                        *out.add(c0) = w.mul_add(*pv.add(k), *out.add(c0));
                        k += 1;
                    }
                }
            }
        }
    };
}

def_csr_scatter_kernels!(csr_scatter_dense_rho_scalar, csr_scatter_sparse_rho_scalar);

#[cfg(target_arch = "x86_64")]
def_csr_scatter_kernels!(
    csr_scatter_dense_rho_avx512,
    csr_scatter_sparse_rho_avx512,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
