//! Runtime-dispatched AVX-512F+FMA and scalar microkernels for `nm-lu`.
//!
//! IMPORTANT: Every `#[target_feature(enable = "avx512f", enable = "fma")]` helper here
//! is marked `#[inline(always)]` and meant to be called ONLY from callers that are ALSO
//! `#[target_feature(enable = "avx512f", enable = "fma")]`, guaranteeing 100% inlining
//! with zero function-call or `vzeroupper` transition overhead in hot loops.

use nm_simd::{SimdLevel, detected_level};

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// True when the host CPU supports AVX-512F + FMA (cached once via `nm-simd`).
#[inline(always)]
pub(crate) fn has_avx512() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        detected_level() == SimdLevel::Avx512
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// =============================================================================
// 1. Sparse scatter AXPY: dense[idx[p]] -= scale * val[p] (4x-unrolled FMA)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
pub(crate) unsafe fn scatter_sub_scaled_fma(
    scale: f64,
    idx: *const u32,
    val: *const f64,
    len: usize,
    dense: *mut f64,
) {
    let neg_scale = -scale;
    unsafe {
        let mut p = 0usize;
        while p + 4 <= len {
            let i0 = *idx.add(p) as usize;
            let i1 = *idx.add(p + 1) as usize;
            let i2 = *idx.add(p + 2) as usize;
            let i3 = *idx.add(p + 3) as usize;

            let v0 = *val.add(p);
            let v1 = *val.add(p + 1);
            let v2 = *val.add(p + 2);
            let v3 = *val.add(p + 3);

            let d0 = dense.add(i0);
            let d1 = dense.add(i1);
            let d2 = dense.add(i2);
            let d3 = dense.add(i3);

            *d0 = neg_scale.mul_add(v0, *d0);
            *d1 = neg_scale.mul_add(v1, *d1);
            *d2 = neg_scale.mul_add(v2, *d2);
            *d3 = neg_scale.mul_add(v3, *d3);
            p += 4;
        }
        while p < len {
            let i = *idx.add(p) as usize;
            let d = dense.add(i);
            *d = neg_scale.mul_add(*val.add(p), *d);
            p += 1;
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn scatter_sub_scaled_scalar(
    scale: f64,
    idx: *const u32,
    val: *const f64,
    len: usize,
    dense: *mut f64,
) {
    let neg_scale = -scale;
    unsafe {
        let mut p = 0usize;
        while p + 4 <= len {
            let i0 = *idx.add(p) as usize;
            let i1 = *idx.add(p + 1) as usize;
            let i2 = *idx.add(p + 2) as usize;
            let i3 = *idx.add(p + 3) as usize;
            *dense.add(i0) += neg_scale * *val.add(p);
            *dense.add(i1) += neg_scale * *val.add(p + 1);
            *dense.add(i2) += neg_scale * *val.add(p + 2);
            *dense.add(i3) += neg_scale * *val.add(p + 3);
            p += 4;
        }
        while p < len {
            let i = *idx.add(p) as usize;
            *dense.add(i) += neg_scale * *val.add(p);
            p += 1;
        }
    }
}

// =============================================================================
// 2. Unchecked 4-accumulator FMA sparse-dense dot product (FT row-eta / PFI)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
pub(crate) unsafe fn sparse_dot_fma(
    idx: *const u32,
    val: *const f64,
    len: usize,
    dense: *const f64,
) -> f64 {
    unsafe {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut p = 0usize;
        while p + 4 <= len {
            let i0 = *idx.add(p) as usize;
            let i1 = *idx.add(p + 1) as usize;
            let i2 = *idx.add(p + 2) as usize;
            let i3 = *idx.add(p + 3) as usize;
            s0 = (*val.add(p)).mul_add(*dense.add(i0), s0);
            s1 = (*val.add(p + 1)).mul_add(*dense.add(i1), s1);
            s2 = (*val.add(p + 2)).mul_add(*dense.add(i2), s2);
            s3 = (*val.add(p + 3)).mul_add(*dense.add(i3), s3);
            p += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while p < len {
            let i = *idx.add(p) as usize;
            sum = (*val.add(p)).mul_add(*dense.add(i), sum);
            p += 1;
        }
        sum
    }
}

#[inline(always)]
pub(crate) unsafe fn sparse_dot_scalar(
    idx: *const u32,
    val: *const f64,
    len: usize,
    dense: *const f64,
) -> f64 {
    unsafe {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let mut p = 0usize;
        while p + 4 <= len {
            let i0 = *idx.add(p) as usize;
            let i1 = *idx.add(p + 1) as usize;
            let i2 = *idx.add(p + 2) as usize;
            let i3 = *idx.add(p + 3) as usize;
            s0 += *val.add(p) * *dense.add(i0);
            s1 += *val.add(p + 1) * *dense.add(i1);
            s2 += *val.add(p + 2) * *dense.add(i2);
            s3 += *val.add(p + 3) * *dense.add(i3);
            p += 4;
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        while p < len {
            sum += *val.add(p) * *dense.add(*idx.add(p) as usize);
            p += 1;
        }
        sum
    }
}

// =============================================================================
// 3. Dense dot product + max|a| in a single AVX-512F pass (FT dense spike dot)
// =============================================================================

#[inline]
pub(crate) fn dense_dot_and_max_abs(a: &[f64], b: &[f64]) -> (f64, f64) {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { dense_dot_and_max_abs_avx512(a, b) };
    }
    let mut dot = 0.0f64;
    let mut amax = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        let ax = x.abs();
        if ax > amax {
            amax = ax;
        }
    }
    (dot, amax)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dense_dot_and_max_abs_avx512(a: &[f64], b: &[f64]) -> (f64, f64) {
    unsafe {
        let n = a.len();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFu64 as i64);

        let mut acc0 = _mm512_setzero_pd();
        let mut acc1 = _mm512_setzero_pd();
        let mut acc2 = _mm512_setzero_pd();
        let mut acc3 = _mm512_setzero_pd();

        let mut max0 = _mm512_setzero_pd();
        let mut max1 = _mm512_setzero_pd();

        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = _mm512_loadu_pd(pa.add(i));
            let b0 = _mm512_loadu_pd(pb.add(i));
            acc0 = _mm512_fmadd_pd(a0, b0, acc0);
            let aa0 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a0), abs_mask));
            max0 = _mm512_max_pd(max0, aa0);

            let a1 = _mm512_loadu_pd(pa.add(i + 8));
            let b1 = _mm512_loadu_pd(pb.add(i + 8));
            acc1 = _mm512_fmadd_pd(a1, b1, acc1);
            let aa1 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a1), abs_mask));
            max1 = _mm512_max_pd(max1, aa1);

            let a2 = _mm512_loadu_pd(pa.add(i + 16));
            let b2 = _mm512_loadu_pd(pb.add(i + 16));
            acc2 = _mm512_fmadd_pd(a2, b2, acc2);
            let aa2 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a2), abs_mask));
            max0 = _mm512_max_pd(max0, aa2);

            let a3 = _mm512_loadu_pd(pa.add(i + 24));
            let b3 = _mm512_loadu_pd(pb.add(i + 24));
            acc3 = _mm512_fmadd_pd(a3, b3, acc3);
            let aa3 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a3), abs_mask));
            max1 = _mm512_max_pd(max1, aa3);

            i += 32;
        }

        acc0 = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));
        max0 = _mm512_max_pd(max0, max1);

        while i + 8 <= n {
            let a0 = _mm512_loadu_pd(pa.add(i));
            let b0 = _mm512_loadu_pd(pb.add(i));
            acc0 = _mm512_fmadd_pd(a0, b0, acc0);
            let aa0 = _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(a0), abs_mask));
            max0 = _mm512_max_pd(max0, aa0);
            i += 8;
        }

        let mut dot = _mm512_reduce_add_pd(acc0);
        let mut amax = _mm512_reduce_max_pd(max0);
        while i < n {
            let x = *pa.add(i);
            dot = x.mul_add(*pb.add(i), dot);
            let ax = x.abs();
            if ax > amax {
                amax = ax;
            }
            i += 1;
        }
        (dot, amax)
    }
}

// =============================================================================
// 4. Dense max|a| via AVX-512F
// =============================================================================

#[inline]
pub(crate) fn dense_max_abs(a: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() && a.len() >= 16 {
        return unsafe { dense_max_abs_avx512(a) };
    }
    let mut amax = 0.0f64;
    for &x in a {
        let ax = x.abs();
        if ax > amax {
            amax = ax;
        }
    }
    amax
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn dense_max_abs_avx512(a: &[f64]) -> f64 {
    unsafe {
        let n = a.len();
        let pa = a.as_ptr();
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
        let mut m0 = _mm512_setzero_pd();
        let mut m1 = _mm512_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= n {
            let a0 = _mm512_castsi512_pd(_mm512_and_epi64(
                _mm512_castpd_si512(_mm512_loadu_pd(pa.add(i))),
                abs_mask,
            ));
            let a1 = _mm512_castsi512_pd(_mm512_and_epi64(
                _mm512_castpd_si512(_mm512_loadu_pd(pa.add(i + 8))),
                abs_mask,
            ));
            m0 = _mm512_max_pd(m0, a0);
            m1 = _mm512_max_pd(m1, a1);
            i += 16;
        }
        m0 = _mm512_max_pd(m0, m1);
        while i + 8 <= n {
            let a0 = _mm512_castsi512_pd(_mm512_and_epi64(
                _mm512_castpd_si512(_mm512_loadu_pd(pa.add(i))),
                abs_mask,
            ));
            m0 = _mm512_max_pd(m0, a0);
            i += 8;
        }
        let mut amax = _mm512_reduce_max_pd(m0);
        while i < n {
            let ax = (*pa.add(i)).abs();
            if ax > amax {
                amax = ax;
            }
            i += 1;
        }
        amax
    }
}

// =============================================================================
// 5. Inlinable AVX-512F 16-wide u32 linear search & scalar fallback
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
pub(crate) unsafe fn find_u32_inlined_avx512(ptr: *const u32, n: usize, needle: u32) -> Option<usize> {
    unsafe {
        if n < 16 {
            let mut i = 0usize;
            while i < n {
                if *ptr.add(i) == needle {
                    return Some(i);
                }
                i += 1;
            }
            return None;
        }
        let v_needle = _mm512_set1_epi32(needle as i32);
        let mut i = 0usize;
        while i + 16 <= n {
            let v = _mm512_loadu_si512(ptr.add(i) as *const __m512i);
            let mask = _mm512_cmpeq_epi32_mask(v, v_needle);
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 16;
        }
        if i < n {
            let rem = n - i;
            let tail_mask = ((1u32 << rem) - 1) as __mmask16;
            let v = _mm512_maskz_loadu_epi32(tail_mask, ptr.add(i) as *const i32);
            let eq = _mm512_mask_cmpeq_epi32_mask(tail_mask, v, v_needle);
            if eq != 0 {
                return Some(i + eq.trailing_zeros() as usize);
            }
        }
        None
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
pub(crate) unsafe fn find_u32_slice_avx512(slice: &[u32], needle: u32) -> Option<usize> {
    unsafe { find_u32_inlined_avx512(slice.as_ptr(), slice.len(), needle) }
}

#[inline(always)]
pub(crate) fn find_u32_scalar(slice: &[u32], needle: u32) -> Option<usize> {
    let ptr = slice.as_ptr();
    let n = slice.len();
    let mut i = 0usize;
    unsafe {
        while i < n {
            if *ptr.add(i) == needle {
                return Some(i);
            }
            i += 1;
        }
    }
    None
}

/// Standalone `find_u32` for non-target-feature callers (dispatches AVX-512 only when `len >= 16`).
#[inline(always)]
pub(crate) fn find_u32(slice: &[u32], needle: u32) -> Option<usize> {
    let n = slice.len();
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && has_avx512() {
        return unsafe { find_u32_inlined_avx512(slice.as_ptr(), n, needle) };
    }
    find_u32_scalar(slice, needle)
}

// =============================================================================
// 6. AVX-512F 8-wide nonzero bitmask test (inlined into dense AVX-512 loops)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
pub(crate) unsafe fn nonzero_mask8_avx512(ptr: *const f64) -> u8 {
    unsafe {
        let v = _mm512_loadu_pd(ptr);
        let zero = _mm512_setzero_pd();
        _mm512_cmp_pd_mask::<_CMP_NEQ_OQ>(v, zero)
    }
}
