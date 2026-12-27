//! x86_64 AVX-512F + FMA microkernels (8x f64 per ZMM register).
//!
//! Tuned for AMD Ryzen 9800X3D (Zen 5 full-width 512-bit execution units,
//! 2x 512-bit FMA pipes, 32 ZMM registers).
//!
//! Uses only stable `core::arch::x86_64` AVX-512F intrinsics (rustc 1.89+).

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

use crate::{FLAG_AT_LOWER, FLAG_AT_UPPER, RatioTestResult, WEIGHT_FLOOR, scalar};

#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn abs_pd_512(v: __m512d) -> __m512d {
    let mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
    _mm512_castsi512_pd(_mm512_and_epi64(_mm512_castpd_si512(v), mask))
}

#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn neg_pd_512(v: __m512d) -> __m512d {
    let sign = _mm512_set1_epi64(i64::MIN);
    _mm512_castsi512_pd(_mm512_xor_epi64(_mm512_castpd_si512(v), sign))
}

/// Extract 8-bit opmasks for `FLAG_AT_LOWER` (bit 0) and `FLAG_AT_UPPER` (bit 1)
/// from 8 consecutive flag bytes using pure SSE2 + scalar bitops (no AVX-512BW needed).
#[inline]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn decode_flag_masks_8(pf: *const u8) -> (u64, __mmask8, __mmask8) {
    unsafe {
        let raw = core::ptr::read_unaligned(pf as *const u64);
        let lo_bits = (raw & 0x0101_0101_0101_0101u64) << 7;
        let hi_bits = (raw & 0x0202_0202_0202_0202u64) << 6;
        let lo_mask = (_mm_movemask_epi8(_mm_cvtsi64_si128(lo_bits as i64)) & 0xFF) as __mmask8;
        let hi_mask = (_mm_movemask_epi8(_mm_cvtsi64_si128(hi_bits as i64)) & 0xFF) as __mmask8;
        (raw, lo_mask, hi_mask)
    }
}

/// Dense dot product using AVX-512F FMA (4x unrolled = 32 f64/iter).
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_f64: slice length mismatch");
    unsafe {
    let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut acc2 = _mm512_setzero_pd();
    let mut acc3 = _mm512_setzero_pd();

    let mut i = 0;
    while i + 32 <= n {
        let a0 = _mm512_loadu_pd(pa.add(i));
        let b0 = _mm512_loadu_pd(pb.add(i));
        acc0 = _mm512_fmadd_pd(a0, b0, acc0);

        let a1 = _mm512_loadu_pd(pa.add(i + 8));
        let b1 = _mm512_loadu_pd(pb.add(i + 8));
        acc1 = _mm512_fmadd_pd(a1, b1, acc1);

        let a2 = _mm512_loadu_pd(pa.add(i + 16));
        let b2 = _mm512_loadu_pd(pb.add(i + 16));
        acc2 = _mm512_fmadd_pd(a2, b2, acc2);

        let a3 = _mm512_loadu_pd(pa.add(i + 24));
        let b3 = _mm512_loadu_pd(pb.add(i + 24));
        acc3 = _mm512_fmadd_pd(a3, b3, acc3);

        i += 32;
    }

    acc0 = _mm512_add_pd(_mm512_add_pd(acc0, acc1), _mm512_add_pd(acc2, acc3));

    while i + 8 <= n {
        let av = _mm512_loadu_pd(pa.add(i));
        let bv = _mm512_loadu_pd(pb.add(i));
        acc0 = _mm512_fmadd_pd(av, bv, acc0);
        i += 8;
    }

    let mut sum = _mm512_reduce_add_pd(acc0);
    while i < n {
        sum = (*pa.add(i)).mul_add(*pb.add(i), sum);
        i += 1;
    }
    sum
    }
}

/// Dense AXPY using AVX-512F FMA (4x unrolled = 32 f64/iter): `y[i] += alpha * x[i]`.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "axpy_f64: slice length mismatch");
    if alpha == 0.0 {
        return;
    }
    unsafe {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let va = _mm512_set1_pd(alpha);

    let mut i = 0;
    while i + 32 <= n {
        let x0 = _mm512_loadu_pd(px.add(i));
        let y0 = _mm512_loadu_pd(py.add(i));
        _mm512_storeu_pd(py.add(i), _mm512_fmadd_pd(va, x0, y0));

        let x1 = _mm512_loadu_pd(px.add(i + 8));
        let y1 = _mm512_loadu_pd(py.add(i + 8));
        _mm512_storeu_pd(py.add(i + 8), _mm512_fmadd_pd(va, x1, y1));

        let x2 = _mm512_loadu_pd(px.add(i + 16));
        let y2 = _mm512_loadu_pd(py.add(i + 16));
        _mm512_storeu_pd(py.add(i + 16), _mm512_fmadd_pd(va, x2, y2));

        let x3 = _mm512_loadu_pd(px.add(i + 24));
        let y3 = _mm512_loadu_pd(py.add(i + 24));
        _mm512_storeu_pd(py.add(i + 24), _mm512_fmadd_pd(va, x3, y3));

        i += 32;
    }

    while i + 8 <= n {
        let xv = _mm512_loadu_pd(px.add(i));
        let yv = _mm512_loadu_pd(py.add(i));
        _mm512_storeu_pd(py.add(i), _mm512_fmadd_pd(va, xv, yv));
        i += 8;
    }

    while i < n {
        *py.add(i) = alpha.mul_add(*px.add(i), *py.add(i));
        i += 1;
    }
    }
}

/// Sparse-dense dot product using AVX-512F `vgatherdpd` (2x unrolled = 16 nnz/iter).
///
/// Validates all indices against `dense.len()` (and `i32::MAX` since `i32gather` uses signed 32-bit offsets)
/// using vectorized unsigned 32->64-bit comparison before issuing gathers.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn sparse_dot_f64_gather(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    assert_eq!(
        indices.len(),
        values.len(),
        "sparse_dot_f64: indices/values length mismatch"
    );
    let n = indices.len();
    let dlen = dense.len();
    if dlen > i32::MAX as usize {
        return unsafe { sparse_dot_f64_pipelined(indices, values, dense) };
    }
    unsafe {
    let pi = indices.as_ptr();
    let pv = values.as_ptr();
    let pd = dense.as_ptr();
    let v_limit = _mm512_set1_epi64(dlen as i64);

    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();

    let mut k = 0;
    while k + 16 <= n {
        let idx0 = _mm256_loadu_si256(pi.add(k) as *const __m256i);
        let idx1 = _mm256_loadu_si256(pi.add(k + 8) as *const __m256i);

        let m0 = _mm512_cmplt_epi64_mask(_mm512_cvtepu32_epi64(idx0), v_limit);
        let m1 = _mm512_cmplt_epi64_mask(_mm512_cvtepu32_epi64(idx1), v_limit);
        assert!(
            (m0 & m1) == 0xFF,
            "sparse_dot_f64_gather: index out of bounds"
        );

        let d0 = _mm512_i32gather_pd::<8>(idx0, pd);
        let v0 = _mm512_loadu_pd(pv.add(k));
        acc0 = _mm512_fmadd_pd(v0, d0, acc0);

        let d1 = _mm512_i32gather_pd::<8>(idx1, pd);
        let v1 = _mm512_loadu_pd(pv.add(k + 8));
        acc1 = _mm512_fmadd_pd(v1, d1, acc1);

        k += 16;
    }

    acc0 = _mm512_add_pd(acc0, acc1);

    while k + 8 <= n {
        let idx0 = _mm256_loadu_si256(pi.add(k) as *const __m256i);
        let m0 = _mm512_cmplt_epi64_mask(_mm512_cvtepu32_epi64(idx0), v_limit);
        assert!(m0 == 0xFF, "sparse_dot_f64_gather: index out of bounds");

        let d0 = _mm512_i32gather_pd::<8>(idx0, pd);
        let v0 = _mm512_loadu_pd(pv.add(k));
        acc0 = _mm512_fmadd_pd(v0, d0, acc0);
        k += 8;
    }

    let mut sum = _mm512_reduce_add_pd(acc0);
    while k < n {
        let idx = *pi.add(k) as usize;
        assert!(idx < dlen, "sparse_dot_f64_gather: index out of bounds");
        sum = (*pv.add(k)).mul_add(*pd.add(idx), sum);
        k += 1;
    }
    sum
    }
}

/// Sparse-dense dot product using 8-way software-pipelined scalar loads into AVX-512 FMA.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn sparse_dot_f64_pipelined(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    assert_eq!(
        indices.len(),
        values.len(),
        "sparse_dot_f64: indices/values length mismatch"
    );
    unsafe {
    let n = indices.len();
    let dlen = dense.len();
    let pi = indices.as_ptr();
    let pv = values.as_ptr();
    let pd = dense.as_ptr();

    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();

    let mut k = 0;
    while k + 16 <= n {
        let i0 = *pi.add(k) as usize;
        let i1 = *pi.add(k + 1) as usize;
        let i2 = *pi.add(k + 2) as usize;
        let i3 = *pi.add(k + 3) as usize;
        let i4 = *pi.add(k + 4) as usize;
        let i5 = *pi.add(k + 5) as usize;
        let i6 = *pi.add(k + 6) as usize;
        let i7 = *pi.add(k + 7) as usize;

        let max_a = (i0 | i1) | (i2 | i3);
        let max_b = (i4 | i5) | (i6 | i7);
        if (max_a | max_b) >= dlen {
            assert!(
                i0 < dlen
                    && i1 < dlen
                    && i2 < dlen
                    && i3 < dlen
                    && i4 < dlen
                    && i5 < dlen
                    && i6 < dlen
                    && i7 < dlen,
                "sparse_dot_f64_pipelined: index out of bounds"
            );
        }

        let d0 = _mm512_set_pd(
            *pd.add(i7),
            *pd.add(i6),
            *pd.add(i5),
            *pd.add(i4),
            *pd.add(i3),
            *pd.add(i2),
            *pd.add(i1),
            *pd.add(i0),
        );
        let v0 = _mm512_loadu_pd(pv.add(k));
        acc0 = _mm512_fmadd_pd(v0, d0, acc0);

        let j0 = *pi.add(k + 8) as usize;
        let j1 = *pi.add(k + 9) as usize;
        let j2 = *pi.add(k + 10) as usize;
        let j3 = *pi.add(k + 11) as usize;
        let j4 = *pi.add(k + 12) as usize;
        let j5 = *pi.add(k + 13) as usize;
        let j6 = *pi.add(k + 14) as usize;
        let j7 = *pi.add(k + 15) as usize;

        let max_c = (j0 | j1) | (j2 | j3);
        let max_d = (j4 | j5) | (j6 | j7);
        if (max_c | max_d) >= dlen {
            assert!(
                j0 < dlen
                    && j1 < dlen
                    && j2 < dlen
                    && j3 < dlen
                    && j4 < dlen
                    && j5 < dlen
                    && j6 < dlen
                    && j7 < dlen,
                "sparse_dot_f64_pipelined: index out of bounds"
            );
        }

        let d1 = _mm512_set_pd(
            *pd.add(j7),
            *pd.add(j6),
            *pd.add(j5),
            *pd.add(j4),
            *pd.add(j3),
            *pd.add(j2),
            *pd.add(j1),
            *pd.add(j0),
        );
        let v1 = _mm512_loadu_pd(pv.add(k + 8));
        acc1 = _mm512_fmadd_pd(v1, d1, acc1);

        k += 16;
    }

    acc0 = _mm512_add_pd(acc0, acc1);

    while k + 8 <= n {
        let i0 = *pi.add(k) as usize;
        let i1 = *pi.add(k + 1) as usize;
        let i2 = *pi.add(k + 2) as usize;
        let i3 = *pi.add(k + 3) as usize;
        let i4 = *pi.add(k + 4) as usize;
        let i5 = *pi.add(k + 5) as usize;
        let i6 = *pi.add(k + 6) as usize;
        let i7 = *pi.add(k + 7) as usize;
        assert!(
            i0 < dlen
                && i1 < dlen
                && i2 < dlen
                && i3 < dlen
                && i4 < dlen
                && i5 < dlen
                && i6 < dlen
                && i7 < dlen,
            "sparse_dot_f64_pipelined: index out of bounds"
        );
        let d0 = _mm512_set_pd(
            *pd.add(i7),
            *pd.add(i6),
            *pd.add(i5),
            *pd.add(i4),
            *pd.add(i3),
            *pd.add(i2),
            *pd.add(i1),
            *pd.add(i0),
        );
        let v0 = _mm512_loadu_pd(pv.add(k));
        acc0 = _mm512_fmadd_pd(v0, d0, acc0);
        k += 8;
    }

    let mut sum = _mm512_reduce_add_pd(acc0);
    while k < n {
        let idx = *pi.add(k) as usize;
        assert!(idx < dlen, "sparse_dot_f64_pipelined: index out of bounds");
        sum = (*pv.add(k)).mul_add(*pd.add(idx), sum);
        k += 1;
    }
    sum
    }
}

/// Sparse-dense dot product using 4-way unrolled scalar loads + hardware FMA (`vfmadd231sd`).
///
/// Benchmarked faster than both `vgatherdpd` (microcoded on Zen 5) and ZMM lane-packing
/// across L1, L2, and L3 working sets on Ryzen 9800X3D.
///
/// # Safety
/// Caller must ensure `avx512f` and `fma` CPU features are available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn sparse_dot_f64_unrolled(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    assert_eq!(
        indices.len(),
        values.len(),
        "sparse_dot_f64: indices/values length mismatch"
    );
    unsafe {
        let n = indices.len();
        let dlen = dense.len();
        let pi = indices.as_ptr();
        let pv = values.as_ptr();
        let pd = dense.as_ptr();

        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;

        let mut k = 0;
        while k + 4 <= n {
            let i0 = *pi.add(k) as usize;
            let i1 = *pi.add(k + 1) as usize;
            let i2 = *pi.add(k + 2) as usize;
            let i3 = *pi.add(k + 3) as usize;
            let max_i = i0.max(i1).max(i2.max(i3));
            assert!(max_i < dlen, "sparse_dot_f64: index out of bounds");

            s0 = (*pv.add(k)).mul_add(*pd.add(i0), s0);
            s1 = (*pv.add(k + 1)).mul_add(*pd.add(i1), s1);
            s2 = (*pv.add(k + 2)).mul_add(*pd.add(i2), s2);
            s3 = (*pv.add(k + 3)).mul_add(*pd.add(i3), s3);
            k += 4;
        }

        let mut sum = (s0 + s1) + (s2 + s3);
        while k < n {
            let idx = *pi.add(k) as usize;
            assert!(idx < dlen, "sparse_dot_f64: index out of bounds");
            sum = (*pv.add(k)).mul_add(*pd.add(idx), sum);
            k += 1;
        }
        sum
    }
}

/// Default AVX-512 sparse-dense dot product (selected based on 9800X3D measurements).
///
/// # Safety
/// Caller must ensure `avx512f` and `fma` CPU features are available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn sparse_dot_f64(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
    unsafe { sparse_dot_f64_unrolled(indices, values, dense) }
}

/// Dual steepest-edge pricing scan using AVX-512F (8 rows per ZMM, 4x unrolled = 32 rows/iter).
///
/// Uses two-level fast-skip:
/// 1. Skips all 32 rows with zero weight loads when all rows are feasible (`infeas <= tol`).
/// 2. Cross-multiplies `infeas^2 > best_score_guard * weight` to eliminate 14-cycle `vdivpd`
///    from the hot loop even when many rows are infeasible; performs exact IEEE division only
///    on the `O(log n)` chunks that can actually beat the running best score.
/// Deterministic tie-breaking: smallest row index wins on exact score tie.
///
/// # Safety
/// Caller must ensure `avx512f` and `fma` CPU features are available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn price_dual_steepest(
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
    unsafe {
    let px = primal.as_ptr();
    let plo = lower.as_ptr();
    let phi = upper.as_ptr();
    let pw = weights.as_ptr();

    let v_tol = _mm512_set1_pd(tol);
    let v_floor = _mm512_set1_pd(WEIGHT_FLOOR);
    // Conservative guard (1 - 8*eps) ensures cross-multiply never misses a true 1-ULP winner.
    const CROSS_GUARD: f64 = 1.0 - 8.0 * f64::EPSILON;

    let mut best_idx = usize::MAX;
    let mut best_score = -1.0f64;
    let mut v_thresh = _mm512_set1_pd(-1.0);

    macro_rules! check_chunk {
        ($infeas:expr, $mask:expr, $base_i:expr) => {{
            let vw = _mm512_max_pd(_mm512_loadu_pd(pw.add($base_i)), v_floor);
            let inf_sq = _mm512_mul_pd($infeas, $infeas);
            let rhs = _mm512_mul_pd(v_thresh, vw);
            let mut cand_mask = $mask & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(inf_sq, rhs);
            if cand_mask != 0 {
                let inf_arr: [f64; 8] = core::mem::transmute(inf_sq);
                let w_arr: [f64; 8] = core::mem::transmute(vw);
                while cand_mask != 0 {
                    let lane = cand_mask.trailing_zeros() as usize;
                    cand_mask &= cand_mask - 1;
                    let score = inf_arr[lane] / w_arr[lane];
                    if score > best_score {
                        best_score = score;
                        best_idx = $base_i + lane;
                        v_thresh = _mm512_set1_pd(score * CROSS_GUARD);
                    }
                }
            }
        }};
    }

    let mut i = 0;
    while i + 32 <= n {
        let x0 = _mm512_loadu_pd(px.add(i));
        let lo0 = _mm512_loadu_pd(plo.add(i));
        let hi0 = _mm512_loadu_pd(phi.add(i));
        let inf0 = _mm512_max_pd(_mm512_sub_pd(lo0, x0), _mm512_sub_pd(x0, hi0));
        let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(inf0, v_tol);

        let x1 = _mm512_loadu_pd(px.add(i + 8));
        let lo1 = _mm512_loadu_pd(plo.add(i + 8));
        let hi1 = _mm512_loadu_pd(phi.add(i + 8));
        let inf1 = _mm512_max_pd(_mm512_sub_pd(lo1, x1), _mm512_sub_pd(x1, hi1));
        let m1 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(inf1, v_tol);

        let x2 = _mm512_loadu_pd(px.add(i + 16));
        let lo2 = _mm512_loadu_pd(plo.add(i + 16));
        let hi2 = _mm512_loadu_pd(phi.add(i + 16));
        let inf2 = _mm512_max_pd(_mm512_sub_pd(lo2, x2), _mm512_sub_pd(x2, hi2));
        let m2 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(inf2, v_tol);

        let x3 = _mm512_loadu_pd(px.add(i + 24));
        let lo3 = _mm512_loadu_pd(plo.add(i + 24));
        let hi3 = _mm512_loadu_pd(phi.add(i + 24));
        let inf3 = _mm512_max_pd(_mm512_sub_pd(lo3, x3), _mm512_sub_pd(x3, hi3));
        let m3 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(inf3, v_tol);

        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 {
                check_chunk!(inf0, m0, i);
            }
            if m1 != 0 {
                check_chunk!(inf1, m1, i + 8);
            }
            if m2 != 0 {
                check_chunk!(inf2, m2, i + 16);
            }
            if m3 != 0 {
                check_chunk!(inf3, m3, i + 24);
            }
        }

        i += 32;
    }

    while i + 8 <= n {
        let vx = _mm512_loadu_pd(px.add(i));
        let vlo = _mm512_loadu_pd(plo.add(i));
        let vhi = _mm512_loadu_pd(phi.add(i));
        let infeas = _mm512_max_pd(_mm512_sub_pd(vlo, vx), _mm512_sub_pd(vx, vhi));
        let mask = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(infeas, v_tol);
        if mask != 0 {
            check_chunk!(infeas, mask, i);
        }
        i += 8;
    }

    while i < n {
        let x = *px.add(i);
        let below = *plo.add(i) - x;
        let above = x - *phi.add(i);
        let infeas = if below > above { below } else { above };
        if infeas > tol {
            let w = (*pw.add(i)).max(WEIGHT_FLOOR);
            let score = (infeas * infeas) / w;
            if score > best_score {
                best_score = score;
                best_idx = i;
            }
        }
        i += 1;
    }

    if best_idx == usize::MAX {
        None
    } else {
        Some((best_idx, best_score))
    }
    }
}

/// Dual Harris two-pass ratio test (dense) using AVX-512F (8 cols/ZMM).
///
/// Pass 1 uses masked `vdivpd` only on eligible lanes.
/// Pass 2 is division-free (`slack <= theta_max * abs_a`).
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn ratio_test_dense(
    reduced_costs: &[f64],
    alpha: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    let n = reduced_costs.len();
    assert_eq!(alpha.len(), n, "ratio_test_dense: alpha length mismatch");
    assert_eq!(flags.len(), n, "ratio_test_dense: flags length mismatch");
    unsafe {
    let prc = reduced_costs.as_ptr();
    let pa = alpha.as_ptr();
    let pf = flags.as_ptr();

    let v_piv = _mm512_set1_pd(piv_tol);
    let v_npiv = _mm512_set1_pd(-piv_tol);
    let v_dtol = _mm512_set1_pd(dual_tol);
    let v_zero = _mm512_setzero_pd();
    let v_inf = _mm512_set1_pd(f64::INFINITY);
    let v_step = _mm512_set1_epi64(8);
    let v_base = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);

    let mut v_min_theta = v_inf;
    let mut v_min_idx = _mm512_set1_epi64(-1);
    let mut v_cur_idx = v_base;

    // Pass 1: compute Harris theta_max
    let mut j = 0;
    while j + 8 <= n {
        let (raw, lo_mask, hi_mask) = decode_flag_masks_8(pf.add(j));
        if raw != 0 {
            let va = _mm512_loadu_pd(pa.add(j));
            let pos = lo_mask & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(va, v_piv);
            let neg = hi_mask & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(va, v_npiv);
            let elig = pos | neg;
            if elig != 0 {
                let vrc = _mm512_loadu_pd(prc.add(j));
                let slack = _mm512_mask_blend_pd(neg, vrc, neg_pd_512(vrc));
                let abs_a = abs_pd_512(va);
                let num = _mm512_max_pd(_mm512_add_pd(slack, v_dtol), v_zero);
                let ratio = _mm512_mask_div_pd(v_inf, elig, num, abs_a);
                let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(ratio, v_min_theta);
                if lt != 0 {
                    v_min_theta = _mm512_mask_blend_pd(lt, v_min_theta, ratio);
                    v_min_idx = _mm512_mask_blend_epi64(lt, v_min_idx, v_cur_idx);
                }
            }
        }
        v_cur_idx = _mm512_add_epi64(v_cur_idx, v_step);
        j += 8;
    }

    let lane_t: [f64; 8] = core::mem::transmute(v_min_theta);
    let lane_i: [i64; 8] = core::mem::transmute(v_min_idx);
    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;
    for lane in 0..8 {
        let idx = lane_i[lane];
        let t = lane_t[lane];
        if idx >= 0 {
            let u = idx as usize;
            if t < theta_max || (t == theta_max && u < min_idx) {
                theta_max = t;
                min_idx = u;
            }
        }
    }

    while j < n {
        let f = *pf.add(j);
        if f != 0 {
            let a = *pa.add(j);
            if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
                let ratio = (*prc.add(j) + dual_tol).max(0.0) / a;
                if ratio < theta_max {
                    theta_max = ratio;
                    min_idx = j;
                }
            } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
                let ratio = (-*prc.add(j) + dual_tol).max(0.0) / (-a);
                if ratio < theta_max {
                    theta_max = ratio;
                    min_idx = j;
                }
            }
        }
        j += 1;
    }

    if min_idx == usize::MAX {
        return None;
    }

    // Pass 2: select largest |alpha| within Harris tolerance (division-free!)
    let v_theta = _mm512_set1_pd(theta_max);
    let mut v_best_abs = _mm512_set1_pd(-1.0);
    let mut v_best_idx = _mm512_set1_epi64(-1);
    v_cur_idx = v_base;

    j = 0;
    while j + 8 <= n {
        let (raw, lo_mask, hi_mask) = decode_flag_masks_8(pf.add(j));
        if raw != 0 {
            let va = _mm512_loadu_pd(pa.add(j));
            let pos = lo_mask & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(va, v_piv);
            let neg = hi_mask & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(va, v_npiv);
            let elig = pos | neg;
            if elig != 0 {
                let vrc = _mm512_loadu_pd(prc.add(j));
                let slack = _mm512_mask_blend_pd(neg, vrc, neg_pd_512(vrc));
                let abs_a = abs_pd_512(va);
                let bound = _mm512_mul_pd(v_theta, abs_a);
                let ok = elig & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(slack, bound);
                let gt = ok & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(abs_a, v_best_abs);
                if gt != 0 {
                    v_best_abs = _mm512_mask_blend_pd(gt, v_best_abs, abs_a);
                    v_best_idx = _mm512_mask_blend_epi64(gt, v_best_idx, v_cur_idx);
                }
            }
        }
        v_cur_idx = _mm512_add_epi64(v_cur_idx, v_step);
        j += 8;
    }

    let lane_a: [f64; 8] = core::mem::transmute(v_best_abs);
    let lane_bi: [i64; 8] = core::mem::transmute(v_best_idx);
    let mut best_idx = usize::MAX;
    let mut best_abs = -1.0f64;
    for lane in 0..8 {
        let idx = lane_bi[lane];
        let a = lane_a[lane];
        if idx >= 0 {
            let u = idx as usize;
            if a > best_abs || (a == best_abs && u < best_idx) {
                best_abs = a;
                best_idx = u;
            }
        }
    }

    while j < n {
        let f = *pf.add(j);
        if f != 0 {
            let a = *pa.add(j);
            if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
                if *prc.add(j) <= theta_max * a && a > best_abs {
                    best_abs = a;
                    best_idx = j;
                }
            } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
                let abs_a = -a;
                if -*prc.add(j) <= theta_max * abs_a && abs_a > best_abs {
                    best_abs = abs_a;
                    best_idx = j;
                }
            }
        }
        j += 1;
    }

    if best_idx == usize::MAX {
        best_idx = min_idx;
    }

    let piv = *pa.add(best_idx);
    let slack = if piv > 0.0 {
        *prc.add(best_idx)
    } else {
        -*prc.add(best_idx)
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_idx,
        step,
        pivot: piv,
        theta_max,
    })
    }
}

/// Dual Harris two-pass ratio test (sparse pivot row) using AVX-512F for nnz >= 16.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn ratio_test_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    let nnz = indices.len();
    assert_eq!(
        nnz,
        alpha_values.len(),
        "ratio_test_sparse: indices/alpha_values length mismatch"
    );
    assert_eq!(
        reduced_costs.len(),
        flags.len(),
        "ratio_test_sparse: reduced_costs/flags length mismatch"
    );

    if nnz < 16 {
        return scalar::ratio_test_sparse(
            indices,
            alpha_values,
            reduced_costs,
            flags,
            piv_tol,
            dual_tol,
        );
    }
    unsafe {
    let n = reduced_costs.len();
    let pi = indices.as_ptr();
    let pa = alpha_values.as_ptr();
    let prc = reduced_costs.as_ptr();
    let pf = flags.as_ptr();

    let v_piv = _mm512_set1_pd(piv_tol);
    let v_npiv = _mm512_set1_pd(-piv_tol);
    let v_dtol = _mm512_set1_pd(dual_tol);
    let v_zero = _mm512_setzero_pd();
    let v_inf = _mm512_set1_pd(f64::INFINITY);
    let v_step = _mm512_set1_epi64(8);
    let v_base = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);

    let mut v_min_theta = v_inf;
    let mut v_min_k = _mm512_set1_epi64(-1);
    let mut v_cur_k = v_base;

    let mut k = 0;
    while k + 8 <= nnz {
        let i0 = *pi.add(k) as usize;
        let i1 = *pi.add(k + 1) as usize;
        let i2 = *pi.add(k + 2) as usize;
        let i3 = *pi.add(k + 3) as usize;
        let i4 = *pi.add(k + 4) as usize;
        let i5 = *pi.add(k + 5) as usize;
        let i6 = *pi.add(k + 6) as usize;
        let i7 = *pi.add(k + 7) as usize;
        assert!(
            i0 < n && i1 < n && i2 < n && i3 < n && i4 < n && i5 < n && i6 < n && i7 < n,
            "ratio_test_sparse: index out of bounds"
        );

        let f0 = *pf.add(i0);
        let f1 = *pf.add(i1);
        let f2 = *pf.add(i2);
        let f3 = *pf.add(i3);
        let f4 = *pf.add(i4);
        let f5 = *pf.add(i5);
        let f6 = *pf.add(i6);
        let f7 = *pf.add(i7);

        let lo_mask = (f0 & 1)
            | ((f1 & 1) << 1)
            | ((f2 & 1) << 2)
            | ((f3 & 1) << 3)
            | ((f4 & 1) << 4)
            | ((f5 & 1) << 5)
            | ((f6 & 1) << 6)
            | ((f7 & 1) << 7);
        let hi_mask = ((f0 >> 1) & 1)
            | (((f1 >> 1) & 1) << 1)
            | (((f2 >> 1) & 1) << 2)
            | (((f3 >> 1) & 1) << 3)
            | (((f4 >> 1) & 1) << 4)
            | (((f5 >> 1) & 1) << 5)
            | (((f6 >> 1) & 1) << 6)
            | (((f7 >> 1) & 1) << 7);

        if (lo_mask | hi_mask) != 0 {
            let va = _mm512_loadu_pd(pa.add(k));
            let pos = lo_mask & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(va, v_piv);
            let neg = hi_mask & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(va, v_npiv);
            let elig = pos | neg;
            if elig != 0 {
                let vrc = _mm512_set_pd(
                    *prc.add(i7),
                    *prc.add(i6),
                    *prc.add(i5),
                    *prc.add(i4),
                    *prc.add(i3),
                    *prc.add(i2),
                    *prc.add(i1),
                    *prc.add(i0),
                );
                let slack = _mm512_mask_blend_pd(neg, vrc, neg_pd_512(vrc));
                let abs_a = abs_pd_512(va);
                let num = _mm512_max_pd(_mm512_add_pd(slack, v_dtol), v_zero);
                let ratio = _mm512_mask_div_pd(v_inf, elig, num, abs_a);
                let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(ratio, v_min_theta);
                if lt != 0 {
                    v_min_theta = _mm512_mask_blend_pd(lt, v_min_theta, ratio);
                    v_min_k = _mm512_mask_blend_epi64(lt, v_min_k, v_cur_k);
                }
            }
        }
        v_cur_k = _mm512_add_epi64(v_cur_k, v_step);
        k += 8;
    }

    let lane_t: [f64; 8] = core::mem::transmute(v_min_theta);
    let lane_k: [i64; 8] = core::mem::transmute(v_min_k);
    let mut theta_max = f64::INFINITY;
    let mut min_k = usize::MAX;
    for lane in 0..8 {
        let kk = lane_k[lane];
        let t = lane_t[lane];
        if kk >= 0 {
            let u = kk as usize;
            if t < theta_max || (t == theta_max && u < min_k) {
                theta_max = t;
                min_k = u;
            }
        }
    }

    while k < nnz {
        let j = *pi.add(k) as usize;
        assert!(j < n, "ratio_test_sparse: index out of bounds");
        let f = *pf.add(j);
        if f != 0 {
            let a = *pa.add(k);
            if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
                let ratio = (*prc.add(j) + dual_tol).max(0.0) / a;
                if ratio < theta_max {
                    theta_max = ratio;
                    min_k = k;
                }
            } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
                let ratio = (-*prc.add(j) + dual_tol).max(0.0) / (-a);
                if ratio < theta_max {
                    theta_max = ratio;
                    min_k = k;
                }
            }
        }
        k += 1;
    }

    if min_k == usize::MAX {
        return None;
    }

    // Pass 2: division-free max |alpha| within Harris bound
    let v_theta = _mm512_set1_pd(theta_max);
    let mut v_best_abs = _mm512_set1_pd(-1.0);
    let mut v_best_k = _mm512_set1_epi64(-1);
    v_cur_k = v_base;

    k = 0;
    while k + 8 <= nnz {
        let i0 = *pi.add(k) as usize;
        let i1 = *pi.add(k + 1) as usize;
        let i2 = *pi.add(k + 2) as usize;
        let i3 = *pi.add(k + 3) as usize;
        let i4 = *pi.add(k + 4) as usize;
        let i5 = *pi.add(k + 5) as usize;
        let i6 = *pi.add(k + 6) as usize;
        let i7 = *pi.add(k + 7) as usize;

        let f0 = *pf.add(i0);
        let f1 = *pf.add(i1);
        let f2 = *pf.add(i2);
        let f3 = *pf.add(i3);
        let f4 = *pf.add(i4);
        let f5 = *pf.add(i5);
        let f6 = *pf.add(i6);
        let f7 = *pf.add(i7);

        let lo_mask = (f0 & 1)
            | ((f1 & 1) << 1)
            | ((f2 & 1) << 2)
            | ((f3 & 1) << 3)
            | ((f4 & 1) << 4)
            | ((f5 & 1) << 5)
            | ((f6 & 1) << 6)
            | ((f7 & 1) << 7);
        let hi_mask = ((f0 >> 1) & 1)
            | (((f1 >> 1) & 1) << 1)
            | (((f2 >> 1) & 1) << 2)
            | (((f3 >> 1) & 1) << 3)
            | (((f4 >> 1) & 1) << 4)
            | (((f5 >> 1) & 1) << 5)
            | (((f6 >> 1) & 1) << 6)
            | (((f7 >> 1) & 1) << 7);

        if (lo_mask | hi_mask) != 0 {
            let va = _mm512_loadu_pd(pa.add(k));
            let pos = lo_mask & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(va, v_piv);
            let neg = hi_mask & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(va, v_npiv);
            let elig = pos | neg;
            if elig != 0 {
                let vrc = _mm512_set_pd(
                    *prc.add(i7),
                    *prc.add(i6),
                    *prc.add(i5),
                    *prc.add(i4),
                    *prc.add(i3),
                    *prc.add(i2),
                    *prc.add(i1),
                    *prc.add(i0),
                );
                let slack = _mm512_mask_blend_pd(neg, vrc, neg_pd_512(vrc));
                let abs_a = abs_pd_512(va);
                let ok = elig & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(slack, _mm512_mul_pd(v_theta, abs_a));
                let gt = ok & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(abs_a, v_best_abs);
                if gt != 0 {
                    v_best_abs = _mm512_mask_blend_pd(gt, v_best_abs, abs_a);
                    v_best_k = _mm512_mask_blend_epi64(gt, v_best_k, v_cur_k);
                }
            }
        }
        v_cur_k = _mm512_add_epi64(v_cur_k, v_step);
        k += 8;
    }

    let lane_a: [f64; 8] = core::mem::transmute(v_best_abs);
    let lane_bk: [i64; 8] = core::mem::transmute(v_best_k);
    let mut best_k = usize::MAX;
    let mut best_abs = -1.0f64;
    for lane in 0..8 {
        let kk = lane_bk[lane];
        let a = lane_a[lane];
        if kk >= 0 {
            let u = kk as usize;
            if a > best_abs || (a == best_abs && u < best_k) {
                best_abs = a;
                best_k = u;
            }
        }
    }

    while k < nnz {
        let j = *pi.add(k) as usize;
        let f = *pf.add(j);
        if f != 0 {
            let a = *pa.add(k);
            if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
                if *prc.add(j) <= theta_max * a && a > best_abs {
                    best_abs = a;
                    best_k = k;
                }
            } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
                let abs_a = -a;
                if -*prc.add(j) <= theta_max * abs_a && abs_a > best_abs {
                    best_abs = abs_a;
                    best_k = k;
                }
            }
        }
        k += 1;
    }

    if best_k == usize::MAX {
        best_k = min_k;
    }

    let best_col = *pi.add(best_k) as usize;
    let piv = *pa.add(best_k);
    let slack = if piv > 0.0 {
        *prc.add(best_col)
    } else {
        -*prc.add(best_col)
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_col,
        step,
        pivot: piv,
        theta_max,
    })
    }
}

/// Primal Harris two-pass ratio test (dense) using AVX-512F (8 rows/ZMM).
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn primal_ratio_test_dense(
    primal: &[f64],
    lower: &[f64],
    upper: &[f64],
    direction: &[f64],
    piv_tol: f64,
    feas_tol: f64,
) -> Option<RatioTestResult> {
    let n = primal.len();
    assert_eq!(lower.len(), n);
    assert_eq!(upper.len(), n);
    assert_eq!(direction.len(), n);
    unsafe {
    let px = primal.as_ptr();
    let plo = lower.as_ptr();
    let phi = upper.as_ptr();
    let pd = direction.as_ptr();

    let v_piv = _mm512_set1_pd(piv_tol);
    let v_npiv = _mm512_set1_pd(-piv_tol);
    let v_ftol = _mm512_set1_pd(feas_tol);
    let v_zero = _mm512_setzero_pd();
    let v_inf = _mm512_set1_pd(f64::INFINITY);
    let v_step = _mm512_set1_epi64(8);
    let v_base = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);

    let mut v_min_theta = v_inf;
    let mut v_min_idx = _mm512_set1_epi64(-1);
    let mut v_cur_idx = v_base;

    let mut i = 0;
    while i + 8 <= n {
        let vd = _mm512_loadu_pd(pd.add(i));
        let vlo = _mm512_loadu_pd(plo.add(i));
        let vhi = _mm512_loadu_pd(phi.add(i));

        let lo_fin = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_pd_512(vlo), v_inf);
        let hi_fin = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_pd_512(vhi), v_inf);

        let pos = lo_fin & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vd, v_piv);
        let neg = hi_fin & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd, v_npiv);
        let elig = pos | neg;

        if elig != 0 {
            let vx = _mm512_loadu_pd(px.add(i));
            let s_lo = _mm512_sub_pd(vx, vlo);
            let s_hi = _mm512_sub_pd(vhi, vx);
            let slack = _mm512_mask_blend_pd(neg, s_lo, s_hi);
            let abs_d = abs_pd_512(vd);
            let num = _mm512_max_pd(_mm512_add_pd(slack, v_ftol), v_zero);
            let ratio = _mm512_mask_div_pd(v_inf, elig, num, abs_d);
            let lt = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(ratio, v_min_theta);
            if lt != 0 {
                v_min_theta = _mm512_mask_blend_pd(lt, v_min_theta, ratio);
                v_min_idx = _mm512_mask_blend_epi64(lt, v_min_idx, v_cur_idx);
            }
        }
        v_cur_idx = _mm512_add_epi64(v_cur_idx, v_step);
        i += 8;
    }

    let lane_t: [f64; 8] = core::mem::transmute(v_min_theta);
    let lane_i: [i64; 8] = core::mem::transmute(v_min_idx);
    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;
    for lane in 0..8 {
        let idx = lane_i[lane];
        let t = lane_t[lane];
        if idx >= 0 {
            let u = idx as usize;
            if t < theta_max || (t == theta_max && u < min_idx) {
                theta_max = t;
                min_idx = u;
            }
        }
    }

    while i < n {
        let d = *pd.add(i);
        if d > piv_tol && (*plo.add(i)).is_finite() {
            let ratio = (*px.add(i) - *plo.add(i) + feas_tol).max(0.0) / d;
            if ratio < theta_max {
                theta_max = ratio;
                min_idx = i;
            }
        } else if d < -piv_tol && (*phi.add(i)).is_finite() {
            let ratio = (*phi.add(i) - *px.add(i) + feas_tol).max(0.0) / (-d);
            if ratio < theta_max {
                theta_max = ratio;
                min_idx = i;
            }
        }
        i += 1;
    }

    if min_idx == usize::MAX {
        return None;
    }

    // Pass 2: division-free max |d| within Harris tolerance
    let v_theta = _mm512_set1_pd(theta_max);
    let mut v_best_abs = _mm512_set1_pd(-1.0);
    let mut v_best_idx = _mm512_set1_epi64(-1);
    v_cur_idx = v_base;

    i = 0;
    while i + 8 <= n {
        let vd = _mm512_loadu_pd(pd.add(i));
        let vlo = _mm512_loadu_pd(plo.add(i));
        let vhi = _mm512_loadu_pd(phi.add(i));

        let lo_fin = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_pd_512(vlo), v_inf);
        let hi_fin = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(abs_pd_512(vhi), v_inf);

        let pos = lo_fin & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vd, v_piv);
        let neg = hi_fin & _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vd, v_npiv);
        let elig = pos | neg;

        if elig != 0 {
            let vx = _mm512_loadu_pd(px.add(i));
            let s_lo = _mm512_sub_pd(vx, vlo);
            let s_hi = _mm512_sub_pd(vhi, vx);
            let slack = _mm512_mask_blend_pd(neg, s_lo, s_hi);
            let abs_d = abs_pd_512(vd);
            let ok = elig & _mm512_cmp_pd_mask::<_CMP_LE_OQ>(slack, _mm512_mul_pd(v_theta, abs_d));
            let gt = ok & _mm512_cmp_pd_mask::<_CMP_GT_OQ>(abs_d, v_best_abs);
            if gt != 0 {
                v_best_abs = _mm512_mask_blend_pd(gt, v_best_abs, abs_d);
                v_best_idx = _mm512_mask_blend_epi64(gt, v_best_idx, v_cur_idx);
            }
        }
        v_cur_idx = _mm512_add_epi64(v_cur_idx, v_step);
        i += 8;
    }

    let lane_a: [f64; 8] = core::mem::transmute(v_best_abs);
    let lane_bi: [i64; 8] = core::mem::transmute(v_best_idx);
    let mut best_idx = usize::MAX;
    let mut best_abs = -1.0f64;
    for lane in 0..8 {
        let idx = lane_bi[lane];
        let a = lane_a[lane];
        if idx >= 0 {
            let u = idx as usize;
            if a > best_abs || (a == best_abs && u < best_idx) {
                best_abs = a;
                best_idx = u;
            }
        }
    }

    while i < n {
        let d = *pd.add(i);
        if d > piv_tol && (*plo.add(i)).is_finite() {
            if *px.add(i) - *plo.add(i) <= theta_max * d && d > best_abs {
                best_abs = d;
                best_idx = i;
            }
        } else if d < -piv_tol && (*phi.add(i)).is_finite() {
            let abs_d = -d;
            if *phi.add(i) - *px.add(i) <= theta_max * abs_d && abs_d > best_abs {
                best_abs = abs_d;
                best_idx = i;
            }
        }
        i += 1;
    }

    if best_idx == usize::MAX {
        best_idx = min_idx;
    }

    let piv = *pd.add(best_idx);
    let slack = if piv > 0.0 {
        *px.add(best_idx) - *plo.add(best_idx)
    } else {
        *phi.add(best_idx) - *px.add(best_idx)
    };
    let step = (slack / piv.abs()).max(0.0);

    Some(RatioTestResult {
        index: best_idx,
        step,
        pivot: piv,
        theta_max,
    })
    }
}

/// Dense reduced-cost update using AVX-512F FMA (4x unrolled = 32 f64/iter):
/// `reduced_costs[j] -= step * pivot_row[j]`.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn update_reduced_costs_dense(reduced_costs: &mut [f64], pivot_row: &[f64], step: f64) {
    assert_eq!(
        reduced_costs.len(),
        pivot_row.len(),
        "update_reduced_costs_dense: slice length mismatch"
    );
    if step == 0.0 {
        return;
    }
    unsafe {
    let n = reduced_costs.len();
    let prc = reduced_costs.as_mut_ptr();
    let pa = pivot_row.as_ptr();
    let vs = _mm512_set1_pd(step);

    let mut i = 0;
    while i + 32 <= n {
        let a0 = _mm512_loadu_pd(pa.add(i));
        let r0 = _mm512_loadu_pd(prc.add(i));
        _mm512_storeu_pd(prc.add(i), _mm512_fnmadd_pd(vs, a0, r0));

        let a1 = _mm512_loadu_pd(pa.add(i + 8));
        let r1 = _mm512_loadu_pd(prc.add(i + 8));
        _mm512_storeu_pd(prc.add(i + 8), _mm512_fnmadd_pd(vs, a1, r1));

        let a2 = _mm512_loadu_pd(pa.add(i + 16));
        let r2 = _mm512_loadu_pd(prc.add(i + 16));
        _mm512_storeu_pd(prc.add(i + 16), _mm512_fnmadd_pd(vs, a2, r2));

        let a3 = _mm512_loadu_pd(pa.add(i + 24));
        let r3 = _mm512_loadu_pd(prc.add(i + 24));
        _mm512_storeu_pd(prc.add(i + 24), _mm512_fnmadd_pd(vs, a3, r3));

        i += 32;
    }

    while i + 8 <= n {
        let av = _mm512_loadu_pd(pa.add(i));
        let rv = _mm512_loadu_pd(prc.add(i));
        _mm512_storeu_pd(prc.add(i), _mm512_fnmadd_pd(vs, av, rv));
        i += 8;
    }

    while i < n {
        *prc.add(i) = (-step).mul_add(*pa.add(i), *prc.add(i));
        i += 1;
    }
    }
}

/// Dual steepest-edge (Forrest-Goldfarb) dense weight update using AVX-512F FMA (2x unrolled = 16 rows/iter).
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn update_dse_weights_dense(
    weights: &mut [f64],
    tau: &[f64],
    alpha_col: &[f64],
    pivot_row: usize,
    pivot_val: f64,
    rho_p_norm2: f64,
    min_weight: f64,
) {
    let m = weights.len();
    assert_eq!(tau.len(), m);
    assert_eq!(alpha_col.len(), m);
    assert!(pivot_row < m);
    unsafe {
    let inv_piv = 1.0 / pivot_val;
    let two_inv_piv = 2.0 * inv_piv;
    let piv_scale = rho_p_norm2 * inv_piv * inv_piv;

    let v_two = _mm512_set1_pd(two_inv_piv);
    let v_scale = _mm512_set1_pd(piv_scale);
    let v_min = _mm512_set1_pd(min_weight);

    let pw = weights.as_mut_ptr();
    let pt = tau.as_ptr();
    let pa = alpha_col.as_ptr();

    let mut i = 0;
    while i + 16 <= m {
        let w0 = _mm512_loadu_pd(pw.add(i));
        let t0 = _mm512_loadu_pd(pt.add(i));
        let a0 = _mm512_loadu_pd(pa.add(i));
        let u0 = _mm512_fnmadd_pd(_mm512_mul_pd(v_two, a0), t0, w0);
        let r0 = _mm512_fmadd_pd(_mm512_mul_pd(a0, a0), v_scale, u0);
        _mm512_storeu_pd(pw.add(i), _mm512_max_pd(r0, v_min));

        let w1 = _mm512_loadu_pd(pw.add(i + 8));
        let t1 = _mm512_loadu_pd(pt.add(i + 8));
        let a1 = _mm512_loadu_pd(pa.add(i + 8));
        let u1 = _mm512_fnmadd_pd(_mm512_mul_pd(v_two, a1), t1, w1);
        let r1 = _mm512_fmadd_pd(_mm512_mul_pd(a1, a1), v_scale, u1);
        _mm512_storeu_pd(pw.add(i + 8), _mm512_max_pd(r1, v_min));

        i += 16;
    }

    while i + 8 <= m {
        let vw = _mm512_loadu_pd(pw.add(i));
        let vt = _mm512_loadu_pd(pt.add(i));
        let va = _mm512_loadu_pd(pa.add(i));
        let u = _mm512_fnmadd_pd(_mm512_mul_pd(v_two, va), vt, vw);
        let r = _mm512_fmadd_pd(_mm512_mul_pd(va, va), v_scale, u);
        _mm512_storeu_pd(pw.add(i), _mm512_max_pd(r, v_min));
        i += 8;
    }

    while i < m {
        let a = *pa.add(i);
        let u = (-two_inv_piv * a).mul_add(*pt.add(i), *pw.add(i));
        let r = (a * a).mul_add(piv_scale, u);
        *pw.add(i) = if r > min_weight { r } else { min_weight };
        i += 1;
    }

    *pw.add(pivot_row) = if piv_scale > min_weight {
        piv_scale
    } else {
        min_weight
    };
    }
}

/// Devex dense weight update using AVX-512F (4x unrolled = 32 rows/iter).
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn update_devex_weights_dense(
    weights: &mut [f64],
    alpha_col: &[f64],
    pivot_row: usize,
    pivot_val: f64,
    pivot_weight: f64,
    min_weight: f64,
) {
    let m = weights.len();
    assert_eq!(alpha_col.len(), m);
    assert!(pivot_row < m);
    unsafe {
    let inv_piv = 1.0 / pivot_val;
    let scale = pivot_weight * inv_piv * inv_piv;
    let v_scale = _mm512_set1_pd(scale);
    let v_min = _mm512_set1_pd(min_weight);

    let pw = weights.as_mut_ptr();
    let pa = alpha_col.as_ptr();

    let mut i = 0;
    while i + 32 <= m {
        let w0 = _mm512_loadu_pd(pw.add(i));
        let a0 = _mm512_loadu_pd(pa.add(i));
        let c0 = _mm512_mul_pd(_mm512_mul_pd(a0, a0), v_scale);
        _mm512_storeu_pd(pw.add(i), _mm512_max_pd(_mm512_max_pd(w0, c0), v_min));

        let w1 = _mm512_loadu_pd(pw.add(i + 8));
        let a1 = _mm512_loadu_pd(pa.add(i + 8));
        let c1 = _mm512_mul_pd(_mm512_mul_pd(a1, a1), v_scale);
        _mm512_storeu_pd(pw.add(i + 8), _mm512_max_pd(_mm512_max_pd(w1, c1), v_min));

        let w2 = _mm512_loadu_pd(pw.add(i + 16));
        let a2 = _mm512_loadu_pd(pa.add(i + 16));
        let c2 = _mm512_mul_pd(_mm512_mul_pd(a2, a2), v_scale);
        _mm512_storeu_pd(pw.add(i + 16), _mm512_max_pd(_mm512_max_pd(w2, c2), v_min));

        let w3 = _mm512_loadu_pd(pw.add(i + 24));
        let a3 = _mm512_loadu_pd(pa.add(i + 24));
        let c3 = _mm512_mul_pd(_mm512_mul_pd(a3, a3), v_scale);
        _mm512_storeu_pd(pw.add(i + 24), _mm512_max_pd(_mm512_max_pd(w3, c3), v_min));

        i += 32;
    }

    while i + 8 <= m {
        let vw = _mm512_loadu_pd(pw.add(i));
        let va = _mm512_loadu_pd(pa.add(i));
        let cand = _mm512_mul_pd(_mm512_mul_pd(va, va), v_scale);
        _mm512_storeu_pd(pw.add(i), _mm512_max_pd(_mm512_max_pd(vw, cand), v_min));
        i += 8;
    }

    while i < m {
        let a = *pa.add(i);
        let cand = (a * a) * scale;
        let w = (*pw.add(i)).max(cand);
        *pw.add(i) = if w > min_weight { w } else { min_weight };
        i += 1;
    }

    *pw.add(pivot_row) = if scale > min_weight { scale } else { min_weight };
    }
}

/// AVX-512F 8x8 f64 DGEMM microkernel (8 ZMM accumulators, 4x K-unrolled).
///
/// Computes `C[0..8, 0..8] = beta * C[0..8, 0..8] + alpha * A_packed[8 x k] * B_packed[k x 8]`.
/// - `a_packed[p * 8 + r] = A[r, p]` (column-major K-panel, len >= `8 * k`)
/// - `b_packed[p * 8 + j] = B[p, j]` (row-major K-panel, len >= `8 * k`)
/// - `c` is row-major with leading dimension `ldc >= 8`.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn dgemm_microkernel_8x8(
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
    unsafe {
    let mut c0 = _mm512_setzero_pd();
    let mut c1 = _mm512_setzero_pd();
    let mut c2 = _mm512_setzero_pd();
    let mut c3 = _mm512_setzero_pd();
    let mut c4 = _mm512_setzero_pd();
    let mut c5 = _mm512_setzero_pd();
    let mut c6 = _mm512_setzero_pd();
    let mut c7 = _mm512_setzero_pd();

    let mut pa = a_packed.as_ptr();
    let mut pb = b_packed.as_ptr();

    macro_rules! rank1_step {
        ($pa:expr, $pb:expr) => {
            let bv = _mm512_loadu_pd($pb);
            c0 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa), bv, c0);
            c1 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(1)), bv, c1);
            c2 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(2)), bv, c2);
            c3 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(3)), bv, c3);
            c4 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(4)), bv, c4);
            c5 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(5)), bv, c5);
            c6 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(6)), bv, c6);
            c7 = _mm512_fmadd_pd(_mm512_set1_pd(*$pa.add(7)), bv, c7);
        };
    }

    let mut p = 0;
    while p + 4 <= k {
        rank1_step!(pa, pb);
        rank1_step!(pa.add(8), pb.add(8));
        rank1_step!(pa.add(16), pb.add(16));
        rank1_step!(pa.add(24), pb.add(24));
        pa = pa.add(32);
        pb = pb.add(32);
        p += 4;
    }
    while p < k {
        rank1_step!(pa, pb);
        pa = pa.add(8);
        pb = pb.add(8);
        p += 1;
    }

    let pc = c.as_mut_ptr();
    let v_alpha = _mm512_set1_pd(alpha);
    let accs = [c0, c1, c2, c3, c4, c5, c6, c7];

    if beta == 0.0 {
        for (r, &acc) in accs.iter().enumerate() {
            _mm512_storeu_pd(pc.add(r * ldc), _mm512_mul_pd(v_alpha, acc));
        }
    } else if beta == 1.0 {
        for (r, &acc) in accs.iter().enumerate() {
            let dst = pc.add(r * ldc);
            let old = _mm512_loadu_pd(dst);
            _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, acc, old));
        }
    } else {
        let v_beta = _mm512_set1_pd(beta);
        for (r, &acc) in accs.iter().enumerate() {
            let dst = pc.add(r * ldc);
            let old = _mm512_loadu_pd(dst);
            _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, acc, _mm512_mul_pd(v_beta, old)));
        }
    }
    }
}

/// AVX-512F 8x16 f64 DGEMM microkernel (16 ZMM accumulators, 2x K-unrolled).
///
/// Used inside blocked `dgemm_nn` and `dsyrk_lower` for higher arithmetic intensity
/// (16 FMAs per 2 B-loads + 8 A-broadcasts, keeping both Zen 5 512-bit FMA pipes saturated).
///
/// - `a_packed`: len >= `8 * k`, `a_packed[p * 8 + r] = A[r, p]`
/// - `b_packed_lo`: len >= `8 * k`, `B[p, 0..8]`
/// - `b_packed_hi`: len >= `8 * k`, `B[p, 8..16]`
/// - `c`: row-major with `ldc >= 16`.
///
/// # Safety
/// Caller must ensure `avx512f` CPU feature is available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn dgemm_microkernel_8x16(
    k: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed_lo: &[f64],
    b_packed_hi: &[f64],
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    assert!(ldc >= 16);
    assert!(a_packed.len() >= k * 8);
    assert!(b_packed_lo.len() >= k * 8);
    assert!(b_packed_hi.len() >= k * 8);
    assert!(c.len() >= 7 * ldc + 16);
    unsafe {
    let mut c0l = _mm512_setzero_pd();
    let mut c0h = _mm512_setzero_pd();
    let mut c1l = _mm512_setzero_pd();
    let mut c1h = _mm512_setzero_pd();
    let mut c2l = _mm512_setzero_pd();
    let mut c2h = _mm512_setzero_pd();
    let mut c3l = _mm512_setzero_pd();
    let mut c3h = _mm512_setzero_pd();
    let mut c4l = _mm512_setzero_pd();
    let mut c4h = _mm512_setzero_pd();
    let mut c5l = _mm512_setzero_pd();
    let mut c5h = _mm512_setzero_pd();
    let mut c6l = _mm512_setzero_pd();
    let mut c6h = _mm512_setzero_pd();
    let mut c7l = _mm512_setzero_pd();
    let mut c7h = _mm512_setzero_pd();

    let mut pa = a_packed.as_ptr();
    let mut pbl = b_packed_lo.as_ptr();
    let mut pbh = b_packed_hi.as_ptr();

    macro_rules! rank1_8x16 {
        ($pa:expr, $pbl:expr, $pbh:expr) => {
            let bl = _mm512_loadu_pd($pbl);
            let bh = _mm512_loadu_pd($pbh);

            let a0 = _mm512_set1_pd(*$pa);
            c0l = _mm512_fmadd_pd(a0, bl, c0l);
            c0h = _mm512_fmadd_pd(a0, bh, c0h);

            let a1 = _mm512_set1_pd(*$pa.add(1));
            c1l = _mm512_fmadd_pd(a1, bl, c1l);
            c1h = _mm512_fmadd_pd(a1, bh, c1h);

            let a2 = _mm512_set1_pd(*$pa.add(2));
            c2l = _mm512_fmadd_pd(a2, bl, c2l);
            c2h = _mm512_fmadd_pd(a2, bh, c2h);

            let a3 = _mm512_set1_pd(*$pa.add(3));
            c3l = _mm512_fmadd_pd(a3, bl, c3l);
            c3h = _mm512_fmadd_pd(a3, bh, c3h);

            let a4 = _mm512_set1_pd(*$pa.add(4));
            c4l = _mm512_fmadd_pd(a4, bl, c4l);
            c4h = _mm512_fmadd_pd(a4, bh, c4h);

            let a5 = _mm512_set1_pd(*$pa.add(5));
            c5l = _mm512_fmadd_pd(a5, bl, c5l);
            c5h = _mm512_fmadd_pd(a5, bh, c5h);

            let a6 = _mm512_set1_pd(*$pa.add(6));
            c6l = _mm512_fmadd_pd(a6, bl, c6l);
            c6h = _mm512_fmadd_pd(a6, bh, c6h);

            let a7 = _mm512_set1_pd(*$pa.add(7));
            c7l = _mm512_fmadd_pd(a7, bl, c7l);
            c7h = _mm512_fmadd_pd(a7, bh, c7h);
        };
    }

    let mut p = 0;
    while p + 2 <= k {
        rank1_8x16!(pa, pbl, pbh);
        rank1_8x16!(pa.add(8), pbl.add(8), pbh.add(8));
        pa = pa.add(16);
        pbl = pbl.add(16);
        pbh = pbh.add(16);
        p += 2;
    }
    while p < k {
        rank1_8x16!(pa, pbl, pbh);
        pa = pa.add(8);
        pbl = pbl.add(8);
        pbh = pbh.add(8);
        p += 1;
    }

    let pc = c.as_mut_ptr();
    let v_alpha = _mm512_set1_pd(alpha);
    let pairs = [
        (c0l, c0h),
        (c1l, c1h),
        (c2l, c2h),
        (c3l, c3h),
        (c4l, c4h),
        (c5l, c5h),
        (c6l, c6h),
        (c7l, c7h),
    ];

    if beta == 0.0 {
        for (r, &(lo, hi)) in pairs.iter().enumerate() {
            let dst = pc.add(r * ldc);
            _mm512_storeu_pd(dst, _mm512_mul_pd(v_alpha, lo));
            _mm512_storeu_pd(dst.add(8), _mm512_mul_pd(v_alpha, hi));
        }
    } else if beta == 1.0 {
        for (r, &(lo, hi)) in pairs.iter().enumerate() {
            let dst = pc.add(r * ldc);
            let old_l = _mm512_loadu_pd(dst);
            let old_h = _mm512_loadu_pd(dst.add(8));
            _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, lo, old_l));
            _mm512_storeu_pd(dst.add(8), _mm512_fmadd_pd(v_alpha, hi, old_h));
        }
    } else {
        let v_beta = _mm512_set1_pd(beta);
        for (r, &(lo, hi)) in pairs.iter().enumerate() {
            let dst = pc.add(r * ldc);
            let old_l = _mm512_loadu_pd(dst);
            let old_h = _mm512_loadu_pd(dst.add(8));
            _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, lo, _mm512_mul_pd(v_beta, old_l)));
            _mm512_storeu_pd(
                dst.add(8),
                _mm512_fmadd_pd(v_alpha, hi, _mm512_mul_pd(v_beta, old_h)),
            );
        }
    }
    }
}

/// AVX-512F 8x24 f64 DGEMM microkernel (24 ZMM accumulators + 3 B loads + 1 A broadcast = 28/32 ZMMs).
///
/// Zero register spills on AVX-512's 32 ZMM registers; delivers 24 FMAs (384 FLOPs) per K step
/// across 3 B loads + 8 A broadcasts, saturating both Zen 5 512-bit FMA pipes.
///
/// # Safety
/// Caller must ensure `avx512f` and `fma` CPU features are available.
#[target_feature(enable = "avx512f", enable = "fma")]
pub unsafe fn dgemm_microkernel_8x24(
    k: usize,
    alpha: f64,
    a_packed: &[f64],
    b0: &[f64],
    b1: &[f64],
    b2: &[f64],
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    assert!(ldc >= 24);
    assert!(a_packed.len() >= k * 8);
    assert!(b0.len() >= k * 8);
    assert!(b1.len() >= k * 8);
    assert!(b2.len() >= k * 8);
    assert!(c.len() >= 7 * ldc + 24);

    unsafe {
        let mut c00 = _mm512_setzero_pd();
        let mut c01 = _mm512_setzero_pd();
        let mut c02 = _mm512_setzero_pd();
        let mut c10 = _mm512_setzero_pd();
        let mut c11 = _mm512_setzero_pd();
        let mut c12 = _mm512_setzero_pd();
        let mut c20 = _mm512_setzero_pd();
        let mut c21 = _mm512_setzero_pd();
        let mut c22 = _mm512_setzero_pd();
        let mut c30 = _mm512_setzero_pd();
        let mut c31 = _mm512_setzero_pd();
        let mut c32 = _mm512_setzero_pd();
        let mut c40 = _mm512_setzero_pd();
        let mut c41 = _mm512_setzero_pd();
        let mut c42 = _mm512_setzero_pd();
        let mut c50 = _mm512_setzero_pd();
        let mut c51 = _mm512_setzero_pd();
        let mut c52 = _mm512_setzero_pd();
        let mut c60 = _mm512_setzero_pd();
        let mut c61 = _mm512_setzero_pd();
        let mut c62 = _mm512_setzero_pd();
        let mut c70 = _mm512_setzero_pd();
        let mut c71 = _mm512_setzero_pd();
        let mut c72 = _mm512_setzero_pd();

        let mut pa = a_packed.as_ptr();
        let mut pb0 = b0.as_ptr();
        let mut pb1 = b1.as_ptr();
        let mut pb2 = b2.as_ptr();

        macro_rules! rank1_8x24 {
            ($pa:expr, $pb0:expr, $pb1:expr, $pb2:expr) => {
                let vb0 = _mm512_loadu_pd($pb0);
                let vb1 = _mm512_loadu_pd($pb1);
                let vb2 = _mm512_loadu_pd($pb2);

                let a0 = _mm512_set1_pd(*$pa);
                c00 = _mm512_fmadd_pd(a0, vb0, c00);
                c01 = _mm512_fmadd_pd(a0, vb1, c01);
                c02 = _mm512_fmadd_pd(a0, vb2, c02);

                let a1 = _mm512_set1_pd(*$pa.add(1));
                c10 = _mm512_fmadd_pd(a1, vb0, c10);
                c11 = _mm512_fmadd_pd(a1, vb1, c11);
                c12 = _mm512_fmadd_pd(a1, vb2, c12);

                let a2 = _mm512_set1_pd(*$pa.add(2));
                c20 = _mm512_fmadd_pd(a2, vb0, c20);
                c21 = _mm512_fmadd_pd(a2, vb1, c21);
                c22 = _mm512_fmadd_pd(a2, vb2, c22);

                let a3 = _mm512_set1_pd(*$pa.add(3));
                c30 = _mm512_fmadd_pd(a3, vb0, c30);
                c31 = _mm512_fmadd_pd(a3, vb1, c31);
                c32 = _mm512_fmadd_pd(a3, vb2, c32);

                let a4 = _mm512_set1_pd(*$pa.add(4));
                c40 = _mm512_fmadd_pd(a4, vb0, c40);
                c41 = _mm512_fmadd_pd(a4, vb1, c41);
                c42 = _mm512_fmadd_pd(a4, vb2, c42);

                let a5 = _mm512_set1_pd(*$pa.add(5));
                c50 = _mm512_fmadd_pd(a5, vb0, c50);
                c51 = _mm512_fmadd_pd(a5, vb1, c51);
                c52 = _mm512_fmadd_pd(a5, vb2, c52);

                let a6 = _mm512_set1_pd(*$pa.add(6));
                c60 = _mm512_fmadd_pd(a6, vb0, c60);
                c61 = _mm512_fmadd_pd(a6, vb1, c61);
                c62 = _mm512_fmadd_pd(a6, vb2, c62);

                let a7 = _mm512_set1_pd(*$pa.add(7));
                c70 = _mm512_fmadd_pd(a7, vb0, c70);
                c71 = _mm512_fmadd_pd(a7, vb1, c71);
                c72 = _mm512_fmadd_pd(a7, vb2, c72);
            };
        }

        let mut p = 0;
        while p + 2 <= k {
            rank1_8x24!(pa, pb0, pb1, pb2);
            rank1_8x24!(pa.add(8), pb0.add(8), pb1.add(8), pb2.add(8));
            pa = pa.add(16);
            pb0 = pb0.add(16);
            pb1 = pb1.add(16);
            pb2 = pb2.add(16);
            p += 2;
        }
        while p < k {
            rank1_8x24!(pa, pb0, pb1, pb2);
            pa = pa.add(8);
            pb0 = pb0.add(8);
            pb1 = pb1.add(8);
            pb2 = pb2.add(8);
            p += 1;
        }

        let pc = c.as_mut_ptr();
        let v_alpha = _mm512_set1_pd(alpha);
        let triples = [
            (c00, c01, c02),
            (c10, c11, c12),
            (c20, c21, c22),
            (c30, c31, c32),
            (c40, c41, c42),
            (c50, c51, c52),
            (c60, c61, c62),
            (c70, c71, c72),
        ];

        if beta == 0.0 {
            for (r, &(t0, t1, t2)) in triples.iter().enumerate() {
                let dst = pc.add(r * ldc);
                _mm512_storeu_pd(dst, _mm512_mul_pd(v_alpha, t0));
                _mm512_storeu_pd(dst.add(8), _mm512_mul_pd(v_alpha, t1));
                _mm512_storeu_pd(dst.add(16), _mm512_mul_pd(v_alpha, t2));
            }
        } else if beta == 1.0 {
            for (r, &(t0, t1, t2)) in triples.iter().enumerate() {
                let dst = pc.add(r * ldc);
                let o0 = _mm512_loadu_pd(dst);
                let o1 = _mm512_loadu_pd(dst.add(8));
                let o2 = _mm512_loadu_pd(dst.add(16));
                _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, t0, o0));
                _mm512_storeu_pd(dst.add(8), _mm512_fmadd_pd(v_alpha, t1, o1));
                _mm512_storeu_pd(dst.add(16), _mm512_fmadd_pd(v_alpha, t2, o2));
            }
        } else {
            let v_beta = _mm512_set1_pd(beta);
            for (r, &(t0, t1, t2)) in triples.iter().enumerate() {
                let dst = pc.add(r * ldc);
                let o0 = _mm512_loadu_pd(dst);
                let o1 = _mm512_loadu_pd(dst.add(8));
                let o2 = _mm512_loadu_pd(dst.add(16));
                _mm512_storeu_pd(dst, _mm512_fmadd_pd(v_alpha, t0, _mm512_mul_pd(v_beta, o0)));
                _mm512_storeu_pd(dst.add(8), _mm512_fmadd_pd(v_alpha, t1, _mm512_mul_pd(v_beta, o1)));
                _mm512_storeu_pd(dst.add(16), _mm512_fmadd_pd(v_alpha, t2, _mm512_mul_pd(v_beta, o2)));
            }
        }
    }
}
