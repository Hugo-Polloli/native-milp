//! x86_64 AVX2 + FMA fallback microkernels (4x f64 per YMM register).

#![cfg(target_arch = "x86_64")]

use core::arch::x86_64::*;

use crate::{FLAG_AT_LOWER, FLAG_AT_UPPER, RatioTestResult, WEIGHT_FLOOR, scalar};

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum256_pd(v: __m256d) -> f64 {
    let hi = _mm256_extractf128_pd::<1>(v);
    let lo = _mm256_castpd256_pd128(v);
    let sum128 = _mm_add_pd(lo, hi);
    let shuf = _mm_unpackhi_pd(sum128, sum128);
    _mm_cvtsd_f64(_mm_add_sd(sum128, shuf))
}

/// Dense dot product using AVX2 + FMA (4x unrolled = 16 f64/iter).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "dot_f64: slice length mismatch");
    unsafe {
        let n = a.len();
    let pa = a.as_ptr();
    let pb = b.as_ptr();

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut acc3 = _mm256_setzero_pd();

    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_pd(pa.add(i));
        let b0 = _mm256_loadu_pd(pb.add(i));
        acc0 = _mm256_fmadd_pd(a0, b0, acc0);

        let a1 = _mm256_loadu_pd(pa.add(i + 4));
        let b1 = _mm256_loadu_pd(pb.add(i + 4));
        acc1 = _mm256_fmadd_pd(a1, b1, acc1);

        let a2 = _mm256_loadu_pd(pa.add(i + 8));
        let b2 = _mm256_loadu_pd(pb.add(i + 8));
        acc2 = _mm256_fmadd_pd(a2, b2, acc2);

        let a3 = _mm256_loadu_pd(pa.add(i + 12));
        let b3 = _mm256_loadu_pd(pb.add(i + 12));
        acc3 = _mm256_fmadd_pd(a3, b3, acc3);

        i += 16;
    }

    acc0 = _mm256_add_pd(_mm256_add_pd(acc0, acc1), _mm256_add_pd(acc2, acc3));

    while i + 4 <= n {
        let av = _mm256_loadu_pd(pa.add(i));
        let bv = _mm256_loadu_pd(pb.add(i));
        acc0 = _mm256_fmadd_pd(av, bv, acc0);
        i += 4;
    }

    let mut sum = hsum256_pd(acc0);
    while i < n {
        sum = (*pa.add(i)).mul_add(*pb.add(i), sum);
        i += 1;
    }
    sum
    }
}

/// Dense AXPY using AVX2 + FMA (4x unrolled = 16 f64/iter).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn axpy_f64(alpha: f64, x: &[f64], y: &mut [f64]) {
    assert_eq!(x.len(), y.len(), "axpy_f64: slice length mismatch");
    if alpha == 0.0 {
        return;
    }
    unsafe {
    let n = x.len();
    let px = x.as_ptr();
    let py = y.as_mut_ptr();
    let va = _mm256_set1_pd(alpha);

    let mut i = 0;
    while i + 16 <= n {
        let x0 = _mm256_loadu_pd(px.add(i));
        let y0 = _mm256_loadu_pd(py.add(i));
        _mm256_storeu_pd(py.add(i), _mm256_fmadd_pd(va, x0, y0));

        let x1 = _mm256_loadu_pd(px.add(i + 4));
        let y1 = _mm256_loadu_pd(py.add(i + 4));
        _mm256_storeu_pd(py.add(i + 4), _mm256_fmadd_pd(va, x1, y1));

        let x2 = _mm256_loadu_pd(px.add(i + 8));
        let y2 = _mm256_loadu_pd(py.add(i + 8));
        _mm256_storeu_pd(py.add(i + 8), _mm256_fmadd_pd(va, x2, y2));

        let x3 = _mm256_loadu_pd(px.add(i + 12));
        let y3 = _mm256_loadu_pd(py.add(i + 12));
        _mm256_storeu_pd(py.add(i + 12), _mm256_fmadd_pd(va, x3, y3));

        i += 16;
    }

    while i + 4 <= n {
        let xv = _mm256_loadu_pd(px.add(i));
        let yv = _mm256_loadu_pd(py.add(i));
        _mm256_storeu_pd(py.add(i), _mm256_fmadd_pd(va, xv, yv));
        i += 4;
    }

    while i < n {
        *py.add(i) = alpha.mul_add(*px.add(i), *py.add(i));
        i += 1;
    }
    }
}

/// Sparse-dense dot product using AVX2 + FMA (4-way software-pipelined loads + YMM FMA).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn sparse_dot_f64(indices: &[u32], values: &[f64], dense: &[f64]) -> f64 {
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

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();

    let mut k = 0;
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
            "sparse_dot_f64: index out of bounds"
        );
        let d0 = _mm256_set_pd(*pd.add(i3), *pd.add(i2), *pd.add(i1), *pd.add(i0));
        let v0 = _mm256_loadu_pd(pv.add(k));
        acc0 = _mm256_fmadd_pd(v0, d0, acc0);

        let d1 = _mm256_set_pd(*pd.add(i7), *pd.add(i6), *pd.add(i5), *pd.add(i4));
        let v1 = _mm256_loadu_pd(pv.add(k + 4));
        acc1 = _mm256_fmadd_pd(v1, d1, acc1);

        k += 8;
    }

    acc0 = _mm256_add_pd(acc0, acc1);

    while k + 4 <= n {
        let i0 = *pi.add(k) as usize;
        let i1 = *pi.add(k + 1) as usize;
        let i2 = *pi.add(k + 2) as usize;
        let i3 = *pi.add(k + 3) as usize;
        assert!(
            i0 < dlen && i1 < dlen && i2 < dlen && i3 < dlen,
            "sparse_dot_f64: index out of bounds"
        );
        let d0 = _mm256_set_pd(*pd.add(i3), *pd.add(i2), *pd.add(i1), *pd.add(i0));
        let v0 = _mm256_loadu_pd(pv.add(k));
        acc0 = _mm256_fmadd_pd(v0, d0, acc0);
        k += 4;
    }

    let mut sum = hsum256_pd(acc0);
    while k < n {
        let idx = *pi.add(k) as usize;
        assert!(idx < dlen, "sparse_dot_f64: index out of bounds");
        sum = (*pv.add(k)).mul_add(*pd.add(idx), sum);
        k += 1;
    }
    sum
    }
}

/// Dual steepest-edge pricing scan using AVX2 (4 rows per YMM, skips division on feasible chunks).
///
/// # Safety
/// Caller must ensure `avx2` CPU feature is available.
#[target_feature(enable = "avx2")]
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

    let v_tol = _mm256_set1_pd(tol);
    let v_floor = _mm256_set1_pd(WEIGHT_FLOOR);
    let v_neg_one = _mm256_set1_pd(-1.0);
    let v_step = _mm256_set1_epi64x(4);

    let mut v_best_score = v_neg_one;
    let mut v_best_idx = _mm256_set1_epi64x(-1);
    let mut v_cur_idx = _mm256_set_epi64x(3, 2, 1, 0);

    let mut i = 0;
    while i + 4 <= n {
        let vx = _mm256_loadu_pd(px.add(i));
        let vlo = _mm256_loadu_pd(plo.add(i));
        let vhi = _mm256_loadu_pd(phi.add(i));

        let below = _mm256_sub_pd(vlo, vx);
        let above = _mm256_sub_pd(vx, vhi);
        let infeas = _mm256_max_pd(below, above);

        let cmp_tol = _mm256_cmp_pd::<_CMP_GT_OQ>(infeas, v_tol);
        if _mm256_movemask_pd(cmp_tol) != 0 {
            let vw = _mm256_max_pd(_mm256_loadu_pd(pw.add(i)), v_floor);
            let num = _mm256_mul_pd(infeas, infeas);
            let raw_score = _mm256_div_pd(num, vw);
            let score = _mm256_blendv_pd(v_neg_one, raw_score, cmp_tol);
            let gt = _mm256_cmp_pd::<_CMP_GT_OQ>(score, v_best_score);
            if _mm256_movemask_pd(gt) != 0 {
                v_best_score = _mm256_blendv_pd(v_best_score, score, gt);
                v_best_idx = _mm256_blendv_epi8(v_best_idx, v_cur_idx, _mm256_castpd_si256(gt));
            }
        }

        v_cur_idx = _mm256_add_epi64(v_cur_idx, v_step);
        i += 4;
    }

    let lane_scores: [f64; 4] = core::mem::transmute(v_best_score);
    let lane_idxs: [i64; 4] = core::mem::transmute(v_best_idx);

    let mut best_idx = usize::MAX;
    let mut best_score = -1.0f64;
    for lane in 0..4 {
        let idx = lane_idxs[lane];
        let s = lane_scores[lane];
        if idx >= 0 {
            let u = idx as usize;
            if s > best_score || (s == best_score && u < best_idx) {
                best_score = s;
                best_idx = u;
            }
        }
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

/// Dual Harris ratio test (dense) using AVX2.
///
/// # Safety
/// Caller must ensure `avx2` CPU feature is available.
#[target_feature(enable = "avx2")]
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

    let v_piv = _mm256_set1_pd(piv_tol);
    let v_npiv = _mm256_set1_pd(-piv_tol);
    let v_dtol = _mm256_set1_pd(dual_tol);
    let v_zero = _mm256_setzero_pd();
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let v_sign = _mm256_set1_pd(-0.0);

    let mut v_min_theta = v_inf;
    let mut v_min_idx = _mm256_set1_epi64x(-1);
    let mut v_cur_idx = _mm256_set_epi64x(3, 2, 1, 0);
    let v_step = _mm256_set1_epi64x(4);

    // Pass 1: find Harris theta_max
    let mut j = 0;
    while j + 4 <= n {
        let f4 = core::ptr::read_unaligned(pf.add(j) as *const u32);
        if f4 != 0 {
            let f_lo = _mm256_set_epi64x(
                -((((f4 >> 24) & FLAG_AT_LOWER as u32) != 0) as i64),
                -((((f4 >> 16) & FLAG_AT_LOWER as u32) != 0) as i64),
                -((((f4 >> 8) & FLAG_AT_LOWER as u32) != 0) as i64),
                -(((f4 & FLAG_AT_LOWER as u32) != 0) as i64),
            );
            let f_hi = _mm256_set_epi64x(
                -((((f4 >> 24) & FLAG_AT_UPPER as u32) != 0) as i64),
                -((((f4 >> 16) & FLAG_AT_UPPER as u32) != 0) as i64),
                -((((f4 >> 8) & FLAG_AT_UPPER as u32) != 0) as i64),
                -(((f4 & FLAG_AT_UPPER as u32) != 0) as i64),
            );

            let va = _mm256_loadu_pd(pa.add(j));
            let pos = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(va, v_piv), _mm256_castsi256_pd(f_lo));
            let neg = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(va, v_npiv), _mm256_castsi256_pd(f_hi));
            let elig = _mm256_or_pd(pos, neg);

            if _mm256_movemask_pd(elig) != 0 {
                let vrc = _mm256_loadu_pd(prc.add(j));
                let slack = _mm256_blendv_pd(vrc, _mm256_xor_pd(vrc, v_sign), neg);
                let abs_a = _mm256_andnot_pd(v_sign, va);
                let num = _mm256_max_pd(_mm256_add_pd(slack, v_dtol), v_zero);
                let safe_abs_a = _mm256_blendv_pd(_mm256_set1_pd(1.0), abs_a, elig);
                let ratio = _mm256_blendv_pd(v_inf, _mm256_div_pd(num, safe_abs_a), elig);
                let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(ratio, v_min_theta);
                if _mm256_movemask_pd(lt) != 0 {
                    v_min_theta = _mm256_blendv_pd(v_min_theta, ratio, lt);
                    v_min_idx = _mm256_blendv_epi8(v_min_idx, v_cur_idx, _mm256_castpd_si256(lt));
                }
            }
        }
        v_cur_idx = _mm256_add_epi64(v_cur_idx, v_step);
        j += 4;
    }

    let lane_t: [f64; 4] = core::mem::transmute(v_min_theta);
    let lane_i: [i64; 4] = core::mem::transmute(v_min_idx);
    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;
    for lane in 0..4 {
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

    // Pass 2: largest |alpha| within slack <= theta_max * |alpha| (division-free!)
    let v_theta = _mm256_set1_pd(theta_max);
    let mut v_best_abs = _mm256_set1_pd(-1.0);
    let mut v_best_idx = _mm256_set1_epi64x(-1);
    v_cur_idx = _mm256_set_epi64x(3, 2, 1, 0);

    j = 0;
    while j + 4 <= n {
        let f4 = core::ptr::read_unaligned(pf.add(j) as *const u32);
        if f4 != 0 {
            let f_lo = _mm256_set_epi64x(
                -((((f4 >> 24) & FLAG_AT_LOWER as u32) != 0) as i64),
                -((((f4 >> 16) & FLAG_AT_LOWER as u32) != 0) as i64),
                -((((f4 >> 8) & FLAG_AT_LOWER as u32) != 0) as i64),
                -(((f4 & FLAG_AT_LOWER as u32) != 0) as i64),
            );
            let f_hi = _mm256_set_epi64x(
                -((((f4 >> 24) & FLAG_AT_UPPER as u32) != 0) as i64),
                -((((f4 >> 16) & FLAG_AT_UPPER as u32) != 0) as i64),
                -((((f4 >> 8) & FLAG_AT_UPPER as u32) != 0) as i64),
                -(((f4 & FLAG_AT_UPPER as u32) != 0) as i64),
            );

            let va = _mm256_loadu_pd(pa.add(j));
            let pos = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(va, v_piv), _mm256_castsi256_pd(f_lo));
            let neg = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(va, v_npiv), _mm256_castsi256_pd(f_hi));
            let elig = _mm256_or_pd(pos, neg);

            if _mm256_movemask_pd(elig) != 0 {
                let vrc = _mm256_loadu_pd(prc.add(j));
                let slack = _mm256_blendv_pd(vrc, _mm256_xor_pd(vrc, v_sign), neg);
                let abs_a = _mm256_andnot_pd(v_sign, va);
                let bound = _mm256_mul_pd(v_theta, abs_a);
                let ok = _mm256_and_pd(elig, _mm256_cmp_pd::<_CMP_LE_OQ>(slack, bound));
                let gt = _mm256_and_pd(ok, _mm256_cmp_pd::<_CMP_GT_OQ>(abs_a, v_best_abs));
                if _mm256_movemask_pd(gt) != 0 {
                    v_best_abs = _mm256_blendv_pd(v_best_abs, abs_a, gt);
                    v_best_idx = _mm256_blendv_epi8(v_best_idx, v_cur_idx, _mm256_castpd_si256(gt));
                }
            }
        }
        v_cur_idx = _mm256_add_epi64(v_cur_idx, v_step);
        j += 4;
    }

    let lane_a: [f64; 4] = core::mem::transmute(v_best_abs);
    let lane_bi: [i64; 4] = core::mem::transmute(v_best_idx);
    let mut best_idx = usize::MAX;
    let mut best_abs = -1.0f64;
    for lane in 0..4 {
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

/// Primal Harris ratio test (dense) using AVX2.
///
/// # Safety
/// Caller must ensure `avx2` CPU feature is available.
#[target_feature(enable = "avx2")]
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

    let v_piv = _mm256_set1_pd(piv_tol);
    let v_npiv = _mm256_set1_pd(-piv_tol);
    let v_ftol = _mm256_set1_pd(feas_tol);
    let v_zero = _mm256_setzero_pd();
    let v_inf = _mm256_set1_pd(f64::INFINITY);
    let v_sign = _mm256_set1_pd(-0.0);
    let v_step = _mm256_set1_epi64x(4);

    let mut v_min_theta = v_inf;
    let mut v_min_idx = _mm256_set1_epi64x(-1);
    let mut v_cur_idx = _mm256_set_epi64x(3, 2, 1, 0);

    let mut i = 0;
    while i + 4 <= n {
        let vd = _mm256_loadu_pd(pd.add(i));
        let vlo = _mm256_loadu_pd(plo.add(i));
        let vhi = _mm256_loadu_pd(phi.add(i));

        let lo_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(v_sign, vlo), v_inf);
        let hi_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(v_sign, vhi), v_inf);

        let pos = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(vd, v_piv), lo_fin);
        let neg = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vd, v_npiv), hi_fin);
        let elig = _mm256_or_pd(pos, neg);

        if _mm256_movemask_pd(elig) != 0 {
            let vx = _mm256_loadu_pd(px.add(i));
            let s_lo = _mm256_sub_pd(vx, vlo);
            let s_hi = _mm256_sub_pd(vhi, vx);
            let slack = _mm256_blendv_pd(s_lo, s_hi, neg);
            let abs_d = _mm256_andnot_pd(v_sign, vd);
            let num = _mm256_max_pd(_mm256_add_pd(slack, v_ftol), v_zero);
            let safe_d = _mm256_blendv_pd(_mm256_set1_pd(1.0), abs_d, elig);
            let ratio = _mm256_blendv_pd(v_inf, _mm256_div_pd(num, safe_d), elig);
            let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(ratio, v_min_theta);
            if _mm256_movemask_pd(lt) != 0 {
                v_min_theta = _mm256_blendv_pd(v_min_theta, ratio, lt);
                v_min_idx = _mm256_blendv_epi8(v_min_idx, v_cur_idx, _mm256_castpd_si256(lt));
            }
        }
        v_cur_idx = _mm256_add_epi64(v_cur_idx, v_step);
        i += 4;
    }

    let lane_t: [f64; 4] = core::mem::transmute(v_min_theta);
    let lane_i: [i64; 4] = core::mem::transmute(v_min_idx);
    let mut theta_max = f64::INFINITY;
    let mut min_idx = usize::MAX;
    for lane in 0..4 {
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

    let v_theta = _mm256_set1_pd(theta_max);
    let mut v_best_abs = _mm256_set1_pd(-1.0);
    let mut v_best_idx = _mm256_set1_epi64x(-1);
    v_cur_idx = _mm256_set_epi64x(3, 2, 1, 0);

    i = 0;
    while i + 4 <= n {
        let vd = _mm256_loadu_pd(pd.add(i));
        let vlo = _mm256_loadu_pd(plo.add(i));
        let vhi = _mm256_loadu_pd(phi.add(i));

        let lo_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(v_sign, vlo), v_inf);
        let hi_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(v_sign, vhi), v_inf);

        let pos = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(vd, v_piv), lo_fin);
        let neg = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(vd, v_npiv), hi_fin);
        let elig = _mm256_or_pd(pos, neg);

        if _mm256_movemask_pd(elig) != 0 {
            let vx = _mm256_loadu_pd(px.add(i));
            let s_lo = _mm256_sub_pd(vx, vlo);
            let s_hi = _mm256_sub_pd(vhi, vx);
            let slack = _mm256_blendv_pd(s_lo, s_hi, neg);
            let abs_d = _mm256_andnot_pd(v_sign, vd);
            let ok = _mm256_and_pd(
                elig,
                _mm256_cmp_pd::<_CMP_LE_OQ>(slack, _mm256_mul_pd(v_theta, abs_d)),
            );
            let gt = _mm256_and_pd(ok, _mm256_cmp_pd::<_CMP_GT_OQ>(abs_d, v_best_abs));
            if _mm256_movemask_pd(gt) != 0 {
                v_best_abs = _mm256_blendv_pd(v_best_abs, abs_d, gt);
                v_best_idx = _mm256_blendv_epi8(v_best_idx, v_cur_idx, _mm256_castpd_si256(gt));
            }
        }
        v_cur_idx = _mm256_add_epi64(v_cur_idx, v_step);
        i += 4;
    }

    let lane_a: [f64; 4] = core::mem::transmute(v_best_abs);
    let lane_bi: [i64; 4] = core::mem::transmute(v_best_idx);
    let mut best_idx = usize::MAX;
    let mut best_abs = -1.0f64;
    for lane in 0..4 {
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

/// Dense reduced-cost update using AVX2 + FMA: `rc[j] -= step * pivot_row[j]`.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn update_reduced_costs_dense(reduced_costs: &mut [f64], pivot_row: &[f64], step: f64) {
    unsafe { axpy_f64(-step, pivot_row, reduced_costs); }
}

/// Dual steepest-edge dense weight update using AVX2 + FMA.
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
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

    let v_two = _mm256_set1_pd(two_inv_piv);
    let v_scale = _mm256_set1_pd(piv_scale);
    let v_min = _mm256_set1_pd(min_weight);

    let pw = weights.as_mut_ptr();
    let pt = tau.as_ptr();
    let pa = alpha_col.as_ptr();

    let mut i = 0;
    while i + 4 <= m {
        let vw = _mm256_loadu_pd(pw.add(i));
        let vt = _mm256_loadu_pd(pt.add(i));
        let va = _mm256_loadu_pd(pa.add(i));

        let a2 = _mm256_mul_pd(va, va);
        let two_a = _mm256_mul_pd(v_two, va);
        let t1 = _mm256_fnmadd_pd(two_a, vt, vw);
        let t2 = _mm256_fmadd_pd(a2, v_scale, t1);
        _mm256_storeu_pd(pw.add(i), _mm256_max_pd(t2, v_min));
        i += 4;
    }

    while i < m {
        let a = *pa.add(i);
        let t1 = (-two_inv_piv * a).mul_add(*pt.add(i), *pw.add(i));
        let t2 = (a * a).mul_add(piv_scale, t1);
        *pw.add(i) = if t2 > min_weight { t2 } else { min_weight };
        i += 1;
    }

    *pw.add(pivot_row) = if piv_scale > min_weight {
        piv_scale
    } else {
        min_weight
    };
    }
}

/// Devex dense weight update using AVX2.
///
/// # Safety
/// Caller must ensure `avx2` CPU feature is available.
#[target_feature(enable = "avx2")]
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
    let v_scale = _mm256_set1_pd(scale);
    let v_min = _mm256_set1_pd(min_weight);

    let pw = weights.as_mut_ptr();
    let pa = alpha_col.as_ptr();

    let mut i = 0;
    while i + 4 <= m {
        let vw = _mm256_loadu_pd(pw.add(i));
        let va = _mm256_loadu_pd(pa.add(i));
        let cand = _mm256_mul_pd(_mm256_mul_pd(va, va), v_scale);
        _mm256_storeu_pd(pw.add(i), _mm256_max_pd(_mm256_max_pd(vw, cand), v_min));
        i += 4;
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

/// AVX2 + FMA 8x8 DGEMM microkernel (16 YMM accumulators = 8 rows x 2 YMM cols).
///
/// # Safety
/// Caller must ensure `avx2` and `fma` CPU features are available.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn dgemm_microkernel_8x8(
    k: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    assert!(ldc >= 8);
    assert!(a_packed.len() >= k * 8);
    assert!(b_packed.len() >= k * 8);
    assert!(c.len() >= 7 * ldc + 8);
    unsafe {
    // 8 rows x 2 YMM halves (lo: cols 0..4, hi: cols 4..8) = 16 YMM registers
    // Use 4x8 sub-tiles (8 YMM accs each) to avoid any spilling on 16-YMM AVX2.
    let pa = a_packed.as_ptr();
    let pb = b_packed.as_ptr();
    let pc = c.as_mut_ptr();
    let v_alpha = _mm256_set1_pd(alpha);
    let v_beta = _mm256_set1_pd(beta);

    for half in 0..2 {
        let r_off = half * 4;
        let mut c0_lo = _mm256_setzero_pd();
        let mut c0_hi = _mm256_setzero_pd();
        let mut c1_lo = _mm256_setzero_pd();
        let mut c1_hi = _mm256_setzero_pd();
        let mut c2_lo = _mm256_setzero_pd();
        let mut c2_hi = _mm256_setzero_pd();
        let mut c3_lo = _mm256_setzero_pd();
        let mut c3_hi = _mm256_setzero_pd();

        for p in 0..k {
            let ap = pa.add(p * 8 + r_off);
            let bp = pb.add(p * 8);
            let b_lo = _mm256_loadu_pd(bp);
            let b_hi = _mm256_loadu_pd(bp.add(4));

            let a0 = _mm256_set1_pd(*ap);
            c0_lo = _mm256_fmadd_pd(a0, b_lo, c0_lo);
            c0_hi = _mm256_fmadd_pd(a0, b_hi, c0_hi);

            let a1 = _mm256_set1_pd(*ap.add(1));
            c1_lo = _mm256_fmadd_pd(a1, b_lo, c1_lo);
            c1_hi = _mm256_fmadd_pd(a1, b_hi, c1_hi);

            let a2 = _mm256_set1_pd(*ap.add(2));
            c2_lo = _mm256_fmadd_pd(a2, b_lo, c2_lo);
            c2_hi = _mm256_fmadd_pd(a2, b_hi, c2_hi);

            let a3 = _mm256_set1_pd(*ap.add(3));
            c3_lo = _mm256_fmadd_pd(a3, b_lo, c3_lo);
            c3_hi = _mm256_fmadd_pd(a3, b_hi, c3_hi);
        }

        let rows = [
            (r_off, c0_lo, c0_hi),
            (r_off + 1, c1_lo, c1_hi),
            (r_off + 2, c2_lo, c2_hi),
            (r_off + 3, c3_lo, c3_hi),
        ];
        if beta == 0.0 {
            for (r, lo, hi) in rows {
                let dst = pc.add(r * ldc);
                _mm256_storeu_pd(dst, _mm256_mul_pd(v_alpha, lo));
                _mm256_storeu_pd(dst.add(4), _mm256_mul_pd(v_alpha, hi));
            }
        } else {
            for (r, lo, hi) in rows {
                let dst = pc.add(r * ldc);
                let old_lo = _mm256_loadu_pd(dst);
                let old_hi = _mm256_loadu_pd(dst.add(4));
                _mm256_storeu_pd(dst, _mm256_fmadd_pd(v_alpha, lo, _mm256_mul_pd(v_beta, old_lo)));
                _mm256_storeu_pd(
                    dst.add(4),
                    _mm256_fmadd_pd(v_alpha, hi, _mm256_mul_pd(v_beta, old_hi)),
                );
            }
        }
    }
    }
}

/// Sparse ratio test helper (delegates to scalar on AVX2).
#[inline]
pub fn ratio_test_sparse(
    indices: &[u32],
    alpha_values: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
) -> Option<RatioTestResult> {
    scalar::ratio_test_sparse(indices, alpha_values, reduced_costs, flags, piv_tol, dual_tol)
}
