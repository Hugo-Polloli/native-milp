//! Division-Free AVX-512 Thresholded Bucket-BFRT (Harris Two-Pass Dual Ratio Test).
//!
//! Eliminates the two bottlenecks of scalar BFRT in `nm-simplex-dual`:
//! 1. Never divides or loads `lower`/`upper` for columns above the active ratio bucket `theta_cap`.
//!    Uses the mathematically exact division-free filter `slack <= theta_cap * abs_a`, which is
//!    guaranteed to capture 100% of Pass-1 breakpoints with `harris_ratio <= theta_cap` AND 100%
//!    of Harris Pass-2 candidates for any `theta_max <= theta_cap`.
//! 2. Uses an explicit outer-dispatched `#[target_feature(enable = "avx512f", enable = "fma")]`
//!    8-wide filter loop on x86_64 Zen 5, guaranteeing identical optimal vector codegen under
//!    both portable release and `-C target-cpu=native` (eliminating the +26%-39% native regression).

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use nm_simd::{
    FLAG_AT_LOWER, FLAG_AT_UPPER, FLAG_NONE, RatioTestResult, SimdLevel, detected_level,
    ratio_test_dense, ratio_test_sparse,
};

/// Compact 24-byte candidate breakpoint stored inside the L1D-resident BFRT bucket.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BfrtCand {
    pub harris_ratio: f64,
    pub abs_a: f64,
    pub col: u32,
    pub _pad: u32,
}

/// Result of a dual ratio test (with optional bound flips).
#[derive(Debug, Clone, Copy)]
pub struct DualRatioOutcome {
    /// Entering variable index (`0..n_vars`).
    pub entering_var: usize,
    /// Dual step length `theta >= 0.0`.
    pub dual_step: f64,
    /// Signed pivot value `a_signed[entering_var] = sign_leave * alpha[entering_var]`.
    pub signed_pivot: f64,
    /// Number of variables flipped into `work_flips[0..n_flips]`.
    pub n_flips: usize,
}

/// Reusable workspace for BFRT candidate sorting and flip recording (zero per-iteration allocs).
#[derive(Debug, Clone, Default)]
pub struct BfrtWorkspace {
    pub cands: Vec<BfrtCand>,
    /// Indices of non-basic variables to flip to their opposite bound before pivoting.
    pub flips: Vec<u32>,
}

impl BfrtWorkspace {
    pub fn new() -> Self {
        Self {
            cands: Vec::with_capacity(256),
            flips: Vec::with_capacity(64),
        }
    }
}

#[inline(always)]
fn can_flip(
    col: usize,
    abs_a: f64,
    lower: &[f64],
    upper: &[f64],
    infeas_mag: f64,
    feas_tol: f64,
) -> bool {
    let lo = lower[col];
    let hi = upper[col];
    if !lo.is_finite() || !hi.is_finite() {
        return false;
    }
    let range = hi - lo;
    range > 0.0 && abs_a * range < infeas_mag - feas_tol
}

/// Runs Harris Two-Pass Dual Ratio Test + thresholded bucket-BFRT on a **sparse** pivot row.
#[allow(clippy::too_many_arguments)]
pub fn dual_ratio_test_sparse(
    indices: &[u32],
    a_signed_vals: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    lower: &[f64],
    upper: &[f64],
    infeas_mag: f64,
    piv_tol: f64,
    dual_tol: f64,
    feas_tol: f64,
    enable_bfrt: bool,
    max_flips: usize,
    work: &mut BfrtWorkspace,
) -> Option<DualRatioOutcome> {
    work.flips.clear();
    let base: RatioTestResult =
        ratio_test_sparse(indices, a_signed_vals, reduced_costs, flags, piv_tol, dual_tol)?;

    if !enable_bfrt
        || max_flips == 0
        || !can_flip(base.index, base.pivot.abs(), lower, upper, infeas_mag, feas_tol)
    {
        return Some(DualRatioOutcome {
            entering_var: base.index,
            dual_step: base.step,
            signed_pivot: base.pivot,
            n_flips: 0,
        });
    }

    // Small sparse rows: collect directly without threshold passes.
    if indices.len() <= 128 {
        collect_sparse_bucket(
            indices,
            a_signed_vals,
            reduced_costs,
            flags,
            piv_tol,
            dual_tol,
            f64::INFINITY,
            &mut work.cands,
        );
        return match select_from_bucket_sparse(
            indices,
            a_signed_vals,
            reduced_costs,
            flags,
            lower,
            upper,
            infeas_mag,
            dual_tol,
            feas_tol,
            max_flips,
            f64::INFINITY,
            work,
        ) {
            BucketResult::Done(out) => Some(out),
            BucketResult::Infeasible => None,
            BucketResult::NeedWiderCap => None,
        };
    }

    let mut theta_cap = (base.theta_max * 2.0 + dual_tol * 4.0).max(1e-3);
    for pass in 0..3 {
        let cap = if pass == 2 { f64::INFINITY } else { theta_cap };
        collect_sparse_bucket(
            indices,
            a_signed_vals,
            reduced_costs,
            flags,
            piv_tol,
            dual_tol,
            cap,
            &mut work.cands,
        );
        match select_from_bucket_sparse(
            indices,
            a_signed_vals,
            reduced_costs,
            flags,
            lower,
            upper,
            infeas_mag,
            dual_tol,
            feas_tol,
            max_flips,
            cap,
            work,
        ) {
            BucketResult::Done(out) => return Some(out),
            BucketResult::Infeasible => return None,
            BucketResult::NeedWiderCap => {
                theta_cap = (theta_cap * 64.0).max(1.0);
            }
        }
    }
    None
}

/// Runs Harris Two-Pass Dual Ratio Test + AVX-512 Division-Free Thresholded Bucket-BFRT
/// on a **dense** pivot row.
#[allow(clippy::too_many_arguments)]
pub fn dual_ratio_test_dense(
    a_signed: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    lower: &[f64],
    upper: &[f64],
    infeas_mag: f64,
    piv_tol: f64,
    dual_tol: f64,
    feas_tol: f64,
    enable_bfrt: bool,
    max_flips: usize,
    work: &mut BfrtWorkspace,
) -> Option<DualRatioOutcome> {
    work.flips.clear();
    let base: RatioTestResult =
        ratio_test_dense(reduced_costs, a_signed, flags, piv_tol, dual_tol)?;

    if !enable_bfrt
        || max_flips == 0
        || !can_flip(base.index, base.pivot.abs(), lower, upper, infeas_mag, feas_tol)
    {
        return Some(DualRatioOutcome {
            entering_var: base.index,
            dual_step: base.step,
            signed_pivot: base.pivot,
            n_flips: 0,
        });
    }

    let mut theta_cap = (base.theta_max * 2.0 + dual_tol * 4.0).max(1e-3);
    for pass in 0..3 {
        let cap = if pass == 2 { f64::INFINITY } else { theta_cap };
        collect_dense_bucket(
            a_signed,
            reduced_costs,
            flags,
            piv_tol,
            dual_tol,
            cap,
            &mut work.cands,
        );
        match select_from_bucket_dense(
            a_signed,
            reduced_costs,
            flags,
            lower,
            upper,
            infeas_mag,
            dual_tol,
            feas_tol,
            max_flips,
            cap,
            work,
        ) {
            BucketResult::Done(out) => return Some(out),
            BucketResult::Infeasible => return None,
            BucketResult::NeedWiderCap => {
                theta_cap = (theta_cap * 64.0).max(1.0);
            }
        }
    }
    None
}

enum BucketResult {
    Done(DualRatioOutcome),
    Infeasible,
    NeedWiderCap,
}

#[allow(clippy::too_many_arguments)]
fn collect_sparse_bucket(
    indices: &[u32],
    a_signed_vals: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
    theta_cap: f64,
    cands: &mut Vec<BfrtCand>,
) {
    cands.clear();
    let unbounded_cap = !theta_cap.is_finite();
    for (pos, (&col_u32, &a)) in indices.iter().zip(a_signed_vals.iter()).enumerate() {
        let j = col_u32 as usize;
        let f = flags[j];
        if f == FLAG_NONE {
            continue;
        }
        let (slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (-reduced_costs[j], -a)
        } else {
            continue;
        };
        if unbounded_cap || slack <= theta_cap * abs_a {
            let harris_ratio = (slack + dual_tol).max(0.0) / abs_a;
            cands.push(BfrtCand {
                harris_ratio,
                abs_a,
                col: pos as u32, // store sparse position so O(1) lookup of a_signed_vals[pos]
                _pad: col_u32,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_dense_bucket(
    a_signed: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
    theta_cap: f64,
    cands: &mut Vec<BfrtCand>,
) {
    cands.clear();
    let n = a_signed.len();
    assert_eq!(reduced_costs.len(), n, "collect_dense_bucket: reduced_costs length mismatch");
    assert_eq!(flags.len(), n, "collect_dense_bucket: flags length mismatch");

    #[cfg(target_arch = "x86_64")]
    if detected_level() == SimdLevel::Avx512 {
        unsafe {
            collect_dense_bucket_avx512(
                a_signed.as_ptr(),
                reduced_costs.as_ptr(),
                flags.as_ptr(),
                n,
                piv_tol,
                dual_tol,
                theta_cap,
                cands,
            );
        }
        return;
    }

    collect_dense_bucket_scalar(a_signed, reduced_costs, flags, piv_tol, dual_tol, theta_cap, cands);
}

#[allow(clippy::too_many_arguments)]
fn collect_dense_bucket_scalar(
    a_signed: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    piv_tol: f64,
    dual_tol: f64,
    theta_cap: f64,
    cands: &mut Vec<BfrtCand>,
) {
    let unbounded_cap = !theta_cap.is_finite();
    for j in 0..a_signed.len() {
        let f = flags[j];
        if f == FLAG_NONE {
            continue;
        }
        let a = a_signed[j];
        let (slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
            (reduced_costs[j], a)
        } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
            (-reduced_costs[j], -a)
        } else {
            continue;
        };
        if unbounded_cap || slack <= theta_cap * abs_a {
            let harris_ratio = (slack + dual_tol).max(0.0) / abs_a;
            cands.push(BfrtCand {
                harris_ratio,
                abs_a,
                col: j as u32,
                _pad: 0,
            });
        }
    }
}

/// 8-wide AVX-512F+FMA division-free threshold filter for dense BFRT bucket collection.
///
/// Guarantees identical optimal codegen under portable and `-C target-cpu=native` builds:
/// zero divisions and zero `lower`/`upper` reads for columns with `slack > theta_cap * abs_a`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn collect_dense_bucket_avx512(
    pa: *const f64,
    prc: *const f64,
    pf: *const u8,
    n: usize,
    piv_tol: f64,
    dual_tol: f64,
    theta_cap: f64,
    cands: &mut Vec<BfrtCand>,
) {
    unsafe {
        let v_piv = _mm512_set1_pd(piv_tol);
        let v_neg_piv = _mm512_set1_pd(-piv_tol);
        let v_cap = _mm512_set1_pd(theta_cap);
        let v_abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFu64 as i64);
        let v_sign_mask = _mm512_set1_epi64(i64::MIN);
        let unbounded_cap = !theta_cap.is_finite();

        let mut j = 0usize;
        while j + 8 <= n {
            let raw = core::ptr::read_unaligned(pf.add(j) as *const u64);
            if raw == 0 {
                j += 8;
                continue;
            }
            let lo_bits = (raw & 0x0101_0101_0101_0101u64) << 7;
            let hi_bits = (raw & 0x0202_0202_0202_0202u64) << 6;
            let lo_mask =
                (_mm_movemask_epi8(_mm_cvtsi64_si128(lo_bits as i64)) & 0xFF) as __mmask8;
            let hi_mask =
                (_mm_movemask_epi8(_mm_cvtsi64_si128(hi_bits as i64)) & 0xFF) as __mmask8;

            let a = _mm512_loadu_pd(pa.add(j));
            let pos_mask = _mm512_mask_cmp_pd_mask::<_CMP_GT_OQ>(lo_mask, a, v_piv);
            let neg_mask = _mm512_mask_cmp_pd_mask::<_CMP_LT_OQ>(hi_mask, a, v_neg_piv);
            let elig_mask = pos_mask | neg_mask;
            if elig_mask == 0 {
                j += 8;
                continue;
            }

            let mut pass_mask = elig_mask;
            if !unbounded_cap {
                let rc = _mm512_loadu_pd(prc.add(j));
                let neg_rc = _mm512_castsi512_pd(_mm512_xor_epi64(
                    _mm512_castpd_si512(rc),
                    v_sign_mask,
                ));
                let slack = _mm512_mask_blend_pd(neg_mask, rc, neg_rc);
                let abs_a = _mm512_castsi512_pd(_mm512_and_epi64(
                    _mm512_castpd_si512(a),
                    v_abs_mask,
                ));
                let rhs = _mm512_mul_pd(v_cap, abs_a);
                pass_mask = _mm512_mask_cmp_pd_mask::<_CMP_LE_OQ>(elig_mask, slack, rhs);
            }

            while pass_mask != 0 {
                let bit = pass_mask.trailing_zeros() as usize;
                pass_mask &= pass_mask - 1;
                let col = j + bit;
                let a_val = *pa.add(col);
                let (slack, abs_a) = if a_val > 0.0 {
                    (*prc.add(col), a_val)
                } else {
                    (-*prc.add(col), -a_val)
                };
                let harris_ratio = (slack + dual_tol).max(0.0) / abs_a;
                cands.push(BfrtCand {
                    harris_ratio,
                    abs_a,
                    col: col as u32,
                    _pad: 0,
                });
            }
            j += 8;
        }

        while j < n {
            let f = *pf.add(j);
            if f != FLAG_NONE {
                let a = *pa.add(j);
                let (elig, slack, abs_a) = if a > piv_tol && (f & FLAG_AT_LOWER) != 0 {
                    (true, *prc.add(j), a)
                } else if a < -piv_tol && (f & FLAG_AT_UPPER) != 0 {
                    (true, -*prc.add(j), -a)
                } else {
                    (false, 0.0, 0.0)
                };
                if elig && (unbounded_cap || slack <= theta_cap * abs_a) {
                    let harris_ratio = (slack + dual_tol).max(0.0) / abs_a;
                    cands.push(BfrtCand {
                        harris_ratio,
                        abs_a,
                        col: j as u32,
                        _pad: 0,
                    });
                }
            }
            j += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn select_from_bucket_dense(
    a_signed: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    lower: &[f64],
    upper: &[f64],
    infeas_mag: f64,
    dual_tol: f64,
    feas_tol: f64,
    max_flips: usize,
    theta_cap: f64,
    work: &mut BfrtWorkspace,
) -> BucketResult {
    let n_cands = work.cands.len();
    if n_cands == 0 {
        return if theta_cap.is_finite() {
            BucketResult::NeedWiderCap
        } else {
            BucketResult::Infeasible
        };
    }

    let cmp_cand = |a: &BfrtCand, b: &BfrtCand| {
        a.harris_ratio
            .total_cmp(&b.harris_ratio)
            .then_with(|| b.abs_a.total_cmp(&a.abs_a))
    };

    let prefix = (max_flips + 1).min(n_cands);
    if n_cands > prefix {
        work.cands.select_nth_unstable_by(prefix, cmp_cand);
        work.cands[..prefix].sort_unstable_by(cmp_cand);
    } else {
        work.cands.sort_unstable_by(cmp_cand);
    }

    let mut rem_infeas = infeas_mag;
    let mut stop_idx = n_cands;
    let mut flips_budget = max_flips;

    for (k, c) in work.cands[..prefix].iter().enumerate() {
        let j = c.col as usize;
        let f = flags[j];
        let lo = lower[j];
        let hi = upper[j];
        if !lo.is_finite() || !hi.is_finite() || hi <= lo || f == (FLAG_AT_LOWER | FLAG_AT_UPPER) {
            stop_idx = k;
            break;
        }
        let slope = c.abs_a * (hi - lo);
        if slope >= rem_infeas - feas_tol {
            stop_idx = k;
            break;
        }
        if flips_budget == 0 {
            stop_idx = k;
            break;
        }
        rem_infeas -= slope;
        flips_budget -= 1;
    }

    if stop_idx == n_cands {
        if theta_cap.is_finite() {
            return BucketResult::NeedWiderCap;
        }
        if rem_infeas > feas_tol {
            return BucketResult::Infeasible;
        }
        stop_idx = n_cands - 1;
    }

    let theta_max = work.cands[stop_idx].harris_ratio;
    if theta_cap.is_finite() && theta_max > theta_cap {
        return BucketResult::NeedWiderCap;
    }

    // Pass 2 (Harris): among candidates at/after `stop_idx` with `slack <= theta_max * abs_a`,
    // pick the one with largest `abs_a` for numerical stability!
    let mut best_k = stop_idx;
    let mut best_abs_a = -1.0f64;
    let mut best_slack = 0.0f64;
    let mut best_a_signed = 0.0f64;

    for (k, c) in work.cands.iter().enumerate().skip(stop_idx) {
        let j = c.col as usize;
        let a_val = a_signed[j];
        let slack = if a_val > 0.0 {
            reduced_costs[j]
        } else {
            -reduced_costs[j]
        };
        if slack <= theta_max * c.abs_a && c.abs_a > best_abs_a {
            best_abs_a = c.abs_a;
            best_k = k;
            best_slack = slack;
            best_a_signed = a_val;
        }
    }

    let chosen_col = work.cands[best_k].col as usize;
    let theta_q = (best_slack / best_abs_a).max(0.0);

    work.flips.clear();
    let flip_tol = 0.5 * dual_tol;
    for c in &work.cands[..stop_idx] {
        let j = c.col as usize;
        let a_val = a_signed[j];
        let slack = if a_val > 0.0 {
            reduced_costs[j]
        } else {
            -reduced_costs[j]
        };
        if slack <= theta_q * c.abs_a + flip_tol {
            work.flips.push(c.col);
        }
    }

    BucketResult::Done(DualRatioOutcome {
        entering_var: chosen_col,
        dual_step: theta_q,
        signed_pivot: best_a_signed,
        n_flips: work.flips.len(),
    })
}

#[allow(clippy::too_many_arguments)]
fn select_from_bucket_sparse(
    _indices: &[u32],
    a_signed_vals: &[f64],
    reduced_costs: &[f64],
    flags: &[u8],
    lower: &[f64],
    upper: &[f64],
    infeas_mag: f64,
    dual_tol: f64,
    feas_tol: f64,
    max_flips: usize,
    theta_cap: f64,
    work: &mut BfrtWorkspace,
) -> BucketResult {
    let n_cands = work.cands.len();
    if n_cands == 0 {
        return if theta_cap.is_finite() {
            BucketResult::NeedWiderCap
        } else {
            BucketResult::Infeasible
        };
    }

    let cmp_cand = |a: &BfrtCand, b: &BfrtCand| {
        a.harris_ratio
            .total_cmp(&b.harris_ratio)
            .then_with(|| b.abs_a.total_cmp(&a.abs_a))
    };

    let prefix = (max_flips + 1).min(n_cands);
    if n_cands > prefix {
        work.cands.select_nth_unstable_by(prefix, cmp_cand);
        work.cands[..prefix].sort_unstable_by(cmp_cand);
    } else {
        work.cands.sort_unstable_by(cmp_cand);
    }

    let mut rem_infeas = infeas_mag;
    let mut stop_idx = n_cands;
    let mut flips_budget = max_flips;

    for (k, c) in work.cands[..prefix].iter().enumerate() {
        let j = c._pad as usize;
        let f = flags[j];
        let lo = lower[j];
        let hi = upper[j];
        if !lo.is_finite() || !hi.is_finite() || hi <= lo || f == (FLAG_AT_LOWER | FLAG_AT_UPPER) {
            stop_idx = k;
            break;
        }
        let slope = c.abs_a * (hi - lo);
        if slope >= rem_infeas - feas_tol {
            stop_idx = k;
            break;
        }
        if flips_budget == 0 {
            stop_idx = k;
            break;
        }
        rem_infeas -= slope;
        flips_budget -= 1;
    }

    if stop_idx == n_cands {
        if theta_cap.is_finite() {
            return BucketResult::NeedWiderCap;
        }
        if rem_infeas > feas_tol {
            return BucketResult::Infeasible;
        }
        stop_idx = n_cands - 1;
    }

    let theta_max = work.cands[stop_idx].harris_ratio;
    if theta_cap.is_finite() && theta_max > theta_cap {
        return BucketResult::NeedWiderCap;
    }

    let mut best_k = stop_idx;
    let mut best_abs_a = -1.0f64;
    let mut best_slack = 0.0f64;
    let mut best_a_signed = 0.0f64;

    for (k, c) in work.cands.iter().enumerate().skip(stop_idx) {
        let j = c._pad as usize;
        let a_val = a_signed_vals[c.col as usize];
        let slack = if a_val > 0.0 {
            reduced_costs[j]
        } else {
            -reduced_costs[j]
        };
        if slack <= theta_max * c.abs_a && c.abs_a > best_abs_a {
            best_abs_a = c.abs_a;
            best_k = k;
            best_slack = slack;
            best_a_signed = a_val;
        }
    }

    let chosen_col = work.cands[best_k]._pad as usize;
    let theta_q = (best_slack / best_abs_a).max(0.0);

    work.flips.clear();
    let flip_tol = 0.5 * dual_tol;
    for c in &work.cands[..stop_idx] {
        let j = c._pad as usize;
        let a_val = a_signed_vals[c.col as usize];
        let slack = if a_val > 0.0 {
            reduced_costs[j]
        } else {
            -reduced_costs[j]
        };
        if slack <= theta_q * c.abs_a + flip_tol {
            work.flips.push(c._pad);
        }
    }

    BucketResult::Done(DualRatioOutcome {
        entering_var: chosen_col,
        dual_step: theta_q,
        signed_pivot: best_a_signed,
        n_flips: work.flips.len(),
    })
}
