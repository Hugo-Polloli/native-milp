//! Cache-blocked dense linear algebra kernels built on the 8x8 / 8x16 / 8x24 AVX-512 FMA microkernels:
//! - `dgemm_nn` / `dgemm_nn_with_workspace`: general matrix multiply `C = beta * C + alpha * A * B` (row-major)
//! - `dsyrk_lower` / `dsyrk_lower_with_workspace`: symmetric rank-k update `C_lower = beta * C_lower + alpha * A * A^T`
//! - `cholesky_lower_in_place`: right-looking blocked Cholesky factorization `A = L * L^T`
//!
//! Uses reusable `GemmWorkspace` (with a thread-local default) so repeated barrier iterations
//! perform zero heap allocations and avoid Windows `VirtualFree` TLB shootdowns.

use std::cell::RefCell;

use crate::{SimdLevel, detected_level, dot_f64, scalar};

#[cfg(target_arch = "x86_64")]
use crate::{avx2, avx512};

// Cache blocking parameters tuned for Ryzen 9800X3D (48 KB L1D, 1 MB L2, 96 MB L3):
// KC * 24 * 8 bytes = 48 KB -> KC = 192 keeps B-strips (36 KB) cleanly inside 48 KB L1D!
// MC * KC * 8 bytes = 192 KB fits comfortably inside 1 MB L2.
const KC: usize = 192;
const MC: usize = 128;
const NC: usize = 288; // multiple of 24 and 8
const CHOLESKY_NB: usize = 48; // multiple of 24 and 8

/// Reusable packing scratch buffers for zero-allocation `dgemm_nn` and `dsyrk_lower` calls.
#[derive(Default, Debug)]
pub struct GemmWorkspace {
    a_buf: Vec<f64>,
    b_buf: Vec<f64>,
    panel_buf: Vec<f64>,
}

impl GemmWorkspace {
    pub fn new() -> Self {
        Self::default()
    }
}

thread_local! {
    static TLS_WORKSPACE: RefCell<GemmWorkspace> = RefCell::new(GemmWorkspace::new());
}

/// Runtime-dispatched 8x8 DGEMM microkernel.
///
/// Computes `C[0..8, 0..8] = beta * C[0..8, 0..8] + alpha * A_packed * B_packed`.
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
    match detected_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        },
        SimdLevel::Scalar => {
            scalar::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        }
    }
}

/// Pack an `mr x kc` (`mr <= 8`) strip of row-major matrix `A` into column-major K-panel `dst` (`kc * 8`).
/// Rows `mr..8` are zero-padded.
#[inline]
fn pack_a_strip_8(
    a: &[f64],
    lda: usize,
    row_start: usize,
    mr: usize,
    col_start: usize,
    kc: usize,
    dst: &mut [f64],
) {
    debug_assert!(mr <= 8);
    debug_assert!(dst.len() >= kc * 8);
    if mr == 8 {
        let r0 = &a[row_start * lda + col_start..row_start * lda + col_start + kc];
        let r1 = &a[(row_start + 1) * lda + col_start..(row_start + 1) * lda + col_start + kc];
        let r2 = &a[(row_start + 2) * lda + col_start..(row_start + 2) * lda + col_start + kc];
        let r3 = &a[(row_start + 3) * lda + col_start..(row_start + 3) * lda + col_start + kc];
        let r4 = &a[(row_start + 4) * lda + col_start..(row_start + 4) * lda + col_start + kc];
        let r5 = &a[(row_start + 5) * lda + col_start..(row_start + 5) * lda + col_start + kc];
        let r6 = &a[(row_start + 6) * lda + col_start..(row_start + 6) * lda + col_start + kc];
        let r7 = &a[(row_start + 7) * lda + col_start..(row_start + 7) * lda + col_start + kc];
        for p in 0..kc {
            let off = p * 8;
            dst[off] = r0[p];
            dst[off + 1] = r1[p];
            dst[off + 2] = r2[p];
            dst[off + 3] = r3[p];
            dst[off + 4] = r4[p];
            dst[off + 5] = r5[p];
            dst[off + 6] = r6[p];
            dst[off + 7] = r7[p];
        }
    } else {
        for p in 0..kc {
            let off = p * 8;
            let col = col_start + p;
            for r in 0..mr {
                dst[off + r] = a[(row_start + r) * lda + col];
            }
            for r in mr..8 {
                dst[off + r] = 0.0;
            }
        }
    }
}

/// Pack a `kc x nr` (`nr <= 8`) strip of row-major matrix `B` into row-major K-panel `dst` (`kc * 8`).
/// Columns `nr..8` are zero-padded.
#[inline]
fn pack_b_strip_8(
    b: &[f64],
    ldb: usize,
    k_start: usize,
    kc: usize,
    col_start: usize,
    nr: usize,
    dst: &mut [f64],
) {
    debug_assert!(nr <= 8);
    debug_assert!(dst.len() >= kc * 8);
    if nr == 8 {
        for p in 0..kc {
            let src_off = (k_start + p) * ldb + col_start;
            let dst_off = p * 8;
            dst[dst_off..dst_off + 8].copy_from_slice(&b[src_off..src_off + 8]);
        }
    } else {
        for p in 0..kc {
            let src_off = (k_start + p) * ldb + col_start;
            let dst_off = p * 8;
            dst[dst_off..dst_off + nr].copy_from_slice(&b[src_off..src_off + nr]);
            for j in nr..8 {
                dst[dst_off + j] = 0.0;
            }
        }
    }
}

/// Cache-blocked row-major DGEMM using a thread-local workspace (zero steady-state allocations):
/// `C = beta * C + alpha * A * B`.
pub fn dgemm_nn(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    TLS_WORKSPACE.with(|ws| {
        let mut ws = ws.borrow_mut();
        dgemm_nn_with_workspace(m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, &mut ws);
    });
}

/// Cache-blocked row-major DGEMM with explicit reusable workspace:
/// `C = beta * C + alpha * A * B`.
pub fn dgemm_nn_with_workspace(
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
    ws: &mut GemmWorkspace,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(lda >= k, "dgemm_nn: lda < k");
    assert!(ldb >= n, "dgemm_nn: ldb < n");
    assert!(ldc >= n, "dgemm_nn: ldc < n");
    if k > 0 {
        assert!(a.len() >= (m - 1) * lda + k, "dgemm_nn: a too short");
        assert!(b.len() >= (k - 1) * ldb + n, "dgemm_nn: b too short");
    }
    assert!(c.len() >= (m - 1) * ldc + n, "dgemm_nn: c too short");

    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            for i in 0..m {
                c[i * ldc..i * ldc + n].fill(0.0);
            }
        } else if beta != 1.0 {
            for i in 0..m {
                for x in &mut c[i * ldc..i * ldc + n] {
                    *x *= beta;
                }
            }
        }
        return;
    }

    let level = detected_level();
    let mc_max = MC.min(m);
    let nc_max = NC.min(n);
    let kc_max = KC.min(k);

    let a_need = mc_max.div_ceil(8) * kc_max * 8;
    let b_need = nc_max.div_ceil(8) * kc_max * 8;
    if ws.a_buf.len() < a_need {
        ws.a_buf.resize(a_need, 0.0);
    }
    if ws.b_buf.len() < b_need {
        ws.b_buf.resize(b_need, 0.0);
    }

    let mut edge_tile = [0.0f64; 64];

    for jc in (0..n).step_by(NC) {
        let nc = (n - jc).min(NC);
        let nb_panels = nc.div_ceil(8);

        for pc in (0..k).step_by(KC) {
            let kc = (k - pc).min(KC);
            let cur_beta = if pc == 0 { beta } else { 1.0 };

            for jp in 0..nb_panels {
                let col_start = jc + jp * 8;
                let nr = (jc + nc - col_start).min(8);
                let dst = &mut ws.b_buf[jp * kc * 8..(jp + 1) * kc * 8];
                pack_b_strip_8(b, ldb, pc, kc, col_start, nr, dst);
            }

            for ic in (0..m).step_by(MC) {
                let mc = (m - ic).min(MC);
                let na_panels = mc.div_ceil(8);

                for ip in 0..na_panels {
                    let row_start = ic + ip * 8;
                    let mr = (ic + mc - row_start).min(8);
                    let dst = &mut ws.a_buf[ip * kc * 8..(ip + 1) * kc * 8];
                    pack_a_strip_8(a, lda, row_start, mr, pc, kc, dst);
                }

                for ip in 0..na_panels {
                    let row_start = ic + ip * 8;
                    let mr = (ic + mc - row_start).min(8);
                    let a_panel = &ws.a_buf[ip * kc * 8..(ip + 1) * kc * 8];

                    let mut jp = 0;
                    #[cfg(target_arch = "x86_64")]
                    if level == SimdLevel::Avx512 && mr == 8 {
                        // Prefer 8x24 (24 ZMM accumulators, highest Zen 5 FMA saturation)
                        while jp + 2 < nb_panels && (jc + (jp + 3) * 8) <= jc + nc {
                            let col_start = jc + jp * 8;
                            let b0 = &ws.b_buf[jp * kc * 8..(jp + 1) * kc * 8];
                            let b1 = &ws.b_buf[(jp + 1) * kc * 8..(jp + 2) * kc * 8];
                            let b2 = &ws.b_buf[(jp + 2) * kc * 8..(jp + 3) * kc * 8];
                            let c_off = row_start * ldc + col_start;
                            unsafe {
                                avx512::dgemm_microkernel_8x24(
                                    kc,
                                    alpha,
                                    a_panel,
                                    b0,
                                    b1,
                                    b2,
                                    cur_beta,
                                    &mut c[c_off..],
                                    ldc,
                                );
                            }
                            jp += 3;
                        }
                        // Fallback to 8x16 for remaining 16-col strip
                        while jp + 1 < nb_panels && (jc + (jp + 2) * 8) <= jc + nc {
                            let col_start = jc + jp * 8;
                            let b_lo = &ws.b_buf[jp * kc * 8..(jp + 1) * kc * 8];
                            let b_hi = &ws.b_buf[(jp + 1) * kc * 8..(jp + 2) * kc * 8];
                            let c_off = row_start * ldc + col_start;
                            unsafe {
                                avx512::dgemm_microkernel_8x16(
                                    kc,
                                    alpha,
                                    a_panel,
                                    b_lo,
                                    b_hi,
                                    cur_beta,
                                    &mut c[c_off..],
                                    ldc,
                                );
                            }
                            jp += 2;
                        }
                    }

                    while jp < nb_panels {
                        let col_start = jc + jp * 8;
                        let nr = (jc + nc - col_start).min(8);
                        let b_panel = &ws.b_buf[jp * kc * 8..(jp + 1) * kc * 8];

                        if mr == 8 && nr == 8 {
                            let c_off = row_start * ldc + col_start;
                            dispatch_8x8(
                                level,
                                kc,
                                alpha,
                                a_panel,
                                b_panel,
                                cur_beta,
                                &mut c[c_off..],
                                ldc,
                            );
                        } else {
                            dispatch_8x8(level, kc, alpha, a_panel, b_panel, 0.0, &mut edge_tile, 8);
                            if cur_beta == 0.0 {
                                for r in 0..mr {
                                    let dst = &mut c[(row_start + r) * ldc + col_start..];
                                    for j in 0..nr {
                                        dst[j] = edge_tile[r * 8 + j];
                                    }
                                }
                            } else {
                                for r in 0..mr {
                                    let dst = &mut c[(row_start + r) * ldc + col_start..];
                                    for j in 0..nr {
                                        dst[j] = cur_beta * dst[j] + edge_tile[r * 8 + j];
                                    }
                                }
                            }
                        }
                        jp += 1;
                    }
                }
            }
        }
    }
}

/// Symmetric rank-k update (lower triangle only) using a thread-local workspace:
/// `C[i, j] = beta * C[i, j] + alpha * sum_{p=0..k} A[i, p] * A[j, p]` for `0 <= j <= i < n`.
pub fn dsyrk_lower(
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    TLS_WORKSPACE.with(|ws| {
        let mut ws = ws.borrow_mut();
        dsyrk_lower_with_workspace(n, k, alpha, a, lda, beta, c, ldc, &mut ws);
    });
}

/// Symmetric rank-k update (lower triangle only) with explicit reusable workspace.
pub fn dsyrk_lower_with_workspace(
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
    ws: &mut GemmWorkspace,
) {
    if n == 0 {
        return;
    }
    assert!(lda >= k, "dsyrk_lower: lda < k");
    assert!(ldc >= n, "dsyrk_lower: ldc < n");
    if k > 0 {
        assert!(a.len() >= (n - 1) * lda + k, "dsyrk_lower: a too short");
    }
    assert!(c.len() >= (n - 1) * ldc + n, "dsyrk_lower: c too short");

    if k == 0 || alpha == 0.0 {
        if beta == 0.0 {
            for i in 0..n {
                c[i * ldc..i * ldc + i + 1].fill(0.0);
            }
        } else if beta != 1.0 {
            for i in 0..n {
                for x in &mut c[i * ldc..i * ldc + i + 1] {
                    *x *= beta;
                }
            }
        }
        return;
    }

    let level = detected_level();
    let n_panels = n.div_ceil(8);
    let kc_max = KC.min(k);
    let a_need = n_panels * kc_max * 8;
    if ws.a_buf.len() < a_need {
        ws.a_buf.resize(a_need, 0.0);
    }

    let mut tile = [0.0f64; 64];

    for pc in (0..k).step_by(KC) {
        let kc = (k - pc).min(KC);
        let cur_beta = if pc == 0 { beta } else { 1.0 };

        for ip in 0..n_panels {
            let row_start = ip * 8;
            let mr = (n - row_start).min(8);
            let dst = &mut ws.a_buf[ip * kc * 8..(ip + 1) * kc * 8];
            pack_a_strip_8(a, lda, row_start, mr, pc, kc, dst);
        }

        for ip in 0..n_panels {
            let row_start = ip * 8;
            let mr = (n - row_start).min(8);
            let a_panel = &ws.a_buf[ip * kc * 8..(ip + 1) * kc * 8];

            let mut jp = 0;
            #[cfg(target_arch = "x86_64")]
            if level == SimdLevel::Avx512 && mr == 8 {
                while jp + 2 < ip {
                    let col_start = jp * 8;
                    let b0 = &ws.a_buf[jp * kc * 8..(jp + 1) * kc * 8];
                    let b1 = &ws.a_buf[(jp + 1) * kc * 8..(jp + 2) * kc * 8];
                    let b2 = &ws.a_buf[(jp + 2) * kc * 8..(jp + 3) * kc * 8];
                    let c_off = row_start * ldc + col_start;
                    unsafe {
                        avx512::dgemm_microkernel_8x24(
                            kc,
                            alpha,
                            a_panel,
                            b0,
                            b1,
                            b2,
                            cur_beta,
                            &mut c[c_off..],
                            ldc,
                        );
                    }
                    jp += 3;
                }
                while jp + 1 < ip {
                    let col_start = jp * 8;
                    let b_lo = &ws.a_buf[jp * kc * 8..(jp + 1) * kc * 8];
                    let b_hi = &ws.a_buf[(jp + 1) * kc * 8..(jp + 2) * kc * 8];
                    let c_off = row_start * ldc + col_start;
                    unsafe {
                        avx512::dgemm_microkernel_8x16(
                            kc,
                            alpha,
                            a_panel,
                            b_lo,
                            b_hi,
                            cur_beta,
                            &mut c[c_off..],
                            ldc,
                        );
                    }
                    jp += 2;
                }
            }

            while jp < ip {
                let col_start = jp * 8;
                let b_panel = &ws.a_buf[jp * kc * 8..(jp + 1) * kc * 8];
                if mr == 8 {
                    let c_off = row_start * ldc + col_start;
                    dispatch_8x8(
                        level,
                        kc,
                        alpha,
                        a_panel,
                        b_panel,
                        cur_beta,
                        &mut c[c_off..],
                        ldc,
                    );
                } else {
                    dispatch_8x8(level, kc, alpha, a_panel, b_panel, 0.0, &mut tile, 8);
                    if cur_beta == 0.0 {
                        for r in 0..mr {
                            let dst = &mut c[(row_start + r) * ldc + col_start..];
                            for j in 0..8 {
                                dst[j] = tile[r * 8 + j];
                            }
                        }
                    } else {
                        for r in 0..mr {
                            let dst = &mut c[(row_start + r) * ldc + col_start..];
                            for j in 0..8 {
                                dst[j] = cur_beta * dst[j] + tile[r * 8 + j];
                            }
                        }
                    }
                }
                jp += 1;
            }

            // Diagonal tile (jp == ip): write lower triangle only (r >= j)
            dispatch_8x8(level, kc, alpha, a_panel, a_panel, 0.0, &mut tile, 8);
            if cur_beta == 0.0 {
                for r in 0..mr {
                    let dst = &mut c[(row_start + r) * ldc + row_start..];
                    for j in 0..=r {
                        dst[j] = tile[r * 8 + j];
                    }
                }
            } else {
                for r in 0..mr {
                    let dst = &mut c[(row_start + r) * ldc + row_start..];
                    for j in 0..=r {
                        dst[j] = cur_beta * dst[j] + tile[r * 8 + j];
                    }
                }
            }
        }
    }
}

/// Right-looking blocked dense Cholesky factorization in-place: `A = L * L^T`.
///
/// Reads and overwrites only the lower triangle of `a` (`n x n` row-major, stride `lda >= n`).
/// Returns `Err(k)` if a non-positive (or NaN) pivot is encountered at diagonal `k`.
pub fn cholesky_lower_in_place(a: &mut [f64], n: usize, lda: usize) -> Result<(), usize> {
    TLS_WORKSPACE.with(|ws| {
        let mut ws = ws.borrow_mut();
        cholesky_lower_in_place_with_workspace(a, n, lda, &mut ws)
    })
}

/// Right-looking blocked dense Cholesky factorization with explicit reusable workspace.
pub fn cholesky_lower_in_place_with_workspace(
    a: &mut [f64],
    n: usize,
    lda: usize,
    ws: &mut GemmWorkspace,
) -> Result<(), usize> {
    if n == 0 {
        return Ok(());
    }
    assert!(lda >= n, "cholesky_lower_in_place: lda < n");
    assert!(
        a.len() >= (n - 1) * lda + n,
        "cholesky_lower_in_place: a too short"
    );

    for j in (0..n).step_by(CHOLESKY_NB) {
        let jb = (n - j).min(CHOLESKY_NB);

        // 1. Unblocked Cholesky on diagonal block A[j..j+jb, j..j+jb]
        for k in 0..jb {
            let gk = j + k;
            let row_k_off = gk * lda + j;
            let dot_diag = dot_f64(&a[row_k_off..row_k_off + k], &a[row_k_off..row_k_off + k]);
            let sum = a[gk * lda + gk] - dot_diag;
            if !(sum > 0.0) {
                return Err(gk);
            }
            let diag = sum.sqrt();
            a[gk * lda + gk] = diag;
            let inv_diag = 1.0 / diag;

            for i in (k + 1)..jb {
                let gi = j + i;
                let row_i_off = gi * lda + j;
                let s = a[gi * lda + gk]
                    - dot_f64(&a[row_i_off..row_i_off + k], &a[row_k_off..row_k_off + k]);
                a[gi * lda + gk] = s * inv_diag;
            }
        }

        let rem = n - (j + jb);
        if rem == 0 {
            break;
        }

        // 2. Solve lower panel L21 = A21 * L11^{-T} (TRSM with vectorized dot_f64)
        let row0 = j + jb;
        let need = rem * jb;
        if ws.panel_buf.len() < need {
            ws.panel_buf.resize(need, 0.0);
        }

        for i in 0..rem {
            let gi = row0 + i;
            let row_i_off = gi * lda + j;
            for k in 0..jb {
                let gk = j + k;
                let row_k_off = gk * lda + j;
                let s = a[gi * lda + gk]
                    - dot_f64(&a[row_i_off..row_i_off + k], &a[row_k_off..row_k_off + k]);
                a[gi * lda + gk] = s / a[gk * lda + gk];
            }
            ws.panel_buf[i * jb..(i + 1) * jb]
                .copy_from_slice(&a[row_i_off..row_i_off + jb]);
        }

        // 3. Trailing Schur complement update via AVX-512 dsyrk_lower:
        //    A22 <- A22 - L21 * L21^T
        let panel_slice = core::mem::take(&mut ws.panel_buf);
        let trailing_off = row0 * lda + row0;
        dsyrk_lower_with_workspace(
            rem,
            jb,
            -1.0,
            &panel_slice[..need],
            jb,
            1.0,
            &mut a[trailing_off..],
            lda,
            ws,
        );
        ws.panel_buf = panel_slice;
    }

    Ok(())
}

#[inline(always)]
fn dispatch_8x8(
    level: SimdLevel,
    k: usize,
    alpha: f64,
    a_packed: &[f64],
    b_packed: &[f64],
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        },
        SimdLevel::Scalar => {
            scalar::dgemm_microkernel_8x8(k, alpha, a_packed, b_packed, beta, c, ldc);
        }
    }
}
