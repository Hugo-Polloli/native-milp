//! Roofline-optimized hyper-sparse (leaf-skipping Gilbert-Peierls DFS) and dense
//! FTRAN (`B x = a`) and BTRAN (`B^T y = c`) kernels.
//!
//! All AVX-512F+FMA inner loops are dispatched ONCE at the outer loop boundary so
//! `scatter_sub_scaled_fma`, `sparse_dot_fma`, and `nonzero_mask8_avx512` inline 100%
//! with zero function-call or `vzeroupper` transition overhead.
//! Zero heap allocations in every solve path once `LuWorkspace` is sized for `m`.

use crate::simd_kernels::{has_avx512, scatter_sub_scaled_scalar, sparse_dot_scalar};
use crate::workspace::DfsFrame;
use crate::{LuFactor, LuWorkspace, NONE, OrderLink, Span};

#[cfg(target_arch = "x86_64")]
use crate::simd_kernels::{nonzero_mask8_avx512, scatter_sub_scaled_fma, sparse_dot_fma};

/// Controls hyper-sparse vs dense triangular solve dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolveMode {
    /// Automatic Hall & McKinnon / HiGHS threshold switching (default).
    Auto,
    /// Force dense triangular loops (useful for cross-checking exact agreement).
    ForceDense,
    /// Force Gilbert-Peierls hyper-sparse DFS reachability regardless of fill.
    ForceSparse,
}

// =============================================================================
// Outer-dispatched AVX-512F+FMA & Scalar Inner Loop Kernels (100% inlined!)
// =============================================================================

macro_rules! def_ftran_l_sparse_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            topo: &[u32],
            col_ptr: *const u32,
            csc_row: *const u32,
            csc_val: *const f64,
            vals: *mut f64,
            mark: *mut u32,
            indices: &mut Vec<u32>,
            has_ft: bool,
            nz_stamp: u32,
        ) {
            unsafe {
                for &k_u32 in topo.iter().rev() {
                    let k = k_u32 as usize;
                    let xk = *vals.add(k);
                    if xk != 0.0 {
                        if has_ft {
                            *mark.add(k) = nz_stamp;
                        }
                        indices.push(k_u32);
                        let s = *col_ptr.add(k) as usize;
                        let e = *col_ptr.add(k + 1) as usize;
                        if s < e {
                            $scatter(xk, csc_row.add(s), csc_val.add(s), e - s, vals);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_ftran_l_dense_kernel {
    ($name:ident, $scatter:ident, $dot:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            ne_cols: *const u32,
            ne_ptr: *const u32,
            ne_len: usize,
            csc_row: *const u32,
            csc_val: *const f64,
            ft_piv: *const u32,
            ft_start: *const u32,
            ft_idx: *const u32,
            ft_val: *const f64,
            n_ft: usize,
            vals: *mut f64,
        ) {
            unsafe {
                for idx in 0..ne_len {
                    let k = *ne_cols.add(idx) as usize;
                    let xk = *vals.add(k);
                    if xk != 0.0 {
                        let s = *ne_ptr.add(idx) as usize;
                        let e = *ne_ptr.add(idx + 1) as usize;
                        $scatter(xk, csc_row.add(s), csc_val.add(s), e - s, vals);
                    }
                }
                for t in 0..n_ft {
                    let s = *ft_start.add(t) as usize;
                    let e = *ft_start.add(t + 1) as usize;
                    let d = $dot(ft_idx.add(s), ft_val.add(s), e - s, vals);
                    if d != 0.0 {
                        *vals.add(*ft_piv.add(t) as usize) -= d;
                    }
                }
            }
        }
    };
}

macro_rules! def_ft_ftran_sparse_kernel {
    ($name:ident, $dot:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            ft_piv: *const u32,
            ft_start: *const u32,
            ft_idx: *const u32,
            ft_val: *const f64,
            n_ft: usize,
            vals: *mut f64,
            mark: *mut u32,
            indices: &mut Vec<u32>,
            nz_stamp: u32,
        ) {
            unsafe {
                for t in 0..n_ft {
                    let s = *ft_start.add(t) as usize;
                    let e = *ft_start.add(t + 1) as usize;
                    let d = $dot(ft_idx.add(s), ft_val.add(s), e - s, vals);
                    if d != 0.0 {
                        let piv = *ft_piv.add(t);
                        let pu = piv as usize;
                        *vals.add(pu) -= d;
                        if *mark.add(pu) != nz_stamp {
                            *mark.add(pu) = nz_stamp;
                            indices.push(piv);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_u_sparse_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            topo: &[u32],
            use_inv: bool,
            u_diag: *const f64,
            u_inv: *const f64,
            spans: *const Span,
            adj_idx: *const u32,
            adj_val: *const f64,
            vals: *mut f64,
            indices: &mut Vec<u32>,
        ) {
            unsafe {
                for &k_u32 in topo.iter().rev() {
                    let k = k_u32 as usize;
                    let xk = *vals.add(k);
                    if xk != 0.0 {
                        let xk = if use_inv {
                            xk * *u_inv.add(k)
                        } else {
                            xk / *u_diag.add(k)
                        };
                        *vals.add(k) = xk;
                        indices.push(k_u32);
                        let sp = *spans.add(k);
                        let len = sp.len as usize;
                        if len > 0 {
                            let s = sp.start as usize;
                            $scatter(xk, adj_idx.add(s), adj_val.add(s), len, vals);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_ftran_u_dense_linked_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            links: *const OrderLink,
            tail: u32,
            use_inv: bool,
            u_diag: *const f64,
            u_inv: *const f64,
            col_span: *const Span,
            col_row: *const u32,
            col_val: *const f64,
            vals: *mut f64,
        ) {
            unsafe {
                let mut cur = tail;
                while cur != NONE {
                    let k = cur as usize;
                    cur = (*links.add(k)).prev;
                    let xk = *vals.add(k);
                    if xk != 0.0 {
                        let xk = if use_inv {
                            xk * *u_inv.add(k)
                        } else {
                            xk / *u_diag.add(k)
                        };
                        *vals.add(k) = xk;
                        let sp = *col_span.add(k);
                        let len = sp.len as usize;
                        if len > 0 {
                            let s = sp.start as usize;
                            $scatter(xk, col_row.add(s), col_val.add(s), len, vals);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_btran_u_dense_linked_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            links: *const OrderLink,
            head: u32,
            use_inv: bool,
            u_diag: *const f64,
            u_inv: *const f64,
            row_span: *const Span,
            row_col: *const u32,
            row_val: *const f64,
            vals: *mut f64,
        ) {
            unsafe {
                let mut cur = head;
                while cur != NONE {
                    let k = cur as usize;
                    cur = (*links.add(k)).next;
                    let wk = *vals.add(k);
                    if wk != 0.0 {
                        let wk = if use_inv {
                            wk * *u_inv.add(k)
                        } else {
                            wk / *u_diag.add(k)
                        };
                        *vals.add(k) = wk;
                        let sp = *row_span.add(k);
                        let len = sp.len as usize;
                        if len > 0 {
                            let s = sp.start as usize;
                            $scatter(wk, row_col.add(s), row_val.add(s), len, vals);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_btran_l_sparse_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            topo: &[u32],
            row_ptr: *const u32,
            csr_col: *const u32,
            csr_val: *const f64,
            vals: *mut f64,
            indices: &mut Vec<u32>,
        ) {
            unsafe {
                for &k_u32 in topo.iter().rev() {
                    let k = k_u32 as usize;
                    let zk = *vals.add(k);
                    if zk != 0.0 {
                        indices.push(k_u32);
                        let s = *row_ptr.add(k) as usize;
                        let e = *row_ptr.add(k + 1) as usize;
                        if s < e {
                            $scatter(zk, csr_col.add(s), csr_val.add(s), e - s, vals);
                        }
                    }
                }
            }
        }
    };
}

macro_rules! def_btran_l_dense_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            ne_rows: *const u32,
            ne_ptr: *const u32,
            ne_len: usize,
            csr_col: *const u32,
            csr_val: *const f64,
            vals: *mut f64,
        ) {
            unsafe {
                for idx in (0..ne_len).rev() {
                    let k = *ne_rows.add(idx) as usize;
                    let zk = *vals.add(k);
                    if zk != 0.0 {
                        let s = *ne_ptr.add(idx) as usize;
                        let e = *ne_ptr.add(idx + 1) as usize;
                        $scatter(zk, csr_col.add(s), csr_val.add(s), e - s, vals);
                    }
                }
            }
        }
    };
}

macro_rules! def_ft_btran_dense_kernel {
    ($name:ident, $scatter:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        unsafe fn $name(
            ft_piv: *const u32,
            ft_start: *const u32,
            ft_idx: *const u32,
            ft_val: *const f64,
            n_ft: usize,
            vals: *mut f64,
        ) {
            unsafe {
                for t in (0..n_ft).rev() {
                    let ws = *vals.add(*ft_piv.add(t) as usize);
                    if ws != 0.0 {
                        let s = *ft_start.add(t) as usize;
                        let e = *ft_start.add(t + 1) as usize;
                        $scatter(ws, ft_idx.add(s), ft_val.add(s), e - s, vals);
                    }
                }
            }
        }
    };
}

// Instantiate Scalar versions.
def_ftran_l_sparse_kernel!(ftran_l_sparse_scalar, scatter_sub_scaled_scalar);
def_ftran_l_dense_kernel!(ftran_l_dense_scalar, scatter_sub_scaled_scalar, sparse_dot_scalar);
def_ft_ftran_sparse_kernel!(ft_ftran_sparse_scalar, sparse_dot_scalar);
def_u_sparse_kernel!(u_sparse_scalar, scatter_sub_scaled_scalar);
def_ftran_u_dense_linked_kernel!(ftran_u_dense_linked_scalar, scatter_sub_scaled_scalar);
def_btran_u_dense_linked_kernel!(btran_u_dense_linked_scalar, scatter_sub_scaled_scalar);
def_btran_l_sparse_kernel!(btran_l_sparse_scalar, scatter_sub_scaled_scalar);
def_btran_l_dense_kernel!(btran_l_dense_scalar, scatter_sub_scaled_scalar);
def_ft_btran_dense_kernel!(ft_btran_dense_scalar, scatter_sub_scaled_scalar);

// Instantiate AVX-512F+FMA versions (100% inlined FMA!).
#[cfg(target_arch = "x86_64")]
def_ftran_l_sparse_kernel!(
    ftran_l_sparse_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_ftran_l_dense_kernel!(
    ftran_l_dense_avx512,
    scatter_sub_scaled_fma,
    sparse_dot_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_ft_ftran_sparse_kernel!(
    ft_ftran_sparse_avx512,
    sparse_dot_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_u_sparse_kernel!(
    u_sparse_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_ftran_u_dense_linked_kernel!(
    ftran_u_dense_linked_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_btran_u_dense_linked_kernel!(
    btran_u_dense_linked_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_btran_l_sparse_kernel!(
    btran_l_sparse_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_btran_l_dense_kernel!(
    btran_l_dense_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);
#[cfg(target_arch = "x86_64")]
def_ft_btran_dense_kernel!(
    ft_btran_dense_avx512,
    scatter_sub_scaled_fma,
    #[target_feature(enable = "avx512f", enable = "fma")]
);

/// Dense FTRAN-U identity-order kernel with zero-overhead dense path + lazy AVX-512 8-wide zero-skip.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn ftran_u_dense_id_avx512(
    m: usize,
    use_inv: bool,
    u_diag: *const f64,
    u_inv: *const f64,
    col_span: *const Span,
    col_row: *const u32,
    col_val: *const f64,
    vals: *mut f64,
) {
    unsafe {
        let mut k = m;
        while k > 0 {
            k -= 1;
            let xk = *vals.add(k);
            if xk != 0.0 {
                let xk = if use_inv {
                    xk * *u_inv.add(k)
                } else {
                    xk / *u_diag.add(k)
                };
                *vals.add(k) = xk;
                let sp = *col_span.add(k);
                let len = sp.len as usize;
                if len > 0 {
                    let s = sp.start as usize;
                    scatter_sub_scaled_fma(xk, col_row.add(s), col_val.add(s), len, vals);
                }
            } else {
                // Lazy 8-wide AVX-512 zero-run skip: pays ZERO cost when dense!
                while k >= 8 {
                    let base = k - 8;
                    let mask = nonzero_mask8_avx512(vals.add(base));
                    if mask == 0 {
                        k = base;
                    } else {
                        k = base + 8 - (mask.leading_zeros() as usize);
                        break;
                    }
                }
            }
        }
    }
}

unsafe fn ftran_u_dense_id_scalar(
    m: usize,
    use_inv: bool,
    u_diag: *const f64,
    u_inv: *const f64,
    col_span: *const Span,
    col_row: *const u32,
    col_val: *const f64,
    vals: *mut f64,
) {
    unsafe {
        for k in (0..m).rev() {
            let xk = *vals.add(k);
            if xk != 0.0 {
                let xk = if use_inv {
                    xk * *u_inv.add(k)
                } else {
                    xk / *u_diag.add(k)
                };
                *vals.add(k) = xk;
                let sp = *col_span.add(k);
                let len = sp.len as usize;
                if len > 0 {
                    let s = sp.start as usize;
                    scatter_sub_scaled_scalar(xk, col_row.add(s), col_val.add(s), len, vals);
                }
            }
        }
    }
}

/// Dense BTRAN-U identity-order kernel with zero-overhead dense path + lazy AVX-512 8-wide zero-skip.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "fma")]
unsafe fn btran_u_dense_id_avx512(
    m: usize,
    use_inv: bool,
    u_diag: *const f64,
    u_inv: *const f64,
    row_span: *const Span,
    row_col: *const u32,
    row_val: *const f64,
    vals: *mut f64,
) {
    unsafe {
        let mut k = 0usize;
        while k < m {
            let wk = *vals.add(k);
            if wk != 0.0 {
                let wk = if use_inv {
                    wk * *u_inv.add(k)
                } else {
                    wk / *u_diag.add(k)
                };
                *vals.add(k) = wk;
                let sp = *row_span.add(k);
                let len = sp.len as usize;
                if len > 0 {
                    let s = sp.start as usize;
                    scatter_sub_scaled_fma(wk, row_col.add(s), row_val.add(s), len, vals);
                }
                k += 1;
            } else {
                k += 1;
                while k + 8 <= m {
                    let mask = nonzero_mask8_avx512(vals.add(k));
                    if mask == 0 {
                        k += 8;
                    } else {
                        k += mask.trailing_zeros() as usize;
                        break;
                    }
                }
            }
        }
    }
}

unsafe fn btran_u_dense_id_scalar(
    m: usize,
    use_inv: bool,
    u_diag: *const f64,
    u_inv: *const f64,
    row_span: *const Span,
    row_col: *const u32,
    row_val: *const f64,
    vals: *mut f64,
) {
    unsafe {
        for k in 0..m {
            let wk = *vals.add(k);
            if wk != 0.0 {
                let wk = if use_inv {
                    wk * *u_inv.add(k)
                } else {
                    wk / *u_diag.add(k)
                };
                *vals.add(k) = wk;
                let sp = *row_span.add(k);
                let len = sp.len as usize;
                if len > 0 {
                    let s = sp.start as usize;
                    scatter_sub_scaled_scalar(wk, row_col.add(s), row_val.add(s), len, vals);
                }
            }
        }
    }
}

impl LuFactor {
    #[inline(always)]
    pub(crate) fn sparse_limit(&self, mode: SolveMode) -> usize {
        match mode {
            SolveMode::ForceDense => 0,
            SolveMode::ForceSparse => self.m,
            SolveMode::Auto => {
                if self.config.hyper_sparse_threshold <= 0.0 {
                    0
                } else if self.m <= 48 {
                    // For tiny L1D-resident bases (m <= 48), dense AVX-512 sweep beats DFS
                    // unless the RHS is a trivial 1-2 node leaf chain.
                    ((self.m as f64) * self.config.hyper_sparse_threshold)
                        .max(2.0)
                        .min(self.m as f64) as usize
                } else {
                    ((self.m as f64) * self.config.hyper_sparse_threshold)
                        .max(8.0)
                        .min(self.m as f64) as usize
                }
            }
        }
    }

    // =========================================================================
    // Public FTRAN API: solve B x = rhs (with fused permutations!)
    // =========================================================================

    /// Solve `B x = rhs` in place on `work` (which must already contain `rhs`).
    #[inline]
    pub fn ftran(&self, work: &mut LuWorkspace) {
        self.ftran_with_mode(work, SolveMode::Auto);
    }

    /// Solve `B x = rhs` for a sparse RHS `(rhs_idx, rhs_val)`, leaving `x` in `work`.
    /// Fuses `load_sparse` + `permute_rhs_p` into a single pass!
    #[inline]
    pub fn ftran_sparse(&self, rhs_idx: &[u32], rhs_val: &[f64], work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        if self.m == 0 {
            return;
        }
        self.load_sparse_permuted_p(rhs_idx, rhs_val, work);
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_ftran_l_in_place(work, limit, SolveMode::Auto);
        self.solve_ftran_u_in_place(work, limit, SolveMode::Auto);
        self.unpermute_q(work);
        if !self.pfi_etas.is_empty() {
            self.apply_pfi_ftran(work, limit, SolveMode::Auto);
        }
    }

    /// Solve `B x = val * e_row`, leaving `x` in `work`.
    /// Fuses `load_unit` + `permute_rhs_p` into O(1)!
    #[inline]
    pub fn ftran_unit(&self, row: usize, val: f64, work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        assert!(row < self.m);
        work.clear();
        if val != 0.0 {
            let k = unsafe { *self.row_inv.get_unchecked(row) };
            unsafe {
                *work.values.get_unchecked_mut(k as usize) = val;
            }
            work.indices.push(k);
        }
        work.is_sparse = true;
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_ftran_l_in_place(work, limit, SolveMode::Auto);
        self.solve_ftran_u_in_place(work, limit, SolveMode::Auto);
        self.unpermute_q(work);
        if !self.pfi_etas.is_empty() {
            self.apply_pfi_ftran(work, limit, SolveMode::Auto);
        }
    }

    /// Solve `B x = rhs` for dense slices, writing the result into `out`.
    /// Fuses gather-permute on input and scatter-unpermute on output (saves 3 O(m) passes!).
    #[inline]
    pub fn ftran_dense(&self, rhs: &[f64], out: &mut [f64], work: &mut LuWorkspace) {
        assert_eq!(rhs.len(), self.m);
        assert_eq!(out.len(), self.m);
        assert_eq!(work.m, self.m);
        let m = self.m;
        if m == 0 {
            return;
        }
        // Fused load + P * rhs directly into work.values!
        work.indices.clear();
        work.is_sparse = false;
        let rp = self.row_perm.as_ptr();
        let src = rhs.as_ptr();
        let dst = work.values.as_mut_ptr();
        let mut k = 0usize;
        unsafe {
            while k + 4 <= m {
                *dst.add(k) = *src.add(*rp.add(k) as usize);
                *dst.add(k + 1) = *src.add(*rp.add(k + 1) as usize);
                *dst.add(k + 2) = *src.add(*rp.add(k + 2) as usize);
                *dst.add(k + 3) = *src.add(*rp.add(k + 3) as usize);
                k += 4;
            }
            while k < m {
                *dst.add(k) = *src.add(*rp.add(k) as usize);
                k += 1;
            }
        }

        self.solve_ftran_l_in_place(work, 0, SolveMode::ForceDense);
        self.solve_ftran_u_in_place(work, 0, SolveMode::ForceDense);

        if self.pfi_etas.is_empty() {
            // Fused unpermute_q straight into `out` while keeping `work.values` synced!
            let cp = self.col_perm.as_ptr();
            let out_p = out.as_mut_ptr();
            let mut k = 0usize;
            unsafe {
                while k + 4 <= m {
                    *out_p.add(*cp.add(k) as usize) = *dst.add(k);
                    *out_p.add(*cp.add(k + 1) as usize) = *dst.add(k + 1);
                    *out_p.add(*cp.add(k + 2) as usize) = *dst.add(k + 2);
                    *out_p.add(*cp.add(k + 3) as usize) = *dst.add(k + 3);
                    k += 4;
                }
                while k < m {
                    *out_p.add(*cp.add(k) as usize) = *dst.add(k);
                    k += 1;
                }
            }
        } else {
            self.unpermute_q(work);
            self.apply_pfi_ftran(work, 0, SolveMode::ForceDense);
            work.extract_dense(out);
        }
    }

    /// Compute only `v = F * P * a = R_t * ... * R_1 * L_0^{-1} * P * a` for a sparse column `a`.
    pub fn ftran_l_sparse(&self, rhs_idx: &[u32], rhs_val: &[f64], work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        if self.m == 0 {
            return;
        }
        self.load_sparse_permuted_p(rhs_idx, rhs_val, work);
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_ftran_l_in_place(work, limit, SolveMode::Auto);
    }

    /// Compute only `v = F * P * (val * e_row)` in pivot row coordinates into `work`,
    /// reusable directly by `ftran_u_from_v` and `update_ft_with_v`.
    #[inline]
    pub fn ftran_l_unit(&self, row: usize, val: f64, work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        assert!(row < self.m, "ftran_l_unit: row index out of bounds");
        work.clear();
        if val != 0.0 {
            let k = unsafe { *self.row_inv.get_unchecked(row) };
            unsafe {
                *work.values.get_unchecked_mut(k as usize) = val;
            }
            work.indices.push(k);
        }
        work.is_sparse = true;
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_ftran_l_in_place(work, limit, SolveMode::Auto);
    }

    /// Finish FTRAN from a precomputed `v = F * P * a` in `v_work`, writing `alpha = B^{-1} a`
    /// into `alpha_work` (leaving `v_work` untouched for direct reuse in `update_ft_with_v`).
    ///
    /// Copies sparse or dense `v_work` into `alpha_work`, then runs `U^{-1}`, `Q`, and any
    /// active PFI column-etas with zero heap allocations.
    pub fn ftran_u_from_v(&self, v_work: &LuWorkspace, alpha_work: &mut LuWorkspace) {
        assert_eq!(v_work.m, self.m);
        assert_eq!(alpha_work.m, self.m);
        if self.m == 0 {
            return;
        }
        if v_work.is_sparse {
            alpha_work.clear();
            let src = v_work.values.as_ptr();
            let dst = alpha_work.values.as_mut_ptr();
            for &k in &v_work.indices {
                let ku = k as usize;
                let val = unsafe { *src.add(ku) };
                if val != 0.0 {
                    unsafe {
                        *dst.add(ku) = val;
                    }
                    alpha_work.indices.push(k);
                }
            }
            alpha_work.is_sparse = true;
        } else {
            alpha_work.indices.clear();
            alpha_work.values.copy_from_slice(&v_work.values);
            alpha_work.is_sparse = false;
        }
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_ftran_u_in_place(alpha_work, limit, SolveMode::Auto);
        self.unpermute_q(alpha_work);
        if !self.pfi_etas.is_empty() {
            self.apply_pfi_ftran(alpha_work, limit, SolveMode::Auto);
        }
    }

    /// Solve `B x = rhs` in place on `work` with an explicit `SolveMode`.
    pub fn ftran_with_mode(&self, work: &mut LuWorkspace, mode: SolveMode) {
        assert_eq!(work.m, self.m);
        if self.m == 0 {
            return;
        }
        if mode == SolveMode::ForceDense {
            work.set_dense();
        } else if mode == SolveMode::ForceSparse && !work.is_sparse {
            work.collect_indices();
        }
        let limit = self.sparse_limit(mode);

        self.permute_rhs_p(work);
        self.solve_ftran_l_in_place(work, limit, mode);
        self.solve_ftran_u_in_place(work, limit, mode);
        self.unpermute_q(work);
        if !self.pfi_etas.is_empty() {
            self.apply_pfi_ftran(work, limit, mode);
        }
    }

    // =========================================================================
    // Public BTRAN API: solve B^T y = rhs (with fused permutations!)
    // =========================================================================

    /// Solve `B^T y = rhs` in place on `work` (which must already contain `rhs`).
    #[inline]
    pub fn btran(&self, work: &mut LuWorkspace) {
        self.btran_with_mode(work, SolveMode::Auto);
    }

    /// Solve `B^T y = rhs` for a sparse RHS `(rhs_idx, rhs_val)`, leaving `y` in `work`.
    #[inline]
    pub fn btran_sparse(&self, rhs_idx: &[u32], rhs_val: &[f64], work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        if self.m == 0 {
            return;
        }
        if !self.pfi_etas.is_empty() {
            work.load_sparse(rhs_idx, rhs_val);
            self.btran_with_mode(work, SolveMode::Auto);
            return;
        }
        self.load_sparse_permuted_qt(rhs_idx, rhs_val, work);
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_btran_u_in_place(work, limit, SolveMode::Auto);
        if self.ft_etas.len() > 0 {
            self.apply_ft_btran(work, limit, SolveMode::Auto);
        }
        self.solve_btran_l_in_place(work, limit, SolveMode::Auto);
        self.unpermute_pt(work);
    }

    /// Solve `B^T y = val * e_col`, leaving `y` in `work` (hot path in dual simplex!).
    /// Fuses `load_unit` + `permute_rhs_qt` into O(1) when PFI is inactive!
    #[inline]
    pub fn btran_unit(&self, col: usize, val: f64, work: &mut LuWorkspace) {
        assert_eq!(work.m, self.m);
        assert!(col < self.m);
        if !self.pfi_etas.is_empty() {
            work.load_unit(col, val);
            self.btran_with_mode(work, SolveMode::Auto);
            return;
        }
        work.clear();
        if val != 0.0 {
            let k = unsafe { *self.col_inv.get_unchecked(col) };
            unsafe {
                *work.values.get_unchecked_mut(k as usize) = val;
            }
            work.indices.push(k);
        }
        work.is_sparse = true;
        let limit = self.sparse_limit(SolveMode::Auto);
        self.solve_btran_u_in_place(work, limit, SolveMode::Auto);
        if self.ft_etas.len() > 0 {
            self.apply_ft_btran(work, limit, SolveMode::Auto);
        }
        self.solve_btran_l_in_place(work, limit, SolveMode::Auto);
        self.unpermute_pt(work);
    }

    /// Solve `B^T y = rhs` for dense slices, writing the result into `out`.
    #[inline]
    pub fn btran_dense(&self, rhs: &[f64], out: &mut [f64], work: &mut LuWorkspace) {
        assert_eq!(rhs.len(), self.m);
        assert_eq!(out.len(), self.m);
        assert_eq!(work.m, self.m);
        let m = self.m;
        if m == 0 {
            return;
        }
        if !self.pfi_etas.is_empty() {
            work.load_dense(rhs);
            self.btran_with_mode(work, SolveMode::ForceDense);
            work.extract_dense(out);
            return;
        }
        // Fused load + Q^T * rhs directly into work.values!
        work.indices.clear();
        work.is_sparse = false;
        let cp = self.col_perm.as_ptr();
        let src = rhs.as_ptr();
        let dst = work.values.as_mut_ptr();
        let mut k = 0usize;
        unsafe {
            while k + 4 <= m {
                *dst.add(k) = *src.add(*cp.add(k) as usize);
                *dst.add(k + 1) = *src.add(*cp.add(k + 1) as usize);
                *dst.add(k + 2) = *src.add(*cp.add(k + 2) as usize);
                *dst.add(k + 3) = *src.add(*cp.add(k + 3) as usize);
                k += 4;
            }
            while k < m {
                *dst.add(k) = *src.add(*cp.add(k) as usize);
                k += 1;
            }
        }

        self.solve_btran_u_in_place(work, 0, SolveMode::ForceDense);
        if self.ft_etas.len() > 0 {
            self.apply_ft_btran(work, 0, SolveMode::ForceDense);
        }
        self.solve_btran_l_in_place(work, 0, SolveMode::ForceDense);

        // Fused unpermute_pt straight into `out`!
        let rp = self.row_perm.as_ptr();
        let out_p = out.as_mut_ptr();
        let mut k = 0usize;
        unsafe {
            while k + 4 <= m {
                *out_p.add(*rp.add(k) as usize) = *dst.add(k);
                *out_p.add(*rp.add(k + 1) as usize) = *dst.add(k + 1);
                *out_p.add(*rp.add(k + 2) as usize) = *dst.add(k + 2);
                *out_p.add(*rp.add(k + 3) as usize) = *dst.add(k + 3);
                k += 4;
            }
            while k < m {
                *out_p.add(*rp.add(k) as usize) = *dst.add(k);
                k += 1;
            }
        }
    }

    /// Solve `B^T y = rhs` in place on `work` with an explicit `SolveMode`.
    pub fn btran_with_mode(&self, work: &mut LuWorkspace, mode: SolveMode) {
        assert_eq!(work.m, self.m);
        if self.m == 0 {
            return;
        }
        if mode == SolveMode::ForceDense {
            work.set_dense();
        } else if mode == SolveMode::ForceSparse && !work.is_sparse {
            work.collect_indices();
        }
        let limit = self.sparse_limit(mode);

        if !self.pfi_etas.is_empty() {
            self.apply_pfi_btran(work, limit, mode);
        }
        self.permute_rhs_qt(work);
        self.solve_btran_u_in_place(work, limit, mode);
        if self.ft_etas.len() > 0 {
            self.apply_ft_btran(work, limit, mode);
        }
        self.solve_btran_l_in_place(work, limit, mode);
        self.unpermute_pt(work);
    }

    // =========================================================================
    // Fused Sparse Load + Permute Helpers
    // =========================================================================

    #[inline(always)]
    fn load_sparse_permuted_p(&self, idx: &[u32], val: &[f64], work: &mut LuWorkspace) {
        assert_eq!(idx.len(), val.len(), "ftran_sparse: idx/val length mismatch");
        work.clear();
        let n = idx.len();
        if n == 1 {
            let r = idx[0] as usize;
            let v = val[0];
            assert!(r < self.m, "ftran_sparse: row index out of bounds");
            if v != 0.0 {
                let k = unsafe { *self.row_inv.get_unchecked(r) };
                unsafe {
                    *work.values.get_unchecked_mut(k as usize) = v;
                }
                work.indices.push(k);
            }
            work.is_sparse = true;
            return;
        }
        let st = work.next_stamp();
        let vals = work.values.as_mut_ptr();
        let mark = work.mark.as_mut_ptr();
        let row_inv = self.row_inv.as_ptr();
        for (&r, &v) in idx.iter().zip(val.iter()) {
            let ru = r as usize;
            assert!(ru < self.m, "ftran_sparse: row index out of bounds");
            if v != 0.0 {
                unsafe {
                    let k = *row_inv.add(ru);
                    let ku = k as usize;
                    *vals.add(ku) += v;
                    if *mark.add(ku) != st {
                        *mark.add(ku) = st;
                        work.indices.push(k);
                    }
                }
            }
        }
        work.is_sparse = true;
    }

    #[inline(always)]
    fn load_sparse_permuted_qt(&self, idx: &[u32], val: &[f64], work: &mut LuWorkspace) {
        assert_eq!(idx.len(), val.len(), "btran_sparse: idx/val length mismatch");
        work.clear();
        let n = idx.len();
        if n == 1 {
            let c = idx[0] as usize;
            let v = val[0];
            assert!(c < self.m, "btran_sparse: col index out of bounds");
            if v != 0.0 {
                let k = unsafe { *self.col_inv.get_unchecked(c) };
                unsafe {
                    *work.values.get_unchecked_mut(k as usize) = v;
                }
                work.indices.push(k);
            }
            work.is_sparse = true;
            return;
        }
        let st = work.next_stamp();
        let vals = work.values.as_mut_ptr();
        let mark = work.mark.as_mut_ptr();
        let col_inv = self.col_inv.as_ptr();
        for (&c, &v) in idx.iter().zip(val.iter()) {
            let cu = c as usize;
            assert!(cu < self.m, "btran_sparse: col index out of bounds");
            if v != 0.0 {
                unsafe {
                    let k = *col_inv.add(cu);
                    let ku = k as usize;
                    *vals.add(ku) += v;
                    if *mark.add(ku) != st {
                        *mark.add(ku) = st;
                        work.indices.push(k);
                    }
                }
            }
        }
        work.is_sparse = true;
    }

    // =========================================================================
    // In-Place Permutations (O(1) unit fast-path, unchecked 4x-unrolled dense)
    // =========================================================================

    #[inline(always)]
    pub(crate) fn permute_rhs_p(&self, work: &mut LuWorkspace) {
        let m = self.m;
        if work.is_sparse {
            let n = work.indices.len();
            if n == 0 {
                return;
            }
            if n == 1 {
                unsafe {
                    let r = *work.indices.get_unchecked(0) as usize;
                    let v = *work.values.get_unchecked(r);
                    *work.values.get_unchecked_mut(r) = 0.0;
                    if v != 0.0 {
                        let k = *self.row_inv.get_unchecked(r);
                        *work.values.get_unchecked_mut(k as usize) = v;
                        *work.indices.get_unchecked_mut(0) = k;
                    } else {
                        work.indices.clear();
                    }
                }
                return;
            }
            work.aux_indices.clear();
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let row_inv = self.row_inv.as_ptr();
            for &r in &work.indices {
                unsafe {
                    let ru = r as usize;
                    let v = *vals.add(ru);
                    *vals.add(ru) = 0.0;
                    if v != 0.0 {
                        let k = *row_inv.add(ru);
                        *aux.add(k as usize) = v;
                        work.aux_indices.push(k);
                    }
                }
            }
            work.indices.clear();
            std::mem::swap(&mut work.values, &mut work.aux_values);
            std::mem::swap(&mut work.indices, &mut work.aux_indices);
        } else {
            let vals = work.values.as_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let perm = self.row_perm.as_ptr();
            let mut k = 0usize;
            unsafe {
                while k + 4 <= m {
                    *aux.add(k) = *vals.add(*perm.add(k) as usize);
                    *aux.add(k + 1) = *vals.add(*perm.add(k + 1) as usize);
                    *aux.add(k + 2) = *vals.add(*perm.add(k + 2) as usize);
                    *aux.add(k + 3) = *vals.add(*perm.add(k + 3) as usize);
                    k += 4;
                }
                while k < m {
                    *aux.add(k) = *vals.add(*perm.add(k) as usize);
                    k += 1;
                }
            }
            work.values.fill(0.0);
            std::mem::swap(&mut work.values, &mut work.aux_values);
        }
    }

    #[inline(always)]
    pub(crate) fn unpermute_q(&self, work: &mut LuWorkspace) {
        let m = self.m;
        if work.is_sparse {
            let n = work.indices.len();
            if n == 0 {
                return;
            }
            if n == 1 {
                unsafe {
                    let k = *work.indices.get_unchecked(0) as usize;
                    let v = *work.values.get_unchecked(k);
                    *work.values.get_unchecked_mut(k) = 0.0;
                    if v != 0.0 {
                        let c = *self.col_perm.get_unchecked(k);
                        *work.values.get_unchecked_mut(c as usize) = v;
                        *work.indices.get_unchecked_mut(0) = c;
                    } else {
                        work.indices.clear();
                    }
                }
                return;
            }
            work.aux_indices.clear();
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let col_perm = self.col_perm.as_ptr();
            for &k in &work.indices {
                unsafe {
                    let ku = k as usize;
                    let v = *vals.add(ku);
                    *vals.add(ku) = 0.0;
                    if v != 0.0 {
                        let c = *col_perm.add(ku);
                        *aux.add(c as usize) = v;
                        work.aux_indices.push(c);
                    }
                }
            }
            work.indices.clear();
            std::mem::swap(&mut work.values, &mut work.aux_values);
            std::mem::swap(&mut work.indices, &mut work.aux_indices);
        } else {
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let perm = self.col_perm.as_ptr();
            let mut k = 0usize;
            unsafe {
                while k + 4 <= m {
                    let c0 = *perm.add(k) as usize;
                    let c1 = *perm.add(k + 1) as usize;
                    let c2 = *perm.add(k + 2) as usize;
                    let c3 = *perm.add(k + 3) as usize;
                    *aux.add(c0) = *vals.add(k);
                    *aux.add(c1) = *vals.add(k + 1);
                    *aux.add(c2) = *vals.add(k + 2);
                    *aux.add(c3) = *vals.add(k + 3);
                    *vals.add(k) = 0.0;
                    *vals.add(k + 1) = 0.0;
                    *vals.add(k + 2) = 0.0;
                    *vals.add(k + 3) = 0.0;
                    k += 4;
                }
                while k < m {
                    let c = *perm.add(k) as usize;
                    *aux.add(c) = *vals.add(k);
                    *vals.add(k) = 0.0;
                    k += 1;
                }
            }
            std::mem::swap(&mut work.values, &mut work.aux_values);
        }
    }

    #[inline(always)]
    fn permute_rhs_qt(&self, work: &mut LuWorkspace) {
        let m = self.m;
        if work.is_sparse {
            let n = work.indices.len();
            if n == 0 {
                return;
            }
            if n == 1 {
                unsafe {
                    let c = *work.indices.get_unchecked(0) as usize;
                    let v = *work.values.get_unchecked(c);
                    *work.values.get_unchecked_mut(c) = 0.0;
                    if v != 0.0 {
                        let k = *self.col_inv.get_unchecked(c);
                        *work.values.get_unchecked_mut(k as usize) = v;
                        *work.indices.get_unchecked_mut(0) = k;
                    } else {
                        work.indices.clear();
                    }
                }
                return;
            }
            work.aux_indices.clear();
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let col_inv = self.col_inv.as_ptr();
            for &c in &work.indices {
                unsafe {
                    let cu = c as usize;
                    let v = *vals.add(cu);
                    *vals.add(cu) = 0.0;
                    if v != 0.0 {
                        let k = *col_inv.add(cu);
                        *aux.add(k as usize) = v;
                        work.aux_indices.push(k);
                    }
                }
            }
            work.indices.clear();
            std::mem::swap(&mut work.values, &mut work.aux_values);
            std::mem::swap(&mut work.indices, &mut work.aux_indices);
        } else {
            let vals = work.values.as_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let perm = self.col_perm.as_ptr();
            let mut k = 0usize;
            unsafe {
                while k + 4 <= m {
                    *aux.add(k) = *vals.add(*perm.add(k) as usize);
                    *aux.add(k + 1) = *vals.add(*perm.add(k + 1) as usize);
                    *aux.add(k + 2) = *vals.add(*perm.add(k + 2) as usize);
                    *aux.add(k + 3) = *vals.add(*perm.add(k + 3) as usize);
                    k += 4;
                }
                while k < m {
                    *aux.add(k) = *vals.add(*perm.add(k) as usize);
                    k += 1;
                }
            }
            work.values.fill(0.0);
            std::mem::swap(&mut work.values, &mut work.aux_values);
        }
    }

    #[inline(always)]
    fn unpermute_pt(&self, work: &mut LuWorkspace) {
        let m = self.m;
        if work.is_sparse {
            let n = work.indices.len();
            if n == 0 {
                return;
            }
            if n == 1 {
                unsafe {
                    let k = *work.indices.get_unchecked(0) as usize;
                    let v = *work.values.get_unchecked(k);
                    *work.values.get_unchecked_mut(k) = 0.0;
                    if v != 0.0 {
                        let r = *self.row_perm.get_unchecked(k);
                        *work.values.get_unchecked_mut(r as usize) = v;
                        *work.indices.get_unchecked_mut(0) = r;
                    } else {
                        work.indices.clear();
                    }
                }
                return;
            }
            work.aux_indices.clear();
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let row_perm = self.row_perm.as_ptr();
            for &k in &work.indices {
                unsafe {
                    let ku = k as usize;
                    let v = *vals.add(ku);
                    *vals.add(ku) = 0.0;
                    if v != 0.0 {
                        let r = *row_perm.add(ku);
                        *aux.add(r as usize) = v;
                        work.aux_indices.push(r);
                    }
                }
            }
            work.indices.clear();
            std::mem::swap(&mut work.values, &mut work.aux_values);
            std::mem::swap(&mut work.indices, &mut work.aux_indices);
        } else {
            let vals = work.values.as_mut_ptr();
            let aux = work.aux_values.as_mut_ptr();
            let perm = self.row_perm.as_ptr();
            let mut k = 0usize;
            unsafe {
                while k + 4 <= m {
                    let r0 = *perm.add(k) as usize;
                    let r1 = *perm.add(k + 1) as usize;
                    let r2 = *perm.add(k + 2) as usize;
                    let r3 = *perm.add(k + 3) as usize;
                    *aux.add(r0) = *vals.add(k);
                    *aux.add(r1) = *vals.add(k + 1);
                    *aux.add(r2) = *vals.add(k + 2);
                    *aux.add(r3) = *vals.add(k + 3);
                    *vals.add(k) = 0.0;
                    *vals.add(k + 1) = 0.0;
                    *vals.add(k + 2) = 0.0;
                    *vals.add(k + 3) = 0.0;
                    k += 4;
                }
                while k < m {
                    let r = *perm.add(k) as usize;
                    *aux.add(r) = *vals.add(k);
                    *vals.add(k) = 0.0;
                    k += 1;
                }
            }
            std::mem::swap(&mut work.values, &mut work.aux_values);
        }
    }

    // =========================================================================
    // FTRAN-L: L_0^{-1} + FT row-etas R_1..R_t
    // =========================================================================

    pub(crate) fn solve_ftran_l_in_place(
        &self,
        work: &mut LuWorkspace,
        limit: usize,
        mode: SolveMode,
    ) {
        let try_sparse =
            work.is_sparse && mode != SolveMode::ForceDense && work.indices.len() <= limit;
        let mut stayed_sparse = false;

        if try_sparse {
            // Fast-path: single leaf root (empty L column -> zero DFS, zero scatter!).
            if work.indices.len() == 1 {
                let k = unsafe { *work.indices.get_unchecked(0) as usize };
                let s = unsafe { *self.l.col_ptr.get_unchecked(k) };
                let e = unsafe { *self.l.col_ptr.get_unchecked(k + 1) };
                if s == e {
                    if self.ft_etas.len() > 0 {
                        let nz_stamp = work.next_stamp();
                        unsafe {
                            *work.mark.get_unchecked_mut(k) = nz_stamp;
                        }
                        self.apply_ft_ftran_sparse(work, nz_stamp, limit, mode);
                    }
                    return;
                }
            }

            let max_nodes = if mode == SolveMode::ForceSparse {
                usize::MAX
            } else {
                limit
            };
            if self.dfs_reach_static(&self.l.col_ptr, &self.l.csc_row, work, max_nodes) {
                stayed_sparse = true;
                let has_ft = self.ft_etas.len() > 0;
                let nz_stamp = if has_ft { work.next_stamp() } else { 0 };
                work.indices.clear();
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        ftran_l_sparse_avx512(
                            &work.topo_order,
                            self.l.col_ptr.as_ptr(),
                            self.l.csc_row.as_ptr(),
                            self.l.csc_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            work.mark.as_mut_ptr(),
                            &mut work.indices,
                            has_ft,
                            nz_stamp,
                        );
                    }
                } else {
                    unsafe {
                        ftran_l_sparse_scalar(
                            &work.topo_order,
                            self.l.col_ptr.as_ptr(),
                            self.l.csc_row.as_ptr(),
                            self.l.csc_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            work.mark.as_mut_ptr(),
                            &mut work.indices,
                            has_ft,
                            nz_stamp,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    ftran_l_sparse_scalar(
                        &work.topo_order,
                        self.l.col_ptr.as_ptr(),
                        self.l.csc_row.as_ptr(),
                        self.l.csc_val.as_ptr(),
                        work.values.as_mut_ptr(),
                        work.mark.as_mut_ptr(),
                        &mut work.indices,
                        has_ft,
                        nz_stamp,
                    );
                }
                work.is_sparse = true;

                if has_ft {
                    self.apply_ft_ftran_sparse(work, nz_stamp, limit, mode);
                }
            }
        }

        if !stayed_sparse {
            work.set_dense();
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                unsafe {
                    ftran_l_dense_avx512(
                        self.l.nonempty_cols.as_ptr(),
                        self.l.nonempty_col_ptr.as_ptr(),
                        self.l.nonempty_cols.len(),
                        self.l.csc_row.as_ptr(),
                        self.l.csc_val.as_ptr(),
                        self.ft_etas.pivot.as_ptr(),
                        self.ft_etas.start.as_ptr(),
                        self.ft_etas.idx.as_ptr(),
                        self.ft_etas.val.as_ptr(),
                        self.ft_etas.len(),
                        work.values.as_mut_ptr(),
                    );
                }
                return;
            }
            unsafe {
                ftran_l_dense_scalar(
                    self.l.nonempty_cols.as_ptr(),
                    self.l.nonempty_col_ptr.as_ptr(),
                    self.l.nonempty_cols.len(),
                    self.l.csc_row.as_ptr(),
                    self.l.csc_val.as_ptr(),
                    self.ft_etas.pivot.as_ptr(),
                    self.ft_etas.start.as_ptr(),
                    self.ft_etas.idx.as_ptr(),
                    self.ft_etas.val.as_ptr(),
                    self.ft_etas.len(),
                    work.values.as_mut_ptr(),
                );
            }
        }
    }

    #[inline]
    fn apply_ft_ftran_sparse(
        &self,
        work: &mut LuWorkspace,
        nz_stamp: u32,
        limit: usize,
        mode: SolveMode,
    ) {
        #[cfg(target_arch = "x86_64")]
        if has_avx512() {
            unsafe {
                ft_ftran_sparse_avx512(
                    self.ft_etas.pivot.as_ptr(),
                    self.ft_etas.start.as_ptr(),
                    self.ft_etas.idx.as_ptr(),
                    self.ft_etas.val.as_ptr(),
                    self.ft_etas.len(),
                    work.values.as_mut_ptr(),
                    work.mark.as_mut_ptr(),
                    &mut work.indices,
                    nz_stamp,
                );
            }
        } else {
            unsafe {
                ft_ftran_sparse_scalar(
                    self.ft_etas.pivot.as_ptr(),
                    self.ft_etas.start.as_ptr(),
                    self.ft_etas.idx.as_ptr(),
                    self.ft_etas.val.as_ptr(),
                    self.ft_etas.len(),
                    work.values.as_mut_ptr(),
                    work.mark.as_mut_ptr(),
                    &mut work.indices,
                    nz_stamp,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        unsafe {
            ft_ftran_sparse_scalar(
                self.ft_etas.pivot.as_ptr(),
                self.ft_etas.start.as_ptr(),
                self.ft_etas.idx.as_ptr(),
                self.ft_etas.val.as_ptr(),
                self.ft_etas.len(),
                work.values.as_mut_ptr(),
                work.mark.as_mut_ptr(),
                &mut work.indices,
                nz_stamp,
            );
        }
        if mode == SolveMode::Auto && work.indices.len() > limit {
            work.set_dense();
        }
    }

    // =========================================================================
    // FTRAN-U: solve U * w = z
    // =========================================================================

    pub(crate) fn solve_ftran_u_in_place(
        &self,
        work: &mut LuWorkspace,
        limit: usize,
        mode: SolveMode,
    ) {
        let try_sparse =
            work.is_sparse && mode != SolveMode::ForceDense && work.indices.len() <= limit;
        let mut stayed_sparse = false;

        if try_sparse {
            // Fast-path: single leaf root (empty U column -> scale by inv_diag!).
            if work.indices.len() == 1 {
                let k = unsafe { *work.indices.get_unchecked(0) as usize };
                let sp = unsafe { *self.u.col_span.get_unchecked(k) };
                if sp.len == 0 {
                    unsafe {
                        let xk = *work.values.get_unchecked(k);
                        if xk != 0.0 {
                            *work.values.get_unchecked_mut(k) = if self.u.use_inv_diag {
                                xk * *self.u.inv_diag.get_unchecked(k)
                            } else {
                                xk / *self.u.diag.get_unchecked(k)
                            };
                        } else {
                            work.indices.clear();
                        }
                    }
                    return;
                }
            }

            let max_nodes = if mode == SolveMode::ForceSparse {
                usize::MAX
            } else {
                limit
            };
            if self.dfs_reach_dynamic(&self.u.col_span, &self.u.col_row, work, max_nodes) {
                stayed_sparse = true;
                work.indices.clear();
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        u_sparse_avx512(
                            &work.topo_order,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.col_span.as_ptr(),
                            self.u.col_row.as_ptr(),
                            self.u.col_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                } else {
                    unsafe {
                        u_sparse_scalar(
                            &work.topo_order,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.col_span.as_ptr(),
                            self.u.col_row.as_ptr(),
                            self.u.col_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    u_sparse_scalar(
                        &work.topo_order,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.col_span.as_ptr(),
                        self.u.col_row.as_ptr(),
                        self.u.col_val.as_ptr(),
                        work.values.as_mut_ptr(),
                        &mut work.indices,
                    );
                }
                work.is_sparse = true;
            }
        }

        if !stayed_sparse {
            work.set_dense();
            if self.u.is_identity_order {
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        ftran_u_dense_id_avx512(
                            self.m,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.col_span.as_ptr(),
                            self.u.col_row.as_ptr(),
                            self.u.col_val.as_ptr(),
                            work.values.as_mut_ptr(),
                        );
                    }
                    return;
                }
                unsafe {
                    ftran_u_dense_id_scalar(
                        self.m,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.col_span.as_ptr(),
                        self.u.col_row.as_ptr(),
                        self.u.col_val.as_ptr(),
                        work.values.as_mut_ptr(),
                    );
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        ftran_u_dense_linked_avx512(
                            self.u.order_link.as_ptr(),
                            self.u.order_tail,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.col_span.as_ptr(),
                            self.u.col_row.as_ptr(),
                            self.u.col_val.as_ptr(),
                            work.values.as_mut_ptr(),
                        );
                    }
                    return;
                }
                unsafe {
                    ftran_u_dense_linked_scalar(
                        self.u.order_link.as_ptr(),
                        self.u.order_tail,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.col_span.as_ptr(),
                        self.u.col_row.as_ptr(),
                        self.u.col_val.as_ptr(),
                        work.values.as_mut_ptr(),
                    );
                }
            }
        }
    }

    // =========================================================================
    // BTRAN-U: solve U^T * w = c_tilde (also reused by Forrest-Tomlin update!)
    // =========================================================================

    pub(crate) fn solve_btran_u_in_place(
        &self,
        work: &mut LuWorkspace,
        limit: usize,
        mode: SolveMode,
    ) {
        let try_sparse =
            work.is_sparse && mode != SolveMode::ForceDense && work.indices.len() <= limit;
        let mut stayed_sparse = false;

        if try_sparse {
            // Fast-path: single leaf root (empty U row -> scale by inv_diag!).
            if work.indices.len() == 1 {
                let k = unsafe { *work.indices.get_unchecked(0) as usize };
                let sp = unsafe { *self.u.row_span.get_unchecked(k) };
                if sp.len == 0 {
                    unsafe {
                        let wk = *work.values.get_unchecked(k);
                        if wk != 0.0 {
                            *work.values.get_unchecked_mut(k) = if self.u.use_inv_diag {
                                wk * *self.u.inv_diag.get_unchecked(k)
                            } else {
                                wk / *self.u.diag.get_unchecked(k)
                            };
                        } else {
                            work.indices.clear();
                        }
                    }
                    return;
                }
            }

            let max_nodes = if mode == SolveMode::ForceSparse {
                usize::MAX
            } else {
                limit
            };
            if self.dfs_reach_dynamic(&self.u.row_span, &self.u.row_col, work, max_nodes) {
                stayed_sparse = true;
                work.indices.clear();
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        u_sparse_avx512(
                            &work.topo_order,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.row_span.as_ptr(),
                            self.u.row_col.as_ptr(),
                            self.u.row_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                } else {
                    unsafe {
                        u_sparse_scalar(
                            &work.topo_order,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.row_span.as_ptr(),
                            self.u.row_col.as_ptr(),
                            self.u.row_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    u_sparse_scalar(
                        &work.topo_order,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.row_span.as_ptr(),
                        self.u.row_col.as_ptr(),
                        self.u.row_val.as_ptr(),
                        work.values.as_mut_ptr(),
                        &mut work.indices,
                    );
                }
                work.is_sparse = true;
            }
        }

        if !stayed_sparse {
            work.set_dense();
            if self.u.is_identity_order {
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        btran_u_dense_id_avx512(
                            self.m,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.row_span.as_ptr(),
                            self.u.row_col.as_ptr(),
                            self.u.row_val.as_ptr(),
                            work.values.as_mut_ptr(),
                        );
                    }
                    return;
                }
                unsafe {
                    btran_u_dense_id_scalar(
                        self.m,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.row_span.as_ptr(),
                        self.u.row_col.as_ptr(),
                        self.u.row_val.as_ptr(),
                        work.values.as_mut_ptr(),
                    );
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        btran_u_dense_linked_avx512(
                            self.u.order_link.as_ptr(),
                            self.u.order_head,
                            self.u.use_inv_diag,
                            self.u.diag.as_ptr(),
                            self.u.inv_diag.as_ptr(),
                            self.u.row_span.as_ptr(),
                            self.u.row_col.as_ptr(),
                            self.u.row_val.as_ptr(),
                            work.values.as_mut_ptr(),
                        );
                    }
                    return;
                }
                unsafe {
                    btran_u_dense_linked_scalar(
                        self.u.order_link.as_ptr(),
                        self.u.order_head,
                        self.u.use_inv_diag,
                        self.u.diag.as_ptr(),
                        self.u.inv_diag.as_ptr(),
                        self.u.row_span.as_ptr(),
                        self.u.row_col.as_ptr(),
                        self.u.row_val.as_ptr(),
                        work.values.as_mut_ptr(),
                    );
                }
            }
        }
    }

    // =========================================================================
    // FT transpose row-etas R_t^T..R_1^T and BTRAN-L (L_0^T * z = w)
    // =========================================================================

    fn apply_ft_btran(&self, work: &mut LuWorkspace, limit: usize, mode: SolveMode) {
        let ft_piv = self.ft_etas.pivot.as_ptr();
        let ft_start = self.ft_etas.start.as_ptr();
        let ft_idx = self.ft_etas.idx.as_ptr();
        let ft_val = self.ft_etas.val.as_ptr();
        let n_ft = self.ft_etas.len();
        let vals = work.values.as_mut_ptr();

        if work.is_sparse && mode != SolveMode::ForceDense {
            let nz_stamp = work.next_stamp();
            let mark = work.mark.as_mut_ptr();
            unsafe {
                for &k in &work.indices {
                    *mark.add(k as usize) = nz_stamp;
                }
                for t in (0..n_ft).rev() {
                    let ws = *vals.add(*ft_piv.add(t) as usize);
                    if ws != 0.0 {
                        let s = *ft_start.add(t) as usize;
                        let e = *ft_start.add(t + 1) as usize;
                        let neg_ws = -ws;
                        for p in s..e {
                            let j = *ft_idx.add(p);
                            let ju = j as usize;
                            *vals.add(ju) += neg_ws * *ft_val.add(p);
                            if *mark.add(ju) != nz_stamp {
                                *mark.add(ju) = nz_stamp;
                                work.indices.push(j);
                            }
                        }
                    }
                }
            }
            if mode == SolveMode::Auto && work.indices.len() > limit {
                work.set_dense();
            }
        } else {
            work.set_dense();
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                unsafe {
                    ft_btran_dense_avx512(ft_piv, ft_start, ft_idx, ft_val, n_ft, vals);
                }
                return;
            }
            unsafe {
                ft_btran_dense_scalar(ft_piv, ft_start, ft_idx, ft_val, n_ft, vals);
            }
        }
    }

    fn solve_btran_l_in_place(&self, work: &mut LuWorkspace, limit: usize, mode: SolveMode) {
        let try_sparse =
            work.is_sparse && mode != SolveMode::ForceDense && work.indices.len() <= limit;
        let mut stayed_sparse = false;

        if try_sparse {
            // Fast-path: single leaf root (empty L row -> zero work!).
            if work.indices.len() == 1 {
                let k = unsafe { *work.indices.get_unchecked(0) as usize };
                let s = unsafe { *self.l.row_ptr.get_unchecked(k) };
                let e = unsafe { *self.l.row_ptr.get_unchecked(k + 1) };
                if s == e {
                    return;
                }
            }

            let max_nodes = if mode == SolveMode::ForceSparse {
                usize::MAX
            } else {
                limit
            };
            if self.dfs_reach_static(&self.l.row_ptr, &self.l.csr_col, work, max_nodes) {
                stayed_sparse = true;
                work.indices.clear();
                #[cfg(target_arch = "x86_64")]
                if has_avx512() {
                    unsafe {
                        btran_l_sparse_avx512(
                            &work.topo_order,
                            self.l.row_ptr.as_ptr(),
                            self.l.csr_col.as_ptr(),
                            self.l.csr_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                } else {
                    unsafe {
                        btran_l_sparse_scalar(
                            &work.topo_order,
                            self.l.row_ptr.as_ptr(),
                            self.l.csr_col.as_ptr(),
                            self.l.csr_val.as_ptr(),
                            work.values.as_mut_ptr(),
                            &mut work.indices,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                unsafe {
                    btran_l_sparse_scalar(
                        &work.topo_order,
                        self.l.row_ptr.as_ptr(),
                        self.l.csr_col.as_ptr(),
                        self.l.csr_val.as_ptr(),
                        work.values.as_mut_ptr(),
                        &mut work.indices,
                    );
                }
                work.is_sparse = true;
            }
        }

        if !stayed_sparse {
            work.set_dense();
            #[cfg(target_arch = "x86_64")]
            if has_avx512() {
                unsafe {
                    btran_l_dense_avx512(
                        self.l.nonempty_rows.as_ptr(),
                        self.l.nonempty_row_ptr.as_ptr(),
                        self.l.nonempty_rows.len(),
                        self.l.csr_col.as_ptr(),
                        self.l.csr_val.as_ptr(),
                        work.values.as_mut_ptr(),
                    );
                }
                return;
            }
            unsafe {
                btran_l_dense_scalar(
                    self.l.nonempty_rows.as_ptr(),
                    self.l.nonempty_row_ptr.as_ptr(),
                    self.l.nonempty_rows.len(),
                    self.l.csr_col.as_ptr(),
                    self.l.csr_val.as_ptr(),
                    work.values.as_mut_ptr(),
                );
            }
        }
    }

    // =========================================================================
    // PFI column-eta forward/transpose application
    // =========================================================================

    pub(crate) fn apply_pfi_ftran(&self, work: &mut LuWorkspace, limit: usize, mode: SolveMode) {
        let pfi = &self.pfi_etas;
        let vals = work.values.as_mut_ptr();
        if work.is_sparse && mode != SolveMode::ForceDense {
            let nz_stamp = work.next_stamp();
            let mark = work.mark.as_mut_ptr();
            unsafe {
                for &i in &work.indices {
                    *mark.add(i as usize) = nz_stamp;
                }
                for t in 0..pfi.len() {
                    let p = *pfi.pivot_col.get_unchecked(t) as usize;
                    let xp = *vals.add(p);
                    if xp != 0.0 {
                        let xp_new = xp / *pfi.pivot_val.get_unchecked(t);
                        *vals.add(p) = xp_new;
                        let s = *pfi.start.get_unchecked(t) as usize;
                        let e = *pfi.start.get_unchecked(t + 1) as usize;
                        let neg_xp = -xp_new;
                        for idx_p in s..e {
                            let i = *pfi.idx.get_unchecked(idx_p);
                            let iu = i as usize;
                            *vals.add(iu) += neg_xp * *pfi.val.get_unchecked(idx_p);
                            if *mark.add(iu) != nz_stamp {
                                *mark.add(iu) = nz_stamp;
                                work.indices.push(i);
                            }
                        }
                    }
                }
            }
            if mode == SolveMode::Auto && work.indices.len() > limit {
                work.set_dense();
            }
        } else {
            work.set_dense();
            unsafe {
                for t in 0..pfi.len() {
                    let p = *pfi.pivot_col.get_unchecked(t) as usize;
                    let xp = *vals.add(p);
                    if xp != 0.0 {
                        let xp_new = xp / *pfi.pivot_val.get_unchecked(t);
                        *vals.add(p) = xp_new;
                        let s = *pfi.start.get_unchecked(t) as usize;
                        let e = *pfi.start.get_unchecked(t + 1) as usize;
                        scatter_sub_scaled_scalar(
                            xp_new,
                            pfi.idx.as_ptr().add(s),
                            pfi.val.as_ptr().add(s),
                            e - s,
                            vals,
                        );
                    }
                }
            }
        }
    }

    fn apply_pfi_btran(&self, work: &mut LuWorkspace, limit: usize, mode: SolveMode) {
        let pfi = &self.pfi_etas;
        let vals = work.values.as_mut_ptr();
        if work.is_sparse && mode != SolveMode::ForceDense {
            let nz_stamp = work.next_stamp();
            let mark = work.mark.as_mut_ptr();
            unsafe {
                for &i in &work.indices {
                    *mark.add(i as usize) = nz_stamp;
                }
                for t in (0..pfi.len()).rev() {
                    let p_u32 = *pfi.pivot_col.get_unchecked(t);
                    let p = p_u32 as usize;
                    let s = *pfi.start.get_unchecked(t) as usize;
                    let e = *pfi.start.get_unchecked(t + 1) as usize;
                    let dot = sparse_dot_scalar(
                        pfi.idx.as_ptr().add(s),
                        pfi.val.as_ptr().add(s),
                        e - s,
                        vals,
                    );
                    let rhs_p = *vals.add(p) - dot;
                    if rhs_p != 0.0 {
                        *vals.add(p) = rhs_p / *pfi.pivot_val.get_unchecked(t);
                        if *mark.add(p) != nz_stamp {
                            *mark.add(p) = nz_stamp;
                            work.indices.push(p_u32);
                        }
                    } else {
                        *vals.add(p) = 0.0;
                    }
                }
            }
            if mode == SolveMode::Auto && work.indices.len() > limit {
                work.set_dense();
            }
        } else {
            work.set_dense();
            unsafe {
                for t in (0..pfi.len()).rev() {
                    let p = *pfi.pivot_col.get_unchecked(t) as usize;
                    let s = *pfi.start.get_unchecked(t) as usize;
                    let e = *pfi.start.get_unchecked(t + 1) as usize;
                    let dot = sparse_dot_scalar(
                        pfi.idx.as_ptr().add(s),
                        pfi.val.as_ptr().add(s),
                        e - s,
                        vals,
                    );
                    *vals.add(p) = (*vals.add(p) - dot) / *pfi.pivot_val.get_unchecked(t);
                }
            }
        }
    }

    // =========================================================================
    // Leaf-Skipping Single-Stack Gilbert-Peierls Topological DFS
    // =========================================================================

    fn dfs_reach_static(
        &self,
        ptr: &[u32],
        adj: &[u32],
        work: &mut LuWorkspace,
        max_nodes: usize,
    ) -> bool {
        let st = work.next_stamp();
        work.topo_order.clear();
        work.dfs_stack.clear();

        let ptr_p = ptr.as_ptr();
        let adj_p = adj.as_ptr();
        let mark_p = work.mark.as_mut_ptr();
        let n_roots = work.indices.len();

        unsafe {
            for idx_i in 0..n_roots {
                let root = *work.indices.get_unchecked(idx_i);
                let ru = root as usize;
                if *mark_p.add(ru) == st {
                    continue;
                }
                *mark_p.add(ru) = st;
                let rs = *ptr_p.add(ru);
                let re = *ptr_p.add(ru + 1);
                if rs == re {
                    work.topo_order.push(root);
                    if work.topo_order.len() > max_nodes {
                        work.topo_order.clear();
                        return false;
                    }
                    continue;
                }

                work.dfs_stack.push(DfsFrame {
                    node: root,
                    cur: rs,
                    end: re,
                });

                while !work.dfs_stack.is_empty() {
                    let top_idx = work.dfs_stack.len() - 1;
                    let frame = *work.dfs_stack.get_unchecked(top_idx);
                    let mut cur = frame.cur;
                    let end = frame.end;
                    let mut descended = false;

                    while cur < end {
                        let v = *adj_p.add(cur as usize);
                        cur += 1;
                        let vu = v as usize;
                        if *mark_p.add(vu) != st {
                            *mark_p.add(vu) = st;
                            let vs = *ptr_p.add(vu);
                            let ve = *ptr_p.add(vu + 1);
                            if vs == ve {
                                work.topo_order.push(v);
                                if work.topo_order.len() + work.dfs_stack.len() > max_nodes {
                                    work.dfs_stack.clear();
                                    work.topo_order.clear();
                                    return false;
                                }
                            } else {
                                work.dfs_stack.get_unchecked_mut(top_idx).cur = cur;
                                work.dfs_stack.push(DfsFrame {
                                    node: v,
                                    cur: vs,
                                    end: ve,
                                });
                                if work.topo_order.len() + work.dfs_stack.len() > max_nodes {
                                    work.dfs_stack.clear();
                                    work.topo_order.clear();
                                    return false;
                                }
                                descended = true;
                                break;
                            }
                        }
                    }

                    if !descended {
                        work.dfs_stack.pop();
                        work.topo_order.push(frame.node);
                    }
                }
            }
        }
        true
    }

    fn dfs_reach_dynamic(
        &self,
        spans: &[Span],
        adj: &[u32],
        work: &mut LuWorkspace,
        max_nodes: usize,
    ) -> bool {
        let st = work.next_stamp();
        work.topo_order.clear();
        work.dfs_stack.clear();

        let span_p = spans.as_ptr();
        let adj_p = adj.as_ptr();
        let mark_p = work.mark.as_mut_ptr();
        let n_roots = work.indices.len();

        unsafe {
            for idx_i in 0..n_roots {
                let root = *work.indices.get_unchecked(idx_i);
                let ru = root as usize;
                if *mark_p.add(ru) == st {
                    continue;
                }
                *mark_p.add(ru) = st;
                let sp = *span_p.add(ru);
                if sp.len == 0 {
                    work.topo_order.push(root);
                    if work.topo_order.len() > max_nodes {
                        work.topo_order.clear();
                        return false;
                    }
                    continue;
                }

                work.dfs_stack.push(DfsFrame {
                    node: root,
                    cur: sp.start,
                    end: sp.start + sp.len,
                });

                while !work.dfs_stack.is_empty() {
                    let top_idx = work.dfs_stack.len() - 1;
                    let frame = *work.dfs_stack.get_unchecked(top_idx);
                    let mut cur = frame.cur;
                    let end = frame.end;
                    let mut descended = false;

                    while cur < end {
                        let v = *adj_p.add(cur as usize);
                        cur += 1;
                        let vu = v as usize;
                        if *mark_p.add(vu) != st {
                            *mark_p.add(vu) = st;
                            let vsp = *span_p.add(vu);
                            if vsp.len == 0 {
                                work.topo_order.push(v);
                                if work.topo_order.len() + work.dfs_stack.len() > max_nodes {
                                    work.dfs_stack.clear();
                                    work.topo_order.clear();
                                    return false;
                                }
                            } else {
                                work.dfs_stack.get_unchecked_mut(top_idx).cur = cur;
                                work.dfs_stack.push(DfsFrame {
                                    node: v,
                                    cur: vsp.start,
                                    end: vsp.start + vsp.len,
                                });
                                if work.topo_order.len() + work.dfs_stack.len() > max_nodes {
                                    work.dfs_stack.clear();
                                    work.topo_order.clear();
                                    return false;
                                }
                                descended = true;
                                break;
                            }
                        }
                    }

                    if !descended {
                        work.dfs_stack.pop();
                        work.topo_order.push(frame.node);
                    }
                }
            }
        }
        true
    }

    /// Diagnostic helper (off hot path): count exact factor nonzeros + diagonals touched
    /// by a hyper-sparse FTRAN for a given sparse RHS.
    pub fn count_ftran_touched_nnz(
        &self,
        rhs_idx: &[u32],
        rhs_val: &[f64],
        work: &mut LuWorkspace,
    ) -> (usize, usize, bool) {
        self.load_sparse_permuted_p(rhs_idx, rhs_val, work);
        let limit = self.sparse_limit(SolveMode::Auto);
        let mut touched = 0usize;
        if self.dfs_reach_static(&self.l.col_ptr, &self.l.csc_row, work, limit) {
            for &k in &work.topo_order {
                let ku = k as usize;
                touched += 1 + (self.l.col_ptr[ku + 1] - self.l.col_ptr[ku]) as usize;
            }
        } else {
            touched += self.l.csc_row.len() + self.m;
        }
        self.load_sparse_permuted_p(rhs_idx, rhs_val, work);
        self.solve_ftran_l_in_place(work, limit, SolveMode::Auto);
        if work.is_sparse && self.dfs_reach_dynamic(&self.u.col_span, &self.u.col_row, work, limit) {
            for &k in &work.topo_order {
                let ku = k as usize;
                touched += 1 + self.u.col_span[ku].len as usize;
            }
        } else {
            touched += self.u.nnz + self.m;
        }
        self.ftran_sparse(rhs_idx, rhs_val, work);
        let stayed_sparse = work.is_sparse;
        let out_nnz = if work.is_sparse {
            work.indices.len()
        } else {
            work.values.iter().filter(|&&v| v != 0.0).count()
        };
        (touched, out_nnz, stayed_sparse)
    }

    /// Diagnostic helper (off hot path): count exact factor nonzeros + diagonals touched
    /// by a hyper-sparse BTRAN for a unit RHS `e_col`.
    pub fn count_btran_unit_touched_nnz(
        &self,
        col: usize,
        work: &mut LuWorkspace,
    ) -> (usize, usize, bool) {
        work.load_unit(col, 1.0);
        self.permute_rhs_qt(work);
        let limit = self.sparse_limit(SolveMode::Auto);
        let mut touched = 0usize;
        if self.dfs_reach_dynamic(&self.u.row_span, &self.u.row_col, work, limit) {
            for &k in &work.topo_order {
                let ku = k as usize;
                touched += 1 + self.u.row_span[ku].len as usize;
            }
        } else {
            touched += self.u.nnz + self.m;
        }
        work.load_unit(col, 1.0);
        self.permute_rhs_qt(work);
        self.solve_btran_u_in_place(work, limit, SolveMode::Auto);
        if self.ft_etas.len() > 0 {
            self.apply_ft_btran(work, limit, SolveMode::Auto);
        }
        if work.is_sparse && self.dfs_reach_static(&self.l.row_ptr, &self.l.csr_col, work, limit) {
            for &k in &work.topo_order {
                let ku = k as usize;
                touched += 1 + (self.l.row_ptr[ku + 1] - self.l.row_ptr[ku]) as usize;
            }
        } else {
            touched += self.l.csr_col.len() + self.m;
        }
        self.btran_unit(col, 1.0, work);
        let stayed_sparse = work.is_sparse;
        let out_nnz = if work.is_sparse {
            work.indices.len()
        } else {
            work.values.iter().filter(|&&v| v != 0.0).count()
        };
        (touched, out_nnz, stayed_sparse)
    }
}
