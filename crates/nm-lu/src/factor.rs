//! Roofline-optimized sparse LU factorization:
//! - Fast-path `CleanBasis` skipping `mark`/`acc` scatter on already-sorted, duplicate-free CSC inputs
//! - Stage 1: Zero-bucket, zero-slack fast triangularization (col singletons, then row singletons)
//! - Stage 2: Compact `u32` active core with 8-byte `OrderLink` buckets, `min_deg` tracking,
//!   **deferred row-bucket updates** (1 unlink + 1 reinsert per pivot row instead of per fill-in!),
//!   Zlatev Markowitz search, and outer-dispatched AVX-512F+FMA inlined `find_u32` + elimination
//! - Tight-packed `L` (with packed `nonempty_cols`/`nonempty_rows`) and zero-slack `U` with `inv_diag`
//!   and O(1) doubly-linked `order_link`.

use crate::simd_kernels::{find_u32_scalar, has_avx512};
use crate::{
    BasisCol, CscView, DynamicU, FtEtaPool, LuConfig, LuError, LuFactor, LuStats, NONE, OrderLink,
    PfiEtaPool, Span, StaticFactor,
};

#[cfg(target_arch = "x86_64")]
use crate::simd_kernels::find_u32_slice_avx512;

const CORE_ARENA_SLACK: usize = 4;

/// Validated, deduplicated `m x m` CSC basis using compact `u32` pointers.
struct CleanBasis {
    m: usize,
    col_ptr: Vec<u32>,
    row_idx: Vec<u32>,
    values: Vec<f64>,
    max_a_abs: f64,
}

impl CleanBasis {
    fn from_csc(mat: &CscView<'_>) -> Result<Self, LuError> {
        mat.validate()?;
        if mat.m != mat.n {
            return Err(LuError::InvalidDimensions);
        }
        let m = mat.m;
        let mut col_ptr = vec![0u32; m + 1];
        let mut row_idx = Vec::with_capacity(mat.nnz());
        let mut values = Vec::with_capacity(mat.nnz());
        let mut max_a_abs = 0.0f64;

        // Lazily allocated ONLY if an unsorted or duplicate column is encountered!
        let mut mark: Vec<u32> = Vec::new();
        let mut acc: Vec<f64> = Vec::new();
        let mut touched: Vec<u32> = Vec::new();
        let mut stamp = 0u32;

        for j in 0..m {
            let (rows, vals) = mat.col(j);
            let len = rows.len();
            if len == 0 {
                col_ptr[j + 1] = row_idx.len() as u32;
                continue;
            }
            // Fast path: check if strictly increasing (no duplicates!).
            let mut strictly_sorted = true;
            let mut prev_r = rows[0];
            for t in 1..len {
                let r = rows[t];
                if r <= prev_r {
                    strictly_sorted = false;
                    break;
                }
                prev_r = r;
            }

            if strictly_sorted {
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    if v != 0.0 {
                        let av = v.abs();
                        if av > max_a_abs {
                            max_a_abs = av;
                        }
                        row_idx.push(r);
                        values.push(v);
                    }
                }
            } else {
                if mark.is_empty() {
                    mark.resize(m, 0);
                    acc.resize(m, 0.0);
                    touched.reserve(64);
                }
                stamp += 1;
                touched.clear();
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    if v != 0.0 {
                        let ru = r as usize;
                        unsafe {
                            let mp = mark.get_unchecked_mut(ru);
                            if *mp != stamp {
                                *mp = stamp;
                                *acc.get_unchecked_mut(ru) = v;
                                touched.push(r);
                            } else {
                                *acc.get_unchecked_mut(ru) += v;
                            }
                        }
                    }
                }
                for &r in &touched {
                    let ru = r as usize;
                    let v = unsafe {
                        let p = acc.get_unchecked_mut(ru);
                        let val = *p;
                        *p = 0.0;
                        val
                    };
                    if !v.is_finite() {
                        return Err(LuError::NonFiniteValue);
                    }
                    if v != 0.0 {
                        let av = v.abs();
                        if av > max_a_abs {
                            max_a_abs = av;
                        }
                        row_idx.push(r);
                        values.push(v);
                    }
                }
            }
            col_ptr[j + 1] = row_idx.len() as u32;
        }

        Ok(Self {
            m,
            col_ptr,
            row_idx,
            values,
            max_a_abs,
        })
    }

    fn from_basis(m: usize, a: &CscView<'_>, basis_cols: &[BasisCol]) -> Result<Self, LuError> {
        a.validate()?;
        if a.m != m || basis_cols.len() != m {
            return Err(LuError::InvalidDimensions);
        }
        let mut col_ptr = vec![0u32; m + 1];
        let mut row_idx = Vec::with_capacity(m * 4);
        let mut values = Vec::with_capacity(m * 4);
        let mut max_a_abs = 0.0f64;

        let mut mark: Vec<u32> = Vec::new();
        let mut acc: Vec<f64> = Vec::new();
        let mut touched: Vec<u32> = Vec::new();
        let mut stamp = 0u32;

        for (j, &bc) in basis_cols.iter().enumerate() {
            match bc {
                BasisCol::Structural(col) => {
                    if col >= a.n {
                        return Err(LuError::IndexOutOfBounds);
                    }
                    let (rows, vals) = a.col(col);
                    let len = rows.len();
                    if len == 0 {
                        col_ptr[j + 1] = row_idx.len() as u32;
                        continue;
                    }
                    let mut strictly_sorted = true;
                    let mut prev_r = rows[0];
                    for t in 1..len {
                        let r = rows[t];
                        if r <= prev_r {
                            strictly_sorted = false;
                            break;
                        }
                        prev_r = r;
                    }
                    if strictly_sorted {
                        for (&r, &v) in rows.iter().zip(vals.iter()) {
                            if v != 0.0 {
                                let av = v.abs();
                                if av > max_a_abs {
                                    max_a_abs = av;
                                }
                                row_idx.push(r);
                                values.push(v);
                            }
                        }
                    } else {
                        if mark.is_empty() {
                            mark.resize(m, 0);
                            acc.resize(m, 0.0);
                            touched.reserve(64);
                        }
                        stamp += 1;
                        touched.clear();
                        for (&r, &v) in rows.iter().zip(vals.iter()) {
                            if v != 0.0 {
                                let ru = r as usize;
                                unsafe {
                                    let mp = mark.get_unchecked_mut(ru);
                                    if *mp != stamp {
                                        *mp = stamp;
                                        *acc.get_unchecked_mut(ru) = v;
                                        touched.push(r);
                                    } else {
                                        *acc.get_unchecked_mut(ru) += v;
                                    }
                                }
                            }
                        }
                        for &r in &touched {
                            let ru = r as usize;
                            let v = unsafe {
                                let p = acc.get_unchecked_mut(ru);
                                let val = *p;
                                *p = 0.0;
                                val
                            };
                            if !v.is_finite() {
                                return Err(LuError::NonFiniteValue);
                            }
                            if v != 0.0 {
                                let av = v.abs();
                                if av > max_a_abs {
                                    max_a_abs = av;
                                }
                                row_idx.push(r);
                                values.push(v);
                            }
                        }
                    }
                }
                BasisCol::Unit { row, coeff } => {
                    if row >= m {
                        return Err(LuError::IndexOutOfBounds);
                    }
                    if !coeff.is_finite() {
                        return Err(LuError::NonFiniteValue);
                    }
                    if coeff != 0.0 {
                        let av = coeff.abs();
                        if av > max_a_abs {
                            max_a_abs = av;
                        }
                        row_idx.push(row as u32);
                        values.push(coeff);
                    }
                }
            }
            col_ptr[j + 1] = row_idx.len() as u32;
        }

        Ok(Self {
            m,
            col_ptr,
            row_idx,
            values,
            max_a_abs,
        })
    }
}

/// Compact `u32` active core submatrix used ONLY for Stage 2 Markowitz pivots
/// after Stage 1 zero-bucket triangular peeling has eliminated all initial singletons.
/// Uses power-of-2 `OrderLink` (8 bytes = 1-cycle shift index) + separate `u32` bucket array.
struct ActiveCore {
    m: usize,
    max_deg: usize,

    col_span: Vec<Span>,
    col_cap: Vec<u32>,
    col_row: Vec<u32>,
    col_val: Vec<f64>,
    col_max: Vec<f64>,
    col_active: Vec<u8>,

    row_span: Vec<Span>,
    row_cap: Vec<u32>,
    row_col: Vec<u32>,
    row_active: Vec<u8>,

    live_nnz: usize,

    col_head: Vec<u32>,
    col_link: Vec<OrderLink>,
    col_bucket: Vec<u32>,
    min_col_deg: usize,

    row_head: Vec<u32>,
    row_link: Vec<OrderLink>,
    row_bucket: Vec<u32>,
    min_row_deg: usize,
}

impl ActiveCore {
    fn from_clean_direct(basis: &CleanBasis) -> Result<Self, LuError> {
        let m = basis.m;
        let nnz = basis.row_idx.len();

        let mut row_deg = vec![0u32; m];
        for &r in &basis.row_idx {
            unsafe {
                *row_deg.get_unchecked_mut(r as usize) += 1;
            }
        }
        for i in 0..m {
            if row_deg[i] == 0 {
                return Err(LuError::Singular { rank: 0, expected: m });
            }
        }

        let mut col_span = vec![Span::default(); m];
        let mut col_cap = vec![0u32; m];
        let mut total_col_cap = 0usize;
        for j in 0..m {
            let len = (basis.col_ptr[j + 1] - basis.col_ptr[j]) as usize;
            if len == 0 {
                return Err(LuError::Singular { rank: 0, expected: m });
            }
            let cap = len + CORE_ARENA_SLACK;
            col_span[j] = Span {
                start: total_col_cap as u32,
                len: len as u32,
            };
            col_cap[j] = cap as u32;
            total_col_cap += cap;
        }
        let col_reserve = (total_col_cap * 2).max(total_col_cap + 1024);
        let mut col_row = Vec::with_capacity(col_reserve);
        let mut col_val = Vec::with_capacity(col_reserve);
        col_row.resize(total_col_cap, 0);
        col_val.resize(total_col_cap, 0.0);
        let mut col_max = vec![0.0f64; m];

        for j in 0..m {
            let src_s = basis.col_ptr[j] as usize;
            let len = col_span[j].len as usize;
            let dst_s = col_span[j].start as usize;
            let mut cmax = 0.0f64;
            for t in 0..len {
                unsafe {
                    let r = *basis.row_idx.get_unchecked(src_s + t);
                    let v = *basis.values.get_unchecked(src_s + t);
                    *col_row.get_unchecked_mut(dst_s + t) = r;
                    *col_val.get_unchecked_mut(dst_s + t) = v;
                    let av = v.abs();
                    if av > cmax {
                        cmax = av;
                    }
                }
            }
            col_max[j] = cmax;
        }

        let mut row_span = vec![Span::default(); m];
        let mut row_cap = vec![0u32; m];
        let mut total_row_cap = 0usize;
        for i in 0..m {
            let deg = row_deg[i] as usize;
            let cap = deg + CORE_ARENA_SLACK;
            row_span[i] = Span {
                start: total_row_cap as u32,
                len: 0,
            };
            row_cap[i] = cap as u32;
            total_row_cap += cap;
        }
        let row_reserve = (total_row_cap * 2).max(total_row_cap + 1024);
        let mut row_col = Vec::with_capacity(row_reserve);
        row_col.resize(total_row_cap, 0);

        for j in 0..m {
            let sp = col_span[j];
            let s = sp.start as usize;
            let e = s + sp.len as usize;
            for p in s..e {
                unsafe {
                    let r = *col_row.get_unchecked(p) as usize;
                    let rsp = row_span.get_unchecked_mut(r);
                    let dst = rsp.start as usize + rsp.len as usize;
                    *row_col.get_unchecked_mut(dst) = j as u32;
                    rsp.len += 1;
                }
            }
        }

        let mut core = Self {
            m,
            max_deg: m,
            col_span,
            col_cap,
            col_row,
            col_val,
            col_max,
            col_active: vec![1u8; m],
            row_span,
            row_cap,
            row_col,
            row_active: vec![1u8; m],
            live_nnz: nnz,
            col_head: vec![NONE; m + 1],
            col_link: vec![OrderLink { prev: NONE, next: NONE }; m],
            col_bucket: vec![NONE; m],
            min_col_deg: m,
            row_head: vec![NONE; m + 1],
            row_link: vec![OrderLink { prev: NONE, next: NONE }; m],
            row_bucket: vec![NONE; m],
            min_row_deg: m,
        };

        for j in (0..m).rev() {
            let deg = core.col_span[j].len as usize;
            core.insert_col_bucket(j, deg);
        }
        for i in (0..m).rev() {
            let deg = core.row_span[i].len as usize;
            core.insert_row_bucket(i, deg);
        }

        Ok(core)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_residual(
        m: usize,
        rem: usize,
        s1_col_span: &[Span],
        s1_col_row: &[u32],
        s1_col_val: &[f64],
        s1_col_max: Vec<f64>,
        col_active: Vec<u8>,
        s1_row_span: &[Span],
        s1_row_col: &[u32],
        row_active: Vec<u8>,
    ) -> Self {
        let mut col_span = vec![Span::default(); m];
        let mut col_cap = vec![0u32; m];
        let mut total_col_cap = 0usize;
        let mut live_nnz = 0usize;
        for j in 0..m {
            if col_active[j] != 0 {
                let len = s1_col_span[j].len as usize;
                let cap = len + CORE_ARENA_SLACK;
                col_span[j] = Span {
                    start: total_col_cap as u32,
                    len: len as u32,
                };
                col_cap[j] = cap as u32;
                total_col_cap += cap;
                live_nnz += len;
            }
        }
        let col_reserve = (total_col_cap * 2).max(total_col_cap + 1024);
        let mut col_row = Vec::with_capacity(col_reserve);
        let mut col_val = Vec::with_capacity(col_reserve);
        col_row.resize(total_col_cap, 0);
        col_val.resize(total_col_cap, 0.0);

        for j in 0..m {
            if col_active[j] != 0 {
                let src_s = s1_col_span[j].start as usize;
                let len = s1_col_span[j].len as usize;
                let dst_s = col_span[j].start as usize;
                col_row[dst_s..(dst_s + len)].copy_from_slice(&s1_col_row[src_s..(src_s + len)]);
                col_val[dst_s..(dst_s + len)].copy_from_slice(&s1_col_val[src_s..(src_s + len)]);
            }
        }

        let mut row_span = vec![Span::default(); m];
        let mut row_cap = vec![0u32; m];
        let mut total_row_cap = 0usize;
        for i in 0..m {
            if row_active[i] != 0 {
                let len = s1_row_span[i].len as usize;
                let cap = len + CORE_ARENA_SLACK;
                row_span[i] = Span {
                    start: total_row_cap as u32,
                    len: len as u32,
                };
                row_cap[i] = cap as u32;
                total_row_cap += cap;
            }
        }
        let row_reserve = (total_row_cap * 2).max(total_row_cap + 1024);
        let mut row_col = Vec::with_capacity(row_reserve);
        row_col.resize(total_row_cap, 0);

        for i in 0..m {
            if row_active[i] != 0 {
                let src_s = s1_row_span[i].start as usize;
                let len = s1_row_span[i].len as usize;
                let dst_s = row_span[i].start as usize;
                row_col[dst_s..(dst_s + len)].copy_from_slice(&s1_row_col[src_s..(src_s + len)]);
            }
        }

        let max_deg = rem;
        let mut core = Self {
            m,
            max_deg,
            col_span,
            col_cap,
            col_row,
            col_val,
            col_max: s1_col_max,
            col_active,
            row_span,
            row_cap,
            row_col,
            row_active,
            live_nnz,
            col_head: vec![NONE; max_deg + 1],
            col_link: vec![OrderLink { prev: NONE, next: NONE }; m],
            col_bucket: vec![NONE; m],
            min_col_deg: max_deg,
            row_head: vec![NONE; max_deg + 1],
            row_link: vec![OrderLink { prev: NONE, next: NONE }; m],
            row_bucket: vec![NONE; m],
            min_row_deg: max_deg,
        };

        for j in (0..m).rev() {
            if core.col_active[j] != 0 {
                let deg = core.col_span[j].len as usize;
                core.insert_col_bucket(j, deg);
            }
        }
        for i in (0..m).rev() {
            if core.row_active[i] != 0 {
                let deg = core.row_span[i].len as usize;
                core.insert_row_bucket(i, deg);
            }
        }

        core
    }

    #[inline(always)]
    fn insert_col_bucket(&mut self, c: usize, deg: usize) {
        debug_assert!(deg <= self.max_deg);
        let head = self.col_head[deg];
        self.col_link[c] = OrderLink {
            prev: NONE,
            next: head,
        };
        self.col_bucket[c] = deg as u32;
        if head != NONE {
            self.col_link[head as usize].prev = c as u32;
        }
        self.col_head[deg] = c as u32;
        if deg >= 2 && deg < self.min_col_deg {
            self.min_col_deg = deg;
        }
    }

    #[inline(always)]
    fn remove_col_bucket(&mut self, c: usize) {
        let deg = self.col_bucket[c];
        if deg == NONE {
            return;
        }
        let link = self.col_link[c];
        if link.prev != NONE {
            self.col_link[link.prev as usize].next = link.next;
        } else {
            self.col_head[deg as usize] = link.next;
        }
        if link.next != NONE {
            self.col_link[link.next as usize].prev = link.prev;
        }
        self.col_link[c] = OrderLink { prev: NONE, next: NONE };
        self.col_bucket[c] = NONE;
    }

    #[inline(always)]
    fn move_col_bucket(&mut self, c: usize, new_deg: usize) {
        if self.col_bucket[c] == new_deg as u32 {
            return;
        }
        self.remove_col_bucket(c);
        self.insert_col_bucket(c, new_deg);
    }

    #[inline(always)]
    fn insert_row_bucket(&mut self, r: usize, deg: usize) {
        debug_assert!(deg <= self.max_deg);
        let head = self.row_head[deg];
        self.row_link[r] = OrderLink {
            prev: NONE,
            next: head,
        };
        self.row_bucket[r] = deg as u32;
        if head != NONE {
            self.row_link[head as usize].prev = r as u32;
        }
        self.row_head[deg] = r as u32;
        if deg >= 2 && deg < self.min_row_deg {
            self.min_row_deg = deg;
        }
    }

    #[inline(always)]
    fn remove_row_bucket(&mut self, r: usize) {
        let deg = self.row_bucket[r];
        if deg == NONE {
            return;
        }
        let link = self.row_link[r];
        if link.prev != NONE {
            self.row_link[link.prev as usize].next = link.next;
        } else {
            self.row_head[deg as usize] = link.next;
        }
        if link.next != NONE {
            self.row_link[link.next as usize].prev = link.prev;
        }
        self.row_link[r] = OrderLink { prev: NONE, next: NONE };
        self.row_bucket[r] = NONE;
    }

    #[inline(always)]
    fn move_row_bucket(&mut self, r: usize, new_deg: usize) {
        if self.row_bucket[r] == new_deg as u32 {
            return;
        }
        self.remove_row_bucket(r);
        self.insert_row_bucket(r, new_deg);
    }

    fn relocate_row(&mut self, r: usize, new_cap: usize) {
        if self.row_col.len() > 65536 && self.row_col.len() > self.live_nnz * 4 + self.m * 8 {
            self.compact_row_arena();
            if self.row_cap[r] as usize >= new_cap {
                return;
            }
        }
        let sp = self.row_span[r];
        let old_s = sp.start as usize;
        let len = sp.len as usize;
        let new_s = self.row_col.len();
        self.row_col.resize(new_s + new_cap, 0);
        self.row_col.copy_within(old_s..(old_s + len), new_s);
        self.row_span[r].start = new_s as u32;
        self.row_cap[r] = new_cap as u32;
    }

    fn compact_row_arena(&mut self) {
        let mut new_buf = Vec::with_capacity(self.live_nnz + self.m * CORE_ARENA_SLACK);
        for r in 0..self.m {
            if self.row_active[r] == 0 {
                self.row_span[r] = Span::default();
                self.row_cap[r] = 0;
                continue;
            }
            let sp = self.row_span[r];
            let len = sp.len as usize;
            let old_s = sp.start as usize;
            let new_s = new_buf.len();
            let new_cap = len + CORE_ARENA_SLACK;
            new_buf.extend_from_slice(&self.row_col[old_s..(old_s + len)]);
            new_buf.resize(new_s + new_cap, 0);
            self.row_span[r].start = new_s as u32;
            self.row_cap[r] = new_cap as u32;
        }
        self.row_col = new_buf;
    }

    fn ensure_col_cap(&mut self, c: usize, needed: usize) {
        if self.col_cap[c] as usize >= needed {
            return;
        }
        if self.col_row.len() > 65536 && self.col_row.len() > self.live_nnz * 4 + self.m * 8 {
            self.compact_col_arena();
            if self.col_cap[c] as usize >= needed {
                return;
            }
        }
        let new_cap = (needed * 2).max(needed + CORE_ARENA_SLACK);
        let new_s = self.col_row.len();
        self.col_row.resize(new_s + new_cap, 0);
        self.col_val.resize(new_s + new_cap, 0.0);
        self.col_span[c].start = new_s as u32;
        self.col_cap[c] = new_cap as u32;
    }

    fn compact_col_arena(&mut self) {
        let cap_est = self.live_nnz + self.m * CORE_ARENA_SLACK;
        let mut new_row = Vec::with_capacity(cap_est);
        let mut new_val = Vec::with_capacity(cap_est);
        for c in 0..self.m {
            if self.col_active[c] == 0 {
                self.col_span[c] = Span::default();
                self.col_cap[c] = 0;
                continue;
            }
            let sp = self.col_span[c];
            let len = sp.len as usize;
            let old_s = sp.start as usize;
            let new_s = new_row.len();
            let new_cap = len + CORE_ARENA_SLACK;
            new_row.extend_from_slice(&self.col_row[old_s..(old_s + len)]);
            new_val.extend_from_slice(&self.col_val[old_s..(old_s + len)]);
            new_row.resize(new_s + new_cap, 0);
            new_val.resize(new_s + new_cap, 0.0);
            self.col_span[c].start = new_s as u32;
            self.col_cap[c] = new_cap as u32;
        }
        self.col_row = new_row;
        self.col_val = new_val;
    }

    #[inline(always)]
    fn row_push_col_nobucket(&mut self, r: usize, c: u32) {
        let sp = self.row_span[r];
        let len = sp.len as usize;
        if len == self.row_cap[r] as usize {
            self.relocate_row(r, (len * 2).max(len + CORE_ARENA_SLACK));
        }
        let pos = self.row_span[r].start as usize + len;
        self.row_col[pos] = c;
        self.row_span[r].len = (len + 1) as u32;
    }
}

/// Raw recorded factor columns/rows in original matrix coordinates before final remapping.
struct RawFactors {
    row_perm: Vec<u32>,
    row_inv: Vec<u32>,
    col_perm: Vec<u32>,
    col_inv: Vec<u32>,
    u_diag: Vec<f64>,

    l_col_ptr: Vec<u32>,
    l_orig_row: Vec<u32>,
    l_val: Vec<f64>,

    u_row_ptr: Vec<u32>,
    u_orig_col: Vec<u32>,
    u_val: Vec<f64>,

    col_singletons: usize,
    row_singletons: usize,
    markowitz_pivots: usize,
    max_u_abs: f64,
    min_u_diag: f64,
}

/// Macro generating outer-dispatched AVX-512F+FMA and scalar `factorize_attempt` engines
/// so `find_u32` and hardware FMA inline 100% inside both Stage 1 and Stage 2!
#[allow(unused_unsafe)]
macro_rules! def_factorize_engine {
    ($fn_name:ident, $find_u32:ident $(, #[$attr:meta])*) => {
        $(#[$attr])*
        #[allow(unused_unsafe)]
        unsafe fn $fn_name(
            basis: &CleanBasis,
            u_thresh: f64,
            config: &LuConfig,
        ) -> Result<RawFactors, LuError> {
            let m = basis.m;
            let max_a_abs = basis.max_a_abs;
            let zero_pivot_tol = (config.zero_pivot_tol * max_a_abs).max(1e-300);
            let drop_tol = config.drop_tol * max_a_abs;
            let search_limit = config.markowitz_search_limit.max(1);

            let mut row_perm = vec![0u32; m];
            let mut row_inv = vec![0u32; m];
            let mut col_perm = vec![0u32; m];
            let mut col_inv = vec![0u32; m];
            let mut u_diag = vec![0.0f64; m];

            let mut l_col_ptr = Vec::with_capacity(m + 1);
            l_col_ptr.push(0u32);
            let mut l_orig_row = Vec::with_capacity(basis.row_idx.len());
            let mut l_val = Vec::with_capacity(basis.row_idx.len());

            let mut u_row_ptr = Vec::with_capacity(m + 1);
            u_row_ptr.push(0u32);
            let mut u_orig_col = Vec::with_capacity(basis.row_idx.len());
            let mut u_val = Vec::with_capacity(basis.row_idx.len());

            let mut col_singletons = 0usize;
            let mut row_singletons = 0usize;
            let mut markowitz_pivots = 0usize;
            let mut max_u_abs = 0.0f64;
            let mut min_u_diag = f64::INFINITY;

            // -----------------------------------------------------------------
            // Stage 1: Zero-bucket, zero-slack fast triangularization.
            // Fast-skip straight to ActiveCore if there are zero initial col singletons
            // (eliminates double copy on Markowitz-dominant / block-coupled matrices!).
            // -----------------------------------------------------------------
            let mut has_init_col_sing = false;
            for j in 0..m {
                let len = basis.col_ptr[j + 1] - basis.col_ptr[j];
                if len == 0 {
                    return Err(LuError::Singular { rank: 0, expected: m });
                }
                if len == 1 {
                    has_init_col_sing = true;
                }
            }

            let mut k = 0usize;
            let mut act = if !has_init_col_sing {
                ActiveCore::from_clean_direct(basis)?
            } else {
                let mut s1_col_span = vec![Span::default(); m];
                let mut s1_col_row = basis.row_idx.clone();
                let mut s1_col_val = basis.values.clone();
                let mut col_active = vec![1u8; m];
                let mut row_active = vec![1u8; m];

                let mut row_deg = vec![0u32; m];
                let mut col_sing_q: Vec<u32> = Vec::with_capacity(m);

                for j in 0..m {
                    let s = basis.col_ptr[j];
                    let e = basis.col_ptr[j + 1];
                    let len = e - s;
                    s1_col_span[j] = Span { start: s, len };
                    if len == 1 {
                        col_sing_q.push(j as u32);
                    }
                    for p in (s as usize)..(e as usize) {
                        unsafe {
                            let r = *s1_col_row.get_unchecked(p) as usize;
                            *row_deg.get_unchecked_mut(r) += 1;
                        }
                    }
                }

                let mut s1_row_span = vec![Span::default(); m];
                let mut r_acc = 0u32;
                for i in 0..m {
                    let deg = row_deg[i];
                    if deg == 0 {
                        return Err(LuError::Singular { rank: 0, expected: m });
                    }
                    s1_row_span[i] = Span { start: r_acc, len: 0 };
                    r_acc += deg;
                }
                let mut s1_row_col = vec![0u32; r_acc as usize];
                for j in 0..m {
                    let sp = s1_col_span[j];
                    let s = sp.start as usize;
                    let e = s + sp.len as usize;
                    for p in s..e {
                        unsafe {
                            let r = *s1_col_row.get_unchecked(p) as usize;
                            let rsp = s1_row_span.get_unchecked_mut(r);
                            let dst = rsp.start as usize + rsp.len as usize;
                            *s1_row_col.get_unchecked_mut(dst) = j as u32;
                            rsp.len += 1;
                        }
                    }
                }

                let mut q_head = 0usize;

                // Stage 1a: Column singletons (zero buckets, zero col_max!).
                while q_head < col_sing_q.len() && k < m {
                    let pc = col_sing_q[q_head] as usize;
                    q_head += 1;
                    if col_active[pc] == 0 {
                        continue;
                    }
                    let sp_c = s1_col_span[pc];
                    if sp_c.len == 0 {
                        return Err(LuError::Singular { rank: k, expected: m });
                    }
                    let cs = sp_c.start as usize;
                    let pr = s1_col_row[cs] as usize;
                    let piv = s1_col_val[cs];
                    let apiv = piv.abs();
                    if apiv <= zero_pivot_tol {
                        return Err(LuError::Singular { rank: k, expected: m });
                    }

                    row_perm[k] = pr as u32;
                    row_inv[pr] = k as u32;
                    col_perm[k] = pc as u32;
                    col_inv[pc] = k as u32;
                    u_diag[k] = piv;
                    if apiv > max_u_abs {
                        max_u_abs = apiv;
                    }
                    if apiv < min_u_diag {
                        min_u_diag = apiv;
                    }
                    l_col_ptr.push(l_orig_row.len() as u32);

                    row_active[pr] = 0;
                    col_active[pc] = 0;
                    s1_col_span[pc].len = 0;

                    let sp_r = s1_row_span[pr];
                    let rs = sp_r.start as usize;
                    let re = rs + sp_r.len as usize;
                    for p in rs..re {
                        let j_u32 = s1_row_col[p];
                        let j = j_u32 as usize;
                        if j == pc {
                            continue;
                        }
                        let jsp = s1_col_span[j];
                        let js = jsp.start as usize;
                        let jlen = jsp.len as usize;
                        let off = unsafe { $find_u32(&s1_col_row[js..(js + jlen)], pr as u32) }
                            .expect("Stage 1a: row missing");
                        let pos = js + off;
                        let uv = s1_col_val[pos];
                        let last = js + jlen - 1;
                        s1_col_row[pos] = s1_col_row[last];
                        s1_col_val[pos] = s1_col_val[last];
                        let new_len = jlen - 1;
                        s1_col_span[j].len = new_len as u32;

                        let auv = uv.abs();
                        if auv > max_u_abs {
                            max_u_abs = auv;
                        }
                        u_orig_col.push(j_u32);
                        u_val.push(uv);

                        if new_len == 0 {
                            return Err(LuError::Singular {
                                rank: k + 1,
                                expected: m,
                            });
                        }
                        if new_len == 1 {
                            col_sing_q.push(j_u32);
                        }
                    }
                    s1_row_span[pr].len = 0;
                    u_row_ptr.push(u_orig_col.len() as u32);
                    col_singletons += 1;
                    k += 1;
                }

                if k == m {
                    return Ok(RawFactors {
                        row_perm,
                        row_inv,
                        col_perm,
                        col_inv,
                        u_diag,
                        l_col_ptr,
                        l_orig_row,
                        l_val,
                        u_row_ptr,
                        u_orig_col,
                        u_val,
                        col_singletons,
                        row_singletons,
                        markowitz_pivots,
                        max_u_abs,
                        min_u_diag: if m == 0 { 0.0 } else { min_u_diag },
                    });
                }

                // Compute col_max ONCE for only remaining active columns.
                let mut s1_col_max = vec![0.0f64; m];
                for j in 0..m {
                    if col_active[j] != 0 {
                        let sp = s1_col_span[j];
                        let s = sp.start as usize;
                        let e = s + sp.len as usize;
                        let mut cmax = 0.0f64;
                        for p in s..e {
                            let av = unsafe { (*s1_col_val.get_unchecked(p)).abs() };
                            if av > cmax {
                                cmax = av;
                            }
                        }
                        s1_col_max[j] = cmax;
                    }
                }

                // Stage 1b: Threshold-passing row singletons (zero buckets!).
                let mut row_sing_q: Vec<u32> = Vec::with_capacity(m - k);
                for i in 0..m {
                    if row_active[i] != 0 {
                        let len = s1_row_span[i].len;
                        if len == 0 {
                            return Err(LuError::Singular { rank: k, expected: m });
                        }
                        if len == 1 {
                            row_sing_q.push(i as u32);
                        }
                    }
                }

                let mut rq_head = 0usize;
                while rq_head < row_sing_q.len() && k < m {
                    let pr = row_sing_q[rq_head] as usize;
                    rq_head += 1;
                    if row_active[pr] == 0 {
                        continue;
                    }
                    let sp_r = s1_row_span[pr];
                    if sp_r.len == 0 {
                        return Err(LuError::Singular { rank: k, expected: m });
                    }
                    let pc = s1_row_col[sp_r.start as usize] as usize;
                    if col_active[pc] == 0 {
                        return Err(LuError::Singular { rank: k, expected: m });
                    }
                    let sp_c = s1_col_span[pc];
                    let cs = sp_c.start as usize;
                    let clen = sp_c.len as usize;
                    let Some(off) = (unsafe { $find_u32(&s1_col_row[cs..(cs + clen)], pr as u32) })
                    else {
                        return Err(LuError::Singular { rank: k, expected: m });
                    };
                    let piv = s1_col_val[cs + off];
                    let apiv = piv.abs();
                    if apiv <= zero_pivot_tol || apiv < u_thresh * s1_col_max[pc] {
                        continue;
                    }

                    row_perm[k] = pr as u32;
                    row_inv[pr] = k as u32;
                    col_perm[k] = pc as u32;
                    col_inv[pc] = k as u32;
                    u_diag[k] = piv;
                    if apiv > max_u_abs {
                        max_u_abs = apiv;
                    }
                    if apiv < min_u_diag {
                        min_u_diag = apiv;
                    }
                    u_row_ptr.push(u_orig_col.len() as u32);

                    row_active[pr] = 0;
                    col_active[pc] = 0;
                    s1_row_span[pr].len = 0;

                    let inv_piv = 1.0 / piv;
                    for p in cs..(cs + clen) {
                        let i_u32 = s1_col_row[p];
                        let i = i_u32 as usize;
                        if i == pr {
                            continue;
                        }
                        let mult = s1_col_val[p] * inv_piv;
                        if mult != 0.0 {
                            l_orig_row.push(i_u32);
                            l_val.push(mult);
                        }
                        let isp = s1_row_span[i];
                        let is = isp.start as usize;
                        let ilen = isp.len as usize;
                        if let Some(roff) =
                            (unsafe { $find_u32(&s1_row_col[is..(is + ilen)], pc as u32) })
                        {
                            let rpos = is + roff;
                            let rlast = is + ilen - 1;
                            s1_row_col[rpos] = s1_row_col[rlast];
                            let new_rlen = ilen - 1;
                            s1_row_span[i].len = new_rlen as u32;
                            if new_rlen == 0 {
                                return Err(LuError::Singular {
                                    rank: k + 1,
                                    expected: m,
                                });
                            }
                            if new_rlen == 1 {
                                row_sing_q.push(i_u32);
                            }
                        }
                    }
                    s1_col_span[pc].len = 0;
                    l_col_ptr.push(l_orig_row.len() as u32);
                    row_singletons += 1;
                    k += 1;
                }

                if k == m {
                    return Ok(RawFactors {
                        row_perm,
                        row_inv,
                        col_perm,
                        col_inv,
                        u_diag,
                        l_col_ptr,
                        l_orig_row,
                        l_val,
                        u_row_ptr,
                        u_orig_col,
                        u_val,
                        col_singletons,
                        row_singletons,
                        markowitz_pivots,
                        max_u_abs,
                        min_u_diag: if m == 0 { 0.0 } else { min_u_diag },
                    });
                }

                ActiveCore::build_from_residual(
                    m,
                    m - k,
                    &s1_col_span,
                    &s1_col_row,
                    &s1_col_val,
                    s1_col_max,
                    col_active,
                    &s1_row_span,
                    &s1_row_col,
                    row_active,
                )
            };

            let mut work = vec![0.0f64; m];
            let mut mark = vec![0u32; m];
            let mut stamp = 0u32;
            let mut piv_col_rows: Vec<u32> = Vec::with_capacity(64);
            let mut piv_col_mults: Vec<f64> = Vec::with_capacity(64);
            let mut piv_row_cols: Vec<u32> = Vec::with_capacity(64);
            let mut col_rows_buf: Vec<u32> = vec![0u32; m];

            while k < m {
                if act.col_head[0] != NONE || act.row_head[0] != NONE {
                    return Err(LuError::Singular { rank: k, expected: m });
                }

                // 1. Pick pivot: col singleton -> row singleton -> Zlatev Markowitz search.
                let mut picked: Option<(usize, usize, f64, bool, bool)> = None;

                // Col singleton.
                let mut c_cur = act.col_head[1];
                while c_cur != NONE {
                    let c = c_cur as usize;
                    let cs = act.col_span[c].start as usize;
                    let r = act.col_row[cs] as usize;
                    let v = act.col_val[cs];
                    if v.abs() > zero_pivot_tol {
                        picked = Some((r, c, v, true, false));
                        break;
                    }
                    c_cur = act.col_link[c].next;
                }

                // Row singleton.
                if picked.is_none() {
                    let mut r_cur = act.row_head[1];
                    let mut checked = 0usize;
                    while r_cur != NONE && checked < 8 {
                        let r = r_cur as usize;
                        let c = act.row_col[act.row_span[r].start as usize] as usize;
                        let csp = act.col_span[c];
                        let cs = csp.start as usize;
                        let clen = csp.len as usize;
                        if let Some(off) =
                            (unsafe { $find_u32(&act.col_row[cs..(cs + clen)], r as u32) })
                        {
                            let v = act.col_val[cs + off];
                            let av = v.abs();
                            if av > zero_pivot_tol && av >= u_thresh * act.col_max[c] {
                                picked = Some((r, c, v, false, true));
                                break;
                            }
                        }
                        r_cur = act.row_link[r].next;
                        checked += 1;
                    }
                }

                // Markowitz search with min_deg tracking and inlined find_u32.
                if picked.is_none() {
                    let rem = m - k;
                    let max_d = rem.min(act.max_deg);
                    while act.min_col_deg <= max_d && act.col_head[act.min_col_deg] == NONE {
                        act.min_col_deg += 1;
                    }
                    while act.min_row_deg <= max_d && act.row_head[act.min_row_deg] == NONE {
                        act.min_row_deg += 1;
                    }
                    let start_d = act.min_col_deg.min(act.min_row_deg).max(2);

                    let mut best_cost = usize::MAX;
                    let mut best_ratio = 0.0f64;
                    let mut best: Option<(usize, usize, f64)> = None;
                    let mut searched = 0usize;

                    'deg_loop: for d in start_d..=max_d {
                        let dm1 = d - 1;
                        if best.is_some() && dm1 * dm1 >= best_cost {
                            break;
                        }

                        // Columns of degree d.
                        let mut c_cur = act.col_head[d];
                        while c_cur != NONE {
                            let c = c_cur as usize;
                            let cmax = act.col_max[c];
                            if cmax > zero_pivot_tol {
                                let thresh = (u_thresh * cmax).max(zero_pivot_tol);
                                let sp = act.col_span[c];
                                let cs = sp.start as usize;
                                let ce = cs + sp.len as usize;
                                for p in cs..ce {
                                    let v = unsafe { *act.col_val.get_unchecked(p) };
                                    let av = v.abs();
                                    if av >= thresh {
                                        let r = unsafe { *act.col_row.get_unchecked(p) as usize };
                                        let rlen =
                                            unsafe { act.row_span.get_unchecked(r).len as usize };
                                        let cost = dm1 * rlen.saturating_sub(1);
                                        if cost < best_cost {
                                            best_cost = cost;
                                            best_ratio = av / cmax;
                                            best = Some((r, c, v));
                                        } else if cost == best_cost {
                                            let ratio = av / cmax;
                                            if ratio > best_ratio {
                                                best_ratio = ratio;
                                                best = Some((r, c, v));
                                            }
                                        }
                                    }
                                }
                                if best.is_some() {
                                    searched += 1;
                                    if searched >= search_limit || best_cost <= dm1 * dm1 {
                                        break 'deg_loop;
                                    }
                                }
                            }
                            c_cur = act.col_link[c].next;
                        }

                        if best.is_some() && best_cost <= dm1 * dm1 {
                            break 'deg_loop;
                        }

                        // Rows of degree d.
                        let mut r_cur = act.row_head[d];
                        while r_cur != NONE {
                            let r = r_cur as usize;
                            let sp = act.row_span[r];
                            let rs = sp.start as usize;
                            let re = rs + sp.len as usize;
                            for p in rs..re {
                                let c = unsafe { *act.row_col.get_unchecked(p) as usize };
                                let clen = unsafe { act.col_span.get_unchecked(c).len as usize };
                                let cost = dm1 * clen.saturating_sub(1);
                                if cost > best_cost || (cost == best_cost && best_ratio >= 0.999) {
                                    continue;
                                }
                                let cmax = act.col_max[c];
                                if cmax <= zero_pivot_tol {
                                    continue;
                                }
                                let csp = act.col_span[c];
                                let cs = csp.start as usize;
                                if let Some(off) = (unsafe {
                                    $find_u32(&act.col_row[cs..(cs + clen)], r as u32)
                                }) {
                                    let v = unsafe { *act.col_val.get_unchecked(cs + off) };
                                    let av = v.abs();
                                    let thresh = (u_thresh * cmax).max(zero_pivot_tol);
                                    if av >= thresh {
                                        let ratio = av / cmax;
                                        if cost < best_cost
                                            || (cost == best_cost && ratio > best_ratio)
                                        {
                                            best_cost = cost;
                                            best_ratio = ratio;
                                            best = Some((r, c, v));
                                        }
                                    }
                                }
                            }
                            if best.is_some() {
                                searched += 1;
                                if searched >= search_limit || best_cost <= dm1 * dm1 {
                                    break 'deg_loop;
                                }
                            }
                            r_cur = act.row_link[r].next;
                        }
                    }

                    if best.is_none() {
                        'fallback: for c in 0..act.m {
                            if act.col_active[c] == 0 || act.col_span[c].len == 0 {
                                continue;
                            }
                            let cmax = act.col_max[c];
                            if cmax <= zero_pivot_tol {
                                continue;
                            }
                            let sp = act.col_span[c];
                            let cs = sp.start as usize;
                            let ce = cs + sp.len as usize;
                            for p in cs..ce {
                                let v = act.col_val[p];
                                if v.abs() >= cmax * 0.999999999 {
                                    best = Some((act.col_row[p] as usize, c, v));
                                    break 'fallback;
                                }
                            }
                        }
                    }

                    if let Some((r, c, v)) = best {
                        picked = Some((r, c, v, false, false));
                    }
                }

                let Some((pr, pc, piv, is_col_sing, is_row_sing)) = picked else {
                    return Err(LuError::Singular { rank: k, expected: m });
                };

                if is_col_sing {
                    col_singletons += 1;
                } else if is_row_sing {
                    row_singletons += 1;
                } else {
                    markowitz_pivots += 1;
                }

                row_perm[k] = pr as u32;
                row_inv[pr] = k as u32;
                col_perm[k] = pc as u32;
                col_inv[pc] = k as u32;
                u_diag[k] = piv;
                let apiv = piv.abs();
                if apiv > max_u_abs {
                    max_u_abs = apiv;
                }
                if apiv < min_u_diag {
                    min_u_diag = apiv;
                }

                act.remove_row_bucket(pr);
                act.remove_col_bucket(pc);
                act.row_active[pr] = 0;
                act.col_active[pc] = 0;

                // Extract pivot column multipliers and remove pc from active rows.
                // Also unlink each active row i from its bucket ONCE (deferred bucket update!).
                piv_col_rows.clear();
                piv_col_mults.clear();
                let sp_c = act.col_span[pc];
                let cs = sp_c.start as usize;
                let pc_len = sp_c.len as usize;
                let inv_piv = 1.0 / piv;
                for p in cs..(cs + pc_len) {
                    let i_u32 = act.col_row[p];
                    let iu = i_u32 as usize;
                    if iu == pr {
                        continue;
                    }
                    let mult = act.col_val[p] * inv_piv;
                    if mult != 0.0 {
                        piv_col_rows.push(i_u32);
                        piv_col_mults.push(mult);
                        l_orig_row.push(i_u32);
                        l_val.push(mult);
                    }
                    // Remove pc from row iu (nobucket; we unlink row iu ONCE right here!).
                    act.remove_row_bucket(iu);
                    let rsp = act.row_span[iu];
                    let rs = rsp.start as usize;
                    let rlen = rsp.len as usize;
                    if let Some(off) =
                        (unsafe { $find_u32(&act.row_col[rs..(rs + rlen)], pc as u32) })
                    {
                        act.row_col[rs + off] = act.row_col[rs + rlen - 1];
                        act.row_span[iu].len = (rlen - 1) as u32;
                    }
                    if mult == 0.0 && act.row_active[iu] != 0 {
                        let new_len = act.row_span[iu].len as usize;
                        act.insert_row_bucket(iu, new_len);
                    }
                }
                act.col_span[pc].len = 0;
                act.live_nnz -= pc_len;
                l_col_ptr.push(l_orig_row.len() as u32);

                // Extract pivot row active columns j != pc.
                piv_row_cols.clear();
                let sp_r = act.row_span[pr];
                let rs = sp_r.start as usize;
                let pr_len = sp_r.len as usize;
                for p in rs..(rs + pr_len) {
                    let j_u32 = act.row_col[p];
                    if j_u32 as usize != pc {
                        piv_row_cols.push(j_u32);
                    }
                }
                act.row_span[pr].len = 0;

                if piv_col_rows.is_empty() {
                    for &j_u32 in &piv_row_cols {
                        let j = j_u32 as usize;
                        let sp = act.col_span[j];
                        let s = sp.start as usize;
                        let len = sp.len as usize;
                        let off = unsafe { $find_u32(&act.col_row[s..(s + len)], pr as u32) }
                            .expect("col_remove_row: structure out of sync");
                        let p = s + off;
                        let uv = act.col_val[p];
                        let last = s + len - 1;
                        act.col_row[p] = act.col_row[last];
                        act.col_val[p] = act.col_val[last];
                        let new_len = len - 1;
                        act.col_span[j].len = new_len as u32;
                        act.live_nnz -= 1;
                        if uv.abs() >= act.col_max[j] {
                            let mut cmax = 0.0f64;
                            for q in s..(s + new_len) {
                                let av = unsafe { (*act.col_val.get_unchecked(q)).abs() };
                                if av > cmax {
                                    cmax = av;
                                }
                            }
                            act.col_max[j] = cmax;
                        }
                        let auv = uv.abs();
                        if auv > max_u_abs {
                            max_u_abs = auv;
                        }
                        u_orig_col.push(j_u32);
                        u_val.push(uv);
                        act.move_col_bucket(j, new_len);
                    }
                } else {
                    let w_ptr = work.as_mut_ptr();
                    let m_ptr = mark.as_mut_ptr();
                    let buf_ptr = col_rows_buf.as_mut_ptr();
                    let p_rows = piv_col_rows.as_ptr();
                    let p_mults = piv_col_mults.as_ptr();
                    let p_len = piv_col_rows.len();

                    for &j_u32 in &piv_row_cols {
                        let j = j_u32 as usize;
                        act.remove_col_bucket(j);

                        if stamp == u32::MAX {
                            mark.fill(0);
                            stamp = 1;
                        } else {
                            stamp += 1;
                        }
                        let mut buf_len = 0usize;

                        let jsp = act.col_span[j];
                        let js = jsp.start as usize;
                        let old_j_len = jsp.len as usize;
                        let mut uv = 0.0f64;
                        unsafe {
                            let cr = act.col_row.as_ptr().add(js);
                            let cv = act.col_val.as_ptr().add(js);
                            for off in 0..old_j_len {
                                let i_u32 = *cr.add(off);
                                let v = *cv.add(off);
                                if i_u32 as usize == pr {
                                    uv = v;
                                } else {
                                    let iu = i_u32 as usize;
                                    *w_ptr.add(iu) = v;
                                    *m_ptr.add(iu) = stamp;
                                    *buf_ptr.add(buf_len) = i_u32;
                                    buf_len += 1;
                                }
                            }
                        }
                        let orig_len = buf_len;

                        let auv = uv.abs();
                        if auv > max_u_abs {
                            max_u_abs = auv;
                        }
                        u_orig_col.push(j_u32);
                        u_val.push(uv);

                        // Rank-1 update: col[j] -= uv * mult.
                        let neg_uv = -uv;
                        unsafe {
                            for t in 0..p_len {
                                let i_u32 = *p_rows.add(t);
                                let iu = i_u32 as usize;
                                let mult = *p_mults.add(t);
                                if *m_ptr.add(iu) == stamp {
                                    *w_ptr.add(iu) = neg_uv.mul_add(mult, *w_ptr.add(iu));
                                } else {
                                    *w_ptr.add(iu) = neg_uv * mult;
                                    *m_ptr.add(iu) = stamp;
                                    *buf_ptr.add(buf_len) = i_u32;
                                    buf_len += 1;
                                }
                            }
                        }

                        let max_possible = buf_len;
                        act.ensure_col_cap(j, max_possible);
                        let dst_s = act.col_span[j].start as usize;
                        let mut write_pos = 0usize;
                        let mut new_cmax = 0.0f64;

                        // Existing entries (0..orig_len).
                        for idx in 0..orig_len {
                            let i_u32 = unsafe { *buf_ptr.add(idx) };
                            let iu = i_u32 as usize;
                            let v = unsafe {
                                let p = w_ptr.add(iu);
                                let val = *p;
                                *p = 0.0;
                                val
                            };
                            let av = v.abs();
                            if av > drop_tol {
                                unsafe {
                                    *act.col_row.get_unchecked_mut(dst_s + write_pos) = i_u32;
                                    *act.col_val.get_unchecked_mut(dst_s + write_pos) = v;
                                }
                                write_pos += 1;
                                if av > new_cmax {
                                    new_cmax = av;
                                }
                            } else {
                                // Cancelled entry: remove j from row iu.
                                let rsp = act.row_span[iu];
                                let rs = rsp.start as usize;
                                let rlen = rsp.len as usize;
                                if let Some(off) = (unsafe {
                                    $find_u32(&act.row_col[rs..(rs + rlen)], j_u32)
                                }) {
                                    act.row_col[rs + off] = act.row_col[rs + rlen - 1];
                                    let new_rlen = rlen - 1;
                                    act.row_span[iu].len = new_rlen as u32;
                                    if act.row_bucket[iu] != NONE && act.row_active[iu] != 0 {
                                        act.move_row_bucket(iu, new_rlen);
                                    }
                                }
                            }
                        }

                        // New fill-in entries (orig_len..max_possible): push nobucket!
                        for idx in orig_len..max_possible {
                            let i_u32 = unsafe { *buf_ptr.add(idx) };
                            let iu = i_u32 as usize;
                            let v = unsafe {
                                let p = w_ptr.add(iu);
                                let val = *p;
                                *p = 0.0;
                                val
                            };
                            let av = v.abs();
                            if av > drop_tol {
                                unsafe {
                                    *act.col_row.get_unchecked_mut(dst_s + write_pos) = i_u32;
                                    *act.col_val.get_unchecked_mut(dst_s + write_pos) = v;
                                }
                                write_pos += 1;
                                if av > new_cmax {
                                    new_cmax = av;
                                }
                                act.row_push_col_nobucket(iu, j_u32);
                            }
                        }

                        act.live_nnz = act.live_nnz + write_pos - old_j_len;
                        act.col_span[j].len = write_pos as u32;
                        act.col_max[j] = new_cmax;
                        act.insert_col_bucket(j, write_pos);
                    }

                    // Re-insert each row in piv_col_rows into its final bucket ONCE!
                    for &i_u32 in &piv_col_rows {
                        let iu = i_u32 as usize;
                        if act.row_active[iu] != 0 {
                            let deg = act.row_span[iu].len as usize;
                            act.insert_row_bucket(iu, deg);
                        }
                    }
                }
                u_row_ptr.push(u_orig_col.len() as u32);
                k += 1;
            }

            Ok(RawFactors {
                row_perm,
                row_inv,
                col_perm,
                col_inv,
                u_diag,
                l_col_ptr,
                l_orig_row,
                l_val,
                u_row_ptr,
                u_orig_col,
                u_val,
                col_singletons,
                row_singletons,
                markowitz_pivots,
                max_u_abs,
                min_u_diag: if m == 0 { 0.0 } else { min_u_diag },
            })
        }
    };
}

def_factorize_engine!(factorize_attempt_scalar, find_u32_scalar);

#[cfg(target_arch = "x86_64")]
def_factorize_engine!(
    factorize_attempt_avx512,
    find_u32_slice_avx512,
    #[target_feature(enable = "avx512f", enable = "fma")]
);

fn factorize_attempt(
    basis: &CleanBasis,
    u_thresh: f64,
    config: &LuConfig,
) -> Result<RawFactors, LuError> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512() {
        return unsafe { factorize_attempt_avx512(basis, u_thresh, config) };
    }
    unsafe { factorize_attempt_scalar(basis, u_thresh, config) }
}

fn assemble_factor(
    mut raw: RawFactors,
    input_nnz: usize,
    max_a_abs: f64,
    threshold_used: f64,
    config: LuConfig,
) -> LuFactor {
    let m = raw.row_perm.len();
    let l_nnz = raw.l_orig_row.len();
    let u_nnz = raw.u_orig_col.len();

    // 1. Build static L (zero-copy in-place remap + fast skip when l_nnz == 0!).
    let l = if l_nnz == 0 {
        StaticFactor {
            col_ptr: raw.l_col_ptr,
            csc_row: Vec::new(),
            csc_val: Vec::new(),
            row_ptr: vec![0u32; m + 1],
            csr_col: Vec::new(),
            csr_val: Vec::new(),
            nonempty_cols: Vec::new(),
            nonempty_col_ptr: vec![0u32],
            nonempty_rows: Vec::new(),
            nonempty_row_ptr: vec![0u32],
        }
    } else {
        let mut l_row_counts = vec![0u32; m];
        for r in &mut raw.l_orig_row {
            let pr = unsafe { *raw.row_inv.get_unchecked(*r as usize) };
            *r = pr;
            unsafe {
                *l_row_counts.get_unchecked_mut(pr as usize) += 1;
            }
        }
        let l_csc_row = raw.l_orig_row;

        let mut l_row_ptr = vec![0u32; m + 1];
        let mut acc = 0u32;
        for i in 0..m {
            let c = l_row_counts[i];
            l_row_counts[i] = acc; // Reuse l_row_counts as write cursor!
            acc += c;
            l_row_ptr[i + 1] = acc;
        }
        let mut l_csr_col = vec![0u32; l_nnz];
        let mut l_csr_val = vec![0.0f64; l_nnz];
        for k in 0..m {
            let s = raw.l_col_ptr[k] as usize;
            let e = raw.l_col_ptr[k + 1] as usize;
            for p in s..e {
                unsafe {
                    let r = *l_csc_row.get_unchecked(p) as usize;
                    let dst = *l_row_counts.get_unchecked(r) as usize;
                    *l_csr_col.get_unchecked_mut(dst) = k as u32;
                    *l_csr_val.get_unchecked_mut(dst) = *raw.l_val.get_unchecked(p);
                    *l_row_counts.get_unchecked_mut(r) = (dst + 1) as u32;
                }
            }
        }

        let mut nonempty_cols = Vec::with_capacity(m.min(l_nnz));
        let mut nonempty_col_ptr = Vec::with_capacity(m.min(l_nnz) + 1);
        nonempty_col_ptr.push(0u32);
        for k in 0..m {
            let s = raw.l_col_ptr[k];
            let e = raw.l_col_ptr[k + 1];
            if s < e {
                nonempty_cols.push(k as u32);
                nonempty_col_ptr.push(e);
            }
        }

        let mut nonempty_rows = Vec::with_capacity(m.min(l_nnz));
        let mut nonempty_row_ptr = Vec::with_capacity(m.min(l_nnz) + 1);
        nonempty_row_ptr.push(0u32);
        for i in 0..m {
            let s = l_row_ptr[i];
            let e = l_row_ptr[i + 1];
            if s < e {
                nonempty_rows.push(i as u32);
                nonempty_row_ptr.push(e);
            }
        }

        StaticFactor {
            col_ptr: raw.l_col_ptr,
            csc_row: l_csc_row,
            csc_val: raw.l_val,
            row_ptr: l_row_ptr,
            csr_col: l_csr_col,
            csr_val: l_csr_val,
            nonempty_cols,
            nonempty_col_ptr,
            nonempty_rows,
            nonempty_row_ptr,
        }
    };

    // 2. Build zero-slack dynamic U (zero-copy reuse of raw.u_orig_col & raw.u_val!).
    let tail_extra = (u_nnz / 2).max(m * 2).max(512);
    let mut u_col_counts = vec![0u32; m];
    for c in &mut raw.u_orig_col {
        let pc = unsafe { *raw.col_inv.get_unchecked(*c as usize) };
        *c = pc;
        unsafe {
            *u_col_counts.get_unchecked_mut(pc as usize) += 1;
        }
    }
    let mut u_row_col = raw.u_orig_col;
    let mut u_row_val = raw.u_val;
    u_row_col.reserve(tail_extra);
    u_row_val.reserve(tail_extra);

    let mut u_row_span = vec![Span::default(); m];
    let mut u_row_cap = vec![0u32; m];
    for k in 0..m {
        let s = raw.u_row_ptr[k];
        let e = raw.u_row_ptr[k + 1];
        let len = e - s;
        u_row_span[k] = Span { start: s, len };
        u_row_cap[k] = len;
    }

    let mut u_col_span = vec![Span::default(); m];
    let mut u_col_cap = vec![0u32; m];
    let mut c_acc = 0u32;
    for j in 0..m {
        let len = u_col_counts[j];
        u_col_span[j] = Span { start: c_acc, len: 0 };
        u_col_cap[j] = len;
        c_acc += len;
    }
    let mut u_col_row = Vec::with_capacity(u_nnz + tail_extra);
    let mut u_col_val = Vec::with_capacity(u_nnz + tail_extra);
    u_col_row.resize(u_nnz, 0);
    u_col_val.resize(u_nnz, 0.0);

    for k in 0..m {
        let sp = u_row_span[k];
        let rs = sp.start as usize;
        let re = rs + sp.len as usize;
        for p in rs..re {
            unsafe {
                let j = *u_row_col.get_unchecked(p) as usize;
                let csp = u_col_span.get_unchecked_mut(j);
                let dst = csp.start as usize + csp.len as usize;
                *u_col_row.get_unchecked_mut(dst) = k as u32;
                *u_col_val.get_unchecked_mut(dst) = *u_row_val.get_unchecked(p);
                csp.len += 1;
            }
        }
    }

    let mut inv_diag = Vec::with_capacity(m);
    let mut use_inv_diag = true;
    for &d in &raw.u_diag {
        let ad = d.abs();
        if ad > 1e-200 && ad < 1e200 {
            inv_diag.push(1.0 / d);
        } else {
            use_inv_diag = false;
            inv_diag.push(0.0);
        }
    }

    let mut order_link = Vec::with_capacity(m);
    for k in 0..m {
        let prev = if k == 0 { NONE } else { (k - 1) as u32 };
        let next = if k + 1 == m { NONE } else { (k + 1) as u32 };
        order_link.push(OrderLink { prev, next });
    }
    let order_head = if m == 0 { NONE } else { 0 };
    let order_tail = if m == 0 { NONE } else { (m - 1) as u32 };

    let u = DynamicU {
        diag: raw.u_diag,
        inv_diag,
        use_inv_diag,
        order_link,
        order_head,
        order_tail,
        is_identity_order: true,
        col_span: u_col_span,
        col_cap: u_col_cap,
        col_row: u_col_row,
        col_val: u_col_val,
        row_span: u_row_span,
        row_cap: u_row_cap,
        row_col: u_row_col,
        row_val: u_row_val,
        nnz: u_nnz,
    };

    let growth_factor = if max_a_abs > 0.0 {
        raw.max_u_abs / max_a_abs
    } else {
        0.0
    };

    let stats = LuStats {
        m,
        input_nnz,
        l_nnz,
        u_nnz,
        col_singletons: raw.col_singletons,
        row_singletons: raw.row_singletons,
        markowitz_pivots: raw.markowitz_pivots,
        threshold_used,
        max_a_abs,
        initial_max_u_abs: raw.max_u_abs,
        max_u_abs: raw.max_u_abs,
        min_u_diag: raw.min_u_diag,
        growth_factor,
        ft_updates: 0,
        pfi_updates: 0,
        ft_eta_nnz: 0,
        pfi_eta_nnz: 0,
    };

    let ft_cap_updates = config.max_updates.max(16);
    let ft_cap_nnz = (u_nnz / 2).max(m * 2).min(131_072);

    LuFactor {
        m,
        config,
        stats,
        needs_refactor: false,
        row_perm: raw.row_perm,
        row_inv: raw.row_inv,
        col_perm: raw.col_perm,
        col_inv: raw.col_inv,
        l,
        u,
        ft_etas: FtEtaPool::with_capacity(ft_cap_updates, ft_cap_nnz),
        pfi_etas: PfiEtaPool::new(),
    }
}

fn factorize_clean(basis: CleanBasis, config: &LuConfig) -> Result<LuFactor, LuError> {
    let m = basis.m;
    let input_nnz = basis.row_idx.len();

    if m == 0 {
        return Ok(LuFactor {
            m: 0,
            config: config.clone(),
            stats: LuStats::default(),
            needs_refactor: false,
            row_perm: Vec::new(),
            row_inv: Vec::new(),
            col_perm: Vec::new(),
            col_inv: Vec::new(),
            l: StaticFactor {
                col_ptr: vec![0],
                row_ptr: vec![0],
                nonempty_col_ptr: vec![0],
                nonempty_row_ptr: vec![0],
                ..Default::default()
            },
            u: DynamicU {
                order_head: NONE,
                order_tail: NONE,
                is_identity_order: true,
                use_inv_diag: true,
                ..Default::default()
            },
            ft_etas: FtEtaPool::with_capacity(0, 0),
            pfi_etas: PfiEtaPool::new(),
        });
    }

    if basis.max_a_abs == 0.0 {
        return Err(LuError::Singular {
            rank: 0,
            expected: m,
        });
    }

    let u0 = config.pivot_threshold.clamp(1e-6, 1.0);
    let mut best_attempt: Option<(RawFactors, f64, f64)> = None;
    let mut last_err: Option<LuError> = None;

    match factorize_attempt(&basis, u0, config) {
        Ok(raw) => {
            let growth = raw.max_u_abs / basis.max_a_abs;
            best_attempt = Some((raw, u0, growth));
        }
        Err(e) => {
            last_err = Some(e);
        }
    }

    if config.adaptive_threshold {
        let should_retry_05 = match &best_attempt {
            Some((_, u, g)) => *u < 0.5 && *g > config.adaptive_growth_trigger,
            None => matches!(last_err, Some(LuError::Singular { rank, .. }) if rank > 0) && u0 < 0.5,
        };
        if should_retry_05 {
            if let Ok(raw) = factorize_attempt(&basis, 0.5, config) {
                let growth = raw.max_u_abs / basis.max_a_abs;
                let replace = match &best_attempt {
                    None => true,
                    Some((_, _, best_g)) => growth < *best_g,
                };
                if replace {
                    best_attempt = Some((raw, 0.5, growth));
                }
            }
        }

        let should_retry_10 = match &best_attempt {
            Some((_, u, g)) => *u < 1.0 && *g > config.adaptive_growth_trigger * 10.0,
            None => matches!(last_err, Some(LuError::Singular { rank, .. }) if rank > 0) && u0 < 1.0,
        };
        if should_retry_10 {
            if let Ok(raw) = factorize_attempt(&basis, 1.0, config) {
                let growth = raw.max_u_abs / basis.max_a_abs;
                let replace = match &best_attempt {
                    None => true,
                    Some((_, _, best_g)) => growth < *best_g,
                };
                if replace {
                    best_attempt = Some((raw, 1.0, growth));
                }
            }
        }
    }

    match best_attempt {
        Some((raw, u_used, _)) => Ok(assemble_factor(
            raw,
            input_nnz,
            basis.max_a_abs,
            u_used,
            config.clone(),
        )),
        None => Err(last_err.unwrap_or(LuError::Singular {
            rank: 0,
            expected: m,
        })),
    }
}

impl LuFactor {
    /// Factorize a square `m x m` matrix given in CSC format.
    pub fn factorize(mat: &CscView<'_>, config: &LuConfig) -> Result<Self, LuError> {
        let basis = CleanBasis::from_csc(mat)?;
        factorize_clean(basis, config)
    }

    /// Factorize an `m x m` simplex basis selected from an `m x n` constraint matrix `a`
    /// plus logical/slack unit columns.
    pub fn factorize_basis(
        m: usize,
        a: &CscView<'_>,
        basis_cols: &[BasisCol],
        config: &LuConfig,
    ) -> Result<Self, LuError> {
        let basis = CleanBasis::from_basis(m, a, basis_cols)?;
        factorize_clean(basis, config)
    }

    /// Refactorize in place from a square `m x m` CSC view, keeping the current `LuConfig`.
    pub fn refactorize(&mut self, mat: &CscView<'_>) -> Result<(), LuError> {
        let fresh = Self::factorize(mat, &self.config)?;
        *self = fresh;
        Ok(())
    }

    /// Refactorize in place from a constraint matrix `a` and basis column list.
    pub fn refactorize_basis(
        &mut self,
        m: usize,
        a: &CscView<'_>,
        basis_cols: &[BasisCol],
    ) -> Result<(), LuError> {
        let fresh = Self::factorize_basis(m, a, basis_cols, &self.config)?;
        *self = fresh;
        Ok(())
    }
}
