//! Roofline-optimized basis column replacement updates:
//! - Forrest-Tomlin (1972) with O(1) doubly-linked `order_link` move-to-tail (replaces O(m) shift!)
//! - Zero-copy `v` buffer swap between `work` and `ft_v_*`
//! - AVX-512 `find_u32` (16 u32s/iter) for CSR/CSC removal
//! - Single-pass AVX-512F spike dot product + `w_max`
//! - Product Form of the Inverse (PFI) column-eta fallback.

use crate::simd_kernels::{dense_dot_and_max_abs, dense_max_abs, find_u32};
use crate::solve::SolveMode;
use crate::{DynamicU, LuError, LuFactor, LuWorkspace, NONE, UpdateInfo, UpdateMethod};

const U_GROW_SLACK: usize = 4;

impl DynamicU {
    #[inline(always)]
    fn row_remove_col(&mut self, r: usize, c: u32) {
        let sp = self.row_span[r];
        let s = sp.start as usize;
        let len = sp.len as usize;
        if let Some(off) = find_u32(&self.row_col[s..(s + len)], c) {
            let p = s + off;
            let last = s + len - 1;
            self.row_col[p] = self.row_col[last];
            self.row_val[p] = self.row_val[last];
            self.row_span[r].len = (len - 1) as u32;
            return;
        }
        debug_assert!(false, "DynamicU::row_remove_col: entry missing");
    }

    #[inline(always)]
    fn col_remove_row(&mut self, c: usize, r: u32) {
        let sp = self.col_span[c];
        let s = sp.start as usize;
        let len = sp.len as usize;
        if let Some(off) = find_u32(&self.col_row[s..(s + len)], r) {
            let p = s + off;
            let last = s + len - 1;
            self.col_row[p] = self.col_row[last];
            self.col_val[p] = self.col_val[last];
            self.col_span[c].len = (len - 1) as u32;
            return;
        }
        debug_assert!(false, "DynamicU::col_remove_row: entry missing");
    }

    #[inline(always)]
    fn row_push(&mut self, r: usize, c: u32, val: f64, m: usize) {
        let sp = self.row_span[r];
        let len = sp.len as usize;
        if len == self.row_cap[r] as usize {
            let new_cap = (len * 2).max(len + U_GROW_SLACK);
            if self.row_col.len() > 65536 && self.row_col.len() > self.nnz * 4 + m * 8 {
                self.compact_row_arena(m);
            }
            if (self.row_cap[r] as usize) < new_cap {
                let old_s = self.row_span[r].start as usize;
                let cur_len = self.row_span[r].len as usize;
                let new_s = self.row_col.len();
                self.row_col.resize(new_s + new_cap, 0);
                self.row_val.resize(new_s + new_cap, 0.0);
                if cur_len > 0 {
                    self.row_col.copy_within(old_s..(old_s + cur_len), new_s);
                    self.row_val.copy_within(old_s..(old_s + cur_len), new_s);
                }
                self.row_span[r].start = new_s as u32;
                self.row_cap[r] = new_cap as u32;
            }
        }
        let pos = self.row_span[r].start as usize + self.row_span[r].len as usize;
        self.row_col[pos] = c;
        self.row_val[pos] = val;
        self.row_span[r].len += 1;
    }

    fn ensure_col_cap(&mut self, c: usize, needed: usize, m: usize) {
        if (self.col_cap[c] as usize) >= needed {
            return;
        }
        if self.col_row.len() > 65536 && self.col_row.len() > self.nnz * 4 + m * 8 {
            self.compact_col_arena(m);
            if (self.col_cap[c] as usize) >= needed {
                return;
            }
        }
        let new_cap = (needed * 2).max(needed + U_GROW_SLACK);
        let new_s = self.col_row.len();
        self.col_row.resize(new_s + new_cap, 0);
        self.col_val.resize(new_s + new_cap, 0.0);
        self.col_span[c].start = new_s as u32;
        self.col_cap[c] = new_cap as u32;
    }

    fn compact_row_arena(&mut self, m: usize) {
        let cap_est = self.nnz + m * 2;
        let mut new_col = Vec::with_capacity(cap_est);
        let mut new_val = Vec::with_capacity(cap_est);
        for r in 0..m {
            let sp = self.row_span[r];
            let len = sp.len as usize;
            let old_s = sp.start as usize;
            let new_s = new_col.len();
            let new_cap = len + 2;
            new_col.extend_from_slice(&self.row_col[old_s..(old_s + len)]);
            new_val.extend_from_slice(&self.row_val[old_s..(old_s + len)]);
            new_col.resize(new_s + new_cap, 0);
            new_val.resize(new_s + new_cap, 0.0);
            self.row_span[r].start = new_s as u32;
            self.row_cap[r] = new_cap as u32;
        }
        self.row_col = new_col;
        self.row_val = new_val;
    }

    fn compact_col_arena(&mut self, m: usize) {
        let cap_est = self.nnz + m * 2;
        let mut new_row = Vec::with_capacity(cap_est);
        let mut new_val = Vec::with_capacity(cap_est);
        for c in 0..m {
            let sp = self.col_span[c];
            let len = sp.len as usize;
            let old_s = sp.start as usize;
            let new_s = new_row.len();
            let new_cap = len + 2;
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

    /// Move storage node `s` to the tail of the doubly-linked logical order in O(1)!
    #[inline(always)]
    fn move_to_tail(&mut self, s: usize) {
        let s_u32 = s as u32;
        if self.order_tail == s_u32 {
            return;
        }
        let link = self.order_link[s];
        // Unlink s from current position.
        if link.prev != NONE {
            self.order_link[link.prev as usize].next = link.next;
        } else {
            self.order_head = link.next;
        }
        if link.next != NONE {
            self.order_link[link.next as usize].prev = link.prev;
        }
        // Append s after old tail.
        let old_tail = self.order_tail;
        self.order_link[old_tail as usize].next = s_u32;
        self.order_link[s].prev = old_tail;
        self.order_link[s].next = NONE;
        self.order_tail = s_u32;
        self.is_identity_order = false;
    }
}

impl LuFactor {
    fn validate_update_args(
        &self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &LuWorkspace,
    ) -> Result<(), LuError> {
        if leaving_col >= self.m {
            return Err(LuError::IndexOutOfBounds);
        }
        if entering_idx.len() != entering_val.len() {
            return Err(LuError::InvalidDimensions);
        }
        if work.m != self.m {
            return Err(LuError::DimensionMismatch {
                expected: self.m,
                got: work.m,
            });
        }
        for (&r, &v) in entering_idx.iter().zip(entering_val.iter()) {
            if (r as usize) >= self.m {
                return Err(LuError::IndexOutOfBounds);
            }
            if !v.is_finite() {
                return Err(LuError::NonFiniteValue);
            }
        }
        Ok(())
    }

    /// Replace basis column `leaving_col` with the sparse column `(entering_idx, entering_val)`.
    pub fn update(
        &mut self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        self.validate_update_args(leaving_col, entering_idx, entering_val, work)?;

        if self.config.update_method == UpdateMethod::Pfi || !self.pfi_etas.is_empty() {
            return self.update_pfi_internal(leaving_col, entering_idx, entering_val, work);
        }

        let allow_pfi_fallback = self.config.update_method == UpdateMethod::ForrestTomlin;
        self.update_ft_internal(
            leaving_col,
            entering_idx,
            entering_val,
            work,
            allow_pfi_fallback,
        )
    }

    /// Explicitly apply a Forrest-Tomlin update.
    pub fn update_ft(
        &mut self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        self.validate_update_args(leaving_col, entering_idx, entering_val, work)?;
        if !self.pfi_etas.is_empty() {
            return self.update_pfi_internal(leaving_col, entering_idx, entering_val, work);
        }
        self.update_ft_internal(leaving_col, entering_idx, entering_val, work, false)
    }

    /// Explicitly apply a PFI (Product Form of the Inverse) column-eta update.
    pub fn update_pfi(
        &mut self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        self.validate_update_args(leaving_col, entering_idx, entering_val, work)?;
        self.update_pfi_internal(leaving_col, entering_idx, entering_val, work)
    }

    /// Apply a Forrest-Tomlin update using a precomputed `v = F * P * a` already stored in `v_work`.
    pub fn update_ft_with_v(
        &mut self,
        leaving_col: usize,
        v_work: &LuWorkspace,
        scratch: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        if leaving_col >= self.m {
            return Err(LuError::IndexOutOfBounds);
        }
        if v_work.m != self.m || scratch.m != self.m {
            return Err(LuError::DimensionMismatch {
                expected: self.m,
                got: if v_work.m != self.m { v_work.m } else { scratch.m },
            });
        }
        if self.config.update_method == UpdateMethod::Pfi || !self.pfi_etas.is_empty() {
            self.ftran_u_from_v(v_work, scratch);
            return self.commit_pfi_from_work(leaving_col, scratch);
        }

        scratch.clear();
        scratch.clear_ft_v();
        let mut v_max = 0.0f64;
        if v_work.is_sparse {
            scratch.ft_v_is_sparse = true;
            for &k in &v_work.indices {
                let val = v_work.values[k as usize];
                if val != 0.0 {
                    scratch.ft_v_values[k as usize] = val;
                    scratch.ft_v_indices.push(k);
                    let av = val.abs();
                    if av > v_max {
                        v_max = av;
                    }
                }
            }
        } else {
            scratch.ft_v_is_sparse = false;
            scratch.ft_v_values.copy_from_slice(&v_work.values);
            v_max = dense_max_abs(&scratch.ft_v_values);
        }
        let allow_pfi_fallback = self.config.update_method == UpdateMethod::ForrestTomlin;
        let res = self.commit_ft_from_v(leaving_col, v_max, scratch, allow_pfi_fallback);
        scratch.clear_ft_v();
        res
    }

    fn update_ft_internal(
        &mut self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &mut LuWorkspace,
        allow_pfi_fallback: bool,
    ) -> Result<UpdateInfo, LuError> {
        // 1. Compute v = F * P * a into `work`.
        self.ftran_l_sparse(entering_idx, entering_val, work);

        // Zero-copy move of `v` into `work.ft_v_*` via pointer swap!
        // Invariant: `work.ft_v_values` is guaranteed all-zeros on entry.
        std::mem::swap(&mut work.values, &mut work.ft_v_values);
        std::mem::swap(&mut work.indices, &mut work.ft_v_indices);
        work.ft_v_is_sparse = work.is_sparse;
        work.is_sparse = true;
        work.indices.clear();

        let v_max = if work.ft_v_is_sparse {
            let mut vmax = 0.0f64;
            let vals = work.ft_v_values.as_ptr();
            for &k in &work.ft_v_indices {
                let av = unsafe { (*vals.add(k as usize)).abs() };
                if av > vmax {
                    vmax = av;
                }
            }
            vmax
        } else {
            dense_max_abs(&work.ft_v_values)
        };

        let res = self.commit_ft_from_v(leaving_col, v_max, work, allow_pfi_fallback);
        work.clear_ft_v();
        res
    }

    fn commit_ft_from_v(
        &mut self,
        leaving_col: usize,
        v_max: f64,
        work: &mut LuWorkspace,
        allow_pfi_fallback: bool,
    ) -> Result<UpdateInfo, LuError> {
        let s = self.col_inv[leaving_col] as usize;
        let sp_r = self.u.row_span[s];
        let rlen = sp_r.len as usize;

        // 2-4. Compute w (U^T w = r) and u_new = v[s] - w^T v.
        let (u_new, w_max, has_w) = if rlen == 0 {
            // Fast path: old row `s` of U is empty -> w = 0, no BTRAN-U, no FT eta!
            (work.ft_v_values[s], 0.0f64, false)
        } else {
            // Load old row `s` of U (strictly off-diagonal entries r^T) into `work` (already zeroed!).
            let rs = sp_r.start as usize;
            let vals = work.values.as_mut_ptr();
            let row_col = self.u.row_col.as_ptr();
            let row_val = self.u.row_val.as_ptr();
            unsafe {
                for p in rs..(rs + rlen) {
                    let j = *row_col.add(p);
                    let val = *row_val.add(p);
                    if val != 0.0 {
                        *vals.add(j as usize) = val;
                        work.indices.push(j);
                    }
                }
            }
            work.is_sparse = true;

            if !work.indices.is_empty() {
                let limit = self.sparse_limit(SolveMode::Auto);
                self.solve_btran_u_in_place(work, limit, SolveMode::Auto);
            }

            let (dot_wv, w_max) = if work.is_sparse {
                let mut dot = 0.0f64;
                let mut wmax = 0.0f64;
                let w_vals = work.values.as_ptr();
                let v_vals = work.ft_v_values.as_ptr();
                for &j in &work.indices {
                    unsafe {
                        let ju = j as usize;
                        let wj = *w_vals.add(ju);
                        if wj != 0.0 {
                            dot = wj.mul_add(*v_vals.add(ju), dot);
                            let aw = wj.abs();
                            if aw > wmax {
                                wmax = aw;
                            }
                        }
                    }
                }
                (dot, wmax)
            } else {
                dense_dot_and_max_abs(&work.values, &work.ft_v_values)
            };

            (work.ft_v_values[s] - dot_wv, w_max, true)
        };

        let pivot_floor = (self.config.update_pivot_tol * v_max.max(1.0)).max(1e-300);

        // Check for singular update before mutating anything!
        if !u_new.is_finite() || u_new.abs() <= pivot_floor {
            work.clear();
            return Err(LuError::SingularUpdate {
                pivot: u_new,
                leaving_col,
            });
        }

        // Optional automatic PFI fallback if FT row-eta blew up severely.
        if allow_pfi_fallback && w_max > self.config.ft_max_eta {
            work.clear();
            if work.ft_v_is_sparse {
                for &k in &work.ft_v_indices {
                    work.values[k as usize] = work.ft_v_values[k as usize];
                    work.indices.push(k);
                }
                work.is_sparse = true;
            } else {
                work.values.copy_from_slice(&work.ft_v_values);
                work.is_sparse = false;
            }
            let limit = self.sparse_limit(SolveMode::Auto);
            self.solve_ftran_u_in_place(work, limit, SolveMode::Auto);
            self.unpermute_q(work);
            self.needs_refactor = true;
            return self.commit_pfi_from_work(leaving_col, work);
        }

        // 5. Commit Forrest-Tomlin row-eta R = I - e_s * w^T and zero `work` in the SAME pass!
        let eta_nnz = if has_w {
            let w_drop = 1e-16 * w_max;
            let eta_start = self.ft_etas.idx.len();
            if work.is_sparse {
                let w_vals = work.values.as_mut_ptr();
                for &j in &work.indices {
                    let ju = j as usize;
                    let wj = unsafe {
                        let p = w_vals.add(ju);
                        let v = *p;
                        *p = 0.0;
                        v
                    };
                    if wj.abs() > w_drop {
                        self.ft_etas.idx.push(j);
                        self.ft_etas.val.push(wj);
                    }
                }
                work.indices.clear();
            } else {
                let w_vals = work.values.as_mut_ptr();
                for j in 0..self.m {
                    let wj = unsafe {
                        let p = w_vals.add(j);
                        let v = *p;
                        *p = 0.0;
                        v
                    };
                    if wj.abs() > w_drop {
                        self.ft_etas.idx.push(j as u32);
                        self.ft_etas.val.push(wj);
                    }
                }
                work.indices.clear();
                work.is_sparse = true;
            }
            let added = self.ft_etas.idx.len() - eta_start;
            if added > 0 {
                self.ft_etas.pivot.push(s as u32);
                self.ft_etas.start.push(self.ft_etas.idx.len() as u32);
            }
            added
        } else {
            0
        };

        // 6. Mutate U in place (exact CSC + CSR maintenance, zero stale entries!).
        // 6a. Remove old column `s` entries `(i, s)` from U_row[i].
        let old_cs = self.u.col_span[s].start as usize;
        let old_clen = self.u.col_span[s].len as usize;
        for p in old_cs..(old_cs + old_clen) {
            let i = self.u.col_row[p] as usize;
            self.u.row_remove_col(i, s as u32);
        }
        self.u.nnz -= old_clen;
        self.u.col_span[s].len = 0;

        // 6b. Remove old row `s` entries `(s, j)` from U_col[j].
        let old_rs = self.u.row_span[s].start as usize;
        let old_rlen = self.u.row_span[s].len as usize;
        for p in old_rs..(old_rs + old_rlen) {
            let j = self.u.row_col[p] as usize;
            self.u.col_remove_row(j, s as u32);
        }
        self.u.nnz -= old_rlen;
        self.u.row_span[s].len = 0;

        // 6c. Insert new column `s` from `v` AND zero `ft_v_values` in the SAME pass!
        let v_drop = 1e-16 * v_max;
        let new_clen = if work.ft_v_is_sparse {
            let max_new_col = work.ft_v_indices.len();
            self.u.ensure_col_cap(s, max_new_col, self.m);
            let dst_cs = self.u.col_span[s].start as usize;
            let ft_v_ptr = work.ft_v_values.as_mut_ptr();
            let mut count = 0usize;
            for idx_p in 0..max_new_col {
                let i_u32 = work.ft_v_indices[idx_p];
                let iu = i_u32 as usize;
                let vi = unsafe {
                    let p = ft_v_ptr.add(iu);
                    let v = *p;
                    *p = 0.0;
                    v
                };
                if iu == s {
                    continue;
                }
                let avi = vi.abs();
                if avi > v_drop {
                    self.u.col_row[dst_cs + count] = i_u32;
                    self.u.col_val[dst_cs + count] = vi;
                    count += 1;
                    self.u.row_push(iu, s as u32, vi, self.m);
                    if avi > self.stats.max_u_abs {
                        self.stats.max_u_abs = avi;
                    }
                }
            }
            work.ft_v_indices.clear();
            count
        } else {
            let mut needed = 0usize;
            for (i, &vi) in work.ft_v_values.iter().enumerate() {
                if i != s && vi.abs() > v_drop {
                    needed += 1;
                }
            }
            self.u.ensure_col_cap(s, needed, self.m);
            let dst_cs = self.u.col_span[s].start as usize;
            let ft_v_ptr = work.ft_v_values.as_mut_ptr();
            let mut count = 0usize;
            for i in 0..self.m {
                let vi = unsafe {
                    let p = ft_v_ptr.add(i);
                    let v = *p;
                    *p = 0.0;
                    v
                };
                if i == s {
                    continue;
                }
                let avi = vi.abs();
                if avi > v_drop {
                    self.u.col_row[dst_cs + count] = i as u32;
                    self.u.col_val[dst_cs + count] = vi;
                    count += 1;
                    self.u.row_push(i, s as u32, vi, self.m);
                    if avi > self.stats.max_u_abs {
                        self.stats.max_u_abs = avi;
                    }
                }
            }
            work.ft_v_indices.clear();
            work.ft_v_is_sparse = true;
            count
        };
        self.u.col_span[s].len = new_clen as u32;
        self.u.nnz += new_clen;

        // 6d. Update diagonal U[s, s] = u_new and inv_diag[s].
        self.u.diag[s] = u_new;
        let au = u_new.abs();
        if au > 1e-200 && au < 1e200 {
            self.u.inv_diag[s] = 1.0 / u_new;
        } else {
            self.u.use_inv_diag = false;
            self.u.inv_diag[s] = 0.0;
        }
        if au > self.stats.max_u_abs {
            self.stats.max_u_abs = au;
        }
        if au < self.stats.min_u_diag {
            self.stats.min_u_diag = au;
        }

        // 6e. Move `s` to tail of logical upper-triangular order in O(1)!
        self.u.move_to_tail(s);

        // 7. Update stats and stability monitor.
        self.stats.u_nnz = self.u.nnz;
        self.stats.ft_updates += 1;
        self.stats.ft_eta_nnz = self.ft_etas.nnz();
        if self.stats.max_a_abs > 0.0 {
            self.stats.growth_factor = self.stats.max_u_abs / self.stats.max_a_abs;
        }
        self.evaluate_refactor_flag(u_new, v_max);

        Ok(UpdateInfo {
            pivot_value: u_new,
            method_used: UpdateMethod::ForrestTomlin,
            needs_refactor: self.needs_refactor,
            eta_nnz,
        })
    }

    fn update_pfi_internal(
        &mut self,
        leaving_col: usize,
        entering_idx: &[u32],
        entering_val: &[f64],
        work: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        self.ftran_sparse(entering_idx, entering_val, work);
        self.commit_pfi_from_work(leaving_col, work)
    }

    fn commit_pfi_from_work(
        &mut self,
        leaving_col: usize,
        work: &mut LuWorkspace,
    ) -> Result<UpdateInfo, LuError> {
        let alpha = work.values[leaving_col];
        let eta_max = if work.is_sparse {
            let mut emax = 0.0f64;
            for &i in &work.indices {
                let av = work.values[i as usize].abs();
                if av > emax {
                    emax = av;
                }
            }
            emax
        } else {
            dense_max_abs(&work.values)
        };

        let pivot_floor = (self.config.update_pivot_tol * eta_max.max(1.0)).max(1e-300);
        if !alpha.is_finite() || alpha.abs() <= pivot_floor {
            return Err(LuError::SingularUpdate {
                pivot: alpha,
                leaving_col,
            });
        }

        let eta_drop = 1e-16 * eta_max;
        let eta_start = self.pfi_etas.idx.len();
        if work.is_sparse {
            for &i in &work.indices {
                if i as usize == leaving_col {
                    continue;
                }
                let vi = work.values[i as usize];
                if vi.abs() > eta_drop {
                    self.pfi_etas.idx.push(i);
                    self.pfi_etas.val.push(vi);
                }
            }
        } else {
            for (i, &vi) in work.values.iter().enumerate() {
                if i == leaving_col {
                    continue;
                }
                if vi.abs() > eta_drop {
                    self.pfi_etas.idx.push(i as u32);
                    self.pfi_etas.val.push(vi);
                }
            }
        }
        let eta_nnz = self.pfi_etas.idx.len() - eta_start;
        self.pfi_etas.pivot_col.push(leaving_col as u32);
        self.pfi_etas.pivot_val.push(alpha);
        self.pfi_etas.start.push(self.pfi_etas.idx.len() as u32);

        self.stats.pfi_updates += 1;
        self.stats.pfi_eta_nnz = self.pfi_etas.nnz();
        self.evaluate_refactor_flag(alpha, eta_max);

        Ok(UpdateInfo {
            pivot_value: alpha,
            method_used: UpdateMethod::Pfi,
            needs_refactor: self.needs_refactor,
            eta_nnz,
        })
    }

    fn evaluate_refactor_flag(&mut self, pivot: f64, spike_max: f64) {
        let total_updates = self.stats.ft_updates + self.stats.pfi_updates;
        if total_updates >= self.config.max_updates {
            self.needs_refactor = true;
        }
        if spike_max > 0.0 && (spike_max / pivot.abs()) > self.config.refactor_spike_ratio {
            self.needs_refactor = true;
        }
        if self.stats.initial_max_u_abs > 0.0
            && (self.stats.max_u_abs / self.stats.initial_max_u_abs)
                > self.config.refactor_growth_ratio
        {
            self.needs_refactor = true;
        }
        let base_nnz = (self.stats.l_nnz + self.stats.u_nnz).max(self.m).max(1) as f64;
        let eta_nnz = (self.stats.ft_eta_nnz + self.stats.pfi_eta_nnz) as f64;
        if eta_nnz > self.config.refactor_fill_ratio * base_nnz {
            self.needs_refactor = true;
        }
    }
}
