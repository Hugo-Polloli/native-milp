//! Reusable zero-allocation scratch workspace for hyper-sparse FTRAN, BTRAN, and FT updates.

/// Compact single-stack frame for iterative Gilbert-Peierls topological DFS (12 bytes).
/// Keeping `node`, `cur`, and `end` together avoids reloading `ptr[u + 1]` on return from children.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct DfsFrame {
    pub node: u32,
    pub cur: u32,
    pub end: u32,
}

/// Reusable scratch workspace for `LuFactor` solves and updates.
///
/// Invariant maintained across all operations:
/// - When `is_sparse == true`, `values[i] == 0.0` for every index `i` not in `indices`,
///   and `indices` contains no duplicates.
/// - `aux_values` and `ft_v_values` are always all-zeros before and after every public
///   solve or update call.
#[derive(Debug, Clone)]
pub struct LuWorkspace {
    pub(crate) m: usize,
    pub(crate) values: Vec<f64>,
    pub(crate) indices: Vec<u32>,
    pub(crate) is_sparse: bool,

    // Always-zeroed auxiliary buffer for O(nnz) or O(m) permutations.
    pub(crate) aux_values: Vec<f64>,
    pub(crate) aux_indices: Vec<u32>,

    // Generation-stamped reachability and deduplication markers.
    pub(crate) mark: Vec<u32>,
    pub(crate) stamp: u32,

    // Single packed iterative Gilbert-Peierls DFS stack (preallocated to capacity m).
    pub(crate) dfs_stack: Vec<DfsFrame>,
    pub(crate) topo_order: Vec<u32>,

    // Dedicated scratch for Forrest-Tomlin v = F * P * a (always zeroed outside FT update).
    pub(crate) ft_v_values: Vec<f64>,
    pub(crate) ft_v_indices: Vec<u32>,
    pub(crate) ft_v_is_sparse: bool,
}

impl LuWorkspace {
    /// Allocate a fresh workspace pre-sized for basis dimension `m`.
    /// All hot solve and update operations perform zero heap allocations once sized.
    pub fn new(m: usize) -> Self {
        Self {
            m,
            values: vec![0.0; m],
            indices: Vec::with_capacity(m),
            is_sparse: true,
            aux_values: vec![0.0; m],
            aux_indices: Vec::with_capacity(m),
            mark: vec![0u32; m],
            stamp: 0,
            dfs_stack: Vec::with_capacity(m),
            topo_order: Vec::with_capacity(m),
            ft_v_values: vec![0.0; m],
            ft_v_indices: Vec::with_capacity(m),
            ft_v_is_sparse: true,
        }
    }

    /// Resize the workspace if basis dimension changed. No-op when `self.m == m`.
    pub fn ensure_size(&mut self, m: usize) {
        if self.m == m {
            return;
        }
        self.clear();
        self.m = m;
        self.values.resize(m, 0.0);
        self.values.fill(0.0);
        self.indices.clear();
        if self.indices.capacity() < m {
            self.indices.reserve(m - self.indices.capacity());
        }
        self.is_sparse = true;

        self.aux_values.resize(m, 0.0);
        self.aux_values.fill(0.0);
        self.aux_indices.clear();
        if self.aux_indices.capacity() < m {
            self.aux_indices.reserve(m - self.aux_indices.capacity());
        }

        self.mark.resize(m, 0);
        self.mark.fill(0);
        self.stamp = 0;

        self.dfs_stack.clear();
        if self.dfs_stack.capacity() < m {
            self.dfs_stack.reserve(m - self.dfs_stack.capacity());
        }
        self.topo_order.clear();
        if self.topo_order.capacity() < m {
            self.topo_order.reserve(m - self.topo_order.capacity());
        }

        self.ft_v_values.resize(m, 0.0);
        self.ft_v_values.fill(0.0);
        self.ft_v_indices.clear();
        if self.ft_v_indices.capacity() < m {
            self.ft_v_indices.reserve(m - self.ft_v_indices.capacity());
        }
        self.ft_v_is_sparse = true;
    }

    /// Basis dimension this workspace is sized for.
    #[inline]
    pub fn dim(&self) -> usize {
        self.m
    }

    /// Heap memory footprint (bytes) of this workspace.
    pub fn memory_bytes(&self) -> usize {
        self.m * (8 + 4 + 8 + 4 + 4 + 12 + 4 + 8 + 4)
    }

    /// Clear `values` and `indices` in `O(nnz)` when sparse, or `O(m)` when dense.
    #[inline]
    pub fn clear(&mut self) {
        if self.is_sparse {
            let vals = self.values.as_mut_ptr();
            for &idx in &self.indices {
                unsafe {
                    *vals.add(idx as usize) = 0.0;
                }
            }
            self.indices.clear();
        } else {
            self.values.fill(0.0);
            self.indices.clear();
            self.is_sparse = true;
        }
    }

    /// Advance the generation stamp in O(1), safely handling `u32::MAX` wraparound.
    #[inline]
    pub(crate) fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.mark.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }

    /// Load a sparse RHS `(idx, val)` into the workspace. Duplicate indices are summed.
    pub fn load_sparse(&mut self, idx: &[u32], val: &[f64]) {
        assert_eq!(idx.len(), val.len(), "load_sparse: idx/val length mismatch");
        self.clear();
        let n = idx.len();
        if n == 1 {
            let r = idx[0];
            let v = val[0];
            let ru = r as usize;
            assert!(ru < self.m, "load_sparse: index out of bounds");
            if v != 0.0 {
                self.values[ru] = v;
                self.indices.push(r);
            }
            self.is_sparse = true;
            return;
        }
        let st = self.next_stamp();
        for (&r, &v) in idx.iter().zip(val.iter()) {
            let ru = r as usize;
            assert!(ru < self.m, "load_sparse: index out of bounds");
            if v != 0.0 {
                unsafe {
                    *self.values.get_unchecked_mut(ru) += v;
                    let mp = self.mark.get_unchecked_mut(ru);
                    if *mp != st {
                        *mp = st;
                        self.indices.push(r);
                    }
                }
            }
        }
        self.is_sparse = true;
    }

    /// Load a single unit vector `val * e_pos` in O(1).
    #[inline]
    pub fn load_unit(&mut self, pos: usize, val: f64) {
        assert!(pos < self.m);
        self.clear();
        if val != 0.0 {
            unsafe {
                *self.values.get_unchecked_mut(pos) = val;
            }
            self.indices.push(pos as u32);
        }
        self.is_sparse = true;
    }

    /// Load a dense RHS slice of length `m` into the workspace.
    pub fn load_dense(&mut self, rhs: &[f64]) {
        assert_eq!(rhs.len(), self.m);
        self.indices.clear();
        self.values.copy_from_slice(rhs);
        self.is_sparse = false;
    }

    /// Dense view of the workspace values (length `m`).
    #[inline]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Mutable dense view of the workspace values.
    #[inline]
    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Sparse nonzero indices (valid and duplicate-free when `is_sparse() == true`).
    #[inline]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Returns `true` if `indices()` holds the exact support of `values()`.
    #[inline]
    pub fn is_sparse(&self) -> bool {
        self.is_sparse
    }

    /// Mark the workspace as dense (all `m` entries of `values` may be nonzero).
    #[inline]
    pub fn set_dense(&mut self) {
        self.indices.clear();
        self.is_sparse = false;
    }

    /// Copy the current solution into a dense output slice of length `m`.
    #[inline]
    pub fn extract_dense(&self, out: &mut [f64]) {
        assert_eq!(out.len(), self.m);
        out.copy_from_slice(&self.values);
    }

    /// Populate `indices` by scanning `values` if currently in dense mode.
    pub fn collect_indices(&mut self) {
        if self.is_sparse {
            return;
        }
        self.indices.clear();
        for (i, &v) in self.values.iter().enumerate() {
            if v != 0.0 {
                self.indices.push(i as u32);
            }
        }
        self.is_sparse = true;
    }

    /// Clear `ft_v_values` in O(nnz) when sparse, or O(m) when dense.
    #[inline]
    pub(crate) fn clear_ft_v(&mut self) {
        if self.ft_v_is_sparse {
            let vals = self.ft_v_values.as_mut_ptr();
            for &idx in &self.ft_v_indices {
                unsafe {
                    *vals.add(idx as usize) = 0.0;
                }
            }
            self.ft_v_indices.clear();
        } else {
            self.ft_v_values.fill(0.0);
            self.ft_v_indices.clear();
            self.ft_v_is_sparse = true;
        }
    }
}
