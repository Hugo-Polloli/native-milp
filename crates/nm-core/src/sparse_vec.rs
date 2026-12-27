/// Compact sparse vector storing parallel `u32` indices and `f64` values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SparseVec {
    pub indices: Vec<u32>,
    pub values: Vec<f64>,
}

impl SparseVec {
    /// Creates an empty sparse vector.
    #[inline]
    pub fn new() -> Self {
        Self {
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Creates an empty sparse vector with preallocated capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            indices: Vec::with_capacity(cap),
            values: Vec::with_capacity(cap),
        }
    }

    /// Constructs from parallel index and value vectors.
    pub fn from_parts(indices: Vec<u32>, values: Vec<f64>) -> Self {
        assert_eq!(
            indices.len(),
            values.len(),
            "SparseVec indices and values must have equal length"
        );
        Self { indices, values }
    }

    /// Clears all entries without freeing backing memory.
    #[inline]
    pub fn clear(&mut self) {
        self.indices.clear();
        self.values.clear();
    }

    /// Pushes a single `(index, value)` entry.
    #[inline]
    pub fn push(&mut self, index: u32, value: f64) {
        self.indices.push(index);
        self.values.push(value);
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns true if there are no stored entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Iterates over `(index, value)` pairs.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.indices
            .iter()
            .copied()
            .zip(self.values.iter().copied())
    }

    /// Sorts entries by ascending index, sums duplicates, and drops entries with `|val| <= drop_tol`.
    pub fn sort_and_dedup(&mut self, drop_tol: f64) {
        let n = self.indices.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            if self.values[0].abs() <= drop_tol {
                self.clear();
            }
            return;
        }
        let mut pairs: Vec<(u32, f64)> = self
            .indices
            .iter()
            .copied()
            .zip(self.values.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(idx, _)| idx);

        self.indices.clear();
        self.values.clear();
        let mut cur_idx = pairs[0].0;
        let mut cur_val = pairs[0].1;
        for &(idx, val) in &pairs[1..] {
            if idx == cur_idx {
                cur_val += val;
            } else {
                if cur_val.abs() > drop_tol {
                    self.indices.push(cur_idx);
                    self.values.push(cur_val);
                }
                cur_idx = idx;
                cur_val = val;
            }
        }
        if cur_val.abs() > drop_tol {
            self.indices.push(cur_idx);
            self.values.push(cur_val);
        }
    }

    /// Dot product against a dense slice.
    #[inline]
    pub fn dot_dense(&self, dense: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (&idx, &val) in self.indices.iter().zip(self.values.iter()) {
            sum += val * dense[idx as usize];
        }
        sum
    }

    /// Squared L2 norm.
    #[inline]
    pub fn norm_sq(&self) -> f64 {
        self.values.iter().map(|&v| v * v).sum()
    }

    /// L2 (Euclidean) norm.
    #[inline]
    pub fn norm_l2(&self) -> f64 {
        self.norm_sq().sqrt()
    }

    /// L-infinity (max absolute value) norm.
    #[inline]
    pub fn norm_inf(&self) -> f64 {
        self.values
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    /// Scales all values in place by `alpha`.
    #[inline]
    pub fn scale(&mut self, alpha: f64) {
        for v in &mut self.values {
            *v *= alpha;
        }
    }

    /// Computes `dense[idx] += alpha * val` for each stored entry.
    #[inline]
    pub fn axpy_into(&self, alpha: f64, dense: &mut [f64]) {
        for (&idx, &val) in self.indices.iter().zip(self.values.iter()) {
            dense[idx as usize] += alpha * val;
        }
    }
}

/// Hyper-sparse indexed accumulator with `O(nnz)` clearing via a stamp array.
///
/// Core invariant:
/// - `values.len() == dim` and `marks.len() == dim`.
/// - For every index `i` with `marks[i] != stamp`, `values[i] == 0.0`.
/// - Every `idx` in `indices` has `marks[idx] == stamp` and appears at most once.
///
/// This invariant lets hyper-sparse simplex (FTRAN, BTRAN, pricing, row updates)
/// scatter, accumulate, read dense slots directly, and reset in `O(nnz)` time
/// with zero heap allocations in the hot loop.
#[derive(Debug, Clone)]
pub struct IndexedVec {
    values: Vec<f64>,
    indices: Vec<u32>,
    marks: Vec<u32>,
    stamp: u32,
}

impl IndexedVec {
    /// Creates an `IndexedVec` of dimension `dim`, initialized to all zeros.
    pub fn new(dim: usize) -> Self {
        Self {
            values: vec![0.0; dim],
            indices: Vec::with_capacity(dim.min(256)),
            marks: vec![0u32; dim],
            stamp: 1,
        }
    }

    /// Resizes the accumulator to `new_dim` and clears all entries.
    pub fn resize(&mut self, new_dim: usize) {
        self.clear();
        self.values.resize(new_dim, 0.0);
        self.marks.resize(new_dim, 0);
        // Ensure any newly grown or shrunk slots start cleanly unmarked and zeroed.
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    /// Dimension of the dense backing array.
    #[inline]
    pub fn dim(&self) -> usize {
        self.values.len()
    }

    /// Number of currently tracked (marked) indices.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns true if no indices are currently marked.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns true if `nnz <= dim * threshold_ratio` (hyper-sparse regime check).
    #[inline]
    pub fn is_sparse(&self, threshold_ratio: f64) -> bool {
        (self.indices.len() as f64) <= (self.values.len() as f64) * threshold_ratio
    }

    /// Clears all marked entries in `O(nnz)` time, preserving the invariant that
    /// every unmarked slot in `values` equals `0.0`.
    #[inline]
    pub fn clear(&mut self) {
        for &idx in &self.indices {
            // SAFETY-checked by invariant, bounds check elided by compiler in release if asserted.
            self.values[idx as usize] = 0.0;
        }
        self.indices.clear();
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    /// Clears the entire dense array unconditionally in `O(dim)` time.
    /// Useful after a dense-mode pass where `indices` was not maintained.
    pub fn clear_dense(&mut self) {
        self.values.fill(0.0);
        self.indices.clear();
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
    }

    /// Rebuilds the sparse index list and marks from a dense-mode pass over `dense_values_mut()`.
    /// Entries with `|val| <= drop_tol` are zeroed out.
    pub fn rebuild_indices_from_dense(&mut self, drop_tol: f64) {
        self.indices.clear();
        if self.stamp == u32::MAX {
            self.marks.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        let stamp = self.stamp;
        for (i, v) in self.values.iter_mut().enumerate() {
            if v.abs() > drop_tol {
                self.marks[i] = stamp;
                self.indices.push(i as u32);
            } else {
                *v = 0.0;
            }
        }
    }

    /// Returns true if `idx` is currently marked in the sparse pattern.
    #[inline]
    pub fn is_marked(&self, idx: usize) -> bool {
        self.marks[idx] == self.stamp
    }

    /// Reads the value at `idx` (`0.0` if unmarked).
    #[inline]
    pub fn get(&self, idx: usize) -> f64 {
        self.values[idx]
    }

    /// Sets `values[idx] = val`, marking `idx` if not already marked.
    #[inline]
    pub fn set(&mut self, idx: usize, val: f64) {
        if self.marks[idx] != self.stamp {
            self.marks[idx] = self.stamp;
            self.indices.push(idx as u32);
        }
        self.values[idx] = val;
    }

    /// Accumulates `values[idx] += delta`, marking `idx` if not already marked.
    #[inline]
    pub fn add(&mut self, idx: usize, delta: f64) {
        if self.marks[idx] != self.stamp {
            self.marks[idx] = self.stamp;
            self.indices.push(idx as u32);
            self.values[idx] = delta;
        } else {
            self.values[idx] += delta;
        }
    }

    /// Marks `idx` in the sparse pattern without modifying its current value.
    /// Useful when filling `dense_values_mut()` after topological DFS reachability.
    #[inline]
    pub fn mark(&mut self, idx: usize) {
        if self.marks[idx] != self.stamp {
            self.marks[idx] = self.stamp;
            self.indices.push(idx as u32);
        }
    }

    /// Clears and loads a sparse slice `(indices, values)` into the accumulator.
    pub fn scatter_from_slice(&mut self, indices: &[u32], values: &[f64]) {
        debug_assert_eq!(indices.len(), values.len());
        self.clear();
        let stamp = self.stamp;
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            let i = idx as usize;
            if self.marks[i] != stamp {
                self.marks[i] = stamp;
                self.indices.push(idx);
                self.values[i] = val;
            } else {
                self.values[i] += val;
            }
        }
    }

    /// Clears and loads `alpha * (indices, values)` into the accumulator.
    pub fn scatter_scaled(&mut self, indices: &[u32], values: &[f64], alpha: f64) {
        debug_assert_eq!(indices.len(), values.len());
        self.clear();
        if alpha == 0.0 {
            return;
        }
        let stamp = self.stamp;
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            let i = idx as usize;
            let scaled = alpha * val;
            if self.marks[i] != stamp {
                self.marks[i] = stamp;
                self.indices.push(idx);
                self.values[i] = scaled;
            } else {
                self.values[i] += scaled;
            }
        }
    }

    /// Accumulates `self += alpha * (indices, values)` in `O(indices.len())` time.
    #[inline]
    pub fn axpy_sparse(&mut self, alpha: f64, indices: &[u32], values: &[f64]) {
        debug_assert_eq!(indices.len(), values.len());
        if alpha == 0.0 {
            return;
        }
        let stamp = self.stamp;
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            let i = idx as usize;
            let delta = alpha * val;
            if self.marks[i] != stamp {
                self.marks[i] = stamp;
                self.indices.push(idx);
                self.values[i] = delta;
            } else {
                self.values[i] += delta;
            }
        }
    }

    /// Removes entries with `|val| <= drop_tol` in `O(nnz)` time, resetting their
    /// dense values to `0.0` and unmarking them.
    pub fn prune_zeros(&mut self, drop_tol: f64) {
        let mut write = 0;
        let len = self.indices.len();
        for read in 0..len {
            let idx = self.indices[read];
            let i = idx as usize;
            if self.values[i].abs() <= drop_tol {
                self.values[i] = 0.0;
                self.marks[i] = 0;
            } else {
                self.indices[write] = idx;
                write += 1;
            }
        }
        self.indices.truncate(write);
    }

    /// Sorts the tracked `indices` slice in ascending order.
    #[inline]
    pub fn sort_indices(&mut self) {
        self.indices.sort_unstable();
    }

    /// Slice of currently marked indices (order is insertion order unless `sort_indices` was called).
    #[inline]
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// Mutable access to the index list for low-level hyper-sparse kernels (e.g. Gilbert-Peierls DFS).
    #[inline]
    pub fn indices_mut(&mut self) -> &mut Vec<u32> {
        &mut self.indices
    }

    /// Direct read-only view of the full dense value array (unmarked entries are guaranteed `0.0`).
    #[inline]
    pub fn dense_values(&self) -> &[f64] {
        &self.values
    }

    /// Direct mutable view of the full dense value array.
    ///
    /// If callers mutate unmarked slots directly (for example in dense FTRAN/BTRAN mode),
    /// they must call `rebuild_indices_from_dense()` or `clear_dense()` afterwards to
    /// restore the sparse invariant.
    #[inline]
    pub fn dense_values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// Iterates over `(index, value)` pairs for all marked entries.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        self.indices
            .iter()
            .copied()
            .map(|idx| (idx, self.values[idx as usize]))
    }

    /// Copies the currently marked entries into `out` (cleared first, reusing its capacity).
    pub fn copy_to_sparse_vec(&self, out: &mut SparseVec) {
        out.clear();
        out.indices.reserve(self.indices.len());
        out.values.reserve(self.indices.len());
        for &idx in &self.indices {
            out.indices.push(idx);
            out.values.push(self.values[idx as usize]);
        }
    }

    /// Materializes a new `SparseVec` from the currently marked entries.
    pub fn to_sparse_vec(&self) -> SparseVec {
        let mut out = SparseVec::with_capacity(self.indices.len());
        self.copy_to_sparse_vec(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sparse_vec_sort_and_dedup() {
        let mut v = SparseVec::from_parts(vec![5, 2, 5, 1, 2], vec![1.0, 3.0, -1.0, 4.5, 2.0]);
        v.sort_and_dedup(1e-12);
        assert_eq!(v.indices, vec![1, 2]);
        assert_eq!(v.values, vec![4.5, 5.0]);
    }

    #[test]
    fn indexed_vec_add_clear_and_invariant() {
        let mut iv = IndexedVec::new(100);
        iv.add(10, 2.5);
        iv.add(3, -1.0);
        iv.add(10, 1.5);
        assert_eq!(iv.nnz(), 2);
        assert_eq!(iv.get(10), 4.0);
        assert_eq!(iv.get(3), -1.0);
        assert_eq!(iv.get(50), 0.0);
        assert!(iv.is_marked(10));
        assert!(!iv.is_marked(50));

        iv.clear();
        assert_eq!(iv.nnz(), 0);
        assert!(iv.dense_values().iter().all(|&x| x == 0.0));
        assert!(!iv.is_marked(10));
    }

    #[test]
    fn indexed_vec_stamp_wraparound() {
        let mut iv = IndexedVec::new(16);
        iv.stamp = u32::MAX;
        iv.add(4, 7.0);
        assert_eq!(iv.get(4), 7.0);
        iv.clear();
        assert_eq!(iv.stamp, 1);
        assert_eq!(iv.get(4), 0.0);
        assert!(!iv.is_marked(4));
        iv.add(4, 3.0);
        assert_eq!(iv.get(4), 3.0);
        assert_eq!(iv.nnz(), 1);
    }

    #[test]
    fn indexed_vec_prune_zeros_preserves_invariant() {
        let mut iv = IndexedVec::new(20);
        iv.set(2, 1e-15);
        iv.set(5, 3.0);
        iv.set(9, -1e-14);
        iv.prune_zeros(1e-12);
        assert_eq!(iv.indices(), &[5]);
        assert_eq!(iv.get(2), 0.0);
        assert_eq!(iv.get(9), 0.0);
        assert!(!iv.is_marked(2));
        assert!(!iv.is_marked(9));
        assert!(iv.is_marked(5));
    }

    #[test]
    fn indexed_vec_dense_roundtrip() {
        let mut iv = IndexedVec::new(10);
        {
            let d = iv.dense_values_mut();
            d[1] = 2.0;
            d[7] = -4.0;
            d[8] = 1e-16;
        }
        iv.rebuild_indices_from_dense(1e-12);
        assert_eq!(iv.indices(), &[1, 7]);
        assert_eq!(iv.get(8), 0.0);
        assert!(!iv.is_marked(8));
    }
}
