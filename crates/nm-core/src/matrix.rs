use crate::error::CoreError;

/// A single sparse matrix entry `(row, col, value)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triplet {
    pub row: u32,
    pub col: u32,
    pub value: f64,
}

impl Triplet {
    #[inline]
    pub const fn new(row: u32, col: u32, value: f64) -> Self {
        Self { row, col, value }
    }
}

/// Compressed Sparse Column (CSC) matrix with `u32` row indices and `f64` values.
///
/// Canonical form guarantees:
/// - `col_ptr.len() == n_cols + 1`, `col_ptr[0] == 0`, `col_ptr[n_cols] == row_idx.len() == values.len()`.
/// - Within each column, `row_idx` is strictly increasing (sorted, no duplicates).
/// - No exact zeros (when constructed via `from_triplets` or after `sort_and_dedup`).
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<u32>,
    pub values: Vec<f64>,
}

/// Compressed Sparse Row (CSR) matrix with `u32` column indices and `f64` values.
///
/// Canonical form guarantees:
/// - `row_ptr.len() == n_rows + 1`, `row_ptr[0] == 0`, `row_ptr[n_rows] == col_idx.len() == values.len()`.
/// - Within each row, `col_idx` is strictly increasing (sorted, no duplicates).
/// - No exact zeros (when constructed via `from_triplets` or after `sort_and_dedup`).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Creates an all-zero `n_rows x n_cols` CSC matrix.
    pub fn zeros(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            col_ptr: vec![0; n_cols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Constructs from raw CSC buffers after validating structure. Does not sort/dedup.
    pub fn from_raw(
        n_rows: usize,
        n_cols: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<u32>,
        values: Vec<f64>,
    ) -> Result<Self, CoreError> {
        let m = Self {
            n_rows,
            n_cols,
            col_ptr,
            row_idx,
            values,
        };
        m.validate()?;
        Ok(m)
    }

    /// Builds a canonical (sorted, deduplicated, zero-dropped) CSC matrix from triplets in `O(nnz + n_cols)`
    /// plus per-column sorting. Duplicate `(row, col)` entries are summed.
    pub fn from_triplets(
        n_rows: usize,
        n_cols: usize,
        triplets: &[Triplet],
    ) -> Result<Self, CoreError> {
        let mut counts = vec![0usize; n_cols];
        for t in triplets {
            if (t.row as usize) >= n_rows {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CscMatrix::from_triplets row",
                    index: t.row as usize,
                    limit: n_rows,
                });
            }
            if (t.col as usize) >= n_cols {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CscMatrix::from_triplets col",
                    index: t.col as usize,
                    limit: n_cols,
                });
            }
            if !t.value.is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "triplet contains non-finite value",
                });
            }
            if t.value != 0.0 {
                counts[t.col as usize] += 1;
            }
        }

        let mut col_ptr = Vec::with_capacity(n_cols + 1);
        let mut total = 0usize;
        col_ptr.push(0);
        for &c in &counts {
            total += c;
            col_ptr.push(total);
        }

        let mut next = col_ptr[..n_cols].to_vec();
        let mut row_idx = vec![0u32; total];
        let mut values = vec![0.0f64; total];
        for t in triplets {
            if t.value == 0.0 {
                continue;
            }
            let c = t.col as usize;
            let pos = next[c];
            row_idx[pos] = t.row;
            values[pos] = t.value;
            next[c] = pos + 1;
        }

        let mut mat = Self {
            n_rows,
            n_cols,
            col_ptr,
            row_idx,
            values,
        };
        mat.sort_and_dedup(0.0);
        if mat.values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidMatrix {
                reason: "summed duplicate triplet values overflowed to non-finite",
            });
        }
        Ok(mat)
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of nonzeros in column `col`.
    #[inline]
    pub fn col_nnz(&self, col: usize) -> usize {
        self.col_ptr[col + 1] - self.col_ptr[col]
    }

    /// Returns `(row_indices, values)` slices for column `col`.
    #[inline]
    pub fn col(&self, col: usize) -> (&[u32], &[f64]) {
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        (&self.row_idx[start..end], &self.values[start..end])
    }

    /// Returns mutable values slice alongside immutable row indices for column `col`.
    #[inline]
    pub fn col_mut(&mut self, col: usize) -> (&[u32], &mut [f64]) {
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        (&self.row_idx[start..end], &mut self.values[start..end])
    }

    /// Looks up `(row, col)` using binary search. Requires canonical (sorted) columns.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        let (rows, vals) = self.col(col);
        match rows.binary_search(&(row as u32)) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0,
        }
    }

    /// Returns true if every column has strictly increasing row indices.
    pub fn is_sorted_and_unique(&self) -> bool {
        for j in 0..self.n_cols {
            let rows = &self.row_idx[self.col_ptr[j]..self.col_ptr[j + 1]];
            for w in rows.windows(2) {
                if w[0] >= w[1] {
                    return false;
                }
            }
        }
        true
    }

    /// Sorts row indices within every column, sums duplicates, and drops entries with `|val| <= drop_tol`.
    pub fn sort_and_dedup(&mut self, drop_tol: f64) {
        let mut new_col_ptr = Vec::with_capacity(self.n_cols + 1);
        let mut new_rows = Vec::with_capacity(self.row_idx.len());
        let mut new_vals = Vec::with_capacity(self.values.len());
        let mut scratch: Vec<(u32, f64)> = Vec::new();
        new_col_ptr.push(0);

        for j in 0..self.n_cols {
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            let len = end - start;
            if len == 0 {
                new_col_ptr.push(new_rows.len());
                continue;
            }
            if len == 1 {
                let v = self.values[start];
                if v.abs() > drop_tol {
                    new_rows.push(self.row_idx[start]);
                    new_vals.push(v);
                }
                new_col_ptr.push(new_rows.len());
                continue;
            }
            // Fast path: check if already strictly increasing and above drop_tol.
            let rows = &self.row_idx[start..end];
            let vals = &self.values[start..end];
            let mut already_clean = vals[0].abs() > drop_tol;
            if already_clean {
                for k in 1..len {
                    if rows[k - 1] >= rows[k] || vals[k].abs() <= drop_tol {
                        already_clean = false;
                        break;
                    }
                }
            }
            if already_clean {
                new_rows.extend_from_slice(rows);
                new_vals.extend_from_slice(vals);
                new_col_ptr.push(new_rows.len());
                continue;
            }

            scratch.clear();
            scratch.reserve(len);
            for k in 0..len {
                scratch.push((rows[k], vals[k]));
            }
            scratch.sort_unstable_by_key(|&(r, _)| r);

            let mut cur_r = scratch[0].0;
            let mut cur_v = scratch[0].1;
            for &(r, v) in &scratch[1..] {
                if r == cur_r {
                    cur_v += v;
                } else {
                    if cur_v.abs() > drop_tol {
                        new_rows.push(cur_r);
                        new_vals.push(cur_v);
                    }
                    cur_r = r;
                    cur_v = v;
                }
            }
            if cur_v.abs() > drop_tol {
                new_rows.push(cur_r);
                new_vals.push(cur_v);
            }
            new_col_ptr.push(new_rows.len());
        }

        self.col_ptr = new_col_ptr;
        self.row_idx = new_rows;
        self.values = new_vals;
    }

    /// Converts CSC to CSR in `O(nnz + n_rows + n_cols)` time using a two-pass counting scatter.
    ///
    /// Because columns are iterated in ascending order `0..n_cols`, the resulting CSR rows
    /// have strictly increasing `col_idx` automatically whenever the input CSC has no duplicate
    /// `(row, col)` entries.
    pub fn to_csr(&self) -> CsrMatrix {
        let mut row_counts = vec![0usize; self.n_rows];
        for &r in &self.row_idx {
            row_counts[r as usize] += 1;
        }

        let mut row_ptr = Vec::with_capacity(self.n_rows + 1);
        let mut total = 0usize;
        row_ptr.push(0);
        for &c in &row_counts {
            total += c;
            row_ptr.push(total);
        }

        let mut next = row_ptr[..self.n_rows].to_vec();
        let mut col_idx = vec![0u32; total];
        let mut values = vec![0.0f64; total];

        for j in 0..self.n_cols {
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            let j_u32 = j as u32;
            for k in start..end {
                let r = self.row_idx[k] as usize;
                let dst = next[r];
                col_idx[dst] = j_u32;
                values[dst] = self.values[k];
                next[r] = dst + 1;
            }
        }

        CsrMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            row_ptr,
            col_idx,
            values,
        }
    }

    /// Computes `y = A * x` (overwrites `y`).
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_cols);
        assert_eq!(y.len(), self.n_rows);
        y.fill(0.0);
        for (j, &xj) in x.iter().enumerate() {
            if xj == 0.0 {
                continue;
            }
            let (rows, vals) = self.col(j);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                y[r as usize] += v * xj;
            }
        }
    }

    /// Computes `x = A^T * y` (overwrites `x`).
    pub fn mul_transpose_vec(&self, y: &[f64], x: &mut [f64]) {
        assert_eq!(y.len(), self.n_rows);
        assert_eq!(x.len(), self.n_cols);
        for (j, xj) in x.iter_mut().enumerate() {
            let (rows, vals) = self.col(j);
            let mut sum = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                sum += v * y[r as usize];
            }
            *xj = sum;
        }
    }

    /// Validates structural invariants (pointer monotonicity, lengths, index bounds, finite values).
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.col_ptr.len() != self.n_cols + 1 {
            return Err(CoreError::DimensionMismatch {
                context: "CscMatrix::col_ptr",
                expected: self.n_cols + 1,
                actual: self.col_ptr.len(),
            });
        }
        if self.row_idx.len() != self.values.len() {
            return Err(CoreError::DimensionMismatch {
                context: "CscMatrix::values vs row_idx",
                expected: self.row_idx.len(),
                actual: self.values.len(),
            });
        }
        if self.col_ptr[0] != 0 || self.col_ptr[self.n_cols] != self.row_idx.len() {
            return Err(CoreError::InvalidMatrix {
                reason: "col_ptr endpoints do not match 0..nnz",
            });
        }
        for w in self.col_ptr.windows(2) {
            if w[0] > w[1] {
                return Err(CoreError::InvalidMatrix {
                    reason: "col_ptr is not monotonically non-decreasing",
                });
            }
        }
        for &r in &self.row_idx {
            if (r as usize) >= self.n_rows {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CscMatrix::row_idx",
                    index: r as usize,
                    limit: self.n_rows,
                });
            }
        }
        for &v in &self.values {
            if !v.is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "matrix contains non-finite value",
                });
            }
        }
        Ok(())
    }
}

impl CsrMatrix {
    /// Creates an all-zero `n_rows x n_cols` CSR matrix.
    pub fn zeros(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            row_ptr: vec![0; n_rows + 1],
            col_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Constructs from raw CSR buffers after validating structure. Does not sort/dedup.
    pub fn from_raw(
        n_rows: usize,
        n_cols: usize,
        row_ptr: Vec<usize>,
        col_idx: Vec<u32>,
        values: Vec<f64>,
    ) -> Result<Self, CoreError> {
        let m = Self {
            n_rows,
            n_cols,
            row_ptr,
            col_idx,
            values,
        };
        m.validate()?;
        Ok(m)
    }

    /// Builds a canonical (sorted, deduplicated, zero-dropped) CSR matrix from triplets.
    pub fn from_triplets(
        n_rows: usize,
        n_cols: usize,
        triplets: &[Triplet],
    ) -> Result<Self, CoreError> {
        let mut counts = vec![0usize; n_rows];
        for t in triplets {
            if (t.row as usize) >= n_rows {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CsrMatrix::from_triplets row",
                    index: t.row as usize,
                    limit: n_rows,
                });
            }
            if (t.col as usize) >= n_cols {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CsrMatrix::from_triplets col",
                    index: t.col as usize,
                    limit: n_cols,
                });
            }
            if !t.value.is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "triplet contains non-finite value",
                });
            }
            if t.value != 0.0 {
                counts[t.row as usize] += 1;
            }
        }

        let mut row_ptr = Vec::with_capacity(n_rows + 1);
        let mut total = 0usize;
        row_ptr.push(0);
        for &c in &counts {
            total += c;
            row_ptr.push(total);
        }

        let mut next = row_ptr[..n_rows].to_vec();
        let mut col_idx = vec![0u32; total];
        let mut values = vec![0.0f64; total];
        for t in triplets {
            if t.value == 0.0 {
                continue;
            }
            let r = t.row as usize;
            let pos = next[r];
            col_idx[pos] = t.col;
            values[pos] = t.value;
            next[r] = pos + 1;
        }

        let mut mat = Self {
            n_rows,
            n_cols,
            row_ptr,
            col_idx,
            values,
        };
        mat.sort_and_dedup(0.0);
        if mat.values.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::InvalidMatrix {
                reason: "summed duplicate triplet values overflowed to non-finite",
            });
        }
        Ok(mat)
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of nonzeros in row `row`.
    #[inline]
    pub fn row_nnz(&self, row: usize) -> usize {
        self.row_ptr[row + 1] - self.row_ptr[row]
    }

    /// Returns `(col_indices, values)` slices for row `row`.
    #[inline]
    pub fn row(&self, row: usize) -> (&[u32], &[f64]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_idx[start..end], &self.values[start..end])
    }

    /// Returns mutable values slice alongside immutable column indices for row `row`.
    #[inline]
    pub fn row_mut(&mut self, row: usize) -> (&[u32], &mut [f64]) {
        let start = self.row_ptr[row];
        let end = self.row_ptr[row + 1];
        (&self.col_idx[start..end], &mut self.values[start..end])
    }

    /// Looks up `(row, col)` using binary search. Requires canonical (sorted) rows.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        let (cols, vals) = self.row(row);
        match cols.binary_search(&(col as u32)) {
            Ok(pos) => vals[pos],
            Err(_) => 0.0,
        }
    }

    /// Returns true if every row has strictly increasing column indices.
    pub fn is_sorted_and_unique(&self) -> bool {
        for i in 0..self.n_rows {
            let cols = &self.col_idx[self.row_ptr[i]..self.row_ptr[i + 1]];
            for w in cols.windows(2) {
                if w[0] >= w[1] {
                    return false;
                }
            }
        }
        true
    }

    /// Sorts column indices within every row, sums duplicates, and drops entries with `|val| <= drop_tol`.
    pub fn sort_and_dedup(&mut self, drop_tol: f64) {
        let mut new_row_ptr = Vec::with_capacity(self.n_rows + 1);
        let mut new_cols = Vec::with_capacity(self.col_idx.len());
        let mut new_vals = Vec::with_capacity(self.values.len());
        let mut scratch: Vec<(u32, f64)> = Vec::new();
        new_row_ptr.push(0);

        for i in 0..self.n_rows {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let len = end - start;
            if len == 0 {
                new_row_ptr.push(new_cols.len());
                continue;
            }
            if len == 1 {
                let v = self.values[start];
                if v.abs() > drop_tol {
                    new_cols.push(self.col_idx[start]);
                    new_vals.push(v);
                }
                new_row_ptr.push(new_cols.len());
                continue;
            }
            let cols = &self.col_idx[start..end];
            let vals = &self.values[start..end];
            let mut already_clean = vals[0].abs() > drop_tol;
            if already_clean {
                for k in 1..len {
                    if cols[k - 1] >= cols[k] || vals[k].abs() <= drop_tol {
                        already_clean = false;
                        break;
                    }
                }
            }
            if already_clean {
                new_cols.extend_from_slice(cols);
                new_vals.extend_from_slice(vals);
                new_row_ptr.push(new_cols.len());
                continue;
            }

            scratch.clear();
            scratch.reserve(len);
            for k in 0..len {
                scratch.push((cols[k], vals[k]));
            }
            scratch.sort_unstable_by_key(|&(c, _)| c);

            let mut cur_c = scratch[0].0;
            let mut cur_v = scratch[0].1;
            for &(c, v) in &scratch[1..] {
                if c == cur_c {
                    cur_v += v;
                } else {
                    if cur_v.abs() > drop_tol {
                        new_cols.push(cur_c);
                        new_vals.push(cur_v);
                    }
                    cur_c = c;
                    cur_v = v;
                }
            }
            if cur_v.abs() > drop_tol {
                new_cols.push(cur_c);
                new_vals.push(cur_v);
            }
            new_row_ptr.push(new_cols.len());
        }

        self.row_ptr = new_row_ptr;
        self.col_idx = new_cols;
        self.values = new_vals;
    }

    /// Converts CSR to CSC in `O(nnz + n_rows + n_cols)` time using a two-pass counting scatter.
    ///
    /// Preserves strictly increasing `row_idx` automatically when the input CSR has no duplicates.
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.n_cols];
        for &c in &self.col_idx {
            col_counts[c as usize] += 1;
        }

        let mut col_ptr = Vec::with_capacity(self.n_cols + 1);
        let mut total = 0usize;
        col_ptr.push(0);
        for &c in &col_counts {
            total += c;
            col_ptr.push(total);
        }

        let mut next = col_ptr[..self.n_cols].to_vec();
        let mut row_idx = vec![0u32; total];
        let mut values = vec![0.0f64; total];

        for i in 0..self.n_rows {
            let start = self.row_ptr[i];
            let end = self.row_ptr[i + 1];
            let i_u32 = i as u32;
            for k in start..end {
                let c = self.col_idx[k] as usize;
                let dst = next[c];
                row_idx[dst] = i_u32;
                values[dst] = self.values[k];
                next[c] = dst + 1;
            }
        }

        CscMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Computes `y = A * x` (overwrites `y`).
    pub fn mul_vec(&self, x: &[f64], y: &mut [f64]) {
        assert_eq!(x.len(), self.n_cols);
        assert_eq!(y.len(), self.n_rows);
        for (i, yi) in y.iter_mut().enumerate() {
            let (cols, vals) = self.row(i);
            let mut sum = 0.0;
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                sum += v * x[c as usize];
            }
            *yi = sum;
        }
    }

    /// Computes `x = A^T * y` (overwrites `x`).
    pub fn mul_transpose_vec(&self, y: &[f64], x: &mut [f64]) {
        assert_eq!(y.len(), self.n_rows);
        assert_eq!(x.len(), self.n_cols);
        x.fill(0.0);
        for (i, &yi) in y.iter().enumerate() {
            if yi == 0.0 {
                continue;
            }
            let (cols, vals) = self.row(i);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                x[c as usize] += v * yi;
            }
        }
    }

    /// Validates structural invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        if self.row_ptr.len() != self.n_rows + 1 {
            return Err(CoreError::DimensionMismatch {
                context: "CsrMatrix::row_ptr",
                expected: self.n_rows + 1,
                actual: self.row_ptr.len(),
            });
        }
        if self.col_idx.len() != self.values.len() {
            return Err(CoreError::DimensionMismatch {
                context: "CsrMatrix::values vs col_idx",
                expected: self.col_idx.len(),
                actual: self.values.len(),
            });
        }
        if self.row_ptr[0] != 0 || self.row_ptr[self.n_rows] != self.col_idx.len() {
            return Err(CoreError::InvalidMatrix {
                reason: "row_ptr endpoints do not match 0..nnz",
            });
        }
        for w in self.row_ptr.windows(2) {
            if w[0] > w[1] {
                return Err(CoreError::InvalidMatrix {
                    reason: "row_ptr is not monotonically non-decreasing",
                });
            }
        }
        for &c in &self.col_idx {
            if (c as usize) >= self.n_cols {
                return Err(CoreError::IndexOutOfBounds {
                    context: "CsrMatrix::col_idx",
                    index: c as usize,
                    limit: self.n_cols,
                });
            }
        }
        for &v in &self.values {
            if !v.is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "matrix contains non-finite value",
                });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn triplets_dedup_cancel_and_roundtrip_csc_csr() {
        let triplets = vec![
            Triplet::new(2, 0, 1.5),
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 0, 3.0),  // duplicate -> 5.0
            Triplet::new(1, 2, 4.0),
            Triplet::new(1, 2, -4.0), // cancels to 0.0 -> dropped
            Triplet::new(2, 3, -2.5),
            Triplet::new(0, 3, 1.0),
        ];
        let csc = CscMatrix::from_triplets(3, 4, &triplets).unwrap();
        assert!(csc.is_sorted_and_unique());
        assert_eq!(csc.nnz(), 4);
        assert_eq!(csc.get(0, 0), 5.0);
        assert_eq!(csc.get(2, 0), 1.5);
        assert_eq!(csc.get(1, 2), 0.0);
        assert_eq!(csc.get(2, 3), -2.5);

        let csr = csc.to_csr();
        assert!(csr.is_sorted_and_unique());
        assert_eq!(csr.nnz(), 4);
        assert_eq!(csr.get(0, 0), 5.0);
        assert_eq!(csr.get(2, 0), 1.5);
        assert_eq!(csr.get(2, 3), -2.5);

        let csc2 = csr.to_csc();
        assert_eq!(csc, csc2);

        let csr_direct = CsrMatrix::from_triplets(3, 4, &triplets).unwrap();
        assert_eq!(csr, csr_direct);
    }

    #[test]
    fn spmv_and_spmtv_agree_between_csc_and_csr() {
        let triplets = vec![
            Triplet::new(0, 0, 2.0),
            Triplet::new(0, 2, -1.0),
            Triplet::new(1, 1, 3.0),
            Triplet::new(1, 2, 0.5),
            Triplet::new(2, 0, -4.0),
            Triplet::new(2, 3, 2.0),
        ];
        let csc = CscMatrix::from_triplets(3, 4, &triplets).unwrap();
        let csr = csc.to_csr();

        let x = [1.0, -2.0, 4.0, 0.5];
        let mut y_csc = [0.0; 3];
        let mut y_csr = [0.0; 3];
        csc.mul_vec(&x, &mut y_csc);
        csr.mul_vec(&x, &mut y_csr);
        assert_eq!(y_csc, [-2.0, -4.0, -3.0]);
        assert_eq!(y_csc, y_csr);

        let y = [2.0, -1.0, 3.0];
        let mut xt_csc = [0.0; 4];
        let mut xt_csr = [0.0; 4];
        csc.mul_transpose_vec(&y, &mut xt_csc);
        csr.mul_transpose_vec(&y, &mut xt_csr);
        assert_eq!(xt_csc, [-8.0, -3.0, -2.5, 6.0]);
        assert_eq!(xt_csc, xt_csr);
    }

    #[test]
    fn empty_matrix_conversions() {
        let csc = CscMatrix::zeros(5, 3);
        let csr = csc.to_csr();
        assert_eq!(csr.nnz(), 0);
        assert_eq!(csr.to_csc(), csc);
    }

    #[test]
    fn triplets_reject_non_finite_and_overflow() {
        assert!(matches!(
            CscMatrix::from_triplets(2, 2, &[Triplet::new(0, 0, f64::NAN)]),
            Err(CoreError::InvalidMatrix { .. })
        ));
        assert!(matches!(
            CscMatrix::from_triplets(2, 2, &[Triplet::new(0, 0, f64::INFINITY)]),
            Err(CoreError::InvalidMatrix { .. })
        ));
        assert!(matches!(
            CscMatrix::from_triplets(
                2,
                2,
                &[Triplet::new(0, 0, f64::MAX), Triplet::new(0, 0, f64::MAX)]
            ),
            Err(CoreError::InvalidMatrix { .. })
        ));
        assert!(matches!(
            CsrMatrix::from_triplets(2, 2, &[Triplet::new(0, 0, f64::NAN)]),
            Err(CoreError::InvalidMatrix { .. })
        ));
        assert!(matches!(
            CsrMatrix::from_triplets(2, 2, &[Triplet::new(0, 0, f64::NEG_INFINITY)]),
            Err(CoreError::InvalidMatrix { .. })
        ));
        assert!(matches!(
            CsrMatrix::from_triplets(
                2,
                2,
                &[Triplet::new(1, 1, f64::MAX), Triplet::new(1, 1, f64::MAX)]
            ),
            Err(CoreError::InvalidMatrix { .. })
        ));
    }
}
