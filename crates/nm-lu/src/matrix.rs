//! Lightweight CSC sparse matrix views, owned test matrices, and basis column specs.

use crate::LuError;

/// Borrowed view of a Compressed Sparse Column (CSC) matrix.
#[derive(Debug, Clone, Copy)]
pub struct CscView<'a> {
    pub m: usize,
    pub n: usize,
    pub col_ptr: &'a [usize],
    pub row_idx: &'a [u32],
    pub values: &'a [f64],
}

impl<'a> CscView<'a> {
    /// Construct a CSC view with explicit dimensions.
    #[inline]
    pub fn new(
        m: usize,
        n: usize,
        col_ptr: &'a [usize],
        row_idx: &'a [u32],
        values: &'a [f64],
    ) -> Result<Self, LuError> {
        let view = Self {
            m,
            n,
            col_ptr,
            row_idx,
            values,
        };
        view.validate()?;
        Ok(view)
    }

    /// Construct a square `m x m` CSC view.
    #[inline]
    pub fn square(
        m: usize,
        col_ptr: &'a [usize],
        row_idx: &'a [u32],
        values: &'a [f64],
    ) -> Result<Self, LuError> {
        Self::new(m, m, col_ptr, row_idx, values)
    }

    /// Validate structural and numeric invariants of the CSC view.
    pub fn validate(&self) -> Result<(), LuError> {
        if self.col_ptr.len() != self.n + 1 {
            return Err(LuError::InvalidDimensions);
        }
        if self.row_idx.len() != self.values.len() {
            return Err(LuError::InvalidDimensions);
        }
        if self.col_ptr[0] != 0 || self.col_ptr[self.n] != self.row_idx.len() {
            return Err(LuError::InvalidDimensions);
        }
        for j in 0..self.n {
            if self.col_ptr[j] > self.col_ptr[j + 1] {
                return Err(LuError::InvalidDimensions);
            }
        }
        for (&r, &v) in self.row_idx.iter().zip(self.values.iter()) {
            if (r as usize) >= self.m {
                return Err(LuError::IndexOutOfBounds);
            }
            if !v.is_finite() {
                return Err(LuError::NonFiniteValue);
            }
        }
        Ok(())
    }

    /// Return the number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Return the row indices and values for column `j`.
    #[inline]
    pub fn col(&self, j: usize) -> (&'a [u32], &'a [f64]) {
        let start = self.col_ptr[j];
        let end = self.col_ptr[j + 1];
        (&self.row_idx[start..end], &self.values[start..end])
    }
}

/// Describes one column of an `m x m` simplex basis extracted from a constraint matrix `A`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BasisCol {
    /// Column `col` taken directly from the constraint matrix `A`.
    Structural(usize),
    /// Logical/slack unit column `coeff * e_row`.
    Unit { row: usize, coeff: f64 },
}

/// Owned CSC matrix for standalone construction, column replacement, and verification.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub m: usize,
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<u32>,
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Build a canonical CSC matrix from `(row, col, value)` triplets.
    /// Duplicate entries at the same `(row, col)` are summed; exact zeros are dropped.
    pub fn from_triplets(m: usize, n: usize, triplets: &[(usize, usize, f64)]) -> Self {
        let mut col_counts = vec![0usize; n];
        for &(r, c, v) in triplets {
            debug_assert!(r < m && c < n);
            if v != 0.0 {
                col_counts[c] += 1;
            }
        }
        let mut col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            col_ptr[j + 1] = col_ptr[j] + col_counts[j];
        }
        let total = col_ptr[n];
        let mut raw_rows = vec![0u32; total];
        let mut raw_vals = vec![0.0f64; total];
        let mut cursor = col_ptr[..n].to_vec();
        for &(r, c, v) in triplets {
            if v != 0.0 {
                let pos = cursor[c];
                raw_rows[pos] = r as u32;
                raw_vals[pos] = v;
                cursor[c] = pos + 1;
            }
        }

        // Sort and deduplicate each column.
        let mut new_col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::with_capacity(total);
        let mut values = Vec::with_capacity(total);
        let mut pairs: Vec<(u32, f64)> = Vec::new();
        for j in 0..n {
            pairs.clear();
            let s = col_ptr[j];
            let e = col_ptr[j + 1];
            for p in s..e {
                pairs.push((raw_rows[p], raw_vals[p]));
            }
            pairs.sort_unstable_by_key(|&(r, _)| r);
            let mut k = 0;
            while k < pairs.len() {
                let r = pairs[k].0;
                let mut sum = pairs[k].1;
                k += 1;
                while k < pairs.len() && pairs[k].0 == r {
                    sum += pairs[k].1;
                    k += 1;
                }
                if sum != 0.0 {
                    row_idx.push(r);
                    values.push(sum);
                }
            }
            new_col_ptr[j + 1] = row_idx.len();
        }

        Self {
            m,
            n,
            col_ptr: new_col_ptr,
            row_idx,
            values,
        }
    }

    /// Build a CSC matrix from row-major dense values (`m * n`).
    pub fn from_dense_row_major(m: usize, n: usize, dense: &[f64]) -> Self {
        assert_eq!(dense.len(), m * n);
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        for j in 0..n {
            for i in 0..m {
                let v = dense[i * n + j];
                if v != 0.0 {
                    row_idx.push(i as u32);
                    values.push(v);
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }
        Self {
            m,
            n,
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Borrow as a validated `CscView`.
    #[inline]
    pub fn as_view(&self) -> CscView<'_> {
        CscView {
            m: self.m,
            n: self.n,
            col_ptr: &self.col_ptr,
            row_idx: &self.row_idx,
            values: &self.values,
        }
    }

    /// Number of stored nonzeros.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Compute `y = B * x`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.n);
        let mut y = vec![0.0; self.m];
        for j in 0..self.n {
            let xj = x[j];
            if xj != 0.0 {
                let s = self.col_ptr[j];
                let e = self.col_ptr[j + 1];
                for p in s..e {
                    y[self.row_idx[p] as usize] += self.values[p] * xj;
                }
            }
        }
        y
    }

    /// Compute `y = B^T * x`.
    pub fn mul_transpose_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.m);
        let mut y = vec![0.0; self.n];
        for j in 0..self.n {
            let s = self.col_ptr[j];
            let e = self.col_ptr[j + 1];
            let mut sum = 0.0;
            for p in s..e {
                sum += self.values[p] * x[self.row_idx[p] as usize];
            }
            y[j] = sum;
        }
        y
    }

    /// Replace column `col` with the sparse column `(new_rows, new_vals)`.
    pub fn replace_col(&mut self, col: usize, new_rows: &[u32], new_vals: &[f64]) {
        assert!(col < self.n);
        assert_eq!(new_rows.len(), new_vals.len());
        let old_s = self.col_ptr[col];
        let old_e = self.col_ptr[col + 1];
        let old_len = old_e - old_s;
        let new_len = new_rows.len();

        let mut rows = Vec::with_capacity(self.row_idx.len() - old_len + new_len);
        let mut vals = Vec::with_capacity(self.values.len() - old_len + new_len);
        rows.extend_from_slice(&self.row_idx[..old_s]);
        rows.extend_from_slice(new_rows);
        rows.extend_from_slice(&self.row_idx[old_e..]);

        vals.extend_from_slice(&self.values[..old_s]);
        vals.extend_from_slice(new_vals);
        vals.extend_from_slice(&self.values[old_e..]);

        let diff = new_len as isize - old_len as isize;
        for j in (col + 1)..=self.n {
            self.col_ptr[j] = (self.col_ptr[j] as isize + diff) as usize;
        }
        self.row_idx = rows;
        self.values = vals;
    }
}
