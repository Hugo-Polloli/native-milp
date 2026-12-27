//! Pure-Rust, zero-dependency gzip/DEFLATE, MPS, and LP parser for native-milp.

pub mod error;
pub mod gzip;
pub mod lp_format;
pub mod mps;

use std::fs;
use std::path::Path;

pub use error::MpsError;
pub use gzip::{crc32, decompress_deflate, decompress_gzip, decompress_gzip_reader, is_gzip, GzipReader};
pub use lp_format::{parse_lp, parse_lp_file};
pub use mps::{parse_mps, parse_mps_bytes, parse_mps_file, parse_mps_fixed};

/// Optimization objective sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjSense {
    Min,
    Max,
}

/// Linear constraint row sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowSense {
    Le,
    Eq,
    Ge,
    Range,
}

/// Variable integrality classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarType {
    Continuous,
    Integer,
    Binary,
}

/// Self-contained MILP/LP problem representation parsed from MPS or LP format.
///
/// Fields map 1-to-1 to `nm-core::MipProblem`:
/// - Objective: `sense` of `col_costs^T x + obj_offset`
/// - Constraints: `row_lower[i] <= (A x)_i <= row_upper[i]` for `i in 0..n_rows`
/// - Variable bounds: `col_lower[j] <= x_j <= col_upper[j]` for `j in 0..n_cols`
/// - Matrix `A` stored in sorted, duplicate-free CSC format (`col_starts`, `row_indices`, `values`).
#[derive(Debug, Clone, PartialEq)]
pub struct MpsProblem {
    pub name: String,
    pub sense: ObjSense,
    pub obj_name: String,
    pub obj_offset: f64,
    pub n_rows: usize,
    pub n_cols: usize,
    pub row_names: Vec<String>,
    pub col_names: Vec<String>,
    pub row_senses: Vec<RowSense>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub rhs: Vec<f64>,
    pub range_vals: Vec<f64>,
    pub col_costs: Vec<f64>,
    pub col_lower: Vec<f64>,
    pub col_upper: Vec<f64>,
    pub var_types: Vec<VarType>,
    pub col_starts: Vec<usize>,
    pub row_indices: Vec<u32>,
    pub values: Vec<f64>,
}

impl MpsProblem {
    /// Number of stored nonzero entries in constraint matrix `A`.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Number of binary variables (`VarType::Binary`).
    pub fn n_binary(&self) -> usize {
        self.var_types
            .iter()
            .filter(|&&t| t == VarType::Binary)
            .count()
    }

    /// Number of general integer variables (`VarType::Integer`, excluding `Binary`).
    pub fn n_general_integer(&self) -> usize {
        self.var_types
            .iter()
            .filter(|&&t| t == VarType::Integer)
            .count()
    }

    /// Total number of integer-constrained variables (`Binary` + `Integer`).
    pub fn n_integer_total(&self) -> usize {
        self.var_types
            .iter()
            .filter(|&&t| t != VarType::Continuous)
            .count()
    }

    /// Converts the CSC constraint matrix into CSR format `(row_starts, col_indices, values)` in O(nnz).
    pub fn to_csr(&self) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
        let mut row_counts = vec![0usize; self.n_rows];
        for &r in &self.row_indices {
            row_counts[r as usize] += 1;
        }
        let mut row_starts = Vec::with_capacity(self.n_rows + 1);
        let mut acc = 0usize;
        row_starts.push(0);
        for &c in &row_counts {
            acc += c;
            row_starts.push(acc);
        }

        let nnz = self.values.len();
        let mut col_indices = vec![0u32; nnz];
        let mut csr_values = vec![0.0f64; nnz];
        let mut next = row_starts[..self.n_rows].to_vec();

        for j in 0..self.n_cols {
            let start = self.col_starts[j];
            let end = self.col_starts[j + 1];
            for k in start..end {
                let r = self.row_indices[k] as usize;
                let dst = next[r];
                col_indices[dst] = j as u32;
                csr_values[dst] = self.values[k];
                next[r] = dst + 1;
            }
        }
        (row_starts, col_indices, csr_values)
    }

    /// Loads an `.mps`, `.mps.gz`, `.lp`, or `.lp.gz` file from disk based on filename extension
    /// (auto-decompressing gzip magic bytes).
    pub fn from_file(path: &Path) -> Result<Self, MpsError> {
        let name_lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let raw = fs::read(path)?;
        let bytes = if is_gzip(&raw) {
            decompress_gzip(&raw)?
        } else {
            raw
        };
        if name_lower.ends_with(".lp") || name_lower.ends_with(".lp.gz") {
            let text = std::str::from_utf8(&bytes).map_err(|e| MpsError::InvalidUtf8 {
                line: 0,
                detail: e.to_string(),
            })?;
            parse_lp(text)
        } else {
            parse_mps_bytes(&bytes)
        }
    }
}

#[cfg(test)]
mod tests;
