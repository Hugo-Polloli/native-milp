//! Power-of-2 Ruiz matrix equilibration for numerically well-conditioned LP solves.
//!
//! Because every row and column scale factor is an exact power of 2, scaling and
//! unscaling preserve IEEE-754 mantissa bits with zero rounding loss.

use nm_core::CscMatrix;

const MAX_EQUIL_ITERS: usize = 8;
const MIN_SCALE_EXP: i32 = -20;
const MAX_SCALE_EXP: i32 = 20;

/// Diagonal power-of-2 row and column scaling factors: `A' = diag(row_scale) * A * diag(col_scale)`.
#[derive(Debug, Clone)]
pub struct ScalingFactors {
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub active: bool,
}

#[inline]
fn round_to_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log2().round() as i32;
    let clamped = exp.clamp(MIN_SCALE_EXP, MAX_SCALE_EXP);
    2.0f64.powi(clamped)
}

impl ScalingFactors {
    /// Identity (no-op) scaling.
    pub fn identity(n_rows: usize, n_cols: usize) -> Self {
        Self {
            row_scale: vec![1.0; n_rows],
            col_scale: vec![1.0; n_cols],
            active: false,
        }
    }

    /// Computes power-of-2 Ruiz equilibration scaling for `csc`.
    /// Returns identity scaling if the matrix is already well-scaled.
    pub fn compute_ruiz(csc: &CscMatrix) -> Self {
        let m = csc.n_rows;
        let n = csc.n_cols;
        if m == 0 || n == 0 || csc.nnz() == 0 {
            return Self::identity(m, n);
        }

        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0f64;
        for &v in &csc.values {
            let av = v.abs();
            if av > 0.0 {
                if av < min_abs {
                    min_abs = av;
                }
                if av > max_abs {
                    max_abs = av;
                }
            }
        }
        // Skip scaling if coefficients are already nicely ranged.
        if max_abs <= 1e2 && min_abs >= 1e-2 && (max_abs / min_abs) <= 1e2 {
            return Self::identity(m, n);
        }

        let mut row_scale = vec![1.0f64; m];
        let mut col_scale = vec![1.0f64; n];
        let mut row_max = vec![0.0f64; m];
        let mut col_max = vec![0.0f64; n];

        for _ in 0..MAX_EQUIL_ITERS {
            row_max.fill(0.0);
            col_max.fill(0.0);

            for j in 0..n {
                let cs = col_scale[j];
                let (rows, vals) = csc.col(j);
                let mut cmax = 0.0f64;
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    let ru = r as usize;
                    let av = (v * row_scale[ru] * cs).abs();
                    if av > cmax {
                        cmax = av;
                    }
                    if av > row_max[ru] {
                        row_max[ru] = av;
                    }
                }
                col_max[j] = cmax;
            }

            let mut max_ratio = 1.0f64;
            for &rm in &row_max {
                if rm > 0.0 {
                    let r = rm.max(1.0 / rm);
                    if r > max_ratio {
                        max_ratio = r;
                    }
                }
            }
            for &cm in &col_max {
                if cm > 0.0 {
                    let r = cm.max(1.0 / cm);
                    if r > max_ratio {
                        max_ratio = r;
                    }
                }
            }
            if max_ratio <= 2.0 {
                break;
            }

            for i in 0..m {
                if row_max[i] > 0.0 {
                    let f = round_to_pow2(1.0 / row_max[i].sqrt());
                    row_scale[i] = round_to_pow2(row_scale[i] * f);
                }
            }
            for j in 0..n {
                if col_max[j] > 0.0 {
                    let f = round_to_pow2(1.0 / col_max[j].sqrt());
                    col_scale[j] = round_to_pow2(col_scale[j] * f);
                }
            }
        }

        let active = row_scale.iter().any(|&s| s != 1.0) || col_scale.iter().any(|&s| s != 1.0);
        Self {
            row_scale,
            col_scale,
            active,
        }
    }

    /// Produces the scaled CSC matrix `A' = diag(row_scale) * A * diag(col_scale)`.
    pub fn scale_csc(&self, csc: &CscMatrix) -> CscMatrix {
        if !self.active {
            return csc.clone();
        }
        let mut values = Vec::with_capacity(csc.values.len());
        for j in 0..csc.n_cols {
            let cs = self.col_scale[j];
            let (rows, vals) = csc.col(j);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                values.push(v * self.row_scale[r as usize] * cs);
            }
        }
        CscMatrix {
            n_rows: csc.n_rows,
            n_cols: csc.n_cols,
            col_ptr: csc.col_ptr.clone(),
            row_idx: csc.row_idx.clone(),
            values,
        }
    }
}
