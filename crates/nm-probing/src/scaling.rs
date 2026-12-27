//! Matrix scaling for LP and MILP problems:
//! - Ruiz L-infinity iterative equilibration (row and column scaling),
//! - Geometric Mean scaling,
//! - Combined Geometric Mean + Ruiz equilibration, and
//! - Power-of-2 exponent rounding mode (bit-lossless scaling in IEEE 754 float64).
//!
//! Provides exact primal, dual, reduced-cost, objective, and cut unscaling plus
//! before/after dynamic-range and norm-ratio conditioning diagnostics.

use nm_core::{Cut, LpProblem, LpSolution, MipProblem, MipSolution};

/// Matrix scaling algorithm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalingMethod {
    /// Identity scaling (no-op).
    None,
    /// Ruiz iterative L-infinity equilibration (Ruiz 2001).
    Ruiz,
    /// Alternating row/column geometric mean scaling (Fourer 1982).
    Geometric,
    /// Geometric mean passes followed by Ruiz L-infinity equilibration.
    RuizGeometric,
}

/// Configuration for LP/MIP matrix scaling.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingConfig {
    /// Scaling algorithm to apply.
    pub method: ScalingMethod,
    /// Round every scale factor to an exact IEEE 754 power of 2 (bit-lossless mantissa).
    pub pow2_round: bool,
    /// Maximum Ruiz equilibration iterations.
    pub ruiz_max_iters: usize,
    /// Convergence tolerance `max(|1 - ||row||_inf|, |1 - ||col||_inf|) <= ruiz_tol`.
    pub ruiz_tol: f64,
    /// Number of alternating geometric mean row+column passes.
    pub geom_passes: usize,
    /// Also scale objective coefficients by a scalar `obj_scale`.
    pub scale_obj: bool,
    /// For `MipProblem`, keep `col_scale[j] = 1.0` on integral columns to preserve integrality.
    pub preserve_integrality: bool,
    /// Minimum allowed power-of-2 exponent (and corresponding lower clamp `2^min_exp`).
    pub min_exp: i32,
    /// Maximum allowed power-of-2 exponent (and corresponding upper clamp `2^max_exp`).
    pub max_exp: i32,
}

impl Default for ScalingConfig {
    fn default() -> Self {
        Self::ruiz_pow2()
    }
}

impl ScalingConfig {
    pub fn none() -> Self {
        Self {
            method: ScalingMethod::None,
            pow2_round: false,
            ruiz_max_iters: 0,
            ruiz_tol: 1e-3,
            geom_passes: 0,
            scale_obj: false,
            preserve_integrality: true,
            min_exp: -40,
            max_exp: 40,
        }
    }

    pub fn ruiz() -> Self {
        Self {
            method: ScalingMethod::Ruiz,
            pow2_round: false,
            ruiz_max_iters: 10,
            ruiz_tol: 1e-3,
            geom_passes: 0,
            scale_obj: false,
            preserve_integrality: true,
            min_exp: -40,
            max_exp: 40,
        }
    }

    pub fn ruiz_pow2() -> Self {
        Self {
            pow2_round: true,
            ..Self::ruiz()
        }
    }

    pub fn geometric() -> Self {
        Self {
            method: ScalingMethod::Geometric,
            pow2_round: false,
            ruiz_max_iters: 0,
            ruiz_tol: 1e-3,
            geom_passes: 3,
            scale_obj: false,
            preserve_integrality: true,
            min_exp: -40,
            max_exp: 40,
        }
    }

    pub fn geometric_pow2() -> Self {
        Self {
            pow2_round: true,
            ..Self::geometric()
        }
    }

    pub fn ruiz_geometric() -> Self {
        Self {
            method: ScalingMethod::RuizGeometric,
            pow2_round: false,
            ruiz_max_iters: 10,
            ruiz_tol: 1e-3,
            geom_passes: 2,
            scale_obj: false,
            preserve_integrality: true,
            min_exp: -40,
            max_exp: 40,
        }
    }

    pub fn ruiz_geometric_pow2() -> Self {
        Self {
            pow2_round: true,
            ..Self::ruiz_geometric()
        }
    }
}

/// Numerical conditioning and dynamic-range metrics of a constraint matrix.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatrixStats {
    pub min_abs_nz: f64,
    pub max_abs_nz: f64,
    /// Global coefficient dynamic range `max(|A_ij|) / min(|A_ij|)`.
    pub dynamic_range: f64,
    /// Worst intra-row dynamic range `max_i (max_j |A_ij| / min_j |A_ij|)`.
    pub max_row_ratio: f64,
    /// Worst intra-column dynamic range `max_j (max_i |A_ij| / min_i |A_ij|)`.
    pub max_col_ratio: f64,
    /// Ratio `max_i ||row_i||_inf / min_{i: nonempty} ||row_i||_inf`.
    pub row_norm_ratio: f64,
    /// Ratio `max_j ||col_j||_inf / min_{j: nonempty} ||col_j||_inf`.
    pub col_norm_ratio: f64,
    /// Dynamic range of finite nonzero RHS values.
    pub rhs_dynamic_range: f64,
    /// Dynamic range of nonzero objective coefficients.
    pub obj_dynamic_range: f64,
}

impl MatrixStats {
    /// Computes dynamic-range and norm-ratio statistics for an `LpProblem`.
    pub fn compute(lp: &LpProblem) -> Self {
        let m = lp.n_rows();
        let n = lp.n_cols();

        let mut min_abs_nz = f64::INFINITY;
        let mut max_abs_nz = 0.0_f64;

        let mut row_min = vec![f64::INFINITY; m];
        let mut row_max = vec![0.0_f64; m];
        let mut max_col_ratio = 1.0_f64;
        let mut min_col_norm = f64::INFINITY;
        let mut max_col_norm = 0.0_f64;

        for j in 0..n {
            let (rows, vals) = lp.csc.col(j);
            let mut c_min = f64::INFINITY;
            let mut c_max = 0.0_f64;
            for (&r_u32, &v) in rows.iter().zip(vals.iter()) {
                let av = v.abs();
                if av == 0.0 {
                    continue;
                }
                let r = r_u32 as usize;
                min_abs_nz = min_abs_nz.min(av);
                max_abs_nz = max_abs_nz.max(av);
                c_min = c_min.min(av);
                c_max = c_max.max(av);
                row_min[r] = row_min[r].min(av);
                row_max[r] = row_max[r].max(av);
            }
            if c_max > 0.0 {
                max_col_ratio = max_col_ratio.max(c_max / c_min);
                min_col_norm = min_col_norm.min(c_max);
                max_col_norm = max_col_norm.max(c_max);
            }
        }

        let mut max_row_ratio = 1.0_f64;
        let mut min_row_norm = f64::INFINITY;
        let mut max_row_norm = 0.0_f64;
        for i in 0..m {
            if row_max[i] > 0.0 {
                max_row_ratio = max_row_ratio.max(row_max[i] / row_min[i]);
                min_row_norm = min_row_norm.min(row_max[i]);
                max_row_norm = max_row_norm.max(row_max[i]);
            }
        }

        let dynamic_range = if max_abs_nz > 0.0 && min_abs_nz.is_finite() {
            max_abs_nz / min_abs_nz
        } else {
            min_abs_nz = 0.0;
            1.0
        };
        let row_norm_ratio = if max_row_norm > 0.0 && min_row_norm.is_finite() {
            max_row_norm / min_row_norm
        } else {
            1.0
        };
        let col_norm_ratio = if max_col_norm > 0.0 && min_col_norm.is_finite() {
            max_col_norm / min_col_norm
        } else {
            1.0
        };

        let rhs_dynamic_range = slice_dynamic_range(&lp.rhs);
        let obj_dynamic_range = slice_dynamic_range(&lp.obj);

        Self {
            min_abs_nz,
            max_abs_nz,
            dynamic_range,
            max_row_ratio,
            max_col_ratio,
            row_norm_ratio,
            col_norm_ratio,
            rhs_dynamic_range,
            obj_dynamic_range,
        }
    }
}

fn slice_dynamic_range(vals: &[f64]) -> f64 {
    let mut lo = f64::INFINITY;
    let mut hi = 0.0_f64;
    for &v in vals {
        let av = v.abs();
        if av > 0.0 && av.is_finite() {
            lo = lo.min(av);
            hi = hi.max(av);
        }
    }
    if hi > 0.0 && lo.is_finite() {
        hi / lo
    } else {
        1.0
    }
}

/// Before/after matrix conditioning report from computing scaling factors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalingReport {
    pub before: MatrixStats,
    pub after: MatrixStats,
    pub iterations: usize,
    /// Factor by which global dynamic range improved (`before.dynamic_range / after.dynamic_range`).
    pub dynamic_range_improvement: f64,
    pub is_pow2_exact: bool,
}

/// Rounds positive finite `val` to the nearest exact IEEE 754 power of 2 in log space
/// (`2^round(log2(val))`), clamped to `[2^min_exp, 2^max_exp]`.
///
/// Multiplying or dividing any normal `f64` by the returned value only adjusts its exponent
/// bits and leaves all 52 mantissa bits untouched (0 ULP rounding error).
#[inline]
pub fn round_pow2(val: f64, min_exp: i32, max_exp: i32) -> f64 {
    if !val.is_finite() || val <= 0.0 {
        return 1.0;
    }
    let exp = val.log2().round() as i32;
    let clamped = exp.clamp(min_exp.max(-1022), max_exp.min(1023));
    pow2_f64(clamped)
}

/// Constructs exact `2^exp` as an IEEE 754 `f64` for `-1022 <= exp <= 1023`.
#[inline]
pub fn pow2_f64(exp: i32) -> f64 {
    let clamped = exp.clamp(-1022, 1023);
    f64::from_bits(((clamped + 1023) as u64) << 52)
}

/// Returns true if `val` is a positive finite exact power of 2 (all 52 mantissa bits zero).
#[inline]
pub fn is_exact_pow2(val: f64) -> bool {
    if !val.is_finite() || val <= 0.0 {
        return false;
    }
    const MANTISSA_MASK: u64 = (1u64 << 52) - 1;
    (val.to_bits() & MANTISSA_MASK) == 0
}

/// Diagonal row/column/objective scaling factors mapping original problem `(A, b, c, l, u)`
/// to scaled problem `(A_hat, b_hat, c_hat, l_hat, u_hat)`:
///
/// - `A_hat = diag(row_scale) * A * diag(col_scale)`
/// - `x = diag(col_scale) * x_hat` (so `l_hat = l / col_scale`, `u_hat = u / col_scale`)
/// - `b_hat = diag(row_scale) * b` (and `range_val_hat = diag(row_scale) * range_val`)
/// - `c_hat = obj_scale * diag(col_scale) * c`, `obj_offset_hat = obj_scale * obj_offset`
/// - `y = (diag(row_scale) / obj_scale) * y_hat`
/// - `rc = rc_hat / (obj_scale * diag(col_scale))`
/// - `obj = obj_hat / obj_scale`
#[derive(Debug, Clone, PartialEq)]
pub struct ScalingFactors {
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub obj_scale: f64,
    pub is_pow2: bool,
}

impl ScalingFactors {
    /// Identity scaling (all factors `1.0`).
    pub fn identity(n_rows: usize, n_cols: usize) -> Self {
        Self {
            row_scale: vec![1.0; n_rows],
            col_scale: vec![1.0; n_cols],
            obj_scale: 1.0,
            is_pow2: true,
        }
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.row_scale.len()
    }

    #[inline]
    pub fn n_cols(&self) -> usize {
        self.col_scale.len()
    }

    /// Computes scaling factors for an `LpProblem` (all columns unlocked) and returns a
    /// before/after conditioning `ScalingReport`.
    pub fn compute_for_lp(lp: &LpProblem, config: &ScalingConfig) -> (Self, ScalingReport) {
        let locked = vec![false; lp.n_cols()];
        Self::compute_internal(lp, &locked, config)
    }

    /// Computes scaling factors for a `MipProblem`.
    /// When `config.preserve_integrality` is `true`, integral columns keep `col_scale[j] = 1.0`
    /// so every integer-feasible solution maps 1-to-1 to an integer-feasible scaled solution.
    pub fn compute_for_mip(mip: &MipProblem, config: &ScalingConfig) -> (Self, ScalingReport) {
        let locked: Vec<bool> = if config.preserve_integrality {
            mip.var_types.iter().map(|t| t.is_integral()).collect()
        } else {
            vec![false; mip.n_cols()]
        };
        Self::compute_internal(&mip.lp, &locked, config)
    }

    fn compute_internal(
        lp: &LpProblem,
        locked_cols: &[bool],
        config: &ScalingConfig,
    ) -> (Self, ScalingReport) {
        let m = lp.n_rows();
        let n = lp.n_cols();
        let before = MatrixStats::compute(lp);

        if config.method == ScalingMethod::None || lp.nnz() == 0 {
            let factors = Self::identity(m, n);
            let report = ScalingReport {
                before,
                after: before,
                iterations: 0,
                dynamic_range_improvement: 1.0,
                is_pow2_exact: true,
            };
            return (factors, report);
        }

        let min_s = pow2_f64(config.min_exp);
        let max_s = pow2_f64(config.max_exp);

        let mut row_scale = vec![1.0_f64; m];
        let mut col_scale = vec![1.0_f64; n];
        let mut cur_vals = lp.csc.values.clone();
        let all_cols_locked = locked_cols.iter().all(|&b| b);

        let mut total_iters = 0usize;

        // Phase 1: Geometric mean scaling passes.
        if matches!(
            config.method,
            ScalingMethod::Geometric | ScalingMethod::RuizGeometric
        ) {
            let mut r_min = vec![f64::INFINITY; m];
            let mut r_max = vec![0.0_f64; m];
            let mut dr = vec![1.0_f64; m];

            for _ in 0..config.geom_passes {
                total_iters += 1;

                // Row geometric mean pass.
                r_min.fill(f64::INFINITY);
                r_max.fill(0.0);
                for j in 0..n {
                    let start = lp.csc.col_ptr[j];
                    let end = lp.csc.col_ptr[j + 1];
                    for k in start..end {
                        let av = cur_vals[k].abs();
                        if av > 0.0 {
                            let r = lp.csc.row_idx[k] as usize;
                            if av < r_min[r] {
                                r_min[r] = av;
                            }
                            if av > r_max[r] {
                                r_max[r] = av;
                            }
                        }
                    }
                }
                for i in 0..m {
                    if r_max[i] > 0.0 && r_min[i].is_finite() {
                        let geom = (r_min[i] * r_max[i]).sqrt();
                        if geom > 0.0 && geom.is_finite() {
                            let new_r = (row_scale[i] / geom).clamp(min_s, max_s);
                            dr[i] = new_r / row_scale[i];
                            row_scale[i] = new_r;
                        } else {
                            dr[i] = 1.0;
                        }
                    } else {
                        dr[i] = 1.0;
                    }
                }
                for j in 0..n {
                    let start = lp.csc.col_ptr[j];
                    let end = lp.csc.col_ptr[j + 1];
                    for k in start..end {
                        let r = lp.csc.row_idx[k] as usize;
                        cur_vals[k] *= dr[r];
                    }
                }

                // Column geometric mean pass.
                if !all_cols_locked {
                    for j in 0..n {
                        if locked_cols[j] {
                            continue;
                        }
                        let start = lp.csc.col_ptr[j];
                        let end = lp.csc.col_ptr[j + 1];
                        let mut c_min = f64::INFINITY;
                        let mut c_max = 0.0_f64;
                        for k in start..end {
                            let av = cur_vals[k].abs();
                            if av > 0.0 {
                                c_min = c_min.min(av);
                                c_max = c_max.max(av);
                            }
                        }
                        if c_max > 0.0 && c_min.is_finite() {
                            let geom = (c_min * c_max).sqrt();
                            if geom > 0.0 && geom.is_finite() {
                                let new_c = (col_scale[j] / geom).clamp(min_s, max_s);
                                let dc = new_c / col_scale[j];
                                col_scale[j] = new_c;
                                for k in start..end {
                                    cur_vals[k] *= dc;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Phase 2: Ruiz L-infinity iterative equilibration.
        if matches!(
            config.method,
            ScalingMethod::Ruiz | ScalingMethod::RuizGeometric
        ) {
            let mut row_inf = vec![0.0_f64; m];
            let mut col_inf = vec![0.0_f64; n];
            let mut dr = vec![1.0_f64; m];
            let mut dc = vec![1.0_f64; n];

            for _ in 0..config.ruiz_max_iters {
                row_inf.fill(0.0);
                col_inf.fill(0.0);
                for j in 0..n {
                    let start = lp.csc.col_ptr[j];
                    let end = lp.csc.col_ptr[j + 1];
                    let mut c_max = 0.0_f64;
                    for k in start..end {
                        let av = cur_vals[k].abs();
                        if av > c_max {
                            c_max = av;
                        }
                        let r = lp.csc.row_idx[k] as usize;
                        if av > row_inf[r] {
                            row_inf[r] = av;
                        }
                    }
                    col_inf[j] = c_max;
                }

                let mut max_err = 0.0_f64;
                for &rn in &row_inf {
                    if rn > 0.0 {
                        max_err = max_err.max((1.0 - rn).abs());
                    }
                }
                if !all_cols_locked {
                    for (j, &cn) in col_inf.iter().enumerate() {
                        if !locked_cols[j] && cn > 0.0 {
                            max_err = max_err.max((1.0 - cn).abs());
                        }
                    }
                }
                if max_err <= config.ruiz_tol {
                    break;
                }

                total_iters += 1;

                for i in 0..m {
                    if row_inf[i] > 0.0 {
                        let step = if all_cols_locked {
                            1.0 / row_inf[i]
                        } else {
                            1.0 / row_inf[i].sqrt()
                        };
                        let new_r = (row_scale[i] * step).clamp(min_s, max_s);
                        dr[i] = new_r / row_scale[i];
                        row_scale[i] = new_r;
                    } else {
                        dr[i] = 1.0;
                    }
                }
                for j in 0..n {
                    if !locked_cols[j] && col_inf[j] > 0.0 {
                        let step = 1.0 / col_inf[j].sqrt();
                        let new_c = (col_scale[j] * step).clamp(min_s, max_s);
                        dc[j] = new_c / col_scale[j];
                        col_scale[j] = new_c;
                    } else {
                        dc[j] = 1.0;
                    }
                }

                for j in 0..n {
                    let cj = dc[j];
                    let start = lp.csc.col_ptr[j];
                    let end = lp.csc.col_ptr[j + 1];
                    for k in start..end {
                        let r = lp.csc.row_idx[k] as usize;
                        cur_vals[k] *= dr[r] * cj;
                    }
                }
            }
        }

        // Optional objective scaling.
        let mut obj_scale = 1.0_f64;
        if config.scale_obj {
            let mut max_obj = 0.0_f64;
            for (j, &c) in lp.obj.iter().enumerate() {
                let sc = (c * col_scale[j]).abs();
                if sc.is_finite() {
                    max_obj = max_obj.max(sc);
                }
            }
            if max_obj > 0.0 {
                obj_scale = (1.0 / max_obj).clamp(min_s, max_s);
            }
        }

        // Power-of-2 exponent rounding mode (exact bit-lossless in IEEE 754 float64).
        if config.pow2_round {
            for r in &mut row_scale {
                *r = round_pow2(*r, config.min_exp, config.max_exp);
            }
            for (j, c) in col_scale.iter_mut().enumerate() {
                if locked_cols[j] {
                    *c = 1.0;
                } else {
                    *c = round_pow2(*c, config.min_exp, config.max_exp);
                }
            }
            obj_scale = round_pow2(obj_scale, config.min_exp, config.max_exp);
        }

        let is_pow2 = is_exact_pow2(obj_scale)
            && row_scale.iter().all(|&r| is_exact_pow2(r))
            && col_scale.iter().all(|&c| is_exact_pow2(c));

        let factors = Self {
            row_scale,
            col_scale,
            obj_scale,
            is_pow2,
        };

        // Evaluate exact post-scaling matrix statistics.
        let scaled_lp = factors.scale_lp(lp);
        let after = MatrixStats::compute(&scaled_lp);
        let dynamic_range_improvement = if after.dynamic_range > 0.0 {
            before.dynamic_range / after.dynamic_range
        } else {
            1.0
        };

        let report = ScalingReport {
            before,
            after,
            iterations: total_iters,
            dynamic_range_improvement,
            is_pow2_exact: is_pow2,
        };
        (factors, report)
    }

    /// Scales an `LpProblem` in place (updating CSC, cached CSR if present, RHS, ranges, bounds,
    /// objective, and objective offset).
    pub fn scale_lp_in_place(&self, lp: &mut LpProblem) {
        assert_eq!(lp.n_rows(), self.row_scale.len());
        assert_eq!(lp.n_cols(), self.col_scale.len());

        let m = lp.n_rows();
        let n = lp.n_cols();

        for j in 0..n {
            let dc = self.col_scale[j];
            let (rows, vals) = lp.csc.col_mut(j);
            for (&r, v) in rows.iter().zip(vals.iter_mut()) {
                *v *= self.row_scale[r as usize] * dc;
            }
        }
        if let Some(ref mut csr) = lp.csr {
            for i in 0..m {
                let dr = self.row_scale[i];
                let (cols, vals) = csr.row_mut(i);
                for (&c, v) in cols.iter().zip(vals.iter_mut()) {
                    *v *= dr * self.col_scale[c as usize];
                }
            }
        }

        for i in 0..m {
            let dr = self.row_scale[i];
            lp.rhs[i] *= dr;
            lp.range_val[i] *= dr;
        }
        for j in 0..n {
            let dc = self.col_scale[j];
            lp.lower[j] /= dc;
            lp.upper[j] /= dc;
            lp.obj[j] *= dc * self.obj_scale;
        }
        lp.obj_offset *= self.obj_scale;
    }

    /// Returns a scaled copy of `lp`.
    pub fn scale_lp(&self, lp: &LpProblem) -> LpProblem {
        let mut out = lp.clone();
        self.scale_lp_in_place(&mut out);
        out
    }

    /// Scales a `MipProblem` in place.
    pub fn scale_mip_in_place(&self, mip: &mut MipProblem) {
        self.scale_lp_in_place(&mut mip.lp);
    }

    /// Returns a scaled copy of `mip`.
    pub fn scale_problem(&self, mip: &MipProblem) -> MipProblem {
        let mut out = mip.clone();
        self.scale_mip_in_place(&mut out);
        out
    }

    /// Alias for `scale_problem`.
    #[inline]
    pub fn scale_mip(&self, mip: &MipProblem) -> MipProblem {
        self.scale_problem(mip)
    }

    /// Maps scaled primal `x_hat` back to original primal `x = diag(col_scale) * x_hat`.
    pub fn unscale_primal(&self, x_scaled: &[f64]) -> Vec<f64> {
        assert_eq!(x_scaled.len(), self.col_scale.len());
        x_scaled
            .iter()
            .zip(self.col_scale.iter())
            .map(|(&xs, &dc)| xs * dc)
            .collect()
    }

    /// Maps original primal `x` into scaled primal `x_hat = x / col_scale`.
    pub fn scale_primal(&self, x_orig: &[f64]) -> Vec<f64> {
        assert_eq!(x_orig.len(), self.col_scale.len());
        x_orig
            .iter()
            .zip(self.col_scale.iter())
            .map(|(&x, &dc)| x / dc)
            .collect()
    }

    /// Maps scaled dual `y_hat` back to original dual `y = (row_scale / obj_scale) * y_hat`.
    pub fn unscale_dual(&self, y_scaled: &[f64]) -> Vec<f64> {
        assert_eq!(y_scaled.len(), self.row_scale.len());
        let inv_obj = 1.0 / self.obj_scale;
        y_scaled
            .iter()
            .zip(self.row_scale.iter())
            .map(|(&ys, &dr)| ys * dr * inv_obj)
            .collect()
    }

    /// Maps original dual `y` into scaled dual `y_hat = (obj_scale / row_scale) * y`.
    pub fn scale_dual(&self, y_orig: &[f64]) -> Vec<f64> {
        assert_eq!(y_orig.len(), self.row_scale.len());
        y_orig
            .iter()
            .zip(self.row_scale.iter())
            .map(|(&y, &dr)| y * self.obj_scale / dr)
            .collect()
    }

    /// Maps scaled reduced costs `rc_hat` back to original reduced costs
    /// `rc_j = rc_hat_j / (col_scale[j] * obj_scale)`.
    pub fn unscale_reduced_costs(&self, rc_scaled: &[f64]) -> Vec<f64> {
        assert_eq!(rc_scaled.len(), self.col_scale.len());
        rc_scaled
            .iter()
            .zip(self.col_scale.iter())
            .map(|(&rcs, &dc)| rcs / (dc * self.obj_scale))
            .collect()
    }

    /// Maps original reduced costs `rc` into scaled reduced costs
    /// `rc_hat_j = rc_j * col_scale[j] * obj_scale`.
    pub fn scale_reduced_costs(&self, rc_orig: &[f64]) -> Vec<f64> {
        assert_eq!(rc_orig.len(), self.col_scale.len());
        rc_orig
            .iter()
            .zip(self.col_scale.iter())
            .map(|(&rc, &dc)| rc * dc * self.obj_scale)
            .collect()
    }

    /// Unscales a scaled objective or dual bound value: `obj = obj_scaled / obj_scale`.
    #[inline]
    pub fn unscale_obj(&self, obj_scaled: f64) -> f64 {
        if obj_scaled.is_finite() {
            obj_scaled / self.obj_scale
        } else {
            obj_scaled
        }
    }

    /// Scales an original objective value: `obj_scaled = obj_orig * obj_scale`.
    #[inline]
    pub fn scale_obj(&self, obj_orig: f64) -> f64 {
        if obj_orig.is_finite() {
            obj_orig * self.obj_scale
        } else {
            obj_orig
        }
    }

    /// Unscales a complete `LpSolution` (primal, dual, reduced costs, objective) back to original space.
    pub fn unscale_lp_solution(&self, sol: &LpSolution) -> LpSolution {
        LpSolution {
            status: sol.status,
            obj: self.unscale_obj(sol.obj),
            primal: if sol.primal.is_empty() {
                Vec::new()
            } else {
                self.unscale_primal(&sol.primal)
            },
            dual: if sol.dual.is_empty() {
                Vec::new()
            } else {
                self.unscale_dual(&sol.dual)
            },
            reduced_costs: if sol.reduced_costs.is_empty() {
                Vec::new()
            } else {
                self.unscale_reduced_costs(&sol.reduced_costs)
            },
            basis: sol.basis.clone(),
            iterations: sol.iterations,
            solve_time_s: sol.solve_time_s,
        }
    }

    /// Unscales a complete `MipSolution` (primal, obj, dual_bound, and consistent gap)
    /// back to original space.
    pub fn unscale_mip_solution(&self, sol: &MipSolution) -> MipSolution {
        let obj = self.unscale_obj(sol.obj);
        let dual_bound = self.unscale_obj(sol.dual_bound);
        let gap = if self.obj_scale != 1.0
            && sol.gap.is_finite()
            && sol.gap > 0.0
            && obj.is_finite()
            && dual_bound.is_finite()
        {
            let diff = (obj - dual_bound).abs();
            if diff <= 1e-12 {
                0.0
            } else {
                diff / obj.abs().max(1e-10)
            }
        } else {
            sol.gap
        };
        MipSolution {
            status: sol.status,
            primal: if sol.primal.is_empty() {
                Vec::new()
            } else {
                self.unscale_primal(&sol.primal)
            },
            obj,
            dual_bound,
            gap,
            nodes: sol.nodes,
            solve_time_s: sol.solve_time_s,
            lp_iters: sol.lp_iters,
        }
    }

    /// Scales a cutting plane from original space `a^T x <= b` to scaled space
    /// `(diag(col_scale) a)^T x_hat <= b`.
    pub fn scale_cut(&self, cut: &Cut) -> Cut {
        let mut out = cut.clone();
        for (&idx, c) in out.indices.iter().zip(out.coeffs.iter_mut()) {
            *c *= self.col_scale[idx as usize];
        }
        out.recompute_norm();
        out
    }

    /// Unscales a cutting plane from scaled space `a_hat^T x_hat <= b` to original space
    /// `(diag(col_scale)^{-1} a_hat)^T x <= b`.
    pub fn unscale_cut(&self, cut: &Cut) -> Cut {
        let mut out = cut.clone();
        for (&idx, c) in out.indices.iter().zip(out.coeffs.iter_mut()) {
            *c /= self.col_scale[idx as usize];
        }
        out.recompute_norm();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, RowSense, Sense, Triplet, VarType, Xoshiro256PlusPlus};

    fn ill_conditioned_lp(sense: Sense) -> LpProblem {
        // Huge 1e12 dynamic range across rows and columns + range row + obj_offset.
        let triplets = vec![
            Triplet::new(0, 0, 1e6),
            Triplet::new(0, 1, 2e-2),
            Triplet::new(0, 2, -5e3),
            Triplet::new(1, 0, 3e-4),
            Triplet::new(1, 1, 4e-6),
            Triplet::new(1, 3, 2e-5),
            Triplet::new(2, 1, 1e5),
            Triplet::new(2, 2, 7e7),
            Triplet::new(2, 3, -3e6),
        ];
        let mut lp = LpProblem {
            name: "ill_cond".into(),
            sense,
            obj_offset: -12.5,
            obj: vec![1e4, -3.5, 2e-2, 500.0],
            lower: vec![-2.0, 0.0, f64::NEG_INFINITY, 1.0],
            upper: vec![5.0, 100.0, 10.0, f64::INFINITY],
            row_sense: vec![RowSense::Le, RowSense::Range, RowSense::Eq],
            rhs: vec![1e5, 1e-4, 4e6],
            range_val: vec![0.0, 5e-4, 0.0],
            csc: CscMatrix::from_triplets(3, 4, &triplets).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        lp.ensure_csr();
        lp
    }

    #[test]
    fn pow2_rounding_is_exact_and_bit_lossless() {
        assert_eq!(round_pow2(1.0, -40, 40), 1.0);
        assert_eq!(round_pow2(1.4, -40, 40), 1.0);
        assert_eq!(round_pow2(1.5, -40, 40), 2.0);
        assert_eq!(round_pow2(0.3, -40, 40), 0.25);
        assert_eq!(round_pow2(0.4, -40, 40), 0.5);
        assert!(is_exact_pow2(round_pow2(12345.6789, -40, 40)));
        assert!(!is_exact_pow2(3.0));

        // Check 0-ULP roundtrip on arbitrary float64 values.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        for _ in 0..1000 {
            let x = rng.gen_range_f64(-1e6, 1e6);
            let s = round_pow2(rng.gen_range_f64(1e-6, 1e6), -40, 40);
            let roundtrip = (x * s) / s;
            assert_eq!(x.to_bits(), roundtrip.to_bits());
        }
    }

    #[test]
    fn ruiz_geometric_and_pow2_exact_primal_dual_kkt_roundtrip() {
        for sense in [Sense::Min, Sense::Max] {
            let lp = ill_conditioned_lp(sense);
            let configs = [
                ScalingConfig::ruiz(),
                ScalingConfig::ruiz_pow2(),
                ScalingConfig::geometric(),
                ScalingConfig::geometric_pow2(),
                ScalingConfig::ruiz_geometric(),
                ScalingConfig::ruiz_geometric_pow2(),
                ScalingConfig {
                    scale_obj: true,
                    ..ScalingConfig::ruiz()
                },
                ScalingConfig {
                    scale_obj: true,
                    ..ScalingConfig::ruiz_pow2()
                },
            ];

            let x_orig = vec![1.25, 3.5, -0.75, 4.0];
            let y_orig = vec![-2.5, 0.75, 1.125];
            let mut aty = vec![0.0; lp.n_cols()];
            lp.csc.mul_transpose_vec(&y_orig, &mut aty);
            let rc_orig: Vec<f64> = lp.obj.iter().zip(aty.iter()).map(|(&c, &a)| c - a).collect();
            let ax_orig = lp.eval_row_activities(&x_orig);
            let obj_orig = lp.eval_obj(&x_orig);

            for cfg in &configs {
                let (sf, report) = ScalingFactors::compute_for_lp(&lp, cfg);
                assert!(
                    report.after.dynamic_range < report.before.dynamic_range,
                    "scaling {:?} should reduce dynamic range: before={}, after={}",
                    cfg.method,
                    report.before.dynamic_range,
                    report.after.dynamic_range
                );
                assert_eq!(report.is_pow2_exact, cfg.pow2_round);

                let scaled_lp = sf.scale_lp(&lp);
                scaled_lp.validate().unwrap();
                // Verify CSR cache was scaled identically to CSC.
                assert_eq!(scaled_lp.csr().unwrap(), &scaled_lp.csc.to_csr());

                let x_hat = sf.scale_primal(&x_orig);
                let y_hat = sf.scale_dual(&y_orig);
                let rc_hat = sf.scale_reduced_costs(&rc_orig);

                // Roundtrip primal, dual, reduced costs to 1e-13 (0 ULP for pow2!).
                let x_back = sf.unscale_primal(&x_hat);
                let y_back = sf.unscale_dual(&y_hat);
                let rc_back = sf.unscale_reduced_costs(&rc_hat);
                for j in 0..lp.n_cols() {
                    if cfg.pow2_round {
                        assert_eq!(x_back[j].to_bits(), x_orig[j].to_bits());
                        assert_eq!(rc_back[j].to_bits(), rc_orig[j].to_bits());
                    } else {
                        assert!((x_back[j] - x_orig[j]).abs() <= 1e-13 * (1.0 + x_orig[j].abs()));
                        assert!((rc_back[j] - rc_orig[j]).abs() <= 1e-13 * (1.0 + rc_orig[j].abs()));
                    }
                }
                for i in 0..lp.n_rows() {
                    if cfg.pow2_round {
                        assert_eq!(y_back[i].to_bits(), y_orig[i].to_bits());
                    } else {
                        assert!((y_back[i] - y_orig[i]).abs() <= 1e-13 * (1.0 + y_orig[i].abs()));
                    }
                }

                // Check scaled objective unscales to original objective.
                let obj_hat = scaled_lp.eval_obj(&x_hat);
                let obj_back = sf.unscale_obj(obj_hat);
                assert!(
                    (obj_back - obj_orig).abs() <= 1e-13 * (1.0 + obj_orig.abs()),
                    "obj mismatch: {obj_back} vs {obj_orig}"
                );

                // Check scaled row activities: (A_hat x_hat)_i / r_i == (A x)_i.
                let ax_hat = scaled_lp.eval_row_activities(&x_hat);
                for i in 0..lp.n_rows() {
                    let act_back = ax_hat[i] / sf.row_scale[i];
                    assert!(
                        (act_back - ax_orig[i]).abs() <= 1e-12 * (1.0 + ax_orig[i].abs()),
                        "row {i} act mismatch: {act_back} vs {}",
                        ax_orig[i]
                    );
                }

                // Check dual relation in scaled space: c_hat - A_hat^T y_hat == rc_hat!
                let mut a_hat_t_y = vec![0.0; lp.n_cols()];
                scaled_lp.csc.mul_transpose_vec(&y_hat, &mut a_hat_t_y);
                for j in 0..lp.n_cols() {
                    let lhs = scaled_lp.obj[j] - a_hat_t_y[j];
                    assert!(
                        (lhs - rc_hat[j]).abs() <= 1e-12 * (1.0 + lhs.abs() + rc_hat[j].abs()),
                        "dual KKT mismatch col {j}: {lhs} vs {}",
                        rc_hat[j]
                    );
                }
            }
        }
    }

    #[test]
    fn mip_scaling_preserves_integrality_by_default() {
        let lp = ill_conditioned_lp(Sense::Min);
        let mip = MipProblem::new(
            lp,
            vec![
                VarType::Binary,
                VarType::Integer,
                VarType::Continuous,
                VarType::Continuous,
            ],
        )
        .unwrap();
        let cfg = ScalingConfig::ruiz_pow2();
        let (sf, _report) = ScalingFactors::compute_for_mip(&mip, &cfg);
        assert_eq!(sf.col_scale[0], 1.0);
        assert_eq!(sf.col_scale[1], 1.0);
        let scaled = sf.scale_problem(&mip);
        assert_eq!(scaled.lp.lower[0], mip.lp.lower[0]);
        assert_eq!(scaled.lp.upper[0], mip.lp.upper[0]);
        assert_eq!(scaled.lp.lower[1], mip.lp.lower[1]);
        assert_eq!(scaled.lp.upper[1], mip.lp.upper[1]);
    }
}
