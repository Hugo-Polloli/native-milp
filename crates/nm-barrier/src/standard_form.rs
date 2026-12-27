//! Conversion between `nm_core::LpProblem` and canonical interior-point standard form,
//! with native finite upper bounds, fixed-variable elimination, empty-row removal,
//! and Ruiz equilibration scaling.

use nm_core::{CscMatrix, CsrMatrix, LpProblem, LpStatus, Sense, Triplet};

/// Variable bound classification in canonical standard form.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StdVarKind {
    /// `0 <= x < +inf`
    LowerOnly = 0,
    /// `0 <= x <= u` with finite `u > 0`
    Boxed = 1,
    /// `-inf < x < +inf`
    Free = 2,
}

/// How an original structural variable `j` maps to the standard-form problem.
#[derive(Debug, Clone, Copy)]
pub enum OrigColMap {
    /// Fixed at `val` (`lower == upper`), eliminated from standard form.
    Fixed { val: f64 },
    /// Shifted lower-bounded or boxed: `x_orig = shift + x_std`.
    Shifted { std_col: usize, shift: f64 },
    /// Upper-only flipped and shifted: `x_orig = shift - x_std`.
    Flipped { std_col: usize, shift: f64 },
    /// Free variable: `x_orig = x_std`.
    Free { std_col: usize },
}

/// How an original constraint row `i` maps to the standard-form problem.
#[derive(Debug, Clone, Copy)]
pub enum OrigRowMap {
    /// Dropped because row was empty or double-unbounded; dual is always 0.
    Dropped,
    /// Active equality row mapped to standard-form row `std_row`.
    Active { std_row: usize },
}

/// Canonical interior-point LP in minimization form:
///
/// ```text
/// min   c^T x + const_offset
/// s.t.  A x = b
///       0 <= x_j              (LowerOnly)
///       0 <= x_j <= u_j       (Boxed, finite u_j > 0)
///       x_j free              (Free)
/// ```
///
/// Stored both unscaled (for exact residual and duality checks) and Ruiz-equilibrated
/// (`a_csc`, `a_csr`, `b`, `c`, `u`) for numerically stable interior-point iterations.
#[derive(Debug, Clone)]
pub struct StandardForm {
    pub orig_n_rows: usize,
    pub orig_n_cols: usize,
    pub orig_sense: Sense,
    pub orig_obj_offset: f64,

    /// Standard-form dimensions (`m` rows, `n` columns including row slacks).
    pub m: usize,
    pub n: usize,
    /// Number of standard-form columns that come from original structural variables
    /// (the remaining `n_struct_std..n` are row slack/surplus/range variables).
    pub n_struct_std: usize,

    /// Unscaled standard-form data (minimization sense).
    pub raw_csc: CscMatrix,
    pub raw_csr: CsrMatrix,
    pub raw_b: Vec<f64>,
    pub raw_c: Vec<f64>,
    pub raw_u: Vec<f64>,
    pub var_kind: Vec<StdVarKind>,
    pub const_offset: f64,

    /// Ruiz-equilibrated standard-form data:
    /// `A_s = D_r * A_raw * D_c`, `x_s = D_c^{-1} x_raw`, `u_s = D_c^{-1} u_raw`,
    /// `b_s = D_r * b_raw`, `c_s = c_scale * D_c * c_raw`.
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub c_scale: f64,
    pub b_scale: f64,
    pub csc: CscMatrix,
    pub csr: CsrMatrix,
    pub b: Vec<f64>,
    pub c: Vec<f64>,
    pub u: Vec<f64>,

    /// Reconstruction maps back to `LpProblem`.
    pub col_map: Vec<OrigColMap>,
    pub row_map: Vec<OrigRowMap>,
    /// For each standard-form row `r`, the original row index.
    pub std_to_orig_row: Vec<usize>,
}

/// Immediate outcome when preprocessing detects trivial optimality, infeasibility,
/// or unboundedness before running IPM iterations.
#[derive(Debug, Clone)]
pub enum BuildOutcome {
    Standard(StandardForm),
    Trivial {
        status: LpStatus,
        primal: Vec<f64>,
        dual: Vec<f64>,
        reduced_costs: Vec<f64>,
        obj: f64,
    },
}

const FIXED_TOL: f64 = 1e-12;
const FEAS_CHECK_TOL: f64 = 1e-8;

impl StandardForm {
    /// Converts `lp` into canonical scaled + unscaled standard form.
    /// Returns `BuildOutcome::Trivial` if preprocessing immediately resolves the LP.
    pub fn build(lp: &LpProblem, enable_scaling: bool) -> Result<BuildOutcome, LpStatus> {
        Self::build_internal(lp, enable_scaling, true)
    }

    /// Faster internal builder for IPM that skips constructing unused CSR copies.
    pub(crate) fn build_for_ipm(
        lp: &LpProblem,
        enable_scaling: bool,
    ) -> Result<BuildOutcome, LpStatus> {
        Self::build_internal(lp, enable_scaling, false)
    }

    fn build_internal(
        lp: &LpProblem,
        enable_scaling: bool,
        build_csr: bool,
    ) -> Result<BuildOutcome, LpStatus> {
        if lp.validate().is_err() {
            return Err(LpStatus::NumericalError);
        }

        let orig_m = lp.n_rows();
        let orig_n = lp.n_cols();
        let sense_sign = lp.sense.sign();

        // 1. Classify structural variables and accumulate fixed-var shifts into row bounds.
        let mut col_map = Vec::with_capacity(orig_n);
        let mut raw_c: Vec<f64> = Vec::with_capacity(orig_n + orig_m);
        let mut raw_u: Vec<f64> = Vec::with_capacity(orig_n + orig_m);
        let mut var_kind: Vec<StdVarKind> = Vec::with_capacity(orig_n + orig_m);
        let mut const_offset = sense_sign * lp.obj_offset;

        // Track RHS shift per original row: `row_shift[i] = sum_j a_{ij} * shift_j`
        let mut row_shift = vec![0.0f64; orig_m];

        for j in 0..orig_n {
            let l = lp.lower[j];
            let u = lp.upper[j];
            if l > u + FEAS_CHECK_TOL {
                return Ok(BuildOutcome::Trivial {
                    status: LpStatus::Infeasible,
                    primal: Vec::new(),
                    dual: Vec::new(),
                    reduced_costs: Vec::new(),
                    obj: f64::NAN,
                });
            }
            let cj = sense_sign * lp.obj[j];
            let (rows, vals) = lp.csc.col(j);

            if l.is_finite() && u.is_finite() && (u - l).abs() <= FIXED_TOL {
                let val = 0.5 * (l + u);
                col_map.push(OrigColMap::Fixed { val });
                const_offset += cj * val;
                if val != 0.0 {
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        row_shift[r as usize] += v * val;
                    }
                }
            } else if l.is_finite() && u.is_finite() {
                let std_col = raw_c.len();
                col_map.push(OrigColMap::Shifted { std_col, shift: l });
                raw_c.push(cj);
                raw_u.push(u - l);
                var_kind.push(StdVarKind::Boxed);
                const_offset += cj * l;
                if l != 0.0 {
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        row_shift[r as usize] += v * l;
                    }
                }
            } else if l.is_finite() {
                let std_col = raw_c.len();
                col_map.push(OrigColMap::Shifted { std_col, shift: l });
                raw_c.push(cj);
                raw_u.push(f64::INFINITY);
                var_kind.push(StdVarKind::LowerOnly);
                const_offset += cj * l;
                if l != 0.0 {
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        row_shift[r as usize] += v * l;
                    }
                }
            } else if u.is_finite() {
                // x_orig = u - x_std, x_std >= 0
                let std_col = raw_c.len();
                col_map.push(OrigColMap::Flipped { std_col, shift: u });
                raw_c.push(-cj);
                raw_u.push(f64::INFINITY);
                var_kind.push(StdVarKind::LowerOnly);
                const_offset += cj * u;
                if u != 0.0 {
                    for (&r, &v) in rows.iter().zip(vals.iter()) {
                        row_shift[r as usize] += v * u;
                    }
                }
            } else {
                let std_col = raw_c.len();
                col_map.push(OrigColMap::Free { std_col });
                raw_c.push(cj);
                raw_u.push(f64::INFINITY);
                var_kind.push(StdVarKind::Free);
            }
        }

        let n_struct_std = raw_c.len();

        // Count active nonzeros per original row after fixing variables.
        let mut active_row_nnz = vec![0usize; orig_m];
        for (j, cm) in col_map.iter().enumerate() {
            if matches!(cm, OrigColMap::Fixed { .. }) {
                continue;
            }
            let (rows, _) = lp.csc.col(j);
            for &r in rows {
                active_row_nnz[r as usize] += 1;
            }
        }

        // 2. Classify rows, check empty rows, and create row slack/surplus/range columns.
        let mut row_map = Vec::with_capacity(orig_m);
        let mut std_to_orig_row = Vec::with_capacity(orig_m);
        let mut raw_b: Vec<f64> = Vec::with_capacity(orig_m);
        let mut slack_triplets: Vec<Triplet> = Vec::with_capacity(orig_m);

        for i in 0..orig_m {
            let (lhs_orig, rhs_orig) = lp.row_bounds(i);
            if lhs_orig > rhs_orig + FEAS_CHECK_TOL {
                return Ok(BuildOutcome::Trivial {
                    status: LpStatus::Infeasible,
                    primal: Vec::new(),
                    dual: Vec::new(),
                    reduced_costs: Vec::new(),
                    obj: f64::NAN,
                });
            }
            let lhs = if lhs_orig.is_finite() {
                lhs_orig - row_shift[i]
            } else {
                f64::NEG_INFINITY
            };
            let rhs = if rhs_orig.is_finite() {
                rhs_orig - row_shift[i]
            } else {
                f64::INFINITY
            };

            // Double-unbounded row is redundant.
            if !lhs.is_finite() && !rhs.is_finite() {
                row_map.push(OrigRowMap::Dropped);
                continue;
            }

            // Empty row after fixed-variable elimination.
            if active_row_nnz[i] == 0 {
                let scale = 1.0 + lhs_orig.abs().min(1e30) * 0.0
                    + row_shift[i].abs();
                let tol = FEAS_CHECK_TOL * scale;
                let lo_ok = !lhs.is_finite() || lhs <= tol;
                let hi_ok = !rhs.is_finite() || rhs >= -tol;
                if !lo_ok || !hi_ok {
                    return Ok(BuildOutcome::Trivial {
                        status: LpStatus::Infeasible,
                        primal: Vec::new(),
                        dual: Vec::new(),
                        reduced_costs: Vec::new(),
                        obj: f64::NAN,
                    });
                }
                row_map.push(OrigRowMap::Dropped);
                continue;
            }

            let std_row = raw_b.len();
            row_map.push(OrigRowMap::Active { std_row });
            std_to_orig_row.push(i);

            if lhs.is_finite() && rhs.is_finite() {
                if (rhs - lhs).abs() <= FIXED_TOL {
                    // Equality: a^T x = rhs
                    raw_b.push(0.5 * (lhs + rhs));
                } else {
                    // Range: a^T x + s = rhs, 0 <= s <= rhs - lhs
                    let s_col = raw_c.len();
                    raw_c.push(0.0);
                    raw_u.push(rhs - lhs);
                    var_kind.push(StdVarKind::Boxed);
                    slack_triplets.push(Triplet::new(std_row as u32, s_col as u32, 1.0));
                    raw_b.push(rhs);
                }
            } else if rhs.is_finite() {
                // Le: a^T x + s = rhs, s >= 0
                let s_col = raw_c.len();
                raw_c.push(0.0);
                raw_u.push(f64::INFINITY);
                var_kind.push(StdVarKind::LowerOnly);
                slack_triplets.push(Triplet::new(std_row as u32, s_col as u32, 1.0));
                raw_b.push(rhs);
            } else {
                // Ge: a^T x - s = lhs, s >= 0
                let s_col = raw_c.len();
                raw_c.push(0.0);
                raw_u.push(f64::INFINITY);
                var_kind.push(StdVarKind::LowerOnly);
                slack_triplets.push(Triplet::new(std_row as u32, s_col as u32, -1.0));
                raw_b.push(lhs);
            }
        }

        let m = raw_b.len();
        let n = raw_c.len();

        // 3. Handle trivial zero-row problem directly.
        if m == 0 {
            let mut x_std = vec![0.0f64; n];
            for j in 0..n {
                let cj = raw_c[j];
                match var_kind[j] {
                    StdVarKind::LowerOnly => {
                        if cj < -1e-9 {
                            return Ok(BuildOutcome::Trivial {
                                status: LpStatus::Unbounded,
                                primal: Vec::new(),
                                dual: Vec::new(),
                                reduced_costs: Vec::new(),
                                obj: f64::NAN,
                            });
                        }
                        x_std[j] = 0.0;
                    }
                    StdVarKind::Boxed => {
                        x_std[j] = if cj < 0.0 { raw_u[j] } else { 0.0 };
                    }
                    StdVarKind::Free => {
                        if cj.abs() > 1e-9 {
                            return Ok(BuildOutcome::Trivial {
                                status: LpStatus::Unbounded,
                                primal: Vec::new(),
                                dual: Vec::new(),
                                reduced_costs: Vec::new(),
                                obj: f64::NAN,
                            });
                        }
                        x_std[j] = 0.0;
                    }
                }
            }
            let primal = recover_primal_from_map(&col_map, &x_std);
            let dual = vec![0.0; orig_m];
            let reduced_costs = lp.obj.clone();
            let obj = lp.eval_obj(&primal);
            return Ok(BuildOutcome::Trivial {
                status: LpStatus::Optimal,
                primal,
                dual,
                reduced_costs,
                obj,
            });
        }

        // 4. Assemble unscaled standard-form CSC matrix.
        let mut triplets = Vec::with_capacity(lp.nnz() + slack_triplets.len());
        for (j, cm) in col_map.iter().enumerate() {
            let (std_col, col_sign) = match *cm {
                OrigColMap::Fixed { .. } => continue,
                OrigColMap::Shifted { std_col, .. } | OrigColMap::Free { std_col } => {
                    (std_col as u32, 1.0)
                }
                OrigColMap::Flipped { std_col, .. } => (std_col as u32, -1.0),
            };
            let (rows, vals) = lp.csc.col(j);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                if let OrigRowMap::Active { std_row } = row_map[r as usize] {
                    triplets.push(Triplet::new(std_row as u32, std_col, col_sign * v));
                }
            }
        }
        triplets.extend_from_slice(&slack_triplets);

        let raw_csc = CscMatrix::from_triplets(m, n, &triplets).map_err(|_| LpStatus::NumericalError)?;
        let raw_csr = if build_csr {
            raw_csc.to_csr()
        } else {
            CsrMatrix::zeros(0, 0)
        };

        // 5. Ruiz L_inf equilibration scaling (with power-of-two rounding for clean FP behavior).
        let (row_scale, col_scale, c_scale, b_scale, csc, csr, b, c, u) = if enable_scaling {
            ruiz_scale(&raw_csc, &raw_b, &raw_c, &raw_u, &var_kind, build_csr)
        } else {
            (
                vec![1.0; m],
                vec![1.0; n],
                1.0,
                1.0,
                raw_csc.clone(),
                raw_csr.clone(),
                raw_b.clone(),
                raw_c.clone(),
                raw_u.clone(),
            )
        };

        Ok(BuildOutcome::Standard(Self {
            orig_n_rows: orig_m,
            orig_n_cols: orig_n,
            orig_sense: lp.sense,
            orig_obj_offset: lp.obj_offset,
            m,
            n,
            n_struct_std,
            raw_csc,
            raw_csr,
            raw_b,
            raw_c,
            raw_u,
            var_kind,
            const_offset,
            row_scale,
            col_scale,
            c_scale,
            b_scale,
            csc,
            csr,
            b,
            c,
            u,
            col_map,
            row_map,
            std_to_orig_row,
        }))
    }

    /// Unscales a scaled standard-form primal-dual point `(x_s, s_s, y_s, z_s, w_s)`
    /// back into unscaled standard-form coordinates `(x, s, y, z, w)`.
    pub fn unscale_std(
        &self,
        x_s: &[f64],
        s_s: &[f64],
        y_s: &[f64],
        z_s: &[f64],
        w_s: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0; self.n];
        let mut s = vec![0.0; self.n];
        let mut y = vec![0.0; self.m];
        let mut z = vec![0.0; self.n];
        let mut w = vec![0.0; self.n];
        self.unscale_std_into(x_s, s_s, y_s, z_s, w_s, &mut x, &mut s, &mut y, &mut z, &mut w);
        (x, s, y, z, w)
    }

    /// Zero-allocation in-place unscaling of a scaled standard-form point.
    #[allow(clippy::too_many_arguments)]
    pub fn unscale_std_into(
        &self,
        x_s: &[f64],
        s_s: &[f64],
        y_s: &[f64],
        z_s: &[f64],
        w_s: &[f64],
        x_out: &mut [f64],
        s_out: &mut [f64],
        y_out: &mut [f64],
        z_out: &mut [f64],
        w_out: &mut [f64],
    ) {
        let inv_b = 1.0 / self.b_scale;
        let inv_c = 1.0 / self.c_scale;
        for j in 0..self.n {
            let dc = self.col_scale[j];
            let inv_dc = 1.0 / dc;
            x_out[j] = dc * x_s[j] * inv_b;
            s_out[j] = dc * s_s[j] * inv_b;
            z_out[j] = z_s[j] * inv_dc * inv_c;
            w_out[j] = w_s[j] * inv_dc * inv_c;
        }
        for i in 0..self.m {
            y_out[i] = self.row_scale[i] * y_s[i] * inv_c;
        }
    }

    /// Maps an unscaled standard-form solution `(x_raw, y_raw)` back to the original `LpProblem`
    /// `(primal, dual, reduced_costs, obj)`.
    pub fn postsolve_original(
        &self,
        lp: &LpProblem,
        x_raw: &[f64],
        y_raw: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let sense_sign = self.orig_sense.sign();
        let primal = recover_primal_from_map(&self.col_map, x_raw);

        // Duals in original problem sense: `rc = c_orig - A_orig^T y_orig`.
        // Since minimization solved `min (sense_sign * c_orig)^T x`,
        // we have `(sense_sign * c_orig) - A^T y_min = rc_min`,
        // so setting `y_orig = sense_sign * y_min` yields `c_orig - A^T y_orig = sense_sign * rc_min`.
        let mut dual = vec![0.0f64; self.orig_n_rows];
        for i in 0..self.orig_n_rows {
            if let OrigRowMap::Active { std_row } = self.row_map[i] {
                dual[i] = sense_sign * y_raw[std_row];
            }
        }

        let mut aty = vec![0.0f64; self.orig_n_cols];
        lp.csc.mul_transpose_vec(&dual, &mut aty);
        let mut reduced_costs = vec![0.0f64; self.orig_n_cols];
        for j in 0..self.orig_n_cols {
            reduced_costs[j] = lp.obj[j] - aty[j];
        }

        let obj = lp.eval_obj(&primal);
        (primal, dual, reduced_costs, obj)
    }
}

fn recover_primal_from_map(col_map: &[OrigColMap], x_raw: &[f64]) -> Vec<f64> {
    let mut primal = Vec::with_capacity(col_map.len());
    for cm in col_map {
        let val = match *cm {
            OrigColMap::Fixed { val } => val,
            OrigColMap::Shifted { std_col, shift } => shift + x_raw[std_col],
            OrigColMap::Flipped { std_col, shift } => shift - x_raw[std_col],
            OrigColMap::Free { std_col } => x_raw[std_col],
        };
        primal.push(val);
    }
    primal
}

/// Round a positive float to the nearest power of 2 in `[min_s, max_s]`.
#[inline]
fn round_pow2_clamped(v: f64, min_s: f64, max_s: f64) -> f64 {
    let clamped = v.clamp(min_s, max_s);
    if !clamped.is_finite() || clamped <= 0.0 {
        return 1.0;
    }
    let bits = clamped.to_bits();
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac = bits & ((1u64 << 52) - 1);
    // Round to nearest exponent (threshold sqrt(2) - 1 ~ 0.4142)
    let rounded_exp = if frac >= 0x0006_A09E_667F_3BCDu64 {
        exp + 1
    } else {
        exp
    };
    f64::from_bits(((rounded_exp + 1023) as u64) << 52)
}

#[allow(clippy::type_complexity)]
fn ruiz_scale(
    raw_csc: &CscMatrix,
    raw_b: &[f64],
    raw_c: &[f64],
    raw_u: &[f64],
    var_kind: &[StdVarKind],
    build_csr: bool,
) -> (
    Vec<f64>,
    Vec<f64>,
    f64,
    f64,
    CscMatrix,
    CsrMatrix,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let m = raw_csc.n_rows;
    let n = raw_csc.n_cols;
    let mut csc = raw_csc.clone();
    let mut row_scale = vec![1.0f64; m];
    let mut col_scale = vec![1.0f64; n];

    const MAX_PASSES: usize = 10;
    const MIN_SCALE: f64 = 1e-6;
    const MAX_SCALE: f64 = 1e6;

    let mut row_max = vec![0.0f64; m];
    let mut col_max = vec![0.0f64; n];

    for _pass in 0..MAX_PASSES {
        row_max.fill(0.0);
        col_max.fill(0.0);

        for j in 0..n {
            let (rows, vals) = csc.col(j);
            let mut cm = 0.0f64;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let av = v.abs();
                if av > cm {
                    cm = av;
                }
                let ru = r as usize;
                if av > row_max[ru] {
                    row_max[ru] = av;
                }
            }
            col_max[j] = cm;
        }

        // Check convergence of row/col infinity norms.
        let mut worst_err = 0.0f64;
        for &rm in &row_max {
            if rm > 0.0 {
                worst_err = worst_err.max((1.0 - rm).abs());
            }
        }
        for &cm in &col_max {
            if cm > 0.0 {
                worst_err = worst_err.max((1.0 - cm).abs());
            }
        }
        if worst_err < 0.15 {
            break;
        }

        // Compute damped sqrt factors.
        for i in 0..m {
            let rm = row_max[i];
            let factor = if rm > 1e-12 { 1.0 / rm.sqrt() } else { 1.0 };
            let next = (row_scale[i] * factor).clamp(MIN_SCALE, MAX_SCALE);
            row_max[i] = next / row_scale[i];
            row_scale[i] = next;
        }
        for j in 0..n {
            let cm = col_max[j];
            let factor = if cm > 1e-12 { 1.0 / cm.sqrt() } else { 1.0 };
            let next = (col_scale[j] * factor).clamp(MIN_SCALE, MAX_SCALE);
            col_max[j] = next / col_scale[j];
            col_scale[j] = next;
        }

        // Apply incremental factors in-place.
        for j in 0..n {
            let cf = col_max[j];
            let (rows, vals) = csc.col_mut(j);
            for (&r, v) in rows.iter().zip(vals.iter_mut()) {
                *v *= row_max[r as usize] * cf;
            }
        }
    }

    // Round scales to clean powers of 2 and recompute scaled matrix directly from raw_csc
    // so there is zero accumulated rounding drift.
    for s in &mut row_scale {
        *s = round_pow2_clamped(*s, MIN_SCALE, MAX_SCALE);
    }
    for s in &mut col_scale {
        *s = round_pow2_clamped(*s, MIN_SCALE, MAX_SCALE);
    }

    csc = raw_csc.clone();
    for j in 0..n {
        let dc = col_scale[j];
        let (rows, vals) = csc.col_mut(j);
        for (&r, v) in rows.iter().zip(vals.iter_mut()) {
            *v *= row_scale[r as usize] * dc;
        }
    }
    let csr = if build_csr {
        csc.to_csr()
    } else {
        CsrMatrix::zeros(0, 0)
    };

    // Scale b and u with row_scale / col_scale, then compute scalar b_scale and c_scale
    // only when norms are very large or very small.
    let mut b_tmp = vec![0.0f64; m];
    let mut b_norm = 0.0f64;
    for i in 0..m {
        let v = row_scale[i] * raw_b[i];
        b_tmp[i] = v;
        b_norm = b_norm.max(v.abs());
    }
    let mut u_norm = 0.0f64;
    for j in 0..n {
        if var_kind[j] == StdVarKind::Boxed {
            u_norm = u_norm.max((raw_u[j] / col_scale[j]).abs());
        }
    }
    let rhs_mag = b_norm.max(u_norm);
    let b_scale = if rhs_mag > 1e3 || (rhs_mag > 1e-12 && rhs_mag < 1e-2) {
        round_pow2_clamped(1.0 / rhs_mag, 1e-6, 1e6)
    } else {
        1.0
    };

    let mut c_tmp = vec![0.0f64; n];
    let mut c_norm = 0.0f64;
    for j in 0..n {
        let v = col_scale[j] * raw_c[j];
        c_tmp[j] = v;
        c_norm = c_norm.max(v.abs());
    }
    let c_scale = if c_norm > 1e3 || (c_norm > 1e-12 && c_norm < 1e-2) {
        round_pow2_clamped(1.0 / c_norm, 1e-6, 1e6)
    } else {
        1.0
    };

    let mut b = vec![0.0f64; m];
    for i in 0..m {
        b[i] = b_tmp[i] * b_scale;
    }
    let mut c = vec![0.0f64; n];
    let mut u = vec![f64::INFINITY; n];
    for j in 0..n {
        c[j] = c_tmp[j] * c_scale;
        if var_kind[j] == StdVarKind::Boxed {
            u[j] = (raw_u[j] / col_scale[j]) * b_scale;
        }
    }

    (row_scale, col_scale, c_scale, b_scale, csc, csr, b, c, u)
}
