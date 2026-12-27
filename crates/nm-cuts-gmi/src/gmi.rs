//! Gomory Mixed-Integer (GMI) cutting-plane generator.
//!
//! Generates globally valid GMI cuts from optimal simplex tableau rows of fractional basic
//! integer variables using the exact Balas-Jeroslow / Cornuejols / Gomory mixed-integer
//! formula, handling structural variables and row logicals at lower bound, upper bound,
//! fixed, or free status, with exact integral slack detection and strict numerical hygiene.

use std::borrow::Cow;

use nm_core::{Basis, BasisStatus, Cut, CutKind, IndexedVec, MipProblem};

use crate::hygiene::{finalize_le_cut, is_exact_safe_int, CutHygieneConfig, RejectReason};

/// Convention mapping row logical variables `s_k` (indices `n_cols + k`) to structural rows `a_k^T x`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogicalConvention {
    /// Activity logical: `s_k = a_k^T x` with bounds `[L_k, U_k] = row_bounds(k)`.
    /// Augmented system is `A x - I s = 0`.
    /// - `AtLower` means `a_k^T x = L_k` (`a_k^T x - L_k >= 0`).
    /// - `AtUpper` means `a_k^T x = U_k` (`U_k - a_k^T x >= 0`).
    Activity,
    /// Negated activity logical: `s_k = -a_k^T x` with bounds `[-U_k, -L_k]`.
    /// Augmented system is `A x + I s = 0` (HiGHS / Clp convention).
    /// - `AtLower` means `s_k = -U_k`, i.e. `a_k^T x = U_k` (`U_k - a_k^T x >= 0`).
    /// - `AtUpper` means `s_k = -L_k`, i.e. `a_k^T x = L_k` (`a_k^T x - L_k >= 0`).
    NegActivity,
    /// Textbook non-negative slack convention:
    /// - `Le` (`a_k^T x <= b_k`): `s_k = b_k - a_k^T x >= 0` (`AtLower` means `s_k = 0`).
    /// - `Ge` (`a_k^T x >= b_k`): `s_k = a_k^T x - b_k >= 0` (`AtLower` means `s_k = 0`).
    /// - `Eq` (`a_k^T x == b_k`): `s_k = 0` (`Fixed`).
    /// - `Range` (`L_k <= a_k^T x <= U_k`): `s_k = a_k^T x - L_k in [0, U_k - L_k]`.
    StandardSlack,
}

/// A single simplex tableau row for a basic variable `basic_col`:
///
/// ```text
/// x[basic_col] + sum_p nonbasic_coeffs[p] * (v[p] - v*[p]) = basic_val
/// ```
///
/// where each `v = nonbasic_vars[p]` uses the `nm_core::Basis` indexing convention:
/// - `0..n_cols`: structural variable `j = v`
/// - `n_cols..n_cols + n_rows`: row logical variable `k = v - n_cols`
///
/// Equivalently, in unshifted form `x_B + B^{-1} N x_N = B^{-1} d`, `nonbasic_coeffs[p]`
/// is the exact tableau coefficient `(B^{-1} N)_{r, v}` of non-basic variable `v`.
#[derive(Debug, Clone)]
pub struct TableauRow {
    /// Index of the basic structural variable (`0..n_cols`).
    pub basic_col: u32,
    /// Primal LP value `x^*[basic_col]` of the basic variable.
    pub basic_val: f64,
    /// Non-basic variable indices (`0..n_cols` structural, `n_cols..n_cols+n_rows` row logicals).
    pub nonbasic_vars: Vec<u32>,
    /// Tableau coefficients `alpha_v` corresponding to `nonbasic_vars`.
    pub nonbasic_coeffs: Vec<f64>,
}

impl TableauRow {
    /// Creates a new `TableauRow`.
    pub fn new(
        basic_col: u32,
        basic_val: f64,
        nonbasic_vars: Vec<u32>,
        nonbasic_coeffs: Vec<f64>,
    ) -> Self {
        assert_eq!(
            nonbasic_vars.len(),
            nonbasic_coeffs.len(),
            "TableauRow nonbasic_vars and nonbasic_coeffs must have equal length"
        );
        Self {
            basic_col,
            basic_val,
            nonbasic_vars,
            nonbasic_coeffs,
        }
    }
}

/// Configuration for the GMI cut generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GmiConfig {
    /// Minimum fractionality `min(f_0, 1 - f_0)` required to generate a GMI cut.
    pub min_frac: f64,
    /// Maximum absolute coefficient allowed on a non-basic free variable before aborting.
    pub free_zero_tol: f64,
    /// Maximum absolute tableau coefficient magnitude allowed (guards precision loss in `frac`).
    pub max_abs_alpha: f64,
    /// Maximum number of GMI cuts to return per separation round (0 means unlimited).
    pub max_cuts: usize,
    /// Whether to detect rows whose shifted logical slack is provably integer-valued
    /// (tightening GMI multipliers on those slacks).
    pub use_integral_slacks: bool,
    /// Logical/slack variable convention used by the simplex tableau.
    pub logical_convention: LogicalConvention,
    /// Numerical hygiene settings (dynamism, cleaning, RHS relaxation, efficacy).
    pub hygiene: CutHygieneConfig,
}

impl Default for GmiConfig {
    fn default() -> Self {
        Self {
            min_frac: 0.01,
            free_zero_tol: 1e-13,
            max_abs_alpha: 1e9,
            max_cuts: 100,
            use_integral_slacks: true,
            logical_convention: LogicalConvention::Activity,
            hygiene: CutHygieneConfig::default(),
        }
    }
}

/// Diagnostic counters from a GMI separation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GmiStats {
    pub rows_examined: usize,
    pub skipped_non_integral: usize,
    pub skipped_near_integer: usize,
    pub aborted_free_var: usize,
    pub aborted_invalid_bound: usize,
    pub aborted_numerical: usize,
    pub rejected_hygiene: usize,
    pub cuts_generated: usize,
}

/// Exact Balas-Jeroslow / Cornuejols GMI multiplier for a non-negative **integer** shifted
/// variable `y_j >= 0` with shifted tableau coefficient `alpha` and basic fractionality `f0 in (0, 1)`.
///
/// Produces `psi_I(alpha) >= 0` in the GMI inequality `sum psi_v * y_v >= 1`.
#[inline]
pub fn gmi_multiplier_int(alpha: f64, f0: f64) -> f64 {
    let fj = (alpha - alpha.floor()).clamp(0.0, 1.0);
    if fj <= f0 {
        fj / f0
    } else {
        (1.0 - fj) / (1.0 - f0)
    }
}

/// Exact GMI multiplier for a non-negative **continuous** shifted variable `y_j >= 0`
/// with shifted tableau coefficient `alpha` and basic fractionality `f0 in (0, 1)`.
///
/// Produces `psi_C(alpha) >= 0` in the GMI inequality `sum psi_v * y_v >= 1`.
#[inline]
pub fn gmi_multiplier_cont(alpha: f64, f0: f64) -> f64 {
    if alpha >= 0.0 {
        alpha / f0
    } else {
        -alpha / (1.0 - f0)
    }
}

/// Reusable workspace for generating Gomory Mixed-Integer (GMI) cuts.
#[derive(Debug, Clone)]
pub struct GmiGenerator {
    pub config: GmiConfig,
    pub stats: GmiStats,
    nb_accum: IndexedVec,
    cut_accum: IndexedVec,
    max_contrib: Vec<f64>,
    row_all_int_coeffs: Vec<bool>,
}

impl GmiGenerator {
    /// Creates a new `GmiGenerator` with the given configuration.
    pub fn new(config: GmiConfig) -> Self {
        Self {
            config,
            stats: GmiStats::default(),
            nb_accum: IndexedVec::new(0),
            cut_accum: IndexedVec::new(0),
            max_contrib: Vec::new(),
            row_all_int_coeffs: Vec::new(),
        }
    }

    /// Creates a `GmiGenerator` with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(GmiConfig::default())
    }

    /// Resets accumulated diagnostic counters.
    pub fn reset_stats(&mut self) {
        self.stats = GmiStats::default();
    }

    /// Generates GMI cuts for a batch of simplex tableau rows.
    ///
    /// Rows are processed in order of fractionality closest to `0.5` first when `max_cuts`
    /// is bounded, ensuring the strongest fractional rows are prioritized.
    pub fn generate_from_tableau(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        basis: &Basis,
        rows: &[TableauRow],
    ) -> Vec<Cut> {
        let n_rows = mip.n_rows();
        let n_cols = mip.n_cols();
        if rows.is_empty() || n_cols == 0 {
            return Vec::new();
        }

        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };

        self.ensure_workspace(n_cols, n_rows, mip, csr_cow.as_ref());

        // Sort row indices by distance of fractional part from 0.5 (most fractional first).
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by(|&a, &b| {
            let fa = (rows[a].basic_val - rows[a].basic_val.floor() - 0.5).abs();
            let fb = (rows[b].basic_val - rows[b].basic_val.floor() - 0.5).abs();
            fa.total_cmp(&fb)
        });

        let mut cuts = Vec::new();
        for idx in order {
            if self.config.max_cuts > 0 && cuts.len() >= self.config.max_cuts {
                break;
            }
            if let Some(cut) =
                self.generate_row_internal(mip, csr_cow.as_ref(), x_lp, basis, &rows[idx])
            {
                cuts.push(cut);
            }
        }
        cuts
    }

    /// Generates a single GMI cut from one simplex tableau row.
    pub fn generate_from_row(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        basis: &Basis,
        row: &TableauRow,
    ) -> Option<Cut> {
        let n_rows = mip.n_rows();
        let n_cols = mip.n_cols();
        if n_cols == 0 {
            return None;
        }
        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };
        self.ensure_workspace(n_cols, n_rows, mip, csr_cow.as_ref());
        self.generate_row_internal(mip, csr_cow.as_ref(), x_lp, basis, row)
    }

    fn ensure_workspace(
        &mut self,
        n_cols: usize,
        n_rows: usize,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
    ) {
        let total_vars = n_cols + n_rows;
        if self.nb_accum.dim() != total_vars {
            self.nb_accum.resize(total_vars);
        }
        if self.cut_accum.dim() != n_cols {
            self.cut_accum.resize(n_cols);
        }
        if self.max_contrib.len() != n_cols {
            self.max_contrib.resize(n_cols, 0.0);
        }

        // Precompute which rows have exclusively integral variables with exact integer coefficients.
        self.row_all_int_coeffs.clear();
        self.row_all_int_coeffs.reserve(n_rows);
        if self.config.use_integral_slacks {
            for k in 0..n_rows {
                let (cols, vals) = csr.row(k);
                let mut all_int = true;
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    if !mip.var_types[c as usize].is_integral() || !is_exact_safe_int(v) {
                        all_int = false;
                        break;
                    }
                }
                self.row_all_int_coeffs.push(all_int);
            }
        } else {
            self.row_all_int_coeffs.resize(n_rows, false);
        }
    }

    fn generate_row_internal(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        basis: &Basis,
        row: &TableauRow,
    ) -> Option<Cut> {
        self.stats.rows_examined += 1;

        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        let total_vars = n_cols + n_rows;

        let basic_col = row.basic_col as usize;
        if basic_col >= n_cols || !mip.var_types[basic_col].is_integral() {
            self.stats.skipped_non_integral += 1;
            return None;
        }

        if basis.col_status.len() != n_cols
            || basis.row_status.len() != n_rows
            || x_lp.len() != n_cols
        {
            self.stats.aborted_numerical += 1;
            return None;
        }

        let x_b = row.basic_val;
        if !x_b.is_finite()
            || x_b.abs() > 1e12
            || !x_lp[basic_col].is_finite()
            || (x_b - x_lp[basic_col]).abs() > 1e-6 * (1.0 + x_b.abs())
        {
            self.stats.aborted_numerical += 1;
            return None;
        }

        let f0 = x_b - x_b.floor();
        if f0 < self.config.min_frac || f0 > 1.0 - self.config.min_frac {
            self.stats.skipped_near_integer += 1;
            return None;
        }

        // Accumulate non-basic coefficients (summing any duplicate entries cleanly).
        self.nb_accum.clear();
        for (&var_idx, &alpha) in row.nonbasic_vars.iter().zip(row.nonbasic_coeffs.iter()) {
            let v = var_idx as usize;
            if v >= total_vars || !alpha.is_finite() {
                self.stats.aborted_numerical += 1;
                return None;
            }
            self.nb_accum.add(v, alpha);
        }

        // Reset cut accumulator: starting from sum_{v in N} (-psi_v) * y_v <= -1.0.
        self.cut_accum.clear();
        let mut cut_rhs = -1.0_f64;

        // Track touched columns in max_contrib and clear only touched ones at the end.
        let mut touched_cols: Vec<u32> = Vec::new();

        for i_idx in 0..self.nb_accum.indices().len() {
            let var_idx = self.nb_accum.indices()[i_idx];
            let v = var_idx as usize;
            let alpha = self.nb_accum.get(v);

            if v == basic_col {
                // Allow caller to optionally include the diagonal 1.0 * x_B term.
                if (alpha - 1.0).abs() <= 1e-12 {
                    continue;
                }
                self.stats.aborted_numerical += 1;
                clear_max_contrib(&mut self.max_contrib, &touched_cols);
                return None;
            }

            let status = if v < n_cols {
                basis.col_status[v]
            } else {
                basis.row_status[v - n_cols]
            };

            if status == BasisStatus::Basic {
                if alpha.abs() <= 1e-12 {
                    continue;
                }
                self.stats.aborted_numerical += 1;
                clear_max_contrib(&mut self.max_contrib, &touched_cols);
                return None;
            }

            if status == BasisStatus::Free {
                if alpha.abs() > self.config.free_zero_tol {
                    // Non-zero free non-basic variable invalidates GMI cut.
                    self.stats.aborted_free_var += 1;
                    clear_max_contrib(&mut self.max_contrib, &touched_cols);
                    return None;
                }
                continue;
            }

            if alpha == 0.0 {
                continue;
            }
            if alpha.abs() > self.config.max_abs_alpha {
                self.stats.aborted_numerical += 1;
                clear_max_contrib(&mut self.max_contrib, &touched_cols);
                return None;
            }

            if v < n_cols {
                // Structural non-basic variable x_v.
                let l = mip.lp.lower[v];
                let u = mip.lp.upper[v];
                let xv = x_lp[v];
                if !xv.is_finite() {
                    self.stats.aborted_numerical += 1;
                    clear_max_contrib(&mut self.max_contrib, &touched_cols);
                    return None;
                }

                if l.is_finite() && u.is_finite() && (u - l).abs() == 0.0 {
                    if (xv - l).abs() > 1e-6 * (1.0 + l.abs()) {
                        self.stats.aborted_invalid_bound += 1;
                        clear_max_contrib(&mut self.max_contrib, &touched_cols);
                        return None;
                    }
                    // Exactly fixed variable: x_v - x_v^* == 0 for all feasible solutions.
                    continue;
                }

                let (shifted_alpha, bound, is_at_upper) = match status {
                    BasisStatus::Fixed => {
                        // Variable marked Fixed in basis must actually be fixed in mip bounds.
                        self.stats.aborted_invalid_bound += 1;
                        clear_max_contrib(&mut self.max_contrib, &touched_cols);
                        return None;
                    }
                    BasisStatus::AtLower => {
                        if !l.is_finite() || (xv - l).abs() > 1e-6 * (1.0 + l.abs()) {
                            self.stats.aborted_invalid_bound += 1;
                            clear_max_contrib(&mut self.max_contrib, &touched_cols);
                            return None;
                        }
                        (alpha, l, false)
                    }
                    BasisStatus::AtUpper => {
                        if !u.is_finite() || (xv - u).abs() > 1e-6 * (1.0 + u.abs()) {
                            self.stats.aborted_invalid_bound += 1;
                            clear_max_contrib(&mut self.max_contrib, &touched_cols);
                            return None;
                        }
                        (-alpha, u, true)
                    }
                    _ => unreachable!(),
                };

                // Shifted variable y_v is integer iff x_v is integral AND active bound is exact integer.
                let shifted_is_int =
                    mip.var_types[v].is_integral() && is_exact_safe_int(bound);
                let psi = if shifted_is_int {
                    gmi_multiplier_int(shifted_alpha, f0)
                } else {
                    gmi_multiplier_cont(shifted_alpha, f0)
                };

                if !psi.is_finite() {
                    self.stats.aborted_numerical += 1;
                    clear_max_contrib(&mut self.max_contrib, &touched_cols);
                    return None;
                }
                if psi == 0.0 {
                    continue;
                }

                // Substitute back into sum c_j x_j <= cut_rhs:
                // AtLower: -psi * (x_v - l) = -psi * x_v + psi * l  => c[v] -= psi, rhs -= psi * l
                // AtUpper: -psi * (u - x_v) = +psi * x_v - psi * u  => c[v] += psi, rhs += psi * u
                if !is_at_upper {
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched_cols,
                        v,
                        -psi,
                    );
                    cut_rhs -= psi * bound;
                } else {
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched_cols,
                        v,
                        psi,
                    );
                    cut_rhs += psi * bound;
                }
            } else {
                // Row logical / slack variable for row k = v - n_cols.
                let k = v - n_cols;
                let (row_lo, row_hi) = mip.lp.row_bounds(k);

                // Resolve into canonical non-negative slack form:
                //   slack_is_upper_side == false => y_k = a_k^T x - L_k >= 0  (bound = L_k)
                //   slack_is_upper_side == true  => y_k = U_k - a_k^T x >= 0  (bound = U_k)
                let resolved = resolve_logical_slack(
                    self.config.logical_convention,
                    mip.lp.row_sense[k],
                    status,
                    alpha,
                    row_lo,
                    row_hi,
                );

                let (cols, vals) = csr.row(k);
                let mut act_k = 0.0;
                for (&col, &a_kj) in cols.iter().zip(vals.iter()) {
                    act_k += a_kj * x_lp[col as usize];
                }
                if !act_k.is_finite() {
                    self.stats.aborted_numerical += 1;
                    clear_max_contrib(&mut self.max_contrib, &touched_cols);
                    return None;
                }

                let (shifted_alpha, bound, slack_is_upper_side) = match resolved {
                    LogicalSlackState::FixedZero => {
                        if (act_k - row_lo).abs() > 1e-6 * (1.0 + row_lo.abs()) {
                            self.stats.aborted_invalid_bound += 1;
                            clear_max_contrib(&mut self.max_contrib, &touched_cols);
                            return None;
                        }
                        continue;
                    }
                    LogicalSlackState::Invalid => {
                        self.stats.aborted_invalid_bound += 1;
                        clear_max_contrib(&mut self.max_contrib, &touched_cols);
                        return None;
                    }
                    LogicalSlackState::Active {
                        shifted_alpha,
                        bound,
                        slack_is_upper_side,
                    } => {
                        if (act_k - bound).abs() > 1e-6 * (1.0 + bound.abs()) {
                            self.stats.aborted_invalid_bound += 1;
                            clear_max_contrib(&mut self.max_contrib, &touched_cols);
                            return None;
                        }
                        (shifted_alpha, bound, slack_is_upper_side)
                    }
                };

                let slack_is_int = self.row_all_int_coeffs[k] && is_exact_safe_int(bound);
                let psi = if slack_is_int {
                    gmi_multiplier_int(shifted_alpha, f0)
                } else {
                    gmi_multiplier_cont(shifted_alpha, f0)
                };

                if !psi.is_finite() {
                    self.stats.aborted_numerical += 1;
                    clear_max_contrib(&mut self.max_contrib, &touched_cols);
                    return None;
                }
                if psi == 0.0 {
                    continue;
                }

                // Back-substitute y_k into structural columns:
                // If slack_is_upper_side (y_k = U_k - a_k^T x):
                //   -psi * (U_k - a_k^T x) = +psi * (a_k^T x) - psi * U_k
                //   => c += (+psi) * a_k,  rhs += psi * U_k
                // If !slack_is_upper_side (y_k = a_k^T x - L_k):
                //   -psi * (a_k^T x - L_k) = -psi * (a_k^T x) + psi * L_k
                //   => c += (-psi) * a_k,  rhs -= psi * L_k
                let mult = if slack_is_upper_side { psi } else { -psi };
                for (&col, &a_kj) in cols.iter().zip(vals.iter()) {
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched_cols,
                        col as usize,
                        mult * a_kj,
                    );
                }
                cut_rhs += mult * bound;
            }
        }

        let result = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Gmi,
            &self.config.hygiene,
        );

        clear_max_contrib(&mut self.max_contrib, &touched_cols);

        match result {
            Ok(cut) => {
                self.stats.cuts_generated += 1;
                Some(cut)
            }
            Err(RejectReason::NonFinite) => {
                self.stats.aborted_numerical += 1;
                None
            }
            Err(_) => {
                self.stats.rejected_hygiene += 1;
                None
            }
        }
    }
}

/// Convenience function to generate GMI cuts from a slice of tableau rows.
pub fn generate_gmi_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    basis: &Basis,
    rows: &[TableauRow],
    config: GmiConfig,
) -> Vec<Cut> {
    let mut gen = GmiGenerator::new(config);
    gen.generate_from_tableau(mip, x_lp, basis, rows)
}

/// Convenience function to generate a single GMI cut from one tableau row.
pub fn generate_gmi_cut(
    mip: &MipProblem,
    x_lp: &[f64],
    basis: &Basis,
    row: &TableauRow,
    config: GmiConfig,
) -> Option<Cut> {
    let mut gen = GmiGenerator::new(config);
    gen.generate_from_row(mip, x_lp, basis, row)
}

#[derive(Debug, Clone, Copy)]
enum LogicalSlackState {
    FixedZero,
    Invalid,
    Active {
        shifted_alpha: f64,
        bound: f64,
        slack_is_upper_side: bool,
    },
}

#[inline]
fn resolve_logical_slack(
    conv: LogicalConvention,
    sense: nm_core::RowSense,
    status: BasisStatus,
    alpha: f64,
    row_lo: f64,
    row_hi: f64,
) -> LogicalSlackState {
    if row_lo.is_finite() && row_hi.is_finite() && (row_hi - row_lo).abs() == 0.0 {
        return LogicalSlackState::FixedZero;
    }
    if status == BasisStatus::Fixed {
        return LogicalSlackState::Invalid;
    }

    match conv {
        LogicalConvention::Activity => {
            // s_k = a_k^T x in [row_lo, row_hi]
            match status {
                BasisStatus::AtLower => {
                    if !row_lo.is_finite() {
                        return LogicalSlackState::Invalid;
                    }
                    // y_k = s_k - row_lo = a_k^T x - row_lo >= 0
                    LogicalSlackState::Active {
                        shifted_alpha: alpha,
                        bound: row_lo,
                        slack_is_upper_side: false,
                    }
                }
                BasisStatus::AtUpper => {
                    if !row_hi.is_finite() {
                        return LogicalSlackState::Invalid;
                    }
                    // y_k = row_hi - s_k = row_hi - a_k^T x >= 0; s_k - s_k^* = -y_k
                    LogicalSlackState::Active {
                        shifted_alpha: -alpha,
                        bound: row_hi,
                        slack_is_upper_side: true,
                    }
                }
                _ => LogicalSlackState::Invalid,
            }
        }
        LogicalConvention::NegActivity => {
            // s_k = -a_k^T x in [-row_hi, -row_lo]
            match status {
                BasisStatus::AtLower => {
                    // s_k at lower bound (-row_hi): y_k = s_k - (-row_hi) = row_hi - a_k^T x >= 0
                    if !row_hi.is_finite() {
                        return LogicalSlackState::Invalid;
                    }
                    LogicalSlackState::Active {
                        shifted_alpha: alpha,
                        bound: row_hi,
                        slack_is_upper_side: true,
                    }
                }
                BasisStatus::AtUpper => {
                    // s_k at upper bound (-row_lo): y_k = (-row_lo) - s_k = a_k^T x - row_lo >= 0
                    // s_k - s_k^* = -y_k
                    if !row_lo.is_finite() {
                        return LogicalSlackState::Invalid;
                    }
                    LogicalSlackState::Active {
                        shifted_alpha: -alpha,
                        bound: row_lo,
                        slack_is_upper_side: false,
                    }
                }
                _ => LogicalSlackState::Invalid,
            }
        }
        LogicalConvention::StandardSlack => {
            // Le: s_k = row_hi - a_k^T x in [0, +inf)
            // Ge: s_k = a_k^T x - row_lo in [0, +inf)
            // Eq: s_k = 0 (Fixed)
            // Range: s_k = a_k^T x - row_lo in [0, row_hi - row_lo]
            match sense {
                nm_core::RowSense::Le => match status {
                    BasisStatus::AtLower if row_hi.is_finite() => LogicalSlackState::Active {
                        shifted_alpha: alpha,
                        bound: row_hi,
                        slack_is_upper_side: true,
                    },
                    _ => LogicalSlackState::Invalid,
                },
                nm_core::RowSense::Ge => match status {
                    BasisStatus::AtLower if row_lo.is_finite() => LogicalSlackState::Active {
                        shifted_alpha: alpha,
                        bound: row_lo,
                        slack_is_upper_side: false,
                    },
                    _ => LogicalSlackState::Invalid,
                },
                nm_core::RowSense::Eq => {
                    if row_lo.is_finite() && row_hi.is_finite() && (row_hi - row_lo).abs() == 0.0 {
                        LogicalSlackState::FixedZero
                    } else {
                        LogicalSlackState::Invalid
                    }
                }
                nm_core::RowSense::Range => match status {
                    BasisStatus::AtLower if row_lo.is_finite() => LogicalSlackState::Active {
                        shifted_alpha: alpha,
                        bound: row_lo,
                        slack_is_upper_side: false,
                    },
                    BasisStatus::AtUpper if row_hi.is_finite() => LogicalSlackState::Active {
                        shifted_alpha: -alpha,
                        bound: row_hi,
                        slack_is_upper_side: true,
                    },
                    _ => LogicalSlackState::Invalid,
                },
            }
        }
    }
}

#[inline]
fn add_cut_coeff(
    accum: &mut IndexedVec,
    max_contrib: &mut [f64],
    touched: &mut Vec<u32>,
    col: usize,
    delta: f64,
) {
    if delta == 0.0 {
        return;
    }
    if max_contrib[col] == 0.0 {
        touched.push(col as u32);
    }
    let ad = delta.abs();
    if ad > max_contrib[col] {
        max_contrib[col] = ad;
    }
    accum.add(col, delta);
}

#[inline]
fn clear_max_contrib(max_contrib: &mut [f64], touched: &[u32]) {
    for &c in touched {
        max_contrib[c as usize] = 0.0;
    }
}

#[allow(dead_code)]
trait _Marker {}
impl _Marker for () {}
