//! Strong Chvatal-Gomory (Letchford-Lodi 2002) and Strengthened Multi-Row Tableau / Base-Row
//! Aggregation cutting-plane generator (`strong_cg.rs`).
//!
//! Combines two complementary high-leverage cutting-plane techniques:
//! 1. **Strong Chvatal-Gomory (SCG) Rank-1 Strengthening (Letchford & Lodi 2002)**:
//!    For any valid inequality `sum_{j in I} a_j y_j <= floor(b) + f_0` with `y_j in Z_{>= 0}`
//!    and `f_0 in (0, 1)`, let `k >= 1` satisfy `(k + 1) * f_0 >= 1`. Partitioning `(f_0, 1)`
//!    into `k` subintervals yields the exact valid cut:
//!    ```text
//!    sum_{j in I} (floor(a_j) + p_j / (k + 1)) * y_j <= floor(b)
//!    ```
//!    where `p_j = 0` for `f_j <= f_0` and `p_j in {1, ..., k}` when
//!    `f_j > f_0 + ((p_j - 1) / k) * (1 - f_0)`.
//!    On simplex tableau rows where all continuous non-basic terms are one-sided (zero negative
//!    continuous slack in the `+row` or `-row` direction), Strong CG strictly strengthens
//!    rank-1 Gomory cuts whenever `f_0` is near `0.5` (`k = 1` or `k = 2`) and `f_v` sits
//!    just above `f_0`.
//! 2. **Multi-Row Continuous-Canceling Tableau & Base-Row Aggregation**:
//!    - **Tableau pair aggregation**: pairs fractional basic integer tableau rows sharing a
//!      large continuous non-basic variable `y_c`, selecting small integer multipliers
//!      `(m_1, m_2) in Z^2` to cancel or minimize `m_1 * alpha_{1,c} + m_2 * alpha_{2,c}`
//!      before applying GMI and (when continuous terms vanish or become one-sided) Strong CG!
//!    - **Base-row continuous-canceling aggregation**: iteratively eliminates large / interior
//!      continuous variables from tight base LP rows (up to `max_agg_rows`), then applies
//!      exact Letchford-Lodi Strong CG (when no negative continuous slack remains) or MIR.
//!    - **Integer-scaled rank-1 GMI** (`k in {2, 3}`): tests `k * row` when `frac(k * f_0)`
//!      lands closer to `0.5`, unlocking stronger split cuts.
//!
//! Every emitted cut tracks exact `max_contrib` cancellation bounds and passes through
//! `nm_cuts_gmi::finalize_le_cut` so zero valid integer solutions are ever cut off.

use std::borrow::Cow;

use nm_core::{Basis, BasisStatus, Cut, CutKind, IndexedVec, MipProblem};
use nm_cuts_gmi::{
    finalize_le_cut, gmi_multiplier_cont, gmi_multiplier_int, mir_function, CutHygieneConfig,
    LogicalConvention, TableauRow, VarBoundKind, VarBoundTable,
};
use nm_probing::{BoundType, LiftedVarBound};

/// Configuration for the Strong CG and Strengthened Tableau Aggregation generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrongCgConfig {
    /// Minimum fractionality `min(f_0, 1 - f_0)` required to separate a cut.
    pub min_frac: f64,
    /// Maximum number of cuts returned per separation call (0 = unlimited).
    pub max_cuts: usize,
    /// Maximum integer subdivision `k` for Letchford-Lodi Strong CG (`1 <= k <= max_k`).
    pub max_k: usize,
    /// Maximum number of base rows aggregated together to eliminate continuous columns.
    pub max_agg_rows: usize,
    /// Maximum LP slack on seed / partner rows for base-row aggregation.
    pub max_row_slack: f64,
    /// Maximum nonzeros allowed in a base or aggregated inequality.
    pub max_base_nnz: usize,
    /// Maximum candidate scaling divisors tested per base/aggregated row.
    pub max_divisors: usize,
    /// Maximum number of tableau rows considered for pairwise continuous-canceling aggregation.
    pub max_tableau_agg_rows: usize,
    /// Maximum pairwise tableau combinations evaluated per round.
    pub max_tableau_pairs: usize,
    /// Maximum absolute coefficient allowed in a tableau row before aborting.
    pub max_abs_alpha: f64,
    /// Tolerance for non-basic free variables in tableau rows.
    pub free_zero_tol: f64,
    /// Detect rows with all-integer coefficients and exact integer bounds as integral slacks.
    pub use_integral_slacks: bool,
    /// Enable integer-multiplied (`k in {2, 3}`) single-row tableau GMI when `k * f_0` approaches `0.5`.
    pub use_scaled_tableau_gmi: bool,
    /// Logical/slack convention of the simplex tableau.
    pub logical_convention: LogicalConvention,
    /// Maximum parallelism for intra-round deduplication.
    pub dedup_parallelism: f64,
    /// Numerical hygiene settings.
    pub hygiene: CutHygieneConfig,
}

impl Default for StrongCgConfig {
    fn default() -> Self {
        Self {
            min_frac: 0.01,
            max_cuts: 100,
            max_k: 16,
            max_agg_rows: 4,
            max_row_slack: 1.0,
            max_base_nnz: 500,
            max_divisors: 20,
            max_tableau_agg_rows: 48,
            max_tableau_pairs: 256,
            max_abs_alpha: 1e9,
            free_zero_tol: 1e-13,
            use_integral_slacks: true,
            use_scaled_tableau_gmi: true,
            logical_convention: LogicalConvention::Activity,
            dedup_parallelism: 0.999,
            hygiene: CutHygieneConfig::default(),
        }
    }
}

/// Diagnostic counters from a Strong CG / Strengthened Tableau Aggregation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StrongCgStats {
    pub tableau_rows_examined: usize,
    pub tableau_strong_cg_cuts: usize,
    pub tableau_scaled_gmi_cuts: usize,
    pub tableau_pairs_tried: usize,
    pub tableau_agg_cuts: usize,
    pub base_rows_examined: usize,
    pub base_agg_rows_tried: usize,
    pub base_strong_cg_cuts: usize,
    pub base_mir_cuts: usize,
    pub duplicates_filtered: usize,
}

/// Computes the exact Letchford-Lodi (2002) Strong Chvatal-Gomory multiplier `phi_{f0, k}(a)`
/// for an integer variable `y >= 0` with coefficient `a` in `sum a_j y_j <= floor(b) + f0`.
///
/// Requires `f0 in (0, 1)` and `k >= 1` with `(k + 1) * f0 >= 1.0`.
/// Returns `floor(a) + p / (k + 1)` with a conservative `1e-9` boundary margin so strict
/// inequality `f_j > f0 + ((p - 1) / k) * (1 - f0)` holds even under IEEE-754 rounding.
#[inline]
pub fn strong_cg_int_coeff(a: f64, f0: f64, k: usize) -> f64 {
    if k == 0 || !a.is_finite() || !f0.is_finite() || f0 <= 0.0 || f0 >= 1.0 {
        return a.floor();
    }
    if ((k + 1) as f64) * f0 < 1.0 {
        return a.floor();
    }
    let fl = a.floor();
    let fj = (a - fl).clamp(0.0, 1.0);
    let eps = 1e-7;
    if fj <= f0 + eps {
        fl
    } else {
        let kf = k as f64;
        let pos = ((fj - f0 - eps) * kf / (1.0 - f0)).floor();
        let p = (pos as i64 + 1).clamp(1, k as i64) as f64;
        fl + p / ((k + 1) as f64)
    }
}

/// Computes the smallest safe integer `k >= 1` satisfying `(k + 1) * f0 >= 1.0` for Strong CG.
/// Returns `None` if `f0` is outside `(0, 1)` or requires `k > max_k`.
#[inline]
pub fn strong_cg_k(f0: f64, max_k: usize) -> Option<usize> {
    if !f0.is_finite() || f0 <= 1e-9 || f0 >= 1.0 - 1e-9 {
        return None;
    }
    let mut k = ((1.0 / f0).ceil() as usize).saturating_sub(1).max(1);
    while ((k + 1) as f64) * f0 < 1.0 {
        k += 1;
        if k > max_k {
            return None;
        }
    }
    if k <= max_k {
        Some(k)
    } else {
        None
    }
}

/// Computes the exact Strong CG multiplier `psi_v >= 0` for a shifted non-negative integer
/// variable `y_v >= 0` in a tableau row `x_B + sum alpha_v y_v = floor(x_B*) + f0`
/// (producing `sum psi_v y_v >= 1`), valid whenever all continuous non-basic variables in the
/// row have `alpha_v >= 0`.
#[inline]
pub fn strong_cg_tableau_int_mult(alpha: f64, f0: f64, k: usize) -> f64 {
    if k == 0 || !alpha.is_finite() || !f0.is_finite() || f0 <= 0.0 || f0 >= 1.0 {
        return 0.0;
    }
    if ((k + 1) as f64) * f0 < 1.0 {
        return gmi_multiplier_int(alpha, f0);
    }
    let fl = alpha.floor();
    let fv = (alpha - fl).clamp(0.0, 1.0);
    let eps = 1e-7;
    if fv <= f0 + eps {
        fv / f0
    } else {
        let kf = k as f64;
        let pos = ((fv - f0 - eps) * kf / (1.0 - f0)).floor();
        let p = (pos as i64 + 1).clamp(1, k as i64) as f64;
        let num = ((k + 1) as f64) * fv - p;
        // Guaranteed >= 0 whenever (k + 1) * f0 >= 1 and fv > f0 + ((p - 1)/k)*(1 - f0).
        (num / (((k + 1) as f64) * f0)).max(0.0)
    }
}

/// Parsed shifted non-basic term from a simplex tableau row.
#[derive(Debug, Clone, Copy)]
struct ShiftedNbTerm {
    /// Variable index (`0..n_cols` structural, `n_cols..n_cols+n_rows` logical).
    var: u32,
    /// Coefficient on shifted non-negative variable `y_v >= 0`.
    shifted_alpha: f64,
    /// Active bound (`l` or `u` for structural; `row_lo` or `row_hi` for logical).
    bound: f64,
    /// For structural: `true` means `y_v = u - x_v`; `false` means `y_v = x_v - l`.
    /// For logical: `true` means `y_k = U_k - a_k^T x`; `false` means `y_k = a_k^T x - L_k`.
    is_upper_side: bool,
    /// True iff `y_v` is guaranteed integer-valued for all MIP feasible solutions.
    is_int: bool,
}

/// Parsed and validated tableau row ready for Strong CG, scaled GMI, and multi-row aggregation.
#[derive(Debug, Clone)]
struct ParsedTableauRow {
    basic_col: u32,
    basic_val: f64,
    terms: Vec<ShiftedNbTerm>,
    /// Largest continuous non-basic coefficient magnitude in this row (0 if pure integer).
    max_cont_alpha: f64,
}

/// Reusable workspace for Strong CG and Strengthened Tableau / Base-Row Aggregation cuts.
#[derive(Debug, Clone)]
pub struct StrongCgGenerator {
    pub config: StrongCgConfig,
    pub stats: StrongCgStats,
    nb_accum: IndexedVec,
    agg_accum: IndexedVec,
    agg_err: Vec<f64>,
    agg_abs: Vec<f64>,
    agg_inexact: Vec<bool>,
    row_dedup: IndexedVec,
    base_int_accum: IndexedVec,
    int_err: Vec<f64>,
    int_abs: Vec<f64>,
    int_inexact: Vec<bool>,
    cut_accum: IndexedVec,
    max_contrib: Vec<f64>,
    row_all_int_coeffs: Vec<bool>,
}

impl StrongCgGenerator {
    /// Creates a new `StrongCgGenerator` with the given configuration.
    pub fn new(config: StrongCgConfig) -> Self {
        Self {
            config,
            stats: StrongCgStats::default(),
            nb_accum: IndexedVec::new(0),
            agg_accum: IndexedVec::new(0),
            agg_err: Vec::new(),
            agg_abs: Vec::new(),
            agg_inexact: Vec::new(),
            row_dedup: IndexedVec::new(0),
            base_int_accum: IndexedVec::new(0),
            int_err: Vec::new(),
            int_abs: Vec::new(),
            int_inexact: Vec::new(),
            cut_accum: IndexedVec::new(0),
            max_contrib: Vec::new(),
            row_all_int_coeffs: Vec::new(),
        }
    }

    /// Creates a `StrongCgGenerator` with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(StrongCgConfig::default())
    }

    /// Resets accumulated diagnostic statistics.
    pub fn reset_stats(&mut self) {
        self.stats = StrongCgStats::default();
    }

    /// Separates Strong CG, integer-scaled GMI, and continuous-canceling multi-row tableau
    /// aggregation cuts from simplex `TableauRow`s.
    pub fn generate_from_tableau(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        basis: &Basis,
        rows: &[TableauRow],
    ) -> Vec<Cut> {
        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        if rows.is_empty() || n_cols == 0 || x_lp.len() != n_cols {
            return Vec::new();
        }
        if !x_lp.iter().all(|v| v.is_finite())
            || basis.col_status.len() != n_cols
            || basis.row_status.len() != n_rows
        {
            return Vec::new();
        }

        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };
        let csr = csr_cow.as_ref();

        self.ensure_workspace(n_cols, n_rows, mip, csr);

        // Step 1: Parse and strictly validate all candidate fractional basic integer rows.
        let mut parsed: Vec<ParsedTableauRow> = Vec::with_capacity(rows.len());
        for row in rows {
            self.stats.tableau_rows_examined += 1;
            if let Some(p) = self.parse_tableau_row(mip, csr, x_lp, basis, row) {
                parsed.push(p);
            }
        }

        if parsed.is_empty() {
            return Vec::new();
        }

        // Prioritize rows closest to fractionality 0.5 first.
        parsed.sort_by(|a, b| {
            let fa = (a.basic_val - a.basic_val.floor() - 0.5).abs();
            let fb = (b.basic_val - b.basic_val.floor() - 0.5).abs();
            fa.total_cmp(&fb)
        });

        let mut cuts: Vec<Cut> = Vec::new();

        // Step 2: Single-row Strong CG (both +row and -row orientations when continuous
        // non-basics are one-sided) + integer-scaled rank-1 GMI (`k in {2, 3}`).
        for p in &parsed {
            if self.config.max_cuts > 0 && cuts.len() >= self.config.max_cuts {
                break;
            }
            let f0 = p.basic_val - p.basic_val.floor();

            // Check exact one-sidedness of continuous non-basic coefficients (never drop negative slack!).
            let mut all_cont_nonneg = true;
            let mut all_cont_nonpos = true;
            for t in &p.terms {
                if !t.is_int {
                    if t.shifted_alpha < 0.0 {
                        all_cont_nonneg = false;
                    }
                    if t.shifted_alpha > 0.0 {
                        all_cont_nonpos = false;
                    }
                }
            }

            if all_cont_nonneg {
                if let Some(k) = strong_cg_k(f0, self.config.max_k) {
                    if let Some(cut) =
                        self.build_tableau_strong_cg(mip, csr, x_lp, &p.terms, f0, k, false)
                    {
                        if self.push_dedup(&mut cuts, cut) {
                            self.stats.tableau_strong_cg_cuts += 1;
                        }
                    }
                    // When f0 is near 0.5, k+1 gives a complementary Strong CG split on (0.75, 1).
                    if k == 1 && self.config.max_k >= 2 && (f0 - 0.5).abs() <= 0.15 {
                        if let Some(cut) =
                            self.build_tableau_strong_cg(mip, csr, x_lp, &p.terms, f0, 2, false)
                        {
                            if self.push_dedup(&mut cuts, cut) {
                                self.stats.tableau_strong_cg_cuts += 1;
                            }
                        }
                    }
                }
            }

            if all_cont_nonpos && (self.config.max_cuts == 0 || cuts.len() < self.config.max_cuts) {
                let f0_neg = 1.0 - f0;
                if let Some(k) = strong_cg_k(f0_neg, self.config.max_k) {
                    if let Some(cut) =
                        self.build_tableau_strong_cg(mip, csr, x_lp, &p.terms, f0_neg, k, true)
                    {
                        if self.push_dedup(&mut cuts, cut) {
                            self.stats.tableau_strong_cg_cuts += 1;
                        }
                    }
                }
            }

            // Integer-scaled rank-1 GMI (`k in {2, 3}`) when k * f0 lands near 0.5.
            if self.config.use_scaled_tableau_gmi
                && (self.config.max_cuts == 0 || cuts.len() < self.config.max_cuts)
            {
                let dist_1 = (f0 - 0.5).abs();
                for mult in [2_i32, 3_i32] {
                    let mf = mult as f64;
                    let scaled_b = mf * p.basic_val;
                    let f_scaled = scaled_b - scaled_b.floor();
                    if f_scaled < self.config.min_frac || f_scaled > 1.0 - self.config.min_frac {
                        continue;
                    }
                    let dist_m = (f_scaled - 0.5).abs();
                    if dist_m + 0.05 < dist_1 {
                        if let Some(cut) = self.build_scaled_tableau_gmi(
                            mip,
                            csr,
                            x_lp,
                            &p.terms,
                            mf,
                            f_scaled,
                        ) {
                            if self.push_dedup(&mut cuts, cut) {
                                self.stats.tableau_scaled_gmi_cuts += 1;
                            }
                        }
                    }
                }
            }
        }

        // Step 3: Multi-row tableau aggregation canceling large shared continuous columns!
        if (self.config.max_cuts == 0 || cuts.len() < self.config.max_cuts)
            && parsed.len() >= 2
            && self.config.max_tableau_pairs > 0
        {
            self.separate_tableau_pair_aggregations(mip, csr, x_lp, &parsed, &mut cuts);
        }

        cuts
    }

    /// Separates Strong CG and continuous-canceling multi-row MIR cuts directly from base LP
    /// constraint rows (with optional VUB/VLB tables and dual multipliers).
    pub fn generate_from_base_rows(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        dual: Option<&[f64]>,
        extra_vbounds: Option<&VarBoundTable>,
        lifted_bounds: Option<&[LiftedVarBound]>,
    ) -> Vec<Cut> {
        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        if n_cols == 0 || n_rows == 0 || x_lp.len() != n_cols {
            return Vec::new();
        }
        if !x_lp.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }

        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };
        let csr = csr_cow.as_ref();

        self.ensure_workspace(n_cols, n_rows, mip, csr);

        let mut vbounds = VarBoundTable::extract_from_mip(mip);
        if let Some(extra) = extra_vbounds {
            vbounds.extend_from(extra);
        }
        if let Some(lbs) = lifted_bounds {
            for lb in lbs {
                let kind = match lb.bound_type {
                    BoundType::Upper => VarBoundKind::Upper,
                    BoundType::Lower => VarBoundKind::Lower,
                };
                vbounds.add(nm_cuts_gmi::VarBound {
                    cont_col: lb.var,
                    int_col: lb.bin_col,
                    coeff: lb.slope,
                    offset: lb.base,
                    kind,
                });
            }
        }

        let mut activities = vec![0.0_f64; n_rows];
        csr.mul_vec(x_lp, &mut activities);

        let mut seeds: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let nnz = csr.row_nnz(i);
            if nnz == 0 || (self.config.max_base_nnz > 0 && nnz > self.config.max_base_nnz) {
                continue;
            }
            let (lo, hi) = mip.lp.row_bounds(i);
            let act = activities[i];
            let dual_mag = dual
                .and_then(|d| d.get(i).copied())
                .filter(|v| v.is_finite())
                .map_or(0.0, f64::abs);

            if hi.is_finite() {
                let slack = (hi - act).max(0.0);
                if slack <= self.config.max_row_slack {
                    let score = dual_mag + 1.0 / (1e-3 + slack);
                    seeds.push((i, 1.0, hi, slack, score));
                }
            }
            if lo.is_finite() {
                let slack = (act - lo).max(0.0);
                if slack <= self.config.max_row_slack {
                    let score = dual_mag + 1.0 / (1e-3 + slack);
                    seeds.push((i, -1.0, -lo, slack, score));
                }
            }
        }

        seeds.sort_by(|a, b| b.4.total_cmp(&a.4));

        let mut cuts: Vec<Cut> = Vec::new();
        let mut row_cols: Vec<u32> = Vec::new();
        let mut row_vals: Vec<f64> = Vec::new();

        let phase1_cap = if self.config.max_cuts > 0 {
            self.config.max_cuts
        } else {
            usize::MAX
        };
        let total_cap = if self.config.max_cuts > 0 {
            self.config.max_cuts.saturating_mul(2)
        } else {
            usize::MAX
        };

        // Phase 1: Single-row Strong CG / MIR on base rows.
        for &(row_i, sign, rhs, _slack, _) in &seeds {
            if cuts.len() >= phase1_cap {
                break;
            }
            let (cols, vals) = csr.row(row_i);
            row_cols.clear();
            row_vals.clear();
            row_cols.extend_from_slice(cols);
            if sign > 0.0 {
                row_vals.extend_from_slice(vals);
            } else {
                row_vals.extend(vals.iter().map(|&v| -v));
            }
            self.stats.base_rows_examined += 1;
            if let Some((cut, is_scg)) =
                self.separate_base_inequality(mip, x_lp, &row_cols, &row_vals, rhs, &vbounds)
            {
                if self.push_dedup(&mut cuts, cut) {
                    if is_scg {
                        self.stats.base_strong_cg_cuts += 1;
                    } else {
                        self.stats.base_mir_cuts += 1;
                    }
                }
            }
        }

        // Phase 2: Multi-row aggregation canceling large / interior continuous columns!
        let phase1_len = cuts.len();
        if self.config.max_agg_rows >= 2 && cuts.len() < total_cap {
            let mut used_rows = vec![false; n_rows];
            let mut agg_seeds_examined = 0usize;
            let max_seeds = 256usize;

            for &(seed_r, seed_sign, seed_rhs, _, _) in &seeds {
                if agg_seeds_examined >= max_seeds {
                    break;
                }
                if cuts.len() >= total_cap {
                    break;
                }
                let (sc, _) = csr.row(seed_r);
                if sc.len() == 2
                    && (mip.var_types[sc[0] as usize].is_integral()
                        ^ mip.var_types[sc[1] as usize].is_integral())
                {
                    continue;
                }
                agg_seeds_examined += 1;
                self.run_cont_canceling_base_agg(
                    mip,
                    csr,
                    x_lp,
                    &activities,
                    &vbounds,
                    seed_r,
                    seed_sign,
                    seed_rhs,
                    &mut used_rows,
                    total_cap,
                    &mut cuts,
                );
            }
        }

        if self.config.max_cuts > 0 && cuts.len() > self.config.max_cuts {
            let mut phase2 = cuts.split_off(phase1_len.min(cuts.len()));
            cuts.sort_by(|a, b| b.efficacy(x_lp).total_cmp(&a.efficacy(x_lp)));
            phase2.sort_by(|a, b| b.efficacy(x_lp).total_cmp(&a.efficacy(x_lp)));
            let target_p2 = (self.config.max_cuts / 2).min(phase2.len());
            let target_p1 = (self.config.max_cuts - target_p2).min(cuts.len());
            let extra_p2 = (self.config.max_cuts - target_p1).min(phase2.len());
            cuts.truncate(target_p1);
            phase2.truncate(extra_p2);
            cuts.extend(phase2);
        }

        cuts
    }

    fn ensure_workspace(
        &mut self,
        n_cols: usize,
        n_rows: usize,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
    ) {
        let total = n_cols + n_rows;
        if self.nb_accum.dim() != total {
            self.nb_accum.resize(total);
        }
        if self.agg_accum.dim() != n_cols {
            self.agg_accum.resize(n_cols);
        }
        if self.agg_err.len() != n_cols {
            self.agg_err.resize(n_cols, 0.0);
            self.agg_abs.resize(n_cols, 0.0);
            self.agg_inexact.resize(n_cols, false);
        }
        if self.row_dedup.dim() != n_cols {
            self.row_dedup.resize(n_cols);
        }
        if self.base_int_accum.dim() != n_cols {
            self.base_int_accum.resize(n_cols);
        }
        if self.int_err.len() != n_cols {
            self.int_err.resize(n_cols, 0.0);
            self.int_abs.resize(n_cols, 0.0);
            self.int_inexact.resize(n_cols, false);
        }
        if self.cut_accum.dim() != n_cols {
            self.cut_accum.resize(n_cols);
        }
        if self.max_contrib.len() != n_cols {
            self.max_contrib.resize(n_cols, 0.0);
        }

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

    fn parse_tableau_row(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        basis: &Basis,
        row: &TableauRow,
    ) -> Option<ParsedTableauRow> {
        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        let total_vars = n_cols + n_rows;

        let basic_col = row.basic_col as usize;
        if basic_col >= n_cols || !mip.var_types[basic_col].is_integral() {
            return None;
        }
        let x_b = row.basic_val;
        if !x_b.is_finite()
            || x_b.abs() > 1e12
            || (x_b - x_lp[basic_col]).abs() > 1e-6 * (1.0 + x_b.abs())
        {
            return None;
        }
        let f0 = x_b - x_b.floor();
        if f0 < self.config.min_frac || f0 > 1.0 - self.config.min_frac {
            return None;
        }

        self.nb_accum.clear();
        for (&var_idx, &alpha) in row.nonbasic_vars.iter().zip(row.nonbasic_coeffs.iter()) {
            let v = var_idx as usize;
            if v >= total_vars || !alpha.is_finite() {
                return None;
            }
            self.nb_accum.add(v, alpha);
        }

        let mut terms: Vec<ShiftedNbTerm> = Vec::with_capacity(self.nb_accum.nnz());
        let mut max_cont_alpha = 0.0_f64;

        for &var_idx in self.nb_accum.indices() {
            let v = var_idx as usize;
            let alpha = self.nb_accum.get(v);
            if v == basic_col {
                if (alpha - 1.0).abs() <= 1e-12 {
                    continue;
                }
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
                return None;
            }
            if status == BasisStatus::Free {
                if alpha.abs() > self.config.free_zero_tol {
                    return None;
                }
                continue;
            }
            if alpha == 0.0 {
                continue;
            }
            if alpha.abs() > self.config.max_abs_alpha {
                return None;
            }

            if v < n_cols {
                let l = mip.lp.lower[v];
                let u = mip.lp.upper[v];
                let xv = x_lp[v];
                if l.is_finite() && u.is_finite() && (u - l).abs() == 0.0 {
                    if (xv - l).abs() > 1e-6 * (1.0 + l.abs()) {
                        return None;
                    }
                    continue;
                }
                let (shifted_alpha, bound, is_upper_side) = match status {
                    BasisStatus::AtLower => {
                        if !l.is_finite() || (xv - l).abs() > 1e-6 * (1.0 + l.abs()) {
                            return None;
                        }
                        (alpha, l, false)
                    }
                    BasisStatus::AtUpper => {
                        if !u.is_finite() || (xv - u).abs() > 1e-6 * (1.0 + u.abs()) {
                            return None;
                        }
                        (-alpha, u, true)
                    }
                    _ => return None,
                };
                let is_int = mip.var_types[v].is_integral() && is_exact_safe_int(bound);
                if !is_int && shifted_alpha.abs() > max_cont_alpha {
                    max_cont_alpha = shifted_alpha.abs();
                }
                terms.push(ShiftedNbTerm {
                    var: var_idx,
                    shifted_alpha,
                    bound,
                    is_upper_side,
                    is_int,
                });
            } else {
                let k = v - n_cols;
                let (row_lo, row_hi) = mip.lp.row_bounds(k);
                let (cols, vals) = csr.row(k);
                let mut act_k = 0.0;
                for (&col, &a_kj) in cols.iter().zip(vals.iter()) {
                    act_k += a_kj * x_lp[col as usize];
                }
                if !act_k.is_finite() {
                    return None;
                }
                let resolved = resolve_logical_slack(
                    self.config.logical_convention,
                    mip.lp.row_sense[k],
                    status,
                    alpha,
                    row_lo,
                    row_hi,
                );
                match resolved {
                    LogicalSlackState::FixedZero => {
                        if (act_k - row_lo).abs() > 1e-6 * (1.0 + row_lo.abs()) {
                            return None;
                        }
                        continue;
                    }
                    LogicalSlackState::Invalid => return None,
                    LogicalSlackState::Active {
                        shifted_alpha,
                        bound,
                        slack_is_upper_side,
                    } => {
                        if (act_k - bound).abs() > 1e-6 * (1.0 + bound.abs()) {
                            return None;
                        }
                        let is_int = self.row_all_int_coeffs[k] && is_exact_safe_int(bound);
                        if !is_int && shifted_alpha.abs() > max_cont_alpha {
                            max_cont_alpha = shifted_alpha.abs();
                        }
                        terms.push(ShiftedNbTerm {
                            var: var_idx,
                            shifted_alpha,
                            bound,
                            is_upper_side: slack_is_upper_side,
                            is_int,
                        });
                    }
                }
            }
        }

        if terms.is_empty() {
            return None;
        }
        terms.sort_unstable_by_key(|t| t.var);

        Some(ParsedTableauRow {
            basic_col: row.basic_col,
            basic_val: x_b,
            terms,
            max_cont_alpha,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_tableau_strong_cg(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        terms: &[ShiftedNbTerm],
        f0: f64,
        k: usize,
        negate_row: bool,
    ) -> Option<Cut> {
        let sign = if negate_row { -1.0 } else { 1.0 };
        self.cut_accum.clear();
        let mut touched: Vec<u32> = Vec::new();
        let mut cut_rhs = -1.0_f64;

        for t in terms {
            let alpha = sign * t.shifted_alpha;
            if alpha == 0.0 {
                continue;
            }
            // Guard fractional-part precision for Strong CG jump discontinuities.
            if alpha.abs() > 1e6 {
                clear_max_contrib(&mut self.max_contrib, &touched);
                return None;
            }
            let psi = if t.is_int {
                strong_cg_tableau_int_mult(alpha, f0, k)
            } else {
                // Continuous term MUST be >= 0 (exact zero tolerance; never drop negative slack!).
                if alpha < 0.0 {
                    clear_max_contrib(&mut self.max_contrib, &touched);
                    return None;
                }
                alpha / f0
            };
            if !psi.is_finite() {
                clear_max_contrib(&mut self.max_contrib, &touched);
                return None;
            }
            if psi == 0.0 {
                continue;
            }
            back_substitute_nb_term(
                mip.n_cols(),
                csr,
                t,
                psi,
                &mut self.cut_accum,
                &mut self.max_contrib,
                &mut touched,
                &mut cut_rhs,
            );
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Gmi,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, &touched);
        res.ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn build_scaled_tableau_gmi(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        terms: &[ShiftedNbTerm],
        scale: f64,
        f0: f64,
    ) -> Option<Cut> {
        self.cut_accum.clear();
        let mut touched: Vec<u32> = Vec::new();
        let mut cut_rhs = -1.0_f64;

        for t in terms {
            let alpha = scale * t.shifted_alpha;
            if alpha == 0.0 {
                continue;
            }
            if alpha.abs() > self.config.max_abs_alpha {
                clear_max_contrib(&mut self.max_contrib, &touched);
                return None;
            }
            let psi = if t.is_int {
                gmi_multiplier_int(alpha, f0)
            } else {
                gmi_multiplier_cont(alpha, f0)
            };
            if !psi.is_finite() {
                clear_max_contrib(&mut self.max_contrib, &touched);
                return None;
            }
            if psi == 0.0 {
                continue;
            }
            back_substitute_nb_term(
                mip.n_cols(),
                csr,
                t,
                psi,
                &mut self.cut_accum,
                &mut self.max_contrib,
                &mut touched,
                &mut cut_rhs,
            );
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Gmi,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, &touched);
        res.ok()
    }

    fn separate_tableau_pair_aggregations(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        parsed: &[ParsedTableauRow],
        cuts: &mut Vec<Cut>,
    ) {
        let cap = parsed.len().min(self.config.max_tableau_agg_rows);
        // Build inverted index from continuous non-basic variable -> list of (row_idx, alpha).
        let total_vars = mip.n_cols() + mip.n_rows();
        let mut cont_index: Vec<Vec<(usize, f64)>> = vec![Vec::new(); total_vars];
        let mut active_cont_vars: Vec<(f64, usize)> = Vec::new();

        for (ri, pr) in parsed[..cap].iter().enumerate() {
            if pr.max_cont_alpha <= 1e-6 {
                continue;
            }
            for t in &pr.terms {
                if !t.is_int && t.shifted_alpha.abs() > 1e-5 {
                    cont_index[t.var as usize].push((ri, t.shifted_alpha));
                }
            }
        }

        for (v, list) in cont_index.iter().enumerate() {
            if list.len() >= 2 {
                let max_a = list.iter().fold(0.0_f64, |acc, &(_, a)| acc.max(a.abs()));
                active_cont_vars.push((max_a, v));
            }
        }
        // Target the largest continuous non-basic columns first!
        active_cont_vars.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut pairs_tried = 0usize;
        let mut combined: Vec<ShiftedNbTerm> = Vec::new();

        for &(_, cont_v) in &active_cont_vars {
            if pairs_tried >= self.config.max_tableau_pairs
                || (self.config.max_cuts > 0 && cuts.len() >= self.config.max_cuts)
            {
                break;
            }
            let list = &cont_index[cont_v];
            let max_r = list.len().min(8);
            for a_idx in 0..max_r {
                for b_idx in (a_idx + 1)..max_r {
                    if pairs_tried >= self.config.max_tableau_pairs
                        || (self.config.max_cuts > 0 && cuts.len() >= self.config.max_cuts)
                    {
                        break;
                    }
                    let (r1, alpha1) = list[a_idx];
                    let (r2, alpha2) = list[b_idx];
                    if parsed[r1].basic_col == parsed[r2].basic_col {
                        continue;
                    }
                    pairs_tried += 1;
                    self.stats.tableau_pairs_tried += 1;

                    // Pick small integer multipliers (m1, m2) in {-4..=4} that best cancel
                    // `m1 * alpha1 + m2 * alpha2` while keeping `m1 * x_B1 + m2 * x_B2` fractional!
                    let best_mult = choose_canceling_int_pair(
                        alpha1,
                        alpha2,
                        parsed[r1].basic_val,
                        parsed[r2].basic_val,
                        self.config.min_frac,
                    );
                    let Some((m1, m2)) = best_mult else {
                        continue;
                    };

                    let comb_val = (m1 as f64) * parsed[r1].basic_val + (m2 as f64) * parsed[r2].basic_val;
                    let f0 = comb_val - comb_val.floor();
                    if f0 < self.config.min_frac || f0 > 1.0 - self.config.min_frac {
                        continue;
                    }

                    // Merge sorted term lists of r1 and r2 with exact TwoProd + TwoSum FMA residuals.
                    if !merge_tableau_terms(
                        &parsed[r1].terms,
                        m1 as f64,
                        &parsed[r2].terms,
                        m2 as f64,
                        &mut combined,
                    ) || combined.is_empty()
                    {
                        continue;
                    }

                    // Try exact GMI on the combined integer-basic row.
                    let mut best_cut: Option<(f64, Cut)> = None;
                    if let Some(cut) =
                        self.build_scaled_tableau_gmi(mip, csr, x_lp, &combined, 1.0, f0)
                    {
                        let eff = cut.efficacy(x_lp);
                        best_cut = Some((eff, cut));
                    }

                    // If combining rows made all continuous non-basics vanish or become one-sided,
                    // also try exact Letchford-Lodi Strong CG!
                    let mut all_nonneg = true;
                    let mut all_nonpos = true;
                    for t in &combined {
                        if !t.is_int {
                            if t.shifted_alpha < 0.0 {
                                all_nonneg = false;
                            }
                            if t.shifted_alpha > 0.0 {
                                all_nonpos = false;
                            }
                        }
                    }
                    if all_nonneg {
                        if let Some(k) = strong_cg_k(f0, self.config.max_k) {
                            if let Some(cut) = self.build_tableau_strong_cg(
                                mip, csr, x_lp, &combined, f0, k, false,
                            ) {
                                let eff = cut.efficacy(x_lp);
                                if best_cut.as_ref().map_or(true, |(be, _)| eff > *be) {
                                    best_cut = Some((eff, cut));
                                }
                            }
                        }
                    }
                    if all_nonpos {
                        let f0_neg = 1.0 - f0;
                        if let Some(k) = strong_cg_k(f0_neg, self.config.max_k) {
                            if let Some(cut) = self.build_tableau_strong_cg(
                                mip, csr, x_lp, &combined, f0_neg, k, true,
                            ) {
                                let eff = cut.efficacy(x_lp);
                                if best_cut.as_ref().map_or(true, |(be, _)| eff > *be) {
                                    best_cut = Some((eff, cut));
                                }
                            }
                        }
                    }

                    if let Some((_, cut)) = best_cut {
                        if self.push_dedup(cuts, cut) {
                            self.stats.tableau_agg_cuts += 1;
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cont_canceling_base_agg(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        activities: &[f64],
        vbounds: &VarBoundTable,
        seed_row: usize,
        seed_sign: f64,
        seed_rhs: f64,
        used_rows: &mut [bool],
        cut_cap: usize,
        cuts: &mut Vec<Cut>,
    ) {
        let mut used_list: Vec<usize> = Vec::with_capacity(self.config.max_agg_rows);
        let mut agg_touched: Vec<u32> = Vec::new();
        self.agg_accum.clear();
        let (cols, vals) = csr.row(seed_row);
        for (&c_u32, &v) in cols.iter().zip(vals.iter()) {
            let cu = c_u32 as usize;
            let sv = seed_sign * v;
            if sv == 0.0 {
                continue;
            }
            if !sv.is_finite() || sv.abs() > 1e12 {
                clear_agg_meta(&mut self.agg_err, &mut self.agg_abs, &mut self.agg_inexact, &agg_touched);
                return;
            }
            if self.agg_abs[cu] == 0.0 {
                agg_touched.push(c_u32);
            }
            self.agg_accum.set(cu, sv);
            self.agg_err[cu] = 0.0;
            self.agg_abs[cu] = sv.abs();
            self.agg_inexact[cu] = false;
        }
        let mut agg_rhs = seed_rhs;
        let mut agg_rhs_err = 0.0_f64;
        let mut agg_rhs_abs = seed_rhs.abs();
        used_rows[seed_row] = true;
        used_list.push(seed_row);

        let mut row_cols: Vec<u32> = Vec::new();
        let mut row_vals: Vec<f64> = Vec::new();

        for _step in 1..self.config.max_agg_rows {
            // Target the continuous variable with largest penalty `|r_j| * dist_to_bound`
            // (free/unbounded first, then largest |r_j| interior continuous columns!).
            let mut target: Option<(usize, f64, f64)> = None;
            for &c_u32 in &agg_touched {
                let j = c_u32 as usize;
                if mip.var_types[j].is_integral() {
                    continue;
                }
                let r_j = self.agg_accum.get(j) + self.agg_err[j];
                if r_j.abs() <= 1e-10 {
                    continue;
                }
                let l = mip.lp.lower[j];
                let u = mip.lp.upper[j];
                let dist_l = if l.is_finite() {
                    (x_lp[j] - l).max(0.0)
                } else {
                    1e6
                };
                let dist_u = if u.is_finite() {
                    (u - x_lp[j]).max(0.0)
                } else {
                    1e6
                };
                let bad_side_slack = if r_j < 0.0 { dist_u } else { dist_l };
                if bad_side_slack <= 1e-6 {
                    continue;
                }
                let prio = if !l.is_finite() && !u.is_finite() {
                    1e12 * r_j.abs()
                } else {
                    r_j.abs() * bad_side_slack.min(1e6)
                };
                if target.map_or(true, |(_, _, bp)| prio > bp) {
                    target = Some((j, r_j, prio));
                }
            }

            let Some((elim_col, r_k, _)) = target else {
                break;
            };

            let (col_rows, col_vals) = mip.lp.csc.col(elim_col);
            let mut best_partner: Option<(usize, f64, f64, f64)> = None;
            for (&cand_u32, &a_rk) in col_rows.iter().zip(col_vals.iter()) {
                let cand_r = cand_u32 as usize;
                if used_rows[cand_r] || a_rk.abs() <= 1e-10 {
                    continue;
                }
                if self.config.max_base_nnz > 0 && csr.row_nnz(cand_r) > self.config.max_base_nnz {
                    continue;
                }
                let (cc, _) = csr.row(cand_r);
                if cc.len() == 2
                    && (mip.var_types[cc[0] as usize].is_integral()
                        ^ mip.var_types[cc[1] as usize].is_integral())
                {
                    continue;
                }
                let mult = -r_k / a_rk;
                let am = mult.abs();
                if !mult.is_finite() || am < 1e-4 || am > 1e4 {
                    continue;
                }
                let (lo, hi) = mip.lp.row_bounds(cand_r);
                let (bound, slack) = if mult > 0.0 {
                    if !hi.is_finite() {
                        continue;
                    }
                    (hi, (hi - activities[cand_r]).max(0.0))
                } else {
                    if !lo.is_finite() {
                        continue;
                    }
                    (lo, (activities[cand_r] - lo).max(0.0))
                };
                if slack > self.config.max_row_slack {
                    continue;
                }
                let score = 1.0 / (1e-4 + slack * am) - 1e-3 * (csr.row_nnz(cand_r) as f64);
                if best_partner.map_or(true, |(_, _, _, bs)| score > bs) {
                    best_partner = Some((cand_r, mult, bound, score));
                }
            }

            let Some((partner_r, mult, partner_bound, _)) = best_partner else {
                break;
            };

            // Error-free TwoProd + TwoSum accumulation across the full multi-row chain.
            let (p_cols, p_vals) = csr.row(partner_r);
            let mut overflow_or_huge = false;
            for (&c_u32, &p_val) in p_cols.iter().zip(p_vals.iter()) {
                let cu = c_u32 as usize;
                if p_val == 0.0 {
                    continue;
                }
                let (prod, prod_err) = two_prod(mult, p_val);
                if !prod.is_finite() || !prod_err.is_finite() || prod.abs() > 1e12 {
                    overflow_or_huge = true;
                    break;
                }
                if self.agg_abs[cu] == 0.0 {
                    agg_touched.push(c_u32);
                }
                let cur = self.agg_accum.get(cu);
                let (sum, sum_err) = two_sum(cur, prod);
                if !sum.is_finite() || !sum_err.is_finite() {
                    overflow_or_huge = true;
                    break;
                }
                self.agg_accum.set(cu, sum);
                self.agg_err[cu] += prod_err + sum_err;
                self.agg_abs[cu] += prod.abs();
                if prod_err != 0.0
                    || sum_err != 0.0
                    || prod.is_subnormal()
                    || sum.is_subnormal()
                    || self.agg_abs[cu] > 1e13
                {
                    self.agg_inexact[cu] = true;
                }
            }
            if overflow_or_huge {
                break;
            }

            let (rp, rpe) = two_prod(mult, partner_bound);
            let (rs, rse) = two_sum(agg_rhs, rp);
            agg_rhs = rs;
            agg_rhs_err += rpe + rse;
            agg_rhs_abs += rp.abs();
            used_rows[partner_r] = true;
            used_list.push(partner_r);

            if !agg_rhs.is_finite() || !agg_rhs_err.is_finite() || agg_rhs_abs > 1e13 {
                break;
            }

            // Build exact recombined row and guard EVERY touched column against catastrophic
            // cancellation across >= 2 rows (even when mult == 1.0!).
            row_cols.clear();
            row_vals.clear();
            let mut eval_rhs = agg_rhs + agg_rhs_err + 1e-13 * agg_rhs_abs;
            let mut cancel_unsafe = false;

            for &c_u32 in &agg_touched {
                let cu = c_u32 as usize;
                let abs_c = self.agg_abs[cu];
                if abs_c > 1e13 {
                    cancel_unsafe = true;
                    break;
                }
                let val = self.agg_accum.get(cu) + self.agg_err[cu];
                if !val.is_finite() {
                    cancel_unsafe = true;
                    break;
                }
                let l = mip.lp.lower[cu];
                let u = mip.lp.upper[cu];
                let heavy_cancel = abs_c > 0.0 && val.abs() <= 1e-10 * abs_c;

                if heavy_cancel || self.agg_inexact[cu] {
                    if self.agg_inexact[cu] && heavy_cancel {
                        // Inexact cancellation near zero: require both finite bounds and add
                        // conservative error envelope to eval_rhs.
                        if !l.is_finite() || !u.is_finite() {
                            cancel_unsafe = true;
                            break;
                        }
                        let bmax = l.abs().max(u.abs());
                        let next = eval_rhs + 1e-13 * abs_c * bmax;
                        if !next.is_finite() {
                            cancel_unsafe = true;
                            break;
                        }
                        eval_rhs = next;
                    }
                    if val != 0.0 && val.abs() <= 1e-12 * abs_c {
                        // Conservatively absorb tiny residual using finite bound if available.
                        if val > 0.0 && l.is_finite() {
                            let next = eval_rhs - val * l;
                            if next.is_finite() {
                                eval_rhs = next;
                                continue;
                            }
                        } else if val < 0.0 && u.is_finite() {
                            let next = eval_rhs - val * u;
                            if next.is_finite() {
                                eval_rhs = next;
                                continue;
                            }
                        } else {
                            cancel_unsafe = true;
                            break;
                        }
                    }
                }
                if val != 0.0 {
                    row_cols.push(c_u32);
                    row_vals.push(val);
                }
            }

            if cancel_unsafe
                || !eval_rhs.is_finite()
                || row_cols.is_empty()
                || (self.config.max_base_nnz > 0 && row_cols.len() > self.config.max_base_nnz)
            {
                break;
            }

            self.stats.base_agg_rows_tried += 1;
            if let Some((cut, is_scg)) =
                self.separate_base_inequality(mip, x_lp, &row_cols, &row_vals, eval_rhs, vbounds)
            {
                if self.push_dedup(cuts, cut) {
                    if is_scg {
                        self.stats.base_strong_cg_cuts += 1;
                    } else {
                        self.stats.base_mir_cuts += 1;
                    }
                }
                if cuts.len() >= cut_cap {
                    break;
                }
            }
        }

        clear_agg_meta(
            &mut self.agg_err,
            &mut self.agg_abs,
            &mut self.agg_inexact,
            &agg_touched,
        );
        for r in used_list {
            used_rows[r] = false;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_base_inequality(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vbounds: &VarBoundTable,
    ) -> Option<(Cut, bool)> {
        let mut best: Option<(f64, Cut, bool)> = None;

        // Pass 0: complement strictly above midpoint; Pass 1: also at midpoint if any binary sits at 0.5.
        for comp_mid in [false, true] {
            if comp_mid {
                let has_mid = indices.iter().any(|&col| {
                    let j = col as usize;
                    mip.var_types[j].is_integral()
                        && mip.lp.lower[j].is_finite()
                        && mip.lp.upper[j].is_finite()
                        && (x_lp[j] - 0.5 * (mip.lp.lower[j] + mip.lp.upper[j])).abs() <= 1e-4
                });
                if !has_mid {
                    continue;
                }
            }
            if let Some((cut, is_scg)) = self.separate_base_with_policy(
                mip, x_lp, indices, coeffs, rhs, vbounds, comp_mid,
            ) {
                let eff = cut.efficacy(x_lp);
                if best.as_ref().map_or(true, |(be, _, _)| eff > *be) {
                    best = Some((eff, cut, is_scg));
                }
            }
        }

        best.map(|(_, c, s)| (c, s))
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_base_with_policy(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vbounds: &VarBoundTable,
        complement_at_midpoint: bool,
    ) -> Option<(Cut, bool)> {
        self.row_dedup.clear();
        for (&col, &a_val) in indices.iter().zip(coeffs.iter()) {
            let j = col as usize;
            if j >= mip.n_cols() || !a_val.is_finite() || a_val.abs() > 1e12 {
                return None;
            }
            if a_val != 0.0 {
                self.row_dedup.add(j, a_val);
            }
        }

        self.base_int_accum.clear();
        let mut int_touched: Vec<u32> = Vec::new();
        let mut b_work = rhs;
        let mut b_err = 0.0_f64;
        let mut b_abs = rhs.abs();
        let mut b_inexact = false;
        let mut cont_slacks: Vec<ContSlack> = Vec::new();

        for &col in self.row_dedup.indices() {
            let j = col as usize;
            let a_val = self.row_dedup.get(j);
            if a_val == 0.0 {
                continue;
            }
            if !a_val.is_finite() || a_val.abs() > 1e12 {
                clear_agg_meta(
                    &mut self.int_err,
                    &mut self.int_abs,
                    &mut self.int_inexact,
                    &int_touched,
                );
                return None;
            }
            if mip.var_types[j].is_integral() {
                if !add_int_term_compensated(
                    &mut self.base_int_accum,
                    &mut self.int_err,
                    &mut self.int_abs,
                    &mut self.int_inexact,
                    &mut int_touched,
                    j,
                    a_val,
                    0.0,
                ) {
                    clear_agg_meta(
                        &mut self.int_err,
                        &mut self.int_abs,
                        &mut self.int_inexact,
                        &int_touched,
                    );
                    return None;
                }
            } else {
                let Some(chosen) = select_best_cont_bound(j, a_val, x_lp, mip, vbounds) else {
                    clear_agg_meta(
                        &mut self.int_err,
                        &mut self.int_abs,
                        &mut self.int_inexact,
                        &int_touched,
                    );
                    return None;
                };
                match chosen {
                    ChosenContBound::Lower { int_col, d, e } => {
                        if let Some(zi) = int_col {
                            let (p, pe) = two_prod(a_val, d);
                            if !p.is_finite()
                                || !pe.is_finite()
                                || p.abs() > 1e12
                                || !add_int_term_compensated(
                                    &mut self.base_int_accum,
                                    &mut self.int_err,
                                    &mut self.int_abs,
                                    &mut self.int_inexact,
                                    &mut int_touched,
                                    zi as usize,
                                    p,
                                    pe,
                                )
                            {
                                clear_agg_meta(
                                    &mut self.int_err,
                                    &mut self.int_abs,
                                    &mut self.int_inexact,
                                    &int_touched,
                                );
                                return None;
                            }
                        }
                        let (bp, bpe) = two_prod(-a_val, e);
                        let (bs, bse) = two_sum(b_work, bp);
                        b_work = bs;
                        b_err += bpe + bse;
                        b_abs += bp.abs();
                        if bpe != 0.0 || bse != 0.0 {
                            b_inexact = true;
                        }
                        if a_val < 0.0 {
                            cont_slacks.push(ContSlack {
                                cont_col: col,
                                vbound_int: int_col,
                                d,
                                e,
                                is_upper: false,
                                coeff: a_val,
                            });
                        }
                    }
                    ChosenContBound::Upper { int_col, d, e } => {
                        if let Some(zi) = int_col {
                            let (p, pe) = two_prod(a_val, d);
                            if !p.is_finite()
                                || !pe.is_finite()
                                || p.abs() > 1e12
                                || !add_int_term_compensated(
                                    &mut self.base_int_accum,
                                    &mut self.int_err,
                                    &mut self.int_abs,
                                    &mut self.int_inexact,
                                    &mut int_touched,
                                    zi as usize,
                                    p,
                                    pe,
                                )
                            {
                                clear_agg_meta(
                                    &mut self.int_err,
                                    &mut self.int_abs,
                                    &mut self.int_inexact,
                                    &int_touched,
                                );
                                return None;
                            }
                        }
                        let (bp, bpe) = two_prod(-a_val, e);
                        let (bs, bse) = two_sum(b_work, bp);
                        b_work = bs;
                        b_err += bpe + bse;
                        b_abs += bp.abs();
                        if bpe != 0.0 || bse != 0.0 {
                            b_inexact = true;
                        }
                        if a_val > 0.0 {
                            cont_slacks.push(ContSlack {
                                cont_col: col,
                                vbound_int: int_col,
                                d,
                                e,
                                is_upper: true,
                                coeff: -a_val,
                            });
                        }
                    }
                }
                if !b_work.is_finite() || !b_err.is_finite() || b_abs > 1e13 {
                    clear_agg_meta(
                        &mut self.int_err,
                        &mut self.int_abs,
                        &mut self.int_inexact,
                        &int_touched,
                    );
                    return None;
                }
            }
        }

        if int_touched.is_empty() {
            return None;
        }

        b_work += b_err;
        if b_inexact {
            b_work += 1e-13 * b_abs;
        }

        let mut shifted_ints: Vec<ShiftedIntTerm> = Vec::with_capacity(int_touched.len());
        let mut b_shifted = b_work;
        let mut has_free_int = false;
        let mut int_cancel_unsafe = false;

        for &col in &int_touched {
            let j = col as usize;
            let abs_j = self.int_abs[j];
            if abs_j > 1e13 {
                int_cancel_unsafe = true;
                break;
            }
            let a_j = self.base_int_accum.get(j) + self.int_err[j];
            if !a_j.is_finite() {
                int_cancel_unsafe = true;
                break;
            }
            let heavy_cancel = abs_j > 0.0 && a_j.abs() <= 1e-10 * abs_j;
            if self.int_inexact[j] && heavy_cancel {
                let l = mip.lp.lower[j];
                let u = mip.lp.upper[j];
                if !l.is_finite() || !u.is_finite() {
                    int_cancel_unsafe = true;
                    break;
                }
                b_shifted += 1e-13 * abs_j * l.abs().max(u.abs());
            }
            if a_j == 0.0 {
                continue;
            }
            let (raw_l, raw_u) = if mip.var_types[j] == nm_core::VarType::Binary {
                (mip.lp.lower[j].max(0.0), mip.lp.upper[j].min(1.0))
            } else {
                (mip.lp.lower[j], mip.lp.upper[j])
            };
            let l_opt = safe_int_lower(raw_l);
            let u_opt = safe_int_upper(raw_u);

            match (l_opt, u_opt) {
                (Some(l), Some(u)) => {
                    if l > u {
                        int_cancel_unsafe = true;
                        break;
                    }
                    if (u - l).abs() == 0.0 {
                        b_shifted -= a_j * l;
                        continue;
                    }
                    let mid = 0.5 * (l + u);
                    let use_upper = if complement_at_midpoint {
                        x_lp[j] >= mid - 1e-9
                    } else {
                        x_lp[j] > mid + 1e-9
                    };
                    if use_upper {
                        b_shifted -= a_j * u;
                        shifted_ints.push(ShiftedIntTerm {
                            col,
                            tilde_a: -a_j,
                            mode: IntShiftMode::Upper(u),
                        });
                    } else {
                        b_shifted -= a_j * l;
                        shifted_ints.push(ShiftedIntTerm {
                            col,
                            tilde_a: a_j,
                            mode: IntShiftMode::Lower(l),
                        });
                    }
                }
                (Some(l), None) => {
                    b_shifted -= a_j * l;
                    shifted_ints.push(ShiftedIntTerm {
                        col,
                        tilde_a: a_j,
                        mode: IntShiftMode::Lower(l),
                    });
                }
                (None, Some(u)) => {
                    b_shifted -= a_j * u;
                    shifted_ints.push(ShiftedIntTerm {
                        col,
                        tilde_a: -a_j,
                        mode: IntShiftMode::Upper(u),
                    });
                }
                (None, None) => {
                    has_free_int = true;
                    shifted_ints.push(ShiftedIntTerm {
                        col,
                        tilde_a: a_j,
                        mode: IntShiftMode::FreeInt,
                    });
                }
            }
            if !b_shifted.is_finite() {
                int_cancel_unsafe = true;
                break;
            }
        }

        clear_agg_meta(
            &mut self.int_err,
            &mut self.int_abs,
            &mut self.int_inexact,
            &int_touched,
        );

        if int_cancel_unsafe || shifted_ints.is_empty() {
            return None;
        }

        // Build candidate divisors `delta`: 1.0, |tilde_a_j| of fractional integers, plus 2.0/3.0
        // (for strong CG / rank-1 rounding).
        let mut divisors: Vec<f64> = Vec::with_capacity(self.config.max_divisors.max(4));
        divisors.push(1.0);
        for term in &shifted_ints {
            let j = term.col as usize;
            let frac = (x_lp[j] - x_lp[j].round()).abs();
            let d = term.tilde_a.abs();
            if frac > 1e-6 && d >= 1e-6 && d <= 1e8 {
                push_unique_divisor(&mut divisors, d, self.config.max_divisors);
            }
        }
        for term in &shifted_ints {
            if divisors.len() >= self.config.max_divisors {
                break;
            }
            let d = term.tilde_a.abs();
            if d >= 1e-6 && d <= 1e8 {
                push_unique_divisor(&mut divisors, d, self.config.max_divisors);
            }
        }
        if divisors.len() < self.config.max_divisors {
            push_unique_divisor(&mut divisors, 2.0, self.config.max_divisors);
        }

        let pure_int_shifted = cont_slacks.is_empty();
        let mut best: Option<(f64, Cut, bool)> = None;
        let mut touched: Vec<u32> = Vec::new();

        for &delta in &divisors {
            let inv_delta = 1.0 / delta;
            let b_scaled = b_shifted * inv_delta;
            if !b_scaled.is_finite() || b_scaled.abs() > 1e9 {
                continue;
            }
            let b_floor = b_scaled.floor();
            let f0 = b_scaled - b_floor;
            if f0 < self.config.min_frac || f0 > 1.0 - self.config.min_frac {
                continue;
            }

            if has_free_int {
                let free_ok = shifted_ints.iter().all(|term| {
                    !matches!(term.mode, IntShiftMode::FreeInt)
                        || is_exact_safe_int(term.tilde_a * inv_delta)
                });
                if !free_ok {
                    continue;
                }
            }

            // 1. If no negative continuous slacks remain, apply exact Letchford-Lodi Strong CG!
            if pure_int_shifted && b_scaled.abs() <= 1e6 {
                if let Some(k) = strong_cg_k(f0, self.config.max_k) {
                    if let Some(cut) = self.materialize_base_strong_cg(
                        mip,
                        x_lp,
                        &shifted_ints,
                        inv_delta,
                        b_floor,
                        f0,
                        k,
                        &mut touched,
                    ) {
                        let eff = cut.efficacy(x_lp);
                        if best.as_ref().map_or(true, |(be, _, _)| eff > *be) {
                            best = Some((eff, cut, true));
                        }
                    }
                    // Also test k + 1 when f0 is near 0.5 (stronger on high-frac variables).
                    if k == 1 && self.config.max_k >= 2 && (f0 - 0.5).abs() <= 0.15 {
                        if let Some(cut) = self.materialize_base_strong_cg(
                            mip,
                            x_lp,
                            &shifted_ints,
                            inv_delta,
                            b_floor,
                            f0,
                            2,
                            &mut touched,
                        ) {
                            let eff = cut.efficacy(x_lp);
                            if best.as_ref().map_or(true, |(be, _, _)| eff > *be) {
                                best = Some((eff, cut, true));
                            }
                        }
                    }
                }
            }

            // 2. Always evaluate exact MIR (handles continuous slacks `cont_slacks` too).
            if let Some(cut) = self.materialize_base_mir(
                mip,
                x_lp,
                &shifted_ints,
                &cont_slacks,
                inv_delta,
                b_floor,
                f0,
                &mut touched,
            ) {
                let eff = cut.efficacy(x_lp);
                if best.as_ref().map_or(true, |(be, _, _)| eff > *be) {
                    best = Some((eff, cut, false));
                }
            }
        }

        best.map(|(_, c, s)| (c, s))
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_base_strong_cg(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        shifted_ints: &[ShiftedIntTerm],
        inv_delta: f64,
        b_floor: f64,
        f0: f64,
        k: usize,
        touched: &mut Vec<u32>,
    ) -> Option<Cut> {
        self.cut_accum.clear();
        touched.clear();
        let mut cut_rhs = b_floor;

        for term in shifted_ints {
            let scaled_a = term.tilde_a * inv_delta;
            if !scaled_a.is_finite() || scaled_a.abs() > 1e6 {
                clear_max_contrib(&mut self.max_contrib, touched);
                return None;
            }
            let gamma = match term.mode {
                IntShiftMode::FreeInt => scaled_a.round(),
                _ => strong_cg_int_coeff(scaled_a, f0, k),
            };
            if !gamma.is_finite() {
                clear_max_contrib(&mut self.max_contrib, touched);
                return None;
            }
            if gamma == 0.0 {
                continue;
            }
            let col = term.col as usize;
            match term.mode {
                IntShiftMode::Lower(l) => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, gamma);
                    cut_rhs += gamma * l;
                }
                IntShiftMode::Upper(u) => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, -gamma);
                    cut_rhs -= gamma * u;
                }
                IntShiftMode::FreeInt => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, gamma);
                }
            }
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Mir,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, touched);
        res.ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_base_mir(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        shifted_ints: &[ShiftedIntTerm],
        cont_slacks: &[ContSlack],
        inv_delta: f64,
        b_floor: f64,
        f0: f64,
        touched: &mut Vec<u32>,
    ) -> Option<Cut> {
        let inv_one_minus_f = 1.0 / (1.0 - f0);
        self.cut_accum.clear();
        touched.clear();
        let mut cut_rhs = b_floor;

        for term in shifted_ints {
            let scaled_a = term.tilde_a * inv_delta;
            if !scaled_a.is_finite() || scaled_a.abs() > 1e6 {
                clear_max_contrib(&mut self.max_contrib, touched);
                return None;
            }
            let gamma = match term.mode {
                IntShiftMode::FreeInt => scaled_a.round(),
                _ => mir_function(scaled_a, f0),
            };
            if !gamma.is_finite() {
                clear_max_contrib(&mut self.max_contrib, touched);
                return None;
            }
            if gamma == 0.0 {
                continue;
            }
            let col = term.col as usize;
            match term.mode {
                IntShiftMode::Lower(l) => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, gamma);
                    cut_rhs += gamma * l;
                }
                IntShiftMode::Upper(u) => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, -gamma);
                    cut_rhs -= gamma * u;
                }
                IntShiftMode::FreeInt => {
                    add_cut_coeff(&mut self.cut_accum, &mut self.max_contrib, touched, col, gamma);
                }
            }
        }

        for cs in cont_slacks {
            let gamma = (cs.coeff * inv_delta) * inv_one_minus_f;
            if !gamma.is_finite() || gamma.abs() > 1e9 {
                clear_max_contrib(&mut self.max_contrib, touched);
                return None;
            }
            if gamma == 0.0 {
                continue;
            }
            if !cs.is_upper {
                add_cut_coeff(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    touched,
                    cs.cont_col as usize,
                    gamma,
                );
                if let Some(zi) = cs.vbound_int {
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        touched,
                        zi as usize,
                        -gamma * cs.d,
                    );
                }
                cut_rhs += gamma * cs.e;
            } else {
                add_cut_coeff(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    touched,
                    cs.cont_col as usize,
                    -gamma,
                );
                if let Some(zi) = cs.vbound_int {
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        touched,
                        zi as usize,
                        gamma * cs.d,
                    );
                }
                cut_rhs -= gamma * cs.e;
            }
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Mir,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, touched);
        res.ok()
    }

    fn push_dedup(&mut self, cuts: &mut Vec<Cut>, candidate: Cut) -> bool {
        for existing in cuts.iter_mut() {
            if same_orientation(existing, &candidate)
                && existing.parallelism(&candidate) >= self.config.dedup_parallelism
            {
                self.stats.duplicates_filtered += 1;
                if candidate.norm_l2 > 0.0
                    && existing.norm_l2 > 0.0
                    && (candidate.rhs / candidate.norm_l2) < (existing.rhs / existing.norm_l2) - 1e-7
                {
                    *existing = candidate;
                }
                return false;
            }
        }
        cuts.push(candidate);
        true
    }
}

/// Convenience function to separate Strong CG and multi-row tableau cuts from simplex rows.
pub fn separate_strong_cg_tableau(
    mip: &MipProblem,
    x_lp: &[f64],
    basis: &Basis,
    rows: &[TableauRow],
    config: &StrongCgConfig,
) -> Vec<Cut> {
    let mut gen = StrongCgGenerator::new(*config);
    gen.generate_from_tableau(mip, x_lp, basis, rows)
}

/// Convenience function to separate Strong CG and continuous-canceling base-row MIR cuts.
pub fn separate_strong_cg_base_rows(
    mip: &MipProblem,
    x_lp: &[f64],
    dual: Option<&[f64]>,
    config: &StrongCgConfig,
) -> Vec<Cut> {
    let mut gen = StrongCgGenerator::new(*config);
    gen.generate_from_base_rows(mip, x_lp, dual, None, None)
}

#[derive(Debug, Clone, Copy)]
struct ContSlack {
    cont_col: u32,
    vbound_int: Option<u32>,
    d: f64,
    e: f64,
    is_upper: bool,
    coeff: f64,
}

#[derive(Debug, Clone, Copy)]
enum IntShiftMode {
    Lower(f64),
    Upper(f64),
    FreeInt,
}

#[derive(Debug, Clone, Copy)]
struct ShiftedIntTerm {
    col: u32,
    tilde_a: f64,
    mode: IntShiftMode,
}

#[derive(Debug, Clone, Copy)]
enum ChosenContBound {
    Lower { int_col: Option<u32>, d: f64, e: f64 },
    Upper { int_col: Option<u32>, d: f64, e: f64 },
}

fn select_best_cont_bound(
    j: usize,
    a_val: f64,
    x_lp: &[f64],
    mip: &MipProblem,
    vbounds: &VarBoundTable,
) -> Option<ChosenContBound> {
    let n_cols = mip.n_cols();
    let lower = &mip.lp.lower;
    let upper = &mip.lp.upper;
    let l = lower[j];
    let u = upper[j];
    let xj = x_lp[j];
    let mut best: Option<(f64, ChosenContBound)> = None;

    let mut consider = |slack: f64, bonus: f64, bound: ChosenContBound| {
        let score = slack.max(0.0) - bonus;
        if best.as_ref().map_or(true, |(bs, _)| score < *bs) {
            best = Some((score, bound));
        }
    };

    if l.is_finite() {
        let slack = (xj - l).max(0.0);
        // Prefer lower bound when a_val > 0 (drops out with zero negative slack!).
        let bonus = if slack <= 1e-6 && a_val > 0.0 { 2e-9 } else { 0.0 };
        consider(
            slack,
            bonus,
            ChosenContBound::Lower {
                int_col: None,
                d: 0.0,
                e: l,
            },
        );
    }
    if u.is_finite() {
        let slack = (u - xj).max(0.0);
        // Prefer upper bound when a_val < 0 (drops out with zero negative slack!).
        let bonus = if slack <= 1e-6 && a_val < 0.0 { 2e-9 } else { 0.0 };
        consider(
            slack,
            bonus,
            ChosenContBound::Upper {
                int_col: None,
                d: 0.0,
                e: u,
            },
        );
    }

    for vb in vbounds.vlbs(j) {
        let z = vb.int_col as usize;
        if vb.cont_col as usize != j
            || vb.kind != VarBoundKind::Lower
            || z >= n_cols
            || !mip.var_types[z].is_integral()
            || !vb.coeff.is_finite()
            || !vb.offset.is_finite()
            || vb.coeff.abs() > 1e6
            || vb.offset.abs() > 1e9
            || (!lower[z].is_finite() && !upper[z].is_finite())
        {
            continue;
        }
        let rhs_val = vb.coeff * x_lp[z] + vb.offset;
        let slack = (xj - rhs_val).max(0.0);
        let bonus = if slack <= 1e-6 && a_val > 0.0 {
            3e-9
        } else if slack <= 1e-6 {
            1e-9
        } else {
            0.0
        };
        consider(
            slack,
            bonus,
            ChosenContBound::Lower {
                int_col: Some(vb.int_col),
                d: vb.coeff,
                e: vb.offset,
            },
        );
    }

    for vb in vbounds.vubs(j) {
        let z = vb.int_col as usize;
        if vb.cont_col as usize != j
            || vb.kind != VarBoundKind::Upper
            || z >= n_cols
            || !mip.var_types[z].is_integral()
            || !vb.coeff.is_finite()
            || !vb.offset.is_finite()
            || vb.coeff.abs() > 1e6
            || vb.offset.abs() > 1e9
            || (!lower[z].is_finite() && !upper[z].is_finite())
        {
            continue;
        }
        let rhs_val = vb.coeff * x_lp[z] + vb.offset;
        let slack = (rhs_val - xj).max(0.0);
        let bonus = if slack <= 1e-6 && a_val < 0.0 {
            3e-9
        } else if slack <= 1e-6 {
            1e-9
        } else {
            0.0
        };
        consider(
            slack,
            bonus,
            ChosenContBound::Upper {
                int_col: Some(vb.int_col),
                d: vb.coeff,
                e: vb.offset,
            },
        );
    }

    best.map(|(_, b)| b)
}

/// Chooses small coprime integer multipliers `(m1, m2)` with `1 <= m1 <= 4, 1 <= |m2| <= 4`
/// that significantly reduce `|m1 * alpha1 + m2 * alpha2|` while keeping `m1 * b1 + m2 * b2`
/// sufficiently fractional.
fn choose_canceling_int_pair(
    alpha1: f64,
    alpha2: f64,
    b1: f64,
    b2: f64,
    min_frac: f64,
) -> Option<(i32, i32)> {
    const CANDIDATES: &[(i32, i32)] = &[
        (1, 1),
        (1, -1),
        (1, 2),
        (1, -2),
        (2, 1),
        (2, -1),
        (1, 3),
        (1, -3),
        (3, 1),
        (3, -1),
        (2, 3),
        (2, -3),
        (3, 2),
        (3, -2),
        (1, 4),
        (1, -4),
        (4, 1),
        (4, -1),
    ];

    let baseline = alpha1.abs().min(alpha2.abs());
    let mut best: Option<(f64, i32, i32)> = None;

    for &(m1, m2) in CANDIDATES {
        let comb_b = (m1 as f64) * b1 + (m2 as f64) * b2;
        let f = comb_b - comb_b.floor();
        if f < min_frac || f > 1.0 - min_frac {
            continue;
        }
        let residual = ((m1 as f64) * alpha1 + (m2 as f64) * alpha2).abs();
        // Require meaningful cancellation relative to the smaller of the two coefficients.
        if residual > 0.25 * baseline {
            continue;
        }
        // Score prefers tiny residual and fractionality close to 0.5, penalizing large multipliers.
        let norm_res = residual / baseline.max(1e-12);
        let frac_pen = (f - 0.5).abs() * 0.25;
        let mult_pen = ((m1.abs() + m2.abs()) as f64) * 0.02;
        let score = norm_res + frac_pen + mult_pen;
        if best.as_ref().map_or(true, |(bs, _, _)| score < *bs) {
            best = Some((score, m1, m2));
        }
    }

    best.map(|(_, m1, m2)| (m1, m2))
}

/// Merges two sorted tableau term lists as `m1 * a + m2 * b` using exact error-free
/// `TwoProd` (`f64::mul_add`) + Knuth `TwoSum` arithmetic so inexact f64 zeros are NEVER
/// silently dropped on continuous columns. Returns `false` if any term suffers unresolvable
/// inexact cancellation or overflow.
fn merge_tableau_terms(
    a: &[ShiftedNbTerm],
    m1: f64,
    b: &[ShiftedNbTerm],
    m2: f64,
    out: &mut Vec<ShiftedNbTerm>,
) -> bool {
    out.clear();
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        let va = a[i].var;
        let vb = b[j].var;
        if va == vb {
            let mut t = a[i];
            let (p1, e1) = two_prod(m1, a[i].shifted_alpha);
            let (p2, e2) = two_prod(m2, b[j].shifted_alpha);
            if !p1.is_finite() || !p2.is_finite() || !e1.is_finite() || !e2.is_finite() {
                return false;
            }
            let (s, e3) = two_sum(p1, p2);
            let err_sum = (e1 + e2) + e3;
            let err_abs = e1.abs() + e2.abs() + e3.abs();
            let inexact =
                e1 != 0.0 || e2 != 0.0 || e3 != 0.0 || p1.is_subnormal() || p2.is_subnormal();
            let mag_sum = p1.abs() + p2.abs();

            if s == 0.0 {
                if err_sum == 0.0 {
                    if inexact {
                        // Error terms canceled/underflowed inexactly: abort pair safely.
                        return false;
                    }
                    // Exact mathematical zero: safe to omit.
                } else {
                    // Exact FMA residual is nonzero (e.g., `1*(1e8+1) + 3*(-a/3) = -3.725e-9`):
                    // if double-rounding occurred among error terms on a continuous column, abort.
                    if !t.is_int && err_sum.abs() <= 1e-12 * err_abs {
                        return false;
                    }
                    t.shifted_alpha = err_sum;
                    out.push(t);
                }
            } else {
                let (tot, tot_err) = two_sum(s, err_sum);
                if !tot.is_finite() || tot == 0.0 {
                    return false;
                }
                if !t.is_int
                    && (inexact || tot_err != 0.0)
                    && tot.abs() <= 1e-12 * mag_sum
                    && err_abs > 0.0
                    && err_sum.abs() <= 1e-12 * err_abs
                {
                    return false;
                }
                t.shifted_alpha = tot;
                out.push(t);
            }
            i += 1;
            j += 1;
        } else if va < vb {
            let mut t = a[i];
            t.shifted_alpha *= m1;
            if !t.shifted_alpha.is_finite() {
                return false;
            }
            out.push(t);
            i += 1;
        } else {
            let mut t = b[j];
            t.shifted_alpha *= m2;
            if !t.shifted_alpha.is_finite() {
                return false;
            }
            out.push(t);
            j += 1;
        }
    }
    while i < a.len() {
        let mut t = a[i];
        t.shifted_alpha *= m1;
        if !t.shifted_alpha.is_finite() {
            return false;
        }
        out.push(t);
        i += 1;
    }
    while j < b.len() {
        let mut t = b[j];
        t.shifted_alpha *= m2;
        if !t.shifted_alpha.is_finite() {
            return false;
        }
        out.push(t);
        j += 1;
    }
    true
}

/// Error-free product transformation: `a * b == p + err` exactly in real arithmetic.
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

/// Knuth error-free sum transformation: `a + b == s + err` exactly in real arithmetic.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    (s, err)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn add_int_term_compensated(
    accum: &mut IndexedVec,
    err_buf: &mut [f64],
    abs_buf: &mut [f64],
    inexact_buf: &mut [bool],
    touched: &mut Vec<u32>,
    col: usize,
    val: f64,
    val_err: f64,
) -> bool {
    if !val.is_finite() || !val_err.is_finite() {
        return false;
    }
    if abs_buf[col] == 0.0 {
        touched.push(col as u32);
    }
    let cur = accum.get(col);
    let (s, se) = two_sum(cur, val);
    if !s.is_finite() || !se.is_finite() {
        return false;
    }
    accum.set(col, s);
    err_buf[col] += val_err + se;
    abs_buf[col] += val.abs();
    if val_err != 0.0 || se != 0.0 || val.is_subnormal() || s.is_subnormal() || abs_buf[col] > 1e13
    {
        inexact_buf[col] = true;
    }
    true
}

#[inline]
fn clear_agg_meta(
    err_buf: &mut [f64],
    abs_buf: &mut [f64],
    inexact_buf: &mut [bool],
    touched: &[u32],
) {
    for &c in touched {
        let cu = c as usize;
        err_buf[cu] = 0.0;
        abs_buf[cu] = 0.0;
        inexact_buf[cu] = false;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn back_substitute_nb_term(
    n_cols: usize,
    csr: &nm_core::CsrMatrix,
    t: &ShiftedNbTerm,
    psi: f64,
    cut_accum: &mut IndexedVec,
    max_contrib: &mut [f64],
    touched: &mut Vec<u32>,
    cut_rhs: &mut f64,
) {
    let v = t.var as usize;
    if v < n_cols {
        if !t.is_upper_side {
            add_cut_coeff(cut_accum, max_contrib, touched, v, -psi);
            *cut_rhs -= psi * t.bound;
        } else {
            add_cut_coeff(cut_accum, max_contrib, touched, v, psi);
            *cut_rhs += psi * t.bound;
        }
    } else {
        let k = v - n_cols;
        let (cols, vals) = csr.row(k);
        let mult = if t.is_upper_side { psi } else { -psi };
        for (&col, &a_kj) in cols.iter().zip(vals.iter()) {
            add_cut_coeff(cut_accum, max_contrib, touched, col as usize, mult * a_kj);
        }
        *cut_rhs += mult * t.bound;
    }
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
        LogicalConvention::Activity => match status {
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
        LogicalConvention::NegActivity => match status {
            BasisStatus::AtLower if row_hi.is_finite() => LogicalSlackState::Active {
                shifted_alpha: alpha,
                bound: row_hi,
                slack_is_upper_side: true,
            },
            BasisStatus::AtUpper if row_lo.is_finite() => LogicalSlackState::Active {
                shifted_alpha: -alpha,
                bound: row_lo,
                slack_is_upper_side: false,
            },
            _ => LogicalSlackState::Invalid,
        },
        LogicalConvention::StandardSlack => match sense {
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
        },
    }
}

#[inline]
fn is_exact_safe_int(val: f64) -> bool {
    val.is_finite() && val.abs() <= 1e12 && val == val.round()
}

#[inline]
fn safe_int_lower(l: f64) -> Option<f64> {
    if !l.is_finite() || l.abs() > 1e12 {
        return None;
    }
    let r = l.round();
    if (l - r).abs() <= 1e-9 {
        Some(r)
    } else {
        Some((l - 1e-5).ceil())
    }
}

#[inline]
fn safe_int_upper(u: f64) -> Option<f64> {
    if !u.is_finite() || u.abs() > 1e12 {
        return None;
    }
    let r = u.round();
    if (u - r).abs() <= 1e-9 {
        Some(r)
    } else {
        Some((u + 1e-5).floor())
    }
}

#[inline]
fn push_unique_divisor(divisors: &mut Vec<f64>, candidate: f64, max_divisors: usize) {
    if max_divisors > 0 && divisors.len() >= max_divisors {
        return;
    }
    for &existing in divisors.iter() {
        if (existing - candidate).abs() <= 1e-9 * existing.max(candidate) {
            return;
        }
    }
    divisors.push(candidate);
}

#[inline]
fn same_orientation(a: &Cut, b: &Cut) -> bool {
    let mut dot = 0.0;
    let (mut i, mut j) = (0, 0);
    while i < a.indices.len() && j < b.indices.len() {
        if a.indices[i] == b.indices[j] {
            dot += a.coeffs[i] * b.coeffs[j];
            i += 1;
            j += 1;
        } else if a.indices[i] < b.indices[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    dot > 0.0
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
