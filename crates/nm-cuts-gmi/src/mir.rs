//! Complemented Mixed-Integer Rounding (c-MIR) cutting-plane generator.
//!
//! Implements single-row and multi-row aggregated c-MIR separation following
//! Marchand & Wolsey (2001), "Aggregation and Mixed Integer Rounding to Solve MIPs",
//! Operations Research 49(3):363-371:
//! - Automatic extraction of Variable Upper Bounds (VUB) and Variable Lower Bounds (VLB)
//!   for continuous variables from 2-variable problem constraints (plus optional external bounds).
//! - Multi-row aggregation (2 to 4 rows) eliminating interior/free continuous variables
//!   and combining active constraints sharing fractional integer variables.
//! - Complementing variables near their upper bounds, scaling by candidate divisors
//!   `delta in {1, |a_j|}`, applying the exact MIR inequality, un-complementing back to
//!   original variable space, and enforcing strict numerical hygiene.

use std::borrow::Cow;
use std::collections::HashSet;

use nm_core::{Cut, CutKind, IndexedVec, MipProblem};

use crate::hygiene::{
    finalize_le_cut, is_exact_safe_int, safe_int_lower, safe_int_upper, CutHygieneConfig,
};

/// Bound direction for a Variable Upper Bound (VUB) or Variable Lower Bound (VLB).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VarBoundKind {
    /// Variable lower bound: `x_cont >= coeff * x_int + offset`.
    Lower,
    /// Variable upper bound: `x_cont <= coeff * x_int + offset`.
    Upper,
}

/// Linear variable bound linking a continuous variable `cont_col` to an integral variable `int_col`:
/// - `VarBoundKind::Upper`: `x[cont_col] <= coeff * x[int_col] + offset`
/// - `VarBoundKind::Lower`: `x[cont_col] >= coeff * x[int_col] + offset`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarBound {
    pub cont_col: u32,
    pub int_col: u32,
    pub coeff: f64,
    pub offset: f64,
    pub kind: VarBoundKind,
}

/// Per-variable table of VUB and VLB relations for continuous variables.
#[derive(Debug, Clone, Default)]
pub struct VarBoundTable {
    vlbs: Vec<Vec<VarBound>>,
    vubs: Vec<Vec<VarBound>>,
}

impl VarBoundTable {
    /// Creates an empty table for `n_cols` columns.
    pub fn new(n_cols: usize) -> Self {
        Self {
            vlbs: vec![Vec::new(); n_cols],
            vubs: vec![Vec::new(); n_cols],
        }
    }

    /// Extracts all valid 2-variable VUB/VLB constraints directly from a `MipProblem`.
    pub fn extract_from_mip(mip: &MipProblem) -> Self {
        let n_cols = mip.n_cols();
        let mut table = Self::new(n_cols);
        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };

        for i in 0..mip.n_rows() {
            let (cols, vals) = csr_cow.row(i);
            if cols.len() != 2 {
                continue;
            }
            let c0 = cols[0] as usize;
            let c1 = cols[1] as usize;
            let t0 = mip.var_types[c0].is_integral();
            let t1 = mip.var_types[c1].is_integral();
            if t0 == t1 {
                continue;
            }
            let (cont_col, p, int_col, q) = if !t0 && t1 {
                (cols[0], vals[0], cols[1], vals[1])
            } else {
                (cols[1], vals[1], cols[0], vals[0])
            };
            if p.abs() <= 1e-12 || !p.is_finite() || !q.is_finite() {
                continue;
            }
            let (row_lo, row_hi) = mip.lp.row_bounds(i);
            let coeff = -q / p;
            if !coeff.is_finite() || coeff.abs() > 1e8 {
                continue;
            }

            if row_hi.is_finite() {
                let offset = row_hi / p;
                if offset.is_finite() && offset.abs() <= 1e9 {
                    if p > 0.0 {
                        table.add(VarBound {
                            cont_col,
                            int_col,
                            coeff,
                            offset,
                            kind: VarBoundKind::Upper,
                        });
                    } else {
                        table.add(VarBound {
                            cont_col,
                            int_col,
                            coeff,
                            offset,
                            kind: VarBoundKind::Lower,
                        });
                    }
                }
            }
            if row_lo.is_finite() {
                let offset = row_lo / p;
                if offset.is_finite() && offset.abs() <= 1e9 {
                    if p > 0.0 {
                        table.add(VarBound {
                            cont_col,
                            int_col,
                            coeff,
                            offset,
                            kind: VarBoundKind::Lower,
                        });
                    } else {
                        table.add(VarBound {
                            cont_col,
                            int_col,
                            coeff,
                            offset,
                            kind: VarBoundKind::Upper,
                        });
                    }
                }
            }
        }

        table
    }

    /// Adds a variable bound to the table.
    pub fn add(&mut self, vb: VarBound) {
        let c = vb.cont_col as usize;
        if c >= self.vlbs.len() {
            return;
        }
        match vb.kind {
            VarBoundKind::Lower => self.vlbs[c].push(vb),
            VarBoundKind::Upper => self.vubs[c].push(vb),
        }
    }

    /// Returns all VLBs recorded for `cont_col`.
    #[inline]
    pub fn vlbs(&self, cont_col: usize) -> &[VarBound] {
        self.vlbs.get(cont_col).map_or(&[], Vec::as_slice)
    }

    /// Returns all VUBs recorded for `cont_col`.
    #[inline]
    pub fn vubs(&self, cont_col: usize) -> &[VarBound] {
        self.vubs.get(cont_col).map_or(&[], Vec::as_slice)
    }

    /// Extends `self` with all bounds from `other`.
    pub fn extend_from(&mut self, other: &VarBoundTable) {
        for (dst, src) in self.vlbs.iter_mut().zip(other.vlbs.iter()) {
            dst.extend_from_slice(src);
        }
        for (dst, src) in self.vubs.iter_mut().zip(other.vubs.iter()) {
            dst.extend_from_slice(src);
        }
    }
}

/// Configuration for the c-MIR cut generator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirConfig {
    /// Minimum fractionality `min(f, 1 - f)` required on scaled RHS `b'`.
    pub min_frac: f64,
    /// Maximum number of c-MIR cuts returned per separation round (0 means unlimited).
    pub max_cuts: usize,
    /// Maximum number of base rows aggregated together (Marchand & Wolsey: 2 to 4).
    pub max_agg_rows: usize,
    /// Maximum seed rows inspected for multi-row continuous-elimination aggregation.
    pub max_agg_seeds: usize,
    /// Maximum LP slack on a seed row to consider it for c-MIR separation.
    pub max_row_slack: f64,
    /// Maximum number of candidate divisors `delta` tested per base inequality.
    pub max_divisors: usize,
    /// Maximum number of nonzeros allowed in a base or aggregated inequality before skipping.
    pub max_base_nnz: usize,
    /// Maximum parallelism allowed between two cuts emitted by the same c-MIR round.
    pub dedup_parallelism: f64,
    /// Enable VUB/VLB bound substitution for continuous variables.
    pub use_vub_vlb: bool,
    /// Enable multi-row aggregation (2 to `max_agg_rows` rows).
    pub use_aggregation: bool,
    /// Numerical hygiene settings.
    pub hygiene: CutHygieneConfig,
}

impl Default for MirConfig {
    fn default() -> Self {
        Self {
            min_frac: 0.01,
            max_cuts: 100,
            max_agg_rows: 6,
            max_agg_seeds: 512,
            max_row_slack: 1.0,
            max_divisors: 24,
            max_base_nnz: 500,
            dedup_parallelism: 0.999,
            use_vub_vlb: true,
            use_aggregation: true,
            hygiene: CutHygieneConfig::default(),
        }
    }
}

/// Diagnostic counters from a c-MIR separation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirStats {
    pub single_rows_tried: usize,
    pub agg_rows_tried: usize,
    pub divisors_tried: usize,
    pub cuts_generated: usize,
    pub duplicates_filtered: usize,
}

/// Exact Mixed-Integer Rounding (MIR) function:
///
/// ```text
/// G_f(a) = floor(a) + max(0, frac(a) - f) / (1 - f)
/// ```
///
/// Continuous, piecewise-linear, non-decreasing in `a` for any `f in (0, 1)`.
#[inline]
pub fn mir_function(a: f64, f: f64) -> f64 {
    let fl = a.floor();
    let fa = (a - fl).clamp(0.0, 1.0);
    if fa <= f {
        fl
    } else {
        fl + (fa - f) / (1.0 - f)
    }
}

/// Complemented Mixed-Integer Rounding (c-MIR) cut generator with reusable workspace.
#[derive(Debug, Clone)]
pub struct MirGenerator {
    pub config: MirConfig,
    pub stats: MirStats,
    agg_accum: IndexedVec,
    agg_err: Vec<f64>,
    agg_abs: Vec<f64>,
    agg_inexact: Vec<bool>,
    row_dedup: IndexedVec,
    base_int_accum: IndexedVec,
    cut_accum: IndexedVec,
    max_contrib: Vec<f64>,
}

#[derive(Debug, Clone, Copy)]
struct ContSlack {
    cont_col: u32,
    vbound_int: Option<u32>,
    d: f64,
    e: f64,
    is_upper: bool,
    /// Negative coefficient in the shifted inequality (always `< 0.0`).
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

impl MirGenerator {
    /// Creates a new `MirGenerator` with the given configuration.
    pub fn new(config: MirConfig) -> Self {
        Self {
            config,
            stats: MirStats::default(),
            agg_accum: IndexedVec::new(0),
            agg_err: Vec::new(),
            agg_abs: Vec::new(),
            agg_inexact: Vec::new(),
            row_dedup: IndexedVec::new(0),
            base_int_accum: IndexedVec::new(0),
            cut_accum: IndexedVec::new(0),
            max_contrib: Vec::new(),
        }
    }

    /// Creates a `MirGenerator` with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(MirConfig::default())
    }

    /// Resets accumulated diagnostic counters.
    pub fn reset_stats(&mut self) {
        self.stats = MirStats::default();
    }

    /// Generates single-row and multi-row aggregated c-MIR cuts for `mip` at LP solution `x_lp`.
    ///
    /// - `dual`: optional LP dual multipliers (length `n_rows`) used to prioritize active rows
    ///   and guide multi-row aggregation weights.
    /// - `extra_vbounds`: optional additional VUB/VLB table (for instance from probing).
    pub fn generate(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        dual: Option<&[f64]>,
        extra_vbounds: Option<&VarBoundTable>,
    ) -> Vec<Cut> {
        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        if n_cols == 0 || n_rows == 0 || x_lp.len() != n_cols {
            return Vec::new();
        }
        if !x_lp.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }

        self.ensure_workspace(n_cols);

        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };
        let csr = csr_cow.as_ref();

        let mut vbounds = if self.config.use_vub_vlb {
            VarBoundTable::extract_from_mip(mip)
        } else {
            VarBoundTable::new(n_cols)
        };
        if let Some(extra) = extra_vbounds {
            if self.config.use_vub_vlb {
                vbounds.extend_from(extra);
            }
        }

        // Precompute row activities and slacks at x_lp.
        let mut activities = vec![0.0_f64; n_rows];
        csr.mul_vec(x_lp, &mut activities);

        // Identify candidate single-row `<=` inequalities `(row_idx, sign, rhs, slack, priority)`.
        // sign == +1.0 means +a_i^T x <= U_i; sign == -1.0 means -a_i^T x <= -L_i.
        let mut seeds: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let (cols, _) = csr.row(i);
            if cols.is_empty() || (self.config.max_base_nnz > 0 && cols.len() > self.config.max_base_nnz)
            {
                continue;
            }
            let (lo, hi) = mip.lp.row_bounds(i);
            let act = activities[i];
            let dual_mag = dual
                .and_then(|d| d.get(i).copied())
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

        // Process tightest / highest dual weight rows first.
        seeds.sort_by(|a, b| b.4.total_cmp(&a.4));

        let mut cuts: Vec<Cut> = Vec::new();
        let mut row_buf_idx: Vec<u32> = Vec::new();
        let mut row_buf_val: Vec<f64> = Vec::new();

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

        // Phase 1: Single-row c-MIR.
        for &(row_i, sign, rhs, _slack, _score) in &seeds {
            if cuts.len() >= phase1_cap {
                break;
            }
            let (cols, vals) = csr.row(row_i);
            row_buf_idx.clear();
            row_buf_val.clear();
            row_buf_idx.extend_from_slice(cols);
            if sign > 0.0 {
                row_buf_val.extend_from_slice(vals);
            } else {
                row_buf_val.extend(vals.iter().map(|&v| -v));
            }
            self.stats.single_rows_tried += 1;
            if let Some(cut) =
                self.separate_base_row(mip, x_lp, &row_buf_idx, &row_buf_val, rhs, &vbounds)
            {
                self.push_dedup(&mut cuts, cut);
            }
        }

        // Phase 2: Multi-row aggregated c-MIR (Marchand & Wolsey 2001).
        // Always runs even if Phase 1 reached `max_cuts`, then merges Phase 1 + Phase 2 cleanly.
        let phase1_len = cuts.len();
        if self.config.use_aggregation && self.config.max_agg_rows >= 2 && cuts.len() < total_cap {
            // 2a. Continuous-variable elimination aggregation.
            // Filter out 2-variable (cont, int) VUB/VLB rows from aggregation seeds so they
            // never crowd out genuine multi-variable flow/constraint rows on large models.
            let mut used_rows = vec![false; n_rows];
            let mut seen_sets: HashSet<u64> = HashSet::new();
            let mut agg_seeds_examined = 0usize;
            let mut agg_steps_budget = 1_200usize;
            let max_agg_seeds = self.config.max_agg_seeds;

            for &(seed_row, seed_sign, seed_rhs, _seed_slack, _) in &seeds {
                if agg_seeds_examined >= max_agg_seeds || agg_steps_budget == 0 {
                    break;
                }
                if cuts.len() >= total_cap {
                    break;
                }
                if self.config.use_vub_vlb && is_two_var_vbound_row(mip, csr, seed_row) {
                    continue;
                }
                agg_seeds_examined += 1;
                self.run_cont_elim_aggregation(
                    mip,
                    csr,
                    x_lp,
                    &activities,
                    &vbounds,
                    seed_row,
                    seed_sign,
                    seed_rhs,
                    &mut used_rows,
                    &mut seen_sets,
                    &mut agg_steps_budget,
                    total_cap,
                    &mut cuts,
                );
            }

            // 2b. Active-row / dual-weighted pair aggregation sharing fractional integer variables.
            if cuts.len() < total_cap {
                self.run_active_pair_aggregation(
                    mip,
                    csr,
                    x_lp,
                    &seeds[..seeds.len().min(64)],
                    dual,
                    &vbounds,
                    total_cap,
                    &mut cuts,
                );
            }
        }

        if self.config.max_cuts > 0 && cuts.len() > self.config.max_cuts {
            merge_phase1_phase2_cuts(&mut cuts, phase1_len, self.config.max_cuts, x_lp);
        }

        cuts
    }

    /// Applies c-MIR (complementation, VUB/VLB bound substitution, divisor scaling, MIR,
    /// un-complementation, and hygiene) to a single valid `<=` inequality `sum coeffs[k] * x[indices[k]] <= rhs`.
    ///
    /// Returns the highest-efficacy valid cut found across candidate complementations and divisors.
    pub fn separate_base_row(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vbounds: &VarBoundTable,
    ) -> Option<Cut> {
        if indices.is_empty()
            || indices.len() != coeffs.len()
            || !rhs.is_finite()
            || x_lp.len() != mip.n_cols()
        {
            return None;
        }
        if !x_lp.iter().all(|v| v.is_finite()) {
            return None;
        }
        self.ensure_workspace(mip.n_cols());

        let mut best_cut: Option<(f64, Cut)> = None;

        // Pass 0: complement integer variables strictly above midpoint (x_j^* > (l+u)/2).
        if let Some(cut) = self.separate_with_comp_policy(mip, x_lp, indices, coeffs, rhs, vbounds, false)
        {
            let eff = cut.efficacy(x_lp);
            best_cut = Some((eff, cut));
        }

        // Pass 1: if any integer variable sits near midpoint (e.g. binary x_j^* == 0.5),
        // also test complementing at midpoint (`>= (l+u)/2`) to capture complementary cuts.
        let has_midpoint_int = indices.iter().any(|&col| {
            let j = col as usize;
            if !mip.var_types[j].is_integral() {
                return false;
            }
            let l = mip.lp.lower[j];
            let u = mip.lp.upper[j];
            l.is_finite() && u.is_finite() && (x_lp[j] - 0.5 * (l + u)).abs() <= 1e-4
        });
        if has_midpoint_int {
            if let Some(cut) =
                self.separate_with_comp_policy(mip, x_lp, indices, coeffs, rhs, vbounds, true)
            {
                let eff = cut.efficacy(x_lp);
                if best_cut.as_ref().map_or(true, |(best_eff, _)| eff > *best_eff) {
                    best_cut = Some((eff, cut));
                }
            }
        }

        best_cut.map(|(_, c)| c)
    }

    fn ensure_workspace(&mut self, n_cols: usize) {
        if self.agg_accum.dim() != n_cols {
            self.agg_accum.resize(n_cols);
        }
        if self.agg_err.len() != n_cols {
            self.agg_err.resize(n_cols, 0.0);
        }
        if self.agg_abs.len() != n_cols {
            self.agg_abs.resize(n_cols, 0.0);
        }
        if self.agg_inexact.len() != n_cols {
            self.agg_inexact.resize(n_cols, false);
        }
        if self.row_dedup.dim() != n_cols {
            self.row_dedup.resize(n_cols);
        }
        if self.base_int_accum.dim() != n_cols {
            self.base_int_accum.resize(n_cols);
        }
        if self.cut_accum.dim() != n_cols {
            self.cut_accum.resize(n_cols);
        }
        if self.max_contrib.len() != n_cols {
            self.max_contrib.resize(n_cols, 0.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_with_comp_policy(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vbounds: &VarBoundTable,
        complement_at_midpoint: bool,
    ) -> Option<Cut> {
        let lower = &mip.lp.lower;
        let upper = &mip.lp.upper;

        // Step 1: Deduplicate input entries and separate integer vs continuous terms;
        // substitute continuous bounds (simple or VUB/VLB).
        self.row_dedup.clear();
        for (&col, &a_val) in indices.iter().zip(coeffs.iter()) {
            let j = col as usize;
            if j >= mip.n_cols() || !a_val.is_finite() {
                return None;
            }
            if a_val != 0.0 {
                self.row_dedup.add(j, a_val);
            }
        }

        self.base_int_accum.clear();
        let mut b_work = rhs;
        let mut cont_slacks: Vec<ContSlack> = Vec::new();

        for &col in self.row_dedup.indices() {
            let j = col as usize;
            let a_val = self.row_dedup.get(j);
            if a_val == 0.0 {
                continue;
            }
            if !a_val.is_finite() {
                return None;
            }
            if mip.var_types[j].is_integral() {
                self.base_int_accum.add(j, a_val);
            } else {
                // Continuous variable: choose tightest valid bound (simple lower, simple upper, VLB, VUB).
                let chosen = select_best_cont_bound(j, a_val, x_lp, mip, vbounds)?;
                match chosen {
                    ChosenContBound::Lower { int_col, d, e } => {
                        // x_j = d * z + e + w, w >= 0
                        if let Some(zi) = int_col {
                            self.base_int_accum.add(zi as usize, a_val * d);
                        }
                        b_work -= a_val * e;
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
                        // If a_val > 0.0, a_val * w >= 0 is dropped validly.
                    }
                    ChosenContBound::Upper { int_col, d, e } => {
                        // x_j = d * z + e - w, w >= 0
                        if let Some(zi) = int_col {
                            self.base_int_accum.add(zi as usize, a_val * d);
                        }
                        b_work -= a_val * e;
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
                        // If a_val < 0.0, (-a_val) * w >= 0 is dropped validly.
                    }
                }
                if !b_work.is_finite() {
                    return None;
                }
            }
        }

        if self.base_int_accum.is_empty() {
            return None;
        }

        // Step 2: Shift or complement integer variables into non-negative integer variables.
        let mut shifted_ints: Vec<ShiftedIntTerm> = Vec::with_capacity(self.base_int_accum.nnz());
        let mut b_shifted = b_work;
        let mut has_free_int = false;

        for &col in self.base_int_accum.indices() {
            let j = col as usize;
            let a_j = self.base_int_accum.get(j);
            if a_j == 0.0 {
                continue;
            }
            if !a_j.is_finite() {
                return None;
            }

            let (raw_l, raw_u) = if mip.var_types[j] == nm_core::VarType::Binary {
                (lower[j].max(0.0), upper[j].min(1.0))
            } else {
                (lower[j], upper[j])
            };
            let l_opt = safe_int_lower(raw_l);
            let u_opt = safe_int_upper(raw_u);

            match (l_opt, u_opt) {
                (Some(l), Some(u)) => {
                    if l > u {
                        return None;
                    }
                    if (u - l).abs() == 0.0 {
                        // Fixed integer variable: substitute constant directly into RHS.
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
                return None;
            }
        }

        if shifted_ints.is_empty() {
            return None;
        }

        // Step 3: Build candidate scaling divisors delta in {1, |tilde_a_j| for fractional integer vars, ...}.
        let mut divisors: Vec<f64> = Vec::with_capacity(self.config.max_divisors.max(4));
        divisors.push(1.0);

        // First prioritize |tilde_a_j| of fractional integer variables.
        for term in &shifted_ints {
            let j = term.col as usize;
            let frac = (x_lp[j] - x_lp[j].round()).abs();
            let d = term.tilde_a.abs();
            if frac > 1e-6 && d >= 1e-6 && d <= 1e8 {
                push_unique_divisor(&mut divisors, d, self.config.max_divisors);
            }
        }
        // Also include |tilde_a_j| of integer variables with positive shifted LP value,
        // and half-multiples for tighter rounding if budget remains.
        for term in &shifted_ints {
            if divisors.len() >= self.config.max_divisors {
                break;
            }
            let d = term.tilde_a.abs();
            if d >= 1e-6 && d <= 1e8 {
                push_unique_divisor(&mut divisors, d, self.config.max_divisors);
            }
        }

        // Step 4: Evaluate MIR for each divisor and keep the highest-efficacy valid cut.
        let mut best: Option<(f64, Cut)> = None;
        let mut touched: Vec<u32> = Vec::new();

        for &delta in &divisors {
            self.stats.divisors_tried += 1;
            let inv_delta = 1.0 / delta;
            let b_scaled = b_shifted * inv_delta;
            if !b_scaled.is_finite() || b_scaled.abs() > 1e9 {
                continue;
            }
            let b_floor = b_scaled.floor();
            let f = b_scaled - b_floor;
            if f < self.config.min_frac || f > 1.0 - self.config.min_frac {
                continue;
            }
            let inv_one_minus_f = 1.0 / (1.0 - f);

            // Guard free integer variables: valid iff scaled coefficient is an exact integer.
            if has_free_int {
                let mut free_ok = true;
                for term in &shifted_ints {
                    if matches!(term.mode, IntShiftMode::FreeInt) {
                        let scaled_a = term.tilde_a * inv_delta;
                        if !is_exact_safe_int(scaled_a) {
                            free_ok = false;
                            break;
                        }
                    }
                }
                if !free_ok {
                    continue;
                }
            }

            self.cut_accum.clear();
            touched.clear();
            let mut cut_rhs = b_floor;
            let mut ok = true;

            // Integer terms: apply G_f and un-shift / un-complement back to x.
            for term in &shifted_ints {
                let scaled_a = term.tilde_a * inv_delta;
                if !scaled_a.is_finite() || scaled_a.abs() > 1e9 {
                    ok = false;
                    break;
                }
                let gamma = match term.mode {
                    IntShiftMode::FreeInt => scaled_a.round(),
                    _ => mir_function(scaled_a, f),
                };
                if !gamma.is_finite() {
                    ok = false;
                    break;
                }
                if gamma == 0.0 {
                    continue;
                }
                let col = term.col as usize;
                match term.mode {
                    IntShiftMode::Lower(l) => {
                        // gamma * (x_j - l) <= rhs  =>  gamma * x_j <= rhs + gamma * l
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            col,
                            gamma,
                        );
                        cut_rhs += gamma * l;
                    }
                    IntShiftMode::Upper(u) => {
                        // gamma * (u - x_j) <= rhs  =>  -gamma * x_j <= rhs - gamma * u
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            col,
                            -gamma,
                        );
                        cut_rhs -= gamma * u;
                    }
                    IntShiftMode::FreeInt => {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            col,
                            gamma,
                        );
                    }
                }
            }

            if !ok {
                clear_max_contrib(&mut self.max_contrib, &touched);
                continue;
            }

            // Continuous slack terms: gamma_t = (coeff / delta) / (1 - f) < 0.
            for cs in &cont_slacks {
                let gamma = (cs.coeff * inv_delta) * inv_one_minus_f;
                if !gamma.is_finite() || gamma.abs() > 1e9 {
                    ok = false;
                    break;
                }
                if gamma == 0.0 {
                    continue;
                }
                if !cs.is_upper {
                    // w = x_k - d * z - e
                    // gamma * (x_k - d * z - e) <= rhs  =>  gamma * x_k - gamma * d * z <= rhs + gamma * e
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        cs.cont_col as usize,
                        gamma,
                    );
                    if let Some(zi) = cs.vbound_int {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            zi as usize,
                            -gamma * cs.d,
                        );
                    }
                    cut_rhs += gamma * cs.e;
                } else {
                    // w = d * z + e - x_k
                    // gamma * (d * z + e - x_k) <= rhs  =>  -gamma * x_k + gamma * d * z <= rhs - gamma * e
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        cs.cont_col as usize,
                        -gamma,
                    );
                    if let Some(zi) = cs.vbound_int {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            zi as usize,
                            gamma * cs.d,
                        );
                    }
                    cut_rhs -= gamma * cs.e;
                }
            }

            if !ok {
                clear_max_contrib(&mut self.max_contrib, &touched);
                continue;
            }

            let finalized = finalize_le_cut(
                mip,
                x_lp,
                &self.cut_accum,
                Some(&self.max_contrib),
                cut_rhs,
                CutKind::Mir,
                &self.config.hygiene,
            );
            clear_max_contrib(&mut self.max_contrib, &touched);

            if let Ok(cut) = finalized {
                let eff = cut.efficacy(x_lp);
                if best.as_ref().map_or(true, |(best_eff, _)| eff > *best_eff) {
                    best = Some((eff, cut));
                }
            }
        }

        best.map(|(_, c)| c)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_cont_elim_aggregation(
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
        seen_sets: &mut HashSet<u64>,
        agg_steps_budget: &mut usize,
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
                clear_agg_meta(
                    &mut self.agg_err,
                    &mut self.agg_abs,
                    &mut self.agg_inexact,
                    &agg_touched,
                );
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

        let mut row_idx_buf: Vec<u32> = Vec::new();
        let mut row_val_buf: Vec<f64> = Vec::new();
        let mut elim_cands: Vec<(usize, f64, f64)> = Vec::new();

        for _step in 1..self.config.max_agg_rows {
            if *agg_steps_budget == 0 {
                break;
            }
            // Collect candidate continuous variables to eliminate: free/unbounded first,
            // then strictly interior continuous columns weighted by |r_j| * dist_to_bound.
            elim_cands.clear();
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
                let min_dist = dist_l.min(dist_u);
                if min_dist <= 1e-6 {
                    continue;
                }
                let prio = if !l.is_finite() && !u.is_finite() {
                    1e12 * r_j.abs()
                } else {
                    r_j.abs() * min_dist.min(1e6)
                };
                elim_cands.push((j, r_j, prio));
            }
            if elim_cands.is_empty() {
                break;
            }
            elim_cands.sort_by(|a, b| b.2.total_cmp(&a.2));

            // Try top candidate continuous variables until one finds a valid non-VUB partner row.
            let mut best_partner: Option<(usize, f64, f64, f64)> = None;
            for &(elim_col, r_k, _) in elim_cands.iter().take(4) {
                let (col_rows, col_vals) = mip.lp.csc.col(elim_col);
                if col_rows.len() > 256 {
                    continue;
                }
                let mut cand_best: Option<(usize, f64, f64, f64)> = None;
                for (&cand_r_u32, &a_rk) in col_rows.iter().zip(col_vals.iter()) {
                    let cand_r = cand_r_u32 as usize;
                    if used_rows[cand_r] || a_rk.abs() <= 1e-10 {
                        continue;
                    }
                    if self.config.max_base_nnz > 0
                        && csr.row_nnz(cand_r) > self.config.max_base_nnz
                    {
                        continue;
                    }
                    // Skip 2-variable VUB/VLB rows: separate_base_row already substitutes them
                    // via VarBoundTable, so skipping them forces true multi-row flow/node merges.
                    if self.config.use_vub_vlb && is_two_var_vbound_row(mip, csr, cand_r) {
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
                    if cand_best.map_or(true, |(_, _, _, best_s)| score > best_s) {
                        cand_best = Some((cand_r, mult, bound, score));
                    }
                }
                if cand_best.is_some() {
                    best_partner = cand_best;
                    break;
                }
            }

            let Some((partner_r, mult, partner_bound, _)) = best_partner else {
                break;
            };

            // Error-free TwoProd + TwoSum accumulation across the multi-row chain.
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

            // Skip duplicate multi-row cut-sets already separated from another seed in this round.
            let set_hash = hash_row_set(&used_list, seed_sign > 0.0);
            if !seen_sets.insert(set_hash) {
                continue;
            }

            // Rebuild aggregated row with strict catastrophic cancellation guards.
            row_idx_buf.clear();
            row_val_buf.clear();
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
                    row_idx_buf.push(c_u32);
                    row_val_buf.push(val);
                }
            }

            if cancel_unsafe
                || !eval_rhs.is_finite()
                || row_idx_buf.is_empty()
                || (self.config.max_base_nnz > 0 && row_idx_buf.len() > self.config.max_base_nnz)
            {
                break;
            }

            *agg_steps_budget -= 1;
            self.stats.agg_rows_tried += 1;
            if let Some(cut) =
                self.separate_base_row(mip, x_lp, &row_idx_buf, &row_val_buf, eval_rhs, vbounds)
            {
                self.push_dedup(cuts, cut);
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
    fn run_active_pair_aggregation(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        seeds: &[(usize, f64, f64, f64, f64)],
        dual: Option<&[f64]>,
        vbounds: &VarBoundTable,
        cut_cap: usize,
        cuts: &mut Vec<Cut>,
    ) {
        if seeds.len() < 2 {
            return;
        }
        // Only combine tight rows (slack <= 1e-4) that share at least one fractional integer variable.
        let tight: Vec<(usize, f64, f64, f64)> = seeds
            .iter()
            .filter(|s| s.3 <= 1e-4)
            .map(|&(r, sign, rhs, _, _)| {
                let w = dual
                    .and_then(|d| d.get(r).copied())
                    .map(f64::abs)
                    .filter(|&v| v > 1e-6 && v < 1e6)
                    .unwrap_or(1.0);
                (r, sign, rhs, w)
            })
            .take(16)
            .collect();

        if tight.len() < 2 {
            return;
        }

        let mut row_idx_buf: Vec<u32> = Vec::new();
        let mut row_val_buf: Vec<f64> = Vec::new();

        for a in 0..tight.len() {
            if cuts.len() >= cut_cap {
                break;
            }
            let (r1, s1, b1, w1) = tight[a];
            let (cols1, vals1) = csr.row(r1);
            for b in (a + 1)..tight.len() {
                if cuts.len() >= cut_cap {
                    break;
                }
                let (r2, s2, b2, w2) = tight[b];
                if r1 == r2 {
                    continue;
                }
                let (cols2, vals2) = csr.row(r2);
                if !shares_fractional_int(mip, x_lp, cols1, cols2) {
                    continue;
                }

                // Always use strictly positive weights on valid `<=` rows so aggregation is 100% valid.
                let (m1, m2) = if (w1 - w2).abs() <= 1e-9 {
                    (1.0, 1.0)
                } else {
                    let scale = w1.max(w2);
                    ((w1 / scale).max(1e-3), (w2 / scale).max(1e-3))
                };

                self.agg_accum.clear();
                self.agg_accum.scatter_scaled(cols1, vals1, m1 * s1);
                self.agg_accum.axpy_sparse(m2 * s2, cols2, vals2);
                self.agg_accum.prune_zeros(0.0);
                let agg_rhs = m1 * b1 + m2 * b2;

                if !agg_rhs.is_finite()
                    || self.agg_accum.is_empty()
                    || (self.config.max_base_nnz > 0
                        && self.agg_accum.nnz() > self.config.max_base_nnz)
                {
                    continue;
                }

                row_idx_buf.clear();
                row_val_buf.clear();
                for &c in self.agg_accum.indices() {
                    row_idx_buf.push(c);
                    row_val_buf.push(self.agg_accum.get(c as usize));
                }

                self.stats.agg_rows_tried += 1;
                if let Some(cut) =
                    self.separate_base_row(mip, x_lp, &row_idx_buf, &row_val_buf, agg_rhs, vbounds)
                {
                    self.push_dedup(cuts, cut);
                }
            }
        }
    }

    fn push_dedup(&mut self, cuts: &mut Vec<Cut>, candidate: Cut) {
        for existing in cuts.iter_mut() {
            if same_orientation(existing, &candidate)
                && existing.parallelism(&candidate) >= self.config.dedup_parallelism
            {
                self.stats.duplicates_filtered += 1;
                // Keep the tighter cut (smaller RHS when unit-normalized and same direction).
                if candidate.norm_l2 > 0.0
                    && existing.norm_l2 > 0.0
                    && (candidate.rhs / candidate.norm_l2) < (existing.rhs / existing.norm_l2) - 1e-7
                {
                    *existing = candidate;
                }
                return;
            }
        }
        self.stats.cuts_generated += 1;
        cuts.push(candidate);
    }
}

/// Convenience function to generate c-MIR cuts for `mip` at LP solution `x_lp`.
pub fn generate_mir_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    dual: Option<&[f64]>,
    config: MirConfig,
) -> Vec<Cut> {
    let mut gen = MirGenerator::new(config);
    gen.generate(mip, x_lp, dual, None)
}

#[derive(Debug, Clone, Copy)]
enum ChosenContBound {
    Lower { int_col: Option<u32>, d: f64, e: f64 },
    Upper { int_col: Option<u32>, d: f64, e: f64 },
}

/// Selects the tightest valid bound (simple lower/upper or VLB/VUB) for continuous variable `j`.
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
        if best.as_ref().map_or(true, |(best_s, _)| score < *best_s) {
            best = Some((score, bound));
        }
    };

    if l.is_finite() {
        let slack = (xj - l).max(0.0);
        consider(
            slack,
            0.0,
            ChosenContBound::Lower {
                int_col: None,
                d: 0.0,
                e: l,
            },
        );
    }
    if u.is_finite() {
        let slack = (u - xj).max(0.0);
        consider(
            slack,
            0.0,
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
            || vb.coeff.abs() > 1e8
            || vb.offset.abs() > 1e9
            || (!lower[z].is_finite() && !upper[z].is_finite())
        {
            continue;
        }
        let rhs_val = vb.coeff * x_lp[z] + vb.offset;
        let slack = (xj - rhs_val).max(0.0);
        let bonus = if slack <= 1e-6 && a_val < 0.0 {
            1e-9
        } else if slack <= 1e-6 {
            5e-10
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
            || vb.coeff.abs() > 1e8
            || vb.offset.abs() > 1e9
            || (!lower[z].is_finite() && !upper[z].is_finite())
        {
            continue;
        }
        let rhs_val = vb.coeff * x_lp[z] + vb.offset;
        let slack = (rhs_val - xj).max(0.0);
        let bonus = if slack <= 1e-6 && a_val > 0.0 {
            1e-9
        } else if slack <= 1e-6 {
            5e-10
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
fn shares_fractional_int(mip: &MipProblem, x_lp: &[f64], cols1: &[u32], cols2: &[u32]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < cols1.len() && j < cols2.len() {
        let c1 = cols1[i];
        let c2 = cols2[j];
        if c1 == c2 {
            let cu = c1 as usize;
            if mip.var_types[cu].is_integral() && (x_lp[cu] - x_lp[cu].round()).abs() > 1e-6 {
                return true;
            }
            i += 1;
            j += 1;
        } else if c1 < c2 {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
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

#[inline]
fn is_two_var_vbound_row(mip: &MipProblem, csr: &nm_core::CsrMatrix, row: usize) -> bool {
    let (cols, _) = csr.row(row);
    if cols.len() != 2 {
        return false;
    }
    mip.var_types[cols[0] as usize].is_integral() ^ mip.var_types[cols[1] as usize].is_integral()
}

#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let err = a.mul_add(b, -p);
    (p, err)
}

#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    (s, err)
}

#[inline]
fn clear_agg_meta(err: &mut [f64], abs_buf: &mut [f64], inexact: &mut [bool], touched: &[u32]) {
    for &c in touched {
        let cu = c as usize;
        err[cu] = 0.0;
        abs_buf[cu] = 0.0;
        inexact[cu] = false;
    }
}

fn hash_row_set(rows: &[usize], pos_sign: bool) -> u64 {
    let mut sorted: Vec<usize> = rows.to_vec();
    sorted.sort_unstable();
    let mut h: u64 = if pos_sign {
        0xcbf29ce484222325
    } else {
        0x84222325cbf29ce4
    };
    for r in sorted {
        h ^= r as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn merge_phase1_phase2_cuts(cuts: &mut Vec<Cut>, phase1_len: usize, max_cuts: usize, x_lp: &[f64]) {
    let mut phase2 = cuts.split_off(phase1_len.min(cuts.len()));
    cuts.sort_by(|a, b| b.efficacy(x_lp).total_cmp(&a.efficacy(x_lp)));
    phase2.sort_by(|a, b| b.efficacy(x_lp).total_cmp(&a.efficacy(x_lp)));

    let target_p2 = (max_cuts / 2).min(phase2.len());
    let target_p1 = (max_cuts - target_p2).min(cuts.len());
    let extra_p2 = (max_cuts - target_p1).min(phase2.len());

    cuts.truncate(target_p1);
    phase2.truncate(extra_p2);
    cuts.extend(phase2);
}
