//! Simple Generalized Flow Cover (SGFC) and Extended Flow Cover (EFC) cutting-plane
//! generator following Padberg, Van Roy & Wolsey (1985) and Gu, Nemhauser & Savelsbergh (1999).
//!
//! For any single-node flow relaxation:
//! ```text
//! sum_{j in N+} z_j - sum_{j in N-} z_j <= d
//! ```
//! where `0 <= z_j <= u_j * x_j` with `x_j in {0, 1}` (extracted from 2-variable VUB/VLB rows,
//! `nm_cuts_gmi::VarBoundTable`, `nm_probing::LiftedVarBound`, `nm_probing::ImplicationGraph`,
//! or binary variables appearing directly in the row), and any generalized flow cover `(C+, C-)`
//! with excess `lambda = sum_{j in C+} u_j - sum_{j in C-} u_j - d > 0`:
//!
//! 1. **Simple Generalized Flow Cover (SGFC)**:
//! ```text
//! sum_{j in C+} (z_j + max(u_j - lambda, 0) * (1 - x_j))
//!     <= d + sum_{j in C-} u_j + sum_{j in L-} min(u_j, lambda) * x_j + sum_{j in R-} z_j
//! ```
//! 2. **Extended Flow Cover (EFC)** (with `L- = empty`, `u_bar = max_{j in C+} u_j`):
//! ```text
//! sum_{j in C+} (z_j + max(u_j - lambda, 0) * (1 - x_j))
//!     + sum_{j in L+} (z_j - max(max(u_bar, u_j) - lambda, 0) * x_j)
//!     <= d + sum_{j in C-} u_j + sum_{j in N- \ C-} z_j
//! ```
//!
//! Also supports 2-row flow conservation aggregation (canceling a shared continuous variable
//! between two tight flow rows) to uncover multi-stage network and lot-sizing flow covers.
//! Every generated cut passes through `nm_cuts_gmi::finalize_le_cut` with exact `max_contrib`
//! tracking and conservative finite-bound cleaning so zero valid integer points are ever cut off.

use std::borrow::Cow;
use std::collections::HashSet;

use nm_core::{Cut, CutKind, IndexedVec, MipProblem};
use nm_cuts_gmi::{finalize_le_cut, mir_function, CutHygieneConfig, VarBoundKind, VarBoundTable};
use nm_probing::{BoundType, ImplicationGraph, LiftedVarBound};

/// Configuration for the Generalized Flow Cover separator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowCoverConfig {
    /// Maximum number of flow cover cuts emitted per separation round (0 = unlimited).
    pub max_cuts: usize,
    /// Maximum LP row slack to consider a row for flow cover separation.
    pub max_row_slack: f64,
    /// Maximum nonzeros allowed in a single or aggregated base flow row.
    pub max_row_nnz: usize,
    /// Minimum positive cover excess `lambda > min_lambda`.
    pub min_lambda: f64,
    /// Maximum pairwise parallelism for intra-round deduplication.
    pub dedup_parallelism: f64,
    /// Enable multi-row flow conservation / cut-set aggregation canceling shared continuous arcs.
    pub enable_two_row_agg: bool,
    /// Maximum seed rows inspected for multi-row flow cut-set aggregation.
    pub max_agg_seeds: usize,
    /// Maximum number of connected flow rows aggregated in one cut-set chain (`2..=6`).
    pub max_agg_rows: usize,
    /// Numerical hygiene settings.
    pub hygiene: CutHygieneConfig,
}

impl Default for FlowCoverConfig {
    fn default() -> Self {
        Self {
            max_cuts: 100,
            max_row_slack: 1.0,
            max_row_nnz: 500,
            min_lambda: 1e-6,
            dedup_parallelism: 0.999,
            enable_two_row_agg: true,
            max_agg_seeds: 512,
            max_agg_rows: 6,
            hygiene: CutHygieneConfig::default(),
        }
    }
}

/// Diagnostic counters from a flow cover separation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FlowCoverStats {
    pub vubs_extracted: usize,
    pub rows_examined: usize,
    pub agg_rows_examined: usize,
    pub covers_found: usize,
    pub sgfc_cuts: usize,
    pub efc_cuts: usize,
    pub duplicates_filtered: usize,
}

/// A binary variable bound on variable `col` shifted from either its lower bound (`!var_comp`)
/// or upper bound (`var_comp`):
/// - `!var_comp`: `0 <= v[col] - lower[col] <= cap * x_lit`
/// - `var_comp`:  `0 <= upper[col] - v[col] <= cap * x_lit`
/// where `x_lit = x[bin_col]` if `!bin_comp`, or `1 - x[bin_col]` if `bin_comp`.
#[derive(Debug, Clone, Copy)]
struct FlowVub {
    bin_col: u32,
    bin_comp: bool,
    var_comp: bool,
    cap: f64,
}

/// Per-column table of verified flow-arc VUBs (usable for both continuous and integer flow vars).
#[derive(Debug, Clone, Default)]
pub struct FlowVubTable {
    entries: Vec<Vec<FlowVub>>,
    count: usize,
}

impl FlowVubTable {
    /// Extracts all verified binary-linked flow VUBs/VLBs from `mip`, optional `VarBoundTable`,
    /// optional `LiftedVarBound`s, and optional `ImplicationGraph`.
    pub fn build(
        mip: &MipProblem,
        extra_vbounds: Option<&VarBoundTable>,
        lifted_bounds: Option<&[LiftedVarBound]>,
        impl_graph: Option<&ImplicationGraph>,
    ) -> Self {
        let n = mip.n_cols();
        let mut table = Self {
            entries: vec![Vec::new(); n],
            count: 0,
        };

        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };

        // 1. Extract directly from all 2-variable rows in `mip` (handles both continuous and
        // general-integer flow variables linked to binary indicators).
        for r in 0..mip.n_rows() {
            let (cols, vals) = csr_cow.row(r);
            if cols.len() != 2 {
                continue;
            }
            let c0 = cols[0] as usize;
            let c1 = cols[1] as usize;
            let a0 = vals[0];
            let a1 = vals[1];
            if !a0.is_finite() || !a1.is_finite() || a0.abs() <= 1e-12 || a1.abs() <= 1e-12 {
                continue;
            }
            let (row_lo, row_hi) = mip.lp.row_bounds(r);
            let b0 = is_binary_col(mip, c0);
            let b1 = is_binary_col(mip, c1);

            if b1 && !b0 {
                table.try_extract_from_two_var_row(mip, c0, a0, c1, a1, row_lo, row_hi);
            } else if b0 && !b1 {
                table.try_extract_from_two_var_row(mip, c1, a1, c0, a0, row_lo, row_hi);
            } else if b0 && b1 {
                // Binary-binary implication rows can also tighten flow indicators.
                table.try_extract_from_two_var_row(mip, c0, a0, c1, a1, row_lo, row_hi);
                table.try_extract_from_two_var_row(mip, c1, a1, c0, a0, row_lo, row_hi);
            }
        }

        // 2. Import from external `VarBoundTable`.
        if let Some(vbt) = extra_vbounds {
            for j in 0..n {
                for vb in vbt.vubs(j) {
                    if vb.cont_col as usize == j && vb.kind == VarBoundKind::Upper {
                        table.try_add_linear_bound(
                            mip,
                            j,
                            vb.int_col as usize,
                            true,
                            vb.offset,
                            vb.coeff,
                        );
                    }
                }
                for vb in vbt.vlbs(j) {
                    if vb.cont_col as usize == j && vb.kind == VarBoundKind::Lower {
                        table.try_add_linear_bound(
                            mip,
                            j,
                            vb.int_col as usize,
                            false,
                            vb.offset,
                            vb.coeff,
                        );
                    }
                }
            }
        }

        // 3. Import from `nm_probing::LiftedVarBound`s.
        if let Some(lbs) = lifted_bounds {
            for lb in lbs {
                let is_upper = lb.bound_type == BoundType::Upper;
                table.try_add_linear_bound(
                    mip,
                    lb.var as usize,
                    lb.bin_col as usize,
                    is_upper,
                    lb.base,
                    lb.slope,
                );
            }
        }

        // 4. Import from `nm_probing::ImplicationGraph` bound implications.
        if let Some(ig) = impl_graph {
            let map = ig.binary_map();
            for raw in 0..ig.n_literals() {
                let lit = nm_probing::Literal::from_raw(raw as u32);
                let (bin_col, val) = map.lit_to_col_val(lit);
                let b = bin_col as usize;
                if !is_binary_col(mip, b) {
                    continue;
                }
                for &bimp in ig.bound_implications(lit) {
                    let c = bimp.col as usize;
                    if c >= n || c == b || !bimp.value.is_finite() {
                        continue;
                    }
                    match bimp.bound_type {
                        BoundType::Upper => {
                            let u = mip.lp.upper[c];
                            if u.is_finite() && bimp.value < u {
                                if !val {
                                    // x_b == 0 => v_c <= bimp.value; x_b == 1 => v_c <= u
                                    table.try_add_linear_bound(
                                        mip,
                                        c,
                                        b,
                                        true,
                                        bimp.value,
                                        u - bimp.value,
                                    );
                                } else {
                                    // x_b == 1 => v_c <= bimp.value; x_b == 0 => v_c <= u
                                    table.try_add_linear_bound(
                                        mip,
                                        c,
                                        b,
                                        true,
                                        u,
                                        bimp.value - u,
                                    );
                                }
                            }
                        }
                        BoundType::Lower => {
                            let l = mip.lp.lower[c];
                            if l.is_finite() && bimp.value > l {
                                if !val {
                                    // x_b == 0 => v_c >= bimp.value; x_b == 1 => v_c >= l
                                    table.try_add_linear_bound(
                                        mip,
                                        c,
                                        b,
                                        false,
                                        bimp.value,
                                        l - bimp.value,
                                    );
                                } else {
                                    // x_b == 1 => v_c >= bimp.value; x_b == 0 => v_c >= l
                                    table.try_add_linear_bound(
                                        mip,
                                        c,
                                        b,
                                        false,
                                        l,
                                        bimp.value - l,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        table
    }

    /// Total number of extracted flow VUB entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.count
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    #[allow(clippy::too_many_arguments)]
    fn try_extract_from_two_var_row(
        &mut self,
        mip: &MipProblem,
        col: usize,
        p: f64,
        bin_col: usize,
        q: f64,
        row_lo: f64,
        row_hi: f64,
    ) {
        if row_hi.is_finite() {
            let slope = -q / p;
            let base = row_hi / p;
            if slope.is_finite() && base.is_finite() {
                if p > 0.0 {
                    // v[col] <= base + slope * x[bin_col]
                    self.try_add_linear_bound(mip, col, bin_col, true, base, slope);
                } else {
                    // v[col] >= base + slope * x[bin_col]
                    self.try_add_linear_bound(mip, col, bin_col, false, base, slope);
                }
            }
        }
        if row_lo.is_finite() {
            let slope = -q / p;
            let base = row_lo / p;
            if slope.is_finite() && base.is_finite() {
                if p > 0.0 {
                    // v[col] >= base + slope * x[bin_col]
                    self.try_add_linear_bound(mip, col, bin_col, false, base, slope);
                } else {
                    // v[col] <= base + slope * x[bin_col]
                    self.try_add_linear_bound(mip, col, bin_col, true, base, slope);
                }
            }
        }
    }

    /// Verifies and inserts a linear bound `v[col] <= base + slope * x[bin_col]` (`is_upper`)
    /// or `v[col] >= base + slope * x[bin_col]` (`!is_upper`) as a canonical `0 <= y <= cap * x_lit`.
    fn try_add_linear_bound(
        &mut self,
        mip: &MipProblem,
        col: usize,
        bin_col: usize,
        is_upper: bool,
        base: f64,
        slope: f64,
    ) {
        if col >= mip.n_cols()
            || bin_col >= mip.n_cols()
            || col == bin_col
            || !is_binary_col(mip, bin_col)
            || !base.is_finite()
            || !slope.is_finite()
            || slope.abs() <= 1e-9
            || slope.abs() > 1e9
            || base.abs() > 1e12
        {
            return;
        }

        let l = mip.lp.lower[col];
        let u = mip.lp.upper[col];

        if is_upper {
            // Want 0 <= v - l <= cap * x_lit, so require finite l.
            if !l.is_finite() {
                return;
            }
            if slope > 0.0 {
                // At x_b = 0: v <= base. Must satisfy base <= l (zero positive slack at x_b = 0!).
                // At x_b = 1: v - l <= base + slope - l.
                if base <= l + 1e-13 * (1.0 + l.abs()) && base <= l {
                    let cap = (base + slope - l).min(if u.is_finite() { u - l } else { f64::INFINITY });
                    if cap.is_finite() && cap > 1e-9 && cap <= 1e12 {
                        self.push_unique(
                            col,
                            FlowVub {
                                bin_col: bin_col as u32,
                                bin_comp: false,
                                var_comp: false,
                                cap,
                            },
                        );
                    }
                }
            } else {
                // slope < 0: v <= (base + slope) + (-slope) * (1 - x_b).
                // At x_b = 1 (x_lit = 0): v <= base + slope <= l.
                // At x_b = 0 (x_lit = 1): v - l <= base - l.
                let at_one = base + slope;
                if at_one <= l {
                    let cap = (base - l).min(if u.is_finite() { u - l } else { f64::INFINITY });
                    if cap.is_finite() && cap > 1e-9 && cap <= 1e12 {
                        self.push_unique(
                            col,
                            FlowVub {
                                bin_col: bin_col as u32,
                                bin_comp: true,
                                var_comp: false,
                                cap,
                            },
                        );
                    }
                }
            }
        } else {
            // Lower bound: v >= base + slope * x_b  <==>  u - v <= (u - base) + (-slope) * x_b.
            // Want 0 <= u - v <= cap * x_lit, so require finite u.
            if !u.is_finite() {
                return;
            }
            if slope < 0.0 {
                // At x_b = 0: v >= base >= u => u - v <= 0.
                // At x_b = 1: u - v <= u - (base + slope).
                if base >= u {
                    let cap = (u - (base + slope))
                        .min(if l.is_finite() { u - l } else { f64::INFINITY });
                    if cap.is_finite() && cap > 1e-9 && cap <= 1e12 {
                        self.push_unique(
                            col,
                            FlowVub {
                                bin_col: bin_col as u32,
                                bin_comp: false,
                                var_comp: true,
                                cap,
                            },
                        );
                    }
                }
            } else {
                // slope > 0: u - v <= (u - base - slope) + slope * (1 - x_b).
                // At x_b = 1 (x_lit = 0): v >= base + slope >= u => u - v <= 0.
                // At x_b = 0 (x_lit = 1): u - v <= u - base.
                if base + slope >= u {
                    let cap = (u - base).min(if l.is_finite() { u - l } else { f64::INFINITY });
                    if cap.is_finite() && cap > 1e-9 && cap <= 1e12 {
                        self.push_unique(
                            col,
                            FlowVub {
                                bin_col: bin_col as u32,
                                bin_comp: true,
                                var_comp: true,
                                cap,
                            },
                        );
                    }
                }
            }
        }
    }

    fn push_unique(&mut self, col: usize, vub: FlowVub) {
        let list = &mut self.entries[col];
        for existing in list.iter_mut() {
            if existing.bin_col == vub.bin_col
                && existing.bin_comp == vub.bin_comp
                && existing.var_comp == vub.var_comp
            {
                if vub.cap < existing.cap {
                    existing.cap = vub.cap;
                }
                return;
            }
        }
        list.push(vub);
        self.count += 1;
    }

    #[inline]
    fn get(&self, col: usize) -> &[FlowVub] {
        self.entries.get(col).map_or(&[], Vec::as_slice)
    }
}

/// Canonical flow arc in `sum_{N+} z_j - sum_{N-} z_j <= d`.
#[derive(Debug, Clone, Copy)]
struct FlowArc {
    /// Original problem variable column `v_j`.
    col: u32,
    /// Positive scale `|a_j|` mapping shifted `v_j` to `z_j`.
    mag: f64,
    /// Shift bound (`lower[col]` if `!var_comp`, `upper[col]` if `var_comp`).
    shift: f64,
    /// If `false`, `z_j = mag * (v_j - shift)`; if `true`, `z_j = mag * (shift - v_j)`.
    var_comp: bool,
    /// Finite upper capacity `u_j` of `z_j` (either from binary VUB or finite simple bound).
    u_cap: f64,
    /// Optional binary indicator `(bin_col, bin_comp)` such that `z_j <= u_cap * x_lit`.
    bin_vub: Option<(u32, bool)>,
    /// Current LP value `z_j^* >= 0`.
    z_val: f64,
    /// Current LP indicator value `x_lit^* in [0, 1]` (or `1.0` if no binary VUB).
    x_val: f64,
}

/// Reusable workspace for separating Simple Generalized Flow Cover and Extended Flow Cover cuts.
#[derive(Debug, Clone)]
pub struct FlowCoverGenerator {
    pub config: FlowCoverConfig,
    pub stats: FlowCoverStats,
    agg_accum: IndexedVec,
    agg_err: Vec<f64>,
    agg_abs: Vec<f64>,
    agg_inexact: Vec<bool>,
    cut_accum: IndexedVec,
    max_contrib: Vec<f64>,
}

impl FlowCoverGenerator {
    /// Creates a new `FlowCoverGenerator` with the given configuration.
    pub fn new(config: FlowCoverConfig) -> Self {
        Self {
            config,
            stats: FlowCoverStats::default(),
            agg_accum: IndexedVec::new(0),
            agg_err: Vec::new(),
            agg_abs: Vec::new(),
            agg_inexact: Vec::new(),
            cut_accum: IndexedVec::new(0),
            max_contrib: Vec::new(),
        }
    }

    /// Creates a `FlowCoverGenerator` with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(FlowCoverConfig::default())
    }

    /// Resets diagnostic statistics.
    pub fn reset_stats(&mut self) {
        self.stats = FlowCoverStats::default();
    }

    /// Separates violated Generalized Flow Cover cuts on `mip` at LP solution `x_lp`.
    ///
    /// Optional auxiliary structures (`dual`, `extra_vbounds`, `lifted_bounds`, `impl_graph`)
    /// enrich VUB discovery and seed row ordering.
    pub fn generate(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        dual: Option<&[f64]>,
        extra_vbounds: Option<&VarBoundTable>,
        lifted_bounds: Option<&[LiftedVarBound]>,
        impl_graph: Option<&ImplicationGraph>,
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

        let vub_table = FlowVubTable::build(mip, extra_vbounds, lifted_bounds, impl_graph);
        self.stats.vubs_extracted = vub_table.len();

        let mut activities = vec![0.0_f64; n_rows];
        csr.mul_vec(x_lp, &mut activities);

        // Collect candidate `<=` rows `(row_idx, sign, rhs, slack, score)`.
        // Skip pure 2-variable binary VUB definition rows up front so they never starve
        // genuine flow-conservation rows out of `max_agg_seeds`.
        let mut seeds: Vec<(usize, f64, f64, f64, f64)> = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let (cols, _) = csr.row(i);
            let nnz = cols.len();
            if nnz < 2 || (self.config.max_row_nnz > 0 && nnz > self.config.max_row_nnz) {
                continue;
            }
            if nnz == 2
                && (is_binary_col(mip, cols[0] as usize) ^ is_binary_col(mip, cols[1] as usize))
            {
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
                let slack_lim = self.config.max_row_slack.max(0.05 * (1.0 + hi.abs()));
                if slack <= slack_lim {
                    let score = dual_mag + 1.0 / (1e-3 + slack);
                    seeds.push((i, 1.0, hi, slack, score));
                }
            }
            if lo.is_finite() {
                let slack = (act - lo).max(0.0);
                let slack_lim = self.config.max_row_slack.max(0.05 * (1.0 + lo.abs()));
                if slack <= slack_lim {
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

        // Phase 1: Single-row generalized flow cover separation.
        for &(row_i, sign, rhs, _slack, _score) in &seeds {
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
            self.stats.rows_examined += 1;
            self.separate_base_flow_row(
                mip,
                x_lp,
                &row_cols,
                &row_vals,
                rhs,
                &vub_table,
                phase1_cap,
                &mut cuts,
            );
        }

        // Phase 2: Multi-row connected flow-node / inventory-path cut-set aggregation (`k <= 6`),
        // canceling shared intermediate continuous flow arcs (both unlinked and VUB-linked!).
        // Always runs even if Phase 1 reached `max_cuts`, then merges Phase 1 + Phase 2 cleanly.
        let phase1_len = cuts.len();
        if self.config.enable_two_row_agg && self.config.max_agg_rows >= 2 && cuts.len() < total_cap
        {
            self.separate_multi_row_aggregated(
                mip,
                csr,
                x_lp,
                &activities,
                &seeds,
                &vub_table,
                total_cap,
                &mut cuts,
            );
        }

        if self.config.max_cuts > 0 && cuts.len() > self.config.max_cuts {
            merge_phase1_phase2_cuts(&mut cuts, phase1_len, self.config.max_cuts, x_lp);
        }

        cuts
    }

    /// Separates violated SGFC and EFC cuts from a single valid `<=` inequality
    /// `sum coeffs[k] * x[indices[k]] <= rhs`.
    pub fn separate_row(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vub_table: &FlowVubTable,
    ) -> Vec<Cut> {
        let mut cuts = Vec::new();
        if mip.n_cols() == 0
            || x_lp.len() != mip.n_cols()
            || !x_lp.iter().all(|v| v.is_finite())
            || indices.len() != coeffs.len()
            || !rhs.is_finite()
        {
            return cuts;
        }
        self.ensure_workspace(mip.n_cols());
        // Deduplicate caller-supplied indices defensively.
        self.agg_accum.clear();
        for (&c, &v) in indices.iter().zip(coeffs.iter()) {
            let cu = c as usize;
            if cu >= mip.n_cols() || !v.is_finite() {
                return cuts;
            }
            if v != 0.0 {
                self.agg_accum.add(cu, v);
            }
        }
        let dedup_idx: Vec<u32> = self.agg_accum.indices().to_vec();
        let dedup_val: Vec<f64> = dedup_idx
            .iter()
            .map(|&c| self.agg_accum.get(c as usize))
            .collect();
        let cap = if self.config.max_cuts > 0 {
            self.config.max_cuts
        } else {
            usize::MAX
        };
        self.separate_base_flow_row(mip, x_lp, &dedup_idx, &dedup_val, rhs, vub_table, cap, &mut cuts);
        cuts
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
        if self.cut_accum.dim() != n_cols {
            self.cut_accum.resize(n_cols);
        }
        if self.max_contrib.len() != n_cols {
            self.max_contrib.resize(n_cols, 0.0);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_multi_row_aggregated(
        &mut self,
        mip: &MipProblem,
        csr: &nm_core::CsrMatrix,
        x_lp: &[f64],
        activities: &[f64],
        seeds: &[(usize, f64, f64, f64, f64)],
        vub_table: &FlowVubTable,
        cut_cap: usize,
        cuts: &mut Vec<Cut>,
    ) {
        let n_rows = mip.n_rows();
        let limit = seeds.len().min(self.config.max_agg_seeds);
        let max_k = self.config.max_agg_rows.clamp(2, 6);
        let mut used_rows = vec![false; n_rows];
        let mut seen_sets: HashSet<u64> = HashSet::new();
        let mut used_list: Vec<usize> = Vec::with_capacity(max_k);
        let mut agg_touched: Vec<u32> = Vec::new();
        let mut row_cols: Vec<u32> = Vec::new();
        let mut row_vals: Vec<f64> = Vec::new();
        let mut elim_cands: Vec<(usize, f64, f64)> = Vec::new();

        // Deterministic work caps keep small/medium instances well under 20ms while
        // giving full coverage across 512 seeds on network and lot-sizing models.
        let agg_max_nnz = if self.config.max_row_nnz > 0 {
            self.config.max_row_nnz.min(180)
        } else {
            180
        };
        let mut agg_steps_budget = 1_400usize;
        let mut work_ops_budget = 300_000usize;

        // Explore two complementary cut-set growth strategies with balanced cut budgets:
        //   pass 0: max-flow arc-merging cut-set growth (strong on fixed-charge directed trees
        //           like p200x1188c, sp150x300d, khb05250)
        //   pass 1: zero-outflow / slack-eliminating cut-set growth (strong on multi-commodity
        //           and lot-sizing chains like beasleyC3 and tr12-30)
        // `seen_sets` skips identical cut-sets across passes in O(1).
        let phase2_start_len = cuts.len();
        let phase2_room = cut_cap.saturating_sub(phase2_start_len);
        for pass in 0..2 {
            let prefer_outflow = pass == 1;
            let pass_limit = if pass == 0 {
                limit
            } else {
                limit.min(384)
            };
            let pass_cut_cap = if pass == 0 {
                phase2_start_len.saturating_add((phase2_room * 2) / 3 + 1).min(cut_cap)
            } else {
                cut_cap
            };

            for &(seed_r, seed_sign, seed_rhs, seed_slack, _) in &seeds[..pass_limit] {
                if agg_steps_budget == 0 || work_ops_budget == 0 {
                    break;
                }
                if cuts.len() >= pass_cut_cap {
                    break;
                }
                if seed_slack > 1e-2 {
                    continue;
                }
                let (s_cols, s_vals) = csr.row(seed_r);
                if s_cols.len() < 2 {
                    continue;
                }

                used_list.clear();
                agg_touched.clear();
                self.agg_accum.clear();

                let mut seed_bad = false;
                for (&c_u32, &v) in s_cols.iter().zip(s_vals.iter()) {
                    let cu = c_u32 as usize;
                    let sv = seed_sign * v;
                    if sv == 0.0 {
                        continue;
                    }
                    if !sv.is_finite() || sv.abs() > 1e12 {
                        seed_bad = true;
                        break;
                    }
                    if self.agg_abs[cu] == 0.0 {
                        agg_touched.push(c_u32);
                    }
                    self.agg_accum.set(cu, sv);
                    self.agg_err[cu] = 0.0;
                    self.agg_abs[cu] = sv.abs();
                    self.agg_inexact[cu] = false;
                }
                if seed_bad {
                    clear_agg_meta(
                        &mut self.agg_err,
                        &mut self.agg_abs,
                        &mut self.agg_inexact,
                        &agg_touched,
                    );
                    continue;
                }

                let mut agg_rhs = seed_rhs;
                let mut agg_rhs_err = 0.0_f64;
                let mut agg_rhs_abs = seed_rhs.abs();
                used_rows[seed_r] = true;
                used_list.push(seed_r);

                for _step in 1..max_k {
                    if agg_steps_budget == 0 || work_ops_budget == 0 {
                        break;
                    }
                    if cuts.len() >= pass_cut_cap {
                        break;
                    }

                    // Choose shared intermediate continuous flow arcs to cancel across adjacent
                    // flow-balance / inventory rows, including continuous arcs with binary VUBs.
                    let prefer_pos_coeff = (agg_rhs + agg_rhs_err) <= 1e-6;
                    elim_cands.clear();
                    for &c_u32 in &agg_touched {
                        let j = c_u32 as usize;
                        if mip.var_types[j].is_integral() {
                            continue;
                        }
                        let r_j = self.agg_accum.get(j) + self.agg_err[j];
                        if r_j.abs() <= 1e-9 {
                            continue;
                        }
                        let dir_boost = if prefer_outflow && ((r_j > 0.0) == prefer_pos_coeff) {
                            10.0
                        } else {
                            1.0
                        };
                        let l = mip.lp.lower[j];
                        let u = mip.lp.upper[j];
                        let vubs = vub_table.get(j);
                        if vubs.is_empty() {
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
                            if min_dist <= 1e-5 {
                                continue;
                            }
                            let prio = dir_boost * (1e9 + r_j.abs() * min_dist.min(1e6));
                            elim_cands.push((j, r_j, prio));
                        } else if let Some((vub, z_raw, x_lit)) =
                            select_best_flow_vub(vubs, x_lp, x_lp[j], l, u)
                        {
                            let frac_bonus = x_lit * (1.0 - x_lit);
                            if z_raw <= 1e-5 && frac_bonus <= 1e-5 {
                                continue;
                            }
                            let flow_weight = z_raw + 0.25 * vub.cap * frac_bonus;
                            let prio = dir_boost * r_j.abs() * flow_weight;
                            if prio > 1e-9 {
                                elim_cands.push((j, r_j, prio));
                            }
                        }
                    }

                    if elim_cands.is_empty() {
                        break;
                    }
                    elim_cands.sort_by(|a, b| b.2.total_cmp(&a.2));

                    let mut best_partner: Option<(usize, f64, f64, f64)> = None;
                    for &(elim_col, r_k, _) in elim_cands.iter().take(4) {
                        let (col_rows, col_vals) = mip.lp.csc.col(elim_col);
                        if col_rows.len() > 256 {
                            continue;
                        }
                        let mut cand_best: Option<(usize, f64, f64, f64)> = None;
                        for (&cand_u32, &a_rk) in col_rows.iter().zip(col_vals.iter()) {
                            let cand_r = cand_u32 as usize;
                            if used_rows[cand_r] || a_rk.abs() <= 1e-9 {
                                continue;
                            }
                            let (c_cols, c_vals) = csr.row(cand_r);
                            let c_nnz = c_cols.len();
                            if c_nnz < 2
                                || (self.config.max_row_nnz > 0 && c_nnz > self.config.max_row_nnz)
                            {
                                continue;
                            }
                            // Never aggregate a pure 2-variable binary VUB row: merge with adjacent
                            // flow-balance / inventory rows to build true multi-node cut-sets.
                            if c_nnz == 2
                                && (is_binary_col(mip, c_cols[0] as usize)
                                    ^ is_binary_col(mip, c_cols[1] as usize))
                            {
                                continue;
                            }
                            let mult = -r_k / a_rk;
                            let am = mult.abs();
                            if !mult.is_finite() || am < 1e-3 || am > 1e3 {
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
                            if slack > 1e-2 {
                                continue;
                            }

                            // Bonus for canceling additional active continuous arcs already on the
                            // cut boundary (parallel arcs / triangles shrink boundary degree).
                            let mut extra_cancels = 0usize;
                            for (&cc_u32, &cv) in c_cols.iter().zip(c_vals.iter()) {
                                let ccu = cc_u32 as usize;
                                if ccu == elim_col || mip.var_types[ccu].is_integral() {
                                    continue;
                                }
                                let cur_v = self.agg_accum.get(ccu);
                                if cur_v != 0.0 && (cur_v + mult * cv).abs() < 0.5 * cur_v.abs() {
                                    extra_cancels += 1;
                                }
                            }
                            let is_eq_bonus =
                                if lo.is_finite() && hi.is_finite() && (hi - lo).abs() == 0.0 {
                                    200.0
                                } else {
                                    0.0
                                };
                            let score = 1.0 / (1e-4 + slack * am)
                                + 500.0 * (extra_cancels as f64)
                                + is_eq_bonus
                                - 2.0 * (c_nnz as f64);
                            if cand_best.map_or(true, |(_, _, _, bs)| score > bs) {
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

                    // Error-free TwoProd + TwoSum accumulation across the full k-row chain.
                    let (p_cols, p_vals) = csr.row(partner_r);
                    work_ops_budget =
                        work_ops_budget.saturating_sub(p_cols.len() + agg_touched.len() + 8);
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

                    // Skip duplicate cut-sets already examined from another seed node or pass.
                    let set_hash = hash_row_set(&used_list, seed_sign > 0.0);
                    if !seen_sets.insert(set_hash) {
                        continue;
                    }

                    // Recombine exact row and guard EVERY touched column against catastrophic
                    // cancellation (even for exact power-of-2 multipliers like mult == +/-1.0!).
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
                            row_cols.push(c_u32);
                            row_vals.push(val);
                        }
                    }

                    if cancel_unsafe
                        || !eval_rhs.is_finite()
                        || row_cols.len() < 2
                        || row_cols.len() > agg_max_nnz
                    {
                        break;
                    }

                    agg_steps_budget -= 1;
                    self.stats.agg_rows_examined += 1;
                    self.separate_base_flow_row(
                        mip,
                        x_lp,
                        &row_cols,
                        &row_vals,
                        eval_rhs,
                        vub_table,
                        pass_cut_cap,
                        cuts,
                    );
                }

                clear_agg_meta(
                    &mut self.agg_err,
                    &mut self.agg_abs,
                    &mut self.agg_inexact,
                    &agg_touched,
                );
                for &r in &used_list {
                    used_rows[r] = false;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_base_flow_row(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        indices: &[u32],
        coeffs: &[f64],
        rhs: f64,
        vub_table: &FlowVubTable,
        cut_cap: usize,
        cuts: &mut Vec<Cut>,
    ) {
        if indices.len() < 2 || indices.len() != coeffs.len() || !rhs.is_finite() {
            return;
        }

        let mut n_plus: Vec<FlowArc> = Vec::with_capacity(indices.len());
        let mut n_minus: Vec<FlowArc> = Vec::with_capacity(indices.len());
        let mut d = rhs;
        let mut d_abs_sum = rhs.abs();

        for (&col_u32, &a) in indices.iter().zip(coeffs.iter()) {
            let j = col_u32 as usize;
            if j >= mip.n_cols() || !a.is_finite() {
                return;
            }
            if a == 0.0 {
                continue;
            }
            let l = mip.lp.lower[j];
            let u = mip.lp.upper[j];
            let xj = x_lp[j];

            // Fixed variable: substitute directly into d.
            if l.is_finite() && u.is_finite() && (u - l).abs() == 0.0 {
                let delta = a * l;
                d -= delta;
                d_abs_sum += delta.abs();
                if !d.is_finite() {
                    return;
                }
                continue;
            }

            // Binary variable appearing directly in the flow row: 0 <= |a| x_j <= |a| x_j.
            if is_binary_col(mip, j) && l == 0.0 && u == 1.0 {
                let mag = a.abs();
                let xv = xj.clamp(0.0, 1.0);
                let arc = FlowArc {
                    col: col_u32,
                    mag,
                    shift: 0.0,
                    var_comp: false,
                    u_cap: mag,
                    bin_vub: Some((col_u32, false)),
                    z_val: mag * xv,
                    x_val: xv,
                };
                if a > 0.0 {
                    n_plus.push(arc);
                } else {
                    n_minus.push(arc);
                }
                continue;
            }

            // Check available binary VUBs on column `j`.
            let vubs = vub_table.get(j);
            let chosen_vub = select_best_flow_vub(vubs, x_lp, xj, l, u);

            if let Some((vub, z_raw, x_lit)) = chosen_vub {
                let mag = a.abs();
                let u_cap = mag * vub.cap;
                if !u_cap.is_finite() || u_cap <= 1e-9 || u_cap > 1e12 {
                    return;
                }
                let shift = if vub.var_comp { u } else { l };
                let delta = a * shift;
                d -= delta;
                d_abs_sum += delta.abs();
                if !d.is_finite() {
                    return;
                }
                let arc = FlowArc {
                    col: col_u32,
                    mag,
                    shift,
                    var_comp: vub.var_comp,
                    u_cap,
                    bin_vub: Some((vub.bin_col, vub.bin_comp)),
                    z_val: (mag * z_raw).max(0.0),
                    x_val: x_lit.clamp(0.0, 1.0),
                };
                // Sign of z_j in `sum a_k v_k <= b`:
                //   !var_comp: a_k v_k = a_k l + sign(a_k) * z_j => N+ if a>0, N- if a<0
                //   var_comp:  a_k v_k = a_k u - sign(a_k) * z_j => N- if a>0, N+ if a<0
                let in_plus = (a > 0.0) ^ vub.var_comp;
                if in_plus {
                    n_plus.push(arc);
                } else {
                    n_minus.push(arc);
                }
            } else {
                // No binary VUB on column `j`: use simple finite bounds.
                let mag = a.abs();
                if a > 0.0 {
                    if l.is_finite() {
                        // z = a * (v - l) >= 0 in N+ \ C+ (validly dropped).
                        let delta = a * l;
                        d -= delta;
                        d_abs_sum += delta.abs();
                        if !d.is_finite() {
                            return;
                        }
                    } else if u.is_finite() {
                        // a * v = a * u - a * (u - v), z = a * (u - v) >= 0 in R-.
                        let delta = a * u;
                        d -= delta;
                        d_abs_sum += delta.abs();
                        if !d.is_finite() {
                            return;
                        }
                        n_minus.push(FlowArc {
                            col: col_u32,
                            mag,
                            shift: u,
                            var_comp: true,
                            u_cap: f64::INFINITY,
                            bin_vub: None,
                            z_val: (mag * (u - xj)).max(0.0),
                            x_val: 1.0,
                        });
                    } else {
                        // Free variable in row: cannot form valid flow cover.
                        return;
                    }
                } else {
                    // a < 0
                    if l.is_finite() {
                        // a * v = a * l - |a| * (v - l), z = |a| * (v - l) >= 0 in N-.
                        let delta = a * l;
                        d -= delta;
                        d_abs_sum += delta.abs();
                        if !d.is_finite() {
                            return;
                        }
                        let u_cap = if u.is_finite() {
                            mag * (u - l)
                        } else {
                            f64::INFINITY
                        };
                        n_minus.push(FlowArc {
                            col: col_u32,
                            mag,
                            shift: l,
                            var_comp: false,
                            u_cap,
                            bin_vub: None,
                            z_val: (mag * (xj - l)).max(0.0),
                            x_val: 1.0,
                        });
                    } else if u.is_finite() {
                        // a * v = a * u + |a| * (u - v), z = |a| * (u - v) >= 0 in N+ \ C+.
                        let delta = a * u;
                        d -= delta;
                        d_abs_sum += delta.abs();
                        if !d.is_finite() {
                            return;
                        }
                    } else {
                        // Free variable in row: cannot form valid flow cover.
                        return;
                    }
                }
            }
        }

        // Guard against catastrophic cancellation in shifted RHS `d`.
        if d_abs_sum > 1e13 {
            return;
        }
        let d_guard = 1e-12 * (d_abs_sum + 1.0);

        // Demand / Reverse Flow Cover for `sum_{N+} z_j - sum_{N-} z_j <= -D` (`D = -d > 0`):
        // Because `z_j >= 0` for `j in N+`, we always have `sum_{N-} z_j >= D`.
        // For any bounded subset `S subset N-` with `D_R = D - sum_{S} u_j > 0` and `R = N- \ S`:
        //   sum_{j in R_1} min(u_j, D_R) * x_j + sum_{j in R_2} z_j >= D_R
        if d < -(self.config.min_lambda + d_guard) && !n_minus.is_empty() {
            self.separate_demand_flow_cover(mip, x_lp, &n_minus, -d, d_guard, cut_cap, cuts);
            if cuts.len() >= cut_cap {
                return;
            }
        }

        // Only arcs in N+ with a binary VUB can enter C+.
        let n_plus_vub = n_plus.iter().filter(|a| a.bin_vub.is_some()).count();
        if n_plus_vub == 0 {
            return;
        }

        // Quick feasibility check: can sum_{C+} u_j ever exceed d?
        let total_plus_cap: f64 = n_plus
            .iter()
            .filter(|a| a.bin_vub.is_some())
            .map(|a| a.u_cap)
            .sum();
        if !total_plus_cap.is_finite()
            || total_plus_cap > 1e13
            || total_plus_cap <= d + self.config.min_lambda + d_guard
        {
            return;
        }

        // Try multiple C- seed strategies and run greedy cover construction + local refinement.
        let mut best_sgfc: Option<(f64, Vec<bool>, Vec<bool>)> = None;
        let mut best_efc: Option<(f64, Vec<bool>, Vec<bool>)> = None;

        let mut c_minus_seeds: Vec<Vec<bool>> = Vec::with_capacity(4);
        let m_len = n_minus.len();
        c_minus_seeds.push(
            n_minus
                .iter()
                .map(|a| a.u_cap.is_finite() && a.z_val >= a.u_cap - 1e-5 * (1.0 + a.u_cap))
                .collect(),
        );
        if m_len > 0 {
            c_minus_seeds.push(vec![false; m_len]);
            c_minus_seeds.push(
                n_minus
                    .iter()
                    .map(|a| a.u_cap.is_finite() && a.z_val >= 0.5 * a.u_cap)
                    .collect(),
            );
            c_minus_seeds.push(
                n_minus
                    .iter()
                    .map(|a| a.u_cap.is_finite() && a.z_val > 1e-6 && a.x_val >= 0.5)
                    .collect(),
            );
        }

        c_minus_seeds.sort();
        c_minus_seeds.dedup();

        let eff_min_lambda = self.config.min_lambda + 10.0 * d_guard;

        for in_c_minus_init in &c_minus_seeds {
            for mode in 0..3 {
                if let Some((mut in_cp, mut in_cm)) = build_initial_flow_cover(
                    &n_plus,
                    &n_minus,
                    d,
                    in_c_minus_init,
                    mode,
                    eff_min_lambda,
                ) {
                    refine_sgfc_cover(
                        &n_plus,
                        &n_minus,
                        d,
                        &mut in_cp,
                        &mut in_cm,
                        eff_min_lambda,
                    );
                    if let Some(viol) = eval_sgfc_violation(
                        &n_plus,
                        &n_minus,
                        d,
                        &in_cp,
                        &in_cm,
                        eff_min_lambda,
                    ) {
                        if viol > 1e-5
                            && best_sgfc.as_ref().map_or(true, |(bv, _, _)| viol > *bv)
                        {
                            best_sgfc = Some((viol, in_cp.clone(), in_cm.clone()));
                        }
                    }

                    if let Some(viol_efc) = eval_efc_violation(
                        &n_plus,
                        &n_minus,
                        d,
                        &in_cp,
                        &in_cm,
                        eff_min_lambda,
                    ) {
                        if viol_efc > 1e-5
                            && best_efc.as_ref().map_or(true, |(bv, _, _)| viol_efc > *bv)
                        {
                            best_efc = Some((viol_efc, in_cp, in_cm));
                        }
                    }
                }
            }
        }

        if let Some((_, in_cp, in_cm)) = best_sgfc {
            if let Some(cut) = self.materialize_sgfc_cut(
                mip,
                x_lp,
                &n_plus,
                &n_minus,
                d,
                d_guard,
                &in_cp,
                &in_cm,
            ) {
                self.stats.covers_found += 1;
                if self.push_dedup(cuts, cut) {
                    self.stats.sgfc_cuts += 1;
                }
            }
        }

        if cuts.len() < cut_cap {
            if let Some((_, in_cp, in_cm)) = best_efc {
                if let Some(cut) = self.materialize_efc_cut(
                    mip,
                    x_lp,
                    &n_plus,
                    &n_minus,
                    d,
                    d_guard,
                    &in_cp,
                    &in_cm,
                ) {
                    if self.push_dedup(cuts, cut) {
                        self.stats.efc_cuts += 1;
                    }
                }
            }
        }
    }

    /// Separates Demand / Reverse Flow Cover cuts for `sum_{j in N-} z_j >= D` (`D > 0`):
    /// for any bounded `S subset N-` with `D_R = D - sum_{j in S} u_j > 0` and `R = N- \ S`:
    /// ```text
    /// sum_{j in R_1} min(u_j, D_R) * x_j + sum_{j in R_2} z_j >= D_R
    /// ```
    #[allow(clippy::too_many_arguments)]
    fn separate_demand_flow_cover(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        n_minus: &[FlowArc],
        demand: f64,
        d_guard: f64,
        cut_cap: usize,
        cuts: &mut Vec<Cut>,
    ) {
        let has_bin_vub = n_minus.iter().any(|a| a.bin_vub.is_some());
        if !has_bin_vub {
            return;
        }

        // Order bounded candidates for S:
        //   0: descending z_val / u_cap (saturated arcs first: zero LP loss when placed in S)
        //   1: descending x_val, then descending u_cap
        //   2: empty S (tests pure `sum min(u_j, D) x_j >= D` directly!)
        let mut best: Option<(f64, Vec<bool>, f64)> = None;

        for mode in 0..3 {
            let mut in_s = vec![false; n_minus.len()];
            let mut sum_s = 0.0_f64;

            if mode < 2 {
                let mut order: Vec<usize> = (0..n_minus.len())
                    .filter(|&i| n_minus[i].u_cap.is_finite() && n_minus[i].u_cap <= 1e12)
                    .collect();
                if mode == 0 {
                    order.sort_by(|&a, &b| {
                        let ua = n_minus[a].z_val / n_minus[a].u_cap.max(1e-12);
                        let ub = n_minus[b].z_val / n_minus[b].u_cap.max(1e-12);
                        ub.total_cmp(&ua)
                            .then_with(|| n_minus[b].u_cap.total_cmp(&n_minus[a].u_cap))
                    });
                } else {
                    order.sort_by(|&a, &b| {
                        n_minus[b]
                            .x_val
                            .total_cmp(&n_minus[a].x_val)
                            .then_with(|| n_minus[b].u_cap.total_cmp(&n_minus[a].u_cap))
                    });
                }

                // Greedily add arcs to S while keeping D_R = demand - sum_s strictly positive,
                // evaluating violation at every prefix!
                for &idx in &order {
                    let next_sum = sum_s + n_minus[idx].u_cap;
                    if next_sum < demand - (self.config.min_lambda + 10.0 * d_guard) {
                        in_s[idx] = true;
                        sum_s = next_sum;
                        let d_r = demand - sum_s;
                        let viol = eval_demand_cover_violation(n_minus, &in_s, d_r);
                        if viol > 1e-5
                            && best.as_ref().map_or(true, |(bv, _, _)| viol > *bv)
                        {
                            best = Some((viol, in_s.clone(), d_r));
                        }
                    }
                }
            } else {
                // Empty S: D_R = demand.
                let viol = eval_demand_cover_violation(n_minus, &in_s, demand);
                if viol > 1e-5 && best.as_ref().map_or(true, |(bv, _, _)| viol > *bv) {
                    best = Some((viol, in_s, demand));
                }
            }
        }

        let Some((_, in_s, d_r_raw)) = best else {
            return;
        };

        let sum_s: f64 = n_minus
            .iter()
            .zip(in_s.iter())
            .filter(|(_, &inc)| inc)
            .map(|(a, _)| a.u_cap)
            .sum();
        let err_margin = 1e-11 * (demand.abs() + sum_s + 1.0) + d_guard;
        let d_r = d_r_raw - err_margin;
        if !d_r.is_finite() || d_r <= self.config.min_lambda {
            return;
        }

        // Emit in `<=` form: -sum_{R_1} min(u_j, d_r) x_j - sum_{R_2} z_j <= -d_r
        self.cut_accum.clear();
        let mut touched: Vec<u32> = Vec::new();
        let mut cut_rhs = -d_r;

        for (arc, &inc_s) in n_minus.iter().zip(in_s.iter()) {
            if inc_s {
                continue;
            }
            let use_bin = if let Some((bin_col, bin_comp)) = arc.bin_vub {
                let w = arc.u_cap.min(d_r);
                if w * arc.x_val < arc.z_val - 1e-9 || arc.x_val <= 1e-7 {
                    // -w * x_j on LHS
                    if !bin_comp {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            -w,
                        );
                    } else {
                        // -w * (1 - x_b) = +w * x_b - w <= rhs => +w * x_b <= rhs + w
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            w,
                        );
                        cut_rhs += w;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !use_bin {
                add_z_term(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    &mut touched,
                    &mut cut_rhs,
                    arc,
                    -1.0,
                );
            }
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Cover,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, &touched);
        if let Ok(cut) = res {
            self.stats.covers_found += 1;
            if self.push_dedup(cuts, cut) {
                self.stats.sgfc_cuts += 1;
            }
        }

        // Also separate exact Demand Cut-Set MIR cuts on `-sum_{j in N-} z_j <= -D_safe`:
        // for any divisor delta > 0 (e.g. capacity u_j), substituting `z_j <= u_j x_j` on
        // chosen binary-VUB arcs yields multi-unit cut-set inequalities `sum x_j >= ceil(D / u)`.
        if cuts.len() < cut_cap {
            self.separate_demand_cutset_mir(mip, x_lp, n_minus, demand, d_guard, cuts);
        }
    }

    /// Separates exact Demand Cut-Set MIR cuts from `sum_{j in N-} z_j >= demand`:
    /// for candidate divisors `delta in {u_j : j in N-, bin_vub}`, substitutes `z_j <= u_j x_lit`
    /// where tighter than continuous MIR slack and applies the exact MIR function `G_f`.
    #[allow(clippy::too_many_arguments)]
    fn separate_demand_cutset_mir(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        n_minus: &[FlowArc],
        demand: f64,
        d_guard: f64,
        cuts: &mut Vec<Cut>,
    ) {
        let d_safe = demand - (1e-11 * (demand.abs() + 1.0) + d_guard);
        if !d_safe.is_finite() || d_safe <= self.config.min_lambda {
            return;
        }

        // Collect up to 12 distinct capacity divisors from binary-VUB arcs in N-.
        let mut divisors: Vec<f64> = Vec::with_capacity(12);
        for arc in n_minus {
            if arc.bin_vub.is_some()
                && arc.u_cap.is_finite()
                && arc.u_cap > 1e-6
                && arc.u_cap <= 1e9
            {
                let exists = divisors
                    .iter()
                    .any(|&d| (d - arc.u_cap).abs() <= 1e-9 * d.max(arc.u_cap));
                if !exists {
                    divisors.push(arc.u_cap);
                    if divisors.len() >= 12 {
                        break;
                    }
                }
            }
        }
        if divisors.is_empty() {
            return;
        }

        let mut best_cut: Option<(f64, Cut)> = None;
        let mut touched: Vec<u32> = Vec::new();

        for &delta in &divisors {
            let b_scaled = -d_safe / delta;
            if !b_scaled.is_finite() || b_scaled.abs() > 1e9 {
                continue;
            }
            let b_floor = b_scaled.floor();
            let f = b_scaled - b_floor;
            if f < 0.01 || f > 0.99 {
                continue;
            }
            let gamma_c = -1.0 / (delta * (1.0 - f));
            if !gamma_c.is_finite() || gamma_c.abs() > 1e9 {
                continue;
            }

            // Quick LP violation precheck before touching accumulators.
            let mut est_lhs = 0.0_f64;
            for arc in n_minus {
                let lhs_c = gamma_c * arc.z_val;
                if arc.bin_vub.is_some() && arc.u_cap <= 1e9 * delta {
                    let u_safe = arc.u_cap * (1.0 + 1e-13);
                    let gamma_b = mir_function(-u_safe / delta, f);
                    let lhs_b = gamma_b * arc.x_val;
                    est_lhs += lhs_b.max(lhs_c);
                } else {
                    est_lhs += lhs_c;
                }
            }
            if est_lhs - b_floor <= 1e-5 {
                continue;
            }

            self.cut_accum.clear();
            touched.clear();
            let mut cut_rhs = b_floor;
            let mut ok = true;

            for arc in n_minus {
                let lhs_c = gamma_c * arc.z_val;
                let mut used_bin = false;
                if let Some((bin_col, bin_comp)) = arc.bin_vub {
                    if arc.u_cap <= 1e9 * delta {
                        let u_safe = arc.u_cap * (1.0 + 1e-13);
                        let gamma_b = mir_function(-u_safe / delta, f);
                        if !gamma_b.is_finite() || gamma_b.abs() > 1e9 {
                            ok = false;
                            break;
                        }
                        if gamma_b * arc.x_val > lhs_c + 1e-12 {
                            if gamma_b != 0.0 {
                                if !bin_comp {
                                    add_cut_coeff(
                                        &mut self.cut_accum,
                                        &mut self.max_contrib,
                                        &mut touched,
                                        bin_col as usize,
                                        gamma_b,
                                    );
                                } else {
                                    // gamma_b * (1 - x_b) <= rhs => -gamma_b * x_b <= rhs - gamma_b
                                    add_cut_coeff(
                                        &mut self.cut_accum,
                                        &mut self.max_contrib,
                                        &mut touched,
                                        bin_col as usize,
                                        -gamma_b,
                                    );
                                    cut_rhs -= gamma_b;
                                }
                            }
                            used_bin = true;
                        }
                    }
                }
                if !used_bin {
                    add_z_term(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        &mut cut_rhs,
                        arc,
                        gamma_c,
                    );
                }
            }

            if !ok {
                clear_max_contrib(&mut self.max_contrib, &touched);
                continue;
            }

            let res = finalize_le_cut(
                mip,
                x_lp,
                &self.cut_accum,
                Some(&self.max_contrib),
                cut_rhs,
                CutKind::Cover,
                &self.config.hygiene,
            );
            clear_max_contrib(&mut self.max_contrib, &touched);

            if let Ok(cut) = res {
                let eff = cut.efficacy(x_lp);
                if best_cut.as_ref().map_or(true, |(be, _)| eff > *be) {
                    best_cut = Some((eff, cut));
                }
            }
        }

        if let Some((_, cut)) = best_cut {
            self.stats.covers_found += 1;
            if self.push_dedup(cuts, cut) {
                self.stats.sgfc_cuts += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_sgfc_cut(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        n_plus: &[FlowArc],
        n_minus: &[FlowArc],
        d: f64,
        d_guard: f64,
        in_cp: &[bool],
        in_cm: &[bool],
    ) -> Option<Cut> {
        let sum_cp: f64 = n_plus
            .iter()
            .zip(in_cp.iter())
            .filter(|(_, &inc)| inc)
            .map(|(a, _)| a.u_cap)
            .sum();
        let sum_cm: f64 = n_minus
            .iter()
            .zip(in_cm.iter())
            .filter(|(_, &inc)| inc)
            .map(|(a, _)| a.u_cap)
            .sum();
        let cancel_margin = 1e-11 * (sum_cp + sum_cm + d.abs() + 1.0) + d_guard;
        let lambda = sum_cp - sum_cm - d;
        if !lambda.is_finite() || lambda <= self.config.min_lambda + cancel_margin {
            return None;
        }

        self.cut_accum.clear();
        let mut touched: Vec<u32> = Vec::new();
        let mut cut_rhs = d + sum_cm + cancel_margin;

        // LHS: sum_{j in C+} (z_j + max(u_j - lambda, 0) * (1 - x_j))
        for (arc, &inc) in n_plus.iter().zip(in_cp.iter()) {
            if !inc {
                continue;
            }
            let (bin_col, bin_comp) = arc.bin_vub?;
            add_z_term(
                &mut self.cut_accum,
                &mut self.max_contrib,
                &mut touched,
                &mut cut_rhs,
                arc,
                1.0,
            );
            let coeff_1mx = (arc.u_cap - lambda).max(0.0);
            if coeff_1mx > 0.0 {
                if !bin_comp {
                    // +w * (1 - x_b) <= rhs  =>  -w * x_b <= rhs - w
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        bin_col as usize,
                        -coeff_1mx,
                    );
                    cut_rhs -= coeff_1mx;
                } else {
                    // x_j = 1 - x_b => 1 - x_j = x_b => +w * x_b <= rhs
                    add_cut_coeff(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        bin_col as usize,
                        coeff_1mx,
                    );
                }
            }
        }

        // RHS: + sum_{j in L-} min(u_j, lambda) * x_j + sum_{j in R-} z_j
        // Moved to LHS as negative terms.
        for (arc, &inc) in n_minus.iter().zip(in_cm.iter()) {
            if inc {
                continue;
            }
            let use_l_minus = if let Some((bin_col, bin_comp)) = arc.bin_vub {
                let w = arc.u_cap.min(lambda);
                if w * arc.x_val < arc.z_val - 1e-9 {
                    // -w * x_j on LHS
                    if !bin_comp {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            -w,
                        );
                    } else {
                        // -w * (1 - x_b) = +w * x_b - w <= rhs => +w * x_b <= rhs + w
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            w,
                        );
                        cut_rhs += w;
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };

            if !use_l_minus {
                // Keep in R-: -z_j on LHS.
                add_z_term(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    &mut touched,
                    &mut cut_rhs,
                    arc,
                    -1.0,
                );
            }
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Cover,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, &touched);
        res.ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_efc_cut(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        n_plus: &[FlowArc],
        n_minus: &[FlowArc],
        d: f64,
        d_guard: f64,
        in_cp: &[bool],
        in_cm: &[bool],
    ) -> Option<Cut> {
        let mut sum_cp = 0.0_f64;
        let mut u_bar = 0.0_f64;
        for (arc, &inc) in n_plus.iter().zip(in_cp.iter()) {
            if inc {
                sum_cp += arc.u_cap;
                if arc.u_cap > u_bar {
                    u_bar = arc.u_cap;
                }
            }
        }
        let sum_cm: f64 = n_minus
            .iter()
            .zip(in_cm.iter())
            .filter(|(_, &inc)| inc)
            .map(|(a, _)| a.u_cap)
            .sum();
        let cancel_margin = 1e-11 * (sum_cp + sum_cm + d.abs() + 1.0) + d_guard;
        let lambda = sum_cp - sum_cm - d;
        if !lambda.is_finite() || lambda <= self.config.min_lambda + cancel_margin {
            return None;
        }

        let mut has_l_plus = false;
        self.cut_accum.clear();
        let mut touched: Vec<u32> = Vec::new();
        let mut cut_rhs = d + sum_cm + cancel_margin;

        // C+ terms and L+ lifted terms.
        for (arc, &inc) in n_plus.iter().zip(in_cp.iter()) {
            if inc {
                let (bin_col, bin_comp) = arc.bin_vub?;
                add_z_term(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    &mut touched,
                    &mut cut_rhs,
                    arc,
                    1.0,
                );
                let w = (arc.u_cap - lambda).max(0.0);
                if w > 0.0 {
                    if !bin_comp {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            -w,
                        );
                        cut_rhs -= w;
                    } else {
                        add_cut_coeff(
                            &mut self.cut_accum,
                            &mut self.max_contrib,
                            &mut touched,
                            bin_col as usize,
                            w,
                        );
                    }
                }
            } else if let Some((bin_col, bin_comp)) = arc.bin_vub {
                let beta = (u_bar.max(arc.u_cap) - lambda).max(0.0);
                if arc.z_val - beta * arc.x_val > 1e-6 {
                    has_l_plus = true;
                    add_z_term(
                        &mut self.cut_accum,
                        &mut self.max_contrib,
                        &mut touched,
                        &mut cut_rhs,
                        arc,
                        1.0,
                    );
                    if beta > 0.0 {
                        if !bin_comp {
                            add_cut_coeff(
                                &mut self.cut_accum,
                                &mut self.max_contrib,
                                &mut touched,
                                bin_col as usize,
                                -beta,
                            );
                        } else {
                            add_cut_coeff(
                                &mut self.cut_accum,
                                &mut self.max_contrib,
                                &mut touched,
                                bin_col as usize,
                                beta,
                            );
                            cut_rhs += beta;
                        }
                    }
                }
            }
        }

        if !has_l_plus {
            clear_max_contrib(&mut self.max_contrib, &touched);
            return None;
        }

        // For EFC, L- MUST be empty: every j in N- \ C- stays in R-.
        for (arc, &inc) in n_minus.iter().zip(in_cm.iter()) {
            if !inc {
                add_z_term(
                    &mut self.cut_accum,
                    &mut self.max_contrib,
                    &mut touched,
                    &mut cut_rhs,
                    arc,
                    -1.0,
                );
            }
        }

        let res = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            Some(&self.max_contrib),
            cut_rhs,
            CutKind::Cover,
            &self.config.hygiene,
        );
        clear_max_contrib(&mut self.max_contrib, &touched);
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

/// Convenience function to separate Generalized Flow Cover cuts on `mip` at `x_lp`.
pub fn separate_flow_cover_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    config: &FlowCoverConfig,
) -> Vec<Cut> {
    let mut gen = FlowCoverGenerator::new(*config);
    gen.generate(mip, x_lp, None, None, None, None)
}

fn select_best_flow_vub(
    vubs: &[FlowVub],
    x_lp: &[f64],
    xj: f64,
    l: f64,
    u: f64,
) -> Option<(FlowVub, f64, f64)> {
    let mut best: Option<(f64, f64, FlowVub, f64, f64)> = None;
    for &vub in vubs {
        let b = vub.bin_col as usize;
        if b >= x_lp.len() {
            continue;
        }
        let xb = x_lp[b].clamp(0.0, 1.0);
        let x_lit = if vub.bin_comp { 1.0 - xb } else { xb };
        let z_raw = if vub.var_comp {
            (u - xj).max(0.0)
        } else {
            (xj - l).max(0.0)
        };
        let slack = (vub.cap * x_lit - z_raw).max(0.0);
        // Prefer tightest VUB slack, breaking ties by smaller capacity.
        let better = match best {
            None => true,
            Some((best_slack, best_cap, _, _, _)) => {
                slack < best_slack - 1e-9
                    || ((slack - best_slack).abs() <= 1e-9 && vub.cap < best_cap)
            }
        };
        if better {
            best = Some((slack, vub.cap, vub, z_raw, x_lit));
        }
    }
    best.map(|(_, _, vub, z_raw, x_lit)| (vub, z_raw, x_lit))
}

fn build_initial_flow_cover(
    n_plus: &[FlowArc],
    n_minus: &[FlowArc],
    d: f64,
    in_cm_seed: &[bool],
    mode: usize,
    min_lambda: f64,
) -> Option<(Vec<bool>, Vec<bool>)> {
    let sum_cm: f64 = n_minus
        .iter()
        .zip(in_cm_seed.iter())
        .filter(|(_, &inc)| inc)
        .map(|(a, _)| a.u_cap)
        .sum();
    let target = d + sum_cm;

    let mut order: Vec<usize> = (0..n_plus.len())
        .filter(|&i| n_plus[i].bin_vub.is_some())
        .collect();
    if order.is_empty() {
        return None;
    }

    match mode {
        0 => {
            // Descending x_val, then descending z_val / u_cap, then ascending u_cap.
            order.sort_by(|&a, &b| {
                n_plus[b]
                    .x_val
                    .total_cmp(&n_plus[a].x_val)
                    .then_with(|| {
                        (n_plus[b].z_val / n_plus[b].u_cap)
                            .total_cmp(&(n_plus[a].z_val / n_plus[a].u_cap))
                    })
                    .then_with(|| n_plus[a].u_cap.total_cmp(&n_plus[b].u_cap))
            });
        }
        1 => {
            // GNS knapsack density: ascending (1 - x_val) / u_cap.
            order.sort_by(|&a, &b| {
                let da = (1.0 - n_plus[a].x_val) / n_plus[a].u_cap.max(1e-12);
                let db = (1.0 - n_plus[b].x_val) / n_plus[b].u_cap.max(1e-12);
                da.total_cmp(&db)
                    .then_with(|| n_plus[b].z_val.total_cmp(&n_plus[a].z_val))
            });
        }
        _ => {
            // Descending flow utilization z_val / u_cap, then descending x_val.
            order.sort_by(|&a, &b| {
                let ua = n_plus[a].z_val / n_plus[a].u_cap.max(1e-12);
                let ub = n_plus[b].z_val / n_plus[b].u_cap.max(1e-12);
                ub.total_cmp(&ua)
                    .then_with(|| n_plus[b].x_val.total_cmp(&n_plus[a].x_val))
            });
        }
    }

    let mut in_cp = vec![false; n_plus.len()];
    let mut sum_cp = 0.0_f64;

    for &idx in &order {
        in_cp[idx] = true;
        sum_cp += n_plus[idx].u_cap;
        if sum_cp > target + min_lambda {
            break;
        }
    }

    if sum_cp <= target + min_lambda {
        return None;
    }

    // Minimalize cover: drop elements with largest (1 - x_val) that keep sum_cp > target + min_lambda
    // and do not worsen exact violation.
    let mut best_viol = eval_sgfc_violation(n_plus, n_minus, d, &in_cp, in_cm_seed, min_lambda)
        .unwrap_or(f64::NEG_INFINITY);

    let mut in_list: Vec<usize> = (0..n_plus.len()).filter(|&i| in_cp[i]).collect();
    in_list.sort_by(|&a, &b| {
        (1.0 - n_plus[b].x_val)
            .total_cmp(&(1.0 - n_plus[a].x_val))
            .then_with(|| n_plus[a].u_cap.total_cmp(&n_plus[b].u_cap))
    });
    for idx in in_list {
        if sum_cp - n_plus[idx].u_cap > target + min_lambda {
            in_cp[idx] = false;
            let cand_viol = eval_sgfc_violation(n_plus, n_minus, d, &in_cp, in_cm_seed, min_lambda)
                .unwrap_or(f64::NEG_INFINITY);
            if cand_viol >= best_viol - 1e-9 {
                sum_cp -= n_plus[idx].u_cap;
                best_viol = cand_viol;
            } else {
                in_cp[idx] = true;
            }
        }
    }

    Some((in_cp, in_cm_seed.to_vec()))
}

fn refine_sgfc_cover(
    n_plus: &[FlowArc],
    n_minus: &[FlowArc],
    d: f64,
    in_cp: &mut [bool],
    in_cm: &mut [bool],
    min_lambda: f64,
) {
    let mut cur_viol =
        match eval_sgfc_violation(n_plus, n_minus, d, in_cp, in_cm, min_lambda) {
            Some(v) => v,
            None => return,
        };

    // Fast bounded single-flip hill-climbing on (C+, C-) directly optimizing exact SGFC violation.
    let total_arcs = n_plus.len() + n_minus.len();
    let max_passes = if total_arcs > 48 {
        1
    } else if total_arcs > 24 {
        2
    } else {
        3
    };
    for _ in 0..max_passes {
        let mut improved = false;

        for i in 0..n_plus.len() {
            if n_plus[i].bin_vub.is_none() {
                continue;
            }
            // Skip arcs with x_val == 0 and z_val == 0 when adding to C+.
            if !in_cp[i] && n_plus[i].x_val <= 1e-7 && n_plus[i].z_val <= 1e-7 {
                continue;
            }
            in_cp[i] = !in_cp[i];
            if let Some(v) = eval_sgfc_violation(n_plus, n_minus, d, in_cp, in_cm, min_lambda) {
                if v > cur_viol + 1e-7 {
                    cur_viol = v;
                    improved = true;
                    continue;
                }
            }
            in_cp[i] = !in_cp[i];
        }

        for j in 0..n_minus.len() {
            if !n_minus[j].u_cap.is_finite() {
                continue;
            }
            in_cm[j] = !in_cm[j];
            if let Some(v) = eval_sgfc_violation(n_plus, n_minus, d, in_cp, in_cm, min_lambda) {
                if v > cur_viol + 1e-7 {
                    cur_viol = v;
                    improved = true;
                    continue;
                }
            }
            in_cm[j] = !in_cm[j];
        }

        if !improved {
            break;
        }
    }
}

fn eval_sgfc_violation(
    n_plus: &[FlowArc],
    n_minus: &[FlowArc],
    d: f64,
    in_cp: &[bool],
    in_cm: &[bool],
    min_lambda: f64,
) -> Option<f64> {
    let mut sum_cp = 0.0_f64;
    let mut sum_cm = 0.0_f64;
    for (a, &inc) in n_plus.iter().zip(in_cp.iter()) {
        if inc {
            sum_cp += a.u_cap;
        }
    }
    for (a, &inc) in n_minus.iter().zip(in_cm.iter()) {
        if inc {
            sum_cm += a.u_cap;
        }
    }
    let lambda = sum_cp - sum_cm - d;
    if !lambda.is_finite() || lambda <= min_lambda {
        return None;
    }

    let mut lhs = 0.0_f64;
    for (a, &inc) in n_plus.iter().zip(in_cp.iter()) {
        if inc {
            lhs += a.z_val + (a.u_cap - lambda).max(0.0) * (1.0 - a.x_val);
        }
    }
    let mut rhs = d + sum_cm;
    for (a, &inc) in n_minus.iter().zip(in_cm.iter()) {
        if !inc {
            if a.bin_vub.is_some() {
                let l_term = a.u_cap.min(lambda) * a.x_val;
                rhs += l_term.min(a.z_val);
            } else {
                rhs += a.z_val;
            }
        }
    }
    Some(lhs - rhs)
}

fn eval_efc_violation(
    n_plus: &[FlowArc],
    n_minus: &[FlowArc],
    d: f64,
    in_cp: &[bool],
    in_cm: &[bool],
    min_lambda: f64,
) -> Option<f64> {
    let mut sum_cp = 0.0_f64;
    let mut u_bar = 0.0_f64;
    for (a, &inc) in n_plus.iter().zip(in_cp.iter()) {
        if inc {
            sum_cp += a.u_cap;
            if a.u_cap > u_bar {
                u_bar = a.u_cap;
            }
        }
    }
    let mut sum_cm = 0.0_f64;
    for (a, &inc) in n_minus.iter().zip(in_cm.iter()) {
        if inc {
            sum_cm += a.u_cap;
        }
    }
    let lambda = sum_cp - sum_cm - d;
    if !lambda.is_finite() || lambda <= min_lambda {
        return None;
    }

    let mut lhs = 0.0_f64;
    let mut lifted_gain = 0.0_f64;
    for (a, &inc) in n_plus.iter().zip(in_cp.iter()) {
        if inc {
            lhs += a.z_val + (a.u_cap - lambda).max(0.0) * (1.0 - a.x_val);
        } else if a.bin_vub.is_some() {
            let beta = (u_bar.max(a.u_cap) - lambda).max(0.0);
            let gain = a.z_val - beta * a.x_val;
            if gain > 1e-6 {
                lhs += gain;
                lifted_gain += gain;
            }
        }
    }
    if lifted_gain <= 1e-6 {
        return None;
    }

    let mut rhs = d + sum_cm;
    for (a, &inc) in n_minus.iter().zip(in_cm.iter()) {
        if !inc {
            rhs += a.z_val;
        }
    }
    Some(lhs - rhs)
}

fn eval_demand_cover_violation(n_minus: &[FlowArc], in_s: &[bool], d_r: f64) -> f64 {
    if !d_r.is_finite() || d_r <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let mut lhs = 0.0_f64;
    for (a, &inc_s) in n_minus.iter().zip(in_s.iter()) {
        if !inc_s {
            if a.bin_vub.is_some() {
                let bin_term = a.u_cap.min(d_r) * a.x_val;
                lhs += bin_term.min(a.z_val);
            } else {
                lhs += a.z_val;
            }
        }
    }
    d_r - lhs
}

#[inline]
fn add_z_term(
    accum: &mut IndexedVec,
    max_contrib: &mut [f64],
    touched: &mut Vec<u32>,
    cut_rhs: &mut f64,
    arc: &FlowArc,
    sign: f64,
) {
    // sign = +1.0 adds +z_j to LHS; sign = -1.0 adds -z_j to LHS.
    // !var_comp: z_j = mag * (v_j - shift) => sign * mag * v_j <= rhs + sign * mag * shift
    //  var_comp: z_j = mag * (shift - v_j) => -sign * mag * v_j <= rhs - sign * mag * shift
    let col = arc.col as usize;
    if !arc.var_comp {
        let delta = sign * arc.mag;
        add_cut_coeff(accum, max_contrib, touched, col, delta);
        *cut_rhs += delta * arc.shift;
    } else {
        let delta = -sign * arc.mag;
        add_cut_coeff(accum, max_contrib, touched, col, delta);
        *cut_rhs += delta * arc.shift;
    }
}

#[inline]
pub(crate) fn is_binary_col(mip: &MipProblem, col: usize) -> bool {
    if col >= mip.n_cols() || !mip.var_types[col].is_integral() {
        return false;
    }
    let l = mip.lp.lower[col];
    let u = mip.lp.upper[col];
    l.is_finite() && u.is_finite() && l >= -1e-9 && u <= 1.0 + 1e-9 && l <= u + 1e-9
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

/// Retains a balanced mix of top Phase 1 (single-row) and Phase 2 (multi-row aggregated) cuts
/// capped at `max_cuts`, sorted by descending efficacy within each phase.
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
