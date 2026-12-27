//! Implied Bound and Probing Cutting-Plane Generator (`impl_bound.rs`).
//!
//! Separates globally valid 2-variable implied bound and binary implication inequalities:
//! 1. Violated `nm_probing::LiftedVarBound` inequalities:
//!    - Upper: `y_j <= b_0 + (b_1 - b_0) * x_k`
//!    - Lower: `y_j >= b_0 + (b_1 - b_0) * x_k`
//! 2. Violated `nm_probing::ImplicationGraph` variable bound implications (`BoundImplication`)
//!    combined with global finite variable bounds (or paired `x_k = 0` and `x_k = 1` bounds).
//! 3. Violated `nm_probing::ImplicationGraph` 2-variable binary implications:
//!    - `x_i + x_j <= 1`, `x_i <= x_j`, `x_j <= x_i`, `x_i + x_j >= 1`
//!    plus forced binary literal cuts when violated by `x_lp`.
//! 4. Standalone row-derived implied bound cuts extracted directly from single rows
//!    `a^T x <= b` via activity-bound tightening under tentative binary fixings (available
//!    even when full probing has not been run).
//!
//! All emitted cuts pass through `nm_cuts_gmi::finalize_le_cut` for strict numerical hygiene,
//! conservative RHS relaxation, and deduplication.

use std::borrow::Cow;

use nm_core::{Cut, CutKind, IndexedVec, MipProblem};
use nm_cuts_gmi::{finalize_le_cut, CutHygieneConfig};
use nm_probing::{BoundType, ImplicationGraph, LiftedVarBound, Literal, ProbingResult, ProbingStatus};

/// Configuration for the Implied Bound and Probing cut separator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpliedBoundConfig {
    /// Maximum number of implied bound / implication cuts emitted per round (0 = unlimited).
    pub max_cuts: usize,
    /// Separate cuts from `LiftedVarBound` entries.
    pub use_lifted_bounds: bool,
    /// Separate cuts from `ImplicationGraph` binary 2-variable implications and forced literals.
    pub use_binary_implications: bool,
    /// Separate cuts from `ImplicationGraph` variable `BoundImplication` entries.
    pub use_graph_bound_implications: bool,
    /// Extract and separate standalone implied bound cuts directly from problem rows.
    pub use_row_implied_bounds: bool,
    /// Maximum row nonzeros considered during standalone row implied bound extraction.
    pub max_row_nnz: usize,
    /// Maximum pairwise parallelism for intra-round deduplication.
    pub dedup_parallelism: f64,
    /// Numerical hygiene configuration.
    pub hygiene: CutHygieneConfig,
}

impl Default for ImpliedBoundConfig {
    fn default() -> Self {
        Self {
            max_cuts: 100,
            use_lifted_bounds: true,
            use_binary_implications: true,
            use_graph_bound_implications: true,
            use_row_implied_bounds: true,
            max_row_nnz: 300,
            dedup_parallelism: 0.999,
            hygiene: CutHygieneConfig::default(),
        }
    }
}

/// Diagnostic counters from an implied bound separation pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImpliedBoundStats {
    pub lifted_bounds_checked: usize,
    pub lifted_bound_cuts: usize,
    pub binary_implications_checked: usize,
    pub binary_implication_cuts: usize,
    pub graph_bound_implications_checked: usize,
    pub graph_bound_implication_cuts: usize,
    pub row_implied_bounds_checked: usize,
    pub row_implied_bound_cuts: usize,
    pub duplicates_filtered: usize,
}

/// Reusable separator for Implied Bound and Probing cuts.
#[derive(Debug, Clone)]
pub struct ImpliedBoundGenerator {
    pub config: ImpliedBoundConfig,
    pub stats: ImpliedBoundStats,
    cut_accum: IndexedVec,
}

impl ImpliedBoundGenerator {
    /// Creates a new `ImpliedBoundGenerator` with the given configuration.
    pub fn new(config: ImpliedBoundConfig) -> Self {
        Self {
            config,
            stats: ImpliedBoundStats::default(),
            cut_accum: IndexedVec::new(0),
        }
    }

    /// Creates an `ImpliedBoundGenerator` with default configuration.
    pub fn with_defaults() -> Self {
        Self::new(ImpliedBoundConfig::default())
    }

    /// Resets accumulated statistics.
    pub fn reset_stats(&mut self) {
        self.stats = ImpliedBoundStats::default();
    }

    /// Separates violated implied bound and probing cuts from a `ProbingResult` (plus
    /// optional standalone row implied bounds).
    pub fn generate_from_probing(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        probing: &ProbingResult,
    ) -> Vec<Cut> {
        if probing.status == ProbingStatus::Infeasible {
            return Vec::new();
        }
        self.generate(
            mip,
            x_lp,
            Some(&probing.impl_graph),
            Some(&probing.lifted_bounds),
            Some(&probing.lower),
            Some(&probing.upper),
        )
    }

    /// Separates violated implied bound and implication cuts from optional `ImplicationGraph`,
    /// optional `LiftedVarBound`s, optional tighter global bounds, and standalone problem rows.
    pub fn generate(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        impl_graph: Option<&ImplicationGraph>,
        lifted_bounds: Option<&[LiftedVarBound]>,
        tight_lower: Option<&[f64]>,
        tight_upper: Option<&[f64]>,
    ) -> Vec<Cut> {
        let n_cols = mip.n_cols();
        if n_cols == 0 || x_lp.len() != n_cols || !x_lp.iter().all(|v| v.is_finite()) {
            return Vec::new();
        }
        if self.cut_accum.dim() != n_cols {
            self.cut_accum.resize(n_cols);
        }

        let lower = tight_lower
            .filter(|v| v.len() == n_cols && v.iter().all(|x| !x.is_nan()))
            .unwrap_or(&mip.lp.lower);
        let upper = tight_upper
            .filter(|v| v.len() == n_cols && v.iter().all(|x| !x.is_nan()))
            .unwrap_or(&mip.lp.upper);

        // Collect all candidates `(efficacy, cut, origin)` so we prioritize strongest cuts
        // when `max_cuts` is bounded.
        let mut candidates: Vec<(f64, Cut, u8)> = Vec::new();

        // 1. LiftedVarBound cuts from probing.
        if self.config.use_lifted_bounds {
            if let Some(lbs) = lifted_bounds {
                self.separate_lifted_bounds(mip, x_lp, lbs, &mut candidates);
            }
        }

        // 2. Binary 2-variable implications and bound implications from ImplicationGraph.
        if let Some(ig) = impl_graph {
            if self.config.use_binary_implications {
                self.separate_binary_implications(mip, x_lp, ig, &mut candidates);
            }
            if self.config.use_graph_bound_implications {
                self.separate_graph_bound_implications(mip, x_lp, ig, lower, upper, &mut candidates);
            }
        }

        // 3. Standalone row-derived implied bound cuts.
        if self.config.use_row_implied_bounds {
            self.separate_row_implied_bounds(mip, x_lp, lower, upper, &mut candidates);
        }

        // Sort descending by efficacy for deterministic best-first selection.
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

        let mut cuts: Vec<Cut> = Vec::new();
        for (_, cut, origin) in candidates {
            if self.config.max_cuts > 0 && cuts.len() >= self.config.max_cuts {
                break;
            }
            if self.push_dedup(&mut cuts, cut) {
                match origin {
                    0 => self.stats.lifted_bound_cuts += 1,
                    1 => self.stats.binary_implication_cuts += 1,
                    2 => self.stats.graph_bound_implication_cuts += 1,
                    _ => self.stats.row_implied_bound_cuts += 1,
                }
            }
        }

        cuts
    }

    fn separate_lifted_bounds(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        lbs: &[LiftedVarBound],
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        let n_cols = mip.n_cols();
        for lb in lbs {
            self.stats.lifted_bounds_checked += 1;
            let v = lb.var as usize;
            let b = lb.bin_col as usize;
            if v >= n_cols
                || b >= n_cols
                || v == b
                || !crate::flow_cover::is_binary_col(mip, b)
                || !lb.base.is_finite()
                || !lb.slope.is_finite()
            {
                continue;
            }
            // Fast pre-check on raw violation before building cut.
            let x_v = x_lp[v];
            let x_b = x_lp[b];
            let bound_at_lp = lb.base + lb.slope * x_b;
            let raw_viol = match lb.bound_type {
                BoundType::Upper => x_v - bound_at_lp,
                BoundType::Lower => bound_at_lp - x_v,
            };
            if raw_viol <= 1e-7 {
                continue;
            }

            self.cut_accum.clear();
            let rhs = match lb.bound_type {
                BoundType::Upper => {
                    // x_v - slope * x_b <= base
                    self.cut_accum.set(v, 1.0);
                    self.cut_accum.set(b, -lb.slope);
                    lb.base
                }
                BoundType::Lower => {
                    // -x_v + slope * x_b <= -base
                    self.cut_accum.set(v, -1.0);
                    self.cut_accum.set(b, lb.slope);
                    -lb.base
                }
            };
            if let Ok(cut) = finalize_le_cut(
                mip,
                x_lp,
                &self.cut_accum,
                None,
                rhs,
                CutKind::Conflict,
                &self.config.hygiene,
            ) {
                let eff = cut.efficacy(x_lp);
                candidates.push((eff, cut, 0));
            }
        }
    }

    fn separate_binary_implications(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        ig: &ImplicationGraph,
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        let map = ig.binary_map();
        let n_cols = mip.n_cols();

        // Forced binary literals (x_col == 0 or x_col == 1).
        for lit in ig.forced_literals() {
            let (col, val) = map.lit_to_col_val(lit);
            let c = col as usize;
            if c >= n_cols {
                continue;
            }
            self.cut_accum.clear();
            let (coeff, rhs, raw_viol) = if val {
                // x_c >= 1  <=>  -x_c <= -1
                (-1.0, -1.0, 1.0 - x_lp[c])
            } else {
                // x_c <= 0
                (1.0, 0.0, x_lp[c])
            };
            if raw_viol <= 1e-7 {
                continue;
            }
            self.cut_accum.set(c, coeff);
            if let Ok(cut) = finalize_le_cut(
                mip,
                x_lp,
                &self.cut_accum,
                None,
                rhs,
                CutKind::Conflict,
                &self.config.hygiene,
            ) {
                let eff = cut.efficacy(x_lp);
                candidates.push((eff, cut, 1));
            }
        }

        // Pairwise binary implications u => v.
        // Only emit edges with u.bin_var() < v.bin_var() so contrapositive !v => !u is never duplicated.
        for u_raw in 0..ig.n_literals() {
            let u = Literal::from_raw(u_raw as u32);
            let u_bin = u.bin_var();
            let (col_u, val_u) = map.lit_to_col_val(u);
            let cu = col_u as usize;
            if cu >= n_cols {
                continue;
            }
            let xu = x_lp[cu];
            // Indicator value of literal u at x_lp:
            let ind_u = if val_u { xu } else { 1.0 - xu };
            if ind_u <= 1e-7 {
                // ind_u <= ind_v cannot be violated if ind_u <= 0.
                continue;
            }

            for &v in ig.implied_by(u) {
                if u_bin >= v.bin_var() {
                    continue;
                }
                self.stats.binary_implications_checked += 1;
                let (col_v, val_v) = map.lit_to_col_val(v);
                let cv = col_v as usize;
                if cv >= n_cols || cu == cv {
                    continue;
                }
                let xv = x_lp[cv];
                let ind_v = if val_v { xv } else { 1.0 - xv };
                // u => v  <==>  ind_u <= ind_v  <==>  ind_u - ind_v <= 0.
                let raw_viol = ind_u - ind_v;
                if raw_viol <= 1e-7 {
                    continue;
                }

                self.cut_accum.clear();
                let (a_u, a_v, rhs) = match (val_u, val_v) {
                    // (x_u=1) => (x_v=1): x_u - x_v <= 0
                    (true, true) => (1.0, -1.0, 0.0),
                    // (x_u=1) => (x_v=0): x_u + x_v <= 1
                    (true, false) => (1.0, 1.0, 1.0),
                    // (x_u=0) => (x_v=1): (1-x_u) - x_v <= 0 <=> -x_u - x_v <= -1
                    (false, true) => (-1.0, -1.0, -1.0),
                    // (x_u=0) => (x_v=0): (1-x_u) - (1-x_v) <= 0 <=> -x_u + x_v <= 0
                    (false, false) => (-1.0, 1.0, 0.0),
                };
                self.cut_accum.set(cu, a_u);
                self.cut_accum.set(cv, a_v);

                if let Ok(cut) = finalize_le_cut(
                    mip,
                    x_lp,
                    &self.cut_accum,
                    None,
                    rhs,
                    CutKind::Conflict,
                    &self.config.hygiene,
                ) {
                    let eff = cut.efficacy(x_lp);
                    candidates.push((eff, cut, 1));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_graph_bound_implications(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        ig: &ImplicationGraph,
        lower: &[f64],
        upper: &[f64],
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        let map = ig.binary_map();
        let n_cols = mip.n_cols();

        for b in 0..ig.n_binaries() {
            let lit0 = Literal::new(b as u32, false);
            let lit1 = Literal::new(b as u32, true);
            let bin_col = map.bin_to_col(b as u32) as usize;
            if bin_col >= n_cols {
                continue;
            }
            let xb = x_lp[bin_col];
            let imps0 = ig.bound_implications(lit0);
            let imps1 = ig.bound_implications(lit1);
            if imps0.is_empty() && imps1.is_empty() {
                continue;
            }

            // Emit from lit0 (x_b == 0 => bound), pairing with lit1 if both exist.
            for &imp0 in imps0 {
                self.stats.graph_bound_implications_checked += 1;
                let c = imp0.col as usize;
                if c >= n_cols || c == bin_col || !imp0.value.is_finite() {
                    continue;
                }
                let paired = imps1
                    .iter()
                    .find(|i1| i1.col == imp0.col && i1.bound_type == imp0.bound_type);
                match imp0.bound_type {
                    BoundType::Upper => {
                        let b1 = paired.map_or(upper[c], |i1| i1.value.min(upper[c]));
                        if b1.is_finite() && (imp0.value < b1 - 1e-9 || paired.is_some()) {
                            let b0 = imp0.value.min(upper[c]);
                            self.try_emit_linear_bound_cut(
                                mip,
                                x_lp,
                                c,
                                bin_col,
                                true,
                                b0,
                                b1 - b0,
                                xb,
                                2,
                                candidates,
                            );
                        }
                    }
                    BoundType::Lower => {
                        let b1 = paired.map_or(lower[c], |i1| i1.value.max(lower[c]));
                        if b1.is_finite() && (imp0.value > b1 + 1e-9 || paired.is_some()) {
                            let b0 = imp0.value.max(lower[c]);
                            self.try_emit_linear_bound_cut(
                                mip,
                                x_lp,
                                c,
                                bin_col,
                                false,
                                b0,
                                b1 - b0,
                                xb,
                                2,
                                candidates,
                            );
                        }
                    }
                }
            }

            // Emit from lit1 (x_b == 1 => bound) when not already paired with lit0.
            for &imp1 in imps1 {
                let already_paired = imps0
                    .iter()
                    .any(|i0| i0.col == imp1.col && i0.bound_type == imp1.bound_type);
                if already_paired {
                    continue;
                }
                self.stats.graph_bound_implications_checked += 1;
                let c = imp1.col as usize;
                if c >= n_cols || c == bin_col || !imp1.value.is_finite() {
                    continue;
                }
                match imp1.bound_type {
                    BoundType::Upper => {
                        let b0 = upper[c];
                        if b0.is_finite() && imp1.value < b0 - 1e-9 {
                            self.try_emit_linear_bound_cut(
                                mip,
                                x_lp,
                                c,
                                bin_col,
                                true,
                                b0,
                                imp1.value - b0,
                                xb,
                                2,
                                candidates,
                            );
                        }
                    }
                    BoundType::Lower => {
                        let b0 = lower[c];
                        if b0.is_finite() && imp1.value > b0 + 1e-9 {
                            self.try_emit_linear_bound_cut(
                                mip,
                                x_lp,
                                c,
                                bin_col,
                                false,
                                b0,
                                imp1.value - b0,
                                xb,
                                2,
                                candidates,
                            );
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn separate_row_implied_bounds(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        lower: &[f64],
        upper: &[f64],
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        let csr_cow: Cow<'_, nm_core::CsrMatrix> = match mip.lp.csr() {
            Some(csr) => Cow::Borrowed(csr),
            None => Cow::Owned(mip.lp.csc.to_csr()),
        };
        let csr = csr_cow.as_ref();

        for r in 0..mip.n_rows() {
            let (cols, vals) = csr.row(r);
            if cols.len() < 2 || (self.config.max_row_nnz > 0 && cols.len() > self.config.max_row_nnz)
            {
                continue;
            }
            let (row_lo, row_hi) = mip.lp.row_bounds(r);

            if row_hi.is_finite() {
                self.extract_row_dir_implied_bounds(
                    mip,
                    x_lp,
                    lower,
                    upper,
                    cols,
                    vals,
                    1.0,
                    row_hi,
                    candidates,
                );
            }
            if row_lo.is_finite() {
                self.extract_row_dir_implied_bounds(
                    mip,
                    x_lp,
                    lower,
                    upper,
                    cols,
                    vals,
                    -1.0,
                    -row_lo,
                    candidates,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_row_dir_implied_bounds(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        lower: &[f64],
        upper: &[f64],
        cols: &[u32],
        vals: &[f64],
        sign: f64,
        rhs: f64,
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        // Compute minimum row activity and count infinite terms + cancellation scale.
        let mut min_act = 0.0_f64;
        let mut abs_sum = 0.0_f64;
        let mut inf_count = 0usize;
        let mut inf_pos = 0usize;

        let mut bin_positions: Vec<(usize, usize, f64)> = Vec::new(); // (pos, col, signed_a)

        for (pos, (&col_u32, &raw_a)) in cols.iter().zip(vals.iter()).enumerate() {
            let j = col_u32 as usize;
            let a = sign * raw_a;
            if a == 0.0 || !a.is_finite() {
                continue;
            }
            let contrib = if a > 0.0 {
                let l = lower[j];
                if l.is_finite() { Some(a * l) } else { None }
            } else {
                let u = upper[j];
                if u.is_finite() { Some(a * u) } else { None }
            };
            match contrib {
                Some(t) => {
                    min_act += t;
                    abs_sum += t.abs();
                }
                None => {
                    inf_count += 1;
                    inf_pos = pos;
                    if inf_count > 1 {
                        return;
                    }
                }
            }

            // Unfixed binary variable (strictly [0, 1]) that is fractional at x_lp.
            if mip.var_types[j].is_integral()
                && lower[j] == 0.0
                && upper[j] == 1.0
                && x_lp[j] > 1e-6
                && x_lp[j] < 1.0 - 1e-6
            {
                bin_positions.push((pos, j, a));
            }
        }

        if bin_positions.is_empty() {
            return;
        }

        let cancel_guard = 1e-12 * (abs_sum + rhs.abs() + 1.0);

        for (pos_j, (&col_u32, &raw_a)) in cols.iter().zip(vals.iter()).enumerate() {
            if inf_count == 1 && pos_j != inf_pos {
                continue;
            }
            let j = col_u32 as usize;
            let a_j = sign * raw_a;
            if a_j.abs() <= 1e-11 || !a_j.is_finite() {
                continue;
            }

            let min_j = if inf_count == 1 && pos_j == inf_pos {
                0.0
            } else if a_j > 0.0 {
                a_j * lower[j]
            } else {
                a_j * upper[j]
            };
            let min_excl_j = min_act - min_j;

            // Global bound on `j` in the direction tightened by this row:
            //   a_j > 0 tightens upper[j]; a_j < 0 tightens lower[j].
            let global_bound = if a_j > 0.0 { upper[j] } else { lower[j] };
            if !global_bound.is_finite() {
                continue;
            }

            for &(pos_k, k, a_k) in &bin_positions {
                if pos_k == pos_j {
                    continue;
                }
                self.stats.row_implied_bounds_checked += 1;

                // Fixing x_k to the tight value adds |a_k| to min_excl_j:
                //   a_k > 0: x_k = 1 increases contribution from 0 to a_k = |a_k|
                //   a_k < 0: x_k = 0 increases contribution from a_k to 0 = |a_k|
                let rem = rhs - min_excl_j - a_k.abs() + cancel_guard;
                if !rem.is_finite() {
                    continue;
                }

                if a_j > 0.0 {
                    let mut v_tight = rem / a_j;
                    if !v_tight.is_finite() {
                        continue;
                    }
                    if mip.var_types[j].is_integral() {
                        // Respect FEAS_TOL (1e-7) before rounding so tiny coefficients never
                        // falsely exclude points feasible within tolerance.
                        let v_safe = (rem + 1e-7) / a_j;
                        if !v_safe.is_finite() {
                            continue;
                        }
                        v_tight = (v_safe + 1e-6).floor();
                    }
                    if v_tight >= global_bound - 1e-7 {
                        continue;
                    }
                    // When a_k > 0: x_k = 1 => x_j <= v_tight; x_k = 0 => x_j <= global_bound
                    //   => x_j <= global_bound + (v_tight - global_bound) * x_k
                    // When a_k < 0: x_k = 0 => x_j <= v_tight; x_k = 1 => x_j <= global_bound
                    //   => x_j <= v_tight + (global_bound - v_tight) * x_k
                    let (b0, slope) = if a_k > 0.0 {
                        (global_bound, v_tight - global_bound)
                    } else {
                        (v_tight, global_bound - v_tight)
                    };
                    self.try_emit_linear_bound_cut(
                        mip,
                        x_lp,
                        j,
                        k,
                        true,
                        b0,
                        slope,
                        x_lp[k],
                        3,
                        candidates,
                    );
                } else {
                    // a_j < 0 => a_j * x_j <= rem => x_j >= rem / a_j (reversing inequality!).
                    let mut v_tight = rem / a_j;
                    if !v_tight.is_finite() {
                        continue;
                    }
                    if mip.var_types[j].is_integral() {
                        // Respect FEAS_TOL (1e-7) before rounding (dividing by negative a_j lowers v_safe).
                        let v_safe = (rem + 1e-7) / a_j;
                        if !v_safe.is_finite() {
                            continue;
                        }
                        v_tight = (v_safe - 1e-6).ceil();
                    }
                    if v_tight <= global_bound + 1e-7 {
                        continue;
                    }
                    // When a_k > 0: x_k = 1 => x_j >= v_tight; x_k = 0 => x_j >= global_bound
                    //   => x_j >= global_bound + (v_tight - global_bound) * x_k
                    // When a_k < 0: x_k = 0 => x_j >= v_tight; x_k = 1 => x_j >= global_bound
                    //   => x_j >= v_tight + (global_bound - v_tight) * x_k
                    let (b0, slope) = if a_k > 0.0 {
                        (global_bound, v_tight - global_bound)
                    } else {
                        (v_tight, global_bound - v_tight)
                    };
                    self.try_emit_linear_bound_cut(
                        mip,
                        x_lp,
                        j,
                        k,
                        false,
                        b0,
                        slope,
                        x_lp[k],
                        3,
                        candidates,
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_emit_linear_bound_cut(
        &mut self,
        mip: &MipProblem,
        x_lp: &[f64],
        var: usize,
        bin_col: usize,
        is_upper: bool,
        base: f64,
        slope: f64,
        xb: f64,
        origin: u8,
        candidates: &mut Vec<(f64, Cut, u8)>,
    ) {
        if !base.is_finite() || !slope.is_finite() || slope.abs() <= 1e-9 {
            return;
        }
        let bound_val = base + slope * xb;
        let raw_viol = if is_upper {
            x_lp[var] - bound_val
        } else {
            bound_val - x_lp[var]
        };
        if raw_viol <= 1e-7 {
            return;
        }

        self.cut_accum.clear();
        let rhs = if is_upper {
            // x_var - slope * x_bin <= base
            self.cut_accum.set(var, 1.0);
            self.cut_accum.set(bin_col, -slope);
            base
        } else {
            // -x_var + slope * x_bin <= -base
            self.cut_accum.set(var, -1.0);
            self.cut_accum.set(bin_col, slope);
            -base
        };

        if let Ok(cut) = finalize_le_cut(
            mip,
            x_lp,
            &self.cut_accum,
            None,
            rhs,
            CutKind::Conflict,
            &self.config.hygiene,
        ) {
            let eff = cut.efficacy(x_lp);
            candidates.push((eff, cut, origin));
        }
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

/// Convenience function to separate implied bound and probing cuts from a `ProbingResult`.
pub fn separate_implied_bound_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    probing: Option<&ProbingResult>,
    config: &ImpliedBoundConfig,
) -> Vec<Cut> {
    let mut gen = ImpliedBoundGenerator::new(*config);
    match probing {
        Some(pr) => gen.generate_from_probing(mip, x_lp, pr),
        None => gen.generate(mip, x_lp, None, None, None, None),
    }
}

/// Convenience function to separate directly from `ImplicationGraph` and `LiftedVarBound`s.
pub fn separate_implication_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    impl_graph: Option<&ImplicationGraph>,
    lifted_bounds: Option<&[LiftedVarBound]>,
    config: &ImpliedBoundConfig,
) -> Vec<Cut> {
    let mut gen = ImpliedBoundGenerator::new(*config);
    gen.generate(mip, x_lp, impl_graph, lifted_bounds, None, None)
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
