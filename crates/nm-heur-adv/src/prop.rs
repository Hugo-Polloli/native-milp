//! Shared structural helpers and unified Clique + Implication + Row-Activity propagator.

use std::collections::VecDeque;

use nm_core::{CsrMatrix, MipProblem, Tolerances};
use nm_heur_fast::{effective_var_bounds, DomainPropagator, PropagationError};
use nm_probing::{BoundType, CliqueConfig, CliqueTable, ImplicationGraph, Literal};

/// Borrowed or lazily materialized CSR view of a `MipProblem`.
pub(crate) enum CsrView<'a> {
    Borrowed(&'a CsrMatrix),
    Owned(CsrMatrix),
}

impl<'a> CsrView<'a> {
    pub fn from_mip(mip: &'a MipProblem) -> Self {
        match mip.lp.csr() {
            Some(csr) => CsrView::Borrowed(csr),
            None => CsrView::Owned(mip.lp.csc.to_csr()),
        }
    }

    #[inline]
    pub fn as_csr(&self) -> &CsrMatrix {
        match self {
            CsrView::Borrowed(r) => r,
            CsrView::Owned(m) => m,
        }
    }
}

/// Borrowed or lazily extracted `(CliqueTable, ImplicationGraph)` bundle.
pub(crate) enum CliqueContext<'a> {
    Borrowed {
        table: &'a CliqueTable,
        impl_graph: &'a ImplicationGraph,
    },
    Owned {
        table: CliqueTable,
        impl_graph: ImplicationGraph,
    },
}

impl<'a> CliqueContext<'a> {
    pub fn from_optional(
        mip: &MipProblem,
        clique_table: Option<&'a CliqueTable>,
        impl_graph: Option<&'a ImplicationGraph>,
        tol: &Tolerances,
    ) -> Self {
        if let (Some(ct), Some(ig)) = (clique_table, impl_graph) {
            return CliqueContext::Borrowed {
                table: ct,
                impl_graph: ig,
            };
        }
        let mut ig = match impl_graph {
            Some(existing) => existing.clone(),
            None => ImplicationGraph::from_mip(mip, tol),
        };
        let table = if let Some(ct) = clique_table {
            ct.clone()
        } else {
            let mut cfg = CliqueConfig::default();
            cfg.tolerances = *tol;
            let (ct, _stats) = CliqueTable::extract_from_mip(mip, &mut ig, &cfg);
            ct
        };
        CliqueContext::Owned {
            table,
            impl_graph: ig,
        }
    }

    #[inline]
    pub fn table(&self) -> &CliqueTable {
        match self {
            CliqueContext::Borrowed { table, .. } => table,
            CliqueContext::Owned { table, .. } => table,
        }
    }

    #[inline]
    pub fn impl_graph(&self) -> &ImplicationGraph {
        match self {
            CliqueContext::Borrowed { impl_graph, .. } => impl_graph,
            CliqueContext::Owned { impl_graph, .. } => impl_graph,
        }
    }
}

/// Classification of a pure binary (after fixed variables) set-partitioning or set-covering row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SetRowKind {
    /// Exact SOS1 / set partitioning: `sum_{l in lits} l == 1`.
    Partitioning,
    /// Set covering: `sum_{l in lits} l >= 1`.
    Covering,
}

/// Detected set-partitioning (`sum l == 1`) or set-covering (`sum l >= 1`) row in literal form.
#[derive(Debug, Clone)]
pub(crate) struct SetRow {
    pub kind: SetRowKind,
    pub lits: Vec<Literal>,
}

/// Extracts exact set-partitioning (`sum l == 1`) and set-covering (`sum l >= 1`) rows from `mip`
/// in the literal space of `table.binary_map()`.
///
/// Handles positive and negative uniform coefficients (complemented binaries), fixed non-binary
/// terms, `RowSense::Eq`, `RowSense::Ge`, `RowSense::Le` (with negative coefficients), and
/// `RowSense::Range` rows safely.
pub(crate) fn extract_set_rows(
    mip: &MipProblem,
    csr: &CsrMatrix,
    table: &CliqueTable,
    tol: &Tolerances,
) -> Vec<SetRow> {
    let map = table.binary_map();
    let n = mip.n_cols();
    let mut eff_lo = Vec::with_capacity(n);
    let mut eff_hi = Vec::with_capacity(n);
    for j in 0..n {
        let (lo, hi) = effective_var_bounds(mip, j, tol);
        eff_lo.push(lo);
        eff_hi.push(hi);
    }

    let mut out = Vec::new();
    let mut raw_terms: Vec<(Literal, f64)> = Vec::new();

    for row in 0..mip.n_rows() {
        let (cols, vals) = csr.row(row);
        if cols.len() < 2 {
            continue;
        }
        let (rlo, rhi) = mip.lp.row_bounds(row);
        if !rlo.is_finite() && !rhi.is_finite() {
            continue;
        }

        raw_terms.clear();
        let mut fixed_sum = 0.0f64;
        let mut ref_abs = 0.0f64;
        let mut uniform_ok = true;

        for (&col_u32, &a) in cols.iter().zip(vals.iter()) {
            if a.abs() <= tol.zero {
                continue;
            }
            let c = col_u32 as usize;
            let lo = eff_lo[c];
            let hi = eff_hi[c];
            if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= tol.feas {
                fixed_sum += a * lo;
                continue;
            }
            let Some(bin_idx) = map.col_to_bin(col_u32) else {
                uniform_ok = false;
                break;
            };
            if lo > tol.int || hi < 1.0 - tol.int {
                uniform_ok = false;
                break;
            }
            let mag = a.abs();
            if ref_abs == 0.0 {
                ref_abs = mag;
            } else if (mag - ref_abs).abs() > 1e-9 * ref_abs.max(1.0) {
                uniform_ok = false;
                break;
            }
            raw_terms.push((Literal::new(bin_idx, a > 0.0), a));
        }

        if !uniform_ok || raw_terms.len() < 2 || ref_abs <= tol.zero {
            continue;
        }

        // Canonicalize with positive sign (+ref_abs):
        // sum_{a>0} x_j - sum_{a<0} x_j = (act - fixed_sum) / ref_abs
        // => sum_{a>0} (x_j=1) + sum_{a<0} (x_j=0) = (act - fixed_sum) / ref_abs + n_neg
        let n_neg_pos = raw_terms.iter().filter(|&&(lit, _)| !lit.val()).count() as f64;
        let lits_pos: Vec<Literal> = raw_terms.iter().map(|&(lit, _)| lit).collect();

        // Check exact partitioning on +ref_abs orientation.
        let is_eq = rlo.is_finite() && rhi.is_finite() && (rhi - rlo).abs() <= tol.feas;
        if is_eq {
            let rhs_pos = (rlo - fixed_sum) / ref_abs + n_neg_pos;
            if (rhs_pos - 1.0).abs() <= 1e-6 {
                out.push(SetRow {
                    kind: SetRowKind::Partitioning,
                    lits: lits_pos,
                });
                continue;
            }
            // Check negated orientation (-ref_abs): sum !l_i == 1 (i.e. sum l_i == k - 1).
            let k = raw_terms.len() as f64;
            if ((k - rhs_pos) - 1.0).abs() <= 1e-6 {
                let lits_neg: Vec<Literal> = raw_terms.iter().map(|&(lit, _)| lit.neg()).collect();
                out.push(SetRow {
                    kind: SetRowKind::Partitioning,
                    lits: lits_neg,
                });
                continue;
            }
        } else {
            // Check set covering from lower bound (`+ref_abs` orientation):
            // sum l_pos >= (rlo - fixed_sum) / ref_abs + n_neg_pos == 1
            if rlo.is_finite() {
                let rhs_lo = (rlo - fixed_sum) / ref_abs + n_neg_pos;
                if (rhs_lo - 1.0).abs() <= 1e-6 {
                    out.push(SetRow {
                        kind: SetRowKind::Covering,
                        lits: lits_pos.clone(),
                    });
                }
            }
            // Check set covering from upper bound (`-ref_abs` orientation):
            // sum !l_pos >= k - ((rhi - fixed_sum) / ref_abs + n_neg_pos) == 1
            if rhi.is_finite() {
                let k = raw_terms.len() as f64;
                let rhs_hi = (rhi - fixed_sum) / ref_abs + n_neg_pos;
                if ((k - rhs_hi) - 1.0).abs() <= 1e-6 {
                    let lits_neg: Vec<Literal> =
                        raw_terms.iter().map(|&(lit, _)| lit.neg()).collect();
                    out.push(SetRow {
                        kind: SetRowKind::Covering,
                        lits: lits_neg,
                    });
                }
            }
        }
    }

    out
}

/// Evaluates a binary literal's LP value `x_lp(lit) in [0, 1]`.
#[inline]
pub(crate) fn literal_lp_val(table: &CliqueTable, x_lp: &[f64], lit: Literal) -> f64 {
    let (col, val) = table.binary_map().lit_to_col_val(lit);
    let x = x_lp[col as usize].clamp(0.0, 1.0);
    if val {
        x
    } else {
        1.0 - x
    }
}

/// Returns whether a binary literal is currently fixed to `true`, fixed to `false`, or unfixed
/// in `prop`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LitState {
    Unfixed,
    True,
    False,
}

#[inline]
pub(crate) fn literal_state(
    table: &CliqueTable,
    prop: &DomainPropagator,
    lit: Literal,
    tol: &Tolerances,
) -> LitState {
    let (col, val) = table.binary_map().lit_to_col_val(lit);
    let c = col as usize;
    let lo = prop.lower[c];
    let hi = prop.upper[c];
    if hi - lo <= tol.int {
        let is_one = lo >= 0.5;
        if is_one == val {
            LitState::True
        } else {
            LitState::False
        }
    } else {
        LitState::Unfixed
    }
}

/// Checkpoint token for [`CliquePropagator`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CliquePropCheckpoint {
    pub dom_cp: usize,
    pub lit_cp: usize,
}

/// Unified propagator combining `nm_heur_fast::DomainPropagator` (row-activity bounds),
/// `nm_probing::CliqueTable` (instant O(deg) clique conflict forcing), and
/// `nm_probing::ImplicationGraph` (binary + variable-bound implications) with exact rollback.
pub(crate) struct CliquePropagator<'a> {
    pub dom: DomainPropagator,
    table: &'a CliqueTable,
    impl_graph: &'a ImplicationGraph,
    /// 0 = unfixed, 1 = fixed to 0, 2 = fixed to 1 (indexed by compact `bin_idx`).
    bin_state: Vec<u8>,
    /// Rollback trail of compact `bin_idx` entries whose `bin_state` moved from 0 to 1/2.
    bin_trail: Vec<u32>,
    lit_queue: VecDeque<Literal>,
    tol: Tolerances,
    pub clique_props: u64,
}

impl<'a> CliquePropagator<'a> {
    pub fn new(
        mip: &MipProblem,
        table: &'a CliqueTable,
        impl_graph: &'a ImplicationGraph,
        tol: Tolerances,
    ) -> Result<Self, PropagationError> {
        let dom = DomainPropagator::new(mip, tol)?;
        let n_bin = table.n_binaries();
        let mut bin_state = vec![0u8; n_bin];
        let mut lit_queue = VecDeque::new();

        // Seed any already-fixed binaries and globally forced literals from impl_graph.
        for b in 0..n_bin {
            let col = table.binary_map().bin_to_col(b as u32) as usize;
            if dom.upper[col] - dom.lower[col] <= tol.int {
                let is_one = dom.lower[col] >= 0.5;
                bin_state[b] = if is_one { 2 } else { 1 };
                lit_queue.push_back(Literal::new(b as u32, is_one));
            }
        }
        for lit in impl_graph.forced_literals() {
            let b = lit.bin_var() as usize;
            if b < n_bin {
                let want = if lit.val() { 2u8 } else { 1u8 };
                if bin_state[b] != 0 && bin_state[b] != want {
                    let col = table.binary_map().bin_to_col(lit.bin_var()) as usize;
                    return Err(PropagationError::EmptyDomain { col });
                }
                if bin_state[b] == 0 {
                    bin_state[b] = want;
                    lit_queue.push_back(lit);
                }
            }
        }

        Ok(Self {
            dom,
            table,
            impl_graph,
            bin_state,
            bin_trail: Vec::new(),
            lit_queue,
            tol,
            clique_props: 0,
        })
    }

    #[inline]
    pub fn checkpoint(&self) -> CliquePropCheckpoint {
        CliquePropCheckpoint {
            dom_cp: self.dom.checkpoint(),
            lit_cp: self.bin_trail.len(),
        }
    }

    pub fn rollback(&mut self, mip: &MipProblem, csr: &CsrMatrix, cp: CliquePropCheckpoint) {
        self.dom.rollback(mip, csr, cp.dom_cp);
        while self.bin_trail.len() > cp.lit_cp {
            let b = self.bin_trail.pop().expect("trail len > cp") as usize;
            self.bin_state[b] = 0;
        }
        self.lit_queue.clear();
    }

    /// Fixes a binary literal `lit` to true and queues it for clique/implication propagation.
    pub fn fix_literal(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        lit: Literal,
    ) -> Result<(), PropagationError> {
        let b = lit.bin_var() as usize;
        let col = self.table.binary_map().bin_to_col(lit.bin_var()) as usize;
        let want_state = if lit.val() { 2u8 } else { 1u8 };
        let cur = self.bin_state[b];
        if cur != 0 {
            if cur != want_state {
                return Err(PropagationError::EmptyDomain { col });
            }
            return Ok(());
        }
        self.dom.fix_var(mip, csr, col, lit.val_f64())?;
        self.bin_state[b] = want_state;
        self.bin_trail.push(lit.bin_var());
        self.lit_queue.push_back(lit);
        Ok(())
    }

    /// Fixes an arbitrary variable (binary, integer, or continuous) to `val`.
    pub fn fix_col(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        col: usize,
        val: f64,
    ) -> Result<(), PropagationError> {
        if let Some(b) = self.table.binary_map().col_to_bin(col as u32) {
            let lit = Literal::new(b, val >= 0.5);
            self.fix_literal(mip, csr, lit)
        } else {
            self.dom.fix_var(mip, csr, col, val)
        }
    }

    /// Runs interleaved clique + implication + row-activity propagation until fixpoint or conflict.
    pub fn propagate_all(
        &mut self,
        mip: &MipProblem,
        csr: &CsrMatrix,
        max_row_pops: usize,
    ) -> Result<usize, PropagationError> {
        let mut total = 0usize;
        let mut remaining_pops = max_row_pops;
        let n_bin = self.table.n_binaries();
        let n_lits = self.impl_graph.n_literals();

        loop {
            // 1. Drain binary literal queue through cliques, implications, and bound implications.
            while let Some(lit) = self.lit_queue.pop_front() {
                // Ensure the underlying domain reflects this literal (e.g., for forced seed literals).
                let (col_u32, val) = self.table.binary_map().lit_to_col_val(lit);
                let col = col_u32 as usize;
                let v_f = if val { 1.0 } else { 0.0 };
                if (self.dom.lower[col] - v_f).abs() > self.tol.int
                    || (self.dom.upper[col] - v_f).abs() > self.tol.int
                {
                    self.dom.fix_var(mip, csr, col, v_f)?;
                }

                // Clique conflicts: every other literal in every clique containing `lit` is false.
                if lit.index() < self.table.n_literals() {
                    let cids = self.table.cliques_of(lit);
                    for &cid in cids {
                        let clique = self.table.clique(cid as usize);
                        for &other in clique {
                            if other == lit {
                                continue;
                            }
                            let forced = other.neg();
                            let ob = forced.bin_var() as usize;
                            let want = if forced.val() { 2u8 } else { 1u8 };
                            if self.bin_state[ob] == 0 {
                                self.fix_literal(mip, csr, forced)?;
                                self.clique_props += 1;
                                total += 1;
                            } else if self.bin_state[ob] != want {
                                let ocol =
                                    self.table.binary_map().bin_to_col(forced.bin_var()) as usize;
                                return Err(PropagationError::EmptyDomain { col: ocol });
                            }
                        }
                    }
                }

                // Direct binary implications + bound implications from impl_graph.
                if lit.index() < n_lits {
                    for &imp in self.impl_graph.implied_by(lit) {
                        let ib = imp.bin_var() as usize;
                        if ib >= n_bin {
                            continue;
                        }
                        let want = if imp.val() { 2u8 } else { 1u8 };
                        if self.bin_state[ib] == 0 {
                            self.fix_literal(mip, csr, imp)?;
                            self.clique_props += 1;
                            total += 1;
                        } else if self.bin_state[ib] != want {
                            let icol = self.table.binary_map().bin_to_col(imp.bin_var()) as usize;
                            return Err(PropagationError::EmptyDomain { col: icol });
                        }
                    }

                    for &bimp in self.impl_graph.bound_implications(lit) {
                        let c = bimp.col as usize;
                        let changed = match bimp.bound_type {
                            BoundType::Lower => {
                                self.dom.tighten_lower(mip, csr, c, bimp.value)?
                            }
                            BoundType::Upper => {
                                self.dom.tighten_upper(mip, csr, c, bimp.value)?
                            }
                        };
                        if changed {
                            self.clique_props += 1;
                            total += 1;
                        }
                    }
                }
            }

            // 2. Run row-activity propagation.
            let step_budget = remaining_pops.min(max_row_pops);
            if step_budget == 0 {
                break;
            }
            let row_tightened = self.dom.propagate(mip, csr, step_budget)?;
            remaining_pops = remaining_pops.saturating_sub(row_tightened.max(1));
            total += row_tightened;

            if row_tightened == 0 {
                break;
            }

            // 3. Harvest any binary variables newly fixed by row-activity propagation.
            let mut newly_queued = false;
            for b in 0..n_bin {
                if self.bin_state[b] != 0 {
                    continue;
                }
                let col = self.table.binary_map().bin_to_col(b as u32) as usize;
                if self.dom.upper[col] - self.dom.lower[col] <= self.tol.int {
                    let is_one = self.dom.lower[col] >= 0.5;
                    self.bin_state[b] = if is_one { 2 } else { 1 };
                    self.bin_trail.push(b as u32);
                    self.lit_queue.push_back(Literal::new(b as u32, is_one));
                    newly_queued = true;
                }
            }

            if !newly_queued {
                break;
            }
        }

        Ok(total)
    }

    #[inline]
    pub fn total_propagations(&self) -> u64 {
        self.dom.prop_count + self.clique_props
    }
}

/// Fast O(nnz) compatibility check before calling the LP oracle:
/// verifies that for every row `i`, the min/max row activity under `(lower, upper)` does not
/// violate `(row_lo, row_hi)`.
///
/// Used as a cheap microsecond pre-filter before continuous LP polish.
pub(crate) fn bounds_row_compatible(
    mip: &MipProblem,
    lower: &[f64],
    upper: &[f64],
    tol: &Tolerances,
) -> bool {
    let m = mip.n_rows();
    let n = mip.n_cols();
    if lower.len() != n || upper.len() != n {
        return false;
    }

    let mut min_act = vec![0.0f64; m];
    let mut max_act = vec![0.0f64; m];
    let mut min_inf = vec![false; m];
    let mut max_inf = vec![false; m];

    for j in 0..n {
        let lo = lower[j];
        let hi = upper[j];
        if lo.is_nan()
            || hi.is_nan()
            || lo == f64::INFINITY
            || hi == f64::NEG_INFINITY
            || lo > hi + tol.feas
        {
            return false;
        }
        let (rows, vals) = mip.lp.csc.col(j);
        for (&r, &a) in rows.iter().zip(vals.iter()) {
            if a == 0.0 {
                continue;
            }
            let ri = r as usize;
            if a > 0.0 {
                if lo.is_finite() {
                    min_act[ri] += a * lo;
                } else {
                    min_inf[ri] = true;
                }
                if hi.is_finite() {
                    max_act[ri] += a * hi;
                } else {
                    max_inf[ri] = true;
                }
            } else {
                if hi.is_finite() {
                    min_act[ri] += a * hi;
                } else {
                    min_inf[ri] = true;
                }
                if lo.is_finite() {
                    max_act[ri] += a * lo;
                } else {
                    max_inf[ri] = true;
                }
            }
        }
    }

    // Use a slightly relaxed tolerance (10 * tol.feas) so catastrophic cancellation in
    // unpropagated sum never falsely rejects a valid continuous LP.
    let slack = (tol.feas * 10.0).max(1e-6);
    for i in 0..m {
        let (rlo, rhi) = mip.lp.row_bounds(i);
        if !min_inf[i] && rhi.is_finite() && min_act[i] > rhi + slack * (1.0 + rhi.abs()) {
            return false;
        }
        if !max_inf[i] && rlo.is_finite() && max_act[i] < rlo - slack * (1.0 + rlo.abs()) {
            return false;
        }
    }
    true
}
