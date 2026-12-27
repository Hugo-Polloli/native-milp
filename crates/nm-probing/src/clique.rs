//! Compact CSR Clique Table, row-based clique extraction (set-packing, set-partitioning,
//! complemented binaries, and general knapsack rows), and greedy maximal clique lifting.
//!
//! Designed to be shared directly with Pod C (clique cuts) and Pod E (conflict analysis
//! and branch-and-cut domain propagation).

use nm_core::{Cut, CutKind, MipProblem, RowSense, Tolerances};

use crate::implication::{BinaryMap, ImplicationGraph, Literal};

/// Configuration for clique extraction and extension.
#[derive(Debug, Clone)]
pub struct CliqueConfig {
    /// Maximum number of tail cliques extracted from a single knapsack row.
    pub max_tail_cliques_per_row: usize,
    /// Maximum clique size to also expand as pairwise edges into `ImplicationGraph`.
    pub max_clique_to_impl_size: usize,
    /// Maximum number of cliques to lift during `extend_cliques`.
    pub max_lifted_cliques: usize,
    /// Maximum number of uncovered pairwise conflict seeds to lift into cliques.
    pub max_pairwise_seeds: usize,
    /// Numerical tolerances.
    pub tolerances: Tolerances,
}

impl Default for CliqueConfig {
    fn default() -> Self {
        Self {
            max_tail_cliques_per_row: 64,
            max_clique_to_impl_size: 16,
            max_lifted_cliques: 10_000,
            max_pairwise_seeds: 20_000,
            tolerances: Tolerances::default(),
        }
    }
}

/// Statistics produced during clique extraction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliqueExtractStats {
    pub infeasible: bool,
    pub rows_scanned: usize,
    pub cliques_extracted: usize,
    pub forced_literals: usize,
    pub pairwise_conflicts_added: usize,
}

/// Compact CSR Clique Table with inverted literal-to-cliques CSR index.
///
/// Each stored clique `C = [l_0, l_1, ..., l_{k-1}]` (`k >= 2`, strictly sorted by `Literal`,
/// with mutually distinct binary variables) represents the linear inequality:
/// `sum_{l in C} l <= 1` (at most one literal in `C` can be true).
#[derive(Debug, Clone)]
pub struct CliqueTable {
    map: BinaryMap,
    /// CSR offsets into `clique_lits`: clique `c` spans `clique_ptr[c]..clique_ptr[c + 1]`.
    clique_ptr: Vec<usize>,
    /// Contiguous sorted literals for all cliques.
    clique_lits: Vec<Literal>,
    /// Inverted CSR offsets into `lit_cliques`: literal `l` appears in cliques
    /// `lit_clique_ptr[l]..lit_clique_ptr[l + 1]`.
    lit_clique_ptr: Vec<usize>,
    /// Contiguous clique IDs per literal (sorted ascending).
    lit_cliques: Vec<u32>,
    /// Whether the inverted index is up to date with `clique_ptr`/`clique_lits`.
    index_dirty: bool,
}

impl CliqueTable {
    /// Creates an empty `CliqueTable` over `map`.
    pub fn new(map: BinaryMap) -> Self {
        let n_lits = map.n_literals();
        Self {
            map,
            clique_ptr: vec![0],
            clique_lits: Vec::new(),
            lit_clique_ptr: vec![0; n_lits + 1],
            lit_cliques: Vec::new(),
            index_dirty: false,
        }
    }

    #[inline]
    pub fn binary_map(&self) -> &BinaryMap {
        &self.map
    }

    #[inline]
    pub fn n_binaries(&self) -> usize {
        self.map.n_binaries()
    }

    #[inline]
    pub fn n_literals(&self) -> usize {
        self.map.n_literals()
    }

    /// Number of cliques stored in the table.
    #[inline]
    pub fn n_cliques(&self) -> usize {
        self.clique_ptr.len() - 1
    }

    /// Total number of literal entries across all cliques.
    #[inline]
    pub fn total_entries(&self) -> usize {
        self.clique_lits.len()
    }

    /// Returns the sorted literal slice of clique `clique_id`.
    #[inline]
    pub fn clique(&self, clique_id: usize) -> &[Literal] {
        let start = self.clique_ptr[clique_id];
        let end = self.clique_ptr[clique_id + 1];
        &self.clique_lits[start..end]
    }

    /// Iterates over all cliques as `&[Literal]` slices.
    pub fn iter_cliques(&self) -> impl Iterator<Item = &[Literal]> {
        (0..self.n_cliques()).map(move |c| self.clique(c))
    }

    /// Returns the slice of clique IDs containing literal `lit`.
    /// Requires `rebuild_index()` to have been called after adding cliques.
    #[inline]
    pub fn cliques_of(&self, lit: Literal) -> &[u32] {
        debug_assert!(
            !self.index_dirty,
            "CliqueTable::rebuild_index must be called after adding cliques"
        );
        let i = lit.index();
        &self.lit_cliques[self.lit_clique_ptr[i]..self.lit_clique_ptr[i + 1]]
    }

    /// Adds a clique (automatically sorts, deduplicates, checks distinct binary variables).
    ///
    /// Returns `Some(clique_id)` if the clique has size >= 2 and all literals belong to distinct
    /// binary variables, or `None` if degenerate/ignored.
    /// Call `rebuild_index()` once after batch insertions.
    pub fn add_clique(&mut self, mut lits: Vec<Literal>) -> Option<u32> {
        if lits.len() < 2 {
            return None;
        }
        lits.sort_unstable();
        lits.dedup();
        if lits.len() < 2 {
            return None;
        }
        // Reject cliques containing both x=0 and x=1 for the same binary variable.
        for w in lits.windows(2) {
            if w[0].bin_var() == w[1].bin_var() {
                return None;
            }
        }
        let id = self.n_cliques() as u32;
        self.clique_lits.extend_from_slice(&lits);
        self.clique_ptr.push(self.clique_lits.len());
        self.index_dirty = true;
        Some(id)
    }

    /// Rebuilds the compact CSR inverted index `lit -> clique_ids` in `O(total_entries + n_lits)`.
    pub fn rebuild_index(&mut self) {
        let n_lits = self.n_literals();
        let n_cliques = self.n_cliques();
        let mut counts = vec![0usize; n_lits];
        for &lit in &self.clique_lits {
            counts[lit.index()] += 1;
        }
        self.lit_clique_ptr.clear();
        self.lit_clique_ptr.reserve(n_lits + 1);
        let mut total = 0usize;
        self.lit_clique_ptr.push(0);
        for &c in &counts {
            total += c;
            self.lit_clique_ptr.push(total);
        }
        let mut next = self.lit_clique_ptr[..n_lits].to_vec();
        self.lit_cliques.resize(total, 0);
        for c_id in 0..n_cliques {
            let start = self.clique_ptr[c_id];
            let end = self.clique_ptr[c_id + 1];
            let cid_u32 = c_id as u32;
            for &lit in &self.clique_lits[start..end] {
                let idx = lit.index();
                let pos = next[idx];
                self.lit_cliques[pos] = cid_u32;
                next[idx] = pos + 1;
            }
        }
        self.index_dirty = false;
    }

    /// Returns true if literals `u` and `v` belong to a common clique (hence cannot both be true).
    /// Requires `rebuild_index()` to be up to date.
    pub fn share_clique(&self, u: Literal, v: Literal) -> bool {
        if u == v || u.bin_var() == v.bin_var() {
            return false;
        }
        let cu = self.cliques_of(u);
        let cv = self.cliques_of(v);
        if cu.is_empty() || cv.is_empty() {
            return false;
        }
        // Sorted merge intersection in O(|cu| + |cv|).
        let (mut i, mut j) = (0, 0);
        while i < cu.len() && j < cv.len() {
            if cu[i] == cv[j] {
                return true;
            } else if cu[i] < cv[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }

    /// Returns true if `u` and `v` conflict in either `self` or `impl_graph`.
    #[inline]
    pub fn are_conflicting(&self, u: Literal, v: Literal, impl_graph: &ImplicationGraph) -> bool {
        if u.bin_var() == v.bin_var() {
            return false;
        }
        impl_graph.has_conflict(u, v) || self.share_clique(u, v)
    }

    /// Converts an arbitrary valid clique of literals into a canonical `nm_core::Cut` (`CutKind::Clique`)
    /// in original problem column coordinates:
    /// `sum_{pos} x_j - sum_{neg} x_j <= 1 - n_neg`.
    pub fn literals_to_cut(&self, lits: &[Literal]) -> Cut {
        let mut indices = Vec::with_capacity(lits.len());
        let mut coeffs = Vec::with_capacity(lits.len());
        let mut rhs = 1.0_f64;
        for &lit in lits {
            let (col, val) = self.map.lit_to_col_val(lit);
            indices.push(col);
            if val {
                coeffs.push(1.0);
            } else {
                coeffs.push(-1.0);
                rhs -= 1.0;
            }
        }
        let mut cut = Cut::new(indices, coeffs, rhs, RowSense::Le, CutKind::Clique);
        cut.canonicalize(1e-12);
        cut
    }

    /// Converts stored clique `clique_id` into a canonical `nm_core::Cut` (`CutKind::Clique`).
    pub fn clique_to_cut(&self, clique_id: usize) -> Cut {
        self.literals_to_cut(self.clique(clique_id))
    }

    /// Extracts binary cliques and forced literals from all rows of `mip`:
    /// - Set-packing / set-partitioning rows (`sum x_i <= 1` / `== 1`, including complemented `1 - x_i`)
    /// - Set-covering rows of size 2 (`x_i + x_j >= 1` -> `{(x_i=0), (x_j=0)}`)
    /// - General knapsack rows (both `<=` and `>=` sides, including `Range` and `Eq` rows) where
    ///   the two smallest binary weights exceed the residual capacity after accounting for minimum
    ///   contributions of any non-binary or fixed variables.
    ///
    /// Small cliques (`size <= config.max_clique_to_impl_size`) are also inserted as pairwise
    /// conflicts into `impl_graph`.
    pub fn extract_from_mip(
        mip: &MipProblem,
        impl_graph: &mut ImplicationGraph,
        config: &CliqueConfig,
    ) -> (Self, CliqueExtractStats) {
        let mut table = Self::new(impl_graph.binary_map().clone());
        let stats = table.extract_from_mip_into(mip, &mip.lp.lower, &mip.lp.upper, impl_graph, config);
        (table, stats)
    }

    /// Extracts cliques using explicit working bounds `lb`/`ub` into `self` and `impl_graph`.
    pub fn extract_from_mip_into(
        &mut self,
        mip: &MipProblem,
        lb: &[f64],
        ub: &[f64],
        impl_graph: &mut ImplicationGraph,
        config: &CliqueConfig,
    ) -> CliqueExtractStats {
        let mut stats = CliqueExtractStats::default();
        let csr_owned;
        let csr = match mip.lp.csr() {
            Some(c) => c,
            None => {
                csr_owned = mip.lp.csc.to_csr();
                &csr_owned
            }
        };

        let tol = &config.tolerances;
        let mut terms: Vec<(f64, Literal)> = Vec::new();

        for row in 0..mip.n_rows() {
            let (cols, vals) = csr.row(row);
            if cols.is_empty() {
                continue;
            }
            stats.rows_scanned += 1;
            let (row_lo, row_hi) = mip.lp.row_bounds(row);

            if row_hi.is_finite() {
                self.extract_from_le_row(
                    cols,
                    vals,
                    1.0,
                    row_hi,
                    lb,
                    ub,
                    tol,
                    config,
                    &mut terms,
                    impl_graph,
                    &mut stats,
                );
                if stats.infeasible {
                    self.rebuild_index();
                    return stats;
                }
            }

            if row_lo.is_finite() {
                self.extract_from_le_row(
                    cols,
                    vals,
                    -1.0,
                    -row_lo,
                    lb,
                    ub,
                    tol,
                    config,
                    &mut terms,
                    impl_graph,
                    &mut stats,
                );
                if stats.infeasible {
                    self.rebuild_index();
                    return stats;
                }
            }
        }

        self.deduplicate_and_remove_subsumed();
        self.rebuild_index();
        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn extract_from_le_row(
        &mut self,
        cols: &[u32],
        vals: &[f64],
        sign: f64,
        rhs: f64,
        lb: &[f64],
        ub: &[f64],
        tol: &Tolerances,
        config: &CliqueConfig,
        terms: &mut Vec<(f64, Literal)>,
        impl_graph: &mut ImplicationGraph,
        stats: &mut CliqueExtractStats,
    ) {
        terms.clear();
        let mut min_rest = 0.0_f64;
        let mut cap = rhs;
        let mut max_abs_term = rhs.abs();

        for (&col_u32, &raw_a) in cols.iter().zip(vals.iter()) {
            let a = sign * raw_a;
            if a.abs() <= tol.zero {
                continue;
            }
            let c = col_u32 as usize;
            let l = lb[c];
            let u = ub[c];
            let is_unfixed_bin = self.map.col_to_bin(col_u32).is_some()
                && l <= tol.int
                && u >= 1.0 - tol.int;

            if is_unfixed_bin {
                let b = self.map.col_to_bin(col_u32).unwrap();
                if a > 0.0 {
                    terms.push((a, Literal::new(b, true)));
                    max_abs_term = max_abs_term.max(a);
                } else {
                    // a * x = a * (1 - (1 - x)) = a + (-a) * (x == 0)
                    let w = -a;
                    cap -= a; // adds |a|
                    terms.push((w, Literal::new(b, false)));
                    max_abs_term = max_abs_term.max(w);
                }
            } else {
                // Non-binary or already fixed variable: compute minimum possible contribution.
                let contrib = if a > 0.0 {
                    if !l.is_finite() {
                        return; // Unbounded below -> cannot derive clique.
                    }
                    a * l
                } else {
                    if !u.is_finite() {
                        return; // Unbounded above -> cannot derive clique.
                    }
                    a * u
                };
                min_rest += contrib;
                max_abs_term = max_abs_term.max(contrib.abs());
            }
        }

        cap -= min_rest;
        if !cap.is_finite() {
            return;
        }

        // Conservative numerical margin so rounding errors NEVER create an invalid clique.
        let margin = (tol.feas * 10.0) * (1.0 + cap.abs()) + 1e-10 * max_abs_term;

        if cap < -margin {
            stats.infeasible = true;
            impl_graph.mark_infeasible();
            return;
        }

        if terms.is_empty() {
            return;
        }

        // Sort descending by weight, deterministic tie-break by literal index.
        terms.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        });

        // Any single literal with weight > cap + margin is individually infeasible -> forced false.
        let mut start = 0;
        while start < terms.len() && terms[start].0 > cap + margin {
            let forced_lit = terms[start].1.neg();
            if !impl_graph.is_forced(forced_lit) {
                impl_graph.mark_forced(forced_lit);
                stats.forced_literals += 1;
            }
            if impl_graph.is_infeasible() {
                stats.infeasible = true;
                return;
            }
            start += 1;
        }

        let rem = &terms[start..];
        if rem.len() < 2 {
            return;
        }

        // Check if even the two heaviest literals conflict.
        if rem[0].0 + rem[1].0 <= cap + margin {
            return;
        }

        // Find largest p >= 1 such that rem[p-1].0 + rem[p].0 > cap + margin.
        // Because weights are sorted descending, rem[0..=p] is a valid clique!
        let mut p = 1;
        while p + 1 < rem.len() && rem[p].0 + rem[p + 1].0 > cap + margin {
            p += 1;
        }

        let main_clique: Vec<Literal> = rem[..=p].iter().map(|&(_, lit)| lit).collect();
        self.record_extracted_clique(main_clique, impl_graph, config, stats);

        // Tail literals q > p: each q with rem[0].0 + rem[q].0 > cap + margin forms a valid
        // clique {rem[0..=t], rem[q]} where t < p is the largest index with rem[t].0 + rem[q].0 > cap + margin.
        let mut tail_added = 0;
        for q in (p + 1)..rem.len() {
            if tail_added >= config.max_tail_cliques_per_row {
                break;
            }
            let wq = rem[q].0;
            if rem[0].0 + wq <= cap + margin {
                break; // Since rem[q..] is non-increasing, no further tail literal can conflict with rem[0].
            }
            // Binary search or linear scan backwards for largest t < p with rem[t].0 + wq > cap + margin.
            let mut t = 0;
            while t + 1 < p && rem[t + 1].0 + wq > cap + margin {
                t += 1;
            }
            let mut tail_clique = Vec::with_capacity(t + 2);
            for &(_, lit) in &rem[..=t] {
                tail_clique.push(lit);
            }
            tail_clique.push(rem[q].1);
            self.record_extracted_clique(tail_clique, impl_graph, config, stats);
            tail_added += 1;
        }
    }

    fn record_extracted_clique(
        &mut self,
        clique: Vec<Literal>,
        impl_graph: &mut ImplicationGraph,
        config: &CliqueConfig,
        stats: &mut CliqueExtractStats,
    ) {
        let len = clique.len();
        if len < 2 {
            return;
        }
        if len <= config.max_clique_to_impl_size {
            for i in 0..len {
                for j in (i + 1)..len {
                    if impl_graph.add_conflict(clique[i], clique[j]) {
                        stats.pairwise_conflicts_added += 1;
                    }
                }
            }
        }
        if self.add_clique(clique).is_some() {
            stats.cliques_extracted += 1;
        }
    }

    /// Greedily lifts a seed clique to a maximal clique using all conflicts in `self` and `impl_graph`.
    ///
    /// Optional `weights` (length `n_literals`, e.g. LP relaxation values `x_j` or `1 - x_j`)
    /// prioritize higher-weight candidates during greedy lifting (ideal for Pod C clique cut separation!).
    pub fn extend_clique_with_weights(
        &self,
        seed: &[Literal],
        impl_graph: &ImplicationGraph,
        weights: Option<&[f64]>,
    ) -> Vec<Literal> {
        let mut clique = seed.to_vec();
        clique.sort_unstable();
        clique.dedup();
        if clique.is_empty() {
            return clique;
        }

        // Collect all conflict neighbors of the pivot literal (the member with smallest
        // estimated neighbor count).
        let pivot = *clique
            .iter()
            .min_by_key(|&&l| self.estimated_conflict_degree(l, impl_graph))
            .unwrap();

        let mut candidates = self.conflict_neighbors(pivot, impl_graph);
        // Sort candidates: by descending weight if provided, else descending conflict degree.
        if let Some(w) = weights {
            candidates.sort_unstable_by(|&a, &b| {
                w[b.index()]
                    .total_cmp(&w[a.index()])
                    .then_with(|| a.cmp(&b))
            });
        } else {
            candidates.sort_unstable_by(|&a, &b| {
                self.estimated_conflict_degree(b, impl_graph)
                    .cmp(&self.estimated_conflict_degree(a, impl_graph))
                    .then_with(|| a.cmp(&b))
            });
        }

        for cand in candidates {
            let cv = cand.bin_var();
            if clique.iter().any(|l| l.bin_var() == cv) {
                continue;
            }
            if clique
                .iter()
                .all(|&member| self.are_conflicting(cand, member, impl_graph))
            {
                clique.push(cand);
            }
        }

        clique.sort_unstable();
        clique
    }

    /// Greedy maximal clique lifting across the entire `CliqueTable` and `ImplicationGraph`:
    /// 1. Lifts existing cliques into larger maximal cliques by merging overlapping conflicts.
    /// 2. Lifts uncovered pairwise conflicts from `impl_graph` into maximal cliques.
    /// 3. Removes duplicates and strictly subsumed cliques, then rebuilds the CSR inverted index.
    ///
    /// Returns the number of cliques after extension and deduplication.
    pub fn extend_cliques(
        &mut self,
        impl_graph: &ImplicationGraph,
        config: &CliqueConfig,
    ) -> usize {
        if self.index_dirty {
            self.rebuild_index();
        }
        let n_lits = self.n_literals();
        if n_lits == 0 {
            return 0;
        }

        let mut lifted: Vec<Vec<Literal>> = Vec::with_capacity(self.n_cliques());

        // Step 1: Lift existing cliques.
        let existing_count = self.n_cliques().min(config.max_lifted_cliques);
        for c_id in 0..existing_count {
            let seed = self.clique(c_id);
            let ext = self.extend_clique_with_weights(seed, impl_graph, None);
            if ext.len() >= 2 {
                lifted.push(ext);
            }
        }
        // Keep any remaining unlifted cliques beyond the cap.
        for c_id in existing_count..self.n_cliques() {
            lifted.push(self.clique(c_id).to_vec());
        }

        // Step 2: Lift pairwise conflicts from `impl_graph` not yet covered by a clique of size >= 3.
        let mut seeds_tried = 0usize;
        for u_idx in 0..n_lits {
            if seeds_tried >= config.max_pairwise_seeds {
                break;
            }
            let u = Literal::from_raw(u_idx as u32);
            for &implied in impl_graph.implied_by(u) {
                if seeds_tried >= config.max_pairwise_seeds {
                    break;
                }
                let v = implied.neg(); // u => !v means conflict {u, v}
                if u.0 >= v.0 || u.bin_var() == v.bin_var() {
                    continue;
                }
                // Check if already covered by an existing clique of size >= 3.
                if self.share_clique_min_size(u, v, 3) {
                    continue;
                }
                seeds_tried += 1;
                let ext = self.extend_clique_with_weights(&[u, v], impl_graph, None);
                if ext.len() >= 2 {
                    lifted.push(ext);
                }
            }
        }

        // Replace table contents with lifted cliques, remove duplicates and subsumed cliques.
        self.clique_ptr.clear();
        self.clique_ptr.push(0);
        self.clique_lits.clear();
        for cl in lifted {
            self.add_clique(cl);
        }
        self.deduplicate_and_remove_subsumed();
        self.rebuild_index();
        self.n_cliques()
    }

    /// Removes exact duplicate cliques and cliques strictly contained in a larger clique.
    pub fn deduplicate_and_remove_subsumed(&mut self) {
        let n = self.n_cliques();
        if n <= 1 {
            return;
        }
        // Collect cliques, sort by descending length then lexicographically.
        let mut cliques: Vec<Vec<Literal>> = (0..n).map(|c| self.clique(c).to_vec()).collect();
        cliques.sort_unstable_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
        cliques.dedup();

        // Keep only non-subsumed cliques using an incremental literal -> kept-clique index.
        let mut kept: Vec<Vec<Literal>> = Vec::with_capacity(cliques.len());
        let mut lit_to_kept: Vec<Vec<usize>> = vec![Vec::new(); self.n_literals()];

        for cl in cliques {
            // Check if any already-kept (hence >= length) clique contains all literals of `cl`.
            // Pivot on the literal in `cl` with the fewest kept cliques.
            let pivot = *cl
                .iter()
                .min_by_key(|&&l| lit_to_kept[l.index()].len())
                .unwrap();
            let mut subsumed = false;
            for &k_id in &lit_to_kept[pivot.index()] {
                if is_sorted_subset(&cl, &kept[k_id]) {
                    subsumed = true;
                    break;
                }
            }
            if !subsumed {
                let id = kept.len();
                for &l in &cl {
                    lit_to_kept[l.index()].push(id);
                }
                kept.push(cl);
            }
        }

        self.clique_ptr.clear();
        self.clique_ptr.push(0);
        self.clique_lits.clear();
        for cl in kept {
            self.clique_lits.extend_from_slice(&cl);
            self.clique_ptr.push(self.clique_lits.len());
        }
        self.index_dirty = true;
    }

    fn estimated_conflict_degree(&self, lit: Literal, impl_graph: &ImplicationGraph) -> usize {
        let mut deg = impl_graph.implied_by(lit).len();
        for &cid in self.cliques_of(lit) {
            deg += self.clique(cid as usize).len().saturating_sub(1);
        }
        deg
    }

    fn conflict_neighbors(&self, lit: Literal, impl_graph: &ImplicationGraph) -> Vec<Literal> {
        let mut out = Vec::new();
        for &imp in impl_graph.implied_by(lit) {
            let v = imp.neg();
            if v.bin_var() != lit.bin_var() {
                out.push(v);
            }
        }
        for &cid in self.cliques_of(lit) {
            for &w in self.clique(cid as usize) {
                if w != lit && w.bin_var() != lit.bin_var() {
                    out.push(w);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn share_clique_min_size(&self, u: Literal, v: Literal, min_size: usize) -> bool {
        let cu = self.cliques_of(u);
        let cv = self.cliques_of(v);
        let (mut i, mut j) = (0, 0);
        while i < cu.len() && j < cv.len() {
            if cu[i] == cv[j] {
                if self.clique(cu[i] as usize).len() >= min_size {
                    return true;
                }
                i += 1;
                j += 1;
            } else if cu[i] < cv[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        false
    }
}

/// Returns true if sorted slice `sub` is a subset of sorted slice `sup`.
#[inline]
fn is_sorted_subset(sub: &[Literal], sup: &[Literal]) -> bool {
    if sub.len() > sup.len() {
        return false;
    }
    let (mut i, mut j) = (0, 0);
    while i < sub.len() && j < sup.len() {
        if sub[i] == sup[j] {
            i += 1;
            j += 1;
        } else if sub[i] > sup[j] {
            j += 1;
        } else {
            return false;
        }
    }
    i == sub.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, LpProblem, Sense, Triplet, VarType};

    fn make_mip(
        n_rows: usize,
        n_cols: usize,
        triplets: &[Triplet],
        row_sense: Vec<RowSense>,
        rhs: Vec<f64>,
        var_types: Vec<VarType>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> MipProblem {
        let csc = CscMatrix::from_triplets(n_rows, n_cols, triplets).unwrap();
        let lp = LpProblem {
            name: "clique_test".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![0.0; n_cols],
            lower,
            upper,
            row_sense,
            rhs,
            range_val: vec![0.0; n_rows],
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        MipProblem::new(lp, var_types).unwrap()
    }

    #[test]
    fn extract_set_packing_complemented_and_knapsack_cliques() {
        // Row 0: x0 + x1 + (1 - x2) <= 1  <=>  x0 + x1 - x2 <= 0
        // Row 1: 5 x0 + 4 x1 + 3 x2 + 2 x3 <= 6 -> cliques {x0=1, x1=1, x2=1} and {x0=1, x3=1}
        // Row 2: x2 + x3 >= 1 -> clique {x2=0, x3=0}
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(0, 2, -1.0),
            Triplet::new(1, 0, 5.0),
            Triplet::new(1, 1, 4.0),
            Triplet::new(1, 2, 3.0),
            Triplet::new(1, 3, 2.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(2, 3, 1.0),
        ];
        let mip = make_mip(
            3,
            4,
            &triplets,
            vec![RowSense::Le, RowSense::Le, RowSense::Ge],
            vec![0.0, 6.0, 1.0],
            vec![VarType::Binary; 4],
            vec![0.0; 4],
            vec![1.0; 4],
        );
        let cfg = CliqueConfig::default();
        let mut ig = ImplicationGraph::from_mip(&mip, &cfg.tolerances);
        let (table, stats) = CliqueTable::extract_from_mip(&mip, &mut ig, &cfg);
        assert!(!stats.infeasible);

        let x0_1 = Literal::new(0, true);
        let x1_1 = Literal::new(1, true);
        let x2_1 = Literal::new(2, true);
        let x2_0 = Literal::new(2, false);
        let x3_1 = Literal::new(3, true);
        let x3_0 = Literal::new(3, false);

        assert!(table.share_clique(x0_1, x2_0));
        assert!(table.share_clique(x1_1, x2_0));
        assert!(table.share_clique(x0_1, x1_1));
        assert!(table.share_clique(x1_1, x2_1));
        assert!(table.share_clique(x0_1, x3_1));
        assert!(!table.share_clique(x1_1, x3_1)); // 4 + 2 = 6 <= 6: feasible!
        assert!(!table.share_clique(x2_1, x3_1)); // 3 + 2 = 5 <= 6: feasible!
        assert!(table.share_clique(x2_0, x3_0));

        // Check Cut conversion on complemented clique {x0=1, x1=1, x2=0}: x0 + x1 - x2 <= 0
        let cut = table.literals_to_cut(&[x0_1, x1_1, x2_0]);
        assert_eq!(cut.kind, CutKind::Clique);
        assert_eq!(cut.sense, RowSense::Le);
        assert!((cut.rhs - 0.0).abs() < 1e-12);
        assert_eq!(cut.violation(&[1.0, 1.0, 0.0, 0.0]), 2.0);
        assert_eq!(cut.violation(&[1.0, 0.0, 1.0, 0.0]), 0.0);
    }

    #[test]
    fn greedy_clique_extension_merges_triangle_into_k4() {
        // Pairwise conflicts among all 6 pairs of {x0=1, x1=1, x2=1, x3=1}.
        let map = BinaryMap::from_binary_cols(4, &[0, 1, 2, 3]);
        let mut ig = ImplicationGraph::new(map.clone());
        let lits = [
            Literal::new(0, true),
            Literal::new(1, true),
            Literal::new(2, true),
            Literal::new(3, true),
        ];
        let mut table = CliqueTable::new(map);
        for i in 0..4 {
            for j in (i + 1)..4 {
                ig.add_conflict(lits[i], lits[j]);
                table.add_clique(vec![lits[i], lits[j]]);
            }
        }
        table.rebuild_index();
        let n_after = table.extend_cliques(&ig, &CliqueConfig::default());
        assert_eq!(n_after, 1);
        assert_eq!(table.clique(0), &lits);
    }
}
