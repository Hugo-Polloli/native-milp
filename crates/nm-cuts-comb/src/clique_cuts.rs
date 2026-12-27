//! Clique Cuts (`sum_{l in C} l <= 1`) over binary conflict graphs.
//!
//! Supports both external conflict graphs (variable-level or literal-level adjacency lists)
//! and direct extraction from `MipProblem` rows where `w_i + w_j > capacity` after
//! conservative bound absorption and binary complementation.
//!
//! Separation runs exact bitset Bron-Kerbosch with Tomita pivoting and upper-bound pruning
//! on small/medium neighborhoods (`<= 64` vertices), paired with a greedy weighted clique
//! heuristic for larger neighborhoods, followed by maximal-clique lifting in the full graph.

use std::collections::HashSet;

use nm_core::{Cut, CutKind, MipProblem, RowSense, ZERO_TOL};

use crate::knapsack::reduce_row_to_knapsack;

/// Binary literal representing either `x_var` (positive) or `1 - x_var` (negated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BinaryLit(pub u32);

impl BinaryLit {
    /// Positive literal `x_var`.
    #[inline]
    pub const fn pos(var: u32) -> Self {
        Self(var << 1)
    }

    /// Negated literal `1 - x_var`.
    #[inline]
    pub const fn neg(var: u32) -> Self {
        Self((var << 1) | 1)
    }

    /// Underlying variable column index.
    #[inline]
    pub const fn var(self) -> u32 {
        self.0 >> 1
    }

    /// Returns true if this literal represents `1 - x_var`.
    #[inline]
    pub const fn is_negated(self) -> bool {
        (self.0 & 1) != 0
    }

    /// Returns the complementary literal (`x_var <-> 1 - x_var`).
    #[inline]
    pub const fn complement(self) -> Self {
        Self(self.0 ^ 1)
    }

    /// Dense array index `0..2*n_cols`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Evaluates the literal at LP primal point `x`, clamped to `[0.0, 1.0]`.
    #[inline]
    pub fn eval(self, x: &[f64]) -> f64 {
        let v = x[self.var() as usize].clamp(0.0, 1.0);
        if self.is_negated() {
            (1.0 - v).clamp(0.0, 1.0)
        } else {
            v
        }
    }
}

/// Undirected conflict graph over binary literals `0..2*n_cols`.
///
/// An edge `(u, v)` means `u + v <= 1` holds for every feasible MILP solution.
/// Self-loops and trivial complementary pairs `(x_j, 1 - x_j)` are never stored.
#[derive(Debug, Clone)]
pub struct ConflictGraph {
    n_cols: usize,
    adj: Vec<Vec<BinaryLit>>,
    sorted: bool,
}

impl ConflictGraph {
    /// Creates an empty conflict graph for `n_cols` variables.
    pub fn new(n_cols: usize) -> Self {
        Self {
            n_cols,
            adj: vec![Vec::new(); n_cols * 2],
            sorted: true,
        }
    }

    /// Builds a conflict graph from a variable-level adjacency list (`x_i + x_j <= 1`).
    pub fn from_var_adjacency(var_adj: &[Vec<u32>]) -> Self {
        let mut g = Self::new(var_adj.len());
        for (i, nbrs) in var_adj.iter().enumerate() {
            let li = BinaryLit::pos(i as u32);
            for &j in nbrs {
                if (j as usize) < var_adj.len() && j != i as u32 {
                    g.add_lit_conflict(li, BinaryLit::pos(j));
                }
            }
        }
        g.finalize();
        g
    }

    /// Builds a conflict graph from an explicit list of conflicting binary variable pairs
    /// `(i, j)` meaning `x_i + x_j <= 1`.
    pub fn from_var_edges(n_cols: usize, edges: &[(u32, u32)]) -> Self {
        let mut g = Self::new(n_cols);
        for &(i, j) in edges {
            g.add_var_conflict(i, j);
        }
        g.finalize();
        g
    }

    /// Extracts pairwise binary literal conflicts directly from `mip` rows where
    /// `w_p + w_q > capacity + eps` after conservative bound absorption and complementation.
    pub fn from_mip(mip: &MipProblem, max_row_nnz: usize) -> Self {
        Self::from_mip_with_bounds(mip, &mip.lp.lower, &mip.lp.upper, max_row_nnz)
    }

    /// Extracts pairwise binary literal conflicts using explicit variable bounds `(lower, upper)`.
    pub fn from_mip_with_bounds(
        mip: &MipProblem,
        lower: &[f64],
        upper: &[f64],
        max_row_nnz: usize,
    ) -> Self {
        let n = mip.n_cols();
        let mut g = Self::new(n);
        if mip.n_rows() == 0 || mip.is_pure_lp() {
            return g;
        }

        let csr_owned;
        let csr = match mip.lp.csr() {
            Some(c) => c,
            None => {
                csr_owned = mip.lp.csc.to_csr();
                &csr_owned
            }
        };

        // Dummy x_lp (not needed for conflict extraction, only bounds & weights matter).
        let dummy_x = vec![0.0; n];
        let max_pairs_per_row = 4096usize;

        for row in 0..mip.n_rows() {
            let (cols, vals) = csr.row(row);
            if cols.len() < 2 || cols.len() > max_row_nnz {
                continue;
            }
            let (lhs_bound, rhs_bound) = mip.lp.row_bounds(row);

            if rhs_bound.is_finite() {
                if let Some(ks) = reduce_row_to_knapsack(
                    cols, vals, 1.0, rhs_bound, mip, lower, upper, &dummy_x, 2,
                ) {
                    extract_knapsack_conflicts(&ks, &mut g, max_pairs_per_row);
                }
            }
            if lhs_bound.is_finite() {
                if let Some(ks) = reduce_row_to_knapsack(
                    cols, vals, -1.0, -lhs_bound, mip, lower, upper, &dummy_x, 2,
                ) {
                    extract_knapsack_conflicts(&ks, &mut g, max_pairs_per_row);
                }
            }
        }

        g.finalize();
        g
    }

    /// Number of structural variables.
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.n_cols
    }

    /// Adds a conflict edge `x_i + x_j <= 1`.
    #[inline]
    pub fn add_var_conflict(&mut self, i: u32, j: u32) {
        self.add_lit_conflict(BinaryLit::pos(i), BinaryLit::pos(j));
    }

    /// Adds an undirected conflict edge `a + b <= 1` between distinct variables.
    #[inline]
    pub fn add_lit_conflict(&mut self, a: BinaryLit, b: BinaryLit) {
        if a.var() == b.var() {
            return;
        }
        if (a.var() as usize) >= self.n_cols || (b.var() as usize) >= self.n_cols {
            return;
        }
        self.adj[a.index()].push(b);
        self.adj[b.index()].push(a);
        self.sorted = false;
    }

    /// Sorts and deduplicates all adjacency lists for fast binary-search edge queries.
    pub fn finalize(&mut self) {
        if self.sorted {
            return;
        }
        for list in &mut self.adj {
            list.sort_unstable();
            list.dedup();
        }
        self.sorted = true;
    }

    /// Returns the sorted neighbor slice of `lit`. Requires `finalize()` if mutated manually.
    #[inline]
    pub fn neighbors(&self, lit: BinaryLit) -> &[BinaryLit] {
        &self.adj[lit.index()]
    }

    /// Degree of `lit` in the conflict graph.
    #[inline]
    pub fn degree(&self, lit: BinaryLit) -> usize {
        self.adj[lit.index()].len()
    }

    /// Total number of undirected edges (accurate after `finalize()`).
    pub fn n_edges(&self) -> usize {
        self.adj.iter().map(|v| v.len()).sum::<usize>() / 2
    }

    /// Returns true if `(a, b)` is an edge in the conflict graph.
    #[inline]
    pub fn has_edge(&self, a: BinaryLit, b: BinaryLit) -> bool {
        if a.var() == b.var() {
            return false;
        }
        let list = &self.adj[a.index()];
        if self.sorted {
            list.binary_search(&b).is_ok()
        } else {
            list.contains(&b)
        }
    }

    /// Verifies that every distinct pair in `clique` is connected by a conflict edge.
    pub fn is_clique(&self, clique: &[BinaryLit]) -> bool {
        for i in 0..clique.len() {
            for j in (i + 1)..clique.len() {
                if !self.has_edge(clique[i], clique[j]) {
                    return false;
                }
            }
        }
        true
    }
}

fn extract_knapsack_conflicts(
    ks: &crate::knapsack::ReducedKnapsack,
    graph: &mut ConflictGraph,
    max_pairs: usize,
) {
    let m = ks.terms.len();
    if m < 2 {
        return;
    }

    let mut order: Vec<(f64, BinaryLit)> = ks
        .terms
        .iter()
        .map(|t| {
            let lit = if t.complemented {
                BinaryLit::neg(t.col)
            } else {
                BinaryLit::pos(t.col)
            };
            // Use conservative downward-rounded weight matching cover.rs.
            (t.weight * (1.0 - 1e-11), lit)
        })
        .collect();
    order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let threshold = ks.capacity + 2.0 * ks.eps;
    if order[0].0 + order[1].0 <= threshold {
        return;
    }

    let mut added = 0usize;
    for i in 0..m {
        if i + 1 < m && order[i].0 + order[i + 1].0 <= threshold {
            break;
        }
        for j in (i + 1)..m {
            if order[i].0 + order[j].0 > threshold {
                graph.add_lit_conflict(order[i].1, order[j].1);
                added += 1;
                if added >= max_pairs {
                    return;
                }
            } else {
                // Weights are sorted descending, so no further j can exceed threshold.
                break;
            }
        }
    }
}

/// Configuration for Clique Cut separation.
#[derive(Debug, Clone)]
pub struct CliqueConfig {
    /// Minimum violation `sum_{l in C} l* - 1` required to emit a clique cut.
    pub min_violation: f64,
    /// Minimum efficacy `violation / sqrt(|C|)` required to emit a clique cut.
    pub min_efficacy: f64,
    /// Minimum literal LP value `val(l, x*)` to enter the active fractional support graph.
    pub eps_frac: f64,
    /// Maximum row nonzeros scanned when extracting a conflict graph directly from `MipProblem`.
    pub max_row_nnz: usize,
    /// Maximum Bron-Kerbosch recursion nodes per seed neighborhood.
    pub max_bk_nodes: usize,
    /// Maximum number of seed vertices explored per separation call.
    pub max_seeds: usize,
    /// Maximum number of clique cuts returned per separation call.
    pub max_cuts: usize,
    /// Whether to greedily lift violated cliques to maximal cliques using zero-weight literals.
    pub lift_to_maximal: bool,
}

impl Default for CliqueConfig {
    fn default() -> Self {
        Self {
            min_violation: 1e-4,
            min_efficacy: 1e-4,
            eps_frac: 1e-4,
            max_row_nnz: 512,
            max_bk_nodes: 4096,
            max_seeds: 256,
            max_cuts: 200,
            lift_to_maximal: true,
        }
    }
}

/// Extracts a conflict graph directly from `mip` and separates violated clique cuts at `x_lp`.
pub fn separate_clique_cuts(mip: &MipProblem, x_lp: &[f64], config: &CliqueConfig) -> Vec<Cut> {
    if mip.n_rows() == 0 || mip.is_pure_lp() || config.max_cuts == 0 {
        return Vec::new();
    }
    let graph = ConflictGraph::from_mip(mip, config.max_row_nnz);
    separate_clique_cuts_from_graph(&graph, x_lp, config)
}

/// Separates violated clique inequalities `sum_{l in C} l <= 1` from an existing `ConflictGraph`
/// at LP solution `x_lp`.
pub fn separate_clique_cuts_from_graph(
    graph: &ConflictGraph,
    x_lp: &[f64],
    config: &CliqueConfig,
) -> Vec<Cut> {
    assert_eq!(
        x_lp.len(),
        graph.n_cols(),
        "x_lp length must match ConflictGraph::n_cols"
    );
    if config.max_cuts == 0 || graph.n_cols() == 0 {
        return Vec::new();
    }

    // Ensure sorted adjacency if caller built graph manually without finalize().
    let mut owned_sorted;
    let g = if graph.sorted {
        graph
    } else {
        owned_sorted = graph.clone();
        owned_sorted.finalize();
        &owned_sorted
    };

    let n_lits = g.n_cols * 2;
    let mut active_lits: Vec<(BinaryLit, f64)> = Vec::new();
    let mut lit_to_act = vec![u32::MAX; n_lits];

    for raw in 0..n_lits {
        let lit = BinaryLit(raw as u32);
        if g.degree(lit) == 0 {
            continue;
        }
        let w = lit.eval(x_lp);
        if w > config.eps_frac {
            active_lits.push((lit, w));
        }
    }

    if active_lits.len() < 2 {
        return Vec::new();
    }

    // Sort active literals by descending LP weight so highest-weight seeds come first.
    active_lits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    for (pos, &(lit, _)) in active_lits.iter().enumerate() {
        lit_to_act[lit.index()] = pos as u32;
    }

    let n_act = active_lits.len();
    let weights: Vec<f64> = active_lits.iter().map(|&(_, w)| w).collect();

    // Build induced adjacency lists on active vertices.
    let mut act_adj: Vec<Vec<usize>> = vec![Vec::new(); n_act];
    for u in 0..n_act {
        let lit = active_lits[u].0;
        for &nbr in g.neighbors(lit) {
            let v = lit_to_act[nbr.index()];
            if v != u32::MAX {
                act_adj[u].push(v as usize);
            }
        }
        // Keep active neighbors sorted by descending weight (= ascending active index).
        act_adj[u].sort_unstable();
    }

    let threshold = 1.0 + config.min_violation;
    let mut seen_cliques: HashSet<Vec<BinaryLit>> = HashSet::new();
    let mut cuts = Vec::new();

    let seed_limit = n_act.min(config.max_seeds);
    for seed in 0..seed_limit {
        if cuts.len() >= config.max_cuts {
            break;
        }
        let nbrs = &act_adj[seed];
        if nbrs.is_empty() {
            continue;
        }

        // Fast upper bound: seed weight + sum of all active neighbor weights.
        let max_possible: f64 =
            weights[seed] + nbrs.iter().map(|&v| weights[v]).sum::<f64>();
        if max_possible <= threshold {
            continue;
        }

        let found_act_clique: Option<Vec<usize>> = if nbrs.len() < 64 {
            exact_bk_star_clique(seed, nbrs, &act_adj, &weights, threshold, config.max_bk_nodes)
        } else {
            greedy_weighted_clique(seed, nbrs, &act_adj, &weights, threshold)
        };

        let Some(act_clique) = found_act_clique else {
            continue;
        };

        if act_clique.len() < 2 {
            continue;
        }

        let mut clique_lits: Vec<BinaryLit> = act_clique
            .iter()
            .map(|&u| active_lits[u].0)
            .collect();

        if config.lift_to_maximal {
            lift_clique_maximal(g, &mut clique_lits);
        }

        clique_lits.sort_unstable();
        debug_assert!(g.is_clique(&clique_lits), "generated clique is not valid");

        if !seen_cliques.insert(clique_lits.clone()) {
            continue;
        }

        if let Some(cut) = build_clique_cut(&clique_lits, x_lp, config) {
            cuts.push(cut);
        }
    }

    cuts
}

/// Exact bitset Bron-Kerbosch with Tomita pivoting and upper-bound pruning on the closed
/// neighborhood `{seed} union nbrs` (at most 64 vertices total).
fn exact_bk_star_clique(
    seed: usize,
    nbrs: &[usize],
    act_adj: &[Vec<usize>],
    weights: &[f64],
    threshold: f64,
    max_nodes: usize,
) -> Option<Vec<usize>> {
    let k = nbrs.len();
    debug_assert!(k < 64);

    // Local indices 0..k correspond to nbrs[0..k]. Every nbr is already adjacent to `seed`.
    let mut local_adj = vec![0u64; k];
    let mut local_wt = vec![0.0f64; k];
    for i in 0..k {
        let u = nbrs[i];
        local_wt[i] = weights[u];
        let adj_u = &act_adj[u];
        for j in (i + 1)..k {
            let v = nbrs[j];
            if adj_u.binary_search(&v).is_ok() {
                local_adj[i] |= 1u64 << j;
                local_adj[j] |= 1u64 << i;
            }
        }
    }

    let mut ctx = BkContext {
        adj: &local_adj,
        wt: &local_wt,
        best_weight: threshold,
        best_mask: 0u64,
        nodes: 0,
        max_nodes,
    };

    let all_mask: u64 = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
    ctx.recurse(0u64, weights[seed], all_mask, 0u64);

    if ctx.best_mask == 0 {
        return None;
    }

    let mut clique = Vec::with_capacity(1 + ctx.best_mask.count_ones() as usize);
    clique.push(seed);
    let mut m = ctx.best_mask;
    while m != 0 {
        let bit = m.trailing_zeros() as usize;
        clique.push(nbrs[bit]);
        m &= m - 1;
    }
    Some(clique)
}

struct BkContext<'a> {
    adj: &'a [u64],
    wt: &'a [f64],
    best_weight: f64,
    best_mask: u64,
    nodes: usize,
    max_nodes: usize,
}

impl<'a> BkContext<'a> {
    fn recurse(&mut self, r_mask: u64, r_weight: f64, mut p_mask: u64, mut x_mask: u64) {
        if self.nodes >= self.max_nodes {
            return;
        }
        self.nodes += 1;

        if p_mask == 0 {
            if x_mask == 0 && r_weight > self.best_weight {
                self.best_weight = r_weight;
                self.best_mask = r_mask;
            }
            return;
        }

        // Upper-bound pruning: even taking every vertex in P cannot beat best_weight.
        let mut p_sum = 0.0;
        let mut tmp = p_mask;
        while tmp != 0 {
            let bit = tmp.trailing_zeros() as usize;
            p_sum += self.wt[bit];
            tmp &= tmp - 1;
        }
        if r_weight + p_sum <= self.best_weight {
            return;
        }

        // Record current R if already better than best_weight (even if non-maximal before budget ends).
        if r_mask != 0 && r_weight > self.best_weight {
            self.best_weight = r_weight;
            self.best_mask = r_mask;
        }

        // Tomita pivot: choose u in P | X maximizing |P & N(u)|.
        let union = p_mask | x_mask;
        let mut pivot_nbrs = 0u64;
        let mut best_deg = 0u32;
        let mut scan = union;
        while scan != 0 {
            let u = scan.trailing_zeros() as usize;
            let common = p_mask & self.adj[u];
            let deg = common.count_ones();
            if deg >= best_deg {
                best_deg = deg;
                pivot_nbrs = self.adj[u];
            }
            scan &= scan - 1;
        }

        // Branch on vertices in P \ N(pivot).
        let mut candidates = p_mask & !pivot_nbrs;
        while candidates != 0 {
            if self.nodes >= self.max_nodes {
                return;
            }
            let v = candidates.trailing_zeros() as usize;
            let bit = 1u64 << v;
            candidates &= !bit;

            let n_v = self.adj[v];
            self.recurse(
                r_mask | bit,
                r_weight + self.wt[v],
                p_mask & n_v,
                x_mask & n_v,
            );
            p_mask &= !bit;
            x_mask |= bit;
        }
    }
}

/// Greedy weighted clique heuristic for large neighborhoods (`>= 64` neighbors).
fn greedy_weighted_clique(
    seed: usize,
    nbrs: &[usize],
    act_adj: &[Vec<usize>],
    weights: &[f64],
    threshold: f64,
) -> Option<Vec<usize>> {
    let mut clique = vec![seed];
    let mut total_w = weights[seed];
    let mut cand: Vec<usize> = nbrs.to_vec();

    while !cand.is_empty() {
        // Choose candidate maximizing weight + small bonus for weighted connectivity inside cand.
        let mut best_pos = 0usize;
        let mut best_score = f64::NEG_INFINITY;
        for (pos, &u) in cand.iter().enumerate() {
            let mut bonus = 0.0;
            let adj_u = &act_adj[u];
            // Sorted merge count of cand intersect adj_u.
            let (mut i, mut j) = (0, 0);
            while i < cand.len() && j < adj_u.len() {
                if cand[i] == adj_u[j] {
                    bonus += weights[cand[i]];
                    i += 1;
                    j += 1;
                } else if cand[i] < adj_u[j] {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            let score = weights[u] + 0.05 * bonus;
            if score > best_score {
                best_score = score;
                best_pos = pos;
            }
        }

        let chosen = cand[best_pos];
        clique.push(chosen);
        total_w += weights[chosen];

        // Intersect cand with act_adj[chosen].
        let adj_c = &act_adj[chosen];
        let mut next_cand = Vec::with_capacity(cand.len());
        let (mut i, mut j) = (0, 0);
        while i < cand.len() && j < adj_c.len() {
            if cand[i] == adj_c[j] {
                next_cand.push(cand[i]);
                i += 1;
                j += 1;
            } else if cand[i] < adj_c[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        cand = next_cand;
    }

    if total_w > threshold && clique.len() >= 2 {
        Some(clique)
    } else {
        None
    }
}

/// Greedily extends a valid clique to a maximal clique in the full `ConflictGraph`.
fn lift_clique_maximal(graph: &ConflictGraph, clique: &mut Vec<BinaryLit>) {
    if clique.is_empty() {
        return;
    }
    // Start candidate list from the smallest neighbor list among clique members.
    let min_member = *clique
        .iter()
        .min_by_key(|&&lit| graph.degree(lit))
        .expect("non-empty clique");

    let mut common: Vec<BinaryLit> = graph.neighbors(min_member).to_vec();
    for &member in clique.iter() {
        if member == min_member {
            continue;
        }
        let nbrs = graph.neighbors(member);
        common.retain(|c| nbrs.binary_search(c).is_ok());
        if common.is_empty() {
            return;
        }
    }

    // Prefer candidates with higher degree in the conflict graph for stronger lifting.
    common.sort_unstable_by(|&a, &b| graph.degree(b).cmp(&graph.degree(a)).then_with(|| a.cmp(&b)));

    for cand in common {
        if clique.iter().all(|&m| graph.has_edge(m, cand)) {
            clique.push(cand);
        }
    }
}

/// Converts a clique `sum_{l in C} l <= 1` into a canonical `nm_core::Cut`.
fn build_clique_cut(clique: &[BinaryLit], x_lp: &[f64], config: &CliqueConfig) -> Option<Cut> {
    let mut indices = Vec::with_capacity(clique.len());
    let mut coeffs = Vec::with_capacity(clique.len());
    let mut rhs = 1.0_f64;

    for &lit in clique {
        indices.push(lit.var());
        if lit.is_negated() {
            // (1 - x_j) contributes -x_j to LHS and -1 to RHS.
            coeffs.push(-1.0);
            rhs -= 1.0;
        } else {
            coeffs.push(1.0);
        }
    }

    let mut cut = Cut::new(indices, coeffs, rhs, RowSense::Le, CutKind::Clique);
    cut.canonicalize(ZERO_TOL);
    if cut.nnz() == 0 || cut.norm_l2 <= ZERO_TOL {
        return None;
    }

    let viol = cut.violation(x_lp);
    let eff = cut.efficacy(x_lp);
    if viol >= config.min_violation && eff >= config.min_efficacy {
        Some(cut)
    } else {
        None
    }
}
