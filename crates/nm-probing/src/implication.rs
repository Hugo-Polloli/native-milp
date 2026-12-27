//! Binary literal representation, implication graph, variable bound implications,
//! and fast transitive closure / SCC equivalence detection.

use std::fmt;

use nm_core::{MipProblem, Tolerances};

/// Compact binary literal encoding `(bin_var_idx << 1) | (value as u32)`.
///
/// For `n_bin` binary variables indexed `0..n_bin`, there are `2 * n_bin` literals:
/// - `Literal::new(b, false)` = `2 * b` represents `x_b == 0`
/// - `Literal::new(b, true)` = `2 * b + 1` represents `x_b == 1`
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Literal(pub u32);

impl Literal {
    /// Creates a literal for binary index `bin_idx` taking value `val` (`false` = 0, `true` = 1).
    #[inline]
    pub const fn new(bin_idx: u32, val: bool) -> Self {
        Self((bin_idx << 1) | (val as u32))
    }

    /// Creates a literal directly from its raw `0..2*n_bin` index.
    #[inline]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Binary variable index in `0..n_bin`.
    #[inline]
    pub const fn bin_var(self) -> u32 {
        self.0 >> 1
    }

    /// Boolean value (`false` for 0, `true` for 1).
    #[inline]
    pub const fn val(self) -> bool {
        (self.0 & 1) != 0
    }

    /// Numeric value (`0.0` or `1.0`).
    #[inline]
    pub const fn val_f64(self) -> f64 {
        if self.val() {
            1.0
        } else {
            0.0
        }
    }

    /// Logical negation (`x == 1` <-> `x == 0`).
    #[inline]
    pub const fn neg(self) -> Self {
        Self(self.0 ^ 1)
    }

    /// Raw index in `0..2*n_bin`.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Debug for Literal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "b{}={}", self.bin_var(), u8::from(self.val()))
    }
}

/// Mapping between original problem columns and compact binary variable indices `0..n_bin`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryMap {
    pub n_cols: usize,
    pub col_to_bin: Vec<Option<u32>>,
    pub bin_to_col: Vec<u32>,
}

impl BinaryMap {
    /// Builds a `BinaryMap` from a `MipProblem`, indexing every integral variable whose bounds
    /// lie within `[0, 1]` (within `tol.int`) and are not trivially contradictory.
    pub fn from_mip(mip: &MipProblem, tol: &Tolerances) -> Self {
        let n = mip.n_cols();
        let mut col_to_bin = vec![None; n];
        let mut bin_to_col = Vec::new();
        for j in 0..n {
            if mip.var_types[j].is_integral() {
                let lb = mip.lp.lower[j];
                let ub = mip.lp.upper[j];
                if lb.is_finite()
                    && ub.is_finite()
                    && lb >= -tol.int
                    && ub <= 1.0 + tol.int
                    && lb <= ub + tol.feas
                {
                    let b = bin_to_col.len() as u32;
                    col_to_bin[j] = Some(b);
                    bin_to_col.push(j as u32);
                }
            }
        }
        Self {
            n_cols: n,
            col_to_bin,
            bin_to_col,
        }
    }

    /// Builds a `BinaryMap` from an explicit list of binary column indices.
    pub fn from_binary_cols(n_cols: usize, binary_cols: &[u32]) -> Self {
        let mut col_to_bin = vec![None; n_cols];
        let mut bin_to_col = Vec::with_capacity(binary_cols.len());
        for &col in binary_cols {
            let c = col as usize;
            if c < n_cols && col_to_bin[c].is_none() {
                let b = bin_to_col.len() as u32;
                col_to_bin[c] = Some(b);
                bin_to_col.push(col);
            }
        }
        Self {
            n_cols,
            col_to_bin,
            bin_to_col,
        }
    }

    #[inline]
    pub fn n_binaries(&self) -> usize {
        self.bin_to_col.len()
    }

    #[inline]
    pub fn n_literals(&self) -> usize {
        self.bin_to_col.len() * 2
    }

    #[inline]
    pub fn col_to_bin(&self, col: u32) -> Option<u32> {
        self.col_to_bin.get(col as usize).copied().flatten()
    }

    #[inline]
    pub fn bin_to_col(&self, bin_idx: u32) -> u32 {
        self.bin_to_col[bin_idx as usize]
    }

    #[inline]
    pub fn col_to_lit(&self, col: u32, val: bool) -> Option<Literal> {
        self.col_to_bin(col).map(|b| Literal::new(b, val))
    }

    #[inline]
    pub fn lit_to_col_val(&self, lit: Literal) -> (u32, bool) {
        (self.bin_to_col[lit.bin_var() as usize], lit.val())
    }
}

/// Whether a bound implication or lifted bound constrains a lower or upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BoundType {
    Lower = 0,
    Upper = 1,
}

/// Conditional variable bound implied when a binary literal holds:
/// `lit == true => x[col] >= value` (for `Lower`) or `x[col] <= value` (for `Upper`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundImplication {
    pub col: u32,
    pub bound_type: BoundType,
    pub value: f64,
}

/// Binary variable equivalence deduced from the implication graph or probing:
/// - `negated == false`: `x[col] == x[target]`
/// - `negated == true`: `x[col] == 1 - x[target]`
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BinaryEquivalence {
    pub col: u32,
    pub target: u32,
    pub negated: bool,
}

/// Result of running transitive closure and SCC analysis on an `ImplicationGraph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClosureResult {
    pub infeasible: bool,
    /// Binary literals globally forced to be true (`(col, val)`).
    pub forced_literals: Vec<Literal>,
    /// Binary variable equivalences (`x[col] = x[target]` or `1 - x[target]`).
    pub equivalences: Vec<BinaryEquivalence>,
    /// Number of new transitive implication edges added.
    pub edges_added: usize,
}

/// Compact CSR snapshot of the binary implication graph for fast read-only traversal
/// (for Pod C clique cuts and Pod E branch-and-cut conflict/propagation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrImplicationGraph {
    pub n_literals: usize,
    pub row_ptr: Vec<usize>,
    pub targets: Vec<Literal>,
}

impl CsrImplicationGraph {
    /// Returns the slice of literals directly implied by `lit`.
    #[inline]
    pub fn implied_by(&self, lit: Literal) -> &[Literal] {
        let idx = lit.index();
        &self.targets[self.row_ptr[idx]..self.row_ptr[idx + 1]]
    }

    #[inline]
    pub fn n_edges(&self) -> usize {
        self.targets.len()
    }
}

/// Literal implication graph over `2 * n_bin` binary literals plus variable bound implications.
///
/// Maintains contrapositive symmetry: adding `u => v` automatically inserts `!v => !u`.
/// A pairwise conflict `{u, v}` (meaning `u + v <= 1`) is stored as `u => !v` and `v => !u`.
#[derive(Debug, Clone)]
pub struct ImplicationGraph {
    map: BinaryMap,
    /// Sorted, deduplicated direct implication lists: `adj[u.index()]` contains `v` for `u => v`.
    adj: Vec<Vec<Literal>>,
    /// Variable bound implications triggered when `u` becomes true.
    bound_imps: Vec<Vec<BoundImplication>>,
    /// Globally forced literals discovered via self-contradiction `u => !u`.
    forced: Vec<bool>,
    /// Set to true if both `u` and `!u` are forced.
    infeasible: bool,
    /// Total directed implication edges currently stored.
    n_edges: usize,
}

impl ImplicationGraph {
    /// Creates an empty implication graph for the given `BinaryMap`.
    pub fn new(map: BinaryMap) -> Self {
        let n_lits = map.n_literals();
        Self {
            map,
            adj: vec![Vec::new(); n_lits],
            bound_imps: vec![Vec::new(); n_lits],
            forced: vec![false; n_lits],
            infeasible: false,
            n_edges: 0,
        }
    }

    /// Creates an empty implication graph directly from a `MipProblem`.
    pub fn from_mip(mip: &MipProblem, tol: &Tolerances) -> Self {
        Self::new(BinaryMap::from_mip(mip, tol))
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

    #[inline]
    pub fn n_edges(&self) -> usize {
        self.n_edges
    }

    #[inline]
    pub fn is_infeasible(&self) -> bool {
        self.infeasible
    }

    #[inline]
    pub fn is_forced(&self, lit: Literal) -> bool {
        self.forced[lit.index()]
    }

    /// Returns all currently known globally forced literals.
    pub fn forced_literals(&self) -> Vec<Literal> {
        let mut out = Vec::new();
        for (i, &f) in self.forced.iter().enumerate() {
            if f {
                out.push(Literal::from_raw(i as u32));
            }
        }
        out
    }

    /// Marks `lit` as globally forced to true. Sets `infeasible` if `!lit` is already forced.
    pub fn mark_forced(&mut self, lit: Literal) {
        let idx = lit.index();
        if self.forced[lit.neg().index()] {
            self.infeasible = true;
        }
        self.forced[idx] = true;
    }

    /// Marks the implication graph globally infeasible (safe even when `n_literals == 0`).
    #[inline]
    pub fn mark_infeasible(&mut self) {
        self.infeasible = true;
    }

    /// Adds the implication `u => v` and its contrapositive `!v => !u`.
    ///
    /// Returns `true` if at least one new edge (or forced literal) was recorded.
    pub fn add_implication(&mut self, u: Literal, v: Literal) -> bool {
        if u == v {
            return false;
        }
        if u == v.neg() {
            // u => !u means u cannot be true, so !u (= v) is globally forced.
            let was = self.forced[v.index()];
            self.mark_forced(v);
            return !was;
        }
        let a = self.insert_directed(u, v);
        let b = self.insert_directed(v.neg(), u.neg());
        a || b
    }

    /// Adds a pairwise conflict `{u, v}` (cannot both be true: `u => !v` and `v => !u`).
    #[inline]
    pub fn add_conflict(&mut self, u: Literal, v: Literal) -> bool {
        self.add_implication(u, v.neg())
    }

    /// Adds a pairwise conflict by column indices and boolean values.
    pub fn add_col_conflict(&mut self, col_a: u32, val_a: bool, col_b: u32, val_b: bool) -> bool {
        if let (Some(u), Some(v)) = (
            self.map.col_to_lit(col_a, val_a),
            self.map.col_to_lit(col_b, val_b),
        ) {
            self.add_conflict(u, v)
        } else {
            false
        }
    }

    /// Adds a binary implication by column indices and boolean values:
    /// `(x[col_u] == val_u) => (x[col_v] == val_v)`.
    pub fn add_col_implication(
        &mut self,
        col_u: u32,
        val_u: bool,
        col_v: u32,
        val_v: bool,
    ) -> bool {
        if let (Some(u), Some(v)) = (
            self.map.col_to_lit(col_u, val_u),
            self.map.col_to_lit(col_v, val_v),
        ) {
            self.add_implication(u, v)
        } else {
            false
        }
    }

    /// Adds a variable bound implication `lit => (x[col] >= val or <= val)`.
    /// Tightens an existing entry for the same `(lit, col, bound_type)` instead of duplicating.
    pub fn add_bound_implication(&mut self, lit: Literal, imp: BoundImplication) -> bool {
        let list = &mut self.bound_imps[lit.index()];
        for existing in list.iter_mut() {
            if existing.col == imp.col && existing.bound_type == imp.bound_type {
                match imp.bound_type {
                    BoundType::Lower => {
                        if imp.value > existing.value + 1e-12 {
                            existing.value = imp.value;
                            return true;
                        }
                        return false;
                    }
                    BoundType::Upper => {
                        if imp.value < existing.value - 1e-12 {
                            existing.value = imp.value;
                            return true;
                        }
                        return false;
                    }
                }
            }
        }
        list.push(imp);
        true
    }

    #[inline]
    fn insert_directed(&mut self, u: Literal, v: Literal) -> bool {
        let list = &mut self.adj[u.index()];
        match list.binary_search(&v) {
            Ok(_) => false,
            Err(pos) => {
                list.insert(pos, v);
                self.n_edges += 1;
                true
            }
        }
    }

    /// Returns the sorted slice of literals directly implied by `lit`.
    #[inline]
    pub fn implied_by(&self, lit: Literal) -> &[Literal] {
        &self.adj[lit.index()]
    }

    /// Returns the variable bound implications triggered by `lit`.
    #[inline]
    pub fn bound_implications(&self, lit: Literal) -> &[BoundImplication] {
        &self.bound_imps[lit.index()]
    }

    /// Returns true if `u => v` is directly recorded.
    #[inline]
    pub fn has_implication(&self, u: Literal, v: Literal) -> bool {
        self.adj[u.index()].binary_search(&v).is_ok()
    }

    /// Returns true if `{u, v}` is directly recorded as a pairwise conflict (`u => !v`).
    #[inline]
    pub fn has_conflict(&self, u: Literal, v: Literal) -> bool {
        u != v && self.has_implication(u, v.neg())
    }

    /// Total number of stored variable bound implications across all literals.
    pub fn n_bound_implications(&self) -> usize {
        self.bound_imps.iter().map(Vec::len).sum()
    }

    /// Compacts the binary implication edges into a read-only CSR graph.
    pub fn to_csr(&self) -> CsrImplicationGraph {
        let n_lits = self.n_literals();
        let mut row_ptr = Vec::with_capacity(n_lits + 1);
        let mut targets = Vec::with_capacity(self.n_edges);
        row_ptr.push(0);
        for list in &self.adj {
            targets.extend_from_slice(list);
            row_ptr.push(targets.len());
        }
        CsrImplicationGraph {
            n_literals: n_lits,
            row_ptr,
            targets,
        }
    }

    /// Propagates starting from `seed` using two-literal (implication + contrapositive) BFS.
    ///
    /// Appends all reachable literals (including `seed`) to `out_implied`.
    /// Returns `Err(conflict_lit)` if both `w` and `!w` become implied (so `seed` is infeasible
    /// and `!seed` is globally forced!).
    pub fn propagate_literal(
        &self,
        seed: Literal,
        visited_stamp: &mut [u32],
        stamp: u32,
        out_implied: &mut Vec<Literal>,
    ) -> Result<(), Literal> {
        out_implied.clear();
        visited_stamp[seed.index()] = stamp;
        out_implied.push(seed);

        let mut head = 0;
        while head < out_implied.len() {
            let cur = out_implied[head];
            head += 1;
            for &nxt in &self.adj[cur.index()] {
                if visited_stamp[nxt.neg().index()] == stamp {
                    return Err(nxt);
                }
                if visited_stamp[nxt.index()] != stamp {
                    visited_stamp[nxt.index()] = stamp;
                    out_implied.push(nxt);
                }
            }
        }
        Ok(())
    }

    /// Computes bounded transitive closure, Tarjan SCC equivalence detection, and forced-literal
    /// discovery on the `2 * n_bin` implication graph.
    ///
    /// - If `u` and `!u` lie in the same SCC, the problem is immediately proven infeasible.
    /// - If `u` can reach `!u` (even across different SCCs), `!u` is globally forced.
    /// - Any SCC with multiple literals yields exact `BinaryEquivalence` relations.
    /// - Adds transitive edges up to `max_edges_per_lit` per literal so future lookups and
    ///   clique extension see transitive pairwise conflicts in O(1).
    pub fn transitive_closure(&mut self, max_edges_per_lit: usize) -> ClosureResult {
        let n_lits = self.n_literals();
        let mut res = ClosureResult {
            infeasible: self.infeasible,
            forced_literals: Vec::new(),
            equivalences: Vec::new(),
            edges_added: 0,
        };
        if n_lits == 0 || self.infeasible {
            return res;
        }

        // Step 1: Tarjan's Strongly Connected Components in O(V + E).
        let (comp_id, n_comps) = self.tarjan_scc();
        let n_bin = self.n_binaries();

        // Check for immediate 2-SAT contradiction: x=0 and x=1 in the same SCC.
        for b in 0..n_bin {
            let l0 = Literal::new(b as u32, false);
            let l1 = Literal::new(b as u32, true);
            if comp_id[l0.index()] == comp_id[l1.index()] {
                self.infeasible = true;
                res.infeasible = true;
                return res;
            }
        }

        // Group literals by SCC to extract binary equivalences (canonical representative = min col).
        let mut comp_members: Vec<Vec<Literal>> = vec![Vec::new(); n_comps];
        for i in 0..n_lits {
            comp_members[comp_id[i]].push(Literal::from_raw(i as u32));
        }

        let mut var_recorded = vec![false; n_bin];
        for members in &comp_members {
            if members.len() < 2 {
                continue;
            }
            // Pick canonical representative with smallest original column index.
            let rep = *members
                .iter()
                .min_by_key(|l| self.map.bin_to_col(l.bin_var()))
                .unwrap();
            let rep_col = self.map.bin_to_col(rep.bin_var());
            for &m in members {
                if m.bin_var() == rep.bin_var() {
                    continue;
                }
                let bv = m.bin_var() as usize;
                if !var_recorded[bv] {
                    var_recorded[bv] = true;
                    let col = self.map.bin_to_col(m.bin_var());
                    let negated = m.val() != rep.val();
                    res.equivalences.push(BinaryEquivalence {
                        col,
                        target: rep_col,
                        negated,
                    });
                }
            }
        }

        // Step 2: Bounded BFS from each literal to discover forced literals (`u => !u`)
        // and add transitive edges up to `max_edges_per_lit`.
        let mut visited = vec![0u32; n_lits];
        let mut stamp = 0u32;
        let mut queue = Vec::with_capacity(64);
        let mut new_edges: Vec<(Literal, Literal)> = Vec::new();
        let mut newly_forced: Vec<Literal> = Vec::new();

        for u_idx in 0..n_lits {
            let u = Literal::from_raw(u_idx as u32);
            if self.forced[u.neg().index()] {
                // u is already known to be false.
                continue;
            }
            if self.adj[u_idx].is_empty() {
                continue;
            }
            stamp += 1;
            match self.propagate_literal(u, &mut visited, stamp, &mut queue) {
                Err(_) => {
                    // u implies a contradiction => !u is globally forced!
                    newly_forced.push(u.neg());
                }
                Ok(()) => {
                    if max_edges_per_lit > 0 {
                        let cur_deg = self.adj[u_idx].len();
                        let budget = max_edges_per_lit.saturating_sub(cur_deg);
                        let mut added = 0;
                        for &v in &queue[1..] {
                            if added >= budget {
                                break;
                            }
                            if v == u.neg() {
                                newly_forced.push(u.neg());
                                break;
                            }
                            if !self.has_implication(u, v) {
                                new_edges.push((u, v));
                                added += 1;
                            }
                        }
                    }
                }
            }
        }

        for lit in newly_forced {
            self.mark_forced(lit);
        }
        for (u, v) in new_edges {
            if self.add_implication(u, v) {
                res.edges_added += 1;
            }
        }

        // Propagate all forced literals forward so every literal implied by a forced literal
        // is also marked forced.
        let mut f_queue = self.forced_literals();
        let mut f_head = 0;
        while f_head < f_queue.len() {
            let cur = f_queue[f_head];
            f_head += 1;
            let targets = self.adj[cur.index()].clone();
            for nxt in targets {
                if self.forced[nxt.neg().index()] {
                    self.infeasible = true;
                    res.infeasible = true;
                    return res;
                }
                if !self.forced[nxt.index()] {
                    self.forced[nxt.index()] = true;
                    f_queue.push(nxt);
                }
            }
        }

        res.infeasible = self.infeasible;
        res.forced_literals = self.forced_literals();
        res
    }

    /// Iterative Tarjan's SCC algorithm (no recursion stack overflow even on 100k literals).
    fn tarjan_scc(&self) -> (Vec<usize>, usize) {
        let n = self.n_literals();
        let mut index = vec![u32::MAX; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n.min(1024));
        let mut call_stack: Vec<(usize, usize)> = Vec::with_capacity(n.min(1024));
        let mut comp_id = vec![0usize; n];
        let mut next_index = 0u32;
        let mut n_comps = 0usize;

        for start in 0..n {
            if index[start] != u32::MAX {
                continue;
            }
            index[start] = next_index;
            lowlink[start] = next_index;
            next_index += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            call_stack.push((start, 0));

            while let Some((v, edge_pos)) = call_stack.last_mut() {
                let v_node = *v;
                if *edge_pos < self.adj[v_node].len() {
                    let w = self.adj[v_node][*edge_pos].index();
                    *edge_pos += 1;
                    if index[w] == u32::MAX {
                        index[w] = next_index;
                        lowlink[w] = next_index;
                        next_index += 1;
                        tarjan_stack.push(w);
                        on_stack[w] = true;
                        call_stack.push((w, 0));
                    } else if on_stack[w] {
                        if index[w] < lowlink[v_node] {
                            lowlink[v_node] = index[w];
                        }
                    }
                } else {
                    if lowlink[v_node] == index[v_node] {
                        loop {
                            let w = tarjan_stack.pop().unwrap();
                            on_stack[w] = false;
                            comp_id[w] = n_comps;
                            if w == v_node {
                                break;
                            }
                        }
                        n_comps += 1;
                    }
                    call_stack.pop();
                    if let Some((parent, _)) = call_stack.last() {
                        if lowlink[v_node] < lowlink[*parent] {
                            lowlink[*parent] = lowlink[v_node];
                        }
                    }
                }
            }
        }
        (comp_id, n_comps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_encoding_and_negation() {
        for b in 0..10u32 {
            let l0 = Literal::new(b, false);
            let l1 = Literal::new(b, true);
            assert_eq!(l0.bin_var(), b);
            assert_eq!(l1.bin_var(), b);
            assert!(!l0.val());
            assert!(l1.val());
            assert_eq!(l0.neg(), l1);
            assert_eq!(l1.neg(), l0);
            assert_eq!(l0.val_f64(), 0.0);
            assert_eq!(l1.val_f64(), 1.0);
        }
    }

    #[test]
    fn implication_contrapositive_scc_and_forced_literal() {
        let map = BinaryMap::from_binary_cols(4, &[0, 1, 2, 3]);
        let mut g = ImplicationGraph::new(map);
        let x0_1 = Literal::new(0, true);
        let x1_1 = Literal::new(1, true);
        let x2_0 = Literal::new(2, false);
        let x3_1 = Literal::new(3, true);

        // Cycle: x0=1 => x1=1 => x2=0 => x0=1 (equivalences: x1=x0, x2=1-x0).
        g.add_implication(x0_1, x1_1);
        g.add_implication(x1_1, x2_0);
        g.add_implication(x2_0, x0_1);

        // Contradiction for x3=1: x3=1 => x0=1 and x3=1 => x0=0 => forces x3=0.
        g.add_implication(x3_1, x0_1);
        g.add_implication(x3_1, x0_1.neg());

        let res = g.transitive_closure(32);
        assert!(!res.infeasible);
        assert!(g.is_forced(Literal::new(3, false)));
        assert!(!g.is_forced(x3_1));

        // Check equivalences detected.
        assert!(res.equivalences.contains(&BinaryEquivalence {
            col: 1,
            target: 0,
            negated: false,
        }));
        assert!(res.equivalences.contains(&BinaryEquivalence {
            col: 2,
            target: 0,
            negated: true,
        }));

        // Check CSR export agrees.
        let csr = g.to_csr();
        assert!(csr.implied_by(x0_1).contains(&x2_0));
        assert!(csr.implied_by(x2_0.neg()).contains(&x0_1.neg()));
    }

    #[test]
    fn implication_graph_detects_2sat_infeasibility() {
        let map = BinaryMap::from_binary_cols(2, &[0, 1]);
        let mut g = ImplicationGraph::new(map);
        let x0_1 = Literal::new(0, true);
        let x0_0 = Literal::new(0, false);
        let x1_1 = Literal::new(1, true);
        let x1_0 = Literal::new(1, false);

        // x0=1 => x1=1 => x0=0 => x1=0 => x0=1 (all 4 in one SCC -> infeasible!)
        g.add_implication(x0_1, x1_1);
        g.add_implication(x1_1, x0_0);
        g.add_implication(x0_0, x1_0);
        g.add_implication(x1_0, x0_1);

        let res = g.transitive_closure(16);
        assert!(res.infeasible);
        assert!(g.is_infeasible());
    }
}
