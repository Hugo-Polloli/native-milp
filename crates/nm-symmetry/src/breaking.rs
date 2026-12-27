//! Static symmetry-breaking cuts (pure lex chains, packing/partitioning orbitopes,
//! and general column-lex inequalities) and dynamic orbital fixing (Ostrowski et al. 2011).

use std::collections::{HashMap, HashSet};

use nm_core::{CsrMatrix, Cut, CutKind, MipProblem, RowSense, VarType};

use crate::automorphism::{
    find_automorphisms, verify_automorphism, Automorphism, SymmetryGroup, UnionFind,
};
use crate::graph::BipartiteSymGraph;
use crate::SymmetryConfig;

/// Configuration for static symmetry-breaking cut generation.
#[derive(Debug, Clone)]
pub struct BreakingConfig {
    /// Tolerance for numerical coefficient comparisons.
    pub coeff_tol: f64,
    /// Maximum total static symmetry-breaking cuts to emit.
    pub max_total_cuts: usize,
    /// Maximum number of nonzeros in a single shifted-column orbitope inequality.
    pub max_sci_nnz: usize,
    /// Maximum prefix rows used for binary-weighted column-lex cuts on non-packing matrices
    /// (capped <= 12 to keep coefficient dynamic range <= 2048).
    pub max_general_lex_rows: usize,
    /// Maximum involutions kept during bounded conjugation expansion.
    pub max_expanded_involutions: usize,
}

impl Default for BreakingConfig {
    fn default() -> Self {
        Self {
            coeff_tol: 1e-12,
            max_total_cuts: 4096,
            max_sci_nnz: 64,
            max_general_lex_rows: 10,
            max_expanded_involutions: 1024,
        }
    }
}

/// A pure symmetric variable component `vars = [v_0 < v_1 < ... < v_{k-1}]` where every
/// transposition `(v_a <-> v_b)` fixing all variables outside `vars` is a verified MILP
/// automorphism (so `S_k` acts independently on `vars`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PureSymmetricComponent {
    pub vars: Vec<u32>,
}

/// A detected `p x q` variable matrix `cols` (`q >= 2` columns, each of length `p >= 2`)
/// such that the full symmetric group `S_q` permutes the `q` columns while fixing every
/// variable outside the matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnOrbitope {
    /// `cols[c][r]` is the variable index at row `r`, column `c`.
    pub cols: Vec<Vec<u32>>,
    /// Indices `r in 0..p` of rows verified to be binary packing/partitioning rows
    /// (`sum_c x_{cols[c][r]} <= 1`).
    pub packing_rows: Vec<usize>,
    /// Indices `r in 0..p` of remaining binary rows (not verified packing).
    pub other_binary_rows: Vec<usize>,
}

impl ColumnOrbitope {
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.cols.len()
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.cols.first().map_or(0, |c| c.len())
    }

    #[inline]
    pub fn is_packing_orbitope(&self) -> bool {
        !self.packing_rows.is_empty()
    }
}

/// Complete static symmetry-breaking plan with disjoint, simultaneously valid components.
#[derive(Debug, Clone, Default)]
pub struct StaticBreakingPlan {
    /// Disjoint pure single-variable transposition components (`S_k`).
    pub pure_components: Vec<PureSymmetricComponent>,
    /// Disjoint multi-row column-symmetry orbitopes (`S_q`).
    pub orbitopes: Vec<ColumnOrbitope>,
    /// Variables fixed to 0 by upper-triangle packing-orbitope conditions (`M_pack[r, c] = 0, c > r`).
    /// These are also emitted as `x_j <= 0` cuts inside `cuts`.
    pub fixed_zeros: Vec<u32>,
    /// Globally valid static symmetry-breaking cuts (`CutKind::Conflict`, canonical `Le` form).
    pub cuts: Vec<Cut>,
}

/// Expands verified column involutions via bounded conjugation `h o g o h^{-1}` with
/// verified generators `h`, recovering full spanning sets of transpositions even when
/// generators include longer cycles or scrambled variable indices.
fn expand_verified_involutions(
    mip: &MipProblem,
    generators: &[Automorphism],
    tol: f64,
    max_involutions: usize,
) -> Vec<Automorphism> {
    let mut seen: HashSet<Vec<(u32, u32)>> = HashSet::new();
    let mut invols: Vec<Automorphism> = Vec::new();

    for g in generators {
        if g.is_col_involution() && seen.insert(g.col_support.clone()) {
            invols.push(g.clone());
            if invols.len() >= max_involutions {
                return invols;
            }
        }
    }

    // Also check squares / half-powers of even-order generators (e.g. a 4-cycle squared is an involution).
    for g in generators {
        if g.is_col_involution() {
            continue;
        }
        let g2 = g.compose(g);
        if g2.is_col_involution()
            && !seen.contains(&g2.col_support)
            && verify_automorphism(mip, &g2, tol)
        {
            seen.insert(g2.col_support.clone());
            invols.push(g2);
            if invols.len() >= max_involutions {
                return invols;
            }
        }
    }

    // BFS conjugation closure: conjugate discovered involutions by all generators.
    let mut head = 0usize;
    while head < invols.len() && invols.len() < max_involutions {
        let base = invols[head].clone();
        head += 1;
        for h in generators {
            let conj = base.conjugate_by(h);
            if conj.is_col_involution()
                && !seen.contains(&conj.col_support)
                && verify_automorphism(mip, &conj, tol)
            {
                seen.insert(conj.col_support.clone());
                invols.push(conj);
                if invols.len() >= max_involutions {
                    break;
                }
            }
        }
    }

    invols
}

/// Generates a globally valid, simultaneously sound static symmetry-breaking plan
/// from verified symmetry generators.
///
/// Soundness guarantees:
/// 1. Every pure component `C` has full `S_k` acting strictly on `C` and fixing all variables outside `C`.
/// 2. Every column orbitope `M` has full `S_q` acting strictly on columns of `M` and fixing all variables outside `M`.
/// 3. All accepted components and orbitopes have **pairwise disjoint** variable supports, so their
///    direct product is a subgroup of `Aut(MIP)` and all emitted cuts preserve at least one exact optimum!
pub fn generate_static_breaking(
    mip: &MipProblem,
    group: &SymmetryGroup,
    config: &BreakingConfig,
) -> StaticBreakingPlan {
    let mut plan = StaticBreakingPlan::default();
    if !group.has_symmetry() || mip.n_cols() <= 1 {
        return plan;
    }

    let n_cols = mip.n_cols();
    let invols = expand_verified_involutions(
        mip,
        &group.generators,
        config.coeff_tol,
        config.max_expanded_involutions,
    );
    if invols.is_empty() {
        return plan;
    }

    // Build canonical CSR once for verifying packing/partitioning rows.
    let csr_owned: Option<CsrMatrix> = match mip.lp.csr() {
        Some(c)
            if c.is_sorted_and_unique()
                && c.nnz() == mip.lp.csc.nnz()
                && !c.values.iter().any(|&v| v == 0.0) =>
        {
            None
        }
        _ => {
            let mut csc = mip.lp.csc.clone();
            if !csc.is_sorted_and_unique() || csc.values.iter().any(|&v| v == 0.0) {
                csc.sort_and_dedup(0.0);
            }
            Some(csc.to_csr())
        }
    };
    let csr: &CsrMatrix = match (&csr_owned, mip.lp.csr()) {
        (Some(c), _) => c,
        (None, Some(existing)) => existing,
        (None, None) => unreachable!(),
    };

    // Track which variables are already claimed by an accepted static-breaking component.
    let mut claimed = vec![false; n_cols];

    // 1. Detect pure single-variable transposition components (S_k on single vars).
    let mut pure_uf = UnionFind::new(n_cols);
    let mut has_pure = false;
    for inv in &invols {
        if let Some((u, v)) = inv.as_pure_col_transposition() {
            // Focus on integral (Binary/Integer) variables for MILP symmetry breaking.
            if mip.var_types[u as usize].is_integral() && mip.var_types[v as usize].is_integral() {
                pure_uf.union(u, v);
                has_pure = true;
            }
        }
    }
    if has_pure {
        for comp in pure_uf.non_trivial_orbits() {
            for &v in &comp {
                claimed[v as usize] = true;
            }
            plan.pure_components
                .push(PureSymmetricComponent { vars: comp });
        }
    }

    // 2. Detect multi-row column-symmetry orbitopes (p >= 2, q >= 2) from multi-cycle involutions.
    let mut multi_invols: Vec<Vec<(u32, u32)>> = Vec::new();
    for inv in &invols {
        if inv.col_support.len() >= 4 {
            // Extract canonical 2-cycles (a < b).
            let mut pairs: Vec<(u32, u32)> = Vec::with_capacity(inv.col_support.len() / 2);
            for &(a, b) in &inv.col_support {
                if a < b {
                    pairs.push((a, b));
                }
            }
            if pairs.len() >= 2 {
                multi_invols.push(pairs);
            }
        }
    }

    // Sort multi-involutions deterministically by (cycle_count, pairs).
    multi_invols.sort_unstable();
    multi_invols.dedup();

    // Greedily stitch candidate S_q column matrices from multi-involutions of equal cycle count p.
    // Group indices by p = pairs.len().
    let mut by_p: HashMap<usize, Vec<usize>> = HashMap::new();
    for (idx, pairs) in multi_invols.iter().enumerate() {
        by_p.entry(pairs.len()).or_default().push(idx);
    }
    let mut p_keys: Vec<usize> = by_p.keys().copied().collect();
    p_keys.sort_unstable();

    let mut candidate_matrices: Vec<Vec<Vec<u32>>> = Vec::new();
    for p in p_keys {
        let idxs = &by_p[&p];
        let mut used_in_p = vec![false; idxs.len()];

        for pos_i in 0..idxs.len() {
            if used_in_p[pos_i] {
                continue;
            }
            let seed = &multi_invols[idxs[pos_i]];
            // Skip if any variable in seed is already claimed by pure components.
            if seed
                .iter()
                .any(|&(a, b)| claimed[a as usize] || claimed[b as usize])
            {
                continue;
            }

            // Build lookup for seed's involution map.
            let mut seed_map: HashMap<u32, u32> = HashMap::with_capacity(2 * p);
            for &(a, b) in seed {
                seed_map.insert(a, b);
                seed_map.insert(b, a);
            }

            // Try to find a partner p-involution `h` whose support intersects `seed` in
            // exactly one endpoint per 2-cycle of `seed` and one per 2-cycle of `h`.
            // This uniquely orients the true column alignment (C_0, C_1, C_2) even when
            // variable indices are arbitrarily scrambled!
            let mut cols: Vec<Vec<u32>> = Vec::new();
            let mut partner_pos: Option<usize> = None;

            for pos_j in (pos_i + 1)..idxs.len() {
                if used_in_p[pos_j] {
                    continue;
                }
                let cand = &multi_invols[idxs[pos_j]];
                if cand
                    .iter()
                    .any(|&(a, b)| claimed[a as usize] || claimed[b as usize])
                {
                    continue;
                }
                let mut shared: Vec<(u32, u32)> = Vec::with_capacity(p); // (c1_var, c2_var)
                let mut ok = true;
                for &(a, b) in cand {
                    let a_in = seed_map.contains_key(&a);
                    let b_in = seed_map.contains_key(&b);
                    match (a_in, b_in) {
                        (true, false) => shared.push((a, b)),
                        (false, true) => shared.push((b, a)),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok || shared.len() != p {
                    continue;
                }
                // Verify `shared` hits each 2-cycle of `seed` exactly once (no (v, seed(v)) both in shared).
                let shared_set: HashSet<u32> = shared.iter().map(|&(c1, _)| c1).collect();
                let hits_each_seed_cycle_once = seed
                    .iter()
                    .all(|&(a, b)| shared_set.contains(&a) ^ shared_set.contains(&b));
                if !hits_each_seed_cycle_once {
                    continue;
                }

                // Unique orientation found: C_1 = shared, C_0 = seed(C_1), C_2 = cand(C_1).
                shared.sort_unstable_by_key(|&(c1, _)| c1);
                let col1: Vec<u32> = shared.iter().map(|&(c1, _)| c1).collect();
                let col0: Vec<u32> = col1.iter().map(|v| seed_map[v]).collect();
                let col2: Vec<u32> = shared.iter().map(|&(_, c2)| c2).collect();
                cols.push(col0);
                cols.push(col1);
                cols.push(col2);
                partner_pos = Some(pos_j);
                break;
            }

            if cols.is_empty() {
                // Standalone S_2 matrix (2 columns): either orientation of each 2-cycle is valid
                // because `seed` swaps cols[0][r] <-> cols[1][r] for all r.
                cols.push(seed.iter().map(|&(a, _)| a).collect());
                cols.push(seed.iter().map(|&(_, b)| b).collect());
            }

            let mut in_matrix: HashMap<u32, (usize, usize)> = HashMap::with_capacity(cols.len() * p);
            for (c_idx, col) in cols.iter().enumerate() {
                for (r_idx, &v) in col.iter().enumerate() {
                    in_matrix.insert(v, (c_idx, r_idx));
                }
            }
            used_in_p[pos_i] = true;
            if let Some(pj) = partner_pos {
                used_in_p[pj] = true;
            }

            // Iteratively attach remaining columns C_3, C_4, ... via verified p-transpositions.
            loop {
                let mut added = false;
                for pos_j in 0..idxs.len() {
                    if used_in_p[pos_j] {
                        continue;
                    }
                    let cand = &multi_invols[idxs[pos_j]];
                    // Check if cand maps one entire existing column c0 bijectively to p fresh unclaimed vars.
                    let mut target_col: Option<usize> = None;
                    let mut new_col = vec![u32::MAX; p];
                    let mut valid = true;
                    for &(a, b) in cand {
                        let a_in = in_matrix.get(&a).copied();
                        let b_in = in_matrix.get(&b).copied();
                        match (a_in, b_in) {
                            (Some((c, r)), None) => {
                                if claimed[b as usize] {
                                    valid = false;
                                    break;
                                }
                                if let Some(tc) = target_col {
                                    if tc != c {
                                        valid = false;
                                        break;
                                    }
                                } else {
                                    target_col = Some(c);
                                }
                                if new_col[r] != u32::MAX {
                                    valid = false;
                                    break;
                                }
                                new_col[r] = b;
                            }
                            (None, Some((c, r))) => {
                                if claimed[a as usize] {
                                    valid = false;
                                    break;
                                }
                                if let Some(tc) = target_col {
                                    if tc != c {
                                        valid = false;
                                        break;
                                    }
                                } else {
                                    target_col = Some(c);
                                }
                                if new_col[r] != u32::MAX {
                                    valid = false;
                                    break;
                                }
                                new_col[r] = a;
                            }
                            _ => {
                                valid = false;
                                break;
                            }
                        }
                    }

                    if valid && target_col.is_some() && !new_col.contains(&u32::MAX) {
                        let c_idx = cols.len();
                        for (r_idx, &v) in new_col.iter().enumerate() {
                            in_matrix.insert(v, (c_idx, r_idx));
                        }
                        cols.push(new_col);
                        used_in_p[pos_j] = true;
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }

            // Sort columns deterministically by their first row variable index.
            cols.sort_unstable_by_key(|c| c[0]);
            candidate_matrices.push(cols);
        }
    }

    // Score candidate matrices: prefer packing orbitopes and larger symmetric group order q.
    let mut scored: Vec<(bool, usize, usize, ColumnOrbitope)> = Vec::new();
    for cols in candidate_matrices {
        let orb = classify_orbitope(mip, csr, cols, config.coeff_tol);
        if orb.packing_rows.is_empty() && orb.other_binary_rows.is_empty() {
            continue;
        }
        let has_pack = orb.is_packing_orbitope();
        let q = orb.n_cols();
        let pack_rows = orb.packing_rows.len();
        scored.push((has_pack, q, pack_rows, orb));
    }
    // Sort descending by (has_pack, q, pack_rows), tie-breaking deterministically by first var.
    scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| b.2.cmp(&a.2))
            .then_with(|| a.3.cols[0][0].cmp(&b.3.cols[0][0]))
    });

    // Accept pairwise variable-disjoint orbitopes so all emitted cuts are simultaneously sound.
    for (_, _, _, orb) in scored {
        let mut overlaps = false;
        for col in &orb.cols {
            for &v in col {
                if claimed[v as usize] {
                    overlaps = true;
                    break;
                }
            }
            if overlaps {
                break;
            }
        }
        if overlaps {
            continue;
        }
        for col in &orb.cols {
            for &v in col {
                claimed[v as usize] = true;
            }
        }
        plan.orbitopes.push(orb);
    }

    // 3. Emit cuts for pure transposition components: x_{v_0} >= x_{v_1} >= ... >= x_{v_{k-1}}.
    for comp in &plan.pure_components {
        for w in comp.vars.windows(2) {
            if plan.cuts.len() >= config.max_total_cuts {
                break;
            }
            // x_{w[1]} - x_{w[0]} <= 0
            let cut = make_canonical_le_cut(vec![w[0], w[1]], vec![-1.0, 1.0], 0.0);
            plan.cuts.push(cut);
        }
    }

    // 4. Emit cuts for column orbitopes.
    for orb in &plan.orbitopes {
        if orb.is_packing_orbitope() {
            emit_packing_orbitope_cuts(orb, config, &mut plan.fixed_zeros, &mut plan.cuts);
        } else {
            emit_general_column_lex_cuts(orb, config, &mut plan.cuts);
        }
    }

    plan.fixed_zeros.sort_unstable();
    plan.fixed_zeros.dedup();
    plan
}

/// Classifies each row of a `p x q` column-symmetric matrix into verified binary packing rows
/// vs other binary rows.
fn classify_orbitope(
    mip: &MipProblem,
    csr: &CsrMatrix,
    cols: Vec<Vec<u32>>,
    tol: f64,
) -> ColumnOrbitope {
    let p = cols[0].len();
    let q = cols.len();
    let mut packing_rows = Vec::new();
    let mut other_binary_rows = Vec::new();
    let mut row_vars = Vec::with_capacity(q);

    for r in 0..p {
        row_vars.clear();
        let mut all_binary_01 = true;
        for c in 0..q {
            let v = cols[c][r];
            let vj = v as usize;
            if mip.var_types[vj] != VarType::Binary
                || mip.lp.lower[vj] < -tol
                || mip.lp.upper[vj] > 1.0 + tol
            {
                all_binary_01 = false;
                break;
            }
            row_vars.push(v);
        }
        if !all_binary_01 {
            continue;
        }
        if is_verified_packing_row(mip, csr, &row_vars, tol) {
            packing_rows.push(r);
        } else {
            other_binary_rows.push(r);
        }
    }

    ColumnOrbitope {
        cols,
        packing_rows,
        other_binary_rows,
    }
}

/// Verifies mathematically that some constraint row of `mip` implies
/// `sum_{v in vars} x_v <= 1` for all feasible solutions (assuming all `v in vars` are `{0, 1}`).
fn is_verified_packing_row(mip: &MipProblem, csr: &CsrMatrix, vars: &[u32], tol: f64) -> bool {
    if vars.len() < 2 {
        return false;
    }
    // Look only at constraints containing vars[0] (via CSC column of vars[0]).
    let (cand_rows, _) = mip.lp.csc.col(vars[0] as usize);
    let mut var_set: Vec<u32> = vars.to_vec();
    var_set.sort_unstable();

    for &row_u32 in cand_rows {
        let i = row_u32 as usize;
        let (r_cols, r_vals) = csr.row(i);
        if r_cols.len() < vars.len() {
            continue;
        }
        let (row_lo, row_hi) = mip.lp.row_bounds(i);

        // Check upper-bound packing: sum_{v in S} a_v x_v + sum_{k not in S} a_k x_k <= row_hi.
        if row_hi.is_finite() {
            let mut found_in_s = 0usize;
            let mut min_pos_a = f64::INFINITY;
            let mut all_pos = true;
            let mut min_other = 0.0_f64;
            let mut other_abs_sum = 0.0_f64;
            let mut other_finite = true;

            for (&c, &a) in r_cols.iter().zip(r_vals.iter()) {
                if var_set.binary_search(&c).is_ok() {
                    found_in_s += 1;
                    if a <= tol {
                        all_pos = false;
                        break;
                    }
                    min_pos_a = min_pos_a.min(a);
                } else {
                    let contrib = if a > 0.0 {
                        let lb = mip.lp.lower[c as usize];
                        if !lb.is_finite() {
                            other_finite = false;
                            break;
                        }
                        a * lb
                    } else if a < 0.0 {
                        let ub = mip.lp.upper[c as usize];
                        if !ub.is_finite() {
                            other_finite = false;
                            break;
                        }
                        a * ub
                    } else {
                        0.0
                    };
                    if !contrib.is_finite() {
                        other_finite = false;
                        break;
                    }
                    min_other += contrib;
                    other_abs_sum += contrib.abs();
                }
            }

            if all_pos && other_finite && found_in_s == vars.len() {
                let err_factor = 1e-12_f64.max((r_cols.len() as f64) * 1e-15);
                let margin = 1e-6 + err_factor * (row_hi.abs() + 2.0 * min_pos_a + other_abs_sum);
                if margin.is_finite()
                    && min_other.is_finite()
                    && 2.0 * min_pos_a + min_other > row_hi + margin
                {
                    return true;
                }
            }
        }

        // Check negated lower-bound packing: sum_{v in S} a_v x_v + ... >= row_lo with a_v < 0.
        if row_lo.is_finite() {
            let mut found_in_s = 0usize;
            let mut min_neg_mag = f64::INFINITY;
            let mut all_neg = true;
            let mut max_other = 0.0_f64;
            let mut other_abs_sum = 0.0_f64;
            let mut other_finite = true;

            for (&c, &a) in r_cols.iter().zip(r_vals.iter()) {
                if var_set.binary_search(&c).is_ok() {
                    found_in_s += 1;
                    if a >= -tol {
                        all_neg = false;
                        break;
                    }
                    min_neg_mag = min_neg_mag.min(-a);
                } else {
                    let contrib = if a > 0.0 {
                        let ub = mip.lp.upper[c as usize];
                        if !ub.is_finite() {
                            other_finite = false;
                            break;
                        }
                        a * ub
                    } else if a < 0.0 {
                        let lb = mip.lp.lower[c as usize];
                        if !lb.is_finite() {
                            other_finite = false;
                            break;
                        }
                        a * lb
                    } else {
                        0.0
                    };
                    if !contrib.is_finite() {
                        other_finite = false;
                        break;
                    }
                    max_other += contrib;
                    other_abs_sum += contrib.abs();
                }
            }

            if all_neg && other_finite && found_in_s == vars.len() {
                let err_factor = 1e-12_f64.max((r_cols.len() as f64) * 1e-15);
                let margin =
                    1e-6 + err_factor * (row_lo.abs() + 2.0 * min_neg_mag + other_abs_sum);
                if margin.is_finite()
                    && max_other.is_finite()
                    && 2.0 * min_neg_mag - max_other > -row_lo + margin
                {
                    return true;
                }
            }
        }
    }

    false
}

/// Emits Kaibel & Pfetsch (2008) packing/partitioning orbitope inequalities on `orb.packing_rows`:
/// 1. Upper-triangle zero fixings: `M_pack[r, c] <= 0` for all `0 <= r < p_pack`, `r < c < q`.
/// 2. Shifted column inequalities (SCI): `M_pack[r, c] - sum_{k = c - 1}^{r - 1} M_pack[k, c - 1] <= 0`
///    for all `1 <= c < q`, `c <= r < p_pack`, ordered from shortest (sparsest) to longest.
fn emit_packing_orbitope_cuts(
    orb: &ColumnOrbitope,
    config: &BreakingConfig,
    fixed_zeros: &mut Vec<u32>,
    cuts: &mut Vec<Cut>,
) {
    let q = orb.n_cols();
    let p_pack = orb.packing_rows.len();

    // 1. Upper-triangle zeros: M_pack[r, c] = 0 for c > r.
    for r_pos in 0..p_pack {
        let r = orb.packing_rows[r_pos];
        for c in (r_pos + 1)..q {
            let v = orb.cols[c][r];
            fixed_zeros.push(v);
            if cuts.len() < config.max_total_cuts {
                cuts.push(make_canonical_le_cut(vec![v], vec![1.0], 0.0));
            }
        }
    }

    // 2. Shifted column inequalities ordered by span `span = r_pos - c` (sparsest first!).
    let max_span = config.max_sci_nnz.saturating_sub(2);
    for span in 0..p_pack {
        if span > max_span || cuts.len() >= config.max_total_cuts {
            break;
        }
        for c in 1..q {
            let r_pos = c + span;
            if r_pos >= p_pack || cuts.len() >= config.max_total_cuts {
                break;
            }
            let r = orb.packing_rows[r_pos];
            let lhs_var = orb.cols[c][r];
            let mut indices = Vec::with_capacity(span + 2);
            let mut coeffs = Vec::with_capacity(span + 2);
            indices.push(lhs_var);
            coeffs.push(1.0);
            for k_pos in (c - 1)..r_pos {
                let k = orb.packing_rows[k_pos];
                indices.push(orb.cols[c - 1][k]);
                coeffs.push(-1.0);
            }
            cuts.push(make_canonical_le_cut(indices, coeffs, 0.0));
        }
    }
}

/// Emits sound column-lexicographic inequalities for a general (non-packing) binary orbitope:
/// - Top-row dominance: `M[r_0, c + 1] - M[r_0, c] <= 0` for all `c in 0..q-1`.
/// - Binary-weighted prefix column-lex inequalities (for `L = min(p_bin, max_general_lex_rows)`):
///   `sum_{t=0}^{L-1} 2^{L - 1 - t} (M[r_t, c + 1] - M[r_t, c]) <= 0` for all `c in 0..q-1`.
fn emit_general_column_lex_cuts(
    orb: &ColumnOrbitope,
    config: &BreakingConfig,
    cuts: &mut Vec<Cut>,
) {
    let q = orb.n_cols();
    let rows = &orb.other_binary_rows;
    if rows.is_empty() || q < 2 {
        return;
    }

    // First-row ordering: M[r0, c] >= M[r0, c+1].
    let r0 = rows[0];
    for c in 0..(q - 1) {
        if cuts.len() >= config.max_total_cuts {
            return;
        }
        let cut = make_canonical_le_cut(
            vec![orb.cols[c][r0], orb.cols[c + 1][r0]],
            vec![-1.0, 1.0],
            0.0,
        );
        cuts.push(cut);
    }

    // Multi-row exact binary-weighted lex inequality if >= 2 binary rows exist.
    let prefix_len = rows.len().min(config.max_general_lex_rows).min(12);
    if prefix_len >= 2 {
        for c in 0..(q - 1) {
            if cuts.len() >= config.max_total_cuts {
                return;
            }
            let mut indices = Vec::with_capacity(2 * prefix_len);
            let mut coeffs = Vec::with_capacity(2 * prefix_len);
            for (t, &r) in rows[..prefix_len].iter().enumerate() {
                let w = (1u64 << (prefix_len - 1 - t)) as f64;
                indices.push(orb.cols[c][r]);
                coeffs.push(-w);
                indices.push(orb.cols[c + 1][r]);
                coeffs.push(w);
            }
            cuts.push(make_canonical_le_cut(indices, coeffs, 0.0));
        }
    }
}

fn make_canonical_le_cut(indices: Vec<u32>, coeffs: Vec<f64>, rhs: f64) -> Cut {
    let mut cut = Cut::new(indices, coeffs, rhs, RowSense::Le, CutKind::Conflict);
    cut.canonicalize(0.0);
    cut
}

/// Output of dynamic orbital fixing (Ostrowski et al. 2011) at a B&B node.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OrbitalFixingResult {
    /// Sorted, deduplicated binary variable indices newly fixed to 0 at the current node.
    /// Guaranteed disjoint from both `fixed_one` and `fixed_zero`.
    pub fixed_to_zero: Vec<u32>,
    /// Number of active generators stabilizing `fixed_one` setwise.
    pub active_generators: usize,
    /// True if `fixed_one` and `fixed_zero` overlap (contradictory node state).
    pub infeasible: bool,
}

/// Dynamic Orbital Fixing engine (Ostrowski et al. 2011).
///
/// Given a B&B node's set of 1-branched binary variables `fixed_one` (`F_1`) and 0-branched
/// binary variables `fixed_zero` (`F_0`):
/// 1. Computes the subgroup `H <= G(F_1) = { g in G : g(F_1) = F_1 }` stabilizing `F_1` setwise.
/// 2. Fixes every variable `w` in the `H`-orbit of any `z in F_0` (with `w not in F_0`) to `0`.
///
/// Soundness requirement (Ostrowski et al. 2011, Theorem 3):
/// - `fixed_zero` must contain ONLY variables branched to 0 along the path from root to the
///   current node (not variables fixed by prior orbital fixings).
/// - Generators must be valid automorphisms of the problem currently being solved (do not
///   combine root generators with conflicting static symmetry-breaking cuts).
#[derive(Debug, Clone)]
pub struct OrbitalFixer {
    n_cols: usize,
    /// True for each `{0, 1}` binary column eligible for orbital fixing to 0.
    is_binary_01: Vec<bool>,
    /// Pool of verified automorphisms (original generators + optional expanded involutions).
    generators: Vec<Automorphism>,
}

impl OrbitalFixer {
    /// Creates an `OrbitalFixer` from a detected `SymmetryGroup`.
    pub fn new(group: &SymmetryGroup) -> Self {
        Self {
            n_cols: group.n_cols,
            is_binary_01: group.is_binary_01.clone(),
            generators: group.generators.clone(),
        }
    }

    /// Creates an `OrbitalFixer` enriched with bounded conjugated involutions, improving
    /// stabilizer coverage when `fixed_one` is non-empty without requiring graph re-refinement.
    pub fn with_expanded_involutions(
        mip: &MipProblem,
        group: &SymmetryGroup,
        coeff_tol: f64,
        max_extra: usize,
    ) -> Self {
        let mut gens = group.generators.clone();
        let mut seen: HashSet<Vec<(u32, u32)>> =
            gens.iter().map(|g| g.col_support.clone()).collect();
        let invols = expand_verified_involutions(mip, &group.generators, coeff_tol, max_extra);
        for inv in invols {
            if seen.insert(inv.col_support.clone()) {
                gens.push(inv);
            }
        }
        Self {
            n_cols: group.n_cols,
            is_binary_01: group.is_binary_01.clone(),
            generators: gens,
        }
    }

    #[inline]
    pub fn num_generators(&self) -> usize {
        self.generators.len()
    }

    /// Fast dynamic orbital fixing using the subset of stored verified generators that
    /// setwise stabilize `fixed_one`. Runs in `O(sum |supp(g)| + |F_1| + |F_0|)` time.
    pub fn fix(&self, fixed_one: &[u32], fixed_zero: &[u32]) -> OrbitalFixingResult {
        self.fix_with_generators(&self.generators, fixed_one, fixed_zero)
    }

    /// Computes non-trivial variable orbits under the active stabilizer generators fixing
    /// `fixed_one` setwise (useful for orbital branching).
    pub fn stabilizer_orbits(&self, fixed_one: &[u32]) -> Vec<Vec<u32>> {
        if self.generators.is_empty() {
            return Vec::new();
        }
        let mut is_one = vec![false; self.n_cols];
        for &v in fixed_one {
            if (v as usize) < self.n_cols {
                is_one[v as usize] = true;
            }
        }
        let mut uf = UnionFind::new(self.n_cols);
        for g in &self.generators {
            if stabilizes_setwise(g, &is_one) {
                for &(a, b) in &g.col_support {
                    uf.union(a, b);
                }
            }
        }
        uf.non_trivial_orbits()
    }

    /// Exact dynamic orbital fixing: re-colors `fixed_one` in the MILP bipartite graph to
    /// discover generators of the EXACT setwise stabilizer `G(F_1)`, then fixes all variables
    /// in the `G(F_1)`-orbits of `fixed_zero` to 0.
    pub fn fix_exact(
        &self,
        mip: &MipProblem,
        fixed_one: &[u32],
        fixed_zero: &[u32],
        config: &SymmetryConfig,
    ) -> OrbitalFixingResult {
        if fixed_zero.is_empty() {
            return OrbitalFixingResult::default();
        }
        if fixed_one.is_empty() {
            return self.fix(fixed_one, fixed_zero);
        }

        // Check contradiction first.
        let mut is_one = vec![false; self.n_cols];
        let mut col_tags = vec![0u32; self.n_cols];
        for &v in fixed_one {
            let idx = v as usize;
            if idx < self.n_cols {
                is_one[idx] = true;
                col_tags[idx] = 1;
            }
        }
        for &v in fixed_zero {
            let idx = v as usize;
            if idx < self.n_cols && is_one[idx] {
                return OrbitalFixingResult {
                    fixed_to_zero: Vec::new(),
                    active_generators: 0,
                    infeasible: true,
                };
            }
        }

        // Combine stored stabilizing generators with newly detected exact G(F_1) generators.
        let mut all_gens: Vec<Automorphism> = self
            .generators
            .iter()
            .filter(|g| stabilizes_setwise(g, &is_one))
            .cloned()
            .collect();

        if let Ok(graph) = BipartiteSymGraph::from_mip_with_col_tags(mip, config.coeff_tol, &col_tags)
        {
            let stab_group = find_automorphisms(&graph, mip, config);
            for g in stab_group.generators {
                // Belt-and-suspenders: confirm setwise stabilization of F_1.
                if stabilizes_setwise(&g, &is_one) {
                    all_gens.push(g);
                }
            }
        }

        self.fix_with_generators(&all_gens, fixed_one, fixed_zero)
    }

    fn fix_with_generators(
        &self,
        gens: &[Automorphism],
        fixed_one: &[u32],
        fixed_zero: &[u32],
    ) -> OrbitalFixingResult {
        let mut is_one = vec![false; self.n_cols];
        for &v in fixed_one {
            let idx = v as usize;
            if idx < self.n_cols {
                is_one[idx] = true;
            }
        }

        let mut is_zero = vec![false; self.n_cols];
        for &v in fixed_zero {
            let idx = v as usize;
            if idx < self.n_cols {
                if is_one[idx] {
                    return OrbitalFixingResult {
                        fixed_to_zero: Vec::new(),
                        active_generators: 0,
                        infeasible: true,
                    };
                }
                is_zero[idx] = true;
            }
        }

        if fixed_zero.is_empty() || gens.is_empty() {
            return OrbitalFixingResult::default();
        }

        let mut uf = UnionFind::new(self.n_cols);
        let mut active_generators = 0usize;
        let mut moved_vars: Vec<u32> = Vec::new();
        let mut seen_moved = vec![false; self.n_cols];

        for g in gens {
            if stabilizes_setwise(g, &is_one) {
                active_generators += 1;
                for &(a, b) in &g.col_support {
                    uf.union(a, b);
                    if !seen_moved[a as usize] {
                        seen_moved[a as usize] = true;
                        moved_vars.push(a);
                    }
                    if !seen_moved[b as usize] {
                        seen_moved[b as usize] = true;
                        moved_vars.push(b);
                    }
                }
            }
        }

        if active_generators == 0 {
            return OrbitalFixingResult::default();
        }

        let mut zero_roots = vec![false; self.n_cols];
        for &z in fixed_zero {
            let idx = z as usize;
            if idx < self.n_cols && self.is_binary_01[idx] {
                let r = uf.find(z) as usize;
                zero_roots[r] = true;
            }
        }

        let mut fixed_to_zero = Vec::new();
        for v in moved_vars {
            let idx = v as usize;
            if self.is_binary_01[idx]
                && !is_zero[idx]
                && !is_one[idx]
                && zero_roots[uf.find(v) as usize]
            {
                fixed_to_zero.push(v);
            }
        }
        fixed_to_zero.sort_unstable();

        OrbitalFixingResult {
            fixed_to_zero,
            active_generators,
            infeasible: false,
        }
    }
}

/// Returns true iff `g` stabilizes `set` setwise: `g(set) == set`.
///
/// Since `g` is a bijection on a finite set and fixes every `j` outside `g.col_support`,
/// `g(set) == set` iff for every `(j, img)` in `g.col_support`, `set[j] == set[img]`.
#[inline]
fn stabilizes_setwise(g: &Automorphism, set: &[bool]) -> bool {
    for &(j, img) in &g.col_support {
        if set[j as usize] != set[img as usize] {
            return false;
        }
    }
    true
}
