//! Clique merging and set-packing strengthening via `nm_probing::CliqueTable::extend_cliques`.
//!
//! Whenever a maximal clique `C` of size `>= 3` strictly subsumes multiple pairwise or smaller
//! one-sided set-packing rows (including complemented binary forms such as `x_a + (1 - x_b) <= 1`
//! or `x_a + x_b >= 1`), replaces the redundant smaller rows with the single tighter clique
//! inequality `sum_{l in C} l <= 1`.
//!
//! This strictly tightens the LP relaxation and reduces row count with zero undo operations
//! needed (the integer feasible set and objective are unchanged).

use nm_core::{CoreError, CscMatrix, LpProblem, MipProblem, RowSense, Tolerances, Triplet, ZERO_TOL};
use nm_probing::{BinaryMap, CliqueConfig, CliqueTable, ImplicationGraph, Literal};

/// Configuration for clique merging and set-packing strengthening.
#[derive(Debug, Clone)]
pub struct CliqueMergeConfig {
    /// Minimum maximal clique size eligible to replace subsumed rows (must be `>= 3`).
    pub min_clique_size: usize,
    /// Maximum merged clique size inserted into the LP matrix.
    pub max_clique_size: usize,
    /// Minimum number of subsumed set-packing rows required to accept a merged clique.
    /// Default is `2` (strict row reduction).
    pub min_subsumed_rows: usize,
    /// Allow lifting a single set-packing row (`k == 1`) when the extended clique adds at most
    /// `max_single_row_extra_lits` literals (same row count, strictly tighter LP relaxation).
    pub allow_single_row_lifting: bool,
    /// Maximum extra literals allowed when lifting a single set-packing row.
    pub max_single_row_extra_lits: usize,
    /// Maximum net nnz increase allowed for a single merged clique relative to its subsumed rows.
    pub max_nnz_increase_per_merge: usize,
    /// Maximum number of merged cliques inserted per call.
    pub max_merges: usize,
    /// Whether to invoke `CliqueTable::extend_cliques` before selecting merges.
    pub run_extend_cliques: bool,
    /// Configuration passed to `CliqueTable` extraction and extension.
    pub clique_config: CliqueConfig,
    /// Numerical tolerances.
    pub tol: Tolerances,
}

impl Default for CliqueMergeConfig {
    fn default() -> Self {
        let mut clique_config = CliqueConfig::default();
        clique_config.max_lifted_cliques = 512;
        clique_config.max_pairwise_seeds = 1_024;
        clique_config.tolerances.zero = 0.0;
        Self {
            min_clique_size: 3,
            max_clique_size: 128,
            min_subsumed_rows: 2,
            allow_single_row_lifting: true,
            max_single_row_extra_lits: 6,
            max_nnz_increase_per_merge: 16,
            max_merges: 10_000,
            run_extend_cliques: true,
            clique_config,
            tol: Tolerances::default(),
        }
    }
}

/// Statistics collected by a clique merging pass.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CliqueMergeStats {
    pub infeasible: bool,
    pub set_packing_rows_found: usize,
    pub cliques_considered: usize,
    pub cliques_merged: usize,
    pub single_rows_lifted: usize,
    pub rows_subsumed: usize,
    pub net_rows_removed: usize,
}

/// Output of clique merging / set-packing strengthening.
#[derive(Debug, Clone)]
pub struct CliqueMergeResult {
    pub infeasible: bool,
    pub reduced: MipProblem,
    /// Maps each input row `r` to `Some(new_r)` if kept, or `None` if replaced by a merged clique.
    pub row_map: Vec<Option<u32>>,
    pub stats: CliqueMergeStats,
}

/// Internal representation of a one-sided binary set-packing row `sum_{l in lits} l <= 1`.
struct SetPackingRow {
    row_idx: usize,
    lits: Vec<Literal>,
}

/// Extracts a sorted literal vector if row `r` is an exact one-sided binary set-packing row
/// (`sum_{l in L} l <= 1` with `|L| >= 2`, possibly via `Ge` negation or complemented binaries).
///
/// Equality and two-sided range rows are never returned so replacing a row can never drop
/// the opposite inequality side.
fn parse_set_packing_row(
    cols: &[u32],
    vals: &[f64],
    row_lo: f64,
    row_hi: f64,
    map: &BinaryMap,
    mip: &MipProblem,
    tol: &Tolerances,
) -> Option<Vec<Literal>> {
    if cols.len() < 2 {
        return None;
    }

    // Only one-sided inequalities can be safely replaced by a stronger `<= 1` clique.
    let (sign, rhs) = match (row_lo.is_finite(), row_hi.is_finite()) {
        (false, true) => (1.0, row_hi),
        (true, false) => (-1.0, -row_lo),
        _ => return None,
    };

    let mut scale = 0.0f64;
    let mut n_neg = 0usize;
    let mut lits = Vec::with_capacity(cols.len());

    let bound_tol = 0.1 * tol.feas;
    for (&c_u32, &raw_v) in cols.iter().zip(vals.iter()) {
        if raw_v == 0.0 {
            continue;
        }
        let v = sign * raw_v;
        let abs_v = v.abs();
        // Never silently drop a tiny nonzero coefficient (could belong to an unbounded variable).
        if abs_v <= ZERO_TOL {
            return None;
        }
        let c = c_u32 as usize;
        let bin = map.col_to_bin(c_u32)?;
        // Guarantee variable bounds lie inside [0, 1] so every literal is >= 0 in the LP relaxation.
        if mip.lp.lower[c] < -bound_tol || mip.lp.upper[c] > 1.0 + bound_tol {
            return None;
        }

        if scale == 0.0 {
            scale = abs_v;
        } else if (abs_v - scale).abs() > 1e-9 * scale {
            return None;
        }

        if v > 0.0 {
            lits.push(Literal::new(bin, true));
        } else {
            lits.push(Literal::new(bin, false));
            n_neg += 1;
        }
    }

    if lits.len() < 2 || !(1e-6..=1e9).contains(&scale) {
        return None;
    }

    let normalized_rhs = rhs / scale + (n_neg as f64);
    if (normalized_rhs - 1.0).abs() > 1e-9 {
        return None;
    }

    lits.sort_unstable();
    lits.dedup();
    if lits.len() < 2 {
        return None;
    }
    for w in lits.windows(2) {
        if w[0].bin_var() == w[1].bin_var() {
            return None;
        }
    }
    Some(lits)
}

/// Standalone clique merging pass: extracts cliques from `mip`, runs `extend_cliques`,
/// and replaces strictly subsumed set-packing rows with maximal cliques.
pub fn merge_cliques(
    mip: &MipProblem,
    config: &CliqueMergeConfig,
) -> Result<CliqueMergeResult, CoreError> {
    mip.validate()?;
    let mut impl_graph = ImplicationGraph::from_mip(mip, &config.tol);
    // Force zero = 0.0 during clique extraction so tiny nonzero entries on unbounded variables
    // are never silently skipped.
    let mut extract_cfg = config.clique_config.clone();
    extract_cfg.tolerances.zero = 0.0;
    let (mut table, extract_stats) =
        CliqueTable::extract_from_mip(mip, &mut impl_graph, &extract_cfg);
    if extract_stats.infeasible || impl_graph.is_infeasible() {
        return Ok(CliqueMergeResult {
            infeasible: true,
            reduced: mip.clone(),
            row_map: (0..mip.n_rows()).map(|i| Some(i as u32)).collect(),
            stats: CliqueMergeStats {
                infeasible: true,
                ..CliqueMergeStats::default()
            },
        });
    }
    merge_cliques_with_table(mip, &mut table, &impl_graph, config)
}

/// Runs clique merging using a pre-populated `CliqueTable` and `ImplicationGraph`
/// (e.g. produced by `nm_probing::probe_problem` in the same column space).
pub fn merge_cliques_with_table(
    mip: &MipProblem,
    clique_table: &mut CliqueTable,
    impl_graph: &ImplicationGraph,
    config: &CliqueMergeConfig,
) -> Result<CliqueMergeResult, CoreError> {
    mip.validate()?;
    let m = mip.n_rows();
    let n = mip.n_cols();
    if clique_table.binary_map().n_cols != n {
        return Err(CoreError::DimensionMismatch {
            context: "merge_cliques_with_table::clique_table",
            expected: n,
            actual: clique_table.binary_map().n_cols,
        });
    }
    if impl_graph.binary_map().n_cols != n {
        return Err(CoreError::DimensionMismatch {
            context: "merge_cliques_with_table::impl_graph",
            expected: n,
            actual: impl_graph.binary_map().n_cols,
        });
    }
    let mut stats = CliqueMergeStats::default();

    if impl_graph.is_infeasible() {
        stats.infeasible = true;
        return Ok(CliqueMergeResult {
            infeasible: true,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    if clique_table.n_binaries() == 0 || m == 0 {
        return Ok(CliqueMergeResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    let csr_owned;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            csr_owned = mip.lp.csc.to_csr();
            &csr_owned
        }
    };

    let n_lits = clique_table.n_literals();
    let min_clique_size = config.min_clique_size.max(3);

    // 1. Identify all one-sided set-packing rows BEFORE extending cliques so instances with
    //    no mergeable set-packing rows avoid unnecessary clique graph extension work.
    let mut sp_rows: Vec<SetPackingRow> = Vec::new();
    let mut lit_to_sp: Vec<Vec<u32>> = vec![Vec::new(); n_lits];

    {
        let map = clique_table.binary_map();
        for r in 0..m {
            let (cols, vals) = csr.row(r);
            let (row_lo, row_hi) = mip.lp.row_bounds(r);
            if let Some(lits) =
                parse_set_packing_row(cols, vals, row_lo, row_hi, map, mip, &config.tol)
            {
                let sp_id = sp_rows.len() as u32;
                for &lit in &lits {
                    lit_to_sp[lit.index()].push(sp_id);
                }
                sp_rows.push(SetPackingRow { row_idx: r, lits });
            }
        }
    }
    stats.set_packing_rows_found = sp_rows.len();

    if sp_rows.is_empty()
        || (sp_rows.len() < config.min_subsumed_rows.max(2) && !config.allow_single_row_lifting)
    {
        return Ok(CliqueMergeResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    if config.run_extend_cliques {
        let mut ext_cfg = config.clique_config.clone();
        // Scale extension work proportionally when very few set-packing rows exist.
        ext_cfg.max_lifted_cliques = ext_cfg
            .max_lifted_cliques
            .min(sp_rows.len().saturating_mul(8).max(32));
        ext_cfg.max_pairwise_seeds = ext_cfg
            .max_pairwise_seeds
            .min(sp_rows.len().saturating_mul(16).max(64));
        clique_table.extend_cliques(impl_graph, &ext_cfg);
    }

    let map = clique_table.binary_map();
    if clique_table.n_cliques() == 0 {
        return Ok(CliqueMergeResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    // 2. For each maximal clique of size >= min_clique_size, find all strictly subsumed
    //    set-packing rows using timestamped literal hit counting.
    let n_sp = sp_rows.len();
    let mut hit_count = vec![0u32; n_sp];
    let mut hit_stamp = vec![0u32; n_sp];
    let mut touched_sp: Vec<u32> = Vec::with_capacity(64);
    let mut stamp = 0u32;

    struct MergeCandidate {
        clique_id: usize,
        clique_len: usize,
        subsumed_sp: Vec<u32>,
        subsumed_nnz: usize,
    }

    let mut candidates: Vec<MergeCandidate> = Vec::new();
    let min_req_subsumed = if config.allow_single_row_lifting {
        1
    } else {
        config.min_subsumed_rows.max(2)
    };

    for cid in 0..clique_table.n_cliques() {
        let cl = clique_table.clique(cid);
        if cl.len() < min_clique_size || cl.len() > config.max_clique_size {
            continue;
        }
        // Verify every literal's column has safe [0, 1] binary bounds so `sum_{l in C} l <= 1`
        // strictly dominates every subset row even in the LP relaxation.
        let bound_tol = 0.1 * config.tol.feas;
        let mut all_valid_bin = true;
        for &lit in cl {
            let (col, _) = map.lit_to_col_val(lit);
            let cu = col as usize;
            if cu >= n
                || !mip.var_types[cu].is_integral()
                || mip.lp.lower[cu] < -bound_tol
                || mip.lp.upper[cu] > 1.0 + bound_tol
            {
                all_valid_bin = false;
                break;
            }
        }
        if !all_valid_bin {
            continue;
        }
        stats.cliques_considered += 1;

        stamp += 1;
        touched_sp.clear();
        for &lit in cl {
            for &sp_id in &lit_to_sp[lit.index()] {
                let idx = sp_id as usize;
                if hit_stamp[idx] != stamp {
                    hit_stamp[idx] = stamp;
                    hit_count[idx] = 1;
                    touched_sp.push(sp_id);
                } else {
                    hit_count[idx] += 1;
                }
            }
        }

        let mut subsumed_sp = Vec::new();
        let mut subsumed_nnz = 0usize;
        for &sp_id in &touched_sp {
            let sp = &sp_rows[sp_id as usize];
            if hit_count[sp_id as usize] as usize == sp.lits.len() && sp.lits.len() < cl.len() {
                subsumed_sp.push(sp_id);
                subsumed_nnz += sp.lits.len();
            }
        }

        if subsumed_sp.len() >= min_req_subsumed {
            candidates.push(MergeCandidate {
                clique_id: cid,
                clique_len: cl.len(),
                subsumed_sp,
                subsumed_nnz,
            });
        }
    }

    if candidates.is_empty() {
        return Ok(CliqueMergeResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    // 3. Greedily select high-impact merges: prioritize most subsumed rows, best nnz savings,
    //    then largest clique size.
    candidates.sort_unstable_by(|a, b| {
        b.subsumed_sp
            .len()
            .cmp(&a.subsumed_sp.len())
            .then_with(|| {
                let save_a = a.subsumed_nnz as isize - a.clique_len as isize;
                let save_b = b.subsumed_nnz as isize - b.clique_len as isize;
                save_b.cmp(&save_a)
            })
            .then_with(|| b.clique_len.cmp(&a.clique_len))
            .then_with(|| a.clique_id.cmp(&b.clique_id))
    });

    let mut sp_covered = vec![false; n_sp];
    let mut row_removed = vec![false; m];
    let mut added_cliques: Vec<usize> = Vec::new();

    for cand in &candidates {
        if added_cliques.len() >= config.max_merges {
            break;
        }
        let mut fresh_count = 0usize;
        let mut fresh_nnz = 0usize;
        let mut max_fresh_len = 0usize;
        for &sp_id in &cand.subsumed_sp {
            if !sp_covered[sp_id as usize] {
                let len = sp_rows[sp_id as usize].lits.len();
                fresh_count += 1;
                fresh_nnz += len;
                if len > max_fresh_len {
                    max_fresh_len = len;
                }
            }
        }
        if fresh_count == 0 {
            continue;
        }

        let accept = if fresh_count >= config.min_subsumed_rows.max(2) {
            cand.clique_len <= fresh_nnz + config.max_nnz_increase_per_merge
        } else if config.allow_single_row_lifting && fresh_count == 1 {
            cand.clique_len <= max_fresh_len + config.max_single_row_extra_lits
                && cand.clique_len <= fresh_nnz + config.max_nnz_increase_per_merge
        } else {
            false
        };

        if !accept {
            continue;
        }

        for &sp_id in &cand.subsumed_sp {
            if !sp_covered[sp_id as usize] {
                sp_covered[sp_id as usize] = true;
                row_removed[sp_rows[sp_id as usize].row_idx] = true;
                stats.rows_subsumed += 1;
            }
        }
        if fresh_count == 1 {
            stats.single_rows_lifted += 1;
        } else {
            stats.cliques_merged += 1;
        }
        added_cliques.push(cand.clique_id);
    }

    if added_cliques.is_empty() {
        return Ok(CliqueMergeResult {
            infeasible: false,
            reduced: mip.clone(),
            row_map: (0..m).map(|i| Some(i as u32)).collect(),
            stats,
        });
    }

    stats.net_rows_removed = stats.rows_subsumed.saturating_sub(added_cliques.len());

    // 4. Clamp any participating binary variables to exact [0.0, 1.0] bounds (safe since integral)
    //    and rebuild the reduced MipProblem with subsumed rows replaced by merged cliques.
    let mut new_lower = mip.lp.lower.clone();
    let mut new_upper = mip.lp.upper.clone();
    for &cid in &added_cliques {
        for &lit in clique_table.clique(cid) {
            let (col, _) = map.lit_to_col_val(lit);
            let cu = col as usize;
            new_lower[cu] = new_lower[cu].max(0.0);
            new_upper[cu] = new_upper[cu].min(1.0);
        }
    }

    let mut row_map: Vec<Option<u32>> = vec![None; m];
    let est_rows = m - stats.rows_subsumed + added_cliques.len();
    let mut new_row_sense = Vec::with_capacity(est_rows);
    let mut new_rhs = Vec::with_capacity(est_rows);
    let mut new_range_val = Vec::with_capacity(est_rows);
    let has_row_names = !mip.lp.row_names.is_empty();
    let mut new_row_names = if has_row_names {
        Vec::with_capacity(est_rows)
    } else {
        Vec::new()
    };
    let mut triplets = Vec::with_capacity(mip.nnz());

    // Copy unremoved original rows.
    for r in 0..m {
        if row_removed[r] {
            continue;
        }
        let new_r = new_row_sense.len() as u32;
        row_map[r] = Some(new_r);
        let (cols, vals) = csr.row(r);
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if v != 0.0 {
                triplets.push(Triplet::new(new_r, c, v));
            }
        }
        new_row_sense.push(mip.lp.row_sense[r]);
        new_rhs.push(mip.lp.rhs[r]);
        new_range_val.push(mip.lp.range_val[r]);
        if has_row_names {
            new_row_names.push(mip.lp.row_names[r].clone());
        }
    }

    // Append merged maximal clique rows: sum_{pos} x_j - sum_{neg} x_j <= 1 - n_neg.
    for (idx, &cid) in added_cliques.iter().enumerate() {
        let new_r = new_row_sense.len() as u32;
        let cl = clique_table.clique(cid);
        let mut rhs = 1.0f64;
        for &lit in cl {
            let (col, val) = map.lit_to_col_val(lit);
            if val {
                triplets.push(Triplet::new(new_r, col, 1.0));
            } else {
                triplets.push(Triplet::new(new_r, col, -1.0));
                rhs -= 1.0;
            }
        }
        new_row_sense.push(RowSense::Le);
        new_rhs.push(rhs);
        new_range_val.push(0.0);
        if has_row_names {
            new_row_names.push(format!("clq_merge_{idx}"));
        }
    }

    let n_new_rows = new_row_sense.len();
    let csc = CscMatrix::from_triplets(n_new_rows, n, &triplets)?;
    let lp = LpProblem {
        name: mip.lp.name.clone(),
        sense: mip.lp.sense,
        obj_offset: mip.lp.obj_offset,
        obj: mip.lp.obj.clone(),
        lower: new_lower,
        upper: new_upper,
        row_sense: new_row_sense,
        rhs: new_rhs,
        range_val: new_range_val,
        csc,
        csr: None,
        col_names: mip.lp.col_names.clone(),
        row_names: new_row_names,
    };
    let reduced = MipProblem::new(lp, mip.var_types.clone())?;

    Ok(CliqueMergeResult {
        infeasible: false,
        reduced,
        row_map,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{Sense, VarType};

    #[test]
    fn merges_k4_pairwise_set_packing_rows_into_single_tighter_clique() {
        // 6 pairwise rows among x0, x1, x2, x3:
        // x_i + x_j <= 1 for all 0 <= i < j < 4.
        // LP relaxation of pairwise rows allows x = (0.5, 0.5, 0.5, 0.5) -> max sum = 2.0.
        // Merged clique x0 + x1 + x2 + x3 <= 1 cuts LP relaxation to max sum = 1.0 and 1 row!
        let mut triplets = Vec::new();
        let mut r = 0u32;
        for i in 0..4u32 {
            for j in (i + 1)..4u32 {
                triplets.push(Triplet::new(r, i, 1.0));
                triplets.push(Triplet::new(r, j, 1.0));
                r += 1;
            }
        }
        let lp = LpProblem {
            name: "k4_packing".into(),
            sense: Sense::Max,
            obj_offset: 0.0,
            obj: vec![1.0; 4],
            lower: vec![0.0; 4],
            upper: vec![1.0; 4],
            row_sense: vec![RowSense::Le; 6],
            rhs: vec![1.0; 6],
            range_val: vec![0.0; 6],
            csc: CscMatrix::from_triplets(6, 4, &triplets).unwrap(),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();

        let res = merge_cliques(&mip, &CliqueMergeConfig::default()).unwrap();
        assert!(!res.infeasible);
        assert_eq!(res.stats.cliques_merged, 1);
        assert_eq!(res.stats.rows_subsumed, 6);
        assert_eq!(res.stats.net_rows_removed, 5);
        assert_eq!(res.reduced.n_rows(), 1);
        assert_eq!(res.reduced.nnz(), 4);

        // Verify fractional point (0.5, 0.5, 0.5, 0.5) is now cut off!
        let acts = res.reduced.lp.eval_row_activities(&[0.5, 0.5, 0.5, 0.5]);
        assert!(acts[0] > 1.0 + 1e-6);
    }

    #[test]
    fn handles_complemented_and_ge_set_packing_rows_without_dropping_eq() {
        // Complemented triangle on {x0=1, x1=1, x2=0}:
        // r0: x0 + x1 <= 1
        // r1: x0 - x2 <= 0      <=> x0 + (1 - x2) <= 1
        // r2: -x1 + x2 >= 0     <=> x1 + (1 - x2) <= 1
        // r3: x0 + x3 == 1      (Eq row must NOT be dropped!)
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 2, -1.0),
            Triplet::new(2, 1, -1.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(3, 0, 1.0),
            Triplet::new(3, 3, 1.0),
        ];
        let lp = LpProblem {
            name: "comp_triangle".into(),
            sense: Sense::Max,
            obj_offset: 0.0,
            obj: vec![1.0, 1.0, -1.0, 0.0],
            lower: vec![0.0; 4],
            upper: vec![1.0; 4],
            row_sense: vec![RowSense::Le, RowSense::Le, RowSense::Ge, RowSense::Eq],
            rhs: vec![1.0, 0.0, 0.0, 1.0],
            range_val: vec![0.0; 4],
            csc: CscMatrix::from_triplets(4, 4, &triplets).unwrap(),
            csr: None,
            col_names: vec![],
            row_names: vec![],
        };
        let mip = MipProblem::new(lp, vec![VarType::Binary; 4]).unwrap();

        let res = merge_cliques(&mip, &CliqueMergeConfig::default()).unwrap();
        assert!(!res.infeasible);
        assert_eq!(res.stats.rows_subsumed, 3);
        assert_eq!(res.reduced.n_rows(), 2); // 1 surviving Eq row + 1 merged clique row
        assert!(res.row_map[3].is_some());
    }
}
