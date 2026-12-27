//! Local Branching (Fischetti & Lodi 2003) and Random / Constraint-Cluster Mutation LNS.
//!
//! - Local Branching adds the exact binary Hamming-distance linear inequality around incumbent `x*`:
//!   `sum_{j in B: x*_j = 1} (1 - x_j) + sum_{j in B: x*_j = 0} x_j <= k`
//!   with adaptive neighborhood radius `k` (default `10..=30`, automatically clamped for small models).
//! - Mutation LNS unfixes a connected cluster of variables sharing constraint rows with high
//!   slack tightness / dual / reduced-cost activity (or random subset), fixing all other integral
//!   variables to the incumbent.

use nm_core::{LpSolution, MipProblem, Tolerances, Xoshiro256PlusPlus};

use crate::submip::{build_compressed_sub_mip, ExtraLinearConstraint};
use crate::{
    cutoff_for_improvement, is_effective_binary, is_free_binary, is_free_integral,
    solve_and_unmap, LnsOutcome, LnsStatus, SubMipLimits, SubMipOracle,
};

/// Configuration for Local Branching LNS.
#[derive(Debug, Clone)]
pub struct LocalBranchingConfig {
    /// Minimum adaptive Hamming radius `k` (default `10`).
    pub min_radius: usize,
    /// Initial Hamming radius `k` (default `20`).
    pub initial_radius: usize,
    /// Maximum adaptive Hamming radius `k` (default `30`).
    pub max_radius: usize,
    /// Step size used when shrinking/expanding `k` after limit/infeasibility outcomes.
    pub radius_step: usize,
    /// Node budget for the sub-MIP solve.
    pub node_limit: u64,
    /// Time limit in seconds for the sub-MIP solve.
    pub time_limit_s: f64,
    /// Minimum absolute objective improvement required.
    pub min_abs_improvement: f64,
    /// Minimum relative objective improvement required for cutoff.
    pub min_rel_improvement: f64,
    /// Numerical tolerances.
    pub tol: Tolerances,
    /// Deterministic seed forwarded to the sub-MIP oracle.
    pub seed: u64,
}

impl Default for LocalBranchingConfig {
    fn default() -> Self {
        Self {
            min_radius: 10,
            initial_radius: 20,
            max_radius: 30,
            radius_step: 5,
            node_limit: 500,
            time_limit_s: 2.0,
            min_abs_improvement: 1e-6,
            min_rel_improvement: 1e-7,
            tol: Tolerances::default(),
            seed: 0x4c4f_4342_0000_0004,
        }
    }
}

/// Persistent adaptive radius state across repeated Local Branching calls.
#[derive(Debug, Clone)]
pub struct LocalBranchingState {
    pub radius: usize,
    pub calls: u64,
    pub improvements: u64,
}

impl LocalBranchingState {
    pub fn new(config: &LocalBranchingConfig) -> Self {
        let min_r = config.min_radius.max(1);
        let max_r = config.max_radius.max(min_r);
        let init_r = config.initial_radius.clamp(min_r, max_r);
        Self {
            radius: init_r,
            calls: 0,
            improvements: 0,
        }
    }

    /// Updates adaptive radius `k` based on the latest Local Branching outcome:
    /// - Improved: reset radius to `initial_radius` (intensify around new incumbent).
    /// - SubMipInfeasible: expand radius (no improving solution existed within `k`).
    /// - NodeLimit / TimeLimit: shrink radius to make the next neighborhood easier.
    pub fn update(&mut self, status: LnsStatus, config: &LocalBranchingConfig) {
        self.calls += 1;
        let min_r = config.min_radius.max(1);
        let max_r = config.max_radius.max(min_r);
        let step = config.radius_step.max(1);

        match status {
            LnsStatus::Improved => {
                self.improvements += 1;
                self.radius = config.initial_radius.clamp(min_r, max_r);
            }
            LnsStatus::SubMipInfeasible => {
                self.radius = self.radius.saturating_add(step).min(max_r);
            }
            LnsStatus::NodeLimit | LnsStatus::TimeLimit => {
                self.radius = self.radius.saturating_sub(step).max(min_r);
            }
            LnsStatus::NoImprovement | LnsStatus::Skipped => {}
        }
    }
}

/// Builds the exact Local Branching binary Hamming-distance linear constraint around `incumbent`:
/// `sum_{j in B: x*_j = 1} (1 - x_j) + sum_{j in B: x*_j = 0} x_j <= radius`,
/// equivalently:
/// `sum_{j in B: x*_j = 0} x_j - sum_{j in B: x*_j = 1} x_j <= radius - |{j in B: x*_j = 1}|`.
///
/// When `cols_subset` is `None`, all unfixed effective-binary columns in `mip` are included.
/// Returns `None` if no eligible binary columns exist.
pub fn build_binary_hamming_cut(
    mip: &MipProblem,
    incumbent: &[f64],
    cols_subset: Option<&[usize]>,
    radius: usize,
    tol: &Tolerances,
) -> Option<ExtraLinearConstraint> {
    let n = mip.n_cols();
    if incumbent.len() != n {
        return None;
    }

    let mut cols = Vec::new();
    let mut coeffs = Vec::new();
    let mut ones_count = 0usize;

    let mut consider_col = |j: usize| {
        if !is_free_binary(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol) {
            return;
        }
        let val = incumbent[j].round();
        cols.push(j);
        if val >= 0.5 {
            coeffs.push(-1.0);
            ones_count += 1;
        } else {
            coeffs.push(1.0);
        }
    };

    if let Some(subset) = cols_subset {
        for &j in subset {
            if j < n {
                consider_col(j);
            }
        }
    } else {
        for j in 0..n {
            consider_col(j);
        }
    }

    if cols.is_empty() {
        return None;
    }

    let rhs = (radius as f64) - (ones_count as f64);
    Some(ExtraLinearConstraint::le("local_branching_hamming", cols, coeffs, rhs))
}

/// Builds the diversification (reverse) Local Branching cut `Delta(x, x*) >= radius + 1`.
pub fn build_binary_diversification_cut(
    mip: &MipProblem,
    incumbent: &[f64],
    cols_subset: Option<&[usize]>,
    radius: usize,
    tol: &Tolerances,
) -> Option<ExtraLinearConstraint> {
    let le_cut = build_binary_hamming_cut(mip, incumbent, cols_subset, radius, tol)?;
    let ge_rhs = le_cut.rhs + 1.0;
    Some(ExtraLinearConstraint::ge(
        "local_branching_diversify",
        le_cut.cols,
        le_cut.coeffs,
        ge_rhs,
    ))
}

/// Computes exact binary Hamming distance between two primal vectors on `mip`.
pub fn binary_hamming_distance(
    mip: &MipProblem,
    a: &[f64],
    b: &[f64],
    tol: &Tolerances,
) -> usize {
    let mut dist = 0usize;
    for j in 0..mip.n_cols() {
        if is_effective_binary(mip.var_types[j], mip.lp.lower[j], mip.lp.upper[j], tol)
            && (a[j].round() - b[j].round()).abs() > 0.5
        {
            dist += 1;
        }
    }
    dist
}

/// Runs Local Branching around `incumbent`, updating `state` with adaptive radius feedback.
pub fn run_local_branching(
    mip: &MipProblem,
    incumbent: &[f64],
    incumbent_obj: f64,
    config: &LocalBranchingConfig,
    state: &mut LocalBranchingState,
    oracle: &mut dyn SubMipOracle,
) -> LnsOutcome {
    let n = mip.n_cols();
    if incumbent.len() != n {
        return LnsOutcome::skipped();
    }

    let free_bin_count = (0..n)
        .filter(|&j| {
            is_free_binary(
                mip.var_types[j],
                mip.lp.lower[j],
                mip.lp.upper[j],
                &config.tol,
            )
        })
        .count();

    if free_bin_count == 0 {
        return LnsOutcome::skipped();
    }

    // Clamp effective k to at least 1 and at most free_bin_count.
    // On small problems where free_bin_count <= state.radius, clamp to free_bin_count - 1
    // (when >= 2) so the Hamming cut remains nontrivial, or state.radius if already smaller.
    let effective_k = if free_bin_count > 1 && state.radius >= free_bin_count {
        free_bin_count - 1
    } else {
        state.radius.max(1).min(free_bin_count)
    };

    let cut = match build_binary_hamming_cut(mip, incumbent, None, effective_k, &config.tol) {
        Some(c) => c,
        None => return LnsOutcome::skipped(),
    };

    let fixed = vec![None; n];
    let build_res =
        build_compressed_sub_mip(mip, &fixed, &[cut], "local_branching_submip", &config.tol);
    let cutoff = cutoff_for_improvement(
        mip.lp.sense,
        incumbent_obj,
        config.min_abs_improvement,
        config.min_rel_improvement,
    );
    let limits = SubMipLimits {
        node_limit: config.node_limit,
        time_limit_s: config.time_limit_s,
        cutoff_obj: Some(cutoff),
        tol: config.tol,
        seed: config.seed.wrapping_add(state.calls),
    };

    let outcome = solve_and_unmap(
        mip,
        incumbent_obj,
        build_res,
        limits,
        oracle,
        config.min_abs_improvement,
    );
    state.update(outcome.status, config);
    outcome
}

/// Neighborhood selection strategy for Mutation LNS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MutationStrategy {
    /// Expand a connected variable-row-variable neighborhood starting from rows with high
    /// tightness (low slack), dual magnitude, and reduced-cost activity.
    ConstraintCluster,
    /// Unfix a uniform random subset of free integral variables.
    Random,
}

/// Configuration for Random / Constraint-Cluster Mutation LNS.
#[derive(Debug, Clone)]
pub struct MutationLnsConfig {
    /// Strategy for selecting which integral variables to unfix.
    pub strategy: MutationStrategy,
    /// Target fraction of free integral variables to unfix (default `0.35`).
    pub unfix_rate: f64,
    /// Minimum number of integral variables to unfix.
    pub min_unfix: usize,
    /// Maximum number of integral variables to unfix.
    pub max_unfix: usize,
    /// Node budget for the sub-MIP solve.
    pub node_limit: u64,
    /// Time limit in seconds for the sub-MIP solve.
    pub time_limit_s: f64,
    /// Minimum absolute objective improvement required.
    pub min_abs_improvement: f64,
    /// Minimum relative objective improvement required for cutoff.
    pub min_rel_improvement: f64,
    /// Numerical tolerances.
    pub tol: Tolerances,
    /// Deterministic seed forwarded to the sub-MIP oracle.
    pub seed: u64,
}

impl Default for MutationLnsConfig {
    fn default() -> Self {
        Self {
            strategy: MutationStrategy::ConstraintCluster,
            unfix_rate: 0.35,
            min_unfix: 3,
            max_unfix: 80,
            node_limit: 500,
            time_limit_s: 2.0,
            min_abs_improvement: 1e-6,
            min_rel_improvement: 1e-7,
            tol: Tolerances::default(),
            seed: 0x4d55_5441_0000_0005,
        }
    }
}

/// Selects the unfixed integral variable neighborhood for Mutation LNS.
/// Returns a boolean mask `unfix_mask` of length `mip.n_cols()` where `true` marks an integral
/// variable selected to stay FREE (all other free integral variables will be fixed to incumbent).
pub fn select_mutation_neighborhood(
    mip: &MipProblem,
    incumbent: &[f64],
    lp_sol: Option<&LpSolution>,
    config: &MutationLnsConfig,
    rng: &mut Xoshiro256PlusPlus,
) -> Vec<bool> {
    let n = mip.n_cols();
    let m = mip.n_rows();
    let mut is_free_int = vec![false; n];
    let mut free_ints: Vec<usize> = Vec::new();
    for j in 0..n {
        if !is_free_integral(
            mip.var_types[j],
            mip.lp.lower[j],
            mip.lp.upper[j],
            &config.tol,
        ) {
            continue;
        }
        is_free_int[j] = true;
        free_ints.push(j);
    }

    let mut unfix_mask = vec![false; n];
    let n_free = free_ints.len();
    if n_free == 0 {
        return unfix_mask;
    }

    let rate = config.unfix_rate.clamp(0.05, 1.0);
    let raw_target = (rate * n_free as f64).ceil() as usize;
    let min_u = config.min_unfix.max(1).min(n_free);
    let max_u = config.max_unfix.max(min_u).min(n_free);
    let target_unfix = raw_target.clamp(min_u, max_u);

    if config.strategy == MutationStrategy::Random || m == 0 {
        let mut perm = free_ints;
        rng.shuffle(&mut perm);
        for &j in perm.iter().take(target_unfix) {
            unfix_mask[j] = true;
        }
        return unfix_mask;
    }

    // Constraint-Cluster expansion:
    // 1. Ensure CSR access for fast row -> column traversal.
    let owned_csr;
    let csr = match mip.lp.csr() {
        Some(c) => c,
        None => {
            owned_csr = mip.lp.csc.to_csr();
            &owned_csr
        }
    };

    // 2. Score each variable by |reduced_cost| (when available) + |obj|.
    let mut var_priority = vec![0.0_f64; n];
    let has_rc = lp_sol
        .map(|s| s.reduced_costs.len() == n)
        .unwrap_or(false);
    for &j in &free_ints {
        let rc = if has_rc {
            lp_sol.unwrap().reduced_costs[j].abs()
        } else {
            0.0
        };
        let obj_mag = mip.lp.obj[j].abs();
        var_priority[j] = 1.0 + rc + 0.1 * obj_mag;
    }

    // 3. Score each row by slack tightness at incumbent + |dual| + mean var reduced-cost activity,
    //    mildly penalizing very dense linking rows.
    let activities = mip.lp.eval_row_activities(incumbent);
    let has_dual = lp_sol.map(|s| s.dual.len() == m).unwrap_or(false);
    let mut row_scores = vec![0.0_f64; m];
    let mut row_has_free_int = vec![false; m];

    for i in 0..m {
        let (cols, _) = csr.row(i);
        let mut free_cnt = 0usize;
        let mut rc_sum = 0.0_f64;
        for &c in cols {
            let j = c as usize;
            if is_free_int[j] {
                free_cnt += 1;
                rc_sum += var_priority[j];
            }
        }
        if free_cnt == 0 {
            continue;
        }
        row_has_free_int[i] = true;

        let (lo, hi) = mip.lp.row_bounds(i);
        let act = activities[i];
        let mut slack = f64::INFINITY;
        if lo.is_finite() {
            slack = slack.min((act - lo).abs());
        }
        if hi.is_finite() {
            slack = slack.min((hi - act).abs());
        }
        let tightness = if slack.is_finite() {
            1.0 / (1.0 + slack)
        } else {
            0.1
        };
        let dual_bonus = if has_dual {
            lp_sol.unwrap().dual[i].abs()
        } else {
            0.0
        };
        let mean_var_act = rc_sum / (free_cnt as f64);
        let density_penalty = (cols.len() as f64).max(1.0).sqrt();
        row_scores[i] = (1.0 + 3.0 * tightness + dual_bonus + mean_var_act) / density_penalty;
    }

    let mut row_visited = vec![false; m];
    let mut frontier_rows: Vec<usize> = Vec::new();
    let mut in_frontier = vec![false; m];
    let mut unfixed_count = 0usize;

    let pick_weighted_seed_row = |visited: &[bool],
                                  has_int: &[bool],
                                  scores: &[f64],
                                  rng: &mut Xoshiro256PlusPlus|
     -> Option<usize> {
        let mut total = 0.0_f64;
        for i in 0..m {
            if !visited[i] && has_int[i] && scores[i] > 0.0 {
                total += scores[i];
            }
        }
        if total <= 0.0 {
            return None;
        }
        let mut draw = rng.next_f64() * total;
        let mut last_valid = None;
        for i in 0..m {
            if !visited[i] && has_int[i] && scores[i] > 0.0 {
                last_valid = Some(i);
                draw -= scores[i];
                if draw <= 0.0 {
                    return Some(i);
                }
            }
        }
        last_valid
    };

    while unfixed_count < target_unfix {
        let next_row = if !frontier_rows.is_empty() {
            // Pick highest-scoring frontier row with small random jitter.
            let mut best_pos = 0usize;
            let mut best_val = f64::NEG_INFINITY;
            for (pos, &r) in frontier_rows.iter().enumerate() {
                let jitter = 0.85 + 0.30 * rng.next_f64();
                let val = row_scores[r] * jitter;
                if val > best_val {
                    best_val = val;
                    best_pos = pos;
                }
            }
            frontier_rows.swap_remove(best_pos)
        } else {
            match pick_weighted_seed_row(&row_visited, &row_has_free_int, &row_scores, rng) {
                Some(r) => r,
                None => break,
            }
        };

        if row_visited[next_row] {
            continue;
        }
        row_visited[next_row] = true;

        // Collect unfixed free integral variables in `next_row`, sorted by var_priority descending.
        let (cols, _) = csr.row(next_row);
        let mut candidates: Vec<usize> = cols
            .iter()
            .map(|&c| c as usize)
            .filter(|&j| is_free_int[j] && !unfix_mask[j])
            .collect();
        candidates.sort_by(|&a, &b| {
            var_priority[b]
                .total_cmp(&var_priority[a])
                .then_with(|| a.cmp(&b))
        });

        let remaining = target_unfix - unfixed_count;
        for &j in candidates.iter().take(remaining) {
            unfix_mask[j] = true;
            unfixed_count += 1;

            // Enqueue all unvisited incident rows of newly unfixed variable `j`.
            let (inc_rows, _) = mip.lp.csc.col(j);
            for &r_u32 in inc_rows {
                let r = r_u32 as usize;
                if !row_visited[r] && !in_frontier[r] && row_has_free_int[r] {
                    in_frontier[r] = true;
                    frontier_rows.push(r);
                }
            }
        }
    }

    // Fallback if some free integral variables appear in no constraint rows.
    if unfixed_count < target_unfix {
        let mut leftovers: Vec<usize> = free_ints
            .into_iter()
            .filter(|&j| !unfix_mask[j])
            .collect();
        rng.shuffle(&mut leftovers);
        for &j in leftovers.iter().take(target_unfix - unfixed_count) {
            unfix_mask[j] = true;
        }
    }

    unfix_mask
}

/// Runs Random or Constraint-Cluster Mutation LNS around `incumbent`.
pub fn run_mutation_lns(
    mip: &MipProblem,
    incumbent: &[f64],
    incumbent_obj: f64,
    lp_sol: Option<&LpSolution>,
    config: &MutationLnsConfig,
    rng: &mut Xoshiro256PlusPlus,
    oracle: &mut dyn SubMipOracle,
) -> LnsOutcome {
    let n = mip.n_cols();
    if incumbent.len() != n {
        return LnsOutcome::skipped();
    }

    let unfix_mask = select_mutation_neighborhood(mip, incumbent, lp_sol, config, rng);
    let mut fixed = vec![None; n];
    let mut free_ints = 0usize;

    for j in 0..n {
        if !is_free_integral(
            mip.var_types[j],
            mip.lp.lower[j],
            mip.lp.upper[j],
            &config.tol,
        ) {
            continue;
        }
        if unfix_mask[j] {
            free_ints += 1;
        } else {
            fixed[j] = Some(incumbent[j].round());
        }
    }

    if free_ints == 0 {
        return LnsOutcome::skipped();
    }

    let build_res = build_compressed_sub_mip(mip, &fixed, &[], "mutation_lns_submip", &config.tol);
    let cutoff = cutoff_for_improvement(
        mip.lp.sense,
        incumbent_obj,
        config.min_abs_improvement,
        config.min_rel_improvement,
    );
    let limits = SubMipLimits {
        node_limit: config.node_limit,
        time_limit_s: config.time_limit_s,
        cutoff_obj: Some(cutoff),
        tol: config.tol,
        seed: config.seed ^ rng.next_u64(),
    };

    solve_and_unmap(
        mip,
        incumbent_obj,
        build_res,
        limits,
        oracle,
        config.min_abs_improvement,
    )
}
