//! Crossover and DINS (Distance Induced Neighborhood Search, Ghosh 2007) LNS heuristics.
//!
//! - Crossover selects 2 to 3 diverse feasible solutions from `SolutionPool`, fixes integral
//!   variables agreeing across them (with adaptive fixing bounds), and solves the sub-MIP.
//! - DINS combines soft/hard fixing of variables agreeing between the incumbent and LP relaxation
//!   (reinforced by pool consensus when available) with a Local Branching Hamming distance cut
//!   around the incumbent over the remaining free binary variables.

use nm_core::{MipProblem, Tolerances, Xoshiro256PlusPlus};

use crate::local_branching::build_binary_hamming_cut;
use crate::pool::SolutionPool;
use crate::submip::{build_compressed_sub_mip, compute_row_coupling_scores, ExtraLinearConstraint};
use crate::{
    cutoff_for_improvement, is_free_binary, is_free_integral, solve_and_unmap, LnsOutcome,
    SubMipLimits, SubMipOracle,
};

/// Configuration for the Crossover LNS heuristic.
#[derive(Debug, Clone)]
pub struct CrossoverConfig {
    /// Target number of diverse parent solutions selected from `SolutionPool` (typically 2 or 3).
    pub num_parents: usize,
    /// Minimum fraction of free integral variables fixed in the sub-MIP.
    pub min_fix_rate: f64,
    /// Maximum fraction of free integral variables fixed in the sub-MIP.
    pub max_fix_rate: f64,
    /// Minimum number of integral variables kept unfixed.
    pub min_free_integers: usize,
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

impl Default for CrossoverConfig {
    fn default() -> Self {
        Self {
            num_parents: 3,
            min_fix_rate: 0.25,
            max_fix_rate: 0.85,
            min_free_integers: 2,
            node_limit: 500,
            time_limit_s: 2.0,
            min_abs_improvement: 1e-6,
            min_rel_improvement: 1e-7,
            tol: Tolerances::default(),
            seed: 0x4352_4f53_0000_0002,
        }
    }
}

/// Configuration for Distance Induced Neighborhood Search (DINS).
#[derive(Debug, Clone)]
pub struct DinsConfig {
    /// Agreement threshold `|x*_j - x_LP_j| <= agree_eps` for soft-fixed candidates.
    pub agree_eps: f64,
    /// Fraction of free integral variables hard-fixed among agreeing variables (kept lighter than
    /// pure RINS because the Hamming distance cut provides soft fixing on the unfixed binaries).
    pub max_hard_fix_rate: f64,
    /// Minimum fraction of free integral variables hard-fixed (can be `0.0` for pure distance cut).
    pub min_hard_fix_rate: f64,
    /// Minimum number of free integral variables left unfixed.
    pub min_free_integers: usize,
    /// Maximum Hamming distance radius `k` around incumbent for unfixed binary variables.
    pub distance_radius: usize,
    /// Minimum Hamming distance radius when clamping to small subproblems.
    pub min_distance_radius: usize,
    /// When true and `pool` has >= 2 solutions, prefer hard-fixing variables that ALSO agree
    /// across the top pool solutions (Ghosh's recombination criterion).
    pub use_pool_consensus: bool,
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

impl Default for DinsConfig {
    fn default() -> Self {
        Self {
            agree_eps: 1e-5,
            max_hard_fix_rate: 0.65,
            min_hard_fix_rate: 0.15,
            min_free_integers: 3,
            distance_radius: 15,
            min_distance_radius: 2,
            use_pool_consensus: true,
            node_limit: 500,
            time_limit_s: 2.0,
            min_abs_improvement: 1e-6,
            min_rel_improvement: 1e-7,
            tol: Tolerances::default(),
            seed: 0x4449_4e53_0000_0003,
        }
    }
}

/// Runs Crossover LNS by selecting 2 to 3 diverse parents from `pool`, fixing agreeing integral
/// variables (with adaptive fixing rate bounds), and solving the compressed sub-MIP.
pub fn run_crossover(
    mip: &MipProblem,
    pool: &SolutionPool,
    config: &CrossoverConfig,
    rng: Option<&mut Xoshiro256PlusPlus>,
    oracle: &mut dyn SubMipOracle,
) -> LnsOutcome {
    if pool.len() < 2 {
        return LnsOutcome::skipped();
    }
    let best = match pool.best() {
        Some(b) => b,
        None => return LnsOutcome::skipped(),
    };
    let k = config.num_parents.clamp(2, 3).min(pool.len());
    let parent_indices = pool.select_diverse_subset(k, rng);
    if parent_indices.len() < 2 {
        return LnsOutcome::skipped();
    }

    let entries = pool.entries();
    let parents: Vec<&[f64]> = parent_indices
        .iter()
        .map(|&idx| entries[idx].primal.as_slice())
        .collect();
    // Primary parent is always the best-objective selected parent (parent_indices is sorted).
    let primary = parents[0];
    let n = mip.n_cols();

    let mut all_agree: Vec<usize> = Vec::new();
    // (col, agreement_count_with_primary)
    let mut partial_or_disagree: Vec<(usize, usize)> = Vec::new();

    for j in 0..n {
        if !is_free_integral(
            mip.var_types[j],
            mip.lp.lower[j],
            mip.lp.upper[j],
            &config.tol,
        ) {
            continue;
        }
        let base_val = primary[j].round();
        let mut agree_cnt = 1usize;
        for p in &parents[1..] {
            if (p[j].round() - base_val).abs() <= config.tol.int {
                agree_cnt += 1;
            }
        }
        if agree_cnt == parents.len() {
            all_agree.push(j);
        } else {
            partial_or_disagree.push((j, agree_cnt));
        }
    }

    let n_int_free = all_agree.len() + partial_or_disagree.len();
    if n_int_free == 0 {
        return LnsOutcome::skipped();
    }

    let min_rate = config.min_fix_rate.clamp(0.0, 1.0);
    let max_rate = config.max_fix_rate.clamp(min_rate, 1.0);
    let min_free = config.min_free_integers.min(n_int_free);
    let max_allowed_fix = n_int_free.saturating_sub(min_free);
    let max_fix = ((max_rate * n_int_free as f64).floor() as usize).min(max_allowed_fix);
    let min_fix = ((min_rate * n_int_free as f64).ceil() as usize).min(max_fix);

    let mut fixed = vec![None; n];
    let mut fixed_count = 0usize;

    if all_agree.len() < min_fix {
        for &j in &all_agree {
            fixed[j] = Some(primary[j].round());
            fixed_count += 1;
        }
        // Prefer fixing variables with majority parent agreement, then smaller |obj|.
        partial_or_disagree.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| mip.lp.obj[a.0].abs().total_cmp(&mip.lp.obj[b.0].abs()))
                .then_with(|| a.0.cmp(&b.0))
        });
        let need = min_fix - fixed_count;
        for &(j, _) in partial_or_disagree.iter().take(need) {
            fixed[j] = Some(primary[j].round());
            fixed_count += 1;
        }
    } else if all_agree.len() > max_fix {
        // Keep variables least coupled to the disagreeing core fixed; unfix the most coupled.
        let seed_cols: Vec<usize> = partial_or_disagree.iter().map(|&(j, _)| j).collect();
        let coupling = compute_row_coupling_scores(mip, &seed_cols);
        all_agree.sort_by(|&a, &b| {
            coupling[a]
                .total_cmp(&coupling[b])
                .then_with(|| mip.lp.obj[a].abs().total_cmp(&mip.lp.obj[b].abs()))
                .then_with(|| a.cmp(&b))
        });
        for &j in all_agree.iter().take(max_fix) {
            fixed[j] = Some(primary[j].round());
            fixed_count += 1;
        }
    } else {
        for &j in &all_agree {
            fixed[j] = Some(primary[j].round());
            fixed_count += 1;
        }
    }

    if n_int_free - fixed_count == 0 {
        return LnsOutcome::skipped();
    }

    let build_res = build_compressed_sub_mip(mip, &fixed, &[], "crossover_submip", &config.tol);
    let cutoff = cutoff_for_improvement(
        mip.lp.sense,
        best.obj,
        config.min_abs_improvement,
        config.min_rel_improvement,
    );
    let limits = SubMipLimits {
        node_limit: config.node_limit,
        time_limit_s: config.time_limit_s,
        cutoff_obj: Some(cutoff),
        tol: config.tol,
        seed: config.seed,
    };

    solve_and_unmap(
        mip,
        best.obj,
        build_res,
        limits,
        oracle,
        config.min_abs_improvement,
    )
}

/// Runs DINS (Distance Induced Neighborhood Search):
/// combines soft/hard fixing of variables agreeing between incumbent `x*` and LP relaxation `x_LP`
/// (optionally reinforced by `pool` consensus) with a Local Branching Hamming distance constraint
/// around `x*` on the remaining unfixed binary variables.
pub fn run_dins(
    mip: &MipProblem,
    incumbent: &[f64],
    incumbent_obj: f64,
    lp_primal: &[f64],
    pool: Option<&SolutionPool>,
    config: &DinsConfig,
    oracle: &mut dyn SubMipOracle,
) -> LnsOutcome {
    let n = mip.n_cols();
    if incumbent.len() != n || lp_primal.len() != n {
        return LnsOutcome::skipped();
    }

    // Collect top pool solutions (if available) to score recombination consensus.
    let pool_refs: Vec<&[f64]> = if config.use_pool_consensus {
        if let Some(p) = pool {
            p.entries()
                .iter()
                .take(4)
                .map(|e| e.primal.as_slice())
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // Each free integral variable gets (col, diff_to_lp, pool_consensus_ratio).
    let mut agreeing: Vec<(usize, f64, f64)> = Vec::new();
    let mut disagreeing: Vec<(usize, f64, f64)> = Vec::new();

    for j in 0..n {
        if !is_free_integral(
            mip.var_types[j],
            mip.lp.lower[j],
            mip.lp.upper[j],
            &config.tol,
        ) {
            continue;
        }
        let x_inc = incumbent[j].round();
        let x_lp = lp_primal[j];
        if !x_inc.is_finite() || !x_lp.is_finite() {
            continue;
        }
        let diff = (x_inc - x_lp).abs();
        let consensus = if pool_refs.is_empty() {
            1.0
        } else {
            let matches = pool_refs
                .iter()
                .filter(|sol| (sol[j].round() - x_inc).abs() <= config.tol.int)
                .count();
            matches as f64 / pool_refs.len() as f64
        };
        if diff <= config.agree_eps {
            agreeing.push((j, diff, consensus));
        } else {
            disagreeing.push((j, diff, consensus));
        }
    }

    let n_int_free = agreeing.len() + disagreeing.len();
    if n_int_free == 0 {
        return LnsOutcome::skipped();
    }

    let min_rate = config.min_hard_fix_rate.clamp(0.0, 1.0);
    let max_rate = config.max_hard_fix_rate.clamp(min_rate, 1.0);
    let min_free = config.min_free_integers.min(n_int_free);
    let max_allowed_fix = n_int_free.saturating_sub(min_free);
    let max_fix = ((max_rate * n_int_free as f64).floor() as usize).min(max_allowed_fix);
    let min_fix = ((min_rate * n_int_free as f64).ceil() as usize).min(max_fix);

    let mut fixed = vec![None; n];
    let mut fixed_count = 0usize;

    if agreeing.len() <= max_fix {
        for &(j, _, _) in &agreeing {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
        if fixed_count < min_fix {
            disagreeing.sort_by(|a, b| {
                a.1.total_cmp(&b.1)
                    .then_with(|| b.2.total_cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            let need = min_fix - fixed_count;
            for &(j, _, _) in disagreeing.iter().take(need) {
                fixed[j] = Some(incumbent[j].round());
                fixed_count += 1;
            }
        }
    } else {
        // Hard-fix agreeing vars with highest pool consensus and smallest LP diff;
        // leave the remaining agreeing vars softly constrained by the Hamming distance cut.
        let seed_cols: Vec<usize> = disagreeing.iter().map(|&(j, _, _)| j).collect();
        let coupling = compute_row_coupling_scores(mip, &seed_cols);
        agreeing.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| coupling[a.0].total_cmp(&coupling[b.0]))
                .then_with(|| a.0.cmp(&b.0))
        });
        for &(j, _, _) in agreeing.iter().take(max_fix) {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
    }

    if n_int_free - fixed_count == 0 {
        return LnsOutcome::skipped();
    }

    // Collect remaining unfixed effective-binary variables for the soft-fixing Hamming cut.
    let free_binaries: Vec<usize> = (0..n)
        .filter(|&j| {
            fixed[j].is_none()
                && is_free_binary(
                    mip.var_types[j],
                    mip.lp.lower[j],
                    mip.lp.upper[j],
                    &config.tol,
                )
        })
        .collect();

    let mut extra_cuts: Vec<ExtraLinearConstraint> = Vec::new();
    if free_binaries.len() > 1 {
        let effective_k = config
            .distance_radius
            .max(config.min_distance_radius)
            .min(free_binaries.len() - 1);
        if effective_k >= 1 {
            if let Some(cut) =
                build_binary_hamming_cut(mip, incumbent, Some(&free_binaries), effective_k, &config.tol)
            {
                extra_cuts.push(cut);
            }
        }
    }

    let build_res = build_compressed_sub_mip(mip, &fixed, &extra_cuts, "dins_submip", &config.tol);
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
        seed: config.seed,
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
