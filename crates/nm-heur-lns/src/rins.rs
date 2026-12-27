//! RINS (Relaxation Induced Neighborhood Search, Danna-Rothberg-Le Pape 2005).
//!
//! Compares the best known incumbent `x*` against the current node LP relaxation `x_LP`,
//! fixes integral variables where `|x*_j - x_LP_j| <= agree_eps` (adapting the fixed fraction
//! into `[min_fix_rate, max_fix_rate]` by closeness to incumbent / coupling to disagreeing core),
//! and solves the compressed sub-MIP with a strict improvement cutoff.

use nm_core::{MipProblem, Tolerances};

use crate::submip::{build_compressed_sub_mip, compute_row_coupling_scores};
use crate::{
    cutoff_for_improvement, is_free_integral, solve_and_unmap, LnsOutcome, LnsStatus, SubMipLimits,
    SubMipOracle,
};

/// Configuration for Relaxation Induced Neighborhood Search (RINS).
#[derive(Debug, Clone)]
pub struct RinsConfig {
    /// Agreement threshold `|x*_j - x_LP_j| <= agree_eps` for initial fixing.
    pub agree_eps: f64,
    /// Minimum fraction of free integral variables to fix (default `0.30`).
    pub min_fix_rate: f64,
    /// Maximum fraction of free integral variables to fix (default `0.85`).
    pub max_fix_rate: f64,
    /// Minimum number of integral variables guaranteed to remain unfixed in the sub-MIP.
    pub min_free_integers: usize,
    /// Node budget passed to the `SubMipOracle`.
    pub node_limit: u64,
    /// Time limit in seconds passed to the `SubMipOracle`.
    pub time_limit_s: f64,
    /// Minimum absolute objective improvement required for cutoff and acceptance.
    pub min_abs_improvement: f64,
    /// Minimum relative objective improvement required for cutoff.
    pub min_rel_improvement: f64,
    /// Numerical tolerances for feasibility and integrality verification.
    pub tol: Tolerances,
    /// Deterministic seed forwarded to the sub-MIP oracle.
    pub seed: u64,
}

impl Default for RinsConfig {
    fn default() -> Self {
        Self {
            agree_eps: 1e-5,
            min_fix_rate: 0.30,
            max_fix_rate: 0.85,
            min_free_integers: 2,
            node_limit: 500,
            time_limit_s: 2.0,
            min_abs_improvement: 1e-6,
            min_rel_improvement: 1e-7,
            tol: Tolerances::default(),
            seed: 0x5249_4e53_0000_0001,
        }
    }
}

/// Computes the RINS variable fixing vector (entries `Some(val)` for fixed columns, `None` for free)
/// using adaptive target rate clamping `[min_fix_rate, max_fix_rate]`.
pub fn select_rins_fixings(
    mip: &MipProblem,
    incumbent: &[f64],
    lp_primal: &[f64],
    config: &RinsConfig,
) -> Option<(Vec<Option<f64>>, usize, usize)> {
    let n = mip.n_cols();
    if incumbent.len() != n || lp_primal.len() != n {
        return None;
    }

    let mut agreeing: Vec<(usize, f64)> = Vec::new();
    let mut disagreeing: Vec<(usize, f64)> = Vec::new();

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
        if diff <= config.agree_eps {
            agreeing.push((j, diff));
        } else {
            disagreeing.push((j, diff));
        }
    }

    let n_int_free = agreeing.len() + disagreeing.len();
    if n_int_free == 0 {
        return None;
    }

    let min_rate = config.min_fix_rate.clamp(0.0, 1.0);
    let max_rate = config.max_fix_rate.clamp(min_rate, 1.0);
    let min_free = config.min_free_integers.min(n_int_free);
    let max_allowed_fix = n_int_free.saturating_sub(min_free);
    let max_fix = ((max_rate * n_int_free as f64).floor() as usize).min(max_allowed_fix);
    let min_fix = ((min_rate * n_int_free as f64).ceil() as usize).min(max_fix);

    let mut fixed = vec![None; n];
    let mut fixed_count = 0usize;

    if agreeing.len() < min_fix {
        // Fix all agreeing variables, then add closest disagreeing variables to reach min_fix.
        for &(j, _) in &agreeing {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
        disagreeing.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| mip.lp.obj[a.0].abs().total_cmp(&mip.lp.obj[b.0].abs()))
                .then_with(|| a.0.cmp(&b.0))
        });
        let need = min_fix - fixed_count;
        for &(j, _) in disagreeing.iter().take(need) {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
    } else if agreeing.len() > max_fix {
        // Too many variables agree: unfix agreeing variables that are least tight or most
        // coupled via constraint rows to the disagreeing core.
        let seed_cols: Vec<usize> = disagreeing.iter().map(|&(j, _)| j).collect();
        let coupling = compute_row_coupling_scores(mip, &seed_cols);
        // Sort agreeing variables so those BEST to KEEP FIXED come first:
        // smallest diff, lowest coupling to disagreeing core, smallest |obj|, deterministic col idx.
        agreeing.sort_by(|a, b| {
            a.1.total_cmp(&b.1)
                .then_with(|| coupling[a.0].total_cmp(&coupling[b.0]))
                .then_with(|| mip.lp.obj[a.0].abs().total_cmp(&mip.lp.obj[b.0].abs()))
                .then_with(|| a.0.cmp(&b.0))
        });
        for &(j, _) in agreeing.iter().take(max_fix) {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
    } else {
        for &(j, _) in &agreeing {
            fixed[j] = Some(incumbent[j].round());
            fixed_count += 1;
        }
    }

    let free_int_count = n_int_free - fixed_count;
    Some((fixed, fixed_count, free_int_count))
}

/// Runs RINS against `incumbent` and `lp_primal`, returning an improved verified solution if found.
pub fn run_rins(
    mip: &MipProblem,
    incumbent: &[f64],
    incumbent_obj: f64,
    lp_primal: &[f64],
    config: &RinsConfig,
    oracle: &mut dyn SubMipOracle,
) -> LnsOutcome {
    let (fixed, _sel_fixed, sel_free) = match select_rins_fixings(mip, incumbent, lp_primal, config)
    {
        Some(v) => v,
        None => return LnsOutcome::skipped(),
    };
    if sel_free == 0 {
        return LnsOutcome::skipped();
    }

    let build_res = build_compressed_sub_mip(mip, &fixed, &[], "rins_submip", &config.tol);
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

    let outcome = solve_and_unmap(
        mip,
        incumbent_obj,
        build_res,
        limits,
        oracle,
        config.min_abs_improvement,
    );
    if outcome.status == LnsStatus::Skipped {
        return outcome;
    }
    outcome
}
