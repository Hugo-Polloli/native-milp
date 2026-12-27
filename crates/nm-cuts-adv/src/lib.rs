//! Advanced MILP cutting-plane generators (`nm-cuts-adv`) for `native-milp`.
//!
//! Pure Rust with zero external crate dependencies (`nm-core`, `nm-probing`, `nm-cuts-gmi`,
//! `nm-cuts-comb`, and `std` only). Implements three high-leverage MIPLIB 2017 cutting-plane
//! families with strict numerical hygiene and conservative finite-bound cleaning:
//! - [`flow_cover`]: Simple Generalized Flow Cover (SGFC) and Extended Flow Cover (EFC) cuts
//!   (Padberg-Van Roy-Wolsey 1985 / Gu-Nemhauser-Savelsbergh 1999) with 2-row flow conservation
//!   aggregation.
//! - [`impl_bound`]: Implied Bound and Probing cuts separating violated `LiftedVarBound`,
//!   `ImplicationGraph` 2-variable binary implications, `BoundImplication`s, and standalone
//!   row-derived implied bounds.
//! - [`strong_cg`]: Strong Chvatal-Gomory (Letchford-Lodi 2002) rank-1 strengthening and
//!   multi-row continuous-canceling tableau / base-row MIR aggregation.

pub mod flow_cover;
pub mod impl_bound;
pub mod strong_cg;

pub use flow_cover::{
    separate_flow_cover_cuts, FlowCoverConfig, FlowCoverGenerator, FlowCoverStats, FlowVubTable,
};
pub use impl_bound::{
    separate_implication_cuts, separate_implied_bound_cuts, ImpliedBoundConfig,
    ImpliedBoundGenerator, ImpliedBoundStats,
};
pub use strong_cg::{
    separate_strong_cg_base_rows, separate_strong_cg_tableau, strong_cg_int_coeff, strong_cg_k,
    strong_cg_tableau_int_mult, StrongCgConfig, StrongCgGenerator, StrongCgStats,
};

use nm_core::{Basis, Cut, MipProblem};
use nm_cuts_comb::{AddBatchStats, CutPool};
use nm_cuts_gmi::{TableauRow, VarBoundTable};
use nm_probing::ProbingResult;

/// Combined configuration for running all advanced cutting-plane families together.
#[derive(Debug, Clone)]
pub struct AdvCutConfig {
    pub flow_cover: FlowCoverConfig,
    pub impl_bound: ImpliedBoundConfig,
    pub strong_cg: StrongCgConfig,
    pub enable_flow_cover: bool,
    pub enable_impl_bound: bool,
    pub enable_strong_cg_base: bool,
    pub enable_strong_cg_tableau: bool,
}

impl Default for AdvCutConfig {
    fn default() -> Self {
        Self::all_enabled()
    }
}

impl AdvCutConfig {
    /// Returns a configuration with all advanced cutting-plane families enabled.
    pub fn all_enabled() -> Self {
        Self {
            flow_cover: FlowCoverConfig::default(),
            impl_bound: ImpliedBoundConfig::default(),
            strong_cg: StrongCgConfig::default(),
            enable_flow_cover: true,
            enable_impl_bound: true,
            enable_strong_cg_base: true,
            enable_strong_cg_tableau: true,
        }
    }
}

/// Combined diagnostic statistics from an advanced cutting-plane separation round.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdvCutStats {
    pub flow_cover: FlowCoverStats,
    pub impl_bound: ImpliedBoundStats,
    pub strong_cg: StrongCgStats,
    pub total_cuts: usize,
}

/// Optional auxiliary context accelerating and enriching advanced cut separation.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdvCutContext<'a> {
    pub dual: Option<&'a [f64]>,
    pub basis: Option<&'a Basis>,
    pub tableau_rows: Option<&'a [TableauRow]>,
    pub probing: Option<&'a ProbingResult>,
    pub extra_vbounds: Option<&'a VarBoundTable>,
}

/// Runs all enabled advanced cutting-plane families (Generalized Flow Cover, Implied Bound /
/// Probing, Strong CG / Strengthened Tableau Aggregation) on `mip` at LP solution `x_lp`.
pub fn separate_advanced_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    ctx: &AdvCutContext<'_>,
    config: &AdvCutConfig,
) -> (Vec<Cut>, AdvCutStats) {
    let mut cuts = Vec::new();
    let mut stats = AdvCutStats::default();

    let lifted = ctx.probing.map(|p| p.lifted_bounds.as_slice());
    let ig = ctx.probing.map(|p| &p.impl_graph);

    if config.enable_flow_cover {
        let mut fc = FlowCoverGenerator::new(config.flow_cover);
        let fc_cuts = fc.generate(mip, x_lp, ctx.dual, ctx.extra_vbounds, lifted, ig);
        stats.flow_cover = fc.stats;
        cuts.extend(fc_cuts);
    }

    if config.enable_impl_bound {
        let mut ib = ImpliedBoundGenerator::new(config.impl_bound);
        let ib_cuts = match ctx.probing {
            Some(pr) => ib.generate_from_probing(mip, x_lp, pr),
            None => ib.generate(mip, x_lp, None, None, None, None),
        };
        stats.impl_bound = ib.stats;
        cuts.extend(ib_cuts);
    }

    if config.enable_strong_cg_base || config.enable_strong_cg_tableau {
        let mut scg = StrongCgGenerator::new(config.strong_cg);
        if config.enable_strong_cg_base {
            let base_cuts =
                scg.generate_from_base_rows(mip, x_lp, ctx.dual, ctx.extra_vbounds, lifted);
            cuts.extend(base_cuts);
        }
        if config.enable_strong_cg_tableau {
            if let (Some(basis), Some(rows)) = (ctx.basis, ctx.tableau_rows) {
                let tab_cuts = scg.generate_from_tableau(mip, x_lp, basis, rows);
                cuts.extend(tab_cuts);
            }
        }
        stats.strong_cg = scg.stats;
    }

    stats.total_cuts = cuts.len();
    (cuts, stats)
}

/// Runs all enabled advanced cutting-plane families and inserts the resulting cuts into a
/// `nm_cuts_comb::CutPool`, returning both separation statistics and pool insertion statistics.
pub fn separate_advanced_cuts_into_pool(
    mip: &MipProblem,
    x_lp: &[f64],
    ctx: &AdvCutContext<'_>,
    config: &AdvCutConfig,
    pool: &mut CutPool,
) -> (AdvCutStats, AddBatchStats) {
    let (cuts, stats) = separate_advanced_cuts(mip, x_lp, ctx, config);
    let pool_stats = pool.add_cuts(cuts);
    (stats, pool_stats)
}
