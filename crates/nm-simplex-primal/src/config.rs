use nm_core::{LpSolution, FEAS_TOL, OPT_TOL, PIVOT_TOL};
use nm_lu::LuConfig;

/// Pricing rule for entering variable selection in Primal Simplex.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingStrategy {
    /// Automatic selection: full Devex for small/medium problems, partial Devex for wide problems.
    Auto,
    /// Full-scan Harris (1973) Devex steepest-edge approximation.
    Devex,
    /// Cyclic block partial Devex pricing for wide problems.
    PartialDevex,
    /// Classic Dantzig most-negative reduced cost pricing.
    Dantzig,
    /// Strict smallest-index Bland pricing (anti-cycling).
    Bland,
}

/// Configuration parameters for the AVX-512 Primal Simplex solver.
#[derive(Debug, Clone)]
pub struct PrimalSimplexConfig {
    /// Primal bound feasibility tolerance. Default: `nm_core::FEAS_TOL` (`1e-7`).
    pub feas_tol: f64,
    /// Dual reduced-cost optimality tolerance. Default: `nm_core::OPT_TOL` (`1e-7`).
    pub opt_tol: f64,
    /// Minimum pivot magnitude accepted in ratio tests. Default: `nm_core::PIVOT_TOL` (`1e-9`).
    pub pivot_tol: f64,
    /// Maximum total simplex iterations (Phase I + Phase II). Default: `500_000`.
    pub max_iterations: u64,
    /// Wall-clock time limit in seconds (`f64::INFINITY` for unlimited). Default: `f64::INFINITY`.
    pub time_limit_s: f64,
    /// Pricing strategy. Default: `PricingStrategy::Auto`.
    pub pricing: PricingStrategy,
    /// Total variable count (`n_cols + n_rows`) above which `PricingStrategy::Auto` uses partial pricing.
    pub partial_pricing_threshold: usize,
    /// Block size (variables per cyclic scan) when partial pricing is active.
    pub partial_block_size: usize,
    /// Target number of Forrest-Tomlin updates between basis refactorizations.
    pub refactor_freq: usize,
    /// Enable power-of-2 Ruiz matrix equilibration before solving (with unscaled verification/polish).
    pub equilibrate: bool,
    /// Consecutive zero-step pivots before activating primal bound perturbation.
    pub perturb_trigger: usize,
    /// Consecutive zero-step pivots before activating strict Bland fallback.
    pub bland_trigger: usize,
    /// Relative bound perturbation magnitude when breaking degeneracy.
    pub perturb_scale: f64,
    /// Deterministic PRNG seed for bound perturbation.
    pub seed: u64,
    /// Sparse LU factorization and update configuration.
    pub lu_config: LuConfig,
}

impl Default for PrimalSimplexConfig {
    fn default() -> Self {
        let mut lu_config = LuConfig::default();
        lu_config.max_updates = 100;
        Self {
            feas_tol: FEAS_TOL,
            opt_tol: OPT_TOL,
            pivot_tol: PIVOT_TOL,
            max_iterations: 500_000,
            time_limit_s: f64::INFINITY,
            pricing: PricingStrategy::Auto,
            partial_pricing_threshold: 4096,
            partial_block_size: 1024,
            refactor_freq: 100,
            equilibrate: true,
            perturb_trigger: 25,
            bland_trigger: 200,
            perturb_scale: 1e-6,
            seed: 0x5052_494D_414C_5358,
            lu_config,
        }
    }
}

/// Detailed telemetry collected during a Primal Simplex solve.
#[derive(Debug, Clone, Default)]
pub struct PrimalSimplexStats {
    pub phase1_iters: u64,
    pub phase2_iters: u64,
    pub bound_flips: u64,
    pub refactorizations: u64,
    pub devex_resets: u64,
    pub perturbations: u64,
    pub bland_pivots: u64,
    pub scaled: bool,
    pub unscaled_polish_iters: u64,
    pub max_primal_infeas: f64,
    pub max_dual_infeas: f64,
    pub simd_backend: &'static str,
}

/// Extended result returned by `solve_lp_detailed` and `PrimalSimplexSolver::solve`.
#[derive(Debug, Clone)]
pub struct PrimalSolveResult {
    /// Standard `nm-core` LP solution (status, objective, primal, dual, reduced costs, basis, timing).
    pub solution: LpSolution,
    /// Unbounded primal ray `r` (length `n_cols`) when `solution.status == LpStatus::Unbounded`.
    /// Satisfies `x + t * r` feasible for all `t >= 0` with improving objective.
    pub primal_ray: Option<Vec<f64>>,
    /// Solve diagnostics and iteration breakdown.
    pub stats: PrimalSimplexStats,
}
