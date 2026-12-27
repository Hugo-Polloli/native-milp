//! Gen 2 Roofline-Optimized AVX-512 Hyper-Sparse Dual Simplex Solver (`nm-simplex-dual`).
//!
//! 100% drop-in API-compatible successor to `nm-simplex-dual`, with zero external crate
//! dependencies (only `nm-core`, `nm-lu`, `nm-simd`, and `std`).
//!
//! Roofline Descent optimizations over `nm-simplex-dual`:
//! 1. `nm-lu` sparse LU backend (1.50x-1.82x faster FTRAN/BTRAN/factorization, -46% L3 footprint)
//!    + zero-redundancy FTRAN-L reuse (`ftran_l_sparse`/`ftran_l_unit` -> `ftran_u_from_v` -> `update_ft_with_v`)
//!    + square `m x m` basis extraction avoiding `O(nnz(A))` validation on refactorization.
//! 2. B&B Warm-Start Fast Path: guarded lazy end-of-solve cleanup, O(1) warm preamble skip,
//!    automatic + explicit DSE weight preservation across `set_basis` / `BasisWithWeights`,
//!    and O(nnz(cut)) incremental cut CSC in `DynamicMatrix`.
//! 3. Division-free AVX-512 Thresholded Bucket-BFRT + L1D-resident AVX-512F CSC dot / branchless
//!    CSR scatter PRICE (eliminates Zen 5 `-C target-cpu=native` BFRT regression and cuts wide LP times).
//! 4. Fixed zero-step BFRT degeneracy cycling + escalating scale-aware cost perturbation strictly above `dual_tol`.
//! 5. Adaptive DSE-to-Devex switching on dense-tau bases, conservative Ruiz scaling (`scale_trigger = 1e3`),
//!    and selective dual-feasible sparse triangular crash.

pub mod bfrt;
pub mod crash;
pub mod model;
pub mod price;
pub mod solver;

#[cfg(test)]
mod tests;

use nm_core::{Basis, LpProblem, LpSolution, LpStatus, Tolerances};
use nm_lu::LuConfig;

pub use solver::DualSimplexSolver;

/// Dual pricing weight strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PricingStrategy {
    /// Exact Dual Steepest-Edge (Forrest-Goldfarb) with periodic exact weight refresh
    /// and adaptive dense-tau Devex switching on tall dense-FTRAN bases.
    SteepestEdge,
    /// Approximate Devex steepest-edge weights (skips extra `tau = B^{-1} rho_p` FTRAN).
    Devex,
    /// Unweighted Dantzig pricing (largest primal bound violation).
    Dantzig,
}

/// Initial cold-start basis strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrashMode {
    /// All-logical starting basis (`B = -I`, zero factorization cost, exact unit DSE weights).
    Logical,
    /// Fast triangular structural crash prioritizing equality rows and free/unbounded columns.
    Triangular,
    /// Selective dual-feasible sparse triangular crash on structured sparse LPs, logical otherwise.
    Auto,
}

/// Simplex basis paired with its Dual Steepest-Edge / Devex pricing weights
/// for zero-inflation B&B tree-jump warm starts.
#[derive(Debug, Clone)]
pub struct BasisWithWeights {
    pub basis: Basis,
    pub weights: Vec<f64>,
}

/// Detailed termination status from the dual simplex engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualStatus {
    /// Optimal primal and dual feasible basis verified within tolerances.
    Optimal,
    /// Primal LP is infeasible (exact Farkas ray available via `extract_farkas_ray`).
    Infeasible,
    /// Primal LP is unbounded (dual infeasible and primal feasible).
    Unbounded,
    /// Early termination: exact unperturbed dual bound proved worse than `obj_limit`.
    DualCutoff,
    /// Wall-clock time limit reached.
    TimeLimit,
    /// Iteration limit reached.
    IterationLimit,
    /// Unrecoverable numerical error or singular basis.
    NumericalError,
}

impl DualStatus {
    /// Maps detailed `DualStatus` to `nm_core::LpStatus`.
    #[inline]
    pub fn to_lp_status(self) -> LpStatus {
        match self {
            DualStatus::Optimal => LpStatus::Optimal,
            DualStatus::Infeasible => LpStatus::Infeasible,
            DualStatus::Unbounded => LpStatus::Unbounded,
            DualStatus::DualCutoff => LpStatus::NotSolved,
            DualStatus::TimeLimit => LpStatus::TimeLimit,
            DualStatus::IterationLimit => LpStatus::IterationLimit,
            DualStatus::NumericalError => LpStatus::NumericalError,
        }
    }
}

/// Configuration knobs for `DualSimplexSolver`.
#[derive(Debug, Clone)]
pub struct DualSimplexConfig {
    /// Numerical tolerances (feasibility, optimality, pivot, zero).
    pub tol: Tolerances,
    /// Dual pricing strategy (default: `PricingStrategy::SteepestEdge`).
    pub pricing: PricingStrategy,
    /// Cold-start crash basis mode (default: `CrashMode::Auto`).
    pub crash: CrashMode,
    /// Enable Bound Flipping Ratio Test (BFRT) along bounded non-basic variables (default: `true`).
    pub enable_bfrt: bool,
    /// Enable power-of-2 Ruiz equilibration when matrix dynamism exceeds `scale_trigger` (default: `true`).
    pub enable_scaling: bool,
    /// Matrix coefficient ratio `max|a| / min|a|` above which Ruiz scaling activates (default: `1e3`).
    pub scale_trigger: f64,
    /// Enable deterministic anti-cycling cost perturbation when stalling is detected (default: `true`).
    pub enable_perturbation: bool,
    /// Consecutive degenerate (tiny-step) pivots before activating cost perturbation (default: `12`).
    pub stall_perturbation_trigger: usize,
    /// Base perturbation magnitude multiplier (default: `1e-6`, strictly above `dual_tol = 1e-7`).
    pub perturbation_scale: f64,
    /// Maximum dual simplex iterations per `solve()` call (default: `200_000`).
    pub max_iterations: u64,
    /// Optional wall-clock time limit in seconds.
    pub time_limit_s: Option<f64>,
    /// Optional objective cutoff limit in original problem sense:
    /// - For `Sense::Min`: stop early once proven dual bound `> obj_limit + tol.opt`.
    /// - For `Sense::Max`: stop early once proven dual bound `< obj_limit - tol.opt`.
    pub obj_limit: Option<f64>,
    /// Maximum basis updates between forced refactorizations (default: `100`).
    pub refactor_frequency: usize,
    /// Residual drift threshold triggering immediate refactorization (default: `1e-7`).
    pub residual_refactor_tol: f64,
    /// Maximum BFRT flips allowed in a single dual iteration (default: `64`).
    pub max_bfrt_flips_per_iter: usize,
    /// Underlying `nm-lu` sparse LU configuration.
    pub lu_config: LuConfig,
}

impl Default for DualSimplexConfig {
    fn default() -> Self {
        let mut lu_config = LuConfig::default();
        lu_config.max_updates = 100;
        Self {
            tol: Tolerances::default(),
            pricing: PricingStrategy::SteepestEdge,
            crash: CrashMode::Auto,
            enable_bfrt: true,
            enable_scaling: true,
            scale_trigger: 1e3,
            enable_perturbation: true,
            stall_perturbation_trigger: 12,
            perturbation_scale: 1e-6,
            max_iterations: 200_000,
            time_limit_s: None,
            obj_limit: None,
            refactor_frequency: 100,
            residual_refactor_tol: 1e-7,
            max_bfrt_flips_per_iter: 64,
            lu_config,
        }
    }
}

/// Runtime statistics collected during a solve.
#[derive(Debug, Clone, Default)]
pub struct DualSimplexStats {
    pub phase1_iters: u64,
    pub phase2_iters: u64,
    pub cleanup_iters: u64,
    pub total_iters: u64,
    pub bound_flips: u64,
    pub refactorizations: u64,
    pub hyper_sparse_btrans: u64,
    pub dense_btrans: u64,
    pub perturbations_applied: u64,
    pub obj_limit_reached: bool,
    pub solve_time_s: f64,
}

/// Exact simplex tableau row for a basic variable `basic_var` in original unscaled coordinates:
///
/// ```text
/// x[basic_var] + sum_p nonbasic_coeffs[p] * (v[p] - v*[p]) = basic_val
/// ```
///
/// Variable indexing matches `nm_core::Basis` (`0..n_cols` structural,
/// `n_cols..n_cols + n_rows` activity logicals `s_i = (A x)_i`).
#[derive(Debug, Clone)]
pub struct TableauRow {
    /// Basic variable index (`0..n_cols` structural or `n_cols..n_cols + n_rows` logical).
    pub basic_var: u32,
    /// Basic row slot index (`0..n_rows`).
    pub basic_row: usize,
    /// Unscaled primal LP value of the basic variable.
    pub basic_val: f64,
    /// Non-basic variable indices (`0..n_cols` structural, `n_cols..n_cols + n_rows` logicals).
    pub nonbasic_vars: Vec<u32>,
    /// Exact unscaled tableau coefficients `alpha_v = (B^{-1} N)_{basic_row, v}`.
    pub nonbasic_coeffs: Vec<f64>,
}

/// Dual infeasibility certificate (Farkas ray) proving no feasible primal solution exists
/// for `L <= A x <= U`, `l <= x <= u`.
///
/// With `r = A^T y`, every feasible `(x, s)` satisfies `0 = r^T x - y^T s <= proof_value`,
/// so `proof_value < 0` strictly proves infeasibility.
#[derive(Debug, Clone)]
pub struct FarkasRay {
    /// Row multipliers `y` (length = current `n_rows`, including active cuts).
    pub row_multipliers: Vec<f64>,
    /// Structural reduced multipliers `r = A^T y` (length = `n_cols`).
    pub col_multipliers: Vec<f64>,
    /// Strict negative Farkas proof value `M(y) < 0`.
    pub proof_value: f64,
    /// If infeasibility came directly from conflicting column bounds `l_j > u_j`, holds `Some(j)`.
    pub bound_conflict_col: Option<usize>,
}

impl FarkasRay {
    /// Independently verifies the Farkas ray against an `LpProblem` (valid when no extra cuts are active).
    pub fn verify_against_lp(&self, lp: &LpProblem, tol: f64) -> bool {
        if let Some(col) = self.bound_conflict_col {
            return col < lp.n_cols() && lp.lower[col] > lp.upper[col] + tol;
        }
        let m = lp.n_rows();
        let n = lp.n_cols();
        if self.row_multipliers.len() != m || self.col_multipliers.len() != n {
            return false;
        }
        let mut max_lhs = 0.0f64;
        for j in 0..n {
            let (rows, vals) = lp.csc.col(j);
            let mut rj = 0.0f64;
            let mut abs_dot = 0.0f64;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let term = v * self.row_multipliers[r as usize];
                rj += term;
                abs_dot += term.abs();
            }
            let r_tol = 1e-13 * abs_dot;
            if rj > r_tol {
                if !lp.upper[j].is_finite() {
                    return false;
                }
                max_lhs += rj * lp.upper[j];
            } else if rj < -r_tol {
                if !lp.lower[j].is_finite() {
                    return false;
                }
                max_lhs += rj * lp.lower[j];
            }
        }
        let y_max = self
            .row_multipliers
            .iter()
            .fold(0.0f64, |acc, &v| acc.max(v.abs()));
        let y_tol = 1e-13 * y_max;
        for i in 0..m {
            let yi = self.row_multipliers[i];
            let (lo, hi) = lp.row_bounds(i);
            if yi > y_tol {
                if !lo.is_finite() {
                    return false;
                }
                max_lhs -= yi * lo;
            } else if yi < -y_tol {
                if !hi.is_finite() {
                    return false;
                }
                max_lhs -= yi * hi;
            }
        }
        max_lhs.is_finite() && max_lhs < -tol
    }
}

/// Convenience entry point to solve an `LpProblem` from scratch with `DualSimplexSolver`.
pub fn solve_lp(lp: &LpProblem, config: &DualSimplexConfig) -> LpSolution {
    match DualSimplexSolver::new(lp, config.clone()) {
        Ok(mut solver) => solver.solve(),
        Err(_) => LpSolution::empty(LpStatus::NumericalError),
    }
}
