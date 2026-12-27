//! Pure-Rust MILP Symmetry Detection and Breaking Engine (`nm-symmetry`).
//!
//! Zero external crate dependencies (`nm-core` and `std` only).
//!
//! Components:
//! - [`graph`]: Vertex-and-edge-colored bipartite MILP graph construction (`BipartiteSymGraph`).
//! - [`automorphism`]: Fast 1-WL equitable partition refinement, bounded McKay/bliss-style
//!   automorphism search, exact full-field MILP automorphism verification, and variable orbits.
//! - [`breaking`]: Static symmetry-breaking cuts (pure transposition lex chains, Kaibel-Pfetsch
//!   packing/partitioning orbitope cuts, general column-lex cuts) and dynamic orbital fixing
//!   (Ostrowski et al. 2011).

pub mod automorphism;
pub mod breaking;
pub mod graph;

#[cfg(test)]
mod tests;

use nm_core::{CoreError, MipProblem, ZERO_TOL};

pub use automorphism::{
    find_automorphisms, verify_automorphism, verify_full_permutation, Automorphism, SearchStats,
    SymmetryGroup, UnionFind,
};
pub use breaking::{
    generate_static_breaking, BreakingConfig, ColumnOrbitope, OrbitalFixer, OrbitalFixingResult,
    PureSymmetricComponent, StaticBreakingPlan,
};
pub use graph::{approx_eq_bound, approx_eq_val, quantize_f64, BipartiteSymGraph, QuantizedFloat};

/// Configuration for MILP symmetry detection.
#[derive(Debug, Clone)]
pub struct SymmetryConfig {
    /// Absolute/relative tolerance for matching objective, bounds, rhs, range_val, and matrix
    /// coefficients. Defaults to `nm_core::ZERO_TOL` (`1e-12`). Set to `0.0` for exact bit equality.
    pub coeff_tol: f64,
    /// Maximum search tree nodes during bounded automorphism search.
    pub max_search_nodes: usize,
    /// Maximum wall-clock search budget in microseconds.
    pub max_time_us: u64,
    /// Maximum number of verified generators to collect.
    pub max_generators: usize,
    /// Maximum individualization depth along the search spine.
    pub max_depth: usize,
    /// Static symmetry-breaking cut generation configuration.
    pub breaking: BreakingConfig,
}

impl Default for SymmetryConfig {
    fn default() -> Self {
        Self {
            coeff_tol: ZERO_TOL,
            max_search_nodes: 20_000,
            max_time_us: 250_000, // 250 ms hard cap for huge symmetric instances
            max_generators: 512,
            max_depth: 512,
            breaking: BreakingConfig::default(),
        }
    }
}

/// Complete symmetry analysis result combining verified group structure, static breaking plan,
/// and a ready-to-use dynamic `OrbitalFixer`.
#[derive(Debug, Clone)]
pub struct SymmetryAnalysis {
    pub group: SymmetryGroup,
    pub static_plan: StaticBreakingPlan,
    pub orbital_fixer: OrbitalFixer,
}

/// Detects verified MILP formulation symmetries (generators and variable orbits) without
/// generating static cuts.
pub fn detect_symmetries(
    mip: &MipProblem,
    config: &SymmetryConfig,
) -> Result<SymmetryGroup, CoreError> {
    let graph = BipartiteSymGraph::from_mip(mip, config.coeff_tol)?;
    Ok(find_automorphisms(&graph, mip, config))
}

/// Runs full symmetry detection, builds static symmetry-breaking cuts (pure lex chains and
/// orbitope inequalities), and initializes a dynamic `OrbitalFixer`.
pub fn analyze_symmetries(
    mip: &MipProblem,
    config: &SymmetryConfig,
) -> Result<SymmetryAnalysis, CoreError> {
    let group = detect_symmetries(mip, config)?;
    let mut break_cfg = config.breaking.clone();
    break_cfg.coeff_tol = config.coeff_tol;
    let static_plan = generate_static_breaking(mip, &group, &break_cfg);
    let orbital_fixer = OrbitalFixer::with_expanded_involutions(
        mip,
        &group,
        config.coeff_tol,
        break_cfg.max_expanded_involutions.min(256),
    );
    Ok(SymmetryAnalysis {
        group,
        static_plan,
        orbital_fixer,
    })
}
