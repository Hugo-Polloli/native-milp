//! Combinatorial Cutting Planes and Cut Pool Manager for `native-milp`.
//!
//! Zero external dependencies (`nm-core` and `std` only). Provides:
//! - [`cover`]: Lifted Knapsack Cover Cuts (exact quantized DP + greedy separation,
//!   cover minimization, exact sequential DP up-lifting and GNS down-lifting).
//! - [`clique_cuts`]: Clique Cuts over binary literal conflict graphs (Bron-Kerbosch
//!   with Tomita pivoting + greedy weighted clique heuristic + maximal lifting).
//! - [`zero_half`]: Zero-Half (`{0, 1/2}`) Chvatal-Gomory Cuts via bit-packed GF(2)
//!   Gauss-Jordan elimination with exact `i128` Euclidean rounding.
//! - [`pool`]: High-performance [`CutPool`] with multi-criteria scoring, signed-parallel
//!   deduplication, greedy orthogonality-filtered batch selection, numerical guards,
//!   and aging/purging.

pub mod clique_cuts;
pub mod cover;
mod knapsack;
pub mod pool;
pub mod zero_half;

pub use clique_cuts::{
    separate_clique_cuts, separate_clique_cuts_from_graph, BinaryLit, CliqueConfig, ConflictGraph,
};
pub use cover::{separate_cover_cuts, separate_cover_cuts_with_bounds, CoverConfig};
pub use pool::{
    AddBatchStats, AddCutResult, AgingStats, CutId, CutPool, CutPoolConfig, CutScore,
    CutScoreWeights, PoolEntry, RejectReason, SelectedCut,
};
pub use zero_half::{
    separate_zero_half_cuts, separate_zero_half_cuts_with_bounds, ZeroHalfConfig,
};

use nm_core::{Cut, MipProblem};

/// Combined configuration for running all combinatorial cut separators together.
#[derive(Debug, Clone, Default)]
pub struct CombCutConfig {
    pub cover: CoverConfig,
    pub clique: CliqueConfig,
    pub zero_half: ZeroHalfConfig,
    pub enable_cover: bool,
    pub enable_clique: bool,
    pub enable_zero_half: bool,
}

impl CombCutConfig {
    /// Returns a configuration with all three combinatorial cut families enabled.
    pub fn all_enabled() -> Self {
        Self {
            cover: CoverConfig::default(),
            clique: CliqueConfig::default(),
            zero_half: ZeroHalfConfig::default(),
            enable_cover: true,
            enable_clique: true,
            enable_zero_half: true,
        }
    }
}

/// Runs all enabled combinatorial cut separators (Cover, Clique, Zero-Half) on `mip`
/// at LP solution `x_lp`, optionally reusing a prebuilt [`ConflictGraph`].
pub fn separate_combinatorial_cuts(
    mip: &MipProblem,
    x_lp: &[f64],
    conflict_graph: Option<&ConflictGraph>,
    config: &CombCutConfig,
) -> Vec<Cut> {
    let mut cuts = Vec::new();
    if config.enable_cover {
        cuts.extend(separate_cover_cuts(mip, x_lp, &config.cover));
    }
    if config.enable_clique {
        match conflict_graph {
            Some(g) => cuts.extend(separate_clique_cuts_from_graph(g, x_lp, &config.clique)),
            None => cuts.extend(separate_clique_cuts(mip, x_lp, &config.clique)),
        }
    }
    if config.enable_zero_half {
        cuts.extend(separate_zero_half_cuts(mip, x_lp, &config.zero_half));
    }
    cuts
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{
        CscMatrix, CutKind, LpProblem, MipProblem, RowSense, Sense, Triplet, VarType,
        Xoshiro256PlusPlus,
    };

    /// Helper to build a `MipProblem` from dense rows.
    fn build_mip(
        rows: &[Vec<f64>],
        row_sense: Vec<RowSense>,
        rhs: Vec<f64>,
        range_val: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
        var_types: Vec<VarType>,
        obj: Vec<f64>,
    ) -> MipProblem {
        let m = rows.len();
        let n = var_types.len();
        let mut triplets = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), n);
            for (j, &v) in r.iter().enumerate() {
                if v != 0.0 {
                    triplets.push(Triplet::new(i as u32, j as u32, v));
                }
            }
        }
        let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
        let mut lp = LpProblem {
            name: "test_mip".to_string(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj,
            lower,
            upper,
            row_sense,
            rhs,
            range_val,
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        lp.ensure_csr();
        MipProblem::new(lp, var_types).unwrap()
    }

    /// Checks whether `x` satisfies all constraints and bounds of `mip` within `tol`.
    fn is_mip_feasible(mip: &MipProblem, x: &[f64], tol: f64) -> bool {
        for j in 0..mip.n_cols() {
            if x[j] < mip.lp.lower[j] - tol || x[j] > mip.lp.upper[j] + tol {
                return false;
            }
            if mip.var_types[j].is_integral() && (x[j] - x[j].round()).abs() > tol {
                return false;
            }
        }
        let act = mip.lp.eval_row_activities(x);
        for i in 0..mip.n_rows() {
            let (lo, hi) = mip.lp.row_bounds(i);
            if act[i] < lo - tol || act[i] > hi + tol {
                return false;
            }
        }
        true
    }

    /// Verifies that every feasible solution in `feasible_points` satisfies every cut in `cuts`.
    fn assert_cuts_valid_on_points(cuts: &[Cut], feasible_points: &[Vec<f64>], ctx: &str) {
        for (ci, cut) in cuts.iter().enumerate() {
            for pt in feasible_points {
                let viol = cut.violation(pt);
                assert!(
                    viol <= 1e-6,
                    "INVALID CUT ({ctx}) cut#{ci} {:?}: violated by {viol} at feasible point {:?}",
                    cut,
                    pt
                );
            }
        }
    }

    /// Enumerates all binary points `x in {0, 1}^n` feasible for `mip`.
    fn enumerate_binary_feasible(mip: &MipProblem) -> Vec<Vec<f64>> {
        let n = mip.n_cols();
        assert!(n <= 12);
        let mut out = Vec::new();
        for mask in 0u32..(1u32 << n) {
            let x: Vec<f64> = (0..n).map(|j| ((mask >> j) & 1) as f64).collect();
            if is_mip_feasible(mip, &x, 1e-9) {
                out.push(x);
            }
        }
        out
    }

    // -------------------------------------------------------------------------
    // 1. Lifted Knapsack Cover Cut unit tests
    // -------------------------------------------------------------------------

    #[test]
    fn cover_exact_up_lifting_produces_facet() {
        // 6 x0 + 5 x1 + 4 x2 + 3 x3 + 8 x4 <= 11
        // At x* = (0.6, 0.8, 0.85, 0.0, 0.0): activity = 3.6 + 4.0 + 3.4 = 11.0 <= 11.
        // Cover {0, 1, 2}: 6 + 5 + 4 = 15 > 11, minimal (6+5=11 <= 11).
        // Initial cut: x0 + x1 + x2 <= 2 (viol = 0.25).
        // Lift x4 (w=8) first: rem_cap = 11 - 8 = 3 -> max(x0+x1+x2 : 6x0+5x1+4x2 <= 3) = 0
        //   => alpha_4 = 2 - 0 = 2!
        // Lift x3 (w=3) second: rem_cap = 11 - 3 = 8 -> max(x0+x1+x2+2*x4 : ... <= 8) = 2 (x4=1!)
        //   => alpha_3 = 2 - 2 = 0 (exact sequential dependency: (0,0,0,1,1) is feasible!).
        // Exact facet: x0 + x1 + x2 + 2 x4 <= 2!
        let mip = build_mip(
            &[vec![6.0, 5.0, 4.0, 3.0, 8.0]],
            vec![RowSense::Le],
            vec![11.0],
            vec![0.0],
            vec![0.0; 5],
            vec![1.0; 5],
            vec![VarType::Binary; 5],
            vec![-1.0; 5],
        );
        let x_lp = vec![0.6, 0.8, 0.85, 0.0, 0.0];
        let cuts = separate_cover_cuts(&mip, &x_lp, &CoverConfig::default());
        assert_eq!(cuts.len(), 1);
        let cut = &cuts[0];
        assert_eq!(cut.kind, CutKind::Cover);
        assert!(cut.violation(&x_lp) >= 0.249);

        let coeff_of = |col: u32| -> f64 {
            cut.indices
                .iter()
                .position(|&c| c == col)
                .map(|p| cut.coeffs[p])
                .unwrap_or(0.0)
        };
        assert!((coeff_of(4) - 2.0).abs() < 1e-9, "expected alpha_4=2, got {:?}", cut);
        assert!((coeff_of(3) - 0.0).abs() < 1e-9, "expected alpha_3=0, got {:?}", cut);

        // Verify exact tightness on (0,0,0,1,1): weight = 11 <= 11, cut activity = 2 <= 2.
        assert!((cut.activity(&[0.0, 0.0, 0.0, 1.0, 1.0]) - 2.0).abs() < 1e-9);

        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "cover_exact_up_lifting");
    }

    #[test]
    fn cover_numerical_boundary_and_fixed_binary_safety() {
        // Near-boundary weights: (3 - 1e-9) x0 + (3 - 1e-9) x1 + (3 - 1e-9) x2 <= 6.0
        // (1, 1, 0) has weight 6.0 - 2e-9 <= 6.0, so {0, 1} is NOT a valid cover!
        // Only {0, 1, 2} (sum ~ 9 > 6) is a valid cover: x0 + x1 + x2 <= 2.
        let w = 3.0 - 1e-9;
        let mip = build_mip(
            &[vec![w, w, w]],
            vec![RowSense::Le],
            vec![6.0],
            vec![0.0],
            vec![0.0; 3],
            vec![1.0; 3],
            vec![VarType::Binary; 3],
            vec![-1.0; 3],
        );
        let cuts = separate_cover_cuts(&mip, &[0.8, 0.8, 0.4], &CoverConfig::default());
        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "cover_near_boundary");

        // Fixed binary x3 == 1 in a Ge row: 5 x0 + 5 x1 + 5 x2 + 4 x3 >= 11
        // Negated: -5 x0 - 5 x1 - 5 x2 - 4 x3 <= -11, with x3=1 => -5 x0 - 5 x1 - 5 x2 <= -7.
        // Complement all three: 5 y0 + 5 y1 + 5 y2 <= 8 => y0 + y1 + y2 <= 1 => x0 + x1 + x2 >= 2!
        let mip_ge = build_mip(
            &[vec![5.0, 5.0, 5.0, 4.0]],
            vec![RowSense::Ge],
            vec![11.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0, 1.0],
            vec![VarType::Binary; 4],
            vec![1.0; 4],
        );
        let x_lp_ge = vec![0.5, 0.5, 0.4, 1.0]; // 2.5 + 2.5 + 2.0 + 4.0 = 11.0 >= 11
        let cuts_ge = separate_cover_cuts(&mip_ge, &x_lp_ge, &CoverConfig::default());
        assert_eq!(cuts_ge.len(), 1);
        assert!((cuts_ge[0].violation(&x_lp_ge) - 0.6).abs() < 1e-9);
        let mut feas_ge = Vec::new();
        for mask in 0u32..8 {
            let pt = vec![
                ((mask >> 0) & 1) as f64,
                ((mask >> 1) & 1) as f64,
                ((mask >> 2) & 1) as f64,
                1.0,
            ];
            if is_mip_feasible(&mip_ge, &pt, 1e-9) {
                feas_ge.push(pt);
            }
        }
        assert_cuts_valid_on_points(&cuts_ge, &feas_ge, "cover_ge_fixed_binary");
    }

    #[test]
    fn cover_gns_down_lifting_cuts_where_naive_cover_fails() {
        // 4 y0 + 4 y1 + 4 y2 + 10 y3 <= 15
        // LP feasible point y* = (0.5, 0.5, 0.25, 1.0) (activity = 15.0).
        // Naive cover {0,1,3} -> y0 + y1 + y3 <= 2 has activity 2.0 (NOT violated!).
        // GNS down-lifting fixes y3 = 1 -> C_rem = 5, cover {0,1}, up-lifts y2 -> y0+y1+y2 <= 1,
        // then down-lifts y3 -> y0 + y1 + y2 + 2 y3 <= 3 (activity 3.25 -> VIOLATED by 0.25!).
        let mip = build_mip(
            &[vec![4.0, 4.0, 4.0, 10.0]],
            vec![RowSense::Le],
            vec![15.0],
            vec![0.0],
            vec![0.0; 4],
            vec![1.0; 4],
            vec![VarType::Binary; 4],
            vec![-1.0; 4],
        );
        let x_lp = vec![0.5, 0.5, 0.25, 1.0];
        let cuts = separate_cover_cuts(&mip, &x_lp, &CoverConfig::default());
        assert_eq!(cuts.len(), 1, "down-lifting should separate violated facet");
        let cut = &cuts[0];
        assert!((cut.violation(&x_lp) - 0.25).abs() < 1e-9);
        assert!((cut.rhs - 3.0).abs() < 1e-9);

        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "cover_gns_down_lifting");
    }

    #[test]
    fn cover_negative_coeffs_and_mixed_continuous_absorption() {
        // -5 x0 + 5 x1 + 5 x2 - 2 s0 + 3 s1 <= 3
        // where x0,x1,x2 binary, s0 in [0, 1] continuous, s1 in [1, 4] continuous.
        // Conservative absorption: -2 s0 >= -2 (s0 <= 1), +3 s1 >= +3 (s1 >= 1).
        // So -5 x0 + 5 x1 + 5 x2 <= 3 - (-2) - 3 = 2.
        // Complement x0 -> y0 = 1 - x0: 5 y0 + 5 x1 + 5 x2 <= 7!
        // Cover {y0, x1}: y0 + x1 <= 1 -> up-lift x2 -> y0 + x1 + x2 <= 1
        // Un-complement: -x0 + x1 + x2 <= 0!
        let mip = build_mip(
            &[vec![-5.0, 5.0, 5.0, -2.0, 3.0]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0, 1.0, 4.0],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
            ],
            vec![0.0; 5],
        );
        // LP feasible point: x0=0.4, x1=0.4, x2=0.4, s0=1.0, s1=1.0 -> -2+2+2-2+3 = 3 <= 3.
        let x_lp = vec![0.4, 0.4, 0.4, 1.0, 1.0];
        let cuts = separate_cover_cuts(&mip, &x_lp, &CoverConfig::default());
        assert_eq!(cuts.len(), 1);
        assert!(cuts[0].violation(&x_lp) > 0.39);

        // Verify valid against EVERY binary assignment with optimal continuous slack s0=1, s1=1.
        let mut feas = Vec::new();
        for mask in 0u32..8 {
            let x = vec![
                ((mask >> 0) & 1) as f64,
                ((mask >> 1) & 1) as f64,
                ((mask >> 2) & 1) as f64,
                1.0,
                1.0,
            ];
            if is_mip_feasible(&mip, &x, 1e-9) {
                feas.push(x);
            }
        }
        assert!(!feas.is_empty());
        assert_cuts_valid_on_points(&cuts, &feas, "cover_mixed_continuous");

        // Now make s0 unbounded above (upper = +inf): row MUST be skipped safely!
        let mip_unb = build_mip(
            &[vec![-5.0, 5.0, 5.0, -2.0, 3.0]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0],
            vec![1.0, 1.0, 1.0, f64::INFINITY, 4.0],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
                VarType::Continuous,
            ],
            vec![0.0; 5],
        );
        let cuts_unb = separate_cover_cuts(&mip_unb, &x_lp, &CoverConfig::default());
        assert!(cuts_unb.is_empty(), "unbounded continuous var must prevent invalid cover");
    }

    // -------------------------------------------------------------------------
    // 2. Clique Cut unit tests
    // -------------------------------------------------------------------------

    #[test]
    fn clique_cuts_bron_kerbosch_and_lifting() {
        // K4 on {0, 1, 2, 3} with x* = (0.4, 0.4, 0.4, 0.0) -> violated clique {0,1,2}
        // should be lifted to full maximal clique {0, 1, 2, 3}: x0 + x1 + x2 + x3 <= 1.
        let edges = vec![(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)];
        let g = ConflictGraph::from_var_edges(5, &edges);
        let x_lp = vec![0.4, 0.4, 0.4, 0.0, 0.5];
        let cuts = separate_clique_cuts_from_graph(&g, &x_lp, &CliqueConfig::default());
        assert!(!cuts.is_empty());
        let cut = &cuts[0];
        assert_eq!(cut.kind, CutKind::Clique);
        assert_eq!(cut.indices, vec![0, 1, 2, 3]);
        assert!((cut.rhs - 1.0).abs() < 1e-12);
        assert!((cut.violation(&x_lp) - 0.2).abs() < 1e-12);
    }

    #[test]
    fn clique_cuts_extracted_from_mip_including_negated_literals() {
        // Pairwise rows forming a 3-clique on literals {1-x0, x1, x2}:
        // Row 0: -3 x0 + 3 x1 <= 2  => 3(1-x0) + 3 x1 <= 5 => (1-x0) + x1 <= 1
        // Row 1: -3 x0 + 3 x2 <= 2  => (1-x0) + x2 <= 1
        // Row 2:  3 x1 + 3 x2 <= 5  => x1 + x2 <= 1
        let mip = build_mip(
            &[
                vec![-3.0, 3.0, 0.0],
                vec![-3.0, 0.0, 3.0],
                vec![0.0, 3.0, 3.0],
            ],
            vec![RowSense::Le; 3],
            vec![2.0, 2.0, 5.0],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![1.0; 3],
            vec![VarType::Binary; 3],
            vec![0.0; 3],
        );
        // LP feasible: x0 = 0.5 (1-x0 = 0.5), x1 = 0.5, x2 = 0.5
        // Row 0: -1.5 + 1.5 = 0 <= 2; Row 2: 1.5 + 1.5 = 3 <= 5.
        // Clique: (1 - x0) + x1 + x2 <= 1  <==>  -x0 + x1 + x2 <= 0!
        // At x*: -0.5 + 0.5 + 0.5 = 0.5 > 0 -> VIOLATED by 0.5!
        let x_lp = vec![0.5, 0.5, 0.5];
        let cuts = separate_clique_cuts(&mip, &x_lp, &CliqueConfig::default());
        assert!(!cuts.is_empty());
        assert!(cuts.iter().any(|c| (c.violation(&x_lp) - 0.5).abs() < 1e-9));

        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "clique_negated_literals");
    }

    #[test]
    fn clique_cuts_large_neighborhood_greedy_path() {
        // 70 mutually conflicting binary variables (> 64, triggers greedy weighted clique path).
        let n = 70;
        let mut g = ConflictGraph::new(n);
        for i in 0..n {
            for j in (i + 1)..n {
                g.add_var_conflict(i as u32, j as u32);
            }
        }
        g.finalize();
        let x_lp = vec![0.05; n]; // sum = 3.5 > 1.0
        let cuts = separate_clique_cuts_from_graph(&g, &x_lp, &CliqueConfig::default());
        assert!(!cuts.is_empty());
        assert_eq!(cuts[0].nnz(), n);
        assert!((cuts[0].violation(&x_lp) - 2.5).abs() < 1e-9);
    }

    // -------------------------------------------------------------------------
    // 3. Zero-Half ({0, 1/2}) Cut unit tests
    // -------------------------------------------------------------------------

    #[test]
    fn zero_half_odd_cycle_triangle_separation() {
        // Classic {0, 1/2} triangle:
        // x0 + x1 <= 1, x0 + x2 <= 1, x1 + x2 <= 1, binary.
        // Sum = 2(x0 + x1 + x2) <= 3 => x0 + x1 + x2 <= 1!
        let mip = build_mip(
            &[
                vec![1.0, 1.0, 0.0],
                vec![1.0, 0.0, 1.0],
                vec![0.0, 1.0, 1.0],
            ],
            vec![RowSense::Le; 3],
            vec![1.0, 1.0, 1.0],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![1.0; 3],
            vec![VarType::Binary; 3],
            vec![-1.0; 3],
        );
        let x_lp = vec![0.5, 0.5, 0.5];
        let cuts = separate_zero_half_cuts(&mip, &x_lp, &ZeroHalfConfig::default());
        assert!(!cuts.is_empty(), "expected zero-half cut x0+x1+x2 <= 1");
        assert!(cuts.iter().any(|c| (c.violation(&x_lp) - 0.5).abs() < 1e-9));

        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "zero_half_triangle");
    }

    #[test]
    fn zero_half_negative_bounds_and_free_integer_safety() {
        // Adversarial case 1: negative lower bound x0 in [-5, 5], x1 in [0, 5]
        // 1*x0 + 2*x1 <= 1. Point (-1, 1) is feasible!
        // Naive floor(a/2) would give x1 <= 0, cutting off (-1, 1)!
        let mip_neg = build_mip(
            &[vec![1.0, 2.0]],
            vec![RowSense::Le],
            vec![1.0],
            vec![0.0],
            vec![-5.0, 0.0],
            vec![5.0, 5.0],
            vec![VarType::Integer, VarType::Integer],
            vec![0.0, -1.0],
        );
        // At x_lp = (-5.0, 3.0): x0 is at lower bound -5, shifted y0 = x0 + 5 >= 0:
        // (y0 - 5) + 2 x1 <= 1 => y0 + 2 x1 <= 6 (EVEN RHS -> no cut, 100% valid).
        // Try RHS = 0: x0 + 2 x1 <= 0 => y0 + 2 x1 <= 5 (ODD RHS!)
        // Cut: 0*y0 + x1 <= 2 => x1 <= 2!
        let mip_neg2 = build_mip(
            &[vec![1.0, 2.0]],
            vec![RowSense::Le],
            vec![0.0],
            vec![0.0],
            vec![-5.0, 0.0],
            vec![5.0, 5.0],
            vec![VarType::Integer, VarType::Integer],
            vec![0.0, -1.0],
        );
        let x_lp2 = vec![-5.0, 2.5];
        let cuts2 = separate_zero_half_cuts(&mip_neg2, &x_lp2, &ZeroHalfConfig::default());
        assert!(!cuts2.is_empty(), "expected valid shifted zero-half cut x1 <= 2");
        assert!((cuts2[0].violation(&x_lp2) - 0.5).abs() < 1e-9);

        // Brute-force check ALL integer points in [-5..=5] x [0..=5].
        let mut feas = Vec::new();
        for x0 in -5..=5 {
            for x1 in 0..=5 {
                let pt = vec![x0 as f64, x1 as f64];
                if is_mip_feasible(&mip_neg2, &pt, 1e-9) {
                    feas.push(pt);
                }
            }
        }
        assert_cuts_valid_on_points(&cuts2, &feas, "zero_half_negative_bounds");

        // Also check mip_neg at (-1.0, 1.0) and (-4.0, 2.5).
        let cuts1 = separate_zero_half_cuts(&mip_neg, &[-4.0, 2.5], &ZeroHalfConfig::default());
        let mut feas1 = Vec::new();
        for x0 in -5..=5 {
            for x1 in 0..=5 {
                let pt = vec![x0 as f64, x1 as f64];
                if is_mip_feasible(&mip_neg, &pt, 1e-9) {
                    feas1.push(pt);
                }
            }
        }
        assert_cuts_valid_on_points(&cuts1, &feas1, "zero_half_neg_no_false_cut");

        // Adversarial case 2: FREE integer variable x0 in (-inf, +inf)!
        // Row 0: x0 + x1 <= 1
        // Row 1: -x0 + x1 <= 0
        // Neither row alone may be rounded because x0 is free with odd coeff.
        // Combining Row 0 + Row 1 cancels x0 to 0 (even!): 2 x1 <= 1 => x1 <= 0!
        let mip_free = build_mip(
            &[vec![1.0, 1.0], vec![-1.0, 1.0]],
            vec![RowSense::Le, RowSense::Le],
            vec![1.0, 0.0],
            vec![0.0, 0.0],
            vec![f64::NEG_INFINITY, 0.0],
            vec![f64::INFINITY, 10.0],
            vec![VarType::Integer, VarType::Integer],
            vec![0.0, -1.0],
        );
        let x_lp_free = vec![0.5, 0.5];
        let cuts_free = separate_zero_half_cuts(&mip_free, &x_lp_free, &ZeroHalfConfig::default());
        assert!(!cuts_free.is_empty(), "GF(2) should cancel free variable x0 and emit x1 <= 0");
        assert!((cuts_free[0].violation(&x_lp_free) - 0.5).abs() < 1e-9);
        let mut feas_free = Vec::new();
        for x0 in -10..=10 {
            for x1 in 0..=10 {
                let pt = vec![x0 as f64, x1 as f64];
                if is_mip_feasible(&mip_free, &pt, 1e-9) {
                    feas_free.push(pt);
                }
            }
        }
        assert_cuts_valid_on_points(&cuts_free, &feas_free, "zero_half_free_var");
    }

    #[test]
    fn zero_half_non_integer_and_continuous_guards() {
        // Non-integer scalable row: 0.5 x0 + 0.5 x1 <= 0.75 => scaled by 2: x0 + x1 <= 1.5 -> floor 1.
        // Plus 0.5 x0 - 0.5 x1 <= 0.25 => x0 - x1 <= 0.5 -> floor 0.
        // Sum: 2 x0 <= 1 => x0 <= 0!
        let mip_scaled = build_mip(
            &[vec![0.5, 0.5], vec![0.5, -0.5]],
            vec![RowSense::Le, RowSense::Le],
            vec![0.75, 0.25],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![VarType::Binary, VarType::Binary],
            vec![-1.0, 0.0],
        );
        let x_lp = vec![0.5, 0.5];
        let cuts = separate_zero_half_cuts(&mip_scaled, &x_lp, &ZeroHalfConfig::default());
        assert!(!cuts.is_empty());
        let feas = enumerate_binary_feasible(&mip_scaled);
        assert_cuts_valid_on_points(&cuts, &feas, "zero_half_scaled_rational");

        // Irrational / non-integer coefficients must be safely skipped!
        let mip_irr = build_mip(
            &[vec![1.37129, 2.71828]],
            vec![RowSense::Le],
            vec![3.14159],
            vec![0.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![VarType::Binary, VarType::Binary],
            vec![-1.0, -1.0],
        );
        let cuts_irr = separate_zero_half_cuts(&mip_irr, &[0.8, 0.7], &ZeroHalfConfig::default());
        assert!(cuts_irr.is_empty());

        // Continuous slack with finite bound vs unbounded continuous var.
        let mip_cont_unb = build_mip(
            &[vec![2.0, 2.0, -1.0]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, f64::INFINITY],
            vec![VarType::Binary, VarType::Binary, VarType::Continuous],
            vec![-1.0, -1.0, 0.0],
        );
        let cuts_cu =
            separate_zero_half_cuts(&mip_cont_unb, &[0.75, 0.75, 0.0], &ZeroHalfConfig::default());
        assert!(
            cuts_cu.is_empty(),
            "unbounded continuous slack must prevent invalid zero-half cut"
        );

        // Upper-bound shifted variable (x0 = 1.0 at upper bound u0 = 1):
        // Row 0: x0 + x1 + x2 <= 2, Row 1: x1 - x2 <= 0 at x* = (1.0, 0.5, 0.5).
        // Shifting x0 to u0 = 1 makes Row 0 odd; sum + (x0 <= 1) gives x0 + x1 <= 1!
        let mip_ub = build_mip(
            &[vec![1.0, 1.0, 1.0], vec![0.0, 1.0, -1.0]],
            vec![RowSense::Le, RowSense::Le],
            vec![2.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0; 3],
            vec![1.0; 3],
            vec![VarType::Binary; 3],
            vec![-1.0; 3],
        );
        let x_ub = vec![1.0, 0.5, 0.5];
        let cuts_ub = separate_zero_half_cuts(&mip_ub, &x_ub, &ZeroHalfConfig::default());
        assert!(!cuts_ub.is_empty(), "upper-bound shift should separate x0 + x1 <= 1");
        assert!((cuts_ub[0].violation(&x_ub) - 0.5).abs() < 1e-9);
        let feas_ub = enumerate_binary_feasible(&mip_ub);
        assert_cuts_valid_on_points(&cuts_ub, &feas_ub, "zero_half_upper_shift");

        // Negative odd RHS Euclidean division: -2 x0 - 2 x1 <= -1 => -x0 - x1 <= -1 (x0 + x1 >= 1).
        let mip_negrhs = build_mip(
            &[vec![-2.0, -2.0]],
            vec![RowSense::Le],
            vec![-1.0],
            vec![0.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![VarType::Binary, VarType::Binary],
            vec![1.0, 1.0],
        );
        let x_negrhs = vec![0.25, 0.25];
        let cuts_negrhs =
            separate_zero_half_cuts(&mip_negrhs, &x_negrhs, &ZeroHalfConfig::default());
        assert!(!cuts_negrhs.is_empty());
        assert!((cuts_negrhs[0].violation(&x_negrhs) - 0.5).abs() < 1e-9);
        let feas_negrhs = enumerate_binary_feasible(&mip_negrhs);
        assert_cuts_valid_on_points(&cuts_negrhs, &feas_negrhs, "zero_half_negative_rhs");
    }

    // -------------------------------------------------------------------------
    // 4. Cut Pool & Selection Engine unit tests
    // -------------------------------------------------------------------------

    #[test]
    fn cut_pool_dedup_signed_parallel_and_tighter_replacement() {
        let mut pool = CutPool::new(4, CutPoolConfig::default());

        // Insert x0 + x1 <= 2
        let c1 = Cut::new(vec![0, 1], vec![1.0, 1.0], 2.0, RowSense::Le, CutKind::Cover);
        let id1 = match pool.add_cut(c1) {
            AddCutResult::Added(id) => id,
            other => panic!("expected Added, got {:?}", other),
        };

        // Insert scaled duplicate 2 x0 + 2 x1 <= 4 -> Duplicate
        let c_dup = Cut::new(vec![0, 1], vec![2.0, 2.0], 4.0, RowSense::Le, CutKind::Cover);
        assert_eq!(pool.add_cut(c_dup), AddCutResult::Duplicate(id1));

        // Insert opposite-direction cut -x0 - x1 <= -1 (i.e. x0 + x1 >= 1) -> MUST NOT deduplicate!
        let c_opp = Cut::new(vec![0, 1], vec![-1.0, -1.0], -1.0, RowSense::Le, CutKind::Gmi);
        let id_opp = match pool.add_cut(c_opp) {
            AddCutResult::Added(id) => id,
            other => panic!("opposite half-space must be Added, got {:?}", other),
        };
        assert_ne!(id1, id_opp);
        assert_eq!(pool.len(), 2);

        // Insert strictly tighter parallel cut 3 x0 + 3 x1 <= 3 -> Replaced(id1)!
        let c_tight = Cut::new(vec![0, 1], vec![3.0, 3.0], 3.0, RowSense::Le, CutKind::Clique);
        assert_eq!(pool.add_cut(c_tight), AddCutResult::Replaced(id1));
        assert_eq!(pool.len(), 2);
        assert!((pool.get(id1).unwrap().cut.rhs - 3.0).abs() < 1e-12);

        // Ge cut -x0 - x1 >= -2 converts to x0 + x1 <= 2, dominated by 3 x0 + 3 x1 <= 3 -> Duplicate(id1).
        let c_ge = Cut::new(vec![1, 0], vec![-1.0, -1.0], -2.0, RowSense::Ge, CutKind::Mir);
        assert_eq!(pool.add_cut(c_ge), AddCutResult::Duplicate(id1));

        // Eq cut sign normalization: x2 + x3 == 1 and -2 x2 - 2 x3 == -2 deduplicate.
        let eq1 = Cut::new(vec![2, 3], vec![1.0, 1.0], 1.0, RowSense::Eq, CutKind::Conflict);
        let eq2 = Cut::new(vec![3, 2], vec![-2.0, -2.0], -2.0, RowSense::Eq, CutKind::Conflict);
        let id_eq = match pool.add_cut(eq1) {
            AddCutResult::Added(id) => id,
            other => panic!("expected Added for eq1, got {:?}", other),
        };
        assert_eq!(pool.add_cut(eq2), AddCutResult::Duplicate(id_eq));

        // Invalid cuts rejected with exact reasons.
        assert_eq!(
            pool.add_cut(Cut::new(vec![0], vec![f64::NAN], 1.0, RowSense::Le, CutKind::Gmi)),
            AddCutResult::Rejected(RejectReason::NonFinite)
        );
        assert_eq!(
            pool.add_cut(Cut::new(vec![9], vec![1.0], 1.0, RowSense::Le, CutKind::Gmi)),
            AddCutResult::Rejected(RejectReason::IndexOutOfBounds)
        );
        assert_eq!(
            pool.add_cut(Cut::new(vec![0], vec![0.0], 1.0, RowSense::Le, CutKind::Gmi)),
            AddCutResult::Rejected(RejectReason::EmptyOrZeroNorm)
        );
    }

    #[test]
    fn cut_pool_capacity_eviction_preserves_active_and_reselects_replaced() {
        let mut cfg = CutPoolConfig::default();
        cfg.max_pool_size = 3;
        let mut pool = CutPool::new(4, cfg);

        let id1 = match pool.add_cut(Cut::new(vec![0], vec![1.0], 0.8, RowSense::Le, CutKind::Cover)) {
            AddCutResult::Added(id) => id,
            _ => unreachable!(),
        };
        let _id2 = pool.add_cut(Cut::new(vec![1], vec![1.0], 0.8, RowSense::Le, CutKind::Cover));
        let _id3 = pool.add_cut(Cut::new(vec![2], vec![1.0], 0.8, RowSense::Le, CutKind::Cover));

        // Select id1 (now active), with zero objective and x_lp == incumbent (NaN-free guard test).
        let x = vec![0.9, 0.0, 0.0, 0.0];
        let sel = pool.select_cuts(&x, &[0.0; 4], &[VarType::Binary; 4], Some(&x), 5);
        assert_eq!(sel.len(), 1);
        assert_eq!(sel[0].id, id1);
        assert!(sel[0].score.total.is_finite());

        // Adding a 4th cut triggers eviction of an INACTIVE cut, keeping active id1 intact.
        let _id4 = pool.add_cut(Cut::new(vec![3], vec![1.0], 0.8, RowSense::Le, CutKind::Cover));
        assert_eq!(pool.len(), 3);
        assert!(pool.get(id1).unwrap().active);

        // Replacing active id1 with a strictly tighter cut resets active = false so it can be re-selected.
        assert_eq!(
            pool.add_cut(Cut::new(vec![0], vec![1.0], 0.5, RowSense::Le, CutKind::Cover)),
            AddCutResult::Replaced(id1)
        );
        assert!(!pool.get(id1).unwrap().active);
        let sel2 = pool.select_cuts(&[0.7, 0.0, 0.0, 0.0], &[1.0; 4], &[VarType::Binary; 4], None, 5);
        assert_eq!(sel2.len(), 1);
        assert_eq!(sel2[0].id, id1);
    }

    #[test]
    fn cut_pool_guards_scoring_orthogonality_and_aging() {
        let mut cfg = CutPoolConfig::default();
        cfg.max_parallelism = 0.90;
        cfg.max_dynamic_range = 1e4;
        cfg.max_abs_nnz_floor = 2;
        cfg.max_density = 0.50;
        cfg.max_age_inactive = 3;
        cfg.max_pool_age = 5;

        let mut pool = CutPool::new(6, cfg);

        // Dynamic range guard rejects 1e6 : 1 cut.
        let bad_dr = Cut::new(vec![0, 1], vec![1e6, 1.0], 10.0, RowSense::Le, CutKind::Gmi);
        assert_eq!(pool.add_cut(bad_dr), AddCutResult::Rejected(RejectReason::DynamicRange));

        // Density guard rejects 4/6 > 0.50 since 4 > max_abs_nnz_floor (2).
        let bad_dense = Cut::new(
            vec![0, 1, 2, 3],
            vec![1.0, 1.0, 1.0, 1.0],
            1.0,
            RowSense::Le,
            CutKind::Cover,
        );
        assert_eq!(pool.add_cut(bad_dense), AddCutResult::Rejected(RejectReason::TooDense));

        // Add 3 violated cuts: two nearly parallel (cos ~ 0.98 > 0.90), one orthogonal (cos = 0).
        let c_a = Cut::new(vec![0, 1], vec![1.0, 0.05], 0.5, RowSense::Le, CutKind::Cover);
        let c_b = Cut::new(vec![0, 1], vec![1.0, 0.10], 0.5, RowSense::Le, CutKind::Cover);
        let c_orth = Cut::new(vec![2, 3], vec![1.0, 1.0], 0.5, RowSense::Le, CutKind::Clique);
        let mut c_loc = Cut::new(vec![4, 5], vec![1.0, 1.0], 0.5, RowSense::Le, CutKind::ZeroHalf);
        c_loc.is_local = true;

        assert!(c_a.parallelism(&c_b) > 0.90);
        assert!(c_a.parallelism(&c_orth) < 1e-12);

        let stats = pool.add_cuts([c_a, c_b, c_orth, c_loc]);
        assert_eq!(stats.added, 4);

        let x_lp = vec![0.9, 0.9, 0.8, 0.8, 0.8, 0.8];
        let obj = vec![1.0, 0.0, 1.0, 1.0, 1.0, 1.0];
        let var_types = vec![VarType::Binary; 6];
        let inc = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        let selected = pool.select_cuts(&x_lp, &obj, &var_types, Some(&inc), 10);
        // Of c_a and c_b only ONE may be selected because cos > 0.90; c_orth and c_loc both selected.
        assert_eq!(selected.len(), 3);
        for i in 0..selected.len() {
            for j in (i + 1)..selected.len() {
                assert!(
                    selected[i].cut.parallelism(&selected[j].cut) <= 0.90 + 1e-12,
                    "selected batch violated max_parallelism"
                );
            }
        }
        assert_eq!(pool.active_count(), 3);

        // Remove local cuts -> drops c_loc.
        let removed_local = pool.remove_local_cuts();
        assert_eq!(removed_local.len(), 1);
        assert_eq!(pool.active_count(), 2);

        // Aging: evaluate at x_slack where active cuts are NOT binding and inactive cut is NOT violated.
        let x_slack = vec![0.0; 6];
        let keep_id = selected[0].id;
        for round in 0..3 {
            // Keep keep_id alive via dual multiplier, let the other active cut age out at round 3.
            let aging = pool.update_activity(&x_slack, Some(&[(keep_id, 0.5)]));
            if round < 2 {
                assert!(aging.deactivated.is_empty());
            } else {
                assert_eq!(aging.deactivated.len(), 1);
                assert_ne!(aging.deactivated[0], keep_id);
            }
        }
        assert_eq!(pool.active_count(), 1);

        // Continue aging at x_slack until inactive cuts reach max_pool_age = 5 and are purged.
        let mut total_purged = 0;
        for _ in 0..6 {
            let aging = pool.update_activity(&x_slack, Some(&[(keep_id, 0.5)]));
            total_purged += aging.purged;
        }
        assert_eq!(total_purged, 2);
        assert_eq!(pool.len(), 1);
    }

    // -------------------------------------------------------------------------
    // 5. Brute-force integer-validity audit across 240+ random MILP instances!
    // -------------------------------------------------------------------------

    #[test]
    fn brute_force_audit_240_random_binary_and_milp_instances() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xC0DE_2026_1226);

        let mut total_cover_cuts = 0usize;
        let mut total_clique_cuts = 0usize;
        let mut total_zh_cuts = 0usize;

        // Part A: 160 random pure-binary multi-row instances (n = 5..=8, mixed signs, Le/Ge/Eq/Range).
        for inst in 0..160 {
            let n = rng.gen_range_usize(5, 9);
            let m = rng.gen_range_usize(2, 7);

            // Generate at least one known feasible binary anchor x_feas so instances are non-empty.
            let x_feas: Vec<f64> = (0..n).map(|_| rng.next_usize(2) as f64).collect();

            let mut rows = Vec::with_capacity(m);
            let mut senses = Vec::with_capacity(m);
            let mut rhss = Vec::with_capacity(m);
            let mut ranges = Vec::with_capacity(m);

            for _ in 0..m {
                let mut r = vec![0.0; n];
                let mut act_feas = 0.0;
                for j in 0..n {
                    if rng.next_usize(10) < 7 {
                        let c = (rng.gen_range_usize(0, 15) as i64 - 5) as f64;
                        r[j] = c;
                        act_feas += c * x_feas[j];
                    }
                }
                let sense_pick = rng.next_usize(10);
                let (sense, rhs, rval) = if sense_pick < 6 {
                    // Le
                    let slack = rng.gen_range_usize(0, 8) as f64;
                    (RowSense::Le, act_feas + slack, 0.0)
                } else if sense_pick < 8 {
                    // Ge
                    let slack = rng.gen_range_usize(0, 8) as f64;
                    (RowSense::Ge, act_feas - slack, 0.0)
                } else if sense_pick == 8 {
                    // Range
                    let lo_slack = rng.gen_range_usize(0, 5) as f64;
                    let hi_slack = rng.gen_range_usize(0, 5) as f64;
                    (RowSense::Range, act_feas - lo_slack, lo_slack + hi_slack)
                } else {
                    // Eq
                    (RowSense::Eq, act_feas, 0.0)
                };
                rows.push(r);
                senses.push(sense);
                rhss.push(rhs);
                ranges.push(rval);
            }

            let mip = build_mip(
                &rows,
                senses,
                rhss,
                ranges,
                vec![0.0; n],
                vec![1.0; n],
                vec![VarType::Binary; n],
                vec![-1.0; n],
            );

            let feas = enumerate_binary_feasible(&mip);
            assert!(!feas.is_empty());

            // Construct a fractional test point (either convex combination of feasible points
            // perturbed or a random fractional vector in [0, 1]^n). Cuts MUST remain valid for
            // ALL integer feasible solutions regardless of whether x_lp is LP-feasible!
            let x_lp: Vec<f64> = if inst % 2 == 0 {
                // Random fractional vector with some 0s, 1s, and fractions (exercises down-lifting too).
                (0..n)
                    .map(|_| match rng.next_usize(5) {
                        0 => 0.0,
                        1 => 1.0,
                        _ => rng.gen_range_f64(0.15, 0.85),
                    })
                    .collect()
            } else {
                // Perturbed midpoint of feasible anchor toward 0.5.
                (0..n)
                    .map(|j| 0.5 * x_feas[j] + 0.5 * rng.gen_range_f64(0.2, 0.8))
                    .collect()
            };

            let cover_cuts = separate_cover_cuts(&mip, &x_lp, &CoverConfig::default());
            let clique_cuts = separate_clique_cuts(&mip, &x_lp, &CliqueConfig::default());
            let zh_cuts = separate_zero_half_cuts(&mip, &x_lp, &ZeroHalfConfig::default());

            assert_cuts_valid_on_points(&cover_cuts, &feas, &format!("bin_inst_{inst}_cover"));
            assert_cuts_valid_on_points(&clique_cuts, &feas, &format!("bin_inst_{inst}_clique"));
            assert_cuts_valid_on_points(&zh_cuts, &feas, &format!("bin_inst_{inst}_zh"));

            // Every emitted cut must genuinely cut off x_lp!
            for c in cover_cuts
                .iter()
                .chain(clique_cuts.iter())
                .chain(zh_cuts.iter())
            {
                assert!(c.violation(&x_lp) >= 1e-4);
            }

            total_cover_cuts += cover_cuts.len();
            total_clique_cuts += clique_cuts.len();
            total_zh_cuts += zh_cuts.len();
        }

        // Part B: 80 random MIXED-INTEGER + CONTINUOUS instances (binary + general integer with
        // negative bounds + bounded/unbounded continuous variables).
        for inst in 0..80 {
            // 4 binaries + 2 general integers in [-2, 2] + 1 continuous in [-1, 3] (or unbounded).
            let n = 7;
            let var_types = vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Integer,
                VarType::Integer,
                VarType::Continuous,
            ];
            let cont_unbounded = inst % 4 == 0;
            let lower = vec![0.0, 0.0, 0.0, 0.0, -2.0, -1.0, -1.0];
            let upper = vec![
                1.0,
                1.0,
                1.0,
                1.0,
                2.0,
                2.0,
                if cont_unbounded { f64::INFINITY } else { 3.0 },
            ];

            let m = rng.gen_range_usize(2, 5);
            let mut rows = Vec::with_capacity(m);
            let mut senses = Vec::with_capacity(m);
            let mut rhss = Vec::with_capacity(m);
            let mut ranges = Vec::with_capacity(m);

            for _ in 0..m {
                let mut r = vec![0.0; n];
                for j in 0..6 {
                    if rng.next_usize(10) < 7 {
                        r[j] = (rng.gen_range_usize(0, 11) as i64 - 4) as f64;
                    }
                }
                // Continuous coeff (sometimes 0, positive, or negative).
                r[6] = match rng.next_usize(4) {
                    0 => 0.0,
                    1 => 1.0,
                    2 => -1.0,
                    _ => 2.0,
                };
                let rhs = (rng.gen_range_usize(0, 14) as i64 - 3) as f64;
                let sense = if rng.next_usize(3) == 0 {
                    RowSense::Ge
                } else {
                    RowSense::Le
                };
                rows.push(r);
                senses.push(sense);
                rhss.push(rhs);
                ranges.push(0.0);
            }

            let mip = build_mip(
                &rows,
                senses,
                rhss,
                ranges,
                lower.clone(),
                upper.clone(),
                var_types,
                vec![-1.0; n],
            );

            // Enumerate all integer assignments (16 * 5 * 4 = 320) and test sample continuous values
            // (including extreme bounds -1.0, 0.0, 3.0, or 10.0 if unbounded).
            let cont_samples: &[f64] = if cont_unbounded {
                &[-1.0, 0.0, 3.0, 25.0]
            } else {
                &[-1.0, 0.0, 1.5, 3.0]
            };
            let mut feas = Vec::new();
            for mask in 0u32..16 {
                for g0 in -2..=2 {
                    for g1 in -1..=2 {
                        for &cval in cont_samples {
                            let pt = vec![
                                ((mask >> 0) & 1) as f64,
                                ((mask >> 1) & 1) as f64,
                                ((mask >> 2) & 1) as f64,
                                ((mask >> 3) & 1) as f64,
                                g0 as f64,
                                g1 as f64,
                                cval,
                            ];
                            if is_mip_feasible(&mip, &pt, 1e-9) {
                                feas.push(pt);
                            }
                        }
                    }
                }
            }
            if feas.is_empty() {
                continue;
            }

            let x_lp = vec![
                rng.gen_range_f64(0.1, 0.9),
                rng.gen_range_f64(0.1, 0.9),
                rng.gen_range_f64(0.1, 0.9),
                rng.gen_range_f64(0.1, 0.9),
                rng.gen_range_f64(-1.8, 1.8),
                rng.gen_range_f64(-0.8, 1.8),
                0.0,
            ];

            let cover_cuts = separate_cover_cuts(&mip, &x_lp, &CoverConfig::default());
            let clique_cuts = separate_clique_cuts(&mip, &x_lp, &CliqueConfig::default());
            let zh_cuts = separate_zero_half_cuts(&mip, &x_lp, &ZeroHalfConfig::default());

            assert_cuts_valid_on_points(&cover_cuts, &feas, &format!("milp_inst_{inst}_cover"));
            assert_cuts_valid_on_points(&clique_cuts, &feas, &format!("milp_inst_{inst}_clique"));
            assert_cuts_valid_on_points(&zh_cuts, &feas, &format!("milp_inst_{inst}_zh"));

            total_cover_cuts += cover_cuts.len();
            total_clique_cuts += clique_cuts.len();
            total_zh_cuts += zh_cuts.len();
        }

        // Verify all three cut families actually separated a substantial number of cuts!
        assert!(
            total_cover_cuts >= 50,
            "expected many cover cuts across 240 instances, got {total_cover_cuts}"
        );
        assert!(
            total_clique_cuts >= 50,
            "expected many clique cuts across 240 instances, got {total_clique_cuts}"
        );
        assert!(
            total_zh_cuts >= 50,
            "expected many zero-half cuts across 240 instances, got {total_zh_cuts}"
        );
    }

    #[test]
    fn combined_separator_into_cut_pool_end_to_end() {
        // Structured binary instance triggering Cover + Clique + Zero-Half simultaneously,
        // routed through CutPool scoring and orthogonality-filtered selection.
        let mip = build_mip(
            &[
                vec![4.0, 4.0, 4.0, 10.0, 0.0, 0.0], // Down-lifted cover row
                vec![1.0, 1.0, 0.0, 0.0, 1.0, 0.0],  // Triangle/clique row 1
                vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0],  // Triangle/clique row 2
                vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0],  // Triangle/clique row 3
            ],
            vec![RowSense::Le; 4],
            vec![15.0, 1.0, 1.0, 1.0],
            vec![0.0; 4],
            vec![0.0; 6],
            vec![1.0; 6],
            vec![VarType::Binary; 6],
            vec![-1.0; 6],
        );
        let x_lp = vec![0.5, 0.5, 0.25, 1.0, 0.0, 0.5];
        let graph = ConflictGraph::from_mip(&mip, 128);
        let cuts = separate_combinatorial_cuts(
            &mip,
            &x_lp,
            Some(&graph),
            &CombCutConfig::all_enabled(),
        );
        assert!(!cuts.is_empty());

        let feas = enumerate_binary_feasible(&mip);
        assert_cuts_valid_on_points(&cuts, &feas, "end_to_end_comb");

        let mut pool = CutPool::new(mip.n_cols(), CutPoolConfig::default());
        let batch = pool.add_cuts(cuts);
        assert!(batch.added >= 1);

        let selected = pool.select_cuts(
            &x_lp,
            &mip.lp.obj,
            &mip.var_types,
            Some(&feas[0]),
            10,
        );
        assert!(!selected.is_empty());
        for sc in &selected {
            assert!(sc.cut.violation(&x_lp) >= 1e-4);
            assert!(sc.score.total > 0.0);
        }
    }

    #[test]
    fn regression_tiny_nonzero_coeff_unbounded_and_huge_bound() {
        // Repro 1a (Cover): 6 x0 + 5 x1 + 4 x2 - 1e-13 * s <= 11, s in [0, +inf)
        let mip_cov = build_mip(
            &[vec![6.0, 5.0, 4.0, -1e-13]],
            vec![RowSense::Le],
            vec![11.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, f64::INFINITY],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
            ],
            vec![-1.0, -1.0, -1.0, 0.0],
        );
        let cov_cuts = separate_cover_cuts(&mip_cov, &[0.6, 0.8, 0.85, 0.0], &CoverConfig::default());
        assert!(
            cov_cuts.is_empty(),
            "tiny nonzero coeff on unbounded continuous var must not emit invalid cover cut: {:?}",
            cov_cuts
        );

        // Repro 1b (Clique): pairwise 3 x_i + 3 x_j - 1e-13 * s <= 5, s in [0, +inf)
        let mip_clq = build_mip(
            &[
                vec![3.0, 3.0, 0.0, -1e-13],
                vec![3.0, 0.0, 3.0, -1e-13],
                vec![0.0, 3.0, 3.0, -1e-13],
            ],
            vec![RowSense::Le; 3],
            vec![5.0, 5.0, 5.0],
            vec![0.0; 3],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, f64::INFINITY],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Continuous,
            ],
            vec![-1.0, -1.0, -1.0, 0.0],
        );
        let clq_cuts = separate_clique_cuts(&mip_clq, &[0.6, 0.6, 0.6, 0.0], &CliqueConfig::default());
        assert!(
            clq_cuts.is_empty(),
            "tiny nonzero coeff on unbounded continuous var must not emit invalid clique cut: {:?}",
            clq_cuts
        );

        // Repro 2a (Zero-Half unbounded): 2 x0 + 2 x1 - 1e-13 * s <= 3, s in [0, +inf)
        let mip_zh_unb = build_mip(
            &[vec![2.0, 2.0, -1e-13]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, f64::INFINITY],
            vec![VarType::Binary, VarType::Binary, VarType::Continuous],
            vec![-1.0, -1.0, 0.0],
        );
        let zh_unb =
            separate_zero_half_cuts(&mip_zh_unb, &[0.75, 0.75, 0.0], &ZeroHalfConfig::default());
        assert!(
            zh_unb.is_empty(),
            "tiny nonzero coeff on unbounded continuous var must not emit invalid zero-half cut: {:?}",
            zh_unb
        );

        // Repro 2b (Zero-Half huge bound): 2 x0 + 2 x1 - 1e-13 * s <= 3, s in [0, 1e15]
        // Point [1, 1, 1e14] is feasible (4 - 10 = -6 <= 3)!
        let mip_zh_huge = build_mip(
            &[vec![2.0, 2.0, -1e-13]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1e15],
            vec![VarType::Binary, VarType::Binary, VarType::Continuous],
            vec![-1.0, -1.0, 0.0],
        );
        let zh_huge =
            separate_zero_half_cuts(&mip_zh_huge, &[0.75, 0.75, 0.0], &ZeroHalfConfig::default());
        assert_cuts_valid_on_points(&zh_huge, &[vec![1.0, 1.0, 1e14]], "zh_huge_bound_tiny_coeff");
        assert!(zh_huge.is_empty());

        // Repro 2c (Zero-Half tiny coeff on huge-bound integer var): 2 x0 + 2 x1 - 1e-13 * z <= 3, z in [0, 1e15]
        let mip_zh_int_huge = build_mip(
            &[vec![2.0, 2.0, -1e-13]],
            vec![RowSense::Le],
            vec![3.0],
            vec![0.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1e15],
            vec![VarType::Binary, VarType::Binary, VarType::Integer],
            vec![-1.0, -1.0, 0.0],
        );
        let zh_int_huge =
            separate_zero_half_cuts(&mip_zh_int_huge, &[0.75, 0.75, 0.0], &ZeroHalfConfig::default());
        assert_cuts_valid_on_points(
            &zh_int_huge,
            &[vec![1.0, 1.0, 1e14]],
            "zh_int_huge_bound_tiny_coeff",
        );
        assert!(zh_int_huge.is_empty());
    }

    #[test]
    fn regression_pool_eq_distinct_rhs_and_local_to_global_upgrade() {
        let mut pool = CutPool::new(4, CutPoolConfig::default());

        // (a) Parallel Eq cuts with different RHS must NOT be deduplicated.
        let eq_a = Cut::new(vec![0, 1], vec![1.0, 1.0], 1.0, RowSense::Eq, CutKind::Conflict);
        let eq_b = Cut::new(vec![0, 1], vec![1.0, 1.0], 2.0, RowSense::Eq, CutKind::Conflict);
        let id_a = match pool.add_cut(eq_a) {
            AddCutResult::Added(id) => id,
            other => panic!("expected Added for eq_a, got {:?}", other),
        };
        let id_b = match pool.add_cut(eq_b) {
            AddCutResult::Added(id) => id,
            other => panic!("distinct Eq RHS must be Added, got {:?}", other),
        };
        assert_ne!(id_a, id_b);
        assert_eq!(pool.len(), 2);

        // (b) Local Le cut upgraded to global when identical global Le cut arrives.
        let mut local_le = Cut::new(vec![0, 1], vec![1.0, 1.0], 1.0, RowSense::Le, CutKind::Cover);
        local_le.is_local = true;
        let id_le = match pool.add_cut(local_le) {
            AddCutResult::Added(id) => id,
            other => panic!("expected Added for local_le, got {:?}", other),
        };
        assert!(pool.get(id_le).unwrap().cut.is_local);

        let global_le = Cut::new(vec![0, 1], vec![2.0, 2.0], 2.0, RowSense::Le, CutKind::Cover);
        assert_eq!(pool.add_cut(global_le), AddCutResult::Replaced(id_le));
        assert!(!pool.get(id_le).unwrap().cut.is_local);

        // Local Eq cut upgraded to global when identical global Eq cut arrives.
        let mut local_eq = Cut::new(vec![2, 3], vec![1.0, 1.0], 1.0, RowSense::Eq, CutKind::Conflict);
        local_eq.is_local = true;
        let id_leq = match pool.add_cut(local_eq) {
            AddCutResult::Added(id) => id,
            other => panic!("expected Added for local_eq, got {:?}", other),
        };
        let global_eq = Cut::new(vec![2, 3], vec![-1.0, -1.0], -1.0, RowSense::Eq, CutKind::Conflict);
        assert_eq!(pool.add_cut(global_eq), AddCutResult::Replaced(id_leq));
        assert!(!pool.get(id_leq).unwrap().cut.is_local);

        // remove_local_cuts() must preserve both upgraded global cuts!
        let removed = pool.remove_local_cuts();
        assert!(removed.is_empty());
        assert!(pool.get(id_le).is_some());
        assert!(pool.get(id_leq).is_some());
    }
}
