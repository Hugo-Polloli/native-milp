//! Core intermediate representation and low-level sparse primitives for `native-milp`.
//!
//! Zero external dependencies (`std` only). Designed for cache-friendly, deterministic
//! MILP and LP solving across presolve, simplex/barrier, cuts, heuristics, and branch-and-cut.

pub mod basis;
pub mod cut;
pub mod error;
pub mod matrix;
pub mod postsolve;
pub mod problem;
pub mod rng;
pub mod solution;
pub mod sparse_vec;
pub mod tol;

pub use basis::{Basis, BasisStatus};
pub use cut::{Cut, CutKind};
pub use error::CoreError;
pub use matrix::{CscMatrix, CsrMatrix, Triplet};
pub use postsolve::{PresolvePostsolve, UndoOp, UndoStack};
pub use problem::{LpProblem, MipProblem, RowSense, Sense, VarType};
pub use rng::Xoshiro256PlusPlus;
pub use solution::{compute_mip_gap, LpSolution, LpStatus, MipSolution, MipStatus};
pub use sparse_vec::{IndexedVec, SparseVec};
pub use tol::{
    Tolerances, FEAS_TOL, INT_TOL, MIP_ABS_GAP_TOL, MIP_REL_GAP_TOL, OPT_TOL, PIVOT_TOL, ZERO_TOL,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn random_sparse_matrix_csc_csr_and_indexed_vec_stress() {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226);
        let m = 120;
        let n = 180;
        let mut triplets = Vec::with_capacity(2000);
        for _ in 0..2000 {
            let r = rng.next_usize(m) as u32;
            let c = rng.next_usize(n) as u32;
            let v = rng.gen_range_f64(-5.0, 5.0);
            triplets.push(Triplet::new(r, c, v));
        }

        let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
        assert!(csc.is_sorted_and_unique());
        let csr = csc.to_csr();
        assert!(csr.is_sorted_and_unique());
        assert_eq!(csr.to_csc(), csc);

        // Compare SpMV via CSC, CSR, and IndexedVec accumulation.
        let x: Vec<f64> = (0..n).map(|_| rng.gen_range_f64(-2.0, 2.0)).collect();
        let mut y_csc = vec![0.0; m];
        let mut y_csr = vec![0.0; m];
        csc.mul_vec(&x, &mut y_csc);
        csr.mul_vec(&x, &mut y_csr);

        let mut iv = IndexedVec::new(m);
        for (j, &xj) in x.iter().enumerate() {
            let (rows, vals) = csc.col(j);
            iv.axpy_sparse(xj, rows, vals);
        }
        for i in 0..m {
            assert!((y_csc[i] - y_csr[i]).abs() < 1e-11);
            assert!((y_csc[i] - iv.get(i)).abs() < 1e-11);
        }
        iv.clear();
        assert_eq!(iv.nnz(), 0);
        assert!(iv.dense_values().iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tolerance_constants_match_spec() {
        assert_eq!(FEAS_TOL, 1e-7);
        assert_eq!(INT_TOL, 1e-6);
        assert_eq!(OPT_TOL, 1e-7);
        assert_eq!(PIVOT_TOL, 1e-9);
        let t = Tolerances::default();
        assert!(t.is_integer(3.0 + 5e-7));
        assert!(!t.is_integer(3.0 + 5e-5));
        assert!(t.within_bounds(-5e-8, 0.0, 1.0));
        assert!(!t.within_bounds(-1e-5, 0.0, 1.0));
    }

    #[test]
    fn validation_catches_bad_bounds_and_dimensions() {
        let mut lp = LpProblem::empty("bad", Sense::Max);
        lp.csc = CscMatrix::zeros(1, 2);
        lp.obj = vec![1.0, 2.0];
        lp.lower = vec![5.0, 0.0];
        lp.upper = vec![2.0, 1.0]; // invalid: 5.0 > 2.0
        lp.row_sense = vec![RowSense::Le];
        lp.rhs = vec![10.0];
        lp.range_val = vec![0.0];
        assert!(matches!(lp.validate(), Err(CoreError::InvalidBounds { col: 0, .. })));

        lp.lower[0] = 0.0;
        assert!(lp.validate().is_ok());

        // Mismatched var_types length
        let err = MipProblem::new(lp, vec![VarType::Binary]);
        assert!(matches!(err, Err(CoreError::DimensionMismatch { .. })));
    }

    #[test]
    fn indexed_vec_resize_and_scatter_scaled() {
        let mut iv = IndexedVec::new(8);
        iv.scatter_scaled(&[1, 3, 1], &[2.0, -4.0, 1.0], 0.5);
        assert_eq!(iv.nnz(), 2);
        assert_eq!(iv.get(1), 1.5);
        assert_eq!(iv.get(3), -2.0);
        let sv = iv.to_sparse_vec();
        assert_eq!(sv.nnz(), 2);

        iv.resize(32);
        assert_eq!(iv.dim(), 32);
        assert_eq!(iv.nnz(), 0);
        assert!(iv.dense_values().iter().all(|&v| v == 0.0));
        iv.add(31, 9.0);
        assert_eq!(iv.get(31), 9.0);
    }

    #[test]
    fn cut_dynamic_range_and_unsorted_parallelism() {
        let c1 = Cut::new(vec![2, 0], vec![4.0, 3.0], 5.0, RowSense::Le, CutKind::ZeroHalf);
        let c2 = Cut::new(vec![0, 2], vec![3.0, 4.0], 5.0, RowSense::Le, CutKind::Conflict);
        assert!((c1.parallelism(&c2) - 1.0).abs() < 1e-12);
        assert!((c1.dynamic_range() - (4.0 / 3.0)).abs() < 1e-12);
    }
}
