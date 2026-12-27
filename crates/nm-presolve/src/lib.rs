//! Multi-round algebraic MILP presolver and exact `UndoStack` postsolve verification.
//!
//! Pure Rust, zero external crate dependencies (`nm-core` and `std` only).

mod model;
mod passes;
pub mod verify;

use nm_core::{CoreError, MipProblem, Tolerances, UndoStack};

use crate::model::WorkModel;

pub use verify::{
    verify_mip_feasible, verify_postsolve, FeasibilityReport, PostsolveCheck, PostsolveVerifyError,
};

/// Outcome status of presolve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PresolveStatus {
    /// Reduced problem is ready to be solved by LP/MIP engines.
    Reduced = 0,
    /// Presolve eliminated all variables and proved optimality directly.
    /// Optimal objective is `reduced.lp.obj_offset`, and optimal primal is
    /// `undo.uncrush_primal(&[])`.
    Solved = 1,
    /// Presolve proved the problem has no feasible solution.
    Infeasible = 2,
    /// Presolve detected an unbounded improving ray on a variable without proving infeasibility.
    UnboundedOrInfeasible = 3,
}

/// Configuration knobs for multi-round algebraic presolve.
#[derive(Debug, Clone)]
pub struct PresolveConfig {
    pub max_rounds: usize,
    pub tol: Tolerances,
    pub enable_row_singleton: bool,
    pub enable_col_singleton: bool,
    pub enable_forcing_redundant: bool,
    pub enable_bound_strengthening: bool,
    pub enable_coeff_tightening: bool,
    pub enable_doubleton_eq: bool,
    pub enable_parallel_rows: bool,
    pub enable_parallel_cols: bool,
    pub enable_dual_fixing: bool,
    /// Enable implied-free variable substitution from sparse equality rows (including degree-2 flow nodes).
    pub enable_implied_free_subst: bool,
    /// Enable dual-implied equality forcing on single-lock inequalities (e.g. zero-cost binary pairs).
    pub enable_dual_implied_eq: bool,
    /// Enable merging of duplicate indicator binary column singletons sharing the same variable bound.
    pub enable_vub_singleton_merge: bool,
    /// Maximum row length eligible for column singleton substitution.
    pub max_subst_row_nnz: usize,
    /// Maximum number of additional rows touched by doubleton substitution.
    pub max_fill_in: usize,
    /// Maximum coefficient ratio `|a_other / a_pivot|` allowed in substitutions.
    pub max_pivot_ratio: f64,
    /// Minimum absolute pivot magnitude allowed in substitutions.
    pub min_pivot_abs: f64,
    /// Maximum finite bound magnitude accepted when creating derived bounds.
    pub max_finite_bound: f64,
}

impl Default for PresolveConfig {
    fn default() -> Self {
        Self {
            max_rounds: 20,
            tol: Tolerances::default(),
            enable_row_singleton: true,
            enable_col_singleton: true,
            enable_forcing_redundant: true,
            enable_bound_strengthening: true,
            enable_coeff_tightening: true,
            enable_doubleton_eq: true,
            enable_parallel_rows: true,
            enable_parallel_cols: true,
            enable_dual_fixing: true,
            enable_implied_free_subst: true,
            enable_dual_implied_eq: true,
            enable_vub_singleton_merge: true,
            max_subst_row_nnz: 64,
            max_fill_in: 16,
            max_pivot_ratio: 1e6,
            min_pivot_abs: 1e-6,
            max_finite_bound: 1e15,
        }
    }
}

/// Detailed reduction counters collected during presolve.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PresolveStats {
    pub rounds: usize,
    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub reduced_rows: usize,
    pub reduced_cols: usize,
    pub reduced_nnz: usize,
    pub empty_rows_removed: usize,
    pub empty_cols_removed: usize,
    pub fixed_vars_removed: usize,
    pub row_singletons_removed: usize,
    pub col_singletons_removed: usize,
    pub redundant_rows_removed: usize,
    pub forcing_rows_applied: usize,
    pub bounds_tightened: usize,
    pub coeffs_tightened: usize,
    pub doubleton_eqs_eliminated: usize,
    pub parallel_rows_removed: usize,
    pub parallel_cols_merged: usize,
    pub dual_fixed_vars: usize,
    pub implied_free_substs: usize,
    pub dual_implied_eqs: usize,
    pub vub_singletons_merged: usize,
}

impl PresolveStats {
    /// Total number of discrete reduction events applied across all passes.
    pub fn total_reductions(&self) -> usize {
        self.empty_rows_removed
            + self.empty_cols_removed
            + self.fixed_vars_removed
            + self.row_singletons_removed
            + self.col_singletons_removed
            + self.redundant_rows_removed
            + self.forcing_rows_applied
            + self.bounds_tightened
            + self.coeffs_tightened
            + self.doubleton_eqs_eliminated
            + self.parallel_rows_removed
            + self.parallel_cols_merged
            + self.dual_fixed_vars
            + self.implied_free_substs
            + self.dual_implied_eqs
            + self.vub_singletons_merged
    }
}

/// Result of running algebraic presolve on a `MipProblem`.
#[derive(Debug, Clone)]
pub struct PresolveResult {
    pub status: PresolveStatus,
    pub reduced: MipProblem,
    pub undo: UndoStack,
    pub stats: PresolveStats,
}

/// Runs multi-round algebraic presolve with default configuration.
pub fn presolve_default(problem: &MipProblem) -> Result<PresolveResult, CoreError> {
    presolve(problem, &PresolveConfig::default())
}

/// Runs multi-round algebraic presolve on `problem` according to `config`.
///
/// Every variable elimination pushes an exact `nm_core::UndoOp` onto `result.undo`.
/// Objective constant shifts from eliminated variables are folded directly into
/// `result.reduced.lp.obj_offset` so `reduced.lp.eval_obj(x_red) == orig.lp.eval_obj(uncrush(x_red))`.
pub fn presolve(
    problem: &MipProblem,
    config: &PresolveConfig,
) -> Result<PresolveResult, CoreError> {
    let mut model = WorkModel::from_mip(problem, config)?;

    if let Err(status) = model.normalize_initial_bounds() {
        return model.finalize(status);
    }

    for round in 0..config.max_rounds {
        let mut round_changed = false;

        let run_step = |m: &mut WorkModel,
                        f: fn(&mut WorkModel) -> Result<bool, PresolveStatus>|
         -> Result<bool, PresolveStatus> {
            let c = f(m)?;
            #[cfg(test)]
            m.assert_consistent();
            Ok(c)
        };

        let outcome: Result<(), PresolveStatus> = (|| {
            round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            round_changed |= run_step(&mut model, WorkModel::pass_row_singletons)?;
            round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            round_changed |= run_step(&mut model, WorkModel::pass_forcing_and_redundant)?;
            round_changed |= run_step(&mut model, WorkModel::pass_bound_strengthening)?;
            round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            round_changed |= run_step(&mut model, WorkModel::pass_coeff_tightening)?;
            round_changed |= run_step(&mut model, WorkModel::pass_col_singletons)?;
            round_changed |= run_step(&mut model, WorkModel::pass_doubleton_eq)?;
            round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            round_changed |= run_step(&mut model, WorkModel::pass_parallel_rows)?;
            round_changed |= run_step(&mut model, WorkModel::pass_parallel_cols)?;
            round_changed |= run_step(&mut model, WorkModel::pass_dual_fixing)?;
            round_changed |= run_step(&mut model, WorkModel::pass_vub_singleton_merge)?;
            round_changed |= run_step(&mut model, WorkModel::pass_dual_implied_eq)?;
            round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            if !round_changed {
                round_changed |= run_step(&mut model, WorkModel::pass_implied_free_subst)?;
                round_changed |= run_step(&mut model, WorkModel::pass_empty_and_fixed)?;
            }
            Ok(())
        })();

        model.stats.rounds = round + 1;

        if let Err(status) = outcome {
            return model.finalize(status);
        }

        if !round_changed {
            break;
        }
    }

    if model.detected_unbounded && model.has_active_unbounded_ray() {
        return model.finalize(PresolveStatus::UnboundedOrInfeasible);
    }

    model.finalize(PresolveStatus::Reduced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{
        CscMatrix, LpProblem, LpSolution, LpStatus, MipSolution, MipStatus, PresolvePostsolve,
        RowSense, Sense, Triplet, VarType, Xoshiro256PlusPlus,
    };

    /// Helper to build a `MipProblem` concisely in tests.
    fn make_mip(
        sense: Sense,
        obj_offset: f64,
        obj: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
        var_types: Vec<VarType>,
        rows: Vec<(Vec<(usize, f64)>, RowSense, f64, f64)>,
    ) -> MipProblem {
        let m = rows.len();
        let n = obj.len();
        let mut triplets = Vec::new();
        let mut row_sense = Vec::with_capacity(m);
        let mut rhs = Vec::with_capacity(m);
        let mut range_val = Vec::with_capacity(m);
        for (i, (entries, rs, b, rv)) in rows.into_iter().enumerate() {
            for (j, v) in entries {
                triplets.push(Triplet::new(i as u32, j as u32, v));
            }
            row_sense.push(rs);
            rhs.push(b);
            range_val.push(rv);
        }
        let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
        let lp = LpProblem {
            name: "test".to_string(),
            sense,
            obj_offset,
            obj,
            lower,
            upper,
            row_sense,
            rhs,
            range_val,
            csc,
            csr: None,
            col_names: (0..n).map(|j| format!("x{j}")).collect(),
            row_names: (0..m).map(|i| format!("r{i}")).collect(),
        };
        MipProblem::new(lp, var_types).unwrap()
    }

    #[test]
    fn empty_rows_empty_cols_and_fixed_vars() {
        // min 2*x0 + 3*x1 - 4*x2 + 10.0
        // x0 fixed to 5.0
        // x1 empty col in [2, 8] -> fixed to 2.0 (min)
        // x2 empty col in [0, 3] -> fixed to 3.0 (min, coeff -4)
        // r0: empty 0 <= 1 (feasible)
        // r1: 2*x0 <= 12 (satisfied after x0=5 -> empty row 0 <= 2)
        let mip = make_mip(
            Sense::Min,
            10.0,
            vec![2.0, 3.0, -4.0],
            vec![5.0, 2.0, 0.0],
            vec![5.0, 8.0, 3.0],
            vec![VarType::Continuous, VarType::Integer, VarType::Integer],
            vec![
                (vec![], RowSense::Le, 1.0, 0.0),
                (vec![(0, 2.0)], RowSense::Le, 12.0, 0.0),
            ],
        );

        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        assert_eq!(res.reduced.n_cols(), 0);
        assert_eq!(res.reduced.n_rows(), 0);
        assert!(res.stats.fixed_vars_removed >= 1);
        assert!(res.stats.empty_cols_removed >= 2);
        assert!(res.stats.empty_rows_removed >= 2);

        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![5.0, 2.0, 3.0]);
        // obj = 10 + 2*5 + 3*2 - 4*3 = 14.0
        assert!((check.orig_feas.obj - 14.0).abs() < 1e-12);
        assert!(check.obj_diff < 1e-12);
    }

    #[test]
    fn empty_row_infeasible() {
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![0.0],
            vec![1.0],
            vec![VarType::Binary],
            vec![(vec![], RowSense::Ge, 1.0, 0.0)],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Infeasible);
    }

    #[test]
    fn row_singleton_tightening_and_infeasibility() {
        // min -x0 - x1
        // 2*x0 <= 3 (x0 integer -> x0 <= 1)
        // -3*x1 <= -4 (x1 integer -> x1 >= ceil(4/3) = 2)
        // x0 in [0, 5], x1 in [0, 5]
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![-1.0, -1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![VarType::Integer, VarType::Integer],
            vec![
                (vec![(0, 2.0)], RowSense::Le, 3.0, 0.0),
                (vec![(1, -3.0)], RowSense::Le, -4.0, 0.0),
            ],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        assert_eq!(res.stats.row_singletons_removed, 2);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        // Optimal: x0 = 1, x1 = 5, obj = -6
        assert_eq!(check.orig_primal, vec![1.0, 5.0]);
        assert!((check.orig_feas.obj - (-6.0)).abs() < 1e-12);

        // Infeasible singleton: 2*x0 = 3 with x0 integer!
        let infeas_mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![0.0],
            vec![5.0],
            vec![VarType::Integer],
            vec![(vec![(0, 2.0)], RowSense::Eq, 3.0, 0.0)],
        );
        assert_eq!(
            presolve_default(&infeas_mip).unwrap().status,
            PresolveStatus::Infeasible
        );
    }

    #[test]
    fn col_singleton_free_and_slack_elimination() {
        // min 2*x0 + 3*x1 + 5*x2
        // x0 + 2*x1 + x2 = 10  (x0 is free column singleton!)
        // x1 + x2 >= 3
        // x0 in (-inf, inf), x1 in [0, 5], x2 in [0, 5]
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_doubleton_eq = false;
        let mip = make_mip(
            Sense::Min,
            1.0,
            vec![2.0, 3.0, 5.0],
            vec![f64::NEG_INFINITY, 0.0, 0.0],
            vec![f64::INFINITY, 5.0, 5.0],
            vec![VarType::Continuous, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 2.0), (2, 1.0)], RowSense::Eq, 10.0, 0.0),
                (vec![(1, 1.0), (2, 1.0)], RowSense::Ge, 3.0, 0.0),
            ],
        );

        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert_eq!(res.stats.col_singletons_removed, 1);
        assert_eq!(res.reduced.n_cols(), 2);
        assert_eq!(res.reduced.n_rows(), 1);

        // Verify postsolve for multiple arbitrary feasible points of the reduced problem.
        for &(x1, x2) in &[(3.0, 0.0), (0.0, 3.0), (2.5, 1.5), (5.0, 5.0)] {
            let check = verify_postsolve(&mip, &res, &[x1, x2], &Tolerances::default()).unwrap();
            assert!((check.orig_primal[0] - (10.0 - 2.0 * x1 - x2)).abs() < 1e-12);
            assert!(check.obj_diff < 1e-12);
        }
    }

    #[test]
    fn col_singleton_slack_variable_turns_eq_into_le() {
        // min x1 + 2*x2 + 0*s
        // x1 + x2 + s = 4, s >= 0 (bounded continuous slack!)
        // x1 + 2*x2 >= 2
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 2.0, 0.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, 10.0, f64::INFINITY],
            vec![VarType::Continuous, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Eq, 4.0, 0.0),
                (vec![(0, 1.0), (1, 2.0)], RowSense::Ge, 2.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.stats.col_singletons_removed, 1);
        assert_eq!(res.reduced.n_cols(), 2);
        for &(x1, x2) in &[(2.0, 0.0), (0.0, 1.0), (2.0, 2.0), (1.0, 1.5)] {
            let check = verify_postsolve(&mip, &res, &[x1, x2], &Tolerances::default()).unwrap();
            assert!((check.orig_primal[2] - (4.0 - x1 - x2)).abs() < 1e-12);
            assert!(check.orig_primal[2] >= -1e-9);
            assert!(check.obj_diff < 1e-12);
        }
    }

    #[test]
    fn forcing_and_redundant_rows() {
        // min 5*x0 + 7*x1 + 2*x2
        // r0 (forcing): 2*x0 - 3*x1 <= -1 with x0 in [1, 4], x1 in [0, 1]
        //     min_act = 2*1 - 3*1 = -1 == rhs -> forces x0 = 1, x1 = 1!
        // r1 (redundant): x0 + x1 + x2 <= 20 with x2 in [0, 3] (max_act = 8 <= 20)
        // r2: x0 + x2 >= 2 (after x0=1 -> x2 >= 1)
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![5.0, 7.0, 2.0],
            vec![1.0, 0.0, 0.0],
            vec![4.0, 1.0, 3.0],
            vec![VarType::Integer, VarType::Binary, VarType::Continuous],
            vec![
                (vec![(0, 2.0), (1, -3.0)], RowSense::Le, -1.0, 0.0),
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Le, 20.0, 0.0),
                (vec![(0, 1.0), (2, 1.0)], RowSense::Ge, 2.0, 0.0),
            ],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        assert!(res.stats.forcing_rows_applied >= 1);
        assert!(res.stats.redundant_rows_removed >= 1);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![1.0, 1.0, 1.0]);
        assert!((check.orig_feas.obj - 14.0).abs() < 1e-12);
    }

    #[test]
    fn bound_strengthening_integer_propagation() {
        // 3*x0 + x1 >= 2 with x0, x1 binary -> x0 >= (2 - 1)/3 = 1/3 -> ceil = 1!
        // x0 + 2*x1 + x2 <= 2 with x2 binary -> once x0=1, 2*x1 + x2 <= 1 -> x1 <= 0.5 -> floor = 0!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        let mip = make_mip(
            Sense::Max,
            0.0,
            vec![1.0, 2.0, 3.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0],
            vec![VarType::Binary, VarType::Binary, VarType::Binary],
            vec![
                (vec![(0, 3.0), (1, 1.0)], RowSense::Ge, 2.0, 0.0),
                (vec![(0, 1.0), (1, 2.0), (2, 1.0)], RowSense::Le, 2.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        assert!(res.stats.bounds_tightened >= 2);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![1.0, 0.0, 1.0]);
        assert!((check.orig_feas.obj - 4.0).abs() < 1e-12);
    }

    #[test]
    fn coeff_tightening_binary_and_general_integer() {
        // Row: 5*x0 + x1 <= 7, x0 in {0, 1, 2}, x1 in {0, 1}
        // max_act = 11, max_act - 5 = 6 < 7 -> delta = 1 -> 4*x0 + x1 <= 5!
        // Keep second row so nothing else eliminates x0, x1.
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        cfg.enable_bound_strengthening = false;
        cfg.enable_forcing_redundant = false;
        cfg.enable_row_singleton = false;
        cfg.enable_parallel_rows = false;
        cfg.enable_parallel_cols = false;
        cfg.enable_doubleton_eq = false;

        let mip = make_mip(
            Sense::Max,
            0.0,
            vec![3.0, 2.0],
            vec![0.0, 0.0],
            vec![2.0, 1.0],
            vec![VarType::Integer, VarType::Binary],
            vec![
                (vec![(0, 5.0), (1, 1.0)], RowSense::Le, 7.0, 0.0),
                (vec![(0, 1.0), (1, 1.0)], RowSense::Ge, 1.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert!(res.stats.coeffs_tightened >= 1);
        // Check tightened row 0: 4*x0 + x1 <= 5
        assert!((res.reduced.lp.csc.get(0, 0) - 4.0).abs() < 1e-12);
        assert!((res.reduced.lp.csc.get(0, 1) - 1.0).abs() < 1e-12);
        assert!((res.reduced.lp.rhs[0] - 5.0).abs() < 1e-12);

        // Verify identical integer feasible set across all 6 points.
        let tol = Tolerances::default();
        for x0 in 0..=2 {
            for x1 in 0..=1 {
                let pt = [x0 as f64, x1 as f64];
                let orig_ok = verify_mip_feasible(&mip, &pt, &tol).is_ok();
                let red_ok = verify_mip_feasible(&res.reduced, &pt, &tol).is_ok();
                assert_eq!(orig_ok, red_ok, "mismatch at ({x0}, {x1})");
            }
        }
    }

    #[test]
    fn doubleton_eq_continuous_and_integer_substitution() {
        // min 3*x0 + 2*x1 + 5*x2
        // 2*x0 - 4*x1 = 6    (x0 continuous, x1 integer -> x0 = 2*x1 + 3)
        // x1 + x2 = 1        (both binary -> x1 = 1 - x2)
        // x0 + x2 <= 6
        // x0 in [0, 10], x1 in [0, 1], x2 in [0, 1]
        let mut cfg = PresolveConfig::default();
        cfg.enable_col_singleton = false;
        cfg.enable_dual_fixing = false;

        let mip = make_mip(
            Sense::Min,
            2.0,
            vec![3.0, 2.0, 5.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, 1.0, 1.0],
            vec![VarType::Continuous, VarType::Binary, VarType::Binary],
            vec![
                (vec![(0, 2.0), (1, -4.0)], RowSense::Eq, 6.0, 0.0),
                (vec![(1, 1.0), (2, 1.0)], RowSense::Eq, 1.0, 0.0),
                (vec![(0, 1.0), (2, 1.0)], RowSense::Le, 6.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert!(res.stats.doubleton_eqs_eliminated >= 2);
        // After both substitutions, only x2 (or solved completely via empty col) remains!
        if res.status == PresolveStatus::Solved {
            let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
            // x2=0 -> x1=1, x0=5, obj = 2 + 15 + 2 + 0 = 19
            // x2=1 -> x1=0, x0=3, obj = 2 + 9 + 0 + 5 = 16 (optimal!)
            assert_eq!(check.orig_primal, vec![3.0, 0.0, 1.0]);
            assert!((check.orig_feas.obj - 16.0).abs() < 1e-12);
        } else {
            for &x2 in &[0.0, 1.0] {
                let check = verify_postsolve(&mip, &res, &[x2], &Tolerances::default()).unwrap();
                assert!(check.obj_diff < 1e-12);
            }
        }
    }

    #[test]
    fn parallel_rows_tighten_merge_and_infeasibility() {
        // r0: x0 + 2*x1 <= 6
        // r1: -2*x0 - 4*x1 <= -4   (equivalent to x0 + 2*x1 >= 2)
        // r2: 3*x0 + 6*x1 <= 15    (equivalent to x0 + 2*x1 <= 5 -> tighter!)
        // Merged into single range row 2 <= x0 + 2*x1 <= 5!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 2.0)], RowSense::Le, 6.0, 0.0),
                (vec![(0, -2.0), (1, -4.0)], RowSense::Le, -4.0, 0.0),
                (vec![(0, 3.0), (1, 6.0)], RowSense::Le, 15.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert_eq!(res.stats.parallel_rows_removed, 2);
        assert_eq!(res.reduced.n_rows(), 1);
        let (lo, hi) = res.reduced.lp.row_bounds(0);
        assert!((lo - 2.0).abs() < 1e-12);
        assert!((hi - 5.0).abs() < 1e-12);

        // Contradictory parallel rows: x0 + 2*x1 <= 3 and 2*x0 + 4*x1 >= 8 -> infeasible!
        let infeas = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![10.0, 10.0],
            vec![VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 2.0)], RowSense::Le, 3.0, 0.0),
                (vec![(0, 2.0), (1, 4.0)], RowSense::Ge, 8.0, 0.0),
            ],
        );
        assert_eq!(
            presolve(&infeas, &cfg).unwrap().status,
            PresolveStatus::Infeasible
        );
    }

    #[test]
    fn parallel_cols_merge_and_exact_postsolve() {
        // min 2*x0 + 4*x1 + x2
        // x0 + 2*x1 + x2 >= 5   (col 1 == 2 * col 0, obj[1] == 2 * obj[0]!)
        // 3*x0 + 6*x1 - x2 <= 12
        // x0 in [1, 3], x1 in [0.5, 2.5], x2 in [0, 10]
        // Merged x_m = x0 + 2*x1 in [2.0, 8.0]
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        let mip = make_mip(
            Sense::Min,
            3.5,
            vec![2.0, 4.0, 1.0],
            vec![1.0, 0.5, 0.0],
            vec![3.0, 2.5, 10.0],
            vec![VarType::Continuous, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 2.0), (2, 1.0)], RowSense::Ge, 5.0, 0.0),
                (vec![(0, 3.0), (1, 6.0), (2, -1.0)], RowSense::Le, 12.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert_eq!(res.stats.parallel_cols_merged, 1);
        assert_eq!(res.reduced.n_cols(), 2);

        for &(xm, x2) in &[(2.0, 3.0), (4.0, 1.0), (5.0, 3.0), (7.5, 10.5_f64.min(10.0))] {
            if xm + x2 >= 5.0 && 3.0 * xm - x2 <= 12.0 && xm >= 2.0 && xm <= 8.0 && x2 >= 0.0 && x2 <= 10.0 {
                let check =
                    verify_postsolve(&mip, &res, &[xm, x2], &Tolerances::default()).unwrap();
                assert!((check.orig_primal[0] + 2.0 * check.orig_primal[1] - xm).abs() < 1e-12);
                assert!(check.obj_diff < 1e-12);
            }
        }
    }

    #[test]
    fn dual_fixing_zero_locks_min_and_max() {
        // Min 4*x0 - 3*x1 + x2
        // x0 + x2 <= 10  (x0 has 0 down-locks, obj +4 -> fixed to lower=1!)
        // -x1 + x2 <= 5  (x1 has 0 up-locks, obj -3 -> fixed to upper=4!)
        // x2 >= 2
        let mut cfg = PresolveConfig::default();
        cfg.enable_col_singleton = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![4.0, -3.0, 1.0],
            vec![1.0, 0.0, 2.0],
            vec![9.0, 4.0, 10.0],
            vec![VarType::Integer, VarType::Integer, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (2, 1.0)], RowSense::Le, 10.0, 0.0),
                (vec![(1, -1.0), (2, 1.0)], RowSense::Le, 5.0, 0.0),
                (vec![(2, 1.0)], RowSense::Ge, 2.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        assert!(res.stats.dual_fixed_vars >= 2);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![1.0, 4.0, 2.0]);
        assert!((check.orig_feas.obj - (-6.0)).abs() < 1e-12);

        // Unbounded dual ray test: max x0 s.t. -x0 + x1 <= 5, x0 in [0, +inf), x1 in [0, 2]
        let unb = make_mip(
            Sense::Max,
            0.0,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, 2.0],
            vec![VarType::Continuous, VarType::Continuous],
            vec![(vec![(0, -1.0), (1, 1.0)], RowSense::Le, 5.0, 0.0)],
        );
        assert_eq!(
            presolve_default(&unb).unwrap().status,
            PresolveStatus::UnboundedOrInfeasible
        );
    }

    #[test]
    fn uncrush_lp_and_mip_solution_exact_obj() {
        let mip = make_mip(
            Sense::Min,
            5.0,
            vec![2.0, 3.0, 4.0],
            vec![2.0, 0.0, 0.0],
            vec![2.0, 10.0, 10.0],
            vec![VarType::Integer, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Ge, 5.0, 0.0),
                (vec![(1, 2.0), (2, 1.0)], RowSense::Le, 8.0, 0.0),
            ],
        );
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.reduced.n_cols(), 2);

        let x_red = vec![2.0, 2.0];
        let red_obj = res.reduced.lp.eval_obj(&x_red);

        let mip_sol = MipSolution {
            status: MipStatus::Optimal,
            primal: x_red.clone(),
            obj: red_obj,
            dual_bound: red_obj,
            gap: 0.0,
            nodes: 1,
            solve_time_s: 0.001,
            lp_iters: 2,
        };
        let orig_mip_sol = res.undo.uncrush_mip(&mip_sol).unwrap();
        assert_eq!(orig_mip_sol.primal, vec![2.0, 2.0, 2.0]);
        assert!((orig_mip_sol.obj - mip.lp.eval_obj(&orig_mip_sol.primal)).abs() < 1e-12);
        assert!((orig_mip_sol.dual_bound - orig_mip_sol.obj).abs() < 1e-12);

        let lp_sol = LpSolution {
            status: LpStatus::Optimal,
            obj: red_obj,
            primal: x_red,
            dual: Vec::new(),
            reduced_costs: Vec::new(),
            basis: None,
            iterations: 2,
            solve_time_s: 0.001,
        };
        let orig_lp_sol = res.undo.uncrush_lp(&lp_sol).unwrap();
        assert_eq!(orig_lp_sol.primal, vec![2.0, 2.0, 2.0]);
        assert!((orig_lp_sol.obj - mip.lp.eval_obj(&orig_lp_sol.primal)).abs() < 1e-12);
    }

    /// Brute-force enumerates all integer points in bounded box for a pure-integer MIP
    /// and returns `(feasible_count, best_obj, all_feasible_points)`.
    fn brute_force_solve(mip: &MipProblem) -> (usize, Option<f64>, Vec<Vec<f64>>) {
        let n = mip.n_cols();
        let tol = Tolerances::default();
        if n == 0 {
            return if verify_mip_feasible(mip, &[], &tol).is_ok() {
                (1, Some(mip.lp.obj_offset), vec![vec![]])
            } else {
                (0, None, vec![])
            };
        }

        let mut lbs = Vec::with_capacity(n);
        let mut ubs = Vec::with_capacity(n);
        for j in 0..n {
            lbs.push(mip.lp.lower[j].ceil() as i64);
            ubs.push(mip.lp.upper[j].floor() as i64);
        }

        let mut cur = vec![0.0; n];
        let mut feas_pts = Vec::new();
        let mut best: Option<f64> = None;

        fn dfs(
            idx: usize,
            mip: &MipProblem,
            lbs: &[i64],
            ubs: &[i64],
            tol: &Tolerances,
            cur: &mut [f64],
            feas_pts: &mut Vec<Vec<f64>>,
            best: &mut Option<f64>,
        ) {
            if idx == mip.n_cols() {
                if let Ok(rep) = verify_mip_feasible(mip, cur, tol) {
                    feas_pts.push(cur.to_vec());
                    *best = Some(match (*best, mip.lp.sense) {
                        (None, _) => rep.obj,
                        (Some(b), Sense::Min) => b.min(rep.obj),
                        (Some(b), Sense::Max) => b.max(rep.obj),
                    });
                }
                return;
            }
            for v in lbs[idx]..=ubs[idx] {
                cur[idx] = v as f64;
                dfs(idx + 1, mip, lbs, ubs, tol, cur, feas_pts, best);
            }
        }

        dfs(0, mip, &lbs, &ubs, &tol, &mut cur, &mut feas_pts, &mut best);
        (feas_pts.len(), best, feas_pts)
    }

    #[test]
    fn random_small_mip_brute_force_exactness_200_instances() {
        // Tests 200 random small integer/binary MIPs (both Min and Max, with Le/Ge/Eq/Range rows,
        // singletons, doubletons, parallel rows, forcing rows, and tight bounds):
        // 1. Proves optimal objective is IDENTICAL between original and presolved MIP.
        // 2. Proves infeasibility agrees 100% between original and presolved MIP.
        // 3. Proves EVERY feasible point of the presolved MIP uncrushes via UndoStack to a
        //    feasible point of the original MIP with identical objective (within 1e-9).
        // 4. Also verifies that with primal-only presolve (dual_fixing=false, empty col zero-obj
        //    absent), all optimal values match and no feasible points are ever corrupted.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x2026_1226_CAFE_BABEu64);
        let tol = Tolerances::default();
        let mut total_feasible_instances = 0usize;
        let mut total_infeasible_instances = 0usize;
        let mut total_solved_by_presolve = 0usize;
        let mut total_points_postsolved = 0usize;

        for inst in 0..200 {
            let n = 3 + rng.next_usize(4); // 3..=6 vars
            let m = 2 + rng.next_usize(6); // 2..=7 rows
            let sense = if inst % 2 == 0 { Sense::Min } else { Sense::Max };
            let obj_offset = (rng.next_usize(11) as f64) - 5.0;

            let mut obj = Vec::with_capacity(n);
            let mut lower = Vec::with_capacity(n);
            let mut upper = Vec::with_capacity(n);
            let mut var_types = Vec::with_capacity(n);
            let mut seed_x = Vec::with_capacity(n);

            for _ in 0..n {
                obj.push((rng.next_usize(9) as f64) - 4.0);
                let kind = rng.next_usize(3);
                if kind == 0 {
                    var_types.push(VarType::Binary);
                    lower.push(0.0);
                    upper.push(1.0);
                    seed_x.push(rng.next_usize(2) as f64);
                } else {
                    var_types.push(VarType::Integer);
                    let lo = (rng.next_usize(3) as f64) - 1.0;
                    let span = rng.next_usize(3) as f64; // 0..=2 (so fixed vars occur too!)
                    lower.push(lo);
                    upper.push(lo + span);
                    seed_x.push(lo + (rng.next_usize(span as usize + 1) as f64));
                }
            }

            // Plant a guaranteed feasible point on 70% of instances; leave 30% unconstrained-random
            // so we thoroughly test both feasible and infeasible instances.
            let plant_feasible = inst % 10 < 7;

            let mut rows: Vec<(Vec<(usize, f64)>, RowSense, f64, f64)> = Vec::with_capacity(m);
            for r in 0..m {
                // Inject occasional parallel row or doubleton equality or singleton to exercise all passes.
                if r > 0 && rng.next_usize(6) == 0 && !rows[r - 1].0.is_empty() {
                    let (ref prev_e, _, _, _) = rows[r - 1];
                    let scale = if rng.next_usize(2) == 0 { 2.0 } else { -2.0 };
                    let entries: Vec<(usize, f64)> =
                        prev_e.iter().map(|&(j, v)| (j, v * scale)).collect();
                    let seed_act: f64 = entries.iter().map(|&(j, v)| v * seed_x[j]).sum();
                    let rs = match rng.next_usize(3) {
                        0 => RowSense::Le,
                        1 => RowSense::Ge,
                        _ => RowSense::Eq,
                    };
                    let b = if plant_feasible {
                        match rs {
                            RowSense::Le => seed_act + (rng.next_usize(4) as f64),
                            RowSense::Ge => seed_act - (rng.next_usize(4) as f64),
                            RowSense::Eq => seed_act,
                            RowSense::Range => unreachable!(),
                        }
                    } else {
                        seed_act + ((rng.next_usize(7) as f64) - 3.0)
                    };
                    rows.push((entries, rs, b, 0.0));
                    continue;
                }

                let mut entries = Vec::new();
                let density_mode = rng.next_usize(5);
                if density_mode == 0 {
                    // Row singleton
                    let j = rng.next_usize(n);
                    let v = (rng.next_usize(5) as f64) - 2.0;
                    if v != 0.0 {
                        entries.push((j, v));
                    }
                } else if density_mode == 1 && n >= 2 {
                    // Doubleton equality candidate
                    let j0 = rng.next_usize(n);
                    let mut j1 = rng.next_usize(n);
                    if j1 == j0 {
                        j1 = (j0 + 1) % n;
                    }
                    let v0 = if rng.next_usize(2) == 0 { 1.0 } else { -1.0 };
                    let v1 = (rng.next_usize(5) as f64) - 2.0;
                    entries.push((j0, v0));
                    if v1 != 0.0 {
                        entries.push((j1, v1));
                    }
                    let seed_act: f64 = entries.iter().map(|&(j, v)| v * seed_x[j]).sum();
                    let b = if plant_feasible {
                        seed_act
                    } else {
                        (rng.next_usize(5) as f64) - 2.0
                    };
                    rows.push((entries, RowSense::Eq, b, 0.0));
                    continue;
                } else {
                    for j in 0..n {
                        if rng.next_usize(3) != 0 {
                            let v = (rng.next_usize(7) as f64) - 3.0;
                            if v != 0.0 {
                                entries.push((j, v));
                            }
                        }
                    }
                }

                let seed_act: f64 = entries.iter().map(|&(j, v)| v * seed_x[j]).sum();
                let rs = match rng.next_usize(4) {
                    0 => RowSense::Le,
                    1 => RowSense::Ge,
                    2 => RowSense::Eq,
                    _ => RowSense::Range,
                };
                let (b, rv) = if plant_feasible {
                    match rs {
                        RowSense::Le => (seed_act + (rng.next_usize(5) as f64), 0.0),
                        RowSense::Ge => (seed_act - (rng.next_usize(5) as f64), 0.0),
                        RowSense::Eq => (seed_act, 0.0),
                        RowSense::Range => {
                            let slack_lo = rng.next_usize(3) as f64;
                            let slack_hi = rng.next_usize(3) as f64;
                            (seed_act - slack_lo, slack_lo + slack_hi)
                        }
                    }
                } else {
                    let b = (rng.next_usize(9) as f64) - 4.0;
                    let rv = if rs == RowSense::Range {
                        1.0 + (rng.next_usize(5) as f64)
                    } else {
                        0.0
                    };
                    (b, rv)
                };
                rows.push((entries, rs, b, rv));
            }

            let mip = make_mip(sense, obj_offset, obj, lower, upper, var_types, rows);
            let (orig_cnt, orig_best, _) = brute_force_solve(&mip);

            let res = presolve_default(&mip).unwrap();
            assert!(res.reduced.validate().is_ok());

            if orig_cnt == 0 {
                total_infeasible_instances += 1;
                if res.status != PresolveStatus::Infeasible {
                    let (red_cnt, _, _) = brute_force_solve(&res.reduced);
                    assert_eq!(
                        red_cnt, 0,
                        "inst {inst}: original infeasible but presolved has {red_cnt} feasible points!"
                    );
                }
            } else {
                total_feasible_instances += 1;
                assert_ne!(
                    res.status,
                    PresolveStatus::Infeasible,
                    "inst {inst}: original feasible (best={orig_best:?}) but presolve claimed Infeasible!"
                );
                assert_ne!(
                    res.status,
                    PresolveStatus::UnboundedOrInfeasible,
                    "inst {inst}: bounded original claimed UnboundedOrInfeasible!"
                );
                if res.status == PresolveStatus::Solved {
                    total_solved_by_presolve += 1;
                }

                let (red_cnt, red_best, red_pts) = brute_force_solve(&res.reduced);
                assert!(
                    red_cnt > 0,
                    "inst {inst}: original had {orig_cnt} feasible pts, presolved has 0!"
                );
                let ob = orig_best.unwrap();
                let rb = red_best.unwrap();
                assert!(
                    (ob - rb).abs() <= 1e-9 * (1.0 + ob.abs().max(rb.abs())),
                    "inst {inst}: optimal obj mismatch! orig={ob}, presolved={rb}"
                );

                // Verify EVERY feasible point of the presolved problem uncrushes cleanly.
                for pt in &red_pts {
                    let check = verify_postsolve(&mip, &res, pt, &tol).unwrap_or_else(|e| {
                        panic!("inst {inst}: postsolve failed on pt {pt:?}: {e}")
                    });
                    assert!(check.obj_diff <= 1e-9 * (1.0 + check.orig_feas.obj.abs()));
                    total_points_postsolved += 1;
                }
            }
        }

        assert!(total_feasible_instances > 20);
        assert!(total_infeasible_instances > 20);
        assert!(total_solved_by_presolve > 0);
        assert!(total_points_postsolved > 100);
    }

    #[test]
    fn random_mixed_continuous_integer_postsolve_chain() {
        // Stress-tests combined continuous + integer reductions:
        // parallel continuous columns, doubleton continuous/integer equalities, free column
        // singletons, forcing rows, coefficient tightening, and multi-round cascades.
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x1337_BEEF_4242_0001u64);
        let tol = Tolerances::default();
        let mut verified = 0usize;

        for inst in 0..80 {
            let sense = if inst % 2 == 0 { Sense::Min } else { Sense::Max };
            // 6 variables:
            // x0, x1: Continuous parallel columns (col 1 = ratio * col 0)
            // x2: Continuous linked via doubleton equality to x4 (Binary)
            // x3: Free continuous column singleton in equality row
            // x4, x5: Binary variables
            let ratio = if inst % 3 == 0 { 2.0 } else { -1.5 };
            let c0 = ((rng.next_usize(7) as f64) - 3.0).max(-2.0);
            let c1 = ratio * c0;
            let c2 = (rng.next_usize(7) as f64) - 3.0;
            let c3 = (rng.next_usize(5) as f64) - 2.0;
            let c4 = (rng.next_usize(9) as f64) - 4.0;
            let c5 = (rng.next_usize(9) as f64) - 4.0;

            let a00 = 1.0 + (rng.next_usize(3) as f64);
            let a10 = -1.0 - (rng.next_usize(2) as f64);

            let mip = make_mip(
                sense,
                (inst as f64) * 0.25,
                vec![c0, c1, c2, c3, c4, c5],
                vec![0.0, 0.5, 0.0, f64::NEG_INFINITY, 0.0, 0.0],
                vec![3.0, 2.5, 10.0, f64::INFINITY, 1.0, 1.0],
                vec![
                    VarType::Continuous,
                    VarType::Continuous,
                    VarType::Continuous,
                    VarType::Continuous,
                    VarType::Binary,
                    VarType::Binary,
                ],
                vec![
                    // r0: x0 + ratio*x1 + x2 + x4 <= 8
                    (
                        vec![(0, a00), (1, ratio * a00), (2, 1.0), (4, 1.0)],
                        RowSense::Le,
                        8.0,
                        0.0,
                    ),
                    // r1: a10*(x0 + ratio*x1) + 2*x5 >= -6
                    (
                        vec![(0, a10), (1, ratio * a10), (5, 2.0)],
                        RowSense::Ge,
                        -6.0,
                        0.0,
                    ),
                    // r2: doubleton equality 2*x2 - 3*x4 = 2  => x2 = 1.5*x4 + 1.0 in [1.0, 2.5]
                    (vec![(2, 2.0), (4, -3.0)], RowSense::Eq, 2.0, 0.0),
                    // r3: free column singleton x3 + x4 + 2*x5 = 5
                    (vec![(3, 1.0), (4, 1.0), (5, 2.0)], RowSense::Eq, 5.0, 0.0),
                    // r4: parallel to r0 with factor 2
                    (
                        vec![(0, 2.0 * a00), (1, 2.0 * ratio * a00), (2, 2.0), (4, 2.0)],
                        RowSense::Le,
                        18.0,
                        0.0,
                    ),
                ],
            );

            let res = presolve_default(&mip).unwrap();
            assert_ne!(res.status, PresolveStatus::Infeasible);
            assert!(res.stats.col_singletons_removed >= 1);
            assert!(res.stats.doubleton_eqs_eliminated >= 1);
            assert!(res.stats.parallel_rows_removed >= 1);

            if res.status == PresolveStatus::Solved {
                let check = verify_postsolve(&mip, &res, &[], &tol).unwrap();
                assert!(check.obj_diff < 1e-9);
                verified += 1;
            } else {
                // Sample a grid of feasible reduced points and verify every one uncrushes cleanly.
                let rn = res.reduced.n_cols();
                let mut cand = vec![0.0; rn];
                let mut found = false;
                for trial in 0..200 {
                    for j in 0..rn {
                        let lo = res.reduced.lp.lower[j];
                        let hi = res.reduced.lp.upper[j];
                        if res.reduced.var_types[j].is_integral() {
                            let l = lo.ceil() as i64;
                            let u = hi.floor() as i64;
                            let v = if u > l {
                                l + (rng.next_usize((u - l + 1) as usize) as i64)
                            } else {
                                l
                            };
                            cand[j] = v as f64;
                        } else {
                            let t = if trial == 0 {
                                0.0
                            } else if trial == 1 {
                                1.0
                            } else {
                                rng.gen_range_f64(0.0, 1.0)
                            };
                            cand[j] = lo + t * (hi - lo);
                        }
                    }
                    if verify_mip_feasible(&res.reduced, &cand, &tol).is_ok() {
                        let check = verify_postsolve(&mip, &res, &cand, &tol).unwrap();
                        assert!(check.obj_diff <= 1e-9 * (1.0 + check.orig_feas.obj.abs()));
                        found = true;
                        verified += 1;
                    }
                }
                assert!(found, "inst {inst}: failed to sample a feasible reduced point");
            }
        }
        assert!(verified >= 80);
    }

    #[test]
    fn primal_only_presolve_preserves_every_feasible_solution() {
        // With dual_fixing disabled and no empty columns (all vars appear in rows, no parallel
        // col merges), every feasible solution of the original MIP is preserved!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_parallel_cols = false;

        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 2.0, 3.0, 4.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![1.0, 1.0, 2.0, 2.0],
            vec![
                VarType::Binary,
                VarType::Binary,
                VarType::Integer,
                VarType::Integer,
            ],
            vec![
                // x0 + x1 = 1 (doubleton)
                (vec![(0, 1.0), (1, 1.0)], RowSense::Eq, 1.0, 0.0),
                // 3*x0 + x2 <= 4 (coeff tightening on x0)
                (vec![(0, 3.0), (2, 1.0)], RowSense::Le, 4.0, 0.0),
                // x1 + x2 + x3 <= 4
                (vec![(1, 1.0), (2, 1.0), (3, 1.0)], RowSense::Le, 4.0, 0.0),
                // 2*x1 + 2*x2 + 2*x3 <= 10 (parallel redundant row)
                (vec![(1, 2.0), (2, 2.0), (3, 2.0)], RowSense::Le, 10.0, 0.0),
                // x2 + x3 >= 1
                (vec![(2, 1.0), (3, 1.0)], RowSense::Ge, 1.0, 0.0),
            ],
        );

        let (orig_cnt, orig_best, _) = brute_force_solve(&mip);
        let res = presolve(&mip, &cfg).unwrap();
        let (red_cnt, red_best, red_pts) = brute_force_solve(&res.reduced);

        assert_eq!(orig_cnt, red_cnt);
        assert!((orig_best.unwrap() - red_best.unwrap()).abs() < 1e-12);
        for pt in &red_pts {
            let check = verify_postsolve(&mip, &res, pt, &Tolerances::default()).unwrap();
            assert!(check.obj_diff < 1e-12);
        }
    }

    #[test]
    fn coeff_tightening_negative_and_ge_rows() {
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        cfg.enable_bound_strengthening = false;
        cfg.enable_forcing_redundant = false;
        cfg.enable_row_singleton = false;
        cfg.enable_parallel_rows = false;
        cfg.enable_parallel_cols = false;
        cfg.enable_doubleton_eq = false;

        // r0 (Le, negative coeff on shifted integer x0 in [2, 3], x1 in [0, 1]):
        //   -5*x0 + 2*x1 <= -9  => max_act = -10 + 2 = -8 > -9, max_act + (-5) = -13 < -9
        //   delta = 4 -> -x0 + 2*x1 <= -1
        // r1 (Ge, positive coeff on x0 in [2, 3], x1 in [0, 1]):
        //   5*x0 - 2*x1 >= 9    => min_act = 10 - 2 = 8 < 9, min_act + 5 = 13 > 9
        //   delta = 4 -> x0 - 2*x1 >= 1
        // r2 (Ge, negative coeff on x0 in [2, 3], x1 in [0, 1]):
        //   -5*x0 + 2*x1 >= -14 => min_act = -15 + 0 = -15 < -14, min_act - (-5) = -10 > -14
        //   delta = 4 -> -x0 + 2*x1 >= -2
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 1.0],
            vec![2.0, 0.0],
            vec![3.0, 1.0],
            vec![VarType::Integer, VarType::Binary],
            vec![
                (vec![(0, -5.0), (1, 2.0)], RowSense::Le, -9.0, 0.0),
                (vec![(0, 5.0), (1, -2.0)], RowSense::Ge, 9.0, 0.0),
                (vec![(0, -5.0), (1, 2.0)], RowSense::Ge, -14.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert!(res.stats.coeffs_tightened >= 2);
        let tol = Tolerances::default();
        for x0 in 2..=3 {
            for x1 in 0..=1 {
                let pt = [x0 as f64, x1 as f64];
                assert_eq!(
                    verify_mip_feasible(&mip, &pt, &tol).is_ok(),
                    verify_mip_feasible(&res.reduced, &pt, &tol).is_ok(),
                    "coeff tightening changed feasibility at ({x0}, {x1})"
                );
            }
        }
    }

    #[test]
    fn implied_free_and_binding_inequality_col_singletons() {
        // Case 1: Implied-free finite-bounded column singleton in Eq row.
        // x0 in [0, 20], x1 in [1, 3], x2 in [1, 3]
        // r0: x0 + x1 + x2 = 10  => implied x0 in [4, 8] subset of [0, 20] -> implied-free!
        // r1: x1 + 2*x2 >= 4
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        let mip1 = make_mip(
            Sense::Min,
            0.0,
            vec![3.0, 1.0, 2.0],
            vec![0.0, 1.0, 1.0],
            vec![20.0, 3.0, 3.0],
            vec![VarType::Continuous, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Eq, 10.0, 0.0),
                (vec![(1, 1.0), (2, 2.0)], RowSense::Ge, 4.0, 0.0),
            ],
        );
        let res1 = presolve(&mip1, &cfg).unwrap();
        assert_eq!(res1.stats.col_singletons_removed, 1);
        assert_eq!(res1.reduced.n_cols(), 2);
        assert_eq!(res1.reduced.n_rows(), 1);
        for &(x1, x2) in &[(2.0, 1.0), (1.0, 3.0), (3.0, 3.0)] {
            let check = verify_postsolve(&mip1, &res1, &[x1, x2], &Tolerances::default()).unwrap();
            assert!((check.orig_primal[0] - (10.0 - x1 - x2)).abs() < 1e-12);
            assert!(check.obj_diff < 1e-12);
        }

        // Case 2: Binding inequality column singleton:
        // max 5*x0 - x1 - x2
        // s.t. x0 + x1 + x2 <= 6 (x0 in [0, 10], x1 in [0, 2], x2 in [0, 2] -> implied hi 6 <= 10!)
        //      x1 + x2 >= 1
        let mip2 = make_mip(
            Sense::Max,
            0.0,
            vec![5.0, -1.0, -1.0],
            vec![0.0, 0.0, 0.0],
            vec![10.0, 2.0, 2.0],
            vec![VarType::Continuous, VarType::Continuous, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Le, 6.0, 0.0),
                (vec![(1, 1.0), (2, 1.0)], RowSense::Ge, 1.0, 0.0),
            ],
        );
        let res2 = presolve(&mip2, &cfg).unwrap();
        assert!(res2.stats.col_singletons_removed >= 1);
        if res2.status == PresolveStatus::Solved {
            let check2 = verify_postsolve(&mip2, &res2, &[], &Tolerances::default()).unwrap();
            assert!((check2.orig_feas.obj - 24.0).abs() < 1e-12);
        } else {
            assert_eq!(res2.reduced.n_cols(), 2);
            let check2 =
                verify_postsolve(&mip2, &res2, &[1.0, 0.0], &Tolerances::default()).unwrap();
            assert!((check2.orig_primal[0] - 5.0).abs() < 1e-12);
            assert!((check2.orig_feas.obj - 24.0).abs() < 1e-12);
        }
    }

    #[test]
    fn gcd_doubleton_and_unbounded_vs_infeasible_precedence() {
        // 2*x0 + 2*x1 = 3 with x0, x1 integer -> GCD infeasible!
        let gcd_infeas = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![5.0, 5.0],
            vec![VarType::Integer, VarType::Integer],
            vec![(vec![(0, 2.0), (1, 2.0)], RowSense::Eq, 3.0, 0.0)],
        );
        assert_eq!(
            presolve_default(&gcd_infeas).unwrap().status,
            PresolveStatus::Infeasible
        );

        // Infeasible constraint on x1 PLUS an unbounded empty column x0 -> MUST return Infeasible!
        let infeas_with_unb = make_mip(
            Sense::Max,
            0.0,
            vec![10.0, 1.0],
            vec![0.0, 0.0],
            vec![f64::INFINITY, 2.0],
            vec![VarType::Continuous, VarType::Integer],
            vec![(vec![(1, 1.0)], RowSense::Ge, 5.0, 0.0)],
        );
        assert_eq!(
            presolve_default(&infeas_with_unb).unwrap().status,
            PresolveStatus::Infeasible
        );
    }

    #[test]
    fn parallel_col_dominance_and_multi_round_cascade() {
        // Parallel column dominance: x0 in [0, +inf) (cost 1), x1 in [0, 5] (cost 3)
        // Identical constraint column -> x1 strictly dominated -> fixed to 0!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 3.0, 2.0],
            vec![0.0, 0.0, 0.0],
            vec![f64::INFINITY, 5.0, 5.0],
            vec![VarType::Integer, VarType::Integer, VarType::Integer],
            vec![
                (vec![(0, 1.0), (1, 1.0), (2, 1.0)], RowSense::Ge, 4.0, 0.0),
                (vec![(0, 2.0), (1, 2.0), (2, -1.0)], RowSense::Ge, 2.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert_eq!(res.reduced.n_cols(), 2);
        let check = verify_postsolve(&mip, &res, &[4.0, 0.0], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![4.0, 0.0, 0.0]);

        // Multi-round cascade: 10-var triangular chain x0=1, x1=x0+1, ..., x9=x8+1
        // plus a redundant sum constraint.
        let n = 10usize;
        let mut rows = Vec::new();
        rows.push((vec![(0, 1.0)], RowSense::Eq, 1.0, 0.0));
        for k in 1..n {
            rows.push((vec![(k, 1.0), (k - 1, -1.0)], RowSense::Eq, 1.0, 0.0));
        }
        rows.push((
            (0..n).map(|j| (j, 1.0)).collect(),
            RowSense::Le,
            100.0,
            0.0,
        ));
        let chain = make_mip(
            Sense::Min,
            0.0,
            vec![1.0; n],
            vec![0.0; n],
            vec![20.0; n],
            vec![VarType::Integer; n],
            rows,
        );
        let res_chain = presolve_default(&chain).unwrap();
        assert_eq!(res_chain.status, PresolveStatus::Solved);
        let check_chain =
            verify_postsolve(&chain, &res_chain, &[], &Tolerances::default()).unwrap();
        assert_eq!(
            check_chain.orig_primal,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
        );
        assert!((check_chain.orig_feas.obj - 55.0).abs() < 1e-12);
    }

    #[test]
    fn medium_sparse_mip_performance_and_reduction_stats() {
        // 500 cols x 400 rows synthetic structured MIP mixing singletons, doubletons,
        // parallel rows, parallel cols, forcing rows, and dense core constraints.
        let n = 500usize;
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0xDEAD_BEEF_2026u64);
        let mut obj = vec![0.0; n];
        let mut lower = vec![0.0; n];
        let mut upper = vec![1.0; n];
        let mut var_types = vec![VarType::Binary; n];

        for j in 0..n {
            obj[j] = (rng.next_usize(11) as f64) - 5.0;
            if j % 5 == 0 {
                // Fixed vars
                lower[j] = 1.0;
                upper[j] = 1.0;
            } else if j % 5 == 1 {
                var_types[j] = VarType::Continuous;
                lower[j] = 0.0;
                upper[j] = 10.0;
            }
        }

        let mut rows = Vec::new();
        // 50 row singletons
        for k in 0..50 {
            let j = k * 5 + 1;
            rows.push((vec![(j, 2.0)], RowSense::Le, 6.0, 0.0));
        }
        // 50 doubleton equalities linking continuous vars
        for k in 0..50 {
            let j1 = (k * 2) * 5 + 1;
            let j2 = (k * 2 + 1) * 5 + 1;
            if j2 < n {
                rows.push((vec![(j1, 1.0), (j2, -1.0)], RowSense::Eq, 0.0, 0.0));
            }
        }
        // 200 core sparse rows + 100 tight parallel duplicates
        for r in 0..200 {
            let mut entries = Vec::new();
            for _ in 0..5 {
                let mut j = rng.next_usize(n);
                // Prefer non-fixed columns so rows stay active with >= 2 vars.
                if j % 5 == 0 {
                    j = (j + 2) % n;
                }
                if !entries.iter().any(|&(c, _)| c == j) {
                    entries.push((j, 1.0 + (rng.next_usize(3) as f64)));
                }
            }
            let rhs = 2.0 + (rng.next_usize(3) as f64);
            rows.push((entries.clone(), RowSense::Le, rhs, 0.0));
            if r < 100 {
                let scaled: Vec<(usize, f64)> =
                    entries.iter().map(|&(c, v)| (c, 2.0 * v)).collect();
                rows.push((scaled, RowSense::Le, 2.0 * rhs, 0.0));
            }
        }

        let mip = make_mip(Sense::Min, 0.0, obj, lower, upper, var_types, rows);
        let t0 = std::time::Instant::now();
        let res = presolve_default(&mip).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_ne!(res.status, PresolveStatus::Infeasible);
        assert!(res.stats.reduced_cols < res.stats.orig_cols);
        assert!(res.stats.reduced_rows < res.stats.orig_rows);
        assert!(res.stats.parallel_rows_removed >= 50);
        assert!(res.stats.fixed_vars_removed >= 100);
        assert!(
            elapsed_ms < 500.0,
            "presolve on 500x400 MIP took too long: {elapsed_ms:.2} ms"
        );
        eprintln!(
            "500x400 stress: {:?} -> {}x{} (nnz {} -> {}) in {:.2} ms, rounds={}, stats={:?}",
            res.status,
            res.stats.reduced_rows,
            res.stats.reduced_cols,
            res.stats.orig_nnz,
            res.stats.reduced_nnz,
            elapsed_ms,
            res.stats.rounds,
            res.stats
        );
    }

    #[test]
    fn regression_verif_bug1_integer_row_singleton_large_coeff() {
        // min x0, x0 Integer in [0, 10], row: 1e7 * x0 >= 1e7 + 5.0
        // Must tighten x0 >= 2.0 (NOT round 1.0000005 down to 1.0 and delete the row!).
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![0.0],
            vec![10.0],
            vec![VarType::Integer],
            vec![(vec![(0, 1e7)], RowSense::Ge, 1e7 + 5.0, 0.0)],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![2.0]);
        assert!((check.orig_feas.obj - 2.0).abs() < 1e-12);
    }

    #[test]
    fn regression_verif_bug2_continuous_row_singleton_tiny_bound_delta() {
        // min x0, x0 Continuous in [1.0, 10.0], row: 1e10 * x0 >= 1e10 + 5.0
        // Must tighten lower[0] to 1.0 + 5e-10 (NOT skip via lo_eps and delete the row!).
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![1.0],
            vec![10.0],
            vec![VarType::Continuous],
            vec![(vec![(0, 1e10)], RowSense::Ge, 1e10 + 5.0, 0.0)],
        );
        let res = presolve_default(&mip).unwrap();
        let tol = Tolerances::default();
        if res.status == PresolveStatus::Solved {
            let check = verify_postsolve(&mip, &res, &[], &tol).unwrap();
            assert!(check.orig_primal[0] >= 1.0 + 5e-10 - 1e-14);
        } else {
            let x_red = vec![res.reduced.lp.lower[0]];
            let check = verify_postsolve(&mip, &res, &x_red, &tol).unwrap();
            assert!(check.orig_primal[0] >= 1.0 + 5e-10 - 1e-14);
        }
    }

    #[test]
    fn regression_verif_bug3_doubleton_large_scale_bound_transfer() {
        let tol = Tolerances::default();

        // 3a. Integer col_keep: min x1, x0 Cont [0, 1e7], x1 Int [0, 10], x0 - 1e6*x1 = -0.5
        // x1 = 0 would give x0 = -0.5 < 0; must tighten x1 >= 1!
        let mip_int = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, 1.0],
            vec![0.0, 0.0],
            vec![1e7, 10.0],
            vec![VarType::Continuous, VarType::Integer],
            vec![(vec![(0, 1.0), (1, -1e6)], RowSense::Eq, -0.5, 0.0)],
        );
        let res_int = presolve_default(&mip_int).unwrap();
        assert_eq!(res_int.status, PresolveStatus::Solved);
        let check_int = verify_postsolve(&mip_int, &res_int, &[], &tol).unwrap();
        assert_eq!(check_int.orig_primal[1], 1.0);
        assert!((check_int.orig_primal[0] - (1e6 - 0.5)).abs() < 1e-9);

        // 3b. Continuous col_keep: min x1, x0 Cont [1e6 + 5e-4, 2e6], x1 Cont [1.0, 10.0], x0 - 1e6*x1 = 0
        // Must tighten x1 >= 1.0 + 5e-10 so uncrushed x0 >= 1e6 + 5e-4!
        let mip_cont = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, 1.0],
            vec![1e6 + 5e-4, 1.0],
            vec![2e6, 10.0],
            vec![VarType::Continuous, VarType::Continuous],
            vec![(vec![(0, 1.0), (1, -1e6)], RowSense::Eq, 0.0, 0.0)],
        );
        let res_cont = presolve_default(&mip_cont).unwrap();
        if res_cont.status == PresolveStatus::Solved {
            let check_cont = verify_postsolve(&mip_cont, &res_cont, &[], &tol).unwrap();
            assert!(check_cont.orig_primal[0] >= 1e6 + 5e-4 - tol.feas);
        } else {
            let x_red: Vec<f64> = res_cont.reduced.lp.lower.clone();
            let check_cont = verify_postsolve(&mip_cont, &res_cont, &x_red, &tol).unwrap();
            assert!(check_cont.orig_primal[0] >= 1e6 + 5e-4 - tol.feas);
        }
    }

    #[test]
    fn regression_verif_bug4_catastrophic_cancellation_in_row_activity() {
        // min -x1, x0 in [1,2], x1 in [-1,1], x2 in [0,1] (all Int)
        // row: 1e16 * x0 + 1.0 * x1 - 1e16 * x2 <= 0.0
        // Exact true optimum is x0=1, x1=0, x2=1 with obj = 0.0.
        // Cancellation in 1e16 + (-1.0) - 1e16 == 0.0 must NOT trigger forcing or tighten x1 = -1!
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, -1.0, 0.0],
            vec![1.0, -1.0, 0.0],
            vec![2.0, 1.0, 1.0],
            vec![VarType::Integer, VarType::Integer, VarType::Integer],
            vec![(vec![(0, 1e16), (1, 1.0), (2, -1e16)], RowSense::Le, 0.0, 0.0)],
        );

        // With default presolve, dual fixing fixes x0=1 and x2=1, simplifying the row to x1 <= 0
        // and solving to exact optimum (1, 0, 1) with obj = 0.0!
        let res_full = presolve_default(&mip).unwrap();
        assert_eq!(res_full.status, PresolveStatus::Solved);
        assert_eq!(res_full.stats.forcing_rows_applied, 0);
        let check_full = verify_postsolve(&mip, &res_full, &[], &Tolerances::default()).unwrap();
        assert_eq!(check_full.orig_primal, vec![1.0, 0.0, 1.0]);
        assert!((check_full.orig_feas.obj - 0.0).abs() < 1e-12);

        // With dual_fixing disabled, bound_strengthening legitimately fixes x0=1 and x2=1
        // (while skipping x1 due to cancellation guard) and solves to exact optimum (1, 0, 1)!
        let mut cfg_bs = PresolveConfig::default();
        cfg_bs.enable_dual_fixing = false;
        let res_bs = presolve(&mip, &cfg_bs).unwrap();
        assert_eq!(res_bs.status, PresolveStatus::Solved);
        assert_eq!(res_bs.stats.forcing_rows_applied, 0);
        let check_bs = verify_postsolve(&mip, &res_bs, &[], &Tolerances::default()).unwrap();
        assert_eq!(check_bs.orig_primal, vec![1.0, 0.0, 1.0]);
        assert!((check_bs.orig_feas.obj - 0.0).abs() < 1e-12);

        // With dual_fixing and bound_strengthening disabled, forcing_and_redundant alone MUST NOT
        // falsely force x1 = -1 on the cancelling row!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_bound_strengthening = false;
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert_eq!(res.stats.forcing_rows_applied, 0);
        let red_col1 = res.undo.col_map[1].expect("x1 must remain active") as usize;
        assert!(
            res.reduced.lp.upper[red_col1] >= 0.0,
            "cancellation falsely tightened x1 upper bound to {}",
            res.reduced.lp.upper[red_col1]
        );
        let mut red_opt = vec![0.0; res.reduced.n_cols()];
        for (orig_j, &val) in [1.0, 0.0, 1.0].iter().enumerate() {
            if let Some(rj) = res.undo.col_map[orig_j] {
                red_opt[rj as usize] = val;
            }
        }
        let check = verify_postsolve(&mip, &res, &red_opt, &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal, vec![1.0, 0.0, 1.0]);
        assert!((check.orig_feas.obj - 0.0).abs() < 1e-12);
    }

    #[test]
    fn regression_verif_bug5_zero_rounds_infeasible_empty_row() {
        // 0-col problem with infeasible row 0 >= 1 and max_rounds = 0 must return Infeasible,
        // NOT Solved!
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![(vec![], RowSense::Ge, 1.0, 0.0)],
        );
        let mut cfg = PresolveConfig::default();
        cfg.max_rounds = 0;
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Infeasible);

        // 0-col problem with feasible empty row and max_rounds = 0 must return Reduced (not Solved
        // while an active row still sits in reduced).
        let feas_mip = make_mip(
            Sense::Min,
            3.0,
            vec![],
            vec![],
            vec![],
            vec![],
            vec![(vec![], RowSense::Le, 1.0, 0.0)],
        );
        let res_feas = presolve(&feas_mip, &cfg).unwrap();
        assert_eq!(res_feas.status, PresolveStatus::Reduced);
        assert_eq!(res_feas.reduced.n_rows(), 1);
    }

    #[test]
    fn regression_verif_bug6_tiny_continuous_interval_large_coeff() {
        // min x0, x0 Cont [0, 1e-10], row 1e10 * x0 = 1.0
        // True feasible x0 = 1e-10; must NOT prematurely fix x0 to midpoint 5e-11!
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![0.0],
            vec![1e-10],
            vec![VarType::Continuous],
            vec![(vec![(0, 1e10)], RowSense::Eq, 1.0, 0.0)],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Solved);
        let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
        assert!((check.orig_primal[0] - 1e-10).abs() < 1e-18);
    }

    #[test]
    fn regression_small_coeff_integer_singleton_not_falsely_infeasible() {
        // x0 Binary in {0, 1}, row 1e-6 * x0 >= 1.000002e-6.
        // At x0 = 1, row violation is 2e-12 << FEAS_TOL (1e-7), so problem is feasible!
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0],
            vec![0.0],
            vec![1.0],
            vec![VarType::Binary],
            vec![(vec![(0, 1e-6)], RowSense::Ge, 1.000002e-6, 0.0)],
        );
        let res = presolve_default(&mip).unwrap();
        assert_ne!(res.status, PresolveStatus::Infeasible);
        if res.status == PresolveStatus::Solved {
            let check = verify_postsolve(&mip, &res, &[], &Tolerances::default()).unwrap();
            assert_eq!(check.orig_primal, vec![1.0]);
        } else {
            let check = verify_postsolve(&mip, &res, &[1.0], &Tolerances::default()).unwrap();
            assert_eq!(check.orig_primal, vec![1.0]);
        }
    }

    #[test]
    fn implied_free_degree2_flow_substitution_and_postsolve() {
        // sp150x300d-style degree-2 continuous flow conservation node:
        // x0 - x1 - x2 == 33 (x0 >= 33 implied -> y0 = 1 -> VUB x0 - 1000*y0 <= 0 deleted!)
        // -x0 - x3 - x4 == -200 (implies x0 <= 200 <= 1000 -> x0 is implied-free with col_deg == 2!)
        // VUBs on x1..x4 keep them active so x0 is substituted via UndoOp::SubstitutedVar.
        let mip = make_mip(
            Sense::Min,
            5.0,
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0; 10],
            vec![1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            vec![
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
                VarType::Binary,
            ],
            vec![
                (vec![(0, 1.0), (1, -1.0), (2, -1.0)], RowSense::Eq, 33.0, 0.0),
                (vec![(0, -1.0), (3, -1.0), (4, -1.0)], RowSense::Eq, -200.0, 0.0),
                (vec![(0, 1.0), (5, -1000.0)], RowSense::Le, 0.0, 0.0),
                (vec![(1, 1.0), (6, -1000.0)], RowSense::Le, 0.0, 0.0),
                (vec![(2, 1.0), (7, -1000.0)], RowSense::Le, 0.0, 0.0),
                (vec![(3, 1.0), (8, -1000.0)], RowSense::Le, 0.0, 0.0),
                (vec![(4, 1.0), (9, -1000.0)], RowSense::Le, 0.0, 0.0),
            ],
        );
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert!(res.stats.implied_free_substs >= 1, "expected x0 implied-free subst");
        assert!(res.undo.col_map[0].is_none(), "x0 should be substituted out");
        assert!(res.undo.col_map[5].is_none(), "y0 should be fixed to 1");

        // Build a feasible point in the reduced space (x1=50, x2=17, x3=100, x4=0 => x0=100; y1=y2=y3=1, y4=0).
        let orig_vals = [100.0, 50.0, 17.0, 100.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0];
        let mut x_red = vec![0.0; res.reduced.n_cols()];
        for (j, &v) in orig_vals.iter().enumerate() {
            if let Some(rj) = res.undo.col_map[j] {
                x_red[rj as usize] = v;
            }
        }
        let check = verify_postsolve(&mip, &res, &x_red, &Tolerances::default()).unwrap();
        assert!((check.orig_primal[0] - 100.0).abs() < 1e-12);
        assert_eq!(check.orig_primal[5], 1.0);
        assert!(check.obj_diff < 1e-12);
    }

    #[test]
    fn implied_free_degree3_dcmulti_style_substitution_and_cancellation() {
        // dcmulti-style degree-3 implied-free Z substitution:
        // r0: -x0 - x1 + z0 + z1 == 0
        // r1: 50*d0 - z0 <= 0           (implies z0 >= 50*d0 >= 0, and upper[z0] = +inf => implied-free!)
        // r2: 40*d1 - z1 <= 0
        // r3: -z0 - z1 + w == 0         (substituting z0 cancels z1!)
        // r4: w - 300*g <= 0
        // r5: w - 100*g >= 0
        // r6: x0 + 2*x1 <= 300 (keeps x0, x1 multi-row and non-parallel, just like dcmulti!)
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![6.0, 8.0, 2.0, 1.5, 1.0, 0.0, 0.0, 100.0],
            vec![0.0; 8],
            vec![200.0, 200.0, f64::INFINITY, f64::INFINITY, f64::INFINITY, 1.0, 1.0, 1.0],
            vec![
                VarType::Continuous, // 0: x0
                VarType::Continuous, // 1: x1
                VarType::Continuous, // 2: z0
                VarType::Continuous, // 3: z1
                VarType::Continuous, // 4: w
                VarType::Binary,     // 5: d0
                VarType::Binary,     // 6: d1
                VarType::Binary,     // 7: g
            ],
            vec![
                (vec![(0, -1.0), (1, -1.0), (2, 1.0), (3, 1.0)], RowSense::Eq, 0.0, 0.0),
                (vec![(5, 50.0), (2, -1.0)], RowSense::Le, 0.0, 0.0),
                (vec![(6, 40.0), (3, -1.0)], RowSense::Le, 0.0, 0.0),
                (vec![(2, -1.0), (3, -1.0), (4, 1.0)], RowSense::Eq, 0.0, 0.0),
                (vec![(4, 1.0), (7, -300.0)], RowSense::Le, 0.0, 0.0),
                (vec![(4, 1.0), (7, -100.0)], RowSense::Ge, 0.0, 0.0),
                (vec![(0, 1.0), (1, 2.0)], RowSense::Le, 300.0, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert!(
            res.stats.implied_free_substs >= 2,
            "expected both z0 and w substituted, got {}",
            res.stats.implied_free_substs
        );
        assert_eq!(res.reduced.n_rows(), 5);

        // Verify postsolve on a concrete feasible point: x0=60, x1=60, z0=70, z1=50, w=120, d0=1, d1=1, g=1.
        let orig = [60.0, 60.0, 70.0, 50.0, 120.0, 1.0, 1.0, 1.0];
        let mut x_red = vec![0.0; res.reduced.n_cols()];
        for (j, &v) in orig.iter().enumerate() {
            if let Some(rj) = res.undo.col_map[j] {
                x_red[rj as usize] = v;
            }
        }
        let check = verify_postsolve(&mip, &res, &x_red, &Tolerances::default()).unwrap();
        assert!((check.orig_primal[2] - 70.0).abs() < 1e-12);
        assert!((check.orig_primal[4] - 120.0).abs() < 1e-12);
        assert!(check.obj_diff < 1e-12);
    }

    #[test]
    fn vub_singleton_merge_and_postsolve() {
        // min 0*x0 + 2*y1 + 5*y2 + 1*x3
        // r0: x0 - 100*y1 <= 0  (tighter U=100)
        // r1: x0 - 300*y2 <= 0  (looser U=300 -> merged y2 = y1, cost[y1] becomes 7!)
        // r2: x0 + x3 >= 50
        // r3: x3 <= 40  (forces x0 >= 10 -> y1 = y2 = 1 at optimum, obj = 7 + 40 = 47)
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, 2.0, 5.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![300.0, 1.0, 1.0, 40.0],
            vec![VarType::Continuous, VarType::Binary, VarType::Binary, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, -100.0)], RowSense::Le, 0.0, 0.0),
                (vec![(0, 1.0), (2, -300.0)], RowSense::Le, 0.0, 0.0),
                (vec![(0, 1.0), (3, 1.0)], RowSense::Ge, 50.0, 0.0),
                (vec![(0, 1.0), (3, 2.0)], RowSense::Le, 200.0, 0.0),
            ],
        );
        // Disable bound_strengthening on this check so x0 >= 10 doesn't fix y1/y2 before merge!
        let mut cfg = PresolveConfig::default();
        cfg.enable_bound_strengthening = false;
        let res = presolve(&mip, &cfg).unwrap();
        assert_eq!(res.stats.vub_singletons_merged, 1);
        assert!(res.undo.col_map[2].is_none());
        let y1_red = res.undo.col_map[1].unwrap() as usize;
        assert!((res.reduced.lp.obj[y1_red] - 7.0).abs() < 1e-12);

        // Verify postsolve at (x0=20, y1=1, x3=30) -> y2=1, obj = 2 + 5 + 30 = 37.
        let orig = [20.0, 1.0, 1.0, 30.0];
        let mut x_red = vec![0.0; res.reduced.n_cols()];
        for (j, &v) in orig.iter().enumerate() {
            if let Some(rj) = res.undo.col_map[j] {
                x_red[rj as usize] = v;
            }
        }
        let check = verify_postsolve(&mip, &res, &x_red, &Tolerances::default()).unwrap();
        assert_eq!(check.orig_primal[2], 1.0);
        assert!((check.orig_feas.obj - 37.0).abs() < 1e-12);
        assert!(check.obj_diff < 1e-12);
    }

    #[test]
    fn dual_implied_eq_zero_cost_binary_pairs_neos859080_style() {
        // neos859080-style structure:
        // x0, x1 in [0, 10] integer (cost 1); b0, b1 in {0, 1} binary (cost 0)
        // r0: b0 + b1 <= 1          (single up-lock for both b0, b1 -> dual-implied b0 + b1 == 1!)
        // r1: x0 - 10*b0 <= 0       (only relaxes when b0 increases)
        // r2: x1 - 10*b1 <= 0       (only relaxes when b1 increases)
        // r3: x0 + x1 >= 3
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![1.0, 1.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0],
            vec![10.0, 10.0, 1.0, 1.0],
            vec![VarType::Integer, VarType::Integer, VarType::Binary, VarType::Binary],
            vec![
                (vec![(2, 1.0), (3, 1.0)], RowSense::Le, 1.0, 0.0),
                (vec![(0, 1.0), (2, -10.0)], RowSense::Le, 0.0, 0.0),
                (vec![(1, 1.0), (3, -10.0)], RowSense::Le, 0.0, 0.0),
                (vec![(0, 1.0), (1, 1.0)], RowSense::Ge, 3.0, 0.0),
            ],
        );
        let (orig_cnt, orig_best, _) = brute_force_solve(&mip);
        assert!(orig_cnt > 0);
        let res = presolve_default(&mip).unwrap();
        assert_eq!(res.status, PresolveStatus::Reduced);
        assert!(res.stats.dual_implied_eqs >= 1);
        assert!(res.stats.doubleton_eqs_eliminated >= 1);
        assert_eq!(res.reduced.n_cols(), 3);
        assert_eq!(res.reduced.n_rows(), 3);

        let (red_cnt, red_best, red_pts) = brute_force_solve(&res.reduced);
        assert!(red_cnt > 0);
        assert!((orig_best.unwrap() - red_best.unwrap()).abs() < 1e-12);
        let tol = Tolerances::default();
        for pt in &red_pts {
            let chk = verify_postsolve(&mip, &res, pt, &tol).unwrap();
            assert!(chk.obj_diff < 1e-12);
        }
    }

    #[test]
    fn coeff_tightening_large_scale_and_multi_sweep_bound_prop() {
        // Large-scale VUB row (max_abs_sum ~ 1e6) where old `max_err > 1e-9` guard skipped tightening!
        // x0 in [0, 5e5], y0 in {0, 1}, r0: x0 - 1e6*y0 <= 0 -> must tighten to x0 - 5e5*y0 <= 0!
        let mut cfg = PresolveConfig::default();
        cfg.enable_dual_fixing = false;
        cfg.enable_col_singleton = false;
        let mip = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![5e5, 1.0, 5e5],
            vec![VarType::Continuous, VarType::Binary, VarType::Continuous],
            vec![
                (vec![(0, 1.0), (1, -1e6)], RowSense::Le, 0.0, 0.0),
                (vec![(0, 1.0), (2, 1.0)], RowSense::Ge, 1e5, 0.0),
                (vec![(1, 1.0), (2, 1e-5)], RowSense::Ge, 0.5, 0.0),
            ],
        );
        let res = presolve(&mip, &cfg).unwrap();
        assert!(
            res.stats.coeffs_tightened >= 1,
            "expected large-scale VUB coeff tightening to fire"
        );
        let r0 = res.undo.row_map[0].unwrap() as usize;
        let y0 = res.undo.col_map[1].unwrap() as usize;
        let coeff = res.reduced.lp.csc.get(r0, y0);
        assert!(
            (coeff - (-5e5)).abs() < 1e-3,
            "expected coeff tightened from -1e6 to -5e5, got {coeff}"
        );

        // Multi-sweep bound propagation: chain of 8 equalities x_k <= x_{k-1} + 1 with x_0 <= 2
        // should propagate all the way to x_7 <= 9 in a single presolve round!
        let mut chain_rows = Vec::new();
        for k in 1..8usize {
            chain_rows.push((vec![(k, 1.0), (k - 1, -1.0)], RowSense::Le, 1.0, 0.0));
        }
        chain_rows.push((vec![(0, 1.0), (7, 1.0)], RowSense::Ge, 1.0, 0.0));
        let chain_mip = make_mip(
            Sense::Max,
            0.0,
            vec![1.0; 8],
            vec![0.0; 8],
            vec![2.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            vec![VarType::Continuous; 8],
            chain_rows,
        );
        let mut cfg1 = PresolveConfig::default();
        cfg1.max_rounds = 1;
        cfg1.enable_dual_fixing = false;
        cfg1.enable_col_singleton = false;
        cfg1.enable_doubleton_eq = false;
        cfg1.enable_implied_free_subst = false;
        let res1 = presolve(&chain_mip, &cfg1).unwrap();
        // With 4 inner sweeps, x1..x4+ tighten in round 1 (instead of only x1!).
        let c4 = res1.undo.col_map[4].unwrap() as usize;
        assert!(
            res1.reduced.lp.upper[c4] <= 6.0 + 1e-9,
            "multi-sweep bound prop should tighten x4 <= 6 in 1 round, got {}",
            res1.reduced.lp.upper[c4]
        );
    }

    #[test]
    fn adversarial_implied_free_unbounded_inexact_and_dual_eq_guards() {
        let tol = Tolerances::default();

        // Guard 1: Implied-free subst with 1/3 ratio on an unbounded variable must NOT drop
        // inexact floating-point residual!
        // r0 (Eq): 3*y + 2*u - 3*v == 0 (y in (-inf, inf), u, v in [0, +inf))
        // r1 (Le): y + (2/3)*u - v + x <= 0 (x in [0, 1], max x)
        // Point (y=0, u=3e17, v=2e17, x=1) is infeasible? Wait: y = (3v - 2u)/3 = 0, r1 = 0 + 2e17 - 2e17 + 1 = 1 > 0.
        // Instead r1: y + (2/3)*u - v + x <= 1 -> feasible at (y=0, u=3e17, v=2e17, x=1)!
        let mip_unb = make_mip(
            Sense::Max,
            0.0,
            vec![0.0, 0.0, 0.0, 1.0],
            vec![f64::NEG_INFINITY, 0.0, 0.0, 0.0],
            vec![f64::INFINITY, f64::INFINITY, f64::INFINITY, 1.0],
            vec![
                VarType::Continuous,
                VarType::Continuous,
                VarType::Continuous,
                VarType::Binary,
            ],
            vec![
                (vec![(0, 3.0), (1, 2.0), (2, -3.0)], RowSense::Eq, 0.0, 0.0),
                (vec![(0, 1.0), (1, 2.0 / 3.0), (2, -1.0), (3, 1.0)], RowSense::Le, 1.0, 0.0),
            ],
        );
        let res_unb = presolve_default(&mip_unb).unwrap();
        assert_eq!(res_unb.stats.implied_free_substs, 0);

        // Guard 2: pass_dual_implied_eq in isolation must NOT convert x0 + 2*x1 <= 2
        // (x0, x1 binary, cost 0) into equality (when x1=0, x0 can only reach 1 < 2, so
        // x0 + 2*x1 == 2 would cut off x1=0!).
        let mip_bad_eq = make_mip(
            Sense::Min,
            0.0,
            vec![0.0, 10.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![1.0, 1.0, 5.0],
            vec![VarType::Binary, VarType::Binary, VarType::Integer],
            vec![
                (vec![(0, 1.0), (1, 2.0)], RowSense::Le, 2.0, 0.0),
                (vec![(2, 1.0), (0, -5.0)], RowSense::Le, 0.0, 0.0),
                (vec![(2, 1.0), (1, 1.0)], RowSense::Ge, 1.0, 0.0),
            ],
        );
        let (oc, ob, _) = brute_force_solve(&mip_bad_eq);
        let mut cfg_no_ct = PresolveConfig::default();
        cfg_no_ct.enable_coeff_tightening = false;
        let res_bad = presolve(&mip_bad_eq, &cfg_no_ct).unwrap();
        // Specifically verify r0 (x0 + 2*x1 <= 2) was NOT falsely converted to equality!
        if let Some(r0_red) = res_bad.undo.row_map[0] {
            assert_eq!(
                res_bad.reduced.lp.row_sense[r0_red as usize],
                RowSense::Le,
                "r0 (x0 + 2*x1 <= 2) must remain Le, not Eq!"
            );
        }
        let (rc, rb, rpts) = brute_force_solve(&res_bad.reduced);
        assert!(oc > 0 && rc > 0);
        assert!((ob.unwrap() - rb.unwrap()).abs() < 1e-12);
        for pt in &rpts {
            let chk = verify_postsolve(&mip_bad_eq, &res_bad, pt, &tol).unwrap();
            assert!(chk.obj_diff < 1e-12);
        }
    }

    #[test]
    fn random_100_mixed_flow_and_binary_pair_mips_brute_force_postsolve() {
        // 100 random structured MIPs explicitly exercising ALL Wave 4B passes:
        // - Dual-implied zero-cost binary pairs (b0 + b1 <= 1 with VUBs)
        // - VUB binary singleton pairs sharing a variable
        // - Implied-free continuous flow equalities (degree 2 & 3)
        // - Multi-sweep bound propagation & coefficient tightening
        // Every instance is verified against brute-force enumeration for exact optimal objective,
        // exact feasibility/infeasibility agreement, and exact UndoStack postsolve!
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4B4B_2026_1226_F10Eu64);
        let tol = Tolerances::default();
        let mut total_die = 0usize;
        let mut total_ifs = 0usize;
        let mut total_vub = 0usize;
        let mut feas_insts = 0usize;
        let mut infeas_insts = 0usize;

        for inst in 0..100 {
            let sense = if inst % 2 == 0 { Sense::Min } else { Sense::Max };
            let sgn = sense.sign();
            let mode = inst % 3;

            if mode == 0 {
                // Pure integer/binary MIP with zero-cost binary pair + VUBs + random side rows.
                // Vars: 0,1 = general int [0,3]; 2,3 = zero-cost binaries [0,1]; 4 = binary [0,1].
                let c0 = ((rng.next_usize(7) as f64) - 3.0) * sgn;
                let c1 = ((rng.next_usize(7) as f64) - 3.0) * sgn;
                let c4 = (rng.next_usize(9) as f64) - 4.0;
                let rhs_sum = (rng.next_usize(6) as f64) + 1.0;
                let a4_0 = (rng.next_usize(3) as f64) - 1.0;
                let a4_1 = (rng.next_usize(3) as f64) - 1.0;
                let r4_rhs = (rng.next_usize(5) as f64) - 1.0;
                let mip = make_mip(
                    sense,
                    (inst as f64) * 0.5,
                    vec![c0, c1, 0.0, 0.0, c4],
                    vec![0.0; 5],
                    vec![3.0, 3.0, 1.0, 1.0, 1.0],
                    vec![
                        VarType::Integer,
                        VarType::Integer,
                        VarType::Binary,
                        VarType::Binary,
                        VarType::Binary,
                    ],
                    vec![
                        (vec![(2, 1.0), (3, 1.0)], RowSense::Le, 1.0, 0.0),
                        (vec![(0, 1.0), (2, -3.0)], RowSense::Le, 0.0, 0.0),
                        (vec![(1, 1.0), (3, -3.0)], RowSense::Le, 0.0, 0.0),
                        (vec![(0, 1.0), (1, 1.0), (4, 2.0)], RowSense::Ge, rhs_sum, 0.0),
                        (
                            vec![(0, a4_0), (1, a4_1), (4, 1.0)],
                            if inst % 4 == 0 { RowSense::Le } else { RowSense::Ge },
                            r4_rhs,
                            0.0,
                        ),
                    ],
                );
                let (oc, ob, _) = brute_force_solve(&mip);
                let res = presolve_default(&mip).unwrap();
                total_die += res.stats.dual_implied_eqs;
                if oc == 0 {
                    infeas_insts += 1;
                    if res.status != PresolveStatus::Infeasible {
                        let (rc, _, _) = brute_force_solve(&res.reduced);
                        assert_eq!(rc, 0, "inst {inst}: infeas mismatch");
                    }
                } else {
                    feas_insts += 1;
                    assert_ne!(res.status, PresolveStatus::Infeasible, "inst {inst}: false infeas");
                    let (rc, rb, rpts) = brute_force_solve(&res.reduced);
                    assert!(rc > 0, "inst {inst}: lost all feasible points");
                    assert!((ob.unwrap() - rb.unwrap()).abs() <= 1e-9 * (1.0 + ob.unwrap().abs()));
                    for pt in rpts.iter().take(16) {
                        let chk = verify_postsolve(&mip, &res, pt, &tol).unwrap();
                        assert!(chk.obj_diff <= 1e-9 * (1.0 + chk.orig_feas.obj.abs()));
                    }
                }
            } else if mode == 1 {
                // Duplicate VUB binary singletons sharing an integer variable x0 in [0, 3].
                // Costs on y1, y2 are favorable to stay 0 (eff_c >= 0).
                let c_y1 = ((1 + rng.next_usize(4)) as f64) * sgn;
                let c_y2 = ((1 + rng.next_usize(4)) as f64) * sgn;
                let c_x0 = (rng.next_usize(7) as f64) - 3.0;
                let c_x3 = (rng.next_usize(7) as f64) - 3.0;
                let u1 = (2 + rng.next_usize(3)) as f64;
                let u2 = (2 + rng.next_usize(3)) as f64;
                let mip = make_mip(
                    sense,
                    1.0,
                    vec![c_x0, c_y1, c_y2, c_x3],
                    vec![0.0; 4],
                    vec![3.0, 1.0, 1.0, 3.0],
                    vec![VarType::Integer, VarType::Binary, VarType::Binary, VarType::Integer],
                    vec![
                        (vec![(0, 1.0), (1, -u1)], RowSense::Le, 0.0, 0.0),
                        (vec![(0, 1.0), (2, -u2)], RowSense::Le, 0.0, 0.0),
                        (
                            vec![(0, 1.0), (3, 1.0)],
                            RowSense::Ge,
                            (rng.next_usize(5) as f64),
                            0.0,
                        ),
                        (
                            vec![(0, 2.0), (3, -1.0)],
                            RowSense::Le,
                            (1 + rng.next_usize(5)) as f64,
                            0.0,
                        ),
                    ],
                );
                let (oc, ob, _) = brute_force_solve(&mip);
                let res = presolve_default(&mip).unwrap();
                total_vub += res.stats.vub_singletons_merged;
                if oc == 0 {
                    infeas_insts += 1;
                    if res.status != PresolveStatus::Infeasible {
                        let (rc, _, _) = brute_force_solve(&res.reduced);
                        assert_eq!(rc, 0, "inst {inst}: infeas mismatch");
                    }
                } else {
                    feas_insts += 1;
                    assert_ne!(res.status, PresolveStatus::Infeasible, "inst {inst}: false infeas");
                    let (rc, rb, rpts) = brute_force_solve(&res.reduced);
                    assert!(rc > 0);
                    assert!((ob.unwrap() - rb.unwrap()).abs() <= 1e-9 * (1.0 + ob.unwrap().abs()));
                    for pt in rpts.iter().take(16) {
                        let chk = verify_postsolve(&mip, &res, pt, &tol).unwrap();
                        assert!(chk.obj_diff <= 1e-9 * (1.0 + chk.orig_feas.obj.abs()));
                    }
                }
            } else {
                // Mixed continuous-integer flow node where continuous y0 = x1 + x2 + b (always integer!)
                // is implied-free with col_deg == 2 or 3, so brute_force_solve over integer grid is exact!
                let b_shift = (rng.next_usize(2) as f64) + 1.0;
                let c0 = (rng.next_usize(7) as f64) - 3.0;
                let c1 = (rng.next_usize(7) as f64) - 3.0;
                let c2 = (rng.next_usize(7) as f64) - 3.0;
                let c3 = (rng.next_usize(7) as f64) - 3.0;
                let rhs2 = (2 + rng.next_usize(5)) as f64;
                let mip = make_mip(
                    sense,
                    -2.0,
                    vec![c0, c1, c2, c3],
                    vec![0.0, 0.0, 0.0, 0.0],
                    vec![10.0, 2.0, 2.0, 2.0],
                    vec![VarType::Continuous, VarType::Integer, VarType::Integer, VarType::Integer],
                    vec![
                        // y0 - x1 - x2 == b_shift => y0 in [1..=6] subset of [0, 10] (implied-free!)
                        (vec![(0, 1.0), (1, -1.0), (2, -1.0)], RowSense::Eq, b_shift, 0.0),
                        (vec![(0, 1.0), (3, 1.0)], RowSense::Le, rhs2, 0.0),
                        (vec![(1, 1.0), (2, 1.0), (3, 1.0)], RowSense::Ge, 1.0, 0.0),
                    ],
                );
                let (oc, ob, _) = brute_force_solve(&mip);
                let res = presolve_default(&mip).unwrap();
                total_ifs += res.stats.implied_free_substs;
                if oc == 0 {
                    infeas_insts += 1;
                    if res.status != PresolveStatus::Infeasible {
                        let (rc, _, _) = brute_force_solve(&res.reduced);
                        assert_eq!(rc, 0, "inst {inst}: infeas mismatch");
                    }
                } else {
                    feas_insts += 1;
                    assert_ne!(res.status, PresolveStatus::Infeasible, "inst {inst}: false infeas");
                    let (rc, rb, rpts) = brute_force_solve(&res.reduced);
                    assert!(rc > 0);
                    assert!((ob.unwrap() - rb.unwrap()).abs() <= 1e-9 * (1.0 + ob.unwrap().abs()));
                    for pt in rpts.iter().take(16) {
                        let chk = verify_postsolve(&mip, &res, pt, &tol).unwrap();
                        assert!(chk.obj_diff <= 1e-9 * (1.0 + chk.orig_feas.obj.abs()));
                    }
                }
            }
        }

        assert!(feas_insts >= 70, "expected >= 70 feasible instances, got {feas_insts}");
        assert!(total_die >= 20, "expected dual_implied_eqs >= 20, got {total_die}");
        assert!(total_vub >= 15, "expected vub_singletons_merged >= 15, got {total_vub}");
        assert!(total_ifs >= 20, "expected implied_free_substs >= 20, got {total_ifs}");
        eprintln!(
            "[W4B 100-MIP brute-force] feas={feas_insts} infeas={infeas_insts} die={total_die} vub={total_vub} ifs={total_ifs}"
        );
    }

    #[test]
    fn presolve_crossed_bounds_and_empty_integer_domain_return_infeasible() {
        // 1. Empty integer domain: x in [2.2, 2.8], x integer.
        let empty_int = make_mip(
            Sense::Min,
            0.0,
            vec![-1.0],
            vec![2.2],
            vec![2.8],
            vec![VarType::Integer],
            vec![(vec![(0, 1.0)], RowSense::Le, 100.0, 0.0)],
        );
        let res = presolve_default(&empty_int).expect("empty int domain must not error");
        assert_eq!(res.status, PresolveStatus::Infeasible);

        // 2. Crossed continuous bounds: x in [3.0, 2.0].
        let csc = CscMatrix::from_triplets(1, 1, &[Triplet::new(0, 0, 1.0)]).unwrap();
        let lp = LpProblem {
            name: "crossed".to_string(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![-1.0],
            lower: vec![3.0],
            upper: vec![2.0],
            row_sense: vec![RowSense::Le],
            rhs: vec![100.0],
            range_val: vec![0.0],
            csc,
            csr: None,
            col_names: vec!["x".into()],
            row_names: vec!["r1".into()],
        };
        let crossed = MipProblem::new_allow_crossed_bounds(lp, vec![VarType::Continuous]).unwrap();
        let res_crossed = presolve_default(&crossed).expect("crossed bounds must not error");
        assert_eq!(res_crossed.status, PresolveStatus::Infeasible);
    }
}
