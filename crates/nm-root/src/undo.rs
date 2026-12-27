//! Multi-stage composed presolve undo stack (`ComposedUndo`).
//!
//! Composes zero, one, or more `nm_core::UndoStack` stages produced across multi-pass
//! presolve (e.g., initial presolve -> probing -> second presolve) and replays them in
//! exact reverse order to reconstruct original-space primal solutions and verify exact
//! original feasibility.

use nm_core::{
    CoreError, LpSolution, MipProblem, MipSolution, PresolvePostsolve, Tolerances, UndoStack,
};
use nm_presolve::verify_mip_feasible;

/// Composed multi-stage presolve undo stack replaying stages in exact reverse uncrush order.
#[derive(Debug, Clone)]
pub struct ComposedUndo {
    orig_n_cols: usize,
    orig_n_rows: usize,
    stages: Vec<UndoStack>,
}

impl ComposedUndo {
    /// Creates an identity `ComposedUndo` with zero reduction stages.
    pub fn identity(orig_n_cols: usize, orig_n_rows: usize) -> Self {
        Self {
            orig_n_cols,
            orig_n_rows,
            stages: Vec::new(),
        }
    }

    /// Creates a `ComposedUndo` initialized with a single `UndoStack` stage.
    pub fn from_single(stage: UndoStack) -> Self {
        let orig_n_cols = stage.orig_n_cols;
        let orig_n_rows = stage.orig_n_rows;
        Self {
            orig_n_cols,
            orig_n_rows,
            stages: vec![stage],
        }
    }

    /// Appends a subsequent presolve `UndoStack` stage in forward execution order.
    pub fn push_stage(&mut self, stage: UndoStack) {
        self.stages.push(stage);
    }

    /// Returns the ordered forward stages.
    #[inline]
    pub fn stages(&self) -> &[UndoStack] {
        &self.stages
    }

    /// Returns the number of composed presolve stages.
    #[inline]
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }

    /// Original problem column count before any presolve stage.
    #[inline]
    pub fn orig_n_cols(&self) -> usize {
        self.orig_n_cols
    }

    /// Original problem row count before any presolve stage.
    #[inline]
    pub fn orig_n_rows(&self) -> usize {
        self.orig_n_rows
    }

    /// Returns the sum of explicit `UndoOp::ShiftedObj` offsets across all stages.
    ///
    /// Note: `nm-presolve` folds eliminated-variable objective constants directly into
    /// `reduced.lp.obj_offset`, so its `total_obj_shift()` is `0.0`. Summing stage shifts
    /// preserves compatibility with any stage that pushes explicit `ShiftedObj` operations.
    pub fn total_obj_shift(&self) -> f64 {
        self.stages.iter().map(UndoStack::total_obj_shift).sum()
    }

    /// Uncrushes `reduced_primal` back to original variable space, snaps integral variables
    /// within `tol.int` to exact integers, and verifies exact feasibility on `orig_mip`.
    ///
    /// Returns `Ok((orig_primal, orig_obj))` if and only if the uncrushed solution is
    /// strictly verified feasible on `orig_mip`.
    pub fn uncrush_and_verify(
        &self,
        orig_mip: &MipProblem,
        reduced_primal: &[f64],
        tol: &Tolerances,
    ) -> Result<(Vec<f64>, f64), CoreError> {
        let mut x_orig = self.uncrush_primal(reduced_primal)?;
        if x_orig.len() != orig_mip.n_cols() {
            return Err(CoreError::DimensionMismatch {
                context: "ComposedUndo::uncrush_and_verify",
                expected: orig_mip.n_cols(),
                actual: x_orig.len(),
            });
        }

        // Clean tiny floating-point noise on integral variables and bound clamping.
        for j in 0..x_orig.len() {
            let v = x_orig[j];
            if !v.is_finite() {
                return Err(CoreError::PostsolveError {
                    reason: format!("non-finite uncrushed value at col {j}"),
                });
            }
            if orig_mip.var_types[j].is_integral() {
                let r = v.round();
                if (v - r).abs() <= tol.int {
                    x_orig[j] = r;
                }
            }
            let lo = orig_mip.lp.lower[j];
            let hi = orig_mip.lp.upper[j];
            if lo.is_finite() && x_orig[j] < lo && lo - x_orig[j] <= tol.feas {
                x_orig[j] = lo;
            }
            if hi.is_finite() && x_orig[j] > hi && x_orig[j] - hi <= tol.feas {
                x_orig[j] = hi;
            }
        }

        verify_mip_feasible(orig_mip, &x_orig, tol).map_err(|e| CoreError::PostsolveError {
            reason: format!("original feasibility check failed: {e}"),
        })?;

        let obj = orig_mip.lp.eval_obj(&x_orig);
        Ok((x_orig, obj))
    }
}

impl PresolvePostsolve for ComposedUndo {
    fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError> {
        if self.stages.is_empty() {
            if reduced_primal.len() != self.orig_n_cols {
                return Err(CoreError::DimensionMismatch {
                    context: "ComposedUndo::uncrush_primal (identity)",
                    expected: self.orig_n_cols,
                    actual: reduced_primal.len(),
                });
            }
            return Ok(reduced_primal.to_vec());
        }

        let mut cur = reduced_primal.to_vec();
        for stage in self.stages.iter().rev() {
            cur = stage.uncrush_primal(&cur)?;
        }
        Ok(cur)
    }

    fn uncrush_lp(&self, reduced: &LpSolution) -> Result<LpSolution, CoreError> {
        if self.stages.is_empty() {
            if !reduced.primal.is_empty() && reduced.primal.len() != self.orig_n_cols {
                return Err(CoreError::DimensionMismatch {
                    context: "ComposedUndo::uncrush_lp (identity)",
                    expected: self.orig_n_cols,
                    actual: reduced.primal.len(),
                });
            }
            return Ok(reduced.clone());
        }

        let mut cur = reduced.clone();
        for stage in self.stages.iter().rev() {
            cur = stage.uncrush_lp(&cur)?;
        }
        Ok(cur)
    }

    fn uncrush_mip(&self, reduced: &MipSolution) -> Result<MipSolution, CoreError> {
        if self.stages.is_empty() {
            if !reduced.primal.is_empty() && reduced.primal.len() != self.orig_n_cols {
                return Err(CoreError::DimensionMismatch {
                    context: "ComposedUndo::uncrush_mip (identity)",
                    expected: self.orig_n_cols,
                    actual: reduced.primal.len(),
                });
            }
            return Ok(reduced.clone());
        }

        let mut cur = reduced.clone();
        for stage in self.stages.iter().rev() {
            cur = stage.uncrush_mip(&cur)?;
        }
        Ok(cur)
    }
}
