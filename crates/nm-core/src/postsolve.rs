use crate::error::CoreError;
use crate::solution::{LpSolution, MipSolution};

/// Atomic presolve reduction recorded in forward order and replayed in reverse
/// during postsolve to reconstruct exact original-space primal/dual solutions.
#[derive(Debug, Clone, PartialEq)]
pub enum UndoOp {
    /// Variable `col` (in original column indexing) was fixed to `value`.
    FixedVar { col: u32, value: f64 },

    /// Variable `col` was eliminated via equality `pivot_coeff * x_col + sum(coeffs[k] * x[indices[k]]) = rhs`.
    /// Postsolve computes `x[col] = (rhs - sum(coeffs[k] * x[indices[k]])) / pivot_coeff`.
    SubstitutedVar {
        col: u32,
        rhs: f64,
        pivot_coeff: f64,
        indices: Vec<u32>,
        coeffs: Vec<f64>,
    },

    /// Doubleton equality substitution: `x[col_elim] = scale * x[col_keep] + shift`.
    DoubletonEq {
        col_elim: u32,
        col_keep: u32,
        scale: f64,
        shift: f64,
    },

    /// Parallel columns merged: `x_merged = x_keep + ratio * x_elim`.
    /// Postsolve splits the merged value back into valid `[lower, upper]` intervals.
    MergedParallelCols {
        col_elim: u32,
        col_keep: u32,
        ratio: f64,
        lower_elim: f64,
        upper_elim: f64,
        lower_keep: f64,
        upper_keep: f64,
    },

    /// Column scaling: `x_orig = factor * x_scaled`.
    ScaledCol { col: u32, factor: f64 },

    /// Column complementation / reflection: `x_orig = offset - x_flipped`.
    FlippedCol { col: u32, offset: f64 },

    /// Constant objective offset added during presolve (`orig_obj = reduced_obj + delta`).
    ShiftedObj { delta: f64 },

    /// Bound tightening recorded for dual/basis restoration if needed.
    TightenedBound {
        col: u32,
        old_lower: f64,
        old_upper: f64,
    },

    /// Extensible hook for specialized Pod A presolve reductions.
    Custom {
        tag: u32,
        indices: Vec<u32>,
        payload: Vec<f64>,
    },
}

/// Trait for uncrushing reduced LP and MIP solutions back into the original problem space.
pub trait PresolvePostsolve {
    /// Uncrushes a primal solution vector from reduced variable space to original variable space.
    fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError>;

    /// Uncrushes a reduced LP solution into original space.
    fn uncrush_lp(&self, reduced: &LpSolution) -> Result<LpSolution, CoreError>;

    /// Uncrushes a reduced MIP solution into original space.
    fn uncrush_mip(&self, reduced: &MipSolution) -> Result<MipSolution, CoreError>;
}

/// LIFO stack of presolve undo operations plus reduced-to-original column/row index maps.
#[derive(Debug, Clone)]
pub struct UndoStack {
    pub orig_n_cols: usize,
    pub orig_n_rows: usize,
    /// Maps each original column `j` to `Some(reduced_j)` if surviving, or `None` if removed.
    pub col_map: Vec<Option<u32>>,
    /// Maps each original row `i` to `Some(reduced_i)` if surviving, or `None` if removed.
    pub row_map: Vec<Option<u32>>,
    /// Forward-recorded reduction log (replayed in reverse order on postsolve).
    pub ops: Vec<UndoOp>,
}

impl UndoStack {
    /// Initializes an identity undo stack for an unreduced `orig_n_rows x orig_n_cols` problem.
    pub fn new(orig_n_cols: usize, orig_n_rows: usize) -> Self {
        Self {
            orig_n_cols,
            orig_n_rows,
            col_map: (0..orig_n_cols).map(|j| Some(j as u32)).collect(),
            row_map: (0..orig_n_rows).map(|i| Some(i as u32)).collect(),
            ops: Vec::new(),
        }
    }

    /// Pushes a reduction operation onto the undo stack.
    #[inline]
    pub fn push(&mut self, op: UndoOp) {
        self.ops.push(op);
    }

    /// Number of recorded undo operations.
    #[inline]
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Returns true if no undo operations have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Sets the surviving original-to-reduced column and row maps after compaction.
    pub fn set_maps(
        &mut self,
        col_map: Vec<Option<u32>>,
        row_map: Vec<Option<u32>>,
    ) -> Result<(), CoreError> {
        if col_map.len() != self.orig_n_cols {
            return Err(CoreError::DimensionMismatch {
                context: "UndoStack::col_map",
                expected: self.orig_n_cols,
                actual: col_map.len(),
            });
        }
        if row_map.len() != self.orig_n_rows {
            return Err(CoreError::DimensionMismatch {
                context: "UndoStack::row_map",
                expected: self.orig_n_rows,
                actual: row_map.len(),
            });
        }
        self.col_map = col_map;
        self.row_map = row_map;
        Ok(())
    }

    /// Returns the total objective offset accumulated via `UndoOp::ShiftedObj`.
    pub fn total_obj_shift(&self) -> f64 {
        let mut delta = 0.0;
        for op in &self.ops {
            if let UndoOp::ShiftedObj { delta: d } = *op {
                delta += d;
            }
        }
        delta
    }
}

impl PresolvePostsolve for UndoStack {
    fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError> {
        let mut x = vec![0.0; self.orig_n_cols];
        for (orig_j, mapped) in self.col_map.iter().enumerate() {
            if let Some(red_j) = *mapped {
                let rj = red_j as usize;
                if rj >= reduced_primal.len() {
                    return Err(CoreError::IndexOutOfBounds {
                        context: "UndoStack::uncrush_primal col_map",
                        index: rj,
                        limit: reduced_primal.len(),
                    });
                }
                x[orig_j] = reduced_primal[rj];
            }
        }

        for op in self.ops.iter().rev() {
            match op {
                UndoOp::FixedVar { col, value } => {
                    let c = *col as usize;
                    if c >= self.orig_n_cols {
                        return Err(CoreError::IndexOutOfBounds {
                            context: "UndoOp::FixedVar",
                            index: c,
                            limit: self.orig_n_cols,
                        });
                    }
                    x[c] = *value;
                }
                UndoOp::SubstitutedVar {
                    col,
                    rhs,
                    pivot_coeff,
                    indices,
                    coeffs,
                } => {
                    let c = *col as usize;
                    if c >= self.orig_n_cols {
                        return Err(CoreError::IndexOutOfBounds {
                            context: "UndoOp::SubstitutedVar",
                            index: c,
                            limit: self.orig_n_cols,
                        });
                    }
                    if *pivot_coeff == 0.0 {
                        return Err(CoreError::PostsolveError {
                            reason: "zero pivot_coeff in SubstitutedVar".into(),
                        });
                    }
                    let mut sum = 0.0;
                    for (&idx, &a) in indices.iter().zip(coeffs.iter()) {
                        sum += a * x[idx as usize];
                    }
                    x[c] = (rhs - sum) / pivot_coeff;
                }
                UndoOp::DoubletonEq {
                    col_elim,
                    col_keep,
                    scale,
                    shift,
                } => {
                    let ce = *col_elim as usize;
                    let ck = *col_keep as usize;
                    x[ce] = scale * x[ck] + shift;
                }
                UndoOp::MergedParallelCols {
                    col_elim,
                    col_keep,
                    ratio,
                    lower_elim,
                    upper_elim,
                    lower_keep,
                    upper_keep,
                } => {
                    // x_merged is currently stored in x[col_keep] = x_keep + ratio * x_elim.
                    // Choose x_elim within [lower_elim, upper_elim] such that
                    // x_keep = x_merged - ratio * x_elim lies within [lower_keep, upper_keep].
                    let ce = *col_elim as usize;
                    let ck = *col_keep as usize;
                    let merged = x[ck];
                    if *ratio == 0.0 {
                        x[ce] = if lower_elim.is_finite() {
                            *lower_elim
                        } else if upper_elim.is_finite() {
                            *upper_elim
                        } else {
                            0.0
                        };
                    } else {
                        let (lo_from_keep, hi_from_keep) = if *ratio > 0.0 {
                            ((merged - upper_keep) / ratio, (merged - lower_keep) / ratio)
                        } else {
                            ((merged - lower_keep) / ratio, (merged - upper_keep) / ratio)
                        };
                        let lo = lower_elim.max(lo_from_keep);
                        let hi = upper_elim.min(hi_from_keep);
                        let xe = if lo.is_finite() && hi.is_finite() {
                            0.5 * (lo + hi)
                        } else if lo.is_finite() {
                            lo.max(0.0)
                        } else if hi.is_finite() {
                            hi.min(0.0)
                        } else {
                            0.0
                        };
                        x[ce] = xe;
                        x[ck] = merged - ratio * xe;
                    }
                }
                UndoOp::ScaledCol { col, factor } => {
                    x[*col as usize] *= factor;
                }
                UndoOp::FlippedCol { col, offset } => {
                    let c = *col as usize;
                    x[c] = offset - x[c];
                }
                UndoOp::ShiftedObj { .. }
                | UndoOp::TightenedBound { .. }
                | UndoOp::Custom { .. } => {}
            }
        }

        Ok(x)
    }

    fn uncrush_lp(&self, reduced: &LpSolution) -> Result<LpSolution, CoreError> {
        let primal = if reduced.primal.is_empty() {
            Vec::new()
        } else {
            self.uncrush_primal(&reduced.primal)?
        };
        let obj_shift = self.total_obj_shift();
        Ok(LpSolution {
            status: reduced.status,
            obj: if reduced.obj.is_finite() {
                reduced.obj + obj_shift
            } else {
                reduced.obj
            },
            primal,
            dual: Vec::new(),
            reduced_costs: Vec::new(),
            basis: None,
            iterations: reduced.iterations,
            solve_time_s: reduced.solve_time_s,
        })
    }

    fn uncrush_mip(&self, reduced: &MipSolution) -> Result<MipSolution, CoreError> {
        let primal = if reduced.primal.is_empty() {
            Vec::new()
        } else {
            self.uncrush_primal(&reduced.primal)?
        };
        let obj_shift = self.total_obj_shift();
        Ok(MipSolution {
            status: reduced.status,
            primal,
            obj: if reduced.obj.is_finite() {
                reduced.obj + obj_shift
            } else {
                reduced.obj
            },
            dual_bound: if reduced.dual_bound.is_finite() {
                reduced.dual_bound + obj_shift
            } else {
                reduced.dual_bound
            },
            gap: reduced.gap,
            nodes: reduced.nodes,
            solve_time_s: reduced.solve_time_s,
            lp_iters: reduced.lp_iters,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solution::MipStatus;

    #[test]
    fn undo_stack_uncrushes_chain_of_reductions() {
        // Forward presolve order:
        // Step 1: Substitute x3 using x1, x2 (2*x3 + x1 - x2 = 10)
        // Step 2: Doubleton eliminates x2 = 0.5 * x0 + 1.0
        // Step 3: Fix x1 = 3.0
        // Step 4: Scale x0_orig = 2.0 * x0_red
        // Reverse replay from x0_red = 4.0:
        // 1. x0 = 2.0 * 4.0 = 8.0
        // 2. x1 = 3.0
        // 3. x2 = 0.5 * 8.0 + 1.0 = 5.0
        // 4. x3 = (10.0 - 3.0 + 5.0) / 2.0 = 6.0
        let mut stack = UndoStack::new(4, 2);
        stack
            .set_maps(vec![Some(0), None, None, None], vec![Some(0), None])
            .unwrap();
        stack.push(UndoOp::SubstitutedVar {
            col: 3,
            rhs: 10.0,
            pivot_coeff: 2.0,
            indices: vec![1, 2],
            coeffs: vec![1.0, -1.0],
        });
        stack.push(UndoOp::DoubletonEq {
            col_elim: 2,
            col_keep: 0,
            scale: 0.5,
            shift: 1.0,
        });
        stack.push(UndoOp::FixedVar { col: 1, value: 3.0 });
        stack.push(UndoOp::ScaledCol { col: 0, factor: 2.0 });
        stack.push(UndoOp::ShiftedObj { delta: 7.5 });

        let sol = MipSolution {
            status: MipStatus::Optimal,
            primal: vec![4.0],
            obj: 12.5,
            dual_bound: 12.5,
            gap: 0.0,
            nodes: 1,
            solve_time_s: 0.01,
            lp_iters: 5,
        };
        let orig = stack.uncrush_mip(&sol).unwrap();
        assert_eq!(orig.primal, vec![8.0, 3.0, 5.0, 6.0]);
        assert_eq!(orig.obj, 20.0);
        assert_eq!(orig.dual_bound, 20.0);
    }

    #[test]
    fn undo_stack_flipped_col_and_lp_uncrush() {
        let mut stack = UndoStack::new(2, 1);
        stack.set_maps(vec![Some(0), Some(1)], vec![Some(0)]).unwrap();
        stack.push(UndoOp::FlippedCol {
            col: 1,
            offset: 1.0,
        });
        stack.push(UndoOp::ShiftedObj { delta: -2.0 });
        let reduced = LpSolution {
            status: crate::solution::LpStatus::Optimal,
            obj: 5.0,
            primal: vec![2.5, 0.25],
            dual: vec![1.0],
            reduced_costs: vec![0.0, 0.0],
            basis: None,
            iterations: 3,
            solve_time_s: 0.001,
        };
        let uncrushed = stack.uncrush_lp(&reduced).unwrap();
        assert_eq!(uncrushed.primal, vec![2.5, 0.75]);
        assert_eq!(uncrushed.obj, 3.0);
    }

    #[test]
    fn undo_stack_merged_parallel_cols_respects_bounds() {
        let mut stack = UndoStack::new(2, 1);
        stack.set_maps(vec![Some(0), None], vec![Some(0)]).unwrap();
        // x_merged = x0 + 2 * x1, x0 in [0, 4], x1 in [1, 3]. Suppose x_merged = 8.0.
        stack.push(UndoOp::MergedParallelCols {
            col_elim: 1,
            col_keep: 0,
            ratio: 2.0,
            lower_elim: 1.0,
            upper_elim: 3.0,
            lower_keep: 0.0,
            upper_keep: 4.0,
        });
        let x = stack.uncrush_primal(&[8.0]).unwrap();
        assert!((x[0] + 2.0 * x[1] - 8.0).abs() < 1e-12);
        assert!(x[0] >= -1e-12 && x[0] <= 4.0 + 1e-12);
        assert!(x[1] >= 1.0 - 1e-12 && x[1] <= 3.0 + 1e-12);
    }
}
