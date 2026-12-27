//! Multi-restart `UndoStack` composition, exact chained postsolve, and forward primal projection.
//!
//! Supports both:
//! - [`UndoChain`]: ordered list of `nm_core::UndoStack` stages replayed in exact reverse order
//!   (and flattenable to a single `nm_core::UndoStack` via [`UndoChain::flatten`]).
//! - [`compose_undo_stacks`]: directly merges an outer `UndoStack` (`orig -> mid`) and inner
//!   `UndoStack` (`mid -> red`) into one flattened `UndoStack` (`orig -> red`).
//! - [`project_primal_forward`]: maps a known feasible incumbent forward through a new presolve
//!   stage's `UndoStack` so it can be verified and passed into the restarted solve as a warm
//!   incumbent.

use nm_core::{
    CoreError, LpSolution, MipProblem, MipSolution, PresolvePostsolve, Tolerances, UndoOp,
    UndoStack,
};
use nm_presolve::verify_mip_feasible;

/// Composes `outer` (`orig -> mid`) followed by `inner` (`mid -> red`) into a single flattened
/// `UndoStack` (`orig -> red`).
///
/// Replaying the composed stack's `ops` in reverse order executes `inner.ops` (remapped to
/// original column indices) first, reconstructing `mid` space, followed by `outer.ops`,
/// reconstructing exact `orig` space.
pub fn compose_undo_stacks(outer: &UndoStack, inner: &UndoStack) -> Result<UndoStack, CoreError> {
    let mid_n_cols = inner.orig_n_cols;
    let mut mid_to_orig: Vec<Option<usize>> = vec![None; mid_n_cols];

    for (orig_j, mapped) in outer.col_map.iter().enumerate() {
        if let Some(mid_j) = *mapped {
            let mj = mid_j as usize;
            if mj >= mid_n_cols {
                return Err(CoreError::IndexOutOfBounds {
                    context: "compose_undo_stacks outer.col_map -> inner.orig_n_cols",
                    index: mj,
                    limit: mid_n_cols,
                });
            }
            if mid_to_orig[mj].is_some() {
                return Err(CoreError::PostsolveError {
                    reason: format!(
                        "outer UndoStack col_map is not injective on surviving column {mj}"
                    ),
                });
            }
            mid_to_orig[mj] = Some(orig_j);
        }
    }

    let map_col = |mid_col: u32, ctx: &'static str| -> Result<u32, CoreError> {
        let mj = mid_col as usize;
        if mj >= mid_n_cols {
            return Err(CoreError::IndexOutOfBounds {
                context: ctx,
                index: mj,
                limit: mid_n_cols,
            });
        }
        match mid_to_orig[mj] {
            Some(orig_j) => Ok(orig_j as u32),
            None => Err(CoreError::PostsolveError {
                reason: format!("{ctx}: inner column {mj} has no preimage in outer UndoStack"),
            }),
        }
    };

    let mut ops = Vec::with_capacity(outer.ops.len() + inner.ops.len());
    ops.extend(outer.ops.iter().cloned());

    for op in &inner.ops {
        let remapped = match op {
            UndoOp::FixedVar { col, value } => UndoOp::FixedVar {
                col: map_col(*col, "compose FixedVar")?,
                value: *value,
            },
            UndoOp::SubstitutedVar {
                col,
                rhs,
                pivot_coeff,
                indices,
                coeffs,
            } => {
                let mut orig_indices = Vec::with_capacity(indices.len());
                for &idx in indices {
                    orig_indices.push(map_col(idx, "compose SubstitutedVar::indices")?);
                }
                UndoOp::SubstitutedVar {
                    col: map_col(*col, "compose SubstitutedVar::col")?,
                    rhs: *rhs,
                    pivot_coeff: *pivot_coeff,
                    indices: orig_indices,
                    coeffs: coeffs.clone(),
                }
            }
            UndoOp::DoubletonEq {
                col_elim,
                col_keep,
                scale,
                shift,
            } => UndoOp::DoubletonEq {
                col_elim: map_col(*col_elim, "compose DoubletonEq::col_elim")?,
                col_keep: map_col(*col_keep, "compose DoubletonEq::col_keep")?,
                scale: *scale,
                shift: *shift,
            },
            UndoOp::MergedParallelCols {
                col_elim,
                col_keep,
                ratio,
                lower_elim,
                upper_elim,
                lower_keep,
                upper_keep,
            } => UndoOp::MergedParallelCols {
                col_elim: map_col(*col_elim, "compose MergedParallelCols::col_elim")?,
                col_keep: map_col(*col_keep, "compose MergedParallelCols::col_keep")?,
                ratio: *ratio,
                lower_elim: *lower_elim,
                upper_elim: *upper_elim,
                lower_keep: *lower_keep,
                upper_keep: *upper_keep,
            },
            UndoOp::ScaledCol { col, factor } => UndoOp::ScaledCol {
                col: map_col(*col, "compose ScaledCol")?,
                factor: *factor,
            },
            UndoOp::FlippedCol { col, offset } => UndoOp::FlippedCol {
                col: map_col(*col, "compose FlippedCol")?,
                offset: *offset,
            },
            UndoOp::ShiftedObj { delta } => UndoOp::ShiftedObj { delta: *delta },
            UndoOp::TightenedBound {
                col,
                old_lower,
                old_upper,
            } => UndoOp::TightenedBound {
                col: map_col(*col, "compose TightenedBound")?,
                old_lower: *old_lower,
                old_upper: *old_upper,
            },
            UndoOp::Custom {
                tag,
                indices,
                payload,
            } => {
                let mut orig_indices = Vec::with_capacity(indices.len());
                for &idx in indices {
                    orig_indices.push(map_col(idx, "compose Custom::indices")?);
                }
                UndoOp::Custom {
                    tag: *tag,
                    indices: orig_indices,
                    payload: payload.clone(),
                }
            }
        };
        ops.push(remapped);
    }

    let mut col_map = Vec::with_capacity(outer.orig_n_cols);
    for mapped in &outer.col_map {
        match *mapped {
            Some(mid_j) => col_map.push(inner.col_map[mid_j as usize]),
            None => col_map.push(None),
        }
    }

    // Inner may have more rows than outer's surviving rows (e.g. appended global cuts).
    // Original rows that survived outer are mapped through inner.row_map when in range.
    let mut row_map = Vec::with_capacity(outer.orig_n_rows);
    for mapped in &outer.row_map {
        match *mapped {
            Some(mid_i) => {
                let mi = mid_i as usize;
                row_map.push(inner.row_map.get(mi).copied().flatten());
            }
            None => row_map.push(None),
        }
    }

    let mut composed = UndoStack::new(outer.orig_n_cols, outer.orig_n_rows);
    composed.set_maps(col_map, row_map)?;
    composed.ops = ops;
    Ok(composed)
}

/// Forward-maps a primal vector `prev_primal` (length `stage_undo.orig_n_cols`) through a
/// presolve `stage_undo` to construct a candidate primal vector of length `next_n_cols` in the
/// post-presolve space.
///
/// The caller MUST validate the resulting candidate against the post-presolve `MipProblem`
/// via `verify_mip_feasible` (e.g. dual-fixing or cutoff-based tightenings may have altered the
/// feasible set).
pub fn project_primal_forward(
    stage_undo: &UndoStack,
    prev_primal: &[f64],
    next_n_cols: usize,
) -> Result<Vec<f64>, CoreError> {
    if prev_primal.len() != stage_undo.orig_n_cols {
        return Err(CoreError::DimensionMismatch {
            context: "project_primal_forward",
            expected: stage_undo.orig_n_cols,
            actual: prev_primal.len(),
        });
    }

    let mut x = prev_primal.to_vec();
    for op in &stage_undo.ops {
        match op {
            UndoOp::MergedParallelCols {
                col_elim,
                col_keep,
                ratio,
                ..
            } => {
                let ce = *col_elim as usize;
                let ck = *col_keep as usize;
                if ce < x.len() && ck < x.len() {
                    x[ck] += ratio * x[ce];
                }
            }
            UndoOp::ScaledCol { col, factor } => {
                let c = *col as usize;
                if c < x.len() && *factor != 0.0 {
                    x[c] /= factor;
                }
            }
            UndoOp::FlippedCol { col, offset } => {
                let c = *col as usize;
                if c < x.len() {
                    x[c] = offset - x[c];
                }
            }
            UndoOp::FixedVar { .. }
            | UndoOp::SubstitutedVar { .. }
            | UndoOp::DoubletonEq { .. }
            | UndoOp::ShiftedObj { .. }
            | UndoOp::TightenedBound { .. }
            | UndoOp::Custom { .. } => {}
        }
    }

    let mut next = vec![0.0; next_n_cols];
    for (prev_j, mapped) in stage_undo.col_map.iter().enumerate() {
        if let Some(next_j) = *mapped {
            let nj = next_j as usize;
            if nj >= next_n_cols {
                return Err(CoreError::IndexOutOfBounds {
                    context: "project_primal_forward col_map",
                    index: nj,
                    limit: next_n_cols,
                });
            }
            next[nj] = x[prev_j];
        }
    }

    Ok(next)
}

/// Multi-stage composed undo chain spanning initial root preprocessing and any number of
/// subsequent in-tree root restarts.
#[derive(Debug, Clone)]
pub struct UndoChain {
    orig_n_cols: usize,
    orig_n_rows: usize,
    stages: Vec<UndoStack>,
}

impl UndoChain {
    /// Creates an identity `UndoChain` with zero reduction stages.
    pub fn identity(orig_n_cols: usize, orig_n_rows: usize) -> Self {
        Self {
            orig_n_cols,
            orig_n_rows,
            stages: Vec::new(),
        }
    }

    /// Creates an `UndoChain` initialized with a single `UndoStack`.
    pub fn from_single(stage: UndoStack) -> Self {
        let orig_n_cols = stage.orig_n_cols;
        let orig_n_rows = stage.orig_n_rows;
        Self {
            orig_n_cols,
            orig_n_rows,
            stages: vec![stage],
        }
    }

    /// Creates an `UndoChain` from an ordered vector of forward `UndoStack` stages.
    pub fn from_stages(orig_n_cols: usize, orig_n_rows: usize, stages: Vec<UndoStack>) -> Self {
        Self {
            orig_n_cols,
            orig_n_rows,
            stages,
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

    /// Number of composed stages in this chain.
    #[inline]
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }

    /// Original column count before any presolve stage.
    #[inline]
    pub fn orig_n_cols(&self) -> usize {
        self.orig_n_cols
    }

    /// Original row count before any presolve stage.
    #[inline]
    pub fn orig_n_rows(&self) -> usize {
        self.orig_n_rows
    }

    /// Returns the total explicit `UndoOp::ShiftedObj` offset across all stages.
    pub fn total_obj_shift(&self) -> f64 {
        self.stages.iter().map(UndoStack::total_obj_shift).sum()
    }

    /// Flattens the entire chain into a single `nm_core::UndoStack` via [`compose_undo_stacks`].
    pub fn flatten(&self) -> Result<UndoStack, CoreError> {
        let mut iter = self.stages.iter();
        let Some(first) = iter.next() else {
            return Ok(UndoStack::new(self.orig_n_cols, self.orig_n_rows));
        };
        let mut acc = first.clone();
        for stage in iter {
            acc = compose_undo_stacks(&acc, stage)?;
        }
        Ok(acc)
    }

    /// Uncrushes `reduced_primal` back to `orig_mip` space, snaps integral variables within
    /// `tol.int`, clamps tiny bound noise within `tol.feas`, and verifies exact feasibility on
    /// `orig_mip`.
    pub fn uncrush_and_verify(
        &self,
        orig_mip: &MipProblem,
        reduced_primal: &[f64],
        tol: &Tolerances,
    ) -> Result<(Vec<f64>, f64), CoreError> {
        let mut x_orig = self.uncrush_primal(reduced_primal)?;
        if x_orig.len() != orig_mip.n_cols() {
            return Err(CoreError::DimensionMismatch {
                context: "UndoChain::uncrush_and_verify",
                expected: orig_mip.n_cols(),
                actual: x_orig.len(),
            });
        }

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

impl PresolvePostsolve for UndoChain {
    fn uncrush_primal(&self, reduced_primal: &[f64]) -> Result<Vec<f64>, CoreError> {
        if self.stages.is_empty() {
            if reduced_primal.len() != self.orig_n_cols {
                return Err(CoreError::DimensionMismatch {
                    context: "UndoChain::uncrush_primal (identity)",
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
                    context: "UndoChain::uncrush_lp (identity)",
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
                    context: "UndoChain::uncrush_mip (identity)",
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
