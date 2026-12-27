use crate::error::CoreError;
use crate::matrix::{CscMatrix, CsrMatrix};
use crate::tol::Tolerances;

/// Optimization objective sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Sense {
    Min = 0,
    Max = 1,
}

impl Sense {
    /// Returns `+1.0` for minimization and `-1.0` for maximization.
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            Sense::Min => 1.0,
            Sense::Max => -1.0,
        }
    }
}

/// Integrality classification of a decision variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum VarType {
    Continuous = 0,
    Integer = 1,
    Binary = 2,
}

impl VarType {
    /// Returns true if the variable is required to take integer values (`Integer` or `Binary`).
    #[inline]
    pub const fn is_integral(self) -> bool {
        matches!(self, VarType::Integer | VarType::Binary)
    }
}

/// Linear constraint row sense.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum RowSense {
    /// `a^T x <= rhs`
    Le = 0,
    /// `a^T x == rhs`
    Eq = 1,
    /// `a^T x >= rhs`
    Ge = 2,
    /// Two-sided range constraint:
    /// - if `range_val >= 0.0`: `rhs <= a^T x <= rhs + range_val`
    /// - if `range_val < 0.0`: `rhs + range_val <= a^T x <= rhs`
    Range = 3,
}

impl RowSense {
    /// Converts `(self, rhs, range_val)` into explicit `(lower, upper)` row activity bounds.
    #[inline]
    pub fn bounds(self, rhs: f64, range_val: f64) -> (f64, f64) {
        match self {
            RowSense::Le => (f64::NEG_INFINITY, rhs),
            RowSense::Eq => (rhs, rhs),
            RowSense::Ge => (rhs, f64::INFINITY),
            RowSense::Range => {
                if range_val >= 0.0 {
                    (rhs, rhs + range_val)
                } else {
                    (rhs + range_val, rhs)
                }
            }
        }
    }

    /// Applies the exact MPS `RANGES` sign specification to an existing row `(orig_sense, rhs)`
    /// and returns canonical `(RowSense, rhs, range_val)` with `range_val >= 0.0`.
    ///
    /// MPS specification:
    /// - `Ge` with range `r`: `[rhs, rhs + |r|]`
    /// - `Le` with range `r`: `[rhs - |r|, rhs]`
    /// - `Eq` with range `r > 0`: `[rhs, rhs + r]`
    /// - `Eq` with range `r < 0`: `[rhs + r, rhs]`
    /// - `r == 0.0`: equality `[rhs, rhs]`
    pub fn from_mps_range(orig_sense: RowSense, rhs: f64, mps_r: f64) -> (RowSense, f64, f64) {
        if mps_r == 0.0 {
            return (RowSense::Eq, rhs, 0.0);
        }
        match orig_sense {
            RowSense::Ge => (RowSense::Range, rhs, mps_r.abs()),
            RowSense::Le => {
                let width = mps_r.abs();
                (RowSense::Range, rhs - width, width)
            }
            RowSense::Eq => {
                if mps_r > 0.0 {
                    (RowSense::Range, rhs, mps_r)
                } else {
                    (RowSense::Range, rhs + mps_r, -mps_r)
                }
            }
            RowSense::Range => {
                let (lo, hi) = RowSense::Range.bounds(rhs, mps_r);
                (RowSense::Range, lo, hi - lo)
            }
        }
    }
}

/// Canonical Linear Programming (LP) problem representation.
///
/// Objective: `sense (obj^T x + obj_offset)`
/// Subject to:
/// - `lhs_i <= (A x)_i <= rhs_i` where `(lhs_i, rhs_i) = row_sense[i].bounds(rhs[i], range_val[i])`
/// - `lower[j] <= x_j <= upper[j]` (with `f64::NEG_INFINITY` / `f64::INFINITY` for unbounded sides)
#[derive(Debug, Clone)]
pub struct LpProblem {
    pub name: String,
    pub sense: Sense,
    pub obj_offset: f64,
    pub obj: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub row_sense: Vec<RowSense>,
    pub rhs: Vec<f64>,
    pub range_val: Vec<f64>,
    pub csc: CscMatrix,
    pub csr: Option<CsrMatrix>,
    pub col_names: Vec<String>,
    pub row_names: Vec<String>,
}

impl LpProblem {
    /// Creates an empty LP problem with no rows and no columns.
    pub fn empty(name: impl Into<String>, sense: Sense) -> Self {
        Self {
            name: name.into(),
            sense,
            obj_offset: 0.0,
            obj: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
            row_sense: Vec::new(),
            rhs: Vec::new(),
            range_val: Vec::new(),
            csc: CscMatrix::zeros(0, 0),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        }
    }

    /// Number of constraint rows `m`.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.csc.n_rows
    }

    /// Number of structural variables `n`.
    #[inline]
    pub fn n_cols(&self) -> usize {
        self.csc.n_cols
    }

    /// Number of nonzeros in the constraint matrix.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.csc.nnz()
    }

    /// Returns `(lhs, rhs)` activity bounds for row `i`.
    #[inline]
    pub fn row_bounds(&self, i: usize) -> (f64, f64) {
        self.row_sense[i].bounds(self.rhs[i], self.range_val[i])
    }

    /// Materializes `(row_lower, row_upper)` vectors for all rows.
    pub fn all_row_bounds(&self) -> (Vec<f64>, Vec<f64>) {
        let m = self.n_rows();
        let mut lo = Vec::with_capacity(m);
        let mut hi = Vec::with_capacity(m);
        for i in 0..m {
            let (l, u) = self.row_bounds(i);
            lo.push(l);
            hi.push(u);
        }
        (lo, hi)
    }

    /// Lazily builds and caches the CSR representation of the constraint matrix in `O(nnz)` time.
    pub fn ensure_csr(&mut self) -> &CsrMatrix {
        if self.csr.is_none() {
            self.csr = Some(self.csc.to_csr());
        }
        self.csr.as_ref().expect("csr just initialized")
    }

    /// Returns the cached CSR matrix if already materialized.
    #[inline]
    pub fn csr(&self) -> Option<&CsrMatrix> {
        self.csr.as_ref()
    }

    /// Evaluates `obj^T x + obj_offset`.
    pub fn eval_obj(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.n_cols());
        let mut sum = self.obj_offset;
        for (&c, &xj) in self.obj.iter().zip(x.iter()) {
            sum += c * xj;
        }
        sum
    }

    /// Evaluates `A * x` into a newly allocated vector of length `n_rows`.
    pub fn eval_row_activities(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.n_rows()];
        self.csc.mul_vec(x, &mut y);
        y
    }

    /// Validates all vector lengths, finiteness, NaN-free bounds, and matrix structure,
    /// while permitting crossed variable bounds (`lower[j] > upper[j]`) so solvers and
    /// presolvers can classify such models as [`crate::MipStatus::Infeasible`].
    pub fn validate_structure(&self) -> Result<(), CoreError> {
        self.csc.validate()?;
        let m = self.n_rows();
        let n = self.n_cols();

        let check_len = |ctx: &'static str, expected: usize, actual: usize| {
            if expected != actual {
                Err(CoreError::DimensionMismatch {
                    context: ctx,
                    expected,
                    actual,
                })
            } else {
                Ok(())
            }
        };

        check_len("LpProblem::obj", n, self.obj.len())?;
        check_len("LpProblem::lower", n, self.lower.len())?;
        check_len("LpProblem::upper", n, self.upper.len())?;
        check_len("LpProblem::row_sense", m, self.row_sense.len())?;
        check_len("LpProblem::rhs", m, self.rhs.len())?;
        check_len("LpProblem::range_val", m, self.range_val.len())?;

        if !self.col_names.is_empty() {
            check_len("LpProblem::col_names", n, self.col_names.len())?;
        }
        if !self.row_names.is_empty() {
            check_len("LpProblem::row_names", m, self.row_names.len())?;
        }
        if !self.obj_offset.is_finite() {
            return Err(CoreError::InvalidMatrix {
                reason: "obj_offset must be finite",
            });
        }
        for j in 0..n {
            if !self.obj[j].is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "objective coefficient must be finite",
                });
            }
            let l = self.lower[j];
            let u = self.upper[j];
            if l.is_nan() || u.is_nan() {
                return Err(CoreError::InvalidBounds {
                    col: j,
                    lower: l.to_string(),
                    upper: u.to_string(),
                });
            }
        }
        for i in 0..m {
            if !self.rhs[i].is_finite() || !self.range_val[i].is_finite() {
                return Err(CoreError::InvalidMatrix {
                    reason: "rhs and range_val must be finite",
                });
            }
        }
        if let Some(ref csr) = self.csr {
            csr.validate()?;
            if csr.n_rows != m || csr.n_cols != n || csr.nnz() != self.csc.nnz() {
                return Err(CoreError::InvalidMatrix {
                    reason: "cached CSR dimensions/nnz disagree with CSC",
                });
            }
        }
        Ok(())
    }

    /// Validates all vector lengths, bounds (`lower <= upper`, no NaNs), and matrix structure.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.validate_structure()?;
        for j in 0..self.n_cols() {
            let l = self.lower[j];
            let u = self.upper[j];
            if l > u {
                return Err(CoreError::InvalidBounds {
                    col: j,
                    lower: l.to_string(),
                    upper: u.to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Canonical Mixed-Integer Linear Programming (MILP) problem representation.
#[derive(Debug, Clone)]
pub struct MipProblem {
    pub lp: LpProblem,
    pub var_types: Vec<VarType>,
}

impl MipProblem {
    /// Constructs a `MipProblem` from an `LpProblem` and per-column `var_types`.
    pub fn new(lp: LpProblem, var_types: Vec<VarType>) -> Result<Self, CoreError> {
        let mip = Self { lp, var_types };
        mip.validate()?;
        Ok(mip)
    }

    /// Constructs a `MipProblem` validating structure and finiteness while permitting crossed
    /// variable bounds (`lower[j] > upper[j]`) so solvers can return `MipStatus::Infeasible`.
    pub fn new_allow_crossed_bounds(
        lp: LpProblem,
        var_types: Vec<VarType>,
    ) -> Result<Self, CoreError> {
        let mip = Self { lp, var_types };
        mip.validate_structure()?;
        Ok(mip)
    }

    /// Wraps an `LpProblem` as a pure-continuous `MipProblem`.
    pub fn from_lp(lp: LpProblem) -> Self {
        let n = lp.n_cols();
        Self {
            lp,
            var_types: vec![VarType::Continuous; n],
        }
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.lp.n_rows()
    }

    #[inline]
    pub fn n_cols(&self) -> usize {
        self.lp.n_cols()
    }

    #[inline]
    pub fn nnz(&self) -> usize {
        self.lp.nnz()
    }

    /// Number of variables with `VarType::Integer` or `VarType::Binary`.
    pub fn n_integers(&self) -> usize {
        self.var_types.iter().filter(|&&t| t.is_integral()).count()
    }

    /// Number of variables explicitly typed as `VarType::Binary`.
    pub fn n_binaries(&self) -> usize {
        self.var_types
            .iter()
            .filter(|&&t| t == VarType::Binary)
            .count()
    }

    /// Returns true if every variable is `VarType::Continuous`.
    pub fn is_pure_lp(&self) -> bool {
        self.var_types
            .iter()
            .all(|&t| t == VarType::Continuous)
    }

    /// Borrows the underlying LP relaxation.
    #[inline]
    pub fn as_lp(&self) -> &LpProblem {
        &self.lp
    }

    /// Mutably borrows the underlying LP relaxation.
    #[inline]
    pub fn as_lp_mut(&mut self) -> &mut LpProblem {
        &mut self.lp
    }

    /// Clones the LP relaxation.
    pub fn lp_relaxation(&self) -> LpProblem {
        self.lp.clone()
    }

    /// Validates both the underlying `LpProblem` structure and `var_types` length,
    /// allowing crossed variable bounds (`lower[j] > upper[j]`).
    pub fn validate_structure(&self) -> Result<(), CoreError> {
        self.lp.validate_structure()?;
        if self.var_types.len() != self.lp.n_cols() {
            return Err(CoreError::DimensionMismatch {
                context: "MipProblem::var_types",
                expected: self.lp.n_cols(),
                actual: self.var_types.len(),
            });
        }
        Ok(())
    }

    /// Returns `true` if any column has an empty feasible domain:
    /// - crossed bounds (`lower[j] > upper[j]`),
    /// - impossible infinite bounds (`lower[j] == +inf` or `upper[j] == -inf`),
    /// - binary bounds outside `[0, 1]`, or
    /// - an integer/binary variable whose tightened integer domain `[ceil(lb), floor(ub)]` is empty.
    pub fn has_infeasible_bounds(&self, tol: &Tolerances) -> bool {
        let int_tol = tol.int.min(tol.feas);
        for j in 0..self.n_cols() {
            let lb = self.lp.lower[j];
            let ub = self.lp.upper[j];
            if lb > ub || lb == f64::INFINITY || ub == f64::NEG_INFINITY {
                return true;
            }
            if self.var_types[j].is_integral() {
                let mut eff_lb = lb;
                let mut eff_ub = ub;
                if self.var_types[j] == VarType::Binary {
                    eff_lb = eff_lb.max(0.0);
                    eff_ub = eff_ub.min(1.0);
                }
                if eff_lb > eff_ub {
                    return true;
                }
                let lo_int = if eff_lb.is_finite() {
                    (eff_lb - int_tol).ceil()
                } else {
                    eff_lb
                };
                let hi_int = if eff_ub.is_finite() {
                    (eff_ub + int_tol).floor()
                } else {
                    eff_ub
                };
                if lo_int > hi_int {
                    return true;
                }
            }
        }
        false
    }

    /// Validates both the underlying `LpProblem` and `var_types` length.
    pub fn validate(&self) -> Result<(), CoreError> {
        self.lp.validate()?;
        if self.var_types.len() != self.lp.n_cols() {
            return Err(CoreError::DimensionMismatch {
                context: "MipProblem::var_types",
                expected: self.lp.n_cols(),
                actual: self.var_types.len(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::Triplet;

    #[test]
    fn mps_range_sign_rules() {
        // G row with r = -5 -> [10, 15]
        let (s, b, r) = RowSense::from_mps_range(RowSense::Ge, 10.0, -5.0);
        assert_eq!(s, RowSense::Range);
        assert_eq!(s.bounds(b, r), (10.0, 15.0));

        // L row with r = 4 -> [6, 10]
        let (s, b, r) = RowSense::from_mps_range(RowSense::Le, 10.0, 4.0);
        assert_eq!(s, RowSense::Range);
        assert_eq!(s.bounds(b, r), (6.0, 10.0));

        // E row with r = 3 -> [10, 13]
        let (s, b, r) = RowSense::from_mps_range(RowSense::Eq, 10.0, 3.0);
        assert_eq!(s.bounds(b, r), (10.0, 13.0));

        // E row with r = -3 -> [7, 10]
        let (s, b, r) = RowSense::from_mps_range(RowSense::Eq, 10.0, -3.0);
        assert_eq!(s.bounds(b, r), (7.0, 10.0));

        // Negative range_val directly on RowSense::Range
        assert_eq!(RowSense::Range.bounds(10.0, -3.0), (7.0, 10.0));
    }

    #[test]
    fn mip_problem_validation_and_eval() {
        let csc = CscMatrix::from_triplets(
            2,
            2,
            &[
                Triplet::new(0, 0, 2.0),
                Triplet::new(0, 1, 1.0),
                Triplet::new(1, 0, 1.0),
                Triplet::new(1, 1, 3.0),
            ],
        )
        .unwrap();
        let mut lp = LpProblem {
            name: "tiny".to_string(),
            sense: Sense::Min,
            obj_offset: 1.5,
            obj: vec![3.0, 4.0],
            lower: vec![0.0, 0.0],
            upper: vec![1.0, f64::INFINITY],
            row_sense: vec![RowSense::Le, RowSense::Ge],
            rhs: vec![5.0, 2.0],
            range_val: vec![0.0, 0.0],
            csc,
            csr: None,
            col_names: vec!["x0".into(), "x1".into()],
            row_names: vec!["r0".into(), "r1".into()],
        };
        assert_eq!(lp.ensure_csr().nnz(), 4);
        assert_eq!(lp.eval_obj(&[1.0, 2.0]), 12.5);
        assert_eq!(lp.eval_row_activities(&[1.0, 2.0]), vec![4.0, 7.0]);

        let mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Continuous]).unwrap();
        assert_eq!(mip.n_integers(), 1);
        assert_eq!(mip.n_binaries(), 1);
        assert!(!mip.is_pure_lp());
    }

    #[test]
    fn infeasible_bounds_detection_crossed_and_empty_integer_domain() {
        let tol = Tolerances::default();
        let make = |lb: f64, ub: f64, vt: VarType| {
            let lp = LpProblem {
                name: "b".to_string(),
                sense: Sense::Min,
                obj_offset: 0.0,
                obj: vec![1.0],
                lower: vec![lb],
                upper: vec![ub],
                row_sense: vec![],
                rhs: vec![],
                range_val: vec![],
                csc: CscMatrix::zeros(0, 1),
                csr: None,
                col_names: vec!["x".into()],
                row_names: vec![],
            };
            MipProblem::new_allow_crossed_bounds(lp, vec![vt]).unwrap()
        };

        // Crossed continuous bounds (lb > ub) pass structure validation and flag infeasible.
        let crossed_cont = make(3.0, 2.0, VarType::Continuous);
        assert!(crossed_cont.has_infeasible_bounds(&tol));
        assert!(crossed_cont.validate().is_err());

        // Crossed integer bounds.
        let crossed_int = make(5.0, 4.0, VarType::Integer);
        assert!(crossed_int.has_infeasible_bounds(&tol));

        // Empty integer domain [2.2, 2.8] and fixed non-integer [2.5, 2.5].
        let empty_int = make(2.2, 2.8, VarType::Integer);
        assert!(empty_int.has_infeasible_bounds(&tol));
        let fixed_frac = make(2.5, 2.5, VarType::Integer);
        assert!(fixed_frac.has_infeasible_bounds(&tol));

        // Empty binary domain ([2.0, 3.0] or [0.2, 0.8]).
        assert!(make(2.0, 3.0, VarType::Binary).has_infeasible_bounds(&tol));
        assert!(make(0.2, 0.8, VarType::Binary).has_infeasible_bounds(&tol));

        // Feasible fractional integer bounds [0.5, 3.7] -> {1, 2, 3}.
        assert!(!make(0.5, 3.7, VarType::Integer).has_infeasible_bounds(&tol));
        // Feasible continuous bounds.
        assert!(!make(2.2, 2.8, VarType::Continuous).has_infeasible_bounds(&tol));
    }
}
