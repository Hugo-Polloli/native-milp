/// Default primal feasibility tolerance for linear constraints and variable bounds.
pub const FEAS_TOL: f64 = 1e-7;

/// Default integrality tolerance for integer and binary variables.
pub const INT_TOL: f64 = 1e-6;

/// Default dual feasibility / optimality tolerance for reduced costs.
pub const OPT_TOL: f64 = 1e-7;

/// Default minimum pivot magnitude tolerance for LU and simplex ratio tests.
pub const PIVOT_TOL: f64 = 1e-9;

/// Default drop threshold for tiny numerical zeros in sparse vectors and matrices.
pub const ZERO_TOL: f64 = 1e-12;

/// Default relative MIP optimality gap tolerance.
pub const MIP_REL_GAP_TOL: f64 = 1e-4;

/// Default absolute MIP optimality gap tolerance.
pub const MIP_ABS_GAP_TOL: f64 = 1e-6;

/// Configurable numerical tolerances passed across solver pods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerances {
    pub feas: f64,
    pub int: f64,
    pub opt: f64,
    pub pivot: f64,
    pub zero: f64,
    pub mip_rel_gap: f64,
    pub mip_abs_gap: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            feas: FEAS_TOL,
            int: INT_TOL,
            opt: OPT_TOL,
            pivot: PIVOT_TOL,
            zero: ZERO_TOL,
            mip_rel_gap: MIP_REL_GAP_TOL,
            mip_abs_gap: MIP_ABS_GAP_TOL,
        }
    }
}

impl Tolerances {
    /// Returns true if `val` is within `zero` tolerance of 0.0.
    #[inline]
    pub fn is_zero(&self, val: f64) -> bool {
        val.abs() <= self.zero
    }

    /// Returns true if `val` is within `int` tolerance of an integer.
    #[inline]
    pub fn is_integer(&self, val: f64) -> bool {
        val.is_finite() && (val - val.round()).abs() <= self.int
    }

    /// Returns true if `val` satisfies `lower - feas <= val <= upper + feas`.
    #[inline]
    pub fn within_bounds(&self, val: f64, lower: f64, upper: f64) -> bool {
        val >= lower - self.feas && val <= upper + self.feas
    }
}
