//! Generalized bound literals and incremental propagation trail with fast `O(changes)` backtracking.
//!
//! # Semantics of [`BoundLit`]
//!
//! On the **propagation trail**, every [`TrailEntry`] represents a closed variable domain tightening:
//! - `is_lower == true`:  `x[var] >= bound`
//! - `is_lower == false`: `x[var] <= bound`
//!
//! Inside a **conflict clause** (a disjunction of negated trail bounds):
//! - For **integral** variables (`VarType::Binary` or `VarType::Integer`), negation is exact and closed:
//!   - `NOT(x >= b)` is `x <= b - 1` (`is_lower: false, bound: b - 1.0`)
//!   - `NOT(x <= b)` is `x >= b + 1` (`is_lower: true,  bound: b + 1.0`)
//! - For **continuous** variables (`VarType::Continuous`), negation of a closed bound is strict:
//!   - `NOT(x >= b)` is `x < b`, stored as `BoundLit { var, is_lower: false, bound: b }`
//!   - `NOT(x <= b)` is `x > b`, stored as `BoundLit { var, is_lower: true,  bound: b }`
//!   Clause evaluation respects this strictness: `x < b` is falsified iff `l[x] >= b`,
//!   satisfied iff `u[x] < b`, and when unit-propagated tightens `u[x] <= b`.

use nm_core::VarType;

/// Sentinel indicating no prior trail entry exists for a `(var, is_lower)` chain.
pub const NO_TRAIL: u32 = u32::MAX;

/// Generalized variable bound literal.
///
/// Represents `x[var] >= bound` when `is_lower` is `true`, and `x[var] <= bound`
/// (or strict `x[var] < bound` for a continuous variable inside a learned clause)
/// when `is_lower` is `false`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundLit {
    pub var: u32,
    pub is_lower: bool,
    pub bound: f64,
}

impl BoundLit {
    /// Constructs a general bound literal.
    #[inline]
    pub const fn new(var: u32, is_lower: bool, bound: f64) -> Self {
        Self {
            var,
            is_lower,
            bound,
        }
    }

    /// Lower-bound literal `x[var] >= bound`.
    #[inline]
    pub const fn lower(var: u32, bound: f64) -> Self {
        Self {
            var,
            is_lower: true,
            bound,
        }
    }

    /// Upper-bound literal `x[var] <= bound`.
    #[inline]
    pub const fn upper(var: u32, bound: f64) -> Self {
        Self {
            var,
            is_lower: false,
            bound,
        }
    }

    /// Fast binary specialization: `x[var] <= 0` (i.e. `x[var] == 0`).
    #[inline]
    pub const fn bin_zero(var: u32) -> Self {
        Self {
            var,
            is_lower: false,
            bound: 0.0,
        }
    }

    /// Fast binary specialization: `x[var] >= 1` (i.e. `x[var] == 1`).
    #[inline]
    pub const fn bin_one(var: u32) -> Self {
        Self {
            var,
            is_lower: true,
            bound: 1.0,
        }
    }

    /// Returns true if this literal is a canonical binary literal (`x <= 0` or `x >= 1`)
    /// on a `VarType::Binary` variable.
    #[inline]
    pub fn is_binary_lit(self, var_type: VarType) -> bool {
        var_type == VarType::Binary
            && ((self.is_lower && self.bound == 1.0) || (!self.is_lower && self.bound == 0.0))
    }

    /// Encodes a canonical binary literal as `2 * var + (is_lower as u32)` where
    /// complement is `code ^ 1`. Returns `None` if not a canonical binary literal.
    #[inline]
    pub fn to_binary_code(self, var_type: VarType) -> Option<u32> {
        if self.is_binary_lit(var_type) {
            Some((self.var << 1) | u32::from(self.is_lower))
        } else {
            None
        }
    }

    /// Decodes a binary literal code (`2 * var + polarity`) back into a [`BoundLit`].
    #[inline]
    pub const fn from_binary_code(code: u32) -> Self {
        let var = code >> 1;
        if (code & 1) != 0 {
            Self::bin_one(var)
        } else {
            Self::bin_zero(var)
        }
    }

    /// Negates a closed trail bound `B` into a conflict clause literal `NOT(B)`,
    /// and inversely maps a conflict clause literal `L` to the closed bound `B`
    /// that falsifies `L`.
    ///
    /// This mapping is an exact involution for both integral and continuous variables:
    /// - Integral: `NOT(x >= b) = (x <= b - 1)`, `NOT(x <= b) = (x >= b + 1)`
    /// - Continuous: `NOT(x >= b) = (x < b)` stored as `(false, b)`,
    ///   `NOT(x <= b) = (x > b)` stored as `(true, b)`.
    #[inline]
    pub fn negate(self, var_type: VarType) -> Self {
        if var_type.is_integral() {
            if self.is_lower {
                Self {
                    var: self.var,
                    is_lower: false,
                    bound: self.bound - 1.0,
                }
            } else {
                Self {
                    var: self.var,
                    is_lower: true,
                    bound: self.bound + 1.0,
                }
            }
        } else {
            Self {
                var: self.var,
                is_lower: !self.is_lower,
                bound: self.bound,
            }
        }
    }

    /// Evaluates whether a **clause literal** `self` is **falsified** by the current
    /// variable domain `[lo, hi]`.
    #[inline]
    pub fn is_falsified_in_clause(
        self,
        lo: f64,
        hi: f64,
        var_type: VarType,
        int_tol: f64,
    ) -> bool {
        if var_type.is_integral() {
            if self.is_lower {
                // Clause lit is x >= b; falsified iff x <= b - 1.
                hi <= self.bound - 1.0 + int_tol
            } else {
                // Clause lit is x <= b; falsified iff x >= b + 1.
                lo >= self.bound + 1.0 - int_tol
            }
        } else if self.is_lower {
            // Clause lit is strict x > b (NOT(x <= b)); falsified iff hi <= b.
            hi <= self.bound
        } else {
            // Clause lit is strict x < b (NOT(x >= b)); falsified iff lo >= b.
            lo >= self.bound
        }
    }

    /// Evaluates whether a **clause literal** `self` is **satisfied** by every point
    /// in the current variable domain `[lo, hi]`.
    #[inline]
    pub fn is_satisfied_in_clause(
        self,
        lo: f64,
        hi: f64,
        var_type: VarType,
        int_tol: f64,
    ) -> bool {
        if var_type.is_integral() {
            if self.is_lower {
                lo >= self.bound - int_tol
            } else {
                hi <= self.bound + int_tol
            }
        } else if self.is_lower {
            // Clause lit is strict x > b; satisfied by entire domain iff lo > b.
            lo > self.bound
        } else {
            // Clause lit is strict x < b; satisfied by entire domain iff hi < b.
            hi < self.bound
        }
    }

    /// Evaluates whether a concrete primal point `x_val` satisfies this **clause literal**.
    ///
    /// Used for soundness verification against feasible MILP solutions.
    /// For continuous variables, the closed relaxation `x >= b - feas_tol` / `x <= b + feas_tol`
    /// is checked (any solution satisfying the strict literal satisfies the closed form).
    #[inline]
    pub fn is_satisfied_by_point(self, x_val: f64, var_type: VarType, tol: f64) -> bool {
        if var_type.is_integral() {
            if self.is_lower {
                x_val >= self.bound - tol
            } else {
                x_val <= self.bound + tol
            }
        } else if self.is_lower {
            x_val >= self.bound - tol
        } else {
            x_val <= self.bound + tol
        }
    }

    /// Evaluates whether a closed **trail bound** `self` holds for all points in `[lo, hi]`.
    #[inline]
    pub fn is_implied_by_domain(self, lo: f64, hi: f64, var_type: VarType, int_tol: f64) -> bool {
        if var_type.is_integral() {
            if self.is_lower {
                lo >= self.bound - int_tol
            } else {
                hi <= self.bound + int_tol
            }
        } else if self.is_lower {
            lo >= self.bound
        } else {
            hi <= self.bound
        }
    }
}

/// Soundly rounds a deduced lower bound `val` for an integral variable.
///
/// If `val` is within `int_tol` of an integer `k`, returns `k` so numerical noise
/// like `k + 1e-12` never over-tightens to `k + 1`. Otherwise returns `val.ceil()`.
#[inline]
pub fn round_integral_lower(val: f64, int_tol: f64) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let r = val.round();
    if (val - r).abs() <= int_tol {
        r
    } else {
        val.ceil()
    }
}

/// Soundly rounds a deduced upper bound `val` for an integral variable.
///
/// If `val` is within `int_tol` of an integer `k`, returns `k` so numerical noise
/// like `k - 1e-12` never over-tightens to `k - 1`. Otherwise returns `val.floor()`.
#[inline]
pub fn round_integral_upper(val: f64, int_tol: f64) -> f64 {
    if !val.is_finite() {
        return val;
    }
    let r = val.round();
    if (val - r).abs() <= int_tol {
        r
    } else {
        val.floor()
    }
}

/// Justification for a bound tightening recorded on the propagation trail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reason {
    /// Branching decision (root of a decision level).
    Decision,
    /// Deduced by domain propagation on linear constraint row `row_idx`.
    RowPropagation(u32),
    /// Deduced by unit propagation on learned conflict clause `clause_id`.
    ClausePropagation(u32),
    /// Deduced by binary clique propagation on clique `clique_id`.
    CliquePropagation(u32),
}

/// A single domain bound change recorded on the incremental propagation trail.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailEntry {
    pub var: u32,
    pub is_lower: bool,
    pub new_bound: f64,
    pub prev_bound: f64,
    pub prev_trail_idx: u32,
    pub level: u32,
    pub reason: Reason,
}

impl TrailEntry {
    /// Returns the closed bound literal applied by this entry.
    #[inline]
    pub const fn lit(&self) -> BoundLit {
        BoundLit {
            var: self.var,
            is_lower: self.is_lower,
            bound: self.new_bound,
        }
    }
}

/// Result of attempting to tighten a variable bound on [`Trail`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TightenStatus {
    /// Bound was already at least as tight as requested; trail unchanged.
    NoChange,
    /// Bound was tightened and pushed onto the trail at `trail_idx`.
    Tightened { trail_idx: u32 },
    /// The requested bound contradicts the opposite current bound (`l > u`).
    /// The contradicting bound is NOT pushed onto the trail, keeping domains consistent.
    Conflict {
        var: u32,
        attempted: BoundLit,
        reason: Reason,
    },
}

/// Incremental domain propagation trail with `O(changes)` backtracking and per-variable
/// linked history chains for exact temporal bound queries during 1-UIP conflict analysis.
#[derive(Debug, Clone)]
pub struct Trail {
    /// Variable integrality types.
    var_types: Vec<VarType>,
    /// Global (level 0, root) lower bounds.
    global_lower: Vec<f64>,
    /// Global (level 0, root) upper bounds.
    global_upper: Vec<f64>,
    /// Current node lower bounds.
    lower: Vec<f64>,
    /// Current node upper bounds.
    upper: Vec<f64>,
    /// Index of the most recent trail entry modifying `lower[var]`, or [`NO_TRAIL`].
    head_lower: Vec<u32>,
    /// Index of the most recent trail entry modifying `upper[var]`, or [`NO_TRAIL`].
    head_upper: Vec<u32>,
    /// Chronological stack of bound changes.
    entries: Vec<TrailEntry>,
    /// `level_lim[d]` is the trail length right before decision level `d + 1` began.
    /// Thus `decision_level() == level_lim.len() as u32`.
    level_lim: Vec<usize>,
    /// Index of the next trail entry to be consumed by propagators.
    prop_head: usize,
    /// Feasibility tolerance for detecting continuous domain wipeout `l > u + feas_tol`.
    feas_tol: f64,
    /// Integrality tolerance for rounding integer bounds.
    int_tol: f64,
    /// Minimum bound improvement required to record a continuous tightening.
    bound_change_tol: f64,
}

impl Trail {
    /// Initializes a trail at decision level 0 from global bounds and variable types.
    ///
    /// Integral bounds are canonically tightened (`ceil` on lower, `floor` on upper)
    /// while respecting `int_tol`.
    pub fn new(
        global_lower: Vec<f64>,
        global_upper: Vec<f64>,
        var_types: Vec<VarType>,
        feas_tol: f64,
        int_tol: f64,
    ) -> Self {
        let n = var_types.len();
        assert_eq!(global_lower.len(), n, "global_lower length mismatch");
        assert_eq!(global_upper.len(), n, "global_upper length mismatch");

        let mut gl = global_lower;
        let mut gu = global_upper;
        for j in 0..n {
            if var_types[j].is_integral() {
                gl[j] = round_integral_lower(gl[j], int_tol);
                gu[j] = round_integral_upper(gu[j], int_tol);
            }
            if var_types[j] == VarType::Binary {
                gl[j] = gl[j].max(0.0);
                gu[j] = gu[j].min(1.0);
            }
        }
        let lower = gl.clone();
        let upper = gu.clone();
        Self {
            var_types,
            global_lower: gl,
            global_upper: gu,
            lower,
            upper,
            head_lower: vec![NO_TRAIL; n],
            head_upper: vec![NO_TRAIL; n],
            entries: Vec::with_capacity(n.min(256)),
            level_lim: Vec::with_capacity(64),
            prop_head: 0,
            feas_tol,
            int_tol,
            bound_change_tol: feas_tol.min(1e-7),
        }
    }

    /// Number of variables tracked by the trail.
    #[inline]
    pub fn n_vars(&self) -> usize {
        self.var_types.len()
    }

    /// Current decision level (`0` at root).
    #[inline]
    pub fn decision_level(&self) -> u32 {
        self.level_lim.len() as u32
    }

    /// Total number of recorded bound changes on the trail.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if no bound changes are on the trail.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns the trail slice.
    #[inline]
    pub fn entries(&self) -> &[TrailEntry] {
        &self.entries
    }

    /// Returns variable types slice.
    #[inline]
    pub fn var_types(&self) -> &[VarType] {
        &self.var_types
    }

    /// Returns current lower bounds slice.
    #[inline]
    pub fn lower(&self) -> &[f64] {
        &self.lower
    }

    /// Returns current upper bounds slice.
    #[inline]
    pub fn upper(&self) -> &[f64] {
        &self.upper
    }

    /// Returns global (root) lower bounds slice.
    #[inline]
    pub fn global_lower(&self) -> &[f64] {
        &self.global_lower
    }

    /// Returns global (root) upper bounds slice.
    #[inline]
    pub fn global_upper(&self) -> &[f64] {
        &self.global_upper
    }

    /// Current feasibility tolerance.
    #[inline]
    pub fn feas_tol(&self) -> f64 {
        self.feas_tol
    }

    /// Current integrality tolerance.
    #[inline]
    pub fn int_tol(&self) -> f64 {
        self.int_tol
    }

    /// Current propagation queue cursor into `entries`.
    #[inline]
    pub fn prop_head(&self) -> usize {
        self.prop_head
    }

    /// Advances `prop_head` by one and returns the next unpropagated entry, if any.
    #[inline]
    pub fn pop_next_unpropagated(&mut self) -> Option<(usize, TrailEntry)> {
        if self.prop_head < self.entries.len() {
            let idx = self.prop_head;
            self.prop_head += 1;
            Some((idx, self.entries[idx]))
        } else {
            None
        }
    }

    /// Resets `prop_head` to `0` (for example after adding new global constraints).
    #[inline]
    pub fn reset_prop_head(&mut self) {
        self.prop_head = 0;
    }

    /// Returns the head trail index for `(var, is_lower)`, or [`NO_TRAIL`].
    #[inline]
    pub fn head_idx(&self, var: usize, is_lower: bool) -> u32 {
        if is_lower {
            self.head_lower[var]
        } else {
            self.head_upper[var]
        }
    }

    /// Returns the starting trail index of decision level `level`.
    #[inline]
    pub fn level_start(&self, level: u32) -> usize {
        if level == 0 {
            0
        } else {
            self.level_lim[(level - 1) as usize]
        }
    }

    /// Starts a new decision level (increments `decision_level()` by 1).
    #[inline]
    pub fn new_decision_level(&mut self) -> u32 {
        self.level_lim.push(self.entries.len());
        self.level_lim.len() as u32
    }

    /// Starts a new decision level and pushes a branching decision literal.
    ///
    /// If the decision immediately contradicts the current domain, the new level
    /// is still opened and [`TightenStatus::Conflict`] is returned so the caller
    /// can inspect or backtrack cleanly.
    pub fn push_decision(&mut self, lit: BoundLit) -> TightenStatus {
        self.new_decision_level();
        self.tighten(lit, Reason::Decision)
    }

    /// Permanently tightens a global (root) bound when at decision level 0,
    /// or records a level-0 tightening on the trail.
    ///
    /// Returns `Err(())` if the global bound tightening causes global infeasibility.
    pub fn tighten_global(&mut self, lit: BoundLit) -> Result<bool, ()> {
        debug_assert_eq!(
            self.decision_level(),
            0,
            "tighten_global must be called at decision level 0"
        );
        let v = lit.var as usize;
        let vt = self.var_types[v];
        let b = if vt.is_integral() {
            if lit.is_lower {
                round_integral_lower(lit.bound, self.int_tol)
            } else {
                round_integral_upper(lit.bound, self.int_tol)
            }
        } else {
            lit.bound
        };
        if lit.is_lower {
            if !b.is_finite() {
                if b.is_nan() || b == f64::NEG_INFINITY {
                    return Ok(false);
                }
                return Err(());
            }
            if self.upper[v].is_finite() && b > self.upper[v] + self.feas_tol {
                return Err(());
            }
            let b = if !vt.is_integral() && self.upper[v].is_finite() && b > self.upper[v] {
                self.upper[v]
            } else {
                b
            };
            if !self.global_lower[v].is_finite()
                || b > self.global_lower[v] + self.bound_change_tol * self.global_lower[v].abs().max(1.0)
            {
                self.global_lower[v] = b;
            }
            if !self.lower[v].is_finite()
                || b > self.lower[v] + self.bound_change_tol * self.lower[v].abs().max(1.0)
            {
                let tidx = self.entries.len() as u32;
                let prev_bound = self.lower[v];
                let prev_trail_idx = self.head_lower[v];
                self.lower[v] = b;
                self.head_lower[v] = tidx;
                self.entries.push(TrailEntry {
                    var: lit.var,
                    is_lower: true,
                    new_bound: b,
                    prev_bound,
                    prev_trail_idx,
                    level: 0,
                    reason: Reason::Decision,
                });
                return Ok(true);
            }
        } else {
            if !b.is_finite() {
                if b.is_nan() || b == f64::INFINITY {
                    return Ok(false);
                }
                return Err(());
            }
            if self.lower[v].is_finite() && b < self.lower[v] - self.feas_tol {
                return Err(());
            }
            let b = if !vt.is_integral() && self.lower[v].is_finite() && b < self.lower[v] {
                self.lower[v]
            } else {
                b
            };
            if !self.global_upper[v].is_finite()
                || b < self.global_upper[v] - self.bound_change_tol * self.global_upper[v].abs().max(1.0)
            {
                self.global_upper[v] = b;
            }
            if !self.upper[v].is_finite()
                || b < self.upper[v] - self.bound_change_tol * self.upper[v].abs().max(1.0)
            {
                let tidx = self.entries.len() as u32;
                let prev_bound = self.upper[v];
                let prev_trail_idx = self.head_upper[v];
                self.upper[v] = b;
                self.head_upper[v] = tidx;
                self.entries.push(TrailEntry {
                    var: lit.var,
                    is_lower: false,
                    new_bound: b,
                    prev_bound,
                    prev_trail_idx,
                    level: 0,
                    reason: Reason::Decision,
                });
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Attempts to tighten variable `lit.var`'s domain at the current decision level.
    ///
    /// Integral bounds are canonically rounded safely via [`round_integral_lower`] /
    /// [`round_integral_upper`]. If the tightening contradicts the opposite bound,
    /// returns [`TightenStatus::Conflict`] without mutating the trail.
    pub fn tighten(&mut self, lit: BoundLit, reason: Reason) -> TightenStatus {
        let v = lit.var as usize;
        let vt = self.var_types[v];
        let b = if vt.is_integral() {
            if lit.is_lower {
                round_integral_lower(lit.bound, self.int_tol)
            } else {
                round_integral_upper(lit.bound, self.int_tol)
            }
        } else {
            lit.bound
        };
        let norm_lit = BoundLit {
            var: lit.var,
            is_lower: lit.is_lower,
            bound: b,
        };

        if lit.is_lower {
            if !b.is_finite() {
                if b.is_nan() || b == f64::NEG_INFINITY {
                    return TightenStatus::NoChange;
                }
                return TightenStatus::Conflict {
                    var: lit.var,
                    attempted: norm_lit,
                    reason,
                };
            }
            let cur_l = self.lower[v];
            let cur_u = self.upper[v];
            let conflict_tol = if vt.is_integral() { 0.5 } else { self.feas_tol };
            if cur_u.is_finite() && b > cur_u + conflict_tol {
                return TightenStatus::Conflict {
                    var: lit.var,
                    attempted: norm_lit,
                    reason,
                };
            }
            // Guarantee `[lower, upper]` never inverts on continuous tolerance-band tightenings.
            let b = if !vt.is_integral() && cur_u.is_finite() && b > cur_u {
                cur_u
            } else {
                b
            };
            if cur_l.is_finite() {
                let min_improve = if vt.is_integral() {
                    0.5
                } else {
                    self.bound_change_tol * cur_l.abs().max(1.0)
                };
                if b <= cur_l + min_improve {
                    return TightenStatus::NoChange;
                }
            }
            let tidx = self.entries.len() as u32;
            let prev_trail_idx = self.head_lower[v];
            let level = self.decision_level();
            self.lower[v] = b;
            self.head_lower[v] = tidx;
            self.entries.push(TrailEntry {
                var: lit.var,
                is_lower: true,
                new_bound: b,
                prev_bound: cur_l,
                prev_trail_idx,
                level,
                reason,
            });
            if level == 0 && b > self.global_lower[v] {
                self.global_lower[v] = b;
            }
            TightenStatus::Tightened { trail_idx: tidx }
        } else {
            if !b.is_finite() {
                if b.is_nan() || b == f64::INFINITY {
                    return TightenStatus::NoChange;
                }
                return TightenStatus::Conflict {
                    var: lit.var,
                    attempted: norm_lit,
                    reason,
                };
            }
            let cur_l = self.lower[v];
            let cur_u = self.upper[v];
            let conflict_tol = if vt.is_integral() { 0.5 } else { self.feas_tol };
            if cur_l.is_finite() && b < cur_l - conflict_tol {
                return TightenStatus::Conflict {
                    var: lit.var,
                    attempted: norm_lit,
                    reason,
                };
            }
            // Guarantee `[lower, upper]` never inverts on continuous tolerance-band tightenings.
            let b = if !vt.is_integral() && cur_l.is_finite() && b < cur_l {
                cur_l
            } else {
                b
            };
            if cur_u.is_finite() {
                let min_improve = if vt.is_integral() {
                    0.5
                } else {
                    self.bound_change_tol * cur_u.abs().max(1.0)
                };
                if b >= cur_u - min_improve {
                    return TightenStatus::NoChange;
                }
            }
            let tidx = self.entries.len() as u32;
            let prev_trail_idx = self.head_upper[v];
            let level = self.decision_level();
            self.upper[v] = b;
            self.head_upper[v] = tidx;
            self.entries.push(TrailEntry {
                var: lit.var,
                is_lower: false,
                new_bound: b,
                prev_bound: cur_u,
                prev_trail_idx,
                level,
                reason,
            });
            if level == 0 && b < self.global_upper[v] {
                self.global_upper[v] = b;
            }
            TightenStatus::Tightened { trail_idx: tidx }
        }
    }

    /// Backtracks to `target_level` in `O(changes undone)` time, restoring every
    /// modified bound and per-variable head pointer bit-exactly.
    pub fn backtrack(&mut self, target_level: u32) {
        let cur_level = self.decision_level();
        if target_level >= cur_level {
            return;
        }
        let target_len = self.level_lim[target_level as usize];
        while self.entries.len() > target_len {
            let e = self.entries.pop().expect("entries.len() > target_len");
            let v = e.var as usize;
            if e.is_lower {
                self.lower[v] = e.prev_bound;
                self.head_lower[v] = e.prev_trail_idx;
            } else {
                self.upper[v] = e.prev_bound;
                self.head_upper[v] = e.prev_trail_idx;
            }
        }
        self.level_lim.truncate(target_level as usize);
        self.prop_head = self.entries.len();
    }

    /// Finds the **earliest** trail entry with index `< limit_idx` for `(var, is_lower)`
    /// whose bound is at least as tight as `req_bound`.
    ///
    /// Returns:
    /// - `None` if the global (level 0) bound ALREADY implies `req_bound` (no local trail entry needed).
    /// - `Some(tidx)` for the earliest trail entry `tidx < limit_idx` implying `req_bound`.
    ///
    /// Note: requires `head_lower`/`head_upper` to reflect the state at `limit_idx`
    /// (all entries `>= limit_idx` temporarily undone).
    pub fn earliest_trail_entry_implying(
        &self,
        var: usize,
        is_lower: bool,
        req_bound: f64,
    ) -> Option<u32> {
        let vt = self.var_types[var];
        let tol = if vt.is_integral() { self.int_tol } else { 0.0 };

        // Check global bound first: if globally implied, no local literal is needed.
        if is_lower {
            if self.global_lower[var] >= req_bound - tol {
                return None;
            }
        } else if self.global_upper[var] <= req_bound + tol {
            return None;
        }

        // Walk backward along the per-variable trail chain to find the earliest entry
        // that still implies `req_bound`.
        let mut idx = self.head_idx(var, is_lower);
        let mut earliest: Option<u32> = None;
        while idx != NO_TRAIL {
            let e = &self.entries[idx as usize];
            let implies = if is_lower {
                e.new_bound >= req_bound - tol
            } else {
                e.new_bound <= req_bound + tol
            };
            if implies {
                if e.level == 0 {
                    // Level-0 trail entry is globally valid; no branching decision needed.
                    return None;
                }
                earliest = Some(idx);
                idx = e.prev_trail_idx;
            } else {
                // Earlier entries on the chain are strictly weaker, so stop.
                break;
            }
        }
        earliest
    }

    /// Temporarily undoes `entries[idx]` in `lower`/`upper` and `head_lower`/`head_upper`
    /// without removing it from `entries`. Used by conflict analysis during backward
    /// temporal replay, and always paired with [`Self::redo_entry`] before returning.
    #[inline]
    pub(crate) fn undo_entry_temporarily(&mut self, idx: usize) {
        let e = self.entries[idx];
        let v = e.var as usize;
        if e.is_lower {
            debug_assert_eq!(self.head_lower[v], idx as u32);
            self.lower[v] = e.prev_bound;
            self.head_lower[v] = e.prev_trail_idx;
        } else {
            debug_assert_eq!(self.head_upper[v], idx as u32);
            self.upper[v] = e.prev_bound;
            self.head_upper[v] = e.prev_trail_idx;
        }
    }

    /// Re-applies `entries[idx]` after a temporary backward replay during conflict analysis.
    #[inline]
    pub(crate) fn redo_entry_temporarily(&mut self, idx: usize) {
        let e = self.entries[idx];
        let v = e.var as usize;
        if e.is_lower {
            debug_assert_eq!(self.head_lower[v], e.prev_trail_idx);
            self.lower[v] = e.new_bound;
            self.head_lower[v] = idx as u32;
        } else {
            debug_assert_eq!(self.head_upper[v], e.prev_trail_idx);
            self.upper[v] = e.new_bound;
            self.head_upper[v] = idx as u32;
        }
    }
}
