//! 1-UIP Conflict Graph Analysis, Row-Activity Minimal Cover Explanations,
//! Dual-Ray / Farkas LP Infeasibility Analysis, VSIDS Activity, and Domain Propagation.
//!
//! Implements Achterberg (2007) MILP conflict analysis with strict floating-point safety:
//! - Exact temporal bound replay along [`Trail`] so 1-UIP resolution is strictly acyclic.
//! - Minimal cover relaxation with partial bound widening and a final exact activity
//!   re-verification barrier so no numerically invalid explanation is ever emitted.
//! - Automatic `+y` / `-y` Farkas ray orientation handling, normalization, and IEEE-754
//!   error-bounded infeasibility verification.

use nm_core::{CscMatrix, CsrMatrix, Cut, MipProblem, VarType, FEAS_TOL, INT_TOL, PIVOT_TOL, ZERO_TOL};

use crate::clauses::{Clause, ClauseId, ClausePropStatus, ClauseStore, CliquePropStatus, CliqueStore};
use crate::trail::{
    round_integral_lower, round_integral_upper, BoundLit, Reason, TightenStatus, Trail, NO_TRAIL,
};

/// Configuration parameters for conflict analysis and domain propagation.
#[derive(Debug, Clone, Copy)]
pub struct ConflictConfig {
    /// Primal feasibility tolerance (default `nm_core::FEAS_TOL = 1e-7`).
    pub feas_tol: f64,
    /// Integrality tolerance (default `nm_core::INT_TOL = 1e-6`).
    pub int_tol: f64,
    /// Minimum nonzero coefficient magnitude for row bound propagation (default `1e-9`).
    pub pivot_tol: f64,
    /// Numerical zero threshold (default `1e-12`).
    pub zero_tol: f64,
    /// Minimum strict violation required to accept a normalized Farkas dual ray (default `1e-6`).
    pub farkas_tol: f64,
    /// Minimum strict violation required to declare a row infeasible (default `1e-6`).
    pub row_inf_tol: f64,
    /// VSIDS variable activity decay factor per conflict (default `0.95`).
    pub vsids_decay: f64,
    /// Maximum number of propagation iterations per node call (guards against slow continuous cycles).
    pub max_prop_rounds: usize,
}

impl Default for ConflictConfig {
    fn default() -> Self {
        Self {
            feas_tol: FEAS_TOL,
            int_tol: INT_TOL,
            pivot_tol: PIVOT_TOL,
            zero_tol: ZERO_TOL,
            farkas_tol: 1e-6,
            row_inf_tol: 1e-6,
            vsids_decay: 0.95,
            max_prop_rounds: 100_000,
        }
    }
}

/// VSIDS (Variable State Independent Decaying Sum) variable conflict activity tracker.
#[derive(Debug, Clone)]
pub struct VsidsActivity {
    pub scores: Vec<f64>,
    pub bump_inc: f64,
    pub decay: f64,
}

impl VsidsActivity {
    /// Creates a zero-initialized VSIDS tracker for `n_vars` variables.
    pub fn new(n_vars: usize, decay: f64) -> Self {
        Self {
            scores: vec![0.0; n_vars],
            bump_inc: 1.0,
            decay: decay.clamp(0.5, 0.9999),
        }
    }

    /// Returns the current conflict activity score of variable `var`.
    #[inline]
    pub fn score(&self, var: usize) -> f64 {
        self.scores[var]
    }

    /// Bumps the activity score of a single variable.
    #[inline]
    pub fn bump(&mut self, var: u32) {
        let v = var as usize;
        self.scores[v] += self.bump_inc;
        if self.scores[v] > 1e100 {
            self.rescale();
        }
    }

    /// Bumps all variables in `vars` and advances the decay schedule by one conflict.
    pub fn bump_and_decay(&mut self, vars: &[u32]) {
        for &v in vars {
            self.bump(v);
        }
        self.decay_step();
    }

    /// Advances the decay increment after a conflict.
    #[inline]
    pub fn decay_step(&mut self) {
        self.bump_inc /= self.decay;
        if self.bump_inc > 1e100 {
            self.rescale();
        }
    }

    fn rescale(&mut self) {
        for s in &mut self.scores {
            *s *= 1e-100;
        }
        self.bump_inc *= 1e-100;
    }
}

/// Cause of a conflict detected during domain propagation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PropagationConflict {
    /// A domain tightening `attempted` (deduced by `reason`) contradicts the opposite bound on `var`.
    DomainWipeout {
        var: u32,
        attempted: BoundLit,
        reason: Reason,
    },
    /// Linear row `row_idx` became infeasible (`min_act > row_rhs` if `is_upper_side`,
    /// else `max_act < row_lhs`).
    RowInfeasible { row_idx: u32, is_upper_side: bool },
    /// Learned clause `clause_id` had all literals falsified.
    ClauseFalsified { clause_id: ClauseId },
    /// Binary clique `clique_id` had two literals simultaneously satisfied.
    CliqueViolated {
        clique_id: u32,
        lit_a: BoundLit,
        lit_b: BoundLit,
    },
}

/// Outcome of 1-UIP conflict analysis or Farkas dual-ray conflict analysis.
#[derive(Debug, Clone, PartialEq)]
pub enum ConflictOutcome {
    /// Empty conflict clause: the problem is globally infeasible at root level 0.
    GlobalInfeasible,
    /// Single-literal globally valid bound tightening (valid at root level 0, `backjump_level = 0`).
    GlobalBound(BoundLit),
    /// Learned conflict clause with 1-UIP asserting literal at `lits[0]` and a literal at
    /// `backjump_level` placed at `lits[1]` (when `lits.len() >= 2`).
    LearnedClause {
        lits: Vec<BoundLit>,
        backjump_level: u32,
        lbd: u32,
        is_global: bool,
    },
    /// Analysis could not verify numerical soundness (e.g. noisy/invalid Farkas ray);
    /// no clause emitted.
    Aborted,
}

/// Complete result returned by [`ConflictAnalyzer`] on a conflict.
#[derive(Debug, Clone, PartialEq)]
pub struct ConflictAnalysisResult {
    pub outcome: ConflictOutcome,
    /// Deduplicated list of variables involved in the conflict graph and learned clause
    /// (intended for VSIDS branching activity bumps).
    pub bumped_vars: Vec<u32>,
    /// Number of backward 1-UIP resolution steps performed.
    pub resolution_steps: u32,
    /// Decision level at which the 1-UIP was located.
    pub active_level: u32,
}

impl ConflictAnalysisResult {
    /// Converts the learned conflict into an exact [`nm_core::Cut`] (`CutKind::Conflict`)
    /// if the outcome is a pure-binary clause or binary global bound tightening.
    pub fn to_cut(&self, var_types: &[VarType]) -> Option<Cut> {
        match &self.outcome {
            ConflictOutcome::GlobalBound(lit) => {
                let c = Clause::new(vec![*lit], 0, true, 2);
                c.to_cut(var_types)
            }
            ConflictOutcome::LearnedClause {
                lits,
                lbd,
                is_global,
                ..
            } => {
                let c = Clause::new(lits.clone(), *lbd, *is_global, 2);
                c.to_cut(var_types)
            }
            ConflictOutcome::GlobalInfeasible | ConflictOutcome::Aborted => None,
        }
    }
}

/// Standalone result of explaining a Farkas dual ray without a propagation trail.
#[derive(Debug, Clone, PartialEq)]
pub enum FarkasExplanation {
    /// Global variable bounds alone prove the aggregated inequality is infeasible.
    GlobalInfeasible,
    /// A single local bound caused infeasibility; its negation is a valid global bound tightening.
    GlobalBound(BoundLit),
    /// Valid disjunction of negated local bounds (globally valid if `is_global`).
    ConflictClause { lits: Vec<BoundLit>, is_global: bool },
    /// Ray failed numerical/sign verification; rejected safely.
    InvalidRay,
}

impl FarkasExplanation {
    /// Converts a pure-binary Farkas conflict explanation into an [`nm_core::Cut`].
    pub fn to_cut(&self, var_types: &[VarType]) -> Option<Cut> {
        match self {
            FarkasExplanation::GlobalBound(lit) => Clause::new(vec![*lit], 0, true, 2).to_cut(var_types),
            FarkasExplanation::ConflictClause { lits, is_global } => {
                Clause::new(lits.clone(), 0, *is_global, 2).to_cut(var_types)
            }
            FarkasExplanation::GlobalInfeasible | FarkasExplanation::InvalidRay => None,
        }
    }
}

/// Active conflict-set slot for a `(var, is_lower)` key during 1-UIP resolution.
#[derive(Debug, Clone, Copy)]
struct ActiveBound {
    active: bool,
    req_bound: f64,
    trail_idx: u32,
    level: u32,
}

impl Default for ActiveBound {
    fn default() -> Self {
        Self {
            active: false,
            req_bound: 0.0,
            trail_idx: NO_TRAIL,
            level: 0,
        }
    }
}

/// Scratch entry for row-activity minimal cover explanation.
#[derive(Debug, Clone, Copy)]
struct CoverTerm {
    var: u32,
    coeff: f64,
    /// Sum of `|y_i * A_{ij}|` for aggregated Farkas rows (`0.0` for single original rows),
    /// used in the final exact-activity error bound when relaxing `b_loc` toward `b_glob`.
    col_abs: f64,
    is_lower: bool,
    b_loc: f64,
    b_glob: f64,
    b_chosen: f64,
    drop_cost: f64,
    in_conflict_set: bool,
    est_level: u32,
}

/// CDCL MILP conflict analyzer implementing 1-UIP propagation conflict analysis and
/// Farkas dual-ray conflict analysis with reusable zero-allocation scratch buffers.
#[derive(Debug, Clone)]
pub struct ConflictAnalyzer {
    n_vars: usize,
    pub config: ConflictConfig,
    /// Indexed by `2 * var + (is_lower as usize)`.
    conflict_set: Vec<ActiveBound>,
    /// Keys currently active in `conflict_set` for O(|S|) clearing and iteration.
    active_keys: Vec<usize>,
    /// Deduplication stamp array for `bumped_vars`.
    bump_marks: Vec<u32>,
    bump_stamp: u32,
    /// Deduplication stamp array for LBD calculation.
    level_marks: Vec<u32>,
    level_stamp: u32,
    /// Reusable scratch buffer for minimal cover explanation.
    cover_terms: Vec<CoverTerm>,
    /// Reusable scratch buffer for droppable candidate indices.
    drop_order: Vec<usize>,
    /// Reusable scratch buffers for compensated Farkas aggregated row `d = A^T y`.
    farkas_d: Vec<f64>,
    farkas_comp: Vec<f64>,
    farkas_col_abs: Vec<f64>,
    farkas_inexact: Vec<bool>,
    farkas_touched: Vec<u32>,
    farkas_marks: Vec<u32>,
    farkas_stamp: u32,
}

impl ConflictAnalyzer {
    /// Creates a new [`ConflictAnalyzer`] for a problem with `n_vars` variables.
    pub fn new(n_vars: usize, config: ConflictConfig) -> Self {
        Self {
            n_vars,
            config,
            conflict_set: vec![ActiveBound::default(); 2 * n_vars],
            active_keys: Vec::with_capacity(64),
            bump_marks: vec![0; n_vars],
            bump_stamp: 1,
            level_marks: Vec::new(),
            level_stamp: 1,
            cover_terms: Vec::with_capacity(128),
            drop_order: Vec::with_capacity(128),
            farkas_d: vec![0.0; n_vars],
            farkas_comp: vec![0.0; n_vars],
            farkas_col_abs: vec![0.0; n_vars],
            farkas_inexact: vec![false; n_vars],
            farkas_touched: Vec::with_capacity(128),
            farkas_marks: vec![0; n_vars],
            farkas_stamp: 1,
        }
    }

    #[inline]
    fn key(var: u32, is_lower: bool) -> usize {
        ((var as usize) << 1) | usize::from(is_lower)
    }

    fn clear_conflict_set(&mut self) {
        for &k in &self.active_keys {
            self.conflict_set[k].active = false;
        }
        self.active_keys.clear();
        if self.bump_stamp == u32::MAX {
            self.bump_marks.fill(0);
            self.bump_stamp = 1;
        } else {
            self.bump_stamp += 1;
        }
    }

    #[inline]
    fn mark_bumped(&mut self, var: u32, bumped: &mut Vec<u32>) {
        let v = var as usize;
        if self.bump_marks[v] != self.bump_stamp {
            self.bump_marks[v] = self.bump_stamp;
            bumped.push(var);
        }
    }

    /// Inserts a required closed bound `(var, is_lower, req_bound)` into the conflict set `S`,
    /// mapping it to the earliest trail entry implying `req_bound`.
    ///
    /// Returns `Ok(())` if inserted (or globally satisfied and skipped), or `Err(())` if
    /// the bound is not implied by the current temporal trail state.
    fn add_required_bound(
        &mut self,
        trail: &Trail,
        var: u32,
        is_lower: bool,
        req_bound: f64,
        bumped: &mut Vec<u32>,
    ) -> Result<(), ()> {
        let v = var as usize;
        let vt = trail.var_types()[v];
        let b = if vt.is_integral() {
            if is_lower {
                round_integral_lower(req_bound, self.config.int_tol)
            } else {
                round_integral_upper(req_bound, self.config.int_tol)
            }
        } else {
            req_bound
        };

        let tol = if vt.is_integral() {
            self.config.int_tol
        } else {
            0.0
        };

        // Check global validity: if already implied at level 0, drop it completely.
        if is_lower {
            if trail.global_lower()[v] >= b - tol {
                return Ok(());
            }
        } else if trail.global_upper()[v] <= b + tol {
            return Ok(());
        }

        // Verify the current temporal trail state actually implies `b`.
        let tidx = match trail.earliest_trail_entry_implying(v, is_lower, b) {
            Some(idx) => idx,
            None => {
                // Re-check if implied by current domain (could be level-0 trail entry).
                let implied_now = if is_lower {
                    trail.lower()[v] >= b - tol
                } else {
                    trail.upper()[v] <= b + tol
                };
                if implied_now {
                    return Ok(());
                }
                return Err(());
            }
        };

        let level = trail.entries()[tidx as usize].level;
        if level == 0 {
            return Ok(());
        }

        self.mark_bumped(var, bumped);

        let k = Self::key(var, is_lower);
        let slot = &mut self.conflict_set[k];
        if !slot.active {
            slot.active = true;
            slot.req_bound = b;
            slot.trail_idx = tidx;
            slot.level = level;
            self.active_keys.push(k);
        } else {
            // Conjunction of two bounds on the same `(var, is_lower)`: keep the TIGHTER one.
            let tighter = if is_lower {
                b > slot.req_bound
            } else {
                b < slot.req_bound
            };
            if tighter {
                slot.req_bound = b;
                slot.trail_idx = tidx;
                slot.level = level;
            }
        }
        Ok(())
    }

    /// Analyzes a propagation conflict (`DomainWipeout`, `RowInfeasible`, `ClauseFalsified`,
    /// or `CliqueViolated`) via backward 1-UIP conflict graph resolution.
    ///
    /// Leaves `trail` completely restored to its entry state so the caller controls backtracking.
    pub fn analyze_propagation_conflict(
        &mut self,
        conflict: PropagationConflict,
        trail: &mut Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
    ) -> ConflictAnalysisResult {
        debug_assert_eq!(trail.n_vars(), self.n_vars);
        self.clear_conflict_set();
        let mut bumped = Vec::with_capacity(16);

        if trail.decision_level() == 0 {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::GlobalInfeasible,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: 0,
            };
        }

        let mut is_global = true;

        // Seed the initial conflict set S from the conflict source.
        let seeded = match conflict {
            PropagationConflict::RowInfeasible {
                row_idx,
                is_upper_side,
            } => self.explain_row_into_conflict_set(
                row_idx as usize,
                is_upper_side,
                None,
                0.0,
                true,
                trail,
                csr,
                row_lhs,
                row_rhs,
                &mut bumped,
            ),
            PropagationConflict::ClauseFalsified { clause_id } => {
                clauses.bump_activity(clause_id);
                let cl = clauses.clause(clause_id);
                if !cl.is_global {
                    is_global = false;
                }
                let lits: Vec<BoundLit> = cl.lits.clone();
                let mut ok = true;
                for lit in lits {
                    let vt = trail.var_types()[lit.var as usize];
                    let falsifying = lit.negate(vt);
                    if self
                        .add_required_bound(
                            trail,
                            falsifying.var,
                            falsifying.is_lower,
                            falsifying.bound,
                            &mut bumped,
                        )
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                }
                if ok { Ok(()) } else { Err(()) }
            }
            PropagationConflict::CliqueViolated {
                clique_id,
                lit_a,
                lit_b,
            } => {
                if !cliques.is_global(clique_id) {
                    is_global = false;
                }
                let r1 = self.add_required_bound(
                    trail,
                    lit_a.var,
                    lit_a.is_lower,
                    lit_a.bound,
                    &mut bumped,
                );
                let r2 = self.add_required_bound(
                    trail,
                    lit_b.var,
                    lit_b.is_lower,
                    lit_b.bound,
                    &mut bumped,
                );
                if r1.is_ok() && r2.is_ok() {
                    Ok(())
                } else {
                    Err(())
                }
            }
            PropagationConflict::DomainWipeout {
                var,
                attempted,
                reason,
            } => self.seed_domain_wipeout(
                var,
                attempted,
                reason,
                trail,
                csr,
                row_lhs,
                row_rhs,
                clauses,
                cliques,
                &mut is_global,
                &mut bumped,
            ),
        };

        if seeded.is_err() {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: trail.decision_level(),
            };
        }

        self.run_1uip_resolution(
            trail,
            csr,
            row_lhs,
            row_rhs,
            clauses,
            cliques,
            is_global,
            bumped,
        )
    }

    /// Analyzes a domain wipeout where `trail.lower()[var] > trail.upper()[var]` is
    /// already present (or detected externally) by combining the current lower and upper
    /// bounds of `var` and running 1-UIP resolution.
    pub fn analyze_existing_domain_wipeout(
        &mut self,
        var: u32,
        trail: &mut Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
    ) -> ConflictAnalysisResult {
        self.clear_conflict_set();
        let mut bumped = Vec::with_capacity(16);
        let v = var as usize;
        let lo = trail.lower()[v];
        let hi = trail.upper()[v];
        let vt = trail.var_types()[v];

        if lo <= hi + if vt.is_integral() { 0.5 } else { self.config.feas_tol } {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: trail.decision_level(),
            };
        }
        if trail.decision_level() == 0 {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::GlobalInfeasible,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: 0,
            };
        }

        // Choose tightest split minimizing decision level.
        let (l_req, u_req) = if vt.is_integral() {
            let l_head = trail.head_idx(v, true);
            let u_head = trail.head_idx(v, false);
            let l_lvl = if l_head == NO_TRAIL {
                0
            } else {
                trail.entries()[l_head as usize].level
            };
            let u_lvl = if u_head == NO_TRAIL {
                0
            } else {
                trail.entries()[u_head as usize].level
            };
            if l_lvl >= u_lvl {
                // Keep u as-is (earlier level) and relax l down to hi + 1.
                (hi + 1.0, hi)
            } else {
                // Keep l as-is (earlier level) and relax u up to lo - 1.
                (lo, lo - 1.0)
            }
        } else {
            (lo, hi)
        };

        if self
            .add_required_bound(trail, var, true, l_req, &mut bumped)
            .is_err()
            || self
                .add_required_bound(trail, var, false, u_req, &mut bumped)
                .is_err()
        {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: trail.decision_level(),
            };
        }

        self.run_1uip_resolution(trail, csr, row_lhs, row_rhs, clauses, cliques, true, bumped)
    }

    #[allow(clippy::too_many_arguments)]
    fn seed_domain_wipeout(
        &mut self,
        var: u32,
        attempted: BoundLit,
        reason: Reason,
        trail: &Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
        is_global: &mut bool,
        bumped: &mut Vec<u32>,
    ) -> Result<(), ()> {
        let v = var as usize;
        let vt = trail.var_types()[v];

        // Opposite existing bound on the trail contradicts `attempted`.
        let (opp_is_lower, opp_bound, req_attempted) = if attempted.is_lower {
            // `attempted` is x >= new_l, contradicting current upper bound x <= cur_u.
            let cur_u = trail.upper()[v];
            if vt.is_integral() {
                // x <= cur_u AND x >= cur_u + 1 => FALSE.
                // Relaxing attempted down to cur_u + 1 (since new_l >= cur_u + 1) yields a stronger explanation.
                (false, cur_u, cur_u + 1.0)
            } else {
                // Continuous: x <= cur_u AND x >= new_l (with new_l > cur_u) => FALSE.
                (false, cur_u, attempted.bound)
            }
        } else {
            // `attempted` is x <= new_u, contradicting current lower bound x >= cur_l.
            let cur_l = trail.lower()[v];
            if vt.is_integral() {
                // x >= cur_l AND x <= cur_l - 1 => FALSE.
                (true, cur_l, cur_l - 1.0)
            } else {
                (true, cur_l, attempted.bound)
            }
        };

        // Add the existing contradicting bound from the trail.
        self.add_required_bound(trail, var, opp_is_lower, opp_bound, bumped)?;

        // Explain why `reason` implied `(var, attempted.is_lower, req_attempted)`.
        self.explain_reason_into_conflict_set(
            var,
            attempted.is_lower,
            req_attempted,
            reason,
            trail,
            csr,
            row_lhs,
            row_rhs,
            clauses,
            cliques,
            is_global,
            bumped,
        )
    }

    /// Core 1-UIP backward resolution loop over the trail.
    #[allow(clippy::too_many_arguments)]
    fn run_1uip_resolution(
        &mut self,
        trail: &mut Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
        mut is_global: bool,
        mut bumped: Vec<u32>,
    ) -> ConflictAnalysisResult {
        let orig_len = trail.len();
        let mut cursor = orig_len;
        let mut resolution_steps = 0u32;
        let mut aborted = false;

        let mut active_level = self.max_level_in_conflict_set();

        while active_level > 0 {
            let count_at_active = self.count_at_level(active_level);
            if count_at_active == 0 {
                active_level = self.max_level_in_conflict_set();
                continue;
            }
            if count_at_active == 1 {
                // Found the 1-UIP at `active_level`!
                break;
            }

            // Pick the active literal at `active_level` with the largest trail_idx.
            let (target_key, target_tidx, target_req) =
                self.largest_tidx_at_level(active_level);
            let target_tidx_usize = target_tidx as usize;

            // Step temporal trail state backward until all entries >= target_tidx are undone.
            debug_assert!(target_tidx_usize < cursor);
            while cursor > target_tidx_usize {
                cursor -= 1;
                trail.undo_entry_temporarily(cursor);
            }

            let entry = trail.entries()[target_tidx_usize];
            if entry.reason == Reason::Decision {
                // Reached a decision with multiple literals at this level (non-standard trail);
                // stop resolving to avoid invalid resolution of a Decision.
                break;
            }

            // Remove `target_key` from the conflict set S.
            self.conflict_set[target_key].active = false;
            if let Some(pos) = self.active_keys.iter().position(|&k| k == target_key) {
                self.active_keys.swap_remove(pos);
            }

            // Resolve `entry` using the bounds strictly BEFORE `target_tidx` (already restored!).
            let res = self.explain_reason_into_conflict_set(
                entry.var,
                entry.is_lower,
                target_req,
                entry.reason,
                trail,
                csr,
                row_lhs,
                row_rhs,
                clauses,
                cliques,
                &mut is_global,
                &mut bumped,
            );
            if res.is_err() {
                aborted = true;
                break;
            }
            resolution_steps += 1;

            // Recompute active level in case relaxation dropped all literals to earlier levels.
            active_level = self.max_level_in_conflict_set();
        }

        // Restore the trail completely before returning!
        while cursor < orig_len {
            trail.redo_entry_temporarily(cursor);
            cursor += 1;
        }

        if aborted {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps,
                active_level,
            };
        }

        self.finalize_conflict_clause(trail, is_global, bumped, resolution_steps, active_level)
    }

    fn finalize_conflict_clause(
        &mut self,
        trail: &Trail,
        is_global: bool,
        bumped: Vec<u32>,
        resolution_steps: u32,
        active_level: u32,
    ) -> ConflictAnalysisResult {
        if self.active_keys.is_empty() {
            return ConflictAnalysisResult {
                outcome: if is_global {
                    ConflictOutcome::GlobalInfeasible
                } else {
                    ConflictOutcome::Aborted
                },
                bumped_vars: bumped,
                resolution_steps,
                active_level: 0,
            };
        }

        // Convert required closed bounds B_i into negated clause literals NOT(B_i).
        // Put the unique literal at `active_level` first (`lits[0]`), and a literal
        // at `backjump_level` second (`lits[1]`) for immediate 2WL watching.
        let mut lits_with_level: Vec<(BoundLit, u32)> = Vec::with_capacity(self.active_keys.len());
        for &k in &self.active_keys {
            let slot = self.conflict_set[k];
            if !slot.active {
                continue;
            }
            let var = (k >> 1) as u32;
            let is_lower = (k & 1) != 0;
            let vt = trail.var_types()[var as usize];
            let closed = BoundLit::new(var, is_lower, slot.req_bound);
            let clause_lit = closed.negate(vt);
            lits_with_level.push((clause_lit, slot.level));
        }

        if lits_with_level.is_empty() {
            return ConflictAnalysisResult {
                outcome: if is_global {
                    ConflictOutcome::GlobalInfeasible
                } else {
                    ConflictOutcome::Aborted
                },
                bumped_vars: bumped,
                resolution_steps,
                active_level: 0,
            };
        }

        if lits_with_level.len() == 1 {
            let (lit, _lvl) = lits_with_level[0];
            // A local-only unit bound cannot validly be asserted at root level 0.
            let outcome = if is_global {
                ConflictOutcome::GlobalBound(lit)
            } else {
                ConflictOutcome::Aborted
            };
            return ConflictAnalysisResult {
                outcome,
                bumped_vars: bumped,
                resolution_steps,
                active_level,
            };
        }

        // Place highest-level literal (1-UIP) at index 0.
        let mut max_idx = 0usize;
        for i in 1..lits_with_level.len() {
            if lits_with_level[i].1 > lits_with_level[max_idx].1 {
                max_idx = i;
            }
        }
        lits_with_level.swap(0, max_idx);

        // Place highest-level remaining literal (backjump level) at index 1.
        let mut second_idx = 1usize;
        for i in 2..lits_with_level.len() {
            if lits_with_level[i].1 > lits_with_level[second_idx].1 {
                second_idx = i;
            }
        }
        lits_with_level.swap(1, second_idx);
        let top_level = lits_with_level[0].1;
        let backjump_level = lits_with_level[1].1;

        // Require a unique 1-UIP literal at `top_level` so `lits[0]` is strictly asserting
        // after backtracking to `backjump_level < top_level`.
        if top_level > 0 && backjump_level >= top_level {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps,
                active_level,
            };
        }

        // Compute LBD (distinct nonzero levels).
        let max_lvl = top_level as usize;
        if self.level_marks.len() <= max_lvl {
            self.level_marks.resize(max_lvl + 1, 0);
        }
        if self.level_stamp == u32::MAX {
            self.level_marks.fill(0);
            self.level_stamp = 1;
        } else {
            self.level_stamp += 1;
        }
        let stamp = self.level_stamp;
        let mut lbd = 0u32;
        for &(_, lvl) in &lits_with_level {
            if lvl > 0 && self.level_marks[lvl as usize] != stamp {
                self.level_marks[lvl as usize] = stamp;
                lbd += 1;
            }
        }

        let mut lits: Vec<BoundLit> = lits_with_level.into_iter().map(|(l, _)| l).collect();
        if ClauseStore::simplify_literals(&mut lits, trail.var_types()) {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps,
                active_level,
            };
        }
        if lits.len() == 1 {
            return ConflictAnalysisResult {
                outcome: if is_global {
                    ConflictOutcome::GlobalBound(lits[0])
                } else {
                    ConflictOutcome::Aborted
                },
                bumped_vars: bumped,
                resolution_steps,
                active_level,
            };
        }

        ConflictAnalysisResult {
            outcome: ConflictOutcome::LearnedClause {
                lits,
                backjump_level,
                lbd,
                is_global,
            },
            bumped_vars: bumped,
            resolution_steps,
            active_level: top_level,
        }
    }

    #[inline]
    fn max_level_in_conflict_set(&self) -> u32 {
        let mut max_lvl = 0u32;
        for &k in &self.active_keys {
            let slot = self.conflict_set[k];
            if slot.active && slot.level > max_lvl {
                max_lvl = slot.level;
            }
        }
        max_lvl
    }

    #[inline]
    fn count_at_level(&self, level: u32) -> usize {
        let mut count = 0usize;
        for &k in &self.active_keys {
            let slot = self.conflict_set[k];
            if slot.active && slot.level == level {
                count += 1;
            }
        }
        count
    }

    #[inline]
    fn largest_tidx_at_level(&self, level: u32) -> (usize, u32, f64) {
        let mut best_k = 0usize;
        let mut best_tidx = 0u32;
        let mut best_req = 0.0f64;
        let mut found = false;
        for &k in &self.active_keys {
            let slot = self.conflict_set[k];
            if slot.active && slot.level == level && (!found || slot.trail_idx > best_tidx) {
                found = true;
                best_k = k;
                best_tidx = slot.trail_idx;
                best_req = slot.req_bound;
            }
        }
        debug_assert!(found);
        (best_k, best_tidx, best_req)
    }

    /// Explains why `reason` implied closed bound `(var, is_lower, req_bound)` under the
    /// current temporal bounds of `trail`, adding the explanation bounds into the conflict set.
    #[allow(clippy::too_many_arguments)]
    fn explain_reason_into_conflict_set(
        &mut self,
        var: u32,
        is_lower: bool,
        req_bound: f64,
        reason: Reason,
        trail: &Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
        is_global: &mut bool,
        bumped: &mut Vec<u32>,
    ) -> Result<(), ()> {
        match reason {
            Reason::Decision => Err(()),
            Reason::RowPropagation(row_idx) => {
                let r = row_idx as usize;
                let a = csr.get(r, var as usize);
                if a.abs() < self.config.pivot_tol {
                    return Err(());
                }
                // Determine uniquely which side of row `r` deduced `(var, is_lower)`:
                // - a > 0: upper side (a^T x <= rhs) deduces upper bound (!is_lower);
                //          lower side (a^T x >= lhs) deduces lower bound (is_lower).
                // - a < 0: upper side (a^T x <= rhs) deduces lower bound (is_lower);
                //          lower side (a^T x >= lhs) deduces upper bound (!is_lower).
                let is_upper_side = (a > 0.0) != is_lower;
                let vt = trail.var_types()[var as usize];
                let strict = vt.is_integral();
                // Contradiction value for target variable `var` when explaining `req_bound`:
                // - Integral `x <= b_req`: contradict with `x >= b_req + 1` (strict > beta).
                // - Integral `x >= b_req`: contradict with `x <= b_req - 1` (strict > beta).
                // - Continuous `x <= b_req` / `x >= b_req`: require `min_act_excl >= beta - c_t * b_req`.
                let target_val = if vt.is_integral() {
                    if is_lower {
                        req_bound - 1.0
                    } else {
                        req_bound + 1.0
                    }
                } else {
                    req_bound
                };
                self.explain_row_into_conflict_set(
                    r,
                    is_upper_side,
                    Some(var),
                    target_val,
                    strict,
                    trail,
                    csr,
                    row_lhs,
                    row_rhs,
                    bumped,
                )
            }
            Reason::ClausePropagation(cid) => {
                clauses.bump_activity(cid);
                let cl = clauses.clause(cid);
                if cl.deleted {
                    return Err(());
                }
                if !cl.is_global {
                    *is_global = false;
                }
                let lits: Vec<BoundLit> = cl.lits.clone();
                // Locate the propagated literal on `(var, is_lower)` whose bound implies `req_bound`.
                let vt = trail.var_types()[var as usize];
                let tol = if vt.is_integral() {
                    self.config.int_tol
                } else {
                    self.config.feas_tol
                };
                let mut prop_pos = None;
                for (i, &lit) in lits.iter().enumerate() {
                    if lit.var == var && lit.is_lower == is_lower {
                        let implies = if is_lower {
                            lit.bound >= req_bound - tol
                        } else {
                            lit.bound <= req_bound + tol
                        };
                        if implies {
                            prop_pos = Some(i);
                            break;
                        }
                    }
                }
                let prop_pos = prop_pos.ok_or(())?;
                for (i, &lit) in lits.iter().enumerate() {
                    if i == prop_pos {
                        continue;
                    }
                    let lvt = trail.var_types()[lit.var as usize];
                    let falsifying = lit.negate(lvt);
                    self.add_required_bound(
                        trail,
                        falsifying.var,
                        falsifying.is_lower,
                        falsifying.bound,
                        bumped,
                    )?;
                }
                Ok(())
            }
            Reason::CliquePropagation(clique_id) => {
                if !cliques.is_global(clique_id) {
                    *is_global = false;
                }
                // `var` was propagated to `NOT(L_q)` where `L_q = (var, !is_lower)` is in the clique.
                // Find the earliest literal `L_p` (`p != q`) in the clique that is implied by `trail`.
                let int_tol = self.config.int_tol;
                let mut best_trigger: Option<(BoundLit, u32)> = None;
                for &lit in cliques.clique(clique_id) {
                    if lit.var == var && lit.is_lower != is_lower {
                        continue;
                    }
                    let lv = lit.var as usize;
                    let lvt = trail.var_types()[lv];
                    if lit.is_implied_by_domain(trail.lower()[lv], trail.upper()[lv], lvt, int_tol)
                    {
                        let tidx = trail
                            .earliest_trail_entry_implying(lv, lit.is_lower, lit.bound)
                            .unwrap_or(0);
                        match best_trigger {
                            None => best_trigger = Some((lit, tidx)),
                            Some((_, best_t)) if tidx < best_t => best_trigger = Some((lit, tidx)),
                            _ => {}
                        }
                    }
                }
                let (trigger, _) = best_trigger.ok_or(())?;
                self.add_required_bound(trail, trigger.var, trigger.is_lower, trigger.bound, bumped)
            }
        }
    }

    /// Explains a canonical row inequality (`a^T x <= rhs` if `is_upper_side`, else `-a^T x <= -lhs`),
    /// optionally skipping `skip_var` and shifting RHS by `-c_{skip} * target_val`, using
    /// minimal cover relaxation + partial bound widening + exact final verification.
    #[allow(clippy::too_many_arguments)]
    fn explain_row_into_conflict_set(
        &mut self,
        row_idx: usize,
        is_upper_side: bool,
        skip_var: Option<u32>,
        target_val: f64,
        strict_ineq: bool,
        trail: &Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        bumped: &mut Vec<u32>,
    ) -> Result<(), ()> {
        let sign = if is_upper_side { 1.0 } else { -1.0 };
        let raw_beta = if is_upper_side {
            row_rhs[row_idx]
        } else {
            -row_lhs[row_idx]
        };
        if !raw_beta.is_finite() {
            return Err(());
        }

        let (cols, vals) = csr.row(row_idx);
        let mut beta_eff = raw_beta;
        let mut target_abs = 0.0f64;

        self.cover_terms.clear();
        for (&col, &raw_a) in cols.iter().zip(vals.iter()) {
            let c = sign * raw_a;
            if c == 0.0 {
                continue;
            }
            if Some(col) == skip_var {
                let term = c * target_val;
                beta_eff -= term;
                target_abs = term.abs();
                continue;
            }
            let v = col as usize;
            let (is_lower, b_loc, b_glob) = if c > 0.0 {
                (true, trail.lower()[v], trail.global_lower()[v])
            } else {
                (false, trail.upper()[v], trail.global_upper()[v])
            };
            if !b_loc.is_finite() {
                return Err(());
            }
            let k = Self::key(col, is_lower);
            let in_cs = self.conflict_set[k].active;
            let est_level = if in_cs {
                self.conflict_set[k].level
            } else {
                let h = trail.head_idx(v, is_lower);
                if h == NO_TRAIL {
                    0
                } else {
                    trail.entries()[h as usize].level
                }
            };
            let drop_cost = if b_glob.is_finite() {
                if is_lower {
                    if b_loc > b_glob {
                        c * (b_loc - b_glob)
                    } else {
                        0.0
                    }
                } else if b_loc < b_glob {
                    (-c) * (b_glob - b_loc)
                } else {
                    0.0
                }
            } else {
                f64::INFINITY
            };
            self.cover_terms.push(CoverTerm {
                var: col,
                coeff: c,
                col_abs: 0.0,
                is_lower,
                b_loc,
                b_glob,
                b_chosen: b_loc,
                drop_cost,
                in_conflict_set: in_cs,
                est_level,
            });
        }

        let min_strict_floor = if skip_var.is_none() {
            self.config.row_inf_tol
        } else {
            0.0
        };

        let ok = self.minimize_cover_terms(
            beta_eff,
            raw_beta.abs() + target_abs,
            strict_ineq,
            min_strict_floor,
            trail.var_types(),
            Some(trail),
        );
        if !ok {
            return Err(());
        }

        // Insert surviving non-global bounds into the conflict set.
        let n_terms = self.cover_terms.len();
        for i in 0..n_terms {
            let t = self.cover_terms[i];
            let vt = trail.var_types()[t.var as usize];
            let tol = if vt.is_integral() {
                self.config.int_tol
            } else {
                0.0
            };
            let is_glob = if t.is_lower {
                t.b_glob.is_finite() && t.b_glob >= t.b_chosen - tol
            } else {
                t.b_glob.is_finite() && t.b_glob <= t.b_chosen + tol
            };
            if !is_glob {
                self.add_required_bound(trail, t.var, t.is_lower, t.b_chosen, bumped)?;
            }
        }
        Ok(())
    }

    /// Core minimal-cover relaxation and partial bound-widening pass over `self.cover_terms`,
    /// followed by a strict exact-activity re-verification barrier.
    ///
    /// Returns `true` iff `self.cover_terms[..].b_chosen` forms a verified valid explanation
    /// of `sum_k coeff_k * x_{var_k} <= beta_eff` being violated (strict if `strict_ineq`).
    fn minimize_cover_terms(
        &mut self,
        beta_eff: f64,
        rhs_scale_extra: f64,
        strict_ineq: bool,
        min_strict_floor: f64,
        var_types: &[VarType],
        trail: Option<&Trail>,
    ) -> bool {
        let mut min_act_local = 0.0f64;
        let mut sum_abs_local = 0.0f64;
        for t in &self.cover_terms {
            let term = t.coeff * t.b_loc;
            min_act_local += term;
            sum_abs_local += term.abs();
        }
        if !min_act_local.is_finite() {
            return false;
        }

        let scale = beta_eff.abs() + rhs_scale_extra + sum_abs_local;
        let err_local = ((self.cover_terms.len() + 10) as f64) * 1e-14 * scale.max(1e-30);
        let excess_local = min_act_local - beta_eff;

        // Verify unrelaxed activity first.
        let verify_floor = if strict_ineq {
            min_strict_floor.max(100.0 * err_local).max(1e-12 * scale)
        } else {
            -10.0 * err_local
        };
        if strict_ineq {
            if excess_local <= verify_floor {
                return false;
            }
        } else if excess_local < verify_floor {
            return false;
        }

        // Preserve a generous safety cushion during relaxation.
        let safety_margin = if strict_ineq {
            min_strict_floor
                .max(100.0 * err_local)
                .max((excess_local * 1e-3).min(1e-6 * scale.max(1.0)))
                .min(excess_local * 0.5)
                .max(100.0 * err_local)
        } else {
            (100.0 * err_local).max(1e-9 * scale.max(1.0))
        };

        let mut avail_slack = (excess_local - safety_margin).max(0.0);

        if avail_slack > 0.0 {
            // 1. Greedy minimal cover drop pass: drop local bounds all the way to global bounds.
            // Prefer dropping terms NOT already in S, higher decision level first, smallest drop_cost first.
            self.drop_order.clear();
            for (i, t) in self.cover_terms.iter().enumerate() {
                if t.drop_cost > 0.0 && t.drop_cost.is_finite() {
                    self.drop_order.push(i);
                }
            }
            let terms_ref = &self.cover_terms;
            self.drop_order.sort_unstable_by(|&a, &b| {
                let ta = &terms_ref[a];
                let tb = &terms_ref[b];
                ta.in_conflict_set
                    .cmp(&tb.in_conflict_set)
                    .then_with(|| tb.est_level.cmp(&ta.est_level))
                    .then_with(|| ta.drop_cost.total_cmp(&tb.drop_cost))
            });

            for &idx in &self.drop_order {
                let cost = self.cover_terms[idx].drop_cost;
                if cost * (1.0 + 1e-12) <= avail_slack {
                    self.cover_terms[idx].b_chosen = self.cover_terms[idx].b_glob;
                    avail_slack -= cost;
                    if avail_slack <= 0.0 {
                        break;
                    }
                }
            }

            // 2. Partial bound relaxation (bound widening) on surviving local bounds.
            if avail_slack > 0.0 {
                let n = self.cover_terms.len();
                for idx in 0..n {
                    if avail_slack <= 0.0 {
                        break;
                    }
                    let t = self.cover_terms[idx];
                    if t.drop_cost == 0.0 || t.b_chosen == t.b_glob {
                        continue;
                    }
                    let v = t.var as usize;
                    let vt = var_types[v];
                    let abs_c = t.coeff.abs();
                    if abs_c < self.config.pivot_tol {
                        continue;
                    }

                    if vt.is_integral() {
                        let mut steps = (avail_slack / abs_c).floor();
                        while steps >= 1.0 && abs_c * steps * (1.0 + 1e-12) > avail_slack {
                            steps -= 1.0;
                        }
                        if steps >= 1.0 {
                            let cand = if t.is_lower {
                                let raw = t.b_loc - steps;
                                if t.b_glob.is_finite() {
                                    raw.max(t.b_glob)
                                } else {
                                    raw
                                }
                            } else {
                                let raw = t.b_loc + steps;
                                if t.b_glob.is_finite() {
                                    raw.min(t.b_glob)
                                } else {
                                    raw
                                }
                            };
                            let delta = abs_c * (cand - t.b_loc).abs();
                            if delta > 0.0 && delta * (1.0 + 1e-12) <= avail_slack {
                                self.cover_terms[idx].b_chosen = cand;
                                avail_slack -= delta;
                            }
                        }
                    } else if let Some(tr) = trail {
                        // Continuous variable with trail: try stepping back to an earlier
                        // trail bound on `(v, is_lower)` to drop its decision level cleanly.
                        let mut h = tr.head_idx(v, t.is_lower);
                        let mut best_b = t.b_loc;
                        let mut best_delta = 0.0f64;
                        while h != NO_TRAIL {
                            let e = &tr.entries()[h as usize];
                            let prev_b = e.prev_bound;
                            if !prev_b.is_finite() {
                                break;
                            }
                            let delta = abs_c * (prev_b - t.b_loc).abs();
                            if delta * (1.0 + 1e-12) <= avail_slack {
                                best_b = prev_b;
                                best_delta = delta;
                                h = e.prev_trail_idx;
                            } else {
                                break;
                            }
                        }
                        if best_delta > 0.0 {
                            self.cover_terms[idx].b_chosen = best_b;
                            avail_slack -= best_delta;
                        }
                    }
                }
            }
        }

        // 3. Final exact verification barrier!
        let mut min_act_final = 0.0f64;
        let mut sum_abs_final = 0.0f64;
        let mut col_abs_err_final = 0.0f64;
        let mut any_relaxed = false;
        for t in &self.cover_terms {
            if t.b_chosen != t.b_loc {
                any_relaxed = true;
            }
            let term = t.coeff * t.b_chosen;
            min_act_final += term;
            sum_abs_final += term.abs();
            if t.col_abs > 0.0 {
                col_abs_err_final += 1e-13 * t.col_abs * t.b_chosen.abs();
            }
        }
        let scale_final = beta_eff.abs() + rhs_scale_extra + sum_abs_final;
        let err_final = ((self.cover_terms.len() + 10) as f64) * 1e-14 * scale_final.max(1e-30)
            + col_abs_err_final;
        let final_ok = if strict_ineq {
            min_act_final.is_finite()
                && (min_act_final - beta_eff) > min_strict_floor.max(100.0 * err_final)
        } else if any_relaxed {
            min_act_final.is_finite() && (min_act_final - beta_eff) >= 10.0 * err_final
        } else {
            min_act_final.is_finite() && (min_act_final - beta_eff) >= -10.0 * err_final
        };

        if !final_ok {
            // Fall back to unrelaxed bounds (already verified above).
            for t in &mut self.cover_terms {
                t.b_chosen = t.b_loc;
            }
        }
        true
    }

    /// Aggregates a Farkas dual ray `y` against `csr` / `(row_lhs, row_rhs)` and local/global
    /// bounds into `self.cover_terms`, automatically checking both `+y` and `-y` sign orientations.
    ///
    /// Returns `Some((beta, rhs_abs_sum, farkas_margin))` on verified infeasibility, or `None`
    /// if the ray is numerically invalid in both orientations.
    #[allow(clippy::too_many_arguments)]
    fn build_farkas_cover_terms(
        &mut self,
        farkas_ray: &[f64],
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        cur_lower: &[f64],
        cur_upper: &[f64],
        global_lower: &[f64],
        global_upper: &[f64],
        trail: Option<&Trail>,
    ) -> Option<(f64, f64, f64)> {
        let m = csr.n_rows;
        if farkas_ray.len() != m {
            return None;
        }
        let mut y_max = 0.0f64;
        for &yi in farkas_ray {
            if !yi.is_finite() {
                return None;
            }
            y_max = y_max.max(yi.abs());
        }
        if y_max <= self.config.zero_tol {
            return None;
        }
        // Bit-lossless power-of-2 normalization (||y||_inf in [1.0, 2.0)) introduces ZERO
        // mantissa rounding error, preserving exact cancellations on unbounded columns.
        let exp = y_max.log2().floor() as i32;
        let pow2_scale = f64::from_bits(((1023 - exp).clamp(1, 2046) as u64) << 52);

        for &orient in &[1.0f64, -1.0f64] {
            if let Some(res) = self.try_farkas_orientation(
                farkas_ray,
                orient * pow2_scale,
                csr,
                row_lhs,
                row_rhs,
                cur_lower,
                cur_upper,
                global_lower,
                global_upper,
                trail,
            ) {
                return Some(res);
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_farkas_orientation(
        &mut self,
        farkas_ray: &[f64],
        scale_orient: f64,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        cur_lower: &[f64],
        cur_upper: &[f64],
        global_lower: &[f64],
        global_upper: &[f64],
        trail: Option<&Trail>,
    ) -> Option<(f64, f64, f64)> {
        // Clear hyper-sparse Farkas accumulator.
        for &col in &self.farkas_touched {
            let c = col as usize;
            self.farkas_d[c] = 0.0;
            self.farkas_comp[c] = 0.0;
            self.farkas_col_abs[c] = 0.0;
            self.farkas_inexact[c] = false;
        }
        self.farkas_touched.clear();
        if self.farkas_stamp == u32::MAX {
            self.farkas_marks.fill(0);
            self.farkas_stamp = 1;
        } else {
            self.farkas_stamp += 1;
        }
        let stamp = self.farkas_stamp;

        let mut beta = 0.0f64;
        let mut beta_comp = 0.0f64;
        let mut beta_abs_sum = 0.0f64;
        let mut any_row = false;

        for (i, &raw_y) in farkas_ray.iter().enumerate() {
            let yi = raw_y * scale_orient;
            if yi.abs() <= self.config.zero_tol {
                continue;
            }
            // Soundness: reject large wrong-sign multipliers on infinite bounds; zero only tiny noise.
            let rb = if yi > 0.0 {
                if !row_rhs[i].is_finite() {
                    if yi > 1e-9 {
                        return None;
                    }
                    continue;
                }
                row_rhs[i]
            } else {
                if !row_lhs[i].is_finite() {
                    if -yi > 1e-9 {
                        return None;
                    }
                    continue;
                }
                row_lhs[i]
            };

            any_row = true;
            let b_term = yi * rb;
            let b_prod_err = yi.mul_add(rb, -b_term);
            let (s_b, e_b) = two_sum(beta, b_term);
            beta = s_b;
            beta_comp += e_b + b_prod_err;
            beta_abs_sum += b_term.abs();

            let (cols, vals) = csr.row(i);
            for (&col, &a_ij) in cols.iter().zip(vals.iter()) {
                let c = col as usize;
                let prod = yi * a_ij;
                let prod_err = yi.mul_add(a_ij, -prod);
                let prod_inexact =
                    prod_err != 0.0 || (a_ij != 0.0 && yi != 0.0 && !prod.is_normal());
                if self.farkas_marks[c] != stamp {
                    self.farkas_marks[c] = stamp;
                    self.farkas_touched.push(col);
                    self.farkas_d[c] = prod;
                    self.farkas_comp[c] = prod_err;
                    self.farkas_col_abs[c] = prod.abs();
                    self.farkas_inexact[c] = prod_inexact;
                } else {
                    let (s_d, e_d) = two_sum(self.farkas_d[c], prod);
                    self.farkas_d[c] = s_d;
                    let (s_c, e_c) = two_sum(self.farkas_comp[c], e_d + prod_err);
                    self.farkas_comp[c] = s_c;
                    self.farkas_col_abs[c] += prod.abs();
                    if prod_inexact || e_d != 0.0 || e_c != 0.0 {
                        self.farkas_inexact[c] = true;
                    }
                }
            }
        }

        beta += beta_comp;
        if !any_row || !beta.is_finite() {
            return None;
        }

        self.cover_terms.clear();
        let mut min_act = 0.0f64;
        let mut sum_abs_act = 0.0f64;
        let mut err_accum = 1e-13 * beta_abs_sum;

        for &col in &self.farkas_touched {
            let v = col as usize;
            let dj = self.farkas_d[v] + self.farkas_comp[v];
            let col_abs = self.farkas_col_abs[v];
            if !dj.is_finite() {
                return None;
            }
            if dj == 0.0 {
                if col_abs > 0.0 && self.farkas_inexact[v] {
                    // Column `v` will be omitted from the conflict clause, so cancellation
                    // error must be bounded across the ENTIRE global domain of `v`.
                    if !global_lower[v].is_finite()
                        || !global_upper[v].is_finite()
                        || !cur_lower[v].is_finite()
                        || !cur_upper[v].is_finite()
                    {
                        return None;
                    }
                    let max_b = global_lower[v]
                        .abs()
                        .max(global_upper[v].abs())
                        .max(cur_lower[v].abs())
                        .max(cur_upper[v].abs());
                    err_accum += 1e-13 * col_abs * max_b;
                }
                continue;
            }
            let (is_lower, b_loc, b_glob) = if dj > 0.0 {
                (true, cur_lower[v], global_lower[v])
            } else {
                (false, cur_upper[v], global_upper[v])
            };

            if !b_loc.is_finite() {
                // Never drop any nonzero `dj` on an unbounded variable.
                return None;
            }

            let term = dj * b_loc;
            min_act += term;
            sum_abs_act += term.abs();
            // Include rounding error from computing dj = sum_i y_i A_{ij} times |b_loc|.
            err_accum += 1e-13 * col_abs * b_loc.abs() + 1e-14 * term.abs();

            let (in_cs, est_level) = if let Some(tr) = trail {
                let k = Self::key(col, is_lower);
                let in_cs = self.conflict_set[k].active;
                let lvl = if in_cs {
                    self.conflict_set[k].level
                } else {
                    let h = tr.head_idx(v, is_lower);
                    if h == NO_TRAIL {
                        0
                    } else {
                        tr.entries()[h as usize].level
                    }
                };
                (in_cs, lvl)
            } else {
                (false, 1)
            };

            let drop_cost = if b_glob.is_finite() {
                if is_lower {
                    if b_loc > b_glob {
                        dj * (b_loc - b_glob)
                    } else {
                        0.0
                    }
                } else if b_loc < b_glob {
                    (-dj) * (b_glob - b_loc)
                } else {
                    0.0
                }
            } else {
                f64::INFINITY
            };

            self.cover_terms.push(CoverTerm {
                var: col,
                coeff: dj,
                col_abs,
                is_lower,
                b_loc,
                b_glob,
                b_chosen: b_loc,
                drop_cost,
                in_conflict_set: in_cs,
                est_level,
            });
        }

        let farkas_margin = self
            .config
            .farkas_tol
            .max(100.0 * err_accum)
            .max(1e-9 * (beta_abs_sum + sum_abs_act));
        if !min_act.is_finite() || (min_act - beta) <= farkas_margin {
            return None;
        }
        Some((beta, beta_abs_sum, farkas_margin))
    }

    /// Standalone Farkas dual-ray conflict analysis without a propagation trail.
    ///
    /// Given a dual infeasibility proof ray `farkas_ray` for a node with local bounds
    /// `(local_lower, local_upper)`, derives a minimal valid conflict clause (or global
    /// bound tightening / global infeasibility if 0-1 local bounds contribute).
    #[allow(clippy::too_many_arguments)]
    pub fn explain_farkas_ray(
        &mut self,
        farkas_ray: &[f64],
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        local_lower: &[f64],
        local_upper: &[f64],
        global_lower: &[f64],
        global_upper: &[f64],
        var_types: &[VarType],
        all_rows_global: bool,
    ) -> FarkasExplanation {
        let Some((beta, beta_abs_sum, farkas_margin)) = self.build_farkas_cover_terms(
            farkas_ray,
            csr,
            row_lhs,
            row_rhs,
            local_lower,
            local_upper,
            global_lower,
            global_upper,
            None,
        ) else {
            return FarkasExplanation::InvalidRay;
        };

        if !self.minimize_cover_terms(beta, beta_abs_sum, true, farkas_margin, var_types, None) {
            return FarkasExplanation::InvalidRay;
        }

        let mut lits = Vec::new();
        for t in &self.cover_terms {
            let v = t.var as usize;
            let vt = var_types[v];
            let tol = if vt.is_integral() {
                self.config.int_tol
            } else {
                0.0
            };
            let is_glob = if t.is_lower {
                t.b_glob.is_finite() && t.b_glob >= t.b_chosen - tol
            } else {
                t.b_glob.is_finite() && t.b_glob <= t.b_chosen + tol
            };
            if !is_glob {
                let b = if vt.is_integral() {
                    if t.is_lower {
                        round_integral_lower(t.b_chosen, self.config.int_tol)
                    } else {
                        round_integral_upper(t.b_chosen, self.config.int_tol)
                    }
                } else {
                    t.b_chosen
                };
                lits.push(BoundLit::new(t.var, t.is_lower, b).negate(vt));
            }
        }

        if ClauseStore::simplify_literals(&mut lits, var_types) {
            return FarkasExplanation::InvalidRay;
        }
        match lits.len() {
            0 => {
                if all_rows_global {
                    FarkasExplanation::GlobalInfeasible
                } else {
                    FarkasExplanation::InvalidRay
                }
            }
            1 if all_rows_global => FarkasExplanation::GlobalBound(lits[0]),
            _ => FarkasExplanation::ConflictClause {
                lits,
                is_global: all_rows_global,
            },
        }
    }

    /// Full Farkas dual-ray conflict analysis integrated with the propagation [`Trail`]:
    ///
    /// 1. Aggregates `y^T A x <= y^T b`, verifies infeasibility with IEEE-754 error bounds,
    ///    and finds a minimal relaxed subset of local bounds.
    /// 2. Feeds those local bounds into 1-UIP backward resolution along `trail` to obtain
    ///    an asserting conflict clause (or global bound tightening / global infeasibility),
    ///    backjump level, and VSIDS variable activity bumps.
    #[allow(clippy::too_many_arguments)]
    pub fn analyze_farkas_conflict(
        &mut self,
        farkas_ray: &[f64],
        all_rows_global: bool,
        trail: &mut Trail,
        csr: &CsrMatrix,
        row_lhs: &[f64],
        row_rhs: &[f64],
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
    ) -> ConflictAnalysisResult {
        debug_assert_eq!(trail.n_vars(), self.n_vars);
        self.clear_conflict_set();
        let mut bumped = Vec::with_capacity(16);

        let Some((beta, beta_abs_sum, farkas_margin)) = self.build_farkas_cover_terms(
            farkas_ray,
            csr,
            row_lhs,
            row_rhs,
            trail.lower(),
            trail.upper(),
            trail.global_lower(),
            trail.global_upper(),
            Some(trail),
        ) else {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: trail.decision_level(),
            };
        };

        if !self.minimize_cover_terms(
            beta,
            beta_abs_sum,
            true,
            farkas_margin,
            trail.var_types(),
            Some(trail),
        ) {
            return ConflictAnalysisResult {
                outcome: ConflictOutcome::Aborted,
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: trail.decision_level(),
            };
        }

        // Seed the conflict set S with all surviving non-global bounds from the Farkas cover.
        let n_terms = self.cover_terms.len();
        for i in 0..n_terms {
            let t = self.cover_terms[i];
            let vt = trail.var_types()[t.var as usize];
            let tol = if vt.is_integral() {
                self.config.int_tol
            } else {
                0.0
            };
            let is_glob = if t.is_lower {
                t.b_glob.is_finite() && t.b_glob >= t.b_chosen - tol
            } else {
                t.b_glob.is_finite() && t.b_glob <= t.b_chosen + tol
            };
            if !is_glob
                && self
                    .add_required_bound(trail, t.var, t.is_lower, t.b_chosen, &mut bumped)
                    .is_err()
            {
                return ConflictAnalysisResult {
                    outcome: ConflictOutcome::Aborted,
                    bumped_vars: bumped,
                    resolution_steps: 0,
                    active_level: trail.decision_level(),
                };
            }
        }

        // If 0 local bounds were needed, global infeasibility is immediate!
        if self.active_keys.is_empty() {
            return ConflictAnalysisResult {
                outcome: if all_rows_global {
                    ConflictOutcome::GlobalInfeasible
                } else {
                    ConflictOutcome::Aborted
                },
                bumped_vars: bumped,
                resolution_steps: 0,
                active_level: 0,
            };
        }

        // Run 1-UIP resolution along the trail!
        self.run_1uip_resolution(
            trail,
            csr,
            row_lhs,
            row_rhs,
            clauses,
            cliques,
            all_rows_global,
            bumped,
        )
    }
}

/// Knuth's error-free transformation: returns `(s, e)` with `s + e == a + b` exactly
/// in IEEE-754 arithmetic (provided no overflow occurs).
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    (s, e)
}

/// Statistics tracked by [`DomainPropagator`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PropagationStats {
    pub row_scans: u64,
    pub row_tightenings: u64,
    pub row_infeasibilities: u64,
    pub domain_wipeouts: u64,
}

/// Incremental domain propagator combining linear row bound strengthening,
/// 2WL learned clause propagation, and binary clique propagation.
#[derive(Debug, Clone)]
pub struct DomainPropagator {
    pub csr: CsrMatrix,
    pub csc: CscMatrix,
    pub row_lhs: Vec<f64>,
    pub row_rhs: Vec<f64>,
    pub config: ConflictConfig,
    dirty_queue: Vec<u32>,
    in_queue: Vec<bool>,
    pub stats: PropagationStats,
}

impl DomainPropagator {
    /// Builds a [`DomainPropagator`] from a [`MipProblem`].
    pub fn from_mip(mip: &MipProblem, config: ConflictConfig) -> Self {
        let csc = mip.lp.csc.clone();
        let csr = mip
            .lp
            .csr()
            .cloned()
            .unwrap_or_else(|| mip.lp.csc.to_csr());
        let (row_lhs, row_rhs) = mip.lp.all_row_bounds();
        let m = csr.n_rows;
        Self {
            csr,
            csc,
            row_lhs,
            row_rhs,
            config,
            dirty_queue: Vec::with_capacity(m),
            in_queue: vec![false; m],
            stats: PropagationStats::default(),
        }
    }

    /// Marks all rows `0..m` dirty for an initial full propagation sweep.
    pub fn mark_all_rows_dirty(&mut self) {
        self.dirty_queue.clear();
        for r in 0..self.csr.n_rows {
            self.in_queue[r] = true;
            self.dirty_queue.push(r as u32);
        }
    }

    /// Clears the dirty row queue (call after backtracking to a clean state).
    pub fn clear_dirty_rows(&mut self) {
        for &r in &self.dirty_queue {
            self.in_queue[r as usize] = false;
        }
        self.dirty_queue.clear();
    }

    #[inline]
    fn enqueue_rows_for_col(&mut self, col: usize) {
        let (rows, _) = self.csc.col(col);
        for &r in rows {
            let ri = r as usize;
            if !self.in_queue[ri] {
                self.in_queue[ri] = true;
                self.dirty_queue.push(r);
            }
        }
    }

    /// Runs fixpoint domain propagation across cliques, learned 2WL clauses, and dirty linear rows
    /// until either quiescence (`Ok(())`) or a [`PropagationConflict`] is detected (`Err(conflict)`).
    pub fn propagate(
        &mut self,
        trail: &mut Trail,
        clauses: &mut ClauseStore,
        cliques: &CliqueStore,
    ) -> Result<(), PropagationConflict> {
        let mut rounds = 0usize;

        loop {
            // Priority 1: drain all unpropagated trail entries through fast cliques + 2WL clauses.
            while let Some((_, entry)) = trail.pop_next_unpropagated() {
                let v = entry.var as usize;
                if let CliquePropStatus::Conflict {
                    clique_id,
                    lit_a,
                    lit_b,
                } = cliques.propagate_bound_change(v, entry.is_lower, trail)
                {
                    self.clear_dirty_rows();
                    return Err(PropagationConflict::CliqueViolated {
                        clique_id,
                        lit_a,
                        lit_b,
                    });
                }

                if let ClausePropStatus::Conflict { clause_id } =
                    clauses.propagate_bound_change(v, entry.is_lower, trail)
                {
                    self.clear_dirty_rows();
                    return Err(PropagationConflict::ClauseFalsified { clause_id });
                }

                self.enqueue_rows_for_col(v);
            }

            // Priority 2: propagate one dirty linear constraint row.
            let Some(row_u32) = self.dirty_queue.pop() else {
                break;
            };
            let r = row_u32 as usize;
            self.in_queue[r] = false;

            rounds += 1;
            if rounds > self.config.max_prop_rounds {
                self.clear_dirty_rows();
                break;
            }

            // Upper side: a^T x <= row_rhs[r]
            if self.row_rhs[r].is_finite() {
                self.propagate_row_side(r, true, trail)?;
            }
            // Lower side: -a^T x <= -row_lhs[r]
            if self.row_lhs[r].is_finite() {
                self.propagate_row_side(r, false, trail)?;
            }
        }

        Ok(())
    }

    fn propagate_row_side(
        &mut self,
        row_idx: usize,
        is_upper_side: bool,
        trail: &mut Trail,
    ) -> Result<(), PropagationConflict> {
        self.stats.row_scans += 1;
        let sign = if is_upper_side { 1.0 } else { -1.0 };
        let beta = if is_upper_side {
            self.row_rhs[row_idx]
        } else {
            -self.row_lhs[row_idx]
        };

        let (cols, vals) = self.csr.row(row_idx);
        let lower = trail.lower();
        let upper = trail.upper();

        let mut min_act = 0.0f64;
        let mut sum_abs = 0.0f64;
        let mut inf_count = 0usize;
        let mut inf_pos = 0usize;

        for (k, (&col, &raw_a)) in cols.iter().zip(vals.iter()).enumerate() {
            let c = sign * raw_a;
            if c == 0.0 {
                continue;
            }
            let v = col as usize;
            let b = if c > 0.0 { lower[v] } else { upper[v] };
            if !b.is_finite() {
                inf_count += 1;
                inf_pos = k;
                if inf_count >= 2 {
                    return Ok(());
                }
            } else {
                let term = c * b;
                min_act += term;
                sum_abs += term.abs();
            }
        }

        let scale = beta.abs() + sum_abs;
        let err_bound = ((cols.len() + 10) as f64) * 1e-14 * scale.max(1.0);

        if inf_count == 0 {
            let inf_tol = self.config.row_inf_tol.max(100.0 * err_bound);
            if min_act > beta + inf_tol {
                self.stats.row_infeasibilities += 1;
                self.clear_dirty_rows();
                return Err(PropagationConflict::RowInfeasible {
                    row_idx: row_idx as u32,
                    is_upper_side,
                });
            }
        }

        let reason = Reason::RowPropagation(row_idx as u32);
        let int_tol = self.config.int_tol;

        // Collect tightenings first (borrow of `trail.lower()`/`upper()` ends before mutating `trail`).
        let mut updates: Vec<BoundLit> = Vec::new();
        for (k, (&col, &raw_a)) in cols.iter().zip(vals.iter()).enumerate() {
            if inf_count == 1 && k != inf_pos {
                continue;
            }
            let c = sign * raw_a;
            let abs_c = c.abs();
            if abs_c < self.config.pivot_tol {
                continue;
            }
            let v = col as usize;
            let min_act_excl = if inf_count == 1 {
                min_act
            } else {
                let b_used = if c > 0.0 { lower[v] } else { upper[v] };
                min_act - c * b_used
            };
            let residual = beta - min_act_excl;
            // Conservative outward rounding margin so deduced bounds never over-tighten due to float noise.
            let eps_out = (1e-12 * (beta.abs() + sum_abs) + 1e-13) / abs_c;
            if eps_out > 1e-2 {
                continue;
            }
            let vt = trail.var_types()[v];

            if c > 0.0 {
                // c * x_v <= residual  =>  x_v <= residual / c
                let raw_u = residual / c + eps_out;
                let new_u = if vt.is_integral() {
                    round_integral_upper(raw_u, int_tol)
                } else {
                    raw_u
                };
                if new_u < upper[v] {
                    updates.push(BoundLit::upper(col, new_u));
                }
            } else {
                // c * x_v <= residual (c < 0)  =>  x_v >= residual / c
                let raw_l = residual / c - eps_out;
                let new_l = if vt.is_integral() {
                    round_integral_lower(raw_l, int_tol)
                } else {
                    raw_l
                };
                if new_l > lower[v] {
                    updates.push(BoundLit::lower(col, new_l));
                }
            }
        }

        for lit in updates {
            match trail.tighten(lit, reason) {
                TightenStatus::Tightened { .. } => {
                    self.stats.row_tightenings += 1;
                }
                TightenStatus::NoChange => {}
                TightenStatus::Conflict {
                    var,
                    attempted,
                    reason,
                } => {
                    self.stats.domain_wipeouts += 1;
                    self.clear_dirty_rows();
                    return Err(PropagationConflict::DomainWipeout {
                        var,
                        attempted,
                        reason,
                    });
                }
            }
        }

        Ok(())
    }
}
