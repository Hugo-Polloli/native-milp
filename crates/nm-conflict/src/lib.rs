//! CDCL-style MILP Conflict Analysis & Implication Propagator (Achterberg 2007) for `native-milp`.
//!
//! Zero external crate dependencies (`nm-core` and `std` only).
//!
//! Modules:
//! - [`trail`]: Generalized bound literals (`BoundLit`), binary specialization, incremental
//!   propagation trail with `O(changes)` backtracking and per-variable linked history chains.
//! - [`clauses`]: Two-Watched-Literal (2WL) conflict clause store with binary direct-implication
//!   fast-path, clause activity/LBD aging, trail-locked database cleanup, `nm_core::Cut` export,
//!   and binary `CliqueStore`.
//! - [`analysis`]: 1-UIP propagation conflict graph analysis with row-activity minimal cover
//!   explanations, Farkas dual-ray LP infeasibility analysis, VSIDS activity tracking, and
//!   fixpoint `DomainPropagator`.

pub mod analysis;
pub mod clauses;
pub mod trail;

#[cfg(test)]
mod tests;

pub use analysis::{
    ConflictAnalysisResult, ConflictAnalyzer, ConflictConfig, ConflictOutcome, DomainPropagator,
    FarkasExplanation, PropagationConflict, PropagationStats, VsidsActivity,
};
pub use clauses::{
    AddClauseResult, Clause, ClauseId, ClausePropStatus, ClauseStats, ClauseStore,
    ClauseStoreConfig, CliquePropStatus, CliqueStore,
};
pub use trail::{
    round_integral_lower, round_integral_upper, BoundLit, Reason, TightenStatus, Trail,
    TrailEntry, NO_TRAIL,
};

use nm_core::{Cut, MipProblem};

/// Unified CDCL conflict engine combining [`Trail`], [`ClauseStore`], [`CliqueStore`],
/// [`DomainPropagator`], [`ConflictAnalyzer`], and [`VsidsActivity`] for Gen 2 B&B integration.
#[derive(Debug, Clone)]
pub struct ConflictEngine {
    pub trail: Trail,
    pub clauses: ClauseStore,
    pub cliques: CliqueStore,
    pub propagator: DomainPropagator,
    pub analyzer: ConflictAnalyzer,
    pub vsids: VsidsActivity,
}

impl ConflictEngine {
    /// Initializes a complete [`ConflictEngine`] for `mip`.
    pub fn from_mip(
        mip: &MipProblem,
        conflict_config: ConflictConfig,
        clause_config: ClauseStoreConfig,
    ) -> Self {
        let n = mip.n_cols();
        let trail = Trail::new(
            mip.lp.lower.clone(),
            mip.lp.upper.clone(),
            mip.var_types.clone(),
            conflict_config.feas_tol,
            conflict_config.int_tol,
        );
        let clauses = ClauseStore::new(n, clause_config);
        let cliques = CliqueStore::new(n);
        let propagator = DomainPropagator::from_mip(mip, conflict_config);
        let analyzer = ConflictAnalyzer::new(n, conflict_config);
        let vsids = VsidsActivity::new(n, conflict_config.vsids_decay);
        Self {
            trail,
            clauses,
            cliques,
            propagator,
            analyzer,
            vsids,
        }
    }

    /// Runs fixpoint propagation across cliques, 2WL clauses, and linear rows.
    pub fn propagate(&mut self) -> Result<(), PropagationConflict> {
        self.propagator
            .propagate(&mut self.trail, &mut self.clauses, &self.cliques)
    }

    /// Analyzes a propagation conflict, updates VSIDS and clause activity schedules,
    /// and optionally reduces the clause database if over threshold.
    pub fn analyze_propagation_conflict(
        &mut self,
        conflict: PropagationConflict,
    ) -> ConflictAnalysisResult {
        let res = self.analyzer.analyze_propagation_conflict(
            conflict,
            &mut self.trail,
            &self.propagator.csr,
            &self.propagator.row_lhs,
            &self.propagator.row_rhs,
            &mut self.clauses,
            &self.cliques,
        );
        if !res.bumped_vars.is_empty() {
            self.vsids.bump_and_decay(&res.bumped_vars);
        }
        self.clauses.decay_activities();
        res
    }

    /// Analyzes a Farkas dual infeasibility ray from an infeasible node LP relaxation.
    pub fn analyze_farkas_conflict(
        &mut self,
        farkas_ray: &[f64],
        all_rows_global: bool,
    ) -> ConflictAnalysisResult {
        let res = self.analyzer.analyze_farkas_conflict(
            farkas_ray,
            all_rows_global,
            &mut self.trail,
            &self.propagator.csr,
            &self.propagator.row_lhs,
            &self.propagator.row_rhs,
            &mut self.clauses,
            &self.cliques,
        );
        if !res.bumped_vars.is_empty() {
            self.vsids.bump_and_decay(&res.bumped_vars);
        }
        self.clauses.decay_activities();
        res
    }

    /// Applies a [`ConflictAnalysisResult`] to the engine: backjumps the trail, stores the
    /// learned clause (if applicable), asserts the 1-UIP bound, runs periodic `reduce_db`,
    /// and returns an optional [`nm_core::Cut`] for pure-binary clauses.
    ///
    /// Returns `Err(())` if global infeasibility is proven.
    pub fn learn_and_backjump(
        &mut self,
        result: &ConflictAnalysisResult,
    ) -> Result<Option<Cut>, ()> {
        let maybe_cut = result.to_cut(self.trail.var_types());
        match &result.outcome {
            ConflictOutcome::GlobalInfeasible => return Err(()),
            ConflictOutcome::GlobalBound(lit) => {
                self.propagator.clear_dirty_rows();
                self.trail.backtrack(0);
                self.trail.tighten_global(*lit)?;
                if self.clauses.needs_reduction() {
                    self.clauses.reduce_db(&self.trail);
                }
            }
            ConflictOutcome::LearnedClause {
                lits,
                backjump_level,
                lbd,
                is_global,
            } => {
                // Never assert a local-only unit clause at root level 0.
                if !*is_global && lits.len() <= 1 {
                    return Ok(None);
                }
                self.propagator.clear_dirty_rows();
                self.trail.backtrack(*backjump_level);
                let asserting = lits[0];
                let added = self.clauses.add_clause(
                    lits.clone(),
                    *lbd,
                    *is_global,
                    self.trail.var_types(),
                );
                // Only assert `lits[0]` if it is strictly asserting (`backjump_level < active_level`).
                let is_asserting = *backjump_level < result.active_level || lits.len() == 1;
                match added {
                    AddClauseResult::Stored(cid) | AddClauseResult::Unit(cid) => {
                        if is_asserting {
                            match self.trail.tighten(asserting, Reason::ClausePropagation(cid)) {
                                TightenStatus::Conflict { .. } => {
                                    if *backjump_level == 0 {
                                        return Err(());
                                    }
                                }
                                TightenStatus::Tightened { .. } | TightenStatus::NoChange => {}
                            }
                        }
                    }
                    AddClauseResult::Empty => return Err(()),
                    AddClauseResult::Tautology => {}
                }
                if self.clauses.needs_reduction() {
                    self.clauses.reduce_db(&self.trail);
                }
            }
            ConflictOutcome::Aborted => {}
        }
        Ok(maybe_cut)
    }
}
