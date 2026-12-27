//! Global bound, conflict-cut, and incumbent harvesting plus safe MIP re-presolve for restarts.
//!
//! Enforces strict MILP restart soundness invariants:
//! - Global bounds `[global_lb, global_ub]` are strictly intersected with `[orig_lo, orig_hi]`,
//!   rounded safely for integral variables, and checked for empty domains.
//! - Only globally valid (`!cut.is_local`), short (`cut.nnz() <= max_cut_nnz`), numerically
//!   well-conditioned cuts are appended before re-presolve.
//! - Re-applies `nm-presolve` or `nm-presolve-ext` and composes the resulting `UndoStack` cleanly
//!   onto the outer [`UndoChain`].
//! - Preserves dual-bound monotonicity (`max` for `Sense::Min`, `min` for `Sense::Max`) and
//!   NEVER drops a verified feasible incumbent (passing it through as warm incumbent into the
//!   restarted MIP whenever it remains feasible in reduced space).

use std::time::Instant;

use nm_bb_tree::{GlobalDiscovery, SharedState};
use nm_core::{
    CoreError, CscMatrix, Cut, CutKind, MipProblem, PresolvePostsolve, RowSense, Sense,
    Tolerances, Triplet, UndoStack,
};
use nm_presolve::{presolve, verify_mip_feasible, PresolveConfig, PresolveStatus};
use nm_presolve_ext::{presolve_extended, ExtendedPresolveConfig};

use crate::undo::{project_primal_forward, UndoChain};

/// Monotonically combines two valid dual bounds in `sense` coordinates:
/// `max(old_bound, new_bound)` for `Sense::Min`, `min(old_bound, new_bound)` for `Sense::Max`.
///
/// Ignores `NaN` inputs so numerical noise never corrupts a valid bound.
#[inline]
pub fn merge_dual_bound(sense: Sense, old_bound: f64, new_bound: f64) -> f64 {
    if old_bound.is_nan() {
        return new_bound;
    }
    if new_bound.is_nan() {
        return old_bound;
    }
    match sense {
        Sense::Min => old_bound.max(new_bound),
        Sense::Max => old_bound.min(new_bound),
    }
}

/// Returns `true` if `candidate_obj` is finite and strictly better than `current_obj`
/// for `sense` (or if `current_obj` is not finite).
#[inline]
pub fn is_better_incumbent(sense: Sense, candidate_obj: f64, current_obj: f64) -> bool {
    if !candidate_obj.is_finite() {
        return false;
    }
    if !current_obj.is_finite() {
        return true;
    }
    match sense {
        Sense::Min => candidate_obj < current_obj,
        Sense::Max => candidate_obj > current_obj,
    }
}

/// Returns the worst (trivial) dual bound for `sense` (`-inf` for Min, `+inf` for Max).
#[inline]
pub fn trivial_dual_bound(sense: Sense) -> f64 {
    match sense {
        Sense::Min => f64::NEG_INFINITY,
        Sense::Max => f64::INFINITY,
    }
}

/// Returns the infeasible dual bound for `sense` (`+inf` for Min, `-inf` for Max).
#[inline]
pub fn infeasible_dual_bound(sense: Sense) -> f64 {
    match sense {
        Sense::Min => f64::INFINITY,
        Sense::Max => f64::NEG_INFINITY,
    }
}

/// Converts a canonical minimization bound (used inside `nm-bb-tree`) into `sense` coordinates.
#[inline]
pub fn from_min_sense_bound(min_bound: f64, sense: Sense) -> f64 {
    match sense {
        Sense::Min => min_bound,
        Sense::Max => -min_bound,
    }
}

/// Converts an objective/bound in `sense` coordinates into canonical minimization space.
#[inline]
pub fn to_min_sense_bound(bound: f64, sense: Sense) -> f64 {
    match sense {
        Sense::Min => bound,
        Sense::Max => -bound,
    }
}

/// Counts integer/binary variables whose current domain is not yet fixed (`ub - lb > tol.feas`).
pub fn count_active_integers(mip: &MipProblem, tol: &Tolerances) -> usize {
    let mut count = 0usize;
    for j in 0..mip.n_cols() {
        if mip.var_types[j].is_integral() && (mip.lp.upper[j] - mip.lp.lower[j]) > tol.feas {
            count += 1;
        }
    }
    count
}

/// Presolve engine invoked on the tightened MIP during a root restart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HarvestPresolveMode {
    /// Apply harvested bounds and cuts only, without re-running presolve (identity `UndoStack`).
    None,
    /// Re-run multi-round algebraic presolve (`nm-presolve`).
    Algebraic,
    /// Re-run fused extended presolve (`nm-presolve-ext`: algebraic + probing + clique merge +
    /// binary equivalence aggregation + sparsification + implicit integer detection).
    Extended,
}

/// Configuration for [`apply_harvested_to_mip`] and [`apply_harvested_with_undo`].
#[derive(Debug, Clone)]
pub struct HarvestConfig {
    /// Maximum nonzeros allowed for a harvested global cut to be appended (default `16`).
    pub max_cut_nnz: usize,
    /// Hard cap on total harvested global cuts appended per restart (default `128`).
    pub max_cuts_to_add: usize,
    /// Maximum allowed coefficient dynamism `max|a_j| / min|a_j|` on harvested cuts (default `1e4`).
    pub max_cut_dynamic_range: f64,
    /// Prioritize `CutKind::Conflict` and shorter cuts when truncating to `max_cuts_to_add`.
    pub prefer_conflict_cuts: bool,
    /// Presolve mode applied to the tightened MIP on restart (default `Extended`).
    pub presolve_mode: HarvestPresolveMode,
    /// Algebraic presolve configuration (used when `presolve_mode == Algebraic`).
    pub presolve_config: PresolveConfig,
    /// Extended presolve configuration (used when `presolve_mode == Extended`).
    pub extended_presolve_config: ExtendedPresolveConfig,
    /// Numerical feasibility and integrality tolerances.
    pub tol: Tolerances,
}

impl Default for HarvestConfig {
    fn default() -> Self {
        let mut ext = ExtendedPresolveConfig::default();
        // Fast mid-tree restart budgets: 2 outer fixed-point rounds with tight probing caps.
        ext.max_outer_rounds = 2;
        ext.probing.max_candidates = 500;
        ext.probing.max_total_prop_steps = 250_000;
        ext.probing.max_branch_prop_steps = 15_000;

        Self {
            max_cut_nnz: 16,
            max_cuts_to_add: 128,
            max_cut_dynamic_range: 1e4,
            prefer_conflict_cuts: true,
            presolve_mode: HarvestPresolveMode::Extended,
            presolve_config: PresolveConfig::default(),
            extended_presolve_config: ext,
            tol: Tolerances::default(),
        }
    }
}

/// Verified feasible incumbent stored in the pre-restart MIP coordinate space.
#[derive(Debug, Clone)]
pub struct HarvestedIncumbent {
    pub primal: Vec<f64>,
    pub obj: f64,
}

/// Globally valid knowledge harvested from a B&B pilot search prior to root restart.
#[derive(Debug, Clone)]
pub struct HarvestedKnowledge {
    /// Number of columns in the pre-restart MIP.
    pub n_cols: usize,
    /// Globally valid variable lower bounds (`f64::NEG_INFINITY` if none harvested).
    pub global_lb: Vec<f64>,
    /// Globally valid variable upper bounds (`f64::INFINITY` if none harvested).
    pub global_ub: Vec<f64>,
    /// Globally valid cutting planes and conflict clauses (`!cut.is_local`).
    pub global_cuts: Vec<Cut>,
    /// Best verified feasible incumbent in pre-restart MIP coordinates, if any.
    pub incumbent: Option<HarvestedIncumbent>,
    /// Best proven global dual bound in the pre-restart MIP's optimization `Sense`.
    pub dual_bound: f64,
    /// Optional objective cutoff (in pre-restart MIP `Sense`) used when deriving objective-based
    /// reduced-cost fixings or cutoff conflict cuts.
    ///
    /// When `Some(c)` and tightening proves the restarted subproblem infeasible while a valid
    /// incumbent exists, the proven dual bound is conservatively clamped to `c` rather than
    /// `incumbent.obj`, guaranteeing gap-tolerance cutoffs never overstate the dual bound.
    pub bounds_used_cutoff: Option<f64>,
}

impl HarvestedKnowledge {
    /// Creates an empty `HarvestedKnowledge` container for `n_cols` variables.
    pub fn new(n_cols: usize, sense: Sense) -> Self {
        Self {
            n_cols,
            global_lb: vec![f64::NEG_INFINITY; n_cols],
            global_ub: vec![f64::INFINITY; n_cols],
            global_cuts: Vec::new(),
            incumbent: None,
            dual_bound: trivial_dual_bound(sense),
            bounds_used_cutoff: None,
        }
    }

    /// Initializes `HarvestedKnowledge` sized for `mip`.
    pub fn for_mip(mip: &MipProblem) -> Self {
        Self::new(mip.n_cols(), mip.lp.sense)
    }

    /// Monotonically folds a globally valid bound tightening `(lb, ub)` on `col`.
    /// Returns `true` if either bound strictly tightened.
    pub fn record_bound(&mut self, col: usize, lb: f64, ub: f64) -> bool {
        if col >= self.n_cols {
            return false;
        }
        let mut changed = false;
        if lb.is_finite() && lb > self.global_lb[col] + 1e-12 {
            self.global_lb[col] = lb;
            changed = true;
        }
        if ub.is_finite() && ub < self.global_ub[col] - 1e-12 {
            self.global_ub[col] = ub;
            changed = true;
        }
        changed
    }

    /// Records a cut ONLY if it is globally valid (`!cut.is_local`) and has finite rhs/coeffs.
    /// Returns `true` if accepted into the harvested cut list.
    pub fn record_cut(&mut self, cut: Cut) -> bool {
        if cut.is_local || !cut.rhs.is_finite() {
            return false;
        }
        if cut.indices.len() != cut.coeffs.len() {
            return false;
        }
        if cut.coeffs.iter().any(|c| !c.is_finite()) {
            return false;
        }
        if cut.indices.iter().any(|&idx| (idx as usize) >= self.n_cols) {
            return false;
        }
        self.global_cuts.push(cut);
        true
    }

    /// Validates `primal` strictly against `mip` via `verify_mip_feasible` and installs it as
    /// `self.incumbent` if it is feasible and strictly better than any existing incumbent.
    pub fn record_incumbent(
        &mut self,
        mip: &MipProblem,
        primal: Vec<f64>,
        tol: &Tolerances,
    ) -> bool {
        let mut clean = primal;
        if clean.len() != mip.n_cols() {
            return false;
        }
        for j in 0..clean.len() {
            let v = clean[j];
            if !v.is_finite() {
                return false;
            }
            if mip.var_types[j].is_integral() {
                let r = v.round();
                if (v - r).abs() <= tol.int {
                    clean[j] = r;
                }
            }
            let lo = mip.lp.lower[j];
            let hi = mip.lp.upper[j];
            if lo.is_finite() && clean[j] < lo && lo - clean[j] <= tol.feas {
                clean[j] = lo;
            }
            if hi.is_finite() && clean[j] > hi && clean[j] - hi <= tol.feas {
                clean[j] = hi;
            }
        }

        let Ok(report) = verify_mip_feasible(mip, &clean, tol) else {
            return false;
        };

        let cur_obj = self
            .incumbent
            .as_ref()
            .map(|i| i.obj)
            .unwrap_or_else(|| match mip.lp.sense {
                Sense::Min => f64::INFINITY,
                Sense::Max => f64::NEG_INFINITY,
            });
        if is_better_incumbent(mip.lp.sense, report.obj, cur_obj) {
            self.incumbent = Some(HarvestedIncumbent {
                primal: clean,
                obj: report.obj,
            });
            true
        } else {
            false
        }
    }

    /// Monotonically improves `self.dual_bound` with `candidate` in `sense` coordinates.
    pub fn merge_dual_bound(&mut self, sense: Sense, candidate: f64) {
        self.dual_bound = merge_dual_bound(sense, self.dual_bound, candidate);
    }

    /// Harvests global bounds, global cuts, best incumbent, and dual bound directly from an
    /// `nm_bb_tree::SharedState` (converting canonical minimization bounds to `mip.lp.sense`).
    pub fn harvest_from_shared_state(
        &mut self,
        mip: &MipProblem,
        shared: &SharedState,
        cursor: &mut u64,
        tol: &Tolerances,
    ) {
        let sense = mip.lp.sense;

        // 1. Read atomic global bound table if configured.
        for j in 0..self.n_cols {
            if let Some((lb, ub)) = shared.global_col_bounds(j as u32) {
                self.record_bound(j, lb, ub);
            }
        }

        // 2. Drain global discovery ring buffer (bounds + globally valid cuts).
        let mut drained = Vec::new();
        shared.drain_discoveries(cursor, &mut drained);
        for item in drained {
            match item {
                GlobalDiscovery::BoundTightening { col, lower, upper } => {
                    self.record_bound(col as usize, lower, upper);
                }
                GlobalDiscovery::Cut(cut_arc) => {
                    self.record_cut((*cut_arc).clone());
                }
            }
        }

        // 3. Harvest verified incumbent if better.
        if let Some(best) = shared.best_incumbent() {
            self.record_incumbent(mip, best.primal, tol);
        }

        // 4. Monotonically fold global dual bound.
        let min_dual = shared.global_dual_bound();
        if min_dual.is_finite() {
            let dual_in_sense = from_min_sense_bound(min_dual, sense);
            self.merge_dual_bound(sense, dual_in_sense);
        }
    }

    /// Counts how many previously unfixed integer/binary variables in `mip` become fixed after
    /// intersecting with `self.global_lb` / `self.global_ub`.
    pub fn count_new_integer_fixings(&self, mip: &MipProblem, tol: &Tolerances) -> usize {
        let mut fixed = 0usize;
        let n = self.n_cols.min(mip.n_cols());
        for j in 0..n {
            if !mip.var_types[j].is_integral() {
                continue;
            }
            let orig_lo = mip.lp.lower[j];
            let orig_hi = mip.lp.upper[j];
            if orig_hi - orig_lo <= tol.feas {
                continue;
            }
            let (new_lo, new_ub) = intersect_col_bounds(
                orig_lo,
                orig_hi,
                self.global_lb[j],
                self.global_ub[j],
                true,
                tol,
            );
            if new_lo.is_finite() && new_ub.is_finite() && (new_ub - new_lo) <= tol.feas {
                fixed += 1;
            }
        }
        fixed
    }

    /// Counts short globally valid conflict cuts (`!is_local && kind == Conflict && nnz <= max_nnz`).
    pub fn count_short_global_conflict_cuts(&self, max_nnz: usize) -> usize {
        self.global_cuts
            .iter()
            .filter(|c| !c.is_local && c.kind == CutKind::Conflict && c.nnz() <= max_nnz && c.nnz() > 0)
            .count()
    }
}

/// Statistics collected while applying harvested knowledge and re-presolving.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HarvestApplyStats {
    pub bounds_tightened: usize,
    pub int_vars_fixed: usize,
    pub cuts_accepted: usize,
    pub cuts_rejected_local: usize,
    pub cuts_rejected_nnz: usize,
    pub cuts_rejected_numerical: usize,
    pub cuts_rejected_duplicate: usize,
    pub pre_rows: usize,
    pub pre_cols: usize,
    pub pre_nnz: usize,
    pub post_rows: usize,
    pub post_cols: usize,
    pub post_nnz: usize,
    pub presolve_time_s: f64,
    pub warm_incumbent_preserved_in_reduced: bool,
}

/// Outcome status of [`apply_harvested_to_mip`] / [`apply_harvested_with_undo`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartApplyStatus {
    /// Tightened MIP was re-presolved and is ready for the restarted B&B solve.
    Ready,
    /// Re-presolve eliminated all variables and solved the tightened MIP directly.
    Solved,
    /// Tightened MIP proved infeasible while a verified feasible incumbent already exists
    /// (no strictly better solution exists, proving optimality of the known incumbent).
    OptimalByCutoff,
    /// Tightened MIP proved infeasible and no feasible incumbent exists.
    Infeasible,
    /// Re-presolve reported an unbounded improving ray without proving infeasibility.
    UnboundedOrInfeasible,
}

/// Complete output of applying harvested knowledge and re-presolving a MIP for root restart.
#[derive(Debug, Clone)]
pub struct RestartApplyResult {
    pub status: RestartApplyStatus,
    /// Restarted MIP after bound intersection, global cut insertion, and re-presolve.
    pub restarted_mip: MipProblem,
    /// Single-stage `UndoStack` mapping `cur_mip` space -> `restarted_mip` space.
    pub stage_undo: UndoStack,
    /// Composed multi-stage `UndoChain` (populated by [`apply_harvested_with_undo`]).
    pub composed_undo: Option<UndoChain>,
    /// Verified feasible warm incumbent in `restarted_mip` coordinates, if valid in reduced space.
    pub warm_incumbent_reduced: Option<Vec<f64>>,
    /// Best verified incumbent in pre-restart (`cur_mip`) coordinates (NEVER dropped if valid).
    pub best_incumbent_pre: Option<HarvestedIncumbent>,
    /// Best verified incumbent in original (`orig_mip`) coordinates when outer undo was supplied.
    pub best_incumbent_orig: Option<(Vec<f64>, f64)>,
    /// Monotonically preserved dual bound in the problem's optimization `Sense`.
    pub dual_bound: f64,
    /// Per-column implicit integer flags aligned with `restarted_mip`.
    pub impl_int: Vec<bool>,
    /// Detailed bound, cut, and re-presolve statistics.
    pub stats: HarvestApplyStats,
}

/// Applies harvested global bounds, globally valid short cuts, and verified incumbent to `mip`,
/// re-applies presolve according to `config.presolve_mode`, and preserves dual-bound monotonicity
/// and incumbent soundness.
pub fn apply_harvested_to_mip(
    mip: &MipProblem,
    knowledge: &HarvestedKnowledge,
    config: &HarvestConfig,
) -> Result<RestartApplyResult, CoreError> {
    mip.validate()?;
    let n = mip.n_cols();
    if knowledge.n_cols != n
        || knowledge.global_lb.len() != n
        || knowledge.global_ub.len() != n
    {
        return Err(CoreError::DimensionMismatch {
            context: "apply_harvested_to_mip knowledge dimensions",
            expected: n,
            actual: knowledge.n_cols,
        });
    }

    let sense = mip.lp.sense;
    let tol = config.tol;
    let mut stats = HarvestApplyStats {
        pre_rows: mip.n_rows(),
        pre_cols: n,
        pre_nnz: mip.nnz(),
        ..HarvestApplyStats::default()
    };

    // Validate any carried incumbent strictly against `mip` so an invalid vector never enters.
    let mut best_inc_pre: Option<HarvestedIncumbent> = None;
    if let Some(ref inc) = knowledge.incumbent {
        let mut clean = inc.primal.clone();
        if clean.len() == n && sanitize_and_check_mip(mip, &mut clean, &tol) {
            let exact_obj = mip.lp.eval_obj(&clean);
            best_inc_pre = Some(HarvestedIncumbent {
                primal: clean,
                obj: exact_obj,
            });
        }
    }

    let mut dual_bound = knowledge.dual_bound;
    if dual_bound.is_nan() {
        dual_bound = trivial_dual_bound(sense);
    }

    // Step 1: Strictly intersect `[global_lb, global_ub]` with `[orig_lo, orig_hi]` and check
    // domain feasibility.
    let mut tightened = mip.clone();
    tightened.lp.csr = None;

    for j in 0..n {
        let orig_lo = tightened.lp.lower[j];
        let orig_hi = tightened.lp.upper[j];
        let is_int = tightened.var_types[j].is_integral();
        let was_fixed = orig_lo.is_finite() && orig_hi.is_finite() && (orig_hi - orig_lo) <= tol.feas;

        let (mut new_lo, mut new_hi) = intersect_col_bounds(
            orig_lo,
            orig_hi,
            knowledge.global_lb[j],
            knowledge.global_ub[j],
            is_int,
            &tol,
        );

        if new_lo > new_hi + tol.feas {
            return Ok(make_infeasible_or_cutoff_result(
                tightened,
                best_inc_pre,
                dual_bound,
                knowledge.bounds_used_cutoff,
                stats,
            ));
        }

        if new_lo > new_hi {
            // Tiny floating-point overlap within tol.feas: collapse cleanly.
            let mid = 0.5 * (new_lo + new_hi);
            if is_int {
                let r = mid.round();
                if r >= new_lo - tol.int && r <= new_hi + tol.int {
                    new_lo = r;
                    new_hi = r;
                } else {
                    return Ok(make_infeasible_or_cutoff_result(
                        tightened,
                        best_inc_pre,
                        dual_bound,
                        knowledge.bounds_used_cutoff,
                        stats,
                    ));
                }
            } else {
                new_lo = mid;
                new_hi = mid;
            }
        }

        if new_lo > orig_lo + 1e-12 || new_hi < orig_hi - 1e-12 {
            stats.bounds_tightened += 1;
            if is_int && !was_fixed && new_lo.is_finite() && new_hi.is_finite() && (new_hi - new_lo) <= tol.feas {
                stats.int_vars_fixed += 1;
            }
        }
        tightened.lp.lower[j] = new_lo;
        tightened.lp.upper[j] = new_hi;
    }

    // Step 2: Filter, canonicalize, deduplicate, and append globally valid short cuts.
    let mut accepted_cuts: Vec<Cut> = Vec::new();
    let mut empty_cut_infeasible = false;

    for raw_cut in &knowledge.global_cuts {
        if raw_cut.is_local {
            stats.cuts_rejected_local += 1;
            continue;
        }
        if raw_cut.indices.len() != raw_cut.coeffs.len()
            || !raw_cut.rhs.is_finite()
            || raw_cut.sense == RowSense::Range
        {
            stats.cuts_rejected_numerical += 1;
            continue;
        }
        if raw_cut.indices.iter().any(|&idx| (idx as usize) >= n)
            || raw_cut.coeffs.iter().any(|c| !c.is_finite())
        {
            stats.cuts_rejected_numerical += 1;
            continue;
        }

        let mut c = raw_cut.clone();
        c.canonicalize(tol.zero);

        if c.nnz() == 0 {
            let violated = match c.sense {
                RowSense::Le => 0.0 > c.rhs + tol.feas,
                RowSense::Ge => 0.0 < c.rhs - tol.feas,
                RowSense::Eq => c.rhs.abs() > tol.feas,
                RowSense::Range => false,
            };
            if violated {
                empty_cut_infeasible = true;
                break;
            }
            continue;
        }

        if c.nnz() > config.max_cut_nnz {
            stats.cuts_rejected_nnz += 1;
            continue;
        }

        let dr = c.dynamic_range();
        if !dr.is_finite() || dr > config.max_cut_dynamic_range || c.norm_l2 <= tol.zero {
            stats.cuts_rejected_numerical += 1;
            continue;
        }

        if c.sense == RowSense::Ge {
            c.to_le();
        }
        accepted_cuts.push(c);
    }

    if empty_cut_infeasible {
        return Ok(make_infeasible_or_cutoff_result(
            tightened,
            best_inc_pre,
            dual_bound,
            knowledge.bounds_used_cutoff,
            stats,
        ));
    }

    // Prioritize conflict cuts and shortest cuts first, then deduplicate near-parallel copies.
    accepted_cuts.sort_by(|a, b| {
        if config.prefer_conflict_cuts {
            let a_conf = a.kind == CutKind::Conflict;
            let b_conf = b.kind == CutKind::Conflict;
            if a_conf != b_conf {
                return b_conf.cmp(&a_conf);
            }
        }
        a.nnz()
            .cmp(&b.nnz())
            .then_with(|| a.indices.cmp(&b.indices))
    });

    let mut deduped: Vec<Cut> = Vec::with_capacity(accepted_cuts.len().min(config.max_cuts_to_add));
    for cand in accepted_cuts {
        if deduped.len() >= config.max_cuts_to_add {
            break;
        }
        let is_dup = deduped.iter().any(|existing| {
            existing.sense == cand.sense
                && existing.indices == cand.indices
                && existing.parallelism(&cand) >= 1.0 - 1e-9
                && cuts_have_same_direction_and_rhs(existing, &cand, 1e-7)
        });
        if is_dup {
            stats.cuts_rejected_duplicate += 1;
            continue;
        }
        deduped.push(cand);
    }

    stats.cuts_accepted = deduped.len();
    if !deduped.is_empty() {
        append_cuts_to_mip(&mut tightened, &deduped)?;
    }

    // Step 3: Re-apply presolve (`None`, `Algebraic`, or `Extended`).
    let t_pre = Instant::now();
    let (pre_status, restarted_mip, stage_undo, impl_int) = match config.presolve_mode {
        HarvestPresolveMode::None => {
            let undo = UndoStack::new(tightened.n_cols(), tightened.n_rows());
            let impl_int = vec![false; tightened.n_cols()];
            let st = if tightened.n_cols() == 0 && tightened.n_rows() == 0 {
                PresolveStatus::Solved
            } else {
                PresolveStatus::Reduced
            };
            (st, tightened, undo, impl_int)
        }
        HarvestPresolveMode::Algebraic => {
            let res = presolve(&tightened, &config.presolve_config)?;
            let impl_int = vec![false; res.reduced.n_cols()];
            (res.status, res.reduced, res.undo, impl_int)
        }
        HarvestPresolveMode::Extended => {
            let res = presolve_extended(&tightened, &config.extended_presolve_config)?;
            (res.status, res.reduced, res.undo, res.impl_int)
        }
    };
    stats.presolve_time_s = t_pre.elapsed().as_secs_f64();
    stats.post_rows = restarted_mip.n_rows();
    stats.post_cols = restarted_mip.n_cols();
    stats.post_nnz = restarted_mip.nnz();

    match pre_status {
        PresolveStatus::Infeasible => Ok(make_infeasible_or_cutoff_result(
            restarted_mip,
            best_inc_pre,
            dual_bound,
            knowledge.bounds_used_cutoff,
            stats,
        )),
        PresolveStatus::UnboundedOrInfeasible => Ok(RestartApplyResult {
            status: RestartApplyStatus::UnboundedOrInfeasible,
            restarted_mip,
            stage_undo,
            composed_undo: None,
            warm_incumbent_reduced: None,
            best_incumbent_pre: best_inc_pre,
            best_incumbent_orig: None,
            dual_bound,
            impl_int,
            stats,
        }),
        PresolveStatus::Solved => {
            // Re-presolve eliminated all variables and solved the tightened MIP directly.
            let mut solved_primal = stage_undo.uncrush_primal(&[])?;
            let solved_valid = sanitize_and_check_mip(mip, &mut solved_primal, &tol);
            let solved_obj = if solved_valid {
                mip.lp.eval_obj(&solved_primal)
            } else {
                restarted_mip.lp.obj_offset + stage_undo.total_obj_shift()
            };

            if solved_valid {
                let cur_obj = best_inc_pre
                    .as_ref()
                    .map(|i| i.obj)
                    .unwrap_or_else(|| match sense {
                        Sense::Min => f64::INFINITY,
                        Sense::Max => f64::NEG_INFINITY,
                    });
                if is_better_incumbent(sense, solved_obj, cur_obj) {
                    best_inc_pre = Some(HarvestedIncumbent {
                        primal: solved_primal,
                        obj: solved_obj,
                    });
                }
            }

            // Valid global dual bound across both tightened subproblem (solved_obj) and any
            // cutoff-excluded region (cutoff).
            let valid_restarted_dual = match knowledge.bounds_used_cutoff {
                Some(cutoff) if cutoff.is_finite() => match sense {
                    Sense::Min => cutoff.min(solved_obj),
                    Sense::Max => cutoff.max(solved_obj),
                },
                _ => solved_obj,
            };
            dual_bound = merge_dual_bound(sense, dual_bound, valid_restarted_dual);

            Ok(RestartApplyResult {
                status: RestartApplyStatus::Solved,
                restarted_mip,
                stage_undo,
                composed_undo: None,
                warm_incumbent_reduced: Some(Vec::new()),
                best_incumbent_pre: best_inc_pre,
                best_incumbent_orig: None,
                dual_bound,
                impl_int,
                stats,
            })
        }
        PresolveStatus::Reduced => {
            // Project known valid incumbent forward into restarted_mip space and verify it!
            let warm_incumbent_reduced = if let Some(ref inc) = best_inc_pre {
                if let Ok(mut cand) =
                    project_primal_forward(&stage_undo, &inc.primal, restarted_mip.n_cols())
                {
                    if sanitize_and_check_mip(&restarted_mip, &mut cand, &tol) {
                        // Also confirm uncrushing cand stays feasible and does not worsen obj
                        // beyond tolerance.
                        let cand_obj =
                            restarted_mip.lp.eval_obj(&cand) + stage_undo.total_obj_shift();
                        let obj_tol = 1e-6 * (1.0 + inc.obj.abs().max(cand_obj.abs()));
                        let obj_ok = match sense {
                            Sense::Min => cand_obj <= inc.obj + obj_tol,
                            Sense::Max => cand_obj >= inc.obj - obj_tol,
                        };
                        if obj_ok {
                            stats.warm_incumbent_preserved_in_reduced = true;
                            Some(cand)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };

            Ok(RestartApplyResult {
                status: RestartApplyStatus::Ready,
                restarted_mip,
                stage_undo,
                composed_undo: None,
                warm_incumbent_reduced,
                best_incumbent_pre: best_inc_pre,
                best_incumbent_orig: None,
                dual_bound,
                impl_int,
                stats,
            })
        }
    }
}

/// Applies harvested knowledge to `cur_mip`, composes the resulting `UndoStack` cleanly onto
/// `outer_undo`, and uncrushes/verifies any best incumbent back to `orig_mip`.
///
/// `knowledge.dual_bound` and `knowledge.bounds_used_cutoff` are interpreted in `orig_mip`
/// objective coordinates (including `outer_undo.total_obj_shift()`), and the returned
/// `RestartApplyResult::dual_bound` is guaranteed to be in `orig_mip` coordinates.
pub fn apply_harvested_with_undo(
    orig_mip: &MipProblem,
    cur_mip: &MipProblem,
    outer_undo: &UndoChain,
    knowledge: &HarvestedKnowledge,
    config: &HarvestConfig,
) -> Result<RestartApplyResult, CoreError> {
    let outer_shift = outer_undo.total_obj_shift();
    let mut res = if outer_shift != 0.0 {
        // Translate `orig_mip`-space dual bound and cutoff into `cur_mip` coordinates before
        // running `apply_harvested_to_mip`, then shift `res.dual_bound` back to `orig_mip` space.
        let mut cur_knowledge = knowledge.clone();
        if cur_knowledge.dual_bound.is_finite() {
            cur_knowledge.dual_bound -= outer_shift;
        }
        cur_knowledge.bounds_used_cutoff = cur_knowledge
            .bounds_used_cutoff
            .map(|c| if c.is_finite() { c - outer_shift } else { c });
        let mut inner_res = apply_harvested_to_mip(cur_mip, &cur_knowledge, config)?;
        if inner_res.dual_bound.is_finite() {
            inner_res.dual_bound += outer_shift;
        }
        inner_res.dual_bound = merge_dual_bound(
            orig_mip.lp.sense,
            knowledge.dual_bound,
            inner_res.dual_bound,
        );
        inner_res
    } else {
        apply_harvested_to_mip(cur_mip, knowledge, config)?
    };

    let mut composed = outer_undo.clone();
    if matches!(
        res.status,
        RestartApplyStatus::Ready | RestartApplyStatus::Solved
    ) {
        composed.push_stage(res.stage_undo.clone());
    }

    // Verify and preserve original-space incumbent if we have a pre-restart incumbent.
    let mut best_orig: Option<(Vec<f64>, f64)> = None;
    if let Some(ref pre_inc) = res.best_incumbent_pre {
        if let Ok(pair) = outer_undo.uncrush_and_verify(orig_mip, &pre_inc.primal, &config.tol) {
            best_orig = Some(pair);
        }
    }

    // If re-presolve solved directly, also verify uncrushing `&[]` through the full composed chain.
    if res.status == RestartApplyStatus::Solved {
        if let Ok((x_orig, obj_orig)) = composed.uncrush_and_verify(orig_mip, &[], &config.tol) {
            let replace = match &best_orig {
                None => true,
                Some((_, cur_obj)) => is_better_incumbent(orig_mip.lp.sense, obj_orig, *cur_obj),
            };
            if replace {
                best_orig = Some((x_orig, obj_orig));
            }
        }
    }

    // Guard against floating-point noise pushing dual_bound across a verified incumbent.
    if let Some((_, orig_obj)) = best_orig {
        if orig_obj.is_finite() && res.dual_bound.is_finite() {
            res.dual_bound = match orig_mip.lp.sense {
                Sense::Min => res.dual_bound.min(orig_obj),
                Sense::Max => res.dual_bound.max(orig_obj),
            };
        }
    }

    res.composed_undo = Some(composed);
    res.best_incumbent_orig = best_orig;
    Ok(res)
}

fn make_infeasible_or_cutoff_result(
    mip: MipProblem,
    best_inc_pre: Option<HarvestedIncumbent>,
    old_dual_bound: f64,
    bounds_used_cutoff: Option<f64>,
    mut stats: HarvestApplyStats,
) -> RestartApplyResult {
    let sense = mip.lp.sense;
    let n_cols = mip.n_cols();
    let n_rows = mip.n_rows();
    stats.post_rows = n_rows;
    stats.post_cols = n_cols;
    stats.post_nnz = mip.nnz();

    let (status, dual_bound) = match &best_inc_pre {
        Some(inc) => {
            let proven = match bounds_used_cutoff {
                Some(cutoff) if cutoff.is_finite() => cutoff,
                _ => inc.obj,
            };
            (
                RestartApplyStatus::OptimalByCutoff,
                merge_dual_bound(sense, old_dual_bound, proven),
            )
        }
        None => (
            RestartApplyStatus::Infeasible,
            merge_dual_bound(sense, old_dual_bound, infeasible_dual_bound(sense)),
        ),
    };

    RestartApplyResult {
        status,
        restarted_mip: mip,
        stage_undo: UndoStack::new(n_cols, n_rows),
        composed_undo: None,
        warm_incumbent_reduced: None,
        best_incumbent_pre: best_inc_pre,
        best_incumbent_orig: None,
        dual_bound,
        impl_int: vec![false; n_cols],
        stats,
    }
}

/// Strictly intersects `[orig_lo, orig_hi]` with `[harv_lo, harv_hi]` and safely rounds
/// finite integer bounds.
#[inline]
fn intersect_col_bounds(
    orig_lo: f64,
    orig_hi: f64,
    harv_lo: f64,
    harv_hi: f64,
    is_int: bool,
    tol: &Tolerances,
) -> (f64, f64) {
    let mut lo = orig_lo;
    let mut hi = orig_hi;
    if !harv_lo.is_nan() && harv_lo > lo {
        lo = harv_lo;
    }
    if !harv_hi.is_nan() && harv_hi < hi {
        hi = harv_hi;
    }
    if is_int {
        if lo.is_finite() {
            let r = (lo - tol.int).ceil();
            if r > lo {
                lo = r;
            }
        }
        if hi.is_finite() {
            let r = (hi + tol.int).floor();
            if r < hi {
                hi = r;
            }
        }
    }
    (lo, hi)
}

fn sanitize_and_check_mip(mip: &MipProblem, x: &mut [f64], tol: &Tolerances) -> bool {
    if x.len() != mip.n_cols() {
        return false;
    }
    for j in 0..x.len() {
        let v = x[j];
        if !v.is_finite() {
            return false;
        }
        if mip.var_types[j].is_integral() {
            let r = v.round();
            if (v - r).abs() <= tol.int {
                x[j] = r;
            }
        }
        let lo = mip.lp.lower[j];
        let hi = mip.lp.upper[j];
        if lo.is_finite() && x[j] < lo && lo - x[j] <= tol.feas {
            x[j] = lo;
        }
        if hi.is_finite() && x[j] > hi && x[j] - hi <= tol.feas {
            x[j] = hi;
        }
    }
    verify_mip_feasible(mip, x, tol).is_ok()
}

fn cuts_have_same_direction_and_rhs(a: &Cut, b: &Cut, tol: f64) -> bool {
    if a.coeffs.is_empty() || b.coeffs.is_empty() || a.norm_l2 <= 0.0 || b.norm_l2 <= 0.0 {
        return false;
    }
    let scale_a = 1.0 / a.norm_l2;
    let scale_b = 1.0 / b.norm_l2;
    // Check same orientation (positive dot product) for Le cuts.
    let mut dot = 0.0;
    for (va, vb) in a.coeffs.iter().zip(b.coeffs.iter()) {
        dot += (va * scale_a) * (vb * scale_b);
    }
    if a.sense == RowSense::Le && dot < 0.0 {
        return false;
    }
    let sign = if dot < 0.0 { -1.0 } else { 1.0 };
    let rhs_a = a.rhs * scale_a;
    let rhs_b = sign * b.rhs * scale_b;
    (rhs_a - rhs_b).abs() <= tol * (1.0 + rhs_a.abs().max(rhs_b.abs()))
}

/// Appends canonicalized cuts as new rows of `mip` in CSC form and clears any cached CSR.
pub(crate) fn append_cuts_to_mip(mip: &mut MipProblem, cuts: &[Cut]) -> Result<(), CoreError> {
    if cuts.is_empty() {
        return Ok(());
    }
    let old_m = mip.n_rows();
    let n = mip.n_cols();
    let new_m = old_m + cuts.len();
    let extra_nnz: usize = cuts.iter().map(Cut::nnz).sum();

    let mut triplets = Vec::with_capacity(mip.nnz() + extra_nnz);
    for j in 0..n {
        let (rows, vals) = mip.lp.csc.col(j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            triplets.push(Triplet::new(r, j as u32, v));
        }
    }

    let has_row_names = !mip.lp.row_names.is_empty();
    for (offset, cut) in cuts.iter().enumerate() {
        let row_idx = (old_m + offset) as u32;
        for (&col, &val) in cut.indices.iter().zip(cut.coeffs.iter()) {
            triplets.push(Triplet::new(row_idx, col, val));
        }
        mip.lp.row_sense.push(cut.sense);
        mip.lp.rhs.push(cut.rhs);
        mip.lp.range_val.push(0.0);
        if has_row_names {
            mip.lp.row_names.push(format!("restart_cut_{offset}"));
        }
    }

    mip.lp.csc = CscMatrix::from_triplets(new_m, n, &triplets)?;
    mip.lp.csr = None;
    Ok(())
}
