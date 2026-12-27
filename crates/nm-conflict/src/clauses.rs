//! Two-Watched-Literal (2WL) conflict clause store, binary implication fast-path,
//! clause activity/LBD aging with trail-locked database cleanup, and binary clique store.

use nm_core::{Cut, CutKind, RowSense, VarType};

use crate::trail::{BoundLit, Reason, TightenStatus, Trail};

/// Stable handle referencing a clause in [`ClauseStore`].
pub type ClauseId = u32;

/// A learned conflict clause representing the disjunction `lits[0] OR lits[1] OR ... OR lits[k-1]`.
///
/// For active clauses of length `>= 3`, `lits[0]` and `lits[1]` are the two watched literals.
/// For 1-UIP asserting clauses, `lits[0]` is the unique current-level literal and `lits[1]`
/// (if present) is a literal at the backjump level.
#[derive(Debug, Clone)]
pub struct Clause {
    pub lits: Vec<BoundLit>,
    /// Literal Block Distance (distinct nonzero decision levels at learning time).
    pub lbd: u32,
    /// Decaying activity score bumped when the clause participates in conflict analysis.
    pub activity: f64,
    /// Age counter incremented on database reduction passes when unused.
    pub age: u32,
    /// True if all contributing bounds/constraints are valid at the root node.
    pub is_global: bool,
    /// True if this clause is a glue or binary clause protected from routine deletion.
    pub is_protected: bool,
    /// True if this slot has been reclaimed by database cleanup.
    pub deleted: bool,
}

impl Clause {
    /// Creates a new active clause.
    pub fn new(lits: Vec<BoundLit>, lbd: u32, is_global: bool, glue_lbd: u32) -> Self {
        let is_protected = lits.len() <= 2 || lbd <= glue_lbd;
        Self {
            lits,
            lbd,
            activity: 0.0,
            age: 0,
            is_global,
            is_protected,
            deleted: false,
        }
    }

    /// Number of literals in the clause.
    #[inline]
    pub fn len(&self) -> usize {
        self.lits.len()
    }

    /// Returns true if the clause has no literals (contradiction).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lits.is_empty()
    }

    /// Evaluates whether a concrete primal solution `x` satisfies at least one literal
    /// of this clause within tolerance `tol`.
    pub fn is_satisfied_by_point(&self, x: &[f64], var_types: &[VarType], tol: f64) -> bool {
        self.lits.iter().any(|&lit| {
            let v = lit.var as usize;
            lit.is_satisfied_by_point(x[v], var_types[v], tol)
        })
    }

    /// Converts a pure-binary conflict clause into an exact linear [`nm_core::Cut`]
    /// (`CutKind::Conflict`, `RowSense::Le`).
    ///
    /// Returns `None` if the clause is empty or contains any non-binary variable/literal.
    ///
    /// # Formula
    /// A disjunction of binary literals `L_1 OR ... OR L_k` is equivalent to:
    /// `sum_{x_j >= 1} x_j + sum_{x_j <= 0} (1 - x_j) >= 1`
    /// Rearranged into canonical `<=` form:
    /// `sum_{x_j <= 0} x_j - sum_{x_j >= 1} x_j <= n_neg - 1`
    /// where `n_neg` is the number of `x_j <= 0` literals.
    pub fn to_cut(&self, var_types: &[VarType]) -> Option<Cut> {
        if self.lits.is_empty() {
            return None;
        }
        let mut indices = Vec::with_capacity(self.lits.len());
        let mut coeffs = Vec::with_capacity(self.lits.len());
        let mut n_neg = 0usize;

        for &lit in &self.lits {
            let v = lit.var as usize;
            if v >= var_types.len() || !lit.is_binary_lit(var_types[v]) {
                return None;
            }
            indices.push(lit.var);
            if lit.is_lower {
                // x_j >= 1 contributes -x_j to the <= LHS.
                coeffs.push(-1.0);
            } else {
                // x_j <= 0 contributes +x_j to the <= LHS and +1 to n_neg.
                coeffs.push(1.0);
                n_neg += 1;
            }
        }

        let rhs = (n_neg as f64) - 1.0;
        let mut cut = Cut::new(indices, coeffs, rhs, RowSense::Le, CutKind::Conflict);
        cut.is_local = !self.is_global;
        cut.canonicalize(1e-12);
        Some(cut)
    }
}

/// Configuration knobs for [`ClauseStore`] aging and database cleanup.
#[derive(Debug, Clone, Copy)]
pub struct ClauseStoreConfig {
    /// Target soft maximum number of active non-protected learned clauses before reduction.
    pub max_learned_clauses: usize,
    /// Hard cap on total active clauses (even after keeping protected clauses) when cleaning.
    pub hard_clause_limit: usize,
    /// Clauses with `lbd <= glue_lbd` are marked protected ("glue clauses").
    pub glue_lbd: u32,
    /// Activity decay factor per conflict (e.g. `0.999`).
    pub clause_decay: f64,
    /// Fraction of unprotected clauses to remove during [`ClauseStore::reduce_db`] (in `(0, 1)`).
    pub reduce_fraction: f64,
}

impl Default for ClauseStoreConfig {
    fn default() -> Self {
        Self {
            max_learned_clauses: 4_000,
            hard_clause_limit: 20_000,
            glue_lbd: 2,
            clause_decay: 0.999,
            reduce_fraction: 0.5,
        }
    }
}

/// Runtime statistics tracked by [`ClauseStore`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ClauseStats {
    pub clauses_added: u64,
    pub binary_clauses_added: u64,
    pub clauses_deleted: u64,
    pub reductions: u64,
    pub clause_propagations: u64,
    pub binary_propagations: u64,
    pub clause_conflicts: u64,
}

/// Direct implication entry for the binary clause (`len == 2`) fast-path.
///
/// Stored in `bin_on_lower[v]` when the triggering literal is `x_v <= trigger_bound`
/// (falsified when `l[v]` increases), and in `bin_on_upper[v]` when the triggering
/// literal is `x_v >= trigger_bound` (falsified when `u[v]` decreases).
#[derive(Debug, Clone, Copy)]
struct BinaryWatch {
    clause_id: ClauseId,
    trigger_bound: f64,
    implied: BoundLit,
}

/// 2WL watch entry for general clauses (`len >= 3`).
///
/// Inline `watched_bound` and `blocker` allow skipping non-falsified watches and
/// already-satisfied clauses without touching the main clause vector.
#[derive(Debug, Clone, Copy)]
struct WatchEntry {
    clause_id: ClauseId,
    watched_bound: f64,
    blocker: BoundLit,
}

/// Outcome of propagating a single trail change through [`ClauseStore`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClausePropStatus {
    /// Propagation completed without conflict.
    Ok,
    /// All literals of `clause_id` are falsified under the current trail domain.
    Conflict { clause_id: ClauseId },
}

/// Result of inserting a new clause into [`ClauseStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddClauseResult {
    /// Clause was simplified to a tautology (always satisfied); not stored.
    Tautology,
    /// Empty clause (global contradiction).
    Empty,
    /// Single-literal clause (unit / global bound tightening); not stored in watch lists.
    Unit(ClauseId),
    /// Stored as a binary clause (direct implication fast-path) or 2WL clause.
    Stored(ClauseId),
}

/// Two-Watched-Literal (2WL) clause store with direct binary implication lists,
/// LBD/activity aging, and trail-locked database cleanup.
#[derive(Debug, Clone)]
pub struct ClauseStore {
    n_vars: usize,
    config: ClauseStoreConfig,
    clauses: Vec<Clause>,
    free_ids: Vec<ClauseId>,
    active_count: usize,
    active_unprotected: usize,
    /// Binary fast-path: triggered when `lower[v]` increases (trigger literal is `!is_lower`).
    bin_on_lower: Vec<Vec<BinaryWatch>>,
    /// Binary fast-path: triggered when `upper[v]` decreases (trigger literal is `is_lower`).
    bin_on_upper: Vec<Vec<BinaryWatch>>,
    /// General 2WL watches: triggered when `lower[v]` increases (watched literal is `!is_lower`).
    watches_on_lower: Vec<Vec<WatchEntry>>,
    /// General 2WL watches: triggered when `upper[v]` decreases (watched literal is `is_lower`).
    watches_on_upper: Vec<Vec<WatchEntry>>,
    /// Current clause activity increment (grows by `1 / clause_decay` on each conflict).
    clause_inc: f64,
    /// Reusable lock bitset for `reduce_db`.
    locked_scratch: Vec<bool>,
    pub stats: ClauseStats,
}

impl ClauseStore {
    /// Creates an empty clause store for `n_vars` variables.
    pub fn new(n_vars: usize, config: ClauseStoreConfig) -> Self {
        Self {
            n_vars,
            config,
            clauses: Vec::new(),
            free_ids: Vec::new(),
            active_count: 0,
            active_unprotected: 0,
            bin_on_lower: vec![Vec::new(); n_vars],
            bin_on_upper: vec![Vec::new(); n_vars],
            watches_on_lower: vec![Vec::new(); n_vars],
            watches_on_upper: vec![Vec::new(); n_vars],
            clause_inc: 1.0,
            locked_scratch: Vec::new(),
            stats: ClauseStats::default(),
        }
    }

    /// Number of active (non-deleted) clauses currently stored.
    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Number of active unprotected learned clauses.
    #[inline]
    pub fn active_unprotected_count(&self) -> usize {
        self.active_unprotected
    }

    /// Total clause slots allocated (including recycled slots).
    #[inline]
    pub fn capacity_slots(&self) -> usize {
        self.clauses.len()
    }

    /// Returns a reference to clause `id`.
    #[inline]
    pub fn clause(&self, id: ClauseId) -> &Clause {
        &self.clauses[id as usize]
    }

    /// Iterates over all active `(ClauseId, &Clause)` pairs.
    pub fn active_clauses(&self) -> impl Iterator<Item = (ClauseId, &Clause)> {
        self.clauses
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.deleted)
            .map(|(i, c)| (i as ClauseId, c))
    }

    /// Returns true if the store has exceeded `max_learned_clauses` and should run `reduce_db`.
    #[inline]
    pub fn needs_reduction(&self) -> bool {
        self.active_unprotected > self.config.max_learned_clauses
            || self.active_count > self.config.hard_clause_limit
    }

    /// Bumps the activity of `clause_id` (called when used in conflict analysis).
    pub fn bump_activity(&mut self, clause_id: ClauseId) {
        let c = &mut self.clauses[clause_id as usize];
        if c.deleted {
            return;
        }
        c.activity += self.clause_inc;
        c.age = 0;
        if c.activity > 1e100 {
            for cl in &mut self.clauses {
                cl.activity *= 1e-100;
            }
            self.clause_inc *= 1e-100;
        }
    }

    /// Advances the clause activity decay schedule after each conflict.
    #[inline]
    pub fn decay_activities(&mut self) {
        self.clause_inc /= self.config.clause_decay;
        if self.clause_inc > 1e100 {
            for cl in &mut self.clauses {
                cl.activity *= 1e-100;
            }
            self.clause_inc *= 1e-100;
        }
    }

    /// Simplifies a raw literal slice in-place by merging duplicate `(var, is_lower)`
    /// entries (keeping the weaker disjunction literal) and detecting tautologies.
    ///
    /// Preserves the position of `lits[0]` and `lits[1]` whenever possible so 1-UIP
    /// watched positions remain intact.
    ///
    /// Returns `true` if the clause is a tautology (always satisfied).
    pub fn simplify_literals(lits: &mut Vec<BoundLit>, var_types: &[VarType]) -> bool {
        if lits.len() <= 1 {
            return false;
        }
        // Merge duplicate (var, is_lower) keeping the weaker clause literal:
        // - For is_lower == true  (x >= b1 OR x >= b2): weaker is min(b1, b2).
        // - For is_lower == false (x <= b1 OR x <= b2): weaker is max(b1, b2).
        let mut out: Vec<BoundLit> = Vec::with_capacity(lits.len());
        for &lit in lits.iter() {
            if let Some(existing) = out
                .iter_mut()
                .find(|e| e.var == lit.var && e.is_lower == lit.is_lower)
            {
                if lit.is_lower {
                    existing.bound = existing.bound.min(lit.bound);
                } else {
                    existing.bound = existing.bound.max(lit.bound);
                }
            } else {
                out.push(lit);
            }
        }

        // Check for tautology on opposite sides of the same variable:
        // - Integral:   (x <= b_u) OR (x >= b_l) is tautology iff b_l <= b_u + 1.0.
        // - Continuous: (x < b_u)  OR (x > b_l)  is tautology iff b_l < b_u (strictly).
        for i in 0..out.len() {
            for j in (i + 1)..out.len() {
                if out[i].var == out[j].var && out[i].is_lower != out[j].is_lower {
                    let (b_l, b_u) = if out[i].is_lower {
                        (out[i].bound, out[j].bound)
                    } else {
                        (out[j].bound, out[i].bound)
                    };
                    let vt = var_types[out[i].var as usize];
                    let is_taut = if vt.is_integral() {
                        b_l <= b_u + 1.0 + 1e-9
                    } else {
                        b_l < b_u
                    };
                    if is_taut {
                        lits.clear();
                        return true;
                    }
                }
            }
        }

        *lits = out;
        false
    }

    /// Adds a conflict clause to the store and attaches binary fast-path or 2WL watches.
    ///
    /// Expects `lits[0]` and `lits[1]` (for `len >= 2`) to be the desired watched literals
    /// (for a 1-UIP asserting clause, `lits[0]` is the 1-UIP and `lits[1]` is at backjump level).
    pub fn add_clause(
        &mut self,
        mut lits: Vec<BoundLit>,
        lbd: u32,
        is_global: bool,
        var_types: &[VarType],
    ) -> AddClauseResult {
        if Self::simplify_literals(&mut lits, var_types) {
            return AddClauseResult::Tautology;
        }
        if lits.is_empty() {
            return AddClauseResult::Empty;
        }
        for lit in &lits {
            debug_assert!(
                (lit.var as usize) < self.n_vars,
                "clause literal var out of range"
            );
        }

        let len = lits.len();
        let mut clause = Clause::new(lits, lbd, is_global, self.config.glue_lbd);
        clause.activity = self.clause_inc;

        let cid = if let Some(free_id) = self.free_ids.pop() {
            self.clauses[free_id as usize] = clause;
            free_id
        } else {
            let id = self.clauses.len() as ClauseId;
            self.clauses.push(clause);
            id
        };

        self.active_count += 1;
        if !self.clauses[cid as usize].is_protected {
            self.active_unprotected += 1;
        }
        self.stats.clauses_added += 1;

        if len == 1 {
            return AddClauseResult::Unit(cid);
        }

        if len == 2 {
            self.stats.binary_clauses_added += 1;
            let l0 = self.clauses[cid as usize].lits[0];
            let l1 = self.clauses[cid as usize].lits[1];
            self.attach_binary_watch(cid, l0, l1);
            self.attach_binary_watch(cid, l1, l0);
        } else {
            let l0 = self.clauses[cid as usize].lits[0];
            let l1 = self.clauses[cid as usize].lits[1];
            self.attach_watch(cid, l0, l1);
            self.attach_watch(cid, l1, l0);
        }

        AddClauseResult::Stored(cid)
    }

    #[inline]
    fn attach_binary_watch(&mut self, clause_id: ClauseId, trigger: BoundLit, implied: BoundLit) {
        let bw = BinaryWatch {
            clause_id,
            trigger_bound: trigger.bound,
            implied,
        };
        if trigger.is_lower {
            // Trigger literal is x >= b (or x > b); falsified when upper[v] decreases.
            self.bin_on_upper[trigger.var as usize].push(bw);
        } else {
            // Trigger literal is x <= b (or x < b); falsified when lower[v] increases.
            self.bin_on_lower[trigger.var as usize].push(bw);
        }
    }

    #[inline]
    fn attach_watch(&mut self, clause_id: ClauseId, watched: BoundLit, blocker: BoundLit) {
        let entry = WatchEntry {
            clause_id,
            watched_bound: watched.bound,
            blocker,
        };
        if watched.is_lower {
            // Watched literal is x >= b (or x > b); falsified when upper[v] decreases.
            self.watches_on_upper[watched.var as usize].push(entry);
        } else {
            // Watched literal is x <= b (or x < b); falsified when lower[v] increases.
            self.watches_on_lower[watched.var as usize].push(entry);
        }
    }

    /// Propagates a single bound tightening `(var, tightened_lower)` from the trail
    /// across both the binary implication fast-path and general 2WL watch lists.
    ///
    /// Newly deduced tightenings are pushed onto `trail` with `Reason::ClausePropagation(cid)`.
    pub fn propagate_bound_change(
        &mut self,
        var: usize,
        tightened_lower: bool,
        trail: &mut Trail,
    ) -> ClausePropStatus {
        let int_tol = trail.int_tol();
        let vt_var = trail.var_types()[var];
        let cur_val = if tightened_lower {
            trail.lower()[var]
        } else {
            trail.upper()[var]
        };

        // 1. Binary clause direct implication fast-path.
        let bin_len = if tightened_lower {
            self.bin_on_lower[var].len()
        } else {
            self.bin_on_upper[var].len()
        };
        for idx in 0..bin_len {
            let bw = if tightened_lower {
                self.bin_on_lower[var][idx]
            } else {
                self.bin_on_upper[var][idx]
            };
            if self.clauses[bw.clause_id as usize].deleted {
                continue;
            }
            if !is_watched_falsified(cur_val, bw.trigger_bound, tightened_lower, vt_var, int_tol) {
                continue;
            }
            let imp = bw.implied;
            let imp_v = imp.var as usize;
            let imp_vt = trail.var_types()[imp_v];
            let imp_lo = trail.lower()[imp_v];
            let imp_hi = trail.upper()[imp_v];

            if imp.is_satisfied_in_clause(imp_lo, imp_hi, imp_vt, int_tol) {
                continue;
            }
            if imp.is_falsified_in_clause(imp_lo, imp_hi, imp_vt, int_tol) {
                self.stats.clause_conflicts += 1;
                return ClausePropStatus::Conflict {
                    clause_id: bw.clause_id,
                };
            }
            match trail.tighten(imp, Reason::ClausePropagation(bw.clause_id)) {
                TightenStatus::Tightened { .. } => {
                    self.stats.clause_propagations += 1;
                    self.stats.binary_propagations += 1;
                }
                TightenStatus::NoChange => {}
                TightenStatus::Conflict { .. } => {
                    self.stats.clause_conflicts += 1;
                    return ClausePropStatus::Conflict {
                        clause_id: bw.clause_id,
                    };
                }
            }
        }

        // 2. General 2WL watches (length >= 3) with in-place compaction.
        // Swap out the watch list temporarily to avoid borrow conflicts while moving watches.
        let mut watches = if tightened_lower {
            std::mem::take(&mut self.watches_on_lower[var])
        } else {
            std::mem::take(&mut self.watches_on_upper[var])
        };

        let mut read = 0usize;
        let mut write = 0usize;
        let len = watches.len();
        let mut conflict: Option<ClauseId> = None;

        while read < len {
            let mut w = watches[read];
            read += 1;

            let cid = w.clause_id;
            if self.clauses[cid as usize].deleted {
                // Drop dead watch lazily.
                continue;
            }

            // Re-read current bound of `var` (a prior binary/clause propagation could tighten it).
            let var_bound = if tightened_lower {
                trail.lower()[var]
            } else {
                trail.upper()[var]
            };

            // Fast L1 check #1: is the watched literal on `var` actually falsified?
            if !is_watched_falsified(var_bound, w.watched_bound, tightened_lower, vt_var, int_tol) {
                watches[write] = w;
                write += 1;
                continue;
            }

            // Fast L1 check #2: is the blocker literal already satisfied?
            let blk = w.blocker;
            let blk_v = blk.var as usize;
            let blk_vt = trail.var_types()[blk_v];
            if blk.is_satisfied_in_clause(
                trail.lower()[blk_v],
                trail.upper()[blk_v],
                blk_vt,
                int_tol,
            ) {
                watches[write] = w;
                write += 1;
                continue;
            }

            // Full 2WL inspection of clause `cid`.
            let watched_is_lower = !tightened_lower;
            let clause = &mut self.clauses[cid as usize];
            debug_assert!(clause.lits.len() >= 3);

            // Ensure the falsified watched literal on `(var, watched_is_lower)` is at lits[1].
            if clause.lits[0].var == var as u32 && clause.lits[0].is_lower == watched_is_lower {
                clause.lits.swap(0, 1);
            }
            debug_assert!(
                clause.lits[1].var == var as u32 && clause.lits[1].is_lower == watched_is_lower,
                "2WL invariant violated: watched literal not in lits[0..2]"
            );

            let first = clause.lits[0];
            let first_v = first.var as usize;
            let first_vt = trail.var_types()[first_v];
            if first.is_satisfied_in_clause(
                trail.lower()[first_v],
                trail.upper()[first_v],
                first_vt,
                int_tol,
            ) {
                w.blocker = first;
                watches[write] = w;
                write += 1;
                continue;
            }

            // Search for a replacement non-falsified literal in lits[2..].
            let mut found_replacement: Option<BoundLit> = None;
            for k in 2..clause.lits.len() {
                let cand = clause.lits[k];
                let cv = cand.var as usize;
                let cvt = trail.var_types()[cv];
                if !cand.is_falsified_in_clause(trail.lower()[cv], trail.upper()[cv], cvt, int_tol)
                {
                    clause.lits.swap(1, k);
                    found_replacement = Some(cand);
                    break;
                }
            }

            if let Some(new_watched) = found_replacement {
                // Move watch to `new_watched`. Because clauses have unique `(var, is_lower)`,
                // `new_watched` cannot belong to the watch list currently taken out.
                debug_assert!(
                    !(new_watched.var == var as u32 && new_watched.is_lower == watched_is_lower)
                );
                self.attach_watch(cid, new_watched, first);
                continue;
            }

            // No replacement found: keep watch on `var` and evaluate `first`.
            w.blocker = first;
            watches[write] = w;
            write += 1;

            let first_lo = trail.lower()[first_v];
            let first_hi = trail.upper()[first_v];
            if first.is_falsified_in_clause(first_lo, first_hi, first_vt, int_tol) {
                // Copy remaining watches untouched and report conflict.
                while read < len {
                    watches[write] = watches[read];
                    write += 1;
                    read += 1;
                }
                self.stats.clause_conflicts += 1;
                conflict = Some(cid);
                break;
            }

            // Unit propagate `first`.
            match trail.tighten(first, Reason::ClausePropagation(cid)) {
                TightenStatus::Tightened { .. } => {
                    self.stats.clause_propagations += 1;
                }
                TightenStatus::NoChange => {}
                TightenStatus::Conflict { .. } => {
                    while read < len {
                        watches[write] = watches[read];
                        write += 1;
                        read += 1;
                    }
                    self.stats.clause_conflicts += 1;
                    conflict = Some(cid);
                    break;
                }
            }
        }

        watches.truncate(write);
        if tightened_lower {
            self.watches_on_lower[var] = watches;
        } else {
            self.watches_on_upper[var] = watches;
        }

        match conflict {
            Some(clause_id) => ClausePropStatus::Conflict { clause_id },
            None => ClausePropStatus::Ok,
        }
    }

    /// Scans all active clauses from scratch at the current trail state (useful at root
    /// or after bulk clause additions) and propagates any unit clauses.
    pub fn propagate_all_initial(&mut self, trail: &mut Trail) -> ClausePropStatus {
        let int_tol = trail.int_tol();
        for cid in 0..self.clauses.len() {
            if self.clauses[cid].deleted {
                continue;
            }
            let mut non_falsified_idx: Option<usize> = None;
            let mut non_falsified_count = 0usize;
            let mut satisfied = false;
            for (k, &lit) in self.clauses[cid].lits.iter().enumerate() {
                let v = lit.var as usize;
                let vt = trail.var_types()[v];
                let lo = trail.lower()[v];
                let hi = trail.upper()[v];
                if lit.is_satisfied_in_clause(lo, hi, vt, int_tol) {
                    satisfied = true;
                    break;
                }
                if !lit.is_falsified_in_clause(lo, hi, vt, int_tol) {
                    non_falsified_idx = Some(k);
                    non_falsified_count += 1;
                    if non_falsified_count >= 2 {
                        break;
                    }
                }
            }
            if satisfied {
                continue;
            }
            if non_falsified_count == 0 {
                self.stats.clause_conflicts += 1;
                return ClausePropStatus::Conflict {
                    clause_id: cid as ClauseId,
                };
            }
            if non_falsified_count == 1 {
                let lit = self.clauses[cid].lits[non_falsified_idx.unwrap()];
                match trail.tighten(lit, Reason::ClausePropagation(cid as ClauseId)) {
                    TightenStatus::Tightened { .. } => {
                        self.stats.clause_propagations += 1;
                    }
                    TightenStatus::NoChange => {}
                    TightenStatus::Conflict { .. } => {
                        self.stats.clause_conflicts += 1;
                        return ClausePropStatus::Conflict {
                            clause_id: cid as ClauseId,
                        };
                    }
                }
            }
        }
        ClausePropStatus::Ok
    }

    /// Cleans up low-value learned clauses to keep clause memory bounded.
    ///
    /// **Safety invariant**: Any clause currently referenced as a `Reason::ClausePropagation(cid)`
    /// on `trail` is locked and NEVER deleted. Protected clauses (binary and glue clauses with
    /// `lbd <= glue_lbd`) are also retained unless `active_count > hard_clause_limit`.
    ///
    /// Returns the number of clauses deleted.
    pub fn reduce_db(&mut self, trail: &Trail) -> usize {
        self.stats.reductions += 1;
        let total = self.clauses.len();
        self.locked_scratch.clear();
        self.locked_scratch.resize(total, false);

        for e in trail.entries() {
            if let Reason::ClausePropagation(cid) = e.reason {
                let idx = cid as usize;
                if idx < total {
                    self.locked_scratch[idx] = true;
                }
            }
        }

        // Increment age for active non-locked clauses and gather unprotected candidates.
        let mut candidates: Vec<ClauseId> = Vec::new();
        for (i, c) in self.clauses.iter_mut().enumerate() {
            if c.deleted {
                continue;
            }
            c.age = c.age.saturating_add(1);
            if self.locked_scratch[i] {
                continue;
            }
            if !c.is_protected {
                candidates.push(i as ClauseId);
            }
        }

        // Sort worst-first: higher LBD first, then lower activity, then older age.
        candidates.sort_unstable_by(|&a, &b| {
            let ca = &self.clauses[a as usize];
            let cb = &self.clauses[b as usize];
            cb.lbd
                .cmp(&ca.lbd)
                .then_with(|| ca.activity.total_cmp(&cb.activity))
                .then_with(|| cb.age.cmp(&ca.age))
        });

        let target_delete = ((candidates.len() as f64) * self.config.reduce_fraction).ceil() as usize;
        let mut deleted = 0usize;
        for &cid in candidates.iter().take(target_delete) {
            let c = &mut self.clauses[cid as usize];
            c.deleted = true;
            c.lits.clear();
            c.lits.shrink_to_fit();
            self.free_ids.push(cid);
            self.active_count -= 1;
            self.active_unprotected -= 1;
            deleted += 1;
        }

        // If still over hard_clause_limit, also allow deleting oldest non-locked non-binary clauses.
        if self.active_count > self.config.hard_clause_limit {
            let overflow = self.active_count - self.config.hard_clause_limit;
            let mut extra: Vec<ClauseId> = self
                .clauses
                .iter()
                .enumerate()
                .filter(|(i, c)| !c.deleted && !self.locked_scratch[*i] && c.lits.len() > 2)
                .map(|(i, _)| i as ClauseId)
                .collect();
            extra.sort_unstable_by(|&a, &b| {
                let ca = &self.clauses[a as usize];
                let cb = &self.clauses[b as usize];
                cb.lbd
                    .cmp(&ca.lbd)
                    .then_with(|| ca.activity.total_cmp(&cb.activity))
            });
            for &cid in extra.iter().take(overflow) {
                let c = &mut self.clauses[cid as usize];
                let was_unprotected = !c.is_protected;
                c.deleted = true;
                c.lits.clear();
                c.lits.shrink_to_fit();
                self.free_ids.push(cid);
                self.active_count -= 1;
                if was_unprotected {
                    self.active_unprotected -= 1;
                }
                deleted += 1;
            }
        }

        if deleted > 0 {
            self.stats.clauses_deleted += deleted as u64;
            self.sweep_deleted_watches();
        }
        deleted
    }

    /// Removes all watch entries pointing to deleted clauses so watch lists stay compact.
    fn sweep_deleted_watches(&mut self) {
        let clauses = &self.clauses;
        for list in &mut self.bin_on_lower {
            list.retain(|w| !clauses[w.clause_id as usize].deleted);
        }
        for list in &mut self.bin_on_upper {
            list.retain(|w| !clauses[w.clause_id as usize].deleted);
        }
        for list in &mut self.watches_on_lower {
            list.retain(|w| !clauses[w.clause_id as usize].deleted);
        }
        for list in &mut self.watches_on_upper {
            list.retain(|w| !clauses[w.clause_id as usize].deleted);
        }
    }
}

/// Checks whether a watched literal on `var` is falsified by `cur_bound`.
///
/// - When `tightened_lower == true`, the watched literal is `!is_lower` (`x <= b` or `x < b`),
///   and `cur_bound == lower[var]`.
/// - When `tightened_lower == false`, the watched literal is `is_lower` (`x >= b` or `x > b`),
///   and `cur_bound == upper[var]`.
#[inline]
fn is_watched_falsified(
    cur_bound: f64,
    watched_bound: f64,
    tightened_lower: bool,
    var_type: VarType,
    int_tol: f64,
) -> bool {
    if var_type.is_integral() {
        if tightened_lower {
            cur_bound >= watched_bound + 1.0 - int_tol
        } else {
            cur_bound <= watched_bound - 1.0 + int_tol
        }
    } else if tightened_lower {
        cur_bound >= watched_bound
    } else {
        cur_bound <= watched_bound
    }
}

/// Compact binary clique store (`sum_{L in clique} L <= 1`) supporting O(degree)
/// clique propagation (`Reason::CliquePropagation(clique_id)`) and 1-UIP resolution.
#[derive(Debug, Clone)]
pub struct CliqueStore {
    cliques: Vec<Vec<BoundLit>>,
    is_global: Vec<bool>,
    /// Cliques triggered when `lower[v]` reaches `1` (containing `x_v >= 1`).
    on_one: Vec<Vec<u32>>,
    /// Cliques triggered when `upper[v]` reaches `0` (containing `x_v <= 0`).
    on_zero: Vec<Vec<u32>>,
}

/// Outcome of propagating a bound change through [`CliqueStore`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CliquePropStatus {
    Ok,
    Conflict {
        clique_id: u32,
        lit_a: BoundLit,
        lit_b: BoundLit,
    },
}

impl CliqueStore {
    /// Creates an empty clique store for `n_vars` variables.
    pub fn new(n_vars: usize) -> Self {
        Self {
            cliques: Vec::new(),
            is_global: Vec::new(),
            on_one: vec![Vec::new(); n_vars],
            on_zero: vec![Vec::new(); n_vars],
        }
    }

    /// Number of stored cliques.
    #[inline]
    pub fn len(&self) -> usize {
        self.cliques.len()
    }

    /// Returns true if no cliques are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.cliques.is_empty()
    }

    /// Returns the literals of clique `id` (at most one may hold).
    #[inline]
    pub fn clique(&self, id: u32) -> &[BoundLit] {
        &self.cliques[id as usize]
    }

    /// Returns whether clique `id` is globally valid.
    #[inline]
    pub fn is_global(&self, id: u32) -> bool {
        self.is_global[id as usize]
    }

    /// Adds a binary clique (`at most one of lits can be satisfied`).
    ///
    /// Returns the assigned `clique_id`, or `None` if fewer than 2 literals were supplied.
    pub fn add_clique(&mut self, lits: Vec<BoundLit>, is_global: bool) -> Option<u32> {
        if lits.len() < 2 {
            return None;
        }
        let cid = self.cliques.len() as u32;
        for &lit in &lits {
            let v = lit.var as usize;
            if lit.is_lower {
                self.on_one[v].push(cid);
            } else {
                self.on_zero[v].push(cid);
            }
        }
        self.cliques.push(lits);
        self.is_global.push(is_global);
        Some(cid)
    }

    /// Propagates a binary tightening `(var, tightened_lower)` on `trail`.
    pub fn propagate_bound_change(
        &self,
        var: usize,
        tightened_lower: bool,
        trail: &mut Trail,
    ) -> CliquePropStatus {
        let int_tol = trail.int_tol();
        let vt = trail.var_types()[var];
        if vt != VarType::Binary {
            return CliquePropStatus::Ok;
        }

        let (trigger_lit, list) = if tightened_lower {
            if trail.lower()[var] < 1.0 - int_tol {
                return CliquePropStatus::Ok;
            }
            (BoundLit::bin_one(var as u32), &self.on_one[var])
        } else {
            if trail.upper()[var] > int_tol {
                return CliquePropStatus::Ok;
            }
            (BoundLit::bin_zero(var as u32), &self.on_zero[var])
        };

        for &cid in list {
            for &other in &self.cliques[cid as usize] {
                if other.var == trigger_lit.var && other.is_lower == trigger_lit.is_lower {
                    continue;
                }
                let ov = other.var as usize;
                let ovt = trail.var_types()[ov];
                let lo = trail.lower()[ov];
                let hi = trail.upper()[ov];
                // If `other` is ALREADY implied by domain, two literals in the clique hold -> conflict!
                if other.is_implied_by_domain(lo, hi, ovt, int_tol) {
                    return CliquePropStatus::Conflict {
                        clique_id: cid,
                        lit_a: trigger_lit,
                        lit_b: other,
                    };
                }
                let neg = other.negate(ovt);
                if let TightenStatus::Conflict { .. } =
                    trail.tighten(neg, Reason::CliquePropagation(cid))
                {
                    return CliquePropStatus::Conflict {
                        clique_id: cid,
                        lit_a: trigger_lit,
                        lit_b: other,
                    };
                }
            }
        }
        CliquePropStatus::Ok
    }
}
