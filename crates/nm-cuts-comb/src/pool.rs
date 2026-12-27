//! High-performance Cut Pool & Multi-Criteria Cut Selection Engine.
//!
//! Manages active LP cuts and inactive pool cuts with:
//! - Canonicalization, dynamic range & density guards
//! - Support-hashed duplicate/signed-parallel deduplication (retaining tighter RHS)
//! - Multi-criteria scoring (efficacy + directed cutoff distance + objective parallelism +
//!   integer support ratio)
//! - Greedy orthogonality-filtered batch selection (`|cos(c_i, c_j)| <= max_parallelism`)
//! - Activity tracking (slack / dual multiplier), aging, deactivation, local-cut cleanup,
//!   and capacity-bounded purging

use std::collections::HashMap;

use nm_core::{Cut, RowSense, VarType, ZERO_TOL};

/// Unique monotonic identifier assigned to each cut stored in a [`CutPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CutId(pub u64);

/// Weights for multi-criteria cut scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutScoreWeights {
    /// Weight on Euclidean efficacy `violation(x*) / ||a||_2`.
    pub efficacy: f64,
    /// Weight on directed cutoff distance along `x_inc - x*` (falls back to efficacy if no incumbent).
    pub directed_cutoff_distance: f64,
    /// Weight on objective parallelism `|a^T c| / (||a||_2 * ||c||_2)`.
    pub obj_parallelism: f64,
    /// Weight on fraction of cut nonzeros belonging to integral variables.
    pub int_support: f64,
}

impl Default for CutScoreWeights {
    fn default() -> Self {
        Self {
            efficacy: 1.0,
            directed_cutoff_distance: 0.5,
            obj_parallelism: 0.1,
            int_support: 0.1,
        }
    }
}

/// Configuration for [`CutPool`] filtering, scoring, selection, and aging.
#[derive(Debug, Clone, PartialEq)]
pub struct CutPoolConfig {
    /// Maximum total cuts retained in the pool (active + inactive).
    pub max_pool_size: usize,
    /// Default maximum cuts selected per separation round.
    pub max_cuts_per_round: usize,
    /// Minimum Euclidean efficacy required for selection.
    pub min_efficacy: f64,
    /// Minimum raw violation required for selection.
    pub min_violation: f64,
    /// Maximum pairwise cosine parallelism `|cos(a_i, a_j)|` allowed within a selected batch.
    pub max_parallelism: f64,
    /// Signed cosine threshold above which two cuts with the same support are treated as parallel duplicates.
    pub duplicate_parallelism: f64,
    /// Maximum allowed coefficient dynamic range `max|a_j| / min|a_j|`.
    pub max_dynamic_range: f64,
    /// Maximum allowed cut density `nnz / n_cols` once `nnz > max_abs_nnz_floor`.
    pub max_density: f64,
    /// Cuts with `nnz <= max_abs_nnz_floor` bypass the relative density guard (for small models).
    pub max_abs_nnz_floor: usize,
    /// Consecutive non-binding rounds before an active cut is deactivated from the LP.
    pub max_age_inactive: u32,
    /// Consecutive non-violated rounds before an inactive pool cut is purged.
    pub max_pool_age: u32,
    /// Row slack tolerance below which an active cut is considered binding.
    pub binding_tol: f64,
    /// Dual multiplier magnitude above which an active cut is considered binding.
    pub dual_active_tol: f64,
    /// Multi-criteria scoring weights.
    pub weights: CutScoreWeights,
}

impl Default for CutPoolConfig {
    fn default() -> Self {
        Self {
            max_pool_size: 50_000,
            max_cuts_per_round: 100,
            min_efficacy: 1e-4,
            min_violation: 1e-5,
            max_parallelism: 0.90,
            duplicate_parallelism: 0.9999,
            max_dynamic_range: 1e6,
            max_density: 0.50,
            max_abs_nnz_floor: 50,
            max_age_inactive: 10,
            max_pool_age: 40,
            binding_tol: 1e-5,
            dual_active_tol: 1e-8,
            weights: CutScoreWeights::default(),
        }
    }
}

/// Reason a candidate cut was rejected upon insertion into [`CutPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RejectReason {
    EmptyOrZeroNorm,
    NonFinite,
    DynamicRange,
    TooDense,
    IndexOutOfBounds,
}

/// Outcome of inserting a single cut via [`CutPool::add_cut`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddCutResult {
    /// Stored as a new cut in the pool.
    Added(CutId),
    /// Replaced an existing parallel cut with a strictly tighter RHS.
    Replaced(CutId),
    /// Discarded as duplicate or dominated by an existing parallel cut.
    Duplicate(CutId),
    /// Rejected by numerical, structural, dynamic range, or density guards.
    Rejected(RejectReason),
}

/// Summary statistics from [`CutPool::add_cuts`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AddBatchStats {
    pub added: usize,
    pub replaced: usize,
    pub duplicates: usize,
    pub rejected: usize,
}

/// Breakdown of multi-criteria score components for a candidate cut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CutScore {
    pub efficacy: f64,
    pub directed_cutoff_distance: f64,
    pub obj_parallelism: f64,
    pub int_support: f64,
    pub total: f64,
}

/// A cut selected by [`CutPool::select_cuts`] for addition to the LP relaxation.
#[derive(Debug, Clone)]
pub struct SelectedCut {
    pub id: CutId,
    pub cut: Cut,
    pub score: CutScore,
}

/// Result of an activity / aging update via [`CutPool::update_activity`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AgingStats {
    /// Active cuts that aged out and should be removed from the LP relaxation.
    pub deactivated: Vec<CutId>,
    /// Number of inactive cuts permanently purged from the pool.
    pub purged: usize,
    /// Number of cuts remaining active after the update.
    pub active_remaining: usize,
    /// Total cuts remaining in the pool after the update.
    pub pool_remaining: usize,
}

/// Stored metadata and canonical cut inside [`CutPool`].
#[derive(Debug, Clone)]
pub struct PoolEntry {
    pub id: CutId,
    pub cut: Cut,
    pub active: bool,
    pub age: u32,
    pub times_selected: u32,
    pub last_score: f64,
    support_hash: u64,
}

/// High-performance cut pool and orthogonality-filtered cut selector.
#[derive(Debug, Clone)]
pub struct CutPool {
    n_cols: usize,
    config: CutPoolConfig,
    next_id: u64,
    entries: Vec<PoolEntry>,
    id_to_slot: HashMap<CutId, usize>,
    buckets: HashMap<u64, Vec<CutId>>,
}

impl CutPool {
    /// Creates an empty cut pool for problems with `n_cols` structural variables.
    pub fn new(n_cols: usize, config: CutPoolConfig) -> Self {
        Self {
            n_cols,
            config,
            next_id: 1,
            entries: Vec::new(),
            id_to_slot: HashMap::new(),
            buckets: HashMap::new(),
        }
    }

    /// Returns a reference to the current pool configuration.
    #[inline]
    pub fn config(&self) -> &CutPoolConfig {
        &self.config
    }

    /// Mutably borrows the pool configuration.
    #[inline]
    pub fn config_mut(&mut self) -> &mut CutPoolConfig {
        &mut self.config
    }

    /// Total number of cuts stored (active + inactive).
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true if the pool holds no cuts.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of cuts currently marked active in the LP relaxation.
    pub fn active_count(&self) -> usize {
        self.entries.iter().filter(|e| e.active).count()
    }

    /// Number of cuts currently stored inactive in the pool.
    pub fn inactive_count(&self) -> usize {
        self.entries.iter().filter(|e| !e.active).count()
    }

    /// Looks up a pool entry by `CutId`.
    #[inline]
    pub fn get(&self, id: CutId) -> Option<&PoolEntry> {
        self.id_to_slot.get(&id).map(|&slot| &self.entries[slot])
    }

    /// Iterates over all entries currently in the pool.
    #[inline]
    pub fn entries(&self) -> &[PoolEntry] {
        &self.entries
    }

    /// Marks an active cut as inactive (keeps it in the pool for possible future re-separation).
    pub fn mark_inactive(&mut self, id: CutId) -> bool {
        if let Some(&slot) = self.id_to_slot.get(&id) {
            self.entries[slot].active = false;
            true
        } else {
            false
        }
    }

    /// Inserts a candidate cut into the pool after canonicalization, numerical/density guards,
    /// and support-hashed duplicate/parallel deduplication.
    pub fn add_cut(&mut self, mut cut: Cut) -> AddCutResult {
        if !cut.rhs.is_finite() || cut.coeffs.iter().any(|c| !c.is_finite()) {
            return AddCutResult::Rejected(RejectReason::NonFinite);
        }
        if cut.indices.iter().any(|&idx| (idx as usize) >= self.n_cols) {
            return AddCutResult::Rejected(RejectReason::IndexOutOfBounds);
        }

        // Canonicalize: convert Ge -> Le, sort/dedup indices, drop tiny zeros.
        cut.to_le();
        cut.canonicalize(ZERO_TOL);
        if cut.nnz() == 0 || !cut.norm_l2.is_finite() || cut.norm_l2 <= ZERO_TOL {
            return AddCutResult::Rejected(RejectReason::EmptyOrZeroNorm);
        }

        // Normalize Eq sign so first nonzero coefficient is positive for consistent dedup.
        if cut.sense == RowSense::Eq && cut.coeffs[0] < 0.0 {
            for c in &mut cut.coeffs {
                *c = -*c;
            }
            cut.rhs = -cut.rhs;
        }

        // Dynamic range guard.
        if cut.dynamic_range() > self.config.max_dynamic_range {
            return AddCutResult::Rejected(RejectReason::DynamicRange);
        }

        // Density guard (exempt small absolute nnz <= max_abs_nnz_floor).
        if cut.nnz() > self.config.max_abs_nnz_floor && self.n_cols > 0 {
            let density = (cut.nnz() as f64) / (self.n_cols as f64);
            if density > self.config.max_density {
                return AddCutResult::Rejected(RejectReason::TooDense);
            }
        }

        let shash = support_hash(&cut.indices);

        // Check existing cuts in the same support bucket for signed-parallel duplicates.
        if let Some(bucket) = self.buckets.get(&shash) {
            let mut match_slot: Option<usize> = None;
            let mut replace_tighter = false;
            let mut upgrade_to_global = false;

            for &existing_id in bucket {
                let Some(&slot) = self.id_to_slot.get(&existing_id) else {
                    continue;
                };
                let existing = &self.entries[slot].cut;
                if existing.sense != cut.sense || existing.nnz() != cut.nnz() {
                    continue;
                }
                if existing.indices != cut.indices {
                    continue;
                }
                let signed_cos = sorted_signed_cosine(existing, &cut);
                if cut.sense == RowSense::Eq {
                    if signed_cos.abs() < self.config.duplicate_parallelism {
                        continue;
                    }
                    let align = if signed_cos >= 0.0 { 1.0 } else { -1.0 };
                    let new_norm_rhs = cut.rhs / cut.norm_l2;
                    let old_norm_rhs = existing.rhs / existing.norm_l2;
                    // Distinct parallel equalities (e.g. x0 + x1 == 1 vs x0 + x1 == 2) are NOT duplicates.
                    if (new_norm_rhs - align * old_norm_rhs).abs() > 1e-9 {
                        continue;
                    }
                    match_slot = Some(slot);
                    if !cut.is_local && existing.is_local {
                        upgrade_to_global = true;
                    }
                    break;
                } else {
                    if signed_cos < self.config.duplicate_parallelism {
                        continue;
                    }
                    match_slot = Some(slot);
                    let new_norm_rhs = cut.rhs / cut.norm_l2;
                    let old_norm_rhs = existing.rhs / existing.norm_l2;
                    // Only replace a global cut with a global cut, or a local cut with any tighter cut.
                    let scope_ok = !cut.is_local || existing.is_local;
                    if scope_ok && new_norm_rhs < old_norm_rhs - 1e-9 {
                        replace_tighter = true;
                    } else if existing.is_local && !cut.is_local && new_norm_rhs <= old_norm_rhs + 1e-9 {
                        upgrade_to_global = true;
                    }
                    break;
                }
            }

            if let Some(slot) = match_slot {
                let existing_id = self.entries[slot].id;
                if replace_tighter {
                    self.entries[slot].cut = cut;
                    self.entries[slot].active = false;
                    self.entries[slot].age = 0;
                    return AddCutResult::Replaced(existing_id);
                } else if upgrade_to_global {
                    self.entries[slot].cut.is_local = false;
                    return AddCutResult::Replaced(existing_id);
                } else {
                    return AddCutResult::Duplicate(existing_id);
                }
            }
        }

        let id = CutId(self.next_id);
        self.next_id += 1;

        let slot = self.entries.len();
        self.entries.push(PoolEntry {
            id,
            cut,
            active: false,
            age: 0,
            times_selected: 0,
            last_score: 0.0,
            support_hash: shash,
        });
        self.id_to_slot.insert(id, slot);
        self.buckets.entry(shash).or_default().push(id);

        if self.entries.len() > self.config.max_pool_size {
            self.evict_excess_inactive();
        }

        AddCutResult::Added(id)
    }

    /// Inserts a batch of candidate cuts and returns aggregated insertion counts.
    pub fn add_cuts(&mut self, cuts: impl IntoIterator<Item = Cut>) -> AddBatchStats {
        let mut stats = AddBatchStats::default();
        for cut in cuts {
            match self.add_cut(cut) {
                AddCutResult::Added(_) => stats.added += 1,
                AddCutResult::Replaced(_) => stats.replaced += 1,
                AddCutResult::Duplicate(_) => stats.duplicates += 1,
                AddCutResult::Rejected(_) => stats.rejected += 1,
            }
        }
        stats
    }

    /// Evaluates the multi-criteria score of a single cut against `(x_lp, obj, var_types, incumbent)`.
    pub fn score_cut(
        &self,
        cut: &Cut,
        x_lp: &[f64],
        obj: &[f64],
        obj_norm_l2: f64,
        var_types: &[VarType],
        incumbent: Option<(&[f64], f64)>,
    ) -> CutScore {
        let viol = cut.violation(x_lp);
        let eff = if cut.norm_l2 > ZERO_TOL {
            viol / cut.norm_l2
        } else {
            0.0
        };

        // Directed cutoff distance (DCD) along the ray from x_lp toward incumbent.
        let dcd = match incumbent {
            Some((x_inc, dist_inc)) if dist_inc > 1e-12 && viol > 0.0 => {
                // For a^T x <= b: denom = a^T (x_lp - x_inc) > 0 when x_inc is feasible.
                let mut diff_dot = 0.0;
                for (&idx, &c) in cut.indices.iter().zip(cut.coeffs.iter()) {
                    let j = idx as usize;
                    diff_dot += c * (x_lp[j] - x_inc[j]);
                }
                let denom = match cut.sense {
                    RowSense::Le | RowSense::Range => diff_dot,
                    RowSense::Ge => -diff_dot,
                    RowSense::Eq => {
                        let act = cut.activity(x_lp);
                        if act >= cut.rhs { diff_dot } else { -diff_dot }
                    }
                };
                if denom > 1e-12 * cut.norm_l2 * dist_inc {
                    // Fraction t in [0, 1] of the segment [x_lp, x_inc] cut off, times ||x_inc - x_lp||_2.
                    let t = (viol / denom).clamp(0.0, 1.0);
                    t * dist_inc
                } else {
                    eff
                }
            }
            _ => eff,
        };

        // Objective parallelism |a^T c| / (||a||_2 * ||c||_2).
        let obj_par = if obj_norm_l2 > ZERO_TOL && cut.norm_l2 > ZERO_TOL {
            let mut dot = 0.0;
            for (&idx, &c) in cut.indices.iter().zip(cut.coeffs.iter()) {
                dot += c * obj[idx as usize];
            }
            (dot.abs() / (cut.norm_l2 * obj_norm_l2)).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Integer support ratio: fraction of cut nonzeros on integral variables.
        let int_supp = if cut.nnz() > 0 {
            let int_cnt = cut
                .indices
                .iter()
                .filter(|&&idx| var_types[idx as usize].is_integral())
                .count();
            (int_cnt as f64) / (cut.nnz() as f64)
        } else {
            0.0
        };

        let w = &self.config.weights;
        let total = w.efficacy * eff
            + w.directed_cutoff_distance * dcd
            + w.obj_parallelism * obj_par
            + w.int_support * int_supp;

        CutScore {
            efficacy: eff,
            directed_cutoff_distance: dcd,
            obj_parallelism: obj_par,
            int_support: int_supp,
            total,
        }
    }

    /// Scores all violated inactive pool cuts and selects a diverse batch of up to `max_cuts`
    /// using greedy orthogonality filtering (`|cos(c_i, c_j)| <= config.max_parallelism`).
    ///
    /// Selected cuts are marked `active = true`, their `age` is reset to `0`, and their
    /// `times_selected` counter is incremented.
    pub fn select_cuts(
        &mut self,
        x_lp: &[f64],
        obj: &[f64],
        var_types: &[VarType],
        incumbent: Option<&[f64]>,
        max_cuts: usize,
    ) -> Vec<SelectedCut> {
        assert_eq!(x_lp.len(), self.n_cols, "x_lp length must match n_cols");
        assert_eq!(obj.len(), self.n_cols, "obj length must match n_cols");
        assert_eq!(
            var_types.len(),
            self.n_cols,
            "var_types length must match n_cols"
        );
        if let Some(inc) = incumbent {
            assert_eq!(inc.len(), self.n_cols, "incumbent length must match n_cols");
        }

        let budget = max_cuts.min(self.config.max_cuts_per_round);
        if budget == 0 || self.entries.is_empty() {
            return Vec::new();
        }

        let obj_norm_l2 = obj.iter().map(|&c| c * c).sum::<f64>().sqrt();
        let inc_info = incumbent.map(|inc| {
            let dist = x_lp
                .iter()
                .zip(inc.iter())
                .map(|(&a, &b)| {
                    let d = a - b;
                    d * d
                })
                .sum::<f64>()
                .sqrt();
            (inc, dist)
        });

        // Step 1: Score all inactive violated cuts meeting min_violation and min_efficacy.
        let mut candidates: Vec<(usize, CutId, CutScore)> = Vec::new();
        for (slot, entry) in self.entries.iter().enumerate() {
            if entry.active {
                continue;
            }
            let viol = entry.cut.violation(x_lp);
            if viol < self.config.min_violation {
                continue;
            }
            let score = self.score_cut(
                &entry.cut,
                x_lp,
                obj,
                obj_norm_l2,
                var_types,
                inc_info,
            );
            if score.efficacy < self.config.min_efficacy {
                continue;
            }
            candidates.push((slot, entry.id, score));
        }

        // Update cached last_score on scored candidates.
        for &(slot, _, score) in &candidates {
            self.entries[slot].last_score = score.total;
        }

        // Step 2: Sort candidates descending by total score (deterministic tie-break by CutId).
        candidates.sort_unstable_by(|a, b| {
            b.2.total
                .total_cmp(&a.2.total)
                .then_with(|| a.1.cmp(&b.1))
        });

        // Step 3: Greedy orthogonality-filtered batch selection.
        let mut selected_slots: Vec<(usize, CutScore)> = Vec::with_capacity(budget.min(candidates.len()));
        for (slot, _, score) in candidates {
            if selected_slots.len() >= budget {
                break;
            }
            let cand_cut = &self.entries[slot].cut;
            let mut too_parallel = false;
            for &(sel_slot, _) in &selected_slots {
                if cand_cut.parallelism(&self.entries[sel_slot].cut) > self.config.max_parallelism {
                    too_parallel = true;
                    break;
                }
            }
            if !too_parallel {
                selected_slots.push((slot, score));
            }
        }

        // Step 4: Mark chosen cuts active and materialize output.
        let mut out = Vec::with_capacity(selected_slots.len());
        for (slot, score) in selected_slots {
            let entry = &mut self.entries[slot];
            entry.active = true;
            entry.age = 0;
            entry.cut.age = 0;
            entry.times_selected += 1;
            out.push(SelectedCut {
                id: entry.id,
                cut: entry.cut.clone(),
                score,
            });
        }

        out
    }

    /// Updates activity and ages for all active and inactive cuts after an LP solve:
    /// - Active cuts that are tight at `x_lp` (`|slack| <= binding_tol`) or have dual magnitude
    ///   `> dual_active_tol` reset `age = 0`; otherwise `age += 1`, and cuts reaching
    ///   `max_age_inactive` are deactivated (returned in `AgingStats::deactivated`).
    /// - Inactive pool cuts that are violated at `x_lp` reset `age = 0`; otherwise `age += 1`,
    ///   and cuts reaching `max_pool_age` are purged from the pool.
    pub fn update_activity(
        &mut self,
        x_lp: &[f64],
        active_duals: Option<&[(CutId, f64)]>,
    ) -> AgingStats {
        assert_eq!(x_lp.len(), self.n_cols, "x_lp length must match n_cols");

        let dual_map: HashMap<CutId, f64> = match active_duals {
            Some(pairs) => pairs.iter().copied().collect(),
            None => HashMap::new(),
        };

        let mut deactivated = Vec::new();
        let mut to_purge = Vec::new();

        for entry in &mut self.entries {
            if entry.active {
                let act = entry.cut.activity(x_lp);
                let slack = match entry.cut.sense {
                    RowSense::Le | RowSense::Range => entry.cut.rhs - act,
                    RowSense::Ge => act - entry.cut.rhs,
                    RowSense::Eq => (entry.cut.rhs - act).abs(),
                };
                let dual_binding = dual_map
                    .get(&entry.id)
                    .map(|&d| d.abs() > self.config.dual_active_tol)
                    .unwrap_or(false);
                let primal_binding = slack <= self.config.binding_tol;

                if primal_binding || dual_binding {
                    entry.age = 0;
                    entry.cut.age = 0;
                } else {
                    entry.age += 1;
                    entry.cut.age = entry.age;
                    if entry.age >= self.config.max_age_inactive {
                        entry.active = false;
                        entry.age = 0;
                        entry.cut.age = 0;
                        deactivated.push(entry.id);
                    }
                }
            } else {
                let viol = entry.cut.violation(x_lp);
                if viol >= self.config.min_violation {
                    entry.age = 0;
                    entry.cut.age = 0;
                } else {
                    entry.age += 1;
                    entry.cut.age = entry.age;
                    if entry.age >= self.config.max_pool_age {
                        to_purge.push(entry.id);
                    }
                }
            }
        }

        let mut purged = 0usize;
        for id in to_purge {
            if self.remove_by_id(id) {
                purged += 1;
            }
        }

        deactivated.sort_unstable();
        AgingStats {
            deactivated,
            purged,
            active_remaining: self.active_count(),
            pool_remaining: self.entries.len(),
        }
    }

    /// Removes all local cuts (`cut.is_local == true`) from the pool and returns their IDs
    /// (e.g. when backtracking in branch-and-bound).
    pub fn remove_local_cuts(&mut self) -> Vec<CutId> {
        let local_ids: Vec<CutId> = self
            .entries
            .iter()
            .filter(|e| e.cut.is_local)
            .map(|e| e.id)
            .collect();
        for &id in &local_ids {
            self.remove_by_id(id);
        }
        local_ids
    }

    /// Removes a specific cut from the pool by `CutId`. Returns true if found and removed.
    pub fn remove_by_id(&mut self, id: CutId) -> bool {
        let Some(slot) = self.id_to_slot.remove(&id) else {
            return false;
        };
        let shash = self.entries[slot].support_hash;
        if let Some(bucket) = self.buckets.get_mut(&shash) {
            if let Some(pos) = bucket.iter().position(|&x| x == id) {
                bucket.swap_remove(pos);
            }
            if bucket.is_empty() {
                self.buckets.remove(&shash);
            }
        }

        let last_slot = self.entries.len() - 1;
        self.entries.swap_remove(slot);
        if slot < last_slot {
            let moved_id = self.entries[slot].id;
            self.id_to_slot.insert(moved_id, slot);
        }
        true
    }

    /// Evicts oldest / lowest-score inactive cuts until `entries.len() <= config.max_pool_size`.
    fn evict_excess_inactive(&mut self) {
        let excess = self.entries.len().saturating_sub(self.config.max_pool_size);
        if excess == 0 {
            return;
        }
        let mut inactive: Vec<(CutId, u32, f64)> = self
            .entries
            .iter()
            .filter(|e| !e.active)
            .map(|e| (e.id, e.age, e.last_score))
            .collect();

        // Evict highest age first, then lowest last_score, then oldest id.
        inactive.sort_unstable_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });

        for &(id, _, _) in inactive.iter().take(excess) {
            self.remove_by_id(id);
        }
    }
}

/// FNV-1a 64-bit hash of a sorted cut index pattern.
#[inline]
fn support_hash(indices: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &idx in indices {
        h ^= idx as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Signed cosine `(a^T b) / (||a||_2 * ||b||_2)` for two canonicalized cuts with identical sorted indices.
#[inline]
fn sorted_signed_cosine(a: &Cut, b: &Cut) -> f64 {
    debug_assert_eq!(a.indices, b.indices);
    let denom = a.norm_l2 * b.norm_l2;
    if denom <= 0.0 {
        return 0.0;
    }
    let dot: f64 = a
        .coeffs
        .iter()
        .zip(b.coeffs.iter())
        .map(|(&va, &vb)| va * vb)
        .sum();
    (dot / denom).clamp(-1.0, 1.0)
}
