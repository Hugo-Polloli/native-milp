//! Diverse Top-K Solution Pool with fast Hamming distance, integer fingerprinting,
//! exact deduplication, deterministic merging, and thread-safe shared wrapper.

use std::sync::{Arc, RwLock};

use nm_core::{MipProblem, Sense, Tolerances, VarType, Xoshiro256PlusPlus};

use crate::{is_better, verify_mip_feasible};

/// Configuration for `SolutionPool`.
#[derive(Debug, Clone)]
pub struct PoolConfig {
    /// Maximum number of feasible incumbents retained in the pool.
    pub max_size: usize,
    /// Number of best-objective solutions always protected from diversity eviction.
    pub elite_count: usize,
    /// Weight in `[0.0, 1.0]` given to diversity vs objective quality during eviction
    /// of non-elite entries.
    pub diversity_weight: f64,
    /// Minimum objective improvement needed to overwrite an identical integer assignment
    /// (e.g., when continuous variables improved).
    pub obj_tol: f64,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self {
            max_size: 32,
            elite_count: 8,
            diversity_weight: 0.5,
            obj_tol: 1e-8,
        }
    }
}

/// Outcome of inserting a candidate solution into a `SolutionPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Inserted as the new global best incumbent.
    NewIncumbent,
    /// Inserted into the pool (not the new best incumbent).
    Added,
    /// Replaced an existing solution with the same integer assignment because of a better objective.
    ImprovedExisting,
    /// Rejected because an equal-or-better solution with the same integer assignment already exists.
    Duplicate,
    /// Rejected because the pool is full and the candidate was dominated in quality/diversity.
    RejectedFull,
}

/// Error returned when validating a solution before pool insertion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolError {
    DimensionMismatch { expected: usize, actual: usize },
    InfeasibleSolution,
    NonFiniteObjective,
}

/// A stored feasible incumbent in the `SolutionPool`.
#[derive(Debug, Clone)]
pub struct PoolEntry {
    /// Monotonic pool-assigned identifier.
    pub id: u64,
    /// Full primal vector in original problem space.
    pub primal: Vec<f64>,
    /// Exact objective value evaluated on the original problem.
    pub obj: f64,
    /// 64-bit hash fingerprint over rounded integral variable values.
    pub int_fingerprint: u64,
    /// Compact rounded values for all integral variables (indexed by `integral_cols` order).
    pub int_values: Vec<i64>,
    /// Cached diversity score in `[0.0, 1.0]` (minimum normalized Hamming distance to other entries,
    /// or `1.0` when the pool contains a single entry).
    pub diversity_score: f64,
    /// Origin label (e.g. `"root"`, `"rins"`, `"crossover"`, `"dins"`, `"local_branching"`).
    pub source: String,
}

/// Mergeable Top-K diverse incumbent pool.
///
/// Maintains entries sorted best-objective-first with deterministic tie-breaking by `id`.
#[derive(Debug, Clone)]
pub struct SolutionPool {
    sense: Sense,
    n_cols: usize,
    integral_cols: Vec<usize>,
    config: PoolConfig,
    entries: Vec<PoolEntry>,
    next_id: u64,
}

impl SolutionPool {
    /// Creates an empty solution pool for a problem with the given sense and variable types.
    pub fn new(sense: Sense, var_types: &[VarType], config: PoolConfig) -> Self {
        let integral_cols: Vec<usize> = var_types
            .iter()
            .enumerate()
            .filter_map(|(j, &vt)| if vt.is_integral() { Some(j) } else { None })
            .collect();
        let mut cfg = config;
        if cfg.max_size == 0 {
            cfg.max_size = 1;
        }
        cfg.elite_count = cfg.elite_count.clamp(1, cfg.max_size);
        cfg.diversity_weight = cfg.diversity_weight.clamp(0.0, 1.0);
        Self {
            sense,
            n_cols: var_types.len(),
            integral_cols,
            config: cfg,
            entries: Vec::new(),
            next_id: 1,
        }
    }

    /// Creates an empty pool directly from a `MipProblem`.
    pub fn for_problem(mip: &MipProblem, config: PoolConfig) -> Self {
        Self::new(mip.lp.sense, &mip.var_types, config)
    }

    #[inline]
    pub fn sense(&self) -> Sense {
        self.sense
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.config.max_size
    }

    #[inline]
    pub fn integral_cols(&self) -> &[usize] {
        &self.integral_cols
    }

    /// Returns all entries sorted best-objective-first.
    #[inline]
    pub fn entries(&self) -> &[PoolEntry] {
        &self.entries
    }

    /// Returns the best incumbent in the pool, if any.
    #[inline]
    pub fn best(&self) -> Option<&PoolEntry> {
        self.entries.first()
    }

    /// Returns the best incumbent objective, if any.
    #[inline]
    pub fn best_obj(&self) -> Option<f64> {
        self.entries.first().map(|e| e.obj)
    }

    /// Extracts integer values and 64-bit fingerprint hash from a primal vector.
    pub fn extract_integer_signature(&self, primal: &[f64]) -> (Vec<i64>, u64) {
        let mut vals = Vec::with_capacity(self.integral_cols.len());
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &j in &self.integral_cols {
            let v = rounded_i64(primal[j]);
            vals.push(v);
            hash ^= mix64(v as u64);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        (vals, hash)
    }

    /// Computes Hamming distance over integral variables between two entries in the pool.
    pub fn hamming_distance(&self, idx_a: usize, idx_b: usize) -> usize {
        hamming_i64(&self.entries[idx_a].int_values, &self.entries[idx_b].int_values)
    }

    /// Computes normalized Hamming distance in `[0.0, 1.0]` between two entries.
    pub fn normalized_hamming_distance(&self, idx_a: usize, idx_b: usize) -> f64 {
        let denom = self.integral_cols.len();
        if denom == 0 {
            return 0.0;
        }
        self.hamming_distance(idx_a, idx_b) as f64 / denom as f64
    }

    /// Computes Hamming distance between a pool entry and an arbitrary primal vector.
    pub fn hamming_distance_to_primal(&self, idx: usize, primal: &[f64]) -> usize {
        let entry = &self.entries[idx];
        let mut dist = 0usize;
        for (k, &orig_j) in self.integral_cols.iter().enumerate() {
            if entry.int_values[k] != rounded_i64(primal[orig_j]) {
                dist += 1;
            }
        }
        dist
    }

    /// Inserts a feasible solution after verifying full MIP feasibility and exact objective on `mip`.
    pub fn insert_verified(
        &mut self,
        mip: &MipProblem,
        primal: Vec<f64>,
        source: impl Into<String>,
        tol: &Tolerances,
    ) -> Result<InsertOutcome, PoolError> {
        if primal.len() != self.n_cols {
            return Err(PoolError::DimensionMismatch {
                expected: self.n_cols,
                actual: primal.len(),
            });
        }
        if !verify_mip_feasible(mip, &primal, tol) {
            return Err(PoolError::InfeasibleSolution);
        }
        let obj = mip.lp.eval_obj(&primal);
        if !obj.is_finite() {
            return Err(PoolError::NonFiniteObjective);
        }
        Ok(self.insert(primal, obj, source))
    }

    /// Inserts an already-verified feasible solution into the pool.
    pub fn insert(
        &mut self,
        primal: Vec<f64>,
        obj: f64,
        source: impl Into<String>,
    ) -> InsertOutcome {
        assert_eq!(primal.len(), self.n_cols);
        assert!(obj.is_finite());

        let source_str = source.into();
        let (int_values, int_fingerprint) = self.extract_integer_signature(&primal);
        let prev_best_obj = self.best_obj();

        // Check for duplicate integer assignment.
        if let Some(pos) = self.find_duplicate(&int_values, int_fingerprint, &primal, obj) {
            if is_better(self.sense, obj, self.entries[pos].obj, self.config.obj_tol) {
                self.entries[pos].primal = primal;
                self.entries[pos].obj = obj;
                self.entries[pos].source = source_str;
                self.sort_and_refresh_diversity();
                let is_new_best = match prev_best_obj {
                    None => true,
                    Some(b) => is_better(self.sense, obj, b, self.config.obj_tol),
                };
                return if is_new_best {
                    InsertOutcome::NewIncumbent
                } else {
                    InsertOutcome::ImprovedExisting
                };
            }
            return InsertOutcome::Duplicate;
        }

        let id = self.next_id;
        self.next_id += 1;

        let candidate = PoolEntry {
            id,
            primal,
            obj,
            int_fingerprint,
            int_values,
            diversity_score: 1.0,
            source: source_str,
        };

        let is_new_best = match prev_best_obj {
            None => true,
            Some(b) => is_better(self.sense, obj, b, self.config.obj_tol),
        };

        if self.entries.len() < self.config.max_size {
            self.entries.push(candidate);
            self.sort_and_refresh_diversity();
            return if is_new_best {
                InsertOutcome::NewIncumbent
            } else {
                InsertOutcome::Added
            };
        }

        // Pool is full: temporarily add, recompute scores, and evict the weakest non-elite entry
        // (or reject candidate if it itself is the weakest).
        self.entries.push(candidate);
        self.sort_and_refresh_diversity();
        let victim = self.select_eviction_victim();
        let victim_id = self.entries[victim].id;
        self.entries.remove(victim);
        self.recompute_diversity_scores();

        if victim_id == id {
            InsertOutcome::RejectedFull
        } else if is_new_best {
            InsertOutcome::NewIncumbent
        } else {
            InsertOutcome::Added
        }
    }

    /// Merges all entries from `other` into `self`. Returns the number of entries that were
    /// newly added or improved an existing entry.
    pub fn merge(&mut self, other: &SolutionPool) -> usize {
        assert_eq!(self.sense, other.sense);
        assert_eq!(self.n_cols, other.n_cols);
        let mut accepted = 0usize;
        for entry in &other.entries {
            match self.insert(entry.primal.clone(), entry.obj, entry.source.clone()) {
                InsertOutcome::NewIncumbent
                | InsertOutcome::Added
                | InsertOutcome::ImprovedExisting => {
                    accepted += 1;
                }
                InsertOutcome::Duplicate | InsertOutcome::RejectedFull => {}
            }
        }
        accepted
    }

    /// Selects up to `k` diverse entry indices using greedy max-min Hamming distance.
    ///
    /// Always starts from the best incumbent (index `0`), or when `rng` is provided and
    /// `entries.len() > k`, picks the first parent from the top elite band to vary crossover
    /// combinations across repeated calls while preserving high solution quality.
    pub fn select_diverse_subset(
        &self,
        k: usize,
        mut rng: Option<&mut Xoshiro256PlusPlus>,
    ) -> Vec<usize> {
        let n = self.entries.len();
        let target = k.min(n);
        if target == 0 {
            return Vec::new();
        }
        if target == n {
            return (0..n).collect();
        }

        let first = if let Some(ref mut r) = rng {
            let top_band = self.config.elite_count.min(n).min(3).max(1);
            r.next_usize(top_band)
        } else {
            0
        };

        let mut selected = Vec::with_capacity(target);
        selected.push(first);
        let mut chosen = vec![false; n];
        chosen[first] = true;

        let mut min_dist = vec![usize::MAX; n];
        for i in 0..n {
            if !chosen[i] {
                min_dist[i] = self.hamming_distance(first, i);
            }
        }

        while selected.len() < target {
            let mut best_idx = None;
            let mut best_score = f64::NEG_INFINITY;
            let denom = self.integral_cols.len().max(1) as f64;

            for i in 0..n {
                if chosen[i] {
                    continue;
                }
                let div = min_dist[i] as f64 / denom;
                // Mild quality preference so ties go to better-objective entries.
                let quality = 1.0 - (i as f64 / n as f64);
                let jitter = if let Some(ref mut r) = rng {
                    r.next_f64() * 1e-3
                } else {
                    0.0
                };
                let score = div + 0.15 * quality + jitter;
                if score > best_score {
                    best_score = score;
                    best_idx = Some(i);
                }
            }

            let next = match best_idx {
                Some(idx) => idx,
                None => break,
            };
            chosen[next] = true;
            selected.push(next);

            for i in 0..n {
                if !chosen[i] {
                    let d = self.hamming_distance(next, i);
                    if d < min_dist[i] {
                        min_dist[i] = d;
                    }
                }
            }
        }

        // Ensure best-objective selected parent comes first for clean tie-breaking.
        selected.sort_unstable();
        selected
    }

    fn find_duplicate(
        &self,
        int_values: &[i64],
        fingerprint: u64,
        primal: &[f64],
        obj: f64,
    ) -> Option<usize> {
        if self.integral_cols.is_empty() {
            // Pure LP fallback: treat identical objective + primal within tol as duplicate.
            return self.entries.iter().position(|e| {
                (e.obj - obj).abs() <= self.config.obj_tol
                    && e.primal
                        .iter()
                        .zip(primal.iter())
                        .all(|(&a, &b)| (a - b).abs() <= 1e-6)
            });
        }
        self.entries
            .iter()
            .position(|e| e.int_fingerprint == fingerprint && e.int_values == int_values)
    }

    fn sort_and_refresh_diversity(&mut self) {
        let sense = self.sense;
        self.entries.sort_by(|a, b| {
            let ord = match sense {
                Sense::Min => a.obj.total_cmp(&b.obj),
                Sense::Max => b.obj.total_cmp(&a.obj),
            };
            ord.then_with(|| a.id.cmp(&b.id))
        });
        self.recompute_diversity_scores();
    }

    fn recompute_diversity_scores(&mut self) {
        let n = self.entries.len();
        if n == 0 {
            return;
        }
        if n == 1 {
            self.entries[0].diversity_score = 1.0;
            return;
        }
        let denom = self.integral_cols.len().max(1) as f64;
        for i in 0..n {
            let mut min_d = usize::MAX;
            for j in 0..n {
                if i == j {
                    continue;
                }
                let d = hamming_i64(&self.entries[i].int_values, &self.entries[j].int_values);
                if d < min_d {
                    min_d = d;
                }
            }
            self.entries[i].diversity_score = (min_d as f64 / denom).clamp(0.0, 1.0);
        }
    }

    fn select_eviction_victim(&self) -> usize {
        let n = self.entries.len();
        debug_assert!(n > 1);
        // Protect top elite_count entries (capped at n - 1 so at least one non-elite exists).
        let start = self.config.elite_count.min(n - 1);
        let best_obj = self.entries[0].obj;
        let worst_obj = self.entries[n - 1].obj;
        let span = (worst_obj - best_obj).abs().max(1e-12);
        let dw = self.config.diversity_weight;

        let mut victim = n - 1;
        let mut lowest_retention = f64::INFINITY;

        for i in start..n {
            let e = &self.entries[i];
            let obj_gap = (e.obj - best_obj).abs() / span;
            let quality = (1.0 - obj_gap).clamp(0.0, 1.0);
            let retention = (1.0 - dw) * quality + dw * e.diversity_score;
            if retention < lowest_retention - 1e-12
                || ((retention - lowest_retention).abs() <= 1e-12 && i > victim)
            {
                lowest_retention = retention;
                victim = i;
            }
        }
        victim
    }
}

/// Thread-safe shared wrapper around `SolutionPool` for parallel Gen 3 B&B workers.
#[derive(Debug, Clone)]
pub struct SharedSolutionPool {
    inner: Arc<RwLock<SolutionPool>>,
}

impl SharedSolutionPool {
    pub fn new(pool: SolutionPool) -> Self {
        Self {
            inner: Arc::new(RwLock::new(pool)),
        }
    }

    pub fn for_problem(mip: &MipProblem, config: PoolConfig) -> Self {
        Self::new(SolutionPool::for_problem(mip, config))
    }

    pub fn insert(
        &self,
        primal: Vec<f64>,
        obj: f64,
        source: impl Into<String>,
    ) -> InsertOutcome {
        let mut guard = self.inner.write().expect("SharedSolutionPool lock poisoned");
        guard.insert(primal, obj, source)
    }

    pub fn insert_verified(
        &self,
        mip: &MipProblem,
        primal: Vec<f64>,
        source: impl Into<String>,
        tol: &Tolerances,
    ) -> Result<InsertOutcome, PoolError> {
        let mut guard = self.inner.write().expect("SharedSolutionPool lock poisoned");
        guard.insert_verified(mip, primal, source, tol)
    }

    pub fn merge_from(&self, other: &SolutionPool) -> usize {
        let mut guard = self.inner.write().expect("SharedSolutionPool lock poisoned");
        guard.merge(other)
    }

    pub fn best(&self) -> Option<PoolEntry> {
        let guard = self.inner.read().expect("SharedSolutionPool lock poisoned");
        guard.best().cloned()
    }

    pub fn best_obj(&self) -> Option<f64> {
        let guard = self.inner.read().expect("SharedSolutionPool lock poisoned");
        guard.best_obj()
    }

    pub fn len(&self) -> usize {
        let guard = self.inner.read().expect("SharedSolutionPool lock poisoned");
        guard.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn snapshot(&self) -> SolutionPool {
        let guard = self.inner.read().expect("SharedSolutionPool lock poisoned");
        guard.clone()
    }
}

#[inline]
pub(crate) fn rounded_i64(val: f64) -> i64 {
    let r = val.round();
    if r >= i64::MAX as f64 {
        i64::MAX
    } else if r <= i64::MIN as f64 {
        i64::MIN
    } else {
        r as i64
    }
}

#[inline]
fn hamming_i64(a: &[i64], b: &[i64]) -> usize {
    debug_assert_eq!(a.len(), b.len());
    let mut dist = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x != y {
            dist += 1;
        }
    }
    dist
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}
