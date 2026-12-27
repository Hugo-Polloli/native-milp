//! Pseudocost, inference, cutoff, and conflict score management for MILP Branch-and-Bound.
//!
//! Tracks exact observation sums and counts per variable so parallel Branch-and-Bound workers
//! can accumulate local [`PseudocostDelta`] batches without locking and merge them
//! associatively into a shared [`PseudocostManager`].

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use nm_core::{Tolerances, VarType, INT_TOL};

/// Score aggregation rule combining down-branch and up-branch objective degradations
/// `(d_down, d_up)` into a single branching score (Achterberg, 2007).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScoreRule {
    /// Achterberg product score: `max(d_down, eps) * max(d_up, eps)`.
    Product { eps: f64 },
    /// Weighted linear combination: `(1 - mu) * min(d_down, d_up) + mu * max(d_down, d_up)`.
    /// Classic default uses `mu = 1.0 / 6.0`.
    Weighted { mu: f64 },
}

impl Default for ScoreRule {
    fn default() -> Self {
        Self::Product { eps: 1e-6 }
    }
}

impl ScoreRule {
    /// Classic weighted score with `mu = 1/6`.
    pub const fn weighted_default() -> Self {
        Self::Weighted { mu: 1.0 / 6.0 }
    }

    /// Evaluates the score for non-negative branch degradations `(d_down, d_up)`.
    #[inline]
    pub fn evaluate(self, d_down: f64, d_up: f64) -> f64 {
        let dd = if d_down.is_finite() {
            d_down.max(0.0)
        } else {
            0.0
        };
        let du = if d_up.is_finite() {
            d_up.max(0.0)
        } else {
            0.0
        };
        match self {
            ScoreRule::Product { eps } => {
                let e = eps.max(1e-12);
                dd.max(e) * du.max(e)
            }
            ScoreRule::Weighted { mu } => {
                let m = mu.clamp(0.0, 1.0);
                let lo = dd.min(du);
                let hi = dd.max(du);
                (1.0 - m) * lo + m * hi
            }
        }
    }
}

/// Weights for hybrid Achterberg scoring combining pseudocost, inference, conflict, and cutoff scores.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HybridWeights {
    pub pseudocost: f64,
    pub inference: f64,
    pub conflict: f64,
    pub cutoff: f64,
}

impl Default for HybridWeights {
    fn default() -> Self {
        Self {
            pseudocost: 1.0,
            inference: 1e-4,
            conflict: 1e-2,
            cutoff: 1e-3,
        }
    }
}

/// Configuration for [`PseudocostManager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudocostConfig {
    /// Score combination rule (`Product` or `Weighted`).
    pub score_rule: ScoreRule,
    /// Fallback unit pseudocost used when no observations exist anywhere yet.
    pub default_pseudocost: f64,
    /// Minimum fractional distance `f` required to divide `delta_obj / f` safely.
    pub min_frac_for_update: f64,
    /// Decay factor in `(0, 1)` applied to VSIDS conflict scores via bump growth.
    pub conflict_decay: f64,
    /// Hybrid component weights.
    pub hybrid_weights: HybridWeights,
}

impl Default for PseudocostConfig {
    fn default() -> Self {
        Self {
            score_rule: ScoreRule::default(),
            default_pseudocost: 1.0,
            min_frac_for_update: INT_TOL,
            conflict_decay: 0.95,
            hybrid_weights: HybridWeights::default(),
        }
    }
}

/// Per-variable delta accumulated locally by a parallel worker before merging.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VarPseudocostDelta {
    pub psi_down_sum: f64,
    pub psi_up_sum: f64,
    pub n_down: u32,
    pub n_up: u32,
    pub inference_down_sum: f64,
    pub inference_up_sum: f64,
    pub n_inf_down: u32,
    pub n_inf_up: u32,
    pub cutoff_down: u32,
    pub cutoff_up: u32,
    pub conflict_delta: f64,
}

impl VarPseudocostDelta {
    /// Merges `other` into `self` component-wise.
    #[inline]
    pub fn merge_assign(&mut self, other: &Self) {
        self.psi_down_sum += other.psi_down_sum;
        self.psi_up_sum += other.psi_up_sum;
        self.n_down = self.n_down.saturating_add(other.n_down);
        self.n_up = self.n_up.saturating_add(other.n_up);
        self.inference_down_sum += other.inference_down_sum;
        self.inference_up_sum += other.inference_up_sum;
        self.n_inf_down = self.n_inf_down.saturating_add(other.n_inf_down);
        self.n_inf_up = self.n_inf_up.saturating_add(other.n_inf_up);
        self.cutoff_down = self.cutoff_down.saturating_add(other.cutoff_down);
        self.cutoff_up = self.cutoff_up.saturating_add(other.cutoff_up);
        self.conflict_delta += other.conflict_delta;
    }
}

/// Sparse, lock-free batch of pseudocost, inference, cutoff, and conflict updates
/// produced by a worker thread and merged into [`PseudocostManager`] via `merge_delta`.
#[derive(Debug, Clone, Default)]
pub struct PseudocostDelta {
    entries: BTreeMap<usize, VarPseudocostDelta>,
    min_frac_for_update: f64,
}

impl PseudocostDelta {
    /// Creates an empty delta batch with the default minimum fractionality guard (`INT_TOL`).
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            min_frac_for_update: INT_TOL,
        }
    }

    /// Creates an empty delta batch with an explicit minimum fractionality guard.
    pub fn with_min_frac(min_frac_for_update: f64) -> Self {
        Self {
            entries: BTreeMap::new(),
            min_frac_for_update: min_frac_for_update.max(1e-12),
        }
    }

    /// Returns `true` if no updates have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of distinct variables touched by this delta batch.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Clears all accumulated entries for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Records a down-branch objective degradation observation (`x_var <= floor(x*)`).
    pub fn record_down(&mut self, var: usize, frac_down: f64, delta_obj: f64) {
        if !frac_down.is_finite() || !delta_obj.is_finite() || frac_down < self.min_frac_for_update
        {
            return;
        }
        let unit = delta_obj.max(0.0) / frac_down;
        let e = self.entries.entry(var).or_default();
        e.psi_down_sum += unit;
        e.n_down = e.n_down.saturating_add(1);
    }

    /// Records an up-branch objective degradation observation (`x_var >= ceil(x*)`).
    pub fn record_up(&mut self, var: usize, frac_up: f64, delta_obj: f64) {
        if !frac_up.is_finite() || !delta_obj.is_finite() || frac_up < self.min_frac_for_update {
            return;
        }
        let unit = delta_obj.max(0.0) / frac_up;
        let e = self.entries.entry(var).or_default();
        e.psi_up_sum += unit;
        e.n_up = e.n_up.saturating_add(1);
    }

    /// Records domain-propagation inference work caused by branching on `var`.
    pub fn record_inference(&mut self, var: usize, is_up: bool, reductions: f64) {
        if !reductions.is_finite() || reductions < 0.0 {
            return;
        }
        let e = self.entries.entry(var).or_default();
        if is_up {
            e.inference_up_sum += reductions;
            e.n_inf_up = e.n_inf_up.saturating_add(1);
        } else {
            e.inference_down_sum += reductions;
            e.n_inf_down = e.n_inf_down.saturating_add(1);
        }
    }

    /// Records an immediate cutoff/infeasibility on the down (`is_up == false`) or up (`is_up == true`) branch.
    pub fn record_cutoff(&mut self, var: usize, is_up: bool) {
        let e = self.entries.entry(var).or_default();
        if is_up {
            e.cutoff_up = e.cutoff_up.saturating_add(1);
        } else {
            e.cutoff_down = e.cutoff_down.saturating_add(1);
        }
    }

    /// Records a conflict score bump on `var`.
    pub fn record_conflict(&mut self, var: usize, weight: f64) {
        if !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let e = self.entries.entry(var).or_default();
        e.conflict_delta += weight;
    }

    /// Merges another delta batch into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        for (&var, delta) in &other.entries {
            self.entries.entry(var).or_default().merge_assign(delta);
        }
    }

    /// Iterates over `(var, VarPseudocostDelta)` entries in ascending variable order.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &VarPseudocostDelta)> {
        self.entries.iter().map(|(&k, v)| (k, v))
    }
}

/// Per-variable pseudocost, inference, cutoff, and conflict score manager.
#[derive(Debug, Clone)]
pub struct PseudocostManager {
    n_vars: usize,
    config: PseudocostConfig,
    psi_down_sum: Vec<f64>,
    psi_up_sum: Vec<f64>,
    n_down: Vec<u32>,
    n_up: Vec<u32>,
    global_down_sum: f64,
    global_down_count: u64,
    global_up_sum: f64,
    global_up_count: u64,
    inference_down_sum: Vec<f64>,
    inference_up_sum: Vec<f64>,
    n_inf_down: Vec<u32>,
    n_inf_up: Vec<u32>,
    cutoff_down: Vec<u32>,
    cutoff_up: Vec<u32>,
    conflict_score: Vec<f64>,
    conflict_bump: f64,
    max_conflict_score: f64,
    max_inference_score: f64,
    max_cutoff_score: f64,
}

impl PseudocostManager {
    /// Creates a new manager for `n_vars` variables using default configuration.
    pub fn new(n_vars: usize) -> Self {
        Self::with_config(n_vars, PseudocostConfig::default())
    }

    /// Creates a new manager for `n_vars` variables with custom [`PseudocostConfig`].
    pub fn with_config(n_vars: usize, config: PseudocostConfig) -> Self {
        Self {
            n_vars,
            config,
            psi_down_sum: vec![0.0; n_vars],
            psi_up_sum: vec![0.0; n_vars],
            n_down: vec![0; n_vars],
            n_up: vec![0; n_vars],
            global_down_sum: 0.0,
            global_down_count: 0,
            global_up_sum: 0.0,
            global_up_count: 0,
            inference_down_sum: vec![0.0; n_vars],
            inference_up_sum: vec![0.0; n_vars],
            n_inf_down: vec![0; n_vars],
            n_inf_up: vec![0; n_vars],
            cutoff_down: vec![0; n_vars],
            cutoff_up: vec![0; n_vars],
            conflict_score: vec![0.0; n_vars],
            conflict_bump: 1.0,
            max_conflict_score: 0.0,
            max_inference_score: 0.0,
            max_cutoff_score: 0.0,
        }
    }

    /// Number of tracked variables.
    #[inline]
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Returns the active configuration.
    #[inline]
    pub fn config(&self) -> &PseudocostConfig {
        &self.config
    }

    /// Updates the score rule in place.
    #[inline]
    pub fn set_score_rule(&mut self, rule: ScoreRule) {
        self.config.score_rule = rule;
    }

    /// Records a down-branch observation for `var` (`x_var <= floor(x*)`).
    pub fn update_down(&mut self, var: usize, frac_down: f64, delta_obj: f64) {
        debug_assert!(var < self.n_vars);
        if var >= self.n_vars
            || !frac_down.is_finite()
            || !delta_obj.is_finite()
            || frac_down < self.config.min_frac_for_update
        {
            return;
        }
        let unit = delta_obj.max(0.0) / frac_down;
        self.psi_down_sum[var] += unit;
        self.n_down[var] = self.n_down[var].saturating_add(1);
        self.global_down_sum += unit;
        self.global_down_count = self.global_down_count.saturating_add(1);
    }

    /// Records an up-branch observation for `var` (`x_var >= ceil(x*)`).
    pub fn update_up(&mut self, var: usize, frac_up: f64, delta_obj: f64) {
        debug_assert!(var < self.n_vars);
        if var >= self.n_vars
            || !frac_up.is_finite()
            || !delta_obj.is_finite()
            || frac_up < self.config.min_frac_for_update
        {
            return;
        }
        let unit = delta_obj.max(0.0) / frac_up;
        self.psi_up_sum[var] += unit;
        self.n_up[var] = self.n_up[var].saturating_add(1);
        self.global_up_sum += unit;
        self.global_up_count = self.global_up_count.saturating_add(1);
    }

    /// Records domain-propagation inference reductions observed when branching on `var`.
    pub fn record_inference(&mut self, var: usize, is_up: bool, reductions: f64) {
        if var >= self.n_vars || !reductions.is_finite() || reductions < 0.0 {
            return;
        }
        if is_up {
            self.inference_up_sum[var] += reductions;
            self.n_inf_up[var] = self.n_inf_up[var].saturating_add(1);
        } else {
            self.inference_down_sum[var] += reductions;
            self.n_inf_down[var] = self.n_inf_down[var].saturating_add(1);
        }
        let avg = self.inference_score(var);
        if avg > self.max_inference_score {
            self.max_inference_score = avg;
        }
    }

    /// Records a cutoff or infeasibility observed when branching on `var`.
    pub fn record_cutoff(&mut self, var: usize, is_up: bool) {
        if var >= self.n_vars {
            return;
        }
        if is_up {
            self.cutoff_up[var] = self.cutoff_up[var].saturating_add(1);
        } else {
            self.cutoff_down[var] = self.cutoff_down[var].saturating_add(1);
        }
        let c = self.cutoff_score(var);
        if c > self.max_cutoff_score {
            self.max_cutoff_score = c;
        }
    }

    /// Bumps the VSIDS conflict activity score for `var` by `self.conflict_bump * weight`.
    pub fn bump_conflict(&mut self, var: usize, weight: f64) {
        if var >= self.n_vars || !weight.is_finite() || weight <= 0.0 {
            return;
        }
        let inc = self.conflict_bump * weight;
        self.conflict_score[var] += inc;
        if self.conflict_score[var] > self.max_conflict_score {
            self.max_conflict_score = self.conflict_score[var];
        }
        if self.conflict_score[var] > 1e100 {
            self.rescale_conflicts();
        }
    }

    /// Applies one VSIDS decay step (implemented by scaling `conflict_bump /= decay`).
    pub fn decay_conflicts(&mut self) {
        let decay = self.config.conflict_decay.clamp(0.01, 0.9999);
        self.conflict_bump /= decay;
        if self.conflict_bump > 1e100 {
            self.rescale_conflicts();
        }
    }

    fn rescale_conflicts(&mut self) {
        const SCALE: f64 = 1e-100;
        for s in &mut self.conflict_score {
            *s *= SCALE;
        }
        self.conflict_bump *= SCALE;
        self.max_conflict_score *= SCALE;
    }

    /// Merges a worker's [`PseudocostDelta`] batch associatively into `self`.
    pub fn merge_delta(&mut self, delta: &PseudocostDelta) {
        for (var, d) in delta.iter() {
            if var >= self.n_vars {
                continue;
            }
            if d.n_down > 0 && d.psi_down_sum.is_finite() {
                self.psi_down_sum[var] += d.psi_down_sum;
                self.n_down[var] = self.n_down[var].saturating_add(d.n_down);
                self.global_down_sum += d.psi_down_sum;
                self.global_down_count = self.global_down_count.saturating_add(d.n_down as u64);
            }
            if d.n_up > 0 && d.psi_up_sum.is_finite() {
                self.psi_up_sum[var] += d.psi_up_sum;
                self.n_up[var] = self.n_up[var].saturating_add(d.n_up);
                self.global_up_sum += d.psi_up_sum;
                self.global_up_count = self.global_up_count.saturating_add(d.n_up as u64);
            }
            if d.n_inf_down > 0 && d.inference_down_sum.is_finite() {
                self.inference_down_sum[var] += d.inference_down_sum;
                self.n_inf_down[var] = self.n_inf_down[var].saturating_add(d.n_inf_down);
            }
            if d.n_inf_up > 0 && d.inference_up_sum.is_finite() {
                self.inference_up_sum[var] += d.inference_up_sum;
                self.n_inf_up[var] = self.n_inf_up[var].saturating_add(d.n_inf_up);
            }
            if d.n_inf_down > 0 || d.n_inf_up > 0 {
                let inf = self.inference_score(var);
                if inf > self.max_inference_score {
                    self.max_inference_score = inf;
                }
            }
            if d.cutoff_down > 0 || d.cutoff_up > 0 {
                self.cutoff_down[var] = self.cutoff_down[var].saturating_add(d.cutoff_down);
                self.cutoff_up[var] = self.cutoff_up[var].saturating_add(d.cutoff_up);
                let c = self.cutoff_score(var);
                if c > self.max_cutoff_score {
                    self.max_cutoff_score = c;
                }
            }
            if d.conflict_delta > 0.0 && d.conflict_delta.is_finite() {
                self.conflict_score[var] += d.conflict_delta * self.conflict_bump;
                if self.conflict_score[var] > self.max_conflict_score {
                    self.max_conflict_score = self.conflict_score[var];
                }
            }
        }
        if self.max_conflict_score > 1e100 {
            self.rescale_conflicts();
        }
    }

    /// Merges all statistics from another [`PseudocostManager`] of the same dimension.
    pub fn merge_from(&mut self, other: &Self) {
        assert_eq!(self.n_vars, other.n_vars, "variable dimension mismatch");
        for var in 0..self.n_vars {
            self.psi_down_sum[var] += other.psi_down_sum[var];
            self.psi_up_sum[var] += other.psi_up_sum[var];
            self.n_down[var] = self.n_down[var].saturating_add(other.n_down[var]);
            self.n_up[var] = self.n_up[var].saturating_add(other.n_up[var]);
            self.inference_down_sum[var] += other.inference_down_sum[var];
            self.inference_up_sum[var] += other.inference_up_sum[var];
            self.n_inf_down[var] = self.n_inf_down[var].saturating_add(other.n_inf_down[var]);
            self.n_inf_up[var] = self.n_inf_up[var].saturating_add(other.n_inf_up[var]);
            self.cutoff_down[var] = self.cutoff_down[var].saturating_add(other.cutoff_down[var]);
            self.cutoff_up[var] = self.cutoff_up[var].saturating_add(other.cutoff_up[var]);
            self.conflict_score[var] += other.conflict_score[var];
            let inf = self.inference_score(var);
            if inf > self.max_inference_score {
                self.max_inference_score = inf;
            }
            let c = self.cutoff_score(var);
            if c > self.max_cutoff_score {
                self.max_cutoff_score = c;
            }
            if self.conflict_score[var] > self.max_conflict_score {
                self.max_conflict_score = self.conflict_score[var];
            }
        }
        self.global_down_sum += other.global_down_sum;
        self.global_down_count = self
            .global_down_count
            .saturating_add(other.global_down_count);
        self.global_up_sum += other.global_up_sum;
        self.global_up_count = self.global_up_count.saturating_add(other.global_up_count);
        if self.max_conflict_score > 1e100 {
            self.rescale_conflicts();
        }
    }

    /// Global average down-branch unit pseudocost, or `default_pseudocost` if uninitialized.
    #[inline]
    pub fn global_psi_down(&self) -> f64 {
        if self.global_down_count > 0 {
            self.global_down_sum / (self.global_down_count as f64)
        } else if self.global_up_count > 0 {
            self.global_up_sum / (self.global_up_count as f64)
        } else {
            self.config.default_pseudocost
        }
    }

    /// Global average up-branch unit pseudocost, or `default_pseudocost` if uninitialized.
    #[inline]
    pub fn global_psi_up(&self) -> f64 {
        if self.global_up_count > 0 {
            self.global_up_sum / (self.global_up_count as f64)
        } else if self.global_down_count > 0 {
            self.global_down_sum / (self.global_down_count as f64)
        } else {
            self.config.default_pseudocost
        }
    }

    /// Unit down-branch pseudocost `psi_down(var)` with global average fallback.
    #[inline]
    pub fn psi_down(&self, var: usize) -> f64 {
        if self.n_down[var] > 0 {
            self.psi_down_sum[var] / (self.n_down[var] as f64)
        } else {
            self.global_psi_down()
        }
    }

    /// Unit up-branch pseudocost `psi_up(var)` with global average fallback.
    #[inline]
    pub fn psi_up(&self, var: usize) -> f64 {
        if self.n_up[var] > 0 {
            self.psi_up_sum[var] / (self.n_up[var] as f64)
        } else {
            self.global_psi_up()
        }
    }

    /// Down-branch observation count for `var`.
    #[inline]
    pub fn n_down(&self, var: usize) -> u32 {
        self.n_down[var]
    }

    /// Up-branch observation count for `var`.
    #[inline]
    pub fn n_up(&self, var: usize) -> u32 {
        self.n_up[var]
    }

    /// Minimum of `(n_down[var], n_up[var])`.
    #[inline]
    pub fn min_observations(&self, var: usize) -> u32 {
        self.n_down[var].min(self.n_up[var])
    }

    /// Returns `true` if both directions for `var` have at least `eta_rel` observations.
    #[inline]
    pub fn is_reliable(&self, var: usize, eta_rel: u32) -> bool {
        self.n_down[var] >= eta_rel && self.n_up[var] >= eta_rel
    }

    /// Average domain-propagation inference score across down and up branches for `var`.
    #[inline]
    pub fn inference_score(&self, var: usize) -> f64 {
        let down = if self.n_inf_down[var] > 0 {
            self.inference_down_sum[var] / (self.n_inf_down[var] as f64)
        } else {
            0.0
        };
        let up = if self.n_inf_up[var] > 0 {
            self.inference_up_sum[var] / (self.n_inf_up[var] as f64)
        } else {
            0.0
        };
        0.5 * (down + up)
    }

    /// Raw VSIDS conflict activity score for `var`.
    #[inline]
    pub fn conflict_score(&self, var: usize) -> f64 {
        self.conflict_score[var]
    }

    /// Total cutoff/infeasibility count across both branches for `var`.
    #[inline]
    pub fn cutoff_score(&self, var: usize) -> f64 {
        (self.cutoff_down[var] as f64) + (self.cutoff_up[var] as f64)
    }

    /// Normalized inference score in `[0.0, 1.0]`.
    #[inline]
    pub fn normalized_inference(&self, var: usize) -> f64 {
        if self.max_inference_score > 0.0 {
            (self.inference_score(var) / self.max_inference_score).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Normalized conflict score in `[0.0, 1.0]`.
    #[inline]
    pub fn normalized_conflict(&self, var: usize) -> f64 {
        if self.max_conflict_score > 0.0 {
            (self.conflict_score[var] / self.max_conflict_score).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Normalized cutoff score in `[0.0, 1.0]`.
    #[inline]
    pub fn normalized_cutoff(&self, var: usize) -> f64 {
        if self.max_cutoff_score > 0.0 {
            (self.cutoff_score(var) / self.max_cutoff_score).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Predicts `(d_down, d_up)` objective degradations for branching on `var` at `lp_val`.
    #[inline]
    pub fn predict_gains(&self, var: usize, lp_val: f64) -> (f64, f64) {
        let f_down = (lp_val - lp_val.floor()).clamp(0.0, 1.0);
        let f_up = (lp_val.ceil() - lp_val).clamp(0.0, 1.0);
        (f_down * self.psi_down(var), f_up * self.psi_up(var))
    }

    /// Computes the pseudocost branching score for `(d_down, d_up)` under the configured [`ScoreRule`].
    #[inline]
    pub fn score_gains(&self, d_down: f64, d_up: f64) -> f64 {
        self.config.score_rule.evaluate(d_down, d_up)
    }

    /// Computes the predicted pseudocost branching score for `var` at `lp_val`.
    #[inline]
    pub fn score_var(&self, var: usize, lp_val: f64) -> f64 {
        let (d_down, d_up) = self.predict_gains(var, lp_val);
        self.score_gains(d_down, d_up)
    }

    /// Computes the Achterberg hybrid score combining pseudocost score with normalized
    /// inference, conflict, and cutoff scores.
    #[inline]
    pub fn hybrid_score(&self, var: usize, d_down: f64, d_up: f64) -> f64 {
        let w = self.config.hybrid_weights;
        let ps = self.score_gains(d_down, d_up);
        w.pseudocost * ps
            + w.inference * self.normalized_inference(var)
            + w.conflict * self.normalized_conflict(var)
            + w.cutoff * self.normalized_cutoff(var)
    }
}

/// Thread-safe shared wrapper around [`PseudocostManager`] for parallel Branch-and-Bound workers.
#[derive(Debug, Clone)]
pub struct SharedPseudocostManager {
    inner: Arc<RwLock<PseudocostManager>>,
}

impl SharedPseudocostManager {
    /// Creates a new shared manager with default configuration.
    pub fn new(n_vars: usize) -> Self {
        Self {
            inner: Arc::new(RwLock::new(PseudocostManager::new(n_vars))),
        }
    }

    /// Wraps an existing [`PseudocostManager`].
    pub fn from_manager(manager: PseudocostManager) -> Self {
        Self {
            inner: Arc::new(RwLock::new(manager)),
        }
    }

    /// Atomically merges a worker's [`PseudocostDelta`] into the shared state.
    pub fn merge_delta(&self, delta: &PseudocostDelta) {
        if delta.is_empty() {
            return;
        }
        let mut guard = self
            .inner
            .write()
            .expect("SharedPseudocostManager RwLock poisoned");
        guard.merge_delta(delta);
    }

    /// Returns a cloned local snapshot for lock-free worker reads.
    pub fn snapshot(&self) -> PseudocostManager {
        let guard = self
            .inner
            .read()
            .expect("SharedPseudocostManager RwLock poisoned");
        guard.clone()
    }

    /// Executes a read-only closure against the inner [`PseudocostManager`].
    pub fn read_with<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&PseudocostManager) -> R,
    {
        let guard = self
            .inner
            .read()
            .expect("SharedPseudocostManager RwLock poisoned");
        f(&guard)
    }

    /// Executes a mutable closure against the inner [`PseudocostManager`].
    pub fn write_with<F, R>(&self, f: F) -> R
    where
        F: FnOnce(&mut PseudocostManager) -> R,
    {
        let mut guard = self
            .inner
            .write()
            .expect("SharedPseudocostManager RwLock poisoned");
        f(&mut guard)
    }
}

/// Computes the classic Benichou / Forrest-Hirst-Tomlin primal objective estimate
/// (in minimization space) for a node given its LP relaxation value `lp_obj_min`,
/// variable types, primal solution `lp_primal`, and pseudocost estimates:
///
/// `estimate = lp_obj_min + sum_{j fractional} min(f_down_j * psi_down_j, f_up_j * psi_up_j)`.
pub fn compute_node_estimate(
    lp_obj_min: f64,
    var_types: &[VarType],
    lp_primal: &[f64],
    pscost: &PseudocostManager,
    tol: &Tolerances,
) -> f64 {
    let n = var_types.len().min(lp_primal.len()).min(pscost.n_vars());
    let mut est = lp_obj_min;
    for j in 0..n {
        if !var_types[j].is_integral() {
            continue;
        }
        let x = lp_primal[j];
        if !x.is_finite() || tol.is_integer(x) {
            continue;
        }
        let (d_down, d_up) = pscost.predict_gains(j, x);
        est += d_down.min(d_up);
    }
    est
}
