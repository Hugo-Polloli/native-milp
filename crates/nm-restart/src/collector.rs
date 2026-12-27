//! Thread-safe global discovery collector and zero-overhead [`nm_bb_tree::NodeEvaluator`]
//! wrapper for live pilot monitoring and post-pilot harvesting.
//!
//! [`HarvestingEvaluator`] wraps any `nm_bb_tree::NodeEvaluator` (such as `BcNodeEvaluator`)
//! without modifying `nm-bb-tree` or `nm-node`:
//! - Fast path checks `shared.discovery_seq() != cursor` with a single lock-free `AtomicU64` load.
//! - Every globally valid bound tightening and cut broadcast into `SharedState` is captured into
//!   [`DiscoveryHarvestBuffer`].
//! - Optionally attaches a [`LivePilotConfig`] monitor: at the end of the pilot window
//!   (`pilot_nodes` or `pilot_time_s`), exactly one worker evaluates [`RestartPolicy::evaluate`].
//!   If `Restart` triggers, it calls `shared.request_stop()` cleanly; if `Continue` is returned,
//!   the B&B tree keeps running uninterrupted with zero wasted pilot nodes!

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nm_bb_tree::{BbNode, GlobalDiscovery, NodeEvaluator, NodeOutcome, SharedState};
use nm_core::{compute_mip_gap, Cut, CutKind, MipProblem, Sense, Tolerances};

use crate::harvest::{from_min_sense_bound, HarvestedKnowledge};
use crate::policy::{PilotSnapshot, RestartDecision, RestartPolicy};

/// Configuration enabling in-tree live pilot monitoring inside [`DiscoveryHarvestBuffer`].
///
/// When attached, the B&B tree runs with its full time/node budget and stops cleanly via
/// `shared.request_stop()` ONLY if the pilot window triggers a restart.
#[derive(Debug, Clone)]
pub struct LivePilotConfig {
    /// Snapshot of the restart policy at the start of this search round.
    pub policy: RestartPolicy,
    /// Optimization sense of the problem.
    pub sense: Sense,
    /// Number of active (unfixed) integer/binary variables at the start of this round.
    pub n_active_integers: usize,
    /// Node count threshold at which the pilot decision is evaluated.
    pub pilot_nodes: u64,
    /// Wall-clock duration in seconds at which the pilot decision is evaluated.
    pub pilot_time_s: f64,
    /// Whether an incumbent already existed before this round started.
    pub root_had_incumbent: bool,
    /// Relative MIP optimality gap at the start of this round (`f64::INFINITY` if none).
    pub initial_gap: f64,
    /// Total wall-clock seconds already elapsed before this round started.
    pub prior_elapsed_s: f64,
    /// Overall solve wall-clock time limit in seconds, if configured.
    pub total_time_limit_s: Option<f64>,
}

struct LivePilotMonitor {
    cfg: LivePilotConfig,
    checked: AtomicBool,
    decision: Mutex<Option<RestartDecision>>,
}

struct BufferInner {
    global_lb: Vec<f64>,
    global_ub: Vec<f64>,
    int_fixed_flags: Vec<bool>,
    global_cuts: Vec<Arc<Cut>>,
    /// Highest `SharedState` discovery sequence number already folded into `global_cuts`,
    /// preventing duplicate cut storage when multiple workers drain overlapping sequences.
    max_seq_folded: u64,
}

/// Thread-safe collector accumulating globally valid variable bound tightenings and cuts
/// published into `nm_bb_tree::SharedState` across all parallel worker threads.
pub struct DiscoveryHarvestBuffer {
    n_cols: usize,
    max_conflict_cut_nnz: usize,
    tol: Tolerances,
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    is_integral: Vec<bool>,
    inner: Mutex<BufferInner>,
    int_vars_fixed: AtomicUsize,
    bounds_tightened: AtomicUsize,
    short_conflict_cuts: AtomicUsize,
    total_global_cuts: AtomicUsize,
    live_monitor: Option<LivePilotMonitor>,
}

impl DiscoveryHarvestBuffer {
    /// Creates a new `DiscoveryHarvestBuffer` sized for `mip`.
    pub fn for_mip(mip: &MipProblem, max_conflict_cut_nnz: usize, tol: Tolerances) -> Self {
        let n = mip.n_cols();
        let orig_lb = mip.lp.lower.clone();
        let orig_ub = mip.lp.upper.clone();
        let is_integral: Vec<bool> = mip.var_types.iter().map(|vt| vt.is_integral()).collect();
        let mut int_fixed_flags = vec![false; n];
        for j in 0..n {
            if is_integral[j]
                && orig_lb[j].is_finite()
                && orig_ub[j].is_finite()
                && (orig_ub[j] - orig_lb[j]) <= tol.feas
            {
                int_fixed_flags[j] = true;
            }
        }
        Self {
            n_cols: n,
            max_conflict_cut_nnz,
            tol,
            orig_lb,
            orig_ub,
            is_integral,
            inner: Mutex::new(BufferInner {
                global_lb: vec![f64::NEG_INFINITY; n],
                global_ub: vec![f64::INFINITY; n],
                int_fixed_flags,
                global_cuts: Vec::new(),
                max_seq_folded: 0,
            }),
            int_vars_fixed: AtomicUsize::new(0),
            bounds_tightened: AtomicUsize::new(0),
            short_conflict_cuts: AtomicUsize::new(0),
            total_global_cuts: AtomicUsize::new(0),
            live_monitor: None,
        }
    }

    /// Attaches a [`LivePilotConfig`] so [`HarvestingEvaluator`] automatically evaluates the
    /// restart policy once the pilot window completes and stops the B&B tree ONLY if a restart
    /// is triggered.
    pub fn with_live_pilot(mut self, cfg: LivePilotConfig) -> Self {
        self.live_monitor = Some(LivePilotMonitor {
            cfg,
            checked: AtomicBool::new(false),
            decision: Mutex::new(None),
        });
        self
    }

    /// Lock-free count of previously unfixed integer/binary variables globally fixed so far.
    #[inline]
    pub fn int_vars_fixed(&self) -> usize {
        self.int_vars_fixed.load(Ordering::Acquire)
    }

    /// Lock-free count of global bound tightening events recorded so far.
    #[inline]
    pub fn bounds_tightened(&self) -> usize {
        self.bounds_tightened.load(Ordering::Acquire)
    }

    /// Lock-free count of short globally valid conflict cuts recorded so far.
    #[inline]
    pub fn short_conflict_cuts(&self) -> usize {
        self.short_conflict_cuts.load(Ordering::Acquire)
    }

    /// Lock-free count of all globally valid cuts recorded so far.
    #[inline]
    pub fn total_global_cuts(&self) -> usize {
        self.total_global_cuts.load(Ordering::Acquire)
    }

    /// Returns the live pilot decision if a live pilot monitor was attached and evaluated.
    pub fn live_decision(&self) -> Option<RestartDecision> {
        self.live_monitor.as_ref().and_then(|m| {
            m.decision
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        })
    }

    /// Returns `true` if the live pilot monitor triggered a root restart and requested stop.
    pub fn live_restart_triggered(&self) -> bool {
        self.live_decision()
            .map(|d| d.is_restart())
            .unwrap_or(false)
    }

    /// Directly records a globally valid bound tightening `(col, lb, ub)`.
    pub fn record_bound_tightening(&self, col: usize, lb: f64, ub: f64) {
        if col >= self.n_cols {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.apply_bound_locked(&mut guard, col, lb, ub);
    }

    /// Directly records a globally valid cutting plane or conflict clause.
    pub fn record_cut(&self, cut: Arc<Cut>) {
        if cut.is_local || !cut.rhs.is_finite() {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        self.apply_cut_locked(&mut guard, cut);
    }

    /// Drains new discoveries from `shared` starting after `*worker_cursor`, folding them into
    /// this buffer without duplicating cuts across worker threads.
    pub fn drain_from_shared(
        &self,
        shared: &SharedState,
        worker_cursor: &mut u64,
        scratch: &mut Vec<GlobalDiscovery>,
    ) {
        let head = shared.discovery_seq();
        if head <= *worker_cursor {
            return;
        }
        scratch.clear();
        let drained = shared.drain_discoveries(worker_cursor, scratch);
        if drained == 0 {
            return;
        }
        let new_cursor = *worker_cursor;
        // Exact starting sequence number of the contiguous drained slice, even after ring
        // wraparound (`drained < new_cursor - prev_cursor`).
        let base_seq = new_cursor.saturating_sub(drained as u64);

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // Always fold bound tightenings (idempotent monotonic max/min).
        // For cuts, only fold items whose exact sequence number is strictly newer than
        // `max_seq_folded` so parallel workers draining overlapping windows never duplicate
        // or drop cuts after ring wraparound.
        for (idx, item) in scratch.drain(..).enumerate() {
            let item_seq = base_seq.saturating_add(1 + idx as u64);
            match item {
                GlobalDiscovery::BoundTightening { col, lower, upper } => {
                    self.apply_bound_locked(&mut guard, col as usize, lower, upper);
                }
                GlobalDiscovery::Cut(cut_arc) => {
                    if item_seq > guard.max_seq_folded {
                        self.apply_cut_locked(&mut guard, cut_arc);
                    }
                }
            }
        }
        if new_cursor > guard.max_seq_folded {
            guard.max_seq_folded = new_cursor;
        }
    }

    /// Extracts a [`HarvestedKnowledge`] snapshot from everything accumulated in this buffer,
    /// optionally seeded with an incumbent and dual bound in `mip.lp.sense`.
    pub fn to_harvested_knowledge(
        &self,
        mip: &MipProblem,
        incumbent_primal: Option<Vec<f64>>,
        dual_bound: f64,
        bounds_used_cutoff: Option<f64>,
    ) -> HarvestedKnowledge {
        let mut hk = HarvestedKnowledge::for_mip(mip);
        hk.merge_dual_bound(mip.lp.sense, dual_bound);
        hk.bounds_used_cutoff = bounds_used_cutoff;

        {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            for j in 0..self.n_cols.min(hk.n_cols) {
                hk.record_bound(j, guard.global_lb[j], guard.global_ub[j]);
            }
            for cut_arc in &guard.global_cuts {
                hk.record_cut((**cut_arc).clone());
            }
        }

        if let Some(primal) = incumbent_primal {
            hk.record_incumbent(mip, primal, &self.tol);
        }

        hk
    }

    /// Evaluates the attached live pilot monitor (if any) once `pilot_nodes` or `pilot_time_s`
    /// is reached. Calls `shared.request_stop()` if and only if a restart triggers.
    fn maybe_evaluate_live_pilot(
        &self,
        shared: &SharedState,
        worker_cursor: &mut u64,
        scratch: &mut Vec<GlobalDiscovery>,
    ) {
        let Some(ref monitor) = self.live_monitor else {
            return;
        };
        if monitor.checked.load(Ordering::Relaxed) || shared.is_stop_requested() {
            return;
        }

        let nodes = shared.nodes_evaluated();
        let elapsed_round_s = shared.elapsed().as_secs_f64();
        let reached_window = nodes >= monitor.cfg.pilot_nodes
            || (monitor.cfg.pilot_time_s > 0.0 && elapsed_round_s >= monitor.cfg.pilot_time_s);
        if !reached_window {
            return;
        }

        if monitor
            .checked
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        // Ensure all discoveries published up to this moment are reflected in our counters.
        self.drain_from_shared(shared, worker_cursor, scratch);

        let min_inc = shared.incumbent_obj();
        let min_dual = shared.global_dual_bound();
        let has_incumbent = min_inc.is_finite();
        let sense = monitor.cfg.sense;
        let current_gap = if has_incumbent && min_dual.is_finite() {
            let inc_s = from_min_sense_bound(min_inc, sense);
            let dual_s = from_min_sense_bound(min_dual, sense);
            compute_mip_gap(inc_s, dual_s, sense)
        } else {
            f64::INFINITY
        };

        let snapshot = PilotSnapshot {
            sense,
            n_active_integers: monitor.cfg.n_active_integers,
            nodes_evaluated: nodes,
            elapsed_round_s,
            total_elapsed_s: monitor.cfg.prior_elapsed_s + elapsed_round_s,
            total_time_limit_s: monitor.cfg.total_time_limit_s,
            root_had_incumbent: monitor.cfg.root_had_incumbent,
            initial_gap: monitor.cfg.initial_gap,
            current_gap,
            has_incumbent,
            new_global_int_fixings: self.int_vars_fixed(),
            new_global_bound_tightenings: self.bounds_tightened(),
            new_short_global_conflict_cuts: self.short_conflict_cuts(),
            tree_exhausted: false,
        };

        let decision = monitor.cfg.policy.evaluate(&snapshot);
        let should_stop = decision.is_restart();
        *monitor.decision.lock().unwrap_or_else(|e| e.into_inner()) = Some(decision);
        if should_stop {
            shared.request_stop();
        }
    }

    fn apply_bound_locked(&self, guard: &mut BufferInner, col: usize, lb: f64, ub: f64) {
        if col >= self.n_cols {
            return;
        }
        let mut improved = false;
        let eff_lo_before = self.orig_lb[col].max(guard.global_lb[col]);
        let eff_hi_before = self.orig_ub[col].min(guard.global_ub[col]);

        if lb.is_finite() && lb > eff_lo_before + 1e-12 {
            guard.global_lb[col] = lb;
            improved = true;
        }
        if ub.is_finite() && ub < eff_hi_before - 1e-12 {
            guard.global_ub[col] = ub;
            improved = true;
        }

        if improved {
            self.bounds_tightened.fetch_add(1, Ordering::Relaxed);
            if self.is_integral[col] && !guard.int_fixed_flags[col] {
                let mut eff_lo = self.orig_lb[col].max(guard.global_lb[col]);
                let mut eff_hi = self.orig_ub[col].min(guard.global_ub[col]);
                if eff_lo.is_finite() {
                    eff_lo = (eff_lo - self.tol.int).ceil().max(eff_lo);
                }
                if eff_hi.is_finite() {
                    eff_hi = (eff_hi + self.tol.int).floor().min(eff_hi);
                }
                if eff_lo.is_finite() && eff_hi.is_finite() && (eff_hi - eff_lo) <= self.tol.feas {
                    guard.int_fixed_flags[col] = true;
                    self.int_vars_fixed.fetch_add(1, Ordering::Release);
                }
            }
        }
    }

    fn apply_cut_locked(&self, guard: &mut BufferInner, cut: Arc<Cut>) {
        if cut.is_local || !cut.rhs.is_finite() || cut.nnz() == 0 {
            return;
        }
        let is_short_conflict =
            cut.kind == CutKind::Conflict && cut.nnz() <= self.max_conflict_cut_nnz;
        guard.global_cuts.push(cut);
        self.total_global_cuts.fetch_add(1, Ordering::Relaxed);
        if is_short_conflict {
            self.short_conflict_cuts.fetch_add(1, Ordering::Release);
        }
    }
}

/// Zero-overhead [`NodeEvaluator`] wrapper that captures all global discoveries broadcast to
/// `nm_bb_tree::SharedState` into a shared [`DiscoveryHarvestBuffer`] and optionally drives
/// live pilot restart monitoring.
pub struct HarvestingEvaluator<E: NodeEvaluator> {
    inner: E,
    buffer: Arc<DiscoveryHarvestBuffer>,
    cursor: u64,
    scratch: Vec<GlobalDiscovery>,
}

impl<E: NodeEvaluator> HarvestingEvaluator<E> {
    /// Wraps `inner` with the given shared [`DiscoveryHarvestBuffer`].
    pub fn new(inner: E, buffer: Arc<DiscoveryHarvestBuffer>) -> Self {
        Self {
            inner,
            buffer,
            cursor: 0,
            scratch: Vec::new(),
        }
    }

    /// Borrows the wrapped inner evaluator.
    #[inline]
    pub fn inner(&self) -> &E {
        &self.inner
    }

    /// Mutably borrows the wrapped inner evaluator.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut E {
        &mut self.inner
    }

    /// Unwraps and returns the inner evaluator.
    #[inline]
    pub fn into_inner(self) -> E {
        self.inner
    }

    /// Borrows the shared harvest buffer.
    #[inline]
    pub fn buffer(&self) -> &Arc<DiscoveryHarvestBuffer> {
        &self.buffer
    }
}

impl<E: NodeEvaluator> NodeEvaluator for HarvestingEvaluator<E> {
    fn evaluate_node(&mut self, node: &BbNode, cutoff: f64, shared: &SharedState) -> NodeOutcome {
        let outcome = self.inner.evaluate_node(node, cutoff, shared);

        // Wait-free fast check: only lock the buffer when new global discoveries arrived.
        if shared.discovery_seq() != self.cursor {
            self.buffer
                .drain_from_shared(shared, &mut self.cursor, &mut self.scratch);
        }

        self.buffer
            .maybe_evaluate_live_pilot(shared, &mut self.cursor, &mut self.scratch);

        outcome
    }

    fn take_lp_iters(&mut self) -> u64 {
        self.inner.take_lp_iters()
    }
}
