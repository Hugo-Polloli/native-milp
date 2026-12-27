use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use nm_core::{compute_mip_gap, Cut, Sense, Tolerances};

/// Stop reason recorded atomically by the parallel coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StopReason {
    None = 0,
    TreeExhausted = 1,
    TimeLimit = 2,
    NodeLimit = 3,
    EvaluatorLimit = 4,
    UserStop = 5,
}

impl StopReason {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => StopReason::TreeExhausted,
            2 => StopReason::TimeLimit,
            3 => StopReason::NodeLimit,
            4 => StopReason::EvaluatorLimit,
            5 => StopReason::UserStop,
            _ => StopReason::None,
        }
    }
}

/// Stored integer-feasible solution entry.
#[derive(Debug, Clone)]
pub struct SolutionRecord {
    pub primal: Vec<f64>,
    pub obj: f64,
    pub node_id: u64,
    pub worker_id: usize,
}

/// Callback hook notified whenever any worker discovers an integer-feasible solution.
///
/// Invoked outside the incumbent write lock so downstream consumers (such as LNS
/// `SharedSolutionPool` in Gen 2) can safely lock their own structures without deadlock.
pub trait SolutionPoolHook: Send + Sync {
    fn on_solution(&self, primal: &[f64], obj: f64, node_id: u64, worker_id: usize);
}

/// Globally valid discovery broadcast across worker threads via the ring buffer.
#[derive(Debug, Clone)]
pub enum GlobalDiscovery {
    /// Globally valid variable bound tightening `(col, lower, upper)`.
    BoundTightening { col: u32, lower: f64, upper: f64 },
    /// Globally valid cutting plane or conflict clause (`CutKind::Conflict`).
    Cut(Arc<Cut>),
}

/// Lock-free atomic global variable bound table used for fast O(1) lookups and
/// deduplication of redundant bound broadcasts.
struct AtomicBoundTable {
    lower: Vec<AtomicU64>,
    upper: Vec<AtomicU64>,
}

impl AtomicBoundTable {
    fn new(n_cols: usize) -> Self {
        let mut lower = Vec::with_capacity(n_cols);
        let mut upper = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            lower.push(AtomicU64::new(f64::NEG_INFINITY.to_bits()));
            upper.push(AtomicU64::new(f64::INFINITY.to_bits()));
        }
        Self { lower, upper }
    }

    #[inline]
    fn len(&self) -> usize {
        self.lower.len()
    }

    /// Atomically tightens `(col, new_lb, new_ub)`. Returns `true` if either bound strictly
    /// improved by more than `1e-12`.
    fn tighten(&self, col: usize, new_lb: f64, new_ub: f64) -> bool {
        if col >= self.lower.len() {
            return true;
        }
        let mut improved = false;
        if new_lb.is_finite() {
            let slot = &self.lower[col];
            let mut cur_bits = slot.load(Ordering::Acquire);
            loop {
                let cur = f64::from_bits(cur_bits);
                if new_lb <= cur + 1e-12 {
                    break;
                }
                match slot.compare_exchange_weak(
                    cur_bits,
                    new_lb.to_bits(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        improved = true;
                        break;
                    }
                    Err(actual) => cur_bits = actual,
                }
            }
        }
        if new_ub.is_finite() {
            let slot = &self.upper[col];
            let mut cur_bits = slot.load(Ordering::Acquire);
            loop {
                let cur = f64::from_bits(cur_bits);
                if new_ub >= cur - 1e-12 {
                    break;
                }
                match slot.compare_exchange_weak(
                    cur_bits,
                    new_ub.to_bits(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        improved = true;
                        break;
                    }
                    Err(actual) => cur_bits = actual,
                }
            }
        }
        improved
    }

    #[inline]
    fn get(&self, col: usize) -> Option<(f64, f64)> {
        if col >= self.lower.len() {
            return None;
        }
        let lb = f64::from_bits(self.lower[col].load(Ordering::Acquire));
        let ub = f64::from_bits(self.upper[col].load(Ordering::Acquire));
        Some((lb, ub))
    }
}

struct RingSlot {
    seq: u64,
    item: Option<GlobalDiscovery>,
}

/// Batched broadcast ring buffer with a wait-free fast check (`write_seq == cursor`).
///
/// Busy workers check `write_seq.load(Ordering::Acquire)` with zero locks. Only when new
/// discoveries have arrived does a worker acquire a shared read lock to drain the batch.
struct DiscoveryRing {
    write_seq: AtomicU64,
    capacity: usize,
    mask: usize,
    slots: RwLock<Vec<RingSlot>>,
}

impl DiscoveryRing {
    fn new(requested_capacity: usize) -> Self {
        let capacity = requested_capacity.max(16).next_power_of_two();
        let mut slots = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            slots.push(RingSlot { seq: 0, item: None });
        }
        Self {
            write_seq: AtomicU64::new(0),
            capacity,
            mask: capacity - 1,
            slots: RwLock::new(slots),
        }
    }

    #[inline]
    fn head_seq(&self) -> u64 {
        self.write_seq.load(Ordering::Acquire)
    }

    fn push_one(&self, item: GlobalDiscovery) -> u64 {
        let mut slots = self.slots.write().unwrap_or_else(|e| e.into_inner());
        let next_seq = self.write_seq.load(Ordering::Relaxed).wrapping_add(1);
        let idx = (next_seq as usize) & self.mask;
        slots[idx] = RingSlot {
            seq: next_seq,
            item: Some(item),
        };
        self.write_seq.store(next_seq, Ordering::Release);
        next_seq
    }

    fn push_batch(&self, items: impl IntoIterator<Item = GlobalDiscovery>) -> u64 {
        let mut slots = self.slots.write().unwrap_or_else(|e| e.into_inner());
        let mut seq = self.write_seq.load(Ordering::Relaxed);
        for item in items {
            seq = seq.wrapping_add(1);
            let idx = (seq as usize) & self.mask;
            slots[idx] = RingSlot {
                seq,
                item: Some(item),
            };
        }
        self.write_seq.store(seq, Ordering::Release);
        seq
    }

    /// Drains all discoveries published after `*cursor` into `out` and advances `*cursor`.
    /// Returns the number of discoveries drained.
    fn drain_since(&self, cursor: &mut u64, out: &mut Vec<GlobalDiscovery>) -> usize {
        let head = self.write_seq.load(Ordering::Acquire);
        if head <= *cursor {
            return 0;
        }
        let slots = self.slots.read().unwrap_or_else(|e| e.into_inner());
        let current_head = self.write_seq.load(Ordering::Acquire);
        let earliest = current_head.saturating_sub(self.capacity as u64);
        let start = (*cursor).max(earliest);
        let mut count = 0usize;
        for s in (start + 1)..=current_head {
            let slot = &slots[(s as usize) & self.mask];
            if slot.seq == s {
                if let Some(ref item) = slot.item {
                    out.push(item.clone());
                    count += 1;
                }
            }
        }
        *cursor = current_head;
        count
    }
}

/// Cache-line padded `AtomicU64` to prevent false sharing between per-worker dual-bound slots.
#[repr(align(64))]
pub(crate) struct PaddedAtomicU64(pub(crate) AtomicU64);

impl PaddedAtomicU64 {
    #[inline]
    pub(crate) fn new(val: u64) -> Self {
        Self(AtomicU64::new(val))
    }
}

struct IncumbentState {
    best: Option<SolutionRecord>,
    archive: Vec<SolutionRecord>,
    max_archive: usize,
}

/// Global shared state accessed by all parallel Branch-and-Bound workers.
///
/// Key concurrency guarantees:
/// 1. **Lock-free incumbent objective reads**: `incumbent_obj` is stored as `AtomicU64`
///    (`f64::to_bits()`) updated monotonically via a CAS loop inside the incumbent write lock,
///    so `(incumbent_obj, best_primal)` are always mutually consistent.
/// 2. **Exact race-free global dual bound**: each worker maintains its exact
///    `min(active_lb[w], queue_min_lb[w])` in a cache-line padded atomic slot, protected by a
///    steal-epoch handshake (`steals_in_progress` + `steal_seq`) so stealing a node from victim
///    `v` to thief `w` can NEVER cause a reader to miss the moving node. Any node left unsolved
///    due to a limit or pruned solely by MIP gap tolerance has its lower bound preserved in
///    `unsolved_min_lb`.
/// 3. **Batched global discovery broadcast**: lock-free fast-check ring buffer for sharing
///    globally valid bound tightenings and cuts/conflicts across workers.
pub struct SharedState {
    incumbent_obj: AtomicU64,
    initial_cutoff: f64,
    tolerances: Tolerances,
    incumbent_state: RwLock<IncumbentState>,
    solution_hook: Option<Arc<dyn SolutionPoolHook>>,

    /// Per-worker `min(active_lb[w], queue_min_lb[w])` stored as `f64::to_bits()`.
    pub(crate) worker_min_lb: Vec<PaddedAtomicU64>,
    /// Minimum lower bound of any node stopped by limit or pruned solely by gap tolerance.
    pub(crate) unsolved_min_lb: AtomicU64,
    /// Number of cross-worker steals currently in flight.
    pub(crate) steals_in_progress: AtomicUsize,
    /// Monotonic counter incremented at the end of every cross-worker steal.
    pub(crate) steal_seq: AtomicU64,

    /// Monotonic node ID generator (root is 1; children start from 2).
    next_node_id: AtomicU64,
    /// Total evaluated nodes across all workers.
    nodes_evaluated: AtomicU64,
    /// Global `nodes_evaluated` snapshot at the last strict incumbent improvement.
    last_incumbent_node: AtomicU64,
    /// Latch raised when gap < threshold and incumbent has been stale for >= threshold nodes;
    /// cleared immediately upon any strict incumbent improvement.
    adaptive_best_bound_active: AtomicBool,
    /// Optional hard limit on evaluated nodes.
    node_limit: Option<u64>,
    /// Search start time and optional wall-clock deadline.
    start_time: Instant,
    deadline: Option<Instant>,
    /// Global stop flag and stop reason.
    stop_requested: AtomicBool,
    stop_reason: AtomicU8,
    /// Shared park/wakeup synchronization so `request_stop()` wakes parked workers immediately.
    pub(crate) park_mu: Mutex<bool>,
    pub(crate) park_cv: Condvar,

    /// Global discovery ring buffer + optional atomic variable bound table.
    discoveries: DiscoveryRing,
    bound_table: AtomicBoundTable,
    incumbent_updates: AtomicU64,
    pruned_by_bound: AtomicU64,
    infeasible_nodes: AtomicU64,
    integral_nodes: AtomicU64,
    branched_nodes: AtomicU64,
    lp_iters: AtomicU64,
}

impl SharedState {
    /// Creates a new `SharedState` for `n_workers` worker slots.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        n_workers: usize,
        initial_cutoff: f64,
        tolerances: Tolerances,
        time_limit: Option<Duration>,
        node_limit: Option<u64>,
        broadcast_ring_capacity: usize,
        n_cols: usize,
        max_stored_solutions: usize,
        solution_hook: Option<Arc<dyn SolutionPoolHook>>,
    ) -> Self {
        let mut worker_min_lb = Vec::with_capacity(n_workers.max(1));
        for _ in 0..n_workers.max(1) {
            worker_min_lb.push(PaddedAtomicU64::new(f64::INFINITY.to_bits()));
        }
        let start_time = Instant::now();
        let deadline = time_limit.map(|d| start_time + d);
        Self {
            incumbent_obj: AtomicU64::new(f64::INFINITY.to_bits()),
            initial_cutoff,
            tolerances,
            incumbent_state: RwLock::new(IncumbentState {
                best: None,
                archive: Vec::new(),
                max_archive: max_stored_solutions,
            }),
            solution_hook,
            worker_min_lb,
            unsolved_min_lb: AtomicU64::new(f64::INFINITY.to_bits()),
            steals_in_progress: AtomicUsize::new(0),
            steal_seq: AtomicU64::new(0),
            next_node_id: AtomicU64::new(2),
            nodes_evaluated: AtomicU64::new(0),
            last_incumbent_node: AtomicU64::new(0),
            adaptive_best_bound_active: AtomicBool::new(false),
            node_limit,
            start_time,
            deadline,
            stop_requested: AtomicBool::new(false),
            stop_reason: AtomicU8::new(StopReason::None as u8),
            park_mu: Mutex::new(false),
            park_cv: Condvar::new(),
            discoveries: DiscoveryRing::new(broadcast_ring_capacity),
            bound_table: AtomicBoundTable::new(n_cols),
            incumbent_updates: AtomicU64::new(0),
            pruned_by_bound: AtomicU64::new(0),
            infeasible_nodes: AtomicU64::new(0),
            integral_nodes: AtomicU64::new(0),
            branched_nodes: AtomicU64::new(0),
            lp_iters: AtomicU64::new(0),
        }
    }

    /// Allocates a fresh unique node identifier.
    #[inline]
    pub fn alloc_node_id(&self) -> u64 {
        self.next_node_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Returns the current best integer incumbent objective (`f64::INFINITY` if none found).
    /// Lock-free single atomic load.
    #[inline]
    pub fn incumbent_obj(&self) -> f64 {
        f64::from_bits(self.incumbent_obj.load(Ordering::Acquire))
    }

    /// Returns `true` if at least one integer-feasible incumbent has been found.
    #[inline]
    pub fn has_incumbent(&self) -> bool {
        self.incumbent_obj().is_finite()
    }

    /// Computes the effective node pruning cutoff taking into account `initial_cutoff`,
    /// `incumbent_obj`, and configured MIP gap tolerances (`mip_rel_gap`, `mip_abs_gap`).
    #[inline]
    pub fn node_cutoff(&self) -> f64 {
        let inc = self.incumbent_obj();
        if !inc.is_finite() {
            return self.initial_cutoff;
        }
        let abs_margin = self.tolerances.mip_abs_gap.max(0.0);
        let rel_margin = self.tolerances.mip_rel_gap.max(0.0) * inc.abs().max(1e-10);
        let gap_margin = abs_margin.max(rel_margin);
        (inc - gap_margin).min(self.initial_cutoff)
    }

    /// Returns a clone of the best primal solution vector and objective, if an incumbent exists.
    pub fn best_incumbent(&self) -> Option<SolutionRecord> {
        let guard = self
            .incumbent_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.best.clone()
    }

    /// Returns a snapshot of all retained solutions in the built-in solution archive
    /// (sorted ascending by objective).
    pub fn stored_solutions(&self) -> Vec<SolutionRecord> {
        let guard = self
            .incumbent_state
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.archive.clone()
    }

    /// Submits an integer-feasible solution discovered by a worker.
    ///
    /// - Updates the atomic `incumbent_obj` via a CAS loop if `obj` strictly improves it.
    /// - Updates the `RwLock`-protected best primal vector and solution archive.
    /// - Invokes the optional `SolutionPoolHook` outside the incumbent lock.
    ///
    /// Returns `true` if this solution strictly improved the global incumbent objective.
    pub fn submit_incumbent(
        &self,
        primal: Vec<f64>,
        obj: f64,
        node_id: u64,
        worker_id: usize,
    ) -> bool {
        if !obj.is_finite() {
            return false;
        }
        // Notify external solution pool hook first (outside incumbent write lock) so diverse
        // near-optimal solutions are also captured without lock-ordering hazards.
        if let Some(ref hook) = self.solution_hook {
            hook.on_solution(&primal, obj, node_id, worker_id);
        }

        // Fast lock-free reject when archive is disabled and obj cannot improve incumbent.
        let cur_inc = self.incumbent_obj();
        let mut improved = false;

        let need_lock = obj < cur_inc || {
            // Even non-improving solutions can enter the archive if max_archive > 0.
            // Keep fast path lock-free when clearly worse and archive is disabled.
            self.incumbent_state
                .read()
                .map(|g| {
                    g.max_archive > 0
                        && (g.archive.len() < g.max_archive
                            || g.archive.last().map(|r| obj < r.obj).unwrap_or(true))
                })
                .unwrap_or(false)
        };

        if !need_lock {
            return false;
        }

        let mut guard = self
            .incumbent_state
            .write()
            .unwrap_or_else(|e| e.into_inner());

        let is_new_best = match &guard.best {
            None => true,
            Some(best) => obj < best.obj,
        };

        let record = SolutionRecord {
            primal,
            obj,
            node_id,
            worker_id,
        };

        let max_archive = guard.max_archive;
        if max_archive > 0 {
            let pos = guard
                .archive
                .binary_search_by(|r| r.obj.total_cmp(&record.obj))
                .unwrap_or_else(|p| p);
            if pos < max_archive {
                guard.archive.insert(pos, record.clone());
                if guard.archive.len() > max_archive {
                    guard.archive.truncate(max_archive);
                }
            }
        }

        if is_new_best {
            guard.best = Some(record);
            // Monotonic CAS loop on incumbent_obj inside the write lock ensures
            // incumbent_obj and best primal never diverge.
            let mut bits = self.incumbent_obj.load(Ordering::Acquire);
            loop {
                let current = f64::from_bits(bits);
                if obj >= current {
                    break;
                }
                match self.incumbent_obj.compare_exchange_weak(
                    bits,
                    obj.to_bits(),
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        improved = true;
                        break;
                    }
                    Err(actual) => bits = actual,
                }
            }
            if improved {
                self.incumbent_updates.fetch_add(1, Ordering::Relaxed);
                let cur_nodes = self.nodes_evaluated.load(Ordering::Acquire);
                self.last_incumbent_node.store(cur_nodes, Ordering::Release);
                self.adaptive_best_bound_active
                    .store(false, Ordering::Release);
            }
        }

        improved
    }

    /// Computes an exact, mathematically valid global lower bound across all open queues,
    /// all in-flight worker evaluations, any unsolved/gap-pruned nodes, and the incumbent.
    ///
    /// Uses a steal-epoch handshake (`steals_in_progress` + `steal_seq`) so nodes moving
    /// between workers during work-stealing are never missed. Guaranteed never to overestimate
    /// the true optimal objective.
    pub fn global_dual_bound(&self) -> f64 {
        loop {
            let s1 = self.steal_seq.load(Ordering::SeqCst);
            if self.steals_in_progress.load(Ordering::SeqCst) != 0 {
                std::hint::spin_loop();
                continue;
            }

            let mut open_min = f64::INFINITY;
            for slot in &self.worker_min_lb {
                let lb = f64::from_bits(slot.0.load(Ordering::Acquire));
                if lb < open_min {
                    open_min = lb;
                }
            }

            if self.steals_in_progress.load(Ordering::SeqCst) == 0
                && self.steal_seq.load(Ordering::SeqCst) == s1
            {
                let unsolved = f64::from_bits(self.unsolved_min_lb.load(Ordering::Acquire));
                let inc = f64::from_bits(self.incumbent_obj.load(Ordering::Acquire));
                return open_min.min(unsolved).min(inc);
            }
        }
    }

    /// Computes the current relative MIP gap (`compute_mip_gap(incumbent, dual_bound, Sense::Min)`).
    pub fn current_gap(&self) -> f64 {
        let dual = self.global_dual_bound();
        let inc = self.incumbent_obj();
        compute_mip_gap(inc, dual, Sense::Min)
    }

    /// Atomically folds `lb` into `unsolved_min_lb` via CAS-min.
    ///
    /// Called before releasing an active node whenever that node was not fully solved
    /// (`LimitReached`, `TimeLimit`, `NodeLimit`) or was pruned solely due to MIP gap tolerance
    /// (`lb < incumbent_obj`).
    pub(crate) fn record_unsolved_lower_bound(&self, lb: f64) {
        if lb.is_nan() {
            return;
        }
        let mut bits = self.unsolved_min_lb.load(Ordering::Acquire);
        loop {
            let cur = f64::from_bits(bits);
            if lb >= cur {
                break;
            }
            match self.unsolved_min_lb.compare_exchange_weak(
                bits,
                lb.to_bits(),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => bits = actual,
            }
        }
    }

    /// Updates worker `worker_id`'s combined `min(active_lb, queue_min_lb)` atomic slot.
    #[inline]
    pub(crate) fn set_worker_min_lb(&self, worker_id: usize, lb: f64) {
        self.worker_min_lb[worker_id]
            .0
            .store(lb.to_bits(), Ordering::Release);
    }

    /// Atomically reserves a node evaluation slot against `node_limit`.
    /// Returns `true` if evaluation is permitted, or `false` if `node_limit` has been reached.
    pub(crate) fn try_reserve_node_eval(&self) -> bool {
        match self.node_limit {
            None => {
                self.nodes_evaluated.fetch_add(1, Ordering::Relaxed);
                true
            }
            Some(limit) => {
                let mut cur = self.nodes_evaluated.load(Ordering::Acquire);
                loop {
                    if cur >= limit {
                        return false;
                    }
                    match self.nodes_evaluated.compare_exchange_weak(
                        cur,
                        cur + 1,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => return true,
                        Err(actual) => cur = actual,
                    }
                }
            }
        }
    }

    /// Number of nodes evaluated so far across all workers.
    #[inline]
    pub fn nodes_evaluated(&self) -> u64 {
        self.nodes_evaluated.load(Ordering::Acquire)
    }

    /// Number of global nodes evaluated since the last strict incumbent improvement.
    #[inline]
    pub fn nodes_since_last_incumbent(&self) -> u64 {
        let total = self.nodes_evaluated.load(Ordering::Acquire);
        let last = self.last_incumbent_node.load(Ordering::Acquire);
        total.saturating_sub(last)
    }

    /// Returns `true` if adaptive Best-Bound switching is currently active.
    #[inline]
    pub fn is_adaptive_best_bound_active(&self) -> bool {
        self.adaptive_best_bound_active.load(Ordering::Acquire)
    }

    /// Checks whether adaptive Best-Bound switching should engage (`has_incumbent`,
    /// `nodes_since_last_incumbent >= stale_threshold`, and `current_gap < gap_threshold`)
    /// and latches the shared flag atomically.
    pub(crate) fn refresh_adaptive_best_bound(
        &self,
        gap_threshold: f64,
        stale_threshold: u64,
    ) -> bool {
        if self.adaptive_best_bound_active.load(Ordering::Acquire) {
            return true;
        }
        if !self.has_incumbent() || self.nodes_since_last_incumbent() < stale_threshold {
            return false;
        }
        let gap = self.current_gap();
        if gap.is_finite() && gap < gap_threshold {
            // Serialize latching `true` against `submit_incumbent`'s write lock so a
            // concurrent strict incumbent improvement can never have its reset clobbered.
            let _guard = self
                .incumbent_state
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if self.has_incumbent() && self.nodes_since_last_incumbent() >= stale_threshold {
                self.adaptive_best_bound_active
                    .store(true, Ordering::Release);
                return true;
            }
        }
        false
    }

    /// Elapsed wall-clock time since the search began.
    #[inline]
    pub fn elapsed(&self) -> Duration {
        self.start_time.elapsed()
    }

    /// Remaining wall-clock time until `time_limit`, or `None` if no time limit is set.
    #[inline]
    pub fn remaining_time(&self) -> Option<Duration> {
        self.deadline
            .map(|d| d.saturating_duration_since(Instant::now()))
    }

    /// Returns `true` if the configured wall-clock `time_limit` has elapsed.
    #[inline]
    pub fn is_time_limit_reached(&self) -> bool {
        match self.deadline {
            Some(d) => Instant::now() >= d,
            None => false,
        }
    }

    /// Signals all workers to stop cleanly with `StopReason::UserStop` and immediately
    /// wakes any parked worker threads.
    pub fn request_stop(&self) {
        self.set_stop_reason(StopReason::UserStop);
        self.signal_done();
    }

    /// Marks the park state as done and wakes all parked workers.
    pub(crate) fn signal_done(&self) {
        let mut done = self.park_mu.lock().unwrap_or_else(|e| e.into_inner());
        *done = true;
        self.park_cv.notify_all();
    }

    /// Returns the configured solver tolerances.
    #[inline]
    pub fn tolerances(&self) -> Tolerances {
        self.tolerances
    }

    /// Returns `true` if termination has been requested (limit hit, user stop, or tree done).
    #[inline]
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// Records the first non-None stop reason and raises `stop_requested`.
    pub(crate) fn set_stop_reason(&self, reason: StopReason) {
        let _ = self.stop_reason.compare_exchange(
            StopReason::None as u8,
            reason as u8,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        self.stop_requested.store(true, Ordering::Release);
    }

    /// Returns the recorded stop reason.
    #[inline]
    pub fn stop_reason(&self) -> StopReason {
        StopReason::from_u8(self.stop_reason.load(Ordering::Acquire))
    }

    /// Returns the current head sequence number of the global discovery broadcast ring buffer.
    /// Lock-free single atomic load.
    #[inline]
    pub fn discovery_seq(&self) -> u64 {
        self.discoveries.head_seq()
    }

    /// Publishes a globally valid variable bound tightening to all workers.
    ///
    /// When `BbConfig::n_cols` was configured, redundant tightenings that do not strictly
    /// improve the atomic global bound table are filtered out lock-free.
    /// Returns `true` if the tightening was published.
    pub fn publish_bound_tightening(&self, col: u32, lower: f64, upper: f64) -> bool {
        if self.bound_table.len() > 0 && !self.bound_table.tighten(col as usize, lower, upper) {
            return false;
        }
        self.discoveries
            .push_one(GlobalDiscovery::BoundTightening { col, lower, upper });
        true
    }

    /// Publishes a globally valid cutting plane or conflict clause (`CutKind::Conflict`)
    /// to all workers.
    pub fn publish_cut(&self, cut: Cut) -> u64 {
        self.discoveries
            .push_one(GlobalDiscovery::Cut(Arc::new(cut)))
    }

    /// Publishes a pre-wrapped `Arc<Cut>` to all workers.
    pub fn publish_shared_cut(&self, cut: Arc<Cut>) -> u64 {
        self.discoveries.push_one(GlobalDiscovery::Cut(cut))
    }

    /// Publishes a batch of globally valid discoveries under a single ring-buffer write lock.
    pub fn publish_discoveries(&self, items: Vec<GlobalDiscovery>) -> usize {
        if items.is_empty() {
            return 0;
        }
        let mut filtered = Vec::with_capacity(items.len());
        for item in items {
            match item {
                GlobalDiscovery::BoundTightening { col, lower, upper } => {
                    if self.bound_table.len() == 0
                        || self.bound_table.tighten(col as usize, lower, upper)
                    {
                        filtered.push(GlobalDiscovery::BoundTightening { col, lower, upper });
                    }
                }
                cut @ GlobalDiscovery::Cut(_) => filtered.push(cut),
            }
        }
        let n = filtered.len();
        if n > 0 {
            self.discoveries.push_batch(filtered);
        }
        n
    }

    /// Drains all global discoveries published after `*cursor` into `out` and advances `*cursor`.
    /// Completely lock-free when no new discoveries have been published.
    #[inline]
    pub fn drain_discoveries(&self, cursor: &mut u64, out: &mut Vec<GlobalDiscovery>) -> usize {
        self.discoveries.drain_since(cursor, out)
    }

    /// Queries the tightest globally published `(lower, upper)` bounds for `col` if
    /// `BbConfig::n_cols` was configured.
    #[inline]
    pub fn global_col_bounds(&self, col: u32) -> Option<(f64, f64)> {
        self.bound_table.get(col as usize)
    }

    #[inline]
    pub(crate) fn add_pruned(&self, n: u64) {
        self.pruned_by_bound.fetch_add(n, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn inc_infeasible(&self) {
        self.infeasible_nodes.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn inc_integral(&self) {
        self.integral_nodes.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn inc_branched(&self) {
        self.branched_nodes.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn add_lp_iters(&self, n: u64) {
        if n > 0 {
            self.lp_iters.fetch_add(n, Ordering::Relaxed);
        }
    }

    #[inline]
    pub(crate) fn stats_snapshot(&self) -> SharedCounters {
        SharedCounters {
            nodes_evaluated: self.nodes_evaluated.load(Ordering::Acquire),
            pruned_by_bound: self.pruned_by_bound.load(Ordering::Acquire),
            infeasible_nodes: self.infeasible_nodes.load(Ordering::Acquire),
            integral_nodes: self.integral_nodes.load(Ordering::Acquire),
            branched_nodes: self.branched_nodes.load(Ordering::Acquire),
            incumbent_updates: self.incumbent_updates.load(Ordering::Acquire),
            lp_iters: self.lp_iters.load(Ordering::Acquire),
            discoveries_published: self.discoveries.head_seq(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct SharedCounters {
    pub(crate) nodes_evaluated: u64,
    pub(crate) pruned_by_bound: u64,
    pub(crate) infeasible_nodes: u64,
    pub(crate) integral_nodes: u64,
    pub(crate) branched_nodes: u64,
    pub(crate) incumbent_updates: u64,
    pub(crate) lp_iters: u64,
    pub(crate) discoveries_published: u64,
}
