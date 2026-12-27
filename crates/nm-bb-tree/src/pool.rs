use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::config::{BbConfig, NodeSelectionPolicy};
use crate::node::{BbNode, NodeEvaluator, NodeOutcome};
use crate::queue::{select_plunge_child, WorkerQueue};
use crate::shared::{SharedState, StopReason};

/// Protected per-worker queue and active-node lower bound.
struct WorkerQueueState {
    queue: WorkerQueue,
    /// `lower_bound` of the node currently held/evaluated by this worker, or `f64::INFINITY`
    /// when idle.
    active_lb: f64,
}

/// Cache-line padded per-worker slot minimizing false sharing across cores.
#[repr(align(64))]
struct WorkerSlot {
    cached_len: AtomicUsize,
    cached_queue_min_lb: AtomicU64,
    inner: Mutex<WorkerQueueState>,
}

impl WorkerSlot {
    fn new(policy: NodeSelectionPolicy) -> Self {
        Self {
            cached_len: AtomicUsize::new(0),
            cached_queue_min_lb: AtomicU64::new(f64::INFINITY.to_bits()),
            inner: Mutex::new(WorkerQueueState {
                queue: WorkerQueue::new(policy),
                active_lb: f64::INFINITY,
            }),
        }
    }

    /// Synchronizes lock-free hints and `shared.worker_min_lb[worker_id]` while holding `state`.
    #[inline]
    fn sync_bounds(&self, worker_id: usize, state: &WorkerQueueState, shared: &SharedState) {
        let q_min = state.queue.min_lower_bound();
        let combined = state.active_lb.min(q_min);
        shared.set_worker_min_lb(worker_id, combined);
        self.cached_len.store(state.queue.len(), Ordering::Release);
        self.cached_queue_min_lb
            .store(q_min.to_bits(), Ordering::Release);
    }
}

/// Coordinates work-stealing queues, hybrid spin-park wakeup, and exact termination detection.
pub(crate) struct ParallelCoordinator {
    slots: Vec<WorkerSlot>,
    shared: Arc<SharedState>,
    /// Exact count of all unfinished nodes (queued in any worker + currently active in flight).
    /// Termination occurs if and only if this reaches 0 (or `shared.is_stop_requested()`).
    total_unfinished_nodes: AtomicU64,
    /// Exact count of nodes currently sitting in queues (stealable/poppable).
    open_queued_nodes: AtomicUsize,
    /// Number of workers currently parked (or entering park) on `shared.park_cv`.
    sleeping_workers: AtomicUsize,
    /// Telemetry counters.
    steals_succeeded: AtomicU64,
    nodes_stolen: AtomicU64,
    ramp_up_nodes: AtomicU64,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PoolTelemetry {
    pub(crate) steals_succeeded: u64,
    pub(crate) nodes_stolen: u64,
    pub(crate) ramp_up_nodes: u64,
}

impl ParallelCoordinator {
    pub(crate) fn new(
        n_workers: usize,
        policy: NodeSelectionPolicy,
        shared: Arc<SharedState>,
    ) -> Self {
        let mut slots = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            slots.push(WorkerSlot::new(policy));
        }
        Self {
            slots,
            shared,
            total_unfinished_nodes: AtomicU64::new(0),
            open_queued_nodes: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            steals_succeeded: AtomicU64::new(0),
            nodes_stolen: AtomicU64::new(0),
            ramp_up_nodes: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn n_workers(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn telemetry(&self) -> PoolTelemetry {
        PoolTelemetry {
            steals_succeeded: self.steals_succeeded.load(Ordering::Acquire),
            nodes_stolen: self.nodes_stolen.load(Ordering::Acquire),
            ramp_up_nodes: self.ramp_up_nodes.load(Ordering::Acquire),
        }
    }

    #[inline]
    fn wake_sleepers(&self) {
        if self.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.park_cv.notify_all();
        }
    }

    #[inline]
    fn signal_done(&self) {
        self.shared.signal_done();
    }

    /// Inserts the root node into worker 0 before ramp-up or parallel execution begins.
    fn seed_root(&self, mut root: BbNode) {
        if root.id == 0 {
            root.id = 1;
        }
        let mut state = self.slots[0]
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        state.queue.push(root);
        self.total_unfinished_nodes.store(1, Ordering::SeqCst);
        self.open_queued_nodes.store(1, Ordering::SeqCst);
        self.slots[0].sync_bounds(0, &state, &self.shared);
    }

    /// Executes the full search:
    /// 1. Single-threaded fast path when `n_workers == 1` (zero OS thread spawns).
    /// 2. Single-threaded root ramp-up until `open_queued_nodes >= ramp_up_target` (or tree ends),
    ///    followed by round-robin pre-distribution and scoped multi-threaded execution.
    pub(crate) fn run<E, F>(&self, root: BbNode, config: &BbConfig, factory: F)
    where
        E: NodeEvaluator,
        F: Fn(usize) -> E + Sync,
    {
        self.seed_root(root);
        let n_workers = self.n_workers();

        let mut eval0 = factory(0);

        if n_workers <= 1 {
            self.run_single_threaded(&mut eval0, config);
            return;
        }

        // Phase 1: Single-threaded Root Ramp-Up.
        let ramp_target = config.effective_ramp_up_target(n_workers);
        if ramp_target > 1 {
            self.run_root_ramp_up(&mut eval0, ramp_target);
        }

        // If tree already finished or hit a limit during ramp-up, skip spawning worker threads.
        if self.total_unfinished_nodes.load(Ordering::SeqCst) == 0
            || self.shared.is_stop_requested()
        {
            return;
        }

        // Pre-distribute open ramp-up nodes round-robin (best-bound order) across all workers
        // so all cores start busy immediately with zero initial steal contention.
        self.distribute_initial_work();

        // Phase 2: Parallel Work-Stealing Worker Pool.
        // Worker 0 executes on the calling thread (reusing warm eval0); workers 1..n_workers
        // spawn inside std::thread::scope and construct their evaluators on their own threads.
        std::thread::scope(|scope| {
            for wid in 1..n_workers {
                let factory_ref = &factory;
                scope.spawn(move || {
                    let mut eval = factory_ref(wid);
                    self.worker_loop(wid, &mut eval, config);
                });
            }
            self.worker_loop(0, &mut eval0, config);
        });
    }

    /// Executes using pre-constructed evaluators (one per worker).
    pub(crate) fn run_with_evaluators<E>(&self, root: BbNode, config: &BbConfig, mut evals: Vec<E>)
    where
        E: NodeEvaluator + Send,
    {
        assert_eq!(
            evals.len(),
            self.n_workers(),
            "evaluator count must match effective_workers"
        );
        self.seed_root(root);
        let n_workers = self.n_workers();

        if n_workers <= 1 {
            self.run_single_threaded(&mut evals[0], config);
            return;
        }

        let ramp_target = config.effective_ramp_up_target(n_workers);
        if ramp_target > 1 {
            self.run_root_ramp_up(&mut evals[0], ramp_target);
        }

        if self.total_unfinished_nodes.load(Ordering::SeqCst) == 0
            || self.shared.is_stop_requested()
        {
            return;
        }

        self.distribute_initial_work();

        let mut iter = evals.into_iter();
        let mut eval0 = iter.next().expect("at least one evaluator");
        let rest: Vec<E> = iter.collect();

        std::thread::scope(|scope| {
            for (offset, mut eval) in rest.into_iter().enumerate() {
                let wid = offset + 1;
                scope.spawn(move || {
                    self.worker_loop(wid, &mut eval, config);
                });
            }
            self.worker_loop(0, &mut eval0, config);
        });
    }

    /// Pure single-threaded fast path (no thread spawns, no steals, no Condvar).
    fn run_single_threaded<E: NodeEvaluator>(&self, eval: &mut E, config: &BbConfig) {
        let mut pop_counter: u64 = 0;
        let mut plunge_depth: u32 = 0;
        let mut current: Option<BbNode> = None;
        let mut last_pruned_inc = f64::INFINITY;
        let max_plunge = max_plunge_depth(config.node_selection);

        loop {
            let node = match current.take() {
                Some(n) => n,
                None => {
                    plunge_depth = 0;
                    if self.shared.is_stop_requested() {
                        self.signal_done();
                        break;
                    }
                    if self.shared.is_time_limit_reached() {
                        self.shared.set_stop_reason(StopReason::TimeLimit);
                        break;
                    }
                    match self.pop_local(0, config.node_selection, pop_counter) {
                        Some(n) => {
                            pop_counter = pop_counter.wrapping_add(1);
                            n
                        }
                        None => {
                            if self.total_unfinished_nodes.load(Ordering::SeqCst) == 0 {
                                self.shared.set_stop_reason(StopReason::TreeExhausted);
                            }
                            break;
                        }
                    }
                }
            };

            current = self.process_active_node(
                0,
                node,
                eval,
                max_plunge,
                &mut plunge_depth,
                &mut last_pruned_inc,
                false,
            );
        }

        self.drain_and_drop_local_queue(0, config.node_selection);
    }

    /// Single-threaded breadth-oriented best-bound ramp-up until open queue reaches
    /// `ramp_target` nodes (or the search finishes / hits a limit).
    fn run_root_ramp_up<E: NodeEvaluator>(
        &self,
        eval0: &mut E,
        ramp_target: usize,
    ) {
        let mut last_pruned_inc = f64::INFINITY;
        let mut plunge_depth = 0u32;

        loop {
            let open_len = self.open_queued_nodes.load(Ordering::Acquire);
            if open_len == 0 || open_len >= ramp_target {
                break;
            }
            if self.shared.is_stop_requested() {
                break;
            }
            if self.shared.is_time_limit_reached() {
                self.shared.set_stop_reason(StopReason::TimeLimit);
                break;
            }

            // Pop best-bound during ramp-up to fan out diverse top-of-tree subproblems.
            let Some(node) = self.pop_local(0, NodeSelectionPolicy::BestBound, 0) else {
                break;
            };
            self.ramp_up_nodes.fetch_add(1, Ordering::Relaxed);

            // max_plunge = 0 during ramp-up so every branched child enters the open queue
            // and contributes toward `ramp_target`.
            let next = self.process_active_node(
                0,
                node,
                eval0,
                0,
                &mut plunge_depth,
                &mut last_pruned_inc,
                false,
            );
            debug_assert!(next.is_none());
        }
    }

    /// Round-robin distributes initial open nodes from worker 0 across all `n_workers`
    /// queues before spawning worker threads.
    fn distribute_initial_work(&self) {
        let n_workers = self.n_workers();
        if n_workers <= 1 {
            return;
        }
        self.shared
            .steals_in_progress
            .fetch_add(1, Ordering::SeqCst);

        let mut all_nodes = {
            let mut s0 = self.slots[0]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let total = s0.queue.len();
            let mut buf = Vec::with_capacity(total);
            s0.queue.pop_best_bound_batch(total, &mut buf);
            self.slots[0].sync_bounds(0, &s0, &self.shared);
            buf
        };

        // Deal best-bound nodes round-robin so every worker receives balanced top-of-tree bounds.
        let mut buckets: Vec<Vec<BbNode>> = (0..n_workers).map(|_| Vec::new()).collect();
        for (idx, node) in all_nodes.drain(..).enumerate() {
            buckets[idx % n_workers].push(node);
        }

        for (wid, nodes) in buckets.into_iter().enumerate() {
            let mut st = self.slots[wid]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for n in nodes {
                st.queue.push(n);
            }
            self.slots[wid].sync_bounds(wid, &st, &self.shared);
        }

        self.shared.steal_seq.fetch_add(1, Ordering::SeqCst);
        self.shared
            .steals_in_progress
            .fetch_sub(1, Ordering::SeqCst);
    }

    /// Main execution loop for worker `wid` in the parallel pool.
    fn worker_loop<E: NodeEvaluator>(&self, wid: usize, eval: &mut E, config: &BbConfig) {
        let mut pop_counter: u64 = 0;
        let mut local_nodes: u64 = 0;
        let mut plunge_depth: u32 = 0;
        let mut current: Option<BbNode> = None;
        let mut last_pruned_inc = f64::INFINITY;
        let base_max_plunge = max_plunge_depth(config.node_selection);
        let steal_batch = config.steal_batch_size.max(1);
        let n_workers = self.n_workers();
        let can_switch_best_bound =
            config.adaptive_best_bound && (wid >= 2 || (n_workers == 2 && wid == 1));
        let adaptive_plunge = base_max_plunge.min(config.adaptive_best_bound_plunge_depth);

        loop {
            if config.adaptive_best_bound
                && (local_nodes & 31) == 0
                && !self.shared.is_adaptive_best_bound_active()
            {
                self.shared.refresh_adaptive_best_bound(
                    config.adaptive_best_bound_gap,
                    config.adaptive_best_bound_stale_nodes,
                );
            }
            let adaptive_active =
                can_switch_best_bound && self.shared.is_adaptive_best_bound_active();
            let (eff_policy, eff_max_plunge) = if adaptive_active {
                (NodeSelectionPolicy::BestBound, adaptive_plunge)
            } else {
                (config.node_selection, base_max_plunge)
            };

            let node = match current.take() {
                Some(n) => n,
                None => {
                    plunge_depth = 0;
                    if self.shared.is_stop_requested() {
                        self.signal_done();
                        break;
                    }
                    if self.shared.is_time_limit_reached() {
                        self.shared.set_stop_reason(StopReason::TimeLimit);
                        self.signal_done();
                        break;
                    }

                    // 1. Try local queue first (L1/L2 cache locality).
                    if let Some(n) = self.pop_local(wid, eff_policy, pop_counter) {
                        pop_counter = pop_counter.wrapping_add(1);
                        n
                    } else if let Some(n) = self.try_steal(wid, steal_batch) {
                        // 2. Steal best-bound batch from busiest / lowest-bound peer.
                        n
                    } else {
                        // 3. Hybrid spin-park waiting with exact termination detection.
                        match self.wait_for_work(wid, config, steal_batch, eff_policy) {
                            Some(n) => n,
                            None => break,
                        }
                    }
                }
            };

            local_nodes = local_nodes.wrapping_add(1);
            current = self.process_active_node(
                wid,
                node,
                eval,
                eff_max_plunge,
                &mut plunge_depth,
                &mut last_pruned_inc,
                true,
            );
        }

        // Drain and drop this worker's local queue IN PARALLEL inside the worker thread
        // before exiting `std::thread::scope`, eliminating the main-thread drop pause on
        // huge trees after TimeLimit/NodeLimit!
        self.drain_and_drop_local_queue(wid, config.node_selection);
    }

    /// Drains worker `wid`'s local queue under lock (preserving its minimum lower bound in
    /// `shared.unsolved_min_lb` first for exact dual-bound soundness) and drops all queued
    /// `BbNode`s lock-free on the calling worker thread.
    fn drain_and_drop_local_queue(&self, wid: usize, policy: NodeSelectionPolicy) {
        let drained = {
            let mut state = self.slots[wid]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let q_min = state.queue.min_lower_bound();
            let min_lb = state.active_lb.min(q_min);
            if min_lb < f64::INFINITY {
                self.shared.record_unsolved_lower_bound(min_lb);
            }
            let old_len = state.queue.len();
            let old_queue = if old_len > 0 {
                let q = std::mem::replace(&mut state.queue, WorkerQueue::new(policy));
                self.open_queued_nodes.fetch_sub(old_len, Ordering::SeqCst);
                Some(q)
            } else {
                None
            };
            state.active_lb = f64::INFINITY;
            self.slots[wid].sync_bounds(wid, &state, &self.shared);
            old_queue
        };
        drop(drained);
    }

    /// Pops one local node for `wid`, setting `active_lb` atomically before releasing the lock.
    fn pop_local(
        &self,
        wid: usize,
        policy: NodeSelectionPolicy,
        pop_counter: u64,
    ) -> Option<BbNode> {
        let mut state = self.slots[wid]
            .inner
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let node = state.queue.pop_local(policy, pop_counter)?;
        state.active_lb = node.lower_bound;
        self.open_queued_nodes.fetch_sub(1, Ordering::SeqCst);
        self.slots[wid].sync_bounds(wid, &state, &self.shared);
        Some(node)
    }

    /// Attempts to steal `1..=steal_batch` lowest-`lower_bound` nodes from another worker.
    ///
    /// Lock-order & dual-bound safety:
    /// - Never holds two worker locks simultaneously (deadlock-free).
    /// - Wraps the cross-worker transfer in `steals_in_progress` / `steal_seq` so
    ///   `SharedState::global_dual_bound()` can never observe a torn snapshot missing the
    ///   stolen node(s).
    fn try_steal(&self, thief: usize, steal_batch: usize) -> Option<BbNode> {
        let n_workers = self.n_workers();
        if n_workers <= 1 || self.open_queued_nodes.load(Ordering::Acquire) == 0 {
            return None;
        }

        // Lock-free victim selection: prefer the peer with the lowest cached queue_min_lb.
        let mut best_victim: Option<(usize, f64, usize)> = None;
        for step in 1..n_workers {
            let v = (thief + step) % n_workers;
            let len = self.slots[v].cached_len.load(Ordering::Acquire);
            if len == 0 {
                continue;
            }
            let min_lb = f64::from_bits(
                self.slots[v].cached_queue_min_lb.load(Ordering::Acquire),
            );
            let better = match best_victim {
                None => true,
                Some((_, b_lb, b_len)) => {
                    min_lb < b_lb || (min_lb == b_lb && len > b_len)
                }
            };
            if better {
                best_victim = Some((v, min_lb, len));
            }
        }

        let (victim, _, _) = best_victim?;

        // Begin steal epoch before touching victim's queue bounds.
        self.shared
            .steals_in_progress
            .fetch_add(1, Ordering::SeqCst);

        let stolen = {
            let mut v_state = self.slots[victim]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let v_len = v_state.queue.len();
            if v_len == 0 {
                drop(v_state);
                self.shared
                    .steals_in_progress
                    .fetch_sub(1, Ordering::SeqCst);
                return None;
            }
            let take = (v_len / 2).clamp(1, steal_batch).min(v_len);
            let mut batch = Vec::with_capacity(take);
            v_state.queue.pop_best_bound_batch(take, &mut batch);
            let actual = batch.len();
            self.open_queued_nodes.fetch_sub(actual, Ordering::SeqCst);
            self.slots[victim].sync_bounds(victim, &v_state, &self.shared);
            batch
        };

        let mut iter = stolen.into_iter();
        let first = iter.next().expect("non-empty steal batch");
        let extra = iter.len();

        {
            let mut t_state = self.slots[thief]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            t_state.active_lb = first.lower_bound;
            for node in iter {
                t_state.queue.push(node);
            }
            self.slots[thief].sync_bounds(thief, &t_state, &self.shared);
            if extra > 0 {
                self.open_queued_nodes.fetch_add(extra, Ordering::SeqCst);
            }
        }

        // End steal epoch: increment steal_seq BEFORE decrementing steals_in_progress.
        self.shared.steal_seq.fetch_add(1, Ordering::SeqCst);
        self.shared
            .steals_in_progress
            .fetch_sub(1, Ordering::SeqCst);

        self.steals_succeeded.fetch_add(1, Ordering::Relaxed);
        self.nodes_stolen
            .fetch_add((extra + 1) as u64, Ordering::Relaxed);

        if extra > 0 {
            self.wake_sleepers();
        }

        Some(first)
    }

    /// Hybrid spin-park loop for an idle worker. Returns `Some(node)` once work is acquired,
    /// or `None` when the search has provably terminated.
    fn wait_for_work(
        &self,
        wid: usize,
        config: &BbConfig,
        steal_batch: usize,
        eff_policy: NodeSelectionPolicy,
    ) -> Option<BbNode> {
        let spin_duration = Duration::from_nanos(config.worker_spin_ns);

        loop {
            // Phase A: Short spin avoiding Windows Condvar wakeup latency.
            if config.worker_spin_ns > 0 {
                let spin_start = Instant::now();
                loop {
                    if self.total_unfinished_nodes.load(Ordering::Acquire) == 0
                        || self.shared.is_stop_requested()
                    {
                        return None;
                    }
                    if self.shared.is_time_limit_reached() {
                        self.shared.set_stop_reason(StopReason::TimeLimit);
                        self.signal_done();
                        return None;
                    }
                    if self.open_queued_nodes.load(Ordering::Acquire) > 0 {
                        if let Some(n) = self.pop_local(wid, eff_policy, 0) {
                            return Some(n);
                        }
                        if let Some(n) = self.try_steal(wid, steal_batch) {
                            return Some(n);
                        }
                    }
                    if spin_start.elapsed() >= spin_duration {
                        break;
                    }
                    std::hint::spin_loop();
                }
            }

            // Phase B: Park on Condvar using Dekker SeqCst protocol (zero lost wakeups).
            let mut guard = self.shared.park_mu.lock().unwrap_or_else(|e| e.into_inner());
            self.sleeping_workers.fetch_add(1, Ordering::SeqCst);

            let should_exit = *guard
                || self.total_unfinished_nodes.load(Ordering::SeqCst) == 0
                || self.shared.is_stop_requested();
            if should_exit {
                self.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                return None;
            }
            if self.shared.is_time_limit_reached() {
                self.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                *guard = true;
                self.shared.set_stop_reason(StopReason::TimeLimit);
                self.shared.park_cv.notify_all();
                return None;
            }

            if self.open_queued_nodes.load(Ordering::SeqCst) > 0 {
                self.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                drop(guard);
                if let Some(n) = self.pop_local(wid, eff_policy, 0) {
                    return Some(n);
                }
                if let Some(n) = self.try_steal(wid, steal_batch) {
                    return Some(n);
                }
                continue;
            }

            // Park until notified or time limit arrives.
            if let Some(rem) = self.shared.remaining_time() {
                if rem.is_zero() {
                    self.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
                    *guard = true;
                    self.shared.set_stop_reason(StopReason::TimeLimit);
                    self.shared.park_cv.notify_all();
                    return None;
                }
                let wait_slice = rem.min(Duration::from_millis(5));
                let (g, _) = self
                    .shared
                    .park_cv
                    .wait_timeout(guard, wait_slice)
                    .unwrap_or_else(|e| e.into_inner());
                guard = g;
            } else {
                guard = self
                    .shared
                    .park_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }

            self.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
            let done_now = *guard;
            drop(guard);

            if done_now
                || self.total_unfinished_nodes.load(Ordering::SeqCst) == 0
                || self.shared.is_stop_requested()
            {
                return None;
            }

            if let Some(n) = self.pop_local(wid, eff_policy, 0) {
                return Some(n);
            }
            if let Some(n) = self.try_steal(wid, steal_batch) {
                return Some(n);
            }
        }
    }

    /// Evaluates an active node held by worker `wid` and transitions all queues, dual bounds,
    /// and termination counters atomically.
    ///
    /// Returns `Some(plunge_child)` if the worker should immediately plunge into a child node
    /// without going back through the queue.
    #[allow(clippy::too_many_arguments)]
    fn process_active_node<E: NodeEvaluator>(
        &self,
        wid: usize,
        node: BbNode,
        eval: &mut E,
        max_plunge: u32,
        plunge_depth: &mut u32,
        last_pruned_inc: &mut f64,
        parallel_mode: bool,
    ) -> Option<BbNode> {
        // 1. Check stop flag or wall-clock time limit before evaluating.
        if self.shared.is_stop_requested() {
            self.release_unsolved_node(wid, node.lower_bound, None, parallel_mode);
            return None;
        }
        if self.shared.is_time_limit_reached() {
            self.release_unsolved_node(
                wid,
                node.lower_bound,
                Some(StopReason::TimeLimit),
                parallel_mode,
            );
            return None;
        }

        // 2. Pre-evaluation bound pruning against freshest cutoff.
        let cutoff = self.shared.node_cutoff();
        if node.lower_bound >= cutoff {
            if node.lower_bound < self.shared.incumbent_obj() {
                self.shared.record_unsolved_lower_bound(node.lower_bound);
            }
            self.shared.add_pruned(1);
            self.finish_active_node(wid, last_pruned_inc, parallel_mode);
            return None;
        }

        // 3. Reserve node evaluation budget against `node_limit`.
        if !self.shared.try_reserve_node_eval() {
            self.release_unsolved_node(
                wid,
                node.lower_bound,
                Some(StopReason::NodeLimit),
                parallel_mode,
            );
            return None;
        }

        // 4. Evaluate node using thread-local evaluator (ZERO lock contention!).
        let outcome = eval.evaluate_node(&node, cutoff, &self.shared);
        let iters = eval.take_lp_iters();
        if iters > 0 {
            self.shared.add_lp_iters(iters);
        }

        match outcome {
            NodeOutcome::Pruned => {
                // Re-read post-evaluation cutoff and incumbent: if another worker lowered the
                // incumbent while `evaluate_node` was running and the evaluator pruned against
                // `shared.node_cutoff()`, `eff_cutoff = cutoff.min(post_cutoff)` is guaranteed
                // `<=` any cutoff the evaluator could have observed (when `mip_rel_gap < 1.0`).
                let post_cutoff = self.shared.node_cutoff();
                let post_inc = self.shared.incumbent_obj();
                let eff_cutoff = cutoff.min(post_cutoff);
                if self.shared.tolerances().mip_rel_gap >= 1.0 {
                    self.shared.record_unsolved_lower_bound(node.lower_bound);
                } else if eff_cutoff < post_inc {
                    self.shared
                        .record_unsolved_lower_bound(eff_cutoff.max(node.lower_bound));
                }
                self.shared.add_pruned(1);
                self.finish_active_node(wid, last_pruned_inc, parallel_mode);
                None
            }
            NodeOutcome::Infeasible => {
                self.shared.inc_infeasible();
                self.finish_active_node(wid, last_pruned_inc, parallel_mode);
                None
            }
            NodeOutcome::Integral(primal, obj) => {
                self.shared.inc_integral();
                // Update incumbent BEFORE releasing active_lb so global_dual_bound() always sees
                // the new incumbent when this active node disappears.
                self.shared.submit_incumbent(primal, obj, node.id, wid);
                self.finish_active_node(wid, last_pruned_inc, parallel_mode);
                None
            }
            NodeOutcome::LimitReached => {
                self.release_unsolved_node(
                    wid,
                    node.lower_bound,
                    Some(StopReason::EvaluatorLimit),
                    parallel_mode,
                );
                None
            }
            NodeOutcome::Branch(children, tightened_lb) => {
                self.shared.inc_branched();
                let effective_lb = if tightened_lb.is_nan() {
                    node.lower_bound
                } else {
                    tightened_lb.max(node.lower_bound)
                };

                let post_cutoff = self.shared.node_cutoff();
                let post_inc = self.shared.incumbent_obj();
                let mut kept = Vec::with_capacity(children.len());
                let mut pruned_children = 0u64;

                for mut child in children {
                    if child.lower_bound.is_nan() || child.lower_bound < effective_lb {
                        child.lower_bound = effective_lb;
                    }
                    if child.estimate.is_nan() || child.estimate < child.lower_bound {
                        child.estimate = child.lower_bound;
                    }
                    if child.lower_bound >= post_cutoff {
                        if child.lower_bound < post_inc {
                            self.shared.record_unsolved_lower_bound(child.lower_bound);
                        }
                        pruned_children += 1;
                        continue;
                    }
                    if child.id == 0 {
                        child.id = self.shared.alloc_node_id();
                    }
                    if child.parent_id == 0 {
                        child.parent_id = node.id;
                    }
                    kept.push(child);
                }

                if pruned_children > 0 {
                    self.shared.add_pruned(pruned_children);
                }

                let k = kept.len();
                if k == 0 {
                    self.finish_active_node(wid, last_pruned_inc, parallel_mode);
                    return None;
                }

                // Decide whether to plunge directly into the best-estimate child.
                let can_plunge = max_plunge > 0
                    && *plunge_depth < max_plunge
                    && !self.shared.is_stop_requested()
                    && !self.shared.is_time_limit_reached();

                if can_plunge {
                    *plunge_depth += 1;
                    let plunge_idx = select_plunge_child(&kept);
                    let plunge_child = kept.swap_remove(plunge_idx);
                    let siblings = kept.len();

                    {
                        let mut state = self.slots[wid]
                            .inner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        for sib in kept {
                            state.queue.push(sib);
                        }
                        state.active_lb = plunge_child.lower_bound;
                        self.slots[wid].sync_bounds(wid, &state, &self.shared);
                        if siblings > 0 {
                            self.total_unfinished_nodes
                                .fetch_add(siblings as u64, Ordering::SeqCst);
                            self.open_queued_nodes
                                .fetch_add(siblings, Ordering::SeqCst);
                        }
                    }

                    if parallel_mode && siblings > 0 {
                        self.wake_sleepers();
                    }

                    Some(plunge_child)
                } else {
                    *plunge_depth = 0;
                    {
                        let mut state = self.slots[wid]
                            .inner
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        for child in kept {
                            state.queue.push(child);
                        }
                        state.active_lb = f64::INFINITY;
                        self.slots[wid].sync_bounds(wid, &state, &self.shared);
                        if k > 1 {
                            self.total_unfinished_nodes
                                .fetch_add((k - 1) as u64, Ordering::SeqCst);
                        }
                        self.open_queued_nodes.fetch_add(k, Ordering::SeqCst);
                    }

                    if parallel_mode {
                        self.wake_sleepers();
                    }

                    None
                }
            }
        }
    }

    /// Releases an active node that finished cleanly (`Pruned`, `Infeasible`, `Integral`, or
    /// empty `Branch`), optionally bulk-prunes dominated local queue nodes, and checks for
    /// exact global termination.
    fn finish_active_node(&self, wid: usize, last_pruned_inc: &mut f64, parallel_mode: bool) {
        let finished_count = {
            let mut state = self.slots[wid]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.active_lb = f64::INFINITY;

            let mut pruned_n = 0usize;
            if !self.shared.is_stop_requested() {
                let inc = self.shared.incumbent_obj();
                if inc < *last_pruned_inc && !state.queue.is_empty() {
                    let cutoff = self.shared.node_cutoff();
                    let (n, min_pruned_lb) = state.queue.prune_above(cutoff);
                    if n > 0 {
                        if min_pruned_lb < inc {
                            self.shared.record_unsolved_lower_bound(min_pruned_lb);
                        }
                        self.open_queued_nodes.fetch_sub(n, Ordering::SeqCst);
                        self.shared.add_pruned(n as u64);
                        pruned_n = n;
                    }
                    *last_pruned_inc = inc;
                }
            }

            self.slots[wid].sync_bounds(wid, &state, &self.shared);
            1u64 + (pruned_n as u64)
        };

        let prev = self
            .total_unfinished_nodes
            .fetch_sub(finished_count, Ordering::SeqCst);
        if prev == finished_count {
            self.shared.set_stop_reason(StopReason::TreeExhausted);
            if parallel_mode {
                self.signal_done();
            }
        }
    }

    /// Releases an active node that stopped early without finishing (`TimeLimit`, `NodeLimit`,
    /// `EvaluatorLimit`, or `UserStop`), preserving its `lower_bound` in `unsolved_min_lb`
    /// BEFORE clearing `active_lb`.
    fn release_unsolved_node(
        &self,
        wid: usize,
        node_lb: f64,
        reason: Option<StopReason>,
        parallel_mode: bool,
    ) {
        self.shared.record_unsolved_lower_bound(node_lb);
        if let Some(r) = reason {
            self.shared.set_stop_reason(r);
        }
        {
            let mut state = self.slots[wid]
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            state.active_lb = f64::INFINITY;
            self.slots[wid].sync_bounds(wid, &state, &self.shared);
        }
        if parallel_mode {
            self.signal_done();
        }
    }
}

#[inline]
fn max_plunge_depth(policy: NodeSelectionPolicy) -> u32 {
    match policy {
        NodeSelectionPolicy::BestBound | NodeSelectionPolicy::BestEstimate => 0,
        NodeSelectionPolicy::PlungingBestBound { max_plunge_depth } => max_plunge_depth,
        NodeSelectionPolicy::Hybrid {
            max_plunge_depth, ..
        } => max_plunge_depth,
    }
}
