use std::time::Duration;

use nm_core::Tolerances;

/// Default physical core count on the target host (AMD Ryzen 7 9800X3D: 8 physical cores).
pub const DEFAULT_PHYSICAL_CORES: usize = 8;

/// Default L3 3D V-Cache working-set budget for parallel B&B workers (80 MiB out of 96 MiB L3,
/// reserving ~16 MiB for shared immutable problem data, metadata, and OS overhead to stay
/// below the 9800X3D GMI3 DRAM bandwidth cliff).
pub const DEFAULT_L3_BUDGET_BYTES: usize = 80 * 1024 * 1024;

/// Default per-worker spin duration before parking on Windows Condvar (120 microseconds),
/// avoiding Windows Condvar wakeup jitter while keeping idle CPU use low.
pub const DEFAULT_WORKER_SPIN_NS: u64 = 120_000;

/// Local node selection strategy for each worker thread.
///
/// Note: idle workers always steal the lowest `lower_bound` (best-bound) nodes from busy
/// workers regardless of the local strategy, ensuring strong global dual-bound progress.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeSelectionPolicy {
    /// Always pop the lowest `lower_bound` node locally.
    BestBound,
    /// Plunge directly into the best-estimate child for up to `max_plunge_depth` consecutive
    /// steps (maximizing L1/L2 locality and warm-start basis reuse), then backtrack to the
    /// lowest `lower_bound` node in the local queue.
    PlungingBestBound { max_plunge_depth: u32 },
    /// Always pop the node with the lowest `estimate` locally.
    BestEstimate,
    /// Plunge up to `max_plunge_depth` steps into the best-estimate child; on backtrack,
    /// pop best-bound every `best_bound_period` nodes and best-estimate otherwise.
    Hybrid {
        max_plunge_depth: u32,
        best_bound_period: u32,
    },
}

impl Default for NodeSelectionPolicy {
    fn default() -> Self {
        Self::PlungingBestBound {
            max_plunge_depth: 16,
        }
    }
}

/// Estimated memory footprint model for one B&B worker (LU factors + simplex working state).
///
/// Matches the Ryzen 7 9800X3D cache-residency model (`docs/ROOFLINE_AND_HSL_NOTES.md`):
/// - Dual LU storage (`L_csc + L_csr + U_csc + U_csr`, `u32` indices + `f64` values):
///   `24 * nnz_lu + 16 * n_rows` bytes.
/// - Dense simplex working state (~16 `f64` vectors): `128 * n_rows` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkerFootprint {
    /// Post-presolve constraint row count `m`.
    pub n_rows: usize,
    /// Estimated total nonzeros in `L + U` basis factors.
    pub nnz_lu: usize,
    /// Optional explicit override for bytes per worker (takes precedence when `Some`).
    pub explicit_worker_bytes: Option<usize>,
}

impl WorkerFootprint {
    /// Creates a footprint from post-presolve row count and estimated `nnz(L + U)`.
    #[inline]
    pub const fn new(n_rows: usize, nnz_lu: usize) -> Self {
        Self {
            n_rows,
            nnz_lu,
            explicit_worker_bytes: None,
        }
    }

    /// Creates a footprint directly from an explicit byte estimate per worker.
    #[inline]
    pub const fn from_bytes(bytes: usize) -> Self {
        Self {
            n_rows: 0,
            nnz_lu: 0,
            explicit_worker_bytes: Some(bytes),
        }
    }

    /// Estimates `nnz(L + U)` from post-presolve problem dimensions `(n_rows, nnz_a)` using
    /// a conservative MIPLIB 2017 fill factor.
    pub fn from_problem_dims(n_rows: usize, nnz_a: usize) -> Self {
        // Conservative basis LU fill: at least 10*m for small models, scaling smoothly
        // up to ~30*m..40*m for larger models, bounded by 2*nnz_a when sparse.
        let fill_per_row = if n_rows <= 500 {
            15
        } else if n_rows <= 2_000 {
            20
        } else if n_rows <= 5_000 {
            25
        } else if n_rows <= 10_000 {
            30
        } else if n_rows <= 25_000 {
            35
        } else {
            40
        };
        let row_est = n_rows.saturating_mul(fill_per_row);
        let a_est = nnz_a.saturating_mul(2);
        let nnz_lu = row_est.max(a_est);
        Self::new(n_rows, nnz_lu)
    }

    /// Computes estimated private memory footprint per worker in bytes.
    #[inline]
    pub fn estimated_bytes(&self) -> usize {
        if let Some(b) = self.explicit_worker_bytes {
            return b;
        }
        // 24 B/nnz_LU (CSC + CSR) + 16 B/row pointers + 128 B/row simplex working vectors
        self.nnz_lu
            .saturating_mul(24)
            .saturating_add(self.n_rows.saturating_mul(144))
    }
}

/// Resolved threading and L3 V-Cache guard plan computed before launching workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadPlan {
    /// Threads requested by the caller (`0` means auto).
    pub requested_threads: usize,
    /// Physical core cap applied (default `8` unless `allow_smt_override` is true).
    pub physical_core_cap: usize,
    /// Estimated private bytes per worker (`0` if no footprint was supplied).
    pub estimated_worker_bytes: usize,
    /// Configured L3 V-Cache budget in bytes (default 80 MiB).
    pub l3_budget_bytes: usize,
    /// Maximum workers allowed by the L3 V-Cache guard (`usize::MAX` if unguarded).
    pub l3_worker_cap: usize,
    /// Final active worker count used by the parallel engine (`>= 1`).
    pub effective_workers: usize,
    /// True if the L3 V-Cache guard reduced `effective_workers` below the core cap.
    pub was_l3_throttled: bool,
}

/// Configuration for the parallel Branch-and-Bound tree engine.
#[derive(Debug, Clone)]
pub struct BbConfig {
    /// Requested worker threads. `0` = automatic (defaults to physical cores, capped at
    /// `physical_core_cap`). Values above `physical_core_cap` are clamped unless
    /// `allow_smt_override` is explicitly set to `true`.
    pub threads: usize,
    /// Physical core ceiling (default `8` for Ryzen 7 9800X3D).
    pub physical_core_cap: usize,
    /// Explicit override allowing SMT thread counts above `physical_core_cap`.
    pub allow_smt_override: bool,
    /// Enable the L3 3D V-Cache worker guard (`max(1, floor(l3_budget_bytes / worker_bytes))`).
    pub l3_cache_guard: bool,
    /// Shared L3 working-set budget in bytes (default 80 MiB).
    pub l3_budget_bytes: usize,
    /// Optional per-worker memory footprint for L3 V-Cache auto-throttling.
    pub worker_footprint: Option<WorkerFootprint>,
    /// Optional wall-clock time limit.
    pub time_limit: Option<Duration>,
    /// Optional maximum number of evaluated B&B nodes.
    pub node_limit: Option<u64>,
    /// Optional initial primal cutoff (upper bound for minimization). Nodes with
    /// `lower_bound >= initial_cutoff` are pruned even before an incumbent is found.
    pub initial_cutoff: f64,
    /// Numerical and MIP gap tolerances.
    pub tolerances: Tolerances,
    /// Local node selection policy per worker.
    pub node_selection: NodeSelectionPolicy,
    /// Number of open nodes to generate during single-threaded root ramp-up before waking
    /// the parallel worker pool. `None` defaults to `2 * effective_workers`.
    pub ramp_up_target: Option<usize>,
    /// Maximum number of best-bound nodes an idle worker steals in one lock acquisition.
    pub steal_batch_size: usize,
    /// Duration (in nanoseconds) an idle worker spins checking for stealable work before
    /// parking on the condition variable.
    pub worker_spin_ns: u64,
    /// Capacity (rounded up to a power of two) of the global bound/cut broadcast ring buffer.
    pub broadcast_ring_capacity: usize,
    /// Optional number of decision variables (`n_cols`) for atomic global bound-table
    /// deduplication of broadcast bound tightenings.
    pub n_cols: usize,
    /// Number of top solutions to retain in the built-in solution archive (`0` keeps only best).
    pub max_stored_solutions: usize,
    /// Enable adaptive Best-Bound switching for the majority of parallel workers (`worker_id >= 2`,
    /// or `worker_id == 1` on 2T) when the relative MIP gap is below `adaptive_best_bound_gap`
    /// and the incumbent has been stale for at least `adaptive_best_bound_stale_nodes` global nodes.
    pub adaptive_best_bound: bool,
    /// Relative MIP gap threshold triggering adaptive Best-Bound switching (default `0.02` = 2%).
    pub adaptive_best_bound_gap: f64,
    /// Minimum global nodes since the last strict incumbent improvement before switching
    /// workers to Best-Bound focus (default `3_000`).
    pub adaptive_best_bound_stale_nodes: u64,
    /// Plunge depth cap used by workers switched into adaptive Best-Bound mode (default `2`).
    pub adaptive_best_bound_plunge_depth: u32,
}

impl Default for BbConfig {
    fn default() -> Self {
        Self {
            threads: 0,
            physical_core_cap: DEFAULT_PHYSICAL_CORES,
            allow_smt_override: false,
            l3_cache_guard: true,
            l3_budget_bytes: DEFAULT_L3_BUDGET_BYTES,
            worker_footprint: None,
            time_limit: None,
            node_limit: None,
            initial_cutoff: f64::INFINITY,
            tolerances: Tolerances::default(),
            node_selection: NodeSelectionPolicy::default(),
            ramp_up_target: None,
            steal_batch_size: 4,
            worker_spin_ns: DEFAULT_WORKER_SPIN_NS,
            broadcast_ring_capacity: 4096,
            n_cols: 0,
            max_stored_solutions: 16,
            adaptive_best_bound: true,
            adaptive_best_bound_gap: 0.02,
            adaptive_best_bound_stale_nodes: 3_000,
            adaptive_best_bound_plunge_depth: 2,
        }
    }
}

impl BbConfig {
    /// Creates a default config with exact optimality tolerances (`mip_rel_gap = 0.0`,
    /// `mip_abs_gap = 0.0`) useful when exact optimality proof is desired.
    pub fn exact() -> Self {
        let mut cfg = Self::default();
        cfg.tolerances.mip_rel_gap = 0.0;
        cfg.tolerances.mip_abs_gap = 0.0;
        cfg
    }

    /// Computes the resolved `ThreadPlan`, applying physical core clamping and the L3
    /// 3D V-Cache worker guard.
    pub fn resolve_thread_plan(&self) -> ThreadPlan {
        let host_parallelism = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let phys_cap = self.physical_core_cap.max(1);

        let base_threads = if self.threads == 0 {
            host_parallelism.min(phys_cap).max(1)
        } else if self.allow_smt_override {
            self.threads.max(1)
        } else {
            self.threads.min(phys_cap).max(1)
        };

        let est_bytes = self
            .worker_footprint
            .map(|fp| fp.estimated_bytes())
            .unwrap_or(0);

        let (l3_cap, effective, throttled) = if self.l3_cache_guard && est_bytes > 0 {
            let cap = (self.l3_budget_bytes / est_bytes).max(1);
            let eff = base_threads.min(cap).max(1);
            (cap, eff, eff < base_threads)
        } else {
            (usize::MAX, base_threads, false)
        };

        ThreadPlan {
            requested_threads: self.threads,
            physical_core_cap: phys_cap,
            estimated_worker_bytes: est_bytes,
            l3_budget_bytes: self.l3_budget_bytes,
            l3_worker_cap: l3_cap,
            effective_workers: effective,
            was_l3_throttled: throttled,
        }
    }

    /// Returns the effective root ramp-up target node count for `n_workers`.
    #[inline]
    pub fn effective_ramp_up_target(&self, n_workers: usize) -> usize {
        if n_workers <= 1 {
            return 0;
        }
        self.ramp_up_target.unwrap_or(n_workers.saturating_mul(2))
    }
}
