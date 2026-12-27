//! Budgeted binary variable probing with fast incremental domain propagation
//! and zero-allocation bit-exact rollback trail.
//!
//! For each high-impact binary variable `x_j` (ordered by degree, locks, and clique
//! participation), tentatively fixes `x_j = 0` and `x_j = 1`, propagates linear row
//! activities alongside the clique table and implication graph, rolls back with zero
//! heap allocations, and deduces:
//! - permanent binary fixings (one branch infeasible),
//! - global infeasibility (both branches infeasible),
//! - global bound tightenings valid on both branches,
//! - binary variable equivalences (`x_k == x_j` or `x_k == 1 - x_j`),
//! - new binary conflict pairs / implications, and
//! - lifted continuous/integer variable bounds (VUB / VLB).

use nm_core::{Cut, CutKind, MipProblem, RowSense, Tolerances};

use crate::clique::{CliqueConfig, CliqueTable};
use crate::implication::{
    BinaryEquivalence, BinaryMap, BoundImplication, BoundType, ImplicationGraph, Literal,
};

/// Configuration for the budgeted binary variable probing pass.
#[derive(Debug, Clone)]
pub struct ProbingConfig {
    /// Maximum number of binary variables probed per round.
    pub max_candidates: usize,
    /// Maximum total row propagation steps across the entire probing run.
    pub max_total_prop_steps: usize,
    /// Maximum row propagation steps allowed within a single tentative branch.
    pub max_branch_prop_steps: usize,
    /// Maximum number of probing rounds (stops early if a round makes no new global changes).
    pub max_rounds: usize,
    /// Maximum transitive implication edges added per literal during closure.
    pub max_closure_edges_per_lit: usize,
    /// Extract cliques from rows before probing.
    pub extract_cliques: bool,
    /// Run greedy maximal clique lifting after probing discovers new conflicts.
    pub extend_cliques: bool,
    /// Run Tarjan SCC + bounded transitive closure on the implication graph.
    pub run_transitive_closure: bool,
    /// Detect and lift VUB/VLB implications on non-binary variables.
    pub detect_vub_vlb: bool,
    /// Clique extraction and extension settings.
    pub clique_config: CliqueConfig,
    /// Numerical tolerances.
    pub tolerances: Tolerances,
}

impl Default for ProbingConfig {
    fn default() -> Self {
        Self {
            max_candidates: 2_000,
            max_total_prop_steps: 2_000_000,
            max_branch_prop_steps: 50_000,
            max_rounds: 2,
            max_closure_edges_per_lit: 64,
            extract_cliques: true,
            extend_cliques: true,
            run_transitive_closure: true,
            detect_vub_vlb: true,
            clique_config: CliqueConfig::default(),
            tolerances: Tolerances::default(),
        }
    }
}

/// Overall feasibility outcome of probing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProbingStatus {
    Ok,
    Infeasible,
}

/// Record of a globally tightened variable bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundTightening {
    pub col: u32,
    pub old_lower: f64,
    pub old_upper: f64,
    pub new_lower: f64,
    pub new_upper: f64,
}

/// Lifted linear variable bound inequality (VUB or VLB) deduced from probing binary `bin_col`:
/// - `BoundType::Upper`: `x[var] <= base + slope * x[bin_col]`
/// - `BoundType::Lower`: `x[var] >= base + slope * x[bin_col]`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiftedVarBound {
    pub var: u32,
    pub bin_col: u32,
    pub bound_type: BoundType,
    pub base: f64,
    pub slope: f64,
}

impl LiftedVarBound {
    /// Converts this lifted variable bound into a canonical `<=` `nm_core::Cut`.
    pub fn to_cut(&self) -> Cut {
        let mut cut = match self.bound_type {
            BoundType::Upper => {
                // x_var - slope * x_bin <= base
                Cut::new(
                    vec![self.var, self.bin_col],
                    vec![1.0, -self.slope],
                    self.base,
                    RowSense::Le,
                    CutKind::Conflict,
                )
            }
            BoundType::Lower => {
                // -x_var + slope * x_bin <= -base
                Cut::new(
                    vec![self.var, self.bin_col],
                    vec![-1.0, self.slope],
                    -self.base,
                    RowSense::Le,
                    CutKind::Conflict,
                )
            }
        };
        cut.canonicalize(1e-12);
        cut
    }
}

/// Summary statistics from a probing run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProbingStats {
    pub rounds_run: usize,
    pub vars_probed: usize,
    pub prop_steps: usize,
    pub fixed_vars: usize,
    pub bound_tightenings: usize,
    pub equivalences_found: usize,
    pub conflicts_added: usize,
    pub cliques_extracted: usize,
    pub cliques_after_extension: usize,
    pub vub_vlb_found: usize,
}

/// Complete output of logical probing, clique extraction, and implication graph analysis.
#[derive(Debug, Clone)]
pub struct ProbingResult {
    pub status: ProbingStatus,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub fixed_vars: Vec<(u32, f64)>,
    pub tightened_bounds: Vec<BoundTightening>,
    pub equivalences: Vec<BinaryEquivalence>,
    pub lifted_bounds: Vec<LiftedVarBound>,
    pub clique_table: CliqueTable,
    pub impl_graph: ImplicationGraph,
    pub stats: ProbingStats,
}

impl ProbingResult {
    /// Applies all globally valid tightened bounds from `self` directly onto `mip`.
    /// Returns the number of columns whose lower or upper bound was tightened.
    pub fn apply_bounds_to_mip(&self, mip: &mut MipProblem) -> usize {
        if self.status == ProbingStatus::Infeasible {
            return 0;
        }
        let mut changed = 0;
        for j in 0..mip.n_cols() {
            let mut mod_j = false;
            if self.lower[j] > mip.lp.lower[j] {
                mip.lp.lower[j] = self.lower[j];
                mod_j = true;
            }
            if self.upper[j] < mip.lp.upper[j] {
                mip.lp.upper[j] = self.upper[j];
                mod_j = true;
            }
            if mod_j {
                changed += 1;
            }
        }
        changed
    }
}

/// Cached finite activity sums, absolute term sums (for cancellation detection),
/// and infinite-term counters for one row.
#[derive(Debug, Clone, Copy)]
struct RowActivity {
    min_act: f64,
    max_act: f64,
    min_abs_sum: f64,
    max_abs_sum: f64,
    inf_min: u32,
    inf_max: u32,
}

/// Single entry on the zero-allocation bound rollback trail.
#[derive(Debug, Clone, Copy)]
struct BoundTrailEntry {
    col: u32,
    is_upper: bool,
    old_val: f64,
}

/// Runs the complete logical probing pipeline (clique extraction, initial domain propagation,
/// budgeted binary probing with zero-allocation rollback, transitive closure / SCC equivalence
/// detection, and greedy maximal clique lifting) on `mip`.
pub fn probe_problem(mip: &MipProblem, config: &ProbingConfig) -> ProbingResult {
    let engine = ProbeEngine::new(mip, config.clone());
    engine.run()
}

/// Stateful probing engine holding pre-allocated scratch buffers so the inner probing loop
/// performs zero heap allocations during tentative branch propagation and rollback.
pub struct ProbeEngine<'a> {
    mip: &'a MipProblem,
    csr_owned: Option<nm_core::CsrMatrix>,
    config: ProbingConfig,

    // Working global/tentative bounds.
    lb: Vec<f64>,
    ub: Vec<f64>,
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,

    // Row bounds and incremental activity state.
    row_lo: Vec<f64>,
    row_hi: Vec<f64>,
    row_act: Vec<RowActivity>,

    // Bit-exact zero-allocation rollback trails.
    bound_trail: Vec<BoundTrailEntry>,
    row_trail: Vec<(u32, RowActivity)>,
    row_saved_stamp: Vec<u32>,
    probe_stamp: u32,

    // Pre-allocated propagation queues with stamp deduplication.
    row_queue: Vec<u32>,
    in_row_queue: Vec<u32>,
    row_queue_stamp: u32,
    lit_queue: Vec<Literal>,
    lit_seen_stamp: Vec<u32>,
    lit_queue_stamp: u32,

    // Pre-allocated per-branch touched column snapshots.
    touched_0: Vec<u32>,
    touch_stamp_0: Vec<u32>,
    b0_lb: Vec<f64>,
    b0_ub: Vec<f64>,
    touched_1: Vec<u32>,
    touch_stamp_1: Vec<u32>,
    b1_lb: Vec<f64>,
    b1_ub: Vec<f64>,
    branch_id: u32,

    // Logical structures & accumulated results.
    impl_graph: ImplicationGraph,
    clique_table: CliqueTable,
    equivalences: Vec<BinaryEquivalence>,
    lifted_bounds: Vec<LiftedVarBound>,
    stats: ProbingStats,
    infeasible: bool,
}

impl<'a> ProbeEngine<'a> {
    /// Initializes the probing engine and pre-allocates all rollback and propagation buffers.
    pub fn new(mip: &'a MipProblem, config: ProbingConfig) -> Self {
        let m = mip.n_rows();
        let n = mip.n_cols();
        let csr_owned = if mip.lp.csr().is_some() {
            None
        } else {
            Some(mip.lp.csc.to_csr())
        };
        let (row_lo, row_hi) = mip.lp.all_row_bounds();

        let lb = mip.lp.lower.clone();
        let ub = mip.lp.upper.clone();
        let orig_lb = lb.clone();
        let orig_ub = ub.clone();

        let bin_map = BinaryMap::from_mip(mip, &config.tolerances);
        let n_lits = bin_map.n_literals();
        let impl_graph = ImplicationGraph::new(bin_map.clone());
        let clique_table = CliqueTable::new(bin_map);

        let mut engine = Self {
            mip,
            csr_owned,
            config,
            lb,
            ub,
            orig_lb,
            orig_ub,
            row_lo,
            row_hi,
            row_act: vec![
                RowActivity {
                    min_act: 0.0,
                    max_act: 0.0,
                    min_abs_sum: 0.0,
                    max_abs_sum: 0.0,
                    inf_min: 0,
                    inf_max: 0,
                };
                m
            ],
            bound_trail: Vec::with_capacity(n.min(4096) * 2),
            row_trail: Vec::with_capacity(m.min(4096)),
            row_saved_stamp: vec![0u32; m],
            probe_stamp: 1,
            row_queue: Vec::with_capacity(m.min(4096)),
            in_row_queue: vec![0u32; m],
            row_queue_stamp: 1,
            lit_queue: Vec::with_capacity(n_lits.min(4096)),
            lit_seen_stamp: vec![0u32; n_lits],
            lit_queue_stamp: 1,
            touched_0: Vec::with_capacity(n.min(1024)),
            touch_stamp_0: vec![0u32; n],
            b0_lb: vec![0.0; n],
            b0_ub: vec![0.0; n],
            touched_1: Vec::with_capacity(n.min(1024)),
            touch_stamp_1: vec![0u32; n],
            b1_lb: vec![0.0; n],
            b1_ub: vec![0.0; n],
            branch_id: 1,
            impl_graph,
            clique_table,
            equivalences: Vec::new(),
            lifted_bounds: Vec::new(),
            stats: ProbingStats::default(),
            infeasible: false,
        };

        engine.initialize_bounds_and_activities();
        engine
    }

    #[inline]
    fn csr(&self) -> &nm_core::CsrMatrix {
        match self.csr_owned {
            Some(ref c) => c,
            None => self.mip.lp.csr().expect("csr present"),
        }
    }

    fn initialize_bounds_and_activities(&mut self) {
        let tol = self.config.tolerances;
        let n = self.mip.n_cols();
        for j in 0..n {
            if self.mip.var_types[j].is_integral() {
                if self.lb[j].is_finite() {
                    self.lb[j] = (self.lb[j] - tol.int).ceil();
                }
                if self.ub[j].is_finite() {
                    self.ub[j] = (self.ub[j] + tol.int).floor();
                }
            }
            if self.lb[j] > self.ub[j] + tol.feas {
                self.infeasible = true;
                return;
            }
            if self.lb[j] > self.ub[j] {
                let mid = 0.5 * (self.lb[j] + self.ub[j]);
                self.lb[j] = mid;
                self.ub[j] = mid;
            }
        }

        let m = self.mip.n_rows();
        for r in 0..m {
            let act = self.compute_row_activity(r);
            self.row_act[r] = act;
            if !self.check_row_feasible_exact(r, false) {
                self.infeasible = true;
                return;
            }
        }
    }

    fn compute_row_activity(&self, r: usize) -> RowActivity {
        let (cols, vals) = self.csr().row(r);
        let mut min_act = 0.0_f64;
        let mut max_act = 0.0_f64;
        let mut min_abs_sum = 0.0_f64;
        let mut max_abs_sum = 0.0_f64;
        let mut inf_min = 0u32;
        let mut inf_max = 0u32;
        for (&c_u32, &a) in cols.iter().zip(vals.iter()) {
            let c = c_u32 as usize;
            let l = self.lb[c];
            let u = self.ub[c];
            if a > 0.0 {
                if l.is_finite() {
                    let t = a * l;
                    min_act += t;
                    min_abs_sum += t.abs();
                } else {
                    inf_min += 1;
                }
                if u.is_finite() {
                    let t = a * u;
                    max_act += t;
                    max_abs_sum += t.abs();
                } else {
                    inf_max += 1;
                }
            } else if a < 0.0 {
                if u.is_finite() {
                    let t = a * u;
                    min_act += t;
                    min_abs_sum += t.abs();
                } else {
                    inf_min += 1;
                }
                if l.is_finite() {
                    let t = a * l;
                    max_act += t;
                    max_abs_sum += t.abs();
                } else {
                    inf_max += 1;
                }
            }
        }
        RowActivity {
            min_act,
            max_act,
            min_abs_sum,
            max_abs_sum,
            inf_min,
            inf_max,
        }
    }

    #[inline]
    fn row_feas_tol(&self, bound: f64, act: f64, abs_sum: f64) -> f64 {
        let scale = 1.0 + bound.abs().max(act.abs());
        (self.config.tolerances.feas * 10.0) * scale + 1e-12 * abs_sum
    }

    fn check_row_feasible_exact(&mut self, r: usize, record_trail: bool) -> bool {
        if record_trail {
            self.save_row_if_needed(r);
        }
        let act = self.compute_row_activity(r);
        self.row_act[r] = act;
        let rlo = self.row_lo[r];
        let rhi = self.row_hi[r];
        if rhi.is_finite()
            && act.inf_min == 0
            && act.min_act > rhi + self.row_feas_tol(rhi, act.min_act, act.min_abs_sum)
        {
            return false;
        }
        if rlo.is_finite()
            && act.inf_max == 0
            && act.max_act < rlo - self.row_feas_tol(rlo, act.max_act, act.max_abs_sum)
        {
            return false;
        }
        true
    }

    /// Runs the full probing pipeline and returns `ProbingResult`.
    pub fn run(mut self) -> ProbingResult {
        if self.infeasible {
            return self.into_result();
        }

        // Step 1: Initial global domain propagation across all rows.
        if !self.initial_global_propagate() {
            self.infeasible = true;
            return self.into_result();
        }

        // Step 2: Extract cliques from rows and populate implication graph.
        if self.config.extract_cliques && self.impl_graph.n_binaries() > 0 {
            let c_stats = self.clique_table.extract_from_mip_into(
                self.mip,
                &self.lb,
                &self.ub,
                &mut self.impl_graph,
                &self.config.clique_config,
            );
            self.stats.cliques_extracted = c_stats.cliques_extracted;
            self.stats.conflicts_added += c_stats.pairwise_conflicts_added;
            if c_stats.infeasible || self.impl_graph.is_infeasible() {
                self.infeasible = true;
                return self.into_result();
            }
            if !self.apply_forced_literals_from_graph() {
                self.infeasible = true;
                return self.into_result();
            }
        }

        // Step 3: Transitive closure & SCC check before probing.
        if self.config.run_transitive_closure && self.impl_graph.n_binaries() > 0 {
            let cl_res = self
                .impl_graph
                .transitive_closure(self.config.max_closure_edges_per_lit);
            if cl_res.infeasible {
                self.infeasible = true;
                return self.into_result();
            }
            self.record_equivalences(&cl_res.equivalences);
            if !self.apply_forced_literals_from_graph() {
                self.infeasible = true;
                return self.into_result();
            }
        }

        // Step 4: Budgeted probing rounds over high-impact unfixed binary variables.
        let mut total_budget_left = self.config.max_total_prop_steps;
        for round in 0..self.config.max_rounds {
            if total_budget_left == 0 || self.impl_graph.n_binaries() == 0 {
                break;
            }
            self.stats.rounds_run = round + 1;
            let candidates = self.select_probing_candidates();
            if candidates.is_empty() {
                break;
            }

            let mut round_progress = false;
            let tol_int = self.config.tolerances.int;

            for &col in candidates.iter().take(self.config.max_candidates) {
                if total_budget_left == 0 {
                    break;
                }
                let c = col as usize;
                // Skip if already fixed during an earlier probe in this round.
                if self.ub[c] - self.lb[c] <= tol_int {
                    continue;
                }
                let step_budget = total_budget_left.min(self.config.max_branch_prop_steps);
                let (steps_used, made_progress) = self.probe_binary_var(col, step_budget);
                total_budget_left = total_budget_left.saturating_sub(steps_used);
                self.stats.vars_probed += 1;
                if self.infeasible {
                    return self.into_result();
                }
                if made_progress {
                    round_progress = true;
                }
            }

            // After each round, run transitive closure on newly discovered implications.
            if self.config.run_transitive_closure && self.impl_graph.n_edges() > 0 {
                let cl_res = self
                    .impl_graph
                    .transitive_closure(self.config.max_closure_edges_per_lit);
                if cl_res.infeasible {
                    self.infeasible = true;
                    return self.into_result();
                }
                self.record_equivalences(&cl_res.equivalences);
                if !self.apply_forced_literals_from_graph() {
                    self.infeasible = true;
                    return self.into_result();
                }
            }

            if !round_progress {
                break;
            }
        }

        // Step 5: Greedy maximal clique lifting (merge overlapping pairwise conflicts into
        // stronger multi-variable cliques for Pod C & Pod E).
        if self.config.extend_cliques && self.impl_graph.n_binaries() > 0 {
            self.stats.cliques_after_extension = self
                .clique_table
                .extend_cliques(&self.impl_graph, &self.config.clique_config);
        } else {
            self.stats.cliques_after_extension = self.clique_table.n_cliques();
        }

        self.into_result()
    }

    fn initial_global_propagate(&mut self) -> bool {
        self.reset_queues();
        let m = self.mip.n_rows();
        for r in 0..m {
            self.enqueue_row(r as u32);
        }
        // Enqueue any already-fixed binary variables as literals.
        let tol_int = self.config.tolerances.int;
        let n_bin = self.impl_graph.n_binaries();
        for b in 0..n_bin {
            let col = self.impl_graph.binary_map().bin_to_col(b as u32) as usize;
            if self.ub[col] <= tol_int {
                self.enqueue_literal(Literal::new(b as u32, false));
            } else if self.lb[col] >= 1.0 - tol_int {
                self.enqueue_literal(Literal::new(b as u32, true));
            }
        }
        let budget = self.config.max_total_prop_steps.max(m * 8 + 1024);
        let (feas, _steps) = self.propagate_queues(false, budget);
        feas
    }

    fn apply_forced_literals_from_graph(&mut self) -> bool {
        let forced = self.impl_graph.forced_literals();
        if forced.is_empty() {
            return true;
        }
        self.reset_queues();
        for lit in forced {
            let (col, val) = self.impl_graph.binary_map().lit_to_col_val(lit);
            let ok = if val {
                self.tighten_lb(col as usize, 1.0, false)
            } else {
                self.tighten_ub(col as usize, 0.0, false)
            };
            if !ok {
                return false;
            }
        }
        let budget = self.config.max_branch_prop_steps;
        let (feas, _steps) = self.propagate_queues(false, budget);
        feas
    }

    /// Selects unfixed binary candidates sorted by descending impact score:
    /// `col_nnz + 2 * min(up_locks, down_locks) + clique_degree + impl_degree`.
    fn select_probing_candidates(&self) -> Vec<u32> {
        let tol_int = self.config.tolerances.int;
        let n_bin = self.impl_graph.n_binaries();
        let mut scored: Vec<(usize, usize, u32)> = Vec::with_capacity(n_bin);

        for b in 0..n_bin {
            let col = self.impl_graph.binary_map().bin_to_col(b as u32);
            let c = col as usize;
            if self.ub[c] - self.lb[c] <= tol_int {
                continue;
            }
            let (rows, vals) = self.mip.lp.csc.col(c);
            let col_nnz = rows.len();
            let mut up_locks = 0usize;
            let mut down_locks = 0usize;
            for (&r_u32, &a) in rows.iter().zip(vals.iter()) {
                let r = r_u32 as usize;
                let has_hi = self.row_hi[r].is_finite();
                let has_lo = self.row_lo[r].is_finite();
                if a > 0.0 {
                    if has_hi {
                        up_locks += 1;
                    }
                    if has_lo {
                        down_locks += 1;
                    }
                } else if a < 0.0 {
                    if has_hi {
                        down_locks += 1;
                    }
                    if has_lo {
                        up_locks += 1;
                    }
                }
            }
            let l0 = Literal::new(b as u32, false);
            let l1 = Literal::new(b as u32, true);
            let logical_deg = self.clique_table.cliques_of(l0).len()
                + self.clique_table.cliques_of(l1).len()
                + self.impl_graph.implied_by(l0).len()
                + self.impl_graph.implied_by(l1).len();
            if col_nnz == 0 && logical_deg == 0 {
                continue;
            }
            let score = col_nnz + 2 * up_locks.min(down_locks) + logical_deg;
            scored.push((score, col_nnz, col));
        }

        // Deterministic sort: highest score, then highest col_nnz, then smallest col index.
        scored.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        scored.into_iter().map(|(_, _, col)| col).collect()
    }

    /// Probes binary column `col` on both `x_col = 0` and `x_col = 1` using zero-allocation
    /// bit-exact rollback. Returns `(prop_steps_used, global_progress_made)`.
    fn probe_binary_var(&mut self, col: u32, branch_budget: usize) -> (usize, bool) {
        let c = col as usize;
        let b_idx = self.impl_graph.binary_map().col_to_bin(col).unwrap();
        let lit0 = Literal::new(b_idx, false);
        let lit1 = Literal::new(b_idx, true);

        self.branch_id = self.branch_id.wrapping_add(1);
        if self.branch_id == 0 {
            self.touch_stamp_0.fill(0);
            self.touch_stamp_1.fill(0);
            self.branch_id = 1;
        }
        let bid = self.branch_id;

        // --- Branch 0: tentatively fix x_col = 0 ---
        let (feas0, steps0) = self.run_tentative_branch(c, false, branch_budget, true, bid);

        // --- Branch 1: tentatively fix x_col = 1 ---
        let (feas1, steps1) = self.run_tentative_branch(c, true, branch_budget, false, bid);

        let total_steps = steps0 + steps1;

        // Case (b): Both branches infeasible -> problem is globally infeasible!
        if !feas0 && !feas1 {
            self.infeasible = true;
            return (total_steps, true);
        }

        // Case (a1): x_col = 0 infeasible -> permanently fix x_col = 1!
        if !feas0 && feas1 {
            self.impl_graph.mark_forced(lit1);
            self.reset_queues();
            if !self.tighten_lb(c, 1.0, false) {
                self.infeasible = true;
                return (total_steps, true);
            }
            let (ok, gsteps) = self.propagate_queues(false, branch_budget);
            if !ok {
                self.infeasible = true;
            }
            return (total_steps + gsteps, true);
        }

        // Case (a2): x_col = 1 infeasible -> permanently fix x_col = 0!
        if feas0 && !feas1 {
            self.impl_graph.mark_forced(lit0);
            self.reset_queues();
            if !self.tighten_ub(c, 0.0, false) {
                self.infeasible = true;
                return (total_steps, true);
            }
            let (ok, gsteps) = self.propagate_queues(false, branch_budget);
            if !ok {
                self.infeasible = true;
            }
            return (total_steps + gsteps, true);
        }

        // Both branches are feasible: extract (c) common tightenings, (d) equivalences,
        // (e) binary conflict pairs / implications, and (f) lifted VUB/VLB bounds!
        let tol = self.config.tolerances;
        let mut made_progress = false;
        let mut pending_global_tighten: Vec<(usize, f64, f64)> = Vec::new();
        let mut new_equivalences: Vec<BinaryEquivalence> = Vec::new();

        // First scan columns touched in Branch 0.
        let n0 = self.touched_0.len();
        for idx in 0..n0 {
            let k = self.touched_0[idx] as usize;
            if k == c {
                continue;
            }
            let k_u32 = k as u32;
            let in_both = self.touch_stamp_1[k] == bid;
            let lb0 = self.b0_lb[k];
            let ub0 = self.b0_ub[k];
            let lb1 = if in_both { self.b1_lb[k] } else { self.lb[k] };
            let ub1 = if in_both { self.b1_ub[k] } else { self.ub[k] };

            // (c) Common bound tightenings valid under BOTH x_col = 0 and x_col = 1.
            let common_lb = lb0.min(lb1);
            let common_ub = ub0.max(ub1);
            let mut new_glb = self.lb[k];
            let mut new_gub = self.ub[k];
            let mut tightened_globally = false;

            if common_lb > self.lb[k] + self.min_bound_improvement(k, self.lb[k]) {
                new_glb = common_lb;
                tightened_globally = true;
            }
            if common_ub < self.ub[k] - self.min_bound_improvement(k, self.ub[k]) {
                new_gub = common_ub;
                tightened_globally = true;
            }
            if tightened_globally {
                pending_global_tighten.push((k, new_glb, new_gub));
                made_progress = true;
            }

            if let Some(kb) = self.impl_graph.binary_map().col_to_bin(k_u32) {
                let k_fixed_0_in_b0 = ub0 <= tol.int;
                let k_fixed_1_in_b0 = lb0 >= 1.0 - tol.int;
                let k_fixed_0_in_b1 = ub1 <= tol.int;
                let k_fixed_1_in_b1 = lb1 >= 1.0 - tol.int;

                // (d) Binary equivalences:
                if k_fixed_0_in_b0 && k_fixed_1_in_b1 {
                    // x_col = 0 => x_k = 0 AND x_col = 1 => x_k = 1  ==>  x_k == x_col
                    let (lo_col, hi_col) = if col < k_u32 { (col, k_u32) } else { (k_u32, col) };
                    new_equivalences.push(BinaryEquivalence {
                        col: hi_col,
                        target: lo_col,
                        negated: false,
                    });
                } else if k_fixed_1_in_b0 && k_fixed_0_in_b1 {
                    // x_col = 0 => x_k = 1 AND x_col = 1 => x_k = 0  ==>  x_k == 1 - x_col
                    let (lo_col, hi_col) = if col < k_u32 { (col, k_u32) } else { (k_u32, col) };
                    new_equivalences.push(BinaryEquivalence {
                        col: hi_col,
                        target: lo_col,
                        negated: true,
                    });
                }

                // (e) Binary implications / conflicts from Branch 0:
                if !(k_fixed_0_in_b0 && k_fixed_0_in_b1) && !(k_fixed_1_in_b0 && k_fixed_1_in_b1) {
                    if k_fixed_0_in_b0 {
                        if self.impl_graph.add_implication(lit0, Literal::new(kb, false)) {
                            self.stats.conflicts_added += 1;
                            made_progress = true;
                        }
                    } else if k_fixed_1_in_b0 {
                        if self.impl_graph.add_implication(lit0, Literal::new(kb, true)) {
                            self.stats.conflicts_added += 1;
                            made_progress = true;
                        }
                    }
                }
            } else if self.config.detect_vub_vlb {
                // (f) Lifted continuous/integer VUB & VLB from Branch 0 (and combined with Branch 1).
                let min_imp_u = self.min_bound_improvement(k, new_gub);
                let min_imp_l = self.min_bound_improvement(k, new_glb);

                if ub0 < new_gub - min_imp_u {
                    self.impl_graph.add_bound_implication(
                        lit0,
                        BoundImplication {
                            col: k_u32,
                            bound_type: BoundType::Upper,
                            value: ub0,
                        },
                    );
                    if ub1.is_finite() && (ub1 - ub0).abs() > min_imp_u {
                        self.record_lifted_bound(LiftedVarBound {
                            var: k_u32,
                            bin_col: col,
                            bound_type: BoundType::Upper,
                            base: ub0,
                            slope: ub1 - ub0,
                        });
                    }
                }
                if lb0 > new_glb + min_imp_l {
                    self.impl_graph.add_bound_implication(
                        lit0,
                        BoundImplication {
                            col: k_u32,
                            bound_type: BoundType::Lower,
                            value: lb0,
                        },
                    );
                    if lb1.is_finite() && (lb1 - lb0).abs() > min_imp_l {
                        self.record_lifted_bound(LiftedVarBound {
                            var: k_u32,
                            bin_col: col,
                            bound_type: BoundType::Lower,
                            base: lb0,
                            slope: lb1 - lb0,
                        });
                    }
                }
            }
        }

        // Now scan columns touched in Branch 1.
        let n1 = self.touched_1.len();
        for idx in 0..n1 {
            let k = self.touched_1[idx] as usize;
            if k == c {
                continue;
            }
            let k_u32 = k as u32;
            let in_both = self.touch_stamp_0[k] == bid;
            let lb0 = if in_both { self.b0_lb[k] } else { self.lb[k] };
            let ub0 = if in_both { self.b0_ub[k] } else { self.ub[k] };
            let lb1 = self.b1_lb[k];
            let ub1 = self.b1_ub[k];

            if let Some(kb) = self.impl_graph.binary_map().col_to_bin(k_u32) {
                let k_fixed_0_in_b0 = ub0 <= tol.int;
                let k_fixed_1_in_b0 = lb0 >= 1.0 - tol.int;
                let k_fixed_0_in_b1 = ub1 <= tol.int;
                let k_fixed_1_in_b1 = lb1 >= 1.0 - tol.int;

                if !(k_fixed_0_in_b0 && k_fixed_0_in_b1) && !(k_fixed_1_in_b0 && k_fixed_1_in_b1) {
                    if k_fixed_0_in_b1 {
                        if self.impl_graph.add_implication(lit1, Literal::new(kb, false)) {
                            self.stats.conflicts_added += 1;
                            made_progress = true;
                        }
                    } else if k_fixed_1_in_b1 {
                        if self.impl_graph.add_implication(lit1, Literal::new(kb, true)) {
                            self.stats.conflicts_added += 1;
                            made_progress = true;
                        }
                    }
                }
            } else if self.config.detect_vub_vlb {
                let common_ub = ub0.max(ub1);
                let common_lb = lb0.min(lb1);
                let eff_gub = self.ub[k].min(common_ub);
                let eff_glb = self.lb[k].max(common_lb);
                let min_imp_u = self.min_bound_improvement(k, eff_gub);
                let min_imp_l = self.min_bound_improvement(k, eff_glb);

                if ub1 < eff_gub - min_imp_u {
                    self.impl_graph.add_bound_implication(
                        lit1,
                        BoundImplication {
                            col: k_u32,
                            bound_type: BoundType::Upper,
                            value: ub1,
                        },
                    );
                    // Only emit lifted VUB here if Branch 0 did not already emit one for (k, col, Upper).
                    if !(in_both && ub0 < eff_gub - min_imp_u)
                        && ub0.is_finite()
                        && (ub1 - ub0).abs() > min_imp_u
                    {
                        self.record_lifted_bound(LiftedVarBound {
                            var: k_u32,
                            bin_col: col,
                            bound_type: BoundType::Upper,
                            base: ub0,
                            slope: ub1 - ub0,
                        });
                    }
                }
                if lb1 > eff_glb + min_imp_l {
                    self.impl_graph.add_bound_implication(
                        lit1,
                        BoundImplication {
                            col: k_u32,
                            bound_type: BoundType::Lower,
                            value: lb1,
                        },
                    );
                    if !(in_both && lb0 > eff_glb + min_imp_l)
                        && lb0.is_finite()
                        && (lb1 - lb0).abs() > min_imp_l
                    {
                        self.record_lifted_bound(LiftedVarBound {
                            var: k_u32,
                            bin_col: col,
                            bound_type: BoundType::Lower,
                            base: lb0,
                            slope: lb1 - lb0,
                        });
                    }
                }
            }
        }

        if !new_equivalences.is_empty() {
            self.record_equivalences(&new_equivalences);
            made_progress = true;
        }

        // Apply any global bound tightenings deduced from common branch bounds.
        if !pending_global_tighten.is_empty() {
            self.reset_queues();
            for (k, new_glb, new_gub) in pending_global_tighten {
                if new_glb > self.lb[k] && !self.tighten_lb(k, new_glb, false) {
                    self.infeasible = true;
                    return (total_steps, true);
                }
                if new_gub < self.ub[k] && !self.tighten_ub(k, new_gub, false) {
                    self.infeasible = true;
                    return (total_steps, true);
                }
            }
            let (ok, gsteps) = self.propagate_queues(false, branch_budget);
            if !ok {
                self.infeasible = true;
            }
            return (total_steps + gsteps, true);
        }

        (total_steps, made_progress)
    }

    /// Tentatively sets `x_c = val`, runs incremental propagation, snapshots touched bounds
    /// into branch 0 or branch 1 scratch buffers, and performs bit-exact zero-allocation rollback.
    fn run_tentative_branch(
        &mut self,
        c: usize,
        val: bool,
        branch_budget: usize,
        is_branch_0: bool,
        bid: u32,
    ) -> (bool, usize) {
        self.advance_probe_stamp();
        let b_mark = self.bound_trail.len();
        let r_mark = self.row_trail.len();

        self.reset_queues();
        let ok_fix = if val {
            self.tighten_lb(c, 1.0, true)
        } else {
            self.tighten_ub(c, 0.0, true)
        };

        let (feas, steps) = if ok_fix {
            self.propagate_queues(true, branch_budget)
        } else {
            (false, 0)
        };

        // Snapshot final branch bounds of every column touched on the trail BEFORE rollback.
        if feas {
            if is_branch_0 {
                self.touched_0.clear();
                for entry in &self.bound_trail[b_mark..] {
                    let k = entry.col as usize;
                    if self.touch_stamp_0[k] != bid {
                        self.touch_stamp_0[k] = bid;
                        self.touched_0.push(entry.col);
                        self.b0_lb[k] = self.lb[k];
                        self.b0_ub[k] = self.ub[k];
                    }
                }
            } else {
                self.touched_1.clear();
                for entry in &self.bound_trail[b_mark..] {
                    let k = entry.col as usize;
                    if self.touch_stamp_1[k] != bid {
                        self.touch_stamp_1[k] = bid;
                        self.touched_1.push(entry.col);
                        self.b1_lb[k] = self.lb[k];
                        self.b1_ub[k] = self.ub[k];
                    }
                }
            }
        }

        // Bit-exact zero-allocation rollback!
        self.rollback(b_mark, r_mark);
        (feas, steps)
    }

    #[inline]
    fn advance_probe_stamp(&mut self) {
        self.probe_stamp = self.probe_stamp.wrapping_add(1);
        if self.probe_stamp == 0 {
            self.row_saved_stamp.fill(0);
            self.probe_stamp = 1;
        }
    }

    #[inline]
    fn rollback(&mut self, b_mark: usize, r_mark: usize) {
        while self.bound_trail.len() > b_mark {
            let entry = self.bound_trail.pop().unwrap();
            let c = entry.col as usize;
            if entry.is_upper {
                self.ub[c] = entry.old_val;
            } else {
                self.lb[c] = entry.old_val;
            }
        }
        while self.row_trail.len() > r_mark {
            let (r, saved_act) = self.row_trail.pop().unwrap();
            self.row_act[r as usize] = saved_act;
        }
    }

    #[inline]
    fn reset_queues(&mut self) {
        self.row_queue.clear();
        self.row_queue_stamp = self.row_queue_stamp.wrapping_add(1);
        if self.row_queue_stamp == 0 {
            self.in_row_queue.fill(0);
            self.row_queue_stamp = 1;
        }
        self.lit_queue.clear();
        self.lit_queue_stamp = self.lit_queue_stamp.wrapping_add(1);
        if self.lit_queue_stamp == 0 {
            self.lit_seen_stamp.fill(0);
            self.lit_queue_stamp = 1;
        }
    }

    #[inline]
    fn enqueue_row(&mut self, r: u32) {
        let idx = r as usize;
        if self.in_row_queue[idx] != self.row_queue_stamp {
            self.in_row_queue[idx] = self.row_queue_stamp;
            self.row_queue.push(r);
        }
    }

    #[inline]
    fn enqueue_literal(&mut self, lit: Literal) {
        let idx = lit.index();
        if self.lit_seen_stamp[idx] != self.lit_queue_stamp {
            self.lit_seen_stamp[idx] = self.lit_queue_stamp;
            self.lit_queue.push(lit);
        }
    }

    #[inline]
    fn save_row_if_needed(&mut self, r: usize) {
        if self.row_saved_stamp[r] != self.probe_stamp {
            self.row_saved_stamp[r] = self.probe_stamp;
            self.row_trail.push((r as u32, self.row_act[r]));
        }
    }

    #[inline]
    fn min_bound_improvement(&self, col: usize, old_bound: f64) -> f64 {
        if self.mip.var_types[col].is_integral() {
            0.5
        } else if !old_bound.is_finite() {
            0.0
        } else {
            (self.config.tolerances.feas * 10.0).max(1e-5 * (1.0 + old_bound.abs()))
        }
    }

    /// Attempts to tighten `lb[col]` to `new_lb`.
    /// Returns `false` if this creates an empty domain (`new_lb > ub[col] + feas_tol`).
    fn tighten_lb(&mut self, col: usize, mut new_lb: f64, record_trail: bool) -> bool {
        if !new_lb.is_finite() {
            return true;
        }
        let tol = self.config.tolerances;
        if self.mip.var_types[col].is_integral() {
            new_lb = (new_lb - tol.int).ceil();
        }
        let old_lb = self.lb[col];
        if new_lb <= old_lb {
            return true;
        }
        let cur_ub = self.ub[col];
        if new_lb > cur_ub + tol.feas {
            return false;
        }
        // Clamp tiny overshoot within feas_tol to cur_ub.
        if new_lb > cur_ub {
            new_lb = cur_ub;
        }
        // Ignore negligible continuous improvements (unless infinite -> finite or fixing).
        if old_lb.is_finite()
            && new_lb < cur_ub - tol.feas
            && new_lb - old_lb <= self.min_bound_improvement(col, old_lb)
        {
            return true;
        }

        if record_trail {
            self.bound_trail.push(BoundTrailEntry {
                col: col as u32,
                is_upper: false,
                old_val: old_lb,
            });
        }
        self.lb[col] = new_lb;

        // Update incident row activities and enqueue affected rows.
        let (rows, vals) = self.mip.lp.csc.col(col);
        for k in 0..rows.len() {
            let r = rows[k] as usize;
            let a = vals[k];
            if record_trail {
                self.save_row_if_needed(r);
            }
            let act = &mut self.row_act[r];
            let mut need_recompute = false;
            if a > 0.0 {
                // lb contributes to min_act
                if old_lb.is_finite() {
                    let old_term = a * old_lb;
                    let new_term = a * new_lb;
                    let prev = act.min_act;
                    act.min_act = prev + (new_term - old_term);
                    act.min_abs_sum =
                        (act.min_abs_sum + new_term.abs() - old_term.abs()).max(0.0);
                    if old_term.abs() > 1e8
                        || act.min_abs_sum > 1e8 * (1.0 + act.min_act.abs())
                    {
                        need_recompute = true;
                    }
                } else {
                    let new_term = a * new_lb;
                    act.inf_min = act.inf_min.saturating_sub(1);
                    act.min_act += new_term;
                    act.min_abs_sum += new_term.abs();
                }
            } else if a < 0.0 {
                // lb contributes to max_act
                if old_lb.is_finite() {
                    let old_term = a * old_lb;
                    let new_term = a * new_lb;
                    let prev = act.max_act;
                    act.max_act = prev + (new_term - old_term);
                    act.max_abs_sum =
                        (act.max_abs_sum + new_term.abs() - old_term.abs()).max(0.0);
                    if old_term.abs() > 1e8
                        || act.max_abs_sum > 1e8 * (1.0 + act.max_act.abs())
                    {
                        need_recompute = true;
                    }
                } else {
                    let new_term = a * new_lb;
                    act.inf_max = act.inf_max.saturating_sub(1);
                    act.max_act += new_term;
                    act.max_abs_sum += new_term.abs();
                }
            }
            if need_recompute {
                self.row_act[r] = self.compute_row_activity(r);
            }
            self.enqueue_row(r as u32);
        }

        // If binary column became fixed to 1, enqueue its literal!
        if new_lb >= 1.0 - tol.int {
            if let Some(b) = self.impl_graph.binary_map().col_to_bin(col as u32) {
                self.enqueue_literal(Literal::new(b, true));
            }
        }
        true
    }

    /// Attempts to tighten `ub[col]` to `new_ub`.
    /// Returns `false` if this creates an empty domain (`new_ub < lb[col] - feas_tol`).
    fn tighten_ub(&mut self, col: usize, mut new_ub: f64, record_trail: bool) -> bool {
        if !new_ub.is_finite() {
            return true;
        }
        let tol = self.config.tolerances;
        if self.mip.var_types[col].is_integral() {
            new_ub = (new_ub + tol.int).floor();
        }
        let old_ub = self.ub[col];
        if new_ub >= old_ub {
            return true;
        }
        let cur_lb = self.lb[col];
        if new_ub < cur_lb - tol.feas {
            return false;
        }
        if new_ub < cur_lb {
            new_ub = cur_lb;
        }
        if old_ub.is_finite()
            && new_ub > cur_lb + tol.feas
            && old_ub - new_ub <= self.min_bound_improvement(col, old_ub)
        {
            return true;
        }

        if record_trail {
            self.bound_trail.push(BoundTrailEntry {
                col: col as u32,
                is_upper: true,
                old_val: old_ub,
            });
        }
        self.ub[col] = new_ub;

        let (rows, vals) = self.mip.lp.csc.col(col);
        for k in 0..rows.len() {
            let r = rows[k] as usize;
            let a = vals[k];
            if record_trail {
                self.save_row_if_needed(r);
            }
            let act = &mut self.row_act[r];
            let mut need_recompute = false;
            if a > 0.0 {
                // ub contributes to max_act
                if old_ub.is_finite() {
                    let old_term = a * old_ub;
                    let new_term = a * new_ub;
                    let prev = act.max_act;
                    act.max_act = prev + (new_term - old_term);
                    act.max_abs_sum =
                        (act.max_abs_sum + new_term.abs() - old_term.abs()).max(0.0);
                    if old_term.abs() > 1e8
                        || act.max_abs_sum > 1e8 * (1.0 + act.max_act.abs())
                    {
                        need_recompute = true;
                    }
                } else {
                    let new_term = a * new_ub;
                    act.inf_max = act.inf_max.saturating_sub(1);
                    act.max_act += new_term;
                    act.max_abs_sum += new_term.abs();
                }
            } else if a < 0.0 {
                // ub contributes to min_act
                if old_ub.is_finite() {
                    let old_term = a * old_ub;
                    let new_term = a * new_ub;
                    let prev = act.min_act;
                    act.min_act = prev + (new_term - old_term);
                    act.min_abs_sum =
                        (act.min_abs_sum + new_term.abs() - old_term.abs()).max(0.0);
                    if old_term.abs() > 1e8
                        || act.min_abs_sum > 1e8 * (1.0 + act.min_act.abs())
                    {
                        need_recompute = true;
                    }
                } else {
                    let new_term = a * new_ub;
                    act.inf_min = act.inf_min.saturating_sub(1);
                    act.min_act += new_term;
                    act.min_abs_sum += new_term.abs();
                }
            }
            if need_recompute {
                self.row_act[r] = self.compute_row_activity(r);
            }
            self.enqueue_row(r as u32);
        }

        // If binary column became fixed to 0, enqueue its literal!
        if new_ub <= tol.int {
            if let Some(b) = self.impl_graph.binary_map().col_to_bin(col as u32) {
                self.enqueue_literal(Literal::new(b, false));
            }
        }
        true
    }

    /// Runs coupled literal (implication graph + clique table) and linear row activity
    /// propagation until fixpoint, infeasibility, or `step_budget` exhaustion.
    fn propagate_queues(&mut self, record_trail: bool, step_budget: usize) -> (bool, usize) {
        let mut steps = 0usize;
        let mut lit_head = 0usize;
        let mut row_head = 0usize;

        while lit_head < self.lit_queue.len() || row_head < self.row_queue.len() {
            // Drain fast literal implications & cliques first.
            while lit_head < self.lit_queue.len() {
                let lit = self.lit_queue[lit_head];
                lit_head += 1;

                // Direct binary implications: lit => target.
                let n_imp = self.impl_graph.implied_by(lit).len();
                for i in 0..n_imp {
                    let target = self.impl_graph.implied_by(lit)[i];
                    let (t_col, t_val) = self.impl_graph.binary_map().lit_to_col_val(target);
                    let ok = if t_val {
                        self.tighten_lb(t_col as usize, 1.0, record_trail)
                    } else {
                        self.tighten_ub(t_col as usize, 0.0, record_trail)
                    };
                    if !ok {
                        self.stats.prop_steps += steps;
                        return (false, steps);
                    }
                }

                // Variable bound implications: lit => x_k >= v or <= v.
                let n_bimp = self.impl_graph.bound_implications(lit).len();
                for i in 0..n_bimp {
                    let bimp = self.impl_graph.bound_implications(lit)[i];
                    let ok = match bimp.bound_type {
                        BoundType::Lower => {
                            self.tighten_lb(bimp.col as usize, bimp.value, record_trail)
                        }
                        BoundType::Upper => {
                            self.tighten_ub(bimp.col as usize, bimp.value, record_trail)
                        }
                    };
                    if !ok {
                        self.stats.prop_steps += steps;
                        return (false, steps);
                    }
                }

                // Clique propagation: every other literal w in every clique containing `lit`
                // must be false (`!w`).
                let n_cl = self.clique_table.cliques_of(lit).len();
                for ci in 0..n_cl {
                    let cid = self.clique_table.cliques_of(lit)[ci] as usize;
                    let cl_len = self.clique_table.clique(cid).len();
                    for wi in 0..cl_len {
                        let w = self.clique_table.clique(cid)[wi];
                        if w == lit {
                            continue;
                        }
                        let neg_w = w.neg();
                        let (w_col, w_val) = self.impl_graph.binary_map().lit_to_col_val(neg_w);
                        let ok = if w_val {
                            self.tighten_lb(w_col as usize, 1.0, record_trail)
                        } else {
                            self.tighten_ub(w_col as usize, 0.0, record_trail)
                        };
                        if !ok {
                            self.stats.prop_steps += steps;
                            return (false, steps);
                        }
                    }
                }
            }

            // Propagate one linear row from row_queue.
            if row_head < self.row_queue.len() {
                if steps >= step_budget {
                    break;
                }
                let r = self.row_queue[row_head] as usize;
                row_head += 1;
                // Allow re-enqueuing this row later if another column in it tightens.
                self.in_row_queue[r] = 0;
                steps += 1;

                if !self.propagate_row(r, record_trail) {
                    self.stats.prop_steps += steps;
                    return (false, steps);
                }
            }
        }

        self.stats.prop_steps += steps;
        (true, steps)
    }

    /// Computes a safe outward-rounded bound `(rhs - other_act) / coeff`.
    ///
    /// Accounts for both:
    /// 1. Catastrophic cancellation in `other_act` via `abs_sum` (sum of `|a_j * b_j|`).
    /// 2. Row primal feasibility tolerance `feas_tol` amplified when `|coeff| < 1.0`.
    ///
    /// Returns `None` if floating-point amplification makes the bound unreliable.
    #[inline]
    fn safe_derived_bound(
        rhs: f64,
        other_act: f64,
        abs_sum: f64,
        coeff: f64,
        is_upper: bool,
        feas_tol: f64,
    ) -> Option<f64> {
        let raw = (rhs - other_act) / coeff;
        if !raw.is_finite() {
            return None;
        }
        let abs_c = coeff.abs();
        let num_err = 1e-12 * (1.0 + rhs.abs() + abs_sum) / abs_c;
        if num_err > 1e-5 * (1.0 + raw.abs()) {
            return None;
        }
        let feas_slack = if abs_c < 1.0 { feas_tol / abs_c } else { 0.0 };
        let margin = num_err + feas_slack;
        if is_upper {
            Some(raw + margin)
        } else {
            Some(raw - margin)
        }
    }

    fn propagate_row(&mut self, r: usize, record_trail: bool) -> bool {
        let act = self.row_act[r];
        let rlo = self.row_lo[r];
        let rhi = self.row_hi[r];
        let pivot_tol = self.config.tolerances.pivot;
        let feas_tol = self.config.tolerances.feas;

        // Fast feasibility check (verify exact row activity before declaring infeasible!).
        if rhi.is_finite()
            && act.inf_min == 0
            && act.min_act > rhi + self.row_feas_tol(rhi, act.min_act, act.min_abs_sum)
        {
            if !self.check_row_feasible_exact(r, record_trail) {
                return false;
            }
        }
        if rlo.is_finite()
            && act.inf_max == 0
            && act.max_act < rlo - self.row_feas_tol(rlo, act.max_act, act.max_abs_sum)
        {
            if !self.check_row_feasible_exact(r, record_trail) {
                return false;
            }
        }

        // Re-read potentially refreshed activity.
        let act = self.row_act[r];
        let do_upper = rhi.is_finite() && act.inf_min <= 1;
        let do_lower = rlo.is_finite() && act.inf_max <= 1;
        if !do_upper && !do_lower {
            return true;
        }

        // Note: row_ptr range lookup via indices avoids holding an immutable borrow on self
        // while calling tighten_lb/tighten_ub.
        let row_start = self.csr().row_ptr[r];
        let row_end = self.csr().row_ptr[r + 1];

        for k in row_start..row_end {
            let (col, a) = {
                let csr = self.csr();
                (csr.col_idx[k] as usize, csr.values[k])
            };
            if a.abs() < pivot_tol {
                continue;
            }

            // Re-read live row activity and column bounds since earlier iterations in this row
            // may have tightened another variable in the same row.
            let cur_act = self.row_act[r];

            // Side 1: sum_j a_j x_j <= rhi
            if rhi.is_finite() && cur_act.inf_min <= 1 {
                if a > 0.0 {
                    let l = self.lb[col];
                    let other_min = if cur_act.inf_min == 0 {
                        Some(cur_act.min_act - a * l)
                    } else if !l.is_finite() {
                        Some(cur_act.min_act)
                    } else {
                        None
                    };
                    if let Some(om) = other_min {
                        if let Some(new_ub) = Self::safe_derived_bound(
                            rhi,
                            om,
                            cur_act.min_abs_sum,
                            a,
                            true,
                            feas_tol,
                        ) {
                            if new_ub < self.ub[col] {
                                if !self.tighten_ub(col, new_ub, record_trail) {
                                    // Double-check exact activity before confirming infeasibility.
                                    if !self.check_row_feasible_exact(r, record_trail) {
                                        return false;
                                    }
                                    let exact_act = self.row_act[r];
                                    let l2 = self.lb[col];
                                    let om2 = if exact_act.inf_min == 0 {
                                        Some(exact_act.min_act - a * l2)
                                    } else if !l2.is_finite() {
                                        Some(exact_act.min_act)
                                    } else {
                                        None
                                    };
                                    if let Some(om2) = om2 {
                                        if let Some(new_ub2) = Self::safe_derived_bound(
                                            rhi,
                                            om2,
                                            exact_act.min_abs_sum,
                                            a,
                                            true,
                                            feas_tol,
                                        ) {
                                            if !self.tighten_ub(col, new_ub2, record_trail) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // a < 0: lower bound on x_col from upper row bound.
                    let u = self.ub[col];
                    let other_min = if cur_act.inf_min == 0 {
                        Some(cur_act.min_act - a * u)
                    } else if !u.is_finite() {
                        Some(cur_act.min_act)
                    } else {
                        None
                    };
                    if let Some(om) = other_min {
                        if let Some(new_lb) = Self::safe_derived_bound(
                            rhi,
                            om,
                            cur_act.min_abs_sum,
                            a,
                            false,
                            feas_tol,
                        ) {
                            if new_lb > self.lb[col] {
                                if !self.tighten_lb(col, new_lb, record_trail) {
                                    if !self.check_row_feasible_exact(r, record_trail) {
                                        return false;
                                    }
                                    let exact_act = self.row_act[r];
                                    let u2 = self.ub[col];
                                    let om2 = if exact_act.inf_min == 0 {
                                        Some(exact_act.min_act - a * u2)
                                    } else if !u2.is_finite() {
                                        Some(exact_act.min_act)
                                    } else {
                                        None
                                    };
                                    if let Some(om2) = om2 {
                                        if let Some(new_lb2) = Self::safe_derived_bound(
                                            rhi,
                                            om2,
                                            exact_act.min_abs_sum,
                                            a,
                                            false,
                                            feas_tol,
                                        ) {
                                            if !self.tighten_lb(col, new_lb2, record_trail) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Re-read live row activity after upper side.
            let cur_act = self.row_act[r];

            // Side 2: sum_j a_j x_j >= rlo
            if rlo.is_finite() && cur_act.inf_max <= 1 {
                if a > 0.0 {
                    let u = self.ub[col];
                    let other_max = if cur_act.inf_max == 0 {
                        Some(cur_act.max_act - a * u)
                    } else if !u.is_finite() {
                        Some(cur_act.max_act)
                    } else {
                        None
                    };
                    if let Some(om) = other_max {
                        if let Some(new_lb) = Self::safe_derived_bound(
                            rlo,
                            om,
                            cur_act.max_abs_sum,
                            a,
                            false,
                            feas_tol,
                        ) {
                            if new_lb > self.lb[col] {
                                if !self.tighten_lb(col, new_lb, record_trail) {
                                    if !self.check_row_feasible_exact(r, record_trail) {
                                        return false;
                                    }
                                    let exact_act = self.row_act[r];
                                    let u2 = self.ub[col];
                                    let om2 = if exact_act.inf_max == 0 {
                                        Some(exact_act.max_act - a * u2)
                                    } else if !u2.is_finite() {
                                        Some(exact_act.max_act)
                                    } else {
                                        None
                                    };
                                    if let Some(om2) = om2 {
                                        if let Some(new_lb2) = Self::safe_derived_bound(
                                            rlo,
                                            om2,
                                            exact_act.max_abs_sum,
                                            a,
                                            false,
                                            feas_tol,
                                        ) {
                                            if !self.tighten_lb(col, new_lb2, record_trail) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // a < 0: upper bound on x_col from lower row bound.
                    let l = self.lb[col];
                    let other_max = if cur_act.inf_max == 0 {
                        Some(cur_act.max_act - a * l)
                    } else if !l.is_finite() {
                        Some(cur_act.max_act)
                    } else {
                        None
                    };
                    if let Some(om) = other_max {
                        if let Some(new_ub) = Self::safe_derived_bound(
                            rlo,
                            om,
                            cur_act.max_abs_sum,
                            a,
                            true,
                            feas_tol,
                        ) {
                            if new_ub < self.ub[col] {
                                if !self.tighten_ub(col, new_ub, record_trail) {
                                    if !self.check_row_feasible_exact(r, record_trail) {
                                        return false;
                                    }
                                    let exact_act = self.row_act[r];
                                    let l2 = self.lb[col];
                                    let om2 = if exact_act.inf_max == 0 {
                                        Some(exact_act.max_act - a * l2)
                                    } else if !l2.is_finite() {
                                        Some(exact_act.max_act)
                                    } else {
                                        None
                                    };
                                    if let Some(om2) = om2 {
                                        if let Some(new_ub2) = Self::safe_derived_bound(
                                            rlo,
                                            om2,
                                            exact_act.max_abs_sum,
                                            a,
                                            true,
                                            feas_tol,
                                        ) {
                                            if !self.tighten_ub(col, new_ub2, record_trail) {
                                                return false;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn record_equivalences(&mut self, eqs: &[BinaryEquivalence]) {
        for &eq in eqs {
            if !self.equivalences.contains(&eq) {
                self.equivalences.push(eq);
            }
        }
    }

    fn record_lifted_bound(&mut self, lb: LiftedVarBound) {
        for existing in &mut self.lifted_bounds {
            if existing.var == lb.var
                && existing.bin_col == lb.bin_col
                && existing.bound_type == lb.bound_type
            {
                // Keep the tighter bound at both x_bin = 0 and x_bin = 1.
                let e0 = existing.base;
                let e1 = existing.base + existing.slope;
                let n0 = lb.base;
                let n1 = lb.base + lb.slope;
                match lb.bound_type {
                    BoundType::Upper => {
                        let b0 = e0.min(n0);
                        let b1 = e1.min(n1);
                        existing.base = b0;
                        existing.slope = b1 - b0;
                    }
                    BoundType::Lower => {
                        let b0 = e0.max(n0);
                        let b1 = e1.max(n1);
                        existing.base = b0;
                        existing.slope = b1 - b0;
                    }
                }
                return;
            }
        }
        self.lifted_bounds.push(lb);
        self.stats.vub_vlb_found = self.lifted_bounds.len();
    }

    fn into_result(mut self) -> ProbingResult {
        let status = if self.infeasible {
            ProbingStatus::Infeasible
        } else {
            ProbingStatus::Ok
        };

        let tol = self.config.tolerances;
        let mut fixed_vars = Vec::new();
        let mut tightened_bounds = Vec::new();

        if status == ProbingStatus::Ok {
            for j in 0..self.mip.n_cols() {
                let ol = self.orig_lb[j];
                let ou = self.orig_ub[j];
                let nl = self.lb[j];
                let nu = self.ub[j];
                let lb_changed = nl > ol + tol.zero || (!ol.is_finite() && nl.is_finite());
                let ub_changed = nu < ou - tol.zero || (!ou.is_finite() && nu.is_finite());
                if lb_changed || ub_changed {
                    tightened_bounds.push(BoundTightening {
                        col: j as u32,
                        old_lower: ol,
                        old_upper: ou,
                        new_lower: nl,
                        new_upper: nu,
                    });
                    let was_fixed = (ou - ol).abs() <= tol.feas;
                    let is_fixed = (nu - nl).abs() <= tol.feas;
                    if !was_fixed && is_fixed {
                        let val = if self.mip.var_types[j].is_integral() {
                            (0.5 * (nl + nu)).round()
                        } else {
                            0.5 * (nl + nu)
                        };
                        fixed_vars.push((j as u32, val));
                    }
                }
            }
        }

        self.stats.fixed_vars = fixed_vars.len();
        self.stats.bound_tightenings = tightened_bounds.len();
        self.stats.equivalences_found = self.equivalences.len();
        self.stats.vub_vlb_found = self.lifted_bounds.len();

        ProbingResult {
            status,
            lower: self.lb,
            upper: self.ub,
            fixed_vars,
            tightened_bounds,
            equivalences: self.equivalences,
            lifted_bounds: self.lifted_bounds,
            clique_table: self.clique_table,
            impl_graph: self.impl_graph,
            stats: self.stats,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nm_core::{CscMatrix, LpProblem, Sense, Triplet, VarType};

    fn build_mip(
        n_rows: usize,
        n_cols: usize,
        triplets: &[Triplet],
        row_sense: Vec<RowSense>,
        rhs: Vec<f64>,
        range_val: Vec<f64>,
        var_types: Vec<VarType>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    ) -> MipProblem {
        let csc = CscMatrix::from_triplets(n_rows, n_cols, triplets).unwrap();
        let lp = LpProblem {
            name: "probe_test".into(),
            sense: Sense::Min,
            obj_offset: 0.0,
            obj: vec![1.0; n_cols],
            lower,
            upper,
            row_sense,
            rhs,
            range_val,
            csc,
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        MipProblem::new(lp, var_types).unwrap()
    }

    #[test]
    fn probing_detects_hidden_binary_fixing() {
        // x0, x1, x2 in {0, 1}:
        // Row 0: x0 + x1 <= 1   (x0=1 => x1=0)
        // Row 1: x0 + x2 <= 1   (x0=1 => x2=0)
        // Row 2: x1 + x2 >= 1   (x1=0 and x2=0 is INFEASIBLE!)
        // Linear bound propagation alone sees nothing (min/max activities all slack).
        // Probing x0=1 propagates x1=0, x2=0 -> violates Row 2 -> permanently fixes x0 = 0!
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(2, 1, 1.0),
            Triplet::new(2, 2, 1.0),
        ];
        let mip = build_mip(
            3,
            3,
            &triplets,
            vec![RowSense::Le, RowSense::Le, RowSense::Ge],
            vec![1.0, 1.0, 1.0],
            vec![0.0; 3],
            vec![VarType::Binary; 3],
            vec![0.0; 3],
            vec![1.0; 3],
        );
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);
        assert_eq!(res.lower[0], 0.0);
        assert_eq!(res.upper[0], 0.0);
        assert!(res.fixed_vars.contains(&(0, 0.0)));
    }

    #[test]
    fn probing_detects_hidden_infeasibility() {
        // Odd cycle of 2-SAT clauses (both x0=0 and x0=1 lead to contradiction!):
        // x0 + x1 <= 1, x0 + x2 <= 1, x1 + x2 >= 1  => forces x0 = 0
        // (1-x0) + x3 <= 1, (1-x0) + x4 <= 1, x3 + x4 >= 1 => forces x0 = 1
        // Together: completely infeasible, yet LP relaxation is feasible (all x = 0.5)!
        let triplets = vec![
            // x0=1 fails:
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, 1.0),
            Triplet::new(1, 2, 1.0),
            Triplet::new(2, 1, 1.0),
            Triplet::new(2, 2, 1.0),
            // x0=0 fails: -x0 + x3 <= 0, -x0 + x4 <= 0, x3 + x4 >= 1
            Triplet::new(3, 0, -1.0),
            Triplet::new(3, 3, 1.0),
            Triplet::new(4, 0, -1.0),
            Triplet::new(4, 4, 1.0),
            Triplet::new(5, 3, 1.0),
            Triplet::new(5, 4, 1.0),
        ];
        let mip = build_mip(
            6,
            5,
            &triplets,
            vec![
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
                RowSense::Le,
                RowSense::Le,
                RowSense::Ge,
            ],
            vec![1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            vec![0.0; 6],
            vec![VarType::Binary; 5],
            vec![0.0; 5],
            vec![1.0; 5],
        );
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Infeasible);
    }

    #[test]
    fn probing_deduces_common_tightening_and_vub_lifting() {
        // x0 binary, y continuous in [0, 100]:
        // Row 0: y + 10 x0 <= 30  -> x0=0 => y <= 30; x0=1 => y <= 20
        // Row 1: y - 15 x0 <= 25  -> x0=0 => y <= 25; x0=1 => y <= 40
        // Combined per branch:
        //   x0 = 0 => y <= 25
        //   x0 = 1 => y <= 20
        // Common global tightening: y <= max(25, 20) = 25!
        // Lifted VUB: y <= 25 + (20 - 25) * x0 = 25 - 5 * x0!
        let triplets = vec![
            Triplet::new(0, 0, 10.0),
            Triplet::new(0, 1, 1.0),
            Triplet::new(1, 0, -15.0),
            Triplet::new(1, 1, 1.0),
        ];
        let mip = build_mip(
            2,
            2,
            &triplets,
            vec![RowSense::Le, RowSense::Le],
            vec![30.0, 25.0],
            vec![0.0; 2],
            vec![VarType::Binary, VarType::Continuous],
            vec![0.0, 0.0],
            vec![1.0, 100.0],
        );
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);
        assert!((res.upper[1] - 25.0).abs() < 1e-9, "got ub {}", res.upper[1]);

        let vub = res
            .lifted_bounds
            .iter()
            .find(|b| b.var == 1 && b.bin_col == 0 && b.bound_type == BoundType::Upper)
            .expect("lifted VUB must be found");
        assert!((vub.base - 25.0).abs() < 1e-9);
        assert!((vub.slope - (-5.0)).abs() < 1e-9);

        // Verify Cut validity at both x0=0 (y<=25) and x0=1 (y<=20).
        let cut = vub.to_cut();
        assert_eq!(cut.violation(&[0.0, 25.0]), 0.0);
        assert_eq!(cut.violation(&[1.0, 20.0]), 0.0);
        assert!((cut.violation(&[1.0, 25.0]) - 5.0).abs() < 1e-9);
    }

    #[test]
    fn probing_deduces_binary_equivalence() {
        // x0, x1, x2 in {0, 1}:
        // x0 - x1 <= 0 (x0 <= x1)
        // x1 - x2 <= 0 (x1 <= x2)
        // x2 - x0 <= 0 (x2 <= x0)
        // => x0 == x1 == x2!
        let triplets = vec![
            Triplet::new(0, 0, 1.0),
            Triplet::new(0, 1, -1.0),
            Triplet::new(1, 1, 1.0),
            Triplet::new(1, 2, -1.0),
            Triplet::new(2, 2, 1.0),
            Triplet::new(2, 0, -1.0),
        ];
        let mip = build_mip(
            3,
            3,
            &triplets,
            vec![RowSense::Le; 3],
            vec![0.0; 3],
            vec![0.0; 3],
            vec![VarType::Binary; 3],
            vec![0.0; 3],
            vec![1.0; 3],
        );
        let res = probe_problem(&mip, &ProbingConfig::default());
        assert_eq!(res.status, ProbingStatus::Ok);
        assert!(res.equivalences.contains(&BinaryEquivalence {
            col: 1,
            target: 0,
            negated: false,
        }));
        assert!(res.equivalences.contains(&BinaryEquivalence {
            col: 2,
            target: 0,
            negated: false,
        }));
    }
}
