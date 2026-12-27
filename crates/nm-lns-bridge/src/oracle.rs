//! Live presolved sub-MIP oracle implementing `nm_heur_lns::SubMipOracle`
//! via `nm_presolve::presolve` + single-threaded `nm_node::solve_mip_bc`.

use std::time::{Duration, Instant};

use nm_bb_tree::{BbConfig, NodeSelectionPolicy};
use nm_branching::to_min_bound;
use nm_core::{MipProblem, MipSolution, MipStatus, PresolvePostsolve, Sense};
use nm_heur_fast::polish_and_verify;
use nm_heur_lns::{verify_mip_feasible, SubMipLimits, SubMipOracle};
use nm_node::{solve_mip_bc, BcNodeConfig};
use nm_presolve::{presolve, PresolveConfig, PresolveStatus};

/// Configuration knobs for [`RealSubMipOracle`].
#[derive(Debug, Clone)]
pub struct SubMipOracleConfig {
    /// Enable fast algebraic presolve before sub-MIP Branch-and-Cut (default `true`).
    pub enable_presolve: bool,
    /// Maximum presolve rounds run on each compressed sub-MIP (default `2`, clamped to `1..=4`).
    pub presolve_max_rounds: usize,
    /// Enable shallow root/local cutting planes inside the sub-MIP solver (default `true`).
    pub enable_local_cuts: bool,
    /// Maximum separation rounds at the sub-MIP root node (default `2`).
    pub root_cut_max_rounds: usize,
    /// Maximum cuts added at the sub-MIP root node (default `32`).
    pub root_cut_budget: usize,
    /// Maximum depth for local cuts inside the sub-MIP (default `2`).
    pub local_cut_max_depth: u32,
    /// Maximum temporary local cuts per non-root sub-MIP node (default `8`).
    pub local_cut_budget: usize,
    /// Enable fast rounding heuristics inside the sub-MIP B&B nodes (default `true`).
    pub enable_node_heuristics: bool,
    /// Enable 1-UIP / Farkas conflict analysis inside the sub-MIP (default `true`).
    pub enable_conflict_analysis: bool,
    /// Enable reduced-cost fixing inside the sub-MIP (default `true`).
    pub enable_reduced_cost_fixing: bool,
    /// Maximum Dual Simplex iterations per sub-MIP node LP solve (default `20_000`).
    pub max_lp_iters_per_node: u64,
    /// Maximum consecutive plunge steps in the sub-MIP tree (default `12`).
    pub plunge_depth: u32,
    /// Strong branching probe iteration limit inside the sub-MIP (default `32`).
    pub sb_probe_iter_limit: u32,
    /// Strong branching maximum candidate count inside the sub-MIP (default `16`).
    pub sb_max_candidates: usize,
    /// Strong branching lookahead stall limit inside the sub-MIP (default `2`).
    pub sb_lookahead: usize,
    /// Reliability threshold `eta_rel` inside the sub-MIP (default `4`).
    pub sb_eta_rel: u32,
    /// Relative MIP gap target inside the sub-MIP (default `1e-4`).
    pub submip_rel_gap: f64,
    /// Optional external hard wall-clock deadline enforced across sub-MIP solves.
    pub hard_deadline: Option<Instant>,
}

impl Default for SubMipOracleConfig {
    fn default() -> Self {
        Self {
            enable_presolve: true,
            presolve_max_rounds: 2,
            enable_local_cuts: true,
            root_cut_max_rounds: 1,
            root_cut_budget: 24,
            local_cut_max_depth: 1,
            local_cut_budget: 6,
            enable_node_heuristics: true,
            enable_conflict_analysis: true,
            enable_reduced_cost_fixing: true,
            max_lp_iters_per_node: 12_000,
            plunge_depth: 20,
            sb_probe_iter_limit: 16,
            sb_max_candidates: 8,
            sb_lookahead: 2,
            sb_eta_rel: 2,
            submip_rel_gap: 1e-4,
            hard_deadline: None,
        }
    }
}

/// Cumulative telemetry collected by [`RealSubMipOracle`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SubMipOracleStats {
    pub calls: u64,
    pub presolve_solved: u64,
    pub presolve_infeasible: u64,
    pub bb_calls: u64,
    pub solutions_returned: u64,
    pub infeasible_outcomes: u64,
    pub node_limit_outcomes: u64,
    pub time_limit_outcomes: u64,
    pub total_nodes_explored: u64,
    pub total_lp_iters: u64,
    pub total_presolve_time_s: f64,
    pub total_bb_time_s: f64,
    pub total_time_s: f64,
}

/// Real sub-MIP solver implementing [`SubMipOracle`] using fast 1-2 round `nm-presolve`
/// followed by strictly single-threaded, node/time/cutoff-bounded `nm-node::solve_mip_bc`.
#[derive(Debug, Clone)]
pub struct RealSubMipOracle {
    config: SubMipOracleConfig,
    stats: SubMipOracleStats,
    last_nodes: Option<u64>,
    last_status: Option<MipStatus>,
    last_solve_time_s: f64,
}

impl Default for RealSubMipOracle {
    fn default() -> Self {
        Self::new(SubMipOracleConfig::default())
    }
}

impl RealSubMipOracle {
    /// Creates a new `RealSubMipOracle` with the specified configuration.
    pub fn new(config: SubMipOracleConfig) -> Self {
        Self {
            config,
            stats: SubMipOracleStats::default(),
            last_nodes: None,
            last_status: None,
            last_solve_time_s: 0.0,
        }
    }

    /// Borrows the current oracle configuration.
    #[inline]
    pub fn config(&self) -> &SubMipOracleConfig {
        &self.config
    }

    /// Mutably borrows the oracle configuration.
    #[inline]
    pub fn config_mut(&mut self) -> &mut SubMipOracleConfig {
        &mut self.config
    }

    /// Updates the optional hard wall-clock deadline enforced on subsequent sub-MIP solves.
    #[inline]
    pub fn set_hard_deadline(&mut self, deadline: Option<Instant>) {
        self.config.hard_deadline = deadline;
    }

    /// Returns cumulative execution statistics.
    #[inline]
    pub fn stats(&self) -> &SubMipOracleStats {
        &self.stats
    }

    /// Resets cumulative execution statistics.
    #[inline]
    pub fn reset_stats(&mut self) {
        self.stats = SubMipOracleStats::default();
    }

    /// Returns the termination status of the most recent `solve_sub_mip` call.
    #[inline]
    pub fn last_status(&self) -> Option<MipStatus> {
        self.last_status
    }

    /// Returns wall-clock seconds spent in the most recent `solve_sub_mip` call.
    #[inline]
    pub fn last_solve_time_s(&self) -> f64 {
        self.last_solve_time_s
    }

    fn effective_time_budget_s(&self, limits: &SubMipLimits) -> f64 {
        let mut rem = if limits.time_limit_s.is_finite() {
            limits.time_limit_s.max(0.0)
        } else {
            0.0
        };
        if let Some(dl) = self.config.hard_deadline {
            let dl_rem = dl.saturating_duration_since(Instant::now()).as_secs_f64();
            rem = rem.min(dl_rem);
        }
        rem
    }

    fn build_presolve_config(&self, limits: &SubMipLimits) -> PresolveConfig {
        let mut pcfg = PresolveConfig::default();
        pcfg.max_rounds = self.config.presolve_max_rounds.clamp(1, 4);
        pcfg.tol = limits.tol;
        pcfg
    }

    fn build_bb_and_node_configs(
        &self,
        work_mip: &MipProblem,
        limits: &SubMipLimits,
        remaining_time_s: f64,
    ) -> (BbConfig, BcNodeConfig) {
        let mut tol = limits.tol;
        tol.mip_rel_gap = tol.mip_rel_gap.max(self.config.submip_rel_gap.max(0.0));

        let initial_cutoff = match limits.cutoff_obj {
            Some(c) if c.is_finite() => {
                let c_min = to_min_bound(c, work_mip.lp.sense);
                // Relax cutoff by a tiny 1e-9*(1+|c|) so exact-boundary solutions are not
                // rejected by BbEngine's `lb >= cutoff` test; nm-heur-lns still enforces strict
                // improvement on the unmapped solution.
                c_min + 1e-9 * (1.0 + c_min.abs())
            }
            _ => f64::INFINITY,
        };

        let n_rows = work_mip.n_rows().max(1);
        let n_cols = work_mip.n_cols();
        let nnz = work_mip.nnz();
        let avg_row_nnz = nnz / n_rows;
        let is_heavy_submip = n_cols > 1_000 || nnz > 15_000 || avg_row_nnz > 250;
        let is_extreme_dense_submip = nnz > 25_000 || avg_row_nnz > 400;

        // `solve_mip_bc` runs a quick root LP before constructing `BbEngine`'s timer, so split
        // the remaining wall-clock budget conservatively across root LP and B&B to prevent any
        // single sub-MIP call from overrunning its hard deadline.
        let lp_time_cap_s = (remaining_time_s * 0.45).max(1e-4);
        let bb_time_cap_s = (remaining_time_s * 0.80).max(1e-4);

        let mut bb_cfg = BbConfig::default();
        bb_cfg.threads = 1;
        bb_cfg.l3_cache_guard = false;
        bb_cfg.node_limit = Some(limits.node_limit.max(1));
        bb_cfg.time_limit = Some(Duration::from_secs_f64(bb_time_cap_s));
        bb_cfg.initial_cutoff = initial_cutoff;
        bb_cfg.tolerances = tol;
        bb_cfg.node_selection = NodeSelectionPolicy::PlungingBestBound {
            max_plunge_depth: self.config.plunge_depth.max(1),
        };
        bb_cfg.max_stored_solutions = 4;

        let mut node_cfg = BcNodeConfig::default();
        node_cfg.tolerances = tol;
        node_cfg.simplex.tol = limits.tol;
        node_cfg.simplex.max_iterations = if is_extreme_dense_submip {
            self.config.max_lp_iters_per_node.min(400).max(100)
        } else if is_heavy_submip {
            self.config.max_lp_iters_per_node.min(2_000).max(100)
        } else {
            self.config.max_lp_iters_per_node.max(100)
        };
        node_cfg.simplex.time_limit_s = Some(lp_time_cap_s);
        // Disable symmetry detection, adv cuts, and adv heuristics inside tight sub-MIPs
        // to maximize pure sub-MIP node throughput and stay strictly within wall-clock budgets.
        node_cfg.enable_orbital_fixing = false;
        node_cfg.enable_adv_cuts = false;
        node_cfg.enable_adv_heuristics = false;
        node_cfg.enable_propagation = true;
        node_cfg.enable_conflict_analysis = self.config.enable_conflict_analysis;
        node_cfg.enable_reduced_cost_fixing = self.config.enable_reduced_cost_fixing;
        // On tight sub-MIP time budgets (< 75 ms) OR heavy/dense uncompressed sub-MIPs (e.g.
        // >1k cols or >15k nnz), skip root/local cut separation so Node 0 never stalls past
        // the sub-MIP wall-clock deadline.
        let use_cuts =
            self.config.enable_local_cuts && remaining_time_s >= 0.075 && !is_heavy_submip;
        node_cfg.enable_local_cuts = use_cuts;
        node_cfg.local_cut_max_depth = if use_cuts {
            self.config.local_cut_max_depth
        } else {
            0
        };
        node_cfg.local_cut_node_cadence = 0;
        node_cfg.root_cut_max_rounds = if use_cuts {
            self.config.root_cut_max_rounds
        } else {
            0
        };
        node_cfg.local_cut_max_rounds = 1;
        node_cfg.root_cut_budget = self.config.root_cut_budget;
        node_cfg.local_cut_budget = self.config.local_cut_budget;
        node_cfg.max_global_cuts_in_lp = self.config.root_cut_budget.saturating_add(16);
        node_cfg.max_gmi_rows_per_round = 12;
        // On extreme dense wide sub-MIPs, Node 0 diving/FP/rounding can itself exceed 200ms
        // inside a single node evaluation; disable nested heuristics there.
        node_cfg.enable_node_heuristics =
            self.config.enable_node_heuristics && !is_extreme_dense_submip;
        node_cfg.heuristic_dense_depth = if is_heavy_submip { 1 } else { 6 };
        node_cfg.heuristic_node_cadence = if is_heavy_submip { 16 } else { 4 };
        node_cfg.max_node_reduction_loops = if is_heavy_submip { 1 } else { 3 };

        let eta = if is_extreme_dense_submip {
            1
        } else {
            self.config.sb_eta_rel.max(1)
        };
        node_cfg.branching.eta_rel_min = eta.min(node_cfg.branching.eta_rel_min);
        node_cfg.branching.eta_rel_max = eta.max(node_cfg.branching.eta_rel_min);
        node_cfg.branching.eta_rel_default = eta;
        node_cfg.branching.probe_iter_limit = if is_extreme_dense_submip {
            4
        } else if remaining_time_s < 0.075 || is_heavy_submip {
            self.config.sb_probe_iter_limit.min(8).max(4)
        } else {
            self.config.sb_probe_iter_limit.max(4)
        };
        node_cfg.branching.max_candidates = if is_extreme_dense_submip {
            1
        } else if remaining_time_s < 0.075 || is_heavy_submip {
            self.config.sb_max_candidates.min(4).max(2)
        } else {
            self.config.sb_max_candidates.max(2)
        };
        node_cfg.branching.lookahead = if is_heavy_submip {
            1
        } else {
            self.config.sb_lookahead.max(1)
        };

        (bb_cfg, node_cfg)
    }

    fn finish_without_primal(
        &mut self,
        status: MipStatus,
        sense: Sense,
        n_cols: usize,
        nodes: u64,
        lp_iters: u64,
        t0: Instant,
    ) -> Option<MipSolution> {
        let elapsed = t0.elapsed().as_secs_f64();
        self.last_nodes = Some(nodes);
        self.last_status = Some(status);
        self.last_solve_time_s = elapsed;
        self.stats.total_time_s += elapsed;

        match status {
            MipStatus::Infeasible => self.stats.infeasible_outcomes += 1,
            MipStatus::NodeLimit => self.stats.node_limit_outcomes += 1,
            MipStatus::TimeLimit => self.stats.time_limit_outcomes += 1,
            _ => {}
        }

        if n_cols == 0 {
            return None;
        }
        // Return a structured status carrier with empty primal so `nm-heur-lns` accurately
        // distinguishes `SubMipInfeasible`, `NodeLimit`, and `TimeLimit` (essential for
        // Local Branching adaptive radius updates) while recording exact `nodes_explored`.
        let (obj, dual_bound) = match sense {
            Sense::Min => (f64::INFINITY, f64::NEG_INFINITY),
            Sense::Max => (f64::NEG_INFINITY, f64::INFINITY),
        };
        Some(MipSolution {
            status,
            primal: Vec::new(),
            obj,
            dual_bound,
            gap: f64::INFINITY,
            nodes,
            solve_time_s: elapsed,
            lp_iters,
        })
    }
}

impl SubMipOracle for RealSubMipOracle {
    fn solve_sub_mip(
        &mut self,
        sub_mip: &MipProblem,
        limits: &SubMipLimits,
    ) -> Option<MipSolution> {
        let t0 = Instant::now();
        self.stats.calls += 1;
        self.last_nodes = Some(0);
        self.last_status = None;
        self.last_solve_time_s = 0.0;

        let n_cols = sub_mip.n_cols();
        let sense = sub_mip.lp.sense;

        if limits.node_limit == 0 {
            return self.finish_without_primal(MipStatus::NodeLimit, sense, n_cols, 0, 0, t0);
        }

        let initial_rem_s = self.effective_time_budget_s(limits);
        if initial_rem_s <= 1e-6 {
            return self.finish_without_primal(MipStatus::TimeLimit, sense, n_cols, 0, 0, t0);
        }

        // Handle degenerate 0-column sub-MIP defensively.
        if n_cols == 0 {
            if verify_mip_feasible(sub_mip, &[], &limits.tol) {
                let obj = sub_mip.lp.eval_obj(&[]);
                let elapsed = t0.elapsed().as_secs_f64();
                self.last_nodes = Some(0);
                self.last_status = Some(MipStatus::Optimal);
                self.last_solve_time_s = elapsed;
                self.stats.solutions_returned += 1;
                self.stats.total_time_s += elapsed;
                return Some(MipSolution {
                    status: MipStatus::Optimal,
                    primal: Vec::new(),
                    obj,
                    dual_bound: obj,
                    gap: 0.0,
                    nodes: 0,
                    solve_time_s: elapsed,
                    lp_iters: 0,
                });
            }
            return self.finish_without_primal(MipStatus::Infeasible, sense, 0, 0, 0, t0);
        }

        // Step 1: Fast 1-2 round algebraic presolve with immediate bail on Infeasible or Solved.
        let mut presolved_opt = None;
        if self.config.enable_presolve {
            let t_pre = Instant::now();
            let pcfg = self.build_presolve_config(limits);
            let pre_outcome = presolve(sub_mip, &pcfg);
            self.stats.total_presolve_time_s += t_pre.elapsed().as_secs_f64();

            if let Ok(pre_res) = pre_outcome {
                match pre_res.status {
                    PresolveStatus::Infeasible => {
                        self.stats.presolve_infeasible += 1;
                        return self.finish_without_primal(
                            MipStatus::Infeasible,
                            sense,
                            n_cols,
                            0,
                            0,
                            t0,
                        );
                    }
                    PresolveStatus::Solved => {
                        self.stats.presolve_solved += 1;
                        if let Ok(raw_x) = pre_res.undo.uncrush_primal(&[]) {
                            if let Some((clean_x, obj)) =
                                polish_and_verify(sub_mip, &raw_x, &limits.tol)
                            {
                                if verify_mip_feasible(sub_mip, &clean_x, &limits.tol) {
                                    let elapsed = t0.elapsed().as_secs_f64();
                                    self.last_nodes = Some(0);
                                    self.last_status = Some(MipStatus::Optimal);
                                    self.last_solve_time_s = elapsed;
                                    self.stats.solutions_returned += 1;
                                    self.stats.total_time_s += elapsed;
                                    return Some(MipSolution {
                                        status: MipStatus::Optimal,
                                        primal: clean_x,
                                        obj,
                                        dual_bound: obj,
                                        gap: 0.0,
                                        nodes: 0,
                                        solve_time_s: elapsed,
                                        lp_iters: 0,
                                    });
                                }
                            }
                        }
                        // If uncrush or verification unexpectedly failed, fall back to unpresolved.
                    }
                    PresolveStatus::Reduced => {
                        if pre_res.reduced.n_cols() > 0 {
                            presolved_opt = Some(pre_res);
                        } else if let Ok(raw_x) = pre_res.undo.uncrush_primal(&[]) {
                            if let Some((clean_x, obj)) =
                                polish_and_verify(sub_mip, &raw_x, &limits.tol)
                            {
                                if verify_mip_feasible(sub_mip, &clean_x, &limits.tol) {
                                    let elapsed = t0.elapsed().as_secs_f64();
                                    self.last_nodes = Some(0);
                                    self.last_status = Some(MipStatus::Optimal);
                                    self.last_solve_time_s = elapsed;
                                    self.stats.presolve_solved += 1;
                                    self.stats.solutions_returned += 1;
                                    self.stats.total_time_s += elapsed;
                                    return Some(MipSolution {
                                        status: MipStatus::Optimal,
                                        primal: clean_x,
                                        obj,
                                        dual_bound: obj,
                                        gap: 0.0,
                                        nodes: 0,
                                        solve_time_s: elapsed,
                                        lp_iters: 0,
                                    });
                                }
                            }
                        }
                    }
                    PresolveStatus::UnboundedOrInfeasible => {
                        // Fall back to direct sub-MIP solve for exact classification.
                    }
                }
            }
        }

        // Check remaining time budget after presolve.
        let after_pre_rem_s = (initial_rem_s - t0.elapsed().as_secs_f64()).max(0.0);
        if after_pre_rem_s <= 1e-6 {
            return self.finish_without_primal(MipStatus::TimeLimit, sense, n_cols, 0, 0, t0);
        }

        // Step 2: Single-threaded, node/time/cutoff-budgeted Branch-and-Cut solve.
        let work_mip: &MipProblem = match presolved_opt {
            Some(ref pre) => &pre.reduced,
            None => sub_mip,
        };

        let (bb_cfg, node_cfg) = self.build_bb_and_node_configs(work_mip, limits, after_pre_rem_s);

        let t_bb = Instant::now();
        let bc_res = match solve_mip_bc(work_mip, bb_cfg, node_cfg) {
            Ok(res) => res,
            Err(_) => {
                self.stats.total_bb_time_s += t_bb.elapsed().as_secs_f64();
                return self.finish_without_primal(MipStatus::NotSolved, sense, n_cols, 0, 0, t0);
            }
        };
        let bb_elapsed_s = t_bb.elapsed().as_secs_f64();

        self.stats.bb_calls += 1;
        self.stats.total_bb_time_s += bb_elapsed_s;
        let nodes = bc_res.stats.nodes_evaluated;
        let lp_iters = bc_res.stats.lp_iters;
        self.stats.total_nodes_explored = self.stats.total_nodes_explored.saturating_add(nodes);
        self.stats.total_lp_iters = self.stats.total_lp_iters.saturating_add(lp_iters);

        // Step 3: Uncrush via UndoStack (if presolved) and verify exact feasibility on sub_mip.
        if let Some(red_primal) = bc_res.primal {
            let uncrushed_opt = match presolved_opt {
                Some(ref pre) => pre.undo.uncrush_primal(&red_primal).ok(),
                None => Some(red_primal),
            };
            if let Some(raw_x) = uncrushed_opt {
                if let Some((clean_x, exact_obj)) = polish_and_verify(sub_mip, &raw_x, &limits.tol)
                {
                    if verify_mip_feasible(sub_mip, &clean_x, &limits.tol) {
                        let elapsed = t0.elapsed().as_secs_f64();
                        self.last_nodes = Some(nodes);
                        self.last_status = Some(bc_res.status);
                        self.last_solve_time_s = elapsed;
                        self.stats.solutions_returned += 1;
                        self.stats.total_time_s += elapsed;
                        return Some(MipSolution {
                            status: bc_res.status,
                            primal: clean_x,
                            obj: exact_obj,
                            dual_bound: bc_res.dual_bound,
                            gap: bc_res.gap,
                            nodes,
                            solve_time_s: elapsed,
                            lp_iters,
                        });
                    }
                }
            }
        }

        self.finish_without_primal(bc_res.status, sense, n_cols, nodes, lp_iters, t0)
    }

    #[inline]
    fn last_nodes_explored(&self) -> Option<u64> {
        self.last_nodes
    }
}
