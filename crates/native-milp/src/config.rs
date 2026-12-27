//! Evolutionary strategy profiles and unified configuration for `native-milp`.

use std::time::Duration;

use nm_bb_tree::{BbConfig, NodeSelectionPolicy};
use nm_core::Tolerances;
use nm_lns_bridge::{LnsControllerConfig, LnsKind};
use nm_node::BcNodeConfig;
use nm_restart::{HarvestConfig, HarvestPresolveMode, RestartPolicyConfig};
use nm_root::{RootConfig, RootLpMethod};

/// Named evolutionary solver strategy profiles selectable via `--profile`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SolverProfile {
    /// Balanced full pipeline (extended presolve + probing + symmetry + adaptive root LP +
    /// GMI/MIR/Cover/Clique/ZeroHalf/FlowCover/ImplBound/StrongCG cuts + adv/fast heuristics +
    /// LNS + restarts + L3-aware parallel B&C).
    Default,
    /// Deeper root cutting planes (up to 25 rounds), aggressive shallow local cuts (depth <= 5),
    /// and deeper strong branching (`eta_rel = 8`).
    CutsHeavy,
    /// Aggressive root/node diving, Feasibility Pump 2.0, and LNS budget for hard primal MIPs.
    HeurHeavy,
    /// Lighter root (faster probing/cuts) and maximum B&B node throughput with deep plunging.
    FastTree,
    /// Barrier + Crossover root LP followed by Dual Simplex warm cleanup and full B&C.
    BarrierRoot,
}

impl SolverProfile {
    /// Parses a profile name (case-insensitive, accepts `-` or `_`).
    pub fn from_str_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "default" | "balanced" => Some(Self::Default),
            "cuts-heavy" | "cuts" => Some(Self::CutsHeavy),
            "heur-heavy" | "heur" | "primal" => Some(Self::HeurHeavy),
            "fast-tree" | "fast" | "tree" => Some(Self::FastTree),
            "barrier-root" | "barrier" | "ipm" => Some(Self::BarrierRoot),
            _ => None,
        }
    }

    /// Returns the canonical CLI profile string.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::CutsHeavy => "cuts-heavy",
            Self::HeurHeavy => "heur-heavy",
            Self::FastTree => "fast-tree",
            Self::BarrierRoot => "barrier-root",
        }
    }
}

/// Complete configuration for [`crate::NativeMilpSolver`].
#[derive(Debug, Clone)]
pub struct SolverConfig {
    /// Selected high-level strategy profile.
    pub profile: SolverProfile,
    /// Worker thread count (`0` = automatic up to physical core cap).
    pub threads: usize,
    /// Optional wall-clock time limit in seconds.
    pub time_limit_s: Option<f64>,
    /// Optional Branch-and-Bound node evaluation limit.
    pub node_limit: Option<u64>,
    /// Relative MIP optimality gap tolerance (default `1e-4`).
    pub mip_rel_gap: f64,
    /// Absolute MIP optimality gap tolerance (default `1e-6`).
    pub mip_abs_gap: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Core numerical tolerances.
    pub tol: Tolerances,
    /// Root node engine configuration (`nm-root`).
    pub root: RootConfig,
    /// Per-worker Branch-and-Cut node evaluator configuration (`nm-node`).
    pub node: BcNodeConfig,
    /// Parallel Branch-and-Bound tree configuration (`nm-bb-tree`).
    pub bb: BbConfig,
    /// Enable post-root + periodic in-tree LNS (`nm-lns-bridge`).
    pub enable_lns: bool,
    /// LNS controller configuration (`nm-lns-bridge`).
    pub lns: LnsControllerConfig,
    /// Enable in-tree pilot-and-restart controller (`nm-restart`) and cascading root RCF restarts.
    pub enable_restarts: bool,
    /// Maximum cascading root RCF-triggered in-place restarts before B&B (default `8`).
    pub max_root_restarts: usize,
    /// Wall-clock time cap in seconds for cascading root RCF restarts (default `1.5`, also
    /// capped at `0.25 * time_limit_s` when a time limit is configured).
    pub root_restart_time_cap_s: f64,
    /// Restart policy configuration (`nm-restart`).
    pub restart_policy: RestartPolicyConfig,
    /// Global harvesting and re-presolve configuration (`nm-restart`).
    pub restart_harvest: HarvestConfig,
    /// Enable original-space continuous LP polish whenever uncrushed drift exceeds `1e-7`.
    pub enable_exact_polish: bool,
    /// Verbose human progress logging (ignored in `--json` mode on stdout).
    pub verbose: bool,
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self::from_profile(SolverProfile::Default)
    }
}

impl SolverConfig {
    /// Builds a tuned [`SolverConfig`] for the requested [`SolverProfile`].
    pub fn from_profile(profile: SolverProfile) -> Self {
        let mut tol = Tolerances::default();
        tol.mip_rel_gap = nm_core::MIP_REL_GAP_TOL;
        tol.mip_abs_gap = nm_core::MIP_ABS_GAP_TOL;

        let mut root = RootConfig::default();
        root.preprocess.use_extended_presolve = true;
        root.cut_loop.enable_adv_cuts = true;
        root.heuristics.enable_adv_heuristics = true;

        let mut node = BcNodeConfig::default();
        // Root cuts already ran in `nm-root`; keep node root-depth rounds modest to avoid duplicate work.
        node.root_cut_max_rounds = 2;
        node.root_cut_budget = 60;
        node.local_cut_max_depth = 3;
        node.local_cut_budget = 12;
        node.enable_orbital_fixing = true;

        let mut bb = BbConfig::default();
        bb.tolerances = tol;
        bb.node_selection = NodeSelectionPolicy::PlungingBestBound {
            max_plunge_depth: 16,
        };

        let mut lns = LnsControllerConfig::default();
        lns.post_root.enabled = true;
        lns.post_root.max_rounds = 2;
        lns.post_root.time_budget_s = 0.12;
        lns.post_root.node_limit_per_round = 120;
        lns.in_tree.enabled = true;
        lns.in_tree.node_cadence = 200;
        lns.in_tree.max_time_fraction = 0.05;

        let mut restart_policy = RestartPolicyConfig::default();
        restart_policy.enabled = true;
        restart_policy.max_restarts = 2;
        restart_policy.pilot_nodes = 250;

        let mut restart_harvest = HarvestConfig::default();
        restart_harvest.presolve_mode = HarvestPresolveMode::Extended;

        let mut cfg = Self {
            profile,
            threads: 0,
            time_limit_s: None,
            node_limit: None,
            mip_rel_gap: nm_core::MIP_REL_GAP_TOL,
            mip_abs_gap: nm_core::MIP_ABS_GAP_TOL,
            seed: 2026_1226,
            tol,
            root,
            node,
            bb,
            enable_lns: true,
            lns,
            enable_restarts: true,
            max_root_restarts: 8,
            root_restart_time_cap_s: 1.5,
            restart_policy,
            restart_harvest,
            enable_exact_polish: true,
            verbose: false,
        };

        match profile {
            SolverProfile::Default => {}
            SolverProfile::CutsHeavy => {
                cfg.root.cut_loop.enable_adv_cuts = true;
                cfg.root.cut_loop.max_rounds = 25;
                cfg.root.cut_loop.max_cuts_per_round = 120;
                cfg.root.cut_loop.max_total_cuts = 2_000;
                cfg.root.cut_loop.max_stall_rounds = 3;
                cfg.root.cut_loop.max_cut_loop_time_s = Some(0.60);
                cfg.node.local_cut_max_depth = 5;
                cfg.node.local_cut_max_rounds = 2;
                cfg.node.local_cut_budget = 20;
                cfg.node.adv_cut_max_depth = 5;
                cfg.node.adv_cut_budget = 14;
                cfg.node.root_cut_max_rounds = 4;
                cfg.node.branching.eta_rel_default = 8;
                cfg.node.branching.eta_rel_max = 10;
                cfg.node.branching.eta_rel_min = 6;
                cfg.node.branching.max_candidates = 60;
                cfg.node.branching.probe_iter_limit = 96;
            }
            SolverProfile::HeurHeavy => {
                cfg.root.heuristics.enable_adv_heuristics = true;
                cfg.root.heuristics.diving_iter_budget = 8_000;
                cfg.root.heuristics.diving_time_budget_s = 0.80;
                cfg.root.heuristics.fp_iter_budget = 8_000;
                cfg.root.heuristics.fp_time_budget_s = 0.80;
                cfg.root.heuristics.adv_iter_budget = 5_000;
                cfg.root.heuristics.adv_time_budget_s = 0.50;
                cfg.root.heuristics.run_post_cuts = true;
                cfg.node.heuristic_dense_depth = 8;
                cfg.node.heuristic_node_cadence = 2;
                cfg.enable_lns = true;
                cfg.lns.post_root.enabled = true;
                cfg.lns.post_root.max_rounds = 4;
                cfg.lns.post_root.time_budget_s = 0.50;
                cfg.lns.post_root.node_limit_per_round = 250;
                cfg.lns.post_root.allowed_kinds = vec![
                    LnsKind::Rins,
                    LnsKind::Dins,
                    LnsKind::LocalBranching,
                    LnsKind::Mutation,
                ];
                cfg.lns.in_tree.enabled = true;
                cfg.lns.in_tree.node_cadence = 100;
                cfg.lns.in_tree.max_time_fraction = 0.12;
                cfg.lns.in_tree.max_step_time_s = 0.35;
            }
            SolverProfile::FastTree => {
                cfg.root.preprocess.use_extended_presolve = false;
                cfg.root.preprocess.probing.max_candidates = 120;
                cfg.root.preprocess.probing.max_total_prop_steps = 80_000;
                cfg.root.cut_loop.enable_adv_cuts = false;
                cfg.root.cut_loop.max_rounds = 5;
                cfg.root.cut_loop.max_cuts_per_round = 50;
                cfg.root.cut_loop.max_total_cuts = 400;
                cfg.root.cut_loop.max_cut_loop_time_s = Some(0.10);
                cfg.root.heuristics.enable_feas_pump = false;
                cfg.root.heuristics.enable_adv_heuristics = false;
                cfg.root.heuristics.diving_iter_budget = 1_000;
                cfg.root.heuristics.diving_time_budget_s = 0.10;
                cfg.root.heuristics.run_post_cuts = false;
                cfg.node.local_cut_max_depth = 2;
                cfg.node.local_cut_budget = 8;
                cfg.node.adv_cut_max_depth = 0;
                cfg.node.root_cut_max_rounds = 1;
                cfg.node.branching.eta_rel_default = 3;
                cfg.node.branching.eta_rel_min = 2;
                cfg.node.branching.eta_rel_max = 5;
                cfg.node.branching.max_candidates = 24;
                cfg.node.branching.probe_iter_limit = 40;
                cfg.bb.node_selection = NodeSelectionPolicy::PlungingBestBound {
                    max_plunge_depth: 24,
                };
                cfg.enable_lns = false;
                cfg.lns.post_root.enabled = false;
                cfg.lns.in_tree.enabled = false;
                cfg.restart_harvest.presolve_mode = HarvestPresolveMode::Algebraic;
            }
            SolverProfile::BarrierRoot => {
                cfg.root.lp.method = RootLpMethod::BarrierCrossover;
            }
        }

        cfg
    }

    /// Synchronizes top-level fields (`threads`, `time_limit_s`, `node_limit`, `mip_rel_gap`,
    /// `mip_abs_gap`, `seed`, `tol`) down into nested `root`, `node`, `bb`, `lns`, and
    /// `restart_*` configurations.
    pub fn sync_subconfigs(&mut self) {
        self.tol.mip_rel_gap = self.mip_rel_gap.max(0.0);
        self.tol.mip_abs_gap = self.mip_abs_gap.max(0.0);

        self.root.tol = self.tol;
        self.root.mip_rel_gap_tol = self.tol.mip_rel_gap;
        self.root.mip_abs_gap_tol = self.tol.mip_abs_gap;
        self.root.time_limit_s = self.time_limit_s;

        self.node.tolerances = self.tol;
        self.node.simplex.tol = self.tol;

        self.bb.threads = self.threads;
        self.bb.tolerances = self.tol;
        self.bb.node_limit = self.node_limit;
        self.bb.time_limit = self.time_limit_s.and_then(|s| {
            if s.is_finite() && s >= 0.0 {
                Some(Duration::from_secs_f64(s))
            } else {
                None
            }
        });

        self.lns.tolerances = self.tol;
        self.lns.runner.seed = self.seed;
        self.lns.post_root.stop_gap_tol = self.tol.mip_rel_gap.max(1e-6);
        self.lns.in_tree.min_gap_to_run = self.tol.mip_rel_gap.max(1e-6);
        if !self.enable_lns {
            self.lns.post_root.enabled = false;
            self.lns.in_tree.enabled = false;
        }

        self.restart_policy.enabled = self.enable_restarts && self.node_limit.is_none();
        // Disable mid-tree B&B restarts once gap < 2% to avoid throwing away nearly-closed trees.
        self.restart_policy.near_solved_gap_tol = (self.tol.mip_rel_gap * 10.0).max(0.02);
        self.restart_harvest.tol = self.tol;
    }
}
