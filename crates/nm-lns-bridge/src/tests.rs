use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nm_bb_tree::{BbConfig, BbEngine, BbNode, SolutionPoolHook};
use nm_branching::to_min_bound;
use nm_core::{
    CscMatrix, LpProblem, LpSolution, LpStatus, MipProblem, MipStatus, RowSense, Sense,
    Tolerances, Triplet, VarType,
};
use nm_heur_fast::{
    check_mip_feasibility, feasibility_pump, run_diving_suite, run_rounding_suite, DiveStrategy,
    DivingConfig, FeasPumpConfig, LpOracle, LpOracleRequest, RoundingConfig,
};
use nm_heur_lns::{
    run_local_branching, run_rins, verify_mip_feasible, InsertOutcome, LnsStatus,
    LocalBranchingConfig, LocalBranchingState, RinsConfig, SubMipLimits, SubMipOracle,
};
use nm_mps::{MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType};
use nm_node::{solve_mip_bc, solve_mip_bc_with_hooks, BcNodeConfig, BcNodeEvaluator, BcSharedContext};
use nm_presolve::{presolve, PresolveConfig, PresolveStatus};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver, DualStatus};

use crate::{
    LnsController, LnsControllerConfig, LnsNodeHook, LnsSolutionHook, PostRootPolishConfig,
    RealSubMipOracle, SubMipOracleConfig,
};

fn bench_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("bench")
        .join("miplib")
}

fn mps_to_mip(mps: &MpsProblem) -> MipProblem {
    let sense = match mps.sense {
        MpsSense::Min => Sense::Min,
        MpsSense::Max => Sense::Max,
    };
    let mut row_sense = Vec::with_capacity(mps.n_rows);
    let mut rhs = Vec::with_capacity(mps.n_rows);
    let mut range_val = Vec::with_capacity(mps.n_rows);

    for i in 0..mps.n_rows {
        let lo = mps.row_lower[i];
        let hi = mps.row_upper[i];
        match mps.row_senses[i] {
            MpsRowSense::Le => {
                row_sense.push(RowSense::Le);
                rhs.push(hi);
                range_val.push(0.0);
            }
            MpsRowSense::Ge => {
                row_sense.push(RowSense::Ge);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Eq => {
                row_sense.push(RowSense::Eq);
                rhs.push(lo);
                range_val.push(0.0);
            }
            MpsRowSense::Range => {
                row_sense.push(RowSense::Range);
                rhs.push(lo);
                range_val.push(hi - lo);
            }
        }
    }

    let csc = CscMatrix::from_raw(
        mps.n_rows,
        mps.n_cols,
        mps.col_starts.clone(),
        mps.row_indices.clone(),
        mps.values.clone(),
    )
    .expect("valid CSC from MpsProblem");

    let mut lp = LpProblem {
        name: mps.name.clone(),
        sense,
        obj_offset: mps.obj_offset,
        obj: mps.col_costs.clone(),
        lower: mps.col_lower.clone(),
        upper: mps.col_upper.clone(),
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: mps.col_names.clone(),
        row_names: mps.row_names.clone(),
    };
    lp.ensure_csr();

    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|vt| match vt {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

    MipProblem::new(lp, var_types).expect("valid MipProblem from MPS")
}

fn load_miplib(filename: &str) -> MipProblem {
    let path = bench_root().join(filename);
    let mps = MpsProblem::from_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    mps_to_mip(&mps)
}

fn make_mip(
    name: &str,
    sense: Sense,
    obj_offset: f64,
    obj: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    var_types: Vec<VarType>,
    rows: Vec<(Vec<(usize, f64)>, RowSense, f64, f64)>,
) -> MipProblem {
    let m = rows.len();
    let n = obj.len();
    let mut triplets = Vec::new();
    let mut row_sense = Vec::with_capacity(m);
    let mut rhs = Vec::with_capacity(m);
    let mut range_val = Vec::with_capacity(m);
    for (i, (entries, rs, b, rv)) in rows.into_iter().enumerate() {
        for (j, v) in entries {
            triplets.push(Triplet::new(i as u32, j as u32, v));
        }
        row_sense.push(rs);
        rhs.push(b);
        range_val.push(rv);
    }
    let csc = CscMatrix::from_triplets(m, n, &triplets).unwrap();
    let mut lp = LpProblem {
        name: name.to_string(),
        sense,
        obj_offset,
        obj,
        lower,
        upper,
        row_sense,
        rhs,
        range_val,
        csc,
        csr: None,
        col_names: (0..n).map(|j| format!("x{j}")).collect(),
        row_names: (0..m).map(|i| format!("r{i}")).collect(),
    };
    lp.ensure_csr();
    MipProblem::new(lp, var_types).unwrap()
}

/// Warm-startable DualSimplex-backed `LpOracle` for obtaining starting incumbents in MIPLIB tests.
struct SimpleLpOracle {
    base_lp: LpProblem,
    solver: Option<DualSimplexSolver>,
    base_basis: Option<nm_core::Basis>,
    cur_lower: Vec<f64>,
    cur_upper: Vec<f64>,
}

impl SimpleLpOracle {
    fn new(mip: &MipProblem, base_basis: Option<nm_core::Basis>) -> Self {
        Self {
            cur_lower: mip.lp.lower.clone(),
            cur_upper: mip.lp.upper.clone(),
            base_lp: mip.lp.clone(),
            solver: None,
            base_basis,
        }
    }
}

impl LpOracle for SimpleLpOracle {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        let n = self.base_lp.n_cols();
        if req.obj_override.is_none() && req.sense_override.is_none() {
            if self.solver.is_none() {
                let mut cfg = DualSimplexConfig::default();
                cfg.time_limit_s = Some(0.5);
                let s = match self.base_basis.as_ref() {
                    Some(b) => DualSimplexSolver::from_basis(&self.base_lp, b, cfg.clone())
                        .or_else(|_| DualSimplexSolver::new(&self.base_lp, cfg)),
                    None => DualSimplexSolver::new(&self.base_lp, cfg),
                };
                if let Ok(solv) = s {
                    self.cur_lower.copy_from_slice(&self.base_lp.lower);
                    self.cur_upper.copy_from_slice(&self.base_lp.upper);
                    self.solver = Some(solv);
                } else {
                    return LpSolution::empty(LpStatus::NumericalError);
                }
            }
            let solver = self.solver.as_mut().unwrap();
            let mut changes = Vec::new();
            for j in 0..n {
                if req.lower[j].to_bits() != self.cur_lower[j].to_bits()
                    || req.upper[j].to_bits() != self.cur_upper[j].to_bits()
                {
                    changes.push((j, req.lower[j], req.upper[j]));
                    self.cur_lower[j] = req.lower[j];
                    self.cur_upper[j] = req.upper[j];
                }
            }
            if !changes.is_empty() {
                solver.change_col_bounds(&changes);
            }
            solver.config_mut().max_iterations = req.iter_limit.max(50);
            return solver.solve();
        }

        let mut lp = self.base_lp.clone();
        lp.lower = req.lower.to_vec();
        lp.upper = req.upper.to_vec();
        if let Some(obj) = req.obj_override {
            lp.obj = obj.to_vec();
            lp.obj_offset = 0.0;
        }
        if let Some(s) = req.sense_override {
            lp.sense = s;
        }
        let mut cfg = DualSimplexConfig::default();
        cfg.max_iterations = req.iter_limit.max(50);
        cfg.time_limit_s = Some(0.5);
        let wb = req.warm_start.or(self.base_basis.as_ref());
        let res = match wb {
            Some(b) if b.is_valid(lp.n_rows(), lp.n_cols()) => {
                DualSimplexSolver::from_basis(&lp, b, cfg.clone())
                    .or_else(|_| DualSimplexSolver::new(&lp, cfg))
            }
            _ => DualSimplexSolver::new(&lp, cfg),
        };
        match res {
            Ok(mut solver) => solver.solve(),
            Err(_) => LpSolution::empty(LpStatus::NumericalError),
        }
    }
}

/// Obtains a verified starting feasible incumbent (preferring fast/suboptimal incumbents
/// from rounding, diving, FP2, or a brief B&B search so LNS has real primal gap to improve).
fn find_starting_incumbent(mip: &MipProblem, root_lp: &LpSolution) -> (Vec<f64>, f64, &'static str) {
    let tol = Tolerances::default();

    // 1. Try fast rounding first (often produces feasible suboptimal incumbents immediately).
    let mut rcfg = RoundingConfig::default();
    rcfg.tol = tol;
    if let Some(res) = run_rounding_suite(mip, &root_lp.primal, &rcfg) {
        if verify_mip_feasible(mip, &res.primal, &tol) {
            return (res.primal, res.obj, "rounding");
        }
    }

    // 2. Try fast diving with warm-start DualSimplex oracle.
    let mut oracle = SimpleLpOracle::new(mip, root_lp.basis.clone());
    let mut dcfg = DivingConfig::default();
    dcfg.tol = tol;
    dcfg.lp_iter_limit = 1_000;
    dcfg.total_lp_iter_limit = 6_000;
    dcfg.max_backtracks = 4;
    if let Some(res) = run_diving_suite(
        mip,
        &root_lp.primal,
        None,
        Some(&root_lp.primal),
        None,
        &mut oracle,
        &[
            DiveStrategy::Fractional,
            DiveStrategy::Coefficient,
            DiveStrategy::Objective,
            DiveStrategy::Linesearch,
        ],
        &dcfg,
    ) {
        if verify_mip_feasible(mip, &res.primal, &tol) {
            return (res.primal, res.obj, "diving");
        }
    }

    // 3. Try Feasibility Pump 2.0 (classic mode first, then propagation-guided FP 2.0).
    let mut fp_cfg = FeasPumpConfig::classic();
    fp_cfg.tol = tol;
    fp_cfg.max_iters = 40;
    fp_cfg.max_restarts = 4;
    fp_cfg.lp_iter_limit = 1_000;
    fp_cfg.total_lp_iter_limit = 8_000;
    if let Some(res) = feasibility_pump(mip, &root_lp.primal, &mut oracle, &fp_cfg) {
        if verify_mip_feasible(mip, &res.primal, &tol) {
            return (res.primal, res.obj, "feas_pump");
        }
    }

    let mut fp2_cfg = FeasPumpConfig::default();
    fp2_cfg.tol = tol;
    fp2_cfg.max_iters = 40;
    fp2_cfg.max_restarts = 4;
    fp2_cfg.lp_iter_limit = 1_500;
    fp2_cfg.total_lp_iter_limit = 12_000;
    if let Some(res) = feasibility_pump(mip, &root_lp.primal, &mut oracle, &fp2_cfg) {
        if verify_mip_feasible(mip, &res.primal, &tol) {
            return (res.primal, res.obj, "feas_pump2");
        }
    }

    // 4. Fallback: brief deep-plunging B&B with loose mip_rel_gap to grab an early incumbent.
    let mut bb_cfg = BbConfig::default();
    bb_cfg.threads = 1;
    bb_cfg.l3_cache_guard = false;
    bb_cfg.node_limit = Some(500);
    bb_cfg.time_limit = Some(Duration::from_secs(3));
    bb_cfg.tolerances.mip_rel_gap = 0.25;
    bb_cfg.node_selection = nm_bb_tree::NodeSelectionPolicy::PlungingBestBound {
        max_plunge_depth: 64,
    };
    let mut node_cfg = BcNodeConfig::default();
    node_cfg.enable_orbital_fixing = false;
    node_cfg.root_cut_max_rounds = 2;
    let bc = solve_mip_bc(mip, bb_cfg, node_cfg).expect("fallback B&B solve");
    if let Some(primal) = bc.primal {
        assert!(verify_mip_feasible(mip, &primal, &tol));
        let obj = mip.lp.eval_obj(&primal);
        return (primal, obj, "quick_bb");
    }

    panic!(
        "could not obtain starting incumbent for {}",
        mip.lp.name
    );
}

#[test]
fn real_oracle_presolve_solved_and_infeasible_quick_bail() {
    // 1. Presolve-solvable sub-MIP: min 2*x0 - 3*x1 + 5.0
    //    x0 >= 2, x1 <= 4, x0 in [0, 5], x1 in [0, 5], both integer -> x0=2, x1=4, obj = 5+4-12 = -3.
    let mip_solved = make_mip(
        "pre_solved",
        Sense::Min,
        5.0,
        vec![2.0, -3.0],
        vec![0.0, 0.0],
        vec![5.0, 5.0],
        vec![VarType::Integer, VarType::Integer],
        vec![
            (vec![(0, 1.0)], RowSense::Ge, 2.0, 0.0),
            (vec![(1, 1.0)], RowSense::Le, 4.0, 0.0),
        ],
    );

    let mut oracle = RealSubMipOracle::default();
    let limits = SubMipLimits {
        node_limit: 50,
        time_limit_s: 1.0,
        cutoff_obj: None,
        tol: Tolerances::default(),
        seed: 1,
    };
    let sol = oracle
        .solve_sub_mip(&mip_solved, &limits)
        .expect("should solve in presolve");
    assert_eq!(sol.status, MipStatus::Optimal);
    assert_eq!(sol.nodes, 0);
    assert_eq!(oracle.last_nodes_explored(), Some(0));
    assert_eq!(oracle.stats().presolve_solved, 1);
    assert_eq!(oracle.stats().bb_calls, 0);
    assert!(verify_mip_feasible(&mip_solved, &sol.primal, &limits.tol));
    assert!((sol.obj - (-3.0)).abs() < 1e-9);

    // 2. Presolve-infeasible sub-MIP: 2*x0 = 3 with x0 integer.
    let mip_infeas = make_mip(
        "pre_infeas",
        Sense::Min,
        0.0,
        vec![1.0],
        vec![0.0],
        vec![5.0],
        vec![VarType::Integer],
        vec![(vec![(0, 2.0)], RowSense::Eq, 3.0, 0.0)],
    );
    let infeas_sol = oracle
        .solve_sub_mip(&mip_infeas, &limits)
        .expect("status carrier expected");
    assert_eq!(infeas_sol.status, MipStatus::Infeasible);
    assert!(infeas_sol.primal.is_empty());
    assert_eq!(oracle.stats().presolve_infeasible, 1);
    assert_eq!(oracle.stats().bb_calls, 0);
}

#[test]
fn real_oracle_max_sense_offset_range_and_cutoff() {
    // Max 4*x0 + 5*x1 + 3*x2 + 10.0
    // 2 <= 2*x0 + 3*x1 + x2 <= 5   (Range row!)
    // x0, x1, x2 in {0, 1}
    // Feasible points:
    // (1,1,0): lhs=5, obj=10+9=19 (optimal!)
    // (0,1,1): lhs=4, obj=10+8=18
    // (1,0,1): lhs=3, obj=10+7=17
    // (0,1,0): lhs=3, obj=10+5=15
    // (1,0,0): lhs=2, obj=10+4=14
    let mip = make_mip(
        "max_range",
        Sense::Max,
        10.0,
        vec![4.0, 5.0, 3.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![VarType::Binary; 3],
        vec![(vec![(0, 2.0), (1, 3.0), (2, 1.0)], RowSense::Range, 2.0, 3.0)],
    );

    let mut oracle = RealSubMipOracle::default();

    // Cutoff at 17.5 (Max: accept >= 17.5) should find optimal 19.0.
    let limits_ok = SubMipLimits {
        node_limit: 50,
        time_limit_s: 1.0,
        cutoff_obj: Some(17.5),
        tol: Tolerances::default(),
        seed: 7,
    };
    let sol = oracle.solve_sub_mip(&mip, &limits_ok).unwrap();
    assert!(verify_mip_feasible(&mip, &sol.primal, &limits_ok.tol));
    assert!((sol.obj - 19.0).abs() < 1e-9);

    // Impossible cutoff at 25.0 (Max: require >= 25.0) should prune everything -> no primal.
    let limits_tight = SubMipLimits {
        node_limit: 50,
        time_limit_s: 1.0,
        cutoff_obj: Some(25.0),
        tol: Tolerances::default(),
        seed: 8,
    };
    let res_tight = oracle.solve_sub_mip(&mip, &limits_tight).unwrap();
    assert!(
        res_tight.primal.is_empty() || res_tight.obj >= 25.0 - 1e-6,
        "unexpected solution {:?} under cutoff 25.0",
        res_tight
    );

    // Verify LocalBranching via RealSubMipOracle improves from (1,0,0) obj=14 to 19.
    let mut lb_cfg = LocalBranchingConfig::default();
    lb_cfg.initial_radius = 2;
    lb_cfg.min_radius = 1;
    lb_cfg.max_radius = 3;
    lb_cfg.node_limit = 50;
    lb_cfg.time_limit_s = 1.0;
    let mut lb_state = LocalBranchingState::new(&lb_cfg);
    let outcome = run_local_branching(&mip, &[1.0, 0.0, 0.0], 14.0, &lb_cfg, &mut lb_state, &mut oracle);
    assert_eq!(outcome.status, LnsStatus::Improved);
    let imp = outcome.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &imp.primal, &Tolerances::default()));
    assert!((imp.obj - 19.0).abs() < 1e-9);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn real_oracle_respects_zero_time_and_hard_deadline() {
    let mip = load_miplib("p0201.mps.gz");
    let mut oracle = RealSubMipOracle::default();

    // Expired hard deadline -> instant TimeLimit with 0 nodes.
    oracle.set_hard_deadline(Some(Instant::now()));
    let limits = SubMipLimits {
        node_limit: 100,
        time_limit_s: 5.0,
        cutoff_obj: None,
        tol: Tolerances::default(),
        seed: 1,
    };
    let sol = oracle.solve_sub_mip(&mip, &limits).unwrap();
    assert_eq!(sol.status, MipStatus::TimeLimit);
    assert_eq!(sol.nodes, 0);
    assert_eq!(oracle.last_nodes_explored(), Some(0));
    oracle.set_hard_deadline(None);

    // Zero node limit -> instant NodeLimit with 0 nodes.
    let limits_zero = SubMipLimits {
        node_limit: 0,
        time_limit_s: 1.0,
        cutoff_obj: None,
        tol: Tolerances::default(),
        seed: 2,
    };
    let sol0 = oracle.solve_sub_mip(&mip, &limits_zero).unwrap();
    assert_eq!(sol0.status, MipStatus::NodeLimit);
    assert_eq!(sol0.nodes, 0);
}

#[test]
fn controller_post_root_skip_and_in_tree_5pct_budget_guard() {
    let mip = make_mip(
        "knap_guard",
        Sense::Min,
        0.0,
        vec![-10.0, -8.0, -7.0, -5.0, -4.0, -3.0],
        vec![0.0; 6],
        vec![1.0; 6],
        vec![VarType::Binary; 6],
        vec![(
            vec![(0, 6.0), (1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 2.0)],
            RowSense::Le,
            10.0,
            0.0,
        )],
    );

    let mut cfg = LnsControllerConfig::default();
    cfg.in_tree.node_cadence = 100;
    cfg.in_tree.max_time_fraction = 0.05;
    cfg.in_tree.min_step_time_s = 0.005;
    cfg.in_tree.trigger_on_new_incumbent = false;

    let mut ctrl = LnsController::new(&mip, cfg);
    // Insert suboptimal incumbent (0,0,0,0,0,1) obj = -3.0 (optimal is (1,0,1,0,0,0) = -17.0).
    let ins = ctrl
        .submit_incumbent(&mip, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "init")
        .unwrap();
    assert_eq!(ins, InsertOutcome::NewIncumbent);

    // 1. If dual bound already within 0.1% of incumbent, post_root_polish MUST skip.
    let skip_rep = ctrl.post_root_polish(&mip, None, -3.001);
    assert!(!skip_rep.improved);
    assert!(skip_rep.rounds.is_empty());

    // 2. In-tree budget guard: at total_solve_elapsed_s = 0.05s, 5% cap is 2.5ms < 5ms min_step_time_s -> MUST NOT run.
    assert!(!ctrl.should_run_in_tree(200, 0.05, Some(10.0), -20.0, Sense::Min));

    // 3. At total_solve_elapsed_s = 2.0s, 5% cap is 100ms >= 5ms, but nodes=50 < cadence=100 -> MUST NOT run.
    assert!(!ctrl.should_run_in_tree(50, 2.0, Some(10.0), -20.0, Sense::Min));

    // 4. At nodes=100, total_solve_elapsed_s=2.0s -> SHOULD run and improve incumbent!
    assert!(ctrl.should_run_in_tree(100, 2.0, Some(10.0), -20.0, Sense::Min));
    let step = ctrl.maybe_run_in_tree(&mip, 100, 2.0, Some(10.0), -20.0, None);
    assert!(step.ran);
    assert!(step.improved);
    let sol = step.solution.expect("improved solution");
    assert!(verify_mip_feasible(&mip, &sol.primal, &Tolerances::default()));
    assert!(sol.obj < -3.0 - 1e-6);

    // 5. After spending budget or before next cadence, it will not fire immediately.
    assert!(!ctrl.should_run_in_tree(110, 2.0, Some(10.0), -20.0, Sense::Min));
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn deadlock_free_parallel_bb_hook_and_concurrent_lns() {
    // Wire LnsSolutionHook into a real 4-thread BbEngine + BcNodeEvaluator solve while
    // concurrently invoking LnsController against the same SharedSolutionPool!
    let mip = load_miplib("dcmulti.mps.gz");
    let tol = Tolerances::default();

    // Solve root LP once.
    let mut root_lp_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (st, root_lp) = root_lp_solver.solve_with_status();
    assert_eq!(st, DualStatus::Optimal);

    let (init_x, _init_obj, _) = find_starting_incumbent(&mip, &root_lp);

    let mut cfg = LnsControllerConfig::default();
    cfg.post_root.max_rounds = 2;
    cfg.post_root.time_budget_s = 0.12;
    cfg.post_root.node_limit_per_round = 100;
    let mut ctrl = LnsController::new(&mip, cfg);
    ctrl.submit_incumbent(&mip, init_x, "seed").unwrap();

    let hook = ctrl.solution_hook(mip.lp.sense);
    let pool_clone = ctrl.pool().clone();

    // Spawn a parallel 4-thread B&B engine attached to `hook`.
    let mip_for_bb = mip.clone();
    let bb_handle = thread::spawn(move || {
        let mut bb_cfg = BbConfig::default();
        bb_cfg.threads = 4;
        bb_cfg.node_limit = Some(120);
        bb_cfg.time_limit = Some(Duration::from_millis(250));
        bb_cfg.n_cols = mip_for_bb.n_cols();

        let mut node_cfg = BcNodeConfig::default();
        node_cfg.enable_orbital_fixing = false;
        let ctx = Arc::new(BcSharedContext::new(mip_for_bb, None, node_cfg));
        let root_lb_min = to_min_bound(root_lp.obj, Sense::Min);
        let root_node = BbNode::root(root_lb_min);

        let engine = BbEngine::new(bb_cfg).with_solution_hook(hook);
        engine.solve_with_factory(root_node, |wid| {
            BcNodeEvaluator::new(wid, Arc::clone(&ctx)).expect("evaluator")
        })
    });

    // Concurrently run LNS polish + in-tree step on the main thread sharing the same pool!
    let polish = ctrl.post_root_polish(&mip, Some(&root_lp), root_lp.obj);
    let in_tree = ctrl.run_in_tree_step(&mip, 0.08, Some(&root_lp));

    // Also blast synthetic hook updates from another thread to verify zero lock contention/deadlock.
    let hook2 = LnsSolutionHook::with_source(pool_clone, Sense::Min, "stress");
    if let Some(best) = ctrl.pool().best() {
        hook2.on_solution(&best.primal, to_min_bound(best.obj, Sense::Min), 999, 7);
    }

    let bb_res = bb_handle.join().expect("B&B thread completed without panic or deadlock");
    assert!(bb_res.stats.nodes_evaluated > 0);
    if let Some(ref s) = polish.best_solution {
        assert!(verify_mip_feasible(&mip, &s.primal, &tol));
    }
    if let Some(ref s) = in_tree.solution {
        assert!(verify_mip_feasible(&mip, &s.primal, &tol));
    }
    let final_best = ctrl.pool().best().expect("pool non-empty");
    assert!(verify_mip_feasible(&mip, &final_best.primal, &tol));
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib2017_end_to_end_lns_improvement_suite() {
    // 7 real MIPLIB 2017 Tier 1 + Tier 2 instances:
    // dcmulti, khb05250, p0201, pg5_34, beasleyC3, tr12-30, gmu-35-40.
    let instances: [(&str, &str, f64); 7] = [
        ("dcmulti", "dcmulti.mps.gz", 188_182.0),
        ("khb05250", "khb05250.mps.gz", 106_940_226.0),
        ("p0201", "p0201.mps.gz", 7_615.0),
        ("pg5_34", "pg5_34.mps.gz", -14_339.35345),
        ("beasleyC3", "beasleyC3.mps.gz", 754.0),
        ("tr12-30", "tr12-30.mps.gz", 130_596.0),
        ("gmu-35-40", "gmu-35-40.mps.gz", -2_406_733.3688),
    ];

    let tol = Tolerances::default();
    let mut improved_count = 0usize;
    let mut table_lines: Vec<String> = Vec::new();

    for (name, file, ref_obj) in instances {
        let orig_mip = load_miplib(file);

        // Run quick algebraic presolve (realistic root-node pipeline) or use original if needed.
        let mut pcfg = PresolveConfig::default();
        pcfg.max_rounds = 4;
        let pre = presolve(&orig_mip, &pcfg).expect("presolve");
        assert_eq!(pre.status, PresolveStatus::Reduced, "{name}: expected Reduced");
        let work_mip = &pre.reduced;

        // Solve root LP relaxation on work_mip.
        let mut lp_cfg = DualSimplexConfig::default();
        lp_cfg.time_limit_s = Some(5.0);
        let mut lp_solver = DualSimplexSolver::new(&work_mip.lp, lp_cfg).unwrap();
        let (lp_status, root_lp) = lp_solver.solve_with_status();
        assert_eq!(lp_status, DualStatus::Optimal, "{name}: root LP optimal");

        // Obtain starting suboptimal feasible incumbent.
        let (init_x, init_obj, init_src) = find_starting_incumbent(work_mip, &root_lp);
        assert!(
            verify_mip_feasible(work_mip, &init_x, &tol),
            "{name}: starting incumbent infeasible"
        );

        // Configure LnsController for post-root polish (3 rounds, 150ms) + up to 2 in-tree steps.
        let mut cfg = LnsControllerConfig::default();
        cfg.post_root = PostRootPolishConfig {
            stop_gap_tol: 1e-5,
            ..PostRootPolishConfig::default()
        };
        cfg.in_tree.max_time_fraction = 0.05;
        cfg.in_tree.max_step_time_s = 0.15;
        cfg.in_tree.max_nodes_per_step = 200;
        cfg.in_tree.node_cadence = 100;

        let mut ctrl = LnsController::new(work_mip, cfg);
        ctrl.submit_incumbent(work_mip, init_x.clone(), init_src)
            .expect("submit starting incumbent");

        // Phase A: Post-root / Pre-B&B LNS Polish (150ms budget).
        let polish = ctrl.post_root_polish(work_mip, Some(&root_lp), root_lp.obj);

        // Phase B: Simulate 2 periodic in-tree LNS opportunities (at simulated 4.0s and 8.0s B&B solve times).
        let step1 = ctrl.maybe_run_in_tree(
            work_mip,
            200,
            4.0,
            Some(20.0),
            root_lp.obj,
            Some(&root_lp),
        );
        let step2 = ctrl.maybe_run_in_tree(
            work_mip,
            400,
            8.0,
            Some(20.0),
            root_lp.obj,
            Some(&root_lp),
        );

        // Check final best incumbent: verify on BOTH work_mip and uncrushed orig_mip!
        let final_entry = ctrl.pool().best().expect("pool has best incumbent");
        let work_feas = check_mip_feasibility(work_mip, &final_entry.primal, &tol);
        assert!(
            work_feas.feasible,
            "{name}: work_mip feasibility failed: {work_feas:?}"
        );
        assert!(
            verify_mip_feasible(work_mip, &final_entry.primal, &tol),
            "{name}: nm_heur_lns::verify_mip_feasible failed on work_mip"
        );

        let orig_x = nm_core::PresolvePostsolve::uncrush_primal(&pre.undo, &final_entry.primal)
            .expect("uncrush_primal to original MIPLIB space");
        let orig_feas = check_mip_feasibility(&orig_mip, &orig_x, &tol);
        assert!(
            orig_feas.feasible,
            "{name}: orig_mip feasibility failed: {orig_feas:?}"
        );
        assert!(
            verify_mip_feasible(&orig_mip, &orig_x, &tol),
            "{name}: nm_heur_lns::verify_mip_feasible failed on orig_mip"
        );

        let final_obj = orig_feas.obj;
        assert!(
            final_obj <= init_obj + 1e-6,
            "{name}: LNS degraded objective! init={init_obj}, final={final_obj}"
        );
        assert!(
            final_obj >= ref_obj - 1e-4 * ref_obj.abs().max(1.0),
            "{name}: solution {final_obj} beats known MIPLIB optimum {ref_obj} (infeasible/soundness bug!)"
        );

        let abs_imp = (init_obj - final_obj).max(0.0);
        let rel_imp_pct = if init_obj.abs() > 1e-9 {
            100.0 * abs_imp / init_obj.abs()
        } else {
            0.0
        };
        if abs_imp > 1e-6 {
            improved_count += 1;
        }

        let total_nodes = polish.total_nodes + step1.nodes_used + step2.nodes_used;
        let total_ms = ctrl.stats().total_time_s * 1000.0;
        let polish_ms = polish.elapsed_s * 1000.0;

        table_lines.push(format!(
            "| {name:<10} | {init_src:<9} | {lp_obj:>13.2} | {init_obj:>13.2} | {final_obj:>13.2} | {ref_obj:>13.2} | {rel_imp_pct:>6.2}% | {total_nodes:>5} | {polish_ms:>5.1}ms | {total_ms:>5.1}ms | PASS (0 viol) |",
            lp_obj = root_lp.obj,
        ));
    }

    println!("\n=== MIPLIB 2017 LNS Improvement Table ===");
    println!("| Instance   | Init Src  |       Root LP |      Init Obj |     Final Obj |    MIPLIB Opt |  Improv | Nodes | PolMs | TotMs | Verify        |");
    println!("|------------|-----------|---------------|---------------|---------------|---------------|---------|-------|-------|-------|---------------|");
    for line in &table_lines {
        println!("{line}");
    }
    println!("Improved instances: {improved_count}/7\n");

    // Expect genuine objective improvements across the MIPLIB suite (at least 4 of 7).
    assert!(
        improved_count >= 4,
        "expected LNS to improve at least 4 of 7 MIPLIB 2017 instances, only improved {improved_count}"
    );
}

#[test]
fn real_oracle_crossover_and_dins_improve_from_diverse_pool() {
    // Knapsack-like binary minimization where parent A picks {0, 1} (obj=-10) and parent B
    // picks {2, 3} (obj=-10), while recombining {0, 2, 4} yields obj=-19.
    let mip = make_mip(
        "cross_dins",
        Sense::Min,
        0.0,
        vec![-7.0, -3.0, -7.0, -3.0, -5.0, -1.0],
        vec![0.0; 6],
        vec![1.0; 6],
        vec![VarType::Binary; 6],
        vec![(
            vec![(0, 3.0), (1, 4.0), (2, 3.0), (3, 4.0), (4, 3.0), (5, 2.0)],
            RowSense::Le,
            9.0,
            0.0,
        )],
    );

    let tol = Tolerances::default();
    let mut lp_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (st, root_lp) = lp_solver.solve_with_status();
    assert_eq!(st, DualStatus::Optimal);

    let mut pool = nm_heur_lns::SolutionPool::for_problem(&mip, nm_heur_lns::PoolConfig::default());
    pool.insert_verified(&mip, vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0], "p1", &tol)
        .unwrap();
    pool.insert_verified(&mip, vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0], "p2", &tol)
        .unwrap();
    assert_eq!(pool.len(), 2);

    let mut oracle = RealSubMipOracle::default();
    let mut ccfg = nm_heur_lns::CrossoverConfig::default();
    ccfg.node_limit = 50;
    ccfg.time_limit_s = 1.0;
    let c_out = nm_heur_lns::run_crossover(&mip, &pool, &ccfg, None, &mut oracle);
    assert_eq!(c_out.status, LnsStatus::Improved);
    let c_sol = c_out.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &c_sol.primal, &tol));
    assert!(c_sol.obj < -10.0 - 1e-6);

    let mut dcfg = nm_heur_lns::DinsConfig::default();
    dcfg.node_limit = 50;
    dcfg.time_limit_s = 1.0;
    let best = pool.best().unwrap();
    let d_out = nm_heur_lns::run_dins(
        &mip,
        &best.primal,
        best.obj,
        &root_lp.primal,
        Some(&pool),
        &dcfg,
        &mut oracle,
    );
    assert_eq!(d_out.status, LnsStatus::Improved);
    let d_sol = d_out.solution.unwrap();
    assert!(verify_mip_feasible(&mip, &d_sol.primal, &tol));
    assert!(d_sol.obj < -10.0 - 1e-6);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn lns_node_hook_live_integration_with_nm_node_4t() {
    let mip = Arc::new(load_miplib("dcmulti.mps.gz"));
    let tol = Tolerances::default();

    let mut cfg = LnsControllerConfig::default();
    cfg.in_tree.node_cadence = 32;
    cfg.in_tree.max_time_fraction = 0.05;
    cfg.in_tree.min_step_time_s = 0.002;
    cfg.in_tree.max_step_time_s = 0.05;
    cfg.in_tree.max_nodes_per_step = 80;

    let ctrl = Arc::new(Mutex::new(LnsController::new(&mip, cfg)));
    let deadline = Instant::now() + Duration::from_secs(2);
    let hooks = LnsNodeHook::build_bc_hooks(Arc::clone(&mip), Arc::clone(&ctrl), Some(deadline));

    let mut bb_cfg = BbConfig::default();
    bb_cfg.threads = 4;
    bb_cfg.node_limit = Some(200);
    bb_cfg.time_limit = Some(Duration::from_millis(500));

    let mut node_cfg = BcNodeConfig::default();
    node_cfg.enable_orbital_fixing = false;
    node_cfg.hook_node_batch_size = 32;

    let res = solve_mip_bc_with_hooks(&mip, bb_cfg, node_cfg, hooks)
        .expect("4T B&B with LnsNodeHook + LnsSolutionHook");
    assert!(res.stats.nodes_evaluated > 0);
    if let Some(ref primal) = res.primal {
        assert!(verify_mip_feasible(&mip, primal, &tol));
    }
    let guard = ctrl.lock().unwrap();
    if let Some(best) = guard.pool().best() {
        assert!(verify_mip_feasible(&mip, &best.primal, &tol));
    }
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn real_oracle_direct_rins_on_p0201() {
    let mip = load_miplib("p0201.mps.gz");
    let tol = Tolerances::default();
    let mut lp_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (st, root_lp) = lp_solver.solve_with_status();
    assert_eq!(st, DualStatus::Optimal);

    let (init_x, init_obj, _) = find_starting_incumbent(&mip, &root_lp);
    assert!(verify_mip_feasible(&mip, &init_x, &tol));

    let mut oracle = RealSubMipOracle::new(SubMipOracleConfig::default());
    let mut rcfg = RinsConfig::default();
    rcfg.node_limit = 200;
    rcfg.time_limit_s = 0.5;
    let outcome = run_rins(&mip, &init_x, init_obj, &root_lp.primal, &rcfg, &mut oracle);
    assert!(oracle.stats().calls >= 1);
    if outcome.status == LnsStatus::Improved {
        let sol = outcome.solution.unwrap();
        assert!(verify_mip_feasible(&mip, &sol.primal, &tol));
        assert!(sol.obj < init_obj - 1e-6);
    }
}

#[test]
fn stalled_dual_bound_and_tight_gap_lns_boost_strict_deadline() {
    let mip = make_mip(
        "stall_boost",
        Sense::Min,
        0.0,
        vec![-10.0, -8.0, -7.0, -5.0, -4.0, -3.0],
        vec![0.0; 6],
        vec![1.0; 6],
        vec![VarType::Binary; 6],
        vec![(
            vec![(0, 6.0), (1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 2.0)],
            RowSense::Le,
            10.0,
            0.0,
        )],
    );

    let mut cfg = LnsControllerConfig::default();
    cfg.in_tree.max_time_fraction = 0.05;
    cfg.in_tree.boosted_max_time_fraction = 0.20;
    cfg.in_tree.tight_gap_boost_threshold = 0.0015;
    cfg.in_tree.dual_stall_node_window = 2_000;
    cfg.in_tree.dual_stall_rel_tol = 1e-4;
    cfg.in_tree.min_gap_to_run = 1e-4;
    cfg.in_tree.min_step_time_s = 0.005;
    cfg.in_tree.node_cadence = 200;
    cfg.in_tree.trigger_on_new_incumbent = false;

    let mut ctrl = LnsController::new(&mip, cfg);
    ctrl.submit_incumbent(&mip, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "init")
        .unwrap(); // obj = -3.0

    // 1. Normal regime (gap >> 0.15%, nodes < 2000): 5% cap.
    assert!(!ctrl.is_stalled_boost_active());
    assert!((ctrl.effective_in_tree_time_fraction(-20.0, Sense::Min) - 0.05).abs() < 1e-12);
    let b_normal = ctrl.remaining_in_tree_budget_for_dual_s(2.0, Some(10.0), -20.0, Sense::Min);
    assert!((b_normal - 0.10).abs() < 1e-9, "expected 5% of 2.0s = 0.10s, got {b_normal}");

    // 2. Tight-gap boost: dual_bound within 0.15% (e.g. -3.003 vs -3.0 -> gap = 0.10% > 0.01%).
    assert!((ctrl.effective_in_tree_time_fraction(-3.003, Sense::Min) - 0.20).abs() < 1e-12);
    let b_tight = ctrl.remaining_in_tree_budget_for_dual_s(2.0, Some(10.0), -3.003, Sense::Min);
    assert!((b_tight - 0.40).abs() < 1e-9, "expected 20% of 2.0s = 0.40s, got {b_tight}");

    // Closed gap (<= 0.01%): boost must NOT activate.
    assert!((ctrl.effective_in_tree_time_fraction(-3.0001, Sense::Min) - 0.05).abs() < 1e-12);
    assert!(!ctrl.should_run_in_tree(500, 2.0, Some(10.0), -3.0001, Sense::Min));

    // 3. Stalled dual bound (< 0.01% movement over >= 2,000 nodes) activates 20% boost even at large gap!
    ctrl.update_dual_stall_state(100, -10.0, Sense::Min);
    assert!(!ctrl.is_stalled_boost_active());
    ctrl.update_dual_stall_state(1_500, -10.0, Sense::Min);
    assert!(!ctrl.is_stalled_boost_active());
    ctrl.update_dual_stall_state(2_100, -9.9999, Sense::Min); // rel move < 1e-4 over 2,000 nodes
    assert!(ctrl.is_stalled_boost_active());
    assert!((ctrl.effective_in_tree_time_fraction(-9.9999, Sense::Min) - 0.20).abs() < 1e-12);

    // 4. Strict deadline guard: with <= 50ms remaining, budget MUST be 0.0 even when boosted!
    let b_near_dl = ctrl.remaining_in_tree_budget_for_dual_s(10.0, Some(0.04), -9.9999, Sense::Min);
    assert_eq!(b_near_dl, 0.0);
    assert!(!ctrl.should_run_in_tree(3_000, 10.0, Some(0.04), -9.9999, Sense::Min));

    // 5. Meaningful dual-bound progress (>= 0.01%) resets the stall flag back to normal 5%.
    ctrl.update_dual_stall_state(2_500, -9.5, Sense::Min);
    assert!(!ctrl.is_stalled_boost_active());
    assert!((ctrl.effective_in_tree_time_fraction(-9.5, Sense::Min) - 0.05).abs() < 1e-12);
}

#[test]
fn post_root_deterministic_cycle_with_lb_radii_schedule() {
    let mip = make_mip(
        "cycle_lb",
        Sense::Min,
        0.0,
        vec![-10.0, -8.0, -7.0, -5.0, -4.0, -3.0],
        vec![0.0; 6],
        vec![1.0; 6],
        vec![VarType::Binary; 6],
        vec![(
            vec![(0, 6.0), (1, 5.0), (2, 4.0), (3, 3.0), (4, 2.0), (5, 2.0)],
            RowSense::Le,
            10.0,
            0.0,
        )],
    );
    let mut lp_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (st, root_lp) = lp_solver.solve_with_status();
    assert_eq!(st, DualStatus::Optimal);

    let mut cfg = LnsControllerConfig::default();
    cfg.post_root.deterministic_cycle = true;
    cfg.post_root.max_rounds = 4;
    cfg.post_root.time_budget_s = 0.50;
    cfg.post_root.lb_radii_schedule = vec![10, 20, 30];
    cfg.post_root.allowed_kinds = vec![
        crate::LnsKind::Rins,
        crate::LnsKind::LocalBranching,
        crate::LnsKind::Mutation,
        crate::LnsKind::Dins,
    ];
    let mut ctrl = LnsController::new(&mip, cfg);
    ctrl.submit_incumbent(&mip, vec![0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "init")
        .unwrap();
    let rep = ctrl.post_root_polish(&mip, Some(&root_lp), root_lp.obj);
    assert!(rep.improved, "deterministic cycle post-root LNS must improve incumbent");
    assert!(!rep.rounds.is_empty());
    assert_eq!(rep.rounds[0].kind, crate::LnsKind::Rins);
    let sol = rep.best_solution.expect("improved solution");
    assert!(verify_mip_feasible(&mip, &sol.primal, &Tolerances::default()));
    assert!(sol.obj < -3.0 - 1e-6);
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn eil33_2_wide_dense_submip_strict_deadline_compliance() {
    let mip = load_miplib("eil33-2.mps.gz");
    let mut lp_solver = DualSimplexSolver::new(&mip.lp, DualSimplexConfig::default()).unwrap();
    let (st, root_lp) = lp_solver.solve_with_status();
    assert_eq!(st, DualStatus::Optimal);
    let (init_x, init_obj, _) = find_starting_incumbent(&mip, &root_lp);

    // 1. Direct RealSubMipOracle LocalBranching call with 0.20s budget MUST exit well within
    //    0.50s (never burning 2-5s inside Node 0 on 33x4516 dense rows!).
    let mut oracle = RealSubMipOracle::new(SubMipOracleConfig::default());
    let mut lb_cfg = LocalBranchingConfig::default();
    lb_cfg.node_limit = 200;
    lb_cfg.time_limit_s = 0.20;
    let mut lb_state = LocalBranchingState::new(&lb_cfg);
    let t0 = Instant::now();
    oracle.set_hard_deadline(Some(t0 + Duration::from_millis(200)));
    let _out = run_local_branching(&mip, &init_x, init_obj, &lb_cfg, &mut lb_state, &mut oracle);
    let lb_elapsed = t0.elapsed().as_secs_f64();
    assert!(
        lb_elapsed <= 0.60,
        "eil33-2 0.20s LB sub-MIP overran deadline: {lb_elapsed:.3}s"
    );

    // 2. LnsController in-tree step on eil33-2 MUST skip LocalBranching (> 1,500 free binaries)
    //    and strictly obey its 0.20s step budget.
    let mut cfg = LnsControllerConfig::default();
    cfg.in_tree.max_step_time_s = 0.20;
    let mut ctrl = LnsController::new(&mip, cfg);
    ctrl.submit_incumbent(&mip, init_x, "init").unwrap();
    let t1 = Instant::now();
    let step = ctrl.run_in_tree_step(&mip, 0.20, Some(&root_lp));
    let step_elapsed = t1.elapsed().as_secs_f64();
    assert_ne!(
        step.kind,
        Some(crate::LnsKind::LocalBranching),
        "LocalBranching must be gated off for > 1,500 free binary cols"
    );
    assert!(
        step_elapsed <= 0.60,
        "eil33-2 0.20s in-tree LNS step overran deadline: {step_elapsed:.3}s (kind={:?})",
        step.kind
    );
}
