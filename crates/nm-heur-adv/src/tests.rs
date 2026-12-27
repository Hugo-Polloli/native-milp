use std::path::PathBuf;
use std::time::Instant;

use nm_core::{
    CscMatrix, LpProblem, LpSolution, LpStatus, MipProblem, RowSense, Sense, Tolerances, Triplet,
    VarType, Xoshiro256PlusPlus,
};
use nm_heur_fast::{
    check_mip_feasibility, is_better_obj, verify_mip_feasible, LpOracle, LpOracleRequest,
};
use nm_mps::{
    MpsProblem, ObjSense as MpsSense, RowSense as MpsRowSense, VarType as MpsVarType,
};
use nm_probing::{CliqueConfig, CliqueTable, ImplicationGraph};
use nm_simplex_dual::{DualSimplexConfig, DualSimplexSolver};

use crate::{
    clique_diving, clique_rounding, polish_continuous, polish_fixed_integers, run_adv_heuristics,
    run_clique_heuristics, run_local_search, run_undercover, select_undercover_set,
    AdvHeuristicsConfig, CliqueRoundConfig, CliqueRoundMode, LocalSearchConfig, PolishConfig,
    UndercoverConfig,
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

    let var_types: Vec<VarType> = mps
        .var_types
        .iter()
        .map(|&t| match t {
            MpsVarType::Continuous => VarType::Continuous,
            MpsVarType::Integer => VarType::Integer,
            MpsVarType::Binary => VarType::Binary,
        })
        .collect();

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
    MipProblem::new(lp, var_types).expect("valid MipProblem from MpsProblem")
}

fn load_mip(rel_path: &str) -> MipProblem {
    let path = bench_root().join(rel_path);
    let mps = MpsProblem::from_file(&path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
    mps_to_mip(&mps)
}

/// Fast warm-starting `LpOracle` backed by `nm_simplex_dual::DualSimplexSolver`.
struct DualSimplexOracle {
    base_lp: LpProblem,
    solver: Option<DualSimplexSolver>,
    cur_lower: Vec<f64>,
    cur_upper: Vec<f64>,
}

impl DualSimplexOracle {
    fn new(mip: &MipProblem) -> Self {
        let base_lp = mip.lp.clone();
        let cur_lower = base_lp.lower.clone();
        let cur_upper = base_lp.upper.clone();
        let mut cfg = DualSimplexConfig::default();
        cfg.max_iterations = 50_000;
        let solver = DualSimplexSolver::new(&base_lp, cfg).ok();
        Self {
            base_lp,
            solver,
            cur_lower,
            cur_upper,
        }
    }

    fn solve_root_lp(&mut self) -> LpSolution {
        let lo = self.base_lp.lower.clone();
        let hi = self.base_lp.upper.clone();
        let req = LpOracleRequest {
            lower: &lo,
            upper: &hi,
            obj_override: None,
            sense_override: None,
            iter_limit: 50_000,
            warm_start: None,
        };
        self.solve_lp(&req)
    }
}

impl LpOracle for DualSimplexOracle {
    fn solve_lp(&mut self, req: &LpOracleRequest<'_>) -> LpSolution {
        let n = self.base_lp.n_cols();
        if req.lower.len() != n || req.upper.len() != n {
            return LpSolution::empty(LpStatus::NumericalError);
        }

        // Fast incremental path when objective & sense match the base problem.
        if req.obj_override.is_none() && req.sense_override.is_none() {
            if let Some(ref mut solver) = self.solver {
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
                solver.config_mut().max_iterations = req.iter_limit.max(1);
                let sol = solver.solve();
                if sol.status != LpStatus::NumericalError {
                    return sol;
                }
                // On numerical hiccup, rebuild a clean solver once.
                let mut cfg = DualSimplexConfig::default();
                cfg.max_iterations = req.iter_limit.max(1);
                let mut lp_fresh = self.base_lp.clone();
                lp_fresh.lower = req.lower.to_vec();
                lp_fresh.upper = req.upper.to_vec();
                if let Ok(mut fresh) = DualSimplexSolver::new(&lp_fresh, cfg) {
                    let s2 = fresh.solve();
                    return s2;
                }
                return sol;
            }
        }

        // General path with obj/sense override.
        let mut lp = self.base_lp.clone();
        lp.lower = req.lower.to_vec();
        lp.upper = req.upper.to_vec();
        if let Some(obj) = req.obj_override {
            lp.obj = obj.to_vec();
        }
        if let Some(sense) = req.sense_override {
            lp.sense = sense;
        }
        let mut cfg = DualSimplexConfig::default();
        cfg.max_iterations = req.iter_limit.max(1);
        match DualSimplexSolver::new(&lp, cfg) {
            Ok(mut s) => {
                if let Some(b) = req.warm_start {
                    let _ = s.set_basis(b);
                }
                s.solve()
            }
            Err(_) => LpSolution::empty(LpStatus::NumericalError),
        }
    }
}

fn assert_strictly_feasible(mip: &MipProblem, x: &[f64], ctx: &str) {
    let tol = Tolerances::default();
    let rep = check_mip_feasibility(mip, x, &tol);
    assert!(
        rep.feasible,
        "{ctx}: infeasible solution! bound_viol={:.3e} (col={:?}), row_viol={:.3e} (row={:?}), int_viol={:.3e} (col={:?})",
        rep.max_bound_viol,
        rep.worst_bound_col,
        rep.max_row_viol,
        rep.worst_row,
        rep.max_int_viol,
        rep.worst_int_col
    );
    assert!(verify_mip_feasible(mip, x, &tol));
}

#[test]
fn clique_rounding_solves_set_partitioning_where_naive_rounding_fails() {
    // Air05-like set partitioning problem:
    // 6 flight legs (rows 0..6), 12 crew pairings (cols 0..12), all `sum x_j == 1`.
    // LP relaxation puts 0.33..0.4 on overlapping triples so naive rounding rounds EVERYTHING to 0!
    // Exact optimal partition: cols 0, 1, 2 cover {0,1}, {2,3}, {4,5} at cost 10+10+10 = 30.
    // Decoy fractional pairings cover 3 legs each at slightly lower LP cost (13.5 each -> LP=27.0):
    //   col 3: {0, 2, 4} cost 13.5
    //   col 4: {1, 3, 5} cost 13.5 -- wait, {3, 4} would be integral! Let's make an odd-cycle fractional LP:
    //   col 3: {0, 1, 2} cost 14
    //   col 4: {2, 3, 4} cost 14
    //   col 5: {4, 5, 0} cost 14
    //   col 6: {1, 3, 5} cost 14
    // Plus 1-leg expensive backups cols 7..12 (cost 8 each) and 2-leg exact pairings cols 0..3 (cost 10 each).
    // Notice LP relaxation can put 0.5 on {3, 4, 5, 6} -> sum in each row = 1.0, LP obj = 28.0 (all 0.5!).
    // Naive rounding rounds all 0.5 -> either all 0 (0 == 1 infeas) or all 1 (2 == 1 infeas)!
    let pairings: Vec<(Vec<u32>, f64)> = vec![
        (vec![0, 1], 10.0),    // col 0
        (vec![2, 3], 10.0),    // col 1
        (vec![4, 5], 10.0),    // col 2
        (vec![0, 1, 2], 14.0), // col 3
        (vec![2, 3, 4], 14.0), // col 4
        (vec![4, 5, 0], 14.0), // col 5
        (vec![1, 3, 5], 14.0), // col 6
        (vec![0], 8.0),        // col 7
        (vec![1], 8.0),        // col 8
        (vec![2], 8.0),        // col 9
        (vec![3], 8.0),        // col 10
        (vec![4], 8.0),        // col 11
        (vec![5], 8.0),        // col 12
    ];
    let n_rows = 6;
    let n_cols = pairings.len();
    let mut triplets = Vec::new();
    let mut obj = Vec::with_capacity(n_cols);
    for (j, (rows, cost)) in pairings.iter().enumerate() {
        obj.push(*cost);
        for &r in rows {
            triplets.push(Triplet::new(r, j as u32, 1.0));
        }
    }
    let mut lp = LpProblem {
        name: "air05_like_sp".into(),
        sense: Sense::Min,
        obj_offset: 5.0, // Non-zero obj_offset test!
        obj,
        lower: vec![0.0; n_cols],
        upper: vec![1.0; n_cols],
        row_sense: vec![RowSense::Eq; n_rows],
        rhs: vec![1.0; n_rows],
        range_val: vec![0.0; n_rows],
        csc: CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(lp, vec![VarType::Binary; n_cols]).unwrap();

    let mut oracle = DualSimplexOracle::new(&mip);
    let root = oracle.solve_root_lp();
    assert_eq!(root.status, LpStatus::Optimal);
    // Verify LP relaxation is fractional!
    assert!(root.primal.iter().any(|&v| (v - v.round()).abs() > 0.1));

    let tol = Tolerances::default();
    let mut ig = ImplicationGraph::from_mip(&mip, &tol);
    let (ct, cstats) = CliqueTable::extract_from_mip(&mip, &mut ig, &CliqueConfig::default());
    assert!(cstats.cliques_extracted >= 6);

    let cfg = CliqueRoundConfig::default();
    let res = run_clique_heuristics(&mip, &root.primal, Some(&ct), Some(&ig), &mut oracle, &cfg)
        .expect("clique heuristics must find feasible set-partitioning solution");
    assert_strictly_feasible(&mip, &res.primal, "air05_like_sp");
    assert!(
        res.obj <= 35.0 + 1e-6, // Optimal = 30 + offset 5 = 35
        "expected near-optimal <= 35.0 (or feasible partition), got {}",
        res.obj
    );
}

#[test]
fn polish_continuous_boosts_fixed_charge_network_objective() {
    // Fixed-charge network with 3 arcs (binary y0, y1, y2; continuous flow f0, f1, f2):
    // Demand: f0 + f1 + f2 == 10
    // Capacity: f_k - 10 * y_k <= 0  for k = 0..3
    // Fixed costs: y0=100, y1=100, y2=100
    // Flow costs:  f0=1,   f1=10,  f2=20
    // Suppose a rounded incumbent opens y0=1, y1=1, y2=0 with poor flows f0=2, f1=8, f2=0 (obj=282).
    // Continuous polish fixes y=(1,1,0) and optimizes flows to f=(10,0,0) -> obj=210!
    // Then 1-opt flip-and-polish closes y1 (1->0) and optimizes to y=(1,0,0), f=(10,0,0) -> obj=110 (exact optimal)!
    let triplets = vec![
        Triplet::new(0, 3, 1.0),
        Triplet::new(0, 4, 1.0),
        Triplet::new(0, 5, 1.0),
        Triplet::new(1, 3, 1.0),
        Triplet::new(1, 0, -10.0),
        Triplet::new(2, 4, 1.0),
        Triplet::new(2, 1, -10.0),
        Triplet::new(3, 5, 1.0),
        Triplet::new(3, 2, -10.0),
    ];
    let mut lp = LpProblem {
        name: "fixed_charge_net".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![100.0, 100.0, 100.0, 1.0, 10.0, 20.0],
        lower: vec![0.0; 6],
        upper: vec![1.0, 1.0, 1.0, 10.0, 10.0, 10.0],
        row_sense: vec![RowSense::Eq, RowSense::Le, RowSense::Le, RowSense::Le],
        rhs: vec![10.0, 0.0, 0.0, 0.0],
        range_val: vec![0.0; 4],
        csc: CscMatrix::from_triplets(4, 6, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();

    let mut oracle = DualSimplexOracle::new(&mip);
    let poor_cand = vec![1.0, 1.0, 0.0, 2.0, 8.0, 0.0];
    assert_strictly_feasible(&mip, &poor_cand, "poor_cand");

    // 1. Continuous polish drops obj 282 -> 210!
    let polished = polish_continuous(&mip, &poor_cand, &mut oracle, &PolishConfig::default())
        .expect("polish should succeed");
    assert_strictly_feasible(&mip, &polished.primal, "polished");
    assert!((polished.obj - 210.0).abs() < 1e-6, "got {}", polished.obj);

    // 2. Local search 1-opt flip-and-polish drops obj 210 -> 110 (exact optimal)!
    let root = oracle.solve_root_lp();
    let improved = run_local_search(
        &mip,
        &polished.primal,
        Some(&root.primal),
        Some(&root.reduced_costs),
        None,
        None,
        &mut oracle,
        &LocalSearchConfig::default(),
    )
    .expect("local search should close y1 and reach optimal 110");
    assert_strictly_feasible(&mip, &improved.primal, "local_search_fc");
    assert!((improved.obj - 110.0).abs() < 1e-6, "got {}", improved.obj);

    // 3. Also test polish on an INFEASIBLE rounded vector whose integer part is feasible
    //    once continuous flows are recomputed!
    let rounded_infeas = vec![0.9, 0.0, 0.1, 0.0, 0.0, 0.0];
    assert!(!verify_mip_feasible(&mip, &rounded_infeas, &Tolerances::default()));
    let repaired = polish_continuous(&mip, &rounded_infeas, &mut oracle, &PolishConfig::default())
        .expect("polish should repair continuous flows to optimal 110");
    assert_strictly_feasible(&mip, &repaired.primal, "repaired");
    assert!((repaired.obj - 110.0).abs() < 1e-6, "got {}", repaired.obj);
}

#[test]
fn local_search_2opt_clique_swap_improves_assignment() {
    // Assignment / SOS1 problem with Sense::Max and obj_offset:
    // x0 + x1 + x2 == 1,  x3 + x4 + x5 == 1,  x0 + x3 <= 1, x1 + x4 <= 1, x2 + x5 <= 1
    // Maximize 10*x0 + 2*x1 + 1*x2 + 1*x3 + 8*x4 + 2*x5 + 50.0
    // Start at feasible incumbent x = [0, 0, 1, 0, 1, 0] -> obj = 1 + 8 + 50 = 59.
    // A 2-opt swap in row 0 (x2: 1->0, x0: 0->1) reaches exact optimal [1, 0, 0, 0, 1, 0] -> obj = 68!
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(0, 2, 1.0),
        Triplet::new(1, 3, 1.0),
        Triplet::new(1, 4, 1.0),
        Triplet::new(1, 5, 1.0),
        Triplet::new(2, 0, 1.0),
        Triplet::new(2, 3, 1.0),
        Triplet::new(3, 1, 1.0),
        Triplet::new(3, 4, 1.0),
        Triplet::new(4, 2, 1.0),
        Triplet::new(4, 5, 1.0),
    ];
    let mut lp = LpProblem {
        name: "max_assign_2opt".into(),
        sense: Sense::Max,
        obj_offset: 50.0,
        obj: vec![10.0, 2.0, 1.0, 1.0, 8.0, 2.0],
        lower: vec![0.0; 6],
        upper: vec![1.0; 6],
        row_sense: vec![
            RowSense::Eq,
            RowSense::Eq,
            RowSense::Le,
            RowSense::Le,
            RowSense::Le,
        ],
        rhs: vec![1.0; 5],
        range_val: vec![0.0; 5],
        csc: CscMatrix::from_triplets(5, 6, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(lp, vec![VarType::Binary; 6]).unwrap();

    let mut oracle = DualSimplexOracle::new(&mip);
    let init = vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    assert_strictly_feasible(&mip, &init, "init_max_assign");
    let res = run_local_search(
        &mip,
        &init,
        None,
        None,
        None,
        None,
        &mut oracle,
        &LocalSearchConfig::default(),
    )
    .expect("2-opt clique swap must improve Max assignment");
    assert_strictly_feasible(&mip, &res.primal, "after_2opt_max");
    assert!((res.obj - 68.0).abs() < 1e-6, "expected 68.0, got {}", res.obj);
}

#[test]
fn undercover_minimal_cover_and_root_fixing_finds_feasible() {
    // Star-coupled MILP: hub binary x0 appears in 4 rows with leaf binaries x1..x4
    // plus continuous slacks y0..y3.
    // Fixing hub x0 decouples ALL 4 rows immediately (cover size == 1!).
    let triplets = vec![
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 2.0),
        Triplet::new(0, 5, 1.0),
        Triplet::new(1, 0, 2.0),
        Triplet::new(1, 2, 2.0),
        Triplet::new(1, 6, 1.0),
        Triplet::new(2, 0, 2.0),
        Triplet::new(2, 3, 2.0),
        Triplet::new(2, 7, 1.0),
        Triplet::new(3, 0, 2.0),
        Triplet::new(3, 4, 2.0),
        Triplet::new(3, 8, 1.0),
    ];
    let mut lp = LpProblem {
        name: "star_undercover".into(),
        sense: Sense::Min,
        obj_offset: -7.5,
        obj: vec![3.0, 2.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0],
        lower: vec![0.0; 9],
        upper: vec![1.0, 1.0, 1.0, 1.0, 1.0, 10.0, 10.0, 10.0, 10.0],
        row_sense: vec![RowSense::Ge; 4],
        rhs: vec![3.0; 4],
        range_val: vec![0.0; 4],
        csc: CscMatrix::from_triplets(4, 9, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Binary,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
            VarType::Continuous,
        ],
    )
    .unwrap();

    let x_frac = vec![0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0];
    let cover = select_undercover_set(
        &mip,
        mip.lp.csr().unwrap(),
        &x_frac,
        &mip.lp.lower,
        &mip.lp.upper,
        0.5,
        &Tolerances::default(),
    );
    // Hub variable x0 alone decouples all 4 rows!
    assert_eq!(cover, vec![0], "expected minimal cover [0], got {cover:?}");

    let mut oracle = DualSimplexOracle::new(&mip);
    let root = oracle.solve_root_lp();
    assert_eq!(root.status, LpStatus::Optimal);
    let res = run_undercover(&mip, &root.primal, None, None, &mut oracle, &UndercoverConfig::default())
        .expect("undercover must find feasible solution");
    assert_strictly_feasible(&mip, &res.primal, "star_undercover");
}

#[test]
fn adversarial_random_mips_max_sense_ranges_negative_bounds_and_offsets_zero_infeas() {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_1226);
    let mut feasible_found = 0usize;

    for inst in 0..80 {
        let n_bin = rng.gen_range_usize(3, 8);
        let n_gen = rng.gen_range_usize(0, 3);
        let n_cont = rng.gen_range_usize(1, 5);
        let n_cols = n_bin + n_gen + n_cont;
        let n_rows = rng.gen_range_usize(3, 9);

        let mut var_types = Vec::with_capacity(n_cols);
        let mut lower = Vec::with_capacity(n_cols);
        let mut upper = Vec::with_capacity(n_cols);

        for j in 0..n_cols {
            if j < n_bin {
                var_types.push(if rng.next_usize(4) == 0 {
                    VarType::Integer
                } else {
                    VarType::Binary
                });
                lower.push(0.0);
                upper.push(1.0);
            } else if j < n_bin + n_gen {
                var_types.push(VarType::Integer);
                let lo = (rng.next_usize(7) as i64 - 4) as f64; // -4..=2
                let hi = lo + rng.gen_range_usize(1, 5) as f64;
                lower.push(lo);
                upper.push(hi);
            } else {
                var_types.push(VarType::Continuous);
                let lo = if rng.next_usize(4) == 0 {
                    -5.0
                } else {
                    0.0
                };
                let hi = if rng.next_usize(4) == 0 {
                    f64::INFINITY
                } else {
                    lo + rng.gen_range_f64(2.0, 12.0)
                };
                lower.push(lo);
                upper.push(hi);
            }
        }

        // Sample a guaranteed feasible witness on half of instances so many tests are non-trivial.
        let mut x_witness = vec![0.0; n_cols];
        for j in 0..n_cols {
            let hi = if upper[j].is_finite() {
                upper[j]
            } else {
                lower[j] + 5.0
            };
            x_witness[j] = if var_types[j].is_integral() {
                let lo_i = lower[j].ceil() as i64;
                let hi_i = hi.floor() as i64;
                let span = (hi_i - lo_i).max(0) as usize;
                (lo_i + rng.next_usize(span + 1) as i64) as f64
            } else {
                rng.gen_range_f64(lower[j], hi)
            };
        }

        let mut triplets = Vec::new();
        let mut row_sense = Vec::with_capacity(n_rows);
        let mut rhs = Vec::with_capacity(n_rows);
        let mut range_val = Vec::with_capacity(n_rows);

        for r in 0..n_rows {
            let nnz_r = rng.gen_range_usize(2, n_cols + 1);
            let mut cols: Vec<usize> = (0..n_cols).collect();
            rng.shuffle(&mut cols);
            cols.truncate(nnz_r);
            let mut act_w = 0.0;
            for &c in &cols {
                let raw = (rng.next_usize(9) as i64 - 4) as f64;
                let a = if raw == 0.0 { 1.0 } else { raw };
                triplets.push(Triplet::new(r as u32, c as u32, a));
                act_w += a * x_witness[c];
            }
            match rng.next_usize(4) {
                0 => {
                    row_sense.push(RowSense::Le);
                    rhs.push(act_w + rng.gen_range_f64(0.0, 4.0));
                    range_val.push(0.0);
                }
                1 => {
                    row_sense.push(RowSense::Ge);
                    rhs.push(act_w - rng.gen_range_f64(0.0, 4.0));
                    range_val.push(0.0);
                }
                2 => {
                    row_sense.push(RowSense::Eq);
                    rhs.push(act_w);
                    range_val.push(0.0);
                }
                _ => {
                    row_sense.push(RowSense::Range);
                    let width = rng.gen_range_f64(0.5, 4.0);
                    let lo = act_w - rng.gen_range_f64(0.0, width);
                    // Exercise BOTH positive and negative `range_val`!
                    if rng.next_usize(2) == 0 {
                        rhs.push(lo);
                        range_val.push(width);
                    } else {
                        rhs.push(lo + width);
                        range_val.push(-width);
                    }
                }
            }
        }

        let obj: Vec<f64> = (0..n_cols)
            .map(|_| rng.gen_range_f64(-10.0, 10.0))
            .collect();
        let mut lp = LpProblem {
            name: format!("adv_rand_{inst}"),
            sense: if inst % 2 == 0 { Sense::Min } else { Sense::Max },
            obj_offset: rng.gen_range_f64(-25.0, 25.0),
            obj,
            lower,
            upper,
            row_sense,
            rhs,
            range_val,
            csc: CscMatrix::from_triplets(n_rows, n_cols, &triplets).unwrap(),
            csr: None,
            col_names: Vec::new(),
            row_names: Vec::new(),
        };
        lp.ensure_csr();
        let mip = MipProblem::new(lp, var_types).unwrap();
        let mut oracle = DualSimplexOracle::new(&mip);
        let root = oracle.solve_root_lp();
        if root.status != LpStatus::Optimal {
            continue;
        }

        // Exercise EVERY heuristic entry point independently and verify 0 violations!
        let p_res = polish_continuous(&mip, &root.primal, &mut oracle, &PolishConfig::default());
        if let Some(ref r) = p_res {
            assert_strictly_feasible(&mip, &r.primal, &format!("rand_{inst}_polish"));
        }

        let cr_res = clique_rounding(
            &mip,
            &root.primal,
            None,
            None,
            &mut oracle,
            CliqueRoundMode::MaxLp,
            &CliqueRoundConfig::default(),
        );
        if let Some(ref r) = cr_res {
            assert_strictly_feasible(&mip, &r.primal, &format!("rand_{inst}_clique_round"));
        }

        let cd_res = clique_diving(
            &mip,
            &root.primal,
            None,
            None,
            &mut oracle,
            CliqueRoundMode::MinRemainingValues,
            &CliqueRoundConfig::default(),
        );
        if let Some(ref r) = cd_res {
            assert_strictly_feasible(&mip, &r.primal, &format!("rand_{inst}_clique_dive"));
        }

        let uc_res = run_undercover(
            &mip,
            &root.primal,
            None,
            None,
            &mut oracle,
            &UndercoverConfig::default(),
        );
        if let Some(ref r) = uc_res {
            assert_strictly_feasible(&mip, &r.primal, &format!("rand_{inst}_undercover"));
        }

        let port_res = run_adv_heuristics(
            &mip,
            &root.primal,
            Some(&root.reduced_costs),
            None,
            None,
            None,
            &mut oracle,
            &AdvHeuristicsConfig::default(),
        );
        if let Some(ref r) = port_res {
            feasible_found += 1;
            assert_strictly_feasible(&mip, &r.primal, &format!("rand_{inst}_portfolio"));
            // Portfolio must not return worse than LP relaxation!
            let lp_obj = mip.lp.eval_obj(&root.primal);
            assert!(
                !is_better_obj(mip.lp.sense, r.obj, lp_obj, 1e-4),
                "rand_{inst}: MIP solution obj {} beats LP relaxation obj {} (sense={:?})!",
                r.obj,
                lp_obj,
                mip.lp.sense
            );
        }

        // Also test local search starting from the witness!
        if let Some(ls_res) = run_local_search(
            &mip,
            &x_witness,
            Some(&root.primal),
            Some(&root.reduced_costs),
            None,
            None,
            &mut oracle,
            &LocalSearchConfig::default(),
        ) {
            assert_strictly_feasible(&mip, &ls_res.primal, &format!("rand_{inst}_local_search"));
            let w_obj = mip.lp.eval_obj(&x_witness);
            assert!(
                is_better_obj(mip.lp.sense, ls_res.obj, w_obj, 1e-10),
                "rand_{inst}: local search claimed improvement but {} not better than {}",
                ls_res.obj,
                w_obj
            );
        }
    }

    assert!(
        feasible_found >= 40,
        "expected >= 40 feasible solutions on 80 random witness-feasible MIPs, got {feasible_found}"
    );
}

#[test]
fn edge_cases_infeasible_empty_and_invalid_inputs_are_safe() {
    // 1. Infeasible binary MIP with feasible LP relaxation (syn_08_infeasible_mip).
    let infeas = load_mip("synthetic/syn_08_infeasible_mip.mps");
    let mut oracle = DualSimplexOracle::new(&infeas);
    let root = oracle.solve_root_lp();
    assert_eq!(root.status, LpStatus::Optimal);
    let res = run_adv_heuristics(
        &infeas,
        &root.primal,
        Some(&root.reduced_costs),
        None,
        None,
        None,
        &mut oracle,
        &AdvHeuristicsConfig::default(),
    );
    assert!(res.is_none(), "infeasible MIP must never produce a solution!");

    // 2. Empty MIP (0 cols, 0 rows).
    let empty_lp = LpProblem::empty("empty", Sense::Min);
    let empty_mip = MipProblem::from_lp(empty_lp);
    let mut empty_oracle = DualSimplexOracle::new(&empty_mip);
    let empty_res = run_adv_heuristics(
        &empty_mip,
        &[],
        None,
        None,
        None,
        None,
        &mut empty_oracle,
        &AdvHeuristicsConfig::default(),
    )
    .expect("empty problem is trivially feasible");
    assert_strictly_feasible(&empty_mip, &empty_res.primal, "empty_mip");

    // 3. Invalid NaN / wrong-length x_lp returns None cleanly without panicking.
    assert!(run_adv_heuristics(
        &infeas,
        &[f64::NAN, 0.0, 0.0],
        None,
        None,
        None,
        None,
        &mut oracle,
        &AdvHeuristicsConfig::default(),
    )
    .is_none());
    assert!(run_adv_heuristics(
        &infeas,
        &[0.0],
        None,
        None,
        None,
        None,
        &mut oracle,
        &AdvHeuristicsConfig::default(),
    )
    .is_none());
}

#[test]
#[ignore = "requires bench/fetch_miplib.py"]
fn miplib_2017_tier1_and_tier2_primal_benchmark_suite() {
    // 14 real MIPLIB 2017 Tier 1 + Tier 2 instances spanning set-partitioning, set-covering,
    // fixed-charge networks, variable-bound CFLP, knapsack, and general mixed-binary MILPs.
    let instances: &[(&str, &str, f64)] = &[
        // Tier 1
        ("gr4x6", "gr4x6.mps.gz", 202.35),
        ("f2gap40400", "f2gap40400.mps.gz", 20772.0),
        ("opt1217", "opt1217.mps.gz", -16.0),
        ("supportcase16", "supportcase16.mps.gz", 288.0),
        ("sp150x300d", "sp150x300d.mps.gz", 69.0),
        ("khb05250", "khb05250.mps.gz", 106940226.0),
        ("mod010", "mod010.mps.gz", 6548.0),
        ("p200x1188c", "p200x1188c.mps.gz", 15078.0),
        ("p0201", "p0201.mps.gz", 7615.0),
        ("dcmulti", "dcmulti.mps.gz", 188182.0),
        // Tier 2
        ("beasleyC3", "beasleyC3.mps.gz", 754.0),
        ("tr12-30", "tr12-30.mps.gz", 130596.0),
        ("pg5_34", "pg5_34.mps.gz", -14339.35345),
        ("gmu-35-40", "gmu-35-40.mps.gz", -2406733.3688),
        ("air05", "air05.mps.gz", 26374.0),
        ("eil33-2", "eil33-2.mps.gz", 934.007916),
    ];

    let mut cfg = AdvHeuristicsConfig::default();
    cfg.local_search.time_limit_us = 150_000; // 150 ms cap per instance
    cfg.local_search.max_lp_solves = 40;
    cfg.clique_round.max_lp_solves = 48;
    cfg.undercover.max_lp_solves = 24;

    let mut hits = 0usize;
    let mut total_gap_pct = 0.0f64;

    println!(
        "\n{:<16} {:>14} {:>14} {:>14} {:>10} {:>16} {:>8}",
        "Instance", "LP_Obj", "Ref_Obj", "Heur_Obj", "Gap(%)", "Winner", "Time(ms)"
    );
    println!("{}", "-".repeat(98));

    for &(name, file, ref_obj) in instances {
        let mip = load_mip(file);
        let mut oracle = DualSimplexOracle::new(&mip);
        let root = oracle.solve_root_lp();
        assert_eq!(
            root.status,
            LpStatus::Optimal,
            "{name}: root LP failed ({:?})",
            root.status
        );
        let lp_obj = mip.lp.eval_obj(&root.primal);

        let t0 = Instant::now();
        let res = run_adv_heuristics(
            &mip,
            &root.primal,
            Some(&root.reduced_costs),
            None,
            None,
            None,
            &mut oracle,
            &cfg,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if let Some(sol) = res {
            assert_strictly_feasible(&mip, &sol.primal, name);
            // Sanity check: feasible MIP obj must not beat true ref_obj (within tolerance).
            assert!(
                !is_better_obj(mip.lp.sense, sol.obj, ref_obj, 1e-2 * ref_obj.abs().max(1.0)),
                "{name}: heuristic obj {} better than ref_obj {} (bug!)",
                sol.obj,
                ref_obj
            );
            hits += 1;
            let gap_pct = match mip.lp.sense {
                Sense::Min => ((sol.obj - ref_obj) / ref_obj.abs().max(1.0)).max(0.0) * 100.0,
                Sense::Max => ((ref_obj - sol.obj) / ref_obj.abs().max(1.0)).max(0.0) * 100.0,
            };
            total_gap_pct += gap_pct;
            println!(
                "{:<16} {:>14.2} {:>14.2} {:>14.2} {:>9.2}% {:>16?} {:>8.1}",
                name, lp_obj, ref_obj, sol.obj, gap_pct, sol.kind, elapsed_ms
            );
        } else {
            println!(
                "{:<16} {:>14.2} {:>14.2} {:>14} {:>10} {:>16} {:>8.1}",
                name, lp_obj, ref_obj, "MISS", "-", "None", elapsed_ms
            );
        }
    }

    let n_total = instances.len();
    let hit_rate = (hits as f64 / n_total as f64) * 100.0;
    let avg_gap = if hits > 0 {
        total_gap_pct / hits as f64
    } else {
        f64::INFINITY
    };
    println!("{}", "-".repeat(98));
    println!(
        "SUMMARY: {hits}/{n_total} hits ({hit_rate:.1}%), avg primal gap on hits = {avg_gap:.2}%\n"
    );

    assert!(
        hits >= 14,
        "expected >= 14/16 MIPLIB 2017 hits (87.5%+), got {hits}/{n_total}"
    );
}

#[test]
fn regression_mismatched_or_nan_xlp_and_reduced_costs_never_panic() {
    // Repro for Bug #1: mismatched or non-finite `x_lp` / `reduced_costs` slices passed into
    // `run_local_search` or `run_adv_heuristics` must be sanitized rather than panicking.
    let triplets = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(0, 2, 1.0),
        Triplet::new(1, 2, 1.0),
        Triplet::new(1, 0, -5.0),
    ];
    let mut lp = LpProblem {
        name: "rc_mismatch_repro".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![10.0, 2.0, 1.0],
        lower: vec![0.0, 0.0, 0.0],
        upper: vec![1.0, 1.0, 5.0],
        row_sense: vec![RowSense::Ge, RowSense::Le],
        rhs: vec![1.0, 0.0],
        range_val: vec![0.0, 0.0],
        csc: CscMatrix::from_triplets(2, 3, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(
        lp,
        vec![VarType::Binary, VarType::Binary, VarType::Continuous],
    )
    .unwrap();
    let mut oracle = DualSimplexOracle::new(&mip);
    let root = oracle.solve_root_lp();
    let inc = vec![1.0, 0.0, 0.0];
    assert_strictly_feasible(&mip, &inc, "inc");

    // Empty slices, short slices, and NaN slices must never panic and still find optimal [0, 1, 0].
    for (xlp, rc) in [
        (Some(&[][..]), Some(&[][..])),
        (Some(&[0.5][..]), Some(&[1.0, 2.0][..])),
        (Some(&[f64::NAN, 0.0, 0.0][..]), Some(&[0.0, f64::INFINITY, 0.0][..])),
    ] {
        let res = run_local_search(
            &mip,
            &inc,
            xlp,
            rc,
            None,
            None,
            &mut oracle,
            &LocalSearchConfig::default(),
        )
        .expect("local search should improve [1,0,0] (obj=10) to [0,1,0] (obj=2)");
        assert_strictly_feasible(&mip, &res.primal, "ls_mismatched_rc");
        assert!((res.obj - 2.0).abs() < 1e-6);
    }

    let port = run_adv_heuristics(
        &mip,
        &root.primal,
        Some(&[]),
        Some(&inc),
        None,
        None,
        &mut oracle,
        &AdvHeuristicsConfig::default(),
    )
    .expect("portfolio should succeed with empty reduced_costs");
    assert_strictly_feasible(&mip, &port.primal, "port_empty_rc");
    assert!((port.obj - 2.0).abs() < 1e-6);
}

#[test]
fn regression_clique_diving_unfixed_integral_general_integer_never_loops() {
    // Repro for Bug #2: unfixed general integer variables whose LP value is already integral
    // at `hi` (`v == 10`), strictly interior (`v == 5`), or at `lo` (`v == 0`, forcing backtrack
    // to `>= 1`) must strictly tighten domains and never spin to `max_depth`.
    //
    // Variables: x0 Binary [0, 1], x1 General Int [0, 10], x2 General Int [0, 10], x3 Cont [0, 20].
    // Constraints:
    //   2*x0 + x1 >= 10
    //   x2 >= 5
    //   x1 + x2 + x3 >= 16
    //   x0 + x3 >= 2
    let triplets = vec![
        Triplet::new(0, 0, 2.0),
        Triplet::new(0, 1, 1.0),
        Triplet::new(1, 2, 1.0),
        Triplet::new(2, 1, 1.0),
        Triplet::new(2, 2, 1.0),
        Triplet::new(2, 3, 1.0),
        Triplet::new(3, 0, 1.0),
        Triplet::new(3, 3, 1.0),
    ];
    let mut lp = LpProblem {
        name: "gen_int_dive_repro".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0, 2.0, 1.0],
        lower: vec![0.0, 0.0, 0.0, 0.0],
        upper: vec![1.0, 10.0, 10.0, 20.0],
        row_sense: vec![RowSense::Ge; 4],
        rhs: vec![10.0, 5.0, 16.0, 2.0],
        range_val: vec![0.0; 4],
        csc: CscMatrix::from_triplets(4, 4, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(
        lp,
        vec![
            VarType::Binary,
            VarType::Integer,
            VarType::Integer,
            VarType::Continuous,
        ],
    )
    .unwrap();
    let mut oracle = DualSimplexOracle::new(&mip);
    let mut cfg = CliqueRoundConfig::default();
    cfg.max_depth = 32;
    cfg.lp_solve_freq = 1;

    // Case 1: x1 at upper bound (10.0), x2 interior (5.0), x0 fractional (0.5).
    let x_lp_hi_and_mid = vec![0.5, 10.0, 5.0, 2.0];
    let res = clique_diving(
        &mip,
        &x_lp_hi_and_mid,
        None,
        None,
        &mut oracle,
        CliqueRoundMode::MaxLp,
        &cfg,
    )
    .expect("clique_diving must solve when general integers are integral at hi / interior");
    assert_strictly_feasible(&mip, &res.primal, "gen_int_hi_and_mid");

    // Case 2: general integer at lower bound `v == lo == 0`, where `x == 0` is infeasible with
    // `x0 = 0`, forcing backtrack onto `x >= lo + 1 = 1`!
    let triplets2 = vec![
        Triplet::new(0, 0, 1.0),
        Triplet::new(0, 1, 1.0),
    ];
    let mut lp2 = LpProblem {
        name: "gen_int_lo_backtrack".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 1.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 5.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.5],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(1, 2, &triplets2).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp2.ensure_csr();
    let mip2 = MipProblem::new(lp2, vec![VarType::Binary, VarType::Integer]).unwrap();
    let mut oracle2 = DualSimplexOracle::new(&mip2);
    let x_lp_at_lo = vec![0.4, 0.0];
    let res2 = clique_diving(
        &mip2,
        &x_lp_at_lo,
        None,
        None,
        &mut oracle2,
        CliqueRoundMode::MaxLp,
        &cfg,
    )
    .expect("clique_diving must backtrack cleanly from v == lo to >= lo + 1");
    assert_strictly_feasible(&mip2, &res2.primal, "gen_int_lo_backtrack");
}

#[test]
fn regression_polish_fixed_integers_rejects_pos_inf_lower_and_neg_inf_upper() {
    // Repro for Bug #3: `+inf` lower bound or `-inf` upper bound represents an empty box and
    // must ALWAYS be rejected by `polish_fixed_integers` (never silently replaced with orig bounds).
    let triplets = vec![Triplet::new(0, 0, 1.0), Triplet::new(0, 1, 1.0)];
    let mut lp = LpProblem {
        name: "inf_bounds_repro".into(),
        sense: Sense::Min,
        obj_offset: 0.0,
        obj: vec![1.0, 2.0],
        lower: vec![0.0, 0.0],
        upper: vec![1.0, 10.0],
        row_sense: vec![RowSense::Ge],
        rhs: vec![1.0],
        range_val: vec![0.0],
        csc: CscMatrix::from_triplets(1, 2, &triplets).unwrap(),
        csr: None,
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    lp.ensure_csr();
    let mip = MipProblem::new(lp, vec![VarType::Binary, VarType::Continuous]).unwrap();
    let mut oracle = DualSimplexOracle::new(&mip);
    let pcfg = PolishConfig::default();

    // Empty box on continuous var: [+inf, 10.0]
    let out1 = polish_fixed_integers(
        &mip,
        &[1.0, f64::INFINITY],
        &[1.0, 10.0],
        &mut oracle,
        None,
        &pcfg,
    );
    assert!(out1.result.is_none(), "[+inf, 10.0] must be rejected");

    // Empty box on continuous var: [0.0, -inf]
    let out2 = polish_fixed_integers(
        &mip,
        &[1.0, 0.0],
        &[1.0, f64::NEG_INFINITY],
        &mut oracle,
        None,
        &pcfg,
    );
    assert!(out2.result.is_none(), "[0.0, -inf] must be rejected");

    // Degenerate [+inf, +inf] and [-inf, -inf]
    let out3 = polish_fixed_integers(
        &mip,
        &[1.0, f64::INFINITY],
        &[1.0, f64::INFINITY],
        &mut oracle,
        None,
        &pcfg,
    );
    assert!(out3.result.is_none(), "[+inf, +inf] must be rejected");

    let out4 = polish_fixed_integers(
        &mip,
        &[1.0, f64::NEG_INFINITY],
        &[1.0, f64::NEG_INFINITY],
        &mut oracle,
        None,
        &pcfg,
    );
    assert!(out4.result.is_none(), "[-inf, -inf] must be rejected");

    // Empty box on binary var: [+inf, 1.0] and [0.0, -inf]
    let out5 = polish_fixed_integers(
        &mip,
        &[f64::INFINITY, 0.0],
        &[1.0, 10.0],
        &mut oracle,
        None,
        &pcfg,
    );
    assert!(out5.result.is_none(), "binary [+inf, 1.0] must be rejected");

    // Valid unbounded continuous query [-inf, +inf] intersects with [0.0, 10.0] -> succeeds!
    let out_ok = polish_fixed_integers(
        &mip,
        &[1.0, f64::NEG_INFINITY],
        &[1.0, f64::INFINITY],
        &mut oracle,
        None,
        &pcfg,
    );
    let res = out_ok
        .result
        .expect("valid [-inf, +inf] continuous bounds should intersect to [0, 10]");
    assert_strictly_feasible(&mip, &res.primal, "valid_inf_intersect");
    assert!((res.obj - 1.0).abs() < 1e-6);
}
