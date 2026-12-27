//! Per-worker Branch-and-Cut Node Evaluator (`nm-node`) for `native-milp`.
//!
//! Pure Rust with zero external crate dependencies (only local `nm-*` crates and `std`).
//! Plugs directly into [`nm_bb_tree::BbEngine`] with a cache-hot, zero-contention
//! 6-step evaluation pipeline:
//! 1. Lock-free global discovery sync (`SharedState` bound tightenings & cuts/clauses).
//! 2. Pre-LP domain propagation (`ConflictEngine` with probing cliques/implications) +
//!    1-UIP conflict analysis + dynamic orbital fixing (`OrbitalFixer`).
//! 3. Incremental warm-start Dual Simplex (`DualSimplexSolver`) with sound `obj_limit`
//!    cutoff, Farkas conflict learning, clean numerical retry fallback, and zero-re-solve
//!    root handoff (`BcRootHandoff` / `solve_from_root`).
//! 4. Reduced-cost fixing on non-basic integer variables and verified integrality check.
//! 5. Shallow local cutting planes (GMI + Cover + budgeted `nm-cuts-adv` Flow Cover /
//!    Implied Bound / Strong CG, cleanly popped via `pop_cuts`) and fast rounding +
//!    budgeted `nm-heur-adv` (`clique_rounding`, `polish_continuous`, 1-opt local search).
//! 6. Reliability pseudocost + bounded strong branching (`DualStrongBranchOracle`) with
//!    in-place domain-reduction loops, live `BcNodeHook` LNS callbacks, aggregated
//!    `BcTelemetry`, and compact shared-`Arc<Basis>` child emission.

pub mod config;
pub mod evaluator;
pub mod oracle;

#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::time::Instant;

use nm_bb_tree::{BbConfig, BbEngine, BbNode, BbResult, BbStats, StopReason, WorkerFootprint};
use nm_branching::{from_min_bound, to_min_bound};
use nm_core::{
    compute_mip_gap, Basis, CoreError, Cut, LpSolution, MipProblem, MipSolution, MipStatus, Sense,
    VarType,
};
use nm_heur_fast::polish_and_verify;
use nm_probing::{CliqueTable, ImplicationGraph, LiftedVarBound};
use nm_simplex_dual::{DualSimplexSolver, DualStatus};
use nm_symmetry::{detect_symmetries, OrbitalFixer, SymmetryConfig};

pub use config::{
    BcHookContext, BcNodeConfig, BcNodeHook, BcSolveHooks, BcTelemetry, BcWorkerStats,
};
pub use evaluator::{BcNodeEvaluator, BcSharedContext, ObjGranularity};
pub use oracle::DualStrongBranchOracle;

/// Pre-solved, cut-strengthened root-node state handed directly from `nm-root` (or a
/// restart controller) into [`solve_from_root`] / [`BcNodeEvaluator`] without re-solving
/// the root LP.
///
/// Decoupled from `nm-root` to avoid circular dependencies while matching every field of
/// `nm_root::RootResult` 1-to-1.
#[derive(Debug, Clone)]
pub struct BcRootHandoff {
    /// Reduced MIP (with any active root cuts already appended as rows `base_n_rows..n_rows`).
    pub reduced_mip: MipProblem,
    /// Original base row count prior to appending root cuts (`<= reduced_mip.n_rows()`).
    pub base_n_rows: usize,
    /// Optional warm-start simplex basis matching `reduced_mip`.
    pub basis: Option<Basis>,
    /// Optional pre-solved root LP solution matching `reduced_mip`.
    /// When `Some`, worker 0 reuses this LP solution directly on depth 0 without re-solving!
    pub root_lp: Option<LpSolution>,
    /// Optional probing clique table (in `reduced_mip` column indexing).
    pub clique_table: Option<CliqueTable>,
    /// Optional probing implication graph (in `reduced_mip` column indexing).
    pub impl_graph: Option<ImplicationGraph>,
    /// Optional probing lifted variable bounds (VUB/VLB) for `nm-cuts-adv`.
    pub lifted_bounds: Vec<LiftedVarBound>,
    /// Optional dynamic orbital fixer (in `reduced_mip` column indexing).
    pub orbital_fixer: Option<Arc<OrbitalFixer>>,
    /// Optional initial verified incumbent `(primal, obj)` in `reduced_mip` space and original sense.
    pub initial_incumbent: Option<(Vec<f64>, f64)>,
    /// Proven valid root dual bound in the problem's original optimization sense
    /// (`f64::NEG_INFINITY` for `Sense::Min` or `f64::INFINITY` for `Sense::Max` if unknown).
    pub root_dual_bound: f64,
    /// Optional extra globally valid cuts not yet appended to `reduced_mip`.
    pub extra_global_cuts: Vec<Cut>,
}

impl BcRootHandoff {
    /// Creates a minimal handoff from a `reduced_mip` with unknown dual bound and no pre-solved LP.
    pub fn from_mip(reduced_mip: MipProblem) -> Self {
        let base_n_rows = reduced_mip.n_rows();
        let root_dual_bound = match reduced_mip.lp.sense {
            Sense::Min => f64::NEG_INFINITY,
            Sense::Max => f64::INFINITY,
        };
        Self {
            reduced_mip,
            base_n_rows,
            basis: None,
            root_lp: None,
            clique_table: None,
            impl_graph: None,
            lifted_bounds: Vec::new(),
            orbital_fixer: None,
            initial_incumbent: None,
            root_dual_bound,
            extra_global_cuts: Vec::new(),
        }
    }
}

/// Complete Branch-and-Cut solve result in the original problem's optimization sense.
#[derive(Debug, Clone)]
pub struct BcSolveResult {
    pub status: MipStatus,
    pub obj: f64,
    pub dual_bound: f64,
    pub gap: f64,
    pub primal: Option<Vec<f64>>,
    pub stats: BbStats,
    pub telemetry: BcTelemetry,
}

impl BcSolveResult {
    /// Converts this result into an `nm_core::MipSolution`.
    pub fn to_mip_solution(&self) -> MipSolution {
        MipSolution {
            status: self.status,
            primal: self.primal.clone().unwrap_or_default(),
            obj: self.obj,
            dual_bound: self.dual_bound,
            gap: self.gap,
            nodes: self.stats.nodes_evaluated,
            solve_time_s: self.stats.solve_time_s,
            lp_iters: self.stats.lp_iters,
        }
    }
}

/// Solves a pre-solved, cut-strengthened root handoff directly via [`BcNodeEvaluator`] +
/// [`BbEngine`] without re-solving the root LP.
pub fn solve_from_root(
    handoff: &BcRootHandoff,
    bb_config: BbConfig,
    node_config: BcNodeConfig,
) -> Result<BcSolveResult, CoreError> {
    solve_from_root_with_hooks(handoff, bb_config, node_config, BcSolveHooks::default())
}

/// Variant of [`solve_from_root`] accepting live [`BcSolveHooks`] (periodic LNS node-batch
/// callback and/or external `SolutionPoolHook`).
pub fn solve_from_root_with_hooks(
    handoff: &BcRootHandoff,
    mut bb_config: BbConfig,
    node_config: BcNodeConfig,
    hooks: BcSolveHooks,
) -> Result<BcSolveResult, CoreError> {
    let t0 = Instant::now();
    handoff.reduced_mip.validate()?;

    let mut work_mip = handoff.reduced_mip.clone();
    work_mip.lp.ensure_csr();
    if !handoff.extra_global_cuts.is_empty() {
        append_cuts_to_mip_csc(&mut work_mip, &handoff.extra_global_cuts)?;
    }

    let sense = work_mip.lp.sense;
    bb_config.n_cols = work_mip.n_cols();
    if bb_config.worker_footprint.is_none() {
        bb_config.worker_footprint = Some(WorkerFootprint::from_problem_dims(
            work_mip.n_rows(),
            work_mip.lp.nnz(),
        ));
    }
    let plan = bb_config.resolve_thread_plan();

    // Verify optional initial incumbent strictly against `handoff.reduced_mip`!
    let mut verified_inc: Option<(Vec<f64>, f64)> = None;
    if let Some((ref cand_primal, _)) = handoff.initial_incumbent {
        if let Some((clean, orig_obj)) =
            polish_and_verify(&handoff.reduced_mip, cand_primal, &node_config.tolerances)
        {
            verified_inc = Some((clean, to_min_bound(orig_obj, sense)));
        }
    }

    // Check if pre-solved root LP is already integral and feasible!
    let mut root_lb_min = if handoff.root_dual_bound.is_finite() {
        to_min_bound(handoff.root_dual_bound, sense)
    } else {
        f64::NEG_INFINITY
    };
    if let Some(ref rlp) = handoff.root_lp {
        if rlp.status == nm_core::LpStatus::Optimal && rlp.obj.is_finite() {
            root_lb_min = root_lb_min.max(to_min_bound(rlp.obj, sense));
            let is_int = rlp.primal.len() == work_mip.n_cols()
                && work_mip.var_types.iter().enumerate().all(|(j, vt)| {
                    !vt.is_integral()
                        || (rlp.primal[j].is_finite()
                            && node_config.tolerances.is_integer(rlp.primal[j]))
                });
            if is_int {
                if let Some((clean, orig_obj)) =
                    polish_and_verify(&handoff.reduced_mip, &rlp.primal, &node_config.tolerances)
                {
                    let cand_min = to_min_bound(orig_obj, sense);
                    if verified_inc.as_ref().map_or(true, |&(_, cur)| cand_min < cur) {
                        verified_inc = Some((clean, cand_min));
                    }
                }
            }
        }
    }

    // Keep unpromoted verify_mip for external `BcNodeHook` candidate verification.
    let verify_mip = Arc::new(work_mip.clone());
    let base_orig_rows = handoff.base_n_rows.min(work_mip.n_rows());

    // Apply exact epigraph implied-integer strengthening strictly over base formulation rows
    // (`0..base_orig_rows`), ignoring appended fractional root cuts which are redundant for
    // mixed-integer points.
    detect_epigraph_implied_integers(&mut work_mip, base_orig_rows);

    // Check immediate optimality before launching B&B!
    if let Some((ref inc_primal, inc_min)) = verified_inc {
        let gran = evaluator::compute_objective_granularity(&work_mip, base_orig_rows);
        let eff_lb_min = match gran {
            Some(g) if root_lb_min.is_finite() => g.round_dual_bound(root_lb_min),
            _ => root_lb_min,
        };
        let gap_closed = if eff_lb_min.is_finite() {
            let abs_diff = (inc_min - eff_lb_min).max(0.0);
            let rel_gap = compute_mip_gap(inc_min, eff_lb_min, Sense::Min);
            abs_diff <= bb_config.tolerances.mip_abs_gap.max(1e-9)
                || rel_gap <= bb_config.tolerances.mip_rel_gap
        } else {
            false
        };
        if gap_closed {
            let obj_orig = from_min_bound(inc_min, sense);
            let dual_orig = from_min_bound(eff_lb_min.min(inc_min), sense);
            let gap = compute_mip_gap(obj_orig, dual_orig, sense);
            let stats = BbStats {
                thread_plan: plan,
                nodes_evaluated: 0,
                pruned_by_bound: 0,
                infeasible_nodes: 0,
                integral_nodes: 0,
                branched_nodes: 0,
                incumbent_updates: 1,
                lp_iters: 0,
                ramp_up_nodes: 0,
                steals_succeeded: 0,
                nodes_stolen: 0,
                discoveries_published: 0,
                solve_time_s: t0.elapsed().as_secs_f64(),
                stop_reason: StopReason::TreeExhausted,
            };
            return Ok(BcSolveResult {
                status: MipStatus::Optimal,
                obj: obj_orig,
                dual_bound: dual_orig,
                gap,
                primal: Some(inc_primal.clone()),
                stats,
                telemetry: BcTelemetry::default(),
            });
        }
    }

    // Only reuse pre-solved root_lp / basis when dimensions match `work_mip` (no extra cuts changed m).
    let dims_match = work_mip.n_rows() == handoff.reduced_mip.n_rows();
    let pre_root_lp = if dims_match {
        handoff
            .root_lp
            .clone()
            .filter(|s| s.status == nm_core::LpStatus::Optimal && s.primal.len() == work_mip.n_cols())
    } else {
        None
    };
    let root_basis = handoff.basis.clone().filter(|b| b.is_valid(work_mip.n_rows(), work_mip.n_cols()));

    let shared_ctx = Arc::new(
        BcSharedContext::new(work_mip, handoff.orbital_fixer.clone(), node_config)
            .with_verify_mip(verify_mip)
            .with_base_orig_rows(handoff.base_n_rows)
            .with_probing(
                handoff.clique_table.clone().map(Arc::new),
                handoff.impl_graph.clone().map(Arc::new),
                handoff.lifted_bounds.clone(),
            )
            .with_pre_solved_root_lp(pre_root_lp)
            .with_initial_incumbent(verified_inc.clone())
            .with_node_hook(hooks.node_hook),
    );
    if root_lb_min.is_finite() {
        shared_ctx.raise_global_dual_lb(root_lb_min);
    }

    let root_node = match root_basis {
        Some(basis) => BbNode::root_with_basis(root_lb_min, basis),
        None => BbNode::root(root_lb_min),
    };

    let mut engine = BbEngine::new(bb_config);
    if let Some(sol_hook) = hooks.solution_hook {
        engine = engine.with_solution_hook(sol_hook);
    }
    let bb_res: BbResult = engine.solve_with_factory(root_node, |wid| {
        BcNodeEvaluator::new(wid, Arc::clone(&shared_ctx))
            .expect("BcNodeEvaluator initialization failed on validated root handoff")
    });

    let mut stats = bb_res.stats;
    stats.solve_time_s = t0.elapsed().as_secs_f64();
    let mut telemetry = shared_ctx.telemetry_snapshot();
    telemetry.nodes = telemetry.nodes.max(stats.nodes_evaluated);
    telemetry.lp_iters = telemetry.lp_iters.max(stats.lp_iters);

    // Ensure initial verified incumbent is never lost if B&B terminated with no better incumbent.
    let (final_inc_min, final_primal, final_status) = match (bb_res.primal, verified_inc) {
        (Some(p), Some((ip, im))) => {
            if bb_res.incumbent_obj <= im {
                (bb_res.incumbent_obj, Some(p), bb_res.status)
            } else {
                (im, Some(ip), bb_res.status)
            }
        }
        (Some(p), None) => (bb_res.incumbent_obj, Some(p), bb_res.status),
        (None, Some((ip, im))) => {
            let st = if bb_res.status == MipStatus::Infeasible {
                MipStatus::Optimal
            } else {
                bb_res.status
            };
            (im, Some(ip), st)
        }
        (None, None) => (bb_res.incumbent_obj, None, bb_res.status),
    };

    let final_dual_min = bb_res.dual_bound.max(root_lb_min).min(final_inc_min);
    let (obj, dual_bound) = match final_status {
        MipStatus::Infeasible => match sense {
            Sense::Min => (f64::INFINITY, f64::INFINITY),
            Sense::Max => (f64::NEG_INFINITY, f64::NEG_INFINITY),
        },
        _ => {
            let o = if final_inc_min.is_finite() {
                from_min_bound(final_inc_min, sense)
            } else {
                match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                }
            };
            let d = if final_dual_min.is_finite() {
                from_min_bound(final_dual_min, sense)
            } else {
                match sense {
                    Sense::Min => f64::NEG_INFINITY,
                    Sense::Max => f64::INFINITY,
                }
            };
            (o, d)
        }
    };
    let gap = compute_mip_gap(obj, dual_bound, sense);

    Ok(BcSolveResult {
        status: final_status,
        obj,
        dual_bound,
        gap,
        primal: final_primal,
        stats,
        telemetry,
    })
}

/// End-to-end Branch-and-Cut driver wiring [`BcNodeEvaluator`] directly into [`BbEngine`].
///
/// Handles both `Sense::Min` and `Sense::Max`, pure LPs, infeasible LPs/MIPs, unbounded LPs,
/// optional dynamic symmetry detection (`OrbitalFixer`), and 1T / multi-threaded execution.
pub fn solve_mip_bc(
    mip: &MipProblem,
    bb_config: BbConfig,
    node_config: BcNodeConfig,
) -> Result<BcSolveResult, CoreError> {
    solve_mip_bc_with_hooks(mip, bb_config, node_config, BcSolveHooks::default())
}

/// Variant of [`solve_mip_bc`] accepting live [`BcSolveHooks`].
pub fn solve_mip_bc_with_hooks(
    mip: &MipProblem,
    mut bb_config: BbConfig,
    node_config: BcNodeConfig,
    hooks: BcSolveHooks,
) -> Result<BcSolveResult, CoreError> {
    let t0 = Instant::now();
    mip.validate()?;

    let sense = mip.lp.sense;
    bb_config.n_cols = mip.n_cols();
    if bb_config.worker_footprint.is_none() {
        bb_config.worker_footprint = Some(WorkerFootprint::from_problem_dims(
            mip.n_rows(),
            mip.lp.nnz(),
        ));
    }
    let plan = bb_config.resolve_thread_plan();

    // Quick root LP check: immediately resolves pure LPs, root-infeasible LPs,
    // unbounded pure LPs, and root-integral MIPs, while supplying a warm root Basis.
    let mut root_lp_cfg = node_config.simplex.clone();
    root_lp_cfg.tol = node_config.tolerances;
    root_lp_cfg.obj_limit = None;
    let mut root_solver = DualSimplexSolver::new(&mip.lp, root_lp_cfg)?;
    let (root_status, root_sol) = root_solver.solve_with_status();
    let root_iters = root_solver.stats().total_iters;

    let make_quick_stats = |iters: u64, nodes: u64, stop: StopReason| BbStats {
        thread_plan: plan,
        nodes_evaluated: nodes,
        pruned_by_bound: 0,
        infeasible_nodes: u64::from(matches!(root_status, DualStatus::Infeasible)),
        integral_nodes: u64::from(nodes > 0 && matches!(root_status, DualStatus::Optimal)),
        branched_nodes: 0,
        incumbent_updates: u64::from(nodes > 0 && matches!(root_status, DualStatus::Optimal)),
        lp_iters: iters,
        ramp_up_nodes: 0,
        steals_succeeded: 0,
        nodes_stolen: 0,
        discoveries_published: 0,
        solve_time_s: t0.elapsed().as_secs_f64(),
        stop_reason: stop,
    };

    match root_status {
        DualStatus::Infeasible => {
            let (obj, dual) = match sense {
                Sense::Min => (f64::INFINITY, f64::INFINITY),
                Sense::Max => (f64::NEG_INFINITY, f64::NEG_INFINITY),
            };
            return Ok(BcSolveResult {
                status: MipStatus::Infeasible,
                obj,
                dual_bound: dual,
                gap: f64::INFINITY,
                primal: None,
                stats: make_quick_stats(root_iters, 1, StopReason::TreeExhausted),
                telemetry: BcTelemetry {
                    nodes: 1,
                    lp_iters: root_iters,
                    ..BcTelemetry::default()
                },
            });
        }
        DualStatus::Unbounded if mip.is_pure_lp() => {
            let (obj, dual) = match sense {
                Sense::Min => (f64::NEG_INFINITY, f64::NEG_INFINITY),
                Sense::Max => (f64::INFINITY, f64::INFINITY),
            };
            return Ok(BcSolveResult {
                status: MipStatus::Unbounded,
                obj,
                dual_bound: dual,
                gap: f64::INFINITY,
                primal: None,
                stats: make_quick_stats(root_iters, 1, StopReason::TreeExhausted),
                telemetry: BcTelemetry {
                    nodes: 1,
                    lp_iters: root_iters,
                    ..BcTelemetry::default()
                },
            });
        }
        DualStatus::Optimal => {
            let is_int = mip.var_types.iter().enumerate().all(|(j, vt)| {
                !vt.is_integral()
                    || (root_sol.primal[j].is_finite()
                        && node_config.tolerances.is_integer(root_sol.primal[j]))
            });
            if is_int {
                if let Some((clean, orig_obj)) =
                    polish_and_verify(mip, &root_sol.primal, &node_config.tolerances)
                {
                    return Ok(BcSolveResult {
                        status: MipStatus::Optimal,
                        obj: orig_obj,
                        dual_bound: orig_obj,
                        gap: 0.0,
                        primal: Some(clean),
                        stats: make_quick_stats(root_iters, 1, StopReason::TreeExhausted),
                        telemetry: BcTelemetry {
                            nodes: 1,
                            lp_iters: root_iters,
                            ..BcTelemetry::default()
                        },
                    });
                }
            }
        }
        _ => {}
    }

    // Optional exact implied-integer strengthening for continuous epigraph variables.
    let mut work_mip = mip.clone();
    work_mip.lp.ensure_csr();
    let verify_mip = Arc::new(work_mip.clone());
    let base_orig_rows = work_mip.n_rows();
    detect_epigraph_implied_integers(&mut work_mip, base_orig_rows);

    // Optional bounded symmetry detection for dynamic OrbitalFixer (zero static cuts added).
    let orbital_fixer = if node_config.enable_orbital_fixing && !work_mip.is_pure_lp() {
        let mut sym_cfg = SymmetryConfig::default();
        sym_cfg.max_time_us = node_config.symmetry_time_limit_us;
        sym_cfg.max_search_nodes = 4_000;
        match detect_symmetries(&work_mip, &sym_cfg) {
            Ok(group) if !group.generators.is_empty() => {
                Some(Arc::new(OrbitalFixer::with_expanded_involutions(
                    &work_mip,
                    &group,
                    sym_cfg.coeff_tol,
                    64,
                )))
            }
            _ => None,
        }
    } else {
        None
    };

    let shared_ctx = Arc::new(
        BcSharedContext::new(work_mip, orbital_fixer, node_config)
            .with_verify_mip(verify_mip)
            .with_node_hook(hooks.node_hook),
    );

    let root_node = if root_status == DualStatus::Optimal && root_sol.obj.is_finite() {
        let root_lb_min = to_min_bound(root_sol.obj, sense);
        let snap = root_solver.basis_with_weights();
        BbNode::root_with_basis_and_weights(root_lb_min, snap.basis, snap.weights)
    } else {
        BbNode::root(f64::NEG_INFINITY)
    };

    let mut engine = BbEngine::new(bb_config);
    if let Some(sol_hook) = hooks.solution_hook {
        engine = engine.with_solution_hook(sol_hook);
    }
    let bb_res: BbResult = engine.solve_with_factory(root_node, |wid| {
        BcNodeEvaluator::new(wid, Arc::clone(&shared_ctx))
            .expect("BcNodeEvaluator initialization failed on validated MIP")
    });

    let mut stats = bb_res.stats;
    stats.lp_iters = stats.lp_iters.saturating_add(root_iters);
    stats.solve_time_s = t0.elapsed().as_secs_f64();
    let mut telemetry = shared_ctx.telemetry_snapshot();
    telemetry.nodes = telemetry.nodes.max(stats.nodes_evaluated);
    telemetry.lp_iters = telemetry.lp_iters.saturating_add(root_iters);

    let (obj, dual_bound) = match bb_res.status {
        MipStatus::Infeasible => match sense {
            Sense::Min => (f64::INFINITY, f64::INFINITY),
            Sense::Max => (f64::NEG_INFINITY, f64::NEG_INFINITY),
        },
        _ => {
            let o = if bb_res.incumbent_obj.is_finite() {
                from_min_bound(bb_res.incumbent_obj, sense)
            } else {
                match sense {
                    Sense::Min => f64::INFINITY,
                    Sense::Max => f64::NEG_INFINITY,
                }
            };
            let d = if bb_res.dual_bound.is_finite() {
                from_min_bound(bb_res.dual_bound, sense)
            } else {
                match sense {
                    Sense::Min => f64::NEG_INFINITY,
                    Sense::Max => f64::INFINITY,
                }
            };
            (o, d)
        }
    };
    let gap = compute_mip_gap(obj, dual_bound, sense);

    Ok(BcSolveResult {
        status: bb_res.status,
        obj,
        dual_bound,
        gap,
        primal: bb_res.primal,
        stats,
        telemetry,
    })
}

/// Appends extra global cuts into `mip`'s CSC, CSR, and row metadata vectors.
fn append_cuts_to_mip_csc(mip: &mut MipProblem, cuts: &[Cut]) -> Result<(), CoreError> {
    if cuts.is_empty() {
        return Ok(());
    }
    let n = mip.n_cols();
    let base_m = mip.n_rows();
    let mut triplets = Vec::with_capacity(mip.lp.nnz() + cuts.len() * 8);
    for j in 0..n {
        let (rows, vals) = mip.lp.csc.col(j);
        for (&r, &v) in rows.iter().zip(vals.iter()) {
            triplets.push(nm_core::Triplet::new(r, j as u32, v));
        }
    }
    let mut added = 0usize;
    for cut in cuts {
        if cut.is_local || cut.indices.is_empty() {
            continue;
        }
        let r = (base_m + added) as u32;
        let mut any = false;
        for (&col, &val) in cut.indices.iter().zip(cut.coeffs.iter()) {
            if (col as usize) < n && val != 0.0 && val.is_finite() {
                triplets.push(nm_core::Triplet::new(r, col, val));
                any = true;
            }
        }
        if any && cut.rhs.is_finite() {
            mip.lp.row_sense.push(cut.sense);
            mip.lp.rhs.push(cut.rhs);
            mip.lp.range_val.push(0.0);
            if !mip.lp.row_names.is_empty() {
                mip.lp.row_names.push(format!("cut_{r}"));
            }
            added += 1;
        }
    }
    if added > 0 {
        let new_m = base_m + added;
        mip.lp.csc = nm_core::CscMatrix::from_triplets(new_m, n, &triplets)?;
        mip.lp.csr = Some(mip.lp.csc.to_csr());
    }
    Ok(())
}

/// Exact epigraph implied-integer detection:
/// Promotes a `VarType::Continuous` variable `z` to `VarType::Integer` ONLY when it is
/// mathematically provable that for every feasible assignment to the other variables,
/// the optimal value of `z` is an exact integer.
///
/// Scans strictly base formulation rows `0..base_n_rows` (ignoring appended valid cuts
/// which cannot alter the set of mixed-integer feasible points).
fn detect_epigraph_implied_integers(mip: &mut MipProblem, base_n_rows: usize) {
    let n = mip.n_cols();
    let scan_rows = base_n_rows.min(mip.n_rows());
    if scan_rows == 0 {
        return;
    }
    let sense_sign = mip.lp.sense.sign();
    let csr = mip.lp.csr().expect("csr initialized").clone();

    let is_exact_int = |v: f64| -> bool { v.is_finite() && v.abs() <= 1e12 && v.fract() == 0.0 };

    let mut promoted = Vec::new();
    for z in 0..n {
        if mip.var_types[z] != VarType::Continuous {
            continue;
        }
        let c_min = sense_sign * mip.lp.obj[z];
        if c_min == 0.0 {
            continue;
        }
        let maximizing_z = c_min < 0.0;
        if maximizing_z {
            if mip.lp.upper[z].is_finite() && !is_exact_int(mip.lp.upper[z]) {
                continue;
            }
        } else if mip.lp.lower[z].is_finite() && !is_exact_int(mip.lp.lower[z]) {
            continue;
        }

        let (col_rows, col_vals) = mip.lp.csc.col(z);
        if col_rows.is_empty() {
            continue;
        }

        let mut all_valid = true;
        let mut seen_base_rows = 0usize;
        for (&r_u32, &a_iz) in col_rows.iter().zip(col_vals.iter()) {
            let r = r_u32 as usize;
            if r >= scan_rows {
                continue;
            }
            seen_base_rows += 1;
            if a_iz.abs() != 1.0 {
                all_valid = false;
                break;
            }
            let (r_lo, r_hi) = mip.lp.row_bounds(r);
            let bound_val = if maximizing_z {
                if a_iz > 0.0 {
                    if r_lo.is_finite() || !r_hi.is_finite() {
                        all_valid = false;
                        break;
                    }
                    r_hi
                } else {
                    if r_hi.is_finite() || !r_lo.is_finite() {
                        all_valid = false;
                        break;
                    }
                    r_lo
                }
            } else if a_iz > 0.0 {
                if r_hi.is_finite() || !r_lo.is_finite() {
                    all_valid = false;
                    break;
                }
                r_lo
            } else {
                if r_lo.is_finite() || !r_hi.is_finite() {
                    all_valid = false;
                    break;
                }
                r_hi
            };

            if !is_exact_int(bound_val) {
                all_valid = false;
                break;
            }

            let (r_cols, r_vals) = csr.row(r);
            for (&c_u32, &v) in r_cols.iter().zip(r_vals.iter()) {
                let c = c_u32 as usize;
                if c == z {
                    continue;
                }
                if !mip.var_types[c].is_integral() || !is_exact_int(v) {
                    all_valid = false;
                    break;
                }
            }
            if !all_valid {
                break;
            }
        }

        if all_valid && seen_base_rows > 0 {
            promoted.push(z);
        }
    }

    for z in promoted {
        mip.var_types[z] = VarType::Integer;
    }
}
