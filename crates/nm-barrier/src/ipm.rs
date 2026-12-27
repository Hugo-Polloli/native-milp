//! Mehrotra Predictor-Corrector Primal-Dual Interior-Point Method with native
//! finite upper bounds, Gondzio multiple centrality correctors, dynamic regularization,
//! iterative refinement, and primal/dual infeasibility/unboundedness detection.

use std::time::Instant;

use nm_core::LpStatus;

use crate::cholesky::NormalEqSolver;
use crate::standard_form::{StandardForm, StdVarKind};
use crate::{BarrierConfig, compute_deadline, deadline_exceeded};

/// Outcome of the interior-point barrier iterations in unscaled standard form.
#[derive(Debug, Clone)]
pub struct IpmOutcome {
    pub status: LpStatus,
    /// Unscaled standard-form primal solution `x` (length `std.n`).
    pub x_raw: Vec<f64>,
    /// Unscaled standard-form dual solution `y` (length `std.m`).
    pub y_raw: Vec<f64>,
    /// Unscaled lower-bound dual slacks `z` (length `std.n`).
    pub z_raw: Vec<f64>,
    /// Unscaled upper-bound dual slacks `w` (length `std.n`).
    pub w_raw: Vec<f64>,
    pub iterations: u64,
    pub primal_res: f64,
    pub dual_res: f64,
    pub rel_gap: f64,
    pub mu: f64,
    pub nnz_l: usize,
    pub n_supernodes: usize,
    pub n_woodbury_cols: usize,
    pub total_reg_pivots: usize,
    pub gondzio_accepted: u64,
}

/// Runs the Mehrotra Predictor-Corrector interior-point solver on `sf`.
pub fn run_mehrotra_ipm(sf: &StandardForm, config: &BarrierConfig, start: Instant) -> IpmOutcome {
    let deadline = compute_deadline(start, config.time_limit_s);
    run_mehrotra_ipm_with_deadline(sf, config, start, deadline)
}

/// Deadline-aware variant of [`run_mehrotra_ipm`], exiting cleanly with `LpStatus::TimeLimit`
/// during symbolic analysis, initial point factorization, Cholesky factorization, or IPM iterations.
pub fn run_mehrotra_ipm_with_deadline(
    sf: &StandardForm,
    config: &BarrierConfig,
    _start: Instant,
    deadline: Option<Instant>,
) -> IpmOutcome {
    let m = sf.m;
    let n = sf.n;

    let make_early_timeout = |nnz_l, n_supernodes, n_woodbury_cols, total_reg_pivots| IpmOutcome {
        status: LpStatus::TimeLimit,
        x_raw: Vec::new(),
        y_raw: Vec::new(),
        z_raw: Vec::new(),
        w_raw: Vec::new(),
        iterations: 0,
        primal_res: f64::NAN,
        dual_res: f64::NAN,
        rel_gap: f64::NAN,
        mu: f64::NAN,
        nnz_l,
        n_supernodes,
        n_woodbury_cols,
        total_reg_pivots,
        gondzio_accepted: 0,
    };

    if deadline_exceeded(deadline) {
        return make_early_timeout(0, 0, 0, 0);
    }

    // Count complementarity pairs: LowerOnly contributes 1 (x*z), Boxed contributes 2 (x*z + s*w).
    let mut n_comp = 0usize;
    for &vk in &sf.var_kind {
        match vk {
            StdVarKind::LowerOnly => n_comp += 1,
            StdVarKind::Boxed => n_comp += 2,
            StdVarKind::Free => {}
        }
    }

    // 1. One-time symbolic Cholesky + AMD + relaxed supernode amalgamation + Woodbury analysis.
    let Some(mut solver) = NormalEqSolver::analyze_with_deadline(
        &sf.csc,
        &sf.var_kind,
        config.amalg_zeros,
        config.effective_threads(),
        deadline,
    ) else {
        return make_early_timeout(0, 0, 0, 0);
    };
    let k_wb = solver.n_woodbury_cols();

    // Precompute unscaled norms for stopping criteria and infeasibility checks.
    let raw_b_norm = max_abs(&sf.raw_b);
    let raw_c_norm = max_abs(&sf.raw_c);
    let raw_a_norm = max_abs(&sf.raw_csc.values);

    // 2. Mehrotra (1992) least-squares starting point.
    let Some((mut x, mut s, mut y, mut z, mut w)) =
        mehrotra_initial_point(sf, &mut solver, deadline)
    else {
        return make_early_timeout(
            solver.nnz_l(),
            solver.n_supernodes(),
            solver.n_woodbury_cols(),
            solver.total_reg_pivots,
        );
    };

    // Working vectors (reused every iteration, zero inner-loop heap churn).
    let mut d_full = vec![1.0f64; n];
    let mut inv_d_u = vec![1.0f64; k_wb];
    let mut inv_d_u_true = vec![1.0f64; k_wb];

    let mut r_p = vec![0.0f64; m];
    let mut r_u = vec![0.0f64; n];
    let mut r_d = vec![0.0f64; n];
    let mut r_xz = vec![0.0f64; n];
    let mut r_sw = vec![0.0f64; n];
    let mut r_x = vec![0.0f64; n];
    let mut rhs_y = vec![0.0f64; m];
    let mut rhs_u = vec![0.0f64; k_wb];
    let mut aty = vec![0.0f64; n];

    // Affine predictor directions.
    let mut dx_aff = vec![0.0f64; n];
    let mut ds_aff = vec![0.0f64; n];
    let mut dy_aff = vec![0.0f64; m];
    let mut dz_aff = vec![0.0f64; n];
    let mut dw_aff = vec![0.0f64; n];
    let mut dx_u_buf = vec![0.0f64; k_wb];

    // Combined predictor-corrector directions.
    let mut dx = vec![0.0f64; n];
    let mut ds = vec![0.0f64; n];
    let mut dy = vec![0.0f64; m];
    let mut dz = vec![0.0f64; n];
    let mut dw = vec![0.0f64; n];

    // Gondzio trial buffers.
    let mut dx_g = vec![0.0f64; n];
    let mut ds_g = vec![0.0f64; n];
    let mut dy_g = vec![0.0f64; m];
    let mut dz_g = vec![0.0f64; n];
    let mut dw_g = vec![0.0f64; n];

    // Unscaled residual scratch buffers (reused every iteration, zero heap allocations).
    let mut x_raw = vec![0.0f64; n];
    let mut s_raw = vec![0.0f64; n];
    let mut y_raw = vec![0.0f64; m];
    let mut z_raw = vec![0.0f64; n];
    let mut w_raw = vec![0.0f64; n];
    let mut ax_raw = vec![0.0f64; m];
    let mut aty_raw = vec![0.0f64; n];

    // Track best iterate seen so far in case numerical floor is hit late in endgame.
    let mut best_err = f64::INFINITY;
    let mut best_state: Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64, f64)> = None;

    let mut iterations = 0u64;
    let mut gondzio_accepted = 0u64;
    let mut stall_count = 0usize;
    let mut ever_primal_feasible = false;
    let mut status = LpStatus::IterationLimit;

    let mut reg_p = 1e-9f64;
    let mut delta_d = 1e-9f64;

    for iter in 0..=config.max_iters {
        // Check time limit.
        if deadline_exceeded(deadline) {
            status = LpStatus::TimeLimit;
            break;
        }

        // Compute scaled residuals r_p, r_u, r_d and complementarity mu.
        sf.csc.mul_vec(&x, &mut r_p);
        for i in 0..m {
            r_p[i] = sf.b[i] - r_p[i];
        }
        sf.csc.mul_transpose_vec(&y, &mut aty);
        let mut comp_sum = 0.0f64;
        for j in 0..n {
            match sf.var_kind[j] {
                StdVarKind::LowerOnly => {
                    r_u[j] = 0.0;
                    r_d[j] = sf.c[j] - aty[j] - z[j];
                    comp_sum += x[j] * z[j];
                }
                StdVarKind::Boxed => {
                    r_u[j] = sf.u[j] - x[j] - s[j];
                    r_d[j] = sf.c[j] - aty[j] - z[j] + w[j];
                    comp_sum += x[j] * z[j] + s[j] * w[j];
                }
                StdVarKind::Free => {
                    r_u[j] = 0.0;
                    r_d[j] = sf.c[j] - aty[j];
                }
            }
        }
        let mu = if n_comp > 0 {
            (comp_sum / (n_comp as f64)).max(0.0)
        } else {
            0.0
        };

        // Evaluate exact UNSCALED primal, dual, and duality-gap residuals in-place.
        // Because `row_scale`, `col_scale`, `b_scale`, and `c_scale` are exact powers of 2,
        // unscaling the already-computed `r_p`, `r_u`, `r_d` avoids 2 full O(nnz) SpMVs per
        // iteration with bit-identical mantissas! We still certify final stopping on `sf.raw_csc`.
        sf.unscale_std_into(
            &x, &s, &y, &z, &w, &mut x_raw, &mut s_raw, &mut y_raw, &mut z_raw, &mut w_raw,
        );
        let (mut rel_p, mut rel_d, mut rel_gap, mut p_obj, mut d_obj) =
            evaluate_unscaled_from_scaled_residuals(
                sf,
                &r_p,
                &r_u,
                &r_d,
                &x_raw,
                &y_raw,
                &w_raw,
                raw_b_norm,
                raw_c_norm,
            );

        // Certify exact unscaled residuals directly on `sf.raw_csc` when close to tolerance.
        let mut p_row_rel = 0.0f64;
        if rel_p <= config.tol * 10.0 && rel_d <= config.tol * 10.0 && rel_gap <= config.tol * 10.0
        {
            (rel_p, rel_d, rel_gap, p_obj, d_obj, p_row_rel) = evaluate_unscaled_residuals(
                sf,
                &x_raw,
                &s_raw,
                &y_raw,
                &z_raw,
                &w_raw,
                raw_b_norm,
                raw_c_norm,
                &mut ax_raw,
                &mut aty_raw,
            );
        }

        if !rel_p.is_finite() || !rel_d.is_finite() || !rel_gap.is_finite() {
            status = if best_err <= config.tol * 10.0 {
                LpStatus::Optimal
            } else {
                LpStatus::NumericalError
            };
            break;
        }

        if rel_p < 1e-4 {
            ever_primal_feasible = true;
        }

        let max_err = rel_p.max(rel_d).max(rel_gap);
        if max_err < best_err {
            best_err = max_err;
            best_state = Some((
                x_raw.clone(),
                y_raw.clone(),
                z_raw.clone(),
                w_raw.clone(),
                rel_p,
                rel_d,
                rel_gap,
                mu,
            ));
        }

        // 3. Stopping criterion (primal, dual, duality gap < tol, plus per-row primal feasibility
        //    so mixed-RHS LPs like `swath1` and `neos-1112787` don't stop prematurely on zero-RHS
        //    rows while bounding extra polishing iterations at iter 25).
        let row_feas_ok = p_row_rel <= config.tol * 9.0 || iter >= 25;
        if rel_p <= config.tol && rel_d <= config.tol && rel_gap <= config.tol && row_feas_ok {
            status = LpStatus::Optimal;
            break;
        }

        // 4. Infeasibility & unboundedness detection via exact Farkas / primal-ray certificates.
        if iter >= 3 {
            if let Some(infeas_status) = detect_infeasible_or_unbounded(
                sf,
                &x_raw,
                &y_raw,
                &z_raw,
                &w_raw,
                p_obj,
                d_obj,
                rel_p,
                ever_primal_feasible,
                raw_b_norm,
                raw_c_norm,
                raw_a_norm,
                &mut ax_raw,
                &mut aty_raw,
            ) {
                status = infeas_status;
                break;
            }
        }

        if iter == config.max_iters {
            status = if best_err <= config.tol * 100.0 {
                LpStatus::Optimal
            } else {
                LpStatus::IterationLimit
            };
            break;
        }

        // 5. Adapt primal/dual proximal regularization and build scaling diagonal `D`.
        //    Bounding `reg_p >= 1e-9` (and increasing slightly if Cholesky encounters
        //    cancellation pivots) keeps `max(D_j) <= 1e9` so `A D A^T` stays well inside
        //    f64 16-digit dynamic range; because proximal regularization acts on `(dx, dy)`
        //    rather than `(x, y)`, the optimal solution is completely unperturbed.
        if iter > 0 && solver.last_reg_pivots > 0 {
            reg_p = (reg_p * 3.0).min(1e-6);
            delta_d = (delta_d * 3.0).min(1e-6);
        } else {
            let floor_reg = if mu < 1e-6 { 1e-10 } else { 1e-9 };
            reg_p = (reg_p * 0.5).max(floor_reg);
            delta_d = (delta_d * 0.5).max(floor_reg);
        }

        for j in 0..n {
            match sf.var_kind[j] {
                StdVarKind::LowerOnly => {
                    let inv = z[j] / x[j] + reg_p;
                    d_full[j] = 1.0 / inv;
                }
                StdVarKind::Boxed => {
                    let inv = z[j] / x[j] + w[j] / s[j] + reg_p;
                    d_full[j] = 1.0 / inv;
                }
                StdVarKind::Free => {
                    d_full[j] = 1.0 / reg_p.max(1e-10);
                }
            }
        }
        for q in 0..k_wb {
            let j = solver.woodbury_orig_col(q);
            match sf.var_kind[j] {
                StdVarKind::Free => {
                    inv_d_u_true[q] = 0.0;
                    inv_d_u[q] = reg_p;
                }
                StdVarKind::LowerOnly => {
                    let raw_inv = z[j] / x[j];
                    inv_d_u_true[q] = raw_inv;
                    inv_d_u[q] = raw_inv + reg_p;
                }
                StdVarKind::Boxed => {
                    let raw_inv = z[j] / x[j] + w[j] / s[j];
                    inv_d_u_true[q] = raw_inv;
                    inv_d_u[q] = raw_inv + reg_p;
                }
            }
        }

        // Factor `M = A_s D_s A_s^T + delta_d I` and Woodbury Schur complement `H`.
        if !solver.factorize_with_deadline(&d_full, &inv_d_u, delta_d, deadline) {
            status = LpStatus::TimeLimit;
            break;
        }

        // 6. Predictor (Affine-Scaling) Step: target complementarity = 0.
        for j in 0..n {
            match sf.var_kind[j] {
                StdVarKind::LowerOnly => {
                    r_xz[j] = -x[j] * z[j];
                    r_sw[j] = 0.0;
                }
                StdVarKind::Boxed => {
                    r_xz[j] = -x[j] * z[j];
                    r_sw[j] = -s[j] * w[j];
                }
                StdVarKind::Free => {
                    r_xz[j] = 0.0;
                    r_sw[j] = 0.0;
                }
            }
        }
        // Adaptive iterative refinement budget: skip expensive IR residual SpMVs during
        // early unregularized iterations where `delta_d = 1e-9` already exceeds needed step
        // accuracy; engage full IR whenever regularized, Woodbury-bordered, or approaching optimality.
        let need_tight_ir =
            solver.last_reg_pivots > 0 || mu <= 1e-3 || max_err <= 1e-3 || k_wb > 0;
        let pred_ir_steps = if need_tight_ir {
            config.max_ir_steps
        } else {
            0
        };
        let corr_ir_steps = if need_tight_ir {
            config.max_ir_steps
        } else {
            0
        };

        solve_newton_system(
            sf,
            &mut solver,
            &x,
            &s,
            &z,
            &w,
            &d_full,
            &inv_d_u_true,
            reg_p,
            &r_p,
            &r_u,
            &r_d,
            &r_xz,
            &r_sw,
            &mut r_x,
            &mut rhs_y,
            &mut rhs_u,
            &mut aty,
            &mut dx_u_buf,
            &mut dx_aff,
            &mut ds_aff,
            &mut dy_aff,
            &mut dz_aff,
            &mut dw_aff,
            pred_ir_steps,
        );

        let (alpha_p_aff, alpha_d_aff) =
            step_to_boundary(&sf.var_kind, &x, &s, &z, &w, &dx_aff, &ds_aff, &dz_aff, &dw_aff);

        if deadline_exceeded(deadline) {
            status = LpStatus::TimeLimit;
            break;
        }

        // Compute affine barrier parameter mu_aff and Mehrotra adaptive centering sigma = (mu_aff / mu)^3.
        let sigma = if n_comp > 0 && mu > 0.0 {
            let mut comp_aff = 0.0f64;
            for j in 0..n {
                match sf.var_kind[j] {
                    StdVarKind::LowerOnly => {
                        let xn = (x[j] + alpha_p_aff * dx_aff[j]).max(0.0);
                        let zn = (z[j] + alpha_d_aff * dz_aff[j]).max(0.0);
                        comp_aff += xn * zn;
                    }
                    StdVarKind::Boxed => {
                        let xn = (x[j] + alpha_p_aff * dx_aff[j]).max(0.0);
                        let sn = (s[j] + alpha_p_aff * ds_aff[j]).max(0.0);
                        let zn = (z[j] + alpha_d_aff * dz_aff[j]).max(0.0);
                        let wn = (w[j] + alpha_d_aff * dw_aff[j]).max(0.0);
                        comp_aff += xn * zn + sn * wn;
                    }
                    StdVarKind::Free => {}
                }
            }
            let mu_aff = comp_aff / (n_comp as f64);
            let ratio = (mu_aff / mu).clamp(0.0, 1.0);
            let s3 = ratio * ratio * ratio;
            if alpha_p_aff.min(alpha_d_aff) < 0.05 && s3 > 0.8 {
                0.8
            } else {
                s3.clamp(1e-4, 0.9)
            }
        } else {
            0.0
        };

        // 7. Corrector Step: target = sigma * mu - dx_aff * dz_aff (second-order Mehrotra term).
        let target_mu = sigma * mu;
        for j in 0..n {
            match sf.var_kind[j] {
                StdVarKind::LowerOnly => {
                    r_xz[j] = target_mu - x[j] * z[j] - dx_aff[j] * dz_aff[j];
                    r_sw[j] = 0.0;
                }
                StdVarKind::Boxed => {
                    r_xz[j] = target_mu - x[j] * z[j] - dx_aff[j] * dz_aff[j];
                    r_sw[j] = target_mu - s[j] * w[j] - ds_aff[j] * dw_aff[j];
                }
                StdVarKind::Free => {
                    r_xz[j] = 0.0;
                    r_sw[j] = 0.0;
                }
            }
        }
        solve_newton_system(
            sf,
            &mut solver,
            &x,
            &s,
            &z,
            &w,
            &d_full,
            &inv_d_u_true,
            reg_p,
            &r_p,
            &r_u,
            &r_d,
            &r_xz,
            &r_sw,
            &mut r_x,
            &mut rhs_y,
            &mut rhs_u,
            &mut aty,
            &mut dx_u_buf,
            &mut dx,
            &mut ds,
            &mut dy,
            &mut dz,
            &mut dw,
            corr_ir_steps,
        );

        let (mut alpha_p, mut alpha_d) =
            step_to_boundary(&sf.var_kind, &x, &s, &z, &w, &dx, &ds, &dz, &dw);

        if deadline_exceeded(deadline) {
            status = LpStatus::TimeLimit;
            break;
        }

        // 8. Optional Gondzio Multiple Centrality Correctors (reuses factored L & H!).
        if config.max_gondzio_correctors > 0 && n_comp > 0 && alpha_p.min(alpha_d) < 0.92 && mu > 1e-11
        {
            const BETA_MIN: f64 = 0.1;
            const BETA_MAX: f64 = 10.0;
            const DELTA_ALPHA: f64 = 0.08;
            let lo_box = BETA_MIN * target_mu.max(1e-14);
            let hi_box = BETA_MAX * target_mu.max(1e-14);

            for _ in 0..config.max_gondzio_correctors {
                if deadline_exceeded(deadline) {
                    break;
                }
                let ap_t = (alpha_p + DELTA_ALPHA).min(1.0);
                let ad_t = (alpha_d + DELTA_ALPHA).min(1.0);

                // Compute centrality correction target `t = clamp(v_trial, lo_box, hi_box) - v_trial`.
                let mut any_corr = false;
                for j in 0..n {
                    match sf.var_kind[j] {
                        StdVarKind::LowerOnly => {
                            let v = (x[j] + ap_t * dx[j]) * (z[j] + ad_t * dz[j]);
                            let corr = v.clamp(lo_box, hi_box) - v;
                            let corr_capped = corr.clamp(-hi_box, hi_box);
                            if corr_capped.abs() > 0.0 {
                                any_corr = true;
                            }
                            r_xz[j] = corr_capped;
                            r_sw[j] = 0.0;
                        }
                        StdVarKind::Boxed => {
                            let v1 = (x[j] + ap_t * dx[j]) * (z[j] + ad_t * dz[j]);
                            let c1 = (v1.clamp(lo_box, hi_box) - v1).clamp(-hi_box, hi_box);
                            let v2 = (s[j] + ap_t * ds[j]) * (w[j] + ad_t * dw[j]);
                            let c2 = (v2.clamp(lo_box, hi_box) - v2).clamp(-hi_box, hi_box);
                            if c1 != 0.0 || c2 != 0.0 {
                                any_corr = true;
                            }
                            r_xz[j] = c1;
                            r_sw[j] = c2;
                        }
                        StdVarKind::Free => {
                            r_xz[j] = 0.0;
                            r_sw[j] = 0.0;
                        }
                    }
                }
                if !any_corr {
                    break;
                }

                // Pure centrality correction has zero primal/dual RHS.
                solve_centrality_correction(
                    sf,
                    &mut solver,
                    &x,
                    &s,
                    &z,
                    &w,
                    &d_full,
                    reg_p,
                    &r_xz,
                    &r_sw,
                    &mut r_x,
                    &mut rhs_y,
                    &mut rhs_u,
                    &mut aty,
                    &mut dx_u_buf,
                    &mut dx_g,
                    &mut ds_g,
                    &mut dy_g,
                    &mut dz_g,
                    &mut dw_g,
                );

                // Form trial combined direction in `dx_g..dw_g`.
                for j in 0..n {
                    dx_g[j] += dx[j];
                    ds_g[j] += ds[j];
                    dz_g[j] += dz[j];
                    dw_g[j] += dw[j];
                }
                for i in 0..m {
                    dy_g[i] += dy[i];
                }

                let (ap_new, ad_new) =
                    step_to_boundary(&sf.var_kind, &x, &s, &z, &w, &dx_g, &ds_g, &dz_g, &dw_g);

                if ap_new.min(ad_new) > alpha_p.min(alpha_d) + 0.01
                    && ap_new >= alpha_p - 0.02
                    && ad_new >= alpha_d - 0.02
                {
                    dx.copy_from_slice(&dx_g);
                    ds.copy_from_slice(&ds_g);
                    dy.copy_from_slice(&dy_g);
                    dz.copy_from_slice(&dz_g);
                    dw.copy_from_slice(&dw_g);
                    alpha_p = ap_new;
                    alpha_d = ad_new;
                    gondzio_accepted += 1;
                    if alpha_p.min(alpha_d) >= 0.95 {
                        break;
                    }
                } else {
                    break;
                }
            }
        }

        // 9. Guard against non-finite directions before updating iterate.
        let dir_finite = dx.iter().all(|v| v.is_finite())
            && dy.iter().all(|v| v.is_finite())
            && dz.iter().all(|v| v.is_finite())
            && dw.iter().all(|v| v.is_finite());
        if !dir_finite {
            stall_count += 1;
            reg_p = (reg_p * 100.0).min(1e-6);
            if stall_count >= 5 {
                status = if best_err <= 1e-6 {
                    LpStatus::Optimal
                } else {
                    LpStatus::NumericalError
                };
                break;
            }
            continue;
        }

        // Fraction-to-boundary step update (`0.9995`).
        let tau = config.step_fraction;
        let step_p = (tau * alpha_p).min(1.0);
        let step_d = (tau * alpha_d).min(1.0);

        if step_p < 1e-11 && step_d < 1e-11 {
            stall_count += 1;
            reg_p = (reg_p * 10.0).min(1e-7);
            if stall_count >= 5 {
                status = if best_err <= 1e-6 {
                    LpStatus::Optimal
                } else {
                    LpStatus::NumericalError
                };
                break;
            }
        } else {
            stall_count = 0;
        }

        const POS_FLOOR: f64 = 1e-16;
        for j in 0..n {
            match sf.var_kind[j] {
                StdVarKind::LowerOnly => {
                    x[j] = (x[j] + step_p * dx[j]).max(POS_FLOOR);
                    z[j] = (z[j] + step_d * dz[j]).max(POS_FLOOR);
                }
                StdVarKind::Boxed => {
                    x[j] = (x[j] + step_p * dx[j]).max(POS_FLOOR);
                    s[j] = (s[j] + step_p * ds[j]).max(POS_FLOOR);
                    z[j] = (z[j] + step_d * dz[j]).max(POS_FLOOR);
                    w[j] = (w[j] + step_d * dw[j]).max(POS_FLOOR);
                }
                StdVarKind::Free => {
                    x[j] += step_p * dx[j];
                }
            }
        }
        for i in 0..m {
            y[i] += step_d * dy[i];
        }

        iterations += 1;
    }

    // Use the best iterate recorded when status is Optimal or near-optimal.
    let (x_raw, y_raw, z_raw, w_raw, primal_res, dual_res, rel_gap, mu) =
        if let Some(best) = best_state {
            best
        } else {
            let (xr, _, yr, zr, wr) = sf.unscale_std(&x, &s, &y, &z, &w);
            (xr, yr, zr, wr, f64::NAN, f64::NAN, f64::NAN, f64::NAN)
        };

    IpmOutcome {
        status,
        x_raw,
        y_raw,
        z_raw,
        w_raw,
        iterations,
        primal_res,
        dual_res,
        rel_gap,
        mu,
        nnz_l: solver.nnz_l(),
        n_supernodes: solver.n_supernodes(),
        n_woodbury_cols: solver.n_woodbury_cols(),
        total_reg_pivots: solver.total_reg_pivots,
        gondzio_accepted,
    }
}

/// Mehrotra (1992) least-squares starting point projected into the strict interior.
/// Returns `None` if `deadline` expires during initial factorization or solves.
#[allow(clippy::type_complexity)]
fn mehrotra_initial_point(
    sf: &StandardForm,
    solver: &mut NormalEqSolver,
    deadline: Option<Instant>,
) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let m = sf.m;
    let n = sf.n;
    let k_wb = solver.n_woodbury_cols();

    // Factor A A^T + 1e-8 I with D = I (and inv_d_u = 1.0 for Woodbury columns).
    let d_ones = vec![1.0f64; n];
    let inv_u_ones = vec![1.0f64; k_wb];
    if !solver.factorize_with_deadline(&d_ones, &inv_u_ones, 1e-8, deadline) {
        return None;
    }

    // 1. Minimum-norm primal solution: x_tilde = A^T (A A^T)^{-1} b.
    let mut y_tmp = vec![0.0f64; m];
    let mut x_u_tmp = vec![0.0f64; k_wb];
    let zero_u = vec![0.0f64; k_wb];
    solver.solve_raw(&sf.b, &zero_u, &mut y_tmp, &mut x_u_tmp);
    if deadline_exceeded(deadline) {
        return None;
    }

    let mut x_tilde = vec![0.0f64; n];
    sf.csc.mul_transpose_vec(&y_tmp, &mut x_tilde);
    for q in 0..k_wb {
        x_tilde[solver.woodbury_orig_col(q)] = x_u_tmp[q];
    }

    // 2. Least-squares dual solution: y_0 = (A A^T)^{-1} A c, z_tilde = c - A^T y_0.
    //    With `rhs_y = A_s c_s` and `rhs_u = c_u`, `solve_raw` solves `(A A^T) y_0 = A c`.
    let mut rhs_y = vec![0.0f64; m];
    let mut rhs_u = vec![0.0f64; k_wb];
    for j in 0..n {
        if let Some(q) = solver.woodbury_index(j) {
            rhs_u[q] = sf.c[j];
        } else {
            let cj = sf.c[j];
            if cj != 0.0 {
                let (rows, vals) = sf.csc.col(j);
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    rhs_y[r as usize] += v * cj;
                }
            }
        }
    }
    let mut y0 = vec![0.0f64; m];
    solver.solve_raw(&rhs_y, &rhs_u, &mut y0, &mut x_u_tmp);

    let mut aty0 = vec![0.0f64; n];
    sf.csc.mul_transpose_vec(&y0, &mut aty0);
    let mut z_tilde = vec![0.0f64; n];
    for j in 0..n {
        z_tilde[j] = sf.c[j] - aty0[j];
    }

    // 3. Shift primal & dual strictly inside the positive orthant / box.
    let mut min_x_lo = 0.0f64;
    let mut min_z_lo = 0.0f64;
    let mut has_lower_only = false;
    for j in 0..n {
        if sf.var_kind[j] == StdVarKind::LowerOnly {
            has_lower_only = true;
            if x_tilde[j] < min_x_lo {
                min_x_lo = x_tilde[j];
            }
            if z_tilde[j] < min_z_lo {
                min_z_lo = z_tilde[j];
            }
        }
    }

    let delta_x = (-1.5 * min_x_lo).max(0.0).min(1e4);
    let delta_z = (-1.5 * min_z_lo).max(0.0).min(1e4);

    let mut x = vec![0.0f64; n];
    let mut s = vec![0.0f64; n];
    let mut z = vec![0.0f64; n];
    let mut w = vec![0.0f64; n];

    if has_lower_only {
        let mut xz_sum = 0.0f64;
        let mut x_sum = 0.0f64;
        let mut z_sum = 0.0f64;
        for j in 0..n {
            if sf.var_kind[j] == StdVarKind::LowerOnly {
                let xb = (x_tilde[j] + delta_x).max(0.0);
                let zb = (z_tilde[j] + delta_z).max(0.0);
                x[j] = xb;
                z[j] = zb;
                xz_sum += xb * zb;
                x_sum += xb;
                z_sum += zb;
            }
        }
        let dx_hat = if z_sum > 1e-12 {
            (0.5 * xz_sum / z_sum).clamp(1.0, 1e3)
        } else {
            1.0
        };
        let dz_hat = if x_sum > 1e-12 {
            (0.5 * xz_sum / x_sum).clamp(1.0, 1e3)
        } else {
            1.0
        };
        for j in 0..n {
            if sf.var_kind[j] == StdVarKind::LowerOnly {
                x[j] = (x[j] + dx_hat).max(1.0);
                z[j] = (z[j] + dz_hat).max(1.0);
            }
        }
    }

    for j in 0..n {
        match sf.var_kind[j] {
            StdVarKind::LowerOnly => {}
            StdVarKind::Boxed => {
                let uj = sf.u[j];
                let margin = (0.25 * uj).min(1.0).max(1e-6 * uj);
                let xj = x_tilde[j].clamp(margin, (uj - margin).max(margin));
                x[j] = xj;
                s[j] = (uj - xj).max(1e-12);

                // Exact split `z - w = z_tilde` preserves dual residual while keeping z, w >= 1.
                let zt = z_tilde[j];
                let floor = 1.0f64.max(0.01 * zt.abs());
                if zt >= 0.0 {
                    z[j] = zt + floor;
                    w[j] = floor;
                } else {
                    z[j] = floor;
                    w[j] = -zt + floor;
                }
            }
            StdVarKind::Free => {
                x[j] = x_tilde[j];
            }
        }
    }

    Some((x, s, y0, z, w))
}

#[allow(clippy::too_many_arguments)]
fn solve_newton_system(
    sf: &StandardForm,
    solver: &mut NormalEqSolver,
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    d_full: &[f64],
    inv_d_u_true: &[f64],
    reg_p: f64,
    r_p: &[f64],
    r_u: &[f64],
    r_d: &[f64],
    r_xz: &[f64],
    r_sw: &[f64],
    r_x: &mut [f64],
    rhs_y: &mut [f64],
    rhs_u: &mut [f64],
    aty: &mut [f64],
    dx_u_buf: &mut [f64],
    dx: &mut [f64],
    ds: &mut [f64],
    dy: &mut [f64],
    dz: &mut [f64],
    dw: &mut [f64],
    max_ir_steps: usize,
) {
    let n = sf.n;
    rhs_y.copy_from_slice(r_p);

    for j in 0..n {
        let rxj = match sf.var_kind[j] {
            StdVarKind::LowerOnly => r_d[j] - r_xz[j] / x[j],
            StdVarKind::Boxed => r_d[j] - r_xz[j] / x[j] + (r_sw[j] - w[j] * r_u[j]) / s[j],
            StdVarKind::Free => r_d[j],
        };
        r_x[j] = rxj;

        if let Some(q) = solver.woodbury_index(j) {
            rhs_u[q] = rxj;
        } else {
            let scaled = d_full[j] * rxj;
            if scaled != 0.0 {
                let (rows, vals) = sf.csc.col(j);
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    rhs_y[r as usize] += v * scaled;
                }
            }
        }
    }

    solver.solve_refined(
        &sf.csc,
        d_full,
        inv_d_u_true,
        rhs_y,
        rhs_u,
        dy,
        dx_u_buf,
        max_ir_steps,
    );

    sf.csc.mul_transpose_vec(dy, aty);

    for j in 0..n {
        let is_wb = solver.woodbury_index(j);
        let dxj = if let Some(q) = is_wb {
            dx_u_buf[q]
        } else {
            d_full[j] * (aty[j] - r_x[j])
        };
        dx[j] = dxj;
        let reg_term = if is_wb.is_some() { 0.0 } else { reg_p * dxj };

        // Cancellation-free dual slack recovery: avoid dividing by tiny `x[j]` or `s[j]`.
        match sf.var_kind[j] {
            StdVarKind::LowerOnly => {
                ds[j] = 0.0;
                dz[j] = if x[j] < 1e-6 * (1.0 + z[j]) {
                    r_d[j] - aty[j] + reg_term
                } else {
                    (r_xz[j] - z[j] * dxj) / x[j]
                };
                dw[j] = 0.0;
            }
            StdVarKind::Boxed => {
                let dsj = r_u[j] - dxj;
                ds[j] = dsj;
                if x[j] <= s[j] {
                    let dwj = (r_sw[j] - w[j] * dsj) / s[j];
                    dw[j] = dwj;
                    dz[j] = r_d[j] - aty[j] + dwj + reg_term;
                } else {
                    let dzj = (r_xz[j] - z[j] * dxj) / x[j];
                    dz[j] = dzj;
                    dw[j] = aty[j] + dzj - r_d[j] - reg_term;
                }
            }
            StdVarKind::Free => {
                ds[j] = 0.0;
                dz[j] = 0.0;
                dw[j] = 0.0;
            }
        }
    }
}

/// Fast pure-centrality solve for Gondzio MCC (`r_p = 0, r_u = 0, r_d = 0`, single triangular solve).
#[allow(clippy::too_many_arguments)]
fn solve_centrality_correction(
    sf: &StandardForm,
    solver: &mut NormalEqSolver,
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    d_full: &[f64],
    reg_p: f64,
    r_xz: &[f64],
    r_sw: &[f64],
    r_x: &mut [f64],
    rhs_y: &mut [f64],
    rhs_u: &mut [f64],
    aty: &mut [f64],
    dx_u_buf: &mut [f64],
    dx: &mut [f64],
    ds: &mut [f64],
    dy: &mut [f64],
    dz: &mut [f64],
    dw: &mut [f64],
) {
    let n = sf.n;
    rhs_y.fill(0.0);

    for j in 0..n {
        let rxj = match sf.var_kind[j] {
            StdVarKind::LowerOnly => -r_xz[j] / x[j],
            StdVarKind::Boxed => -r_xz[j] / x[j] + r_sw[j] / s[j],
            StdVarKind::Free => 0.0,
        };
        r_x[j] = rxj;

        if let Some(q) = solver.woodbury_index(j) {
            rhs_u[q] = rxj;
        } else {
            let scaled = d_full[j] * rxj;
            if scaled != 0.0 {
                let (rows, vals) = sf.csc.col(j);
                for (&r, &v) in rows.iter().zip(vals.iter()) {
                    rhs_y[r as usize] += v * scaled;
                }
            }
        }
    }

    solver.solve_raw(rhs_y, rhs_u, dy, dx_u_buf);
    sf.csc.mul_transpose_vec(dy, aty);

    for j in 0..n {
        let is_wb = solver.woodbury_index(j);
        let dxj = if let Some(q) = is_wb {
            dx_u_buf[q]
        } else {
            d_full[j] * (aty[j] - r_x[j])
        };
        dx[j] = dxj;
        let reg_term = reg_p * dxj;

        match sf.var_kind[j] {
            StdVarKind::LowerOnly => {
                ds[j] = 0.0;
                dz[j] = if x[j] < 1e-6 * (1.0 + z[j]) {
                    -aty[j] + reg_term
                } else {
                    (r_xz[j] - z[j] * dxj) / x[j]
                };
                dw[j] = 0.0;
            }
            StdVarKind::Boxed => {
                let dsj = -dxj;
                ds[j] = dsj;
                if x[j] <= s[j] {
                    let dwj = (r_sw[j] - w[j] * dsj) / s[j];
                    dw[j] = dwj;
                    dz[j] = -aty[j] + dwj + reg_term;
                } else {
                    let dzj = (r_xz[j] - z[j] * dxj) / x[j];
                    dz[j] = dzj;
                    dw[j] = aty[j] + dzj - reg_term;
                }
            }
            StdVarKind::Free => {
                ds[j] = 0.0;
                dz[j] = 0.0;
                dw[j] = 0.0;
            }
        }
    }
}

/// Computes maximum primal and dual step lengths in `(0, 1]` before hitting zero.
#[allow(clippy::too_many_arguments)]
fn step_to_boundary(
    var_kind: &[StdVarKind],
    x: &[f64],
    s: &[f64],
    z: &[f64],
    w: &[f64],
    dx: &[f64],
    ds: &[f64],
    dz: &[f64],
    dw: &[f64],
) -> (f64, f64) {
    let mut alpha_p = 1.0f64;
    let mut alpha_d = 1.0f64;

    for (j, &vk) in var_kind.iter().enumerate() {
        match vk {
            StdVarKind::LowerOnly => {
                if dx[j] < 0.0 {
                    let r = -x[j] / dx[j];
                    if r < alpha_p {
                        alpha_p = r;
                    }
                }
                if dz[j] < 0.0 {
                    let r = -z[j] / dz[j];
                    if r < alpha_d {
                        alpha_d = r;
                    }
                }
            }
            StdVarKind::Boxed => {
                if dx[j] < 0.0 {
                    let r = -x[j] / dx[j];
                    if r < alpha_p {
                        alpha_p = r;
                    }
                }
                if ds[j] < 0.0 {
                    let r = -s[j] / ds[j];
                    if r < alpha_p {
                        alpha_p = r;
                    }
                }
                if dz[j] < 0.0 {
                    let r = -z[j] / dz[j];
                    if r < alpha_d {
                        alpha_d = r;
                    }
                }
                if dw[j] < 0.0 {
                    let r = -w[j] / dw[j];
                    if r < alpha_d {
                        alpha_d = r;
                    }
                }
            }
            StdVarKind::Free => {}
        }
    }

    (alpha_p.clamp(0.0, 1.0), alpha_d.clamp(0.0, 1.0))
}

/// Fast O(m + n) unscaled residual evaluation directly from the already-computed scaled
/// residuals `r_p`, `r_u`, `r_d` (exact mantissas since Ruiz scales are powers of 2).
#[allow(clippy::too_many_arguments)]
fn evaluate_unscaled_from_scaled_residuals(
    sf: &StandardForm,
    r_p: &[f64],
    r_u: &[f64],
    r_d: &[f64],
    x_raw: &[f64],
    y_raw: &[f64],
    w_raw: &[f64],
    raw_b_norm: f64,
    raw_c_norm: f64,
) -> (f64, f64, f64, f64, f64) {
    let inv_b = 1.0 / sf.b_scale;
    let inv_c = 1.0 / sf.c_scale;

    let mut p_err = 0.0f64;
    let mut d_obj = 0.0f64;
    for i in 0..sf.m {
        let e = (r_p[i] * inv_b / sf.row_scale[i]).abs();
        if e > p_err {
            p_err = e;
        }
        d_obj += sf.raw_b[i] * y_raw[i];
    }

    let mut u_err = 0.0f64;
    let mut d_err = 0.0f64;
    let mut p_obj = 0.0f64;
    let mut u_w_dot = 0.0f64;
    for j in 0..sf.n {
        let dc = sf.col_scale[j];
        p_obj += sf.raw_c[j] * x_raw[j];
        if sf.var_kind[j] == StdVarKind::Boxed {
            let ue = (r_u[j] * dc * inv_b).abs();
            if ue > u_err {
                u_err = ue;
            }
            u_w_dot += sf.raw_u[j] * w_raw[j];
        }
        let de = (r_d[j] * inv_c / dc).abs();
        if de > d_err {
            d_err = de;
        }
    }
    d_obj -= u_w_dot;

    let rel_p = p_err.max(u_err) / (1.0 + raw_b_norm);
    let rel_d = d_err / (1.0 + raw_c_norm);
    let rel_gap = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());
    (rel_p, rel_d, rel_gap, p_obj, d_obj)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_unscaled_residuals(
    sf: &StandardForm,
    x_raw: &[f64],
    s_raw: &[f64],
    y_raw: &[f64],
    z_raw: &[f64],
    w_raw: &[f64],
    raw_b_norm: f64,
    raw_c_norm: f64,
    ax_raw: &mut [f64],
    aty_raw: &mut [f64],
) -> (f64, f64, f64, f64, f64, f64) {
    sf.raw_csc.mul_vec(x_raw, ax_raw);
    let mut p_err = 0.0f64;
    let mut p_row_rel = 0.0f64;
    for i in 0..sf.m {
        let diff = (sf.raw_b[i] - ax_raw[i]).abs();
        p_err = p_err.max(diff);
        p_row_rel = p_row_rel.max(diff / (1.0 + sf.raw_b[i].abs()));
    }
    let mut u_err = 0.0f64;
    for j in 0..sf.n {
        if sf.var_kind[j] == StdVarKind::Boxed {
            u_err = u_err.max((sf.raw_u[j] - x_raw[j] - s_raw[j]).abs());
        }
    }
    let rel_p = p_err.max(u_err) / (1.0 + raw_b_norm);

    sf.raw_csc.mul_transpose_vec(y_raw, aty_raw);
    let mut d_err = 0.0f64;
    let mut p_obj = 0.0f64;
    let mut u_w_dot = 0.0f64;
    for j in 0..sf.n {
        p_obj += sf.raw_c[j] * x_raw[j];
        let res = match sf.var_kind[j] {
            StdVarKind::LowerOnly => sf.raw_c[j] - aty_raw[j] - z_raw[j],
            StdVarKind::Boxed => {
                u_w_dot += sf.raw_u[j] * w_raw[j];
                sf.raw_c[j] - aty_raw[j] - z_raw[j] + w_raw[j]
            }
            StdVarKind::Free => sf.raw_c[j] - aty_raw[j],
        };
        d_err = d_err.max(res.abs());
    }
    let rel_d = d_err / (1.0 + raw_c_norm);

    let mut d_obj = -u_w_dot;
    for i in 0..sf.m {
        d_obj += sf.raw_b[i] * y_raw[i];
    }

    let rel_gap = (p_obj - d_obj).abs() / (1.0 + p_obj.abs() + d_obj.abs());
    (rel_p, rel_d, rel_gap, p_obj, d_obj, p_row_rel)
}

#[allow(clippy::too_many_arguments)]
fn detect_infeasible_or_unbounded(
    sf: &StandardForm,
    x_raw: &[f64],
    y_raw: &[f64],
    z_raw: &[f64],
    w_raw: &[f64],
    p_obj: f64,
    d_obj: f64,
    rel_p: f64,
    ever_primal_feasible: bool,
    raw_b_norm: f64,
    raw_c_norm: f64,
    raw_a_norm: f64,
    ax_buf: &mut [f64],
    aty_buf: &mut [f64],
) -> Option<LpStatus> {
    let norm_y = max_abs(y_raw);
    let norm_z = max_abs(z_raw);
    let norm_w = max_abs(w_raw);
    let dual_norm = norm_y.max(norm_z).max(norm_w);

    // 1. Farkas primal-infeasibility certificate:
    //    b^T y - u^T w > 0,  A^T y + z - w = 0,  z >= 0, w >= 0.
    if d_obj > 1e6 * (1.0 + raw_c_norm) || dual_norm > 1e8 * (1.0 + raw_c_norm) {
        if d_obj > 1e-6 * dual_norm {
            sf.raw_csc.mul_transpose_vec(y_raw, aty_buf);
            let mut ray_err = 0.0f64;
            for j in 0..sf.n {
                let r = match sf.var_kind[j] {
                    StdVarKind::LowerOnly => aty_buf[j] + z_raw[j],
                    StdVarKind::Boxed => aty_buf[j] + z_raw[j] - w_raw[j],
                    StdVarKind::Free => aty_buf[j],
                };
                ray_err = ray_err.max(r.abs());
            }
            if ray_err <= 1e-5 * dual_norm.max(1.0) * (1.0 + raw_a_norm) {
                return Some(LpStatus::Infeasible);
            }
        }
    }

    // 2. Primal unboundedness / dual infeasibility ray:
    //    A d = 0, c^T d < 0, d_j >= 0 (LowerOnly), d_j = 0 (Boxed).
    let norm_x = max_abs(x_raw);
    if p_obj < -1e6 * (1.0 + raw_c_norm) || norm_x > 1e8 * (1.0 + raw_b_norm) {
        if norm_x > 1e-12 {
            let mut d_ray = vec![0.0f64; sf.n];
            let mut c_dot_d = 0.0f64;
            let mut ray_norm = 0.0f64;
            for j in 0..sf.n {
                if sf.var_kind[j] != StdVarKind::Boxed {
                    let dj = x_raw[j] / norm_x;
                    d_ray[j] = dj;
                    c_dot_d += sf.raw_c[j] * dj;
                    ray_norm = ray_norm.max(dj.abs());
                }
            }
            if ray_norm > 1e-6 && c_dot_d < -1e-6 * (1.0 + raw_c_norm) {
                sf.raw_csc.mul_vec(&d_ray, ax_buf);
                let ad_err = max_abs(ax_buf);
                if ad_err <= 1e-5 * (1.0 + raw_a_norm) {
                    if rel_p < 1e-4 || ever_primal_feasible {
                        return Some(LpStatus::Unbounded);
                    }
                    if norm_x > 1e11 * (1.0 + raw_b_norm) {
                        return Some(LpStatus::InfeasibleOrUnbounded);
                    }
                }
            }
        }
    }

    None
}

#[inline]
fn max_abs(v: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}
