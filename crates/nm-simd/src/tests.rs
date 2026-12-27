use crate::*;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
    fn next_f64_pos(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        u + 1e-3
    }
}

const EDGE_LENGTHS: &[usize] = &[0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1025];

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    let scale = expected.abs().max(actual.abs()).max(1.0);
    assert!(
        diff <= tol * scale,
        "{ctx}: actual={actual:.17e}, expected={expected:.17e}, diff={diff:.3e}, bound={:.3e}",
        tol * scale
    );
}

#[test]
fn detects_simd_level() {
    let level = detected_level();
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            assert_eq!(level, SimdLevel::Avx512);
        }
    }
    assert!(!active_backend_name().is_empty());
}

#[test]
fn test_dot_f64_all_backends() {
    let mut rng = SplitMix64::new(0x1111_2222);
    for &n in EDGE_LENGTHS {
        let a: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 10.0).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 10.0).collect();
        let ref_val = scalar::dot_f64(&a, &b);
        let disp_val = dot_f64(&a, &b);
        assert_close(disp_val, ref_val, 1e-13, &format!("dot_f64 dispatch n={n}"));

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let v = unsafe { avx2::dot_f64(&a, &b) };
                assert_close(v, ref_val, 1e-13, &format!("dot_f64 avx2 n={n}"));
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let v = unsafe { avx512::dot_f64(&a, &b) };
                assert_close(v, ref_val, 1e-13, &format!("dot_f64 avx512 n={n}"));
            }
        }
    }
}

#[test]
fn test_axpy_f64_all_backends() {
    let mut rng = SplitMix64::new(0x3333_4444);
    for &n in EDGE_LENGTHS {
        let x: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 5.0).collect();
        let y0: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 5.0).collect();
        let alpha = -2.345_678_9;

        let mut y_ref = y0.clone();
        scalar::axpy_f64(alpha, &x, &mut y_ref);

        let mut y_disp = y0.clone();
        axpy_f64(alpha, &x, &mut y_disp);
        for i in 0..n {
            assert_close(y_disp[i], y_ref[i], 1e-14, &format!("axpy dispatch n={n} i={i}"));
        }

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut y2 = y0.clone();
                unsafe { avx2::axpy_f64(alpha, &x, &mut y2) };
                for i in 0..n {
                    assert_close(y2[i], y_ref[i], 1e-14, &format!("axpy avx2 n={n} i={i}"));
                }
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut y5 = y0.clone();
                unsafe { avx512::axpy_f64(alpha, &x, &mut y5) };
                for i in 0..n {
                    assert_close(y5[i], y_ref[i], 1e-14, &format!("axpy avx512 n={n} i={i}"));
                }
            }
        }
    }
}

#[test]
fn test_sparse_dot_all_backends() {
    let mut rng = SplitMix64::new(0x5555_6666);
    let dense_len = 2048usize;
    let dense: Vec<f64> = (0..dense_len).map(|_| rng.next_f64_signed() * 8.0).collect();

    for &nnz in EDGE_LENGTHS {
        let indices: Vec<u32> = (0..nnz)
            .map(|_| (rng.next_u64() as usize % dense_len) as u32)
            .collect();
        let values: Vec<f64> = (0..nnz).map(|_| rng.next_f64_signed() * 4.0).collect();

        let ref_val = scalar::sparse_dot_f64(&indices, &values, &dense);
        assert_close(
            sparse_dot_f64(&indices, &values, &dense),
            ref_val,
            1e-13,
            &format!("sparse_dot dispatch nnz={nnz}"),
        );
        assert_close(
            sparse_dot_f64_gather(&indices, &values, &dense),
            ref_val,
            1e-13,
            &format!("sparse_dot gather nnz={nnz}"),
        );
        assert_close(
            sparse_dot_f64_pipelined(&indices, &values, &dense),
            ref_val,
            1e-13,
            &format!("sparse_dot pipelined nnz={nnz}"),
        );

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            let v = unsafe { avx512::sparse_dot_f64_unrolled(&indices, &values, &dense) };
            assert_close(v, ref_val, 1e-13, &format!("sparse_dot avx512 unrolled nnz={nnz}"));
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            let v = unsafe { avx2::sparse_dot_f64(&indices, &values, &dense) };
            assert_close(v, ref_val, 1e-13, &format!("sparse_dot avx2 nnz={nnz}"));
        }
    }
}

#[test]
#[should_panic]
fn test_sparse_dot_gather_oob_panics() {
    let dense = vec![1.0; 10];
    let indices = vec![0, 1, 2, 3, 4, 5, 6, 10];
    let values = vec![1.0; 8];
    let _ = sparse_dot_f64_gather(&indices, &values, &dense);
}

#[test]
fn test_price_dual_steepest_all_backends() {
    let mut rng = SplitMix64::new(0x7777_8888);
    let tol = 1e-7;

    for &n in EDGE_LENGTHS {
        for mode in 0..4 {
            let mut primal = Vec::with_capacity(n);
            let mut lower = Vec::with_capacity(n);
            let mut upper = Vec::with_capacity(n);
            let mut weights = Vec::with_capacity(n);

            for i in 0..n {
                let lo = if i % 7 == 0 {
                    f64::NEG_INFINITY
                } else {
                    -2.0 + rng.next_f64_signed()
                };
                let hi = if i % 11 == 0 {
                    f64::INFINITY
                } else {
                    2.0 + rng.next_f64_signed()
                };
                let x = match mode {
                    0 => 0.0, // all feasible
                    1 => {
                        // ~10% infeasible
                        if i % 10 == 3 {
                            if lo.is_finite() { lo - rng.next_f64_pos() } else { 0.0 }
                        } else if i % 13 == 5 {
                            if hi.is_finite() { hi + rng.next_f64_pos() } else { 0.0 }
                        } else {
                            0.0
                        }
                    }
                    2 => {
                        // heavily infeasible
                        if i % 2 == 0 && lo.is_finite() {
                            lo - rng.next_f64_pos() * 5.0
                        } else if hi.is_finite() {
                            hi + rng.next_f64_pos() * 5.0
                        } else {
                            0.0
                        }
                    }
                    _ => {
                        // exact ties test
                        if lo.is_finite() && (i == 0 || i == n.saturating_sub(1) || i % 9 == 0) {
                            lo - 1.5
                        } else {
                            0.0
                        }
                    }
                };
                let w = if mode == 3 {
                    2.0
                } else if i % 29 == 0 {
                    0.0 // tests WEIGHT_FLOOR clamping
                } else {
                    rng.next_f64_pos() * 10.0
                };
                primal.push(x);
                lower.push(lo);
                upper.push(hi);
                weights.push(w);
            }

            let ref_res = scalar::price_dual_steepest(&primal, &lower, &upper, &weights, tol);
            let disp_res = price_dual_steepest(&primal, &lower, &upper, &weights, tol);
            assert_eq!(disp_res, ref_res, "price_dual_steepest dispatch n={n} mode={mode}");

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let r2 = unsafe {
                        avx2::price_dual_steepest(&primal, &lower, &upper, &weights, tol)
                    };
                    assert_eq!(r2, ref_res, "price_dual_steepest avx2 n={n} mode={mode}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let r5 = unsafe {
                        avx512::price_dual_steepest(&primal, &lower, &upper, &weights, tol)
                    };
                    assert_eq!(r5, ref_res, "price_dual_steepest avx512 n={n} mode={mode}");
                }
            }
        }
    }
}

#[test]
fn test_ratio_test_dense_and_sparse_all_backends() {
    let mut rng = SplitMix64::new(0x9999_AAAA);
    let piv_tol = 1e-7;
    let dual_tol = 1e-7;

    for &n in EDGE_LENGTHS {
        for mode in 0..3 {
            let mut rc = Vec::with_capacity(n);
            let mut alpha = Vec::with_capacity(n);
            let mut flags = Vec::with_capacity(n);

            for i in 0..n {
                let f = match mode {
                    0 => FLAG_NONE, // no eligible vars
                    1 => match i % 5 {
                        0 => FLAG_NONE,
                        1 | 2 => FLAG_AT_LOWER,
                        3 => FLAG_AT_UPPER,
                        _ => FLAG_FREE,
                    },
                    _ => FLAG_FREE,
                };
                let d = match f {
                    FLAG_AT_LOWER => rng.next_f64_pos() * 2.0 - 1e-8,
                    FLAG_AT_UPPER => -(rng.next_f64_pos() * 2.0 - 1e-8),
                    _ => rng.next_f64_signed() * 0.5,
                };
                let a = if i % 4 == 0 {
                    rng.next_f64_signed() * 1e-9 // below piv_tol
                } else {
                    rng.next_f64_signed() * 3.0
                };
                rc.push(d);
                alpha.push(a);
                flags.push(f);
            }

            let ref_res = scalar::ratio_test_dense(&rc, &alpha, &flags, piv_tol, dual_tol);
            let disp_res = ratio_test_dense(&rc, &alpha, &flags, piv_tol, dual_tol);
            assert_eq!(disp_res, ref_res, "ratio_test_dense dispatch n={n} mode={mode}");

            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    let r2 = unsafe {
                        avx2::ratio_test_dense(&rc, &alpha, &flags, piv_tol, dual_tol)
                    };
                    assert_eq!(r2, ref_res, "ratio_test_dense avx2 n={n} mode={mode}");
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    let r5 = unsafe {
                        avx512::ratio_test_dense(&rc, &alpha, &flags, piv_tol, dual_tol)
                    };
                    assert_eq!(r5, ref_res, "ratio_test_dense avx512 n={n} mode={mode}");
                }
            }

            // Build sparse representation of all entries and check sparse == dense
            let indices: Vec<u32> = (0..n as u32).collect();
            let sp_ref =
                scalar::ratio_test_sparse(&indices, &alpha, &rc, &flags, piv_tol, dual_tol);
            let sp_disp = ratio_test_sparse(&indices, &alpha, &rc, &flags, piv_tol, dual_tol);
            assert_eq!(sp_ref, ref_res, "ratio_test_sparse scalar vs dense n={n} mode={mode}");
            assert_eq!(sp_disp, ref_res, "ratio_test_sparse dispatch n={n} mode={mode}");
        }
    }
}

#[test]
fn test_primal_ratio_test_all_backends() {
    let mut rng = SplitMix64::new(0xBBBB_CCCC);
    let piv_tol = 1e-7;
    let feas_tol = 1e-7;

    for &n in EDGE_LENGTHS {
        let mut primal = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        let mut dir = Vec::with_capacity(n);

        for i in 0..n {
            let lo = if i % 6 == 0 {
                f64::NEG_INFINITY
            } else {
                -1.0 - rng.next_f64_pos()
            };
            let hi = if i % 7 == 0 {
                f64::INFINITY
            } else {
                1.0 + rng.next_f64_pos()
            };
            let x = rng.next_f64_signed() * 0.9;
            let d = if i % 5 == 0 {
                rng.next_f64_signed() * 1e-10
            } else {
                rng.next_f64_signed() * 4.0
            };
            primal.push(x);
            lower.push(lo);
            upper.push(hi);
            dir.push(d);
        }

        let ref_res =
            scalar::primal_ratio_test_dense(&primal, &lower, &upper, &dir, piv_tol, feas_tol);
        let disp_res =
            primal_ratio_test_dense(&primal, &lower, &upper, &dir, piv_tol, feas_tol);
        assert_eq!(disp_res, ref_res, "primal_ratio_test dispatch n={n}");

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                let r2 = unsafe {
                    avx2::primal_ratio_test_dense(&primal, &lower, &upper, &dir, piv_tol, feas_tol)
                };
                assert_eq!(r2, ref_res, "primal_ratio_test avx2 n={n}");
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let r5 = unsafe {
                    avx512::primal_ratio_test_dense(&primal, &lower, &upper, &dir, piv_tol, feas_tol)
                };
                assert_eq!(r5, ref_res, "primal_ratio_test avx512 n={n}");
            }
        }
    }
}

#[test]
fn test_reduced_cost_and_weight_updates_all_backends() {
    let mut rng = SplitMix64::new(0xDDDD_EEEE);

    for &n in EDGE_LENGTHS {
        let rc0: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 10.0).collect();
        let prow: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 3.0).collect();
        let step = 0.4275;

        let mut rc_ref = rc0.clone();
        scalar::update_reduced_costs_dense(&mut rc_ref, &prow, step);
        let mut rc_disp = rc0.clone();
        update_reduced_costs_dense(&mut rc_disp, &prow, step);
        for i in 0..n {
            assert_close(rc_disp[i], rc_ref[i], 1e-14, &format!("rc_dense n={n} i={i}"));
        }

        // Sparse reduced cost update equivalence
        let idxs: Vec<u32> = (0..n as u32).collect();
        let mut rc_sp = rc0.clone();
        update_reduced_costs_sparse(&idxs, &prow, &mut rc_sp, step);
        for i in 0..n {
            assert_close(rc_sp[i], rc_ref[i], 1e-14, &format!("rc_sparse n={n} i={i}"));
        }

        if n == 0 {
            continue;
        }

        let w0: Vec<f64> = (0..n).map(|_| rng.next_f64_pos() * 5.0).collect();
        let tau: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 2.0).collect();
        let acol: Vec<f64> = (0..n).map(|_| rng.next_f64_signed() * 2.0).collect();
        let pivot_row = n / 2;
        let pivot_val = 1.75;
        let rho_norm2 = 3.25;
        let min_w = 1e-4;

        let mut w_ref = w0.clone();
        scalar::update_dse_weights_dense(
            &mut w_ref, &tau, &acol, pivot_row, pivot_val, rho_norm2, min_w,
        );
        let mut w_disp = w0.clone();
        update_dse_weights_dense(
            &mut w_disp, &tau, &acol, pivot_row, pivot_val, rho_norm2, min_w,
        );
        let mut w_sp = w0.clone();
        update_dse_weights_sparse(
            &idxs, &acol, &tau, &mut w_sp, pivot_row, pivot_val, rho_norm2, min_w,
        );

        for i in 0..n {
            assert_close(w_disp[i], w_ref[i], 1e-13, &format!("dse_dense n={n} i={i}"));
            assert_close(w_sp[i], w_ref[i], 1e-13, &format!("dse_sparse n={n} i={i}"));
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            let mut w2 = w0.clone();
            unsafe {
                avx2::update_dse_weights_dense(
                    &mut w2, &tau, &acol, pivot_row, pivot_val, rho_norm2, min_w,
                );
            }
            for i in 0..n {
                assert_close(w2[i], w_ref[i], 1e-13, &format!("dse_avx2 n={n} i={i}"));
            }
        }

        // Devex
        let mut d_ref = w0.clone();
        scalar::update_devex_weights_dense(
            &mut d_ref, &acol, pivot_row, pivot_val, rho_norm2, min_w,
        );
        let mut d_disp = w0.clone();
        update_devex_weights_dense(
            &mut d_disp, &acol, pivot_row, pivot_val, rho_norm2, min_w,
        );
        let mut d_sp = w0.clone();
        update_devex_weights_sparse(
            &idxs, &acol, &mut d_sp, pivot_row, pivot_val, rho_norm2, min_w,
        );
        for i in 0..n {
            assert_close(d_disp[i], d_ref[i], 1e-14, &format!("devex_dense n={n} i={i}"));
            assert_close(d_sp[i], d_ref[i], 1e-14, &format!("devex_sparse n={n} i={i}"));
        }
    }
}

#[test]
fn test_dgemm_microkernel_8x8_all_backends() {
    let mut rng = SplitMix64::new(0xF00D_CAFE);
    for &k in &[0usize, 1, 3, 4, 7, 8, 15, 33, 129] {
        let a_packed: Vec<f64> = (0..k * 8).map(|_| rng.next_f64_signed()).collect();
        let b_packed: Vec<f64> = (0..k * 8).map(|_| rng.next_f64_signed()).collect();
        let ldc = 11usize;
        let c0: Vec<f64> = (0..8 * ldc).map(|_| rng.next_f64_signed()).collect();
        let alpha = -1.25;

        for &beta in &[0.0, 1.0, 0.75] {
            let mut c_ref = c0.clone();
            scalar::dgemm_microkernel_8x8(k, alpha, &a_packed, &b_packed, beta, &mut c_ref, ldc);

            let mut c_disp = c0.clone();
            dgemm_microkernel_8x8(k, alpha, &a_packed, &b_packed, beta, &mut c_disp, ldc);
            for r in 0..8 {
                for j in 0..8 {
                    assert_close(
                        c_disp[r * ldc + j],
                        c_ref[r * ldc + j],
                        1e-13,
                        &format!("8x8 dispatch k={k} beta={beta} ({r},{j})"),
                    );
                }
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut c2 = c0.clone();
                unsafe {
                    avx2::dgemm_microkernel_8x8(
                        k, alpha, &a_packed, &b_packed, beta, &mut c2, ldc,
                    );
                }
                for r in 0..8 {
                    for j in 0..8 {
                        assert_close(
                            c2[r * ldc + j],
                            c_ref[r * ldc + j],
                            1e-13,
                            &format!("8x8 avx2 k={k} beta={beta} ({r},{j})"),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_dgemm_nn_and_dsyrk_lower() {
    let mut rng = SplitMix64::new(0x1234_5678);
    let shapes = [
        (0, 0, 0),
        (1, 1, 1),
        (7, 9, 5),
        (8, 16, 17),
        (8, 24, 19),
        (15, 25, 33),
        (33, 49, 65),
        (70, 73, 210),
    ];

    for &(m, n, k) in &shapes {
        let a: Vec<f64> = (0..m * k).map(|_| rng.next_f64_signed()).collect();
        let b: Vec<f64> = (0..k * n).map(|_| rng.next_f64_signed()).collect();
        let c0: Vec<f64> = (0..m * n).map(|_| rng.next_f64_signed()).collect();
        let alpha = 0.85;
        let beta = -0.35;

        let mut c_got = c0.clone();
        dgemm_nn(m, n, k, alpha, &a, k, &b, n, beta, &mut c_got, n);

        // Naive scalar reference
        let mut c_ref = c0.clone();
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c_ref[i * n + j] = beta * c_ref[i * n + j] + alpha * sum;
            }
        }

        for idx in 0..(m * n) {
            assert_close(
                c_got[idx],
                c_ref[idx],
                1e-13,
                &format!("dgemm_nn ({m}x{n}x{k}) idx={idx}"),
            );
        }
    }

    // dsyrk_lower test across edge sizes (including non-multiples of 8 and > KC)
    for &(n, k) in &[(0, 0), (1, 1), (7, 5), (8, 8), (15, 17), (33, 65), (73, 270)] {
        let a: Vec<f64> = (0..n * k).map(|_| rng.next_f64_signed()).collect();
        let sentinel = 999_999.0;
        let mut c_got = vec![sentinel; n * n];
        for i in 0..n {
            for j in 0..=i {
                c_got[i * n + j] = rng.next_f64_signed();
            }
        }
        let mut c_ref = c_got.clone();
        let alpha = -1.0;
        let beta = 1.0;

        dsyrk_lower(n, k, alpha, &a, k, beta, &mut c_got, n);

        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for p in 0..k {
                    sum += a[i * k + p] * a[j * k + p];
                }
                c_ref[i * n + j] = beta * c_ref[i * n + j] + alpha * sum;
                assert_close(
                    c_got[i * n + j],
                    c_ref[i * n + j],
                    1e-13,
                    &format!("dsyrk_lower ({n}x{k}) ({i},{j})"),
                );
            }
            // Upper triangle must remain untouched!
            for j in (i + 1)..n {
                assert_eq!(
                    c_got[i * n + j],
                    sentinel,
                    "dsyrk_lower corrupted upper triangle at ({i},{j})"
                );
            }
        }
    }
}

#[test]
fn test_cholesky_lower_in_place() {
    let mut rng = SplitMix64::new(0xCAFE_BABE);
    for &n in &[0usize, 1, 7, 8, 15, 33, 64, 97, 160] {
        // Construct SPD matrix A = M * M^T + n * I
        let m_mat: Vec<f64> = (0..n * n).map(|_| rng.next_f64_signed()).collect();
        let mut a = vec![0.0; n * n];
        dsyrk_lower(n, n, 1.0, &m_mat, n, 0.0, &mut a, n);
        for i in 0..n {
            a[i * n + i] += (n as f64) + 1.0;
            for j in 0..i {
                a[j * n + i] = a[i * n + j];
            }
        }

        let mut l = a.clone();
        cholesky_lower_in_place(&mut l, n, n).expect("SPD Cholesky should succeed");

        // Zero upper triangle of L and verify L * L^T == A
        for i in 0..n {
            for j in (i + 1)..n {
                l[i * n + j] = 0.0;
            }
        }

        let mut recon = vec![0.0; n * n];
        dsyrk_lower(n, n, 1.0, &l, n, 0.0, &mut recon, n);
        for i in 0..n {
            for j in 0..=i {
                assert_close(
                    recon[i * n + j],
                    a[i * n + j],
                    1e-11,
                    &format!("cholesky n={n} ({i},{j})"),
                );
            }
        }
    }

    // Indefinite matrix must return Err
    let mut bad = vec![1.0, 2.0, 2.0, 1.0];
    assert_eq!(cholesky_lower_in_place(&mut bad, 2, 2), Err(1));
}
