//! Criterion-free release microbenchmark for `nm-simd` on Ryzen 9800X3D.
//!
//! Reports GB/s, GFLOP/s, and ns/elem across L1D, L2, and L3 V-Cache working sets,
//! including AVX-512 `vgatherdpd` vs software-pipelined vs scalar unrolled sparse dot.

use std::hint::black_box;
use std::time::{Duration, Instant};

use nm_simd::*;

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Self(s)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f64_signed(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0
    }
    fn f64_pos(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) + 0.1
    }
}

fn bench_min<F: FnMut()>(mut f: F, min_time: Duration, trials: usize) -> f64 {
    // Warmup
    f();
    let mut best_sec = f64::INFINITY;
    for _ in 0..trials {
        let mut iters = 0u64;
        let t0 = Instant::now();
        loop {
            f();
            iters += 1;
            let dt = t0.elapsed();
            if dt >= min_time {
                let per_iter = dt.as_secs_f64() / (iters as f64);
                if per_iter < best_sec {
                    best_sec = per_iter;
                }
                break;
            }
        }
    }
    best_sec
}

fn main() {
    println!("=== nm-simd Microbenchmark ===");
    println!("Active SIMD backend: {}", active_backend_name());
    #[cfg(target_arch = "x86_64")]
    {
        println!(
            "CPU features: avx2={} fma={} avx512f={} avx512dq={} avx512vl={} avx512bw={}",
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512dq"),
            std::arch::is_x86_feature_detected!("avx512vl"),
            std::arch::is_x86_feature_detected!("avx512bw"),
        );
    }
    println!();

    let mut rng = Rng::new(0x1337_BEEF);
    let dt = Duration::from_millis(25);
    let trials = 5;

    // 1. Dense dot_f64 & axpy_f64 across L1D (2K), L2 (32K), L3 (512K)
    println!("--- 1. Dense dot_f64 & axpy_f64 ---");
    for &(label, n) in &[("L1D (2K)", 2_048usize), ("L2 (32K)", 32_768), ("L3 (512K)", 524_288)] {
        let a: Vec<f64> = (0..n).map(|_| rng.f64_signed()).collect();
        let b: Vec<f64> = (0..n).map(|_| rng.f64_signed()).collect();
        let mut y = b.clone();

        let t_dot_s = bench_min(|| { black_box(scalar::dot_f64(black_box(&a), black_box(&b))); }, dt, trials);
        let t_dot_v = bench_min(|| { black_box(dot_f64(black_box(&a), black_box(&b))); }, dt, trials);
        let bytes_dot = (n * 16) as f64;
        let flops_dot = (n * 2) as f64;
        println!(
            "dot_f64  {label:10}: scalar {:6.1} GB/s ({:5.1} GF/s) | simd {:6.1} GB/s ({:5.1} GF/s) | {:.2}x",
            bytes_dot / t_dot_s / 1e9,
            flops_dot / t_dot_s / 1e9,
            bytes_dot / t_dot_v / 1e9,
            flops_dot / t_dot_v / 1e9,
            t_dot_s / t_dot_v,
        );

        let t_axpy_s = bench_min(|| { scalar::axpy_f64(1.0001, black_box(&a), black_box(&mut y)); }, dt, trials);
        let t_axpy_v = bench_min(|| { axpy_f64(1.0001, black_box(&a), black_box(&mut y)); }, dt, trials);
        let bytes_axpy = (n * 24) as f64; // read x, read y, write y
        let flops_axpy = (n * 2) as f64;
        println!(
            "axpy_f64 {label:10}: scalar {:6.1} GB/s ({:5.1} GF/s) | simd {:6.1} GB/s ({:5.1} GF/s) | {:.2}x",
            bytes_axpy / t_axpy_s / 1e9,
            flops_axpy / t_axpy_s / 1e9,
            bytes_axpy / t_axpy_v / 1e9,
            flops_axpy / t_axpy_v / 1e9,
            t_axpy_s / t_axpy_v,
        );
    }
    println!();

    // 2. Sparse-dense dot: AVX-512 gather vs AVX-512 pipelined vs AVX-512 unrolled FMA vs scalar
    println!("--- 2. Sparse-dense dot_f64 (sorted & random indices: scalar vs gather vs pipelined vs dispatch) ---");
    for &(label, dense_n, nnz, sorted) in &[
        ("L1 dense=4K  nnz=512  sort", 4_096usize, 512usize, true),
        ("L2 dense=64K nnz=4K   sort", 65_536, 4_096, true),
        ("L3 dense=1M  nnz=16K  sort", 1_048_576, 16_384, true),
        ("L3 dense=1M  nnz=16K  rand", 1_048_576, 16_384, false),
    ] {
        let dense: Vec<f64> = (0..dense_n).map(|_| rng.f64_signed()).collect();
        let mut indices: Vec<u32> = (0..nnz)
            .map(|_| (rng.next_u64() as usize % dense_n) as u32)
            .collect();
        if sorted {
            indices.sort_unstable();
        }
        let values: Vec<f64> = (0..nnz).map(|_| rng.f64_signed()).collect();

        let t_sc = bench_min(|| { black_box(scalar::sparse_dot_f64(&indices, &values, &dense)); }, dt, trials);
        let t_ga = bench_min(|| { black_box(sparse_dot_f64_gather(&indices, &values, &dense)); }, dt, trials);
        let t_pi = bench_min(|| { black_box(sparse_dot_f64_pipelined(&indices, &values, &dense)); }, dt, trials);
        let t_dp = bench_min(|| { black_box(sparse_dot_f64(&indices, &values, &dense)); }, dt, trials);
        let bytes = (nnz * 20) as f64;
        println!(
            "{label:26}: sc {:4.2} | ga {:4.2} | pipe {:4.2} | disp {:4.2} ns/nz ({:5.1} GB/s)",
            t_sc * 1e9 / nnz as f64,
            t_ga * 1e9 / nnz as f64,
            t_pi * 1e9 / nnz as f64,
            t_dp * 1e9 / nnz as f64,
            bytes / t_dp / 1e9,
        );
    }
    println!();

    // 3. Dual steepest-edge pricing scan (sparse infeas 1% vs dense infeas 50%)
    println!("--- 3. Dual steepest-edge pricing scan (32 B/row) ---");
    for &(label, m, infeas_pct) in &[
        ("L2  m=8K   infeas=1%", 8_192usize, 1usize),
        ("L2  m=8K   infeas=50%", 8_192, 50),
        ("L3  m=64K  infeas=1%", 65_536, 1),
        ("L3  m=64K  infeas=50%", 65_536, 50),
    ] {
        let lower = vec![0.0; m];
        let upper = vec![10.0; m];
        let weights: Vec<f64> = (0..m).map(|_| rng.f64_pos() * 10.0).collect();
        let primal: Vec<f64> = (0..m)
            .map(|i| {
                if (i * 97) % 100 < infeas_pct {
                    -rng.f64_pos()
                } else {
                    5.0
                }
            })
            .collect();

        let t_sc = bench_min(
            || { black_box(scalar::price_dual_steepest(&primal, &lower, &upper, &weights, 1e-7)); },
            dt,
            trials,
        );
        let t_v = bench_min(
            || { black_box(price_dual_steepest(&primal, &lower, &upper, &weights, 1e-7)); },
            dt,
            trials,
        );
        let bytes = (m * 32) as f64;
        println!(
            "{label:22}: scalar {:5.2} ns/row ({:5.1} GB/s) | simd {:5.2} ns/row ({:5.1} GB/s) | {:.2}x",
            t_sc * 1e9 / m as f64,
            bytes / t_sc / 1e9,
            t_v * 1e9 / m as f64,
            bytes / t_v / 1e9,
            t_sc / t_v,
        );
    }
    println!();

    // 4. Harris ratio test (dense) + reduced-cost & DSE weight updates
    println!("--- 4. Harris ratio test & simplex updates (m=32K) ---");
    {
        let n = 32_768usize;
        let rc: Vec<f64> = (0..n).map(|_| rng.f64_pos() * 5.0).collect();
        let alpha: Vec<f64> = (0..n).map(|_| rng.f64_signed() * 2.0).collect();
        let flags: Vec<u8> = (0..n).map(|i| if i % 3 == 0 { FLAG_AT_LOWER } else if i % 3 == 1 { FLAG_AT_UPPER } else { FLAG_NONE }).collect();

        let t_sc = bench_min(|| { black_box(scalar::ratio_test_dense(&rc, &alpha, &flags, 1e-7, 1e-7)); }, dt, trials);
        let t_v = bench_min(|| { black_box(ratio_test_dense(&rc, &alpha, &flags, 1e-7, 1e-7)); }, dt, trials);
        println!(
            "ratio_test_dense (32K): scalar {:5.2} ns/col | simd {:5.2} ns/col | {:.2}x",
            t_sc * 1e9 / n as f64,
            t_v * 1e9 / n as f64,
            t_sc / t_v,
        );

        let mut rc_mut = rc.clone();
        let t_rc_s = bench_min(|| { scalar::update_reduced_costs_dense(&mut rc_mut, &alpha, 0.125); }, dt, trials);
        let t_rc_v = bench_min(|| { update_reduced_costs_dense(&mut rc_mut, &alpha, 0.125); }, dt, trials);
        let bytes_rc = (n * 24) as f64;
        println!(
            "update_rc_dense  (32K): scalar {:5.1} GB/s | simd {:5.1} GB/s | {:.2}x",
            bytes_rc / t_rc_s / 1e9,
            bytes_rc / t_rc_v / 1e9,
            t_rc_s / t_rc_v,
        );

        let mut w: Vec<f64> = (0..n).map(|_| rng.f64_pos() * 4.0).collect();
        let tau: Vec<f64> = (0..n).map(|_| rng.f64_signed()).collect();
        let t_dse_s = bench_min(|| { scalar::update_dse_weights_dense(&mut w, &tau, &alpha, 7, 1.5, 2.5, 1e-4); }, dt, trials);
        let t_dse_v = bench_min(|| { update_dse_weights_dense(&mut w, &tau, &alpha, 7, 1.5, 2.5, 1e-4); }, dt, trials);
        let bytes_dse = (n * 32) as f64;
        println!(
            "update_dse_dense (32K): scalar {:5.1} GB/s | simd {:5.1} GB/s | {:.2}x",
            bytes_dse / t_dse_s / 1e9,
            bytes_dse / t_dse_v / 1e9,
            t_dse_s / t_dse_v,
        );
    }
    println!();

    // 5. Dense Barrier Schur complement kernels: 8x8 microkernel, dgemm_nn, dsyrk_lower, Cholesky
    println!("--- 5. Dense Cholesky / Barrier Schur Complement (AVX-512 FMA) ---");
    {
        let k = 256usize;
        let a_p: Vec<f64> = (0..k * 8).map(|_| rng.f64_signed()).collect();
        let b_p: Vec<f64> = (0..k * 8).map(|_| rng.f64_signed()).collect();
        let mut c8 = vec![0.0; 64];
        let flops_8x8 = (2 * 8 * 8 * k) as f64;

        let t_sc = bench_min(|| { scalar::dgemm_microkernel_8x8(k, 1.0, &a_p, &b_p, 1.0, &mut c8, 8); }, dt, trials);
        let t_v = bench_min(|| { dgemm_microkernel_8x8(k, 1.0, &a_p, &b_p, 1.0, &mut c8, 8); }, dt, trials);
        println!(
            "microkernel 8x8  k=256: scalar {:6.1} GFLOP/s | simd {:6.1} GFLOP/s | {:.2}x",
            flops_8x8 / t_sc / 1e9,
            flops_8x8 / t_v / 1e9,
            t_sc / t_v,
        );

        #[cfg(target_arch = "x86_64")]
        if detected_level() == SimdLevel::Avx512 {
            let b1: Vec<f64> = (0..k * 8).map(|_| rng.f64_signed()).collect();
            let b2: Vec<f64> = (0..k * 8).map(|_| rng.f64_signed()).collect();
            let mut c24 = vec![0.0; 8 * 24];
            let flops_8x24 = (2 * 8 * 24 * k) as f64;
            let t_24 = bench_min(
                || unsafe { avx512::dgemm_microkernel_8x24(k, 1.0, &a_p, &b_p, &b1, &b2, 1.0, &mut c24, 24); },
                dt,
                trials,
            );
            println!(
                "microkernel 8x24 k=256: simd {:6.1} GFLOP/s",
                flops_8x24 / t_24 / 1e9,
            );
        }

        for &n in &[256usize, 512] {
            let a_m: Vec<f64> = (0..n * n).map(|_| rng.f64_signed()).collect();
            let b_m: Vec<f64> = (0..n * n).map(|_| rng.f64_signed()).collect();
            let mut c_m = vec![0.0; n * n];
            let flops_gemm = (2 * n * n * n) as f64;
            let t_gemm = bench_min(|| { dgemm_nn(n, n, n, 1.0, &a_m, n, &b_m, n, 0.0, &mut c_m, n); }, dt, trials);
            println!(
                "dgemm_nn     {n}x{n}x{n}: {:6.1} GFLOP/s ({:.3} ms)",
                flops_gemm / t_gemm / 1e9,
                t_gemm * 1e3,
            );

            let flops_syrk = (n * n * n) as f64;
            let t_syrk = bench_min(|| { dsyrk_lower(n, n, -1.0, &a_m, n, 1.0, &mut c_m, n); }, dt, trials);
            println!(
                "dsyrk_lower  n={n} k={n}: {:6.1} GFLOP/s ({:.3} ms)",
                flops_syrk / t_syrk / 1e9,
                t_syrk * 1e3,
            );

            let mut spd = vec![0.0; n * n];
            dsyrk_lower(n, n, 1.0, &a_m, n, 0.0, &mut spd, n);
            for i in 0..n {
                spd[i * n + i] += n as f64 + 1.0;
            }
            let mut work = spd.clone();
            let flops_chol = (n as f64).powi(3) / 3.0;
            let t_chol = bench_min(
                || {
                    work.copy_from_slice(&spd);
                    black_box(cholesky_lower_in_place(&mut work, n, n).unwrap());
                },
                dt,
                trials,
            );
            println!(
                "cholesky_lower     n={n}: {:6.1} GFLOP/s ({:.3} ms)",
                flops_chol / t_chol / 1e9,
                t_chol * 1e3,
            );
        }
    }
}
