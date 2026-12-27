//! Adversarial tests ported from `nm-lu`: ill-conditioned matrices, nearly triangular / permuted
//! structures, rank-deficient / singular inputs (zero panics), adaptive threshold fallback,
//! and PFI fallback under extreme FT row-eta growth.

use nm_lu::{CscMatrix, LuConfig, LuError, LuFactor, LuWorkspace, SolveMode, UpdateMethod};

struct Rng(u64);
impl Rng {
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
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
    fn next_f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }
}

fn inf_norm_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max)
}

fn inf_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x.abs()).fold(0.0f64, f64::max)
}

#[test]
fn test_ill_conditioned_scaled_and_permuted() {
    let m = 120usize;
    let mut rng = Rng::new(0xCAFE_BABE);
    let mut row_p: Vec<usize> = (0..m).collect();
    let mut col_p: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        row_p.swap(i, rng.next_usize(i + 1));
        col_p.swap(i, rng.next_usize(i + 1));
    }

    let mut triplets = Vec::new();
    for j in 0..m {
        let scale = 10f64.powf(-3.0 + 6.0 * (j as f64) / (m as f64));
        triplets.push((row_p[j], col_p[j], scale * 3.0));
        if j + 1 < m {
            triplets.push((row_p[j], col_p[j + 1], scale * 0.9 * rng.next_f64_signed()));
        }
        if j >= 1 {
            triplets.push((row_p[j], col_p[j - 1], scale * 0.7 * rng.next_f64_signed()));
        }
        if j + 7 < m {
            triplets.push((row_p[j + 7], col_p[j], scale * 0.2 * rng.next_f64_signed()));
        }
    }

    let b = CscMatrix::from_triplets(m, m, &triplets);
    let lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut work = LuWorkspace::new(m);

    let x_true: Vec<f64> = (0..m).map(|_| rng.next_f64_signed()).collect();
    let rhs = b.mul_vec(&x_true);
    let mut x = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut work);
    let rel_f = inf_norm_diff(&b.mul_vec(&x), &rhs) / inf_norm(&rhs).max(1.0);
    assert!(rel_f < 1e-12, "ill-conditioned FTRAN rel residual = {rel_f:e}");

    let y_true: Vec<f64> = (0..m).map(|_| rng.next_f64_signed()).collect();
    let c = b.mul_transpose_vec(&y_true);
    let mut y = vec![0.0; m];
    lu.btran_dense(&c, &mut y, &mut work);
    let rel_b = inf_norm_diff(&b.mul_transpose_vec(&y), &c) / inf_norm(&c).max(1.0);
    assert!(rel_b < 1e-12, "ill-conditioned BTRAN rel residual = {rel_b:e}");
}

#[test]
fn test_wilkinson_like_adaptive_threshold_fallback() {
    let m = 45usize;
    let mut triplets = Vec::new();
    for i in 0..m {
        triplets.push((i, i, 1.0));
        triplets.push((i, m - 1, 1.0));
        for j in 0..i {
            triplets.push((i, j, -1.0));
        }
    }
    let b = CscMatrix::from_triplets(m, m, &triplets);
    let mut cfg = LuConfig::default();
    cfg.pivot_threshold = 0.1;
    cfg.adaptive_threshold = true;
    cfg.adaptive_growth_trigger = 100.0;

    let lu = LuFactor::factorize(&b.as_view(), &cfg).unwrap();
    let mut work = LuWorkspace::new(m);
    let x_true: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.37).cos()).collect();
    let rhs = b.mul_vec(&x_true);
    let mut x = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut work);
    let res = inf_norm_diff(&b.mul_vec(&x), &rhs) / inf_norm(&rhs).max(1.0);
    assert!(res < 1e-12, "Wilkinson-like residual {res:e}");
}

#[test]
fn test_nearly_triangular_with_dense_border() {
    let m = 300usize;
    let border = 15usize;
    let mut rng = Rng::new(98765);
    let mut row_p: Vec<usize> = (0..m).collect();
    let mut col_p: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        row_p.swap(i, rng.next_usize(i + 1));
        col_p.swap(i, rng.next_usize(i + 1));
    }

    let mut triplets = Vec::new();
    for j in 0..m {
        triplets.push((row_p[j], col_p[j], 3.0 + rng.next_f64_signed().abs()));
        if j < m - border {
            for _ in 0..2 {
                if j > 0 {
                    let i = rng.next_usize(j);
                    triplets.push((row_p[i], col_p[j], 0.3 * rng.next_f64_signed()));
                }
            }
            let b_row = m - border + rng.next_usize(border);
            triplets.push((row_p[b_row], col_p[j], 0.25 * rng.next_f64_signed()));
        } else {
            for k in 0..12 {
                let i = rng.next_usize(m);
                if i != j {
                    triplets.push((
                        row_p[i],
                        col_p[j],
                        0.2 * rng.next_f64_signed() + (k as f64) * 0.01,
                    ));
                }
            }
        }
    }

    let b = CscMatrix::from_triplets(m, m, &triplets);
    let lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut work = LuWorkspace::new(m);

    let rhs: Vec<f64> = (0..m).map(|_| rng.next_f64_signed()).collect();
    let mut x = vec![0.0; m];
    let mut y = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut work);
    assert!(inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12);
    lu.btran_dense(&rhs, &mut y, &mut work);
    assert!(inf_norm_diff(&b.mul_transpose_vec(&y), &rhs) < 1e-12);

    let mut ws = LuWorkspace::new(m);
    ws.load_unit(17, 1.0);
    lu.ftran_with_mode(&mut ws, SolveMode::ForceSparse);
    work.load_unit(17, 1.0);
    lu.ftran_with_mode(&mut work, SolveMode::ForceDense);
    assert!(inf_norm_diff(ws.values(), work.values()) < 1e-13);
}

#[test]
fn test_rank_deficient_and_singular_zero_panics() {
    let m = 20;
    let mut triplets = Vec::new();
    for i in 0..m {
        let r = if i == 15 { 3 } else { i };
        triplets.push((r, i, 2.0));
        triplets.push((r, (i + 1) % m, 0.5));
    }
    let b1 = CscMatrix::from_triplets(m, m, &triplets);
    assert!(matches!(
        LuFactor::factorize(&b1.as_view(), &LuConfig::default()),
        Err(LuError::Singular { .. })
    ));

    let mut dense = vec![0.0; 16 * 16];
    let mut rng = Rng::new(1111);
    for i in 0..15 {
        for j in 0..16 {
            if i == j || rng.next_usize(4) == 0 {
                dense[i * 16 + j] = rng.next_f64_signed() + if i == j { 2.0 } else { 0.0 };
            }
        }
    }
    for j in 0..16 {
        dense[15 * 16 + j] =
            1.5 * dense[0 * 16 + j] - 0.7 * dense[4 * 16 + j] + 2.3 * dense[9 * 16 + j];
    }
    let b2 = CscMatrix::from_dense_row_major(16, 16, &dense);
    assert!(matches!(
        LuFactor::factorize(&b2.as_view(), &LuConfig::default()),
        Err(LuError::Singular { rank, expected: 16 }) if rank < 16
    ));

    let b3 = CscMatrix::from_triplets(
        5,
        5,
        &[
            (0, 0, 1.0),
            (1, 0, 2.0),
            (0, 1, 3.0),
            (1, 1, 4.0),
            (0, 2, 5.0),
            (1, 2, 6.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (4, 4, 2.0),
        ],
    );
    assert!(matches!(
        LuFactor::factorize(&b3.as_view(), &LuConfig::default()),
        Err(LuError::Singular { .. })
    ));

    let b4 = CscMatrix::from_triplets(4, 4, &[(0, 0, 1.0), (1, 1, 1.0), (3, 3, 1.0)]);
    assert!(matches!(
        LuFactor::factorize(&b4.as_view(), &LuConfig::default()),
        Err(LuError::Singular { .. })
    ));
}

#[test]
fn test_automatic_pfi_fallback_on_ft_eta_growth() {
    let m = 40;
    let mut rng = Rng::new(4242);
    let mut triplets = Vec::new();
    for j in 0..m {
        triplets.push((j, j, 2.0));
        if j + 1 < m {
            triplets.push((j, j + 1, 1.2));
        }
    }
    let mut b = CscMatrix::from_triplets(m, m, &triplets);
    let mut cfg = LuConfig::default();
    cfg.update_method = UpdateMethod::ForrestTomlin;
    cfg.ft_max_eta = 0.05;

    let mut lu = LuFactor::factorize(&b.as_view(), &cfg).unwrap();
    let mut work = LuWorkspace::new(m);

    let info0 = lu.update(0, &[0, 3], &[2.5, -0.4], &mut work).unwrap();
    assert_eq!(info0.method_used, UpdateMethod::Pfi);
    assert!(info0.needs_refactor);
    b.replace_col(0, &[0, 3], &[2.5, -0.4]);

    for step in 1..16 {
        let col = (step * 2) % m;
        let r1 = col as u32;
        let r2 = ((col + 5) % m) as u32;
        let info = lu.update(col, &[r1, r2], &[3.0, 0.3], &mut work).unwrap();
        assert_eq!(info.method_used, UpdateMethod::Pfi);
        b.replace_col(col, &[r1, r2], &[3.0, 0.3]);
    }

    let rhs: Vec<f64> = (0..m).map(|_| rng.next_f64_signed()).collect();
    let mut x = vec![0.0; m];
    let mut y = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut work);
    assert!(inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12);
    lu.btran_dense(&rhs, &mut y, &mut work);
    assert!(inf_norm_diff(&b.mul_transpose_vec(&y), &rhs) < 1e-12);

    let mut ws = LuWorkspace::new(m);
    ws.load_unit(5, 1.0);
    lu.ftran_with_mode(&mut ws, SolveMode::ForceSparse);
    work.load_unit(5, 1.0);
    lu.ftran_with_mode(&mut work, SolveMode::ForceDense);
    let diff_f = inf_norm_diff(ws.values(), work.values());
    assert!(diff_f < 1e-13, "PFI FTRAN sparse vs dense diff = {diff_f:e}");

    ws.load_unit(5, 1.0);
    lu.btran_with_mode(&mut ws, SolveMode::ForceSparse);
    work.load_unit(5, 1.0);
    lu.btran_with_mode(&mut work, SolveMode::ForceDense);
    let diff_b = inf_norm_diff(ws.values(), work.values());
    assert!(diff_b < 1e-13, "PFI BTRAN sparse vs dense diff = {diff_b:e}");
}
