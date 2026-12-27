//! Unit and differential correctness tests for `nm-lu` (verified against `nm-lu`).

use crate::{
    BasisCol, CscMatrix, LuConfig, LuError, LuFactor, LuWorkspace, SolveMode, UpdateMethod,
};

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

fn random_sparse_nonsingular(m: usize, avg_nnz_per_col: usize, seed: u64) -> CscMatrix {
    let mut rng = Rng::new(seed);
    let mut row_p: Vec<usize> = (0..m).collect();
    let mut col_p: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        let j = rng.next_usize(i + 1);
        row_p.swap(i, j);
        let k = rng.next_usize(i + 1);
        col_p.swap(i, k);
    }

    let mut triplets = Vec::with_capacity(m * (avg_nnz_per_col + 1));
    let off_diags = avg_nnz_per_col.saturating_sub(1);
    for j in 0..m {
        let mut off_sum = 0.0;
        for _ in 0..off_diags {
            let i = rng.next_usize(m);
            if i != j {
                let v = rng.next_f64_signed();
                off_sum += v.abs();
                triplets.push((row_p[i], col_p[j], v));
            }
        }
        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        let diag = sign * (off_sum + 1.5 + rng.next_f64_signed().abs());
        triplets.push((row_p[j], col_p[j], diag));
    }
    CscMatrix::from_triplets(m, m, &triplets)
}

#[test]
fn test_empty_and_1x1() {
    let empty = CscMatrix::from_triplets(0, 0, &[]);
    let lu0 = LuFactor::factorize(&empty.as_view(), &LuConfig::default()).unwrap();
    let mut w0 = LuWorkspace::new(0);
    lu0.ftran(&mut w0);
    lu0.btran(&mut w0);
    assert_eq!(lu0.dim(), 0);

    let m1 = CscMatrix::from_triplets(1, 1, &[(0, 0, -4.5)]);
    let lu1 = LuFactor::factorize(&m1.as_view(), &LuConfig::default()).unwrap();
    let mut w1 = LuWorkspace::new(1);
    lu1.ftran_sparse(&[0], &[9.0], &mut w1);
    assert!((w1.values()[0] - (-2.0)).abs() < 1e-14);
    lu1.btran_sparse(&[0], &[9.0], &mut w1);
    assert!((w1.values()[0] - (-2.0)).abs() < 1e-14);
}

#[test]
fn test_sparse_dense_auto_agreement_and_ft_updates() {
    let m = 250;
    let mut b = random_sparse_nonsingular(m, 5, 42);
    let mut lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut work = LuWorkspace::new(m);
    let mut rng = Rng::new(777);

    // Check pre-update solves across Auto / ForceDense / ForceSparse.
    for col in [0, 17, 123, 249] {
        work.load_unit(col, 1.0);
        lu.btran_with_mode(&mut work, SolveMode::ForceDense);
        let y_dense = work.values().to_vec();

        work.load_unit(col, 1.0);
        lu.btran_with_mode(&mut work, SolveMode::ForceSparse);
        let y_sparse = work.values().to_vec();

        work.load_unit(col, 1.0);
        lu.btran_with_mode(&mut work, SolveMode::Auto);
        let y_auto = work.values().to_vec();

        assert!(inf_norm_diff(&y_dense, &y_sparse) < 1e-13);
        assert!(inf_norm_diff(&y_dense, &y_auto) < 1e-13);
        let bty = b.mul_transpose_vec(&y_auto);
        let mut rhs = vec![0.0; m];
        rhs[col] = 1.0;
        assert!(inf_norm_diff(&bty, &rhs) < 1e-12);
    }

    // Apply 40 Forrest-Tomlin updates and check residuals after each batch!
    for step in 0..40 {
        let leaving = rng.next_usize(m);
        let mut new_rows = Vec::new();
        let mut new_vals = Vec::new();
        // Build diagonally dominant-ish sparse replacement column.
        let s_old = b.col_ptr[leaving];
        let e_old = b.col_ptr[leaving + 1];
        for p in s_old..e_old {
            new_rows.push(b.row_idx[p]);
            new_vals.push(b.values[p] * (0.8 + 0.4 * rng.next_f64_signed().abs()));
        }
        // Add an extra off-diagonal entry.
        let extra = rng.next_usize(m) as u32;
        if !new_rows.contains(&extra) {
            new_rows.push(extra);
            new_vals.push(0.25 * rng.next_f64_signed());
        }
        let info = lu.update(leaving, &new_rows, &new_vals, &mut work).unwrap();
        assert_eq!(info.method_used, UpdateMethod::ForrestTomlin);
        b.replace_col(leaving, &new_rows, &new_vals);

        if step % 10 == 9 {
            let rhs: Vec<f64> = (0..m).map(|_| rng.next_f64_signed()).collect();
            let mut x_auto = vec![0.0; m];
            lu.ftran_dense(&rhs, &mut x_auto, &mut work);
            let bx = b.mul_vec(&x_auto);
            assert!(
                inf_norm_diff(&bx, &rhs) < 1e-11,
                "FTRAN residual after {step} updates: {:e}",
                inf_norm_diff(&bx, &rhs)
            );

            let mut y_auto = vec![0.0; m];
            lu.btran_dense(&rhs, &mut y_auto, &mut work);
            let bty = b.mul_transpose_vec(&y_auto);
            assert!(
                inf_norm_diff(&bty, &rhs) < 1e-11,
                "BTRAN residual after {step} updates: {:e}",
                inf_norm_diff(&bty, &rhs)
            );

            // Also test ForceSparse vs ForceDense agreement after FT updates.
            let q_col = rng.next_usize(m);
            work.load_unit(q_col, 1.0);
            lu.btran_with_mode(&mut work, SolveMode::ForceDense);
            let yd = work.values().to_vec();
            work.load_unit(q_col, 1.0);
            lu.btran_with_mode(&mut work, SolveMode::ForceSparse);
            let ys = work.values().to_vec();
            assert!(inf_norm_diff(&yd, &ys) < 1e-12);
        }
    }
}

#[test]
fn test_update_ft_with_v_and_pfi_and_singular() {
    let m = 80;
    let mut b = random_sparse_nonsingular(m, 4, 999);
    let mut lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut v_work = LuWorkspace::new(m);
    let mut scratch = LuWorkspace::new(m);

    // Test update_ft_with_v.
    let leaving = 7;
    let s = b.col_ptr[leaving];
    let e = b.col_ptr[leaving + 1];
    let rows: Vec<u32> = b.row_idx[s..e].to_vec();
    let vals: Vec<f64> = b.values[s..e].iter().map(|&v| v * 1.3).collect();
    lu.ftran_l_sparse(&rows, &vals, &mut v_work);
    lu.update_ft_with_v(leaving, &v_work, &mut scratch).unwrap();
    b.replace_col(leaving, &rows, &vals);

    let rhs: Vec<f64> = (0..m).map(|i| (i as f64 + 1.0).sin()).collect();
    let mut x = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut scratch);
    assert!(inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12);

    // Test PFI update.
    let leaving2 = 19;
    let s2 = b.col_ptr[leaving2];
    let e2 = b.col_ptr[leaving2 + 1];
    let rows2: Vec<u32> = b.row_idx[s2..e2].to_vec();
    let vals2: Vec<f64> = b.values[s2..e2].iter().map(|&v| v * 0.7).collect();
    let info = lu.update_pfi(leaving2, &rows2, &vals2, &mut scratch).unwrap();
    assert_eq!(info.method_used, UpdateMethod::Pfi);
    b.replace_col(leaving2, &rows2, &vals2);

    lu.ftran_dense(&rhs, &mut x, &mut scratch);
    assert!(inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12);
    let mut y = vec![0.0; m];
    lu.btran_dense(&rhs, &mut y, &mut scratch);
    assert!(inf_norm_diff(&b.mul_transpose_vec(&y), &rhs) < 1e-12);

    // Singular matrix check.
    let sing = CscMatrix::from_triplets(3, 3, &[(0, 0, 1.0), (1, 1, 2.0), (0, 2, 3.0)]);
    assert!(matches!(
        LuFactor::factorize(&sing.as_view(), &LuConfig::default()),
        Err(LuError::Singular { .. })
    ));

    // factorize_basis check.
    let a = CscMatrix::from_triplets(3, 2, &[(0, 0, 2.0), (1, 0, 1.0), (1, 1, 3.0), (2, 1, 4.0)]);
    let cols = [
        BasisCol::Structural(0),
        BasisCol::Structural(1),
        BasisCol::Unit { row: 2, coeff: -1.0 },
    ];
    let lu_b = LuFactor::factorize_basis(3, &a.as_view(), &cols, &LuConfig::default()).unwrap();
    let mut w3 = LuWorkspace::new(3);
    let mut x3 = [0.0; 3];
    lu_b.ftran_dense(&[2.0, 4.0, 3.0], &mut x3, &mut w3);
    assert!((x3[0] - 1.0).abs() < 1e-13);
    assert!((x3[1] - 1.0).abs() < 1e-13);
    assert!((x3[2] - 1.0).abs() < 1e-13);
}

#[test]
fn regression_update_ft_with_v_dirty_sparse_and_dense_scratch() {
    let m = 20usize;
    let mut triplets = Vec::new();
    for i in 0..m {
        triplets.push((i, i, 4.0));
        if i + 1 < m {
            triplets.push((i, i + 1, 1.1));
            triplets.push((i + 1, i, -0.7));
        }
    }
    let mut b = CscMatrix::from_triplets(m, m, &triplets);
    let mut lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut v_work = LuWorkspace::new(m);
    let mut scratch = LuWorkspace::new(m);

    // 1. Dirty sparse scratch (reused after a prior FTRAN!).
    scratch.load_unit(7, 99.0);
    lu.ftran(&mut scratch);
    let ent_idx1 = [1u32, 2, 5];
    let ent_val1 = [0.4, 3.5, -0.8];
    lu.ftran_l_sparse(&ent_idx1, &ent_val1, &mut v_work);
    lu.update_ft_with_v(2, &v_work, &mut scratch).unwrap();
    b.replace_col(2, &ent_idx1, &ent_val1);

    let rhs: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.43 + 0.1).sin()).collect();
    let mut x = vec![0.0; m];
    let mut y = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut scratch);
    assert!(
        inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12,
        "dirty sparse scratch FTRAN residual = {:e}",
        inf_norm_diff(&b.mul_vec(&x), &rhs)
    );
    lu.btran_dense(&rhs, &mut y, &mut scratch);
    assert!(
        inf_norm_diff(&b.mul_transpose_vec(&y), &rhs) < 1e-12,
        "dirty sparse scratch BTRAN residual = {:e}",
        inf_norm_diff(&b.mul_transpose_vec(&y), &rhs)
    );

    // 2. Dirty dense scratch (loaded with nonzero dense garbage!).
    scratch.load_dense(&vec![42.0; m]);
    let ent_idx2 = [3u32, 4, 11];
    let ent_val2 = [-0.5, 4.2, 0.9];
    lu.ftran_l_sparse(&ent_idx2, &ent_val2, &mut v_work);
    lu.update_ft_with_v(4, &v_work, &mut scratch).unwrap();
    b.replace_col(4, &ent_idx2, &ent_val2);

    lu.ftran_dense(&rhs, &mut x, &mut scratch);
    assert!(
        inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12,
        "dirty dense scratch FTRAN residual = {:e}",
        inf_norm_diff(&b.mul_vec(&x), &rhs)
    );
    lu.btran_dense(&rhs, &mut y, &mut scratch);
    assert!(
        inf_norm_diff(&b.mul_transpose_vec(&y), &rhs) < 1e-12,
        "dirty dense scratch BTRAN residual = {:e}",
        inf_norm_diff(&b.mul_transpose_vec(&y), &rhs)
    );
}

#[test]
fn test_ftran_l_unit_and_ftran_u_from_v_and_pfi_fallback() {
    let m = 40usize;
    let mut b = random_sparse_nonsingular(m, 4, 2026);
    let mut lu = LuFactor::factorize(&b.as_view(), &LuConfig::default()).unwrap();
    let mut v_work = LuWorkspace::new(m);
    let mut alpha_work = LuWorkspace::new(m);
    let mut ref_work = LuWorkspace::new(m);

    // 1. Unit entering column: ftran_l_unit + ftran_u_from_v == ftran_unit (with dirty alpha_work).
    for row in [0, 5, 19, 39] {
        alpha_work.load_dense(&vec![17.0; m]);
        lu.ftran_l_unit(row, -1.0, &mut v_work);
        lu.ftran_u_from_v(&v_work, &mut alpha_work);
        lu.ftran_unit(row, -1.0, &mut ref_work);
        assert!(
            inf_norm_diff(alpha_work.values(), ref_work.values()) < 1e-13,
            "ftran_l_unit + ftran_u_from_v mismatch at row {row}"
        );
    }

    // 2. Sparse entering column + reuse v_work in update_ft_with_v (zero redundant ftran_l!).
    let leaving = 7;
    let s = b.col_ptr[leaving];
    let e = b.col_ptr[leaving + 1];
    let ent_idx = b.row_idx[s..e].to_vec();
    let ent_val: Vec<f64> = b.values[s..e].iter().map(|&v| v * 1.25).collect();
    lu.ftran_l_sparse(&ent_idx, &ent_val, &mut v_work);
    lu.ftran_u_from_v(&v_work, &mut alpha_work);
    lu.ftran_sparse(&ent_idx, &ent_val, &mut ref_work);
    assert!(inf_norm_diff(alpha_work.values(), ref_work.values()) < 1e-13);

    // Reuse untouched v_work directly for update_ft_with_v (with dirty alpha_work as scratch!).
    lu.update_ft_with_v(leaving, &v_work, &mut alpha_work).unwrap();
    b.replace_col(leaving, &ent_idx, &ent_val);

    // Verify exactness after update + PFI fallback respect in update_ft_with_v.
    lu.config_mut().ft_max_eta = 1e-6;
    let leaving2 = 3;
    let s2 = b.col_ptr[leaving2];
    let e2 = b.col_ptr[leaving2 + 1];
    let ent_idx2 = b.row_idx[s2..e2].to_vec();
    let ent_val2: Vec<f64> = b.values[s2..e2].iter().map(|&v| v * 0.8).collect();
    lu.ftran_l_sparse(&ent_idx2, &ent_val2, &mut v_work);
    let _info = lu.update_ft_with_v(leaving2, &v_work, &mut alpha_work).unwrap();
    b.replace_col(leaving2, &ent_idx2, &ent_val2);

    // Also test ftran_u_from_v when PFI etas may be active!
    lu.ftran_l_unit(11, 2.5, &mut v_work);
    lu.ftran_u_from_v(&v_work, &mut alpha_work);
    lu.ftran_unit(11, 2.5, &mut ref_work);
    assert!(inf_norm_diff(alpha_work.values(), ref_work.values()) < 1e-12);

    let rhs: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.31).cos()).collect();
    let mut x = vec![0.0; m];
    lu.ftran_dense(&rhs, &mut x, &mut ref_work);
    assert!(inf_norm_diff(&b.mul_vec(&x), &rhs) < 1e-12);
}
