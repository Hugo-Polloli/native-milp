//! Crash basis construction (Logical, Triangular, and Selective Dual-Feasible Sparse Crash).

use nm_core::{Basis, BasisStatus};

use crate::CrashMode;
use crate::model::InternalModel;

/// Constructs a starting `Basis` for `model` according to `mode`.
/// Returns `(basis, is_logical)` where `is_logical == true` implies `B = -I` and exact unit DSE weights.
pub fn build_crash_basis(model: &InternalModel, mode: CrashMode) -> Basis {
    match mode {
        CrashMode::Logical => build_logical_basis(model),
        CrashMode::Triangular => build_triangular_crash_basis(model),
        CrashMode::Auto => build_selective_sparse_crash_basis(model),
    }
}

/// All-logical basis: every row logical is basic (`B = -I`), structural variables placed
/// at a valid non-basic status (`Fixed`, `Free`, `AtLower`, or `AtUpper`).
pub fn build_logical_basis(model: &InternalModel) -> Basis {
    let n = model.n_cols;
    let m = model.n_rows;
    let mut col_status = Vec::with_capacity(n);
    for j in 0..n {
        col_status.push(default_nonbasic_status(
            model.lower[j],
            model.upper[j],
            model.cost[j],
        ));
    }
    let row_status = vec![BasisStatus::Basic; m];
    let basic_vars = (0..m).map(|i| (n + i) as u32).collect();
    Basis {
        col_status,
        row_status,
        basic_vars,
    }
}

/// Selective dual-feasible sparse triangular crash for structured sparse LPs (e.g. CFLP/network).
///
/// Only activates when the LP has sparse columns (`avg_col_nnz <= 3.5`), substantial equality rows,
/// and crashes strictly sparse columns (`nnz_col <= 3`) into equality rows (`row_prio == 3`)
/// while ensuring all other columns remain box-bounded or dual-feasible (zero Phase I penalty).
/// Falls back to the zero-cost logical basis when insufficient clean pivots exist.
pub fn build_selective_sparse_crash_basis(model: &InternalModel) -> Basis {
    let n = model.n_cols;
    let m = model.n_rows;
    if m < 150 || n < 150 {
        return build_logical_basis(model);
    }

    let nnz = model.mat.nnz();
    let avg_col_nnz = (nnz as f64) / (n as f64);
    if avg_col_nnz > 3.5 {
        return build_logical_basis(model);
    }

    // Count equality rows and check if most non-fixed columns are box-bounded (so changing duals
    // on equality rows will not create one-sided dual infeasibilities -> zero Phase I!).
    let mut is_eq_row = vec![false; m];
    let mut eq_count = 0usize;
    for i in 0..m {
        let lo = model.lower[n + i];
        let hi = model.upper[n + i];
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-12 {
            is_eq_row[i] = true;
            eq_count += 1;
        }
    }
    // Require a meaningful block of equality rows (characteristic of CFLP / network flows).
    if eq_count < m / 10 {
        return build_logical_basis(model);
    }

    // Count non-box structural columns; if many columns are one-sided/free, only allow zero-cost crashes
    // so dual feasibility is strictly preserved without triggering Phase I.
    let mut non_box_cols = 0usize;
    for j in 0..n {
        if !model.lower[j].is_finite() || !model.upper[j].is_finite() {
            non_box_cols += 1;
        }
    }
    let require_zero_cost = non_box_cols * 20 > n;

    // Collect sparse candidate columns (nnz <= 3, non-fixed, small |cost| preferred).
    let mut col_order: Vec<(usize, u8, usize)> = Vec::new();
    let mut col_max = vec![0.0f64; n];
    for j in 0..n {
        let lo = model.lower[j];
        let hi = model.upper[j];
        if lo.is_finite() && hi.is_finite() && (hi - lo).abs() <= 1e-12 {
            continue;
        }
        if require_zero_cost && model.cost[j].abs() > 1e-12 {
            continue;
        }
        let (rows, vals) = model.mat.base_col(j);
        let clen = rows.len();
        if clen == 0 || clen > 3 {
            continue;
        }
        let mut has_eq = false;
        let mut cmax = 0.0f64;
        for (&r_u32, &v) in rows.iter().zip(vals.iter()) {
            let av = v.abs();
            if av > cmax {
                cmax = av;
            }
            if is_eq_row[r_u32 as usize] {
                has_eq = true;
            }
        }
        if !has_eq || cmax <= 1e-12 {
            continue;
        }
        col_max[j] = cmax;
        let zero_c = if model.cost[j].abs() <= 1e-12 { 0u8 } else { 1u8 };
        col_order.push((clen, zero_c, j));
    }

    if col_order.len() < eq_count / 4 {
        return build_logical_basis(model);
    }

    // Prefer sparsest columns first, then zero-cost columns.
    col_order.sort_unstable();

    let mut row_used = vec![false; m];
    let mut row_blocked = vec![false; m];
    let mut col_status: Vec<BasisStatus> = (0..n)
        .map(|j| default_nonbasic_status(model.lower[j], model.upper[j], model.cost[j]))
        .collect();
    let mut row_status = vec![BasisStatus::Basic; m];
    let mut basic_vars: Vec<u32> = (0..m).map(|i| (n + i) as u32).collect();
    let mut crashed = 0usize;

    for &(_clen, _zc, j) in &col_order {
        let (rows, vals) = model.mat.base_col(j);
        let thresh = 0.5 * col_max[j];
        let mut best_row = usize::MAX;
        let mut best_abs = 0.0f64;

        for (&r_u32, &v) in rows.iter().zip(vals.iter()) {
            let r = r_u32 as usize;
            let av = v.abs();
            if is_eq_row[r] && !row_used[r] && !row_blocked[r] && av >= thresh && av > best_abs {
                best_abs = av;
                best_row = r;
            }
        }

        if best_row != usize::MAX {
            row_used[best_row] = true;
            for &r_u32 in rows {
                row_blocked[r_u32 as usize] = true;
            }
            col_status[j] = BasisStatus::Basic;
            row_status[best_row] = BasisStatus::Fixed;
            basic_vars[best_row] = j as u32;
            crashed += 1;
        }
    }

    // Only keep crash if it replaced a substantial fraction of equality rows.
    if crashed < (eq_count / 4).max(16) {
        return build_logical_basis(model);
    }

    Basis {
        col_status,
        row_status,
        basic_vars,
    }
}

/// Fast Bixby/Maros-style triangular structural crash basis.
///
/// Greedily selects a structurally lower-triangular set of structural columns to replace
/// equality and tight row logicals while guaranteeing every selected pivot satisfies
/// `|a_{rc}| >= 0.1 * max_k |a_{kc}|`. Remaining rows keep their logical slack.
pub fn build_triangular_crash_basis(model: &InternalModel) -> Basis {
    let n = model.n_cols;
    let m = model.n_rows;
    if m == 0 || n == 0 {
        return build_logical_basis(model);
    }

    // Priority scores for rows: Eq rows (fixed logicals) MUST leave basis, so highest priority.
    // 3 = Eq, 2 = Le/Ge, 1 = Range, 0 = Free row (never crash out).
    let mut row_prio = vec![0u8; m];
    for i in 0..m {
        let lo = model.lower[n + i];
        let hi = model.upper[n + i];
        row_prio[i] = if lo.is_finite() && hi.is_finite() {
            if (hi - lo).abs() <= 1e-12 {
                3
            } else {
                1
            }
        } else if lo.is_finite() || hi.is_finite() {
            2
        } else {
            0
        };
    }

    // Priority scores for structural columns: Free (3) > one-sided (2) > bounded (1) > fixed (0).
    let mut col_order: Vec<(u8, usize, usize)> = Vec::with_capacity(n);
    let mut col_max = vec![0.0f64; n];
    for j in 0..n {
        let lo = model.lower[j];
        let hi = model.upper[j];
        let prio = if !lo.is_finite() && !hi.is_finite() {
            3u8
        } else if !lo.is_finite() || !hi.is_finite() {
            2u8
        } else if (hi - lo).abs() > 1e-12 {
            1u8
        } else {
            0u8
        };
        if prio == 0 {
            continue;
        }
        let (rows, vals) = model.mat.base_col(j);
        if rows.is_empty() {
            continue;
        }
        let mut cmax = 0.0f64;
        for &v in vals {
            let av = v.abs();
            if av > cmax {
                cmax = av;
            }
        }
        if cmax <= 1e-12 {
            continue;
        }
        col_max[j] = cmax;
        col_order.push((prio, rows.len(), j));
    }

    // Sort: highest col priority first, then fewest nonzeros (sparser -> cleaner triangle).
    col_order.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut row_used = vec![false; m];
    let mut row_blocked = vec![false; m];
    let mut col_status = Vec::with_capacity(n);
    for j in 0..n {
        col_status.push(default_nonbasic_status(
            model.lower[j],
            model.upper[j],
            model.cost[j],
        ));
    }
    let mut row_status = vec![BasisStatus::Basic; m];
    let mut basic_vars: Vec<u32> = (0..m).map(|i| (n + i) as u32).collect();

    for &(_prio, _nnz, j) in &col_order {
        let (rows, vals) = model.mat.base_col(j);
        let thresh = 0.1 * col_max[j];
        let mut best_row = usize::MAX;
        let mut best_rprio = 0u8;
        let mut best_abs = 0.0f64;

        for (&r_u32, &v) in rows.iter().zip(vals.iter()) {
            let r = r_u32 as usize;
            let av = v.abs();
            if !row_used[r] && !row_blocked[r] && row_prio[r] > 0 && av >= thresh {
                let rp = row_prio[r];
                if rp > best_rprio || (rp == best_rprio && av > best_abs) {
                    best_rprio = rp;
                    best_abs = av;
                    best_row = r;
                }
            }
        }

        if best_row != usize::MAX {
            row_used[best_row] = true;
            for &r_u32 in rows {
                row_blocked[r_u32 as usize] = true;
            }
            col_status[j] = BasisStatus::Basic;
            row_status[best_row] = default_nonbasic_status(
                model.lower[n + best_row],
                model.upper[n + best_row],
                0.0,
            );
            basic_vars[best_row] = j as u32;
        }
    }

    Basis {
        col_status,
        row_status,
        basic_vars,
    }
}

/// Picks a valid non-basic status consistent with `[lower, upper]` and reduced cost sign `rc`.
#[inline]
pub fn default_nonbasic_status(lower: f64, upper: f64, rc: f64) -> BasisStatus {
    let lo_fin = lower.is_finite();
    let hi_fin = upper.is_finite();
    match (lo_fin, hi_fin) {
        (true, true) => {
            if (upper - lower).abs() <= 1e-14 {
                BasisStatus::Fixed
            } else if rc >= 0.0 {
                BasisStatus::AtLower
            } else {
                BasisStatus::AtUpper
            }
        }
        (true, false) => BasisStatus::AtLower,
        (false, true) => BasisStatus::AtUpper,
        (false, false) => BasisStatus::Free,
    }
}
