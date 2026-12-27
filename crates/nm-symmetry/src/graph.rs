//! Colored bipartite graph construction for MILP formulation symmetry detection.
//!
//! Represents a MILP `(obj, lower, upper, var_types, row_sense, rhs, range_val, A)` as a
//! vertex-and-edge-colored bipartite graph:
//! - Column vertices `0..n_cols` colored by `(var_type, obj, lower, upper, col_degree, optional_tag)`
//! - Row vertices `n_cols..n_cols + n_rows` colored by `(row_sense, rhs, range_val, row_lo, row_hi, row_degree)`
//! - Undirected bipartite edges colored by compact quantized coefficient IDs `edge_color: u32`.

use std::collections::HashMap;
use std::time::Instant;

use nm_core::{CoreError, CscMatrix, CsrMatrix, MipProblem};

/// Canonicalized, hashable, totally ordered representation of an `f64` value
/// under an absolute/relative tolerance `tol`.
///
/// Handles `-0.0 == +0.0`, `-inf`, `+inf`, and arbitrary finite magnitudes without overflow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum QuantizedFloat {
    NegInf,
    /// Finite nonzero value quantized via `(sign, exp2_or_tag, mantissa_q)`.
    /// Ordered consistently for deterministic sorting.
    FiniteNeg(i32, u64),
    Zero,
    FinitePos(i32, u64),
    PosInf,
}

/// Quantizes `val` into a canonical `QuantizedFloat` bucket using tolerance `tol`.
///
/// - If `tol <= 0.0`, uses exact IEEE-754 bit equality (with `-0.0` normalized to `Zero`).
/// - If `tol > 0.0`, treats `|val| <= tol` as `Zero` and rounds nonzero finite values
///   to precision matching `tol` (both absolute for `|val| < 1` and relative for `|val| >= 1`).
pub fn quantize_f64(val: f64, tol: f64) -> QuantizedFloat {
    if val.is_nan() {
        // Validated MipProblem never contains NaN; map defensively.
        return QuantizedFloat::PosInf;
    }
    if val == f64::NEG_INFINITY {
        return QuantizedFloat::NegInf;
    }
    if val == f64::INFINITY {
        return QuantizedFloat::PosInf;
    }
    if val == 0.0 || (tol > 0.0 && val.abs() <= tol) {
        return QuantizedFloat::Zero;
    }

    let neg = val.is_sign_negative();
    let abs_v = val.abs();

    let (exp_key, mant_key) = if tol <= 0.0 {
        let bits = abs_v.to_bits();
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let mant = bits & ((1u64 << 52) - 1);
        (exp, mant)
    } else if abs_v < 1.0 {
        // Absolute quantization in (tol, 1.0): use a fixed bin width = tol.
        // Clamp inverse tolerance so integer conversion cannot overflow u64.
        let inv = (1.0 / tol).min(1e15);
        let q = (abs_v * inv).round() as u64;
        if q == 0 {
            return QuantizedFloat::Zero;
        }
        (i32::MIN + 1, q)
    } else {
        // Relative quantization for |val| >= 1.0 using base-2 scientific decomposition:
        // abs_v = m * 2^e with m in [1.0, 2.0).
        let bits = abs_v.to_bits();
        let mut exp = (((bits >> 52) & 0x7ff) as i32) - 1023;
        let mant_bits = bits & ((1u64 << 52) - 1);
        let m = f64::from_bits((1023u64 << 52) | mant_bits);
        let scale = (1.0 / tol).clamp(1.0, (1u64 << 44) as f64);
        let mut q = (m * scale).round() as u64;
        let two_scale = (2.0 * scale).round() as u64;
        if q >= two_scale {
            q = scale.round() as u64;
            exp += 1;
        }
        (exp, q)
    };

    if neg {
        // Reverse order for negative numbers so QuantizedFloat::Ord matches numeric order.
        QuantizedFloat::FiniteNeg(-exp_key, u64::MAX - mant_key)
    } else {
        QuantizedFloat::FinitePos(exp_key, mant_key)
    }
}

/// Checks whether two finite `f64` values (objective, rhs, range_val, matrix coeff) match
/// within combined absolute/relative tolerance `tol`.
#[inline]
pub fn approx_eq_val(a: f64, b: f64, tol: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    if tol <= 0.0 {
        return false;
    }
    let scale = 1.0_f64.max(a.abs()).max(b.abs());
    (a - b).abs() <= tol * scale
}

/// Checks whether two bound values (which may be `-inf`, `+inf`, or finite) match within `tol`.
#[inline]
pub fn approx_eq_bound(a: f64, b: f64, tol: f64) -> bool {
    if a == b {
        return true;
    }
    if a.is_infinite() || b.is_infinite() || a.is_nan() || b.is_nan() {
        return false;
    }
    approx_eq_val(a, b, tol)
}

/// Vertex-and-edge-colored bipartite graph representation of a MILP.
///
/// Vertices `0..n_cols` represent columns (variables); vertices `n_cols..n_cols + n_rows`
/// represent constraint rows. Every vertex has an initial color in `0..num_init_colors`
/// where column colors and row colors are strictly disjoint.
#[derive(Debug, Clone)]
pub struct BipartiteSymGraph {
    pub n_cols: usize,
    pub n_rows: usize,
    /// Total vertices `n_cols + n_rows`.
    pub n_verts: usize,
    /// Initial color ID for each vertex `0..n_verts`.
    pub init_color: Vec<u32>,
    /// Number of distinct initial vertex colors.
    pub num_init_colors: usize,
    /// Number of distinct edge coefficient colors.
    pub num_edge_colors: usize,
    /// Adjacency CSR pointers of length `n_verts + 1`.
    pub adj_ptr: Vec<usize>,
    /// Neighbor vertex IDs of length `2 * nnz`.
    pub adj_nbr: Vec<u32>,
    /// Edge color IDs aligned with `adj_nbr`, in `0..num_edge_colors`.
    pub adj_edge_color: Vec<u32>,
    /// Time spent building the colored graph (microseconds).
    pub build_time_us: u64,
}

impl BipartiteSymGraph {
    /// Builds the colored bipartite graph from `mip` with tolerance `coeff_tol`.
    pub fn from_mip(mip: &MipProblem, coeff_tol: f64) -> Result<Self, CoreError> {
        Self::from_mip_with_col_tags(mip, coeff_tol, &[])
    }

    /// Builds the colored bipartite graph from `mip`, optionally refining initial column
    /// colors with per-column tags (e.g. `1` for variables in `F_1` and `0` otherwise when
    /// computing an exact setwise stabilizer `G(F_1)`).
    pub fn from_mip_with_col_tags(
        mip: &MipProblem,
        coeff_tol: f64,
        col_tags: &[u32],
    ) -> Result<Self, CoreError> {
        let t0 = Instant::now();
        mip.validate()?;
        let n_cols = mip.n_cols();
        let n_rows = mip.n_rows();
        let n_verts = n_cols + n_rows;

        if !col_tags.is_empty() && col_tags.len() != n_cols {
            return Err(CoreError::DimensionMismatch {
                context: "BipartiteSymGraph::col_tags",
                expected: n_cols,
                actual: col_tags.len(),
            });
        }

        // Ensure canonical sorted, zero-free CSC and CSR views.
        let clean_csc_owned: Option<CscMatrix> = if mip.lp.csc.is_sorted_and_unique()
            && !mip.lp.csc.values.iter().any(|&v| v == 0.0)
        {
            None
        } else {
            let mut copy = mip.lp.csc.clone();
            copy.sort_and_dedup(0.0);
            Some(copy)
        };
        let csc: &CscMatrix = clean_csc_owned.as_ref().unwrap_or(&mip.lp.csc);

        let clean_csr_owned: Option<CsrMatrix> = if clean_csc_owned.is_none() {
            match mip.lp.csr() {
                Some(existing)
                    if existing.is_sorted_and_unique()
                        && existing.nnz() == csc.nnz()
                        && !existing.values.iter().any(|&v| v == 0.0) =>
                {
                    None
                }
                _ => Some(csc.to_csr()),
            }
        } else {
            Some(csc.to_csr())
        };
        let csr: &CsrMatrix = match (&clean_csr_owned, mip.lp.csr()) {
            (Some(c), _) => c,
            (None, Some(existing)) => existing,
            (None, None) => unreachable!("csr was initialized when mip.lp.csr() was None"),
        };

        // 1. Assign compact edge colors to all distinct quantized nonzero coefficients.
        let mut edge_color_map: HashMap<QuantizedFloat, u32> = HashMap::new();
        let mut col_edge_colors: Vec<u32> = Vec::with_capacity(csc.nnz());
        for &v in &csc.values {
            let q = quantize_f64(v, coeff_tol);
            let next_id = edge_color_map.len() as u32;
            let cid = *edge_color_map.entry(q).or_insert(next_id);
            col_edge_colors.push(cid);
        }

        // Canonicalize edge color IDs in deterministic ascending QuantizedFloat order so
        // color IDs never depend on HashMap iteration or column ordering.
        let num_edge_colors = edge_color_map.len();
        if num_edge_colors > 1 {
            let mut sorted_keys: Vec<(QuantizedFloat, u32)> =
                edge_color_map.iter().map(|(&k, &id)| (k, id)).collect();
            sorted_keys.sort_unstable_by_key(|&(k, _)| k);
            let mut remap = vec![0u32; num_edge_colors];
            for (new_id, &(_, old_id)) in sorted_keys.iter().enumerate() {
                remap[old_id as usize] = new_id as u32;
            }
            for ec in &mut col_edge_colors {
                *ec = remap[*ec as usize];
            }
            for (_, val) in edge_color_map.iter_mut() {
                *val = remap[*val as usize];
            }
        }

        // 2. Build bipartite adjacency CSR for all n_verts vertices.
        let total_edges = 2 * csc.nnz();
        let mut adj_ptr = Vec::with_capacity(n_verts + 1);
        let mut adj_nbr = Vec::with_capacity(total_edges);
        let mut adj_edge_color = Vec::with_capacity(total_edges);
        adj_ptr.push(0);

        // Column vertices 0..n_cols -> row neighbors (n_cols + r).
        let n_cols_u32 = n_cols as u32;
        for j in 0..n_cols {
            let start = csc.col_ptr[j];
            let end = csc.col_ptr[j + 1];
            for k in start..end {
                adj_nbr.push(n_cols_u32 + csc.row_idx[k]);
                adj_edge_color.push(col_edge_colors[k]);
            }
            adj_ptr.push(adj_nbr.len());
        }

        // Row vertices n_cols..n_verts -> column neighbors c.
        for i in 0..n_rows {
            let start = csr.row_ptr[i];
            let end = csr.row_ptr[i + 1];
            for k in start..end {
                adj_nbr.push(csr.col_idx[k]);
                let q = quantize_f64(csr.values[k], coeff_tol);
                let cid = edge_color_map[&q];
                adj_edge_color.push(cid);
            }
            adj_ptr.push(adj_nbr.len());
        }

        // 3. Assign deterministic initial vertex colors (column colors < row colors).
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct ColKey {
            tag: u32,
            var_type: u8,
            obj: QuantizedFloat,
            lower: QuantizedFloat,
            upper: QuantizedFloat,
            degree: u32,
        }

        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
        struct RowKey {
            sense: u8,
            rhs: QuantizedFloat,
            range_val: QuantizedFloat,
            row_lo: QuantizedFloat,
            row_hi: QuantizedFloat,
            degree: u32,
        }

        let mut init_color = vec![0u32; n_verts];
        let mut next_color: u32 = 0;

        if n_cols > 0 {
            let mut col_keys: Vec<(ColKey, u32)> = Vec::with_capacity(n_cols);
            for j in 0..n_cols {
                let tag = if col_tags.is_empty() { 0 } else { col_tags[j] };
                let deg = (adj_ptr[j + 1] - adj_ptr[j]) as u32;
                col_keys.push((
                    ColKey {
                        tag,
                        var_type: mip.var_types[j] as u8,
                        obj: quantize_f64(mip.lp.obj[j], coeff_tol),
                        lower: quantize_f64(mip.lp.lower[j], coeff_tol),
                        upper: quantize_f64(mip.lp.upper[j], coeff_tol),
                        degree: deg,
                    },
                    j as u32,
                ));
            }
            col_keys.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut prev = col_keys[0].0;
            init_color[col_keys[0].1 as usize] = next_color;
            for &(k, v) in &col_keys[1..] {
                if k != prev {
                    next_color += 1;
                    prev = k;
                }
                init_color[v as usize] = next_color;
            }
            next_color += 1;
        }

        if n_rows > 0 {
            let mut row_keys: Vec<(RowKey, u32)> = Vec::with_capacity(n_rows);
            for i in 0..n_rows {
                let v = n_cols + i;
                let deg = (adj_ptr[v + 1] - adj_ptr[v]) as u32;
                let (lo, hi) = mip.lp.row_bounds(i);
                row_keys.push((
                    RowKey {
                        sense: mip.lp.row_sense[i] as u8,
                        rhs: quantize_f64(mip.lp.rhs[i], coeff_tol),
                        range_val: quantize_f64(mip.lp.range_val[i], coeff_tol),
                        row_lo: quantize_f64(lo, coeff_tol),
                        row_hi: quantize_f64(hi, coeff_tol),
                        degree: deg,
                    },
                    v as u32,
                ));
            }
            row_keys.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            let mut prev = row_keys[0].0;
            init_color[row_keys[0].1 as usize] = next_color;
            for &(k, v) in &row_keys[1..] {
                if k != prev {
                    next_color += 1;
                    prev = k;
                }
                init_color[v as usize] = next_color;
            }
            next_color += 1;
        }

        let build_time_us = t0.elapsed().as_micros() as u64;
        Ok(Self {
            n_cols,
            n_rows,
            n_verts,
            init_color,
            num_init_colors: next_color as usize,
            num_edge_colors,
            adj_ptr,
            adj_nbr,
            adj_edge_color,
            build_time_us,
        })
    }

    /// Returns `(neighbors, edge_colors)` slices for vertex `v`.
    #[inline]
    pub fn neighbors(&self, v: usize) -> (&[u32], &[u32]) {
        let start = self.adj_ptr[v];
        let end = self.adj_ptr[v + 1];
        (&self.adj_nbr[start..end], &self.adj_edge_color[start..end])
    }
}
