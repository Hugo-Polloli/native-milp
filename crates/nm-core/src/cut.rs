use crate::problem::RowSense;

/// Family/origin of a cutting plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CutKind {
    Gmi = 0,
    Mir = 1,
    Cover = 2,
    Clique = 3,
    ZeroHalf = 4,
    Conflict = 5,
}

/// Linear cutting plane `sum_k coeffs[k] * x[indices[k]] (<= | >= | ==) rhs`.
///
/// Stores cached `norm_l2` for fast efficacy and orthogonality filtering in cut pools.
#[derive(Debug, Clone, PartialEq)]
pub struct Cut {
    pub indices: Vec<u32>,
    pub coeffs: Vec<f64>,
    pub rhs: f64,
    pub sense: RowSense,
    pub kind: CutKind,
    pub is_local: bool,
    pub age: u32,
    pub norm_l2: f64,
}

impl Cut {
    /// Creates a new globally valid cut and computes its L2 norm.
    pub fn new(
        indices: Vec<u32>,
        coeffs: Vec<f64>,
        rhs: f64,
        sense: RowSense,
        kind: CutKind,
    ) -> Self {
        assert_eq!(
            indices.len(),
            coeffs.len(),
            "Cut indices and coeffs must have equal length"
        );
        let norm_l2 = coeffs.iter().map(|&v| v * v).sum::<f64>().sqrt();
        Self {
            indices,
            coeffs,
            rhs,
            sense,
            kind,
            is_local: false,
            age: 0,
            norm_l2,
        }
    }

    /// Number of nonzeros in the cut.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Recomputes cached `norm_l2` after manual coefficient edits.
    #[inline]
    pub fn recompute_norm(&mut self) {
        self.norm_l2 = self.coeffs.iter().map(|&v| v * v).sum::<f64>().sqrt();
    }

    /// Sorts indices ascending, sums duplicates, drops entries with `|coeff| <= drop_tol`,
    /// and updates `norm_l2`.
    pub fn canonicalize(&mut self, drop_tol: f64) {
        let n = self.indices.len();
        if n == 0 {
            self.norm_l2 = 0.0;
            return;
        }
        let mut pairs: Vec<(u32, f64)> = self
            .indices
            .iter()
            .copied()
            .zip(self.coeffs.iter().copied())
            .collect();
        pairs.sort_unstable_by_key(|&(idx, _)| idx);

        self.indices.clear();
        self.coeffs.clear();
        let mut cur_i = pairs[0].0;
        let mut cur_v = pairs[0].1;
        for &(idx, val) in &pairs[1..] {
            if idx == cur_i {
                cur_v += val;
            } else {
                if cur_v.abs() > drop_tol {
                    self.indices.push(cur_i);
                    self.coeffs.push(cur_v);
                }
                cur_i = idx;
                cur_v = val;
            }
        }
        if cur_v.abs() > drop_tol {
            self.indices.push(cur_i);
            self.coeffs.push(cur_v);
        }
        self.recompute_norm();
    }

    /// Converts a `Ge` cut `a^T x >= b` into an equivalent `Le` cut `-a^T x <= -b`.
    pub fn to_le(&mut self) {
        if self.sense == RowSense::Ge {
            for c in &mut self.coeffs {
                *c = -*c;
            }
            self.rhs = -self.rhs;
            self.sense = RowSense::Le;
        }
    }

    /// Scales the cut so `norm_l2 == 1.0` (no-op if `norm_l2 == 0.0`).
    pub fn scale_to_unit_norm(&mut self) {
        if self.norm_l2 > 0.0 {
            let inv = 1.0 / self.norm_l2;
            for c in &mut self.coeffs {
                *c *= inv;
            }
            self.rhs *= inv;
            self.norm_l2 = 1.0;
        }
    }

    /// Evaluates the linear activity `a^T x`.
    #[inline]
    pub fn activity(&self, x: &[f64]) -> f64 {
        let mut sum = 0.0;
        for (&idx, &c) in self.indices.iter().zip(self.coeffs.iter()) {
            sum += c * x[idx as usize];
        }
        sum
    }

    /// Returns the non-negative cut violation at `x`.
    #[inline]
    pub fn violation(&self, x: &[f64]) -> f64 {
        let act = self.activity(x);
        match self.sense {
            RowSense::Le => (act - self.rhs).max(0.0),
            RowSense::Ge => (self.rhs - act).max(0.0),
            RowSense::Eq => (act - self.rhs).abs(),
            RowSense::Range => (act - self.rhs).max(0.0),
        }
    }

    /// Euclidean distance from `x` to the cut hyperplane: `violation(x) / ||a||_2`.
    #[inline]
    pub fn efficacy(&self, x: &[f64]) -> f64 {
        if self.norm_l2 == 0.0 {
            0.0
        } else {
            self.violation(x) / self.norm_l2
        }
    }

    /// Computes cosine parallelism `|a_1^T a_2| / (||a_1||_2 * ||a_2||_2)` in `[0.0, 1.0]`.
    ///
    /// Uses an `O(nnz_1 + nnz_2)` merge scan when both cuts have strictly sorted indices,
    /// falling back to sorted temporary merge otherwise.
    pub fn parallelism(&self, other: &Cut) -> f64 {
        let denom = self.norm_l2 * other.norm_l2;
        if denom == 0.0 {
            return 0.0;
        }
        let dot = if is_strictly_sorted(&self.indices) && is_strictly_sorted(&other.indices) {
            sorted_sparse_dot(&self.indices, &self.coeffs, &other.indices, &other.coeffs)
        } else {
            let mut a: Vec<(u32, f64)> = self
                .indices
                .iter()
                .copied()
                .zip(self.coeffs.iter().copied())
                .collect();
            let mut b: Vec<(u32, f64)> = other
                .indices
                .iter()
                .copied()
                .zip(other.coeffs.iter().copied())
                .collect();
            a.sort_unstable_by_key(|&(i, _)| i);
            b.sort_unstable_by_key(|&(i, _)| i);
            let mut sum = 0.0;
            let (mut i, mut j) = (0, 0);
            while i < a.len() && j < b.len() {
                let ia = a[i].0;
                let ib = b[j].0;
                if ia == ib {
                    let mut va = a[i].1;
                    i += 1;
                    while i < a.len() && a[i].0 == ia {
                        va += a[i].1;
                        i += 1;
                    }
                    let mut vb = b[j].1;
                    j += 1;
                    while j < b.len() && b[j].0 == ib {
                        vb += b[j].1;
                        j += 1;
                    }
                    sum += va * vb;
                } else if ia < ib {
                    i += 1;
                } else {
                    j += 1;
                }
            }
            sum
        };
        (dot.abs() / denom).clamp(0.0, 1.0)
    }

    /// Orthogonality score `1.0 - parallelism(other)` in `[0.0, 1.0]`.
    #[inline]
    pub fn orthogonality(&self, other: &Cut) -> f64 {
        1.0 - self.parallelism(other)
    }

    /// Coefficient dynamism `max(|a_j|) / min(|a_j|)` across nonzero entries (or `1.0` if empty).
    pub fn dynamic_range(&self) -> f64 {
        let mut min_a = f64::INFINITY;
        let mut max_a = 0.0_f64;
        for &c in &self.coeffs {
            let ac = c.abs();
            if ac > 0.0 {
                min_a = min_a.min(ac);
                max_a = max_a.max(ac);
            }
        }
        if max_a == 0.0 || !min_a.is_finite() {
            1.0
        } else {
            max_a / min_a
        }
    }
}

#[inline]
fn is_strictly_sorted(indices: &[u32]) -> bool {
    indices.windows(2).all(|w| w[0] < w[1])
}

#[inline]
fn sorted_sparse_dot(idx_a: &[u32], val_a: &[f64], idx_b: &[u32], val_b: &[f64]) -> f64 {
    let mut sum = 0.0;
    let (mut i, mut j) = (0, 0);
    while i < idx_a.len() && j < idx_b.len() {
        let ia = idx_a[i];
        let ib = idx_b[j];
        if ia == ib {
            sum += val_a[i] * val_b[j];
            i += 1;
            j += 1;
        } else if ia < ib {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cut_activity_efficacy_and_parallelism() {
        let mut c1 = Cut::new(
            vec![0, 1],
            vec![3.0, 4.0],
            5.0,
            RowSense::Le,
            CutKind::Gmi,
        );
        assert!((c1.norm_l2 - 5.0).abs() < 1e-12);
        let x = [2.0, 1.0];
        assert_eq!(c1.activity(&x), 10.0);
        assert_eq!(c1.violation(&x), 5.0);
        assert!((c1.efficacy(&x) - 1.0).abs() < 1e-12);

        let c2 = Cut::new(
            vec![0, 1],
            vec![6.0, 8.0],
            10.0,
            RowSense::Le,
            CutKind::Mir,
        );
        assert!((c1.parallelism(&c2) - 1.0).abs() < 1e-12);
        assert!(c1.orthogonality(&c2).abs() < 1e-12);

        let c3 = Cut::new(
            vec![0, 1],
            vec![-4.0, 3.0],
            1.0,
            RowSense::Le,
            CutKind::Cover,
        );
        assert!(c1.parallelism(&c3).abs() < 1e-12);
        assert!((c1.orthogonality(&c3) - 1.0).abs() < 1e-12);

        c1.scale_to_unit_norm();
        assert!((c1.norm_l2 - 1.0).abs() < 1e-12);
        assert!((c1.efficacy(&x) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cut_canonicalize_and_to_le() {
        let mut c = Cut::new(
            vec![3, 1, 3],
            vec![2.0, 1.0, -2.0],
            4.0,
            RowSense::Ge,
            CutKind::Clique,
        );
        c.canonicalize(1e-12);
        assert_eq!(c.indices, vec![1]);
        assert_eq!(c.coeffs, vec![1.0]);
        c.to_le();
        assert_eq!(c.sense, RowSense::Le);
        assert_eq!(c.coeffs, vec![-1.0]);
        assert_eq!(c.rhs, -4.0);
    }
}
