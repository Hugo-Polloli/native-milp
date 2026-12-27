/// Simplex basis status for a structural variable (column) or logical slack (row).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BasisStatus {
    /// Variable is in the basis.
    Basic = 0,
    /// Nonbasic variable fixed at its finite lower bound.
    AtLower = 1,
    /// Nonbasic variable fixed at its finite upper bound.
    AtUpper = 2,
    /// Nonbasic free variable (infinite lower and upper bounds, fixed at 0).
    Free = 3,
    /// Nonbasic fixed variable (`lower == upper`).
    Fixed = 4,
}

impl BasisStatus {
    /// Returns true if this variable is basic.
    #[inline]
    pub fn is_basic(self) -> bool {
        self == BasisStatus::Basic
    }
}

/// Complete simplex basis state for an `m x n` LP.
///
/// Variable indexing convention in `basic_vars`:
/// - `0..n_cols`: structural column `j`
/// - `n_cols..n_cols + n_rows`: logical/slack variable for row `i = idx - n_cols`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Basis {
    pub col_status: Vec<BasisStatus>,
    pub row_status: Vec<BasisStatus>,
    /// Ordered list of basic variable indices (length `m` when synchronized).
    pub basic_vars: Vec<u32>,
}

impl Basis {
    /// Constructs an all-logical starting basis (all structural columns at lower bound,
    /// all row slacks basic).
    pub fn all_logical(n_rows: usize, n_cols: usize) -> Self {
        let col_status = vec![BasisStatus::AtLower; n_cols];
        let row_status = vec![BasisStatus::Basic; n_rows];
        let basic_vars = (0..n_rows).map(|i| (n_cols + i) as u32).collect();
        Self {
            col_status,
            row_status,
            basic_vars,
        }
    }

    /// Constructs a basis from explicit column and row statuses and populates `basic_vars`.
    pub fn new(col_status: Vec<BasisStatus>, row_status: Vec<BasisStatus>) -> Self {
        let mut basis = Self {
            col_status,
            row_status,
            basic_vars: Vec::new(),
        };
        basis.rebuild_basic_vars();
        basis
    }

    /// Rebuilds `basic_vars` by scanning `col_status` followed by `row_status`.
    pub fn rebuild_basic_vars(&mut self) {
        self.basic_vars.clear();
        self.basic_vars.reserve(self.row_status.len());
        let n_cols = self.col_status.len();
        for (j, &st) in self.col_status.iter().enumerate() {
            if st == BasisStatus::Basic {
                self.basic_vars.push(j as u32);
            }
        }
        for (i, &st) in self.row_status.iter().enumerate() {
            if st == BasisStatus::Basic {
                self.basic_vars.push((n_cols + i) as u32);
            }
        }
    }

    /// Counts how many variables are currently marked `Basic`.
    pub fn n_basic(&self) -> usize {
        let c = self
            .col_status
            .iter()
            .filter(|&&s| s == BasisStatus::Basic)
            .count();
        let r = self
            .row_status
            .iter()
            .filter(|&&s| s == BasisStatus::Basic)
            .count();
        c + r
    }

    /// Checks dimension consistency and verifies that exactly `n_rows` variables are basic.
    pub fn is_valid(&self, n_rows: usize, n_cols: usize) -> bool {
        if self.col_status.len() != n_cols || self.row_status.len() != n_rows {
            return false;
        }
        if self.n_basic() != n_rows {
            return false;
        }
        if !self.basic_vars.is_empty() && self.basic_vars.len() != n_rows {
            return false;
        }
        let total = n_cols + n_rows;
        let mut seen = vec![false; total];
        for &v in &self.basic_vars {
            let vu = v as usize;
            if vu >= total {
                return false;
            }
            if seen[vu] {
                return false;
            }
            seen[vu] = true;
            let st = if vu < n_cols {
                self.col_status[vu]
            } else {
                self.row_status[vu - n_cols]
            };
            if st != BasisStatus::Basic {
                return false;
            }
        }
        true
    }

    /// Returns true if `var_idx` refers to a structural column (as opposed to a row slack).
    #[inline]
    pub fn is_structural(var_idx: u32, n_cols: usize) -> bool {
        (var_idx as usize) < n_cols
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_logical_basis_is_valid() {
        let b = Basis::all_logical(4, 6);
        assert!(b.is_valid(4, 6));
        assert_eq!(b.basic_vars, vec![6, 7, 8, 9]);
        assert!(!Basis::is_structural(6, 6));
        assert!(Basis::is_structural(5, 6));
    }

    #[test]
    fn custom_basis_rebuild_and_validation() {
        let cols = vec![
            BasisStatus::Basic,
            BasisStatus::AtLower,
            BasisStatus::AtUpper,
            BasisStatus::Basic,
        ];
        let rows = vec![BasisStatus::AtLower, BasisStatus::Basic, BasisStatus::Fixed];
        let b = Basis::new(cols, rows);
        assert!(b.is_valid(3, 4));
        assert_eq!(b.basic_vars, vec![0, 3, 5]);
    }

    #[test]
    fn basis_rejects_duplicate_basic_vars() {
        let mut b = Basis::new(
            vec![BasisStatus::Basic, BasisStatus::Basic],
            vec![BasisStatus::AtLower, BasisStatus::AtLower],
        );
        assert!(b.is_valid(2, 2));
        b.basic_vars = vec![0, 0];
        assert!(!b.is_valid(2, 2));
    }
}
