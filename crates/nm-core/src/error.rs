use std::fmt;

/// Error type for core IR, sparse matrix, and postsolve invariants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    DimensionMismatch {
        context: &'static str,
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        context: &'static str,
        index: usize,
        limit: usize,
    },
    InvalidBounds {
        col: usize,
        lower: String,
        upper: String,
    },
    InvalidMatrix {
        reason: &'static str,
    },
    PostsolveError {
        reason: String,
    },
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            CoreError::IndexOutOfBounds {
                context,
                index,
                limit,
            } => write!(
                f,
                "index out of bounds in {context}: index {index} >= limit {limit}"
            ),
            CoreError::InvalidBounds { col, lower, upper } => {
                write!(f, "invalid bounds on column {col}: [{lower}, {upper}]")
            }
            CoreError::InvalidMatrix { reason } => write!(f, "invalid sparse matrix: {reason}"),
            CoreError::PostsolveError { reason } => write!(f, "postsolve error: {reason}"),
        }
    }
}

impl std::error::Error for CoreError {}
