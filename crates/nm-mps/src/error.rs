use std::fmt;
use std::io;

/// Unified error type for gzip/DEFLATE, MPS, and LP parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MpsError {
    Io(String),
    InvalidGzipHeader(String),
    InvalidDeflate(String),
    CrcMismatch { expected: u32, actual: u32 },
    IsizeMismatch { expected: u32, actual: u32 },
    InvalidUtf8 { line: usize, detail: String },
    ParseError { line: usize, detail: String },
    UnsupportedBoundType { line: usize, bound_type: String },
    UnsupportedSection { line: usize, section: String },
    UnexpectedEof(String),
}

impl fmt::Display for MpsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MpsError::Io(msg) => write!(f, "I/O error: {}", msg),
            MpsError::InvalidGzipHeader(msg) => write!(f, "invalid gzip header: {}", msg),
            MpsError::InvalidDeflate(msg) => write!(f, "invalid DEFLATE stream: {}", msg),
            MpsError::CrcMismatch { expected, actual } => {
                write!(
                    f,
                    "gzip CRC32 mismatch: expected 0x{:08x}, computed 0x{:08x}",
                    expected, actual
                )
            }
            MpsError::IsizeMismatch { expected, actual } => {
                write!(
                    f,
                    "gzip ISIZE mismatch: expected {}, actual {}",
                    expected, actual
                )
            }
            MpsError::InvalidUtf8 { line, detail } => {
                write!(f, "invalid UTF-8 at line {}: {}", line, detail)
            }
            MpsError::ParseError { line, detail } => {
                write!(f, "parse error at line {}: {}", line, detail)
            }
            MpsError::UnsupportedBoundType { line, bound_type } => {
                write!(
                    f,
                    "unsupported MPS bound type '{}' at line {} (semi-continuous/semi-integer bounds are not supported)",
                    bound_type, line
                )
            }
            MpsError::UnsupportedSection { line, section } => {
                write!(
                    f,
                    "unsupported MPS section '{}' at line {} (SOS, indicator, quadratic, lazy, and user-cut sections are not supported)",
                    section, line
                )
            }
            MpsError::UnexpectedEof(msg) => write!(f, "unexpected end of input: {}", msg),
        }
    }
}

impl std::error::Error for MpsError {}

impl From<io::Error> for MpsError {
    fn from(err: io::Error) -> Self {
        MpsError::Io(err.to_string())
    }
}
