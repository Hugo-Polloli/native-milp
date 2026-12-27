//! Gomory Mixed-Integer (GMI) and Complemented Mixed-Integer Rounding (c-MIR)
//! cutting-plane generators for `native-milp`.
//!
//! Pure Rust with zero external dependencies (`nm-core` and `std` only).
//! Every generated `nm_core::Cut` enforces strict numerical hygiene and conservative
//! bound-based coefficient cleaning so valid integer solutions are never cut off.

pub mod gmi;
pub mod hygiene;
pub mod mir;

pub use gmi::{
    generate_gmi_cut, generate_gmi_cuts, gmi_multiplier_cont, gmi_multiplier_int, GmiConfig,
    GmiGenerator, GmiStats, LogicalConvention, TableauRow,
};
pub use hygiene::{finalize_le_cut, CutHygieneConfig, RejectReason};
pub use mir::{
    generate_mir_cuts, mir_function, MirConfig, MirGenerator, MirStats, VarBound, VarBoundKind,
    VarBoundTable,
};
