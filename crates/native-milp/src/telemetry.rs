//! Structured solve telemetry, canonical status formatting, and zero-dependency JSON / SOL
//! serializers compatible with `bench/run_bench.py` and `bench/verify.py`.

use std::fmt::Write as FmtWrite;

use nm_core::{MipSolution, MipStatus, Sense};

use crate::config::SolverProfile;
use crate::convert::FeasibilityMetrics;

/// Maps `nm_core::MipStatus` to the exact canonical status tokens expected by `bench/run_bench.py`
/// and `bench/verify.py`.
#[inline]
pub const fn status_to_canonical(status: MipStatus) -> &'static str {
    match status {
        MipStatus::Optimal => "Optimal",
        MipStatus::Feasible => "Feasible",
        MipStatus::Infeasible => "Infeasible",
        MipStatus::Unbounded => "Unbounded",
        MipStatus::InfeasibleOrUnbounded => "UnboundedOrInfeasible",
        MipStatus::TimeLimit => "TimeLimit",
        MipStatus::NodeLimit => "NodeLimit",
        MipStatus::NumericalError => "NumericalError",
        MipStatus::NotSolved => "NotSolved",
    }
}

/// Per-stage wall-clock timing breakdown in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct StageTimings {
    pub parse_ms: f64,
    pub presolve_ms: f64,
    pub root_lp_ms: f64,
    pub root_cuts_ms: f64,
    pub root_heur_ms: f64,
    pub lns_ms: f64,
    pub bb_ms: f64,
    pub postsolve_ms: f64,
    pub total_ms: f64,
}

/// Complete solve telemetry exported via JSON summary and programmatic API.
#[derive(Debug, Clone)]
pub struct SolveTelemetry {
    pub timings: StageTimings,
    pub nodes: u64,
    pub lp_iters: u64,
    pub cuts_added: u64,
    pub conflicts_learned: u64,
    pub restarts: u64,
    pub lns_improvements: u64,
    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub reduced_rows: usize,
    pub reduced_cols: usize,
    pub reduced_nnz: usize,
    pub effective_workers: usize,
    pub threads_requested: usize,
    pub profile: SolverProfile,
    pub seed: u64,
    pub used_barrier: bool,
    pub polish_applied: bool,
    pub feasibility: FeasibilityMetrics,
}

impl Default for SolveTelemetry {
    fn default() -> Self {
        Self {
            timings: StageTimings::default(),
            nodes: 0,
            lp_iters: 0,
            cuts_added: 0,
            conflicts_learned: 0,
            restarts: 0,
            lns_improvements: 0,
            orig_rows: 0,
            orig_cols: 0,
            orig_nnz: 0,
            reduced_rows: 0,
            reduced_cols: 0,
            reduced_nnz: 0,
            effective_workers: 1,
            threads_requested: 0,
            profile: SolverProfile::Default,
            seed: 2026_1226,
            used_barrier: false,
            polish_applied: false,
            feasibility: FeasibilityMetrics::default(),
        }
    }
}

/// Full outcome of [`crate::NativeMilpSolver::solve`] or [`crate::NativeMilpSolver::solve_file`].
#[derive(Debug, Clone)]
pub struct SolveReport {
    pub instance_name: String,
    pub sense: Sense,
    pub status: MipStatus,
    pub obj: Option<f64>,
    pub dual_bound: Option<f64>,
    pub gap: Option<f64>,
    pub primal: Option<Vec<f64>>,
    pub col_names: Vec<String>,
    pub telemetry: SolveTelemetry,
}

impl SolveReport {
    /// Converts this report into an `nm_core::MipSolution`.
    pub fn to_mip_solution(&self) -> MipSolution {
        let (default_obj, default_db) = match self.sense {
            Sense::Min => (f64::INFINITY, f64::NEG_INFINITY),
            Sense::Max => (f64::NEG_INFINITY, f64::INFINITY),
        };
        MipSolution {
            status: self.status,
            primal: self.primal.clone().unwrap_or_default(),
            obj: self.obj.unwrap_or(default_obj),
            dual_bound: self.dual_bound.unwrap_or(default_db),
            gap: self.gap.unwrap_or(f64::INFINITY),
            nodes: self.telemetry.nodes,
            solve_time_s: self.telemetry.timings.total_ms / 1000.0,
            lp_iters: self.telemetry.lp_iters,
        }
    }

    /// Serializes the structured summary and stage telemetry as a single-line valid JSON object
    /// compatible with `bench/run_bench.py`.
    pub fn to_summary_json(&self) -> String {
        let t = &self.telemetry;
        let tm = &t.timings;
        let solve_time_s = tm.total_ms / 1000.0;
        let sense_str = match self.sense {
            Sense::Min => "min",
            Sense::Max => "max",
        };

        let mut out = String::with_capacity(512);
        out.push('{');
        push_kv_str(&mut out, "instance", &self.instance_name, true);
        push_kv_str(&mut out, "sense", sense_str, false);
        push_kv_str(&mut out, "status", status_to_canonical(self.status), false);
        push_kv_opt_f64(&mut out, "obj", self.obj, false);
        push_kv_opt_f64(&mut out, "dual_bound", self.dual_bound, false);
        push_kv_opt_f64(&mut out, "gap", self.gap, false);
        push_kv_f64(&mut out, "solve_time_s", solve_time_s, false);
        push_kv_f64(&mut out, "parse_ms", tm.parse_ms, false);
        push_kv_f64(&mut out, "presolve_ms", tm.presolve_ms, false);
        push_kv_f64(&mut out, "root_lp_ms", tm.root_lp_ms, false);
        push_kv_f64(&mut out, "root_cuts_ms", tm.root_cuts_ms, false);
        push_kv_f64(&mut out, "root_heur_ms", tm.root_heur_ms, false);
        push_kv_f64(&mut out, "lns_ms", tm.lns_ms, false);
        push_kv_f64(&mut out, "bb_ms", tm.bb_ms, false);
        push_kv_f64(&mut out, "postsolve_ms", tm.postsolve_ms, false);
        push_kv_f64(&mut out, "total_ms", tm.total_ms, false);
        push_kv_u64(&mut out, "nodes", t.nodes, false);
        push_kv_u64(&mut out, "lp_iters", t.lp_iters, false);
        push_kv_u64(&mut out, "cuts_added", t.cuts_added, false);
        push_kv_u64(&mut out, "conflicts_learned", t.conflicts_learned, false);
        push_kv_u64(&mut out, "restarts", t.restarts, false);
        push_kv_u64(&mut out, "lns_improvements", t.lns_improvements, false);
        push_kv_u64(&mut out, "orig_rows", t.orig_rows as u64, false);
        push_kv_u64(&mut out, "orig_cols", t.orig_cols as u64, false);
        push_kv_u64(&mut out, "orig_nnz", t.orig_nnz as u64, false);
        push_kv_u64(&mut out, "reduced_rows", t.reduced_rows as u64, false);
        push_kv_u64(&mut out, "reduced_cols", t.reduced_cols as u64, false);
        push_kv_u64(&mut out, "reduced_nnz", t.reduced_nnz as u64, false);
        push_kv_u64(&mut out, "threads", t.threads_requested as u64, false);
        push_kv_u64(&mut out, "effective_workers", t.effective_workers as u64, false);
        push_kv_str(&mut out, "profile", t.profile.as_str(), false);
        push_kv_u64(&mut out, "seed", t.seed, false);
        push_kv_bool(&mut out, "used_barrier", t.used_barrier, false);
        push_kv_bool(&mut out, "polish_applied", t.polish_applied, false);
        if self.primal.is_some() {
            push_kv_f64(&mut out, "max_bound_viol", t.feasibility.max_bound_viol, false);
            push_kv_f64(&mut out, "max_int_viol", t.feasibility.max_int_viol, false);
            push_kv_f64(&mut out, "max_row_viol", t.feasibility.max_row_viol, false);
        }
        out.push('}');
        out
    }

    /// Serializes the full JSON solution payload for `--sol-out *.json`, compatible with
    /// `bench/run_bench.py` and `bench/verify.py`.
    ///
    /// Includes `"values": { "<col_name>": <f64>, ... }` if and only if a verified feasible
    /// primal solution is available and status is not Infeasible / Unbounded.
    pub fn to_solution_json(&self) -> String {
        let mut out = String::with_capacity(
            256 + self.primal.as_ref().map_or(0, |p| p.len().saturating_mul(24)),
        );
        out.push('{');
        push_kv_str(&mut out, "status", status_to_canonical(self.status), true);
        push_kv_opt_f64(&mut out, "obj", self.obj, false);
        push_kv_opt_f64(&mut out, "dual_bound", self.dual_bound, false);
        push_kv_opt_f64(&mut out, "gap", self.gap, false);
        push_kv_f64(
            &mut out,
            "solve_time_s",
            self.telemetry.timings.total_ms / 1000.0,
            false,
        );
        push_kv_u64(&mut out, "nodes", self.telemetry.nodes, false);
        push_kv_u64(&mut out, "lp_iters", self.telemetry.lp_iters, false);

        if let Some(ref x) = self.primal {
            if !matches!(
                self.status,
                MipStatus::Infeasible
                    | MipStatus::Unbounded
                    | MipStatus::InfeasibleOrUnbounded
            ) {
                out.push_str(",\"values\":{");
                for (j, &val) in x.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    if j < self.col_names.len() {
                        push_json_string(&mut out, &self.col_names[j]);
                    } else {
                        let _ = write!(out, "\"x{j}\"");
                    }
                    out.push(':');
                    push_json_f64(&mut out, val);
                }
                out.push('}');
            }
        }
        out.push('}');
        out
    }

    /// Serializes the solution in standard MIPLIB `.sol` text format.
    pub fn to_sol_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=status= {}", status_to_canonical(self.status));
        if let Some(obj) = self.obj {
            if obj.is_finite() {
                let _ = writeln!(out, "=obj= {:.17e}", normalize_zero(obj));
            }
        }
        if let Some(db) = self.dual_bound {
            if db.is_finite() {
                let _ = writeln!(out, "=dual_bound= {:.17e}", normalize_zero(db));
            }
        }
        if let Some(ref x) = self.primal {
            if !matches!(
                self.status,
                MipStatus::Infeasible
                    | MipStatus::Unbounded
                    | MipStatus::InfeasibleOrUnbounded
            ) {
                for (j, &val) in x.iter().enumerate() {
                    if val.abs() == 0.0 {
                        continue;
                    }
                    if j < self.col_names.len() {
                        let _ = writeln!(out, "{} {:.17e}", self.col_names[j], normalize_zero(val));
                    } else {
                        let _ = writeln!(out, "x{j} {:.17e}", normalize_zero(val));
                    }
                }
            }
        }
        out
    }

    /// Formats a concise human-readable solve summary for non-JSON CLI invocations.
    pub fn format_human_summary(&self) -> String {
        let t = &self.telemetry;
        let tm = &t.timings;
        let obj_s = self
            .obj
            .map(|v| format!("{v:.9}"))
            .unwrap_or_else(|| "-".to_string());
        let db_s = self
            .dual_bound
            .map(|v| format!("{v:.9}"))
            .unwrap_or_else(|| "-".to_string());
        let gap_s = self
            .gap
            .map(|v| format!("{:.4}%", v * 100.0))
            .unwrap_or_else(|| "-".to_string());
        format!(
            "native-milp [{}] status={} obj={} dual_bound={} gap={} nodes={} lp_iters={} cuts={} restarts={} time={:.3}s (parse={:.1}ms pre={:.1}ms lp={:.1}ms cuts={:.1}ms heur={:.1}ms lns={:.1}ms bb={:.1}ms post={:.1}ms) workers={}",
            t.profile.as_str(),
            status_to_canonical(self.status),
            obj_s,
            db_s,
            gap_s,
            t.nodes,
            t.lp_iters,
            t.cuts_added,
            t.restarts,
            tm.total_ms / 1000.0,
            tm.parse_ms,
            tm.presolve_ms,
            tm.root_lp_ms,
            tm.root_cuts_ms,
            tm.root_heur_ms,
            tm.lns_ms,
            tm.bb_ms,
            tm.postsolve_ms,
            t.effective_workers,
        )
    }
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_json_f64(out: &mut String, val: f64) {
    if val.is_finite() {
        let v = normalize_zero(val);
        let _ = write!(out, "{v}");
    } else {
        out.push_str("null");
    }
}

fn push_key(out: &mut String, key: &str, first: bool) {
    if !first {
        out.push(',');
    }
    push_json_string(out, key);
    out.push(':');
}

fn push_kv_str(out: &mut String, key: &str, val: &str, first: bool) {
    push_key(out, key, first);
    push_json_string(out, val);
}

fn push_kv_f64(out: &mut String, key: &str, val: f64, first: bool) {
    push_key(out, key, first);
    push_json_f64(out, val);
}

fn push_kv_opt_f64(out: &mut String, key: &str, val: Option<f64>, first: bool) {
    push_key(out, key, first);
    match val {
        Some(v) if v.is_finite() => push_json_f64(out, v),
        _ => out.push_str("null"),
    }
}

fn push_kv_u64(out: &mut String, key: &str, val: u64, first: bool) {
    push_key(out, key, first);
    let _ = write!(out, "{val}");
}

fn push_kv_bool(out: &mut String, key: &str, val: bool, first: bool) {
    push_key(out, key, first);
    out.push_str(if val { "true" } else { "false" });
}
