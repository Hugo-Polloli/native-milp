//! Unified `native-milp` 1.0 CLI binary.
//!
//! Zero external dependencies (`std` only). Matches `bench/run_bench.py` and `bench/verify.py`
//! CLI flags, JSON/SOL output formats, canonical status strings, and exit codes.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use native_milp::{NativeMilpSolver, SolverConfig, SolverProfile};

struct CliArgs {
    input: PathBuf,
    threads: usize,
    time_limit_s: Option<f64>,
    node_limit: Option<u64>,
    mip_rel_gap: f64,
    mip_abs_gap: f64,
    profile: SolverProfile,
    seed: u64,
    sol_out: Option<PathBuf>,
    json_out: Option<PathBuf>,
    json_stdout: bool,
    quiet: bool,
    verbose: bool,
}

fn print_usage() {
    eprintln!(
        "native-milp {} - Pure-Rust MILP/LP Solver\n\
         \n\
         USAGE:\n\
           native-milp <INPUT.(mps|mps.gz|lp|lp.gz)> [OPTIONS]\n\
         \n\
         OPTIONS:\n\
           -t, --threads <N>          Worker threads (0 = auto up to 8 physical cores)\n\
               --time-limit <SEC>     Wall-clock time limit in seconds\n\
               --node-limit <N>       Maximum Branch-and-Bound nodes\n\
               --mip-rel-gap <FLOAT>  Relative optimality gap tolerance (default: 1e-4)\n\
               --mip-abs-gap <FLOAT>  Absolute optimality gap tolerance (default: 1e-6)\n\
               --profile <NAME>       Strategy profile: default, cuts-heavy, heur-heavy,\n\
                                      fast-tree, barrier-root (default: default)\n\
               --seed <U64>           Deterministic PRNG seed (default: 20261226)\n\
               --sol-out <PATH>       Write solution to PATH (.json or .sol)\n\
               --json-out <PATH>      Write JSON summary + telemetry to PATH\n\
               --json                 Print JSON summary + telemetry to stdout\n\
           -q, --quiet                Suppress human-readable stdout\n\
           -v, --verbose              Enable verbose progress logging\n\
           -h, --help                 Show this help message\n\
           -V, --version              Show version",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    if raw_args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let mut input: Option<PathBuf> = None;
    let mut threads: usize = 0;
    let mut time_limit_s: Option<f64> = None;
    let mut node_limit: Option<u64> = None;
    let mut mip_rel_gap: f64 = nm_core::MIP_REL_GAP_TOL;
    let mut mip_abs_gap: f64 = nm_core::MIP_ABS_GAP_TOL;
    let mut profile = SolverProfile::Default;
    let mut seed: u64 = 2026_1226;
    let mut sol_out: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;
    let mut json_stdout = false;
    let mut quiet = false;
    let mut verbose = false;

    let mut i = 0usize;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        let (flag, inline_val) = if let Some(eq_pos) = arg.find('=') {
            if arg.starts_with("--") {
                (&arg[..eq_pos], Some(&arg[eq_pos + 1..]))
            } else {
                (arg.as_str(), None)
            }
        } else {
            (arg.as_str(), None)
        };

        let mut next_val = |name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            if i + 1 >= raw_args.len() {
                return Err(format!("missing value for option {name}"));
            }
            i += 1;
            Ok(raw_args[i].clone())
        };

        match flag {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "-V" | "--version" => {
                println!("native-milp {}", env!("CARGO_PKG_VERSION"));
                process::exit(0);
            }
            "-t" | "--threads" => {
                let v = next_val(flag)?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value: '{v}'"))?;
            }
            "--time-limit" | "--timelimit" => {
                let v = next_val(flag)?;
                let secs = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --time-limit value: '{v}'"))?;
                if !secs.is_finite() || secs < 0.0 {
                    return Err(format!("--time-limit must be a non-negative finite number, got '{v}'"));
                }
                time_limit_s = Some(secs);
            }
            "--node-limit" | "--nodelimit" => {
                let v = next_val(flag)?;
                let lim = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --node-limit value: '{v}'"))?;
                node_limit = Some(lim);
            }
            "--mip-rel-gap" => {
                let v = next_val(flag)?;
                let g = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --mip-rel-gap value: '{v}'"))?;
                if !g.is_finite() || g < 0.0 {
                    return Err(format!("--mip-rel-gap must be non-negative finite, got '{v}'"));
                }
                mip_rel_gap = g;
            }
            "--mip-abs-gap" => {
                let v = next_val(flag)?;
                let g = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --mip-abs-gap value: '{v}'"))?;
                if !g.is_finite() || g < 0.0 {
                    return Err(format!("--mip-abs-gap must be non-negative finite, got '{v}'"));
                }
                mip_abs_gap = g;
            }
            "--profile" => {
                let v = next_val(flag)?;
                profile = SolverProfile::from_str_name(&v).ok_or_else(|| {
                    format!(
                        "unknown --profile '{v}' (expected: default, cuts-heavy, heur-heavy, fast-tree, barrier-root)"
                    )
                })?;
            }
            "--seed" => {
                let v = next_val(flag)?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value: '{v}'"))?;
            }
            "--sol-out" | "--sol" => {
                let v = next_val(flag)?;
                sol_out = Some(PathBuf::from(v));
            }
            "--json-out" => {
                let v = next_val(flag)?;
                json_out = Some(PathBuf::from(v));
            }
            "--json" => {
                json_stdout = true;
            }
            "-q" | "--quiet" => {
                quiet = true;
            }
            "-v" | "--verbose" => {
                verbose = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option '{other}'"));
            }
            positional => {
                if input.is_some() {
                    return Err(format!("unexpected extra positional argument '{positional}'"));
                }
                input = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    let input = input.ok_or_else(|| "missing input file path".to_string())?;
    Ok(CliArgs {
        input,
        threads,
        time_limit_s,
        node_limit,
        mip_rel_gap,
        mip_abs_gap,
        profile,
        seed,
        sol_out,
        json_out,
        json_stdout,
        quiet,
        verbose,
    })
}

fn write_file_creating_parents(path: &PathBuf, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    fs::write(path, content)
        .map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(msg) => {
            eprintln!("error: {msg}");
            process::exit(2);
        }
    };

    let mut cfg = SolverConfig::from_profile(args.profile);
    cfg.threads = args.threads;
    cfg.time_limit_s = args.time_limit_s;
    cfg.node_limit = args.node_limit;
    cfg.mip_rel_gap = args.mip_rel_gap;
    cfg.mip_abs_gap = args.mip_abs_gap;
    cfg.seed = args.seed;
    cfg.verbose = args.verbose;
    cfg.sync_subconfigs();

    let solver = NativeMilpSolver::new(cfg);
    let report = match solver.solve_file(&args.input) {
        Ok(r) => r,
        Err(err) => {
            eprintln!("error: {err}");
            process::exit(1);
        }
    };

    let summary_json = report.to_summary_json();

    if let Some(ref sol_path) = args.sol_out {
        let is_sol_text = sol_path
            .extension()
            .and_then(|s| s.to_str())
            .map(|e| e.eq_ignore_ascii_case("sol"))
            .unwrap_or(false);
        let payload = if is_sol_text {
            report.to_sol_text()
        } else {
            report.to_solution_json()
        };
        if let Err(msg) = write_file_creating_parents(sol_path, &payload) {
            eprintln!("error: {msg}");
            process::exit(1);
        }
    }

    if let Some(ref json_path) = args.json_out {
        if let Err(msg) = write_file_creating_parents(json_path, &summary_json) {
            eprintln!("error: {msg}");
            process::exit(1);
        }
    }

    if args.json_stdout {
        println!("{summary_json}");
    } else if !args.quiet {
        println!("{}", report.format_human_summary());
    }
}
