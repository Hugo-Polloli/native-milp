//! Small CLI example to parse an `.mps`, `.mps.gz`, `.lp`, or `.lp.gz` file
//! and print summary stats (plus optional full JSON dump with `--json`) for
//! cross-validation against HiGHS or external tools.

use std::env;
use std::path::Path;
use std::process;
use std::time::Instant;

use nm_mps::{MpsProblem, ObjSense, VarType};

fn fmt_f64_json(v: f64) -> String {
    if v.is_infinite() {
        if v.is_sign_positive() {
            "\"inf\"".to_string()
        } else {
            "\"-inf\"".to_string()
        }
    } else if v == 0.0 {
        "0".to_string()
    } else {
        format!("{}", v)
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: inspect_mps <path.mps[.gz]|path.lp[.gz]> [--json]");
        process::exit(2);
    }
    let path = Path::new(&args[1]);
    let dump_json = args.iter().any(|a| a == "--json");

    let t0 = Instant::now();
    let p = match MpsProblem::from_file(path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error parsing {}: {}", path.display(), e);
            process::exit(1);
        }
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if !dump_json {
        println!(
            "name={} sense={:?} rows={} cols={} nnz={} bin={} int={} offset={} elapsed_ms={:.3}",
            p.name,
            p.sense,
            p.n_rows,
            p.n_cols,
            p.nnz(),
            p.n_binary(),
            p.n_general_integer(),
            p.obj_offset,
            elapsed_ms
        );
        return;
    }

    // Compact JSON dump for exact cross-validation against highspy.
    let sense_str = match p.sense {
        ObjSense::Min => "min",
        ObjSense::Max => "max",
    };
    let mut s = String::new();
    s.push_str("{");
    s.push_str(&format!("\"name\":{:?},", p.name));
    s.push_str(&format!("\"sense\":\"{}\",", sense_str));
    s.push_str(&format!("\"obj_offset\":{},", fmt_f64_json(p.obj_offset)));
    s.push_str(&format!("\"n_rows\":{},", p.n_rows));
    s.push_str(&format!("\"n_cols\":{},", p.n_cols));
    s.push_str(&format!("\"nnz\":{},", p.nnz()));
    s.push_str(&format!("\"elapsed_ms\":{:.3},", elapsed_ms));

    // Checksums + exact arrays for cross-validation.
    s.push_str("\"col_cost\":[");
    for (i, &v) in p.col_costs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("],\"col_lower\":[");
    for (i, &v) in p.col_lower.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("],\"col_upper\":[");
    for (i, &v) in p.col_upper.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("],\"is_int\":[");
    for (i, &vt) in p.var_types.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push(if vt == VarType::Continuous { '0' } else { '1' });
    }
    s.push_str("],\"row_lower\":[");
    for (i, &v) in p.row_lower.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("],\"row_upper\":[");
    for (i, &v) in p.row_upper.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("],\"col_starts\":[");
    for (i, &v) in p.col_starts.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&v.to_string());
    }
    s.push_str("],\"row_indices\":[");
    for (i, &v) in p.row_indices.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&v.to_string());
    }
    s.push_str("],\"values\":[");
    for (i, &v) in p.values.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&fmt_f64_json(v));
    }
    s.push_str("]}");
    println!("{}", s);
}
