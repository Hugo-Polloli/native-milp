//! Simple CPLEX `.lp` format parser for unit tests and small models.
//!
//! Supports:
//! - `\` line comments
//! - `Minimize` / `Min` / `Maximize` / `Max` objective (with optional `name:` and constant offset)
//! - `Subject To` / `S.T.` / `ST` / `Such That` constraints (`<=`, `<`, `>=`, `>`, `=`)
//! - `Bounds` (`free`, `a <= x <= b`, `x <= b`, `x >= a`, `x = a`, `-inf`/`+inf`/`inf`)
//! - `General` / `Generals` / `Gen` and `Binary` / `Binaries` / `Bin`
//! - `End`

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::MpsError;
use crate::gzip::{decompress_gzip, is_gzip};
use crate::{MpsProblem, ObjSense, RowSense, VarType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LpSection {
    Start,
    Objective,
    Constraints,
    Bounds,
    General,
    Binary,
    End,
}

fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn strip_comment(line: &str) -> &str {
    match line.find('\\') {
        Some(idx) => &line[..idx],
        None => line,
    }
}

fn detect_section(trimmed: &str) -> Option<(LpSection, Option<ObjSense>, &str)> {
    let lower = trimmed.to_ascii_lowercase();
    let check_prefix = |kw: &str| -> Option<&str> {
        if lower == kw {
            Some("")
        } else if lower.starts_with(kw) {
            let rest = &trimmed[kw.len()..];
            if rest.starts_with(char::is_whitespace) {
                Some(rest.trim_start())
            } else {
                None
            }
        } else {
            None
        }
    };

    for kw in ["minimize", "minimum", "min"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::Objective, Some(ObjSense::Min), rest));
        }
    }
    for kw in ["maximize", "maximum", "max"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::Objective, Some(ObjSense::Max), rest));
        }
    }
    for kw in ["subject to", "such that", "s.t.", "st"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::Constraints, None, rest));
        }
    }
    for kw in ["bounds", "bound"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::Bounds, None, rest));
        }
    }
    for kw in ["generals", "general", "gen"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::General, None, rest));
        }
    }
    for kw in ["binaries", "binary", "bin"] {
        if let Some(rest) = check_prefix(kw) {
            return Some((LpSection::Binary, None, rest));
        }
    }
    if lower == "end" {
        return Some((LpSection::End, None, ""));
    }
    None
}

fn parse_lp_number(s: &str, line: usize) -> Result<f64, MpsError> {
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => Ok(f64::INFINITY),
        "-inf" | "-infinity" => Ok(f64::NEG_INFINITY),
        _ => {
            let v = s.parse::<f64>().map_err(|_| MpsError::ParseError {
                line,
                detail: format!("invalid number '{}' in LP input", s),
            })?;
            if v.is_nan() {
                return Err(MpsError::ParseError {
                    line,
                    detail: "NaN not allowed in LP input".to_string(),
                });
            }
            Ok(canonical_zero(v))
        }
    }
}

/// Tokenizes a linear expression into `(sign_and_coeff, Option<var_name>)` pairs.
/// Handles forms like `2 x1 - 3.5 x2 + x3 - x4 + 5`, `2*x1`, `-x1`, `1e-3 x1`.
fn parse_linear_expr(expr: &str, line: usize) -> Result<(Vec<(String, f64)>, f64), MpsError> {
    let mut terms: Vec<(String, f64)> = Vec::new();
    let mut constant = 0.0f64;

    let bytes = expr.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }

        // Optional leading sign(s).
        let mut sign = 1.0f64;
        while i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
            if bytes[i] == b'-' {
                sign = -sign;
            }
            i += 1;
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
        }
        if i >= len {
            break;
        }

        // Parse optional numeric coefficient.
        let num_start = i;
        let has_num = bytes[i].is_ascii_digit() || bytes[i] == b'.';
        let coeff = if has_num {
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            if i < len && (bytes[i] == b'e' || bytes[i] == b'E') {
                i += 1;
                if i < len && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let num_str = &expr[num_start..i];
            sign * parse_lp_number(num_str, line)?
        } else {
            sign
        };

        while i < len && (bytes[i].is_ascii_whitespace() || bytes[i] == b'*') {
            i += 1;
        }

        // Check if followed by a variable name (not another +/- sign or end).
        if i < len && bytes[i] != b'+' && bytes[i] != b'-' {
            let var_start = i;
            while i < len
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b'+'
                && bytes[i] != b'-'
            {
                i += 1;
            }
            let var_name = expr[var_start..i].to_owned();
            if var_name.is_empty() {
                return Err(MpsError::ParseError {
                    line,
                    detail: format!("unexpected token in expression '{}'", expr),
                });
            }
            terms.push((var_name, canonical_zero(coeff)));
        } else if has_num {
            constant = canonical_zero(constant + coeff);
        } else {
            return Err(MpsError::ParseError {
                line,
                detail: format!("dangling sign in expression '{}'", expr),
            });
        }
    }

    Ok((terms, constant))
}

/// Parses a `.lp` text string into an `MpsProblem`.
pub fn parse_lp(text: &str) -> Result<MpsProblem, MpsError> {
    let mut sense = ObjSense::Min;
    let mut obj_name = "OBJ".to_string();
    let mut obj_offset = 0.0f64;

    let mut col_map: HashMap<String, usize> = HashMap::new();
    let mut col_names: Vec<String> = Vec::new();
    let mut col_costs: Vec<f64> = Vec::new();
    let mut col_lower: Vec<f64> = Vec::new();
    let mut col_upper: Vec<f64> = Vec::new();
    let mut col_is_int: Vec<bool> = Vec::new();
    let mut col_explicit_lb: Vec<bool> = Vec::new();
    let mut col_explicit_ub: Vec<bool> = Vec::new();

    let mut row_names: Vec<String> = Vec::new();
    let mut row_senses: Vec<RowSense> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    let mut row_terms: Vec<Vec<(usize, f64)>> = Vec::new();

    let ensure_col = |name: &str,
                          col_map: &mut HashMap<String, usize>,
                          col_names: &mut Vec<String>,
                          col_costs: &mut Vec<f64>,
                          col_lower: &mut Vec<f64>,
                          col_upper: &mut Vec<f64>,
                          col_is_int: &mut Vec<bool>,
                          col_explicit_lb: &mut Vec<bool>,
                          col_explicit_ub: &mut Vec<bool>|
     -> usize {
        if let Some(&idx) = col_map.get(name) {
            idx
        } else {
            let idx = col_names.len();
            col_map.insert(name.to_owned(), idx);
            col_names.push(name.to_owned());
            col_costs.push(0.0);
            col_lower.push(0.0);
            col_upper.push(f64::INFINITY);
            col_is_int.push(false);
            col_explicit_lb.push(false);
            col_explicit_ub.push(false);
            idx
        }
    };

    let mut section = LpSection::Start;
    let mut obj_buf = String::new();
    let mut obj_line = 1usize;
    let mut con_buf = String::new();
    let mut con_line = 1usize;

    let flush_constraint = |con_buf: &mut String,
                                con_line: usize,
                                col_map: &mut HashMap<String, usize>,
                                col_names: &mut Vec<String>,
                                col_costs: &mut Vec<f64>,
                                col_lower: &mut Vec<f64>,
                                col_upper: &mut Vec<f64>,
                                col_is_int: &mut Vec<bool>,
                                col_explicit_lb: &mut Vec<bool>,
                                col_explicit_ub: &mut Vec<bool>,
                                row_names: &mut Vec<String>,
                                row_senses: &mut Vec<RowSense>,
                                rhs: &mut Vec<f64>,
                                row_terms: &mut Vec<Vec<(usize, f64)>>|
     -> Result<(), MpsError> {
        let trimmed = con_buf.trim();
        if trimmed.is_empty() {
            con_buf.clear();
            return Ok(());
        }
        let (rname, body) = match trimmed.find(':') {
            Some(pos) => (trimmed[..pos].trim().to_owned(), trimmed[pos + 1..].trim()),
            None => (format!("c{}", row_names.len() + 1), trimmed),
        };

        let (lhs_str, rs, rhs_str) = if let Some(pos) = body.find("<=") {
            (&body[..pos], RowSense::Le, &body[pos + 2..])
        } else if let Some(pos) = body.find(">=") {
            (&body[..pos], RowSense::Ge, &body[pos + 2..])
        } else if let Some(pos) = body.find('<') {
            (&body[..pos], RowSense::Le, &body[pos + 1..])
        } else if let Some(pos) = body.find('>') {
            (&body[..pos], RowSense::Ge, &body[pos + 1..])
        } else if let Some(pos) = body.find('=') {
            (&body[..pos], RowSense::Eq, &body[pos + 1..])
        } else {
            return Err(MpsError::ParseError {
                line: con_line,
                detail: format!("constraint missing comparator (<=, >=, =): '{}'", trimmed),
            });
        };

        let (terms, lhs_const) = parse_linear_expr(lhs_str, con_line)?;
        let rhs_val = canonical_zero(parse_lp_number(rhs_str.trim(), con_line)? - lhs_const);

        let mut indexed = Vec::with_capacity(terms.len());
        for (vname, coeff) in terms {
            let j = ensure_col(
                &vname,
                col_map,
                col_names,
                col_costs,
                col_lower,
                col_upper,
                col_is_int,
                col_explicit_lb,
                col_explicit_ub,
            );
            indexed.push((j, coeff));
        }

        row_names.push(rname);
        row_senses.push(rs);
        rhs.push(rhs_val);
        row_terms.push(indexed);
        con_buf.clear();
        Ok(())
    };

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let clean = strip_comment(raw_line).trim();
        if clean.is_empty() {
            continue;
        }

        let content = if let Some((new_sec, opt_sense, rest)) = detect_section(clean) {
            if section == LpSection::Constraints && !con_buf.trim().is_empty() {
                flush_constraint(
                    &mut con_buf,
                    con_line,
                    &mut col_map,
                    &mut col_names,
                    &mut col_costs,
                    &mut col_lower,
                    &mut col_upper,
                    &mut col_is_int,
                    &mut col_explicit_lb,
                    &mut col_explicit_ub,
                    &mut row_names,
                    &mut row_senses,
                    &mut rhs,
                    &mut row_terms,
                )?;
            }
            if let Some(s) = opt_sense {
                sense = s;
            }
            section = new_sec;
            if section == LpSection::End {
                break;
            }
            if rest.is_empty() {
                continue;
            }
            rest
        } else {
            clean
        };

        match section {
            LpSection::Start | LpSection::End => continue,
            LpSection::Objective => {
                if obj_buf.is_empty() {
                    obj_line = line_no;
                } else {
                    obj_buf.push(' ');
                }
                obj_buf.push_str(content);
            }
            LpSection::Constraints => {
                if con_buf.is_empty() {
                    con_line = line_no;
                } else {
                    con_buf.push(' ');
                }
                con_buf.push_str(content);
                // Flush once a comparator appears on this line.
                if content.contains("<=")
                    || content.contains(">=")
                    || content.contains('=')
                    || content.contains('<')
                    || content.contains('>')
                {
                    flush_constraint(
                        &mut con_buf,
                        con_line,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                        &mut row_names,
                        &mut row_senses,
                        &mut rhs,
                        &mut row_terms,
                    )?;
                }
            }
            LpSection::Bounds => {
                let lower_line = content.to_ascii_lowercase();
                if lower_line.ends_with(" free") {
                    let vname = content[..content.len() - 5].trim();
                    let j = ensure_col(
                        vname,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_lower[j] = f64::NEG_INFINITY;
                    col_upper[j] = f64::INFINITY;
                    col_explicit_lb[j] = true;
                    col_explicit_ub[j] = true;
                    continue;
                }

                // Split by `<=`, `>=`, or `=`.
                let parts_le: Vec<&str> = content.split("<=").map(|s| s.trim()).collect();
                if parts_le.len() == 3 {
                    let lb = parse_lp_number(parts_le[0], line_no)?;
                    let vname = parts_le[1];
                    let ub = parse_lp_number(parts_le[2], line_no)?;
                    let j = ensure_col(
                        vname,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_lower[j] = lb;
                    col_upper[j] = ub;
                    col_explicit_lb[j] = true;
                    col_explicit_ub[j] = true;
                } else if parts_le.len() == 2 {
                    // Could be `x <= ub` or `lb <= x`.
                    if let Ok(lb) = parse_lp_number(parts_le[0], line_no) {
                        let j = ensure_col(
                            parts_le[1],
                            &mut col_map,
                            &mut col_names,
                            &mut col_costs,
                            &mut col_lower,
                            &mut col_upper,
                            &mut col_is_int,
                            &mut col_explicit_lb,
                            &mut col_explicit_ub,
                        );
                        col_lower[j] = lb;
                        col_explicit_lb[j] = true;
                    } else {
                        let ub = parse_lp_number(parts_le[1], line_no)?;
                        let j = ensure_col(
                            parts_le[0],
                            &mut col_map,
                            &mut col_names,
                            &mut col_costs,
                            &mut col_lower,
                            &mut col_upper,
                            &mut col_is_int,
                            &mut col_explicit_lb,
                            &mut col_explicit_ub,
                        );
                        col_upper[j] = ub;
                        col_explicit_ub[j] = true;
                    }
                } else if let Some(pos) = content.find(">=") {
                    let lhs = content[..pos].trim();
                    let rhs_s = content[pos + 2..].trim();
                    let lb = parse_lp_number(rhs_s, line_no)?;
                    let j = ensure_col(
                        lhs,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_lower[j] = lb;
                    col_explicit_lb[j] = true;
                } else if let Some(pos) = content.find('=') {
                    let lhs = content[..pos].trim();
                    let rhs_s = content[pos + 1..].trim();
                    let val = parse_lp_number(rhs_s, line_no)?;
                    let j = ensure_col(
                        lhs,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_lower[j] = val;
                    col_upper[j] = val;
                    col_explicit_lb[j] = true;
                    col_explicit_ub[j] = true;
                } else {
                    return Err(MpsError::ParseError {
                        line: line_no,
                        detail: format!("cannot parse LP bound line '{}'", content),
                    });
                }
            }
            LpSection::General => {
                for vname in content.split_whitespace() {
                    let j = ensure_col(
                        vname,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_is_int[j] = true;
                }
            }
            LpSection::Binary => {
                for vname in content.split_whitespace() {
                    let j = ensure_col(
                        vname,
                        &mut col_map,
                        &mut col_names,
                        &mut col_costs,
                        &mut col_lower,
                        &mut col_upper,
                        &mut col_is_int,
                        &mut col_explicit_lb,
                        &mut col_explicit_ub,
                    );
                    col_is_int[j] = true;
                    if !col_explicit_lb[j] {
                        col_lower[j] = 0.0;
                    }
                    if !col_explicit_ub[j] {
                        col_upper[j] = 1.0;
                    }
                }
            }
        }
    }

    // Parse accumulated objective expression.
    let obj_trimmed = obj_buf.trim();
    if !obj_trimmed.is_empty() {
        let obj_expr = match obj_trimmed.find(':') {
            Some(pos) => {
                obj_name = obj_trimmed[..pos].trim().to_owned();
                obj_trimmed[pos + 1..].trim()
            }
            None => obj_trimmed,
        };
        let (terms, c_off) = parse_linear_expr(obj_expr, obj_line)?;
        obj_offset = canonical_zero(c_off);
        for (vname, coeff) in terms {
            let j = ensure_col(
                &vname,
                &mut col_map,
                &mut col_names,
                &mut col_costs,
                &mut col_lower,
                &mut col_upper,
                &mut col_is_int,
                &mut col_explicit_lb,
                &mut col_explicit_ub,
            );
            col_costs[j] = canonical_zero(col_costs[j] + coeff);
        }
    }

    // Build CSC matrix from row_terms (accumulate duplicates, sort by row index).
    let n_rows = row_names.len();
    let n_cols = col_names.len();
    let mut col_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_cols];
    for (r_idx, terms) in row_terms.into_iter().enumerate() {
        for (c_idx, v) in terms {
            if v != 0.0 {
                col_entries[c_idx].push((r_idx as u32, v));
            }
        }
    }

    let mut col_starts = Vec::with_capacity(n_cols + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_starts.push(0);
    for entries in &mut col_entries {
        entries.sort_unstable_by_key(|&(r, _)| r);
        let mut write = 0usize;
        for read in 0..entries.len() {
            let (r, v) = entries[read];
            if write > 0 && entries[write - 1].0 == r {
                entries[write - 1].1 = canonical_zero(entries[write - 1].1 + v);
            } else {
                entries[write] = (r, v);
                write += 1;
            }
        }
        entries.truncate(write);
        for &(r, v) in entries.iter() {
            if v != 0.0 {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_starts.push(row_indices.len());
    }

    let mut row_lower = Vec::with_capacity(n_rows);
    let mut row_upper = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        match row_senses[i] {
            RowSense::Le => {
                row_lower.push(f64::NEG_INFINITY);
                row_upper.push(rhs[i]);
            }
            RowSense::Ge => {
                row_lower.push(rhs[i]);
                row_upper.push(f64::INFINITY);
            }
            RowSense::Eq | RowSense::Range => {
                row_lower.push(rhs[i]);
                row_upper.push(rhs[i]);
            }
        }
    }

    let mut var_types = Vec::with_capacity(n_cols);
    for j in 0..n_cols {
        let vt = if !col_is_int[j] {
            VarType::Continuous
        } else if col_lower[j] == 0.0 && col_upper[j] == 1.0 {
            VarType::Binary
        } else {
            VarType::Integer
        };
        var_types.push(vt);
    }

    Ok(MpsProblem {
        name: String::new(),
        sense,
        obj_name,
        obj_offset,
        n_rows,
        n_cols,
        row_names,
        col_names,
        row_senses,
        row_lower,
        row_upper,
        rhs,
        range_vals: vec![0.0; n_rows],
        col_costs,
        col_lower,
        col_upper,
        var_types,
        col_starts,
        row_indices,
        values,
    })
}

/// Reads and parses a `.lp` or `.lp.gz` file from disk.
pub fn parse_lp_file(path: &Path) -> Result<MpsProblem, MpsError> {
    let raw = fs::read(path)?;
    let bytes = if is_gzip(&raw) {
        decompress_gzip(&raw)?
    } else {
        raw
    };
    let text = std::str::from_utf8(&bytes).map_err(|e| MpsError::InvalidUtf8 {
        line: 0,
        detail: e.to_string(),
    })?;
    parse_lp(text)
}
