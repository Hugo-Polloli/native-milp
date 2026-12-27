//! Fast MIPLIB 2017 free-format and fixed-format MPS parser.
//!
//! Zero external dependencies. Operates directly on `&[u8]` byte slices with a
//! fast custom FNV-1a / WyHash-style HashMap for row/column names and contiguous-column
//! caching for high throughput on large MIPLIB 2017 instances.

use std::collections::HashMap;
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;

use crate::error::MpsError;
use crate::gzip::{decompress_gzip, is_gzip};
use crate::{MpsProblem, ObjSense, RowSense, VarType};

// ---------------------------------------------------------------------------
// Fast zero-dep Hasher for short ASCII row/col names
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FastByteHasher {
    state: u64,
}

impl Hasher for FastByteHasher {
    #[inline]
    fn finish(&self) -> u64 {
        // Final avalanche mix.
        let mut h = self.state;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.state ^ 0xcbf2_9ce4_8422_2325;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h = (h ^ v).wrapping_mul(0x0100_0000_01b3);
        }
        for &b in chunks.remainder() {
            h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01b3);
        }
        self.state = h;
    }
}

type FastMap<'a, V> = HashMap<&'a [u8], V, BuildHasherDefault<FastByteHasher>>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[inline]
fn canonical_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[inline]
fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&b) = s.first() {
        if b.is_ascii_whitespace() {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&b) = s.last() {
        if b.is_ascii_whitespace() {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

#[inline]
fn bytes_to_string(b: &[u8], line: usize) -> Result<String, MpsError> {
    std::str::from_utf8(b)
        .map(|s| s.to_owned())
        .map_err(|e| MpsError::InvalidUtf8 {
            line,
            detail: e.to_string(),
        })
}

/// Parses an ASCII floating-point number, supporting negative zero, scientific
/// notation (`1e-5`, `1E+3`), and legacy Fortran `D`/`d` exponents (`1.5D-3`).
#[inline]
fn parse_f64(tok: &[u8], line: usize) -> Result<f64, MpsError> {
    let s = std::str::from_utf8(tok).map_err(|e| MpsError::InvalidUtf8 {
        line,
        detail: e.to_string(),
    })?;
    let v = match s.parse::<f64>() {
        Ok(val) => val,
        Err(_) => {
            if tok.iter().any(|&b| b == b'D' || b == b'd') {
                let replaced: String = s
                    .chars()
                    .map(|c| if c == 'D' || c == 'd' { 'e' } else { c })
                    .collect();
                replaced.parse::<f64>().map_err(|_| MpsError::ParseError {
                    line,
                    detail: format!("invalid floating-point literal '{}'", s),
                })?
            } else {
                return Err(MpsError::ParseError {
                    line,
                    detail: format!("invalid floating-point literal '{}'", s),
                });
            }
        }
    };
    if v.is_nan() {
        return Err(MpsError::ParseError {
            line,
            detail: format!("NaN literal '{}' is not allowed", s),
        });
    }
    Ok(canonical_zero(v))
}

#[inline]
fn parse_finite_f64(tok: &[u8], line: usize) -> Result<f64, MpsError> {
    let v = parse_f64(tok, line)?;
    if !v.is_finite() {
        return Err(MpsError::ParseError {
            line,
            detail: format!(
                "non-finite literal '{}' not allowed here",
                String::from_utf8_lossy(tok)
            ),
        });
    }
    Ok(v)
}
/// Splits a line into up to 6 whitespace-separated tokens, stopping at any
/// inline MPS comment token starting with `$`.
#[inline]
fn tokenize_line<'a>(line: &'a [u8], out: &mut [&'a [u8]; 6]) -> usize {
    let mut n = 0usize;
    let mut i = 0usize;
    let len = line.len();
    while i < len {
        while i < len && line[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let start = i;
        while i < len && !line[i].is_ascii_whitespace() {
            i += 1;
        }
        let tok = &line[start..i];
        if tok[0] == b'$' {
            break;
        }
        if n < 6 {
            out[n] = tok;
            n += 1;
        } else {
            break;
        }
    }
    n
}

/// Fixed-format MPS field extractor (1-indexed inclusive columns `start..=end`).
#[inline]
fn fixed_field(line: &[u8], start_1: usize, end_1: usize) -> &[u8] {
    let s = start_1 - 1;
    if s >= line.len() {
        return &[];
    }
    let e = end_1.min(line.len());
    trim_ascii(&line[s..e])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    Start,
    ObjSense,
    ObjName,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RowSlot {
    Constraint(u32),
    Objective,
    FreeIgnored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MpsFormat {
    Free,
    Fixed,
}

/// Parses an MPS string (free-format, with automatic support for blank set names).
pub fn parse_mps(text: &str) -> Result<MpsProblem, MpsError> {
    parse_mps_bytes(text.as_bytes())
}

/// Parses raw MPS bytes (auto-decompressing gzip if magic bytes `0x1F 0x8B` are present).
pub fn parse_mps_bytes(input: &[u8]) -> Result<MpsProblem, MpsError> {
    if is_gzip(input) {
        let decompressed = decompress_gzip(input)?;
        parse_mps_impl(&decompressed, MpsFormat::Free)
    } else {
        parse_mps_impl(input, MpsFormat::Free)
    }
}

/// Parses a strict fixed-format MPS byte slice (columns 2-3, 5-12, 15-22, 25-36, 40-47, 50-61),
/// supporting embedded spaces in names. Auto-decompresses gzip if present.
pub fn parse_mps_fixed(input: &[u8]) -> Result<MpsProblem, MpsError> {
    if is_gzip(input) {
        let decompressed = decompress_gzip(input)?;
        parse_mps_impl(&decompressed, MpsFormat::Fixed)
    } else {
        parse_mps_impl(input, MpsFormat::Fixed)
    }
}

/// Reads and parses an `.mps` or `.mps.gz` file from disk.
pub fn parse_mps_file(path: &Path) -> Result<MpsProblem, MpsError> {
    let data = fs::read(path)?;
    parse_mps_bytes(&data)
}

fn parse_section_header(first_tok: &[u8]) -> Option<Section> {
    match first_tok {
        b"OBJSENSE" => Some(Section::ObjSense),
        b"OBJNAME" => Some(Section::ObjName),
        b"ROWS" => Some(Section::Rows),
        b"COLUMNS" => Some(Section::Columns),
        b"RHS" => Some(Section::Rhs),
        b"RANGES" => Some(Section::Ranges),
        b"BOUNDS" => Some(Section::Bounds),
        b"ENDATA" => Some(Section::End),
        _ => None,
    }
}

fn unsupported_section_name(first_tok: &[u8]) -> Option<&'static str> {
    if first_tok.eq_ignore_ascii_case(b"SOS") {
        Some("SOS")
    } else if first_tok.eq_ignore_ascii_case(b"INDICATORS") {
        Some("INDICATORS")
    } else if first_tok.eq_ignore_ascii_case(b"QUADOBJ") {
        Some("QUADOBJ")
    } else if first_tok.eq_ignore_ascii_case(b"QMATRIX") {
        Some("QMATRIX")
    } else if first_tok.eq_ignore_ascii_case(b"LAZYCONS") {
        Some("LAZYCONS")
    } else if first_tok.eq_ignore_ascii_case(b"USERCUTS") {
        Some("USERCUTS")
    } else {
        None
    }
}

fn parse_sense_token(tok: &[u8], line: usize) -> Result<ObjSense, MpsError> {
    if tok.eq_ignore_ascii_case(b"MIN") || tok.eq_ignore_ascii_case(b"MINIMIZE") {
        Ok(ObjSense::Min)
    } else if tok.eq_ignore_ascii_case(b"MAX") || tok.eq_ignore_ascii_case(b"MAXIMIZE") {
        Ok(ObjSense::Max)
    } else {
        let s = String::from_utf8_lossy(tok);
        Err(MpsError::ParseError {
            line,
            detail: format!("unknown OBJSENSE '{}'", s),
        })
    }
}

fn parse_mps_impl(data: &[u8], format: MpsFormat) -> Result<MpsProblem, MpsError> {
    let mut name = String::new();
    let mut sense = ObjSense::Min;
    let mut requested_obj_name: Option<Vec<u8>> = None;
    let mut actual_obj_name = String::new();
    let mut obj_offset = 0.0f64;

    let mut row_map: FastMap<'_, RowSlot> = FastMap::default();
    let mut row_names: Vec<String> = Vec::new();
    let mut row_senses: Vec<RowSense> = Vec::new();
    let mut rhs: Vec<f64> = Vec::new();
    let mut range_vals: Vec<f64> = Vec::new();
    let mut has_range: Vec<bool> = Vec::new();
    let mut n_rows_seen: Vec<&[u8]> = Vec::new();
    let mut rows_finalized = false;

    let mut col_map: FastMap<'_, u32> = FastMap::default();
    let mut col_names: Vec<String> = Vec::new();
    let mut col_costs: Vec<f64> = Vec::new();
    let mut col_entries: Vec<Vec<(u32, f64)>> = Vec::new();
    let mut col_intorg: Vec<bool> = Vec::new();
    let mut col_is_int: Vec<bool> = Vec::new();
    let mut col_lower: Vec<f64> = Vec::new();
    let mut col_upper: Vec<f64> = Vec::new();
    let mut col_has_bound: Vec<bool> = Vec::new();

    let mut in_intorg = false;
    let mut last_col_slice: &[u8] = &[];
    let mut last_col_idx: u32 = u32::MAX;

    let mut selected_rhs_name: Option<Vec<u8>> = None;
    let mut selected_range_name: Option<Vec<u8>> = None;
    let mut selected_bound_name: Option<Vec<u8>> = None;

    let mut section = Section::Start;
    let mut saw_endata = false;
    let mut tokens: [&[u8]; 6] = [&[]; 6];

    // Helper function to finalize N-row selection before entering COLUMNS/RHS/RANGES.
    fn finalize_rows<'a>(
        rows_finalized: &mut bool,
        requested_obj_name: &Option<Vec<u8>>,
        n_rows_seen: &[&'a [u8]],
        row_map: &mut FastMap<'a, RowSlot>,
        actual_obj_name: &mut String,
    ) -> Result<(), MpsError> {
        if *rows_finalized {
            return Ok(());
        }
        *rows_finalized = true;
        if let Some(req) = requested_obj_name {
            let mut found = false;
            for &r in n_rows_seen {
                if r == req.as_slice() {
                    row_map.insert(r, RowSlot::Objective);
                    *actual_obj_name = String::from_utf8_lossy(r).into_owned();
                    found = true;
                    break;
                }
            }
            if !found {
                return Err(MpsError::ParseError {
                    line: 0,
                    detail: format!(
                        "OBJNAME '{}' does not match any N row in ROWS section",
                        String::from_utf8_lossy(req)
                    ),
                });
            }
        } else if let Some(&first_n) = n_rows_seen.first() {
            row_map.insert(first_n, RowSlot::Objective);
            *actual_obj_name = String::from_utf8_lossy(first_n).into_owned();
        }
        Ok(())
    }

    for (line_idx, raw_line) in data.split(|&b| b == b'\n').enumerate() {
        let line_no = line_idx + 1;
        let line = match raw_line.last() {
            Some(b'\r') => &raw_line[..raw_line.len() - 1],
            _ => raw_line,
        };
        if line.is_empty() || line[0] == b'*' {
            continue;
        }

        // Check for section header: non-whitespace at column 0.
        if !line[0].is_ascii_whitespace() {
            let ntok = tokenize_line(line, &mut tokens);
            if ntok == 0 {
                continue;
            }
            if tokens[0] == b"NAME" {
                if format == MpsFormat::Fixed {
                    let fname = fixed_field(line, 15, line.len());
                    name = bytes_to_string(fname, line_no)?;
                } else if ntok >= 2 {
                    name = bytes_to_string(tokens[1], line_no)?;
                }
                continue;
            }
            if let Some(sec_name) = unsupported_section_name(tokens[0]) {
                return Err(MpsError::UnsupportedSection {
                    line: line_no,
                    section: sec_name.to_owned(),
                });
            }
            if let Some(new_sec) = parse_section_header(tokens[0]) {
                if new_sec == Section::End {
                    saw_endata = true;
                    break;
                }
                if new_sec == Section::ObjSense && ntok >= 2 {
                    sense = parse_sense_token(tokens[1], line_no)?;
                    section = Section::Start;
                    continue;
                }
                if new_sec == Section::ObjName && ntok >= 2 {
                    requested_obj_name = Some(tokens[1].to_vec());
                    section = Section::Start;
                    continue;
                }
                if matches!(
                    new_sec,
                    Section::Columns | Section::Rhs | Section::Ranges | Section::Bounds
                ) {
                    finalize_rows(
                        &mut rows_finalized,
                        &requested_obj_name,
                        &n_rows_seen,
                        &mut row_map,
                        &mut actual_obj_name,
                    )?;
                }
                section = new_sec;
                continue;
            }
            // Some legacy MPS files have comments starting with '$' at col 0.
            if tokens[0].starts_with(b"$") {
                continue;
            }
            return Err(MpsError::ParseError {
                line: line_no,
                detail: format!(
                    "unrecognized section header '{}'",
                    String::from_utf8_lossy(tokens[0])
                ),
            });
        }

        // Indented data line inside current section.
        match section {
            Section::Start | Section::End => continue,
            Section::ObjSense => {
                let ntok = tokenize_line(line, &mut tokens);
                if ntok == 0 {
                    continue;
                }
                sense = parse_sense_token(tokens[0], line_no)?;
            }
            Section::ObjName => {
                let ntok = tokenize_line(line, &mut tokens);
                if ntok == 0 {
                    continue;
                }
                requested_obj_name = Some(tokens[0].to_vec());
            }
            Section::Rows => {
                let (rtype, rname) = match format {
                    MpsFormat::Free => {
                        let ntok = tokenize_line(line, &mut tokens);
                        if ntok == 0 {
                            continue;
                        }
                        if ntok < 2 {
                            return Err(MpsError::ParseError {
                                line: line_no,
                                detail: "ROWS line requires row type and row name".to_string(),
                            });
                        }
                        (tokens[0], tokens[1])
                    }
                    MpsFormat::Fixed => {
                        let rt = fixed_field(line, 2, 3);
                        let rn = fixed_field(line, 5, 12);
                        if rt.is_empty() && rn.is_empty() {
                            continue;
                        }
                        (rt, rn)
                    }
                };

                if rtype.len() != 1 {
                    return Err(MpsError::ParseError {
                        line: line_no,
                        detail: format!(
                            "invalid row type '{}'",
                            String::from_utf8_lossy(rtype)
                        ),
                    });
                }
                let tag = rtype[0].to_ascii_uppercase();
                match tag {
                    b'N' => {
                        row_map.insert(rname, RowSlot::FreeIgnored);
                        n_rows_seen.push(rname);
                    }
                    b'L' | b'G' | b'E' => {
                        let rs = match tag {
                            b'L' => RowSense::Le,
                            b'G' => RowSense::Ge,
                            _ => RowSense::Eq,
                        };
                        let idx = row_names.len() as u32;
                        row_map.insert(rname, RowSlot::Constraint(idx));
                        row_names.push(bytes_to_string(rname, line_no)?);
                        row_senses.push(rs);
                        rhs.push(0.0);
                        range_vals.push(0.0);
                        has_range.push(false);
                    }
                    _ => {
                        return Err(MpsError::ParseError {
                            line: line_no,
                            detail: format!("unknown row sense '{}'", tag as char),
                        });
                    }
                }
            }
            Section::Columns => {
                // Extract (col_name, pair1, optional pair2) or handle 'MARKER'.
                let (col_tok, pairs_len, pair0, pair1) = match format {
                    MpsFormat::Free => {
                        let ntok = tokenize_line(line, &mut tokens);
                        if ntok == 0 {
                            continue;
                        }
                        if ntok >= 3 && tokens[1] == b"'MARKER'" {
                            if tokens[2] == b"'INTORG'" {
                                in_intorg = true;
                                last_col_slice = &[];
                                last_col_idx = u32::MAX;
                            } else if tokens[2] == b"'INTEND'" {
                                in_intorg = false;
                                last_col_slice = &[];
                                last_col_idx = u32::MAX;
                            }
                            continue;
                        }
                        if ntok != 3 && ntok != 5 {
                            return Err(MpsError::ParseError {
                                line: line_no,
                                detail: format!(
                                    "COLUMNS line expected 3 or 5 tokens, found {}",
                                    ntok
                                ),
                            });
                        }
                        if ntok == 3 {
                            (tokens[0], 1usize, (tokens[1], tokens[2]), (&[][..], &[][..]))
                        } else {
                            (
                                tokens[0],
                                2usize,
                                (tokens[1], tokens[2]),
                                (tokens[3], tokens[4]),
                            )
                        }
                    }
                    MpsFormat::Fixed => {
                        let f2 = fixed_field(line, 5, 12);
                        let f3 = fixed_field(line, 15, 22);
                        let f4 = fixed_field(line, 25, 36);
                        let f5 = fixed_field(line, 40, 47);
                        let f6 = fixed_field(line, 50, 61);
                        if f2.is_empty() && f3.is_empty() {
                            continue;
                        }
                        if f3 == b"'MARKER'" {
                            if f5 == b"'INTORG'" || f4 == b"'INTORG'" {
                                in_intorg = true;
                                last_col_slice = &[];
                                last_col_idx = u32::MAX;
                            } else if f5 == b"'INTEND'" || f4 == b"'INTEND'" {
                                in_intorg = false;
                                last_col_slice = &[];
                                last_col_idx = u32::MAX;
                            }
                            continue;
                        }
                        if f5.is_empty() {
                            (f2, 1usize, (f3, f4), (&[][..], &[][..]))
                        } else {
                            (f2, 2usize, (f3, f4), (f5, f6))
                        }
                    }
                };

                // Look up or insert column using fast last-column cache.
                let col_idx = if col_tok == last_col_slice && last_col_idx != u32::MAX {
                    last_col_idx
                } else {
                    let idx = if let Some(&existing) = col_map.get(col_tok) {
                        existing
                    } else {
                        let new_idx = col_names.len() as u32;
                        col_map.insert(col_tok, new_idx);
                        col_names.push(bytes_to_string(col_tok, line_no)?);
                        col_costs.push(0.0);
                        col_entries.push(Vec::new());
                        col_intorg.push(in_intorg);
                        col_is_int.push(in_intorg);
                        col_lower.push(0.0);
                        col_upper.push(f64::INFINITY);
                        col_has_bound.push(false);
                        new_idx
                    };
                    if in_intorg {
                        col_intorg[idx as usize] = true;
                        col_is_int[idx as usize] = true;
                    }
                    last_col_slice = col_tok;
                    last_col_idx = idx;
                    idx
                };

                let pairs = [pair0, pair1];
                for &(r_tok, v_tok) in &pairs[..pairs_len] {
                    let val = parse_finite_f64(v_tok, line_no)?;
                    match row_map.get(r_tok) {
                        Some(&RowSlot::Constraint(r_idx)) => {
                            if val != 0.0 {
                                col_entries[col_idx as usize].push((r_idx, val));
                            }
                        }
                        Some(&RowSlot::Objective) => {
                            col_costs[col_idx as usize] =
                                canonical_zero(col_costs[col_idx as usize] + val);
                        }
                        Some(&RowSlot::FreeIgnored) => {}
                        None => {
                            return Err(MpsError::ParseError {
                                line: line_no,
                                detail: format!(
                                    "COLUMNS references unknown row '{}'",
                                    String::from_utf8_lossy(r_tok)
                                ),
                            });
                        }
                    }
                }
            }
            Section::Rhs => {
                let (set_name, pairs_len, pair0, pair1) = match format {
                    MpsFormat::Free => {
                        let ntok = tokenize_line(line, &mut tokens);
                        if ntok == 0 {
                            continue;
                        }
                        match ntok {
                            2 => (&b""[..], 1usize, (tokens[0], tokens[1]), (&[][..], &[][..])),
                            3 => (tokens[0], 1usize, (tokens[1], tokens[2]), (&[][..], &[][..])),
                            4 => (
                                &b""[..],
                                2usize,
                                (tokens[0], tokens[1]),
                                (tokens[2], tokens[3]),
                            ),
                            5 => (
                                tokens[0],
                                2usize,
                                (tokens[1], tokens[2]),
                                (tokens[3], tokens[4]),
                            ),
                            _ => {
                                return Err(MpsError::ParseError {
                                    line: line_no,
                                    detail: format!(
                                        "RHS line expected 2..=5 tokens, found {}",
                                        ntok
                                    ),
                                });
                            }
                        }
                    }
                    MpsFormat::Fixed => {
                        let f2 = fixed_field(line, 5, 12);
                        let f3 = fixed_field(line, 15, 22);
                        let f4 = fixed_field(line, 25, 36);
                        let f5 = fixed_field(line, 40, 47);
                        let f6 = fixed_field(line, 50, 61);
                        if f3.is_empty() {
                            continue;
                        }
                        if f5.is_empty() {
                            (f2, 1usize, (f3, f4), (&[][..], &[][..]))
                        } else {
                            (f2, 2usize, (f3, f4), (f5, f6))
                        }
                    }
                };

                match &selected_rhs_name {
                    None => selected_rhs_name = Some(set_name.to_vec()),
                    Some(sel) if sel.as_slice() != set_name => continue,
                    _ => {}
                }

                let pairs = [pair0, pair1];
                for &(r_tok, v_tok) in &pairs[..pairs_len] {
                    let val = parse_finite_f64(v_tok, line_no)?;
                    match row_map.get(r_tok) {
                        Some(&RowSlot::Constraint(r_idx)) => {
                            rhs[r_idx as usize] = val;
                        }
                        Some(&RowSlot::Objective) => {
                            // Standard MPS convention: objective = c^T x - rhs_obj.
                            obj_offset = canonical_zero(-val);
                        }
                        Some(&RowSlot::FreeIgnored) => {}
                        None => {
                            return Err(MpsError::ParseError {
                                line: line_no,
                                detail: format!(
                                    "RHS references unknown row '{}'",
                                    String::from_utf8_lossy(r_tok)
                                ),
                            });
                        }
                    }
                }
            }
            Section::Ranges => {
                let (set_name, pairs_len, pair0, pair1) = match format {
                    MpsFormat::Free => {
                        let ntok = tokenize_line(line, &mut tokens);
                        if ntok == 0 {
                            continue;
                        }
                        match ntok {
                            2 => (&b""[..], 1usize, (tokens[0], tokens[1]), (&[][..], &[][..])),
                            3 => (tokens[0], 1usize, (tokens[1], tokens[2]), (&[][..], &[][..])),
                            4 => (
                                &b""[..],
                                2usize,
                                (tokens[0], tokens[1]),
                                (tokens[2], tokens[3]),
                            ),
                            5 => (
                                tokens[0],
                                2usize,
                                (tokens[1], tokens[2]),
                                (tokens[3], tokens[4]),
                            ),
                            _ => {
                                return Err(MpsError::ParseError {
                                    line: line_no,
                                    detail: format!(
                                        "RANGES line expected 2..=5 tokens, found {}",
                                        ntok
                                    ),
                                });
                            }
                        }
                    }
                    MpsFormat::Fixed => {
                        let f2 = fixed_field(line, 5, 12);
                        let f3 = fixed_field(line, 15, 22);
                        let f4 = fixed_field(line, 25, 36);
                        let f5 = fixed_field(line, 40, 47);
                        let f6 = fixed_field(line, 50, 61);
                        if f3.is_empty() {
                            continue;
                        }
                        if f5.is_empty() {
                            (f2, 1usize, (f3, f4), (&[][..], &[][..]))
                        } else {
                            (f2, 2usize, (f3, f4), (f5, f6))
                        }
                    }
                };

                match &selected_range_name {
                    None => selected_range_name = Some(set_name.to_vec()),
                    Some(sel) if sel.as_slice() != set_name => continue,
                    _ => {}
                }

                let pairs = [pair0, pair1];
                for &(r_tok, v_tok) in &pairs[..pairs_len] {
                    let val = parse_finite_f64(v_tok, line_no)?;
                    match row_map.get(r_tok) {
                        Some(&RowSlot::Constraint(r_idx)) => {
                            range_vals[r_idx as usize] = val;
                            has_range[r_idx as usize] = true;
                        }
                        Some(&RowSlot::Objective) | Some(&RowSlot::FreeIgnored) => {}
                        None => {
                            return Err(MpsError::ParseError {
                                line: line_no,
                                detail: format!(
                                    "RANGES references unknown row '{}'",
                                    String::from_utf8_lossy(r_tok)
                                ),
                            });
                        }
                    }
                }
            }
            Section::Bounds => {
                let (btype_raw, set_name, col_tok, val_tok_opt) = match format {
                    MpsFormat::Free => {
                        let ntok = tokenize_line(line, &mut tokens);
                        if ntok == 0 {
                            continue;
                        }
                        let bt = tokens[0];
                        let no_val_type = bt.eq_ignore_ascii_case(b"FR")
                            || bt.eq_ignore_ascii_case(b"MI")
                            || bt.eq_ignore_ascii_case(b"PL")
                            || bt.eq_ignore_ascii_case(b"BV");
                        if no_val_type {
                            match ntok {
                                2 => (bt, &b""[..], tokens[1], None),
                                3 => {
                                    // Disambiguate `BV BND col` vs `BV col 1`.
                                    if col_map.contains_key(tokens[2]) {
                                        (bt, tokens[1], tokens[2], None)
                                    } else if col_map.contains_key(tokens[1]) {
                                        (bt, &b""[..], tokens[1], None)
                                    } else {
                                        (bt, tokens[1], tokens[2], None)
                                    }
                                }
                                4 => (bt, tokens[1], tokens[2], None),
                                _ => {
                                    return Err(MpsError::ParseError {
                                        line: line_no,
                                        detail: format!(
                                            "BOUNDS line expected 2..=4 tokens, found {}",
                                            ntok
                                        ),
                                    });
                                }
                            }
                        } else {
                            match ntok {
                                3 => (bt, &b""[..], tokens[1], Some(tokens[2])),
                                4 => (bt, tokens[1], tokens[2], Some(tokens[3])),
                                _ => {
                                    return Err(MpsError::ParseError {
                                        line: line_no,
                                        detail: format!(
                                            "BOUNDS '{}' expected 3 or 4 tokens, found {}",
                                            String::from_utf8_lossy(bt),
                                            ntok
                                        ),
                                    });
                                }
                            }
                        }
                    }
                    MpsFormat::Fixed => {
                        let f1 = fixed_field(line, 2, 3);
                        let f2 = fixed_field(line, 5, 12);
                        let f3 = fixed_field(line, 15, 22);
                        let f4 = fixed_field(line, 25, 36);
                        if f1.is_empty() {
                            continue;
                        }
                        let val_opt = if f4.is_empty() { None } else { Some(f4) };
                        (f1, f2, f3, val_opt)
                    }
                };

                if btype_raw.len() != 2 {
                    return Err(MpsError::ParseError {
                        line: line_no,
                        detail: format!(
                            "invalid BOUNDS type '{}'",
                            String::from_utf8_lossy(btype_raw)
                        ),
                    });
                }
                let bt = [
                    btype_raw[0].to_ascii_uppercase(),
                    btype_raw[1].to_ascii_uppercase(),
                ];

                if &bt == b"SC" || &bt == b"SI" {
                    return Err(MpsError::UnsupportedBoundType {
                        line: line_no,
                        bound_type: String::from_utf8_lossy(&bt).into_owned(),
                    });
                }

                match &selected_bound_name {
                    None => selected_bound_name = Some(set_name.to_vec()),
                    Some(sel) if sel.as_slice() != set_name => continue,
                    _ => {}
                }

                let Some(&c_idx_u32) = col_map.get(col_tok) else {
                    // HiGHS/MIPLIB convention: ignore bounds on columns absent from COLUMNS.
                    continue;
                };
                let j = c_idx_u32 as usize;
                col_has_bound[j] = true;

                match &bt {
                    b"LO" => {
                        let v = parse_f64(
                            val_tok_opt.ok_or_else(|| MpsError::ParseError {
                                line: line_no,
                                detail: "LO bound missing numeric value".to_string(),
                            })?,
                            line_no,
                        )?;
                        col_lower[j] = v;
                    }
                    b"UP" => {
                        let v = parse_f64(
                            val_tok_opt.ok_or_else(|| MpsError::ParseError {
                                line: line_no,
                                detail: "UP bound missing numeric value".to_string(),
                            })?,
                            line_no,
                        )?;
                        col_upper[j] = v;
                    }
                    b"FX" => {
                        let v = parse_finite_f64(
                            val_tok_opt.ok_or_else(|| MpsError::ParseError {
                                line: line_no,
                                detail: "FX bound missing numeric value".to_string(),
                            })?,
                            line_no,
                        )?;
                        col_lower[j] = v;
                        col_upper[j] = v;
                    }
                    b"FR" => {
                        col_lower[j] = f64::NEG_INFINITY;
                        col_upper[j] = f64::INFINITY;
                    }
                    b"MI" => {
                        // Matches HiGHS HMpsFF semantics: MI sets lower bound to -inf
                        // and leaves upper bound unchanged (default +inf unless UP sets it).
                        col_lower[j] = f64::NEG_INFINITY;
                    }
                    b"PL" => {
                        col_upper[j] = f64::INFINITY;
                    }
                    b"BV" => {
                        col_is_int[j] = true;
                        col_lower[j] = 0.0;
                        col_upper[j] = 1.0;
                    }
                    b"LI" => {
                        let v = parse_f64(
                            val_tok_opt.ok_or_else(|| MpsError::ParseError {
                                line: line_no,
                                detail: "LI bound missing numeric value".to_string(),
                            })?,
                            line_no,
                        )?;
                        col_is_int[j] = true;
                        col_lower[j] = v;
                    }
                    b"UI" => {
                        let v = parse_f64(
                            val_tok_opt.ok_or_else(|| MpsError::ParseError {
                                line: line_no,
                                detail: "UI bound missing numeric value".to_string(),
                            })?,
                            line_no,
                        )?;
                        col_is_int[j] = true;
                        col_upper[j] = v;
                    }
                    _ => {
                        return Err(MpsError::ParseError {
                            line: line_no,
                            detail: format!(
                                "unknown BOUNDS type '{}'",
                                String::from_utf8_lossy(&bt)
                            ),
                        });
                    }
                }
            }
        }
    }

    if !saw_endata {
        return Err(MpsError::UnexpectedEof(
            "missing ENDATA terminator in MPS input".to_string(),
        ));
    }

    finalize_rows(
        &mut rows_finalized,
        &requested_obj_name,
        &n_rows_seen,
        &mut row_map,
        &mut actual_obj_name,
    )?;

    // Finalize row bounds with exact MPS RANGES sign rules, using the canonical
    // representation matching nm-core: for RowSense::Range, rhs[i] = lo and
    // range_vals[i] = hi - lo >= 0.0, so (lo, hi) = (rhs[i], rhs[i] + range_vals[i]).
    let n_rows = row_names.len();
    let mut row_lower = Vec::with_capacity(n_rows);
    let mut row_upper = Vec::with_capacity(n_rows);
    for i in 0..n_rows {
        let b = rhs[i];
        if has_range[i] {
            let r = range_vals[i];
            if r == 0.0 {
                row_senses[i] = RowSense::Eq;
                rhs[i] = b;
                range_vals[i] = 0.0;
                row_lower.push(b);
                row_upper.push(b);
            } else {
                let (lo, hi) = match row_senses[i] {
                    RowSense::Le => (canonical_zero(b - r.abs()), b),
                    RowSense::Ge => (b, canonical_zero(b + r.abs())),
                    RowSense::Eq => {
                        if r > 0.0 {
                            (b, canonical_zero(b + r))
                        } else {
                            (canonical_zero(b + r), b)
                        }
                    }
                    RowSense::Range => (b, canonical_zero(b + r.abs())),
                };
                row_senses[i] = RowSense::Range;
                rhs[i] = lo;
                range_vals[i] = canonical_zero(hi - lo);
                row_lower.push(lo);
                row_upper.push(hi);
            }
        } else {
            match row_senses[i] {
                RowSense::Le => {
                    row_lower.push(f64::NEG_INFINITY);
                    row_upper.push(b);
                }
                RowSense::Ge => {
                    row_lower.push(b);
                    row_upper.push(f64::INFINITY);
                }
                RowSense::Eq => {
                    row_lower.push(b);
                    row_upper.push(b);
                }
                RowSense::Range => {
                    row_lower.push(b);
                    row_upper.push(b);
                }
            }
        }
    }

    // Finalize INTORG default bounds and variable types.
    // Standard MIPLIB 2017 / HiGHS rule: INTORG columns with NO BOUNDS entries
    // default to [0, 1]. If any BOUNDS entry touched the column, default upper is +inf
    // unless set by UP/UI/FX/BV.
    let n_cols = col_names.len();
    let mut var_types = Vec::with_capacity(n_cols);
    for j in 0..n_cols {
        if col_intorg[j] && !col_has_bound[j] {
            col_upper[j] = 1.0;
        }
        let vt = if !col_is_int[j] {
            VarType::Continuous
        } else if col_lower[j] == 0.0 && col_upper[j] == 1.0 {
            VarType::Binary
        } else {
            VarType::Integer
        };
        var_types.push(vt);
    }

    // Build sorted, duplicate-accumulated CSC matrix, dropping exact zeros.
    let total_raw_nnz: usize = col_entries.iter().map(|v| v.len()).sum();
    let mut col_starts = Vec::with_capacity(n_cols + 1);
    let mut row_indices = Vec::with_capacity(total_raw_nnz);
    let mut values = Vec::with_capacity(total_raw_nnz);
    col_starts.push(0);

    for entries in &mut col_entries {
        if entries.len() > 1 {
            // Only sort if not already strictly increasing (common case in MIPLIB).
            let mut sorted_unique = true;
            for w in entries.windows(2) {
                if w[0].0 >= w[1].0 {
                    sorted_unique = false;
                    break;
                }
            }
            if !sorted_unique {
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
            }
        }
        for &(r, v) in entries.iter() {
            if v != 0.0 {
                row_indices.push(r);
                values.push(canonical_zero(v));
            }
        }
        col_starts.push(row_indices.len());
    }

    Ok(MpsProblem {
        name,
        sense,
        obj_name: actual_obj_name,
        obj_offset,
        n_rows,
        n_cols,
        row_names,
        col_names,
        row_senses,
        row_lower,
        row_upper,
        rhs,
        range_vals,
        col_costs,
        col_lower,
        col_upper,
        var_types,
        col_starts,
        row_indices,
        values,
    })
}
