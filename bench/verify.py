#!/usr/bin/env python3
"""Standalone external float64 MILP/LP solution verifier for native-milp.

Independently parses .mps and .mps.gz files in pure Python and verifies primal
solutions (JSON or standard .sol format) against exact float64 bounds,
integrality, linear constraints (including RANGES), objective value (including
RHS objective offset), dual bound consistency, and optional MIPLIB 2017
reference objective/status checks.

Exit codes:
  0: PASS
  1: FAIL (solution failed one or more verification checks)
  2: Error (invalid arguments, file I/O error, or malformed MPS/solution file)
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, TextIO, Union


class MpsParseError(ValueError):
    """Raised when an MPS file is malformed or uses unsupported sections."""


class SolutionParseError(ValueError):
    """Raised when a solution file is malformed."""


@dataclass
class MpsModel:
    name: str
    sense: str  # "MIN" or "MAX"
    obj_name: Optional[str]
    obj_offset: float
    col_names: list[str]
    col_index: dict[str, int]
    col_cost: list[float]
    col_lower: list[float]
    col_upper: list[float]
    col_is_int: list[bool]
    row_names: list[str]
    row_senses: list[str]  # "L", "G", "E", or "R" (ranged)
    row_lower: list[float]
    row_upper: list[float]
    # Sparse row storage: for each constraint row i, list of (col_idx, coeff)
    row_entries: list[list[tuple[int, float]]]
    n_nnz: int
    warnings: list[str] = field(default_factory=list)

    @property
    def n_cols(self) -> int:
        return len(self.col_names)

    @property
    def n_rows(self) -> int:
        return len(self.row_names)

    @property
    def n_int(self) -> int:
        return sum(1 for flag in self.col_is_int if flag)


@dataclass
class SolutionData:
    status: str  # normalized: optimal, feasible, infeasible, unbounded, infeasible_or_unbounded, unknown
    raw_status: Optional[str]
    obj: Optional[float]
    dual_bound: Optional[float]
    values: Optional[dict[str, float]]
    positional_values: Optional[list[float]] = None


def _strip_inline_comment(tokens: list[str]) -> list[str]:
    """Truncate MPS free-format tokens at an inline '$' comment token."""
    for idx, tok in enumerate(tokens):
        if tok.startswith("$"):
            return tokens[:idx]
    return tokens


def _is_float_token(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _parse_finite_float(tok: str, context: str) -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise MpsParseError(f"Invalid float '{tok}' in {context}") from exc
    if not math.isfinite(val):
        raise MpsParseError(f"Non-finite float '{tok}' in {context}")
    return val


def _parse_bound_float(tok: str, context: str) -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise MpsParseError(f"Invalid float '{tok}' in {context}") from exc
    if math.isnan(val):
        raise MpsParseError(f"NaN bound '{tok}' in {context}")
    return val


def _open_mps_stream(path: Union[str, Path]) -> TextIO:
    p = Path(path)
    with p.open("rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b" or p.suffix.lower() == ".gz":
        raw = gzip.open(p, "rb")
        return io.TextIOWrapper(raw, encoding="latin-1", newline="")
    return p.open("r", encoding="latin-1", newline="")


def parse_mps(path: Union[str, Path]) -> MpsModel:
    """Parse an .mps or .mps.gz file independently in pure Python."""
    with _open_mps_stream(path) as stream:
        return parse_mps_stream(stream, source_name=str(path))


def parse_mps_text(text: str, source_name: str = "<string>") -> MpsModel:
    """Parse MPS content from a string."""
    return parse_mps_stream(io.StringIO(text), source_name=source_name)


def parse_mps_stream(stream: TextIO, source_name: str = "<stream>") -> MpsModel:
    """Parse an MPS text stream following MIPLIB 2017 / standard MPS rules."""
    model_name = ""
    sense = "MIN"
    explicit_obj_name: Optional[str] = None
    warnings: list[str] = []

    # All declared rows (including N rows until finalize)
    all_row_names: list[str] = []
    all_row_sense: list[str] = []
    all_row_index: dict[str, int] = {}
    all_row_entries: list[dict[int, float]] = []
    all_row_dups: dict[tuple[int, int], list[float]] = {}
    n_row_indices: list[int] = []

    # Columns
    col_names: list[str] = []
    col_index: dict[str, int] = {}
    col_in_intorg: list[bool] = []
    col_is_int: list[bool] = []
    col_lower: list[float] = []
    col_upper: list[float] = []
    col_has_bound: list[bool] = []

    # RHS and RANGES indexed by all_row_index
    row_rhs_raw: dict[int, float] = {}
    row_range_raw: dict[int, float] = {}

    first_rhs_name: Optional[str] = None
    first_range_name: Optional[str] = None
    first_bound_name: Optional[str] = None

    section = ""
    in_int_section = False
    saw_endata = False

    def get_or_add_col(cname: str, from_columns: bool = True) -> int:
        cidx = col_index.get(cname)
        if cidx is None:
            cidx = len(col_names)
            col_index[cname] = cidx
            col_names.append(cname)
            col_in_intorg.append(from_columns and in_int_section)
            col_is_int.append(from_columns and in_int_section)
            col_lower.append(0.0)
            col_upper.append(math.inf)
            col_has_bound.append(False)
        elif from_columns and in_int_section:
            col_in_intorg[cidx] = True
            col_is_int[cidx] = True
        return cidx

    known_sections = {
        "NAME",
        "OBJSENSE",
        "OBJNAME",
        "ROWS",
        "COLUMNS",
        "RHS",
        "RANGES",
        "BOUNDS",
        "ENDATA",
    }
    unsupported_sections = {
        "SOS",
        "QMATRIX",
        "QUADOBJ",
        "QSECTION",
        "QCMATRIX",
        "INDICATORS",
        "LAZYCONS",
        "USERCUTS",
        "PWLOBJ",
        "CONES",
    }

    for line_no, raw_line in enumerate(stream, start=1):
        if not raw_line or raw_line[0] == "*":
            continue
        stripped = raw_line.strip()
        if not stripped:
            continue

        # Section header starts at column 0 (non-whitespace)
        if raw_line[0] not in (" ", "\t"):
            tokens = _strip_inline_comment(stripped.split())
            if not tokens:
                continue
            head = tokens[0].upper()
            if head in unsupported_sections:
                raise MpsParseError(
                    f"{source_name}:{line_no}: unsupported MPS section '{head}'"
                )
            if head in known_sections:
                section = head
                if head == "NAME":
                    model_name = " ".join(tokens[1:]) if len(tokens) > 1 else ""
                elif head == "OBJSENSE":
                    if len(tokens) >= 2:
                        s_tok = tokens[1].upper()
                        if s_tok in ("MAX", "MAXIMIZE"):
                            sense = "MAX"
                        elif s_tok in ("MIN", "MINIMIZE"):
                            sense = "MIN"
                        else:
                            raise MpsParseError(
                                f"{source_name}:{line_no}: unknown OBJSENSE '{tokens[1]}'"
                            )
                elif head == "OBJNAME":
                    if len(tokens) >= 2:
                        explicit_obj_name = tokens[1]
                elif head == "ENDATA":
                    saw_endata = True
                    break
                continue
            else:
                raise MpsParseError(
                    f"{source_name}:{line_no}: unknown section header '{tokens[0]}'"
                )

        tokens = _strip_inline_comment(stripped.split())
        if not tokens:
            continue

        if section == "OBJSENSE":
            s_tok = tokens[0].upper()
            if s_tok in ("MAX", "MAXIMIZE"):
                sense = "MAX"
            elif s_tok in ("MIN", "MINIMIZE"):
                sense = "MIN"
            else:
                raise MpsParseError(
                    f"{source_name}:{line_no}: invalid OBJSENSE value '{tokens[0]}'"
                )

        elif section == "OBJNAME":
            explicit_obj_name = tokens[0]

        elif section == "ROWS":
            if len(tokens) < 2:
                raise MpsParseError(
                    f"{source_name}:{line_no}: malformed ROWS line '{stripped}'"
                )
            rsense = tokens[0].upper()
            rname = tokens[1]
            if rsense not in ("N", "L", "G", "E"):
                raise MpsParseError(
                    f"{source_name}:{line_no}: invalid row sense '{rsense}'"
                )
            if rname in all_row_index:
                raise MpsParseError(
                    f"{source_name}:{line_no}: duplicate row name '{rname}'"
                )
            ridx = len(all_row_names)
            all_row_index[rname] = ridx
            all_row_names.append(rname)
            all_row_sense.append(rsense)
            all_row_entries.append({})
            if rsense == "N":
                n_row_indices.append(ridx)

        elif section == "COLUMNS":
            if len(tokens) >= 3 and tokens[1].strip("'\"").upper() == "MARKER":
                mval = tokens[2].strip("'\"").upper()
                if mval == "INTORG":
                    in_int_section = True
                elif mval == "INTEND":
                    in_int_section = False
                else:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: unsupported COLUMNS marker '{tokens[2]}'"
                    )
                continue

            if len(tokens) < 3 or (len(tokens) - 1) % 2 != 0:
                raise MpsParseError(
                    f"{source_name}:{line_no}: malformed COLUMNS line '{stripped}'"
                )
            cname = tokens[0]
            cidx = get_or_add_col(cname, from_columns=True)
            for idx in range(1, len(tokens), 2):
                rname = tokens[idx]
                val = _parse_finite_float(
                    tokens[idx + 1], f"{source_name}:{line_no} COLUMNS"
                )
                ridx = all_row_index.get(rname)
                if ridx is None:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: undeclared row '{rname}' in COLUMNS"
                    )
                if val != 0.0:
                    rd = all_row_entries[ridx]
                    prev = rd.get(cidx)
                    if prev is None:
                        rd[cidx] = val
                    else:
                        key = (ridx, cidx)
                        dup_list = all_row_dups.get(key)
                        if dup_list is None:
                            all_row_dups[key] = [prev, val]
                        else:
                            dup_list.append(val)
                        rd[cidx] = prev + val

        elif section == "RHS":
            ntok = len(tokens)
            if ntok in (2, 4):
                rhs_name = ""
                start = 0
            elif ntok in (3, 5):
                rhs_name = tokens[0]
                start = 1
            elif ntok >= 2 and ntok % 2 == 0:
                rhs_name = ""
                start = 0
            elif ntok >= 3 and ntok % 2 == 1:
                rhs_name = tokens[0]
                start = 1
            else:
                raise MpsParseError(
                    f"{source_name}:{line_no}: malformed RHS line '{stripped}'"
                )

            if first_rhs_name is None:
                first_rhs_name = rhs_name
            if rhs_name != first_rhs_name:
                continue

            for idx in range(start, ntok, 2):
                rname = tokens[idx]
                val = _parse_finite_float(
                    tokens[idx + 1], f"{source_name}:{line_no} RHS"
                )
                ridx = all_row_index.get(rname)
                if ridx is None:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: undeclared row '{rname}' in RHS"
                    )
                row_rhs_raw[ridx] = val

        elif section == "RANGES":
            ntok = len(tokens)
            if ntok in (2, 4):
                range_name = ""
                start = 0
            elif ntok in (3, 5):
                range_name = tokens[0]
                start = 1
            elif ntok >= 2 and ntok % 2 == 0:
                range_name = ""
                start = 0
            elif ntok >= 3 and ntok % 2 == 1:
                range_name = tokens[0]
                start = 1
            else:
                raise MpsParseError(
                    f"{source_name}:{line_no}: malformed RANGES line '{stripped}'"
                )

            if first_range_name is None:
                first_range_name = range_name
            if range_name != first_range_name:
                continue

            for idx in range(start, ntok, 2):
                rname = tokens[idx]
                val = _parse_finite_float(
                    tokens[idx + 1], f"{source_name}:{line_no} RANGES"
                )
                ridx = all_row_index.get(rname)
                if ridx is None:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: undeclared row '{rname}' in RANGES"
                    )
                row_range_raw[ridx] = val

        elif section == "BOUNDS":
            btype = tokens[0].upper()
            if btype in ("SC", "SI"):
                raise MpsParseError(
                    f"{source_name}:{line_no}: unsupported semi-continuous/semi-integer bound '{btype}'"
                )
            if btype not in ("LO", "UP", "FX", "FR", "MI", "PL", "BV", "LI", "UI"):
                raise MpsParseError(
                    f"{source_name}:{line_no}: unknown bound type '{btype}'"
                )

            ntok = len(tokens)
            val: Optional[float] = None
            if btype in ("FR", "BV", "MI", "PL"):
                if ntok == 2:
                    bname = ""
                    cname = tokens[1]
                elif ntok == 3:
                    if tokens[2] in col_index and (
                        tokens[1] not in col_index or first_bound_name == tokens[1]
                    ):
                        bname = tokens[1]
                        cname = tokens[2]
                    elif tokens[1] in col_index and _is_float_token(tokens[2]):
                        bname = ""
                        cname = tokens[1]
                    else:
                        bname = tokens[1]
                        cname = tokens[2]
                elif ntok == 4:
                    bname = tokens[1]
                    cname = tokens[2]
                else:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: malformed BOUNDS line '{stripped}'"
                    )
            else:
                if ntok == 3:
                    bname = ""
                    cname = tokens[1]
                    val = _parse_bound_float(
                        tokens[2], f"{source_name}:{line_no} BOUNDS"
                    )
                elif ntok == 4:
                    bname = tokens[1]
                    cname = tokens[2]
                    val = _parse_bound_float(
                        tokens[3], f"{source_name}:{line_no} BOUNDS"
                    )
                else:
                    raise MpsParseError(
                        f"{source_name}:{line_no}: malformed BOUNDS line '{stripped}'"
                    )

            if first_bound_name is None:
                first_bound_name = bname
            if bname != first_bound_name:
                continue

            if cname not in col_index:
                warnings.append(
                    f"{source_name}:{line_no}: column '{cname}' in BOUNDS not declared in COLUMNS; adding zero column"
                )
            cidx = get_or_add_col(cname, from_columns=False)
            col_has_bound[cidx] = True

            if btype == "LO":
                assert val is not None
                col_lower[cidx] = val
            elif btype == "UP":
                assert val is not None
                col_upper[cidx] = val
            elif btype == "FX":
                assert val is not None
                col_lower[cidx] = val
                col_upper[cidx] = val
            elif btype == "FR":
                col_lower[cidx] = -math.inf
                col_upper[cidx] = math.inf
            elif btype == "MI":
                col_lower[cidx] = -math.inf
            elif btype == "PL":
                col_upper[cidx] = math.inf
            elif btype == "BV":
                col_lower[cidx] = 0.0
                col_upper[cidx] = 1.0
                col_is_int[cidx] = True
            elif btype == "LI":
                assert val is not None
                col_lower[cidx] = val
                col_is_int[cidx] = True
            elif btype == "UI":
                assert val is not None
                col_upper[cidx] = val
                col_is_int[cidx] = True

        else:
            raise MpsParseError(
                f"{source_name}:{line_no}: data line outside a valid section: '{stripped}'"
            )

    if not saw_endata:
        warnings.append(f"{source_name}: missing ENDATA terminator")

    # Resolve any duplicate (row, col) entries with exact math.fsum
    for (ridx, cidx), terms in all_row_dups.items():
        all_row_entries[ridx][cidx] = math.fsum(terms)

    # Apply MIPLIB 2017 / standard MPS INTORG default upper bound:
    # Variables declared inside INTORG..INTEND with NO BOUNDS entries default to [0, 1].
    # If any BOUNDS entry was specified, default base bounds were [0, +inf).
    for cidx in range(len(col_names)):
        if col_in_intorg[cidx] and not col_has_bound[cidx]:
            col_upper[cidx] = 1.0

    # Resolve objective row
    obj_ridx: Optional[int] = None
    if explicit_obj_name is not None:
        if explicit_obj_name not in all_row_index:
            raise MpsParseError(
                f"{source_name}: OBJNAME '{explicit_obj_name}' not found in ROWS"
            )
        cand = all_row_index[explicit_obj_name]
        if all_row_sense[cand] != "N":
            raise MpsParseError(
                f"{source_name}: OBJNAME '{explicit_obj_name}' is not an 'N' row"
            )
        obj_ridx = cand
    elif n_row_indices:
        obj_ridx = n_row_indices[0]

    obj_name = all_row_names[obj_ridx] if obj_ridx is not None else None
    col_cost = [0.0] * len(col_names)
    obj_offset = 0.0
    if obj_ridx is not None:
        for cidx, coeff in all_row_entries[obj_ridx].items():
            col_cost[cidx] = coeff
        if obj_ridx in row_rhs_raw:
            # MPS convention: c^T x - z = rhs_obj => z = c^T x - rhs_obj
            obj_offset = -row_rhs_raw[obj_ridx]

    # Build constraint rows (all non-N rows) with exact RHS and RANGES rules
    row_names: list[str] = []
    row_senses: list[str] = []
    row_lower: list[float] = []
    row_upper: list[float] = []
    row_entries: list[list[tuple[int, float]]] = []
    n_nnz = 0

    for ridx, rname in enumerate(all_row_names):
        rsense = all_row_sense[ridx]
        if rsense == "N":
            continue
        rhs = row_rhs_raw.get(ridx, 0.0)
        rng = row_range_raw.get(ridx)

        if rng is not None:
            out_sense = "R"
            if rsense == "L":
                lhs = rhs - abs(rng)
                ubs = rhs
            elif rsense == "G":
                lhs = rhs
                ubs = rhs + abs(rng)
            elif rsense == "E":
                if rng > 0.0:
                    lhs = rhs
                    ubs = rhs + rng
                elif rng < 0.0:
                    lhs = rhs + rng
                    ubs = rhs
                else:
                    lhs = rhs
                    ubs = rhs
            else:
                raise AssertionError(f"Unexpected row sense {rsense}")
        else:
            out_sense = rsense
            if rsense == "L":
                lhs = -math.inf
                ubs = rhs
            elif rsense == "G":
                lhs = rhs
                ubs = math.inf
            elif rsense == "E":
                lhs = rhs
                ubs = rhs
            else:
                raise AssertionError(f"Unexpected row sense {rsense}")

        entries = [
            (cidx, coeff)
            for cidx, coeff in all_row_entries[ridx].items()
            if coeff != 0.0
        ]
        entries.sort(key=lambda kv: kv[0])
        n_nnz += len(entries)
        row_names.append(rname)
        row_senses.append(out_sense)
        row_lower.append(lhs)
        row_upper.append(ubs)
        row_entries.append(entries)

    return MpsModel(
        name=model_name,
        sense=sense,
        obj_name=obj_name,
        obj_offset=obj_offset,
        col_names=col_names,
        col_index=col_index,
        col_cost=col_cost,
        col_lower=col_lower,
        col_upper=col_upper,
        col_is_int=col_is_int,
        row_names=row_names,
        row_senses=row_senses,
        row_lower=row_lower,
        row_upper=row_upper,
        row_entries=row_entries,
        n_nnz=n_nnz,
        warnings=warnings,
    )


def normalize_status(raw: Optional[str]) -> str:
    """Map solver status strings to canonical verification categories."""
    if raw is None:
        return "unknown"
    key = "".join(ch for ch in raw.strip().lower() if ch.isalnum())
    if key in ("optimal", "opt", "koptimal", "mipoptimal", "lpoptimal", "integeroptimal"):
        return "optimal"
    if key in (
        "feasible",
        "feas",
        "suboptimal",
        "timelimit",
        "ktimelimit",
        "nodelimit",
        "knodelimit",
        "iterlimit",
        "iterationlimit",
        "kiterationlimit",
        "solutionlimit",
        "ksolutionlimit",
        "gaplimit",
        "feasiblenotoptimal",
        "stopped",
    ):
        return "feasible"
    if key in ("infeasible", "inf", "kinfeasible", "infeas"):
        return "infeasible"
    if key in ("unbounded", "unb", "kunbounded"):
        return "unbounded"
    if key in (
        "infeasibleorunbounded",
        "unboundedorinfeasible",
        "inforunb",
        "kunboundedorinfeasible",
        "kinfeasibleorunbounded",
    ):
        return "infeasible_or_unbounded"
    return "unknown"


def _parse_optional_float(val: Any, field_name: str) -> Optional[float]:
    if val is None:
        return None
    if isinstance(val, bool):
        raise SolutionParseError(f"Field '{field_name}' cannot be boolean")
    try:
        return float(val)
    except (TypeError, ValueError) as exc:
        raise SolutionParseError(
            f"Field '{field_name}' must be numeric, got {val!r}"
        ) from exc


def parse_solution_dict(data: dict[str, Any]) -> SolutionData:
    """Parse a solution from a JSON-compatible Python dictionary."""
    raw_status = data.get("status")
    if raw_status is not None and not isinstance(raw_status, str):
        raw_status = str(raw_status)

    obj_raw = None
    for k in ("obj", "objective", "primal_obj", "objective_value"):
        if k in data and data[k] is not None:
            obj_raw = data[k]
            break
    obj = _parse_optional_float(obj_raw, "obj")

    db_raw = None
    for k in ("dual_bound", "best_bound", "bound"):
        if k in data and data[k] is not None:
            db_raw = data[k]
            break
    dual_bound = _parse_optional_float(db_raw, "dual_bound")

    vals_raw = None
    for k in ("values", "primal", "variables", "x"):
        if k in data:
            vals_raw = data[k]
            break

    values: Optional[dict[str, float]] = None
    positional_values: Optional[list[float]] = None

    if vals_raw is None:
        values = None
    elif isinstance(vals_raw, dict):
        values = {}
        for vname, vval in vals_raw.items():
            if isinstance(vval, bool):
                raise SolutionParseError(
                    f"Variable '{vname}' value cannot be boolean"
                )
            try:
                values[str(vname)] = float(vval)
            except (TypeError, ValueError) as exc:
                raise SolutionParseError(
                    f"Variable '{vname}' has non-numeric value {vval!r}"
                ) from exc
    elif isinstance(vals_raw, list):
        positional_values = []
        for idx, vval in enumerate(vals_raw):
            if isinstance(vval, bool):
                raise SolutionParseError(
                    f"Positional value [{idx}] cannot be boolean"
                )
            try:
                positional_values.append(float(vval))
            except (TypeError, ValueError) as exc:
                raise SolutionParseError(
                    f"Positional value [{idx}] is non-numeric: {vval!r}"
                ) from exc
    else:
        raise SolutionParseError(
            f"'values' must be an object or array, got {type(vals_raw).__name__}"
        )

    norm_status = normalize_status(raw_status)
    if raw_status is None and (values is not None or positional_values is not None):
        norm_status = "feasible"

    return SolutionData(
        status=norm_status,
        raw_status=raw_status,
        obj=obj,
        dual_bound=dual_bound,
        values=values,
        positional_values=positional_values,
    )


def parse_sol_text(text: str) -> SolutionData:
    """Parse standard .sol text format (MIPLIB/SCIP/CPLEX/Gurobi/HiGHS)."""
    raw_status: Optional[str] = None
    obj: Optional[float] = None
    dual_bound: Optional[float] = None
    values: dict[str, float] = {}

    lines = text.splitlines()
    in_highs_status = False
    in_highs_cols = False
    has_any_var = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        # HiGHS .sol section markers
        if stripped.startswith("#"):
            low = stripped.lower()
            if low.startswith("# columns"):
                in_highs_cols = True
                continue
            if low.startswith("# rows") or low.startswith("# dual"):
                in_highs_cols = False
                # Stop reading primal variable values once HiGHS row/dual section starts
                if has_any_var:
                    break
                continue
            if "objective value" in low and "=" in stripped and obj is None:
                rhs_part = stripped.split("=", 1)[1].strip().split()[0]
                if _is_float_token(rhs_part):
                    obj = float(rhs_part)
            continue

        low = stripped.lower()
        if low == "model status":
            in_highs_status = True
            continue
        if in_highs_status:
            raw_status = stripped
            in_highs_status = False
            continue
        if low in ("feasible", "infeasible", "none", "not set") and not has_any_var:
            if raw_status is None:
                raw_status = stripped
            continue

        if low.startswith("solution status:"):
            raw_status = stripped.split(":", 1)[1].strip()
            continue
        if low.startswith("status:"):
            raw_status = stripped.split(":", 1)[1].strip()
            continue
        if low.startswith("objective value:"):
            tok = stripped.split(":", 1)[1].strip().split()[0]
            obj = _parse_optional_float(tok, f".sol:{line_no} objective value")
            continue
        if low.startswith("objective ") and not in_highs_cols:
            tok = stripped.split()[1]
            if _is_float_token(tok):
                obj = float(tok)
                continue

        tokens = stripped.split()
        head = tokens[0]
        head_low = head.lower()

        if head_low == "=obj=":
            if len(tokens) < 2:
                raise SolutionParseError(f".sol:{line_no}: missing value after =obj=")
            obj = _parse_optional_float(tokens[1], f".sol:{line_no} =obj=")
            continue
        if head_low in ("=dual=", "=dual_bound=", "=bestbound="):
            if len(tokens) < 2:
                raise SolutionParseError(f".sol:{line_no}: missing value after {head}")
            dual_bound = _parse_optional_float(tokens[1], f".sol:{line_no} {head}")
            continue
        if head_low == "=status=":
            if len(tokens) >= 2:
                raw_status = " ".join(tokens[1:])
            continue
        if head.startswith("=") and head.endswith("="):
            # Other MIPLIB metadata lines such as =infeas=
            continue

        if len(tokens) < 2:
            raise SolutionParseError(
                f".sol:{line_no}: expected '<var_name> <value>', got '{stripped}'"
            )
        vname = tokens[0]
        try:
            vval = float(tokens[1])
        except ValueError as exc:
            raise SolutionParseError(
                f".sol:{line_no}: non-numeric value '{tokens[1]}' for variable '{vname}'"
            ) from exc
        values[vname] = vval
        has_any_var = True

    norm_status = normalize_status(raw_status)
    if raw_status is None and has_any_var:
        norm_status = "feasible"

    # If the file explicitly declared infeasible/unbounded with no variable lines,
    # treat values as None rather than an all-zero primal vector.
    final_values: Optional[dict[str, float]] = values
    if not has_any_var and norm_status in ("infeasible", "unbounded", "infeasible_or_unbounded", "unknown"):
        final_values = None

    return SolutionData(
        status=norm_status,
        raw_status=raw_status,
        obj=obj,
        dual_bound=dual_bound,
        values=final_values,
    )


def parse_solution(source: Union[str, Path, dict[str, Any]]) -> SolutionData:
    """Parse a solution from a dict, JSON file, .sol file, or '-' (stdin)."""
    if isinstance(source, dict):
        return parse_solution_dict(source)

    if str(source) == "-":
        text = sys.stdin.read()
    else:
        text = Path(source).read_text(encoding="utf-8")

    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SolutionParseError(f"Invalid JSON in solution: {exc}") from exc
        if not isinstance(data, dict):
            raise SolutionParseError("Solution JSON root must be an object")
        return parse_solution_dict(data)

    return parse_sol_text(text)


def _sum_terms(terms: Iterable[float], mode: str) -> float:
    if mode == "exact":
        return math.fsum(terms)
    if mode == "kahan":
        # Neumaier improved Kahan-Babuska compensated summation
        s = 0.0
        c = 0.0
        for t in terms:
            tmp = s + t
            if abs(s) >= abs(t):
                c += (s - tmp) + t
            else:
                c += (t - tmp) + s
            s = tmp
        return s + c
    if mode == "naive":
        s = 0.0
        for t in terms:
            s += t
        return s
    raise ValueError(f"Unknown sum_mode '{mode}' (expected exact, kahan, or naive)")


def _json_safe_float(val: Optional[float]) -> Union[float, str, None]:
    if val is None:
        return None
    if math.isfinite(val):
        return val
    if math.isnan(val):
        return "NaN"
    return "Infinity" if val > 0 else "-Infinity"


def verify_solution(
    model: MpsModel,
    sol: SolutionData,
    *,
    tol: float = 1e-6,
    bound_tol: Optional[float] = None,
    int_tol: Optional[float] = None,
    row_tol: Optional[float] = None,
    row_rel_tol: float = 1e-12,
    obj_tol: Optional[float] = None,
    ref_obj: Optional[float] = None,
    ref_status: Optional[str] = None,
    ref_tol: float = 1e-6,
    sum_mode: str = "exact",
    max_details: int = 10,
    mps_file: Optional[str] = None,
    sol_file: Optional[str] = None,
) -> dict[str, Any]:
    """Verify a parsed solution against a parsed MPS model in exact float64."""
    b_tol = tol if bound_tol is None else bound_tol
    i_tol = tol if int_tol is None else int_tol
    r_tol = tol if row_tol is None else row_tol
    o_tol = tol if obj_tol is None else obj_tol

    norm_ref_status = normalize_status(ref_status) if ref_status is not None else None
    if norm_ref_status is None and ref_obj is not None:
        norm_ref_status = "optimal"

    failures: list[str] = []
    checks = {
        "finite": True,
        "unknown_vars": True,
        "bounds": True,
        "integrality": True,
        "rows": True,
        "objective": True,
        "dual_bound": True,
        "reference": True,
    }

    details: dict[str, Any] = {
        "sum_mode": sum_mode,
        "tolerances": {
            "bound_tol": b_tol,
            "int_tol": i_tol,
            "row_tol": r_tol,
            "row_rel_tol": row_rel_tol,
            "obj_tol": o_tol,
            "ref_tol": ref_tol,
        },
        "bound_violations": [],
        "int_violations": [],
        "row_violations": [],
        "n_bound_violations": 0,
        "n_int_violations": 0,
        "n_row_violations": 0,
        "worst_bound_var": None,
        "worst_int_var": None,
        "worst_row": None,
        "max_row_cancellation_ratio": 1.0,
        "dual_gap": None,
        "dual_rel_gap": None,
        "ref_obj": ref_obj,
        "ref_status": norm_ref_status,
        "ref_diff": None,
        "unknown_vars": [],
        "model_warnings": list(model.warnings),
    }

    base_report = {
        "mps_file": mps_file,
        "sol_file": sol_file,
        "model": {
            "name": model.name,
            "sense": model.sense,
            "n_rows": model.n_rows,
            "n_cols": model.n_cols,
            "n_int": model.n_int,
            "n_nnz": model.n_nnz,
            "obj_name": model.obj_name,
            "obj_offset": model.obj_offset,
        },
        "solution": {
            "status": sol.status,
            "raw_status": sol.raw_status,
            "reported_obj": _json_safe_float(sol.obj),
            "dual_bound": _json_safe_float(sol.dual_bound),
            "n_values_provided": (
                len(sol.values)
                if sol.values is not None
                else (len(sol.positional_values) if sol.positional_values is not None else 0)
            ),
        },
    }

    def finalize(
        recomputed_obj: Optional[float],
        obj_diff: Optional[float],
        max_bound_viol: Optional[float],
        max_int_viol: Optional[float],
        max_row_viol: Optional[float],
        max_row_rel_viol: Optional[float],
    ) -> dict[str, Any]:
        passed = (len(failures) == 0) and all(checks.values())
        return {
            "verdict": "PASS" if passed else "FAIL",
            "pass": passed,
            **base_report,
            "recomputed_obj": _json_safe_float(recomputed_obj),
            "obj_diff": _json_safe_float(obj_diff),
            "max_bound_viol": _json_safe_float(max_bound_viol),
            "max_int_viol": _json_safe_float(max_int_viol),
            "max_row_viol": _json_safe_float(max_row_viol),
            "max_row_rel_viol": _json_safe_float(max_row_rel_viol),
            "checks": checks,
            "failures": failures,
            "details": details,
        }

    # Handle non-primal statuses (infeasible / unbounded / unknown)
    if sol.status in ("infeasible", "unbounded", "infeasible_or_unbounded"):
        if norm_ref_status is None:
            checks["reference"] = False
            failures.append(
                f"status '{sol.status}' cannot be externally verified without --ref-status"
            )
        elif sol.status == "infeasible":
            if norm_ref_status != "infeasible":
                checks["reference"] = False
                failures.append(
                    f"false_infeasible: claimed infeasible but reference status is '{norm_ref_status}'"
                )
        elif sol.status == "unbounded":
            if norm_ref_status != "unbounded":
                checks["reference"] = False
                failures.append(
                    f"false_unbounded: claimed unbounded but reference status is '{norm_ref_status}'"
                )
        elif sol.status == "infeasible_or_unbounded":
            if norm_ref_status not in ("infeasible", "unbounded", "infeasible_or_unbounded"):
                checks["reference"] = False
                failures.append(
                    f"status mismatch: claimed '{sol.status}' but reference status is '{norm_ref_status}'"
                )
        return finalize(None, None, 0.0, 0.0, 0.0, 0.0)

    if sol.status not in ("optimal", "feasible"):
        checks["finite"] = False
        failures.append(f"unsupported or non-feasible solution status '{sol.status}'")
        return finalize(None, None, 0.0, 0.0, 0.0, 0.0)

    if sol.values is None and sol.positional_values is None:
        checks["finite"] = False
        failures.append("missing primal variable values for primal solution")
        return finalize(None, None, 0.0, 0.0, 0.0, 0.0)

    # Check numeric finiteness of reported obj and dual_bound
    if sol.obj is not None and not math.isfinite(sol.obj):
        checks["finite"] = False
        failures.append(f"non-finite reported objective: {sol.obj}")

    if sol.dual_bound is not None and math.isnan(sol.dual_bound):
        checks["finite"] = False
        failures.append("NaN dual_bound")

    # Build dense float64 primal vector x of length n_cols (omitted variables default to 0.0)
    n_cols = model.n_cols
    x = [0.0] * n_cols
    non_finite_vars: list[str] = []
    unknown_vars: list[str] = []

    if sol.positional_values is not None:
        if len(sol.positional_values) != n_cols:
            checks["unknown_vars"] = False
            failures.append(
                f"positional values length {len(sol.positional_values)} != model n_cols {n_cols}"
            )
            return finalize(None, None, 0.0, 0.0, 0.0, 0.0)
        for j, vval in enumerate(sol.positional_values):
            if not math.isfinite(vval):
                non_finite_vars.append(model.col_names[j])
            else:
                x[j] = vval
    else:
        assert sol.values is not None
        col_index = model.col_index
        for vname, vval in sol.values.items():
            if not math.isfinite(vval):
                non_finite_vars.append(vname)
                continue
            j = col_index.get(vname)
            if j is None:
                unknown_vars.append(vname)
            else:
                x[j] = vval

    if non_finite_vars:
        checks["finite"] = False
        failures.append(
            f"non-finite primal values for {len(non_finite_vars)} variable(s): {non_finite_vars[:max_details]}"
        )
        return finalize(None, None, None, None, None, None)

    if unknown_vars:
        checks["unknown_vars"] = False
        details["unknown_vars"] = unknown_vars[:max_details]
        failures.append(
            f"{len(unknown_vars)} unknown variable(s) not in MPS model: {unknown_vars[:max_details]}"
        )

    # (a) Variable bounds check: l_j - tol <= x_j <= u_j + tol
    max_bound_viol = 0.0
    worst_bound_var: Optional[dict[str, Any]] = None
    bound_viols: list[dict[str, Any]] = []

    for j in range(n_cols):
        xj = x[j]
        lb = model.col_lower[j]
        ub = model.col_upper[j]
        v_lo = (lb - xj) if (lb > -math.inf and xj < lb) else 0.0
        v_up = (xj - ub) if (ub < math.inf and xj > ub) else 0.0
        viol = v_lo if v_lo >= v_up else v_up
        if viol > max_bound_viol:
            max_bound_viol = viol
            worst_bound_var = {
                "var": model.col_names[j],
                "value": xj,
                "lb": lb if math.isfinite(lb) else None,
                "ub": ub if math.isfinite(ub) else None,
                "viol": viol,
            }
        if viol > b_tol:
            bound_viols.append(
                {
                    "var": model.col_names[j],
                    "value": xj,
                    "lb": lb if math.isfinite(lb) else None,
                    "ub": ub if math.isfinite(ub) else None,
                    "viol": viol,
                }
            )

    if bound_viols:
        checks["bounds"] = False
        bound_viols.sort(key=lambda d: d["viol"], reverse=True)
        details["n_bound_violations"] = len(bound_viols)
        details["bound_violations"] = bound_viols[:max_details]
        failures.append(
            f"bound violation: {len(bound_viols)} variable(s) exceed tol={b_tol:.3e}, "
            f"max_bound_viol={max_bound_viol:.3e}"
        )
    details["worst_bound_var"] = worst_bound_var

    # (b) Integrality check: |x_j - round(x_j)| <= int_tol
    max_int_viol = 0.0
    worst_int_var: Optional[dict[str, Any]] = None
    int_viols: list[dict[str, Any]] = []

    for j in range(n_cols):
        if not model.col_is_int[j]:
            continue
        xj = x[j]
        nearest = round(xj)
        viol = abs(xj - nearest)
        if viol > max_int_viol:
            max_int_viol = viol
            worst_int_var = {
                "var": model.col_names[j],
                "value": xj,
                "nearest_int": nearest,
                "viol": viol,
            }
        if viol > i_tol:
            int_viols.append(
                {
                    "var": model.col_names[j],
                    "value": xj,
                    "nearest_int": nearest,
                    "viol": viol,
                }
            )

    if int_viols:
        checks["integrality"] = False
        int_viols.sort(key=lambda d: d["viol"], reverse=True)
        details["n_int_violations"] = len(int_viols)
        details["int_violations"] = int_viols[:max_details]
        failures.append(
            f"integrality violation: {len(int_viols)} integer variable(s) exceed tol={i_tol:.3e}, "
            f"max_int_viol={max_int_viol:.3e}"
        )
    details["worst_int_var"] = worst_int_var

    # (c) Linear constraints check: lhs <= a_i^T x <= rhs (including RANGES)
    max_row_viol = 0.0
    max_row_rel_viol = 0.0
    max_cancel_ratio = 1.0
    worst_row: Optional[dict[str, Any]] = None
    row_viols: list[dict[str, Any]] = []

    for i in range(model.n_rows):
        entries = model.row_entries[i]
        terms = [coeff * x[cidx] for cidx, coeff in entries]
        act = _sum_terms(terms, sum_mode)
        if terms:
            abs_sum = math.fsum(abs(t) for t in terms)
            cancel_ratio = abs_sum / max(1.0, abs(act))
            if cancel_ratio > max_cancel_ratio:
                max_cancel_ratio = cancel_ratio

        lhs = model.row_lower[i]
        rhs = model.row_upper[i]
        v_lhs = (lhs - act) if (lhs > -math.inf and act < lhs) else 0.0
        v_rhs = (act - rhs) if (rhs < math.inf and act > rhs) else 0.0

        if v_lhs >= v_rhs:
            abs_viol = v_lhs
            ref_bound = lhs if v_lhs > 0.0 else (rhs if math.isfinite(rhs) else 0.0)
        else:
            abs_viol = v_rhs
            ref_bound = rhs

        scale = max(1.0, abs(ref_bound)) if math.isfinite(ref_bound) else 1.0
        rel_viol = abs_viol / scale

        if abs_viol > max_row_viol:
            max_row_viol = abs_viol
            worst_row = {
                "row": model.row_names[i],
                "sense": model.row_senses[i],
                "activity": act,
                "lhs": lhs if math.isfinite(lhs) else None,
                "rhs": rhs if math.isfinite(rhs) else None,
                "abs_viol": abs_viol,
                "rel_viol": rel_viol,
            }
        if rel_viol > max_row_rel_viol:
            max_row_rel_viol = rel_viol

        eff_tol = max(r_tol, row_rel_tol * scale)
        if abs_viol > eff_tol:
            row_viols.append(
                {
                    "row": model.row_names[i],
                    "sense": model.row_senses[i],
                    "activity": act,
                    "lhs": lhs if math.isfinite(lhs) else None,
                    "rhs": rhs if math.isfinite(rhs) else None,
                    "abs_viol": abs_viol,
                    "rel_viol": rel_viol,
                    "eff_tol": eff_tol,
                }
            )

    details["max_row_cancellation_ratio"] = max_cancel_ratio
    details["worst_row"] = worst_row
    if row_viols:
        checks["rows"] = False
        row_viols.sort(key=lambda d: d["abs_viol"], reverse=True)
        details["n_row_violations"] = len(row_viols)
        details["row_violations"] = row_viols[:max_details]
        failures.append(
            f"constraint violation: {len(row_viols)} row(s) exceed tolerance, "
            f"max_row_viol={max_row_viol:.3e}, max_row_rel_viol={max_row_rel_viol:.3e}"
        )

    # (d) Objective check: recomputed c^T x + offset matches reported obj
    obj_terms = [model.col_cost[j] * x[j] for j in range(n_cols) if model.col_cost[j] != 0.0]
    if model.obj_offset != 0.0:
        obj_terms.append(model.obj_offset)
    recomputed_obj = _sum_terms(obj_terms, sum_mode)

    obj_diff: Optional[float] = None
    if sol.obj is not None and math.isfinite(sol.obj):
        obj_diff = abs(recomputed_obj - sol.obj)
        obj_tol_eff = max(o_tol, o_tol * max(1.0, abs(sol.obj)))
        if obj_diff > obj_tol_eff:
            checks["objective"] = False
            failures.append(
                f"objective mismatch: recomputed={recomputed_obj:.12g}, reported={sol.obj:.12g}, "
                f"diff={obj_diff:.3e} > tol={obj_tol_eff:.3e}"
            )

    # (e1) Dual bound vs primal objective consistency
    if sol.dual_bound is not None and not math.isnan(sol.dual_bound):
        db = sol.dual_bound
        if math.isfinite(db):
            db_tol = max(tol, tol * max(1.0, abs(recomputed_obj), abs(db)))
            if model.sense == "MIN":
                if db > recomputed_obj + db_tol:
                    checks["dual_bound"] = False
                    failures.append(
                        f"dual_bound_inconsistent (MIN): dual_bound={db:.12g} > "
                        f"primal_obj={recomputed_obj:.12g} + tol={db_tol:.3e}"
                    )
            else:
                if db < recomputed_obj - db_tol:
                    checks["dual_bound"] = False
                    failures.append(
                        f"dual_bound_inconsistent (MAX): dual_bound={db:.12g} < "
                        f"primal_obj={recomputed_obj:.12g} - tol={db_tol:.3e}"
                    )
            dual_gap = abs(recomputed_obj - db)
            details["dual_gap"] = dual_gap
            details["dual_rel_gap"] = dual_gap / max(1e-10, abs(recomputed_obj))
        else:
            # Infinite dual bound: -inf is valid for MIN, +inf is valid for MAX; opposite sign is invalid
            if model.sense == "MIN" and db > 0:
                checks["dual_bound"] = False
                failures.append("dual_bound_inconsistent (MIN): dual_bound is +Infinity")
            elif model.sense == "MAX" and db < 0:
                checks["dual_bound"] = False
                failures.append("dual_bound_inconsistent (MAX): dual_bound is -Infinity")

    # (e2) Reference status & objective check
    if norm_ref_status == "infeasible":
        checks["reference"] = False
        failures.append(
            f"status mismatch: claimed '{sol.status}' with primal solution, "
            f"but reference status is 'infeasible'"
        )
    elif norm_ref_status == "unbounded" and sol.status == "optimal":
        checks["reference"] = False
        failures.append(
            "status mismatch: claimed 'optimal', but reference status is 'unbounded'"
        )

    if ref_obj is not None:
        if not math.isfinite(ref_obj):
            checks["reference"] = False
            failures.append(f"non-finite --ref-obj: {ref_obj}")
        else:
            ref_tol_eff = max(ref_tol, ref_tol * max(1.0, abs(ref_obj)))
            ref_diff = recomputed_obj - ref_obj
            details["ref_diff"] = ref_diff

            if model.sense == "MIN":
                if recomputed_obj < ref_obj - ref_tol_eff:
                    checks["reference"] = False
                    failures.append(
                        f"better_than_ref_optimal (MIN): recomputed={recomputed_obj:.12g} < "
                        f"ref_obj={ref_obj:.12g} - tol={ref_tol_eff:.3e}"
                    )
                elif sol.status == "optimal" and recomputed_obj > ref_obj + ref_tol_eff:
                    checks["reference"] = False
                    failures.append(
                        f"suboptimal_claimed_optimal (MIN): recomputed={recomputed_obj:.12g} > "
                        f"ref_obj={ref_obj:.12g} + tol={ref_tol_eff:.3e}"
                    )
                if (
                    sol.dual_bound is not None
                    and math.isfinite(sol.dual_bound)
                    and sol.dual_bound > ref_obj + ref_tol_eff
                ):
                    checks["dual_bound"] = False
                    failures.append(
                        f"invalid_dual_bound_vs_ref (MIN): dual_bound={sol.dual_bound:.12g} > "
                        f"ref_obj={ref_obj:.12g} + tol={ref_tol_eff:.3e}"
                    )
            else:
                if recomputed_obj > ref_obj + ref_tol_eff:
                    checks["reference"] = False
                    failures.append(
                        f"better_than_ref_optimal (MAX): recomputed={recomputed_obj:.12g} > "
                        f"ref_obj={ref_obj:.12g} + tol={ref_tol_eff:.3e}"
                    )
                elif sol.status == "optimal" and recomputed_obj < ref_obj - ref_tol_eff:
                    checks["reference"] = False
                    failures.append(
                        f"suboptimal_claimed_optimal (MAX): recomputed={recomputed_obj:.12g} < "
                        f"ref_obj={ref_obj:.12g} - tol={ref_tol_eff:.3e}"
                    )
                if (
                    sol.dual_bound is not None
                    and math.isfinite(sol.dual_bound)
                    and sol.dual_bound < ref_obj - ref_tol_eff
                ):
                    checks["dual_bound"] = False
                    failures.append(
                        f"invalid_dual_bound_vs_ref (MAX): dual_bound={sol.dual_bound:.12g} < "
                        f"ref_obj={ref_obj:.12g} - tol={ref_tol_eff:.3e}"
                    )

    return finalize(
        recomputed_obj=recomputed_obj,
        obj_diff=obj_diff,
        max_bound_viol=max_bound_viol,
        max_int_viol=max_int_viol,
        max_row_viol=max_row_viol,
        max_row_rel_viol=max_row_rel_viol,
    )


def verify_files(
    mps_path: Union[str, Path],
    sol_path: Union[str, Path, dict[str, Any]],
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience wrapper: parse MPS + solution and run verify_solution."""
    model = parse_mps(mps_path)
    sol = parse_solution(sol_path)
    sol_label = "<dict>" if isinstance(sol_path, dict) else str(sol_path)
    return verify_solution(
        model,
        sol,
        mps_file=str(mps_path),
        sol_file=sol_label,
        **kwargs,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Independent external float64 MILP/LP solution verifier (.mps / .mps.gz)."
    )
    p.add_argument("mps", help="Path to .mps or .mps.gz problem file")
    p.add_argument("sol", help="Path to solution file (.json or .sol, or '-' for stdin)")
    p.add_argument(
        "--tol",
        type=float,
        default=1e-6,
        help="Default tolerance for bounds, integrality, rows, objective, dual bound (default: 1e-6)",
    )
    p.add_argument("--bound-tol", type=float, default=None, help="Override variable bound tolerance")
    p.add_argument("--int-tol", type=float, default=None, help="Override integrality tolerance")
    p.add_argument("--row-tol", type=float, default=None, help="Override row absolute tolerance")
    p.add_argument(
        "--row-rel-tol",
        type=float,
        default=1e-12,
        help="Row relative tolerance factor for large-RHS rows: eff_tol = max(row_tol, row_rel_tol * max(1, |bound|)) (default: 1e-12)",
    )
    p.add_argument("--obj-tol", type=float, default=None, help="Override objective check tolerance")
    p.add_argument(
        "--ref-obj",
        type=float,
        default=None,
        help="Optional reference optimal objective (e.g. MIPLIB 2017)",
    )
    p.add_argument(
        "--ref-status",
        type=str,
        default=None,
        help="Optional reference status (optimal, infeasible, unbounded, feasible)",
    )
    p.add_argument(
        "--ref-tol",
        type=float,
        default=1e-6,
        help="Tolerance for reference objective comparison: ref_tol * max(1, |ref_obj|) (default: 1e-6)",
    )
    p.add_argument(
        "--sum-mode",
        choices=("exact", "kahan", "naive"),
        default="exact",
        help="Summation algorithm for row activities and objective (default: exact via math.fsum)",
    )
    p.add_argument(
        "--max-details",
        type=int,
        default=10,
        help="Max violations reported per category in details (default: 10)",
    )
    p.add_argument("--compact", action="store_true", help="Emit single-line JSON output")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        report = verify_files(
            args.mps,
            args.sol,
            tol=args.tol,
            bound_tol=args.bound_tol,
            int_tol=args.int_tol,
            row_tol=args.row_tol,
            row_rel_tol=args.row_rel_tol,
            obj_tol=args.obj_tol,
            ref_obj=args.ref_obj,
            ref_status=args.ref_status,
            ref_tol=args.ref_tol,
            sum_mode=args.sum_mode,
            max_details=args.max_details,
        )
    except (OSError, MpsParseError, SolutionParseError, ValueError) as exc:
        err = {
            "verdict": "ERROR",
            "pass": False,
            "mps_file": args.mps,
            "sol_file": args.sol,
            "error": str(exc),
        }
        print(json.dumps(err, indent=None if args.compact else 2, allow_nan=False))
        return 2

    print(json.dumps(report, indent=None if args.compact else 2, allow_nan=False))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
