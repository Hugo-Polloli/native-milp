#!/usr/bin/env python3
"""HiGHS baseline runner and shared benchmark utilities for native-milp.

Usage:
    uv run --no-project --with highspy --with numpy python bench/run_highs.py \
        --tier 1,2 --threads 1,8 --time-limit 15 --out bench/results/highs_baseline.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import highspy
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = Path(__file__).resolve().parent
DEFAULT_INSTANCES = BENCH_DIR / "instances.json"
DEFAULT_VERIFIER = BENCH_DIR / "verify.py"
DEFAULT_RESULTS_DIR = BENCH_DIR / "results"

HIGHS_CSV_COLUMNS = [
    "instance",
    "tier",
    "threads",
    "status",
    "obj",
    "dual_bound",
    "gap",
    "wall_time_s",
    "lp_iters",
    "mip_nodes",
    "ref_obj",
    "ref_match",
    "verify_pass",
    "cpu_clean_flag",
    "timestamp",
]

SOLVED_STATUSES = {
    "Optimal",
    "Infeasible",
    "Unbounded",
    "UnboundedOrInfeasible",
    "Unbounded or infeasible",
}


class _FILETIME(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


def _filetime_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def sample_system_cpu_pct(duration_s: float = 0.25) -> float | None:
    """Sample system-wide CPU utilization percent using Win32 GetSystemTimes."""
    if os.name != "nt":
        return None
    try:
        k32 = ctypes.windll.kernel32
        idle1, kern1, user1 = _FILETIME(), _FILETIME(), _FILETIME()
        idle2, kern2, user2 = _FILETIME(), _FILETIME(), _FILETIME()
        if not k32.GetSystemTimes(
            ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)
        ):
            return None
        time.sleep(max(0.05, duration_s))
        if not k32.GetSystemTimes(
            ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)
        ):
            return None
        idle = _filetime_to_int(idle2) - _filetime_to_int(idle1)
        total = (_filetime_to_int(kern2) - _filetime_to_int(kern1)) + (
            _filetime_to_int(user2) - _filetime_to_int(user1)
        )
        if total <= 0:
            return 0.0
        pct = 100.0 * (1.0 - (idle / total))
        return max(0.0, min(100.0, pct))
    except Exception:
        return None


def detect_contending_processes() -> dict[str, list[dict[str, Any]]]:
    """Inspect active Windows processes for lab-native-hsl, cargo/rustc, or benchmarks."""
    findings: dict[str, list[dict[str, Any]]] = {
        "hsl": [],
        "build": [],
        "bench": [],
    }
    if os.name != "nt":
        return findings

    self_pid = os.getpid()
    ps_script = (
        "$all = Get-CimInstance Win32_Process | Select-Object ProcessId,ParentProcessId,Name,CommandLine; "
        "$pmap = @{}; foreach ($p in $all) { $pmap[[int]$p.ProcessId] = [int]$p.ParentProcessId }; "
        f"$anc = @{{ {self_pid} = $true; $PID = $true }}; "
        f"$cur = {self_pid}; "
        "for ($i = 0; $i -lt 16; $i++) { "
        "  if ($pmap.ContainsKey($cur)) { $nxt = $pmap[$cur]; if ($nxt -le 0 -or $anc.ContainsKey($nxt)) { break }; $anc[$nxt] = $true; $cur = $nxt } else { break } "
        "}; "
        "$all | Where-Object { "
        "  -not $anc.ContainsKey([int]$_.ProcessId) -and ("
        "    $_.Name -match 'cargo|rustc|hsl|criterion' -or "
        "    $_.CommandLine -match 'lab-native-hsl|cargo\\s+(bench|test|build)|run_v\\d+.*bench'"
        "  )"
        "} | Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return findings

    if proc.returncode != 0 or not proc.stdout.strip():
        return findings

    try:
        raw = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return findings

    items = raw if isinstance(raw, list) else [raw]
    for item in items:
        if not isinstance(item, dict):
            continue
        pid = int(item.get("ProcessId") or -1)
        name = str(item.get("Name") or "")
        cmdline = str(item.get("CommandLine") or "")
        low_name = name.lower()
        low_cmd = cmdline.lower()
        entry = {
            "pid": pid,
            "name": name,
            "cmdline": cmdline[:220],
        }
        if "lab-native-hsl" in low_cmd or "hsl" in low_name:
            findings["hsl"].append(entry)
        elif low_name in {"cargo.exe", "rustc.exe"} or "cargo " in low_cmd:
            findings["build"].append(entry)
        else:
            findings["bench"].append(entry)
    return findings


def check_cpu_clean(
    max_idle_cpu_pct: float = 15.0,
    sample_duration_s: float = 0.25,
) -> dict[str, Any]:
    """Run pre-flight CPU contention check and return structured state and CSV flag."""
    cpu_pct = sample_system_cpu_pct(sample_duration_s)
    procs = detect_contending_processes()

    reasons: list[str] = []
    if procs["hsl"]:
        reasons.append(f"lab-native-hsl({len(procs['hsl'])})")
    if procs["build"]:
        reasons.append(f"cargo-rustc({len(procs['build'])})")
    if procs["bench"]:
        reasons.append(f"other-bench({len(procs['bench'])})")
    if cpu_pct is not None and cpu_pct > max_idle_cpu_pct:
        reasons.append(f"cpu={cpu_pct:.1f}%")

    is_clean = len(reasons) == 0
    if is_clean:
        flag = "clean"
    else:
        flag = "contended:" + ";".join(reasons)

    return {
        "is_clean": is_clean,
        "flag": flag,
        "cpu_pct": cpu_pct,
        "reasons": reasons,
        "processes": procs,
    }


def normalize_tier_token(value: Any) -> str:
    """Normalize tier identifiers like 1, 'tier1', 'Tier 1', 'synthetic' for filtering."""
    s = str(value).strip().lower().replace("_", "").replace("-", "").replace(" ", "")
    if s in {"1", "tier1", "t1"}:
        return "tier1"
    if s in {"2", "tier2", "t2"}:
        return "tier2"
    if s in {"3", "tier3", "t3"}:
        return "tier3"
    if s in {"0", "tier0", "t0", "synth", "synthetic"}:
        return "synthetic"
    return s


def resolve_instance_path(raw_path: str, instances_json_path: Path) -> Path:
    """Resolve an instance file path relative to repo root or instances.json parent."""
    p = Path(raw_path)
    if p.is_absolute():
        return p
    cand_repo = REPO_ROOT / p
    if cand_repo.exists():
        return cand_repo
    cand_local = instances_json_path.resolve().parent / p
    if cand_local.exists():
        return cand_local
    return cand_repo


def load_instances(
    instances_path: Path,
    tiers: list[str] | None = None,
    names: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load and filter instances from bench/instances.json."""
    with instances_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        raw_list = data
    elif isinstance(data, dict) and isinstance(data.get("instances"), list):
        raw_list = data["instances"]
    else:
        raise ValueError(
            f"Unsupported instances.json format in {instances_path}: expected list or dict with 'instances'."
        )

    tier_filter: set[str] | None = None
    if tiers:
        norm_tiers = {normalize_tier_token(t) for t in tiers if t.strip()}
        if "all" not in norm_tiers and norm_tiers:
            tier_filter = norm_tiers

    name_filter: set[str] | None = None
    if names:
        name_filter = {n.strip().lower() for n in names if n.strip()}

    selected: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        raw_file = item.get("path") or item.get("file") or ""
        path = resolve_instance_path(str(raw_file), instances_path)
        name = str(item.get("name") or path.stem.replace(".mps", ""))
        tier_raw = item.get("tier", "unknown")
        tier_norm = normalize_tier_token(tier_raw)

        if tier_filter is not None and tier_norm not in tier_filter:
            continue
        if name_filter is not None and name.lower() not in name_filter:
            continue

        ref_obj_raw = item.get("ref_obj")
        ref_obj: float | None = None
        if ref_obj_raw is not None and ref_obj_raw != "":
            try:
                val = float(ref_obj_raw)
                if math.isfinite(val):
                    ref_obj = val
            except (TypeError, ValueError):
                ref_obj = None

        selected.append(
            {
                "name": name,
                "path": path,
                "tier": str(tier_raw),
                "tier_norm": tier_norm,
                "rows": item.get("rows"),
                "cols": item.get("cols"),
                "nnz": item.get("nnz"),
                "ref_status": item.get("ref_status"),
                "ref_obj": ref_obj,
                "sense": item.get("sense"),
            }
        )
        if limit is not None and len(selected) >= limit:
            break

    return selected


def shifted_geomean(times: list[float], shift: float) -> float:
    """Compute MIPLIB standard shifted geometric mean: exp(mean(ln(t + s))) - s."""
    if not times:
        return 0.0
    arr = np.asarray(times, dtype=np.float64)
    arr = np.maximum(arr, 0.0)
    return float(math.exp(float(np.mean(np.log(arr + shift)))) - shift)


def normalize_status(raw_status: str) -> str:
    """Normalize solver status strings to compact canonical tokens."""
    s = str(raw_status).strip()
    low = s.lower().replace("_", " ").replace("-", " ")
    if low in {"optimal", "opt"}:
        return "Optimal"
    if low in {"infeasible", "infeas"}:
        return "Infeasible"
    if low in {"unbounded", "unbdd"}:
        return "Unbounded"
    if low in {"unbounded or infeasible", "unboundedorinfeasible", "infeasible or unbounded"}:
        return "UnboundedOrInfeasible"
    if low in {"time limit", "time limit reached", "timelimit", "timelimitreached", "timeout"}:
        return "TimeLimit"
    if low in {"iteration limit", "iteration limit reached", "iterationlimit"}:
        return "IterationLimit"
    if low in {"solution limit", "solution limit reached", "solutionlimit"}:
        return "SolutionLimit"
    if low in {"memory limit", "memory limit reached", "memorylimit"}:
        return "MemoryLimit"
    if low in {"load error", "loaderror", "model error", "modelerror"}:
        return "LoadError"
    return s.replace(" ", "")


_HIGHS_STATUS_MAP = {
    highspy.HighsModelStatus.kOptimal: "Optimal",
    highspy.HighsModelStatus.kInfeasible: "Infeasible",
    highspy.HighsModelStatus.kUnbounded: "Unbounded",
    highspy.HighsModelStatus.kUnboundedOrInfeasible: "UnboundedOrInfeasible",
    highspy.HighsModelStatus.kTimeLimit: "TimeLimit",
    highspy.HighsModelStatus.kIterationLimit: "IterationLimit",
    highspy.HighsModelStatus.kSolutionLimit: "SolutionLimit",
    highspy.HighsModelStatus.kMemoryLimit: "MemoryLimit",
    highspy.HighsModelStatus.kLoadError: "LoadError",
    highspy.HighsModelStatus.kModelError: "ModelError",
    highspy.HighsModelStatus.kPresolveError: "PresolveError",
    highspy.HighsModelStatus.kSolveError: "SolveError",
    highspy.HighsModelStatus.kPostsolveError: "PostsolveError",
}


def normalize_ref_status(ref_status: Any) -> str:
    """Normalize reference status strings from instances.json."""
    if ref_status is None:
        return ""
    low = str(ref_status).strip().lower()
    if low in {"opt", "optimal", "solved"}:
        return "optimal"
    if low in {"infeas", "infeasible"}:
        return "infeasible"
    if low in {"unbdd", "unbounded"}:
        return "unbounded"
    if low in {"best", "feasible", "open", "easy", "hard"}:
        return "best"
    return low


def evaluate_ref_match(
    status: str,
    obj: float | None,
    ref_status: Any,
    ref_obj: float | None,
    sense: str = "min",
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-5,
) -> str:
    """Compare solver status and objective against reference metadata."""
    ref_st = normalize_ref_status(ref_status)
    st = normalize_status(status)

    if not ref_st and ref_obj is None:
        return "N/A"

    if ref_st == "infeasible":
        if st in {"Infeasible", "UnboundedOrInfeasible"}:
            return "PASS"
        if st == "TimeLimit":
            return "TIMEOUT"
        return "FAIL"

    if ref_st == "unbounded":
        if st in {"Unbounded", "UnboundedOrInfeasible"}:
            return "PASS"
        if st == "TimeLimit":
            return "TIMEOUT"
        return "FAIL"

    if ref_obj is not None:
        tol = max(abs_tol, max(rel_tol, 1e-5) * max(1.0, abs(ref_obj)))
        if st == "Optimal":
            if obj is None or not math.isfinite(obj):
                return "FAIL"
            if ref_st in {"", "optimal"}:
                return "PASS" if abs(obj - ref_obj) <= tol else "FAIL"
            # For 'best' (known feasible incumbent, not proven optimal), optimal must be <= ref_obj + tol (min).
            if sense == "max":
                return "PASS" if obj >= ref_obj - tol else "FAIL"
            return "PASS" if obj <= ref_obj + tol else "FAIL"
        if st in {"Infeasible", "Unbounded"} and ref_st in {"optimal", "best"}:
            return "FAIL"
        if st == "TimeLimit":
            # Guard against illegal better-than-optimal solutions on proven-optimal references.
            if ref_st in {"", "optimal"} and obj is not None and math.isfinite(obj):
                if sense == "max" and obj > ref_obj + tol:
                    return "CHEAT_FAIL"
                if sense != "max" and obj < ref_obj - tol:
                    return "CHEAT_FAIL"
            return "TIMEOUT"
        return "FAIL"

    if st == "TimeLimit":
        return "TIMEOUT"
    return "N/A"


def _prepare_mps_for_highs(mps_path: Path, tmp_dir: Path) -> Path:
    """Decompress .mps.gz to a temporary .mps file because Windows highspy lacks gzip read."""
    if mps_path.suffix.lower() != ".gz":
        return mps_path
    stem = mps_path.name[:-3]
    if not stem.lower().endswith(".mps"):
        stem = stem + ".mps"
    out_path = tmp_dir / stem
    with gzip.open(mps_path, "rb") as fin, out_path.open("wb") as fout:
        shutil.copyfileobj(fin, fout, length=1 << 20)
    return out_path


_LAST_HIGHS_THREADS: int | None = None


def _ensure_highs_scheduler(threads: int) -> None:
    """Reset HiGHS global scheduler whenever thread count changes."""
    global _LAST_HIGHS_THREADS
    current = None
    try:
        current = int(highspy.Highs.getThreadSchedulerNumThreads())
    except Exception:
        current = _LAST_HIGHS_THREADS
    if current != threads or _LAST_HIGHS_THREADS != threads:
        try:
            highspy.Highs.resetGlobalScheduler(True)
        except Exception:
            try:
                highspy.Highs.resetThreadScheduler(True)
            except Exception:
                pass
        _LAST_HIGHS_THREADS = threads


def solve_with_highs(
    mps_path: Path,
    threads: int = 1,
    time_limit: float = 15.0,
    mip_rel_gap: float = 1e-4,
    mip_abs_gap: float = 1e-6,
    random_seed: int = 0,
    extract_solution: bool = True,
) -> dict[str, Any]:
    """Solve one .mps or .mps.gz instance with HiGHS and return structured results."""
    _ensure_highs_scheduler(threads)
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="highs_mps_")
    try:
        load_path = _prepare_mps_for_highs(mps_path, Path(tmp_dir_obj.name))

        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", int(threads))
        h.setOptionValue("parallel", "off" if int(threads) <= 1 else "on")
        h.setOptionValue("time_limit", float(time_limit))
        h.setOptionValue("mip_rel_gap", float(mip_rel_gap))
        h.setOptionValue("mip_abs_gap", float(mip_abs_gap))
        h.setOptionValue("random_seed", int(random_seed))

        read_st = h.readModel(str(load_path))
        if read_st != highspy.HighsStatus.kOk:
            return {
                "status": "LoadError",
                "obj": None,
                "dual_bound": None,
                "gap": None,
                "wall_time_s": 0.0,
                "highs_time_s": 0.0,
                "lp_iters": 0,
                "mip_nodes": 0,
                "sense": "min",
                "has_primal": False,
                "solution": None,
            }

        lp = h.getLp()
        has_int = any(v != highspy.HighsVarType.kContinuous for v in lp.integrality_)
        sense = "max" if lp.sense_ == highspy.ObjSense.kMaximize else "min"

        t0 = time.perf_counter()
        h.run()
        wall_time_s = time.perf_counter() - t0
        highs_time_s = float(h.getRunTime())

        model_status = h.getModelStatus()
        status_str = _HIGHS_STATUS_MAP.get(
            model_status,
            normalize_status(h.modelStatusToString(model_status)),
        )
        info = h.getInfo()
        sol = h.getSolution()

        primal_valid = bool(sol.value_valid) and (
            int(info.primal_solution_status) == int(highspy.SolutionStatus.kSolutionStatusFeasible)
            or status_str == "Optimal"
        )
        # Do not attach primal solution for Infeasible or Unbounded results.
        if status_str in {"Infeasible", "Unbounded", "UnboundedOrInfeasible", "LoadError"}:
            primal_valid = False

        obj: float | None = None
        if primal_valid and math.isfinite(float(info.objective_function_value)):
            obj = float(info.objective_function_value)

        dual_bound: float | None = None
        gap: float | None = None
        if has_int:
            db = float(info.mip_dual_bound)
            if math.isfinite(db) and status_str not in {"Infeasible", "Unbounded", "UnboundedOrInfeasible"}:
                dual_bound = db
            g = float(info.mip_gap)
            if math.isfinite(g):
                gap = g
            elif status_str == "Optimal":
                gap = 0.0
        else:
            if status_str == "Optimal" and obj is not None:
                dual_bound = obj
                gap = 0.0

        simplex_iters = max(0, int(info.simplex_iteration_count))
        ipm_iters = max(0, int(info.ipm_iteration_count))
        lp_iters = simplex_iters + ipm_iters
        mip_nodes = max(0, int(info.mip_node_count)) if has_int else 0

        sol_dict: dict[str, Any] | None = None
        if extract_solution and primal_valid:
            col_names = list(lp.col_names_)
            col_vals = list(sol.col_value)
            values = {
                str(name): float(val)
                for name, val in zip(col_names, col_vals)
                if float(val) != 0.0
            }
            ver_status = "optimal" if status_str == "Optimal" else "feasible"
            sol_dict = {
                "status": ver_status,
                "obj": obj,
                "dual_bound": dual_bound,
                "values": values,
            }

        return {
            "status": status_str,
            "obj": obj,
            "dual_bound": dual_bound,
            "gap": gap,
            "wall_time_s": wall_time_s,
            "highs_time_s": highs_time_s,
            "lp_iters": lp_iters,
            "mip_nodes": mip_nodes,
            "sense": sense,
            "has_primal": primal_valid,
            "solution": sol_dict,
        }
    finally:
        tmp_dir_obj.cleanup()


def run_external_verifier(
    verifier_path: Path,
    mps_path: Path,
    sol_dict: dict[str, Any],
    ref_obj: float | None = None,
    ref_status: Any = None,
    tol: float | None = None,
    ref_tol: float | None = None,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    """Run bench/verify.py on a JSON solution dict and parse its JSON verdict."""
    if not verifier_path.exists():
        return {"status": "SKIP", "reason": "verifier_missing"}

    with tempfile.TemporaryDirectory(prefix="nm_verify_") as td:
        sol_path = Path(td) / "solution.json"
        with sol_path.open("w", encoding="utf-8") as f:
            json.dump(sol_dict, f)

        cmd = [sys.executable, str(verifier_path), str(mps_path), str(sol_path), "--compact"]
        if ref_obj is not None and math.isfinite(ref_obj):
            cmd.extend(["--ref-obj", repr(ref_obj)])
        ref_st = normalize_ref_status(ref_status)
        if ref_st in {"optimal", "infeasible", "unbounded", "feasible"}:
            cmd.extend(["--ref-status", ref_st])
        if tol is not None:
            cmd.extend(["--tol", repr(tol)])
        if ref_tol is not None:
            cmd.extend(["--ref-tol", repr(ref_tol)])

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"status": "FAIL", "reason": "verifier_timeout"}
        except Exception as exc:
            return {"status": "FAIL", "reason": f"verifier_exec_error:{exc}"}

        parsed: dict[str, Any] = {}
        stdout = proc.stdout.strip()
        if stdout:
            # Find last JSON object in stdout in case of warning lines.
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                idx = stdout.find("{")
                if idx >= 0:
                    try:
                        parsed = json.loads(stdout[idx:])
                    except json.JSONDecodeError:
                        parsed = {}

        verdict_raw = str(
            parsed.get("verdict")
            or parsed.get("status")
            or ("PASS" if proc.returncode == 0 else "FAIL")
        ).upper()
        passed = (proc.returncode == 0) and (verdict_raw == "PASS")
        return {
            "status": "PASS" if passed else "FAIL",
            "returncode": proc.returncode,
            "max_bound_viol": parsed.get("max_bound_viol"),
            "max_int_viol": parsed.get("max_int_viol"),
            "max_row_viol": parsed.get("max_row_viol"),
            "obj_diff": parsed.get("obj_diff"),
            "recomputed_obj": parsed.get("recomputed_obj"),
            "details": parsed.get("details") or proc.stderr.strip()[:200],
            "raw": parsed,
        }


def fmt_float(val: float | None, precision: int = 12) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{precision}g}"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_threads_arg(raw: str) -> list[int]:
    out: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        t = int(tok)
        if t < 1:
            raise ValueError(f"Thread count must be >= 1, got {t}")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("No valid thread counts specified.")
    return out


def compute_summary_metrics(
    rows: list[dict[str, Any]],
    time_limit: float,
) -> dict[str, Any]:
    """Compute solved counts and MIPLIB shifted geometric means (shift=1.0s and 10.0s)."""
    n = len(rows)
    if n == 0:
        return {
            "total": 0,
            "solved": 0,
            "optimal": 0,
            "timeouts": 0,
            "ref_pass": 0,
            "ref_fail": 0,
            "verify_pass": 0,
            "verify_fail": 0,
            "sgm_1s": 0.0,
            "sgm_10s": 0.0,
            "total_time_s": 0.0,
        }

    solved = 0
    optimal = 0
    timeouts = 0
    ref_pass = 0
    ref_fail = 0
    verify_pass = 0
    verify_fail = 0
    sgm_times: list[float] = []
    total_time = 0.0

    for r in rows:
        st = r["status"]
        wt = float(r["wall_time_s"])
        total_time += wt
        if st in SOLVED_STATUSES:
            solved += 1
            if st == "Optimal":
                optimal += 1
            sgm_times.append(min(max(wt, 0.0), time_limit))
        else:
            if st == "TimeLimit":
                timeouts += 1
            sgm_times.append(time_limit)

        rm = r.get("ref_match", "")
        if rm == "PASS":
            ref_pass += 1
        elif "FAIL" in str(rm):
            ref_fail += 1

        vp = r.get("verify_pass", "")
        if vp == "PASS":
            verify_pass += 1
        elif vp == "FAIL":
            verify_fail += 1

    return {
        "total": n,
        "solved": solved,
        "optimal": optimal,
        "timeouts": timeouts,
        "ref_pass": ref_pass,
        "ref_fail": ref_fail,
        "verify_pass": verify_pass,
        "verify_fail": verify_fail,
        "sgm_1s": shifted_geomean(sgm_times, 1.0),
        "sgm_10s": shifted_geomean(sgm_times, 10.0),
        "total_time_s": total_time,
    }


def print_highs_summary(rows: list[dict[str, Any]], time_limit: float) -> None:
    """Print clean summary tables grouped by (tier, threads) and by threads."""
    print("\n=== HiGHS Baseline Summary ===")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    by_threads: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        key = (str(r["tier"]), int(r["threads"]))
        groups.setdefault(key, []).append(r)
        by_threads.setdefault(int(r["threads"]), []).append(r)

    header = (
        f"{'Tier':<12} {'Thr':>3} {'Solved':>9} {'Opt':>5} {'TO':>4} "
        f"{'SGM(1s)':>9} {'SGM(10s)':>9} {'RefOK':>8} {'VerOK':>8} {'Wall(s)':>9}"
    )
    print(header)
    print("-" * len(header))
    for (tier, thr) in sorted(groups.keys(), key=lambda x: (normalize_tier_token(x[0]), x[1])):
        m = compute_summary_metrics(groups[(tier, thr)], time_limit)
        ref_str = f"{m['ref_pass']}/{m['ref_pass'] + m['ref_fail']}"
        ver_str = f"{m['verify_pass']}/{m['verify_pass'] + m['verify_fail']}"
        print(
            f"{tier:<12} {thr:>3} {m['solved']:>4}/{m['total']:<4} {m['optimal']:>5} "
            f"{m['timeouts']:>4} {m['sgm_1s']:>9.4f} {m['sgm_10s']:>9.4f} "
            f"{ref_str:>8} {ver_str:>8} {m['total_time_s']:>9.2f}"
        )

    if len(groups) > len(by_threads):
        print("-" * len(header))
        for thr in sorted(by_threads.keys()):
            m = compute_summary_metrics(by_threads[thr], time_limit)
            ref_str = f"{m['ref_pass']}/{m['ref_pass'] + m['ref_fail']}"
            ver_str = f"{m['verify_pass']}/{m['verify_pass'] + m['verify_fail']}"
            print(
                f"{'ALL':<12} {thr:>3} {m['solved']:>4}/{m['total']:<4} {m['optimal']:>5} "
                f"{m['timeouts']:>4} {m['sgm_1s']:>9.4f} {m['sgm_10s']:>9.4f} "
                f"{ref_str:>8} {ver_str:>8} {m['total_time_s']:>9.2f}"
            )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run HiGHS baseline via highspy on bench/instances.json with incremental CSV flush."
    )
    p.add_argument(
        "--instances",
        type=Path,
        default=DEFAULT_INSTANCES,
        help="Path to bench/instances.json (default: bench/instances.json).",
    )
    p.add_argument(
        "--tier",
        type=str,
        default="all",
        help="Comma-separated tiers to run (e.g. '1', '1,2', 'tier1,tier2', 'synthetic', 'all').",
    )
    p.add_argument(
        "--names",
        type=str,
        default="",
        help="Optional comma-separated instance names to filter.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of instances to run.",
    )
    p.add_argument(
        "--threads",
        type=str,
        default="1",
        help="Thread count(s), e.g. '1', '8', or '1,8'.",
    )
    p.add_argument(
        "--time-limit",
        type=float,
        default=15.0,
        help="Per-instance time limit in seconds (default: 15.0).",
    )
    p.add_argument(
        "--mip-rel-gap",
        type=float,
        default=1e-4,
        help="HiGHS mip_rel_gap tolerance (default: 1e-4).",
    )
    p.add_argument(
        "--mip-abs-gap",
        type=float,
        default=1e-6,
        help="HiGHS mip_abs_gap tolerance (default: 1e-6).",
    )
    p.add_argument(
        "--random-seed",
        type=int,
        default=0,
        help="HiGHS random_seed (default: 0).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RESULTS_DIR / "highs_baseline.csv",
        help="Output CSV path (flushed + fsynced after every row).",
    )
    p.add_argument(
        "--append",
        action="store_true",
        help="Append to existing CSV instead of overwriting.",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Cross-check feasible HiGHS solutions through bench/verify.py.",
    )
    p.add_argument(
        "--verifier",
        type=Path,
        default=DEFAULT_VERIFIER,
        help="Path to external verifier script (default: bench/verify.py).",
    )
    p.add_argument(
        "--save-sols",
        type=Path,
        default=None,
        help="Optional directory to save HiGHS JSON solutions.",
    )
    p.add_argument(
        "--require-quiet",
        action="store_true",
        help="Abort if lab-native-hsl / cargo / heavy CPU contention is detected.",
    )
    p.add_argument(
        "--max-idle-cpu",
        type=float,
        default=15.0,
        help="CPU percent threshold for clean flag (default: 15.0).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    thread_list = parse_threads_arg(args.threads)
    tier_list = [t for t in args.tier.split(",") if t.strip()]
    name_list = [n for n in args.names.split(",") if n.strip()]

    instances_path = args.instances
    if not instances_path.is_absolute():
        instances_path = REPO_ROOT / instances_path
    if not instances_path.exists():
        print(f"ERROR: instances file not found: {instances_path}", file=sys.stderr)
        return 2

    instances = load_instances(
        instances_path,
        tiers=tier_list,
        names=name_list or None,
        limit=args.limit,
    )
    if not instances:
        print("ERROR: no instances matched the requested filters.", file=sys.stderr)
        return 2

    cpu_state = check_cpu_clean(max_idle_cpu_pct=args.max_idle_cpu)
    print(
        f"[preflight] HiGHS {highspy.Highs().version()} | instances={len(instances)} "
        f"| threads={thread_list} | time_limit={args.time_limit}s "
        f"| cpu_state={cpu_state['flag']}"
    )
    if not cpu_state["is_clean"]:
        for cat in ("hsl", "build", "bench"):
            for pinfo in cpu_state["processes"][cat]:
                print(
                    f"[preflight] contending[{cat}] pid={pinfo['pid']} "
                    f"{pinfo['name']}: {pinfo['cmdline']}"
                )
        if args.require_quiet:
            print(
                "ERROR: --require-quiet set and CPU is contended. Aborting.",
                file=sys.stderr,
            )
            return 3

    out_path = args.out
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.save_sols is not None:
        save_sols_dir = args.save_sols if args.save_sols.is_absolute() else REPO_ROOT / args.save_sols
        save_sols_dir.mkdir(parents=True, exist_ok=True)
    else:
        save_sols_dir = None

    verifier_path = args.verifier if args.verifier.is_absolute() else REPO_ROOT / args.verifier
    do_verify = bool(args.verify)
    if do_verify and not verifier_path.exists():
        print(
            f"[warn] --verify requested but verifier not found at {verifier_path}; marking SKIP.",
            file=sys.stderr,
        )

    write_header = not (args.append and out_path.exists() and out_path.stat().st_size > 0)
    mode = "a" if args.append else "w"

    all_rows: list[dict[str, Any]] = []
    last_cpu_check_t = time.monotonic()

    with out_path.open(mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=HIGHS_CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            csv_file.flush()
            os.fsync(csv_file.fileno())

        for threads in thread_list:
            for idx, inst in enumerate(instances, start=1):
                # Refresh CPU contention state every 15 seconds so long sweeps reflect changes.
                now_mono = time.monotonic()
                if now_mono - last_cpu_check_t >= 15.0:
                    cpu_state = check_cpu_clean(
                        max_idle_cpu_pct=args.max_idle_cpu, sample_duration_s=0.15
                    )
                    last_cpu_check_t = time.monotonic()

                mps_path: Path = inst["path"]
                if not mps_path.exists():
                    print(
                        f"[{idx}/{len(instances)}][T={threads}] {inst['name']}: MISSING {mps_path}",
                        file=sys.stderr,
                    )
                    row = {
                        "instance": inst["name"],
                        "tier": inst["tier"],
                        "threads": threads,
                        "status": "MissingFile",
                        "obj": "",
                        "dual_bound": "",
                        "gap": "",
                        "wall_time_s": "0.000000",
                        "lp_iters": 0,
                        "mip_nodes": 0,
                        "ref_obj": fmt_float(inst["ref_obj"]),
                        "ref_match": "FAIL",
                        "verify_pass": "N/A",
                        "cpu_clean_flag": cpu_state["flag"],
                        "timestamp": utc_now_iso(),
                    }
                    writer.writerow(row)
                    csv_file.flush()
                    os.fsync(csv_file.fileno())
                    all_rows.append(row)
                    continue

                res = solve_with_highs(
                    mps_path=mps_path,
                    threads=threads,
                    time_limit=args.time_limit,
                    mip_rel_gap=args.mip_rel_gap,
                    mip_abs_gap=args.mip_abs_gap,
                    random_seed=args.random_seed,
                    extract_solution=bool(do_verify or save_sols_dir is not None),
                )

                if save_sols_dir is not None and res["solution"] is not None:
                    sol_file = save_sols_dir / f"{inst['name']}_T{threads}.sol.json"
                    with sol_file.open("w", encoding="utf-8") as sf:
                        json.dump(res["solution"], sf)

                ref_match = evaluate_ref_match(
                    status=res["status"],
                    obj=res["obj"],
                    ref_status=inst["ref_status"],
                    ref_obj=inst["ref_obj"],
                    sense=res["sense"],
                    rel_tol=args.mip_rel_gap,
                )

                verify_pass = "SKIP"
                if do_verify:
                    if res["solution"] is not None:
                        ver_ref_tol = max(1e-6, args.mip_rel_gap * 1.1)
                        ver = run_external_verifier(
                            verifier_path=verifier_path,
                            mps_path=mps_path,
                            sol_dict=res["solution"],
                            ref_obj=inst["ref_obj"] if res["status"] in {"Optimal", "TimeLimit"} else None,
                            ref_status=inst["ref_status"] if res["status"] in {"Optimal", "TimeLimit"} else None,
                            ref_tol=ver_ref_tol,
                        )
                        verify_pass = ver["status"]
                    else:
                        verify_pass = "N/A"

                row = {
                    "instance": inst["name"],
                    "tier": inst["tier"],
                    "threads": threads,
                    "status": res["status"],
                    "obj": fmt_float(res["obj"]),
                    "dual_bound": fmt_float(res["dual_bound"]),
                    "gap": fmt_float(res["gap"], precision=6),
                    "wall_time_s": f"{res['wall_time_s']:.6f}",
                    "lp_iters": res["lp_iters"],
                    "mip_nodes": res["mip_nodes"],
                    "ref_obj": fmt_float(inst["ref_obj"]),
                    "ref_match": ref_match,
                    "verify_pass": verify_pass,
                    "cpu_clean_flag": cpu_state["flag"],
                    "timestamp": utc_now_iso(),
                }
                writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
                all_rows.append(row)

                print(
                    f"[{idx:>2}/{len(instances)}][T={threads}] {inst['name']:<26} "
                    f"{res['status']:<12} t={res['wall_time_s']:7.3f}s "
                    f"obj={row['obj'] or '-':<14} nodes={res['mip_nodes']:<7} "
                    f"ref={ref_match:<7} ver={verify_pass}"
                )

    print_highs_summary(all_rows, args.time_limit)
    print(f"\nCSV written (incremental flush + fsync): {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
