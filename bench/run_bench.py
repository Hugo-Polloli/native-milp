#!/usr/bin/env python3
"""Head-to-head benchmark harness comparing native-milp CLI against HiGHS.

Runs both solvers on identical instances, thread counts, and time limits,
pipes every feasible native-milp (and optionally HiGHS) solution through the
external float64 verifier (bench/verify.py), flushes incrementally to CSV,
and prints a quantitative comparison table.

Usage:
    uv run --no-project --with highspy --with numpy python bench/run_bench.py \
        --tier 1,2 --threads 1,8 --time-limit 15 \
        --native-bin target/release/native-milp.exe \
        --out bench/results/head_to_head.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import run_highs as rh

REPO_ROOT = rh.REPO_ROOT

BENCH_CSV_COLUMNS = [
    "instance",
    "tier",
    "threads",
    "time_limit_s",
    "ref_status",
    "ref_obj",
    "highs_status",
    "highs_obj",
    "highs_dual_bound",
    "highs_gap",
    "highs_wall_time_s",
    "highs_lp_iters",
    "highs_mip_nodes",
    "highs_ref_match",
    "highs_verify_pass",
    "native_status",
    "native_obj",
    "native_dual_bound",
    "native_gap",
    "native_wall_time_s",
    "native_solve_time_s",
    "native_lp_iters",
    "native_mip_nodes",
    "native_ref_match",
    "native_verify_pass",
    "native_max_bound_viol",
    "native_max_int_viol",
    "native_max_row_viol",
    "native_obj_diff",
    "speedup_vs_highs",
    "cpu_clean_flag",
    "timestamp",
]


def discover_native_binary(explicit: Path | None) -> Path | None:
    """Locate the native-milp CLI binary if not explicitly provided."""
    if explicit is not None:
        p = explicit if explicit.is_absolute() else REPO_ROOT / explicit
        return p if p.exists() else None
    candidates = [
        REPO_ROOT / "target" / "release" / "native-milp.exe",
        REPO_ROOT / "target" / "release" / "nm-cli.exe",
        REPO_ROOT / "target" / "release" / "native-milp",
        REPO_ROOT / "target" / "release" / "nm-cli",
        REPO_ROOT / "target" / "debug" / "native-milp.exe",
        REPO_ROOT / "target" / "debug" / "nm-cli.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _parse_json_from_text(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from solver stdout (whole text or last JSON line/block)."""
    s = text.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed(s.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    idx = s.rfind("{")
    if idx >= 0:
        try:
            obj = json.loads(s[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def solve_with_native(
    native_bin: Path,
    mps_path: Path,
    threads: int,
    time_limit: float,
    extra_args: list[str] | None = None,
    hard_timeout_grace_s: float = 15.0,
) -> dict[str, Any]:
    """Run native-milp CLI binary on one instance and capture JSON summary + solution."""
    with tempfile.TemporaryDirectory(prefix="nm_sol_") as td:
        sol_path = Path(td) / "native_solution.json"
        cmd = [
            str(native_bin),
            str(mps_path),
            "--threads",
            str(int(threads)),
            "--time-limit",
            str(float(time_limit)),
            "--sol-out",
            str(sol_path),
            "--json",
        ]
        if extra_args:
            cmd.extend(extra_args)

        t0 = time.perf_counter()
        timed_out_hard = False
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=max(1.0, float(time_limit) + float(hard_timeout_grace_s)),
            )
            rc = proc.returncode
            stdout = proc.stdout
            stderr = proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out_hard = True
            rc = -1
            stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
            stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        wall_time_s = time.perf_counter() - t0

        sol_json: dict[str, Any] | None = None
        if sol_path.exists() and sol_path.stat().st_size > 0:
            try:
                with sol_path.open("r", encoding="utf-8") as sf:
                    loaded = json.load(sf)
                    if isinstance(loaded, dict):
                        sol_json = loaded
            except Exception:
                sol_json = None

        stdout_json = _parse_json_from_text(stdout)
        meta = stdout_json or sol_json or {}

        if timed_out_hard:
            status = "HardTimeout"
        elif rc != 0 and not meta:
            status = f"Crash({rc})"
        else:
            raw_st = meta.get("status") or (sol_json.get("status") if sol_json else "Unknown")
            status = rh.normalize_status(str(raw_st))

        def _opt_float(key: str) -> float | None:
            val = meta.get(key)
            if val is None and sol_json is not None:
                val = sol_json.get(key)
            if val is None or val == "":
                return None
            try:
                fv = float(val)
                return fv if math.isfinite(fv) else None
            except (TypeError, ValueError):
                return None

        def _opt_int(key: str) -> int:
            val = meta.get(key)
            if val is None and sol_json is not None:
                val = sol_json.get(key)
            try:
                return max(0, int(val))
            except (TypeError, ValueError):
                return 0

        obj = _opt_float("obj")
        dual_bound = _opt_float("dual_bound")
        gap = _opt_float("gap")
        solve_time_s = _opt_float("solve_time_s")
        if solve_time_s is None:
            solve_time_s = wall_time_s
        lp_iters = _opt_int("lp_iters")
        mip_nodes = _opt_int("nodes") if "nodes" in meta else _opt_int("mip_nodes")

        # Build verifier-compatible solution payload if values exist.
        solution_payload: dict[str, Any] | None = None
        if sol_json is not None and isinstance(sol_json.get("values"), dict):
            solution_payload = sol_json
        elif stdout_json is not None and isinstance(stdout_json.get("values"), dict):
            solution_payload = stdout_json

        has_primal = solution_payload is not None and status not in {
            "Infeasible",
            "Unbounded",
            "UnboundedOrInfeasible",
            "HardTimeout",
        }
        if not has_primal:
            solution_payload = None

        return {
            "status": status,
            "obj": obj,
            "dual_bound": dual_bound,
            "gap": gap,
            "wall_time_s": wall_time_s,
            "solve_time_s": solve_time_s,
            "lp_iters": lp_iters,
            "mip_nodes": mip_nodes,
            "has_primal": has_primal,
            "solution": solution_payload,
            "returncode": rc,
            "stderr": stderr.strip()[:240],
        }


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _compute_solver_stats(
    rows: list[dict[str, Any]],
    prefix: str,
    time_limit: float,
) -> dict[str, Any]:
    n = len(rows)
    solved = 0
    optimal = 0
    ver_pass = 0
    ver_fail = 0
    ref_pass = 0
    ref_fail = 0
    times: list[float] = []
    max_b = 0.0
    max_i = 0.0
    max_r = 0.0
    max_o = 0.0

    for r in rows:
        st = r.get(f"{prefix}_status", "")
        wt = _safe_float(r.get(f"{prefix}_wall_time_s"))
        if st in rh.SOLVED_STATUSES and wt is not None:
            solved += 1
            if st == "Optimal":
                optimal += 1
            times.append(min(max(wt, 0.0), time_limit))
        else:
            times.append(time_limit)

        vp = r.get(f"{prefix}_verify_pass", "")
        if vp == "PASS":
            ver_pass += 1
        elif vp == "FAIL":
            ver_fail += 1

        rm = r.get(f"{prefix}_ref_match", "")
        if rm == "PASS":
            ref_pass += 1
        elif "FAIL" in str(rm):
            ref_fail += 1

        if prefix == "native":
            for key, cur in (
                ("native_max_bound_viol", "b"),
                ("native_max_int_viol", "i"),
                ("native_max_row_viol", "r"),
                ("native_obj_diff", "o"),
            ):
                fv = _safe_float(r.get(key))
                if fv is not None:
                    if cur == "b":
                        max_b = max(max_b, fv)
                    elif cur == "i":
                        max_i = max(max_i, fv)
                    elif cur == "r":
                        max_r = max(max_r, fv)
                    elif cur == "o":
                        max_o = max(max_o, fv)

    return {
        "total": n,
        "solved": solved,
        "optimal": optimal,
        "sgm_1s": rh.shifted_geomean(times, 1.0),
        "sgm_10s": rh.shifted_geomean(times, 10.0),
        "ver_pass": ver_pass,
        "ver_fail": ver_fail,
        "ref_pass": ref_pass,
        "ref_fail": ref_fail,
        "max_bound_viol": max_b,
        "max_int_viol": max_i,
        "max_row_viol": max_r,
        "max_obj_diff": max_o,
    }


def print_comparison_table(
    rows: list[dict[str, Any]],
    time_limit: float,
    run_highs_flag: bool,
    run_native_flag: bool,
) -> None:
    """Print per-instance and aggregate head-to-head comparison tables."""
    print("\n=== Per-Instance Head-to-Head Comparison ===")
    hdr = (
        f"{'Instance':<24} {'Tier':<8} {'T':>2} "
        f"{'HiGHS_St':<10} {'HiGHS_s':>8} "
        f"{'Nat_St':<10} {'Nat_s':>8} {'Spdup':>7} "
        f"{'Ver':<5} {'MaxViol':>9}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        viols = [
            v
            for v in (
                _safe_float(r.get("native_max_bound_viol")),
                _safe_float(r.get("native_max_int_viol")),
                _safe_float(r.get("native_max_row_viol")),
            )
            if v is not None
        ]
        max_v_str = f"{max(viols):.1e}" if viols else "-"
        sp = r.get("speedup_vs_highs") or "-"
        hs = r.get("highs_wall_time_s")
        hs_str = f"{float(hs):.3f}" if hs else "-"
        ns = r.get("native_wall_time_s")
        ns_str = f"{float(ns):.3f}" if ns else "-"
        print(
            f"{r['instance']:<24} {r['tier']:<8} {r['threads']:>2} "
            f"{(r.get('highs_status') or '-'):<10} {hs_str:>8} "
            f"{(r.get('native_status') or '-'):<10} {ns_str:>8} {sp:>7} "
            f"{(r.get('native_verify_pass') or '-'):<5} {max_v_str:>9}"
        )

    print("\n=== Aggregate Head-to-Head Summary ===")
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    by_threads: dict[int, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((str(r["tier"]), int(r["threads"])), []).append(r)
        by_threads.setdefault(int(r["threads"]), []).append(r)

    shdr = (
        f"{'Tier':<10} {'T':>2} "
        f"{'HiGHS_Slv':>9} {'H_SGM1':>8} {'H_SGM10':>8} | "
        f"{'Nat_Slv':>9} {'N_SGM1':>8} {'N_SGM10':>8} {'SGM1_Spd':>8} | "
        f"{'VerPass':>8} {'MaxB/I/R':>24}"
    )
    print(shdr)
    print("-" * len(shdr))

    def _emit_group(label: str, thr: int, grp_rows: list[dict[str, Any]]) -> None:
        hs = _compute_solver_stats(grp_rows, "highs", time_limit)
        ns = _compute_solver_stats(grp_rows, "native", time_limit)
        if run_highs_flag and run_native_flag and ns["sgm_1s"] > 0.0:
            sgm_spd = f"{hs['sgm_1s'] / ns['sgm_1s']:.2f}x"
        else:
            sgm_spd = "-"
        ver_tot = ns["ver_pass"] + ns["ver_fail"]
        ver_str = f"{ns['ver_pass']}/{ver_tot}" if ver_tot > 0 else "-"
        viol_str = (
            f"{ns['max_bound_viol']:.1e}/{ns['max_int_viol']:.1e}/{ns['max_row_viol']:.1e}"
            if ver_tot > 0
            else "-"
        )
        h_slv = f"{hs['solved']}/{hs['total']}" if run_highs_flag else "-"
        h_s1 = f"{hs['sgm_1s']:.3f}" if run_highs_flag else "-"
        h_s10 = f"{hs['sgm_10s']:.3f}" if run_highs_flag else "-"
        n_slv = f"{ns['solved']}/{ns['total']}" if run_native_flag else "-"
        n_s1 = f"{ns['sgm_1s']:.3f}" if run_native_flag else "-"
        n_s10 = f"{ns['sgm_10s']:.3f}" if run_native_flag else "-"
        print(
            f"{label:<10} {thr:>2} "
            f"{h_slv:>9} {h_s1:>8} {h_s10:>8} | "
            f"{n_slv:>9} {n_s1:>8} {n_s10:>8} {sgm_spd:>8} | "
            f"{ver_str:>8} {viol_str:>24}"
        )

    for (tier, thr) in sorted(groups.keys(), key=lambda x: (rh.normalize_tier_token(x[0]), x[1])):
        _emit_group(tier, thr, groups[(tier, thr)])

    if len(groups) > len(by_threads):
        print("-" * len(shdr))
        for thr in sorted(by_threads.keys()):
            _emit_group("ALL", thr, by_threads[thr])


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Head-to-head benchmark harness for native-milp vs HiGHS with external float64 verification."
    )
    p.add_argument(
        "--instances",
        type=Path,
        default=rh.DEFAULT_INSTANCES,
        help="Path to bench/instances.json.",
    )
    p.add_argument(
        "--tier",
        type=str,
        default="1,2",
        help="Comma-separated tiers to run (default: '1,2').",
    )
    p.add_argument(
        "--names",
        type=str,
        default="",
        help="Optional comma-separated instance names.",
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
        default="1,8",
        help="Thread counts to sweep, e.g. '1', '8', or '1,8' (default: '1,8').",
    )
    p.add_argument(
        "--time-limit",
        type=float,
        default=15.0,
        help="Per-instance time limit in seconds (default: 15.0).",
    )
    p.add_argument(
        "--solver",
        choices=("both", "highs", "native"),
        default="both",
        help="Which solver(s) to execute (default: both).",
    )
    p.add_argument(
        "--native-bin",
        type=Path,
        default=None,
        help="Path to native-milp CLI binary (auto-discovered in target/release if omitted).",
    )
    p.add_argument(
        "--native-extra-args",
        type=str,
        default="",
        help="Optional extra CLI arguments passed to native-milp (quoted string).",
    )
    p.add_argument(
        "--verifier",
        type=Path,
        default=rh.DEFAULT_VERIFIER,
        help="Path to external float64 verifier (default: bench/verify.py).",
    )
    p.add_argument(
        "--verify-highs",
        action="store_true",
        help="Also verify HiGHS solutions through bench/verify.py.",
    )
    p.add_argument(
        "--mip-rel-gap",
        type=float,
        default=1e-4,
        help="Relative optimality gap tolerance for HiGHS (default: 1e-4).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=rh.DEFAULT_RESULTS_DIR / "head_to_head.csv",
        help="Output CSV path (incrementally flushed + fsynced).",
    )
    p.add_argument(
        "--append",
        action="store_true",
        help="Append to existing CSV instead of overwriting.",
    )
    p.add_argument(
        "--require-quiet",
        action="store_true",
        help="Fail pre-flight if lab-native-hsl, cargo/rustc, or heavy CPU load is active (for sealed runs).",
    )
    p.add_argument(
        "--max-idle-cpu",
        type=float,
        default=15.0,
        help="System CPU percent threshold for clean pre-flight (default: 15.0).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    thread_list = rh.parse_threads_arg(args.threads)
    tier_list = [t for t in args.tier.split(",") if t.strip()]
    name_list = [n for n in args.names.split(",") if n.strip()]
    extra_native_args = shlex.split(args.native_extra_args) if args.native_extra_args.strip() else []

    instances_path = args.instances if args.instances.is_absolute() else REPO_ROOT / args.instances
    if not instances_path.exists():
        print(f"ERROR: instances file not found: {instances_path}", file=sys.stderr)
        return 2

    instances = rh.load_instances(
        instances_path,
        tiers=tier_list,
        names=name_list or None,
        limit=args.limit,
    )
    if not instances:
        print("ERROR: no instances matched the requested filters.", file=sys.stderr)
        return 2

    run_highs_flag = args.solver in {"both", "highs"}
    run_native_flag = args.solver in {"both", "native"}

    native_bin: Path | None = None
    if run_native_flag:
        native_bin = discover_native_binary(args.native_bin)
        if native_bin is None:
            print(
                "ERROR: native-milp binary not found. Pass --native-bin <path> or use --solver highs.",
                file=sys.stderr,
            )
            return 2

    verifier_path = args.verifier if args.verifier.is_absolute() else REPO_ROOT / args.verifier
    if run_native_flag and not verifier_path.exists():
        print(
            f"ERROR: external verifier not found at {verifier_path}. "
            "Every native-milp benchmark run requires bench/verify.py.",
            file=sys.stderr,
        )
        return 2

    cpu_state = rh.check_cpu_clean(max_idle_cpu_pct=args.max_idle_cpu)
    print(
        f"[preflight] solver={args.solver} | instances={len(instances)} | threads={thread_list} "
        f"| time_limit={args.time_limit}s | cpu_state={cpu_state['flag']}"
    )
    if native_bin is not None:
        print(f"[preflight] native_bin={native_bin}")
    if not cpu_state["is_clean"]:
        for cat in ("hsl", "build", "bench"):
            for pinfo in cpu_state["processes"][cat]:
                print(
                    f"[preflight] contending[{cat}] pid={pinfo['pid']} "
                    f"{pinfo['name']}: {pinfo['cmdline']}"
                )
        if args.require_quiet:
            print(
                "ERROR: --require-quiet enabled and system is contended. "
                "Do not run sealed timings while lab-native-hsl or builds are active.",
                file=sys.stderr,
            )
            return 3

    out_path = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (args.append and out_path.exists() and out_path.stat().st_size > 0)
    mode = "a" if args.append else "w"

    all_rows: list[dict[str, Any]] = []
    last_cpu_check_t = time.monotonic()

    with out_path.open(mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=BENCH_CSV_COLUMNS)
        if write_header:
            writer.writeheader()
            csv_file.flush()
            os.fsync(csv_file.fileno())

        for threads in thread_list:
            for idx, inst in enumerate(instances, start=1):
                if time.monotonic() - last_cpu_check_t >= 15.0:
                    cpu_state = rh.check_cpu_clean(
                        max_idle_cpu_pct=args.max_idle_cpu, sample_duration_s=0.15
                    )
                    last_cpu_check_t = time.monotonic()

                mps_path: Path = inst["path"]
                row: dict[str, Any] = {col: "" for col in BENCH_CSV_COLUMNS}
                row["instance"] = inst["name"]
                row["tier"] = inst["tier"]
                row["threads"] = threads
                row["time_limit_s"] = args.time_limit
                row["ref_status"] = inst["ref_status"] or ""
                row["ref_obj"] = rh.fmt_float(inst["ref_obj"])
                row["cpu_clean_flag"] = cpu_state["flag"]
                row["timestamp"] = rh.utc_now_iso()

                sense = str(inst.get("sense") or "min").lower()
                h_res: dict[str, Any] | None = None
                n_res: dict[str, Any] | None = None

                if run_highs_flag:
                    h_res = rh.solve_with_highs(
                        mps_path=mps_path,
                        threads=threads,
                        time_limit=args.time_limit,
                        mip_rel_gap=args.mip_rel_gap,
                        extract_solution=bool(args.verify_highs),
                    )
                    sense = h_res["sense"]
                    h_ref = rh.evaluate_ref_match(
                        status=h_res["status"],
                        obj=h_res["obj"],
                        ref_status=inst["ref_status"],
                        ref_obj=inst["ref_obj"],
                        sense=sense,
                        rel_tol=args.mip_rel_gap,
                    )
                    h_ver = "SKIP"
                    if args.verify_highs:
                        if h_res["solution"] is not None:
                            ver = rh.run_external_verifier(
                                verifier_path=verifier_path,
                                mps_path=mps_path,
                                sol_dict=h_res["solution"],
                                ref_obj=inst["ref_obj"] if h_res["status"] in {"Optimal", "TimeLimit"} else None,
                                ref_status=inst["ref_status"] if h_res["status"] in {"Optimal", "TimeLimit"} else None,
                                ref_tol=max(1e-6, args.mip_rel_gap * 1.1),
                            )
                            h_ver = ver["status"]
                        else:
                            h_ver = "N/A"

                    row["highs_status"] = h_res["status"]
                    row["highs_obj"] = rh.fmt_float(h_res["obj"])
                    row["highs_dual_bound"] = rh.fmt_float(h_res["dual_bound"])
                    row["highs_gap"] = rh.fmt_float(h_res["gap"], precision=6)
                    row["highs_wall_time_s"] = f"{h_res['wall_time_s']:.6f}"
                    row["highs_lp_iters"] = h_res["lp_iters"]
                    row["highs_mip_nodes"] = h_res["mip_nodes"]
                    row["highs_ref_match"] = h_ref
                    row["highs_verify_pass"] = h_ver

                if run_native_flag and native_bin is not None:
                    n_res = solve_with_native(
                        native_bin=native_bin,
                        mps_path=mps_path,
                        threads=threads,
                        time_limit=args.time_limit,
                        extra_args=extra_native_args,
                    )
                    n_ref = rh.evaluate_ref_match(
                        status=n_res["status"],
                        obj=n_res["obj"],
                        ref_status=inst["ref_status"],
                        ref_obj=inst["ref_obj"],
                        sense=sense,
                        rel_tol=args.mip_rel_gap,
                    )
                    n_ver_status = "N/A"
                    if n_res["solution"] is not None:
                        # Normalize status in payload for bench/verify.py
                        payload = dict(n_res["solution"])
                        if n_res["status"] == "Optimal":
                            payload["status"] = "optimal"
                        elif n_res["status"] in {"TimeLimit", "Feasible", "SolutionLimit", "NodeLimit"}:
                            payload["status"] = "feasible"
                        ver = rh.run_external_verifier(
                            verifier_path=verifier_path,
                            mps_path=mps_path,
                            sol_dict=payload,
                            ref_obj=inst["ref_obj"] if n_res["status"] in {"Optimal", "TimeLimit"} else None,
                            ref_status=inst["ref_status"] if n_res["status"] in {"Optimal", "TimeLimit"} else None,
                            ref_tol=max(1e-6, args.mip_rel_gap * 1.1),
                        )
                        n_ver_status = ver["status"]
                        row["native_max_bound_viol"] = rh.fmt_float(_safe_float(ver.get("max_bound_viol")), 6)
                        row["native_max_int_viol"] = rh.fmt_float(_safe_float(ver.get("max_int_viol")), 6)
                        row["native_max_row_viol"] = rh.fmt_float(_safe_float(ver.get("max_row_viol")), 6)
                        row["native_obj_diff"] = rh.fmt_float(_safe_float(ver.get("obj_diff")), 6)
                    elif n_res["status"] == "Optimal":
                        # Claiming Optimal without providing a verifiable primal solution is a FAIL.
                        n_ver_status = "FAIL"

                    row["native_status"] = n_res["status"]
                    row["native_obj"] = rh.fmt_float(n_res["obj"])
                    row["native_dual_bound"] = rh.fmt_float(n_res["dual_bound"])
                    row["native_gap"] = rh.fmt_float(n_res["gap"], precision=6)
                    row["native_wall_time_s"] = f"{n_res['wall_time_s']:.6f}"
                    row["native_solve_time_s"] = f"{n_res['solve_time_s']:.6f}"
                    row["native_lp_iters"] = n_res["lp_iters"]
                    row["native_mip_nodes"] = n_res["mip_nodes"]
                    row["native_ref_match"] = n_ref
                    row["native_verify_pass"] = n_ver_status

                if (
                    h_res is not None
                    and n_res is not None
                    and h_res["status"] in rh.SOLVED_STATUSES
                    and n_res["status"] in rh.SOLVED_STATUSES
                    and n_res["wall_time_s"] > 0.0
                ):
                    ratio = h_res["wall_time_s"] / n_res["wall_time_s"]
                    row["speedup_vs_highs"] = f"{ratio:.3f}x"

                writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
                all_rows.append(row)

                print(
                    f"[{idx:>2}/{len(instances)}][T={threads}] {inst['name']:<24} "
                    f"H:{row['highs_status'] or '-':<9}({row['highs_wall_time_s'] or '-'}s) "
                    f"N:{row['native_status'] or '-':<9}({row['native_wall_time_s'] or '-'}s) "
                    f"spd={row['speedup_vs_highs'] or '-':<7} ver={row['native_verify_pass'] or '-'}"
                )

    print_comparison_table(all_rows, args.time_limit, run_highs_flag, run_native_flag)
    print(f"\nCSV written (incremental flush + fsync): {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
