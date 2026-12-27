#!/usr/bin/env python3
"""Sealed 1T LP Relaxation Benchmark Runner (native-milp vs HiGHS 1.16+).

Enforces pre-flight quiet-CPU checks (via bench/run_highs.py), optional Windows
CPU affinity pinning, adaptive median timings on MIPLIB 2017 LP relaxations,
incremental CSV flush+fsync, and head-to-head geomean/objective verification
against nm-lp-profile cold-sweep results.

Usage:
    uv run --no-project --with highspy --with numpy python bench/run_lp_sealed.py \
        --require-quiet --cpu-mask 0x4 --tier 1,2,3 \
        --out bench/results/lp_sealed_highs.csv

    # Run nm-lp-profile binary + HiGHS together and print head-to-head table:
    uv run --no-project --with highspy --with numpy python bench/run_lp_sealed.py \
        --require-quiet --cpu-mask 0x4 --tier 1,2,3 \
        --nm-lp-bin target/nm-lp-profile/portable/release/nm-lp-profile.exe \
        --nm-tag sealed_v1 \
        --out bench/results/lp_sealed_highs.csv \
        --compare-out bench/results/lp_sealed_h2h.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import highspy
import run_highs as rh

REPO_ROOT = rh.REPO_ROOT
DEFAULT_NM_LP_RESULTS = REPO_ROOT / "crates" / "nm-lp-profile" / "results"

LP_HIGHS_COLUMNS = [
    "instance",
    "tier",
    "rows",
    "cols",
    "nnz",
    "config",
    "status",
    "obj",
    "simplex_iters",
    "ipm_iters",
    "iters",
    "median_ms",
    "min_ms",
    "us_per_iter",
    "reps",
    "cpu_clean_flag",
    "cpu_mask",
    "timestamp",
]

LP_COMPARE_COLUMNS = [
    "instance",
    "tier",
    "rows",
    "cols",
    "nnz",
    "highs_poff_status",
    "highs_poff_obj",
    "highs_poff_ms",
    "highs_pon_ms",
    "nm_engine",
    "nm_status",
    "nm_obj",
    "nm_iters",
    "nm_ms",
    "speedup_vs_poff",
    "speedup_vs_pon",
    "obj_rel_err",
    "obj_match",
]


def apply_cpu_affinity(mask_str: str | None) -> str:
    """Apply a Windows process CPU affinity mask (inherited by child processes)."""
    if not mask_str:
        return "unpinned"
    mask = int(mask_str, 0)
    if mask <= 0:
        raise ValueError(f"CPU affinity mask must be positive, got {mask_str!r}")
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        ok = k32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
        if not ok:
            raise OSError(f"SetProcessAffinityMask({hex(mask)}) failed")
    elif hasattr(os, "sched_setaffinity"):
        cpus = {bit for bit in range(mask.bit_length()) if (mask >> bit) & 1}
        os.sched_setaffinity(0, cpus)
    return hex(mask)


def discover_nm_lp_bin(explicit: Path | None) -> Path | None:
    if explicit is not None:
        p = explicit if explicit.is_absolute() else REPO_ROOT / explicit
        return p if p.exists() else None
    candidates = [
        REPO_ROOT / "target" / "nm-lp-profile" / "portable" / "release" / "nm-lp-profile.exe",
        REPO_ROOT / "target" / "nm-lp-profile" / "native" / "release" / "nm-lp-profile.exe",
        REPO_ROOT / "target" / "release" / "nm-lp-profile.exe",
        REPO_ROOT / "crates" / "nm-lp-profile" / "target" / "release" / "nm-lp-profile.exe",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def load_lp_relaxation(mps_path: Path):
    """Load an MPS or MPS.GZ file into HiGHS and relax all variables to continuous."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    status = h.readModel(str(mps_path))
    if status != highspy.HighsStatus.kOk:
        if mps_path.suffix.lower() == ".gz":
            with gzip.open(mps_path, "rb") as f:
                raw = f.read()
            with tempfile.NamedTemporaryFile(suffix=".mps", delete=False) as tf:
                tf.write(raw)
                tmp_path = tf.name
            try:
                status = h.readModel(tmp_path)
            finally:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        if status != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS failed to read model {mps_path}: {status}")
    lp = h.getLp()
    lp.integrality_ = [highspy.HighsVarType.kContinuous] * lp.num_col_
    return lp


def adaptive_reps(first_ms: float) -> int:
    if first_ms < 2.0:
        return 9
    if first_ms < 20.0:
        return 5
    if first_ms < 120.0:
        return 3
    return 1


def solve_highs_lp_once(
    lp,
    presolve: str,
    solver: str,
    simplex_strategy: int | None,
    time_limit: float,
) -> dict[str, Any]:
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", presolve)
    h.setOptionValue("solver", solver)
    if simplex_strategy is not None:
        h.setOptionValue("simplex_strategy", simplex_strategy)
    h.setOptionValue("time_limit", float(time_limit))
    h.passModel(lp)

    t0 = time.perf_counter()
    h.run()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    info = h.getInfo()
    mstatus = str(h.getModelStatus()).split(".")[-1]
    if solver == "simplex":
        iters = int(info.simplex_iteration_count)
    elif solver == "ipm":
        iters = int(info.ipm_iteration_count)
    else:
        iters = int(info.simplex_iteration_count) + int(info.ipm_iteration_count)
    return {
        "status": mstatus,
        "obj": float(info.objective_function_value),
        "simplex_iters": int(info.simplex_iteration_count),
        "ipm_iters": int(info.ipm_iteration_count),
        "iters": iters,
        "wall_ms": dt_ms,
    }


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _geomean(vals: list[float]) -> float:
    pos = [v for v in vals if v > 0.0 and math.isfinite(v)]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def compare_with_nm_csv(
    highs_rows: list[dict[str, Any]],
    nm_csv_path: Path,
    nm_engine: str,
    compare_out: Path | None,
    obj_rel_tol: float = 1e-5,
) -> int:
    """Compare HiGHS sealed LP CSV rows against an nm-lp-profile cold CSV."""
    h_by_inst: dict[str, dict[str, dict[str, Any]]] = {}
    for r in highs_rows:
        h_by_inst.setdefault(r["instance"], {})[r["config"]] = r

    nm_rows: list[dict[str, Any]] = []
    with nm_csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("engine") == nm_engine:
                nm_rows.append(r)

    if not nm_rows:
        print(f"WARN: no rows for engine={nm_engine!r} in {nm_csv_path}", file=sys.stderr)
        return 1

    cmp_rows: list[dict[str, Any]] = []
    mismatches = 0
    for nr in nm_rows:
        inst = nr["instance"]
        if inst not in h_by_inst:
            continue
        h_poff = h_by_inst[inst].get("highs_poff_dual")
        h_pon = h_by_inst[inst].get("highs_pon_dual")
        if h_poff is None:
            continue

        h_poff_ms = _safe_float(h_poff.get("median_ms"))
        h_pon_ms = _safe_float(h_pon.get("median_ms")) if h_pon else None
        nm_ms = _safe_float(nr.get("median_ms"))
        h_obj = _safe_float(h_poff.get("obj"))
        nm_obj = _safe_float(nr.get("obj"))

        spd_poff = (h_poff_ms / nm_ms) if (h_poff_ms and nm_ms and nm_ms > 0) else None
        spd_pon = (h_pon_ms / nm_ms) if (h_pon_ms and nm_ms and nm_ms > 0) else None

        rel_err: float | None = None
        obj_match = "N/A"
        h_opt = h_poff.get("status", "").lower().endswith("optimal")
        n_opt = nr.get("status", "").lower() == "optimal"
        if h_opt and n_opt and h_obj is not None and nm_obj is not None:
            denom = max(1.0, abs(h_obj))
            rel_err = abs(nm_obj - h_obj) / denom
            if rel_err <= obj_rel_tol:
                obj_match = "PASS"
            else:
                obj_match = "FAIL"
                mismatches += 1
        elif not n_opt:
            obj_match = nr.get("status", "NON_OPT")

        cmp_rows.append(
            {
                "instance": inst,
                "tier": nr.get("tier", h_poff.get("tier", "")),
                "rows": nr.get("rows", h_poff.get("rows", "")),
                "cols": nr.get("cols", h_poff.get("cols", "")),
                "nnz": nr.get("nnz", h_poff.get("nnz", "")),
                "highs_poff_status": h_poff.get("status", ""),
                "highs_poff_obj": h_poff.get("obj", ""),
                "highs_poff_ms": f"{h_poff_ms:.4f}" if h_poff_ms is not None else "",
                "highs_pon_ms": f"{h_pon_ms:.4f}" if h_pon_ms is not None else "",
                "nm_engine": nm_engine,
                "nm_status": nr.get("status", ""),
                "nm_obj": nr.get("obj", ""),
                "nm_iters": nr.get("iters", ""),
                "nm_ms": f"{nm_ms:.4f}" if nm_ms is not None else "",
                "speedup_vs_poff": f"{spd_poff:.3f}x" if spd_poff is not None else "",
                "speedup_vs_pon": f"{spd_pon:.3f}x" if spd_pon is not None else "",
                "obj_rel_err": f"{rel_err:.2e}" if rel_err is not None else "",
                "obj_match": obj_match,
            }
        )

    if compare_out is not None and cmp_rows:
        compare_out.parent.mkdir(parents=True, exist_ok=True)
        with compare_out.open("w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=LP_COMPARE_COLUMNS)
            w.writeheader()
            w.writerows(cmp_rows)
            cf.flush()
            os.fsync(cf.fileno())
        print(f"Head-to-head LP CSV written: {compare_out}")

    # Print aggregate summary by tier and overall (optimal pairs only for speedup)
    print(f"\n=== Sealed LP Head-to-Head Summary ({nm_engine} vs HiGHS 1T) ===")
    tiers: dict[str, list[dict[str, Any]]] = {}
    for r in cmp_rows:
        tiers.setdefault(r["tier"], []).append(r)

    def _emit(label: str, grp: list[dict[str, Any]]) -> None:
        opt_grp = [r for r in grp if r["obj_match"] == "PASS"]
        poff_sum = sum(_safe_float(r["highs_poff_ms"]) or 0.0 for r in opt_grp)
        pon_sum = sum(_safe_float(r["highs_pon_ms"]) or 0.0 for r in opt_grp)
        nm_sum = sum(_safe_float(r["nm_ms"]) or 0.0 for r in opt_grp)
        poff_spds = [
            (_safe_float(r["highs_poff_ms"]) / _safe_float(r["nm_ms"]))
            for r in opt_grp
            if (_safe_float(r["highs_poff_ms"]) or 0.0) > 0.0
            and (_safe_float(r["nm_ms"]) or 0.0) > 0.0
        ]
        pon_spds = [
            (_safe_float(r["highs_pon_ms"]) / _safe_float(r["nm_ms"]))
            for r in opt_grp
            if (_safe_float(r["highs_pon_ms"]) or 0.0) > 0.0
            and (_safe_float(r["nm_ms"]) or 0.0) > 0.0
        ]
        print(
            f"{label:<10} opt_match={len(opt_grp):>2}/{len(grp):<2} | "
            f"sum_ms(H_poff/H_pon/NM)={poff_sum:8.2f}/{pon_sum:8.2f}/{nm_sum:8.2f} | "
            f"geomean_vs_poff={_geomean(poff_spds):.2f}x  geomean_vs_pon={_geomean(pon_spds):.2f}x"
        )

    for t in sorted(tiers.keys()):
        _emit(t, tiers[t])
    if len(tiers) > 1:
        _emit("ALL", cmp_rows)
    return 0 if mismatches == 0 else 4


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Sealed 1T LP relaxation benchmark runner with quiet-CPU pre-flight and CPU pinning."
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
        default="1,2,3",
        help="Comma-separated tiers to run (default: '1,2,3').",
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
        "--time-limit",
        type=float,
        default=30.0,
        help="Per-instance LP time limit in seconds for HiGHS (default: 30.0).",
    )
    p.add_argument(
        "--include-ipm",
        action="store_true",
        help="Also run HiGHS presolve=off IPM alongside dual simplex poff/pon.",
    )
    p.add_argument(
        "--cpu-mask",
        type=str,
        default="",
        help="Optional hex/int CPU affinity mask (e.g. '0x4' to pin 1T runs to logical core 2).",
    )
    p.add_argument(
        "--require-quiet",
        action="store_true",
        help="Abort with exit code 3 if contending processes or high CPU load are detected.",
    )
    p.add_argument(
        "--max-idle-cpu",
        type=float,
        default=15.0,
        help="System CPU busy percent threshold for clean pre-flight (default: 15.0).",
    )
    p.add_argument(
        "--preflight-only",
        action="store_true",
        help="Run CPU quietness and affinity pre-flight checks only, then exit.",
    )
    p.add_argument(
        "--nm-lp-bin",
        type=Path,
        default=None,
        help="Optional path to nm-lp-profile binary to execute 'cold-sweep <nm-tag>' under the same affinity mask.",
    )
    p.add_argument(
        "--nm-tag",
        type=str,
        default="sealed_lp",
        help="Tag passed to 'nm-lp-profile cold-sweep <tag>' (default: sealed_lp).",
    )
    p.add_argument(
        "--nm-csv",
        type=Path,
        default=None,
        help="Optional existing nm-lp-profile cold_<tag>.csv to compare against HiGHS without re-running nm-lp-profile.",
    )
    p.add_argument(
        "--nm-engine",
        type=str,
        default="nm-simplex-dual",
        help="Engine row filter in nm-lp-profile CSV for head-to-head summary (default: nm-simplex-dual).",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=rh.DEFAULT_RESULTS_DIR / "lp_sealed_highs.csv",
        help="Output CSV for HiGHS LP relaxation timings.",
    )
    p.add_argument(
        "--compare-out",
        type=Path,
        default=None,
        help="Optional head-to-head comparison CSV when --nm-lp-bin or --nm-csv is provided.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cpu_mask_label = apply_cpu_affinity(args.cpu_mask.strip() or None)

    cpu_state = rh.check_cpu_clean(max_idle_cpu_pct=args.max_idle_cpu)
    print(
        f"[lp-preflight] cpu_mask={cpu_mask_label} | cpu_state={cpu_state['flag']} "
        f"| cpu_busy_pct={cpu_state['cpu_pct']}"
    )
    if not cpu_state["is_clean"]:
        for cat in ("hsl", "build", "bench"):
            for pinfo in cpu_state["processes"][cat]:
                print(
                    f"[lp-preflight] contending[{cat}] pid={pinfo['pid']} "
                    f"{pinfo['name']}: {pinfo['cmdline']}"
                )
        if args.require_quiet:
            print(
                "ERROR: --require-quiet enabled and system is contended. "
                "Wait for CPU quietness before running sealed LP timings.",
                file=sys.stderr,
            )
            return 3

    if args.preflight_only:
        return 0

    instances_path = args.instances if args.instances.is_absolute() else REPO_ROOT / args.instances
    if not instances_path.exists():
        print(f"ERROR: instances file not found: {instances_path}", file=sys.stderr)
        return 2

    tier_list = [t for t in args.tier.split(",") if t.strip()]
    name_list = [n for n in args.names.split(",") if n.strip()]
    instances = rh.load_instances(
        instances_path,
        tiers=tier_list,
        names=name_list or None,
        limit=args.limit,
    )
    if not instances:
        print("ERROR: no instances matched filters.", file=sys.stderr)
        return 2

    configs: list[tuple[str, str, str, int | None]] = [
        ("highs_poff_dual", "off", "simplex", 1),
        ("highs_pon_dual", "on", "simplex", 1),
    ]
    if args.include_ipm:
        configs.append(("highs_poff_ipm", "off", "ipm", None))

    out_path = args.out if args.out.is_absolute() else REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    highs_rows: list[dict[str, Any]] = []
    last_cpu_check_t = time.monotonic()

    with out_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=LP_HIGHS_COLUMNS)
        writer.writeheader()
        csv_file.flush()
        os.fsync(csv_file.fileno())

        for idx, inst in enumerate(instances, start=1):
            if time.monotonic() - last_cpu_check_t >= 15.0:
                cpu_state = rh.check_cpu_clean(
                    max_idle_cpu_pct=args.max_idle_cpu, sample_duration_s=0.15
                )
                last_cpu_check_t = time.monotonic()

            lp = load_lp_relaxation(inst["path"])
            m = lp.num_row_
            n = lp.num_col_
            nnz = len(lp.a_matrix_.value_)

            summary_parts = []
            for cname, presolve, solver, strat in configs:
                first = solve_highs_lp_once(lp, presolve, solver, strat, args.time_limit)
                reps = adaptive_reps(first["wall_ms"])
                times = [first["wall_ms"]]
                for _ in range(reps - 1):
                    r = solve_highs_lp_once(lp, presolve, solver, strat, args.time_limit)
                    times.append(r["wall_ms"])
                med_ms = statistics.median(times)
                min_ms = min(times)
                us_per_iter = (med_ms * 1000.0 / first["iters"]) if first["iters"] > 0 else 0.0
                row = {
                    "instance": inst["name"],
                    "tier": inst["tier"],
                    "rows": m,
                    "cols": n,
                    "nnz": nnz,
                    "config": cname,
                    "status": first["status"],
                    "obj": f"{first['obj']:.10g}",
                    "simplex_iters": first["simplex_iters"],
                    "ipm_iters": first["ipm_iters"],
                    "iters": first["iters"],
                    "median_ms": f"{med_ms:.4f}",
                    "min_ms": f"{min_ms:.4f}",
                    "us_per_iter": f"{us_per_iter:.3f}",
                    "reps": reps,
                    "cpu_clean_flag": cpu_state["flag"],
                    "cpu_mask": cpu_mask_label,
                    "timestamp": rh.utc_now_iso(),
                }
                writer.writerow(row)
                csv_file.flush()
                os.fsync(csv_file.fileno())
                highs_rows.append(row)
                summary_parts.append(f"{cname}={med_ms:.2f}ms({first['iters']}it)")

            print(
                f"[{idx:>2}/{len(instances)}] {inst['name']:<24} ({inst['tier']}) "
                + " | ".join(summary_parts)
            )

    print(f"HiGHS sealed LP CSV written: {out_path}")

    nm_csv_path: Path | None = None
    if args.nm_lp_bin is not None:
        nm_bin = discover_nm_lp_bin(args.nm_lp_bin)
        if nm_bin is None:
            print(f"ERROR: nm-lp-profile binary not found: {args.nm_lp_bin}", file=sys.stderr)
            return 2
        print(f"[lp-sealed] running {nm_bin} cold-sweep {args.nm_tag} (affinity={cpu_mask_label})...")
        proc = subprocess.run([str(nm_bin), "cold-sweep", args.nm_tag], cwd=str(REPO_ROOT))
        if proc.returncode != 0:
            print(f"ERROR: nm-lp-profile exited with code {proc.returncode}", file=sys.stderr)
            return proc.returncode
        nm_csv_path = DEFAULT_NM_LP_RESULTS / f"cold_{args.nm_tag}.csv"
    elif args.nm_csv is not None:
        nm_csv_path = args.nm_csv if args.nm_csv.is_absolute() else REPO_ROOT / args.nm_csv

    if nm_csv_path is not None:
        if not nm_csv_path.exists():
            print(f"ERROR: nm-lp-profile CSV not found: {nm_csv_path}", file=sys.stderr)
            return 2
        return compare_with_nm_csv(
            highs_rows=highs_rows,
            nm_csv_path=nm_csv_path,
            nm_engine=args.nm_engine,
            compare_out=args.compare_out,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
