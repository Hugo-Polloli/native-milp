#!/usr/bin/env python3
"""Sealed v1.0 full-suite benchmark runner (native-milp vs HiGHS).

Runs the canonical 50-instance benchmark suite (10 synthetic + 15 Tier 1 +
15 Tier 2 + 10 Tier 3) at 1T and 8T via `bench/run_bench.py`, writing
incrementally flushed CSVs under `bench/results/`:
  - final_v1_0_syn.csv   (synthetic, TL=15s)
  - final_v1_0_tier1.csv (tier1,     TL=15s)
  - final_v1_0_tier2.csv (tier2,     TL=15s)
  - final_v1_0_tier3.csv (tier3,     TL=10s)

Usage:
    uv run --no-project --with highspy --with numpy python bench/run_sealed_v1_0.py

    # With strict quiet-CPU enforcement and custom binary path:
    uv run --no-project --with highspy --with numpy python bench/run_sealed_v1_0.py \\
        --require-quiet --native-bin target/release/native-milp.exe
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent

# Canonical v1.0 tier schedule: (tier_arg, default_time_limit_s, csv_suffix)
TIER_SCHEDULE: list[tuple[str, float, str]] = [
    ("synthetic", 15.0, "syn"),
    ("1", 15.0, "tier1"),
    ("2", 15.0, "tier2"),
    ("3", 10.0, "tier3"),
]

TIER_ALIASES: dict[str, str] = {
    "0": "synthetic",
    "syn": "synthetic",
    "synthetic": "synthetic",
    "1": "1",
    "tier1": "1",
    "t1": "1",
    "2": "2",
    "tier2": "2",
    "t2": "2",
    "3": "3",
    "tier3": "3",
    "t3": "3",
}


def get_affinity_mask() -> int | None:
    """Return the current process CPU affinity bitmask, if available."""
    if os.name == "nt":
        try:
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            kernel32.GetProcessAffinityMask.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_size_t),
            ]
            kernel32.GetProcessAffinityMask.restype = ctypes.c_int
            proc_mask = ctypes.c_size_t(0)
            sys_mask = ctypes.c_size_t(0)
            handle = kernel32.GetCurrentProcess()
            if kernel32.GetProcessAffinityMask(
                handle, ctypes.byref(proc_mask), ctypes.byref(sys_mask)
            ):
                return int(proc_mask.value)
        except Exception:
            return None
        return None
    if hasattr(os, "sched_getaffinity"):
        try:
            mask = 0
            for cpu in os.sched_getaffinity(0):
                mask |= 1 << int(cpu)
            return mask
        except OSError:
            return None
    return None


def discover_native_binary(explicit: Path | None) -> Path | None:
    """Locate the release native-milp CLI binary relative to the repo root."""
    if explicit is not None:
        cand = explicit if explicit.is_absolute() else (REPO_ROOT / explicit)
        return cand if cand.exists() else None
    candidates = [
        REPO_ROOT / "target" / "release" / "native-milp.exe",
        REPO_ROOT / "target" / "release" / "native-milp",
        REPO_ROOT / "target" / "debug" / "native-milp.exe",
        REPO_ROOT / "target" / "debug" / "native-milp",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def parse_selected_tiers(raw: str) -> list[tuple[str, float, str]]:
    """Filter TIER_SCHEDULE by a comma-separated tier list (or 'all')."""
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens or "all" in tokens:
        return list(TIER_SCHEDULE)
    wanted: set[str] = set()
    for tok in tokens:
        norm = TIER_ALIASES.get(tok.replace("_", "").replace("-", ""))
        if norm is None:
            raise ValueError(
                f"Unknown tier token {tok!r}; expected one of synthetic, 1, 2, 3, or all."
            )
        wanted.add(norm)
    return [entry for entry in TIER_SCHEDULE if entry[0] in wanted]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run the sealed v1.0 50-instance benchmark sweep via bench/run_bench.py."
    )
    p.add_argument(
        "--solver",
        choices=("both", "highs", "native"),
        default="both",
        help="Which solver(s) to run (default: both).",
    )
    p.add_argument(
        "--native-bin",
        type=Path,
        default=None,
        help="Path to native-milp binary (auto-discovered under target/release if omitted).",
    )
    p.add_argument(
        "--instances",
        type=Path,
        default=Path("bench/instances.json"),
        help="Path to instances manifest (default: bench/instances.json).",
    )
    p.add_argument(
        "--tiers",
        type=str,
        default="synthetic,1,2,3",
        help="Comma-separated tiers to run (default: synthetic,1,2,3).",
    )
    p.add_argument(
        "--threads",
        type=str,
        default="1,8",
        help="Comma-separated thread counts (default: 1,8).",
    )
    p.add_argument(
        "--mip-rel-gap",
        type=float,
        default=1e-4,
        help="Relative optimality gap tolerance (default: 1e-4).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("bench/results"),
        help="Output directory for tier CSVs (default: bench/results).",
    )
    p.add_argument(
        "--prefix",
        type=str,
        default="final_v1_0_",
        help="Output CSV filename prefix (default: final_v1_0_).",
    )
    p.add_argument(
        "--no-verify-highs",
        action="store_true",
        help="Skip external float64 verification of HiGHS solutions.",
    )
    p.add_argument(
        "--require-quiet",
        action="store_true",
        help="Forward --require-quiet to bench/run_bench.py.",
    )
    p.add_argument(
        "--max-idle-cpu",
        type=float,
        default=None,
        help="Optional --max-idle-cpu threshold forwarded to bench/run_bench.py.",
    )
    p.add_argument(
        "--native-extra-args",
        type=str,
        default="",
        help="Optional extra CLI arguments forwarded to native-milp.",
    )
    p.add_argument(
        "--affinity-settle-ms",
        type=int,
        default=250,
        help="Milliseconds to wait before logging CPU affinity mask (default: 250).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned bench/run_bench.py commands without executing them.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        runs = parse_selected_tiers(args.tiers)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.affinity_settle_ms > 0 and not args.dry_run:
        time.sleep(args.affinity_settle_ms / 1000.0)

    mask = get_affinity_mask()
    mask_str = f"0x{mask:x}" if mask is not None else "unknown"
    print(
        f"[sealed_runner] repo={REPO_ROOT.name} python={Path(sys.executable).name} "
        f"affinity_mask={mask_str}",
        flush=True,
    )

    native_bin: Path | None = None
    if args.solver in {"both", "native"}:
        native_bin = discover_native_binary(args.native_bin)
        if native_bin is None and not args.dry_run:
            print(
                "ERROR: native-milp binary not found. Build with "
                "`cargo build --release --offline` or pass --native-bin.",
                file=sys.stderr,
            )
            return 2

    out_dir = args.out_dir if args.out_dir.is_absolute() else (REPO_ROOT / args.out_dir)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    run_bench_script = BENCH_DIR / "run_bench.py"
    if not run_bench_script.exists():
        print(f"ERROR: benchmark harness not found: {run_bench_script}", file=sys.stderr)
        return 2

    total_t0 = time.perf_counter()
    for tier, tl, suffix in runs:
        out_csv = out_dir / f"{args.prefix}{suffix}.csv"
        try:
            rel_out = out_csv.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_out = str(out_csv)

        cmd = [
            sys.executable,
            "bench/run_bench.py",
            "--solver",
            args.solver,
            "--instances",
            args.instances.as_posix() if not args.instances.is_absolute() else str(args.instances),
            "--tier",
            tier,
            "--threads",
            args.threads,
            "--time-limit",
            f"{tl:g}",
            "--mip-rel-gap",
            f"{args.mip_rel_gap:g}",
            "--out",
            rel_out,
        ]
        if native_bin is not None:
            try:
                bin_arg = native_bin.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                bin_arg = str(native_bin)
            cmd.extend(["--native-bin", bin_arg])
        elif args.native_bin is not None:
            cmd.extend(["--native-bin", str(args.native_bin)])
        if not args.no_verify_highs and args.solver in {"both", "highs"}:
            cmd.append("--verify-highs")
        if args.require_quiet:
            cmd.append("--require-quiet")
        if args.max_idle_cpu is not None:
            cmd.extend(["--max-idle-cpu", f"{args.max_idle_cpu:g}"])
        if args.native_extra_args.strip():
            cmd.extend(["--native-extra-args", args.native_extra_args])

        if args.dry_run:
            print(f"[dry-run] {' '.join(cmd)}", flush=True)
            continue

        print(
            f"\n[sealed_runner] === Starting tier={tier} TL={tl:g}s -> {rel_out} ===",
            flush=True,
        )
        t0 = time.perf_counter()
        rc = subprocess.call(cmd, cwd=str(REPO_ROOT))
        dt = time.perf_counter() - t0
        print(
            f"[sealed_runner] === Finished tier={tier} rc={rc} wall={dt:.2f}s ===",
            flush=True,
        )
        if rc != 0:
            return rc

    total_dt = time.perf_counter() - total_t0
    if not args.dry_run:
        print(
            f"\n[sealed_runner] ALL {len(runs)} TIERS COMPLETED SUCCESSFULLY "
            f"(total={total_dt:.2f}s).",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
