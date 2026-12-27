#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["certifi"]
# ///
"""Curated MIPLIB 2017 + synthetic MPS benchmark dataset fetcher and verifier.

Run with uv:
    uv run bench/fetch_miplib.py
    uv run --no-project --with certifi python bench/fetch_miplib.py
    uv run --no-project python bench/fetch_miplib.py --verify-only
    uv run --no-project python bench/fetch_miplib.py --verify-only --synthetic-only

Owns and manages:
    bench/miplib/*.mps.gz          (40 curated MIPLIB 2017 instances, gitignored)
    bench/miplib/synthetic/*.mps   (10 deterministic synthetic MPS test cases, git-tracked)
    bench/instances.json           (curated manifest with official MIPLIB 2017 refs)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import shutil
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SOLU_URL = "https://miplib.zib.de/downloads/miplib2017-v38.solu"
BENCHMARK_URL = "https://miplib.zib.de/downloads/benchmark-v2.test"
COLLECTION_HTML_URL = "https://miplib.zib.de/tag_collection.html"
INSTANCE_URL_TEMPLATE = "https://miplib.zib.de/WebData/instances/{name}.mps.gz"

# Curated 40 real MIPLIB 2017 instances across 3 difficulty/stress tiers.
CURATED_MIPLIB: list[dict[str, str]] = [
    # Tier 1: Fast / Easy MIPLIB 2017 (15 instances, HiGHS 1T solves in 0.01s-1.0s)
    {"name": "f2gap40400", "tier": "tier1", "description": "Fast generalized assignment binary knapsack (MIPLIB Collection)"},
    {"name": "gr4x6", "tier": "tier1", "description": "Fast mixed-binary variable-bound problem (MIPLIB Collection)"},
    {"name": "opt1217", "tier": "tier1", "description": "Fast mixed-binary set partitioning problem (MIPLIB Collection)"},
    {"name": "flugpl", "tier": "tier1", "description": "Classic small airline fleet assignment MIP (MIPLIB Collection)"},
    {"name": "gt2", "tier": "tier1", "description": "Classic integer knapsack / routing MIP (MIPLIB Collection)"},
    {"name": "supportcase16", "tier": "tier1", "description": "Fast pure-binary set packing/partitioning MIP (MIPLIB Collection)"},
    {"name": "sp150x300d", "tier": "tier1", "description": "Fast decomposition variable-bound mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "neos-5192052-neckar", "tier": "tier1", "description": "Fast invariant knapsack mixed-binary MIP (MIPLIB Collection)"},
    {"name": "b-ball", "tier": "tier1", "description": "Fast cardinality/precedence mixed-binary MIP (MIPLIB Collection)"},
    {"name": "nexp-50-20-1-1", "tier": "tier1", "description": "Fast network expansion mixed-binary MIP (MIPLIB Collection)"},
    {"name": "khb05250", "tier": "tier1", "description": "Classic fixed-charge network mixed-binary MIP (MIPLIB Collection)"},
    {"name": "mod010", "tier": "tier1", "description": "Classic pure-binary set partitioning/covering MIP (MIPLIB Collection)"},
    {"name": "p200x1188c", "tier": "tier1", "description": "Fast CFLP / variable-bound mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "p0201", "tier": "tier1", "description": "Classic pure-binary network MIP (MIPLIB Collection)"},
    {"name": "dcmulti", "tier": "tier1", "description": "Classic multi-commodity network design MIP (MIPLIB Collection)"},
    # Tier 2: Medium MIPLIB 2017 Benchmark (15 instances, diverse structures, HiGHS ~1s-15s)
    {"name": "gen-ip054", "tier": "tier2", "description": "Pure integer variable-bound MIP (MIPLIB Benchmark)"},
    {"name": "gen-ip002", "tier": "tier2", "description": "Pure general-integer linear MIP (MIPLIB Benchmark)"},
    {"name": "pk1", "tier": "tier2", "description": "Precedence mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "markshare_4_0", "tier": "tier2", "description": "Market-split integer knapsack MIP (MIPLIB Benchmark)"},
    {"name": "mas76", "tier": "tier2", "description": "Invariant knapsack mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "mas74", "tier": "tier2", "description": "Harder invariant knapsack mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "mik-250-20-75-4", "tier": "tier2", "description": "Multi-knapsack general-integer MIP (MIPLIB Benchmark)"},
    {"name": "air05", "tier": "tier2", "description": "Airline crew scheduling set partitioning MIP (MIPLIB Benchmark)"},
    {"name": "eil33-2", "tier": "tier2", "description": "Vehicle routing set partitioning MIP (MIPLIB Benchmark)"},
    {"name": "swath1", "tier": "tier2", "description": "Set covering / routing mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "beasleyC3", "tier": "tier2", "description": "Fixed-charge network design / CFLP MIP (MIPLIB Benchmark)"},
    {"name": "tr12-30", "tier": "tier2", "description": "Lot sizing / network design mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "pg5_34", "tier": "tier2", "description": "Power generation / CFLP mixed-binary MIP (MIPLIB Benchmark)"},
    {"name": "timtab1", "tier": "tier2", "description": "Timetabling / scheduling mixed-integer MIP (MIPLIB Benchmark)"},
    {"name": "gmu-35-40", "tier": "tier2", "description": "Mixed binary + continuous set packing MIP (MIPLIB Benchmark)"},
    # Tier 3: Hard / Numerically Nasty / Big-M / Degenerate / Infeasible (10 instances)
    {"name": "neos859080", "tier": "tier3", "description": "Infeasible benchmark MIP with variable bounds (MIPLIB Benchmark)"},
    {"name": "fhnw-binpack4-4", "tier": "tier3", "description": "Infeasible bin-packing benchmark MIP (MIPLIB Benchmark)"},
    {"name": "stein45inf", "tier": "tier3", "description": "Classic infeasible pure-binary Steiner triple MIP (MIPLIB Collection)"},
    {"name": "glass4", "tier": "tier3", "description": "Big-M / poorly scaled glass cutting benchmark MIP (MIPLIB Benchmark)"},
    {"name": "neos-1112787", "tier": "tier3", "description": "Numerically extreme scaling MIP (obj ~5.65e11, MIPLIB numerics)"},
    {"name": "ta1-UUM", "tier": "tier3", "description": "Numerically ill-conditioned telecom network MIP (MIPLIB numerics)"},
    {"name": "breastcancer-regularized", "tier": "tier3", "description": "Big-M regularized classification MIP (MIPLIB numerics)"},
    {"name": "markshare2", "tier": "tier3", "description": "Hard combinatorial market-split MIP (MIPLIB Benchmark Hard)"},
    {"name": "noswot", "tier": "tier3", "description": "Classic symmetric/degenerate MIP stress test (MIPLIB Collection)"},
    {"name": "dano3_3", "tier": "tier3", "description": "Hard dense/degenerate LP network design MIP (MIPLIB Benchmark)"},
]

SYNTHETIC_SPECS: list[dict[str, Any]] = [
    {
        "name": "syn_01_pure_lp",
        "filename": "syn_01_pure_lp.mps",
        "ref_status": "optimal",
        "ref_obj": 6.6,
        "tags": ["synthetic", "pure_lp", "min"],
        "description": "Pure LP (min) with L/G/E rows and fractional optimum (x1=1.2, x2=0.6, x3=2.4)",
    },
    {
        "name": "syn_02_pure_ip",
        "filename": "syn_02_pure_ip.mps",
        "ref_status": "optimal",
        "ref_obj": -22.0,
        "tags": ["synthetic", "pure_ip", "intorg"],
        "description": "Pure general-integer IP (INTORG/INTEND + UI bounds), optimum (2, 0, 2)",
    },
    {
        "name": "syn_03_milp",
        "filename": "syn_03_milp.mps",
        "ref_status": "optimal",
        "ref_obj": 23.5,
        "tags": ["synthetic", "milp", "mixed_binary"],
        "description": "Mixed-integer LP with binary, general integer, and continuous variables",
    },
    {
        "name": "syn_04_objsense_max",
        "filename": "syn_04_objsense_max.mps",
        "ref_status": "optimal",
        "ref_obj": 24.0,
        "tags": ["synthetic", "milp", "max", "objsense", "objname"],
        "description": "Maximization MILP testing OBJSENSE MAX and OBJNAME PROFIT",
    },
    {
        "name": "syn_05_ranges",
        "filename": "syn_05_ranges.mps",
        "ref_status": "optimal",
        "ref_obj": -1.0,
        "tags": ["synthetic", "pure_lp", "ranges"],
        "description": "Tests all 4 MPS RANGES sign rules (L/+, G/-, E/+, E/-) with active bounds",
    },
    {
        "name": "syn_06_bounds",
        "filename": "syn_06_bounds.mps",
        "ref_status": "optimal",
        "ref_obj": -16.5,
        "tags": ["synthetic", "milp", "bounds"],
        "description": "Tests all 9 MPS BOUNDS types (LO, UP, FX, FR, MI, PL, BV, LI, UI)",
    },
    {
        "name": "syn_07_infeasible_lp",
        "filename": "syn_07_infeasible_lp.mps",
        "ref_status": "infeasible",
        "ref_obj": None,
        "tags": ["synthetic", "pure_lp", "infeasible"],
        "description": "Infeasible LP (x1+x2 <= 2 and x1+x2 >= 5)",
    },
    {
        "name": "syn_08_infeasible_mip",
        "filename": "syn_08_infeasible_mip.mps",
        "ref_status": "infeasible",
        "ref_obj": None,
        "tags": ["synthetic", "pure_ip", "infeasible", "lp_feasible"],
        "description": "Infeasible binary MIP whose LP relaxation is feasible (odd-hole triangle, LP obj=1.5)",
    },
    {
        "name": "syn_09_unbounded_lp",
        "filename": "syn_09_unbounded_lp.mps",
        "ref_status": "unbounded",
        "ref_obj": None,
        "tags": ["synthetic", "pure_lp", "unbounded"],
        "description": "Feasible unbounded LP along ray (t, t) with objective -3t -> -inf",
    },
    {
        "name": "syn_10_beale_cycling",
        "filename": "syn_10_beale_cycling.mps",
        "ref_status": "optimal",
        "ref_obj": -1.25,
        "tags": ["synthetic", "pure_lp", "degenerate", "cycling"],
        "description": "Beale (1955) classic degenerate cycling LP, optimum -1.25 at (1, 0, 1, 0)",
    },
]


class SslCertificateError(RuntimeError):
    """Raised when HTTPS certificate verification fails across all CA stores."""


def _is_ssl_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return True
        reason = getattr(cur, "reason", None)
        if isinstance(reason, BaseException):
            cur = reason
            continue
        cur = cur.__cause__ or cur.__context__
    return False


def make_ssl_contexts() -> list[tuple[str, ssl.SSLContext]]:
    """Build ordered SSL contexts: explicit env CA bundle, certifi (if installed), system store."""
    contexts: list[tuple[str, ssl.SSLContext]] = []
    for env_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        ca_path = os.environ.get(env_var)
        if ca_path and Path(ca_path).is_file():
            contexts.append((f"env:{env_var}", ssl.create_default_context(cafile=ca_path)))
            break
    try:
        import certifi  # type: ignore

        contexts.append(("certifi", ssl.create_default_context(cafile=certifi.where())))
    except ImportError:
        pass
    contexts.append(("system", ssl.create_default_context()))
    return contexts


def make_ssl_context() -> ssl.SSLContext:
    return make_ssl_contexts()[0][1]


def check_disk_space(target_dir: Path, min_free_pct: float = 5.0) -> tuple[float, int]:
    usage = shutil.disk_usage(target_dir)
    free_pct = 100.0 * usage.free / usage.total
    if free_pct <= min_free_pct:
        raise RuntimeError(
            f"Refusing download: disk free space is {free_pct:.2f}% "
            f"({usage.free / 1e9:.2f} GB), required > {min_free_pct:.2f}%"
        )
    return free_pct, usage.free


def http_get_bytes(
    url: str,
    ctx: ssl.SSLContext | None = None,
    timeout: int = 30,
    contexts: list[tuple[str, ssl.SSLContext]] | None = None,
) -> bytes:
    if contexts is not None:
        candidates = contexts
    elif ctx is not None:
        candidates = [("provided", ctx)]
    else:
        candidates = make_ssl_contexts()

    last_ssl_exc: BaseException | None = None
    tried_labels: list[str] = []
    for label, candidate_ctx in candidates:
        tried_labels.append(label)
        req = urllib.request.Request(url, headers={"User-Agent": "native-milp-curator/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=candidate_ctx) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                return resp.read()
        except (urllib.error.URLError, ssl.SSLError) as exc:
            if _is_ssl_error(exc):
                last_ssl_exc = exc
                continue
            raise

    tried = ", ".join(tried_labels)
    raise SslCertificateError(
        f"SSL certificate verification failed for {url} (tried CA stores: {tried}): {last_ssl_exc}\n"
        "How to fix:\n"
        "  1. Run with certifi bundled via uv:\n"
        "       uv run --no-project --with certifi python bench/fetch_miplib.py\n"
        "     (or `uv run bench/fetch_miplib.py`, which installs certifi from PEP 723 metadata)\n"
        "  2. Or set SSL_CERT_FILE to a valid PEM CA bundle:\n"
        "       SSL_CERT_FILE=/path/to/cacert.pem uv run --no-project python bench/fetch_miplib.py\n"
        "  3. To verify only the 10 git-tracked synthetic MPS models offline:\n"
        "       uv run --no-project python bench/fetch_miplib.py --verify-only --synthetic-only"
    ) from last_ssl_exc


def parse_solu(text: str) -> dict[str, tuple[str, float | None]]:
    out: dict[str, tuple[str, float | None]] = {}
    status_map = {
        "=opt=": "optimal",
        "=best=": "best_known",
        "=inf=": "infeasible",
        "=unbd=": "unbounded",
        "=unkn=": "unknown",
    }
    for raw in text.splitlines():
        parts = raw.split()
        if len(parts) < 2:
            continue
        tag = parts[0]
        name = parts[1]
        status = status_map.get(tag, tag.strip("="))
        obj = float(parts[2]) if len(parts) >= 3 else None
        out[name] = (status, obj)
    return out


def parse_collection_tags(html: str) -> dict[str, list[str]]:
    tags_by_name: dict[str, list[str]] = {}
    m = re.search(r"<table.*?</table>", html, re.S)
    if not m:
        return tags_by_name
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(0), re.S)[1:]
    for row in rows:
        tds = [re.sub(r"<[^>]+>", " ", td).strip() for td in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if len(tds) < 12:
            continue
        name = tds[0]
        tags = sorted(set(t.strip() for t in tds[11].split() if t.strip()))
        tags_by_name[name] = tags
    return tags_by_name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_mps_file(path: Path) -> dict[str, Any]:
    """Decompress (if .gz), verify non-empty valid MPS, and count rows/cols/nnz/sense."""
    is_gz = path.suffix == ".gz"
    if is_gz:
        raw_head = path.read_bytes()[:2]
        if raw_head != b"\x1f\x8b":
            raise ValueError(f"{path} does not have gzip magic header")
        opener = lambda p: gzip.open(p, "rt", encoding="utf-8", errors="replace")
    else:
        opener = lambda p: p.open("rt", encoding="utf-8", errors="replace")

    section = ""
    sense = "min"
    saw_name = False
    saw_endata = False
    n_lines = 0

    constraint_rows: set[str] = set()
    cols: dict[str, int] = {}
    # Accumulate matrix entries per (col_idx, row_name) to handle duplicate MPS entries accurately.
    col_entries: dict[str, float] = {}
    current_col: str | None = None
    nnz_total = 0

    def flush_col() -> None:
        nonlocal nnz_total
        if col_entries:
            for val in col_entries.values():
                if val != 0.0:
                    nnz_total += 1
            col_entries.clear()

    with opener(path) as f:
        for line in f:
            n_lines += 1
            if not line or line[0] == "*":
                continue
            stripped = line.strip()
            if not stripped:
                continue
            if not line[0].isspace():
                flush_col()
                current_col = None
                tokens = stripped.split()
                head = tokens[0].upper()
                if head == "NAME":
                    saw_name = True
                    section = "NAME"
                elif head == "OBJSENSE":
                    section = "OBJSENSE"
                    if len(tokens) >= 2 and tokens[1].upper().startswith("MAX"):
                        sense = "max"
                elif head == "ENDATA":
                    saw_endata = True
                    section = "ENDATA"
                    break
                else:
                    section = head
                continue

            if section == "OBJSENSE":
                if stripped.upper().startswith("MAX"):
                    sense = "max"
                elif stripped.upper().startswith("MIN"):
                    sense = "min"
            elif section == "ROWS":
                tokens = stripped.split()
                if len(tokens) >= 2:
                    rtype = tokens[0].upper()
                    rname = tokens[1]
                    if rtype in ("L", "G", "E"):
                        constraint_rows.add(rname)
            elif section == "COLUMNS":
                tokens = stripped.split()
                if len(tokens) >= 3 and tokens[1] == "'MARKER'":
                    continue
                if len(tokens) < 3:
                    continue
                cname = tokens[0]
                if cname != current_col:
                    flush_col()
                    current_col = cname
                    if cname not in cols:
                        cols[cname] = len(cols)
                # Process 1 or 2 (row, val) pairs per line.
                i = 1
                while i + 1 < len(tokens):
                    rname = tokens[i]
                    val = float(tokens[i + 1])
                    if rname in constraint_rows:
                        col_entries[rname] = col_entries.get(rname, 0.0) + val
                    i += 2

    flush_col()
    if n_lines == 0 or not saw_name or not saw_endata:
        raise ValueError(
            f"Invalid MPS structure in {path}: lines={n_lines}, saw_name={saw_name}, saw_endata={saw_endata}"
        )

    return {
        "sense": sense,
        "rows": len(constraint_rows),
        "cols": len(cols),
        "nnz": nnz_total,
    }


def download_instance(
    name: str,
    dest: Path,
    contexts: list[tuple[str, ssl.SSLContext]],
    force: bool = False,
) -> tuple[str, int, str]:
    url = INSTANCE_URL_TEMPLATE.format(name=name)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return (name, dest.stat().st_size, "cached")
    data = http_get_bytes(url, contexts=contexts, timeout=45)
    if len(data) < 20 or data[:2] != b"\x1f\x8b":
        raise RuntimeError(f"Downloaded payload for {name} from {url} is not valid gzip")
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dest)
    return (name, len(data), "downloaded")


def verify_existing_manifest(repo_root: Path, manifest_path: Path, synthetic_only: bool = False) -> int:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    instances = data["instances"] if isinstance(data, dict) else data
    if synthetic_only:
        instances = [e for e in instances if e.get("tier") == "synthetic"]
    failures = 0
    missing_miplib = 0
    for entry in instances:
        rel_path = entry["path"]
        p = repo_root / rel_path
        if not p.exists() or p.stat().st_size == 0:
            print(f"FAIL missing/empty: {entry['name']} -> {rel_path}")
            failures += 1
            if entry.get("tier") != "synthetic":
                missing_miplib += 1
            continue
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            print(f"FAIL sha256 mismatch: {entry['name']} expected={entry['sha256']} actual={actual_sha}")
            failures += 1
            continue
        try:
            dims = inspect_mps_file(p)
        except Exception as exc:
            print(f"FAIL decompress/parse: {entry['name']} -> {exc}")
            failures += 1
            continue
        if (dims["rows"], dims["cols"], dims["nnz"]) != (entry["rows"], entry["cols"], entry["nnz"]):
            print(
                f"FAIL dims mismatch: {entry['name']} manifest=({entry['rows']},{entry['cols']},{entry['nnz']}) "
                f"parsed=({dims['rows']},{dims['cols']},{dims['nnz']})"
            )
            failures += 1
    if failures:
        print(f"Verification FAILED: {failures} / {len(instances)} instances failed.")
        if missing_miplib > 0 and not synthetic_only:
            print(
                "Hint: run `uv run --no-project --with certifi python bench/fetch_miplib.py` to download "
                "MIPLIB 2017 instances, or pass `--synthetic-only` to verify only the 10 tracked synthetic models."
            )
        return 1
    scope = "synthetic" if synthetic_only else "all"
    print(f"Verification PASSED: {scope} {len(instances)} instances verified (gzip/MPS, SHA256, dims).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and verify curated MIPLIB 2017 benchmark suite.")
    parser.add_argument("--verify-only", action="store_true", help="Verify bench/instances.json and files without downloading.")
    parser.add_argument(
        "--synthetic-only",
        action="store_true",
        help="With --verify-only, verify only the 10 git-tracked synthetic .mps models (no MIPLIB download required).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing .mps.gz files.")
    parser.add_argument("--min-free-pct", type=float, default=5.0, help="Minimum free disk percent required before downloading.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent HTTP download workers.")
    args = parser.parse_args()

    bench_dir = Path(__file__).resolve().parent
    repo_root = bench_dir.parent
    miplib_dir = bench_dir / "miplib"
    synthetic_dir = miplib_dir / "synthetic"
    manifest_path = bench_dir / "instances.json"

    if args.verify_only:
        return verify_existing_manifest(repo_root, manifest_path, synthetic_only=args.synthetic_only)

    # Confirm all 10 git-tracked synthetic MPS files exist before downloading MIPLIB 2017.
    missing_syn = [
        synthetic_dir / sspec["filename"]
        for sspec in SYNTHETIC_SPECS
        if not (synthetic_dir / sspec["filename"]).is_file()
    ]
    if missing_syn:
        print(
            f"ERROR: missing {len(missing_syn)} tracked synthetic MPS file(s) under {synthetic_dir}: "
            + ", ".join(p.name for p in missing_syn),
            file=sys.stderr,
        )
        return 1

    miplib_dir.mkdir(parents=True, exist_ok=True)
    free_pct, free_bytes = check_disk_space(miplib_dir, min_free_pct=args.min_free_pct)
    print(f"Disk check OK: {free_pct:.2f}% free ({free_bytes / 1e9:.2f} GB) > {args.min_free_pct:.1f}%")

    contexts = make_ssl_contexts()
    print(f"Fetching official MIPLIB 2017 metadata from {SOLU_URL} ...")
    try:
        solu_text = http_get_bytes(SOLU_URL, contexts=contexts).decode("utf-8", errors="replace")
        solu_map = parse_solu(solu_text)
        bench_text = http_get_bytes(BENCHMARK_URL, contexts=contexts).decode("utf-8", errors="replace")
        bench_set = {line.strip().replace(".mps.gz", "") for line in bench_text.splitlines() if line.strip()}
        coll_html = http_get_bytes(COLLECTION_HTML_URL, contexts=contexts).decode("utf-8", errors="replace")
        tags_map = parse_collection_tags(coll_html)
        print(f"Loaded {len(solu_map)} .solu entries, {len(bench_set)} benchmark names, {len(tags_map)} tag entries.")

        # Verify all curated names exist in official MIPLIB 2017 .solu
        for spec in CURATED_MIPLIB:
            if spec["name"] not in solu_map:
                raise RuntimeError(f"Curated instance {spec['name']} missing from {SOLU_URL}")

        # Download all curated .mps.gz files
        print(f"Downloading {len(CURATED_MIPLIB)} MIPLIB 2017 .mps.gz instances ...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [
                pool.submit(
                    download_instance,
                    spec["name"],
                    miplib_dir / f"{spec['name']}.mps.gz",
                    contexts,
                    args.force,
                )
                for spec in CURATED_MIPLIB
            ]
            dl_results = [f.result() for f in futs]
    except SslCertificateError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    total_bytes = sum(r[1] for r in dl_results)
    n_new = sum(1 for r in dl_results if r[2] == "downloaded")
    print(f"Ready: {len(dl_results)} .mps.gz files ({total_bytes / 1e6:.2f} MB total, {n_new} newly downloaded).")

    # Build manifest entries (synthetic first, then tier1, tier2, tier3)
    entries: list[dict[str, Any]] = []

    for sspec in SYNTHETIC_SPECS:
        p = synthetic_dir / sspec["filename"]
        if not p.exists():
            raise FileNotFoundError(f"Missing synthetic MPS file: {p}")
        dims = inspect_mps_file(p)
        entries.append(
            {
                "name": sspec["name"],
                "path": p.relative_to(repo_root).as_posix(),
                "tier": "synthetic",
                "miplib_set": "synthetic",
                "sense": dims["sense"],
                "rows": dims["rows"],
                "cols": dims["cols"],
                "nnz": dims["nnz"],
                "ref_status": sspec["ref_status"],
                "ref_obj": sspec["ref_obj"],
                "tags": sspec["tags"],
                "description": sspec["description"],
                "source_url": f"local://bench/miplib/synthetic/{sspec['filename']}",
                "sha256": sha256_file(p),
            }
        )

    for mspec in CURATED_MIPLIB:
        name = mspec["name"]
        p = miplib_dir / f"{name}.mps.gz"
        dims = inspect_mps_file(p)
        ref_status, ref_obj = solu_map[name]
        miplib_set = "benchmark" if name in bench_set else "collection"
        entries.append(
            {
                "name": name,
                "path": p.relative_to(repo_root).as_posix(),
                "tier": mspec["tier"],
                "miplib_set": miplib_set,
                "sense": dims["sense"],
                "rows": dims["rows"],
                "cols": dims["cols"],
                "nnz": dims["nnz"],
                "ref_status": ref_status,
                "ref_obj": ref_obj,
                "tags": tags_map.get(name, []),
                "description": mspec["description"],
                "source_url": INSTANCE_URL_TEMPLATE.format(name=name),
                "sha256": sha256_file(p),
            }
        )

    counts = {
        "total": len(entries),
        "synthetic": sum(1 for e in entries if e["tier"] == "synthetic"),
        "tier1": sum(1 for e in entries if e["tier"] == "tier1"),
        "tier2": sum(1 for e in entries if e["tier"] == "tier2"),
        "tier3": sum(1 for e in entries if e["tier"] == "tier3"),
    }

    manifest = {
        "schema_version": 1,
        "miplib_solu_url": SOLU_URL,
        "miplib_benchmark_url": BENCHMARK_URL,
        "counts": counts,
        "instances": entries,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({counts}).")

    # Post-download disk check
    free_pct_after, free_bytes_after = check_disk_space(miplib_dir, min_free_pct=args.min_free_pct)
    print(f"Post-download disk check OK: {free_pct_after:.2f}% free ({free_bytes_after / 1e9:.2f} GB).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
