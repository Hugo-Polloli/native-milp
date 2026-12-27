# native-milp 1.0.0

Pure-Rust, zero-dependency Mixed-Integer Linear Programming (MILP) and Linear Programming (LP) solver with runtime-dispatched AVX-512F+FMA / AVX2+FMA SIMD kernels and multi-threaded work-stealing Branch-and-Cut.

**License:** PolyForm Noncommercial License 1.0.0 (source-available, noncommercial; not OSI open-source; commercial use requires a separate license; open an issue on the repository to inquire). `native-milp` is an independent project and is not affiliated with, endorsed by, or derived from HiGHS, Gurobi, SCIP, or MIPLIB.

**Authorship:** The solver, presolve, simplex/barrier engines, cutting planes, heuristics, tests, benchmark harness, and documentation were written by AI coding agents under Hugo Polloli's direction. No code was written by hand, and there is no independent external reproduction yet.

**Benchmark provenance:** The sealed 50-instance runs (`bench/results/final_v1_0_{syn,tier1,tier2,tier3}.csv`) were executed interleaved per instance against `HiGHS 1.16.1` on 8 physical Zen 5 cores (`0x5555`) in a quiet-box verified session (`quiet_verified = true`, `pinned_physical_8c = true`, completed `2026-12-27T08:09:32` local in `bench/results/bench_env.json`; `69/100` rows logged `clean` and `31/100` rows had transient peer contention, detailed in `BENCHMARK_REPORT.md`). The 39-instance held-out run (`bench/results/final_v1_0_holdout.csv`, `08:24-08:38` local) was executed in a separate follow-up session without a committed `bench_env` provenance file.

- **Zero external crate dependencies**: 25 workspace crates in `Cargo.lock` (all at version `1.0.0`), `0` external `source =` entries (`std` and `core::arch` only).
- **Toolchain**: Compiles cleanly with zero warnings (`RUSTFLAGS="-D warnings"`) on stable `rustc 1.100.0` (Windows 11 x86_64 MSVC).
- **Hardware target**: Engineered for AMD Ryzen 7 9800X3D (Zen 5 full-width 512-bit AVX-512, 8 physical cores / 16 threads, 96 MiB shared 3D V-Cache, 64 GiB DDR5-6000) with automatic runtime fallback to AVX2+FMA and scalar on any CPU.
- **Verification**: Every reported primal solution is independently checked against the original `.mps` / `.mps.gz` formulation by an external Python float64 verifier (`bench/verify.py`). On the sealed v1.0.0 50-instance (100-run) suite, `85/85` native primal solutions passed (`0` failures, `0` dual-bound overshoots, `max_opt_gap = 9.999e-5 <= 1e-4`, max bound/int/obj violation `0.00e+00`, max row violation `9.31e-10`). On the separate 39-instance held-out MIPLIB 2017 suite (`final_v1_0_holdout.csv`), `36/36` returned primal solutions passed `bench/verify.py` (max row violation `5.24e-08`), with two known v1.0 limitations explicitly disclosed below (`control30-3-2-3`, where the dual bound exceeds a reference that is only feasible within tolerance [`9.2e-6` integrality violation], unresolved; and an intermittent wall-clock deadline overshoot on `ns1952667`).

---

## Architecture Overview

`native-milp 1.0.0` decomposes the MILP pipeline across 25 pure-Rust workspace crates organized into Core + Pods A through F:

```text
  [.mps / .mps.gz / .lp]
            |
      nm-mps (Pod F: RFC 1951/1952 gzip + MPS/LP parser)
            |
      nm-root (Pod E: root orchestrator)
        |-- Pod A: nm-presolve -> nm-probing -> nm-presolve-ext (fixed-point + UndoStack)
        |-- Pod E: nm-symmetry (1-WL automorphisms, orbitope cuts, orbital fixing)
        |-- Pod B: nm-simplex-dual | nm-barrier (+ crossover) backed by nm-lu + nm-simd
        |-- Pod C: nm-cuts-gmi (GMI, c-MIR) + nm-cuts-comb (Cover, Clique, {0,1/2}, CutPool)
        |          + nm-cuts-adv (k-row Flow Cover, Implied Bound, Strong CG)
        |-- Pod D: nm-heur-fast (Rounding, Diving, FP 2.0) + nm-heur-adv (Undercover, Local Search)
            |
      native-milp (Pod F: cascading root RCF restarts, LNS polish, postsolve + Neumaier LP polish)
        |-- Pod D: nm-lns-bridge + nm-heur-lns (RINS, DINS, Crossover, Local Branching)
        |-- Pod E: nm-restart (harvesting + UndoChain) -> nm-bb-tree (8C work-stealing)
        |          -> nm-node (per-worker B&C) + nm-branching + nm-conflict (1-UIP / Farkas CDCL)
            |
      [Verified Solution JSON / .sol + Telemetry JSON]
```

### Workspace Crate Map (25 Crates)

| Pod | Crate | Role and Core Algorithms |
| --- | --- | --- |
| Core | `nm-core` | Canonical IR (`LpProblem`, `MipProblem`), `u32`-indexed CSC/CSR, stamp-cleared `IndexedVec`, `Basis`, `Cut`, `UndoStack`, `Xoshiro256PlusPlus`, tolerances. |
| Pod A | `nm-presolve` | Algebraic presolve (empty/singleton rows & cols, fixed vars, doubleton eq, parallel merge, dual fixing, forcing/redundant) with exact `UndoStack`. |
| Pod A | `nm-presolve-ext` | Extended fixed-point presolve: binary equivalence aggregation, clique merging, implicit-integer detection, and two-row sparsification. |
| Pod A | `nm-probing` | Variable probing, implication graph (Tarjan SCC), clique table, lifted VUB/VLB extraction, and Ruiz / geometric power-of-two scaling. |
| Pod B | `nm-simd` | Runtime `OnceLock` AVX-512F+FMA / AVX2+FMA / scalar kernels: pricing scan, Harris ratio test, DSE/Devex updates, 8x24 ZMM `dgemm`/`dsyrk`/Cholesky. |
| Pod B | `nm-lu` | Hyper-sparse simplex basis LU: Markowitz + threshold partial pivoting, Gilbert-Peierls DFS FTRAN/BTRAN, O(1) `OrderLink` Forrest-Tomlin updates, 0 hot allocs. |
| Pod B | `nm-simplex-dual` | Hyper-sparse two-phase dual revised simplex: adaptive DSE/Devex, AVX-512 bucket-BFRT, L1D CSC / branchless CSR PRICE, lazy warm cleanup, `BasisWithWeights`, incremental cut CSC, Farkas rays. |
| Pod B | `nm-simplex-primal` | Two-phase primal revised simplex: Devex + partial pricing, bound-to-bound flips, Beale anti-cycling, primal ray extraction. |
| Pod B | `nm-barrier` | Mehrotra predictor-corrector interior-point solver: AMD ordering, dense-column Woodbury/Schur split, supernodal AVX-512 Cholesky, adaptive proximal regularization, basis crossover (runs single-threaded in the MILP CLI). |
| Pod C | `nm-cuts-gmi` | Gomory Mixed-Integer (GMI) from simplex tableau rows and single/multi-row complemented MIR (c-MIR) with conservative bound-compensated hygiene. |
| Pod C | `nm-cuts-comb` | Lifted knapsack cover cuts, clique cuts, bit-packed GF(2) zero-half (`{0, 1/2}`) cuts, and orthogonality/activity-aging `CutPool`. |
| Pod C | `nm-cuts-adv` | Multi-node (`k <= 6`) VUB-arc Generalized Flow Cover cuts, Implied Bound / probing cuts, and Strong Chvatal-Gomory cuts. |
| Pod D | `nm-heur-fast` | Lock/ZI rounding, propagation-guided multi-strategy diving, Feasibility Pump 2.0, and Neumaier-compensated exact primal verifier. |
| Pod D | `nm-heur-adv` | Undercover, clique-guided rounding, local search, and primal polishing heuristics. |
| Pod D | `nm-heur-lns` | RINS, DINS, Crossover, Local Branching, Mutation, adaptive bandit scheduler, and concurrent `SharedSolutionPool`. |
| Pod D | `nm-lns-bridge` | Bridges `nm-heur-lns` sub-MIPs onto `nm-bb-tree` / `nm-node` for post-root and periodic in-tree LNS polishing. |
| Pod E | `nm-branching` | Reliability pseudocost branching, strong branching with side-effect domain reductions, `BoundTrailStore`, hybrid plunging / best-bound node selection. |
| Pod E | `nm-conflict` | CDCL-style MILP conflict analysis: 1-UIP backward resolution, Farkas dual-ray analysis, 2-watched-literal clause store, VSIDS, domain propagator. |
| Pod E | `nm-symmetry` | Edge-colored bipartite automorphism detection (1-WL Hopcroft refinement), Kaibel-Pfetsch orbitope cuts, and Ostrowski dynamic orbital fixing. |
| Pod E | `nm-bb-tree` | Parallel work-stealing Branch-and-Bound engine with L3 V-Cache worker sizing, adaptive best-bound switch, parallel queue drop, and hybrid spin-park. |
| Pod E | `nm-node` | Thread-local Branch-and-Cut evaluator (`BcNodeEvaluator`): global sync, propagation, orbital fixing, warm dual simplex, Farkas conflicts, local cuts, strong branching. |
| Pod E | `nm-root` | Root-node orchestrator: multi-stage presolve, probing, symmetry, adaptive Dual/Barrier LP, progress-gated cut loop with active purging, root RCF, heuristics. |
| Pod E | `nm-restart` | Global bound/cut/clause harvesting, pilot-and-restart controller, and composed `UndoChain` re-presolve manager. |
| Pod F | `nm-mps` | Pure-Rust RFC 1951/1952 DEFLATE+gzip decoder (slicing-by-8 CRC32), free/fixed MIPLIB 2017 MPS parser, and CPLEX `.lp` parser. |
| Pod F | `native-milp` | Unified solver library (`NativeMilpSolver`, 5 `--profile` modes, cascading root RCF restarts, original-space Neumaier LP polish) and CLI binary. |

---

## Build and Test

Build the optimized release CLI binary (`target/release/native-milp.exe`):

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo build --release --bin native-milp
```

Run the full release workspace test suite on a fresh clone (all 25 crates, no pre-downloaded MIPLIB 2017 instances required; tests requiring downloaded MIPLIB 2017 `.mps.gz` files or timing-sensitive microbenchmarks are gated with `#[ignore]`):

```powershell
$env:RUSTFLAGS = "-D warnings"
cargo test --workspace --release
```

### Fetching MIPLIB 2017 Benchmark Instances

The 10 hand-written synthetic `.mps` models are tracked directly in git under `bench/miplib/synthetic/` and can be verified offline with `--verify-only --synthetic-only`. The 40 curated MIPLIB 2017 `.mps.gz` instances are not vendored in git; download and verify them against `bench/instances.json` (SHA256 + row/col/nnz dimensions) with:

```powershell
uv run --no-project python bench/fetch_miplib.py          # or: uv run bench/fetch_miplib.py (uses PEP 723 certifi dep)
uv run --no-project python bench/fetch_miplib.py --verify-only
uv run --no-project python bench/fetch_miplib.py --verify-only --synthetic-only
```

Run the external verifier self-tests (14 unit and CLI checks):

```powershell
uv run --no-project --with numpy --with scipy python bench/test_verify.py
```

---

## CLI Usage

```text
native-milp <INPUT.(mps|mps.gz|lp|lp.gz)> [OPTIONS]
```

Key options:

| Flag | Description | Default |
| --- | --- | --- |
| `-t, --threads <N>` | Worker threads (`0` = auto up to 8 physical cores) | `0` |
| `--time-limit <SEC>` | Wall-clock time limit in seconds | none |
| `--node-limit <N>` | Maximum Branch-and-Bound nodes | none |
| `--mip-rel-gap <FLOAT>` | Relative optimality gap tolerance | `1e-4` |
| `--mip-abs-gap <FLOAT>` | Absolute optimality gap tolerance | `1e-6` |
| `--profile <NAME>` | `default`, `cuts-heavy`, `heur-heavy`, `fast-tree`, `barrier-root` | `default` |
| `--seed <U64>` | Deterministic PRNG seed | `20261226` |
| `--sol-out <PATH>` | Write primal solution to `.json` or `.sol` | none |
| `--json-out <PATH>` | Write JSON summary + stage telemetry to file | none |
| `--json` | Print JSON summary + telemetry to stdout | off |
| `-q, --quiet` / `-v, --verbose` | Suppress stdout summary / enable progress log | off |

- **Unsupported MPS extensions & infeasibility handling**: Unsupported MPS sections (`SOS`, `INDICATORS`, `QUADOBJ`, `QMATRIX`, `LAZYCONS`, `USERCUTS`) and semi-continuous bounds (`SC`) return a parse error (CLI exit code `1`) rather than being silently ignored. Crossed bounds (`lb > ub`) and empty integer domains return status `Infeasible` (CLI exit code `0`).

Example solve + external independent verification:

```powershell
target\release\native-milp.exe bench\miplib\p0201.mps.gz `
  --threads 8 --time-limit 15 --mip-rel-gap 1e-4 `
  --sol-out p0201_sol.json --json

uv run --no-project --with numpy --with scipy python bench/verify.py `
  bench/miplib/p0201.mps.gz p0201_sol.json --ref-obj 7615 --ref-status optimal
```

Reproduce the full 50-instance sealed benchmark or a single tier head-to-head against HiGHS (`highspy`):

```powershell
uv run --no-project --with highspy --with numpy python bench/run_sealed_v1_0.py

uv run --no-project --with highspy --with numpy python bench/run_bench.py `
  --solver both --native-bin target/release/native-milp.exe `
  --tier 1 --threads 1,8 --time-limit 15 --verify-highs `
  --out bench/results/repro_tier1.csv
```

---

## Sealed v1.0.0 Benchmark Summary (vs HiGHS 1.16.1)

All 50-instance numbers below are computed directly from the sealed CSVs (`bench/results/final_v1_0_syn.csv`, `final_v1_0_tier1.csv`, `final_v1_0_tier2.csv`, `final_v1_0_tier3.csv`) covered by `bench/results/bench_env.json` (`quiet_verified = true`, `pinned_physical_8c = true`, completed `08:09` local) on `AMD Ryzen 7 9800X3D` (8C/16T, 96 MiB L3, Windows 11, `rustc 1.100.0`). Both solvers ran strictly interleaved back-to-back per instance, pinned to the 8 physical cores (`0x5555`) via `cpu_lock.py --pin-physical`, with every feasible solution verified externally by `bench/verify.py`. Note that `31/100` rows in the 50-instance suite had transient peer contention (`69/100` `clean`; full per-tier breakdown in `BENCHMARK_REPORT.md` Section 1.3). The separate 39-instance held-out suite (`bench/results/final_v1_0_holdout.csv`, `08:24-08:38` local) ran in a follow-up session without a committed `bench_env` provenance file.

**Methodology disclosures:**
- **HiGHS 1.16.1 configuration (`bench/run_highs.py`)**: `threads=1` runs with `parallel="off"`; `threads=8` (50-instance suite) and `threads=4` (held-out suite) run with `parallel="on"`. Both solvers use `mip_rel_gap=1e-4`, `mip_abs_gap=1e-6`, and fixed seeds (`random_seed=0` for HiGHS, `--seed 20261226` for `native-milp`).
- **Short time limits (10-15s vs 1-2h MIPLIB standard)**: Standard MIPLIB 2017 benchmarks use 1-2 hour (`3,600s-7,200s`) time limits. Our 10-15s short-horizon limits emphasize presolve, root cuts, primal heuristics, and early B&B throughput and do not extrapolate directly to 1-2h solve counts.
- **Dev-set tuning vs held-out evaluation**: The 40 MIPLIB 2017 instances in `bench/instances.json` served as our iterative development and tuning suite across Waves 1-4. To measure out-of-sample generalization outside the tuning set, a separate **39-instance held-out MIPLIB 2017 suite** (and its first-33 slice, none present in `bench/instances.json`) is reported immediately below.

### 50-Instance Development & Synthetic Suite (`1T` & `8T`, `quiet_verified = true`)

| Suite (Time Limit) | Threads | HiGHS 1.16.1 Solved | HiGHS SGM(1s) / SGM(10s) | native-milp 1.0 Solved | Native SGM(1s) / SGM(10s) | Speedup SGM(1s) / SGM(10s) | External Verifier | Max Row Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic (10, 15s) | 1 | 10/10 | 0.002s / 0.002s | 10/10 | 0.007s / 0.007s | 0.32x / 0.32x | 7/7 PASS | 0.00e+00 |
| Synthetic (10, 15s) | 8 | 10/10 | 0.002s / 0.002s | 10/10 | 0.007s / 0.007s | 0.29x / 0.29x | 7/7 PASS | 0.00e+00 |
| Tier 1 MIPLIB (15, 15s) | 1 | 15/15 | 0.213s / 0.244s | 15/15 | 0.157s / 0.178s | 1.36x / 1.37x | 15/15 PASS | 3.30e-11 |
| Tier 1 MIPLIB (15, 15s) | 8 | 15/15 | 0.289s / 0.410s | 15/15 | 0.179s / 0.204s | 1.62x / 2.01x | 15/15 PASS | 5.00e-10 |
| Tier 2 MIPLIB (15, 15s) | 1 | 2/15 | 14.877s / 14.878s | 1/15 | 14.417s / 14.474s | 1.03x / 1.03x | 15/15 PASS | 2.27e-13 |
| Tier 2 MIPLIB (15, 15s) | 8 | 3/15 | 13.651s / 13.808s | 7/15 | 9.259s / 10.066s | 1.47x / 1.37x | 15/15 PASS | 2.06e-13 |
| Tier 3 MIPLIB (10, 10s) | 1 | 2/10 | 6.421s / 7.612s | 2/10 | 6.272s / 7.552s | 1.02x / 1.01x | 6/6 PASS | 9.31e-10 |
| Tier 3 MIPLIB (10, 10s) | 8 | 2/10 | 6.214s / 7.532s | 3/10 | 5.854s / 7.171s | 1.06x / 1.05x | 5/5 PASS | 4.66e-10 |
| **MIPLIB 40 (T1+T2+T3)** | **1** | **19/40** | **4.005s / 6.361s** | **18/40** | **3.837s / 6.208s** | **1.04x / 1.02x** | **36/36 PASS** | **9.31e-10** |
| **MIPLIB 40 (T1+T2+T3)** | **8** | **20/40** | **3.933s / 6.172s** | **25/40** | **3.120s / 4.976s** | **1.26x / 1.24x** | **35/35 PASS** | **5.00e-10** |
| All 50 (Syn + MIPLIB) | 1 | 29/50 | 2.628s / 4.827s | 28/50 | 2.534s / 4.718s | 1.04x / 1.02x | 43/43 PASS | 9.31e-10 |
| All 50 (Syn + MIPLIB) | 8 | 30/50 | 2.586s / 4.690s | 35/50 | 2.109s / 3.816s | 1.23x / 1.23x | 42/42 PASS | 5.00e-10 |

- **Synthetic caveat**: `bench/run_bench.py` measures CLI subprocess wall time for `native-milp.exe` (`5.92-9.63 ms` 1T, `6.26-8.38 ms` 8T) against in-process `highspy`. Internal solve times for `native-milp` on Synthetic 1T are `0.17 ms` to `1.25 ms`.

### Held-Out MIPLIB 2017 Evaluation (`4T`, `10s` Time Limit, `bench/results/final_v1_0_holdout.csv`)

39 additional MIPLIB 2017 instances drawn from a hand-written candidate list (`bench/audit_scripts/holdout.py`, `<= 1.5 MB` compressed, zero overlap with `bench/instances.json`, checked against official `.solu` references; HiGHS ran with `threads=4, parallel="on"`). Executed in a separate follow-up session (`08:24-08:38` local; `36/39` rows `clean`, without a committed `bench_env` provenance file):

| Slice (Time Limit) | Threads | HiGHS 1.16.1 Solved | HiGHS SGM(1s) / SGM(10s) | native-milp 1.0 Solved | Native SGM(1s) / SGM(10s) | Speedup SGM(1s) / SGM(10s) | Primal Verifier | Max Row Viol | Soundness / Deadline Flags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Held-Out First 33 (10s) | 4 | 13/33 | 6.226s / 7.199s | 12/33 | 6.083s / 7.049s | 1.02x / 1.02x | 30/30 PASS | 5.24e-08 | 2 (see below) |
| **Held-Out All 39 (10s)** | **4** | **15/39** | **6.309s / 7.227s** | **13/39** | **6.247s / 7.204s** | **1.01x / 1.00x** | **36/36 PASS** | **5.24e-08** | **2 (see below)** |

- **Known v1.0.0 held-out limitations (transparent disclosure)**:
  1. `control30-3-2-3`: Ill-conditioned minimization model (`ref = -17.2566`, HiGHS `db = -5.93e6`); `native-milp` reported `dual_bound = -5.1227` at `122,882` nodes (`TimeLimit` at `10.13s`, `obj = 24.84`). The bound exceeds a reference that is only feasible within tolerance (`9.2e-6` integrality violation); unresolved.
  2. `ns1952667`: Intermittent wall-clock deadline overshoot (`native-milp` exceeded the `10s` limit and was killed by the `35s` subprocess guard at `35.02s`; HiGHS also overshot `10s` to `17.23s`).

For full per-instance results (all 40 dev MIPLIB 2017 instances and all 39 held-out MIPLIB 2017 instances), 9800X3D hardware roofline notes, verification audit details, and known limitations, see [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md). Additional design and historical development roofline notes live in [DESIGN.md](DESIGN.md), [docs/ROOFLINE_AND_HSL_NOTES.md](docs/ROOFLINE_AND_HSL_NOTES.md), [docs/GEN2_LU_ROOFLINE.md](docs/GEN2_LU_ROOFLINE.md), and [docs/GEN2_LP_ROOFLINE.md](docs/GEN2_LP_ROOFLINE.md).
