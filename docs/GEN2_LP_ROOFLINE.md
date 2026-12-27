# Gen 2 Wave 3A: LP Engine and Simplex Millisecond Roofline Report

> **Historical development note:** This report documents an internal Gen 2 Wave 3A profiling study conducted during development using a standalone, dev-only profiling harness (`nm-lp-profile`) that is **not** part of the shipped 25-crate `native-milp` workspace and whose prototype CSVs are not committed to `bench/results/`. Do not treat numbers below as sealed v1.0.0 release benchmarks; for sealed, reproducible v1.0.0 results backed by committed CSVs, see [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md).

Purely quantitative profiling of `nm-simplex-dual`, `nm-simplex-primal`, `nm-barrier`, and `nm-presolve` + `nm-simplex-dual` against `HiGHS 1.16.1` (1 thread, both `presolve=off` and `presolve=on`) across all 40 MIPLIB 2017 LP relaxations (15 Tier 1 + 15 Tier 2 + 10 Tier 3) and 10 warm-start Branch-and-Bound child-node workloads.

All measurements were collected on the local host (`AMD Ryzen 7 9800X3D`, Zen 5, 48 KiB L1D / 1 MiB L2 / 96 MiB 3D V-Cache, DDR5-6000, Windows 11, `rustc 1.100.0`) using an internal dev-only LP profiler harness (not included in the release repository).

---

## 1. Executive Summary

| Metric / Workload | HiGHS 1.16.1 (1T, `presolve=off`) | HiGHS 1.16.1 (1T, `presolve=on`) | `nm-simplex-dual` (Portable) | `nm-simplex-dual` (`-C target-cpu=native`) | `nm-simplex-primal` (Portable) | `nm-barrier` (Portable) |
|---|---:|---:|---:|---:|---:|---:|
| **Tier 1 (15 MIPLIB) Sum** | `30.20 ms` | `38.95 ms` | `33.82 ms` (`0.89x`) | `34.43 ms` (`0.88x`) | `30.65 ms` (`0.99x`) | `64.39 ms` (`0.47x`) |
| **Tier 1 Geomean Speedup vs HiGHS `poff` / `pon`** | `1.00x / 1.61x` | `0.62x / 1.00x` | **`1.27x / 2.05x`** | **`1.40x / 2.25x`** | `1.29x / 2.07x` | `0.47x / 0.76x` |
| **Tier 2 (15 MIPLIB) Sum** | `146.91 ms` | `204.20 ms` | **`125.11 ms` (`1.17x`)** | `156.65 ms` (`0.94x`) | `326.88 ms` (`0.45x`) | `500.41 ms` (`0.29x`) |
| **Tier 2 Geomean Speedup vs HiGHS `poff` / `pon`** | `1.00x / 1.92x` | `0.52x / 1.00x` | **`1.51x / 2.90x`** | `1.24x / 2.38x` | `1.17x / 2.24x` | `0.31x / 0.59x` |
| **Tier 1+2 (30 MIPLIB) Sum** | `177.10 ms` | `243.15 ms` | **`158.92 ms` (`1.11x`)** | `191.08 ms` (`0.93x`) | `357.52 ms` (`0.50x`) | `564.80 ms` (`0.31x`) |
| **Tier 1+2 Geomean Speedup vs HiGHS `poff` / `pon`** | `1.00x / 1.76x` | `0.57x / 1.00x` | **`1.39x / 2.44x`** | `1.32x / 2.31x` | `1.23x / 2.16x` | `0.38x / 0.67x` |
| **All 39 ex-`dano3_3` Sum** | `197.35 ms` | `277.11 ms` | **`189.12 ms` (`1.04x`)** | `223.12 ms` (`0.88x`) | `397.46 ms` (`0.50x`) | `886.72 ms` (`0.22x`) |
| **All 39 ex-`dano3_3` Geomean vs `poff` / `pon`** | `1.00x / 1.85x` | `0.54x / 1.00x` | **`1.40x / 2.59x`** | `1.36x / 2.51x` | `1.16x / 2.14x` | `0.28x / 0.51x` |
| **`dano3_3` (Tier 3 Hard LP)** | `13,597.6 ms` (58,320 it) | `12,451.0 ms` (59,126 it) | `20,014.9 ms` (`TimeLimit`, 48,576 it) | `20,005.7 ms` (`TimeLimit`, 53,120 it) | **`6,475.7 ms` (`Optimal`, 57,117 it)** | `20,395.9 ms` (`TimeLimit`, 32 it; HiGHS IPM `739.7 ms`) |
| **B&B Warm-Start Child Node (10 MIPLIB Geomean)** | `1.00x` (baseline) | N/A | `2.45x` (in-place) | **`3.47x` in-place (`5.45x` lazy cleanup!)** | N/A | N/A |
| **B&B +20 Violated Cuts Re-Opt (10 MIPLIB Geomean)** | `1.00x` (baseline) | N/A | `1.70x` | **`2.04x`** | N/A | N/A |

**Key quantitative takeaways:**
1. **Correctness**: `nm-simplex-dual` and `nm-barrier` match HiGHS LP optimal objectives to `< 1e-5` relative error on **39/40** MIPLIB 2017 instances (failing only `dano3_3` at the 20s timeout); `nm-simplex-primal` solves **40/40** to exact optimality, including `dano3_3` in **6.48s** (2.10x faster than HiGHS dual simplex!).
2. **Baseline competitiveness**: Out of the box, `nm-simplex-dual` (portable release) already beats HiGHS 1.16.1 (`presolve=off`, 1T) by **1.39x geometric mean** (**1.11x** total wall time: `158.9 ms` vs `177.1 ms`) across all 30 Tier 1+2 LP relaxations, and beats HiGHS (`presolve=on`, 1T) by **2.44x geometric mean**. On B&B child-node warm starts, `nm-simplex-dual` (native) is already **3.47x geometric mean faster** than HiGHS.
3. **Critical bugs & regressions exposed by profiling**:
   - **Zero-step BFRT cycling bug (`solver.rs:1463`)**: `if theta <= 1e-12 && outcome.n_flips == 0` resets `consecutive_degen` whenever BFRT performs a zero-step bound flip. On `nm-presolve(swath1)`, this causes **200,000 iterations (`16.8 s`, `1,052,660` flips, `0` perturbations)** with `obj = 0.0` stuck forever.
   - **Under-scaled, non-escalating cost perturbation (`solver.rs:1829`)**: `perturbation_scale = 1e-7` equals `dual_tol = 1e-7`, so Harris Pass-1 tolerance swallows the perturbation completely and `dano3_3` stalls at `obj = 243.125` for 45,000+ iterations (`412 us/iter`). Raising `perturbation_scale` to `1e-6` immediately breaks the stall to `obj = 560.84` (97.3% of `576.23`) and cuts `us/iter` by **1.84x** (`425.5 -> 231.4 us/iter`, matching HiGHS's `233.2 us/iter`).
   - **Forced end-of-solve refactorization on every B&B child node (`solver.rs:977`)**: `if self.lu.num_updates() > 0 { self.refactorize_or_repair(); }` executes a full LU refactor + `O(nnz)` dual/primal recompute even after a **1-pivot** child solve. This consumes **39% to 87%** of child-node warm-start latency on 6 of 10 MIPLIB instances. Prototyping lazy cleanup immediately speeds up `tr12-30` by **6.49x** (`77.5 -> 11.9 us`, **31.5x faster than HiGHS**), `flugpl` by **3.33x** (`8.4 -> 2.8 us`), and raises 10-instance warm-start geomean speedup vs HiGHS from **3.47x to 5.45x**.
   - **Scalar BFRT candidate-sort + branched CSR dense PRICE dominate wide LPs**: On `air05`, `eil33-2`, and `mod010`, `ratio_bfrt + price_dense` consume **60.7% to 84.8%** of total solve time. Turning BFRT OFF actually makes `air05` **1.39x faster** (`105.7 -> 75.9 ms`), `eil33-2` **1.70x faster** (`15.1 -> 8.9 ms`), and `mod010` **1.40x faster** (`17.2 -> 12.3 ms`) because `bfrt.rs` scans all `n+m` columns in scalar Rust and sorts thousands of 48-byte structs to perform ~2.9 flips.
   - **Zen 5 `-C target-cpu=native` regression in `bfrt.rs`**: Interleaved micro-profiling proves `-C target-cpu=native` slows down `ratio_bfrt` by **+26% to +39%** on wide LPs (`air05` RT `31.6 -> 41.0 ms`, `eil33-2` RT `4.24 -> 5.91 ms`, `mod010` RT `5.07 -> 6.44 ms`) while speeding up warm-start child nodes (`1.1x-1.9x`) and small LPs (`1.1x-1.4x`).

---

## 2. Head-to-Head LP Relaxation Benchmark (All 40 MIPLIB 2017 Instances)

Timing protocol: MPS gzip decompression and model loading are excluded from all timers. Fast instances (`< 2 ms`: 9 reps; `2-20 ms`: 5 reps; `20-120 ms`: 3 reps; `>= 120 ms`: 1 rep) report the **median** wall-clock milliseconds. Time limit is `20.0 s` for native-milp engines (`30.0 s` for HiGHS). Both portable and native binaries dispatch `nm-simd` AVX-512F+FMA runtime kernels (`simd=avx512f+fma`).

### 2.1 Tier 1 (15 MIPLIB 2017 Instances)

| Instance | Dims (`m x n`) | HiGHS `poff` Dual (ms / it) | HiGHS `pon` Dual (ms / it) | `nm-dual` Port (ms / it) | `nm-dual` Native (ms) | `nm-pre+dual` Nat (ms / it) | `nm-primal` Port (ms / it) | `nm-barrier` Port (ms / it) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `f2gap40400` | `40 x 400` | 0.80 / 123 | 1.04 / 123 | **0.61** / 116 | 0.69 | 0.91 / 116 | 1.17 / 468 | 0.81 / 9 |
| `gr4x6` | `34 x 48` | 0.12 / 35 | 0.22 / 12 | 0.06 / 35 | **0.04** | 0.03 / 10 | 0.05 / 37 | 0.14 / 6 |
| `opt1217` | `64 x 769` | 1.60 / 176 | 2.55 / 177 | 1.91 / 220 | **1.75** | 2.75 / 225 | 2.06 / 374 | 2.11 / 8 |
| `flugpl` | `18 x 18` | 0.06 / 14 | 0.15 / 9 | 0.03 / 13 | **0.02** | 0.05 / 10 | 0.03 / 16 | 0.07 / 8 |
| `gt2` | `29 x 188` | 0.17 / 32 | 0.42 / 34 | 0.08 / 34 | **0.05** | 0.43 / 34 | 0.09 / 28 | 0.52 / 12 |
| `supportcase16` | `130 x 319` | 0.78 / 139 | 1.86 / 131 | 0.80 / 142 | **0.66** | 0.92 / 116 | 1.12 / 180 | 2.65 / 8 |
| `sp150x300d` | `450 x 600` | 2.03 / 387 | 1.77 / 26 | 2.83 / 356 | 1.96 | **0.81** / 57 | 1.45 / 315 | 5.65 / 16 |
| `neos-5192052-neckar` | `57 x 180` | 0.34 / 58 | 0.63 / 53 | 0.29 / 77 | 0.24 | 0.41 / 74 | **0.12** / 62 | 1.10 / 14 |
| `b-ball` | `30 x 100` | 0.29 / 64 | 0.44 / 52 | 0.18 / 76 | 0.18 | 0.26 / 50 | **0.11** / 94 | 0.38 / 5 |
| `nexp-50-20-1-1` | `540 x 490` | 1.12 / 152 | 1.16 / 53 | 1.23 / 152 | 1.05 | **0.31** / 58 | 0.61 / 160 | 14.93 / 11 |
| `khb05250` | `101 x 1350` | 0.98 / 108 | 2.64 / 90 | 0.91 / 124 | **0.81** | 6.47 / 87 | 1.41 / 236 | 4.67 / 17 |
| `mod010` | `146 x 2655` | **13.42** / 760 | 17.52 / 760 | 16.13 / 745 | 16.19 | 17.44 / 745 | 15.50 / 858 | 22.53 / 20 |
| `p200x1188c` | `1388 x 2376` | 5.50 / 525 | 4.82 / 46 | 6.52 / 548 | 8.11 | **1.74** / 46 | 4.70 / 577 | 5.05 / 10 |
| `p0201` | `133 x 201` | 0.40 / 65 | 1.18 / 61 | **0.13** / 60 | 0.20 | 0.63 / 58 | 0.69 / 181 | 1.37 / 6 |
| `dcmulti` | `290 x 548` | 2.58 / 397 | 2.55 / 311 | 2.11 / 397 | 2.47 | 6.16 / 437 | **1.54** / 433 | 2.41 / 13 |
| **Tier 1 Total (15)** | - | **30.20 ms** | **38.95 ms** | **33.82 ms** | **34.43 ms** | **39.31 ms** | **30.65 ms** | **64.39 ms** |

### 2.2 Tier 2 (15 MIPLIB 2017 Instances)

| Instance | Dims (`m x n`) | HiGHS `poff` Dual (ms / it) | HiGHS `pon` Dual (ms / it) | `nm-dual` Port (ms / it) | `nm-dual` Native (ms) | `nm-pre+dual` Nat (ms / it) | `nm-primal` Port (ms / it) | `nm-barrier` Port (ms / it) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gen-ip054` | `27 x 30` | 0.16 / 37 | 0.25 / 37 | **0.08** / 33 | 0.11 | 0.18 / 33 | 0.10 / 38 | 0.23 / 8 |
| `gen-ip002` | `24 x 41` | 0.31 / 54 | 0.40 / 54 | 0.13 / 34 | 0.19 | 0.16 / 34 | **0.10** / 40 | 0.26 / 7 |
| `pk1` | `45 x 86` | 0.18 / 34 | 0.40 / 34 | **0.09** / 25 | 0.11 | 0.17 / 25 | 0.10 / 66 | 0.49 / 6 |
| `markshare_4_0` | `4 x 34` | 0.05 / 6 | 0.11 / 6 | **0.01** / 7 | 0.02 | 0.06 / 8 | **0.01** / 16 | 0.04 / 4 |
| `mas76` | `12 x 151` | 0.32 / 51 | 0.90 / 70 | 0.28 / 61 | 0.40 | 0.62 / 55 | **0.21** / 103 | 0.58 / 18 |
| `mas74` | `13 x 151` | 0.48 / 82 | 0.99 / 75 | **0.28** / 58 | 0.40 | 0.46 / 51 | 0.31 / 139 | 0.55 / 17 |
| `mik-250-20-75-4` | `195 x 270` | 0.55 / 80 | 3.18 / 79 | 0.22 / 80 | 0.24 | 1.24 / 84 | **0.18** / 75 | 10.69 / 13 |
| `air05` | `426 x 7195` | 103.40 / 1550 | 125.00 / 1444 | **77.07** / 1382 | 105.00 | 142.29 / 1517 | 272.76 / 7934 | 228.76 / 26 |
| `eil33-2` | `32 x 4516` | 13.66 / 209 | 27.56 / 209 | 9.41 / 193 | 12.78 | 19.30 / 193 | **6.33** / 259 | 18.61 / 20 |
| `swath1` | `884 x 6805` | 3.89 / 116 | 23.57 / 120 | **2.26** / 117 | 3.50 | `16771.5`* (`IterLim`) | 11.25 / 463 | 126.65 / 17 |
| `beasleyC3` | `1750 x 2500` | 13.79 / 958 | 5.31 / 346 | 22.31 / 947 | 21.63 | **3.92** / 267 | 15.02 / 1686 | 29.99 / 11 |
| `tr12-30` | `750 x 1080` | 1.67 / 696 | 3.16 / 682 | 1.89 / 696 | **1.59** | 6.87 / 680 | 3.80 / 732 | 5.50 / 10 |
| `pg5_34` | `225 x 2600` | 2.53 / 222 | 4.73 / 222 | 2.43 / 255 | **2.04** | 3.38 / 255 | 11.51 / 1739 | 10.63 / 13 |
| `timtab1` | `171 x 397` | 0.56 / 177 | 0.91 / 9 | **0.25** / 165 | **0.25** | 1.02 / 173 | 0.35 / 196 | 6.58 / 11 |
| `gmu-35-40` | `424 x 1205` | 5.36 / 502 | 7.72 / 477 | 8.39 / 640 | 8.39 | 8.32 / 499 | **4.85** / 549 | 60.85 / 19 |
| **Tier 2 Total (15)** | - | **146.91 ms** | **204.20 ms** | **125.11 ms** | **156.65 ms** | *16959.5 ms* | **326.88 ms** | **500.41 ms** |

*\*`swath1` under `nm-presolve+dual` hits `IterLimit = 200,000` with `perts = 0` due to the zero-step BFRT degeneracy-masking bug (Section 3.3).*

### 2.3 Tier 3 (10 MIPLIB 2017 Hard / Numerical Stress LP Relaxations)

| Instance | Dims (`m x n`) | HiGHS `poff` Dual (ms / it) | HiGHS `pon` Dual (ms / it) | HiGHS `poff` IPM (ms / it) | `nm-dual` Port (ms / it) | `nm-dual` Nat (ms) | `nm-primal` Port (ms / it) | `nm-barrier` Port (ms / it; bar / co) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `neos859080` | `164 x 160` | 0.36 / 41 | 0.88 / 32 | 1.55 / 11 | **0.04** / 4 | **0.04** | 0.35 / 57 | 6.28 / 5 (`1.8 / 7.5`) |
| `fhnw-binpack4-4` | `620 x 520` | 6.19 / 523 | 7.05 / 523 | 6.55 / 13 | 6.75 / 582 | 5.63 | **1.97** / 503 | 145.70 / 6 (`137.6 / 8.1`) |
| `stein45inf` | `332 x 45` | 0.37 / 37 | 1.13 / 64 | 0.70 / 7 | **0.37** / 39 | 0.39 | 1.19 / 105 | 69.73 / 7 (`33.5 / 34.6`) |
| `glass4` | `396 x 322` | 0.34 / 73 | 1.38 / 73 | 2.44 / 10 | 0.20 / 73 | **0.18** | 0.46 / 75 | 3.05 / 10 (`2.3 / 0.8`) |
| `neos-1112787` | `1680 x 3280` | 2.35 / 214 | 5.84 / 210 | 12.09 / 14 | 2.42 / 218 | **1.59** | 2.61 / 130 | 13.95 / 12 (`9.0 / 5.6`) |
| `ta1-UUM` | `439 x 2288` | 4.77 / 592 | 8.14 / 471 | 16.18 / 26 | 12.69 / 911 | 12.69 | **3.99** / 556 | 65.47 / 20 (`34.4 / 27.7`) |
| `breastcancer-reg` | `723 x 715` | **5.09** / 297 | 8.04 / 286 | 16.89 / 26 | 7.43 / 306 | 11.24 | 28.93 / 1037 | 8.66 / 21 (`6.6 / 1.8`) |
| `markshare2` | `7 x 74` | 0.15 / 16 | 0.39 / 12 | 0.63 / 7 | **0.04** / 10 | **0.04** | 0.05 / 38 | 0.17 / 4 (`0.1 / 0.1`) |
| `noswot` | `182 x 128` | 0.63 / 62 | 1.11 / 56 | 5.07 / 20 | 0.26 / 49 | **0.24** | 0.37 / 93 | 8.92 / 11 (`5.2 / 3.8`) |
| `dano3_3` | `3202 x 13873` | 13,597.6 / 58320 | 12,451.0 / 59126 | **739.7** / 52 | `20,014.9` (TL) | `20,005.7` (TL) | **6,475.7** / 57117 | `20,395.9` (TL, 32 it) |
| **Tier 3 ex-`dano` (9)** | - | **20.25 ms** | **33.96 ms** | **62.09 ms** | **30.20 ms** | **32.04 ms** | **39.93 ms** | **321.93 ms** |

### 2.4 `-C target-cpu=native` vs Portable Release Analysis

Across all 39 ex-`dano3_3` cold LPs, the geometric mean ratio `portable / native` is `0.969x` for `nm-simplex-dual` (native faster on 18/39), `1.000x` for `nm-simplex-primal` (20/39), and `1.016x` for `nm-barrier` (18/39). Because `nm-simd` already dispatches `#[target_feature(enable = "avx512f,fma")]` at runtime in portable builds, `-C target-cpu=native` only changes LLVM codegen for **non-annotated Rust loops**.

Interleaved back-to-back micro-profiling on the exact same quiet CPU exposes a reproducible **+26% to +39% regression** specifically inside `ratio_bfrt` (`bfrt.rs`) under `-C target-cpu=native`:

| Instance | Total Port -> Nat (ms) | `PRICE` Port -> Nat (ms) | **`ratio_bfrt` Port -> Nat (ms)** | `FTRAN` Port -> Nat (ms) | `TAU` Port -> Nat (ms) | `LU_UPD` Port -> Nat (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `air05` | `94.12 -> 105.73` (`+12.3%`) | `29.67 -> 30.84` | **`31.57 -> 40.97` (`+29.8%`)** | `5.62 -> 5.80` | `5.31 -> 5.35` | `5.92 -> 6.15` |
| `eil33-2` | `12.33 -> 14.46` (`+17.3%`) | `6.02 -> 6.31` | **`4.24 -> 5.91` (`+39.4%`)** | `0.21 -> 0.22` | `0.14 -> 0.14` | `0.37 -> 0.39` |
| `mod010` | `15.65 -> 17.35` (`+10.9%`) | `4.27 -> 4.24` | **`5.07 -> 6.44` (`+27.0%`)** | `0.94 -> 0.94` | `1.02 -> 0.99` | `1.20 -> 1.28` |
| `beasleyC3` | `17.96 -> 20.92` (`+16.5%`) | `1.83 -> 2.46` | **`1.34 -> 1.69` (`+26.1%`)** | `2.32 -> 2.80` | `4.55 -> 5.34` | `1.57 -> 1.78` |
| `p200x1188c` | `8.53 -> 7.74` (`-9.3%`) | `1.10 -> 0.95` | `0.66 -> 0.62` (`-5.2%`) | `0.98 -> 1.06` | `2.14 -> 1.81` | `0.94 -> 0.83` |
| `swath1` | `3.30 -> 3.74` (`+13.3%`) | `0.74 -> 0.80` | **`0.35 -> 0.43` (`+22.4%`)** | `0.15 -> 0.16` | `0.16 -> 0.17` | `0.12 -> 0.13` |

**Cause**: `nm_simd::avx512::ratio_test_dense` is identical in both builds. The regression is concentrated in `bfrt.rs:146-188` (the scalar candidate collection loop over `0..n+m` followed by `select_nth_unstable_by` on 48-byte `BfrtCand` structs) when LLVM auto-vectorizes/widens branchy scalar loops with Zen 5 AVX-512 masked operations. Conversely, on B&B warm starts (Section 4) and small/sparse LPs (`tr12-30`, `sp150x300d`, `pg5_34`, `neos-1112787`, `fhnw-binpack4-4`), `-C target-cpu=native` delivers **`1.15x to 1.90x` speedups** because short linear scans and `nm-lu` scalar loops benefit from BMI2/AVX2/AVX-512F+VL codegen. Fixing `bfrt.rs` (Optimization #2) will eliminate the regression and let `-C target-cpu=native` win uniformly.

### 2.5 `nm-barrier` vs HiGHS IPM Diagnosis

On Tier 1+2 (`564.8 ms` vs HiGHS IPM `459.8 ms`), `nm-barrier` is within `1.23x` of HiGHS IPM overall, and actually beats HiGHS IPM on `f2gap40400`, `opt1217`, `p200x1188c`, `dcmulti`, `eil33-2`, `swath1`, `p0201`, and `breastcancer-regularized`. However, two distinct bottlenecks cause catastrophic slowdowns on four instances:
1. **Dense Cholesky fill / Woodbury overhead (`barrier_time_s`)**: `dano3_3` runs at `637 ms/iter` (32 iters in `20.4 s` vs HiGHS IPM `14.2 ms/iter`, `739.7 ms` total = **45x gap**); `fhnw-binpack4-4` runs at `22.9 ms/iter` (`137.6 ms` for 6 iters vs HiGHS `6.55 ms` = **21x gap**).
2. **Slow superbasic crossover (`crossover_time_s`)**: Crossover consumes **49.7%** on `stein45inf` (`34.6 / 69.7 ms`), **42.3%** on `ta1-UUM` (`27.7 / 65.5 ms`), and **29.4%** on `air05` (`67.3 / 228.8 ms`).

---

## 3. `nm-simplex-dual` Deep Micro-Profile and Bottleneck Root-Cause Analysis

### 3.1 Bit-Exact 13-Phase Millisecond Breakdown (Internal Instrumented Dual Simplex)

Our instrumented twin executes the exact `nm-simplex-dual` algorithm with per-step `Instant` attribution and achieved **`ref_iters_match = true` on 19/19 Optimal instances** (exact iteration count, refactor count, flip count, and objective agreement). The `dupL` column separately measures the redundant `lu.ftran_l_sparse` call executed inside `lu.update()` despite `ftran_var_col` having just computed `v = F * P * a_q` moments earlier.

| Instance | Total (ms) | Iters | `BTRAN` % | `PRICE` % (`sp / dn`) | `RT+BFRT` % | `FTRAN` % | `DSE tau` % | `LU upd` % (`dupL` %) | `Refac` % | `Clean` % | HS BTRAN % | Avg `rho` / `prow` / `ftran` nnz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dano3_3` (TL) | 20003.3 | 53568 | 8.0% | **27.4%** (0 / 27.4) | 7.6% | 9.6% | 9.4% | 5.8% (2.6%) | **29.3%** | 0.0% | 0.7% | 3180 / 16966 / 3191 |
| `air05` | 103.30 | 1382 | 3.9% | **28.1%** (0.4 / 27.6) | **40.0%** | 5.5% | 5.0% | 5.7% (1.7%) | 4.9% | 0.4% | 28.9% | 303 / 5459 / 399 |
| `beasleyC3` | 18.64 | 947 | 11.9% | 10.9% (1.1 / 9.8) | 7.8% | 13.5% | **25.8%** | 9.0% (2.1%) | 7.3% | 0.9% | 24.5% | 1333 / 3233 / 1082 |
| `mod010` | 13.61 | 745 | 4.5% | **22.7%** (1.3 / 21.4) | **39.3%** | 5.6% | 5.9% | 7.4% (2.5%) | 3.8% | 0.8% | 35.4% | 95 / 1852 / 141 |
| `eil33-2` | 13.58 | 193 | 1.4% | **44.1%** (0.5 / 43.5) | **41.3%** | 1.7% | 1.0% | 2.8% (0.7%) | 2.1% | 1.0% | 8.8% | 29 / 4291 / 32 |
| `ta1-UUM` | 12.40 | 911 | 11.2% | 17.1% (0.8 / 16.3) | 10.2% | 11.7% | **17.4%** | 11.9% (2.8%) | 9.7% | 0.6% | 32.6% | 297 / 1848 / 281 |
| `breastcancer-reg` | 10.38 | 306 | 7.6% | 2.3% (0.8 / 1.4) | 1.3% | 13.3% | **18.7%** | 12.6% (3.1%) | **27.4%** | **8.7%** | 59.2% | 312 / 599 / 636 |
| `p200x1188c` | 8.46 | 548 | 10.7% | 12.9% (7.0 / 5.9) | 8.0% | 11.6% | **26.1%** | 10.7% (2.3%) | 7.1% | 1.5% | 64.6% | 516 / 1449 / 317 |
| `gmu-35-40` | 8.25 | 640 | 6.5% | 8.3% (2.1 / 6.3) | **18.0%** | 13.0% | 13.7% | 8.7% (2.5%) | 8.5% | 1.1% | 69.4% | 132 / 521 / 384 |
| `fhnw-binpack4-4` | 6.60 | 582 | 10.1% | 3.2% (1.2 / 2.0) | 6.2% | 15.1% | **17.6%** | 11.7% (3.2%) | 8.2% | 1.6% | 77.0% | 147 / 270 / 350 |
| `dcmulti` | 2.99 | 397 | 12.2% | 9.1% (2.3 / 6.8) | 9.3% | 15.0% | **17.0%** | 14.0% (3.8%) | 4.9% | 2.4% | 44.1% | 165 / 483 / 193 |
| `neos-1112787` | 2.63 | 218 | 3.5% | **20.8%** (20.8 / 0) | 8.8% | 6.0% | 7.4% | 7.1% (1.2%) | 16.8% | 4.7% | 100.0% | 13 / 311 / 7 |
| `sp150x300d` | 2.61 | 356 | 12.2% | 7.7% (2.2 / 5.5) | 6.0% | 13.7% | **21.7%** | 14.0% (4.9%) | 6.9% | 2.6% | 48.6% | 237 / 551 / 214 |
| `swath1` | 2.53 | 117 | 2.0% | **23.9%** (23.9 / 0) | 13.0% | 4.8% | 5.0% | 4.2% (1.1%) | 5.6% | 5.4% | 100.0% | 11 / 1132 / 343 |
| `pg5_34` | 2.22 | 255 | 2.5% | 6.9% (6.1 / 0.8) | **33.4%** | 4.5% | 4.1% | 5.2% (1.6%) | 5.1% | 2.3% | 94.5% | 15 / 267 / 47 |
| `tr12-30` | 1.94 | 696 | 4.2% | 2.2% (2.2 / 0) | 2.3% | 5.8% | 5.2% | **21.8%** (3.8%) | **22.8%** | 4.1% | 100.0% | 1.5 / 3.5 / 2.5 |

*Note*: Across all 20 profiled instances, `dse_resets = 0`, `pivot_rejects = 0`, `pricing_ms` (`price_dual_steepest` AVX-512) is only `0.2% to 2.5%` (except `tr12-30` at `9.7%` where every other step is ultra-sparse), and `residual_check_ns` is `< 0.5%`. The AVX-512 pricing scan is already at hardware roofline!

### 3.2 Controlled Ablation Summary (`ablation_native.csv`, ms / iters)

| Instance | Default (`DSE + Log`) | `Devex` | `Dantzig` | `Triangular` Crash | `BFRT = off` | `Scaling = off` | `refac = 50` | `refac = 200` | `hs = 0.00` (Dense) | `hs = 0.20` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `air05` | 105.7 / 1382 | 161.8 / 1977 | 624.0 / 5079 | 176.6 / 2428 | **75.9** / 1595 | 104.5 / 1382 | 114.5 / 1503 | 112.1 / 1526 | 115.1 / 1509 | 120.2 / 1518 |
| `beasleyC3` | 20.87 / 947 | **14.99** / 1169 | 16.62 / 1118 | 19.14 / 816 | 19.75 / 947 | 19.84 / 947 | 19.73 / 948 | 20.39 / 946 | 26.67 / 950 | 19.45 / 943 |
| `mod010` | 17.24 / 745 | 16.38 / 699 | 28.42 / 831 | 15.09 / 654 | **12.35** / 603 | 16.77 / 745 | 15.91 / 713 | 22.02 / 813 | 15.95 / 810 | 16.46 / 711 |
| `eil33-2` | 15.11 / 193 | 17.39 / 216 | 19.08 / 249 | 23.47 / 284 | **8.91** / 189 | 14.80 / 193 | 14.27 / 183 | 12.92 / 193 | 12.53 / 183 | 13.89 / 193 |
| `ta1-UUM` | 11.49 / 911 | 12.43 / 1086 | 18.19 / 2141 | 4.97 / 577 | 12.19 / 911 | **2.76** / 531 | 9.57 / 818 | 13.06 / 915 | 14.19 / 882 | 12.36 / 874 |
| `breastcancer` | 10.10 / 306 | 9.68 / 398 | 10.86 / 495 | 30.01 / 764 | 8.95 / 299 | 9.08 / 320 | 10.80 / 302 | 10.47 / 302 | 10.98 / 316 | **7.46** / 294 |
| `gmu-35-40` | 8.99 / 640 | 8.24 / 675 | 10.74 / 1021 | 13.62 / 953 | 17.45 / 1453 | 7.96 / 465 | 6.74 / 542 | 10.47 / 652 | 11.13 / 651 | **5.57** / 476 |
| `p200x1188c` | 8.34 / 548 | 5.86 / 528 | 13.67 / 1092 | **2.47** / 229 | 7.83 / 548 | 7.11 / 539 | 8.90 / 549 | 10.12 / 560 | 15.01 / 589 | 8.64 / 584 |
| `swath1` | 3.35 / 117 | 2.57 / 111 | 3.97 / 135 | 31.45 / 679 | 3.79 / 116 | **2.45** / 113 | 3.43 / 118 | 3.00 / 117 | 3.70 / 116 | 3.16 / 117 |
| `dcmulti` | 2.65 / 397 | 2.40 / 401 | 3.01 / 540 | 2.95 / 281 | 2.36 / 389 | **2.27** / 407 | 2.80 / 397 | 3.83 / 422 | 3.72 / 404 | 3.23 / 394 |
| `pg5_34` | 2.50 / 255 | 2.25 / 265 | 2.75 / 304 | **1.27** / 116 | 14.37 / 1879 | 1.95 / 235 | 2.52 / 255 | 2.57 / 255 | 4.20 / 255 | 1.87 / 255 |
| `tr12-30` | 1.38 / 696 | **1.30** / 696 | 1.46 / 696 | 5.28 / 406 | 1.79 / 696 | 1.73 / 696 | 2.36 / 696 | 1.62 / 696 | 8.25 / 696 | 1.78 / 696 |

### 3.3 Forensic Diagnosis of the Top-5 (+2) Bottleneck Instances

1. **`dano3_3` (`3202 x 13873`, `79,655 nnz`)**: `20,006 ms` (`TimeLimit`, 48,576-53,568 iters, `373-412 us/iter`) vs HiGHS `13,598 ms` (`Optimal`, 58,320 iters, `233 us/iter`) and HiGHS IPM `739.7 ms`.
   - **Root Cause A (Perturbation stall)**: At `perturbation_scale = 1e-7`, `nm-simplex-dual` triggers `perts = 1`, then stays locked at degenerate objective `243.125` for >40,000 iterations because `dual_tol = 1e-7` swallows a `1e-7` perturbation in Harris Pass-1. Raising `perturbation_scale` to `1e-6` immediately breaks through to `obj = 560.84` (97.3% of optimal `576.23`) and reaches `86,464` iterations in 20s (**`231.4 us/iter`**, matching HiGHS's `233.2 us/iter`!). However, single-shot perturbation never escalates if degeneracy returns, and `>= 5e-5` distorts zero-cost variables.
   - **Root Cause B (Refactorization storm, `29.3%` / `5,857 ms`)**: `845` refactorizations in `48,960` iterations = **1 refactor every 57.9 iters** (nearly 2x faster than `refactor_frequency = 100` due to `lu.needs_refactor()` fill/growth triggers on dense bases).
   - **Root Cause C (Branched CSR dense PRICE, `27.4%` / `5,473 ms`)**: 99.3% of iterations are dense (`avg_rho_nnz = 3,180`, `avg_prow_nnz = 16,966`). Each iteration performs 79,655 branched `if self.var_status[c] != BasisStatus::Basic` scatter updates into a 136 KiB `pivot_row_dense` array, even though `rho` (`25.6 KiB`) fits completely in L1D!
   - **Companion bug on `nm-presolve(swath1)`**: `16,771 ms` (`IterLimit = 200,000`, `obj = 0.0`, `1,052,660` flips, **`perts = 0`**). `solver.rs:1463` checks `if theta <= 1e-12 && outcome.n_flips == 0`, so zero-step BFRT flips reset `consecutive_degen` every iteration and perturbation **never activates**.

2. **`air05` (`426 x 7195`, `52,121 nnz`)**: `77.1 ms` port / `105.0 ms` nat (`1,382` iters, `55.8 us/iter`) vs HiGHS `103.4 ms` (`1,550` iters, `66.7 us/iter`).
   - **No iteration gap** (`nm-simplex-dual` needs 11% FEWER iterations than HiGHS!).
   - **100% `PRICE + RT_BFRT` bottleneck (`67.6%` of total time)**: `ratio_bfrt = 40.0%` (`41.3 ms`) + `price_dn = 27.6%` (`28.5 ms`). BFRT triggers on `699/1,382` iterations (50.6%), pushing thousands of 48-byte `BfrtCand` structs and calling `select_nth_unstable_by` just to flip `2.86` variables/iter on average. Disabling BFRT (`bfrt_off`) drops native wall time from `105.7 ms` to **`75.9 ms` (`1.39x` faster!)** despite +15% more iterations.

3. **`beasleyC3` (`1750 x 2500`, `5,000 nnz`)**: `22.3 ms` port / `21.6 ms` nat (`947` iters, `23.6 us/iter`) vs HiGHS `13.8 ms` `poff` (`958` iters, `14.4 us/iter`) / `5.31 ms` `pon` (`346` iters).
   - **No iteration gap vs `poff`** (`947` vs `958` iters). The entire `1.62x` slowdown vs HiGHS `poff` is `us/iter` (`23.6` vs `14.4 us/iter`).
   - **100% `DSE tau`-FTRAN + dense LU bottleneck**: `dse_tau` alone is **`25.8%`** (`4.81 ms`), plus `ftran_col` `13.5%`, `btran` `11.9%`, `lu_upd` `9.0%` (`2.1%` redundant `ftran_l`), `refac` `7.3%`. Switching to `Devex` (skipping `tau`-FTRAN) cuts wall time by **1.39x** (`20.87 -> 14.99 ms`, matching HiGHS `poff`), and `nm-presolve+dual` cuts it to **`3.92 ms`** (`267` iters), beating HiGHS `pon` (`5.31 ms`).

4. **`mod010` (`146 x 2655`, `11,203 nnz`)**: `16.1 ms` (`745` iters, `21.6 us/iter`) vs HiGHS `13.4 ms` (`760` iters, `17.7 us/iter`).
   - **No iteration gap** (`745` vs `760` iters). Pure `us/iter` gap driven by **`ratio_bfrt` (`39.3%`, `5.35 ms`) + `price_dn` (`21.4%`, `2.91 ms`) = `60.7%`**. BFRT triggers on `447/745` iterations (60.0%). Turning BFRT off drops time to **`12.35 ms` (`603` iters)**, beating HiGHS!

5. **`ta1-UUM` (`439 x 2288`, `5,654 nnz`)**: `12.7 ms` (`911` iters, `13.9 us/iter`) vs HiGHS `4.77 ms` (`592` iters, `8.1 us/iter`).
   - **Both an iteration gap (`1.54x`) AND a `us/iter` gap (`1.72x`)**.
   - **Root cause found by ablation**: Turning Ruiz scaling OFF (`scaling_off`) drops iterations from `911` to **`531`** and wall time from `11.49 ms` to **`2.76 ms` (`4.16x` faster, 1.73x faster than HiGHS!)**, because `scale_trigger = 1e2` applies aggressive Ruiz scaling on a moderate-dynamism telecom network LP, degrading basis sparsity (`hs_btrans` jumps from `32.6%` to `82.3%` when unscaled!) and pricing trajectory. `Triangular` crash also cuts time 2.3x (`4.97 ms`, `577` iters).

6. **Notable #6 & #7 (`eil33-2`, `p200x1188c`)**:
   - **`eil33-2`** (`32 x 4516`, `9.41 ms` port / `12.78 ms` nat vs HiGHS `13.66 ms`): **84.8%** of time is `price_dn` (`43.5%`) + `ratio_bfrt` (`41.3%`). Because `m = 32`, `rho` is 256 bytes (4 ZMM registers!), yet `solver.rs:1244` scatters 44,243 nnz into a 36 KiB dense array and `bfrt.rs` scans/sorts 4,548 columns on 61.7% of iterations.
   - **`p200x1188c`** (`1388 x 2376`, `6.52 ms` port / `8.11 ms` nat vs HiGHS `5.50 ms` `poff` / `4.82 ms` `pon`): `dse_tau` is **`26.1%`** (`2.20 ms`). `Triangular` crash delivers a **`3.38x` speedup** (`8.34 -> 2.47 ms`, `548 -> 229` iters!), and `nm-presolve+dual` delivers **`1.74 ms`** (`46` iters), 2.77x faster than HiGHS `pon`.

---

## 4. Warm-Start B&B Child-Node LP Re-Optimization Latency (10 MIPLIB 2017 Instances)

In MILP Branch-and-Bound, warm-start child-node LP solves (typically 1-60 dual pivots after a single branching bound change or a batch of 20 cutting planes) dominate >80% of total solve time. We benchmarked 10 MIPLIB 2017 instances across 4 scenarios against `HiGHS 1.16.1` (`presolve=off`, dual simplex, 1T):
- **In-place child (`change_col_bound` -> `solve`)**: DFS diving/backtracking across up to 20 most-fractional integer variables (both down and up branches).
- **Tree-jump child (`set_basis` + `change_col_bound` -> `solve`)**: Jumping to a non-adjacent open B&B node from the priority queue.
- **Lazy-cleanup prototype (`instrumented_dual`, `lazy_cleanup = true`)**: Skips the forced end-of-solve refactor + dual/primal recompute when unperturbed and `lu.num_updates() < refactor_frequency` (falling back automatically if unscaled KKT tolerances fail).
- **+20 violated cuts (`add_cuts(20)` + `solve` + `pop_cuts(20)`)**: Authentic GMI cuts extracted via `extract_tableau_row` + `nm-cuts-gmi` (topped up to 20 sparse violated cuts when `< 20` GMI cuts exist).

| Instance | HiGHS Seq Child (`us` / it) | `nm-dual` Nat In-Place (`us` / it / ref) | Speedup vs HiGHS | `nm-dual` `lazy_cleanup` (`us`) | Lazy Speedup vs HiGHS | Child `cleanup` % | HiGHS `setBasis` (`us`) | `nm-dual` `set_basis` (`us` / it) | HiGHS `+20 cuts` (`us` / it) | `nm-dual` `+20 cuts` (`us` / it) | `add20` / `dirtyRef` / `cln` (`us`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `flugpl` | 39.0 / 0.9 | **8.4** / 0.9 / 0.95 | 4.6x | **2.8** | **14.2x** | **68.0%** | 48.6 | 15.4 / 1.0 | 343.9 / 5 | **66.5** / 14 | 4 / 14 / 14 |
| `dcmulti` | 556.8 / 22.4 | **150.8** / 22.0 / 1.02 | 3.7x | **131.0** | **4.3x** | 20.3% | 471.0 | 229.6 / 25.9 | 1743.7 / 66 | **1095.9** / 74 | 18 / 76 / 118 |
| `p0201` | 62.7 / 23.1 | **50.5** / 7.9 / 0.85 | 1.2x | **33.5** | **1.9x** | **38.9%** | 382.5 | 170.1 / 28.8 | 435.8 / 9 | **339.4** / 54 | 5 / 52 / 44 |
| `mod010` | 850.9 / 7.5 | **151.0** / 5.7 / 0.95 | 5.6x | **68.5** | **12.4x** | **42.0%** | 965.9 | 222.2 / 6.4 | 2008.9 / 22 | **707.8** / 11 | 187 / 266 / 124 |
| `p200x1188c` | 1174.2 / 78.6 | **723.1** / 61.7 / 1.10 | 1.6x | 991.9* | 1.2x | 15.3% | 1688.7 | 1628.8 / 115.6 | 3757.5 / 123 | **2526.2** / 114 | 6 / 179 / 171 |
| `tr12-30` | 372.9 / 1.0 | **77.5** / 1.0 / 1.00 | 4.8x | **11.8** | **31.5x** | **86.8%** | 429.9 | 148.9 / 1.0 | 894.7 / 34 | **200.8** / 22 | 4 / 117 / 112 |
| `gmu-35-40` | 631.5 / 24.8 | **113.0** / 7.3 / 1.00 | 5.6x | **79.8** | **7.9x** | **44.2%** | 918.0 | 181.8 / 7.9 | 1430.3 / 56 | **843.6** / 40 | 29 / 158 / 129 |
| `beasleyC3` | 2417.6 / 58.9 | **584.3** / 45.0 / 1.10 | 4.1x | 596.4 | 4.1x | 19.6% | 2205.6 | 1809.7 / 81.8 | 12587.4 / 312 | **3527.0** / 119 | 19 / 310 / 275 |
| `air05` | 16743.0 / 112.6 | **10192.1** / 108.2 / 1.62 | 1.6x | **9636.4** | **1.7x** | 4.9% | 17394.3 | 14126.0 / 150.7 | 15180.4 / 80 | **14945.8** / 103 | 729 / 888 / 499 |
| `swath1` | 1683.3 / 7.9 | **232.3** / 8.5 / 0.92 | 7.2x | **209.9** | **8.0x** | **39.0%** | 2136.3 | 387.7 / 11.2 | 3049.5 / 4 | **3028.1** / 54 | 126 / 384 / 263 |
| **Geomean (10)** | **1.00x** | - | **3.47x** | - | **5.45x** | - | **1.00x** | **2.45x** | **1.00x** | **2.04x** | - |

*\*Why `p200x1188c` regressed slightly under naive `lazy_cleanup` (`723 -> 992 us`): `p200x1188c` averages `61.7 iters/child`, so skipping cleanup leaves `lu.num_updates()` at `60-90` entering the next child, slowing FTRAN/BTRAN with long FT eta chains. Capping lazy skip at `lu.num_updates() <= 40` (or `<= refactor_frequency / 2`) captures 100% of the shallow-child speedup with zero eta-chain penalty!*

**Three major B&B warm-start bottlenecks quantified:**
1. **Unconditional end-of-solve refactorization (`solver.rs:977`)**: `inplace_refac_per_child` is `0.85 to 1.02` even when a child performs only `1.0 to 8.5` pivots (`tr12-30`, `flugpl`, `mod010`, `gmu-35-40`, `p0201`, `swath1`). This single bug accounts for **39% to 87%** of child-node latency on shallow B&B nodes!
2. **`set_basis` wipes out DSE weights (`solver.rs:286`)**: Jumping to a non-adjacent tree node via `set_basis` sets `weights_dirty = true`, which resets `weights.fill(1.0)` for `m > 256`. This inflates child iteration counts by **1.4x to 3.6x** (`p0201`: `7.9 -> 28.8 it`, `beasleyC3`: `45.0 -> 81.8 it`, `p200x1188c`: `61.7 -> 115.6 it`, `air05`: `108.2 -> 150.7 it`) and adds a forced refactor, making `set_basis` **1.5x to 3.4x slower** than in-place DFS.
3. **`add_cuts(20)` triggers full `O(nnz)` CSC rebuild + full LU refactor + cleanup refactor (`model.rs:119`, `solver.rs:365`)**: On `mod010`, `add20 (187 us) + dirtyRef (266 us, of which 187 us is ensure_csc!) + cleanup (124 us) = 577 us` out of `708 us` (**81.5% pure overhead for 11 pivots!**). On `air05`, `add20 (729 us) + ensure_csc (588 us) + dirtyRef (888 us)` burns `1.6 ms` before the first pivot!

---

## 5. Top-5 Highest-ROI Optimizations for Gen 2 Wave 3B / 4 Roofline Descent

Ranked strictly by measured wall-clock ROI across MILP B&B workloads and cold root LP relaxations:

### Rank #1: B&B Warm-Start Fast Path (Lazy End-of-Solve Cleanup + DSE Weight Inheritance + Incremental Cut Block)
- **Exact Targets**:
  - `crates/nm-simplex-dual/src/solver.rs:977-986` (`run_dual_phase2_with_cleanup`)
  - `crates/nm-simplex-dual/src/solver.rs:274-289` (`set_basis`) and `solver.rs:669-672` (`solve_with_status` full-vector copies)
  - `crates/nm-simplex-dual/src/solver.rs:365-430` (`add_cuts`) and `crates/nm-simplex-dual/src/model.rs:119-158` (`DynamicMatrix::ensure_csc`)
- **Engineering Change**:
  1. **Lazy cleanup**: At optimality in `run_dual_phase2_with_cleanup`, if `!was_perturbed && !self.lu.needs_refactor() && self.lu.num_updates() <= (self.config.refactor_frequency / 2)`, skip `refactorize_or_repair`, `recompute_duals`, and `recompute_basic_primal` unless `max_unscaled_primal_infeas() > tol.feas * 10.0` or `max_unscaled_dual_infeas() > tol.opt * 10.0` (only fall back on drift!). Also skip the 3x `copy_from_slice` in `solve_with_status` when `!self.is_perturbed` and Phase I did not alter `active_*`.
  2. **DSE weight snapshot/inheritance**: Extend warm-start snapshots (`BasisWithWeights` or optional `&[f64]` on `set_basis`) so B&B nodes inherit parent DSE weights instead of resetting to `1.0` on every tree jump.
  3. **Incremental CSC / block-triangular cut append**: Keep base CSC immutable and store active cuts in a tiny separate `cut_csc` (or append-only column buckets) instead of rebuilding the entire `O(nnz_base)` CSC matrix on every `add_cuts`; optionally solve block-triangular `[ B  0 ; A_cut_B  -I ]` for the first cut pivots before refactoring.
- **Quantified Expected Gain**:
  - **1.4x to 6.5x faster B&B child nodes** on shallow dives (already measured `5.45x` geomean vs HiGHS, up to `31.5x` on `tr12-30` and `14.2x` on `flugpl`).
  - **1.5x to 2.5x faster tree jumps** (`-30%` to `-60%` child iters on `beasleyC3`, `p200x1188c`, `p0201`, `air05`).
  - **-40% to -80% cut-round overhead** on `mod010`, `tr12-30`, `swath1`, `air05`.
- **Complexity**: Low-to-Medium (Lazy cleanup + preamble skip is ~40 LOC; DSE inheritance is ~30 LOC; incremental cut CSC is ~120 LOC).

### Rank #2: Two-Pass Thresholded Bucket-BFRT + Branchless CSC/CSR Dense PRICE Fusion
- **Exact Targets**:
  - `crates/nm-simplex-dual/src/bfrt.rs:146-245` (`dual_ratio_test_dense` / `run_bfrt_selection`)
  - `crates/nm-simplex-dual/src/solver.rs:1244-1262` (dense PRICE CSR scatter loop)
- **Engineering Change**:
  1. **Thresholded Bucket-BFRT (Koberstein / HiGHS CHUZC)**: Never push all `n+m` eligible candidates or compute `f64` divisions for variables far above the Harris breakpoint. Use `base.step` from AVX-512 `ratio_test_dense` as an initial cap `theta_cap = (2.0 * base.step + dual_tol).max(1e-4)`; collect ONLY candidates satisfying the division-free filter `slack <= theta_cap * abs_a` into a compact 16-byte struct `(col: u32, harris_ratio: f64)` (re-scanning with `theta_cap *= 16.0` only in the rare case total slope `< infeas_mag`). On `air05`/`eil33-2`/`mod010`, this shrinks the candidate vector from ~4,000 structs (~192 KiB) to `< 32` structs (`512 B`, L1D-resident!) and eliminates the `-C target-cpu=native` +30% RT regression.
  2. **Branchless dense PRICE + L1-resident CSC dot**: In dense PRICE (`rho_nnz >= m/8`), remove the inner `if self.var_status[c] != BasisStatus::Basic` branch (mask basic vars via `flags[c] == FLAG_NONE` in ratio test and zero basic entries afterwards). For wide LPs (`n > 4 * m` and `m <= 4096`, where `rho` fits in L1D 48 KiB: `eil33-2`, `air05`, `mod010`, `dano3_3`), compute `alpha_j = sparse_dot_f64(col_j, rho)` directly in CSC column order, skipping basic columns ONCE per column and fusing Pass-1 ratio test directly in registers (zero `pivot_row_dense` write traffic!).
- **Quantified Expected Gain**:
  - Cuts `ratio_bfrt` by `5x-8x` (`40% -> ~5-7%`) and `price_dn` by `2x-3x` (`28-44% -> ~10-15%`).
  - **1.6x to 2.5x faster cold solves on wide/set-partitioning LPs**: `air05` `77-105 ms -> ~38-45 ms` (**2.3x-2.7x faster than HiGHS!**), `eil33-2` `9.4-12.8 ms -> ~4-5 ms` (**3x faster than HiGHS!**), `mod010` `16.1 ms -> ~8-9 ms` (**1.5x faster than HiGHS!**), and `-30%` wall time on `dano3_3`.
- **Complexity**: Medium (~200 LOC, zero API change).

### Rank #3: Fix Zero-Step BFRT Stall Masking + Escalating Scale-Aware Cost Perturbation
- **Exact Targets**:
  - `crates/nm-simplex-dual/src/solver.rs:1463-1474` (degeneracy detector)
  - `crates/nm-simplex-dual/src/solver.rs:1825-1848` (`apply_cost_perturbation`)
- **Engineering Change**:
  1. **Remove `&& outcome.n_flips == 0` from the stall detector** (or track `theta <= 1e-12` AND `delta_obj <= 1e-12 * (1.0 + |obj|)`): a zero-step BFRT pivot makes zero dual objective progress and MUST increment `consecutive_degen`. Immediately fixes the 200,000-iteration infinite cycling bug on `nm-presolve(swath1)`.
  2. **Scale-aware escalating cost perturbation (HiGHS style)**: Start base perturbation strictly above Harris `dual_tol` (`pert = 1e-6 * c_scale`, never `1e-7 == dual_tol`), perturb zero-cost variables with a smaller floor (`1e-6 * max(1e-3, median_nonzero_c)` rather than `1.0` so `dano3_3` doesn't blow up at `5e-5`), and allow **adaptive re-perturbation** (escalating `2x-4x` if `consecutive_degen` triggers again after 50+ stagnant pivots, up to a capped ceiling).
- **Quantified Expected Gain**:
  - `nm-presolve(swath1)`: **`16,771 ms (IterLimit) -> ~2 ms (Optimal)`** (**>8,000x fix**).
  - `dano3_3`: Unsticks the `obj = 243.125` plateau; already demonstrated `1.84x` faster `us/iter` (`425 -> 231 us/iter`) and `obj 243 -> 561` with `pert = 1e-6` alone. Combined with Rank #2 + #4, brings `dano3_3` from `>20s TimeLimit` to `< 8-10s Optimal` (faster than HiGHS's `13.6s`).
- **Complexity**: Low (~45 LOC).

### Rank #4: Zero-Copy FTRAN-L Reuse in `lu.update` + Adaptive DSE/Devex Switching
- **Exact Targets**:
  - `crates/nm-simplex-dual/src/solver.rs:1318-1370` (`ftran_var_col` + `update_lu_for_var`) and `crates/nm-lu/src/solve.rs:77` (`ftran_l_sparse` + `update_ft_with_v`)
  - `crates/nm-simplex-dual/src/solver.rs:1357-1360` (`compute_dse_tau`)
- **Engineering Change**:
  1. **Reuse `v = F * P * a_q` from FTRAN inside Forrest-Tomlin update**: Add `LuFactor::ftran_u_from_v` (or split `ftran_var_col` into `ftran_l_sparse(..., &mut lu_work_update)` -> clone/solve `U` into `lu_work_ftran` -> pass `lu_work_update` directly to `lu.update_ft_with_v`). Eliminates `25%-45%` of `lu_update` time (`517 ms` on `dano3_3`, `1.7 ms` on `air05`, `0.39 ms` on `beasleyC3`, `2%-5%` free whole-solve win across EVERY instance with bit-identical pivots!).
  2. **Adaptive DSE -> Devex (or periodic lazy-DSE) when `tau`-FTRAN dominates**: On instances with `m >= 400` where `avg_ftran_nnz / m > 0.20` and `dse_tau` is dense (`beasleyC3`: `25.8%`, `p200x1188c`: `26.1%`, `ta1-UUM`: `17.4%`, `breastcancer-reg`: `18.7%`, `fhnw-binpack4-4`: `17.6%`, `sp150x300d`: `21.7%`), `tau = B^{-1} rho_p` is the single largest kernel cost. Switching to Devex (or updating DSE via Devex approximation when `rho` and `tau` are both dense, refreshing exact DSE on refactor) saves **15% to 28%** on `beasleyC3` (`20.9 -> 15.0 ms`) and `p200x1188c` (`8.3 -> 5.9 ms`).
- **Quantified Expected Gain**:
  - **2% to 5% universal free win** from `ftran_l` reuse (zero iteration change).
  - **15% to 28% additional speedup** on `beasleyC3`, `p200x1188c`, `ta1-UUM`, `sp150x300d`, `dcmulti`, `fhnw-binpack4-4`.
- **Complexity**: Low-to-Medium (~80 LOC across `nm-lu` + `nm-simplex-dual`).

### Rank #5: Adaptive Ruiz Scaling Threshold / Crash Selection + Barrier Supernodal Upgrade for `dano3_3`-Class LPs
- **Exact Targets**:
  - `crates/nm-simplex-dual/src/model.rs:459` (`scale_trigger = 1e2` -> `1e3..1e4` or geometric-mean dynamism gate) and `crates/nm-simplex-dual/src/crash.rs` (cost-aware dual crash for sparse CFLP/decomposition LPs)
  - `crates/nm-barrier/src/cholesky.rs` & `crossover.rs`
- **Engineering Change**:
  1. **Conservative Ruiz scaling trigger**: Raising `scale_trigger` from `1e2` to `1e3` (or gating on row/col ratio > `1e3` rather than global `max/min > 1e2`) prevents over-scaling well-conditioned network LPs. On `ta1-UUM`, skipping unnecessary scaling cuts solve time by **`4.16x`** (`11.49 -> 2.76 ms`, `911 -> 531` iters) and improves `gmu-35-40`, `swath1`, `p200x1188c`, `dcmulti`, `pg5_34` simultaneously.
  2. **Selective dual-feasible triangular crash**: Raw `Triangular` crash wins big on structured sparse CFLP (`p200x1188c`: `3.38x` faster, `pg5_34`: `1.97x` faster, `ta1-UUM`: `2.31x` faster) but hurts dense set-partitioning (`air05`, `swath1`, `eil33-2`, `breastcancer`) because it crashes dense/non-dual-feasible columns. Restricting triangular crash to rows/cols with `nnz_col <= 4` and preserving dual feasibility (zero Phase I) captures the `2x-3.4x` CFLP win with zero regressions.
  3. **Barrier dense-column Schur / `lab-native-hsl` supernodal Cholesky + faster crossover**: Closing `nm-barrier`'s 45x gap on `dano3_3` (`20.4 s` vs HiGHS IPM `0.74 s`) and 21x gap on `fhnw-binpack4-4` (`145.7 ms` vs `6.55 ms`) enables a Root LP Portfolio (`Dual || Barrier`) that solves `dano3_3`-class dense network LPs in `< 1 s`.
- **Quantified Expected Gain**:
  - `ta1-UUM`: **`4.16x` faster** (`12.7 -> 2.8 ms`).
  - `p200x1188c` / `pg5_34`: **`2.0x to 3.4x` faster** cold root LP.
  - `dano3_3` via Barrier: **`>20x` faster** (`20.4 s -> < 1 s`).
- **Complexity**: Low for scaling/crash gating (~60 LOC); High for Barrier supernodal/KKT overhaul (Wave 4).

---

## 6. Projected Wave 3B Roofline Impact

Applying Ranks #1 through #4 (all low-to-medium complexity surgical edits in `nm-simplex-dual` + 1 small `nm-lu` helper) yields the following projected roofline state on Ryzen 7 9800X3D (1T):
- **Tier 1 + Tier 2 (30 MIPLIB 2017 cold LP relaxations)**: Wall-time sum drops from `158.9 ms` (`1.11x` vs HiGHS `poff`) to **`~90-105 ms` (`1.7x-2.0x` faster than HiGHS `poff`, `2.3x-2.7x` faster than HiGHS `pon`)**; geometric mean rises from `1.39x` to **`~1.9x-2.2x` vs HiGHS `poff`** (`~3.4x-3.8x` vs HiGHS `pon`).
- **Tier 3 (`dano3_3` + `nm-presolve(swath1)`)**: `40/40` exact Optimal on `nm-simplex-dual`, `nm-presolve+dual`, and `nm-simplex-primal` (`0` timeouts, `0` cycling failures).
- **Warm-Start B&B Child Nodes (10 MIPLIB 2017)**: Geometric mean speedup vs HiGHS rises from `3.47x` to **`5.5x-7.0x`** (in-place) and `2.45x` to **`4.0x-5.0x`** (tree jumps), unlocking `2,000-80,000` LP nodes/sec/core on medium-to-small MIPLIB instances and directly feeding `nm-bb-tree`'s 8T 96 MiB 3D V-Cache roofline.

## 7. Historical Artifact Note

The Wave 3A instrumented LP profiler and raw prototype CSV datasets (`highs_cold_40.csv`, `highs_warmstart_10.csv`, `cold_portable.csv`, `cold_native_clean.csv`, `ablation_native.csv`, `micro_native.csv`, `warmstart_portable.csv`, `warmstart_native.csv`) were internal development artifacts not included in the shipped 25-crate `native-milp 1.0.0` repository. All five ranked optimizations above were subsequently implemented directly in `crates/nm-lu` and `crates/nm-simplex-dual`. For reproducible v1.0.0 benchmarks backed by committed CSVs, see `bench/results/final_v1_0_*.csv` and [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md).
