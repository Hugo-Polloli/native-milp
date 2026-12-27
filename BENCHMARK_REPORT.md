# native-milp 1.0.0 Benchmark Report

Quantitative evaluation of `native-milp 1.0.0` against `HiGHS 1.16.1` across the 50-instance (100-run) development/synthetic suite and an independent 39-instance held-out MIPLIB 2017 suite, together with external float64 verification audits, Ryzen 7 9800X3D hardware roofline notes, and an explicit accounting of known v1.0.0 limitations.

---

## 1. Testbed, Binary Provenance, and Methodology Disclosures

### 1.1 Hardware and Toolchain

| Item | Specification |
| --- | --- |
| CPU | AMD Ryzen 7 9800X3D (Zen 5, 1 CCD / 1 CCX, 8 physical cores / 16 SMT threads, 4.70 GHz base, 5.20 GHz 1T boost, ~5.00 GHz 8C AVX-512 boost) |
| Caches | L1D `48 KiB/core` (12-way), L1I `32 KiB/core`, L2 `1 MiB/core` (`8 MiB`), L3 `96 MiB` shared 2nd-gen 3D V-Cache |
| Memory | `64 GiB` DDR5-6000 dual-channel (`63.4 GiB` usable; single-CCD AM5 GMI3 link ~60-64 GB/s read, ~30-32 GB/s write) |
| OS | Windows 11 (native x86_64 MSVC) |
| Rust Toolchain | `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)` |
| Dependencies | 25 workspace crates in `Cargo.lock` (all at version `1.0.0`), `0` external crate dependencies (`std` and `core::arch` only) |
| Runtime SIMD | `avx512f+fma` (auto-dispatched via cached `OnceLock` + `is_x86_feature_detected!`) |

### 1.2 Frozen Binary, Baseline Configuration, and Disclosures

- **Binary under test**: `target/release/native-milp.exe`
  - Size: `4,338,176` bytes
  - Timestamp: `2026-12-27 07:45:28` local
  - SHA256: `82B67A7FF349B93E82B025080F60EBD38F37227CF0CA06532A443612EA3E5113`
  - Compiler warnings: `0` under `RUSTFLAGS="-D warnings"` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`)
- **Baseline solver (`HiGHS 1.16.1`)**: Executed via Python `highspy` on identical `.mps.gz` / `.mps` files, identical thread counts and wall-clock limits, `mip_rel_gap = 1e-4`, `mip_abs_gap = 1e-6`, and `random_seed = 0`. Per `bench/run_highs.py`, HiGHS runs with **`parallel = "off"` at `threads = 1`** and **`parallel = "on"` for `threads > 1`** (`threads = 8` on the 50-instance suite and `threads = 4` on the 39-instance held-out suite).
- **Short time limits (10-15s vs 1-2h MIPLIB standard)**: Standard MIPLIB 2017 evaluations run for 1-2 hours (`3,600s-7,200s`) per instance. All suites here use short `10s` or `15s` wall-clock limits, which emphasize presolve, root cutting planes, primal heuristics, and early B&B throughput and do not extrapolate directly to 1-2h solve rates.
- **Dev-set tuning disclosure**: The 40 MIPLIB 2017 instances in `bench/instances.json` (Tiers 1-3) were used iteratively during Waves 1-4 for algorithmic diagnosis, heuristic/cut tuning, and regression testing. Section 4.4 reports an independent **39-instance held-out MIPLIB 2017 suite** (`bench/results/final_v1_0_holdout.csv`, plus its first-33 slice, none present in `bench/instances.json`) to evaluate generalization and soundness outside the tuning set.
- **Execution protocol**: All 4 development/synthetic suites (100 head-to-head runs = 50 instances x `{1T, 8T}`) ran via `bench/run_sealed_v1_0.py` inside an exclusive quiet-box `cpu_lock.py` session recorded in `bench/results/bench_env.json`:
  - Lock mode: `cpu_lock.py --owner native-milp --mode bench --pin-physical --provenance bench/results/bench_env.json`
  - Process affinity: `pinned_physical_8c = true` (affinity mask `0x5555`, 8 physical cores, no SMT sibling oversubscription)
  - Interleaving: `bench/run_bench.py --solver both --verify-highs` executes HiGHS and `native-milp` strictly back-to-back on each instance, flushing and fsyncing every row incrementally to CSV.
  - Total 50-instance session wall time: `1,202.49 s` (`exit_code = 0`, completed `2026-12-27T08:09:32` local).
  - **Held-out session provenance**: The 39-instance held-out run (`bench/results/final_v1_0_holdout.csv`, `08:24-08:38` local) was executed in a separate follow-up session using the hand-written candidate list in committed `bench/audit_scripts/holdout.py` without a committed `bench_env` provenance file (`bench/results/bench_env.json` covers only the 50-instance suite ending `08:09:32` local).
- **Committed result & audit artifacts** (`bench/results/`, `bench/audit_scripts/`):
  - `bench/results/final_v1_0_syn.csv` (20 rows: 10 synthetic instances, 1T & 8T, 15s TL)
  - `bench/results/final_v1_0_tier1.csv` (30 rows: 15 Tier 1 MIPLIB 2017 instances, 1T & 8T, 15s TL)
  - `bench/results/final_v1_0_tier2.csv` (30 rows: 15 Tier 2 MIPLIB 2017 instances, 1T & 8T, 15s TL)
  - `bench/results/final_v1_0_tier3.csv` (20 rows: 10 Tier 3 MIPLIB 2017 instances, 1T & 8T, 10s TL)
  - `bench/results/final_v1_0_holdout.csv` (39 rows: 39 held-out MIPLIB 2017 instances, 4T, 10s TL; separate session)
  - `bench/results/bench_env.json` (provenance for the 50-instance suite)
  - `bench/audit_scripts/` (`edge.py`, `fuzz.py`, `holdout.py`)

### 1.3 Quiet-Box Host-State Verification & Contention Disclosure

The 50-instance sealed run passed the quiet-box pre-flight gate (`quiet_verified: true` in `bench/results/bench_env.json`):

- `env_before`: `cpu_pct = 3.2%`, `ram_free_gb = 36.2 / 63.4`, `cargo_count = 0`, `rustc_count = 0`.
- `env_after`: `cpu_pct = 30.8%`, `ram_free_gb = 36.3 / 63.4`, `cargo_count = 0`, `rustc_count = 0`.
- Per-row telemetry on the 50-instance suite recorded **`69/100` clean / `31/100` contended** (`20/20` Synthetic, `28/30` Tier 1, `12/30` Tier 2, `9/20` Tier 3):
  - **Tier 2 (`12/30` clean, `18/30` contended)**: The first 2 Tier 2 1T rows (`gen-ip054` and `gen-ip002`) started under `99.3%` and `77.5%` host CPU load; the remaining 16 contended Tier 2 rows logged `cpu = 15.2%-35.5%` with `0` peer build/HSL processes.
  - **Tier 3 (`9/20` clean, `11/20` contended)**: **`7` Tier 3 rows** were flagged with peer processes: **`6` `cargo-rustc` rows** (`neos859080` 1T, `fhnw-binpack4-4` 1T, `neos-1112787` 8T [also `lab-native-hsl`], `markshare2` 8T, `noswot` 8T [including the 8T Optimal win], `dano3_3` 8T) plus **`1` `lab-native-hsl`-only row** (`ta1-UUM` 8T); 4 other Tier 3 rows logged `cpu = 16.2%-23.4%`.
  - Because `HiGHS 1.16.1` and `native-milp 1.0.0` ran strictly interleaved back-to-back per instance on identical pinned cores (`0x5555`), head-to-head ratios reflect identical instantaneous host conditions, though contended rows carry higher variance than idle rows.
- Per-row telemetry on the separate held-out session (`final_v1_0_holdout.csv`, `08:24-08:38` local, no committed `bench_env` file) recorded **`36/39` clean** and `3/39` contended (`markshare1`, `rout`, `prod2` at `cpu = 21.1%-25.7%`, `0` peer builds).

---

## 2. External Verification and Test Suite Audit

Every feasible/optimal primal solution emitted by `native-milp` and `HiGHS` on the 50-instance suite, and every feasible/optimal primal solution emitted by `native-milp` on the 39-instance held-out suite, was verified by the independent, zero-solver-dependency Python verifier `bench/verify.py` (exact `math.fsum` row activity evaluation against the original `.mps` / `.mps.gz` file, `--ref-obj`, `--ref-status`, tolerances `1e-6` for bounds/integrality/rows and `1.1e-4` for MIPLIB reference optimality).

| Audit Check | Result | Details |
| --- | --- | --- |
| External `bench/verify.py` (50-inst, `native-milp`) | **85 / 85 PASS (100%)** | `43/43` on 1T, `42/42` on 8T, `0` FAILs. Remaining 15/100 runs: 10 proved `Infeasible`/`Unbounded`, 4 Tier 3 `TimeLimit` without incumbent (`fhnw-binpack4-4`, `dano3_3`), 1 Tier 3 8T `TimeLimit` without incumbent (`glass4`). |
| External `bench/verify.py` (50-inst, `HiGHS 1.16.1`) | **86 / 86 PASS (100%)** | `43/43` on 1T, `43/43` on 8T, `0` FAILs. |
| False statuses / crashes / HardTimeouts (50-inst) | **0 / 100** | `native_ref_match` FAIL = `0`, `Crash` = `0`, `HardTimeout` = `0`, `max_opt_gap = 9.999e-5 <= 1e-4` (strict gap enforcement). |
| Dual-bound overshoots vs `ref_obj` (50-inst) | **0 / 100** | Verified at `1e-6 * max(1, |ref_obj|)` margin across all 100 runs. |
| Max bound / int / obj violations (50-inst, `native-milp`) | **`0.00e+00`** | Across all 85 verified primal solutions. |
| Max row violation (50-inst, `native-milp`) | **`9.31e-10`** | Worst 1T: `9.31e-10` on `glass4` (Big-M up to `8.4e6`); worst 8T: `5.00e-10` on `khb05250` (`obj = 1.07e8`). Over 1,000x below `1e-6`. |
| Worst time-limit overrun (50-inst, `native-milp`) | **`+0.458s` (1T) / `+0.558s` (8T)** | 1T: `gen-ip054` (`15.458s` wall / `15.437s` solve on `15s` TL); 8T: `mas74` (`15.558s` wall / `15.542s` solve on `15s` TL). HiGHS worst: `+0.080s` 1T (`ta1-UUM`), `+0.103s` 8T (`pg5_34`). |
| Held-out MIPLIB 2017 (`final_v1_0_holdout.csv`, 39 inst) | **36 / 36 primals PASS; 2 flags** | All 36 returned primals PASS `bench/verify.py` (max bound/int/row `0 / 0 / 5.24e-08`). Two known v1.0 flags explicitly disclosed in Section 4.4 & Section 6: `control30-3-2-3` (bound exceeds a reference that is only feasible within tolerance [`9.2e-6` integrality violation]; unresolved) and `ns1952667` (intermittent `HardTimeout`). |
| Corner-case MPS/CLI audit (`bench/audit_scripts/edge.py`, 27 cases) | **27 / 27 PASS** | Committed in `bench/audit_scripts/edge.py`: 13 optimal `V[PASS]`, 9 infeasible/unbounded exit-0 including `crossed_bounds` (`[3, 2]`) and `empty_int_domain` (`[2.2, 2.8]`), and 5 crisp exit-1 parse errors (`sos1`, `semicont` `SC`, `indicators`, `truncated_no_ENDATA`, `garbage`). The other 4 unsupported MPS sections (`QUADOBJ`, `QMATRIX`, `LAZYCONS`, `USERCUTS`) are covered by `nm-mps` unit tests. |
| Differential fuzz suite (`bench/audit_scripts/fuzz.py`, 500 seeds x 3 configs) | **1,500 / 1,500 PASS** | Committed in `bench/audit_scripts/fuzz.py`: `0` soundness failures, `0` crashes, `0` `NOTSOLVED` vs HiGHS (`414` Optimal, `68` Infeasible, `13` InfOrUnb, `5` Unbounded). |
| Workspace release test suite (fresh clone, offline) | **373 passed, 0 failed, 58 ignored** | `cargo test --workspace --release --offline`: `431` total tests across all 25 crates, `0` warnings; `58` ignored tests are gated for downloaded MIPLIB `.mps.gz` files (`requires bench/fetch_miplib.py`) or wall-clock benchmarks (`timing-sensitive benchmark`). Includes `redteam_adversarial.rs` (`13 passed, 0 failed, 2 ignored`). |
| Verifier self-tests & corpus checksums | **14 / 14 PASS, 50 / 50 OK** | `bench/test_verify.py` (14/14 PASS); `10/10` tracked synthetic `.mps` verified offline (`--verify-only --synthetic-only`) and `50/50` verified after `bench/fetch_miplib.py`. |

---

## 3. Aggregate Benchmark Scoreboard (`final_v1_0_*.csv`)

Shifted geometric mean `SGM(s) = exp(mean(ln(min(t_i, TL) + s))) - s` using `t_i = TL` for unsolved (`TimeLimit` / `HardTimeout`) instances, computed directly from the committed CSVs (`s = 1s` and `s = 10s`). Speedup is `HiGHS_SGM / Native_SGM` (`> 1.00x` favors `native-milp`).

### 3.1 50-Instance Development & Synthetic Suite (`1T` & `8T`)

| Suite (Instances, TL) | T | HiGHS Solved | HiGHS SGM(1s) | HiGHS SGM(10s) | Native Solved | Native SGM(1s) | Native SGM(10s) | Spd SGM(1s) | Spd SGM(10s) | Native Ver | Max Row Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic (10, 15s) | 1 | 10/10 | 0.002s | 0.002s | 10/10 | 0.007s | 0.007s | 0.32x | 0.32x | 7/7 | 0.00e+00 |
| Synthetic (10, 15s) | 8 | 10/10 | 0.002s | 0.002s | 10/10 | 0.007s | 0.007s | 0.29x | 0.29x | 7/7 | 0.00e+00 |
| Tier 1 (15, 15s) | 1 | 15/15 | 0.213s | 0.244s | 15/15 | 0.157s | 0.178s | 1.36x | 1.37x | 15/15 | 3.30e-11 |
| Tier 1 (15, 15s) | 8 | 15/15 | 0.289s | 0.410s | 15/15 | 0.179s | 0.204s | 1.62x | 2.01x | 15/15 | 5.00e-10 |
| Tier 2 (15, 15s) | 1 | 2/15 | 14.877s | 14.878s | 1/15 | 14.417s | 14.474s | 1.03x | 1.03x | 15/15 | 2.27e-13 |
| Tier 2 (15, 15s) | 8 | 3/15 | 13.651s | 13.808s | 7/15 | 9.259s | 10.066s | 1.47x | 1.37x | 15/15 | 2.06e-13 |
| Tier 3 (10, 10s) | 1 | 2/10 | 6.421s | 7.612s | 2/10 | 6.272s | 7.552s | 1.02x | 1.01x | 6/6 | 9.31e-10 |
| Tier 3 (10, 10s) | 8 | 2/10 | 6.214s | 7.532s | 3/10 | 5.854s | 7.171s | 1.06x | 1.05x | 5/5 | 4.66e-10 |
| **MIPLIB 40 (T1+T2+T3)** | **1** | **19/40** | **4.005s** | **6.361s** | **18/40** | **3.837s** | **6.208s** | **1.04x** | **1.02x** | **36/36** | **9.31e-10** |
| **MIPLIB 40 (T1+T2+T3)** | **8** | **20/40** | **3.933s** | **6.172s** | **25/40** | **3.120s** | **4.976s** | **1.26x** | **1.24x** | **35/35** | **5.00e-10** |
| All 50 (Syn + MIPLIB) | 1 | 29/50 | 2.628s | 4.827s | 28/50 | 2.534s | 4.718s | 1.04x | 1.02x | 43/43 | 9.31e-10 |
| All 50 (Syn + MIPLIB) | 8 | 30/50 | 2.586s | 4.690s | 35/50 | 2.109s | 3.816s | 1.23x | 1.23x | 42/42 | 5.00e-10 |

**Synthetic suite note**: Both solvers solve `10/10` synthetic corner cases (`pure_lp`, `pure_ip`, `milp`, `objsense_max`, `ranges`, `bounds`, `infeasible_lp`, `infeasible_mip`, `unbounded_lp`, `beale_cycling`) with `0.00e+00` violation. Because `run_bench.py` spawns `native-milp.exe` as a fresh Windows process per instance while calling `highspy` in-process, wall time on sub-millisecond models reflects Windows process creation (`5.92-9.63 ms` at 1T, `6.26-8.38 ms` at 8T); internal `native_solve_time_s` is `0.172 ms` to `1.253 ms` at 1T (`0.151 ms` to `0.923 ms` at 8T).

### 3.2 Held-Out MIPLIB 2017 Suite (`4T`, `10s` TL, `final_v1_0_holdout.csv`)

| Held-Out Slice (TL) | T | HiGHS Solved | HiGHS SGM(1s) | HiGHS SGM(10s) | Native Solved | Native SGM(1s) | Native SGM(10s) | Spd SGM(1s) | Spd SGM(10s) | Primal Ver | Max Row Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Held-Out First 33 (10s) | 4 | 13/33 | 6.226s | 7.199s | 12/33 | 6.083s | 7.049s | 1.02x | 1.02x | 30/30 | 5.24e-08 |
| **Held-Out All 39 (10s)** | **4** | **15/39** | **6.309s** | **7.227s** | **13/39** | **6.247s** | **7.204s** | **1.01x** | **1.00x** | **36/36** | **5.24e-08** |

---

## 4. Per-Instance MIPLIB 2017 Results

### 4.1 Tier 1 (15 MIPLIB 2017 Instances, 15s Time Limit)

All 15 instances are solved to `Optimal` by both `HiGHS 1.16.1` and `native-milp 1.0.0` at both 1T and 8T, with `15/15` external verifier PASS at both thread counts. `Wall` is end-to-end process wall time (`native_wall_time_s`); `Solve` is internal solver time (`native_solve_time_s`); `Spd` is `HiGHS_wall / Native_wall`.

| Instance | Ref Obj | HiGHS 1T Wall (s) | Native 1T Wall (s) | Native 1T Solve (s) | 1T Spd | HiGHS 8T Wall (s) | Native 8T Wall (s) | Native 8T Solve (s) | 8T Spd | Ver (1T/8T) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `f2gap40400` | `20772` | 0.011 | 0.033 | 0.024 | 0.338x | 0.011 | 0.025 | 0.018 | 0.436x | PASS/PASS |
| `gr4x6` | `202.35` | 0.021 | 0.014 | 0.008 | 1.474x | 0.017 | 0.022 | 0.008 | 0.760x | PASS/PASS |
| `opt1217` | `-16` | 0.028 | 0.046 | 0.039 | 0.616x | 0.026 | 0.046 | 0.037 | 0.559x | PASS/PASS |
| `flugpl` | `1201500` | 0.057 | 0.017 | 0.010 | 3.348x | 0.049 | 0.015 | 0.008 | 3.335x | PASS/PASS |
| `gt2` | `21166` | 0.042 | 0.045 | 0.038 | 0.941x | 0.055 | 0.057 | 0.049 | 0.959x | PASS/PASS |
| `supportcase16` | `288` | 0.049 | 0.058 | 0.051 | 0.850x | 0.058 | 0.076 | 0.068 | 0.760x | PASS/PASS |
| `sp150x300d` | `69` | 0.039 | 0.060 | 0.053 | 0.648x | 0.047 | 0.066 | 0.057 | 0.719x | PASS/PASS |
| `neos-5192052-neckar` | `-11670000` | 0.089 | 0.014 | 0.008 | 6.237x | 0.078 | 0.015 | 0.008 | 5.175x | PASS/PASS |
| `b-ball` | `-1.5` | 0.064 | 0.011 | 0.004 | 6.007x | 0.043 | 0.012 | 0.005 | 3.673x | PASS/PASS |
| `nexp-50-20-1-1` | `29` | 0.094 | 0.040 | 0.032 | 2.343x | 0.098 | 0.044 | 0.035 | 2.253x | PASS/PASS |
| `khb05250` | `106940226` | 0.290 | 0.235 | 0.227 | 1.232x | 0.260 | 0.306 | 0.297 | 0.850x | PASS/PASS |
| `mod010` | `6548` | 0.392 | 0.177 | 0.168 | 2.219x | 0.426 | 0.149 | 0.140 | 2.868x | PASS/PASS |
| `p200x1188c` | `15078` | 0.615 | 0.900 | 0.889 | 0.683x | 0.593 | 0.838 | 0.828 | 0.708x | PASS/PASS |
| `p0201` | `7615` | 0.896 | 0.783 | 0.775 | 1.144x | 0.967 | 0.845 | 0.783 | 1.145x | PASS/PASS |
| `dcmulti` | `188182` | 1.045 | 0.292 | 0.284 | 3.576x | 4.017 | 0.604 | 0.570 | 6.647x | PASS/PASS |

*Notes*: On `dcmulti`, `native-milp` terminated strictly within `mip_rel_gap = 1e-4` at `gap = 6.17e-5` (1T, `obj = 188188`, `db = 188176.40`) and `gap = 6.08e-5` (8T, `obj = 188183.5`, `db = 188172.07`), both verifier PASS.

### 4.2 Tier 2 (15 MIPLIB 2017 Benchmark Instances, 15s Time Limit)

At 1T, `native-milp` closes **1/15** (`mik-250-20-75-4` in `8.17s`) vs **2/15** for `HiGHS 1.16.1` (`air05` `14.60s`, `beasleyC3` `13.61s`), achieving tighter final gap on **7/15** instances (`gen-ip054`, `gen-ip002`, `pk1`, `mas76`, `mas74`, `mik-250-20-75-4`, `eil33-2`) plus strictly better primal (`1` vs `4`) at tied `100%` gap on `markshare_4_0` (`8/15` total). At 8T, `native-milp` proves optimality on **7/15** instances (`pk1`, `markshare_4_0`, `mas76`, `mik-250-20-75-4`, `air05`, `eil33-2`, `swath1`) compared to **3/15** for `HiGHS 1.16.1` (`mik-250-20-75-4`, `air05`, `beasleyC3`), achieving tighter final gap on **9/15** instances (`gen-ip054`, `gen-ip002`, `pk1`, `markshare_4_0`, `mas76`, `mas74`, `eil33-2`, `swath1`, `gmu-35-40`) plus faster Optimal closure on both shared closures (`mik-250-20-75-4`: `2.61s` vs `5.47s` = `2.095x`; `air05`: `5.81s` vs `13.47s` = `2.318x`). All `15/15` Tier 2 primal solutions pass `bench/verify.py` at both 1T and 8T.

| Instance | Ref Obj | HiGHS 1T (15s TL) | Native 1T (15s TL) | HiGHS 8T (15s TL) | Native 8T (15s TL) | Native 8T Nodes |
| --- | ---: | --- | --- | --- | --- | ---: |
| `gen-ip054` | `6840.97` | TL (1.29%, obj=6859.15, db=6770.81) | TL (0.69%, obj=6840.97, db=6793.58) | TL (1.19%, obj=6858.58, db=6777.10) | TL (0.60%, obj=6848.56, db=6807.77) | 2,418,511 |
| `gen-ip002` | `-4783.73` | TL (1.79%, obj=-4751.09, db=-4836.11) | TL (0.71%, obj=-4777.89, db=-4812.02) | TL (1.44%, obj=-4762.79, db=-4831.15) | TL (0.42%, obj=-4783.73, db=-4803.75) | 1,275,857 |
| `pk1` | `11` | TL (100.00%, obj=18.00, db=0) | TL (26.20%, obj=11, db=8.118) | TL (80.02%, obj=12, db=2.398) | **Optimal (3.39s, 280,159n)** | 280,159 |
| `markshare_4_0` | `1` | TL (100.00%, obj=4, db=0) | TL (100.00%, obj=1, db=0) | TL (100.00%, obj=1, db=0) | **Optimal (5.39s, 2,405,587n)** | 2,405,587 |
| `mas76` | `40005.05` | TL (1.86%, obj=40005.05, db=39261.61) | TL (0.55%, obj=40005.05, db=39784.74) | TL (1.51%, obj=40005.05, db=39402.34) | **Optimal (2.54s, 520,976n)** | 520,976 |
| `mas74` | `11801.19` | TL (13.29%, obj=12278.03, db=10646.00) | TL (7.71%, obj=12039.47, db=11110.92) | TL (9.94%, obj=12015.09, db=10820.43) | TL (3.77%, obj=11801.19, db=11356.35) | 2,228,017 |
| `mik-250-20-75-4` | `-52301` | TL (0.37%, obj=-52301, db=-52496.49) | **Optimal (8.17s, 78,228n)** | **Optimal (5.47s, 3,729n)** | **Optimal (2.61s, 140,004n)** | 140,004 |
| `air05` | `26374` | **Optimal (14.60s, 280n)** | TL (1.45%, obj=26512, db=26128) | **Optimal (13.47s, 292n)** | **Optimal (5.81s, 1,418n)** | 1,418 |
| `eil33-2` | `934.01` | TL (18.64%, obj=1004.12, db=816.97) | TL (15.28%, obj=988.14, db=837.11) | TL (18.64%, obj=1004.12, db=816.99) | **Optimal (13.37s, 4,083n)** | 4,083 |
| `swath1` | `379.07` | TL (9.47%, obj=379.07, db=343.16) | TL (17.80%, obj=417.76, db=343.41) | TL (3.56%, obj=379.07, db=365.58) | **Optimal (8.74s, 867n)** | 867 |
| `beasleyC3` | `754` | **Optimal (13.61s, 989n)** | TL (25.00%, obj=856, db=642) | **Optimal (10.67s, 1,716n)** | TL (23.03%, obj=838, db=645) | 11,598 |
| `tr12-30` | `130596` | TL (0.37%, obj=130814, db=130334.67) | TL (28.67%, obj=177740, db=126786.81) | TL (0.13%, obj=130596, db=130426.60) | TL (23.15%, obj=164981, db=126786.81) | 74,350 |
| `pg5_34` | `-14339.35` | TL (0.28%, obj=-14324.81, db=-14364.65) | TL (0.55%, obj=-14287.70, db=-14366.96) | TL (0.27%, obj=-14324.81, db=-14362.98) | TL (0.55%, obj=-14287.70, db=-14366.96) | 105,835 |
| `timtab1` | `764772` | TL (17.73%, obj=815593, db=671017.97) | TL (36.29%, obj=956950, db=609716.81) | TL (7.81%, obj=764772, db=705009.87) | TL (33.50%, obj=961598, db=639488.31) | 529,174 |
| `gmu-35-40` | `-2406733.37` | TL (0.05%, obj=-2405705.78, db=-2406896.58) | TL (0.07%, obj=-2405218.54, db=-2406891.51) | TL (0.05%, obj=-2405709.64, db=-2406884.85) | TL (0.02%, obj=-2406306.74, db=-2406886.83) | 433,638 |

### 4.3 Tier 3 (10 MIPLIB 2017 Hard / Numerical Stress Instances, 10s Time Limit)

At 1T, both solvers prove `Infeasible` on `neos859080` and `stein45inf` (`native-milp` faster `1.117x` and `1.508x`). At 8T, `native-milp` proves **3/10** (`neos859080` `0.132s`, `stein45inf` `0.368s` = `1.572x` vs HiGHS, and `noswot` Optimal `-41` in `6.57s`, `720,738` nodes) vs **2/10** for HiGHS. All returned primals pass external verification (`6/6` at 1T, `5/5` at 8T; `glass4` 8T reached `TimeLimit` without an incumbent).

| Instance | Ref | HiGHS 1T (10s TL) | Native 1T (10s TL) | HiGHS 8T (10s TL) | Native 8T (10s TL) | Ver (1T/8T) |
| --- | ---: | --- | --- | --- | --- | --- |
| `neos859080` | Infeasible | Infeasible (0.159s) | **Infeasible (0.143s)** | Infeasible (0.129s) | **Infeasible (0.132s)** | N/A/N/A |
| `fhnw-binpack4-4` | Infeasible | TL (10.01s, db=0) | TL (10.05s, db=0) | TL (10.03s, db=0) | TL (10.24s, db=0) | N/A/N/A |
| `stein45inf` | Infeasible | Infeasible (1.038s) | **Infeasible (0.689s)** | Infeasible (0.578s) | **Infeasible (0.368s)** | N/A/N/A |
| `glass4` | `1.200013e+09` | TL (57.89%, obj=1.900018e+09, db=800005069.69) | TL (61.90%, obj=2.100020e+09, db=800004300) | TL (54.90%, obj=1.800015e+09, db=811788703.71) | TL (10.10s, db=800003050) | PASS/N/A |
| `neos-1112787` | `5.647728e+11` | TL (4.29%, obj=5.756296e+11, db=5.509175e+11) | TL (3.89%, obj=5.748160e+11, db=5.524708e+11) | TL (9.59%, obj=5.807059e+11, db=5.250160e+11) | TL (3.87%, obj=5.752894e+11, db=5.530369e+11) | PASS/PASS |
| `ta1-UUM` | `7518328.20` | TL (52.40%, obj=9125184.76, db=4343767.27) | TL (61.55%, obj=10348754.96, db=3979579.12) | TL (51.57%, obj=9110443.18, db=4412171.99) | TL (54.03%, obj=8889315.77, db=4086788.78) | PASS/PASS |
| `breastcancer-regularized` | `35.77` | TL (97.97%, obj=43.60, db=0.8868) | TL (98.63%, obj=219.85, db=3.006) | TL (91.09%, obj=37.81, db=3.37) | TL (87.90%, obj=49.58, db=6.001) | PASS/PASS |
| `markshare2` | `1` | TL (100.00%, obj=38, db=0) | TL (100.00%, obj=22, db=0) | TL (100.00%, obj=25, db=0) | TL (100.00%, obj=22, db=0) | PASS/PASS |
| `noswot` | `-41.00` | TL (4.88%, obj=-41, db=-43) | TL (4.88%, obj=-41, db=-43) | TL (4.88%, obj=-41, db=-43) | **Optimal (6.57s, obj=-41)** | PASS/PASS |
| `dano3_3` | `576.34` | TL (10.01s, db=288.50) | TL (10.02s, db=288.50) | TL (10.01s, db=288.50) | TL (10.03s, db=288.50) | N/A/N/A |

### 4.4 Held-Out MIPLIB 2017 Evaluation (39 Instances, 4T, 10s Time Limit)

To evaluate generalization and soundness outside the 40-instance development set (`bench/instances.json`), 39 additional MIPLIB 2017 instances drawn from a hand-written candidate list (`bench/audit_scripts/holdout.py`, `<= 1.5 MB` compressed, zero overlap with `bench/instances.json`, shuffled with `Random(7)`) were run head-to-head against `HiGHS 1.16.1` (`threads = 4`, `parallel = "on"`, `time_limit = 10.0s`, `mip_rel_gap = 1e-4`) and checked against official MIPLIB 2017 `.solu` references (`bench/results/final_v1_0_holdout.csv`). This run (`08:24-08:38` local; `36/39` rows `clean`) was executed in a separate follow-up session after the 50-instance suite and does not have a committed `bench_env` provenance file. Rows `1..33` form the first-33 slice summarized in Section 3.2.

- **Solved counts**:
  - **All 39**: `native-milp` solves **13/39** (SGM1 `6.247s`, SGM10 `7.204s`) vs `HiGHS 1.16.1` **15/39** (SGM1 `6.309s`, SGM10 `7.227s`). Both solve `11` shared instances (`native-milp` faster on `8/11`: `ran13x13`, `prod1`, `aflow30a`, `fiber`, `neos-1425699`, `misc07`, `exp-1-500-5-5`, `blend2`; HiGHS faster on `3/11`: `neos-3610040-iskar`, `supportcase14`, `qnet1`). `native-milp` exclusively solves `2` (`rmatr100-p10` `9.65s`, `qiu` `3.32s`); HiGHS exclusively solves `4` (`mod011` `6.24s`, `rout` `6.59s`, `neos-911970` `4.75s`, `neos17` `4.85s`).
  - **First-33 slice (rows 1..33)**: `native-milp` solves **12/33** (SGM1 `6.083s`, SGM10 `7.049s`) vs `HiGHS 1.16.1` **13/33** (SGM1 `6.226s`, SGM10 `7.199s`).
- **Verification & disclosed v1.0.0 flags**: All **36/36** returned native primal solutions (`30/30` in rows 1..33) passed `bench/verify.py` (max bound/int/row violations `0 / 0 / 5.24e-08`). Two known v1.0.0 flags were observed and are explicitly disclosed:
  1. **Row 15 (`control30-3-2-3`)**: On this ill-conditioned minimization model (`ref = -17.2566`, HiGHS `db = -5.93e6`), `native-milp` reported `dual_bound = -5.1227` after `122,882` nodes (`TimeLimit` at `10.13s`, `obj = 24.84`). The bound exceeds a reference that is only feasible within tolerance (`9.2e-6` integrality violation); unresolved.
  2. **Row 25 (`ns1952667`)**: Intermittent wall-clock deadline overshoot (`HardTimeout` at `35.02s` subprocess guard kill on the `10s` limit; HiGHS also overshot `10s` to `17.23s`).

| # | Instance | Ref Obj | HiGHS 4T (10s TL) | Native 4T (10s TL) | Ver | Flags |
| ---: | --- | ---: | --- | --- | --- | --- |
| 1 | `ran13x13` | `3252` | Optimal (7.20s) | **Optimal (4.88s)** | PASS | - |
| 2 | `prod1` | `-56` | Optimal (8.08s) | **Optimal (3.89s)** | PASS | - |
| 3 | `aflow30a` | `1158` | Optimal (5.33s) | **Optimal (3.88s)** | PASS | - |
| 4 | `graphdraw-domain` | `19686.00` | TL (40.70%, obj=22341, db=13247.95) | TL (37.80%, obj=22951, db=14275.96) | PASS | - |
| 5 | `markshare1` | `1` | TL (100.00%, obj=27, db=0) | TL (100.00%, obj=14, db=0) | PASS | - |
| 6 | `fiber` | `405935.18` | Optimal (1.03s) | **Optimal (0.62s)** | PASS | - |
| 7 | `neos-1425699` | `3.179699e+09` | Optimal (0.13s) | **Optimal (0.02s)** | PASS | - |
| 8 | `rmatr100-p10` | `423` | TL (12.88%, obj=425, db=370.24) | **Optimal (9.65s)** | PASS | - |
| 9 | `assign1-5-8` | `212` | TL (6.60%, obj=212, db=198) | TL (8.10%, obj=212, db=194.82) | PASS | - |
| 10 | `mod011` | `-54558535.59` | Optimal (6.24s) | TL (32.88%, obj=-43305220.77, db=-57543705.46) | PASS | - |
| 11 | `cost266-UUE` | `25148940.56` | TL (25.40%, obj=29607771.34, db=22086143.56) | TL (26.75%, obj=30821086.28, db=22577786.35) | PASS | - |
| 12 | `misc07` | `2810` | Optimal (8.34s) | **Optimal (2.43s)** | PASS | - |
| 13 | `bienst2` | `54.60` | TL (41.71%, obj=54.86, db=31.97) | TL (43.46%, obj=55.71, db=31.50) | PASS | - |
| 14 | `rout` | `1077.56` | Optimal (6.59s) | TL (5.75%, obj=1109.61, db=1045.80) | PASS | - |
| 15 | `control30-3-2-3` | `-17.26` | TL (6.77e+05, obj=8.754, db=-5930145.24) | TL (120.62%, obj=24.84, db=-5.123) | PASS | `DUAL_OVERSHOOT(-5.1227>-17.2566)` |
| 16 | `icir97_tension` | `6375` | TL (0.68%, obj=6402, db=6358.50) | TL (10.04s, db=6357.10) | N/A | - |
| 17 | `mcsched` | `211913` | TL (8.90%, obj=212838, db=193897) | TL (20.15%, obj=244582, db=195299.90) | PASS | - |
| 18 | `neos-3610040-iskar` | `37` | Optimal (0.68s) | **Optimal (6.58s)** | PASS | - |
| 19 | `bienst1` | `46.75` | TL (15.77%, obj=46.75, db=39.38) | TL (13.37%, obj=46.75, db=40.50) | PASS | - |
| 20 | `50v-10` | `3311.18` | TL (7.17%, obj=3491.91, db=3241.63) | TL (23.28%, obj=4168.45, db=3198.19) | PASS | - |
| 21 | `roll3000` | `12890.00` | TL (2.85%, obj=13020, db=12649.21) | TL (10.03s, db=12444.08) | N/A | - |
| 22 | `supportcase14` | `288` | Optimal (0.05s) | **Optimal (0.06s)** | PASS | - |
| 23 | `ran14x18-disj-8` | `3712` | TL (5.77%, obj=3736, db=3520.30) | TL (9.96%, obj=3909, db=3519.67) | PASS | - |
| 24 | `exp-1-500-5-5` | `65887` | Optimal (2.90s) | **Optimal (1.13s)** | PASS | - |
| 25 | `ns1952667` | `0` | TL (17.23s, db=0) | **HardTimeout (35.02s)** | N/A | `HARD_TIMEOUT(35.0s)` |
| 26 | `qnet1` | `16029.69` | Optimal (0.50s) | **Optimal (1.47s)** | PASS | - |
| 27 | `binkar10_1` | `6741.38` | TL (0.13%, obj=6742.20, db=6733.16) | TL (0.33%, obj=6747.77, db=6725.21) | PASS | - |
| 28 | `qiu` | `-132.87` | TL (433.82%, obj=-115.25, db=-615.21) | **Optimal (3.32s)** | PASS | - |
| 29 | `supportcase26` | `1745.12` | TL (19.39%, obj=1797.99, db=1449.35) | TL (33.96%, obj=2126.09, db=1404.07) | PASS | - |
| 30 | `danoint` | `65.67` | TL (4.32%, obj=65.67, db=62.83) | TL (5.04%, obj=66.38, db=63.03) | PASS | - |
| 31 | `prod2` | `-62` | TL (9.84%, obj=-61, db=-67) | TL (3.22%, obj=-61, db=-62.97) | PASS | - |
| 32 | `neos-911970` | `54.76` | Optimal (4.75s) | TL (8.20%, obj=56.82, db=52.16) | PASS | - |
| 33 | `ran12x21` | `3664` | TL (1.81%, obj=3664, db=3597.53) | TL (0.95%, obj=3664, db=3629.06) | PASS | - |
| 34 | `timtab1CUTS` | `764772` | TL (7.49%, obj=765748, db=708382.45) | TL (21.90%, obj=899693, db=702672.83) | PASS | - |
| 35 | `neos17` | `0.15` | Optimal (4.85s) | TL (19.95%, obj=0.151, db=0.1209) | PASS | - |
| 36 | `neos5` | `15` | TL (6.67%, obj=15, db=14) | TL (5.56%, obj=15, db=14.17) | PASS | - |
| 37 | `seymour1` | `410.76` | TL (1.13%, obj=412.35, db=407.70) | TL (1.34%, obj=412.80, db=407.27) | PASS | - |
| 38 | `blend2` | `7.599` | Optimal (1.60s) | **Optimal (0.91s)** | PASS | - |
| 39 | `h80x6320d` | `6382.10` | TL (0.76%, obj=6382.10, db=6333.49) | TL (24.86%, obj=8031.29, db=6034.90) | PASS | - |

---

## 5. Ryzen 7 9800X3D Hardware Roofline and Observed B&B Throughput

On the AMD Ryzen 7 9800X3D, theoretical peak FP64 AVX-512 FMA compute is `150.4 / 166.4 GFLOP/s` on 1 core (`4.70 / 5.20 GHz`) and `1,203.2 / 1,280.0 GFLOP/s` on 8 cores (`4.70 / 5.00 GHz`), while the single-CCD AM5 GMI3 link limits aggregate DDR5-6000 read bandwidth to `~60-64 GB/s` (`~7.75 GB/s/core` at 8T) compared to `~420-500 GB/s` (`~55 GB/s/core`) from the shared `96 MiB` 3D V-Cache (`docs/ROOFLINE_AND_HSL_NOTES.md`). Keeping sparse basis LU factors (`nm-lu`, `u32` indices) and simplex working state inside L2/L3 is therefore the dominant systems lever for 8-core Branch-and-Bound scaling.

Observed end-to-end 8-thread MILP Branch-and-Cut node throughput from the committed quiet-box sealed CSVs (`bench/results/final_v1_0_tier2.csv`, `final_v1_0_tier3.csv`):
- `markshare_4_0`: `2,405,587` nodes in `5.38s` solve (`447.1k nodes/s`, Optimal)
- `mas76`: `520,976` nodes in `2.53s` solve (`205.7k nodes/s`, Optimal)
- `markshare2`: `1,674,197` nodes in `10.38s` solve (`161.3k nodes/s`, TimeLimit)
- `gen-ip054`: `2,418,511` nodes in `15.42s` solve (`156.8k nodes/s`, TimeLimit)
- `mas74`: `2,228,017` nodes in `15.54s` solve (`143.4k nodes/s`, TimeLimit)
- `noswot`: `720,738` nodes in `6.56s` solve (`109.8k nodes/s`, Optimal)

*(Historical Wave 3A development-only standalone microbenchmarks for `nm-lu` and `nm-simplex-dual` are archived separately in `docs/GEN2_LU_ROOFLINE.md` and `docs/GEN2_LP_ROOFLINE.md`; their raw prototype CSVs are not committed to `bench/results/` and are not claimed as sealed v1.0.0 benchmarks here.)*

---

## 6. Honest Limitations and Remaining Gaps

To keep the engineering record accurate, the following known v1.0.0 limitations and algorithmic gaps remain relative to `HiGHS 1.16.1` and commercial solvers:

1. **Held-out soundness & deadline flags (`control30-3-2-3`, `ns1952667`)**:
   - **`control30-3-2-3`**: On this ill-conditioned held-out minimization model (`ref = -17.2566`, HiGHS `db = -5.93e6`), `native-milp` reported `dual_bound = -5.1227` after `122,882` nodes (`TimeLimit` at `10.13s`, `obj = 24.84`). The bound exceeds a reference that is only feasible within tolerance (`9.2e-6` integrality violation); unresolved.
   - **`ns1952667`**: Intermittent wall-clock deadline overshoot (`native-milp` exceeded the `10s` limit and was killed by the `35s` subprocess guard at `35.02s`; HiGHS also overshot `10s` to `17.23s`), indicating an un-budgeted inner stage on this instance class.
2. **Fixed-charge network and multi-period lot-sizing cuts (`beasleyC3`, `tr12-30`, `timtab1`, `pg5_34`, `mod011`, `timtab1CUTS`)**:
   - **`beasleyC3`**: HiGHS closes to `Optimal` at both 1T (`13.61s`) and 8T (`10.67s`), while `native-milp` ends at `25.00%` (1T) / `23.03%` (8T) gap (`db = 645` vs `ref = 754`). HiGHS presolve lifts the pre-cut LP relaxation from `40.43` to `237.99` via deeper coefficient tightening/probing and separates ~10k candidate cuts before purging to ~421 active cuts.
   - **`tr12-30`**: HiGHS reaches `0.13%` gap at 8T (`obj = 130596`, `db = 130426.60`) vs `native-milp` `23.15%` (`obj = 164981`, `db = 126786.81`). Closing the remaining gap requires deeper multi-period lot-sizing `(l, S)` inequalities and stronger post-root sub-MIP primals.
   - **`timtab1` / `timtab1CUTS` / `mod011`**: HiGHS reaches `7.81%` gap on `timtab1` 8T (vs `33.50%`), `7.49%` on held-out `timtab1CUTS` (vs `21.90%`), and solves held-out `mod011` in `6.24s` (vs `32.88%` gap).
3. **Primal heuristics on big-M and large general-integer models (`glass4`, `ta1-UUM`, `breastcancer-regularized`, `icir97_tension`, `roll3000`)**:
   - On `breastcancer-regularized` 8T, `native-milp` beats HiGHS on dual bound (`6.00` vs `3.37`) and overall gap (`87.90%` vs `91.09%`) but trails on primal objective (`49.58` vs `37.81`) because it lacks a pre-LP Feasibility Jump / conflict-guided local search heuristic. Similar primal gaps appear on `glass4` (no primal at 8T within 10s), `icir97_tension`, and `roll3000`.
4. **Scope vs commercial MILP solvers (Gurobi, CPLEX, SCIP)**:
   - `native-milp 1.0.0` targets linear MILPs/LPs (`.mps`/`.mps.gz`/`.lp`) and explicitly rejects unsupported MPS sections (`SOS`, `INDICATORS`, `QUADOBJ`, `QMATRIX`, `LAZYCONS`, `USERCUTS`) and semi-continuous bounds (`SC`) with a parse error (exit code `1`).
   - Symmetry breaking is limited to binary orbitopes and binary orbital fixing (no general-integer symmetry or Schreier-Sims orbit branching).
   - Inside the MILP CLI pipeline, root interior-point barrier runs single-threaded (`BarrierConfig::default().threads = 1`); multi-core parallelism operates in Branch-and-Cut (`nm-bb-tree`).
5. **Short-horizon time limits and dev-set tuning**:
   - All headline suites use `10s-15s` time limits rather than the `1-2 hour` MIPLIB 2017 standard. The 40 MIPLIB instances in `bench/instances.json` were used iteratively for development tuning; out-of-sample performance on the 39 held-out MIPLIB instances (`13/39` vs HiGHS `15/39`, SGM1 `6.247s` vs `6.309s`) is closer to parity than on the 8T dev suite (`25/40` vs `20/40`), highlighting the importance of evaluating on held-out instances.
