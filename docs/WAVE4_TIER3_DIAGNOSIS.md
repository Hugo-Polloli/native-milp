# Gen 2 Wave 4A: Tier 3 Hard & Numerically Nasty MIPLIB 2017 Diagnosis

> **Historical development note:** Pre-v1.0.0 Wave 4A diagnostic report on the 10-instance Tier 3 development subset (`10s` time limit). For final v1.0.0 sealed benchmarks (including the 33-instance held-out MIPLIB suite), see [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md).

## 1. Executive Summary & Soundness Verdict

Audit target: prebuilt `target/native-milp/release/native-milp.exe` vs `HiGHS 1.16.1` across all 10 Tier 3 MIPLIB 2017 instances at 1T and 8T (`--time-limit 10.0`, 20.0s hard subprocess kill guard, default `mip_rel_gap = 1e-4`, `mip_abs_gap = 1e-6`). Every feasible solution and proven-infeasible status was piped through external `bench/verify.py --ref-obj ... --ref-status ...` at both `ref_tol = 1.1e-4` and strict `ref_tol = 1e-6`.

- **Primal & Dual Soundness**: **14/14 verified `native-milp` outputs PASS** external `bench/verify.py` (12/12 feasible incumbents PASS at both `1.1e-4` and strict `1e-6`; 2/2 `stein45inf` `Infeasible` proofs PASS). **0 verifier failures, 0 dual-bound overshoots, 0 NaN/Inf, 0 panics/crashes.**
- **Numerical Accuracy on Big-M / Ill-Conditioned Models**: `native-milp` achieved `max_bound_viol = 0.0`, `max_int_viol = 0.0`, and `obj_diff = 0.0` on all 12 feasible runs, with `max_row_viol <= 4.66e-10` (relative `<= 8.01e-12`). On `neos-1112787` (`|c|` up to `5.0e11`, cancellation ratio `5.07e7`) and `ta1-UUM` (`|A|` up to `1.1e7`), `native-milp` produced tighter primal residuals than HiGHS (`maxI = 0.0` vs HiGHS `2.51e-7` on `neos-1112787`), validating `polish_original_primal` in `crates/native-milp/src/convert.rs`.
- **P0 Timeout Bug (`dano3_3`)**: **Both 1T and 8T hit `HardTimeout` (killed at 20.02s on a 10.0s limit)** and reported `dual_bound = null` (vs HiGHS `TimeLimit` at 10.01s with valid `dual_bound = 288.5`). Scaling tests (`1s -> 2.88s`, `2s -> 5.06s`, `4s -> 9.55s`) confirm a systematic **2.4x to 2.9x wall-clock overrun** caused by un-decremented multi-stage budget fallthrough in `crates/nm-root/src/lp_engine.rs:94-148` plus un-budgeted barrier setup/crossover.
- **Secondary Overrun (`markshare2` 8T, `ta1-UUM` 8T)**: `markshare2` 8T overran by `+0.771s` (`10.771s` wall, `787,447` nodes) and `ta1-UUM` 8T by `+0.371s` (`10.371s` wall, `74,242` nodes). Scaling tests on `markshare2` 8T (`1s: +0.040s`, `2s: +0.081s`, `5s: +0.189s`) trace the overrun to linear teardown cost (~40 ms per 100k nodes) when dropping hundreds of thousands of queued `BbNode`s after `TimeLimit`.
- **Key Algorithmic Gaps**:
  1. `neos859080`: HiGHS proves `Infeasible` in `0.205s` at node 0; `native-milp` times out at 80,987 nodes (`db = 2`) because presolve misses dual-implied equality substitution on 40 zero-cost binary pairs and root triggers 0 restarts.
  2. `ta1-UUM`: `native-milp` adds **0 cuts** (even with `--profile cuts-heavy`) because `n_bin = 0`, all 2,288 columns lack finite upper bounds, and `hygiene.rs` (`max_dynamic_range = 1e5`) rejects every cut on rows with `1.1e7` range.
  3. `breastcancer-regularized` & `glass4`: `native-milp` matches or beats HiGHS on dual bound (`breastcancer-regularized` 8T: `3.401` vs HiGHS `2.546`) and node throughput, but trails badly on primal objective (`131.4` vs `38.7`; `2.73e9` vs `1.80e9`) because in-tree LNS is capped at 5% and lacks a Feasibility Jump / aggressive root sub-MIP heuristic.

> Note on host load: the main 40-run sweep ran while an unrelated `cargo-rustc(8)` build (`lab-native-hsl`) contended the CPU (`cpu = 100%`). Follow-up probes ran at lower load (`cpu = 23%`); notably `stein45inf` 8T dropped from `4.072s` (contended) to **`0.773s`** (quiet), beating HiGHS 8T (`1.820s`) by **2.35x**.

---

## 2. Tier 3 Numerical Profile & Head-to-Head Results (10s Limit)

### 2.1 Instance Numerical Structure

| Instance | Category | Rows x Cols (Nnz) | Bin / Int / Cont | `|A|` Range (Dyn) | `max|rhs|` | `max|c|` | Ref Status / Obj |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `neos859080` | Infeasible | 164 x 160 (1,280) | 80 / 80 / 0 | `[1, 10]` (1.0e1) | 1.0e0 | 1.0e0 | `infeasible` |
| `fhnw-binpack4-4` | Infeasible | 620 x 520 (2,332) | 481 / 0 / 39 | `[1, 5.6e2]` (5.6e2) | 4.5e2 | 0 | `infeasible` |
| `stein45inf` | Infeasible | 332 x 45 (1,079) | 45 / 0 / 0 | `[1, 1]` (1.0e0) | 2.5e1 | 1.0e0 | `infeasible` |
| `glass4` | Big-M / Scale | 396 x 322 (1,815) | 302 / 0 / 20 | `[1, 8.4e6]` (8.4e6) | 8.4e6 | 1.0e6 | `opt` `1.2000126e9` |
| `neos-1112787` | Extreme Scale | 1680 x 3280 (6,440) | 1640 / 0 / 1640 | `[1, 2.5e7]` (2.5e7) | 9.6e5 | 5.0e11 | `opt` `5.6477277e11` |
| `ta1-UUM` | Ill-Cond / GenInt | 439 x 2288 (5,654) | 0 / 605 / 1683 | `[1, 1.1e7]` (1.1e7) | 2.4e6 | 1.6e7 | `opt` `7.5183282e6` |
| `breastcancer-reg` | Big-M / Tiny RHS | 723 x 715 (8,283) | 692 / 14 / 9 | `[1, 9.4e2]` (9.4e2) | 1.0e-3 | 6.8e0 | `opt` `35.7678421` |
| `markshare2` | Combinatorial | 7 x 74 (434) | 60 / 0 / 14 | `[1, 99]` (9.9e1) | 1.7e3 | 1.0e0 | `opt` `1.0` |
| `noswot` | Sym / Degenerate | 182 x 128 (735) | 75 / 25 / 28 | `[0.25, 21]` (8.4e1) | 4.3e1 | 1.0e0 | `opt` `-41.00000885` |
| `dano3_3` | Slow Degenerate LP | 3202 x 13873 (79,655) | 69 / 0 / 13804 | `[0.5, 1e3]` (2.0e3) | 1.5e3 | 1.0e0 | `opt` `576.344633` |

### 2.2 Full Soundness, Timing & Bound Comparison (10s Limit, 1T and 8T)

| Instance | T | NM Status | NM Wall (s) | NM Obj | NM Dual | NM Nodes / Cuts | NM Verify (maxR) | HiGHS Status | HiGHS Wall (s) | HiGHS Obj | HiGHS Dual | HiGHS Nodes |
| --- | -: | --- | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: | ---: |
| `neos859080` | 1 | `TimeLimit` | 10.028 | - | `2` | 10,272 / 206 | `NO_SOL` | `Infeasible` | **0.205** | - | - | 0 |
| `neos859080` | 8 | `TimeLimit` | 10.076 | - | `2` | 80,987 / 235 | `NO_SOL` | `Infeasible` | **0.255** | - | - | 0 |
| `fhnw-binpack4-4` | 1 | `TimeLimit` | 10.034 | - | `0` | 6,584 / 2,110 | `NO_SOL` | `TimeLimit` | 10.005 | - | `0` | 4,466 |
| `fhnw-binpack4-4` | 8 | `TimeLimit` | 10.104 | - | `0` | 58,654 / 11,144 | `NO_SOL` | `TimeLimit` | 10.041 | - | `0` | 4,644 |
| `stein45inf` | 1 | `Infeasible` | 4.376 (3.421*) | - | - | 1,399 / 1,138 | **PASS** | `Infeasible` | **1.489** | - | - | 563 |
| `stein45inf` | 8 | `Infeasible` | 4.072 (**0.773***) | - | - | 1,021 (492*) / 830 | **PASS** | `Infeasible` | 1.820 | - | - | 307 |
| `glass4` | 1 | `TimeLimit` | 10.050 | `2.70002e9` | `8.000034e8` | 5,325 / 409 | **PASS** (`0.0`) | `TimeLimit` | 10.005 | `1.95002e9` | `8.000047e8` | 383 |
| `glass4` | 8 | `TimeLimit` | 10.084 | `2.73336e9` | `8.000033e8` | 17,296 / 439 | **PASS** (`0.0`) | `TimeLimit` | 10.023 | `1.80001e9` | `8.000052e8` | 9,006 |
| `neos-1112787` | 1 | `TimeLimit` | 10.081 | **`5.70661e11`** | **`5.61223e11`** | 1,256 / 72 | **PASS** (`4.7e-10`) | `TimeLimit` | 10.026 | `5.76133e11` | `5.29135e11` | 828 |
| `neos-1112787` | 8 | `TimeLimit` | 10.126 | `5.67920e11` | **`5.61177e11`** | 6,074 / 114 | **PASS** (`4.7e-10`) | `TimeLimit` | 10.056 | `5.67268e11` | `5.46975e11` | 8,374 |
| `ta1-UUM` | 1 | `TimeLimit` | 10.163 | `1.28401e7` | **`3.94680e6`** | 9,166 / **0** | **PASS** (`8.0e-12`) | `TimeLimit` | 10.009 | `9.12518e6` | `3.89315e6` | 133 |
| `ta1-UUM` | 8 | `TimeLimit` | **10.371** | `1.34888e7` | `4.09030e6` | 74,242 / **0** | **PASS** (`0.0`) | `TimeLimit` | 10.033 | `9.12518e6` | `4.30001e6` | 1,300 |
| `breastcancer-reg` | 1 | `TimeLimit` | 10.035 | `239.000` | **`1.3567`** | 280 / 341 | **PASS** (`0.0`) | `TimeLimit` | 10.009 | `43.598` | `0.8548` | 204 |
| `breastcancer-reg` | 8 | `TimeLimit` | 10.078 | `131.438` | **`3.4010`** | 2,052 / 355 | **PASS** (`0.0`) | `TimeLimit` | 10.042 | `38.670` | `2.5461` | 2,919 |
| `markshare2` | 1 | `TimeLimit` | 10.080 | `59` | `1.36e-12` | 128,377 / 251 | **PASS** (`0.0`) | `TimeLimit` | 10.005 | `38` | `0.0` | 9,929 |
| `markshare2` | 8 | `TimeLimit` | **10.771** | **`23`** | `1.36e-12` | 787,447 / 206 | **PASS** (`0.0`) | `TimeLimit` | 10.036 | `25` | `0.0` | 37,838 |
| `noswot` | 1 | `TimeLimit` | 10.029 | `-41` | `-43.0` | 16,801 / 416 | **PASS** (`0.0`) | `TimeLimit` | 10.005 | `-41.0` | `-43.0` | 12,212 |
| `noswot` | 8 | `TimeLimit` | 10.088 | `-41` | `-43.0` | 118,036 / 426 | **PASS** (`0.0`) | `TimeLimit` | 10.016 | `-41.0` | `-43.0` | 62,888 |
| `dano3_3` | 1 | **`HardTimeout`** | **20.015 (KILLED)** | - | **`null`** | - | `NO_SOL` | `TimeLimit` | 10.014 | - | **`288.5`** | 0 |
| `dano3_3` | 8 | **`HardTimeout`** | **20.019 (KILLED)** | - | **`null`** | - | `NO_SOL` | `TimeLimit` | 10.011 | - | **`288.5`** | 0 |

`*` Quiet-CPU re-check on `stein45inf`: 1T `3.421s` (1,399 nodes, 2 restarts), 2T `2.344s` (1,415 nodes), 4T `1.983s` (1,265 nodes), 8T **`0.773s`** (492 nodes, 0 restarts).

---

## 3. Detailed Edge-Case & Root-Cause Audit

### 3.1 P0: `dano3_3` 2.4x to 2.9x Time-Limit Overrun & Missing Root Dual Bound

**Observed behavior (`dano3_3`, T=1 scaling sweep)**:
- `--time-limit 1.0`: `wall = 2.881s` (**2.88x**), `presolve = 158.5ms`, `root_lp = 2691.7ms`, `lp_iters = 5,376`, `used_barrier = false`, `dual_bound = null`.
- `--time-limit 2.0`: `wall = 5.063s` (**2.53x**), `presolve = 181.0ms`, `root_lp = 4850.5ms`, `lp_iters = 7,808`. (Also tested `--profile fast-tree`: `3.931s`, `barrier-root`: `3.941s`, `default`: `4.497s`.)
- `--time-limit 4.0`: `wall = 9.549s` (**2.39x**), `presolve = 240.6ms`, `root_lp = 9274.7ms`, `lp_iters = 14,016`.
- `--time-limit 10.0`: BOTH 1T and 8T exceeded 20.0s and were SIGKILLed by the hard subprocess guard (`20.015s` / `20.019s`).

**Exact root causes in code**:
1. **Un-decremented multi-stage budget fallthrough (`crates/nm-root/src/lp_engine.rs:94-148`)**:
   - `dano3_3` (`3187 x 13873`, `nnz = 66,893`) triggers `should_use_barrier == true` (`nnz >= 40,000`).
   - `ds_cfg.time_limit_s` is set to the full remaining `tl` *before* calling `solve_barrier(lp, &bar_cfg)`.
   - `solve_barrier` runs up to `tl` (plus un-budgeted setup below). When it returns `LpStatus::TimeLimit` (or non-optimal), `lp_engine.rs:143` does **not** return `DualStatus::TimeLimit` and does **not** subtract barrier elapsed time from `ds_cfg.time_limit_s`. It unconditionally launches `DualSimplexSolver::new(lp, ds_cfg)` with another full `tl` (**2x budget**).
   - Even if barrier succeeds, line 124 (`matches!(status, DualStatus::Optimal | DualStatus::Infeasible | DualStatus::Unbounded)`) omits `DualStatus::TimeLimit` on the `from_basis` polish call, allowing a **3x budget** fallthrough to a fresh `DualSimplexSolver::new`.
2. **Un-budgeted barrier symbolic Cholesky & crossover**:
   - `crates/nm-barrier/src/ipm.rs:47-63`: `NormalEqSolver::analyze_with_options` (AMD + symbolic Cholesky) and `mehrotra_initial_point` execute before the `for iter` time-limit check on line 117.
   - `crates/nm-barrier/src/lib.rs:213`: `crossover::run_crossover` accepts no time limit or deadline parameter at all.
3. **Un-budgeted preprocessing (`crates/nm-root/src/lib.rs:304`)**:
   - `RootPreprocessor::run(problem, &pre_cfg)` does not receive `deadline`. On `dano3_3` it took `158-384ms`, and on `breastcancer-regularized` `226ms` (11x HiGHS).
4. **No partial dual bound exported on root LP `TimeLimit`**:
   - HiGHS reported valid `dual_bound = 288.5` at `t = 0.4s` on `dano3_3`. `native-milp` returned `dual_bound = null` because `DualSimplexSolver` discards its current dual-feasible Phase-2 objective when returning `DualStatus::TimeLimit` (and v1 simplex throughput on `dano3_3` is ~1,500-2,000 iters/s vs HiGHS ~4,000 iters/s; v2 simplex swap will also accelerate this directly).

### 3.2 P1: High-Throughput Tree Teardown Overrun (`markshare2` 8T, `ta1-UUM` 8T)

**Observed behavior**:
- `markshare2` 8T (`--time-limit 10.0`): `wall = 10.771s` (`+0.771s` overrun, `bb_ms = 10,718.7ms`, `nodes = 787,447`, `lns_ms = 499.7ms`).
- Scaling sweep on `markshare2` 8T:
  - `tl = 1.0s -> wall = 1.040s (+0.040s), nodes = 100,105`
  - `tl = 2.0s -> wall = 2.081s (+0.081s), nodes = 203,999`
  - `tl = 5.0s -> wall = 5.189s (+0.189s), nodes = 524,291`
- `ta1-UUM` 8T (`--time-limit 10.0`): `wall = 10.371s` (`+0.371s` overrun, `bb_ms = 10,077.8ms`, `nodes = 74,242`, `lns_ms = 578.3ms`).

**Root cause**:
- Overrun scales linearly at ~40 ms per 100k explored nodes (~50-70% of explored nodes remain queued as heap-allocated `BbNode`s with per-node `Vec`s and bases). When `TimeLimit` triggers, `ParallelCoordinator` drops all 8 worker queues sequentially on the main thread inside `BbEngine::solve_with_factory` (and on `ta1-UUM`, an active in-tree LNS step up to `max_step_time_s = 0.20s` can also finish slightly past deadline).
- Secondary minor note in `crates/nm-bb-tree/src/pool.rs:400-440`: `worker_loop` checks `is_time_limit_reached()` before `pop_local`, and `process_active_node` checks it at entry, which is good, so the bulk of the +0.77s on `markshare2` is queue deallocation, not extra node evaluations.

### 3.3 P1: `neos859080` Infeasibility Gap (0.205s HiGHS vs 10s Timeout in `native-milp`)

**Observed behavior**:
- HiGHS 1T: `Presolve 164x160 -> 120x120 (-44 rows, -40 cols)` in `0.00s` -> root restarts (`33.3% inactive integer columns`), generates `572 cuts` and **`2,448 conflicts`** in `1,498 LP iters` -> **`Infeasible` at node 0 in `0.205s`**.
- `native-milp` 1T / 8T: `Presolve 164x160 -> 160x160` (removed only the 4 empty `E` rows `c123..c126`, 0 columns!), `root_cuts_ms = 5.4ms` (206 cuts), `restarts = 0`, `conflicts = 86` (1T) / `9,951` (8T), stuck at `dual_bound = 2` for 80,987 nodes until `TimeLimit`.

**Exact structural root cause**:
- `neos859080` has 80 general integers `x1..x80 in [0, 10]` (cost 1) and 80 zero-cost binaries `x81..x160 in [0, 1]` (cost 0), linked by 40 clique rows `x_{80+k} + x_{120+k} <= 1` and 80 VUB rows `x_k <= 10 * b`.
- Because `x_{81..160}` have cost `0` and appear only with negative signs in VUB rows (`x_k - 10 b <= 0`) and `+1` in the single clique row `x_{80+k} + x_{120+k} <= 1`, setting `x_{80+k} + x_{120+k} = 1` is an exact **dual-implied equality** (increasing either binary never worsens objective and only relaxes its VUB). Substituting `x_{120+k} = 1 - x_{80+k}` eliminates 40 binary columns and 40 rows immediately (`160x160 -> 120x120`), exposing direct disjunctive pairs `x_k <= 10 b_k`, `x_{k+40} <= 10 (1 - b_k)` that conflict analysis and root cuts refute at node 0.
- Additionally, `native-milp` had `restarts = 0` on `neos859080`, never triggering a root restart after discovering inactive columns / root conflicts.

### 3.4 P1: `ta1-UUM` Zero Cuts Generated (`cuts_added = 0`)

**Observed behavior**:
- `native-milp` 1T, 8T, and `--profile cuts-heavy` all generated **`cuts_added = 0`** (`root_cuts_ms = 2.3-4.6ms`), whereas HiGHS generated `180 cuts` (`52` active in LP) at root in 0.8s, lifting root dual bound from `3.694e6` to `3.725e6` and 10s 8T dual bound to `4.300e6` (vs `native-milp` `4.090e6`).

**Exact root cause**:
- `ta1-UUM` has **0 binary variables**, 605 general integers (`LI` only), 1,683 continuous variables, and **0 finite upper bounds** (`fin_ub_int = 0, fin_ub_cont = 0`). Meanwhile 55/439 rows have coefficient dynamic range `> 1e5` (up to `1.1e7`).
- All binary-only separators (`clique`, `cover`, `flow_cover`, `impl_bound`, probing) are inactive (`n_bin = 0`).
- In `crates/nm-cuts-gmi/src/hygiene.rs:33,103-169`, `CutHygieneConfig::default().max_dynamic_range = 1e5`. When cleaning tiny coefficients `< max_coeff / 1e5`, negative coefficients require a finite `upper[j]` for conservative RHS relaxation (`rhs -= v * upper[j]`). Since `upper[j] = +inf` on every column of `ta1-UUM`, no negative small entry can be cleaned, and **100% of GMI / c-MIR / StrongCG candidates fail `RejectReason::DynamicRange`**.
- Note: HiGHS safely separates cuts on `ta1-UUM` by using row/column scaling and/or deriving implied finite upper bounds from base rows (e.g., demand constraints `sum x <= D` with `x >= 0`) before cut cleaning and dynamism checking!

### 3.5 P2: Primal Heuristic Gap on Big-M / Classification Models (`breastcancer-regularized`, `glass4`, `ta1-UUM`)

- **`breastcancer-regularized`**: `native-milp` **beats HiGHS on dual bound** (`1.357` vs `0.855` at 1T; `3.401` vs `2.546` at 8T), yet primal is `239.0` (1T) / `131.44` (8T) vs HiGHS `43.60` (1T) / `38.67` (8T) (`ref = 35.77`).
  - Telemetry shows `lns_ms = 127.5ms` (1T) / `1034.0ms` (8T) with **`lns_improvements = 0`**, and `presolve_ms = 226ms` (11x HiGHS `20ms`, likely symmetry detection on 46 orbitopes / 280 cols).
  - HiGHS verbose log shows **Feasibility Jump (`J`)** drops primal from `746.1 -> 146.9` in `0.1s` before root LP, and 10 **root sub-MIP (`L`)** calls (`1.52s`) drop it to `45.92 -> 43.60` at node 0.
- **`glass4`**: Tied dual bound (`8.000033e8` vs HiGHS `8.000052e8`), 1.9x higher 8T node throughput (`17,296` vs `9,006`), but primal `2.70e9 / 2.73e9` vs HiGHS `1.95e9 / 1.80e9`. HiGHS spent `1.72s / 3.0s` (57%) in 84 sub-MIP heuristic calls; `native-milp` capped in-tree LNS at 5% (`570-615ms`, 3-6 improvements).
- **`ta1-UUM`**: HiGHS root shifting (`S`) + 9 sub-MIP calls (`1.87s / 3.0s`) reached `10.70e6` in 3s and `9.13e6` in 10s, vs `native-milp` `12.84e6` (1T) / `13.49e6` (8T) with `lns_ms = 562-578ms`.

### 3.6 Numerical Drift & Edge Cases for Gen 3 Red-Team

1. **`markshare2` positive LP dual-bound noise (`1.3642420526593924e-12` vs exact `0.0`)**:
   - True LP optimum is `0.0` (HiGHS reports `0.0`); `native-milp` reports `+1.364e-12`. Safe here because `ref_obj = 1.0` and `markshare2` has 14 continuous slack vars in the objective (so `ObjGranularity` does not round `1.36e-12 -> 1.0`).
   - **Red-Team test case**: On a pure-integer minimization MIP with LP optimum `0.0` and integer optimum `0` (or `Infeasible` vs `0`), positive simplex dual drift `> ObjGranularity` rounding epsilon would falsely round `dual_bound` from `0` to `1` and prune valid optimal `0` solutions! Audit `ObjGranularity::round_dual_bound` epsilon (`>= 1e-6` required) and clamp tiny dual bounds near `0.0` conservatively downward.
2. **`noswot` near-integer optimal objective (`-41.0` vs `ref_obj = -41.00000885`)**:
   - Both `native-milp` and HiGHS find `-41.0` (`diff = 8.85e-6`, relative `2.16e-7`, passing both `1.1e-4` and `1e-6` `ref_tol`). Watch out if any future `ObjGranularity` detector misclassifies `noswot` as unit-integer objective when continuous variables carry tiny costs!
3. **`neos-1112787` extreme objective scale (`5.65e11`, cancellation `5.07e7`)**:
   - Passed cleanly (`maxR = 4.66e-10`, `maxRrel = 5.17e-16`), and `native-milp` beat HiGHS gap `1.19%` vs `3.58%` at 8T. Notice `native-milp` 8T had `1` restart and slightly lower dual bound (`5.61177e11`) than 1T (`5.61223e11`) despite 4.8x more nodes (`6,074` vs `1,256`), suggesting minor non-monotonic root-restart bound/cut retention loss to watch in Gen 3.
4. **Infeasible instances (`fhnw-binpack4-4`, `stein45inf`)**:
   - Zero false incumbents across all 6 runs. On `stein45inf` quiet 8T (`0.773s`, 492 nodes, 0 restarts) vs 1T (`3.421s`, 1,399 nodes, 2 restarts), 8T achieved 4.4x superlinear speedup over 1T and beat HiGHS 8T (`1.820s`) by 2.35x; check why 1T/2T/4T triggered 2 restarts that inflated nodes ~2.8x.

---

## 4. Ranked Action Plan for Wave 4B & Gen 3 Red-Team

| Priority | Target | Concrete Fix | Expected Impact |
| --- | --- | --- | --- |
| **P0 (Bug)** | `crates/nm-root/src/lp_engine.rs:94-148`, `nm-barrier/src/lib.rs:213`, `nm-barrier/src/ipm.rs:47-63` | Track `start = Instant::now()` in `solve_root_lp`; compute remaining time before `from_basis` and fallback `DualSimplexSolver::new`; immediately return `DualStatus::TimeLimit` when `solve_barrier` or `from_basis` hits `TimeLimit` (or remaining `<= 0.01s`); pass `deadline` into `crossover::run_crossover` and `RootPreprocessor::run`. Export valid Phase-2 dual objective bound on `DualStatus::TimeLimit`. | Eliminates `dano3_3` 2.4x-2.9x `HardTimeout` completely (`20.02s -> <= 10.05s`) and yields valid root dual bound (`~288.5`) instead of `null`. |
| **P1 (Overrun)** | `crates/nm-bb-tree/src/pool.rs` | On `TimeLimit`, either drop per-worker queues in parallel inside `std::thread::scope` before workers exit (or cap/recycle `BbNode` arenas) instead of sequential main-thread deallocation. | Cuts `markshare2` 8T overrun from `+0.771s` to `< +0.05s`. |
| **P1 (Presolve)** | `crates/nm-presolve` / `nm-presolve-ext` | Add dual-implied equality forcing + substitution for zero-cost binary clique rows (`x + y <= 1` where both vars only relax VUB/GUB rows) and enable conflict-driven root restart when inactive column fraction exceeds ~25%. | Unlocks `neos859080` `164x160 -> 120x120` reduction and node-0 `Infeasible` proof (`10s TimeLimit -> < 0.5s`, matching HiGHS `0.205s`). |
| **P1 (Cuts)** | `crates/nm-cuts-gmi/src/hygiene.rs` & `nm-root/src/cut_loop.rs` | Derive implied finite column bounds from base rows (activity bound propagation) prior to cut cleaning, and scale rows (or relax `max_dynamic_range` conservatively when post-scaling range is safe) for general-integer models with `n_bin = 0`. | Fixes `cuts = 0` on `ta1-UUM` and unlocks dual-bound tightening on ill-conditioned general-integer MIPs. |
| **P2 (Primals)** | `crates/nm-lns-bridge` & `nm-heur-fast` | Add a fast Feasibility Jump / conflict-guided local search pass pre-root-LP, and allow adaptive LNS time fraction (`5% -> up to 15-20%` when gap `> 50%` and B&B dual bound is flat) plus diagnose why `breastcancer-regularized` had `0` LNS improvements in `1034ms`. | Closes large primal gaps on `breastcancer-regularized`, `glass4`, and `ta1-UUM` where `native-milp` already matches or beats HiGHS on dual bound. |
| **P2 (Red-Team)** | Gen 3 Red-Team Stress Suite | Add explicit adversarial tests for: (1) pure-integer MIP with exact `LP = 0` and positive simplex noise `+1e-12` (guard `ObjGranularity` against false `0 -> 1` rounding), (2) `dano3_3` hard wall-clock budget `<= 1.05 * time_limit` across `1s, 2s, 10s`, (3) `ta1-UUM` cut soundness once dynamic-range/implied-bound cutting is enabled. | Locks in 100% soundness and strict wall-clock compliance before v1.0 freeze. |
