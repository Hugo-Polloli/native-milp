# Wave 4A Tier 1 MIPLIB 2017 Millisecond Diagnosis

> **Historical development note:** Pre-v1.0.0 Wave 4A diagnostic report on the 15-instance Tier 1 development subset (`15s` time limit). For final v1.0.0 sealed benchmarks (including the 33-instance held-out MIPLIB suite), see [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md).

Binary audited: `target/native-milp/release/native-milp.exe` (read-only code audit across `crates/native-milp`, `nm-root`, `nm-node`, `nm-branching`, `nm-cuts-adv`, `nm-cuts-gmi`, `nm-cuts-comb`, `nm-lns-bridge`, `nm-restart`, `nm-probing`, `nm-presolve-ext`).
Time limit: `15.0s`, seed: `20261226`, gap tol: `1e-4` rel / `1e-6` abs.

## 1. Executive Summary & SGM(1s) Baseline

| Metric (15 Tier 1 Instances) | `native-milp` 1T (diag) | `native-milp` 1T (w3b) | HiGHS 1T (clean / w3b / base) | `native-milp` 8T (diag) | `native-milp` 8T (w3b) | HiGHS 8T (clean / w3b / base) |
|---|---:|---:|---:|---:|---:|---:|
| Solved (`<= 15s`) | **14 / 15** | **14 / 15** | **15 / 15** | **14 / 15** | **14 / 15** | **15 / 15** |
| SGM(1s) solve / wall | `0.8252s` / `0.8380s` | `0.7610s` / `0.7715s` | `0.2367s` / `0.2506s` / `0.3018s` | `0.8314s` / `0.8500s` | `0.6513s` / `0.6622s` | `0.2476s` / `0.2163s` / `0.2286s` |
| SGM(10s) solve | `1.4749s` | - | - | `1.4364s` | - | - |
| Instances beating HiGHS | **6 / 15** (`gr4x6`, `flugpl`, `gt2`, `neckar`, `khb05250`, `mod010`) | 6 / 15 | - | **3 / 15** (diag) / **5 / 15** (w3b) | 5 / 15 | - |

`native-milp` already beats HiGHS on 5 to 6 Tier 1 instances (`gr4x6` 2.6x faster, `neos-5192052-neckar` 3.3x faster, `mod010` 1.8x faster, `gt2` 1.8x faster, `flugpl` 1.4x faster, `khb05250` 1.1x faster). The entire gap between our `0.65s-0.83s` SGM(1s) and the Wave 4B target (`< 0.216s` 8T / `< 0.251s` 1T, **15/15 solved**) comes from **four concrete architectural defects** concentrated in 7 instances:

1. **Missing root RCF-triggered in-place restarts + disabled VUB-arc flow aggregation** -> causes `p200x1188c` to time out at `15,008 ms` (dual bound `10436` vs opt `15078`, `restarts=0`) while HiGHS closes `p200x1188c` at **Node 1 in 703 ms** via 9 root RCF restarts (`1388x2376 -> 28x38`), and leaves `sp150x300d` at root dual `62` instead of `69` (`3,309 ms` vs HiGHS `56 ms`).
2. **Zero root cut purging & disabled cut density guard (`max_abs_nnz_floor = 1000`)** -> hands 160 to 425 unpurged dense cuts permanently into B&B LP rows (`dcmulti` 271 -> 608 rows, `p0201` 107 -> 307 rows, `sp150x300d` 337 -> 641 rows), collapsing B&B throughput by **6x to 17x** (`21 nd/s` vs `fast-tree` `203 nd/s` 1T / `1,154 nd/s` 8T on `dcmulti`).
3. **Heavy per-node allocations, fresh `DualSimplexSolver::new` inside `WorkerDiveOracle`, oversized strong branching (`eta_rel = 6..8`), and stale parallel pseudocost sync (`interval = 16`)** -> burns `46-49 ms/node` on `dcmulti` and `p0201` and destroys 8T scaling on small trees (`p0201` `fast-tree` 8T already runs in **`540.5 ms`**, **2.17x faster than HiGHS `1,171 ms`**!).
4. **Over-budgeted root heuristics, post-root LNS, and missing root epigraph `ImplInt` promotion** -> burns `562 ms` before B&B starts on `opt1217` (HiGHS `33 ms`), `40.3 ms` of root heuristics on `f2gap40400` (`fast-tree` already runs in **`15.3 ms`** vs HiGHS `14.9 ms`), and `162 ms` of root heuristics on `mod010`.

---

## 2. Full 15-Instance Tier 1 Telemetry vs HiGHS (1T and 8T)

Note: `HiG_c` is our clean uncontended `highspy` run; `HiG_w3` is `bench/results/wave3b_t1_final.csv` (`contended:cargo-rustc` during parts of run). All `NM` times are `total_ms` from `--json` (`parse_ms` + solve).

### 2.1 Single-Threaded (1T, `default` profile)

| Instance | `NM` ms | `HiG_c` ms | `HiG_w3` ms | Ratio vs `HiG_c` | `pre` | `rlp` | `rcut` | `rheu` | `lns` | `bb` | `NM` nd | `HG` nd | Cuts | `NM` iters | `HG` iters | Rst | Confl |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f2gap40400` | 75.7 | 14.9 | 15.2 | **5.06x** | 1.7 | 1.0 | 31.8 | **40.3** | 0.0 | 0.0 | 1 | 1 | 160 | 1,913 | 242 | 0 | 0 |
| `gr4x6` | **9.5** | 24.8 | 25.8 | 0.38x | 0.3 | 0.1 | 5.1 | 3.6 | 0.0 | 0.0 | 1 | 1 | 67 | 507 | 50 | 0 | 0 |
| `opt1217` | 614.1 | 32.7 | 25.1 | **18.81x** | 7.3 | 2.2 | **257.0** | **151.7** | **153.2** | 41.0 | 3 | 1 | 164 | 7,076 | 500 | 0 | 0 |
| `flugpl` | **37.1** | 53.1 | 60.1 | 0.70x | 0.2 | 0.1 | 4.8 | 4.1 | 0.8 | 26.8 | 122 | 8 | 209 | 1,280 | 240 | 0 | 40 |
| `gt2` | **32.2** | 56.8 | 53.1 | 0.57x | 1.0 | 0.3 | 11.1 | 19.2 | 0.0 | 0.0 | 1 | 1 | 124 | 1,466 | 288 | 0 | 0 |
| `supportcase16` | 84.3 | 61.5 | 58.9 | 1.37x | **40.7** | 0.3 | 31.0 | 11.4 | 0.0 | 0.0 | 1 | 1 | 314 | 1,284 | 69 | 0 | 0 |
| `sp150x300d` | 3,309.0 | 56.4 | 59.3 | **58.63x** | 31.2 | 2.6 | 39.0 | 96.4 | 11.6 | **3,137.7** | 558 | 1 | 916 | 52,855 | 150 | 1 | 4 |
| `neos-5192052-neckar` | **28.4** | 94.8 | 103.0 | 0.30x | 9.4 | 0.4 | 1.0 | 9.1 | 1.8 | 5.2 | 3 | 1 | 50 | 2,173 | 238 | 0 | 0 |
| `b-ball` | 84.3 | 81.8 | 94.1 | 1.03x | 5.8 | 0.4 | **49.8** | 27.6 | 0.0 | 0.0 | 1 | 101 | 248 | 3,266 | 1,214 | 0 | 0 |
| `nexp-50-20-1-1` | 453.7 | 104.9 | 113.1 | **4.32x** | 4.3 | 0.8 | 29.4 | **80.6** | **123.2** | 213.3 | 65 | 1 | 283 | 8,696 | 332 | 0 | 0 |
| `khb05250` | **273.4** | 296.9 | 323.4 | 0.92x | 13.4 | 1.1 | **125.8** | 59.4 | 55.3 | 13.0 | 12 | 1 | 266 | 5,771 | 1,192 | 0 | 0 |
| `mod010` | **279.0** | 506.7 | 592.9 | 0.55x | 53.8 | 14.3 | 44.5 | **161.7** | 0.0 | 0.0 | 1 | 1 | 59 | 3,933 | 992 | 0 | 0 |
| `p200x1188c` | **15,007.5 (TL)** | 742.9 | 731.5 | **>20.2x** | 8.8 | 7.0 | 49.9 | 255.1 | 606.9 | **14,619.0** | 897 | 1 | 98 | 177,297 | 2,543 | 0 | 5 |
| `p0201` | 2,229.6 | 982.1 | 985.9 | **2.27x** | 11.8 | 0.8 | 156.9 | 52.9 | 55.2 | **1,950.5** | 40 | 15 | 277 | 23,449 | 19,128 | 0 | 0 |
| `dcmulti` | 5,946.9 | 1,043.1 | 1,199.7 | **5.70x** | 26.0 | 12.7 | 236.2 | 143.8 | 203.1 | **5,317.7** | 115 | 9 | 448 | 42,495 | 8,343 | 0 | 8 |

### 2.2 Multi-Threaded (8T, `default` profile)

Note: in our diagnostic 8T sweep, mild background CPU contention inflated single-threaded root stages by ~1.3x-1.6x compared to `wave3b_t1_final.csv` (`w3b` 8T `NM` times are shown alongside for reference: `f2gap40400` 41.6ms, `opt1217` 486ms, `sp150x300d` 997ms, `nexp` 409ms, `p0201` 1,558ms, `dcmulti` 4,472ms).

| Instance | `NM` diag ms | `NM` w3b ms | `HiG_c` ms | `HiG_w3` ms | `pre` | `rcut` | `rheu` | `lns` | `bb` | `NM` nd | `HG` nd | Cuts | `NM` iters | `HG` iters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f2gap40400` | 132.8 | 41.6 | 14.7 | 11.7 | 4.4 | 49.9 | 73.0 | 0.0 | 0.0 | 1 | 1 | 160 | 1,913 | 242 |
| `gr4x6` | 22.2 | 6.0 | 22.9 | 18.9 | 0.2 | 9.9 | 11.5 | 0.0 | 0.0 | 1 | 1 | 67 | 507 | 50 |
| `opt1217` | 804.5 | 486.2 | 34.5 | 27.2 | 13.7 | 286.8 | 254.0 | 189.5 | 51.3 | 3 | 1 | 110 | 5,612 | 500 |
| `flugpl` | 68.3 | 29.9 | 51.2 | 48.1 | 0.2 | 8.2 | 12.0 | 0.8 | 46.5 | 102 | 5 | 187 | 1,227 | 244 |
| `gt2` | 62.9 | 25.3 | 55.0 | 55.3 | 1.0 | 20.0 | 39.7 | 0.0 | 0.0 | 1 | 1 | 124 | 1,466 | 288 |
| `supportcase16` | 169.5 | 67.0 | 60.6 | 53.1 | 76.5 | 63.2 | 24.5 | 0.0 | 0.0 | 1 | 1 | 314 | 1,284 | 69 |
| `sp150x300d` | 1,622.0 | 997.3 | 50.3 | 48.0 | 55.2 | 48.6 | 108.6 | 52.0 | 1,404.5 | 482 | 1 | 871 | 54,634 | 150 |
| `neos-5192052-neckar` | 31.9 | 27.7 | 84.6 | 80.0 | 12.2 | 1.0 | 9.4 | 2.0 | 5.3 | 3 | 1 | 50 | 2,173 | 238 |
| `b-ball` | 100.1 | 85.6 | 52.3 | 50.1 | 7.9 | 60.0 | 31.0 | 0.0 | 0.0 | 1 | 2 | 248 | 3,266 | 169 |
| `nexp-50-20-1-1` | 503.2 | 408.8 | 103.7 | 110.4 | 7.9 | 31.2 | 97.1 | 123.1 | 239.6 | 52 | 1 | 307 | 8,215 | 332 |
| `khb05250` | 293.3 | 213.0 | 289.7 | 240.2 | 14.6 | 125.1 | 66.8 | 64.2 | 15.8 | 12 | 1 | 266 | 5,771 | 1,192 |
| `mod010` | 307.4 | 237.3 | 440.3 | 403.0 | 76.7 | 45.6 | 165.8 | 0.0 | 0.0 | 1 | 1 | 59 | 3,805 | 992 |
| `p200x1188c` | 15,046.9 (TL) | 15,048.4 (TL) | 703.2 | 632.8 | 8.9 | 55.4 | 263.6 | 549.2 | 14,640.9 | 11,758 | 1 | 109 | 471,556 | 2,543 |
| `p0201` | 2,955.3 | 1,558.1 | 1,171.2 | 1,032.0 | 26.2 | 277.3 | 100.1 | 109.8 | 2,437.4 | 26 | 9 | 264 | 20,948 | 17,877 |
| `dcmulti` | 5,583.6 | 4,471.9 | 1,404.9 | 1,006.2 | 15.9 | 166.9 | 89.0 | 386.5 | 5,147.3 | 345 | 3 | 426 | 51,952 | 8,284 |

---

## 3. Five-Profile Matrix on the 7 Slowest Tier 1 Instances

### 3.1 Full Solve Comparison (1T and 8T)

| Instance (HiGHS 1T / 8T) | Profile | 1T ms (nd, nd/s, cuts, db) | 8T ms (nd, nd/s, cuts, db) | Key Signal |
|---|---|---|---|---|
| `p200x1188c` (743 / 703 ms) | `default` | 15,008 TL (897, 61/s, 98, 10436) | 15,047 TL (11758, 803/s, 109, 10280) | Primal hits opt `15078` at root; dual stalls |
| | `cuts-heavy` | 15,012 TL (58, 4.1/s, 521, 10460) | 15,083 TL (2454, 171/s, 834, 10817) | 15x slower tree for +380 dual |
| | `heur-heavy` | 15,013 TL (522, 40/s, 98, 10083) | 15,040 TL (23197, 1635/s, 109, 11298) | Still 0 restarts; dual stalls |
| | `fast-tree` | 15,012 TL (1216, 82/s, 35, 6786) | 15,181 TL (54189, **3596/s**, 55, 7381) | 4.5x higher nd/s, weak root dual `5922` |
| | `barrier-root` | 15,023 TL (308, 22/s, 253, 10304) | 15,066 TL (3025, 210/s, 323, 10554) | Primal worsens to `15735` |
| `dcmulti` (1043 / 1405 ms) | `default` | 5,947 (115, **21.6/s**, 448) | 5,584 (345, **67.0/s**, 426) | `46.2 ms/node` at 1T; 1.07x 8T scaling |
| | `cuts-heavy` | 11,340 (199, 18.9/s, 973) | 6,028 (255, 47.6/s, 1346) | Unpurged cut bloat kills speed |
| | `heur-heavy` | 8,280 (118, 15.9/s, 460) | 6,091 (408, 76.4/s, 429) | Heavy LNS/node-heur hurts |
| | `fast-tree` | **3,353** (663, **202.7/s**, 231) | **1,518** (1665, **1153.6/s**, 241) | **9.4x-17.2x faster per node!** |
| | `barrier-root` | 7,033 (229, 35.7/s, 489) | 5,052 (187, 41.6/s, 560) | Similar bloat to default |
| `p0201` (982 / 1171 ms) | `default` | 2,230 (40, **20.5/s**, 277) | 2,955 (26, **10.7/s**, 264) | 8T slower than 1T; `48.8 ms/node` |
| | `cuts-heavy` | 5,472 (56, 11.1/s, 416) | 1,965 (42, 25.9/s, 484) | Deep SB + unpurged cuts hurt |
| | `heur-heavy` | 2,999 (43, 18.3/s, 277) | 3,093 (40, 15.7/s, 264) | LNS wastes 342 ms |
| | `fast-tree` | **1,211** (145, **126.4/s**, 182) | **540.5** (73, **148.6/s**, 179) | **2.17x FASTER than HiGHS at 8T!** |
| | `barrier-root` | 1,683 (28, 20.6/s, 235) | 1,494 (32, 24.4/s, 276) | Faster than default (0 ms LNS) |
| `opt1217` (32.7 / 34.5 ms) | `default` | 614.1 (3, 164 cuts) | 804.5 (3, 110 cuts) | `rcut=257 + rheu=152 + lns=153` ms |
| | `cuts-heavy` | 1,319.6 (3, 201 cuts) | 1,033.5 (3, 280 cuts) | `rcut=606 + lns=330` ms wasted |
| | `heur-heavy` | 1,425.5 (5, 122 cuts) | 1,666.8 (5, 110 cuts) | `lns=868-1041` ms wasted |
| | `fast-tree` | **116.1** (2, 50 cuts) | **176.1** (2, 50 cuts) | **5.3x faster** simply by cutting root bloat |
| | `barrier-root` | 595.8 (3, 151 cuts) | 545.0 (3, 166 cuts) | Same root bloat as default |
| `sp150x300d` (56.4 / 50.3 ms) | `default` | 3,309 (558, 178/s, 916) | 1,622 (482, 343/s, 871) | Root dual `62` vs HiGHS `68.12 -> 69` |
| | `cuts-heavy` | 9,528 (325, 36.4/s, 2198) | 5,338 (1023, 198/s, 5252) | Still root dual `62`; 5x slower tree |
| | `heur-heavy` | 5,393 (529, 104/s, 914) | 1,847 (484, 315/s, 877) | Primal already `69` at root |
| | `fast-tree` | 15,015 TL (14915, 999/s, 270) | 4,450 (21302, **4923/s**, 272) | Disabling adv cuts drops root dual `62 -> 56` |
| | `barrier-root` | **1,805** (290, 180/s, 1004) | **1,129** (284, 293/s, 995) | Half the nodes of default |
| `nexp-50-20-1-1` (105 / 104 ms) | `default` | 453.7 (65, 283 cuts) | 503.2 (52, 307 cuts) | Root dual ALREADY `29`, primal stuck at `30`! |
| | `cuts-heavy` | 1,981.8 (32, 565 cuts) | 446.4 (52, 545 cuts) | Still misses primal `29` at root |
| | `heur-heavy` | **93.3** (1, 80 cuts) | **88.5** (1, 80 cuts) | **FASTER than HiGHS! Closes at Node 1!** |
| | `fast-tree` | 15,014 TL (4186, db=23) | 15,065 TL (30135, db=23) | Disabling adv cuts drops root dual `29 -> 20` |
| | `barrier-root` | **120.8** (2, 240 cuts) | **117.3** (2, 240 cuts) | `bb_ms = 0.0` |
| `mod010` (507 / 440 ms) | `default` | **279.0** (1, 59 cuts) | **307.4** (1, 59 cuts) | Already beats HiGHS; 58% is `rheur=162 ms` |
| | `fast-tree` | 421.3 (1, 10 cuts) | **246.7** (1, 60 cuts) | Lighter heuristics saves 32 ms at 8T |

### 3.2 Root-Only Snapshot (`--node-limit 1`, 1T) vs HiGHS Root Bounds

| Instance | Pure LP | Opt | HiGHS Root Dual (InLP cuts) | `NM default` Root Dual (Cuts, ms) | `NM cuts-heavy` Root Dual (Cuts, ms) | `NM fast-tree` Root Dual (Cuts, ms) |
|---|---:|---:|---:|---:|---:|---:|
| `p200x1188c` | 5,678.6 | 15,078 | **11,639.6** (27) -> 9 restarts -> **15,078** | 9,934 (38, 77ms) | 10,087 (171, 511ms) | 5,922 (27, 34ms) |
| `dcmulti` | 183,975.5 | 188,182 | **186,860.3** (97 in LP / 1,969 gen) | **187,006.6** (**337 in LP**, 241ms) | **187,211.9** (**425 in LP**, 370ms) | 186,842.2 (188 in LP, 39ms) |
| `p0201` | 6,875.0 | 7,615 | **7,426.4** (33 in LP / 2,872 gen) | **7,455.0** (**200 in LP**, 207ms) | **7,465.0** (**215 in LP**, 458ms) | 7,325.0 (151 in LP, 45ms) |
| `opt1217` | -20.02 | -16 | **-16.0** (30 in LP, 33ms) | -16.0 (133, 268ms rcut + 363ms h/lns) | -16.0 (201, 631ms rcut) | -16.0 (50, 43ms rcut) |
| `sp150x300d` | 4.89 | 69 | **68.12 -> 69** (93 in LP, 56ms) | 62.0 (304 in LP, 42ms) | 62.0 (371 in LP, 79ms) | 56.0 (224 in LP, 13ms) |
| `nexp-50-20-1-1` | 12.03 | 29 | **29.0** (110 in LP, 105ms) | **29.0** (primal stuck at `30`!) | **29.0** (primal stuck at `30`!) | 20.0 (primal `29`, 202ms) |
| `f2gap40400` | 20,650.9 | 20,772 | **20,772** (25 in LP, 14.9ms) | 20,772 (160, 28ms rcut + 41ms rheu) | 20,772 (200, 23ms rcut + 38ms rheu) | **20,772** (100, **15.3ms total!**) |

**Critical Insight from Section 3.2**: On `dcmulti` and `p0201`, `native-milp` ALREADY produces a **STRONGER root dual bound than HiGHS** (`187,006.6` vs `186,860.3` on `dcmulti`; `7,455` vs `7,426.4` on `p0201`)! We are NOT losing `dcmulti` and `p0201` on root cut quality; we are losing them because we keep **3.5x to 10x more unpurged cuts in the LP** and spend **6x to 17x too much CPU per B&B node**! Conversely, on `p200x1188c` and `sp150x300d`, we ARE missing two specific things: **multi-node flow cut-set aggregation** and **root RCF-triggered in-place restarts**.

---

## 4. Exact Root-Cause Diagnosis per Instance

### 4.1 `p200x1188c` (15,008 ms TimeLimit vs HiGHS 743 ms 1T / 703 ms 8T, 1 node)

Structure: Fixed-charge network flow / CFLP with `200` pure-continuous flow-conservation equalities (`sum y_in - sum y_out = b_i`, `nnz` 6 to 80) and `1,188` 2-variable VUB rows (`y_e - 3950 * x_e <= 0`, `x_e in {0,1}`). Costs `[1000, 5000]`. Pure LP = `5678.61`, exact opt = `15078.0`.

**Why primal hits exact opt `15078` at root while dual stalls at `10436` (1T) / `10280` (8T):**
1. **HiGHS's exact winning mechanism (from `highs_log_p200x1188c_1t.txt`)**:
   - Round 1 root cuts lift dual from `5678.6 -> 11639.6` (`76` cuts generated, **only `27` kept in LP**), while sub-MIP LNS finds `15078`.
   - With gap `15078 - 11639.6 = 3438.4` and arc costs `[1000, 5000]`, reduced-cost fixing immediately fixes **29.2% of binary columns (`1188 -> 806`)**!
   - HiGHS immediately triggers a **Root In-Place Restart (re-presolve + fresh root cuts + RCF)** and repeats it **9 times at Node 0**:
     `1388x2376 -> 961x1574 (db 11711) -> 732x1182 (12180) -> 548x884 (12459) -> 276x447 (12938) -> 190x311 (13278) -> 116x183 (13598) -> 71x116 (13894) -> 41x65 (14502) -> 28x38 (15078)`.
   - Total HiGHS work: **1 node, 2,543 LP iters, 0 strong branching, 0.74s!**
2. **Exact `native-milp` failures**:
   - **Defect A (Zero Root Restarts, `restarts = 0`)**: `nm-root/src/cut_loop.rs` applies `apply_reduced_cost_fixing` in place, fixing hundreds of binaries at root, but `nm-root/src/lib.rs` NEVER re-presolves or restarts on fixed columns! Worse, because those fixings happened before `nm-restart`'s `HarvestingEvaluator` began, `HarvestingEvaluator` records `new_global_int_fixings = 0` during the B&B pilot (`pilot_nodes = 250`) and fires **zero restarts** (`restarts = 0` even after 11,758 nodes!). Even if a restart did fire, `crates/native-milp/src/solver.rs:785-851` skips `nm-root` cut separation and probing on `round_index >= 1`, and `RestartPolicyConfig::max_restarts` is capped at `2`!
   - **Defect B (Two-row flow aggregation 100% disabled on VUB arcs)**: In `crates/nm-cuts-adv/src/flow_cover.rs:725`:
     `if mip.var_types[j].is_integral() || !vub_table.get(j).is_empty() { continue; }`
     On `p200x1188c` (and `sp150x300d`, `nexp-50-20-1-1`), **every continuous arc `y_e` has a binary VUB `y_e <= 3950 x_e`**, so `!vub_table.get(j).is_empty()` skips **100% of all 200 flow-conservation rows**! Zero multi-node flow cut-sets are ever aggregated, causing `RootCutLoop` to stall after just `38` cuts (`49.9 ms`, dual `9934` vs HiGHS's Round-1 `11639.6`).
   - **Defect C (1T B&B speed only `61.4 nd/s` vs `3,596 nd/s` in `fast-tree` 8T)**: `177,297` LP iters across only `897` nodes (`198 iters/node`!) due to strong branching (`eta_rel = 6..8`, `probe_iter_limit = 64`), per-node `FlowVubTable::build` reconstruction, and `lns_ms = 606.9 ms` (`0` improvements because `15078` is already optimal!).

### 4.2 `dcmulti` (5,947 ms 1T / 5,584 ms 8T vs HiGHS 1,043 ms 1T / 1,405 ms 8T)

Structure: Multi-commodity network design (`290x548`, `75` binary, `473` continuous, `90` 2-var VUB rows). HiGHS presolves to `224x500` (`-66 rows, -48 cols`); `native-milp` presolves to `271x547` (`-19 rows, -1 col`).
- **Root dual bound is ALREADY better than HiGHS**: `NM default` reaches `187,006.6` (`cuts-heavy` `187,211.9`) vs HiGHS `186,860.3`.
- **Why `NM` takes 5.7x longer than HiGHS (`bb_ms = 5,318 ms` for only `115` nodes = `46.2 ms/node`!)**:
  1. **Unpurged dense root cuts**: `NM` hands **337 unpurged root cuts** permanently into B&B (`271 -> 608` LP rows, 2.24x bloat, with density guard disabled because `n_cols = 547 < max_abs_nnz_floor = 1000`!). HiGHS keeps only **97 active cuts** (`224 -> 321` rows).
  2. **Strong branching + per-node overhead**: `default` burns `301 LP iters/node` (`46.2 ms/node`, `21.6 nd/s` 1T / `67.0 nd/s` 8T). Switching to `fast-tree` (lighter SB `eta_rel=3, max_cand=24, probe_iter=40`, no `nm-cuts-adv`/`nm-heur-adv` per node, 188 cuts) boosts throughput **9.4x at 1T (`202.7 nd/s`) and 17.2x at 8T (`1,153.6 nd/s`)**, slashing 8T total time from **`5,584 ms -> 1,518 ms`** even with 5x more nodes!
  3. **Presolve gap**: HiGHS eliminates 66 rows / 48 cols (variable substitution on single-commodity flow equalities + dual fixing) vs `NM`'s 19 rows / 1 col.
  4. **Root primal gap**: `NM` leaves root with `obj = 188,361.8` (after `144 ms` root heur + `203 ms` LNS with `0` improvements), whereas HiGHS's sub-MIP LNS finds `188,182` at root -> tighter RCF/cutoff pruning -> only `9` nodes (1T) / `3` nodes (8T) vs `NM`'s `115` (1T) / `345` (8T).
  5. **Worse 8T node count (`345` vs `115`)**: `pseudocost_sync_interval = 16` (`nm-node/src/config.rs:153`) means 8 workers evaluate ~128 nodes with zero shared pseudocosts, duplicating unreliable strong-branching probes and exploring 3x more nodes.

### 4.3 `sp150x300d` (3,309 ms 1T / 1,622 ms 8T vs HiGHS 56.4 ms 1T / 50.3 ms 8T)

Structure: Fixed-charge network flow (`150` pure-continuous eq rows + `300` VUB rows `y_e <= 3049 * x_e`, identical family to `p200x1188c`, unit binary costs, opt = `69`).
- **Root cause 1 (Cut gap: root dual `62` vs HiGHS `68.12 -> 69`)**: Same bug as `p200x1188c` (`flow_cover.rs:725` skips 100% of VUB arcs in 2-row aggregation!). HiGHS separates 474 cuts (93 in LP) via multi-node flow/c-MIR aggregation + probing, lifting dual from `34.14 -> 68.12` (integral objective `ceil(68.12) = 69` -> **Node 1 Optimal in 50 ms!**). `NM` stalls at `62` in BOTH `default` and `cuts-heavy` -> forced into `558` B&B nodes (`3,138 ms`).
- **Root cause 2 (Presolve gap)**: HiGHS reduces `450x600 -> 269x416` (`-181 rows, -184 cols`); `NM` only reduces to `337x487` (`-113 rows, -113 cols`), missing 68 rows / 71 cols of degree-2 continuous flow node substitution (when a continuous flow node has 2 incident arcs `y_1 - y_2 = b`, substituting `y_1 = y_2 + b` eliminates the row and tightens VUBs).
- **Root cause 3 (B&B bloat)**: `304` unpurged root cuts (`337 -> 641` rows) + heavy SB/node cuts cap 1T throughput at `178 nd/s` vs `fast-tree`'s `999 nd/s` (1T) / `4,923 nd/s` (8T).

### 4.4 `p0201` (2,230 ms 1T / 2,955 ms 8T vs HiGHS 982 ms 1T / 1,171 ms 8T)

Structure: Pure binary network MIP (`133x201`, `1,923` nnz; reduced `107x195`).
- **Root dual is ALREADY stronger than HiGHS**: `7,455` (`NM default`) vs `7,426.4` (HiGHS), and `NM` already finds exact opt `7,615` at root!
- **Why `default` takes `2,230 ms` (1T) / `2,955 ms` (8T) while `fast-tree` 8T already beats HiGHS 2.17x (`540.5 ms`!)**:
  1. `200` unpurged dense root cuts nearly **triple** the LP row count (`107 -> 307` rows, 2.87x; HiGHS keeps only **17-33 cuts** in LP!).
  2. `default` spends `1,950 ms` on just `40` nodes (`48.8 ms/node`, `458 LP iters/node`!) due to `eta_rel = 6..8` strong branching on the 2.87x bloated LP + per-node `separate_node_cuts` + `WorkerDiveOracle` fresh solver allocations.
  3. At 8T, `default` gets **negative scaling (`2,955 ms` vs `2,230 ms`)** because `pseudocost_sync_interval = 16` never fires on a 26-node tree, so all 8 workers independently strong-branch from cold pseudocosts while contending on L3/simplex buffers.
  4. `root_cuts_ms` (`157-277 ms`) + `root_heur_ms` (`53-100 ms`) + `lns_ms` (`55-110 ms`, 0 improvements because `7615` is already optimal!) waste `~265-487 ms` at root vs `42 ms` in `fast-tree`.

### 4.5 `opt1217` (614 ms 1T / 805 ms 8T vs HiGHS 32.7 ms 1T / 34.5 ms 8T)

Structure: `64x769` (`768` binary + `1` continuous epigraph objective `x_0`, `48` set-partitioning eqs + `16` epigraph rows `sum 4*y_j >= x_0`, `min -x_0`). Root LP = `-20.02`, opt = `-16`.
- **92% of runtime (`562 ms / 614 ms`) is wasted BEFORE B&B starts (`bb_ms` is only `41 ms`, `3` nodes!)**:
  1. **Missing epigraph `ImplInt` promotion in `nm-root` AND `solver.rs`**: `detect_epigraph_implied_integers` exists in `crates/nm-node/src/lib.rs:647`, is ONLY called inside `solve_from_root_with_hooks`, and is **NEVER called by `nm-root` or `crates/native-milp/src/solver.rs`!** Thus `x_0` stays `Continuous` throughout `nm-root` (weakening GMI/c-MIR/StrongCG and hiding `ObjGranularity` inside `nm-root`), whereas HiGHS immediately promotes `x_0` to `implied int` and closes `opt1217` at Node 1 in `33 ms` (`500` LP iters).
  2. **Root cut loop burns `257 ms` hitting the 250 ms soft cap** running 14 rounds of all 8 separators (including 4-row aggregated c-MIR, FlowCover, StrongCG) while the LP bound stays degenerate at `-20.02` without `x_0 >= 17` refutation!
  3. **Root heuristics burn `152 ms` + post-root LNS burns `153 ms` (0 improvements)** trying to improve `-16` (already exact opt!) because the 25% LP gap (`-20.02` vs `-16`) bypasses the `gap <= 0.01` heuristic skip and `min_gap_to_run = 0.001` LNS skip.
  4. Moving `detect_epigraph_implied_integers` + 1-shot `run_global_obj_refutation` into `nm-root` (triggered once rounding hits `-16` and cuts stall for 1 round) will close `opt1217` in **~25-35 ms** (matching/beating HiGHS).

### 4.6 `nexp-50-20-1-1` (454 ms 1T / 503 ms 8T vs HiGHS 105 ms 1T / 104 ms 8T)

Structure: Network expansion (`540x490`, `245` binary, `245` continuous with `245` VUB rows `y_e <= 33 * x_e`, opt = `29`).
- **Smoking gun from `--node-limit 1` and `heur-heavy`**:
  - `NM default` ALREADY proves the exact optimal dual bound **`29.0` at Node 1** in `rcut = 29.4 ms`, but its root primal is stuck at **`30`** (1 unit off)!
  - Then post-root LNS burns **`123.2 ms` with `0` improvements** (failed to improve `30 -> 29`), and B&B runs `65` nodes (`213.3 ms`) just to find primal `29`!
  - Meanwhile, **`heur-heavy` finds `29` at the root and solves `nexp-50-20-1-1` at Node 1 in `93.3 ms` (1T) / `88.5 ms` (8T) - ALREADY FASTER THAN HiGHS (`104 ms`)!**
  - Why did `default` miss `29` at root? In `nm-root/src/lib.rs:1071-1143`, post-cut heuristics cap diving to `800` iters / `40 ms` and skip FP2 whenever ANY incumbent exists (`incumbent.is_none()`), and post-root LNS skips `LocalBranching` / small-radius RINS when `inc` is only 1 integer unit above `dual_bound` (`obj - db == 1`, where fixing `obj <= 29` immediately turns LNS/diving into a tiny feasibility problem!).

### 4.7 `f2gap40400` (75.7 ms 1T vs HiGHS 14.9 ms 1T) & Other Fast Instances (`mod010`, `khb05250`, `supportcase16`)

- **`f2gap40400`**: `parse=0.6ms, pre=1.7ms, rlp=1.0ms`, **`rcut=31.8ms` (160 cuts, 1,913 iters)**, **`rheur=40.3ms`**, `bb=0ms`.
  - Rounding finds exact opt `20772` immediately (`gap = 0.58%` against LP `20650.9`). Yet `nm-root/src/lib.rs:1071` ONLY sets `tight_polish_only` when `is_post_cuts && gap <= 0.005`! So pre-cut `run_adv_heuristics` ALWAYS runs `clique_round + undercover + local_search` for `40.3 ms` even at `0.58%` gap!
  - Disabling unnecessary pre-cut adv-heuristics (`fast-tree`) already drops `f2gap40400` from **`75.7 ms -> 15.3 ms`** (`rheur = 0.1 ms`), matching HiGHS (`14.9 ms`)!
- **`mod010`** (`279 ms` vs HiGHS `507 ms`): already beats HiGHS, and `161.7 ms` (58%!) is `root_heur_ms` (plus `53.8 ms` presolve). Trimming pre-cut adv-heuristics when LP gap is `< 1%` (`6532 -> 6548` is `0.24%` gap!) cuts `mod010` to **~130-150 ms**.
- **`supportcase16`** (`84.3 ms` vs HiGHS `61.5 ms`): `40.7 ms` is `presolve_ms` (extended presolve probing + symmetry on a `130x319` binary MIP) and `31.0 ms` is `root_cuts_ms` (`314` cuts vs HiGHS `69` total LP iters!).
- **`khb05250`** (`273 ms` vs HiGHS `297 ms`): `125.8 ms` `root_cuts_ms` + `59.4 ms` `root_heur_ms` + `55.3 ms` `lns_ms` + `13.0 ms` `bb_ms`. Root RCF restarts (HiGHS did 4 root restarts `100x1299 -> 72x821`) + tighter heuristic gating will push `khb05250` under `140 ms`.

---

## 5. Quantified Cost Breakdown Across the 4 Systemic Bottlenecks

| Bottleneck Bucket | Measured Time Share on Slow Tier 1 Instances | Concrete Code Location(s) |
|---|---|---|
| **(a) Unpurged dense root cuts bloating B&B LP rows** | **~55-70% of B&B time** on `dcmulti`, `p0201`, `sp150x300d` (`dcmulti`: 337 cuts -> 2.24x rows; `p0201`: 200 cuts -> 2.87x rows; `cuts-heavy` 425 cuts doubles `dcmulti` from 5.9s -> 11.3s and `p0201` from 2.2s -> 5.5s). | `crates/nm-root/src/cut_loop.rs:124-126` (`max_abs_nnz_floor = 1_000`, `max_density = 0.50` disables density guard for all `n_cols <= 1000`); `crates/nm-root/src/cut_loop.rs:846-852` & `nm-root/src/lib.rs:888` (zero slack-cut purging in cut loop or before B&B handoff). |
| **(b) Over-budgeted root heuristics, LNS, & probing/presolve** | **58-92% of total time** on root-solved / tiny-tree instances: `opt1217` `562/614 ms` (92%), `mod010` `162/279 ms` (58%), `f2gap40400` `40.3/75.7 ms` (53%), `khb05250` `115/273 ms` (42%), `nexp` `204/454 ms` (45%), `supportcase16` `41/84 ms` pre (48%). | `crates/nm-root/src/lib.rs:1071-1160` (pre-cut `nm-heur-adv` + diving always run even at `<1%` gap; post-cut repeats); `crates/native-milp/src/config.rs:138-142` (`post_root.time_budget_s = 0.12` runs even when primal is already optimal or 0.5% gap); `crates/nm-root/src/lib.rs` (missing epigraph `ImplInt` + single-obj refutation). |
| **(c) Strong branching, per-node allocs, & parallel sync lag** | **~6x-17x per-node slowdown** in `default` vs `fast-tree`: `dcmulti` `46.2 -> 4.9 ms/node` (1T) / `14.9 -> 0.87 ms/node` (8T); `p0201` `48.8 -> 7.9 ms/node` (1T) & `2,955 -> 540.5 ms` (8T). | `crates/nm-node/src/config.rs:117-153` (`eta_rel=6..8`, `max_candidates=40`, `probe_iter_limit=64`, `pseudocost_sync_interval=16`); `crates/nm-node/src/evaluator.rs:1730-1830` (rebuilds `FlowVubTable` & cut generators every node `depth<=3`); `evaluator.rs:3799-3829` (`WorkerDiveOracle` clones bloated LP + `DualSimplexSolver::new` per LP solve). |
| **(d) Cut generation & root-restart gaps** | **100% of the `15,008 ms` timeout on `p200x1188c`** and **95% of `3,309 ms` on `sp150x300d`**: zero root RCF restarts (`restarts=0` on `p200x1188c` vs HiGHS's 9 root restarts) + `flow_cover.rs:725` skipping 100% of VUB arcs in 2-row aggregation + missing degree-2 flow node presolve substitution on `sp150x300d` & `dcmulti`. | `crates/nm-root/src/lib.rs` (no root RCF restart/re-presolve loop); `crates/native-milp/src/solver.rs:785-851` (restarts skip `nm-root` cuts/probing); `crates/nm-cuts-adv/src/flow_cover.rs:725` (`!vub_table.get(j).is_empty()` blocks all network cut-set aggregation); `crates/nm-restart/src/policy.rs:64` (`max_restarts = 2`, `pilot_nodes = 250`). |

---

## 6. Ranked Concrete Fixes for Wave 4B

Target: **15/15 Tier 1 solved** AND **SGM(1s) < 0.216s (8T) / < 0.251s (1T)**. Conservative projected SGM(1s) after Fixes #1 to #6: **`~0.137s` (1T) / `~0.116s` (8T)** (nearly 2x faster than HiGHS).

### Fix #1 (P0 - Unlocks `p200x1188c` 15,008 ms -> ~450 ms, helps `khb05250`, `sp150x300d`, `p0201`): Root RCF-Triggered In-Place Restart Loop
- **Where**: `crates/nm-root/src/lib.rs` (post-cut / post-RCF loop) and `crates/native-milp/src/solver.rs` (also after post-root LNS finds a better incumbent).
- **What**:
  1. Whenever root RCF + probing fix `>= max(10, 10% of active integer cols)` (matching HiGHS's `11%-33%` restart trigger), compose a fresh algebraic `nm-presolve` pass onto `ComposedUndo`, re-extract probing VUBs/cliques on the shrunken matrix, warm-solve root LP, and run another fast cut + RCF round (up to `max_root_restarts = 10` as long as active integers shrink by `>= 10%` and total root restart time `< 1.0s`).
  2. When post-root LNS improves the incumbent, re-run `apply_reduced_cost_fixing` and allow a root restart if `>= 10%` of active integers fix!
  3. On `p200x1188c`, once root cuts + LNS give `inc = 15078` and `db >= 11,000`, cascading RCF restarts will collapse `1388x2376 -> ~30x40` and prove optimality at **Node 1 in ~400-550 ms**.

### Fix #2 (P0 - Cuts `dcmulti` 5.9s -> ~0.6s, `p0201` 2.2s -> ~0.4s, `sp150x300d` 3.3s -> ~0.3s): Root Cut Purging + True Density Guard
- **Where**: `crates/nm-root/src/cut_loop.rs:124-126, 846-950`, `crates/nm-root/src/lib.rs` (before returning `RootResult`), `crates/nm-cuts-comb/src/pool.rs`.
- **What**:
  1. Fix the disabled density guard in `CutLoopConfig::default()`: drop `pool.max_abs_nnz_floor` from `1_000` to `40` and `pool.max_density` from `0.50` to `0.25` (with a hard cap `nnz <= max(50, 0.20 * n_cols)` for cuts kept into B&B).
  2. **Purge inactive/slack root cuts** after every 2 cut rounds (via `DualSimplexSolver::remove_rows` or rebuilding clean `working_mip` + basis from active cuts) AND **mandatorily purge all non-binding cuts before handing `reduced_mip` to B&B**: keep ONLY cuts whose row slack at the final root LP optimum is `<= 1e-5` OR `|dual[r]| > 1e-8`, capped at `min(120, max(32, base_n_rows / 2))` sorted by `|dual|`.
  3. This immediately cuts B&B LP rows on `dcmulti` (`608 -> ~340`), `p0201` (`307 -> ~140`), and `sp150x300d` (`641 -> ~400`), matching HiGHS's `InLp` footprint (`17-97` active cuts).

### Fix #3 (P0 - Closes `sp150x300d` 3,309 ms -> ~50 ms and lifts `p200x1188c` Round-1 dual `9,934 -> ~11,600+`): Multi-Node Flow Cut-Set Aggregation & Degree-2 Flow Presolve
- **Where**: `crates/nm-cuts-adv/src/flow_cover.rs:725`, `crates/nm-cuts-gmi/src/mir.rs:420-445`, and `crates/nm-presolve/src/` (substitution pass).
- **What**:
  1. In `FlowCoverGenerator::separate_two_row_aggregated` (`flow_cover.rs:725`), **remove** the `|| !vub_table.get(j).is_empty()` block! Instead, prioritize canceling fractional/interior continuous flow arcs (`y_e^* > 1e-5`, opposite signs `+1`/`-1` across two flow-conservation rows) even when `y_e` has a binary VUB `y_e <= u_e x_e`! Extend to 2-to-4-row connected network subset (cut-set) aggregation on tight flow rows (greedy BFS adding the adjacent row with largest canceled flow `y_e^*` and smallest net boundary arc count, capped at `max_agg_rows = 4`, `max_row_nnz = 120`).
  2. In `MirGenerator` (`mir.rs:420`), raise `max_agg_seeds` from `64` to `min(n_rows, 200)` on sparse flow models (`avg_row_nnz <= 12`) and run continuous-variable elimination on interior VUB-linked flow vars (not only unlinked ones), producing multi-node network cut-set c-MIR inequalities (`sum_{e in delta(S)} x_e >= ceil(|b(S)| / u)`).
  3. In `nm-presolve`, enable safe **degree-2 continuous equality substitution** (when a continuous variable `y` appears in only 1 equality row + 1 VUB row, or a flow node equality has 2 continuous vars `y_1 - y_2 = b`), closing the presolve gap on `sp150x300d` (`337x487 -> ~269x416`) and `dcmulti` (`271x547 -> ~224x500`).

### Fix #4 (P1 - 6x to 17x faster B&B per node + true 8T scaling on `dcmulti`, `p0201`, `sp150x300d`): Eliminate Per-Node Allocations, Trim Strong Branching, & Tighten Parallel Pseudocost Sync
- **Where**: `crates/nm-node/src/config.rs`, `crates/nm-node/src/evaluator.rs:1450-1850, 3799-3829`, `crates/native-milp/src/config.rs`.
- **What**:
  1. **Pre-allocate and cache `FlowVubTable` once in `BcSharedContext`** (instead of rebuilding `FlowVubTable::build` + `FlowCoverGenerator` + `ImpliedBoundGenerator` + `StrongCgGenerator` from scratch on every node `depth <= 3` in `evaluator.rs:1730-1830`!).
  2. **Eliminate `WorkerDiveOracle` LP cloning & cold `DualSimplexSolver::new`** (`evaluator.rs:3799-3829`): either reuse a thread-local incremental `DualSimplexLpOracle` on `base_mip` (without bloated root cuts), or restrict `run_adv_node_heuristics` to zero-LP `clique_rounding` on non-root nodes (`depth > 0`) and only run LP polish when `n_frac <= 4` and `gap > 0.01`.
  3. **Tune default strong branching** in `BcNodeConfig::default()` (`nm-node/src/config.rs`):
     - `eta_rel_default: 6 -> 4`, `eta_rel_max: 8 -> 5`, `eta_rel_min: 4 -> 2`
     - `max_candidates: 40 -> 20`, `probe_iter_limit: 64 -> 32`, `lookahead: 4 -> 3`, `sb_iter_ratio_limit: 0.50 -> 0.25`
     - `adv_cut_max_depth: 3 -> 1` (keep `nm-cuts-adv` at root/depth 1 only; rely on fast GMI + Cover at depth 2-3).
  4. **Fix parallel pseudocost starvation**: lower `pseudocost_sync_interval` from `16 -> 2` during the first 128 global nodes (then relax to `8`), so all 8 workers share strong-branching observations immediately on small/medium trees (`p0201`, `dcmulti`, `sp150x300d`).

### Fix #5 (P1 - Slashes `opt1217` 614 ms -> ~30 ms, `f2gap40400` 76 ms -> ~15 ms, `mod010` 279 ms -> ~140 ms, `nexp-50-20-1-1` 454 ms -> ~75 ms): Root Epigraph `ImplInt` + Adaptive Root Heuristic/LNS Gating
- **Where**: `crates/nm-root/src/preprocess.rs`, `crates/nm-root/src/lib.rs:1060-1180`, `crates/native-milp/src/solver.rs:150-320, 750-900`.
- **What**:
  1. **Run `detect_epigraph_implied_integers` inside `RootPreprocessor::run` AND compute `ObjGranularity` inside `nm-root`** (so `opt1217`'s `x_0` is `Integer` during root cuts and root dual bounds are immediately rounded by granularity!).
  2. **Move 1-shot `run_global_obj_refutation` into `nm-root`**: when `single_obj_col` is present, an incumbent exists, and root cuts stall for 1 round, test `obj <= strict_improve_cutoff(inc)` immediately at root (closes `opt1217` in ~25-35 ms without wasting `257 ms` cuts + `152 ms` heur + `153 ms` LNS!).
  3. **Fix pre-cut heuristic gating (`nm-root/src/lib.rs:1071`)**:
     - If fast rounding (`< 1 ms`) already yields an incumbent with `gap <= 0.02` (2%, e.g. `f2gap40400` at `0.58%`, `mod010` at `0.24%`), **SKIP pre-cut `nm-heur-adv` and diving completely**! Go straight to cuts, and only run post-cut heuristics if cuts fail to close the gap.
     - Tighten pre-cut `adv_time_budget_s` (`0.08 -> 0.025`) and `diving_time_budget_s` (`0.08 -> 0.030`) when `n_cols <= 3000`.
  4. **Smart gap-1 primal push & post-root LNS gating**:
     - When `ObjGranularity` exists and `inc - dual_bound == step` (e.g. `nexp-50-20-1-1` with `obj = 30, db = 29`), add a temporary objective cutoff `obj <= dual_bound` during post-cut diving / 1-round RINS (time cap `30 ms`) so it immediately finds `29` at root (`88 ms` instead of `454 ms`), and cap `post_root.time_budget_s` to `min(0.06, 2.0 * root_lp_and_cuts_s)` when an incumbent already exists and `n_rows < 500` so LNS never burns `153 ms` on a `30 ms` instance like `opt1217`.

### Fix #6 (P2 - Saves `20-35 ms` on `supportcase16` and `mod010`): Fast-Bail Root Presolve / Probing / Cut Overhead on Small Instances
- **Where**: `crates/nm-root/src/preprocess.rs:64-78, 469-505` and `crates/nm-root/src/cut_loop.rs`.
- **What**:
  1. Skip `FlowCover` and `ImpliedBound` (non-probing row scans) automatically when the MIP is pure binary (`has_cont == false`, e.g., `f2gap40400`, `p0201`, `mod010`, `supportcase16`) - zero wasted scans on pure-binary knapsacks/set-partitioning.
  2. Cap `RootCutLoop` per-round cuts dynamically to `min(60, max(20, base_n_rows / 2))` and stop early after 1 stalled round if `cuts_added >= 2 * base_n_rows`.
  3. On small instances (`n_cols <= 400, nnz <= 1500`), lower `symmetry.max_time_us` from `25_000` to `8_000` and cap `extended_presolve` inner probing to `1` outer round when Round 1 yields `< 5%` reductions (trims `supportcase16` `presolve_ms` from `40.7 ms -> ~15 ms`).

---

## 7. Projected Tier 1 Scoreboard After Wave 4B Fixes

| Instance | Current 1T / 8T (ms) | HiGHS Clean 1T / 8T (ms) | Projected Wave 4B 1T / 8T (ms) | Primary Fix(es) |
|---|---:|---:|---:|---|
| `f2gap40400` | 75.7 / 41.6* | 14.9 / 14.7 | **15 / 15** | #5 (pre-cut heur skip), #6 (skip FlowCover) |
| `gr4x6` | 9.5 / 6.0* | 24.8 / 22.9 | **8 / 8** | Already 2.6x faster |
| `opt1217` | 614.1 / 486.2* | 32.7 / 34.5 | **35 / 35** | #5 (root `ImplInt` + refutation + heur/LNS cap) |
| `flugpl` | 37.1 / 29.9* | 53.1 / 51.2 | **30 / 25** | #2, #4 |
| `gt2` | 32.2 / 25.3* | 56.8 / 55.0 | **20 / 20** | #5 |
| `supportcase16` | 84.3 / 67.0* | 61.5 / 60.6 | **55 / 55** | #6 (probing/sym cap), #2 |
| `sp150x300d` | 3,309 / 997* | 56.4 / 50.3 | **60 / 50** | #3 (multi-node flow cuts + deg-2 presolve), #1 |
| `neos-5192052-neckar` | 28.4 / 27.7* | 94.8 / 84.6 | **25 / 25** | Already 3.3x faster |
| `b-ball` | 84.3 / 85.6* | 81.8 / 52.3 | **55 / 50** | #5, #2 |
| `nexp-50-20-1-1` | 453.7 / 408.8* | 104.9 / 103.7 | **80 / 75** | #5 (cutoff-guided root dive), #3 |
| `khb05250` | 273.4 / 213.0* | 296.9 / 289.7 | **140 / 130** | #1 (root RCF restarts), #5 |
| `mod010` | 279.0 / 237.3* | 506.7 / 440.3 | **150 / 145** | #5 (skip pre-cut adv heur at 0.24% gap) |
| `p200x1188c` | 15,008 TL / 15,048 TL | 742.9 / 703.2 | **500 / 450** | #1 (root RCF restart cascade), #3 (cut-set flow cuts) |
| `p0201` | 2,230 / 1,558* | 982.1 / 1,171.2 | **500 / 350** | #2 (cut purging), #4 (SB + sync_interval=2) |
| `dcmulti` | 5,947 / 4,472* | 1,043.1 / 1,404.9 | **600 / 450** | #2 (cut purging), #4 (SB + no per-node allocs), #3 |
| **Solved / SGM(1s)** | **14/15 (`0.761s` / `0.651s`)** | **15/15 (`0.237s` / `0.216s`)** | **15/15 (`0.137s` / `0.116s`)** | **Beats HiGHS by ~1.7x-1.9x on SGM(1s)** |

`*` 8T baseline column uses uncontended `wave3b_t1_final.csv` solve times where our diagnostic 8T sweep had transient background contention.
