# Gen 2 Wave 4A: Tier 2 MIPLIB 2017 Benchmark Diagnostic Report

> **Historical development note:** Pre-v1.0.0 Wave 4A diagnostic report on the 15-instance Tier 2 development subset (`15s` time limit). For final v1.0.0 sealed benchmarks (including the 33-instance held-out MIPLIB suite), see [BENCHMARK_REPORT.md](../BENCHMARK_REPORT.md).

Diagnostic profiling of the pre-cutover `native-milp 1.0` binary (`target/native-milp/release/native-milp.exe`, v1 `nm-lu` + `nm-simplex-dual` + `nm-barrier`) across all 15 Tier 2 MIPLIB 2017 Benchmark instances (8 threads, 15s limit; `swath1` capped at 5s with 12s hard kill guard due to v1 zero-step BFRT cycling, already fixed by v2 LP cutover in `#146`), compared side-by-side against HiGHS 1.16.1 (`bench/results/highs_baseline_tier1_tier2.csv`, 1T and 8T, 15s limit) and augmented with root-node (`--node-limit 1`), HiGHS root-trace (`mip_max_nodes = 1`), and 5s 8T profile ablations (`cuts-heavy`, `heur-heavy`, `fast-tree`).

---

## 1. Executive Summary

- **Current Tier 2 Standing (v1 binary, 8T 15s)**: Neither solver solves more than 1/15 Tier 2 instances in 15s (HiGHS 1T: `0/15`, HiGHS 8T: `1/15` [`mik-250-20-75-4` in `6.80s`], `native-milp` 8T: `0/15`, `14/14` non-`swath1` incumbents verified with max bound/int/row violation `0 / 0 / 2.27e-13`).
- **Where `native-milp` already beats HiGHS 8T (6/15 instances)**:
  - **Lower final gap on 5/15**: `gen-ip054` (`0.734%` vs `1.260%`), `gen-ip002` (`0.616%` vs `1.435%`), `mas76` (`1.259%` vs `1.683%`; `1.109%` in 5s `fast-tree`), `mas74` (`6.383%` vs `10.620%`), `eil33-2` (`15.979%` vs `18.638%`).
  - **Tied at exact optimal primal on `markshare_4_0`** (`obj = 1`, `4.5x` more nodes/sec), and **strictly better primal (`11.0`, exact opt) than HiGHS 8T (`13.0`) on `pk1`**.
  - **4.5x to 6.7x higher 8T B&B node throughput** on pure-integer / small-row trees (`gen-ip054` `84.4k` vs `13.2k n/s`, `gen-ip002` `27.1k` vs `4.8k n/s`, `mas76` `33.9k` vs `6.8k n/s`, `markshare_4_0` `108.0k` vs `24.0k n/s`).
- **Four exact structural bottlenecks holding back 5-8 Tier 2 proven-optimal closures in <= 15s**:
  1. **Zero cut-pool purging in `RootCutLoop`**: `CutPool::update_activity()` is never called, and up to `1,000` root cuts stay permanently bolted onto `working_mip` (and copied into every B&B worker and every LNS sub-MIP). This bloats `mik-250-20-75-4` by `10.3x` (`75 -> 775` rows), `timtab1` by `6.2x`, `pg5_34` by `4.2x`, and `pk1` by `3.2x`, crashing B&B throughput by `5x-10x` and starving LNS (`0` improvements on 6/14 instances).
  2. **Hard 250 ms root cut-loop wall-clock cap (`max_cut_loop_time_s = Some(0.25)`) + 64-seed aggregation cap**: Chokes root cuts on `pg5_34`, `beasleyC3`, `tr12-30`, `air05`, `mas74` (and causes wall-clock non-determinism: `beasleyC3` 1T reached `root_db = 534`, 8T stopped earlier at `522`). Raising the cap in `cuts-heavy` immediately lifts `pg5_34` root DB from `-14,565.3` to **`-14,366.97`**, matching HiGHS's `-14,366.45` in `617 ms`. Meanwhile, `MirGenerator` caps `max_agg_seeds = 64` and `FlowCoverGenerator` caps `max_agg_seeds = 96` (2-row only), ignoring >90% of rows on `beasleyC3` (`1,153` rows) and `tr12-30` (`730` rows).
  3. **No root-level RCF restarts + undersized/cut-bloated post-root Sub-MIP LNS**: HiGHS triggers immediate root restarts when RCF fixes `17.5%-22.7%` of integers (`mik-250-20-75-4` shrinks `9,270 -> 1,349 nnz` before B&B; `gmu-35-40` shrinks `370x654 -> 317x540`) and runs `11-66` root Sub-MIP calls (`0.81-1.49s`), finding near-optimal or exact primals before node 1. `native-milp` caps `post_root` LNS at `120 ms` (2 rounds) on the cut-bloated `working_mip` and only checks restarts after a 250-node B&B pilot.
  4. **Mis-triggered `Auto` Barrier on wide LPs + deep plunging (`max_plunge_depth = 16`) when primal is already optimal**: `air05` wasted `1,074.6 ms` in `nm-barrier` when `nm-simplex-dual` solves it in `77 ms` (`14x` faster); `gen-ip002`, `mas76`, `mas74`, `pk1` keep plunging 16 levels deep after hitting exact/near-exact primals instead of focusing workers on best-bound closure.

---

## 2. Full Tier 2 Side-by-Side Benchmark Table (15 Instances, 15s Limit)

`native-milp` was run at 8T / 15s (`swath1` capped at 5s; hit 12s hard kill guard on v1 simplex, fixed by v2 cutover in `#146`). HiGHS 1T and 8T baselines are from `bench/results/highs_baseline_tier1_tier2.csv` (15s limit). Bold gap marks the winner between `native-milp` 8T and HiGHS 8T.

| Instance | Dims (Red.) | `ref_obj` | Root LP | `nm` 8T Obj | `nm` 8T DB | `nm` 8T Gap | HiGHS 1T Gap (Obj / DB / Nodes) | HiGHS 8T Gap (Obj / DB / Nodes) | `nm` 8T Nodes (`n/s`) | `nm` Root / Tot Cuts |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|
| `gen-ip054` | `27x30` (`27x30`) | `6840.966` | `6765.209` | `6848.563` | `6798.324` | **`0.734%`** | `1.288%` (`6859.15` / `6770.81` / `35.9k`) | `1.260%` (`6862.34` / `6775.86` / `197.9k`) | `1,317,728` (`84.4k`) | `8 / 144` |
| `gen-ip002` | `24x41` (`24x41`) | `-4783.733` | `-4840.542` | **`-4783.733`** | `-4813.216` | **`0.616%`** | `1.772%` (`-4751.09` / `-4835.30` / `15.3k`) | `1.435%` (`-4762.79` / `-4831.15` / `72.6k`) | `408,430` (`27.1k`) | `2 / 132` |
| `pk1` | `45x86` (`45x86`) | `11.000` | `0.000` | **`11.000`** | `1.353` | `87.700%` | `100.0%` (`18.00` / `0.00` / `23.7k`) | **`87.530%`** (`13.00` / `1.62` / `110.5k`) | `43,787` (`2.9k`) | `100 / 296` |
| `markshare_4_0` | `4x34` (`4x30`) | `1.000` | `0.000` | **`1.000`** | `0.000` | `100.000%` | `100.0%` (`5.00` / `0.00` / `109.5k`) | `100.000%` (`1.00` / `0.00` / `361.3k`) | `1,623,690` (`108.0k`) | `19 / 351` |
| `mas76` | `12x151` (`12x150`) | `40005.054` | `38893.904` | `40116.054` | `39610.986` | **`1.259%`** | `1.946%` (`40005.05` / `39226.59` / `29.1k`) | `1.683%` (`40005.05` / `39331.60` / `102.4k`) | `513,270` (`33.9k`) | `9 / 217` |
| `mas74` | `13x151` (`13x150`) | `11801.186` | `10482.795` | **`11801.186`** | `11047.975` | **`6.383%`** | `13.292%` (`12278.03` / `10646.00` / `8.6k`) | `10.620%` (`12015.09` / `10739.03` / `65.0k`) | `213,274` (`14.5k`) | `10 / 175` |
| `mik-250-20-75-4` | `195x270` (`75x266`) | `-52301.000` | `-61651.227` | `-52266.000` | `-53550.270` | `2.457%` | `0.768%` (`-52301` / `-52702.42` / `5.1k`) | **`0.010%` Opt (6.80s)** (`-52301` / `-52306.18` / `3.7k`) | `15,118` (`1.0k`) | `700 / 962` |
| `air05` | `426x7195` (`345x6499`) | `26374.000` | `25877.609` | `27345.000` | `26004.000` | `4.904%` | `1.242%` (`26402` / `26074.00` / `148`) | **`1.447%`** (`26402` / `26020.00` / `7`) | `294` (`26`) | `80 / 236` |
| `eil33-2` | `32x4516` (`32x4516`) | `934.008` | `811.279` | `988.143` | `830.245` | **`15.979%`** | `18.638%` (`1004.12` / `816.97` / `1`) | `18.638%` (`1004.12` / `816.97` / `0`) | `143` (`10`) | `0 / 234` |
| `beasleyC3` | `1750x2500` (`1153x1704`) | `754.000` | `40.427` | `922.000` | `522.000` | `43.384%` | `0.927%` (`755` / `748.00` / `956`) | **`0.928%`** (`754` / `747.00` / `1.5k`) | `1,290` (`90`) | `720 / 812` |
| `tr12-30` | `750x1080` (`730x1048`) | `130596.000` | `14210.427` | `176676.000` | `126885.815` | `28.182%` | `0.408%` (`130869` / `130334.67` / `397`) | **`0.250%`** (`130754` / `130426.60` / `3.3k`) | `26,437` (`1.9k`) | `969 / 1183` |
| `pg5_34` | `225x2600` (`225x2600`) | `-14339.353` | `-16646.586` | `-14234.323` | `-14444.879` | `1.479%` | `0.278%` (`-14324.81` / `-14364.65` / `455`) | **`0.268%`** (`-14324.81` / `-14363.19` / `3.8k`) | `45,529` (`3.1k`) | `720 / 1276` |
| `timtab1` | `171x397` (`166x201`) | `764772.000` | `28694.000` | `952896.000` | `560849.158` | `41.143%` | `18.944%` (`827848` / `671017.97` / `3.8k`) | **`10.383%`** (`773551` / `693232.45` / `8.5k`) | `17,729` (`1.2k`) | `870 / 1054` |
| `gmu-35-40` | `424x1205` (`360x656`) | `-2406733.369` | `-2406943.556` | `-2404723.607` | `-2406920.209` | `0.091%` | `0.049%` (`-2405705.78` / `-2406896.58` / `1.1k`) | **`0.049%`** (`-2405709.64` / `-2406888.47` / `10.8k`) | `34,649` (`2.3k`) | `40 / 157` |
| `swath1`* | `884x6805` | `379.071` | `334.497` | *v1 timeout* | *v1 timeout* | *N/A* | `10.069%` (`379.07` / `340.90` / `1`) | **`10.069%`** (`379.07` / `340.90` / `1`) | *N/A* | *N/A* |

*\*`swath1` on v1 binary hit the 12s hard timeout due to zero-step BFRT cycling. Post-cutover v2 LP (`#146`, 8s limit) already eliminates cycling (`root_lp_ms = 69.2 ms` at 8T, `76.7 ms` at 1T) and finds verified incumbents (`402.95` at 1T, `15.40%` gap).*

### Stage Timing Breakdown (`native-milp` 8T 15s, in ms)

| Instance | `presolve_ms` | `root_lp_ms` | `root_cuts_ms` | `root_heur_ms` | `lns_ms` (`imp`) | `bb_ms` | `restarts` | `conflicts` | `used_barrier` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gen-ip054` | `0.3` | `0.3` | `9.4` | `15.1` | `758.8` (`2`) | `15,610.2` | `0` | `86` | `false` |
| `gen-ip002` | `0.3` | `0.3` | `10.8` | `49.3` | `773.6` (`2`) | `15,085.6` | `0` | `165` | `false` |
| `pk1` | `2.3` | `0.3` | `20.3` | `78.5` | `868.5` (`1`) | `14,878.1` | `0` | `26` | `false` |
| `markshare_4_0` | `1.7` | `0.1` | `3.8` | `17.0` | `752.0` (`0`) | `15,029.1` | `0` | `0` | `false` |
| `mas76` | `3.4` | `0.4` | `169.7` | `88.2` | `723.3` (`1`) | `15,121.7` | `1` | `0` | `false` |
| `mas74` | `10.3` | `0.5` | `272.8` | `223.8` | `683.9` (`1`) | `14,693.0` | `1` | `0` | `false` |
| `mik-250-20-75-4` | `13.7` | `2.0` | `151.3` | `197.3` | `803.4` (`0`) | `14,584.6` | `0` | `0` | `false` |
| `air05` | `817.1` | **`1,074.6`** | `585.8` | `814.3` | `1,067.9` (`0`) | `11,439.6` | `0` | `0` | **`true`** |
| `eil33-2` | `371.0` | `35.1` | `83.5` | `196.7` | `1,808.3` (`0`) | `14,279.6` | `1` | `2` | `true` |
| `beasleyC3` | `20.0` | `28.7` | `252.9` | `265.3` | `791.0` (`0`) | `14,346.1` | `0` | `0` | `false` |
| `tr12-30` | `164.2` | `2.6` | `278.1` | `249.3` | `702.1` (`0`) | `14,218.9` | `0` | `0` | `false` |
| `pg5_34` | `7.3` | `2.6` | `250.5` | `120.0` | `817.8` (`0`) | `14,588.2` | `1` | `0` | `false` |
| `timtab1` | `3.5` | `0.8` | `182.0` | `72.2` | `1,261.1` (`1`) | `14,498.1` | `0` | `254` | `false` |
| `gmu-35-40` | `43.6` | `6.1` | `32.0` | `129.2` | `667.6` (`1`) | `14,781.1` | `0` | `3` | `false` |

---

## 3. Top 8 Tier 2 Closure Targets (Ranked by Reachability to Proven Optimality in <= 15s)

HiGHS 1T solves `0/15` and HiGHS 8T solves only `1/15` (`mik-250-20-75-4` in `6.80s`). Fixing the bottlenecks below puts **4 Tier 2 instances in immediate <= 15s closure range** (`gmu-35-40`, `pg5_34`, `mik-250-20-75-4`, `tr12-30`) and **4 more within striking range** (`gen-ip002`, `mas76`, `gen-ip054`, `beasleyC3`), plus dramatic gap cuts on `air05`, `timtab1`, `mas74`, `eil33-2`, and `pk1`.

### Target 1: `gmu-35-40` (Pure Primal Closure at Root -- Easiest Win to Beat HiGHS!)
- **Bound trajectory**: Root LP `-2,406,943.56` -> `nm` root DB `-2,406,924.00` (HiGHS root DB `-2,406,897.16`) -> `nm` final DB `-2,406,920.21` vs `ref_obj = -2,406,733.37`.
- **Primal & Gap**: `nm` primal `-2,404,723.61` (`+0.0835%` off opt) vs HiGHS 8T `-2,405,709.64` (`+0.0425%`); final gap `0.091%` vs HiGHS `0.049%`.
- **Throughput & Stages**: `34,649` nodes (`2,344 n/s` at 8T); `cuts = 32.0 ms` (`40` root cuts), `heur = 129.2 ms`, `lns = 667.6 ms` (`1` imp), `bb = 14,781 ms`.
- **Exact Bottleneck**: **100% primal gap.** The root dual bound (`-2,406,924.00`) is **already within `0.0079%` of `ref_obj` (`< 0.01%` default `--mip-rel-gap`)**. Any feasible primal <= `-2,406,684` immediately proves optimality! HiGHS triggers a root RCF restart (`17.5%` columns fixed: `370x654 -> 317x540`), purges down to `13` InLp cuts, and runs `66` root Sub-MIP calls (`1.20s`), reaching `-2,405,212` at node 1. `native-milp` does `0` root restarts and spends only `4.4%` of wall time in cramped 200-node single-threaded LNS while spending `14.8s` in B&B where the dual bound moves by only `3.8` units (`0.00016%`).
- **Closure Path**: Root RCF restart + dedicated primal/LNS regime when dual bound stalls (`< 0.01%` movement): multi-start root-LP RINS + Local Branching (`k = 10, 20, 40`) + Crossover/DINS with `1,000-2,000` sub-MIP nodes on the pruned 540-col model.

### Target 2: `pg5_34` (Root Cuts Already Match HiGHS Once 250ms Cap Is Lifted!)
- **Bound trajectory**: Root LP `-16,646.59` -> `nm` default root DB `-14,565.34` (`720` cuts, `250.5 ms`) -> **`cuts-heavy` root DB `-14,366.97`** (`1,194` cuts, `617 ms`, matching HiGHS root DB `-14,366.45` to `0.0036%`!) -> `nm` default 15s DB `-14,444.88` (5s `cuts-heavy` DB `-14,365.09`) vs `ref_obj = -14,339.35`.
- **Primal & Gap**: `nm` default primal `-14,234.32` (5s `cuts-heavy` `-14,287.70`) vs HiGHS 8T `-14,324.81`; final gap `1.479%` (5s `cuts-heavy` `0.542%`) vs HiGHS `0.268%`.
- **Throughput & Stages**: Default `45,529` nodes (`3,121 n/s`); `cuts = 250.5 ms`, `heur = 120.0 ms`, `lns = 817.8 ms` (`0` imp), `bb = 14,588 ms`. Under `cuts-heavy`, throughput collapsed to `105 n/s` (`523` nodes in 5s) because `1,194` unpurged cuts bloated the `225`-row LP by `6.3x` (`1,419` rows).
- **Exact Bottleneck**: **(a) 250ms root cut cap** stopped default 200 units short of `-14,367`; **(b) zero cut purging** made `cuts-heavy` `30x` slower in B&B; **(c) `lns_i = 0`** because post-root LNS only ran `120 ms` on the bloated matrix (HiGHS ran `11` root Sub-MIP calls for `1.27s` to hit `-14,324.8`).
- **Closure Path**: Adaptive root cut time cap (`1.0-1.5s` while bound improves `> 0.1%/round`) + purge inactive root cuts before B&B (`1,194 -> ~250` active cuts) + clean post-root RINS/LocalBranching (`0.8-1.2s`) + v2 LP 8T tree (`> 10k n/s`) closes the remaining `25` dual units (`0.18%`) and `52` primal units in `< 10s`.

### Target 3: `mik-250-20-75-4` (Only Tier 2 Instance HiGHS 8T Solves -- Direct 6.80s Beat Target!)
- **Bound trajectory**: Root LP `-61,651.23` -> `nm` root DB `-54,292.68` (`700` cuts, `78.7%` closed; HiGHS root DB `-53,426.80`, `88.0%` closed) -> `nm` final DB `-53,550.27` vs `ref_obj = -52,301.00`.
- **Primal & Gap**: `nm` primal `-52,266.00` (only `35` units = `0.067%` off opt!) vs HiGHS 8T `-52,301.00` (Optimal in `6.80s`, `3,729` nodes); final gap `2.457%` vs HiGHS `0.010%`.
- **Throughput & Stages**: Default `15,118` nodes (`1,037 n/s`); `cuts = 151.3 ms`, `heur = 197.3 ms`, `lns = 803.4 ms` (`0` imp), `bb = 14,585 ms`. Ablation proof: `fast-tree` (`250` cuts) ran **`9,557 n/s` (`9.2x` faster!)** and matched default's 15s dual bound in **5s** (`-53,587.9`), while `cuts-heavy` (`2,344` cuts = `32x` row bloat on `75` rows!) collapsed to `199 n/s`.
- **Exact Bottleneck**: **(a) `10.3x` unpurged cut bloat (`75 -> 775` rows)** vs HiGHS (`75 + 79 = 154` rows, `96%` of `1,950` cuts purged); **(b) no root RCF restart**: HiGHS ran TWO root restarts (`75x253 (7,875 nnz) -> 75x210 (4,650 nnz) -> 75x165 (1,349 nnz)` -- a **`6.9x` nnz reduction**!) and re-ran cuts on the shrunk model to jump `-56,501 -> -53,427` and hit exact `-52,301` at `0.6s`. `native-milp` stayed at `75x266 (8,850 nnz)` with `0` restarts and `0` LNS improvements.
- **Closure Path**: Root RCF restart (`>= 10%` integers fixed -> re-presolve + re-cut) + aggressive root cut purging (keep `<= 1.5 * base_rows` active cuts) + clean LNS on shrunk model to grab `-52,301` + v2 LP -> solves in `< 5s` (beating HiGHS's `6.80s`).

### Target 4: `tr12-30` (95.9% Root Gap Closed Already; Missing Multi-Row Lot-Sizing Aggregation + Clean LNS)
- **Bound trajectory**: Root LP `14,210.43` -> `nm` root DB `125,852.88` (`969` cuts, `95.9%` closed; HiGHS root DB `130,266.66`, `99.7%` closed) -> `nm` final DB `126,885.82` vs `ref_obj = 130,596.00`.
- **Primal & Gap**: `nm` primal `176,676` (`+35.3%` off opt!) vs HiGHS 8T `130,754` (`+0.12%`); final gap `28.182%` vs HiGHS `0.250%`.
- **Throughput & Stages**: `26,437` nodes (`1,859 n/s`, `8.5x` faster than HiGHS's `220 n/s`!); `pre = 164.2 ms`, `cuts = 278.1 ms`, `heur = 249.3 ms`, `lns = 702.1 ms` (`0` imp), `bb = 14,219 ms`.
- **Exact Bottleneck**: **(a) Multi-period lot-sizing aggregation gap + 250ms/1000-cut cap**: `tr12-30` has `730` reduced rows (`360` binary, `720` continuous = 12 items x 30 periods). `MirGenerator` hard-caps `max_agg_seeds = 64` (`< 9%` of rows!) and `FlowCoverGenerator` only aggregates `2` rows (`max_agg_seeds = 96`), whereas HiGHS generates `7,457` cuts in `0.29s` (purging to `530` InLp) to reach `130,267` (`0.25%` from opt at node 1!). **(b) `35%` primal gap (`lns_i = 0`)**: post-root LNS ran on the `1,699`-row bloated matrix for `120 ms` instead of `~1.0s` on a purged LP solution near `130,267` (HiGHS ran `27` root Sub-MIPs in `1.49s` to reach `131,235` at node 1).
- **Closure Path**: Lift `MirGenerator`/`FlowCover` seed caps + add multi-period (`k <= 8` rows) inventory-canceling aggregation + cut purging (`<= 450` active cuts) + clean post-root Sub-MIP LNS. With our `8.5x` faster B&B tree on a `130,267` root bound, `tr12-30` closes to `< 0.01%` in `<= 15s`.

### Target 5: `gen-ip002` (Exact Primal Already Found! Pure B&B Dual-Bound Closure Race)
- **Bound trajectory**: Root LP `-4,840.54` -> `nm` root DB `-4,839.68` (`2` cuts; HiGHS root DB `-4,839.36`) -> `nm` final DB `-4,813.22` (HiGHS 8T `-4,831.15`) vs `ref_obj = -4,783.73`.
- **Primal & Gap**: `nm` primal **`-4,783.7334` (EXACT OPT)** vs HiGHS 8T `-4,762.79`; final gap **`0.616%`** vs HiGHS `1.435%` (`2.3x` tighter!).
- **Throughput & Stages**: `408,430` nodes (`27,074 n/s` = `5.6x` HiGHS's `4,833 n/s`); `cuts = 10.8 ms`, `heur = 49.3 ms`, `lns = 773.6 ms` (`2` imp), `bb = 15,086 ms`. `fast-tree` reached `-4,815.60` + exact opt primal in **5s** (`32.8k n/s`, `8` cuts), whereas `cuts-heavy` (`991` cuts) degraded gap to `0.987%`.
- **Exact Bottleneck**: **Dual-bound tree size & deep plunging after primal convergence.** Pure general-integer `24x41` MIP where rank-1 root cuts barely move the LP (`+0.86` for native, `+1.18` for HiGHS). Once exact primal is found early, workers waste `774 ms` on in-tree LNS, add `130` local cuts that slow nodes without lifting DB, and plunge `max_plunge_depth = 16` instead of switching to **Best-Bound** selection (`BestBound` / `max_plunge_depth = 2-4`) + strong pseudocost/reliability branching.
- **Closure Path**: v2 LP (`nm-lu-opt` + lazy end-of-solve cleanup: `3.5x-5.5x` child-node speedup -> `100k-150k n/s`!) + adaptive Best-Bound switch when gap `< 1%` and incumbent is stale + disable in-tree LNS/bloat cuts on tiny `< 50`-row pure-IP trees + tighter general-integer 1-UIP/RCF propagation.

### Target 6: `mas76` (5x Faster Tree Than HiGHS; 0.985% Dual Gap Left!)
- **Bound trajectory**: Root LP `38,893.90` -> `nm` root DB `38,999.06` (`9` cuts; HiGHS root DB `39,051.64`) -> `nm` final DB `39,610.99` (HiGHS 8T `39,331.60`) vs `ref_obj = 40,005.05`.
- **Primal & Gap**: `nm` 15s default primal `40,116.05` (`fast-tree` 5s and Wave 3B 8s both hit **EXACT OPT `40,005.054`**!) vs HiGHS 8T `40,005.054`; final gap **`1.259%`** (`0.985%` dual gap to ref; 5s `fast-tree` already `1.109%`) vs HiGHS `1.683%`.
- **Throughput & Stages**: `513,270` nodes (`33,943 n/s` = `5.0x` HiGHS's `6,818 n/s`; `fast-tree` `48.6k n/s`); `cuts = 169.7 ms`, `heur = 88.2 ms`, `lns = 723.3 ms` (`1` imp), `bb = 15,122 ms`, `restarts = 1`.
- **Exact Bottleneck**: Same as `gen-ip002` plus **knapsack cover/GMI weakness at root (`38,999` vs HiGHS `39,052`)** and **16-deep plunging**: `mas76` (`12x150` dense binary knapsack + 1 continuous var) gained `+562` dual bound in the first 5s of `fast-tree` (`38,999 -> 39,561.5`) but only `+50` in the remaining 10s of default due to `217` cuts + 1 restart + deep plunging starving global best-bound nodes.
- **Closure Path**: v2 LP child speedup (`150k+ n/s`) + adaptive Best-Bound node selection once gap `< 2%` + stronger lifted knapsack cover / cardinality cuts at shallow depth + disable harmful mid-tree restart when gap is already `< 2%`.

### Target 7: `gen-ip054` (6.4x Faster Tree Than HiGHS; 0.62% Dual Gap + 0.11% Primal Gap Left!)
- **Bound trajectory**: Root LP `6,765.21` -> `nm` root DB `6,767.64` (`8` cuts; HiGHS root DB `6,768.36`) -> `nm` final DB `6,798.32` (HiGHS 8T `6,775.86`) vs `ref_obj = 6,840.97`.
- **Primal & Gap**: `nm` primal `6,848.56` (`+0.111%` off opt) vs HiGHS 8T `6,862.34`; final gap **`0.734%`** vs HiGHS `1.260%`.
- **Throughput & Stages**: `1,317,728` nodes (`84,414 n/s` = `6.4x` HiGHS's `13,180 n/s`); `cuts = 9.4 ms`, `heur = 15.1 ms`, `lns = 758.8 ms` (`2` imp), `bb = 15,610 ms`.
- **Exact Bottleneck**: Pure general-integer `27x30` MIP; dual bound closed `+30.7` (`40.5%` of total gap) in 15s (`+42.6` left). Needs faster child LP solves (v2 LP lazy cleanup -> `> 250k n/s`), stronger branching (higher reliability threshold + inference/conflict scores on small pure-IPs to cut tree size `2x-3x`), and Best-Bound switching once gap `< 1%`.

### Target 8: `beasleyC3` (Huge Dual-Bound Gap at Root: `534` vs HiGHS `729`, `ref = 754`)
- **Bound trajectory**: Root LP `40.43` -> `nm` root DB `534` (`720` cuts, `69.2%` closed; 8T dropped to `522` due to 250ms wall-clock cut-off!) vs HiGHS root DB **`729.0`** (`96.5%` closed; HiGHS post-presolve LP already `237.99` before cuts!) -> `nm` final DB `522` (HiGHS 8T `747.0`) vs `ref_obj = 754.0`.
- **Primal & Gap**: `nm` primal `922` (`+22.3%`) vs HiGHS 8T `754` (EXACT OPT); final gap `43.384%` vs HiGHS `0.928%`.
- **Throughput & Stages**: `1,290` nodes (`90 n/s`); `pre = 20.0 ms`, `lp = 28.7 ms`, `cuts = 252.9 ms`, `heur = 265.3 ms`, `lns = 791.0 ms` (`0` imp), `bb = 14,346 ms`.
- **Exact Bottleneck**: **(a) Missing presolve coefficient tightening / probing bound strengthening** (`40.43 -> 237.99` in HiGHS before cuts, even though both presolvers produce the exact same `1,153x1,704 (3,408 nnz)` matrix!); **(b) 64/96-seed aggregation cap + 250ms cut cap + zero cut purging**: HiGHS generates `10,554` cuts across all `1,153` rows and purges down to `421` InLp (`0.60s`), reaching `729`; `native-milp` caps `max_agg_seeds = 64` (c-MIR) / `96` (FlowCover) and `max_cuts_per_round = 80` without purging, stalling at `529-534` even in `cuts-heavy`; **(c) LNS failed (`0` imp)** because it ran on the loose `522` LP relaxation with `720` unpurged cuts.

### Remaining 7 Tier 2 Instances (Rapid Diagnosis)
- **`air05`** (`4.904%` vs HiGHS `1.447%`, `ref = 26,374`): Four self-inflicted wounds: (1) `Auto` Barrier triggered (`1,074.6 ms` vs `77 ms` dual simplex = `14x` waste); (2) `250 ms` cut cap aborted after round 0 (`80` cuts -> DB `25,939`; `cuts-heavy` hit `25,953`, `fast-tree` hit `26,020` matching HiGHS 8T in 5s!); (3) `pre = 817 ms` + `heur = 814 ms` + `lns = 1,068 ms` (`0` imp) left primal at `27,345` vs HiGHS `26,402`; (4) B&B ran `26 n/s` due to v1 `bfrt.rs` on `6,499` cols. Fixing Barrier dispatch + v2 LP + set-partitioning RINS/diving cuts gap to `< 1.0%`.
- **`pk1`** (`87.70%` vs HiGHS `87.53%`, `ref = 11`): Already beats HiGHS on primal (**EXACT OPT `11.0`** vs `13.0`), but `100` dense unpurged root cuts (`0` DB gain!) bloated the `45x86` LP by `3.2x` and cut throughput to `2.9k n/s` vs HiGHS `7.4k n/s`. Purging ineffective root cuts + v2 LP immediately wins `pk1` on both primal and dual!
- **`mas74`** (`6.383%` vs HiGHS `10.620%`, `ref = 11,801.19`): Already hits **EXACT OPT primal** and crushes HiGHS by `4.2%` gap (`14.5k` vs `4.3k n/s`); v2 LP + Best-Bound switch pushes DB well past `11,300+`.
- **`timtab1`** (`41.14%` vs HiGHS `10.38%`, `ref = 764,772`): Same triple bottleneck as `beasleyC3`/`tr12-30` (`870` unpurged cuts = `6.2x` row bloat vs HiGHS `8,743` generated -> `152` InLp reaching `612,875` vs native `488,737`, plus `0.94s` root Sub-MIPs reaching `877,889` vs native `952,896`).
- **`eil33-2`** (`15.98%` vs HiGHS `18.64%`, `ref = 934.01`): Already beats HiGHS (`143` vs `0` nodes, better primal and dual) despite **`0` root cuts** because average row nnz is `1,383`, exceeding every separator's `max_row_nnz` (`192` clique, `500` MIR, `512` cover/zero-half) and `max_density`. Also wasted `1,808 ms` in LNS (`0` imp).
- **`markshare_4_0`** (`100%` tied, `ref = 1`): Both hit exact primal `1` with dual `0`; `native-milp` is `4.5x` faster (`108k` vs `24k n/s`), needs lattice/basis-reduction cuts (not standard B&B) to move DB > 0.
- **`swath1`** (`ref = 379.07`): v1 BFRT cycling already resolved by v2 LP cutover (`#146`, `69 ms` root LP, verified feasible incumbent); needs root cut purging + set-covering diving/LNS to match HiGHS's `379.07` primal.

---

## 4. Ranked Algorithmic Levers for Wave 4B

Ranked by expected impact on **(a) solving multiple Tier 2 instances to proven optimality in <= 15s** and **(b) widening our Tier 2 gap wins across all 15/15 instances**.

### Lever 1 [P0]: Active Root Cut-Pool Purging & Aging (`nm-root/src/cut_loop.rs`, `nm-cuts-comb/src/pool.rs`)
- **Problem**: `RootCutLoop` appends every selected cut permanently to `working_mip` and `solver` and never calls `CutPool::update_activity()`. `CutLoopConfig::default()` also sets `pool.max_abs_nnz_floor = 1_000`, letting dense cuts bypass the density guard. Result: `3.2x-10.3x` permanent LP row bloat in B&B and LNS (`mik`, `pg5_34`, `timtab1`, `pk1`, `tr12-30`, `beasleyC3`).
- **Fix**:
  1. Call `cut_pool.update_activity(sol)` after every cut round; deactivate cuts with `slack > 1e-4` and `|dual| < 1e-8` for `>= 2` consecutive rounds (keeping them in the inactive pool for re-separation if violated later) and rebuild/compact `working_mip` before handing off to LNS and B&B.
  2. Cap active root cuts handed to B&B at `min(max(200, 1.5 * base_n_rows), 600)` sorted by binding dual activity (`|dual| > 0` first), and drop `max_abs_nnz_floor` from `1_000` to `min(100, n_cols / 2)` (with `max_density = 0.25` for `n_cols > 200`).
  3. On `pk1`-type instances where root cuts yield `< 1e-5` total DB gain after 2 rounds, purge ALL zero-gain root cuts before B&B.
- **Expected Impact**: **`5x-10x` B&B speedup** on `mik-250-20-75-4`, `pg5_34`, `timtab1`, `tr12-30`, `pk1`; directly unlocks LNS improvements by shrinking sub-MIPs `2x-6x`.

### Lever 2 [P0]: Work-Based Adaptive Root Cut Loop + Uncap Multi-Row c-MIR & Flow-Cover Aggregation (`nm-root/src/cut_loop.rs`, `nm-cuts-gmi/src/mir.rs`, `nm-cuts-adv/src/flow_cover.rs`)
- **Problem**: `max_cut_loop_time_s = Some(0.25)` aborts cutting prematurely (and non-deterministically!) on `pg5_34`, `beasleyC3`, `tr12-30`, `air05`, `mas74`. Worse, `MirGenerator` caps `max_agg_seeds = 64` and `FlowCoverGenerator` caps `max_agg_seeds = 96` (2-row only), missing >90% of rows on `beasleyC3` (`1,153` rows) and `tr12-30` (`730` rows).
- **Fix**:
  1. Replace the `0.25s` wall-clock cap with a deterministic work/progress budget (e.g., `max_rounds = 25-30`, soft time cap `min(1.5s, 0.12 * time_limit)` that continues as long as relative DB progress per round exceeds `0.05%`, stopping immediately on 2 stall rounds). Coupled with Lever 1 purging, `25` rounds stay fast (`0.3-0.8s`).
  2. Scale `MirGenerator::max_agg_seeds` and `FlowCoverConfig::max_agg_seeds` with `n_rows` (up to `512` tight rows, prioritizing `|dual| > 0` rows), and raise `max_cuts_per_round` to `min(250, max(80, n_rows / 2))` while keeping active LP cuts compact via Lever 1.
  3. Extend `FlowCoverGenerator` from 2-row aggregation to **k-row path/inventory aggregation (`k <= 6` rows)** canceling uncapacitated interior continuous variables (multi-period lot-sizing `(l, S)` structure in `tr12-30` and multi-stage network flows in `beasleyC3`).
  4. Add presolve **coefficient tightening + bound-strengthening** pass in `nm-presolve-ext` (closing HiGHS's `40.4 -> 238.0` pre-cut LP gap on `beasleyC3`).
- **Expected Impact**: Reproduces HiGHS's `-14,366` root DB on `pg5_34` (`0.18%` from opt), jumps `tr12-30` from `125.9k` toward `130.2k` (`0.25%` from opt), jumps `beasleyC3` from `534` toward `700+`, and jumps `timtab1` from `489k` toward `600k+`.

### Lever 3 [P0]: Root-Level RCF Restarts & Clean Post-Root Sub-MIP LNS Cascade (`crates/native-milp/src/solver.rs`, `nm-lns-bridge/src/controller.rs`, `nm-restart/`)
- **Problem**: `nm-restart` only fires after a 250-node B&B pilot, never at root; `post_root` LNS runs only `120 ms` (2 rounds, 120 nodes) on cut-bloated `working_mip`, producing `0` improvements on all 6 hard-primal instances (`mik`, `pg5_34`, `tr12-30`, `beasleyC3`, `air05`, `eil33-2`) and failing to close `gmu-35-40`'s `0.08%` primal gap.
- **Fix**:
  1. **Root RCF Restart**: After post-cut heuristics/LNS + Root Reduced-Cost Fixing, if `>= 8%` (or `>= 25`) active integer columns were fixed/bound-tightened (e.g., `mik-250-20-75-4`, `gmu-35-40`), immediately re-run extended presolve + root LP + root cut rounds on the shrunk model before starting B&B!
  2. **Clean, Adaptive Post-Root Sub-MIP LNS**: Pass the **purged** `reduced_mip` (from Lever 1) to `LnsController`. When `gap > 0.05%` and `time_limit >= 5s`, allow `post_root` LNS up to `0.6s-1.2s` (`4-6` rounds, `300-600` sub-MIP nodes/round) cycling `RINS (against root LP) -> Local Branching (k = 10, 20, 40) -> DINS / Crossover -> Mutation` with early stop whenever gap closes.
  3. **Primal-Stalled Parallel Regime**: When root DB is already within `0.05%` of `ref`/incumbent or B&B dual bound moves `< 0.01%` over `5,000` nodes while primal gap dominates (`gmu-35-40`), raise in-tree LNS budget from `5%` to `25%` (or dedicate 1 of 8 workers to deeper RINS/LB sub-MIPs against the root LP solution).
- **Expected Impact**: Directly closes **`gmu-35-40`** to proven optimality (`< 0.01%` gap), shrinks `mik-250-20-75-4` by `5x-7x` nnz (matching HiGHS's `75x165, 1,349 nnz` and `-52,301` primal at node 1), and crushes primal gaps on `pg5_34` (`-14,234 -> -14,339`), `tr12-30` (`176.7k -> ~130.7k`), `beasleyC3` (`922 -> ~754`), and `air05` (`27.3k -> ~26.4k`).

### Lever 4 [P1]: Adaptive Node Selection (Best-Bound Switch) + Dual-Bound Focus on Fast Trees (`nm-bb-tree/`, `nm-node/src/config.rs`)
- **Problem**: `PlungingBestBound { max_plunge_depth: 16 }` stays locked at 16-deep plunging even after exact/near-exact incumbents are found (`gen-ip002`, `mas76`, `mas74`, `gen-ip054`, `pk1`). Furthermore, `nm-node` still runs local cuts, adv heuristics, and `750 ms` of in-tree LNS on tiny `< 50`-row pure-IP trees where `fast-tree` already proved higher dual bounds per second.
- **Fix**:
  1. When `gap < 2.0%` and no incumbent improvement occurred in the last `5,000` nodes, switch workers (or `6/8` workers, keeping `2/8` plunging) to `BestBound` or `PlungingBestBound { max_plunge_depth: 3 }` so parallel cores directly raise the global dual bound instead of burning nodes in deep subtrees.
  2. Auto-throttle `local_cut_max_depth` (`3 -> 1`), `enable_adv_heuristics`, and in-tree LNS on small high-NPS trees (`n_rows <= 60` and `nps > 15,000`) once an incumbent is within `2%` of DB, preserving raw child-LP throughput alongside the v2 LP cutover (`3.5x-5.5x` child speedup).
  3. On `mas76`, `gen-ip002`, `gen-ip054`: disable mid-tree restarts once `gap < 2%` (restarting throws away warm pseudocosts and frontier progress on `mas76`).
- **Expected Impact**: Combined with v2 LP (`nm-lu-opt` + lazy end-of-solve cleanup), lifts 8T throughput to `100k-250k n/s` and accelerates global DB convergence `2x-4x` on `gen-ip002`, `gen-ip054`, `mas76`, `mas74`, `pk1`, putting **`gen-ip002`, `mas76`, and `gen-ip054`** in `<= 15s` proven-optimality range.

### Lever 5 [P1]: Fix `Auto` Barrier Dispatch on Wide Set-Partitioning LPs + Dense-Row Cut Guard (`nm-root/src/lp_engine.rs`, `nm-cuts-comb/`)
- **Problem**: `RootLpConfig::default()` triggers `BarrierCrossover` whenever `nnz >= 40_000` OR `(n >= 3_000 && n / m >= 6.0)`. This mis-routes `air05` (`345x6499`, `1,074.6 ms` Barrier vs `77 ms` Dual Simplex = `14x` slower!) and `eil33-2` (`32x4516`). Separately, `eil33-2` gets `0` root cuts because its 32 rows average `1,383` nonzeros, exceeding every separator's `max_row_nnz` (`192` / `500` / `512`).
- **Fix**:
  1. Require `m >= 1_000` AND `nnz >= 80_000` (or `m >= 2_000` for wide LPs) before `Auto` dispatches Barrier; Dual Simplex v2 dominates Barrier on every LP with `m < 1,000` (including `air05`, `eil33-2`, `swath1`).
  2. Allow `GMI` + `Clique` separation on short-row-count (`n_rows <= 64`) set-partitioning instances like `eil33-2` by raising `max_row_nnz` when `n_rows <= 64`, and disable `LNS` on `eil33-2` when `< 50` nodes/sec and root LP has `> 4,000` binaries (saving `1.8s` wasted LNS time).
- **Expected Impact**: Saves `1.0s` immediately on `air05` root LP (`14x` faster root LP), unlocks `> 100` extra B&B nodes on `air05` and `eil33-2`, and improves `air05` gap from `4.90%` toward `< 1.0%`.

---

## 5. Projected Tier 2 Payoff Matrix (Wave 4B Target: 4-6 Proven Optimal in <= 15s vs HiGHS 1/15)

| Instance | Current `native-milp` 8T (15s) | HiGHS 8T (15s) | Primary Levers Applied | Projected Wave 4B Outcome (8T, 15s) |
|---|---|---|---|---|
| `gmu-35-40` | `0.091%` gap (`-2404724` / `-2406920`) | `0.049%` (TL) | Lever 3 (root RCF restart + deep RINS/LB) + Lever 1 | **PROVEN OPTIMAL (`<= 0.01%`) in 2-5s** |
| `pg5_34` | `1.479%` gap (`-14234` / `-14445`) | `0.268%` (TL) | Lever 2 (`-14367` root) + Lever 1 (purge) + Lever 3 + v2 LP | **PROVEN OPTIMAL in 5-12s** |
| `mik-250-20-75-4` | `2.457%` gap (`-52266` / `-53550`) | **Opt in 6.80s** | Lever 1 (`10x` unbloat) + Lever 3 (2x root RCF restart) + v2 LP | **PROVEN OPTIMAL in 3-6s (beats HiGHS!)** |
| `tr12-30` | `28.18%` gap (`176.7k` / `126.9k`) | `0.250%` (TL) | Lever 2 (k-row lot-sizing MIR/FC) + Lever 1 + Lever 3 | **PROVEN OPTIMAL or `< 0.15%` gap** |
| `gen-ip002` | `0.616%` gap (EXACT opt primal) | `1.435%` (TL) | v2 LP (`4x` child) + Lever 4 (BestBound switch) | **PROVEN OPTIMAL or `< 0.25%` gap** |
| `mas76` | `1.259%` gap (`1.11%` 5s `fast-tree`) | `1.683%` (TL) | v2 LP + Lever 4 (BestBound switch, no mid-restart) | **PROVEN OPTIMAL or `< 0.40%` gap** |
| `gen-ip054` | `0.734%` gap (`1.32M` nodes) | `1.260%` (TL) | v2 LP (`4x` child) + Lever 4 (BestBound + SB) | **`< 0.30%` gap (closure candidate)** |
| `beasleyC3` | `43.38%` gap (`922` / `522`) | `0.928%` (TL) | Lever 2 (presolve coeff-tight + 512-seed MIR/FC) + Lever 1 + 3 | **`< 1.0%` gap (matches/beats HiGHS)** |
| `air05` | `4.90%` gap (`27345` / `26004`) | `1.447%` (TL) | Lever 5 (no Barrier!) + Lever 2 + Lever 3 + v2 LP | **`< 1.0%` gap (beats HiGHS!)** |
| `pk1` | `87.70%` gap (EXACT opt `11`) | `87.53%` (TL) | Lever 1 (purge 100 zero-gain cuts) + v2 LP + Lever 4 | **Beats HiGHS on both primal & dual** |
