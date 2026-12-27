# Ryzen 7 9800X3D Hardware Roofline and Sparse Linear Algebra Architecture Notes

> **Historical development note:** Hardware roofline calculations and AVX-512 / sparse-factorization design notes written during early development (incorporating lessons from a separate internal sparse-linear-algebra project, `lab-native-hsl`). Note that in the shipped `native-milp 1.0.0` MILP CLI, interior-point barrier runs single-threaded (`BarrierConfig::default().threads = 1`); multi-core parallelism operates in Branch-and-Cut (`nm-bb-tree`).

Engineering reference for `native-milp 1.0` (`Pod B` linear algebra / SIMD / barrier and `Pod E` parallel B&B). All hardware measurements and build patterns are anchored to the local host (`AMD Ryzen 7 9800X3D`, Windows 11, `rustc 1.100.0`) and direct read-only inspection of `lab-native-hsl`.

---

## 1. Host Environment and Active Benchmark Status

- **CPU**: AMD Ryzen 7 9800X3D (Zen 5, 1 CCD / 1 CCX, 8 physical cores / 16 SMT threads, 4.70 GHz base, 5.20 GHz 1T boost, ~4.95-5.05 GHz sustained 8C AVX-512 boost).
- **Caches**: L1D `48 KiB/core` (12-way, 64 B line), L1I `32 KiB/core`, L2 `1 MiB/core` (`8 MiB` total, 16-way), L3 `96 MiB` shared 2nd-gen 3D V-Cache (`98,304 KiB` reported by `Win32_Processor`).
- **Memory**: `64 GiB` (`2 x 32 GiB`, `F5-6000J3040G32G` DDR5-6000 dual-channel).
- **Toolchain**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`, Rust edition `2024`.
- **Active `lab-native-hsl` benchmark check (2026-12-26 17:48 local)**: **ACTIVE**. Parent `pwsh.exe` (PID `31548`, started `17:36:06`) completed `run_v11_benchmarks.py v20` and `bench_ipm_50iter.py`, and is currently executing stage 3 (`benches\bench_fp32_v2.py --csv-out benches\results_fp32_v2.csv`, spawning `native-hsl-bench.exe --threads 8 --repeats 3`). CPU is currently contended; do not run final sealed timing sweeps until PID `31548` exits.

---

## 2. Proven Cargo, RUSTFLAGS, and AVX-512 Patterns from `lab-native-hsl`

### 2.1 Cargo Profile and Build Flags

`lab-native-hsl` compiles cleanly with zero external crate dependencies on `rustc 1.100.0` (Windows 11 MSVC) using:

```toml
[profile.release]
opt-level = 3
lto = "thin"          # or "fat" for single final CLI binary
codegen-units = 1
panic = "abort"       # native-milp CLI; use "unwind" only for C-ABI FFI crates
debug = false
```

Verified `RUSTFLAGS` configurations tested across Windows + Linux CI (`.github/workflows/ci.yml`):

| Build Tier | `RUSTFLAGS` | Behavior on 9800X3D |
|---|---|---|
| Portable default | *(none)* | Runtime CPUID (`OnceLock` + `is_x86_feature_detected!`) dispatches `#[target_feature]` AVX-512 kernels automatically. Non-annotated loops compile as x86-64 baseline. |
| Server portable | `-C target-cpu=x86-64-v3` | Auto-vectorizes non-kernel loops (scatter, symbolic, presolve, pricing tails) with AVX2 + FMA + BMI2 while hot kernels dispatch AVX-512 at runtime. |
| CI AVX-512F check | `-C target-cpu=x86-64 -C target-feature=+avx512f,+fma` | Verifies zero accidental `avx512dq` instruction leakage when gating strictly on `avx512f,fma`. |
| Host peak | `-C target-cpu=native` | Enables all Zen 5 ISA extensions globally (`avx512f, avx512dq, avx512vl, avx512bw, avx512cd, avx512vnni, avx512vpopcntdq, avx512bf16, fma, bmi1, bmi2, adx, popcnt, lzcnt`, verified via `rustc --print cfg -C target-cpu=native`). |

### 2.2 Stable `rustc 1.100.0` AVX-512 Implementation Rules

1. **Runtime dispatch pattern**: Cache a `SimdLevel` enum (`Avx512`, `Avx2`, `Scalar`) once in `static DETECTED_SIMD: OnceLock<SimdLevel>` using `std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma")`. Expose `*_with_level(level: SimdLevel, ...)` entry points so unit tests verify bit-tight agreement across all three backends (`Avx512` vs `Avx2` vs `Scalar`) in one test binary.
2. **Exact feature-set parity (Gen 3 red-team lesson from `lab-native-hsl`)**: Every `#[target_feature(enable = "...")]` attribute must match the exact features checked at runtime. If gating only on `avx512f,fma` (78+ functions in `lab-native-hsl`), do NOT use `avx512dq` instructions (`vandpd`, `vxorpd`):
   - Compute `abs(v)` via integer `vpandq`: `_mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFFu64 as i64)))`.
   - Compute horizontal 8-lane `f64` max/sum using pure AVX-512F `_mm512_shuffle_f64x2::<0xEE>(v, v)` down to 256-bit -> `_mm256_extractf128_pd::<1>` -> scalar.
   - If `nm-simd` uses `avx512dq` or `avx512vl` intrinsics, gate both `is_x86_feature_detected!` and `#[target_feature]` on the identical set (`avx512f,avx512dq,avx512vl,fma`).
3. **Zero scalar tail loops via `__mmask8`**: Use `_mm512_maskz_loadu_pd(mask, ptr)` and `_mm512_mask_storeu_pd(ptr, mask, v)` with `mask = (1u8 << rem) - 1` (or `lane_mask(base, lo, hi)`). Eliminates branchy scalar cleanup and stack bounce buffers.
4. **Vectorized argmax / pricing scan pattern (`gemm_avx512.rs` `argmax_abs`)**: Unroll 4x (`32 f64/iter`), compare via `_mm512_cmp_pd_mask::<_CMP_GT_OQ>(cand, cur_max)`, and test `(m0 | m1 | m2 | m3) != 0`. In the common case (no new maximum in the 32-element chunk), the loop executes zero horizontal reductions and zero lane-index updates. Only on the rare branch hit does it blend, reduce, and extract the lane via `(e0 | (e1<<8) | (e2<<16) | (e3<<24)).trailing_zeros()`. Directly transfers to `nm-simd::price_dual_steepest` and Harris ratio scans.
5. **Zen 5 BLAS-3 register blocking and L1D anti-aliasing**:
   - Use **`24x8` ZMM microkernel** (`MR = 24`, `NR = 8`, `KC = 256`) for dense Cholesky/LDL^T Schur updates: `24` ZMM accumulators + `3` A-loads + `1` B-broadcast = `28/32` ZMM registers (zero spills, minimal Windows x64 callee-saved XMM saves). Add dedicated `16x8`, `8x8`, and `24x4` masked edge microkernels rather than padding into `24x8`. Note: an `8x8` microkernel uses only 8 accumulators (2x lower arithmetic intensity and borderline against Zen 5's 4-cycle FMA latency x 2 pipes = 8 in-flight FMAs).
   - **L1D 4 KiB set-conflict avoidance**: Zen 5 L1D is `48 KiB`, 12-way (`4 KiB/way`). Pad dense leading dimensions when `ld >= 512` (`if p % 512 == 0 { p += 24 } else if p % 256 == 0 { p += 16 }`), and cap simultaneous strip-packing streams at `<= 4` (`MR = 24`) or `<= 8` (`NR = 8`), strictly below 12-way associativity.
   - **Prefetch policy on Zen 5**: Do NOT software-prefetch sequential packed streams (`ap`, `bp`); Zen 5's L1/L2 stream prefetcher handles them without consuming AGU slots. DO spread `_MM_HINT_T0` prefetches for strided `C` columns (1 column every 8 K-steps, ~32 K-steps / ~400 cycles before store).
   - **64-byte alignment and Windows TLB shootdown avoidance**: Align hot buffers with `#[repr(C, align(64))] struct Align64([f64; 8])`. Persist scratch buffers in `thread_local!` or caller-owned `Workspace` structs (`SolveWorkspace`, `PanelScratch`, `FactorBufferRecycle`) so hot loops perform zero heap allocations and avoid Windows `VirtualFree` cross-core TLB shootdowns.
   - **Adaptive non-temporal store threshold**: `80 MiB` on 9800X3D (just under 96 MiB L3): `<= 80 MiB` uses temporal `vmovupd` (keeps factors hot in 3D V-Cache); `> 80 MiB` uses streaming `vmovntpd` (avoids DRAM RFO writes).
   - **AVX-512 gather caution on Zen 5**: `_mm512_i32gather_pd` (`vgatherdpd`) is microcoded on Zen 5 (~8-12 cycles latency, ~1.5-2 cycles/lane). For `sparse_dot_f64`, benchmark `vgatherdpd` against 4-way unrolled scalar indexed loads + 4 independent FMA accumulators (or `_mm512_set_pd` pack) across L1/L2/L3-resident dense vectors before committing.

---

## 3. Sparse Factorization Lessons from `lab-native-hsl` for Pod B

### 3.1 Interior-Point Barrier Linear Systems (`A D A^T` Cholesky vs Augmented KKT `LDL^T`)

`lab-native-hsl`'s multifrontal engine maps almost 1-to-1 to Pod B's barrier solver:

- **Equilibration is mandatory on ill-scaled KKT systems**: In `benches/results_ipm_50iter_v20.csv` (50-iteration IPM sweep on 9800X3D), disabling Ruiz scaling caused `aug3dcqp` to fail with a zero pivot and `boyd1` to blow up delayed pivots to `front_size = 91,462` (OOM). Single-pass branchless Ruiz equilibration (`O(nnz)`, power-of-two scale rounding, zero matrix copy via `ruiz_equilibrate_values`) keeps delayed pivots rare and preserves exact Sylvester inertia.
- **Dense columns and BBD borders in `A D A^T`**: LP constraint matrices often contain dense linking columns (creating dense blocks in `A D A^T`). `lab-native-hsl`'s `P99Hybrid` dense-row detector (`thr = min(10*sqrt(n), 3.5*p99(deg))`, `O(n)` L1 histogram, zero sort) in `src/ordering/amd.rs` isolates dense borders cleanly without false positives on sparse meshes. For barrier normal equations, split dense columns via Schur complement or switch automatically to the augmented KKT `LDL^T` formulation (`[ -D^{-1}  A^T ; A  0 ]`) when `A D A^T` fill exceeds threshold.
- **Compact 16-bit / 32-bit symbolic workspaces**: `amd.rs` specializes `(V = u16, L = u16)` for `n < 65,535` (16-byte `Core` record, 4 per 64 B cache line) and `(V = u32, L = u16)` for `n >= 65,535` with lossless fallback. `etree.rs` uses Davis path-compressing etree + ascending-subtree-size postorder (`AscSubtree`) + 32-bit Gilbert-Ng-Peyton exact column counts (20 B/node).
- **Density-adaptive supernode amalgamation**: `nemin = 32` with explicit-zero guards converts BLAS-1/2 updates into BLAS-3 rank-`k` updates (`NB_INNER = 32`, `NB_OUTER = 192..384`), giving 2x-5x numeric speedup at 5%-15% extra fill.
- **Unscaled IPM primal-barrier scaling trap**: When primal barrier diagonals hit `1e16..1e20` near convergence, using raw `front_max * tol` as zero-pivot tolerance erroneously zeros valid dual constraint pivots. `lab-native-hsl` fixes this via `front_scale = front_max.min(median_col_inf_norm * 1e4)`.
- **Fast refactorization path (`refactor_values`)**: Inside a 20-50 iteration barrier solve, sparsity pattern is constant. Reusing `SymbolicAnalysis` (`perm_val_map` for `O(nnz)` numeric scatter), `FactorBufferRecycle`, and `SolveWorkspace` (with `max_ir_steps = 0` or 1) eliminates symbolic re-analysis and heap churn. Measured median per-iteration 8T solve + factor times on this 9800X3D (`results_ipm_50iter_v20.csv`):
  - `bcsstk17` (`n=10,974`, `nnz_L=1.22M`): `2.44 ms` factor, `0.254 ms` solve (`0.21 ns/nnz_L`).
  - `aug3dcqp` (`n=35,543`, `nnz_L=1.17M`): `4.08 ms` factor, `0.371 ms` solve (`0.32 ns/nnz_L`).
  - `stokes128` (`n=49,666`, `nnz_L=3.61M`): `8.64 ms` factor, `0.941 ms` solve (`0.26 ns/nnz_L`).
  - `filter3D` (`n=106,437`, `nnz_L=19.15M`): `32.69 ms` factor, `7.241 ms` solve (`0.38 ns/nnz_L`).
- **Exact FP64 vs FP32**: Do not use FP32 factorization when exact inertia or tight barrier complementarity (`< 1e-8`) is required (`stokes128` showed a near-zero pivot sign flip in FP32). Default barrier factorization to FP64.
- **Parallel dispatch thresholds**: Below `2.0e6` symbolic FLOPs (`n < ~5,000`), run strictly 1T inline (avoids thread-pool wake overhead). Above that, combine bottom-up critical-path DAG scheduling (`cp_weight`, inline parent continuation when `remaining_deps` hits 0) with idle-aware nested intra-front parallelism (`front_size >= 384`) and Windows hybrid spin-park (`WORKER_SPIN_NS = 150 us`, `CALLER_JOIN_SPIN_NS = 100 us`) to eliminate Windows `Condvar` wakeup jitter.

### 3.2 Simplex Basis LU Lessons (`crates/nm-lu`)

While simplex LU is unsymmetric, hyper-sparse, and updated per pivot via Forrest-Tomlin (unlike symmetric supernodal multifrontal `LDL^T`), five systems lessons transfer directly:
1. **32-bit indices (`u32`) everywhere**: Cuts CSC/CSR factor memory by 25% (`12 B/nnz` vs `16 B/nnz`), keeping basis LU + dual steepest-edge state inside L2/L3 (Section 4.2).
2. **Timestamped O(nnz) scatter/reachability buffers**: Use `u32` generation stamps (as in `assembly.rs` and `amd.rs`) to clear dense accumulators and DFS visited markers in `O(nnz_touched)` instead of `O(m)`.
3. **Zero-allocation steady-state workspaces**: Pre-size `FtranWorkspace` / `BtranWorkspace` / `EtaPool` once per basis dimension; never `Vec::new()` inside the simplex loop.
4. **Compact L1-hot metadata**: Pack per-row/per-column Markowitz degree + linked-list links into 16-byte structs (4 per cache line, mirroring `amd.rs`'s `Core<u16>`).
5. **Dual-mode hyper-sparse vs dense switch**: Follow Hall & McKinnon (2005) / HiGHS: use Gilbert-Peierls topological DFS reachability when RHS/result density is `< ~5%-8%` of `m`, and switch immediately to a branchless dense sweep (AVX-512 vectorized when L/U columns are contiguous) once fill crosses threshold.

---

## 4. Ryzen 7 9800X3D Hardware Roofline for MILP/LP Kernels

### 4.1 Machine Ceilings and Ridge Points

| Resource | 1 Thread (1C) | 8 Threads (8C, 1T/core) | Notes |
|---|---:|---:|---|
| FP64 AVX-512 FMA Peak (4.70 GHz base) | `150.4 GFLOP/s` | `1,203.2 GFLOP/s` | `2 x 512-bit FMA/cyc = 32 FLOP/cyc/core` |
| FP64 AVX-512 FMA Peak (5.00 GHz 8C / 5.20 GHz 1T) | `166.4 GFLOP/s` | `1,280.0 GFLOP/s` | `1,331.2 GFLOP/s` at 5.2 GHz transient peak |
| L1D (`48 KiB/core`, 4 cyc, 12-way) | `~640 GB/s` read | `~5,120 GB/s` agg. | `128 B/cyc` read + `64 B/cyc` write at 5.0 GHz |
| L2 (`1 MiB/core`, ~14 cyc, 16-way) | `~320 GB/s` | `~2,560 GB/s` agg. | `64 B/cyc` per core at 5.0 GHz |
| L3 3D V-Cache (`96 MiB` shared, ~35-42 cyc / ~8 ns) | `~130-160 GB/s` | `~420-500 GB/s` agg. | Single CCX; ~52-62 GB/s per core at 8T |
| DDR5-6000 Dual-Ch DRAM (`64 GiB`, ~70-80 ns) | `~42-50 GB/s` read | `~60-64 GB/s` read / `~30-32 GB/s` write | Bus theoretical `96 GB/s`, capped by **1x AM5 GMI3 link** (`32 B/cyc` rd, `16 B/cyc` wr @ `2.0 GHz` FCLK) |
| FP64 Roofline Ridge Point (L3) | `~1.19 FLOP/B` | `~2.84 FLOP/B` | Compute-bound above ridge |
| FP64 Roofline Ridge Point (DRAM) | `~3.70 FLOP/B` | `~20.65 FLOP/B` | Severe 8T DRAM cliff (`7.75 GB/s/core`!) |

**Primary architectural takeaway**: At 8 threads, aggregate DRAM read bandwidth is only **`~7.75 GB/s` per core** (GMI3 ceiling), whereas the shared **96 MiB 3D V-Cache delivers `~55 GB/s` per core (~7x higher bandwidth, ~9x lower latency)**. Keeping LP/MILP working sets inside 96 MiB is the dominant performance lever on this machine.

### 4.2 Cache-Residency Math for MIPLIB 2017 Basis Factors (`m = 100..20,000`)

Assumptions matching sparse LP basis factors with `u32` indices + `f64` values:
- Dual storage `L_csc + L_csr + U_csc + U_csr` (required for fast hyper-sparse FTRAN + BTRAN) = `24 B/nnz_LU` + `16 B/row` pointers.
- Dense simplex working state (`x_B`, `l_B`, `u_B`, DSE weights, duals, scratch vectors, ~16 vectors) = `128 B/row`.
- Constraint matrix `A` is stored **once** as immutable `Arc<LpProblem>` shared read-only across all B&B workers (typical MIPLIB post-presolve `A` with `100k-500k` nnz = `1.2-6.0 MiB`, shared in L3).

| Post-Presolve Rows `m` | Typical `nnz(L+U)` | `LU` (CSC+CSR) | Per-Worker Total (`LU` + state) | 1T Residency Tier | 8x B&B Workers Private Total | 8T Residency Tier (in 96 MiB L3) |
|---:|---:|---:|---:|---|---:|---|
| `100` | `1,000` | `25.0 KiB` | `37.5 KiB` | **L1D** (`48 KiB`) | `0.29 MiB` | **L1D/L2** |
| `500` | `7,500` | `183.6 KiB` | `246.1 KiB` | **L2** (`1 MiB`) | `1.92 MiB` | **L2** |
| `2,000` | `40,000` | `968.8 KiB` | `1.19 MiB` | **L3** (hot spill from L2) | `9.52 MiB` | **L3 3D V-Cache** (`10%`) |
| `5,000` | `125,000` | `2.94 MiB` | `3.55 MiB` | **L3 3D V-Cache** | `28.38 MiB` | **L3 3D V-Cache** (`30%`) |
| `10,000` | `300,000` | `7.02 MiB` | `8.24 MiB` | **L3 3D V-Cache** | `65.92 MiB` | **L3 3D V-Cache** (`69%`) |
| `20,000` | `700,000` | `16.33 MiB` | `18.77 MiB` | **L3 3D V-Cache** | `150.15 MiB` | **DRAM spill** (cap to `4T` = `75 MiB`!) |
| `50,000` | `2,000,000` | `46.54 MiB` | `52.64 MiB` | **L3 3D V-Cache** | `421.14 MiB` | **DRAM spill** (`1T-2T` in L3) |

**Key residency insight**:
- **Single-thread (1T)**: Every typical MIPLIB 2017 basis factor from `m = 100` to `m = 50,000` fits completely inside the 96 MiB 3D V-Cache.
- **8-thread parallel B&B (8T)**: Up to `m ~ 12,000` (which covers the majority of post-presolve MIPLIB 2017 instances), **all 8 independent worker basis LU factorizations + simplex states + shared `A` fit simultaneously inside 96 MiB 3D V-Cache**. Above `m ~ 15,000`, 8 independent workers spill L3 into the 62 GB/s DRAM ceiling; auto-throttling B&B worker count to `floor(80 MiB / per_worker_bytes)` prevents memory-bandwidth collapse.

---

## 5. Quantitative Kernel Roofline Targets

### (a) FTRAN / BTRAN (`ns/nnz`)

Per nonzero in sparse CSC/CSR FTRAN/BTRAN (`12 B/nnz` sequential read + 1 indirect RMW `x[row] -= val * x_j`):
- Hardware bandwidth floor (`12 B/nnz`): `0.038 ns/nnz` (L2 @ 320 GB/s), `0.086 ns/nnz` (L3 @ 140 GB/s), `0.27 ns/nnz` (DRAM @ 45 GB/s).
- Actual bottleneck is indirect scatter/gather latency and DFS overhead on sparse RHS.
- Measured Zen 5 anchor (`lab-native-hsl` supernodal dense-panel `LDL^T` solve, `ir_steps = 0`, 8T): **`0.21-0.38 ns/nnz_L`** (forward + diagonal + backward combined).

| Mode / Regime | Hardware Floor | Target (`native-milp 1.0`) | Stretch (Gen 3) | Primary Bottleneck |
|---|---:|---:|---:|---|
| Dense-panel Barrier Solve (`LDL^T` / Cholesky, per pass) | `0.09-0.15 ns/nnz` | `0.20-0.40 ns/nnz` | `< 0.20 ns/nnz` | L3/L2 streaming + AVX-512 panel FMA |
| Dense-mode Simplex FTRAN/BTRAN (`m <= 4,000`, `x` in L1D) | `0.30-0.50 ns/nnz` | `0.80-1.50 ns/nnz` | `< 0.80 ns/nnz` | Indirect RMW port contention + loop overhead |
| Dense-mode Simplex FTRAN/BTRAN (`m = 4,000..20,000`, `x` in L2/L3) | `0.60-1.00 ns/nnz` | `1.50-3.00 ns/nnz` | `< 1.40 ns/nnz` | L2/L3 random RMW latency (~14-40 cyc) |
| Hyper-sparse FTRAN/BTRAN (DFS reach, `< 5%` fill) | `1.50 ns/nnz_touched` | `3.0-7.0 ns/nnz_touched` | `< 3.0 ns/nnz_touched` | DFS topological sort + irregular pointer chasing |

*Note*: Hyper-sparse FTRAN/BTRAN has higher `ns/nnz_touched`, but touches only `0.1%-5%` of `nnz(L+U)`, delivering `10x-100x` lower wall-clock time per pivot than dense FTRAN/BTRAN.

### (b) Dual Steepest-Edge Pricing Scan (`ns/var` or `ns/row`)

`price_dual_steepest(primal, lower, upper, weights, tol)` reads 4 contiguous `f64` arrays = **`32 B/row`** (`24 B/var` for primal pricing reading reduced costs + weights + status). AVX-512 processes `8 rows/ZMM` (`32 rows/iter` 4x-unrolled) with branchless `max(lower - primal, primal - upper, 0)` -> square -> compare `infeas^2 * best_w > best_infeas2 * w` (eliminating division inside the inner loop!).

| Working Set Tier | Hardware BW Floor (`32 B/row`) | Compute Floor (AVX-512, div-free) | Target (`1T`) | Target (`8T` per-core) |
|---|---:|---:|---:|---:|
| L1D (`m <= 1,500`, `< 48 KiB`) | `0.080 ns/row` | `0.10 ns/row` | `0.12-0.20 ns/row` | `0.12-0.20 ns/row` |
| L2 (`m = 1,500..30,000`, `< 1 MiB`) | `0.128 ns/row` | `0.10 ns/row` | `0.18-0.30 ns/row` | `0.18-0.30 ns/row` |
| L3 3D V-Cache (`m = 30k..2.5M`) | `0.246 ns/row` | `0.10 ns/row` | `0.30-0.55 ns/row` | `0.60-1.10 ns/row` |
| DRAM Spill (`> 96 MiB` aggregate) | `0.711 ns/row` (`1T`) / `4.13 ns/row` (`8T`) | `0.10 ns/row` | `0.85-1.20 ns/row` | `4.50-6.00 ns/row` |

**Optimization rule for `nm-simd`**: Replace `infeas^2 / w > best_score` with cross-multiplication `infeas^2 > best_score * w` (1 FMA/mul instead of 14-cycle `vdivpd`) inside the hot 4x-unrolled loop; compute the true quotient only on the rare `mask != 0` improvement hit. This drops compute cost below the L2 bandwidth floor (`0.13 ns/row`).

### (c) Dense and Sparse Cut Separation (GMI, MIR, Cover, Clique, Orthogonality)

1. **Tableau row generation for GMI/MIR**: Dominated by 1 hyper-sparse `BTRAN` (`rho = B^{-T} e_i`) + 1 sparse matrix-vector product `a_bar = rho^T A_N` (`1.5-4.0 ns/nnz_touched`). For `m = 2,000..10,000`, extracting 50-100 fractional rows takes **`0.3-3.0 ms` per separation round**.
2. **Dense/sparse cut coefficient rounding + efficacy (`violation / ||a||_2`)**: Streaming `12 B/nnz` (sparse) or `8 B/col` (dense) with AVX-512 `vroundpd`/`vfmadd231pd` -> **`0.15-0.35 ns/col` (dense)**, **`0.8-2.0 ns/nnz` (sparse)**.
3. **Cut pool orthogonality filtering (`|a_i^T a_j| / (||a_i|| ||a_j||) <= 0.90`)**: Sparse-dense dot product via timestamped dense accumulator (`O(nnz(cut))`) -> target **`1.0-2.5 ns/nnz`** (L1/L2-resident dense cut buffer).
4. **Target separation budget**: `< 5%` of total solve time on root + tree cut rounds; `>= 20,000-100,000` candidate cuts evaluated/sec/core on medium MIPLIB instances.

### (d) Branch-and-Bound Node Throughput (`nodes/sec/core`)

A B&B node cost is governed by `T_node = T_lp_warmstart + T_branch_eval + T_tree_overhead`. With dual simplex warm starts averaging `3-15` dual pivots per node (typical MIPLIB tree depth, excluding root & strong branching):

| Instance Scale (post-presolve) | Est. `us / dual pivot` | Est. `iters / node` | Target `nodes/sec/core` (pure B&B) | With Light Cuts / Heuristics |
|---|---:|---:|---:|---:|
| Small (`m <= 500`, `nnz <= 5k`, L1/L2) | `1.5-5 us` | `3-8` | `15,000-60,000` | `5,000-20,000` |
| Medium (`m = 1,000..5,000`, `nnz = 10k..80k`, L2/L3) | `8-35 us` | `5-15` | `1,500-10,000` | `500-3,000` |
| Large (`m = 5,000..20,000`, `nnz = 80k..400k`, L3) | `40-200 us` | `8-25` | `150-1,500` | `50-500` |

*Root-node caveat*: Strong branching, presolve, and root cutting planes dominate wall time on shallow trees; node throughput metrics apply to tree-dominated MIPLIB instances (`>= 1,000` nodes).

### (e) Parallel Scaling Efficiency on 8 Cores / 16 Threads (Ryzen 7 9800X3D)

| Workload | Optimal Thread Count | Expected Scaling Efficiency (`8C` vs `1C`) | `16T` (SMT) vs `8T` (Physical) | Limiting Mechanism |
|---|---:|---:|---:|---|
| Dense Barrier Schur / Cholesky (`n >= 10k`) | **8 threads** | `55%-78%` (`4.4x-6.2x` on large fronts; `lab-native-hsl` measured `2.0x-3.2x` on medium `10k-100k` sparse fronts) | **`0.85x-0.95x` (regression!)** | 2x 512-bit FMA pipes & 48 KiB L1D saturate at 1T/core; SMT causes L1D thrashing and FMA contention. |
| Parallel B&B Tree Search (`m <= 10,000`, L3-resident) | **8 threads** (test `12T` only for latency-heavy sparse trees) | `70%-90%` (`5.6x-7.2x` node throughput; superlinear or sublinear wall-time variance from incumbent discovery) | **`1.00x-1.15x` max** (often `< 1.0x` once L3 fills) | 8 workers fit inside 96 MiB L3; 16 workers double private LU footprint and risk spilling L3 into the 62 GB/s GMI3 DRAM wall. |
| Parallel B&B Tree Search (`m >= 15,000`, L3-spilling) | **4-6 threads** (budget `<= 80 MiB` L3) | `40%-65%` (`3.2x-5.2x`) | **`0.75x-0.90x` (regression)** | Single-CCD GMI3 DRAM ceiling (`62 GB/s` total = `3.9 GB/s/thread` at 16T). |
| Parallel Strong Branching / Root Portfolio (LP + Barrier + Heuristics) | **8 threads** | `65%-85%` (`5.2x-6.8x`) | `~1.0x` | Embarrassingly parallel candidate evaluations; bounded by synchronization barrier & cut/incumbent sharing. |

**Default threading policy for `native-milp 1.0`**: Default `--threads 0` to **8 physical cores** (never 16 logical threads) for B&B workers; lock-free work-stealing + batch node grabs (4-16 nodes per lock acquisition) + Windows hybrid spin-park (`~100-150 us`) keep thread synchronization under `1%` of node time. Inside the MILP CLI, root barrier runs single-threaded (`BarrierConfig::default().threads = 1`).
