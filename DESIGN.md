# native-milp 1.0 Design

Pure-Rust, zero-dependency Mixed-Integer Linear Programming (MILP) and Linear Programming (LP) solver engineered for native Windows 11 on AMD Ryzen 7 9800X3D (Zen 5 full-width 512-bit AVX-512, 8 physical cores / 16 threads, 96 MiB 3D V-Cache, 64 GiB DDR5-6000) with runtime fallback to AVX2+FMA and scalar on any x86_64/non-x86 CPU.

## Hard Constraints

- **Zero external crate dependencies** across all 25 workspace crates (`std` and `core::arch` only; `0` external `source =` entries in `Cargo.lock`).
- **Deterministic single-threaded execution (`--threads 1`)** given a fixed PRNG seed (`nm_core::Xoshiro256PlusPlus`). Multi-threaded parallel Branch-and-Bound (`--threads > 1`) uses work-stealing across OS threads and exhibits normal scheduling variance.
- **Strict numerical verification**: every reported primal solution is independently checked by the external float64 verifier (`bench/verify.py`) within `1e-6` bound/row/integrality tolerances, and optimality termination enforces strict `gap <= mip_rel_gap` (or `abs_gap <= mip_abs_gap`).
- **Explicit rejection of unsupported MPS extensions**: `nm-mps` returns a parse error (CLI exit code `1`) on unsupported MPS sections (`SOS`, `INDICATORS`, `QUADOBJ`, `QMATRIX`, `LAZYCONS`, `USERCUTS`) and semi-continuous bounds (`SC`), rather than silently ignoring them.
- **Cache-first memory layout**: `u32` sparse indices, contiguous CSC/CSR buffers, stamp-based `O(nnz)` workspace clearing (`IndexedVec`), and zero heap allocations in inner simplex/LU loops.

## 3-Generation Evolutionary Architecture

### Generation 1: Correct End-to-End Baseline

Objective: solve Tier 1 MIPLIB 2017 instances and synthetic corner cases with 100% external verifier pass rate and full HiGHS head-to-head telemetry.

- `nm-core`: IR (`LpProblem`, `MipProblem`), CSC/CSR with `O(nnz)` transpose, `IndexedVec`, `Basis`, `Cut`, `UndoStack`, `Xoshiro256PlusPlus`, tolerance constants.
- `nm-mps`: Pure-Rust RFC 1951/1952 DEFLATE+gzip decoder, free/fixed MPS parser, CPLEX `.lp` parser.
- `nm-lu`: Markowitz + threshold partial pivoting (`u = 0.1`), singleton triangularization, Gilbert-Peierls hyper-sparse FTRAN/BTRAN, Forrest-Tomlin column updates.
- `nm-simd`: Runtime-dispatched (`OnceLock`) AVX-512F+FMA / AVX2+FMA / scalar kernels (`dot`, `axpy`, `sparse_dot`, dual steepest-edge pricing, Harris ratio test, reduced-cost/DSE updates, `8x24` ZMM `dgemm`/`dsyrk`/Cholesky microkernels).
- `nm-presolve`: Empty/singleton rows and columns, fixed variable elimination, doubleton equalities, bound tightening, parallel row/column merging, dual fixing, exact `UndoStack` uncrushing.
- `nm-simplex-dual` & `nm-simplex-primal`: Two-phase dual revised simplex (steepest-edge / Devex pricing, bound-flipping ratio test, cost perturbation, Farkas rays) and two-phase primal revised simplex (Devex + partial pricing, Beale anti-cycling).
- `nm-cuts-gmi` & `nm-cuts-comb`: Gomory Mixed-Integer (GMI) from tableau rows, complemented MIR (c-MIR), lifted knapsack cover cuts, clique cuts, zero-half (`{0, 1/2}`) cuts, managed `CutPool`.
- `nm-heur-fast`: Lock/ZI rounding, propagation-guided diving, Feasibility Pump 2.0, Neumaier-compensated primal verifier.
- `nm-branching`, `nm-node`, `nm-root`, `native-milp`, & `bench/`: Branch-and-cut driver, CLI binary (`native-milp`), external float64 verifier (`bench/verify.py`), HiGHS baseline (`bench/run_highs.py`), head-to-head harness (`bench/run_bench.py`).

### Generation 2: Competitive Single-Thread Performance

Objective: close the shifted geometric mean gap against HiGHS (1T) on MIPLIB 2017 benchmarks.

- `nm-presolve-ext` & `nm-probing`: Extended fixed-point presolve (binary equivalence aggregation, clique merging, implicit-integer detection, two-row sparsification), variable probing, Tarjan SCC implication graph, lifted VUB/VLB extraction, and Ruiz / geometric power-of-two scaling.
- `nm-simplex-dual` & `nm-barrier`: Hyper-sparse dual simplex (Hall-McKinnon thresholded sparse/dense switching, AVX-512 bucket-BFRT, branchless CSR/L1D CSC PRICE, lazy end-of-solve cleanup, `BasisWithWeights`, incremental cut CSC) plus Interior-Point Barrier (`A D A^T` Cholesky with AMD ordering, dense-column Woodbury/Schur split, supernodal AVX-512 kernels, adaptive proximal regularization, and basis crossover).
- `nm-cuts-adv` & `nm-cuts-comb`: Multi-node (`k <= 6`) VUB-arc Generalized Flow Cover cuts, Implied Bound / probing cuts, Strong Chvatal-Gomory cuts, and activity-based cut aging and purging before B&B handoff.
- `nm-heur-adv`, `nm-heur-lns`, & `nm-lns-bridge`: Undercover, clique-guided rounding, local search, and sub-MIP LNS (RINS, DINS, Crossover, Local Branching, Mutation) with adaptive bandit scheduling and `SharedSolutionPool`.
- `nm-conflict`, `nm-symmetry`, & `nm-restart`: Reliability pseudocost branching, domain propagation (2-watched literals), 1-UIP / Farkas conflict analysis, 1-WL bipartite symmetry detection with orbitope cuts and dynamic orbital fixing, and cascading root RCF restarts with composed `UndoChain`.

### Generation 3: Multi-Core 8C Parallelism and Hard MIPLIB Robustness

Objective: scale across 8 physical Zen 5 cores on hard MIPLIB 2017 instances while maintaining strict numerical reliability.

- **Parallel Branch-and-Cut (`nm-bb-tree`, `nm-node`)**: Work-stealing subtree distribution with L3 3D V-Cache worker sizing, hybrid spin-park synchronization, adaptive best-bound node selection switch, parallel queue teardown, shared incumbent upper bound, shared global bound tightenings, and shared learned conflict clauses.
- **Adaptive Root LP Dispatch (`nm-root`)**: Sequential `RootLpMethod::Auto` dispatch selecting `nm-barrier` + crossover on large dense/structured LPs (`m >= 1,000` and `nnz >= 80,000`) and `nm-simplex-dual` otherwise, with deadline-aware fallback to dual simplex. Inside the MILP CLI pipeline, root barrier runs single-threaded (`BarrierConfig::default().threads = 1`); multi-core parallelism operates in Branch-and-Cut.
- **Cache & SIMD Tuning (`nm-lu`, `nm-simd`, `nm-branching`)**: Packed `u32` LU factor layouts sized for 96 MiB 3D V-Cache residency across 8 independent B&B workers, O(1) `OrderLink` Forrest-Tomlin updates, outer-dispatched AVX-512F+FMA kernels, and per-worker warm-started dual simplex strong branching.
- **Numerical Hardening (`nm-probing`, `nm-cuts-gmi`, `native-milp`)**: Adaptive Ruiz equilibration, conservative bound-compensated cut hygiene, certified Lagrangian dual-bound checks on `TimeLimit`, original-space Neumaier LP solution polishing, and safe fallback paths on near-singular bases.

## Pod Architecture and Workspace Crate Map (25 Crates)

| Pod | Crate(s) | Ownership and Core Interface |
| --- | --- | --- |
| Core | `nm-core` | Canonical IR (`LpProblem`, `MipProblem`, `CscMatrix`, `CsrMatrix`), `SparseVec`, `IndexedVec`, `Basis`, `LpSolution`, `MipSolution`, `Cut`, `UndoStack`/`PresolvePostsolve`, `Xoshiro256PlusPlus`, tolerances. |
| Pod A | `nm-presolve`, `nm-presolve-ext`, `nm-probing` | Algebraic + extended fixed-point presolve (`UndoStack` exact uncrushing), variable probing, implication graph (Tarjan SCC), clique table, lifted VUB/VLB extraction, Ruiz scaling. |
| Pod B | `nm-simd`, `nm-lu`, `nm-simplex-dual`, `nm-simplex-primal`, `nm-barrier` | `nm-simd`: runtime AVX-512F+FMA / AVX2+FMA / scalar microkernels. `nm-lu`: `LuFactor` Markowitz LU, hyper-sparse FTRAN/BTRAN, O(1) Forrest-Tomlin updates. `nm-simplex-dual` / `nm-simplex-primal`: two-phase revised simplex engines. `nm-barrier`: Mehrotra predictor-corrector IPM + basis crossover. |
| Pod C | `nm-cuts-gmi`, `nm-cuts-comb`, `nm-cuts-adv` | Cut generators producing `Vec<Cut>` from LP tableau/basis/solution and model rows (GMI, c-MIR, lifted Cover, Clique, `{0, 1/2}`, `k <= 6` Flow Cover, Implied Bound, Strong CG), conservative hygiene, and managed `CutPool`. |
| Pod D | `nm-heur-fast`, `nm-heur-adv`, `nm-heur-lns`, `nm-lns-bridge` | Fast primal heuristics (rounding, diving, FP 2.0, Neumaier verifier), advanced root heuristics (Undercover, clique rounding, local search), and sub-MIP LNS (RINS, DINS, Crossover, Local Branching) bridged onto `nm-bb-tree`. |
| Pod E | `nm-branching`, `nm-conflict`, `nm-symmetry`, `nm-bb-tree`, `nm-node`, `nm-root`, `nm-restart` | Root orchestrator (`nm-root`), symmetry breaking (`nm-symmetry`), CDCL conflict learning (`nm-conflict`), reliability strong branching (`nm-branching`), per-worker B&C node evaluator (`nm-node`), parallel work-stealing B&B engine (`nm-bb-tree`), and restart/harvesting controller (`nm-restart`). |
| Pod F | `nm-mps`, `native-milp`, `bench/` | `nm-mps`: RFC 1951/1952 DEFLATE+gzip decoder, free/fixed MPS parser, CPLEX `.lp` parser. `native-milp`: unified solver library (`NativeMilpSolver`) and CLI binary. `bench/`: MIPLIB fetcher, external float64 verifier (`verify.py`), HiGHS runner (`run_highs.py`), head-to-head harness (`run_bench.py`), and sealed benchmark runner (`run_sealed_v1_0.py`). |

## Core IR Conventions (`nm-core`)

1. **Indices**: Matrix row/column indices use `u32` (4 bytes, doubling L1/L2/L3 index density vs `usize`), while pointer arrays (`col_ptr`, `row_ptr`) use `usize`.
2. **Canonical Sparse Matrices**: `CscMatrix` and `CsrMatrix` keep minor indices strictly increasing with no duplicates and no exact zeros after construction via `from_triplets` or `canonicalize()`. `to_csr()` and `to_csc()` run in `O(nnz + m + n)` and preserve sorted order.
3. **Hyper-Sparse Accumulator (`IndexedVec`)**: Maintains the invariant that `values[i] == 0.0` whenever `marks[i] != stamp`. `clear()` resets only touched indices in `O(nnz)` time and increments `stamp` (wrapping safely on `u32::MAX`).
4. **Row Bounds and MPS RANGES**:
   - `RowSense::Le`: `(-inf, rhs]`
   - `RowSense::Ge`: `[rhs, +inf)`
   - `RowSense::Eq`: `[rhs, rhs]`
   - `RowSense::Range`: `[rhs, rhs + range_val]` when `range_val >= 0.0`, or `[rhs + range_val, rhs]` when `range_val < 0.0`.
   - `RowSense::from_mps_range(orig, rhs, r)` maps MPS `RANGES` sign rules (`G` -> `[b, b+|r|]`, `L` -> `[b-|r|, b]`, `E` with `r > 0` -> `[b, b+r]`, `E` with `r < 0` -> `[b+r, b]`) canonically to `(RowSense, rhs, range_val)`.
5. **Tolerances**: `FEAS_TOL = 1e-7`, `INT_TOL = 1e-6`, `OPT_TOL = 1e-7`, `PIVOT_TOL = 1e-9`.
