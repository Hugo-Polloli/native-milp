# Native MILP

Native MILP solves linear and mixed-integer linear programs in Rust with no external crate dependencies. Run it from the command line on MPS or LP files, including gzip archives, or embed the solver in a Rust application.

[Quickstart](#quickstart) Â· [CLI](#cli) Â· [Rust API](crates/native-milp/src/lib.rs) Â· [Benchmarks](#miplib-2017-against-highs) Â· [Design](DESIGN.md) Â· [PolyForm Noncommercial 1.0.0](LICENSE)

## Quickstart

With stable Rust installed, run this from the repository root to solve a [bundled mixed-integer model](bench/miplib/synthetic/syn_03_milp.mps).

```sh
cargo run --release --offline --bin native-milp -- bench/miplib/synthetic/syn_03_milp.mps
```

Look for `status=Optimal` and `obj=23.500000000`. Add `--sol-out solution.json` to save the variable values or `--json` to print the solve summary and timings.

## MIPLIB 2017 against HiGHS

Native MILP 1.0.0 and HiGHS 1.16.1 used the same thread count and time limit for each model. Counts include both optimal and infeasible results.

| MIPLIB set | Threads | Limit per model | Native MILP | HiGHS | CSV |
|---|---:|---:|---:|---:|---|
| Development | 1 | 10 or 15 s | 18/40 | 19/40 | [Tier 1](bench/results/final_v1_0_tier1.csv) Â· [2](bench/results/final_v1_0_tier2.csv) Â· [3](bench/results/final_v1_0_tier3.csv) |
| Development | 8 | 10 or 15 s | 25/40 | 20/40 | [Tier 1](bench/results/final_v1_0_tier1.csv) Â· [2](bench/results/final_v1_0_tier2.csv) Â· [3](bench/results/final_v1_0_tier3.csv) |
| Held out | 4 | 10 s | 13/39 | 15/39 | [All 39](bench/results/final_v1_0_holdout.csv) |

The 40 development models were used for tuning. The 39 held-out models share no instances with that set. All 36 primal solutions Native MILP returned on the held-out set passed the [external verifier](bench/verify.py). One dual bound remains unresolved and one run exceeded its deadline. [Benchmark details](#benchmark-details) Â· [Per-model results](BENCHMARK_REPORT.md)

Authorship: the solver, tests, scripts and documentation were written by AI coding agents.

## How it works

Presolve simplifies the model and records how to recover the original variables. At the root, Native MILP solves the LP relaxation with dual simplex or a barrier method with crossover. Cutting planes tighten the relaxation while heuristics search for feasible solutions.

If a gap remains, branch-and-cut workers share the search tree through work stealing. The solver maps the best solution back to the original model and checks feasibility. On x86-64, numerical kernels select AVX-512, AVX2 or scalar code at runtime.

<details>
<summary>Architecture diagram and workspace crates</summary>

```mermaid
flowchart TD
    A["MPS or LP file"] -->|parse| B["Original model"]
    B -->|presolve and probe| C["Reduced model"]
    C -->|solve relaxation| D["Root LP"]
    D -->|add cuts and search for incumbents| E["Root bound and incumbent"]
    E -->|branch if needed| F["Parallel search tree"]
    E -->|finish at root| G["Postsolve"]
    F -->|recover original variables| G
    G -->|check feasibility| H["Solve report and solution"]
```

| Stage | Crates | Role |
|---|---|---|
| Input and model | `nm-mps`, `nm-core` | Gzip decoding, MPS and LP parsing, sparse matrices, bases and undo records |
| Presolve | `nm-presolve`, `nm-probing`, `nm-presolve-ext` | Eliminate fixed variables, tighten bounds and derive implications |
| Linear algebra | `nm-lu`, `nm-simd` | Sparse basis factorization, basis updates and vector kernels |
| LP | `nm-simplex-dual`, `nm-simplex-primal`, `nm-barrier` | Revised simplex, interior-point iterations and crossover |
| Cuts | `nm-cuts-gmi`, `nm-cuts-comb`, `nm-cuts-adv` | Gomory mixed-integer, cover, clique and flow cover cuts |
| Heuristics | `nm-heur-fast`, `nm-heur-adv` | Rounding, diving, feasibility pump and local search |
| Large neighborhood search | `nm-heur-lns`, `nm-lns-bridge` | Build and solve restricted subproblems |
| Root and restarts | `nm-root`, `nm-symmetry`, `nm-restart` | Root relaxation, symmetry handling and restart decisions |
| Tree search | `nm-bb-tree`, `nm-node`, `nm-branching`, `nm-conflict` | Schedule workers, evaluate nodes, select branches and learn conflicts |
| Library and CLI | `native-milp` | Configure the solve, coordinate stages and report results |

[Solver design](DESIGN.md) Â· [Hardware notes](docs/ROOFLINE_AND_HSL_NOTES.md) Â· [Sparse LU](docs/GEN2_LU_ROOFLINE.md) Â· [LP kernels](docs/GEN2_LP_ROOFLINE.md)

</details>

## CLI

```text
native-milp <INPUT.(mps|mps.gz|lp|lp.gz)> [OPTIONS]
```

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

The MPS reader rejects SOS, indicator, quadratic, lazy constraint and user cut sections, as well as semi-continuous bounds. Crossed bounds and empty integer domains produce an `Infeasible` result.

## Benchmark details

The development and [synthetic](bench/results/final_v1_0_syn.csv) runs alternated solvers per model on eight physical cores of an AMD Ryzen 7 9800X3D. The [session record](bench/results/bench_env.json) confirms CPU pinning. Of 100 comparisons, 31 logged transient contention. The held-out run took place separately and has no corresponding session record.

Both solvers used relative and absolute gap tolerances of `1e-4` and `1e-6`. The [harness](bench/run_bench.py) times the Native MILP process from launch and [HiGHS](bench/run_highs.py) in process after model loading. Startup overhead matters most on the synthetic models.

### Solve counts and wall time

Each solver column gives **models solved / total** and the shifted geometric mean wall time in seconds. The harness caps each time at the model limit, assigns the full limit to unsolved models, adds one second before taking the geometric mean and subtracts it afterwards. The synthetic set includes two infeasible models and one unbounded LP, all counted as solved.

| Set | Threads | Limit | Native MILP | HiGHS | Native primals verified |
|---|---:|---:|---:|---:|---:|
| Synthetic | 1 | 15 s | 10/10 Â· 0.007 s | 10/10 Â· 0.002 s | 7/7 |
| Synthetic | 8 | 15 s | 10/10 Â· 0.007 s | 10/10 Â· 0.002 s | 7/7 |
| Tier 1 | 1 | 15 s | 15/15 Â· 0.157 s | 15/15 Â· 0.213 s | 15/15 |
| Tier 1 | 8 | 15 s | 15/15 Â· 0.179 s | 15/15 Â· 0.289 s | 15/15 |
| Tier 2 | 1 | 15 s | 1/15 Â· 14.417 s | 2/15 Â· 14.877 s | 15/15 |
| Tier 2 | 8 | 15 s | 7/15 Â· 9.259 s | 3/15 Â· 13.651 s | 15/15 |
| Tier 3 | 1 | 10 s | 2/10 Â· 6.272 s | 2/10 Â· 6.421 s | 6/6 |
| Tier 3 | 8 | 10 s | 3/10 Â· 5.854 s | 2/10 Â· 6.214 s | 5/5 |
| Held out | 4 | 10 s | 13/39 Â· 6.247 s | 15/39 Â· 6.309 s | 36/36 |

The verifier checks returned solutions against the original model, including feasible incumbents at timeout. All 85 Native MILP solutions from development and synthetic runs passed. The largest row violation was `9.31e-10` across those runs and `5.24e-8` on the held-out set. Primal feasibility alone cannot establish optimality.

### Two held-out cases

- On `control30-3-2-3`, Native MILP reported a lower bound of `-5.1227` above the reference objective of `-17.2566`. The [benchmark report](BENCHMARK_REPORT.md) records a reference solution with an integrality violation of `9.2e-6`. The discrepancy remains unresolved.
- On `ns1952667`, the harness stopped Native MILP after 35.02 s. HiGHS returned after 17.23 s. Both exceeded the 10 s limit.

## Build and test

The Rust workspace builds and runs its default tests offline.

```sh
cargo build --release --offline --bin native-milp
cargo test --workspace --release --offline
```

With `uv` installed, check the bundled models and run the external verifier tests.

```sh
uv run --no-project python bench/fetch_miplib.py --verify-only --synthetic-only
uv run --no-project --with numpy --with scipy python bench/test_verify.py
```

To rerun the development and synthetic comparison, download the 40 MIPLIB models in the [manifest](bench/instances.json) and write fresh CSVs under `target/repro`.

```sh
uv run bench/fetch_miplib.py
uv run --no-project --with highspy==1.16.1 --with numpy python bench/run_sealed_v1_0.py --out-dir target/repro
```
