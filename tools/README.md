# MiniSolver Tools

The `tools/` directory contains repository-local benchmark, tuning, and replay
utilities for MiniSolver itself. These tools are not intended to be a
cross-solver benchmark suite.

## Benchmark Suite

* `benchmark_suite/benchmark_suite.cpp`: end-to-end MiniSolver configuration
  benchmark using the car tutorial model. This is a MiniSolver configuration
  benchmark, not a cross-solver comparison.
* `benchmark_suite/BENCHMARK_GUIDE.md`: solver archetype and configuration
  selection guide for the benchmark suite.

The benchmark executable has two evidence modes:

```bash
cmake --build build --target benchmark_suite -j$(nproc)
./build/benchmark_suite --smoke
./build/benchmark_suite --runs 100 --warmup 10
./build/benchmark_suite --runs 1000 --warmup 100 --csv /tmp/minisolver-report.csv
```

`--smoke` is the portable CI gate. It returns nonzero if a required profile has
invalid status semantics or non-finite timing/quality metrics. Full timing runs
are observations until they are paired with the pinned-host and target evidence
defined in
[`docs/testing/realtime-qualification-plan.md`](../docs/testing/realtime-qualification-plan.md).
CSV reports include source commit/dirty state, backend/compiler/build identity,
status counts, success rate, solve-time and iteration quantiles, and final
quality maxima. A dirty report is useful for development but is not release
evidence.

Validate seven or more interleaved baseline/candidate report pairs with:

```bash
python3 tools/benchmark_suite/check_realtime_report.py \
  --manifest tools/benchmark_suite/realtime_gate.example.json \
  --baseline /tmp/baseline-0.csv --candidate /tmp/candidate-0.csv \
  --baseline /tmp/baseline-1.csv --candidate /tmp/candidate-1.csv \
  --baseline /tmp/baseline-2.csv --candidate /tmp/candidate-2.csv \
  --baseline /tmp/baseline-3.csv --candidate /tmp/candidate-3.csv \
  --baseline /tmp/baseline-4.csv --candidate /tmp/candidate-4.csv \
  --baseline /tmp/baseline-5.csv --candidate /tmp/candidate-5.csv \
  --baseline /tmp/baseline-6.csv --candidate /tmp/candidate-6.csv \
  --output /tmp/realtime-gate.json
```

The checker returns `0` for pass, `1` for a comparable but failed gate, and `2`
for invalid or incomparable evidence. Copy
`realtime_gate.example.json`, bind it to the actual target/backend, and add
target-specific absolute budgets before using it as release evidence.

For a real paired run, use the CPU-affined interleaving runner instead of
assembling report arguments manually:

```bash
python3 tools/benchmark_suite/run_paired_realtime.py \
  --baseline-executable /path/to/baseline/benchmark_suite \
  --candidate-executable /path/to/candidate/benchmark_suite \
  --manifest /path/to/target-realtime-gate.json \
  --output-dir /path/to/new-qualification-directory \
  --cpu 3 --batches 7 --runs 1000 --warmup 100
```

The output directory must not already exist. It contains host/run metadata,
executable hashes, every CSV and stdout log, `checker.log`, and `gate.json`.
Do not treat a same-binary run as a performance result; it calibrates the
harness and noise floor only.

## Microbenchmarks

* `matrix_kernel_bench/`: fixed-size matrix kernel benchmark.
* `fast_inverse_bench/`: isolated `fast_inverse()` benchmark and notes.
* `warm_start_bench.cpp`: barrier and primal-dual warm-start behavior.
* `merit_armijo_bench.cpp`: merit line-search Armijo behavior.
* `implicit_sparse_riccati_bench.cpp`: sparse Riccati path for implicit
  integrators.
* `implicit_lu_bench.cpp`: implicit integrator LU reuse experiments.
* `line_search_rollout_bench.cpp`: line-search rollout policy timing.
* `barrier_fusion_bench.cpp`: barrier derivative fusion timing.
* `block_copy_bench.cpp`: fixed-size block-copy timing.

## Debug And Tuning Utilities

* `auto_tuner.cpp`: Monte-Carlo search over MiniSolver configuration choices
  using the car tutorial generated model.
* `replay_solver.cpp`: replay solver snapshots for debugging. It
  currently uses the car tutorial generated model.
* `plot_trajectory.py`: plot trajectory CSV outputs from examples.

## Usage Notes

Most tools are intentionally small single-file programs. Build them through the
top-level CMake project when a target exists, or compile the specific tool
manually while keeping compiler flags and matrix backend consistent with the
experiment being measured.

Tools that include `examples/*/generated/*.h` are model-specific utilities. Keep
model-specific benchmark logic near the example or call it out explicitly in the
tool documentation.

Performance-sensitive changes should include one of:

* A focused microbenchmark if the change targets a local hot path.
* An end-to-end benchmark if the change affects solver behavior.
* A correctness test if the change affects solver semantics.
