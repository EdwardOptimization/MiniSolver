# Realtime Qualification Contract

Status: active

Owner modules:

- `MOD-TESTING`
- `MOD-RUNTIME`

Related modules:

- `MOD-SOLVER-ROUTE`
- `MOD-MATRIX`
- MiniSolver-Bench

Coverage matrix:

- [`../testing/contract-coverage-matrix.md`](../testing/contract-coverage-matrix.md)

## Scope

Portable benchmark smoke, structured runtime reports, paired
baseline/candidate comparison, target manifests, absolute deadline checks, and
the boundary between statistical timing evidence and hard-realtime claims.

Cross-solver comparison remains in MiniSolver-Bench. Target deployment and WCET
evidence remain target-owned.

## Inputs And Outputs

| Kind | Values |
| --- | --- |
| Inputs | Baseline/candidate benchmark executables, target manifest, CPU affinity, batches, runs, warmup |
| Per-batch output | CSV report with source/build identity, statuses, quantiles, iterations, cost, and residuals |
| Qualification output | Host/run metadata, executable hashes, logs, checker result, gate JSON |

## Contract IDs

| ID | Requirement | Evidence status |
| --- | --- | --- |
| `RT-001` | Release CI explicitly builds and executes benchmark smoke; an absent `EXCLUDE_FROM_ALL` binary must not silently skip the gate. | `covered` |
| `RT-002` | Smoke returns nonzero for invalid CLI, required-profile status failure, invalid RTI fixed-iteration semantics, or non-finite timing/quality metrics. | `covered` |
| `RT-003` | CSV reports identify source commit/dirty state, backend, compiler/build options, case, run/warmup counts, and stable schema version. | `covered` |
| `RT-004` | Reports include success/status counts, p50/p95/p99/max solve time, iteration quantiles/max, cost, and primal/dual/complementarity maxima. | `covered` |
| `RT-005` | Paired comparison rejects malformed, dirty, case-mismatched, insufficient-batch, or build-incomparable reports before evaluating performance. | `covered` |
| `RT-006` | Quality, cost, success-rate, residual, and iteration gates have precedence over runtime improvement. | `covered` |
| `RT-007` | A relative regression blocks only when its paired median exceeds the configured threshold and its deterministic bootstrap 95% lower bound exceeds `1.0`. | `covered` |
| `RT-008` | Absolute p99/observed-max budgets are target-manifest values and remain distinct from WCET. | `covered` |
| `RT-009` | The pinned runner binds CPU affinity, alternates baseline/candidate order, preserves per-batch artifacts, records host/executable identity, and distinguishes invalid setup, gate failure, and execution failure. | `covered` |
| `RT-010` | Hard-realtime claims require target-owned WCET/worst-case, bounded-iteration, allocation, scheduler, and logging/profiling evidence beyond statistical host timing. | `covered` |

## Failure Semantics

| Exit | Meaning |
| --- | --- |
| `0` | Comparable evidence passes configured gates. |
| `1` | Evidence is comparable but a quality, relative, or absolute gate failed. |
| `2` | Input, manifest, identity, affinity, schema, or comparability is invalid. |
| `3` | A benchmark executable failed or did not produce its report. |

## Evidence

| Contract IDs | Evidence |
| --- | --- |
| `RT-001`, `RT-002` | `.github/workflows/ci.yml`, Eigen/MiniMatrix `benchmark_suite --smoke`, invalid-CLI regression evidence |
| `RT-003`, `RT-004` | `tools/benchmark_suite/benchmark_suite.cpp`, build-info generator, CI smoke CSV parser, clean-report validation |
| `RT-005`, `RT-006`, `RT-007`, `RT-008` | `tests/test_realtime_report_checker.py`, `check_realtime_report.py`, manifest schema/example |
| `RT-009` | `tests/test_paired_realtime_runner.py`, `run_paired_realtime.py`, seven-pair same-binary calibration |
| `RT-010` | [`../testing/realtime-qualification-plan.md`](../testing/realtime-qualification-plan.md), memory and logging/profiling contracts |

## Open Gaps

- No deployment target has a checked qualification artifact in this repository.
- No WCET, RTOS scheduler, stack high-water, or embedded binary-size result has
  been recorded. Therefore MiniSolver must not yet claim a generally qualified
  hard-realtime embedded release.
- Cross-solver runtime/quality evidence remains in MiniSolver-Bench and must not
  be inferred from the local configuration benchmark.
