# Realtime Qualification Plan

Status: active

This plan turns MiniSolver's existing benchmark and zero-allocation evidence
into explicit release gates. It separates portable CI checks from target-bound
timing claims so a noisy shared runner cannot be mistaken for a realtime
qualification result.

## Ownership

- MiniSolver owns solver-local correctness, deterministic-memory, and
  same-binary timing reports.
- MiniSolver-Bench owns solver-to-solver comparisons and full NMPC datasets.
- A deployment owns its target manifest, deadline, toolchain, CPU/MCU clock,
  operating mode, and accepted resource budgets.

## Gate Levels

| Gate | Required evidence | Where it runs | Blocking scope |
| --- | --- | --- | --- |
| `RT-G0` Portable smoke | Explicitly built benchmark executable; required profiles complete; status, residual, cost, iterations, and timing are finite; both matrix backends pass full tests; `test_memory` reports zero allocations. | Per-commit CI | Merge/release correctness |
| `RT-G1` Relative regression | Baseline and candidate built with the same compiler, flags, backend, generated model, target, CPU affinity, and governor; interleaved paired batches; machine-readable p50/p95/p99/max and quality metrics. | Pinned host or target | Performance-sensitive changes |
| `RT-G2` Absolute deadline | Target manifest plus representative closed-loop workload; p99 and observed max below declared budgets with explicit control-period margin. | Deployment target | Target-specific release |
| `RT-G3` Hard realtime | WCET argument or target-specific worst-case campaign, bounded iteration policy, no solve-time allocation, bounded logging/profiling behavior, and RTOS/scheduler evidence. | Deployment target | Hard-realtime claim only |

`RT-G2` is statistical deadline evidence. It must not be called WCET. Only
`RT-G3` can support a hard-realtime claim.

## Required Report Fields

Each timed case must emit a machine-readable record containing:

- source commit and dirty/clean state;
- matrix backend, compiler identity, build type, and relevant optimization flags;
- model/case ID, horizon, solver profile, warm/cold-start mode, run count, and
  warmup count;
- successful/acceptable solve rate and terminal status counts;
- p50, p95, p99, and maximum solve time;
- iteration p50/p99/max;
- final unscaled primal, raw-model dual, and raw-model complementarity maxima;
- cost/quality reference fields required by the case;
- allocation count for paths covered by the zero-allocation contract.

Reports without build/target identity are observations, not release evidence.

## Relative Regression Rule

Use at least seven interleaved baseline/candidate batches after warmup. A
performance regression is blocking when both conditions hold:

1. the median paired candidate/baseline ratio exceeds the case threshold; and
2. the deterministic bootstrap 95% lower confidence bound of that ratio is
   above `1.0`.

Initial thresholds:

| Metric | Default threshold |
| --- | --- |
| p50 solve time | `+3%` |
| p99 solve time | `+5%` |
| observed max | Diagnostic unless a target manifest supplies a hard bound |

The quality gate has precedence: faster results do not pass if success rate,
status semantics, residuals, cost/reference error, or iteration limits regress.

## Absolute Target Manifest

A target manifest must declare at least:

```text
target_id
cpu_or_mcu
clock_and_governor
compiler_and_flags
matrix_backend
case_id
control_period_us
p99_budget_us
observed_max_budget_us
min_success_rate
max_unscaled_primal_inf
max_raw_dual_inf
max_raw_complementarity_inf
max_iterations
```

Recommended starting margin for soft-realtime qualification is
`p99_budget_us <= 0.5 * control_period_us`; the deployment may choose a tighter
budget. The observed maximum must remain below its separately declared bound.

## CI Policy

Shared GitHub runners enforce `RT-G0` only. CI must explicitly build the
benchmark target and run its smoke mode; checking whether an
`EXCLUDE_FROM_ALL` executable happens to exist is not a gate. Shared-runner
latency may be uploaded for diagnostics but cannot block on a narrow percentage.

Fine-grained `RT-G1` comparison runs on a pinned host. `RT-G2` and `RT-G3` run
on the actual deployment target or a documented equivalent.

## Implementation Sequence

1. Done: make the existing benchmark suite return nonzero on invalid/failing
   required cases and add a short CI smoke mode.
2. Done: emit stable CSV records with quantiles, status counts, residuals,
   iterations, and build identity.
3. Done: add a standard-library-only paired-report checker and target-manifest
   schema.
4. Done: add a CPU-affined pinned-host runner that alternates
   baseline/candidate order, preserves per-batch artifacts, and invokes the
   paired checker; keep cross-solver data in MiniSolver-Bench.
5. Deferred: add deployment-specific binary, stack, and deadline gates only
   after a concrete target and budgets are selected.

## Current Status

- Full Eigen and MiniMatrix tests plus `test_memory` already satisfy most of
  `RT-G0`.
- CI now explicitly builds the `EXCLUDE_FROM_ALL` benchmark target and runs
  `benchmark_suite --smoke` on both Release matrix backends. Required profiles
  must have valid status semantics and finite timing/quality metrics.
- The benchmark suite now emits stable CSV with source commit/dirty state,
  backend/compiler/build options, status counts, success rate, p50/p95/p99/max,
  iteration quantiles, cost, and residual maxima.
- A report alone is not `RT-G1`: the paired baseline/candidate checker and
  pinned-host execution discipline are still required.
- The paired checker now rejects dirty, malformed, case-mismatched, or
  build-incomparable inputs; enforces quality/cost and target deadline gates;
  and uses deterministic bootstrap confidence for relative p50/p99 decisions.
- The pinned-host runner records executable hashes, CPU affinity, host/governor
  data, alternating execution order, per-batch CSV/logs, and checker output.
- A seven-pair same-binary calibration passes; an intentionally shortened
  two-pair run produced false regressions, confirming that release runs must not
  reduce `minimum_paired_batches` for convenience.
- A baseline-vs-candidate RT-G1 run covers the final embedded/runtime refactor
  from `4303b37` to `a926e26`: seven alternating batches, exact quality parity,
  and no statistically supported p50/p99 regression. Evidence is retained in
  [`evidence/rt-g1-4303b37-a926e26/`](evidence/rt-g1-4303b37-a926e26/).
- No target manifest or hard-realtime qualification artifact exists yet.
