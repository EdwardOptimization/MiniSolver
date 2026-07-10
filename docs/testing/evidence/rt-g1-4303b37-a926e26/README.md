# RT-G1 Evidence: 4303b37 to a926e26

Date: 2026-07-10

Result: pass; no statistically supported solver latency regression.

## Scope

- Baseline: `4303b37` (`docs: define scaling as primal equivalence`).
- Candidate: `a926e26` (final embedded contract, implementation, tests, and CI).
- Backend/build: MiniMatrix, Release, GCC 13.3.0, `-O3 -march=native`,
  fast-math disabled.
- Host: AMD Ryzen 9 9950X3D under WSL2, logical CPU 30.
- Protocol: seven alternating baseline/candidate batches, 100 warmups and 1000
  measured solves per case and batch.

All nine cases retained success rate `1.0`, the same terminal quality, zero
normalized cost increase, and the same iteration bounds. The registered paired
gate passed.

## Timing

Ratios are candidate/baseline. `low95` is the bootstrap 95% lower bound used by
the two-condition regression gate.

| Case | p50 ratio | p50 low95 | p99 ratio | p99 low95 |
| --- | ---: | ---: | ---: | ---: |
| AGGRESSIVE | 0.9856 | 0.9756 | 1.0246 | 0.9885 |
| BALANCED_RT | 1.0262 | 0.9877 | 0.9961 | 0.9556 |
| CLASSIC_STABLE | 0.9978 | 0.9794 | 0.9877 | 0.9628 |
| HIGH_PRECISION | 0.9966 | 0.9808 | 1.0268 | 1.0061 |
| QUALITY_NOLS | 0.9988 | 0.9772 | 1.0304 | 0.9110 |
| QUALITY_PLANNER | 0.9800 | 0.9368 | 1.0002 | 0.9710 |
| ROBUST_OBS | 0.9803 | 0.9714 | 1.0084 | 0.9613 |
| SQP_RTI | 0.9945 | 0.9916 | 1.0543 | 0.8062 |
| TURBO_MPC | 1.0102 | 0.9622 | 1.0018 | 0.9345 |

The maximum p50 median ratio is `1.0262`, below the registered `1.03` limit.
`SQP_RTI` has a noisy p99 median above `1.05`, but its lower confidence bound is
`0.8062`, so it does not meet the gate's second regression condition. This
supports no blocking regression, not a speedup claim.

## Binary Identity

```text
baseline sha256:  7b3e949fc47851e5e3a1d46d9eece7ace250d3fa96730449fb9ded2485859f8c
candidate sha256: 423f05bb158d804ec2657a1effd1e17eb980814b726eba99badf0c7911c2eabc
baseline text:    227971 bytes
candidate text:   222839 bytes
```

Raw CSV, logs, and gate JSON remain temporary benchmark artifacts rather than
permanent source-repository history.
