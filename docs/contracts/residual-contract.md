# Residual Contract

Status: draft

Owner modules:

- `MOD-ALG-EVAL`
- `MOD-ALG-TERM`
- `MOD-SOLVER-ROUTE`
- `MOD-CORE-TYPES`

Related modules:

- `MOD-SOLVER-RICCATI`
- `MOD-ALG-TERM`
- `MOD-CORE-SEMANTICS`

Coverage matrix:

- [`../testing/contract-coverage-matrix.md`](../testing/contract-coverage-matrix.md)

## Scope

In scope:

- Primal residual metrics.
- Unscaled primal residual diagnostics.
- Dual residual metrics.
- Complementarity and barrier centrality residuals.
- Average complementarity gap.

Out of scope:

- Direction-system Hessian and barrier-elimination formulas.
- External physical-unit acceptance policy.

## Inputs

| Input | Owner | Validity assumptions |
| --- | --- | --- |
| Active trajectory packets | Model evaluation | Current residual/Jacobian/cost packets. |
| Slack/dual/soft slack state | Initialization/line search | Interior under valid IPM state. |
| `mu` | Barrier update/solver context | Positive finite under valid algorithm state. |
| Scaling fields | Model evaluation | Active row/objective scales. |

## Outputs

| Output | Meaning | Consumer |
| --- | --- | --- |
| `primal_inf` | Internal scaled primal feasibility metric. | Diagnostics/globalization |
| `unscaled_primal_inf` | Raw model-unit primal certificate. | Termination/user/benchmark |
| `dual_inf` | Internal reduced discrete KKT stationarity residual; divided by objective scale for termination. | Termination/postsolve |
| `complementarity_inf` | Internal true KKT complementarity quality; divided by objective scale for termination. | Termination/postsolve |
| `barrier_centrality_inf` | Barrier centrality diagnostic. | Logs/tests |
| `avg_complementarity_gap` | Barrier update input. | Barrier update |

## Owned State

| State | Owner | Lifetime |
| --- | --- | --- |
| `ResidualState` | `MOD-CORE-TYPES` | Reset per iteration. |
| `StepResidualSummary` | `MOD-CORE-TYPES` | Per residual evaluation. |

## Contract IDs

| ID | Requirement | Evidence status |
| --- | --- | --- |
| `NUM-020` | `primal_inf` is the internal scaled residual used by numerical algorithms and diagnostics, not the final raw-model certificate. | `covered` |
| `NUM-021` | `unscaled_primal_inf` preserves raw model-unit interpretation under row scaling and is used by strict/acceptable termination. | `covered` |
| `NUM-022` | `dual_inf` must be refreshed from the current `q/r/A/B/C/D/lambda` packets with a backend-independent discrete adjoint sweep; barrier-eliminated `q_bar/r_bar` are not a strict stationarity certificate. | `covered` |
| `NUM-023` | `complementarity_inf` must measure true complementarity quality, not `mu` alone. | `covered` |
| `NUM-024` | `barrier_centrality_inf` may diagnose central path quality but is not alone a strict KKT certificate. | `covered` |
| `NUM-025` | Average complementarity gap must not be reduced by invalid negative L1 soft-dual gaps. | `covered` |
| `NUM-026` | Residual reductions must preserve non-finite evidence for boundary classification. | `covered` |

## Failure Semantics

| Failure | Required status/reason | Notes |
| --- | --- | --- |
| Non-finite residual metric | `NUMERICAL_ERROR` / `NUMERICAL_ERROR` | Boundary classification. |
| Internal feasible but raw residual large | Must not return `OPTIMAL`/primal-acceptable solely from the scaled residual | Raw-model certificate has precedence. |
| Dual residual refresh fails | Preserve loop failure or numerical/linear failure | Postsolve owns final classification. |

## Numeric And Performance Constraints

- Residual calculations must be allocation-free.
- The terminal costate is `q_N + C_N^T lambda_N`; the backward adjoint recursion
  satisfies state stationarity, and `dual_inf` is the maximum stage control
  residual `r_k + B_k^T pi_{k+1} + D_k^T lambda_k`.
- The solver route owns the explicit internal-to-raw normalization boundary
  before termination; numerical kernels continue to consume scaled metrics.

## Tests And Evidence

| Contract ID | Evidence | Status |
| --- | --- | --- |
| `NUM-020` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.AutomaticRowScalingNormalizesInternalPrimalMetric`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveRechecksPrimalResidualAfterLoopOptimal` | `covered` |
| `NUM-021` | `tests/test_termination.cpp::TerminationTest.AcceptableNmpcAcceptedStepRefreshesPrimalResidual`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.AutomaticRowScalingNormalizesInternalPrimalMetric`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ObjectiveScalingPreservesActiveConstraintCentralPath` | `covered` |
| `NUM-022` | `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveRechecksDualResidualAfterLoopOptimal`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveProvesStrictOptimalWhenFreshKktResidualsPass`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveRejectsNonFiniteDualResidual` | `covered` |
| `NUM-023` | `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.ConvergenceUsesTrueComplementarityGapSnapshot`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.ConvergenceUsesKktComplementarityNotBarrierTarget`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.ConvergenceRejectsLargeTrueComplementarityAtMuFinal` | `covered` |
| `NUM-024` | `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.StepResidualSummaryRecordsBarrierMuSnapshot`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveResidualsRecordBarrierMuSnapshot`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.ConvergenceRejectsLargeTrueComplementarityAtMuFinal` | `covered` |
| `NUM-025` | `tests/test_soft_constraints.cpp::SoftConstraintTest.L1NegativeSoftDualDoesNotReduceAverageComplementarity` | `covered` |
| `NUM-026` | `tests/test_bugfixes.cpp::BugfixTest.MaxViolationPropagatesNaNConstraintResidual`, `tests/test_bugfixes.cpp::BugfixTest.UnscaledMaxViolationPropagatesNaNConstraintResidual`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveRejectsInfConstraintResidual`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.PostsolveRejectsNonFiniteDualResidual` | `covered` |

## Open Gaps

- No open P0 residual-metric coverage gaps. `unscaled_primal_inf` is the
  raw-model solver certificate; stricter application safety limits in physical
  units remain a separate policy.
