# Scaling Contract

Status: draft

Owner modules:

- `MOD-ALG-EVAL`
- `MOD-CORE-CONFIG`
- `MOD-CORE-SEMANTICS`

Related modules:

- `MOD-SOLVER-ROUTE`
- `MOD-MODEL-CODEGEN`
- `MOD-MATRIX`

Coverage matrix:

- [`../testing/contract-coverage-matrix.md`](../testing/contract-coverage-matrix.md)

## Scope

In scope:

- Constraint row scaling.
- Objective scaling.
- Problem scaling profile.
- Scaled vs unscaled residual reporting.
- Non-finite scale norm behavior.

Out of scope:

- Variable scaling.
- Physical-unit safety acceptance.
- Full Ruiz variable equilibration.

## Inputs

| Input | Owner | Validity assumptions |
| --- | --- | --- |
| Scaling config fields | `MOD-CORE-CONFIG` | Bounds validated. |
| Cost/Hessian packet | Model evaluation | Used for objective scale. |
| Constraint residual/Jacobian packet | Model evaluation | Used for row scale. |
| Existing row scales | Trajectory/candidate | Reused when auto refresh is false. |

## Outputs

| Output | Meaning | Consumer |
| --- | --- | --- |
| `objective_scale` | Active horizon-wide objective scaling factor. | Solver diagnostics and all cost/soft-penalty packets. |
| `constraint_row_scale` | Active per-row scale. | Constraint packets and unscaled residuals. |
| Scaled packets | Internal solver units. | Riccati/globalization/internal diagnostics |
| `g_unscaled` | Raw true constraint residual. | Diagnostics/postsolve/termination |
| `get_constraint_val()` | Raw model-unit constraint residual. | User |

## Owned State

| State | Owner | Lifetime |
| --- | --- | --- |
| `ProblemData::objective_scale` | `MOD-CORE-TYPES` | Single horizon-wide scalar per solver instance. |
| `StageProblemData::constraint_row_scale` | `MOD-CORE-TYPES` | Per stage (`1` copy in `ProblemData`). |
| `StageIterate::g_unscaled` | `MOD-CORE-TYPES` | Per stage on active/trial `StageIterate`. |

## Contract IDs

| ID | Requirement | Evidence status |
| --- | --- | --- |
| `SCALE-001` | Scaling is a primal-equivalent internal transformation: user states, controls, parameters, and the converged primal solution remain in model units and are invariant within solver tolerances. `get_constraint_val()` reports the same model-unit residual with and without active row scaling. | `covered` |
| `SCALE-002` | Constraint row scaling uses bounded inverse row norm when active. | `covered` |
| `SCALE-003` | Objective scaling uses one bounded inverse Hessian Gershgorin factor for the complete stage-plus-terminal objective; per-knot objective reweighting is forbidden. | `covered` |
| `SCALE-004` | `OBJECTIVE_CONSTRAINT_SCALING` activates the configured objective and constraint scaling kernels without claiming variable or Ruiz equilibration. | `covered` |
| `SCALE-005` | Unscaled residual reporting must transform soft and hard residuals back to raw model units consistently. | `covered` |
| `SCALE-006` | NaN in scale norm reductions must be preserved. | `covered` |
| `SCALE-007` | Inf scale norm reductions may clamp to the minimum scale but must not hide later non-finite residuals. | `covered` |
| `SCALE-008` | Objective and row scaling transform L1/L2 soft penalties consistently so pure L1, pure L2, and mixed rows preserve the raw-model optimum. | `covered` |
| `SCALE-009` | Objective scaling transforms internal barrier state and KKT residual units consistently, while raw-model termination tolerances and reported `mu` retain their public meaning. | `covered` |
| `SCALE-010` | Reused hard/L1/L2/mixed primal-dual state is analytically remapped when objective/row factors change or scaling is disabled between solves. | `covered` |

## Failure Semantics

| Failure | Required status/reason | Notes |
| --- | --- | --- |
| Invalid scale bounds in config | `ApiStatus::InvalidArgument` or `NonFiniteValue` | Config boundary. |
| NaN scale value reaches residuals | `NUMERICAL_ERROR` at residual/postsolve boundary | Preserve evidence. |
| Inf packet norm | Minimum scale for scale factor, later non-finite packet still visible | Avoid neutral sanitize. |

## Numeric And Performance Constraints

- Scaling loops must be allocation-free.
- Scaling should not introduce variable transformations until a separate
  contract is accepted.

## Tests And Evidence

| Contract ID | Evidence | Status |
| --- | --- | --- |
| `SCALE-001` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ObjectiveScalingPreservesTrajectoryOptimum`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.RowScalingPreservesHardConstraintPrimalSolution`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.RowScalingPreservesPureAndMixedSoftConstraintOptima`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.CombinedScalingPreservesMixedSoftConstraintOptimum`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.CombinedScalingPreservesGeneratedNmpcTrajectory`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ConstraintValueAccessorStaysInModelUnitsUnderRowScaling` | `covered` |
| `SCALE-002` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.AutomaticRowScalingNormalizesInternalPrimalMetric` | `covered` |
| `SCALE-003` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.HessianGershgorinScalesObjectivePacketOnly`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ObjectiveScalingPreservesTrajectoryOptimum` | `covered` |
| `SCALE-004` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ProblemScalingActivatesBoundedConstraintAndObjectiveScaling` | `covered` |
| `SCALE-005` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.AutomaticRowScalingNormalizesInternalPrimalMetric`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.L1SoftUnscaledResidualScalesSharedRelaxation`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.L2SoftUnscaledResidualScalesDualRelaxation`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.MixedSoftUnscaledResidualScalesSharedRelaxation` | `covered` |
| `SCALE-006` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.HessianGershgorinPropagatesNaNObjectiveScale`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.AutomaticRowScalingPropagatesNaNRowScale` | `covered` |
| `SCALE-007` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.HessianGershgorinOverflowUsesMinimumObjectiveScale` | `covered` |
| `SCALE-008` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.RowScalingTransformsMixedSoftWeightsToPreserveRawPenalty`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.CombinedScalingTransformsMixedSoftWeightsToPreserveRawPenalty`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.RowScalingPreservesPureAndMixedSoftConstraintOptima`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.CombinedScalingPreservesMixedSoftConstraintOptimum` | `covered` |
| `SCALE-009` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.ObjectiveScalingPreservesActiveConstraintCentralPath`, `tests/test_barrier_residual_contract.cpp::BarrierResidualContractTest.BarrierUpdateUsesCallerProvidedInternalFloor` | `covered` |
| `SCALE-010` | `tests/test_scaling_regressions.cpp::ScalingRegressionTest.WarmStartRescalesPrimalDualStateWhenObjectiveScaleChanges`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.WarmStartRescalesPrimalDualStateWhenCombinedScalingChanges`, `tests/test_scaling_regressions.cpp::ScalingRegressionTest.WarmStartRescalesMixedSoftStateWhenCombinedScalingChanges` | `covered` |

## Open Gaps

- A focused generated `CarModel` regression now compares every state and control
  stage. Broader closed-loop replay and performance evidence remains useful
  before enabling scaling by default.
- Raw-unit stationarity/complementarity reporting fields remain separate
  follow-up work.
- `get_slack()` and `get_dual()` (and their `set_slack_guess()` /
  `set_dual_guess()` counterparts) still use internal scaled units: no raw copy of
  `s`/`lam` is stored, so converting them is a convention decision on the whole
  primal-dual surface rather than a read-path fix. Until then
  `get_constraint_val() + get_slack()` is not a model-unit residual when row
  scaling is active; use `SolverInfo::unscaled_primal_inf`.
