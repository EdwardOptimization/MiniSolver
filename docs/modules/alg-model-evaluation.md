# Algorithm Model Evaluation

Module ID: `MOD-ALG-EVAL`

Status: draft

Files:

- `include/minisolver/algorithms/model_evaluation.h`

Owner layer:

- Model packet evaluation and scaling application.

## Purpose

Own dual-entry value-only (`evaluate_stage_values`) and linearization-only
(`evaluate_stage_linearization`) model dispatch, combined presolve evaluation,
SOC trial constraint evaluation, per-stage scale estimation, horizon-wide
objective normalization, row scaling, generated/implicit dynamics dispatch, and
soft-weight transformation.

## Inputs

| Input | Source | Assumptions |
| --- | --- | --- |
| `StageIterate` state/control and `StageProblemData` parameters | Solver route/callback/trajectory | Values are model inputs. |
| Model static functions | Handwritten or generated model | Dual-entry value and linearization hooks; optional SOC/traits detected at compile time. |
| `SolverConfig` and `dt` | Solver route / `ProblemData` | Integrator/scaling choices are valid. |
| Terminal flag | Solver route | Selects stage vs terminal packets. |

## Outputs

| Output | Consumer | Meaning |
| --- | --- | --- |
| `cost`, `cost_unscaled`, `f_resid`, `g_val`, `g_true`, `g_unscaled` | Line search, initialization, Riccati RHS, residuals | Value-only packets on `StageIterate`. |
| `q`, `r`, `Q`, `R`, `H`, `A`, `B`, `C`, `D` | Riccati factorization and KKT dual residual | Derivative packets on `StageLinearization`. |
| `objective_scale`, `constraint_row_scale` | Residual reporting and scaling helpers | Active objective/row scales on `ProblemData`. |
| `l1_weight`, `l2_weight` | Soft-constraint kernels | Per-stage L1/L2 weights on `StageProblemData`. |

## Owned State

No owned persistent state; mutates caller-owned `StageIterate`, `ProblemData`, and `StageLinearization`.

## Public API Surface

Internal helpers in `minisolver::detail`, including stage evaluation,
constraint evaluation, scaling application, and residual helpers.

## Internal Contracts

- Generated model owns symbolic packet content.
- Model evaluation owns when packets are refreshed.
- Objective scaling uses one factor across the complete horizon. Row and
  objective scaling transform soft weights consistently; user-facing primal
  variables remain in model units.
- NaN/Inf scale reductions must preserve non-finite evidence instead of silently
  neutralizing it.

## Hot-Path And Allocation Policy

- Hot path: yes
- Solve-time allocation allowed: no
- Notes: optional packet detection is compile-time.

## Failure Semantics

| Failure | Status/reason path | Notes |
| --- | --- | --- |
| Non-finite model packet | Later residual/direction/line-search boundary returns `NUMERICAL_ERROR` | Model evaluation does not over-check every packet. |
| Non-finite scale norm | Preserved in scale value | Downstream boundary reports numerical failure. |
| Missing optional true constraints | Falls back to QP constraints | Trait-controlled behavior. |

## Tests And Evidence

| Evidence | Scope |
| --- | --- |
| `tests/test_scaling_regressions.cpp` | Scaling and non-finite preservation. |
| `tests/test_soft_constraints.cpp` | Soft weight refresh. |
| `tests/test_asset_regressions.cpp` | Generated model packet behavior. |
| `tests/test_integrator.cpp` | Dynamics/integrator dispatch. |

## Known Gaps

- Packet ownership and scaling contracts live in
  [`../contracts/constraint-packets-contract.md`](../contracts/constraint-packets-contract.md),
  [`../contracts/generated-packets-contract.md`](../contracts/generated-packets-contract.md),
  [`../contracts/scaling-contract.md`](../contracts/scaling-contract.md), and
  [`../contracts/row-scaling-contract.md`](../contracts/row-scaling-contract.md).
