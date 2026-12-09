# Algorithm Line Search

Module ID: `MOD-ALG-LS`

Status: draft

Files:

- `include/minisolver/algorithms/line_search.h`

Owner layer:

- Globalization strategy implementations.

## Purpose

Own no-line-search, merit, and filter line-search strategies, candidate
construction, fraction-to-boundary use, merit/filter scalar calculation,
accepted-step refresh, SOC integration points, and barrier-update history reset.

## Inputs

| Input | Source | Assumptions |
| --- | --- | --- |
| Active trajectory, `ProblemData`, `StageLinearization`, and `StageDirection` | Riccati solve / solver route | Active values, active linearization, and direction fields are current. |
| Linear solver and `dir_soc` buffer | Solver route | Used for factor-reuse SOC back-solve if enabled. |
| `mu`, `reg`, config | Solver context/config | Current algorithmic values. |

## Outputs

| Output | Consumer | Meaning |
| --- | --- | --- |
| Accepted active trajectory | Solver route | Value-refreshed `trial` swapped into active buffer. |
| `LineSearchResult` | Solver route | Alpha, `swapped` flag, status, and SOC flags. |
| Strategy history | Strategy instance | Merit/filter internal state. |

## Owned State

| State | Lifetime | Notes |
| --- | --- | --- |
| Merit penalty/filter entries | Strategy lifetime | Reset on construction, explicit reset, or barrier update where needed. |

## Public API Surface

- `LineSearchStrategy<Model, MAX_N>`
- `NoLineSearch`
- `MeritLineSearch`
- Filter line-search implementation in the same header.

## Internal Contracts

- Trial evaluation (`evaluate_trial_stage_`) runs value-only model evaluation (`evaluate_stage_values`), never Jacobians, Hessians, or implicit sensitivity LU solves.
- Accepted steps set `LineSearchResult::swapped = true` alongside `trajectory.swap()` so the outer solver loop refreshes only `StageLinearization` on the next step.
- Non-finite merit, filter, or derivative scalars should surface as numerical
  failure, not silent rejection loops.
- Barrier update invalidates comparable merit/filter history when required.

## Hot-Path And Allocation Policy

- Hot path: yes
- Solve-time allocation allowed: no on default configured paths
- Notes: strategy history must be pre-sized or fixed where allocation claims
  apply.

## Failure Semantics

| Failure | Status/reason path | Notes |
| --- | --- | --- |
| Tiny boundary alpha | `LineSearchResult` with zero alpha; solver classifies | May become tiny-step or line-search failure. |
| Non-finite merit/filter scalar | `NUMERICAL_ERROR` path | Boundary semantic. |
| Exhausted backtracking | Line-search failure path | Solver route maps final status/reason. |

## Tests And Evidence

| Evidence | Scope |
| --- | --- |
| `tests/test_line_search.cpp` | Merit/filter/no-line-search behavior. |
| `tests/test_soft_constraints.cpp` | Soft penalties and line-search candidates. |
| `tests/test_memory.cpp` | Allocation-sensitive solve paths. |

## Known Gaps

- Current globalization contracts are split across
  [`../contracts/line-search-contract.md`](../contracts/line-search-contract.md),
  [`../contracts/merit-line-search-contract.md`](../contracts/merit-line-search-contract.md),
  and
  [`../contracts/filter-line-search-contract.md`](../contracts/filter-line-search-contract.md).
  Remaining merit/filter evidence is tracked per contract row.
