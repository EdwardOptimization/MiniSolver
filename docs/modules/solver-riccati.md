# Solver Riccati And Linear Solve

Module ID: `MOD-SOLVER-RICCATI`

Status: draft

Files:

- `include/minisolver/solver/riccati.h`
- `include/minisolver/solver/kkt_assembler.h`
- `include/minisolver/algorithms/riccati_solver.h`
- `include/minisolver/algorithms/linear_solver.h`
- `include/minisolver/algorithms/linear_solve_result.h`

Owner layer:

- KKT/Riccati direction solve and linear-solve result reporting.

## Purpose

Own barrier derivative assembly, Riccati factorization (`cpu_serial_factor_and_solve`),
vector-only factor-reuse back-solves (`cpu_serial_solve_with_factors` for Mehrotra
corrector and `cpu_serial_solve_soc_ipopt` for standard IPOPT Eq. 27 SOC),
dual/slack direction recovery, optional dynamics-defect refinement, and
unsupported backend reporting.

## Inputs

| Input | Source | Assumptions |
| --- | --- | --- |
| `StageIterate`, `StageProblemData`, and `StageLinearization` | Model evaluation and initialization | Derivatives are current for the active iterate. |
| `mu`, `reg`, inertia strategy | Solver context/config | Positive finite algorithmic values. |
| Soft/hard constraint metadata | Core semantics/model traits | Structural metadata is compile-time. |
| Optional `AffineSlackDual` or SOC `StageIterate` | Mehrotra/SOC callers | Contains `3*NC` affine predictor scalars or SOC trial values. |

## Outputs

| Output | Consumer | Meaning |
| --- | --- | --- |
| `StageDirection` (`dx, du, ds, dlam, dsoft_s`) | Line search and residual checks | Search direction. |
| `K`, `d`, `Vxx`, `H_bar`, `sigma`, `QuuStageFactor` | Factor-reuse back-solve, refinement | Cached KKT/Riccati factorization and feedforward vector in `RiccatiWorkspace`. |
| `LinearSolveResult` | Solver route | Success/failure and degraded-step diagnostics. |

## Owned State

| State | Lifetime | Notes |
| --- | --- | --- |
| `RiccatiWorkspace` | Linear solver lifetime | Fixed-size stage workspace, `QuuStageFactor`, and factor-validity metadata. |
| `RiccatiSolver::workspace` | Solver lifetime | Reused across predictor, corrector, and SOC without allocation. |

## Public API Surface

- `LinearSolver<NX, NU, NC, NP, MAX_N>` internal polymorphic base (`solve`, `solve_with_factors`, `solve_soc`, `refine_direction`).
- `LinearSolveResult`
- `RiccatiSolver<Model, MAX_N>`

## Internal Contracts

- CPU serial Riccati separates `O(N * NX^3)` matrix factorization (`solve`) from `O(N * NX^2)` vector-only back-solves (`solve_with_factors` for Mehrotra corrector and `solve_soc` for standard IPOPT Eq. 27 second-order correction), reusing cached active factors when valid for horizon `N`.
- Single-variable box-bound rows (`BOX_STATE` / `BOX_CONTROL` in `constraint_row_meta`) execute `O(1)` diagonal/index updates without dense `C/D` storage or multiplications; dense `C/D` kernels compile out completely when `NC_GEN == 0`.
- GPU backends must fail explicitly until implemented.
- Barrier derivative formulas must use shared constraint semantics.
- Linear-solve failure must return a structured result, not partially hidden
  side state.

## Hot-Path And Allocation Policy

- Hot path: yes
- Solve-time allocation allowed: no
- Notes: workspace is persistent. Final stationarity evaluation belongs to the
  backend-independent termination kernel and does not invoke Riccati.

## Failure Semantics

| Failure | Status/reason path | Notes |
| --- | --- | --- |
| Factorization/linear solve failure | `LINEAR_SOLVE_FAILED` | Solver route owns retry and status projection. |
| Degraded/frozen step | `degraded_step` diagnostics | Not necessarily terminal. |
| Unsupported GPU backend | Failed `LinearSolveResult` | No silent CPU fallback. |

## Tests And Evidence

| Evidence | Scope |
| --- | --- |
| `tests/test_riccati.cpp` | Riccati solve behavior. |
| `tests/test_implicit_sparse_riccati.cpp` | Generated/fused Riccati paths. |
| `tests/test_soft_constraints.cpp` | Soft row KKT derivatives. |
| `tests/test_memory.cpp` | Allocation behavior. |

## Known Gaps

- Riccati sigma convention, regularization, and soft derivative behavior are
  covered by
  [`../contracts/riccati-contract.md`](../contracts/riccati-contract.md),
  [`../contracts/regularization-contract.md`](../contracts/regularization-contract.md),
  [`../contracts/hard-constraints-contract.md`](../contracts/hard-constraints-contract.md),
  and
  [`../contracts/soft-constraints-contract.md`](../contracts/soft-constraints-contract.md).
