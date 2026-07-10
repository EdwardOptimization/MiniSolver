# Embedded Profile Contract

Status: host profile covered

Owner modules:

- `MOD-RUNTIME`
- `MOD-SOLVER-ROUTE`
- `MOD-MODEL-CODEGEN`
- `MOD-TESTING`

Coverage matrix:

- [`../testing/contract-coverage-matrix.md`](../testing/contract-coverage-matrix.md)

## Scope

The opt-in profile verifies the portable header path used by constrained NMPC
applications: MiniMatrix, no exceptions, no RTTI, no iostream, generated-model
execution, direct setup failures, and zero solve-time heap allocation.

Platform-specific compiler, linker, stack, binary-size, RTOS, and deadline
qualification are outside this generic profile. Add them only when a concrete
deployment target and budget exist.

## Inputs And Outputs

| Item | Owner | Contract |
| --- | --- | --- |
| `MINISOLVER_EMBEDDED_PROFILE` | Build user | Selects the constrained header profile. |
| `MINISOLVER_BUILD_TESTS` | Build user | Builds profile smoke tests only when explicitly enabled. |
| Generated model | MiniModel/codegen | Must match the MiniSolver revision and dynamics family. |
| Solver config/model data | Application | Public validation and finite-data contracts apply. |
| Solver status | MiniSolver | Numerical failures remain programmatically visible. |

## Contract IDs

| ID | Requirement | Evidence status |
| --- | --- | --- |
| `EMBED-001` | The profile selects MiniMatrix and disables exceptions and RTTI on supported GNU/Clang toolchains. | `covered` |
| `EMBED-002` | Solver and generated-model includes do not require iostream, sstream, or stream formatting; logging and profiling compile out. | `covered` |
| `EMBED-003` | A generated model and `MiniSolver::solve()` compile, link, and run through the profile smoke executable. | `covered` |
| `EMBED-004` | Invalid constructor/config invariants, including incompatible model/integrator families, fail at the public config boundary; valid configurations that produce non-finite model data return a numerical status. | `covered` |
| `EMBED-005` | Name lookup and solve setup do not require dynamic associative containers. | `covered` |
| `EMBED-006` | The solve path performs no heap allocation after construction and setup. | `covered` |

## Failure Semantics

| Failure | Required behavior |
| --- | --- |
| Unsupported compiler/profile combination | CMake configure failure. |
| Invalid constructor horizon/config without exceptions | Deterministic fail-fast; never clamp or continue. |
| Incompatible model/integrator family | Constructor fail-fast or `set_config()` returns `InvalidArgument`. |
| Valid model evaluation produces non-finite data | Existing finite checks return `NUMERICAL_ERROR`. |
| Allocation during the measured solve window | Smoke test failure. |

## Performance Constraints

- Profile bookkeeping must not add branches to valid per-stage solve paths.
- Logging and profiling storage must compile out, not merely suppress output.
- The profile does not relax finite checks, raw KKT termination, or status
  precedence.

## Evidence

| Contract IDs | Evidence |
| --- | --- |
| `EMBED-001`, `EMBED-002` | Warning-clean profile build, poison headers, `-fno-exceptions`, and `-fno-rtti`. |
| `EMBED-003`, `EMBED-005`, `EMBED-006` | `tests/embedded/embedded_smoke.cpp`. |
| `EMBED-004` | Embedded constructor subprocess tests and host `set_config()` regressions. |
