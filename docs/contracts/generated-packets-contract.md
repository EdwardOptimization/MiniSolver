# Generated Packets Contract

Status: draft

Owner modules:

- `MOD-MODEL-CODEGEN`
- `MOD-ALG-EVAL`

Related modules:

- `MOD-MATRIX`
- `MOD-SOLVER-RICCATI`

Coverage matrix:

- [`../testing/contract-coverage-matrix.md`](../testing/contract-coverage-matrix.md)

## Scope

Generated cost, dynamics, constraint, soft-weight, and fused Riccati packet
ownership, including clear vs full-overwrite rules.

## Contract IDs

| ID | Requirement | Evidence status |
| --- | --- | --- |
| `CODEGEN-020` | Generated functions own the packets they write and must leave them internally consistent. | `covered` |
| `CODEGEN-021` | A packet that is provably fully overwritten should not emit redundant clears. | `covered` |
| `CODEGEN-022` | A packet that is not fully overwritten must be cleared or initialized before sparse assignments. | `covered` |
| `CODEGEN-023` | L1 and L2 soft weight updates may be emitted separately when that avoids redundant zero/reset work. | `covered` |
| `CODEGEN-024` | Generated terminal packets must not rely on terminal control values unless explicitly projected. | `covered` |
| `CODEGEN-025` | Generated fused Riccati packets must be guarded by integrator compatibility metadata. | `covered` |
| `CODEGEN-026` | Single-variable constant-derivative inequalities (`BOX_STATE` with `include_terminal=True`, and `BOX_CONTROL` regardless of `include_terminal`) are classified at codegen time into `ConstraintRowMeta`, shrinking `StageLinearization::C` and `D` to `NC_GEN` general rows while preserving `NC` user row indexing. | `covered` |

## Inputs And Outputs

| Kind | Values |
| --- | --- |
| Inputs | Symbolic expressions, sparsity patterns, generation options |
| Outputs | C++ packet assignment code and metadata |

## Failure Semantics

| Failure | Required behavior |
| --- | --- |
| Not fully assigned packet without clear | Codegen/test failure. |
| Unsupported terminal control dependency | Warning or generated projection according to MiniModel policy. |
| Incompatible fused integrator | Solver avoids fused path. |

## Tests And Evidence

| Contract ID | Evidence | Status |
| --- | --- | --- |
| `CODEGEN-020` | `tests/test_asset_regressions.cpp`, `tests/minimodel/test_dynamics_dsl.py::test_generated_explicit_runge_kutta_matches_independent_oracle`, generated C++ compile/run checks in `tests/minimodel/*.py` | `covered` |
| `CODEGEN-021` | `tests/minimodel/test_residual_costs.py::test_full_generated_packets_skip_clear` | `covered` |
| `CODEGEN-022` | `tests/minimodel/test_residual_costs.py::test_sparse_generated_packets_zero_first_then_assign_nonzero` | `covered` |
| `CODEGEN-023` | `tests/minimodel/test_constraints.py::test_l1_only_soft_weight_update_does_not_clear_l2_packet`, `tests/minimodel/test_constraints.py::test_soft_constraint_parameter_weight_packet_updates_knot` | `covered` |
| `CODEGEN-024` | `tests/minimodel/test_terminal.py::test_generated_terminal_stage_uses_x_only_projection` | `covered` |
| `CODEGEN-025` | `tests/test_implicit_sparse_riccati.cpp`, `tests/minimodel/test_implicit_patterns.py` | `covered` |
| `CODEGEN-026` | `tests/minimodel/test_constraints.py::test_box_bound_extraction_metadata_and_shrunk_jacobians`, `tests/test_riccati.cpp::RiccatiTest.ExtractedBoxBoundsMatchGenericDenseKernelBitIdentically` | `covered` |

## Open Gaps

- No open P1 evidence gaps.
