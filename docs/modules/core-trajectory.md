# Core Trajectory

Module ID: `MOD-CORE-TRAJ`

Status: draft

Files:

- `include/minisolver/core/trajectory.h`

Owner layer:

- Active/candidate trajectory storage and swapping.

## Purpose

Own fixed-capacity double-buffered `StageIterate` storage (`active` and `trial`),
horizon resizing, and zero-copy pointer swaps when globalization accepts a trial
iterate.

## Inputs

| Input | Source | Assumptions |
| --- | --- | --- |
| Initial horizon | `MiniSolver` constructor | Clamped to `[0, MAX_N]`. |
| New horizon | `MiniSolver::resize_horizon()` | Validated by solver before resize. |
| Trial iterate writes | Line search and SOC | Constructed directly in `trial()` from `active()` + scaled `StageDirection`. |

## Outputs

| Output | Consumer | Meaning |
| --- | --- | --- |
| Active trajectory | Solver phases and public setters/getters | Current iterate (`StageIterate` array). |
| Trial trajectory | Line search and SOC | Trial iterate written in place during backtracking/SOC. |
| Swapped active/trial pointers | Solver route | Accepted trial becomes active in `O(1)`. |

## Owned State

| State | Lifetime | Notes |
| --- | --- | --- |
| `memory_A`, `memory_B` | Solver lifetime | Two fixed arrays of `MAX_N + 1` `StageIterate` elements. |
| `active_ptr`, `trial_ptr` | Solver lifetime | Pointer swap only. |
| `N` | Solver lifetime | Current valid horizon. |

## Public API Surface

- `Trajectory::active()`
- `Trajectory::trial()`
- `Trajectory::swap()`
- `Trajectory::resize()`
- `Trajectory::reset()`

## Internal Contracts

- `Trajectory` stores only `StageIterate` (`x, u, s, lam, soft_s` and value packets); problem parameters/scales and derivative matrices live in dedicated single-copy buffers (`ProblemData`, `StageLinearization`) and are never copied across `Trajectory`.
- Line search constructs trial points directly into `trial()` from `active()` + `alpha * dir` without pre-copying the active buffer.
- `swap()` must not allocate and must not copy buffers.
- Newly exposed stages after grow are zero-initialized in both buffers.

## Hot-Path And Allocation Policy

- Hot path: yes
- Solve-time allocation allowed: no
- Notes: arrays are owned by value; swap is pointer-only.

## Failure Semantics

| Failure | Status/reason path | Notes |
| --- | --- | --- |
| Invalid resize inside `Trajectory` | No-op | Public validation is owned by `MiniSolver::resize_horizon()`. |

## Tests And Evidence

| Evidence | Scope |
| --- | --- |
| `tests/test_solver.cpp` | Horizon and solve behavior. |
| `tests/test_line_search.cpp` | Candidate preparation through globalization. |
| `tests/test_memory.cpp` | Allocation behavior. |

## Known Gaps

- Trajectory behavior is currently covered by solve-loop, memory-allocation,
  and line-search contracts. Add a dedicated trajectory contract only if future
  changes expose trajectory ownership or copy/swap semantics beyond those
  domains.
