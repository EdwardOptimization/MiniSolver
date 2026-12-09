# Review Issue Ledger: 2026-08-19 Multi-Agent Adversarial Review

Date: 2026-08-19 (consolidated into repository ledger from local multi-agent review artifacts)

Baseline reviewed: `eb6e913` (`docs: retain embedded refactor RT-G1 evidence`)

This document records the surviving, source-verified findings from the August
18-19, 2026 whole-project adversarial review and mutation-mining workflows
(contract drift audit, executable reproduction verification, mutation-survival
clustering, and adversarial patch falsification). Each item below has been
re-anchored against the current repository source before recording.

Every follow-up code change from this ledger must follow the MiniSolver
evidence gate:

1. Reproduce the failure or gap with a focused red test, benchmark, or static check.
2. Apply the smallest behavior fix inside the owning module boundary.
3. Re-run Eigen, `MiniMatrix`, and embedded-profile tests plus docs freshness gates.
4. Do not add defensive hot-path branches or public config knobs without failing evidence (`docs/reviews/overdesign-ledger.md`).

## Status Legend

| Status | Meaning |
| --- | --- |
| `fixed` | Red test, minimal fix, and contract update have landed. |
| `confirmed` | Verified directly in current source and/or executable reproducer; awaiting red test and fix. |
| `partly-confirmed` | Mechanism exists in current source, with bounded scope or partial mitigation. |
| `deferred-design` | Real theory, API, or architecture debt that requires a deliberate design decision before code changes. |

## Landed From This Review Batch

1. **Mehrotra `sigma == 1.0` fixed-point stall (`BARR-004`)** — `fixed`
   - Location: `include/minisolver/algorithms/barrier_update.h`
   - Mechanism: When active inequality constraints block the affine step (`mu_aff >= mu_curr`), clamping `sigma` at `1.0` made `mehrotra_target_mu()` return `mu_curr` unchanged. Because `mehrotra_target_mu()` is the sole writer of `mu` in `MEHROTRA` mode, `mu` froze above `mu_final` (including on the `01_car_tutorial` active-obstacle scenario, terminating with `FEASIBLE` / `INSUFFICIENT_PROGRESS` instead of `OPTIMAL`).
   - Adversarial finding: Aggressive centering caps such as `sigma <= 0.8` regressed convex QP and constrained NMPC cases during falsification sweeps.
   - Resolution: Bound `sigma <= kSigmaMax` (`0.999`) as a strictness margin rather than a centering ceiling, covered by `SolverQualityTest.MehrotraBarrierTargetDoesNotStallAboveFloor` and `SolverQualityTest.MehrotraDrivesBarrierMuDownWithActiveObstacle`.

2. **`get_constraint_val()` row-scaling unit leak (`SCALE-001`)** — `fixed`
   - Location: `include/minisolver/solver/solver.h`
   - Mechanism: `get_constraint_val(stage, idx)` returned `true_constraint_value()` (`kp.g_true`), exposing internal row-scaled units whenever `constraint_scaling != NONE` while `kp.g_unscaled` already held the raw model-unit residual.
   - Resolution: Route `get_constraint_val()` through `detail::unscaled_true_constraint_value<Model>()`, document that `get_slack()` / `get_dual()` remain in internal scaled units, and cover with `ScalingRegressionTest.ConstraintValueAccessorStaysInModelUnitsUnderRowScaling`.

## P0: Numerical Correctness And Scaling Invariants (Open)

| ID | Finding | Status | Source Location | Verification / Next Action |
| --- | --- | --- | --- | --- |
| `REV-202608-01` | Eigen `MatOps::symmetrize()` suffers from transpose self-aliasing (`m = 0.5 * (m + m.transpose())`), retaining 25% of input asymmetry and diverging from `MiniMatrix`. | `fixed` | `include/minisolver/matrix/matrix_defs.h` | Fixed in `b689ae5`: off-diagonal pairs are averaged in place, covered by `MatrixTest.MatOpsSymmetrizeProducesExactSymmetricAverageWithoutSelfAliasing` on both Eigen and `MiniMatrix`. |
| `REV-202608-02` | Eigen `MatOps::norm_inf()` delegates to `lpNorm<Eigen::Infinity>()`, which silently ignores `NaN` entries (e.g., `norm_inf([1, NaN, 2]) == 2`), breaking backend parity with `MiniMatrix` (`2fe6f17`) and `MAT-004` / `NUM-003`. | `fixed` | `include/minisolver/matrix/matrix_defs.h` | Fixed in `b689ae5`: bit-level `is_finite_scalar` propagates `NaN`/`Inf` as non-finite `+inf` matching `MiniMatrix`, covered by `MatrixTest.MatOpsNormInfPropagatesNonFiniteEntries`. |
| `REV-202608-03` | `feasibility_restoration()` compares row-scaled `compute_max_violation(traj)` against raw-unit `config.tol_con * config.feasible_tol_scale`, and enters its inner loop at `restoration_mu` without re-centering `(s, lam)`, which can collapse inner dual step sizes or misclassify scaled restoration completion. | `confirmed` | `include/minisolver/solver/solver.h:1800-1885` | Add a badly scaled infeasible-start restoration regression test; compare raw violation (`compute_unscaled_max_violation`) against `feasible_bound` while keeping relative improvement consistent, and verify `(s, lam)` initialization at restoration entry. |
| `REV-202608-04` | `apply_slack_reset_()` computes `min_s = std::abs(kp.g_val(i)) + std::sqrt(context_.solve.mu)`, summing a row-scaled constraint residual with an objective-scaled barrier root. | `confirmed` | `include/minisolver/solver/solver.h:2580-2601` | Establish unit-consistent slack-reset floor semantics under active `constraint_scaling` / `objective_scaling` with a focused scaling regression test before changing the formula. |
| `REV-202608-05` | Mehrotra `compute_fraction_to_boundary_()` uses raw `l1_soft_dual_gap` without positivity clamping; if `soft_dual <= 0` while `dsoft_dual < 0`, `-soft_dual / dsoft_dual` becomes non-positive and corrupts `alpha_aff` / `mu_aff`. | `confirmed` | `include/minisolver/solver/solver.h:1196-1213` | Add a unit test exercising an L1/mixed soft iterate near or beyond the upper dual boundary and align the positivity guard with `positive_l1_soft_dual_gap` / line-search fraction-to-boundary handling. |
| `REV-202608-06` | `fast_inverse()` checks leading principal minors (`D1`, `D2`, `D3`) against the same unscaled `config.singular_threshold` (`1e-9`). Because an `m x m` determinant scales as `lambda^m`, a well-conditioned small-magnitude SPD `Q_uu` (e.g., `diag(1e-4, 1e-4, 1e-4)`, `det = 1e-12`) fails `fast_inverse()` and triggers the degraded control-freeze fallback. | `confirmed` | `include/minisolver/solver/riccati.h:460`, `include/minisolver/matrix/kernels.h` | Add a small-magnitude unit-conditioned `NU=2` and `NU=3` LQR/Riccati test; check scale-appropriate Cholesky/LDLT pivots instead of raw higher-order determinants against a linear threshold. |
| `REV-202608-07` | Generated `compute_soc_constraints()` calls full-stage `compute_qp_constraints(trial_kp)` and `compute_true_constraints(trial_kp)` unconditionally, violating `CON-022` when called on terminal knot `k = N` with `include_terminal=False` rows. | `confirmed` | `python/minisolver/MiniModel.py:828-837`, `include/minisolver/algorithms/line_search.h` | Add a generated-model SOC regression with a stage-only (`include_terminal=False`) nonlinear constraint active near the horizon end and project terminal SOC constraints consistently with `compute_terminal_*_constraints`. |

## P1: API, Snapshot, Build/CI, And Documentation Alignment (Open)

| ID | Finding | Status | Source Location | Verification / Next Action |
| --- | --- | --- | --- | --- |
| `REV-202608-08` | `SolverSnapshotIO::Snapshot::KnotData` serializes `s`, `soft_s`, and `lam` in internal scaled units without storing `objective_scale` or `constraint_row_scale`, so reloading a scaled snapshot loses the exact primal-dual unit frame until re-evaluated. | `confirmed` | `include/minisolver/debug/solver_snapshot.h:91-111` | Document or version snapshot scaling metadata in a dedicated `MOD-DEBUG-SNAPSHOT` pass with round-trip scaled replay tests. |
| `REV-202608-09` | Public primal-dual unit split: `get_constraint_val()`, `SolverInfo::mu`, and `SolverInfo::unscaled_primal_inf` are in raw model units, while `get_slack()`, `get_dual()`, and `SolverInfo::{dual_inf, complementarity_inf, barrier_centrality_inf}` remain in internal scaled units. | `deferred-design` | `include/minisolver/solver/solver.h:624-751`, `docs/contracts/scaling-contract.md` | Explicitly documented in `scaling-contract.md`. Unifying the full dual/diagnostic surface in model units requires a holistic contract decision (including `set_slack_guess` / `set_dual_guess`). |
| `REV-202608-10` | `CMakeLists.txt` unconditionally appends `-O3` on GNU/Clang even when `CMAKE_BUILD_TYPE=Debug`, and `.github/workflows/ci.yml` runs UBSan without `-fno-sanitize-recover=all` (so undefined behavior logs warnings without failing `ctest`); `MINISOLVER_ENABLE_FAST_MATH=ON` is never compiled in CI. | `confirmed` | `CMakeLists.txt:73-81`, `.github/workflows/ci.yml:81-87` | Move `-O3` to configuration-specific flags (preserving Debug symbols/unoptimized sanitizer fidelity), add `-fno-sanitize-recover=all` (or `undefined`) to the CI sanitizer job, and either gate or test `MINISOLVER_ENABLE_FAST_MATH`. |
| `REV-202608-11` | `README.md` Quick Start declares 5 states (`px, py, vx, vy, vz`) but only 3 `Dot()` equations (raising `ValueError` on `model.generate()`), and Embedded Deployment Notes still state that a `no-exceptions` embedded profile is not yet documented despite `MINISOLVER_EMBEDDED_PROFILE`. | `confirmed` | `README.md:76-95`, `README.md:146-148` | Fix the Quick Start dynamics snippet (or state list), prefer zero-allocation scalar/buffer control retrieval in real-time examples, and align embedded notes with `docs/contracts/embedded-profile-contract.md`. |
| `REV-202608-12` | Zero-malloc edge paths: string-name setters (`set_parameter(stage, name, val)`, etc.) and `warn_if_solver_plan_degraded_()` (`MLOG_WARN` stream formatting when `print_level >= WARN`) can allocate if reached during `solve()`. | `partly-confirmed` | `include/minisolver/solver/solver.h:327-390`, `include/minisolver/solver/solver.h:2700-2731` | Default real-time configuration (`print_level = NONE`, index-based callback setters) remains zero-malloc; replace `std::string` parameter views with `std::string_view` (`C++17`) to remove caller string construction overhead. |
| `REV-202608-13` | Shrinking horizon via `resize_horizon(new_n)` leaves the newly exposed terminal knot's stale control-related dual/slack state unprojected when `REUSE_PRIMAL_DUAL` warm start is active. | `partly-confirmed` | `include/minisolver/solver/solver.h:219-238` | Add a `resize_horizon` shrink + `REUSE_PRIMAL_DUAL` regression test and clear/re-center terminal control state at the new terminal boundary if confirmed failing. |

## P2: Hot-Path Efficiency, Dead Seams, And Test Discrimination Gaps (Open)

| ID | Finding | Status | Source Location | Verification / Next Action |
| --- | --- | --- | --- | --- |
| `REV-202608-14` | Redundant full-horizon model/derivative evaluations: `evaluate_step_model_()` re-evaluates all stages at iteration start even immediately after line search has evaluated an accepted candidate, and `ACCEPTABLE_NMPC` triggers extra full-horizon postsolve sweeps per iteration. | `confirmed` | `include/minisolver/solver/solver.h:955-975`, `include/minisolver/solver/solver.h:1014-1029` | Design packet-freshness reuse carefully (watch model-update callbacks, SOC-only evaluations, and scaling transitions) and require paired realtime benchmark proof before landing. |
| `REV-202608-15` | `initialize_mixed_l1_l2_constraint_primal_dual()` always executes a fixed 80-iteration safeguarded-Newton loop without an early-convergence residual exit, adding avoidable latency on SQP-RTI cold starts with mixed soft rows. | `confirmed` | `include/minisolver/algorithms/initialization.h:45-60` | Add a central-path residual termination check inside the Newton loop and benchmark cold-start SQP-RTI overhead before/after. |
| `REV-202608-16` | Mehrotra centering ratio used `mu_aff / mu_curr` (barrier parameter) rather than `mu_aff / avg_complementarity_gap`, making the upper `sigma` clamp load-bearing; additionally, `BarrierUpdateKernel::update_mu()` contains an unreachable `BarrierStrategy::MEHROTRA` branch. | `fixed` | `include/minisolver/algorithms/barrier_update.h`, `include/minisolver/algorithms/residual_stagnation_monitor.h` | Centering denominator and `>= 1%` stagnation/filter reset gating fixed in `f61e402` (`race_cars` `max_ms` `13.16 -> 6.48 ms`, `ExtBicycle Mehrotra NoLS` `209 -> 16` iters, `01_car_tutorial` `OPTIMAL` in 23 iters). Only the unused `MEHROTRA` switch arm in `update_mu()` remains optional cleanup. |
| `REV-202608-17` | `DirectionRefinementMode::DYNAMICS_DEFECT_ROLLOUT` re-evaluates the same linear recurrence (`dx_{k+1} = A dx_k + B du_k + defect`) already enforced by the Riccati forward sweep, correcting only floating-point roundoff while forcing a full trajectory copy in `prepare_direction_workspace_()`. | `partly-confirmed` | `include/minisolver/algorithms/riccati_solver.h:53-124`, `include/minisolver/solver/solver.h:1158-1162` | Off by default (`DirectionRefinementMode::NONE`). Verify whether any replay/ill-conditioned horizon benefits from double-precision rollout cleanup; otherwise deprecate instead of expanding. |
| `REV-202608-18` | Mutation-mining test-discrimination gaps: (a) `SolverInfo::mu` and `barrier_centrality_inf` lacked exact numeric value assertions in `DIAG-003`; (b) `kkt_residual.h` lacked per-stage interior knot stationarity assertions; (c) `apply_trajectory_objective_scale` soft-weight renormalization only ran on models with constant per-knot Hessians (`ratio == 1`); (d) `SOC-006` had no test forcing active SOC rejection; (e) `benchmark_suite.cpp` default obstacle placement left the obstacle inactive across several presets. | `confirmed` | `tests/`, `tools/benchmark_suite/benchmark_suite.cpp` | Tighten targeted unit assertions in `test_status.cpp`, `test_barrier_residual_contract.cpp`, `test_scaling_regressions.cpp`, and `test_line_search.cpp` in dedicated `test-only` commits. |

## Recommended Triage Order

1. ~~**Backend numerical parity (`REV-202608-01`, `REV-202608-02`)**~~ — completed in `b689ae5` (alongside Mehrotra gap-referenced centering and `>= 1%` reset gating in `f61e402`).
2. **Small-`NU` `fast_inverse` threshold scaling (`REV-202608-06`) and Mehrotra L1 soft-dual step guard (`REV-202608-05`)**: Both are localized numerical bugs on existing hot paths.
3. **Scaling boundary consistency in restoration, slack reset, and terminal SOC (`REV-202608-03`, `REV-202608-04`, `REV-202608-07`)**: Pair each with a dedicated red regression test.
4. **CI sanitizer/Debug flag fidelity (`REV-202608-10`) and `README.md` Quick Start accuracy (`REV-202608-11`)**: High leverage before any public release or external benchmark push.
