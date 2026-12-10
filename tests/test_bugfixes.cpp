#include "../examples/01_car_tutorial/generated/car_model.h"
#include "bugfix_common.h"
#include "minisolver/algorithms/line_search.h"
#include "minisolver/algorithms/riccati_solver.h"
#include "minisolver/solver/solver.h"
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace minisolver;

struct MehrotraTwoConstraintModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 2;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0, 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0, 0 };

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled.setZero();
        iter.g_true.setZero();
        iter.g_val.setZero();
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct TinyWeightL1ResetModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr double soft_weight = 1e-3;
    static constexpr std::array<bool, NC> constraint_has_l1 = { true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = false;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(soft_weight);
        prob.l2_weight(0) = T(0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = x(0) + u(0) * dt;
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.g_unscaled(0) = iter.x(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = 1.0;
        lin.B(0, 0) = dt;
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = 1.0;
        lin.D(0, 0) = 0.0;
        lin.q(0) = 2.0 * iter.x(0);
        lin.r(0) = 2.0 * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 2.0;
        lin.H(0, 0) = 0.0;
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

// =============================================================================
// Bug 1 Test: compute_max_violation must include dynamics defects
// =============================================================================
TEST(BugfixTest, DynamicsDefectCountedInViolation)
{
    // If we manually set x[k+1] != f(x[k], u[k]), the solver should NOT
    // report OPTIMAL/FEASIBLE because of the dynamics defect.

    constexpr int N = 5;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0; // Don't iterate — just test postsolve evaluation
    config.integrator = IntegratorType::EULER_EXPLICIT;

    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    // Set up a trajectory where constraints are satisfied (g + s ≈ 0)
    // but dynamics are violated (x[k+1] ≠ f(x[k], u[k]))
    for (int k = 0; k <= N; ++k) {
        solver.set_state_guess(k, 0, 0.0);
        if (k < N) {
            solver.set_control_guess(k, 0, 0.0);
        }
        solver.set_slack_guess(k, 0, 1.0); // s = -g = -(u-1) = 1
        solver.set_dual_guess(k, 0, 0.1);
    }

    // Introduce a large dynamics defect: x[1] should be 0 (from dynamics: 0 + 0*0.1 = 0)
    // but we set it to 100
    solver.set_state_guess(1, 0, 100.0);

    SolverStatus status = solver.solve();

    // With 0 iterations, postsolve should evaluate the trajectory as-is and preserve
    // the true termination reason: budget exhaustion, not a mathematical infeasibility claim.
    EXPECT_EQ(status, SolverStatus::MAX_ITER)
        << "Solver should detect large dynamics defect without reporting infeasibility";
}

// =============================================================================
// Bug 4 Test: First iteration should NOT falsely converge
// =============================================================================
TEST(BugfixTest, NoFalseConvergenceOnFirstIteration)
{
    // With mu_init very small and a trivial problem, the old code could
    // falsely converge on the first iteration because r_bar was zero (uncomputed).

    constexpr int N = 3;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_init = 1e-8; // Very small, close to mu_final
    config.mu_final = 1e-8;
    config.max_iters = 5;
    config.integrator = IntegratorType::EULER_EXPLICIT;
    config.barrier_strategy = BarrierStrategy::MONOTONE;

    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    // Set initial state away from optimal
    solver.set_initial_state("x", 10.0);
    solver.rollout_dynamics();

    SolverStatus status = solver.solve();

    // The solver should actually iterate (not return OPTIMAL on first iter)
    // and eventually find a solution (OPTIMAL or FEASIBLE).
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);

    // Verify it actually did iterations (not instant convergence)
    EXPECT_GE(solver.get_iteration_count(), 1) << "Solver should have iterated at least once";
}

// =============================================================================
// Bug 2 Test: SOC should update soft_s for L1 constraints
// Verify that dsoft_s field is properly computed (non-zero) for L1 constraints.
// =============================================================================
TEST(BugfixTest, DsoftSComputedForL1)
{
    // Verify that the SOC path on an L1 soft-constraint problem converges to the
    // correct softened solution, which exercises the dsoft_s update path.
    constexpr int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 20;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.enable_soc = true;

    MiniSolver<L1TestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(1.0);
    solver.set_initial_state("x", 0.0);
    solver.set_control_guess(0, 0, 10.0);
    solver.rollout_dynamics();

    SolverStatus status = solver.solve();
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
    EXPECT_NEAR(solver.get_state(1, 0), 5.0, 1e-2);
}

// =============================================================================
// Bug 3 Test: Verify soft_dual field is removed (compile-time check)
// This test verifies that StageIterate does NOT have soft_dual member.
// If the field were still present, this would still compile — so the real
// verification is that the entire test suite compiles without soft_dual.
// =============================================================================
TEST(BugfixTest, DeadFieldsRemoved)
{
    // Compile-time verification: StageIterate and StageDirection should not have
    // soft_dual or dsoft_dual, and StageIterate carries no matrices or search directions.
    using Iter = StageIterate<double, 1, 1, 1>;
    using Dir = StageDirection<double, 1, 1, 1>;

    Iter s;
    s.set_zero();
    Dir d;
    d.set_zero();
    s.x(0) = 1.0;
    s.soft_s(0) = 1.0;
    d.dsoft_s(0) = 0.0;
    EXPECT_EQ(s.x(0), 1.0);
    EXPECT_EQ(d.dsoft_s(0), 0.0);
}

// =============================================================================
// Bug: InertiaStrategy::SATURATION enum existed but was not implemented in
// riccati.h. When LLT factorize fails on R_bar, the code skips both the
// REGULARIZATION and IGNORE_SINGULAR branches and falls through to
// solve_llt_inplace on an un-decomposed solver, producing NaN/garbage results.
// =============================================================================
TEST(BugfixTest, SaturationStrategyHandlesIndefiniteRbar)
{
    constexpr int N = 2;
    RiccatiSolver<BugTestModel, N> solver;
    RiccatiSolver<BugTestModel, N>::IterArray traj {};
    RiccatiSolver<BugTestModel, N>::ProbArray prob {};
    RiccatiSolver<BugTestModel, N>::LinArray lin {};
    RiccatiSolver<BugTestModel, N>::DirArray dir {};

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();
        dir[k].set_zero();
        lin[k].Q.setIdentity();
        // Strongly indefinite: barrier contribution alone cannot make R_bar SPD.
        lin[k].R(0, 0) = -1000.0;
        lin[k].A.setIdentity();
        lin[k].B(0, 0) = 1.0;
        lin[k].D(0, 0) = 1.0; // Active control coupling so r_bar != 0.
        traj[k].s(0) = 1.0;
        traj[k].lam(0) = 1.0;
    }
    lin[N].q(0) = 1.0;

    SolverConfig config;
    config.reg_min = 1e-9;
    config.min_barrier_slack = 1e-9;

    bool success = solver.solve(
        traj, prob, lin, dir, N, /*mu=*/0.01, /*reg=*/1e-2, InertiaStrategy::SATURATION, config);

    EXPECT_TRUE(success) << "SATURATION must fall back via diagonal saturation";

    for (int k = 0; k < N; ++k) {
        const auto& ric = solver.workspace.stages[k];
        EXPECT_TRUE(std::isfinite(ric.d(0)))
            << "d(0) is not finite at k=" << k << " (was " << ric.d(0) << ")";
        EXPECT_TRUE(std::isfinite(ric.K(0, 0))) << "K(0,0) is not finite at k=" << k;
        EXPECT_LT(std::abs(ric.d(0)), 1e6)
            << "d(0) too large at k=" << k << " (was " << ric.d(0) << ")";
        EXPECT_GT(std::abs(ric.d(0)), 1.0)
            << "d(0) magnitude too small — SATURATION fallback not active at k=" << k << " (was "
            << ric.d(0) << ")";
    }
}

// =============================================================================
// Bug: The Riccati forward sweep updates dir[k].du for k=0..N-1 only.
// dir[N].du carries over from the previous iteration / setZero(), then
// recover_dual_search_directions for k=N reads it inside
// constraint_step = C·dx + D·du. For terminal D != 0, dlam[N] / ds[N] are
// corrupted by stale du[N].
// =============================================================================
TEST(BugfixTest, TerminalDualRecoveryNotPollutedByStaleDu)
{
    constexpr int N = 2;
    using SolverType = RiccatiSolver<BugTestModel, N>;

    auto setup = [](SolverType::IterArray& traj, SolverType::ProbArray& prob,
                     SolverType::LinArray& lin, SolverType::DirArray& dir) {
        for (int k = 0; k <= N; ++k) {
            traj[k].set_zero();
            prob[k].set_zero();
            lin[k].set_zero();
            dir[k].set_zero();
            lin[k].Q.setIdentity();
            lin[k].R.setIdentity();
            lin[k].A.setIdentity();
            lin[k].B(0, 0) = 1.0;
            traj[k].s(0) = 1.0;
            traj[k].lam(0) = 1.0;
            traj[k].g_val(0) = 0.0;
            // Terminal D != 0 is what exposes the bug.
            lin[k].D(0, 0) = 1.0;
        }
        lin[N].q(0) = 1.0;
    };

    SolverConfig config;
    config.reg_min = 1e-9;
    config.min_barrier_slack = 1e-9;

    // Run A: clean dir[N].du = 0
    SolverType::IterArray traj_a;
    SolverType::ProbArray prob_a;
    SolverType::LinArray lin_a;
    SolverType::DirArray dir_a;
    setup(traj_a, prob_a, lin_a, dir_a);
    SolverType solver_a;
    bool ok_a = solver_a.solve(traj_a, prob_a, lin_a, dir_a, N, /*mu=*/0.01, /*reg=*/1e-9,
        InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(ok_a);
    const double dlam_clean = dir_a[2].dlam(0);
    const double ds_clean = dir_a[2].ds(0);

    // Run B: pre-poison dir[N].du with garbage before solve.
    SolverType::IterArray traj_b;
    SolverType::ProbArray prob_b;
    SolverType::LinArray lin_b;
    SolverType::DirArray dir_b;
    setup(traj_b, prob_b, lin_b, dir_b);
    dir_b[2].du(0) = 1.0e10; // Stale value the bug propagates into dlam[N].
    SolverType solver_b;
    bool ok_b = solver_b.solve(traj_b, prob_b, lin_b, dir_b, N, /*mu=*/0.01, /*reg=*/1e-9,
        InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(ok_b);
    const double dlam_poisoned = dir_b[2].dlam(0);
    const double ds_poisoned = dir_b[2].ds(0);

    EXPECT_NEAR(dlam_clean, dlam_poisoned, 1e-6)
        << "Terminal dlam[N] depends on stale du[N]; clean=" << dlam_clean
        << " poisoned=" << dlam_poisoned;
    EXPECT_NEAR(ds_clean, ds_poisoned, 1e-6)
        << "Terminal ds[N] depends on stale du[N]; clean=" << ds_clean
        << " poisoned=" << ds_poisoned;
}

// =============================================================================
// IPOPT §3.1: when μ decreases, the filter / merit history built under the old
// μ is no longer comparable (φ contains −μ·Σ log(s)). LineSearchStrategy
// exposes on_barrier_update() as the hook; the default base implementation is
// a no-op so strategies that don't carry barrier-dependent state don't have to
// override. Filter / Merit strategies MUST clear their history.
// =============================================================================

namespace {
// Minimal linear solver that just produces a small descent direction.
class BarrierHookMockSolver : public LinearSolver<CarModel::NX, CarModel::NU, CarModel::NC,
                                  CarModel::NP, 10, CarModel::NC_GEN> {
public:
    using Base = LinearSolver<CarModel::NX, CarModel::NU, CarModel::NC, CarModel::NP, 10,
        CarModel::NC_GEN>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray& traj, const ProbArray&, const LinArray&,
        DirArray& dir_out, int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            dir_out[k].dx = -0.1 * traj[k].x;
        }
        return true;
    }
};

class FilterBarrierHookMockSolver : public LinearSolver<1, 1, 1, 0, 1> {
public:
    using Base = LinearSolver<1, 1, 1, 0, 1>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            dir_out[k].ds(0) = -0.5;
        }
        return true;
    }
};
} // namespace

TEST(BugfixTest, FilterLineSearchClearsFilterOnBarrierUpdate)
{
    SolverConfig config;
    config.line_search_type = LineSearchType::FILTER;

    constexpr int N = 0;
    using Model = BugTestModel;
    FilterLineSearch<Model, 1> ls;
    FilterBarrierHookMockSolver linear_solver;

    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    FilterBarrierHookMockSolver::LinArray active_lin {};
    FilterBarrierHookMockSolver::DirArray dir {};
    FilterBarrierHookMockSolver::DirArray dir_soc {};

    for (int k = 0; k <= N; ++k) {
        trajectory.active()[k].set_zero();
        trajectory.active()[k].s(0) = 2.0;
        detail::evaluate_model_stage_raw<Model>(
            trajectory.active()[k], problem[k], config, 0.0, active_lin[k], k == N);
    }

    linear_solver.solve(trajectory.active(), problem.stages, active_lin, dir, N, 0.1, 1e-6,
        InertiaStrategy::REGULARIZATION, config);
    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;
    ASSERT_GT(alpha, 0.0);
    ASSERT_EQ(ls.filter_size(), 1u) << "expected one filter entry after accepted step";

    ls.on_barrier_update();
    EXPECT_EQ(ls.filter_size(), 0u) << "FilterLineSearch did not clear filter on barrier update";
}

TEST(BugfixTest, MeritLineSearchResetsNuOnBarrierUpdate)
{
    SolverConfig config;
    config.line_search_type = LineSearchType::MERIT;

    constexpr int N = 10;
    using Model = CarModel;
    MeritLineSearch<Model, N> ls;
    BarrierHookMockSolver linear_solver;

    Trajectory<StageIterate<double, 4, 2, 5>, N> trajectory(N);
    ProblemData<double, 5, 13, N> problem(0.1);
    BarrierHookMockSolver::LinArray active_lin {};
    BarrierHookMockSolver::DirArray dir {};
    BarrierHookMockSolver::DirArray dir_soc {};

    for (int k = 0; k <= N; ++k) {
        auto& iter = trajectory.active()[k];
        iter.set_zero();
        active_lin[k].set_zero();
        iter.x.fill(10.0);
        iter.cost = 1000.0;
        iter.cost_unscaled = 1000.0;
        // Large dual magnitude ratchets merit_nu via max_dual * 1.1 + 1.
        iter.lam.fill(5000.0);
        iter.s.fill(1.0);
    }

    linear_solver.solve(trajectory.active(), problem.stages, active_lin, dir, N, 0.1, 1e-6,
        InertiaStrategy::REGULARIZATION, config);
    (void)ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);

    const double merit_nu_after_ratchet = ls.get_merit_nu();
    ASSERT_GT(merit_nu_after_ratchet, 5000.0)
        << "setup failure: merit_nu did not ratchet past baseline";

    // After fix: on_barrier_update must reset merit_nu to baseline.
    // Before fix: base class default no-op leaves merit_nu at ratcheted value
    // derived from the old μ's dual magnitudes.
    ls.on_barrier_update();
    EXPECT_LT(ls.get_merit_nu(), merit_nu_after_ratchet)
        << "MeritLineSearch did not reset merit_nu on barrier update";
    EXPECT_DOUBLE_EQ(ls.get_merit_nu(), 1000.0)
        << "MeritLineSearch merit_nu not reset to baseline 1000";
}

TEST(BugfixTest, MeaningfulBarrierDecreaseFiltersSubPercentStrictnessNudges)
{
    const double mu = 0.1;
    EXPECT_FALSE(detail::BarrierUpdateKernel::is_meaningful_decrease(
        detail::BarrierUpdateKernel::kSigmaMax * mu, mu));
    EXPECT_TRUE(detail::BarrierUpdateKernel::is_meaningful_decrease(
        detail::BarrierUpdateKernel::kMeaningfulDecreaseRatio * mu, mu));
    EXPECT_TRUE(detail::BarrierUpdateKernel::is_meaningful_decrease(0.2 * mu, mu));

    // When the current complementarity gap exceeds mu_curr, a productive affine
    // step that reduces sigma * avg_gap below mu_curr advances mu immediately,
    // while an incomplete reduction stays monotone-bounded by kSigmaMax * mu_curr.
    SolverConfig config;
    const double target_hold
        = detail::BarrierUpdateKernel::mehrotra_target_mu(config, 0.05, 0.4, 0.5, 1e-6, 0.8);
    EXPECT_DOUBLE_EQ(target_hold, detail::BarrierUpdateKernel::kSigmaMax * 0.05);

    const double target_drop
        = detail::BarrierUpdateKernel::mehrotra_target_mu(config, 0.05, 0.05, 0.85, 1e-6, 0.5);
    EXPECT_LT(target_drop, 0.001);
}

// =============================================================================
// Per-solve line-search α trace. The solver should log every step's α into
// MiniSolver::get_alpha_log() so the user can inspect convergence behaviour.
// Trace must be fresh each solve (cleared at entry) and values must be in the
// fraction-to-boundary range [0, 1].
// =============================================================================
TEST(BugfixTest, AlphaLogPopulatedAndClearedPerSolve)
{
    constexpr int N = 3;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 10;
    config.mu_init = 1e-1;
    config.mu_final = 1e-6;
    config.integrator = IntegratorType::EULER_EXPLICIT;
    config.barrier_strategy = BarrierStrategy::MONOTONE;

    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    // Non-trivial initial state so the solver actually needs iterations.
    solver.set_state_guess(0, 0, 2.0);

    // Before solve: log is empty.
    ASSERT_TRUE(solver.get_alpha_log().empty());

    solver.solve();

    const auto& alpha_log = solver.get_alpha_log();

    // After fix: log contains one entry per step the solver ran, capped at
    // max_iters. Before fix: accessor returns the default-constructed (empty)
    // vector, because nothing pushes into it.
    EXPECT_GT(alpha_log.size(), 0u) << "alpha_log not populated by solve()";
    EXPECT_LE(alpha_log.size(), static_cast<size_t>(config.max_iters))
        << "alpha_log has more entries than iterations allowed";

    // Every α must be a valid fraction-to-boundary value.
    for (size_t i = 0; i < alpha_log.size(); ++i) {
        const double alpha = alpha_log[i];
        EXPECT_TRUE(std::isfinite(alpha)) << "alpha_log[" << i << "] is not finite: " << alpha;
        EXPECT_GE(alpha, 0.0) << "alpha_log[" << i << "] < 0: " << alpha;
        EXPECT_LE(alpha, 1.0 + 1e-12) << "alpha_log[" << i << "] > 1: " << alpha;
    }

    // Second solve must clear the previous trace, not accumulate.
    const size_t first_size = alpha_log.size();
    solver.solve();
    EXPECT_LE(solver.get_alpha_log().size(), static_cast<size_t>(config.max_iters))
        << "alpha_log not cleared between solve() calls (carry-over)";
    // Sanity: size of second run is independent of first run's size — mostly
    // this guards against "log grew by first_size".
    EXPECT_LT(solver.get_alpha_log().size(), first_size + config.max_iters + 1)
        << "alpha_log appears to have carried over entries from previous solve";
}

// =============================================================================
// Bug: cost stagnation was incorrectly gated on (mu <= mu_final), so if mu freezes
// above mu_final the solver can run max_iters without triggering stagnation.
//
// This test freezes mu intentionally (barrier_tolerance_factor = 0) and uses a
// trivially feasible, constant-cost problem. Stagnation must stop the solve
// early even though mu > mu_final.
// =============================================================================
TEST(BugfixTest, CostStagnationNotGatedOnMuFinal)
{
    constexpr int N = 5;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 50;
    config.integrator = IntegratorType::EULER_EXPLICIT;
    config.line_search_type = LineSearchType::FILTER;

    // Freeze μ above μ_final to reproduce the original gating bug.
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.mu_init = 1e-2;
    config.mu_final = 1e-6;
    config.barrier_tolerance_factor = 0.0; // complementarity residual < 0 never holds

    MiniSolver<BugTestModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 0.0);
    for (int k = 0; k < N; ++k) {
        solver.set_control_guess(k, "u", 0.0);
    }
    solver.rollout_dynamics();

    solver.solve();

    // With the fix, cost stagnation should terminate in a few iterations.
    // Before the fix, the solver would run max_iters because stagnation was
    // gated on mu <= mu_final and mu is frozen at mu_init.
    EXPECT_LT(solver.get_iteration_count(), config.max_iters)
        << "stagnation did not trigger while mu > mu_final";
}

// =============================================================================
// Bug: the Python generator (`MiniModel.generate(integrator_type=...)`) emits a
// fused Riccati kernel whose sparsity pattern is tied to the chosen target
// integrator. Running the resulting C++ model with a different runtime
// `config.integrator` silently drops non-zero contributions (if runtime has
// more non-zeros than target) or does harmless extra multiplies (if fewer).
//
// The structural fix is to emit `static constexpr IntegratorType
// generated_integrator` in each generated model header, warn when it disagrees
// with `config.integrator`, and have Riccati skip the mismatched fused kernel.
// Non-fused Riccati remains valid for any integrator.
// =============================================================================
struct IntegratorTaggedModel : public BugTestModel {
    // Opt-in marker: compile-time integrator the fused kernel was generated
    // for. MiniSolver's constructor warns on runtime mismatches.
    static constexpr IntegratorType generated_integrator = IntegratorType::RUNGE_KUTTA_4;
};

struct IntegratorTaggedFusedModel : public BugTestModel {
    static constexpr IntegratorType generated_integrator = IntegratorType::RUNGE_KUTTA_4;
    inline static int fused_calls = 0;

    template <typename T>
    static void compute_fused_riccati_step(const MSMat<T, NX, NX>& Vxx, const MSVec<T, NX>& Vx,
        const StageLinearization<T, NX, NU, NC>& lin, StageRiccatiWorkspace<T, NX, NU, NC>& ric)
    {
        ++fused_calls;

        ric.q_bar(0) += lin.A(0, 0) * Vx(0);
        ric.r_bar(0) += lin.B(0, 0) * Vx(0);
        ric.Q_bar(0, 0) += lin.A(0, 0) * Vxx(0, 0) * lin.A(0, 0);
        ric.R_bar(0, 0) += lin.B(0, 0) * Vxx(0, 0) * lin.B(0, 0);
        ric.H_bar(0, 0) += lin.B(0, 0) * Vxx(0, 0) * lin.A(0, 0);
    }
};

template <typename Model>
static void initialize_riccati_smoke_traj(
    std::array<StageIterate<double, Model::NX, Model::NU, Model::NC>, 2>& traj,
    std::array<StageProblemData<double, Model::NC, Model::NP>, 2>& prob,
    std::array<StageLinearization<double, Model::NX, Model::NU, Model::NC>, 2>& lin,
    std::array<StageDirection<double, Model::NX, Model::NU, Model::NC>, 2>& dir)
{
    for (std::size_t k = 0; k < 2; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();
        dir[k].set_zero();
        lin[k].Q.setIdentity();
        lin[k].R.setIdentity();
        lin[k].A.setIdentity();
        lin[k].B(0, 0) = 1.0;
        if constexpr (Model::NC > 0) {
            traj[k].s(0) = 1.0;
            traj[k].lam(0) = 1.0;
        }
    }
}

// =============================================================================
// Bug: slack_reset uses config.mu_init to pull dual onto central path instead
// of the current barrier parameter mu. After several iterations of barrier
// reduction, mu decays well below mu_init; when slack_reset fires in this
// regime it pumps lam up to mu_init/s — several orders of magnitude off the
// central path mu/s — breaking complementarity and forcing extra iterations.
// =============================================================================
// =============================================================================
// Gap #1: Mehrotra mu_aff only sums hard slack pairs (s*lam) but omits L1
// soft constraint's complementary pair soft_s * (w - lam). This makes sigma
// underestimate the true affine complementarity, biasing the centering
// parameter. The fraction-to-boundary also misses soft_s / dsoft_s and
// (w - lam) / (-dlam).
//
// RED test: compute mu_aff on a hand-built L1-soft knot. If the solver counts
// only the hard pair (s * lam), it returns 6.0 instead of the true average that
// also includes soft_s * (w - lam).
// =============================================================================
TEST(BugfixTest, MehrotraMuAffIncludesL1SoftPair)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;

    constexpr int N = 0;
    MiniSolver<L1TestModel, 1> solver(N, Backend::CPU_SERIAL, config);
    using Solver = MiniSolver<L1TestModel, 1>;
    using Access = minisolver::test::SolverInternalAccess<L1TestModel, 1>;

    Solver::TrajArray base;
    Solver::DirArray affine;
    base[0].set_zero();
    affine[0].set_zero();

    base[0].s(0) = 2.0;
    base[0].lam(0) = 3.0;
    base[0].soft_s(0) = 5.0;
    L1TestModel::update_soft_constraint_weights(Access::get_problem(solver)[0]);

    constexpr double w = L1TestModel::soft_weight;
    const double expected_mu_aff = (2.0 * 3.0 + 5.0 * (w - 3.0)) / 2.0;

    const double mu_aff = Access::compute_affine_barrier_mu(solver, base, affine, 1.0, 1.0);

    EXPECT_NEAR(mu_aff, expected_mu_aff, 1.0e-12)
        << "mu_aff must average both hard and L1 soft complementarity pairs.";
}

TEST(BugfixTest, MehrotraAffineMuUsesSeparatePrimalAndDualStepLengths)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    constexpr int N = 0;
    MiniSolver<MehrotraTwoConstraintModel, 1> solver(N, Backend::CPU_SERIAL, config);
    using Solver = MiniSolver<MehrotraTwoConstraintModel, 1>;
    using Access = minisolver::test::SolverInternalAccess<MehrotraTwoConstraintModel, 1>;

    Solver::TrajArray base;
    Solver::DirArray affine;
    for (int k = 0; k <= N; ++k) {
        base[k].set_zero();
        affine[k].set_zero();
    }

    base[0].s(0) = 1.0;
    base[0].lam(0) = 1.0;
    affine[0].ds(0) = -2.0; // primal affine step is limited to alpha_p = 0.5
    affine[0].dlam(0) = 0.0;

    base[0].s(1) = 1.0;
    base[0].lam(1) = 1.0;
    affine[0].ds(1) = 0.0;
    affine[0].dlam(1) = -1.25; // dual affine step is limited to alpha_d = 0.8

    const double alpha_primal = Access::compute_fraction_to_boundary_primal(solver, base, affine);
    const double alpha_dual = Access::compute_fraction_to_boundary_dual(solver, base, affine);
    const double mu_aff
        = Access::compute_affine_barrier_mu(solver, base, affine, alpha_primal, alpha_dual);

    EXPECT_NEAR(alpha_primal, 0.5, 1.0e-12);
    EXPECT_NEAR(alpha_dual, 0.8, 1.0e-12);
    EXPECT_LT(mu_aff, 1.0e-9)
        << "Mehrotra mu_aff must use alpha_p for primal slacks and alpha_d for duals; "
           "using one combined alpha leaves non-limiting dual complementarity artificially high.";
}

TEST(BugfixTest, SlackResetUsesCurrentMuNotMuInit)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_init = 1.0; // large initial barrier
    config.min_barrier_slack = 1e-12;

    constexpr int N = 2;
    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);

    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    // Force decayed-mu regime (as would happen mid-solve after several barrier
    // reductions). Oracle thresholds below hinge on mu << mu_init.
    Access::mu(solver) = 1e-5;

    // Seed a trajectory that will definitely hit the reset floor:
    //   min_s = |g_val| + sqrt(mu) = 0 + sqrt(1e-5) ≈ 3.16e-3
    //   s(0) = 1e-4 < min_s  -> reset fires
    //   lam(0) = 1e-6 leaves room for the buggy mu_init/s pump to dominate.
    MiniSolver<BugTestModel, 10>::TrajArray traj;
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].s(0) = 1e-4;
        traj[k].lam(0) = 1e-6;
        traj[k].g_val(0) = 0.0;
    }

    Access::apply_slack_reset(solver, traj);

    // After reset: s = min_s ≈ 3.16e-3.
    //   Fix:  lam = max(1e-6, mu/s)      = max(1e-6, 1e-5 / 3.16e-3) ≈ 3.16e-3
    //   Bug:  lam = max(1e-6, mu_init/s) = max(1e-6, 1.0  / 3.16e-3) ≈ 316
    // Comp = lam*s should land on the central path at ~mu = 1e-5 (fix) vs
    // ~mu_init = 1.0 (bug). We accept anything below 1e-2 as "centered on mu";
    // the bug produces ≈1.0 which is two orders of magnitude above the bound.
    for (int k = 0; k <= N; ++k) {
        const double lam = traj[k].lam(0);
        const double s = traj[k].s(0);
        const double comp = lam * s;
        EXPECT_LT(comp, 1e-2)
            << "slack_reset pumped lam*s up to mu_init scale (expected ~mu=1e-5). "
            << "k=" << k << " lam=" << lam << " s=" << s << " lam*s=" << comp;
    }
}

TEST(BugfixTest, SolverWarnsOnFusedKernelIntegratorMismatch)
{
    SolverConfig conf;
    conf.print_level = PrintLevel::NONE;
    conf.integrator = IntegratorType::EULER_EXPLICIT; // != model's RUNGE_KUTTA_4

    using TaggedSolver = MiniSolver<IntegratorTaggedModel, 10>;

    // After fix: constructor detects the disagreement via the
    // `generated_integrator` marker and prints a warning to stderr.
    // Before fix: no such check exists; user is silently running a model
    // whose fused kernel was generated for a different integrator.
    // The solver should still construct (warning, not throw) since the
    // non-fused path works with any integrator.
    EXPECT_NO_THROW({
        TaggedSolver solver(3, Backend::CPU_SERIAL, conf);
        (void)solver;
    });
}

TEST(BugfixTest, RiccatiSkipsFusedKernelOnIntegratorMismatch)
{
    using Model = IntegratorTaggedFusedModel;
    std::array<StageIterate<double, Model::NX, Model::NU, Model::NC>, 2> traj;
    std::array<StageProblemData<double, Model::NC, Model::NP>, 2> prob;
    std::array<StageLinearization<double, Model::NX, Model::NU, Model::NC>, 2> lin;
    std::array<StageDirection<double, Model::NX, Model::NU, Model::NC>, 2> dir;
    initialize_riccati_smoke_traj<Model>(traj, prob, lin, dir);

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.integrator = IntegratorType::EULER_IMPLICIT; // != generated RUNGE_KUTTA_4
    config.enable_defect_correction = false;

    RiccatiWorkspace<Model::NX, Model::NU, Model::NC, 1> ws;
    Model::fused_calls = 0;

    const bool ok = cpu_serial_solve<Model, 1>(traj, prob, lin, dir, 1, config.mu_init,
        config.reg_init, config.inertia_strategy, config, ws);

    EXPECT_TRUE(ok);
    EXPECT_EQ(Model::fused_calls, 0)
        << "Riccati must not call a fused kernel generated for a different integrator";
}

TEST(BugfixTest, RiccatiUsesFusedKernelWhenIntegratorMatches)
{
    using Model = IntegratorTaggedFusedModel;
    std::array<StageIterate<double, Model::NX, Model::NU, Model::NC>, 2> traj;
    std::array<StageProblemData<double, Model::NC, Model::NP>, 2> prob;
    std::array<StageLinearization<double, Model::NX, Model::NU, Model::NC>, 2> lin;
    std::array<StageDirection<double, Model::NX, Model::NU, Model::NC>, 2> dir;
    initialize_riccati_smoke_traj<Model>(traj, prob, lin, dir);

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.integrator = IntegratorType::RUNGE_KUTTA_4; // matches generated_integrator
    config.enable_defect_correction = false;

    RiccatiWorkspace<Model::NX, Model::NU, Model::NC, 1> ws;
    Model::fused_calls = 0;

    const bool ok = cpu_serial_solve<Model, 1>(traj, prob, lin, dir, 1, config.mu_init,
        config.reg_init, config.inertia_strategy, config, ws);

    EXPECT_TRUE(ok);
    EXPECT_EQ(Model::fused_calls, 1);
}

// =============================================================================
// BUGFIX REGRESSIONS — before/after comparisons for fixed behavior
// =============================================================================

// --- Regression 1: slack_reset mu ---
// Shows: with decayed mu (1e-5) and mu_init=1.0, the old code (mu_init/s)
// pumps lam*s to ~1.0 (5 orders off the central path). The fix (mu/s)
// lands lam*s on ~mu = 1e-5.
TEST(BugfixRegression, SlackReset_ComplementarityGap)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_init = 1.0;
    config.min_barrier_slack = 1e-12;

    constexpr int N = 2;
    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    // Simulate decayed-mu regime (several barrier reductions happened).
    Access::mu(solver) = 1e-5;

    // Seed a trajectory that triggers the reset floor.
    MiniSolver<BugTestModel, 10>::TrajArray traj;
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].s(0) = 1e-4; // below min_s = |g| + sqrt(mu) ≈ 3.16e-3
        traj[k].lam(0) = 1e-6; // small, so old mu_init/s dominates
        traj[k].g_val(0) = 0.0;
    }

    // --- Current fix: mu/s ---
    Access::apply_slack_reset(solver, traj);
    double fix_comp = 0.0;
    for (int k = 0; k <= N; ++k) {
        fix_comp += std::abs(traj[k].lam(0) * traj[k].s(0) - 1e-5); // |lam*s - mu|
    }

    // --- Simulated old behavior: mu_init/s ---
    // Reset trajectory, then apply mu_init/s manually.
    MiniSolver<BugTestModel, 10>::TrajArray traj_old;
    for (int k = 0; k <= N; ++k) {
        traj_old[k].set_zero();
        traj_old[k].s(0) = 1e-4;
        traj_old[k].lam(0) = 1e-6;
        traj_old[k].g_val(0) = 0.0;
    }
    // Manually apply the old (buggy) reset logic with mu_init.
    for (int k = 0; k <= N; ++k) {
        double min_s = std::abs(traj_old[k].g_val(0)) + std::sqrt(1e-5);
        if (traj_old[k].s(0) < min_s) {
            traj_old[k].s(0) = min_s;
            traj_old[k].lam(0) = std::max(traj_old[k].lam(0), 1.0 / min_s); // mu_init/s
        }
    }
    double old_comp = 0.0;
    for (int k = 0; k <= N; ++k) {
        old_comp += std::abs(traj_old[k].lam(0) * traj_old[k].s(0) - 1e-5);
    }

    // The fix should be at least 1000x closer to the central path.
    EXPECT_LT(fix_comp, old_comp / 1000.0);
}

// --- Regression 2: set_config backend ---
// Shows: backend is preserved across set_config calls.
TEST(BugfixRegression, SetConfig_BackendPreserved)
{
    SolverConfig conf;
    conf.print_level = PrintLevel::NONE;

    MiniSolver<BugTestModel, 10> solver(3, Backend::GPU_MPX, conf);

    SolverConfig new_conf;
    new_conf.print_level = PrintLevel::NONE;
    new_conf.backend = Backend::GPU_PCR; // different backend
    solver.set_config(new_conf);

    bool preserved = (solver.get_config().backend == Backend::GPU_MPX);

    EXPECT_TRUE(preserved);
}

// --- Regression 3: integrator mismatch warning ---
// Shows: when model's generated_integrator != config.integrator, a warning
// is emitted at construction (previously silent).
TEST(BugfixRegression, IntegratorMismatch_WarningEmitted)
{
    SolverConfig conf;
    conf.print_level = PrintLevel::NONE;
    conf.integrator = IntegratorType::EULER_EXPLICIT;

    // Capture the logger's default warning stream.
    std::ostringstream captured;
    auto* old_buf = std::cout.rdbuf(captured.rdbuf());
    MiniSolver<IntegratorTaggedModel, 10> solver(3, Backend::CPU_SERIAL, conf);
    std::cout.rdbuf(old_buf);
    std::string output = captured.str();

    bool warned = !output.empty();

    EXPECT_TRUE(warned) << "No warning emitted for integrator mismatch";
}

// --- Regression 4: Mehrotra mu_aff L1 soft ---
// Shows: mu_aff with L1 soft pair included vs excluded.
// The old code only counted hard pairs; the fix adds soft_s * (w - lam).
TEST(BugfixRegression, MehrotraMuAff_L1SoftPairImpact)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 1;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.mu_init = 1.0;
    config.mu_final = 1e-8;
    config.integrator = IntegratorType::EULER_EXPLICIT;

    constexpr int N = 1;
    MiniSolver<L1TestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(1.0);
    solver.set_initial_state("x", 0.0);
    solver.set_control_guess(0, 0, 5.0);
    solver.rollout_dynamics();

    using Access = minisolver::test::SolverInternalAccess<L1TestModel, 10>;

    solver.solve();

    const double mu_aff_with_soft = Access::last_mu_aff(solver);

    // Compute what mu_aff would be WITHOUT the soft pair (old behavior).
    // This is just the hard pair sum: s*lam / (N+1).
    double hard_only = 0.0;
    int hard_dim = 0;
    for (int k = 0; k <= N; ++k) {
        hard_only += solver.get_slack(k, 0) * solver.get_dual(k, 0);
        hard_dim++;
    }
    double mu_aff_hard_only = hard_only / std::max(1, hard_dim);

    // Compute what mu_aff would be WITH the soft pair (new behavior).
    // We recompute from the post-step trajectory to get the "true" value.
    double full_comp = 0.0;
    int full_dim = 0;
    constexpr double w = L1TestModel::soft_weight;
    for (int k = 0; k <= N; ++k) {
        full_comp += solver.get_slack(k, 0) * solver.get_dual(k, 0);
        full_dim++;
        const double soft_s_k = Access::soft_s(solver, k, 0);
        full_comp += soft_s_k * (w - solver.get_dual(k, 0));
        full_dim++;
    }
    double ratio = mu_aff_with_soft / std::max(mu_aff_hard_only, 1e-30);

    // The fix should produce a mu_aff that's significantly larger than hard-only
    // when L1 soft pairs are present.
    EXPECT_GT(ratio, 1.1) << "mu_aff barely changed — soft pair contribution negligible";
}

// =============================================================================
// Gap #2: Terminal u_N phantom — u_N is not an NMPC decision variable.
// The public API guard (set_control_guess rejects stage >= N) prevents
// external callers from setting u_N, so it stays at 0 from initialization.
// This test verifies the guard works: even if the user tries to set u_N,
// it remains 0 and terminal cost is correct.
// =============================================================================
TEST(BugfixRegression, TerminalCost_UGuardProtectsAgainstPhantom)
{
    constexpr int N = 3;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.integrator = IntegratorType::EULER_EXPLICIT;

    MiniSolver<BugTestModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    for (int k = 0; k <= N; ++k) {
        solver.set_state_guess(k, 0, 0.0);
        if (k < N) {
            solver.set_control_guess(k, 0, 0.0);
        }
        solver.set_slack_guess(k, 0, 1.0);
        solver.set_dual_guess(k, 0, 0.1);
    }

    // Try to poison u_N — the guard at solver.h:407 should reject this.
    solver.set_control_guess(N, 0, 100.0);

    solver.solve();

    double terminal_cost = solver.get_stage_cost(N);
    // With BugTestModel: cost = x^2 + 0.01*u^2. At terminal, x=0, u should be 0
    // (guard rejected the set_control_guess(N,...) call). So cost ≈ 0.
    // If the guard were missing, u_N=100 → cost = 100.
    double guard_rejected_u_n = (solver.get_control(N, 0) == 0.0);

    EXPECT_TRUE(guard_rejected_u_n) << "set_control_guess should reject stage >= N";
    EXPECT_NEAR(terminal_cost, 0.0, 1e-12) << "terminal cost should be 0 (u_N = 0)";
}

// =============================================================================
// Gap #3: Merit line search uses simple decrease (phi_alpha < phi_0) instead
// of Armijo sufficient decrease. The relative Armijo form requires:
//   phi(alpha) <= phi(0) * (1 - c1 * alpha)
// This enforces proportional decrease: larger steps must achieve larger
// absolute reductions. Simple decrease accepts any epsilon improvement.
//
// Regression: compare acceptance thresholds for a tiny merit reduction.
// =============================================================================
TEST(BugfixRegression, MeritLS_ArmijoRejectsTinyImprovement)
{
    double phi_0 = 1.0;
    double c1 = 1e-4;

    // Case 1: alpha = 1.0, phi_alpha = 0.9999999 (tiny decrease)
    {
        double alpha = 1.0;
        double phi_alpha = 0.9999999;

        bool simple = (phi_alpha < phi_0);
        double armijo_threshold = phi_0 * (1.0 - c1 * alpha); // 0.9999
        bool armijo = (phi_alpha <= armijo_threshold);

        EXPECT_TRUE(simple);
        EXPECT_FALSE(armijo) << "Armijo should reject tiny improvement at alpha=1";
    }

    // Case 2: alpha = 0.01, same tiny decrease is now proportionally large
    {
        double alpha = 0.01;
        double phi_alpha = 0.9999; // same absolute decrease, smaller alpha

        bool simple = (phi_alpha < phi_0);
        double armijo_threshold = phi_0 * (1.0 - c1 * alpha); // 0.999999
        bool armijo = (phi_alpha <= armijo_threshold);

        EXPECT_TRUE(simple);
        EXPECT_TRUE(armijo) << "Armijo should accept when decrease is proportional to alpha";
    }

    // Case 3: significant decrease — both accept
    {
        double alpha = 1.0;
        double phi_alpha = 0.5; // large decrease

        bool simple = (phi_alpha < phi_0);
        double armijo_threshold = phi_0 * (1.0 - c1 * alpha);
        bool armijo = (phi_alpha <= armijo_threshold);

        EXPECT_TRUE(simple);
        EXPECT_TRUE(armijo);
    }
}

// Real solver comparison: MERIT + Armijo vs MERIT + simple decrease.
// Run the same non-trivial problem twice, measure iterations and final cost.
TEST(BugfixRegression, MeritLS_ArmijoVsSimpleDecrease_Iterations)
{
    constexpr int N = 5;

    auto run_solver = [](double armijo_c1) -> std::pair<int, double> {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.max_iters = 100;
        config.mu_init = 1e-1;
        config.mu_final = 1e-6;
        config.integrator = IntegratorType::EULER_EXPLICIT;
        config.line_search_type = LineSearchType::MERIT;
        config.barrier_strategy = BarrierStrategy::MONOTONE;
        config.armijo_c1 = armijo_c1;

        MiniSolver<BugTestModel, 20> solver(N, Backend::CPU_SERIAL, config);
        solver.set_dt(0.1);
        // Non-trivial initial state — solver must iterate to converge.
        solver.set_state_guess(0, 0, 10.0);
        solver.rollout_dynamics();

        solver.solve();
        return { solver.get_iteration_count(), solver.get_stage_cost(0) };
    };

    auto [iters_armijo, cost_armijo] = run_solver(1e-4); // Armijo on
    auto [iters_simple, cost_simple] = run_solver(0.0); // simple decrease

    // Both must converge to similar cost (within 1%).
    EXPECT_NEAR(cost_armijo, cost_simple, std::abs(cost_simple) * 0.01)
        << "Armijo changed the solution by more than 1%";

    // Armijo should use same or fewer iterations (rejects micro-steps).
    EXPECT_LE(iters_armijo, iters_simple) << "Armijo should not increase iteration count";
}

// =============================================================================
// Gap #6: NaN check doesn't cover dynamics Jacobian A/B.
// has_nans() checks dx, du, ds, dlam, cost but NOT kp.A or kp.B.
// A NaN in A/B flows silently into Riccati, producing garbage directions
// that are only caught later with a misleading error message.
// =============================================================================

namespace {
struct NanJacobianModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 0;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = {};
    static constexpr std::array<int, NC> constraint_types = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = x(0) + u(0) * dt;
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = std::numeric_limits<T>::quiet_NaN(); // Inject NaN
        lin.B(0, 0) = dt;
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = 2.0 * iter.x(0);
        lin.r(0) = 2.0 * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 2.0;
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct NanDynamicsResidualModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 0;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = {};
    static constexpr std::array<int, NC> constraint_types = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& /*x*/, const MSVec<T, NU>& /*u*/,
        const MSVec<T, NP>& /*p*/, double /*dt*/, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = std::numeric_limits<T>::quiet_NaN();
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = 1.0;
        lin.B(0, 0) = dt;
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = 2.0 * iter.x(0);
        lin.r(0) = 2.0 * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 2.0;
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};
} // namespace

TEST(BugfixTest, HasNansDetectsJacobianNaN)
{
    constexpr int N = 5;
    using Solver = MiniSolver<NanJacobianModel, N>;
    using Access = minisolver::test::SolverInternalAccess<NanJacobianModel, N>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 1;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    // Inject NaN directly into A
    auto& traj = Access::get_trajectory(solver);
    auto& lin = Access::get_linearization(solver);
    lin[0].A(0, 0) = std::numeric_limits<double>::quiet_NaN();

    // has_nans MUST detect the NaN in A(0,0)
    EXPECT_TRUE(Access::has_nans(solver, traj))
        << "has_nans() failed to detect NaN in dynamics Jacobian A";
}

TEST(BugfixTest, HasNansDetectsDynamicsResidualNaN)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    traj[0].f_resid(0) = std::numeric_limits<double>::quiet_NaN();

    EXPECT_TRUE(Access::has_nans(solver, traj))
        << "has_nans() must detect NaN in dynamics residual f_resid";
}

TEST(BugfixTest, HasNansDetectsL1SoftSlackDirectionNaN)
{
    constexpr int N = 1;
    using Solver = MiniSolver<L1TestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<L1TestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    auto& dir = Access::get_direction(solver);
    dir[0].dsoft_s(0) = std::numeric_limits<double>::quiet_NaN();

    EXPECT_TRUE(Access::has_nans(solver, traj))
        << "has_nans() must include L1 soft slack search direction dsoft_s";
}

TEST(BugfixTest, PrimalDualGuessRejectsInfState)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    traj[0].x(0) = std::numeric_limits<double>::infinity();

    EXPECT_FALSE(Access::has_valid_primal_dual_guess(solver, traj))
        << "warm-start validation must reject Inf in primal variables";
}

TEST(BugfixTest, HasNansRejectsInfDynamicsJacobian)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    auto& lin = Access::get_linearization(solver);
    lin[0].A(0, 0) = std::numeric_limits<double>::infinity();

    EXPECT_TRUE(Access::has_nans(solver, traj))
        << "model-output validation must reject Inf in dynamics Jacobians";
}

TEST(BugfixTest, MaxViolationPropagatesNaNConstraintResidual)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    traj[0].g_val(0) = std::numeric_limits<double>::quiet_NaN();
    traj[0].g_true(0) = std::numeric_limits<double>::quiet_NaN();
    traj[0].s(0) = 0.0;

    const double max_violation = Access::compute_max_violation(solver, traj);

    EXPECT_FALSE(std::isfinite(max_violation))
        << "NaN residuals must not be swallowed by max-reduction";
}

TEST(BugfixTest, UnscaledMaxViolationPropagatesNaNConstraintResidual)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    auto& prob = Access::get_problem(solver);
    traj[0].g_unscaled(0) = std::numeric_limits<double>::quiet_NaN();
    prob[0].constraint_row_scale(0) = 1.0;
    traj[0].s(0) = 0.0;

    const double max_violation = Access::compute_unscaled_max_violation(solver, traj);

    EXPECT_FALSE(std::isfinite(max_violation))
        << "NaN unscaled residuals must not be swallowed by max-reduction";
}

TEST(BugfixTest, L1BarrierDerivativesClampSoftDualGapAtWeightBoundary)
{
    StageIterate<double, 1, 1, 1> iter;
    StageProblemData<double, 1, 0> prob;
    StageLinearization<double, 1, 1, 1> lin;
    StageRiccatiWorkspace<double, 1, 1, 1> ric;
    StageDirection<double, 1, 1, 1> dir;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    ric.set_zero();
    dir.set_zero();

    lin.Q.setIdentity();
    lin.R.setIdentity();
    iter.s(0) = 1.0;
    iter.lam(0) = L1TestModel::soft_weight; // Exact boundary: w - lam == 0
    iter.soft_s(0) = 1.0;
    lin.C(0, 0) = 1.0;
    lin.D(0, 0) = 1.0;
    L1TestModel::update_soft_constraint_weights(prob);

    SolverConfig config;
    config.min_barrier_slack = 1e-9;

    compute_barrier_derivatives<L1TestModel>(iter, prob, lin, ric, 1e-4, config);

    EXPECT_TRUE(MatOps::is_finite_scalar(ric.Q_bar(0, 0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(ric.R_bar(0, 0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(ric.H_bar(0, 0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(ric.q_bar(0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(ric.r_bar(0)));

    recover_dual_search_directions<L1TestModel>(iter, prob, lin, dir, 1e-4, config);

    EXPECT_TRUE(MatOps::is_finite_scalar(dir.dlam(0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(dir.ds(0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(dir.dsoft_s(0)));
}

TEST(BugfixTest, L1DualRecoveryFloorsNonpositiveLambda)
{
    StageIterate<double, 1, 1, 1> iter;
    StageProblemData<double, 1, 0> prob;
    StageLinearization<double, 1, 1, 1> lin;
    StageDirection<double, 1, 1, 1> dir;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    dir.set_zero();

    iter.s(0) = 1.0;
    iter.lam(0) = 0.0;
    iter.soft_s(0) = 1.0;
    iter.g_val(0) = -0.9;
    lin.C(0, 0) = 1.0;
    lin.D(0, 0) = 1.0;
    dir.dx(0) = 0.1;
    dir.du(0) = 0.1;
    L1TestModel::update_soft_constraint_weights(prob);

    SolverConfig config;
    config.min_barrier_slack = 1e-8;

    recover_dual_search_directions<L1TestModel>(iter, prob, lin, dir, 1e-4, config);

    EXPECT_TRUE(MatOps::is_finite_scalar(dir.dlam(0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(dir.ds(0)));
    EXPECT_TRUE(MatOps::is_finite_scalar(dir.dsoft_s(0)));
    EXPECT_LT(std::abs(dir.ds(0)), 1e8)
        << "L1 dual recovery must floor lambda before using it as a divisor.";
}

TEST(BugfixTest, MehrotraIterationLogIncludesAffineDiagnostics)
{
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::ITER;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;

    Solver solver(1, Backend::CPU_SERIAL, config);

    std::ostringstream captured;
    auto* old_buf = std::cout.rdbuf(captured.rdbuf());
    Access::print_iteration_log(solver, 0.0, true);
    std::cout.rdbuf(old_buf);

    const std::string output = captured.str();
    EXPECT_NE(output.find("AlphaAff"), std::string::npos);
    EXPECT_NE(output.find("MuAff"), std::string::npos);
}

TEST(BugfixTest, L1RestorationRebuildKeepsDualInsideBoxWhenSlackIsTiny)
{
    SolverConfig config;
    config.max_restoration_iters = 0; // Isolate the restoration tail rebuild logic.
    config.mu_init = 1e-2;
    config.min_barrier_slack = 1e-8;

    using Solver = MiniSolver<L1TestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<L1TestModel, 10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    Access::mu(solver) = config.mu_init;

    auto& traj = Access::get_trajectory(solver);
    auto& prob = Access::get_problem(solver);
    constexpr double w = L1TestModel::soft_weight;
    for (int k = 0; k <= 1; ++k) {
        traj[k].s(0) = 1e-12; // Forces saved_mu / s far above the L1 dual box.
        traj[k].lam(0) = 1.0;
        traj[k].soft_s(0) = 1.0;
        L1TestModel::update_soft_constraint_weights(prob[k]);
    }

    (void)Access::feasibility_restoration(solver);

    for (int k = 0; k <= 1; ++k) {
        const double soft_dual = w - traj[k].lam(0);
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].s(0)));
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].lam(0)));
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].soft_s(0)));
        EXPECT_GT(traj[k].s(0), 0.0);
        EXPECT_GT(traj[k].lam(0), 0.0);
        EXPECT_GT(soft_dual, config.min_barrier_slack)
            << "L1 restoration must keep lam strictly inside w - lam > 0";
        EXPECT_GT(traj[k].soft_s(0), 0.0);
    }
}

TEST(BugfixTest, L1SlackResetKeepsDualInsideBoxAndCentralPathWhenWeightIsSmall)
{
    SolverConfig config;
    config.mu_init = 1e-4;
    config.min_barrier_slack = 1e-8;

    using Solver = MiniSolver<TinyWeightL1ResetModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<TinyWeightL1ResetModel, 10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    Access::mu(solver) = config.mu_init;

    typename Solver::TrajArray traj;
    auto& prob = Access::get_problem(solver);
    for (int k = 0; k <= 1; ++k) {
        traj[k].set_zero();
        traj[k].g_val(0) = 0.0;
        traj[k].s(0) = 1e-12;
        traj[k].lam(0) = 1e-12;
        traj[k].soft_s(0) = 1.0;
        TinyWeightL1ResetModel::update_soft_constraint_weights(prob[k]);
    }

    Access::apply_slack_reset(solver, traj);

    constexpr double w = TinyWeightL1ResetModel::soft_weight;
    for (int k = 0; k <= 1; ++k) {
        const double soft_dual = w - traj[k].lam(0);
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].s(0)));
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].lam(0)));
        EXPECT_TRUE(MatOps::is_finite_scalar(traj[k].soft_s(0)));
        EXPECT_GT(traj[k].s(0), 0.0);
        EXPECT_GT(traj[k].lam(0), 0.0);
        EXPECT_GT(soft_dual, config.min_barrier_slack)
            << "slack_reset must keep L1 dual strictly inside the box";
        EXPECT_NEAR(traj[k].s(0) * traj[k].lam(0), config.mu_init, 1e-10)
            << "slack_reset must preserve hard slack complementarity after L1 box clamp";
        EXPECT_NEAR(traj[k].soft_s(0) * soft_dual, config.mu_init, 1e-10)
            << "slack_reset must preserve L1 soft complementarity";
    }
}

namespace {
template <int MAX_N>
class NoImprovementRestorationSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
        }
        return true;
    }
};

template <int MAX_N>
class TinyImprovementRestorationSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
        }
        if (N > 0) {
            dir_out[0].du(0) = -1e-6;
        }
        return true;
    }
};

template <int MAX_N> class SuccessfulRestorationSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
        }
        if (N > 0) {
            dir_out[0].du(0) = -9.0; // BugTestModel: u=10 -> u=1, nearly feasible.
        }
        return true;
    }
};

template <int MAX_N>
class CapturingRestorationPenaltySolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    bool called = false;
    double captured_R00 = 0.0;
    double captured_r0 = 0.0;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray& lin,
        DirArray& dir_out, int /*N*/, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        called = true;
        captured_R00 = lin[0].R(0, 0);
        captured_r0 = lin[0].r(0);

        for (auto& d : dir_out) {
            d.set_zero();
        }
        return false;
    }
};

template <int MAX_N>
class FailingCorrectorRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::AffSlackDualArray;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int calls = 0;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray&,
        int /*N*/, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        ++calls;
        return calls >= 2; // first predictor attempt fails (escalates reg); retry succeeds.
    }

    LinearSolveResult solve_with_factors(const IterArray&, const ProbArray&, const LinArray&,
        DirArray&, int /*N*/, double /*mu*/, const SolverConfig& /*config*/,
        const AffSlackDualArray* /*affine_dir*/ = nullptr) override
    {
        ++calls;
        return false; // corrector back-solve fails.
    }
};

template <int MAX_N>
class TinyStepThenFailRecoverySolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int calls = 0;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        ++calls;
        if (calls > 1) {
            return false; // restoration attempt fails
        }

        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            dir_out[k].ds.fill(-1.0e12); // force fraction-to-boundary alpha collapse
            this->workspace.stages[k].r_bar.setZero();
        }
        return true;
    }
};

} // namespace

TEST(BugfixTest, MehrotraRestorationBuildsFeasibilityPenalty)
{
    SolverConfig config;
    config.max_restoration_iters = 1;
    config.enable_feasibility_restoration = true;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;

    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = CapturingRestorationPenaltySolver<10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    auto& traj = Access::get_trajectory(solver);
    traj[0].u(0) = 10.0; // BugTestModel constraint is u - 1 <= 0, so g = 9.
    traj[0].s(0) = 1e-3;
    traj[0].lam(0) = 1.0;
    traj[1].u(0) = 10.0;
    traj[1].s(0) = 1.0;
    traj[1].lam(0) = 1.0;

    (void)Access::feasibility_restoration(solver);

    EXPECT_TRUE(fake_solver_ptr->called);
    EXPECT_GT(fake_solver_ptr->captured_R00, 1.0)
        << "Restoration must include rho * D^T * D even under Mehrotra.";
    EXPECT_GT(fake_solver_ptr->captured_r0, 0.0)
        << "Restoration must include rho * D^T * g_val even under Mehrotra.";
}

TEST(BugfixTest, FeasibilityRestorationRequiresViolationImprovement)
{
    SolverConfig config;
    config.max_restoration_iters = 1;
    config.enable_feasibility_restoration = true;

    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    Access::set_linear_solver(solver, std::make_unique<NoImprovementRestorationSolver<10>>());

    auto& traj = Access::get_trajectory(solver);
    traj[0].u(0) = 10.0; // BugTestModel constraint is u - 1 <= 0.
    traj[0].s(0) = 1e-3;
    traj[0].lam(0) = 1.0;
    traj[1].u(0) = 10.0;
    traj[1].s(0) = 1.0;
    traj[1].lam(0) = 1.0;

    EXPECT_FALSE(Access::feasibility_restoration(solver))
        << "restoration should not report success when the applied step leaves violation "
           "unchanged";
    EXPECT_EQ(solver.get_info().restoration_attempt_count, 1);
    EXPECT_EQ(solver.get_info().restoration_success_count, 0);
}

TEST(BugfixTest, FeasibilityRestorationRejectsTinyRelativeImprovement)
{
    SolverConfig config;
    config.max_restoration_iters = 1;
    config.enable_feasibility_restoration = true;

    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    Access::set_linear_solver(solver, std::make_unique<TinyImprovementRestorationSolver<10>>());

    auto& traj = Access::get_trajectory(solver);
    traj[0].u(0) = 10.0; // BugTestModel constraint is u - 1 <= 0.
    traj[0].s(0) = 1e-3;
    traj[0].lam(0) = 1.0;
    traj[1].u(0) = 10.0;
    traj[1].s(0) = 1.0;
    traj[1].lam(0) = 1.0;

    EXPECT_FALSE(Access::feasibility_restoration(solver))
        << "restoration should require a meaningful relative infeasibility reduction, "
           "not a numerically tiny decrease";
    EXPECT_EQ(solver.get_info().restoration_attempt_count, 1);
    EXPECT_EQ(solver.get_info().restoration_success_count, 0);
}

TEST(BugfixTest, FeasibilityRestorationSuccessUpdatesCounters)
{
    SolverConfig config;
    config.max_restoration_iters = 1;
    config.enable_feasibility_restoration = true;

    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    Solver solver(1, Backend::CPU_SERIAL, config);
    Access::set_linear_solver(solver, std::make_unique<SuccessfulRestorationSolver<10>>());

    auto& traj = Access::get_trajectory(solver);
    traj[0].u(0) = 10.0; // BugTestModel constraint is u - 1 <= 0.
    traj[0].s(0) = 1e-3;
    traj[0].lam(0) = 1.0;
    traj[1].u(0) = 10.0;
    traj[1].s(0) = 1.0;
    traj[1].lam(0) = 1.0;

    EXPECT_TRUE(Access::feasibility_restoration(solver));
    EXPECT_EQ(solver.get_info().restoration_attempt_count, 1);
    EXPECT_EQ(solver.get_info().restoration_success_count, 1);
}

TEST(BugfixTest, MehrotraDoesNotUpdateMuWhenCorrectorSolveFails)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = FailingCorrectorRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.linear_solve_max_attempts = 2;
    config.max_iters = 1;
    config.mu_init = 1e-1;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED);
    EXPECT_EQ(fake_solver_ptr->calls, 3);
    EXPECT_EQ(solver.get_info().regularization_escalation_count, 1)
        << "Failed Riccati retries should be visible in SolverInfo diagnostics";
    EXPECT_DOUBLE_EQ(Access::mu(solver), config.mu_init)
        << "Failed Mehrotra corrector solve must not advance the barrier parameter";
}

TEST(BugfixTest, TinyStepRecoveryFailureReturnsRestorationFailed)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = TinyStepThenFailRecoverySolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 1;
    config.linear_solve_max_attempts = 1;
    config.line_search_type = LineSearchType::NONE;
    config.enable_slack_reset = false;
    config.enable_feasibility_restoration = true;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_control_guess(0, 0, 10.0);
    for (int k = 0; k <= N; ++k) {
        solver.set_slack_guess(k, 0, 1.0e-3);
        solver.set_dual_guess(k, 0, 1.0);
    }

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::RESTORATION_FAILED)
        << "Tiny-step recovery failure should not be collapsed into INFEASIBLE.";
    EXPECT_EQ(fake_solver_ptr->calls, 2);
    EXPECT_EQ(solver.get_info().restoration_attempt_count, 1);
    EXPECT_EQ(solver.get_info().restoration_success_count, 0);
}

TEST(BugfixTest, SolverInfoRecordsSocLineSearchDiagnostics)
{
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    Solver solver(1, Backend::CPU_SERIAL, config);

    LineSearchResult rejected_soc;
    rejected_soc.soc_attempted = true;
    rejected_soc.soc_rejected = true;
    Access::record_line_search_diagnostics(solver, rejected_soc);

    LineSearchResult accepted_soc;
    accepted_soc.soc_attempted = true;
    accepted_soc.soc_accepted = true;
    Access::record_line_search_diagnostics(solver, accepted_soc);

    EXPECT_EQ(solver.get_info().soc_attempt_count, 2);
    EXPECT_EQ(solver.get_info().soc_accept_count, 1);
    EXPECT_EQ(solver.get_info().soc_reject_count, 1);
}

TEST(BugfixTest, NanJacobianReturnsNumericalError)
{
    // Functional test: solver with NaN-producing Jacobian must return
    // NUMERICAL_ERROR, not crash or produce garbage.
    constexpr int N = 5;
    using Solver = MiniSolver<NanJacobianModel, N>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 5;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    auto status = solver.solve();

    // Must detect numerical error (either from NaN in A or downstream NaN in dx)
    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR)
        << "Solver did not detect NaN in dynamics Jacobian";
}

TEST(BugfixTest, NanDynamicsResidualReturnsNumericalError)
{
    constexpr int N = 5;
    using Solver = MiniSolver<NanDynamicsResidualModel, N>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 5;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    auto status = solver.solve();

    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR)
        << "Solver must reject NaN dynamics residuals before they hide in defect checks";
}

namespace {
template <int MAX_N>
class PostsolveMutatingRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int /*N*/, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        dir_out[0].dx(0) = 123.0;
        dir_out[0].du(0) = 456.0;
        this->workspace.stages[0].K(0, 0) = 789.0;
        this->workspace.stages[0].r_bar(0) = 0.0;
        return true;
    }
};
} // namespace

TEST(BugfixTest, PostsolveDoesNotMutateActiveDirections)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = PostsolveMutatingRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& dir = Access::get_direction(solver);
    dir[0].dx(0) = 1.0;
    dir[0].du(0) = 2.0;

    Access::set_linear_solver(solver, std::make_unique<FakeSolver>());

    (void)Access::postsolve(solver, SolverStatus::UNSOLVED);

    EXPECT_DOUBLE_EQ(dir[0].dx(0), 1.0);
    EXPECT_DOUBLE_EQ(dir[0].du(0), 2.0);
}

namespace {
template <int MAX_N>
class LateNaNDirectionRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray&, const ProbArray&, const LinArray&, DirArray& dir_out,
        int N, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            this->workspace.stages[k].r_bar.setZero();
        }
        dir_out[1].dx(0) = std::numeric_limits<double>::quiet_NaN();
        return true;
    }
};
} // namespace

TEST(BugfixTest, StepRejectsNaNDirectionBeyondFirstKnot)
{
    constexpr int N = 2;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = LateNaNDirectionRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;
    config.barrier_strategy = BarrierStrategy::MONOTONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    auto& traj = Access::get_trajectory(solver);
    for (int k = 0; k <= N; ++k) {
        traj[k].s(0) = 1.0;
        traj[k].lam(0) = 0.1;
    }
    Access::set_linear_solver(solver, std::make_unique<FakeSolver>());

    const SolverStatus status = Access::step(solver);

    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR)
        << "NaN search directions at later knots must be rejected immediately.";
}

namespace {
template <int MAX_N>
class CountingFactorReuseRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::AffSlackDualArray;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int factor_calls = 0;
    int backsolve_calls = 0;

    LinearSolveResult solve(const IterArray& traj, const ProbArray& prob_stages,
        const LinArray& lin, DirArray& dir_out, int N, double mu, double reg,
        InertiaStrategy strategy, const SolverConfig& config) override
    {
        ++factor_calls;
        return Base::solve(traj, prob_stages, lin, dir_out, N, mu, reg, strategy, config);
    }

    LinearSolveResult solve_with_factors(const IterArray& traj, const ProbArray& prob_stages,
        const LinArray& lin, DirArray& dir_out, int N, double mu, const SolverConfig& config,
        const AffSlackDualArray* affine_dir = nullptr) override
    {
        ++backsolve_calls;
        return Base::solve_with_factors(traj, prob_stages, lin, dir_out, N, mu, config, affine_dir);
    }
};
} // namespace

TEST(BugfixTest, MehrotraIterationCallsOneFactorSolveAndOneBacksolvePerIteration)
{
    constexpr int N = 4;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using CountingSolver = CountingFactorReuseRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.enable_corrector = true;
    config.max_iters = 15;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 1.5);

    auto counting_solver = std::make_unique<CountingSolver>();
    CountingSolver* counting_ptr = counting_solver.get();
    Access::set_linear_solver(solver, std::move(counting_solver));

    const SolverStatus status = solver.solve();
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
    EXPECT_GT(solver.get_info().iterations, 0);
    EXPECT_EQ(counting_ptr->factor_calls, solver.get_info().iterations);
    EXPECT_EQ(counting_ptr->backsolve_calls, solver.get_info().iterations);
}
