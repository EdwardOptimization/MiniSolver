#include "bugfix_common.h"
#include "minisolver/algorithms/barrier_update.h"

namespace {
struct InfConstraintPostsolveModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& /*u*/,
        const MSVec<T, NP>& /*p*/, double /*dt*/, IntegratorType /*type*/)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = std::numeric_limits<T>::infinity();
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double /*dt*/,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1.0);
        lin.B(0, 0) = T(0.0);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(0.0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(1.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(0.0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(0.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
    }
};

template <bool NonFiniteControlGradient> struct StationarityCertificateModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1 = { false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& /*u*/,
        const MSVec<T, NP>& /*p*/, double /*dt*/, IntegratorType /*type*/)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(-0.1) * iter.u(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.u(0) - T(1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0.0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = T(-1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double /*dt*/,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1.0);
        lin.B(0, 0) = T(0.0);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = T(0.0);
        lin.r(0) = NonFiniteControlGradient ? std::numeric_limits<T>::quiet_NaN() : T(-0.1);
        lin.Q(0, 0) = T(1.0);
        lin.R(0, 0) = T(1.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(1.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(0.0);
        lin.r(0) = T(0.0);
        lin.Q(0, 0) = T(1.0);
        lin.R(0, 0) = T(0.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
    }
};
}

TEST(BarrierResidualContractTest, StepResidualSummaryRecordsBarrierMuSnapshot)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].s(0) = 0.25;
        traj[k].lam(0) = 0.5;
    }

    Access::mu(solver) = 1e-2;
    const StepResidualSummary residuals = Access::evaluate_step_model(solver, traj);

    EXPECT_DOUBLE_EQ(residuals.barrier_mu, 1e-2);
    EXPECT_NEAR(residuals.max_barrier_complementarity_residual, std::abs(0.25 * 0.5 - 1e-2), 1e-14);
    EXPECT_NEAR(residuals.max_complementarity_gap, 0.25 * 0.5, 1e-14);
}

TEST(BarrierResidualContractTest, ConvergenceUsesTrueComplementarityGapSnapshot)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_final = 1e-6;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-8;

    Solver solver(N, Backend::CPU_SERIAL, config);

    StepResidualSummary residuals;
    residuals.barrier_mu = 1e-2;
    residuals.max_primal_inf = 0.0;
    residuals.max_barrier_complementarity_residual = 0.0;
    residuals.max_complementarity_gap = 5e-6;

    // Simulate a later barrier update. Termination must use the residual snapshot's
    // true complementarity gap, not infer quality from the current internal barrier target.
    Access::mu(solver) = config.mu_final;

    EXPECT_FALSE(Access::check_convergence(solver, residuals, 0.0))
        << "termination must interpret residuals with their true complementarity gap";
}

TEST(BarrierResidualContractTest, ConvergenceUsesKktComplementarityNotBarrierTarget)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_final = 1e-8;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-6;

    Solver solver(N, Backend::CPU_SERIAL, config);

    StepResidualSummary residuals;
    residuals.barrier_mu = 1e-3;
    residuals.max_primal_inf = 0.0;
    residuals.max_barrier_complementarity_residual = 1e-3;
    residuals.max_complementarity_gap = 0.0;

    EXPECT_TRUE(Access::check_convergence(solver, residuals, 0.0))
        << "termination should certify KKT quality from true complementarity, not require "
           "the internal barrier target to have reached mu_final";
}

TEST(BarrierResidualContractTest, ConvergenceRejectsLargeTrueComplementarityAtMuFinal)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.mu_final = 1e-8;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-6;

    Solver solver(N, Backend::CPU_SERIAL, config);

    StepResidualSummary residuals;
    residuals.barrier_mu = config.mu_final;
    residuals.max_primal_inf = 0.0;
    residuals.max_barrier_complementarity_residual = 0.0;
    residuals.max_complementarity_gap = 1e-3;

    EXPECT_FALSE(Access::check_convergence(solver, residuals, 0.0))
        << "small barrier centrality residual is not enough when true complementarity is large";
}

TEST(BarrierResidualContractTest, MonotoneBarrierDecreaseWaitsForCentralityReadiness)
{
    SolverConfig config;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.mu_final = 1e-6;
    config.mu_linear_decrease_factor = 0.2;
    config.barrier_tolerance_factor = 0.5;

    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(config, 1e-2, 6e-3, 0.0, config.mu_final), 1e-2)
        << "Monotone barrier update should hold mu until centrality residual is ready.";
    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(config, 1e-2, 4e-3, 0.0, config.mu_final), 2e-3);
}

TEST(BarrierResidualContractTest, AdaptiveBarrierTargetsSafeAverageGapWithoutIncreasing)
{
    SolverConfig config;
    config.barrier_strategy = BarrierStrategy::ADAPTIVE;
    config.mu_final = 1e-6;
    config.mu_safety_margin = 0.25;

    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(config, 1e-2, 0.0, 8e-3, config.mu_final), 2e-3)
        << "Adaptive update should target safety-scaled average complementarity.";
    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(config, 1e-2, 0.0, 8e-2, config.mu_final), 1e-2)
        << "Adaptive update should not increase the current barrier parameter.";
}

TEST(BarrierResidualContractTest, BarrierUpdateDoesNotDecreaseBelowMuFinal)
{
    SolverConfig monotone;
    monotone.barrier_strategy = BarrierStrategy::MONOTONE;
    monotone.mu_final = 1e-6;
    monotone.mu_linear_decrease_factor = 0.1;
    monotone.barrier_tolerance_factor = 1.0;

    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(monotone, 2e-6, 0.0, 0.0, monotone.mu_final),
        monotone.mu_final);

    SolverConfig adaptive;
    adaptive.barrier_strategy = BarrierStrategy::ADAPTIVE;
    adaptive.mu_final = 1e-6;
    adaptive.mu_safety_margin = 0.1;

    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::update_mu(adaptive, 2e-6, 0.0, 1e-8, adaptive.mu_final),
        adaptive.mu_final);
}

TEST(BarrierResidualContractTest, BarrierUpdateUsesCallerProvidedInternalFloor)
{
    SolverConfig config;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.mu_final = 1e-6;
    config.mu_linear_decrease_factor = 0.1;
    config.barrier_tolerance_factor = 1.0;
    constexpr double internal_floor = 1e-8;

    EXPECT_DOUBLE_EQ(detail::BarrierUpdateKernel::update_mu(config, 2e-8, 0.0, 0.0, internal_floor),
        internal_floor);
    EXPECT_DOUBLE_EQ(
        detail::BarrierUpdateKernel::mehrotra_target_mu(config, 2e-8, 0.0, 1.0, internal_floor),
        internal_floor);
}

TEST(BarrierResidualContractTest, PostsolveResidualsRecordBarrierMuSnapshot)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto& traj = Access::get_trajectory(solver);
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].s(0) = 0.25;
        traj[k].lam(0) = 0.5;
    }

    Access::mu(solver) = 2e-2;
    const PostsolveResiduals residuals = Access::refresh_postsolve_residuals(solver, traj);

    EXPECT_DOUBLE_EQ(residuals.barrier_mu, 2e-2);
    EXPECT_NEAR(residuals.max_barrier_complementarity_residual, std::abs(0.25 * 0.5 - 2e-2), 1e-14);
    EXPECT_NEAR(residuals.max_complementarity_gap, 0.25 * 0.5, 1e-14);
}

TEST(BarrierResidualContractTest, PostsolveRejectsInfConstraintResidual)
{
    constexpr int N = 1;
    using Solver = MiniSolver<InfConstraintPostsolveModel, 4>;
    using Access = minisolver::test::SolverInternalAccess<InfConstraintPostsolveModel, 4>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    for (int k = 0; k <= N; ++k) {
        solver.set_state_guess(k, 0, 0.0);
        solver.set_slack_guess(k, 0, 1.0);
        solver.set_dual_guess(k, 0, 0.1);
    }
    solver.set_control_guess(0, 0, 0.0);

    const SolverStatus status = Access::postsolve(solver, SolverStatus::MAX_ITER);

    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR)
        << "postsolve must reject Inf model residuals instead of classifying them";
}

TEST(BarrierResidualContractTest, PostsolveProvesStrictOptimalWhenFreshKktResidualsPass)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.tol_con = 1e-6;
    config.tol_dual = 1e-6;
    config.tol_mu = 1e-6;

    constexpr double s = 1.0;
    constexpr double lam = 1.0e-8;
    constexpr double u = 0.0;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_state_guess(0, 0, 0.0);
    solver.set_state_guess(1, 0, 0.0);
    solver.set_control_guess(0, 0, u);
    for (int k = 0; k <= N; ++k) {
        solver.set_slack_guess(k, 0, s);
        solver.set_dual_guess(k, 0, lam);
    }

    const SolverStatus status = Access::postsolve(solver, SolverStatus::OPTIMAL);

    EXPECT_EQ(status, SolverStatus::OPTIMAL);
    EXPECT_EQ(solver.get_info().status, SolverStatus::OPTIMAL);
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::OPTIMAL);
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::CONVERGED);
    EXPECT_LE(solver.get_info().primal_inf, config.tol_con);
    EXPECT_LE(solver.get_info().dual_inf, config.tol_dual);
    EXPECT_LE(solver.get_info().complementarity_inf, config.tol_mu);
}

TEST(BarrierResidualContractTest, PostsolveRechecksDualResidualAfterLoopOptimal)
{
    constexpr int N = 1;
    using Model = StationarityCertificateModel<false>;
    using Solver = MiniSolver<Model, 4>;
    using Access = minisolver::test::SolverInternalAccess<Model, 4>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-5;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    for (int k = 0; k <= N; ++k) {
        solver.set_state_guess(k, 0, 0.0);
        solver.set_slack_guess(k, 0, 1.0);
        solver.set_dual_guess(k, 0, 1e-6);
    }
    solver.set_control_guess(0, 0, 0.0);
    Access::mu(solver) = 0.1;

    const SolverStatus status = Access::postsolve(solver, SolverStatus::OPTIMAL);
    const double expected_stationarity = std::abs(-0.1 + 1e-6);
    EXPECT_EQ(status, SolverStatus::FEASIBLE)
        << "postsolve must not trust an in-loop OPTIMAL verdict with stale dual residuals";
    EXPECT_EQ(solver.get_info().status, SolverStatus::FEASIBLE);
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::OPTIMAL);
    EXPECT_NEAR(solver.get_info().dual_inf, expected_stationarity, 1e-12)
        << "SolverInfo must report true reduced KKT stationarity, not the barrier-eliminated "
           "Newton RHS.";
}

TEST(BarrierResidualContractTest, PostsolveRejectsNonFiniteDualResidual)
{
    constexpr int N = 1;
    using Model = StationarityCertificateModel<true>;
    using Solver = MiniSolver<Model, 4>;
    using Access = minisolver::test::SolverInternalAccess<Model, 4>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    for (int k = 0; k <= N; ++k) {
        solver.set_state_guess(k, 0, 0.0);
        solver.set_slack_guess(k, 0, 1.0);
        solver.set_dual_guess(k, 0, 1e-6);
    }
    solver.set_control_guess(0, 0, 0.0);
    Access::mu(solver) = 0.1;

    const SolverStatus status = Access::postsolve(solver, SolverStatus::OPTIMAL);
    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR)
        << "postsolve must reject a non-finite fresh dual residual instead of downgrading "
           "a stale loop OPTIMAL to FEASIBLE or INFEASIBLE.";
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::OPTIMAL);
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::NUMERICAL_ERROR);
}

TEST(BarrierResidualContractTest, PostsolveRechecksPrimalResidualAfterLoopOptimal)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;

    Solver solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_state_guess(0, 0, 0.0);
    solver.set_state_guess(1, 0, 100.0); // large multiple-shooting defect
    solver.set_control_guess(0, 0, 0.0);
    for (int k = 0; k <= N; ++k) {
        solver.set_slack_guess(k, 0, 1.0);
        solver.set_dual_guess(k, 0, 0.1);
    }

    const SolverStatus status = Access::postsolve(solver, SolverStatus::OPTIMAL);
    EXPECT_EQ(status, SolverStatus::INFEASIBLE)
        << "postsolve must not trust an in-loop OPTIMAL verdict with stale primal residuals";
    EXPECT_EQ(solver.get_info().status, SolverStatus::INFEASIBLE);
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::OPTIMAL);
    EXPECT_GT(solver.get_info().primal_inf, config.tol_con)
        << "SolverInfo must report the fresh postsolve primal residual that caused downgrade.";
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::POSTSOLVE_INFEASIBLE);
}
