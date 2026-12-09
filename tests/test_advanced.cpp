#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/solver/solver.h"
#include <gtest/gtest.h>

using namespace minisolver;

// Simple Mock Model with 1 state, 1 control, 1 constraint (Soft L2)
struct SoftModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    static constexpr double soft_weight = 10.0;
    static constexpr std::array<bool, NC> constraint_has_l1 = { false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { true };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(0);
        prob.l2_weight(0) = T(soft_weight);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        return x + u * dt;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        // Min u^2, s.t. g(x,u) = u - 1.0 <= 0
        iter.cost_unscaled = iter.u(0) * iter.u(0);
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
        iter.cost = T(0.0);
        iter.g_unscaled(0) = T(-1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1.0);
        lin.B(0, 0) = T(dt);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r(0) = T(2.0) * iter.u(0);
        lin.Q.setZero();
        lin.R(0, 0) = T(2.0);
        lin.H.setZero();
        lin.C.setZero();
        lin.D(0, 0) = T(1.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C.setZero();
        lin.D.setZero();
    }
};

TEST(AdvancedFeaturesTest, SoftConstraintL2)
{
    int N = 5;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.max_iters = 500;

    MiniSolver<SoftModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(1.0);

    // Initialize solver with u=2 (violated)
    for (int k = 0; k < N; ++k) {
        solver.set_control_guess(k, "u", 2.0);
    }
    solver.rollout_dynamics();

    SolverStatus status = solver.solve();

    bool acceptable = (status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
    EXPECT_TRUE(acceptable);
    EXPECT_LT(solver.get_control(0, 0), 1.0e-3);
}

// Test GN
TEST(AdvancedFeaturesTest, GaussNewtonOption)
{
    SolverConfig config;
    config.hessian_approximation = HessianApproximation::GAUSS_NEWTON;
    config.print_level = PrintLevel::DEBUG;

    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.line_search_type = LineSearchType::FILTER;
    config.max_iters = 100;

    config.enable_slack_reset = false;
    config.enable_feasibility_restoration = true;

    MiniSolver<CarModel, 50> solver(10, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    for (int k = 0; k <= 10; ++k) {
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "obs_x", 100.0);
        solver.set_parameter(k, "obs_rad", 1.0);
    }

    for (int k = 0; k <= 10; ++k) {
        solver.set_parameter(k, "v_ref", 1.0);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_steer", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
    }

    SolverStatus status = solver.solve();
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
}

// Test SQP-RTI
TEST(AdvancedFeaturesTest, SQP_RTI)
{
    SolverConfig config;
    config.termination_profile = TerminationProfile::RTI_FIXED_ITERATION;
    config.max_iters = 1;
    config.print_level = PrintLevel::NONE;

    MiniSolver<CarModel, 50> solver(10, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    for (int k = 0; k <= 10; ++k) {
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "obs_x", 100.0);
        solver.set_parameter(k, "obs_rad", 1.0);
    }

    SolverStatus status = solver.solve();

    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
    EXPECT_EQ(solver.get_iteration_count(), 1);
}

struct SocLogicHardModel {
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
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
        iter.g_unscaled(0) = T(0.0);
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
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C.setZero();
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C.setZero();
        lin.D.setZero();
    }
};

// Mock LinearSolver that makes the first filter trial fail but returns a
// slack correction in the SOC step.
class SocMockLinearSolver : public LinearSolver<1, 1, 1, 0, 5> {
public:
    int solve_count = 0;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        solve_count++;
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx.setZero();
            dir_out[k].du.setZero();
            dir_out[k].ds(0) = 0.2;
            dir_out[k].dlam.setZero();
            dir_out[k].dsoft_s.setZero();
        }
        return { true };
    }

    LinearSolveResult solve_soc(const IterArray& /*active_traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*active_lin*/, const IterArray& /*soc_trial_traj*/, double /*soc_alpha*/,
        const DirArray& /*base_dir*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        solve_count++;
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx.setZero();
            dir_out[k].du.setZero();
            dir_out[k].ds(0) = -2.4;
            dir_out[k].dlam.setZero();
            dir_out[k].dsoft_s.setZero();
        }
        return { true };
    }
};

TEST(AdvancedFeaturesTest, SOCLogic)
{
    constexpr int N = 0;
    using Model = SocLogicHardModel;
    using Strategy = FilterLineSearch<Model, 5>;

    SolverConfig config;
    config.line_search_type = LineSearchType::FILTER;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.5;

    SocMockLinearSolver linear_solver;
    Strategy ls;

    Trajectory<StageIterate<double, 1, 1, 1>, 5> trajectory(N);
    ProblemData<double, 1, 0, 5> problem(0.1);
    LineSearchStrategy<Model, 5>::LinArray active_lin;
    LineSearchStrategy<Model, 5>::DirArray dir;
    LineSearchStrategy<Model, 5>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].s(0) = 1.0;
        active[k].lam(0) = 1.0;
        detail::evaluate_model_stage_raw<Model>(
            active[k], problem[k], config, 0.0, active_lin[k], k == N);
    }

    // First solve (outside LineSearch)
    linear_solver.solve(active, problem.stages, active_lin, dir, N, 0.0, 1e-6,
        InertiaStrategy::REGULARIZATION, config);

    // Run search
    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);
    (void)result;

    EXPECT_GE(linear_solver.solve_count, 2);
}
