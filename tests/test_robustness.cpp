#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/solver/solver.h"
#include <array>
#include <gtest/gtest.h>

using namespace minisolver;

// Define a model with strictly singular Hessian
// Min 0*x^2 + 0*u^2 s.t. x_{k+1} = x_k + u_k, x_0 = 0
// Riccati backup requires inverting (R + B^T P B). If R=0 and P=0 (terminal), this is singular.
// The solver should add regularization to R to proceed.

struct SingularModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 0;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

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
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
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
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.Q.setZero();
        lin.R.setZero(); // Strictly Singular
        lin.H.setZero();
        lin.q.setZero();
        lin.r.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.q.setZero();
        lin.r.setZero();
    }
};

TEST(RobustnessTest, SingularHessianRecovery)
{
    int N = 10;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.inertia_strategy = InertiaStrategy::REGULARIZATION;
    config.reg_init = 1e-8; // Start small
    config.reg_min = 1e-8;

    MiniSolver<SingularModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 1.0); // Start away from 0

    SolverStatus status = solver.solve();

    // Should NOT crash or return NUMERICAL_ERROR
    EXPECT_NE(status, SolverStatus::NUMERICAL_ERROR);
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
}
