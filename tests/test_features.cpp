/**
 * @file test_features.cpp
 * @brief Tests for individual solver features: cost stagnation, parameter
 *        persistence, explicit GPU unsupported behavior, and direction refinement.
 */
#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/solver/solver.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>

using namespace minisolver;

// =============================================================================
// Model: Flat Cost for stagnation termination test
// =============================================================================
struct FlatCostModel {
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
        const T w = T(1e-7);
        iter.cost_unscaled = w * iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = T(-10.0) - iter.x(0);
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
        const T w = T(1e-7);
        lin.Q(0, 0) = T(2.0) * w;
        lin.q(0) = T(2.0) * w * iter.x(0);
        lin.R.setIdentity();
        lin.r.setZero();
        lin.H.setZero();
        lin.C(0, 0) = T(-1.0);
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T w = T(1e-7);
        lin.A.setZero();
        lin.B.setZero();
        lin.Q(0, 0) = T(2.0) * w;
        lin.q(0) = T(2.0) * w * iter.x(0);
        lin.R.setZero();
        lin.r.setZero();
        lin.H.setZero();
        lin.C(0, 0) = T(-1.0);
        lin.D.setZero();
    }
};

struct FlatCostCallbackState {
    int calls = 0;
};

ApiStatus no_op_flat_cost_callback(MiniSolver<FlatCostModel, 10>& /*solver*/, void* user)
{
    auto* state = static_cast<FlatCostCallbackState*>(user);
    ++state->calls;
    return ApiStatus::OK;
}

// =============================================================================
// Feature: Cost Stagnation Termination
// =============================================================================
TEST(FeaturesTest, CostStagnationTermination)
{
    int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.tol_con = 1e-12;
    config.tol_mu = 1e-12;
    config.mu_final = 1e-9;
    config.tol_cost = 1e-5;
    config.max_iters = 50;

    MiniSolver<FlatCostModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_initial_state("x", 1.0);

    SolverStatus status = solver.solve();
    const SolverInfo& info = solver.get_info();

    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE)
        << "Cost stagnation should stop early; strict OPTIMAL now requires true "
           "complementarity, while this flat-cost case is only primal acceptable.";
    EXPECT_LT(solver.get_iteration_count(), config.max_iters);
    EXPECT_EQ(info.status, status);
    EXPECT_EQ(info.termination_reason, TerminationReason::COST_STAGNATION);
    EXPECT_LT(info.iterations, config.max_iters);
    EXPECT_TRUE(std::isfinite(info.primal_inf));
    EXPECT_TRUE(std::isfinite(info.complementarity_inf));
}

TEST(FeaturesTest, CostStagnationSkipsModelUpdateCallbacks)
{
    int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.tol_con = 1e-12;
    config.tol_mu = 1e-12;
    config.mu_final = 1e-9;
    config.tol_cost = 1e-5;
    config.max_iters = 12;

    MiniSolver<FlatCostModel, 10> solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_initial_state("x", 1.0), ApiStatus::OK);
    FlatCostCallbackState state;
    ASSERT_EQ(solver.set_model_update_callback(no_op_flat_cost_callback, &state), ApiStatus::OK);

    const SolverStatus status = solver.solve();
    const SolverInfo& info = solver.get_info();

    EXPECT_EQ(status, info.status);
    EXPECT_GT(state.calls, 0);
    EXPECT_EQ(state.calls, info.iterations + 1)
        << "The no-op callback should run once before presolve and once per solve "
           "iteration; this confirms the test is exercising callback-mode termination.";
    EXPECT_NE(info.termination_reason, TerminationReason::COST_STAGNATION)
        << "Model-update callbacks may change references/parameters/local models each "
           "iteration, so objective cost is not assumed comparable across iterations.";
}

// =============================================================================
// Feature: Parameter Persistence Through Solve (Ghost Cost Bug prevention)
// =============================================================================
TEST(FeaturesTest, ParameterPersistenceCheck)
{
    int N = 5;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.max_iters = 1;

    MiniSolver<CarModel, 10> solver(N, Backend::CPU_SERIAL, config);

    double magic_val = 123.456;
    solver.set_parameter(2, "x_ref", magic_val);

    EXPECT_DOUBLE_EQ(solver.get_parameter(2, "x_ref"), magic_val);

    solver.solve();

    double val_after = solver.get_parameter(2, "x_ref");
    EXPECT_DOUBLE_EQ(val_after, magic_val)
        << "Parameter lost after solve() iteration (Ghost Cost Bug)";
}

// =============================================================================
// Feature: GPU Backend Unsupported
// =============================================================================
TEST(FeaturesTest, GPUBackendUnsupportedFailsExplicitly)
{
    int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.backend = Backend::GPU_MPX;
    config.max_iters = 1;

    MiniSolver<FlatCostModel, 10> solver(N, config.backend, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 1.0);

    SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::INVALID_INPUT)
        << "GPU backend is not implemented; it must not silently benchmark as CPU";
}

// =============================================================================
// Feature: dynamics-defect rollout refinement (runs without crash, maintains convergence)
// =============================================================================
TEST(FeaturesTest, DynamicsDefectRolloutRefinement)
{
    int N = 20;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.integrator = IntegratorType::RUNGE_KUTTA_4;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.inertia_strategy = InertiaStrategy::REGULARIZATION;
    config.direction_refinement = DirectionRefinementMode::DYNAMICS_DEFECT_ROLLOUT;

    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 0.0);
    solver.set_initial_state("y", 0.0);
    solver.set_initial_state("theta", 0.0);
    solver.set_initial_state("v", 0.0);

    for (int k = 0; k <= N; ++k) {
        solver.set_parameter(k, "v_ref", 1.0);
        solver.set_parameter(k, "x_ref", k * 0.1);
        solver.set_parameter(k, "y_ref", 0.0);
        solver.set_parameter(k, "obs_x", 100.0);
        solver.set_parameter(k, "obs_y", 100.0);
        solver.set_parameter(k, "obs_rad", 1.0);
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "w_pos", 10.0);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_theta", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
        solver.set_parameter(k, "w_steer", 1.0);
    }

    solver.rollout_dynamics();
    SolverStatus status = solver.solve();

    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);
}
