/**
 * @file test_line_search.cpp
 * @brief Tests for both Filter and Merit line search strategies.
 */
#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/algorithms/line_search.h"
#include "minisolver/algorithms/riccati_solver.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/solver/line_search_utils.h"
#include "minisolver/solver/solver.h"
#include "solver_internal_access.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace minisolver;

template <typename StrategyT> struct StrategyArrays;
template <template <typename, int> class Strat, typename M, int K>
struct StrategyArrays<Strat<M, K>> {
    using LinArray = typename LineSearchStrategy<M, K>::LinArray;
    using DirArray = typename LineSearchStrategy<M, K>::DirArray;
};

// =============================================================================
// Mock Linear Solver (shared by Filter and Merit tests)
// =============================================================================
class MockLinearSolver : public LinearSolver<4, 2, 5, 13, 10> {
public:
    LinearSolveResult solve(const IterArray& traj, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx = -0.1 * traj[k].x;
            dir_out[k].du.setZero();
            dir_out[k].ds.setZero();
            dir_out[k].dlam.setZero();
            dir_out[k].dsoft_s.setZero();
        }
        return { true };
    }
};

struct MixedBoundaryModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<bool, NC> constraint_has_l1 = { true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { true };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;
};

struct BasicFilterAcceptanceModel {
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
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = T(2.0);
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = T(2.0);
        lin.R.setZero();
        lin.H.setZero();
    }
};

class BasicFilterLinearSolver : public LinearSolver<1, 1, 0, 0, 2> {
public:
    LinearSolveResult solve(const IterArray& traj, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx = -0.1 * traj[k].x;
            dir_out[k].du.setZero();
        }
        return { true };
    }
};

// =============================================================================
// Filter Line Search
// =============================================================================
TEST(LineSearchTest, FilterAcceptance)
{
    SolverConfig config;
    config.line_search_type = LineSearchType::FILTER;

    constexpr int N = 0;
    constexpr int MAX_N = 2;
    using Model = BasicFilterAcceptanceModel;
    using Strategy = FilterLineSearch<Model, MAX_N>;

    Strategy ls;
    BasicFilterLinearSolver linear_solver;

    Trajectory<StageIterate<double, 1, 1, 0>, MAX_N> trajectory(N);
    ProblemData<double, 0, 0, MAX_N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    for (int k = 0; k <= N; ++k) {
        trajectory.active()[k].set_zero();
        trajectory.active()[k].x.fill(10.0);
        detail::evaluate_model_stage_raw<Model>(
            trajectory.active()[k], problem[k], config, 0.0, active_lin[k], k == N);
    }

    linear_solver.solve(trajectory.active(), problem.stages, active_lin, dir, N, 0.1, 1e-6,
        InertiaStrategy::REGULARIZATION, config);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;

    EXPECT_GT(alpha, 0.0);
    EXPECT_LE(alpha, 1.0);
    EXPECT_LT(trajectory.active()[0].x(0), 10.0);
    EXPECT_NEAR(trajectory.active()[0].x(0), 10.0 - alpha, 1e-12);
}

TEST(LineSearchTest, FractionToBoundaryProtectsMixedSoftInterior)
{
    std::array<StageIterate<double, MixedBoundaryModel::NX, MixedBoundaryModel::NU,
                   MixedBoundaryModel::NC>,
        1>
        traj;
    std::array<StageProblemData<double, MixedBoundaryModel::NC, MixedBoundaryModel::NP>, 1> prob;
    std::array<StageDirection<double, MixedBoundaryModel::NX, MixedBoundaryModel::NU,
                   MixedBoundaryModel::NC>,
        1>
        dir;
    SolverConfig config;
    config.min_barrier_slack = 1e-12;
    constexpr double tau = 0.995;

    traj[0].set_zero();
    prob[0].set_zero();
    dir[0].set_zero();
    traj[0].s(0) = 1.0;
    traj[0].lam(0) = 0.5;
    traj[0].soft_s(0) = 0.4;
    prob[0].l1_weight(0) = 2.0;
    prob[0].l2_weight(0) = 3.0;
    dir[0].dsoft_s(0) = -10.0;

    double alpha = fraction_to_boundary_rule<MixedBoundaryModel>(traj, prob, dir, 0, tau, config);
    EXPECT_NEAR(alpha, tau * 0.4 / 10.0, 1e-15);

    dir[0].dsoft_s(0) = 0.0;
    dir[0].dlam(0) = 10.0;
    const double soft_dual = detail::l1_soft_dual_gap<MixedBoundaryModel>(traj[0], prob[0], 0)
        - detail::l1_soft_dual_floor(prob[0].l1_weight(0), config);

    alpha = fraction_to_boundary_rule<MixedBoundaryModel>(traj, prob, dir, 0, tau, config);
    EXPECT_NEAR(alpha, tau * soft_dual / 10.0, 1e-15);
}

// =============================================================================
// Merit Model (highly nonlinear constraint for backtracking test)
// =============================================================================
struct MeritModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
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
        iter.g_unscaled(0) = std::pow(iter.x(0), 4) - T(1.0);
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
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
        lin.C(0, 0) = T(4.0) * std::pow(iter.x(0), 3);
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C(0, 0) = T(4.0) * std::pow(iter.x(0), 3);
        lin.D.setZero();
    }
};

// =============================================================================
// Rollout Line Search Model (linear dynamics, no constraints)
// =============================================================================
struct RolloutLineSearchModel {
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
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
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
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(2.0) * iter.u(0);
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }
};

struct MeritAnalyticDphiModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 0;
    static const int NP = 0;

    static inline int cost_evaluations = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        ++cost_evaluations;
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = T(2.0);
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct MeritOverflowDphiModel {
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
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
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
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1);
        lin.B(0, 0) = T(dt);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = std::numeric_limits<T>::max();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct MeritOverflowPhiModel {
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
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled
            = (iter.x(0) > T(0.5)) ? std::numeric_limits<T>::infinity() : iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1);
        lin.B(0, 0) = T(dt);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = T(0);
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct FilterThetaMaxModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = (iter.x(0) < T(0)) ? T(100) : T(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.x(0);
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
        lin.C(0, 0) = T(1.0);
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct FilterSwitchingModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = static_cast<T>(100.0) - static_cast<T>(100.0) * iter.x(0)
            + static_cast<T>(99.999) * iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = static_cast<T>(-100.0) + static_cast<T>(199.998) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = static_cast<T>(199.998);
        lin.R.setZero();
        lin.H.setZero();
        lin.C.setZero();
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct L2ResidualFilterModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1 = { false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { true };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(0);
        prob.l2_weight(0) = T(1);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> out;
        out(0) = x(0) + u(0) * dt;
        return out;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
        iter.g_unscaled(0) = iter.x(0);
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
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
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
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
    }
};

struct SocHardResidualModel {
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
        lin.A(0, 0) = T(1.0);
        lin.B(0, 0) = T(0.0);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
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
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
    }
};

struct SocOverrideResidualModel : public SocHardResidualModel {
    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
        iter.g_unscaled(0) = T(-0.5);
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
    static void compute_soc_constraints(const StageIterate<T, NX, NU, NC>& /*active_iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageIterate<T, NX, NU, NC>& trial_iter)
    {
        trial_iter.g_val(0) = T(7.0);
    }
};

struct FilterSocNonFiniteMetricsModel : public SocHardResidualModel {
    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = (iter.s(0) < T(1.0)) ? std::numeric_limits<T>::infinity() : T(0);
        iter.cost = iter.cost_unscaled;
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
};

struct TrueResidualLineSearchModel {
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
        iter.g_val(0) = T(100.0); // QP residual intentionally disagrees with true residual.
        iter.g_unscaled(0) = iter.x(0);
        iter.g_true(0) = iter.x(0);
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
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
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
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
    }
};

class RolloutStubLinearSolver : public LinearSolver<1, 1, 0, 0, 2> {
public:
    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        return { true };
    }
};

class OverflowDphiRiccatiSolver : public RiccatiSolver<MeritOverflowDphiModel, 2> {
public:
    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            dir_out[k].dx(0) = 2.0;
        }
        return { true };
    }
};

class L2ResidualStubLinearSolver : public LinearSolver<1, 1, 1, 0, 1> {
public:
    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        return { true };
    }
};

class SocCaptureLinearSolver : public LinearSolver<1, 1, 1, 0, 1> {
public:
    bool called = false;
    double correction_ds = 0.0;
    double observed_soc_base_s = 0.0;
    double observed_trial_s = 0.0;
    double observed_soc_alpha = 0.0;
    double observed_soc_rhs_g = 0.0;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        return { true };
    }

    LinearSolveResult solve_soc(const IterArray& active_traj, const ProbArray& /*prob_stages*/,
        const LinArray& /*active_lin*/, const IterArray& soc_trial_traj, double soc_alpha,
        const DirArray& /*base_dir*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        called = true;
        observed_soc_base_s = active_traj[0].s(0);
        observed_trial_s = soc_trial_traj[0].s(0);
        observed_soc_alpha = soc_alpha;
        observed_soc_rhs_g = soc_trial_traj[0].g_val(0);
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx.setZero();
            dir_out[k].du.setZero();
            dir_out[k].ds(0) = correction_ds;
            dir_out[k].dlam.setZero();
            dir_out[k].dsoft_s.setZero();
        }
        return { true };
    }
};

// =============================================================================
// Merit Line Search with Backtracking
// =============================================================================
TEST(LineSearchTest, MeritFunctionBacktracking)
{
    int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::DEBUG;
    config.line_search_type = LineSearchType::MERIT;
    config.max_iters = 20;
    config.enable_feasibility_restoration = true;
    config.enable_residual_stagnation_detection = false;
    config.merit_nu_init = 1000.0;

    MiniSolver<MeritModel, 10> solver(N, Backend::CPU_SERIAL, config);
    solver.set_initial_state("x", 2.0);

    SolverStatus status = solver.solve();

    if (status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE) {
        EXPECT_NEAR(solver.get_state(0, 0), 1.0, 0.2);
    } else {
        EXPECT_TRUE(status == SolverStatus::MAX_ITER || status == SolverStatus::RESTORATION_FAILED
            || status == SolverStatus::STEP_TOO_SMALL || status == SolverStatus::NUMERICAL_ERROR)
            << "Unexpected merit line-search solve status: " << status_to_string(status);
    }
}

TEST(LineSearchTest, FilterRejectsPureL2KktResidualIncrease)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 3;
    config.enable_soc = false;

    using Model = L2ResidualFilterModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    L2ResidualStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 0.0;
    active[0].u(0) = 0.0;
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0; // L2 residual g+s-lam/w is initially zero.
    dir[0].ds(0) = 0.1; // Increases g+s and therefore L2 KKT residual.
    dir[0].dlam(0) = 0.0;
    Model::update_soft_constraint_weights(problem[0]);
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;

    EXPECT_DOUBLE_EQ(alpha, 0.0)
        << "Filter theta must include the L2 residual g+s-lam/w, otherwise a pure "
           "L2 KKT residual increase is accepted.";
}

TEST(LineSearchTest, FilterSocUsesActiveBaseAndTrialResidualPerIpoptEq27)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.9;

    using Model = SocHardResidualModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    linear_solver.correction_ds = 0.0;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = 0.2; // trial slack becomes 1.2, making the filter reject.
    dir[0].dlam(0) = 0.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);

    EXPECT_TRUE(result.soc_attempted);
    ASSERT_TRUE(linear_solver.called);
    EXPECT_DOUBLE_EQ(linear_solver.observed_soc_base_s, 1.0)
        << "Standard IPOPT Eq. (27) SOC solves for a full replaced step from the active iterate.";
    EXPECT_DOUBLE_EQ(linear_solver.observed_trial_s, 1.2);
    EXPECT_DOUBLE_EQ(linear_solver.observed_soc_alpha, 1.0);
}

TEST(LineSearchTest, FilterSocDampsCorrectionToStayInterior)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.5;

    using Model = SocHardResidualModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    linear_solver.correction_ds = -2.4; // Full replaced SOC step from active s=1.0 would hit -1.4.
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = 0.2; // trial slack = 1.2, filter rejects before SOC.
    dir[0].dlam(0) = 0.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);
    const double alpha = result.alpha;

    EXPECT_TRUE(result.soc_attempted);
    EXPECT_TRUE(result.soc_accepted);
    ASSERT_TRUE(linear_solver.called);
    EXPECT_NEAR(alpha, 0.5 / 2.4, 1e-12)
        << "Accepted IPOPT SOC step must report alpha_soc damped from active by "
           "fraction-to-boundary.";
    EXPECT_GT(trajectory.active()[0].s(0), 0.0);
    EXPECT_NEAR(trajectory.active()[0].s(0), 0.5, 1e-12);
}

namespace {
struct TwoDimControlMaratosModel {
    static constexpr int NX = 2;
    static constexpr int NU = 2;
    static constexpr int NC = 1;
    static constexpr int NP = 0;
    static constexpr std::array<const char*, NX> state_names = { "x0", "x1" };
    static constexpr std::array<const char*, NU> control_names = { "u0", "u1" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0 };

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>& u, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x + u;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
        iter.g_unscaled(0) = T(-1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T x0 = iter.x(0);
        const T x1 = iter.x(1);
        iter.cost_unscaled = x0 + T(0.5) * x0 * x0 + T(0.01) * x1 * x1;
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = -x1 + T(2.0) * x0 * x0;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setIdentity();
    }

    template <typename T, int Mode = 1>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C.setZero();
        lin.D.setZero();
    }

    template <typename T, int Mode = 1>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T x0 = iter.x(0);
        const T x1 = iter.x(1);
        lin.q(0) = T(1.0) + x0;
        lin.q(1) = T(0.02) * x1;
        lin.r.setZero();
        lin.Q.setZero();
        lin.Q(0, 0) = T(1.0);
        lin.Q(1, 1) = T(0.02);
        lin.R.setZero();
        lin.H.setZero();
        lin.C(0, 0) = T(4.0) * x0;
        lin.C(0, 1) = T(-1.0);
        lin.D.setZero();
    }
};
} // namespace

TEST(LineSearchTest, FilterSocResolvesMaratosCurvedBoundaryWithRealRiccatiSolver)
{
    constexpr int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.hessian_approximation = HessianApproximation::OBJECTIVE_HESSIAN_ONLY;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.99;
    config.min_barrier_slack = 1.0e-6;
    config.filter_theta_max_factor = 1.0; // theta_max = 1.0 < parabolic trial violation 2.0

    using Model = TwoDimControlMaratosModel;
    using Strategy = FilterLineSearch<Model, 2>;
    Strategy ls;
    RiccatiSolver<Model, 2> riccati_solver;
    Trajectory<StageIterate<double, 2, 2, 1>, 2> trajectory(N);
    ProblemData<double, 1, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0e-5;
    active[1].set_zero();
    active[1].s(0) = 1.0e-5;
    active[1].lam(0) = 1.0;

    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.1, active_lin[0], false);
    detail::evaluate_model_stage_raw<Model>(
        active[1], problem[1], config, 0.0, active_lin[1], true);

    const double mu = 1.0e-5;
    ASSERT_TRUE(riccati_solver
                    .solve(active, problem.stages, active_lin, dir, N, mu, 0.0,
                        InertiaStrategy::REGULARIZATION, config)
                    .ok);

    // Without SOC, tangential step dx1 = (-1, 0) causes g(-1, 0) = +2.0 > theta_max = 1.0.
    // With IPOPT Eq. (27) SOC, RiccatiSolver pulls x1(1) up onto the parabola x1 = 2*x0^2 = 2.0
    // so constraint violation drops from 2.0 to 0 and the SOC step is accepted.
    const LineSearchResult result
        = ls.search(trajectory, problem, active_lin, dir, riccati_solver, dir_soc, mu, 0.0, config);

    EXPECT_TRUE(result.soc_attempted);
    EXPECT_TRUE(result.soc_accepted);
    const double x0_accepted = trajectory.active()[1].x(0);
    const double x1_accepted = trajectory.active()[1].x(1);
    // First trial has alpha_0 = 0.99 -> g(-0.99, 0) = 2 * 0.99^2 = 1.9602 (> theta_max = 1.0),
    // so IPOPT Eq. (27) produces d_x_soc = (-1.0, +1.9602) with alpha_soc = 1.0, cutting the
    // parabolic violation from 1.9602 down to 2.0 - 1.9602 = 0.0398 (~50x reduction).
    EXPECT_NEAR(x0_accepted, -1.0, 1e-3);
    EXPECT_NEAR(x1_accepted, 2.0 * 0.99 * 0.99, 1e-3);
    EXPECT_LT(trajectory.active()[1].g_true(0), 0.05);
}

TEST(LineSearchTest, FilterSocUsesModelSocConstraintOverride)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.9;

    using Model = SocOverrideResidualModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = 0.2;
    dir[0].dlam(0) = 0.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);

    EXPECT_TRUE(result.soc_attempted);
    ASSERT_TRUE(linear_solver.called);
    EXPECT_DOUBLE_EQ(linear_solver.observed_soc_rhs_g, 7.0)
        << "SOC should let the model override correction residuals without changing normal true "
           "constraint evaluation.";
}

TEST(LineSearchTest, FilterAcceptanceUsesTrueResidualNotQpResidual)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;
    config.line_search_tau = 0.9;

    using Model = TrueResidualLineSearchModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 1.0;
    dir[0].dx(0) = -1.0;
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);
    const double alpha = result.alpha;

    EXPECT_GT(alpha, 0.0)
        << "Filter globalization should evaluate true nonlinear residuals, not the QP/IPM "
           "linearization residual packet.";
    EXPECT_NEAR(trajectory.active()[0].g_true(0), trajectory.active()[0].x(0), 1e-12);
}

TEST(LineSearchTest, FilterRejectsTrialAboveThetaMax)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.line_search_tau = 0.9;
    config.enable_soc = false;

    using Model = FilterThetaMaxModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = -1.0;
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].dx(0) = 20000.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);
    const double alpha = result.alpha;

    EXPECT_EQ(alpha, 0.0)
        << "Filter must reject trials whose violation exceeds theta_max even if phi decreases.";
    EXPECT_NEAR(trajectory.active()[0].x(0), -1.0, 1e-12)
        << "Rejected filter candidates must not swap into the active trajectory.";
}

TEST(LineSearchTest, FilterFTypeUsesArmijoAndDoesNotAugmentFilter)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 3;
    config.line_search_tau = 0.999;
    config.line_search_backtrack_factor = 0.5;
    config.enable_soc = false;
    config.eta_suff_descent = 1e-4;

    using Model = FilterSwitchingModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 0.0;
    dir[0].dx(0) = 1.0;
    active[0].s(0) = 1e-8;
    active[0].lam(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_GT(result.alpha, 0.0);
    EXPECT_LT(result.alpha, 1.0)
        << "Near-feasible f-type steps should use Armijo sufficient decrease, not the weaker "
           "filter OR condition.";
    EXPECT_EQ(ls.filter_size(), 0u) << "Accepted f-type steps must not augment the filter.";
}

TEST(LineSearchTest, FilterHTypeAcceptanceStillAugmentsFilter)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.line_search_tau = 0.999;
    config.enable_soc = false;

    using Model = FilterSwitchingModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 0.0;
    dir[0].dx(0) = 1.0;
    active[0].s(0) = 1.0; // not near-feasible, so this is h-type.
    active[0].lam(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_GT(result.alpha, 0.0);
    EXPECT_EQ(ls.filter_size(), 1u) << "Accepted h-type steps should still augment the filter.";
}

TEST(LineSearchTest, FilterNonFiniteInitialMetricsReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;

    using Model = MeritOverflowPhiModel;
    using Strategy = FilterLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 1.0;
    dir[0].dx(0) = -1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "A non-finite initial filter theta/phi pair is not a valid acceptance baseline.";
}

TEST(LineSearchTest, FilterNonFiniteDphiReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;

    using Model = MeritOverflowDphiModel;
    using Strategy = FilterLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    dir[0].dx(0) = 2.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "A non-finite filter directional derivative must surface as numerical failure.";
}

TEST(LineSearchTest, FilterNonFiniteTrialMetricsReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;

    using Model = MeritOverflowPhiModel;
    using Strategy = FilterLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 0.0;
    dir[0].dx(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "A non-finite trial filter theta/phi pair must surface as numerical failure, not "
           "ordinary backtracking or h-type acceptance.";
}

TEST(LineSearchTest, FilterSocNonFiniteMetricsReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.5;

    using Model = FilterSocNonFiniteMetricsModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    linear_solver.correction_ds = -2.4; // SOC damps candidate slack from 1.2 to 0.6.
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = 0.2; // trial slack = 1.2, filter rejects before SOC.
    dir[0].dlam(0) = 0.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_TRUE(result.soc_attempted);
    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "SOC candidate metrics are filter acceptance scalars too; non-finite SOC metrics "
           "must not be accepted as h-type progress.";
}

TEST(LineSearchTest, MeritAcceptanceUsesTrueResidualNotQpResidual)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 1;
    config.armijo_c1 = 0.0;
    config.line_search_tau = 0.9;

    using Model = TrueResidualLineSearchModel;
    using Strategy = MeritLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 1.0;
    dir[0].dx(0) = -1.0;
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);
    const double alpha = result.alpha;

    EXPECT_GT(alpha, 0.0)
        << "Merit globalization should evaluate true nonlinear residuals, not the QP/IPM "
           "linearization residual packet.";
    EXPECT_NEAR(trajectory.active()[0].g_true(0), trajectory.active()[0].x(0), 1e-12);
}

TEST(LineSearchTest, MeritArmijoDoesNotBuildFiniteDifferenceProbe)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 1;
    config.armijo_c1 = 1.0e-4;
    config.enable_line_search_rollout = false;

    using Model = MeritAnalyticDphiModel;
    using Strategy = MeritLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 1.0;
    dir[0].dx(0) = -0.5;
    active[0].s.setZero();
    active[0].lam.setZero();
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);
    Model::cost_evaluations = 0;

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);
    const double alpha = result.alpha;

    EXPECT_GT(alpha, 0.0);
    EXPECT_NEAR(trajectory.active()[0].x(0), 1.0 - 0.5 * alpha, 1e-12);
    EXPECT_EQ(Model::cost_evaluations, 1)
        << "Merit Armijo should use analytic dphi instead of building an extra finite-difference "
           "trial point before the first backtracking evaluation.";
}

TEST(LineSearchTest, MeritNonFiniteDphiReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 1;
    config.armijo_c1 = 1.0e-4;
    config.enable_line_search_rollout = false;

    using Model = MeritOverflowDphiModel;
    using Strategy = MeritLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    dir[0].dx(0) = 2.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "Finite but huge model gradients can overflow the merit directional derivative; "
           "line search should surface that numerical failure instead of coercing dphi to 0.";
}

TEST(LineSearchTest, MeritNonFiniteInitialPhiReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 1;
    config.armijo_c1 = 0.0;

    using Model = MeritOverflowPhiModel;
    using Strategy = MeritLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 1.0;
    dir[0].dx(0) = -1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "A non-finite initial merit value is not a valid Armijo baseline.";
}

TEST(LineSearchTest, MeritNonFiniteTrialPhiReturnsNumericalError)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 1;
    config.armijo_c1 = 0.0;

    using Model = MeritOverflowPhiModel;
    using Strategy = MeritLineSearch<Model, 2>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, 2> trajectory(N);
    ProblemData<double, 0, 0, 2> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].x(0) = 0.0;
    dir[0].dx(0) = 1.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1.0e-6, config);

    EXPECT_EQ(result.status, SolverStatus::NUMERICAL_ERROR)
        << "A non-finite trial merit value must surface as numerical failure, not backtracking "
           "noise.";
}

TEST(LineSearchTest, MeritNonFiniteDphiPropagatesToSolverStatus)
{
    constexpr int N = 0;
    using Model = MeritOverflowDphiModel;
    using Solver = MiniSolver<Model, 2>;
    using Access = minisolver::test::SolverInternalAccess<Model, 2>;
    using FakeSolver = OverflowDphiRiccatiSolver;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 1;
    config.line_search_type = LineSearchType::MERIT;
    config.armijo_c1 = 1.0e-4;
    config.enable_line_search_rollout = false;

    Solver solver(N, Backend::CPU_SERIAL, config);
    Access::set_linear_solver(solver, std::make_unique<FakeSolver>());

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::NUMERICAL_ERROR);
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::NUMERICAL_ERROR);
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::NUMERICAL_ERROR);
}

TEST(LineSearchTest, FilterSocSkippedInRolloutMode)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = true;
    config.enable_line_search_rollout = true;
    config.soc_trigger_alpha = 0.1;
    config.line_search_tau = 0.9;

    using Model = SocHardResidualModel;
    using Strategy = FilterLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = 0.2;
    dir[0].dlam(0) = 0.0;
    detail::evaluate_model_stage_raw<Model>(
        active[0], problem[0], config, 0.0, active_lin[0], true);

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.0, 1e-6, config);

    EXPECT_FALSE(result.soc_attempted);
    EXPECT_FALSE(linear_solver.called)
        << "Current SOC implementation is multiple-shooting only; rollout mode needs a separate "
           "control-space SOC definition.";
}

TEST(LineSearchTest, MeritRolloutProducesConsistentStates)
{
    constexpr int N = 2;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.enable_line_search_rollout = true;
    config.line_search_max_iters = 5;
    config.armijo_c1 = 0.0; // This test targets rollout state construction, not Armijo acceptance.

    using Model = RolloutLineSearchModel;
    using Strategy = MeritLineSearch<Model, N>;
    Strategy ls;
    RolloutStubLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].x(0) = (k == 0) ? 0.0 : 1000.0;
        active[k].u(0) = 0.0;
        active[k].cost = 1e9; // make phi_0 huge so acceptance is easy
        active[k].f_resid(0) = 0.0; // make theta_0 huge (defect term)
        dir[k].dx(0) = 0.0;
        dir[k].du(0) = 0.0;
    }
    // Make the linear-step update differ from the rollout propagation at stage 1.
    dir[1].dx(0) = -900.0;

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;
    EXPECT_GT(alpha, 0.0);

    const auto& after = trajectory.active();
    double x1_expected = after[0].x(0) + after[0].u(0) * problem.dt[0];
    EXPECT_NEAR(after[1].x(0), x1_expected, 1e-12);
}

// =============================================================================
// No Line Search: must refresh accepted-point evaluations (cost/f_resid/...)
// =============================================================================
struct NoLineSearchEvalModel {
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
        iter.cost_unscaled = iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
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
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(2.0) * iter.u(0);
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }
};

template <int MAX_N> class NoLineSearchStubLinearSolver : public LinearSolver<1, 1, 0, 0, MAX_N> {
public:
    using Base = LinearSolver<1, 1, 0, 0, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        return { true };
    }
};

TEST(LineSearchTest, FilterHistoryWrapsAtFixedCapacity)
{
    constexpr int N = 1;
    constexpr int Repetitions = 1100;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;

    using Model = NoLineSearchEvalModel;
    using Strategy = FilterLineSearch<Model, N>;
    Strategy ls;
    NoLineSearchStubLinearSolver<N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    for (int iter = 0; iter < Repetitions; ++iter) {
        auto& active = trajectory.active();
        for (int k = 0; k <= N; ++k) {
            active[k].set_zero();
            dir[k].set_zero();
        }

        active[0].x(0) = 0.0;
        active[0].u(0) = 0.0;
        active[1].x(0) = 2000.0 - static_cast<double>(iter);
        dir[1].dx(0) = -0.5;

        for (int k = 0; k <= N; ++k) {
            const double current_dt = (k < N) ? problem.dt[static_cast<size_t>(k)] : 0.0;
            detail::evaluate_model_stage<Model>(
                active[k], problem[k], config, current_dt, active_lin[k], k == N);
        }

        const LineSearchResult result = ls.search(
            trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
        const double alpha = result.alpha;
        ASSERT_GT(alpha, 0.0) << "filter rejected at iteration " << iter;
    }

    EXPECT_EQ(ls.filter_size(), 1024u);
}

TEST(LineSearchTest, FilterBarrierUpdateClearsHistory)
{
    constexpr int N = 1;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::FILTER;
    config.line_search_max_iters = 1;
    config.enable_soc = false;

    using Model = NoLineSearchEvalModel;
    using Strategy = FilterLineSearch<Model, N>;
    Strategy ls;
    NoLineSearchStubLinearSolver<N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        dir[k].set_zero();
    }

    active[0].x(0) = 0.0;
    active[0].u(0) = 0.0;
    active[1].x(0) = 10.0;
    dir[1].dx(0) = -1.0;

    for (int k = 0; k <= N; ++k) {
        const double current_dt = (k < N) ? problem.dt[static_cast<size_t>(k)] : 0.0;
        detail::evaluate_model_stage<Model>(
            active[k], problem[k], config, current_dt, active_lin[k], k == N);
    }

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    ASSERT_GT(result.alpha, 0.0);
    ASSERT_EQ(ls.filter_size(), 1u);

    ls.on_barrier_update();

    EXPECT_EQ(ls.filter_size(), 0u)
        << "Filter entries recorded under the old barrier parameter are not comparable.";
}

TEST(LineSearchTest, NoLineSearchRefreshesAcceptedPointEvaluations)
{
    constexpr int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;

    using Model = NoLineSearchEvalModel;
    using Strategy = NoLineSearch<Model, N>;
    Strategy ls;
    NoLineSearchStubLinearSolver<N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].x(0) = 10.0;
        active[k].u(0) = 1.0;

        // Stale evaluation fields that should be refreshed for the accepted point.
        active[k].cost = 12345.0;
        active[k].f_resid(0) = -999.0;

        // Full step.
        dir[k].dx(0) = -1.0;
        dir[k].du(0) = 0.0;
    }

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;
    EXPECT_GT(alpha, 0.0);

    const auto& after = trajectory.active();
    EXPECT_NEAR(after[0].x(0), 9.0, 1e-12);
    EXPECT_NEAR(after[0].u(0), 1.0, 1e-12);
    EXPECT_NEAR(after[0].cost, 82.0, 1e-12); // 9^2 + 1^2
    EXPECT_NEAR(after[0].f_resid(0), 9.1, 1e-12); // x + u*dt
}

TEST(LineSearchTest, NoLineSearchAppliesFractionToBoundary)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;
    config.line_search_tau = 0.5;

    using Model = SocHardResidualModel;
    using Strategy = NoLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = -2.0;
    dir[0].dlam(0) = 0.0;

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);

    EXPECT_NEAR(result.alpha, 0.25, 1e-15);
    EXPECT_NEAR(trajectory.active()[0].s(0), 0.5, 1e-15);
}

TEST(LineSearchTest, NoLineSearchTinyAlphaReturnsZeroStepResult)
{
    constexpr int N = 0;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;
    config.line_search_tau = 0.995;

    using Model = SocHardResidualModel;
    using Strategy = NoLineSearch<Model, 1>;
    Strategy ls;
    SocCaptureLinearSolver linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, 1> trajectory(N);
    ProblemData<double, 1, 0, 1> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    active[0].set_zero();
    active[0].s(0) = 1.0;
    active[0].lam(0) = 1.0;
    dir[0].ds(0) = -1.0e12;

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);

    EXPECT_DOUBLE_EQ(result.alpha, 0.0);
    EXPECT_EQ(result.status, SolverStatus::UNSOLVED);
}

TEST(LineSearchTest, NoLineSearchDoesNotUpdateTerminalControl)
{
    constexpr int N = 1;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;

    using Model = NoLineSearchEvalModel;
    using Strategy = NoLineSearch<Model, N>;
    Strategy ls;
    NoLineSearchStubLinearSolver<N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].u(0) = 0.0;
        dir[k].du(0) = 7.0;
    }

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;
    EXPECT_GT(alpha, 0.0);
    EXPECT_DOUBLE_EQ(trajectory.active()[N].u(0), 0.0)
        << "u_N is not a decision variable and must not be advanced by line search.";
}

TEST(LineSearchTest, NoLineSearchRolloutProducesConsistentStates)
{
    constexpr int N = 2;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::NONE;
    config.enable_line_search_rollout = true;

    using Model = NoLineSearchEvalModel;
    using Strategy = NoLineSearch<Model, N>;
    Strategy ls;
    NoLineSearchStubLinearSolver<N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 0>, N> trajectory(N);
    ProblemData<double, 0, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].x(0) = (k == 0) ? 0.0 : 1000.0;
        active[k].u(0) = 0.0;
        dir[k].dx(0) = 0.0;
        dir[k].du(0) = 0.0;
    }
    // Make the linear-step update differ from rollout at stage 1.
    dir[1].dx(0) = -900.0;
    dir[0].du(0) = 1.0;

    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    const double alpha = result.alpha;
    EXPECT_GT(alpha, 0.0);

    const auto& after = trajectory.active();
    double x1_expected = after[0].x(0) + after[0].u(0) * problem.dt[0];
    EXPECT_NEAR(after[1].x(0), x1_expected, 1e-12);
}

namespace {
struct EvaluationCounterModel {
    static constexpr int NX = 1;
    static constexpr int NU = 1;
    static constexpr int NC = 1;
    static constexpr int NP = 0;

    static constexpr std::array<const char*, 1> state_names = { "x" };
    static constexpr std::array<const char*, 1> control_names = { "u" };
    static constexpr std::array<const char*, 0> param_names = {};
    static constexpr std::array<bool, 1> constraint_has_l1 = { false };
    static constexpr std::array<bool, 1> constraint_has_l2 = { false };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;

    inline static int integrate_calls = 0;
    inline static int stage_value_calls = 0;
    inline static int terminal_value_calls = 0;
    inline static int dyn_lin_calls = 0;
    inline static int stage_lin_calls = 0;
    inline static int terminal_lin_calls = 0;

    static void reset_counts()
    {
        integrate_calls = 0;
        stage_value_calls = 0;
        terminal_value_calls = 0;
        dyn_lin_calls = 0;
        stage_lin_calls = 0;
        terminal_lin_calls = 0;
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u, const MSVec<T, NP>&,
        double dt, IntegratorType)
    {
        ++integrate_calls;
        MSVec<T, NX> xn;
        xn(0) = x(0) + dt * u(0);
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        ++stage_value_calls;
        iter.cost_unscaled = 0.5 * (iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0));
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.u(0) - 2.0;
        iter.g_true(0) = iter.g_unscaled(0);
        iter.g_val(0) = iter.g_unscaled(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        ++terminal_value_calls;
        iter.cost_unscaled = 0.5 * iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.x(0) - 5.0;
        iter.g_true(0) = iter.g_unscaled(0);
        iter.g_val(0) = iter.g_unscaled(0);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        ++dyn_lin_calls;
        lin.A(0, 0) = 1.0;
        lin.B(0, 0) = dt;
    }

    template <typename T, int Mode = 1>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        ++stage_lin_calls;
        lin.q(0) = iter.x(0);
        lin.r(0) = iter.u(0);
        lin.Q(0, 0) = 1.0;
        lin.R(0, 0) = 1.0;
        lin.H(0, 0) = 0.0;
        lin.C(0, 0) = 0.0;
        lin.D(0, 0) = 1.0;
    }

    template <typename T, int Mode = 1>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        ++terminal_lin_calls;
        lin.q(0) = iter.x(0);
        lin.r(0) = 0.0;
        lin.Q(0, 0) = 1.0;
        lin.R(0, 0) = 0.0;
        lin.H(0, 0) = 0.0;
        lin.C(0, 0) = 1.0;
        lin.D(0, 0) = 0.0;
    }
};
} // namespace

TEST(LineSearchTest, BacktrackingEvaluatesValuesOnlyWithZeroDerivativeCalls)
{
    constexpr int N = 3;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.line_search_type = LineSearchType::MERIT;
    config.line_search_max_iters = 5;

    using Strategy = MeritLineSearch<EvaluationCounterModel, N>;
    Strategy ls;
    RiccatiSolver<EvaluationCounterModel, N> linear_solver;
    Trajectory<StageIterate<double, 1, 1, 1>, N> trajectory(N);
    ProblemData<double, 1, 0, N> problem(0.1);
    StrategyArrays<Strategy>::LinArray active_lin;
    StrategyArrays<Strategy>::DirArray dir;
    StrategyArrays<Strategy>::DirArray dir_soc;

    auto& active = trajectory.active();
    for (int k = 0; k <= N; ++k) {
        active[k].set_zero();
        active[k].x(0) = 1.0;
        active[k].u(0) = 0.0;
        active[k].s(0) = 2.0;
        active[k].lam(0) = 0.1;
        dir[k].set_zero();
        // Uphill step to force all 5 backtracking trials to evaluate and reject.
        dir[k].dx(0) = 10.0;
        dir[k].du(0) = (k < N) ? 10.0 : 0.0;
        const double current_dt = (k < N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
        detail::evaluate_model_stage<EvaluationCounterModel>(
            active[k], problem[k], config, current_dt, active_lin[k], k == N);
    }

    EvaluationCounterModel::reset_counts();
    const LineSearchResult result = ls.search(
        trajectory, problem, active_lin, dir, linear_solver, dir_soc, 0.1, 1e-6, config);
    EXPECT_FALSE(result.swapped);
    EXPECT_EQ(EvaluationCounterModel::stage_value_calls, config.line_search_max_iters * N);
    EXPECT_EQ(EvaluationCounterModel::terminal_value_calls, config.line_search_max_iters);
    EXPECT_EQ(EvaluationCounterModel::dyn_lin_calls, 0);
    EXPECT_EQ(EvaluationCounterModel::stage_lin_calls, 0);
    EXPECT_EQ(EvaluationCounterModel::terminal_lin_calls, 0);
}

TEST(LineSearchTest, SolveLoopEvaluatesSingleLinearizationPerOuterIteration)
{
    constexpr int N = 4;
    {
        SolverConfig strict_cfg;
        strict_cfg.print_level = PrintLevel::NONE;
        strict_cfg.termination_profile = TerminationProfile::STRICT_KKT;
        strict_cfg.tol_mu = 1e-2;
        strict_cfg.mu_final = 1e-3;
        strict_cfg.barrier_strategy = BarrierStrategy::MEHROTRA;
        strict_cfg.line_search_type = LineSearchType::FILTER;
        strict_cfg.max_iters = 20;

        MiniSolver<EvaluationCounterModel, N> solver(N, Backend::CPU_SERIAL, strict_cfg);
        solver.set_dt(0.1);
        solver.set_initial_state("x", 1.5);

        EvaluationCounterModel::reset_counts();
        const SolverStatus status = solver.solve();
        ASSERT_EQ(status, SolverStatus::OPTIMAL);

        const int iters = solver.get_info().iterations;
        ASSERT_GT(iters, 1);
        const int distinct_iterates
            = (solver.get_info().termination_reason == TerminationReason::CONVERGED) ? iters
                                                                                     : (iters + 1);
        EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::CONVERGED);
        // Each distinct iterate is evaluated once for values and once for linearization
        // (zero redundant presolve/outer/postsolve re-evaluations).
        EXPECT_EQ(EvaluationCounterModel::dyn_lin_calls, distinct_iterates * N);
        EXPECT_EQ(EvaluationCounterModel::stage_lin_calls, distinct_iterates * N);
        EXPECT_EQ(EvaluationCounterModel::terminal_lin_calls, distinct_iterates);
        EXPECT_EQ(EvaluationCounterModel::stage_value_calls, distinct_iterates * N);
        EXPECT_EQ(EvaluationCounterModel::terminal_value_calls, distinct_iterates);
    }

    {
        SolverConfig acceptable_cfg;
        acceptable_cfg.print_level = PrintLevel::NONE;
        acceptable_cfg.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
        acceptable_cfg.barrier_strategy = BarrierStrategy::MEHROTRA;
        acceptable_cfg.line_search_type = LineSearchType::FILTER;
        acceptable_cfg.max_iters = 20;

        MiniSolver<EvaluationCounterModel, N> solver(N, Backend::CPU_SERIAL, acceptable_cfg);
        solver.set_dt(0.1);
        solver.set_initial_state("x", 1.5);

        EvaluationCounterModel::reset_counts();
        const SolverStatus status = solver.solve();
        ASSERT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);

        const int iters = solver.get_info().iterations;
        ASSERT_GE(iters, 1);
        // ACCEPTABLE_NMPC exits after accepting step `iters` (visiting `iters + 1` distinct
        // iterates x_0 .. x_iters), evaluating each iterate's values and linearization once.
        EXPECT_EQ(EvaluationCounterModel::dyn_lin_calls, (iters + 1) * N);
        EXPECT_EQ(EvaluationCounterModel::stage_lin_calls, (iters + 1) * N);
        EXPECT_EQ(EvaluationCounterModel::terminal_lin_calls, iters + 1);
        EXPECT_EQ(EvaluationCounterModel::stage_value_calls, (iters + 1) * N);
        EXPECT_EQ(EvaluationCounterModel::terminal_value_calls, iters + 1);
    }
}
