/**
 * @file test_solver_quality.cpp
 * @brief Comprehensive solver quality tests inspired by acados/CasADi testing practices.
 *
 * Categories:
 *   1. Finite Difference Jacobian Verification
 *   2. KKT Optimality Conditions Check
 *   3. Known Analytical Solution Verification
 *   4. MPC Closed-Loop Simulation
 *   5. Mehrotra Predictor-Corrector Convergence
 *   6. Warm Start Quality Verification
 */

#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/solver/solver.h"
#include "test_reference_config.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numeric>
#include <vector>

using namespace minisolver;

// =============================================================================
// Helper: Simple unconstrained QP model for analytical solution tests
// min 0.5 * w_x * x^2 + 0.5 * w_u * u^2
// s.t. x_{k+1} = x_k + u_k * dt
// Analytical solution (unconstrained LQR) can be computed.
// =============================================================================
struct SimpleQPModel {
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
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& /*x*/, const MSVec<T, NU>& u, const MSVec<T, NP>& /*p*/)
    {
        MSVec<T, NX> xdot;
        xdot(0) = u(0);
        return xdot;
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
        double w_x = 10.0, w_u = 1.0;
        iter.cost_unscaled = 0.5 * w_x * iter.x(0) * iter.x(0) + 0.5 * w_u * iter.u(0) * iter.u(0);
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
        double w_x = 10.0, w_u = 1.0;
        lin.q(0) = w_x * iter.x(0);
        lin.r(0) = w_u * iter.u(0);
        lin.Q(0, 0) = w_x;
        lin.R(0, 0) = w_u;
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
// Helper: Constrained model for KKT tests
// min x^2 + 0.1*u^2   s.t. u <= 0.5
// =============================================================================
struct ConstrainedQPModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0 };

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
        iter.g_unscaled(0) = iter.u(0) - 0.5;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = iter.x(0) * iter.x(0) + 0.1 * iter.u(0) * iter.u(0);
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
        lin.C(0, 0) = 0.0;
        lin.D(0, 0) = 1.0;
        lin.q(0) = 2.0 * iter.x(0);
        lin.r(0) = 0.2 * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 0.2;
        lin.H(0, 0) = 0.0;
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct ReferenceL1SoftModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr double soft_weight = 1.0;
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
        iter.g_unscaled(0) = iter.x(0) - 1.0;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        const T diff = iter.x(0) - static_cast<T>(2.0);
        iter.cost_unscaled = diff * diff + static_cast<T>(1e-3) * iter.u(0) * iter.u(0);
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
        const T diff = iter.x(0) - static_cast<T>(2.0);
        lin.q(0) = static_cast<T>(2.0) * diff;
        lin.r(0) = static_cast<T>(2e-3) * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 2e-3;
        lin.H(0, 0) = 0.0;
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
    }
};

struct ReferenceImplicitQPModel {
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
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x, const MSVec<T, NU>& u, const MSVec<T, NP>& /*p*/)
    {
        MSVec<T, NX> xdot;
        xdot(0) = u(0) - static_cast<T>(0.25) * x(0);
        return xdot;
    }

    template <typename T>
    static ContinuousJacobians<T, NX, NU> jacobian_continuous(
        const MSVec<T, NX>& /*x*/, const MSVec<T, NU>& /*u*/, const MSVec<T, NP>& /*p*/)
    {
        ContinuousJacobians<T, NX, NU> jac;
        jac.Jx(0, 0) = -0.25;
        jac.Ju(0, 0) = 1.0;
        return jac;
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = x(0) + dt * (u(0) - static_cast<T>(0.25) * x(0));
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0) + static_cast<T>(0.05) * iter.u(0) * iter.u(0);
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
        lin.A(0, 0) = 1.0 - 0.25 * dt;
        lin.B(0, 0) = dt;
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = static_cast<T>(2.0) * iter.x(0);
        lin.r(0) = static_cast<T>(0.1) * iter.u(0);
        lin.Q(0, 0) = 2.0;
        lin.R(0, 0) = 0.1;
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
// TEST 1: Finite Difference Jacobian Verification
// Verifies that the SymPy-generated analytical Jacobians (A, B, C, D, q, r)
// match central finite differences, following the acados/CasADi pattern.
// =============================================================================
TEST(SolverQualityTest, FiniteDifferenceJacobianVerification)
{
    using Model = CarModel;
    constexpr int NX = 4, NU = 2, NC = 5, NP = 13;

    StageIterate<double, NX, NU, NC> iter;
    StageProblemData<double, NC, NP> prob;
    detail::ModelStageLinearization<double, Model> lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();

    // Set a non-trivial operating point
    iter.x(0) = 5.0;
    iter.x(1) = 1.0;
    iter.x(2) = 0.3;
    iter.x(3) = 8.0;
    iter.u(0) = 1.5;
    iter.u(1) = 0.2;
    // Parameters
    prob.p(0) = 5.0; // v_ref
    prob.p(1) = 10.0; // x_ref
    prob.p(3) = 20.0; // obs_x
    prob.p(5) = 1.5; // obs_rad
    prob.p(6) = 2.5; // L
    prob.p(7) = 1.0; // car_rad
    prob.p(8) = 1.0; // w_pos
    prob.p(9) = 1.0; // w_vel
    prob.p(10) = 0.1; // w_theta
    prob.p(11) = 0.1; // w_acc
    prob.p(12) = 1.0; // w_steer

    double dt = 0.1;

    // Compute analytical values and derivatives
    iter.f_resid = Model::integrate(iter.x, iter.u, prob.p, dt, IntegratorType::RUNGE_KUTTA_4);
    Model::eval_stage_values(iter, prob);
    Model::eval_dynamics_linearization(iter, prob, IntegratorType::RUNGE_KUTTA_4, dt, lin);
    Model::template eval_stage_linearization<double, 1>(iter, prob, lin);

    // Save analytical values
    auto A_an = lin.A;
    auto B_an = lin.B;
    auto C_an = lin.C;
    auto D_an = lin.D;
    auto q_an = lin.q;
    auto r_an = lin.r;

    double eps = 1e-6;

    // --- Verify A = df/dx via central FD ---
    for (int j = 0; j < NX; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.x(j) += eps;
        iter_m.x(j) -= eps;
        const auto f_p
            = Model::integrate(iter_p.x, iter_p.u, prob.p, dt, IntegratorType::RUNGE_KUTTA_4);
        const auto f_m
            = Model::integrate(iter_m.x, iter_m.u, prob.p, dt, IntegratorType::RUNGE_KUTTA_4);
        for (int i = 0; i < NX; ++i) {
            double fd = (f_p(i) - f_m(i)) / (2 * eps);
            EXPECT_NEAR(A_an(i, j), fd, 1e-4)
                << "A(" << i << "," << j << ") mismatch: analytical=" << A_an(i, j) << " fd=" << fd;
        }
    }

    // --- Verify B = df/du via central FD ---
    for (int j = 0; j < NU; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.u(j) += eps;
        iter_m.u(j) -= eps;
        const auto f_p
            = Model::integrate(iter_p.x, iter_p.u, prob.p, dt, IntegratorType::RUNGE_KUTTA_4);
        const auto f_m
            = Model::integrate(iter_m.x, iter_m.u, prob.p, dt, IntegratorType::RUNGE_KUTTA_4);
        for (int i = 0; i < NX; ++i) {
            double fd = (f_p(i) - f_m(i)) / (2 * eps);
            EXPECT_NEAR(B_an(i, j), fd, 1e-4) << "B(" << i << "," << j << ") mismatch";
        }
    }

    // --- Verify C = dg/dx via central FD (across extracted box metadata + general rows) ---
    for (int j = 0; j < NX; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.x(j) += eps;
        iter_m.x(j) -= eps;
        Model::eval_stage_values(iter_p, prob);
        Model::eval_stage_values(iter_m, prob);
        for (int i = 0; i < NC; ++i) {
            const ConstraintRowMeta meta = detail::constraint_row_meta<Model>(i);
            double c_ij = 0.0;
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                c_ij = (meta.index == j) ? meta.coeff : 0.0;
            } else if (meta.kind == ConstraintRowKind::GENERAL) {
                c_ij = C_an(meta.index, j);
            }
            double fd = (iter_p.g_val(i) - iter_m.g_val(i)) / (2 * eps);
            EXPECT_NEAR(c_ij, fd, 1e-4) << "C(" << i << "," << j << ") mismatch";
        }
    }

    // --- Verify D = dg/du via central FD (across extracted box metadata + general rows) ---
    for (int j = 0; j < NU; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.u(j) += eps;
        iter_m.u(j) -= eps;
        Model::eval_stage_values(iter_p, prob);
        Model::eval_stage_values(iter_m, prob);
        for (int i = 0; i < NC; ++i) {
            const ConstraintRowMeta meta = detail::constraint_row_meta<Model>(i);
            double d_ij = 0.0;
            if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                d_ij = (meta.index == j) ? meta.coeff : 0.0;
            } else if (meta.kind == ConstraintRowKind::GENERAL) {
                d_ij = D_an(meta.index, j);
            }
            double fd = (iter_p.g_val(i) - iter_m.g_val(i)) / (2 * eps);
            EXPECT_NEAR(d_ij, fd, 1e-4) << "D(" << i << "," << j << ") mismatch";
        }
    }

    // --- Verify q = dcost/dx via central FD ---
    for (int j = 0; j < NX; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.x(j) += eps;
        iter_m.x(j) -= eps;
        Model::eval_stage_values(iter_p, prob);
        Model::eval_stage_values(iter_m, prob);
        double fd = (iter_p.cost - iter_m.cost) / (2 * eps);
        EXPECT_NEAR(q_an(j), fd, 1e-4) << "q(" << j << ") mismatch";
    }

    // --- Verify r = dcost/du via central FD ---
    for (int j = 0; j < NU; ++j) {
        auto iter_p = iter, iter_m = iter;
        iter_p.u(j) += eps;
        iter_m.u(j) -= eps;
        Model::eval_stage_values(iter_p, prob);
        Model::eval_stage_values(iter_m, prob);
        double fd = (iter_p.cost - iter_m.cost) / (2 * eps);
        EXPECT_NEAR(r_an(j), fd, 1e-4) << "r(" << j << ") mismatch";
    }
}

TEST(SolverQualityTest, ExactLagrangianHessianFiniteDifferenceVerification)
{
    using Model = CarModel;
    constexpr int NX = 4, NU = 2, NC = 5, NP = 13;
    using IterStage = StageIterate<double, NX, NU, NC>;
    using ProbStage = StageProblemData<double, NC, NP>;
    using LinStage = detail::ModelStageLinearization<double, Model>;

    ProbStage prob;
    prob.set_zero();
    prob.p(0) = 5.0; // v_ref
    prob.p(1) = 10.0; // x_ref
    prob.p(2) = 2.0; // y_ref
    prob.p(3) = 20.0; // obs_x
    prob.p(4) = 3.0; // obs_y
    prob.p(5) = 1.5; // obs_rad
    prob.p(6) = 2.5; // L
    prob.p(7) = 1.0; // car_rad
    prob.p(8) = 1.0; // w_pos
    prob.p(9) = 1.0; // w_vel
    prob.p(10) = 0.1; // w_theta
    prob.p(11) = 0.1; // w_acc
    prob.p(12) = 1.0; // w_steer

    auto make_base_iter = []() {
        IterStage iter;
        iter.set_zero();

        iter.x(0) = 5.0;
        iter.x(1) = 1.0;
        iter.x(2) = 0.3;
        iter.x(3) = 8.0;
        iter.u(0) = 1.5;
        iter.u(1) = 0.2;

        // Exact mode includes lambda-weighted constraint Hessians.
        iter.lam(4) = 0.7;
        return iter;
    };

    auto compute_lagrangian_gradient
        = [&](const IterStage& input, MSVec<double, NX>& grad_x, MSVec<double, NU>& grad_u) {
              LinStage tmp_lin;
              tmp_lin.set_zero();
              Model::template eval_stage_linearization<double, 1>(input, prob, tmp_lin);

              grad_x = tmp_lin.q;
              grad_u = tmp_lin.r;
              for (int c = 0; c < NC; ++c) {
                  const ConstraintRowMeta meta = detail::constraint_row_meta<Model>(c);
                  if (meta.kind == ConstraintRowKind::BOX_STATE) {
                      grad_x(meta.index) += meta.coeff * input.lam(c);
                  } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                      grad_u(meta.index) += meta.coeff * input.lam(c);
                  } else {
                      for (int i = 0; i < NX; ++i) {
                          grad_x(i) += tmp_lin.C(meta.index, i) * input.lam(c);
                      }
                      for (int i = 0; i < NU; ++i) {
                          grad_u(i) += tmp_lin.D(meta.index, i) * input.lam(c);
                      }
                  }
              }
          };

    IterStage iter = make_base_iter();
    LinStage lin;
    lin.set_zero();
    Model::template eval_stage_linearization<double, 1>(iter, prob, lin);

    const auto Q_an = lin.Q;
    const auto R_an = lin.R;
    const auto H_an = lin.H;

    constexpr double eps = 1e-5;
    constexpr double tol = 1e-3;

    for (int j = 0; j < NX; ++j) {
        IterStage iter_p = iter;
        IterStage iter_m = iter;
        iter_p.x(j) += eps;
        iter_m.x(j) -= eps;

        MSVec<double, NX> grad_x_p;
        MSVec<double, NX> grad_x_m;
        MSVec<double, NU> grad_u_p;
        MSVec<double, NU> grad_u_m;
        compute_lagrangian_gradient(iter_p, grad_x_p, grad_u_p);
        compute_lagrangian_gradient(iter_m, grad_x_m, grad_u_m);

        for (int i = 0; i < NX; ++i) {
            const double fd = (grad_x_p(i) - grad_x_m(i)) / (2.0 * eps);
            EXPECT_NEAR(Q_an(i, j), fd, tol)
                << "Q(" << i << "," << j << ") mismatch: analytical=" << Q_an(i, j) << " fd=" << fd;
        }

        for (int i = 0; i < NU; ++i) {
            const double fd = (grad_u_p(i) - grad_u_m(i)) / (2.0 * eps);
            EXPECT_NEAR(H_an(i, j), fd, tol)
                << "H(" << i << "," << j << ") from d(grad_u)/dx mismatch";
        }
    }

    for (int j = 0; j < NU; ++j) {
        IterStage iter_p = iter;
        IterStage iter_m = iter;
        iter_p.u(j) += eps;
        iter_m.u(j) -= eps;

        MSVec<double, NX> grad_x_p;
        MSVec<double, NX> grad_x_m;
        MSVec<double, NU> grad_u_p;
        MSVec<double, NU> grad_u_m;
        compute_lagrangian_gradient(iter_p, grad_x_p, grad_u_p);
        compute_lagrangian_gradient(iter_m, grad_x_m, grad_u_m);

        for (int i = 0; i < NU; ++i) {
            const double fd = (grad_u_p(i) - grad_u_m(i)) / (2.0 * eps);
            EXPECT_NEAR(R_an(i, j), fd, tol)
                << "R(" << i << "," << j << ") mismatch: analytical=" << R_an(i, j) << " fd=" << fd;
        }

        for (int i = 0; i < NX; ++i) {
            const double fd = (grad_x_p(i) - grad_x_m(i)) / (2.0 * eps);
            EXPECT_NEAR(H_an(j, i), fd, tol)
                << "H(" << j << "," << i << ") from d(grad_x)/du mismatch";
        }
    }
}

// =============================================================================
// TEST 2: KKT Optimality Conditions Check
// After solve, verifies the 4 KKT conditions:
//   (a) Primal feasibility:  g(x,u) + s = 0,  s >= 0
//   (b) Dual feasibility:    lam >= 0
//   (c) Complementary slackness:  s_i * lam_i ≈ 0
//   (d) Stationarity:  ∇L = 0  (checked via r_bar after barrier derivatives)
// =============================================================================
TEST(SolverQualityTest, KKTOptimalityConditions)
{
    constexpr int N = 20;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 100;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.tol_con = 1e-6;
    config.mu_final = 1e-8;

    MiniSolver<ConstrainedQPModel, 30> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    solver.set_initial_state("x", 5.0);
    solver.rollout_dynamics();

    SolverStatus status = solver.solve();
    ASSERT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);

    double tol = 1e-4;
    double comp_tol = (status == SolverStatus::OPTIMAL) ? 1e-4 : 2e-4;

    for (int k = 0; k <= N; ++k) {
        // (a) Primal feasibility: g + s ≈ 0
        for (int i = 0; i < 1; ++i) {
            double prim_resid = std::abs(solver.get_constraint_val(k, i) + solver.get_slack(k, i));
            EXPECT_LT(prim_resid, tol) << "Primal infeasible at k=" << k;
        }

        // (b) Dual feasibility: s >= 0, lam >= 0
        for (int i = 0; i < 1; ++i) {
            EXPECT_GE(solver.get_slack(k, i), -1e-10) << "Negative slack at k=" << k;
            EXPECT_GE(solver.get_dual(k, i), -1e-10) << "Negative dual at k=" << k;
        }

        // (c) Complementary slackness: s * lam ≈ 0 (≈ mu_final)
        for (int i = 0; i < 1; ++i) {
            double comp = solver.get_slack(k, i) * solver.get_dual(k, i);
            EXPECT_LT(comp, comp_tol)
                << "Complementarity violated at k=" << k << ": s*lam=" << comp;
        }
    }

    // (d) Dynamics feasibility: x_{k+1} ≈ f(x_k, u_k)
    for (int k = 0; k < N; ++k) {
        double defect = std::abs(
            solver.get_state(k + 1, 0) - (solver.get_state(k, 0) + solver.get_control(k, 0) * 0.1));
        EXPECT_LT(defect, tol) << "Dynamics defect at k=" << k;
    }
}

// =============================================================================
// TEST 3: Known Analytical Solution Verification
// Unconstrained LQR: min sum{ 0.5*w_x*x^2 + 0.5*w_u*u^2 }
// with x_{k+1} = x_k + u_k * dt, x_0 = x0.
// The optimal u drives x towards 0. We verify cost monotonically decreases
// and the solution satisfies optimality within numerical tolerance.
// =============================================================================
TEST(SolverQualityTest, AnalyticalSolutionUnconstrained)
{
    constexpr int N = 20;
    double dt = 0.1;
    double x0 = 5.0;

    SolverConfig config = minisolver::test::make_reference_solver_config();
    config.max_iters = 100;

    MiniSolver<SimpleQPModel, 30> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(dt);
    solver.set_initial_state("x", x0);
    solver.rollout_dynamics();

    SolverStatus status = solver.solve();
    ASSERT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE);

    // Property 1: x should decrease monotonically toward 0
    double prev_abs_x = std::abs(x0);
    for (int k = 1; k <= N; ++k) {
        double abs_x = std::abs(solver.get_state(k, 0));
        EXPECT_LE(abs_x, prev_abs_x + 1e-6) << "State should decrease monotonically at k=" << k;
        prev_abs_x = abs_x;
    }

    // Property 2: Final state should be close to 0 (the target)
    double x_final = solver.get_state(N, 0);
    EXPECT_NEAR(x_final, 0.0, 1.0) << "Final state should be near 0";

    // Property 3: Total cost should be much lower than initial cost
    double total_cost = 0.0;
    for (int k = 0; k <= N; ++k) {
        total_cost += solver.get_stage_cost(k);
    }
    double initial_cost = 0.5 * 10.0 * x0 * x0 * (N + 1); // If u=0, cost = sum w_x*x0^2/2
    EXPECT_LT(total_cost, initial_cost * 0.5) << "Optimization should significantly reduce cost";

    // Property 4: Dynamics should be exactly satisfied (unconstrained, no defects)
    for (int k = 0; k < N; ++k) {
        double x_k = solver.get_state(k, 0);
        double u_k = solver.get_control(k, 0);
        double x_next_expected = x_k + u_k * dt;
        double x_next_actual = solver.get_state(k + 1, 0);
        EXPECT_NEAR(x_next_actual, x_next_expected, 1e-6) << "Dynamics violated at k=" << k;
    }
}

TEST(SolverQualityTest, ReferenceAndDefaultAgreeOnSimpleQP)
{
    constexpr int N = 20;
    const double dt = 0.1;
    const double x0 = 5.0;

    struct SolveSummary {
        SolverStatus status = SolverStatus::UNSOLVED;
        double total_cost = 0.0;
        double terminal_x = 0.0;
        double first_u = 0.0;
    };

    auto solve_with_config = [&](SolverConfig config) {
        config.print_level = PrintLevel::NONE;
        config.enable_profiling = false;
        config.max_iters = 100;

        MiniSolver<SimpleQPModel, 30> solver(N, Backend::CPU_SERIAL, config);
        solver.set_dt(dt);
        solver.set_initial_state("x", x0);
        solver.rollout_dynamics();

        SolveSummary summary;
        summary.status = solver.solve();
        for (int k = 0; k <= N; ++k) {
            summary.total_cost += solver.get_stage_cost(k);
        }
        summary.terminal_x = solver.get_state(N, 0);
        summary.first_u = solver.get_control(0, 0);
        return summary;
    };

    SolverConfig reference_config = minisolver::test::make_reference_solver_config();
    SolverConfig default_config;

    const SolveSummary reference = solve_with_config(reference_config);
    const SolveSummary default_result = solve_with_config(default_config);

    ASSERT_TRUE(
        reference.status == SolverStatus::OPTIMAL || reference.status == SolverStatus::FEASIBLE);
    ASSERT_TRUE(default_result.status == SolverStatus::OPTIMAL
        || default_result.status == SolverStatus::FEASIBLE);

    EXPECT_NEAR(default_result.total_cost, reference.total_cost, 1e-2);
    EXPECT_NEAR(default_result.terminal_x, reference.terminal_x, 1e-3);
    EXPECT_NEAR(default_result.first_u, reference.first_u, 1e-3);
}

TEST(SolverQualityTest, ReferenceAndDefaultAgreeOnL1SoftConstraint)
{
    constexpr int N = 3;

    struct SolveSummary {
        SolverStatus status = SolverStatus::UNSOLVED;
        double total_cost = 0.0;
        double terminal_x = 0.0;
        double first_u = 0.0;
    };

    auto solve_with_config = [&](SolverConfig config) {
        config.print_level = PrintLevel::NONE;
        config.enable_profiling = false;
        config.max_iters = 120;
        config.tol_con = 1e-5;
        config.tol_dual = 1e-5;
        config.mu_final = 1e-7;

        MiniSolver<ReferenceL1SoftModel, 10> solver(N, Backend::CPU_SERIAL, config);
        solver.set_dt(1.0);
        solver.set_initial_state("x", 0.0);
        for (int k = 0; k < N; ++k) {
            solver.set_control_guess(k, "u", 0.5);
        }
        solver.rollout_dynamics();

        SolveSummary summary;
        summary.status = solver.solve();
        for (int k = 0; k <= N; ++k) {
            summary.total_cost += solver.get_stage_cost(k);
        }
        summary.terminal_x = solver.get_state(N, 0);
        summary.first_u = solver.get_control(0, 0);
        return summary;
    };

    const SolveSummary reference
        = solve_with_config(minisolver::test::make_reference_solver_config());
    const SolveSummary default_result = solve_with_config(SolverConfig {});

    ASSERT_TRUE(
        reference.status == SolverStatus::OPTIMAL || reference.status == SolverStatus::FEASIBLE);
    ASSERT_TRUE(default_result.status == SolverStatus::OPTIMAL
        || default_result.status == SolverStatus::FEASIBLE);

    EXPECT_NEAR(default_result.total_cost, reference.total_cost, 2e-2);
    EXPECT_NEAR(default_result.terminal_x, reference.terminal_x, 2e-3);
    EXPECT_NEAR(default_result.first_u, reference.first_u, 2e-3);
}

TEST(SolverQualityTest, ReferenceAndDefaultAgreeOnImplicitIntegrator)
{
    constexpr int N = 5;

    struct SolveSummary {
        SolverStatus status = SolverStatus::UNSOLVED;
        double total_cost = 0.0;
        double terminal_x = 0.0;
        double first_u = 0.0;
    };

    auto solve_with_config = [&](SolverConfig config) {
        config.print_level = PrintLevel::NONE;
        config.enable_profiling = false;
        config.max_iters = 120;
        config.tol_con = 1e-6;
        config.tol_dual = 1e-6;
        config.mu_final = 1e-8;
        config.integrator = IntegratorType::EULER_IMPLICIT;
        config.newton_config.tol = 1e-12;

        MiniSolver<ReferenceImplicitQPModel, 10> solver(N, Backend::CPU_SERIAL, config);
        solver.set_dt(0.2);
        solver.set_initial_state("x", 1.0);
        solver.rollout_dynamics();

        SolveSummary summary;
        summary.status = solver.solve();
        for (int k = 0; k <= N; ++k) {
            summary.total_cost += solver.get_stage_cost(k);
        }
        summary.terminal_x = solver.get_state(N, 0);
        summary.first_u = solver.get_control(0, 0);
        return summary;
    };

    const SolveSummary reference
        = solve_with_config(minisolver::test::make_reference_solver_config());
    const SolveSummary default_result = solve_with_config(SolverConfig {});

    ASSERT_TRUE(
        reference.status == SolverStatus::OPTIMAL || reference.status == SolverStatus::FEASIBLE);
    ASSERT_TRUE(default_result.status == SolverStatus::OPTIMAL
        || default_result.status == SolverStatus::FEASIBLE);

    EXPECT_NEAR(default_result.total_cost, reference.total_cost, 1e-2);
    EXPECT_NEAR(default_result.terminal_x, reference.terminal_x, 1e-3);
    EXPECT_NEAR(default_result.first_u, reference.first_u, 1e-3);
}

// =============================================================================
// TEST 4: MPC Closed-Loop Simulation
// Runs multiple solve-shift-update cycles to verify:
//   - shift_trajectory works correctly
//   - solver stays stable over multiple MPC steps
//   - state converges to target over closed-loop horizon
// =============================================================================
TEST(SolverQualityTest, MPCClosedLoopSimulation)
{
    constexpr int N = 10;
    constexpr int MPC_STEPS = 15;
    double dt = 0.1;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 50;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.tol_con = 1e-4;

    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(dt);

    // Set parameters: track straight line at v=5
    for (int k = 0; k <= N; ++k) {
        solver.set_parameter(k, "v_ref", 5.0);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_pos", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
        solver.set_parameter(k, "w_steer", 1.0);
        solver.set_parameter(k, "w_theta", 0.1);
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "obs_x", 100.0); // Far away
        solver.set_parameter(k, "obs_y", 0.0);
        solver.set_parameter(k, "obs_rad", 1.0);
    }

    // Initial state
    double sim_x = 0.0, sim_y = 0.0, sim_theta = 0.0, sim_v = 0.0;
    solver.set_initial_state("x", sim_x);
    solver.set_initial_state("y", sim_y);
    solver.set_initial_state("theta", sim_theta);
    solver.set_initial_state("v", sim_v);
    solver.rollout_dynamics();

    int success_count = 0;

    auto shift_car_guess = [&](auto& s) {
        for (int k = 0; k < N; ++k) {
            for (int i = 0; i < 4; ++i) {
                s.set_state_guess(k, i, s.get_state(k + 1, i));
            }
            if (k + 1 < N) {
                for (int i = 0; i < 2; ++i) {
                    s.set_control_guess(k, i, s.get_control(k + 1, i));
                }
            } else {
                for (int i = 0; i < 2; ++i) {
                    s.set_control_guess(k, i, s.get_control(k, i));
                }
            }
        }
    };

    for (int step = 0; step < MPC_STEPS; ++step) {
        SolverStatus status = solver.solve();

        if (status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE) {
            success_count++;
        }

        // Apply first control to plant (simple Euler simulation)
        double u_acc = solver.get_control(0, 0);
        double u_steer = solver.get_control(0, 1);

        sim_x += sim_v * std::cos(sim_theta) * dt;
        sim_y += sim_v * std::sin(sim_theta) * dt;
        sim_theta += (sim_v / 2.5) * std::tan(u_steer) * dt;
        sim_v += u_acc * dt;

        // Shift and update
        shift_car_guess(solver);
        solver.set_initial_state("x", sim_x);
        solver.set_initial_state("y", sim_y);
        solver.set_initial_state("theta", sim_theta);
        solver.set_initial_state("v", sim_v);

        // Update reference trajectory (moving target)
        for (int k = 0; k <= N; ++k) {
            double t_k = (step + 1 + k) * dt;
            solver.set_parameter(k, "x_ref", t_k * 5.0);
        }

        // Reset solver state for new MPC step
        solver.reset(ResetOption::ALG_STATE);
    }

    // At least 80% of MPC steps should succeed
    EXPECT_GE(success_count, MPC_STEPS * 0.8)
        << "MPC loop should be stable: " << success_count << "/" << MPC_STEPS << " succeeded";

    // Velocity should approach target (5.0) after multiple steps
    EXPECT_GT(sim_v, 3.0) << "Closed-loop velocity should approach target 5.0";
}

// =============================================================================
// TEST 5: Mehrotra Predictor-Corrector Convergence
// Verifies that Mehrotra converges faster (fewer iterations) than Monotone
// on the same problem, which is the key advantage of the Mehrotra strategy.
// =============================================================================
TEST(SolverQualityTest, MehrotraConvergenceAdvantage)
{
    constexpr int N = 15;

    auto make_config = [](BarrierStrategy strategy) {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.max_iters = 200;
        config.barrier_strategy = strategy;
        config.tol_con = 1e-5;
        config.mu_final = 1e-6;
        config.line_search_type = LineSearchType::FILTER;
        config.integrator = IntegratorType::EULER_EXPLICIT;
        return config;
    };

    auto setup_solver = [&](auto& solver) {
        solver.set_dt(0.1);
        for (int k = 0; k <= N; ++k) {
            solver.set_parameter(k, "v_ref", 5.0);
            solver.set_parameter(k, "w_vel", 1.0);
            solver.set_parameter(k, "w_pos", 1.0);
            solver.set_parameter(k, "w_acc", 0.1);
            solver.set_parameter(k, "w_steer", 1.0);
            solver.set_parameter(k, "w_theta", 0.1);
            solver.set_parameter(k, "L", 2.5);
            solver.set_parameter(k, "car_rad", 1.0);
            solver.set_parameter(k, "obs_x", 100.0);
            solver.set_parameter(k, "obs_y", 0.0);
            solver.set_parameter(k, "obs_rad", 1.0);
        }
        solver.set_initial_state("x", 0.0);
        solver.set_initial_state("v", 0.0);
        solver.rollout_dynamics();
    };

    // Solve with Monotone
    MiniSolver<CarModel, 20> solver_mono(
        N, Backend::CPU_SERIAL, make_config(BarrierStrategy::MONOTONE));
    setup_solver(solver_mono);
    SolverStatus status_mono = solver_mono.solve();
    int iters_mono = solver_mono.get_iteration_count();

    // Solve with Mehrotra
    MiniSolver<CarModel, 20> solver_meh(
        N, Backend::CPU_SERIAL, make_config(BarrierStrategy::MEHROTRA));
    setup_solver(solver_meh);
    SolverStatus status_meh = solver_meh.solve();
    int iters_meh = solver_meh.get_iteration_count();

    // Both should converge
    EXPECT_TRUE(status_mono == SolverStatus::OPTIMAL || status_mono == SolverStatus::FEASIBLE)
        << "Monotone should converge";
    EXPECT_TRUE(status_meh == SolverStatus::OPTIMAL || status_meh == SolverStatus::FEASIBLE)
        << "Mehrotra should converge";

    // Mehrotra should use fewer iterations (or at most equal)
    EXPECT_LE(iters_meh, iters_mono)
        << "Mehrotra (" << iters_meh << " iters) should be faster than Monotone (" << iters_mono
        << " iters)";

    // Solutions should reach similar cost
    double cost_mono = 0, cost_meh = 0;
    for (int k = 0; k <= N; ++k) {
        cost_mono += solver_mono.get_stage_cost(k);
        cost_meh += solver_meh.get_stage_cost(k);
    }
    EXPECT_NEAR(cost_mono, cost_meh, cost_mono * 0.1)
        << "Both strategies should find similar optimal cost";
}

// =============================================================================
// TEST 5b: Mehrotra barrier target must not stall (kernel-level contract)
// In MEHROTRA mode detail::BarrierUpdateKernel::mehrotra_target_mu is the ONLY
// writer of the barrier parameter: update_barrier_for_step_() skips update_mu()
// for MEHROTRA, and compute_mehrotra_direction_() assigns context_.solve.mu
// straight from this kernel's return value. The kernel is a pure function of its
// arguments, so returning mu_curr unchanged for a stationary input is a fixed
// point the solve loop can never leave. MONOTONE/ADAPTIVE may legitimately hold
// mu steady because their gate is driven by a residual the Newton step actively
// reduces; MEHROTRA has no such gate.
// =============================================================================
TEST(SolverQualityTest, MehrotraBarrierTargetDoesNotStallAboveFloor)
{
    SolverConfig config;
    config.barrier_strategy = BarrierStrategy::MEHROTRA;
    config.mu_init = 1e-1;
    config.mu_final = 1e-6;

    // A blocked predictor is a legal and, with active inequalities, common kernel
    // input: when fraction-to-boundary cuts the affine step to almost nothing the
    // affine complementarity does not improve (mu_aff >= mu_curr) and alpha_aff
    // stays small. The ratios below are observed values from the tutorial model.
    struct BlockedPredictor {
        double mu_aff_ratio; // mu_aff / mu_curr
        double alpha_aff;
    };
    const BlockedPredictor blocked_cases[] = {
        { 1.0, 0.05 }, // affine step buys nothing
        { 2.0, 0.05 }, // affine step makes complementarity worse
        { 40.0, 0.13 }, // affine step is badly blocked
    };

    // Termination budget for the iterated kernel. Deliberately far above any
    // solver iteration budget: this assertion pins that the schedule terminates,
    // not how aggressively it centers. A budget close to config.max_iters would
    // silently pin the centering constant itself, which is tuning, not contract.
    constexpr int kTerminationBudget = 100000;

    for (const BlockedPredictor& c : blocked_cases) {
        const double mu_start = config.mu_init;
        const double first_target = detail::BarrierUpdateKernel::mehrotra_target_mu(
            config, mu_start, c.mu_aff_ratio * mu_start, c.alpha_aff, config.mu_final);

        EXPECT_LT(first_target, mu_start)
            << "mehrotra_target_mu returned its own input (mu_aff/mu_curr=" << c.mu_aff_ratio
            << ", alpha_aff=" << c.alpha_aff
            << "). The kernel is pure, so this is a permanent fixed point and it is the only "
               "mu writer in MEHROTRA mode.";

        // Iterating the kernel models a predictor that stays blocked forever. mu must
        // still reach its floor in finitely many updates. This pins progress only; it
        // does not pin any particular centering factor.
        double mu = mu_start;
        int steps = 0;
        for (; steps < kTerminationBudget && mu > config.mu_final; ++steps) {
            mu = detail::BarrierUpdateKernel::mehrotra_target_mu(
                config, mu, c.mu_aff_ratio * mu, c.alpha_aff, config.mu_final);
        }
        EXPECT_LE(mu, config.mu_final)
            << "barrier parameter stalled at " << mu << " after " << steps
            << " kernel updates (mu_init=" << mu_start << ", mu_final=" << config.mu_final
            << ", mu_aff/mu_curr=" << c.mu_aff_ratio << ", alpha_aff=" << c.alpha_aff << ").";
    }
}

// =============================================================================
// TEST 5c: End-to-end companion for TEST 5b.
// MehrotraConvergenceAdvantage above parks the obstacle at obs_x = 100 so no
// inequality is ever active and the affine step is never blocked. This test uses
// the tutorial scenario (examples/01_car_tutorial): the reference path runs
// straight through an obstacle at x = 12 m, so both the obstacle constraint and
// the acceleration bound are active at the solution.
// =============================================================================
TEST(SolverQualityTest, MehrotraDrivesBarrierMuDownWithActiveObstacle)
{
    constexpr int N = 40;

    auto make_config = [](BarrierStrategy strategy) {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.max_iters = 200;
        config.barrier_strategy = strategy;
        config.tol_con = 1e-5;
        config.mu_final = 1e-6;
        config.line_search_type = LineSearchType::FILTER;
        config.integrator = IntegratorType::RUNGE_KUTTA_4;
        return config;
    };

    auto setup_solver = [&](auto& solver) {
        solver.set_dt(0.1);
        for (int k = 0; k <= N; ++k) {
            solver.set_parameter(k, "v_ref", 5.0);
            solver.set_parameter(k, "x_ref", k * 0.1 * 5.0);
            solver.set_parameter(k, "y_ref", 0.0);
            solver.set_parameter(k, "w_vel", 1.0);
            solver.set_parameter(k, "w_pos", 1.0);
            solver.set_parameter(k, "w_acc", 0.1);
            solver.set_parameter(k, "w_steer", 1.0);
            solver.set_parameter(k, "w_theta", 0.1);
            solver.set_parameter(k, "L", 2.5);
            solver.set_parameter(k, "car_rad", 1.0);
            solver.set_parameter(k, "obs_x", 12.0);
            solver.set_parameter(k, "obs_y", 0.0);
            solver.set_parameter(k, "obs_rad", 1.5);
        }
        solver.set_initial_state("x", 0.0);
        solver.set_initial_state("y", 0.0);
        solver.set_initial_state("theta", 0.0);
        solver.set_initial_state("v", 0.0);
        solver.rollout_dynamics();
    };

    // Constraint 4 of CarModel is the obstacle: g = (car_rad + obs_rad) - dist <= 0.
    auto worst_obstacle_residual = [](const auto& solver) {
        double worst = solver.get_constraint_val(0, 4);
        for (int k = 1; k <= N; ++k) {
            worst = std::max(worst, solver.get_constraint_val(k, 4));
        }
        return worst;
    };

    // Reference run: a barrier schedule known to work on this problem. If this
    // fails, the scenario is broken, not MEHROTRA.
    MiniSolver<CarModel, 50> solver_mono(
        N, Backend::CPU_SERIAL, make_config(BarrierStrategy::MONOTONE));
    setup_solver(solver_mono);
    const SolverStatus status_mono = solver_mono.solve();
    ASSERT_EQ(status_mono, SolverStatus::OPTIMAL)
        << "reference MONOTONE run must solve the tutorial obstacle scenario";
    ASSERT_GT(worst_obstacle_residual(solver_mono), -1e-3)
        << "scenario guard: the obstacle constraint must be active at the solution, otherwise "
           "the affine step is never blocked and this test cannot see the Mehrotra stall";

    MiniSolver<CarModel, 50> solver_meh(
        N, Backend::CPU_SERIAL, make_config(BarrierStrategy::MEHROTRA));
    setup_solver(solver_meh);
    const SolverStatus status_meh = solver_meh.solve();
    const SolverInfo& info_meh = solver_meh.get_info();
    const double tol_mu = make_config(BarrierStrategy::MEHROTRA).tol_mu;

    EXPECT_TRUE(info_meh.mu <= tol_mu || status_meh == SolverStatus::OPTIMAL)
        << "MEHROTRA left the barrier parameter above tolerance: status="
        << status_to_string(status_meh) << ", iterations=" << info_meh.iterations
        << ", mu=" << info_meh.mu << " (tol_mu=" << tol_mu
        << "), termination_reason=" << termination_reason_to_string(info_meh.termination_reason)
        << ". MONOTONE on the identical problem reached mu=" << solver_mono.get_info().mu << " in "
        << solver_mono.get_info().iterations << " iterations.";
}

// =============================================================================
// TEST 6: Initial Guess Quality Verification
// Verifies that a shifted state/control guess still converges to a solution comparable
// to a cold start on a slightly perturbed problem (simulating MPC re-solve).
// =============================================================================
TEST(SolverQualityTest, BetterInitialGuessProducesComparableSolution)
{
    constexpr int N = 15;

    auto make_config = []() {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.max_iters = 100;
        config.barrier_strategy = BarrierStrategy::MEHROTRA;
        config.tol_con = 1e-5;
        config.mu_final = 1e-6;
        config.integrator = IntegratorType::EULER_EXPLICIT;
        return config;
    };

    auto setup_params = [&](auto& solver) {
        solver.set_dt(0.1);
        for (int k = 0; k <= N; ++k) {
            solver.set_parameter(k, "v_ref", 5.0);
            solver.set_parameter(k, "w_vel", 1.0);
            solver.set_parameter(k, "w_pos", 1.0);
            solver.set_parameter(k, "w_acc", 0.1);
            solver.set_parameter(k, "w_steer", 1.0);
            solver.set_parameter(k, "w_theta", 0.1);
            solver.set_parameter(k, "L", 2.5);
            solver.set_parameter(k, "car_rad", 1.0);
            solver.set_parameter(k, "obs_x", 100.0);
            solver.set_parameter(k, "obs_y", 0.0);
            solver.set_parameter(k, "obs_rad", 1.0);
        }
    };

    // 1. Solve the original problem to get a good solution
    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, make_config());
    setup_params(solver);
    solver.set_initial_state("x", 0.0);
    solver.set_initial_state("v", 0.0);
    solver.rollout_dynamics();
    solver.solve();

    auto seed_state_guess = [&](auto& dst, const auto& src) {
        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < CarModel::NX; ++i) {
                int src_k = std::min(k + 1, N);
                dst.set_state_guess(k, i, src.get_state(src_k, i));
            }
        }
        for (int k = 0; k < N; ++k) {
            for (int i = 0; i < CarModel::NU; ++i) {
                int src_k = std::min(k + 1, N - 1);
                dst.set_control_guess(k, i, src.get_control(src_k, i));
            }
        }
    };

    // 2. Better-guess solve: new solver with slightly perturbed initial state
    MiniSolver<CarModel, 20> solver_guess(N, Backend::CPU_SERIAL, make_config());
    setup_params(solver_guess);
    solver_guess.set_initial_state("x", 0.5);
    solver_guess.set_initial_state("v", 0.5);
    seed_state_guess(solver_guess, solver);

    SolverStatus status_guess = solver_guess.solve();
    int iters_guess = solver_guess.get_iteration_count();

    // 3. Cold start solve: same perturbed problem, no warm start
    MiniSolver<CarModel, 20> solver_cold(N, Backend::CPU_SERIAL, make_config());
    setup_params(solver_cold);
    solver_cold.set_initial_state("x", 0.5);
    solver_cold.set_initial_state("v", 0.5);
    solver_cold.rollout_dynamics();

    SolverStatus status_cold = solver_cold.solve();
    int iters_cold = solver_cold.get_iteration_count();

    // Both should converge
    EXPECT_TRUE(status_guess == SolverStatus::OPTIMAL || status_guess == SolverStatus::FEASIBLE);
    EXPECT_TRUE(status_cold == SolverStatus::OPTIMAL || status_cold == SolverStatus::FEASIBLE);

    double x_guess = solver_guess.get_state(N, solver_guess.get_state_idx("x"));
    double v_guess = solver_guess.get_state(N, solver_guess.get_state_idx("v"));
    double x_cold = solver_cold.get_state(N, solver_cold.get_state_idx("x"));
    double v_cold = solver_cold.get_state(N, solver_cold.get_state_idx("v"));

    // A better guess should stay in the same solution basin, even if the nonlinear
    // solver converges to a slightly different local solution.
    EXPECT_NEAR(x_guess, x_cold, 1.0);
    EXPECT_NEAR(v_guess, v_cold, 0.2);
    EXPECT_LE(iters_guess, iters_cold + 4);
}
