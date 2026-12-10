#pragma once
#include "minisolver/core/error_policy.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/integrator/numerical_jacobian.h"
#include "minisolver/matrix/matrix_defs.h"
#include <array>
#include <cmath>
#include <cstdint>

namespace minisolver {

struct BicycleExtModel {
    // --- Constants ---
    static const int NX=6;
    static const int NU=2;
    static const int NC=10;
    static const int NC_BOX=10;
    static const int NC_GEN=0;
    static const int NP=15;

    static constexpr std::uint64_t model_fingerprint = 0xfdc9eba037df0f4full;

    static constexpr IntegratorType generated_integrator = IntegratorType::RUNGE_KUTTA_4;

    static constexpr std::array<bool, NC> constraint_has_l1 = {false, false, false, false, false, false, false, false, false, false};
    static constexpr std::array<bool, NC> constraint_has_l2 = {false, false, false, false, false, false, false, false, false, false};
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;
    static constexpr std::array<ConstraintRowMeta, NC> constraint_row_meta = {{
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 4, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 4, -1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 5, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 5, -1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 3, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_STATE, 3, -1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 1, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 1, -1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 0, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 0, -1.0}
    }};


    // --- Name Arrays ---
    static constexpr std::array<const char*, NX> state_names = {
        "x",
        "y",
        "theta",
        "kappa",
        "v",
        "a",
    };

    static constexpr std::array<const char*, NU> control_names = {
        "dkappa",
        "jerk",
    };

    static constexpr std::array<const char*, NP> param_names = {
        "v_ref",
        "x_ref",
        "y_ref",
        "obs_x",
        "obs_y",
        "obs_rad",
        "L",
        "car_rad",
        "w_pos",
        "w_vel",
        "w_theta",
        "w_kappa",
        "w_a",
        "w_dkappa",
        "w_jerk",
    };


    // --- Continuous Dynamics ---
    template<typename T>
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
        T theta = x_in(2);
        T kappa = x_in(3);
        T v = x_in(4);
        T a = x_in(5);
        T dkappa = u_in(0);
        T jerk = u_in(1);
        (void)p_in;

        MSVec<T, NX> xdot;
        xdot(0) = v*cos(theta);
        xdot(1) = v*sin(theta);
        xdot(2) = kappa*v;
        xdot(3) = dkappa;
        xdot(4) = a;
        xdot(5) = jerk;
        return xdot;

    }

    // --- Continuous Dynamics Jacobians (for implicit integrators) ---
    template<typename T>
    static ContinuousJacobians<T, NX, NU> jacobian_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
        T theta = x_in(2);
        T kappa = x_in(3);
        T v = x_in(4);
        (void)u_in;
        (void)p_in;

        ContinuousJacobians<T, NX, NU> jac;
        T tmp_jc0 = sin(theta);
        T tmp_jc1 = cos(theta);

        // Clear continuous Jacobian packets; nonzero entries are assigned below.
        jac.Jx.setZero();
        jac.Ju.setZero();

        // Jx = df/dx
        jac.Jx(0,2) = -tmp_jc0*v;
        jac.Jx(0,4) = tmp_jc1;
        jac.Jx(1,2) = tmp_jc1*v;
        jac.Jx(1,4) = tmp_jc0;
        jac.Jx(2,3) = v;
        jac.Jx(2,4) = kappa;
        jac.Jx(4,5) = 1;

        // Ju = df/du
        jac.Ju(3,0) = 1;
        jac.Ju(5,1) = 1;

        return jac;

    }

    // --- Standalone Integrator Interface ---
    template<typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in,
        double dt,
        IntegratorType type)
    {
        switch(type) {
            case IntegratorType::EULER_EXPLICIT:
                return x_in + dynamics_continuous(x_in, u_in, p_in) * dt;

            case IntegratorType::RUNGE_KUTTA_2:
            {
               auto k1 = dynamics_continuous(x_in, u_in, p_in);
               auto k2 = dynamics_continuous<T>(x_in + k1 * (0.5 * dt), u_in, p_in);
               return x_in + k2 * dt;
            }

            case IntegratorType::EULER_IMPLICIT:
            case IntegratorType::GAUSS_LEGENDRE_2:
            case IntegratorType::GAUSS_LEGENDRE_4:
                detail::reject_invalid_argument(
                    "Implicit integrators require minisolver::detail::dispatch_integrate");

            case IntegratorType::RUNGE_KUTTA_4:
            {
               auto k1 = dynamics_continuous(x_in, u_in, p_in);
               auto k2 = dynamics_continuous<T>(x_in + k1 * (0.5 * dt), u_in, p_in);
               auto k3 = dynamics_continuous<T>(x_in + k2 * (0.5 * dt), u_in, p_in);
               auto k4 = dynamics_continuous<T>(x_in + k3 * dt, u_in, p_in);
               return x_in + (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
            }

            case IntegratorType::DISCRETE:
                detail::reject_invalid_argument(
                    "DISCRETE integrator requires Next(state) dynamics");
        }
        detail::reject_invalid_argument("Unsupported integrator type");

    }

    // --- Update Soft Constraint Weights ---
    template<typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& ms_prob) {
        (void)ms_prob;
    }


    // --- 1. Value-Only Evaluation (Stage & Terminal) ---
    template<typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob)
    {
        (void)ms_prob;
        T x = ms_iter.x(0);
        T y = ms_iter.x(1);
        T theta = ms_iter.x(2);
        T kappa = ms_iter.x(3);
        T v = ms_iter.x(4);
        T a = ms_iter.x(5);
        T dkappa = ms_iter.u(0);
        T jerk = ms_iter.u(1);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_kappa = ms_prob.p(11);
        T w_a = ms_prob.p(12);
        T w_dkappa = ms_prob.p(13);
        T w_jerk = ms_prob.p(14);

        ms_iter.cost_unscaled = pow(a, 2)*w_a + pow(dkappa, 2)*w_dkappa + pow(jerk, 2)*w_jerk + pow(kappa, 2)*w_kappa + pow(theta, 2)*w_theta + w_pos*(pow(x - x_ref, 2) + pow(y - y_ref, 2)) + w_vel*pow(v - v_ref, 2);
        ms_iter.cost = ms_iter.cost_unscaled;

        // g_unscaled
        ms_iter.g_unscaled(0,0) = v - 15.0;
        ms_iter.g_unscaled(1,0) = -v;
        ms_iter.g_unscaled(2,0) = a - 5.0;
        ms_iter.g_unscaled(3,0) = -a - 5.0;
        ms_iter.g_unscaled(4,0) = kappa - 0.5;
        ms_iter.g_unscaled(5,0) = -kappa - 0.5;
        ms_iter.g_unscaled(6,0) = jerk - 50.0;
        ms_iter.g_unscaled(7,0) = -jerk - 50.0;
        ms_iter.g_unscaled(8,0) = dkappa - 2.0;
        ms_iter.g_unscaled(9,0) = -dkappa - 2.0;
        ms_iter.g_true = ms_iter.g_unscaled;
        ms_iter.g_val = ms_iter.g_unscaled;

    }

    template<typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob)
    {
        (void)ms_prob;
        T x = ms_iter.x(0);
        T y = ms_iter.x(1);
        T theta = ms_iter.x(2);
        T kappa = ms_iter.x(3);
        T v = ms_iter.x(4);
        T a = ms_iter.x(5);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_kappa = ms_prob.p(11);
        T w_a = ms_prob.p(12);

        ms_iter.cost_unscaled = pow(a, 2)*w_a + pow(kappa, 2)*w_kappa + pow(theta, 2)*w_theta + w_pos*(pow(x - x_ref, 2) + pow(y - y_ref, 2)) + w_vel*pow(v - v_ref, 2);
        ms_iter.cost = ms_iter.cost_unscaled;

        // g_unscaled
        ms_iter.g_unscaled(0,0) = v - 15.0;
        ms_iter.g_unscaled(1,0) = -v;
        ms_iter.g_unscaled(2,0) = a - 5.0;
        ms_iter.g_unscaled(3,0) = -a - 5.0;
        ms_iter.g_unscaled(4,0) = kappa - 0.5;
        ms_iter.g_unscaled(5,0) = -kappa - 0.5;
        ms_iter.g_unscaled(6,0) = -50.0;
        ms_iter.g_unscaled(7,0) = -50.0;
        ms_iter.g_unscaled(8,0) = -2.0;
        ms_iter.g_unscaled(9,0) = -2.0;
        ms_iter.g_true = ms_iter.g_unscaled;
        ms_iter.g_val = ms_iter.g_unscaled;
        ms_iter.f_resid.setZero();

    }

    // --- 1.5 SOC Trial Constraint Residuals ---
    template<typename T>
    static void compute_soc_constraints(
        const StageIterate<T, NX, NU, NC>& ms_active,
        const StageProblemData<T, NC, NP>& ms_prob,
        StageIterate<T, NX, NU, NC>& ms_trial)
    {
        eval_stage_values<T>(ms_trial, ms_prob);
        (void)ms_active;

    }

    // --- 2. Discrete Dynamics Linearization & Combined Evaluation (f_resid, A, B) ---
    template<typename T, bool WriteResidual>
    static void eval_dynamics_impl(
        const StageIterate<T, NX, NU, NC>& ms_iter,
        StageIterate<T, NX, NU, NC>* ms_out_iter,
        const StageProblemData<T, NC, NP>& ms_prob,
        IntegratorType type,
        double dt,
        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)
    {
        (void)ms_out_iter;
        (void)ms_iter;
        (void)ms_prob;
        (void)ms_lin;
        (void)dt;
        T x = ms_iter.x(0);
        T y = ms_iter.x(1);
        T theta = ms_iter.x(2);
        T kappa = ms_iter.x(3);
        T v = ms_iter.x(4);
        T a = ms_iter.x(5);
        T dkappa = ms_iter.u(0);
        T jerk = ms_iter.u(1);

        switch(type) {
            case IntegratorType::EULER_EXPLICIT:
            {
                T tmp_d0 = dt*cos(theta);
                T tmp_d1 = tmp_d0*v;
                T tmp_d2 = dt*sin(theta);
                T tmp_d3 = tmp_d2*v;
                T tmp_d4 = dt*v;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d1 + x;
                    ms_out_iter->f_resid(1) = tmp_d3 + y;
                    ms_out_iter->f_resid(2) = kappa*tmp_d4 + theta;
                    ms_out_iter->f_resid(3) = dkappa*dt + kappa;
                    ms_out_iter->f_resid(4) = a*dt + v;
                    ms_out_iter->f_resid(5) = a + dt*jerk;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d3;
                ms_lin.A(0,4) = tmp_d0;
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d1;
                ms_lin.A(1,4) = tmp_d2;
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d4;
                ms_lin.A(2,4) = dt*kappa;
                ms_lin.A(3,3) = 1;
                ms_lin.A(4,4) = 1;
                ms_lin.A(4,5) = dt;
                ms_lin.A(5,5) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(3,0) = dt;
                ms_lin.B(5,1) = dt;
                return;
            }
            case IntegratorType::RUNGE_KUTTA_2:
            {
                T tmp_d0 = 0.5*dt;
                T tmp_d1 = a*tmp_d0 + v;
                T tmp_d2 = kappa*tmp_d0*v + theta;
                T tmp_d3 = cos(tmp_d2);
                T tmp_d4 = dt*tmp_d1*tmp_d3;
                T tmp_d5 = sin(tmp_d2);
                T tmp_d6 = dt*tmp_d5;
                T tmp_d7 = tmp_d1*tmp_d6;
                T tmp_d8 = dkappa*dt;
                T tmp_d9 = kappa + 0.5*tmp_d8;
                T tmp_d10 = dt*tmp_d1;
                T tmp_d11 = dt*jerk;
                T tmp_d12 = 0.5*pow(dt, 2);
                T tmp_d13 = tmp_d12*tmp_d5;
                T tmp_d14 = tmp_d1*tmp_d13;
                T tmp_d15 = tmp_d12*tmp_d3;
                T tmp_d16 = tmp_d1*tmp_d15;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d4 + x;
                    ms_out_iter->f_resid(1) = tmp_d7 + y;
                    ms_out_iter->f_resid(2) = theta + tmp_d10*tmp_d9;
                    ms_out_iter->f_resid(3) = kappa + tmp_d8;
                    ms_out_iter->f_resid(4) = dt*(a + 0.5*tmp_d11) + v;
                    ms_out_iter->f_resid(5) = a + tmp_d11;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d7;
                ms_lin.A(0,3) = -tmp_d14*v;
                ms_lin.A(0,4) = dt*tmp_d3 - kappa*tmp_d14;
                ms_lin.A(0,5) = tmp_d15;
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d4;
                ms_lin.A(1,3) = tmp_d16*v;
                ms_lin.A(1,4) = kappa*tmp_d16 + tmp_d6;
                ms_lin.A(1,5) = tmp_d13;
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d10;
                ms_lin.A(2,4) = dt*tmp_d9;
                ms_lin.A(2,5) = tmp_d12*tmp_d9;
                ms_lin.A(3,3) = 1;
                ms_lin.A(4,4) = 1;
                ms_lin.A(4,5) = dt;
                ms_lin.A(5,5) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(2,0) = tmp_d1*tmp_d12;
                ms_lin.B(3,0) = dt;
                ms_lin.B(4,1) = tmp_d12;
                ms_lin.B(5,1) = dt;
                return;
            }
            case IntegratorType::RUNGE_KUTTA_4:
            {
                T tmp_d0 = cos(theta);
                T tmp_d1 = 0.5*dt;
                T tmp_d2 = a*tmp_d1 + v;
                T tmp_d3 = kappa*v;
                T tmp_d4 = theta + tmp_d1*tmp_d3;
                T tmp_d5 = cos(tmp_d4);
                T tmp_d6 = 2*tmp_d5;
                T tmp_d7 = dt*(a + jerk*tmp_d1);
                T tmp_d8 = 0.5*tmp_d7 + v;
                T tmp_d9 = dkappa*dt;
                T tmp_d10 = kappa + 0.5*tmp_d9;
                T tmp_d11 = tmp_d10*tmp_d2;
                T tmp_d12 = theta + tmp_d1*tmp_d11;
                T tmp_d13 = cos(tmp_d12);
                T tmp_d14 = 2*tmp_d13;
                T tmp_d15 = tmp_d7 + v;
                T tmp_d16 = tmp_d10*tmp_d8;
                T tmp_d17 = dt*tmp_d16 + theta;
                T tmp_d18 = cos(tmp_d17);
                T tmp_d19 = tmp_d15*tmp_d18;
                T tmp_d20 = 0.16666666666666666*dt;
                T tmp_d21 = tmp_d20*(tmp_d0*v + tmp_d14*tmp_d8 + tmp_d19 + tmp_d2*tmp_d6);
                T tmp_d22 = sin(theta);
                T tmp_d23 = sin(tmp_d4);
                T tmp_d24 = 2*tmp_d23;
                T tmp_d25 = sin(tmp_d12);
                T tmp_d26 = 2*tmp_d25;
                T tmp_d27 = sin(tmp_d17);
                T tmp_d28 = tmp_d15*tmp_d27;
                T tmp_d29 = tmp_d2*tmp_d24 + tmp_d22*v + tmp_d26*tmp_d8 + tmp_d28;
                T tmp_d30 = kappa + tmp_d9;
                T tmp_d31 = 1.0*dt;
                T tmp_d32 = tmp_d23*tmp_d31;
                T tmp_d33 = tmp_d2*tmp_d32;
                T tmp_d34 = tmp_d25*tmp_d31;
                T tmp_d35 = tmp_d2*tmp_d8;
                T tmp_d36 = dt*tmp_d8;
                T tmp_d37 = dt*tmp_d10;
                T tmp_d38 = tmp_d31*tmp_d5;
                T tmp_d39 = tmp_d13*tmp_d31;
                T tmp_d40 = 0.5*pow(dt, 2);
                T tmp_d41 = tmp_d25*tmp_d40;
                T tmp_d42 = tmp_d10*tmp_d40;
                T tmp_d43 = tmp_d2*tmp_d38;
                T tmp_d44 = tmp_d13*tmp_d40;
                T tmp_d45 = tmp_d40*tmp_d8;
                T tmp_d46 = 0.25*pow(dt, 3)*tmp_d10;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d21 + x;
                    ms_out_iter->f_resid(1) = tmp_d20*tmp_d29 + y;
                    ms_out_iter->f_resid(2) = theta + tmp_d20*(2*tmp_d11 + tmp_d15*tmp_d30 + 2*tmp_d16 + tmp_d3);
                    ms_out_iter->f_resid(3) = kappa + 1.0*tmp_d9;
                    ms_out_iter->f_resid(4) = tmp_d20*(6*a + 3.0*dt*jerk) + v;
                    ms_out_iter->f_resid(5) = a + jerk*tmp_d31;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d20*tmp_d29;
                ms_lin.A(0,3) = tmp_d20*(-tmp_d28*tmp_d36 - tmp_d33*v - tmp_d34*tmp_d35);
                ms_lin.A(0,4) = tmp_d20*(-kappa*tmp_d33 + tmp_d0 + tmp_d14 - tmp_d16*tmp_d34 + tmp_d18 - tmp_d28*tmp_d37 + tmp_d6);
                ms_lin.A(0,5) = tmp_d20*(dt*tmp_d18 - tmp_d16*tmp_d41 - tmp_d28*tmp_d42 + tmp_d38 + tmp_d39);
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d21;
                ms_lin.A(1,3) = tmp_d20*(tmp_d19*tmp_d36 + tmp_d35*tmp_d39 + tmp_d43*v);
                ms_lin.A(1,4) = tmp_d20*(kappa*tmp_d43 + tmp_d16*tmp_d39 + tmp_d19*tmp_d37 + tmp_d22 + tmp_d24 + tmp_d26 + tmp_d27);
                ms_lin.A(1,5) = tmp_d20*(dt*tmp_d27 + tmp_d16*tmp_d44 + tmp_d19*tmp_d42 + tmp_d32 + tmp_d34);
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d20*(a*tmp_d31 + 2.0*tmp_d7 + 6*v);
                ms_lin.A(2,4) = tmp_d20*(6*kappa + 3.0*tmp_d9);
                ms_lin.A(2,5) = tmp_d20*(dt*tmp_d30 + 2.0*tmp_d37);
                ms_lin.A(3,3) = 1;
                ms_lin.A(4,4) = 1;
                ms_lin.A(4,5) = tmp_d31;
                ms_lin.A(5,5) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(0,0) = tmp_d20*(-tmp_d28*tmp_d45 - tmp_d35*tmp_d41);
                ms_lin.B(0,1) = tmp_d20*(tmp_d18*tmp_d40 - tmp_d28*tmp_d46 + tmp_d44);
                ms_lin.B(1,0) = tmp_d20*(tmp_d19*tmp_d45 + tmp_d35*tmp_d44);
                ms_lin.B(1,1) = tmp_d20*(tmp_d19*tmp_d46 + tmp_d27*tmp_d40 + tmp_d41);
                ms_lin.B(2,0) = tmp_d20*(dt*tmp_d15 + tmp_d2*tmp_d31 + tmp_d31*tmp_d8);
                ms_lin.B(2,1) = tmp_d20*(tmp_d30*tmp_d40 + tmp_d42);
                ms_lin.B(3,0) = tmp_d31;
                ms_lin.B(4,1) = tmp_d40;
                ms_lin.B(5,1) = tmp_d31;
                return;
            }
            case IntegratorType::EULER_IMPLICIT:
            case IntegratorType::GAUSS_LEGENDRE_2:
            case IntegratorType::GAUSS_LEGENDRE_4:
                detail::reject_invalid_argument("Implicit integrators require minisolver::detail::dispatch_dynamics_linearization");
            case IntegratorType::DISCRETE:
                detail::reject_invalid_argument("DISCRETE integrator requires Next(state) dynamics");
        }
        detail::reject_invalid_argument("Unsupported integrator type");
    }

    template<typename T>
    static void eval_dynamics_linearization(
        const StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob,
        IntegratorType type,
        double dt,
        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)
    {
        eval_dynamics_impl<T, false>(ms_iter, nullptr, ms_prob, type, dt, ms_lin);
    }

    template<typename T>
    static void eval_dynamics_combined(
        StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob,
        IntegratorType type,
        double dt,
        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)
    {
        eval_dynamics_impl<T, true>(ms_iter, &ms_iter, ms_prob, type, dt, ms_lin);
    }

    // --- 3. Stage & Terminal Cost + Constraint Linearization (q, r, Q, R, H, C, D) ---
    template<typename T, int Mode>
    static void eval_stage_linearization(
        const StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob,
        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)
    {
        (void)ms_iter;
        (void)ms_prob;
        T x = ms_iter.x(0);
        T y = ms_iter.x(1);
        T theta = ms_iter.x(2);
        T kappa = ms_iter.x(3);
        T v = ms_iter.x(4);
        T a = ms_iter.x(5);
        T dkappa = ms_iter.u(0);
        T jerk = ms_iter.u(1);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_kappa = ms_prob.p(11);
        T w_a = ms_prob.p(12);
        T w_dkappa = ms_prob.p(13);
        T w_jerk = ms_prob.p(14);

        T tmp_l0 = 2*w_theta;
        T tmp_l1 = 2*w_kappa;
        T tmp_l2 = 2*w_a;
        T tmp_l3 = 2*w_dkappa;
        T tmp_l4 = 2*w_jerk;
        T tmp_l5 = 2*w_pos;

        // q
        ms_lin.q(0,0) = w_pos*(2*x - 2*x_ref);
        ms_lin.q(1,0) = w_pos*(2*y - 2*y_ref);
        ms_lin.q(2,0) = theta*tmp_l0;
        ms_lin.q(3,0) = kappa*tmp_l1;
        ms_lin.q(4,0) = w_vel*(2*v - 2*v_ref);
        ms_lin.q(5,0) = a*tmp_l2;

        // r
        ms_lin.r(0,0) = dkappa*tmp_l3;
        ms_lin.r(1,0) = jerk*tmp_l4;

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // Q (Mode 0=GN)
        ms_lin.Q(0,0) = tmp_l5;
        ms_lin.Q(1,1) = tmp_l5;
        ms_lin.Q(2,2) = tmp_l0;
        ms_lin.Q(3,3) = tmp_l1;
        ms_lin.Q(4,4) = 2*w_vel;
        ms_lin.Q(5,5) = tmp_l2;

        // R (Mode 0=GN)
        ms_lin.R(0,0) = tmp_l3;
        ms_lin.R(1,1) = tmp_l4;

        // H (Mode 0=GN)
    }

    template<typename T, int Mode>
    static void eval_terminal_linearization(
        const StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob,
        StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin)
    {
        (void)ms_iter;
        (void)ms_prob;
        T x = ms_iter.x(0);
        T y = ms_iter.x(1);
        T theta = ms_iter.x(2);
        T kappa = ms_iter.x(3);
        T v = ms_iter.x(4);
        T a = ms_iter.x(5);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_kappa = ms_prob.p(11);
        T w_a = ms_prob.p(12);

        T tmp_l0 = 2*w_theta;
        T tmp_l1 = 2*w_kappa;
        T tmp_l2 = 2*w_a;
        T tmp_l3 = 2*w_pos;

        // Terminal stage has no outgoing dynamics transition.
        ms_lin.A.setZero();
        ms_lin.B.setZero();

        // Clear generated output packets; nonzero entries are assigned below.
        ms_lin.r.setZero();

        // q
        ms_lin.q(0,0) = w_pos*(2*x - 2*x_ref);
        ms_lin.q(1,0) = w_pos*(2*y - 2*y_ref);
        ms_lin.q(2,0) = theta*tmp_l0;
        ms_lin.q(3,0) = kappa*tmp_l1;
        ms_lin.q(4,0) = w_vel*(2*v - 2*v_ref);
        ms_lin.q(5,0) = a*tmp_l2;

        // r

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // terminal Q (Mode 0=GN)
        ms_lin.Q(0,0) = tmp_l3;
        ms_lin.Q(1,1) = tmp_l3;
        ms_lin.Q(2,2) = tmp_l0;
        ms_lin.Q(3,3) = tmp_l1;
        ms_lin.Q(4,4) = 2*w_vel;
        ms_lin.Q(5,5) = tmp_l2;

        // terminal R (Mode 0=GN)

        // terminal H (Mode 0=GN)
    }

    // --- 4. Sparse Kernels (Generated) ---

    // --- 5. Fused Riccati Kernel (Generated) ---
    // Accumulates A^T*Vxx*A, B^T*Vxx*B, B^T*Vxx*A, A^T*Vx, B^T*Vx into ms_ric.
    template<typename T>
    static void compute_fused_riccati_step(
        const MSMat<T, NX, NX>& Vxx,
        const MSVec<T, NX>& Vx,
        const StageLinearization<T, NX, NU, NC, NC_GEN>& ms_lin,
        StageRiccatiWorkspace<T, NX, NU, NC>& ms_ric)
    {
        (void)Vxx;
        (void)Vx;
        (void)ms_lin;
        (void)ms_ric;
        T P_0_0 = Vxx(0,0);
        T P_0_1 = Vxx(0,1);
        T P_0_2 = Vxx(0,2);
        T P_0_3 = Vxx(0,3);
        T P_0_4 = Vxx(0,4);
        T P_0_5 = Vxx(0,5);
        T P_1_1 = Vxx(1,1);
        T P_1_2 = Vxx(1,2);
        T P_1_3 = Vxx(1,3);
        T P_1_4 = Vxx(1,4);
        T P_1_5 = Vxx(1,5);
        T P_2_2 = Vxx(2,2);
        T P_2_3 = Vxx(2,3);
        T P_2_4 = Vxx(2,4);
        T P_2_5 = Vxx(2,5);
        T P_3_3 = Vxx(3,3);
        T P_3_4 = Vxx(3,4);
        T P_3_5 = Vxx(3,5);
        T P_4_4 = Vxx(4,4);
        T P_4_5 = Vxx(4,5);
        T P_5_5 = Vxx(5,5);
        T p_0 = Vx(0);
        T p_1 = Vx(1);
        T p_2 = Vx(2);
        T p_3 = Vx(3);
        T p_4 = Vx(4);
        T p_5 = Vx(5);
        T A_0_0 = ms_lin.A(0,0);
        T A_0_2 = ms_lin.A(0,2);
        T A_0_3 = ms_lin.A(0,3);
        T A_0_4 = ms_lin.A(0,4);
        T A_0_5 = ms_lin.A(0,5);
        T A_1_1 = ms_lin.A(1,1);
        T A_1_2 = ms_lin.A(1,2);
        T A_1_3 = ms_lin.A(1,3);
        T A_1_4 = ms_lin.A(1,4);
        T A_1_5 = ms_lin.A(1,5);
        T A_2_2 = ms_lin.A(2,2);
        T A_2_3 = ms_lin.A(2,3);
        T A_2_4 = ms_lin.A(2,4);
        T A_2_5 = ms_lin.A(2,5);
        T A_3_3 = ms_lin.A(3,3);
        T A_4_4 = ms_lin.A(4,4);
        T A_4_5 = ms_lin.A(4,5);
        T A_5_5 = ms_lin.A(5,5);
        T B_0_0 = ms_lin.B(0,0);
        T B_0_1 = ms_lin.B(0,1);
        T B_1_0 = ms_lin.B(1,0);
        T B_1_1 = ms_lin.B(1,1);
        T B_2_0 = ms_lin.B(2,0);
        T B_2_1 = ms_lin.B(2,1);
        T B_3_0 = ms_lin.B(3,0);
        T B_4_1 = ms_lin.B(4,1);
        T B_5_1 = ms_lin.B(5,1);

        // CSE Intermediate Variables
        T tmp_ric0 = A_0_2*P_0_0;
        T tmp_ric1 = A_1_2*P_0_1;
        T tmp_ric2 = A_2_2*P_0_2;
        T tmp_ric3 = A_0_3*P_0_0;
        T tmp_ric4 = A_1_3*P_0_1;
        T tmp_ric5 = A_2_3*P_0_2;
        T tmp_ric6 = A_3_3*P_0_3;
        T tmp_ric7 = A_0_4*P_0_0;
        T tmp_ric8 = A_1_4*P_0_1;
        T tmp_ric9 = A_2_4*P_0_2;
        T tmp_ric10 = A_4_4*P_0_4;
        T tmp_ric11 = A_0_5*P_0_0;
        T tmp_ric12 = A_1_5*P_0_1;
        T tmp_ric13 = A_2_5*P_0_2;
        T tmp_ric14 = A_4_5*P_0_4;
        T tmp_ric15 = A_5_5*P_0_5;
        T tmp_ric16 = A_0_2*P_0_1;
        T tmp_ric17 = A_1_2*P_1_1;
        T tmp_ric18 = A_2_2*P_1_2;
        T tmp_ric19 = A_0_3*P_0_1;
        T tmp_ric20 = A_1_3*P_1_1;
        T tmp_ric21 = A_2_3*P_1_2;
        T tmp_ric22 = A_3_3*P_1_3;
        T tmp_ric23 = A_0_4*P_0_1;
        T tmp_ric24 = A_1_4*P_1_1;
        T tmp_ric25 = A_2_4*P_1_2;
        T tmp_ric26 = A_4_4*P_1_4;
        T tmp_ric27 = A_0_5*P_0_1;
        T tmp_ric28 = A_1_5*P_1_1;
        T tmp_ric29 = A_2_5*P_1_2;
        T tmp_ric30 = A_4_5*P_1_4;
        T tmp_ric31 = A_5_5*P_1_5;
        T tmp_ric32 = tmp_ric0 + tmp_ric1 + tmp_ric2;
        T tmp_ric33 = tmp_ric16 + tmp_ric17 + tmp_ric18;
        T tmp_ric34 = A_0_2*P_0_2 + A_1_2*P_1_2 + A_2_2*P_2_2;
        T tmp_ric35 = A_0_2*P_0_4 + A_1_2*P_1_4 + A_2_2*P_2_4;
        T tmp_ric36 = tmp_ric3 + tmp_ric4 + tmp_ric5 + tmp_ric6;
        T tmp_ric37 = tmp_ric19 + tmp_ric20 + tmp_ric21 + tmp_ric22;
        T tmp_ric38 = A_0_3*P_0_2 + A_1_3*P_1_2 + A_2_3*P_2_2 + A_3_3*P_2_3;
        T tmp_ric39 = A_0_3*P_0_4 + A_1_3*P_1_4 + A_2_3*P_2_4 + A_3_3*P_3_4;
        T tmp_ric40 = tmp_ric10 + tmp_ric7 + tmp_ric8 + tmp_ric9;
        T tmp_ric41 = tmp_ric23 + tmp_ric24 + tmp_ric25 + tmp_ric26;
        T tmp_ric42 = A_0_4*P_0_2 + A_1_4*P_1_2 + A_2_4*P_2_2 + A_4_4*P_2_4;
        T tmp_ric43 = A_0_4*P_0_4 + A_1_4*P_1_4 + A_2_4*P_2_4 + A_4_4*P_4_4;
        T tmp_ric44 = B_0_0*P_0_0 + B_1_0*P_0_1 + B_2_0*P_0_2 + B_3_0*P_0_3;
        T tmp_ric45 = B_0_0*P_0_1 + B_1_0*P_1_1 + B_2_0*P_1_2 + B_3_0*P_1_3;
        T tmp_ric46 = B_0_0*P_0_2 + B_1_0*P_1_2 + B_2_0*P_2_2 + B_3_0*P_2_3;
        T tmp_ric47 = B_0_0*P_0_3 + B_1_0*P_1_3 + B_2_0*P_2_3 + B_3_0*P_3_3;
        T tmp_ric48 = B_0_0*P_0_4 + B_1_0*P_1_4 + B_2_0*P_2_4 + B_3_0*P_3_4;
        T tmp_ric49 = B_0_0*P_0_5 + B_1_0*P_1_5 + B_2_0*P_2_5 + B_3_0*P_3_5;
        T tmp_ric50 = B_0_1*P_0_0 + B_1_1*P_0_1 + B_2_1*P_0_2 + B_4_1*P_0_4 + B_5_1*P_0_5;
        T tmp_ric51 = B_0_1*P_0_1 + B_1_1*P_1_1 + B_2_1*P_1_2 + B_4_1*P_1_4 + B_5_1*P_1_5;
        T tmp_ric52 = B_0_1*P_0_2 + B_1_1*P_1_2 + B_2_1*P_2_2 + B_4_1*P_2_4 + B_5_1*P_2_5;
        T tmp_ric53 = B_0_1*P_0_4 + B_1_1*P_1_4 + B_2_1*P_2_4 + B_4_1*P_4_4 + B_5_1*P_4_5;
        T tmp_ric54 = B_0_1*P_0_5 + B_1_1*P_1_5 + B_2_1*P_2_5 + B_4_1*P_4_5 + B_5_1*P_5_5;

        // Accumulate Results
        ms_ric.Q_bar(0,0) += pow(A_0_0, 2)*P_0_0;
        ms_ric.Q_bar(0,1) += A_0_0*A_1_1*P_0_1;
        ms_ric.Q_bar(0,2) += A_0_0*tmp_ric0 + A_0_0*tmp_ric1 + A_0_0*tmp_ric2;
        ms_ric.Q_bar(0,3) += A_0_0*tmp_ric3 + A_0_0*tmp_ric4 + A_0_0*tmp_ric5 + A_0_0*tmp_ric6;
        ms_ric.Q_bar(0,4) += A_0_0*tmp_ric10 + A_0_0*tmp_ric7 + A_0_0*tmp_ric8 + A_0_0*tmp_ric9;
        ms_ric.Q_bar(0,5) += A_0_0*tmp_ric11 + A_0_0*tmp_ric12 + A_0_0*tmp_ric13 + A_0_0*tmp_ric14 + A_0_0*tmp_ric15;
        ms_ric.Q_bar(1,1) += pow(A_1_1, 2)*P_1_1;
        ms_ric.Q_bar(1,2) += A_1_1*tmp_ric16 + A_1_1*tmp_ric17 + A_1_1*tmp_ric18;
        ms_ric.Q_bar(1,3) += A_1_1*tmp_ric19 + A_1_1*tmp_ric20 + A_1_1*tmp_ric21 + A_1_1*tmp_ric22;
        ms_ric.Q_bar(1,4) += A_1_1*tmp_ric23 + A_1_1*tmp_ric24 + A_1_1*tmp_ric25 + A_1_1*tmp_ric26;
        ms_ric.Q_bar(1,5) += A_1_1*tmp_ric27 + A_1_1*tmp_ric28 + A_1_1*tmp_ric29 + A_1_1*tmp_ric30 + A_1_1*tmp_ric31;
        ms_ric.Q_bar(2,2) += A_0_2*tmp_ric32 + A_1_2*tmp_ric33 + A_2_2*tmp_ric34;
        ms_ric.Q_bar(2,3) += A_0_3*tmp_ric32 + A_1_3*tmp_ric33 + A_2_3*tmp_ric34 + A_3_3*(A_0_2*P_0_3 + A_1_2*P_1_3 + A_2_2*P_2_3);
        ms_ric.Q_bar(2,4) += A_0_4*tmp_ric32 + A_1_4*tmp_ric33 + A_2_4*tmp_ric34 + A_4_4*tmp_ric35;
        ms_ric.Q_bar(2,5) += A_0_5*tmp_ric32 + A_1_5*tmp_ric33 + A_2_5*tmp_ric34 + A_4_5*tmp_ric35 + A_5_5*(A_0_2*P_0_5 + A_1_2*P_1_5 + A_2_2*P_2_5);
        ms_ric.Q_bar(3,3) += A_0_3*tmp_ric36 + A_1_3*tmp_ric37 + A_2_3*tmp_ric38 + A_3_3*(A_0_3*P_0_3 + A_1_3*P_1_3 + A_2_3*P_2_3 + A_3_3*P_3_3);
        ms_ric.Q_bar(3,4) += A_0_4*tmp_ric36 + A_1_4*tmp_ric37 + A_2_4*tmp_ric38 + A_4_4*tmp_ric39;
        ms_ric.Q_bar(3,5) += A_0_5*tmp_ric36 + A_1_5*tmp_ric37 + A_2_5*tmp_ric38 + A_4_5*tmp_ric39 + A_5_5*(A_0_3*P_0_5 + A_1_3*P_1_5 + A_2_3*P_2_5 + A_3_3*P_3_5);
        ms_ric.Q_bar(4,4) += A_0_4*tmp_ric40 + A_1_4*tmp_ric41 + A_2_4*tmp_ric42 + A_4_4*tmp_ric43;
        ms_ric.Q_bar(4,5) += A_0_5*tmp_ric40 + A_1_5*tmp_ric41 + A_2_5*tmp_ric42 + A_4_5*tmp_ric43 + A_5_5*(A_0_4*P_0_5 + A_1_4*P_1_5 + A_2_4*P_2_5 + A_4_4*P_4_5);
        ms_ric.Q_bar(5,5) += A_0_5*(tmp_ric11 + tmp_ric12 + tmp_ric13 + tmp_ric14 + tmp_ric15) + A_1_5*(tmp_ric27 + tmp_ric28 + tmp_ric29 + tmp_ric30 + tmp_ric31) + A_2_5*(A_0_5*P_0_2 + A_1_5*P_1_2 + A_2_5*P_2_2 + A_4_5*P_2_4 + A_5_5*P_2_5) + A_4_5*(A_0_5*P_0_4 + A_1_5*P_1_4 + A_2_5*P_2_4 + A_4_5*P_4_4 + A_5_5*P_4_5) + A_5_5*(A_0_5*P_0_5 + A_1_5*P_1_5 + A_2_5*P_2_5 + A_4_5*P_4_5 + A_5_5*P_5_5);
        ms_ric.R_bar(0,0) += B_0_0*tmp_ric44 + B_1_0*tmp_ric45 + B_2_0*tmp_ric46 + B_3_0*tmp_ric47;
        ms_ric.R_bar(0,1) += B_0_1*tmp_ric44 + B_1_1*tmp_ric45 + B_2_1*tmp_ric46 + B_4_1*tmp_ric48 + B_5_1*tmp_ric49;
        ms_ric.R_bar(1,1) += B_0_1*tmp_ric50 + B_1_1*tmp_ric51 + B_2_1*tmp_ric52 + B_4_1*tmp_ric53 + B_5_1*tmp_ric54;
        ms_ric.H_bar(0,0) += A_0_0*tmp_ric44;
        ms_ric.H_bar(0,1) += A_1_1*tmp_ric45;
        ms_ric.H_bar(0,2) += A_0_2*tmp_ric44 + A_1_2*tmp_ric45 + A_2_2*tmp_ric46;
        ms_ric.H_bar(0,3) += A_0_3*tmp_ric44 + A_1_3*tmp_ric45 + A_2_3*tmp_ric46 + A_3_3*tmp_ric47;
        ms_ric.H_bar(0,4) += A_0_4*tmp_ric44 + A_1_4*tmp_ric45 + A_2_4*tmp_ric46 + A_4_4*tmp_ric48;
        ms_ric.H_bar(0,5) += A_0_5*tmp_ric44 + A_1_5*tmp_ric45 + A_2_5*tmp_ric46 + A_4_5*tmp_ric48 + A_5_5*tmp_ric49;
        ms_ric.H_bar(1,0) += A_0_0*tmp_ric50;
        ms_ric.H_bar(1,1) += A_1_1*tmp_ric51;
        ms_ric.H_bar(1,2) += A_0_2*tmp_ric50 + A_1_2*tmp_ric51 + A_2_2*tmp_ric52;
        ms_ric.H_bar(1,3) += A_0_3*tmp_ric50 + A_1_3*tmp_ric51 + A_2_3*tmp_ric52 + A_3_3*(B_0_1*P_0_3 + B_1_1*P_1_3 + B_2_1*P_2_3 + B_4_1*P_3_4 + B_5_1*P_3_5);
        ms_ric.H_bar(1,4) += A_0_4*tmp_ric50 + A_1_4*tmp_ric51 + A_2_4*tmp_ric52 + A_4_4*tmp_ric53;
        ms_ric.H_bar(1,5) += A_0_5*tmp_ric50 + A_1_5*tmp_ric51 + A_2_5*tmp_ric52 + A_4_5*tmp_ric53 + A_5_5*tmp_ric54;
        ms_ric.q_bar(0,0) += A_0_0*p_0;
        ms_ric.q_bar(1,0) += A_1_1*p_1;
        ms_ric.q_bar(2,0) += A_0_2*p_0 + A_1_2*p_1 + A_2_2*p_2;
        ms_ric.q_bar(3,0) += A_0_3*p_0 + A_1_3*p_1 + A_2_3*p_2 + A_3_3*p_3;
        ms_ric.q_bar(4,0) += A_0_4*p_0 + A_1_4*p_1 + A_2_4*p_2 + A_4_4*p_4;
        ms_ric.q_bar(5,0) += A_0_5*p_0 + A_1_5*p_1 + A_2_5*p_2 + A_4_5*p_4 + A_5_5*p_5;
        ms_ric.r_bar(0,0) += B_0_0*p_0 + B_1_0*p_1 + B_2_0*p_2 + B_3_0*p_3;
        ms_ric.r_bar(1,0) += B_0_1*p_0 + B_1_1*p_1 + B_2_1*p_2 + B_4_1*p_4 + B_5_1*p_5;

        // Fill Lower Triangles (Symmetry)
        ms_ric.Q_bar(1,0) = ms_ric.Q_bar(0,1);
        ms_ric.Q_bar(2,0) = ms_ric.Q_bar(0,2);
        ms_ric.Q_bar(3,0) = ms_ric.Q_bar(0,3);
        ms_ric.Q_bar(4,0) = ms_ric.Q_bar(0,4);
        ms_ric.Q_bar(5,0) = ms_ric.Q_bar(0,5);
        ms_ric.Q_bar(2,1) = ms_ric.Q_bar(1,2);
        ms_ric.Q_bar(3,1) = ms_ric.Q_bar(1,3);
        ms_ric.Q_bar(4,1) = ms_ric.Q_bar(1,4);
        ms_ric.Q_bar(5,1) = ms_ric.Q_bar(1,5);
        ms_ric.Q_bar(3,2) = ms_ric.Q_bar(2,3);
        ms_ric.Q_bar(4,2) = ms_ric.Q_bar(2,4);
        ms_ric.Q_bar(5,2) = ms_ric.Q_bar(2,5);
        ms_ric.Q_bar(4,3) = ms_ric.Q_bar(3,4);
        ms_ric.Q_bar(5,3) = ms_ric.Q_bar(3,5);
        ms_ric.Q_bar(5,4) = ms_ric.Q_bar(4,5);
        ms_ric.R_bar(1,0) = ms_ric.R_bar(0,1);

    }

};

} // namespace minisolver
