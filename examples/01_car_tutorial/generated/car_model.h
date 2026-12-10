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

struct CarModel {
    // --- Constants ---
    static const int NX=4;
    static const int NU=2;
    static const int NC=5;
    static const int NC_BOX=4;
    static const int NC_GEN=1;
    static const int NP=13;

    static constexpr std::uint64_t model_fingerprint = 0x5e496b1c40846523ull;

    static constexpr IntegratorType generated_integrator = IntegratorType::RUNGE_KUTTA_4;

    static constexpr std::array<bool, NC> constraint_has_l1 = {false, false, false, false, false};
    static constexpr std::array<bool, NC> constraint_has_l2 = {false, false, false, false, false};
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;
    static constexpr std::array<ConstraintRowMeta, NC> constraint_row_meta = {{
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 0, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 0, -1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 1, 1.0},
        ConstraintRowMeta{ConstraintRowKind::BOX_CONTROL, 1, -1.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 0, 0.0}
    }};


    // --- Name Arrays ---
    static constexpr std::array<const char*, NX> state_names = {
        "x",
        "y",
        "theta",
        "v",
    };

    static constexpr std::array<const char*, NU> control_names = {
        "acc",
        "steer",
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
        "w_acc",
        "w_steer",
    };


    // --- Continuous Dynamics ---
    template<typename T>
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
        T theta = x_in(2);
        T v = x_in(3);
        T acc = u_in(0);
        T steer = u_in(1);
        T L = p_in(6);

        MSVec<T, NX> xdot;
        xdot(0) = v*cos(theta);
        xdot(1) = v*sin(theta);
        xdot(2) = v*tan(steer)/L;
        xdot(3) = acc;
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
        T v = x_in(3);
        T steer = u_in(1);
        T L = p_in(6);

        ContinuousJacobians<T, NX, NU> jac;
        T tmp_jc0 = sin(theta);
        T tmp_jc1 = cos(theta);
        T tmp_jc2 = tan(steer);
        T tmp_jc3 = 1.0/L;

        // Clear continuous Jacobian packets; nonzero entries are assigned below.
        jac.Jx.setZero();
        jac.Ju.setZero();

        // Jx = df/dx
        jac.Jx(0,2) = -tmp_jc0*v;
        jac.Jx(0,3) = tmp_jc1;
        jac.Jx(1,2) = tmp_jc1*v;
        jac.Jx(1,3) = tmp_jc0;
        jac.Jx(2,3) = tmp_jc2*tmp_jc3;

        // Ju = df/du
        jac.Ju(2,1) = tmp_jc3*v*(pow(tmp_jc2, 2) + 1);
        jac.Ju(3,0) = 1;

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
        T v = ms_iter.x(3);
        T acc = ms_iter.u(0);
        T steer = ms_iter.u(1);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T obs_x = ms_prob.p(3);
        T obs_y = ms_prob.p(4);
        T obs_rad = ms_prob.p(5);
        T car_rad = ms_prob.p(7);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_acc = ms_prob.p(11);
        T w_steer = ms_prob.p(12);

        ms_iter.cost_unscaled = pow(acc, 2)*w_acc + pow(steer, 2)*w_steer + pow(theta, 2)*w_theta + w_pos*pow(x - x_ref, 2) + w_pos*pow(y - y_ref, 2) + w_vel*pow(v - v_ref, 2);
        ms_iter.cost = ms_iter.cost_unscaled;

        // g_unscaled
        ms_iter.g_unscaled(0,0) = acc - 3.0;
        ms_iter.g_unscaled(1,0) = -acc - 3.0;
        ms_iter.g_unscaled(2,0) = steer - 0.5;
        ms_iter.g_unscaled(3,0) = -steer - 0.5;
        ms_iter.g_unscaled(4,0) = -sqrt(pow(-obs_x + x, 2) + pow(-obs_y + y, 2) + 9.9999999999999995e-7) + sqrt(pow(car_rad + obs_rad, 2));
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
        T v = ms_iter.x(3);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T obs_x = ms_prob.p(3);
        T obs_y = ms_prob.p(4);
        T obs_rad = ms_prob.p(5);
        T car_rad = ms_prob.p(7);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);

        ms_iter.cost_unscaled = pow(theta, 2)*w_theta + w_pos*pow(x - x_ref, 2) + w_pos*pow(y - y_ref, 2) + w_vel*pow(v - v_ref, 2);
        ms_iter.cost = ms_iter.cost_unscaled;

        // g_unscaled
        ms_iter.g_unscaled(0,0) = -3.0;
        ms_iter.g_unscaled(1,0) = -3.0;
        ms_iter.g_unscaled(2,0) = -0.5;
        ms_iter.g_unscaled(3,0) = -0.5;
        ms_iter.g_unscaled(4,0) = -sqrt(pow(obs_x - x, 2) + pow(obs_y - y, 2) + 9.9999999999999995e-7) + sqrt(pow(car_rad + obs_rad, 2));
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
        T v = ms_iter.x(3);
        T acc = ms_iter.u(0);
        T steer = ms_iter.u(1);
        T L = ms_prob.p(6);

        switch(type) {
            case IntegratorType::EULER_EXPLICIT:
            {
                T tmp_d0 = dt*cos(theta);
                T tmp_d1 = tmp_d0*v;
                T tmp_d2 = dt*sin(theta);
                T tmp_d3 = tmp_d2*v;
                T tmp_d4 = tan(steer);
                T tmp_d5 = dt/L;
                T tmp_d6 = tmp_d4*tmp_d5;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d1 + x;
                    ms_out_iter->f_resid(1) = tmp_d3 + y;
                    ms_out_iter->f_resid(2) = theta + tmp_d6*v;
                    ms_out_iter->f_resid(3) = acc*dt + v;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d3;
                ms_lin.A(0,3) = tmp_d0;
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d1;
                ms_lin.A(1,3) = tmp_d2;
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d6;
                ms_lin.A(3,3) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(2,1) = tmp_d5*v*(pow(tmp_d4, 2) + 1);
                ms_lin.B(3,0) = dt;
                return;
            }
            case IntegratorType::RUNGE_KUTTA_2:
            {
                T tmp_d0 = acc*dt;
                T tmp_d1 = 0.5*tmp_d0 + v;
                T tmp_d2 = 1.0/L;
                T tmp_d3 = tan(steer);
                T tmp_d4 = tmp_d2*tmp_d3;
                T tmp_d5 = dt*tmp_d4;
                T tmp_d6 = theta + 0.5*tmp_d5*v;
                T tmp_d7 = cos(tmp_d6);
                T tmp_d8 = dt*tmp_d7;
                T tmp_d9 = tmp_d1*tmp_d8;
                T tmp_d10 = sin(tmp_d6);
                T tmp_d11 = dt*tmp_d10;
                T tmp_d12 = tmp_d1*tmp_d11;
                T tmp_d13 = 0.5*pow(dt, 2);
                T tmp_d14 = tmp_d10*tmp_d13;
                T tmp_d15 = tmp_d1*tmp_d4;
                T tmp_d16 = tmp_d13*tmp_d7;
                T tmp_d17 = tmp_d1*tmp_d2*(pow(tmp_d3, 2) + 1);
                T tmp_d18 = tmp_d17*v;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d9 + x;
                    ms_out_iter->f_resid(1) = tmp_d12 + y;
                    ms_out_iter->f_resid(2) = theta + tmp_d1*tmp_d5;
                    ms_out_iter->f_resid(3) = tmp_d0 + v;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d12;
                ms_lin.A(0,3) = -tmp_d14*tmp_d15 + tmp_d8;
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d9;
                ms_lin.A(1,3) = tmp_d11 + tmp_d15*tmp_d16;
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d5;
                ms_lin.A(3,3) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(0,0) = tmp_d16;
                ms_lin.B(0,1) = -tmp_d14*tmp_d18;
                ms_lin.B(1,0) = tmp_d14;
                ms_lin.B(1,1) = tmp_d16*tmp_d18;
                ms_lin.B(2,0) = tmp_d13*tmp_d4;
                ms_lin.B(2,1) = dt*tmp_d17;
                ms_lin.B(3,0) = dt;
                return;
            }
            case IntegratorType::RUNGE_KUTTA_4:
            {
                T tmp_d0 = cos(theta);
                T tmp_d1 = acc*dt;
                T tmp_d2 = 0.5*tmp_d1 + v;
                T tmp_d3 = 1.0/L;
                T tmp_d4 = tan(steer);
                T tmp_d5 = tmp_d3*tmp_d4;
                T tmp_d6 = tmp_d5*v;
                T tmp_d7 = 0.5*dt*tmp_d6 + theta;
                T tmp_d8 = cos(tmp_d7);
                T tmp_d9 = 2*tmp_d8;
                T tmp_d10 = tmp_d1 + v;
                T tmp_d11 = tmp_d2*tmp_d5;
                T tmp_d12 = dt*tmp_d11;
                T tmp_d13 = theta + tmp_d12;
                T tmp_d14 = cos(tmp_d13);
                T tmp_d15 = tmp_d10*tmp_d14;
                T tmp_d16 = theta + 0.5*tmp_d12;
                T tmp_d17 = cos(tmp_d16);
                T tmp_d18 = 2*tmp_d17;
                T tmp_d19 = 0.16666666666666666*dt;
                T tmp_d20 = tmp_d19*(tmp_d0*v + tmp_d15 + tmp_d18*tmp_d2 + tmp_d2*tmp_d9);
                T tmp_d21 = sin(theta);
                T tmp_d22 = sin(tmp_d7);
                T tmp_d23 = 2*tmp_d22;
                T tmp_d24 = sin(tmp_d13);
                T tmp_d25 = tmp_d10*tmp_d24;
                T tmp_d26 = sin(tmp_d16);
                T tmp_d27 = 2*tmp_d26;
                T tmp_d28 = tmp_d2*tmp_d23 + tmp_d2*tmp_d27 + tmp_d21*v + tmp_d25;
                T tmp_d29 = 1.0*dt;
                T tmp_d30 = tmp_d22*tmp_d29;
                T tmp_d31 = dt*tmp_d5;
                T tmp_d32 = tmp_d26*tmp_d29;
                T tmp_d33 = tmp_d29*tmp_d8;
                T tmp_d34 = tmp_d17*tmp_d29;
                T tmp_d35 = 0.5*pow(dt, 2);
                T tmp_d36 = tmp_d35*tmp_d5;
                T tmp_d37 = tmp_d11*tmp_d35;
                T tmp_d38 = tmp_d3*(pow(tmp_d4, 2) + 1);
                T tmp_d39 = tmp_d38*v;
                T tmp_d40 = tmp_d2*tmp_d39;
                T tmp_d41 = pow(tmp_d2, 2)*tmp_d38;
                T tmp_d42 = tmp_d2*tmp_d38;
                T tmp_d43 = dt*tmp_d42;
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = tmp_d20 + x;
                    ms_out_iter->f_resid(1) = tmp_d19*tmp_d28 + y;
                    ms_out_iter->f_resid(2) = theta + tmp_d19*(tmp_d10*tmp_d5 + 4*tmp_d11 + tmp_d6);
                    ms_out_iter->f_resid(3) = 1.0*tmp_d1 + v;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;
                ms_lin.A(0,2) = -tmp_d19*tmp_d28;
                ms_lin.A(0,3) = tmp_d19*(tmp_d0 - tmp_d11*tmp_d30 - tmp_d11*tmp_d32 + tmp_d14 + tmp_d18 - tmp_d25*tmp_d31 + tmp_d9);
                ms_lin.A(1,1) = 1;
                ms_lin.A(1,2) = tmp_d20;
                ms_lin.A(1,3) = tmp_d19*(tmp_d11*tmp_d33 + tmp_d11*tmp_d34 + tmp_d15*tmp_d31 + tmp_d21 + tmp_d23 + tmp_d24 + tmp_d27);
                ms_lin.A(2,2) = 1;
                ms_lin.A(2,3) = tmp_d29*tmp_d5;
                ms_lin.A(3,3) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                ms_lin.B(0,0) = tmp_d19*(dt*tmp_d14 - tmp_d25*tmp_d36 - tmp_d26*tmp_d37 + tmp_d33 + tmp_d34);
                ms_lin.B(0,1) = tmp_d19*(-tmp_d25*tmp_d43 - tmp_d30*tmp_d40 - tmp_d32*tmp_d41);
                ms_lin.B(1,0) = tmp_d19*(dt*tmp_d24 + tmp_d15*tmp_d36 + tmp_d17*tmp_d37 + tmp_d30 + tmp_d32);
                ms_lin.B(1,1) = tmp_d19*(tmp_d15*tmp_d43 + tmp_d33*tmp_d40 + tmp_d34*tmp_d41);
                ms_lin.B(2,0) = tmp_d36;
                ms_lin.B(2,1) = tmp_d19*(tmp_d10*tmp_d38 + tmp_d39 + 4*tmp_d42);
                ms_lin.B(3,0) = tmp_d29;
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
        T v = ms_iter.x(3);
        T acc = ms_iter.u(0);
        T steer = ms_iter.u(1);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T obs_x = ms_prob.p(3);
        T obs_y = ms_prob.p(4);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);
        T w_acc = ms_prob.p(11);
        T w_steer = ms_prob.p(12);

        T tmp_l0 = 2*w_theta;
        T tmp_l1 = 2*w_acc;
        T tmp_l2 = 2*w_steer;
        T tmp_l3 = 2*w_pos;
        T tmp_l4 = -obs_x + x;
        T tmp_l5 = -obs_y + y;
        T tmp_l6 = pow(pow(tmp_l4, 2) + pow(tmp_l5, 2) + 9.9999999999999995e-7, -1.0/2.0);

        // Clear generated output packets; nonzero entries are assigned below.
        ms_lin.C.setZero();
        ms_lin.D.setZero();

        // q
        ms_lin.q(0,0) = w_pos*(2*x - 2*x_ref);
        ms_lin.q(1,0) = w_pos*(2*y - 2*y_ref);
        ms_lin.q(2,0) = theta*tmp_l0;
        ms_lin.q(3,0) = w_vel*(2*v - 2*v_ref);

        // r
        ms_lin.r(0,0) = acc*tmp_l1;
        ms_lin.r(1,0) = steer*tmp_l2;

        // C
        ms_lin.C(0,0) = -tmp_l4*tmp_l6;
        ms_lin.C(0,1) = -tmp_l5*tmp_l6;

        // D

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // Q (Mode 0=GN)
        ms_lin.Q(0,0) = tmp_l3;
        ms_lin.Q(1,1) = tmp_l3;
        ms_lin.Q(2,2) = tmp_l0;
        ms_lin.Q(3,3) = 2*w_vel;

        // R (Mode 0=GN)
        ms_lin.R(0,0) = tmp_l1;
        ms_lin.R(1,1) = tmp_l2;

        // H (Mode 0=GN)

        if constexpr (Mode == 1) {
            T lam_4 = ms_iter.lam(4);
            T tmp_le0 = obs_y - y;
            T tmp_le1 = pow(tmp_le0, 2) + 9.9999999999999995e-7;
            T tmp_le2 = obs_x - x;
            T tmp_le3 = pow(tmp_le2, 2);
            T tmp_le4 = lam_4/pow(tmp_le1 + tmp_le3, 3.0/2.0);
            T tmp_le5 = tmp_le0*tmp_le2*tmp_le4;
            ms_lin.Q(0,0) += -tmp_le1*tmp_le4;
            ms_lin.Q(0,1) += tmp_le5;
            ms_lin.Q(1,0) += tmp_le5;
            ms_lin.Q(1,1) += -tmp_le4*(tmp_le3 + 9.9999999999999995e-7);
        }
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
        T v = ms_iter.x(3);
        T v_ref = ms_prob.p(0);
        T x_ref = ms_prob.p(1);
        T y_ref = ms_prob.p(2);
        T obs_x = ms_prob.p(3);
        T obs_y = ms_prob.p(4);
        T w_pos = ms_prob.p(8);
        T w_vel = ms_prob.p(9);
        T w_theta = ms_prob.p(10);

        T tmp_l0 = 2*w_theta;
        T tmp_l1 = 2*w_pos;
        T tmp_l2 = obs_x - x;
        T tmp_l3 = obs_y - y;
        T tmp_l4 = pow(pow(tmp_l2, 2) + pow(tmp_l3, 2) + 9.9999999999999995e-7, -1.0/2.0);

        // Terminal stage has no outgoing dynamics transition.
        ms_lin.A.setZero();
        ms_lin.B.setZero();

        // Clear generated output packets; nonzero entries are assigned below.
        ms_lin.r.setZero();
        ms_lin.C.setZero();
        ms_lin.D.setZero();

        // q
        ms_lin.q(0,0) = w_pos*(2*x - 2*x_ref);
        ms_lin.q(1,0) = w_pos*(2*y - 2*y_ref);
        ms_lin.q(2,0) = theta*tmp_l0;
        ms_lin.q(3,0) = w_vel*(2*v - 2*v_ref);

        // r

        // C
        ms_lin.C(0,0) = tmp_l2*tmp_l4;
        ms_lin.C(0,1) = tmp_l3*tmp_l4;

        // D

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // terminal Q (Mode 0=GN)
        ms_lin.Q(0,0) = tmp_l1;
        ms_lin.Q(1,1) = tmp_l1;
        ms_lin.Q(2,2) = tmp_l0;
        ms_lin.Q(3,3) = 2*w_vel;

        // terminal R (Mode 0=GN)

        // terminal H (Mode 0=GN)

        if constexpr (Mode == 1) {
            T lam_4 = ms_iter.lam(4);
            T tmp_le0 = obs_y - y;
            T tmp_le1 = pow(tmp_le0, 2) + 9.9999999999999995e-7;
            T tmp_le2 = obs_x - x;
            T tmp_le3 = pow(tmp_le2, 2);
            T tmp_le4 = lam_4/pow(tmp_le1 + tmp_le3, 3.0/2.0);
            T tmp_le5 = tmp_le0*tmp_le2*tmp_le4;
            ms_lin.Q(0,0) += -tmp_le1*tmp_le4;
            ms_lin.Q(0,1) += tmp_le5;
            ms_lin.Q(1,0) += tmp_le5;
            ms_lin.Q(1,1) += -tmp_le4*(tmp_le3 + 9.9999999999999995e-7);
        }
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
        T P_1_1 = Vxx(1,1);
        T P_1_2 = Vxx(1,2);
        T P_1_3 = Vxx(1,3);
        T P_2_2 = Vxx(2,2);
        T P_2_3 = Vxx(2,3);
        T P_3_3 = Vxx(3,3);
        T p_0 = Vx(0);
        T p_1 = Vx(1);
        T p_2 = Vx(2);
        T p_3 = Vx(3);
        T A_0_0 = ms_lin.A(0,0);
        T A_0_2 = ms_lin.A(0,2);
        T A_0_3 = ms_lin.A(0,3);
        T A_1_1 = ms_lin.A(1,1);
        T A_1_2 = ms_lin.A(1,2);
        T A_1_3 = ms_lin.A(1,3);
        T A_2_2 = ms_lin.A(2,2);
        T A_2_3 = ms_lin.A(2,3);
        T A_3_3 = ms_lin.A(3,3);
        T B_0_0 = ms_lin.B(0,0);
        T B_0_1 = ms_lin.B(0,1);
        T B_1_0 = ms_lin.B(1,0);
        T B_1_1 = ms_lin.B(1,1);
        T B_2_0 = ms_lin.B(2,0);
        T B_2_1 = ms_lin.B(2,1);
        T B_3_0 = ms_lin.B(3,0);

        // CSE Intermediate Variables
        T tmp_ric0 = A_0_2*P_0_0;
        T tmp_ric1 = A_1_2*P_0_1;
        T tmp_ric2 = A_2_2*P_0_2;
        T tmp_ric3 = A_0_3*P_0_0;
        T tmp_ric4 = A_1_3*P_0_1;
        T tmp_ric5 = A_2_3*P_0_2;
        T tmp_ric6 = A_3_3*P_0_3;
        T tmp_ric7 = A_0_2*P_0_1;
        T tmp_ric8 = A_1_2*P_1_1;
        T tmp_ric9 = A_2_2*P_1_2;
        T tmp_ric10 = A_0_3*P_0_1;
        T tmp_ric11 = A_1_3*P_1_1;
        T tmp_ric12 = A_2_3*P_1_2;
        T tmp_ric13 = A_3_3*P_1_3;
        T tmp_ric14 = tmp_ric0 + tmp_ric1 + tmp_ric2;
        T tmp_ric15 = tmp_ric7 + tmp_ric8 + tmp_ric9;
        T tmp_ric16 = A_0_2*P_0_2 + A_1_2*P_1_2 + A_2_2*P_2_2;
        T tmp_ric17 = B_0_0*P_0_0 + B_1_0*P_0_1 + B_2_0*P_0_2 + B_3_0*P_0_3;
        T tmp_ric18 = B_0_0*P_0_1 + B_1_0*P_1_1 + B_2_0*P_1_2 + B_3_0*P_1_3;
        T tmp_ric19 = B_0_0*P_0_2 + B_1_0*P_1_2 + B_2_0*P_2_2 + B_3_0*P_2_3;
        T tmp_ric20 = B_0_0*P_0_3 + B_1_0*P_1_3 + B_2_0*P_2_3 + B_3_0*P_3_3;
        T tmp_ric21 = B_0_1*P_0_0 + B_1_1*P_0_1 + B_2_1*P_0_2;
        T tmp_ric22 = B_0_1*P_0_1 + B_1_1*P_1_1 + B_2_1*P_1_2;
        T tmp_ric23 = B_0_1*P_0_2 + B_1_1*P_1_2 + B_2_1*P_2_2;

        // Accumulate Results
        ms_ric.Q_bar(0,0) += pow(A_0_0, 2)*P_0_0;
        ms_ric.Q_bar(0,1) += A_0_0*A_1_1*P_0_1;
        ms_ric.Q_bar(0,2) += A_0_0*tmp_ric0 + A_0_0*tmp_ric1 + A_0_0*tmp_ric2;
        ms_ric.Q_bar(0,3) += A_0_0*tmp_ric3 + A_0_0*tmp_ric4 + A_0_0*tmp_ric5 + A_0_0*tmp_ric6;
        ms_ric.Q_bar(1,1) += pow(A_1_1, 2)*P_1_1;
        ms_ric.Q_bar(1,2) += A_1_1*tmp_ric7 + A_1_1*tmp_ric8 + A_1_1*tmp_ric9;
        ms_ric.Q_bar(1,3) += A_1_1*tmp_ric10 + A_1_1*tmp_ric11 + A_1_1*tmp_ric12 + A_1_1*tmp_ric13;
        ms_ric.Q_bar(2,2) += A_0_2*tmp_ric14 + A_1_2*tmp_ric15 + A_2_2*tmp_ric16;
        ms_ric.Q_bar(2,3) += A_0_3*tmp_ric14 + A_1_3*tmp_ric15 + A_2_3*tmp_ric16 + A_3_3*(A_0_2*P_0_3 + A_1_2*P_1_3 + A_2_2*P_2_3);
        ms_ric.Q_bar(3,3) += A_0_3*(tmp_ric3 + tmp_ric4 + tmp_ric5 + tmp_ric6) + A_1_3*(tmp_ric10 + tmp_ric11 + tmp_ric12 + tmp_ric13) + A_2_3*(A_0_3*P_0_2 + A_1_3*P_1_2 + A_2_3*P_2_2 + A_3_3*P_2_3) + A_3_3*(A_0_3*P_0_3 + A_1_3*P_1_3 + A_2_3*P_2_3 + A_3_3*P_3_3);
        ms_ric.R_bar(0,0) += B_0_0*tmp_ric17 + B_1_0*tmp_ric18 + B_2_0*tmp_ric19 + B_3_0*tmp_ric20;
        ms_ric.R_bar(0,1) += B_0_1*tmp_ric17 + B_1_1*tmp_ric18 + B_2_1*tmp_ric19;
        ms_ric.R_bar(1,1) += B_0_1*tmp_ric21 + B_1_1*tmp_ric22 + B_2_1*tmp_ric23;
        ms_ric.H_bar(0,0) += A_0_0*tmp_ric17;
        ms_ric.H_bar(0,1) += A_1_1*tmp_ric18;
        ms_ric.H_bar(0,2) += A_0_2*tmp_ric17 + A_1_2*tmp_ric18 + A_2_2*tmp_ric19;
        ms_ric.H_bar(0,3) += A_0_3*tmp_ric17 + A_1_3*tmp_ric18 + A_2_3*tmp_ric19 + A_3_3*tmp_ric20;
        ms_ric.H_bar(1,0) += A_0_0*tmp_ric21;
        ms_ric.H_bar(1,1) += A_1_1*tmp_ric22;
        ms_ric.H_bar(1,2) += A_0_2*tmp_ric21 + A_1_2*tmp_ric22 + A_2_2*tmp_ric23;
        ms_ric.H_bar(1,3) += A_0_3*tmp_ric21 + A_1_3*tmp_ric22 + A_2_3*tmp_ric23 + A_3_3*(B_0_1*P_0_3 + B_1_1*P_1_3 + B_2_1*P_2_3);
        ms_ric.q_bar(0,0) += A_0_0*p_0;
        ms_ric.q_bar(1,0) += A_1_1*p_1;
        ms_ric.q_bar(2,0) += A_0_2*p_0 + A_1_2*p_1 + A_2_2*p_2;
        ms_ric.q_bar(3,0) += A_0_3*p_0 + A_1_3*p_1 + A_2_3*p_2 + A_3_3*p_3;
        ms_ric.r_bar(0,0) += B_0_0*p_0 + B_1_0*p_1 + B_2_0*p_2 + B_3_0*p_3;
        ms_ric.r_bar(1,0) += B_0_1*p_0 + B_1_1*p_1 + B_2_1*p_2;

        // Fill Lower Triangles (Symmetry)
        ms_ric.Q_bar(1,0) = ms_ric.Q_bar(0,1);
        ms_ric.Q_bar(2,0) = ms_ric.Q_bar(0,2);
        ms_ric.Q_bar(3,0) = ms_ric.Q_bar(0,3);
        ms_ric.Q_bar(2,1) = ms_ric.Q_bar(1,2);
        ms_ric.Q_bar(3,1) = ms_ric.Q_bar(1,3);
        ms_ric.Q_bar(3,2) = ms_ric.Q_bar(2,3);
        ms_ric.R_bar(1,0) = ms_ric.R_bar(0,1);

    }

};

} // namespace minisolver
