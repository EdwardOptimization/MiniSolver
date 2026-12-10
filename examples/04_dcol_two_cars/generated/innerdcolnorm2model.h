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

struct InnerDcolNorm2Model {
    // --- Constants ---
    static const int NX=1;
    static const int NU=5;
    static const int NC=10;
    static const int NC_BOX=0;
    static const int NC_GEN=10;
    static const int NP=6;

    static constexpr std::uint64_t model_fingerprint = 0x8a4b2c24ae90cd87ull;

    static constexpr IntegratorType generated_integrator = IntegratorType::EULER_EXPLICIT;

    static constexpr std::array<bool, NC> constraint_has_l1 = {false, false, false, false, false, false, false, false, false, false};
    static constexpr std::array<bool, NC> constraint_has_l2 = {false, false, false, false, false, false, false, false, false, false};
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;
    static constexpr std::array<ConstraintRowMeta, NC> constraint_row_meta = {{
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 0, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 1, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 2, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 3, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 4, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 5, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 6, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 7, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 8, 0.0},
        ConstraintRowMeta{ConstraintRowKind::GENERAL, 9, 0.0}
    }};


    // --- Name Arrays ---
    static constexpr std::array<const char*, NX> state_names = {
        "dummy",
    };

    static constexpr std::array<const char*, NU> control_names = {
        "p1x",
        "p1y",
        "p2x",
        "p2y",
        "alpha",
    };

    static constexpr std::array<const char*, NP> param_names = {
        "x1",
        "y1",
        "theta1",
        "x2",
        "y2",
        "theta2",
    };


    // --- Continuous Dynamics ---
    template<typename T>
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
        (void)x_in;
        (void)u_in;
        (void)p_in;

        MSVec<T, NX> xdot;
        xdot(0) = 0;
        return xdot;

    }

    // --- Continuous Dynamics Jacobians (for implicit integrators) ---
    template<typename T>
    static ContinuousJacobians<T, NX, NU> jacobian_continuous(
        const MSVec<T, NX>& x_in,
        const MSVec<T, NU>& u_in,
        const MSVec<T, NP>& p_in)
    {
        (void)x_in;
        (void)u_in;
        (void)p_in;

        ContinuousJacobians<T, NX, NU> jac;

        // Clear continuous Jacobian packets; nonzero entries are assigned below.
        jac.Jx.setZero();
        jac.Ju.setZero();

        // Jx = df/dx

        // Ju = df/du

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
        T p1x = ms_iter.u(0);
        T p1y = ms_iter.u(1);
        T p2x = ms_iter.u(2);
        T p2y = ms_iter.u(3);
        T alpha = ms_iter.u(4);
        T x1 = ms_prob.p(0);
        T y1 = ms_prob.p(1);
        T theta1 = ms_prob.p(2);
        T x2 = ms_prob.p(3);
        T y2 = ms_prob.p(4);
        T theta2 = ms_prob.p(5);

        T tmp_v0 = 2.25*alpha;
        T tmp_v1 = -tmp_v0;
        T tmp_v2 = cos(theta1);
        T tmp_v3 = p1x - x1;
        T tmp_v4 = sin(theta1);
        T tmp_v5 = p1y - y1;
        T tmp_v6 = tmp_v2*tmp_v3 + tmp_v4*tmp_v5;
        T tmp_v7 = 0.94999999999999996*alpha;
        T tmp_v8 = tmp_v3*tmp_v4;
        T tmp_v9 = tmp_v2*tmp_v5;
        T tmp_v10 = cos(theta2);
        T tmp_v11 = p2x - x2;
        T tmp_v12 = sin(theta2);
        T tmp_v13 = p2y - y2;
        T tmp_v14 = tmp_v10*tmp_v11 + tmp_v12*tmp_v13;
        T tmp_v15 = tmp_v11*tmp_v12;
        T tmp_v16 = tmp_v10*tmp_v13;
        ms_iter.cost_unscaled = 1.0e-8*pow(alpha, 2) + alpha + 1.0e-8*pow(p1x, 2) + 1.0e-8*pow(p1y, 2) + 1.0e-8*pow(p2x, 2) + 1.0e-8*pow(p2y, 2);
        ms_iter.cost = ms_iter.cost_unscaled;

        // g_unscaled
        ms_iter.g_unscaled(0,0) = tmp_v1 + tmp_v6;
        ms_iter.g_unscaled(1,0) = -tmp_v0 - tmp_v6;
        ms_iter.g_unscaled(2,0) = -tmp_v7 - tmp_v8 + tmp_v9;
        ms_iter.g_unscaled(3,0) = -tmp_v7 + tmp_v8 - tmp_v9;
        ms_iter.g_unscaled(4,0) = tmp_v1 + tmp_v14;
        ms_iter.g_unscaled(5,0) = -tmp_v0 - tmp_v14;
        ms_iter.g_unscaled(6,0) = -tmp_v15 + tmp_v16 - tmp_v7;
        ms_iter.g_unscaled(7,0) = tmp_v15 - tmp_v16 - tmp_v7;
        ms_iter.g_unscaled(8,0) = -1.0*alpha + sqrt(pow(p1x - p2x, 2) + pow(p1y - p2y, 2) + 1.0e-10);
        ms_iter.g_unscaled(9,0) = -alpha;
        ms_iter.g_true = ms_iter.g_unscaled;
        ms_iter.g_val = ms_iter.g_unscaled;

    }

    template<typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& ms_iter,
        const StageProblemData<T, NC, NP>& ms_prob)
    {
        (void)ms_prob;

        ms_iter.cost_unscaled = 0;
        ms_iter.cost = ms_iter.cost_unscaled;

        // Clear generated output packets; nonzero entries are assigned below.
        ms_iter.g_unscaled.setZero();

        // g_unscaled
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
        T dummy = ms_iter.x(0);

        switch(type) {
            case IntegratorType::EULER_EXPLICIT:
            {
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = dummy;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                return;
            }
            case IntegratorType::RUNGE_KUTTA_2:
            {
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = dummy;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
                return;
            }
            case IntegratorType::RUNGE_KUTTA_4:
            {
                if constexpr (WriteResidual) {
                    ms_out_iter->f_resid(0) = dummy;
                }

                // Clear dynamics Jacobian A; nonzero entries are assigned below.
                ms_lin.A.setZero();
                ms_lin.A(0,0) = 1;

                // Clear dynamics Jacobian B; nonzero entries are assigned below.
                ms_lin.B.setZero();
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
        T p1x = ms_iter.u(0);
        T p1y = ms_iter.u(1);
        T p2x = ms_iter.u(2);
        T p2y = ms_iter.u(3);
        T alpha = ms_iter.u(4);
        T theta1 = ms_prob.p(2);
        T theta2 = ms_prob.p(5);

        T tmp_l0 = cos(theta1);
        T tmp_l1 = sin(theta1);
        T tmp_l2 = -tmp_l0;
        T tmp_l3 = -tmp_l1;
        T tmp_l4 = cos(theta2);
        T tmp_l5 = sin(theta2);
        T tmp_l6 = -tmp_l4;
        T tmp_l7 = -tmp_l5;
        T tmp_l8 = p1x - p2x;
        T tmp_l9 = p1y - p2y;
        T tmp_l10 = pow(pow(tmp_l8, 2) + pow(tmp_l9, 2) + 1.0e-10, -1.0/2.0);

        // Clear generated output packets; nonzero entries are assigned below.
        ms_lin.q.setZero();
        ms_lin.C.setZero();
        ms_lin.D.setZero();

        // q

        // r
        ms_lin.r(0,0) = 2.0e-8*p1x;
        ms_lin.r(1,0) = 2.0e-8*p1y;
        ms_lin.r(2,0) = 2.0e-8*p2x;
        ms_lin.r(3,0) = 2.0e-8*p2y;
        ms_lin.r(4,0) = 2.0e-8*alpha + 1;

        // C

        // D
        ms_lin.D(0,0) = tmp_l0;
        ms_lin.D(0,1) = tmp_l1;
        ms_lin.D(0,4) = -2.25;
        ms_lin.D(1,0) = tmp_l2;
        ms_lin.D(1,1) = tmp_l3;
        ms_lin.D(1,4) = -2.25;
        ms_lin.D(2,0) = tmp_l3;
        ms_lin.D(2,1) = tmp_l0;
        ms_lin.D(2,4) = -0.94999999999999996;
        ms_lin.D(3,0) = tmp_l1;
        ms_lin.D(3,1) = tmp_l2;
        ms_lin.D(3,4) = -0.94999999999999996;
        ms_lin.D(4,2) = tmp_l4;
        ms_lin.D(4,3) = tmp_l5;
        ms_lin.D(4,4) = -2.25;
        ms_lin.D(5,2) = tmp_l6;
        ms_lin.D(5,3) = tmp_l7;
        ms_lin.D(5,4) = -2.25;
        ms_lin.D(6,2) = tmp_l7;
        ms_lin.D(6,3) = tmp_l4;
        ms_lin.D(6,4) = -0.94999999999999996;
        ms_lin.D(7,2) = tmp_l5;
        ms_lin.D(7,3) = tmp_l6;
        ms_lin.D(7,4) = -0.94999999999999996;
        ms_lin.D(8,0) = tmp_l10*tmp_l8;
        ms_lin.D(8,1) = tmp_l10*tmp_l9;
        ms_lin.D(8,2) = -tmp_l10*tmp_l8;
        ms_lin.D(8,3) = -tmp_l10*tmp_l9;
        ms_lin.D(8,4) = -1.0;
        ms_lin.D(9,4) = -1;

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // Q (Mode 0=GN)

        // R (Mode 0=GN)
        ms_lin.R(0,0) = 2.0e-8;
        ms_lin.R(1,1) = 2.0e-8;
        ms_lin.R(2,2) = 2.0e-8;
        ms_lin.R(3,3) = 2.0e-8;
        ms_lin.R(4,4) = 2.0e-8;

        // H (Mode 0=GN)

        if constexpr (Mode == 1) {
            T lam_8 = ms_iter.lam(8);
            T tmp_le0 = p1y - p2y;
            T tmp_le1 = pow(tmp_le0, 2) + 1.0e-10;
            T tmp_le2 = p1x - p2x;
            T tmp_le3 = pow(tmp_le2, 2);
            T tmp_le4 = lam_8/pow(tmp_le1 + tmp_le3, 3.0/2.0);
            T tmp_le5 = tmp_le1*tmp_le4;
            T tmp_le6 = tmp_le0*tmp_le2*tmp_le4;
            T tmp_le7 = -tmp_le6;
            T tmp_le8 = -tmp_le1*tmp_le4;
            T tmp_le9 = tmp_le3 + 1.0e-10;
            T tmp_le10 = tmp_le4*tmp_le9;
            T tmp_le11 = -tmp_le4*tmp_le9;
            ms_lin.R(0,0) += tmp_le5;
            ms_lin.R(0,1) += tmp_le7;
            ms_lin.R(0,2) += tmp_le8;
            ms_lin.R(0,3) += tmp_le6;
            ms_lin.R(1,0) += tmp_le7;
            ms_lin.R(1,1) += tmp_le10;
            ms_lin.R(1,2) += tmp_le6;
            ms_lin.R(1,3) += tmp_le11;
            ms_lin.R(2,0) += tmp_le8;
            ms_lin.R(2,1) += tmp_le6;
            ms_lin.R(2,2) += tmp_le5;
            ms_lin.R(2,3) += tmp_le7;
            ms_lin.R(3,0) += tmp_le6;
            ms_lin.R(3,1) += tmp_le11;
            ms_lin.R(3,2) += tmp_le7;
            ms_lin.R(3,3) += tmp_le10;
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

        // Terminal stage has no outgoing dynamics transition.
        ms_lin.A.setZero();
        ms_lin.B.setZero();

        // Clear generated output packets; nonzero entries are assigned below.
        ms_lin.q.setZero();
        ms_lin.r.setZero();
        ms_lin.C.setZero();
        ms_lin.D.setZero();

        // q

        // r

        // C

        // D

        // Clear Hessian packets; nonzero entries are assigned below.
        ms_lin.Q.setZero();
        ms_lin.R.setZero();
        ms_lin.H.setZero();

        // terminal Q (Mode 0=GN)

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
        T p_0 = Vx(0);
        T A_0_0 = ms_lin.A(0,0);

        // CSE Intermediate Variables

        // Accumulate Results
        ms_ric.Q_bar(0,0) += pow(A_0_0, 2)*P_0_0;
        ms_ric.q_bar(0,0) += A_0_0*p_0;

        // Fill Lower Triangles (Symmetry)
        ms_ric.R_bar(1,0) = ms_ric.R_bar(0,1);
        ms_ric.R_bar(2,0) = ms_ric.R_bar(0,2);
        ms_ric.R_bar(3,0) = ms_ric.R_bar(0,3);
        ms_ric.R_bar(4,0) = ms_ric.R_bar(0,4);
        ms_ric.R_bar(2,1) = ms_ric.R_bar(1,2);
        ms_ric.R_bar(3,1) = ms_ric.R_bar(1,3);
        ms_ric.R_bar(4,1) = ms_ric.R_bar(1,4);
        ms_ric.R_bar(3,2) = ms_ric.R_bar(2,3);
        ms_ric.R_bar(4,2) = ms_ric.R_bar(2,4);
        ms_ric.R_bar(4,3) = ms_ric.R_bar(3,4);

    }

};

} // namespace minisolver
