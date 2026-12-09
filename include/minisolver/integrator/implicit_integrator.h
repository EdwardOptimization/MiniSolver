#pragma once

#include "minisolver/core/error_policy.h"
#include "minisolver/core/model_traits.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/integrator/newton_solver.h"
#include "minisolver/integrator/numerical_jacobian.h"
#include "minisolver/matrix/matrix_defs.h"

#include <limits>
#include <type_traits>

namespace minisolver {

namespace detail {
    template <typename M, typename T, typename = void>
    struct has_jacobian_continuous : std::false_type { };

    template <typename M, typename T>
    struct has_jacobian_continuous<M, T,
        std::void_t<decltype(M::template jacobian_continuous<T>(std::declval<MSVec<T, M::NX>>(),
            std::declval<MSVec<T, M::NU>>(), std::declval<MSVec<T, M::NP>>()))>> : std::true_type {
    };

    template <typename M, typename T>
    inline constexpr bool has_jacobian_continuous_v = has_jacobian_continuous<M, T>::value;

    template <typename M, typename T, typename = void>
    struct has_dynamics_continuous : std::false_type { };

    template <typename M, typename T>
    struct has_dynamics_continuous<M, T,
        std::void_t<decltype(M::template dynamics_continuous<T>(std::declval<MSVec<T, M::NX>>(),
            std::declval<MSVec<T, M::NU>>(), std::declval<MSVec<T, M::NP>>()))>> : std::true_type {
    };

    template <typename M, typename T>
    inline constexpr bool has_dynamics_continuous_v = has_dynamics_continuous<M, T>::value;

    template <typename M, typename = void> struct has_eval_dynamics_combined : std::false_type { };

    template <typename M>
    struct has_eval_dynamics_combined<M,
        std::void_t<decltype(M::template eval_dynamics_combined<double>(
            std::declval<StageIterate<double, M::NX, M::NU, M::NC>&>(),
            std::declval<const StageProblemData<double, M::NC, M::NP>&>(),
            std::declval<IntegratorType>(), std::declval<double>(),
            std::declval<StageLinearization<double, M::NX, M::NU, M::NC>&>()))>> : std::true_type {
    };

    template <typename M>
    inline constexpr bool has_eval_dynamics_combined_v = has_eval_dynamics_combined<M>::value;

    inline bool is_implicit_integrator(IntegratorType type)
    {
        return type == IntegratorType::EULER_IMPLICIT || type == IntegratorType::GAUSS_LEGENDRE_2
            || type == IntegratorType::GAUSS_LEGENDRE_4;
    }
} // namespace detail

// Implicit integrator: Newton-based solvers for stiff or implicit ODEs.
// Stateless, all static methods. Model must provide dynamics_continuous().
template <typename Model> class ImplicitIntegrator {
public:
    static const int NX = Model::NX;
    static const int NU = Model::NU;
    static const int NC = Model::NC;
    static const int NP = Model::NP;

    using IterStage = StageIterate<double, NX, NU, NC>;
    using ProbStage = StageProblemData<double, NC, NP>;
    using LinStage = StageLinearization<double, NX, NU, NC>;

    // Full dynamics evaluation (writes f_resid to iter and discrete A, B to lin).
    static void compute_dynamics(IterStage& iter, const ProbStage& prob, IntegratorType type,
        double dt, LinStage& lin, const NewtonConfig& config = {})
    {
        switch (type) {
        case IntegratorType::EULER_IMPLICIT:
            backward_euler(iter.x, iter.u, prob.p, dt, config, &iter.f_resid, lin);
            break;
        case IntegratorType::GAUSS_LEGENDRE_2:
            implicit_midpoint(iter.x, iter.u, prob.p, dt, config, &iter.f_resid, lin);
            break;
        case IntegratorType::GAUSS_LEGENDRE_4:
            compute_gauss_legendre_2(iter.x, iter.u, prob.p, dt, config, &iter.f_resid, lin);
            break;
        default:
            detail::reject_invalid_argument(
                "ImplicitIntegrator received unsupported integrator type");
        }
    }

    // Linearization-only entry (reads const iter, reuses converged iter.f_resid when valid for
    // 1-stage implicit methods so Newton is not re-run after an accepted line-search trial).
    static void eval_dynamics_linearization(const IterStage& iter, const ProbStage& prob,
        IntegratorType type, double dt, LinStage& lin, const NewtonConfig& config = {})
    {
        switch (type) {
        case IntegratorType::EULER_IMPLICIT:
            backward_euler(iter.x, iter.u, prob.p, dt, config, nullptr, lin, &iter.f_resid);
            break;
        case IntegratorType::GAUSS_LEGENDRE_2:
            implicit_midpoint(iter.x, iter.u, prob.p, dt, config, nullptr, lin, &iter.f_resid);
            break;
        case IntegratorType::GAUSS_LEGENDRE_4:
            compute_gauss_legendre_2(iter.x, iter.u, prob.p, dt, config, nullptr, lin);
            break;
        default:
            detail::reject_invalid_argument(
                "ImplicitIntegrator received unsupported integrator type");
        }
    }

    // Standalone state-only integrate (used in rollout_dynamics and value-only line-search trials;
    // skips sensitivity LU factorization completely).
    static MSVec<double, NX> integrate(const MSVec<double, NX>& x, const MSVec<double, NU>& u,
        const MSVec<double, NP>& p, double dt, IntegratorType type, const NewtonConfig& config = {})
    {
        MSVec<double, NX> z = x;

        if (type == IntegratorType::GAUSS_LEGENDRE_2) {
            auto eval = [&](const MSVec<double, NX>& z_in, MSVec<double, NX>& F,
                            MSMat<double, NX, NX>& J) {
                MSVec<double, NX> m = (x + z_in) * 0.5;
                auto jac = get_continuous_jacobians(m, u, p);
                F = z_in - x - Model::dynamics_continuous(m, u, p) * dt;
                J = MSMat<double, NX, NX>::Identity() - jac.Jx * (dt * 0.5);
            };
            NewtonSolver<double, NX> ns;
            if (!ns.solve(z, eval, config)) {
                return invalid_state();
            }
        } else if (type == IntegratorType::GAUSS_LEGENDRE_4) {
            constexpr int N2 = 2 * NX;
            constexpr double sqrt3 = 1.7320508075688772;
            constexpr double a11 = 0.25;
            constexpr double a12 = 0.25 - sqrt3 / 6.0;
            constexpr double a21 = 0.25 + sqrt3 / 6.0;
            constexpr double a22 = 0.25;

            MSVec<double, NX> f0 = Model::dynamics_continuous(x, u, p);
            MSVec<double, N2> K;
            K.template head<NX>() = f0;
            K.template tail<NX>() = f0;

            auto eval = [&](const MSVec<double, N2>& K_in, MSVec<double, N2>& F,
                            MSMat<double, N2, N2>& J) {
                auto k1 = K_in.template head<NX>();
                auto k2 = K_in.template tail<NX>();
                MSVec<double, NX> s1 = x + (k1 * a11 + k2 * a12) * dt;
                MSVec<double, NX> s2 = x + (k1 * a21 + k2 * a22) * dt;
                auto jac1 = get_continuous_jacobians(s1, u, p);
                auto jac2 = get_continuous_jacobians(s2, u, p);
                F.template head<NX>() = k1 - Model::dynamics_continuous(s1, u, p);
                F.template tail<NX>() = k2 - Model::dynamics_continuous(s2, u, p);
                MSMat<double, NX, NX> I_NX = MSMat<double, NX, NX>::Identity();
                J.template block<NX, NX>(0, 0) = I_NX - jac1.Jx * (dt * a11);
                J.template block<NX, NX>(0, NX) = -jac1.Jx * (dt * a12);
                J.template block<NX, NX>(NX, 0) = -jac2.Jx * (dt * a21);
                J.template block<NX, NX>(NX, NX) = I_NX - jac2.Jx * (dt * a22);
            };

            NewtonSolver<double, N2> ns;
            if (!ns.solve(K, eval, config)) {
                return invalid_state();
            }
            auto k1 = K.template head<NX>();
            auto k2 = K.template tail<NX>();
            z = x + (k1 + k2) * (dt * 0.5);
        } else if (type == IntegratorType::EULER_IMPLICIT) {
            auto eval = [&](const MSVec<double, NX>& z_in, MSVec<double, NX>& F,
                            MSMat<double, NX, NX>& J) {
                auto jac = get_continuous_jacobians(z_in, u, p);
                F = z_in - x - Model::dynamics_continuous(z_in, u, p) * dt;
                J = MSMat<double, NX, NX>::Identity() - jac.Jx * dt;
            };
            NewtonSolver<double, NX> ns;
            if (!ns.solve(z, eval, config)) {
                return invalid_state();
            }
        } else {
            detail::reject_invalid_argument(
                "ImplicitIntegrator received unsupported integrator type");
        }
        return z;
    }

private:
    static ContinuousJacobians<double, NX, NU> get_continuous_jacobians(
        const MSVec<double, NX>& x, const MSVec<double, NU>& u, const MSVec<double, NP>& p)
    {
        if constexpr (detail::has_jacobian_continuous_v<Model, double>) {
            return Model::jacobian_continuous(x, u, p);
        } else {
            return compute_numerical_jacobian<Model, double>(x, u, p);
        }
    }

    static bool invert_matrix(const MSMat<double, NX, NX>& M, MSMat<double, NX, NX>& M_inv)
    {
        MSMat<double, NX, NX> I = MSMat<double, NX, NX>::Identity();
        return MatOps::lu_solve_matrix(M, I, M_inv);
    }

    static void mark_jacobians_invalid(LinStage& lin)
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < NX; ++i) {
            for (int j = 0; j < NX; ++j) {
                lin.A(i, j) = nan;
            }
            for (int j = 0; j < NU; ++j) {
                lin.B(i, j) = nan;
            }
        }
    }

    static MSVec<double, NX> invalid_state()
    {
        MSVec<double, NX> z;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < NX; ++i) {
            z(i) = nan;
        }
        return z;
    }

    static void mark_dynamics_invalid(MSVec<double, NX>* f_out, LinStage& lin)
    {
        if (f_out) {
            *f_out = invalid_state();
        }
        mark_jacobians_invalid(lin);
    }

    // --- Backward Euler ---
    static void backward_euler(const MSVec<double, NX>& x, const MSVec<double, NU>& u,
        const MSVec<double, NP>& p, double dt, const NewtonConfig& config, MSVec<double, NX>* f_out,
        LinStage& lin, const MSVec<double, NX>* cached_z = nullptr)
    {
        MSVec<double, NX> z = x;
        bool converged = false;

        if (cached_z && MatOps::all_finite(*cached_z)) {
            const MSVec<double, NX> resid
                = (*cached_z) - x - Model::dynamics_continuous(*cached_z, u, p) * dt;
            if (MatOps::all_finite(resid) && MatOps::norm_inf(resid) < config.tol) {
                z = *cached_z;
                converged = true;
            }
        }

        if (!converged) {
            auto eval = [&](const MSVec<double, NX>& z_in, MSVec<double, NX>& F,
                            MSMat<double, NX, NX>& J) {
                auto jac = get_continuous_jacobians(z_in, u, p);
                F = z_in - x - Model::dynamics_continuous(z_in, u, p) * dt;
                J = MSMat<double, NX, NX>::Identity() - jac.Jx * dt;
            };
            NewtonSolver<double, NX> ns;
            if (!ns.solve(z, eval, config)) {
                mark_dynamics_invalid(f_out, lin);
                return;
            }
        }

        if (f_out) {
            *f_out = z;
        }

        auto jac = get_continuous_jacobians(z, u, p);
        MSMat<double, NX, NX> M = MSMat<double, NX, NX>::Identity() - jac.Jx * dt;
        MSMat<double, NX, NX> M_inv;
        if (invert_matrix(M, M_inv)) {
            lin.A = M_inv;
            lin.B.noalias() = M_inv * (jac.Ju * dt);
        } else {
            mark_jacobians_invalid(lin);
        }
    }

    // --- Implicit Midpoint (Gauss-Legendre 1-stage / order 2) ---
    static void implicit_midpoint(const MSVec<double, NX>& x, const MSVec<double, NU>& u,
        const MSVec<double, NP>& p, double dt, const NewtonConfig& config, MSVec<double, NX>* f_out,
        LinStage& lin, const MSVec<double, NX>* cached_z = nullptr)
    {
        MSVec<double, NX> z = x;
        bool converged = false;

        if (cached_z && MatOps::all_finite(*cached_z)) {
            const MSVec<double, NX> m_cand = (x + (*cached_z)) * 0.5;
            const MSVec<double, NX> resid
                = (*cached_z) - x - Model::dynamics_continuous(m_cand, u, p) * dt;
            if (MatOps::all_finite(resid) && MatOps::norm_inf(resid) < config.tol) {
                z = *cached_z;
                converged = true;
            }
        }

        if (!converged) {
            auto eval = [&](const MSVec<double, NX>& z_in, MSVec<double, NX>& F,
                            MSMat<double, NX, NX>& J) {
                MSVec<double, NX> m = (x + z_in) * 0.5;
                auto jac = get_continuous_jacobians(m, u, p);
                F = z_in - x - Model::dynamics_continuous(m, u, p) * dt;
                J = MSMat<double, NX, NX>::Identity() - jac.Jx * (dt * 0.5);
            };
            NewtonSolver<double, NX> ns;
            if (!ns.solve(z, eval, config)) {
                mark_dynamics_invalid(f_out, lin);
                return;
            }
        }

        if (f_out) {
            *f_out = z;
        }

        MSVec<double, NX> m = (x + z) * 0.5;
        auto jac = get_continuous_jacobians(m, u, p);

        MSMat<double, NX, NX> M_minus = MSMat<double, NX, NX>::Identity() - jac.Jx * (dt * 0.5);
        MSMat<double, NX, NX> M_plus = MSMat<double, NX, NX>::Identity() + jac.Jx * (dt * 0.5);
        MSMat<double, NX, NX> M_minus_inv;
        if (invert_matrix(M_minus, M_minus_inv)) {
            lin.A.noalias() = M_minus_inv * M_plus;
            lin.B.noalias() = M_minus_inv * (jac.Ju * dt);
        } else {
            mark_jacobians_invalid(lin);
        }
    }

    // --- Gauss-Legendre 2-stage (order 4) ---
    static void compute_gauss_legendre_2(const MSVec<double, NX>& x, const MSVec<double, NU>& u,
        const MSVec<double, NP>& p, double dt, const NewtonConfig& config, MSVec<double, NX>* f_out,
        LinStage& lin)
    {
        constexpr int N2 = 2 * NX;
        constexpr double sqrt3 = 1.7320508075688772;
        constexpr double a11 = 0.25;
        constexpr double a12 = 0.25 - sqrt3 / 6.0;
        constexpr double a21 = 0.25 + sqrt3 / 6.0;
        constexpr double a22 = 0.25;

        MSVec<double, NX> f0 = Model::dynamics_continuous(x, u, p);
        MSVec<double, N2> K;
        K.template head<NX>() = f0;
        K.template tail<NX>() = f0;

        ContinuousJacobians<double, NX, NU> jac1_final;
        ContinuousJacobians<double, NX, NU> jac2_final;
        bool have_final_jacobians = false;

        auto eval
            = [&](const MSVec<double, N2>& K_in, MSVec<double, N2>& F, MSMat<double, N2, N2>& J) {
                  auto k1 = K_in.template head<NX>();
                  auto k2 = K_in.template tail<NX>();

                  MSVec<double, NX> s1 = x + (k1 * a11 + k2 * a12) * dt;
                  MSVec<double, NX> s2 = x + (k1 * a21 + k2 * a22) * dt;

                  jac1_final = get_continuous_jacobians(s1, u, p);
                  jac2_final = get_continuous_jacobians(s2, u, p);
                  have_final_jacobians = true;

                  MSVec<double, NX> f1 = Model::dynamics_continuous(s1, u, p);
                  MSVec<double, NX> f2 = Model::dynamics_continuous(s2, u, p);

                  F.template head<NX>() = k1 - f1;
                  F.template tail<NX>() = k2 - f2;

                  MSMat<double, NX, NX> I_NX = MSMat<double, NX, NX>::Identity();
                  J.template block<NX, NX>(0, 0) = I_NX - jac1_final.Jx * (dt * a11);
                  J.template block<NX, NX>(0, NX) = -jac1_final.Jx * (dt * a12);
                  J.template block<NX, NX>(NX, 0) = -jac2_final.Jx * (dt * a21);
                  J.template block<NX, NX>(NX, NX) = I_NX - jac2_final.Jx * (dt * a22);
              };

        NewtonSolver<double, N2> ns;
        if (!ns.solve(K, eval, config)) {
            mark_dynamics_invalid(f_out, lin);
            return;
        }

        auto k1 = K.template head<NX>();
        auto k2 = K.template tail<NX>();

        if (f_out) {
            *f_out = x + (k1 + k2) * (dt * 0.5);
        }
        if (!have_final_jacobians) {
            mark_dynamics_invalid(f_out, lin);
            return;
        }

        MSMat<double, N2, N2> JK;
        MSMat<double, NX, NX> I_NX = MSMat<double, NX, NX>::Identity();
        JK.template block<NX, NX>(0, 0) = I_NX - jac1_final.Jx * (dt * a11);
        JK.template block<NX, NX>(0, NX) = -jac1_final.Jx * (dt * a12);
        JK.template block<NX, NX>(NX, 0) = -jac2_final.Jx * (dt * a21);
        JK.template block<NX, NX>(NX, NX) = I_NX - jac2_final.Jx * (dt * a22);

        constexpr int NRHS = NX + NU;
        MSMat<double, N2, NRHS> RHS;
        for (int i = 0; i < NX; ++i) {
            for (int j = 0; j < NX; ++j) {
                RHS(i, j) = jac1_final.Jx(i, j);
                RHS(i + NX, j) = jac2_final.Jx(i, j);
            }
            for (int j = 0; j < NU; ++j) {
                RHS(i, NX + j) = jac1_final.Ju(i, j);
                RHS(i + NX, NX + j) = jac2_final.Ju(i, j);
            }
        }

        MSMat<double, N2, NRHS> dK;
        if (!MatOps::lu_solve_matrix(JK, RHS, dK)) {
            mark_jacobians_invalid(lin);
            return;
        }

        for (int i = 0; i < NX; ++i) {
            for (int j = 0; j < NX; ++j) {
                lin.A(i, j) = (i == j ? 1.0 : 0.0) + (dK(i, j) + dK(i + NX, j)) * (dt * 0.5);
            }
            for (int j = 0; j < NU; ++j) {
                lin.B(i, j) = (dK(i, NX + j) + dK(i + NX, NX + j)) * (dt * 0.5);
            }
        }
    }
};

namespace detail {
    template <typename Model>
    MSVec<double, Model::NX> dispatch_integrate(const MSVec<double, Model::NX>& x,
        const MSVec<double, Model::NU>& u, const MSVec<double, Model::NP>& p, double dt,
        IntegratorType type, const NewtonConfig& newton_config = {})
    {
        if constexpr (has_generated_integrator_v<Model>) {
            if (Model::generated_integrator == IntegratorType::DISCRETE
                && type != IntegratorType::DISCRETE) {
                reject_invalid_argument("Next(state) dynamics require IntegratorType::DISCRETE");
            }
        }
        if (is_implicit_integrator(type)) {
            if constexpr (has_dynamics_continuous_v<Model, double>) {
                return ImplicitIntegrator<Model>::integrate(x, u, p, dt, type, newton_config);
            } else {
                reject_invalid_argument(
                    "Implicit integrator requires Model::dynamics_continuous()");
            }
        }
        return Model::integrate(x, u, p, dt, type);
    }

    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    void dispatch_compute_dynamics(IterStage& iter, const ProbStage& prob, IntegratorType type,
        double dt, LinStage& lin, const NewtonConfig& newton_config = {})
    {
        if constexpr (has_generated_integrator_v<Model>) {
            if (Model::generated_integrator == IntegratorType::DISCRETE
                && type != IntegratorType::DISCRETE) {
                reject_invalid_argument("Next(state) dynamics require IntegratorType::DISCRETE");
            }
        }
        if (is_implicit_integrator(type)) {
            if constexpr (has_dynamics_continuous_v<Model, double>) {
                ImplicitIntegrator<Model>::compute_dynamics(
                    iter, prob, type, dt, lin, newton_config);
                return;
            } else {
                reject_invalid_argument(
                    "Implicit integrator requires Model::dynamics_continuous()");
            }
        }
        if constexpr (has_eval_dynamics_combined_v<Model>) {
            Model::template eval_dynamics_combined<double>(iter, prob, type, dt, lin);
        } else {
            iter.f_resid = Model::integrate(iter.x, iter.u, prob.p, dt, type);
            Model::template eval_dynamics_linearization<double>(iter, prob, type, dt, lin);
        }
    }

    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    void dispatch_dynamics_linearization(const IterStage& iter, const ProbStage& prob,
        IntegratorType type, double dt, LinStage& lin, const NewtonConfig& newton_config = {})
    {
        if constexpr (has_generated_integrator_v<Model>) {
            if (Model::generated_integrator == IntegratorType::DISCRETE
                && type != IntegratorType::DISCRETE) {
                reject_invalid_argument("Next(state) dynamics require IntegratorType::DISCRETE");
            }
        }
        if (is_implicit_integrator(type)) {
            if constexpr (has_dynamics_continuous_v<Model, double>) {
                ImplicitIntegrator<Model>::eval_dynamics_linearization(
                    iter, prob, type, dt, lin, newton_config);
                return;
            } else {
                reject_invalid_argument(
                    "Implicit integrator requires Model::dynamics_continuous()");
            }
        }
        Model::template eval_dynamics_linearization<double>(iter, prob, type, dt, lin);
    }
} // namespace detail

} // namespace minisolver
