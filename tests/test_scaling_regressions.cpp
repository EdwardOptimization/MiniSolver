/**
 * @file test_scaling_regressions.cpp
 * @brief Evidence cases for future scaling / normalization work.
 */

#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/solver/solver.h"
#include "solver_internal_access.h"
#include "test_reference_config.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace minisolver;

namespace {

template <int Scale> struct EquivalentConstraintScaleModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 2;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0, 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0, 0 };

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T physical_residual = kp.x(0) - static_cast<T>(1.0);
        kp.g_val(0) = physical_residual;
        kp.g_val(1) = static_cast<T>(Scale) * physical_residual;
        kp.C(0, 0) = 1.0;
        kp.C(1, 0) = static_cast<T>(Scale);
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = kp.x(0) * kp.x(0);
        kp.q(0) = static_cast<T>(2.0) * kp.x(0);
        kp.r.setZero();
        kp.Q(0, 0) = 2.0;
        kp.R.setIdentity();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

using WellScaledEquivalentModel = EquivalentConstraintScaleModel<1>;
using BadlyScaledEquivalentModel = EquivalentConstraintScaleModel<1000>;

struct LargeObjectiveCurvatureModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        (void)kp;
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost
            = static_cast<T>(50.0) * kp.x(0) * kp.x(0) + static_cast<T>(12.5) * kp.u(0) * kp.u(0);
        kp.q(0) = static_cast<T>(100.0) * kp.x(0);
        kp.r(0) = static_cast<T>(25.0) * kp.u(0);
        kp.Q(0, 0) = 100.0;
        kp.R(0, 0) = 25.0;
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct ObjectiveScalingEquivalenceModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>&, const MSVec<T, NU>& u, const MSVec<T, NP>&, double, IntegratorType)
    {
        MSVec<T, NX> next;
        next(0) = u(0);
        return next;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid(0) = kp.u(0);
        kp.A.setZero();
        kp.B(0, 0) = T(1.0);
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        (void)kp;
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0.5) * kp.u(0) * kp.u(0);
        kp.q.setZero();
        kp.r(0) = kp.u(0);
        kp.Q.setZero();
        kp.R(0, 0) = T(1.0);
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }

    template <typename T> static void compute_terminal_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T error = kp.x(0) - T(1.0);
        kp.cost = T(50.0) * error * error;
        kp.q(0) = T(100.0) * error;
        kp.r.setZero();
        kp.Q(0, 0) = T(100.0);
        kp.R.setZero();
        kp.H.setZero();
    }

    template <typename T> static void compute_terminal_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_terminal_cost_gn(kp);
    }
};

struct ObjectiveScalingActiveConstraintModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>&, const MSVec<T, NU>& u, const MSVec<T, NP>&, double, IntegratorType)
    {
        MSVec<T, NX> next;
        next(0) = u(0);
        return next;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid(0) = kp.u(0);
        kp.A.setZero();
        kp.B(0, 0) = T(1.0);
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val(0) = kp.u(0);
        kp.C.setZero();
        kp.D(0, 0) = T(1.0);
    }

    template <typename T> static void compute_terminal_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val(0) = T(-1.0);
        kp.C.setZero();
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0.0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setZero();
        kp.R.setZero();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }

    template <typename T> static void compute_terminal_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T error = kp.x(0) - T(1.0);
        kp.cost = T(0.5) * error * error;
        kp.q(0) = error;
        kp.r.setZero();
        kp.Q(0, 0) = T(1.0);
        kp.R.setZero();
        kp.H.setZero();
    }

    template <typename T> static void compute_terminal_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_terminal_cost_gn(kp);
    }
};

struct CombinedScalingActiveConstraintModel : ObjectiveScalingActiveConstraintModel {
    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val(0) = T(10.0) * kp.u(0);
        kp.C.setZero();
        kp.D(0, 0) = T(10.0);
    }
};

struct OverflowObjectiveCurvatureModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        (void)kp;
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T huge = std::numeric_limits<T>::max();
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q(0, 0) = huge;
        kp.R(0, 0) = T(1);
        kp.H(0, 0) = huge;
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct NaNObjectiveCurvatureModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        (void)kp;
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q(0, 0) = std::numeric_limits<T>::quiet_NaN();
        kp.R(0, 0) = T(1);
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct NaNConstraintScaleModel {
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
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val(0) = T(0);
        kp.C(0, 0) = std::numeric_limits<T>::quiet_NaN();
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setIdentity();
        kp.R.setIdentity();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct RowScaledSocConstraintModel {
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
    static void compute_soc_constraints(
        const KnotPoint<T, NX, NU, NC, NP>&, KnotPoint<T, NX, NU, NC, NP>& trial)
    {
        trial.g_val(0) = T(8.0);
    }
};

struct RowScaledL2SoftMetricModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0 };
    static constexpr std::array<bool, NC> constraint_has_l1 = { false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { true };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.l1_weight(0) = T(0);
        kp.l2_weight(0) = T(2.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T scaled_physical_residual = static_cast<T>(1000.0) * (kp.x(0) - static_cast<T>(1.0));
        kp.g_val(0) = scaled_physical_residual;
        kp.C(0, 0) = static_cast<T>(1000.0);
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setIdentity();
        kp.R.setIdentity();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct RowScaledL1SoftMetricModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0 };
    static constexpr std::array<bool, NC> constraint_has_l1 = { true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = false;

    template <typename T>
    static void update_soft_constraint_weights(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.l1_weight(0) = T(2.0);
        kp.l2_weight(0) = T(0.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T scaled_physical_residual = static_cast<T>(1000.0) * (kp.x(0) - static_cast<T>(1.0));
        kp.g_val(0) = scaled_physical_residual;
        kp.C(0, 0) = static_cast<T>(1000.0);
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setIdentity();
        kp.R.setIdentity();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

struct RowScaledMixedSoftMetricModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<double, NC> constraint_weights = { 0.0 };
    static constexpr std::array<int, NC> constraint_types = { 0 };
    static constexpr std::array<bool, NC> constraint_has_l1 = { true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { true };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.l1_weight(0) = T(2.0);
        kp.l2_weight(0) = T(3.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T scaled_physical_residual = static_cast<T>(1000.0) * (kp.x(0) - static_cast<T>(1.0));
        kp.g_val(0) = scaled_physical_residual;
        kp.C(0, 0) = static_cast<T>(1000.0);
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setIdentity();
        kp.R.setIdentity();
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }
};

template <bool HasL1, bool HasL2> struct SoftScalingEquivalenceModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1 = { HasL1 };
    static constexpr std::array<bool, NC> constraint_has_l2 = { HasL2 };
    static constexpr bool any_l1_constraints = HasL1;
    static constexpr bool any_l2_constraints = HasL2;
    static constexpr double raw_l1_weight = HasL1 ? (HasL2 ? 0.05 : 0.1) : 0.0;
    static constexpr double raw_l2_weight = HasL2 ? (HasL1 ? 0.005 : 0.01) : 0.0;

    template <typename T>
    static void update_soft_constraint_weights(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.l1_weight(0) = T(raw_l1_weight);
        kp.l2_weight(0) = T(raw_l2_weight);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void compute_dynamics(KnotPoint<T, NX, NU, NC, NP>& kp, IntegratorType, double)
    {
        kp.f_resid = kp.x;
        kp.A.setIdentity();
        kp.B.setZero();
    }

    template <typename T> static void compute_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val(0) = T(10.0) * kp.u(0);
        kp.C.setZero();
        kp.D(0, 0) = T(10.0);
    }

    template <typename T> static void compute_terminal_constraints(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.g_val.setZero();
        kp.C.setZero();
        kp.D.setZero();
    }

    template <typename T> static void compute_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        const T error = kp.u(0) - T(2.0);
        kp.cost = T(0.5) * error * error;
        kp.q.setZero();
        kp.r(0) = error;
        kp.Q.setZero();
        kp.R(0, 0) = T(1.0);
        kp.H.setZero();
    }

    template <typename T> static void compute_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_cost_gn(kp);
    }

    template <typename T> static void compute_terminal_cost_gn(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        kp.cost = T(0.0);
        kp.q.setZero();
        kp.r.setZero();
        kp.Q.setZero();
        kp.R.setZero();
        kp.H.setZero();
    }

    template <typename T> static void compute_terminal_cost_exact(KnotPoint<T, NX, NU, NC, NP>& kp)
    {
        compute_terminal_cost_gn(kp);
    }
};

template <typename Model>
double solve_soft_scaling_equivalence(ConstraintScalingMethod constraint_scaling,
    ObjectiveScalingMethod objective_scaling = ObjectiveScalingMethod::NONE,
    double objective_scale_max = 1.0)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = constraint_scaling;
    config.objective_scaling = objective_scaling;
    config.objective_scale_max = objective_scale_max;
    config.max_iters = 80;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-7;
    config.mu_final = 1e-8;

    MiniSolver<Model, 2> solver(1, Backend::CPU_SERIAL, config);
    EXPECT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);

    const SolverStatus status = solver.solve();
    EXPECT_TRUE(status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE)
        << status_to_string(status);

    double control = 0.0;
    EXPECT_EQ(solver.get_control(0, 0, control), ApiStatus::OK);
    return control;
}

struct ObjectiveScalingSolution {
    SolverStatus status = SolverStatus::UNSOLVED;
    double control = 0.0;
    double terminal_state = 0.0;
    double reported_mu = 0.0;
};

ObjectiveScalingSolution solve_objective_scaling_equivalence(ObjectiveScalingMethod scaling)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = scaling;
    config.max_iters = 30;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 1e-9;

    MiniSolver<ObjectiveScalingEquivalenceModel, 2> solver(1, Backend::CPU_SERIAL, config);
    EXPECT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);

    ObjectiveScalingSolution solution;
    solution.status = solver.solve();
    EXPECT_TRUE(
        solution.status == SolverStatus::OPTIMAL || solution.status == SolverStatus::FEASIBLE)
        << status_to_string(solution.status);
    EXPECT_EQ(solver.get_control(0, 0, solution.control), ApiStatus::OK);
    EXPECT_EQ(solver.get_state(1, 0, solution.terminal_state), ApiStatus::OK);
    solution.reported_mu = solver.get_info().mu;
    return solution;
}

ObjectiveScalingSolution solve_active_constraint_objective_scaling(
    ObjectiveScalingMethod scaling, BarrierStrategy barrier_strategy)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = scaling;
    config.objective_scale_max = 0.01;
    config.barrier_strategy = barrier_strategy;
    config.max_iters = 80;
    config.mu_init = 1e-2;
    config.mu_final = 1e-6;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 2e-6;

    MiniSolver<ObjectiveScalingActiveConstraintModel, 2> solver(1, Backend::CPU_SERIAL, config);
    EXPECT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_control_guess(0, 0, -0.1), ApiStatus::OK);

    ObjectiveScalingSolution solution;
    solution.status = solver.solve();
    EXPECT_EQ(solution.status, SolverStatus::OPTIMAL) << status_to_string(solution.status);
    EXPECT_EQ(solver.get_control(0, 0, solution.control), ApiStatus::OK);
    EXPECT_EQ(solver.get_state(1, 0, solution.terminal_state), ApiStatus::OK);
    solution.reported_mu = solver.get_info().mu;
    return solution;
}

ObjectiveScalingSolution solve_hard_row_scaling_equivalence(ConstraintScalingMethod scaling)
{
    SolverConfig config = minisolver::test::make_reference_solver_config();
    config.constraint_scaling = scaling;
    config.max_iters = 80;
    config.mu_init = 1e-2;
    config.mu_final = 1e-7;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 2e-7;

    MiniSolver<CombinedScalingActiveConstraintModel, 2> solver(1, Backend::CPU_SERIAL, config);
    EXPECT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_control_guess(0, 0, -0.1), ApiStatus::OK);

    ObjectiveScalingSolution solution;
    solution.status = solver.solve();
    EXPECT_EQ(solution.status, SolverStatus::OPTIMAL) << status_to_string(solution.status);
    EXPECT_EQ(solver.get_control(0, 0, solution.control), ApiStatus::OK);
    EXPECT_EQ(solver.get_state(1, 0, solution.terminal_state), ApiStatus::OK);
    solution.reported_mu = solver.get_info().mu;
    return solution;
}

constexpr int GENERATED_SCALING_HORIZON = 8;

struct GeneratedScalingSolution {
    SolverStatus status = SolverStatus::UNSOLVED;
    SolverInfo info;
    std::array<std::array<double, CarModel::NX>, GENERATED_SCALING_HORIZON + 1> states {};
    std::array<std::array<double, CarModel::NU>, GENERATED_SCALING_HORIZON> controls {};
    double total_cost = 0.0;
};

GeneratedScalingSolution solve_generated_scaling_equivalence(bool enable_scaling)
{
    SolverConfig config = minisolver::test::make_reference_solver_config();
    config.max_iters = 200;
    config.tol_con = 1e-7;
    config.tol_dual = 1e-7;
    config.tol_mu = 1e-7;
    config.mu_final = 1e-8;
    if (enable_scaling) {
        config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
        config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    }

    MiniSolver<CarModel, GENERATED_SCALING_HORIZON> solver(
        GENERATED_SCALING_HORIZON, Backend::CPU_SERIAL, config);
    EXPECT_EQ(solver.set_dt(0.1), ApiStatus::OK);

    for (int k = 0; k <= GENERATED_SCALING_HORIZON; ++k) {
        const double time = 0.1 * static_cast<double>(k);
        EXPECT_EQ(solver.set_parameter(k, "v_ref", 2.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "x_ref", 2.0 * time), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "y_ref", 0.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "obs_x", 100.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "obs_y", 0.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "obs_rad", 1.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "L", 2.5), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "car_rad", 1.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "w_pos", 25.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "w_vel", 4.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "w_theta", 1.0), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "w_acc", 0.1), ApiStatus::OK);
        EXPECT_EQ(solver.set_parameter(k, "w_steer", 0.5), ApiStatus::OK);
    }

    EXPECT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_initial_state("y", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_initial_state("theta", 0.0), ApiStatus::OK);
    EXPECT_EQ(solver.set_initial_state("v", 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    GeneratedScalingSolution solution;
    solution.status = solver.solve();
    solution.info = solver.get_info();
    EXPECT_TRUE(
        solution.status == SolverStatus::OPTIMAL || solution.status == SolverStatus::FEASIBLE)
        << status_to_string(solution.status);

    for (int k = 0; k <= GENERATED_SCALING_HORIZON; ++k) {
        for (int i = 0; i < CarModel::NX; ++i) {
            EXPECT_EQ(solver.get_state(k, i, solution.states[k][i]), ApiStatus::OK);
        }
        solution.total_cost += solver.get_stage_cost(k);
        if (k < GENERATED_SCALING_HORIZON) {
            for (int i = 0; i < CarModel::NU; ++i) {
                EXPECT_EQ(solver.get_control(k, i, solution.controls[k][i]), ApiStatus::OK);
            }
        }
    }
    return solution;
}

struct ScalingBaselineReport {
    SolverStatus status = SolverStatus::UNSOLVED;
    SolverInfo info;
};

template <typename Model> ScalingBaselineReport run_initial_feasibility_snapshot(double x0)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.enable_profiling = false;

    MiniSolver<Model, 1> solver(0, Backend::CPU_SERIAL, config);
    solver.set_initial_state("x", x0);

    ScalingBaselineReport report;
    report.status = solver.solve();
    report.info = solver.get_info();
    return report;
}

template <typename Model>
ScalingBaselineReport run_initial_feasibility_snapshot(double x0, const SolverConfig& config)
{
    MiniSolver<Model, 1> solver(0, Backend::CPU_SERIAL, config);
    solver.set_initial_state("x", x0);

    ScalingBaselineReport report;
    report.status = solver.solve();
    report.info = solver.get_info();
    return report;
}

} // namespace

TEST(ScalingRegressionTest, EquivalentConstraintRowsExposeUnscaledPrimalMetricDistortion)
{
    const ScalingBaselineReport well_scaled
        = run_initial_feasibility_snapshot<WellScaledEquivalentModel>(2.0);
    const ScalingBaselineReport badly_scaled
        = run_initial_feasibility_snapshot<BadlyScaledEquivalentModel>(2.0);

    ASSERT_EQ(well_scaled.status, SolverStatus::MAX_ITER);
    ASSERT_EQ(badly_scaled.status, SolverStatus::MAX_ITER);
    ASSERT_EQ(well_scaled.info.iterations, 0);
    ASSERT_EQ(badly_scaled.info.iterations, 0);

    ASSERT_TRUE(std::isfinite(well_scaled.info.primal_inf));
    ASSERT_TRUE(std::isfinite(badly_scaled.info.primal_inf));

    EXPECT_NEAR(well_scaled.info.primal_inf, 2.0, 1e-5);
    EXPECT_NEAR(badly_scaled.info.primal_inf, 2000.0, 1e-2);
    EXPECT_GT(badly_scaled.info.primal_inf / well_scaled.info.primal_inf, 900.0)
        << "These two models encode the same physical feasible set. The large ratio captures "
           "the current unscaled-row limitation that N-MOD-2 must address.";
}

TEST(ScalingRegressionTest, AutomaticRowScalingNormalizesInternalPrimalMetric)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<BadlyScaledEquivalentModel>(2.0, config);

    EXPECT_EQ(report.status, SolverStatus::MAX_ITER);
    EXPECT_TRUE(report.info.constraint_scaling_active);
    EXPECT_NEAR(report.info.primal_inf, 2.0, 1e-5)
        << "Automatic row scaling should normalize equivalent constraint rows without "
           "manual model metadata.";
    EXPECT_NEAR(report.info.unscaled_primal_inf, 2000.0, 1e-2)
        << "Diagnostics should still expose the unscaled active IPM residual.";
}

TEST(ScalingRegressionTest, AutomaticRowScalingScalesConstraintPacketsOnly)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    KnotPoint<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC, BadlyScaledEquivalentModel::NP>
        kp;
    kp.set_zero();
    kp.x(0) = 2.0;

    detail::evaluate_model_stage<BadlyScaledEquivalentModel>(kp, config, 0.1, false, true);

    EXPECT_DOUBLE_EQ(kp.x(0), 2.0);
    EXPECT_NEAR(kp.constraint_row_scale(0), 1.0, 1e-12);
    EXPECT_NEAR(kp.constraint_row_scale(1), 1.0e-3, 1e-12);
    EXPECT_NEAR(kp.g_unscaled(0), 1.0, 1e-12);
    EXPECT_NEAR(kp.g_unscaled(1), 1000.0, 1e-12);
    EXPECT_NEAR(kp.g_val(0), 1.0, 1e-12);
    EXPECT_NEAR(kp.g_val(1), 1.0, 1e-12);
    EXPECT_NEAR(kp.g_true(0), 1.0, 1e-12);
    EXPECT_NEAR(kp.g_true(1), 1.0, 1e-12);
    EXPECT_NEAR(kp.C(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(kp.C(1, 0), 1.0, 1e-12);
}

TEST(ScalingRegressionTest, RowScalingReusesExistingScaleWhenRefreshDisabled)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    KnotPoint<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC, BadlyScaledEquivalentModel::NP>
        kp;
    kp.set_zero();
    kp.x(0) = 2.0;
    kp.constraint_row_scale(0) = 0.5;
    kp.constraint_row_scale(1) = 0.25;

    detail::evaluate_model_stage<BadlyScaledEquivalentModel>(kp, config, 0.1, false, false);

    EXPECT_NEAR(kp.constraint_row_scale(0), 0.5, 1e-12);
    EXPECT_NEAR(kp.constraint_row_scale(1), 0.25, 1e-12);
    EXPECT_NEAR(kp.g_unscaled(0), 1.0, 1e-12);
    EXPECT_NEAR(kp.g_unscaled(1), 1000.0, 1e-12);
    EXPECT_NEAR(kp.g_val(0), 0.5, 1e-12);
    EXPECT_NEAR(kp.g_val(1), 250.0, 1e-12);
    EXPECT_NEAR(kp.g_true(0), 0.5, 1e-12);
    EXPECT_NEAR(kp.g_true(1), 250.0, 1e-12);
    EXPECT_NEAR(kp.C(0, 0), 0.5, 1e-12);
    EXPECT_NEAR(kp.C(1, 0), 250.0, 1e-12);
}

TEST(ScalingRegressionTest, SocConstraintRowScalingReusesCandidateScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    KnotPoint<double, RowScaledSocConstraintModel::NX, RowScaledSocConstraintModel::NU,
        RowScaledSocConstraintModel::NC, RowScaledSocConstraintModel::NP>
        active;
    KnotPoint<double, RowScaledSocConstraintModel::NX, RowScaledSocConstraintModel::NU,
        RowScaledSocConstraintModel::NC, RowScaledSocConstraintModel::NP>
        trial;
    active.set_zero();
    trial.set_zero();
    trial.constraint_row_scale(0) = 0.25;

    detail::evaluate_soc_constraints<RowScaledSocConstraintModel>(active, trial, config);

    EXPECT_NEAR(trial.constraint_row_scale(0), 0.25, 1e-12);
    EXPECT_NEAR(trial.g_val(0), 2.0, 1e-12);
}

TEST(ScalingRegressionTest, L2SoftUnscaledResidualScalesDualRelaxation)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<RowScaledL2SoftMetricModel>(2.0, config);

    EXPECT_NE(report.status, SolverStatus::NUMERICAL_ERROR);
    ASSERT_TRUE(report.info.constraint_scaling_active);
    EXPECT_NEAR(report.info.primal_inf, 0.0, 1e-10)
        << "L2 soft initialization satisfies the scaled residual g + s - lambda/w.";
    EXPECT_NEAR(report.info.unscaled_primal_inf, 0.0, 1e-7)
        << "The complete L2 relaxation term, s - lambda/w, must be transformed back "
           "through the inverse row scale.";
}

TEST(ScalingRegressionTest, L1SoftUnscaledResidualScalesSharedRelaxation)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<RowScaledL1SoftMetricModel>(2.0, config);

    EXPECT_NE(report.status, SolverStatus::NUMERICAL_ERROR);
    ASSERT_TRUE(report.info.constraint_scaling_active);
    EXPECT_NEAR(report.info.primal_inf, 0.0, 1e-10)
        << "L1 soft initialization satisfies the scaled residual g + s - soft_s.";
    EXPECT_NEAR(report.info.unscaled_primal_inf, 0.0, 1e-7)
        << "The L1 relaxation term, s - soft_s, must be transformed back through "
           "the inverse row scale.";
}

TEST(ScalingRegressionTest, MixedSoftUnscaledResidualScalesSharedRelaxation)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<RowScaledMixedSoftMetricModel>(2.0, config);

    EXPECT_NE(report.status, SolverStatus::NUMERICAL_ERROR);
    ASSERT_TRUE(report.info.constraint_scaling_active);
    EXPECT_NEAR(report.info.primal_inf, 0.0, 1e-10)
        << "Mixed soft initialization satisfies the scaled residual g + s - soft_s.";
    EXPECT_NEAR(report.info.unscaled_primal_inf, 0.0, 1e-7)
        << "The shared mixed relaxation term, s - soft_s, must be transformed back "
           "through the inverse row scale.";
}

TEST(ScalingRegressionTest, RowScalingTransformsMixedSoftWeightsToPreserveRawPenalty)
{
    using Model = SoftScalingEquivalenceModel<true, true>;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    KnotPoint<double, Model::NX, Model::NU, Model::NC, Model::NP> kp;
    kp.set_zero();
    detail::evaluate_model_stage<Model>(kp, config, 0.1, false, true);

    ASSERT_NEAR(kp.constraint_row_scale(0), 0.1, 1e-12);
    EXPECT_NEAR(kp.l1_weight(0), Model::raw_l1_weight / 0.1, 1e-12);
    EXPECT_NEAR(kp.l2_weight(0), Model::raw_l2_weight / (0.1 * 0.1), 1e-12);
}

TEST(ScalingRegressionTest, CombinedScalingTransformsMixedSoftWeightsToPreserveRawPenalty)
{
    using Model = SoftScalingEquivalenceModel<true, true>;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_max = 0.5;

    KnotPoint<double, Model::NX, Model::NU, Model::NC, Model::NP> kp;
    kp.set_zero();
    detail::evaluate_model_stage<Model>(kp, config, 0.1, false, true);

    ASSERT_NEAR(kp.constraint_row_scale(0), 0.1, 1e-12);
    ASSERT_NEAR(kp.objective_scale, 0.5, 1e-12);
    EXPECT_NEAR(kp.l1_weight(0), 0.5 * Model::raw_l1_weight / 0.1, 1e-12);
    EXPECT_NEAR(kp.l2_weight(0), 0.5 * Model::raw_l2_weight / (0.1 * 0.1), 1e-12);
}

TEST(ScalingRegressionTest, RowScalingPreservesPureAndMixedSoftConstraintOptima)
{
    const double l1_unscaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<true, false>>(
            ConstraintScalingMethod::NONE);
    const double l1_scaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<true, false>>(
            ConstraintScalingMethod::ROW_INF_NORM);
    const double l2_unscaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<false, true>>(
            ConstraintScalingMethod::NONE);
    const double l2_scaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<false, true>>(
            ConstraintScalingMethod::ROW_INF_NORM);
    const double mixed_unscaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<true, true>>(
            ConstraintScalingMethod::NONE);
    const double mixed_scaled
        = solve_soft_scaling_equivalence<SoftScalingEquivalenceModel<true, true>>(
            ConstraintScalingMethod::ROW_INF_NORM);

    EXPECT_NEAR(l1_unscaled, 1.0, 5e-4);
    EXPECT_NEAR(l1_scaled, l1_unscaled, 5e-4);
    EXPECT_NEAR(l2_unscaled, 1.0, 5e-4);
    EXPECT_NEAR(l2_scaled, l2_unscaled, 5e-4);
    EXPECT_NEAR(mixed_unscaled, 1.0, 5e-4);
    EXPECT_NEAR(mixed_scaled, mixed_unscaled, 5e-4);
}

TEST(ScalingRegressionTest, RowScalingPreservesHardConstraintPrimalSolution)
{
    const ObjectiveScalingSolution unscaled
        = solve_hard_row_scaling_equivalence(ConstraintScalingMethod::NONE);
    const ObjectiveScalingSolution scaled
        = solve_hard_row_scaling_equivalence(ConstraintScalingMethod::ROW_INF_NORM);

    EXPECT_NEAR(scaled.control, unscaled.control, 2e-7);
    EXPECT_NEAR(scaled.terminal_state, unscaled.terminal_state, 2e-7);
    EXPECT_NEAR(scaled.reported_mu, unscaled.reported_mu, 1e-12);
}

TEST(ScalingRegressionTest, ObjectiveScalingPreservesTrajectoryOptimum)
{
    const ObjectiveScalingSolution unscaled
        = solve_objective_scaling_equivalence(ObjectiveScalingMethod::NONE);
    const ObjectiveScalingSolution scaled
        = solve_objective_scaling_equivalence(ObjectiveScalingMethod::HESSIAN_GERSHGORIN);

    constexpr double expected = 100.0 / 101.0;
    EXPECT_NEAR(unscaled.control, expected, 1e-7);
    EXPECT_NEAR(scaled.control, unscaled.control, 1e-7);
    EXPECT_NEAR(scaled.terminal_state, unscaled.terminal_state, 1e-7);
}

TEST(ScalingRegressionTest, CombinedScalingPreservesMixedSoftConstraintOptimum)
{
    using Model = SoftScalingEquivalenceModel<true, true>;
    const double unscaled = solve_soft_scaling_equivalence<Model>(ConstraintScalingMethod::NONE);
    const double scaled = solve_soft_scaling_equivalence<Model>(
        ConstraintScalingMethod::ROW_INF_NORM, ObjectiveScalingMethod::HESSIAN_GERSHGORIN, 0.25);

    EXPECT_NEAR(unscaled, 1.0, 5e-4);
    EXPECT_NEAR(scaled, unscaled, 5e-4);
}

TEST(ScalingRegressionTest, CombinedScalingPreservesGeneratedNmpcTrajectory)
{
    const GeneratedScalingSolution unscaled = solve_generated_scaling_equivalence(false);
    const GeneratedScalingSolution scaled = solve_generated_scaling_equivalence(true);

    ASSERT_TRUE(std::isfinite(unscaled.total_cost));
    ASSERT_TRUE(std::isfinite(scaled.total_cost));
    EXPECT_GT(unscaled.controls[0][0], 0.1);
    EXPECT_GT(unscaled.states[GENERATED_SCALING_HORIZON][3], 0.1);
    EXPECT_NEAR(scaled.total_cost, unscaled.total_cost, 1e-5);
    EXPECT_LE(unscaled.info.unscaled_primal_inf, 1e-7);
    EXPECT_LE(scaled.info.unscaled_primal_inf, 1e-7);

    for (int k = 0; k <= GENERATED_SCALING_HORIZON; ++k) {
        SCOPED_TRACE(k);
        for (int i = 0; i < CarModel::NX; ++i) {
            EXPECT_NEAR(scaled.states[k][i], unscaled.states[k][i], 1e-6);
        }
        if (k < GENERATED_SCALING_HORIZON) {
            for (int i = 0; i < CarModel::NU; ++i) {
                EXPECT_NEAR(scaled.controls[k][i], unscaled.controls[k][i], 1e-6);
            }
        }
    }
}

TEST(ScalingRegressionTest, ObjectiveScalingPreservesActiveConstraintCentralPath)
{
    constexpr std::array<BarrierStrategy, 3> strategies
        = { BarrierStrategy::MONOTONE, BarrierStrategy::ADAPTIVE, BarrierStrategy::MEHROTRA };
    for (const BarrierStrategy strategy : strategies) {
        SCOPED_TRACE(static_cast<int>(strategy));
        const ObjectiveScalingSolution unscaled
            = solve_active_constraint_objective_scaling(ObjectiveScalingMethod::NONE, strategy);
        const ObjectiveScalingSolution scaled = solve_active_constraint_objective_scaling(
            ObjectiveScalingMethod::HESSIAN_GERSHGORIN, strategy);

        EXPECT_NEAR(scaled.control, unscaled.control, 2e-6);
        EXPECT_NEAR(scaled.terminal_state, unscaled.terminal_state, 2e-6);
        EXPECT_NEAR(scaled.reported_mu, unscaled.reported_mu, 1e-12);
    }
}

TEST(ScalingRegressionTest, WarmStartRescalesPrimalDualStateWhenObjectiveScaleChanges)
{
    using Model = ObjectiveScalingActiveConstraintModel;
    using Solver = MiniSolver<Model, 2>;
    using Access = minisolver::test::SolverInternalAccess<Model, 2>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_max = 1.0;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.warm_start_barrier = WarmStartBarrierMode::REUSE_PREVIOUS_MU;
    config.max_iters = 80;
    config.mu_init = 1e-2;
    config.mu_final = 1e-6;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 2e-6;

    Solver solver(1, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, -0.1), ApiStatus::OK);
    ASSERT_EQ(solver.solve(), SolverStatus::OPTIMAL);

    const auto& first_traj = Access::get_trajectory(solver);
    const double first_scale = first_traj[0].objective_scale;
    const double first_s = first_traj[0].s(0);
    const double first_lam = first_traj[0].lam(0);
    const double first_mu = solver.get_info().mu;
    ASSERT_NEAR(first_scale, 1.0, 1e-12);

    config.objective_scale_max = 0.01;
    config.max_iters = 0;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus second_status = solver.solve();
    EXPECT_TRUE(second_status == SolverStatus::OPTIMAL || second_status == SolverStatus::FEASIBLE)
        << status_to_string(second_status);

    const auto& second_traj = Access::get_trajectory(solver);
    ASSERT_NEAR(second_traj[0].objective_scale, 0.01, 1e-12);
    EXPECT_NEAR(second_traj[0].s(0), first_s, 1e-12);
    EXPECT_NEAR(second_traj[0].lam(0), 0.01 * first_lam, 1e-10);
    EXPECT_NEAR(solver.get_info().mu, first_mu, 1e-12);
}

TEST(ScalingRegressionTest, WarmStartRescalesPrimalDualStateWhenCombinedScalingChanges)
{
    using Model = CombinedScalingActiveConstraintModel;
    using Solver = MiniSolver<Model, 2>;
    using Access = minisolver::test::SolverInternalAccess<Model, 2>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_max = 1.0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
    config.constraint_row_scale_min = 1e-4;
    config.constraint_row_scale_max = 1.0;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.warm_start_barrier = WarmStartBarrierMode::REUSE_PREVIOUS_MU;
    config.max_iters = 80;
    config.mu_init = 1e-2;
    config.mu_final = 1e-6;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 2e-6;

    Solver solver(1, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, -0.1), ApiStatus::OK);
    ASSERT_EQ(solver.solve(), SolverStatus::OPTIMAL);

    const auto& first_traj = Access::get_trajectory(solver);
    const double first_s = first_traj[0].s(0);
    const double first_lam = first_traj[0].lam(0);
    const double first_mu = solver.get_info().mu;
    double first_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, first_control), ApiStatus::OK);
    ASSERT_NEAR(first_traj[0].objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(first_traj[0].constraint_row_scale(0), 0.1, 1e-12);

    config.objective_scale_max = 0.01;
    config.constraint_row_scale_min = 0.5;
    config.constraint_row_scale_max = 0.5;
    config.max_iters = 0;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus second_status = solver.solve();
    EXPECT_TRUE(second_status == SolverStatus::OPTIMAL || second_status == SolverStatus::FEASIBLE)
        << status_to_string(second_status);

    const auto& second_traj = Access::get_trajectory(solver);
    double second_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, second_control), ApiStatus::OK);
    ASSERT_NEAR(second_traj[0].objective_scale, 0.01, 1e-12);
    ASSERT_NEAR(second_traj[0].constraint_row_scale(0), 0.5, 1e-12);
    EXPECT_NEAR(second_traj[0].s(0), 5.0 * first_s, 1e-10);
    EXPECT_NEAR(second_traj[0].lam(0), 0.002 * first_lam, 1e-10);
    EXPECT_NEAR(solver.get_info().mu, first_mu, 1e-12);
    EXPECT_NEAR(second_control, first_control, 1e-12);

    const double second_s = second_traj[0].s(0);
    const double second_lam = second_traj[0].lam(0);
    config.objective_scaling = ObjectiveScalingMethod::NONE;
    config.constraint_scaling = ConstraintScalingMethod::NONE;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus third_status = solver.solve();
    EXPECT_TRUE(third_status == SolverStatus::OPTIMAL || third_status == SolverStatus::FEASIBLE)
        << status_to_string(third_status);

    const auto& third_traj = Access::get_trajectory(solver);
    ASSERT_NEAR(third_traj[0].objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(third_traj[0].constraint_row_scale(0), 1.0, 1e-12);
    EXPECT_NEAR(third_traj[0].s(0), 2.0 * second_s, 1e-10);
    EXPECT_NEAR(third_traj[0].lam(0), 50.0 * second_lam, 1e-10);
    EXPECT_NEAR(solver.get_info().mu, first_mu, 1e-12);
}

TEST(ScalingRegressionTest, WarmStartRescalesMixedSoftStateWhenCombinedScalingChanges)
{
    using Model = SoftScalingEquivalenceModel<true, true>;
    using Solver = MiniSolver<Model, 2>;
    using Access = minisolver::test::SolverInternalAccess<Model, 2>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_max = 1.0;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
    config.constraint_row_scale_min = 1e-4;
    config.constraint_row_scale_max = 1.0;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.warm_start_barrier = WarmStartBarrierMode::REUSE_PREVIOUS_MU;
    config.max_iters = 80;
    config.mu_init = 1e-2;
    config.mu_final = 1e-8;
    config.tol_con = 1e-8;
    config.tol_dual = 1e-8;
    config.tol_mu = 1e-7;

    Solver solver(1, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_state_guess(1, 0, 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    const SolverStatus first_status = solver.solve();
    ASSERT_TRUE(first_status == SolverStatus::OPTIMAL || first_status == SolverStatus::FEASIBLE)
        << status_to_string(first_status);

    const auto& first_traj = Access::get_trajectory(solver);
    const double first_s = first_traj[0].s(0);
    const double first_soft_s = first_traj[0].soft_s(0);
    const double first_lam = first_traj[0].lam(0);
    const double first_l1_weight = first_traj[0].l1_weight(0);
    const double first_l2_weight = first_traj[0].l2_weight(0);
    const double first_mu = solver.get_info().mu;
    double first_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, first_control), ApiStatus::OK);
    ASSERT_NEAR(first_traj[0].objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(first_traj[0].constraint_row_scale(0), 0.1, 1e-12);

    config.objective_scale_max = 0.01;
    config.constraint_row_scale_min = 0.5;
    config.constraint_row_scale_max = 0.5;
    config.max_iters = 0;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus second_status = solver.solve();
    EXPECT_TRUE(second_status == SolverStatus::OPTIMAL || second_status == SolverStatus::FEASIBLE)
        << status_to_string(second_status);

    const auto& second_traj = Access::get_trajectory(solver);
    double second_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, second_control), ApiStatus::OK);
    ASSERT_NEAR(second_traj[0].objective_scale, 0.01, 1e-12);
    ASSERT_NEAR(second_traj[0].constraint_row_scale(0), 0.5, 1e-12);
    EXPECT_NEAR(second_traj[0].s(0), 5.0 * first_s, 1e-9);
    EXPECT_NEAR(second_traj[0].soft_s(0), 5.0 * first_soft_s, 1e-9);
    EXPECT_NEAR(second_traj[0].lam(0), 0.002 * first_lam, 1e-9);
    EXPECT_NEAR(second_traj[0].l1_weight(0), 0.002 * first_l1_weight, 1e-12);
    EXPECT_NEAR(second_traj[0].l2_weight(0), 0.0004 * first_l2_weight, 1e-12);
    EXPECT_NEAR(solver.get_info().mu, first_mu, 1e-12);
    EXPECT_NEAR(second_control, first_control, 1e-12);
}

TEST(ScalingRegressionTest, AutomaticScalingRejectsInvalidScaleBounds)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
    config.constraint_row_scale_min = 0.0;

    EXPECT_THROW((MiniSolver<BadlyScaledEquivalentModel, 1>(0, Backend::CPU_SERIAL, config)),
        std::invalid_argument);
}

TEST(ScalingRegressionTest, HessianGershgorinScalesObjectivePacketOnly)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;

    KnotPoint<double, LargeObjectiveCurvatureModel::NX, LargeObjectiveCurvatureModel::NU,
        LargeObjectiveCurvatureModel::NC, LargeObjectiveCurvatureModel::NP>
        kp;
    kp.x(0) = 2.0;
    kp.u(0) = 3.0;

    detail::evaluate_model_stage<LargeObjectiveCurvatureModel>(kp, config, 0.1, false);

    const double unscaled_cost = 50.0 * 2.0 * 2.0 + 12.5 * 3.0 * 3.0;
    EXPECT_NEAR(kp.objective_scale, 0.01, 1e-12);
    EXPECT_NEAR(kp.cost_unscaled, unscaled_cost, 1e-12);
    EXPECT_NEAR(kp.cost, unscaled_cost * 0.01, 1e-12);
    EXPECT_NEAR(kp.q(0), 2.0, 1e-12);
    EXPECT_NEAR(kp.r(0), 0.75, 1e-12);
    EXPECT_NEAR(kp.Q(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(kp.R(0, 0), 0.25, 1e-12);
}

TEST(ScalingRegressionTest, HessianGershgorinOverflowUsesMinimumObjectiveScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_min = 1e-4;
    config.objective_scale_max = 1.0;

    KnotPoint<double, OverflowObjectiveCurvatureModel::NX, OverflowObjectiveCurvatureModel::NU,
        OverflowObjectiveCurvatureModel::NC, OverflowObjectiveCurvatureModel::NP>
        kp;
    kp.set_zero();

    detail::evaluate_model_stage<OverflowObjectiveCurvatureModel>(kp, config, 0.1, false);

    EXPECT_DOUBLE_EQ(kp.objective_scale, config.objective_scale_min)
        << "Finite huge curvature can overflow the row-sum estimate; that should clamp to "
           "the minimum configured scale instead of falling back to neutral scaling.";
    EXPECT_TRUE(std::isfinite(kp.Q(0, 0)));
    EXPECT_TRUE(std::isfinite(kp.H(0, 0)));
}

TEST(ScalingRegressionTest, HessianGershgorinPropagatesNaNObjectiveScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;

    KnotPoint<double, NaNObjectiveCurvatureModel::NX, NaNObjectiveCurvatureModel::NU,
        NaNObjectiveCurvatureModel::NC, NaNObjectiveCurvatureModel::NP>
        kp;
    kp.set_zero();

    detail::evaluate_model_stage<NaNObjectiveCurvatureModel>(kp, config, 0.1, false);

    EXPECT_TRUE(std::isnan(kp.objective_scale))
        << "NaN curvature must not be swallowed by the Gershgorin max-reduction.";
}

TEST(ScalingRegressionTest, AutomaticRowScalingPropagatesNaNRowScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    KnotPoint<double, NaNConstraintScaleModel::NX, NaNConstraintScaleModel::NU,
        NaNConstraintScaleModel::NC, NaNConstraintScaleModel::NP>
        kp;
    kp.set_zero();

    detail::evaluate_model_stage<NaNConstraintScaleModel>(kp, config, 0.1, false, true);

    EXPECT_TRUE(std::isnan(kp.constraint_row_scale(0)))
        << "NaN constraint packets must not be swallowed by the row-scale max-reduction.";
}

TEST(ScalingRegressionTest, ProblemScalingActivatesBoundedConstraintAndObjectiveScaling)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.max_iters = 0;
    config.problem_scaling = ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;

    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<BadlyScaledEquivalentModel>(2.0, config);

    EXPECT_EQ(report.status, SolverStatus::MAX_ITER);
    EXPECT_TRUE(report.info.problem_scaling_active);
    EXPECT_TRUE(report.info.constraint_scaling_active);
    EXPECT_TRUE(report.info.objective_scaling_active);
    EXPECT_NEAR(report.info.primal_inf, 2.0, 1e-5);
    EXPECT_NEAR(report.info.unscaled_primal_inf, 2000.0, 1e-2);
}

TEST(ScalingRegressionTest, BadlyScaledBaselineExposesAvailableSolveMetrics)
{
    const ScalingBaselineReport report
        = run_initial_feasibility_snapshot<BadlyScaledEquivalentModel>(2.0);

    EXPECT_EQ(report.status, SolverStatus::MAX_ITER);
    EXPECT_EQ(report.info.loop_status, SolverStatus::MAX_ITER);
    EXPECT_EQ(report.info.termination_reason, TerminationReason::MAX_ITERATIONS);
    EXPECT_EQ(report.info.iterations, 0);
    EXPECT_DOUBLE_EQ(report.info.alpha, 1.0);
    EXPECT_EQ(report.info.regularization_escalation_count, 0);
    EXPECT_EQ(report.info.soc_attempt_count, 0);
    EXPECT_EQ(report.info.soc_accept_count, 0);
    EXPECT_EQ(report.info.restoration_attempt_count, 0);
    EXPECT_FALSE(report.info.degraded_step);
    EXPECT_TRUE(std::isfinite(report.info.primal_inf));
    EXPECT_TRUE(std::isfinite(report.info.dual_inf));
    EXPECT_TRUE(std::isfinite(report.info.complementarity_inf));
}

TEST(ScalingRegressionTest, ConstraintValueAccessorStaysInModelUnitsUnderRowScaling)
{
    // SCALE-001 on the public read path: constraint row scaling is an internal,
    // primal-equivalent transformation, so `get_constraint_val()` must report the
    // same model-unit residual whether or not row scaling is active. It used to
    // return `g_true`, which `apply_constraint_row_scaling()` multiplies by the
    // active row scale; the raw residual is already kept in `g_unscaled`.
    constexpr int N = GENERATED_SCALING_HORIZON;
    using Solver = MiniSolver<CarModel, N>;
    using Access = minisolver::test::SolverInternalAccess<CarModel, N>;
    constexpr int OBSTACLE_ROW = CarModel::NC - 1;

    struct Readout {
        SolverStatus status = SolverStatus::UNSOLVED;
        bool scaling_active = false;
        double min_row_scale = 1.0;
        std::array<std::array<double, CarModel::NC>, N + 1> g {};
        std::array<std::array<double, CarModel::NX>, N + 1> x {};
        std::array<std::array<double, CarModel::NU>, N> u {};
    };

    auto run = [](bool enable_row_scaling, Readout& out) {
        SolverConfig config = minisolver::test::make_reference_solver_config();
        config.max_iters = 200;
        config.tol_con = 1e-7;
        config.tol_dual = 1e-7;
        config.tol_mu = 1e-7;
        config.mu_final = 1e-8;
        if (enable_row_scaling) {
            config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
        }

        Solver solver(N, Backend::CPU_SERIAL, config);
        ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
        for (int k = 0; k <= N; ++k) {
            const double time = 0.1 * static_cast<double>(k);
            ASSERT_EQ(solver.set_parameter(k, "v_ref", 2.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "x_ref", 2.0 * time), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "y_ref", 0.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "obs_x", 100.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "obs_y", 0.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "obs_rad", 1.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "L", 2.5), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "car_rad", 1.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "w_pos", 25.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "w_vel", 4.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "w_theta", 1.0), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "w_acc", 0.1), ApiStatus::OK);
            ASSERT_EQ(solver.set_parameter(k, "w_steer", 0.5), ApiStatus::OK);
        }
        ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
        ASSERT_EQ(solver.set_initial_state("y", 0.0), ApiStatus::OK);
        ASSERT_EQ(solver.set_initial_state("theta", 0.0), ApiStatus::OK);
        ASSERT_EQ(solver.set_initial_state("v", 0.0), ApiStatus::OK);
        solver.rollout_dynamics();

        out.status = solver.solve();
        ASSERT_TRUE(out.status == SolverStatus::OPTIMAL || out.status == SolverStatus::FEASIBLE)
            << status_to_string(out.status);
        out.scaling_active = solver.get_info().constraint_scaling_active;

        const auto& traj = Access::get_trajectory(solver);
        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < CarModel::NC; ++i) {
                out.g[k][i] = solver.get_constraint_val(k, i);
                const double row_scale = traj[k].constraint_row_scale(i);
                if (row_scale < out.min_row_scale) {
                    out.min_row_scale = row_scale;
                }
            }
            for (int i = 0; i < CarModel::NX; ++i) {
                ASSERT_EQ(solver.get_state(k, i, out.x[k][i]), ApiStatus::OK);
            }
            if (k < N) {
                for (int i = 0; i < CarModel::NU; ++i) {
                    ASSERT_EQ(solver.get_control(k, i, out.u[k][i]), ApiStatus::OK);
                }
            }
        }
    };

    Readout unscaled;
    Readout scaled;
    ASSERT_NO_FATAL_FAILURE(run(false, unscaled));
    ASSERT_NO_FATAL_FAILURE(run(true, scaled));

    // Guard 1: the scaled run must really apply a non-unit row scale, otherwise
    // the comparison below would be vacuously green.
    ASSERT_FALSE(unscaled.scaling_active);
    ASSERT_TRUE(scaled.scaling_active);
    ASSERT_DOUBLE_EQ(unscaled.min_row_scale, 1.0);
    ASSERT_LT(scaled.min_row_scale, 0.1) << "scenario must exercise a non-trivial row scale";

    // Guard 2: both runs reach the same primal point, so any difference below is
    // a unit difference and not a different solution.
    for (int k = 0; k <= N; ++k) {
        SCOPED_TRACE(k);
        for (int i = 0; i < CarModel::NX; ++i) {
            ASSERT_NEAR(scaled.x[k][i], unscaled.x[k][i], 1e-6);
        }
        if (k < N) {
            for (int i = 0; i < CarModel::NU; ++i) {
                ASSERT_NEAR(scaled.u[k][i], unscaled.u[k][i], 1e-6);
            }
        }
    }

    // Contract: the public constraint accessor is unit-invariant under scaling.
    int worst_stage = -1;
    int worst_row = -1;
    double worst_diff = 0.0;
    for (int k = 0; k <= N; ++k) {
        for (int i = 0; i < CarModel::NC; ++i) {
            const double diff = std::abs(scaled.g[k][i] - unscaled.g[k][i]);
            if (diff > worst_diff) {
                worst_diff = diff;
                worst_stage = k;
                worst_row = i;
            }
        }
    }
    EXPECT_LT(worst_diff, 1e-6)
        << "get_constraint_val() must report model units regardless of constraint_scaling; "
        << "worst mismatch at stage " << worst_stage << " row " << worst_row
        << ": scaled=" << (worst_stage < 0 ? 0.0 : scaled.g[worst_stage][worst_row])
        << " vs unscaled=" << (worst_stage < 0 ? 0.0 : unscaled.g[worst_stage][worst_row]);

    // Anchor the expected unit: the obstacle row is a closed-form model-unit
    // function of the public state/parameter values, so the scaled run must match
    // it too (the fix must unscale the accessor, not scale the whole API).
    const double dx = unscaled.x[0][0] - 100.0;
    const double dy = unscaled.x[0][1] - 0.0;
    const double expected_obstacle_g = -std::sqrt(dx * dx + dy * dy + 1e-6) + 2.0;
    EXPECT_NEAR(unscaled.g[0][OBSTACLE_ROW], expected_obstacle_g, 1e-6);
    EXPECT_NEAR(scaled.g[0][OBSTACLE_ROW], expected_obstacle_g, 1e-6);
}
