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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T physical_residual = iter.x(0) - static_cast<T>(1.0);
        iter.g_unscaled(0) = physical_residual;
        iter.g_unscaled(1) = static_cast<T>(Scale) * physical_residual;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = 1.0;
        lin.C(1, 0) = static_cast<T>(Scale);
        lin.D.setZero();
        lin.q(0) = static_cast<T>(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = 2.0;
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.cost_unscaled = static_cast<T>(50.0) * iter.x(0) * iter.x(0)
            + static_cast<T>(12.5) * iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = static_cast<T>(100.0) * iter.x(0);
        lin.r(0) = static_cast<T>(25.0) * iter.u(0);
        lin.Q(0, 0) = 100.0;
        lin.R(0, 0) = 25.0;
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.cost_unscaled = T(0.5) * iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T error = iter.x(0) - T(1.0);
        iter.cost_unscaled = T(50.0) * error * error;
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B(0, 0) = T(1.0);
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r(0) = iter.u(0);
        lin.Q.setZero();
        lin.R(0, 0) = T(1.0);
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T error = iter.x(0) - T(1.0);
        lin.q(0) = T(100.0) * error;
        lin.r.setZero();
        lin.Q(0, 0) = T(100.0);
        lin.R.setZero();
        lin.H.setZero();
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = iter.u(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = T(-1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        const T error = iter.x(0) - T(1.0);
        iter.cost_unscaled = T(0.5) * error * error;
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B(0, 0) = T(1.0);
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D(0, 0) = T(1.0);
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D.setZero();
        const T error = iter.x(0) - T(1.0);
        lin.q(0) = error;
        lin.r.setZero();
        lin.Q(0, 0) = T(1.0);
        lin.R.setZero();
        lin.H.setZero();
    }
};

struct CombinedScalingActiveConstraintModel : ObjectiveScalingActiveConstraintModel {
    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = T(10.0) * iter.u(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D(0, 0) = T(10.0);
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T huge = std::numeric_limits<T>::max();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q(0, 0) = huge;
        lin.R(0, 0) = T(1);
        lin.H(0, 0) = huge;
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q(0, 0) = std::numeric_limits<T>::quiet_NaN();
        lin.R(0, 0) = T(1);
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = T(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = std::numeric_limits<T>::quiet_NaN();
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setIdentity();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = T(8.0);
        iter.g_true(0) = T(8.0);
        iter.g_val(0) = T(8.0);
    }

    template <typename T>
    static void compute_soc_constraints(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageIterate<T, NX, NU, NC>& trial)
    {
        trial.g_unscaled(0) = T(8.0);
        trial.g_true(0) = T(8.0);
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
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(0);
        prob.l2_weight(0) = T(2.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T scaled_physical_residual
            = static_cast<T>(1000.0) * (iter.x(0) - static_cast<T>(1.0));
        iter.g_unscaled(0) = scaled_physical_residual;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = static_cast<T>(1000.0);
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setIdentity();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(2.0);
        prob.l2_weight(0) = T(0.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T scaled_physical_residual
            = static_cast<T>(1000.0) * (iter.x(0) - static_cast<T>(1.0));
        iter.g_unscaled(0) = scaled_physical_residual;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = static_cast<T>(1000.0);
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setIdentity();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(2.0);
        prob.l2_weight(0) = T(3.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        const T scaled_physical_residual
            = static_cast<T>(1000.0) * (iter.x(0) - static_cast<T>(1.0));
        iter.g_unscaled(0) = scaled_physical_residual;
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C(0, 0) = static_cast<T>(1000.0);
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setIdentity();
        lin.R.setIdentity();
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& prob, StageLinearization<T, NX, NU, NC>& lin)
    {
        eval_stage_linearization<T, Mode>(iter, prob, lin);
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
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight(0) = T(raw_l1_weight);
        prob.l2_weight(0) = T(raw_l2_weight);
    }

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled(0) = T(10.0) * iter.u(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        const T error = iter.u(0) - T(2.0);
        iter.cost_unscaled = T(0.5) * error * error;
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>&)
    {
        iter.g_unscaled.setZero();
        iter.g_true.setZero();
        iter.g_val.setZero();
        iter.cost_unscaled = T(0.0);
        iter.cost = T(0.0);
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, IntegratorType, double,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D(0, 0) = T(10.0);
        const T error = iter.u(0) - T(2.0);
        lin.q.setZero();
        lin.r(0) = error;
        lin.Q.setZero();
        lin.R(0, 0) = T(1.0);
        lin.H.setZero();
    }

    template <typename T, int Mode = 0>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>&,
        const StageProblemData<T, NC, NP>&, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.C.setZero();
        lin.D.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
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

    StageIterate<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC>
        iter;
    StageProblemData<double, BadlyScaledEquivalentModel::NC, BadlyScaledEquivalentModel::NP> prob;
    StageLinearization<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    iter.x(0) = 2.0;

    detail::evaluate_model_stage<BadlyScaledEquivalentModel>(
        iter, prob, config, 0.1, lin, false, true);

    EXPECT_DOUBLE_EQ(iter.x(0), 2.0);
    EXPECT_NEAR(prob.constraint_row_scale(0), 1.0, 1e-12);
    EXPECT_NEAR(prob.constraint_row_scale(1), 1.0e-3, 1e-12);
    EXPECT_NEAR(iter.g_unscaled(0), 1.0, 1e-12);
    EXPECT_NEAR(iter.g_unscaled(1), 1000.0, 1e-12);
    EXPECT_NEAR(iter.g_val(0), 1.0, 1e-12);
    EXPECT_NEAR(iter.g_val(1), 1.0, 1e-12);
    EXPECT_NEAR(iter.g_true(0), 1.0, 1e-12);
    EXPECT_NEAR(iter.g_true(1), 1.0, 1e-12);
    EXPECT_NEAR(lin.C(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(lin.C(1, 0), 1.0, 1e-12);
}

TEST(ScalingRegressionTest, RowScalingReusesExistingScaleWhenRefreshDisabled)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    StageIterate<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC>
        iter;
    StageProblemData<double, BadlyScaledEquivalentModel::NC, BadlyScaledEquivalentModel::NP> prob;
    StageLinearization<double, BadlyScaledEquivalentModel::NX, BadlyScaledEquivalentModel::NU,
        BadlyScaledEquivalentModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    iter.x(0) = 2.0;
    prob.constraint_row_scale(0) = 0.5;
    prob.constraint_row_scale(1) = 0.25;

    detail::evaluate_model_stage<BadlyScaledEquivalentModel>(
        iter, prob, config, 0.1, lin, false, false);

    EXPECT_NEAR(prob.constraint_row_scale(0), 0.5, 1e-12);
    EXPECT_NEAR(prob.constraint_row_scale(1), 0.25, 1e-12);
    EXPECT_NEAR(iter.g_unscaled(0), 1.0, 1e-12);
    EXPECT_NEAR(iter.g_unscaled(1), 1000.0, 1e-12);
    EXPECT_NEAR(iter.g_val(0), 0.5, 1e-12);
    EXPECT_NEAR(iter.g_val(1), 250.0, 1e-12);
    EXPECT_NEAR(iter.g_true(0), 0.5, 1e-12);
    EXPECT_NEAR(iter.g_true(1), 250.0, 1e-12);
    EXPECT_NEAR(lin.C(0, 0), 0.5, 1e-12);
    EXPECT_NEAR(lin.C(1, 0), 250.0, 1e-12);
}

TEST(ScalingRegressionTest, SocConstraintRowScalingReusesCandidateScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    StageIterate<double, RowScaledSocConstraintModel::NX, RowScaledSocConstraintModel::NU,
        RowScaledSocConstraintModel::NC>
        active;
    StageIterate<double, RowScaledSocConstraintModel::NX, RowScaledSocConstraintModel::NU,
        RowScaledSocConstraintModel::NC>
        trial;
    StageProblemData<double, RowScaledSocConstraintModel::NC, RowScaledSocConstraintModel::NP> prob;
    active.set_zero();
    trial.set_zero();
    prob.set_zero();
    prob.constraint_row_scale(0) = 0.25;

    detail::evaluate_soc_constraints<RowScaledSocConstraintModel>(
        active, prob, trial, 1.0, config, false);

    EXPECT_NEAR(prob.constraint_row_scale(0), 0.25, 1e-12);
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

    StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
    StageProblemData<double, Model::NC, Model::NP> prob;
    StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    detail::evaluate_model_stage<Model>(iter, prob, config, 0.1, lin, false, true);

    ASSERT_NEAR(prob.constraint_row_scale(0), 0.1, 1e-12);
    EXPECT_NEAR(prob.l1_weight(0), Model::raw_l1_weight / 0.1, 1e-12);
    EXPECT_NEAR(prob.l2_weight(0), Model::raw_l2_weight / (0.1 * 0.1), 1e-12);
}

TEST(ScalingRegressionTest, CombinedScalingTransformsMixedSoftWeightsToPreserveRawPenalty)
{
    using Model = SoftScalingEquivalenceModel<true, true>;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_max = 0.5;

    StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
    StageProblemData<double, Model::NC, Model::NP> prob;
    StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    const double obj_scale
        = detail::evaluate_model_stage<Model>(iter, prob, config, 0.1, lin, false, true);

    ASSERT_NEAR(prob.constraint_row_scale(0), 0.1, 1e-12);
    ASSERT_NEAR(obj_scale, 0.5, 1e-12);
    EXPECT_NEAR(prob.l1_weight(0), 0.5 * Model::raw_l1_weight / 0.1, 1e-12);
    EXPECT_NEAR(prob.l2_weight(0), 0.5 * Model::raw_l2_weight / (0.1 * 0.1), 1e-12);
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
    const auto& first_prob = Access::get_problem(solver);
    const double first_scale = first_prob.objective_scale;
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
    const auto& second_prob = Access::get_problem(solver);
    ASSERT_NEAR(second_prob.objective_scale, 0.01, 1e-12);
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
    const auto& first_prob = Access::get_problem(solver);
    const double first_s = first_traj[0].s(0);
    const double first_lam = first_traj[0].lam(0);
    const double first_mu = solver.get_info().mu;
    double first_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, first_control), ApiStatus::OK);
    ASSERT_NEAR(first_prob.objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(first_prob[0].constraint_row_scale(0), 0.1, 1e-12);

    config.objective_scale_max = 0.01;
    config.constraint_row_scale_min = 0.5;
    config.constraint_row_scale_max = 0.5;
    config.max_iters = 0;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus second_status = solver.solve();
    EXPECT_TRUE(second_status == SolverStatus::OPTIMAL || second_status == SolverStatus::FEASIBLE)
        << status_to_string(second_status);

    const auto& second_traj = Access::get_trajectory(solver);
    const auto& second_prob = Access::get_problem(solver);
    double second_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, second_control), ApiStatus::OK);
    ASSERT_NEAR(second_prob.objective_scale, 0.01, 1e-12);
    ASSERT_NEAR(second_prob[0].constraint_row_scale(0), 0.5, 1e-12);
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
    const auto& third_prob = Access::get_problem(solver);
    ASSERT_NEAR(third_prob.objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(third_prob[0].constraint_row_scale(0), 1.0, 1e-12);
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
    const auto& first_prob = Access::get_problem(solver);
    const double first_s = first_traj[0].s(0);
    const double first_soft_s = first_traj[0].soft_s(0);
    const double first_lam = first_traj[0].lam(0);
    const double first_l1_weight = first_prob[0].l1_weight(0);
    const double first_l2_weight = first_prob[0].l2_weight(0);
    const double first_mu = solver.get_info().mu;
    double first_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, first_control), ApiStatus::OK);
    ASSERT_NEAR(first_prob.objective_scale, 1.0, 1e-12);
    ASSERT_NEAR(first_prob[0].constraint_row_scale(0), 0.1, 1e-12);

    config.objective_scale_max = 0.01;
    config.constraint_row_scale_min = 0.5;
    config.constraint_row_scale_max = 0.5;
    config.max_iters = 0;
    ASSERT_EQ(solver.set_config(config), ApiStatus::OK);
    const SolverStatus second_status = solver.solve();
    EXPECT_TRUE(second_status == SolverStatus::OPTIMAL || second_status == SolverStatus::FEASIBLE)
        << status_to_string(second_status);

    const auto& second_traj = Access::get_trajectory(solver);
    const auto& second_prob = Access::get_problem(solver);
    double second_control = 0.0;
    ASSERT_EQ(solver.get_control(0, 0, second_control), ApiStatus::OK);
    ASSERT_NEAR(second_prob.objective_scale, 0.01, 1e-12);
    ASSERT_NEAR(second_prob[0].constraint_row_scale(0), 0.5, 1e-12);
    EXPECT_NEAR(second_traj[0].s(0), 5.0 * first_s, 1e-9);
    EXPECT_NEAR(second_traj[0].soft_s(0), 5.0 * first_soft_s, 1e-9);
    EXPECT_NEAR(second_traj[0].lam(0), 0.002 * first_lam, 1e-9);
    EXPECT_NEAR(second_prob[0].l1_weight(0), 0.002 * first_l1_weight, 1e-12);
    EXPECT_NEAR(second_prob[0].l2_weight(0), 0.0004 * first_l2_weight, 1e-12);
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

    StageIterate<double, LargeObjectiveCurvatureModel::NX, LargeObjectiveCurvatureModel::NU,
        LargeObjectiveCurvatureModel::NC>
        iter;
    StageProblemData<double, LargeObjectiveCurvatureModel::NC, LargeObjectiveCurvatureModel::NP>
        prob;
    StageLinearization<double, LargeObjectiveCurvatureModel::NX, LargeObjectiveCurvatureModel::NU,
        LargeObjectiveCurvatureModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();
    iter.x(0) = 2.0;
    iter.u(0) = 3.0;

    const double obj_scale
        = detail::evaluate_model_stage<LargeObjectiveCurvatureModel>(iter, prob, config, 0.1, lin);

    const double unscaled_cost = 50.0 * 2.0 * 2.0 + 12.5 * 3.0 * 3.0;
    EXPECT_NEAR(obj_scale, 0.01, 1e-12);
    EXPECT_NEAR(iter.cost_unscaled, unscaled_cost, 1e-12);
    EXPECT_NEAR(iter.cost, unscaled_cost * 0.01, 1e-12);
    EXPECT_NEAR(lin.q(0), 2.0, 1e-12);
    EXPECT_NEAR(lin.r(0), 0.75, 1e-12);
    EXPECT_NEAR(lin.Q(0, 0), 1.0, 1e-12);
    EXPECT_NEAR(lin.R(0, 0), 0.25, 1e-12);
}

TEST(ScalingRegressionTest, HessianGershgorinOverflowUsesMinimumObjectiveScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    config.objective_scale_min = 1e-4;
    config.objective_scale_max = 1.0;

    StageIterate<double, OverflowObjectiveCurvatureModel::NX, OverflowObjectiveCurvatureModel::NU,
        OverflowObjectiveCurvatureModel::NC>
        iter;
    StageProblemData<double, OverflowObjectiveCurvatureModel::NC,
        OverflowObjectiveCurvatureModel::NP>
        prob;
    StageLinearization<double, OverflowObjectiveCurvatureModel::NX,
        OverflowObjectiveCurvatureModel::NU, OverflowObjectiveCurvatureModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();

    const double obj_scale = detail::evaluate_model_stage<OverflowObjectiveCurvatureModel>(
        iter, prob, config, 0.1, lin);

    EXPECT_DOUBLE_EQ(obj_scale, config.objective_scale_min)
        << "Finite huge curvature can overflow the row-sum estimate; that should clamp to "
           "the minimum configured scale instead of falling back to neutral scaling.";
    EXPECT_TRUE(std::isfinite(lin.Q(0, 0)));
    EXPECT_TRUE(std::isfinite(lin.H(0, 0)));
}

TEST(ScalingRegressionTest, HessianGershgorinPropagatesNaNObjectiveScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.objective_scaling = ObjectiveScalingMethod::HESSIAN_GERSHGORIN;

    StageIterate<double, NaNObjectiveCurvatureModel::NX, NaNObjectiveCurvatureModel::NU,
        NaNObjectiveCurvatureModel::NC>
        iter;
    StageProblemData<double, NaNObjectiveCurvatureModel::NC, NaNObjectiveCurvatureModel::NP> prob;
    StageLinearization<double, NaNObjectiveCurvatureModel::NX, NaNObjectiveCurvatureModel::NU,
        NaNObjectiveCurvatureModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();

    const double obj_scale
        = detail::evaluate_model_stage<NaNObjectiveCurvatureModel>(iter, prob, config, 0.1, lin);

    EXPECT_TRUE(std::isnan(obj_scale))
        << "NaN curvature must not be swallowed by the Gershgorin max-reduction.";
}

TEST(ScalingRegressionTest, AutomaticRowScalingPropagatesNaNRowScale)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.constraint_scaling = ConstraintScalingMethod::ROW_INF_NORM;

    StageIterate<double, NaNConstraintScaleModel::NX, NaNConstraintScaleModel::NU,
        NaNConstraintScaleModel::NC>
        iter;
    StageProblemData<double, NaNConstraintScaleModel::NC, NaNConstraintScaleModel::NP> prob;
    StageLinearization<double, NaNConstraintScaleModel::NX, NaNConstraintScaleModel::NU,
        NaNConstraintScaleModel::NC>
        lin;
    iter.set_zero();
    prob.set_zero();
    lin.set_zero();

    detail::evaluate_model_stage<NaNConstraintScaleModel>(
        iter, prob, config, 0.1, lin, false, true);

    EXPECT_TRUE(std::isnan(prob.constraint_row_scale(0)))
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

        const auto& prob = Access::get_problem(solver);
        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < CarModel::NC; ++i) {
                out.g[k][i] = solver.get_constraint_val(k, i);
                const double row_scale = prob[k].constraint_row_scale(i);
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
