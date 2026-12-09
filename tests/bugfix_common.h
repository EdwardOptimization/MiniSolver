#pragma once

#include "solver_internal_access.h"
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

using namespace minisolver;

// Minimal test model: 1 state, 1 control, 1 hard control constraint.
struct BugTestModel {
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
        MSVec<T, NX> xn;
        xn(0) = x(0) + u(0) * dt;
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0) + T(0.01) * iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.u(0) - T(1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = T(-1.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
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
        lin.r(0) = T(0.02) * iter.u(0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(0.02);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(1.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(0.0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(0.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(0.0);
        lin.D(0, 0) = T(0.0);
    }
};

// L1 soft-constraint model for testing L1-specific IPM behavior.
struct L1TestModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr double soft_weight = 100.0;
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
        T diff = iter.x(0) - T(10.0);
        iter.cost_unscaled = diff * diff + T(0.01) * iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.x(0) - T(5.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        T diff = iter.x(0) - T(10.0);
        iter.cost_unscaled = diff * diff;
        iter.cost = iter.cost_unscaled;
        iter.g_unscaled(0) = iter.x(0) - T(5.0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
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
        T diff = iter.x(0) - T(10.0);
        lin.q(0) = T(2.0) * diff;
        lin.r(0) = T(0.02) * iter.u(0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(0.02);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        T diff = iter.x(0) - T(10.0);
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * diff;
        lin.r(0) = T(0.0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(0.0);
        lin.H(0, 0) = T(0.0);
        lin.C(0, 0) = T(1.0);
        lin.D(0, 0) = T(0.0);
    }
};
