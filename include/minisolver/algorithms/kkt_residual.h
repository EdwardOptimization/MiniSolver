#pragma once

#include "minisolver/core/types.h"
#include <limits>

namespace minisolver::detail {

struct DualResidualResult {
    bool ok = false;
    double inf_norm = std::numeric_limits<double>::infinity();
};

// Recover the dynamics costates with a discrete adjoint sweep, then measure the
// remaining control stationarity residual. State stationarity is satisfied by
// construction; x0 is fixed and therefore has no stationarity condition.
template <typename TrajArray>
DualResidualResult evaluate_reduced_dual_residual(const TrajArray& traj, int N)
{
    using Knot = typename TrajArray::value_type;

    MSVec<double, Knot::NX> costate_next = traj[N].q;
    if constexpr (Knot::NC > 0) {
        MatOps::mult_add_transA_v(costate_next, traj[N].C, traj[N].lam);
    }
    if (!MatOps::all_finite(costate_next)) {
        return {};
    }

    double max_dual_inf = 0.0;
    for (int k = N - 1; k >= 0; --k) {
        const auto& kp = traj[k];

        MSVec<double, Knot::NU> control_stationarity = kp.r;
        MatOps::mult_add_transA_v(control_stationarity, kp.B, costate_next);
        if constexpr (Knot::NC > 0) {
            MatOps::mult_add_transA_v(control_stationarity, kp.D, kp.lam);
        }
        if (!MatOps::all_finite(control_stationarity)) {
            return {};
        }

        const double control_inf = MatOps::norm_inf(control_stationarity);
        if (!MatOps::is_finite_scalar(control_inf)) {
            return {};
        }
        if (control_inf > max_dual_inf) {
            max_dual_inf = control_inf;
        }

        MSVec<double, Knot::NX> costate = kp.q;
        MatOps::mult_add_transA_v(costate, kp.A, costate_next);
        if constexpr (Knot::NC > 0) {
            MatOps::mult_add_transA_v(costate, kp.C, kp.lam);
        }
        if (!MatOps::all_finite(costate)) {
            return {};
        }
        costate_next = costate;
    }

    return { true, max_dual_inf };
}

} // namespace minisolver::detail
