#pragma once

#include "minisolver/core/model_traits.h"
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
template <typename Model, typename IterArray, typename ProbArray, typename LinArray>
DualResidualResult evaluate_reduced_dual_residual(const IterArray& traj,
    const ProbArray& prob_stages, const LinArray& lin, int N, const SolverConfig& config)
{
    using IterStage = typename IterArray::value_type;
    using LinStage = typename LinArray::value_type;
    const bool row_scaled = constraint_row_scaling_active(config);

    MSVec<double, IterStage::NX> costate_next = lin[N].q;
    if constexpr (IterStage::NC > 0) {
        if constexpr (model_nc_box_v<Model> > 0) {
            MSVec<double, LinStage::NC_GEN> lam_gen_N;
            for (int i = 0; i < IterStage::NC; ++i) {
                const ConstraintRowMeta meta = constraint_row_meta<Model>(i);
                if (meta.kind == ConstraintRowKind::BOX_STATE) {
                    const double c = effective_box_coeff(meta, i, prob_stages[N], row_scaled);
                    costate_next(meta.index) += c * traj[N].lam(i);
                } else if (meta.kind == ConstraintRowKind::GENERAL) {
                    if constexpr (LinStage::NC_GEN > 0) {
                        lam_gen_N(meta.index) = traj[N].lam(i);
                    }
                }
            }
            if constexpr (LinStage::NC_GEN > 0) {
                MatOps::mult_add_transA_v(costate_next, lin[N].C, lam_gen_N);
            }
        } else {
            (void)prob_stages;
            (void)row_scaled;
            if constexpr (LinStage::NC_GEN > 0) {
                MatOps::mult_add_transA_v(costate_next, lin[N].C, traj[N].lam);
            }
        }
    }
    if (!MatOps::all_finite(costate_next)) {
        return {};
    }

    double max_dual_inf = 0.0;
    for (int k = N - 1; k >= 0; --k) {
        const auto& iter = traj[k];
        const auto& prob = prob_stages[k];
        const auto& l = lin[k];

        MSVec<double, IterStage::NU> control_stationarity = l.r;
        MatOps::mult_add_transA_v(control_stationarity, l.B, costate_next);

        MSVec<double, IterStage::NX> costate = l.q;
        MatOps::mult_add_transA_v(costate, l.A, costate_next);

        if constexpr (IterStage::NC > 0) {
            if constexpr (model_nc_box_v<Model> > 0) {
                MSVec<double, LinStage::NC_GEN> lam_gen;
                for (int i = 0; i < IterStage::NC; ++i) {
                    const ConstraintRowMeta meta = constraint_row_meta<Model>(i);
                    if (meta.kind == ConstraintRowKind::BOX_STATE) {
                        const double c = effective_box_coeff(meta, i, prob, row_scaled);
                        costate(meta.index) += c * iter.lam(i);
                    } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                        const double c = effective_box_coeff(meta, i, prob, row_scaled);
                        control_stationarity(meta.index) += c * iter.lam(i);
                    } else {
                        if constexpr (LinStage::NC_GEN > 0) {
                            lam_gen(meta.index) = iter.lam(i);
                        }
                    }
                }
                if constexpr (LinStage::NC_GEN > 0) {
                    MatOps::mult_add_transA_v(control_stationarity, l.D, lam_gen);
                    MatOps::mult_add_transA_v(costate, l.C, lam_gen);
                }
            } else {
                if constexpr (LinStage::NC_GEN > 0) {
                    MatOps::mult_add_transA_v(control_stationarity, l.D, iter.lam);
                    MatOps::mult_add_transA_v(costate, l.C, iter.lam);
                }
            }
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

        if (!MatOps::all_finite(costate)) {
            return {};
        }
        costate_next = costate;
    }

    return { true, max_dual_inf };
}

} // namespace minisolver::detail
