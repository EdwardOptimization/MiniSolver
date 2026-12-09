#pragma once
#include "minisolver/core/constraint_semantics.h"
#include "minisolver/core/types.h"
#include <algorithm>
#include <cmath>

namespace minisolver {

// Fraction-to-Boundary Rule for Interior Point Methods
template <typename ModelType, typename IterArray, typename ProbArray, typename DirArray>
double fraction_to_boundary_rule(const IterArray& traj, const ProbArray& prob_stages,
    const DirArray& dir, int N, double tau = 0.995, const SolverConfig& config = SolverConfig())
{
    using IterStage = typename IterArray::value_type;
    double alpha_s = 1.0;
    double alpha_lam = 1.0;
    double alpha_soft_s = 1.0;

    constexpr int NC = IterStage::NC;

    for (int k = 0; k <= N; ++k) {
        const auto& iter = traj[k];
        const auto& prob = prob_stages[k];
        const auto& step = dir[k];
        for (int i = 0; i < NC; ++i) {
            double s = iter.s(i);
            double ds = step.ds(i);
            double lam = iter.lam(i);
            double dlam = step.dlam(i);

            if (ds < 0) {
                alpha_s = std::min(alpha_s, -tau * s / ds);
            }

            if (dlam < 0) {
                alpha_lam = std::min(alpha_lam, -tau * lam / dlam);
            }

            if (detail::active_l1_soft_constraint<ModelType>(prob, i, config)) {
                const double w = prob.l1_weight(i);
                double ss = iter.soft_s(i);
                double dss = step.dsoft_s(i);
                if (dss < 0) {
                    alpha_soft_s = std::min(alpha_soft_s, -tau * ss / dss);
                }

                const double soft_dual_floor = detail::l1_soft_dual_floor(w, config);
                double gap = detail::l1_soft_dual_gap<ModelType>(iter, prob, i) - soft_dual_floor;
                const double dgap = detail::l1_soft_dual_direction<ModelType>(step, prob, i);
                if (dgap < 0.0) {
                    if (gap < 0.0) {
                        gap = 0.0;
                    }
                    alpha_lam = std::min(alpha_lam, tau * gap / (-dgap));
                }
            }
        }
    }
    return std::min({ alpha_s, alpha_lam, alpha_soft_s });
}

} // namespace minisolver
