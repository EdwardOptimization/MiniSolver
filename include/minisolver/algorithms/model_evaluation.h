#pragma once

#include "minisolver/core/constraint_semantics.h"
#include "minisolver/core/model_traits.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/integrator/implicit_integrator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace minisolver {
namespace detail {

    template <typename Model, typename IterStage, typename ProbStage, typename = void>
    struct has_compute_soc_constraints : std::false_type { };

    template <typename Model, typename IterStage, typename ProbStage>
    struct has_compute_soc_constraints<Model, IterStage, ProbStage,
        std::void_t<decltype(Model::template compute_soc_constraints<double>(
            std::declval<const IterStage&>(), std::declval<const ProbStage&>(),
            std::declval<IterStage&>()))>> : std::true_type { };

    template <typename Model, typename IterStage>
    double true_constraint_value(const IterStage& iter, int idx)
    {
        return iter.g_true(idx);
    }

    template <typename Model, typename IterStage>
    double unscaled_true_constraint_value(
        const IterStage& iter, int idx, const SolverConfig& config)
    {
        if (constraint_row_scaling_active(config)) {
            return iter.g_unscaled(idx);
        }
        return iter.g_true(idx);
    }

    template <typename ProbStage>
    double active_constraint_row_scale(const ProbStage& prob, const SolverConfig& config, int row)
    {
        if (!constraint_row_scaling_active(config)) {
            return 1.0;
        }
        return prob.constraint_row_scale(row);
    }

    inline double accumulate_scale_norm(double current, double candidate)
    {
        if (std::isnan(current)) {
            return current;
        }
        if (std::isnan(candidate)) {
            return candidate;
        }
        return std::max(current, candidate);
    }

    template <typename LinStage>
    double compute_hessian_gershgorin_objective_scale(
        const LinStage& lin, const SolverConfig& config)
    {
        double max_row_sum = 0.0;

        for (int row = 0; row < LinStage::NX; ++row) {
            double row_sum = 0.0;
            for (int col = 0; col < LinStage::NX; ++col) {
                row_sum += std::abs(lin.Q(row, col));
            }
            for (int col = 0; col < LinStage::NU; ++col) {
                row_sum += std::abs(lin.H(col, row));
            }
            max_row_sum = accumulate_scale_norm(max_row_sum, row_sum);
        }

        for (int row = 0; row < LinStage::NU; ++row) {
            double row_sum = 0.0;
            for (int col = 0; col < LinStage::NX; ++col) {
                row_sum += std::abs(lin.H(row, col));
            }
            for (int col = 0; col < LinStage::NU; ++col) {
                row_sum += std::abs(lin.R(row, col));
            }
            max_row_sum = accumulate_scale_norm(max_row_sum, row_sum);
        }

        if (std::isinf(max_row_sum)) {
            return config.objective_scale_min;
        }
        if (std::isnan(max_row_sum)) {
            return max_row_sum;
        }

        max_row_sum = std::max(max_row_sum, 1.0);
        const double raw_scale = 1.0 / max_row_sum;
        return std::min(
            config.objective_scale_max, std::max(config.objective_scale_min, raw_scale));
    }

    template <typename IterStage, typename LinStage>
    double compute_auto_constraint_row_scale(
        const IterStage& iter, const LinStage& lin, const SolverConfig& config, int row)
    {
        static_assert(LinStage::NC_GEN == LinStage::NC,
            "Model-free compute_auto_constraint_row_scale requires dense NC_GEN == NC");
        double row_norm = std::abs(iter.g_unscaled(row));
        if constexpr (LinStage::NC_GEN > 0) {
            for (int j = 0; j < LinStage::NX; ++j) {
                row_norm = accumulate_scale_norm(row_norm, std::abs(lin.C(row, j)));
            }
            for (int j = 0; j < LinStage::NU; ++j) {
                row_norm = accumulate_scale_norm(row_norm, std::abs(lin.D(row, j)));
            }
        }
        if (std::isinf(row_norm)) {
            return config.constraint_row_scale_min;
        }
        if (std::isnan(row_norm)) {
            return row_norm;
        }

        row_norm = std::max(row_norm, 1.0);
        const double raw_scale = 1.0 / row_norm;
        return std::min(
            config.constraint_row_scale_max, std::max(config.constraint_row_scale_min, raw_scale));
    }

    template <typename Model, typename IterStage, typename LinStage>
    double compute_auto_constraint_row_scale(const IterStage& iter, const LinStage& lin,
        const SolverConfig& config, int row, bool is_terminal = false)
    {
        if constexpr (model_nc_box_v<Model> == 0) {
            (void)is_terminal;
            return compute_auto_constraint_row_scale(iter, lin, config, row);
        } else {
            double row_norm = std::abs(iter.g_unscaled(row));
            const ConstraintRowMeta meta = constraint_row_meta<Model>(row);
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                row_norm = accumulate_scale_norm(row_norm, std::abs(meta.coeff));
            } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                if (!is_terminal) {
                    row_norm = accumulate_scale_norm(row_norm, std::abs(meta.coeff));
                }
            } else {
                if constexpr (LinStage::NC_GEN > 0) {
                    for (int j = 0; j < LinStage::NX; ++j) {
                        row_norm = accumulate_scale_norm(row_norm, std::abs(lin.C(meta.index, j)));
                    }
                    for (int j = 0; j < LinStage::NU; ++j) {
                        row_norm = accumulate_scale_norm(row_norm, std::abs(lin.D(meta.index, j)));
                    }
                }
            }
            if (std::isinf(row_norm)) {
                return config.constraint_row_scale_min;
            }
            if (std::isnan(row_norm)) {
                return row_norm;
            }

            row_norm = std::max(row_norm, 1.0);
            const double raw_scale = 1.0 / row_norm;
            return std::min(config.constraint_row_scale_max,
                std::max(config.constraint_row_scale_min, raw_scale));
        }
    }

    template <typename IterStage, typename ProbStage>
    void apply_stage_value_scaling(
        IterStage& iter, const ProbStage& prob, double objective_scale, const SolverConfig& config)
    {
        const double active_obj_scale = objective_scaling_active(config) ? objective_scale : 1.0;
        iter.cost = iter.cost_unscaled * active_obj_scale;

        if (!constraint_row_scaling_active(config)) {
            iter.g_true = iter.g_unscaled;
            return;
        }

        for (int i = 0; i < IterStage::NC; ++i) {
            const double scale = prob.constraint_row_scale(i);
            iter.g_val(i) *= scale;
            iter.g_true(i) = iter.g_unscaled(i) * scale;
        }
    }

    template <typename Model, typename ProbStage, typename LinStage>
    void apply_stage_linearization_scaling(
        const ProbStage& prob, double objective_scale, const SolverConfig& config, LinStage& lin)
    {
        if (objective_scaling_active(config)) {
            lin.q = lin.q * objective_scale;
            lin.r = lin.r * objective_scale;
            lin.Q = lin.Q * objective_scale;
            lin.R = lin.R * objective_scale;
            lin.H = lin.H * objective_scale;
        }

        if constexpr (LinStage::NC_GEN > 0) {
            if (constraint_row_scaling_active(config)) {
                for (int i = 0; i < ProbStage::NC; ++i) {
                    const ConstraintRowMeta meta = constraint_row_meta<Model>(i);
                    if (meta.kind != ConstraintRowKind::GENERAL) {
                        continue;
                    }
                    const double scale = prob.constraint_row_scale(i);
                    for (int j = 0; j < LinStage::NX; ++j) {
                        lin.C(meta.index, j) *= scale;
                    }
                    for (int j = 0; j < LinStage::NU; ++j) {
                        lin.D(meta.index, j) *= scale;
                    }
                }
            }
        }
    }

    // =========================================================================
    // 1. Value-Only Evaluation (used in Line Search trials & rollout; zero
    //    Jacobian/Hessian computations, zero sensitivity LU in implicit modes)
    // =========================================================================
    template <typename Model, typename IterStage, typename ProbStage>
    void evaluate_stage_values_raw(IterStage& iter, const ProbStage& prob,
        const SolverConfig& config, double dt, bool is_terminal = false)
    {
        if (is_terminal) {
            Model::template eval_terminal_values<double>(iter, prob);
            iter.f_resid.setZero();
        } else {
            iter.f_resid = dispatch_integrate<Model>(
                iter.x, iter.u, prob.p, dt, config.integrator, config.newton_config);
            Model::template eval_stage_values<double>(iter, prob);
        }
    }

    template <typename Model, typename IterStage, typename ProbStage>
    void evaluate_stage_values(IterStage& iter, const ProbStage& prob, double objective_scale,
        const SolverConfig& config, double dt, bool is_terminal = false)
    {
        evaluate_stage_values_raw<Model>(iter, prob, config, dt, is_terminal);
        apply_stage_value_scaling(iter, prob, objective_scale, config);
    }

    // =========================================================================
    // 2. Linearization-Only Evaluation (evaluated once per outer iteration at
    //    the active iterate; IterStage and ProbStage are strictly read-only)
    // =========================================================================
    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    void evaluate_stage_linearization_raw(const IterStage& iter, const ProbStage& prob,
        const SolverConfig& config, double dt, LinStage& lin, bool is_terminal = false)
    {
        const bool gn_only
            = (config.hessian_approximation == HessianApproximation::OBJECTIVE_HESSIAN_ONLY);
        if (is_terminal) {
            if (gn_only) {
                Model::template eval_terminal_linearization<double, 0>(iter, prob, lin);
            } else {
                Model::template eval_terminal_linearization<double, 1>(iter, prob, lin);
            }
            lin.A.setZero();
            lin.B.setZero();
        } else {
            dispatch_dynamics_linearization<Model>(
                iter, prob, config.integrator, dt, lin, config.newton_config);
            if (gn_only) {
                Model::template eval_stage_linearization<double, 0>(iter, prob, lin);
            } else {
                Model::template eval_stage_linearization<double, 1>(iter, prob, lin);
            }
        }
    }

    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    void evaluate_stage_linearization(const IterStage& iter, const ProbStage& prob,
        double objective_scale, const SolverConfig& config, double dt, LinStage& lin,
        bool is_terminal = false)
    {
        evaluate_stage_linearization_raw<Model>(iter, prob, config, dt, lin, is_terminal);
        apply_stage_linearization_scaling<Model>(prob, objective_scale, config, lin);
    }

    // =========================================================================
    // 3. Combined Stage Evaluation (values + linearization; shares single
    //    Newton solve for implicit integrators and optionally computes scaling)
    // =========================================================================
    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    void evaluate_model_stage_raw(IterStage& iter, const ProbStage& prob,
        const SolverConfig& config, double dt, LinStage& lin, bool is_terminal = false)
    {
        const bool gn_only
            = (config.hessian_approximation == HessianApproximation::OBJECTIVE_HESSIAN_ONLY);
        if (is_terminal) {
            Model::template eval_terminal_values<double>(iter, prob);
            iter.f_resid.setZero();
            if (gn_only) {
                Model::template eval_terminal_linearization<double, 0>(iter, prob, lin);
            } else {
                Model::template eval_terminal_linearization<double, 1>(iter, prob, lin);
            }
            lin.A.setZero();
            lin.B.setZero();
        } else {
            dispatch_compute_dynamics<Model>(
                iter, prob, config.integrator, dt, lin, config.newton_config);
            Model::template eval_stage_values<double>(iter, prob);
            if (gn_only) {
                Model::template eval_stage_linearization<double, 0>(iter, prob, lin);
            } else {
                Model::template eval_stage_linearization<double, 1>(iter, prob, lin);
            }
        }
    }

    // Single-stage evaluation with active (or freshly derived) objective & row scaling.
    template <typename Model, typename IterStage, typename ProbStage, typename LinStage>
    double evaluate_model_stage(IterStage& iter, ProbStage& prob, const SolverConfig& config,
        double dt, LinStage& lin, bool is_terminal = false,
        bool refresh_auto_constraint_scaling = false, double fixed_objective_scale = -1.0)
    {
        evaluate_model_stage_raw<Model>(iter, prob, config, dt, lin, is_terminal);

        double stage_obj_scale = 1.0;
        if (objective_scaling_active(config)) {
            stage_obj_scale = (fixed_objective_scale > 0.0)
                ? fixed_objective_scale
                : compute_hessian_gershgorin_objective_scale(lin, config);
        }

        if (!constraint_row_scaling_active(config)) {
            prob.constraint_row_scale.setOnes();
        } else if (refresh_auto_constraint_scaling) {
            for (int i = 0; i < ProbStage::NC; ++i) {
                prob.constraint_row_scale(i)
                    = compute_auto_constraint_row_scale<Model>(iter, lin, config, i, is_terminal);
            }
        }

        apply_stage_value_scaling(iter, prob, stage_obj_scale, config);
        apply_stage_linearization_scaling<Model>(prob, stage_obj_scale, config, lin);
        refresh_soft_constraint_weights<Model>(prob, stage_obj_scale, config);
        return stage_obj_scale;
    }

    // Trajectory-wide presolve evaluation that derives a uniform trajectory objective_scale
    // and per-stage constraint_row_scale directly from unscaled packets in one clean pass.
    template <typename Model, typename IterArray, typename ProblemDataType, typename LinArray>
    void evaluate_trajectory_and_refresh_scaling(IterArray& traj, ProblemDataType& problem,
        LinArray& lin, int N, const SolverConfig& config, bool refresh_auto_scaling)
    {
        for (int k = 0; k <= N; ++k) {
            const double current_dt = (k < N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
            evaluate_model_stage_raw<Model>(
                traj[k], problem[k], config, current_dt, lin[k], k == N);
        }

        if (refresh_auto_scaling) {
            if (objective_scaling_active(config)) {
                double traj_scale = compute_hessian_gershgorin_objective_scale(lin[0], config);
                for (int k = 1; k <= N; ++k) {
                    const double stage_scale
                        = compute_hessian_gershgorin_objective_scale(lin[k], config);
                    if (std::isnan(traj_scale) || std::isnan(stage_scale)) {
                        traj_scale = std::numeric_limits<double>::quiet_NaN();
                        break;
                    }
                    traj_scale = std::min(traj_scale, stage_scale);
                }
                problem.objective_scale = traj_scale;
            } else {
                problem.objective_scale = 1.0;
            }

            for (int k = 0; k <= N; ++k) {
                if (!constraint_row_scaling_active(config)) {
                    problem[k].constraint_row_scale.setOnes();
                } else {
                    for (int i = 0; i < ProblemDataType::StageType::NC; ++i) {
                        problem[k].constraint_row_scale(i)
                            = compute_auto_constraint_row_scale<Model>(
                                traj[k], lin[k], config, i, k == N);
                    }
                }
            }
        } else if (!objective_scaling_active(config)) {
            problem.objective_scale = 1.0;
        }

        for (int k = 0; k <= N; ++k) {
            apply_stage_value_scaling(traj[k], problem[k], problem.objective_scale, config);
            apply_stage_linearization_scaling<Model>(
                problem[k], problem.objective_scale, config, lin[k]);
            refresh_soft_constraint_weights<Model>(problem[k], problem.objective_scale, config);
        }
    }

    // =========================================================================
    // 4. SOC Trial Constraint Evaluation
    // =========================================================================
    template <typename Model, typename IterStage, typename ProbStage>
    void evaluate_soc_constraints(const IterStage& active_iter, ProbStage& prob,
        IterStage& trial_iter, double objective_scale, const SolverConfig& config,
        bool is_terminal = false)
    {
        refresh_soft_constraint_weights<Model>(prob, objective_scale, config);
        if constexpr (has_compute_soc_constraints<Model, IterStage, ProbStage>::value) {
            if (is_terminal) {
                Model::template eval_terminal_values<double>(trial_iter, prob);
                // Re-apply projected SOC rows only when terminal projection is needed:
                // generated compute_soc_constraints overrides projected rows on trial_iter.
                IterStage soc_tmp = trial_iter;
                Model::template compute_soc_constraints<double>(active_iter, prob, soc_tmp);
                for (int i = 0; i < IterStage::NC; ++i) {
                    if (trial_iter.g_unscaled(i) != 0.0 || trial_iter.g_val(i) != 0.0) {
                        trial_iter.g_val(i) = soc_tmp.g_val(i);
                    }
                }
            } else {
                Model::template compute_soc_constraints<double>(active_iter, prob, trial_iter);
            }
            apply_stage_value_scaling(trial_iter, prob, objective_scale, config);
        } else {
            (void)active_iter;
            if (is_terminal) {
                Model::template eval_terminal_values<double>(trial_iter, prob);
            } else {
                Model::template eval_stage_values<double>(trial_iter, prob);
            }
            apply_stage_value_scaling(trial_iter, prob, objective_scale, config);
        }
    }

} // namespace detail
} // namespace minisolver
