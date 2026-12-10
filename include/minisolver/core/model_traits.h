#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"

namespace minisolver {
namespace detail {

    // Optional compile-time box-bound row classification emitted by MiniModel.py.
    // Handwritten models without NC_GEN / constraint_row_meta default to NC_GEN = NC.
    template <typename, typename = void> struct has_constraint_row_meta : std::false_type { };

    template <typename Model>
    struct has_constraint_row_meta<Model,
        std::void_t<decltype(Model::NC_GEN), decltype(Model::constraint_row_meta)>>
        : std::true_type { };

    template <typename Model>
    inline constexpr bool has_constraint_row_meta_v = has_constraint_row_meta<Model>::value;

    template <typename Model, bool HasMeta = has_constraint_row_meta_v<Model>>
    struct model_nc_gen_helper {
        static constexpr int value = Model::NC;
    };

    template <typename Model> struct model_nc_gen_helper<Model, true> {
        static constexpr int value = Model::NC_GEN;
    };

    template <typename Model>
    inline constexpr int model_nc_gen_v = model_nc_gen_helper<Model>::value;

    template <typename Model>
    inline constexpr int model_nc_box_v = Model::NC - model_nc_gen_v<Model>;

    template <typename T, typename Model>
    using ModelStageLinearization
        = StageLinearization<T, Model::NX, Model::NU, Model::NC, model_nc_gen_v<Model>>;

    template <typename Model> constexpr ConstraintRowMeta constraint_row_meta(int row)
    {
        if constexpr (has_constraint_row_meta_v<Model>) {
            return Model::constraint_row_meta[static_cast<std::size_t>(row)];
        } else {
            return ConstraintRowMeta { ConstraintRowKind::GENERAL, row, 0.0 };
        }
    }

    template <typename ProbStage>
    inline double effective_box_coeff(
        const ConstraintRowMeta& meta, int row, const ProbStage& prob, bool row_scaling_active)
    {
        return row_scaling_active ? (meta.coeff * prob.constraint_row_scale(row)) : meta.coeff;
    }

    template <typename Model, typename LinStage, typename ProbStage, typename DirStage>
    inline double constraint_jacobian_step(const LinStage& lin, const ProbStage& prob,
        const DirStage& step, int row, bool row_scaling_active, bool is_terminal)
    {
        if constexpr (model_nc_box_v<Model> > 0) {
            const ConstraintRowMeta meta = constraint_row_meta<Model>(row);
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                return effective_box_coeff(meta, row, prob, row_scaling_active)
                    * step.dx(meta.index);
            }
            if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                if (is_terminal) {
                    return 0.0;
                }
                return effective_box_coeff(meta, row, prob, row_scaling_active)
                    * step.du(meta.index);
            }
            double delta = 0.0;
            if constexpr (LinStage::NC_GEN > 0) {
                for (int j = 0; j < Model::NX; ++j) {
                    delta += lin.C(meta.index, j) * step.dx(j);
                }
                if (!is_terminal) {
                    for (int j = 0; j < Model::NU; ++j) {
                        delta += lin.D(meta.index, j) * step.du(j);
                    }
                }
            }
            return delta;
        } else {
            double delta = 0.0;
            if constexpr (LinStage::NC_GEN > 0) {
                for (int j = 0; j < Model::NX; ++j) {
                    delta += lin.C(row, j) * step.dx(j);
                }
                if (!is_terminal) {
                    for (int j = 0; j < Model::NU; ++j) {
                        delta += lin.D(row, j) * step.du(j);
                    }
                }
            }
            return delta;
        }
    }

    // Optional marker emitted by MiniModel.py. Fused/generated paths are valid only
    // for the integrator used at code-generation time.
    template <typename, typename = void> struct has_generated_integrator : std::false_type { };

    template <typename Model>
    struct has_generated_integrator<Model, std::void_t<decltype(Model::generated_integrator)>>
        : std::true_type { };

    template <typename Model>
    static constexpr bool has_generated_integrator_v = has_generated_integrator<Model>::value;

    // Optional stable model/codegen fingerprint emitted by MiniModel.py.
    template <typename, typename = void> struct has_model_fingerprint : std::false_type { };

    template <typename Model>
    struct has_model_fingerprint<Model, std::void_t<decltype(Model::model_fingerprint)>>
        : std::true_type { };

    template <typename Model>
    static constexpr bool has_model_fingerprint_v = has_model_fingerprint<Model>::value;

    template <typename Model> bool generated_integrator_matches(IntegratorType integrator)
    {
        if constexpr (has_generated_integrator_v<Model>) {
            return Model::generated_integrator == integrator;
        } else {
            return true;
        }
    }

    template <typename Model> bool model_integrator_family_compatible(IntegratorType integrator)
    {
        if constexpr (has_generated_integrator_v<Model>) {
            const bool model_is_discrete = Model::generated_integrator == IntegratorType::DISCRETE;
            const bool requested_is_discrete = integrator == IntegratorType::DISCRETE;
            return model_is_discrete == requested_is_discrete;
        } else {
            return true;
        }
    }

    inline bool constraint_row_scaling_active(const SolverConfig& config)
    {
        return config.constraint_scaling == ConstraintScalingMethod::ROW_INF_NORM
            || config.problem_scaling == ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    }

    inline bool constraint_row_scale_bounds_valid(const SolverConfig& config)
    {
        return std::isfinite(config.constraint_row_scale_min)
            && std::isfinite(config.constraint_row_scale_max)
            && config.constraint_row_scale_min > 0.0
            && config.constraint_row_scale_max >= config.constraint_row_scale_min;
    }

    inline bool constraint_scaling_plan_valid(const SolverConfig& config)
    {
        if (config.constraint_scaling == ConstraintScalingMethod::NONE) {
            return true;
        }
        if (config.constraint_scaling == ConstraintScalingMethod::ROW_INF_NORM) {
            return constraint_row_scale_bounds_valid(config);
        }
        return false;
    }

    inline bool objective_scaling_active(const SolverConfig& config)
    {
        return config.objective_scaling == ObjectiveScalingMethod::HESSIAN_GERSHGORIN
            || config.problem_scaling == ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    }

    inline bool objective_scale_bounds_valid(const SolverConfig& config)
    {
        return std::isfinite(config.objective_scale_min)
            && std::isfinite(config.objective_scale_max) && config.objective_scale_min > 0.0
            && config.objective_scale_max >= config.objective_scale_min;
    }

    inline bool objective_scaling_method_valid(ObjectiveScalingMethod method)
    {
        return method == ObjectiveScalingMethod::NONE
            || method == ObjectiveScalingMethod::HESSIAN_GERSHGORIN;
    }

    inline bool objective_scaling_plan_valid(const SolverConfig& config)
    {
        return objective_scaling_method_valid(config.objective_scaling)
            && (!objective_scaling_active(config) || objective_scale_bounds_valid(config));
    }

    inline bool problem_scaling_active(const SolverConfig& config)
    {
        return config.problem_scaling == ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    }

    inline bool problem_scaling_method_valid(ProblemScalingMethod method)
    {
        return method == ProblemScalingMethod::NONE
            || method == ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    }

    inline bool problem_scaling_plan_valid(const SolverConfig& config)
    {
        return problem_scaling_method_valid(config.problem_scaling)
            && (!problem_scaling_active(config)
                || (constraint_row_scale_bounds_valid(config)
                    && objective_scale_bounds_valid(config)));
    }

} // namespace detail
} // namespace minisolver
