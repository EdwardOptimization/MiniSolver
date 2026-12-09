#pragma once

#include "minisolver/core/model_traits.h"
#include "minisolver/core/solver_options.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>

namespace minisolver::detail {

inline double barrier_floor(const SolverConfig& config)
{
    return std::max(config.min_barrier_slack, std::numeric_limits<double>::epsilon());
}

inline double initial_slack_floor(const SolverConfig& config)
{
    return std::max(config.warm_start_slack_init, barrier_floor(config));
}

inline double l1_soft_dual_floor(double weight, const SolverConfig& config)
{
    return std::min(2.0 * barrier_floor(config), 0.5 * weight);
}

inline double l2_soft_weight_floor(const SolverConfig& config)
{
    return barrier_floor(config);
}

inline double positive_l1_soft_dual_gap(double soft_dual, double weight, const SolverConfig& config)
{
    return std::max(soft_dual, l1_soft_dual_floor(weight, config));
}

inline double coefficient_degeneracy_floor()
{
    return std::sqrt(std::numeric_limits<double>::epsilon());
}

template <typename, typename = void> struct has_constraint_has_l1 : std::false_type { };
template <typename Model>
struct has_constraint_has_l1<Model, std::void_t<decltype(Model::constraint_has_l1)>>
    : std::true_type { };

template <typename, typename = void> struct has_constraint_has_l2 : std::false_type { };
template <typename Model>
struct has_constraint_has_l2<Model, std::void_t<decltype(Model::constraint_has_l2)>>
    : std::true_type { };

template <typename, typename = void> struct has_any_l1_constraints : std::false_type { };
template <typename Model>
struct has_any_l1_constraints<Model, std::void_t<decltype(Model::any_l1_constraints)>>
    : std::true_type { };

template <typename, typename = void> struct has_any_l2_constraints : std::false_type { };
template <typename Model>
struct has_any_l2_constraints<Model, std::void_t<decltype(Model::any_l2_constraints)>>
    : std::true_type { };

template <typename Model, typename ProbStage, typename = void>
struct has_update_soft_constraint_weights : std::false_type { };
template <typename Model, typename ProbStage>
struct has_update_soft_constraint_weights<Model, ProbStage,
    std::void_t<decltype(Model::template update_soft_constraint_weights<double>(
        std::declval<ProbStage&>()))>> : std::true_type { };

template <typename Model> constexpr bool model_may_have_l1_constraints()
{
    static_assert(has_any_l1_constraints<Model>::value || !has_constraint_has_l1<Model>::value,
        "models with constraint_has_l1 must also define any_l1_constraints");
    if constexpr (has_any_l1_constraints<Model>::value) {
        return Model::any_l1_constraints;
    } else {
        return false;
    }
}

template <typename Model> constexpr bool model_may_have_l2_constraints()
{
    static_assert(has_any_l2_constraints<Model>::value || !has_constraint_has_l2<Model>::value,
        "models with constraint_has_l2 must also define any_l2_constraints");
    if constexpr (has_any_l2_constraints<Model>::value) {
        return Model::any_l2_constraints;
    } else {
        return false;
    }
}

template <typename Model> bool constraint_has_l1(int row)
{
    if constexpr (!model_may_have_l1_constraints<Model>()) {
        (void)row;
        return false;
    }
    if constexpr (has_constraint_has_l1<Model>::value) {
        return row >= 0 && static_cast<std::size_t>(row) < Model::constraint_has_l1.size()
            && Model::constraint_has_l1[static_cast<std::size_t>(row)];
    }
    return false;
}

template <typename Model> bool constraint_has_l2(int row)
{
    if constexpr (!model_may_have_l2_constraints<Model>()) {
        (void)row;
        return false;
    }
    if constexpr (has_constraint_has_l2<Model>::value) {
        return row >= 0 && static_cast<std::size_t>(row) < Model::constraint_has_l2.size()
            && Model::constraint_has_l2[static_cast<std::size_t>(row)];
    }
    return false;
}

template <typename Model> bool hard_constraint_row(int row)
{
    return !constraint_has_l1<Model>(row) && !constraint_has_l2<Model>(row);
}

template <typename Model, typename ProbStage> void update_soft_constraint_weights(ProbStage& prob)
{
    if constexpr (model_may_have_l1_constraints<Model>()
        || model_may_have_l2_constraints<Model>()) {
        if constexpr (has_update_soft_constraint_weights<Model, ProbStage>::value) {
            Model::template update_soft_constraint_weights<double>(prob);
        }
    } else {
        (void)prob;
    }
}

template <typename Model, typename ProbStage>
void apply_soft_constraint_weight_scaling(
    ProbStage& prob, double objective_scale, const SolverConfig& config)
{
    if constexpr (model_may_have_l1_constraints<Model>()
        || model_may_have_l2_constraints<Model>()) {
        const double active_obj_scale = objective_scaling_active(config) ? objective_scale : 1.0;
        for (int row = 0; row < ProbStage::NC; ++row) {
            const double row_scale
                = constraint_row_scaling_active(config) ? prob.constraint_row_scale(row) : 1.0;
            if constexpr (model_may_have_l1_constraints<Model>()) {
                if (constraint_has_l1<Model>(row)) {
                    prob.l1_weight(row) *= active_obj_scale / row_scale;
                }
            }
            if constexpr (model_may_have_l2_constraints<Model>()) {
                if (constraint_has_l2<Model>(row)) {
                    prob.l2_weight(row) *= active_obj_scale / (row_scale * row_scale);
                }
            }
        }
    } else {
        (void)prob;
        (void)objective_scale;
        (void)config;
    }
}

template <typename Model, typename ProbStage>
void refresh_soft_constraint_weights(
    ProbStage& prob, double objective_scale, const SolverConfig& config)
{
    update_soft_constraint_weights<Model>(prob);
    apply_soft_constraint_weight_scaling<Model>(prob, objective_scale, config);
}

template <typename Model, typename ProbStage>
bool active_l1_soft_constraint(const ProbStage& prob, int row, const SolverConfig& config)
{
    if constexpr (!model_may_have_l1_constraints<Model>()) {
        (void)prob;
        (void)row;
        (void)config;
        return false;
    }
    return constraint_has_l1<Model>(row) && prob.l1_weight(row) > 2.0 * barrier_floor(config);
}

template <typename Model, typename ProbStage>
bool active_l2_soft_constraint(const ProbStage& prob, int row)
{
    if constexpr (!model_may_have_l2_constraints<Model>()) {
        (void)prob;
        (void)row;
        return false;
    }
    return constraint_has_l2<Model>(row) && prob.l2_weight(row) > 0.0;
}

template <typename Model, typename ProbStage>
double effective_l2_soft_weight(const ProbStage& prob, int row, const SolverConfig& config)
{
    const double raw_weight
        = active_l2_soft_constraint<Model>(prob, row) ? prob.l2_weight(row) : 0.0;
    return std::max(raw_weight, l2_soft_weight_floor(config));
}

template <typename Model, typename ProbStage>
bool active_mixed_l1_l2_soft_constraint(const ProbStage& prob, int row, const SolverConfig& config)
{
    return active_l1_soft_constraint<Model>(prob, row, config)
        && active_l2_soft_constraint<Model>(prob, row);
}

template <typename Model, typename ProbStage>
double l1_soft_dual_gap_from_values(const ProbStage& prob, int row, double lam, double soft_s)
{
    double soft_dual = prob.l1_weight(row) - lam;
    if (active_l2_soft_constraint<Model>(prob, row)) {
        soft_dual += prob.l2_weight(row) * soft_s;
    }
    return soft_dual;
}

template <typename Model, typename IterStage, typename ProbStage>
double l1_soft_dual_gap(const IterStage& iter, const ProbStage& prob, int row)
{
    return l1_soft_dual_gap_from_values<Model>(prob, row, iter.lam(row), iter.soft_s(row));
}

template <typename Model, typename ProbStage>
double l1_soft_dual_direction_from_values(
    const ProbStage& prob, int row, double dlam, double dsoft_s)
{
    double direction = -dlam;
    if (active_l2_soft_constraint<Model>(prob, row)) {
        direction += prob.l2_weight(row) * dsoft_s;
    }
    return direction;
}

template <typename Model, typename DirStage, typename ProbStage>
double l1_soft_dual_direction(const DirStage& dir, const ProbStage& prob, int row)
{
    return l1_soft_dual_direction_from_values<Model>(prob, row, dir.dlam(row), dir.dsoft_s(row));
}

template <typename Model, typename ProbStage>
double l1_soft_stationarity_denominator(
    const ProbStage& prob, int row, double soft_s, double soft_dual)
{
    double denominator = soft_dual;
    if (active_l2_soft_constraint<Model>(prob, row)) {
        denominator += prob.l2_weight(row) * soft_s;
    }
    return denominator;
}

template <typename Model, typename IterStage, typename ProbStage>
double l1_soft_penalty_value(const IterStage& iter, const ProbStage& prob, int row)
{
    const double soft_s = iter.soft_s(row);
    double value = prob.l1_weight(row) * soft_s;
    if (active_l2_soft_constraint<Model>(prob, row)) {
        value += 0.5 * prob.l2_weight(row) * soft_s * soft_s;
    }
    return value;
}

template <typename Model, typename IterStage, typename DirStage, typename ProbStage>
double l1_soft_penalty_direction(
    const IterStage& iter, const DirStage& dir, const ProbStage& prob, int row)
{
    double slope = prob.l1_weight(row);
    if (active_l2_soft_constraint<Model>(prob, row)) {
        slope += prob.l2_weight(row) * iter.soft_s(row);
    }
    return slope * dir.dsoft_s(row);
}

template <typename Model, typename ProbStage>
double l1_soft_slack_from_dual(
    const ProbStage& prob, int row, double lam, double mu, const SolverConfig& config)
{
    const double w1 = prob.l1_weight(row);
    const double w2 = active_l2_soft_constraint<Model>(prob, row) ? prob.l2_weight(row) : 0.0;
    if (w2 > 0.0) {
        const double b = w1 - lam;
        const double disc = std::max(0.0, b * b + 4.0 * w2 * mu);
        const double soft_s = (-b + std::sqrt(disc)) / (2.0 * w2);
        return std::max(config.min_barrier_slack, soft_s);
    }
    const double soft_dual = positive_l1_soft_dual_gap(w1 - lam, w1, config);
    return std::max(config.min_barrier_slack, mu / soft_dual);
}

} // namespace minisolver::detail
