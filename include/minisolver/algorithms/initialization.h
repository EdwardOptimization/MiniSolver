#pragma once

#include "minisolver/core/constraint_semantics.h"
#include "minisolver/core/solver_options.h"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace minisolver::detail {

struct InitializationKernel {
    static bool should_initialize_primal_dual(
        const SolverConfig& config, bool has_valid_primal_dual_guess)
    {
        if (config.initialization != InitializationMode::REUSE_PRIMAL_DUAL) {
            return true;
        }
        return !has_valid_primal_dual_guess;
    }

    template <typename Model, typename IterStage, typename ProbStage>
    static void initialize_mixed_l1_l2_constraint_primal_dual(
        IterStage& iter, const ProbStage& prob, int i, double mu, const SolverConfig& config)
    {
        const double g = iter.g_val(i);
        const double w1 = prob.l1_weight(i);
        const double w2 = prob.l2_weight(i);
        const double floor = barrier_floor(config);

        auto centrality_residual = [g, w1, w2, mu](double soft_s) {
            return w1 + w2 * soft_s - mu / (soft_s - g) - mu / soft_s;
        };
        auto centrality_derivative = [g, w2, mu](double soft_s) {
            const double hard_s = soft_s - g;
            return w2 + mu / (hard_s * hard_s) + mu / (soft_s * soft_s);
        };

        double lo = std::max(floor, (g >= 0.0) ? (g + floor) : floor);
        double hi = std::max(lo + 1.0, 2.0 * lo);
        for (int step = 0; step < 80 && centrality_residual(hi) <= 0.0; ++step) {
            hi = 2.0 * hi + 1.0;
        }

        double soft_s = 0.5 * (lo + hi);
        for (int step = 0; step < 80; ++step) {
            const double residual = centrality_residual(soft_s);
            if (residual > 0.0) {
                hi = soft_s;
            } else {
                lo = soft_s;
            }

            const double derivative = centrality_derivative(soft_s);
            const double newton = soft_s - residual / derivative;
            if (std::isfinite(newton) && newton > lo && newton < hi) {
                soft_s = newton;
            } else {
                soft_s = 0.5 * (lo + hi);
            }
        }

        iter.soft_s(i) = std::max(config.min_barrier_slack, soft_s);
        iter.s(i) = std::max(config.min_barrier_slack, iter.soft_s(i) - g);
        iter.lam(i) = mu / iter.s(i);
    }

    template <typename Model, typename IterStage, typename ProbStage>
    static void initialize_constraint_primal_dual(IterStage& iter, ProbStage& prob, int i,
        double mu, const SolverConfig& config = SolverConfig(), double objective_scale = 1.0)
    {
        refresh_soft_constraint_weights<Model>(prob, objective_scale, config);
        double g = iter.g_val(i);

        if (hard_constraint_row<Model>(i)) {
            double s_val = std::max(initial_slack_floor(config), std::abs(g));
            iter.s(i) = s_val;
            iter.lam(i) = mu / s_val;
        } else if (active_mixed_l1_l2_soft_constraint<Model>(prob, i, config)) {
            initialize_mixed_l1_l2_constraint_primal_dual<Model>(iter, prob, i, mu, config);
        } else if (active_l1_soft_constraint<Model>(prob, i, config)) {
            const double w = prob.l1_weight(i);
            double a = g;
            double b = -(g * w - 2 * mu);
            double c = -mu * w;

            double lam_val;
            if (std::abs(a) < coefficient_degeneracy_floor()) {
                lam_val = w / 2.0;
            } else {
                double delta = b * b - 4 * a * c;
                if (delta < 0) {
                    delta = 0;
                }
                lam_val = (-b + std::sqrt(delta)) / (2 * a);
            }

            const double soft_dual_floor = l1_soft_dual_floor(w, config);
            lam_val = std::max(soft_dual_floor, std::min(w - soft_dual_floor, lam_val));

            iter.lam(i) = lam_val;
            iter.s(i) = mu / lam_val;
            iter.soft_s(i) = mu / (w - lam_val);
        } else {
            const double w = effective_l2_soft_weight<Model>(prob, i, config);
            double b = -g * w;
            double c = -mu * w;
            double delta = b * b - 4 * c;
            double lam_val = (-b + std::sqrt(delta)) / 2.0;

            iter.lam(i) = std::max(barrier_floor(config), lam_val);
            iter.s(i) = mu / iter.lam(i);
        }
    }
};

struct WarmStartKernel {
    template <typename Model, typename IterArray, typename ProbArray>
    static double average_complementarity_gap(const IterArray& traj, const ProbArray& prob_stages,
        int N, const SolverConfig& config, double fallback_mu)
    {
        double total_gap = 0.0;
        int total_pairs = 0;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = traj[k];
            const auto& prob = prob_stages[k];
            for (int i = 0; i < Model::NC; ++i) {
                const double s = iter.s(i);
                const double lam = iter.lam(i);
                if (std::isfinite(s) && std::isfinite(lam) && s > 0.0 && lam > 0.0) {
                    total_gap += s * lam;
                    ++total_pairs;
                }

                if (active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    const double soft_s = iter.soft_s(i);
                    const double soft_dual
                        = l1_soft_dual_gap_from_values<Model>(prob, i, lam, soft_s);
                    if (std::isfinite(soft_s) && std::isfinite(soft_dual) && soft_s > 0.0
                        && soft_dual > l1_soft_dual_floor(w, config)) {
                        total_gap += soft_s * soft_dual;
                        ++total_pairs;
                    }
                }
            }
        }

        if (total_pairs == 0) {
            return fallback_mu;
        }
        return total_gap / static_cast<double>(total_pairs);
    }

    static double clamp_mu(const SolverConfig& config, double mu, double objective_scale)
    {
        const double mu_init = objective_scale * config.mu_init;
        const double mu_final = objective_scale * config.mu_final;
        if (!std::isfinite(mu) || mu <= 0.0) {
            return mu_init;
        }
        const double lo = std::min(mu_init, mu_final);
        const double hi = std::max(mu_init, mu_final);
        return std::max(lo, std::min(hi, mu));
    }

    static double clamp_reg(const SolverConfig& config, double reg)
    {
        if (!std::isfinite(reg) || reg <= 0.0) {
            return config.reg_init;
        }
        const double lo = std::min(config.reg_min, config.reg_max);
        const double hi = std::max(config.reg_min, config.reg_max);
        return std::max(lo, std::min(hi, reg));
    }

    template <typename Model, typename IterArray, typename ProbArray>
    static double select_barrier_mu(const SolverConfig& config, const IterArray& traj,
        const ProbArray& prob_stages, int N, double previous_mu, bool can_reuse_primal_dual,
        double objective_scale)
    {
        const double mu_init = objective_scale * config.mu_init;
        if (!can_reuse_primal_dual) {
            return clamp_mu(config, mu_init, objective_scale);
        }

        switch (config.warm_start_barrier) {
        case WarmStartBarrierMode::REUSE_PREVIOUS_MU:
            return clamp_mu(config, previous_mu, objective_scale);
        case WarmStartBarrierMode::FROM_COMPLEMENTARITY_GAP:
            return clamp_mu(config,
                average_complementarity_gap<Model>(traj, prob_stages, N, config, mu_init),
                objective_scale);
        case WarmStartBarrierMode::RESET_TO_MU_INIT:
        default:
            return clamp_mu(config, mu_init, objective_scale);
        }
    }

    static double select_regularization(const SolverConfig& config, double previous_reg)
    {
        switch (config.warm_start_regularization) {
        case WarmStartRegularizationMode::REUSE_PREVIOUS_REG:
            return clamp_reg(config, previous_reg);
        case WarmStartRegularizationMode::DECAY_PREVIOUS_REG:
            if (!std::isfinite(previous_reg) || previous_reg <= 0.0) {
                return clamp_reg(config, config.reg_init);
            }
            if (config.reg_scale_down <= 1.0 || !std::isfinite(config.reg_scale_down)) {
                return clamp_reg(config, previous_reg);
            }
            return clamp_reg(config, previous_reg / config.reg_scale_down);
        case WarmStartRegularizationMode::RESET_TO_REG_INIT:
        default:
            return clamp_reg(config, config.reg_init);
        }
    }
};

} // namespace minisolver::detail
