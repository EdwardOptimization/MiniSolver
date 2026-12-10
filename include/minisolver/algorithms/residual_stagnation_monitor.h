#pragma once

#include "minisolver/core/types.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace minisolver::detail {

struct ResidualStagnationConfigView {
    bool enabled = false;
    bool fixed_iteration_profile = false;
    bool callback_installed = false;
    int min_iters = 0;
    int window = 1;
    double rel_tol = 0.0;
    double abs_tol = 0.0;
    double tol_con = 1.0;
    double tol_dual = 1.0;
    double tol_mu = 1.0;
    double feasible_tol_scale = 1.0;
    bool guarded_line_search = true;
};

struct ResidualStagnationSample {
    double max_primal_inf = 0.0;
    double max_dual_inf = 0.0;
    double max_complementarity_gap = 0.0;
    double current_mu = 0.0;
    int current_iter = 0;
    // Outer penalized NLP objective (unscaled stage cost + active L1/L2 soft violation penalties).
    double objective_cost = 0.0;
    double last_accepted_alpha = 0.0;
    bool has_objective_sample = false;
};

struct ResidualStagnationResult {
    SolverStatus status = SolverStatus::UNSOLVED;
    TerminationReason reason = TerminationReason::NONE;
};

// Solve-local progress state. Snapshot I/O persists config/case/status data,
// not the in-flight residual-stagnation window.
class ResidualStagnationMonitor {
public:
    static constexpr double kMeaningfulMuDecreaseRatio = 0.99;
    static constexpr double kMinAcceptedStepAlpha = 1.0e-8;
    static constexpr double kMaxObjectiveProgressPrimalExpansion = 10.0;

    void reset()
    {
        best_norm_ = 0.0;
        progress_mu_ = 0.0;
        best_cost_ = 0.0;
        infeasible_raw_primal_cap_ = 0.0;
        has_best_norm_ = false;
        has_progress_mu_ = false;
        has_best_cost_ = false;
        has_infeasible_primal_cap_ = false;
        stagnation_count_ = 0;
        feasible_mode_ = false;
    }

    ResidualStagnationResult update(
        const ResidualStagnationSample& sample, const ResidualStagnationConfigView& config)
    {
        ResidualStagnationResult result;
        if (!config.enabled || config.fixed_iteration_profile || config.callback_installed) {
            return result;
        }

        const double feasible_bound = config.tol_con * config.feasible_tol_scale;
        const bool feasible_mode = sample.max_primal_inf <= feasible_bound;
        const double primal_norm = sample.max_primal_inf / std::max(config.tol_con, 1.0e-300);
        const double dual_norm = sample.max_dual_inf / std::max(config.tol_dual, 1.0e-300);
        const double complementarity_norm
            = sample.max_complementarity_gap / std::max(config.tol_mu, 1.0e-300);

        if (!std::isfinite(primal_norm) || !std::isfinite(dual_norm)
            || !std::isfinite(complementarity_norm)
            || (sample.has_objective_sample && !std::isfinite(sample.objective_cost))) {
            result.status = SolverStatus::NUMERICAL_ERROR;
            result.reason = TerminationReason::NUMERICAL_ERROR;
            return result;
        }
        const double kkt_norm = std::max(primal_norm, std::max(dual_norm, complementarity_norm));

        if (feasible_mode && has_progress_mu_
            && sample.current_mu <= kMeaningfulMuDecreaseRatio * progress_mu_) {
            reset();
            progress_mu_ = sample.current_mu;
            has_progress_mu_ = true;
        } else if (!has_progress_mu_ || sample.current_mu > progress_mu_) {
            progress_mu_ = sample.current_mu;
            has_progress_mu_ = true;
        }

        if (has_best_norm_ && feasible_mode != feasible_mode_) {
            reset();
            progress_mu_ = sample.current_mu;
            has_progress_mu_ = true;
        }
        feasible_mode_ = feasible_mode;

        // Before loose primal feasibility, track primal feasibility descent alongside
        // guarded-line-search accepted penalized-objective descent within a bounded primal
        // envelope (so Filter/Merit trajectory-rotation and soft-avoidance steps are not falsely
        // aborted, while unguarded LineSearchType::NONE steps still require primal progress).
        // After loose primal feasibility, monitor normalized KKT cleanup progress.
        const double progress_norm = feasible_mode ? kkt_norm : primal_norm;

        const bool monitor_uninitialized = !has_best_norm_;
        const double reference_norm = monitor_uninitialized ? progress_norm : best_norm_;
        const double required_progress
            = std::max(config.abs_tol, config.rel_tol * std::max(1.0, reference_norm));
        const bool residual_improved
            = monitor_uninitialized || progress_norm + required_progress < best_norm_;

        bool objective_improved = false;
        if (!feasible_mode && config.guarded_line_search) {
            if (!has_infeasible_primal_cap_) {
                infeasible_raw_primal_cap_
                    = kMaxObjectiveProgressPrimalExpansion * std::max(1.0, sample.max_primal_inf);
                has_infeasible_primal_cap_ = true;
            }
            if (sample.has_objective_sample) {
                if (!has_best_cost_) {
                    best_cost_ = sample.objective_cost;
                    has_best_cost_ = true;
                } else {
                    const double reference_cost = std::max(1.0, std::abs(best_cost_));
                    const double required_cost_progress
                        = std::max(config.abs_tol, config.rel_tol * reference_cost);
                    const bool step_accepted = sample.last_accepted_alpha > kMinAcceptedStepAlpha;
                    const bool primal_within_envelope
                        = sample.max_primal_inf <= infeasible_raw_primal_cap_;
                    if (step_accepted && primal_within_envelope
                        && sample.objective_cost + required_cost_progress < best_cost_) {
                        best_cost_ = sample.objective_cost;
                        objective_improved = true;
                    }
                }
            }
        }

        if (residual_improved || objective_improved) {
            // Lexicographic potential (best_cost_, best_norm_): re-anchor best_norm_ whenever
            // best_cost_ reaches a new all-time low so subsequent theta-type defect-closing steps
            // from an f-type curvature bulge are recognized as primal progress; once best_cost_
            // stops decreasing, best_norm_ decreases strictly monotonically.
            best_norm_ = progress_norm;
            has_best_norm_ = true;
            stagnation_count_ = 0;
            return result;
        }

        if (sample.current_iter >= config.min_iters) {
            ++stagnation_count_;
        }

        if (stagnation_count_ < config.window) {
            return result;
        }

        result.status = SolverStatus::INSUFFICIENT_PROGRESS;
        result.reason = TerminationReason::RESIDUAL_STAGNATION;
        return result;
    }

    double best_norm() const
    {
        return has_best_norm_ ? best_norm_ : std::numeric_limits<double>::infinity();
    }
    int stagnation_count() const { return stagnation_count_; }
    bool feasible_mode() const { return feasible_mode_; }

private:
    double best_norm_ = 0.0;
    double progress_mu_ = 0.0;
    double best_cost_ = 0.0;
    double infeasible_raw_primal_cap_ = 0.0;
    bool has_best_norm_ = false;
    bool has_progress_mu_ = false;
    bool has_best_cost_ = false;
    bool has_infeasible_primal_cap_ = false;
    int stagnation_count_ = 0;
    bool feasible_mode_ = false;
};

} // namespace minisolver::detail
