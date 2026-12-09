#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <utility>

#include "minisolver/algorithms/linear_solver.h"
#include "minisolver/algorithms/model_evaluation.h"
#include "minisolver/core/logger.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/trajectory.h"
#include "minisolver/core/types.h"
#include "minisolver/solver/line_search_utils.h"

namespace minisolver {

template <typename Model, int MAX_N> class LineSearchStrategy {
public:
    static const int NX = Model::NX;
    static const int NU = Model::NU;
    static const int NC = Model::NC;
    static const int NP = Model::NP;

    using IterStage = StageIterate<double, NX, NU, NC>;
    using ProbStage = StageProblemData<double, NC, NP>;
    using LinStage = StageLinearization<double, NX, NU, NC>;
    using DirStage = StageDirection<double, NX, NU, NC>;

    using TrajectoryType = Trajectory<IterStage, MAX_N>;
    using TrajArray = typename TrajectoryType::TrajArray;
    using ProblemDataType = ProblemData<double, NC, NP, MAX_N>;
    using ProbArray = typename ProblemDataType::StageArray;
    using LinArray = std::array<LinStage, MAX_N + 1>;
    using DirArray = std::array<DirStage, MAX_N + 1>;
    using LinearSolverType = LinearSolver<NX, NU, NC, NP, MAX_N>;

    virtual ~LineSearchStrategy() = default;

    virtual LineSearchResult search(TrajectoryType& trajectory, ProblemDataType& problem,
        const LinArray& active_lin, const DirArray& dir, LinearSolverType& linear_solver,
        DirArray& dir_soc, double mu, double reg, const SolverConfig& config)
        = 0;

    virtual void reset() { }

    virtual void on_barrier_update() { }

protected:
    static void evaluate_trial_stage_(IterStage& trial_stage, const ProbStage& prob_stage,
        double objective_scale, double current_dt, bool is_terminal, const SolverConfig& config)
    {
        LinStage scratch_lin;
        detail::evaluate_model_stage_raw<Model>(
            trial_stage, prob_stage, config, current_dt, scratch_lin, is_terminal);
        detail::apply_stage_value_scaling(trial_stage, prob_stage, objective_scale, config);
    }

    static void build_trial_trajectory_(TrajArray& trial, const TrajArray& active,
        const DirArray& dir, const ProblemDataType& problem, int N, double alpha,
        const SolverConfig& config)
    {
        if (!config.enable_line_search_rollout) {
            for (int k = 0; k <= N; ++k) {
                trial[k].x = active[k].x + alpha * dir[k].dx;
                if (k < N) {
                    trial[k].u = active[k].u + alpha * dir[k].du;
                } else {
                    trial[k].u.setZero();
                }
                trial[k].s = active[k].s + alpha * dir[k].ds;
                trial[k].lam = active[k].lam + alpha * dir[k].dlam;
                trial[k].soft_s = active[k].soft_s + alpha * dir[k].dsoft_s;

                const double current_dt = (k < N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
                evaluate_trial_stage_(
                    trial[k], problem[k], problem.objective_scale, current_dt, k == N, config);
            }
        } else {
            trial[0].x = active[0].x;
            for (int k = 0; k <= N; ++k) {
                if (k < N) {
                    trial[k].u = active[k].u + alpha * dir[k].du;
                } else {
                    trial[k].u.setZero();
                }
                trial[k].s = active[k].s + alpha * dir[k].ds;
                trial[k].lam = active[k].lam + alpha * dir[k].dlam;
                trial[k].soft_s = active[k].soft_s + alpha * dir[k].dsoft_s;

                const double current_dt = (k < N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
                evaluate_trial_stage_(
                    trial[k], problem[k], problem.objective_scale, current_dt, k == N, config);
                if (k < N) {
                    trial[k + 1].x = trial[k].f_resid;
                }
            }
        }
    }
};

// --- No Line Search (Full Step / Fraction-to-Boundary Only) ---
template <typename Model, int MAX_N> class NoLineSearch : public LineSearchStrategy<Model, MAX_N> {
    using Base = LineSearchStrategy<Model, MAX_N>;
    using typename Base::DirArray;
    using typename Base::LinArray;
    using typename Base::LinearSolverType;
    using typename Base::ProblemDataType;
    using typename Base::TrajArray;
    using typename Base::TrajectoryType;

public:
    LineSearchResult search(TrajectoryType& trajectory, ProblemDataType& problem,
        const LinArray& /*active_lin*/, const DirArray& dir, LinearSolverType& /*linear_solver*/,
        DirArray& /*dir_soc*/, double /*mu*/, double /*reg*/, const SolverConfig& config) override
    {
        const int N = trajectory.N;
        const auto& active = trajectory.active();

        const double alpha = fraction_to_boundary_rule<Model>(
            active, problem.stages, dir, N, config.line_search_tau, config);
        if (alpha <= 1e-8) {
            return LineSearchResult(0.0);
        }

        auto& trial = trajectory.trial();
        Base::build_trial_trajectory_(trial, active, dir, problem, N, alpha, config);
        trajectory.swap();
        return LineSearchResult(alpha);
    }
};

// --- Merit Function Strategy ---
template <typename Model, int MAX_N>
class MeritLineSearch : public LineSearchStrategy<Model, MAX_N> {
    using Base = LineSearchStrategy<Model, MAX_N>;
    using typename Base::DirArray;
    using typename Base::DirStage;
    using typename Base::LinArray;
    using typename Base::LinearSolverType;
    using typename Base::LinStage;
    using typename Base::ProbArray;
    using typename Base::ProblemDataType;
    using typename Base::TrajArray;
    using typename Base::TrajectoryType;

    double merit_nu = 1000.0;

    static double abs_directional_derivative(double value, double direction)
    {
        if (value > 0.0) {
            return direction;
        }
        if (value < 0.0) {
            return -direction;
        }
        return 0.0;
    }

    double constraint_direction(const LinStage& lin, const DirStage& dir, int i) const
    {
        double direction = dir.ds(i);
        for (int j = 0; j < Model::NX; ++j) {
            direction += lin.C(i, j) * dir.dx(j);
        }
        for (int j = 0; j < Model::NU; ++j) {
            direction += lin.D(i, j) * dir.du(j);
        }
        return direction;
    }

    double compute_merit_directional_derivative(const TrajArray& t, const ProbArray& prob_stages,
        const LinArray& lin, const DirArray& dir, int N, double mu,
        const SolverConfig& config) const
    {
        double dphi = 0.0;
        constexpr int NC = Model::NC;
        constexpr int NX = Model::NX;
        constexpr int NU = Model::NU;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = prob_stages[k];
            const auto& l = lin[k];
            const auto& step = dir[k];

            for (int j = 0; j < NX; ++j) {
                dphi += l.q(j) * step.dx(j);
            }
            if (k < N) {
                for (int j = 0; j < NU; ++j) {
                    dphi += l.r(j) * step.du(j);
                }
            }

            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) > config.min_barrier_slack) {
                    dphi -= mu * step.ds(i) / iter.s(i);
                }

                const double g_dir = constraint_direction(l, step, i);
                const double g_true = detail::true_constraint_value<Model>(iter, i);

                if (detail::hard_constraint_row<Model>(i)) {
                    const double residual = g_true + iter.s(i);
                    dphi += merit_nu * abs_directional_derivative(residual, g_dir);
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    if (iter.soft_s(i) > config.min_barrier_slack) {
                        dphi -= mu * step.dsoft_s(i) / iter.soft_s(i);
                    }
                    const double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    if (soft_dual > detail::l1_soft_dual_floor(w, config)) {
                        dphi -= mu * detail::l1_soft_dual_direction<Model>(step, prob, i)
                            / soft_dual;
                    }
                    dphi += detail::l1_soft_penalty_direction<Model>(iter, step, prob, i);

                    const double residual = g_true + iter.s(i) - iter.soft_s(i);
                    const double residual_dir = g_dir - step.dsoft_s(i);
                    dphi += merit_nu * abs_directional_derivative(residual, residual_dir);
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    const double penalty_residual = g_true + iter.s(i);
                    dphi += w * penalty_residual * g_dir;

                    const double residual = g_true + iter.s(i) - iter.lam(i) / w;
                    const double residual_dir = g_dir - step.dlam(i) / w;
                    dphi += merit_nu * abs_directional_derivative(residual, residual_dir);
                }
            }

            if (k < N) {
                for (int row = 0; row < NX; ++row) {
                    double defect = t[k + 1].x(row) - iter.f_resid(row);
                    double defect_dir = dir[k + 1].dx(row);
                    for (int col = 0; col < NX; ++col) {
                        defect_dir -= l.A(row, col) * step.dx(col);
                    }
                    for (int col = 0; col < NU; ++col) {
                        defect_dir -= l.B(row, col) * step.du(col);
                    }
                    dphi += merit_nu * abs_directional_derivative(defect, defect_dir);
                }
            }
        }

        return dphi;
    }

    double compute_merit(const TrajArray& t, const ProbArray& prob_stages, int N, double mu,
        const SolverConfig& config)
    {
        double total_merit = 0.0;
        constexpr int NC = Model::NC;
        constexpr int NX = Model::NX;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = prob_stages[k];
            total_merit += iter.cost;

            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) > config.min_barrier_slack) {
                    total_merit -= mu * std::log(iter.s(i));
                } else {
                    total_merit += config.barrier_inf_cost;
                }

                if (detail::hard_constraint_row<Model>(i)) {
                    continue;
                }

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    if (iter.soft_s(i) > config.min_barrier_slack) {
                        total_merit -= mu * std::log(iter.soft_s(i));
                    } else {
                        total_merit += config.barrier_inf_cost;
                    }

                    const double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    if (soft_dual > detail::l1_soft_dual_floor(w, config)) {
                        total_merit -= mu * std::log(soft_dual);
                    } else {
                        total_merit += config.barrier_inf_cost;
                    }

                    total_merit += detail::l1_soft_penalty_value<Model>(iter, prob, i);
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    double viol = detail::true_constraint_value<Model>(iter, i) + iter.s(i);
                    total_merit += 0.5 * w * viol * viol;
                }
            }

            for (int i = 0; i < NC; ++i) {
                if (detail::hard_constraint_row<Model>(i)) {
                    total_merit += merit_nu
                        * std::abs(detail::true_constraint_value<Model>(iter, i) + iter.s(i));
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    total_merit += merit_nu
                        * std::abs(detail::true_constraint_value<Model>(iter, i) + iter.s(i)
                            - iter.soft_s(i));
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    total_merit += merit_nu
                        * std::abs(detail::true_constraint_value<Model>(iter, i) + iter.s(i)
                            - iter.lam(i) / w);
                }
            }

            if (k < N) {
                MSVec<double, NX> defect = t[k + 1].x - iter.f_resid;
                for (int j = 0; j < NX; ++j) {
                    total_merit += merit_nu * std::abs(defect(j));
                }
            }
        }
        return total_merit;
    }

public:
    void reset() override { merit_nu = 1000.0; }

    void on_barrier_update() override { merit_nu = 1000.0; }

    double get_merit_nu() const { return merit_nu; }

    LineSearchResult search(TrajectoryType& trajectory, ProblemDataType& problem,
        const LinArray& active_lin, const DirArray& dir, LinearSolverType& /*linear_solver*/,
        DirArray& /*dir_soc*/, double mu, double /*reg*/, const SolverConfig& config) override
    {
        int N = trajectory.N;
        const auto& active = trajectory.active();

        double max_dual = 0.0;
        for (int k = 0; k <= N; ++k) {
            double local_max = MatOps::norm_inf(active[k].lam);
            if (local_max > max_dual) {
                max_dual = local_max;
            }
        }
        double required_nu = max_dual * 1.1 + 1.0;
        if (required_nu > merit_nu) {
            merit_nu = required_nu;
        }

        double phi_0 = compute_merit(active, problem.stages, N, mu, config);
        if (!std::isfinite(phi_0)) {
            LineSearchResult result(0.0);
            result.status = SolverStatus::NUMERICAL_ERROR;
            return result;
        }

        double alpha = fraction_to_boundary_rule<Model>(
            active, problem.stages, dir, N, config.line_search_tau, config);

        auto& trial = trajectory.trial();

        bool accepted = false;
        int ls_iter = 0;

        double dphi = 0.0;
        if (config.armijo_c1 > 0.0 && alpha > 0.0) {
            if (!config.enable_line_search_rollout) {
                dphi = compute_merit_directional_derivative(
                    active, problem.stages, active_lin, dir, N, mu, config);
            } else {
                const double eps_alpha = std::min(1.0e-6, std::max(1.0e-10, alpha * 1.0e-6));
                Base::build_trial_trajectory_(trial, active, dir, problem, N, eps_alpha, config);
                const double phi_eps = compute_merit(trial, problem.stages, N, mu, config);
                dphi = (phi_eps - phi_0) / eps_alpha;
            }
            if (!std::isfinite(dphi)) {
                LineSearchResult result(0.0);
                result.status = SolverStatus::NUMERICAL_ERROR;
                return result;
            }
        }

        while (ls_iter < config.line_search_max_iters) {
            Base::build_trial_trajectory_(trial, active, dir, problem, N, alpha, config);

            double phi_alpha = compute_merit(trial, problem.stages, N, mu, config);
            if (!std::isfinite(phi_alpha)) {
                LineSearchResult result(0.0);
                result.status = SolverStatus::NUMERICAL_ERROR;
                return result;
            }

            if (config.armijo_c1 > 0.0) {
                const double threshold = phi_0 + config.armijo_c1 * alpha * dphi;
                if (dphi < 0.0 && phi_alpha <= threshold) {
                    accepted = true;
                } else if (dphi >= 0.0 && phi_alpha < phi_0) {
                    accepted = true;
                }
            } else {
                if (phi_alpha < phi_0) {
                    accepted = true;
                }
            }

            if (accepted) {
                break;
            }
            alpha *= config.line_search_backtrack_factor;
            ls_iter++;
        }

        if (accepted) {
            trajectory.swap();
        } else {
            return LineSearchResult(0.0);
        }

        return LineSearchResult(alpha);
    }
};

// --- Filter Strategy ---
template <typename Model, int MAX_N>
class FilterLineSearch : public LineSearchStrategy<Model, MAX_N> {
    using Base = LineSearchStrategy<Model, MAX_N>;
    using typename Base::DirArray;
    using typename Base::LinArray;
    using typename Base::LinearSolverType;
    using typename Base::ProbArray;
    using typename Base::ProblemDataType;
    using typename Base::TrajArray;
    using typename Base::TrajectoryType;

    static constexpr size_t FILTER_CAPACITY = 1024;
    static constexpr double FILTER_THETA_MIN_FACTOR = 1.0e-4;
    static constexpr double FILTER_SWITCHING_DELTA = 1.0;
    static constexpr double FILTER_SWITCHING_S_THETA = 1.1;
    static constexpr double FILTER_SWITCHING_S_PHI = 2.3;

    enum class AcceptedStepType { HType, FType };

    struct FilterAcceptance {
        bool accepted = false;
        AcceptedStepType type = AcceptedStepType::HType;
    };

    struct SocCorrectionDecision {
        bool accepted = false;
        SolverStatus status = SolverStatus::UNSOLVED;
    };

    static bool finite_metrics(const std::pair<double, double>& metrics)
    {
        return std::isfinite(metrics.first) && std::isfinite(metrics.second);
    }

    static LineSearchResult numerical_error_result()
    {
        LineSearchResult result(0.0);
        result.status = SolverStatus::NUMERICAL_ERROR;
        return result;
    }

    std::array<std::pair<double, double>, FILTER_CAPACITY> filter {};
    size_t filter_size_ = 0;
    size_t filter_next_ = 0;
    bool filter_bounds_initialized_ = false;
    double theta_min_ = 0.0;
    double theta_max_ = 0.0;

    std::pair<double, double> compute_metrics(const TrajArray& t, const ProbArray& prob_stages,
        int N, double mu, const SolverConfig& config)
    {
        double theta = 0.0;
        double phi = 0.0;
        constexpr int NC = Model::NC;
        constexpr int NX = Model::NX;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = prob_stages[k];

            phi += iter.cost;
            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) > config.min_barrier_slack) {
                    phi -= mu * std::log(iter.s(i));
                } else {
                    phi += config.barrier_inf_cost;
                }

                if (detail::hard_constraint_row<Model>(i)) {
                    continue;
                }

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    if (iter.soft_s(i) > config.min_barrier_slack) {
                        phi -= mu * std::log(iter.soft_s(i));
                    } else {
                        phi += config.barrier_inf_cost;
                    }

                    const double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    if (soft_dual > detail::l1_soft_dual_floor(w, config)) {
                        phi -= mu * std::log(soft_dual);
                    } else {
                        phi += config.barrier_inf_cost;
                    }

                    phi += detail::l1_soft_penalty_value<Model>(iter, prob, i);
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    double viol = detail::true_constraint_value<Model>(iter, i) + iter.s(i);
                    phi += 0.5 * w * viol * viol;
                }
            }

            for (int i = 0; i < NC; ++i) {
                if (detail::hard_constraint_row<Model>(i)) {
                    theta += std::abs(detail::true_constraint_value<Model>(iter, i) + iter.s(i));
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    theta += std::abs(
                        detail::true_constraint_value<Model>(iter, i) + iter.s(i) - iter.soft_s(i));
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    theta += std::abs(detail::true_constraint_value<Model>(iter, i) + iter.s(i)
                        - iter.lam(i) / w);
                }
            }

            if (k < N) {
                MSVec<double, NX> defect = t[k + 1].x - iter.f_resid;
                for (int j = 0; j < NX; ++j) {
                    theta += std::abs(defect(j));
                }
            }
        }
        return { theta, phi };
    }

    double compute_phi_directional_derivative(const TrajArray& t, const ProbArray& prob_stages,
        const LinArray& lin, const DirArray& dir, int N, double mu,
        const SolverConfig& config) const
    {
        double dphi = 0.0;
        constexpr int NC = Model::NC;
        constexpr int NX = Model::NX;
        constexpr int NU = Model::NU;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = prob_stages[k];
            const auto& l = lin[k];
            const auto& step = dir[k];

            for (int j = 0; j < NX; ++j) {
                dphi += l.q(j) * step.dx(j);
            }
            if (k < N) {
                for (int j = 0; j < NU; ++j) {
                    dphi += l.r(j) * step.du(j);
                }
            }

            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) > config.min_barrier_slack) {
                    dphi -= mu * step.ds(i) / iter.s(i);
                }

                double g_dir = step.ds(i);
                for (int j = 0; j < NX; ++j) {
                    g_dir += l.C(i, j) * step.dx(j);
                }
                if (k < N) {
                    for (int j = 0; j < NU; ++j) {
                        g_dir += l.D(i, j) * step.du(j);
                    }
                }

                if (detail::hard_constraint_row<Model>(i)) {
                    continue;
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    if (iter.soft_s(i) > config.min_barrier_slack) {
                        dphi -= mu * step.dsoft_s(i) / iter.soft_s(i);
                    }
                    const double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    if (soft_dual > detail::l1_soft_dual_floor(w, config)) {
                        dphi -= mu * detail::l1_soft_dual_direction<Model>(step, prob, i)
                            / soft_dual;
                    }
                    dphi += detail::l1_soft_penalty_direction<Model>(iter, step, prob, i);
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    const double residual
                        = detail::true_constraint_value<Model>(iter, i) + iter.s(i);
                    dphi += w * residual * g_dir;
                }
            }
        }
        return dphi;
    }

    void initialize_filter_bounds(double theta_0, const SolverConfig& config)
    {
        if (filter_bounds_initialized_) {
            return;
        }
        const double reference_theta = std::max(1.0, theta_0);
        theta_min_ = FILTER_THETA_MIN_FACTOR * reference_theta;
        theta_max_ = config.filter_theta_max_factor * reference_theta;
        filter_bounds_initialized_ = true;
    }

    bool is_f_type(double theta_0, double alpha, double dphi) const
    {
        if (theta_0 > theta_min_ || !(dphi < 0.0) || alpha <= 0.0) {
            return false;
        }

        const double lhs = alpha * std::pow(-dphi, FILTER_SWITCHING_S_PHI);
        const double rhs
            = FILTER_SWITCHING_DELTA * std::pow(std::max(0.0, theta_0), FILTER_SWITCHING_S_THETA);
        return std::isfinite(lhs) && std::isfinite(rhs) && lhs > rhs;
    }

    bool is_h_type_acceptable(
        double theta, double phi, double theta_0, double phi_0, const SolverConfig& config)
    {
        if (theta > theta_max_) {
            return false;
        }

        bool sufficient_decrease = (theta <= (1.0 - config.filter_gamma_theta) * theta_0)
            || (phi <= phi_0 - config.filter_gamma_phi * theta_0);

        if (!sufficient_decrease) {
            return false;
        }

        for (size_t idx = 0; idx < filter_size_; ++idx) {
            const auto& entry = filter[idx];
            double theta_j = entry.first;
            double phi_j = entry.second;
            bool sufficient_wrt_filter = (theta <= (1.0 - config.filter_gamma_theta) * theta_j)
                || (phi <= phi_j - config.filter_gamma_phi * theta_j);
            if (!sufficient_wrt_filter) {
                return false;
            }
        }
        return true;
    }

    FilterAcceptance check_acceptance(double theta, double phi, double theta_0, double phi_0,
        double alpha, double dphi, const SolverConfig& config)
    {
        FilterAcceptance result;
        if (theta > theta_max_) {
            return result;
        }

        if (is_f_type(theta_0, alpha, dphi)) {
            result.type = AcceptedStepType::FType;
            result.accepted = (phi <= phi_0 + config.eta_suff_descent * alpha * dphi);
            return result;
        }

        result.type = AcceptedStepType::HType;
        result.accepted = is_h_type_acceptable(theta, phi, theta_0, phi_0, config);
        return result;
    }

    SocCorrectionDecision try_soc_correction(const TrajArray& active, TrajArray& trial,
        ProblemDataType& problem, const LinArray& active_lin, LinearSolverType& linear_solver,
        DirArray& dir_soc, int N, double mu, double reg, double theta_0, double phi_0,
        const SolverConfig& config)
    {
        SocCorrectionDecision decision;
        if (config.enable_line_search_rollout) {
            return decision;
        }

        if (config.print_level >= PrintLevel::DEBUG) {
            MLOG_DEBUG("Step rejected. Attempting SOC.");
        }

        for (int k = 0; k <= N; ++k) {
            detail::evaluate_soc_constraints<Model>(
                active[k], problem[k], trial[k], problem.objective_scale, config, k == N);
        }

        const LinearSolveResult soc_result = linear_solver.solve_soc(trial, problem.stages,
            active_lin, trial, dir_soc, N, mu, reg, config.inertia_strategy, config);
        if (!soc_result.ok) {
            return decision;
        }

        const double beta_soc = fraction_to_boundary_rule<Model>(
            trial, problem.stages, dir_soc, N, config.line_search_tau, config);
        if (beta_soc <= 1e-8) {
            return decision;
        }

        for (int k = 0; k <= N; ++k) {
            trial[k].x += beta_soc * dir_soc[k].dx;
            if (k < N) {
                trial[k].u += beta_soc * dir_soc[k].du;
            } else {
                trial[k].u.setZero();
            }
            trial[k].s += beta_soc * dir_soc[k].ds;
            trial[k].lam += beta_soc * dir_soc[k].dlam;
            trial[k].soft_s += beta_soc * dir_soc[k].dsoft_s;

            const double current_dt = (k < N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
            Base::evaluate_trial_stage_(
                trial[k], problem[k], problem.objective_scale, current_dt, k == N, config);
        }

        const auto m_soc = compute_metrics(trial, problem.stages, N, mu, config);
        if (!finite_metrics(m_soc)) {
            decision.status = SolverStatus::NUMERICAL_ERROR;
            return decision;
        }
        decision.accepted = is_h_type_acceptable(m_soc.first, m_soc.second, theta_0, phi_0, config);
        if (decision.accepted && config.print_level >= PrintLevel::DEBUG) {
            MLOG_DEBUG("SOC Accepted.");
        }
        return decision;
    }

public:
    FilterLineSearch() = default;

    void reset() override
    {
        filter_size_ = 0;
        filter_next_ = 0;
        filter_bounds_initialized_ = false;
        theta_min_ = 0.0;
        theta_max_ = 0.0;
    }

    void on_barrier_update() override { reset(); }

    size_t filter_size() const { return filter_size_; }

    LineSearchResult search(TrajectoryType& trajectory, ProblemDataType& problem,
        const LinArray& active_lin, const DirArray& dir, LinearSolverType& linear_solver,
        DirArray& dir_soc, double mu, double reg, const SolverConfig& config) override
    {
        int N = trajectory.N;
        const auto& active = trajectory.active();

        auto m_0 = compute_metrics(active, problem.stages, N, mu, config);
        if (!finite_metrics(m_0)) {
            return numerical_error_result();
        }
        double theta_0 = m_0.first;
        double phi_0 = m_0.second;
        initialize_filter_bounds(theta_0, config);
        const double dphi = compute_phi_directional_derivative(
            active, problem.stages, active_lin, dir, N, mu, config);
        if (!std::isfinite(dphi)) {
            return numerical_error_result();
        }

        double alpha = fraction_to_boundary_rule<Model>(
            active, problem.stages, dir, N, config.line_search_tau, config);

        auto& trial = trajectory.trial();

        bool accepted = false;
        int ls_iter = 0;
        bool soc_attempted = false;
        LineSearchResult result;
        AcceptedStepType accepted_type = AcceptedStepType::HType;

        while (ls_iter < config.line_search_max_iters) {
            Base::build_trial_trajectory_(trial, active, dir, problem, N, alpha, config);

            auto m_alpha = compute_metrics(trial, problem.stages, N, mu, config);
            if (!finite_metrics(m_alpha)) {
                return numerical_error_result();
            }
            const FilterAcceptance acceptance = check_acceptance(
                m_alpha.first, m_alpha.second, theta_0, phi_0, alpha, dphi, config);
            if (acceptance.accepted) {
                accepted = true;
                accepted_type = acceptance.type;
            }

            if (!accepted && config.enable_soc && !soc_attempted && ls_iter == 0
                && alpha > config.soc_trigger_alpha && !config.enable_line_search_rollout) {
                const SocCorrectionDecision soc_decision
                    = try_soc_correction(active, trial, problem, active_lin, linear_solver, dir_soc,
                        N, mu, reg, theta_0, phi_0, config);
                soc_attempted = true;
                accepted = soc_decision.accepted;
                result.soc_attempted = true;
                result.soc_accepted = soc_decision.accepted;
                result.soc_rejected = !soc_decision.accepted;
                if (soc_decision.status != SolverStatus::UNSOLVED) {
                    result.status = soc_decision.status;
                    result.alpha = 0.0;
                    return result;
                }
                if (accepted) {
                    accepted_type = AcceptedStepType::HType;
                    break;
                }
            }

            if (accepted) {
                break;
            }
            alpha *= config.line_search_backtrack_factor;
            ls_iter++;
        }

        if (accepted) {
            trajectory.swap();
            if (accepted_type == AcceptedStepType::HType) {
                if (filter_size_ < FILTER_CAPACITY) {
                    filter[filter_size_] = { theta_0, phi_0 };
                    ++filter_size_;
                } else {
                    filter[filter_next_] = { theta_0, phi_0 };
                    filter_next_ = (filter_next_ + 1) % FILTER_CAPACITY;
                }
            }
        } else {
            result.alpha = 0.0;
            return result;
        }

        result.alpha = alpha;
        return result;
    }
};

} // namespace minisolver
