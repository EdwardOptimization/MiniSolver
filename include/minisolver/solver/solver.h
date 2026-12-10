#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#if !defined(MINISOLVER_NO_IOSTREAM)
#include <chrono>
#include <iomanip>
#include <map>
#include <sstream>
#endif

#include "minisolver/core/config_validation.h"
#include "minisolver/core/constraint_semantics.h"
#include "minisolver/core/error_policy.h"
#include "minisolver/core/logger.h"
#include "minisolver/core/model_traits.h"
#include "minisolver/core/solver_context.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/solver_plan.h"
#include "minisolver/core/trajectory.h"
#include "minisolver/core/types.h"

#include "minisolver/algorithms/barrier_update.h"
#include "minisolver/algorithms/initialization.h"
#include "minisolver/algorithms/kkt_residual.h"
#include "minisolver/algorithms/line_search.h"
#include "minisolver/algorithms/linear_solver.h"
#include "minisolver/algorithms/model_evaluation.h"
#include "minisolver/algorithms/riccati_solver.h"
#include "minisolver/algorithms/termination.h"
#include "minisolver/integrator/implicit_integrator.h"

#include "minisolver/backend/backend_interface.h"

namespace minisolver {

template <typename Model, int MAX_N> class SolverSnapshotIO;

namespace test {
    template <typename, int> struct SolverInternalAccess;
}

#if defined(MINISOLVER_NO_IOSTREAM)
class SolverTimer {
public:
    bool enabled = false;

    void start(const char*) { }
    void stop() { }
    void reset() { }
    void print() { }
    double elapsed_ms(const std::string&) const { return 0.0; }
};
#else
class SolverTimer {
public:
    using Clock = std::chrono::steady_clock;
    std::map<std::string, double> times;
    std::vector<std::pair<std::string, std::chrono::time_point<Clock>>> stack;
    bool enabled = false;

    void start(const std::string& name)
    {
        if (!enabled) {
            return;
        }
        stack.push_back({ name, Clock::now() });
    }

    void stop()
    {
        if (!enabled) {
            return;
        }
        if (stack.empty()) {
            return;
        }
        auto end_time = Clock::now();
        auto& entry = stack.back();
        std::chrono::duration<double, std::milli> ms = end_time - entry.second;
        times[entry.first] += ms.count();
        stack.pop_back();
    }

    void reset()
    {
        times.clear();
        stack.clear();
    }

    void print()
    {
        if (!enabled) {
            return;
        }
        std::stringstream ss;
        ss << "\n--- Solver Profiling (ms) ---\n";
        for (auto const& [name, time] : times) {
            ss << std::left << std::setw(20) << name << ": " << time << "\n";
        }
        ss << "-----------------------------";
        MLOG_INFO(ss.str());
    }

    double elapsed_ms(const std::string& name) const
    {
        auto it = times.find(name);
        return it != times.end() ? it->second : 0.0;
    }
};
#endif

template <typename Model, int _MAX_N> class MiniSolver {
public:
    static const int NX = Model::NX;
    static const int NU = Model::NU;
    static const int NC = Model::NC;
    static const int NP = Model::NP;
    static constexpr int MAX_N = _MAX_N;

    using IterStage = StageIterate<double, NX, NU, NC>;
    using ProbStage = StageProblemData<double, NC, NP>;
    using LinStage = detail::ModelStageLinearization<double, Model>;
    using DirStage = StageDirection<double, NX, NU, NC>;

    using TrajectoryType = Trajectory<IterStage, MAX_N>;
    using TrajArray = typename TrajectoryType::TrajArray;
    using ProblemDataType = ProblemData<double, NC, NP, MAX_N>;
    using ProbArray = typename ProblemDataType::StageArray;
    using LinArray = std::array<LinStage, MAX_N + 1>;
    using DirArray = std::array<DirStage, MAX_N + 1>;
    using ModelUpdateCallback = ApiStatus (*)(MiniSolver& solver, void* user);

    friend class SolverSnapshotIO<Model, MAX_N>;
    template <typename, int> friend struct ::minisolver::test::SolverInternalAccess;

    MiniSolver(int initial_N, Backend b, SolverConfig conf = SolverConfig())
        : trajectory(validate_horizon_or_throw_(initial_N))
        , problem_(conf.default_dt)
        , N(validate_horizon_or_throw_(initial_N))
        , config(conf)
    {
        config.backend = b;
        if (detail::validate_solver_config(config) != ApiStatus::OK
            || !detail::model_integrator_family_compatible<Model>(config.integrator)) {
            detail::reject_invalid_argument("MiniSolver constructed with invalid SolverConfig");
        }
        context_.reset_algorithmic(config.mu_init, config.reg_init);

        rebuild_solver_components_if_dirty_();

        if (conf.max_iters > 0) {
            alpha_log_.reserve(static_cast<size_t>(conf.max_iters));
        }
    }

    void reset(ResetOption option = ResetOption::ALG_STATE)
    {
        if (reject_callback_structural_mutation_()) {
            return;
        }

        context_.reset_algorithmic(config.mu_init, config.reg_init);
        invalidate_active_model_cache_();
        if (line_search) {
            line_search->reset();
        }
        timer.reset();

        if (option == ResetOption::FULL) {
            trajectory.reset();
            problem_.reset(config.default_dt);
            for (auto& l : linearization_) {
                l.set_zero();
            }
            for (auto& d : dir_main_) {
                d.set_zero();
            }
            for (auto& a : aff_slack_dual_) {
                a.set_zero();
            }
            for (auto& d : dir_soc_) {
                d.set_zero();
            }
        }
    }

    int get_state_idx(const std::string& name) const
    {
        for (int i = 0; i < NX; ++i) {
            if (name == Model::state_names[i]) {
                return i;
            }
        }
        return -1;
    }

    int get_control_idx(const std::string& name) const
    {
        for (int i = 0; i < NU; ++i) {
            if (name == Model::control_names[i]) {
                return i;
            }
        }
        return -1;
    }

    int get_param_idx(const std::string& name) const
    {
        for (int i = 0; i < NP; ++i) {
            if (name == Model::param_names[i]) {
                return i;
            }
        }
        return -1;
    }

    ApiStatus resize_horizon(int new_n)
    {
        if (reject_callback_structural_mutation_()) {
            return ApiStatus::InvalidArgument;
        }
        if (new_n < 0 || new_n > MAX_N) {
            MLOG_ERROR("new_n outside valid range [0, MAX_N]");
            return ApiStatus::InvalidHorizon;
        }
        int old_n = N;
        N = new_n;
        trajectory.resize(N);
        problem_.resize(old_n, new_n, config.default_dt);
        if (new_n > old_n) {
            for (int k = old_n + 1; k <= new_n; ++k) {
                linearization_[static_cast<std::size_t>(k)].set_zero();
                dir_main_[static_cast<std::size_t>(k)].set_zero();
                aff_slack_dual_[static_cast<std::size_t>(k)].set_zero();
                dir_soc_[static_cast<std::size_t>(k)].set_zero();
            }
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    int get_horizon() const { return N; }

    ApiStatus set_config(const SolverConfig& conf)
    {
        if (reject_callback_structural_mutation_()) {
            return ApiStatus::InvalidArgument;
        }
        const Backend preserved_backend = config.backend;
        SolverConfig candidate = conf;
        candidate.backend = preserved_backend;
        const ApiStatus validation = detail::validate_solver_config(candidate);
        if (validation != ApiStatus::OK) {
            return validation;
        }
        if (!detail::model_integrator_family_compatible<Model>(candidate.integrator)) {
            return ApiStatus::InvalidArgument;
        }
        const bool previous_scaling_active = detail::objective_scaling_active(config)
            || detail::constraint_row_scaling_active(config);
        const bool next_scaling_active = detail::objective_scaling_active(candidate)
            || detail::constraint_row_scaling_active(candidate);
        scaling_transition_pending_
            = scaling_transition_pending_ || (previous_scaling_active && !next_scaling_active);
        config = candidate;
        if (config.max_iters > 0 && static_cast<int>(alpha_log_.capacity()) < config.max_iters) {
            alpha_log_.reserve(static_cast<size_t>(config.max_iters));
        }
        build_state_.dirty = true;
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    const SolverConfig& get_config() const { return config; }

    int get_iteration_count() const { return context_.solve.current_iter; }

    const SolverInfo& get_info() const { return context_.info; }

    ApiStatus set_model_update_callback(ModelUpdateCallback callback, void* user = nullptr)
    {
        if (reject_callback_structural_mutation_()) {
            return ApiStatus::InvalidArgument;
        }
        model_update_callback_ = callback;
        model_update_callback_user_ = user;
        return ApiStatus::OK;
    }

    ApiStatus clear_model_update_callback()
    {
        if (reject_callback_structural_mutation_()) {
            return ApiStatus::InvalidArgument;
        }
        model_update_callback_ = nullptr;
        model_update_callback_user_ = nullptr;
        return ApiStatus::OK;
    }

    double get_profile_time_ms(const std::string& name) const { return timer.elapsed_ms(name); }

    // --- High-Level API ---

    // 1. Initial State
    ApiStatus set_initial_state(const std::vector<double>& x0)
    {
        if (x0.size() != NX) {
            return ApiStatus::SizeMismatch;
        }
        for (double value : x0) {
            if (!std::isfinite(value)) {
                return ApiStatus::NonFiniteValue;
            }
        }
        auto& iter0 = trajectory[0];
        for (int i = 0; i < NX; ++i) {
            iter0.x(i) = x0[static_cast<std::size_t>(i)];
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_initial_state(const std::string& name, double value)
    {
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        int idx = get_state_idx(name);
        if (idx != -1) {
            trajectory[0].x(idx) = value;
            invalidate_active_model_cache_();
            return ApiStatus::OK;
        } else {
            MLOG_WARN("Unknown state " << name);
            return ApiStatus::UnknownName;
        }
    }

    // 2. Parameters
    ApiStatus set_parameter(int stage, int idx, double value)
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NP || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        problem_[stage].p(idx) = value;
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_parameter(int stage, const std::string& name, double value)
    {
        int idx = get_param_idx(name);
        if (idx != -1) {
            return set_parameter(stage, idx, value);
        } else {
            MLOG_WARN("Unknown param " << name);
            return ApiStatus::UnknownName;
        }
    }

    ApiStatus set_global_parameter(int idx, double value)
    {
        if (idx >= NP || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        for (int k = 0; k <= N; ++k) {
            problem_[k].p(idx) = value;
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_global_parameter(const std::string& name, double value)
    {
        int idx = get_param_idx(name);
        if (idx != -1) {
            return set_global_parameter(idx, value);
        } else {
            MLOG_WARN("Unknown param " << name);
            return ApiStatus::UnknownName;
        }
    }

    double get_parameter(int stage, int idx) const
    {
        if (stage > N || stage < 0 || idx >= NP || idx < 0) {
            return 0.0;
        }
        return problem_[stage].p(idx);
    }

    ApiStatus get_parameter(int stage, int idx, double& out) const
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NP || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        out = problem_[stage].p(idx);
        return ApiStatus::OK;
    }

    double get_parameter(int stage, const std::string& name) const
    {
        int idx = get_param_idx(name);
        if (idx != -1) {
            return get_parameter(stage, idx);
        }
        return 0.0;
    }

    std::vector<double> get_parameters(int stage) const
    {
        if (stage > N || stage < 0) {
            return {};
        }
        const auto& prob = problem_[stage];
        std::vector<double> res(NP);
        for (int i = 0; i < NP; ++i) {
            res[static_cast<std::size_t>(i)] = prob.p(i);
        }
        return res;
    }

    // 3. State Access
    ApiStatus set_state_guess(int stage, int idx, double value)
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NX || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        trajectory[stage].x(idx) = value;
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_state_guess(int stage, const std::string& name, double value)
    {
        int idx = get_state_idx(name);
        if (idx != -1) {
            return set_state_guess(stage, idx, value);
        }
        MLOG_WARN("Unknown state " << name);
        return ApiStatus::UnknownName;
    }

    ApiStatus set_state_guess_traj(const std::string& name, const std::vector<double>& values)
    {
        int idx = get_state_idx(name);
        if (idx == -1) {
            MLOG_WARN("Unknown state " << name);
            return ApiStatus::UnknownName;
        }
        int count = std::min(static_cast<int>(values.size()), N + 1);
        for (int k = 0; k < count; ++k) {
            if (!std::isfinite(values[static_cast<std::size_t>(k)])) {
                return ApiStatus::NonFiniteValue;
            }
        }
        for (int k = 0; k < count; ++k) {
            trajectory[k].x(idx) = values[static_cast<std::size_t>(k)];
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    std::vector<double> get_state_traj(const std::string& name) const
    {
        int idx = get_state_idx(name);
        if (idx == -1) {
            return {};
        }
        std::vector<double> res;
        res.reserve(static_cast<std::size_t>(N + 1));
        for (int k = 0; k <= N; ++k) {
            res.push_back(trajectory[k].x(idx));
        }
        return res;
    }

    std::vector<double> get_state(int stage) const
    {
        if (stage > N || stage < 0) {
            return {};
        }
        const auto& iter = trajectory[stage];
        std::vector<double> res(NX);
        for (int i = 0; i < NX; ++i) {
            res[static_cast<std::size_t>(i)] = iter.x(i);
        }
        return res;
    }

    double get_state(int stage, int idx) const
    {
        if (stage > N || stage < 0 || idx >= NX || idx < 0) {
            return 0.0;
        }
        return trajectory[stage].x(idx);
    }

    ApiStatus get_state(int stage, int idx, double& out) const
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NX || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        out = trajectory[stage].x(idx);
        return ApiStatus::OK;
    }

    // 4. Control Access
    ApiStatus set_control_guess(int stage, int idx, double value)
    {
        if (stage == N) {
            return ApiStatus::TerminalControl;
        }
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NU || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        trajectory[stage].u(idx) = value;
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_control_guess(int stage, const std::string& name, double value)
    {
        int idx = get_control_idx(name);
        if (idx != -1) {
            return set_control_guess(stage, idx, value);
        }
        MLOG_WARN("Unknown control " << name);
        return ApiStatus::UnknownName;
    }

    ApiStatus set_control_guess_traj(const std::string& name, const std::vector<double>& values)
    {
        int idx = get_control_idx(name);
        if (idx == -1) {
            MLOG_WARN("Unknown control " << name);
            return ApiStatus::UnknownName;
        }
        int count = std::min(static_cast<int>(values.size()), N);
        for (int k = 0; k < count; ++k) {
            if (!std::isfinite(values[static_cast<std::size_t>(k)])) {
                return ApiStatus::NonFiniteValue;
            }
        }
        for (int k = 0; k < count; ++k) {
            trajectory[k].u(idx) = values[static_cast<std::size_t>(k)];
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    std::vector<double> get_control_traj(const std::string& name) const
    {
        int idx = get_control_idx(name);
        if (idx == -1) {
            return {};
        }
        std::vector<double> res;
        res.reserve(static_cast<std::size_t>(N));
        for (int k = 0; k < N; ++k) {
            res.push_back(trajectory[k].u(idx));
        }
        return res;
    }

    std::vector<double> get_control(int stage) const
    {
        if (stage >= N || stage < 0) {
            return {};
        }
        const auto& iter = trajectory[stage];
        std::vector<double> res(NU);
        for (int i = 0; i < NU; ++i) {
            res[static_cast<std::size_t>(i)] = iter.u(i);
        }
        return res;
    }

    double get_control(int stage, int idx) const
    {
        if (stage >= N || stage < 0 || idx >= NU || idx < 0) {
            return 0.0;
        }
        return trajectory[stage].u(idx);
    }

    ApiStatus get_control(int stage, int idx, double& out) const
    {
        if (stage == N) {
            return ApiStatus::TerminalControl;
        }
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NU || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        out = trajectory[stage].u(idx);
        return ApiStatus::OK;
    }

    // 5. Slack / Dual Access
    ApiStatus set_slack_guess(int stage, int idx, double value)
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NC || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        trajectory[stage].s(idx) = value;
        return ApiStatus::OK;
    }

    ApiStatus set_dual_guess(int stage, int idx, double value)
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NC || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        if (!std::isfinite(value)) {
            return ApiStatus::NonFiniteValue;
        }
        trajectory[stage].lam(idx) = value;
        return ApiStatus::OK;
    }

    std::vector<double> get_slack(int stage) const
    {
        if (stage > N || stage < 0) {
            return {};
        }
        const auto& iter = trajectory[stage];
        std::vector<double> res(NC);
        for (int i = 0; i < NC; ++i) {
            res[static_cast<std::size_t>(i)] = iter.s(i);
        }
        return res;
    }

    std::vector<double> get_dual(int stage) const
    {
        if (stage > N || stage < 0) {
            return {};
        }
        const auto& iter = trajectory[stage];
        std::vector<double> res(NC);
        for (int i = 0; i < NC; ++i) {
            res[static_cast<std::size_t>(i)] = iter.lam(i);
        }
        return res;
    }

    double get_slack(int stage, int idx) const
    {
        if (stage > N || stage < 0 || idx >= NC || idx < 0) {
            return 0.0;
        }
        return trajectory[stage].s(idx);
    }

    ApiStatus get_slack(int stage, int idx, double& out) const
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NC || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        out = trajectory[stage].s(idx);
        return ApiStatus::OK;
    }

    double get_dual(int stage, int idx) const
    {
        if (stage > N || stage < 0 || idx >= NC || idx < 0) {
            return 0.0;
        }
        return trajectory[stage].lam(idx);
    }

    ApiStatus get_dual(int stage, int idx, double& out) const
    {
        if (stage > N || stage < 0) {
            return ApiStatus::InvalidStage;
        }
        if (idx >= NC || idx < 0) {
            return ApiStatus::InvalidIndex;
        }
        out = trajectory[stage].lam(idx);
        return ApiStatus::OK;
    }

    // 6. Cost Access
    double get_stage_cost(int stage) const
    {
        if (stage > N || stage < 0) {
            return 0.0;
        }
        return trajectory[stage].cost_unscaled;
    }

    const std::vector<double>& get_alpha_log() const { return alpha_log_; }

    double get_constraint_val(int stage, int idx) const
    {
        if (stage > N || stage < 0 || idx >= NC || idx < 0) {
            return 0.0;
        }
        return detail::unscaled_true_constraint_value<Model>(trajectory[stage], idx, config);
    }

    ApiStatus set_dt(const std::vector<double>& dts)
    {
        if (dts.size() > MAX_N) {
            MLOG_WARN("DT vector too large.");
            return ApiStatus::SizeMismatch;
        }
        for (double dt : dts) {
            if (!std::isfinite(dt)) {
                return ApiStatus::NonFiniteValue;
            }
        }
        int count = std::min(static_cast<int>(dts.size()), N);
        for (int i = 0; i < count; ++i) {
            problem_.dt[static_cast<std::size_t>(i)] = dts[static_cast<std::size_t>(i)];
        }

        double fill_val
            = (count > 0) ? dts[static_cast<std::size_t>(count - 1)] : config.default_dt;
        for (int i = count; i < MAX_N; ++i) {
            problem_.dt[static_cast<std::size_t>(i)] = fill_val;
        }
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    ApiStatus set_dt(double dt)
    {
        if (!std::isfinite(dt)) {
            return ApiStatus::NonFiniteValue;
        }
        problem_.dt.fill(dt);
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    void rollout_dynamics()
    {
        auto& traj = trajectory.active();
        for (int k = 0; k < N; ++k) {
            double current_dt = problem_.dt[static_cast<std::size_t>(k)];
            traj[k + 1].x = detail::dispatch_integrate<Model>(traj[k].x, traj[k].u, problem_[k].p,
                current_dt, config.integrator, config.newton_config);
        }
        invalidate_active_model_cache_();
    }

private:
    ApiStatus restore_config_from_snapshot_(const SolverConfig& restored_config)
    {
        const ApiStatus validation = detail::validate_solver_config(restored_config);
        if (validation != ApiStatus::OK) {
            return validation;
        }
        if (!detail::model_integrator_family_compatible<Model>(restored_config.integrator)) {
            return ApiStatus::InvalidArgument;
        }
        const bool previous_scaling_active = detail::objective_scaling_active(config)
            || detail::constraint_row_scaling_active(config);
        const bool next_scaling_active = detail::objective_scaling_active(restored_config)
            || detail::constraint_row_scaling_active(restored_config);
        scaling_transition_pending_
            = scaling_transition_pending_ || (previous_scaling_active && !next_scaling_active);
        config = restored_config;
        if (config.max_iters > 0 && static_cast<int>(alpha_log_.capacity()) < config.max_iters) {
            alpha_log_.reserve(static_cast<size_t>(config.max_iters));
        }
        build_state_.dirty = true;
        invalidate_active_model_cache_();
        return ApiStatus::OK;
    }

    TerminationReason reason_for_loop_status_(SolverStatus status) const
    {
        switch (status) {
        case SolverStatus::OPTIMAL:
            return TerminationReason::CONVERGED;
        case SolverStatus::FEASIBLE:
            return TerminationReason::PRIMAL_FEASIBLE;
        case SolverStatus::MAX_ITER:
        case SolverStatus::UNSOLVED:
            return TerminationReason::MAX_ITERATIONS;
        case SolverStatus::STEP_TOO_SMALL:
            return TerminationReason::LINE_SEARCH_FAILED;
        case SolverStatus::INSUFFICIENT_PROGRESS:
            return TerminationReason::GENERIC_INSUFFICIENT_PROGRESS;
        case SolverStatus::LINEAR_SOLVE_FAILED:
            return TerminationReason::LINEAR_SOLVE_FAILED;
        case SolverStatus::RESTORATION_FAILED:
            return TerminationReason::RESTORATION_FAILED;
        case SolverStatus::INVALID_INPUT:
            return TerminationReason::INVALID_INPUT;
        case SolverStatus::NUMERICAL_ERROR:
            return TerminationReason::NUMERICAL_ERROR;
        case SolverStatus::INFEASIBLE:
            return TerminationReason::POSTSOLVE_INFEASIBLE;
        default:
            return TerminationReason::NUMERICAL_ERROR;
        }
    }

    void project_common_info_()
    {
        context_.info.iterations = context_.solve.current_iter;
        context_.info.alpha = context_.metrics.last_alpha;
        context_.info.constraint_scaling_active = build_state_.plan.constraint_scaling_active;
        context_.info.objective_scaling_active = build_state_.plan.objective_scaling_active;
        context_.info.problem_scaling_active = build_state_.plan.problem_scaling_active;
    }

    double active_objective_scale_() const
    {
        return detail::objective_scaling_active(config) ? problem_.objective_scale : 1.0;
    }

    double internal_barrier_mu_(double raw_mu) const { return active_objective_scale_() * raw_mu; }

    double raw_objective_quantity_(double internal_value) const
    {
        return internal_value / active_objective_scale_();
    }

    double raw_barrier_mu_(double internal_mu) const
    {
        return raw_objective_quantity_(internal_mu);
    }

    void project_iteration_residuals_to_info_(const StepResidualSummary& residuals, double max_dual)
    {
        context_.info.primal_inf = residuals.max_primal_inf;
        context_.info.unscaled_primal_inf = residuals.max_unscaled_primal_inf;
        context_.info.dual_inf = max_dual;
        context_.info.complementarity_inf = residuals.max_complementarity_gap;
        context_.info.barrier_centrality_inf = residuals.max_barrier_complementarity_residual;
        context_.info.mu = raw_barrier_mu_(residuals.barrier_mu);
    }

    void project_postsolve_residuals_to_info_(const PostsolveResiduals& residuals)
    {
        context_.info.primal_inf = residuals.max_primal_inf;
        context_.info.unscaled_primal_inf = residuals.max_unscaled_primal_inf;
        context_.info.dual_inf = residuals.max_dual_inf;
        context_.info.complementarity_inf = residuals.max_complementarity_gap;
        context_.info.barrier_centrality_inf = residuals.max_barrier_complementarity_residual;
        context_.info.mu = raw_barrier_mu_(residuals.barrier_mu);
        context_.info.linear_ok = residuals.linear_ok;
    }

    void project_terminal_status_to_info_(
        SolverStatus final_status, SolverStatus loop_status, TerminationReason reason)
    {
        context_.info.status = final_status;
        context_.info.loop_status = loop_status;
        context_.info.termination_reason = reason;
    }

    void record_iteration_info_(const StepResidualSummary& residuals, double max_dual)
    {
        project_common_info_();
        project_iteration_residuals_to_info_(residuals, max_dual);
        context_.info.linear_ok = true;
    }

    void record_postsolve_info_(SolverStatus final_status, SolverStatus loop_status,
        TerminationReason reason, const PostsolveResiduals& residuals)
    {
        project_terminal_status_to_info_(final_status, loop_status, reason);
        project_common_info_();
        project_postsolve_residuals_to_info_(residuals);
    }

    void record_terminal_info_(SolverStatus final_status, SolverStatus loop_status)
    {
        project_terminal_status_to_info_(
            final_status, loop_status, reason_for_loop_status_(loop_status));
        project_common_info_();
        context_.info.mu = raw_barrier_mu_(context_.solve.mu);
        context_.info.linear_ok = false;
    }

    bool check_convergence(const StepResidualSummary& residuals, double max_dual)
    {
        detail::TerminationSnapshot snapshot;
        snapshot.linear_ok = true;
        snapshot.primal_inf = residuals.max_unscaled_primal_inf;
        snapshot.dual_inf = raw_objective_quantity_(max_dual);
        snapshot.complementarity_inf = raw_objective_quantity_(residuals.max_complementarity_gap);
        snapshot.barrier_centrality_inf
            = raw_objective_quantity_(residuals.max_barrier_complementarity_residual);
        snapshot.mu = raw_barrier_mu_(residuals.barrier_mu);
        return detail::TerminationKernel::check_convergence(config, snapshot);
    }

    bool check_convergence(const PostsolveResiduals& residuals)
    {
        detail::TerminationSnapshot snapshot;
        snapshot.linear_ok = residuals.linear_ok;
        snapshot.primal_inf = residuals.max_unscaled_primal_inf;
        snapshot.dual_inf = raw_objective_quantity_(residuals.max_dual_inf);
        snapshot.complementarity_inf = raw_objective_quantity_(residuals.max_complementarity_gap);
        snapshot.barrier_centrality_inf
            = raw_objective_quantity_(residuals.max_barrier_complementarity_residual);
        snapshot.mu = raw_barrier_mu_(residuals.barrier_mu);
        return detail::TerminationKernel::check_convergence(config, snapshot);
    }

    SolverStatus check_acceptable_nmpc_primal_after_accepted_step_()
    {
        if (!detail::TerminationKernel::uses_acceptable_nmpc_profile(config)) {
            return SolverStatus::UNSOLVED;
        }

        auto& traj = trajectory.active();
        PostsolveResiduals residuals = refresh_postsolve_residuals_(traj);
        if (!residuals.residuals_ok) {
            return SolverStatus::NUMERICAL_ERROR;
        }

        detail::TerminationSnapshot snapshot;
        snapshot.primal_inf = residuals.max_unscaled_primal_inf;
        if (detail::TerminationKernel::check_acceptable_nmpc_primal(config, snapshot)) {
            return SolverStatus::FEASIBLE;
        }

        return SolverStatus::UNSOLVED;
    }

    SolverStatus check_acceptable_nmpc_primal_from_residuals_(
        const StepResidualSummary& residuals) const
    {
        if (!detail::TerminationKernel::uses_acceptable_nmpc_profile(config)) {
            return SolverStatus::UNSOLVED;
        }
        if (model_update_callback_ != nullptr) {
            return SolverStatus::UNSOLVED;
        }
        if (!context_.solve.primal_dual_reused_this_solve) {
            return SolverStatus::UNSOLVED;
        }

        detail::TerminationSnapshot snapshot;
        snapshot.primal_inf = residuals.max_unscaled_primal_inf;
        if (detail::TerminationKernel::check_acceptable_nmpc_primal(config, snapshot)) {
            return SolverStatus::FEASIBLE;
        }
        return SolverStatus::UNSOLVED;
    }

    double compute_objective_cost_(const TrajArray& traj) const
    {
        double total_cost = 0.0;
        for (int k = 0; k <= N; ++k) {
            total_cost += traj[k].cost_unscaled;
        }
        return total_cost;
    }

    double compute_penalized_objective_cost_(const TrajArray& traj) const
    {
        double total_cost = compute_objective_cost_(traj);
        if constexpr (detail::model_may_have_l1_constraints<Model>()
            || detail::model_may_have_l2_constraints<Model>()) {
            double scaled_soft_penalty = 0.0;
            for (int k = 0; k <= N; ++k) {
                const auto& iter = traj[k];
                const auto& prob = problem_[k];
                for (int i = 0; i < NC; ++i) {
                    if (detail::hard_constraint_row<Model>(i)) {
                        continue;
                    }
                    const double g_scaled = detail::true_constraint_value<Model>(iter, i);
                    if (!std::isfinite(g_scaled)) {
                        return g_scaled;
                    }
                    if (!(g_scaled > 0.0)) {
                        continue;
                    }
                    if (detail::constraint_has_l1<Model>(i) && prob.l1_weight(i) > 0.0) {
                        scaled_soft_penalty += prob.l1_weight(i) * g_scaled;
                    }
                    if (detail::constraint_has_l2<Model>(i) && prob.l2_weight(i) > 0.0) {
                        scaled_soft_penalty += 0.5 * prob.l2_weight(i) * g_scaled * g_scaled;
                    }
                }
            }
            total_cost += raw_objective_quantity_(scaled_soft_penalty);
        }
        return total_cost;
    }

    bool should_stop_for_cost_stagnation_(
        double current_cost, double last_cost, double last_mu) const
    {
        return detail::TerminationKernel::should_stop_for_cost_stagnation(config,
            context_.metrics.last_prim_inf, current_cost, last_cost,
            raw_barrier_mu_(context_.solve.mu), raw_barrier_mu_(last_mu));
    }

    StepResidualSummary summarize_step_residuals_(const TrajArray& traj) const
    {
        StepResidualSummary summary;
        summary.barrier_mu = context_.solve.mu;
        const double mu_eval = summary.barrier_mu;
        double total_gap = 0.0;
        int total_gap_dim = 0;

        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < NC; ++i) {
                const double s = traj[k].s(i);
                const double lam = traj[k].lam(i);
                const double gap = s * lam;
                double comp = std::abs(s * lam - mu_eval);
                if (comp > summary.max_barrier_complementarity_residual) {
                    summary.max_barrier_complementarity_residual = comp;
                }
                if (std::abs(gap) > summary.max_complementarity_gap) {
                    summary.max_complementarity_gap = std::abs(gap);
                }

                total_gap += gap;
                total_gap_dim += 1;

                if (detail::active_l1_soft_constraint<Model>(problem_[k], i, config)) {
                    const double soft_s = traj[k].soft_s(i);
                    const double soft_dual
                        = detail::l1_soft_dual_gap_from_values<Model>(problem_[k], i, lam, soft_s);
                    const double soft_gap = soft_s * soft_dual;
                    double comp_soft = std::abs(soft_s * soft_dual - mu_eval);
                    if (comp_soft > summary.max_barrier_complementarity_residual) {
                        summary.max_barrier_complementarity_residual = comp_soft;
                    }
                    if (std::abs(soft_gap) > summary.max_complementarity_gap) {
                        summary.max_complementarity_gap = std::abs(soft_gap);
                    }

                    const double avg_soft_dual = detail::positive_l1_soft_dual_gap(
                        soft_dual, problem_[k].l1_weight(i), config);
                    total_gap += soft_s * avg_soft_dual;
                    total_gap_dim += 1;
                }
            }
        }

        summary.max_primal_inf = compute_max_violation(traj);
        summary.max_unscaled_primal_inf = compute_unscaled_max_violation(traj);
        summary.avg_complementarity_gap = (total_gap_dim > 0) ? (total_gap / total_gap_dim) : 0.0;
        return summary;
    }

    void invalidate_active_model_cache_()
    {
        active_values_fresh_ = false;
        active_linearization_fresh_ = false;
    }

    void refresh_active_model_for_current_iterate_(TrajArray& traj)
    {
        const bool is_active = (&traj == &trajectory.active());
        if (is_active && active_values_fresh_ && active_linearization_fresh_) {
            return;
        }
        if (is_active && active_values_fresh_) {
            if (!detail::objective_scaling_active(config)) {
                problem_.objective_scale = 1.0;
            }
            for (int k = 0; k <= N; ++k) {
                const double current_dt = (k < N) ? problem_.dt[static_cast<std::size_t>(k)] : 0.0;
                detail::evaluate_stage_linearization<Model>(traj[k], problem_[k],
                    problem_.objective_scale, config, current_dt, linearization_[k], k == N);
                detail::refresh_soft_constraint_weights<Model>(
                    problem_[k], problem_.objective_scale, config);
            }
            active_linearization_fresh_ = true;
            return;
        }

        detail::evaluate_trajectory_and_refresh_scaling<Model>(
            traj, problem_, linearization_, N, config, false);
        if (is_active) {
            active_values_fresh_ = true;
            active_linearization_fresh_ = true;
        }
    }

    StepResidualSummary evaluate_step_model_(TrajArray& traj)
    {
        refresh_active_model_for_current_iterate_(traj);
        return summarize_step_residuals_(traj);
    }

    StepResidualSummary evaluate_derivatives_phase_(TrajArray& traj)
    {
        timer.start("Derivatives");
        StepResidualSummary residuals = evaluate_step_model_(traj);
        timer.stop();
        return residuals;
    }

    void update_barrier_for_step_(const StepResidualSummary& residuals)
    {
        if (config.barrier_strategy != BarrierStrategy::MEHROTRA) {
            update_barrier(
                residuals.max_barrier_complementarity_residual, residuals.avg_complementarity_gap);
        }
    }

    detail::DualResidualResult compute_dual_infeasibility_(const TrajArray& traj) const
    {
        return detail::evaluate_reduced_dual_residual<Model>(
            traj, problem_.stages, linearization_, N, config);
    }

    void increase_regularization_after_failed_solve_(bool clamp_to_min)
    {
        context_.info.regularization_escalation_count++;
        if (clamp_to_min && context_.solve.reg < config.reg_min) {
            context_.solve.reg = config.reg_min;
        }
        context_.solve.reg *= config.reg_scale_up;
        if (context_.solve.reg > config.reg_max) {
            context_.solve.reg = config.reg_max;
        }
    }

    bool solve_linear_system_with_retries_(
        const TrajArray& traj, DirArray& dir_out, double target_mu, bool clamp_reg_to_min)
    {
        for (int attempt = 0; attempt < config.linear_solve_max_attempts; ++attempt) {
            const LinearSolveResult linear_result
                = linear_solver->solve(traj, problem_.stages, linearization_, dir_out, N, target_mu,
                    context_.solve.reg, config.inertia_strategy, config);
            record_linear_solver_diagnostics_(linear_result);
            if (linear_result.ok) {
                return true;
            }
            if (attempt + 1 < config.linear_solve_max_attempts) {
                increase_regularization_after_failed_solve_(clamp_reg_to_min);
            }
        }
        return false;
    }

    void record_linear_solver_diagnostics_(const LinearSolveResult& result)
    {
        if (result.degraded_step) {
            context_.info.degraded_step = true;
            context_.info.degraded_riccati_freeze_count += result.degraded_riccati_freeze_count;
        }
    }

    void record_line_search_diagnostics_(const LineSearchResult& result)
    {
        if (result.soc_attempted) {
            context_.info.soc_attempt_count++;
        }
        if (result.soc_accepted) {
            context_.info.soc_accept_count++;
        }
        if (result.soc_rejected) {
            context_.info.soc_reject_count++;
        }
    }

    struct FractionToBoundaryResult {
        double primal = 1.0;
        double dual = 1.0;

        double combined() const { return std::min(primal, dual); }
    };

    template <typename StepArray>
    FractionToBoundaryResult compute_fraction_to_boundary_(
        const TrajArray& base_traj, const StepArray& step_array) const
    {
        FractionToBoundaryResult alpha;
        for (int k = 0; k <= N; ++k) {
            const auto& iter = base_traj[k];
            const auto& prob = problem_[k];
            const auto& step = step_array[k];
            for (int i = 0; i < NC; ++i) {
                double s = iter.s(i);
                double ds = step.ds(i);
                double lam = iter.lam(i);
                double dlam = step.dlam(i);

                if (ds < 0) {
                    double a = -s / ds;
                    if (a < alpha.primal) {
                        alpha.primal = a;
                    }
                }
                if (dlam < 0) {
                    double a = -lam / dlam;
                    if (a < alpha.dual) {
                        alpha.dual = a;
                    }
                }

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    double soft_s = iter.soft_s(i);
                    double dsoft_s = step.dsoft_s(i);
                    if (dsoft_s < 0) {
                        double a = -soft_s / dsoft_s;
                        if (a < alpha.primal) {
                            alpha.primal = a;
                        }
                    }
                    double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    double dsoft_dual = detail::l1_soft_dual_direction<Model>(step, prob, i);
                    if (dsoft_dual < 0) {
                        double a = -soft_dual / dsoft_dual;
                        if (a < alpha.dual) {
                            alpha.dual = a;
                        }
                    }
                }
            }
        }
        return alpha;
    }

    template <typename StepArray>
    double compute_affine_barrier_mu_(const TrajArray& base_traj, const StepArray& affine_step,
        double alpha_primal_aff, double alpha_dual_aff) const
    {
        double total_comp = 0.0;
        int total_dim = 0;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = base_traj[k];
            const auto& prob = problem_[k];
            const auto& aff = affine_step[k];
            for (int i = 0; i < NC; ++i) {
                double s_new = iter.s(i) + alpha_primal_aff * aff.ds(i);
                double lam_new = iter.lam(i) + alpha_dual_aff * aff.dlam(i);
                if (s_new < 0) {
                    s_new = detail::barrier_floor(config);
                }
                if (lam_new < 0) {
                    lam_new = detail::barrier_floor(config);
                }
                total_comp += s_new * lam_new;
                total_dim++;

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    double soft_s_new = iter.soft_s(i) + alpha_primal_aff * aff.dsoft_s(i);
                    if (soft_s_new < 0) {
                        soft_s_new = detail::barrier_floor(config);
                    }
                    double soft_dual_new
                        = detail::l1_soft_dual_gap_from_values<Model>(prob, i, lam_new, soft_s_new);
                    if (soft_dual_new < detail::l1_soft_dual_floor(w, config)) {
                        soft_dual_new = detail::l1_soft_dual_floor(w, config);
                    }
                    total_comp += soft_s_new * soft_dual_new;
                    total_dim++;
                }
            }
        }

        return total_comp / std::max(1, total_dim);
    }

    void maybe_decay_regularization_after_solve_(bool solve_success)
    {
        if (solve_success && context_.solve.reg > config.reg_min
            && context_.metrics.last_alpha > 0.5) {
            context_.solve.reg
                = std::max(config.reg_min, context_.solve.reg / config.reg_scale_down);
        }
    }

    void apply_direction_refinement_if_enabled_(const TrajArray& traj, bool solve_success)
    {
        if (!solve_success || config.direction_refinement == DirectionRefinementMode::NONE) {
            return;
        }
        linear_solver->refine_direction(
            traj, linearization_, dir_main_, N, context_.solve.mu, context_.solve.reg, config);
    }

    void update_metrics_after_globalization_(double max_dual_inf)
    {
        context_.metrics.last_prim_inf = compute_unscaled_max_violation(trajectory.active());
        context_.metrics.last_dual_inf = raw_objective_quantity_(max_dual_inf);
    }

    SolverStatus classify_tiny_step_stagnation_(double max_prim_inf) const
    {
        return detail::TerminationKernel::classify_tiny_step_stagnation(config, max_prim_inf);
    }

    bool attempt_tiny_step_recovery_(TrajArray& traj_after_ls, double alpha)
    {
        bool recovered = false;

        if (config.enable_slack_reset && alpha < config.slack_reset_trigger
            && context_.solve.slack_reset_consecutive_count < 1) {
            if (config.print_level >= PrintLevel::DEBUG) {
                MLOG_DEBUG("Triggering Slack Reset (Attempt "
                    << context_.solve.slack_reset_consecutive_count + 1 << ").");
            }

            apply_slack_reset_(traj_after_ls);
            const LinearSolveResult linear_result
                = linear_solver->solve(traj_after_ls, problem_.stages, linearization_, dir_main_, N,
                    context_.solve.mu, context_.solve.reg, config.inertia_strategy, config);
            record_linear_solver_diagnostics_(linear_result);
            recovered = linear_result.ok;

            if (recovered) {
                context_.solve.slack_reset_consecutive_count++;
            }
        } else if (config.enable_slack_reset && context_.solve.slack_reset_consecutive_count >= 1) {
            if (config.print_level >= PrintLevel::DEBUG) {
                MLOG_DEBUG("Skipping Slack Reset to prevent cycle. Forcing Restoration.");
            }
        }

        if (!recovered && config.enable_feasibility_restoration) {
            recovered = feasibility_restoration();
            if (recovered) {
                context_.solve.slack_reset_consecutive_count = 0;
                reset_residual_stagnation_monitor_();
            }
        }

        return recovered;
    }

    GlobalizationResult globalize_step_(double barrier_mu_at_residual_eval, double max_prim_inf)
    {
        GlobalizationResult result;

        if (line_search
            && detail::BarrierUpdateKernel::is_meaningful_decrease(
                context_.solve.mu, barrier_mu_at_residual_eval)) {
            line_search->on_barrier_update();
        }

        timer.start("Line Search");
        const LineSearchResult line_search_result
            = line_search->search(trajectory, problem_, linearization_, dir_main_, *linear_solver,
                dir_soc_, context_.solve.mu, context_.solve.reg, config);
        if (line_search_result.swapped) {
            active_values_fresh_ = true;
            active_linearization_fresh_ = false;
        }
        record_line_search_diagnostics_(line_search_result);
        result.alpha = line_search_result.alpha;
        alpha_log_.push_back(result.alpha);
        context_.metrics.last_alpha = result.alpha;
        if (line_search_result.status != SolverStatus::UNSOLVED) {
            timer.stop();
            print_iteration_log(result.alpha);
            result.status = line_search_result.status;
            return result;
        }

        auto& traj_after_ls = trajectory.active();

        if (result.alpha > 1e-8) {
            context_.solve.slack_reset_consecutive_count = 0;
        } else {
            SolverStatus stagnation_status = classify_tiny_step_stagnation_(max_prim_inf);
            if (stagnation_status == SolverStatus::FEASIBLE) {
                if (config.print_level >= PrintLevel::INFO) {
                    MLOG_INFO("Line search stagnated at feasible point (PrimInf: "
                        << max_prim_inf << "). Terminating as FEASIBLE.");
                }
                timer.stop();
                result.status = SolverStatus::FEASIBLE;
                return result;
            }

            result.recovered = attempt_tiny_step_recovery_(traj_after_ls, result.alpha);

            if (!result.recovered) {
                context_.info.line_search_failed = true;
                timer.stop();
                print_iteration_log(result.alpha);
                result.status = config.enable_feasibility_restoration
                    ? SolverStatus::RESTORATION_FAILED
                    : SolverStatus::STEP_TOO_SMALL;
                return result;
            }
        }

        timer.stop();

        context_.globalization.accepted_alpha = result.alpha;
        context_.globalization.recovered = result.recovered;
        print_iteration_log(result.alpha);
        return result;
    }

    bool compute_mehrotra_direction_(const TrajArray& traj)
    {
        bool aff_success = solve_linear_system_with_retries_(traj, dir_main_, 0.0, true);
        if (!aff_success) {
            return false;
        }

        for (int k = 0; k <= N; ++k) {
            const auto& d = dir_main_[static_cast<std::size_t>(k)];
            auto& aff = aff_slack_dual_[static_cast<std::size_t>(k)];
            aff.ds = d.ds;
            aff.dlam = d.dlam;
            aff.dsoft_s = d.dsoft_s;
        }

        FractionToBoundaryResult alpha_aff = compute_fraction_to_boundary_(traj, aff_slack_dual_);

        double mu_curr = context_.solve.mu;
        const double current_gap = compute_affine_barrier_mu_(traj, aff_slack_dual_, 0.0, 0.0);
        double mu_aff
            = compute_affine_barrier_mu_(traj, aff_slack_dual_, alpha_aff.primal, alpha_aff.dual);
        context_.metrics.last_mu_aff = mu_aff;
        context_.metrics.last_alpha_aff = alpha_aff.combined();

        if (config.print_level >= PrintLevel::DEBUG) {
            MLOG_INFO("Mehrotra Debug: mu_curr=" << mu_curr << ", mu_aff=" << mu_aff
                                                 << ", alpha_aff=" << alpha_aff.combined());
        }

        double mu_target = detail::BarrierUpdateKernel::mehrotra_target_mu(config, mu_curr, mu_aff,
            alpha_aff.combined(), internal_barrier_mu_(config.mu_final), current_gap);

        const LinearSolveResult corr_result
            = linear_solver->solve_with_factors(traj, problem_.stages, linearization_, dir_main_, N,
                mu_target, config, config.enable_corrector ? &aff_slack_dual_ : nullptr);
        record_linear_solver_diagnostics_(corr_result);

        if (corr_result.ok) {
            context_.solve.mu = mu_target;
        }
        return corr_result.ok;
    }

    bool compute_direction_linear_solve_(const TrajArray& traj)
    {
        if (config.barrier_strategy == BarrierStrategy::MEHROTRA) {
            return compute_mehrotra_direction_(traj);
        }
        return solve_linear_system_with_retries_(traj, dir_main_, context_.solve.mu, true);
    }

    bool is_unsupported_backend_requested_() const
    {
        return config.backend == Backend::GPU_MPX || config.backend == Backend::GPU_PCR;
    }

    DirectionResult validate_search_direction_(const TrajArray& traj, bool solve_success)
    {
        DirectionResult result;
        result.solve_success = solve_success;

        if (!solve_success) {
            result.status = SolverStatus::LINEAR_SOLVE_FAILED;
            return result;
        }

        if (has_invalid_search_direction(dir_main_)) {
            if (config.print_level >= PrintLevel::INFO) {
                MLOG_ERROR("Numerical Error: invalid search direction detected.");
            }
            result.status = SolverStatus::NUMERICAL_ERROR;
            return result;
        }

        const detail::DualResidualResult dual_residual = compute_dual_infeasibility_(traj);
        if (!dual_residual.ok) {
            result.status = SolverStatus::NUMERICAL_ERROR;
            return result;
        }
        result.max_dual_inf = dual_residual.inf_norm;
        return result;
    }

    DirectionResult compute_search_direction_(const TrajArray& traj)
    {
        if (is_unsupported_backend_requested_()) {
#ifdef USE_CUDA
            MLOG_ERROR("GPU backend is not implemented yet.");
#else
            MLOG_ERROR("CUDA not enabled; GPU backend is unsupported.");
#endif
            DirectionResult result;
            result.status = SolverStatus::INVALID_INPUT;
            return result;
        }

        timer.start("Linear Solve");
        bool solve_success = compute_direction_linear_solve_(traj);
        maybe_decay_regularization_after_solve_(solve_success);
        apply_direction_refinement_if_enabled_(traj, solve_success);
        timer.stop();

        DirectionResult result = validate_search_direction_(traj, solve_success);
        context_.direction.solve_success = result.solve_success;
        context_.direction.max_dual_inf = result.max_dual_inf;
        return result;
    }

    void update_barrier(double max_barrier_complementarity_residual, double avg_complementarity_gap)
    {
        context_.solve.mu = detail::BarrierUpdateKernel::update_mu(config, context_.solve.mu,
            max_barrier_complementarity_residual, avg_complementarity_gap,
            internal_barrier_mu_(config.mu_final));
    }

    void print_iteration_log(double alpha, bool header = false)
    {
#if MINISOLVER_LOG_LEVEL >= MLOG_LEVEL_INFO && !defined(MINISOLVER_NO_IOSTREAM)

        if (config.print_level < PrintLevel::ITER) {
            return;
        }

        std::stringstream ss;
        if (header) {
            ss << std::left << std::setw(5) << "Iter" << std::setw(12) << "Cost" << std::setw(10)
               << "Log(Mu)" << std::setw(10) << "Log(Reg)" << std::setw(10) << "PrimInf"
               << std::setw(10) << "DualInf" << std::setw(10) << "Alpha";

            if (config.barrier_strategy == BarrierStrategy::MEHROTRA) {
                ss << std::setw(10) << "AlphaAff" << std::setw(12) << "MuAff";
            }
            if (config.print_level >= PrintLevel::DEBUG) {
                ss << std::setw(12) << "MinSlack";
            }
            MLOG_INFO(ss.str());
            MLOG_INFO(std::string(80, '-'));
            return;
        }

        double total_cost = 0.0;
        double min_slack = 1e9;
        const auto& traj = trajectory.active();
        const double max_prim_inf = compute_max_violation(traj);
        const double max_dual_inf = context_.direction.max_dual_inf;

        for (int k = 0; k <= N; ++k) {
            const auto& iter = traj[k];
            total_cost += iter.cost_unscaled;
            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) < min_slack) {
                    min_slack = iter.s(i);
                }
            }
        }

        ss << std::left << std::setw(5) << context_.solve.current_iter << std::scientific
           << std::setprecision(3) << std::setw(12) << total_cost << std::fixed
           << std::setprecision(2) << std::setw(10)
           << std::log10(raw_barrier_mu_(context_.solve.mu)) << std::setw(10)
           << std::log10(context_.solve.reg) << std::scientific << std::setprecision(2)
           << std::setw(10) << max_prim_inf << std::setw(10) << max_dual_inf << std::fixed
           << std::setprecision(3) << std::setw(10) << alpha;

        if (config.barrier_strategy == BarrierStrategy::MEHROTRA) {
            ss << std::fixed << std::setprecision(3) << std::setw(10)
               << context_.metrics.last_alpha_aff << std::scientific << std::setprecision(2)
               << std::setw(12) << context_.metrics.last_mu_aff;
        }
        if (config.print_level >= PrintLevel::DEBUG) {
            ss << std::scientific << std::setprecision(2) << std::setw(12) << min_slack;
        }
        MLOG_INFO(ss.str());
#else
        (void)alpha;
        (void)header;
#endif
    }

    bool has_nans(const TrajArray& t) const
    {
        if (!MatOps::is_finite_scalar(problem_.objective_scale)) {
            return true;
        }
        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = problem_[k];
            const auto& lin = linearization_[k];
            const auto& dir = dir_main_[k];
            if (!MatOps::all_finite(iter.x) || !MatOps::all_finite(iter.u)
                || !MatOps::all_finite(prob.p) || !MatOps::all_finite(iter.s)
                || !MatOps::all_finite(iter.lam) || !MatOps::all_finite(iter.soft_s)
                || !MatOps::all_finite(prob.constraint_row_scale)) {
                return true;
            }
            if (!MatOps::all_finite(dir.dx) || !MatOps::all_finite(dir.du)
                || !MatOps::all_finite(dir.ds) || !MatOps::all_finite(dir.dlam)
                || !MatOps::all_finite(dir.dsoft_s)) {
                return true;
            }
            if (!MatOps::is_finite_scalar(iter.cost)
                || !MatOps::is_finite_scalar(iter.cost_unscaled)) {
                return true;
            }
            if (!MatOps::all_finite(iter.g_val) || !MatOps::all_finite(iter.g_true)
                || !MatOps::all_finite(iter.f_resid) || !MatOps::all_finite(lin.A)
                || !MatOps::all_finite(lin.B) || !MatOps::all_finite(lin.C)
                || !MatOps::all_finite(lin.D) || !MatOps::all_finite(lin.Q)
                || !MatOps::all_finite(lin.R) || !MatOps::all_finite(lin.H)
                || !MatOps::all_finite(lin.q) || !MatOps::all_finite(lin.r)) {
                return true;
            }
        }
        return false;
    }

    bool has_invalid_search_direction(const DirArray& d_arr) const
    {
        for (int k = 0; k <= N; ++k) {
            const auto& d = d_arr[k];
            for (int i = 0; i < NX; ++i) {
                if (!MatOps::is_finite_scalar(d.dx(i))) {
                    return true;
                }
            }
            for (int i = 0; i < NU; ++i) {
                if (!MatOps::is_finite_scalar(d.du(i))) {
                    return true;
                }
            }
            for (int i = 0; i < NC; ++i) {
                if (!MatOps::is_finite_scalar(d.ds(i)) || !MatOps::is_finite_scalar(d.dlam(i))
                    || !MatOps::is_finite_scalar(d.dsoft_s(i))) {
                    return true;
                }
            }
        }
        return false;
    }

    bool has_valid_primal_dual_guess(const TrajArray& t) const
    {
        for (int k = 0; k <= N; ++k) {
            const auto& iter = t[k];
            const auto& prob = problem_[k];
            if (!MatOps::all_finite(iter.x) || !MatOps::all_finite(iter.u)
                || !MatOps::all_finite(prob.p)) {
                return false;
            }
            if (!MatOps::all_finite(iter.s) || !MatOps::all_finite(iter.lam)) {
                return false;
            }

            for (int i = 0; i < NC; ++i) {
                if (iter.s(i) <= 0.0 || iter.lam(i) <= 0.0) {
                    return false;
                }

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double w = prob.l1_weight(i);
                    if (!MatOps::is_finite_scalar(iter.soft_s(i)) || iter.soft_s(i) <= 0.0) {
                        return false;
                    }
                    if (detail::l1_soft_dual_gap<Model>(iter, prob, i)
                        <= detail::l1_soft_dual_floor(w, config)) {
                        return false;
                    }
                }
            }
        }
        return !has_nans(t);
    }

    bool feasibility_restoration()
    {
        context_.info.restoration_used = true;
        context_.info.restoration_attempt_count++;
        if (config.print_level >= PrintLevel::DEBUG) {
            MLOG_DEBUG("Entering Feasibility Restoration Phase.");
        }
        double saved_mu = context_.solve.mu;
        double saved_reg = context_.solve.reg;
        context_.solve.mu = internal_barrier_mu_(config.restoration_mu);
        context_.solve.reg = config.restoration_reg;

        auto& traj = trajectory.active();
        bool success = false;
        auto refresh_trajectory_model = [this, &traj]() {
            detail::evaluate_trajectory_and_refresh_scaling<Model>(
                traj, problem_, linearization_, N, config, false);
            active_values_fresh_ = true;
            active_linearization_fresh_ = true;
        };

        refresh_trajectory_model();
        const double violation_before = compute_max_violation(traj);

        for (int r_iter = 0; r_iter < config.max_restoration_iters; ++r_iter) {
            refresh_trajectory_model();
            active_linearization_fresh_ = false;

            for (int k = 0; k <= N; ++k) {
                linearization_[k].Q.setIdentity();
                linearization_[k].q.setZero();
                linearization_[k].H.setZero();

                if (k < N) {
                    linearization_[k].R.setIdentity();
                    linearization_[k].r.setZero();
                } else {
                    linearization_[k].R.setZero();
                    linearization_[k].r.setZero();
                }
            }

            const double rho = 1000.0;
            const bool row_scaled = detail::constraint_row_scaling_active(config);
            for (int k = 0; k <= N; ++k) {
                const auto& iter = traj[k];
                const auto& prob = problem_[k];
                auto& l = linearization_[k];
                const bool is_terminal = (k == N);

                if constexpr (detail::model_nc_box_v<Model> > 0) {
                    for (int i = 0; i < NC; ++i) {
                        const ConstraintRowMeta meta = detail::constraint_row_meta<Model>(i);
                        if (meta.kind == ConstraintRowKind::BOX_STATE) {
                            const double c = detail::effective_box_coeff(meta, i, prob, row_scaled);
                            l.Q(meta.index, meta.index) += rho * (c * c);
                            l.q(meta.index) += rho * c * iter.g_val(i);
                        } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                            if (!is_terminal) {
                                const double c
                                    = detail::effective_box_coeff(meta, i, prob, row_scaled);
                                l.R(meta.index, meta.index) += rho * (c * c);
                                l.r(meta.index) += rho * c * iter.g_val(i);
                            }
                        }
                    }
                } else {
                    (void)prob;
                    (void)row_scaled;
                    (void)is_terminal;
                }

                if constexpr (LinStage::NC_GEN > 0) {
                    MSVec<double, LinStage::NC_GEN> g_gen;
                    if constexpr (detail::model_nc_box_v<Model> == 0) {
                        g_gen = iter.g_val;
                    } else {
                        for (int i = 0; i < NC; ++i) {
                            const ConstraintRowMeta meta = detail::constraint_row_meta<Model>(i);
                            if (meta.kind == ConstraintRowKind::GENERAL) {
                                g_gen(meta.index) = iter.g_val(i);
                            }
                        }
                    }
                    l.Q.noalias() += rho * l.C.transpose() * l.C;
                    l.R.noalias() += rho * l.D.transpose() * l.D;
                    l.H.noalias() += rho * l.D.transpose() * l.C;
                    l.q.noalias() += rho * l.C.transpose() * g_gen;
                    l.r.noalias() += rho * l.D.transpose() * g_gen;
                }
            }

            const LinearSolveResult linear_result
                = linear_solver->solve(traj, problem_.stages, linearization_, dir_main_, N,
                    context_.solve.mu, context_.solve.reg, config.inertia_strategy, config);
            record_linear_solver_diagnostics_(linear_result);
            if (!linear_result.ok) {
                break;
            }

            double alpha = 1.0;
            for (int k = 0; k <= N; ++k) {
                for (int i = 0; i < NC; ++i) {
                    double s = traj[k].s(i);
                    double ds = dir_main_[k].ds(i);
                    double lam = traj[k].lam(i);
                    double dlam = dir_main_[k].dlam(i);
                    if (ds < 0) {
                        alpha = std::min(alpha, -config.restoration_alpha * s / ds);
                    }
                    if (dlam < 0) {
                        alpha = std::min(alpha, -config.restoration_alpha * lam / dlam);
                    }

                    if (detail::active_l1_soft_constraint<Model>(problem_[k], i, config)) {
                        const double w = problem_[k].l1_weight(i);
                        const double soft_s = traj[k].soft_s(i);
                        const double dsoft_s = dir_main_[k].dsoft_s(i);
                        if (dsoft_s < 0) {
                            alpha = std::min(alpha, -config.restoration_alpha * soft_s / dsoft_s);
                        }

                        const double dsoft_dual
                            = detail::l1_soft_dual_direction<Model>(dir_main_[k], problem_[k], i);
                        if (dsoft_dual < 0) {
                            const double gap
                                = detail::l1_soft_dual_gap<Model>(traj[k], problem_[k], i)
                                - detail::l1_soft_dual_floor(w, config);
                            if (gap <= 0.0) {
                                alpha = 0.0;
                            } else {
                                alpha = std::min(
                                    alpha, config.restoration_alpha * gap / (-dsoft_dual));
                            }
                        }
                    }
                }
            }

            if (alpha < 1e-4) {
                break;
            }

            for (int k = 0; k <= N; ++k) {
                traj[k].x += alpha * dir_main_[k].dx;
                if (k < N) {
                    traj[k].u += alpha * dir_main_[k].du;
                } else {
                    traj[k].u.setZero();
                }
                traj[k].s += alpha * dir_main_[k].ds;
                traj[k].lam += alpha * dir_main_[k].dlam;
                traj[k].soft_s += alpha * dir_main_[k].dsoft_s;
            }
            success = true;
        }

        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < NC; ++i) {
                if (traj[k].s(i) < detail::barrier_floor(config)) {
                    traj[k].s(i) = detail::barrier_floor(config);
                }

                if (detail::active_l1_soft_constraint<Model>(problem_[k], i, config)) {
                    (void)project_l1_soft_pair_to_central_path_(traj[k], problem_[k], i, saved_mu);
                } else {
                    const double lam_min = saved_mu / traj[k].s(i);
                    traj[k].lam(i) = std::max(traj[k].lam(i), lam_min);
                }
            }
        }

        context_.solve.mu = saved_mu;
        context_.solve.reg = saved_reg;

        refresh_trajectory_model();
        const double violation_after = compute_max_violation(traj);
        const double feasible_bound = config.tol_con * config.feasible_tol_scale;
        const double required_violation
            = config.restoration_sufficient_decrease_factor * violation_before;

        const bool restored = success && MatOps::is_finite_scalar(violation_after)
            && (violation_after <= feasible_bound || violation_after <= required_violation);
        if (restored) {
            context_.info.restoration_success_count++;
        }
        return restored;
    }

    bool project_l1_soft_pair_to_central_path_(
        IterStage& iter, const ProbStage& prob, int i, double mu) const
    {
        const double barrier_floor
            = std::max(config.min_barrier_slack, std::numeric_limits<double>::epsilon());
        const double w = prob.l1_weight(i);
        const double soft_dual_floor = detail::l1_soft_dual_floor(w, config);

        if (detail::active_l2_soft_constraint<Model>(prob, i)) {
            if (iter.s(i) < barrier_floor) {
                iter.s(i) = barrier_floor;
            }
            const double lam_min = mu / iter.s(i);
            iter.lam(i) = std::max(iter.lam(i), lam_min);
            iter.soft_s(i)
                = detail::l1_soft_slack_from_dual<Model>(prob, i, iter.lam(i), mu, config);

            double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
            if (soft_dual < soft_dual_floor) {
                const double min_soft_s = (iter.lam(i) + soft_dual_floor - w) / prob.l2_weight(i);
                iter.soft_s(i) = std::max(iter.soft_s(i), min_soft_s);
                soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
            }

            return MatOps::is_finite_scalar(iter.s(i)) && MatOps::is_finite_scalar(iter.lam(i))
                && MatOps::is_finite_scalar(iter.soft_s(i)) && iter.s(i) > 0.0 && iter.lam(i) > 0.0
                && soft_dual >= soft_dual_floor;
        }

        const double lam_max = w - soft_dual_floor;
        if (!MatOps::is_finite_scalar(lam_max) || lam_max <= barrier_floor) {
            return false;
        }

        const double min_s_for_box = mu / lam_max;
        if (iter.s(i) < min_s_for_box) {
            iter.s(i) = min_s_for_box;
        }
        const double lam_min = mu / iter.s(i);
        iter.lam(i) = std::clamp(iter.lam(i), lam_min, lam_max);

        const double soft_dual = std::max(soft_dual_floor, w - iter.lam(i));
        iter.soft_s(i) = std::max(config.min_barrier_slack, mu / soft_dual);

        return MatOps::is_finite_scalar(iter.s(i)) && MatOps::is_finite_scalar(iter.lam(i))
            && MatOps::is_finite_scalar(iter.soft_s(i)) && iter.s(i) > 0.0 && iter.lam(i) > 0.0
            && (w - iter.lam(i)) >= soft_dual_floor;
    }

public:
    SolverStatus solve()
    {
        if (!begin_solve_()) {
            return SolverStatus::INVALID_INPUT;
        }
        SolverStatus loop_exit_status = run_solve_loop_();
        return postsolve(loop_exit_status);
    }

private:
    void begin_callback_invocation_()
    {
        callback_contract_violated_ = false;
        callback_active_ = true;
    }

    void end_callback_invocation_() { callback_active_ = false; }

    bool begin_solve_()
    {
        if (reject_callback_structural_mutation_()) {
            context_.info.reset();
            record_terminal_info_(SolverStatus::INVALID_INPUT, SolverStatus::INVALID_INPUT);
            return false;
        }

        rebuild_solver_components_if_dirty_();
        alpha_log_.clear();
        context_.reset_solve();
        context_.solve.current_iter = 0;

        if (!build_state_.plan.constraint_scaling_plan_valid
            || !build_state_.plan.objective_scaling_plan_valid
            || !build_state_.plan.problem_scaling_plan_valid) {
            context_.reset_solve();
            record_terminal_info_(SolverStatus::INVALID_INPUT, SolverStatus::INVALID_INPUT);
            return false;
        }

        const ApiStatus callback_status = invoke_model_update_callback_();
        if (callback_status != ApiStatus::OK) {
            context_.info.reset();
            record_terminal_info_(SolverStatus::INVALID_INPUT, SolverStatus::INVALID_INPUT);
            return false;
        }

        presolve();
        return true;
    }

    ApiStatus invoke_model_update_callback_()
    {
        if (!model_update_callback_) {
            return ApiStatus::OK;
        }

        invalidate_active_model_cache_();
        begin_callback_invocation_();
        const ApiStatus status = model_update_callback_(*this, model_update_callback_user_);
        end_callback_invocation_();
        invalidate_active_model_cache_();
        if (status != ApiStatus::OK) {
            return status;
        }
        if (callback_contract_violated_) {
            return ApiStatus::InvalidArgument;
        }
        if (build_state_.dirty) {
            return ApiStatus::InvalidArgument;
        }
        return ApiStatus::OK;
    }

    bool reject_callback_structural_mutation_()
    {
        if (!callback_active_) {
            return false;
        }
        callback_contract_violated_ = true;
        return true;
    }

    void reset_residual_stagnation_monitor_()
    {
        context_.termination.residual_stagnation_monitor.reset();
    }

    IterationResult check_residual_stagnation_(
        const StepResidualSummary& residuals, double max_dual_inf)
    {
        IterationResult result;
        const detail::ResidualStagnationConfigView monitor_config {
            config.enable_residual_stagnation_detection,
            detail::TerminationKernel::uses_fixed_iteration_profile(config),
            model_update_callback_ != nullptr,
            config.residual_stagnation_min_iters,
            config.residual_stagnation_window,
            config.residual_stagnation_rel_tol,
            config.residual_stagnation_abs_tol,
            config.tol_con,
            config.tol_dual,
            config.tol_mu,
            config.feasible_tol_scale,
            config.line_search_type != LineSearchType::NONE,
        };
        const double last_accepted_alpha
            = (config.line_search_type != LineSearchType::NONE && context_.solve.current_iter > 1
                  && !context_.globalization.recovered)
            ? context_.globalization.accepted_alpha
            : 0.0;
        const detail::ResidualStagnationSample sample {
            residuals.max_unscaled_primal_inf,
            raw_objective_quantity_(max_dual_inf),
            raw_objective_quantity_(residuals.max_complementarity_gap),
            raw_barrier_mu_(context_.solve.mu),
            context_.solve.current_iter,
            compute_penalized_objective_cost_(trajectory.active()),
            last_accepted_alpha,
            true,
        };
        const detail::ResidualStagnationResult monitor_result
            = context_.termination.residual_stagnation_monitor.update(sample, monitor_config);
        result.status = monitor_result.status;
        result.reason = monitor_result.reason;
        return result;
    }

    LoopExitDecision should_exit_after_step_result_(
        const IterationResult& step_result, int iter) const
    {
#if MINISOLVER_LOG_LEVEL < MLOG_LEVEL_INFO
        (void)iter;
#endif
        LoopExitDecision decision;
        const SolverStatus step_stat = step_result.status;

        if (step_stat == SolverStatus::NUMERICAL_ERROR
            || step_stat == SolverStatus::LINEAR_SOLVE_FAILED
            || step_stat == SolverStatus::STEP_TOO_SMALL
            || step_stat == SolverStatus::INSUFFICIENT_PROGRESS
            || step_stat == SolverStatus::RESTORATION_FAILED
            || step_stat == SolverStatus::INVALID_INPUT) {
            decision.should_exit = true;
            decision.status = step_stat;
            decision.reason = (step_result.reason == TerminationReason::NONE)
                ? reason_for_loop_status_(step_stat)
                : step_result.reason;
            return decision;
        }

        if (detail::TerminationKernel::uses_fixed_iteration_profile(config)) {
            decision.should_exit = true;
            decision.reason = TerminationReason::FIXED_ITERATION;
            return decision;
        }

        if (step_stat == SolverStatus::OPTIMAL) {
            decision.should_exit = true;
            decision.status = SolverStatus::OPTIMAL;
            decision.reason = (step_result.reason == TerminationReason::NONE)
                ? TerminationReason::CONVERGED
                : step_result.reason;
            if (config.print_level >= PrintLevel::INFO) {
                MLOG_INFO("Converged in " << iter + 1 << " iterations.");
            }
            return decision;
        }

        if (step_stat == SolverStatus::FEASIBLE || step_stat == SolverStatus::INFEASIBLE) {
            decision.should_exit = true;
            decision.status = step_stat;
            decision.reason = (step_result.reason == TerminationReason::NONE)
                ? reason_for_loop_status_(step_stat)
                : step_result.reason;
            return decision;
        }

        return decision;
    }

    LoopExitDecision should_exit_for_cost_stagnation_(double& last_cost, double& last_mu)
    {
        LoopExitDecision decision;
        if (model_update_callback_ != nullptr) {
            return decision;
        }

        double current_cost = compute_objective_cost_(trajectory.active());

        if (should_stop_for_cost_stagnation_(current_cost, last_cost, last_mu)) {
            if (config.print_level >= PrintLevel::INFO) {
                MLOG_INFO("Cost Stagnation detected. Stopping early.");
            }
            decision.should_exit = true;
            decision.status = SolverStatus::INSUFFICIENT_PROGRESS;
            decision.reason = TerminationReason::COST_STAGNATION;
            decision.cost_stagnated = true;
            return decision;
        }

        last_cost = current_cost;
        last_mu = context_.solve.mu;
        return decision;
    }

    LoopExitDecision decide_loop_exit_after_iteration_(
        const IterationResult& step_result, int iter, double& last_cost, double& last_mu)
    {
        LoopExitDecision decision = should_exit_after_step_result_(step_result, iter);
        if (decision.should_exit) {
            return decision;
        }
        return should_exit_for_cost_stagnation_(last_cost, last_mu);
    }

    void commit_loop_exit_decision_(
        const LoopExitDecision& decision, SolverStatus& status, TerminationReason& reason)
    {
        status = decision.status;
        reason = decision.reason;
        context_.termination.loop_exit_status = decision.status;
        context_.termination.cost_stagnated = decision.cost_stagnated;
    }

    SolverStatus run_solve_loop_()
    {
        SolverStatus loop_exit_status = SolverStatus::MAX_ITER;
        TerminationReason loop_exit_reason = TerminationReason::MAX_ITERATIONS;
        double last_cost = 1e30;
        double last_mu = context_.solve.mu;

        for (int iter = 0; iter < config.max_iters; ++iter) {
            timer.start("Total Step");
            IterationResult step_result = execute_solve_iteration_();
            timer.stop();

            LoopExitDecision exit_decision
                = decide_loop_exit_after_iteration_(step_result, iter, last_cost, last_mu);
            if (exit_decision.should_exit) {
                commit_loop_exit_decision_(exit_decision, loop_exit_status, loop_exit_reason);
                break;
            }
        }

        context_.termination.loop_exit_status = loop_exit_status;
        context_.info.loop_status = loop_exit_status;
        context_.info.termination_reason = loop_exit_reason;
        context_.info.iterations = context_.solve.current_iter;
        return loop_exit_status;
    }

    IterationResult execute_solve_iteration_()
    {
        IterationResult result;
        context_.solve.current_iter++;
        const ApiStatus callback_status = invoke_model_update_callback_();
        if (callback_status != ApiStatus::OK) {
            result.status = SolverStatus::INVALID_INPUT;
            return result;
        }

        auto& traj = trajectory.active();

        StepResidualSummary residuals = evaluate_derivatives_phase_(traj);
        const SolverStatus primal_feasible_status
            = check_acceptable_nmpc_primal_from_residuals_(residuals);
        if (primal_feasible_status != SolverStatus::UNSOLVED) {
            result.status = primal_feasible_status;
            result.reason = TerminationReason::PRIMAL_FEASIBLE;
            return result;
        }

        update_barrier_for_step_(residuals);

        DirectionResult direction = compute_search_direction_(traj);
        record_iteration_info_(residuals, direction.max_dual_inf);
        if (direction.status != SolverStatus::UNSOLVED) {
            result.status = direction.status;
            return result;
        }
        double max_dual_inf = direction.max_dual_inf;

        if (context_.solve.current_iter > 1 && check_convergence(residuals, max_dual_inf)) {
            result.status = SolverStatus::OPTIMAL;
            return result;
        }

        result = check_residual_stagnation_(residuals, max_dual_inf);
        if (result.status != SolverStatus::UNSOLVED) {
            return result;
        }

        GlobalizationResult globalization
            = globalize_step_(residuals.barrier_mu, residuals.max_unscaled_primal_inf);
        if (globalization.status != SolverStatus::UNSOLVED) {
            result.status = globalization.status;
            return result;
        }

        const SolverStatus acceptable_status = check_acceptable_nmpc_primal_after_accepted_step_();
        if (acceptable_status != SolverStatus::UNSOLVED) {
            result.status = acceptable_status;
            return result;
        }

        update_metrics_after_globalization_(max_dual_inf);
        return result;
    }

    // ============================================================
    // [Phase 1] Presolve: Preparation
    // ============================================================
    void reset_solve_runtime_state_(bool can_reuse_primal_dual)
    {
        const double previous_mu = context_.solve.mu;
        const double previous_reg = context_.solve.reg;

        timer.enabled = config.enable_profiling;
        if (line_search) {
            line_search->reset();
        }

        const double next_mu
            = detail::WarmStartKernel::select_barrier_mu<Model>(config, trajectory.active(),
                problem_.stages, N, previous_mu, can_reuse_primal_dual, active_objective_scale_());
        const double next_reg
            = detail::WarmStartKernel::select_regularization(config, previous_reg);
        context_.reset_algorithmic(next_mu, next_reg);
        context_.solve.primal_dual_reused_this_solve = can_reuse_primal_dual;
    }

    bool should_initialize_primal_dual_() const
    {
        return detail::InitializationKernel::should_initialize_primal_dual(
            config, has_valid_primal_dual_guess(trajectory.active()));
    }

    void refresh_soft_constraint_weights_for_active_()
    {
        for (int k = 0; k <= N; ++k) {
            detail::refresh_soft_constraint_weights<Model>(
                problem_[k], problem_.objective_scale, config);
        }
    }

    void rescale_primal_dual_for_new_scaling_(double previous_objective_scale,
        const std::array<MSVec<double, NC>, MAX_N + 1>& previous_row_scales)
    {
        auto& traj = trajectory.active();
        const double current_objective_scale = problem_.objective_scale;
        context_.solve.mu *= current_objective_scale / previous_objective_scale;

        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < NC; ++i) {
                const double previous_row_scale
                    = previous_row_scales[static_cast<std::size_t>(k)](i);
                const double current_row_scale = problem_[k].constraint_row_scale(i);
                const double primal_scale = current_row_scale / previous_row_scale;
                const double dual_scale = (current_objective_scale * previous_row_scale)
                    / (previous_objective_scale * current_row_scale);
                traj[k].s(i) *= primal_scale;
                traj[k].soft_s(i) *= primal_scale;
                traj[k].lam(i) *= dual_scale;
            }
        }
    }

    void evaluate_presolve_model_()
    {
        const double previous_objective_scale = problem_.objective_scale;
        std::array<MSVec<double, NC>, MAX_N + 1> previous_row_scales;
        for (int k = 0; k <= N; ++k) {
            previous_row_scales[static_cast<std::size_t>(k)] = problem_[k].constraint_row_scale;
        }

        auto& traj = trajectory.active();
        detail::evaluate_trajectory_and_refresh_scaling<Model>(
            traj, problem_, linearization_, N, config, true);
        active_values_fresh_ = true;
        active_linearization_fresh_ = true;
        rescale_primal_dual_for_new_scaling_(previous_objective_scale, previous_row_scales);
        scaling_transition_pending_ = false;
    }

    void initialize_primal_dual_from_model_(bool model_is_current)
    {
        auto& traj = trajectory.active();
        if (!model_is_current) {
            evaluate_presolve_model_();
        }
        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < NC; ++i) {
                detail::InitializationKernel::initialize_constraint_primal_dual<Model>(
                    traj[k], problem_[k], i, context_.solve.mu, config, problem_.objective_scale);
            }
        }
    }

    void presolve()
    {
        invalidate_active_model_cache_();
        const bool model_is_current = detail::objective_scaling_active(config)
            || detail::constraint_row_scaling_active(config) || scaling_transition_pending_;
        if (model_is_current) {
            evaluate_presolve_model_();
        } else {
            refresh_soft_constraint_weights_for_active_();
        }
        const bool initialize_primal_dual = should_initialize_primal_dual_();

        reset_solve_runtime_state_(!initialize_primal_dual);

        if (initialize_primal_dual) {
            initialize_primal_dual_from_model_(model_is_current);
        }

        print_iteration_log(0.0, true);
        timer.reset();
    }

    // ============================================================
    // [Phase 3] Postsolve: Finalization & Verdict
    // ============================================================
    PostsolveResiduals refresh_postsolve_residuals_(TrajArray& traj)
    {
        PostsolveResiduals residuals;
        residuals.barrier_mu = context_.solve.mu;
        const double mu_eval = residuals.barrier_mu;
        residuals.max_dual_inf = std::numeric_limits<double>::infinity();

        refresh_active_model_for_current_iterate_(traj);

        if (!MatOps::is_finite_scalar(problem_.objective_scale)) {
            residuals.residuals_ok = false;
            return residuals;
        }

        for (int k = 0; k <= N; ++k) {
            const auto& iter = traj[k];
            const auto& prob = problem_[k];
            const auto& lin = linearization_[k];
            if (!MatOps::is_finite_scalar(iter.cost)
                || !MatOps::is_finite_scalar(iter.cost_unscaled)
                || !MatOps::all_finite(iter.f_resid) || !MatOps::all_finite(iter.g_val)
                || !MatOps::all_finite(iter.g_true) || !MatOps::all_finite(iter.g_unscaled)
                || !MatOps::all_finite(iter.s) || !MatOps::all_finite(iter.lam)
                || !MatOps::all_finite(iter.soft_s)
                || !MatOps::all_finite(prob.constraint_row_scale) || !MatOps::all_finite(lin.q)
                || !MatOps::all_finite(lin.r) || !MatOps::all_finite(lin.Q)
                || !MatOps::all_finite(lin.R) || !MatOps::all_finite(lin.H)
                || !MatOps::all_finite(lin.A) || !MatOps::all_finite(lin.B)
                || !MatOps::all_finite(lin.C) || !MatOps::all_finite(lin.D)) {
                residuals.residuals_ok = false;
                return residuals;
            }

            for (int i = 0; i < NC; ++i) {
                double comp = std::abs(iter.s(i) * iter.lam(i) - mu_eval);
                const double gap = iter.s(i) * iter.lam(i);
                if (comp > residuals.max_barrier_complementarity_residual) {
                    residuals.max_barrier_complementarity_residual = comp;
                }
                if (std::abs(gap) > residuals.max_complementarity_gap) {
                    residuals.max_complementarity_gap = std::abs(gap);
                }

                if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    const double soft_s = iter.soft_s(i);
                    const double soft_dual = detail::l1_soft_dual_gap<Model>(iter, prob, i);
                    const double soft_gap = soft_s * soft_dual;
                    double comp_soft = std::abs(soft_s * soft_dual - mu_eval);
                    if (comp_soft > residuals.max_barrier_complementarity_residual) {
                        residuals.max_barrier_complementarity_residual = comp_soft;
                    }
                    if (std::abs(soft_gap) > residuals.max_complementarity_gap) {
                        residuals.max_complementarity_gap = std::abs(soft_gap);
                    }
                }
            }
        }

        residuals.max_primal_inf = compute_max_violation(traj);
        residuals.max_unscaled_primal_inf = compute_unscaled_max_violation(traj);
        return residuals;
    }

    void evaluate_postsolve_dual_residual_(PostsolveResiduals& residuals)
    {
        const detail::DualResidualResult dual_residual
            = compute_dual_infeasibility_(trajectory.active());
        residuals.linear_ok = dual_residual.ok;
        residuals.max_dual_inf = dual_residual.inf_norm;
    }

    bool postsolve_residual_metrics_finite_(const PostsolveResiduals& residuals) const
    {
        return MatOps::is_finite_scalar(residuals.barrier_mu)
            && MatOps::is_finite_scalar(residuals.max_primal_inf)
            && MatOps::is_finite_scalar(residuals.max_unscaled_primal_inf)
            && MatOps::is_finite_scalar(residuals.max_dual_inf)
            && MatOps::is_finite_scalar(residuals.max_barrier_complementarity_residual)
            && MatOps::is_finite_scalar(residuals.max_complementarity_gap);
    }

    SolverStatus classify_postsolve_solution_quality_(const PostsolveResiduals& residuals)
    {
        detail::TerminationSnapshot snapshot;
        snapshot.linear_ok = residuals.linear_ok;
        snapshot.primal_inf = residuals.max_unscaled_primal_inf;
        snapshot.dual_inf = raw_objective_quantity_(residuals.max_dual_inf);
        snapshot.complementarity_inf = raw_objective_quantity_(residuals.max_complementarity_gap);
        snapshot.barrier_centrality_inf
            = raw_objective_quantity_(residuals.max_barrier_complementarity_residual);
        snapshot.mu = raw_barrier_mu_(residuals.barrier_mu);

        const SolverStatus quality_status
            = detail::TerminationKernel::classify_solution_quality(config, snapshot);
        if (quality_status == SolverStatus::OPTIMAL) {
            return SolverStatus::OPTIMAL;
        }
        if (quality_status == SolverStatus::FEASIBLE) {
#if MINISOLVER_LOG_LEVEL >= MLOG_LEVEL_INFO
            if (config.print_level >= PrintLevel::INFO) {
                const double feasible_bound = config.tol_con * config.feasible_tol_scale;
                MLOG_INFO("Result: FEASIBLE (Viol: " << residuals.max_primal_inf
                                                     << " <= " << feasible_bound << ")");
            }
#endif
            return SolverStatus::FEASIBLE;
        }
        return SolverStatus::UNSOLVED;
    }

    SolverStatus classify_postsolve_failure_(SolverStatus loop_status) const
    {
        switch (loop_status) {
        case SolverStatus::MAX_ITER:
        case SolverStatus::STEP_TOO_SMALL:
        case SolverStatus::INSUFFICIENT_PROGRESS:
        case SolverStatus::RESTORATION_FAILED:
        case SolverStatus::INVALID_INPUT:
            return loop_status;
        case SolverStatus::UNSOLVED:
            return SolverStatus::MAX_ITER;
        case SolverStatus::OPTIMAL:
        case SolverStatus::FEASIBLE:
            return SolverStatus::INFEASIBLE;
        case SolverStatus::INFEASIBLE:
        case SolverStatus::LINEAR_SOLVE_FAILED:
        case SolverStatus::NUMERICAL_ERROR:
            return loop_status;
        default:
            return SolverStatus::NUMERICAL_ERROR;
        }
    }

    SolverStatus postsolve(SolverStatus loop_status)
    {
        if (loop_status == SolverStatus::NUMERICAL_ERROR
            || loop_status == SolverStatus::LINEAR_SOLVE_FAILED
            || loop_status == SolverStatus::INVALID_INPUT) {
            record_terminal_info_(loop_status, loop_status);
            return loop_status;
        }
        if (config.print_level >= PrintLevel::INFO) {
            if (loop_status == SolverStatus::MAX_ITER || loop_status == SolverStatus::UNSOLVED) {
                MLOG_INFO("Max iterations reached.");
            } else if (loop_status == SolverStatus::INSUFFICIENT_PROGRESS) {
                MLOG_INFO("Insufficient progress.");
            } else if (loop_status == SolverStatus::RESTORATION_FAILED) {
                MLOG_INFO("Feasibility restoration failed.");
            } else if (loop_status == SolverStatus::STEP_TOO_SMALL) {
                MLOG_INFO("Step size became too small.");
            }
        }
        auto& traj = trajectory.active();
        PostsolveResiduals residuals = refresh_postsolve_residuals_(traj);
        if (!residuals.residuals_ok) {
            record_postsolve_info_(SolverStatus::NUMERICAL_ERROR, loop_status,
                TerminationReason::NUMERICAL_ERROR, residuals);
            return SolverStatus::NUMERICAL_ERROR;
        }

        evaluate_postsolve_dual_residual_(residuals);
        if (!postsolve_residual_metrics_finite_(residuals)) {
            record_postsolve_info_(SolverStatus::NUMERICAL_ERROR, loop_status,
                TerminationReason::NUMERICAL_ERROR, residuals);
            return SolverStatus::NUMERICAL_ERROR;
        }

        SolverStatus quality_status = classify_postsolve_solution_quality_(residuals);
        if (quality_status == SolverStatus::OPTIMAL || quality_status == SolverStatus::FEASIBLE) {
            TerminationReason reason = context_.info.termination_reason;
            if (reason == TerminationReason::NONE) {
                reason = (quality_status == SolverStatus::OPTIMAL)
                    ? TerminationReason::CONVERGED
                    : TerminationReason::PRIMAL_FEASIBLE;
            }
            record_postsolve_info_(quality_status, loop_status, reason, residuals);
            return quality_status;
        }

        const SolverStatus final_status = classify_postsolve_failure_(loop_status);
        TerminationReason final_reason = context_.info.termination_reason;
        if (final_status == SolverStatus::INFEASIBLE) {
            final_reason = TerminationReason::POSTSOLVE_INFEASIBLE;
        } else if (final_reason == TerminationReason::NONE) {
            final_reason = reason_for_loop_status_(final_status);
        }
        record_postsolve_info_(final_status, loop_status, final_reason, residuals);
#if MINISOLVER_LOG_LEVEL >= MLOG_LEVEL_WARN
        if (config.print_level >= PrintLevel::WARN) {
            const double feasible_bound = config.tol_con * config.feasible_tol_scale;
            MLOG_WARN("Result: " << status_to_string(final_status) << " (Viol: "
                                 << residuals.max_primal_inf << " > " << feasible_bound << ")");
        }
#endif
        return final_status;
    }

private:
    void apply_slack_reset_(TrajArray& traj)
    {
        for (int k = 0; k <= N; ++k) {
            auto& iter = traj[k];
            const auto& prob = problem_[k];
            for (int i = 0; i < NC; ++i) {
                double min_s = std::abs(iter.g_val(i)) + std::sqrt(context_.solve.mu);
                if (iter.s(i) < min_s) {
                    iter.s(i) = min_s;
                    iter.lam(i) = std::max(iter.lam(i), context_.solve.mu / iter.s(i));

                    if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                        (void)project_l1_soft_pair_to_central_path_(
                            iter, prob, i, context_.solve.mu);
                    }
                }
            }
        }
    }

    static void accumulate_max_violation_(double value, double& max_viol)
    {
        if (!std::isfinite(value)) {
            max_viol = std::numeric_limits<double>::infinity();
            return;
        }
        if (value > max_viol) {
            max_viol = value;
        }
    }

    double compute_max_violation(const TrajArray& traj) const
    {
        double max_viol = 0.0;
        for (int k = 0; k <= N; ++k) {
            const auto& iter = traj[k];
            const auto& prob = problem_[k];

            for (int i = 0; i < NC; ++i) {
                double viol = 0.0;
                const double g_true = detail::true_constraint_value<Model>(iter, i);
                if (detail::hard_constraint_row<Model>(i)) {
                    viol = std::abs(g_true + iter.s(i));
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    viol = std::abs(g_true + iter.s(i) - iter.soft_s(i));
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    viol = std::abs(g_true + iter.s(i) - iter.lam(i) / w);
                }
                accumulate_max_violation_(viol, max_viol);
            }

            if (k < N) {
                for (int j = 0; j < NX; ++j) {
                    double defect = std::abs(traj[k + 1].x(j) - iter.f_resid(j));
                    accumulate_max_violation_(defect, max_viol);
                }
            }
        }
        return max_viol;
    }

    double compute_unscaled_max_violation(const TrajArray& traj) const
    {
        if (!detail::constraint_row_scaling_active(config)) {
            return compute_max_violation(traj);
        }

        double max_viol = 0.0;
        for (int k = 0; k <= N; ++k) {
            const auto& iter = traj[k];
            const auto& prob = problem_[k];

            for (int i = 0; i < NC; ++i) {
                const double scale = detail::active_constraint_row_scale(prob, config, i);
                const double inv_scale = (scale != 0.0) ? (1.0 / scale) : 1.0;

                const double g_raw = detail::unscaled_true_constraint_value<Model>(iter, i, config);
                double viol = 0.0;
                if (detail::hard_constraint_row<Model>(i)) {
                    viol = std::abs(g_raw + iter.s(i) * inv_scale);
                } else if (detail::active_l1_soft_constraint<Model>(prob, i, config)) {
                    viol = std::abs(g_raw + iter.s(i) * inv_scale - iter.soft_s(i) * inv_scale);
                } else {
                    const double w = detail::effective_l2_soft_weight<Model>(prob, i, config);
                    viol = std::abs(g_raw + (iter.s(i) - iter.lam(i) / w) * inv_scale);
                }
                accumulate_max_violation_(viol, max_viol);
            }

            if (k < N) {
                for (int j = 0; j < NX; ++j) {
                    double defect = std::abs(traj[k + 1].x(j) - iter.f_resid(j));
                    accumulate_max_violation_(defect, max_viol);
                }
            }
        }
        return max_viol;
    }

    SolverPlanInfo make_solver_plan_info_() const
    {
        SolverPlanInfo info;
        info.backend = config.backend;
        info.line_search_type = config.line_search_type;
        info.integrator = config.integrator;
        info.constraint_scaling = config.constraint_scaling;
        info.objective_scaling = config.objective_scaling;
        info.problem_scaling = config.problem_scaling;
        info.fused_riccati_integrator_compatible
            = detail::generated_integrator_matches<Model>(config.integrator);
        info.constraint_scaling_plan_valid = detail::constraint_scaling_plan_valid(config);
        info.constraint_scaling_active
            = info.constraint_scaling_plan_valid && detail::constraint_row_scaling_active(config);
        info.objective_scaling_plan_valid = detail::objective_scaling_plan_valid(config);
        info.objective_scaling_active
            = info.objective_scaling_plan_valid && detail::objective_scaling_active(config);
        info.problem_scaling_plan_valid = detail::problem_scaling_plan_valid(config);
        info.problem_scaling_active
            = info.problem_scaling_plan_valid && detail::problem_scaling_active(config);
        info.linear_solver_ready = static_cast<bool>(linear_solver);
        info.line_search_ready = static_cast<bool>(line_search);
        return info;
    }

    void warn_if_solver_plan_degraded_(const SolverPlanInfo& info) const
    {
        if (!info.constraint_scaling_plan_valid) {
            MLOG_WARN("Constraint row scaling requires finite positive scale bounds.");
        }
        if (!info.objective_scaling_plan_valid) {
            MLOG_WARN("Objective scaling requires a supported method and finite positive bounds.");
        }
        if (!info.problem_scaling_plan_valid) {
            MLOG_WARN(
                "Problem-level scaling requires a supported method and finite positive bounds.");
        }
        if constexpr (detail::has_generated_integrator_v<Model>) {
            if (!info.fused_riccati_integrator_compatible) {
                MLOG_WARN("Model was generated for "
                    << static_cast<int>(Model::generated_integrator) << " but config.integrator is "
                    << static_cast<int>(config.integrator)
                    << ". Fused Riccati kernel will be skipped.");
            }
        }
    }

    void rebuild_solver_components_if_dirty_()
    {
        if (!build_state_.dirty && linear_solver && line_search) {
            return;
        }

        if (!linear_solver) {
            linear_solver = std::make_unique<RiccatiSolver<Model, MAX_N>>();
        }

        if (!no_line_search_) {
            no_line_search_ = std::make_unique<NoLineSearch<Model, MAX_N>>();
        }
        if (!merit_line_search_) {
            merit_line_search_ = std::make_unique<MeritLineSearch<Model, MAX_N>>();
        }
        if (!filter_line_search_) {
            filter_line_search_ = std::make_unique<FilterLineSearch<Model, MAX_N>>();
        }

        const bool line_search_changed
            = !line_search || build_state_.plan.line_search_type != config.line_search_type;
        if (config.line_search_type == LineSearchType::NONE) {
            line_search = no_line_search_.get();
        } else if (config.line_search_type == LineSearchType::MERIT) {
            line_search = merit_line_search_.get();
        } else {
            line_search = filter_line_search_.get();
        }
        if (line_search_changed && line_search) {
            line_search->reset();
        }

        build_state_.plan = make_solver_plan_info_();
        warn_if_solver_plan_degraded_(build_state_.plan);
        build_state_.dirty = false;
    }

    static int validate_horizon_or_throw_(int horizon)
    {
        if (horizon < 0 || horizon > MAX_N) {
            detail::reject_invalid_argument("MiniSolver horizon outside [0, MAX_N]");
        }
        return horizon;
    }

    // Components
    std::unique_ptr<RiccatiSolver<Model, MAX_N>> linear_solver;
    std::unique_ptr<NoLineSearch<Model, MAX_N>> no_line_search_;
    std::unique_ptr<MeritLineSearch<Model, MAX_N>> merit_line_search_;
    std::unique_ptr<FilterLineSearch<Model, MAX_N>> filter_line_search_;
    LineSearchStrategy<Model, MAX_N>* line_search = nullptr;

    std::vector<double> alpha_log_;

    ModelUpdateCallback model_update_callback_ = nullptr;
    void* model_update_callback_user_ = nullptr;
    bool callback_active_ = false;
    bool callback_contract_violated_ = false;
    bool scaling_transition_pending_ = false;
    bool active_values_fresh_ = false;
    bool active_linearization_fresh_ = false;

    SolverContext context_;

    // Four orthogonal zero-malloc buffers
    using AffSlackDualArray = std::array<AffineSlackDual<double, NC>, MAX_N + 1>;
    TrajectoryType trajectory;
    ProblemDataType problem_;
    LinArray linearization_ {};
    DirArray dir_main_ {};
    AffSlackDualArray aff_slack_dual_ {};
    DirArray dir_soc_ {};

    int N;

    SolverTimer timer;

    SolverConfig config;
    SolverBuildState build_state_;
};

} // namespace minisolver
