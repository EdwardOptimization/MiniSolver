#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

// Assumes CarModel is generated in examples/01_car_tutorial/generated/
#include "../../examples/01_car_tutorial/generated/car_model.h"
#include "benchmark_build_info.h"
#include "fusedmidpointimplicitregressionmodel.h"
#include "minisolver/solver/solver.h"

using namespace minisolver;

enum class ScenarioKind {
    SINGLE_FRAME_CAR,
    CLOSED_LOOP_OBSTACLE,
    SCALED_SOFT_CORRIDOR,
    IMPLICIT_GL2_CHAIN,
};

// Badly-scaled 2D point-mass corridor model exercising pure-L1 and mixed-L1+L2
// soft constraints together with OBJECTIVE_CONSTRAINT_SCALING.
struct ScaledSoftCorridorModel {
    static constexpr int NX = 4;
    static constexpr int NU = 2;
    static constexpr int NC = 4;
    static constexpr int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "px", "py", "vx", "vy" };
    static constexpr std::array<const char*, NU> control_names = { "ax", "ay" };
    static constexpr std::array<const char*, NP> param_names = {};

    static constexpr std::array<bool, NC> constraint_has_l1 = { false, false, true, true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false, false, false, true };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight.setZero();
        prob.l2_weight.setZero();
        prob.l1_weight(2) = T(60.0);
        prob.l1_weight(3) = T(0.08);
        prob.l2_weight(3) = T(0.5);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> next;
        next(0) = x(0) + dt * x(2) + T(0.5 * dt * dt) * u(0);
        next(1) = x(1) + dt * x(3) + T(0.5 * dt * dt) * u(1);
        next(2) = x(2) + dt * u(0);
        next(3) = x(3) + dt * u(1);
        return next;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T dx = iter.x(0) - T(8.0);
        const T dy = iter.x(1) - T(0.9);
        const T dvx = iter.x(2) - T(3.8);
        const T dvy = iter.x(3);
        iter.cost_unscaled = T(500.0) * (dx * dx + dy * dy) + T(100.0) * (dvx * dvx + dvy * dvy)
            + T(5.0) * (iter.u(0) * iter.u(0) + iter.u(1) * iter.u(1));
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = iter.u(0) - T(4.0);
        iter.g_unscaled(1) = -iter.u(0) - T(4.0);
        iter.g_unscaled(2) = iter.x(1) - T(0.35);
        iter.g_unscaled(3) = T(1000.0) * (iter.x(2) - T(2.5));
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T dx = iter.x(0) - T(8.0);
        const T dy = iter.x(1) - T(0.9);
        const T dvx = iter.x(2) - T(3.8);
        const T dvy = iter.x(3);
        iter.cost_unscaled = T(500.0) * (dx * dx + dy * dy) + T(100.0) * (dvx * dvx + dvy * dvy);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = T(-4.0);
        iter.g_unscaled(1) = T(-4.0);
        iter.g_unscaled(2) = iter.x(1) - T(0.35);
        iter.g_unscaled(3) = T(1000.0) * (iter.x(2) - T(2.5));
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.A(0, 0) = T(1.0);
        lin.A(0, 2) = T(dt);
        lin.A(1, 1) = T(1.0);
        lin.A(1, 3) = T(dt);
        lin.A(2, 2) = T(1.0);
        lin.A(3, 3) = T(1.0);

        lin.B.setZero();
        lin.B(0, 0) = T(0.5 * dt * dt);
        lin.B(1, 1) = T(0.5 * dt * dt);
        lin.B(2, 0) = T(dt);
        lin.B(3, 1) = T(dt);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T dx = iter.x(0) - T(8.0);
        const T dy = iter.x(1) - T(0.9);
        const T dvx = iter.x(2) - T(3.8);
        const T dvy = iter.x(3);

        lin.q.setZero();
        lin.q(0) = T(1000.0) * dx;
        lin.q(1) = T(1000.0) * dy;
        lin.q(2) = T(200.0) * dvx;
        lin.q(3) = T(200.0) * dvy;

        lin.r.setZero();
        lin.r(0) = T(10.0) * iter.u(0);
        lin.r(1) = T(10.0) * iter.u(1);

        lin.Q.setZero();
        lin.Q(0, 0) = T(1000.0);
        lin.Q(1, 1) = T(1000.0);
        lin.Q(2, 2) = T(200.0);
        lin.Q(3, 3) = T(200.0);

        lin.R.setZero();
        lin.R(0, 0) = T(10.0);
        lin.R(1, 1) = T(10.0);
        lin.H.setZero();

        lin.C.setZero();
        lin.D.setZero();
        lin.D(0, 0) = T(1.0);
        lin.D(1, 0) = T(-1.0);
        lin.C(2, 1) = T(1.0);
        lin.C(3, 2) = T(1000.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        const T dx = iter.x(0) - T(8.0);
        const T dy = iter.x(1) - T(0.9);
        const T dvx = iter.x(2) - T(3.8);
        const T dvy = iter.x(3);

        lin.A.setZero();
        lin.B.setZero();

        lin.q.setZero();
        lin.q(0) = T(1000.0) * dx;
        lin.q(1) = T(1000.0) * dy;
        lin.q(2) = T(200.0) * dvx;
        lin.q(3) = T(200.0) * dvy;
        lin.r.setZero();

        lin.Q.setZero();
        lin.Q(0, 0) = T(1000.0);
        lin.Q(1, 1) = T(1000.0);
        lin.Q(2, 2) = T(200.0);
        lin.Q(3, 3) = T(200.0);
        lin.R.setZero();
        lin.H.setZero();

        lin.C.setZero();
        lin.D.setZero();
        lin.C(2, 1) = T(1.0);
        lin.C(3, 2) = T(1000.0);
    }
};

// --- Benchmark Configuration Structures ---

struct BenchmarkCase {
    std::string name;
    std::string description;
    SolverConfig config;
    ScenarioKind scenario = ScenarioKind::SINGLE_FRAME_CAR;
};

struct Result {
    std::string name;
    bool success = false;
    bool metrics_finite = true;
    SolverStatus last_status = SolverStatus::UNSOLVED;
    TerminationReason last_reason = TerminationReason::NONE;
    std::array<int, 11> status_counts {};
    double success_rate = 0.0;
    double time_mean_ms = 0.0;
    double time_p50_ms = 0.0;
    double time_p95_ms = 0.0;
    double time_p99_ms = 0.0;
    double time_max_ms = 0.0;
    double iterations_p50 = 0.0;
    double iterations_p99 = 0.0;
    int iterations_max = 0;
    double cost = 0.0;
    double max_unscaled_primal_inf = 0.0;
    double max_dual_inf = 0.0;
    double max_complementarity_inf = 0.0;
};

struct RunOptions {
    int runs = 100;
    int warmup = 10;
    bool smoke = false;
    std::string csv_path;
};

bool parse_nonnegative_int(const char* text, int& value)
{
    const char* end = text + std::char_traits<char>::length(text);
    const auto result = std::from_chars(text, end, value);
    return result.ec == std::errc() && result.ptr == end && value >= 0;
}

bool parse_options(int argc, char** argv, RunOptions& options)
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--smoke") {
            options.smoke = true;
            options.runs = 2;
            options.warmup = 1;
        } else if ((arg == "--runs" || arg == "--warmup") && i + 1 < argc) {
            int value = 0;
            if (!parse_nonnegative_int(argv[++i], value)) {
                return false;
            }
            if (arg == "--runs") {
                options.runs = value;
            } else {
                options.warmup = value;
            }
        } else if (arg == "--csv" && i + 1 < argc) {
            options.csv_path = argv[++i];
        } else {
            return false;
        }
    }
    return options.runs > 0;
}

double quantile(std::vector<double> values, double probability)
{
    std::sort(values.begin(), values.end());
    const double position = probability * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<size_t>(std::floor(position));
    const auto upper = static_cast<size_t>(std::ceil(position));
    const double fraction = position - static_cast<double>(lower);
    return values[lower] + fraction * (values[upper] - values[lower]);
}

const char* matrix_backend_name()
{
#if defined(USE_CUSTOM_MATRIX)
    return "MiniMatrix";
#elif defined(USE_EIGEN)
    return "Eigen";
#else
    return "Unknown";
#endif
}

bool successful_status(SolverStatus status)
{
    return status == SolverStatus::OPTIMAL || status == SolverStatus::FEASIBLE;
}

bool acceptable_rti_result(SolverStatus status, const SolverInfo& info)
{
    const bool nonfatal_status = successful_status(status) || status == SolverStatus::MAX_ITER;
    return nonfatal_status && info.iterations == 1
        && info.termination_reason == TerminationReason::FIXED_ITERATION;
}

void write_csv_field(std::ostream& out, const std::string& value)
{
    out << '"';
    for (char ch : value) {
        if (ch == '"') {
            out << '"';
        }
        out << ch;
    }
    out << '"';
}

std::string status_counts_text(const Result& result)
{
    std::string text;
    for (size_t i = 0; i < result.status_counts.size(); ++i) {
        const int count = result.status_counts[i];
        if (count == 0) {
            continue;
        }
        if (!text.empty()) {
            text += ';';
        }
        text += status_to_string(static_cast<SolverStatus>(i));
        text += '=';
        text += std::to_string(count);
    }
    return text;
}

bool write_csv_report(const std::string& path, const std::vector<BenchmarkCase>& cases,
    const std::vector<Result>& results, const RunOptions& options)
{
    std::ofstream out(path);
    if (!out) {
        return false;
    }

    out << "schema_version,source_commit,source_dirty,matrix_backend,compiler_id,"
           "compiler_version,build_type,fast_math,native_arch,case,description,runs,warmup,"
           "success,success_rate,last_status,last_reason,status_counts,time_mean_ms,time_p50_ms,"
           "time_p95_ms,time_p99_ms,time_max_ms,iterations_p50,iterations_p99,iterations_max,"
           "cost,max_unscaled_primal_inf,max_dual_inf,max_complementarity_inf\n";
    out << std::setprecision(17);
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& result = results[i];
        const BenchmarkCase& benchmark_case = cases[i];
        out << 1 << ',';
        write_csv_field(out, minisolver::benchmark::source_commit);
        out << ',' << (minisolver::benchmark::source_dirty ? "true" : "false") << ',';
        write_csv_field(out, matrix_backend_name());
        out << ',';
        write_csv_field(out, MINISOLVER_BENCH_COMPILER_ID);
        out << ',';
        write_csv_field(out, MINISOLVER_BENCH_COMPILER_VERSION);
        out << ',';
        write_csv_field(out, MINISOLVER_BENCH_BUILD_TYPE);
        out << ',' << MINISOLVER_BENCH_FAST_MATH << ',' << MINISOLVER_BENCH_NATIVE_ARCH << ',';
        write_csv_field(out, result.name);
        out << ',';
        write_csv_field(out, benchmark_case.description);
        out << ',' << options.runs << ',' << options.warmup << ','
            << (result.success ? "true" : "false") << ',' << result.success_rate << ',';
        write_csv_field(out, status_to_string(result.last_status));
        out << ',';
        write_csv_field(out, termination_reason_to_string(result.last_reason));
        out << ',';
        write_csv_field(out, status_counts_text(result));
        out << ',' << result.time_mean_ms << ',' << result.time_p50_ms << ',' << result.time_p95_ms
            << ',' << result.time_p99_ms << ',' << result.time_max_ms << ','
            << result.iterations_p50 << ',' << result.iterations_p99 << ',' << result.iterations_max
            << ',' << result.cost << ',' << result.max_unscaled_primal_inf << ','
            << result.max_dual_inf << ',' << result.max_complementarity_inf << '\n';
    }
    return static_cast<bool>(out);
}

// --- Scenario Setup ---
// Defines a standard obstacle avoidance and lane change scenario
void setup_scenario(MiniSolver<CarModel, 60>& solver)
{
    int N = solver.get_horizon();
    double target_v = 5.0;

    // Initial State (Stopped at origin)
    solver.set_initial_state("x", 0.0);
    solver.set_initial_state("y", 0.0);
    solver.set_initial_state("theta", 0.0);
    solver.set_initial_state("v", 0.0);

    // Horizon Parameters
    for (int k = 0; k <= N; ++k) {
        double t = k * solver.get_config().default_dt;

        // Target: Move along X-axis at 5 m/s
        solver.set_parameter(k, "v_ref", target_v);
        solver.set_parameter(k, "x_ref", t * target_v);
        solver.set_parameter(k, "y_ref", 0.0);

        // Obstacle: Placed at x=10.0 to force deviation
        solver.set_parameter(k, "obs_x", 10.0);
        solver.set_parameter(k, "obs_y", 0.0);
        solver.set_parameter(k, "obs_rad", 1.5);

        // Vehicle Dimensions
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);

        // Tuning Weights
        solver.set_parameter(k, "w_pos", 1.0);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_theta", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
        solver.set_parameter(k, "w_steer", 1.0);

        // Cold Start Guess (Zero controls)
        if (k < N) {
            solver.set_control_guess(k, "acc", 0.0);
            solver.set_control_guess(k, "steer", 0.0);
        }
    }
}

template <typename SolverType>
void record_measured_sample(const SolverType& solver, int horizon, const BenchmarkCase& test_case,
    SolverStatus status, double elapsed_ms, std::vector<double>& times,
    std::vector<double>& iteration_samples, int& successful_runs, Result& res)
{
    times.push_back(elapsed_ms);

    const SolverInfo& info = solver.get_info();
    const bool is_rti
        = test_case.config.termination_profile == TerminationProfile::RTI_FIXED_ITERATION;
    const bool run_success
        = is_rti ? acceptable_rti_result(status, info) : successful_status(status);
    successful_runs += run_success ? 1 : 0;
    res.last_status = status;
    res.last_reason = info.termination_reason;
    if (valid_solver_status(status)) {
        res.status_counts[static_cast<size_t>(status)]++;
    } else {
        res.metrics_finite = false;
    }
    iteration_samples.push_back(static_cast<double>(info.iterations));
    res.iterations_max = std::max(res.iterations_max, info.iterations);

    double total_cost = 0.0;
    for (int k = 0; k <= horizon; ++k) {
        total_cost += solver.get_stage_cost(k);
    }
    res.cost = total_cost;
    res.max_unscaled_primal_inf = std::max(res.max_unscaled_primal_inf, info.unscaled_primal_inf);
    res.max_dual_inf = std::max(res.max_dual_inf, info.dual_inf);
    res.max_complementarity_inf = std::max(res.max_complementarity_inf, info.complementarity_inf);
    res.metrics_finite = res.metrics_finite && std::isfinite(elapsed_ms)
        && std::isfinite(total_cost) && std::isfinite(info.primal_inf)
        && std::isfinite(info.unscaled_primal_inf) && std::isfinite(info.dual_inf)
        && std::isfinite(info.complementarity_inf);
}

void finalize_result(const RunOptions& options, const std::vector<double>& times,
    const std::vector<double>& iteration_samples, int successful_runs, Result& res)
{
    double sum = std::accumulate(times.begin(), times.end(), 0.0);
    res.time_mean_ms = sum / static_cast<double>(options.runs);
    res.time_p50_ms = quantile(times, 0.50);
    res.time_p95_ms = quantile(times, 0.95);
    res.time_p99_ms = quantile(times, 0.99);
    res.time_max_ms = *std::max_element(times.begin(), times.end());
    res.iterations_p50 = quantile(iteration_samples, 0.50);
    res.iterations_p99 = quantile(iteration_samples, 0.99);
    res.success_rate = static_cast<double>(successful_runs) / static_cast<double>(options.runs);
    res.success = successful_runs == options.runs && res.metrics_finite;
}

void setup_closed_loop_obstacle_stage_params(
    MiniSolver<CarModel, 60>& solver, int horizon, double time_offset, double obs_y, double y_ref)
{
    const double dt = solver.get_config().default_dt;
    const double target_v = 5.0;
    for (int k = 0; k <= horizon; ++k) {
        const double t = time_offset + k * dt;
        solver.set_parameter(k, "v_ref", target_v);
        solver.set_parameter(k, "x_ref", t * target_v);
        solver.set_parameter(k, "y_ref", y_ref);
        solver.set_parameter(k, "obs_x", 12.0);
        solver.set_parameter(k, "obs_y", obs_y);
        solver.set_parameter(k, "obs_rad", 1.3);
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "w_pos", 1.5);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_theta", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
        solver.set_parameter(k, "w_steer", 1.0);
    }
}

Result run_closed_loop_obstacle_case(const BenchmarkCase& test_case, const RunOptions& options)
{
    constexpr int N = 35;
    constexpr int kEpisodeSteps = 15;
    constexpr double kDt = 0.1;

    SolverConfig cold_cfg = test_case.config;
    cold_cfg.initialization = InitializationMode::COLD_START;
    cold_cfg.line_search_type = LineSearchType::NONE;
    cold_cfg.enable_soc = false;
    cold_cfg.enable_feasibility_restoration = false;
    cold_cfg.enable_slack_reset = false;
    cold_cfg.default_dt = kDt;

    SolverConfig primal_warm_cfg = test_case.config;
    primal_warm_cfg.initialization = InitializationMode::REUSE_PRIMAL;
    primal_warm_cfg.warm_start_barrier = WarmStartBarrierMode::RESET_TO_MU_INIT;
    primal_warm_cfg.warm_start_regularization = WarmStartRegularizationMode::RESET_TO_REG_INIT;
    primal_warm_cfg.enable_line_search_rollout = true;
    primal_warm_cfg.default_dt = kDt;

    MiniSolver<CarModel, 60> solver(N, Backend::CPU_SERIAL, cold_cfg);

    std::vector<double> times;
    times.reserve(options.runs);
    std::vector<double> iteration_samples;
    iteration_samples.reserve(options.runs);
    int successful_runs = 0;
    Result res;
    res.name = test_case.name;

    MSVec<double, CarModel::NX> plant_x;
    plant_x.setZero();

    for (int i = 0; i < options.warmup + options.runs; ++i) {
        const int frame = i % kEpisodeSteps;
        const double obs_y = (frame >= 4) ? 0.55 : 0.35;
        const double y_ref = 0.0;

        if (frame == 0) {
            solver.reset(ResetOption::FULL);
            solver.set_config(cold_cfg);
            solver.set_dt(kDt);
            plant_x.setZero();
            plant_x(3) = 2.0;
            solver.set_initial_state("x", plant_x(0));
            solver.set_initial_state("y", plant_x(1));
            solver.set_initial_state("theta", plant_x(2));
            solver.set_initial_state("v", plant_x(3));
            setup_closed_loop_obstacle_stage_params(solver, N, 0.0, obs_y, y_ref);
            for (int k = 0; k < N; ++k) {
                double acc_guess = 0.0;
                double steer_guess = 0.0;
                if (k < 10) {
                    acc_guess = 2.0;
                    steer_guess = -0.25;
                } else if (k < 20) {
                    acc_guess = 1.0;
                    steer_guess = 0.20;
                }
                solver.set_control_guess(k, "acc", acc_guess);
                solver.set_control_guess(k, "steer", steer_guess);
            }
            solver.rollout_dynamics();
        } else {
            MSVec<double, CarModel::NU> u0;
            double u_acc = 0.0;
            double u_steer = 0.0;
            solver.get_control(0, 0, u_acc);
            solver.get_control(0, 1, u_steer);
            u0(0) = u_acc;
            u0(1) = u_steer;
            MSVec<double, CarModel::NP> p0;
            p0.setZero();
            const int l_idx = solver.get_param_idx("L");
            if (l_idx >= 0) {
                p0(l_idx) = 2.5;
            }
            plant_x = CarModel::integrate(plant_x, u0, p0, kDt, IntegratorType::RUNGE_KUTTA_4);

            // Shift primal trajectory forward by 1 control tick and propagate the new tail.
            std::array<std::array<double, CarModel::NX>, N + 1> next_x {};
            std::array<std::array<double, CarModel::NU>, N> next_u {};
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < CarModel::NX; ++j) {
                    solver.get_state(k + 1, j, next_x[k][j]);
                }
                const int u_src = std::min(k + 1, N - 1);
                for (int j = 0; j < CarModel::NU; ++j) {
                    solver.get_control(u_src, j, next_u[k][j]);
                }
            }
            MSVec<double, CarModel::NX> tail_x_prev;
            for (int j = 0; j < CarModel::NX; ++j) {
                tail_x_prev(j) = next_x[N - 1][j];
            }
            MSVec<double, CarModel::NU> tail_u;
            for (int j = 0; j < CarModel::NU; ++j) {
                tail_u(j) = next_u[N - 1][j];
            }
            const MSVec<double, CarModel::NX> tail_x
                = CarModel::integrate(tail_x_prev, tail_u, p0, kDt, IntegratorType::RUNGE_KUTTA_4);
            for (int j = 0; j < CarModel::NX; ++j) {
                next_x[N][j] = tail_x(j);
            }

            solver.set_config(primal_warm_cfg);
            solver.reset(ResetOption::ALG_STATE);
            for (int k = 1; k <= N; ++k) {
                for (int j = 0; j < CarModel::NX; ++j) {
                    solver.set_state_guess(k, j, next_x[k][j]);
                }
            }
            for (int k = 0; k < N; ++k) {
                for (int j = 0; j < CarModel::NU; ++j) {
                    solver.set_control_guess(k, j, next_u[k][j]);
                }
            }
            solver.set_initial_state("x", plant_x(0));
            solver.set_initial_state("y", plant_x(1));
            solver.set_initial_state("theta", plant_x(2));
            solver.set_initial_state("v", plant_x(3));
            setup_closed_loop_obstacle_stage_params(solver, N, frame * kDt, obs_y, y_ref);
        }

        auto start = std::chrono::steady_clock::now();
        const SolverStatus status = solver.solve();
        auto end = std::chrono::steady_clock::now();

        if (i >= options.warmup) {
            const double elapsed_ms
                = std::chrono::duration<double, std::milli>(end - start).count();
            record_measured_sample(solver, N, test_case, status, elapsed_ms, times,
                iteration_samples, successful_runs, res);
        }
    }

    finalize_result(options, times, iteration_samples, successful_runs, res);
    return res;
}

Result run_scaled_soft_corridor_case(const BenchmarkCase& test_case, const RunOptions& options)
{
    constexpr int N = 30;
    MiniSolver<ScaledSoftCorridorModel, 40> solver(N, Backend::CPU_SERIAL, test_case.config);

    std::vector<double> times;
    times.reserve(options.runs);
    std::vector<double> iteration_samples;
    iteration_samples.reserve(options.runs);
    int successful_runs = 0;
    Result res;
    res.name = test_case.name;

    for (int i = 0; i < options.warmup + options.runs; ++i) {
        solver.reset(ResetOption::FULL);
        solver.set_dt(0.1);
        solver.set_initial_state("px", 0.0);
        solver.set_initial_state("py", 0.0);
        solver.set_initial_state("vx", 1.0);
        solver.set_initial_state("vy", 0.0);
        solver.rollout_dynamics();

        auto start = std::chrono::steady_clock::now();
        const SolverStatus status = solver.solve();
        auto end = std::chrono::steady_clock::now();

        if (i >= options.warmup) {
            const double elapsed_ms
                = std::chrono::duration<double, std::milli>(end - start).count();
            record_measured_sample(solver, N, test_case, status, elapsed_ms, times,
                iteration_samples, successful_runs, res);
        }
    }

    finalize_result(options, times, iteration_samples, successful_runs, res);
    return res;
}

Result run_implicit_gl2_chain_case(const BenchmarkCase& test_case, const RunOptions& options)
{
    constexpr int N = 25;
    MiniSolver<FusedMidpointImplicitRegressionModel, 40> solver(
        N, Backend::CPU_SERIAL, test_case.config);

    std::vector<double> times;
    times.reserve(options.runs);
    std::vector<double> iteration_samples;
    iteration_samples.reserve(options.runs);
    int successful_runs = 0;
    Result res;
    res.name = test_case.name;

    for (int i = 0; i < options.warmup + options.runs; ++i) {
        solver.reset(ResetOption::FULL);
        solver.set_dt(0.1);
        solver.set_initial_state("x0", 1.5);
        solver.set_initial_state("x1", -1.0);
        solver.set_initial_state("x2", 0.8);
        solver.set_initial_state("x3", -0.5);
        solver.set_initial_state("x4", 0.4);
        solver.rollout_dynamics();

        auto start = std::chrono::steady_clock::now();
        const SolverStatus status = solver.solve();
        auto end = std::chrono::steady_clock::now();

        if (i >= options.warmup) {
            const double elapsed_ms
                = std::chrono::duration<double, std::milli>(end - start).count();
            record_measured_sample(solver, N, test_case, status, elapsed_ms, times,
                iteration_samples, successful_runs, res);
        }
    }

    finalize_result(options, times, iteration_samples, successful_runs, res);
    return res;
}

// --- Runner ---
Result run_case(const BenchmarkCase& test_case, const RunOptions& options)
{
    if (test_case.scenario == ScenarioKind::CLOSED_LOOP_OBSTACLE) {
        return run_closed_loop_obstacle_case(test_case, options);
    }
    if (test_case.scenario == ScenarioKind::SCALED_SOFT_CORRIDOR) {
        return run_scaled_soft_corridor_case(test_case, options);
    }
    if (test_case.scenario == ScenarioKind::IMPLICIT_GL2_CHAIN) {
        return run_implicit_gl2_chain_case(test_case, options);
    }

    const int N = 50;
    // Instantiate Solver
    MiniSolver<CarModel, 60> solver(N, Backend::CPU_SERIAL, test_case.config);

    setup_scenario(solver);
    solver.rollout_dynamics(); // Initial dynamics propagation

    std::vector<double> times;
    times.reserve(options.runs);
    std::vector<double> iteration_samples;
    iteration_samples.reserve(options.runs);
    int successful_runs = 0;

    Result res;
    res.name = test_case.name;

    for (int i = 0; i < options.warmup + options.runs; ++i) {
        solver.reset(ResetOption::FULL);
        solver.set_dt(0.1);

        setup_scenario(solver);
        solver.rollout_dynamics(); // Initial dynamics propagation

        auto start = std::chrono::steady_clock::now();
        SolverStatus status = solver.solve();
        auto end = std::chrono::steady_clock::now();

        if (i >= options.warmup) {
            const double elapsed_ms
                = std::chrono::duration<double, std::milli>(end - start).count();
            record_measured_sample(solver, N, test_case, status, elapsed_ms, times,
                iteration_samples, successful_runs, res);
        }
    }

    finalize_result(options, times, iteration_samples, successful_runs, res);
    return res;
}

int main(int argc, char** argv)
{
    RunOptions options;
    if (!parse_options(argc, argv, options)) {
        std::cerr << "usage: benchmark_suite [--smoke] [--runs N] [--warmup N] [--csv PATH]\n";
        return 2;
    }

    std::vector<BenchmarkCase> cases;

    // 1. TURBO_MPC
    // Target: Embedded MCUs, <100Hz loops.
    // Config: Euler Integration, Adaptive Barrier (Fast Drop), Loose Tolerance.
    SolverConfig c1;
    c1.integrator = IntegratorType::EULER_EXPLICIT;
    c1.barrier_strategy = BarrierStrategy::ADAPTIVE;
    c1.line_search_type = LineSearchType::FILTER;
    c1.tol_con = 1e-2;
    c1.max_iters = 20;
    c1.print_level = PrintLevel::NONE;
    cases.push_back({ "TURBO_MPC", "Euler + Adaptive + Loose Tol", c1 });

    // 2. BALANCED_RT
    // Target: General Robotics (UGV/UAV), 50Hz loops.
    // Config: RK2 explicit midpoint, Mehrotra (Fewer Iters), Standard Tol.
    SolverConfig c2;
    c2.integrator = IntegratorType::RUNGE_KUTTA_2;
    c2.barrier_strategy = BarrierStrategy::MEHROTRA;
    c2.line_search_type = LineSearchType::FILTER;
    c2.tol_con = 1e-3;
    c2.print_level = PrintLevel::NONE;
    cases.push_back({ "BALANCED_RT", "RK2 + Mehrotra + Filter", c2 });

    // 3. QUALITY_PLANNER (Default)
    // Target: Autonomous Driving Planning, high fidelity.
    // Config: classic RK4, Mehrotra, High Precision.
    SolverConfig c3;
    c3.integrator = IntegratorType::RUNGE_KUTTA_4;
    c3.barrier_strategy = BarrierStrategy::MEHROTRA;
    c3.line_search_type = LineSearchType::FILTER;
    c3.tol_con = 1e-4;
    c3.print_level = PrintLevel::NONE;
    cases.push_back({ "QUALITY_PLANNER", "Classic RK4 + Mehrotra + High Prec", c3 });

    // 3b. QUALITY_PLANNER without line search (fraction-to-boundary full step only)
    SolverConfig c3_nols = c3;
    c3_nols.line_search_type = LineSearchType::NONE;
    cases.push_back({ "QUALITY_NOLS", "Classic RK4 + Mehrotra + NoLineSearch", c3_nols });

    // 4. CLASSIC_STABLE
    // Target: Research comparison, older reliable methods.
    // Config: classic RK4, Monotone Barrier, Merit Function.
    SolverConfig c4;
    c4.integrator = IntegratorType::RUNGE_KUTTA_4;
    c4.barrier_strategy = BarrierStrategy::MONOTONE;
    c4.line_search_type = LineSearchType::MERIT;
    c4.tol_con = 1e-4;
    c4.print_level = PrintLevel::NONE;
    cases.push_back({ "CLASSIC_STABLE", "Classic RK4 + Monotone + Merit", c4 });

    // 5. ROBUST_OBSTACLE
    // Target: Complex environments, narrow passages.
    // Config: SOC (Second Order Correction) enabled, Restoration enabled.
    SolverConfig c5 = c3; // Base on Quality
    c5.enable_soc = true;
    c5.enable_feasibility_restoration = true;
    c5.enable_slack_reset = true;
    cases.push_back({ "ROBUST_OBS", "Quality + SOC + Restoration", c5 });

    // 6. HIGH_PRECISION
    // Target: Ground Truth generation, offline trajectory optimization.
    // Config: Exact Hessian, Very tight tolerance.
    SolverConfig c6 = c3;
    c6.hessian_approximation = HessianApproximation::EXACT;
    c6.tol_con = 1e-6;
    c6.tol_dual = 1e-6;
    cases.push_back({ "HIGH_PRECISION", "RK4 + Exact Hessian + 1e-6", c6 });

    // 7. AGGRESSIVE_RACING
    // Target: Racing scenarios where approximate feasibility is acceptable for speed.
    // Config: Aggressive Barrier reduction, Ignore Singularities.
    SolverConfig c7 = c3;
    c7.enable_aggressive_barrier = true;
    c7.inertia_strategy = InertiaStrategy::IGNORE_SINGULAR;
    cases.push_back({ "AGGRESSIVE", "Mehrotra + Aggressive Mu", c7 });

    // 8. SQP_RTI
    // Target: >1000Hz Control Loops.
    // Config: Single Iteration per call.
    SolverConfig c8;
    c8.integrator = IntegratorType::EULER_EXPLICIT;
    c8.max_iters = 1;
    c8.termination_profile = TerminationProfile::RTI_FIXED_ITERATION;
    c8.print_level = PrintLevel::NONE;
    cases.push_back({ "SQP_RTI", "Euler + Single Iteration", c8 });

    // 9. CLOSED_LOOP_OBS (Orthogonal Scenario: Warm-Start + Active-Set Shift)
    SolverConfig c9 = c5;
    c9.tol_con = 1e-4;
    cases.push_back({ "CLOSED_LOOP_OBS", "Closed-Loop Warm-Start + SOC", c9,
        ScenarioKind::CLOSED_LOOP_OBSTACLE });

    // 10. SCALED_SOFT_L1 (Orthogonal Scenario: Badly-Scaled L1 + L1/L2 Soft)
    SolverConfig c10;
    c10.integrator = IntegratorType::EULER_EXPLICIT;
    c10.barrier_strategy = BarrierStrategy::MEHROTRA;
    c10.line_search_type = LineSearchType::FILTER;
    c10.problem_scaling = ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    c10.tol_con = 1e-5;
    c10.tol_dual = 1e-4;
    c10.print_level = PrintLevel::NONE;
    cases.push_back({ "SCALED_SOFT_L1", "Scaled 1e3x L1 + Mixed Soft", c10,
        ScenarioKind::SCALED_SOFT_CORRIDOR });

    // 11. IMPLICIT_GL2 (Orthogonal Scenario: Implicit GL2 + Sparse Fused NX=5)
    SolverConfig c11;
    c11.integrator = IntegratorType::GAUSS_LEGENDRE_2;
    c11.barrier_strategy = BarrierStrategy::MEHROTRA;
    c11.line_search_type = LineSearchType::FILTER;
    c11.tol_con = 1e-6;
    c11.tol_dual = 1e-6;
    c11.print_level = PrintLevel::NONE;
    cases.push_back({ "IMPLICIT_GL2", "Implicit GL2 + Sparse Fused NX=5", c11,
        ScenarioKind::IMPLICIT_GL2_CHAIN });

    // --- Report Generation ---
    std::cout << "benchmark_mode=" << (options.smoke ? "smoke" : "full") << " runs=" << options.runs
              << " warmup=" << options.warmup << "\n";
    std::cout << "\n==============================================================================="
                 "===========================================================\n";
    std::cout << std::left << std::setw(18) << "Archetype" << std::setw(35)
              << "Configuration Summary" << std::setw(11) << "P50(ms)" << std::setw(11) << "P99(ms)"
              << std::setw(10) << "Success" << std::setw(8) << "ItMax" << std::setw(10) << "Status"
              << std::setw(12) << "Cost" << std::setw(10) << "MaxViol"
              << "\n";
    std::cout << "---------------------------------------------------------------------------------"
                 "---------------------------------------------------------\n";

    bool all_passed = true;
    std::vector<Result> results;
    results.reserve(cases.size());
    for (const auto& c : cases) {
        Result r = run_case(c, options);
        all_passed = all_passed && r.success;

        std::string status_str = r.success ? "PASS" : "FAIL";
        if (c.config.termination_profile == TerminationProfile::RTI_FIXED_ITERATION) {
            status_str = r.success ? "RTI" : "FAIL";
        }

        std::cout << std::left << std::setw(18) << r.name << std::setw(35) << c.description
                  << std::fixed << std::setprecision(3) << std::setw(11) << r.time_p50_ms
                  << std::setw(11) << r.time_p99_ms << std::setw(10) << r.success_rate
                  << std::setw(8) << r.iterations_max << std::setw(10) << status_str
                  << std::scientific << std::setprecision(2) << std::setw(12) << r.cost
                  << std::scientific << std::setprecision(1) << std::setw(10)
                  << r.max_unscaled_primal_inf << "\n";
        results.push_back(r);
    }
    std::cout << "\n==============================================================================="
                 "===========================================================\n";

    if (!options.csv_path.empty() && !write_csv_report(options.csv_path, cases, results, options)) {
        std::cerr << "failed to write benchmark CSV: " << options.csv_path << "\n";
        return 3;
    }
    std::cout << "benchmark_gate=" << (all_passed ? "PASS" : "FAIL") << "\n";
    return all_passed ? 0 : 1;
}
