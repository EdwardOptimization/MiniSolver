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

// Assumes CarModel is generated in include/model/
#include "../../examples/01_car_tutorial/generated/car_model.h"
#include "benchmark_build_info.h"
#include "minisolver/solver/solver.h"

using namespace minisolver;

// --- Benchmark Configuration Structures ---

struct BenchmarkCase {
    std::string name;
    std::string description;
    SolverConfig config;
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

// --- Runner ---
Result run_case(const BenchmarkCase& test_case, const RunOptions& options)
{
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
            for (int k = 0; k <= N; ++k) {
                total_cost += solver.get_stage_cost(k);
            }
            res.cost = total_cost;
            res.max_unscaled_primal_inf
                = std::max(res.max_unscaled_primal_inf, info.unscaled_primal_inf);
            res.max_dual_inf = std::max(res.max_dual_inf, info.dual_inf);
            res.max_complementarity_inf
                = std::max(res.max_complementarity_inf, info.complementarity_inf);
            res.metrics_finite = res.metrics_finite && std::isfinite(elapsed_ms)
                && std::isfinite(total_cost) && std::isfinite(info.primal_inf)
                && std::isfinite(info.unscaled_primal_inf) && std::isfinite(info.dual_inf)
                && std::isfinite(info.complementarity_inf);
        }
    }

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
