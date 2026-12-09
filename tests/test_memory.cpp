#include "../examples/01_car_tutorial/generated/car_model.h"
#include "kinematicbicycleregressionmodel.h"
#include "minisolver/algorithms/line_search.h"
#include "minisolver/integrator/implicit_integrator.h"
#include "minisolver/solver/solver.h"
#include <atomic>
#include <cstdlib>
#include <gtest/gtest.h>
#include <iostream>
#include <new>

// --- Memory Instrumentation ---
std::atomic<bool> g_memory_check_active(false);
std::atomic<int> g_allocation_count(0);

// Weak linkage allows overriding in the executable
void* operator new(size_t size)
{
    if (g_memory_check_active) {
        g_allocation_count++;
    }
    void* p = malloc(size);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

// std::get_temporary_buffer (used by libstdc++/gtest internals) allocates via
// `::operator new(size, std::nothrow)` but frees via `::operator delete(void*)`.
// If we override delete to call free(), we must also override the nothrow new
// variants so allocation goes through malloc/free as well, otherwise ASan will
// flag alloc-dealloc mismatch.
void* operator new(size_t size, const std::nothrow_t&) noexcept
{
    if (g_memory_check_active) {
        g_allocation_count++;
    }
    return malloc(size);
}

void* operator new[](size_t size)
{
    if (g_memory_check_active) {
        g_allocation_count++;
    }
    void* p = malloc(size);
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}

void* operator new[](size_t size, const std::nothrow_t&) noexcept
{
    if (g_memory_check_active) {
        g_allocation_count++;
    }
    return malloc(size);
}

void operator delete(void* p) noexcept
{
    free(p);
}

void operator delete(void* p, const std::nothrow_t&) noexcept
{
    free(p);
}

void operator delete[](void* p) noexcept
{
    free(p);
}

void operator delete[](void* p, const std::nothrow_t&) noexcept
{
    free(p);
}

void operator delete(void* p, size_t) noexcept
{
    free(p);
}

void operator delete[](void* p, size_t) noexcept
{
    free(p);
}

using namespace minisolver;

namespace {
// A tiny model to force the Filter line-search into the SOC branch, so we can
// ensure that codepath does not perform heap allocations.
struct SocTriggerModel {
    static constexpr int NX = 1;
    static constexpr int NU = 1;
    static constexpr int NC = 0;
    static constexpr int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> x_next;
        x_next(0) = x(0) + u(0) * dt;
        return x_next;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        // Quadratic objective so candidate always increases phi when x moves away from 0.
        iter.cost_unscaled = iter.x(0) * iter.x(0) + iter.u(0) * iter.u(0);
        iter.cost = iter.cost_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = iter.x(0) * iter.x(0);
        iter.cost = iter.cost_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A(0, 0) = T(1.0);
        lin.B(0, 0) = T(dt);
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r(0) = T(2.0) * iter.u(0);
        lin.Q(0, 0) = T(2.0);
        lin.R(0, 0) = T(2.0);
        lin.H.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q(0) = T(2.0) * iter.x(0);
        lin.r.setZero();
        lin.Q(0, 0) = T(2.0);
        lin.R.setZero();
        lin.H.setZero();
    }
};

template <int MAX_N>
class SocNoAllocLinearSolver final : public LinearSolver<SocTriggerModel::NX, SocTriggerModel::NU,
                                         SocTriggerModel::NC, SocTriggerModel::NP, MAX_N> {
public:
    using Base = LinearSolver<SocTriggerModel::NX, SocTriggerModel::NU, SocTriggerModel::NC,
        SocTriggerModel::NP, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        return { true };
    }

    LinearSolveResult solve_soc(const IterArray& /*active_traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*active_lin*/, const IterArray& /*soc_trial_traj*/, double /*soc_alpha*/,
        const DirArray& base_dir, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        for (int k = 0; k <= N; ++k) {
            dir_out[k] = base_dir[k];
        }
        return { true };
    }
};

void configure_bicycle_track(
    MiniSolver<KinematicBicycleRegressionModel, 12>& solver, int horizon, double dt)
{
    for (int k = 0; k <= horizon; ++k) {
        const double x_ref = 1.2 * k * dt;
        solver.set_parameter(k, "x_ref", x_ref);
        solver.set_parameter(k, "y_ref", 0.0);
        solver.set_parameter(k, "psi_ref", 0.0);
        solver.set_parameter(k, "v_ref", 1.2);
        solver.set_parameter(k, "n_x", 0.0);
        solver.set_parameter(k, "n_y", 1.0);
        solver.set_parameter(k, "w_left", 1.0);
        solver.set_parameter(k, "w_right", 1.0);

        solver.set_state_guess(k, "x", x_ref);
        solver.set_state_guess(k, "y", 0.0);
        solver.set_state_guess(k, "psi", 0.0);
        solver.set_state_guess(k, "v", 1.2);
        solver.set_state_guess(k, "delta", 0.0);
    }

    for (int k = 0; k < horizon; ++k) {
        solver.set_control_guess(k, "a", 0.0);
        solver.set_control_guess(k, "delta_rate", 0.0);
    }
}
} // namespace

TEST(MemoryTest, ZeroMalloc_Compliance_Test)
{
    // 1. Setup Solver
    int N = 10;
    SolverConfig config;
    config.print_level = PrintLevel::NONE; // Disable logging to avoid allocations
    config.max_iters = 5;
    config.enable_profiling = false;

    // Ensure we use Custom Matrix if possible, or verify Eigen doesn't allocate for fixed size
    // Eigen fixed-size matrices generally don't allocate on heap.

    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    // Warmup / Pre-allocation (if any lazy init exists)
    // The constructor should have done everything.

    // 2. Start Monitoring
    g_allocation_count = 0;
    g_memory_check_active = true;

    // 3. Run Solve
    solver.solve();

    // 4. Stop Monitoring
    g_memory_check_active = false;

    // 5. Verify
    // Note: If using Eigen, verify EIGEN_NO_MALLOC is respected or fixed-size used.
    // If using std::vector inside solver (e.g. for resizing), it might fail.
    // MiniSolver uses std::vector for maps, but those are only read during solve if lookup used.
    // solve() itself shouldn't look up names if we don't call set_param by name inside loop.
    // The loop uses direct access.

    EXPECT_EQ(g_allocation_count, 0)
        << "Detected " << g_allocation_count << " heap allocations during solve() loop!";
}

TEST(MemoryTest, DefaultConfigSolveDoesNotAllocate)
{
    constexpr int N = 10;
    SolverConfig config;

    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    g_allocation_count = 0;
    g_memory_check_active = true;
    solver.solve();
    g_memory_check_active = false;

    EXPECT_EQ(g_allocation_count, 0)
        << "Default SolverConfig must keep solve() heap-allocation free.";
}

namespace {
struct ModelUpdateNoAllocState {
    int calls = 0;
};

ApiStatus no_alloc_model_update_callback(MiniSolver<CarModel, 20>& solver, void* user)
{
    auto* state = static_cast<ModelUpdateNoAllocState*>(user);
    ++state->calls;
    return solver.set_parameter(0, 0, solver.get_parameter(0, 0));
}
} // namespace

TEST(MemoryTest, ModelUpdateCallbackMechanismDoesNotAllocate)
{
    constexpr int N = 10;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.enable_profiling = false;
    config.max_iters = 2;

    MiniSolver<CarModel, 20> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);
    ModelUpdateNoAllocState state;
    ASSERT_EQ(
        solver.set_model_update_callback(no_alloc_model_update_callback, &state), ApiStatus::OK);

    g_allocation_count = 0;
    g_memory_check_active = true;
    solver.solve();
    g_memory_check_active = false;

    EXPECT_EQ(state.calls, solver.get_info().iterations + 1);
    EXPECT_EQ(g_allocation_count, 0)
        << "Model-update callback dispatch must not allocate during solve().";
}

TEST(MemoryTest, ZeroMalloc_ConfigMatrixSolve)
{
    struct Scenario {
        LineSearchType line_search_type;
        bool rollout;
        bool soc;
        int max_iters;
        const char* name;
    };

    const Scenario scenarios[] = {
        { LineSearchType::FILTER, false, false, 5, "filter_no_rollout_no_soc_short" },
        { LineSearchType::FILTER, true, false, 5, "filter_rollout_no_soc_short" },
        { LineSearchType::FILTER, false, true, 5, "filter_no_rollout_soc_short" },
        { LineSearchType::FILTER, true, true, 300, "filter_rollout_soc_long" },
        { LineSearchType::MERIT, false, false, 5, "merit_no_rollout_no_soc_short" },
        { LineSearchType::MERIT, true, false, 300, "merit_rollout_no_soc_long" },
        { LineSearchType::NONE, false, false, 5, "none_no_rollout_short" },
        { LineSearchType::NONE, true, false, 300, "none_rollout_long" },
    };

    for (const auto& scenario : scenarios) {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.enable_profiling = false;
        config.line_search_type = scenario.line_search_type;
        config.enable_line_search_rollout = scenario.rollout;
        config.enable_soc = scenario.soc;
        config.max_iters = scenario.max_iters;

        MiniSolver<CarModel, 20> solver(/*initial_N=*/10, Backend::CPU_SERIAL, config);
        solver.set_dt(0.1);

        g_allocation_count = 0;
        g_memory_check_active = true;
        solver.solve();
        g_memory_check_active = false;

        EXPECT_EQ(g_allocation_count, 0)
            << "Detected " << g_allocation_count << " heap allocations during solve() for "
            << scenario.name;
    }
}

TEST(MemoryTest, ZeroMalloc_SolveAfterSetConfigDoesNotAllocate)
{
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.enable_profiling = false;
    config.line_search_type = LineSearchType::FILTER;
    config.max_iters = 5;

    MiniSolver<CarModel, 20> solver(/*initial_N=*/10, Backend::CPU_SERIAL, config);
    solver.set_dt(0.1);

    SolverConfig updated = solver.get_config();
    updated.line_search_type = LineSearchType::MERIT;
    solver.set_config(updated);

    g_allocation_count = 0;
    g_memory_check_active = true;
    solver.solve();
    g_memory_check_active = false;

    EXPECT_EQ(g_allocation_count, 0) << "set_config() must not defer heap allocation into solve()";
}

TEST(MemoryTest, ZeroMalloc_GeneratedBicycleConstraintModel)
{
    constexpr int N = 8;
    constexpr double dt = 0.05;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.enable_profiling = false;
    config.line_search_type = LineSearchType::FILTER;
    config.enable_soc = true;
    config.max_iters = 5;

    MiniSolver<KinematicBicycleRegressionModel, 12> solver(N, Backend::CPU_SERIAL, config);
    solver.set_dt(dt);
    configure_bicycle_track(solver, N, dt);

    g_allocation_count = 0;
    g_memory_check_active = true;
    solver.solve();
    g_memory_check_active = false;

    EXPECT_EQ(g_allocation_count, 0)
        << "Generated bicycle model solve() must remain heap-allocation free.";
}

TEST(MemoryTest, ZeroMalloc_FilterSOC_Path)
{
    // Construct everything before enabling memory instrumentation.
    constexpr int MAX_N = 3;
    using IterStage
        = StageIterate<double, SocTriggerModel::NX, SocTriggerModel::NU, SocTriggerModel::NC>;
    using LinStage
        = StageLinearization<double, SocTriggerModel::NX, SocTriggerModel::NU, SocTriggerModel::NC>;
    using DirStage
        = StageDirection<double, SocTriggerModel::NX, SocTriggerModel::NU, SocTriggerModel::NC>;
    using TrajectoryType = Trajectory<IterStage, MAX_N>;
    using ProblemDataType = ProblemData<double, SocTriggerModel::NC, SocTriggerModel::NP, MAX_N>;
    using LinArray = std::array<LinStage, MAX_N + 1>;
    using DirArray = std::array<DirStage, MAX_N + 1>;

    FilterLineSearch<SocTriggerModel, MAX_N> line_search;
    SocNoAllocLinearSolver<MAX_N> linear_solver;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.enable_profiling = false;
    config.enable_soc = true;
    config.enable_line_search_rollout = false;
    config.line_search_max_iters = 2;
    config.soc_trigger_alpha = 0.5;

    TrajectoryType trajectory(/*initial_N=*/1);
    trajectory.N = 1;

    ProblemDataType problem(1.0);
    LinArray active_lin;
    DirArray dir;
    DirArray dir_soc;

    auto& active = trajectory.active();
    // Active is perfectly feasible with zero cost/defect.
    active[0].x(0) = 0.0;
    active[0].u(0) = 0.0;
    active[1].x(0) = 0.0;
    active[1].u(0) = 0.0;

    // Provide a direction that makes the first candidate worse (rejected),
    // with alpha=1.0 so SOC branch is taken.
    dir[0].dx(0) = 1.0;
    dir[1].dx(0) = 0.0;
    dir[0].du(0) = 0.0;
    dir[1].du(0) = 0.0;

    // Ensure initial metrics and linearization are computed.
    for (int k = 0; k <= trajectory.N; ++k) {
        const double current_dt
            = (k < trajectory.N) ? problem.dt[static_cast<std::size_t>(k)] : 0.0;
        detail::evaluate_model_stage_raw<SocTriggerModel>(
            active[k], problem[k], config, current_dt, active_lin[k], k == trajectory.N);
    }

    g_allocation_count = 0;
    g_memory_check_active = true;
    const LineSearchResult result = line_search.search(trajectory, problem, active_lin, dir,
        linear_solver, dir_soc, /*mu=*/0.1,
        /*reg=*/1e-4, config);
    g_memory_check_active = false;

    const double alpha = result.alpha;
    EXPECT_DOUBLE_EQ(alpha, 0.0);
    EXPECT_EQ(g_allocation_count, 0) << "Detected " << g_allocation_count
                                     << " heap allocations inside FilterLineSearch SOC path!";
}

// --- Implicit Integrator Zero-Malloc ---
namespace {
struct MemTestImplicitModel {
    static const int NX = 2;
    static const int NU = 1;
    static const int NC = 0;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x", "y" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> dynamics_continuous(
        const MSVec<T, NX>& x_in, const MSVec<T, NU>& u_in, const MSVec<T, NP>&)
    {
        MSVec<T, NX> xdot;
        xdot(0) = -x_in(0) + u_in(0);
        xdot(1) = -2.0 * x_in(1);
        return xdot;
    }
};
} // namespace

TEST(MemoryTest, ZeroMalloc_ImplicitIntegrator)
{
    NewtonConfig nc;
    nc.max_iters = 10;

    StageIterate<double, 2, 1, 0> iter;
    StageProblemData<double, 0, 0> prob;
    StageLinearization<double, 2, 1, 0> lin;
    iter.x(0) = 1.0;
    iter.x(1) = 2.0;

    g_allocation_count = 0;
    g_memory_check_active = true;

    // Backward Euler
    for (int i = 0; i < 100; ++i) {
        ImplicitIntegrator<MemTestImplicitModel>::compute_dynamics(
            iter, prob, IntegratorType::EULER_IMPLICIT, 0.1, lin, nc);
    }

    // Implicit Midpoint
    for (int i = 0; i < 100; ++i) {
        ImplicitIntegrator<MemTestImplicitModel>::compute_dynamics(
            iter, prob, IntegratorType::GAUSS_LEGENDRE_2, 0.1, lin, nc);
    }

    // Gauss-Legendre (2-stage, 2*NX=4 coupled Newton)
    for (int i = 0; i < 100; ++i) {
        ImplicitIntegrator<MemTestImplicitModel>::compute_dynamics(
            iter, prob, IntegratorType::GAUSS_LEGENDRE_4, 0.1, lin, nc);
    }

    g_memory_check_active = false;

    EXPECT_EQ(g_allocation_count, 0)
        << "Detected " << g_allocation_count
        << " heap allocations in implicit integrator (Euler+Midpoint+GaussLegendre)!";
}
