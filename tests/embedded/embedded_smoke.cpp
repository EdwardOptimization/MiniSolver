#include "car_model.h"
#include "minisolver/solver/solver.h"

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {

bool track_allocations = false;
std::size_t allocation_count = 0;

void* allocate(std::size_t size)
{
    if (track_allocations) {
        ++allocation_count;
    }
    if (void* memory = std::malloc(size)) {
        return memory;
    }
    std::abort();
}

void set_model_data(minisolver::MiniSolver<minisolver::CarModel, 4>& solver)
{
    for (int k = 0; k <= 4; ++k) {
        solver.set_parameter(k, "v_ref", 1.0);
        solver.set_parameter(k, "x_ref", 0.1 * static_cast<double>(k));
        solver.set_parameter(k, "y_ref", 0.0);
        solver.set_parameter(k, "obs_x", 100.0);
        solver.set_parameter(k, "obs_y", 0.0);
        solver.set_parameter(k, "obs_rad", 1.0);
        solver.set_parameter(k, "L", 2.5);
        solver.set_parameter(k, "car_rad", 1.0);
        solver.set_parameter(k, "w_pos", 1.0);
        solver.set_parameter(k, "w_vel", 1.0);
        solver.set_parameter(k, "w_theta", 0.1);
        solver.set_parameter(k, "w_acc", 0.1);
        solver.set_parameter(k, "w_steer", 0.1);
    }
}

} // namespace

void* operator new(std::size_t size)
{
    return allocate(size);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept
{
    return allocate(size);
}

void* operator new[](std::size_t size)
{
    return allocate(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept
{
    return allocate(size);
}

void operator delete(void* memory) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, const std::nothrow_t&) noexcept
{
    std::free(memory);
}

void operator delete(void* memory, std::size_t) noexcept
{
    std::free(memory);
}

void operator delete[](void* memory) noexcept
{
    std::free(memory);
}

void operator delete[](void* memory, const std::nothrow_t&) noexcept
{
    std::free(memory);
}

void operator delete[](void* memory, std::size_t) noexcept
{
    std::free(memory);
}

int main()
{
    minisolver::SolverConfig config;
    config.print_level = minisolver::PrintLevel::NONE;
    config.enable_profiling = false;
    config.max_iters = 20;

    minisolver::MiniSolver<minisolver::CarModel, 4> solver(
        4, minisolver::Backend::CPU_SERIAL, config);
    if (solver.get_state_idx("x") != 0 || solver.get_control_idx("acc") != 0
        || solver.get_param_idx("L") != 6) {
        return 10;
    }
    if (solver.set_initial_state("x", 0.0) != minisolver::ApiStatus::OK
        || solver.set_initial_state("y", 0.0) != minisolver::ApiStatus::OK
        || solver.set_initial_state("theta", 0.0) != minisolver::ApiStatus::OK
        || solver.set_initial_state("v", 0.0) != minisolver::ApiStatus::OK) {
        return 11;
    }
    set_model_data(solver);
    solver.rollout_dynamics();

    allocation_count = 0;
    track_allocations = true;
    const minisolver::SolverStatus status = solver.solve();
    track_allocations = false;

    if (allocation_count != 0) {
        return 20;
    }
    if (status != minisolver::SolverStatus::OPTIMAL && status != minisolver::SolverStatus::FEASIBLE
        && status != minisolver::SolverStatus::MAX_ITER) {
        return 21;
    }

    const minisolver::SolverInfo& info = solver.get_info();
    if (!std::isfinite(info.unscaled_primal_inf) || !std::isfinite(info.dual_inf)
        || !std::isfinite(info.complementarity_inf)) {
        return 22;
    }

    return 0;
}
