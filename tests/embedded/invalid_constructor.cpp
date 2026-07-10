#include "car_model.h"
#include "minisolver/solver/solver.h"

int main(int argc, char** argv)
{
    if (argc != 2) {
        return 2;
    }

    minisolver::SolverConfig config;
    config.print_level = minisolver::PrintLevel::NONE;
    if (argv[1][0] == 'h') {
        minisolver::MiniSolver<minisolver::CarModel, 4> solver(
            5, minisolver::Backend::CPU_SERIAL, config);
        (void)solver;
        return 0;
    }
    if (argv[1][0] == 'c') {
        config.max_iters = -1;
        minisolver::MiniSolver<minisolver::CarModel, 4> solver(
            4, minisolver::Backend::CPU_SERIAL, config);
        (void)solver;
        return 0;
    }
    if (argv[1][0] == 'i') {
        config.integrator = minisolver::IntegratorType::DISCRETE;
        minisolver::MiniSolver<minisolver::CarModel, 4> solver(
            4, minisolver::Backend::CPU_SERIAL, config);
        (void)solver;
        return 0;
    }
    return 3;
}
