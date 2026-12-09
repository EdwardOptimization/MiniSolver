#include "../examples/01_car_tutorial/generated/car_model.h"
#include "minisolver/algorithms/riccati_solver.h"
#include <gtest/gtest.h>

using namespace minisolver;

TEST(RiccatiTest, FastInverseRejectsNonSPD)
{
    {
        MSMat<double, 1, 1> A;
        MSMat<double, 1, 1> A_inv;
        A(0, 0) = -1.0;
        EXPECT_FALSE(fast_inverse(A, A_inv, 1e-12));
    }
    {
        // det != 0 but indefinite -> must be rejected for SPD-only path.
        MSMat<double, 2, 2> A;
        MSMat<double, 2, 2> A_inv;
        A(0, 0) = 1.0;
        A(0, 1) = 2.0;
        A(1, 0) = 2.0;
        A(1, 1) = 1.0;
        EXPECT_FALSE(fast_inverse(A, A_inv, 1e-12));
    }
}

TEST(RiccatiTest, StronglyIndefiniteQuuFailsInsteadOfFreezingNegativeCurvature)
{
    constexpr int N = 2;
    using SolverType = RiccatiSolver<CarModel, N>;

    SolverType::IterArray traj;
    SolverType::ProbArray prob;
    SolverType::LinArray lin;
    SolverType::DirArray dir;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        lin[k].Q.setIdentity();
        lin[k].R.setIdentity();
        // Make Quu indefinite (non-SPD) in a controlled way.
        lin[k].R(1, 1) = -1000.0;

        lin[k].A.setIdentity();
        lin[k].B.setZero();
        lin[k].B(0, 0) = 1.0;
        lin[k].B(1, 1) = 1.0;
    }

    // Inject a terminal gradient so the recursion produces a meaningful feedback gain.
    lin[N].q(0) = 1.0;

    SolverConfig config;
    config.reg_min = 1e-9;

    SolverType solver;
    LinearSolveResult result = solver.solve(
        traj, prob, lin, dir, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.degraded_step);
    EXPECT_EQ(result.degraded_riccati_freeze_count, 0);
}

TEST(RiccatiTest, OffDiagonalIndefiniteQuuFailsInsteadOfFreezingNegativeCurvature)
{
    constexpr int N = 2;
    using SolverType = RiccatiSolver<CarModel, N>;

    SolverType::IterArray traj;
    SolverType::ProbArray prob;
    SolverType::LinArray lin;
    SolverType::DirArray dir;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        lin[k].Q.setIdentity();
        lin[k].R.setIdentity();
        lin[k].R(0, 1) = 2.0;
        lin[k].R(1, 0) = 2.0;
        lin[k].A.setIdentity();
        lin[k].B.setZero();
    }

    SolverConfig config;
    config.reg_min = 1e-9;

    SolverType solver;
    const LinearSolveResult result = solver.solve(
        traj, prob, lin, dir, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.degraded_step);
}

TEST(RiccatiTest, NearSemidefiniteQuuCanFreezeSingularControlDimension)
{
    constexpr int N = 2;
    using SolverType = RiccatiSolver<CarModel, N>;

    SolverType::IterArray traj;
    SolverType::ProbArray prob;
    SolverType::LinArray lin;
    SolverType::DirArray dir;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        lin[k].Q.setIdentity();
        lin[k].R.setZero();
        lin[k].R(0, 0) = 1.0;
        lin[k].R(1, 1) = -1e-9;
        lin[k].A.setIdentity();
        lin[k].B.setZero();
        lin[k].B(0, 0) = 1.0;
    }

    SolverConfig config;
    config.reg_min = 1e-9;
    config.singular_threshold = 1e-4;

    SolverType solver;
    const LinearSolveResult result = solver.solve(
        traj, prob, lin, dir, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(result.ok);
    EXPECT_TRUE(result.degraded_step);
    EXPECT_EQ(result.degraded_riccati_freeze_count, N);

    EXPECT_NEAR(solver.workspace.stages[1].d(1), 0.0, 1e-12);
    EXPECT_NEAR(solver.workspace.stages[1].K(1, 0), 0.0, 1e-12);
    EXPECT_NEAR(solver.workspace.stages[1].K(1, 1), 0.0, 1e-12);
}

// Mock Trajectory with N=2
// We test if Riccati solves a trivial Linear Quadratic problem correctly
TEST(RiccatiTest, TrivialLQR)
{
    constexpr int N = 2;
    using SolverType = RiccatiSolver<CarModel, N>;

    SolverType::IterArray traj;
    SolverType::ProbArray prob;
    SolverType::LinArray lin;
    SolverType::DirArray dir;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        lin[k].Q.setIdentity();
        lin[k].R.setIdentity();

        // Simple Dynamics A=I, B=I (for first 2 dim)
        lin[k].A.setIdentity();
        lin[k].B.setZero();
        lin[k].B(0, 0) = 1.0;
        lin[k].B(1, 1) = 1.0;
    }

    lin[N].q(0) = 1.0; // Gradient at terminal cost

    SolverConfig config;
    config.reg_min = 1e-9;

    SolverType solver;
    const LinearSolveResult result = solver.solve(
        traj, prob, lin, dir, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);

    EXPECT_TRUE(result.ok);

    // K is 2x4.
    // K(0,0) connects u0 to x0.
    EXPECT_NEAR(solver.workspace.stages[1].K(0, 0), -0.5, 1e-5);
    EXPECT_NEAR(solver.workspace.stages[1].K(1, 1), -0.5, 1e-5);

    // x2 and x3 are uncontrollable (B=0), so K should be 0 there.
    EXPECT_NEAR(solver.workspace.stages[1].K(0, 2), 0.0, 1e-5);
}
