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
    using Knot = KnotPoint<double, 4, 2, 5, 13>;
    using TrajArray = std::array<Knot, 3>; // N=2

    TrajArray traj;
    const int N = 2;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].Q.setIdentity();
        traj[k].R.setIdentity();
        // Make Quu indefinite (non-SPD) in a controlled way.
        traj[k].R(1, 1) = -1000.0;

        traj[k].A.setIdentity();
        traj[k].B.setZero();
        traj[k].B(0, 0) = 1.0;
        traj[k].B(1, 1) = 1.0;

        traj[k].x.setZero();
        traj[k].u.setZero();
    }

    // Inject a terminal gradient so the recursion produces a meaningful feedback gain.
    traj[N].q(0) = 1.0;

    SolverConfig config;
    config.reg_min = 1e-9;
    // Keep default singular_threshold (1e-4). The indefinite block should be rejected regardless.

    RiccatiSolver<TrajArray, CarModel> solver;
    LinearSolveResult result
        = solver.solve(traj, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.degraded_step);
    EXPECT_EQ(result.degraded_riccati_freeze_count, 0);
}

TEST(RiccatiTest, OffDiagonalIndefiniteQuuFailsInsteadOfFreezingNegativeCurvature)
{
    using Knot = KnotPoint<double, 4, 2, 5, 13>;
    using TrajArray = std::array<Knot, 3>;

    TrajArray traj;
    const int N = 2;
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].Q.setIdentity();
        traj[k].R.setIdentity();
        traj[k].R(0, 1) = 2.0;
        traj[k].R(1, 0) = 2.0;
        traj[k].A.setIdentity();
        traj[k].B.setZero();
    }

    SolverConfig config;
    config.reg_min = 1e-9;

    RiccatiSolver<TrajArray, CarModel> solver;
    const LinearSolveResult result
        = solver.solve(traj, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    EXPECT_FALSE(result.ok);
    EXPECT_FALSE(result.degraded_step);
}

TEST(RiccatiTest, NearSemidefiniteQuuCanFreezeSingularControlDimension)
{
    using Knot = KnotPoint<double, 4, 2, 5, 13>;
    using TrajArray = std::array<Knot, 3>;

    TrajArray traj;
    const int N = 2;
    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].Q.setIdentity();
        traj[k].R.setZero();
        traj[k].R(0, 0) = 1.0;
        traj[k].R(1, 1) = -1e-9;
        traj[k].A.setIdentity();
        traj[k].B.setZero();
        traj[k].B(0, 0) = 1.0;
    }

    SolverConfig config;
    config.reg_min = 1e-9;
    config.singular_threshold = 1e-4;

    RiccatiSolver<TrajArray, CarModel> solver;
    const LinearSolveResult result
        = solver.solve(traj, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(result.ok);
    EXPECT_TRUE(result.degraded_step);
    EXPECT_EQ(result.degraded_riccati_freeze_count, N);

    EXPECT_NEAR(traj[1].d(1), 0.0, 1e-12);
    EXPECT_NEAR(traj[1].K(1, 0), 0.0, 1e-12);
    EXPECT_NEAR(traj[1].K(1, 1), 0.0, 1e-12);
}

// Mock Trajectory with N=2
// We test if Riccati solves a trivial Linear Quadratic problem correctly
TEST(RiccatiTest, TrivialLQR)
{
    using Knot = KnotPoint<double, 4, 2, 5, 13>;
    using TrajArray = std::array<Knot, 3>; // N=2 -> 0,1,2

    TrajArray traj;
    int N = 2;

    // Problem: min sum(x'x + u'u)
    // s.t. x_{k+1} = x_k + u_k
    // x0 = [1,0,0,0]

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        traj[k].Q.setIdentity();
        traj[k].R.setIdentity();

        // Simple Dynamics A=I, B=I (for first 2 dim)
        traj[k].A.setIdentity();
        traj[k].B.setZero();
        traj[k].B(0, 0) = 1.0;
        traj[k].B(1, 1) = 1.0;

        // Initial guess x=0, u=0
        traj[k].x.setZero();
        traj[k].u.setZero();
    }

    // Set initial state via "current state" (in Riccati, dx0 is constrained to 0 usually,
    // but here we solve for dx relative to current. Current x=0.
    // We want to simulate x0=1.
    // So we set traj[0].x = [0...], but actually Riccati linearizes around current traj.
    // If current traj is x=0, then dx is the state.
    // We want dx0 = 0? No, typically MPC solves for dx from x_current.
    // Here we test the KKT solver directly.
    // The KKT solver solves:
    // [H   A^T] [z]   [q]
    // [A    0 ] [lam] [b]
    // Riccati specifically solves the LQR subproblem.
    // It propagates gradients q back.
    // Let's set a gradient at k=N to see if it propagates.

    traj[N].q(0) = 1.0; // Gradient at terminal cost

    SolverConfig config;
    config.reg_min = 1e-9;

    RiccatiSolver<TrajArray, CarModel> solver;
    bool success = solver.solve(traj, N, 0.01, 1e-9, InertiaStrategy::REGULARIZATION, config);

    EXPECT_TRUE(success);

    // Check Feedback Gains
    // For scalar LQR with Q=1, R=1, A=1, B=1:
    // P = Q + A'PA - A'PB(R+B'PB)^-1 B'PA
    // P_N = 1
    // K_{N-1} = -(1 + 1*1*1)^-1 * 1*1*1 = -0.5
    // P_{N-1} = 1 + 1 - 1*0.5 = 1.5
    // Our B is only identity for first 2 dims.
    // So K(0,0) should be -0.5?
    // Let's check k=1 (N-1)

    // K is 2x4.
    // K(0,0) connects u0 to x0.
    EXPECT_NEAR(traj[1].K(0, 0), -0.5, 1e-5);
    EXPECT_NEAR(traj[1].K(1, 1), -0.5, 1e-5);

    // x2 and x3 are uncontrollable (B=0), so K should be 0 there?
    // P propagates A=I. So P_xx grows.
    EXPECT_NEAR(traj[1].K(0, 2), 0.0, 1e-5);
}
