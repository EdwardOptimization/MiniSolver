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

namespace {

template <int NU_DIM> struct MultiControlFactorReuseModel {
    static constexpr int NX = 4;
    static constexpr int NU = NU_DIM;
    static constexpr int NC = 2;
    static constexpr int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x0", "x1", "x2", "x3" };
    static constexpr std::array<const char*, 4> all_control_names = { "u0", "u1", "u2", "u3" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1 = { false, true };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false, false };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = false;
};

template <typename Model, int N>
void verify_factor_reuse_matches_full_solve(InertiaStrategy strategy, double reg)
{
    using SolverType = RiccatiSolver<Model, N>;
    typename SolverType::IterArray traj;
    typename SolverType::ProbArray prob;
    typename SolverType::LinArray lin;
    typename SolverType::DirArray dir_pred;
    typename SolverType::DirArray dir_reuse;
    typename SolverType::DirArray dir_full_ref;
    typename SolverType::AffSlackDualArray aff_sd;

    for (int k = 0; k <= N; ++k) {
        traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        for (int i = 0; i < Model::NX; ++i) {
            traj[k].x(i) = 0.2 * (k + 1) - 0.1 * i;
            traj[k].f_resid(i) = traj[k].x(i) + 0.03 * (i + 1);
            lin[k].q(i) = 0.5 * (i + 1) - 0.2 * k;
            lin[k].Q(i, i) = 2.0 + 0.3 * i;
        }
        for (int i = 0; i < Model::NU; ++i) {
            traj[k].u(i) = 0.05 * (i + 1);
            lin[k].r(i) = -0.15 * (i + 1) + 0.05 * k;
            lin[k].R(i, i) = 1.2 + 0.2 * i;
            lin[k].B(i % Model::NX, i) = 0.1 + 0.02 * i;
            lin[k].H(i, i % Model::NX) = 0.04 * (i + 1);
        }
        lin[k].A.setIdentity();
        if (Model::NX >= 2) {
            lin[k].A(0, 1) = 0.1;
        }

        traj[k].s(0) = 0.8 + 0.1 * k;
        traj[k].lam(0) = 0.4 + 0.05 * k;
        traj[k].g_val(0) = -0.75;
        lin[k].C(0, 0) = 1.0;
        lin[k].D(0, 0) = 0.3;

        traj[k].s(1) = 0.6 + 0.1 * k;
        traj[k].soft_s(1) = 0.5 + 0.05 * k;
        traj[k].lam(1) = 1.5;
        traj[k].g_val(1) = -0.05;
        prob[k].l1_weight(1) = 5.0;
        lin[k].C(1, 1 % Model::NX) = -0.7;
        lin[k].D(1, Model::NU - 1) = 0.25;
    }

    SolverConfig config;
    config.reg_min = 1e-9;
    config.enable_defect_correction = true;

    SolverType solver_reuse;
    const LinearSolveResult pred_res
        = solver_reuse.solve(traj, prob, lin, dir_pred, N, 0.0, reg, strategy, config);
    ASSERT_TRUE(pred_res.ok);

    for (int k = 0; k <= N; ++k) {
        aff_sd[k].ds = dir_pred[k].ds;
        aff_sd[k].dlam = dir_pred[k].dlam;
        aff_sd[k].dsoft_s = dir_pred[k].dsoft_s;
    }

    const double mu_target = 0.035;
    const LinearSolveResult reuse_res = solver_reuse.solve_with_factors(
        traj, prob, lin, dir_reuse, N, mu_target, config, &aff_sd);
    ASSERT_TRUE(reuse_res.ok);

    RiccatiWorkspace<Model::NX, Model::NU, Model::NC, N> ref_ws;
    const LinearSolveResult full_res = cpu_serial_factor_and_solve<Model, N>(
        traj, prob, lin, dir_full_ref, N, mu_target, reg, strategy, config, ref_ws, &aff_sd);
    ASSERT_TRUE(full_res.ok);

    for (int k = 0; k <= N; ++k) {
        for (int i = 0; i < Model::NX; ++i) {
            EXPECT_NEAR(dir_reuse[k].dx(i), dir_full_ref[k].dx(i), 1e-12);
        }
        for (int i = 0; i < Model::NU; ++i) {
            EXPECT_NEAR(dir_reuse[k].du(i), dir_full_ref[k].du(i), 1e-12);
        }
        for (int i = 0; i < Model::NC; ++i) {
            EXPECT_NEAR(dir_reuse[k].ds(i), dir_full_ref[k].ds(i), 1e-12);
            EXPECT_NEAR(dir_reuse[k].dlam(i), dir_full_ref[k].dlam(i), 1e-12);
            EXPECT_NEAR(dir_reuse[k].dsoft_s(i), dir_full_ref[k].dsoft_s(i), 1e-12);
        }
    }
}

} // namespace

TEST(RiccatiTest, SolveWithFactorsMatchesFullRefactorizationSmallAndLargeControl)
{
    verify_factor_reuse_matches_full_solve<MultiControlFactorReuseModel<2>, 4>(
        InertiaStrategy::REGULARIZATION, 1e-6);
    verify_factor_reuse_matches_full_solve<MultiControlFactorReuseModel<4>, 4>(
        InertiaStrategy::REGULARIZATION, 1e-6);
    verify_factor_reuse_matches_full_solve<MultiControlFactorReuseModel<4>, 4>(
        InertiaStrategy::SATURATION, 1e-4);
}
