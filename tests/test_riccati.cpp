#include "minisolver/algorithms/riccati_solver.h"
#include "minisolver/debug/solver_snapshot.h"
#include "minisolver/solver/solver.h"
#include <cstdio>
#include <gtest/gtest.h>

using namespace minisolver;

namespace {
struct UnconstrainedRiccatiMockModel {
    static constexpr int NX = 4;
    static constexpr int NU = 2;
    static constexpr int NC = 5;
    static constexpr int NP = 13;

    static constexpr std::array<bool, NC> constraint_has_l1 = { false, false, false, false, false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false, false, false, false, false };
    static constexpr bool any_l1_constraints = false;
    static constexpr bool any_l2_constraints = false;
};
} // namespace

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
    using SolverType = RiccatiSolver<UnconstrainedRiccatiMockModel, N>;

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
    using SolverType = RiccatiSolver<UnconstrainedRiccatiMockModel, N>;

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
    using SolverType = RiccatiSolver<UnconstrainedRiccatiMockModel, N>;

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
    using SolverType = RiccatiSolver<UnconstrainedRiccatiMockModel, N>;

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

namespace {
struct CountingFusedSocModel {
    static constexpr int NX = 2;
    static constexpr int NU = 2;
    static constexpr int NC = 3;
    static constexpr int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x0", "x1" };
    static constexpr std::array<const char*, NU> control_names = { "u0", "u1" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1 = { false, true, false };
    static constexpr std::array<bool, NC> constraint_has_l2 = { false, false, true };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;
    static constexpr IntegratorType generated_integrator = IntegratorType::EULER_EXPLICIT;

    inline static int fused_calls = 0;

    template <typename T>
    static void compute_fused_riccati_step(const MSMat<T, NX, NX>& Vxx, const MSVec<T, NX>& Vx,
        const StageLinearization<T, NX, NU, NC>& lin, StageRiccatiWorkspace<T, NX, NU, NC>& ric)
    {
        ++fused_calls;
        ric.Q_bar += lin.A.transpose() * Vxx * lin.A;
        ric.R_bar += lin.B.transpose() * Vxx * lin.B;
        ric.H_bar += lin.B.transpose() * Vxx * lin.A;
        ric.q_bar += lin.A.transpose() * Vx;
        ric.r_bar += lin.B.transpose() * Vx;
    }
};
} // namespace

TEST(RiccatiTest, SocSolveReusesActiveFactorizationWithoutRefactorizing)
{
    constexpr int N = 3;
    using SolverType = RiccatiSolver<CountingFusedSocModel, N>;
    typename SolverType::IterArray active_traj;
    typename SolverType::IterArray trial_traj;
    typename SolverType::ProbArray prob;
    typename SolverType::LinArray lin;
    typename SolverType::DirArray dir_main;
    typename SolverType::DirArray dir_soc;

    for (int k = 0; k <= N; ++k) {
        active_traj[k].set_zero();
        trial_traj[k].set_zero();
        prob[k].set_zero();
        lin[k].set_zero();

        active_traj[k].x(0) = 0.2 * k;
        active_traj[k].x(1) = -0.1 * k;
        active_traj[k].f_resid(0) = active_traj[k].x(0) + 0.015 * (k + 1);
        active_traj[k].f_resid(1) = active_traj[k].x(1) - 0.01 * (k + 1);
        trial_traj[k].x(0) = 0.25 * k + 0.05;
        trial_traj[k].x(1) = -0.12 * k + 0.02;
        trial_traj[k].f_resid(0) = trial_traj[k].x(0) + 0.04;
        trial_traj[k].f_resid(1) = trial_traj[k].x(1) - 0.03;

        lin[k].A.setIdentity();
        lin[k].A(0, 1) = 0.1;
        lin[k].B.setIdentity();
        lin[k].Q.setIdentity();
        lin[k].R.setIdentity();
        lin[k].q(0) = 0.2;
        lin[k].q(1) = -0.1;
        if (k < N) {
            lin[k].r(0) = 0.05;
            lin[k].r(1) = -0.08;
        }

        // Row 0: hard; Row 1: pure L1; Row 2: pure L2
        active_traj[k].s(0) = 0.8;
        active_traj[k].lam(0) = 0.4;
        active_traj[k].g_val(0) = -0.65;
        trial_traj[k].s(0) = 0.55;
        trial_traj[k].lam(0) = 0.65;
        trial_traj[k].g_val(0) = -0.40;
        lin[k].C(0, 0) = 1.0;
        lin[k].D(0, 0) = 0.2;

        prob[k].l1_weight(1) = 6.0;
        active_traj[k].s(1) = 0.7;
        active_traj[k].soft_s(1) = 0.5;
        active_traj[k].lam(1) = 1.2;
        active_traj[k].g_val(1) = -0.12;
        trial_traj[k].s(1) = 0.45;
        trial_traj[k].soft_s(1) = 0.35;
        trial_traj[k].lam(1) = 1.6;
        trial_traj[k].g_val(1) = 0.05;
        lin[k].C(1, 1) = -0.8;
        lin[k].D(1, 1) = 0.3;

        prob[k].l2_weight(2) = 20.0;
        active_traj[k].s(2) = 0.9;
        active_traj[k].lam(2) = 0.5;
        active_traj[k].g_val(2) = -0.70;
        trial_traj[k].s(2) = 0.6;
        trial_traj[k].lam(2) = 0.75;
        trial_traj[k].g_val(2) = -0.25;
        lin[k].C(2, 0) = 0.4;
        lin[k].C(2, 1) = 0.6;
    }

    SolverConfig config;
    config.integrator = IntegratorType::EULER_EXPLICIT;
    config.enable_defect_correction = true;

    CountingFusedSocModel::fused_calls = 0;
    SolverType solver;
    const double mu = 0.05;
    const double reg = 0.0; // zero reg to verify exact unregularized IPOPT Eq. (27) KKT equations
    const double soc_alpha = 0.65;

    const LinearSolveResult main_res = solver.solve(
        active_traj, prob, lin, dir_main, N, mu, reg, InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(main_res.ok);
    EXPECT_EQ(CountingFusedSocModel::fused_calls, N);

    const LinearSolveResult soc_res = solver.solve_soc(active_traj, prob, lin, trial_traj,
        soc_alpha, dir_main, dir_soc, N, mu, reg, InertiaStrategy::REGULARIZATION, config);
    ASSERT_TRUE(soc_res.ok);
    EXPECT_EQ(CountingFusedSocModel::fused_calls, N)
        << "solve_soc must reuse the active Riccati factorization without re-running backward "
           "matrix products";

    // 1. Verify exact IPOPT Eq. (27) KKT satisfaction for arbitrary soc_alpha in (0, 1]
    std::array<MSVec<double, 2>, N + 1> nu;
    nu[N] = lin[N].q + lin[N].Q * dir_soc[N].dx
        + lin[N].C.transpose() * (active_traj[N].lam + dir_soc[N].dlam);
    for (int k = N - 1; k >= 0; --k) {
        const MSVec<double, 2> stat_u = lin[k].r + lin[k].H * dir_soc[k].dx
            + lin[k].R * dir_soc[k].du
            + lin[k].D.transpose() * (active_traj[k].lam + dir_soc[k].dlam)
            + lin[k].B.transpose() * nu[k + 1];
        EXPECT_NEAR(stat_u(0), 0.0, 1e-11);
        EXPECT_NEAR(stat_u(1), 0.0, 1e-11);

        nu[k] = lin[k].q + lin[k].Q * dir_soc[k].dx + lin[k].H.transpose() * dir_soc[k].du
            + lin[k].C.transpose() * (active_traj[k].lam + dir_soc[k].dlam)
            + lin[k].A.transpose() * nu[k + 1];
    }

    for (int k = 0; k <= N; ++k) {
        const MSVec<double, 3> cstep = lin[k].C * dir_soc[k].dx + lin[k].D * dir_soc[k].du;
        // Hard row IPOPT Eq. (27): C dx + D du + ds == -(alpha * r_active + r_trial)
        const double r_hard_soc = soc_alpha * (active_traj[k].g_val(0) + active_traj[k].s(0))
            + (trial_traj[k].g_val(0) + trial_traj[k].s(0));
        EXPECT_NEAR(cstep(0) + dir_soc[k].ds(0) + r_hard_soc, 0.0, 1e-11);

        // L1 row IPOPT Eq. (27): C dx + D du + ds - dsoft_s == -(alpha * r_active + r_trial)
        const double r_l1_soc
            = soc_alpha * (active_traj[k].g_val(1) + active_traj[k].s(1) - active_traj[k].soft_s(1))
            + (trial_traj[k].g_val(1) + trial_traj[k].s(1) - trial_traj[k].soft_s(1));
        EXPECT_NEAR(cstep(1) + dir_soc[k].ds(1) - dir_soc[k].dsoft_s(1) + r_l1_soc, 0.0, 1e-11);

        // L2 row IPOPT Eq. (27): C dx + D du + ds - dlam / w == -(alpha * r_active + r_trial)
        const double w2 = prob[k].l2_weight(2);
        const double r_l2_soc = soc_alpha
                * (active_traj[k].g_val(2) + active_traj[k].s(2) - active_traj[k].lam(2) / w2)
            + (trial_traj[k].g_val(2) + trial_traj[k].s(2) - trial_traj[k].lam(2) / w2);
        EXPECT_NEAR(cstep(2) + dir_soc[k].ds(2) - dir_soc[k].dlam(2) / w2 + r_l2_soc, 0.0, 1e-11);

        // Exact active complementarity preservation across all 3 row types
        for (int i = 0; i < 3; ++i) {
            const double comp_lhs = active_traj[k].s(i) * dir_soc[k].dlam(i)
                + active_traj[k].lam(i) * dir_soc[k].ds(i);
            const double comp_rhs = -(active_traj[k].s(i) * active_traj[k].lam(i) - mu);
            EXPECT_NEAR(comp_lhs, comp_rhs, 1e-11);
        }

        if (k < N) {
            const MSVec<double, 2> defect_soc
                = (active_traj[k].f_resid - active_traj[k + 1].x) * soc_alpha
                + (trial_traj[k].f_resid - trial_traj[k + 1].x);
            const MSVec<double, 2> dyn_res = lin[k].A * dir_soc[k].dx + lin[k].B * dir_soc[k].du
                + defect_soc - dir_soc[k + 1].dx;
            EXPECT_NEAR(dyn_res(0), 0.0, 1e-11);
            EXPECT_NEAR(dyn_res(1), 0.0, 1e-11);
        }
    }

    // 2. Verify exact zero-perturbation (dir_soc == dir_main) on affine dynamics & constraints for
    // alpha < 1
    const double affine_alpha = 0.4;
    for (int k = 0; k <= N; ++k) {
        trial_traj[k].x = active_traj[k].x + dir_main[k].dx * affine_alpha;
        if (k < N) {
            trial_traj[k].u = active_traj[k].u + dir_main[k].du * affine_alpha;
            trial_traj[k].f_resid = active_traj[k].f_resid
                + (lin[k].A * dir_main[k].dx + lin[k].B * dir_main[k].du) * affine_alpha;
        } else {
            trial_traj[k].u.setZero();
            trial_traj[k].f_resid.setZero();
        }
        trial_traj[k].s = active_traj[k].s + dir_main[k].ds * affine_alpha;
        trial_traj[k].lam = active_traj[k].lam + dir_main[k].dlam * affine_alpha;
        trial_traj[k].soft_s = active_traj[k].soft_s + dir_main[k].dsoft_s * affine_alpha;
        trial_traj[k].g_val = active_traj[k].g_val
            + (lin[k].C * dir_main[k].dx + lin[k].D * dir_main[k].du) * affine_alpha;
    }

    ASSERT_TRUE(solver
                    .solve_soc(active_traj, prob, lin, trial_traj, affine_alpha, dir_main, dir_soc,
                        N, mu, reg, InertiaStrategy::REGULARIZATION, config)
                    .ok);
    EXPECT_EQ(CountingFusedSocModel::fused_calls, N);
    for (int k = 0; k <= N; ++k) {
        EXPECT_LT(MatOps::norm_inf(dir_soc[k].dx - dir_main[k].dx), 1e-13);
        if (k < N) {
            EXPECT_LT(MatOps::norm_inf(dir_soc[k].du - dir_main[k].du), 1e-13);
        }
        EXPECT_LT(MatOps::norm_inf(dir_soc[k].ds - dir_main[k].ds), 1e-13);
        EXPECT_LT(MatOps::norm_inf(dir_soc[k].dlam - dir_main[k].dlam), 1e-13);
        EXPECT_LT(MatOps::norm_inf(dir_soc[k].dsoft_s - dir_main[k].dsoft_s), 1e-13);
    }
}

namespace {

template <bool UseBoxExtraction, bool IncludeNonlinearObstacle> struct BoxExtractionParityBase {
    static const int NX = 2;
    static const int NU = 2;
    static const int NC = IncludeNonlinearObstacle ? 5 : 4;
    static const int NP = 3;

    static constexpr std::array<const char*, NX> state_names = { "x0", "x1" };
    static constexpr std::array<const char*, NU> control_names = { "u0", "u1" };
    static constexpr std::array<const char*, NP> param_names = { "p_ub", "p_l1", "p_l2" };

    // Row 0: Hard BOX_STATE (x0 - p_ub <= 0, coeff +1.0)
    // Row 1: Pure L1 soft BOX_STATE (-2.0 * x1 - 0.1 <= 0, coeff -2.0)
    // Row 2: Pure L2 soft BOX_CONTROL (1.5 * u0 - 0.2 <= 0, coeff +1.5)
    // Row 3: Mixed L1+L2 soft BOX_CONTROL (-u1 - 0.3 <= 0, coeff -1.0)
    // Row 4 (optional): Hard GENERAL curved obstacle (2.0 * x0^2 - x1 - 0.15 <= 0)
    static constexpr std::array<bool, NC> make_l1_flags()
    {
        if constexpr (IncludeNonlinearObstacle) {
            return { false, true, false, true, false };
        } else {
            return { false, true, false, true };
        }
    }
    static constexpr std::array<bool, NC> make_l2_flags()
    {
        if constexpr (IncludeNonlinearObstacle) {
            return { false, false, true, true, false };
        } else {
            return { false, false, true, true };
        }
    }

    static constexpr std::array<bool, NC> constraint_has_l1 = make_l1_flags();
    static constexpr std::array<bool, NC> constraint_has_l2 = make_l2_flags();
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight.setZero();
        prob.l2_weight.setZero();
        prob.l1_weight(1) = prob.p(1);
        prob.l2_weight(2) = prob.p(2);
        prob.l1_weight(3) = T(0.8) * prob.p(1);
        prob.l2_weight(3) = T(0.5) * prob.p(2);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = x(0) + dt * (T(0.9) * x(1) + u(0));
        xn(1) = x(1) + dt * (-T(0.2) * x(0) + u(1));
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        const T dx0 = iter.x(0) - T(0.8);
        const T dx1 = iter.x(1) + T(0.3);
        iter.cost_unscaled = T(3.0) * dx0 * dx0 + T(2.5) * dx1 * dx1
            + T(0.4) * iter.u(0) * iter.u(0) + T(0.6) * iter.u(1) * iter.u(1);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = iter.x(0) - prob.p(0);
        iter.g_unscaled(1) = -T(2.0) * iter.x(1) - T(0.1);
        iter.g_unscaled(2) = T(1.5) * iter.u(0) - T(0.2);
        iter.g_unscaled(3) = -iter.u(1) - T(0.3);
        if constexpr (IncludeNonlinearObstacle) {
            iter.g_unscaled(4) = T(2.0) * iter.x(0) * iter.x(0) - iter.x(1) - T(0.15);
        }
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        const T dx0 = iter.x(0) - T(0.8);
        const T dx1 = iter.x(1) + T(0.3);
        iter.cost_unscaled = T(3.0) * dx0 * dx0 + T(2.5) * dx1 * dx1;
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = iter.x(0) - prob.p(0);
        iter.g_unscaled(1) = -T(2.0) * iter.x(1) - T(0.1);
        iter.g_unscaled(2) = -T(0.2);
        iter.g_unscaled(3) = -T(0.3);
        if constexpr (IncludeNonlinearObstacle) {
            iter.g_unscaled(4) = T(2.0) * iter.x(0) * iter.x(0) - iter.x(1) - T(0.15);
        }
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T, int NCGen>
    static void fill_common_cost_derivatives(const StageIterate<T, NX, NU, NC>& iter,
        StageLinearization<T, NX, NU, NC, NCGen>& lin, bool is_terminal)
    {
        lin.q(0) = T(6.0) * (iter.x(0) - T(0.8));
        lin.q(1) = T(5.0) * (iter.x(1) + T(0.3));
        lin.Q.setZero();
        lin.Q(0, 0) = T(6.0);
        lin.Q(1, 1) = T(5.0);
        lin.H.setZero();
        if (is_terminal) {
            lin.r.setZero();
            lin.R.setZero();
        } else {
            lin.r(0) = T(0.8) * iter.u(0);
            lin.r(1) = T(1.2) * iter.u(1);
            lin.R.setZero();
            lin.R(0, 0) = T(0.8);
            lin.R(1, 1) = T(1.2);
        }
    }
};

template <bool UseBoxExtraction, bool IncludeNonlinearObstacle> struct BoxExtractionParityModel;

template <bool IncludeNonlinearObstacle>
struct BoxExtractionParityModel<false, IncludeNonlinearObstacle>
    : BoxExtractionParityBase<false, IncludeNonlinearObstacle> {
    using Base = BoxExtractionParityBase<false, IncludeNonlinearObstacle>;
    using Base::NC;
    using Base::NP;
    using Base::NU;
    using Base::NX;

    static constexpr std::uint64_t model_fingerprint
        = IncludeNonlinearObstacle ? 0x9911223344556677ull : 0x8811223344556677ull;

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.A(0, 1) = T(0.9) * dt;
        lin.A(1, 0) = -T(0.2) * dt;
        lin.B.setZero();
        lin.B(0, 0) = dt;
        lin.B(1, 1) = dt;
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        Base::fill_common_cost_derivatives(iter, lin, false);
        if constexpr (Mode == 1 && IncludeNonlinearObstacle) {
            lin.Q(0, 0) += T(4.0) * iter.lam(4);
        }
        lin.C.setZero();
        lin.D.setZero();
        lin.C(0, 0) = T(1.0);
        lin.C(1, 1) = T(-2.0);
        lin.D(2, 0) = T(1.5);
        lin.D(3, 1) = T(-1.0);
        if constexpr (IncludeNonlinearObstacle) {
            lin.C(4, 0) = T(4.0) * iter.x(0);
            lin.C(4, 1) = T(-1.0);
        }
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        Base::fill_common_cost_derivatives(iter, lin, true);
        if constexpr (Mode == 1 && IncludeNonlinearObstacle) {
            lin.Q(0, 0) += T(4.0) * iter.lam(4);
        }
        lin.C.setZero();
        lin.D.setZero();
        lin.C(0, 0) = T(1.0);
        lin.C(1, 1) = T(-2.0);
        if constexpr (IncludeNonlinearObstacle) {
            lin.C(4, 0) = T(4.0) * iter.x(0);
            lin.C(4, 1) = T(-1.0);
        }
    }
};

template <bool IncludeNonlinearObstacle>
struct BoxExtractionParityModel<true, IncludeNonlinearObstacle>
    : BoxExtractionParityBase<true, IncludeNonlinearObstacle> {
    using Base = BoxExtractionParityBase<true, IncludeNonlinearObstacle>;
    using Base::NC;
    using Base::NP;
    using Base::NU;
    using Base::NX;

    static const int NC_BOX = 4;
    static const int NC_GEN = IncludeNonlinearObstacle ? 1 : 0;
    static constexpr std::uint64_t model_fingerprint
        = IncludeNonlinearObstacle ? 0x9911223344556677ull : 0x8811223344556677ull;

    static constexpr std::array<ConstraintRowMeta, NC> make_row_meta()
    {
        if constexpr (IncludeNonlinearObstacle) {
            return { {
                ConstraintRowMeta { ConstraintRowKind::BOX_STATE, 0, 1.0 },
                ConstraintRowMeta { ConstraintRowKind::BOX_STATE, 1, -2.0 },
                ConstraintRowMeta { ConstraintRowKind::BOX_CONTROL, 0, 1.5 },
                ConstraintRowMeta { ConstraintRowKind::BOX_CONTROL, 1, -1.0 },
                ConstraintRowMeta { ConstraintRowKind::GENERAL, 0, 0.0 },
            } };
        } else {
            return { {
                ConstraintRowMeta { ConstraintRowKind::BOX_STATE, 0, 1.0 },
                ConstraintRowMeta { ConstraintRowKind::BOX_STATE, 1, -2.0 },
                ConstraintRowMeta { ConstraintRowKind::BOX_CONTROL, 0, 1.5 },
                ConstraintRowMeta { ConstraintRowKind::BOX_CONTROL, 1, -1.0 },
            } };
        }
    }
    static constexpr std::array<ConstraintRowMeta, NC> constraint_row_meta = make_row_meta();

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC, NC_GEN>& lin)
    {
        lin.A.setIdentity();
        lin.A(0, 1) = T(0.9) * dt;
        lin.A(1, 0) = -T(0.2) * dt;
        lin.B.setZero();
        lin.B(0, 0) = dt;
        lin.B(1, 1) = dt;
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC, NC_GEN>& lin)
    {
        Base::fill_common_cost_derivatives(iter, lin, false);
        if constexpr (Mode == 1 && IncludeNonlinearObstacle) {
            lin.Q(0, 0) += T(4.0) * iter.lam(4);
        }
        if constexpr (IncludeNonlinearObstacle) {
            lin.C.setZero();
            lin.D.setZero();
            lin.C(0, 0) = T(4.0) * iter.x(0);
            lin.C(0, 1) = T(-1.0);
        }
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC, NC_GEN>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        Base::fill_common_cost_derivatives(iter, lin, true);
        if constexpr (Mode == 1 && IncludeNonlinearObstacle) {
            lin.Q(0, 0) += T(4.0) * iter.lam(4);
        }
        if constexpr (IncludeNonlinearObstacle) {
            lin.C.setZero();
            lin.D.setZero();
            lin.C(0, 0) = T(4.0) * iter.x(0);
            lin.C(0, 1) = T(-1.0);
        }
    }
};

template <bool IncludeNonlinearObstacle>
void verify_box_vs_dense_parity(const SolverConfig& cfg, bool test_snapshot_roundtrip = false)
{
    constexpr int N = 8;
    constexpr int MAX_N = 10;
    using DenseModel = BoxExtractionParityModel<false, IncludeNonlinearObstacle>;
    using BoxModel = BoxExtractionParityModel<true, IncludeNonlinearObstacle>;

    MiniSolver<DenseModel, MAX_N> dense_solver(N, Backend::CPU_SERIAL, cfg);
    MiniSolver<BoxModel, MAX_N> box_solver(N, Backend::CPU_SERIAL, cfg);

    auto configure_case = [&](auto& s) {
        ASSERT_EQ(s.set_dt(0.1), ApiStatus::OK);
        ASSERT_EQ(s.set_initial_state({ -0.20, 0.60 }), ApiStatus::OK);
        for (int k = 0; k <= N; ++k) {
            ASSERT_EQ(s.set_parameter(k, "p_ub", 0.35), ApiStatus::OK);
            ASSERT_EQ(s.set_parameter(k, "p_l1", 18.0), ApiStatus::OK);
            ASSERT_EQ(s.set_parameter(k, "p_l2", 35.0), ApiStatus::OK);
            if (k < N) {
                ASSERT_EQ(s.set_control_guess(k, 0, 0.85), ApiStatus::OK);
                ASSERT_EQ(s.set_control_guess(k, 1, -1.50), ApiStatus::OK);
            }
        }
        s.rollout_dynamics();
    };

    configure_case(dense_solver);
    configure_case(box_solver);

    const SolverStatus st_dense = dense_solver.solve();
    const SolverStatus st_box = box_solver.solve();
    const SolverInfo& info_dense = dense_solver.get_info();
    const SolverInfo& info_box = box_solver.get_info();

    EXPECT_EQ(st_dense, SolverStatus::OPTIMAL);
    EXPECT_EQ(st_box, st_dense);
    EXPECT_EQ(info_box.iterations, info_dense.iterations);
    EXPECT_EQ(info_box.soc_attempt_count, info_dense.soc_attempt_count);
    EXPECT_EQ(info_box.soc_accept_count, info_dense.soc_accept_count);
    EXPECT_EQ(info_box.restoration_attempt_count, info_dense.restoration_attempt_count);
    EXPECT_NEAR(info_box.unscaled_primal_inf, info_dense.unscaled_primal_inf, 1e-13);
    EXPECT_NEAR(info_box.dual_inf, info_dense.dual_inf, 1e-12);

    for (int k = 0; k <= N; ++k) {
        for (int i = 0; i < DenseModel::NX; ++i) {
            EXPECT_NEAR(box_solver.get_state(k, i), dense_solver.get_state(k, i), 1e-13);
        }
        if (k < N) {
            for (int i = 0; i < DenseModel::NU; ++i) {
                EXPECT_NEAR(box_solver.get_control(k, i), dense_solver.get_control(k, i), 1e-13);
            }
        }
        for (int i = 0; i < DenseModel::NC; ++i) {
            EXPECT_NEAR(box_solver.get_slack(k, i), dense_solver.get_slack(k, i), 1e-12);
            EXPECT_NEAR(box_solver.get_dual(k, i), dense_solver.get_dual(k, i), 1e-12);
            EXPECT_NEAR(
                box_solver.get_constraint_val(k, i), dense_solver.get_constraint_val(k, i), 1e-13);
        }
    }

    if (test_snapshot_roundtrip) {
        const char* snap_path = "box_extraction_parity_test.msnap";
        const auto snap = SolverSnapshotIO<BoxModel, MAX_N>::capture_snapshot(box_solver);
        ASSERT_TRUE((SolverSnapshotIO<BoxModel, MAX_N>::save_snapshot(snap_path, snap)));
        MiniSolver<BoxModel, MAX_N> loaded_solver(1, Backend::CPU_SERIAL);
        ASSERT_TRUE((SolverSnapshotIO<BoxModel, MAX_N>::load_case(snap_path, loaded_solver)));
        std::remove(snap_path);
        for (int k = 0; k <= N; ++k) {
            for (int i = 0; i < DenseModel::NC; ++i) {
                EXPECT_DOUBLE_EQ(loaded_solver.get_slack(k, i), box_solver.get_slack(k, i));
                EXPECT_DOUBLE_EQ(loaded_solver.get_dual(k, i), box_solver.get_dual(k, i));
            }
        }
    }
}

} // namespace

TEST(RiccatiTest, ExtractedBoxBoundsMatchGenericDenseKernelBitIdentically)
{
    SolverConfig mehrotra_filter;
    mehrotra_filter.print_level = PrintLevel::NONE;
    mehrotra_filter.integrator = IntegratorType::EULER_EXPLICIT;
    mehrotra_filter.barrier_strategy = BarrierStrategy::MEHROTRA;
    mehrotra_filter.line_search_type = LineSearchType::FILTER;
    mehrotra_filter.enable_soc = true;
    mehrotra_filter.hessian_approximation = HessianApproximation::EXACT;
    mehrotra_filter.tol_con = 1e-6;
    mehrotra_filter.tol_dual = 1e-6;

    // 1. Box-only model (NC_GEN == 0) + snapshot round-trip
    verify_box_vs_dense_parity<false>(mehrotra_filter, true);

    // 2. Box-only model under combined objective + ROW_INF_NORM constraint scaling & MERIT LS
    SolverConfig scaled_merit = mehrotra_filter;
    scaled_merit.line_search_type = LineSearchType::MERIT;
    scaled_merit.problem_scaling = ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    verify_box_vs_dense_parity<false>(scaled_merit, false);

    // 3. Mixed box + curved nonlinear obstacle (NC_BOX = 4, NC_GEN = 1) with SOC & scaling
    verify_box_vs_dense_parity<true>(mehrotra_filter, true);
    SolverConfig scaled_mixed_filter = mehrotra_filter;
    scaled_mixed_filter.problem_scaling = ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING;
    verify_box_vs_dense_parity<true>(scaled_mixed_filter, false);
}
