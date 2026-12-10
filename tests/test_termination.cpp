#include "bugfix_common.h"

namespace {

template <int MAX_N> class AlwaysFailRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int calls = 0;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        ++calls;
        return { false };
    }
};

template <int MAX_N> class StalledDualRiccatiSolver : public RiccatiSolver<BugTestModel, MAX_N> {
public:
    using Base = RiccatiSolver<BugTestModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int calls = 0;

    LinearSolveResult solve(const IterArray& /*traj*/, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        ++calls;
        for (int k = 0; k <= N; ++k) {
            dir_out[k].set_zero();
            this->workspace.stages[k].r_bar.fill(1.0);
        }
        return { true };
    }
};

struct AcceptedStepFeasibilityModel {
    static const int NX = 1;
    static const int NU = 1;
    static const int NC = 1;
    static const int NP = 0;

    static constexpr std::array<const char*, NX> state_names = { "x" };
    static constexpr std::array<const char*, NU> control_names = { "u" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(
        const MSVec<T, NX>& x, const MSVec<T, NU>&, const MSVec<T, NP>&, double, IntegratorType)
    {
        return x;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        iter.cost_unscaled = T(0);
        iter.cost = T(0);
        iter.g_unscaled(0) = iter.x(0);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& prob)
    {
        eval_stage_values(iter, prob);
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double /*dt*/,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setIdentity();
        lin.B.setZero();
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setIdentity();
        lin.H.setZero();
        lin.C(0, 0) = T(1);
        lin.D.setZero();
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& /*iter*/,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.r.setZero();
        lin.Q.setZero();
        lin.R.setZero();
        lin.H.setZero();
        lin.C(0, 0) = T(1);
        lin.D.setZero();
    }
};

template <int MAX_N>
class AcceptedStepFeasibilityRiccatiSolver
    : public RiccatiSolver<AcceptedStepFeasibilityModel, MAX_N> {
public:
    using Base = RiccatiSolver<AcceptedStepFeasibilityModel, MAX_N>;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    int calls = 0;

    LinearSolveResult solve(const IterArray& traj, const ProbArray& /*prob_stages*/,
        const LinArray& /*lin*/, DirArray& dir_out, int N, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/) override
    {
        ++calls;
        for (int k = 0; k <= N; ++k) {
            dir_out[k].dx(0) = -2.0;
            dir_out[k].du.setZero();
            dir_out[k].ds(0) = 1.0 - traj[k].s(0);
            dir_out[k].dlam.setZero();
            dir_out[k].dsoft_s.setZero();
            this->workspace.stages[k].r_bar.setZero();
        }
        return { true };
    }
};

ApiStatus no_op_bug_model_callback(MiniSolver<BugTestModel, 10>& /*solver*/, void* user)
{
    if (user != nullptr) {
        ++(*static_cast<int*>(user));
    }
    return ApiStatus::OK;
}

struct NonlinearSteeringUnwindModel {
    static const int NX = 5;
    static const int NU = 2;
    static const int NC = 4;
    static const int NP = 0;

    static constexpr double kWheelbase = 2.8;
    static constexpr double kVRef = 10.0;
    static constexpr double kDtRef = 0.1;

    static constexpr std::array<const char*, NX> state_names = { "px", "py", "psi", "delta", "v" };
    static constexpr std::array<const char*, NU> control_names = { "ddelta", "a" };
    static constexpr std::array<const char*, NP> param_names = {};

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& /*p*/, double dt, IntegratorType /*type*/)
    {
        MSVec<T, NX> xn;
        xn(0) = x(0) + dt * x(4) * std::cos(x(2));
        xn(1) = x(1) + dt * x(4) * std::sin(x(2));
        xn(2) = x(2) + dt * (x(4) / T(kWheelbase)) * std::tan(x(3));
        xn(3) = x(3) + dt * u(0);
        xn(4) = x(4) + dt * u(1);
        return xn;
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T py = iter.x(1);
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T dv = iter.x(4) - T(kVRef);
        const T ddelta = iter.u(0);
        const T a = iter.u(1);
        iter.cost_unscaled = T(0.1)
            * (T(20.0) * py * py + T(15.0) * psi * psi + T(2.0) * delta * delta + T(2.0) * dv * dv
                + T(5.0) * ddelta * ddelta + T(0.5) * a * a);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = delta - T(0.55);
        iter.g_unscaled(1) = -delta - T(0.55);
        iter.g_unscaled(2) = ddelta - T(0.8);
        iter.g_unscaled(3) = -ddelta - T(0.8);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T py = iter.x(1);
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T dv = iter.x(4) - T(kVRef);
        iter.cost_unscaled = T(0.1)
            * (T(20.0) * py * py + T(15.0) * psi * psi + T(2.0) * delta * delta + T(2.0) * dv * dv);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = delta - T(0.55);
        iter.g_unscaled(1) = -delta - T(0.55);
        iter.g_unscaled(2) = T(-0.8);
        iter.g_unscaled(3) = T(-0.8);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T v = iter.x(4);
        const T c = std::cos(psi);
        const T s = std::sin(psi);
        const T cd = std::cos(delta);
        const T sec2 = T(1.0) / (cd * cd);

        lin.A.setIdentity();
        lin.A(0, 2) = -dt * v * s;
        lin.A(0, 4) = dt * c;
        lin.A(1, 2) = dt * v * c;
        lin.A(1, 4) = dt * s;
        lin.A(2, 3) = dt * (v / T(kWheelbase)) * sec2;
        lin.A(2, 4) = dt * std::tan(delta) / T(kWheelbase);

        lin.B.setZero();
        lin.B(3, 0) = dt;
        lin.B(4, 1) = dt;
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.q(1) = T(4.0) * iter.x(1);
        lin.q(2) = T(3.0) * iter.x(2);
        lin.q(3) = T(0.4) * iter.x(3);
        lin.q(4) = T(0.4) * (iter.x(4) - T(kVRef));

        lin.r(0) = T(1.0) * iter.u(0);
        lin.r(1) = T(0.1) * iter.u(1);

        lin.Q.setZero();
        lin.Q(1, 1) = T(4.0);
        lin.Q(2, 2) = T(3.0);
        lin.Q(3, 3) = T(0.4);
        lin.Q(4, 4) = T(0.4);

        lin.R.setZero();
        lin.R(0, 0) = T(1.0);
        lin.R(1, 1) = T(0.1);
        lin.H.setZero();

        lin.C.setZero();
        lin.C(0, 3) = T(1.0);
        lin.C(1, 3) = T(-1.0);
        lin.D.setZero();
        lin.D(2, 0) = T(1.0);
        lin.D(3, 0) = T(-1.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.q(1) = T(4.0) * iter.x(1);
        lin.q(2) = T(3.0) * iter.x(2);
        lin.q(3) = T(0.4) * iter.x(3);
        lin.q(4) = T(0.4) * (iter.x(4) - T(kVRef));
        lin.r.setZero();

        lin.Q.setZero();
        lin.Q(1, 1) = T(4.0);
        lin.Q(2, 2) = T(3.0);
        lin.Q(3, 3) = T(0.4);
        lin.Q(4, 4) = T(0.4);
        lin.R.setZero();
        lin.H.setZero();

        lin.C.setZero();
        lin.C(0, 3) = T(1.0);
        lin.C(1, 3) = T(-1.0);
        lin.D.setZero();
    }
};

// Same nonlinear steering kinematics as NonlinearSteeringUnwindModel, except stage cost measures
// pure control/cruise comfort (minimum 0 at the initial u = 0, v = v0 rollout) while lateral and
// heading corridor recovery (|py| <= 0, |psi| <= 0) is formulated via L1/L2 soft constraints.
// Bare cost_unscaled starts at 0 and strictly rises during unwinding, while the outer penalized
// NLP objective (cost_unscaled + L1/L2 soft violation penalties) strictly descends.
struct SoftCorridorSteeringUnwindModel {
    static const int NX = 5;
    static const int NU = 2;
    static const int NC = 8;
    static const int NP = 0;

    static constexpr double kWheelbase = 2.8;
    static constexpr double kVRef = 10.0;

    static constexpr std::array<const char*, NX> state_names = { "px", "py", "psi", "delta", "v" };
    static constexpr std::array<const char*, NU> control_names = { "ddelta", "a" };
    static constexpr std::array<const char*, NP> param_names = {};
    static constexpr std::array<bool, NC> constraint_has_l1
        = { false, false, false, false, true, true, false, false };
    static constexpr std::array<bool, NC> constraint_has_l2
        = { false, false, false, false, true, true, true, true };
    static constexpr bool any_l1_constraints = true;
    static constexpr bool any_l2_constraints = true;

    template <typename T>
    static void update_soft_constraint_weights(StageProblemData<T, NC, NP>& prob)
    {
        prob.l1_weight.setZero();
        prob.l2_weight.setZero();
        prob.l1_weight(4) = T(0.2);
        prob.l2_weight(4) = T(4.0);
        prob.l1_weight(5) = T(0.2);
        prob.l2_weight(5) = T(4.0);
        prob.l2_weight(6) = T(3.0);
        prob.l2_weight(7) = T(3.0);
    }

    template <typename T>
    static MSVec<T, NX> integrate(const MSVec<T, NX>& x, const MSVec<T, NU>& u,
        const MSVec<T, NP>& p, double dt, IntegratorType type)
    {
        return NonlinearSteeringUnwindModel::integrate(x, u, p, dt, type);
    }

    template <typename T>
    static void eval_stage_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T dv = iter.x(4) - T(kVRef);
        const T u_ddelta = iter.u(0);
        const T a = iter.u(1);
        iter.cost_unscaled = T(0.1)
            * (T(0.1) * psi * psi + T(2.0) * delta * delta + T(2.0) * dv * dv
                + T(5.0) * u_ddelta * u_ddelta + T(0.5) * a * a);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = iter.x(3) - T(0.55);
        iter.g_unscaled(1) = -iter.x(3) - T(0.55);
        iter.g_unscaled(2) = iter.u(0) - T(0.8);
        iter.g_unscaled(3) = -iter.u(0) - T(0.8);
        iter.g_unscaled(4) = iter.x(1) - T(0.05);
        iter.g_unscaled(5) = -iter.x(1) - T(0.05);
        iter.g_unscaled(6) = iter.x(2) - T(0.03);
        iter.g_unscaled(7) = -iter.x(2) - T(0.03);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
    }

    template <typename T>
    static void eval_terminal_values(
        StageIterate<T, NX, NU, NC>& iter, const StageProblemData<T, NC, NP>& /*prob*/)
    {
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T dv = iter.x(4) - T(kVRef);
        iter.cost_unscaled
            = T(0.1) * (T(0.1) * psi * psi + T(2.0) * delta * delta + T(2.0) * dv * dv);
        iter.cost = iter.cost_unscaled;

        iter.g_unscaled(0) = iter.x(3) - T(0.55);
        iter.g_unscaled(1) = -iter.x(3) - T(0.55);
        iter.g_unscaled(2) = T(-0.8);
        iter.g_unscaled(3) = T(-0.8);
        iter.g_unscaled(4) = iter.x(1) - T(0.05);
        iter.g_unscaled(5) = -iter.x(1) - T(0.05);
        iter.g_unscaled(6) = iter.x(2) - T(0.03);
        iter.g_unscaled(7) = -iter.x(2) - T(0.03);
        iter.g_true = iter.g_unscaled;
        iter.g_val = iter.g_unscaled;
        iter.f_resid.setZero();
    }

    template <typename T>
    static void eval_dynamics_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, IntegratorType /*type*/, double dt,
        StageLinearization<T, NX, NU, NC>& lin)
    {
        const T psi = iter.x(2);
        const T delta = iter.x(3);
        const T v = iter.x(4);
        const T c = std::cos(psi);
        const T s = std::sin(psi);
        const T cd = std::cos(delta);
        const T sec2 = T(1.0) / (cd * cd);

        lin.A.setIdentity();
        lin.A(0, 2) = -dt * v * s;
        lin.A(0, 4) = dt * c;
        lin.A(1, 2) = dt * v * c;
        lin.A(1, 4) = dt * s;
        lin.A(2, 3) = dt * (v / T(kWheelbase)) * sec2;
        lin.A(2, 4) = dt * std::tan(delta) / T(kWheelbase);

        lin.B.setZero();
        lin.B(3, 0) = dt;
        lin.B(4, 1) = dt;
    }

    template <typename T, int Mode>
    static void eval_stage_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.q.setZero();
        lin.q(2) = T(0.02) * iter.x(2);
        lin.q(3) = T(0.4) * iter.x(3);
        lin.q(4) = T(0.4) * (iter.x(4) - T(kVRef));

        lin.r(0) = T(1.0) * iter.u(0);
        lin.r(1) = T(0.1) * iter.u(1);

        lin.Q.setZero();
        lin.Q(2, 2) = T(0.02);
        lin.Q(3, 3) = T(0.4);
        lin.Q(4, 4) = T(0.4);

        lin.R.setZero();
        lin.R(0, 0) = T(1.0);
        lin.R(1, 1) = T(0.1);
        lin.H.setZero();

        lin.C.setZero();
        lin.C(0, 3) = T(1.0);
        lin.C(1, 3) = T(-1.0);
        lin.C(4, 1) = T(1.0);
        lin.C(5, 1) = T(-1.0);
        lin.C(6, 2) = T(1.0);
        lin.C(7, 2) = T(-1.0);
        lin.D.setZero();
        lin.D(2, 0) = T(1.0);
        lin.D(3, 0) = T(-1.0);
    }

    template <typename T, int Mode>
    static void eval_terminal_linearization(const StageIterate<T, NX, NU, NC>& iter,
        const StageProblemData<T, NC, NP>& /*prob*/, StageLinearization<T, NX, NU, NC>& lin)
    {
        lin.A.setZero();
        lin.B.setZero();
        lin.q.setZero();
        lin.q(2) = T(0.02) * iter.x(2);
        lin.q(3) = T(0.4) * iter.x(3);
        lin.q(4) = T(0.4) * (iter.x(4) - T(kVRef));
        lin.r.setZero();

        lin.Q.setZero();
        lin.Q(2, 2) = T(0.02);
        lin.Q(3, 3) = T(0.4);
        lin.Q(4, 4) = T(0.4);
        lin.R.setZero();
        lin.H.setZero();

        lin.C.setZero();
        lin.C(0, 3) = T(1.0);
        lin.C(1, 3) = T(-1.0);
        lin.C(4, 1) = T(1.0);
        lin.C(5, 1) = T(-1.0);
        lin.C(6, 2) = T(1.0);
        lin.C(7, 2) = T(-1.0);
        lin.D.setZero();
    }
};

} // namespace

TEST(TerminationTest, TinyStepStagnationDoesNotClaimStrictOptimality)
{
    SolverConfig config;
    config.tol_con = 1e-6;

    EXPECT_EQ(detail::TerminationKernel::classify_tiny_step_stagnation(config, 0.5e-6),
        SolverStatus::FEASIBLE)
        << "Tiny-step stagnation has no fresh complementarity proof; strict OPTIMAL must stay "
           "with the normal convergence/postsolve path.";
    EXPECT_EQ(detail::TerminationKernel::classify_tiny_step_stagnation(config, 2.0e-6),
        SolverStatus::UNSOLVED);
}

TEST(TerminationTest, ResidualStagnationMonitorRequiresConfiguredWindow)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        1,
        2,
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
        10.0,
    };
    const detail::ResidualStagnationSample first {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        0,
    };
    EXPECT_EQ(monitor.update(first, config).status, SolverStatus::UNSOLVED);

    const detail::ResidualStagnationSample stalled {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        1,
    };
    EXPECT_EQ(monitor.update(stalled, config).status, SolverStatus::UNSOLVED);

    const detail::ResidualStagnationResult result = monitor.update(stalled, config);
    EXPECT_EQ(result.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(result.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorHonorsMinIterations)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        3,
        1,
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
        10.0,
    };
    const detail::ResidualStagnationSample first {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        0,
    };
    EXPECT_EQ(monitor.update(first, config).status, SolverStatus::UNSOLVED);

    const detail::ResidualStagnationSample before_min_iter {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        2,
    };
    EXPECT_EQ(monitor.update(before_min_iter, config).status, SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.stagnation_count(), 0);

    const detail::ResidualStagnationSample at_min_iter {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        3,
    };
    const detail::ResidualStagnationResult result = monitor.update(at_min_iter, config);
    EXPECT_EQ(result.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(result.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorResetsOnFeasibleMuDecrease)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        0,
        2,
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
        10.0,
    };
    const detail::ResidualStagnationSample first {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        0,
    };
    EXPECT_EQ(monitor.update(first, config).status, SolverStatus::UNSOLVED);

    const detail::ResidualStagnationSample stalled {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        1,
    };
    EXPECT_EQ(monitor.update(stalled, config).status, SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.stagnation_count(), 1);

    const detail::ResidualStagnationSample lower_mu {
        1e-4,
        1e-2,
        1e-2,
        5e-2,
        2,
    };
    EXPECT_EQ(monitor.update(lower_mu, config).status, SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.stagnation_count(), 0);
    EXPECT_TRUE(monitor.feasible_mode());

    EXPECT_EQ(monitor.update(lower_mu, config).status, SolverStatus::UNSOLVED);
    const detail::ResidualStagnationResult result = monitor.update(lower_mu, config);
    EXPECT_EQ(result.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(result.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorIgnoresSubPercentBarrierCreep)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        0,
        5,
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
        10.0,
    };

    double mu = 1e-1;
    const detail::ResidualStagnationSample initial {
        1e-4,
        1e-2,
        1e-2,
        mu,
        0,
    };
    EXPECT_EQ(monitor.update(initial, config).status, SolverStatus::UNSOLVED);

    // Sub-percent strictness nudges (0.999 * mu per blocked Mehrotra step) must
    // not reset the stagnation window on every iteration.
    detail::ResidualStagnationResult last_result;
    for (int iter = 1; iter <= 5; ++iter) {
        mu *= 0.999;
        const detail::ResidualStagnationSample creeping {
            1e-4,
            1e-2,
            1e-2,
            mu,
            iter,
        };
        last_result = monitor.update(creeping, config);
    }
    EXPECT_EQ(last_result.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(last_result.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorSkipsCallbacksAndFixedIteration)
{
    detail::ResidualStagnationMonitor monitor;
    detail::ResidualStagnationConfigView config {
        true,
        false,
        true,
        0,
        1,
        1e-3,
        0.0,
        1e-3,
        1e-3,
        1e-3,
        10.0,
    };
    const detail::ResidualStagnationSample sample {
        1e-4,
        1e-2,
        1e-2,
        1e-1,
        3,
    };
    EXPECT_EQ(monitor.update(sample, config).status, SolverStatus::UNSOLVED);

    config.callback_installed = false;
    config.fixed_iteration_profile = true;
    EXPECT_EQ(monitor.update(sample, config).status, SolverStatus::UNSOLVED);
}

TEST(TerminationTest, ResidualStagnationMonitorAllowsAcceptedObjectiveDescentWithinPrimalEnvelope)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        0,
        3,
        1e-3,
        1e-9,
        1e-4,
        1e-4,
        1e-5,
        10.0,
    };

    // Enter infeasible mode (primal_inf = 0.04 > feasible_bound = 1e-3).
    EXPECT_EQ(monitor.update({ 0.04, 100.0, 1e-2, 1e-2, 1, 2500.0, 0.0, true }, config).status,
        SolverStatus::UNSOLVED);

    // Four accepted Filter-style objective-reducing steps where primal_inf bulges above 0.04.
    const std::array<double, 4> bulging_primal = { 0.061, 0.068, 0.069, 0.064 };
    const std::array<double, 4> falling_cost = { 1750.0, 1240.0, 815.0, 475.0 };
    for (int i = 0; i < 4; ++i) {
        const auto res
            = monitor.update({ bulging_primal[static_cast<std::size_t>(i)], 80.0, 1e-2, 1e-2, i + 2,
                                 falling_cost[static_cast<std::size_t>(i)], 0.18, true },
                config);
        EXPECT_EQ(res.status, SolverStatus::UNSOLVED);
        EXPECT_EQ(monitor.stagnation_count(), 0);
    }

    // Subsequent primal cleanup from 0.064 -> 0.052 with flat cost must also count as progress.
    EXPECT_EQ(monitor.update({ 0.052, 60.0, 1e-2, 1e-2, 6, 474.9, 0.25, true }, config).status,
        SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.stagnation_count(), 0);

    // Once both primal residual and objective cost genuinely stall for `window` steps, abort.
    EXPECT_EQ(monitor.update({ 0.052, 60.0, 1e-2, 1e-2, 7, 474.9, 0.01, true }, config).status,
        SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.update({ 0.052, 60.0, 1e-2, 1e-2, 8, 474.9, 0.01, true }, config).status,
        SolverStatus::UNSOLVED);
    const auto stalled = monitor.update({ 0.052, 60.0, 1e-2, 1e-2, 9, 474.9, 0.01, true }, config);
    EXPECT_EQ(stalled.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(stalled.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorRejectsUnboundedPrimalBlowupDespiteCostDrop)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView config {
        true,
        false,
        false,
        0,
        3,
        1e-3,
        1e-9,
        1e-4,
        1e-4,
        1e-5,
        10.0,
    };

    // Initial infeasible primal residual 0.5 -> envelope cap = 10 * max(1.0, 0.5) = 10.0.
    EXPECT_EQ(monitor.update({ 0.5, 10.0, 1e-2, 1e-2, 1, 0.0, 0.0, true }, config).status,
        SolverStatus::UNSOLVED);

    // Pathological unbounded drift: cost drops negative while primal violation exceeds 10.0.
    EXPECT_EQ(monitor.update({ 15.0, 10.0, 1e-2, 1e-2, 2, -10.0, 1.0, true }, config).status,
        SolverStatus::UNSOLVED);
    EXPECT_EQ(monitor.update({ 25.0, 10.0, 1e-2, 1e-2, 3, -20.0, 1.0, true }, config).status,
        SolverStatus::UNSOLVED);
    const auto blown = monitor.update({ 35.0, 10.0, 1e-2, 1e-2, 4, -30.0, 1.0, true }, config);
    EXPECT_EQ(blown.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(blown.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, ResidualStagnationMonitorRejectsUnguardedNoLineSearchSteps)
{
    detail::ResidualStagnationMonitor monitor;
    const detail::ResidualStagnationConfigView unguarded_config {
        true, false, false, 0, 3, 1e-3, 1e-9, 1e-4, 1e-4, 1e-5, 10.0,
        false, // LineSearchType::NONE (unguarded full steps)
    };

    EXPECT_EQ(
        monitor.update({ 0.04, 100.0, 1e-2, 1e-2, 1, 2500.0, 0.0, true }, unguarded_config).status,
        SolverStatus::UNSOLVED);
    EXPECT_EQ(
        monitor.update({ 0.05, 80.0, 1e-2, 1e-2, 2, 1500.0, 1.0, true }, unguarded_config).status,
        SolverStatus::UNSOLVED);
    EXPECT_EQ(
        monitor.update({ 0.05, 80.0, 1e-2, 1e-2, 3, 900.0, 1.0, true }, unguarded_config).status,
        SolverStatus::UNSOLVED);
    const auto res
        = monitor.update({ 0.05, 80.0, 1e-2, 1e-2, 4, 400.0, 1.0, true }, unguarded_config);
    EXPECT_EQ(res.status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(res.reason, TerminationReason::RESIDUAL_STAGNATION);
}

TEST(TerminationTest, RtiFixedIterationDoesNotMaskLinearSolveFailure)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::RTI_FIXED_ITERATION;
    config.max_iters = 10;

    Solver solver(N, Backend::CPU_SERIAL, config);
    Access::set_linear_solver(solver, std::make_unique<FakeSolver>());

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED)
        << "RTI fixed-iteration mode must not hide fatal direction-solve failures";
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::LINEAR_SOLVE_FAILED);
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::LINEAR_SOLVE_FAILED);
}

TEST(TerminationTest, LinearSolveRetriesEscalateRegularizationWithinBounds)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.max_iters = 1;
    config.linear_solve_max_attempts = 3;
    config.reg_init = 1e-4;
    config.reg_min = 1e-5;
    config.reg_max = 5e-3;
    config.reg_scale_up = 10.0;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED);
    EXPECT_EQ(fake_solver_ptr->calls, config.linear_solve_max_attempts);
    EXPECT_EQ(
        solver.get_info().regularization_escalation_count, config.linear_solve_max_attempts - 1);
    EXPECT_DOUBLE_EQ(Access::reg(solver), config.reg_max)
        << "Failed retries should scale regularization up and clamp at reg_max.";
}

TEST(TerminationTest, SuccessfulLinearSolveDecaysRegularizationWhenAlphaIsHealthy)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = StalledDualRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.line_search_type = LineSearchType::NONE;
    config.max_iters = 1;
    config.linear_solve_max_attempts = 1;
    config.reg_init = 1e-2;
    config.reg_min = 1e-6;
    config.reg_scale_down = 10.0;
    config.enable_residual_stagnation_detection = false;

    Solver solver(N, Backend::CPU_SERIAL, config);
    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    (void)solver.solve();

    EXPECT_EQ(fake_solver_ptr->calls, 1);
    EXPECT_DOUBLE_EQ(Access::reg(solver), 1e-3)
        << "A successful linear solve with the default healthy alpha should cool reg.";
}

TEST(TerminationTest, AcceptableNmpcPrimalFeasibleSkipsDirectionFailure)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.max_iters = 10;
    config.tol_con = 1e-9;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::FEASIBLE)
        << "ACCEPTABLE_NMPC should accept an already primal-feasible warm start "
           "before attempting a direction solve.";
    EXPECT_EQ(solver.get_info().loop_status, SolverStatus::FEASIBLE);
    EXPECT_EQ(solver.get_info().termination_reason, TerminationReason::PRIMAL_FEASIBLE);
    EXPECT_LE(solver.get_info().primal_inf, config.tol_con);
    EXPECT_EQ(fake_solver_ptr->calls, 0)
        << "The linear solver should not be called when ACCEPTABLE_NMPC already has "
           "fresh primal feasibility.";
}

TEST(TerminationTest, AcceptableNmpcCallbackDoesNotSkipDirectionSolve)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.max_iters = 10;
    config.tol_con = 1e-9;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    int callback_calls = 0;
    ASSERT_EQ(
        solver.set_model_update_callback(no_op_bug_model_callback, &callback_calls), ApiStatus::OK);

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED)
        << "With a model-update callback installed, ACCEPTABLE_NMPC should not zero-step "
           "accept a warm start before trying to respond to callback-updated problem data.";
    EXPECT_GT(fake_solver_ptr->calls, 0);
    EXPECT_GT(callback_calls, 0);
}

TEST(TerminationTest, AcceptableNmpcInvalidReuseGuessDoesNotSkipDirectionSolve)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.max_iters = 10;
    config.tol_con = 1e-9;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    // The primal trajectory is feasible, but the stored primal-dual guess is not
    // reusable. ACCEPTABLE_NMPC must not treat this as a valid warm start.
    ASSERT_EQ(solver.set_dual_guess(0, 0, 0.0), ApiStatus::OK);

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED)
        << "An effectively cold REUSE_PRIMAL_DUAL solve should still attempt a direction "
           "solve even if the primal trajectory is already feasible.";
    EXPECT_GT(fake_solver_ptr->calls, 0);
}

TEST(TerminationTest, AcceptableNmpcAcceptedStepRefreshesPrimalResidual)
{
    constexpr int N = 1;
    using Solver = MiniSolver<AcceptedStepFeasibilityModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<AcceptedStepFeasibilityModel, 10>;
    using FakeSolver = AcceptedStepFeasibilityRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
    config.initialization = InitializationMode::REUSE_PRIMAL_DUAL;
    config.line_search_type = LineSearchType::NONE;
    config.max_iters = 10;
    config.tol_con = 1e-9;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    for (int k = 0; k <= N; ++k) {
        ASSERT_EQ(solver.set_state_guess(k, 0, 1.0), ApiStatus::OK);
        ASSERT_EQ(solver.set_slack_guess(k, 0, 0.1), ApiStatus::OK);
        ASSERT_EQ(solver.set_dual_guess(k, 0, 0.1), ApiStatus::OK);
    }
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();
    const SolverInfo& info = solver.get_info();

    EXPECT_EQ(status, SolverStatus::FEASIBLE)
        << "ACCEPTABLE_NMPC should stop only after the accepted trajectory has fresh primal "
           "residuals within tolerance.";
    EXPECT_EQ(info.loop_status, SolverStatus::FEASIBLE);
    EXPECT_EQ(info.termination_reason, TerminationReason::PRIMAL_FEASIBLE);
    EXPECT_EQ(info.iterations, 1);
    EXPECT_EQ(fake_solver_ptr->calls, 1);
    EXPECT_LE(info.primal_inf, config.tol_con);
}

TEST(TerminationTest, ResidualStagnationLoopStatusWaitsForPostsolveFeasibleQuality)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = StalledDualRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.barrier_strategy = BarrierStrategy::MONOTONE;
    config.line_search_type = LineSearchType::NONE;
    config.max_iters = 50;
    config.tol_con = 1e-9;
    config.tol_dual = 1e-9;
    config.tol_mu = 1e-9;
    config.tol_cost = 0.0;
    config.feasible_tol_scale = 10.0;
    config.residual_stagnation_min_iters = 2;
    config.residual_stagnation_window = 2;
    config.residual_stagnation_rel_tol = 1e-3;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();
    const SolverInfo& info = solver.get_info();

    EXPECT_EQ(status, SolverStatus::FEASIBLE)
        << "Postsolve may still classify a residual-stagnated iterate as primal-feasible.";
    EXPECT_EQ(info.loop_status, SolverStatus::INSUFFICIENT_PROGRESS)
        << "Residual stagnation is a loop-stop reason, not a loop-level solution-quality "
           "certificate.";
    EXPECT_EQ(info.termination_reason, TerminationReason::RESIDUAL_STAGNATION);
    EXPECT_LT(info.iterations, config.max_iters);
    EXPECT_GT(fake_solver_ptr->calls, 0);
}

TEST(TerminationTest, AcceptableNmpcColdStartDoesNotSkipDirectionSolve)
{
    constexpr int N = 1;
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;
    using FakeSolver = AlwaysFailRiccatiSolver<10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.termination_profile = TerminationProfile::ACCEPTABLE_NMPC;
    config.initialization = InitializationMode::COLD_START;
    config.max_iters = 10;
    config.tol_con = 1e-9;

    Solver solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state("x", 0.0), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 0.0), ApiStatus::OK);
    solver.rollout_dynamics();

    auto fake_solver = std::make_unique<FakeSolver>();
    FakeSolver* fake_solver_ptr = fake_solver.get();
    Access::set_linear_solver(solver, std::move(fake_solver));

    const SolverStatus status = solver.solve();

    EXPECT_EQ(status, SolverStatus::LINEAR_SOLVE_FAILED)
        << "Cold-start ACCEPTABLE_NMPC should still attempt at least one direction solve; "
           "pre-direction primal feasibility is only a warm-start shortcut.";
    EXPECT_GT(fake_solver_ptr->calls, 0);
}

TEST(TerminationTest, GenericInsufficientProgressReasonDoesNotPretendCostStagnation)
{
    using Solver = MiniSolver<BugTestModel, 10>;
    using Access = minisolver::test::SolverInternalAccess<BugTestModel, 10>;

    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    Solver solver(1, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_control_guess(0, 0, 10.0), ApiStatus::OK);

    const SolverStatus status = Access::postsolve(solver, SolverStatus::INSUFFICIENT_PROGRESS);
    const SolverInfo& info = solver.get_info();

    EXPECT_EQ(status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(info.loop_status, SolverStatus::INSUFFICIENT_PROGRESS);
    EXPECT_EQ(info.termination_reason, TerminationReason::GENERIC_INSUFFICIENT_PROGRESS)
        << "Generic insufficient-progress fallbacks must not be mislabeled as cost "
           "stagnation; concrete stagnation paths should set their own reason.";
}

TEST(TerminationTest, NonlinearSteeringUnwindDoesNotFalseAbortOnResidualStagnation)
{
    constexpr int N = 50;
    SolverConfig config;
    config.print_level = PrintLevel::NONE;
    config.default_dt = 0.1;
    config.integrator = IntegratorType::EULER_EXPLICIT;
    config.max_iters = 100;
    config.tol_con = 1e-4;
    config.tol_dual = 1e-4;
    config.enable_residual_stagnation_detection = true;

    MiniSolver<NonlinearSteeringUnwindModel, 60> solver(N, Backend::CPU_SERIAL, config);
    ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
    ASSERT_EQ(solver.set_initial_state({ 0.0, 0.622, -0.155, -0.221, 6.472 }), ApiStatus::OK);
    solver.rollout_dynamics();

    const SolverStatus status = solver.solve();
    const SolverInfo& info = solver.get_info();

    EXPECT_EQ(status, SolverStatus::OPTIMAL)
        << "Active objective-reducing Filter steps during nonlinear steering unwinding must not "
           "be aborted early as RESIDUAL_STAGNATION.";
    EXPECT_NE(info.termination_reason, TerminationReason::RESIDUAL_STAGNATION);
    EXPECT_LE(info.unscaled_primal_inf, config.tol_con);
}

TEST(TerminationTest, SoftCorridorSteeringWithRisingBareCostDoesNotFalseAbort)
{
    constexpr int N = 50;
    for (ProblemScalingMethod scaling :
        { ProblemScalingMethod::NONE, ProblemScalingMethod::OBJECTIVE_CONSTRAINT_SCALING }) {
        SolverConfig config;
        config.print_level = PrintLevel::NONE;
        config.default_dt = 0.1;
        config.integrator = IntegratorType::EULER_EXPLICIT;
        config.max_iters = 150;
        config.tol_con = 1e-4;
        config.tol_dual = 1e-4;
        config.tol_mu = 1e-5;
        config.problem_scaling = scaling;
        config.enable_residual_stagnation_detection = true;

        MiniSolver<SoftCorridorSteeringUnwindModel, 60> solver(N, Backend::CPU_SERIAL, config);
        ASSERT_EQ(solver.set_dt(0.1), ApiStatus::OK);
        ASSERT_EQ(solver.set_initial_state({ 0.0, 0.622, -0.25, -0.32, 10.0 }), ApiStatus::OK);
        solver.rollout_dynamics();

        const SolverStatus status = solver.solve();
        const SolverInfo& info = solver.get_info();

        EXPECT_EQ(status, SolverStatus::OPTIMAL)
            << "Soft-constraint avoidance steps that reduce total penalized NLP cost while bare "
               "stage cost rises must not be aborted early as RESIDUAL_STAGNATION.";
        EXPECT_NE(info.termination_reason, TerminationReason::RESIDUAL_STAGNATION);
        EXPECT_LE(info.unscaled_primal_inf, config.tol_con);
    }
}
