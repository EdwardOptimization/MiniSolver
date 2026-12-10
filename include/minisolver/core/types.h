#pragma once
#include "minisolver/core/solver_options.h"
#include "minisolver/matrix/matrix_defs.h"
#include <algorithm>
#include <array>

namespace minisolver {

enum class SolverStatus {
    // Initial / intermediate status.
    UNSOLVED = 0,

    // Successful statuses.
    OPTIMAL = 1, // Fully converged: KKT conditions and constraint violation meet tolerances.
    FEASIBLE = 2, // Acceptable but suboptimal: violation is within the configured bound.

    // Failure statuses.
    INFEASIBLE = 3, // Final iterate is primal-infeasible after a success-like loop verdict.
    MAX_ITER = 4, // Iteration budget exhausted before reaching an acceptable solution.
    STEP_TOO_SMALL = 5, // Globalization collapsed to a tiny step with no recovery path.
    INSUFFICIENT_PROGRESS = 6, // Cost/progress stagnated before convergence.
    LINEAR_SOLVE_FAILED = 7, // Riccati/KKT direction solve failed after retries.
    RESTORATION_FAILED = 8, // Feasibility restoration was attempted but did not recover.
    INVALID_INPUT = 9, // Reserved for config/model input validation failures.
    NUMERICAL_ERROR = 10 // Invalid arithmetic, NaN/Inf, or invalid search direction.
};

enum class TerminationReason {
    NONE = 0,
    CONVERGED = 1,
    PRIMAL_FEASIBLE = 2,
    MAX_ITERATIONS = 3,
    FIXED_ITERATION = 4,
    COST_STAGNATION = 5,
    LINE_SEARCH_FAILED = 6,
    LINEAR_SOLVE_FAILED = 7,
    RESTORATION_FAILED = 8,
    INVALID_INPUT = 9,
    NUMERICAL_ERROR = 10,
    POSTSOLVE_INFEASIBLE = 11,
    RESIDUAL_STAGNATION = 12,
    GENERIC_INSUFFICIENT_PROGRESS = 13
};

enum class ApiStatus {
    OK = 0,
    InvalidHorizon = 1,
    InvalidStage = 2,
    InvalidIndex = 3,
    UnknownName = 4,
    SizeMismatch = 5,
    NonFiniteValue = 6,
    TerminalControl = 7,
    InvalidArgument = 8
};

inline bool valid_solver_status(SolverStatus status)
{
    switch (status) {
    case SolverStatus::UNSOLVED:
    case SolverStatus::OPTIMAL:
    case SolverStatus::FEASIBLE:
    case SolverStatus::INFEASIBLE:
    case SolverStatus::MAX_ITER:
    case SolverStatus::STEP_TOO_SMALL:
    case SolverStatus::INSUFFICIENT_PROGRESS:
    case SolverStatus::LINEAR_SOLVE_FAILED:
    case SolverStatus::RESTORATION_FAILED:
    case SolverStatus::INVALID_INPUT:
    case SolverStatus::NUMERICAL_ERROR:
        return true;
    default:
        return false;
    }
}

inline const char* status_to_string(SolverStatus status)
{
    switch (status) {
    case SolverStatus::UNSOLVED:
        return "UNSOLVED";
    case SolverStatus::OPTIMAL:
        return "OPTIMAL";
    case SolverStatus::FEASIBLE:
        return "FEASIBLE";
    case SolverStatus::INFEASIBLE:
        return "INFEASIBLE";
    case SolverStatus::MAX_ITER:
        return "MAX_ITER";
    case SolverStatus::STEP_TOO_SMALL:
        return "STEP_TOO_SMALL";
    case SolverStatus::INSUFFICIENT_PROGRESS:
        return "INSUFFICIENT_PROGRESS";
    case SolverStatus::LINEAR_SOLVE_FAILED:
        return "LINEAR_SOLVE_FAILED";
    case SolverStatus::RESTORATION_FAILED:
        return "RESTORATION_FAILED";
    case SolverStatus::INVALID_INPUT:
        return "INVALID_INPUT";
    case SolverStatus::NUMERICAL_ERROR:
        return "NUMERICAL_ERROR";
    default:
        return "UNKNOWN";
    }
}

inline const char* api_status_to_string(ApiStatus status)
{
    switch (status) {
    case ApiStatus::OK:
        return "OK";
    case ApiStatus::InvalidHorizon:
        return "InvalidHorizon";
    case ApiStatus::InvalidStage:
        return "InvalidStage";
    case ApiStatus::InvalidIndex:
        return "InvalidIndex";
    case ApiStatus::UnknownName:
        return "UnknownName";
    case ApiStatus::SizeMismatch:
        return "SizeMismatch";
    case ApiStatus::NonFiniteValue:
        return "NonFiniteValue";
    case ApiStatus::TerminalControl:
        return "TerminalControl";
    case ApiStatus::InvalidArgument:
        return "InvalidArgument";
    default:
        return "UNKNOWN";
    }
}

inline bool api_status_ok(ApiStatus status)
{
    return status == ApiStatus::OK;
}

inline const char* termination_reason_to_string(TerminationReason reason)
{
    switch (reason) {
    case TerminationReason::NONE:
        return "NONE";
    case TerminationReason::CONVERGED:
        return "CONVERGED";
    case TerminationReason::PRIMAL_FEASIBLE:
        return "PRIMAL_FEASIBLE";
    case TerminationReason::MAX_ITERATIONS:
        return "MAX_ITERATIONS";
    case TerminationReason::FIXED_ITERATION:
        return "FIXED_ITERATION";
    case TerminationReason::COST_STAGNATION:
        return "COST_STAGNATION";
    case TerminationReason::LINE_SEARCH_FAILED:
        return "LINE_SEARCH_FAILED";
    case TerminationReason::LINEAR_SOLVE_FAILED:
        return "LINEAR_SOLVE_FAILED";
    case TerminationReason::RESTORATION_FAILED:
        return "RESTORATION_FAILED";
    case TerminationReason::INVALID_INPUT:
        return "INVALID_INPUT";
    case TerminationReason::NUMERICAL_ERROR:
        return "NUMERICAL_ERROR";
    case TerminationReason::POSTSOLVE_INFEASIBLE:
        return "POSTSOLVE_INFEASIBLE";
    case TerminationReason::RESIDUAL_STAGNATION:
        return "RESIDUAL_STAGNATION";
    case TerminationReason::GENERIC_INSUFFICIENT_PROGRESS:
        return "GENERIC_INSUFFICIENT_PROGRESS";
    default:
        return "UNKNOWN";
    }
}

struct SolverInfo {
    SolverStatus status = SolverStatus::UNSOLVED;
    SolverStatus loop_status = SolverStatus::UNSOLVED;
    TerminationReason termination_reason = TerminationReason::NONE;

    int iterations = 0;
    // Internal scaled primal metric used by numerical algorithms and diagnostics.
    double primal_inf = 0.0;
    // Raw model-unit active feasibility certificate used by termination and
    // SolverStatus classification.
    double unscaled_primal_inf = 0.0;
    double dual_inf = 0.0;
    double complementarity_inf = 0.0;
    double barrier_centrality_inf = 0.0;
    double mu = 0.0;
    double alpha = 1.0;

    bool linear_ok = true;
    bool line_search_failed = false;
    bool restoration_used = false;
    bool degraded_step = false;
    int degraded_riccati_freeze_count = 0;
    int regularization_escalation_count = 0;
    int soc_attempt_count = 0;
    int soc_accept_count = 0;
    int soc_reject_count = 0;
    int restoration_attempt_count = 0;
    int restoration_success_count = 0;
    bool constraint_scaling_active = false;
    bool objective_scaling_active = false;
    bool problem_scaling_active = false;

    void reset()
    {
        status = SolverStatus::UNSOLVED;
        loop_status = SolverStatus::UNSOLVED;
        termination_reason = TerminationReason::NONE;
        iterations = 0;
        primal_inf = 0.0;
        unscaled_primal_inf = 0.0;
        dual_inf = 0.0;
        complementarity_inf = 0.0;
        barrier_centrality_inf = 0.0;
        mu = 0.0;
        alpha = 1.0;
        linear_ok = true;
        line_search_failed = false;
        restoration_used = false;
        degraded_step = false;
        degraded_riccati_freeze_count = 0;
        regularization_escalation_count = 0;
        soc_attempt_count = 0;
        soc_accept_count = 0;
        soc_reject_count = 0;
        restoration_attempt_count = 0;
        restoration_success_count = 0;
        constraint_scaling_active = false;
        objective_scaling_active = false;
        problem_scaling_active = false;
    }
};

struct LineSearchResult {
    double alpha = 0.0;
    SolverStatus status = SolverStatus::UNSOLVED;
    bool swapped = false;
    bool soc_attempted = false;
    bool soc_accepted = false;
    bool soc_rejected = false;

    constexpr LineSearchResult() = default;
    constexpr explicit LineSearchResult(double alpha_value, bool did_swap = false)
        : alpha(alpha_value)
        , swapped(did_swap)
    {
    }
};

// =============================================================================
// Buffer 1: ProblemData (1 copy per solver)
//
// Owns parameters, time steps, soft-constraint weights, and scaling factors.
// Shared read-only across active and trial iterates during line search and KKT
// solves; never copied during backtracking or predictor/corrector steps.
// =============================================================================
template <typename T, int _NC, int _NP> struct StageProblemData {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif

    static constexpr int NC = _NC;
    static constexpr int NP = _NP;

    MSVec<T, _NP> p;
    MSVec<T, _NC> l1_weight;
    MSVec<T, _NC> l2_weight;
    MSVec<T, _NC> constraint_row_scale;

    StageProblemData() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(p);
        MatOps::setZero(l1_weight);
        MatOps::setZero(l2_weight);
        constraint_row_scale.fill(T(1));
    }

    void initialize_defaults()
    {
        MatOps::setZero(l1_weight);
        MatOps::setZero(l2_weight);
        constraint_row_scale.fill(T(1));
    }
};

template <typename T, int _NC, int _NP, int MAX_N> struct ProblemData {
    using StageType = StageProblemData<T, _NC, _NP>;
    using StageArray = std::array<StageType, MAX_N + 1>;

    StageArray stages;
    std::array<double, MAX_N> dt {};
    T objective_scale = T(1);

    explicit ProblemData(double default_dt = 0.1) { reset(default_dt); }

    StageType& operator[](int k) { return stages[static_cast<std::size_t>(k)]; }
    const StageType& operator[](int k) const { return stages[static_cast<std::size_t>(k)]; }

    void reset(double default_dt)
    {
        for (auto& st : stages) {
            st.set_zero();
        }
        dt.fill(default_dt);
        objective_scale = T(1);
    }

    void resize(int old_n, int new_n, double default_dt)
    {
        if (new_n > old_n) {
            for (int k = old_n + 1; k <= new_n; ++k) {
                stages[static_cast<std::size_t>(k)].set_zero();
            }
            for (int k = old_n; k < new_n; ++k) {
                dt[static_cast<std::size_t>(k)] = default_dt;
            }
        }
    }
};

// =============================================================================
// Buffer 2: StageIterate (2-copy lightweight ping-pong in Trajectory)
//
// Contains ONLY primal-dual variables (x, u, s, lam, soft_s) and value-only
// model evaluation outputs (cost, g_val, g_true, g_unscaled, f_resid).
// Zero Jacobian/Hessian matrices, zero gradients, zero search directions.
// =============================================================================
template <typename T, int _NX, int _NU, int _NC> struct StageIterate {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif

    static constexpr int NX = _NX;
    static constexpr int NU = _NU;
    static constexpr int NC = _NC;

    // --- Primal-Dual Variables ---
    MSVec<T, _NX> x;
    MSVec<T, _NU> u;
    MSVec<T, _NC> s;
    MSVec<T, _NC> lam;
    MSVec<T, _NC> soft_s;

    // --- Value-Only Evaluation Outputs ---
    T cost = T(0);
    T cost_unscaled = T(0);
    MSVec<T, _NC> g_val; // QP/IPM constraint residual (scaled when row scaling active)
    MSVec<T, _NC> g_true; // True nonlinear constraint residual (scaled when row scaling active)
    MSVec<T, _NC> g_unscaled; // Raw model-unit true constraint residual
    MSVec<T, _NX> f_resid; // Integrated next state f_d(x_k, u_k, p_k)

    StageIterate() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(x);
        MatOps::setZero(u);
        s.fill(T(1));
        lam.fill(T(1));
        soft_s.fill(T(1));
        cost = T(0);
        cost_unscaled = T(0);
        MatOps::setZero(g_val);
        MatOps::setZero(g_true);
        MatOps::setZero(g_unscaled);
        MatOps::setZero(f_resid);
    }

    void initialize_defaults()
    {
        s.fill(T(1));
        lam.fill(T(1));
        soft_s.fill(T(1));
    }
};

// =============================================================================
// Compile-Time Constraint Row Classification Metadata
//
// Preserves user-declared constraint ordering [0, NC) across StageIterate,
// StageProblemData, StageDirection, and SolverSnapshotIO while allowing
// StageLinearization::C and D to store only general (coupled/nonlinear) rows.
// =============================================================================
enum class ConstraintRowKind : std::uint8_t {
    GENERAL = 0,
    BOX_STATE = 1,
    BOX_CONTROL = 2,
};

struct ConstraintRowMeta {
    ConstraintRowKind kind = ConstraintRowKind::GENERAL;
    int index = 0; // state idx (BOX_STATE), control idx (BOX_CONTROL), or C/D row idx (GENERAL)
    double coeff = 0.0; // compile-time raw derivative d(g_row)/d(var) for box rows
};

// =============================================================================
// Buffer 3: StageLinearization (1 copy per solver)
//
// Contains first- and second-order model derivatives (q, r, Q, R, H, A, B, C, D)
// evaluated once per outer iteration at the active iterate. Single-variable box
// bounds use O(1) diagonal/index metadata; C and D hold only _NC_GEN general rows.
// =============================================================================
template <typename T, int _NX, int _NU, int _NC, int _NC_GEN = _NC> struct StageLinearization {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif

    static constexpr int NX = _NX;
    static constexpr int NU = _NU;
    static constexpr int NC = _NC;
    static constexpr int NC_GEN = _NC_GEN;
    static constexpr int NC_BOX = _NC - _NC_GEN;

    // --- Cost / Lagrangian Gradients ---
    MSVec<T, _NX> q;
    MSVec<T, _NU> r;

    // --- Cost / Lagrangian Hessians ---
    MSMat<T, _NX, _NX> Q;
    MSMat<T, _NU, _NU> R;
    MSMat<T, _NU, _NX> H;

    // --- Discrete Dynamics Jacobians ---
    MSMat<T, _NX, _NX> A;
    MSMat<T, _NX, _NU> B;

    // --- General Constraint Jacobians (_NC_GEN rows; 0 rows when all bounds are box) ---
    MSMat<T, _NC_GEN, _NX> C;
    MSMat<T, _NC_GEN, _NU> D;

    StageLinearization() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(q);
        MatOps::setZero(r);
        MatOps::setIdentity(Q);
        MatOps::setIdentity(R);
        MatOps::setZero(H);
        MatOps::setIdentity(A);
        MatOps::setZero(B);
        MatOps::setZero(C);
        MatOps::setZero(D);
    }
};

// =============================================================================
// Buffer 4: StageDirection, AffineSlackDual & StageRiccatiWorkspace
//
// Decoupled KKT direction & Riccati factorization storage (1 copy in solver /
// linear solver workspace).
// =============================================================================
template <typename T, int _NX, int _NU, int _NC> struct StageDirection {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif

    static constexpr int NX = _NX;
    static constexpr int NU = _NU;
    static constexpr int NC = _NC;

    MSVec<T, _NX> dx;
    MSVec<T, _NU> du;
    MSVec<T, _NC> ds;
    MSVec<T, _NC> dlam;
    MSVec<T, _NC> dsoft_s;

    StageDirection() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(dx);
        MatOps::setZero(du);
        MatOps::setZero(ds);
        MatOps::setZero(dlam);
        MatOps::setZero(dsoft_s);
    }
};

template <typename T, int _NC> struct AffineSlackDual {
    static constexpr int NC = _NC;

    MSVec<T, _NC> ds;
    MSVec<T, _NC> dlam;
    MSVec<T, _NC> dsoft_s;

    AffineSlackDual() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(ds);
        MatOps::setZero(dlam);
        MatOps::setZero(dsoft_s);
    }
};

template <typename T, int _NX, int _NU, int _NC> struct StageRiccatiWorkspace {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif

    static constexpr int NX = _NX;
    static constexpr int NU = _NU;
    static constexpr int NC = _NC;

    MSVec<T, _NC> sigma;
    MSMat<T, _NX, _NX> Q_bar;
    MSMat<T, _NU, _NU> R_bar;
    MSMat<T, _NU, _NX> H_bar;
    MSVec<T, _NX> q_bar;
    MSVec<T, _NU> r_bar;
    MSMat<T, _NU, _NX> K;
    MSVec<T, _NU> d;
    MSMat<T, _NX, _NX> Vxx;

    StageRiccatiWorkspace() { set_zero(); }

    void set_zero()
    {
        MatOps::setZero(sigma);
        MatOps::setZero(Q_bar);
        MatOps::setZero(R_bar);
        MatOps::setZero(H_bar);
        MatOps::setZero(q_bar);
        MatOps::setZero(r_bar);
        MatOps::setZero(K);
        MatOps::setZero(d);
        MatOps::setZero(Vxx);
    }
};

} // namespace minisolver
