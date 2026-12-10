#pragma once
#include "minisolver/algorithms/linear_solve_result.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include <array>

namespace minisolver {

template <int NX, int NU, int NC, int NP, int MAX_N, int NC_GEN = NC> class LinearSolver {
public:
    using IterArray = std::array<StageIterate<double, NX, NU, NC>, MAX_N + 1>;
    using ProbArray = std::array<StageProblemData<double, NC, NP>, MAX_N + 1>;
    using LinArray = std::array<StageLinearization<double, NX, NU, NC, NC_GEN>, MAX_N + 1>;
    using DirArray = std::array<StageDirection<double, NX, NU, NC>, MAX_N + 1>;
    using AffSlackDualArray = std::array<AffineSlackDual<double, NC>, MAX_N + 1>;

    virtual ~LinearSolver() = default;

    virtual LinearSolveResult solve(const IterArray& traj, const ProbArray& prob_stages,
        const LinArray& lin, DirArray& dir_out, int N, double mu, double reg,
        InertiaStrategy strategy, const SolverConfig& config)
        = 0;

    virtual LinearSolveResult solve_with_factors(const IterArray& /*traj*/,
        const ProbArray& /*prob_stages*/, const LinArray& /*lin*/, DirArray& /*dir_out*/, int /*N*/,
        double /*mu*/, const SolverConfig& /*config*/,
        const AffSlackDualArray* /*affine_slack_dual*/ = nullptr)
    {
        return { false };
    }

    virtual LinearSolveResult solve_soc(const IterArray& /*active_traj*/,
        const ProbArray& /*prob_stages*/, const LinArray& /*active_lin*/,
        const IterArray& /*soc_trial_traj*/, double /*soc_alpha*/, const DirArray& /*base_dir*/,
        DirArray& /*dir_out*/, int /*N*/, double /*mu*/, double /*reg*/,
        InertiaStrategy /*strategy*/, const SolverConfig& /*config*/)
    {
        return { false };
    }

    virtual bool refine_direction(const IterArray& /*traj*/, const LinArray& /*lin*/,
        DirArray& /*dir*/, int /*N*/, double /*mu*/, double /*reg*/, const SolverConfig& /*config*/)
    {
        return false;
    }
};

} // namespace minisolver
