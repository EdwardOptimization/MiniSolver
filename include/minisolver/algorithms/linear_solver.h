#pragma once
#include "minisolver/algorithms/linear_solve_result.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"

namespace minisolver {

template <typename TrajArray> class LinearSolver {
public:
    virtual ~LinearSolver() = default;

    // Solves the KKT system for the search direction (dx, du, ds, dlam)
    // affine_traj: If provided, adds Mehrotra corrector term (ds_aff * dlam_aff) to the RHS
    virtual LinearSolveResult solve(TrajArray& traj, int N, double mu, double reg,
        InertiaStrategy strategy, const SolverConfig& config,
        const TrajArray* affine_traj = nullptr)
        = 0;

    // Overload for SOC (Second Order Correction)
    virtual LinearSolveResult solve_soc(TrajArray& /*traj*/, const TrajArray& /*soc_rhs_traj*/,
        int /*N*/, double /*mu*/, double /*reg*/, InertiaStrategy /*strategy*/,
        const SolverConfig& /*config*/)
    {
        return false;
    }

    // Optional post-solve direction refinement. Implementations may use original_system
    // as a read-only backup of the linearized system before in-place factorization.
    virtual bool refine_direction(TrajArray& /*traj*/, const TrajArray& /*original_system*/,
        int /*N*/, double /*mu*/, double /*reg*/, const SolverConfig& /*config*/)
    {
        return false;
    }
};

}
