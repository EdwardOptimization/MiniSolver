#pragma once
#include "minisolver/algorithms/linear_solver.h"
#include "minisolver/core/logger.h"
#include "minisolver/solver/riccati.h"

namespace minisolver {

template <typename Model, int MAX_N>
class RiccatiSolver : public LinearSolver<Model::NX, Model::NU, Model::NC, Model::NP, MAX_N,
                          detail::model_nc_gen_v<Model>> {
public:
    static constexpr int NX = Model::NX;
    static constexpr int NU = Model::NU;
    static constexpr int NC = Model::NC;
    static constexpr int NP = Model::NP;
    static constexpr int NC_GEN = detail::model_nc_gen_v<Model>;

    using Base = LinearSolver<NX, NU, NC, NP, MAX_N, NC_GEN>;
    using typename Base::AffSlackDualArray;
    using typename Base::DirArray;
    using typename Base::IterArray;
    using typename Base::LinArray;
    using typename Base::ProbArray;

    RiccatiWorkspace<NX, NU, NC, MAX_N> workspace;

    LinearSolveResult solve(const IterArray& traj, const ProbArray& prob_stages,
        const LinArray& lin, DirArray& dir_out, int N, double mu, double reg,
        InertiaStrategy strategy, const SolverConfig& config) override
    {
        if (config.backend == Backend::GPU_MPX || config.backend == Backend::GPU_PCR) {
#ifdef USE_CUDA
            MLOG_ERROR("GPU backend is not implemented yet.");
#else
            MLOG_ERROR("CUDA not enabled; GPU backend is unsupported.");
#endif
            return { false };
        }

        return cpu_serial_factor_and_solve<Model, MAX_N>(
            traj, prob_stages, lin, dir_out, N, mu, reg, strategy, config, workspace);
    }

    LinearSolveResult solve_with_factors(const IterArray& traj, const ProbArray& prob_stages,
        const LinArray& lin, DirArray& dir_out, int N, double mu, const SolverConfig& config,
        const AffSlackDualArray* affine_slack_dual = nullptr) override
    {
        if (config.backend == Backend::GPU_MPX || config.backend == Backend::GPU_PCR) {
            return { false };
        }

        return cpu_serial_solve_with_factors<Model, MAX_N>(
            traj, prob_stages, lin, dir_out, N, mu, config, workspace, affine_slack_dual);
    }

    LinearSolveResult solve_soc(const IterArray& active_traj, const ProbArray& prob_stages,
        const LinArray& active_lin, const IterArray& soc_trial_traj, double soc_alpha,
        const DirArray& base_dir, DirArray& dir_out, int N, double mu, double reg,
        InertiaStrategy strategy, const SolverConfig& config) override
    {
        if (config.backend == Backend::GPU_MPX || config.backend == Backend::GPU_PCR) {
            return { false };
        }

        if (!workspace.has_valid_factors || workspace.factored_horizon != N) {
            if (&dir_out != &base_dir) {
                const LinearSolveResult factor_res
                    = cpu_serial_factor_and_solve<Model, MAX_N>(active_traj, prob_stages,
                        active_lin, dir_out, N, mu, reg, strategy, config, workspace);
                if (!factor_res.ok) {
                    return factor_res;
                }
            } else {
                DirArray scratch_dir;
                const LinearSolveResult factor_res
                    = cpu_serial_factor_and_solve<Model, MAX_N>(active_traj, prob_stages,
                        active_lin, scratch_dir, N, mu, reg, strategy, config, workspace);
                if (!factor_res.ok) {
                    return factor_res;
                }
            }
        }
        return cpu_serial_solve_soc_ipopt<Model, MAX_N>(active_traj, prob_stages, active_lin,
            soc_trial_traj, soc_alpha, base_dir, dir_out, N, config, workspace);
    }

    bool refine_direction(const IterArray& traj, const LinArray& lin, DirArray& dir, int N,
        double /*mu*/, double /*reg*/, const SolverConfig& config) override
    {
        if (config.direction_refinement != DirectionRefinementMode::DYNAMICS_DEFECT_ROLLOUT) {
            return true;
        }

        MSVec<double, NX> delta_x;
        delta_x.setZero();
        MSVec<double, NU> delta_u;

        double max_defect = 0.0;

        for (int k = 0; k < N; ++k) {
            delta_u.noalias() = workspace.stages[k].K * delta_x;

            MSVec<double, NX> linearization_defect = traj[k].f_resid - traj[k + 1].x;

            MSVec<double, NX> predicted_dx_next;
            predicted_dx_next.noalias() = lin[k].A * dir[k].dx;
            predicted_dx_next.noalias() += lin[k].B * dir[k].du;
            predicted_dx_next += linearization_defect;

            MSVec<double, NX> error = predicted_dx_next - dir[k + 1].dx;
            double err_norm = MatOps::norm_inf(error);
            if (err_norm > max_defect) {
                max_defect = err_norm;
            }

            MSVec<double, NX> delta_x_next;
            delta_x_next.noalias() = lin[k].A * delta_x;
            delta_x_next.noalias() += lin[k].B * delta_u;
            delta_x_next += error;

            dir[k].dx += delta_x;
            dir[k].du += delta_u;

            delta_x = delta_x_next;
        }

        dir[N].dx += delta_x;

        if (config.print_level >= PrintLevel::DEBUG) {
            MLOG_DEBUG("Direction refinement: max dynamic defect corrected = " << max_defect);
        }

        return true;
    }
};

} // namespace minisolver
