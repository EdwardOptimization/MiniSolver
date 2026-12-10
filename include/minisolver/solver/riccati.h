#pragma once
#include <array>
#ifdef USE_EIGEN
#include <Eigen/Dense>
#endif
#include "minisolver/algorithms/linear_solve_result.h"
#include "minisolver/core/constraint_semantics.h"
#include "minisolver/core/model_traits.h"
#include "minisolver/core/solver_options.h"
#include "minisolver/core/types.h"
#include "minisolver/matrix/matrix_defs.h"

namespace minisolver {

template <int NU> struct QuuStageFactor {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif
    bool use_explicit_inv = true;
    MSMat<double, NU, NU> Quu_inv;
    MSSPDSolver<MSMat<double, NU, NU>> spd_solver;
};

template <int _NX, int _NU, int _NC, int MAX_N> struct RiccatiWorkspace {
#ifdef USE_EIGEN
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
#endif
    static constexpr int NX = _NX;
    static constexpr int NU = _NU;
    static constexpr int NC = _NC;

    using StageWorkspace = StageRiccatiWorkspace<double, NX, NU, NC>;

    std::array<StageWorkspace, MAX_N + 1> stages;
    std::array<QuuStageFactor<NU>, MAX_N> quu_factors;

    // Temporary scratch matrices for unfused backward pass
    MSMat<double, NX, NX> VxxA;
    MSMat<double, NX, NU> VxxB;
    MSVec<double, NX> Vxx_d;

    bool has_valid_factors = false;
    int factored_horizon = -1;
    LinearSolveResult last_factor_result { false };

    RiccatiWorkspace() = default;
};

namespace internal {
    template <typename T, typename = void> struct has_fused_riccati_step : std::false_type { };

    template <typename T>
    struct has_fused_riccati_step<T,
        std::void_t<decltype(&T::template compute_fused_riccati_step<double>)>> : std::true_type {
    };

    template <typename ModelType>
    bool is_fused_riccati_integrator_compatible(IntegratorType integrator)
    {
        return detail::generated_integrator_matches<ModelType>(integrator);
    }

    inline double positive_barrier_gap(double value, double min_value)
    {
        return value < min_value ? min_value : value;
    }
} // namespace internal

template <typename ModelType, typename IterStage, typename ProbStage, typename LinStage,
    typename RicStage, typename AffStep = AffineSlackDual<double, IterStage::NC>>
void compute_barrier_rhs_from_sigma(const IterStage& iter, const ProbStage& prob,
    const LinStage& lin, RicStage& ric, double mu, const SolverConfig& config,
    const AffStep* aff_step = nullptr, bool is_terminal = false)
{
    ric.q_bar = lin.q;
    ric.r_bar = lin.r;

    if constexpr (IterStage::NC == 0) {
        (void)iter;
        (void)prob;
        (void)mu;
        (void)config;
        (void)aff_step;
        (void)is_terminal;
        return;
    }

    const bool row_scaled = detail::constraint_row_scaling_active(config);
    MSVec<double, LinStage::NC_GEN> grad_mod_gen;

    for (int i = 0; i < IterStage::NC; ++i) {
        double s_i = iter.s(i);
        double lam_i = iter.lam(i);
        if (s_i < config.min_barrier_slack) {
            s_i = config.min_barrier_slack;
        }

        const double sigma_val = ric.sigma(i);

        double r_y = s_i * lam_i - mu;
        if (aff_step) {
            r_y += aff_step->ds(i) * aff_step->dlam(i);
        }

        const double g_val_i = iter.g_val(i);
        double grad_mod_i = 0.0;

        if (detail::hard_constraint_row<ModelType>(i)) {
            double r_eq = g_val_i + s_i;
            const double term2 = r_y / s_i;
            grad_mod_i = sigma_val * r_eq - term2 + lam_i;
        } else if (detail::active_l1_soft_constraint<ModelType>(prob, i, config)) {
            const double w = prob.l1_weight(i);
            double soft_s_i = iter.soft_s(i);
            if (soft_s_i < config.min_barrier_slack) {
                soft_s_i = config.min_barrier_slack;
            }
            const double soft_dual_i = detail::positive_l1_soft_dual_gap(
                detail::l1_soft_dual_gap_from_values<ModelType>(prob, i, lam_i, soft_s_i), w,
                config);
            const double soft_denom_i = detail::l1_soft_stationarity_denominator<ModelType>(
                prob, i, soft_s_i, soft_dual_i);

            double r_eq = g_val_i + s_i - soft_s_i;
            double r_z = soft_s_i * soft_dual_i - mu;
            if (aff_step) {
                const double dsoft_s_i = aff_step->dsoft_s(i);
                const double dlam_aff_i = aff_step->dlam(i);
                const double dsoft_dual_i = detail::l1_soft_dual_direction_from_values<ModelType>(
                    prob, i, dlam_aff_i, dsoft_s_i);
                r_z += dsoft_s_i * dsoft_dual_i;
            }

            double term_correction = r_eq - r_y / lam_i + r_z / soft_denom_i;
            grad_mod_i = lam_i + sigma_val * term_correction;
        } else {
            const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
            double r_prim_L2 = g_val_i + s_i - lam_i / w;
            const double term2 = sigma_val * (r_y / lam_i);
            grad_mod_i = sigma_val * r_prim_L2 - term2 + lam_i;
        }

        if constexpr (detail::model_nc_box_v<ModelType> > 0) {
            const ConstraintRowMeta meta = detail::constraint_row_meta<ModelType>(i);
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                const double c = detail::effective_box_coeff(meta, i, prob, row_scaled);
                ric.q_bar(meta.index) += c * grad_mod_i;
            } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                if (!is_terminal) {
                    const double c = detail::effective_box_coeff(meta, i, prob, row_scaled);
                    ric.r_bar(meta.index) += c * grad_mod_i;
                }
            } else {
                if constexpr (LinStage::NC_GEN > 0) {
                    grad_mod_gen(meta.index) = grad_mod_i;
                }
            }
        } else {
            (void)row_scaled;
            (void)is_terminal;
            if constexpr (LinStage::NC_GEN > 0) {
                grad_mod_gen(i) = grad_mod_i;
            }
        }
    }

    if constexpr (LinStage::NC_GEN > 0) {
#ifdef USE_CUSTOM_MATRIX
        MatOps::mult_add_transA_v(ric.q_bar, lin.C, grad_mod_gen);
        MatOps::mult_add_transA_v(ric.r_bar, lin.D, grad_mod_gen);
#else
        ric.q_bar.noalias() += lin.C.transpose() * grad_mod_gen;
        ric.r_bar.noalias() += lin.D.transpose() * grad_mod_gen;
#endif
    }
}

template <typename ModelType, typename IterStage, typename ProbStage, typename LinStage,
    typename RicStage, typename AffStep = AffineSlackDual<double, IterStage::NC>>
void compute_barrier_derivatives(const IterStage& iter, const ProbStage& prob, const LinStage& lin,
    RicStage& ric, double mu, const SolverConfig& config, const AffStep* aff_step = nullptr,
    bool is_terminal = false)
{
    ric.Q_bar = lin.Q;
    ric.R_bar = lin.R;
    ric.H_bar = lin.H;

    const bool row_scaled = detail::constraint_row_scaling_active(config);
    MSVec<double, LinStage::NC_GEN> sigma_gen;

    for (int i = 0; i < IterStage::NC; ++i) {
        double s_i = iter.s(i);
        double lam_i = iter.lam(i);

        if (s_i < config.min_barrier_slack) {
            s_i = config.min_barrier_slack;
        }

        double sigma_val = lam_i / s_i;

        if (detail::hard_constraint_row<ModelType>(i)) {
            // Standard hard barrier derivative.
        } else if (detail::active_l1_soft_constraint<ModelType>(prob, i, config)) {
            const double w = prob.l1_weight(i);
            double soft_s_i = iter.soft_s(i);
            if (soft_s_i < config.min_barrier_slack) {
                soft_s_i = config.min_barrier_slack;
            }
            const double soft_dual_i = detail::positive_l1_soft_dual_gap(
                detail::l1_soft_dual_gap_from_values<ModelType>(prob, i, lam_i, soft_s_i), w,
                config);
            const double soft_denom_i = detail::l1_soft_stationarity_denominator<ModelType>(
                prob, i, soft_s_i, soft_dual_i);

            double term_hard = s_i / lam_i;
            double term_soft = soft_s_i / soft_denom_i;

            sigma_val = 1.0 / (term_hard + term_soft);
        } else {
            const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
            sigma_val = 1.0 / (s_i / lam_i + 1.0 / w);
        }

        ric.sigma(i) = sigma_val;

        if constexpr (detail::model_nc_box_v<ModelType> > 0) {
            const ConstraintRowMeta meta = detail::constraint_row_meta<ModelType>(i);
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                const double c = detail::effective_box_coeff(meta, i, prob, row_scaled);
                ric.Q_bar(meta.index, meta.index) += sigma_val * (c * c);
            } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                if (!is_terminal) {
                    const double c = detail::effective_box_coeff(meta, i, prob, row_scaled);
                    ric.R_bar(meta.index, meta.index) += sigma_val * (c * c);
                }
            } else {
                if constexpr (LinStage::NC_GEN > 0) {
                    sigma_gen(meta.index) = sigma_val;
                }
            }
        } else {
            (void)row_scaled;
            if constexpr (LinStage::NC_GEN > 0) {
                sigma_gen(i) = sigma_val;
            }
        }
    }

    if constexpr (LinStage::NC_GEN > 0) {
#ifdef USE_CUSTOM_MATRIX
        MatOps::weighted_mult_add_transA(ric.Q_bar, lin.C, sigma_gen, lin.C);
        MatOps::weighted_mult_add_transA(ric.R_bar, lin.D, sigma_gen, lin.D);
        MatOps::weighted_mult_add_transA(ric.H_bar, lin.D, sigma_gen, lin.C);
#else
        MSDiag<double, LinStage::NC_GEN> SigmaMat(sigma_gen);

        MSMat<double, LinStage::NC_GEN, IterStage::NX> tempC = SigmaMat * lin.C;
        MSMat<double, LinStage::NC_GEN, IterStage::NU> tempD = SigmaMat * lin.D;

        ric.Q_bar.noalias() += lin.C.transpose() * tempC;
        ric.R_bar.noalias() += lin.D.transpose() * tempD;
        ric.H_bar.noalias() += lin.D.transpose() * tempC;
#endif
    }

    compute_barrier_rhs_from_sigma<ModelType>(
        iter, prob, lin, ric, mu, config, aff_step, is_terminal);
}

template <typename ModelType, typename IterStage, typename ProbStage, typename LinStage,
    typename DirStage, typename AffStep = DirStage>
void recover_dual_search_directions(const IterStage& iter, const ProbStage& prob,
    const LinStage& lin, DirStage& dir, double mu, const SolverConfig& config,
    const AffStep* aff_step = nullptr, bool is_terminal = false)
{
    MSVec<double, LinStage::NC_GEN> gen_constraint_step;
    if constexpr (LinStage::NC_GEN > 0) {
        gen_constraint_step.noalias() = lin.C * dir.dx;
        if (!is_terminal) {
            MatOps::mult_add(gen_constraint_step, lin.D, dir.du);
        }
    }
    const bool row_scaled = detail::constraint_row_scaling_active(config);

    for (int i = 0; i < IterStage::NC; ++i) {
        double cstep_i = 0.0;
        if constexpr (detail::model_nc_box_v<ModelType> > 0) {
            const ConstraintRowMeta meta = detail::constraint_row_meta<ModelType>(i);
            if (meta.kind == ConstraintRowKind::BOX_STATE) {
                cstep_i
                    = detail::effective_box_coeff(meta, i, prob, row_scaled) * dir.dx(meta.index);
            } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                if (!is_terminal) {
                    cstep_i = detail::effective_box_coeff(meta, i, prob, row_scaled)
                        * dir.du(meta.index);
                }
            } else {
                if constexpr (LinStage::NC_GEN > 0) {
                    cstep_i = gen_constraint_step(meta.index);
                }
            }
        } else {
            (void)row_scaled;
            if constexpr (LinStage::NC_GEN > 0) {
                cstep_i = gen_constraint_step(i);
            }
        }

        double s_i = iter.s(i);
        if (s_i < config.min_barrier_slack) {
            s_i = config.min_barrier_slack;
        }

        double lam_i = iter.lam(i);
        if (lam_i < config.min_barrier_slack) {
            lam_i = config.min_barrier_slack;
        }
        double r_y = s_i * lam_i - mu;
        if (aff_step) {
            r_y += aff_step->ds(i) * aff_step->dlam(i);
        }

        const double g_val_i = iter.g_val(i);

        if (detail::hard_constraint_row<ModelType>(i)) {
            double r_prim = g_val_i + s_i;
            double term_rhs = -r_y + lam_i * (r_prim + cstep_i);
            dir.dlam(i) = (1.0 / s_i) * term_rhs;
            dir.ds(i) = -r_prim - cstep_i;
            dir.dsoft_s(i) = 0.0;
        } else if (detail::active_l1_soft_constraint<ModelType>(prob, i, config)) {
            const double w = prob.l1_weight(i);
            double soft_s_i = iter.soft_s(i);
            if (soft_s_i < config.min_barrier_slack) {
                soft_s_i = config.min_barrier_slack;
            }
            const double soft_dual_i = detail::positive_l1_soft_dual_gap(
                detail::l1_soft_dual_gap_from_values<ModelType>(prob, i, lam_i, soft_s_i), w,
                config);
            const double soft_denom_i = detail::l1_soft_stationarity_denominator<ModelType>(
                prob, i, soft_s_i, soft_dual_i);

            double term_hard = s_i / lam_i;
            double term_soft = soft_s_i / soft_denom_i;
            double sigma_val = 1.0 / (term_hard + term_soft);

            double r_eq = g_val_i + s_i - soft_s_i;
            double r_z = soft_s_i * soft_dual_i - mu;
            if (aff_step) {
                const double dsoft_dual_i = detail::l1_soft_dual_direction_from_values<ModelType>(
                    prob, i, aff_step->dlam(i), aff_step->dsoft_s(i));
                r_z += aff_step->dsoft_s(i) * dsoft_dual_i;
            }

            double eff_r = r_eq - r_y / lam_i + r_z / soft_denom_i;

            double dlam = sigma_val * (cstep_i + eff_r);
            dir.dlam(i) = dlam;

            dir.dsoft_s(i) = -(r_z - soft_s_i * dlam) / soft_denom_i;
            dir.ds(i) = (-r_y - s_i * dlam) / lam_i;
        } else {
            const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
            double r_prim_L2 = g_val_i + s_i - lam_i / w;
            double term_rhs = -r_y + lam_i * (r_prim_L2 + cstep_i);
            double factor = 1.0 / (s_i + lam_i / w);
            dir.dlam(i) = factor * term_rhs;
            dir.ds(i) = -r_prim_L2 - cstep_i + dir.dlam(i) / w;
            dir.dsoft_s(i) = 0.0;
        }
    }
}

template <typename ModelType, typename IterStage, typename ProbStage>
double compute_ipopt_soc_curvature_residual_row(const IterStage& active_iter,
    const IterStage& trial_iter, const ProbStage& prob, double soc_alpha,
    const SolverConfig& config, int row)
{
    const double one_minus_alpha = 1.0 - soc_alpha;
    if (detail::hard_constraint_row<ModelType>(row)) {
        const double r_active = active_iter.g_val(row) + active_iter.s(row);
        const double r_trial = trial_iter.g_val(row) + trial_iter.s(row);
        return r_trial - one_minus_alpha * r_active;
    }
    if (detail::active_l1_soft_constraint<ModelType>(prob, row, config)) {
        const double r_active
            = active_iter.g_val(row) + active_iter.s(row) - active_iter.soft_s(row);
        const double r_trial = trial_iter.g_val(row) + trial_iter.s(row) - trial_iter.soft_s(row);
        return r_trial - one_minus_alpha * r_active;
    }
    const double w = detail::effective_l2_soft_weight<ModelType>(prob, row, config);
    const double r_active = active_iter.g_val(row) + active_iter.s(row) - active_iter.lam(row) / w;
    const double r_trial = trial_iter.g_val(row) + trial_iter.s(row) - trial_iter.lam(row) / w;
    return r_trial - one_minus_alpha * r_active;
}

template <typename MatrixType>
bool fast_inverse(const MatrixType& A, MatrixType& A_inv, double epsilon = 1e-9)
{
    constexpr int ROWS = MatrixType::RowsAtCompileTime;

    if constexpr (ROWS == 1) {
        double val = A(0, 0);
        if (val <= epsilon) {
            return false;
        }
        A_inv(0, 0) = 1.0 / val;
        return true;
    } else if constexpr (ROWS == 2) {
        double det = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
        if (A(0, 0) <= epsilon) {
            return false;
        }
        if (det <= epsilon) {
            return false;
        }

        double inv_det = 1.0 / det;
        A_inv(0, 0) = A(1, 1) * inv_det;
        A_inv(0, 1) = -A(0, 1) * inv_det;
        A_inv(1, 0) = -A(1, 0) * inv_det;
        A_inv(1, 1) = A(0, 0) * inv_det;
        return true;
    } else if constexpr (ROWS == 3) {
        double A00 = A(0, 0), A01 = A(0, 1), A02 = A(0, 2);
        double A10 = A(1, 0), A11 = A(1, 1), A12 = A(1, 2);
        double A20 = A(2, 0), A21 = A(2, 1), A22 = A(2, 2);

        if (A00 <= epsilon) {
            return false;
        }
        double det2 = A00 * A11 - A01 * A10;
        if (det2 <= epsilon) {
            return false;
        }

        double det = A00 * (A11 * A22 - A12 * A21) - A01 * (A10 * A22 - A12 * A20)
            + A02 * (A10 * A21 - A11 * A20);

        if (det <= epsilon) {
            return false;
        }
        double inv_det = 1.0 / det;

        A_inv(0, 0) = (A11 * A22 - A12 * A21) * inv_det;
        A_inv(0, 1) = (A02 * A21 - A01 * A22) * inv_det;
        A_inv(0, 2) = (A01 * A12 - A02 * A11) * inv_det;

        A_inv(1, 0) = (A12 * A20 - A10 * A22) * inv_det;
        A_inv(1, 1) = (A00 * A22 - A02 * A20) * inv_det;
        A_inv(1, 2) = (A02 * A10 - A00 * A12) * inv_det;

        A_inv(2, 0) = (A10 * A21 - A11 * A20) * inv_det;
        A_inv(2, 1) = (A01 * A20 - A00 * A21) * inv_det;
        A_inv(2, 2) = (A00 * A11 - A01 * A10) * inv_det;
        return true;
    } else {
        return MatOps::cholesky_solve(A, MatrixType::Identity(), A_inv);
    }
}

template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_factor_and_solve(const IterArray& traj, const ProbArray& prob_stages,
    const LinArray& lin, DirArray& dir_out, int N, double mu, double reg, InertiaStrategy strategy,
    const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws,
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr)
{
    constexpr int NX = ModelType::NX;
    constexpr int NU = ModelType::NU;
    using AffStep = AffineSlackDual<double, ModelType::NC>;

    ws.has_valid_factors = false;
    ws.factored_horizon = -1;
    ws.last_factor_result = { false };

    LinearSolveResult result { true };

    for (int k = 0; k <= N; ++k) {
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        compute_barrier_derivatives<ModelType>(
            traj[k], prob_stages[k], lin[k], ws.stages[k], mu, config, aff_step, k == N);
    }

    MSVec<double, NX> Vx = ws.stages[N].q_bar;
    MSMat<double, NX, NX> Vxx = ws.stages[N].Q_bar;
    for (int i = 0; i < NX; ++i) {
        Vxx(i, i) += reg;
    }
    ws.stages[N].Vxx = Vxx;

    for (int k = N - 1; k >= 0; --k) {
        const auto& l = lin[k];
        auto& ric = ws.stages[k];
        auto& qfactor = ws.quu_factors[k];
        bool used_fused_kernel = false;

        if constexpr (internal::has_fused_riccati_step<ModelType>::value) {
            if (internal::is_fused_riccati_integrator_compatible<ModelType>(config.integrator)) {
                ModelType::compute_fused_riccati_step(Vxx, Vx, l, ric);
                used_fused_kernel = true;

                if (config.enable_defect_correction) {
                    MSVec<double, NX> defect = traj[k].f_resid - traj[k + 1].x;
                    MSVec<double, NX> Vxx_d = Vxx * defect;
                    MatOps::mult_add_transA_v(ric.q_bar, l.A, Vxx_d);
                    MatOps::mult_add_transA_v(ric.r_bar, l.B, Vxx_d);
                }
            }
        }

        if (!used_fused_kernel) {
            ws.VxxA.noalias() = Vxx * l.A;
            ws.VxxB.noalias() = Vxx * l.B;

            if (config.enable_defect_correction) {
                MSVec<double, NX> defect = traj[k].f_resid - traj[k + 1].x;
                ws.Vxx_d = Vxx * defect;

                MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
                MatOps::mult_add_transA_v(ric.q_bar, l.A, ws.Vxx_d);

                MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
                MatOps::mult_add_transA_v(ric.r_bar, l.B, ws.Vxx_d);
            } else {
                MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
                MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
            }

            MatOps::mult_add_transA(ric.Q_bar, l.A, ws.VxxA);
            MatOps::mult_add_transA(ric.R_bar, l.B, ws.VxxB);
            MatOps::mult_add_transA(ric.H_bar, l.B, ws.VxxA);
        }

        if (strategy == InertiaStrategy::REGULARIZATION) {
            for (int i = 0; i < NU; ++i) {
                ric.R_bar(i, i) += reg;
            }
        } else {
            for (int i = 0; i < NU; ++i) {
                ric.R_bar(i, i) += config.reg_min;
            }
        }

        if (strategy == InertiaStrategy::REGULARIZATION && NU <= 3) {
            qfactor.use_explicit_inv = true;
            bool inv_ok = fast_inverse(ric.R_bar, qfactor.Quu_inv, config.singular_threshold);
            if (!inv_ok) {
                qfactor.Quu_inv = ric.R_bar;
                for (int i = 0; i < NU; ++i) {
                    qfactor.Quu_inv(i, i) += config.singular_threshold;
                }
                qfactor.spd_solver.compute(qfactor.Quu_inv);
                if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                    return { false };
                }

                bool used_freeze_fallback = false;
                MatOps::setZero(qfactor.Quu_inv);

                if constexpr (NU == 1) {
                    inv_ok = false;
                } else if constexpr (NU == 2) {
                    const double a00 = ric.R_bar(0, 0);
                    const double a11 = ric.R_bar(1, 1);
                    int keep = -1;
                    double best = config.singular_threshold;
                    if (a00 > best) {
                        best = a00;
                        keep = 0;
                    }
                    if (a11 > best) {
                        best = a11;
                        keep = 1;
                    }
                    if (keep >= 0) {
                        qfactor.Quu_inv(keep, keep) = 1.0 / ((keep == 0) ? a00 : a11);
                        inv_ok = true;
                        used_freeze_fallback = true;
                    }
                } else if constexpr (NU == 3) {
                    auto is_spd_2x2 = [&](int i, int j) -> bool {
                        const double aii = ric.R_bar(i, i);
                        const double ajj = ric.R_bar(j, j);
                        const double aij = ric.R_bar(i, j);
                        const double aji = ric.R_bar(j, i);
                        const double det = aii * ajj - aij * aji;
                        return (aii > config.singular_threshold)
                            && (det > config.singular_threshold);
                    };
                    auto det_2x2 = [&](int i, int j) -> double {
                        const double aii = ric.R_bar(i, i);
                        const double ajj = ric.R_bar(j, j);
                        const double aij = ric.R_bar(i, j);
                        const double aji = ric.R_bar(j, i);
                        return aii * ajj - aij * aji;
                    };

                    int keep_i = -1;
                    int keep_j = -1;
                    double best_det = config.singular_threshold;
                    for (int i = 0; i < 3; ++i) {
                        for (int j = i + 1; j < 3; ++j) {
                            if (!is_spd_2x2(i, j)) {
                                continue;
                            }
                            const double d = det_2x2(i, j);
                            if (d > best_det) {
                                best_det = d;
                                keep_i = i;
                                keep_j = j;
                            }
                        }
                    }

                    if (keep_i >= 0) {
                        const int i = keep_i;
                        const int j = keep_j;
                        const double aii = ric.R_bar(i, i);
                        const double ajj = ric.R_bar(j, j);
                        const double aij = ric.R_bar(i, j);
                        const double aji = ric.R_bar(j, i);
                        const double det = aii * ajj - aij * aji;
                        const double inv_det = 1.0 / det;

                        qfactor.Quu_inv(i, i) = ajj * inv_det;
                        qfactor.Quu_inv(i, j) = -aij * inv_det;
                        qfactor.Quu_inv(j, i) = -aji * inv_det;
                        qfactor.Quu_inv(j, j) = aii * inv_det;
                        inv_ok = true;
                        used_freeze_fallback = true;
                    } else {
                        int keep = -1;
                        double best = config.singular_threshold;
                        for (int i = 0; i < 3; ++i) {
                            const double aii = ric.R_bar(i, i);
                            if (aii > best) {
                                best = aii;
                                keep = i;
                            }
                        }
                        if (keep >= 0) {
                            qfactor.Quu_inv(keep, keep) = 1.0 / ric.R_bar(keep, keep);
                            inv_ok = true;
                            used_freeze_fallback = true;
                        }
                    }
                }

                if (!inv_ok) {
                    return { false };
                }
                if (used_freeze_fallback) {
                    result.degraded_step = true;
                    result.degraded_riccati_freeze_count++;
                }
            }

            ric.d.noalias() = -qfactor.Quu_inv * ric.r_bar;
            ric.K.noalias() = -qfactor.Quu_inv * ric.H_bar;
        } else {
            qfactor.use_explicit_inv = false;
            qfactor.spd_solver.compute(ric.R_bar);

            if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                if (strategy == InertiaStrategy::REGULARIZATION) {
                    for (int i = 0; i < NU; ++i) {
                        ric.R_bar(i, i) += config.regularization_step;
                    }
                    qfactor.spd_solver.compute(ric.R_bar);
                    if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                        return { false };
                    }
                }

                if (strategy == InertiaStrategy::IGNORE_SINGULAR) {
                    bool fixed = false;
                    for (int i = 0; i < NU; ++i) {
                        if (ric.R_bar(i, i) < config.singular_threshold) {
                            ric.R_bar(i, i) += config.huge_penalty;
                            fixed = true;
                        }
                    }
                    if (fixed) {
                        qfactor.spd_solver.compute(ric.R_bar);
                        if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                            return { false };
                        }
                    } else {
                        return { false };
                    }
                }

                if (strategy == InertiaStrategy::SATURATION) {
                    const double sat_floor = (reg > config.reg_min) ? reg : config.reg_min;
                    for (int i = 0; i < NU; ++i) {
                        if (ric.R_bar(i, i) < sat_floor) {
                            ric.R_bar(i, i) = sat_floor;
                        }
                    }
                    qfactor.spd_solver.compute(ric.R_bar);
                    if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                        for (int i = 0; i < NU; ++i) {
                            ric.R_bar(i, i) += config.regularization_step;
                        }
                        qfactor.spd_solver.compute(ric.R_bar);
                        if (!MatOps::is_spd_solver_success(qfactor.spd_solver)) {
                            return { false };
                        }
                    }
                }
            }

            ric.d = -ric.r_bar;
            MatOps::solve_spd_inplace(qfactor.spd_solver, ric.d);

            ric.K = -ric.H_bar;
            MatOps::solve_spd_inplace(qfactor.spd_solver, ric.K);
        }

        Vx = ric.q_bar;
        MatOps::mult_add_transA_v(Vx, ric.H_bar, ric.d);

        Vxx = ric.Q_bar;
        MatOps::mult_add_transA(Vxx, ric.H_bar, ric.K);
        MatOps::symmetrize(Vxx);
        for (int i = 0; i < NX; ++i) {
            Vxx(i, i) += reg;
        }
        ric.Vxx = Vxx;
    }

    dir_out[0].dx.setZero();

    for (int k = 0; k < N; ++k) {
        const auto& ric = ws.stages[k];
        const auto& l = lin[k];
        dir_out[k].du.noalias() = ric.K * dir_out[k].dx + ric.d;

        MSVec<double, NX> defect = traj[k].f_resid - traj[k + 1].x;

        dir_out[k + 1].dx.noalias() = l.A * dir_out[k].dx;
        MatOps::mult_add(dir_out[k + 1].dx, l.B, dir_out[k].du);
        dir_out[k + 1].dx += defect;

        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        recover_dual_search_directions<ModelType>(
            traj[k], prob_stages[k], l, dir_out[k], mu, config, aff_step, false);
    }

    dir_out[N].du.setZero();
    const AffStep* aff_step_N = affine_dir ? &((*affine_dir)[N]) : nullptr;
    recover_dual_search_directions<ModelType>(
        traj[N], prob_stages[N], lin[N], dir_out[N], mu, config, aff_step_N, true);

    ws.has_valid_factors = true;
    ws.factored_horizon = N;
    ws.last_factor_result = result;
    return result;
}

template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_solve_with_factors(const IterArray& traj, const ProbArray& prob_stages,
    const LinArray& lin, DirArray& dir_out, int N, double mu, const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws,
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr)
{
    if (!ws.has_valid_factors || ws.factored_horizon != N) {
        return { false };
    }

    constexpr int NX = ModelType::NX;
    using AffStep = AffineSlackDual<double, ModelType::NC>;

    for (int k = 0; k <= N; ++k) {
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        compute_barrier_rhs_from_sigma<ModelType>(
            traj[k], prob_stages[k], lin[k], ws.stages[k], mu, config, aff_step, k == N);
    }

    MSVec<double, NX> Vx = ws.stages[N].q_bar;

    for (int k = N - 1; k >= 0; --k) {
        const auto& l = lin[k];
        auto& ric = ws.stages[k];
        auto& qfactor = ws.quu_factors[k];
        const auto& Vxx_next = ws.stages[k + 1].Vxx;

        if (config.enable_defect_correction) {
            MSVec<double, NX> defect = traj[k].f_resid - traj[k + 1].x;
            ws.Vxx_d = Vxx_next * defect;

            MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
            MatOps::mult_add_transA_v(ric.q_bar, l.A, ws.Vxx_d);

            MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
            MatOps::mult_add_transA_v(ric.r_bar, l.B, ws.Vxx_d);
        } else {
            MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
            MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
        }

        if (qfactor.use_explicit_inv) {
            ric.d.noalias() = -qfactor.Quu_inv * ric.r_bar;
        } else {
            ric.d = -ric.r_bar;
            MatOps::solve_spd_inplace(qfactor.spd_solver, ric.d);
        }

        Vx = ric.q_bar;
        MatOps::mult_add_transA_v(Vx, ric.H_bar, ric.d);
    }

    dir_out[0].dx.setZero();

    for (int k = 0; k < N; ++k) {
        const auto& ric = ws.stages[k];
        const auto& l = lin[k];
        dir_out[k].du.noalias() = ric.K * dir_out[k].dx + ric.d;

        MSVec<double, NX> defect = traj[k].f_resid - traj[k + 1].x;

        dir_out[k + 1].dx.noalias() = l.A * dir_out[k].dx;
        MatOps::mult_add(dir_out[k + 1].dx, l.B, dir_out[k].du);
        dir_out[k + 1].dx += defect;

        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        recover_dual_search_directions<ModelType>(
            traj[k], prob_stages[k], l, dir_out[k], mu, config, aff_step, false);
    }

    dir_out[N].du.setZero();
    const AffStep* aff_step_N = affine_dir ? &((*affine_dir)[N]) : nullptr;
    recover_dual_search_directions<ModelType>(
        traj[N], prob_stages[N], lin[N], dir_out[N], mu, config, aff_step_N, true);

    return { true, ws.last_factor_result.degraded_step, 0 };
}

// Standard IPOPT second-order correction (Wachter & Biegler 2006, Section 2.4, Eq. 27):
// Computes the full replaced search direction d_soc = base_dir + delta_curv from active_traj,
// reusing the active KKT factorization and replacing constraint/dynamics residuals with
// c_soc = soc_alpha * c(z_active) + c(z_trial) (i.e., curvature delta c(z_trial) -
// (1-alpha)*c(z_active)).
template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_solve_soc_ipopt(const IterArray& active_traj,
    const ProbArray& prob_stages, const LinArray& lin, const IterArray& trial_traj,
    double soc_alpha, const DirArray& base_dir, DirArray& dir_out, int N,
    const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws)
{
    if (!ws.has_valid_factors || ws.factored_horizon != N) {
        return { false };
    }

    constexpr int NX = ModelType::NX;
    constexpr int NU = ModelType::NU;
    constexpr int NC = ModelType::NC;
    using LinStage = typename LinArray::value_type;
    const double one_minus_alpha = 1.0 - soc_alpha;
    const bool row_scaled = detail::constraint_row_scaling_active(config);

    for (int k = 0; k <= N; ++k) {
        auto& ric = ws.stages[k];
        ric.q_bar.setZero();
        ric.r_bar.setZero();
        const bool is_terminal = (k == N);
        MSVec<double, LinStage::NC_GEN> grad_mod_gen;
        for (int i = 0; i < NC; ++i) {
            const double delta_r = compute_ipopt_soc_curvature_residual_row<ModelType>(
                active_traj[k], trial_traj[k], prob_stages[k], soc_alpha, config, i);
            const double grad_mod_i = ric.sigma(i) * delta_r;

            if constexpr (detail::model_nc_box_v<ModelType> > 0) {
                const ConstraintRowMeta meta = detail::constraint_row_meta<ModelType>(i);
                if (meta.kind == ConstraintRowKind::BOX_STATE) {
                    const double c
                        = detail::effective_box_coeff(meta, i, prob_stages[k], row_scaled);
                    ric.q_bar(meta.index) += c * grad_mod_i;
                } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                    if (!is_terminal) {
                        const double c
                            = detail::effective_box_coeff(meta, i, prob_stages[k], row_scaled);
                        ric.r_bar(meta.index) += c * grad_mod_i;
                    }
                } else {
                    if constexpr (LinStage::NC_GEN > 0) {
                        grad_mod_gen(meta.index) = grad_mod_i;
                    }
                }
            } else {
                (void)is_terminal;
                if constexpr (LinStage::NC_GEN > 0) {
                    grad_mod_gen(i) = grad_mod_i;
                }
            }
        }
        if constexpr (LinStage::NC_GEN > 0) {
#ifdef USE_CUSTOM_MATRIX
            MatOps::mult_add_transA_v(ric.q_bar, lin[k].C, grad_mod_gen);
            MatOps::mult_add_transA_v(ric.r_bar, lin[k].D, grad_mod_gen);
#else
            ric.q_bar.noalias() += lin[k].C.transpose() * grad_mod_gen;
            ric.r_bar.noalias() += lin[k].D.transpose() * grad_mod_gen;
#endif
        }
    }

    MSVec<double, NX> Vx = ws.stages[N].q_bar;

    for (int k = N - 1; k >= 0; --k) {
        const auto& l = lin[k];
        auto& ric = ws.stages[k];
        auto& qfactor = ws.quu_factors[k];
        const auto& Vxx_next = ws.stages[k + 1].Vxx;

        if (config.enable_defect_correction) {
            const MSVec<double, NX> defect_active = active_traj[k].f_resid - active_traj[k + 1].x;
            const MSVec<double, NX> defect_trial = trial_traj[k].f_resid - trial_traj[k + 1].x;
            const MSVec<double, NX> delta_defect = defect_trial - defect_active * one_minus_alpha;
            ws.Vxx_d = Vxx_next * delta_defect;

            MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
            MatOps::mult_add_transA_v(ric.q_bar, l.A, ws.Vxx_d);

            MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
            MatOps::mult_add_transA_v(ric.r_bar, l.B, ws.Vxx_d);
        } else {
            MatOps::mult_add_transA_v(ric.q_bar, l.A, Vx);
            MatOps::mult_add_transA_v(ric.r_bar, l.B, Vx);
        }

        if (qfactor.use_explicit_inv) {
            ric.d.noalias() = -qfactor.Quu_inv * ric.r_bar;
        } else {
            ric.d = -ric.r_bar;
            MatOps::solve_spd_inplace(qfactor.spd_solver, ric.d);
        }

        Vx = ric.q_bar;
        MatOps::mult_add_transA_v(Vx, ric.H_bar, ric.d);
    }

    MSVec<double, NX> dx_curv;
    dx_curv.setZero();
    MSVec<double, NU> du_curv;

    for (int k = 0; k <= N; ++k) {
        const auto& ric = ws.stages[k];
        const auto& l = lin[k];
        const auto& active = active_traj[k];
        const auto& trial = trial_traj[k];
        const auto& prob = prob_stages[k];

        if (k < N) {
            du_curv.noalias() = ric.K * dx_curv + ric.d;
        } else {
            du_curv.setZero();
        }

        const bool is_terminal = (k == N);
        MSVec<double, LinStage::NC_GEN> cstep_gen;
        if constexpr (LinStage::NC_GEN > 0) {
            cstep_gen.noalias() = l.C * dx_curv;
            if (!is_terminal) {
                MatOps::mult_add(cstep_gen, l.D, du_curv);
            }
        }
        MSVec<double, NC> ds_curv;
        MSVec<double, NC> dlam_curv;
        MSVec<double, NC> dsoft_s_curv;

        for (int i = 0; i < NC; ++i) {
            double cstep_i = 0.0;
            if constexpr (detail::model_nc_box_v<ModelType> > 0) {
                const ConstraintRowMeta meta = detail::constraint_row_meta<ModelType>(i);
                if (meta.kind == ConstraintRowKind::BOX_STATE) {
                    cstep_i = detail::effective_box_coeff(meta, i, prob, row_scaled)
                        * dx_curv(meta.index);
                } else if (meta.kind == ConstraintRowKind::BOX_CONTROL) {
                    if (!is_terminal) {
                        cstep_i = detail::effective_box_coeff(meta, i, prob, row_scaled)
                            * du_curv(meta.index);
                    }
                } else {
                    if constexpr (LinStage::NC_GEN > 0) {
                        cstep_i = cstep_gen(meta.index);
                    }
                }
            } else {
                (void)row_scaled;
                if constexpr (LinStage::NC_GEN > 0) {
                    cstep_i = cstep_gen(i);
                }
            }

            const double delta_r = compute_ipopt_soc_curvature_residual_row<ModelType>(
                active, trial, prob, soc_alpha, config, i);
            const double dlam_i = ric.sigma(i) * (cstep_i + delta_r);
            dlam_curv(i) = dlam_i;

            if (detail::hard_constraint_row<ModelType>(i)) {
                ds_curv(i) = -delta_r - cstep_i;
                dsoft_s_curv(i) = 0.0;
            } else if (detail::active_l1_soft_constraint<ModelType>(prob, i, config)) {
                const double w = prob.l1_weight(i);
                double lam_i = active.lam(i);
                if (lam_i < config.min_barrier_slack) {
                    lam_i = config.min_barrier_slack;
                }
                double soft_s_i = active.soft_s(i);
                if (soft_s_i < config.min_barrier_slack) {
                    soft_s_i = config.min_barrier_slack;
                }
                const double soft_dual_i = detail::positive_l1_soft_dual_gap(
                    detail::l1_soft_dual_gap_from_values<ModelType>(prob, i, lam_i, soft_s_i), w,
                    config);
                const double soft_denom_i = detail::l1_soft_stationarity_denominator<ModelType>(
                    prob, i, soft_s_i, soft_dual_i);
                dsoft_s_curv(i) = (soft_s_i / soft_denom_i) * dlam_i;
                ds_curv(i) = -delta_r - cstep_i + dsoft_s_curv(i);
            } else {
                const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
                ds_curv(i) = -delta_r - cstep_i + dlam_i / w;
                dsoft_s_curv(i) = 0.0;
            }
        }

        MSVec<double, NX> dx_curv_next;
        if (k < N) {
            const MSVec<double, NX> defect_active = active_traj[k].f_resid - active_traj[k + 1].x;
            const MSVec<double, NX> defect_trial = trial_traj[k].f_resid - trial_traj[k + 1].x;
            const MSVec<double, NX> delta_defect = defect_trial - defect_active * one_minus_alpha;

            dx_curv_next.noalias() = l.A * dx_curv;
            MatOps::mult_add(dx_curv_next, l.B, du_curv);
            dx_curv_next += delta_defect;
        } else {
            dx_curv_next.setZero();
        }

        dir_out[k].dx = base_dir[k].dx + dx_curv;
        if (k < N) {
            dir_out[k].du = base_dir[k].du + du_curv;
        } else {
            dir_out[k].du.setZero();
        }
        dir_out[k].ds = base_dir[k].ds + ds_curv;
        dir_out[k].dlam = base_dir[k].dlam + dlam_curv;
        dir_out[k].dsoft_s = base_dir[k].dsoft_s + dsoft_s_curv;

        dx_curv = dx_curv_next;
    }

    return { true, ws.last_factor_result.degraded_step, 0 };
}

template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_solve(const IterArray& traj, const ProbArray& prob_stages,
    const LinArray& lin, DirArray& dir_out, int N, double mu, double reg, InertiaStrategy strategy,
    const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws,
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr)
{
    return cpu_serial_factor_and_solve<ModelType, MAX_N>(
        traj, prob_stages, lin, dir_out, N, mu, reg, strategy, config, ws, affine_dir);
}

} // namespace minisolver
