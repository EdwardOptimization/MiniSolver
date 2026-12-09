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
    const AffStep* aff_step = nullptr, const IterStage* soc_iter = nullptr)
{
    MSVec<double, IterStage::NC> grad_mod;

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

        const double g_val_i = soc_iter ? soc_iter->g_val(i) : iter.g_val(i);

        if (detail::hard_constraint_row<ModelType>(i)) {
            double r_eq = g_val_i + s_i;
            const double term2 = r_y / s_i;
            grad_mod(i) = sigma_val * r_eq - term2 + lam_i;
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
            grad_mod(i) = lam_i + sigma_val * term_correction;
        } else {
            const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
            double r_prim_L2 = g_val_i + s_i - lam_i / w;
            const double term2 = sigma_val * (r_y / lam_i);
            grad_mod(i) = sigma_val * r_prim_L2 - term2 + lam_i;
        }
    }

#ifdef USE_CUSTOM_MATRIX
    ric.q_bar = lin.q;
    MatOps::mult_add_transA_v(ric.q_bar, lin.C, grad_mod);

    ric.r_bar = lin.r;
    MatOps::mult_add_transA_v(ric.r_bar, lin.D, grad_mod);
#else
    ric.q_bar.noalias() = lin.q + lin.C.transpose() * grad_mod;
    ric.r_bar.noalias() = lin.r + lin.D.transpose() * grad_mod;
#endif
}

template <typename ModelType, typename IterStage, typename ProbStage, typename LinStage,
    typename RicStage, typename AffStep = AffineSlackDual<double, IterStage::NC>>
void compute_barrier_derivatives(const IterStage& iter, const ProbStage& prob, const LinStage& lin,
    RicStage& ric, double mu, const SolverConfig& config, const AffStep* aff_step = nullptr,
    const IterStage* soc_iter = nullptr)
{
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
    }

#ifdef USE_CUSTOM_MATRIX
    ric.Q_bar = lin.Q;
    MatOps::weighted_mult_add_transA(ric.Q_bar, lin.C, ric.sigma, lin.C);

    ric.R_bar = lin.R;
    MatOps::weighted_mult_add_transA(ric.R_bar, lin.D, ric.sigma, lin.D);

    ric.H_bar = lin.H;
    MatOps::weighted_mult_add_transA(ric.H_bar, lin.D, ric.sigma, lin.C);
#else
    MSDiag<double, IterStage::NC> SigmaMat(ric.sigma);

    MSMat<double, IterStage::NC, IterStage::NX> tempC = SigmaMat * lin.C;
    MSMat<double, IterStage::NC, IterStage::NU> tempD = SigmaMat * lin.D;

    ric.Q_bar.noalias() = lin.Q + lin.C.transpose() * tempC;
    ric.R_bar.noalias() = lin.R + lin.D.transpose() * tempD;
    ric.H_bar.noalias() = lin.H + lin.D.transpose() * tempC;
#endif

    compute_barrier_rhs_from_sigma<ModelType>(iter, prob, lin, ric, mu, config, aff_step, soc_iter);
}

template <typename ModelType, typename IterStage, typename ProbStage, typename LinStage,
    typename DirStage, typename AffStep = DirStage>
void recover_dual_search_directions(const IterStage& iter, const ProbStage& prob,
    const LinStage& lin, DirStage& dir, double mu, const SolverConfig& config,
    const IterStage* soc_iter = nullptr, const AffStep* aff_step = nullptr)
{
    MSVec<double, IterStage::NC> constraint_step = lin.C * dir.dx + lin.D * dir.du;

    for (int i = 0; i < IterStage::NC; ++i) {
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

        const double g_val_i = soc_iter ? soc_iter->g_val(i) : iter.g_val(i);

        if (detail::hard_constraint_row<ModelType>(i)) {
            double r_prim = g_val_i + s_i;
            double term_rhs = -r_y + lam_i * (r_prim + constraint_step(i));

            dir.dlam(i) = (1.0 / s_i) * term_rhs;
            dir.ds(i) = -r_prim - constraint_step(i);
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

            double dlam = sigma_val * (constraint_step(i) + eff_r);
            dir.dlam(i) = dlam;

            dir.ds(i) = (-r_y - s_i * dlam) / lam_i;
            dir.dsoft_s(i) = -(r_z - soft_s_i * dlam) / soft_denom_i;
        } else {
            const double w = detail::effective_l2_soft_weight<ModelType>(prob, i, config);
            double r_prim_L2 = g_val_i + s_i - lam_i / w;
            double term_rhs = -r_y + lam_i * (r_prim_L2 + constraint_step(i));
            double factor = 1.0 / (s_i + lam_i / w);

            dir.dlam(i) = factor * term_rhs;
            dir.ds(i) = -r_prim_L2 - constraint_step(i) + dir.dlam(i) / w;
            dir.dsoft_s(i) = 0.0;
        }
    }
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
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr,
    const IterArray* soc_traj = nullptr)
{
    constexpr int NX = ModelType::NX;
    constexpr int NU = ModelType::NU;
    using IterStage = typename IterArray::value_type;
    using AffStep = AffineSlackDual<double, ModelType::NC>;

    ws.has_valid_factors = false;
    ws.last_factor_result = { false };

    LinearSolveResult result { true };

    for (int k = 0; k <= N; ++k) {
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        const IterStage* soc_iter = soc_traj ? &((*soc_traj)[k]) : nullptr;
        compute_barrier_derivatives<ModelType>(
            traj[k], prob_stages[k], lin[k], ws.stages[k], mu, config, aff_step, soc_iter);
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
                    MSVec<double, NX> defect = soc_traj
                        ? ((*soc_traj)[k].f_resid - (*soc_traj)[k + 1].x)
                        : (traj[k].f_resid - traj[k + 1].x);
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
                MSVec<double, NX> defect = soc_traj
                    ? ((*soc_traj)[k].f_resid - (*soc_traj)[k + 1].x)
                    : (traj[k].f_resid - traj[k + 1].x);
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

        MSVec<double, NX> defect = soc_traj ? ((*soc_traj)[k].f_resid - (*soc_traj)[k + 1].x)
                                            : (traj[k].f_resid - traj[k + 1].x);

        dir_out[k + 1].dx.noalias() = l.A * dir_out[k].dx;
        MatOps::mult_add(dir_out[k + 1].dx, l.B, dir_out[k].du);
        dir_out[k + 1].dx += defect;

        const IterStage* soc_iter = soc_traj ? &((*soc_traj)[k]) : nullptr;
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        recover_dual_search_directions<ModelType>(
            traj[k], prob_stages[k], l, dir_out[k], mu, config, soc_iter, aff_step);
    }

    dir_out[N].du.setZero();
    const IterStage* soc_iter_N = soc_traj ? &((*soc_traj)[N]) : nullptr;
    const AffStep* aff_step_N = affine_dir ? &((*affine_dir)[N]) : nullptr;
    recover_dual_search_directions<ModelType>(
        traj[N], prob_stages[N], lin[N], dir_out[N], mu, config, soc_iter_N, aff_step_N);

    ws.has_valid_factors = true;
    ws.last_factor_result = result;
    return result;
}

template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_solve_with_factors(const IterArray& traj, const ProbArray& prob_stages,
    const LinArray& lin, DirArray& dir_out, int N, double mu, const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws,
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr,
    const IterArray* soc_traj = nullptr)
{
    if (!ws.has_valid_factors) {
        return { false };
    }

    constexpr int NX = ModelType::NX;
    using IterStage = typename IterArray::value_type;
    using AffStep = AffineSlackDual<double, ModelType::NC>;

    for (int k = 0; k <= N; ++k) {
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        const IterStage* soc_iter = soc_traj ? &((*soc_traj)[k]) : nullptr;
        compute_barrier_rhs_from_sigma<ModelType>(
            traj[k], prob_stages[k], lin[k], ws.stages[k], mu, config, aff_step, soc_iter);
    }

    MSVec<double, NX> Vx = ws.stages[N].q_bar;

    for (int k = N - 1; k >= 0; --k) {
        const auto& l = lin[k];
        auto& ric = ws.stages[k];
        auto& qfactor = ws.quu_factors[k];
        const auto& Vxx_next = ws.stages[k + 1].Vxx;

        if (config.enable_defect_correction) {
            MSVec<double, NX> defect = soc_traj ? ((*soc_traj)[k].f_resid - (*soc_traj)[k + 1].x)
                                                : (traj[k].f_resid - traj[k + 1].x);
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

        MSVec<double, NX> defect = soc_traj ? ((*soc_traj)[k].f_resid - (*soc_traj)[k + 1].x)
                                            : (traj[k].f_resid - traj[k + 1].x);

        dir_out[k + 1].dx.noalias() = l.A * dir_out[k].dx;
        MatOps::mult_add(dir_out[k + 1].dx, l.B, dir_out[k].du);
        dir_out[k + 1].dx += defect;

        const IterStage* soc_iter = soc_traj ? &((*soc_traj)[k]) : nullptr;
        const AffStep* aff_step = affine_dir ? &((*affine_dir)[k]) : nullptr;
        recover_dual_search_directions<ModelType>(
            traj[k], prob_stages[k], l, dir_out[k], mu, config, soc_iter, aff_step);
    }

    dir_out[N].du.setZero();
    const IterStage* soc_iter_N = soc_traj ? &((*soc_traj)[N]) : nullptr;
    const AffStep* aff_step_N = affine_dir ? &((*affine_dir)[N]) : nullptr;
    recover_dual_search_directions<ModelType>(
        traj[N], prob_stages[N], lin[N], dir_out[N], mu, config, soc_iter_N, aff_step_N);

    return { true, ws.last_factor_result.degraded_step, 0 };
}

template <typename ModelType, int MAX_N, typename IterArray, typename ProbArray, typename LinArray,
    typename DirArray>
LinearSolveResult cpu_serial_solve(const IterArray& traj, const ProbArray& prob_stages,
    const LinArray& lin, DirArray& dir_out, int N, double mu, double reg, InertiaStrategy strategy,
    const SolverConfig& config,
    RiccatiWorkspace<ModelType::NX, ModelType::NU, ModelType::NC, MAX_N>& ws,
    const std::array<AffineSlackDual<double, ModelType::NC>, MAX_N + 1>* affine_dir = nullptr,
    const IterArray* soc_traj = nullptr)
{
    return cpu_serial_factor_and_solve<ModelType, MAX_N>(
        traj, prob_stages, lin, dir_out, N, mu, reg, strategy, config, ws, affine_dir, soc_traj);
}

} // namespace minisolver
