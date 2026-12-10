import tempfile

from common import (
    Dot,
    OptimalControlModel,
    compile_and_run,
    expect_value_error,
    reject,
    require,
)


def test_quad_boundary_projection_codegen_uses_unique_temps():
    model = OptimalControlModel("TwoProjModel")
    x0, x1 = model.state("x0", "x1")
    u0 = model.control("u0")
    model.subject_to(Dot(x0) == u0)
    model.subject_to(Dot(x1) == 0)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [x0, x1], center=[0, 0], rhs=1.0,
        type="outside", linearize_at_boundary=True)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [x0, x1], center=[1, 1], rhs=1.0,
        type="outside", linearize_at_boundary=True)
    model.minimize(x0**2 + x1**2 + u0**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        with open(f"{tmpdir}/twoprojmodel.h", "r", encoding="utf-8") as f:
            text = f.read()

    require(text, "T d2_0 =")
    require(text, "T rhs_0 =")
    require(text, "T scale_0 =")
    require(text, "T d2_1 =")
    require(text, "T rhs_1 =")
    require(text, "T scale_1 =")
    reject(text, "T d2 =")


def test_quad_boundary_projection_generates_soc_override():
    model = OptimalControlModel("SocProjectionModel")
    x0, x1 = model.state("x0", "x1")
    u0 = model.control("u0")
    model.subject_to(Dot(x0) == u0)
    model.subject_to(Dot(x1) == 0)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [x0, x1], center=[0, 0], rhs=1.0,
        type="outside", linearize_at_boundary=True)
    model.minimize(x0**2 + x1**2 + u0**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "soc_projection_check.cpp",
            "soc_projection_check",
            """
            #include "socprojectionmodel.h"
            #include <cmath>
            #include <cstdlib>

            int main() {
                using Model = minisolver::SocProjectionModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> active;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> trial;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                active.set_zero();
                trial.set_zero();
                prob.set_zero();

                active.x(0) = 2.0;
                active.x(1) = 0.0;
                trial.x(0) = 0.0;
                trial.x(1) = 2.0;

                Model::eval_stage_values(trial, prob);
                if (std::abs(trial.g_val(0) - (-2.0)) > 1e-8) return 1;

                Model::compute_soc_constraints(active, prob, trial);
                if (std::abs(trial.g_val(0) - 2.0) > 1e-8) return 2;
                return 0;
            }
            """,
        )


def test_quad_boundary_projection_splits_qp_and_true_residuals():
    model = OptimalControlModel("ConstraintPacketModel")
    x0, x1 = model.state("x0", "x1")
    u0 = model.control("u0")
    model.subject_to(Dot(x0) == u0)
    model.subject_to(Dot(x1) == 0)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [x0, x1], center=[0, 0], rhs=1.0,
        type="outside", linearize_at_boundary=True)
    model.minimize(x0**2 + x1**2 + u0**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "constraint_packet_check.cpp",
            "constraint_packet_check",
            """
            #include "constraintpacketmodel.h"
            #include <cmath>
            #include <cstdlib>

            int main() {
                using Model = minisolver::ConstraintPacketModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                iter.set_zero();
                prob.set_zero();
                iter.x(0) = 0.0;
                iter.x(1) = 2.0;

                Model::eval_stage_values(iter, prob);

                if (std::abs(iter.g_val(0) - (-2.0)) > 1e-8) return 1;
                if (std::abs(iter.g_true(0) - (-1.000000125)) > 1e-6) return 2;
                if (std::abs(iter.g_unscaled(0) - (-1.000000125)) > 1e-6) return 3;
                return 0;
            }
            """,
        )


def test_quad_norm2_generates_exact_constraint_hessian():
    model = OptimalControlModel("QuadNorm2Model")
    x = model.state("x")
    u0, u1, rho = model.control("u0", "u1", "rho")
    model.subject_to(Dot(x) == 0)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [u0, u1], rhs=rho, rhs_mode="norm2", type="inside")
    model.minimize(rho + 1.0e-8 * (u0**2 + u1**2 + rho**2))

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "quad_norm2_check.cpp",
            "quad_norm2_check",
            """
            #include "quadnorm2model.h"
            #include <cmath>

            int main() {
                using Model = minisolver::QuadNorm2Model;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.u(0) = 3.0;
                iter.u(1) = 4.0;
                iter.u(2) = 5.0;
                iter.lam(0) = 2.0;

                Model::eval_stage_values(iter, prob);
                Model::eval_stage_linearization<double, 1>(iter, prob, lin);
                if (std::abs(iter.g_val(0)) > 1e-8) return 1;
                if (std::abs(lin.D(0, 0) - 0.6) > 1e-8) return 2;
                if (std::abs(lin.D(0, 1) - 0.8) > 1e-8) return 3;
                if (std::abs(lin.D(0, 2) + 1.0) > 1e-8) return 4;

                const double base = 2.0e-8;
                if (std::abs((lin.R(0, 0) - base) - 2.0 * 0.128) > 1e-6) return 5;
                if (std::abs(lin.R(0, 1) - 2.0 * -0.096) > 1e-6) return 6;
                if (std::abs((lin.R(1, 1) - base) - 2.0 * 0.072) > 1e-6) return 7;
                return 0;
            }
            """,
        )


def test_quad_norm2_allows_symbolic_rhs_and_q_contract():
    model = OptimalControlModel("QuadNorm2SymbolicDomainModel")
    x = model.state("x")
    u = model.control("u")
    q_scale, rho = model.parameter("q_scale", "rho")
    model.subject_to(Dot(x) == 0)
    model.subject_to_quad([[q_scale]], [u], rhs=rho, rhs_mode="norm2", type="inside")
    model.minimize(u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "quad_norm2_symbolic_domain_check.cpp",
            "quad_norm2_symbolic_domain_check",
            """
            #include "quadnorm2symbolicdomainmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::QuadNorm2SymbolicDomainModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.u(0) = 3.0;
                prob.p(0) = 4.0;  // q_scale, user-guaranteed PSD at runtime.
                prob.p(1) = 6.0;  // rho, user-guaranteed non-negative at runtime.

                Model::eval_stage_values(iter, prob);
                Model::eval_stage_linearization<double, 0>(iter, prob, lin);
                if (std::abs(iter.g_val(0)) > 1e-8) return 1;
                if (std::abs(lin.D(0, 0) - 2.0) > 1e-8) return 2;
                return 0;
            }
            """,
        )


def test_stage_only_constraint_zeros_terminal_row():
    model = OptimalControlModel("StageOnlyConstraintModel")
    x = model.state("x")
    u = model.control("u")
    model.subject_to(Dot(x) == u)
    model.subject_to(u - 2.0 <= 0, include_terminal=False)
    model.subject_to_quad([[1]], [u], rhs=3.0, rhs_mode="norm2",
                          type="inside", include_terminal=False)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "stage_only_constraint_check.cpp",
            "stage_only_constraint_check",
            """
            #include "stageonlyconstraintmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::StageOnlyConstraintModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                iter.set_zero();
                prob.set_zero();
                iter.u(0) = 5.0;

                Model::eval_stage_values(iter, prob);
                if (std::abs(iter.g_val(0) - 3.0) > 1e-8) return 1;
                if (std::abs(iter.g_val(1) - 2.0) > 1e-6) return 2;

                Model::eval_terminal_values(iter, prob);
                if (std::abs(iter.g_val(0)) > 1e-12) return 3;
                if (std::abs(iter.g_val(1)) > 1e-12) return 4;
                if (std::abs(iter.g_true(0)) > 1e-12) return 5;
                if (std::abs(iter.g_true(1)) > 1e-12) return 6;
                return 0;
            }
            """,
        )


def test_soft_constraint_parameter_weight_packet_updates_problem_stage():
    model = OptimalControlModel("SoftWeightPacketModel")
    x = model.state("x")
    u = model.control("u")
    l1_w, l2_w, row2_w = model.parameter("l1_w", "l2_w", "row2_w")
    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)
    model.subject_to(
        [x <= 1.0, u <= 2.0],
        weight=[[l1_w, l2_w], row2_w],
        loss=[["L1", "L2"], "L2"],
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        with open(f"{tmpdir}/softweightpacketmodel.h", "r", encoding="utf-8") as f:
            text = f.read()

        require(text, "update_l1_soft_constraint_weights")
        require(text, "update_l2_soft_constraint_weights")
        compile_and_run(
            tmpdir,
            "soft_weight_packet_check.cpp",
            "soft_weight_packet_check",
            """
            #include "softweightpacketmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::SoftWeightPacketModel;
                static_assert(Model::NC == 2, "expected two physical constraint rows");
                static_assert(Model::constraint_has_l1[0], "row 0 should have L1");
                static_assert(Model::constraint_has_l2[0], "row 0 should have L2");
                static_assert(!Model::constraint_has_l1[1], "row 1 should not have L1");
                static_assert(Model::constraint_has_l2[1], "row 1 should have L2");
                static_assert(Model::any_l1_constraints, "model should have L1 rows");
                static_assert(Model::any_l2_constraints, "model should have L2 rows");

                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                prob.set_zero();
                prob.p(0) = 3.0;
                prob.p(1) = 4.0;
                prob.p(2) = 5.0;

                Model::update_soft_constraint_weights(prob);

                if (std::abs(prob.l1_weight(0) - 3.0) > 1e-12) return 1;
                if (std::abs(prob.l2_weight(0) - 4.0) > 1e-12) return 2;
                if (std::abs(prob.l1_weight(1)) > 1e-12) return 3;
                if (std::abs(prob.l2_weight(1) - 5.0) > 1e-12) return 4;
                return 0;
            }
            """,
        )


def test_generated_soc_refreshes_parameterized_soft_weights():
    model = OptimalControlModel("SocSoftWeightRefreshModel")
    x0, x1 = model.state("x0", "x1")
    u0 = model.control("u0")
    l1_w, l2_w = model.parameter("l1_w", "l2_w")
    model.subject_to(Dot(x0) == u0)
    model.subject_to(Dot(x1) == 0)
    model.subject_to_quad(
        [[1, 0], [0, 1]], [x0, x1], center=[0, 0], rhs=1.0,
        type="outside", linearize_at_boundary=True)
    model.subject_to(x0 <= 10.0, weight=[l1_w, l2_w], loss=["L1", "L2"])
    model.minimize(x0**2 + x1**2 + u0**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "soc_soft_weight_refresh_check.cpp",
            "soc_soft_weight_refresh_check",
            """
            #include "socsoftweightrefreshmodel.h"
            #include "minisolver/algorithms/model_evaluation.h"
            #include "minisolver/core/solver_options.h"
            #include <cmath>

            int main() {
                using Model = minisolver::SocSoftWeightRefreshModel;
                static_assert(Model::NC == 2, "expected SOC row plus one soft row");
                static_assert(!Model::constraint_has_l1[0], "SOC row is hard");
                static_assert(!Model::constraint_has_l2[0], "SOC row is hard");
                static_assert(Model::constraint_has_l1[1], "row 1 should have L1");
                static_assert(Model::constraint_has_l2[1], "row 1 should have L2");

                minisolver::SolverConfig config;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> active;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> trial;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                active.set_zero();
                trial.set_zero();
                prob.set_zero();

                active.x(0) = 2.0;
                active.x(1) = 0.0;
                trial.x(0) = 0.0;
                trial.x(1) = 2.0;
                prob.p(0) = 3.0;
                prob.p(1) = 4.0;
                prob.l1_weight.fill(99.0);
                prob.l2_weight.fill(99.0);

                minisolver::detail::evaluate_soc_constraints<Model>(
                    active, prob, trial, 1.0, config);

                if (std::abs(trial.g_val(0) - 2.0) > 1e-8) return 1;
                if (std::abs(prob.l1_weight(0)) > 1e-12) return 2;
                if (std::abs(prob.l2_weight(0)) > 1e-12) return 3;
                if (std::abs(prob.l1_weight(1) - 3.0) > 1e-12) return 4;
                if (std::abs(prob.l2_weight(1) - 4.0) > 1e-12) return 5;
                return 0;
            }
            """,
        )


def test_l1_only_soft_weight_update_does_not_clear_l2_packet():
    model = OptimalControlModel("L1OnlySoftWeightModel")
    x = model.state("x")
    u = model.control("u")
    w = model.parameter("w")
    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)
    model.subject_to([x <= 1.0, u <= 2.0], weight=[w, 5.0], loss=["L1", "L1"])

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        with open(f"{tmpdir}/l1onlysoftweightmodel.h", "r", encoding="utf-8") as f:
            text = f.read()

        require(text, "update_l1_soft_constraint_weights")
        require(text, "update_soft_constraint_weights")
        reject(text, "update_l2_soft_constraint_weights")
        reject(text, "ms_prob.l2_weight.setZero();")

        compile_and_run(
            tmpdir,
            "l1_only_soft_weight_check.cpp",
            "l1_only_soft_weight_check",
            """
            #include "l1onlysoftweightmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::L1OnlySoftWeightModel;
                static_assert(Model::any_l1_constraints, "model should have L1 rows");
                static_assert(!Model::any_l2_constraints, "model should not have L2 rows");

                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                prob.set_zero();
                prob.p(0) = 3.0;
                prob.l2_weight.fill(77.0);

                Model::update_soft_constraint_weights(prob);

                if (std::abs(prob.l1_weight(0) - 3.0) > 1e-12) return 1;
                if (std::abs(prob.l1_weight(1) - 5.0) > 1e-12) return 2;
                if (std::abs(prob.l2_weight(0) - 77.0) > 1e-12) return 3;
                if (std::abs(prob.l2_weight(1) - 77.0) > 1e-12) return 4;
                return 0;
            }
            """,
        )


def test_numeric_zero_soft_weight_keeps_soft_structure():
    model = OptimalControlModel("ZeroSoftWeightModel")
    x = model.state("x")
    u = model.control("u")
    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)
    model.subject_to([x <= 1.0, u <= 2.0], weight=[0.0, 0.0], loss=["L1", "L2"])

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "zero_soft_weight_check.cpp",
            "zero_soft_weight_check",
            """
            #include "zerosoftweightmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::ZeroSoftWeightModel;
                static_assert(Model::NC == 2, "expected two physical constraint rows");
                static_assert(Model::constraint_has_l1[0], "row 0 should keep L1 structure");
                static_assert(!Model::constraint_has_l2[0], "row 0 should not have L2");
                static_assert(!Model::constraint_has_l1[1], "row 1 should not have L1");
                static_assert(Model::constraint_has_l2[1], "row 1 should keep L2 structure");

                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                prob.set_zero();
                Model::update_soft_constraint_weights(prob);

                if (std::abs(prob.l1_weight(0)) > 1e-12) return 1;
                if (std::abs(prob.l2_weight(0)) > 1e-12) return 2;
                if (std::abs(prob.l1_weight(1)) > 1e-12) return 3;
                if (std::abs(prob.l2_weight(1)) > 1e-12) return 4;
                return 0;
            }
            """,
        )


def test_numeric_zero_mixed_soft_weight_keeps_same_row_structure():
    model = OptimalControlModel("ZeroMixedSoftWeightModel")
    x = model.state("x")
    u = model.control("u")
    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)
    model.subject_to(x <= 1.0, weight=[0.0, 0.0], loss=["L1", "L2"])

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "zero_mixed_soft_weight_check.cpp",
            "zero_mixed_soft_weight_check",
            """
            #include "zeromixedsoftweightmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::ZeroMixedSoftWeightModel;
                static_assert(Model::NC == 1, "expected one physical constraint row");
                static_assert(Model::constraint_has_l1[0], "row should keep L1 structure");
                static_assert(Model::constraint_has_l2[0], "row should keep L2 structure");

                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                prob.set_zero();
                Model::update_soft_constraint_weights(prob);

                if (std::abs(prob.l1_weight(0)) > 1e-12) return 1;
                if (std::abs(prob.l2_weight(0)) > 1e-12) return 2;
                return 0;
            }
            """,
        )


def test_quad_constraint_domain_guards():
    def negative_rhs():
        model = OptimalControlModel("BadRhsModel")
        x = model.state("x")
        model.subject_to_quad([[1]], [x], rhs=-1.0, type="outside")

    def non_psd_q():
        model = OptimalControlModel("BadQModel")
        x0, x1 = model.state("x0", "x1")
        model.subject_to_quad([[1, 0], [0, -1]], [x0, x1], rhs=1.0, type="outside")

    def invalid_rhs_mode():
        model = OptimalControlModel("BadModeModel")
        x = model.state("x")
        model.subject_to_quad([[1]], [x], rhs=1.0, rhs_mode="sqrt_norm2")

    def negative_norm2_rhs():
        model = OptimalControlModel("BadNorm2RhsModel")
        x = model.state("x")
        model.subject_to_quad([[1]], [x], rhs=-1.0, rhs_mode="norm2", type="inside")

    expect_value_error(negative_rhs, "rhs")
    expect_value_error(non_psd_q, "PSD")
    expect_value_error(invalid_rhs_mode, "rhs_mode")
    expect_value_error(negative_norm2_rhs, "norm2 rhs")


def test_generated_model_uses_automatic_constraint_row_scaling():
    model = OptimalControlModel("GeneratedScaleModel")
    x = model.state("x")
    u = model.control("u")
    model.subject_to(Dot(x) == 0)
    model.subject_to(x - 1.0 <= 0)
    model.subject_to(1000.0 * (x - 1.0) <= 0)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "generated_scale_check.cpp",
            "generated_scale_check",
            """
            #include "generatedscalemodel.h"
            #include "minisolver/solver/solver.h"
            #include <cmath>

            int main() {
                using Model = minisolver::GeneratedScaleModel;
                static_assert(Model::NC == 2, "expected two constraint rows");

                minisolver::SolverConfig config;
                config.print_level = minisolver::PrintLevel::NONE;
                config.max_iters = 0;
                config.integrator = minisolver::IntegratorType::EULER_EXPLICIT;
                config.constraint_scaling = minisolver::ConstraintScalingMethod::ROW_INF_NORM;

                minisolver::MiniSolver<Model, 1> solver(0, minisolver::Backend::CPU_SERIAL, config);
                solver.set_initial_state("x", 2.0);
                const minisolver::SolverStatus status = solver.solve();
                const minisolver::SolverInfo& info = solver.get_info();

                if (status != minisolver::SolverStatus::MAX_ITER) return 1;
                if (!info.constraint_scaling_active) return 2;
                if (std::abs(info.primal_inf - 2.0) > 1e-5) return 3;
                if (std::abs(info.unscaled_primal_inf - 2000.0) > 1e-2) return 4;
                return 0;
            }
            """,
        )


def test_box_bound_extraction_metadata_and_shrunk_jacobians():
    # 1. Pure box-bound model (including parameter-dependent bounds and non-unit constant scale)
    box_only = OptimalControlModel("BoxOnlyCodegenModel")
    x0, x1 = box_only.state("x0", "x1")
    u0 = box_only.control("u0")
    x_max, u_min = box_only.parameter("x_max", "u_min")
    box_only.subject_to(Dot(x0) == x1)
    box_only.subject_to(Dot(x1) == u0)
    box_only.subject_to(x0 <= x_max)
    box_only.subject_to(x1 >= -2.0)
    box_only.subject_to(2.5 * u0 <= 5.0)
    box_only.subject_to(u0 >= u_min)
    box_only.minimize(x0**2 + x1**2 + u0**2)

    # 2. Mixed model (box + coupled linear + nonlinear + parameter-multiplied + stage-only)
    mixed = OptimalControlModel("MixedBoxGeneralCodegenModel")
    mx0, mx1 = mixed.state("mx0", "mx1")
    mu0 = mixed.control("mu0")
    p_gain = mixed.parameter("p_gain")
    mixed.subject_to(Dot(mx0) == mx1)
    mixed.subject_to(Dot(mx1) == mu0)
    mixed.subject_to(mx0 <= 3.0)                              # row 0: BOX_STATE
    mixed.subject_to(mx0 + mx1 <= 4.0)                        # row 1: GENERAL (gen 0)
    mixed.subject_to(mu0 >= -1.5)                             # row 2: BOX_CONTROL
    mixed.subject_to(p_gain * mu0 <= 2.0)                     # row 3: GENERAL (gen 1, non-const deriv)
    mixed.subject_to(mx1 <= 2.0, include_terminal=False)      # row 4: GENERAL (gen 2, stage-only state)
    mixed.subject_to(mx0**2 + mx1**2 <= 9.0)                  # row 5: GENERAL (gen 3, nonlinear)
    mixed.subject_to(mu0 <= 1.2, include_terminal=False)      # row 6: BOX_CONTROL (stage-only control)
    mixed.minimize(mx0**2 + mx1**2 + mu0**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        box_only.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        mixed.generate(tmpdir, integrator_type="EULER_EXPLICIT")

        with open(f"{tmpdir}/boxonlycodegenmodel.h", "r", encoding="utf-8") as f:
            box_text = f.read()
        require(box_text, "static const int NC_BOX=4;")
        require(box_text, "static const int NC_GEN=0;")
        reject(box_text, "ms_lin.C")
        reject(box_text, "ms_lin.D")

        compile_and_run(
            tmpdir,
            "box_extraction_check.cpp",
            "box_extraction_check",
            """
            #include "boxonlycodegenmodel.h"
            #include "mixedboxgeneralcodegenmodel.h"
            #include "minisolver/core/model_traits.h"
            #include <cmath>

            int main() {
                using BoxModel = minisolver::BoxOnlyCodegenModel;
                static_assert(BoxModel::NC == 4);
                static_assert(BoxModel::NC_BOX == 4);
                static_assert(BoxModel::NC_GEN == 0);
                using BoxLin = minisolver::detail::ModelStageLinearization<double, BoxModel>;
                static_assert(BoxLin::NC_GEN == 0);
                static_assert(BoxLin::NC_BOX == 4);

                using MixedModel = minisolver::MixedBoxGeneralCodegenModel;
                static_assert(MixedModel::NC == 7);
                static_assert(MixedModel::NC_BOX == 3);
                static_assert(MixedModel::NC_GEN == 4);
                static_assert(MixedModel::constraint_row_meta[0].kind
                    == minisolver::ConstraintRowKind::BOX_STATE);
                static_assert(MixedModel::constraint_row_meta[1].kind
                    == minisolver::ConstraintRowKind::GENERAL);
                static_assert(MixedModel::constraint_row_meta[1].index == 0);
                static_assert(MixedModel::constraint_row_meta[2].kind
                    == minisolver::ConstraintRowKind::BOX_CONTROL);
                static_assert(MixedModel::constraint_row_meta[3].kind
                    == minisolver::ConstraintRowKind::GENERAL);
                static_assert(MixedModel::constraint_row_meta[3].index == 1);
                static_assert(MixedModel::constraint_row_meta[4].kind
                    == minisolver::ConstraintRowKind::GENERAL);
                static_assert(MixedModel::constraint_row_meta[4].index == 2);
                static_assert(MixedModel::constraint_row_meta[5].kind
                    == minisolver::ConstraintRowKind::GENERAL);
                static_assert(MixedModel::constraint_row_meta[5].index == 3);
                static_assert(MixedModel::constraint_row_meta[6].kind
                    == minisolver::ConstraintRowKind::BOX_CONTROL);
                static_assert(MixedModel::constraint_row_meta[6].index == 0);

                minisolver::StageIterate<double, MixedModel::NX, MixedModel::NU, MixedModel::NC> iter;
                minisolver::StageProblemData<double, MixedModel::NC, MixedModel::NP> prob;
                minisolver::detail::ModelStageLinearization<double, MixedModel> lin;
                iter.x(0) = 1.5;
                iter.x(1) = -0.5;
                iter.u(0) = 0.4;
                prob.p(0) = 3.0;
                MixedModel::eval_stage_linearization<double, 0>(iter, prob, lin);
                if (std::abs(lin.C(0, 0) - 1.0) > 1e-12) return 1;
                if (std::abs(lin.C(0, 1) - 1.0) > 1e-12) return 2;
                if (std::abs(lin.D(1, 0) - 3.0) > 1e-12) return 3;
                if (std::abs(lin.C(2, 1) - 1.0) > 1e-12) return 4;
                if (std::abs(lin.C(3, 0) - 3.0) > 1e-12) return 5;
                if (std::abs(lin.C(3, 1) + 1.0) > 1e-12) return 6;
                return 0;
            }
            """,
        )


if __name__ == "__main__":
    test_quad_boundary_projection_codegen_uses_unique_temps()
    test_quad_boundary_projection_generates_soc_override()
    test_quad_boundary_projection_splits_qp_and_true_residuals()
    test_quad_norm2_generates_exact_constraint_hessian()
    test_quad_norm2_allows_symbolic_rhs_and_q_contract()
    test_stage_only_constraint_zeros_terminal_row()
    test_soft_constraint_parameter_weight_packet_updates_problem_stage()
    test_generated_soc_refreshes_parameterized_soft_weights()
    test_l1_only_soft_weight_update_does_not_clear_l2_packet()
    test_numeric_zero_soft_weight_keeps_soft_structure()
    test_numeric_zero_mixed_soft_weight_keeps_same_row_structure()
    test_quad_constraint_domain_guards()
    test_generated_model_uses_automatic_constraint_row_scaling()
    test_box_bound_extraction_metadata_and_shrunk_jacobians()
