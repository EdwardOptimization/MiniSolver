import tempfile

from common import compile_and_run, expect_value_error, generate_header_text, require
from minisolver.MiniModel import Dot, Next, OptimalControlModel


def test_dot_subject_to_generates_continuous_dynamics():
    model = OptimalControlModel("DotDslModel")
    x = model.state("x")
    u = model.control("u")

    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "dot_dsl_check.cpp",
            "dot_dsl_check",
            """
            #include "dotdslmodel.h"
            #include <cmath>

            int main() {
                using Model = minisolver::DotDslModel;
                minisolver::MSVec<double, Model::NX> x;
                minisolver::MSVec<double, Model::NU> u;
                minisolver::MSVec<double, Model::NP> p;
                x(0) = 2.0;
                u(0) = 3.0;

                const auto xdot = Model::dynamics_continuous(x, u, p);
                if (std::abs(xdot(0) - 3.0) > 1e-12) return 1;

                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.x(0) = 2.0;
                iter.u(0) = 3.0;
                iter.f_resid = Model::integrate(
                    iter.x, iter.u, prob.p, 0.25, minisolver::IntegratorType::EULER_EXPLICIT);
                Model::eval_dynamics_linearization(
                    iter, prob, minisolver::IntegratorType::EULER_EXPLICIT, 0.25, lin);
                if (std::abs(iter.f_resid(0) - 2.75) > 1e-12) return 2;
                if (std::abs(lin.A(0, 0) - 1.0) > 1e-12) return 3;
                if (std::abs(lin.B(0, 0) - 0.25) > 1e-12) return 4;
                return 0;
            }
            """,
        )


def test_generated_explicit_runge_kutta_matches_independent_oracle():
    def rhs(state, control):
        return (state[1] + control, state[0] - 2.0 * control)

    def add_scaled(state, direction, scale):
        return tuple(state[i] + scale * direction[i] for i in range(2))

    def step(state, control, dt, integrator):
        k1 = rhs(state, control)
        if integrator == "RUNGE_KUTTA_2":
            k2 = rhs(add_scaled(state, k1, 0.5 * dt), control)
            return add_scaled(state, k2, dt)

        k2 = rhs(add_scaled(state, k1, 0.5 * dt), control)
        k3 = rhs(add_scaled(state, k2, 0.5 * dt), control)
        k4 = rhs(add_scaled(state, k3, dt), control)
        return tuple(
            state[i] + dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) / 6.0
            for i in range(2)
        )

    state = (1.0, 2.0)
    control = 0.3
    dt = 0.1
    eps = 1e-6

    for integrator, model_name in (
        ("RUNGE_KUTTA_2", "CoupledRk2Model"),
        ("RUNGE_KUTTA_4", "CoupledRk4Model"),
    ):
        expected = step(state, control, dt, integrator)
        state_jacobian = []
        for column in range(2):
            plus = list(state)
            minus = list(state)
            plus[column] += eps
            minus[column] -= eps
            f_plus = step(tuple(plus), control, dt, integrator)
            f_minus = step(tuple(minus), control, dt, integrator)
            state_jacobian.append(
                tuple((f_plus[row] - f_minus[row]) / (2.0 * eps) for row in range(2)))
        f_plus = step(state, control + eps, dt, integrator)
        f_minus = step(state, control - eps, dt, integrator)
        control_jacobian = tuple((f_plus[row] - f_minus[row]) / (2.0 * eps) for row in range(2))

        model = OptimalControlModel(model_name)
        x, y = model.state("x", "y")
        u = model.control("u")
        model.subject_to(Dot(x) == y + u)
        model.subject_to(Dot(y) == x - 2.0 * u)
        model.minimize(x**2 + y**2 + u**2)

        header_name = model_name.lower() + ".h"
        with tempfile.TemporaryDirectory() as tmpdir:
            model.generate(tmpdir, integrator_type=integrator)
            compile_and_run(
                tmpdir,
                f"{model_name.lower()}_check.cpp",
                f"{model_name.lower()}_check",
                f"""
                #include "{header_name}"
                #include <cmath>

                int main() {{
                    using Model = minisolver::{model_name};
                    minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                    minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                    minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                    iter.set_zero();
                    prob.set_zero();
                    lin.set_zero();
                    iter.x(0) = {state[0]};
                    iter.x(1) = {state[1]};
                    iter.u(0) = {control};
                    iter.f_resid = Model::integrate(
                        iter.x, iter.u, prob.p, {dt}, minisolver::IntegratorType::{integrator});
                    Model::eval_dynamics_linearization(
                        iter, prob, minisolver::IntegratorType::{integrator}, {dt}, lin);

                    if (std::abs(iter.f_resid(0) - ({expected[0]:.17g})) > 1e-12) return 1;
                    if (std::abs(iter.f_resid(1) - ({expected[1]:.17g})) > 1e-12) return 2;
                    if (std::abs(lin.A(0, 0) - ({state_jacobian[0][0]:.17g})) > 1e-8) return 3;
                    if (std::abs(lin.A(1, 0) - ({state_jacobian[0][1]:.17g})) > 1e-8) return 4;
                    if (std::abs(lin.A(0, 1) - ({state_jacobian[1][0]:.17g})) > 1e-8) return 5;
                    if (std::abs(lin.A(1, 1) - ({state_jacobian[1][1]:.17g})) > 1e-8) return 6;
                    if (std::abs(lin.B(0, 0) - ({control_jacobian[0]:.17g})) > 1e-8) return 7;
                    if (std::abs(lin.B(1, 0) - ({control_jacobian[1]:.17g})) > 1e-8) return 8;
                    return 0;
                }}
                """,
            )


def test_next_subject_to_generates_discrete_dynamics_map():
    model = OptimalControlModel("NextDslModel")
    x = model.state("x")
    u = model.control("u")
    h = model.parameter("h")

    model.subject_to(Next(x) == x + h * u)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir)
        compile_and_run(
            tmpdir,
            "next_dsl_check.cpp",
            "next_dsl_check",
            """
            #include "nextdslmodel.h"
            #include "minisolver/integrator/implicit_integrator.h"
            #include <cmath>

            int main() {
                using Model = minisolver::NextDslModel;
                static_assert(!minisolver::detail::has_dynamics_continuous_v<Model, double>,
                    "Next-generated models must not expose continuous dynamics");
                static_assert(!minisolver::detail::has_jacobian_continuous_v<Model, double>,
                    "Next-generated models must not expose continuous Jacobians");

                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.x(0) = 2.0;
                iter.u(0) = 3.0;
                prob.p(0) = 0.25;

                iter.f_resid = Model::integrate(
                    iter.x, iter.u, prob.p, 99.0, minisolver::IntegratorType::DISCRETE);
                Model::eval_dynamics_linearization(
                    iter, prob, minisolver::IntegratorType::DISCRETE, 99.0, lin);
                if (std::abs(iter.f_resid(0) - 2.75) > 1e-12) return 1;
                if (std::abs(lin.A(0, 0) - 1.0) > 1e-12) return 2;
                if (std::abs(lin.B(0, 0) - 0.25) > 1e-12) return 3;
                return 0;
            }
            """,
        )


def test_next_model_rejects_non_discrete_runtime_integrators():
    model = OptimalControlModel("NextRuntimeMismatchModel")
    x = model.state("x")
    u = model.control("u")

    model.subject_to(Next(x) == x + u)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir)
        compile_and_run(
            tmpdir,
            "next_runtime_mismatch_check.cpp",
            "next_runtime_mismatch_check",
            """
            #include "nextruntimemismatchmodel.h"
            #include "minisolver/integrator/implicit_integrator.h"
            #include <stdexcept>

            int main() {
                using Model = minisolver::NextRuntimeMismatchModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.x(0) = 2.0;
                iter.u(0) = 3.0;

                try {
                    Model::eval_dynamics_linearization(
                        iter, prob, minisolver::IntegratorType::EULER_EXPLICIT, 0.1, lin);
                    return 1;
                } catch (const std::invalid_argument&) {
                }

                minisolver::MSVec<double, Model::NX> x_in;
                minisolver::MSVec<double, Model::NU> u_in;
                minisolver::MSVec<double, Model::NP> p_in;
                x_in(0) = 2.0;
                u_in(0) = 3.0;
                try {
                    (void)Model::integrate(
                        x_in, u_in, p_in, 0.1, minisolver::IntegratorType::RUNGE_KUTTA_4);
                    return 2;
                } catch (const std::invalid_argument&) {
                }

                try {
                    minisolver::detail::dispatch_dynamics_linearization<Model>(
                        iter, prob, minisolver::IntegratorType::GAUSS_LEGENDRE_4, 0.1, lin);
                    return 3;
                } catch (const std::invalid_argument&) {
                }
                return 0;
            }
            """,
        )


def test_dot_model_rejects_discrete_runtime_integrator():
    model = OptimalControlModel("DotRuntimeMismatchModel")
    x = model.state("x")
    u = model.control("u")

    model.subject_to(Dot(x) == u)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "dot_runtime_mismatch_check.cpp",
            "dot_runtime_mismatch_check",
            """
            #include "dotruntimemismatchmodel.h"
            #include <stdexcept>

            int main() {
                using Model = minisolver::DotRuntimeMismatchModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                try {
                    Model::eval_dynamics_linearization(
                        iter, prob, minisolver::IntegratorType::DISCRETE, 0.1, lin);
                } catch (const std::invalid_argument&) {
                    return 0;
                }
                return 1;
            }
            """,
        )


def test_generated_implicit_direct_calls_fail_loud_but_dispatch_succeeds():
    model = OptimalControlModel("ImplicitDirectGuardModel")
    x = model.state("x")
    u = model.control("u")

    model.subject_to(Dot(x) == -2.0 * x + u)
    model.minimize(x**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="GAUSS_LEGENDRE_4")
        compile_and_run(
            tmpdir,
            "implicit_direct_guard_check.cpp",
            "implicit_direct_guard_check",
            """
            #include "implicitdirectguardmodel.h"
            #include "minisolver/integrator/implicit_integrator.h"
            #include <cmath>
            #include <stdexcept>

            int main() {
                using Model = minisolver::ImplicitDirectGuardModel;

                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.x(0) = 1.0;
                iter.u(0) = 0.0;

                try {
                    Model::eval_dynamics_linearization(
                        iter, prob, minisolver::IntegratorType::GAUSS_LEGENDRE_4, 0.1, lin);
                    return 1;
                } catch (const std::invalid_argument&) {
                }

                minisolver::MSVec<double, Model::NX> x_in;
                minisolver::MSVec<double, Model::NU> u_in;
                minisolver::MSVec<double, Model::NP> p_in;
                x_in(0) = 1.0;
                u_in(0) = 0.0;

                try {
                    (void)Model::integrate(
                        x_in, u_in, p_in, 0.1, minisolver::IntegratorType::GAUSS_LEGENDRE_4);
                    return 2;
                } catch (const std::invalid_argument&) {
                }

                minisolver::detail::dispatch_compute_dynamics<Model>(
                    iter, prob, minisolver::IntegratorType::GAUSS_LEGENDRE_4, 0.1, lin);
                if (!std::isfinite(iter.f_resid(0))) return 3;
                if (!std::isfinite(lin.A(0, 0))) return 4;
                if (!std::isfinite(lin.B(0, 0))) return 5;

                const auto z = minisolver::detail::dispatch_integrate<Model>(
                    x_in, u_in, p_in, 0.1, minisolver::IntegratorType::GAUSS_LEGENDRE_4);
                if (!std::isfinite(z(0))) return 6;

                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> explicit_iter;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC> explicit_lin;
                explicit_iter.set_zero();
                explicit_lin.set_zero();
                explicit_iter.x(0) = 1.0;
                explicit_iter.u(0) = 0.0;
                explicit_iter.f_resid = Model::integrate(
                    explicit_iter.x, explicit_iter.u, prob.p, 0.1,
                    minisolver::IntegratorType::RUNGE_KUTTA_4);
                Model::eval_dynamics_linearization(
                    explicit_iter, prob, minisolver::IntegratorType::RUNGE_KUTTA_4, 0.1,
                    explicit_lin);
                if (!std::isfinite(explicit_iter.f_resid(0))) return 7;

                return 0;
            }
            """,
        )


def test_dynamics_dsl_rejects_mixed_dot_and_next_modes():
    def mixed_modes():
        model = OptimalControlModel("MixedDynamicsModel")
        x, y = model.state("x", "y")
        u = model.control("u")
        model.subject_to(Dot(x) == u)
        model.subject_to(Next(y) == y + u)

    expect_value_error(mixed_modes, "Cannot mix")


def test_plain_equalities_are_not_supported_as_constraints():
    def plain_equality():
        model = OptimalControlModel("PlainEqualityModel")
        x, y = model.state("x", "y")
        model.subject_to(x == y)

    expect_value_error(plain_equality, "Use Dot/Next")


def test_generate_rejects_integrator_mode_mismatch():
    def dot_with_discrete_integrator():
        model = OptimalControlModel("DotDiscreteMismatchModel")
        x = model.state("x")
        u = model.control("u")
        model.subject_to(Dot(x) == u)
        model.generate(integrator_type="DISCRETE")

    def next_with_continuous_integrator():
        model = OptimalControlModel("NextContinuousMismatchModel")
        x = model.state("x")
        u = model.control("u")
        model.subject_to(Next(x) == x + u)
        model.generate(integrator_type="RUNGE_KUTTA_4")

    expect_value_error(dot_with_discrete_integrator, "DISCRETE")
    expect_value_error(next_with_continuous_integrator, "Next")


def test_set_dynamics_api_is_removed():
    model = OptimalControlModel("NoSetDynamicsModel")
    assert not hasattr(model, "set_dynamics")


def test_model_fingerprint_changes_between_dot_and_next_modes():
    def make_dot_model():
        model = OptimalControlModel("DynamicsFingerprintModel")
        x = model.state("x")
        u = model.control("u")
        model.subject_to(Dot(x) == u)
        model.minimize(x**2 + u**2)
        return model

    def make_next_model():
        model = OptimalControlModel("DynamicsFingerprintModel")
        x = model.state("x")
        u = model.control("u")
        model.subject_to(Next(x) == x + u)
        model.minimize(x**2 + u**2)
        return model

    text_dot = generate_header_text(
        make_dot_model(), "dynamicsfingerprintmodel.h", integrator_type="EULER_EXPLICIT")
    text_next = generate_header_text(
        make_next_model(), "dynamicsfingerprintmodel.h")

    require(text_dot, "dynamics_continuous")
    require(text_next, "discrete dynamics")
    require(text_next, "generated_integrator = IntegratorType::DISCRETE")
    for forbidden_api in ("dynamics_continuous", "jacobian_continuous"):
        if forbidden_api in text_next:
            raise AssertionError(
                f"Next-generated model should not expose {forbidden_api}")
    for forbidden in (
        "EULER_EXPLICIT",
        "EULER_IMPLICIT",
        "RUNGE_KUTTA_2",
        "GAUSS_LEGENDRE_2",
        "RUNGE_KUTTA_4",
        "GAUSS_LEGENDRE_4",
    ):
        if forbidden in text_next:
            raise AssertionError(f"Next-generated model should not contain {forbidden}")
    assert text_dot != text_next


if __name__ == "__main__":
    test_dot_subject_to_generates_continuous_dynamics()
    test_generated_explicit_runge_kutta_matches_independent_oracle()
    test_next_subject_to_generates_discrete_dynamics_map()
    test_next_model_rejects_non_discrete_runtime_integrators()
    test_dot_model_rejects_discrete_runtime_integrator()
    test_generated_implicit_direct_calls_fail_loud_but_dispatch_succeeds()
    test_dynamics_dsl_rejects_mixed_dot_and_next_modes()
    test_plain_equalities_are_not_supported_as_constraints()
    test_generate_rejects_integrator_mode_mismatch()
    test_set_dynamics_api_is_removed()
    test_model_fingerprint_changes_between_dot_and_next_modes()
