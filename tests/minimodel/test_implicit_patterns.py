import tempfile

from common import Dot, OptimalControlModel, reject, require


def generate_chain_model(integrator_type):
    model = OptimalControlModel("ImplicitPatternRegressionModel")

    x0, x1, x2 = model.state("x0", "x1", "x2")
    u = model.control("u")

    # Continuous lower chain:
    #   Jx has (1,0), (2,1), so explicit Euler A misses A(2,0).
    #   (I - dt*Jx)^-1 has transitive fill-in, so implicit Riccati pattern
    #   must conservatively keep A(2,0) and B(2,0).
    model.subject_to(Dot(x0) == u)
    model.subject_to(Dot(x1) == x0)
    model.subject_to(Dot(x2) == x1)
    model.minimize(x0**2 + x1**2 + x2**2 + u**2)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, use_fused_riccati=True, integrator_type=integrator_type)
        with open(f"{tmpdir}/implicitpatternregressionmodel.h", "r", encoding="utf-8") as f:
            return f.read()


def check_implicit_chain_pattern(integrator_type):
    text = generate_chain_model(integrator_type)

    require(text, f"generated_integrator = IntegratorType::{integrator_type}")

    # The selected implicit integrator has a solve/inverse in its discrete
    # Jacobian path, so the lower chain must keep transitive fill-in.
    require(text, "T A_2_0 = ms_lin.A(2,0);")
    require(text, "T B_2_0 = ms_lin.B(2,0);")

    # But the directed chain should not be widened into an undirected dense
    # component. That would be correct but slower and would hide whether the
    # integrator-specific pattern path is actually tighter.
    reject(text, "T A_0_2 = ms_lin.A(0,2);")
    reject(text, "T A_0_1 = ms_lin.A(0,1);")


def test_implicit_riccati_pattern_keeps_inverse_fill_in():
    for integrator_type in ("EULER_IMPLICIT", "GAUSS_LEGENDRE_2", "GAUSS_LEGENDRE_4"):
        check_implicit_chain_pattern(integrator_type)


if __name__ == "__main__":
    test_implicit_riccati_pattern_keeps_inverse_fill_in()
