import tempfile

from common import Dot, OptimalControlModel, compile_and_run


def test_generated_terminal_stage_uses_x_only_projection():
    model = OptimalControlModel("TerminalProjectionModel")
    x = model.state("x")
    u = model.control("u")
    model.subject_to(Dot(x) == u)
    model.minimize((x + u) ** 2 + 3.0 * u**2)
    model.subject_to(x + 2.0 * u - 4.0 <= 0)
    model.subject_to(u - 1.0 <= 0)

    with tempfile.TemporaryDirectory() as tmpdir:
        model.generate(tmpdir, integrator_type="EULER_EXPLICIT")
        compile_and_run(
            tmpdir,
            "terminal_projection_check.cpp",
            "terminal_projection_check",
            """
            #include "terminalprojectionmodel.h"
            #include <cmath>
            #include <cstdlib>

            int main() {
                using Model = minisolver::TerminalProjectionModel;
                minisolver::StageIterate<double, Model::NX, Model::NU, Model::NC> iter;
                minisolver::StageProblemData<double, Model::NC, Model::NP> prob;
                minisolver::StageLinearization<double, Model::NX, Model::NU, Model::NC, Model::NC_GEN> lin;
                iter.set_zero();
                prob.set_zero();
                lin.set_zero();
                iter.x(0) = 3.0;
                iter.u(0) = 10.0;
                Model::eval_terminal_values(iter, prob);
                Model::eval_terminal_linearization<double, 1>(iter, prob, lin);
                if (std::abs(iter.cost - 9.0) > 1e-12) return 1;
                if (std::abs(lin.q(0) - 6.0) > 1e-12) return 2;
                if (std::abs(lin.r(0)) > 1e-12) return 3;
                if (std::abs(iter.g_val(0) - (-1.0)) > 1e-12) return 4;
                if (std::abs(lin.D(0,0)) > 1e-12) return 5;
                if (std::abs(iter.g_val(1) - (-1.0)) > 1e-12) return 6;
                return 0;
            }
            """,
        )


if __name__ == "__main__":
    test_generated_terminal_stage_uses_x_only_projection()
