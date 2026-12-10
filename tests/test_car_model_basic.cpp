#include "../examples/01_car_tutorial/generated/car_model.h"
#include <cmath>
#include <gtest/gtest.h>

using namespace minisolver;

// This test verifies that the generated C++ code for CarModel
// produces values consistent with expected kinematics.
// This indirectly validates MiniModel.py's code generation.

TEST(CarModelBasicTest, CarModelDynamics)
{
    // x = [x, y, theta, v]
    // u = [acc, steer]
    // x_dot = [v cos(theta), v sin(theta), v/L tan(steer), acc]

    MSVec<double, 4> x;
    x.setZero();
    x(0) = 0.0;
    x(1) = 0.0;
    x(2) = 0.0;
    x(3) = 10.0;

    MSVec<double, 2> u;
    u.setZero();
    u(0) = 2.0;
    u(1) = 0.1; // steer approx 0.1 rad

    MSVec<double, 13> p;
    p.setZero();
    p(6) = 2.5; // L

    // Test Continuous Dynamics
    MSVec<double, 4> xdot = CarModel::dynamics_continuous(x, u, p);

    EXPECT_DOUBLE_EQ(xdot(0), 10.0 * 1.0); // v cos(0)
    EXPECT_DOUBLE_EQ(xdot(1), 0.0); // v sin(0)
    EXPECT_DOUBLE_EQ(xdot(3), 2.0); // acc

    double expected_theta_dot = (10.0 / 2.5) * std::tan(0.1);
    EXPECT_NEAR(xdot(2), expected_theta_dot, 1e-9);
}

TEST(CarModelBasicTest, CarModelIntegratorEuler)
{
    MSVec<double, 4> x;
    x.setZero();
    x(0) = 0.0;
    x(1) = 0.0;
    x(2) = 0.0;
    x(3) = 10.0;

    MSVec<double, 2> u;
    u.setZero();
    u(0) = 0.0;
    u(1) = 0.0; // Straight line

    MSVec<double, 13> p;
    p.setZero();
    p(6) = 2.5;

    double dt = 0.1;
    MSVec<double, 4> x_next = CarModel::integrate(x, u, p, dt, IntegratorType::EULER_EXPLICIT);

    // x += v * dt = 10 * 0.1 = 1.0
    EXPECT_DOUBLE_EQ(x_next(0), 1.0);
    EXPECT_DOUBLE_EQ(x_next(1), 0.0);
}

TEST(CarModelBasicTest, CostDerivatives)
{
    // Check if gradients are non-zero where expected
    StageIterate<double, CarModel::NX, CarModel::NU, CarModel::NC> iter;
    StageProblemData<double, CarModel::NC, CarModel::NP> prob;
    StageLinearization<double, CarModel::NX, CarModel::NU, CarModel::NC, CarModel::NC_GEN> lin;

    iter.x(0) = 5.0; // x
    prob.p(1) = 10.0; // x_ref
    prob.p(8) = 1.0; // w_pos

    // Cost = w_pos * (x - x_ref)^2 = 1.0 * (5 - 10)^2 = 25.0
    // Grad x = 2 * w_pos * (x - x_ref) = 2 * 1 * (-5) = -10

    CarModel::eval_stage_values<double>(iter, prob);
    CarModel::eval_stage_linearization<double, 1>(iter, prob, lin);

    EXPECT_DOUBLE_EQ(iter.cost, 25.0);
    EXPECT_DOUBLE_EQ(lin.q(0), -10.0);
    EXPECT_DOUBLE_EQ(lin.q(1), 0.0); // y error is 0 (0-0)
}
