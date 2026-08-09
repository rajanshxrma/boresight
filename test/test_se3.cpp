#include "boresight/se3.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

using boresight::SE3;

namespace {
constexpr double kTol = 1e-9;
}

TEST(SE3Test, IdentityIsIdentity) {
    const SE3 T = SE3::Identity();
    EXPECT_TRUE(T.rotation().isApprox(Eigen::Matrix3d::Identity(), kTol));
    EXPECT_TRUE(T.translation().isApprox(Eigen::Vector3d::Zero(), kTol));
}

TEST(SE3Test, ExpZeroIsIdentity) {
    const SE3 T = SE3::Exp(SE3::Vector6d::Zero());
    EXPECT_TRUE(T.rotation().isApprox(Eigen::Matrix3d::Identity(), kTol));
    EXPECT_TRUE(T.translation().isApprox(Eigen::Vector3d::Zero(), kTol));
}

TEST(SE3Test, ExpLogRoundTripGeneral) {
    SE3::Vector6d xi;
    xi << 0.3, -0.2, 0.5, 0.4, -0.6, 0.1;
    const SE3 T = SE3::Exp(xi);
    const SE3::Vector6d xi_back = T.Log();
    EXPECT_TRUE(xi_back.isApprox(xi, 1e-8));
}

TEST(SE3Test, ExpLogRoundTripSmallAngle) {
    // Inputs are already at the ~1e-6 scale, so isApprox's *relative*
    // tolerance would demand near machine-epsilon absolute precision here;
    // check absolute error against the Taylor-series branch instead.
    SE3::Vector6d xi;
    xi << 1e-6, -2e-6, 3e-7, 5e-7, -1e-6, 2e-7;
    const SE3 T = SE3::Exp(xi);
    const SE3::Vector6d xi_back = T.Log();
    EXPECT_LT((xi_back - xi).norm(), 1e-9);
}

TEST(SE3Test, ExpLogRoundTripPureRotation180Boundary) {
    // Rotation angle close to but not exactly pi (Log's arccos branch is most
    // sensitive here).
    SE3::Vector6d xi;
    xi << 0.1, 0.0, -0.1, 0.0, 0.0, 3.0;
    const SE3 T = SE3::Exp(xi);
    const SE3::Vector6d xi_back = T.Log();
    EXPECT_TRUE(xi_back.isApprox(xi, 1e-6));
}

TEST(SE3Test, RotationIsOrthonormalAndDeterminantOne) {
    SE3::Vector6d xi;
    xi << 1.0, 2.0, 3.0, 0.2, 0.9, -0.4;
    const SE3 T = SE3::Exp(xi);
    const Eigen::Matrix3d R = T.rotation();
    EXPECT_TRUE((R * R.transpose()).isApprox(Eigen::Matrix3d::Identity(), 1e-9));
    EXPECT_NEAR(R.determinant(), 1.0, 1e-9);
}

TEST(SE3Test, ComposeMatchesMatrixMultiplication) {
    SE3::Vector6d xi_a, xi_b;
    xi_a << 1.0, 0.0, 0.0, 0.1, 0.2, 0.3;
    xi_b << 0.0, 1.0, 0.0, -0.3, 0.1, 0.2;
    const SE3 A = SE3::Exp(xi_a);
    const SE3 B = SE3::Exp(xi_b);
    const SE3 AB = A * B;
    const Eigen::Matrix4d expected = A.matrix() * B.matrix();
    EXPECT_TRUE(AB.matrix().isApprox(expected, 1e-9));
}

TEST(SE3Test, InverseComposesToIdentity) {
    SE3::Vector6d xi;
    xi << 2.0, -1.0, 0.5, 0.4, -0.1, 0.7;
    const SE3 T = SE3::Exp(xi);
    const SE3 T_inv = T.inverse();
    const SE3 should_be_identity = T * T_inv;
    EXPECT_TRUE(should_be_identity.matrix().isApprox(Eigen::Matrix4d::Identity(), 1e-9));

    const SE3 should_be_identity2 = T_inv * T;
    EXPECT_TRUE(should_be_identity2.matrix().isApprox(Eigen::Matrix4d::Identity(), 1e-9));
}

TEST(SE3Test, PointTransformMatchesMatrixForm) {
    SE3::Vector6d xi;
    xi << 0.5, 0.2, -0.3, 0.3, 0.1, -0.2;
    const SE3 T = SE3::Exp(xi);
    const Eigen::Vector3d p(1.0, 2.0, 3.0);

    const Eigen::Vector3d transformed = T * p;
    const Eigen::Vector4d p_h(p.x(), p.y(), p.z(), 1.0);
    const Eigen::Vector4d expected_h = T.matrix() * p_h;
    EXPECT_TRUE(transformed.isApprox(expected_h.head<3>(), 1e-9));
}

TEST(SE3Test, AdjointConjugationIdentity) {
    // Ad(T) * xi should satisfy: Exp(Ad(T) xi) == T * Exp(xi) * T^{-1}.
    SE3::Vector6d xi_t;
    xi_t << 1.5, -0.5, 0.7, 0.3, -0.2, 0.6;
    const SE3 T = SE3::Exp(xi_t);

    SE3::Vector6d xi;
    xi << 0.1, 0.05, -0.02, 0.02, -0.01, 0.03;

    const SE3::Vector6d ad_xi = T.adjoint() * xi;
    const SE3 lhs = SE3::Exp(ad_xi);
    const SE3 rhs = T * SE3::Exp(xi) * T.inverse();
    EXPECT_TRUE(lhs.matrix().isApprox(rhs.matrix(), 1e-6));
}

TEST(SE3Test, PerturbAppliesLeftExpMap) {
    const SE3 T = SE3::Exp((SE3::Vector6d() << 1.0, 0.0, 0.0, 0.0, 0.0, 0.5).finished());
    SE3::Vector6d delta;
    delta << 0.01, -0.02, 0.03, 0.001, -0.002, 0.003;
    const SE3 perturbed = T.perturb(delta);
    const SE3 expected = SE3::Exp(delta) * T;
    EXPECT_TRUE(perturbed.matrix().isApprox(expected.matrix(), 1e-12));
}

TEST(SE3Test, HatVeeRoundTrip) {
    const Eigen::Vector3d w(0.3, -0.7, 1.1);
    const Eigen::Matrix3d W = boresight::SE3::hat(w);
    const Eigen::Vector3d w_back = boresight::SE3::vee(W);
    EXPECT_TRUE(w_back.isApprox(w, 1e-12));
    // hat(w) must be skew-symmetric.
    EXPECT_TRUE(W.isApprox(-W.transpose(), 1e-12));
}
