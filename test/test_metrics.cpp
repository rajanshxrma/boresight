#include "boresight/metrics.hpp"

#include <gtest/gtest.h>

#include <Eigen/Geometry>

using boresight::so3GeodesicDeg;
using boresight::translationErrorCm;

TEST(MetricsTest, IdenticalRotationsHaveZeroGeodesicError) {
    const Eigen::Matrix3d R = Eigen::AngleAxisd(0.7, Eigen::Vector3d(0.2, 0.9, 0.3).normalized())
                                   .toRotationMatrix();
    EXPECT_NEAR(so3GeodesicDeg(R, R), 0.0, 1e-9);
}

TEST(MetricsTest, KnownRotationOffsetMatchesExpectedDegrees) {
    const Eigen::Matrix3d R_gt = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d R_est =
        Eigen::AngleAxisd(30.0 * M_PI / 180.0, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    EXPECT_NEAR(so3GeodesicDeg(R_est, R_gt), 30.0, 1e-6);
}

TEST(MetricsTest, GeodesicErrorIsSymmetric) {
    const Eigen::Matrix3d R1 = Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitX()).toRotationMatrix();
    const Eigen::Matrix3d R2 = Eigen::AngleAxisd(0.9, Eigen::Vector3d::UnitY()).toRotationMatrix();
    EXPECT_NEAR(so3GeodesicDeg(R1, R2), so3GeodesicDeg(R2, R1), 1e-9);
}

TEST(MetricsTest, TranslationErrorZeroForIdenticalVectors) {
    const Eigen::Vector3d t(1.0, -2.0, 0.5);
    EXPECT_NEAR(translationErrorCm(t, t), 0.0, 1e-12);
}

TEST(MetricsTest, TranslationErrorConvertsMetersToCentimeters) {
    const Eigen::Vector3d t_est(0.10, 0.0, 0.0);
    const Eigen::Vector3d t_gt(0.0, 0.0, 0.0);
    EXPECT_NEAR(translationErrorCm(t_est, t_gt), 10.0, 1e-9);
}
