#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "boresight/homography.hpp"

using boresight::solveHomographyDLT;

namespace {

Eigen::Vector2d applyH(const Eigen::Matrix3d& H, const Eigen::Vector2d& p) {
    const Eigen::Vector3d q = H * Eigen::Vector3d(p.x(), p.y(), 1.0);
    return Eigen::Vector2d(q.x() / q.z(), q.y() / q.z());
}

}  // namespace

TEST(HomographyTest, RecoversKnownHomographyExactly) {
    Eigen::Matrix3d H_true;
    H_true << 1.3, 0.2, 50.0, -0.1, 1.1, 30.0, 0.0004, -0.0002, 1.0;

    std::vector<Eigen::Vector2d> src = {
        {0, 0},
        {100, 0},
        {100, 100},
        {0, 100},
        {50, 20},
        {20, 80},
        {70, 60},
        {10, 10},
    };
    std::vector<Eigen::Vector2d> dst;
    for (const auto& p : src) dst.push_back(applyH(H_true, p));

    const Eigen::Matrix3d H_est = solveHomographyDLT(src, dst);

    for (size_t i = 0; i < src.size(); ++i) {
        const Eigen::Vector2d expected = applyH(H_true, src[i]);
        const Eigen::Vector2d got = applyH(H_est, src[i]);
        EXPECT_NEAR(expected.x(), got.x(), 1e-6);
        EXPECT_NEAR(expected.y(), got.y(), 1e-6);
    }
}

TEST(HomographyTest, RobustToModerateNoise) {
    Eigen::Matrix3d H_true;
    H_true << 0.9, -0.05, 20.0, 0.03, 0.95, 15.0, 0.0001, 0.0002, 1.0;

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.3);

    std::vector<Eigen::Vector2d> src, dst;
    for (int y = 0; y <= 80; y += 20) {
        for (int x = 0; x <= 80; x += 20) {
            src.emplace_back(x, y);
            Eigen::Vector2d d = applyH(H_true, Eigen::Vector2d(x, y));
            d.x() += noise(rng);
            d.y() += noise(rng);
            dst.push_back(d);
        }
    }

    const Eigen::Matrix3d H_est = solveHomographyDLT(src, dst);

    double max_err = 0.0;
    for (size_t i = 0; i < src.size(); ++i) {
        const Eigen::Vector2d expected = applyH(H_true, src[i]);
        const Eigen::Vector2d got = applyH(H_est, src[i]);
        max_err = std::max(max_err, (expected - got).norm());
    }
    EXPECT_LT(max_err, 1.0);
}
