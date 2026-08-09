#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include "boresight/extrinsic_solver.hpp"
#include "boresight/metrics.hpp"

using boresight::ExtrinsicFrame;
using boresight::SE3;
using boresight::solveExtrinsic;

namespace {

constexpr int kImgW = 320;
constexpr int kImgH = 240;
constexpr double kFx = 400.0, kFy = 400.0, kCx = 160.0, kCy = 120.0;
constexpr double kIdtMax = 25.0;  // matches edges.py::canny_idt: linear decay to 0 over
                                  // idt_max pixels, so this also sets the basin radius.

Eigen::Matrix<double, 3, 4> makePRect() {
    Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
    P(0, 0) = kFx;
    P(1, 1) = kFy;
    P(0, 2) = kCx;
    P(1, 2) = kCy;
    P(2, 2) = 1.0;
    return P;
}

// A velo(X-fwd,Y-left,Z-up) -> cam(X-right,Y-down,Z-fwd)-style axis swap,
// like the real KITTI convention, plus a small mounting-offset translation.
SE3 makeGroundTruthPose() {
    Eigen::Matrix3d R;
    R << 0, -1, 0, 0, 0, -1, 1, 0, 0;
    const Eigen::Vector3d t(0.05, -0.02, -0.3);
    return SE3(R, t);
}

// A synthetic scene of points scattered in front of the camera, returned as
// their camera-frame (cam0) coordinates.
std::vector<Eigen::Vector3d> makeSceneCamPoints() {
    std::vector<Eigen::Vector3d> pts;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> depth_dist(4.0, 12.0);
    std::uniform_real_distribution<double> lateral_dist(-0.9, 0.9);
    for (int i = 0; i < 200; ++i) {
        const double z = depth_dist(rng);
        const double x = lateral_dist(rng) * z;
        const double y = lateral_dist(rng) * z * 0.6;
        pts.emplace_back(x, y, z);
    }
    return pts;
}

Eigen::Vector2d projectPinhole(const Eigen::Vector3d& p_cam) {
    return Eigen::Vector2d(kFx * p_cam.x() / p_cam.z() + kCx, kFy * p_cam.y() / p_cam.z() + kCy);
}

Eigen::MatrixXd buildIdt(const std::vector<Eigen::Vector2d>& true_pixels) {
    Eigen::MatrixXd idt(kImgH, kImgW);
    for (int v = 0; v < kImgH; ++v) {
        for (int u = 0; u < kImgW; ++u) {
            double min_d2 = std::numeric_limits<double>::max();
            for (const auto& px : true_pixels) {
                const double dx = static_cast<double>(u) - px.x();
                const double dy = static_cast<double>(v) - px.y();
                min_d2 = std::min(min_d2, dx * dx + dy * dy);
            }
            const double d = std::sqrt(min_d2);
            idt(v, u) = std::max(0.0, kIdtMax - d);
        }
    }
    return idt;
}

struct SyntheticScene {
    ExtrinsicFrame frame;
    SE3 T_gt;
};

SyntheticScene buildScene() {
    const SE3 T_gt = makeGroundTruthPose();
    const auto cam_points = makeSceneCamPoints();

    std::vector<Eigen::Vector2d> true_pixels;
    ExtrinsicFrame frame;
    const SE3 T_gt_inv = T_gt.inverse();
    for (const auto& p_cam : cam_points) {
        const Eigen::Vector2d px = projectPinhole(p_cam);
        if (px.x() < 0 || px.x() >= kImgW || px.y() < 0 || px.y() >= kImgH)
            continue;
        true_pixels.push_back(px);
        frame.lidar_edge_points.push_back(T_gt_inv * p_cam);  // velo-frame point
    }
    frame.idt = buildIdt(true_pixels);
    return SyntheticScene{frame, T_gt};
}

}  // namespace

TEST(ExtrinsicSolverTest, RecoversKnownPoseFromNearStart) {
    const SyntheticScene scene = buildScene();
    const Eigen::Matrix3d R_rect = Eigen::Matrix3d::Identity();
    const Eigen::Matrix<double, 3, 4> P_rect = makePRect();

    SE3::Vector6d small_delta;
    small_delta << 0.02, -0.015, 0.01, 0.02, -0.015, 0.01;  // ~1-2deg / ~2cm scale
    const SE3 T_init = scene.T_gt.perturb(small_delta);

    const auto result =
        solveExtrinsic({scene.frame}, R_rect, P_rect, T_init, kIdtMax, /*max_iterations=*/60);

    const double rot_err =
        boresight::so3GeodesicDeg(result.T_velo_to_cam0.rotation(), scene.T_gt.rotation());
    const double trans_err = boresight::translationErrorCm(result.T_velo_to_cam0.translation(),
                                                           scene.T_gt.translation());

    EXPECT_LT(rot_err, 0.5) << "rotation error too large: " << rot_err << " deg";
    EXPECT_LT(trans_err, 2.0) << "translation error too large: " << trans_err << " cm";
    EXPECT_LT(result.final_cost, result.initial_cost);
}

TEST(ExtrinsicSolverTest, DoesNotReliablyRecoverFromFarStart) {
    // This is the exact phenomenon the initialization-sensitivity ablation
    // measures on real data: LM with a targetless, highly non-convex
    // IDT-alignment cost has a limited convergence basin.
    const SyntheticScene scene = buildScene();
    const Eigen::Matrix3d R_rect = Eigen::Matrix3d::Identity();
    const Eigen::Matrix<double, 3, 4> P_rect = makePRect();

    SE3::Vector6d large_delta;
    large_delta << 0.6, -0.5, 0.4, 0.6, -0.5, 0.4;  // tens of degrees / tens of cm scale
    const SE3 T_init = scene.T_gt.perturb(large_delta);

    const auto result =
        solveExtrinsic({scene.frame}, R_rect, P_rect, T_init, kIdtMax, /*max_iterations=*/60);

    const double rot_err =
        boresight::so3GeodesicDeg(result.T_velo_to_cam0.rotation(), scene.T_gt.rotation());
    const double trans_err = boresight::translationErrorCm(result.T_velo_to_cam0.translation(),
                                                           scene.T_gt.translation());

    // At least one of rotation/translation error should remain large --
    // i.e. it should NOT have converged close to ground truth.
    EXPECT_TRUE(rot_err > 1.0 || trans_err > 5.0)
        << "unexpectedly converged from a far start: rot_err=" << rot_err
        << " trans_err=" << trans_err;
}

TEST(ExtrinsicSolverTest, EmptyFramesReturnsInitWithZeroCost) {
    const Eigen::Matrix3d R_rect = Eigen::Matrix3d::Identity();
    const Eigen::Matrix<double, 3, 4> P_rect = makePRect();
    const SE3 T_init = SE3::Identity();
    const auto result = solveExtrinsic({}, R_rect, P_rect, T_init, kIdtMax, 10);
    EXPECT_EQ(result.total_edge_points, 0);
    EXPECT_TRUE(result.T_velo_to_cam0.matrix().isApprox(T_init.matrix()));
}
