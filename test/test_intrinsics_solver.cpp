#include <gtest/gtest.h>

#include "boresight/homography.hpp"
#include "boresight/intrinsics_solver.hpp"

using boresight::poseFromHomography;
using boresight::SE3;
using boresight::solveHomographyDLT;
using boresight::zhangInitK;

namespace {

// A synthetic 9x6-corner planar board, 25mm spacing, matching the real
// OpenCV sample checkerboard used later in the pipeline.
std::vector<Eigen::Vector2d> makeBoardModelPoints() {
    std::vector<Eigen::Vector2d> pts;
    constexpr double kSquare = 25.0;
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 9; ++col) {
            pts.emplace_back(col * kSquare, row * kSquare);
        }
    }
    return pts;
}

Eigen::Vector2d projectPinhole(const Eigen::Matrix3d& K,
                               const SE3& T_board_to_cam,
                               const Eigen::Vector2d& board_pt) {
    const Eigen::Vector3d X_board(board_pt.x(), board_pt.y(), 0.0);
    const Eigen::Vector3d X_cam = T_board_to_cam * X_board;
    const Eigen::Vector3d uv = K * X_cam;
    return Eigen::Vector2d(uv.x() / uv.z(), uv.y() / uv.z());
}

Eigen::Vector2d projectWithDistortion(const Eigen::Matrix3d& K,
                                      double k1,
                                      double k2,
                                      const SE3& T_board_to_cam,
                                      const Eigen::Vector2d& board_pt) {
    const Eigen::Vector3d X_board(board_pt.x(), board_pt.y(), 0.0);
    const Eigen::Vector3d X_cam = T_board_to_cam * X_board;
    const double xn = X_cam.x() / X_cam.z();
    const double yn = X_cam.y() / X_cam.z();
    const double r2 = xn * xn + yn * yn;
    const double d = 1.0 + k1 * r2 + k2 * r2 * r2;
    return Eigen::Vector2d(K(0, 0) * xn * d + K(0, 2), K(1, 1) * yn * d + K(1, 2));
}

}  // namespace

TEST(IntrinsicsSolverTest, ZhangInitRecoversKnownKFromSyntheticViews) {
    Eigen::Matrix3d K_true = Eigen::Matrix3d::Identity();
    K_true(0, 0) = 800.0;  // fx
    K_true(1, 1) = 810.0;  // fy
    K_true(0, 2) = 320.0;  // cx
    K_true(1, 2) = 240.0;  // cy

    const std::vector<Eigen::Vector2d> board = makeBoardModelPoints();

    // Several views of the board at different tilts/distances/positions.
    std::vector<SE3::Vector6d> view_xis(6);
    view_xis[0] << 0, 0, 600, 0.1, 0.0, 0.0;
    view_xis[1] << 20, -10, 650, 0.3, 0.2, 0.05;
    view_xis[2] << -30, 15, 700, -0.2, 0.4, -0.1;
    view_xis[3] << 10, 30, 550, 0.5, -0.3, 0.15;
    view_xis[4] << -15, -20, 620, -0.4, -0.2, 0.2;
    view_xis[5] << 5, 5, 680, 0.25, 0.35, -0.2;

    std::vector<Eigen::Matrix3d> homographies;
    std::vector<SE3> true_poses;
    for (const auto& xi : view_xis) {
        const SE3 T = SE3::Exp(xi);
        true_poses.push_back(T);

        std::vector<Eigen::Vector2d> image_pts;
        for (const auto& bp : board) image_pts.push_back(projectPinhole(K_true, T, bp));

        homographies.push_back(solveHomographyDLT(board, image_pts));
    }

    const Eigen::Matrix3d K_est = zhangInitK(homographies);

    EXPECT_NEAR(K_est(0, 0), K_true(0, 0), 5.0);
    EXPECT_NEAR(K_est(1, 1), K_true(1, 1), 5.0);
    EXPECT_NEAR(K_est(0, 2), K_true(0, 2), 5.0);
    EXPECT_NEAR(K_est(1, 2), K_true(1, 2), 5.0);

    for (size_t i = 0; i < homographies.size(); ++i) {
        const SE3 T_est = poseFromHomography(K_est, homographies[i]);
        // Rotation should match closely; translation only along the shared
        // board-normal-ish direction can pick up a small bias from the K
        // estimation error, so check reprojection instead of raw pose error.
        for (const auto& bp : board) {
            const Eigen::Vector2d expected = projectPinhole(K_true, true_poses[i], bp);
            const Eigen::Vector2d got = projectPinhole(K_est, T_est, bp);
            EXPECT_NEAR(expected.x(), got.x(), 2.0);
            EXPECT_NEAR(expected.y(), got.y(), 2.0);
        }
    }
}

TEST(IntrinsicsSolverTest, LMBundleRefinementRecoversKAndDistortion) {
    Eigen::Matrix3d K_true = Eigen::Matrix3d::Identity();
    K_true(0, 0) = 700.0;
    K_true(1, 1) = 705.0;
    K_true(0, 2) = 315.0;
    K_true(1, 2) = 245.0;
    const double k1_true = -0.05;
    const double k2_true = 0.02;

    const std::vector<Eigen::Vector2d> board = makeBoardModelPoints();

    std::vector<SE3::Vector6d> view_xis(8);
    view_xis[0] << 0, 0, 600, 0.1, 0.0, 0.0;
    view_xis[1] << 20, -10, 650, 0.3, 0.2, 0.05;
    view_xis[2] << -30, 15, 700, -0.2, 0.4, -0.1;
    view_xis[3] << 10, 30, 550, 0.5, -0.3, 0.15;
    view_xis[4] << -15, -20, 620, -0.4, -0.2, 0.2;
    view_xis[5] << 5, 5, 680, 0.25, 0.35, -0.2;
    view_xis[6] << -5, -30, 630, -0.1, 0.5, 0.1;
    view_xis[7] << 25, 20, 590, 0.35, -0.15, -0.25;

    std::vector<boresight::IntrinsicsView> views;
    for (const auto& xi : view_xis) {
        const SE3 T = SE3::Exp(xi);
        boresight::IntrinsicsView view;
        for (const auto& bp : board) {
            view.image_points.push_back(projectWithDistortion(K_true, k1_true, k2_true, T, bp));
        }
        views.push_back(view);
    }

    const auto result = boresight::calibrateIntrinsics(views, board, 100);

    EXPECT_NEAR(result.K(0, 0), K_true(0, 0), 0.5);
    EXPECT_NEAR(result.K(1, 1), K_true(1, 1), 0.5);
    EXPECT_NEAR(result.K(0, 2), K_true(0, 2), 0.5);
    EXPECT_NEAR(result.K(1, 2), K_true(1, 2), 0.5);
    EXPECT_NEAR(result.k1, k1_true, 0.01);
    EXPECT_NEAR(result.k2, k2_true, 0.01);
    EXPECT_LT(result.mean_reprojection_error_px, 0.05);
    EXPECT_LT(result.max_reprojection_error_px, 0.2);
}
