#pragma once

#include <Eigen/Core>
#include <vector>

#include "boresight/se3.hpp"

namespace boresight {

// Zhang's method (Zhang 2000, "A Flexible New Technique for Camera
// Calibration"), assuming zero pixel skew (skew is not part of this
// project's intrinsic parameter vector -- see intrinsics.py). Requires
// homographies from >= 3 independent planar views.
//
// Closed-form linear step: builds the absolute-conic constraint matrix from
// each homography and solves for the image of the absolute conic B via SVD,
// then extracts K by the standard Cholesky-like back-substitution.
Eigen::Matrix3d zhangInitK(const std::vector<Eigen::Matrix3d>& homographies);

// Recovers an initial (R, t) for one view from its homography and a known K,
// via K^{-1} H column extraction + SVD re-orthonormalization of R.
SE3 poseFromHomography(const Eigen::Matrix3d& K, const Eigen::Matrix3d& H);

// One calibration view: 2D image-plane corner detections (pixels) paired
// 1:1 with the shared planar board model points (in board coordinates, with
// implicit z=0) supplied separately to calibrateIntrinsics.
struct IntrinsicsView {
    std::vector<Eigen::Vector2d> image_points;
};

struct IntrinsicsResult {
    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    double k1 = 0.0;
    double k2 = 0.0;
    std::vector<SE3> view_poses;  // board -> camera, one per view
    double mean_reprojection_error_px = 0.0;
    double max_reprojection_error_px = 0.0;
    int iterations = 0;
    bool converged = false;
};

// Full pipeline: per-view DLT homography (caller-supplied) -> Zhang closed
// form K init -> per-view pose init -> joint Levenberg-Marquardt refinement
// of (fx, fy, cx, cy, k1, k2, {R_v, t_v}) over full reprojection error.
IntrinsicsResult calibrateIntrinsics(const std::vector<IntrinsicsView>& views,
                                      const std::vector<Eigen::Vector2d>& board_model_points,
                                      int max_iterations = 100);

}  // namespace boresight
