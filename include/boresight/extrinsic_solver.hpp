#pragma once

#include <Eigen/Core>
#include <vector>

#include "boresight/se3.hpp"

namespace boresight {

// One sampled frame's contribution to the extrinsic cost: LiDAR edge points
// (in the Velodyne sensor frame) and that frame's inverse-distance-transform
// (IDT) image (rows = image height, cols = image width), scaled so it peaks
// at idt_max exactly on Canny edges (see edges.py::canny_idt).
struct ExtrinsicFrame {
    std::vector<Eigen::Vector3d> lidar_edge_points;
    Eigen::MatrixXd idt;
};

struct ExtrinsicSolveResult {
    SE3 T_velo_to_cam0;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    int iterations = 0;
    bool improved = false;
    std::vector<double> cost_history;
    long total_edge_points = 0;
};

// Levinson & Thrun (RSS 2013) style targetless extrinsic calibration: LM over
// the 6-DOF se(3) perturbation of T_velo_to_cam0, minimizing
// sum((idt_max - IDT_sample(project(p)))^2) over all frames' edge points.
//
// Projection composes the *fixed*, known rectification (R_rect, P_rect) on
// top of the *unknown* T_velo_to_cam0 being solved for:
//   X_cam0  = T_velo_to_cam0 * p_velo
//   X_rect0 = R_rect * X_cam0
//   [u v w]^T = P_rect * [X_rect0; 1],  pixel = (u/w, v/w)
// R_rect / P_rect are never perturbed -- only T_velo_to_cam0 is optimized.
//
// Points that project behind the camera or outside the IDT image bounds are
// charged the maximum residual (idt_max - 0) rather than dropped, so the
// residual vector has a fixed size across the finite-difference Jacobian
// evaluations used here (see README Limitations: finite-difference, not
// analytic, Jacobians).
ExtrinsicSolveResult solveExtrinsic(const std::vector<ExtrinsicFrame>& frames,
                                    const Eigen::Matrix3d& R_rect,
                                    const Eigen::Matrix<double, 3, 4>& P_rect,
                                    const SE3& T_init,
                                    double idt_max,
                                    int max_iterations = 50);

}  // namespace boresight
