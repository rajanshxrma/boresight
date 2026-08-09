#pragma once

#include <Eigen/Core>

namespace boresight {

// Geodesic distance on SO(3) between two rotations, in degrees:
// theta = arccos(clip((trace(R_est^T R_gt) - 1) / 2, -1, 1)).
double so3GeodesicDeg(const Eigen::Matrix3d& R_est, const Eigen::Matrix3d& R_gt);

// Euclidean translation error in centimeters. Inputs are expected in
// meters (KITTI's calibration convention); this just does ||t_est - t_gt||
// and converts to cm.
double translationErrorCm(const Eigen::Vector3d& t_est_m, const Eigen::Vector3d& t_gt_m);

}  // namespace boresight
