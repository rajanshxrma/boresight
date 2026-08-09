#include "boresight/metrics.hpp"

#include <algorithm>
#include <cmath>

namespace boresight {

double so3GeodesicDeg(const Eigen::Matrix3d& R_est, const Eigen::Matrix3d& R_gt) {
    const double trace = (R_est.transpose() * R_gt).trace();
    const double cos_theta = std::clamp((trace - 1.0) * 0.5, -1.0, 1.0);
    const double theta_rad = std::acos(cos_theta);
    return theta_rad * 180.0 / M_PI;
}

double translationErrorCm(const Eigen::Vector3d& t_est_m, const Eigen::Vector3d& t_gt_m) {
    return (t_est_m - t_gt_m).norm() * 100.0;
}

}  // namespace boresight
