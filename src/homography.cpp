#include "boresight/homography.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <cassert>
#include <cmath>
#include <stdexcept>

namespace boresight {

namespace {

// Hartley normalization: translate points so their centroid is the origin
// and scale so the mean distance to the origin is sqrt(2). Returns the 3x3
// similarity transform T such that normalized_i = T * homogeneous(points_i).
Eigen::Matrix3d normalizationTransform(const std::vector<Eigen::Vector2d>& points) {
    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    for (const auto& p : points) centroid += p;
    centroid /= static_cast<double>(points.size());

    double mean_dist = 0.0;
    for (const auto& p : points) mean_dist += (p - centroid).norm();
    mean_dist /= static_cast<double>(points.size());

    const double scale = (mean_dist > 1e-12) ? std::sqrt(2.0) / mean_dist : 1.0;

    Eigen::Matrix3d T = Eigen::Matrix3d::Identity();
    T(0, 0) = scale;
    T(1, 1) = scale;
    T(0, 2) = -scale * centroid.x();
    T(1, 2) = -scale * centroid.y();
    return T;
}

}  // namespace

Eigen::Matrix3d solveHomographyDLT(const std::vector<Eigen::Vector2d>& src_points,
                                   const std::vector<Eigen::Vector2d>& dst_points) {
    if (src_points.size() != dst_points.size() || src_points.size() < 4) {
        throw std::invalid_argument(
            "solveHomographyDLT requires matching point sets with >= 4 correspondences");
    }
    const auto n = static_cast<Eigen::Index>(src_points.size());

    const Eigen::Matrix3d T_src = normalizationTransform(src_points);
    const Eigen::Matrix3d T_dst = normalizationTransform(dst_points);

    Eigen::MatrixXd A(2 * n, 9);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Vector3d p = T_src * Eigen::Vector3d(src_points[static_cast<size_t>(i)].x(),
                                                          src_points[static_cast<size_t>(i)].y(),
                                                          1.0);
        const Eigen::Vector3d q = T_dst * Eigen::Vector3d(dst_points[static_cast<size_t>(i)].x(),
                                                          dst_points[static_cast<size_t>(i)].y(),
                                                          1.0);
        const double x = p.x(), y = p.y();
        const double u = q.x(), v = q.y(), w = q.z();

        A.row(2 * i) << 0, 0, 0, -w * x, -w * y, -w * w, v * x, v * y, v * w;
        A.row(2 * i + 1) << w * x, w * y, w * w, 0, 0, 0, -u * x, -u * y, -u * w;
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(A, Eigen::ComputeFullV);
    const Eigen::VectorXd h = svd.matrixV().col(8);

    Eigen::Matrix3d H_norm;
    H_norm << h(0), h(1), h(2), h(3), h(4), h(5), h(6), h(7), h(8);

    Eigen::Matrix3d H = T_dst.inverse() * H_norm * T_src;
    if (std::abs(H(2, 2)) > 1e-12) {
        H /= H(2, 2);
    }
    return H;
}

}  // namespace boresight
