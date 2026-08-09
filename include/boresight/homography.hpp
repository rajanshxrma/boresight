#pragma once

#include <Eigen/Core>
#include <vector>

namespace boresight {

// Solves for the 3x3 homography H (up to scale) such that dst_i ~ H * src_i
// in homogeneous coordinates, via the normalized Direct Linear Transform:
// Hartley normalization of both point sets, an SVD solve of the stacked
// 2n x 9 constraint system, then de-normalization. Requires >= 4 point pairs.
Eigen::Matrix3d solveHomographyDLT(const std::vector<Eigen::Vector2d>& src_points,
                                    const std::vector<Eigen::Vector2d>& dst_points);

}  // namespace boresight
