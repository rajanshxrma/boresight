#include "boresight/intrinsics_solver.hpp"

#include <Eigen/LU>
#include <Eigen/SVD>
#include <cmath>
#include <stdexcept>

namespace boresight {

namespace {

// v_ij per Zhang 2000 eq. (7): the row of the linear system such that
// h_i^T B h_j = v_ij^T b, with b = [B11, B12, B22, B13, B23, B33].
Eigen::Matrix<double, 1, 6> vRow(const Eigen::Matrix3d& H, int i, int j) {
    Eigen::Matrix<double, 1, 6> v;
    v(0) = H(0, i) * H(0, j);
    v(1) = H(0, i) * H(1, j) + H(1, i) * H(0, j);
    v(2) = H(1, i) * H(1, j);
    v(3) = H(2, i) * H(0, j) + H(0, i) * H(2, j);
    v(4) = H(2, i) * H(1, j) + H(1, i) * H(2, j);
    v(5) = H(2, i) * H(2, j);
    return v;
}

}  // namespace

Eigen::Matrix3d zhangInitK(const std::vector<Eigen::Matrix3d>& homographies) {
    if (homographies.size() < 3) {
        throw std::invalid_argument("zhangInitK requires homographies from >= 3 views");
    }
    const auto n = static_cast<Eigen::Index>(homographies.size());

    Eigen::MatrixXd V(2 * n, 6);
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::Matrix3d& H = homographies[static_cast<size_t>(i)];
        V.row(2 * i) = vRow(H, 0, 1);
        V.row(2 * i + 1) = vRow(H, 0, 0) - vRow(H, 1, 1);
    }

    Eigen::JacobiSVD<Eigen::MatrixXd> svd(V, Eigen::ComputeFullV);
    const Eigen::VectorXd b = svd.matrixV().col(5);

    const double B11 = b(0), B12 = b(1), B22 = b(2), B13 = b(3), B23 = b(4), B33 = b(5);

    const double denom = B11 * B22 - B12 * B12;
    const double v0 = (B12 * B13 - B11 * B23) / denom;
    const double lambda = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11;

    // B = K^{-T} K^{-1} is positive-definite for a valid solution; flip sign
    // of (b, lambda) together if the SVD picked the sign convention where it
    // isn't, since B and -B satisfy the same homogeneous constraints.
    double sign = 1.0;
    if (lambda / B11 < 0.0 || lambda * B11 / denom < 0.0) {
        sign = -1.0;
    }
    const double B11s = sign * B11, B12s = sign * B12, B13s = sign * B13;
    const double lambdas = sign * lambda;
    const double denoms = B11s * (sign * B22) - B12s * B12s;

    const double alpha = std::sqrt(lambdas / B11s);
    const double beta = std::sqrt(lambdas * B11s / denoms);
    const double gamma = -B12s * alpha * alpha * beta / lambdas;
    const double u0 = gamma * v0 / beta - B13s * alpha * alpha / lambdas;

    Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    K(0, 0) = alpha;
    K(0, 1) = 0.0;  // zero skew: not part of this project's parameter vector.
    K(0, 2) = u0;
    K(1, 1) = beta;
    K(1, 2) = v0;
    return K;
}

SE3 poseFromHomography(const Eigen::Matrix3d& K, const Eigen::Matrix3d& H) {
    const Eigen::Matrix3d K_inv = K.inverse();
    const Eigen::Vector3d h1 = H.col(0);
    const Eigen::Vector3d h2 = H.col(1);
    const Eigen::Vector3d h3 = H.col(2);

    const Eigen::Vector3d Kh1 = K_inv * h1;
    const Eigen::Vector3d Kh2 = K_inv * h2;
    const double lambda = 2.0 / (Kh1.norm() + Kh2.norm());

    const Eigen::Vector3d r1 = lambda * Kh1;
    const Eigen::Vector3d r2 = lambda * Kh2;
    const Eigen::Vector3d r3 = r1.cross(r2);
    const Eigen::Vector3d t = lambda * (K_inv * h3);

    Eigen::Matrix3d R;
    R.col(0) = r1;
    R.col(1) = r2;
    R.col(2) = r3;

    // Re-orthonormalize: the raw columns above are only approximately
    // orthonormal, so project onto the nearest rotation matrix via SVD.
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d R_ortho = svd.matrixU() * svd.matrixV().transpose();
    if (R_ortho.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R_ortho = U * svd.matrixV().transpose();
    }

    return SE3(R_ortho, t);
}

}  // namespace boresight
