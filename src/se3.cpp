#include "boresight/se3.hpp"

#include <algorithm>
#include <cmath>

namespace boresight {

namespace {
constexpr double kSmallAngle = 1e-8;
}

SE3::SE3() : rotation_(Eigen::Matrix3d::Identity()), translation_(Eigen::Vector3d::Zero()) {}

SE3::SE3(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation)
    : rotation_(rotation), translation_(translation) {}

SE3 SE3::Identity() {
    return SE3();
}

Eigen::Matrix3d SE3::hat(const Eigen::Vector3d& w) {
    Eigen::Matrix3d m;
    m << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0;
    return m;
}

Eigen::Vector3d SE3::vee(const Eigen::Matrix3d& w_hat) {
    return Eigen::Vector3d(w_hat(2, 1), w_hat(0, 2), w_hat(1, 0));
}

namespace {

// Rodrigues' formula plus the SE(3) "V" matrix, with Taylor-series fallback
// near theta = 0 for numerical stability.
struct So3Exp {
    Eigen::Matrix3d R;
    Eigen::Matrix3d V;
};

So3Exp so3ExpAndV(const Eigen::Vector3d& phi) {
    const double theta2 = phi.squaredNorm();
    const double theta = std::sqrt(theta2);
    const Eigen::Matrix3d W = SE3::hat(phi);
    const Eigen::Matrix3d W2 = W * W;

    double A;  // sin(theta)/theta
    double B;  // (1 - cos(theta)) / theta^2
    double C;  // (theta - sin(theta)) / theta^3
    if (theta < kSmallAngle) {
        A = 1.0 - theta2 / 6.0;
        B = 0.5 - theta2 / 24.0;
        C = 1.0 / 6.0 - theta2 / 120.0;
    } else {
        A = std::sin(theta) / theta;
        B = (1.0 - std::cos(theta)) / theta2;
        C = (theta - std::sin(theta)) / (theta2 * theta);
    }

    So3Exp out;
    out.R = Eigen::Matrix3d::Identity() + A * W + B * W2;
    out.V = Eigen::Matrix3d::Identity() + B * W + C * W2;
    return out;
}

Eigen::Vector3d so3Log(const Eigen::Matrix3d& R) {
    const double cos_theta = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
    const double theta = std::acos(cos_theta);
    if (theta < kSmallAngle) {
        return 0.5 * SE3::vee(R - R.transpose());
    }
    const Eigen::Matrix3d skew = R - R.transpose();
    return (theta / (2.0 * std::sin(theta))) * SE3::vee(skew);
}

Eigen::Matrix3d so3VInverse(const Eigen::Vector3d& phi) {
    const double theta2 = phi.squaredNorm();
    const double theta = std::sqrt(theta2);
    const Eigen::Matrix3d W = SE3::hat(phi);
    const Eigen::Matrix3d W2 = W * W;

    double coeff;  // multiplier on W^2
    if (theta < kSmallAngle) {
        coeff = 1.0 / 12.0;
    } else {
        const double A = std::sin(theta) / theta;
        const double B = (1.0 - std::cos(theta)) / theta2;
        coeff = (1.0 / theta2) * (1.0 - A / (2.0 * B));
    }
    return Eigen::Matrix3d::Identity() - 0.5 * W + coeff * W2;
}

}  // namespace

SE3 SE3::Exp(const Vector6d& xi) {
    const Eigen::Vector3d rho = xi.head<3>();
    const Eigen::Vector3d phi = xi.tail<3>();
    const So3Exp e = so3ExpAndV(phi);
    return SE3(e.R, e.V * rho);
}

SE3::Vector6d SE3::Log() const {
    const Eigen::Vector3d phi = so3Log(rotation_);
    const Eigen::Matrix3d V_inv = so3VInverse(phi);
    Vector6d xi;
    xi.head<3>() = V_inv * translation_;
    xi.tail<3>() = phi;
    return xi;
}

SE3 SE3::operator*(const SE3& other) const {
    return SE3(rotation_ * other.rotation_, rotation_ * other.translation_ + translation_);
}

Eigen::Vector3d SE3::operator*(const Eigen::Vector3d& point) const {
    return rotation_ * point + translation_;
}

SE3 SE3::inverse() const {
    const Eigen::Matrix3d Rt = rotation_.transpose();
    return SE3(Rt, -(Rt * translation_));
}

SE3 SE3::perturb(const Vector6d& delta) const {
    return SE3::Exp(delta) * (*this);
}

SE3::Matrix6d SE3::adjoint() const {
    Matrix6d Ad = Matrix6d::Zero();
    Ad.block<3, 3>(0, 0) = rotation_;
    Ad.block<3, 3>(0, 3) = hat(translation_) * rotation_;
    Ad.block<3, 3>(3, 3) = rotation_;
    return Ad;
}

Eigen::Matrix4d SE3::matrix() const {
    Eigen::Matrix4d m = Eigen::Matrix4d::Identity();
    m.block<3, 3>(0, 0) = rotation_;
    m.block<3, 1>(0, 3) = translation_;
    return m;
}

}  // namespace boresight
