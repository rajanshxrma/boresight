#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace boresight {

// A rigid-body transform in SE(3): p_out = R * p_in + t.
//
// Tangent-space convention (matches Sophus / Barfoot "State Estimation for
// Robotics"): xi = [rho(0:3); phi(3:6)], where phi is the so(3) rotation
// generator and rho is the *translation-generator* component (not the raw
// translation -- Exp(xi).translation() = V(phi) * rho, see .cpp).
class SE3 {
  public:
    using Vector6d = Eigen::Matrix<double, 6, 1>;
    using Matrix6d = Eigen::Matrix<double, 6, 6>;

    SE3();
    SE3(const Eigen::Matrix3d& rotation, const Eigen::Vector3d& translation);

    static SE3 Identity();

    // Exponential map: so(3)+translation-generator tangent vector -> SE3.
    static SE3 Exp(const Vector6d& xi);

    // Logarithm map: SE3 -> tangent vector (inverse of Exp).
    Vector6d Log() const;

    // Group composition: (*this) * other.
    SE3 operator*(const SE3& other) const;

    // Apply the transform to a 3D point.
    Eigen::Vector3d operator*(const Eigen::Vector3d& point) const;

    SE3 inverse() const;

    // 6x6 adjoint representation: Ad(T) maps tangent vectors expressed in the
    // frame this transform maps *from* into the frame it maps *to*, i.e.
    // Exp(Ad(T) * xi) = T * Exp(xi) * T^{-1}.
    Matrix6d adjoint() const;

    const Eigen::Matrix3d& rotation() const { return rotation_; }
    const Eigen::Vector3d& translation() const { return translation_; }
    void setRotation(const Eigen::Matrix3d& r) { rotation_ = r; }
    void setTranslation(const Eigen::Vector3d& t) { translation_ = t; }

    Eigen::Matrix4d matrix() const;

    // Left-perturb this transform by a small tangent-space delta:
    // returns Exp(delta) * (*this).
    SE3 perturb(const Vector6d& delta) const;

    static Eigen::Matrix3d hat(const Eigen::Vector3d& w);
    static Eigen::Vector3d vee(const Eigen::Matrix3d& w_hat);

  private:
    Eigen::Matrix3d rotation_;
    Eigen::Vector3d translation_;
};

}  // namespace boresight
