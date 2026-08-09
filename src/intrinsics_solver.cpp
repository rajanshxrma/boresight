#include "boresight/intrinsics_solver.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "boresight/detail/lm_common.hpp"
#include "boresight/homography.hpp"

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

namespace {

// Global params: [fx, fy, cx, cy, k1, k2]. Per-view params: se3 tangent
// perturbation of the board->camera pose (6 each), applied via SE3::perturb
// (a manifold retraction) rather than raw addition.
struct BundleState {
    Eigen::Matrix<double, 6, 1> g;
    std::vector<SE3> poses;
};

Eigen::Vector2d project(const Eigen::Matrix<double, 6, 1>& g,
                        const SE3& T,
                        const Eigen::Vector2d& board_pt) {
    const double fx = g(0), fy = g(1), cx = g(2), cy = g(3), k1 = g(4), k2 = g(5);
    const Eigen::Vector3d X_board(board_pt.x(), board_pt.y(), 0.0);
    const Eigen::Vector3d X_cam = T * X_board;
    const double xn = X_cam.x() / X_cam.z();
    const double yn = X_cam.y() / X_cam.z();
    const double r2 = xn * xn + yn * yn;
    const double d = 1.0 + k1 * r2 + k2 * r2 * r2;
    const double xd = xn * d;
    const double yd = yn * d;
    return Eigen::Vector2d(fx * xd + cx, fy * yd + cy);
}

BundleState applyDelta(const BundleState& state, const Eigen::VectorXd& delta) {
    BundleState out;
    out.g = state.g + delta.head<6>();
    out.poses.resize(state.poses.size());
    for (size_t v = 0; v < state.poses.size(); ++v) {
        const auto local = delta.segment(6 + 6 * static_cast<int>(v), 6);
        out.poses[v] = state.poses[v].perturb(SE3::Vector6d(local));
    }
    return out;
}

Eigen::VectorXd residuals(const BundleState& state,
                          const std::vector<IntrinsicsView>& views,
                          const std::vector<Eigen::Vector2d>& board_model_points,
                          int residual_dim) {
    Eigen::VectorXd r(residual_dim);
    int idx = 0;
    for (size_t v = 0; v < views.size(); ++v) {
        const auto& pts = views[v].image_points;
        for (size_t k = 0; k < pts.size(); ++k) {
            const Eigen::Vector2d proj = project(state.g, state.poses[v], board_model_points[k]);
            r(idx++) = pts[k].x() - proj.x();
            r(idx++) = pts[k].y() - proj.y();
        }
    }
    return r;
}

}  // namespace

IntrinsicsResult calibrateIntrinsics(const std::vector<IntrinsicsView>& views,
                                     const std::vector<Eigen::Vector2d>& board_model_points,
                                     int max_iterations) {
    if (views.size() < 3) {
        throw std::invalid_argument("calibrateIntrinsics requires >= 3 views");
    }

    std::vector<Eigen::Matrix3d> homographies;
    homographies.reserve(views.size());
    for (const auto& view : views) {
        if (view.image_points.size() != board_model_points.size()) {
            throw std::invalid_argument(
                "each view's image_points must match board_model_points in count");
        }
        homographies.push_back(solveHomographyDLT(board_model_points, view.image_points));
    }

    const Eigen::Matrix3d K_init = zhangInitK(homographies);

    BundleState state;
    state.g << K_init(0, 0), K_init(1, 1), K_init(0, 2), K_init(1, 2), 0.0, 0.0;
    state.poses.reserve(views.size());
    for (const auto& H : homographies) state.poses.push_back(poseFromHomography(K_init, H));

    const int num_views = static_cast<int>(views.size());
    const int num_params = 6 + 6 * num_views;
    int residual_dim = 0;
    for (const auto& view : views) residual_dim += 2 * static_cast<int>(view.image_points.size());

    Eigen::VectorXd step_size(num_params);
    for (int k = 0; k < 6; ++k) step_size(k) = 1e-4 * std::max(1.0, std::abs(state.g(k)));
    for (int k = 6; k < num_params; ++k) step_size(k) = 1e-6;

    detail::LMOptions opts;
    opts.max_iterations = max_iterations;

    Eigen::VectorXd r = residuals(state, views, board_model_points, residual_dim);
    double cost = r.squaredNorm();
    const double initial_cost = cost;
    double lambda = opts.initial_lambda;

    int iterations_run = 0;
    bool converged = false;

    for (int iter = 0; iter < opts.max_iterations; ++iter) {
        iterations_run = iter + 1;

        auto residual_at_delta = [&](const Eigen::VectorXd& delta) {
            return residuals(applyDelta(state, delta), views, board_model_points, residual_dim);
        };
        const Eigen::MatrixXd J = detail::finiteDifferenceJacobian(
            residual_at_delta, num_params, residual_dim, step_size);
        const Eigen::MatrixXd JtJ = J.transpose() * J;
        const Eigen::VectorXd Jtr = J.transpose() * r;

        bool improved = false;
        for (int inner = 0; inner < opts.max_inner_iterations; ++inner) {
            Eigen::MatrixXd A = JtJ;
            for (int d = 0; d < num_params; ++d) A(d, d) += lambda * std::max(JtJ(d, d), 1e-12);
            const Eigen::VectorXd delta = A.ldlt().solve(-Jtr);

            const BundleState candidate = applyDelta(state, delta);
            const Eigen::VectorXd r_candidate =
                residuals(candidate, views, board_model_points, residual_dim);
            const double candidate_cost = r_candidate.squaredNorm();

            if (candidate_cost < cost) {
                const double rel_change = (cost - candidate_cost) / std::max(cost, 1e-30);
                state = candidate;
                r = r_candidate;
                cost = candidate_cost;
                lambda /= opts.lambda_down;
                improved = true;
                if (rel_change < opts.cost_rel_tol)
                    converged = true;
                break;
            }
            lambda *= opts.lambda_up;
        }
        if (!improved || converged)
            break;
    }

    IntrinsicsResult result;
    result.K = Eigen::Matrix3d::Identity();
    result.K(0, 0) = state.g(0);
    result.K(1, 1) = state.g(1);
    result.K(0, 2) = state.g(2);
    result.K(1, 2) = state.g(3);
    result.k1 = state.g(4);
    result.k2 = state.g(5);
    result.view_poses = state.poses;
    result.iterations = iterations_run;
    result.converged = converged;

    double sum_err = 0.0, max_err = 0.0;
    int count = 0;
    for (size_t v = 0; v < views.size(); ++v) {
        for (size_t k = 0; k < board_model_points.size(); ++k) {
            const Eigen::Vector2d proj = project(state.g, state.poses[v], board_model_points[k]);
            const double err = (views[v].image_points[k] - proj).norm();
            sum_err += err;
            max_err = std::max(max_err, err);
            ++count;
        }
    }
    result.mean_reprojection_error_px = count > 0 ? sum_err / count : 0.0;
    result.max_reprojection_error_px = max_err;

    (void)initial_cost;
    return result;
}

}  // namespace boresight
