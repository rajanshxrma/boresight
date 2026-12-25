#include "boresight/extrinsic_solver.hpp"

#include <Eigen/Cholesky>
#include <algorithm>
#include <cmath>

#include "boresight/detail/lm_common.hpp"

namespace boresight {

namespace {

struct Sample {
    bool valid = false;
    double value = 0.0;
};

Sample bilinearSample(const Eigen::MatrixXd& grid, double u, double v) {
    const auto rows = grid.rows();
    const auto cols = grid.cols();
    if (u < 0.0 || v < 0.0 || u > static_cast<double>(cols - 1) ||
        v > static_cast<double>(rows - 1)) {
        return Sample{};
    }
    const auto u0 = static_cast<Eigen::Index>(std::floor(u));
    const auto v0 = static_cast<Eigen::Index>(std::floor(v));
    const Eigen::Index u1 = std::min(u0 + 1, cols - 1);
    const Eigen::Index v1 = std::min(v0 + 1, rows - 1);
    const double du = u - static_cast<double>(u0);
    const double dv = v - static_cast<double>(v0);

    const double top = grid(v0, u0) * (1.0 - du) + grid(v0, u1) * du;
    const double bottom = grid(v1, u0) * (1.0 - du) + grid(v1, u1) * du;
    return Sample{true, top * (1.0 - dv) + bottom * dv};
}

// Fixed-size residual vector (one entry per edge point across all frames):
// idt_max - sample if the point projects into view, idt_max (max penalty)
// otherwise. Keeping the size fixed regardless of visibility keeps the
// finite-difference Jacobian well-defined across perturbations.
Eigen::VectorXd residualsForPose(const SE3& T,
                                 const std::vector<ExtrinsicFrame>& frames,
                                 const Eigen::Matrix3d& R_rect,
                                 const Eigen::Matrix<double, 3, 4>& P_rect,
                                 double idt_max,
                                 long total_points) {
    Eigen::VectorXd r(total_points);
    long idx = 0;
    for (const auto& frame : frames) {
        for (const auto& p_velo : frame.lidar_edge_points) {
            const Eigen::Vector3d X_cam0 = T * p_velo;
            const Eigen::Vector3d X_rect0 = R_rect * X_cam0;
            const Eigen::Vector4d X_h(X_rect0.x(), X_rect0.y(), X_rect0.z(), 1.0);
            const Eigen::Vector3d uvw = P_rect * X_h;

            double residual = idt_max;
            if (uvw.z() > 1e-6) {
                const double u = uvw.x() / uvw.z();
                const double v = uvw.y() / uvw.z();
                const Sample s = bilinearSample(frame.idt, u, v);
                if (s.valid)
                    residual = idt_max - s.value;
            }
            r(idx++) = residual;
        }
    }
    return r;
}

}  // namespace

ExtrinsicSolveResult solveExtrinsic(const std::vector<ExtrinsicFrame>& frames,
                                    const Eigen::Matrix3d& R_rect,
                                    const Eigen::Matrix<double, 3, 4>& P_rect,
                                    const SE3& T_init,
                                    double idt_max,
                                    int max_iterations) {
    long total_points = 0;
    for (const auto& frame : frames)
        total_points += static_cast<long>(frame.lidar_edge_points.size());

    ExtrinsicSolveResult result;
    result.total_edge_points = total_points;
    result.T_velo_to_cam0 = T_init;

    if (total_points == 0) {
        return result;
    }

    SE3 T = T_init;
    Eigen::VectorXd r = residualsForPose(T, frames, R_rect, P_rect, idt_max, total_points);
    double cost = r.squaredNorm();
    result.initial_cost = cost;
    result.cost_history.push_back(cost);

    detail::LMOptions opts;
    opts.max_iterations = max_iterations;
    double lambda = opts.initial_lambda;

    const Eigen::VectorXd step_size = Eigen::VectorXd::Constant(6, 1e-6);
    const auto residual_dim = static_cast<int>(total_points);

    int iterations_run = 0;
    bool improved_any = false;

    for (int iter = 0; iter < opts.max_iterations; ++iter) {
        iterations_run = iter + 1;

        auto residual_at_delta = [&](const Eigen::VectorXd& delta) {
            const SE3 candidate = T.perturb(SE3::Vector6d(delta));
            return residualsForPose(candidate, frames, R_rect, P_rect, idt_max, total_points);
        };
        const Eigen::MatrixXd J =
            detail::finiteDifferenceJacobian(residual_at_delta, 6, residual_dim, step_size);
        const Eigen::MatrixXd JtJ = J.transpose() * J;
        const Eigen::VectorXd Jtr = J.transpose() * r;

        bool improved = false;
        for (int inner = 0; inner < opts.max_inner_iterations; ++inner) {
            Eigen::Matrix<double, 6, 6> A = JtJ;
            for (int d = 0; d < 6; ++d) A(d, d) += lambda * std::max(JtJ(d, d), 1e-12);
            const Eigen::Matrix<double, 6, 1> delta = A.ldlt().solve(-Jtr);

            const SE3 candidate = T.perturb(SE3::Vector6d(delta));
            const Eigen::VectorXd r_candidate =
                residualsForPose(candidate, frames, R_rect, P_rect, idt_max, total_points);
            const double candidate_cost = r_candidate.squaredNorm();

            if (candidate_cost < cost) {
                T = candidate;
                r = r_candidate;
                cost = candidate_cost;
                lambda /= opts.lambda_down;
                improved = true;
                improved_any = true;
                break;
            }
            lambda *= opts.lambda_up;
        }
        result.cost_history.push_back(cost);
        if (!improved)
            break;
    }

    result.T_velo_to_cam0 = T;
    result.final_cost = cost;
    result.iterations = iterations_run;
    result.improved = improved_any;
    return result;
}

}  // namespace boresight
