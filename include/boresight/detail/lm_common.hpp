#pragma once

// Small shared Levenberg-Marquardt plumbing used by both intrinsics_solver
// and extrinsic_solver. Both problems use finite-difference Jacobians (see
// README Limitations) because the residual functions involve a manifold
// retraction step (SE3::perturb) that would otherwise need bespoke analytic
// derivatives per solver; central differences keep both solvers small and
// easy to verify against synthetic ground truth.

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <functional>

namespace boresight::detail {

using ResidualFn = std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

// Central-difference Jacobian of residualFn at `delta = 0`, i.e. d(residual
// applied through the caller's own retraction)/d(delta). step_size may be a
// per-parameter vector (same length as num_params) to accommodate mixed
// scales (e.g. focal length in pixels vs. a tangent-space rotation delta).
inline Eigen::MatrixXd finiteDifferenceJacobian(const ResidualFn& residual_at_delta,
                                                int num_params,
                                                int residual_dim,
                                                const Eigen::VectorXd& step_size) {
    Eigen::MatrixXd J(residual_dim, num_params);
    Eigen::VectorXd delta = Eigen::VectorXd::Zero(num_params);
    for (int k = 0; k < num_params; ++k) {
        const double h = step_size(k);
        delta(k) = h;
        const Eigen::VectorXd r_plus = residual_at_delta(delta);
        delta(k) = -h;
        const Eigen::VectorXd r_minus = residual_at_delta(delta);
        delta(k) = 0.0;
        J.col(k) = (r_plus - r_minus) / (2.0 * h);
    }
    return J;
}

struct LMOptions {
    int max_iterations = 100;
    double initial_lambda = 1e-3;
    double lambda_up = 10.0;
    double lambda_down = 10.0;
    int max_inner_iterations = 12;
    double cost_rel_tol = 1e-12;
};

struct LMOutcome {
    int iterations = 0;
    bool converged = false;
    double initial_cost = 0.0;
    double final_cost = 0.0;
    std::vector<double> cost_history;
};

}  // namespace boresight::detail
