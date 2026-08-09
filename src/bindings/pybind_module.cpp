#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <sstream>

#include "boresight/extrinsic_solver.hpp"
#include "boresight/homography.hpp"
#include "boresight/intrinsics_solver.hpp"
#include "boresight/metrics.hpp"
#include "boresight/se3.hpp"

namespace py = pybind11;
using namespace boresight;

PYBIND11_MODULE(_core, m) {
    m.doc() = "boresight C++ core: se3, homography, intrinsics/extrinsic solvers, metrics";

    py::class_<SE3>(m, "SE3")
        .def(py::init<>())
        .def(py::init<const Eigen::Matrix3d&, const Eigen::Vector3d&>(),
             py::arg("rotation"),
             py::arg("translation"))
        .def_static("identity", &SE3::Identity)
        .def_static("exp", &SE3::Exp, py::arg("xi"))
        .def("log", &SE3::Log)
        .def("inverse", &SE3::inverse)
        .def("adjoint", &SE3::adjoint)
        .def("matrix", &SE3::matrix)
        .def("perturb", &SE3::perturb, py::arg("delta"))
        .def_property_readonly("rotation", &SE3::rotation)
        .def_property_readonly("translation", &SE3::translation)
        .def("__matmul__", [](const SE3& a, const SE3& b) { return a * b; })
        .def("transform_point", [](const SE3& t, const Eigen::Vector3d& p) { return t * p; })
        .def("__repr__", [](const SE3& t) {
            std::ostringstream oss;
            oss << "SE3(R=\n" << t.rotation() << ",\n t=" << t.translation().transpose() << ")";
            return oss.str();
        });

    m.def("solve_homography_dlt",
          &solveHomographyDLT,
          py::arg("src_points"),
          py::arg("dst_points"),
          "DLT + SVD homography solve: dst ~ H @ src (homogeneous), Hartley-normalized.");

    m.def("zhang_init_k",
          &zhangInitK,
          py::arg("homographies"),
          "Zhang (2000) closed-form linear intrinsics init (zero skew) from >=3 homographies.");

    m.def("pose_from_homography",
          &poseFromHomography,
          py::arg("K"),
          py::arg("H"),
          "Recover an initial board->camera SE3 pose from K and a view homography.");

    py::class_<IntrinsicsView>(m, "IntrinsicsView")
        .def(py::init<>())
        .def_readwrite("image_points", &IntrinsicsView::image_points);

    py::class_<IntrinsicsResult>(m, "IntrinsicsResult")
        .def(py::init<>())
        .def_readwrite("K", &IntrinsicsResult::K)
        .def_readwrite("k1", &IntrinsicsResult::k1)
        .def_readwrite("k2", &IntrinsicsResult::k2)
        .def_readwrite("view_poses", &IntrinsicsResult::view_poses)
        .def_readwrite("mean_reprojection_error_px", &IntrinsicsResult::mean_reprojection_error_px)
        .def_readwrite("max_reprojection_error_px", &IntrinsicsResult::max_reprojection_error_px)
        .def_readwrite("iterations", &IntrinsicsResult::iterations)
        .def_readwrite("converged", &IntrinsicsResult::converged);

    m.def("calibrate_intrinsics",
          &calibrateIntrinsics,
          py::arg("views"),
          py::arg("board_model_points"),
          py::arg("max_iterations") = 100,
          "Full Zhang init + LM bundle-refinement intrinsics calibration pipeline.");

    m.def("so3_geodesic_deg", &so3GeodesicDeg, py::arg("R_est"), py::arg("R_gt"));
    m.def("translation_error_cm", &translationErrorCm, py::arg("t_est_m"), py::arg("t_gt_m"));

    py::class_<ExtrinsicFrame>(m, "ExtrinsicFrame")
        .def(py::init<>())
        .def_readwrite("lidar_edge_points", &ExtrinsicFrame::lidar_edge_points)
        .def_readwrite("idt", &ExtrinsicFrame::idt);

    py::class_<ExtrinsicSolveResult>(m, "ExtrinsicSolveResult")
        .def(py::init<>())
        .def_readwrite("T_velo_to_cam0", &ExtrinsicSolveResult::T_velo_to_cam0)
        .def_readwrite("initial_cost", &ExtrinsicSolveResult::initial_cost)
        .def_readwrite("final_cost", &ExtrinsicSolveResult::final_cost)
        .def_readwrite("iterations", &ExtrinsicSolveResult::iterations)
        .def_readwrite("improved", &ExtrinsicSolveResult::improved)
        .def_readwrite("cost_history", &ExtrinsicSolveResult::cost_history)
        .def_readwrite("total_edge_points", &ExtrinsicSolveResult::total_edge_points);

    m.def("solve_extrinsic",
          &solveExtrinsic,
          py::arg("frames"),
          py::arg("R_rect"),
          py::arg("P_rect"),
          py::arg("T_init"),
          py::arg("idt_max"),
          py::arg("max_iterations") = 50,
          "LM over se(3) minimizing IDT-alignment residual (Levinson & Thrun, RSS 2013 style).");
}
