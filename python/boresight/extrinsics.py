"""Extrinsic (camera-to-LiDAR) calibration orchestration: real KITTI raw
drive data -> Canny/IDT + per-ring LiDAR edge detection -> the C++
Levinson & Thrun style LM solver in boresight._core -> comparison against
KITTI's own published calib_velo_to_cam.txt.

Initialization note (see README Limitations): the LM solver here refines a
*prior* estimate, the same way real calibration systems do (a rough
mechanical/CAD estimate, refined by a targetless correlation method) -- it
is not a global 6-DOF search from an arbitrary start. The primary pipeline
below perturbs the real ground truth by a modest, disclosed amount to stand
in for that CAD prior; how far that prior can be off before refinement stops
converging is exactly what the initialization-sensitivity ablation
(ablation.py) measures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import _core, edges, kitti_io

DEFAULT_NUM_FRAMES = 20
DEFAULT_IDT_CAP = 30.0
DEFAULT_NUM_RINGS = 64
# Real KITTI drive-0005 scans: ~90th-percentile range/reflectance jump
# magnitude (measured empirically), so "edge" means the strongest ~10% of
# per-ring discontinuities rather than every point pair touched by sensor
# noise (the default 0.3/0.1 pair in edges.py's own docstring example is
# tuned for the small synthetic tests, not real noisy Velodyne returns).
DEFAULT_RANGE_THRESH = 0.5
DEFAULT_REFLECTANCE_THRESH = 0.3
DEFAULT_MAX_ITERATIONS = 100


def compose_rect_projection(cc: kitti_io.CamToCamCalib, cam_id: str = "02"):
    """R_rect_00 (fixed rectifying rotation of the reference camera) and
    P_rect_<cam_id> (fixed rectified projection, includes the stereo
    baseline offset) -- composed on top of the unknown T_velo_to_cam0."""
    return cc.R_rect("00"), cc.P_rect(cam_id)


def sample_frame_ids(all_ids: list[str], num_frames: int) -> list[str]:
    """Deterministic, evenly-spaced subsample across the drive (not random)
    so the sampled frames cover a spread of real scene geometry/depth."""
    if num_frames >= len(all_ids):
        return list(all_ids)
    idx = np.linspace(0, len(all_ids) - 1, num_frames).round().astype(int)
    idx = sorted(set(idx.tolist()))
    return [all_ids[i] for i in idx]


FORWARD_FOV_HALF_ANGLE_DEG = 50.0  # generous margin around the ~90deg camera FOV


def _forward_fov_mask(xyz: np.ndarray) -> np.ndarray:
    """Velodyne is a full 360deg scanner but image_02 only sees a forward
    cone; most raw points (and most range/reflectance "edges" among them)
    can never project into the image no matter what T is. Pre-filtering to
    a generous forward cone (KITTI velo convention: +X is forward) keeps the
    solver's residual vector dominated by points that can actually align,
    instead of a huge constant penalty from points that are physically
    behind/beside the car."""
    forward_angle = np.degrees(np.arctan2(np.abs(xyz[:, 1]), np.maximum(xyz[:, 0], 1e-6)))
    return (xyz[:, 0] > 0) & (forward_angle < FORWARD_FOV_HALF_ANGLE_DEG)


def build_extrinsic_frame(drive_dir: Path, frame_id: str, idt_cap: float = DEFAULT_IDT_CAP,
                           num_rings: int = DEFAULT_NUM_RINGS,
                           range_thresh: float = DEFAULT_RANGE_THRESH,
                           reflectance_thresh: float = DEFAULT_REFLECTANCE_THRESH):
    img = kitti_io.load_image02(drive_dir, frame_id)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    idt = edges.canny_idt(gray, idt_cap=idt_cap)

    pts = kitti_io.load_velodyne_bin(drive_dir, frame_id)
    # Discontinuities are computed over the full 360deg scan (so ring/azimuth
    # structure and genuine depth jumps stay correct), then the resulting
    # edge points are restricted to the forward camera cone.
    mask = edges.lidar_edge_mask(pts, num_rings=num_rings, range_thresh=range_thresh,
                                  reflectance_thresh=reflectance_thresh)
    mask = mask & _forward_fov_mask(pts[:, :3])
    edge_pts = pts[mask][:, :3].astype(np.float64)

    frame = _core.ExtrinsicFrame()
    frame.lidar_edge_points = [edge_pts[i] for i in range(edge_pts.shape[0])]
    frame.idt = idt
    return frame, edge_pts.shape[0]


def random_se3_perturbation(rng: np.random.Generator, deg: float, cm: float) -> np.ndarray:
    """A random se(3) tangent vector [rho; phi] with rotation-part magnitude
    ~deg degrees and translation-part magnitude ~cm centimeters (exact for
    the linearized/small-angle regime these perturbations live in)."""
    if deg == 0.0 and cm == 0.0:
        return np.zeros(6)
    phi_dir = rng.normal(size=3)
    phi_dir /= np.linalg.norm(phi_dir) + 1e-12
    rho_dir = rng.normal(size=3)
    rho_dir /= np.linalg.norm(rho_dir) + 1e-12
    phi = phi_dir * np.deg2rad(deg)
    rho = rho_dir * (cm / 100.0)
    return np.concatenate([rho, phi])


@dataclass
class ExtrinsicsPipelineResult:
    T_gt: object
    T_est: object
    core_result: object
    num_frames_used: int
    total_edge_points: int
    rotation_error_deg: float
    translation_error_cm: float
    idt_cost_improvement_pct: float


@dataclass
class LoadedDrive:
    date_dir: Path
    drive_dir: Path
    R_rect: np.ndarray
    P_rect: np.ndarray
    T_gt: object
    all_frame_ids: list


def load_drive(kitti_root: Path, date: str, drive: str) -> LoadedDrive:
    date_dir = kitti_root / date
    drive_dir = kitti_io.drive_dir_for(kitti_root, date, drive)
    cc = kitti_io.load_cam_to_cam_calib(date_dir)
    vc = kitti_io.load_velo_to_cam_calib(date_dir)
    R_rect, P_rect = compose_rect_projection(cc)
    T_gt = _core.SE3(vc.R, vc.T)
    all_ids = kitti_io.list_frame_ids(drive_dir)
    return LoadedDrive(date_dir, drive_dir, R_rect, P_rect, T_gt, all_ids)


def build_frames(loaded: LoadedDrive, num_frames: int, idt_cap: float = DEFAULT_IDT_CAP):
    """Builds the ExtrinsicFrame list (edge detection etc.) once, so it can
    be reused across many solver trials (different T_init) without redoing
    Canny/IDT/LiDAR-edge work each time -- used by the ablation sweeps."""
    sampled_ids = sample_frame_ids(loaded.all_frame_ids, num_frames)
    frames = []
    total_edge_points = 0
    for fid in sampled_ids:
        frame, n = build_extrinsic_frame(loaded.drive_dir, fid, idt_cap=idt_cap)
        frames.append(frame)
        total_edge_points += n
    return frames, total_edge_points


def solve_from_frames(loaded: LoadedDrive, frames: list, T_init, idt_cap: float = DEFAULT_IDT_CAP,
                       max_iterations: int = DEFAULT_MAX_ITERATIONS):
    core_result = _core.solve_extrinsic(frames, loaded.R_rect, loaded.P_rect, T_init, idt_cap,
                                         max_iterations)
    rot_err = _core.so3_geodesic_deg(core_result.T_velo_to_cam0.rotation, loaded.T_gt.rotation)
    trans_err = _core.translation_error_cm(core_result.T_velo_to_cam0.translation,
                                            loaded.T_gt.translation)
    improvement_pct = 0.0
    if core_result.initial_cost > 0:
        improvement_pct = 100.0 * (
            (core_result.initial_cost - core_result.final_cost) / core_result.initial_cost)
    return core_result, rot_err, trans_err, improvement_pct


def run_extrinsics_pipeline(kitti_root: Path, date: str = "2011_09_26", drive: str = "0005",
                             num_frames: int = DEFAULT_NUM_FRAMES,
                             init_perturbation_deg: float = 2.0, init_perturbation_cm: float = 10.0,
                             seed: int = 0, max_iterations: int = DEFAULT_MAX_ITERATIONS,
                             idt_cap: float = DEFAULT_IDT_CAP) -> ExtrinsicsPipelineResult:
    loaded = load_drive(kitti_root, date, drive)
    T_gt = loaded.T_gt
    frames, total_edge_points = build_frames(loaded, num_frames, idt_cap)

    rng = np.random.default_rng(seed)
    delta = random_se3_perturbation(rng, init_perturbation_deg, init_perturbation_cm)
    T_init = _core.SE3.exp(delta) @ T_gt

    core_result, rot_err, trans_err, improvement_pct = solve_from_frames(
        loaded, frames, T_init, idt_cap, max_iterations)

    return ExtrinsicsPipelineResult(
        T_gt=T_gt,
        T_est=core_result.T_velo_to_cam0,
        core_result=core_result,
        num_frames_used=len(frames),
        total_edge_points=total_edge_points,
        rotation_error_deg=rot_err,
        translation_error_cm=trans_err,
        idt_cost_improvement_pct=improvement_pct,
    )


def write_report(result: ExtrinsicsPipelineResult, out_path: Path, extra: dict | None = None) -> dict:
    report = {
        "num_frames_used": result.num_frames_used,
        "total_edge_points": result.total_edge_points,
        "rotation_error_deg": result.rotation_error_deg,
        "translation_error_cm": result.translation_error_cm,
        "idt_cost_improvement_pct": result.idt_cost_improvement_pct,
        "initial_cost": result.core_result.initial_cost,
        "final_cost": result.core_result.final_cost,
        "iterations": result.core_result.iterations,
        "T_est_rotation": np.array(result.T_est.rotation).tolist(),
        "T_est_translation": np.array(result.T_est.translation).tolist(),
        "T_gt_rotation": np.array(result.T_gt.rotation).tolist(),
        "T_gt_translation": np.array(result.T_gt.translation).tolist(),
        "summary": (
            f"recovers camera-to-LiDAR extrinsics within "
            f"{result.rotation_error_deg:.2f} deg / {result.translation_error_cm:.2f} cm of "
            f"KITTI's published values, {result.idt_cost_improvement_pct:.1f}% mean IDT-alignment "
            f"cost improvement over {result.total_edge_points} edge points across "
            f"{result.num_frames_used} frames"
        ),
    }
    if extra:
        report.update(extra)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


def save_qualitative_overlays(loaded: LoadedDrive, T_est, out_dir: Path, frame_ids: list[str],
                               idt_cap: float = DEFAULT_IDT_CAP, max_images: int = 4) -> list[Path]:
    """Projects each frame's raw Velodyne points through T_est (+ the fixed
    R_rect/P_rect) and overlays them on the real image + its Canny edges, so
    the alignment can be checked by eye, not just by the numeric metric."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    R_rect = np.array(loaded.R_rect)
    P_rect = np.array(loaded.P_rect)
    R_est = np.array(T_est.rotation)
    t_est = np.array(T_est.translation)
    written = []

    for frame_id in frame_ids[:max_images]:
        img = kitti_io.load_image02(loaded.drive_dir, frame_id)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        canny = cv2.Canny(gray, 50, 150)

        pts = kitti_io.load_velodyne_bin(loaded.drive_dir, frame_id)
        mask = edges.lidar_edge_mask(pts, num_rings=DEFAULT_NUM_RINGS,
                                      range_thresh=DEFAULT_RANGE_THRESH,
                                      reflectance_thresh=DEFAULT_REFLECTANCE_THRESH)
        mask = mask & _forward_fov_mask(pts[:, :3])
        edge_xyz = pts[mask][:, :3]

        X_cam0 = (R_est @ edge_xyz.T).T + t_est
        X_rect = (R_rect @ X_cam0.T).T
        X_h = np.hstack([X_rect, np.ones((X_rect.shape[0], 1))])
        uvw = (P_rect @ X_h.T).T
        valid = uvw[:, 2] > 1e-6
        u = uvw[valid, 0] / uvw[valid, 2]
        v = uvw[valid, 1] / uvw[valid, 2]
        H, W = gray.shape
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)

        fig, ax = plt.subplots(figsize=(8, 3))
        overlay = img.copy()
        overlay[canny > 0] = [255, 255, 0]
        ax.imshow(overlay)
        ax.scatter(u[inb], v[inb], c="red", s=2, alpha=0.6, label="projected LiDAR edge point")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_title(f"extrinsics overlay: frame {frame_id}")
        ax.axis("off")
        out_path = out_dir / f"extrinsics_{frame_id}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(out_path)

    return written


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the boresight extrinsics pipeline")
    parser.add_argument("--kitti-root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--date", type=str, default="2011_09_26")
    parser.add_argument("--drive", type=str, default="0005")
    parser.add_argument("--num-frames", type=int, default=DEFAULT_NUM_FRAMES)
    parser.add_argument("--out", type=Path, default=Path("results/report.json"))
    args = parser.parse_args()

    result = run_extrinsics_pipeline(args.kitti_root, args.date, args.drive, args.num_frames)
    report = write_report(result, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
