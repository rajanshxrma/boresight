"""Intrinsic calibration orchestration: OpenCV chessboard corner detection
feeding the C++ Zhang-init + LM bundle-refinement solver in boresight._core.

OpenCV is used only for the classical, non-differentiating corner-detection
step (cv2.findChessboardCorners + cv2.cornerSubPix). All calibration math
(homography DLT, Zhang closed-form K, LM bundle adjustment) is the C++ core.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import _core

# The real OpenCV sample board (opencv/opencv samples/data/left*.jpg) is a
# 9x6-internal-corner chessboard. Square size is not published by OpenCV in
# physical units, so board coordinates are expressed in "squares" (unitless);
# this only rescales K's focal length, it does not affect reprojection error.
BOARD_COLS = 9
BOARD_ROWS = 6
SQUARE_SIZE = 1.0


def board_model_points(cols: int = BOARD_COLS, rows: int = BOARD_ROWS,
                        square_size: float = SQUARE_SIZE) -> list[np.ndarray]:
    pts = []
    for r in range(rows):
        for c in range(cols):
            pts.append(np.array([c * square_size, r * square_size], dtype=np.float64))
    return pts


@dataclass
class DetectedView:
    image_path: Path
    corners: np.ndarray  # (N, 2) float64, pixel coords
    image_shape: tuple[int, int]


@dataclass
class IntrinsicsPipelineResult:
    detected_views: list[DetectedView] = field(default_factory=list)
    skipped_images: list[str] = field(default_factory=list)
    core_result: object = None
    mean_reprojection_error_px: float = 0.0
    max_reprojection_error_px: float = 0.0


def detect_corners(image_path: Path, cols: int = BOARD_COLS,
                    rows: int = BOARD_ROWS) -> np.ndarray | None:
    """Runs cv2.findChessboardCorners + cornerSubPix. Returns (N,2) float64
    corners in OpenCV's row-major detection order, or None if not found."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    found, corners = cv2.findChessboardCorners(
        img, (cols, rows),
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE,
    )
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
    return corners.reshape(-1, 2).astype(np.float64)


def run_intrinsics_pipeline(checkerboard_dir: Path,
                             max_iterations: int = 100) -> IntrinsicsPipelineResult:
    result = IntrinsicsPipelineResult()
    board = board_model_points()

    views_py: list[DetectedView] = []
    core_views = []
    for path in sorted(checkerboard_dir.glob("*.jpg")):
        corners = detect_corners(path)
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if corners is None or img is None:
            result.skipped_images.append(path.name)
            continue
        views_py.append(DetectedView(image_path=path, corners=corners, image_shape=img.shape))
        cv = _core.IntrinsicsView()
        cv.image_points = [corners[i] for i in range(corners.shape[0])]
        core_views.append(cv)

    if len(core_views) < 3:
        raise RuntimeError(
            f"only {len(core_views)} usable checkerboard views detected (need >= 3)")

    core_result = _core.calibrate_intrinsics(core_views, board, max_iterations)

    result.detected_views = views_py
    result.core_result = core_result
    result.mean_reprojection_error_px = core_result.mean_reprojection_error_px
    result.max_reprojection_error_px = core_result.max_reprojection_error_px
    return result


def write_report(result: IntrinsicsPipelineResult, out_path: Path) -> dict:
    core_result = result.core_result
    K = np.array(core_result.K)
    report = {
        "num_images_total": len(result.detected_views) + len(result.skipped_images),
        "num_images_used": len(result.detected_views),
        "skipped_images": result.skipped_images,
        "board_cols": BOARD_COLS,
        "board_rows": BOARD_ROWS,
        "K": K.tolist(),
        "fx": K[0, 0],
        "fy": K[1, 1],
        "cx": K[0, 2],
        "cy": K[1, 2],
        "k1": core_result.k1,
        "k2": core_result.k2,
        "iterations": core_result.iterations,
        "converged": core_result.converged,
        "mean_reprojection_error_px": result.mean_reprojection_error_px,
        "max_reprojection_error_px": result.max_reprojection_error_px,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    return report


def _project(K: np.ndarray, k1: float, k2: float, T, board_pt: np.ndarray) -> np.ndarray:
    X_board = np.array([board_pt[0], board_pt[1], 0.0])
    X_cam = T.transform_point(X_board)
    xn, yn = X_cam[0] / X_cam[2], X_cam[1] / X_cam[2]
    r2 = xn * xn + yn * yn
    d = 1.0 + k1 * r2 + k2 * r2 * r2
    u = K[0, 0] * xn * d + K[0, 2]
    v = K[1, 1] * yn * d + K[1, 2]
    return np.array([u, v])


def save_qualitative_overlays(result: IntrinsicsPipelineResult, out_dir: Path,
                               max_images: int = 4) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    core_result = result.core_result
    K = np.array(core_result.K)
    board = board_model_points()
    written = []

    for i, view in enumerate(result.detected_views[:max_images]):
        img = cv2.imread(str(view.image_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        T = core_result.view_poses[i]
        reproj = np.array([_project(K, core_result.k1, core_result.k2, T, bp) for bp in board])

        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.imshow(img_rgb)
        ax.scatter(view.corners[:, 0], view.corners[:, 1], c="lime", s=18, marker="o",
                   label="detected corner", edgecolors="black", linewidths=0.5)
        ax.scatter(reproj[:, 0], reproj[:, 1], c="red", s=10, marker="x", label="reprojected")
        ax.legend(loc="upper right", fontsize=7)
        ax.set_title(view.image_path.name)
        ax.axis("off")
        out_path = out_dir / f"intrinsics_{view.image_path.stem}.png"
        fig.savefig(out_path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        written.append(out_path)

    return written


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the boresight intrinsics pipeline")
    parser.add_argument("--checkerboard-dir", type=Path, default=Path("data/checkerboard"))
    parser.add_argument("--out", type=Path, default=Path("results/intrinsics_report.json"))
    parser.add_argument("--qualitative-dir", type=Path, default=Path("results/qualitative"))
    args = parser.parse_args()

    result = run_intrinsics_pipeline(args.checkerboard_dir)
    report = write_report(result, args.out)
    save_qualitative_overlays(result, args.qualitative_dir)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
