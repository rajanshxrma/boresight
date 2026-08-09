"""Loaders for real KITTI raw "synced+rectified" drive data.

Layout expected (matches the official KITTI raw archive layout exactly):

    data/kitti/<date>/calib_cam_to_cam.txt
    data/kitti/<date>/calib_velo_to_cam.txt
    data/kitti/<date>/calib_imu_to_velo.txt
    data/kitti/<date>/<date>_drive_<NNNN>_sync/image_02/data/*.png
    data/kitti/<date>/<date>_drive_<NNNN>_sync/velodyne_points/data/*.bin

Only image_02 (rectified color-left) and velodyne_points are read here;
image_00/01/03 and oxts are never touched by this project (deleted right
after unzip per the README's Data section).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _parse_calib_txt(path: Path) -> dict[str, np.ndarray | str]:
    """Parses a KITTI calib_*.txt file into {key: np.ndarray-of-floats-or-str}."""
    out: dict[str, np.ndarray | str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, _, rest = line.partition(":")
            key = key.strip()
            rest = rest.strip()
            if key == "calib_time":
                out[key] = rest
                continue
            values = [float(x) for x in rest.split()]
            out[key] = np.array(values, dtype=np.float64)
    return out


@dataclass
class CamToCamCalib:
    """Per-camera-id S/K/D/R/T plus rectified S_rect/R_rect/P_rect, keyed by
    the two-digit camera id string ('00'..'03')."""

    raw: dict[str, np.ndarray | str]

    def K(self, cam_id: str) -> np.ndarray:
        return self.raw[f"K_{cam_id}"].reshape(3, 3)

    def D(self, cam_id: str) -> np.ndarray:
        return self.raw[f"D_{cam_id}"]

    def R_rect(self, cam_id: str) -> np.ndarray:
        return self.raw[f"R_rect_{cam_id}"].reshape(3, 3)

    def P_rect(self, cam_id: str) -> np.ndarray:
        return self.raw[f"P_rect_{cam_id}"].reshape(3, 4)

    def image_size_rect(self, cam_id: str) -> tuple[int, int]:
        s = self.raw[f"S_rect_{cam_id}"]
        return int(s[0]), int(s[1])  # (width, height)


@dataclass
class VeloToCamCalib:
    """velo -> cam0 (unrectified reference camera) rigid transform."""

    R: np.ndarray  # (3,3)
    T: np.ndarray  # (3,) meters


def load_cam_to_cam_calib(date_dir: Path) -> CamToCamCalib:
    return CamToCamCalib(raw=_parse_calib_txt(date_dir / "calib_cam_to_cam.txt"))


def load_velo_to_cam_calib(date_dir: Path) -> VeloToCamCalib:
    raw = _parse_calib_txt(date_dir / "calib_velo_to_cam.txt")
    return VeloToCamCalib(R=raw["R"].reshape(3, 3), T=raw["T"].reshape(3))


def load_imu_to_velo_calib(date_dir: Path) -> VeloToCamCalib:
    raw = _parse_calib_txt(date_dir / "calib_imu_to_velo.txt")
    return VeloToCamCalib(R=raw["R"].reshape(3, 3), T=raw["T"].reshape(3))


def list_frame_ids(drive_dir: Path, subdir: str = "velodyne_points") -> list[str]:
    data_dir = drive_dir / subdir / "data"
    ids = sorted(p.stem for p in data_dir.glob("*"))
    if not ids:
        raise FileNotFoundError(f"no frames found under {data_dir}")
    return ids


def load_image02(drive_dir: Path, frame_id: str) -> np.ndarray:
    """Reads one rectified color-left frame as an HxWx3 uint8 RGB array."""
    import cv2

    path = drive_dir / "image_02" / "data" / f"{frame_id}.png"
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def load_velodyne_bin(drive_dir: Path, frame_id: str) -> np.ndarray:
    """Reads one raw Velodyne scan as an (N, 4) float32 array of
    [x, y, z, reflectance] in the Velodyne sensor frame, meters."""
    path = drive_dir / "velodyne_points" / "data" / f"{frame_id}.bin"
    pts = np.fromfile(path, dtype=np.float32)
    if pts.size % 4 != 0:
        raise ValueError(f"{path}: point count not divisible by 4 (corrupt file?)")
    return pts.reshape(-1, 4)


def drive_dir_for(kitti_root: Path, date: str, drive: str) -> Path:
    """drive like '0005' -> kitti_root/date/date_drive_0005_sync."""
    return kitti_root / date / f"{date}_drive_{drive}_sync"


_DRIVE_RE = re.compile(r"drive_(\d{4})_sync")


def drive_number(drive_dir: Path) -> str:
    m = _DRIVE_RE.search(drive_dir.name)
    if not m:
        raise ValueError(f"could not parse drive number from {drive_dir}")
    return m.group(1)
