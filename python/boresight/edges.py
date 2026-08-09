"""Edge/discontinuity extraction for the extrinsic calibration cost function
(Levinson & Thrun, RSS 2013):

  - Image side: Canny edges -> inverse distance transform (IDT), so pixels
    near a real image edge score high and pixels far from any edge decay to
    zero (`idt_cap` sets the max/plateau value and the decay radius).
  - LiDAR side: a per-scan-ring range/reflectance discontinuity detector on
    raw, un-annotated Velodyne points. KITTI's raw .bin format does not
    include a per-point ring id, so ring membership is recovered here by
    binning elevation angle into `num_rings` equal-width bins spanning the
    scan's observed elevation range -- a standard practical substitute for
    the sensor's true per-laser ring id, documented honestly in the README
    rather than assumed to be exact.
"""

from __future__ import annotations

import cv2
import numpy as np


def canny_idt(image_gray: np.ndarray, low_threshold: int = 50, high_threshold: int = 150,
              idt_cap: float = 30.0) -> np.ndarray:
    """Canny edges -> inverse distance transform. Returns a float64 HxW array
    in [0, idt_cap], equal to idt_cap exactly on edge pixels and decaying
    linearly with Euclidean distance to the nearest edge pixel."""
    edges = cv2.Canny(image_gray, low_threshold, high_threshold)
    not_edges = cv2.bitwise_not(edges)
    dist = cv2.distanceTransform(not_edges, cv2.DIST_L2, 5)
    idt = np.clip(idt_cap - dist, 0.0, idt_cap)
    return idt.astype(np.float64)


def assign_rings(points_xyz: np.ndarray, num_rings: int = 64) -> np.ndarray:
    """Bins each point into one of num_rings elevation-angle bins spanning
    the scan's observed elevation range. Returns an (N,) int array."""
    x, y, z = points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2]
    r_xy = np.sqrt(x * x + y * y)
    elevation = np.arctan2(z, r_xy)
    e_min, e_max = elevation.min(), elevation.max()
    span = max(e_max - e_min, 1e-9)
    bins = ((elevation - e_min) / span * num_rings).astype(np.int64)
    return np.clip(bins, 0, num_rings - 1)


def lidar_edge_mask(points: np.ndarray, num_rings: int = 64, range_thresh: float = 0.3,
                     reflectance_thresh: float = 0.1) -> np.ndarray:
    """points: (N,4) [x,y,z,reflectance]. Returns an (N,) bool mask, True for
    points where either the per-ring range or reflectance jump between
    azimuth-adjacent points (including the wraparound pair) exceeds its
    threshold."""
    xyz = points[:, :3]
    reflectance = points[:, 3]
    range_vals = np.linalg.norm(xyz, axis=1)
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    rings = assign_rings(xyz, num_rings)

    edge_mask = np.zeros(points.shape[0], dtype=bool)
    for ring in range(num_rings):
        idx = np.where(rings == ring)[0]
        if idx.size < 3:
            continue
        order = idx[np.argsort(azimuth[idx])]
        r = range_vals[order]
        refl = reflectance[order]
        dr = np.abs(r - np.roll(r, 1))
        drefl = np.abs(refl - np.roll(refl, 1))
        is_edge = (dr > range_thresh) | (drefl > reflectance_thresh)
        edge_mask[order[is_edge]] = True

    return edge_mask
