import numpy as np

from boresight.edges import assign_rings, canny_idt, lidar_edge_mask


def test_canny_idt_peaks_on_a_synthetic_line():
    img = np.zeros((100, 100), dtype=np.uint8)
    img[:, 50] = 255  # a single bright vertical line, strong Canny edge
    idt = canny_idt(img, low_threshold=50, high_threshold=150, idt_cap=20.0)

    assert idt.shape == img.shape
    # Right on the line, IDT should be at (or very near) its cap.
    assert idt[50, 50] > 15.0
    # Far from the line, IDT should have decayed to (near) zero.
    assert idt[50, 0] < 1.0
    # Monotonic-ish decay moving away from the edge.
    assert idt[50, 50] >= idt[50, 45] >= idt[50, 35]


def test_canny_idt_bounded_in_range():
    rng = np.random.default_rng(0)
    img = (rng.random((64, 64)) * 255).astype(np.uint8)
    idt = canny_idt(img, idt_cap=10.0)
    assert idt.min() >= 0.0
    assert idt.max() <= 10.0


def test_assign_rings_separates_distinct_elevation_bands():
    # Two clearly separated elevation bands -> should land in different bins.
    n = 200
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    low = np.stack([10 * np.cos(theta), 10 * np.sin(theta), np.full(n, -2.0)], axis=1)
    high = np.stack([10 * np.cos(theta), 10 * np.sin(theta), np.full(n, 2.0)], axis=1)
    pts = np.concatenate([low, high], axis=0)

    rings = assign_rings(pts, num_rings=8)
    low_rings = set(rings[:n].tolist())
    high_rings = set(rings[n:].tolist())
    assert low_rings.isdisjoint(high_rings)


def test_lidar_edge_mask_flags_a_known_range_discontinuity():
    # A single elevation band (one ring), constant reflectance, with a sharp
    # range jump at azimuth ~90deg -- like a foreground/background boundary.
    n = 360
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ranges = np.where((theta > np.pi / 2 - 0.05) & (theta < np.pi / 2 + 0.05), 5.0, 10.0)
    # Make it a real step: everything before the jump index is far, after is near.
    ranges = np.where(theta < np.pi / 2, 10.0, 5.0)
    x = ranges * np.cos(theta)
    y = ranges * np.sin(theta)
    z = np.zeros(n)
    reflectance = np.full(n, 0.5)
    points = np.stack([x, y, z, reflectance], axis=1).astype(np.float32)

    mask = lidar_edge_mask(points, num_rings=1, range_thresh=0.3, reflectance_thresh=0.1)

    assert mask.sum() >= 1
    # The two points straddling the jump (just before/after azimuth=pi/2)
    # should be among the flagged edge points.
    jump_idx = np.argmin(np.abs(theta - np.pi / 2))
    neighborhood = range(max(0, jump_idx - 2), min(n, jump_idx + 3))
    assert any(mask[i] for i in neighborhood)


def test_lidar_edge_mask_flags_reflectance_discontinuity():
    n = 200
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 10 * np.cos(theta)
    y = 10 * np.sin(theta)
    z = np.zeros(n)
    reflectance = np.where(theta < np.pi, 0.1, 0.9)
    points = np.stack([x, y, z, reflectance], axis=1).astype(np.float32)

    mask = lidar_edge_mask(points, num_rings=1, range_thresh=100.0, reflectance_thresh=0.2)
    assert mask.sum() >= 1


def test_lidar_edge_mask_flat_scan_has_no_edges():
    n = 100
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = 10 * np.cos(theta)
    y = 10 * np.sin(theta)
    z = np.zeros(n)
    reflectance = np.full(n, 0.5)
    points = np.stack([x, y, z, reflectance], axis=1).astype(np.float32)

    mask = lidar_edge_mask(points, num_rings=1, range_thresh=0.3, reflectance_thresh=0.1)
    assert mask.sum() == 0
