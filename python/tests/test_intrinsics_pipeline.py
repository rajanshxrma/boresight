"""Full intrinsics pipeline, end to end, on the real committed OpenCV sample
checkerboard photos (data/checkerboard/). Always runs in CI -- the dataset
is small (~380KB, 13 images) and committed directly to the repo."""

from pathlib import Path

from boresight.intrinsics import run_intrinsics_pipeline

CHECKERBOARD_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "checkerboard"


def test_intrinsics_pipeline_runs_end_to_end_and_meets_reprojection_threshold():
    result = run_intrinsics_pipeline(CHECKERBOARD_DIR)

    # All 13 real OpenCV sample photos should have a detectable 9x6 board.
    assert len(result.detected_views) >= 10
    assert result.core_result.converged

    # A converged Zhang+LM calibration on this well-known dataset should be
    # well under a pixel of mean reprojection error.
    assert result.mean_reprojection_error_px < 1.0
    assert result.max_reprojection_error_px < 10.0


def test_intrinsics_pipeline_recovers_plausible_focal_length():
    result = run_intrinsics_pipeline(CHECKERBOARD_DIR)
    K = result.core_result.K
    # The OpenCV sample board photos are ~640x480; a plausible webcam-era
    # focal length is a few hundred pixels, not degenerate/huge or negative.
    assert 300.0 < K[0, 0] < 1200.0
    assert 300.0 < K[1, 1] < 1200.0
