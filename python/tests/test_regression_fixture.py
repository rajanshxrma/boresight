"""Fixture-scale regression test: always runs in CI. Uses the same real,
committed kitti_mini fixture as test_extrinsics_pipeline_fixture.py, but
checks the actual numeric error against KITTI's published ground truth
rather than just "did it run". Thresholds are deliberately loose relative to
the local full-drive regression test (test_regression_extrinsics_full.py,
20 frames): 6 frames measurably converges less tightly (see README
Limitations / the frame-count ablation), so this only guards against a hard
regression (a broken pipeline, NaNs, or a wildly wrong result), not
accuracy."""

from pathlib import Path

from boresight.extrinsics import run_extrinsics_pipeline

FIXTURE_ROOT = Path(__file__).resolve().parent.parent.parent / "test" / "fixtures" / "kitti_mini"


def test_extrinsics_regression_on_fixture_stays_in_a_sane_ballpark():
    result = run_extrinsics_pipeline(
        FIXTURE_ROOT, date="2011_09_26", drive="0005", num_frames=6, max_iterations=100)

    assert result.core_result.final_cost < result.core_result.initial_cost
    assert result.rotation_error_deg < 20.0, f"rotation error {result.rotation_error_deg} deg"
    assert result.translation_error_cm < 100.0, f"translation error {result.translation_error_cm} cm"
