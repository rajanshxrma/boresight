"""Local-only regression test against the FULL real KITTI drive-0005 cache
(data/kitti/, ~416MB, gitignored -- see README Data). Never runs in CI;
run manually before shipping a release, per the README Development section.

Run with: pytest python/tests/test_regression_extrinsics_full.py -m local -v
"""

from pathlib import Path

import pytest

from boresight.extrinsics import run_extrinsics_pipeline, write_report

KITTI_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "kitti"

pytestmark = pytest.mark.local


@pytest.mark.skipif(not KITTI_ROOT.exists(), reason="full data/kitti/ cache not present locally")
def test_extrinsics_regression_against_real_kitti_ground_truth():
    result = run_extrinsics_pipeline(KITTI_ROOT, date="2011_09_26", drive="0005", num_frames=20)

    report_path = Path(__file__).resolve().parent.parent.parent / "results" / "report.json"
    write_report(result, report_path)

    assert result.rotation_error_deg < 2.0, f"rotation error {result.rotation_error_deg} >= 2.0deg"
    assert result.translation_error_cm < 15.0, (
        f"translation error {result.translation_error_cm} >= 15.0cm")
