"""Real (not synthetic) but tiny end-to-end extrinsics pipeline test, using
the 6-frame kitti_mini fixture (test/fixtures/kitti_mini/, ~16MB, committed
to the repo) instead of the full ~416MB data/kitti/ cache. Always runs in
CI."""

from pathlib import Path

from boresight.extrinsics import run_extrinsics_pipeline

FIXTURE_ROOT = Path(__file__).resolve().parent.parent.parent / "test" / "fixtures" / "kitti_mini"


def test_extrinsics_pipeline_runs_end_to_end_on_real_fixture():
    result = run_extrinsics_pipeline(
        FIXTURE_ROOT, date="2011_09_26", drive="0005", num_frames=6, max_iterations=40)

    assert result.num_frames_used == 6
    assert result.total_edge_points > 0
    assert result.core_result.iterations > 0


def test_extrinsics_pipeline_cost_decreases_across_lm_iterations():
    result = run_extrinsics_pipeline(
        FIXTURE_ROOT, date="2011_09_26", drive="0005", num_frames=6, max_iterations=40,
        init_perturbation_deg=1.0, init_perturbation_cm=5.0)

    history = list(result.core_result.cost_history)
    assert len(history) >= 2
    # Real, noisy, targetless optimization -- not required to be strictly
    # monotone step-to-step (LM only accepts strictly-improving steps, so it
    # is monotone non-increasing by construction), but the final cost must
    # be materially lower than the initial cost.
    assert history[-1] <= history[0]
    assert result.core_result.final_cost < result.core_result.initial_cost
