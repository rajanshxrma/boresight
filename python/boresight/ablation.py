"""Real ablations against the full KITTI drive-0005 cache.

Primary: convergence-basin sensitivity to initialization -- sweep T_init =
T_gt perturbed by a fixed set of (deg, cm) magnitudes, report final
rotation/translation error and a convergence-success rate per bucket.

Secondary: frames-aggregated {1, 5, 10, 20} vs. accuracy/convergence-success
rate, using the perturbed starts from one representative bucket of the
primary sweep.

"Success" is defined the same way as the local full-drive regression test:
rotation error < 2.0deg and translation error < 15.0cm against KITTI's own
published calib_velo_to_cam.txt.

Numbers here are whatever the real sweep measures -- including if it does
not show a clean cliff. See README Results for the actual measured numbers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .extrinsics import (
    DEFAULT_IDT_CAP,
    DEFAULT_MAX_ITERATIONS,
    build_frames,
    load_drive,
    random_se3_perturbation,
    solve_from_frames,
)
from . import _core

PRIMARY_BUCKETS_DEG_CM = [(0.0, 0.0), (1.0, 5.0), (2.0, 10.0), (5.0, 20.0), (10.0, 40.0)]
FRAME_COUNTS = [1, 5, 10, 20]
SUCCESS_ROT_DEG = 2.0
SUCCESS_TRANS_CM = 15.0
NUM_SEEDS = 5


def _is_success(rot_err: float, trans_err: float) -> bool:
    return rot_err < SUCCESS_ROT_DEG and trans_err < SUCCESS_TRANS_CM


def run_initialization_ablation(loaded, frames, num_seeds: int = NUM_SEEDS,
                                 buckets=PRIMARY_BUCKETS_DEG_CM,
                                 max_iterations: int = DEFAULT_MAX_ITERATIONS,
                                 idt_cap: float = DEFAULT_IDT_CAP) -> list[dict]:
    results = []
    for deg, cm in buckets:
        rot_errs, trans_errs, successes = [], [], []
        for seed in range(num_seeds):
            rng = np.random.default_rng(hash((deg, cm, seed)) % (2**32))
            delta = random_se3_perturbation(rng, deg, cm)
            T_init = _core.SE3.exp(delta) @ loaded.T_gt
            _, rot_err, trans_err, _ = solve_from_frames(loaded, frames, T_init, idt_cap,
                                                           max_iterations)
            rot_errs.append(rot_err)
            trans_errs.append(trans_err)
            successes.append(_is_success(rot_err, trans_err))
        results.append({
            "init_perturbation_deg": deg,
            "init_perturbation_cm": cm,
            "num_seeds": num_seeds,
            "mean_rotation_error_deg": float(np.mean(rot_errs)),
            "max_rotation_error_deg": float(np.max(rot_errs)),
            "mean_translation_error_cm": float(np.mean(trans_errs)),
            "max_translation_error_cm": float(np.max(trans_errs)),
            "convergence_success_rate": float(np.mean(successes)),
        })
    return results


def run_frame_count_ablation(loaded, frame_counts=FRAME_COUNTS, num_seeds: int = NUM_SEEDS,
                              perturbation_deg_cm: tuple[float, float] = (2.0, 10.0),
                              max_iterations: int = DEFAULT_MAX_ITERATIONS,
                              idt_cap: float = DEFAULT_IDT_CAP) -> list[dict]:
    deg, cm = perturbation_deg_cm
    results = []
    for n in frame_counts:
        frames, total_edge_points = build_frames(loaded, n, idt_cap)
        rot_errs, trans_errs, successes = [], [], []
        for seed in range(num_seeds):
            rng = np.random.default_rng(hash((n, seed)) % (2**32))
            delta = random_se3_perturbation(rng, deg, cm)
            T_init = _core.SE3.exp(delta) @ loaded.T_gt
            _, rot_err, trans_err, _ = solve_from_frames(loaded, frames, T_init, idt_cap,
                                                           max_iterations)
            rot_errs.append(rot_err)
            trans_errs.append(trans_err)
            successes.append(_is_success(rot_err, trans_err))
        results.append({
            "num_frames": n,
            "total_edge_points": total_edge_points,
            "num_seeds": num_seeds,
            "init_perturbation_deg": deg,
            "init_perturbation_cm": cm,
            "mean_rotation_error_deg": float(np.mean(rot_errs)),
            "mean_translation_error_cm": float(np.mean(trans_errs)),
            "convergence_success_rate": float(np.mean(successes)),
        })
    return results


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the boresight extrinsics ablations")
    parser.add_argument("--kitti-root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--date", type=str, default="2011_09_26")
    parser.add_argument("--drive", type=str, default="0005")
    parser.add_argument("--num-frames", type=int, default=20)
    parser.add_argument("--num-seeds", type=int, default=NUM_SEEDS)
    parser.add_argument("--out", type=Path, default=Path("results/ablation_report.json"))
    args = parser.parse_args()

    loaded = load_drive(args.kitti_root, args.date, args.drive)
    frames, total_edge_points = build_frames(loaded, args.num_frames)

    print("running initialization-sensitivity ablation...")
    init_results = run_initialization_ablation(loaded, frames, num_seeds=args.num_seeds)

    print("running frame-count ablation...")
    frame_results = run_frame_count_ablation(loaded, num_seeds=args.num_seeds)

    report = {
        "drive": f"{args.date}_drive_{args.drive}_sync",
        "num_frames_primary_ablation": args.num_frames,
        "total_edge_points_primary_ablation": total_edge_points,
        "success_criteria": {"rotation_deg": SUCCESS_ROT_DEG, "translation_cm": SUCCESS_TRANS_CM},
        "initialization_sensitivity": init_results,
        "frame_count_sensitivity": frame_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
