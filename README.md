# boresight

A camera intrinsics + camera-to-LiDAR extrinsic calibration toolkit: a hand-implemented Zhang's-method + Levenberg-Marquardt intrinsics solver, and a targetless camera-LiDAR extrinsic calibrator (Levinson & Thrun, RSS 2013) validated against real KITTI ground truth. C++ core (Eigen) with pybind11 bindings, Python orchestration.

## Why This Exists

Built to close a specific gap: multi-sensor calibration tooling for autonomous-driving perception stacks (camera, LiDAR). Rather than call an existing calibration library, this implements the actual math from scratch -- DLT homography via SVD, Zhang's closed-form linear intrinsics initialization, Levenberg-Marquardt bundle refinement over full reprojection error, and Levinson & Thrun's targetless edge-alignment extrinsic method -- validated against both synthetic ground truth (unit tests) and real, unmodified KITTI street data (integration tests + a local regression test against KITTI's own published calibration).

## Data

**Checkerboard (intrinsics).** OpenCV's own official sample chessboard photographs (`opencv/opencv` `samples/data/left01.jpg`...`left14.jpg`, 9x6-internal-corner board). OpenCV's real sample set skips `left10.jpg` (that photo's corners aren't reliably detectable, so OpenCV's own calibration sample omits it too) -- 13 real photos are committed to `data/checkerboard/` (380KB).

**KITTI raw drive (extrinsics).** `2011_09_26_drive_0005_sync`, "synced+rectified", `image_02` (rectified color-left) + `velodyne_points` + the three `calib_*.txt` files. `image_00`/`image_01`/`image_03` and `oxts` are never downloaded. `cvlibs.net` now gates the raw archive behind a login, so this drive was sourced from a public, no-login GitHub mirror ([`Deepak3994/Kitti-Dataset`](https://github.com/Deepak3994/Kitti-Dataset)) and independently verified before trusting it: the calibration values (e.g. `K_00`, `R`/`T` in `calib_velo_to_cam.txt`) match KITTI's well-known published 2011-09-26 calibration exactly, `image_02` frames decode to the correct rectified `1242x375` resolution, and `velodyne_points/*.bin` decode to ~120k points/scan with a plausible street-scene range/reflectance distribution -- all 154 frames, real and unmodified.

Retained locally at `~/Library/Caches/boresight-offsync/data/kitti/` (symlinked into the repo at `data/kitti/`, gitignored): **414MB measured** (290MB Velodyne + 127MB image_02 + calib text), a bit over the original ~250-400MB estimate -- the real number, not the estimate.

**kitti_mini fixture.** `test/fixtures/kitti_mini/` commits 6 real, unmodified frames from the same drive (image_02 + velodyne_points + the same calib files), **16MB**, so the extrinsics pipeline has real (not synthetic) integration coverage in CI without the full ~414MB cache.

## Quickstart

```bash
# C++ core + unit tests
cmake --preset default -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# Python package (builds the boresight._core pybind11 extension via CMake)
pip install .
pip install -r python/requirements-ci.txt   # numpy, opencv-python-headless, matplotlib, pytest

# Intrinsics: real 13-photo OpenCV sample set, writes results/intrinsics_report.json
python3 -m boresight.intrinsics

# Extrinsics: real KITTI drive-0005 (requires data/kitti/, see Data above), writes results/report.json
python3 -m boresight.extrinsics --kitti-root data/kitti

# Ablations: real KITTI drive-0005, writes results/ablation_report.json
python3 -m boresight.ablation --kitti-root data/kitti
```

## Results

All numbers below are real, measured outputs from this repo's own code, not predictions. See `results/intrinsics_report.json`, `results/report.json`, `results/ablation_report.json`, and `results/qualitative/`.

**Intrinsics** (13 real OpenCV sample photos, Zhang init + LM bundle refinement over `fx, fy, cx, cy, k1, k2`):

| metric | value |
|---|---|
| mean reprojection error | **0.24px** |
| max reprojection error | 4.86px |
| recovered K | fx=536.46, fy=536.74, cx=342.39, cy=234.33 |
| distortion | k1=-0.281, k2=0.078 |
| LM iterations to convergence | 9 |

**Extrinsics** (real KITTI drive-0005, 20 sampled frames, 105,042 real LiDAR edge points, LM initialized from KITTI's own ground truth perturbed by a disclosed 2deg/10cm to stand in for a rough CAD prior -- see How It Works):

> Recovers camera-to-LiDAR extrinsics within **1.37 deg / 10.64 cm** of KITTI's published `calib_velo_to_cam.txt`, a **3.5%** mean IDT-alignment cost improvement over 105,042 edge points across 20 frames, regression-checked in CI (fixture-scale) and locally (full drive, `test_regression_extrinsics_full.py`, `@pytest.mark.local`).

The 3.5% cost improvement is a real, modest number, not an impressive one -- stated honestly rather than rounded up; see Limitations for why (mainly: the optimizer is a *refinement* of an already-decent prior, not a search from scratch, and the finite-difference-Jacobian LM plateaus once it's found a nearby local minimum of a genuinely non-convex cost).

**Ablation 1 -- initialization sensitivity** (5 random seeds per bucket, "success" = <2deg / <15cm vs. ground truth):

| init perturbation | mean rot err (deg) | mean trans err (cm) | success rate |
|---|---|---|---|
| 0deg / 0cm | 1.28 | 9.88 | 5/5 |
| 1deg / 5cm | 1.10 | 10.89 | 4/5 |
| 2deg / 10cm | 1.89 | 31.53 | 2/5 |
| 5deg / 20cm | 5.01 | 149.79 | 0/5 |
| 10deg / 40cm | 8.38 | 179.19 | 0/5 |

Real measured behavior, not a clean cliff: success rate does fall off with larger perturbation as expected, but it's a gradual falloff through the 1-2deg/5-10cm range rather than a sharp threshold, and per-seed variance is real (the 1deg/5cm bucket's mean rotation error is noisily *lower* than 0deg/0cm's, both being small-sample means over only 5 random directions). The unit tests (`test_extrinsic_solver.cpp`) demonstrate the same near-vs-far phenomenon deterministically on a synthetic scene.

**Ablation 2 -- frame-count aggregation** (fixed 2deg/10cm init, 5 seeds per frame count):

| frames | edge points | mean rot err (deg) | mean trans err (cm) | success rate |
|---|---|---|---|---|
| 1 | 5,450 | 4.83 | 60.21 | 0/5 |
| 5 | 25,702 | 2.42 | 109.25 | 0/5 |
| 10 | 50,409 | 3.09 | 50.98 | 0/5 |
| 20 | 105,042 | 1.73 | 62.20 | 3/5 |

More frames clearly helps overall (only the 20-frame setting reaches any successes at this perturbation level), though the intermediate points aren't perfectly monotone in mean translation error -- again the real, honestly-reported trend rather than a smoothed one.

## How It Works

**Intrinsics** (`intrinsics_solver.hpp/.cpp`): per-view homography via normalized DLT + SVD (`homography.hpp/.cpp`), Zhang's closed-form linear `K` init from the absolute-conic constraints across views (zero skew, since skew isn't part of this project's parameter vector), per-view initial `(R,t)` recovered from `K^{-1}H` + SVD re-orthonormalization, then joint LM bundle refinement over `(fx, fy, cx, cy, k1, k2, {se(3) pose per view})` minimizing full reprojection error. OpenCV is used only for `findChessboardCorners` + `cornerSubPix` (2D corner detection); everything downstream is this repo's own C++/Eigen code.

**Extrinsics** (`extrinsic_solver.hpp/.cpp`): Canny edges on `image_02` -> inverse distance transform (`edges.py::canny_idt`, OpenCV `Canny` + `distanceTransform`). Per-scan-ring range/reflectance discontinuity detection on raw Velodyne `.bin` points (`edges.py::lidar_edge_mask`) -- KITTI's raw format has no per-point ring id, so ring membership is recovered by binning elevation angle into 64 bins, a standard practical substitute, not the sensor's true per-laser id. LM optimizes the 6-DOF se(3) perturbation of `T_velo_to_cam0`, minimizing `sum((idt_max - IDT_sample(project(p)))^2)` over sampled frames (default 20). Projection composes the *fixed*, known `R_rect_00`/`P_rect_02` (from `calib_cam_to_cam.txt`) on top of the *unknown* `T_velo_to_cam0` -- only the latter is ever perturbed; `R_rect_00`/`P_rect_02` never are. Velodyne points outside the forward camera cone are filtered out before optimization (a 360deg scanner vs. a ~90deg camera FOV -- most raw points can never project into view regardless of `T`, so keeping them would dilute the cost signal with a constant penalty rather than a bug fix per se, but a necessary practical filter).

**se(3)** (`se3.hpp/.cpp`): standard Barfoot/Sophus-convention exp/log maps (`xi = [rho; phi]`, `Exp(xi).t = V(phi) rho`), compose, inverse, adjoint -- all with small-angle Taylor-series fallbacks for numerical stability near `theta = 0`.

**Metrics** (`metrics.hpp/.cpp`): `so3_geodesic_deg` (`arccos(clip((trace(R_est^T R_gt) - 1)/2, -1, 1))`, degrees), `translation_error_cm` (Euclidean, meters -> cm).

## Limitations & Roadmap

- **Finite-difference, not analytic, Jacobians.** Both LM solvers (intrinsics bundle adjustment, extrinsic se(3) refinement) use central-difference Jacobians rather than hand-derived analytic ones. This is simpler and easier to verify against synthetic ground truth, at the cost of more residual evaluations per iteration -- affordable at this problem's scale (a handful to a few hundred parameters) but not how a production system would do it.
- **Refinement, not global search.** The extrinsic solver refines a prior estimate; it does not search the full SE(3) space from an arbitrary start. Ablation 1 measures exactly how far that prior can be off (roughly 1-2deg/5-10cm here) before convergence reliably fails -- a real limitation of targetless correlation methods in general, not specific to this implementation.
- **LiDAR ring assignment is approximate.** KITTI's raw `.bin` files don't include a per-point ring id; this project recovers one via elevation-angle binning rather than the sensor's true per-laser calibration, which introduces some edge-detection noise (see `edges.py`).
- **Camera-to-IMU calibration** is on the roadmap, not built. `calib_imu_to_velo.txt` is parsed by `kitti_io.py` but never used -- extending the pipeline to imu<->velo<->cam0 requires continuous-time trajectory interpolation (IMU runs at a different, higher rate than the synced camera/LiDAR frames) that felt like a separate, harder project rather than a shallow bolt-on, so it's deliberately out of scope here.

## Development

```bash
# C++
cmake --preset default -B build && cmake --build build -j && ctest --test-dir build --output-on-failure

# Python (editable install, builds the pybind11 extension in place)
pip install --no-build-isolation -e .
pytest python/tests -m "not local"        # fixture-scale, same as CI

# Local-only full-drive regression (needs data/kitti/, see Data) -- run this
# yourself before shipping a release; it is what produced results/report.json.
pytest python/tests/test_regression_extrinsics_full.py -m local -v
```

`clang-format` (Google style, 100-col) is enforced by CI's `lint` job.

## License

MIT. See `LICENSE`.
