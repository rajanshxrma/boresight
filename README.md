# boresight

Boresight solves checkerboard camera intrinsics and refines a LiDAR-to-camera transform from synchronized street scenes. The calibration solvers use C++17 and Eigen, with Python bindings and OpenCV for image features.

## LiDAR-to-camera alignment on KITTI

![Red projected LiDAR edge points over yellow camera edges on KITTI frame 0000000000](results/qualitative/extrinsics_0000000000.png)

The overlay shows the fitted transform on one frame of KITTI drive 0005. The starting transform was KITTI's published calibration perturbed by 2° and 10 cm. Across 20 frames and 105,042 LiDAR edge points, the fit reduced image-edge alignment cost by 3.47% and ended 1.37° and 10.64 cm from the published transform. Translation error grew slightly despite the lower alignment cost. [Extrinsics report](results/report.json)

The edge-alignment method follows Levinson and Thrun (RSS 2013). The [feature extractor](python/boresight/edges.py) builds an inverse distance transform from Canny edges and finds range and reflectance discontinuities in the LiDAR scan. It approximates scan rings by binning point elevation. The [extrinsics solver](src/extrinsic_solver.cpp) uses Levenberg–Marquardt with finite-difference Jacobians to align projected LiDAR edges to the image. It varies the six parameters of the LiDAR-to-camera transform while holding the supplied camera rectification and projection fixed.

### How close does the starting transform need to be?

Success in the recorded sweep required both rotation error below 2° and translation error below 15 cm. With 20 frames and five trials per setting, success fell from 5/5 at the published calibration to 4/5 at 1°/5 cm, 2/5 at 2°/10 cm, and 0/5 at both 5°/20 cm and 10°/40 cm. In a separate frame-count sweep at 2°/10 cm, one, five, and ten frames each yielded 0/5 successes, and 20 frames yielded 3/5. A close starting pose and multiple frames help, but even the published pose can drift under the edge-based objective. [Ablation report](results/ablation_report.json)

## Calibrate intrinsics from checkerboards

The [intrinsics solver](src/intrinsics_solver.cpp) estimates per-view homographies, initializes the camera matrix with Zhang's method, and jointly refines focal lengths, principal point, two radial distortion coefficients, and board poses. OpenCV detects the corners. The 13 bundled 9×6-corner photographs produce a mean reprojection error of 0.24 px and a maximum of 4.86 px. [Intrinsics report](results/intrinsics_report.json) · [OpenCV sample source](https://github.com/opencv/opencv/tree/4.x/samples/data)

```bash
pip install .
python -m boresight.intrinsics
```

## Reproduce the KITTI runs

Place the synced and rectified KITTI drive `2011_09_26_drive_0005_sync` under `data/kitti/2011_09_26/`, with its `image_02/data/` and `velodyne_points/data/` directories. Put `calib_cam_to_cam.txt`, `calib_velo_to_cam.txt`, and `calib_imu_to_velo.txt` in the date directory alongside the drive. The recorded run used a public mirror and retained approximately 414 MB for all 154 frames. [KITTI mirror](https://github.com/Deepak3994/Kitti-Dataset) · [Expected layout](python/boresight/kitti_io.py)

```bash
python -m boresight.extrinsics --kitti-root data/kitti
python -m boresight.ablation --kitti-root data/kitti
```

## Build and check the solvers

Install a C++17 compiler, CMake 3.25 or newer, and Eigen3. The C++ test build fetches GoogleTest. The Python package requires Python 3.9 or newer. The six-frame KITTI fixture supports the Python tests from a fresh checkout.

```bash
cmake --preset default -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
pip install .
pip install -r python/requirements-ci.txt
pytest python/tests -m "not local"
```

With the full drive in place, run `pytest python/tests/test_regression_extrinsics_full.py -m local -v` for the full-drive regression. [CI](.github/workflows/ci.yml)

Found this useful? A star helps other people find the project.

[MIT license](LICENSE)
