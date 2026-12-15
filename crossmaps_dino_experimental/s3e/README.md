# Replay S3E with the collaborative CrossMaps backend

The full-bag workspace uses Alpha, Bob and Carol, mapped to rover_a, rover_b and rover_c. The standalone two-rover example below uses Alpha and Bob. Each robot runs independent RTAB-Map stereo odometry and SLAM on acquisition-stamped frames at offline processing speed. Both CrossMaps runs consume the same frozen rectified left images, stereo-derived metric depth, rectified intrinsics and online map-frame camera poses. The semantic arm adds a MobileCLIP-S1 global image descriptor for candidate retrieval. The existing geometric verification and graph acceptance configuration applies to both arms.

## Dataset and environment

Use the [Square 1 directory](https://huggingface.co/datasets/PengYu-Team/S3E/tree/main/S3Ev1/S3E_Square_1) and the [v1 calibration files](https://huggingface.co/datasets/PengYu-Team/S3E/tree/main/S3Ev1/Calibration). Download the DB3, alpha_gt.txt, bob_gt.txt, alpha.yaml and bob.yaml to a volume with room for the 19.1 GB bag, extracted PNGs, two RTAB-Map databases and CrossMaps evidence. Timestamps in the reference files are seconds. The v1 Laboratory 1 release contains only two reference rows per robot. Use it for replay or endpoint experiments only.

On a ROS 2 workstation source the ROS environment providing rclpy and sensor_msgs. Install RTAB-Map development libraries with their CMake configuration, OpenCV development headers, CMake and a C++17 compiler. The Python environment needs NumPy, OpenCV, SciPy and Matplotlib. The semantic run additionally uses torch, Pillow, open_clip_torch with MobileCLIP-S1 support, its timm dependency and the datacompdr weights. The first model load can download weights. Run the following from crossmaps_dino_experimental.

```bash
cmake -S s3e -B /tmp/s3e-build
cmake --build /tmp/s3e-build --target s3e_frontend
s3e/benchmark.sh /data/S3E_Square_1.db3 /data/Calibration \
    /tmp/s3e-build/s3e_frontend /data/references.json /data/square1-run 30
```

The reference JSON maps each alias to an object with a `path` to its GT text file and `tracked_point_in_rectified_camera_m` set to the calibrated XYZ of the tracked point in the rectified left optical frame. Reference paths are relative to the JSON. Supply the actual camera-to-antenna lever arm for antenna positions. An assumed zero lever arm introduces a position bias. Square 1 Alpha has identity quaternions throughout the inspected samples. The scorer uses XYZ only. GT is read only after each collaborative run.

## Run stages separately

1. **Prepare the sequence and run the robot frontends.** Run `python s3e/prepare.py BAG CALIBRATION_DIR NEW_CACHE --frontend /tmp/s3e-build/s3e_frontend --offset 0 --duration 30`. The reader uses the published compressed stereo topics, selects a common window by bag time, and pairs by header time (5 ms default). For S3Ev1 it computes rectification from the two raw intrinsics and distortions, RIGHT.R and the millimetre translation in the last column of RIGHT.P. It checks baseline length against Camera.bf / Camera.fx and uses the resulting rectified projection for disparity-to-depth. Inspect a rectified stereo pair for matching vertical coordinates and check a known distance before interpreting accuracy. Counts per source distinguish unmatched frames, insufficient depth and successful RTAB-Map poses. Inspect map.db in RTAB-Map Database Viewer for tracking failures.
2. **Freeze the inputs.** Preserve the cache directory including manifest.json, frames.tsv and poses.tsv. Its pose is the online RTAB-Map correction multiplied by odometry and the base-to-camera transform. The cache manifest is published only after both frontends succeed. Retry a failed preparation in a fresh directory. For a three-rover standalone replay pass `--robots Alpha Bob Carol` to preparation and `--config s3e/three_rovers.json` to the evaluator.
3. **Run CrossMaps and export.** Run `python dataset_e2e.py --manifest CACHE/manifest.json --mode geometry --duration-s 30 --max-frames 10000 --allow-auto-alignment --output NEW_RUN`. Repeat with `--mode semantic`. A separate `full` mode invokes the existing perception stack including its pose guard and requires its configured ROS/model dependencies. Each run writes input IDs and manifest hash, timing records, proposed candidates, first connection events with newly activated edges, final graph, per-keyframe local/world TUM files, and trajectories.json with explicit disconnected rows. Only the world poses of connected keyframes enter shared-map accuracy. A bundle of simultaneously activated edges is reported together.
4. **Score.** Run `python s3e/score.py NEW_RUN /data/references.json --anchor rover_a --max-gap-s 1.5`. Local ATE fits a rigid unit-scale transform for each robot. Shared ATE fits the connected anchor track once and applies the same transform to all robots. Positions are compared at acquisition timestamps with bounded interpolation. Choose a window with motion and turns to constrain alignment. Read metrics.json together with coverage counts and the common-frame trajectory plot. A successful graph connection alone provides no evidence of a correct merge.

The first pipeline check needs neither a bag nor a model. Run `python dataset_e2e.py --synthetic --mode geometry --duration-s 6 --output /tmp/s3e-demo` in a fresh output location, and `python -m pytest -q tests/test_s3e.py`. Synthetic poses exercise the plumbing only.

## Full-bag evaluation workspace

Follow the [three-rover evaluation workflow](review/README.md) to start the workspace, prepare a recording, compare geometry and MobileCLIP, interpret ATE and coverage, and recover an interrupted run.
