# Evaluate CrossMaps on a full S3E recording

Use this workflow to test whether three independently tracked rovers can build an accurate shared map. RTAB-Map estimates a local trajectory for Alpha, Bob and Carol. CrossMaps then runs twice on the same prepared observations, first with geometry retrieval and then with MobileCLIP appearance descriptors added to retrieval. Both runs use the same geometric verification and backend settings.

## Start the workspace

From `crossmaps_dino_experimental`, run the following command with your local paths. A new library starts with the recording catalog. Optionally pass a prepared recording containing `cache/manifest.json` as a positional argument. The library holds downloaded references, extraction checkpoints and prepared inputs. The output directory holds evaluation runs. Use persistent storage for both directories.

```bash
python s3e/review/server.py \
  --library /path/to/s3e-library \
  --output /path/to/review-runs \
  --cli /path/to/rtabmap-kitti_dataset \
  --semantic-python /path/to/mobileclip-env/bin/python \
  --port 8765 --dashboard-port 8766
```

The server Python environment needs the benchmark dependencies, including OpenCV, NumPy, SciPy, Matplotlib, rosbags, APSW and requests. The semantic interpreter also needs the MobileCLIP model dependencies and access to its weights. Preparation needs network access to the S3E source and a working RTAB-Map executable. See the [benchmark setup notes](../README.md).

## Evaluate a recording

1. **Recording.** Open the [evaluation workspace](http://127.0.0.1:8765/), select **Square 1**, and choose **Prepare full recording**. Inspect the sensor topics and per-rover reference counts. Of the 18 catalog recordings, 12 provide stereo inputs for this evaluation. Extraction pairs camera messages by timestamp, rectifies the images and computes metric depth. The stereo progress bar counts extracted pairs. At 100%, per-rover odometry or final cache publication may still be running.
2. **Odometry.** Follow live frame counts from the replay log. Each top-down path appears when RTAB-Map finishes that rover and publishes its pose checkpoint. Once preparation finishes, compare each independently aligned estimate with its timestamp-matched ground truth. Read the matched-pose count alongside the single-agent ATE. Sparse or endpoint-only references can leave a rover unscored.
3. **Collaborative SLAM.** Review the input size and backend capacity, then choose **Run geometry and MobileCLIP**. This starts two sequential runs on the full prepared manifest. Open the [CrossMaps dashboard](http://127.0.0.1:8766/) for rover previews, submaps and inter-robot constraints. During preparation its cards show extraction progress. During evaluation they show the observations and map evidence CrossMaps has received.
4. **Results & history.** Select a saved run to inspect its input count, retained keyframes, connected poses, ground-truth support and shared ATE per rover. Download its configuration, provenance, trajectories and available metrics. Each new paired evaluation gets its own run directories. Older slice runs are labeled **Historical slice**.
5. **Analysis.** Select a matching input and configuration to compare methods on proposals, verified matches, active loops, connected coverage, shared ATE and runtime. Expand a verification category to open a real source/target frame pair. For example, many visual matches followed by few paired depths points to missing depth support at the matched pixels.

## Interpret the scores

| Measure | Alignment and denominator |
|---|---|
| Single-agent translational ATE | Fit a separate rigid, unit-scale transform for each rover using its reference-supported RTAB-Map poses. Report the 3D position RMSE in metres and matched poses out of total odometry poses. |
| Collaborative translational ATE | Fit one rigid transform using the connected reference rover. Apply that same transform to all connected rovers. Each rover's RMSE uses its connected, reference-supported keyframes. A disconnected rover has no shared-frame score. |
| Connected coverage | Connected keyframes divided by retained keyframes for each rover. Compare this with the input count and the run's capacity status. |

The XY plots use equal axis scales. ATE also includes vertical error. Reference association uses acquisition timestamps and a maximum interpolation gap of 1.5 seconds. The generated reference configuration assumes a zero camera-to-reference-sensor offset. A measured antenna offset matters when interpreting small errors.

The offline three-rover benchmark budgets 512 keyframes, up to 512 submaps and 2 GiB of evidence. It divides the keyframe slots among rover sessions and selects evenly spaced observation indices from each, including both endpoints. Geometry and MobileCLIP validate the same full manifest and verify the same scheduled keyframes. This covers the recording at reduced temporal density. Other backend callers retain their original admission rules. A full input can reach a capacity limit before the end of the recording. **Partial coverage** flags those runs. A low RMSE on the remaining connected keyframes can coexist with poor coverage.

## Resume after a failure

Refresh the workspace, select the same recording and use **Retry full recording**. Keep the same library path. The importer reuses indexed stereo pairs and completed per-rover pose checkpoints. A rover interrupted during odometry starts its replay again. Inspect the following paths for the failed stage.

| Location | Contents |
|---|---|
| `LIBRARY/<recording>/windows/full-three/prepare.log` | Preparation attempts and subprocess errors |
| `LIBRARY/<recording>/windows/full-three/tmp-checkpoint/` | In-progress extraction, rover replay logs and completed pose checkpoints |
| `LIBRARY/<recording>/windows/full-three/cache/manifest.json` | Published observations used by both evaluation methods |
| `OUTPUT/pair-<id>-geometry/` and `OUTPUT/pair-<id>-semantic/` | Per-method logs, failure details when applicable, and completed artifacts under `run/` |

Keep the prepared cache with the run archive. Historical failure examples load their images from the matching input manifest. The provenance fingerprint identifies that input.

## Code entry points

- [prepare_window.py](prepare_window.py) and [replay_stereo.py](replay_stereo.py) prepare the three-rover input and run RTAB-Map.
- [server.py](server.py) manages preparation, paired evaluations, history and dashboard updates.
- [dataset_e2e.py](../../dataset_e2e.py) feeds observations into CrossMaps using the [three-rover configuration](../three_rovers.json).
- [score.py](../score.py) implements reference association, rigid alignment and collaborative scoring. [reports.py](reports.py) computes full frontend odometry scores and summarizes archived verification evidence.

## Use the evaluator on a teammate’s branch

Fetch the integration branch and merge it into your own branch based on `experimental/crossmaps-collaborative`. This preserves shared Git ancestry for later evaluator updates.

```bash
git fetch origin
git switch <your-feature-branch>
git merge origin/codex/s3e-evaluator-share
```

Launch the server from that checkout so the benchmark imports that branch’s CrossMaps implementation. To compare branches, use the same completed preparation and give each checkout a separate output directory. Transfer the complete recording directory, including images, manifest and references, keeping its directory layout. Use a single preparation writer per library. Each teammate supplies their local RTAB-Map and MobileCLIP paths.
