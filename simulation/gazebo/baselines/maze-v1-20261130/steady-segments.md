# Do local segment names change while looking at the same scene?

Yes, sometimes. This test distinguishes three things: the measured 3-D segment name, the eSAM silhouette, and the coloring of that silhouette in the Segment IDs camera view. None is a cross-rover entity ID.

### Recorded native segment IDs (no model rerun)

For consecutive retained captures of the same rover and session, require camera motion ≤2 cm and ≤1°, separation ≤30 s and matching intrinsics. Pair sparse points using calibrated reciprocal 3-D nearest neighbors (≤2.5 cm, ≤3 px reprojection, ≤2 cm in depth, ≤24 levels in each color channel). Check each original return against its capture depth. Segment IDs are never used to find the matching points.

| Recording(s) | Near-stationary frame pairs | Pairs with any recorded name change | Changed names / compared point pairs |
| --- | ---: | ---: | ---: |
| Physical rovers, Nov 20 15:30 and 16:06 UTC | 167 | 106 | 283 / 24,004 (1.18%) |
| Gazebo Nov 29 13:59 route | 26 | 3 | 20 / 35,364 (0.057%) |
| Gazebo Nov 30 11:28 atrium-return route | 33 | 1 | 2 / 36,792 (0.005%) |

This checks only surviving, visible support from retained keyframes: about 13% of the sampled points from the eligible physical pairs could be paired. It is not a per-video-frame, per-object, or per-pixel accuracy score. These runs differ in age, sensor, course and sampling density; they are not a controlled real-versus-sim comparison. There is no physical object ground truth here.

### Real eSAM masks, physical replay

Before scoring, take the first and last eligible consecutive pair in each rover session of the same two physical recordings: eight frame pairs. Rerun the current CPU eSAM with the saved inference settings on their original RGB. Compare masks in capture coordinates on reprojected depth- and color-consistent grid pixels, not by proposal list index. Count masks with ≥12 valid grid points: **69 of 71 earlier silhouettes** had a mutual best match with IoU ≥0.75 in the next capture; 72 later silhouettes qualified. So contours and splits can still change even in a largely static view. The original full per-tick eSAM outputs are not in these recordings.

Two controlled probes then use the restored masks, real depth, and the archived subset of local segment samples:

- **Mixed-mask display:** withhold one third of current samples on an 8 px spatial checkerboard. Score only corresponding points withheld in *both* views with the same native ID. The old whole-mask display painted 374 of 388 test pairs in both views; 323 of those 374 agreed with the native ID twice, and one flipped name. Keeping the measured surfaces separate painted 292 of 388; 281 of 292 agreed twice, and none flipped. That's **86.4% → 96.2% agreement where painted**, at the cost of **96.4% → 75.3% coverage**. An unpainted pair is not a success. On the non-withheld replay, all 1,147 stable native anchors retained their own label in both views under the new display, as intended by construction.
- **Fragment ownership:** split current eSAM masks into vertical thirds and remove all current ownership votes (not depth). Retain test pieces having at least eight archived owner samples and ≥90% agreement on the reference name. On 127 such fragments, the original tracker named 6 correctly; the conservative measured-fragment check named 10. Neither named a fragment incorrectly against the withheld reference; the rest abstained. This is a deliberate split/dropout stress test, **not** an estimate of live recall or semantic accuracy.

### Behavior now

The local Segment IDs overlay no longer colors an entire mixed silhouette with a single dominant neighbor. It preserves direct current anchors and only expands locally within the same current silhouette. Unmeasured regions of ambiguous masks stay unknown. This change does not alter saved geometry, entity naming, or the Shared IDs display.

The mapper now also remembers up to 160 measured depth/pixel samples per recent well-supported segment. If a new, smaller silhouette loses its owner votes, it can retain the name only if its footprint remeasures a unique, compatible, still-live owner from the preceding committed capture. Weak, ambiguous, stale or depth-contradicting matches do not use this recovery. No screen pixels are carried forward. Set the ROS parameter `segment_measured_fragment_recovery:=false` to disable the tracker change for A/B tests. The next live comparison should archive the native segment raster and score name retention **and coverage** on independent densely labeled objects.

### Reproduce from the repository root

Use the project's ROS/PyTorch Python environment with the existing EfficientSAM weights. Neither probe connects to ROS, starts Gazebo, writes to the recording, or needs the rovers online.

```sh
recordings=crossmaps_dino_experimental/.runtime/collaboration
probes=simulation/gazebo/probes
for run in 20261120T153014Z-aea63a 20261120T160631Z-74ba1f; do
  python3 "$probes/score_steady_segments.py" "$recordings/$run"
  python3 "$probes/replay_steady_masks.py" "$recordings/$run"
done
for run in 20261129-135930-25713 20261130-112831-46640; do
  python3 "$probes/score_steady_segments.py" "$recordings/benchmark-$run" \
    --cutoff "simulation/gazebo/.runtime/$run/probe-keyframe-truth.json"
done
```
