# E24 · Local sensor reconstruction

## Fixed before measuring registration

Use the six complete E17 Outdoor drives and E23's **full symmetric**
estimator. This uses all frames, so it is offline and noncausal.
Calibrate each drive separately: adjacent sampled views with metric
depth, first anchoring the near point and then the far point. Average
the two medians. Keep the ratio gates, spatial checks and minimum count
from [E23](../object-guided-kimera-diagnostic-20261216/SCALE.md).
No E23 score or fitted reference trajectory is read.

* Reuse the validated E18 calibration anchor cache, not any cross-drive
  correspondences. The cache's local camera-centre positions are still
  in nominal wheel coordinates, as required to estimate the correction.
* Regenerate nominal body motion from the sealed wheel + IMU archive and
  require bitwise agreement with E17. Scale only the body displacement
  from its first pose. Add that same positional correction to the camera:
  its physical mounting offset, orientation, the images and depths do not
  change.
* Register all original depth images, detect local uprights and cluster their
  tracks again using the corrected poses. No reuse of an old track packet.
* Primary **fixed** timestamps: independently regenerate E17's original
  selections from uncorrected motion and require identical indices,
  timestamps, intrinsics and RGB-D file checksums. This keeps the old
  denominator for a paired comparison.
* **Natural** timestamps: apply the original strict >10 m chord or >50 s
  rule to corrected motion. This changes which cameras are compared.
  Use the dense clocks to compare path errors between schedules. Do not
  subtract the resulting match counts as if the two sets were paired.
* Within E24 the two schedules share the same full corrected pose stream,
  track packets and any identical stored RGB-D captures through hard links.
  Their centre lists and submaps are separate. A common motion or stream
  checksum does not imply the same centre cohort: check the schedules and
  centre keys too.

## Reproduction

Use an empty output folder on a filesystem that supports hard links.
`$JOB` is the E17 job and `$ANCHORS` is its E18 scene cache. See the
[E22 environment](../object-guided-kimera-diagnostic-20261216/README.md).

```sh
p=simulation/gazebo/probes
python3 "$p/graph_local24.py" "$JOB" "$ANCHORS" "$E24" --workers 6
python3 "$p/graph_local24.py" "$JOB" "$ANCHORS" "$E24" --verify
python3 -m unittest test_graph_local24 test_graph_scale23
```

The check re-estimates ratios from the original observations, tests
both schedules and all corrected poses against them, and audits each
centre's stored files and both track packets. Run the first command in
another empty folder for a full recomputation from raw inputs.
