# E25 · Causal motion and per-drive depth calibration

## Clock and allowed observations

Fresh replay from the six released **raw E17 sensor archives** at 6 Hz.
No E17–24 estimator outputs, old feature caches, motion files or reference
trajectories enter motion estimation. Camera intrinsics and rigid rig
extrinsics are fixed instrument data. As in E17, take the earliest exact
RGB-D pair in each sensor-time bin. This experiment assumes header-time
delivery in order. It does not simulate recorder jitter, dropped packets,
compute deadlines or radio latency.

The observation at image time t is released once a right IMU bracket
is available and a wheel reading brackets that IMU reading. Report the
wheel sample time plus a 256 ns guard for timestamps stored as float64
nanoseconds. Do not extrapolate motion; fail if the required bracket is
over 250 ms late. No later image is used. Interleave drives by elapsed
release time relative to that drive's first covered image timestamp,
not their unrelated epoch times.

## Motion control

* Use the signed relative displacement between adjacent wheel poses,
  projecting the step onto the wheel's own forward direction. Neither
  the absolute wheel origin nor its heading becomes a map pose. This
  replaces the retrospective twist-delay fit; the reported twist is
  still used for quiet detection and the gravity correction.
* Integrate optical IMU rotation. Estimate gyro bias from past runs with
  both speed and turn below 0.005 in magnitude, gyro norm below 0.04
  rad/s and specific force within 0.6 m/s² of 9.81. A quiet run contributes
  only after one second; apply the running mean only to subsequent steps.
* Level the arbitrary IMU frame with the first accelerometer reading.
  Use the trailing 3 s of transported acceleration, subtracting change in
  wheel velocity, to estimate gravity. At startup (<0.25 s) use instantaneous
  acceleration. Integrate signed travel along the horizontal camera forward
  direction; interpolate position and rotate by SLERP to paired image times.
* Output the nominal camera pose as a control. This is not the previous
  noncausal wheel + IMU trajectory, so calibration gains must be compared
  to this control, not attributed to E24 differences alone.

## Local calibration

Re-extract depth-supported SIFT corners in views sampled using the nominal
camera motion (first view, ≥2.5 m translation or ≥25° direction change).
Use the E23 reciprocal descriptor and ray/point test on consecutive
nonempty sampled views, evaluating both choices of which point supplies
depth. For each direction use a running median of accepted pair estimates
after at least ten, identity before that. Average the two directions.
The updated scale applies to the **next** image-to-image body displacement.
Neither past positions, depth rays, orientation nor the mounting offset
are rescaled. Project current corners with the displacement already
accumulated at their own capture. No future scale enters previous frames.

The two-pass array implementation is an offline replay of this dependency
order. Prefix truncation independently recomputes nominal and corrected
motion, active scale, sampler, descriptors, 3D points and release clocks
after truncating all three streams at the middle image's release. Comparison
uses exact array equality, not tolerance. It checks prefix invariance at
these cuts, not performance or a proof for arbitrary recordings.

## Motion record

32,840 exact image pairs available; 32,835 bracketed (five leading pairs
not used), 2,604 sampled views, 398,597 local corners. Pooled header-time
delay: median 11.304 ms, p95 20.322 ms, maximum 31.675 ms. Not compute
latency. The last scale is the multiplier on the final increment, not a
post-hoc fit applied to the whole trajectory.

| Drive | Images | Sampled | Near/far valid pairs | First change (s) | Last scale |
| --- | ---: | ---: | ---: | ---: | ---: |
| acl_jackal | 6956 | 551 | 71 / 85 | 109.7 | 0.9210 |
| acl_jackal2 | 4331 | 317 | 37 / 46 | 158.0 | 0.9368 |
| sparkal1 | 6319 | 499 | 69 / 98 | 164.2 | 0.9415 |
| sparkal2 | 6718 | 553 | 80 / 114 | 170.5 | 0.9292 |
| hathor | 5186 | 432 | 96 / 112 | 179.5 | 0.9431 |
| thoth | 3325 | 252 | 50 / 75 | 68.0 | 0.9200 |

All six midpoint replays passed exact equality for 16,416 released frames,
1,376 sampled views and 218,915 descriptor rows. This checks camera motion,
clock order, calibration history and local features; it does not check the
downstream retrieval or matching stages. Fourteen motion/scale tests passed.

## Reproduce

Use the [E22 Python environment](../object-guided-kimera-diagnostic-20261216/README.md)
and an empty job containing only the sealed six-drive E17 raw sensor
directory at `$JOB/raw` (or a link to it).

```sh
p=simulation/gazebo/probes
python3 "$p/graph_motion25.py" "$JOB" --workers 6
python3 "$p/graph_motion25.py" "$JOB" --audit --workers 2
python3 -m unittest test_graph_motion25 test_graph_scale23
```

Files: `nominal/<name>.npz` contains raw camera motion and sensor clocks;
`motion/<name>.npz` also contains the calibrated motion and per-increment
scale. The first run separately generated nominal archives before the
SIFT pass. The `--resume-nominal` path recomputes these from scratch and
rejects any changed element before writing results. `corners/<name>.npz`
contains the newly extracted descriptors, both 3D projections and their
zero-based frame indices. Access by frame index only as those images are
released. The aggregate statistics above are not estimator inputs.
