# E21 · Six-drive Kimera Outdoor trajectory baseline

This completes the record of the **Outdoor** diagnostics started before
the pause. No Tunnel or Hybrid drives, single-drive loop detector, timed
Table II replay or full ROMAN run. These are not published-system scores.

Use the E20 global DINO order. Combine the two confirmation streams, then
keep the first transform per unordered centre pair, discarding repeats
(including the reciprocal direction). 290 completed proofs, 21 directions,
11 of 15 drive pairs, 135 transform factors. First connecting proof initializes
each drive. All six full E17 streams are wheel + IMU; they do not use the
two supplied VIO prefixes from E16. No intra-drive loop closures.

600 gravity-level nodes, 594 relative-motion factors, Pose3, high-weight
first node prior, LM ≤200 iterations. Fixed diagonal sigmas in translation
and rotation: 0.10 m / 0.5° per local step; 1 m / 2° per cross factor,
Huber 1.345 on the latter. One SE(3) alignment per group, no scale.
Nearest reference within 100 ms. Dense correction interpolation keeps
the motion between centres. Dense samples overlap the sparse sample and
are not an independent trial. See [trajectory.json](trajectory.json).

| Method | Sparse (598) | Dense (32,351) |
| --- | ---: | ---: |
| Sensor-only tree | 12.5264 | 11.8784 |
| First proof per direction + PGO | 11.9795 | 11.2714 |
| E19 + PGO · 81 loops | 11.8136 | 11.1229 |
| E20 + PGO · 135 loops | 11.8414 | 11.1384 |
| Change E20 anchor to last drive | 11.8414 | 11.1384 |

All errors in metres, trajectory position RMSE. The inferred two-drive
subset acl_jackal2 + sparkal1 has 15 factors, 7.9587 m over 192 centres
and 7.8864 m over 10,468 camera times. E19 alone does not connect it.
Four of 15 drive pairs have no direct E20 proof. A disconnected pair
has no joint trajectory score, not a zero error.

Reproduce both Outdoor aggregates with the E17–20 caches, evo and GTSAM;
see the [E22 instructions](../object-guided-kimera-diagnostic-20261216/README.md).
The [place test](PLACE.md) is a separate metric.
