# Source-local physical floor continuity

Paired **terminal replay**, not a new live Gazebo trial. Estimation sees only
capture-time calibrated RGB-D, the rover's local camera poses and immutable raw
floor IDs within its own session. Tests use three saved drives in the **same**
maze with one named continuous parquet floor. No cross-rover constraint,
ground-truth pose, object name, or score enters the repair.

## What changed

Two sufficiently different real views must each measure one connected floor
patch that touches areas unique to two earlier raw footprints. Contact must be
distributed in two dimensions. A common swatch, a straight shared boundary,
separate currently visible islands, another candidate owner, or stationary
repeats are not a certificate. Raw observations remain intact. Removing the
evidence or discovering a conflicting certified pair withdraws the affected
alias; a chain of two directly proven pairs does not join three endpoints.
The first allocated source ID is canonical while its pair remains proven.
The result denotes a connected physical floor patch, not a room or material.
Gaps finer than the 7.5 cm occupancy test and flush adjacent materials are
not generally distinguishable by this estimator.

## Result on fixed captures

Denominator: different captures from the **same** rover where both already
carry a raw measured floor ID and both judge as the same named surface.
Numerators count capture pairs with the same correct source ID before/after.
The independent judge intersects the depth-checked original floor ownership
mask with Gazebo labels on the same native stride-4 pixels. Each owner needs
at least 50% known pixels, six known samples and 70% known-label agreement.
All raw-owned masks in these three cohorts met this criterion. Captures without
raw ownership are not in the denominator: this is ID continuity, not detection,
segmentation IoU or cross-rover recall.

| Nov 29 run | Retained captures | Rover A: raw → repaired / eligible | Rover B: raw → repaired / eligible | Added direct source-local pairs |
|---|---:|---:|---:|---|
| 12:12:48 | 97 | 433 → 433 / 1035 | 452 → 452 / 861 | none |
| 12:40:43 | 111 | 460 → 460 / 1431 | 366 → 372 / 1128 | B 3↔4 (captures 134, 177) |
| 13:59:30 | 106 | 708 → 1176 / 1176 | 635 → 705 / 1275 | A 1↔2 (83, 181); B 2↔3 (197, 206) |

All six bridge captures judged as parquet; all 46,167 judgeable bridge samples
were parquet. The improvement was 544 correct **capture-pair** associations
across the three recordings, not 544 different objects. On the last drive B
3↔5 was still not proven. Both A and B observing the same floor in ground truth
is not permission to assert a cross-rover link. This experiment did not
challenge the predictor with two separately annotated, neighboring floors,
so it cannot establish general false-merge precision in that setting.

For comparison the evaluator also reports scores on **only sparse stored
3-D support** with conservative four-neighbor reprojection. Many real floor
captures are unjudged on this grid; the newest drive gains 98 judged capture
pairs on A and none on B under that denominator. Do not combine these metrics.
Typical three-drive cache timings on the development Mac: roughly 0.8–1.2 s
for a cold 96–110-frame fold; 17–20 ms to append the last capture; 10–12 ms
for a warm recheck. No RGB or depth buffers are retained by this cache.

From the workspace root, with the project's Python environment active:

```sh
python3 simulation/gazebo/probes/score_floor_equivalence.py \
  simulation/gazebo/.runtime/20261129-121248-18003 \
  simulation/gazebo/.runtime/20261129-124043-21109 \
  simulation/gazebo/.runtime/20261129-135930-25713
```

Output includes individual witness and seed capture IDs, exclusive contact
counts, raw/canonical track counts, named truth labels and per-run timings.
