# E22 · Is it the transforms, their locations, or local motion?

Frozen design, 16 Dec 2026. Reuse E21 Outdoor. No new training, sensor
processing, live policy or tuning using the labels. The six-drive primary
outcome is pooled rigid trajectory RMSE (m) at matched graph centres;
all matched colour times and the isolated acl_jackal2 + sparkal1 pair
are sensitivities. The latter is an inferred pairing, not an official score.

1. Reproduce E21 before any new analysis. Freeze the sensor-only spanning
   tree, factors, odometry, solver weights and reference association. Replace
   only the relative transforms of the 135 distinct loops with labelled
   gravity-level poses at the very same timestamps. Never extrapolate.
2. Diagnostic only: allocate the same number of reference loops to spread
   their endpoints along the paths, within the same linked drive pairs.
   Compare random sampling on the same pool. Separately add 30 and 60
   spread-out reference loops, then complete every eligible overlap.
   Keep the E21 initialization even when relocating edges. Coverage is
   distance along measured motion, not Euclidean proximity.
3. Check what remains under the strongest coverage control, including
   horizontal and vertical contributions and the distance to a loop. A
   dense, spatially distributed reference graph is not a bound on attainable
   ATE. Each counterfactual is a sensitivity, not a sensor result.
4. Only then score three label-blind probes: factor selection (including
   evidence reuse and graph uncertainty); disambiguation using another
   observation; and pose-guided retrieval of fresh evidence. Keep their
   distinct budgets, decision units, nulls and failure cases separate.
   Do not infer joint effects by adding their counts.

## Results

The E21 full output reproduced exactly. All 135 links were bracketed;
1 m / 5° passed for 135/135. Direct relative errors: 0.442 m / 0.776°
RMSE. This is **not** the trajectory error. Use gravity-level body
positions at the capture times (interpolated reference, 595 of 600
centres), not the separate nearest-time 100 ms ATE matcher (598/600).

| Six drives · fixed original initialization | Factors | Endpoints | Mean gap (m) | Sparse (m) | Dense (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| E21 measured | 135 | 158 | 70.33 | 11.841 | 11.138 |
| Reference at identical sites | 135 | 158 | 70.33 | 11.632 | 10.925 |
| Same drive-pair quotas, redistributed | 135 | 236 | 22.74 | 11.475 | 10.776 |
| Same sites + 30 | 165 | 214 | 23.52 | 11.626 | 10.926 |
| Same sites + 60 | 195 | 272 | 21.59 | 11.645 | 10.945 |
| Union with every eligible pair | 537 | 356 | 20.16 | 11.585 | 10.884 |

Gap = along-drive distance to the nearest loop endpoint, averaged over
scored centres. The greedy rule maximizes total gap reduction at each
step. The quota control samples from the same union at seeds 0–9;
range 11.543–11.685 m sparse. Eligibility is the E17 10 m + footprint
test, **not** a limit on the blind search. The 135 include 15 outside
that set, so union = 522 + 15. It connects 14 direct pairs, not 11.
Changing edge locations also changes how much the fixed solver trusts
local motion relative to loops. This is not a theoretical lower bound.

In E21 sparse error, horizontal RMSE is 11.81 m, vertical 0.85 m.
278 of 598 centres are over 50 path metres from a loop and have
13.71 m RMSE vs 8.51 m at endpoints. Those subgroups change with
coverage. On the isolated two-drive control sparse RMSE moved from
7.959 to 8.004 m with perfect measurements, 7.934 m redistributed,
7.876 m for all 38. Accurate registration alone does not straighten
these trajectories. [Oracle counters](oracle.json).

## Sensor-only decisions

* [Selection](SELECTION.md): downweighting reused observations cut
  duplication, not reliably trajectory error. Support alone had the
  lowest error at the tested factor caps but dropped direct links.
* [Rivals](RIVALS.md): in most contests neither option was correct.
  Reject maximum disagreement as a scheduling default.
* [Retroactive search](RETRO.md): use the graph for *ranking*, not
  independent proof. Twelve correct additional factors at 600 checks,
  but ten reused exposures and no new drive pair was connected.
* [Request allocation](REQUEST.md): separate equal-count check of graph
  information when choosing requests, not a radio measurement.
* [E23](SCALE.md): subsequent exploratory local calibration. No oracle
  output was an input to any sensor run. Reference-side diagnosis
  motivated the question, so these are development scores.

## Reproduce

From repository root, use the E17–20 sensor caches and Python environment
with NumPy, OpenCV, SciPy, rosbags, GTSAM and evo. Add the tests, probes,
simulation/gazebo and crossmaps_dino_experimental to PYTHONPATH as in
the E20 replay. Use single-thread BLAS. JOB is the sealed E17 root, FLAGS
contains E18 views/parts/texture, E19 the flat archive, STRUCTURE, DEPTH
and NEIGHBOURS the respective NPZ paths, E20 holds near/street/corners,
ANCHORS is the E18 local scene cache, LABELS holds six WXYZ CSV files.
Study reports contain digests, not private recordings. Run --check against
the stored results or --out to new paths. Do not mix existing cache runs.

```sh
p=simulation/gazebo/probes
b=simulation/gazebo/baselines/object-guided-kimera-diagnostic-20261216
t=simulation/gazebo/baselines/object-guided-kimera-tables-20261216
set -- "$JOB" "$FLAGS" "$E19" "$STRUCTURE" "$NEIGHBOURS"
python3 "$p/graph_place21.py" "$@" "$DEPTH" "$E20" "$LABELS" --check "$t/place.json"
set -- "$@" "$E20" "$LABELS"
python3 "$p/graph_trajectory21.py" "$@" --check "$t/trajectory.json"
set -- "$@" "$t/trajectory.json"
python3 "$p/graph_oracle22.py" "$@" --check "$b/oracle.json"
python3 "$p/graph_scale23.py" "$@" "$ANCHORS" --check "$b/scale.json"
python3 "$p/graph_bearing23.py" "$@" "$ANCHORS" --check "$b/bearing.json"
python3 "$p/graph_temporal23.py" "$@" "$ANCHORS" --check "$b/temporal.json"
python3 -m unittest test_graph_place21 test_graph_oracle22 test_graph_scale23
```

See the individual E22 reports for their own checks. E21 [motion
protocol](../object-guided-kimera-tables-20261216/TRAJECTORY.md) and
[place protocol](../object-guided-kimera-tables-20261216/PLACE.md)
are distinct from the registration test.
