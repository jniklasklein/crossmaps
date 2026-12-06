# Simulation evaluation

The simulation launcher enables a separate ground-truth observer. It reads
Gazebo's model poses, not wheel odometry. Truth never enters ROS TF, the camera
adapter, perception, matching, pose guards or graph optimization. The dashboard
shows **Simulation evaluation** only for this simulation or a saved evaluation
report. Physical-rover runs have no truth panel.

## What to measure

| Question | Useful metric | Interpretation |
| --- | --- | --- |
| Does each rover's local pose drift? | Initial-pose-anchored translation/rotation RMSE and relative pose error (RPE) | Local baseline; independent origins are expected. |
| Are the two maps correctly placed? | Cross-rover relative pose error in metres/degrees | Report provisional and confirmed placements separately; unavailable is not zero error. |
| Does optimization improve accuracy? | Local-odometry baseline versus optimized poses, at the same timestamps with the same fixed reference | Not a PGO-disabled counterfactual experiment; both accuracy and internal consistency matter. |
| Are verified closures correct? | Ground-truth transform error and correctness fraction at explicit tolerances | Cross-rover measurements only; this is not detection recall. |
| Are reconstructed surfaces correct and complete? | Surface precision, completeness/recall and F-score at 5/10/20 cm | Requires independently sampled reference surfaces and a common observed-region mask; not yet implemented. |
| How much does the map overlap? | Occupied-voxel IoU at a fixed resolution and origin | Requires a common observed-space mask; unknown space must not count as empty. Not yet implemented. |
| Can rovers reconnect after exploring apart? | Time/distance to first correct alignment, drift since last rendezvous, false merges and recovery time | Requires repeatable moving trials; not established by a parked smoke test. |

Trajectory RMSE and RPE follow the distinction described in the
[TUM benchmark material](https://cvg.cit.tum.de/_media/spezial/bib/sturm12lecturenotes.pdf).
Our initial-pose-anchored error deliberately does **not** fit the whole
trajectory like standard fitted ATE: a continuously refitted alignment could
hide drift. There is no scale fitting. Surface accuracy/completeness/F-score
are described by [ETH3D](https://eth3d.ethz.ch/high_res_multi_view.php?metric=accuracy).
IoU alone is a poor headline metric for a sparse, segmented surface map.

## Scope and limitations of the first implementation

- Truth is associated at retained keyframe **simulation capture timestamps**,
  using bounded interpolation, never arrival time or extrapolation. Optical
  camera truth uses the generated model's declared mount transform.
- Local results are per source session. Shared estimates use a fixed common
  reference; independently fitting each rover would conceal a wrong merge.
- RPE uses consecutive retained keyframes and reports their actual time-interval
  range. It is **not** a fixed-one-second or full-rate odometry benchmark.
- Cross-rover relative errors compare retained capture pairs, which may have
  different capture times. They are not instantaneous live robot separation.
- Optimization comparison is a raw-local-pose baseline versus current optimized
  estimates, not a claim about the change from one individual solver iteration.
- CrossMaps currently verifies cross-rover closures. Single-rover loop closures
  occur in SLAM Toolbox and are not evaluated by this panel.
- Missing/stale truth, insufficient samples and unaligned maps are shown as
  unavailable. Always inspect association coverage and sample counts.
- This measures consistency with simulated geometry. Sensor noise, contact,
  wheel slip and inertias are not calibrated to the physical rover, so simulator
  accuracy is not a real-world accuracy guarantee.

## Reproducible experiments

The [twin-room benchmark](BENCHMARK.md) now implements a separate-start
negative control, first encounter, split exploration and second encounter.
It scores event timing on labeled holds and across the whole trial. The
other designs below are follow-up experiments, not current measurements.

Use the same world, spawn poses, camera settings, sensor profile, random seed
and route in each comparison. Keep independent truth outside the pipeline.

1. **Calibration sanity:** parked rovers, then measured straight motion and a
   turn. Confirm transform conventions, units and capture-time association.
2. **Shared-view initialization:** partial overlap, different viewpoints,
   repeated textures and an intentionally non-overlapping negative case.
3. **Separate exploration:** one initial rendezvous, diverging routes, then a
   return encounter. Plot error versus travelled distance and time since contact.
4. **Sparse rendezvous:** larger multi-room routes with zero, one and several
   encounters. Include failed alignment trials in coverage/results rather than
   evaluating only successful merges.
5. **Closure stress:** revisit with changed heading, occlusion and sensor noise.
   Score false accepted constraints and correction magnitude as well as RMSE.
6. **Paired ablations:** repeat identical seeded routes with PGO disabled/enabled,
   provisional placement disabled/enabled and differing rendezvous frequency.
   Compare identical associated samples; do not compare unlike routes.

True closure recall needs an independent visibility/overlap oracle defining
which pairs *could* match. Full-map surface metrics need a reference sampler
and visibility mask. Those are deliberate next steps, not inferred from a high
retrieval score, low graph residual or a visually pleasing overlay.

## Storage and replay

The truth sidecar overwrites a bounded rolling buffer (300 samples per rover).
The coordinator retains truth associations only for bounded map evidence and
overwrites one latest `evidence/evaluation.json` summary. No unbounded pose log
is created. The summary is included in recording storage accounting, displayed
as recorded rather than live on replay, and cleared with **Rebuild current map**.
Older reports are not imported into a new run.

## Physical instances in the maze

The maze has a simulation-only instance oracle (`object_truth.py`). It renders the
actual static visuals in the **selected run's SDF**, using the retained RGB-D
calibration and independently timestamped Gazebo optical pose. Labels represent
physical objects, not mesh parts: the toolbox body, handle and latches share an
ID; neighbouring books have separate IDs; a tile, wall or floor is structural
background. The detailed maze defines 55 objects. This is an explicit benchmark
ontology, not a claim that only one semantic decomposition is reasonable.

The nearest opaque surface wins the z-buffer. A pixel counts only if the
measured axial depth agrees within **2 cm + 0.5% of measured depth**. Missing
depth, unsupported/occluding geometry (including the other rover when in front
of the modeled scene) and the alpha-cut foliage triangles are not scored;
the plant's opaque pot is scoreable. Background is a separate label, not
an object the system is expected to identify. The oracle never enters the
production detector, assignment logic, graph or motion controller. Other
worlds without an instance ontology are unsupported, not perfect or zero.

There are two different questions:

- **Did the masks see the object?** `probes/segment_coverage.py` calls the
  actual EfficientSAM segmenter twice on identical saved RGB. It tests full
  predicted masks against visible ground-truth silhouettes on a 4-pixel
  stride, ignoring unknown pixels. Targets need at least 400 full-resolution
  equivalent visible pixels. Matches are one-to-one per frame at IoU ≥ 0.50.
- **Did persistent IDs represent the object?** `probes/score_entities.py`
  scores the saved sparse 3-D surface witnesses against independent visible
  labels, then measures retained-view coverage, ID purity/fragmentation and
  shared links. An object can have a good per-image mask but lack enough depth
  support, a persistent ID, or an accepted link. Sparse support is not a
  stored dense mask: do not call those metrics mask IoU.

### Paired segmentation check (2026-11-27 maze)

To test small-object misses without changing evidence thresholds, the
simulator profile keeps the normal 10 × 6 uniform SAM prompt grid and adds
up to 12 points **inside bounded RGB edge regions without a grid point**.
These are hints to the same trained decoder, not detections; masks still
pass the same score, area, stability and redundancy filters and the limit
of 36 masks per image. The encoder runs once. Physical-rover profiles
default to zero additional detail prompts.

On trial `20261127-140316-40803`, one capture per rover nearest the midpoint
of each of the four holds was selected by timestamp, not by its result.
Production-method CPU replay:

| Views | Visible object-views | Grid only, IoU ≥ 0.50 | Grid + detail, IoU ≥ 0.50 |
| --- | ---: | ---: | ---: |
| Rover A, 4 captures | 43 | 18 | 30 |
| Rover B, 4 captures | 47 | 27 | 34 |
| Both | 90 | 45 (50.0%) | 64 (71.1%) |

The biggest change was in the bookcase: 23/59 → 38/59 across its two views.
The two start views were unchanged (3/5). The cost was more proposals
(146 → 203 across eight images). This is a paired result on one maze, not
proof of generalization, better runtime, or a 71% collaborative entity recall.
Run the same probe on the next independently captured route before extending
the setting to hardware:

```sh
python simulation/gazebo/probes/segment_coverage.py \
  simulation/gazebo/.runtime/<run-id> \
  crossmaps_dino_experimental/.runtime/collaboration/benchmark-<run-id>/evidence
```

Use the simulator Python environment and a run with retained keyframes and
its matching `probe-keyframe-truth.json`; the probe is read-only.

### Furnishings: where does an ID get lost?

On `20261128-201629-80828`, add `--rgbd-budget 10` to the command above
to compare the existing detail-prompt masks to the same masks plus depth-edge
proposals. At IoU ≥ 0.50, one-to-one matches improved **30 → 33 / 43** on A
and **36 → 40 / 47** on B (eight preselected hold views in total). In the
final atrium hold B improved **5 → 6 / 6**. These are object observations,
not 73 distinct objects, local tracks, or shared identities.

For the downstream gates, see the [per-object audit](baselines/maze-v1-20261128/atrium-shared-id-audit.md)
and the [four-run comparison of confirmed memberships](baselines/maze-v1-20261128/online-object-certificates.md).
The latter holds the recorded local IDs and poses fixed. Its totals cannot
be added to proposal coverage or substituted for a new end-to-end run.

An independently captured **Nov 28 control** (`20261128-165411-52512`,
123 truth-associated keyframes; identical route hash and original perception
configuration) was then replayed with unchanged policies and the same
timestamp-based eight-view sampling. Coverage went from **46/90 (51.1%) to
66/90 (73.3%)**. Five views gained and none lost matches by count. Both
starts were unchanged (A: 0/1 for the filing counter, B: 3/4 cases), as was
B at the pump (already 7/7). With 152 vs 204 masks, the proportion of all
proposals matched one-to-one to an eligible object was 30.3% vs 32.4%;
unmatched proposals can include genuine structure, parts and out-of-scope
objects, so this is not an open-world semantic precision measure. Median
production-method segmentation time on that two-thread CPU replay was
3.96 vs 4.03 seconds. Baseline always ran first on a shared machine; this is
not a controlled latency benchmark. This control is another traversal of
the same furnished maze, not an unseen-world test.

### Cross-rover part matching

On a completed two-rover maze trial, **Simulation evaluation → Match the parts both rovers saw** compares the original shared matcher with part-preserving alternatives. **Observed part correspondences** can report a repeated physical surface match even if its parent entities remain deliberately separate. Scores use captured Gazebo truth only after predictions; the replay variants don't change the running map. See [paired experiments, outcomes, and reproduction](baselines/maze-v1-20261128/part-link-replay/layered-results.md) for the local-appearance and temporary-part variants. Old recordings without native per-surface DINO don't silently gain a layered dashboard row.
## Scene identity: furnishings, walls and floors

**Actual shared IDs at route end** counts the effective, confirmed identities the
coordinator really assigned, by physical instance. A second ID for the same
watering can is a duplicate, not a second success. Expand the missed-objects
breakdown to see how many lacked scored local segments, lacked owners, lacked
repeated owners, or remained unlinked despite repeated owners on both rovers.
Repeated local sightings need not be independent or show the same surface. The
panel is omitted on historical recordings without this score. This is an
identity count over the route, not the fraction of pixels painted in a camera.
See [actual counts, camera overlays and mask coverage](baselines/maze-v1-20261129/actual-shared-ids.md).
When **all** retained captures have exact ownership, the independent camera-mask
check assigns a name to each rendered canonical ID separately on each rover. It
requires at least 24 known sampled pixels per eligible capture, a 70% majority
both across samples and across captures in each time half, and at least one
second between first and last eligible views. It reports agreement, bilateral
disagreement, or insufficient evidence. It does not rename any ID, require a
changed viewpoint, or insert Gazebo labels into the mapping process.

New complete maze trials also freeze a small estimator-only graph file
(`probe-estimator-cutoff.json`, at most 2 MiB) in the simulator run directory.
Its digest and capture IDs bind it to the same terminal sample as the score.
It contains estimated poses, factors and decisions, not duplicate images or
Gazebo poses. This lets offline experiments reproduce the route-end graph
even if additional loops are accepted while the parked simulator is open.
For older runs with post-terminal factors, exact factor-based experiments
must abstain; the actual recorded route-end IDs can still be scored.
With `--measured-part-replay`, the maze launcher also grades a separate part
matcher against the native shared owners active at each retained capture. It
uses the estimated-graph hash and capture IDs to prevent cross-run comparisons.
The results appear under **Measured part matches · experiment only**; these
are additional surface correspondences, not additional canonical object IDs.
The option is off by default and is downstream of mapping.

The Finder maze launcher also runs a **nonbinding replay after a completed route**.
The dashboard's *Experimental scene identities · terminal replay* table is
independent of live entity acceptance. The first row is confirmed groups;
the second includes unconfirmed review candidates. The last column charges
duplicate, unknown and wrong-role IDs against precision.

The original 48 jointly visible furnishings are still scored separately. Each
continuous physical wall slab and the floor slab now also have distinct truth
IDs; the rail of a painted wall belongs to that wall. Two correct wall-class
labels in different rooms are **not** a correct identity. Other unmodeled
structure is not credited. Only evaluator code uses the world model.

Use `--scene-entity-replay` with a command-line maze run or
`--no-scene-entity-replay` with `start-benchmark.command` to opt out. For an
existing completed maze, with the project's ROS Python environment active:

```sh
python simulation/gazebo/probes/replay_scene_entities.py \
  simulation/gazebo/.runtime/RUN_ID \
  --output crossmaps_dino_experimental/.runtime/collaboration/benchmark-RUN_ID/evidence/scene-entity-shadow.json
```

Replace both `RUN_ID`s with the same timestamped run ID. This reads the
existing RGB-D, calibration, estimated poses, and capture-time evaluation
sample. The default run drops temporary masks at exit and saves only a small
run-bound metrics file. It does not rewrite the map or any source identities.
Use `--predicted-ids FILE.json` to export the estimated IDs, part witnesses,
and structural aliases before evaluating them; this optional file contains no
oracle labels. An independently checked alignment is required to confirm any
shared replay ID. Without it, the predictions remain review candidates.
See the [three-run comparison and limitations](baselines/maze-v1-20261128/scene-identities.md).
