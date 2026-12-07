# Does warping *before* local ID assignment keep the atrium pots separate?

**Decision: keep the current mapper as the default.** Moving the warp in front of segment assignment was cheap, but gave exactly the same camera owner images and confirmed the same four shared objects as the control. Finer local geometry made neighboring pots much easier to distinguish; no treatment beat the control on correctly shared objects under the normal evidence budget.

This follows the [earlier post-assignment warp experiment](../frame-warp-20261206/RESULTS.md). [Local metrics](local-metrics.json) and [shared metrics](shared-metrics.json) give the denominators, per-object evidence, timing scopes and input fingerprints.

## What changed in which comparison?

All rows used the **same 64 RGB-D captures**: 32 per rover, 3 Hz, turning and translating past three neighboring pots, a crate and a watering can in the maze atrium. Local maps and the shared registry started empty. We froze the sensor inputs and common EfficientSAM/DINO/MobileCLIP outputs; features depending on different proposed regions were evaluated in their corresponding arm. Replaying the control reproduced the native owner raster byte-for-byte. Pose and alignment came from the estimated pipeline. Gazebo labels and poses were used **only for scoring**. This is the saved short atrium route, not a dense replay of both long maze drives: none of their 203 consecutive within-rover retained-frame intervals met the warp's 1.25 s maximum gap.

| Treatment | Clean camera views: pot 0 / 1 / 2¹ | Visible neighbor pairs with separate, consistently clean IDs² | Pixels from a different pot under a mixed ID³ | Correct shared objects, normal 16 retained captures⁴ |
|---|---:|---:|---:|---:|
| Current mapper, 15 cm cells | 6 / 0 / 0 | 0 / 156 | 9 | 4 / 8 |
| Same mapper + warp before local assignment | 6 / 0 / 0 | 0 / 156 | 9 | 4 / 8 |
| Warp + allow small segments to become entities after repeated evidence | 11 / 21 / 0 | 6 / 156 | 4,084 | 3 / 8 |
| Warp + give only the observed footprint its own track | 10 / 13 / 0 | 6 / 156 | 9 | 3 / 8 |
| 7.5 cm cells, original entity rules, **with or without warp** | 16 / 48 / 18 | **43 / 156** | 104 | 3 / 8 |

1. Out of 51 / 54 / 54 visible single-pot camera views. The local judge requires a dominant predicted owner that covers part of the target and is ≥80% pure on known scene pixels. Missing IDs are not dropped. A mask-track ID is not a permanent numeric voxel entity.
2. Both pots must have different clean IDs in that view, and each ID must appear cleanly on that pot in at least two captures and be ≥80% pure over the **entire clip** on its own rover. This punishes an ID reused for different pots later. It does not imply uninterrupted coverage.
3. Minority pixels on the stride-4 evaluation grid across 24,838 visible pot pixels; this catches boundary spill that a dominant-label or switch-only score hides. Five of 58 simultaneously dominant pairs still had the same ID with finer cells.
4. A single published canonical ID needs trustworthy source observations on **both** rovers (at least two supporting captures per source, ≥80% purity including unknown). The denominator is all eight jointly visible named instances, not just proposed or accepted links. Different independent maps need not use the same literal ID strings.

## Where identity was lost

The [segment, mask-supply and spill counters](funnel-metrics.json) distinguish actual measured geometry from the colored camera overlay.

- **It wasn't primarily a motion error.** Before ID assignment, measured depth from the previous capture was reprojected into the current camera. Only mutually compatible, visible support could suggest reusing a segment; existing measured ownership had priority. Across 62 eligible transitions, the warp examined 2,230 masks and changed **zero** assignments. The center pot already had a pure measured segment in 54/54 visible captures, and the same segment through 51/51 adjacent comparisons. But it occupied only 2–4 native cells, below the eight required for a numeric entity. The control still shared this pot via supplementary mask tracks.
- **Lowering the entity threshold didn't fix the representation.** In the repeated small-segment birth arm there were 30 owner-frames with at least six actual depth samples from each of two pots, versus zero in the control. Most spill came from a single segment already spanning two pots; a same-frame disjoint-mask veto never fired. More candidate masks didn't rescue it either: bounded repeatable depth proposals increased available clean separate mask pairs from 95 to 107/156, but yielded the same 3/8 shared objects. These proposal counts are an after-the-fact upper bound, not achieved ownership.
- **Footprints were safer, but not durable.** Restricting an ID to current measured support produced 35 scoped region observations, with no additional pot spill on this clip. The two improved pots each changed track ID after a gap; the third still had no clean local camera ID. These tracks are not permanent entity births.
- **Finer geometry helped even without a warp.** Clean object-frames across the whole scene rose from 234 to 336 of 476. Two pots had repeatable clean local owners on both rovers; the third reliably did so only on A. This is progress in local mapping, **not** five proven shared objects.
- **Retained evidence is a separate bottleneck.** The stock four were the floor, crate, watering can and middle pot. The three-object arms kept the first three. Alignment itself was good (control relative translation/rotation RMSE: 0.94 cm / 0.072°). As a diagnostic only, looking at all 64 observations lets the judge name five objects under the finer-grid registry, including pots 1 and 2. Most of these observations were never retained as shared evidence. Actually retaining 24 instead of 16 frames recovered pot 1, but not pot 2: **4/8**, the same four as stock. Three stock shared groups had insufficient repeated evidence to judge; they are not counted as either correct or known false.

## Cost and decision

The warp's own computation took **2.93 ms median / 4.06 ms p95** per frame. Median paired local-mapper elapsed time increased by 4.45 ms; estimated full local perception p95 was 4.58 s stock vs 4.76 s with warp. The footprint geometry timers were 6.36 / 8.60 ms (they exclude overlay and descriptor export). The finer grid added about 18 ms median to paired local-mapper time, with estimated full p95 4.66 s, and grew labeled cells from **1,454 to 5,515**. On the retention sensitivity, encoded evidence grew from 11.40 to 17.19 MB, without surpassing the stock score. These are serialized offline Mac measurements, **not** live two-stream FPS, RAM bytes, or dashboard latency.

The next experiment should test **object-scale fine geometry and evidence selection together**, at the existing memory/keyframe budget: subdivide only regions with separable measured surfaces, keep non-overlapping part footprints, and retain representative per-entity measured views from both rovers instead of simply saving more timestamps. Compare against both stock and globally finer geometry. Require a newly correct shared object on retained evidence, no new wrong pot-to-pot links, and bounded two-stream latency and memory. Validate on a second dense route with occlusion before changing live defaults.

## Reproduce the primary comparison

Use the project's ROS/perception Python environment, installed weights and offline DINO cache on the Mac. The 27 MiB fixture is outside the active recording store; its ZIP SHA-256 is `00303527b2512fc5f172261dcd858f4d8a77c77cf439fa71477b5402dcfc9312`. A separately regenerated drive is not the identical experiment. Run in fresh scratch space, from the repository root:

```sh
scratch=$(mktemp -d)
sim=simulation/gazebo
probes=$sim/probes
config=$sim/.runtime/20261130-133838-55392/coordinator-config.json
frames=$scratch/atrium
run=$scratch/replay
mkdir -p "$run"
unzip -q "$sim/.runtime/warp-fixtures/atrium-20261206.zip" -d "$frames"
for mode in record paired; do
  python "$probes/replay_preassignment_dense.py" "$mode" "$frames" "$run" --config "$config" || exit 1
done
python "$probes/score_preassignment_dense.py" "$frames" "$run" --mode paired --out "$scratch/local.json"
for arm in replay_control warp; do
  python "$probes/preassign_shared.py" "$frames" "$run/$arm/shared_inputs" --config "$config" --output "$scratch/shared-$arm.json" || exit 1
done
```

For the reported follow-ups, run the same replay and local scorer with `birth`, `veto`, `footprint` or `fine`, then ingest the resulting arm's own `shared_inputs`. Only the separately labeled retention sensitivity uses `preassign_shared.py --extra-every 4`. No physical rover, dashboard or archived recording was modified.
