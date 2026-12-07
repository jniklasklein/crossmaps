# Does a one-frame depth warp improve identity in the rendezvous maze?

**Decision: keep the current mapper as the default.** The warp moves existing masks through a turn more accurately than copying the previous image. It did not improve local ID continuity or give another physical object the correct shared ID on the tested drives. Computation was not the main obstacle.

The comparison uses reference revision `4050bb7`. [Machine-readable results](metrics.json) include input fingerprints, thresholds, missing observations, per-instance results, edits, and shared-ID denominators. No live map or recording was updated. Ground truth was used for judging, not for estimating poses or assigning IDs, except in the separately labeled oracle diagnostic.

## What ran

- **Shared IDs:** two existing drives, 110 and 97 retained RGB-D keyframes. Each arm saw the same measurements, descriptors and frozen **estimated** final poses. We started separate identity registries and ran the production matcher; the treatment could assign an owner to a previously unowned measured surface but could not invent a measurement or overrule an existing owner. The sparse recordings have multi-second gaps. We tested adjacent retained frames up to 12 s apart on these routes; they are not contiguous video. This is a route-end decision test, not a reconstruction of first-link time.
- **Local IDs and latency:** neither full drive saved continuous RGB-D. We recorded a short separate drive in the **same maze's tile atrium**, including translation and a turn, with the crate, watering can and three neighboring pots. The two arms got the exact same 32 synchronized captures per rover at 3 Hz (64 total, 62 within-rover transitions). Both rovers used capture-time wheel-odometry camera poses, not simulator truth. All 64 captures went through the real local mapper with its EfficientSAM, DINO and MobileCLIP models on Mac MPS. Native inference was reused within each pair so variation in model output couldn't masquerade as an improvement. This is a short static-object test, not a crowded scene or a held-out physical drive.
- **Treatment:** back-project previous-frame depth, transform into the current camera, and keep only frontmost labels that agree with the new measured depth. Uncertain ties, occlusion and newly exposed space stay unknown. For assigning a current unowned surface, the candidate also needs broad measured support and DINO agreement. Measured numeric IDs and original fresh masks (where available) seed the warp. A warped assignment is not an independent witness and is never the seed for the next update. Computation/evaluation uses a stride-4 grid for the 960 × 540 inputs; this is not a full-resolution runtime claim.

## Measured results

| Metric | Current | With warp |
|---|---:|---:|
| Strict correct common ID, 110-capture drive | 23 / 65 | 23 / 65 |
| Strict correct common ID, 97-capture drive | 18 / 66 | 18 / 66 |
| Repeated local ownership on both rovers, same drives | 40 / 65; 42 / 66 | 40 / 65; 42 / 66 |
| Dense clip: visible object-frames with a dominant measured local owner | 251 / 476 | 251 / 476 |
| Dense clip: switches among consecutive confidently owned observations | 0 / 230 | 0 / 230 |
| Dense clip: median / p95 local processing time | 2,625 / 3,487 ms | 2,631 / 3,493 ms |

The strict shared score requires repeated local ownership (at least two captures, ≥80% purity including unknowns) on both rovers and a common clean published ID. Both replay arms reproduced the recorded cutoff counts. The more permissive endpoint-majority judge gives 28/65 and 23/66; **neither score changed**. None of the 35 or 30 canonical ID mappings changed. On the first drive the crate and watering can were already correctly linked under the majority judge; on the second the can and one pot were linked, but not the crate.

Only 3 of 1,712 eligible unowned full-drive surface rows gained an owner: one observation of the already-shared pump control panel and two on unnamed structure. On the dense clip 18 of 1,339 eligible rows gained an owner. **All 771 measured sites on those 18 rows were generic modeled background**, not a named object; do not score them as recovered instances. The crate already had a dominant measured owner in 52/58 visible object-frames, the can 51/58, but the three pots only 10/51, **0/54** and 18/54. A zero switch count on well-owned views is compatible with poor coverage.

The measured ownership treatment itself took **5.9 ms median / 9.2 ms p95** per capture. The timing includes the mapper's device synchronization; model loading is separate. This was serial offline processing of every frame, **not** a measurement of live two-stream camera latency, drops or queue capacity. A repeat can shift absolute model timing even on the same laptop.

## Does it help the actual camera masks?

On 32 alternating holdout frames, start from the **real previous camera owner raster**, not perfect masks. All arms refresh from the same unmodified native anchor every other frame. We also try one exploratory hybrid: preserve every current decision and use the warp only on untouched pixels. The judge pairs predicted and true instances one-to-one; an absent prediction contributes zero IoU. Compare furnishings rather than letting floor area dominate. The continuity denominator counts missing owners too.

| On intervening frames | Mean furnishing IoU (174 object-frames) | Same dominant ID through the next native refresh (157 opportunities) |
|---|---:|---:|
| Copy the previous IDs at the same pixels | 0.270 | 60 |
| Warp previous IDs using estimated motion and depth | 0.315 | 65 |
| Current mapper's fresh observation | 0.374 | 69 |
| Fresh observation + warp on untouched pixels only | 0.376 | 69 |

The hybrid increased furnishing pixel coverage from 65.9% to 66.5% but did not make another object identifiable. It did not prove neighboring pots were safe to merge: they rarely had simultaneously dominant IDs. Minority pot pixels under a mixed owner went from 9 to 11 in the hybrid, and 218 with a simple hold. This diagnostic is about camera labels, not evidence for a new cross-rover link. It does not simulate halving the mapper's inference cadence.

**Geometry-only sanity check:** when each moving pair was deliberately seeded with the *true previous mask* (46 moving transitions, six prominent props), mean prop IoU was 0.559 for a hold and 0.891 for the warp. Assigned coverage across all known scene pixels dropped from 98.8% to 85.1% because the warp abstains. Good geometry can carry a good seed; it cannot tell the mapper which physical pot an unowned fragment belongs to.

**Next useful experiment:** use the warp to propose correspondences **before** local ownership is decided. Compare neighboring candidate masks against both positive evidence (the same visible surface after a turn) and negative evidence (two surfaces seen separately in the same frame). Allow refresh or a new ID at disocclusions. Keep the same strict shared score and reject improvements that add a false neighbor join. Evaluate on a separate route with occlusion or moving foreground before changing live behavior.

## Reproduce

Run in the project's ROS/perception Python environment from the repository root, with the existing maze recordings and installed model weights. All outputs below are new scratch artifacts. The exact local fixture is **one 27 MiB ZIP**, outside Git and the active recording list, containing only sensor frames, calibration/poses, the separate evaluator rasters and the manifest. Removing this ZIP frees the retained fixture space without touching any map.

```sh
work=$(mktemp -d)
sim=simulation/gazebo
probes=$sim/probes
frames=$work/atrium
unzip -q "$sim/.runtime/warp-fixtures/atrium-20261206.zip" -d "$frames"
config="$sim/.runtime/20261130-133838-55392/coordinator-config.json"
python "$probes/compare_dense_frame_warp.py" "$frames/manifest.json" --config "$config" --rasters "$work/native" --output "$work/dense.json"
python "$probes/compare_warp_camera_ids.py" "$frames" "$work/native" --out "$work/camera.json"
python "$probes/score_warp_geometry.py" "$frames" --out "$work/oracle.json"
for drive in 20261130-132824-53854 20261130-133838-55392; do
  python "$probes/compare_warp_shared.py" "$sim/.runtime/$drive" --output "$work/$drive.json"
done
```

If the exact fixture is unavailable, use `record_warp_clip.py --world <maze SDF> --out <new directory>` to generate a comparable clip. It requires the installed Gazebo and the built simulation capture helper, uses an isolated Gazebo partition, and starts neither dashboard nor rover connections. A regenerated clip is a **new trial**; do not mix it with a previous trial's predictions or report it as the identical footage.
