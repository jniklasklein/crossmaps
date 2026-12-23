# Revisable local object membership: implementation and replay decision

**11 December 2026 · first replay.** This is the original experiment in the [object architecture plan](object-recovery-architecture.md): a rover can change its interpretation of an observed part without erasing its measurement. It improved local coverage but broke a previously stable pot identity. The [follow-up fix, simulator option and peer-boundary experiment](peer-boundary-refinement.md) supersede the release decision here.

**Subsequent result:** this comparison refers to the unarbitrated rule B. Its [competing-name revision](../crossmaps_dino_experimental/collab_competing_names.py) is now an explicitly enabled [simulation preview](../simulation/gazebo/MAZE.md), not a default. The [full route](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-runtime.json) and [oblique pot replay](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-runtime-oblique.json) reproduced offline measured ownership in all 198 and 48 captures, respectively. Neither preview changed off-grid baseline ownership or published cross-rover IDs; the oblique preview left one contested component unresolved.

## What actually changes

The [estimator](../crossmaps_dino_experimental/collab_revisable_parts.py) maintains a separate fragment-to-object relationship for each rover/session. Inputs are its measured masks, depth, camera calibration, estimated capture pose, color and local ownership. No new model runs. The input observations, including tentative owners, are retained; the experimental output is a **separate interpretation**, never fed back as positive evidence.

- A second viewpoint can confirm a fragment by projecting measured surfaces **both ways**. A nearer occluder is not evidence that the object disappeared; an unmeasured surface is not evidence that two parts match. The check requires a minimum absolute area in common, not just a high fraction of a few visible points.
- A common tentative name on two bodies can be split when both are observed and the depth image shows a gap between them. An already claimed surface, a competing fragment, or repeated free-space evidence can block or withdraw the proposed membership. A stationary repeat cannot promote it. The ledger records which capture and owner supported each change.
- Only supported samples measured **in the current capture** can gain ownership. Previously confident identities are preserved on their original samples. This does **not** by itself guarantee an object's dominant name remains stable. Two individually accurate labels on different parts of the same pot caused precisely that failure.
- Memory is bounded: 64 fragments, up to three measured views per fragment, 32 recent changes, 120 s of inactivity. This is not a lifelong scene graph. Large architectural surfaces still use the existing mapper. No change was made to collaborative association, poses or the dashboard.

## What changed on the same footage?

The control here is the **existing, improved local object recovery** (C), not the older native-only mapper. We reused the exact capture, native ownership, masks and peer-input bytes, and recomputed C to verify it matched previously saved outputs. Predictions used only each rover's measurements; the grader used Gazebo labels afterward. The final rule B was frozen before grading the separate furnished office. The office is a new short route with different objects and geometry, not an unexplored section of the maze.

| Metric, control → revision | Whole maze · 198 captures | New office · 72 captures |
|---|---:|---:|
| Clean object observations | 655 → **677** / 2,059 | 618 → **620** / 2,776 |
| Same clean ID after a viewpoint change | 89 → **91** / 511 | 160 → **161** / 839 |
| Different clean ID after a viewpoint change | 12 → 13 / 511 | 1 → 1 / 839 |
| Adjacent furnishings with distinct, clean owners | 112 → **114** / 2,013 | 409 → **413** / 4,053 |
| Mean lifetime furnishing IoU, one-to-one | 0.215 → **0.232** | 0.1583 → 0.1584 |

An observation is **one ground-truth object in one camera capture**. A clean observation needs a dominant owner that puts at least 80% of its judged sites on that object. The neighbor metric counts two visible furnishings that touch in the sampled image, not necessarily in 3D. Neither observations nor adjacent pairs are counts of distinct shared IDs.

The initial, more permissive version gained 73 clean whole-maze observations but gave part of a crate the name of a neighboring pot. A source-name reservation removed that new merge. The final rule caused **no new neighboring-object joins on the six tested routes**; pre-existing errors remain. On the curved atrium, pump and side-sweep routes the clean observation and stable transition counts did not change. On the oblique atrium route, coverage rose 215 → 217 but stable transitions fell **59 → 58**: Rover A's middle pot went from `contrast:19` to `contrast:23` at 6 s. The no-loss gate therefore failed.

[Initial comparison](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-first-policy.json) · [Final five maze tapes](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-source-reservation.json) · [Held-out office results](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-office-revisit.json)

**Which part helped?** We separated the frozen predictions by what they changed. Filling previously blank samples accounted for 21 of the 22 additional clean maze observations **and** for the oblique pot switch. Changing only tentative memberships added one clean observation and one stable transition on the maze, and two clean observations and one stable transition in the office. On the other four routes it did not change either count. That narrower interpretation broke no previously stable transition or neighbor separation in these six tapes. It is a post-hoc diagnostic, not independent validation of a new shipping rule. The [six-route channel comparison](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-attribution.json) separates the two effects.

**Cost.** On an isolated single-worker full replay, all 198 output rasters reproduced exactly. The new CPU stage added **11.0 ms median / 32.2 ms p95** per processed capture; existing recovery plus the new stage took **22.8 / 62.2 ms** respectively. These are estimator timings, not end-to-end sensor or dashboard latency. [Timing and digests](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-repeat.json)

## Why the rendezvous objects still matter

- **Middle pot:** the original fragment was still in memory at Rover A's 465.334 s return. Only 67/125 and 70/114 testable projected points agreed between the old and new measured surfaces in the two directions. Most disagreement cannot be explained by an occluder. Waiting longer at the same pose or simply dropping occluded rays did not recover its old name. The full route remained at **0/102** neighboring-pot pair-views with two distinct, lifetime-pure IDs.
- **Crate:** across 13 registered camera pairs where both rovers saw it, only two had sufficiently pure local owners on both sides; neither gave reciprocal support. Rover A provided that owner in just **one of five** distinct visible captures. Giving a high-quality mask a new name is not the same as showing which older part belongs to it.
- **Watering can:** the existing local recovery already provided independent repeat support. On the same 35 accepted camera registrations, both arms proposed seven candidate correspondences and reproduced **seven later confirmations, all on the can**. No additional object obtained repeat support. This is an offline audit on fixed terminal camera geometry, not seven new shared IDs. The live publisher and its 19/62 full-maze shared-object baseline were unchanged by construction. [Crate/pot opportunity counts](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-peer-opportunities.json) · [Chronological peer test](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-peer-check.json) (in this comparison the JSON's `native` arm is C; `recovered` is C + B).

**Follow-up:** [Competing local names and cross-rover boundary repair](peer-boundary-refinement.md) separates the pot-name regression from the question of whether an independent rover can supply genuinely missing geometry.

## Reproduce the local test

Use the perception Python environment from the repository root. Start from the original clip (`CLIP`), frozen native model bank (`NATIVE`), measured-recall baseline (`CONTROL`, with native rasters and peer inputs), and the corresponding `benchmark_object_recovery.py predict` output (`C`, with `recovery/rasters` and `receipt.json`). Use fresh destination paths on every run:

```sh
P=simulation/gazebo/probes/benchmark_revisable_parts.py
B=4ffd42a266ce6dd8d1ebde89f3b684285ca370a5dea014f00c819f58c06ae51e
python "$P" predict "$CLIP" "$NATIVE" "$CONTROL" "$C/recovery" "$C/receipt.json" "$COHORT" "$B" "$OUT" --single-worker
python "$P" grade "$CLIP" "$CONTROL" "$C/recovery" "$OUT" "$SCORE"
```

For a new independent office tape, generate the normal furnished world with `generate_world.py --scenario lab --camera-hz 3 --camera-width 960`. Run `record_warp_clip.py --world <world>/crossmaps_lab.sdf --profile office-revisit --frames 36 --out <new-clip>`. This launches an isolated Gazebo partition, not the live simulation. Record native perception with `replay_preassignment_dense.py record`, create the measured control with `replay_contrast_witness.py --measured-recall --generate-only`, then use `benchmark_object_recovery.py freeze` and `predict` for the C reference. A new simulation capture is a new cohort; only use the [sealed office input digests](../simulation/gazebo/baselines/revisable-identities-20261207/revisable-parts-office-inputs.json) for the original tape.
