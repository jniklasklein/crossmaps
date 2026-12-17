# E29 · Which view should the second request buy?

17 December 2026 · H33–H35 · Development replay. These are new experimental modules, not a change to the live coordinator or the [E28 baseline](../object-guided-indoor-20261217/README.md).

## Design

A [paired audit](../../probes/memory_overlap29.py) of the sealed [E28 predictions](../object-guided-indoor-20261217/README.md) motivated a hybrid. Replaying the saved A and E outputs against the original judge, 979 successful query–peer keys occurred in both, 67 only under whole-image search and 70 only under the full policy. The 1,116-hit union is retrospective and would need up to four checks. It is not a two-slot method. E28's A omitted the scene veto; E29 applies it to **everyone**. Do not mix the two baselines.

Each new keyframe queries each already advertising peer (ties released together). A robot has no access to a shared scene, peer imagery or ground truth when forming a shortlist. All policies try the same whole-image FP16 DINO nearest neighbour first. At most one other distinct peer keyframe may be requested; there is no replacement if a selected frame cannot be afforded. If no graph suggestion exists, use the image runner-up.

| Policy | Slot 2 | Contrast |
|---|---|---|
| A | Second image neighbour | Common anchor and verification control |
| H | Most likely overlapping view from multi-view graph placements | H33: change the second view, not both |
| Q | Prefer contrast between placements, incorporate the paid first pose, viewpoint diversity and marginal cost | H34: adaptive request bundle vs H; not a pure effect of disagreement |
| AL, HL, QL | Same respective policies with equal credit ceilings | H35: does the full policy improve coverage without more false confirmations under scarcity? |

Use the same [paired RGB-D verifier and confirmation rules](../object-guided-scene-20261217/README.md), including delayed colour and part evidence, and final pose optimizer for all six arms. The native fit requires at least 12 inliers, overlap 0.25 and RMSE ≤6.5 cm among other checks. An accepted constraint requires two agreeing fits, four distinct exposures, and a changed view. Coarse placements never go into the pose graph. Choosing a second target from one query **does not** itself provide the independent observation needed for confirmation.

## What each peer knows

- [Local memory and CMM1 packet](../../../../crossmaps_dino_experimental/collab_memory29.py): session, sequence, previous-packet digest, local camera pose, intrinsics, image descriptor, payload quote and up to 24 measured parts (quality ≥0.30). Send part-to-object assignments, metric centre, extent and quality. Send signed 8-bit DINO only for new prototypes or replacements. Similarity ≥0.92 needs a quality gain of at least 0.08; retain up to three. Structural labels, masks and recognition-only observations are excluded as landmarks. Reassigning a part reindexes its postings for subsequent decisions only. No cross-robot IDs or labels.
- One capture contributes at most one centre per node, taking the highest-weight part. Position is a median over the latest 24 exposures. Support saturates; dispersion discounts stability. The uncertainty proxy combines spread, radius and quality. It is not a calibrated covariance. A real network would need replay of missed deltas or snapshots. The receiver checks the chain before updating. Historical view postings still grow with retained captures.
- [Neighborhoods](../../../../crossmaps_dino_experimental/collab_hypotheses29.py) include up to 24 landmarks within 3 m of query objects, even if never seen together. Propose up to three counterparts per landmark at prototype cosine ≥0.55. Discount lookalikes, unstable tracks and uncertain centres. Triangle seeds require 20 cm separation in both maps, uncertainty-bounded distance disagreement and at least one current landmark. Fit at most 64 seeds, reject nearly collinear support and refit one-to-one inliers. Keep up to three proper rigid placements with at least half the strongest valid score, suppressing duplicates within 35 cm and 12° at the query. No signed range order or common gravity required.
- Passive utility uses measured support at the projected location, camera frustum, appearance, quality and heading. Q adds an available first fit only after the scene check. It rewards appearance differences at distinct positively observed alternatives. Absence or occlusion alone is never a contradiction. It discounts views near the first choice (12 cm and 6°, weight 0.45) and divides by geometry cost relative to the median clipped to [0.5, 2], with cached geometry at 0.5. This is a heuristic, not learned information gain. No new physical movement.
- [Wallet and request path](../../../../crossmaps_dino_experimental/collab_distributed29.py): reliable ordered delivery, private recipient caches. Allocate 128 KiB for each published keyframe **per recipient**, rolling forward within that directed lane. Debit announcements, headers, requests and replies. Require enough remaining credit for both stages before purchase. On geometric failure, only geometry is billed. No borrowing, sharing unused credit, or peeking at a fit before payment. The identical ceiling does not mean identical bytes spent. We model application traffic, not latency, losses or middleware.

## Evaluation

Replay all five [indoor trajectories](../object-guided-indoor-20261217/README.md) with the same motion and semantic measurements, plus all eight E27 cold-start twin clips. Use local measurements in receipt order. The [runner](../../probes/memory_replay29.py) may reuse the immutable native pair function on E28's sealed inputs; it checks source, exposure and prediction hashes, samples native recomputations and evaluates every newly purchased pair. The twin loader can recompute its historical blind fit grid as part of the receipt; those results are discarded. No scores or previous optimization are available to the policy. Only purchased fits are visible to the selector. The final pose solve is offline and centralized. The bill does not include distributing graph constraints or that solve. Only after sealing all 78 outputs does the [judge](../../probes/memory_score29.py) open references. Never combine negative clips with indoor trajectory means. These are previously seen, correlated recordings, not held-out generalization.


A pilot exposed a batched-consensus defect: after one seed ran out of support, its argmax returned column zero. An additional iteration for a competing seed could erase that first correspondence. The synthetic 3-vs-4 landmark case lost the three-point mode. We fixed the mask, added a [regression test](../../probes/test_hypotheses29.py) and reran all 78 predictions without threshold changes. Only the corrected outputs appear in [scores.json](scores.json).

**Additional control (exploratory, after pilot).** [CL](../../probes/memory_cache29.py) is AL with one change: if a different peer image already has cached geometry, select the highest whole-image similarity among those for slot two. Otherwise keep the normal second image. No graph, no access to the contents of unpurchased images. Same payment guard. CL has a separate [report](cache.json) and was not a prespecified arm. It tests a cheap explanation, not every possible cache policy.

## Findings

Five indoor scenes, 18 agent trajectories, 24,633 underlying exposures, 1,238 previously extracted keyframes, 3,564 directed query–peer opportunities. A hit is one opportunity with at least one correct retained pair (≤10 cm and ≤5°); not detection recall. A direct pair has at least one correct proof. No wrong indoor confirmation or wrong optimizer factor in any of the six settings. All five teams already connected under each policy. Team and per-agent camera-centre RMSE use one rigid alignment per team and one per trajectory respectively, then equally weight scenes. Bytes summed; decimal MB.

| Policy | Hits / 3564 | Camera checks | Reused geometry | Good direct pairs / 24 | Team cm | Mean agent cm | MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 1046 | 7080 | 5631 | 22 | 4.904 | 3.480 | 829.45 |
| H | 1080 | 7080 | 5536 | 23 | 4.765 | 3.400 | 887.78 |
| Q | 1076 | 7080 | 5927 | 23 | 4.714 | 3.371 | 682.96 |
| AL | 524 | 3840 | 3080 | 21 | 5.537 | 3.880 | 396.52 |
| HL | 546 | 3535 | 2786 | 21 | 5.491 | 3.905 | 399.95 |
| QL | 844 | 5243 | 4548 | 23 | 5.005 | 3.588 | 384.42 |

Capped breakdown. Each gain is QL minus AL:

| Scene | Image hits | Graph hits | Adaptive hits | Δ hits | Image → adaptive pairs | Team cm |
|---|---:|---:|---:|---:|---:|---:|
| Aria 0 | 36 | 33 | 48 | 12 | 2 → 3 | 5.081 → 4.100 |
| Aria 1 | 70 | 68 | 98 | 28 | 3 → 3 | 1.980 → 1.874 |
| Office-2 | 112 | 137 | 180 | 68 | 6 → 6 | 3.187 → 2.865 |
| Apart-0 | 129 | 137 | 230 | 101 | 5 → 6 | 6.081 → 5.593 |
| Apart-2 | 177 | 171 | 288 | 111 | 5 → 5 | 11.356 → 10.595 |

- H33: H gained 52 queries and lost 18 vs A. One additional direct pair, at 7.0% higher traffic. Not evidence of better instance IDs.
- H34: Q gained 12 and lost 16 vs H, same direct coverage, 23.1% fewer bytes. It used the scene-checked first fit on 969 occasions. This did not disambiguate the moving twins. Without a cap, Q vs A gained 51, lost 21 and used 17.7% fewer bytes.
- H35: QL gained 373 queries and lost 53 vs AL, two additional direct pairs (Aria 0 and Apart-0), 3.1% fewer bytes. A 61.1% relative increase in hits is **not** a 61.1% increase in link recall. QL checked 1,403 more pairs, reused 1,468 more geometry replies and downloaded 65 fewer new ones. It paid 13.73 MB in directory traffic vs AL's 3.11 MB. Error declined in all five scenes; only five correlated sequences, no independent significance claim. One wrong camera fit survived QL's scene veto but never entered the pose solve.

**What the extra control changed.** CL: 819 hits, 5,503 checks (4,812 cache hits), 23 direct pairs, all five teams supported, no wrong indoor links or factors, 4.966 cm team error, 376.93 MB. QL shared 720 hits with CL, added 124, lost 99. Net changes by scene in table order: −5, −10, +15, +8, +17. Thus +40 on synthetic Replica and −15 on Aria. QL's 25 extra hits did not improve pair coverage or mean trajectory error over CL, and cost an extra 7.49 MB. Keep CL as a required baseline. We have not shown a graph-specific trajectory improvement.

**Before the first request.** For 3,564 queries, 3,541 had a placement and 3,521 had alternatives. The best was within 50 cm / 15° in 1,165, any in 1,334. At 10 cm / 5° that drops to 215 and 229. Do not equate this with a verified link. For Q, five correct fits from 1,237 checks at 90–135° and none from 257 at 135–180°. Camera axes are labeled after selection, so these are yields, not recall over all possible pairs.

**Negative controls.** All four stationary clips yielded no proofs. Moving clips: each uncapped arm produced four wrong and three unresolved first directional decisions, with at least one provably wrong proof in every clip. AL and CL each had one wrong first decision; HL and QL made no decisions. QL ran 21 checks vs 74 for Q, so this is not evidence that the scene confusion is solved. Unknown is not correct. These clips restart peer retrieval but retain recorded local observations.

**Decision:** keep geometry as the authority, not a landmark pose. Next, hold caching and opportunity count fixed while toggling layout/contrast. Test on unseen physical trajectories and repeat the twin negatives with sufficient evidence.

## Reproduction

Use the original E27/E28 **working tree** and dependencies (including locally provided collab_object_retrieval and collab_retrieval_exchange), its private input artifacts, GTSAM/OpenCV environment and dataset paths. Reports alone cannot reconstruct recordings. Use fresh output directories. From the repository root with simulation/gazebo/probes, simulation/gazebo and crossmaps_dino_experimental on PYTHONPATH, and numerical libraries set to one thread:

```sh
python -m memory_overlap29 "$INDOOR"
# One invocation per scene. INDOOR is the complete sealed E28 job.
for scene in room0 room1 Office-2 Apart-0 Apart-2 twin_{10174,9083,6906,6905}_{hold,moving}
do
  python -m memory_replay29 "$INDOOR" "$REPLAY" "$scene" --workers 4
done
python -m memory_score29 "$INDOOR" "$REPLAY" --out "$REPLAY/scores.json"
python -m memory_score29 "$INDOOR" "$REPLAY" --check "$REPLAY/scores.json"
python -m memory_cache29 predict "$INDOOR" "$CACHE"
python -m memory_cache29 score "$INDOOR" "$CACHE"
python -m memory_cache29 check "$INDOOR" "$CACHE"
python -m memory_overlap29 "$INDOOR" --replay "$REPLAY" --cache "$CACHE"
python -m unittest test_memory29 test_hypotheses29 test_distributed29 test_memory_score29
```

The runner samples memoized fits for verification. Thread scheduling can change audit counts and seal hashes between jobs. Check the stored reports against the exact sealed job that produced them, and compare predictions and metrics across jobs. Source digests in the reports identify the dependencies used here.
