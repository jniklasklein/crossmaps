# E30 · Can geometry improve the very same cache?

17 December 2026 · H36–H39 · Research replay, not live ROS. [Primary scores](scores.json) · [E29 control](../object-guided-memory-20261217/README.md) · [Offline plan](../../../../docs/object-guided-alignment/dist/index.html#e30).

## Fixed inputs and interventions

Same five indoor sequences, four stationary and four moving negative clips as E29. No tracking changes, no common object IDs, no new features sent. We re-executed CL and the unrestricted top-two control. The original 1,238 indoor keyframes, underlying 24,633 exposures, local poses and release order were kept. Every candidate uses only delivered information. The optimizer still runs centrally after retrieval and cannot influence an earlier decision. This is a controlled *development* comparison: the two rooms and results of E29 were inspected in designing these rules.

| Arm | View choice | Additional evidence rule |
|---|---|---|
| CL | E29 cache-only: nearest image then best alternative with cached geometry, else runner-up | Original veto only |
| V | CL | Bidirectional spatial appearance contradiction |
| P | Re-rank complete cached alternatives using appearance, pose and depth | V |
| G | P plus object surfaces and local spatial relationships | V |
| S | Exactly G requests | V plus defer underconstrained fits |
| U | E29 A, top two images, unlimited | Original veto only |
| W | U | V |
| X | U | V plus defer underconstrained fits |

Each directed lane gets 128 KiB per announced keyframe per recipient, rolls forward only its own unused credit and reserves the full cost before buying geometry. Context is only requested upon a successful RGB-D fit. Count global descriptor announcements, quotes, headers, requests and replies. No graph broadcast. Reliable delivery and unbounded retention; no middleware overhead, losses or distributed optimization traffic.

The [runner](../../probes/landmark_replay30.py) checks identical wallets and cached payload sets for CL/V/P/G/S at every release, and separately for U/W/X. A different second check is legal **only** if both alternatives already have complete geometry AND context before the query. This holds application bytes, cache contents, timing of purchases, first slot and check count fixed. Alternative selection can cost more CPU. U/W/X measure safety when extra evidence was available, not a budget-matched competitor.

## Mechanism

- [Placement](../../../../crossmaps_dino_experimental/collab_cached_layout30.py): up to 32 earlier accepted-by-filter camera fits in that same directed lane, including a paid first-slot fit. Compose local poses with the relative measurement. Compare predictions at the current camera within 30 cm and 12°, prioritize the smaller of the two distinct exposure counts, use the medoid of the winning group and fall back to the image choice on a competing tie. A single uncontested fit may guide search only. Never feed an inferred pose into the optimizer.
- For at most 12 complete alternatives in descending image similarity, P scores whole-image cosine + 0.22 × symmetric measured overlap + 0.05 × positive optical-axis cosine. Compare 16 × 12 rays each way; a projected depth needs agreement within 12 cm + 3.5% of range. G adds 0.22 × object support. Same first rank, no extra requests. Later placement histories may diverge due to different second choices.
- [Landmarks](../../../../crossmaps_dino_experimental/collab_landmarks30.py): retain at least eight interior samples per part agreeing with depth within 5 cm. Compare 16 samples in each direction using a 5.5 cm tolerance scale plus 15% of capped summed radii. Combine coverage with relative colour and reliability. Keep affinities ≥0.09, one vote per owner on each side. Pairwise distances should be preserved (12 cm scale); separation between 15 and 70 cm gradually increases weight. Missing parts do not count as contradictions. G vs P tests the incremental object term, not just G vs CL.
- [Contradiction and deferral](../../../../crossmaps_dino_experimental/collab_witness30.py): on a successful measured pose project a uniform grid in both directions. Require 128 depth-consistent samples in each direction (0.12–12 m, five-point target depth agreement within 5 cm + 1.2% range). A veto needs either coherent colour disagreement over ≥0.9 m in both projections, or a registered two-tone pattern conflict in both. The former uses log-colour residuals >0.55 after removing a common shift, at least 24 samples and ≥4% of overlap within 0.22 of the changed-colour median. The latter requires a ≥0.4 m near-flat patch with ≥256 valid samples, high contrast in both views (≥70 and 3:1), >2% opposing bright/dark flips each way even allowing 25 small pixel shifts. Not OCR. No room names, robot IDs or truth. Appearance changes or moving items can also trigger a disagreement.
- S and X additionally withhold a match with one-way pattern disagreement or ≥92% of matched samples explained by two planes at 3.5 cm in both directions. This is abstention, not negative evidence. Insufficient samples do not veto. Deferred fits cannot support a confirmation, but do not change the search history. They are not retroactively rescued here.

## Measurement

[Judge](../../probes/landmark_score30.py): check all 104 sealed primary outputs before loading references. CL and U reproduced E29 CL and A queries, native fits, retained rows, byte totals, proofs, components and final poses on all 13 recordings. Same 10 cm / 5° hit criterion on unique successful query–peer pairs. Correct direct pairs require a jointly correct proof. First decisions are directional. Proof counts can reuse evidence; factors count unique contributing image pairs. Indoor team RMSE uses one rigid fit per scene over the whole team, then equal weight per scene. No averaging over only connected scenes. Twin clips use exclusion bounds only: unknown does not count as correct. Do not pool clips with indoor teams or maze runs.

## Results

| At fixed traffic | Indoor hits / 3,564 | Team cm | Moving clips with wrong proof / 4 | Maze hits / 170 | Maze wrong factors | Maze cm |
|---|---:|---:|---:|---:|---:|---:|
| CL | 819 | 4.966 | 1 | 143 | 13 | 6.77 |
| V | 819 | 4.967 | 0 | 143 | 13 | 6.77 |
| P | 835 | 5.031 | 0 | 143 | 11 | 6.41 |
| G | 834 | 5.047 | 0 | 143 | 11 | 6.41 |
| S | 809 | 5.110 | 0 | 140 | 0 | 2.14 |
| R (follow-up) | 813 | 5.105 | 0 | 140 | 0 | 2.14 |

- Indoor: each 376,929,273 bytes, 5,503 checks, 23/24 direct, 5/5 teams, no wrong link. G changed 156 of 835 eligible choices. Relative to CL it gained 20 hits and lost five. P gained 18 and lost two. Relative to P, G gained five but lost six. No evidence that object geometry specifically improves on pose/depth. S withheld 40 fits, losing 25 hits (24 on Aria). Do not count individual hits as independent samples; these five scenes share features across many queries.
- Moving negatives: each capped policy made 27 checks for 3,859,500 bytes. V blocked the one false CL confirmation with no drop in indoor hit count. Unrestricted stress (74 checks for 13,014,766 bytes each) is harder: U → W → X reduces clips with false proofs from 4 → 1 → 0, wrong proofs 15 → 4 → 0 and unscored proofs 10 → 10 → 0. W had no wrong **first** confirmation, yet failed later. X abstained completely. No original stationary confirmations. These clips cannot test a genuine later rendezvous.
- [Five positive maze controls](maze.json), using [the E27 grids](../object-guided-scene-20261217/README.md) only to answer purchased checks. Each 938 checks and 68,507,963 bytes. Pool 552 retained camera poses, not the indoor evaluation. 170 of 547 queries have a matching opportunity. All five drives linked with all ten first decisions correct, but later bad factors affected two drives under CL. S cuts camera RMSE from 7.26 to 2.01 cm (46640) and 13.41 to 2.31 cm (55392). The other three regress, especially 53854 (1.99 to 2.69 cm), which lost all three hits missing under S. This gain came from deferral, not the object term.

## H39 · Can an established alignment admit a planar view?

After the primary result, [replay](../../probes/landmark_prior30.py) S and X as R and Y, preserving the full request trace. Permit only a **new**, planar-only deferral when two non-deferred camera fits have already established a proof in the same direction. Both must predict the current camera within 7.5 cm and 3°, neither may use the current target exposure, and the proof must have arrived strictly earlier. Never reconsider the past, override a contradiction, or bootstrap from a deferred fit.

[Exploratory results](prior.json): 36 additional sealed predictions on the same recordings. R restored ten indoor fits (four hits), none in the maze and none in negative clips. Unrestricted Y restored 13 fits (six hits, 1,021 → 1,027) indoors, still below U/W (1,046); all three policies and X reach 22/24 pairs. In the maze Y restored the three missing hits (149 → 152), matching U and W while keeping zero wrong factors vs 18 and pooled camera error of 1.68 vs 5.86 cm. Y also remained silent in moving negatives. Unrestricted results are not comparisons under the cap.

**Decision:** leave production acceptance unchanged. Keep the cheaper conceptual control P. Freeze checks and test unseen lookalikes followed by true overlap on the same route, measuring time to the first correct proof, false links before overlap, later contamination and compute. Do not select thresholds on that test.

## Reproduce

Use the E29 dependencies and paths, with the original sealed E28 indoor run as INDOOR, E27 native grid root as DRIVES, and three separate empty output directories OUT, MZ and PRIOR. Run from repository root with the E29 PYTHONPATH, one BLAS thread, four verifier workers by default. Per-scene predictions must finish before the corresponding score step. No raw inputs, credentials or per-query archives are included here.

```sh
for scene in Apart-0 Apart-2 Office-2 room0 room1 twin_10174_hold twin_10174_moving twin_6905_hold twin_6905_moving twin_6906_hold twin_6906_moving twin_9083_hold twin_9083_moving
do
  python -m landmark_replay30 "$INDOOR" "$OUT" "$scene"
done
python -m landmark_score30 "$INDOOR" "$OUT" --out "$OUT/scores.json"
python -m landmark_score30 "$INDOOR" "$OUT" --check "$OUT/scores.json"
for stage in predict score check
do
  python -m landmark_maze30 "$stage" "$DRIVES" "$MZ"
done
for stage in predict score check
do
  python -m landmark_prior30 "$stage" "$INDOOR" "$OUT" "$DRIVES" "$MZ" "$PRIOR"
done
python -m unittest test_indoor_arms28 test_indoor_score28 test_replica28 test_scene_pipeline27 test_scene_backend27 test_scene_maze27 test_scene_outdoor27 test_graph_stream25 test_indoor_predict28 test_memory29 test_memory_score29 test_hypotheses29 test_distributed29 test_landmarks30 test_witness30 test_landmark_score30 test_cached_layout30 test_landmark_prior30
```

Check re-scores the sealed predictions against their local report. Compare scores and paired changes to the records here; machine-specific seals are provenance, not performance.
