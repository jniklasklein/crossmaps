# E27 · Can local object graphs guide map alignment?

17 Dec 2026 · H28–H31 · Offline replay; the live mapper is unchanged.
[Scored aggregate and input/prediction digests](scores.json) · [Research brief](../../../../docs/object-guided-alignment/dist/index.html#question)

## Intervention

One [index, packet and verification path](../../../../crossmaps_dino_experimental/collab_scene_pipeline.py), [release schedule](../../probes/scene_replay27.py) and [camera optimizer](../../probes/scene_backend27.py).
The rows are nested, not five independent proposals.

- **A** – publish whole-view DINO descriptors. Rank by image similarity.
- **B** – replace that descriptor with local objects pointing to their observing keyframes. Carry entity or fallback segment IDs only within a source. Each frame announces up to 24 surface observations. The existing ObjectIndex scores appearance with DINO and/or CLIP, blends direct evidence with up to three diverse prototypes per track (60:40), discounts common features and counts up to six one-to-one votes. A→B tests this bundle, not persistence alone.
- **C** – same packets and votes as B, weighted by consistency of distances and relative range gradients between co-visible parts. These are geometric relationships, not a graph of named global objects.
- **D** – keep C's shortlist. Check projected free-space and colour conflicts in both directions after a native fit. The existing scene rule requires a triangle with three distinct side/owner labels, minimum spacing 35 cm, span ≥90 cm. Only the two views, no historical veto, global IDs, room labels or learned acceptor.
- **E** – exactly D, but fetch colour residuals and compact part samples only after the grayscale/depth fit passes. No changes to the quality of evidence. A–C never request those extras.

One new query per released keyframe per already publishing peer. Co-release ties, no backfilling, fallback or future frames. Two candidate slots **maximum**, not two guaranteed checks or a fixed byte cap. Same native RGB-D thresholds (12 inliers, overlap 0.25, RMSE 0.065 m plus native checks), same local poses. Each confirmation needs two agreeing measurements in one direction, four different captures, a changed view on at least one side (12 cm or 6° plus normalized image change ≥0.12), agreement at the endpoints within 18 cm and 7°. Measurements may recur in later confirmations. Each unordered camera pair enters the final graph at most once. The E21 robust optimizer runs per connected component after the decisions; optimized poses never enter search. No shared identity is assumed or assigned by this test.

## Five complete maze runs

| Arm | Checks | Hits | Native fits right / wrong | Optimizer pairs right / wrong | Position RMSE cm | MB |
|:---|---:|---:|---:|---:|---:|---:|
| A | 1084 | 152/170 | 266 / 31 | 263 / 18 | 5.86 | 96.07 |
| B | 1082 | 161/170 | 276 / 16 | 276 / 7 | 3.21 | 101.90 |
| C | 1082 | 163/170 | 275 / 16 | 275 / 8 | 3.39 | 103.19 |
| D | 1082 | 163/170 | 275 / 16 | 275 / 8 | 3.39 | 167.32 |
| E | 1082 | 163/170 | 275 / 16 | 275 / 8 | 3.39 | 134.78 |

An eligible query has at least one available peer view yielding a correct native fit in the exhaustive E2 measurement grid (552 frames). A hit retains one such fit within 10 cm and 5° of exposure-time camera truth. This is query coverage, not physical overlap recall. Count the first confirmation per ordered robot pair separately: all ten were correct in every arm; later factors were **not** all correct. Pooled camera-centre RMSE uses one rigid SE(3) fit per connected team run, no scale and no independent per-drive alignment.

- **B vs A:** +13 hits, −4. Lower trajectory error in three runs, slightly higher in two. Most of the pooled effect comes from 46640 and 55392. B was 5.682 s later to the first correct pair in 46640; all other first-correct times matched A on the release clock.
- **C vs B:** +5, −3, one more bad optimizer pair. No evidence that adding layout alone improves final trajectories. D did not veto any C maze fit, including 16 wrong fits. 289/291 had at least one testable node.
- **E vs D:** 19.4% less maze payload, still more than C. Same decisions and poses on all inputs. Count compressed payload, application headers, announcements, requests and replies per recipient, with per-direction caching including failed attempts. Reliable instantaneous delivery; excludes networking overhead, optimization traffic and real timing. Not a radio deployment.

## Failure controls

- **Four paired twin-room clips, stationary then moving, cold starts.** Use E14’s conditional camera-distance bounds. A bound can disprove a fit, never certify one. A joint proof is wrong if either member is disproved; otherwise unscored. No first decisions at rest despite 20 wrong retained fits per arm. In motion, all arms had four demonstrably wrong first decisions across eight directions. A–C had four unresolved, D/E three unresolved and one abstention. Vetoing one wrong and two unresolved fits did not solve aliasing. These are not eight independent environments.
- **Kimera Outdoor transfer** uses all six E25 centre schedules, causal local motion and E26 upright crops, not the entire frame streams or a ROMAN comparison. 559 of 570 centres have reference poses. At 1 m / 5°, hits were 11 / 1 / 2 / 2 / 2; no exhaustive denominator. Only A confirmed a drive pair (one correct, largest component two). No team RMSE on disconnected outputs. Only 178 centres had object packets with usable observations, 53 had multiple tracks, none had a recurring track ID. The adapter supplies CLIP on frame-local clusters, not maze-quality persistent detections. In B–E 2,015 query/peer shortlists were empty; the reduced byte count is not evidence for a better tradeoff.

These are reused, correlated development data, not a held-out test. Do not select different arms per run. Next, isolate memory by resetting IDs vs carrying IDs with the same features and views on unseen routes, including repeated rooms; require adequate track coverage first. Keep verification and exchange settings fixed.

## Reproduce from the private captures

Use the 17 Dec research working tree with its E2/E14/E21/E25/E26 modules, NumPy, OpenCV, GTSAM and ROS benchmark dependencies. Some earlier research modules and the recordings are local to the working tree, not bundled with this report. Source digests are in `scores.json`. The adapters require the exact E2 maze cutoffs and E14 evidence archives in their original runtime roots, the E25 causal job (including `received`, `parts_raw`, `results` and `data`), and the E26 crop and CLIP archives. Run from repository root with a new output directory. Set `MAZE_BANK` to the stored E2 grid directory (or an empty directory for native regeneration), `OUTDOOR_JOB` to the E25 job, `CROSSMAPS_OUTDOOR_CROPS` to the E26 archive directory and `STUDY` to an existing empty root. Use a single BLAS thread.

```sh
export PYTHONPATH=simulation/gazebo/probes:simulation/gazebo:crossmaps_dino_experimental
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest test_scene_pipeline27 test_scene_backend27 test_scene_maze27 test_scene_outdoor27 test_graph_stream25
python3 -c 'from scene_maze27 import names; print(*names(),sep="\n")' |
while read -r run
do
  python3 -m scene_replay27 "$run" "$MAZE_BANK" "$STUDY/$run" || exit 1
done
python3 -m scene_replay27 outdoor "$OUTDOOR_JOB" "$STUDY/outdoor"
```

Only after all 14 seals exist, set `CROSSMAPS_OUTDOOR_LABELS` to the reference CSV directory. Use `--out` instead of `--check` for a new report.

```sh
python3 -m scene_score27 "$STUDY" "$MAZE_BANK" "$OUTDOOR_JOB" --check simulation/gazebo/baselines/object-guided-scene-20261217/scores.json
```

Prediction rechecks every scheduled cached positive and every hundredth scheduled position, and computes every uncached measurement (1,839 new on Outdoor). The verifier cache is never a nomination source. Quarter-prefix checks reject suffix-dependent rankings. C/D shortlists and D/E non-traffic predictions must agree. The judge rejects changed inputs and sealed predictions. Two passes agreed on all 70 predictions after removing empty query placeholders for not-yet-released peers from the first pass. The reported pass omits them by design. Source/prediction hashes are environment-specific; retain the reference file for comparison.
