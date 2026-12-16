# E25 · A past-only replay of Kimera-Multi Outdoor

16 Dec 2026. **Development set**. E24 batch rebuild was stopped before
scoring when the question changed. Nothing from E24 feeds this run.

## Result: local travel improved, matching coverage fell

Best **exploratory** six-drive result: retain nominal matching, apply
past-only travel correction to the local pose-graph steps. The primary
test, which corrected both the submaps and path, disconnected **hathor**.
Do not report a six-drive ATE for that test. No method used E23’s drive-wide
scale. The shared schedule is itself selected on corrected motion: nominal
is a controlled ablation, not an independent deployable uncalibrated baseline.

| Receipt replay | Nominal | Calibrate everywhere | Calibrate graph steps only |
| --- | ---: | ---: | ---: |
| Largest component | 6/6 | 5/6 | 6/6 |
| Direct pairs with a proof | 8/15 | 4/15 | 8/15 |
| First decisions, correct / wrong / unknown (30 directions) | 7 / 0 / 1 | 4 / 0 / 0 | 7 / 0 / 1 |
| All proofs, correct / wrong / unknown | 37 / 0 / 13 | 8 / 0 / 0 | 37 / 0 / 13 |
| Inserted factors, correct / wrong / unknown | 42 / 0 / 4 | 12 / 0 / 0 | 42 / 0 / 4 |
| Factor translation / angle RMSE on scored subset | 0.385 m / 0.83° | 0.263 m / 0.95° | 0.385 m / 0.83° |
| Six-drive final centre RMSE, 566 positions | 11.97 m | unavailable | 4.17 m |
| Six-drive final dense RMSE, 32,351 positions | 11.21 m | unavailable | 4.23 m |
| Same five drives, 463 centres | 10.97 m | 4.35 m | 3.55 m |
| Same five drives, 27,249 dense positions | 10.54 m | 4.40 m | 3.52 m |
| Fresh peer estimates / 2,431 opportunities | 702 | 375 | 702 |
| Relative translation RMSE at release (scored) | 12.44 m (684) | 7.73 m (366) | 7.95 m (684) |
| Same 364 scored release events | 12.96 m | 7.75 m | 8.21 m |

A later scored proof supported each of the eight distinct nominal links,
including the initial unscorable sparkal2→sparkal1 join. This does **not**
prove the first decision or the four unscored factors were correct.
Separate reference rules: bounded interpolation for poses vs nearest
timestamps for ATE. The five-drive comparison restricts scoring, not
inference. It is not a five-drive rerun. The 2,850 ordered snapshot-peer
opportunities include 419 without recent motion. The relative-pose
diagnostic measures different recorded runs on a replay clock, not a
simultaneous field experiment. It does not get the final trajectory fit.
Only 14/684 scored current poses in the split run met 1 m / 5°.

### Where we lost matches

* Out of 133,524 distinct cross-drive centre pairs, 5,079 lack at least
  one reference. Of 449 eligible pairs (≤10 m and intersecting top-down
  fields of view), 251 were requested. The blind channels produced at
  least one correct fit for 132 of 449 nominal, 128 calibrated. These
  are unions of correct candidate fits, **not** accepted links or a
  single solver's success rate. There were 5,644 directed requests.
* Supplying all 449 eligible pairs to the evaluator separately produced
  a correct fit in at least one of the three submap channels for 184 vs
  178. The texture solver alone returned 170 correct and 3 wrong vs
  169 correct and 2 wrong. The oracle-selected cohort is not discovery.
* 48 of the 50 nominal proofs used texture, one RGB-D, one near layout.
  Of the exact same proof combinations evaluated after correction, 45
  failed the 18 cm translation check, three lost a fit and two survived.
  Six new combinations passed. Seven of the resulting eight proofs used
  texture, one RGB-D. No causal evidence here of a gain from persistent
  object identity. The next question is whether short-range agreement
  can be checked in a stable frame without forcing the same motion
  model on the longer trajectory. Validate on new routes before adoption.
* The recorder clock added 15 reverse requests at time zero versus
  sensor time, **no new unordered pairs or graph factors**. The centre
  and dense trajectory scores were unchanged. Removing later measurements
  reproduced the earlier motion, every snapshot and the request, proof,
  factor and released-position prefixes. The midpoint geometric refit
  reproduced all 2,804 earlier requests per motion arm without later maps.

[Machine-readable results](summary.json) include both clocks, individual
drive scores, first links, false/unknown breakdown, input and prediction
digests. Verify after replay with
`python3 "$p/graph_report25.py" "$JOB" --check simulation/gazebo/baselines/object-guided-kimera-causal-20261216/summary.json`.
This checks the sealed run; timings and serialized file hashes can differ
across machines. Not a held-out score, throughput result, native ROMAN
comparison, or deployment to hardware.

## Protocol set before rerunning

* All six E17 full 6 Hz paired sensor streams, first eligible synchronized
  image is each drive's time origin. The clocks are intentionally replayed
  alongside each other; this is not evidence that these sessions overlapped
  in real time. Simulate immediate delivery, not real compute/network latency.
* A pose may be released only after all inputs including interpolation
  brackets. No fit to future wheel delay, gyro bias or travel scale.
  Estimate travel from past local depth and bearing votes, use only on
  subsequent increments. First centre then >10 m displacement or >50 s.
* Freeze each submap on release. No later track updates, surfaces or
  descriptors in that snapshot. Use available frames only for matching,
  including reciprocal texture search. Do not query drive-wide neighbours.
  At each new centre ask up to two global DINO choices per already
  available peer. No unused budget is backfilled. No reference shortlist.
* Compare causal proposals and two-fit decisions. Keep geometric thresholds
  and distinct-evidence checks, expose channel ablations. Score both the
  first complete decision per direction and every proof and unique factor.
  Report misses, unknowns, disconnected drives and spurious joins.
* Pose-graph confirmation cannot precede evidence. Freeze live outputs
  before the next release. Distinguish retrospective reoptimization from
  as-released positions. No disconnected pose is filled by a later link.
* Score only after freezing. Include actual coverage and denominators;
  a new centre schedule is not the fixed E23 comparison. Known-overlap
  tests are separate from discovery. No SOTA or held-out claim.

## Amendments before looking at reference scores

1. Recover actual ROS recording times from the original bags. The E17
   sensor cache alone cannot distinguish capture from receipt. Treat
   receipt replay as primary, the sensor-clock version as a sensitivity
   check. The starts are still simulated, as is zero compute/network delay.
2. The sensor-time control showed that corrected motion inside every
   submap left a drive isolated, while the nominal map connected all six.
   As a separate diagnostic, keep each nominal proof at its original
   decision time and use calibrated local steps only in the pose graph.
   No references, future proof transfers, recalibration, graph-based
   proposal search or threshold tuning. This arm was added after observing
   connectivity, not specified before the replay. Do not select a winner
   from this dataset and present it as a new independent result.

## What can prove a match?

This is a **new causal protocol**, not an isolated change to E23.
E20–23 used archive-wide retrieval and/or later views; E23 also fixed
135 known factors and applied travel scale retrospectively. E25 does
not backfill empty query slots, use cross-session future neighbours,
import a full-drive graph, or run the offline rescues. No global
appearance rank computed at the end of a drive can promote an old pose.
The Outdoor research path does not run the live dashboard's whole
semantic segmentation stack.

The unit of retrieval is a centre ordered by release, the unit of a fit
is one requested image pair, and a proof is two fits in a single channel
and search direction. A→B and B→A count separately out of 30. Each of 15
undirected drive pairs may have several proofs. A proof inserts at most
two previously unused centre-to-centre factors. Proofs are not independent
trials. No pooling of lone fits across channels.

* Image: E17 RGB-D verification. Texture: reciprocal RootSIFT ≥0.90
  between the two available near snapshots. Use E20 consensus with
  inliers from at least two captures on each drive; ≥8 inliers or ≥4
  with compatible uprights spanning ≥4 m. Require horizontal fitted range
  ≤10 m for both poses to confirm (not for their standalone pose scores).
* Layout: E13 near and E19 wide geometric fits. At least five matched
  landmarks, 0.4 m second-axis spread, ≤0.18 m residual RMS and ≥1.2×
  rival score. Wide adds a margin >1, stability and rigidity checks.
* All: four distinct centres; on at least one drive ≥12 cm or ≥6°
  **and** ≥0.12 normalized thumbnail change. E20 comparison at the four
  endpoints, ≤18 cm and ≤7°. Require disjoint capture sets on each side
  for submap fits. That is not proof of distinct physical objects.
  First fully supported decision wins; keep later new factors too.
* Use E21 Pose3 factors and residual directions with a per-component
  gauge. Apply a proof only at its second request. No optimization of a
  previous trajectory prefix can update its saved scores. The live-style
  relative pose uses a newly released centre and the peer's last released
  body pose (≤500 ms old on the simulated clock), scored at their own
  exposure times. Report coverage as well as error. The end-of-drive
  trajectory can legitimately refit older poses; interpolation of these
  corrections is for final dense scoring only.
* Reference poses first enter the evaluator. As in E20, score blind
  requests query→peer at ≤1 m and ≤5°. Both fits must pass. Report
  unknowns separately. A trajectory gets one rigid alignment
  (no scale estimation) per connected component, ≤100 ms nearest time.
  Do not call a disconnected score a six-drive result.

## Replay from the original sensor streams

* [Local motion](MOTION.md), [packet availability](RECEIPT.md),
  [trailing snapshots](PARTS.md), [DINO and RGB-D](SEARCH.md).
* Use the E17 unmodified 6 Hz raw blocks under `JOB/raw/<drive>` (not
  E17 poses, centres or links), the matching six original ROS1 recordings
  as `BAGS/<drive>.bag`, and the six official WXYZ reference CSVs under
  `LABELS`. Use a fresh job, E17 Python environment plus E21's GTSAM/evo,
  the repository root and the same DINO weights. BLAS threads = 1. No GPU
  is used for trajectory fitting. Reusing the raw sensor blocks is not
  reuse of a map. All derived files go outside the repository.
* No predictor takes a reference path. Bag scans, SHA checks and precomputed
  independent fits are replay infrastructure. Time windows for local
  geometry use the sensor timeline; the ROS receipt clock schedules when
  those immutable snapshots can be published, requested and used.
  Peer availability is idealized; delivery latency, outages, CPU queues
  and independent wall clocks are not measured here.

```sh
p=simulation/gazebo/probes
export PYTHONPATH="$p:simulation/gazebo:crossmaps_dino_experimental/tests:crossmaps_dino_experimental:$PYTHONPATH"
python3 "$p/graph_motion25.py" "$JOB" --workers 6
python3 "$p/graph_motion25.py" "$JOB" --audit --workers 2
python3 "$p/graph_receipt25.py" "$JOB" --bags "$BAGS"
for name in acl_jackal acl_jackal2 sparkal1 sparkal2 hathor thoth
do
  python3 "$p/graph_centres25.py" "$JOB" "$name"
done
python3 "$p/graph_detect25.py" "$JOB" --workers 8
for option in '' '--raw'
do
  python3 "$p/graph_parts25.py" "$JOB" $option
  python3 "$p/graph_parts25.py" "$JOB" --check-prefixes $option
done
python3 "$p/graph_search25.py" "$JOB"
python3 "$p/graph_search25.py" "$JOB" --audit
python3 "$p/graph_search25.py" "$JOB" --verify --workers 7
python3 "$p/graph_rerank25.py" "$JOB" --workers 4
c++ -O3 -std=c++17 -dynamiclib "$p/graph_edges19.cpp" -o "$JOB/edges.dylib"
for name in results received
do
  r="$JOB/$name"
  clock=''
  if [ "$name" = received ]
  then
    clock=--received
  fi
  python3 "$p/graph_match25.py" "$JOB" "$JOB/edges.dylib" "$r/online.json" $clock
  python3 "$p/graph_match25.py" "$JOB" "$JOB/edges.dylib" "$r/raw.json" --raw $clock
  python3 "$p/graph_stream25.py" "$JOB" "$r/online-frozen.json" $clock
  python3 "$p/graph_stream25.py" "$JOB" "$r/raw-frozen.json" --raw $clock
  python3 "$p/graph_prefix25.py" "$JOB" "$JOB/edges.dylib" "$r/audit.json" $clock
  python3 "$p/graph_current25.py" "$JOB" $clock
  python3 "$p/graph_split25.py" "$JOB" $clock
done
python3 "$p/graph_assess25.py" "$JOB" "$LABELS" "$JOB/edges.dylib" "$JOB/received/score.json" --received
python3 "$p/graph_assess25.py" "$JOB" "$LABELS" "$JOB/edges.dylib" "$JOB/results/score.json"
python3 -m unittest discover -s "$p" -p 'test_graph_*25.py'
```

The two rankers are the same algorithm with different input release times.
Only an **identical ordered image pair** can reuse an RGB-D verification.
Other pairs must be verified afresh. The primary replay never scores a
nominally earlier request just because the sensor-clock control made it.
The optional supplied-pair test in the evaluator is oracle-assisted in
**pair selection**; it cannot create a single factor or influence ranking.
