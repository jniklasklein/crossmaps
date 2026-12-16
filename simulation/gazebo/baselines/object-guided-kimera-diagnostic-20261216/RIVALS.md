# E22 · Can one more local observation resolve two competing placements?

This is a held-out evidence experiment, not a change to the mapper, E21
trajectory optimization or the ROMAN evaluation. One trial is **one
query centre and one other drive**, not one accepted loop or drive pair.
Centres in nearby trials can share evidence. Do not treat them as independent.

## Result · most rivals were both wrong

The six drives yielded 24,632 E19 proposals from 147,834 centre pairs.
Of 995 query/partner combinations with at least one proposal, 841 had two
distinct placements (all 15 drive pairs represented). On those 841:

- **655 neither right**, 171 only the top right, four only the second
  right, none both right, 11 incomplete labels.
- **No schedule recovered any of the four** true second choices. Querying
  maximal disagreement was worse than querying similar views with DINO.
  Keep the null decision. Do not promote this challenger strategy.

| Scheduling | Geometry | + DINO | + shuffled DINO | + CLIP | + shuffled CLIP |
|---|---:|---:|---:|---:|---:|
| Archive order | 25 / 21 | 8 / 4 | 0 / 0 | 3 / 1 | 0 / 0 |
| Similar image | 34 / 17 | 14 / 0 | 1 / 0 | 5 / 1 | 0 / 0 |
| Pose disagreement | 18 / 26 | 3 / 0 | 0 / 0 | 7 / 1 | 1 / 1 |

Cells are correct / wrong returned placements. All unreturned trials
are abstentions; none of these returned placements lacked labels.
Forcing the highest geometric score regardless of evidence: 173 correct,
662 wrong, six unknown. For similar-image scheduling, DINO discarded all
17 wrong geometry successes **and 20 correct ones**. Fourteen right with
827 abstentions is a weak-coverage result, not a claim of zero future risk.

Frustum visibility alone is a poor proxy for a usable witness. Disagreement
created 10,157 in-frustum point requests but only 478 measured replies;
similar images produced 493 replies from 8,503 requests. Of 1,682 pose
hypotheses, 78 had at least one similar-view DINO vote, 37 had two or more,
and only 14 had two independent votes under our rules. All replies had an
alternative descriptor for the shuffle. No branch had both poses passing.
The experimental budget totals 24,974,336 additional bytes per schedule.
[Full counters and input hashes](rivals.json) include paired changes.

## Frozen protocol

1. Keep E19's flat geometric proposals (at least four upright tracks), before
   the acceptance gates. For each canonical source centre B and earlier
   target drive A, take the highest edge score and the highest remaining
   score predicting a placement of B in A's odometry frame differing by
   more than 1 m or 5°. Keep the original poses, never a refit. Include
   trials where neither option is correct. Do not pick trials by overlap.
2. Read E17's already computed centre masks with measured depth and both
   DINO and CLIP vectors. Use one sample nearest the median per owner per
   exposure (highest quality usable mask, quality ≥0.3, ≥3 samples at
   0.4–10 m). Exclude recognition-only masks and the same categories as
   E17. Within 30 m and ±150 s of each centre, exclude **every capture**
   in either matched track set on its respective drive. Remove parts within
   max(0.6 m, half width + 0.2 m) in plan view of any matched upright.
   The held-out features may share local odometry or upstream perception
   with the proposals. No claim of independent sensor noise.
3. B predicts a measured point under both poses. A's camera headers give
   potential visibility, never support. Rank only points falling in at least
   one target frustum. Passive takes archive order; similar takes the best
   global DINO cosine across possible views; disagreement prefers points
   testable under both hypotheses, then largest separation in A's frame.
   Each schedule takes up to eight distinct owners, distinct exposures
   first. No remote depth or part descriptors enter the schedule.
4. For each selected point and pose, A returns its closest eligible part
   within 0.5 m, requiring ≥5/9 measured depths within 0.5 m at the predicted
   pixel. An occlusion or no data casts no vote. Compare geometry alone to
   adding DINO or CLIP cosine ≥0.8, or cyclically rotating those descriptors
   over eligible owners in each target frame. Singletons cannot rotate.
   CLIP is an image vector here, not a ground-truth semantic label.
5. Require two votes with distinct owners and exposures, camera centres
   ≥3 m apart and parts ≥3 m apart horizontally, **on each side**. Accept
   only if exactly one pose passes. Both or neither means abstain.
   Force-top is a diagnostic without witnesses, not the E21 baseline.
   Seal choices before loading labels; score returned centre transforms at
   ≤1 m and ≤5°. Unknown labels are separate, never negatives.

The three schedules pay for the same padded 8 × 2 point probes per trial.
Model 32 B request + 32 B reply metadata + 384 DINO and 512 CLIP float16
values per probe, including negative or unused slots: **29,696 B/trial**.
The geometry arm ignores the vectors. This is an incremental payload
allowance with a common cached index (graph, fit provenance, calibration,
capture poses/times and global descriptors). Index construction, radio
headers, traffic to provision that cache and compute are not measured.

## Reproduce

Use the E21 Python environment, from the repository root, with the
six-drive E17 job, E19 flat.npz directory and matching label CSV directory.
The prediction digest is emitted before the evaluation opens labels.
Omit --check and choose a fresh output filename to create a new report.

```sh
python simulation/gazebo/probes/test_graph_rivals22.py
python simulation/gazebo/probes/graph_rivals22.py "$E17_JOB" "$E19_DIR" "$KIMERA_LABELS" simulation/gazebo/baselines/object-guided-kimera-diagnostic-20261216/rivals.json --check
```
