# E18 · Can the rest of the scene rescue a rejected pose?

Development replay on E17's six full Kimera-Multi Outdoor drives. E17 motivated
the test, so this is not an independent dataset. No live thresholds change.

## Plan before scoring the new rules

- Keep E17's extraction, 600 submaps, every raw hypothesis, all accepted
  poses, ordered requests, visual priority and two-view agreement test.
  Recover **the original transformation**, never fit it to the label. No
  correction by dense ICP in either arm. No new peer requests. This is
  offline access to both full archives, not an equal-bytes radio experiment.
- Predict on all rejected finite layouts before loading eligibility or truth.
  First reproduce E17, then compare admitting every rejection, retaining
  everything except direct E2 scene conflicts, and requiring **positive**
  corroboration. A clear-space contradiction blocks any added match.
  A veto alone cannot distinguish absent information from a real match.
- Three sources of positive evidence: neighbouring views (two mutual top-3
  DINO image neighbours within 6 m and 30° of the predicted cameras, with
  6 m baseline on each side inside the 15 m window); spatially separated
  semantic part correspondences; or textured 3D patches away from the
  upright tracks that proposed the pose. Compare individual sources, union
  and at least two agreeing sources. The texture check is the primary
  metric witness. Measure rather than assume that the other cues help.
  Check a stricter texture rule too: require distinctive matches against
  the entire local patch gallery, with and without the veto.
- Use the original 522 supplied pairs to count recoveries among the 119
  correct rejections and errors among the 65 wrong ones. Keep misses.
  Also measure distant outputs across the entire archive. Replay **both**
  6,000-request schedules (DINO and dual) to distinguish individual errors
  from wrong first two-view decisions in 30 directions. Inspect all agreeing
  pairs too: an earlier hit could otherwise conceal a late false confirmation.
  Count unlabelled results separately. Reversed requests, adjacent frames
  and overlapping submaps are dependent, not independent trials.

## Result and decision

Choose **close_dino** for an unseen-route test, not deployment. This
exploratory rule recovered **41/119** (34.5%) with **zero new wrong
estimates** on supplied pairs. On both blind schedules there were no wrong
first confirmations and no wrong potential agreements even after the first.
It keeps the direct scene veto. Removing the veto recovered **42/119**, but
did not change the first decisions. The veto's cost here is one good pose;
there was no measured safety benefit to that veto in this combination.

- The original controls reproduced all 522 scores and both schedules. Of
  the 200 correct, 65 wrong and 257 absent raw estimates, E17 retained 81
  correct and no wrong ones. The selected rule gives 122/522, 400 misses.
  Per heading: 78→119 of 435, 0→0 of 52, 3→3 of 35. Balanced success:
  8.83→11.98%. At 10 cm / 5° both have just 5 correct estimates.
- Search was unchanged. Whole-image DINO went from 139 to 195 right
  individual fits, still 5 wrong. Correct first confirmations rose from
  14 to 17/30 (8 to 10 unordered drive pairs). Dual image / graph ranking
  went from 102 to 141 right, still 8 wrong, 12 to 16/30 correct first
  (7 to 10 unordered pairs). Remaining directions abstained. No unknowns
  among those returned fits. Do not sum reversed searches or the two arms.
- **What helped:** the tight texture test plus neighbouring image votes
  recovered 40; adding segmented parts as another DINO route bought only
  one more. Parts combined with tight texture alone recovered two. This
  is evidence for checking nearby views, not for persistent semantic IDs.
- The primary local texture test failed badly. Even the distinctive version,
  which recovered 88 and had no first errors, admitted three wrong poses
  among the 522 and would permit wrong agreements later. After inspecting
  failures, we tested the existing 18 cm tolerance at both centres, then
  required DINO too. These are exploratory choices made on this dataset.
  The final three rows isolate which ingredients mattered. Freeze before
  reuse on new routes; rerun moving twins and check wide heading differences.

## Audit

Supplied = extra correct / wrong on known overlaps. Archive = extra correct /
wrong / unknown across **all** 35,224 rejected finite hypotheses in canonical
direction. The supplied set is a subset, not an additional experiment. First =
right / wrong directions of 30 per request schedule. Last column counts all
possible wrong two-view supports (DINO / dual), including any after a decision;
not a count of actual merges. A support with either pose wrong is wrong;
otherwise a missing reference makes it unknown.

| Rule | Supplied | Archive | DINO first | Dual first | Wrong supports |
| --- | ---: | ---: | ---: | ---: | ---: |
| original | 0 / 0 | 0 / 0 / 0 | 14 / 0 | 12 / 0 | 0 / 0 |
| raw | 119 / 65 | 165 / 34644 / 415 | 4 / 26 | 2 / 28 | 281 / 219 |
| veto_only | 118 / 63 | 164 / 34040 / 406 | 5 / 25 | 2 / 28 | 270 / 210 |
| sequence | 64 / 1 | 79 / 29 / 0 | 17 / 2 | 16 / 2 | 9 / 6 |
| parts | 6 / 0 | 7 / 3 / 0 | 14 / 0 | 12 / 0 | 0 / 0 |
| texture | 113 / 33 | 154 / 9995 / 121 | 8 / 19 | 11 / 17 | 69 / 56 |
| any_cue | 115 / 33 | 158 / 10005 / 121 | 8 / 19 | 11 / 17 | 71 / 58 |
| two_cues | 66 / 1 | 80 / 22 / 0 | 19 / 0 | 17 / 1 | 7 / 4 |
| distinctive_no_veto | 89 / 3 | 115 / 31 / 1 | 19 / 0 | 19 / 0 | 8 / 10 |
| distinctive | 88 / 3 | 114 / 31 / 1 | 19 / 0 | 19 / 0 | 7 / 9 |
| close | 58 / 0 | 74 / 6 / 0 | 18 / 0 | 17 / 0 | 5 / 5 |
| close_or_parts | 62 / 0 | 79 / 9 / 0 | 18 / 0 | 17 / 0 | 5 / 5 |
| distinctive_dino | 55 / 1 | 66 / 2 / 0 | 19 / 0 | 18 / 0 | 2 / 0 |
| close_dino | 41 / 0 | 48 / 0 / 0 | 17 / 0 | 16 / 0 | 0 / 0 |
| close_views | 40 / 0 | 47 / 0 / 0 | 17 / 0 | 16 / 0 | 0 / 0 |
| close_parts | 2 / 0 | 2 / 0 / 0 | 14 / 0 | 12 / 0 | 0 / 0 |
| close_dino_no_veto | 42 / 0 | 49 / 0 / 0 | 17 / 0 | 16 / 0 | 0 / 0 |

The primary study ends at `distinctive`. The [aggregate](summary.json)
retains ungraded counts, headings, individual errors, potential agreements,
far outputs (≥30 m), and input and decision hashes. No trajectories or images.
There are still 93 pre-existing layout outputs among 142,572 distant pairs in
`close_dino`; these are not confirmed links. The direct scene test had
at least one testable part for only 3,958 of 35,224 hypotheses; it vetoed 614.

## Decision boundaries

- E17's first nonempty estimate wins (visual RGB-D before admitted upright
  layouts). Only a missing estimate permits a rescue. E2's direct two-frame
  depth/appearance veto is symmetric. No multi-frame history here. A missing
  or occluded part is not a contradiction. See `collab_scene_context.assess`.
- Parts: 3D medians of non-recognition-only segments with quality ≥0.3.
  Exclude upright neighbourhoods of radius max(0.5 m, width/2 + 0.2 m).
  Mutual DINO cosine ≥0.8, cosine distance <90% of the runner-up in
  each direction, 3D residual ≤0.5 m. Require two matches spanning ≥3 m
  on each side with span disagreement ≤0.35 m.
- Texture: sample at 2.5 m translation or 25° optical-axis change. Up to
  192 depth-backed RootSIFT corners per view (2,611 sampled views).
  Exclude points within 0.6 m horizontally of upright centres. Use mutual
  best patches with cosine ≥0.90 within 0.75 m of the seed projection;
  suppress neighbours within 0.75 m on either side. Require ≥4 patches,
  ≥2 captures per side and ≥4 m span. Refit in the ground plane for
  checking only. Maximum disagreement at either centre ≤0.65 m, yaw ≤3°.
- Distinctive: mutual nearest across the whole submap, descriptor distance
  ≤0.85× the best rival outside 0.75 m in each direction, and a 30 cm
  planar inlier test before refitting. Close: also require the maximum
  centre displacement ≤0.18 m. DINO means neighbouring images OR parts.
  The two-cue test counts the original three, not variants of texture.
- The final two-view rule is unchanged: map transforms agree within 18 cm
  and 7° at their original origins, at least one camera moves ≥12 cm or
  turns ≥6° and changes thumbnail by ≥0.12. This is separate from checking
  an individual layout locally. The first agreeing pair is scored; the
  full diagnostic also tests every possible pair, even ones sharing a view.
  Use ≤1 m and ≤5° against reference poses for grading both members.
  All pairs in this experiment share sensors and local motion estimates.
  The neighbourhood may include later captures; no claim about online
  speed, independence, latency or communication savings.

## Reproduce

Use the [E17 environment and sealed job](../object-guided-kimera-full-20261216/README.md)
including the working-tree scene modules, raw blocks and survey features.
From the repository root, with the E17 dependencies, simulation/gazebo,
simulation/gazebo/probes and crossmaps_dino_experimental on PYTHONPATH,
set JOB to that external job, FLAGS to a new empty directory and LABELS
to the external reference root. Use single-thread BLAS and OpenCV.
Predictions do not read reference poses. Do not copy raw data to the repository.

```sh
python3 simulation/gazebo/probes/full_rescue.py "$JOB" "$FLAGS/views.npz" views
python3 simulation/gazebo/probes/full_rescue.py "$JOB" "$FLAGS/parts.npz" parts
python3 simulation/gazebo/probes/full_rescue.py "$JOB" "$FLAGS/texture.npz" texture --cache "$FLAGS/anchors.npz"
python3 simulation/gazebo/probes/full_rescue_score.py "$JOB" "$LABELS" "$FLAGS" --check simulation/gazebo/baselines/object-guided-kimera-rescue-20261216/summary.json
python3 -m unittest test_full_rescue test_scene_semantic test_scene_witness
```

The scorer validates the E17 job and cohort, reproduces both original
controls, checks the first agreement against E17's implementation and
compares the aggregate including file hashes. Use `--out` instead of
`--check` with a new filename to record a separate reproduction.
