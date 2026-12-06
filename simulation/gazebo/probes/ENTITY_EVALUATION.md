# Evaluating which object an entity represents

### Part grouping and proposal review (Nov 28)

[Four-arm benchmark, complete counts and replay command](../baselines/maze-v1-20261128/part-group-replay/README.md) · [DINO patch ablation](../baselines/maze-v1-20261128/dino-part-cues.md) · [marked decision images and audit](../baselines/maze-v1-20261128/witness-audit/README.md).

The simulator now records bounded per-capture `part_mask_pairs` from its existing eSAM masks and current measured segment pixels. Set `perception.record_part_mask_pairs` to opt in; the physical-rover config remains unchanged. Only local segment IDs and positive/negative votes are saved (at most 64 pairs), not masks or another set of images. A missing field means *not recorded*; an empty table means *no usable votes*. Source-local experimental groups are reversible derived hypotheses, **not** mutations to persistent segment IDs. No production threshold was relaxed.

On future completed maze trials the usual ground-truth report now separates active links from still-compatible proposals. The **Experimental part grouping · replay only** disclosure compares a fresh baseline graph to the guarded alternative on the same capture cohort and estimated poses, when the whole cohort has native mask metadata. This shadow comparison is not the historical map and has no effect on it. The identity inspector also stores the exact capture pairs and raw surface IDs supporting new decisions. Older decisions offer individual witness views only.

To isolate local assignment from downstream matching, run the **scoring-only** diagnostic:

```sh
python simulation/gazebo/probes/oracle_parts_diagnostic.py simulation/gazebo/.runtime/20261128-170245-54430
```

We replaced local IDs of confidently target-labeled surfaces with source-private synthetic IDs (never shared names) and left uncertain/structural observations and estimated geometry unchanged. This deliberately uses oracle labels, is *not* a deployable algorithm, and is not a mathematical upper bound: regrouping changes which views survive pooling and which proposals compete.

| Correct active object links / jointly visible objects (same fixed-pose replay) | Baseline | Oracle for already-identified surfaces | Oracle also assigns unlabeled segments |
|---|---:|---:|---:|
| Nov 27 · 120 frames | 0/48 | 0/48 | 0/48 |
| Nov 28 control · 123 frames | 2/48 | 1/48 | 1/48 |
| Nov 28 held-out · 115 frames | 2/48 | 1/48 | 2/48 |

In the 115-frame run, giving every confidently object-labeled segment an ID increased jointly supported local objects **from 12 to 27**, but the shared matcher still accepted just two: the potting crate stayed, a book appeared and the motor disappeared. The next experiment should preserve separate part/view witnesses inside a parent object, and score which cross-rover *parts* actually overlap before pooling whole-object geometry. More liberal identity merging alone does not solve this case.

In a scored rendezvous-maze run, `score_entities.py <simulation-run-dir>` uses
the exact SDF instance inventory, calibrated registered depth, and each retained
keyframe's independently associated simulator optical pose. It neither estimates
an alignment nor supplies labels to perception. See `object_truth.py` for
the physical grouping of multi-piece models; a bookcase is one object, the
individual books on it are separate. Walls and flooring are **structure**,
not a countable object or an automatic false positive in the underlying map.
Unknown geometry, occluded/inconsistent depth, and unsupported pixels abstain.

What the scores mean:

- A **visible object-view** is one distinct physical target in one retained
  capture with at least 0.075% of the sampled image occupied by depth-validated
  visible pixels. A second (more prominent) subset requires 0.5%. Even a missed
  object with no segment contributes to these denominators.
- A **segment observation** is the actual set of sparse 3-D support points a
  saved segment claimed in that capture. We reproject into that same camera.
  At least six samples, at least half of original support scoreable, and a 70%
  majority are required for an object or structure verdict. Mixed and unknown
  witnesses are reported separately. The original files did **not** retain
  dense prediction masks; these numbers are not mask IoU, pixel recall, or AP.
- **Coverage** is the share of visible object-views with a qualifying segment,
  or with such a segment carrying an entity ID. Multiple parts in one image
  cannot earn multiple detections of the same object. **Pairwise association**
  compares all pairs of confidently target-labeled sparse observations from
  different captures (different rovers for the collaborative score). Precision
  asks whether matching IDs really indicate the same object; recall asks
  whether observations of the same object have matching IDs. Missing IDs are
  separate singletons, not an artificial correct cluster. Absence of an
  observation is measured by coverage, not silently counted as a pair.
- **Fragmentation** counts modeled targets with multiple assigned IDs; a
  **conflated** ID has strong observations of two or more modeled targets.
  Dominant-label purity uses all classified witnesses (including structure)
  for IDs with any target support. A structure-only entity can be useful in a
  scene graph but cannot earn physical object-instance credit here.
- For each **effective cross-rover link** we score the two members' dominant
  classified witnesses (70% majority or abstain). Check the number of captures
  for *each* member; a singleton majority is weak evidence. Both-structure,
  wrong-target, correct-target, and unscored links are separate counts.
  Target-link precision excludes structural-only and unscored endpoints, and
  is null with no denominator. Jointly visible target recovery includes objects
  completely missed by either rover. The conditional figure reports how often
  an object with a local entity on **both** rovers was actually linked.
- These are correlated captures of one static scenario, not independent trials
  or evidence of performance on hardware/moving people. Scoring is retrospective
  over retained evidence; it does not measure continuous tracking, identity
  switches on dropped frames, or inference rate. Only objects in the explicit
  inventory can count toward instance recall.

### What the first baseline found

The Nov 27 maze (120 ground-truth captures; 55 modeled targets) provided
physical-target segment coverage of **91/327 views on A and 96/400 on B**.
The corresponding entity coverage was **28/327 and 54/400**. Even limiting
visibility to targets covering >=0.5% of the camera, A had 28 entity views
out of 251 and B had 54 out of 284. Missing tiny book spines alone cannot
explain the failures. Among confidently target-labeled witnesses, local
entity pair precision/recall were 50/50 and 50/539 for A, and 73/94 and
73/486 for B. Four B identities included observations of multiple physical
targets.

Of 48 objects visible to both cameras, only 15 had classified segments and
four had classified entities on both. One potting crate was correctly linked,
one returns table was linked to a bookcase, and two links were structural. The
table and bookcase verdict rests on only one classified capture per member.
This recording predates terminal membership snapshots: original capture-time
IDs are frozen at capture, but the link memberships are from a **later 126-frame
checkpoint**, not a reconstruction of the terminal graph. See
`../baselines/maze-v1-20261127/entities-sparse-support.json` for denominators,
per-target counts, abstentions and false merges.

### Paired matcher intervention

Use the project's ROS Python (it has OpenCV), e.g.
`python simulation/gazebo/probes/replay_entities.py <simulation-run-dir>`.
This compares the prior pooled test with capture-pair evidence on the **same
restored** graph, recent observation windows, effective local memberships and
starting historical decisions. Previously accepted links can remain effective
with a current matching capture; a new automatic promotion needs two pairs
with distinct views on each rover. Pooled overlap of objects observed at
different times isn't an independent second witness. This replay is not a fresh
live test, and does not reconstruct the causal history of the earlier run.

| Run / arm | Correct target links | Wrong target links | Structure-only | Unscored |
| --- | ---: | ---: | ---: | ---: |
| Nov 27, pooled | 1 | 1 | 2 | 0 |
| Nov 27, paired | 1 | 0 | 1 | 0 |
| Nov 28, pooled | 3 | 0 | 1 | 1 |
| Nov 28, paired | 2 | 0 | 0 | 1 |

The two arms above use retrospective local memberships, not the capture-only
Nov 27 baseline. The Nov 28 checkpoint had 130 keyframes and 123 optical truth
poses. The new gate kept the motor and watering can. The reservoir's historically
correct link had little fine overlap outside one capture; a competing mixed
identity had much stronger geometric overlap. Tightening the gate can therefore
reduce true recall as well as preventing bad merges. Do not treat "no scored
wrong links" on two small runs as calibrated precision, or replace unknown
labels with successes. Prioritize repeated, stable foreground segment creation
and local part/object disambiguation before changing a cutoff to fit this room.

### Do segments die before promotion, or never get promoted?

Append `--audit-missing-ids` to `score_entities.py` to separate those cases.
The following uses **capture-time** IDs from the Nov 27 and Nov 28 control,
not retrospectively completed IDs. A track here is a source-session segment
ID paired with one physical target. Multiple strong views in one keyframe
count once; an ID that drifts between two targets contributes two distinct
track/target histories. "Never" is only within the retained, oracle-associated
captures, not an assertion about unpublished intermediate mapper frames.

| Control / rover | Prominent object-views | No classified segment | Segment, no ID this view | Has entity this view | Never-ID tracks: 1 / 2 / 3+ captures |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nov 27 / A | 251 | 169 | 54 | 28 | 7 / 5 / 12 |
| Nov 27 / B | 284 | 190 | 40 | 54 | 7 / 4 / 10 |
| Nov 28 / A | 266 | 195 | 34 | 37 | 7 / 3 / 12 |
| Nov 28 / B | 306 | 191 | 57 | 58 | 15 / 2 / 13 |

Across 1,107 prominent object-views, 745 had **no strong sparse segment
witness** (not proof that SAM emitted no mask), 185 had segment-only support,
and 177 had an entity. Of the 185 segment-only views, 71 had a segment that
received an ID on the same target at another capture. Another 64 had a segment
with no ID anywhere in the sample, even though it claimed the same target in
at least three separate captures and no other physical target was observed
under that segment ID. These two counts are exclusive; when multiple segments
cover a target in a view, we assign the strongest opportunity, once.

Of 97 never-ID segment/target tracks, 36 were singletons, 14 appeared twice
and 47 appeared at least three times. Of those 47, 42 were coherent on
classified support (no other target, >=70% target versus structure). This is a
diagnostic ceiling, **not** permission to give every repeatedly measured patch
an identity: missing/unclassified samples or repeated static imagery may conceal
drift or a background part. The biggest loss is before stable segmentation;
for the remainder, test conservative candidate promotion using independent
views, consistent appearance and foreground geometry, and retain the option to
withdraw. Use new runs/objects to check for structural false positives.

**Shadow promotion test (never enabled).**
`python simulation/gazebo/probes/shadow_unassigned.py <simulation-run-dir>`
selects terminal-prefix, currently unassigned source tracks from the ordinary
recording only. It uses three pairwise distinct estimated local viewpoints
and changing thumbnails, >=0.8 DINO similarity, reciprocal >=25% measured
point contact at 10 cm, compact 3-D support and rejection of nearly planar
patches. Search is bounded to 12 captures per track. No labels, oracle camera
poses or cross-rover decisions participate; scoring opens the oracle only after
selection is frozen. This is a fixed-policy checkpoint test, not an online
promotion trial. Strong independent target votes are needed to score a track;
two different target labels anywhere disqualify it from the single-object count.

| Control | Putative nodes | Single-target tracks | Multi-target or mixed | Insufficient | New distinct source targets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nov 27 | 2 | 1 | 1 | 0 | 1 (B's lamp) |
| Nov 28 | 10 | 3 | 6 | 1 | 1 (A's reservoir) |

Three plausible candidates on Nov 28 described the **same** reservoir. Others
spanned adjacent book spines, or a book and its case. This small shadow result
argues *against* directly promoting persistent segments: stable observations
are useful, but compactness, geometry and appearance consistency on their own
do not establish a unique persistent object. Test both separation at contact
boundaries and grouping of multiple segment parts before exposing new nodes.

## Scene-graph furnishing identity: measured duplicates versus new discoveries

The [Nov 30 fixed-capture audits](../baselines/maze-v1-20261130/) compare the
same direct surface IDs in each arm. Source measurements and local camera poses
determine the aliases; the Gazebo instance surfaces grade them afterwards.
Two independently created local tracks can share a scene-graph node only
when they repeatedly remeasure the same interior RGB-D patch. Similarity,
physical contact, or a neighboring object in the camera does not establish
an alias. No measured segment ID or source mask is overwritten.

| Held recording | Retained captures | Local alias pairs (named furnishings / all) | Extra correct same-furnishing pairs across captures | Extra members eligible for an existing confirmed shared group |
| --- | ---: | ---: | ---: | ---: |
| Nov 28, 21:18 | 100 | 1 / 1 | +12 | 0 |
| Nov 29, 12:12 | 97 | 16 / 19 | +201 | 10 |
| Nov 29, 12:40 | 111 | 20 / 27 | +224 | 9 |
| Nov 29, 13:59 | 106 | 23 / 26 | +330 | 11 |

Across all four drives no added *scored* different-furnishing pair was
collapsed. Nine aliases lacked sufficient clean ground-truth samples on at
least one endpoint; three were unnamed background and one architecture.
Counts are correlated observations, not independent objects or a claim of
perfect precision. The eligible-member column requires one existing effective
bilateral ID and one previously local member; it does not count a new
cross-rover object, promise that every pixel is labeled, or establish a missing
shared relation. On the 13:59 run, the watering can and middle pot each gained
one correct measured member on each rover; the crate gained local continuity
on A. There is no new shared crate or outer-pot claim here.

In a stationary append check, 15 repeats of one real can view took each of
its two source tracks to 19 direct observations. The existing can alias
stayed current: another parked frame is neither independent proof nor a
contradiction. Conversely, a later co-visible disjoint surface retracts the
alias in the negative-control test. Neither 111/106-capture replay skipped
a rival component for budget; cached updates after one added capture took
about 28/43 ms on the test Mac, versus 262/320 ms to rebuild from scratch.

Two read-only counterfactuals clarify the limit. Requiring two locally
agreed representations on both rovers and testing all four cross-rover
RGB-D pairings found **no new shared object** on either terminal November 29
12:40/13:59 drive (70/63 unoccupied cross-source candidates, only 1/2 passed
even the coarse gate). The separate chronological reacquisition experiment
reduced disjoint first-return IDs in just two of four recordings (32→31 and
44→43). Four physical surfaces were correctly reunited, but this is too few
positives to change production decisions. Unlike the terminal alias counts
above, that probe never renames an already scored capture with later evidence.

To reproduce independently with the project Python environment:

```sh
python simulation/gazebo/probes/score_furnishing_aliases.py simulation/gazebo/.runtime/20261129-135930-25713
python simulation/gazebo/probes/replay_agreeing_parts.py simulation/gazebo/.runtime/20261129-135930-25713
python simulation/gazebo/probes/replay_gap_reacquisition.py simulation/gazebo/.runtime/20261129-135930-25713
```
