# Checkpoint: why do the atrium pots lose local IDs?

**Follow-up:** the crate hides the middle of the outer pot; even its true
outline consists of disconnected islands. The [occluder audit and two-drive
shadow results](occluded-part-parents.md) test repeated, actually measured
occlusion instead of lowering the whole-mask acceptance threshold.

## Local parent replay: one outer pot versus its neighbors

Froze rover B's measured parts at capture 502 and checked 91 nearby part
pairs across captures 502/517/531/548 in the same recording. No shared IDs,
source IDs or recordings were changed. Candidate generation and decisions
used estimated poses and camera evidence only. Gazebo graded the two source
parts after the decisions were frozen.

The standard mask proposals supported two correct part pairs on the **same
watering can** and one unscored pair. Neither outer-pot part was lost from
the test: both projected, but no single predicted outline qualified for
both in any of the four views. Asking EfficientSAM separately at a measured
pixel on each child, using the full image, didn't change that outcome.
None of the six hard-negative part pairs linked (two pot/pot, four
pot/crate). These are six checks on three object pairings, not six objects.

A diagnostic using the Gazebo pot silhouette *in place of the predicted
outline*, never as matcher input, passed the original gates at 502, 531
and 548. Capture 502 is distinct from 531 and 548 under the production
viewpoint test; 531 and 548 are not independent. The geometric gates can
therefore certify this particular pot without relaxing the neighbor checks.
This four-capture local test does **not** measure cross-rover shared-ID recall.

[Standard proposals and truth-only diagnostic](pot-parent-gate-audit.json) ·
[Independent full-frame prompts](pot-parent-point-prompts.json) ·
[Independent 192-pixel crop prompts](pot-parent-crop-prompts.json).
Magnifying the independently prompted regions, while rejecting outlines
clipped by a crop edge, also produced no new qualifying parent. Kept all
three policies offline. Before tuning more thresholds, overlay the two
depth-supported footprints on each child's predicted outlines and log where
evidence is lost (no passing mask, disagreement between outlines, or one
child outside the boundary). Compare the same measurements on the neighboring
pots before changing an acceptance rule.

Reproduce the three arms with the same run: omit the last flag for the
ordinary mask bank, or replace it with `--prompted` for full-frame prompts.

```sh
python simulation/gazebo/probes/score_local_enclosures.py simulation/gazebo/.runtime/20261128-211856-88832 --sam --cropped
```

## Earlier: why the parts were born separately

**Update from the frame-level trace:** 228 did **not** become 238 on a
turn. Both were born in rover B capture 489, on separate measured patches
of terracotta pot 2 (39 and 20 known samples, all on the pot). Both kept
their IDs in capture 502, nine seconds later. In 517/531/548 a good raw
silhouette still existed (IoU 0.73–0.76) but its measured span was only
6.6–6.9 cm, below the compact head's 7 cm minimum. Removing native-owner
suppression or increasing the candidate cap to 96 did not recover it.
On pot 0 the good late silhouettes in 489/531/548 touched the image border:
these partial views fail the complete-silhouette rule for a different reason.

Tested 5–7 cm interiors as **continuation only** under strong current 3D
and appearance agreement. They cannot start an owner, consume a normal
proposal slot, or override a neighboring track. On the identical 100
captures correct cross-view same-owner pairs went **201 → 206** across
the route; no scored cross-object pair in either arm. Correct shared
furnishings stayed **16/48**, including the middle pot only. Kept off by
default. [Frame trace](pot-track-witnesses.json) · [Treatment result](pot-continuation-trial.json).

**Hypothesis that led to the parent replay above:** preserve both original part IDs, and test
whether a *single measured enclosing silhouette* repeatedly supports them as
one local parent, from a changed viewpoint. A simple distance or co-visibility
merge is not enough. Negative control: adjacent pots, or pot + crate, inside
one loose mask must remain distinct. Score part-to-parent precision, duplicates
and shared recall on both recordings. This supersedes the proposed search
for an ID switch below.

```sh
python simulation/gazebo/probes/trace_local_births.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/score_view_continuity.py simulation/gazebo/.runtime/20261128-211856-88832 --small-only
```

## Prior view-memory experiment

On 100 frozen captures from maze run `20261128-211856-88832`, compare the
production compact tracker (a fresh patch must match its birth and latest
appearance) with a bounded memory of two previous measured views. The
alternative still requires strong latest-view and additional-view agreement,
stays near the original 3D footprint, and preserves source/session boundaries,
the reciprocal rival veto and the same cross-rover matcher. Never uses truth
for association. This variant is probe-only; no Gazebo restart or new recording.

**Result:** 201 correct same-owner observation pairs from distinct viewpoints
in both arms, zero scored different-object pairs in both, and the same 16/48
distinct shared furnishings. These pair counts concern scorable compact
observations only; they do not count missed detections as true negatives.
Both arms retained the existing one mixed and one unscored shared link. A
synthetic control can bridge a changed appearance but refuses an adjacent
identical-looking patch; that capability did not improve this real replay.

**Resume here after reset.** On rover B, terracotta pot 2 appeared under
`mask:part:228` and `mask:part:238` in both arms. Pot 0 had no scorable
compact observation there. Trace the last capture of 228 and first of 238,
plus pot 0's intervening visible captures: record whether a measured region
existed, got suppressed by a native owner, or lost in same-source matching,
expiry, or reset. Instrument those gates before changing score thresholds.
Use Gazebo labels only to evaluate frozen decisions. For a successful fix,
require fewer same-object splits **without** more cross-object swaps, then
repeat on the separate 115-capture drive before enabling anything live.

[Machine-readable result](view-continuity-control.json) ·
[Previous shared-ID and floor baseline](local-segmentation.md).
Reproduce from the repository root with the simulation Python and cached DINO weights:

```sh
python simulation/gazebo/probes/score_view_continuity.py simulation/gazebo/.runtime/20261128-211856-88832
```
