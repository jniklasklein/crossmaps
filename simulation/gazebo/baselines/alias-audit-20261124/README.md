# Why the shared map folded the twin rooms together

The shared map was wrong in the estimator, not just in the viewer. We found no
evidence that one recording supplied map data to another. The painted twin
rooms are a useful *hard negative*: a successful system should be able to say
“not enough evidence yet”, not necessarily identify the room from one picture.

## What actually happened

| Live multi-cue, text + paint | Clean, seed 2026 | Noisy, seed 7331 |
| --- | ---: | ---: |
| Frames with simulator truth at scoring freeze | 86/86 | 81/81 |
| Separate-room hold: wrong accepted / checked | 9/9 | 8/8 |
| First real gallery: correct verified / checked | 8/8 | 9/9 |
| First true gallery verification (wall seconds after hold opens) | 6.41 | 7.67 |
| Correct / wrong automatic constraints, whole route | 0 / 18 | 0 / 15 |
| Confirmed inter-rover translation RMSE, whole route | 8.43 m (43 pairs) | 10.72 m (40 pairs) |

Sources: [clean frozen scorecard](../twin-rooms-v1-20261124/text-and-paint.json)
and [fresh noisy scorecard](noisy-7331.json). Ground truth is Gazebo's world
pose sampled at each keyframe's capture time, with its camera mount applied;
we compare the *relative* rover poses, not where the display's origin happens to be.
Pairs are nearest available captures, not perfectly simultaneous. A correct
loop is within both 0.10 m and 5° of the independent relative pose. Multiple
pairs from one hold are correlated; these are not dozens of independent rooms.

On the clean recording, the first false loop estimated **3.4 mm** separation
between camera captures in rooms physically **9 m** apart. It had 29 inliers
and 2.5 cm registration RMSE: a good local fit to the wrong place. A subsequent
corroborating observation involved a roughly 29° turn with only 3 cm of
translation on one rover. The first gallery's eight genuinely correct checks
were marked conflicting. In the current coordinator, a candidate must agree
with the active alignment **before** the pose-graph solver can see it. The
solver cannot vote for an alternative that was excluded from its input.

To separate wrong association from local drift, a detached replay changed
only the active cross-rover edges and reran the native graph solver. Using
one verified edge chosen by its capture phase (the first gallery, where all
eight checks scored correct in the live evaluation), final-return translation RMSE dropped
from **8.13 m to 0.80 m** on the three capture pairs still covered by saved
truth. The return was not used to pick that edge. This is a diagnostic, not an
automatic-selection result. Even independently anchored local trajectories
had position RMSE of 1.39 m (A) and 2.47 m (B) on that clean run. A better
loop selector would not by itself remove odometry drift.

| Same solver, different cross-rover edges | Clean return RMSE | Noisy return RMSE |
| --- | ---: | ---: |
| Recorded active constraints | 8.13 m | 11.52 m |
| Remove appearance-flagged active constraints | 8.16 m | 11.60 m |
| Choose a group consistent with travel on both rovers | 9.02 m | Abstained |
| Combine appearance and travel-consistent grouping | 8.15 m | 0.07 m |
| Deliberately select a first-gallery match (diagnostic only) | 0.80 m | 0.08 m |

The [clean](graph-tail-painted.json) and [noisy](graph-tail-7331.json)
replays score the same three A→nearest-B return pairs within each trial;
both solver and direction are held fixed. The automatic group selector uses
all retained verified edges, including return captures; **0.07 m is not
held-out accuracy**. Its failure on the clean recording is just as important.
Abstention means the shared transform is unavailable, not that its error is
zero. The last row was selected without using return captures, but uses a
known rendezvous phase, which a deployed matcher would not have.

The [capture-prefix test](prefix.json) removes all return frames, measurements
and odometry from *selection*, then propagates the chosen links with local
odometry and scores the later return. In the clean run the combined rule
selected two links and was still **8.15 m wrong**. In noisy seed 7331 it
**abstained**: 34 verified loops were available before the return, 15 passed
the appearance check, but none supplied a winning independent group. The same
decisions held when cut off at the end of the first gallery. Neither achieved
a correct automatic merge before the return. This uses capture order, not an
online replay of verifier scheduling: a previously captured pair may have
been verified later. Each evaluable return still has only three capture pairs.

## Was this old data?

The [original lineage check](lineage.json) examined all five original
benchmark checkpoints (including the early trial), their control markers,
simulator/route/truth IDs, individual stored keyframe metadata, and ownership
of candidate and loop endpoints. **444 frame IDs, 297 submap IDs and 10 rover
sessions** were distinct both across those five trials and against 26 earlier
available recordings (2,492 frame IDs). All four archived baseline scorecards
matched the corresponding recording's evaluation. Reusing world geometry,
fixed model weights and local odometry origins is intentional; none of those
is a shared map. This tests persisted lineage, not whether identical-looking
pixels could ever be re-encoded under a new identity.

The [supplemental lineage check](supplemental-lineage.json) found no shared
IDs between the new noisy trial and those 31 prior recordings. Its checkpoint
has 82 frames; its frozen scorecard has 81. The additional A frame was
captured on the route but was written 1.55 s after the final scoring snapshot.

There *is* one cross-run resource dependency. An additional noisy seed (7332)
had live perception but exceeded the 10-managed-recording limit. It captured
**zero** keyframes and was cancelled and excluded. It is not a successful
abstention, a failed matcher trial, or evidence about accuracy. No recordings
were deleted and the storage guard was not relaxed. Before the next acquisition,
check available recording slots as well as free disk; do not accept an
accuracy report without nonzero retained, truth-associated captures on both rovers.

## Can appearance help without rejecting moving people?

The [offline appearance audit](appearance.json) reprojects one depth image
into the other with the original measured transform. It checks for **broad,
coherent color disagreement on mutually visible surfaces**, in both
directions. Missing coverage does not count as agreement. The thresholds were
fixed before inspecting the noisy trial. Across the four original runs it
flagged 9/9 wrong painted-room matches and no gallery-hold edges (0/67
retained); as expected it did not distinguish the lettering-only twins.

On noisy seed 7331 it flagged **8/8** wrong separate-room edges and **0/18**
retained gallery-hold edges (17 were already scored correct at the terminal
freeze). Across the entire route it flagged **12/15** wrong active constraints:
three still passed. Darkening one image uniformly, adding a nearer synthetic
foreground patch, or recoloring the same localized region (19% of the image)
did not change those results. But halving one camera's red gain falsely flagged
**18/18** noisy gallery edges. These interventions are counterexamples, not a
test of tracking real people. This is useful evidence for a *shadow diagnostic*,
not a safe paint veto. [Probe methodology and reproduction](../../probes/APPEARANCE_AUDIT.md).

An additional unlabelled graph probe asks whether edges with different
capture IDs, translation on both sides and compatible odometric cycles
support one another. It sometimes abstains, but still selects false edges
in the painted clean trial. Multiple aliases can be mutually consistent.
Requiring both rovers to move is an experimental control, **not** a proposed
prerequisite for every real deployment.

## Changes worth testing next, in order

1. **Keep rival alignments reversible.** Let the gallery accumulate support as
   a separate hypothesis even if it contradicts yesterday's best estimate.
   Keep unconfirmed geometry out of shared identities; expose “ambiguous”
   in the UI. Weight evidence from *distinct static structure and translation*
   more than many frames of the same corner; allow one stationary rover.
   Re-score rivals after independent encounters with uncertainty that grows
   with traveled distance. [Pairwise consistency](https://ieeexplore.ieee.org/document/8460217/)
   and [switchable constraints](https://nikosuenderhauf.github.io/assets/papers/IROS12-switchableConstraints.pdf)
   are useful starting points, not methods this experiment already implemented.
2. **Use appearance as evidence, not a binary room ID.** Log which projected
   regions disagree, their coverage, and whether the disagreement persists
   across viewpoints. Mask moving/occluding foreground and downweight movable
   furniture; model cross-camera gain using independent reference surfaces
   rather than normalizing away all paint differences. Treat reliably read
   signage or stable semantic landmarks as an additional cue. A changed
   chair should not veto a room; a different sign alone should not prove one.
3. **Score recovery, not just retrieval.** Compare the unchanged pipeline,
   appearance-only, graph-only and combined variants on identical acquisition
   data, then fresh end-to-end runs. Record false *confirmed* merges before
   rendezvous, time to first true verification **and correct confirmation**,
   time spent wrongly merged, return-encounter pose error and abstention/
   coverage. Include same-room repaint, moving occluders, gain/lighting
   changes, one parked rover and a second layout. Split by route/layout,
   not adjacent frame pairs. Measure local drift separately; do not retune
   on the held-out route and then call it a validation set.

### Reproduce without starting Gazebo

From the repo root, using the simulation's Python environment with NumPy and
the existing recordings on disk:

```sh
sim=simulation/gazebo
records=crossmaps_dino_experimental/.runtime/collaboration
trial=20261124-151001-12301
python3 "$sim/probes/audit_lineage.py" --sim-root "$sim/.runtime" \
  --reference-root "$records" --reference-pattern '????????T??????Z-??????' \
  "$records/benchmark-$trial"
python3 "$sim/probes/appearance_audit.py" --stress "$records/benchmark-$trial"
python3 "$sim/probes/rescore_graph.py" "$sim/.runtime/$trial" --truth-source tail
python3 "$sim/probes/prefix_probe.py" "$sim/.runtime/$trial"
```

These commands read an explicit recording and print results. No map is
written back. The frozen live scorecard covers the full route; the saved
rolling simulator truth used by the offline graph comparison covers only the
last ~30 simulation seconds. Never report the tail as whole-route accuracy.

### How often did coarse retrieval rank a gallery view first?

The [capture-prefix query ranking](coarse-query-rank.json) addresses a different
question than comparing the score distributions of gallery pairs and twin-room
pairs. Here the query is *in the gallery*. Its candidate bank contains only
strictly earlier captures from the other rover's labeled holds: 3–4 start-room
distractors per query and one or more gallery captures. Both classes must be
present. A hit means a gallery capture was in the shortlist, not that the
resulting pose was correct. Top-1 / top-3 are counts of queries with a hit.

| Cue | First gallery, clean (6) | First gallery, noisy (7) | Return, clean (8) | Return, noisy (8) |
| --- | ---: | ---: | ---: | ---: |
| DINO + CLIP surfaces only | 4 / 4 | 4 / 5 | 7 / 7 | 8 / 8 |
| Full multi-cue content score | 6 / 6 | 7 / 7 | 8 / 8 | 8 / 8 |
| Geometry descriptor alone | 6 / 6 | 7 / 7 | 8 / 8 | 8 / 8 |

One query in each first hold lacked any previously captured gallery
counterpart. Transit and unscorable pairs are not inferred to be negatives;
there was no online verification scheduling or backlog in this test. Returning
to the same gallery makes earlier overlapping views available. This is **not**
the ability to abstain when both rovers are in different near-identical rooms,
a trial with many independent places, or an estimate for ordinary buildings.
Reproduce with `python3 simulation/gazebo/probes/coarse_query_rank.py PATH_TO_CLEAN_RECORDING PATH_TO_NOISY_RECORDING`.
