# Local RGB-D ownership at contact boundaries

These are two **different interventions**: pruning incorrect ownership and
creating extra object hypotheses. Neither changes the shared-ID acceptance
threshold. These read-only experiments use retained keyframes; they cannot
reconstruct intervening live exposures or prove a real-rover effect.

## Narrow an existing local segment (maze policy)

On each camera independently, propose withholding a compact region from a
dominant planar segment only when registered axial depth, 3-D separation,
color and a measured silhouette boundary agree. Keep the parent ID; don't
assign the removed pixels to an invented object. In a new live capture the
veto is applied before local segment fusion and before pooling capture DINO.
The shared camera overlay must not paint the withheld region with that parent.

After decisions, reproject retained observations and score known point votes
against Gazebo. Counts below are points in source observations whose local
owner's majority is a named furnishing, not all image pixels or shared IDs.

| Run | Known off-object points withheld | Known parent points withheld |
| --- | ---: | ---: |
| 20261128-211856-88832 (100 captures) | 172 | 23 |
| 20261128-170245-54430 (115) | 229 | 8 |
| 20261127-140316-40803 (120) | 191 | 2 |

In the 100-capture route, direct A crate support retained 382/385 crate
points and pot spill fell from 70 to 3. B retained 877/887 crate points and
spill fell from 105 to 73. This is a partial boundary repair, not evidence
that the remaining B pot pixels belong to the crate. No historical voxels
are rewritten; a terminal replay measures the recorded points, not a rerun
of the entire local mapper.

## Does adding silhouettes as separate entities solve the missing pots?

On that same 100-capture recording, generate masks for the *entire scene*
from three scales of aligned RGB and depth boundaries (no object names,
locations, classes, second-rover data, or truth poses). Deduplicate nested
masks. Only then use Gazebo to score each visible furnishing, taking the
best mask IoU on modeled pixels. This measures **candidate availability**,
not object tracking or identity recall.

| Target | A views with IoU ≥ 0.50 / visible | B views | Median best IoU A / B |
| --- | ---: | ---: | ---: |
| Terracotta 0 | 5/5 | 4/6 | .601 / .529 |
| Terracotta 1 | 6/6 | 6/6 | .749 / .736 |
| Terracotta 2 | 5/5 | 5/5 | .830 / .692 |

Across objects, 494/665 visible furnishing-views had at least one such
hypothesis (218/665 when taking only the eight highest-ranked masks).
Pot 2 had zero top-eight masks above threshold despite having a good mask
on every scored view in the unrestricted pool.

Next: replay up to 24 masks per capture as supplemental source observations,
using actual frozen DINOv2 descriptors, the ordinary causal source tracker,
the same saved primary surfaces, rendezvous pose correction and shared object
certificate decision. The experimental mask inputs use fixed quality .80 and
no CLIP descriptor; neither scores nor IDs see oracle data. All edges are
recomputed in clean, in-memory terminal graphs in both arms.

| Outcome | Control | Extra tracks |
| --- | ---: | ---: |
| Named objects with local evidence on both rovers (includes architecture) | 34 | 42 |
| Different correctly shared furnishings (48 jointly visible) | 8 | 4 |
| Wrong named / unscorable effective links | 0 / 1 | 0 / 2 |
| Correctly shared touching pots | 0/3 | 0/3 |

The experimental tracker added 522 observations. Pot 0 fragmented across
two extra local IDs on each rover; pot 1 had three on A and two on B. Pot
2 had only one retained track observation per rover. These hypotheses
did not earn sufficiently independent, unambiguous shared links. Adding
competition also lost the watering can and three reservoirs. **Do not
enable the supplemental tracker** based on silhouette IoU or local recall.
A next controlled experiment should attach measured alternate silhouettes
to stable source-owned parts where ownership is demonstrable, avoiding an
additional identity competitor for the same object. Require evidence on
separate captures and check both neighbor confusion and regressions on
already-recovered objects.

Two follow-ups tested how to use those masks:

- **Extend existing owners only:** an unambiguous directly contained native
  owner anchored a source-local RGB-D+DINO part; only use a subsequent
  silhouette if it is unclaimed and yields a unique match at the original
  source-local pose. This produced 162 anchors and eight additional
  observations on the same route, but no extra correct shared object
  (8/48 to 8/48, no wrong links either way). Probe only.
- **Compete for remaining compact-object links only:** spend unused slots
  after the stricter compact masks, keep the 24-mask limit, and protect
  already-accepted owners. The standalone compact-part replay improved
  from 14/48 to 16/48 furnishings; adding these silhouettes recovered
  two extra books, not the two as-yet unlinked pots. Neither run produced
  a majority-wrong link. This isolated use is not the 4/48 global-track
  variant above.

A follow-up audit of the compact matcher with the boundary cleanup enabled
checked owners whose known source points were at least 80% one instance.
For pot 1 the winning local ID pair had five verified comparisons, up to
94.7% overlap and independent viewpoints. Pot 0 had clean A owners but
no such B owner in the compact registry. Pot 2 had clean tracks on both,
but neither B track made the repeated-observation prefilter. **Neither
unlinked pot even reached cross-rover geometric comparison as a clean
pair.** Reducing the cross-rover appearance threshold would not fix that.

### Reproduce

In the ROS Python environment used for the dashboard, run each scorer from
the repo root, passing a recorded simulation directory. The last one uses
the already cached ViT-S/14 weights without network access.

```sh
python simulation/gazebo/probes/score_local_boundaries.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/audit_contact_silhouettes.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/score_contact_tracks.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/score_owner_silhouettes.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/replay_compact_parts.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/audit_compact_gate.py simulation/gazebo/.runtime/20261128-211856-88832
```
