# Do shared wall IDs refer to the same physical wall?

Two paired **terminal replays of independent drives through the same maze**.
Keep the source RGB-D captures, pose graph, floor, furnishing and registered
held-view matchers the same. Only the wall tracks/certificates change. No
simulator labels, ground-truth poses or identities are inputs to the detector.

| Run | Distinct named walls, off → on | Shared floor | Furnishings | Added wall IDs (duplicates) | Other wrong / mixed / unscored links, unchanged |
| --- | ---: | ---: | ---: | ---: | ---: |
| [100 captures](wall-graph-20261128-211856-88832.json) | 0 → 3/17 | 1/1 | 18/48 | 4 (1) | 0 / 1 / 1 |
| [115 captures](wall-graph-20261128-170245-54430.json) | 0 → 6/17 | 1/1 | 16/48 | 7 (1) | 0 / 0 / 1 |

In both runs two observed patches of the pump back wall still have distinct
IDs. That is fragmentation, not a second recovered wall. The ID cannot go
round a corner or extend across a gap solely because the planes or colours
are similar. Static vertical doors modelled as structural instances by this
specific benchmark count as walls. These are **not** results on real rovers
or evidence of performance in an unseen building.

The 17-object visibility denominator only requires pixels in both rovers.
In both recordings, just 12/17 walls had a qualifying local track from
each rover. Only **7/17** (100 captures) and **8/17** (115 captures) had a
local track observed twice on each side. Of those, 3 and 6 respectively
also passed the reciprocal geometry, viewpoint and exclusivity checks.
The next coverage gain needs more shared observations of physical wall
faces, not a blanket rule to join parallel planes.

On every fourth pixel in each dimension of all scored archived captures,
the standard camera renderer assigned the correct physical wall ID to
125,443 pixels versus 0 known wrong on the first run, and 222,533 versus
295 known wrong on the repeat. No known furnishing pixel was given a wall
ID on either; 1/2 rendered wall pixels respectively were unscoreable.
Only **13.1% / 20.0%** of all visible physical wall pixels received the right
shared ID. High purity where a label exists does not mean full room coverage.
Shifting all of rover B's solved submap poses along world X by either
0.40 m or 2.00 m, retaining the original independent camera measurements,
yielded zero wall certificates in all four checks. This does not test a
mutually consistent false camera closure, moving walls or real depth noise.

## The decision and the controls

A source needs calibrated gravity and a connected, physically tall and wide
patch of range returns. Flat low objects and broad faces with an observed
top silhouette occluding more distant background do not count. Front and back
faces do not share a normal; parallel and disjoint patches do not join.
At most five candidate surfaces per capture and 64 tracks per source.
Three-dimensional overlap, measured colour and depth in both original views,
a different capture on each side, a changed viewpoint, and no supported peer
rival are required. Current map transforms must remain consistent with
multiple accepted, corroborated cross-source RGB-D measurements: a blank
plane is insufficient to detect sliding along that plane. Confirmation
is recomputed, not a permanent union. The shared view preserves a confirmed
foreground object's pixels when a wall and furnishing compete. A preexisting
native link which already directly owns the same large face in both witness
views on both rovers suppresses a duplicate structural candidate.

Maze runs enable this head; `--no-structural-walls` isolates the effect.
Defaults for physical robots remain unchanged. No historic maps need rebuilding
for a new run. Reproduce from the repository root (stdout; no recording
modifications):

```sh
python simulation/gazebo/probes/score_wall_owners.py simulation/gazebo/.runtime/20261128-211856-88832 --pixels --full-graph
python simulation/gazebo/probes/score_wall_owners.py simulation/gazebo/.runtime/20261128-170245-54430 --pixels --full-graph
```
