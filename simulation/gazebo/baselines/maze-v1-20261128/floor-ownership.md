# Does the floor receive the same ID in both cameras?

**The missing ID was an ownership problem, not a colour or ID rendering problem.**
At the last atrium meeting in the 21:18 maze, rover A assigned measured floor
points to several *local* owners (E70: 180/180 floor, E49: 69/69, mask:163:
86/86). On B there were 250 floor samples with no owner, as well as small
local patches (E65: 18/18, E74: 15/15). None of those owners had a confirmed
cross-rover floor link. These are retained surface-point votes, not counts of
objects or dense image pixels.

The additional source track uses the measured RGB-D floor with respect to the
calibrated `base_footprint`. No explicit footprint calibration means no floor
track. Only connected patches with positive area already observed in the local
map can extend the same track. A shared link needs overlapping support
reprojecting at the observed depth and colour in *both* cameras in two
different capture pairs, with a viewpoint change. Ambiguous peer ownership,
elevated horizontal surfaces, disjoint coplanar islands and competing pixel
owners do not earn a shared ID. Existing accepted native floor owners are
checked before making a second canonical floor.

| Terminal replay on fixed RGB-D inputs | Local floor present | Known floor pixels captured locally | Same confirmed floor ID in camera | Known pixels rendered with that shared ID: correct / wrong |
| --- | ---: | ---: | ---: | ---: |
| [21:18 maze](floor-ownership-211856-88832.json) | 97/100 captures | 1,306,097/1,362,248 (95.9%) | A: 14/49, B: 9/51; both final views | 313,283 / 0 |
| [17:02 maze, separate capture](floor-ownership-170245-54430.json) | 111/115 captures | 1,505,396/1,570,142 (95.9%) | A: 52/56, B: 50/59; both final views | 1,390,733 / 38 |

One canonical floor was confirmed in each run. This does **not** make every
local floor that ID: in the 21:18 run, earlier areas provided incompatible
one-to-many ownership evidence. They remain separate, rather than using
the shared semantic class “floor” to bridge rooms. Conversely a common ID in
102 captures on the earlier run is still only one physical floor, not 102
independent successful associations.

The estimator gets no Gazebo truth, old shared decisions, or manual links.
The scorer compares the actual camera projection's ID raster, sampled every
fourth pixel in both axes, to the analytic scene/true capture pose.
Unlabeled simulator samples (6,492 and 31,393 in the shared raster) are
reported separately, not counted as correct. This is a terminal replay: it
shows what the final graph can label in historical captures, **not** when a
live operator first saw a shared ID. It measures floor performance, not
furnishing recall or performance on different building layouts.

Reproduce from the repository root with the simulation Python environment:

```sh
python simulation/gazebo/probes/score_floor_tracks.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/score_floor_tracks.py simulation/gazebo/.runtime/20261128-170245-54430
```
