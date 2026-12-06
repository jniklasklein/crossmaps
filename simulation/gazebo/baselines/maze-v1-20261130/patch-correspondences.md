# Shared patches without merging their parents

The original [controlled return](atrium-return.md) had no common whole-entity ID on either selected visit for the atrium crate, can or pots. The two robots had actually measured some of the same surfaces; one observation of the can and one of the crate had **no local parent**. Forcing a whole-entity merge would also have risked importing neighboring geometry.

The scene graph now exports a separate, reversible `same_measured_patch` relation. Its ID refers only to the indexed, calibrated surface samples at the listed captures: it is not a shared segment number, an object name, or permission to recolor a whole mask. Two independently captured image pairs with a changed viewpoint must show reciprocal 3-D, depth, color and DINO agreement before the relation exists. Reobservations must match the measured points in both original witnesses; later views are not used to extend a chain of guesses. The relation cannot assign a pixel to two patch IDs. Replaced sessions, lost alignment and explicit parent unlinks remove evidence on a new graph revision. A parent is never merged or changed by this path.

## Strict test: what was knowable on arrival?

Starting with an empty estimator, we replayed the Nov 30 trial's retained local captures in their original arrival order, re-estimating cross-rover poses and loops. At each independently selected return-test capture (arrivals 107, 108, 123, 124), the prediction used **only the prefix received by then**, never the final poses. Frozen eSAM outputs, source features and local poses were reused; this does not re-simulate camera traffic or prove what a previous live process displayed. Gazebo identified which views to grade and judged individual measured samples *after* prediction.

| ID on the indicated object | A before | B before | A return | B return |
| --- | --- | --- | --- | --- |
| Crate patch | Yes | Yes | Yes | Not recovered |
| Watering-can patch | Yes | Not recovered | Yes | Yes |
| Two qualified adjacent terracotta pots | No | No | No | No |

Each of the crate and can had its own unchanged ID in three of four views, not four. No tested ID referred to two named objects in these test captures. The two neighboring pots were not falsely joined **by this method**; they were also not recovered. A third pot did not qualify on both robots. These are partial measured patches, not new whole-entity matches. [Chronological decisions and capture IDs](patch-return-prefix.json).

## Different test: what can the finished map reconstruct?

Using the immutable, hash-checked terminal geometry of each separate drive:

| Drive | Independently correct named / different named / coarsely modeled background / unscored relations | Distinct correctly named instances | Crate / can patch |
| --- | --- | ---: | --- |
| Nov 30, 112831 | 10 / 0 / 2 / 4 | 9 | yes / yes |
| Nov 29, 135930 | 7 / 0 / 6 / 8 | 6 | no / yes |
| Nov 29, 124043 | 14 / 0 / 6 / 10 | 11 | yes / yes |

On Nov 30 all 30 paired can samples and all 24 paired crate samples independently belonged to their respective fixtures. The finished graph recovered each patch ID in **all four** selected views, illustrating why retrospective scores must not be advertised as online results. Across all 16 relations on that drive, 747 paired samples agreed on a named object, 142 on coarse background, one disagreed, seven were unknown. Some supports span boundaries: that is a reason to keep them distinct from whole objects. In later reobservations of named patches, 59 were adjudicably correct, none had a majority on a different object, three had insufficient labels, and nine had an unknown origin; at point level 798 were correct and three were not. No result here estimates whole-scene object recall. [All three terminal results, including uncertainty, point labels, witnesses and cutoffs](patch-correspondences.json).

Both scorers are offline and read-only. From the repository root, using the CrossMaps Python environment:

```sh
export PYTHONPATH=crossmaps_dino_experimental:simulation/gazebo:simulation/gazebo/probes
python3 simulation/gazebo/probes/replay_patch_return.py simulation/gazebo/.runtime/20261130-112831-46640
python3 simulation/gazebo/probes/score_surface_correspondence.py simulation/gazebo/.runtime/20261130-112831-46640 simulation/gazebo/.runtime/20261129-135930-25713 simulation/gazebo/.runtime/20261129-124043-21109
```
