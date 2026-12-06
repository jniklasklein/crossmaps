# A crate slat separates two visible parts of one pot

In the atrium, a single visible silhouette is the **wrong model** for the
outer pot. The best ordinary outline contains the lower compact owner and
none of the upper owner in each of four rover-B captures. Including the
previously omitted contact-region head did not solve the split. At captures
531 and 548 every scored pixel between the two projected child footprints
belonged to the **crate**, not the pot. Across all four captures the intervening
surface was 10.6–11.2 cm in front of the interpolated child depths.

![Four views of the two measured footprints. Green is the best ordinary, contact-region or oracle outline; blue and pink mark the two observed child parts.](pot-boundary-occlusion.jpg)

The ordinary and contact outlines in this **diagnostic image** are selected
by their overlap with Gazebo, to show what the mask bank could do at best.
The ground-truth column has two disconnected islands. Neither ground truth
nor those best-case selections enter the parent prediction.

## What changed and what did not

A source-scoped shadow tracker tests all nearby compact owner pairs. They
must have compatible DINO descriptors, small 3-D separation, aligned image
footprints and similar observed colors. It asks whether real depth returns
in the central strip are closer than **both parts would predict**, at
two viewpoints that pass the existing motion-and-image-change gate.
Clear free space between them vetoes the parent; so does a competing
qualified partner. It retains the original IDs and exports only actual
visible child pixels on each witness, never a filled silhouette.

| Fixed-route trial | Candidate pairs | Correct parent pairs at source seed | Wrong | Unscored parent | Different-object candidates kept apart |
|---|---:|---:|---:|---:|---:|
| Nov 28, 21:18 (100 captures) | 106 | 4 | 0 | 0 | 47/47 |
| Independent Nov 28, 17:02 (115 captures) | 107 | 3 | 0 | 1 | 40/40 |

The first run recovered the outer pot, one book and two reservoirs; the
book and reservoirs recurred independently. On the repeat the fourth
pair was unscored at the seed: one child lacked sufficient known samples.
At its four accepted capture witnesses, **233/233** and **66/66** exported
child pixels separately belonged to the *middle* pot, not the outer one.
These are local grouping results, not new shared IDs or 100% object recall.
The targeted four-view audit separately kept 6/6 different pot/crate
part pairings apart; these are six tests on three physical pairings, not
six independent trials, and overlap the route-wide evaluation.

## Reproduce

```sh
python simulation/gazebo/probes/pot_boundary_audit.py simulation/gazebo/.runtime/20261128-211856-88832 --sam --focus mask:part:228 mask:part:238 --truth-name tile_atrium/terracotta_2
python simulation/gazebo/probes/pot_boundary_route.py simulation/gazebo/.runtime/20261128-211856-88832 --output /tmp/dev-parents.json --judgments /tmp/dev-parent-scores.json
python simulation/gazebo/probes/pot_boundary_route.py simulation/gazebo/.runtime/20261128-170245-54430 --output /tmp/repeat-parents.json --judgments /tmp/repeat-parent-scores.json
```

The `--focus` / `--truth-name` arguments only grade or visualize a designated
case after all nearby pairs have been decided. The route probe takes neither.
The coordinator option `backend.occluded_parent_shadow` is off by default;
with `backend.compact_part_links` enabled it can count these hypotheses on
retained keyframes without changing map/pose, local or shared identifiers.
Per-source diagnostics are in `stats.occluded_parent_shadow`. Older recordings
lacking current-mask provenance cannot silently gain evidence on restore.

[Mask and physical occluder audit](pot-boundary-occlusion.json) ·
[Development source judgments](pot-boundary-route-20261128-211856-88832.json) ·
[Repeat source judgments](pot-boundary-route-20261128-170245-54430.json).
