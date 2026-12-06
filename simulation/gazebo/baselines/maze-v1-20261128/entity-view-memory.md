# Five captures per source-local entity: recent vs viewpoint-diverse

Both arms use the same RGB-D captures, estimated map poses, local segment/entity assignments and
positive matching thresholds. The simulator-only challenger spends the same five slots on distinct
viewpoints before parked repeats and checks for recent, mutually contradictory compact-object
sightings. Ground truth is used only to score predictions. These are three traversals of **one**
maze; the parquet floor below is the **same** object in each traversal.

| Saved maze run | Fresh decisions: named entities recovered, recent → diverse (/66) | Same saved terminal decisions rechecked: named recovery | Full checkpoint rechecked, including later parked captures: effective links, **unscored** |
|---|---|---|---|
| 20261127-140316-40803 | 0 → 1 | No terminal identity snapshot | 2 → 3 |
| 20261128-165411-52512 | 2 → 3 | 3 → 3 | 3 → 4 |
| 20261128-170245-54430 | 2 → 3 | 3 → 3 | 1 → 4 |

**What improved:** freshly estimated graphs linked the named physical floor in all three runs. No
confirmed furnishings were gained or lost: the two Nov 28 runs kept the electric motor and,
respectively, the watering can or potting crate. In the terminal trials seeded with identical
saved decisions, both policies already had the floor. On the repeat, the candidate additionally
reactivated an untyped structural pair; sharing the background label does **not** prove these
are the same individual surface. No scored different-object link became effective. One inherited
control link was unscorable and had mixed witness points for both policies. Pending proposals
are not treated as active links.

The complete checkpoints include parked captures outside the frozen Gazebo truth sample.
Their counts indicate retention, **not** precision or recall. These fixed-pose comparisons
also do not measure causal online behavior, model inference time, or generalization to another maze.

Run the paired judge from the repository root (stdout only; no recording changes):

```sh
python simulation/gazebo/probes/compare_entity_view_memory.py \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430
```
