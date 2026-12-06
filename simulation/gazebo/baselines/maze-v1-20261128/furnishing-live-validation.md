# Live maze and paired shared-ID check

Trial `20261128-211856-88832` completed all three rendezvous in automatic
alignment mode. The terminal evaluator associated **100 keyframes** and the
recording contains **310 supplemental mask observations**. The new run had
fresh source sessions and a separate map. Gazebo instance labels and optical
poses were used by the judge, not to accept links.

| Identity graph on this run | Correct distinct furnishings / 48 visible to both | Wrong | Unscored | Mixed endpoint* |
| --- | ---: | ---: | ---: | ---: |
| Actual terminal graph saved by the live coordinator | 2 | 0 | 2 | 1 |
| Same captures, native local IDs, old matcher | 0 | 0 | 0 | 0 |
| Same captures, native IDs + reciprocal RGB-D checks | 3 | 0 | 2 | 1 |
| Same captures, all recorded IDs + reciprocal RGB-D checks + corrected scheduling | **6** | **0** | **1** | **1** |

The six were the reading lamp, returns table, toolbox, and **three distinct
reservoirs**. The last arm also had one structure-only link; no named architectural
instance met this judge’s criterion. The mixed link was unscored: points from
neighboring books and the bookcase are still present in its local endpoints.
Zero *scored wrong* therefore does **not** imply perfect precision.
*Mixed: a second named physical instance has ≥20% of all known point votes at
either local endpoint. This overlaps the scored/unscored categories.*

The actual terminal graph used the first version of the new scheduler; the
live run exposed starvation in a crowded gallery. On one intermediate
checkpoint it considered 3,824 candidate capture comparisons even though only
921 could pass its existing cheap geometry and appearance checks. Evaluating
those necessary checks **before** allocating the 1,200-comparison budget
restored six independently corroborated candidates on that checkpoint.
The final arm above includes this correction. It is a **read-only terminal
recomputation**, not a hidden change to the live recording or a second drive.
All three recomputations start with empty identity decision registries and the
same recorded camera captures and estimated final poses; none undoes the
effect of the online frontend on which surfaces were originally saved.

The dashboard served four common IDs on one real pair of pump-gallery
JPEGs during this drive. A common ID at one instant is neither ground-truth
identification nor the terminal score. For the *earlier* screenshot’s crate
and can, see the [22-capture paired result](source-mask-tracks.md) and
[corrected camera projections](atrium-source-mask-native-priority.jpg).

Reproduce the actual terminal and paired counts, identities, and affected
neighbor names from the repository root:

```sh
python simulation/gazebo/probes/score_recorded_shared_ids.py \
  simulation/gazebo/.runtime/20261128-211856-88832
```
