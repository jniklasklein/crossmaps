# Does a more diverse 85-owner roster recover missing shared objects?

Not in this experiment. A missed returns table provided a plausible reason to revisit older local mask owners. But globally reordering the roster sacrificed more correct links than it recovered.

Only supplemental mask admission changed. Both policies had 85 slots. The control kept the newest IDs first; the treatment reserved 28 newest IDs and selected the rest across rover/45-second time bins, prioritizing IDs backed by distinct estimated viewpoints, repeat observations and mask quality. No ground-truth object, pose or identity influenced selection or matching. Both arms started with empty links and used identical saved captures, optimized transforms, delayed memberships, and production confirmation rules. This is not a replay of the sequence of historical live decisions.

| Saved captures | Available mask owners | Distinct correct furnishings, control → diverse (of 48) | Distinct architecture (of 18) | Wrong / mixed / unscored links, control → diverse |
| --- | ---: | ---: | ---: | --- |
| [Nov 28, 100](roster-diversity-20261128-211856-88832.json) | 134 | 6 → 4 | 0 → 0 | 0 / 1 / 1 → 0 / 1 / 2 |
| [Nov 28, 115](roster-diversity-20261128-170245-54430.json) | 0 | 2 → 2 | 0 → 0 | 0 / 0 / 0 → 0 / 0 / 0 |
| [Nov 29, 97](roster-diversity-20261129-121248-18003.json) | 125 | 21 → 15 | 6 → 6 | 0 / 0 / 1 → 0 / 0 / 1 |

On the 100-capture cohort the new roster recovered book 1_8 but lost reservoir 1, the toolbox and lamp. On 97 it recovered no new furnishing; it lost the toolbox and five distinct books. The 115-capture recording had **no eligible stored supplemental owners**, so it is a no-op control, not evidence for or against diversity. Counts score the owners actually stored in each recording, not regenerated local IDs. No backend default was changed. A future test could nominate an old *pair* for a bounded comparison without displacing unrelated entities, but that is untested here.

Reproduce in the ROS Python environment using a new output filename, e.g.:

```sh
python simulation/gazebo/probes/replay_supplemental_roster.py \
  simulation/gazebo/.runtime/20261129-121248-18003 \
  --output /tmp/roster-diversity-97.json
```
