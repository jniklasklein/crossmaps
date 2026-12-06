# What both rovers actually shared

The Nov 29 maze run froze 97/97 retained camera captures. Its coordinator assigned a correct shared ID to 26 of 66 named instances visible to both rovers (39.4%). Gazebo grades recorded evidence; it neither assigns the IDs nor supplies an alignment. Results here are not the dense-scene shadow experiment, a rerun of perception, or a guarantee that the full object was colored in each image.

| Frozen terminal graph | Furnishings | Walls | Floor | Effective links | Correct named links | Wrong / mixed / unscored links |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Nov 28, 100 captures](previous-actual-terminal-211856.json) | 2/48 | 0/17 | 0/1 | 5 | 2 | 0 / 1 / 2 |
| [Nov 29, 97 captures](actual-terminal-121248.json) | 20/48 | 5/17 | 1/1 | 34 | 31 | 0 / 0 / 1 |

The remaining links were unnamed structure on both ends (one previously; two now). A mixed endpoint has a second named instance accounting for at least 20% of its known retained points; that diagnostic can overlap unscored links. Zero classified wrong links does not mean zero misplaced pixels. Five extra IDs split four real objects in the new graph: the floor and reading lamp had two IDs each, the reservoir had three, and the watering can had two. Both runs used the same named visibility inventory but not identical captures; the difference does not isolate the effect of a single change.

### The crate, watering can, and three pots

The [paired archived cameras](actual-atrium-121248.jpg) show shared IDs for the crate, middle pot and watering can in both views, 3.33 seconds apart. The floor has a confirmed ID in the run but is not painted as shared in both of these captures. The handles and body of the can have split IDs. Neither outer pot has its own correct shared ID. The middle-pot link has 129/129 and 101/101 correct known source-point votes. The crate link is mostly crate, but its two source tracks also contain 35 and 33 points from neighboring pots.

On the image pair, actual shared-color masks cover only a small fraction of each object. IoU on known sampled pixels (rover A / rover B) was **4.4% / 6.3%** for the crate, **7.6% / 7.4%** for the middle pot, and **6.3% / 6.5%** for the can. Of 137 and 151 known samples painted as crate, one and six respectively landed on pots. No known non-pot sample was painted as the middle pot. These are two deliberately selected *positive* frames, not a run-wide pixel score; they demonstrate that obtaining the right cross-rover identity and projecting a complete pixel mask are separate problems.

One outer pot (`terracotta_2`) had a classified local owner in only 1/5 visible captures on A and 1/6 on B. The other (`terracotta_0`) had source owners in 4/5 and 2/6. For both instances the next diagnostic is how consistently the local masks isolate the pot from the crate before requiring a repeated cross-rover observation. The JSON's `objects` table contains per-rover visibility, classified and owned captures, and local-track counts for all 66 targets.

### Reproduce without replay

With the benchmark recording and frozen keyframe truth retained, use a new output path:

```sh
python simulation/gazebo/probes/score_recorded_shared_ids.py \
  simulation/gazebo/.runtime/20261129-121248-18003 --terminal-only \
  --output /tmp/maze-actual-terminal.json --image /tmp/maze-actual-atrium.jpg \
  --target tile_atrium/potting_crate --target tile_atrium/terracotta_1 \
  --target tile_atrium/watering_can
```

Omit the image/target arguments for a graph-only audit. The reporter refuses incomplete or missing terminal snapshots and refuses to overwrite output. Captures are selected for illustration only after all graph identities have been scored. Archived projections use the dashboard's sparse retained-evidence renderer with terminal confirmed membership; the report does not claim to archive the original live preview at each instant.
