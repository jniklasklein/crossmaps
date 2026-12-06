# Identity continuity: first controlled atrium return

Fresh headless Gazebo drive `20261130-112831-46640`, 128/128 retained captures associated to independent optical ground truth. The maze, laser local poses, perspective checks, witness search and scene identity repairs were enabled. No physical rover or earlier map was used. Reproduce with:

```sh
./simulation/gazebo/start.command --benchmark --course maze --maze-route atrium-revisit --local-pose scan --perspective-checks --witness-search --no-gui --exit-after-route
```

The first and return views were selected by visibility, **not** by finding a successful match. Four of five fixtures qualified on both rovers: each was seen, outside both camera fields of view during the two away holds, and visible again approximately 66 simulation seconds later. The fifth pot did not have a qualified B return. No target had a common shared ID in both cameras on either selected visit. Thus, there were **four opportunities to recognize**, but **no existing bilateral ID to test for retention**.

| Fixture | Rover A, last pre-gap → first return | Rover B, last pre-gap → first return |
| --- | --- | --- |
| Potting crate | Kept a local ID | Kept a local ID |
| Watering can | Kept a local ID | Visible; no independently named local owner on return |
| Terracotta 0 | Local ID changed | Visible; no independently named local owner on return |
| Terracotta 1 | Local ID changed | Visible; no independently named local owner on return |
| Terracotta 2 | Local ID changed | No scored return |

**Crate:** A kept its shared-labelled crate region; B retained local E66 on both visits. B's earlier linked E67 was not the E66 region. Automatically renaming E66 to E67 would hide a real difference: they were measured together four times, 0.35–0.43 m apart despite DINO similarity of 0.96–0.97. Later E66 also included bench samples. Preserve their individual measurements; linking clean crate parts is a different decision from declaring those entire owners equivalent.

**Watering can and pots:** B's first return included two correctly classified can segments, neither owned. The two visible pots had no independently classified segment. B had newly assigned local owners for these three targets one capture later, but no common shared ID. One native cross-rover link during the route actually assigned the same ID to different neighboring pots (A's pot 0 and B's pot 1). Each mask looked plausible on its own; that link explains both incorrect shared-ID sighting pairs. It was compatible at route end, not in the later parked state.

### Whole route

| Measure | Result |
| --- | --- |
| Named instance-views with measured local owners | 767 / 1,163 |
| Already-owned adjacent observations losing every local ID | 29 / 531 (no change with source repairs) |
| Already-owned post-gap observations losing every local ID | 53 / 115 (no change) |
| Same-capture views giving one true instance multiple IDs | 392 native → 374 with prefix-only repairs |
| Terminal source aliases judged independently | 16 same object, 0 different, 5 insufficient evidence |
| Recorded shared-ID comparisons correct / all scored comparisons made | 174 / 176 (98.9% precision) |
| Correct / all eligible same-object cross-rover sighting pairs | 174 / 8,758 (2.0% recall); repeats are correlated |
| Distinct jointly visible instances with repeat-supported common nodes at route end | 13 / 66; 14 correctly named nodes, one duplicate, one wrong and four unscored |
| Real co-visible object pairs recovered by graph | 469 / 873; of 4,096 emitted edges, 1,540 supported, 169 contradicted, 2,387 insufficient |
| Cross-rover keyframe relative-pose RMSE | 0.065 m / 1.79° (65 pairs) |

The local repairs reduced duplication without increasing the distinct shared object count on this route. Insufficient evidence is not success. Co-visibility describes two objects being seen together, not contact or support. This drive has a different return course and is not a treatment/control comparison with the Nov 29 drives.

**Neighbor check (offline, not enabled):** For each of two corroborating RGB-D image pairs, measure the median distance between observed surfaces in each direction. Flag only if all four medians exceed 4 cm. The wrong pots measured 4.55/5.53 cm and 5.02/5.15 cm. Across this drive and two earlier drives, the check flagged the one known incorrect RGB-D link, flagged none of 13 fully measurable correct links, and had insufficient original-window evidence for 29 other correct links. Missing evidence is not a pass. These witnesses were recomputed at the frozen route end, not necessarily the witnesses when the decision was first made. The native matcher now records those first two capture pairs and four metric distances for future automatic RGB-D links. It does not reject new links using this experimental rule. [Three-drive audit](capture-rgbd-terminal-residuals.json).

The first evaluation encountered a retained accepted link explicitly vetoed by the estimator for conflict within a source. The judge now excludes precisely that veto, still requires every effective link to have a matching canonical group, and was rerun on the **same original cutoff** (`41c630bcef958e8728391caefff250168b0a86f20e76d42e47c96737fe4f056e`). The fix did not edit the recorded identities or route.

To inspect the existing recording **without Gazebo, a new recording slot or either rover**, use the project Python environment from the repository root:

```sh
python3 crossmaps_dino_experimental/crossmaps_collaborative.py \
  --replay crossmaps_dino_experimental/.runtime/collaboration/benchmark-20261130-112831-46640 --port 8767
```

Open `http://127.0.0.1:8767`. **Shared entities → Inspect scene graph** reads the loaded checkpoint; **Ground-truth evaluation → Scene graph · identity continuity → Which objects kept their IDs?** grades the frozen route. The checkpoint can contain later observations than the route sample. Stop the read-only dashboard with Ctrl-C.

[Full score](atrium-return.json) · [Paired previous drives](../maze-v1-20261129/scene-graph.md) · [Scoring protocol](../../probes/SCENE_GRAPH_EVALUATION.md)
