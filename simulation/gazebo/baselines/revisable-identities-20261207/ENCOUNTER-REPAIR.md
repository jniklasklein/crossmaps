# Recovering a shared map without declaring look-alike rooms identical

This is a simulation experiment, not a simultaneous physical-rover trial. The controls replay the entire frozen recording in order, not a selection of successful meetings. No truth pose, instance label, rendezvous name, or old map is an input to a matching decision. The simulator is the independent judge after each prediction.

## What changed

- **Local parts:** two independently witnessed neighboring parts still establish separate IDs. Each can now be recognized on its own when a fresh mask, depth and appearance agree; neither the neighbor nor a new model is required. [Full local experiment and timing](MEASURED-RECALL.md).
- **Cross-rover geometry:** a good camera-to-camera measurement at a later meeting need not imply exactly the same transform between the two rovers' starting frames. Two independent camera pairs at the old site and two at the new site can now reopen an automatic withdrawal. The tests use the measured RGB-D surfaces, different actual views and physical travel between sites. Only measured edges go to the pose graph. No operator rejection is undone and no extrapolated pose is treated as a measurement.
- **Look-alike rooms:** an optional veto checks whether corresponding, mutually depth-supported surfaces disagree on their *relative* colors. One camera having a different exposure or overall color gain is not enough: two spatially supported groups of surfaces have to disagree with one another, in both projection directions. A lack of contradictory color is **not** positive evidence for a match. Patchy lighting or genuinely repainted objects can still confound this check.

## Results on frozen footage

**Recommended experimental profile:** the full 198-exposure replay ends with **19/62 correct shared instances** and **545/2,059 clean local object-views**. The previously missing shared watering can, pump handwheel and one reservoir are correctly identified. Crate, neighboring pots and floor still do not have a correct shared ID at finish. There are 123 correct, four conflicting and 80 unjudgeable online shared sightings out of 1,727 eligible. None of the 35 final active camera matches is geometrically wrong by the 10 cm / 5° criterion, but nine published entity groups cannot be judged.

The difference between 17 shared objects and 19 came from rechecking an already geometrically verified but weakly supported match using another feature detector. Only agreement on the *original* transform counts, not a second fit preferred because of hindsight. This is bounded to one retry per retained-capture epoch, two per local site, and twelve per session pair. The final rendezvous position RMSE was **1.3 cm** over six pairs; over the whole route the final corrected median position error was **4.5 cm**, but RMSE was still **80 cm** and 18 of 99 pairs exceeded 50 cm. These are replay scores, not live point-cloud or wall reconstruction error.

See the [full retry and control receipts](encounter-strict-retry.json). On the two separate regular drives the terminal object counts stayed at 23/65 and 18/66 with the stronger check. This result is not a uniform recall improvement.

**Ablation without the stronger retry:** the table isolates encounter recovery on the original local measurements, identical input order and retention budgets, no map or shared ID carried in. “Correct at finish” counts **distinct physical instances** among those visible to both cameras, not links, segment fragments or detections. “Correct online” asks whether the displayed ID is correct on an eligible object sighting after the peer has had a chance to see it.

| Complete recording | Correct distinct shared instances at finish, stock → encounter repair | Correct online object sightings | Active camera-pair measurements at finish |
|---|---:|---:|---:|
| Systematic bursts, 198 exposures | 0 → **17 / 62** | 92 → **113 / 1,727** | 0 → **16**, all within 10 cm and 5° of truth |
| Separate drive, 110 retained exposures | **23 → 23 / 65** | 86 → **96 / 894** | 23 → **40**, all 40 correct |
| Separate drive, 97 retained exposures | **18 → 18 / 66** | 77 → **79 / 814** | 29 → **41**, all 41 correct |

These are three drives through the **same layout**, not three independent buildings or a generalization claim. In the first drive the old system withdrew at 360.3 s and never recovered. The repair withdrew as well, then recovered **15 simulated seconds later**, after genuinely new observations. The final relative base-position estimate at the last rendezvous scored **2.0 cm / 0.57° RMSE (6 pairs)**. Looking back over the **entire** route with the final map, RMSE was **90 cm / 8.54° over 99 simultaneous pairs** (median position error 17 cm; 41 above 50 cm). That correction uses later evidence: the online pose was available at only 79/99 timestamps. Do not treat either figure as a live 2 cm guarantee. Final shared-group grades on that run: 19 agreeing groups, zero known mixed, eight unjudgeable; four online object sightings had conflicting published support. These are not 19 distinct ground-truth objects.

Sixteen of the 17 correct instances were in the reading nook. The other was the atrium watering can, **not** the crate, floor or neighboring pots. Of the 45 missed instances, 24 lacked repeatable local identification from at least one rover; 21 already had that evidence on both rovers but still lacked the correct shared group. This split is why improving a local mask score or the pose solver alone is insufficient.

**Different rooms with identical geometry:** in an 86-capture painted twin-room replay the old mapper and encounter repair alone accepted 18 physically wrong measurements before the first true meeting. With the material veto the cold replay accepted **none before the true meeting**, and the final reported 8.13 m error (three gradeable return pairs) was replaced by **no alignment**, not by a correct return. On the stored inventory the veto flagged 9/9 geometric aliases in the separate-room hold and 0/18 gallery measurements, including with a synthetic global color cast on one camera. Only 15/18 previously active false edges were flagged individually on original captures: preventing the early false cluster has consequences beyond any one veto. The policy has not been validated on changing real-world illumination.

**Negative transfer:** a [different 86-capture twin-room recording](encounter-alias-transfer.json) produced no such material contradiction. Two wrong early links were still accepted, and the final relative error was 9.72 m on the one gradeable return pair. The check is useful when the measured materials actually disagree; it does not solve general place aliasing.

The [color and occlusion stress ledger](material-stress.json) gives the separate counts for the two-material check on each stored inventory. The [cold backend benchmark](ENCOUNTER-BENCHMARK.md) grades the resulting shared-map decisions. The [peer patch audit](whole-measured-peer-opportunity.json) tests which of the newly recognized parts were physically visible, measured by a peer mask and retained, without granting the matcher an oracle.

## What the paper contributed

[Wang et al., *CuriousBot*, v2](https://arxiv.org/abs/2501.13338) treats an unseen object, an occluded region, and a directly observed relation as different things. Its directed spatial/action relations are not claims of object identity. It pairs detections on one robot by predicted class and 3D bounding-box overlap (Graph Constructor, Eq. 1); neither its object recovery nor its task completion score measures multi-robot identity precision. We did **not** adopt box overlap as the identity rule for adjacent pots, or add its LLM to the mapping loop.

We adopted the distinction in **Shared world → Scene graph → Inspect**. For a recently observed surface missing from the latest retained view of the same rover, reproject its measured depth into that view. Report direct measurement, compatible depth, nearer/farther depth, inconclusive, or no comparable view. No new graph node, shared ID, detection, or removal is inferred from this read-only diagnostic.

On the 91 retained captures of the full 198-exposure drive, we checked 1,076 recently seen but currently unidentified source patches: 912 not comparable, 80 inconclusive, 83 compatible, and one with farther depth. Of the 83, 61 were independently gradeable; **all 61** corresponded to the same named surface. The other 22 were ungraded. The single farther-depth verdict did not agree with the grader. There were no natural nearer-surface verdicts in this static replay; synthetic tests exercise that path. These numbers support explaining missing evidence, **not** turning depth compatibility into a shared ID. [Machine-readable depth audit](whole-graph-view-evidence.json).

**Next useful transfer, not implemented here:** grade the *scene graph*, not just its object count. CuriousBot reports object recovery and graph editing distance separately (Table I). For CrossMaps, bind measured nodes to independently visible physical instances, then report missed nodes, duplicate nodes, neighbor merges, and wrong typed edges separately before taking any aggregate. “Part of” and “same object” deserve different edge labels: a correct observation of the watering can's handle is not proof that two whole masks represent one object. Keep missing and occluded relations unknown unless directly supported.

## Reproduce the simulator settings

Double-click [**start-recovery-maze.command**](../../start-recovery-maze.command), or equivalently:

```sh
./simulation/gazebo/start-benchmark.command --encounter-local-constraints --encounter-strict-retry --material-contradiction-veto --measured-part-recall
```

Omit flags from the explicit command to isolate a contribution (strict retry requires encounter recovery). Measured-part recall implies paired contrast witnesses; solo local reobservations cannot by themselves vote for a cross-rover link. On the 198 captures the three-flag combination without strict retry reproduced 545 clean local object-views and 17/62 correct shared objects at cutoff. Letting those same local reobservations cast new cross-rover votes reduced that to 15/62 on the same poses. All switches are recorded in the experiment manifest. Old recordings, default launch settings and physical-rover profiles are unchanged. The command starts a **new drive**; for exact same-footage comparison use [the frozen input protocol](WHOLE-MAZE-INPUTS.md). Measurements from separate recordings are not pooled.
