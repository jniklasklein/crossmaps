# Shared identities over the whole maze

**Decision:** use the complete Switchback Works drive as the primary unit, not a crop of a meeting. Keep the pot/can approach and pump clips as diagnostic tests. A clock-selected new traversal of this maze can test transfer away from the original approach; it is **not** an unseen building.

**Result:** contrast witnesses helped local separation in three different rooms but did **not** increase published shared identity on the fresh traversal. The map lost its confirmed cross-rover alignment after the reading-nook meeting. Leave the feature opt-in; do not lower identity or pose thresholds on this evidence.

## What the two previous full drives actually published

The two drives below completed all 13 phases, including different start bays, three meetings, intervening travel, looking away and revisiting. These are historical **online** decisions recovered from the original ledgers, not two cold contrast-witness runs. They use 110 and 97 retained captures, respectively. All mapped objects, including one floor and 17 individual walls, remain eligible. Credit requires both rovers to have repeatedly measured owners of the *same* independently labeled physical instance in a clean, published shared group. Multiple segments of one object cannot earn extra credit.

| Whole-drive score | [Drive A · 110 captures](whole-recorded-132824.json) | [Drive B · 97 captures](whole-recorded-133838.json) |
|---|---:|---:|
| Visible to both rovers / physically named in the world | 65 / 73 | 66 / 73 |
| Repeatedly identified locally by both | 40 / 65 | 42 / 66 |
| Correctly shared in the terminal map | 23 / 65 (35.4%) | 18 / 66 (27.3%) |
| Correctly shared given repeated bilateral local IDs | 23 / 40 (57.5%) | 18 / 42 (42.9%) |
| Correct shared ID on a currently measured, eligible object sighting | 86 / 894 (9.6%) | 77 / 814 (9.5%) |
| Terminal groups: agreeing / known wrong / insufficient evidence | 24 / 0 / 11 | 22 / 0 / 8 |
| Sensitivity: shared / prominent in both cameras (≥0.5% of frame) | 23 / 58 | 18 / 61 |

Object names and capture-time world poses come from Gazebo **after** prediction. Visibility means ≥0.075% of a depth-checked image in at least one observation *on each rover*, not necessarily at the same instant. The sighting metric starts only once the peer has also seen that instance; it grades an actual owner measurement at that moment, never a later group's membership projected backwards. It is not pixel IoU, and unknown groups are not correct matches.

The observation-time result also depends on *when* the sighting happens. In transit toward the named stops, the correct shared ID appeared on **13/432** and **7/339** eligible sightings (3.0% and 2.1%). During observation holds it appeared on **73/462** and **70/475** (15.8% and 14.7%). This is a measurable route-wide failure mode that a parked close-up misses. The holds differ in visibility, motion and how much evidence has already accumulated; the comparison does not, by itself, identify a cause.

| Ground-truth object location (not camera location) | Drive A: shared / jointly visible | Drive B: shared / jointly visible |
|---|---:|---:|
| South archive counter | 0 / 1 | 0 / 1 |
| East dispatch dock | 0 / 2 | 0 / 2 |
| Reading nook | 12 / 30 | 11 / 31 |
| Pump gallery | 4 / 7 | 2 / 7 |
| Tile atrium, including plant | 2 / 7 | 2 / 7 |
| Floor | 0 / 1 | 0 / 1 |
| Walls | 5 / 17 | 3 / 17 |

The reading nook alone contributes about half the jointly visible objects, many of them separate books. The equal-weight mean of the five **furnished** area recalls is 25.1% and 18.5%. Net gains in book IDs are useful, but they mustn't stand in for transfer to every area.

## New drive: opportunity is not recognition

The fresh 487-second traversal recorded **1,460 synchronized pairs**. Independent grading of *every* camera pair found **66 bilateral physical instances: 48 furnishings plus 18 architectural surfaces**. For 55 of them there was at least one simultaneous sighting. The 99 paired exposures selected by the fixed rule below captured 62 of the 66 (45 furnishings and 17 architectural surfaces). They missed bilateral evidence for the south wall, the filing counter and two dispatch cases. Those four are capture-sampling omissions, not four association failures. All four meeting/return holds contributed six selected pairs apiece. [All physical names and omissions](whole-camera-opportunities.json) · [Every bin and phase](whole-camera-sampling.json).

For exact replay on this workstation the 198 selected RGB-D inputs and their separate grader are frozen in the ignored fixture `simulation/gazebo/.runtime/warp-fixtures/whole-maze-20261207-systematic.zip` (79,321,343 bytes, SHA-256 `c0d380afe810f08927962e42f8b654ec1075b040155a67b58aa7174d058ef02c`). The full acquisition was isolated in scratch; it did not consume a dashboard recording slot. The small JSON receipts are portable evidence; they do not contain the neural inputs.

## What changed on those same 198 inputs?

[Paired predictions, per-object changes, time windows and sensitivity](whole-cold-systematic.json). All 198 poses were admitted for local processing. The witness policy had 132 short enough adjacent intervals (51 also had a distinct viewpoint); it produced 77 supplemental surface rows and changed 22 of 198 backend inputs. Both backends retained the same 91 captures. This was an exercised intervention, not an identical-input comparison.

| Metric on the same observations | Stock | Contrast witnesses |
|---|---:|---:|
| Current object-views with a clean local owner | 502 / 2,059 | 532 / 2,059 |
| Adjacent furnishing pair-views with two clean, separate local owners | 33 / 2,013 | 49 / 2,013 |
| Adjacent furnishing pair-views dominated by the same local ID | 71 | 72 |
| Clean-to-clean local ID switches on consecutive object sightings | 9 | 11 |
| Distinct instances repeatedly identified locally by both rovers at cutoff | 38 / 62 | 38 / 62 |
| Distinct instances ever correctly shared → still shared at cutoff | 13 → 0 | 13 → 0 |
| Correct shared ID on eligible current object sightings | 92 / 1,727 | 92 / 1,727 |

Over **114 distinct image-neighbor pairs**, the extra 16 clean separations came from the reading nook (+11), pump gallery (+3) and atrium (+2). Most pair-views still lacked a dominant local owner on one or both objects (1,865 → 1,845). Clean separation can increase while new ID switches also appear. Neither a false merge nor an abstention is a successful separation; a mask boundary on screen is not proof of 3D contact.

All 92 sightings with clean shared evidence were in the reading-nook dwell. The local identities persisted after that, but neither arm finished with an active cross-rover constraint (28 verified, 11 conflicting, zero active). No effective shared group survived: the terminal result is **zero recall; precision is undefined**, not 100%. The geometry gate is part of the end-to-end system; do not drop those later rooms from the score just because it had no current alignment.

The [stock alignment timeline and independent edge grades](whole-maze-alignment-trace.json) pinpoint the withdrawal. Alignment activated about **76 s** into the drive; eleven constraints were active by **120 s**. At **360 s**, on approach to the atrium, `competing_independent_alignments` withdrew all eleven. The new camera-to-camera match was accurate to **2.7 mm / 0.087°**, and the eleven withdrawn camera-pair measurements were within **8.4 mm / 0.204°** individually. The conflicting evidence was the *inter-map transform inferred from these measurements*, not the optical matches themselves. Local coordinate frames can drift even while camera pairs match correctly.

**Why investigate pose before tuning IDs again?** Independent [odometry audit](whole-maze-odometry.json): a perfect rigid alignment of the two wheel-odometry frames at the reading nook, held fixed, would misplace B by **3.00 m** at the atrium, with a **36.11°** change in the required heading. The earlier drives used scan-SLAM and had much smaller measured local drift. These are not controlled wheel-vs-scan runs, nor is the 3 m error an optimized-map RMSE.

**Next comparison:** on a new full drive, record real scan-SLAM and wheel poses alongside the *same* RGB-D timestamps. Run the same stock/witness pair using each measured pose source, with the same budgets and no forced alignment. Check when a correct shared ID first appears, whether an accurate map-to-map transform survives or recovers at the second and third meetings, and whether IDs follow the same objects in later views. Keep any room-specific tuning away from that test. Use a second layout before claiming broader generalization.

## Frozen comparison for the redesign

**Follow-up:** [Encounter recovery, look-alike controls and scene-graph evidence](ENCOUNTER-REPAIR.md) revisits this failure on these same full-drive inputs; [measured part recall](MEASURED-RECALL.md) isolates the source-local change.

- **Don't invent history.** Across both archived drives, none of 203 consecutive same-rover capture intervals met the new witness tracker's real 2.5 s horizon. Speeding up their timestamps would fabricate evidence. These drives diagnose operational coverage but cannot settle whether the temporal change helps.
- **Record a genuinely new drive.** The private camera recorder drives both simulated rovers through the complete declared itinerary, with the original spawn poses and physics, and saves synchronized RGB-D, intrinsics and estimated optical poses. No old map or robot session is reused. Independent simulator model poses are only for route control and scoring, never sent to the estimator. This native sensor recorder uses wheel odometry, not the live ROS scan-SLAM stack; compare arms *within* the drive, not new absolute percentages against the historical online runs.
- **Fix the sample before prediction.** Capture at camera rate; for the bounded neural replay take the first three actual paired exposures in the first 1.15 seconds of every 15 simulated seconds from origin. Keep sparse/empty bins and their coverage in the report. Within bursts the trial exercises short-baseline tracking; between bursts the real gaps remain. This is route-wide inference, **not** continuous inference on every exposure. Do not select frames by looking at masks, alignment success, stage of the route, or truth labels.
- **Pair exactly.** Compare frozen stock and contrast-witness predictions on the same captured bytes, timestamps, calibration, configuration and native model outputs. Start the shared backend empty, use automatic alignment, and retain pose rejections and missed objects in the denominator.
- **Report what changed.** Publish per-object gains *and* losses, equal-weight furnished-zone recall, all architecture, known wrong and unknown groups, and chronological camera-view coverage. Recalculate the net furnishing gain after omitting each individual area. This is sensitivity to the result being driven by one room, **not** independent leave-one-room-out training or a significance test. A room-specific gain, new wrong merges, or a run with no shared alignment is not sufficient grounds to promote the redesign.

See the [exact capture/replay input protocol](WHOLE-MAZE-INPUTS.md). The [paired export](../../probes/summarize_whole_route_pair.py) runs the [area sensitivity check](../../probes/compare_maze_arms.py) and refuses different cohorts/configs and incomplete routes. Do not pool the historical online setting, sparse temporal replay, and systematic camera-burst setting.
