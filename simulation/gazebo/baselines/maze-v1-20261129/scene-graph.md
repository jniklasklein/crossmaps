# Stable identities before building a scene graph

Paired, offline replay of the Nov 29 **12:40** and **13:59** independent maze drives. Both original route-end recordings, pixels, native cross-rover decisions and poses were kept intact. Inputs were the 111 and 106 retained captures respectively. Graph construction used no Gazebo labels; only evaluation sees the independent simulated optical poses and depth-validated instance names.

| What changed | First drive | Repeat drive |
| --- | ---: | ---: |
| Visible object-views with multiple local IDs in the same capture, native → causal repair | 319 → 295 | 348 → 316 |
| Adjacent owned transitions losing **every** ID, native → causal repair | 24/499 → 24/499 | 26/470 → 26/470 |
| Post-gap transitions losing every ID, native → causal repair | 38/85 → 38/85 | 44/83 → 44/83 |
| Of these: post-gap loss for furnishings | 17/38 | 20/34 |
| Of these: post-gap loss for walls; floor | 18/43; 3/4 | 19/44; 5/5 |
| Correct shared-ID sightings / all same-instance cross-rover sighting pairs, actual native → causal replay | 187 → 190 / 6,990 | 140 → 146 / 6,549 |
| Locally merged owner pairs with repeat truth agreement / disagreement / insufficient, at cutoff | 21 / 0 / 7 | 24 / 0 / 4 |
| Distinct objects with repeat bilateral support for a shared node, at cutoff | 23/66, unchanged | 19/65, unchanged |
| Distinct true co-observation pairs recovered, baseline → repaired | 436 → 473 / 865 | 431 → 440 / 872 |
| Redundant, supported edges for already credited physical pairs, baseline → repaired | 1,369 → 1,130 | 1,424 → 1,165 |

The repair removed duplicate representations, **not** longitudinal fragmentation after an absence. Both drives kept exactly the same scored local view coverage and had zero scored same-capture merges of different named neighbors. An initial tie-breaking policy introduced two extra display-ID switches on the first drive (a book and a handwheel); selecting the incumbent seen alone before both aliases qualified removed both with no new transition regression. This is not proof against false merges in the eleven unscored pairs or in new scenes.

**Rendezvous:** the watering can qualified on both drives but still has **two shared nodes** each time. The crate and outer terracotta pots do not meet the repeat bilateral naming test on either drive; the middle pot qualifies only on the repeat. These are stricter claims than a matching thumbnail or a plausible proposal. The pots have no scored post-gap reacquisition opportunities in these drives; a dedicated revisit route is needed to measure that behavior.

**Relations:** the repaired graph reached its 4,096-edge limit on both drives. Of those emitted edges, 1,603 and 1,605 passed the two-witness test, 198 and 173 had a contradiction, and 2,295 and 2,318 lacked sufficient evidence. Precision *among adjudicated edges* is 89.0% and 90.3%; only 39.1% and 39.2% of **all** emitted edges were supported. Witnesses are sampled from early and recent captures per contributing rover. Distinct-pair recall rose partly because reducing duplicate IDs lets more relations fit the bounded list. This is co-visibility, not a claim about contact or semantic relationships.

**Interpretation:** conservative repairs help build a smaller, better-supported graph. They do not make most common objects share a stable online ID yet. The [optional controlled return course](../../MAZE.md#optional-return-to-the-same-atrium-objects) collects rendezvous **after gaps**, deliberately returning to the same objects from modified viewpoints while preserving difficult side-by-side negative controls. Judge that change on both positive continuity and false neighboring-object merges, not just the number of accepted links.

[Full first drive](scene-graph-124043.json) · [Full repeat](scene-graph-135930.json) · [Protocol and replay command](../../probes/SCENE_GRAPH_EVALUATION.md)
