# Atrium return: fresh validation, November 30

Question: do the local segment changes, same-patch evidence and whole-owner checks translate into stable, correct **whole-object** IDs on a new drive? Pose accuracy, proposal retrieval, patch recognition and whole-object sharing are separate outcomes. The scene graph and UI are never given the Gazebo labels. Neither participant is a physical rover.

### First new drive vs reference

Same generated maze and return route, clean simulation sensors, fixed noise seed, independent scan-based local poses, and automatic cross-rover alignment. The reference ended with 128 scored keyframes; the new trial with 110. Both were completely associated to independent optical truth, had disjoint sessions and capture IDs, and used the same scoring protocol. Real-time input selection varies; this is **not** a single-factor comparison on identical inputs. The comparison uses the sealed route endpoint, not later parked frames. [Provenance, denominators and individual outcomes](whole-identity-and-pose.json).

| Metric | Reference | Fresh 13:28 |
| --- | ---: | ---: |
| Distinct whole instances with repeat-supported shared IDs in final map / jointly visible | 13/66 | 25/65 |
| Repeat-supported furnishings among the **same** 47 eligible furnishings | 9/47 | 19/47 |
| Same comparison excluding books | 2/24 | 8/24 |
| Correct / predicted matched cross-rover sighting pairs **at capture time** | 174/176 | 240/240 |
| Correct pairs / all eligible same-instance sighting pairs | 174/8,758 (1.99%) | 240/6,748 (3.56%) |
| Confirmed relative keyframe pose RMSE: translation / rotation | 6.50 cm / 1.79° | 5.39 cm / 1.05° |
| Seconds from route start to first correct accepted pose constraint | 81.7 | 96.5 |

Repeated sighting pairs are correlated. 240/240 means no assessed false pairs, **not** that every object was found or every predicted node could be judged. Three terminal shared nodes duplicated physical instances on the fresh run (one in the reference). The first fresh run ended with both the crate and watering can in the final map, but only the crate was bilaterally identified on the selected first visit and it was not on the selected return. Both rovers retained a correct *local* crate owner. The same shared ID was withdrawn and reinstated five times with the same members. It was absent at captures 108 and 109 and back at 110. [Actual recorded decisions](whole-id-return-trace-headless.json). The ledger alone does not establish the reason for the withdrawals.

### New timing measure: opportunity to a correct shared ID

The clock starts when *both* rovers have independently seen the instance in a retained capture, not when the run starts. Success requires both cameras to actually emit the same correct whole-object ID, in the same uninterrupted shared-group membership epoch. A removal invalidates outstanding evidence for that group. Report the delay on the original coordinator receipt-time clock (neither CPU inference time nor simulation time). Absence of an eligible segment/owner and never-matched objects remain misses. This measures first recognition, not persistence. For fixed-horizon results require a full 30 seconds of recorded follow-up even if recognition succeeded sooner.

| Distinct objects, architecture included | Reference | Fresh 13:28 |
| --- | ---: | ---: |
| Independently visible on both | 66 | 65 |
| Independently nameable local segment on both at some point | 58 | 59 |
| Independently nameable local owner on both at some point | 54 | 52 |
| Correct shared object ID seen on both, at least once | 13 | 17 |
| Within 30 seconds / with 30 seconds of follow-up | 1/66 | 1/65 |
| Median seconds **among successes only** | 58.8 | 59.5 |

Segment and owner counts are graded separately: a pooled owner may be classifiable even when one component is not. The qualifying observations do not have to be simultaneous. [Reference object-by-object](identity-opportunities-reference.json) · [Fresh object-by-object](identity-opportunities-first-repeat.json).

**A like-for-like gain inside the fresh drive:** on exactly the same 110 retained captures, the recorded native whole-owner ledger correctly matched 219 of 6,748 eligible sighting pairs. The concurrently recorded scene-graph ledger, which can carry an existing shared ID through measured local reobservations, matched 240 of 6,748, with no additional judged wrong pair. It did not increase the distinct terminal object count in that comparison. This is stronger evidence for that particular mechanism than comparing totals across different drives.

### Where to improve before changing thresholds

1. **Prioritize verification, not automatic merging.** On the first fresh route, restricted to directly measured qualifying owners and using the same *estimated* terminal poses, simple reciprocal nearest-centre proposals named 30/65 instances vs 18/65 for production's direct eligible whole-owner links. Adding DINO named 31/65 but proposed the wrong book ↔ bookcase. Requiring agreement on disjoint capture subsets did not eliminate that error. Use these cues to schedule image/depth checks and explicitly test containment or neighboring surfaces, not to accept identities. These are transparent diagnostic controls, **not** external SOTA; their restricted roster is not the final graph's 25/65. [Both controls, limits and additional false merge](../maze-v1-20261130/owner-cue-controls.md).
2. **Separate loss of support from contradiction.** Record why confirmed identity support was withdrawn: conflicting measured geometry, ambiguous competitor, invalidated pose, or no longer evaluated. Test persistence only for missing information with a bounded lifetime; immediately retract on explicit conflicts, operator unlink, or invalid alignment. Measure recovery at the first return frame, false-neighbor duration and recovery time. Do not make IDs sticky to improve recall on paper.
3. **Get independent support earlier.** In time-ordered replay the first new drive had no shared patches for the crate or can in any of the four fixed test views (reference: each 3/4); using the completed map recovered 3/4 for the crate and 2/4 for the can. Pots 0–1 still had no correct patches on those views; pot 2 did not meet the bilateral-return visibility test. Trigger a small view-diverse capture/verification budget when a likely rendezvous occurs. Do not turn patch matches into whole-object matches. [Chronological replay](patch-prefix-20261130-132824-53854.json) · [Terminal evidence](patch-terminal-20261130-132824-53854.json) · [Supply of measured samples](patch-supply-20261130-132824-53854.json).

The crate's **whole-owner** check could pass even on prefixes 108 and 109 when evaluated with the final poses; all 25 retained candidate frame pairs were budgeted. That rules out simple pair-budget exhaustion **with those poses**, not a different online alignment. [Fixed-pose diagnostic](../maze-v1-20261130/crate-link-flicker-132824.json). In a [ledger replay with fixed poses](../maze-v1-20261130/crate-fixed-ledger-132824.json), a competing link occupied an endpoint despite the passing RGB-D checks. The simulated withdrawals were not at the same captures as the original live withdrawals. It demonstrates a mechanism, not the cause of the historical event. Log the winning competitor and which check actually caused a withdrawal before changing persistence rules. Independently, the stricter **partial-patch** check had just one qualifying crate witness pair and none for the can at 108/109, short of the two required; both had sufficient pairs at 110. These are distinct checks with distinct inputs and outputs.

### Second fresh run: does the result repeat?

**Replication with Gazebo and the dashboard visible.** We also ran the same automatic route from new sessions with the GUI and live graph available. At its independent cutoff (97/97 truth-associated captures), the finished map recovered **19/66** distinct whole instances, including **15/48 furnishings** and **5/24 non-book furnishings** versus 9/48 and 2/24 in its reference. The watering can and middle pot had supported whole IDs in the final map; the crate did not. None of the four qualified atrium fixtures had a common whole ID on the two selected initial/return pairs. Dense camera evidence supported four of 48 furnishings in both the reference and visible repeat, despite better final sparse graph coverage. [Full independent comparison](whole-identity-and-pose-visible.json).

| Measure | Reference | New run 1 | New run 2 (visible) |
| --- | ---: | ---: | ---: |
| Correct repeat-supported whole instances at cutoff | 13/66 | 25/65 | 19/66 |
| Correct/predicted scene-ID matches at capture | 174/176 | 240/240 | 157/157 |
| Recall across eligible sighting pairs | 1.99% | 3.56% | 2.88% |
| Ever observed same correct whole ID on both / eligible instances | 13/66 | 17/65 | 18/66 |
| Within 30 s of bilateral visibility | 1/66 | 1/65 | 3/66 |
| Relative keyframe pose (translation RMSE) | 6.50 cm | 5.39 cm | 2.99 cm |
| Time to first correct automatic alignment | 81.7 s | 96.5 s | 98.4 s |
| Crate / can: same measured patch in four fixed views, chronological replay | 3/4 · 3/4 | 0/4 · 0/4 | 4/4 · 3/4 |

On the visible drive, **the crate's measured patch was recognizable on all four fixed views in chronological replay despite the missing shared whole-crate identity**. The same method found zero such views on the first fresh drive. This is a useful demonstration of the distinction and of its variability, not stable production-wide recall. The terminal and chronological reconstructions need not be monotonic: newer optimized geometry can remove a patch certificate. Pots 0/1 did not get correct patches in either fresh return test; pot 2 was not bilaterally eligible. [Chronological visible return](patch-prefix-20261130-133838-55392.json) · [Measured patches across the drives](measured-patches.md) · [Visible time-to-ID measurements](identity-opportunities-visible-repeat.json).

The frozen simple baselines repeated the retrieval/verification split: on the visible drive, geometry alone nominated 33/66 distinct correct instances but also a book/bookcase error; appearance-assisted geometry nominated 34/66 and introduced an additional wrong adjacent-book match. Production direct confirmations on the eligible roster reached 15/66, with no adjudicated wrong links. A cautious split-half shadow reached 21/66 here with no adjudicated wrong links, yet the very same rule made a book/bookcase error on the previous drive. **No shadow candidates were applied.** [Visible same-roster controls](owner-cues-visible-repeat.json) · [Visible split-half test](repeatable-cues-visible-repeat.json).

On the first fresh drive, two specific held patch-witness camera pairs had roughly 15 cm relative translation error at prefix 109 and less than 1 cm at 110. Forced image-wide RGB-D verification failed before that correction and passed afterward. Ground truth was used only to diagnose the difference, not to select production matches. Good route-wide pose RMSE can hide a critical misalignment exactly when an object is seen. [Pose diagnostic](patch-pose-20261130-132824-53854.json).

### Research positioning

Cross-agent instance alignment is already part of [OpenMulti](https://openmulti666.github.io/); [MR-COGraphs](https://arxiv.org/html/2412.18381v1) also merges multi-robot open-vocabulary graphs. An experimentally testable contribution here is **identifying a measured part early while withholding whole-object identity, then repairing or retracting it with new independent evidence**. It is a hypothesis, not a priority or SOTA claim. The first fresh drive exposes a weakness in precisely the early-recognition part.

Freeze the method first; test ordinary rooms, repeated layouts and independently held-out real revisits. Compare online whole-instance recall *at matched false-neighbor rates*, recognition delay with misses retained, boundary/owner coverage, after-gap switches, pose error and compute. Compare aligned-map association on the same poses and end-to-end runs with the same available sensors/heading. MR-COGraphs uses a compass for rotation in its alignment procedure and uses GT poses for Replica, so its headline numbers are not directly comparable. [3RScan/RIO](https://arxiv.org/abs/1908.06109) provides annotated real repeated scans; [SG-Reg's released graph pairs](https://github.com/HKUST-Aerial-Robotics/SG-Reg) are suitable for a registration/node-correspondence component comparison, not a substitute for a full online identity evaluation. Report results by independent scene and seed, not uncertainty computed from thousands of correlated frame pairs.

### Reproduce

```sh
./simulation/gazebo/start.command --benchmark --course maze --maze-route atrium-revisit --local-pose scan --perspective-checks --witness-search --open-dashboard
# After the route freezes; use the project ROS Python environment:
python3 simulation/gazebo/baselines/maze-v1-fresh-validation/summarize.py simulation/gazebo/.runtime/20261130-112831-46640 simulation/gazebo/.runtime/20261130-132824-53854
PYTHONPATH=crossmaps_dino_experimental:simulation/gazebo:simulation/gazebo/probes python3 simulation/gazebo/probes/score_identity_opportunities.py simulation/gazebo/.runtime/20261130-132824-53854
```

The dashboard's **shared entity count** instead shows distinct *currently confirmed system IDs*, regardless of whether a simulator can name them. It is not ground-truth recall. **Shared world → Scene graph** overlays measured entity centres and co-observations, not object meshes or physical-contact edges.
