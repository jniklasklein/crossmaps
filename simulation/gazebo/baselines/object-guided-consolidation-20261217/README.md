# E32 · One object, several observations

17 Dec 2026 · H42–43 · Offline causal replay, not a change to the robot default. [Local and fixed-view audit](audit.json) · [Search and pose scores](scores.json) · [E31 control](../object-guided-correspondence-20261217/README.md).

## Intervention

At each capture the [local grouper](../../../../crossmaps_dino_experimental/collab_consolidation32.py) builds three nested partitions from the existing 3D samples, local DINO descriptors, RGB and depth. No future, peer, motion, outcome or semantic reference is used. **J** is the original grouping. Only the owner field changes in the two matcher inputs, never the number, order, quality or coordinates of measurements. The original owner remains recoverable from the local tree. This tests single-frame grouping, not a new persistent tracker.

- **D · duplicate.** Require a reliable descriptor, quality ≥0.5 and ≥8 measured samples with a depth residual under 4 cm. Compare 3D neighbour support at 0.9 × the larger median sample pitch (clamped to 1–7 cm), capped at 5.2 cm. Native duplicates need ≥65% and ≥80% coverage in the two directions (either order), cosine ≥0.80. A nested auxiliary mask can be attached to a tracked part at ≥65% mask coverage or ≥42% and ≥72% reciprocal coverage. It can never bridge two groups or enter a packet. Auxiliary attachment only cleans up the interpretation and display.
- **F · add planar joins.** Require ≥16 samples and a two-dimensional plane fit, normals within 7°, symmetric centre-to-plane error ≤3.5 cm, cosine ≥0.78 and similar median colour. Require three distinct contacts spanning ≥7 cm with depth supported along the gap (nine probes, each within 2.8 cm of inverse-depth interpolation). Closest samples must be within 1.65 pitches and 9 cm. Recheck all component pairs for appearance and plane consistency. A parallel surface behind a gap does not qualify.
- **O · add composition.** Require ≥12 samples on either side, the same contact test and similar appearance. When both planes are reliable require 20–145°; do not bypass the planar rules for parallel patches. Minimum cosine 0.72 for saturated pairs, 0.88 otherwise. Limit a joined object to eight native parts and a 1.65 m diagonal between the pooled 5th and 95th percentiles. Pairwise descriptor, chroma and intensity checks constrain chains. These development thresholds are not universal object definitions.
- **K, T, L, H** defer ambiguous fits for J, D, F, O respectively, without changing their searches. The [E31 matcher](../../../../crossmaps_dino_experimental/collab_correspondence31.py), RGB-D verifier, context tests, registration tolerance (10 cm / 5°) and pose solver are frozen. Ownership influences the one-per-owner seed, competition for extras, reliability of unowned parts, caps, spatial reinforcement and independent conflict counts. Thus a change can remove correspondences as well as add them.

## Controls

1. [Audit](../../probes/consolidation_audit32.py) the induced relation on all eligible local part pairs, not just direct joins. Count newly co-owned parts and conflicts, including transitive ones. On the 923 E30 G search-time placements, re-evaluate all four representations on identical camera pairs. Reproduce the sealed J assignments before scoring. E31 holdout geometry measures the same surface, not the same object. Replica labels are categories; only the Gazebo maze supplies physical IDs. Aria has no object reference in this protocol. Unresolved pairs remain in the denominator.
2. [Replay](../../probes/consolidation_replay32.py) each treatment from empty histories on the same five indoor scenes, five recorded maze drives and eight negative clips. Reuse sealed J/K. Repack from scratch and charge the actual compressed bytes within the same 128 KiB credit per release per directed peer. Changes in owner strings can change compression. Only native measurements after paid requests may use the deterministic memo. [Score](../../probes/consolidation_score32.py) after sealing every scene; compare both query identity and the two camera pairs behind each wrong confirmation. Report indoor scene-mean and maze pooled RMSE separately.

## Findings and decision

D matched 2,273 of 8,821 auxiliary masks to parents across 1,864 captures. No new native duplicate pair passed. J and D have identical choices, bytes and scores. The auxiliary mask audit is separate: on the maze 148 agreed with their assigned instance, 1 book/bookcase conflict, 211 unresolved.

| New local pair memberships, including transitive ones | F vs D agree / conflict / unknown | O vs F agree / conflict / unknown |
|---|---:|---:|
| Maze · physical IDs | 346 / 0 / 53 | 168 / 1 / 210 |
| Replica · classes | 767 / 15 / 203 | 427 / 27 / 167 |
| Aria · unlabeled | 0 / 0 / 65 | 0 / 0 / 125 |

On the maze, known same-instance joins increased from 20 to 534 among 3,311 same-label pairs; 33 known baseline conflicts became 34. Unknown memberships rose from 198 to 461. The **one new conflict** is a crate joined to a pot (46640, check 183, parts 190 and 188, cosine 0.964 and closest samples 1.47 cm apart). Zero distinct pot–pot joins, but there are just three judgeable pairs in three correlated frames of one drive and one pot lacks a local track. This cannot demonstrate stable identity. On the indoor captures the number of frame-local owners over eligible parts fell from 21,288 to 19,945. Do not equate fewer owners with higher accuracy.

| Method | Fixed pairs | Supported / disjoint / unknown | Indoor successful queries / 3,564 | Team RMSE cm | With deferral hits / RMSE cm |
|---|---:|---:|---:|---:|---:|
| J / K | 5,338 | 2,560 / 31 / 2,747 | 834 | 5.043 | 809 / 5.105 |
| D / T | 5,338 | 2,560 / 31 / 2,747 | 834 | 5.043 | 809 / 5.105 |
| F / L | 5,332 | 2,557 / 31 / 2,744 | 833 | 5.043 | 808 / 5.106 |
| O / H | 5,260 | 2,549 / 32 / 2,679 | 832 | 5.041 | 807 / 5.106 |

- J→O on fixed G cameras: 45 new assignments (13 supported, 1 disjoint, 31 unknown), 123 removed (24 supported, 0 disjoint, 99 unknown). Known same-instance maze correspondences 271→268; still 55 different matching physical IDs summed by drive. The room0 chair was a development example. P22 ↔ P18 is still the only chair correspondence, now attached to a larger parent on each camera.
- Indoor: 12 changed choices, 1 query gained (Apart-2 #1846), 3 lost (Apart-2 #1760, #1839; room1 #121), 831 correct under both, 23/24 links, zero wrong proofs. No changes in the no-layout purchase shadow or common-fit veto. The 5,503 checks cost 376,929,273 bytes under J/D, +263 under F and +914 under O. Very small paired changes on repeated views, not independent samples or evidence of improved trajectory quality.
- Maze: 938 checks, 68,507,963 bytes under J/D, +66 under F, +219 under O. All four policies retain 143/170 query hits, the same seven wrong proofs and 11 wrong factors, 6.41 cm RMSE. With deferral: 140/170, zero wrong proofs or factors, 2.14 cm. The eight twin clips offered zero eligible layout placements; no confirmations throughout. No new wrong proof identities in any cohort.
- Grouping alone during the final parallel replay took 15.751 s for 1,238 indoor captures and 3.349 s for 552 maze captures (12.7 and 6.1 ms per capture on average). Excludes perception, packing, networking, matching and solving.

**Decision:** keep the reversible local hierarchy for investigation. Do not promote this change to default alignment. Test independent part selection with a separate parent-level budget and a multi-view boundary veto before trusting object composition. A clearer chair does not prove a better camera choice.

## Reproduction

Use the [E31 environment and sealed inputs](../object-guided-correspondence-20261217/README.md), a fresh GROUPS directory, one BLAS thread and the original Replica archive folder. Different recordings may be sharded with `--scenes`; complete all shards before scoring.

```sh
python -m consolidation_replay32 "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS"
python -m consolidation_score32 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS"
python -m consolidation_score32 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS"
python -m consolidation_audit32 predict "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS"
python -m consolidation_audit32 seal "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS"
python -m consolidation_audit32 score "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" --archives "$ARCHIVES"
python -m consolidation_audit32 check "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" --archives "$ARCHIVES"
python -m consolidation_labels32 "$INDOOR" "$GROUPS" "$ARCHIVES" --workers 6
```

[Inspector](../../../../crossmaps_dino_experimental/COLLABORATIVE.md): append `--parts "$PARTS" --groups "$GROUPS"`. Try room0 O #103 and 46640 O #183. Group details compare stages without reranking. Method switches the full replay. Post-hoc checks on direct local joins are separate from E31 cross-view reference checks. The optional [label export](../../probes/consolidation_labels32.py) is bound by [digest](labels.sha256); keep recordings, trees and per-observation files private.
