# E11 · Confirming one place without a rival

15 December 2026 · H7, H9, H10 · Offline, end-of-survey development replay. No production settings, robot processes, archived measurements or E0–E10 results changed.

**Outcome.** The full Aria replay recovered six correct links. Neither the original twin-room replays nor their three-stream stress tests gained a wrong link. They gained **no** links, not even in the common gallery. This is not a two-robot solution. Leave the live default alone.

## What was held fixed

We reused the [E10 inputs](../object-guided-transfer-20261215/README.md), Aria rooms 0/1 and the Kimera-Multi sample from ROMAN. Real Aria photographs have rendered optical depth. These are replay agents, not simultaneous robots. On both sets we reran the ordered top two per earlier agent, the E9 survey and E8 cold/full schedules. The preparer checks ordered jobs, successful transforms (absolute error ≤1e−8), verifier outcomes and original certificate counts. The replay verifies E10 full and cold selection, block and fit parity for the original rival and direct controls. It hashes inputs, local pose, descriptors, surfaces and order. The original sensor, motion, retrieval and RGB-D verification limits apply, including the 8 m verification setting. No extra inter-agent measurements in E11. Historical simulations use the same matcher on newly constructed slices. No claims about navigation, radio bytes or runtime.

A **fit** is one source-to-target camera transform. A **link** selects one agent pair with its supporting measured fits; we count a pair once per case. Scoring follows decision, using the original 10 cm AND 5° bounds on each fit. All constituents must pass. Any known wrong fit makes a link wrong; otherwise a missing pose makes it unscored. No precision estimate for an empty selection. A link is not a shared object ID or a full-map accuracy measurement.

## The two changes

1. **Check a transferred objection** ([code](../../probes/challenge_history.py)). Only for an indirect scene veto dominated by free-space conflicts. Do not waive a direct objection, appearance majority or independent depth veto. Test one alternative prediction: refit successive local views using the frozen RGB-D verifier. Require at least one complete same-agent, same-source path up to 16 views; retain the old motion on an uncovered side. Each step and the final changed prediction must agree at both camera origins within 18 cm and 7°. Use the original cross-agent fit. Recheck the historical images: no veto, at least as many testable parts, fewer than half contradictory. In both directions require ≥40 measured rays before and after, strictly more 15 cm inliers, depth RMSE crossing from above 6.5 cm to at most 6.5 cm and ≤18% new free-space conflict. Recheck remaining historical pairs. This is a bounded sensitivity test, not a covariance model or a new positive vote.
2. **Replace a missing rival with a joint witness** ([code](../../probes/challenge_joint.py)). Preserve existing E8 reuse decisions. Never override an actual rival. Use only three eligible single-place agents (within-visit camera separations <4 m). Every side must have a native two-fit certificate after scene, depth and encounter checks. The motion criterion is unchanged: at least one camera changes by 12 cm or 6° plus thumbnail change ≥0.12. Exclude any material contradiction. No exposure may support different sides. Two sides must each use four distinct captures and have at least one fit with a matched landmark edge: distinct patches, reject duplicate known ownership, DINO ≥0.80, centers within 20 cm, spread ≥50 cm on each side, distances agreeing within 18 cm. The third side can reuse one image internally, never both. This means 11–12 captures per proof, and six actual fits, never a transitive link without direct evidence.

For each of 2×2×2 choices, form inverse(T_CA) × T_CB × T_BA in local map coordinates and bound the induced displacement at every used camera center by 18 cm and the angle by 7°. In A coordinates use the respective B→A and C→A mappings. These are closure tolerances, **not** the external reference test. Enumerate AB, BC, AC by the numeric agent order. Each list sorts by the trigger check then the other check. Among the first 1,024 structurally eligible combinations minimize the maximum normalized displacement or angle. No partial triangle on failure. The limit bounds scored triangles, not the cost of constructing them. This pilot is designed for three agents; it does not reconcile overlapping proofs in a larger graph.

## Results and ablations

[Summary](summary.json) arrays are correct / wrong / unscored. [Aria and ROMAN decisions](e10.json) link to capture IDs via the zero-based order. Counts refer to full archive unless marked cold.

| Decision | Original history, Aria correct links | Revised history | Qualification |
|---|---:|---:|---|
| raw | 6 | 6 | Unguarded two-fit diagnostic; dangerous in replicas |
| strict | 0 | 0 | Original E8 rival/independent loop |
| direct | 4 | 5 | Four exposures without a rival requirement |
| three, motion | 4 | 5 | Six exposures in three mutually corroborating fits, then require both cameras to move |
| layout, photo | 3 | 4 | Also require two landmark edges, then a photometric witness |
| geometry | 3 | 3 | Joint eight-way closure without context guards or positive layout |
| guards | 3 | 3 | Add the context guards; still no positive layout |
| joint | 3 | 6 | Layout on two strong sides but close only the three trigger fits |
| robust | 3 | 6 | Final: layout and all eight closures |

The raw diagnostic is not an adopter. The layout and photo rows are rejected alternatives, not extra paths to acceptance. In all joint rows the fallback supplements strict (which selected nothing here). Native cold controls: 24/71 Aria fits, four raw links, no defended links. ROMAN still 0/97 full, 0/64 cold, no links. No conclusion about the original ROMAN algorithm. Original full archive: 77/228 fits in Aria 0 and 174/228 in Aria 1, all correct. We score each policy separately.

- Room 0: 19 distinct local checks withdrew three propagated vetoes (two unique historical comparisons). Corrections 9.55/13.85/13.08 cm and 2.03/4.40/4.26°. Testable parts 6→9, 20→31 and 20→33. Worse-direction depth RMSE 10.05→3.43, 8.73→4.39 and 8.74→4.15 cm. No other successful Aria fit needed revision. A stricter exploratory check bounding cumulative motion at a remote seed as well kept two objections; rotation about a distant point matters.
- The final Room 0 proof uses A0 twice for A–B (B250 and B400). A25, A50 and two distinct C views anchor A–C. Different B and C exposures anchor B–C. All 12 supporting transforms across the two rooms passed the reference test. Worst closure, distinct captures, passing combinations within the search budget: Room 0 **9.59 cm / 1.69°, 11, 41/1024**; Room 1 **4.57 cm / 1.83°, 12, 1024/1024**. Many combinations reuse images.
- Development disclosure: a first-valid all-eight loop in Room 0 barely passed (17.994 cm). An attempted limit on the raw Cartesian product missed Room 1 before reaching even one disjoint witness. We bounded eligible combinations and minimized worst residual instead. These are development results on known data, not a preregistered test.
- [Sensitivity](sensitivity.json): hold the ranking, guards and motion estimates fixed, suppress one exposure as positive support, and search again. For non-selected exposures the initial proof remains available by construction. In Room 0 removing A0, A25, A50 or C450 lost all three links; 56/60 retained all three versus 60/60 in Room 1. This is not a full pipeline rerun after dropping a sensor frame.
- For each room, permuting each side’s certificate order before layout filtering (NumPy default RNG seeds 0–7) recovered all links in all eight shuffles even **without** scene evidence. The fixed-order advantage of positive layout in Aria is a search effect, not proof it is necessary. A cap on eligible triangles is not an equal CPU budget.

## Negative controls and costs of abstention

- [Two-agent twins](twins.json): four completed Nov 24 recordings, each replayed as stationary twin hold, hold plus five seconds turning, route through final benchmark window, and shared gallery alone. These overlap. The original painted and text holds produced 10 wrong fits each. In turns the four-exposure direct control selected one wrong link (9083); in the gallery one unscored link (6906). No final links in any slice. The single-place triangle is unavailable with two agents. Gallery alone had 59 correct and 45 unknown fits; the new rule did not recover its links. No history veto withdrawn in these original slices.
- [Three-stream twins](twin_trios.json): for each native A+B, add A or B from any other run as C. Keep source IDs and local chronology, interleave by within-stream receipt rank. Same geometry, appearances may vary. Across 24 combinations × hold, turn, gallery, 3,744 scheduled checks. Some RGB-D bundles repeat bit-for-bit; only 2–3 distinct bundles per hold. During turns the geometry-only triangle selected two wrong sides and one unknown. In galleries six unknown. Guarded and final: no selections. The history test withdrew 55 veto occurrences, all in the gallery, none on holds or turns. Historical truth is truncated: score from associated pose, a lower bound on separation during guarded windows or unanimous original verdict on the identical directed pose. Otherwise mark unknown. Never turn unknown into a correct decision.
- [Terminal](terminal.json) and Annex [survey](survey.json) / [held](held.json): 337 + 17 + 7 isolated pairs of visits, withholding alternative places. Of 3,388 checks there were 86 correct and 475 wrong fits. Raw picked eight correct and 64 wrong. Direct, three, motion and layout each picked eight correct and one wrong. Even the photo check (seven correct) accepted that same distinct pair of ticket islands, terminal-000-002. Strict and final picked none. The new fallback did not solve these eight opportunities.
- [Terminal triples](trios.json): exhaustive one visit per distinct agent, 1,680 combinations, 42,896 ranked check occurrences. Screen for at least one successful fit per side; 69 remain, including 16 with a real pair and zero with a genuine three-way meeting. Only these 69 are scored for comparisons. No skipped case can form a triangle. Geometry-only had 44 cases with three raw certificates, 22 with disjoint candidates, 17 confirmed triangles, **42 wrong / 9 correct sides**. Guarded without positive layout and final: zero sides, losing all nine correct selections as well. This isolates a benefit of the combined guards, not any one semantic threshold. Cases reuse captured evidence; counts are not independent error rates.

## How to reproduce

Use the pinned E10 environment and the same working tree as E10, including its pre-existing local dependencies. This is not a standalone distribution of the matcher, model weights, releases or archive. From the repository root verify the included reports without the sensors:

```sh
shasum -a 256 -c simulation/gazebo/baselines/object-guided-fallback-20261215/sources.sha256
python simulation/gazebo/probes/summarize_challenge.py simulation/gazebo/baselines/object-guided-fallback-20261215
```

For a new replay set E10_DATA to the E10 prepared root (room0, room1, roman), TERMINAL_WIDE to the E5 wide survey, ANNEX_DATA to the root containing survey-2 and held-01, and TWINS to the local simulation runtime with the four run directories and archived-recordings. OUT must be a fresh empty directory. Follow the earlier baseline protocols to prepare the inputs; archived twins require the original recorded evidence. Use the existing offline mapper environment:

```sh
PROBES=simulation/gazebo/probes
REF=simulation/gazebo/baselines/object-guided-transfer-20261215
for scene in room0 room1 roman
do
  python "$PROBES/challenge_cache.py" "$E10_DATA/$scene" "$REF/$scene" "$OUT/$scene-cache.json" --workers 3
done
python "$PROBES/challenge_replay.py" e10 "$E10_DATA" "$OUT/e10.json" --cache "$OUT"
python "$PROBES/challenge_replay.py" terminal "$TERMINAL_WIDE" "$OUT/terminal.json"
python "$PROBES/challenge_replay.py" trios "$TERMINAL_WIDE" "$OUT/trios.json"
python "$PROBES/challenge_aliases.py" "$ANNEX_DATA/survey-2" "$OUT/missing.json"
python "$PROBES/challenge_replay.py" annex "$ANNEX_DATA/survey-2" "$OUT/survey.json" --cache "$OUT/missing.json"
python "$PROBES/challenge_replay.py" annex "$ANNEX_DATA/held-01" "$OUT/held.json"
python "$PROBES/challenge_replay.py" twins "$TWINS" "$OUT/twins.json"
python "$PROBES/challenge_replay.py" twin_trios "$TWINS" "$OUT/twin_trios.json"
python "$PROBES/challenge_sensitivity.py" "$E10_DATA" "$OUT" "$OUT/e10.json" "$OUT/sensitivity.json"
python "$PROBES/summarize_challenge.py" "$OUT" --save
```

Next falsification: unseen agents with genuine shared regions and deceptive three-way overlaps, fixed search budget and multiple fixed orders. For two cameras test a request outside the common repeated region. Keep gallery recovery and false-link counts paired. Do not equate loss of false links through abstention with generalization.
