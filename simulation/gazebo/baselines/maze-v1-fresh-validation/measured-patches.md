# Measured shared patches: independent atrium returns

A patch is a set of corresponding measured samples, not a whole entity. Both scores below use the independently selected **last visible capture before** and **first visible capture after** the away holds, on each rover. A score of 3/4 means the *same* patch ID was present on three of those four views. A floor or another part never receives credit for a fixture. Pot 2 is not counted when there was no qualifying gap on both rovers.

The chronological replay starts a blank geometry estimator and sees only the stored source observations that had arrived by each test capture. This measures what can be reconstructed at those times, not a history of what was drawn in the live UI. The terminal arm also uses original measured witnesses, but includes the finished route's estimated poses and later observations; initial witnesses and reobservations both count. The completed route captures are bound to their separate saved estimator cutoffs.

| Drive | Eligible fixtures | Crate, chronological → terminal | Can, chronological → terminal | Pot 0 / pot 1 / pot 2, chronological → terminal |
| --- | ---: | ---: | ---: | --- |
| [Reference](../maze-v1-20261130/patch-correspondences.md), 128 captures | 4 | 3/4 → 4/4 | 3/4 → 4/4 | 0/4 → 0/4; 0/4 → 0/4; not eligible |
| [Repeat 1](patch-prefix-20261130-132824-53854.json), 110 captures | 4 | 0/4 → 3/4 | 0/4 → 2/4 | 0/4 → 0/4; 0/4 → 0/4; not eligible |
| [Repeat 2](patch-prefix-20261130-133838-55392.json), 97 captures | 4 | 4/4 → 3/4 | 3/4 → 3/4 | 0/4 → 0/4; 0/4 → 0/4; not eligible |

**Repeat 1.** The [terminal matcher](patch-terminal-20261130-132824-53854.json) had 14 correct named relations over 10 distinct instances, 8 on coarse background, 9 unscored and none adjudicated as different (reference: 10 correct on 9 instances). The can had 88 known-correct sample pairs and 1 unscored; the crate had 134 known-correct. More route-wide evidence did **not** translate into earlier stable return-view IDs. The terminal can certificate includes capture 110, later than the last selected return (109).

The [chronological birth trace](patch-birth-20261130-132824-53854.json) explains why. At arrivals 108 and 109, the final crate segment pair passed contact verification in only **one** frame pairing; the can in **zero**. Neither reached the two-view witness gate. At arrival 110 the same pairs passed in **23** and **21** frame pairings, respectively, and both patches were emitted. One earlier crate frame pairing was scheduled at 94, but failed the independent image-wide RGB-D agreement then and passed at 110. Thus these misses cannot be repaired by removing the final ID-competition veto. Pose and scheduling can both change what gets tested; this trace alone does not isolate which caused every rejected pair.

We separately [force-tested the **unchanged** image-wide gate on the same historical camera pairs](patch-pose-20261130-132824-53854.json), whether or not the scheduler selected them, and judged the relative transforms against true optical poses only afterward. Between prefixes 109 and 110 one crate witness's **translation error fell from 14.9 cm to 0.8 cm**, and a can witness's fell from **15.3 cm to 0.9 cm**. Both failed the unchanged gate under the former estimates and passed under the latter. These are camera-pair errors, not trajectory RMSE. Scheduling more candidates alone would not have repaired those particular pairs before the late pose correction.

**Repeat 2.** The [terminal matcher](patch-terminal-20261130-133838-55392.json) had 18 correctly named patch relations over 12 distinct instances, 13 on coarse background and 2 unscored; no judged wrong relation. It contained two separate can patches. *Some* part of the can appeared in all four views, but the *same* patch ID in only three; giving 4/4 would conflate the two. For the crate, conversely, the causal replay actually had the same patch in all four views; the bounded terminal export retained it in three. Retrospective coverage is not necessarily monotonically increasing as witness selections change. This does not imply the two objects were merged. On this run's [fixed views](patch-supply-20261130-133838-55392.json), both eligible pots had zero mutual **adjudicable** contacts at both estimated and true poses. The crate had 54–55 and the can 40–50 with estimated poses. Report sparse coverage and missing observations, rather than inferring that the pots did not exist.

**Why the pots are hard:** The [reference](patch-supply-20261130-112831-46640.json) and [first repeat](patch-supply-20261130-132824-53854.json) separately inspect raw inputs on those fixed views. For each pair of rover views we count mutually nearest target-named samples within 3.2 cm on *one* segment pair. This uses truth to diagnose observations, not to improve the estimator. Unadjudicated samples are not necessarily wrong; colors, DINO and independent-witness requirements are **not** tested by this count. Actual patch birth can use different captured pairs and direct RGB-D registrations.

| Repeat 1: available target contacts | Before: estimated / true optical pose | Return: estimated / true optical pose |
| --- | ---: | ---: |
| Crate | 52 / 54 | 62 / 61 |
| Watering can | 27 / 48 | 52 / 52 |
| Pot 0 | 5 / 5 | 5 / 5 |
| Pot 1 | 4 / 8 | 9 / 9 |
| Pot 2 | No independently qualified bilateral comparison | No independently qualified bilateral comparison |

The birth gate needs at least seven mutual measured samples per capture pair. Even exact poses did not give pot 0 seven *adjudicable* contacts at either chosen visit; investing in more usable compact-object surface samples is a better first test than relaxing the whole-object association threshold. In contrast, pose error nearly halved pot 1's recoverable contacts on the first visit (in the reference, 2/9 and 3/9 for estimated/true). Test alignment refinement using an independent static neighborhood, not a pose fitted to two candidate pots.

The separate [repeat-1 whole-owner negative guard](peer-guard-20261130-132824-53854.json) kept 15 correct and 3 ungraded distinct direct certificates; [repeat 2](peer-guard-20261130-133838-55392.json) kept 12 correct and 2 ungraded. Neither unchecked arm proposed a known wrong one. These are null comparisons on these drives, not proof the guard prevented fresh false merges or covered unidentified pots.

To reproduce with the simulator Python environment from the repository root (prints JSON, does not write to recordings):

```sh
run=simulation/gazebo/.runtime/20261130-132824-53854
python3 simulation/gazebo/probes/score_surface_correspondence.py "$run"
python3 simulation/gazebo/probes/replay_patch_return.py "$run"
python3 simulation/gazebo/probes/score_fixture_patch_supply.py "$run"
python3 simulation/gazebo/probes/replay_neighbor_guard.py "$run"
python3 simulation/gazebo/probes/trace_patch_birth.py "$run" --terminal simulation/gazebo/baselines/maze-v1-fresh-validation/patch-terminal-20261130-132824-53854.json --diagnose-pose
```
