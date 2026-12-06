# Shared proposals: what did the highlighted images actually show?

Read-only audit of the live, parked Nov 28 maze, run `20261128-170245-54430`,
dashboard revision 1784. It is **not the terminal snapshot**. We retained the
same default witness per member that Compare evidence selects on first open;
the operator may of course have chosen a different keyframe. Each contact
sheet redraws the original yellow measured 3-D samples over the archived
source RGB (not a filled mask). The independent SDF oracle labels the same
samples using that view's measured depth and its own capture-time optical truth.

There were **10 links**: 1 currently grouped, 5 still proposed, and 4
previously accepted but currently suspended. The UI lists all 9 non-grouped
cards under proposals. The terminal score of 2/48 is *distinct objects linked
out of jointly visible objects*, not how often these cards show sensible
matches.

| Sheet | Link prefix | Live state | What the default highlighted pair shows |
|---|---|---|---|
| [1](witness-pairs-1.jpg) | f8e5b2 | suspended | Bookcase dominates the scene but the dots mostly mark **floor** on both. |
| 1 | 144f86 | historical proposal | Same **bookcase** (151/180 and 138/180 points on it). A small share lands on nearby books/table. |
| 1 | 42d5b5 | grouped | Same **electric motor**, five object-labeled captures per rover. |
| [2](witness-pairs-2.jpg) | b84dbc | current proposal | Both see the same pump installation. A mostly marks reservoir 1; B marks neighboring reservoir 0 (97 points), reservoir 1 (64), and handwheel (29). Not a clean instance association. |
| 2 | d8b28e | current proposal | Same **toolbox** (118/120 and 124/124); all 5 + 3 witness captures are toolbox-labeled. B lacks two distinct contributing viewpoints for automatic promotion. |
| 2 | aaa946 | historical proposal | Dots on a wall in both views; **structure** is not a discrete object in the benchmark. |
| [3](witness-pairs-3.jpg) | caef1c | suspended | Dots on the architectural tile backdrop in both views. |
| 3 | 5665b1 | suspended | Dots visually on floor in both. B's selected frame postdates terminal truth; earlier witnesses on both are structure. |
| 3 | 3e76d0 | suspended | Same crate is visible, and B appears to mark it. A marks crate **and pots**: 101 crate and 54 terracotta points. B's default image has no frozen pose. |
| [4](witness-pairs-4.jpg) | f9b826 | current proposal | Visually the same tiled background; both selected images postdate terminal truth. |

Across **all ten default pairs**: 3 same dominant modeled objects, 3 pairs
dominated by structure, 4 mixed/unscored or missing one or both truth poses,
0 established as different dominant objects. This is not 100% object precision:
structure is one ontology class (not proof that two wall faces are identical),
making no decision on mixed support is intentional, and only three pairs have
unambiguous, modeled object labels on both selected views. Among the five
`state=proposed` cards specifically: two clear object matches, one confirmed
structure pair, one mixed endpoint, one outside capture-time truth.

The audit also labels all 60 member/witness observations (37 distinct captures)
retained by the inspectors. Counting each scored capture once per member gives
3 same-object, 4 structure-only, and 3 undecidable links; see [the point counts
and per-frame votes](audit.json). Never substitute a parked robot's present
pose for an unobserved historical one.

To regenerate without a live dashboard, pass a new output directory:

```sh
python simulation/gazebo/probes/audit_shared_witnesses.py \
  simulation/gazebo/.runtime/20261128-170245-54430 /tmp/crossmaps-witness-audit \
  --index simulation/gazebo/baselines/maze-v1-20261128/witness-audit/witness-index.json
```
