# Why the objects next to the floor were still local

**Run:** `20261128-201629-80828`, 102 Gazebo-truth-associated captures. At the
route's terminal sample the production graph recovered **1/48** shared-visible
furnishings (a pump-gallery reservoir). Only 25 had classified segment support
from both rovers and 11 had classified, locally owned support from both. The
other three effective links were one structural, one unscorable and one wrong
(returns table ↔ bookcase). Visible-in-both means *sometime during the route*,
not necessarily at once. The screenshot’s shared floor is not a furnishing.

| Frozen tile-atrium pair | Where it fails in production | What the captured points actually show |
|---|---|---|
| A E50 ↔ B E62 (watering can) | Pooled DINO cosine **0.632**, below 0.80. CLIP 0.837, centers 5.2 cm apart, bidirectional 12-cm overlap 87%, best capture-pair 6-cm overlap 95%. | **499/500** classified point votes on A and **442/442** on B lie on the can. Capture-local DINO ranges **0.347–0.897** (all-surface pooled 0.797) rather than the historical segment prototypes' 0.566–0.703 (all-surface pooled 0.612). The two pooled values use all retained surfaces; the live gate uses its five selected capture slots. |
| A E52 ↔ B E58 (crate silhouette) | Pooled DINO 0.578; CLIP 0.840; centers 32.5 cm apart, pooled overlap 54%, best fine overlap 32%. | A has **505/609** classified points on the crate. B has **67/357** on the crate, **155/357** on terracotta pots and **135/357** on structure. No B E58 capture had an unambiguous target majority. Treating the entire E58 as *the crate* would be a wrong merge. |

Correcting only camera poses with the independent simulator optical truth does
not unblock either pair. This does not establish metric alignment everywhere;
it isolates the first gate on these two examples. Low prototype cosine alone
cannot distinguish an appearance change from a neighbor merge. Better capture-
local evidence is needed for the can; the mixed crate support must be separated
or left uncertain. Instance-vote counts describe measured archived pixels,
not dense coverage of the displayed masks or unique physical surface points.

### Why not simply loosen (or tighten) one threshold?

Of 48 mutually visible furnishings, 25 had classified segment support from
both rovers, 11 had classified effective local owners on both sides, and only
9 had owners on both sides with at least 70% of their classifiable surface
observations voting for that item. Eight of those nine first failed pooled
DINO: the atrium rubber plant, electric motor, second reservoir, toolbox,
nook lamp, ottoman, atrium bench, and watering can. Only the first reservoir
(`reservoir_1`) passed the full current gate. Pixel overlap in a camera frame
does not guarantee spare point support or correct whole-parent ownership.

One accepted edge joined A E10 and B E13. A's E10 had one classifiable
returns-table capture; B's E13 had four classifiable bookcase captures. The
sparse judge therefore calls the link wrong. The actual clouds are mixed:
A shifts from chiefly tabletop to chiefly shelf, plus books; not the
same as two clearly separated, pure entities. The edge passed on three
capture pairs with 25–28% fine overlap; its pooled memory DINO was 0.802
and pooled capture-local DINO over all its direct surfaces was **0.921**.
Stronger capture-local appearance alone is not a veto.

A held-out check of projected explicit local owners (visible to within 7.5 cm
of the depth image; nearest direct labeled point within 7.5 cm) still gave
the hypothesized partner the plurality on all three pairs. From A into B the
counts were 48/84, 47/84 and 41/81; in reverse 48/63, 48/62 and 65/65.
Conversely, a correct historical motor link saw about half its known points
go to competing local IDs, and a correct historical reservoir had still
more competition at the later checkpoint. Separate depth islands also occur
on legitimate measured parts of the motor. These checks against the three
earlier mazes did **not** justify a generic whole-parent veto. Prefer a
reversible patch agreement with its own support to relabeling the parent.

Reproduce from the repository root (read-only):

```sh
python simulation/gazebo/probes/diagnose_furnishing_links.py \
  simulation/gazebo/.runtime/20261128-201629-80828 --inspect 50:62 --inspect 52:58
```
