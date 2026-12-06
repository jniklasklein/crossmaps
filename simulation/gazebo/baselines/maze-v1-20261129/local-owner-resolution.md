# How much boundary detail can the local owner grid represent?

In these maze runs the native segment memory has **one owner per 15 cm voxel**.
The exact camera masks, optional compact/floor/wall tracks, source-local entity
IDs, and the optimized camera pose are different representations. They are not
limited to one color in this grid. This diagnostic asks only about the
representational ceiling of **one fixed ownership ID per occupied local cell**.

We replay native measured depth at the mapper's stride (8), range and grid
origin, using its *estimated* source-local optical poses. Grid addresses are
never shared across rovers. Ground-truth geometry independently names known
depth samples; unknown pixels are excluded from scoring (not from subdivision).
For each occupied cell an oracle assigns the most frequent correct label.
Even that assignment necessarily mislabels the minority, or has to abstain.
This is a lower bound on errors in the forced-label task, **not the observed
mapper error**. These totals weight measurements, not objects or square meters.

| Fixed route / grid | Occupied addresses | Unavoidable mislabels | Crate samples in mixed cells | Pot samples in mixed cells |
|---|---:|---:|---:|---:|
| 97 captures · 15 cm | 23,694 | 12,468 | 2,909 / 6,995 | 1,334 / 1,527 |
| 97 · adaptive RGB-D | 27,989 | 4,604 | 172 / 6,995 | 523 / 1,527 |
| 97 · 5 cm | 131,625 | 735 | 32 / 6,995 | 60 / 1,527 |
| 111 captures · 15 cm | 23,323 | 13,999 | 2,314 / 7,703 | 1,498 / 1,669 |
| 111 · adaptive RGB-D | 27,879 | 4,332 | 374 / 7,703 | 750 / 1,669 |
| 111 · 5 cm | 138,886 | 681 | 95 / 7,703 | 153 / 1,669 |

A “mixed cell” contains samples of two or more distinct named surfaces or
confirmed background. A pot sample in such a cell is **ambiguous**, not
necessarily mislabeled. Across all known samples there are 728,826 and
833,205 measurements respectively. Finer grids lower ambiguity also by
reducing the number of observations per cell: they do not prove stronger
association or higher recall on a new view.

The intermediate arm does **not** know which cells contain two true objects.
It divides a 15 cm cell into 5 cm children when within-cell RGB standard
deviation exceeds 28 levels (at least four returns), or smallest-axis metric
point-cloud RMS reaches 1.2 cm (at least six returns). The condition must
be observed in at least two captures of that rover; captures can be nearby
and are not claimed as independent viewpoints. The retained captures select
the terminal set of refinements; there is no causal generalization claim.
It removes 63% / 69% of the unavoidable fine-label conflicts for only 18% /
20% more occupied addresses on the two drives. The matching color-only arm
removes only 16% on either drive. Address counts estimate geometry
cardinality; they are not measured runtime RAM.

### What changed in the runtime

The per-segment support cap now samples distinct spatial cells, not the
newest set of cells ahead of all prior ones. Replaying the same face cannot
vote out another face. Evicted cells cannot be claimed on projection;
restoring an older index ignores ownership not backed by that segment's
retained support. If overlapping masks propose two owners for one border
voxel, neither gets a confirmation vote. Source IDs and mapping thresholds
are unchanged. By default a single observation is already pre-capped, so
the stale-owner guard is particularly relevant for reduced budgets/direct
fusion; no evidence ties that bug by itself to the crate in this run.

The adaptive pitch trial is **offline only**. Moving native IDs onto a
separate finer grid is a schema and geometry change, not just a viewer
parameter. The split/merge support and entity-neighborhood extents must use
the same owner-grid units; free-space rays must exclude the true fine hit,
not clear all children of a coarse voxel. Semantic query and split
descriptors need an explicit fine-to-coarse key lookup. Checkpoints must
record/version the owner lattice separately from CLIP voxel memory. The
local-to-shared projections must be tested against held-out views before
enabling it in a live mapper. Neither these runs nor physical profiles were
reconfigured. A separate fine **ownership** layer avoids storing a dense
feature embedding per child.

Raw counts: [97 captures](voxel-owner-resolution-121248.json) · [111 captures](voxel-owner-resolution-124043.json).
Reproduce with `python simulation/gazebo/probes/audit_owner_voxel_resolution.py simulation/gazebo/.runtime/20261129-124043-21109`.
