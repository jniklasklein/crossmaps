# What another robot contributed to boundary evidence

On identical captures, the corroborated furnishing layer contained **73,896
correct samples from the observing rover's other views versus 94,056 using both
rovers (+27.3%)**, at 99.06% precision in either case. The original tentative
observations remain available. These are improved confidence and coverage of
existing identities, not newly discovered objects.

[Measured 3-D map](shared-boundary-map-124043/boundaries.ply) ·
[vertex attributes and ID lookup](shared-boundary-map-124043/manifest.json) ·
[scores, schedule and diagnostic ballots](boundary-consensus-124043.json)

## Same-capture ablation on 111 frozen views

Held fixed: actual automatic shared IDs, estimated route-end poses, robot
session, depth, and native pixel grid (stride 4). A sufficiently pure owner
in the same 4-cm cell votes only when its measured endpoint is within 3.5 cm
of the query and 2 cm along the donor ray. Views less than 15 cm apart are
not independent. The target capture cannot vote for itself. No simulator
pose, instance name, ground-truth mesh, or unobserved pixel votes. All votes
are frozen before grading. The class credited to each saved canonical ID
is fixed across arms from the baseline bilateral camera-majority report.
This grades the **actual camera IDs** (including the crate, even though the
3-D endpoint metric withheld credit). It is not an online time-to-ID or
held-out-scene test.

| Evidence shown | Correct / wrong furnishing samples | Precision | IoU (all 48 furnishings) |
| --- | ---: | ---: | ---: |
| Original measured masks | 105,722 / 7,778 | 93.15% | 19.23% |
| Remove contradicted ownership, both rovers | 105,710 / 7,117 | 93.69% | 19.25% |
| Require two independent donor views, own rover | 73,896 / 698 | 99.06% | 13.62% |
| Require two independent donor views, both rovers | 94,056 / 889 | 99.06% | 17.33% |
| Require three independent donor views, both rovers | 70,763 / 482 | 99.32% | 13.05% |

Corroborated pixels cover less than the full silhouette: precision and IoU
answer different questions. All scored floor/wall samples in the two-view
core were correct, but wall and floor coverage fell from 29.25% and 56.98%
to 14.60% and 16.83%. Replacing the original observations with this core
would lose real evidence. The final graph and pose remain fixed even in the
past-only arms; route-prefix comparisons isolate new *boundary* evidence.

## Why ownership votes alone didn't fix the crate

At the scheduled atrium midpoint, **544 of 551 bench samples** incorrectly
colored as crate by A had another view supporting that same ID. None had
even one competing measured owner. On B, 110/115 wrong pot samples were
likewise reinforced and none had a competing owner. Repeated segmentation
errors are not independent evidence simply because the camera moved.

The two-view core improves A's crate precision from 82.51% to 96.26%;
coverage stays at 99.24%, though 107 bench points still pass. On B,
precision improves from 94.91% to 96.69% but 73 pot points still pass and
coverage drops from 98.43% to 95.39%. No new shared pot ID is implied.
On these **same fixed query frames**, there were no corroborated crate
samples at 75% of the route. At 90%, 95%, and 100% of observations,
A's correctly corroborated crate samples grew **2,121 → 2,881 → 2,886**
and B's **1,163 → 1,571 → 2,132**. Coverage improved; precision did not
increase monotonically.

## Inspect without starting Gazebo

Open [boundaries.ply](shared-boundary-map-124043/boundaries.ply) locally in
a PLY-capable point-cloud viewer. Bright parent color = corroborated;
muted = tentative; red = disputed. Vertex scalar `trust` is respectively
2, 1, or 0 for filtering. `shared_id` resolves through the manifest; 0
means multiple parents occupy the cell. `source_bits` identifies the sources
directly observing the voxel; it is not the number of corroborating views.

One real measured XYZ endpoint is retained per voxel. The bounded example
contains 20,680 corroborated, 77,335 tentative and 1,985 disputed voxels
in 2.2 MiB, after deterministic spatial thinning to 100,000 points.
Only already-shared pixels appear. These 3-D counts are not camera scores.
To regenerate with the project's Python environment, from the repo root:

```sh
python simulation/gazebo/probes/export_boundary_map.py \
  simulation/gazebo/.runtime/20261129-124043-21109 \
  /tmp/crossmaps-boundary-inspection --max-voxels 100000
```

The output directory must be new and outside recording storage. It is a
disposable snapshot of that specific run and estimate; the mapper never
reads it. Rebuild from revised estimates rather than reusing old geometry.

## Independent repeat: 106 captures, same settings, much poorer starting masks

[Fresh actual camera pair](actual-atrium-135930.jpg) · [fresh graph and
camera counts](actual-terminal-135930.json) · [unchanged replay](boundary-consensus-135930.json).
The new drive completed the same three meetings. Both inputs had exact masks
for every capture, used each drive's own automatic graph and were independently
graded with that drive's measured poses and geometry. The measured-keyframe
graph on the new drive earned 16/47 furnishings, 5/17 walls and 0/1 floor.
Only **four** furnishings met the separate bilateral camera-name gate (all in
the reading nook), versus thirteen in the earlier drive.

| Fresh drive, all 106 frames | Correct named furnishing samples | Wrong known samples | All furnishing coverage |
| --- | ---: | ---: | ---: |
| Original measured masks | 4,132 | 65 | 0.79% |
| Two distinct witness views, own rover | 2,640 | 0 | 0.51% |
| Two distinct witness views, both rovers | 3,567 | 0 | 0.68% |

Using both rovers added **927 correctly corroborated samples (+35.1%)**
over the single-rover core. Zero observed false positives in this small
*named* subset does not establish perfect precision, whole-object recovery,
or correctness of ambiguous shared groups. Of 522,129 known furnishing
samples, only 24,686 were painted with *any* shared ID; 20,489 of those
belonged to a group without a reliable bilateral name. Only 190 of
1,440,632 visible floor samples received any shared color; none belonged
to a credible bilateral floor group. The confidence layer cannot manufacture
missing parents. For named walls it contained 42,407 correct samples
using one source versus 61,041 using both, with no wrong known samples.

The scheduled atrium midpoint exposes this distinction. The same group on B
colored 2,307 crate samples and 238 pot samples; on A it colored just **one**
crate sample, with 41 pot, 26 floor and 24 bench. This was *not* a bilateral
crate match. The watering can did have IDs on both cameras, but two duplicate
IDs colored only 18 samples total on A and 78 on B (all correct). The middle
pot had one clean tiny ID (7 samples A, 6 B); neither outer pot had its own
credited ID. The repeat supports the **confidence-layer benefit when evidence
exists**, not a claim that segmentation or shared identity recall is solved.
