# Recovering a measured compact part after a missed observation

On the next capture an object can still be visible even though its connected
color/depth region got smaller, was clipped by the image, or changed shape
enough to fail the normal tracker. The secondary path can label that current
region with an **already mature source-local ID**, but cannot create an ID,
change its first/last trusted 3-D measurements, or extend its expiry. The
proposal itself has to come from the current RGB-D image. The original and
latest witnesses must both reproject visibly into it; most of its new points
must in turn lie near the old measured surface. Current color and measured
DINO must agree, without a comparable rival region or owner. Only the
current depth/color-checked pixels get the overlay. Losing a boundary test
never licenses a bounding-box fill or fusion of adjacent objects.

| Frozen maze route | Extra local observations | Correct pairs from distinct views under one compact ID | Distinct correctly shared furnishings | Wrong / mixed / unscored shared links |
| --- | ---: | ---: | ---: | ---: |
| [Atrium, 100 captures](reacquisition-endpoints-atrium.json) | 19 | 201 → 221 | 16 → 18 of 48 | 0 / 1 / 1, unchanged |
| [Earlier drive, 115 captures](reacquisition-endpoints-repeat.json) | 31 | 294 → 326 | 14 → 19 of 48 | 0 / 0 / 1, unchanged |

All new *shared objects* in this ablation were individual books. Neither
run lost a previously confirmed furnishing. On the 100-capture run the
tracker additionally recovered one local sighting of outer pot 2; this
did **not** give that pot a shared ID. Of the 19 and 31 additions, 16 and
25 had both a unique scorable prior and a scorable new view. Every one
agreed, with 1,325/1,325 and 1,880/1,880 known point labels agreeing across
the additions with an unambiguous prior; the other additions are not proof
of correctness. There were no scored cross-object pairs under one compact
ID in either arm on either drive. This is not object-level mask IoU.

Both drives visited the same simulated maze. This is a fixed-capture test
with fresh identity registries, fixed input local poses and the same
rendezvous correction in each arm. Local predictions precede simulator
scoring. It does not measure performance on changing scenes, moving objects,
an unrelated layout, or real rovers. The standalone ablation does not stack
other experiments (registered held-view links, wall tracking) onto these numbers.

The maze enables this under `perception.compact_reacquisition`, only when
compact parts run. `--no-compact-reacquisition` turns it off; the
physical-rover default stays off. No recording is rewritten, and there's
no extra persistent map or per-entity history. At most six additional
regions may occupy unused slots within the original limit of 24 per capture.
In an isolated 100-capture replay, the 98 calls to the additional stage
took <0.1 ms median, 21.9 ms at the 90th percentile and 46.4 ms maximum
(wall-clock time; excludes normal tracking and inference).

**Outer-pot failure trace.** On the 100-capture run rover A already produced
two distinct views under compact ID 168 (510 → 524: 0.398 m and a changed
image). The 12.8–13.5 cm pot outline had IoU 0.82. At 539 and 555, another
current owner, `mask:171`, had 11/11 visible seeds inside that outline;
both captures repeated the same 524 viewpoint. Stealing the pixels back
would inflate counts, not add an independent view. Earlier compact ID 142
(424/444/463) saw a smaller 9.8 cm footprint from one unchanged viewpoint.
Between 484 and 496 the rover turned ~99°, outside the compact tracker's
continuity window. [Frame-by-frame mask and gate trace](outer-pot-a-history.json).

**Additional shadow ablation (not enabled).** Ordinary DINO agreement for
142 ↔ 168 is only 0.45, but at a 3 cm radius bilateral measured-surface
overlap is 92%/68% and 100%/84% in the two independently positioned close
views. A general two-member local alias test checks repeated bidirectional
visibility, geometry, and measured appearance of nonconcurrent tracklets
from the same session; it never joins a chain through a third ID.
It related the two pieces of pot 2 on the
[100-capture recording](cross-turn-certificate-atrium.json) and also
found one correct outer-pot join, two correct book joins and one unscored
join on the [115-capture recording](cross-turn-certificate-repeat.json).
No link formed across 11 or 6 scored neighboring pot/pot or pot/crate
tracklet pairs respectively. No additional shared furnishing resulted
on either route (18 → 18 and 19 → 19): reducing local fragmentation is
not enough to prove a cross-rover identity.

Reproduce each paired run with the simulation Python and cached DINO weights:

```sh
python simulation/gazebo/probes/score_patch_reacquisition.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/score_patch_reacquisition.py simulation/gazebo/.runtime/20261128-170245-54430
```
