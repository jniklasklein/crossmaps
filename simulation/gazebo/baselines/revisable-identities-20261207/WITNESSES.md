# What survives between ordinary pose keyframes?

These are **offline redesign experiments**, not new production shared IDs. Simply accumulating more masks can also repeatedly confirm a wrong owner. We tested spending an existing camera slot differently, then storing a few source-owned object measurements instead of another full keyframe. [Scores, actual bytes, admissions and terminal claims](witness-storage.json).

## Spend the same whole-frame slots

The motion mapper grants the same slots as stock. At a grant, compare the current observation with up to two already-seen observations from the same source, calibration and feature space, within 0.7 s, 7.5 cm and 4°. Favor compact, currently depth-visible sites poorly covered by recent grants, especially where another measured site is nearby. A stored observation keeps **its own** capture time, frame and pose; a possible new link cannot be published before the grant. Do not trade the first observation, cross a rejected pose, duplicate a capture, buy a larger payload per slot, or exceed the stock run's exact total encoded-byte ceiling. Cached stock grants are used for the paired experiment; this is not a second production pose-graph process.

On the earlier replay the best alternative would cost an extra **24,110 bytes**. On the new approach the three preferences each cost **27–107 kB** more; on the oblique holdout the sole preference cost **34,403 bytes** more. None was bought. The backend reproduced stock frame counts, bytes and strict distinct shared objects (4, 4 and 2, respectively). This particular policy did **not** solve selection. It does not show that a more flexible byte allocation cannot help.

## Keep source-owned object observations separately

We fed the frozen **contrast-witness** local output to a cold native backend. A separate bounded bank attaches small, currently depth-tested camera-space point samples and a DINO descriptor to the last admissible native submap, even on non-keyframes (maximum 1.25 s from anchor). Per source it keeps up to **48 owners × 3 diverse views × 40 actual points**. Repeated copies of a capture do not count. It stores no full images or GT. At read time, only currently aligned submaps under a confirmed cross-rover loop are eligible; updated transforms and competing assignments can invalidate a claim. This first version assumes static objects during the short clip and proposes **patch** correspondences. It does not invent an alias for a mixed or fragmented source ID.

A shadow proposal needs geometrically and visually compatible support in both directions from independent exposures on **both** rovers and a margin over available rivals. After prediction, the evaluator names the two actual source IDs using both stored measured samples and source observations from the whole clip. Insufficient labels stay unknown.

| Bank input | Development approach | Oblique holdout |
|---|---|---|
| Ordinary retained keyframes only | 0 terminal claims | 2 unknown, 0 named correct |
| Include intervening measured views | 2 unknown, 0 named correct | **Middle pot correctly paired**, 1 unknown |

Neither experiment modifies native publication. In particular, the holdout still has **2/8 confirmed shared objects**, not three. Its correct shadow endpoints are existing, source-scoped `mask:5` and `mask:23`. On the holdout, nine claims appeared and seven were withdrawn; terminal accuracy alone conceals that churn. A terminal negative control either revoked alignment or shifted rover B ±20 cm along world X: no claims survived those three interventions on either route. This is not a comprehensive false-positive test.

For an offline diagnostic we requested the original color/depth captures **after choosing the finalists**, without using labels. The native compact geometric/color check found eight successful cross-camera view pairs for the holdout pot, including an independently corroborating pair. The other holdout candidate passed none. On the development route one unjudgeable candidate also passed the independent check: geometric agreement does not by itself establish the intended physical object. These checks cover finalists, **not all competing owners/occupied patches**. They also used raw captures not present in the little bank: six files (2.84 MB) or eleven (5.34 MB) per route. They are not a free production verifier.

Including intervening views cost **0.55/0.57 MB** of additional encoded bank payload at cutoff and about **21/24 ms mean** per processed capture in those CPU runs. This is extra storage, not evidence that the strict baseline byte budget was met. Keep this arm in shadow. Next test: retain bounded RGB-D crops for competing owners; challenge the match with an independent view before publishing, and enforce a *combined* real byte budget. An unknown or withdrawn claim must never silently become a scene-graph edge.

**Different-room transfer (frozen parameters):** on the Pump Gallery route, keyframes alone produced one unjudgeable terminal claim. Including intervening views found three correctly corresponding patch pairs on just **two** distinct physical objects: two correspondences on the previously shared toolbox, and one on a **reservoir missing from the native shared map**. All three passed independent view-pair color/depth checks when 12 original captures (5.40 MB) were fetched. Revoking alignment or translating rover B ±20 cm left no terminal claims in these particular tests. The bank occupied 0.57 MB encoded and took ~26 ms mean per capture. The duplicate toolbox is a concrete reason **not to publish one object ID per passing patch pair**.

## Reproduce in fresh scratch

Use the [capture/bootstrap recipe](CAPTURE.md) and [local contrast replay](contrast-witness.md) first. For each clip (paths below are placeholders):

```sh
python simulation/gazebo/probes/replay_witness_slots.py CLIP STOCK/control/shared_inputs CONFIG STOCK/shared.json NEW_SLOTS.json
python simulation/gazebo/probes/replay_micro_witness.py CLIP CONTRAST/shared_inputs CONFIG NEW_RETAINED.json --retained-only
python simulation/gazebo/probes/replay_micro_witness.py CLIP CONTRAST/shared_inputs CONFIG NEW_ALL.json --pose-stress
```
