# How many physical entities actually got a shared ID?

Source: 358 retained captures, from three independent recordings of the **same**
maze. The development run informed thresholds; these are same-layout repeats,
not evidence of generalization to unseen layouts or hardware. The previous
layered part-link replay recovered 1, 4, and 3 of the 48 shared furnishings.
Missing source segments previously capped what the shared linker could recover.

| Terminal, confirmed | Captures | Furnishings | Physical walls | Floor slabs | Distinct correct with correct role / all IDs | Unique-instance F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nov 27 development · 140316 | 120 | 42/48 | 11/17 | 1/1 | 54/98 (55%) | 0.659 |
| Nov 28 repeat · 165411 | 123 | 44/48 | 12/17 | 1/1 | 57/100 (57%) | 0.687 |
| Nov 28 repeat · 170245 | 115 | 36/48 | 11/17 | 1/1 | 48/91 (53%) | 0.611 |

An ID receives one vote per capture, not one vote per pixel. Both rovers must
agree on the same physical target; a majority on one rover cannot rescue a
different object on the other. Recall credits each visible target once. Strict
precision divides distinct correctly typed targets by **all** confirmed groups:
extra IDs on the same toolbox, a wall fragment called a furnishing, and groups
that cannot be scored are not free. F1 uses that same precision and recall.
In particular, *correctly linked a piece of an object* does not mean *recovered
the entire clean object*. The object head before part grouping had whole-object
mask IoU ≥ 0.5 on both rovers for only 32, 34, and 30 confirmed targets.

## What changed

* Generate additional regions from measured color, depth discontinuities and
  connectivity at multiple scales. Keep the images, masks and IDs for each
  rover separate. Use local tracks, estimated 3D support, appearance, competing
  matches and independent capture pairs to link them. Ground truth does not
  generate proposals, align poses or set a per-run threshold.
* For part → parent links, reproject the parts and require a common, fairly
  tight enclosing region seen repeatedly by **both** rovers. All child links
  and witnesses survive. The conservative rule made 2, 4, and 3 parent groups;
  all nine grouped pieces of the same true object. This did not solve all
  fragmentation. In particular, a detector can reliably reidentify a handle
  and a latch without knowing they belong to the same toolbox.
* Fit connected floor/wall patches to registered depth in an estimated
  gravity-aligned frame. Join patches only on plane agreement **and measured
  spatial overlap**, not infinite-plane or material similarity. A reversible
  surface group keeps the contributing captures; a dense object candidate is
  treated as a surface alias only if both rovers see it on the *same* linked
  surface. A doorway or lack of observed overlap can legitimately yield
  multiple predicted IDs for one long wall. Do not hide this in the score.

## Falsification and next benchmark

A deliberate bad registration reproduces a real failure mode. With the last
run's *same local tracks*, but rover B's estimated shared pose shifted by
0.4 m or 2 m, the object matcher alone still confirmed one wrong known-object
pair at each offset. It confirmed nothing at 20 m. The scene-level guard now
requires independent reciprocal RGB features, measured 3D agreement, and
held-out pixel/depth reprojections before any kind of shared entity can be
confirmed. All three nominal recordings passed (4/4, 2/3 and 3/5 disjoint
capture pairs). All nine shifted registrations (three offsets × three
recordings) failed, so the scene replay withholds confirmation rather than
trying to fix robot localization. This tests global translation faults, not
all possible errors or local deformations. Reproduce the fault via
`probes/stress_dense_links.py` and `probes/dense_registration_gate.py`.

On the 115-capture recording, injecting a **0.4 m** X error into rover B's
estimated registration (local object tracks held fixed) reduced independently
confirmed object-head outputs from 77 to four: three structural matches and
one wrong object link. A **2 m** error left one wrong object link and one
structural match. A disjoint **20 m** shift left no matches. An estimated map
transform is evidence, not ground truth; coincident similar geometry can
still deceive a pairwise matcher.

For promotion to live automatic identities, test causal prefixes (no future
poses), ID stability as the map realigns, untouched layouts with moved
objects, repeated instances with the same appearance, occluders, and
surface-only scenes. Report recall *and* one-to-one precision by role, wrong
neighbors, fragmentation, and abstention under a bad transform. The prototype
does not alter robot localization or live IDs.

[Measured mask examples and full-track audit](dense-rgbd-link-replay.md) ·
[Dense observations and parent-group ablations](../../probes/DENSE_OBSERVATIONS.md) ·
[Original sparse, layered comparison](part-link-replay/layered-results.md).
