# Atrium: recovering measured object masks without relabeling a mixed parent

We cold-started each rover's supplemental tracker on the **last 22 scored RGB-D captures** of maze run `20261128-201629-80828`. Both arms use the same estimated poses, saved native E labels, viewpoint-diverse memory, geometric checks and object RGB-D certificates. For the treatment we reran the actual CPU eSAM, DINOv2 and MobileCLIP2 models plus at most 10 measured RGB-D detail regions per capture. A mask has to repeat with consistent pose, depth, shape and appearance before it can supply a *local* ID. The graph still requires two independent cross-rover RGB-D witnesses to share that ID. No simulated instance, color key, true pose or previous trial enters either matcher.

**Local result.** Named instances with a qualifying local ID on *both* rovers rose from **7 to 10 of 11** jointly visible physical instances in this suffix, including architectural surfaces. Before any shared-ID decisions, the added tracks gave 80 qualifying observations from 43 local track IDs (26 A, 17 B); these are deliberately not 43 physical objects. Three tracks predominantly covered background and ten had no classifiable pixels on the judge's grid. Several small observations of one can/plant are separate IDs: this policy still fragments objects.

| Repeated measured support | Classified 4-pixel-stride samples pooled over the captures | Interpretation |
| --- | ---: | --- |
| B crate, `mask:30` | 8,794 crate / 8,866 (99.2%) | Four captures. The other labels were 68 pot and 4 floor; mixed native E58 was **not** relabeled. |
| A crate, `mask:15` | 1,184 crate / 1,196 (99.0%) | Two captures. The cross-link actually uses A's already supported **native E52**. |
| B can, `mask:29` | 4,808 can / 4,808 | Four captures. A *duplicate hypothesis* for the same physical can already covered by B E62; not another true object. |
| Pot 0, A `mask:39` / B `mask:40` | 395/399 and 315/317 | Three captures per rover. High purity does **not** establish an independent shared match. |

The [paired offline render](atrium-source-mask-native-priority.jpg) uses the dashboard renderer: the new track projects only at depth-tested native mask pixels; the existing E owners replay only at retained support pixels. Both rendered frames show the same canonical crate ID `05f4038bd0ceb561993f`. B's original mixed E58 is not linked wholesale. A's native E52, however, contains **505/609** classified crate points in the full run, and a few green marks can be seen on the pots in the A render. The new shared link scores as a correct instance; that does **not** mean perfect part separation. Matching 99% of *classified* B-mask samples is not 99% coverage, an IoU, an exhaustive pixel label, or physical-rover performance. The saved legacy graph was frozen, not rebuilt with detail proposals fed back into fusion.

**Failure caught during development.** With legacy RGB-D certificates only, the effective graph had the floor and the can, zero wrong or unscored links in this suffix. Naively appending the new mask tracks added a correct crate but lost the correct can: competing hypotheses B E62 and B `mask:29` both match A E50. The raw margin is only 0.009. This is an instructive *regression*: observing more true object masks is not automatically more correct shared IDs. The two terracotta pots remain local: there were promising reciprocal pairs but insufficient independent viewpoints. The 11-instance denominator is this suffix only; see the [whole-route native-ID certificate experiment](online-object-certificates.md) for other runs/denominators.

**Corrected suffix.** A source-local duplicate is excluded from competition for a corroborated native match only if repeated same-rover measurements demonstrate that both labels sample the same colored surface patch. B E62 and B `mask:29` had four such captures; the two strongest covered 84%/96% and 97%/84% in the two directions, with current-capture DINO 0.98 and 1.00. They remain separate local labels. The corrected effective graph retains the can and floor while adding the crate: **2 → 3** correct distinct instances of 11, **1 → 2 furnishings**, **0 → 0 wrong** and **0 → 0 unscored** links. Crate confirmation had 12 strong capture pairs, including independent views on at least one rover. Pot 0 had three strong pairs without that viewpoint change; pot 1 had just one strong pair. These are not shared objects merely because the evaluator recognizes them.

Reproduce (read-only recordings; cached model weights required):

```sh
python simulation/gazebo/probes/score_source_mask_tracks.py \
  simulation/gazebo/.runtime/20261128-201629-80828 --tail 22 --audit
```

Optionally add `--image /private/tmp/atrium-masks.jpg` with a new filename. The production shared-ID renderer checks the same actual global ID contributes pixels in both JPEGs; it does not draw oracle masks. Optional `--cache <existing scratch directory>` stores only compact per-frame masks/model features for repeated analysis, not images/maps; disabled by default, limited to 128 requested captures and 64 MiB.
