# Can an explorer-like DINO signal distinguish object parts from neighbors?

Read-only comparison on three independently captured runs of the same furnished
maze. Among different **local segment IDs** co-observed by one rover and within
25 cm measured 3-D support distance, can similarity rank parts of one physical
object above neighboring, distinct objects? Each track pair contributes one
median score over its qualifying captures. An independent run-matched Gazebo
oracle labels the actual observed surface points for evaluation only; mixed,
unknown, structure-only, or label-changing comparisons are not treated as
known physical-object pairs. Appearance scores never use the oracle's masks
or gaze/instance centroids. All five columns use identical pairs in each run.

| Run | Same object / neighbors | Saved track DINO | Current surface patch pool | Single patch per surface | Saved CLIP | Nearest measured 3-D distance |
|---|---:|---:|---:|---:|---:|---:|
| Nov 27 | 39 / 23 | .650 | .632 | .637 | .550 | .628 |
| Nov 28 control | 45 / 27 | .691 | **.780** | .650 | .688 | .677 |
| Nov 28 updated | 77 / 97 | .499 | .565 | .579 | .537 | **.716** |

Values are rank AUROCs (1 is ideal, .5 chance ordering), **not link precision**.
The updated run has more detected parts and many more close distinct-object
pairs. Its median current-surface pooled cosine was .821 for same-object parts
and .811 for neighbors. Thus useful high DINO similarity is not a reliable
instance boundary on that population. Conversely, DINO won on the control.
These correlated captures in one layout do not define a universal ordering.

The saved descriptor is the source segment's normalized, history-backed
appearance embedding. For **fresh** evidence we read the original stored BGR,
convert to RGB, and call the same `CrossMapsNode.compute_dinov2_dense_features`
used for perception: cached unmodified ViT-S/14, 518-pixel letterbox, normalized
14-pixel patch tokens. We project each measured surface sample into that exact
letterbox. Pooling averages distinct occupied tokens once each; the click-like
column instead compares the single most-supported token on each surface
(deterministic tie break). This emulates a reproducible pair of clicks, not the
operator's intent, and tests same-camera comparisons, not cross-camera retrieval.
An unbounded similarity overlay can fire on context or material. Even the same
patch can cover two segments: 51/150, 71/181, and 199/443 eligible per-capture
comparisons respectively touched at least one common token.

```sh
python simulation/gazebo/probes/part_cues.py --dense-dino \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430
```

Two CPU inference threads, 141 total full-frame forward passes, no new model
downloads, robot motion, or state writes. For the no-inference baseline omit
`--dense-dino`. This is cue separation, not a threshold fitting or end-to-end
shared-link experiment.
