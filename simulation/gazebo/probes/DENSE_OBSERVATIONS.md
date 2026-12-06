# Replay RGB-D object proposals without modifying a recording

The dense probe asks whether the original camera data contains enough evidence to recover the same object from both rovers. It is a **proposal bank**, not a list of accepted objects. Local part tracks, global object estimates, and oracle scoring are separate stages. No process here connects to ROS or writes a robot or map.

From the workspace root, using the existing ROS/perception Python:

```sh
conda activate ros_humble_env
python -c 'import cv2,numpy; print(cv2.__version__, hasattr(cv2.ximgproc.segmentation,"createGraphSegmentation"))'
run=simulation/gazebo/.runtime/20261127-140316-40803
scratch=/private/tmp/crossmaps-dense-observations-v1
python simulation/gazebo/probes/replay_dense_observations.py "$run" --cache "$scratch"
python simulation/gazebo/probes/score_dense_observations.py "$run" --cache "$scratch"
python simulation/gazebo/probes/replay_dense_links.py "$run" --cache-root "$scratch" --out /private/tmp/maze-estimates.json
python simulation/gazebo/probes/score_dense_links.py "$run" --cache-root "$scratch" --predictions /private/tmp/maze-estimates.json
python -m unittest simulation/gazebo/test_dense_observations.py
```

Use an empty output path per experiment. Run the same commands separately on `20261128-165411-52512` and `20261128-170245-54430` for same-maze validation. The timestamp selects a matching benchmark evidence directory, and the route-end frozen ID list excludes subsequent parked captures. The first-stage generator reads original registered BGR and metric axial depth; it reads only the capture ID list from the evaluation sidecar, never its poses or object labels. The RGB-D matcher uses *estimated* map poses; oracle poses and scene geometry enter the separate scoring programs only.

**Reproduction and resources.** Only NumPy and OpenCV **with contrib/ximgproc** are needed for region generation (tested 1.26.4 and 4.11.0 in the existing environment). The fourth proposal family uses OpenCV graph segmentation, not SAM/CLIP, PyTorch, SciPy, or scikit-image. Two color/depth connectivity partitions, a depth-continuity partition and a color graph give alternative explanations of a view. Connected components preserve pixel separation; near duplicates are suppressed but enclosing and enclosed parts are not destructively merged. Recording raw regions allows association to be rerun or reversed.

Each compressed NPZ contains up to 96 boolean masks at the exact original pixel coordinates `[::4,::4]`, plus proposal score, method, source SHA-256, implementation version and capture ID; it contains no ground truth. An index is meaningful **only with its own run, capture and generator version**. The single-writer cache refuses new writes beyond 64 MiB per run or 256 MiB total; all 358 masks files together took approximately 3.4 MiB on disk. A transient atomic file may exist while a frame is being written. No automatic deletion, cache copying into recordings, or periodic background job. To reclaim space, move just the generated timestamped subfolder(s) inside the scratch directory to Trash; archived RGB-D inputs and maps are separate. On systems without `/private/tmp`, pass a writable scratch path to both generators and scorers.

On this Mac the 120-capture development route measured **40.7 ms median, 63.2 ms p95** prediction time per 960×540 capture on one OpenCV CPU thread (5.9 s total for read + predict, excluding output compression and the separate matcher). These are terminal replay measurements, not a live throughput claim.

**Interpretation.** `score_dense_observations.py` reports a one-to-one visible-object mask match at IoU ≥0.50 and a separate part-purity score. Unknown depth pixels are excluded; a region needs at least 50% known support. A visible object occupies ≥0.075% of the sampled frame, and “small” means <0.5%. For the three routes the number of jointly visible objects with such a whole-mask proposal **on each rover** was 47/48, 47/48 and 46/48; requiring ≥2 matched captures per rover gives 46/48, 45/48 and 43/48. These are proposal ceilings, **not** shared-link success rates. Whole-mask matches took only 7–8% of the raw proposals; other rows include valid object parts, alternative outlines, walls/floor and unresolved regions. Use the link scorer for actual identity precision, recall, duplicates and neighbor contamination.

**Optional appearance routing, not required by the RGB-D method.** `replay_dense_semantics.py` uses the already-installed MobileCLIP2-S2/dfndr2b weights offline. A transfer score reuses a source patch descriptor only with measured projected support. Direct scoring runs the image encoder on a dimmed-context crop and compares generic indoor item vs architectural-surface phrases. Unknown is NaN; neither a negative cosine margin nor missing appearance deletes geometry. To replay the separate two-witness semantic ablation:

```sh
python simulation/gazebo/probes/route_dense_predictions.py "$run" /private/tmp/maze-estimates.json \
  --device cpu --out /private/tmp/maze-clip-scratch --prediction-output /private/tmp/maze-clip-routed.json
```

This leaves the geometry-only prediction unchanged. Direct crop scoring is capped at 512 requested representative crops by default (not all frame regions); the optional model/weights, PyTorch, Pillow and OpenCLIP are already part of the project perception environment. Use `--device mps` on a GPU-enabled Mac or `cpu` otherwise. Use the same scorer as above on the separate output. The region bank need not be regenerated to test this routing rule.

**Optional reversible part parents.** `replay_dense_enclosures.py "$run" /private/tmp/maze-estimates.json --cache "$scratch" --out /private/tmp/maze-parents.json` tests enclosing-region evidence without changing any geometry/appearance threshold of the locked matcher. It backprojects original witness pixels and uses depth-consistent projections into other captures. A tight, enclosing region must recur on **both** rovers in at least two measured captures each; a large region containing two unrelated objects is insufficient. Proposed parents explicitly contain their original child rows, witnesses and enclosure proof. No transitive single-link chains. The conservative arm combined 2/4/3 pairs across the original development and two validation runs, respectively. Each of these nine combinations joined children independently scored on the same physical object; other ungrouped duplicates remain. Distinct shared targets stayed 42/44/36 of 48. Strict unique precision changed from 51.2/51.2/46.8% to 52.5/53.7/48.6%. One validation target lost clean status because one child retained a contaminated witness in the parent—not evidence of a clean whole-object merge. This is offline evidence for a parent hypothesis, not a change to the production scene graph.
