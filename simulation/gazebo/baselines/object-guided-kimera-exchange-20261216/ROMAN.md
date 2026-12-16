# E26 · What can the ROMAN matcher recover on CrossMaps objects?

**This is an isolated registration control, not a replay of the full
ROMAN system.** We ran the MIT CLIPPER ROMAN invariant and solver. We did
not run ROMAN's FastSAM, object tracker, VIO or pose-graph backend. For
all-pairs results, AUC, CrossMaps contrasts and input limitations, see
[the matcher study](METRICS.md).

## A better individual fit count need not connect more drives

The CLIP arm recovered 14 correct fits the shape-only control missed
and lost four that shape alone got right. They shared 109. The full
appearance vectors cost 14,816,256 extra bytes per complete upload.
**Both arms delivered the same number of correct confirmed factors.**

| Unmetered arm | B per copy | Raw fits (C / W / ?) | Proofs (C / W / ?) | Unique factors (C / W / ?) | Connected components |
|---|---:|---:|---:|---:|---|
| Wide shape only | 217,337 | 113 / 309 / 23 | 39 / 2 / 10 | 34 / 1 / 4 | 6 |
| Wide + CLIP | 15,033,593 | 123 / 321 / 25 | 39 / 4 / 9 | 34 / 1 / 4 | 5 + 1 |
| Near + CLIP | 7,940,263 | 58 / 88 / 8 | 11 / 0 / 0 | 12 / 0 / 0 | 3 + 2 + 1 |

C = correct at ≤1 m and ≤5°, W = outside tolerance, ? = unavailable
reference. Raw fits are all returned poses in query-to-peer scoring
direction, **not** restricted to the known-overlap set. A proof needs
both estimates to score correctly and may share a factor with another
proof. A score outside tolerance need not mean a wrong place: the one
failing factor in each wide arm measured 1.033 m and 1.020 m respectively.
Only shape alone connects all six (4.38 m sparse trajectory RMSE over 566
labelled centres); there is no six-drive trajectory score for either other
arm. Connected does not imply all edges were correct.

An inspection **after scoring** explains the trade-off:

* On the first `hathor → thoth` proof the two shape-only fits had 4
  and 3 assigned objects. CLIP raised these to 5 and 4; both fits still
  scored correctly and shared no source images. But endpoint disagreement
  rose from 9.0 to 20.9 cm, above the 18 cm confirmation threshold.
  The other witness also failed (22.8 cm). The team lost its only
  bridge to `thoth`.
* CLIP gained a different link, `sparkal2 → acl_jackal2`, by reducing
  disagreement from 31.1 to 10.4 cm on the first proof. This pair
  already had an indirect connection.

The next selector could prioritize a disjoint witness for a possible
**bridge** rather than another loop inside the connected component.
These observations do not justify weakening the 18 cm gate. They also
do not establish that CLIP generally hurts; this is one development set
and one method of extracting objects.

[Aggregate record](roman.json) includes the response and matrix digests,
per-link diagnostic, single-thread matcher times and inference audit.
Across six local MPS batches-of-16 processing runs, 9,258 crop embeddings
took about 500 s combined (encoder already loaded). This excludes
detection, tracking and matching. At three selected exposure boundaries
per drive, removing later crops from the GPU batch left earlier embeddings
bit-identical. Cutting the request stream at its midpoint also reproduced
all earlier proofs and released samples.

## Controlled input

* Six Campus Outdoor recordings; the 570 [E25 receipt centres](../object-guided-kimera-causal-20261216/README.md)
  and their original nominal upright tracks. Wide uses the trailing 30 m /
  150 s snapshots; near uses 15 m / 50 s. Both cap at 40 vertices, include
  empty snapshots and use exactly the E25 centre coordinates. A vertex is
  an isolated vertical structure, **not** a category or a persistent object
  label. Every frame supporting a vertex must have been released by that centre.
* Recovered the 9,258 distinct supporting detection crops and measured
  surfaces from the 6 Hz registered RGB-D archive. Reconstructed occupancy
  components must reproduce the detection point count and radial centre;
  their window membership must reproduce each E25 vertex and support list.
  Reuse of decoded crops saves work; it does not permit future evidence
  in an earlier map. Shape uses point-cloud PCA linearity, planarity and
  scattering plus oriented volume. Appearance uses OpenAI CLIP ViT-L/14
  on the detection bounding box, aggregated in image order by ROMAN's
  running unit-normalized mean. The **shape-only ablation** retains the
  same wide vertices, shape and solver settings but omits the CLIP vector.
* Float32 round-trip of XYZ, four shape values and (unless ablated)
  768 CLIP coordinates. Each packet also includes a UTF-8 centre key,
  key length, vertex count, and each vertex's supporting image count and
  indices (uint16 fields). Sizes below describe **one complete upload
  to one recipient**. The exchange study separately charges discovery,
  requests, responses, thumbnails, overhead and cache reuse.
* Solver: [ROMAN 767c4016](https://github.com/mit-acl/roman/tree/767c4016043221714af55d1b1cd940d6ae3082fd),
  [CLIPPER 77d5e683](https://github.com/mit-acl/clipper/tree/77d5e6835cd76f4053953bdb95b1cc469ad94d42)
  and the existing [E17 bridge](../../probes/full_roman.py), one seeded
  initialization (2026) per pair. Gravity-guided distance consistency
  (0.4 m sigma, 0.6 m tolerance, 0.2 m minimum separation), geometric
  mean fusion, cosine ramp 0.85–0.95 (paper setting, not the tagged
  release's 1.0 saturation), minimum three assignments, reject inverted
  fits, retain yaw and XYZ. No conditioning on labelled overlap.
* The 133,524 canonical cross-drive solves per window are an offline
  matcher diagnostic. Streaming **re-solves in query direction** on
  E25's 5,644 chronological DINO requests. Two distinct-view estimates
  with four different centres, disjoint supporting images on each side,
  ≤18 cm endpoint discrepancy and ≤7° disagreement are required before
  adding factors to the same causal corrected backend. This is CrossMaps'
  decision policy, not ROMAN's own loop-closure policy.

## Reproduce

Use the E25 receipt replay as JOB, a fresh ROMAN_OUT directory and the
six reference CSV files under LABELS. Follow the [E17 dependency notes](../object-guided-kimera-full-20261216/README.md).
Put the **tagged ROMAN submodule's** clipperpy build before any other
build on PYTHONPATH, plus OpenAI CLIP a1d0717. WEIGHTS must contain the
verified ViT-L/14 `open_clip_model.safetensors` checked by
`full_roman_mapping.py`; no automatic downloads. Set BLAS, OpenMP and
Accelerate thread counts to one. The local run used PyTorch MPS in
batches of 16; the image encoder also supports `--device cpu`.

```sh
p=simulation/gazebo/probes
python3 -m unittest graph_roman26_tests test_full_roman test_graph_parts25 test_graph_stream25
python3 "$p/graph_roman26_parts.py" "$JOB" "$ROMAN_OUT"
python3 "$p/graph_roman26_parts.py" "$JOB" "$ROMAN_OUT" --weights "$WEIGHTS"
python3 "$p/graph_roman26_parts.py" "$JOB" "$ROMAN_OUT" --weights "$WEIGHTS" --audit
python3 "$p/graph_roman26.py" "$JOB" "$ROMAN_OUT" --shape-only --workers 4
python3 "$p/graph_roman26.py" "$JOB" "$ROMAN_OUT" --workers 8
python3 "$p/graph_roman26.py" "$JOB" "$ROMAN_OUT" --time-only
python3 "$p/graph_roman26_eval.py" "$JOB" "$ROMAN_OUT"
python3 "$p/graph_roman26_eval.py" "$JOB" "$ROMAN_OUT" --labels "$LABELS"
```

Only the `--labels` command reads labels. Rebuild the aggregate with
`python3 "$p/graph_roman26_eval.py" "$JOB" "$ROMAN_OUT" --report "$ROMAN_OUT/roman.json"`.
Exact timings, floating-point ties
and binary hashes can vary across hardware. Keep all crops, descriptors,
poses and per-request predictions in the private job directory.
