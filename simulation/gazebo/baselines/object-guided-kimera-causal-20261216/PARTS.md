# E25 · What a rover could match at release

E25 freezes one local scene at each selected camera exposure. The scene
is a graph of **upright geometric landmarks** with nearby **depth-backed
texture corners**. A node is a multi-view estimate of an isolated upright,
not a semantic class, a unique physical object, or a shared entity ID.

## Evidence available at centre k

* [The detector](../../probes/graph_detect25.py) applies E13's
  [`detect`](../../probes/mv_roman_landmarks.py) independently to **every**
  eligible 6 Hz image, with registered depth between 0.3 and 6 m. Gravity
  rotation is shared by the two motion arms. Zeroing camera translation
  during detection leaves the occupancy grid unchanged. We add each
  exposure's actual translation before clustering.
* [Graph construction](../../probes/graph_parts25.py) starts from detections
  in two release-time windows, **50 s / 15 m** and **150 s / 30 m**.
  Include k; exclude later image indices even on a tied release clock.
  Recluster inside each window. A later sighting cannot qualify an earlier
  singleton or move a frozen node. Unlike E19/E20, neither a future anchor
  nor a future neighbour centre may extend the window.
* Associate to the nearest running horizontal mean within 0.45 m if the
  previous support was 1–4 exposures ago. Require ≥2 distinct captures,
  ≥0.12 m camera baseline and maximum observed height ≥0.9 m. A node's
  horizontal position and width are medians. Its z is the elevation of
  the supporting camera nearest that position in xy, **not** centroid
  height. Express it relative to the centre's gravity-level body frame.
  Keep nodes inside the 3D radius; prefer stronger support within 0.75 m
  horizontally, then keep the closest 40.
* Node `support` gives the exact drive-local exposure indices. `owners`
  records the dominant causal track's first (frame, detection ordinal)
  for provenance. A track can begin before the window, but its earlier
  geometry and support do not enter the node. Separate detections in a
  single image cannot count as different views of one node.
* [Motion extraction](../../probes/graph_motion25.py) supplies SIFT corners
  at the first nominal pose then ≥2.5 m translation or ≥25° view change.
  Keep the same sampled exposures for both arms. Select 3D points in
  the window and radius but ≥0.6 m horizontally from retained uprights.
  Store source frame and descriptor indices. Apply square root after
  L1 normalization per descriptor. [The matcher](../../probes/graph_match25.py)
  searches only the two released near-window banks for texture matches.

**Paired comparison.** `--raw` keeps the corrected arm's centre exposure
indices, not its poses. Camera origins, spatial filtering, cluster membership,
anchors and texture coordinates are regenerated from nominal poses.
Both arms use the same camera calibration, past-only orientation, and
descriptor sampling. This isolates translation correction at common query
times. It is not a second freely scheduled replay.

## Six-drive evidence counts · 16 Dec 2026

| Drive | Exposures | Detections | Centres | Near nodes corrected / nominal | Wide nodes corrected / nominal |
|---|---:|---:|---:|---:|---:|
| acl_jackal | 6,956 | 4,958 | 111 | 670 / 609 | 1,262 / 1,164 |
| acl_jackal2 | 4,331 | 2,475 | 72 | 293 / 278 | 531 / 510 |
| sparkal1 | 6,319 | 2,789 | 113 | 387 / 374 | 741 / 703 |
| sparkal2 | 6,718 | 5,638 | 119 | 549 / 517 | 1,166 / 1,092 |
| hathor | 5,186 | 2,780 | 104 | 473 / 455 | 845 / 809 |
| thoth | 3,325 | 2,107 | 51 | 318 / 313 | 563 / 545 |
| **Total** | **32,835** | **20,747** | **570** | **2,690 / 2,546** | **5,108 / 4,823** |

Corrected / nominal: **368 / 356** of the 570 near snapshots have at
least three nodes; **443 / 431** wide snapshots have at least four.
Near texture points: **639,966 / 608,013**; wide: **1,283,008 / 1,209,808**.
These are appearances across overlapping snapshots, not distinct objects
or correct matches. More nodes may also mean more fragmentation.

## Reproduce and check

From `simulation/gazebo/probes` in the benchmark environment, after
[motion and corners](MOTION.md) and centre indexes are ready:

```sh
python graph_detect25.py "$JOB" --workers 8
python graph_parts25.py "$JOB"
python graph_parts25.py "$JOB" --raw
python graph_parts25.py "$JOB" --check-prefixes
python graph_parts25.py "$JOB" --check-prefixes --raw
python -m unittest test_graph_parts25
```

All **2,280** stored windows (570 centres × 2 windows × 2 arms) were
rebuilt with post-centre poses, clocks, detection rows and corners sliced
away. Node arrays, owners, support, point coordinates, descriptors and
their indices matched exactly. No expired support was found. This audits
snapshot construction, not upstream sensor timing or online throughput.
[Seven unit tests](../../probes/test_graph_parts25.py) cover tied clocks,
suffix changes, insufficient evidence, anchors, duplicates, empty scenes
and agreement with E13 association.
