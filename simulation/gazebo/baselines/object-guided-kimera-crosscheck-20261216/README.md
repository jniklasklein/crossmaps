# E20 · Can one part of a scene predict the rest?

## H19 · Development plan recorded before E20 reference scoring

Six complete E17 Kimera-Multi Outdoor drives. Keep all 600 centres and
147,834 cross-drive pairs. Reuse E18 and E19 sensor decisions. Do not
transfer a pose to a neighbouring centre or use a label to generate a
hypothesis. Same 522 known pairs, 1 m / 5°, equally weighted heading bands,
10 cm / 5° secondary. Replay 6,000 requests per ranking, including first
and later wrong agreements. Cost, front ends and submap contexts are
not matched to a published system. These are offline development data.

- Forward: accept a previously unused E19 flat-quality graph fit only
  if it predicts held-out surface occupancy better than competing
  placements OR a separately estimated off-node texture pose agrees
  within 18 cm and 3°. Primary = union appended on E19 margin abstention.
  Test each source alone, intersection, relaxed texture (65 cm), dropping
  surface rivals, dropping free-space penalties, and unscreened quality.
  Score additional wrong fits across the archive, not just eligible pairs.
- Reverse: allow 3D texture to nominate its own pose even where five
  upright tracks are unavailable. Drive-wide reciprocal RootSIFT, then
  local pose consensus on spaced patches. Test the proposal alone and
  checked against held-out upright geometry. These are diagnostics:
  texture support cannot be counted a second time as a new confirmation.
- Corroboration: separately compare two directly solved flat-quality
  poses on four distinct centres with disjoint track IDs on each drive.
  Check 18 cm agreement at all four observation positions in both
  directions and 7° in rotation, plus the old view-change gate. Prioritise
  these pairs for the second slot, leaving the first intact. Compare
  fixed and score-driven schedules, original map origins, track reuse,
  two fresh tracks and stricter fits. This is a separate graph-only
  test, not permission to promote every geometry or texture estimate.
  Report distinct unordered drive pairs vs previous controls.
- No live changes. Shared odometry, sensors, overlapping windows and
  repeated queries mean these are not independent statistical trials.
  Successful recovery without new false confirmations on these schedules
  is a development result, not a safety guarantee or held-out claim.

## Exploratory follow-up

After seeing that the forward union admitted wrong agreements, reverse the
burden of proof. Use a drive-wide texture search, not a local object query.
Compare raw texture vs one upright edge spanning ≥4 m (long: ≥8 m),
≥8 texture patches alone, or either (adaptive). Try E17's 15 m texture
window and the broader 30 m window. Blind votes require four centres,
a changed view and the 18 cm / 7° symmetric local cycle. Test capture
reuse, two fresh exposures per side, no shared exposure per side and
an extra local range restriction: the estimated horizontal separation
of each pair is at most 10 m. This last control was motivated by the
earlier 12–15 m misses. Never use ground truth to enforce the gate.

After those results: can we report a broad 30 m proposal while requiring
15 m windows for confirmation? Prefer a local texture estimate, else the
broader one, else the E19 rigid-margin graph fit (without E18 fallback).
For blind confirmation, keep the frozen E19 proof and test a second,
standalone 15 m texture proof at the same fixed request order. No mixing
of votes between channels. Also compare dropping the upright edge check.
This is a development iteration; neither radius, gate nor channel mix
was selected on independent validation data.

## Measurements · 16 December 2026

**Reject the original rule.** Appending the surface-or-texture check to
E19 recovered 235 correct poses (3 wrong, 284 absent) but led to 1 wrong
first confirmation under global DINO and 3 under dual. Using two
disjoint graph fits did not suffice either: one first error was 1.056 m.
See [forward](forward.json) and [graph-only cycles](cycles.json).

**Reverse the order.** Search across entire drives for mutual RootSIFT
matches (dot product ≥0.90) before looking at candidate windows. For 15 m
use E17's neighbouring-centre time interval extended by 50 s either side,
for 30 m use ±150 s. Exclude patches within 60 cm horizontally of upright
vertices. Limit height mismatch to 75 cm and count one vote per 75 cm
neighbourhood in both maps. Test upright transforms from horizontal edges
of at least 4 m differing in length by at most 60 cm. Require ≥4 inliers
within 30 cm, ≥2 captures and ≥4 m span per side, a lead of ≥2 over
incompatible poses and ≤15 m horizontal separation. No pose transfer
between centres. Upright tracks only test this pose: mutually nearest
within 35 cm, width difference <22 cm and height difference <45 cm.

### Supplied registration · [reverse.json](reverse.json)

Read rows as counts, not independent samples. Balanced = unweighted
mean of heading success rates (435 similar, 52 crossing, 35 opposite).
Misses count against success. Strict tightens translation to 10 cm.
Last column counts >5 m errors on **all labelled proposals**, including
distant negatives. These are not accepted links.

| Rule | Right / wrong / absent | By heading | Balanced | Strict | >5 m |
|---|---:|---:|---:|---:|---:|
| `near_raw` | 300 / 7 / 215 | 289 / 10 / 1 | 29.51% | 16 | 15 |
| `near_edge` | 204 / 2 / 316 | 201 / 3 / 0 | 17.33% | 11 | 0 |
| `near_long` | 163 / 1 / 358 | 162 / 1 / 0 | 13.05% | 7 | 0 |
| `near_strong` | 222 / 3 / 297 | 216 / 6 / 0 | 20.40% | 15 | 0 |
| `near_adaptive` | 272 / 5 / 245 | 264 / 8 / 0 | 25.36% | 15 | 0 |
| `street_raw` | 402 / 14 / 106 | 369 / 27 / 6 | 51.30% | 17 | 24 |
| `street_edge` | 352 / 5 / 165 | 338 / 13 / 1 | 35.19% | 16 | 0 |
| `street_long` | 327 / 3 / 192 | 316 / 10 / 1 | 31.58% | 14 | 0 |
| `street_strong` | 373 / 4 / 145 | 348 / 22 / 3 | 43.63% | 16 | 0 |
| `street_adaptive` | 395 / 6 / 121 | 366 / 25 / 4 | 47.88% | 17 | 0 |
| `e18` | 122 / 0 / 400 | 119 / 0 / 3 | 11.98% | 5 | 93 |
| `margin` | 137 / 0 / 385 | 130 / 0 / 7 | 16.63% | 5 | 93 |
| `graph_only` | 18 / 0 / 504 | 14 / 0 / 4 | 4.88% | 0 | 1 |
| `nested_strong` | 371 / 6 / 145 | 346 / 22 / 3 | 43.47% | 18 | 0 |
| `nested_graph_strong` | 375 / 6 / 141 | 346 / 22 / 7 | 47.28% | 18 | 1 |
| `nested_adaptive` | 393 / 8 / 121 | 364 / 25 / 4 | 47.73% | 19 | 0 |
| `nested_graph_adaptive` | 397 / 8 / 117 | 364 / 25 / 8 | 51.54% | 19 | 1 |
| `nested_raw` | 401 / 17 / 104 | 368 / 27 / 6 | 51.22% | 19 | 37 |
| `nested_graph_raw` | 405 / 17 / 100 | 368 / 27 / 10 | 55.03% | 19 | 38 |

Near = 15 m; street = 30 m; nested = near first, then street on
abstentions; nested_graph adds the rigid layout alone on remaining
misses. E19 control = margin, including E18. Adaptive = ≥8 patches or
an upright edge spanning ≥4 m. Edge and long require 4 and 8 m
respectively; strong requires ≥8 patches. Raw skips the extra test.

The exploratory nested_graph_adaptive result is **397/522** at 1 m / 5°.
397/405 returned poses pass (98.0% conditional on known overlaps), not
98% blind map precision. The layout added four opposite poses but also
one 7.12 m archive miss. Seven archive estimates have unknown error.
Ungated texture plus layout scores higher but makes 38 errors over 5 m.

Translation RMSE on the same 132 returns rose from 40.6 to 41.9 cm,
rotation fell from 0.78° to 0.75°. Translation improved on 58; five
earlier successes are now absent. Across all 405 returns including
errors, translation median / p95 / RMSE are 40.7 / 83.3 / 49.5 cm and
rotation RMSE is 1.10°. This is a coverage gain, not a clearer pose.

### Blind search · separate from the supplied-pair test

Keep E19 with its reuse guard. In parallel use only 15 m texture poses
in the new channel, subject to the disjoint-exposure, view-change,
cycle and 10 m gates above. Use the first complete result. Without
the range gate there were 12 / 13 wrong potential agreements.

| Fixed requests | Earlier right / wrong / absent | Combined | Distinct pairs |
|---|---:|---:|---:|
| Global DINO | 17 / 0 / 13 | 21 / 0 / 9 | 10 → 11 |
| Dual | 16 / 0 / 14 | 20 / 0 / 10 | 10 → 11 |

Both added acl_jackal2 ↔ sparkal1, losing no pair. No wrong first or
later agreements in these two replays (290 / 171 correlated agreements).
Raw local texture plus E19 tied both counts: do not attribute the extra
link to the new landmark check. A fixed request count does not equal
fixed bandwidth or compute. Later observations and full-drive descriptor
competition are available. Next: freeze these rules and test past-only
evidence at matched cost on new drives and repeated places.

[Scale diagnostic](scales.json): 252 within-drive pairs gave motion
multipliers of 0.962–0.992 against depth. Early-to-late improved five
of six drives, late-to-early only two. No correction applied.

## Reproduce

Use the [E19 environment and caches](../object-guided-kimera-heading-20261216/README.md)
including the E17 working-tree scene modules and E18 PYTHONPATH. Set
JOB, FLAGS, LABELS and E19 as there; E20 is a new empty external
directory. Use single-thread BLAS, OpenMP and OpenCV (corner search
runs four workers). Run from the repository root. Only scoring needs
the external references. Do not copy sensor or reference data here.

```sh
p=simulation/gazebo/probes
b=simulation/gazebo/baselines
out="$b/object-guided-kimera-crosscheck-20261216"
E18_ANCHORS="$FLAGS/anchors.npz"
python3 "$p/graph_surface20.py" "$JOB" "$E19" "$E19/depth.npz" "$E20/surface.npz"
python3 "$p/graph_texture20.py" "$JOB" "$E19" "$E20/texture.npz" --cache "$E18_ANCHORS"
python3 "$p/graph_corners20.py" "$JOB" "$E18_ANCHORS" "$E20/corners.npz"
python3 "$p/graph_reverse20.py" "$JOB" "$E18_ANCHORS" "$E20/corners.npz" "$E20/street.npz"
python3 "$p/graph_reverse20.py" "$JOB" "$E18_ANCHORS" "$E20/corners.npz" "$E20/near.npz" --radius 15
python3 "$p/graph_scale20.py" "$JOB" "$E20/scales.json" --cache "$E18_ANCHORS"
cmp "$E20/scales.json" "$out/scales.json"
set -- "$JOB" "$FLAGS" "$E19" "$E19/structure.npz" "$E19/neighbours.npz" "$E19/depth.npz" "$LABELS" "$b/object-guided-kimera-rescue-20261216/summary.json" "$b/object-guided-kimera-heading-20261216/summary.json"
python3 "$p/graph_score20.py" "$@" "$E20/surface.npz" "$E20/texture.npz" --check "$out/forward.json"
python3 "$p/graph_cycle20.py" "$@" --check "$out/cycles.json"
python3 "$p/graph_blind20.py" "$@" "$E20" --check "$out/reverse.json"
python3 -m unittest test_graph_crosscheck20 test_graph_texture20 test_graph_surface20 test_graph_scale20 test_graph_cycle20
```

All three aggregate checks matched. Different numerical libraries can
affect file hashes. Use `--out` with a separate path for a new run.
