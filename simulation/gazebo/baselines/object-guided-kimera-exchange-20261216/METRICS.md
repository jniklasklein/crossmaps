# E26 · Controlled matcher comparison on the E25 snapshot bank

Kimera-Multi Campus Outdoor, six drives. This is a **development-set
registration and retrieval study**, not a comparison of complete SLAM
systems, deployment performance or trajectory accuracy.

## Controlled comparison

The texture-first cascade recovers more poses than ROMAN registration
on this shared bank, but costs more per pair. **On objects alone, the
result reverses.** The wide ROMAN matcher recovers all 12 successes of
our wide layout solver and another 152. On near vertices it gets 80
correct poses vs 28, with 25 in common. None of the tested matchers
recovers a single one of the 29 opposite-heading pairs.

| Matcher | 0–60° / 368 | 60–120° / 52 | 120–180° / 29 | Correct / 449 | Wrong | Heading mean | AUC | AUC ≥1 | Top poses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| strong | 137 | 3 | 0 | 140 | 2 | 14.33% | 0.4063 | 0.3930 | 143/147 |
| texture | 167 | 3 | 0 | 170 | 3 | 17.05% | 0.4737 | 0.4599 | 166/172 |
| local | 27 | 1 | 0 | 28 | 0 | 3.09% | 0.1166 | 0.0928 | 36/47 |
| graph | 12 | 0 | 0 | 12 | 0 | 1.09% | 0.0870 | 0.0588 | 21/22 |
| roman_near | 79 | 1 | 0 | 80 | 30 | 7.80% | 0.1731 | 0.1609 | 57/200 |
| roman_wide | 159 | 5 | 0 | 164 | 32 | 17.61% | 0.3171 | 0.3140 | 99/296 |
| layout | 38 | 1 | 0 | 39 | 0 | 4.08% | 0.1623 | 0.1360 | 51/63 |
| cascade | 180 | 4 | 0 | 184 | 3 | 18.87% | 0.4943 | 0.4805 | 173/186 |

The first three columns count successes. Wrong counts only returned
transforms outside tolerance; remaining eligible pairs are abstentions.
Heading mean averages the three success rates. “AUC ≥1” omits threshold
zero. “Top poses” counts correct transforms among top choices with
positive support in the **separate place test**. The scorer matched all
21 thresholds and both AUC calculations against the upstream evaluator.
All 3,016 common-direction shortlist rows reproduced the frozen fits for
CrossMaps and both ROMAN windows. [Aggregate counts and sweeps](metrics.json).

| Prebuilt matcher, milliseconds per pair | Mean | Median | p95 |
| --- | ---: | ---: | ---: |
| E25 texture, including upright test | 5.910 | 5.134 | 12.972 |
| Near layout | 0.705 | 0.001 | 1.666 |
| Wide layout | 0.350 | 0.326 | 0.594 |
| All three CrossMaps channels | 6.964 | 5.604 | 16.285 |
| ROMAN near | 0.296 | 0.001 | 1.108 |
| ROMAN wide | 2.544 | 0.284 | 12.736 |

Cheap early exits on sparse pairs count. Only three of the 1,000 sampled
pairs produced a CrossMaps texture pose; none produced a layout pose.
These averages over all cross-drive pairs are not a latency estimate for
only the short-listed or successful queries.

## What changed when we gave the matcher every pair?

On the 449 eligible pairs, relaxing the requirement of eight texture
inliers **only with corroborating upright landmarks** added 30 correct
poses and one wrong pose. The two layout fallbacks together found 14 more
correct poses without another error *within the eligible set*. These are
changes in **raw proposals**, not confirmed links or wins for learned
semantics. The 184 correct poses match E25’s oracle union numerically,
but here a fixed priority actually selects a single pose without labels.

The full matrix also exposes the risk of treating a proposal as a link.
Across all distances, the cascade returned 271 poses: 215 within tolerance,
36 wrong and 20 without reference coverage. Among 374 place queries, 188
have no positive support. Of the 186 supported top results, 180 are within
30 m but only 173 pass the pose test. With all labelled distractors
restored those numbers are 187, 179 and 172. A good place hit is not a
safe transform.

## Should we just combine the two?

Of the 449 eligible pairs, both the cascade and ROMAN wide succeed on
116, the cascade alone on 68, ROMAN alone on 48, and neither on 217.
Of the 48 ROMAN-only successes, 23 are reachable in the original k=2
shortlist. We tested the following **post-hoc diagnostic** after seeing
that split: take ROMAN wide only when the cascade abstains.

The fallback returned 232 correct poses (224 same, 8 cross, 0 opposite),
20 wrong and 197 abstentions. Heading mean rose to 25.42%, place AUC to
0.5372. At k=2 it made 150 correct and 8 wrong raw proposals among the
251 reachable eligible pairs, vs 127 correct and zero wrong. The larger
gallery shows the price of unconditional fallback: 301 correct, 9,033
wrong and 571 unknown raw proposals across **all** distances. There was
only one more correct top pose (174 of 311 positive choices vs 173 of
186). These errors are **not false confirmations**. The diagnostic argues
for selectively verifying complementary proposals, not turning all of them
into constraints.

## What a wider shortlist could buy

Replay the original FP16 DINO index at packet receipt, independently for
each peer. Equal-time centres are released as one batch. Count each
directed request but each physical pair once. Then ask how many correct
**canonical** cascade poses are reachable. This is a coverage diagnostic,
not an online rerun of the verifier. E25’s 132 correct candidate pairs
on the shortlist include RGB-D and evaluate in directed request order.

| Per peer | Requests | Eligible pairs | Correct cascade | Same / cross / opposite |
| --- | ---: | ---: | ---: | ---: |
| 1 | 2,850 | 157 | 81 | 81 / 0 / 0 |
| 2 | 5,644 | 251 | 127 | 127 / 0 / 0 |
| 4 | 11,136 | 333 | 153 | 151 / 2 / 0 |
| 8 | 21,802 | 387 | 174 | 171 / 3 / 0 |
| 16 | 41,743 | 412 | 178 | 175 / 3 / 0 |
| All | 133,539 | 449 | 184 | 180 / 4 / 0 |

At k=2, 57 otherwise correct pair estimates are out of reach. At k=8
only 10 are. Going from k=8 to k=16 costs 19,941 extra requests for four
more correct proposals. Even exhaustive search yields zero successful
opposite-view poses. Selective requests and better cross-view observations
therefore address **different** limits.

## What was held constant

* Same 570 E25 release times, nominal local poses and local parts. Each
  snapshot contains only trailing observations. Every cross-drive pair
  is scored once in canonical order, with the second centre expressed
  in the first centre's gravity-level frame. All 133,524 pairs go through
  the matchers, including pairs without reference poses. These matrices
  are for **offline evaluation only**: no future gallery member, label
  or evaluator-selected pair can create a streaming request.
* Same input vertices for near vs near (15 m / 50 s) and wide vs wide
  (30 m / 150 s). CrossMaps uses layout and dimensions; the MIT ROMAN
  registration control gets its own measured shape and CLIP attributes
  on the shared upright tracks. See [the ROMAN control](ROMAN.md).
  The texture arm gets additional off-vertex RootSIFT correspondences.
  Comparing it with an object-only solver does **not** isolate solver
  quality. Neither method receives the other method's results.
* One estimate per pair. Primary CrossMaps cascade: use E25 texture if
  returned, else near layout, else wide layout. This priority is an
  evaluation rule fixed before inspecting the new scores, **not** a new
  confirmation policy. E25's three fitters are unchanged. In the
  strong-texture ablation require ≥8 inliers: this removes only the
  sparse texture rescue by ≥4 m of matching upright span. It does not
  remove the initial exclusion of texture near upright vertices.
  Layout-only uses near before wide. No oracle selection by pose error.
  RGB-D verification of requested camera frames stays in the separate
  streaming experiment; no exhaustive RGB-D run was attempted.
* **Pose:** of 128,445 labelled pairs, 449 are within 10 m with
  intersecting top-down camera triangles (20 m forward). At most 1 m
  translation and 5° rotation error; abstentions count as unsuccessful.
  The mean gives equal weight to all three heading bins. The pooled
  result is very different: 368/449 eligible pairs face similar directions.
* **Place:** use [the released ROMAN sweep](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/roman/align/evaluate.py).
  Filter queries and gallery to centres with a labelled peer **<10 m**;
  choose the first maximum across other drives and require **<30 m** for
  a place hit. Sweep support 0–20 inclusive. Count only the selected
  pose's support, zero if absent. Object assignments and texture inliers
  are not interchangeable confidence measures. Threshold 0 forces guesses
  even on an all-zero row. A positive place hit need not be a correct
  transform. This entire sweep is retrospective.
* **Runtime:** 1,000 identical random canonical pairs without replacement
  (NumPy seed 26, first 50 also used for warmup), one CPU thread,
  descriptors and submaps resident. CrossMaps times all three channels
  including Python calls and wide-layout library dispatch, not early exit.
  The timer excludes feature extraction, network, pose graph and I/O.
  No claim of reproducible speedup across hardware, background load,
  different object density or a native ROMAN front-end.

## Why layout alone struggles

For a necessary input-size check, count pairs with enough upright
landmarks on **both** sides. Only 149/449 near pairs and 278/449 wide
pairs have ≥5 nodes per side, the minimum required by these layout
solvers. That is before checking whether the same things were observed.

As a second, scoring-only diagnostic, use the reference transform to
align the two maps. Count mutual nearest upright matches within 35 cm in
the horizontal plane, with width difference <22 cm and height difference
<45 cm. This is the E25 texture corroboration rule; it is **not** a
bound on another solver's recall or a source of matches.

| Trailing window | ≥3 nodes per side | ≥3 mutual at reference | ≥5 mutual | Mutual span ≥4 m |
| --- | ---: | ---: | ---: | ---: |
| Near · all 449 | 230 | 49 | 19 | 70 |
| Wide · all 449 | 367 | 87 | 42 | 109 |
| Near · 29 opposite | 14 | 0 | 0 | 0 |
| Wide · 29 opposite | 22 | 0 | 0 | 0 |

For opposite headings it is often possible to find enough landmarks in
each view separately. The problem is finding *repeatable* landmarks
across those views. The diagnostic cannot separate limited visibility,
unstable track boundaries, local motion error, or restrictive dimension
tests. More objects per snapshot does not by itself solve the problem.

## Reproduce

Use the [E25 receipt replay](../object-guided-kimera-causal-20261216/README.md)
as JOB, with its native edges library, six official CSVs as LABELS, and a
fresh METRICS directory. Follow [ROMAN.md](ROMAN.md) for ROMAN_OUT.
Put the pinned upstream evaluator (commit a05975e) on PYTHONPATH with
the E25 environment. Keep BLAS, OpenMP, Accelerate and OpenCV at one
thread. Multiple worker threads apply only to bulk matrix generation.

```sh
p=simulation/gazebo/probes
python3 "$p/graph_metrics26_test.py"
python3 "$p/graph_metrics26_bank.py" "$JOB" "$METRICS" --workers 5
python3 "$p/graph_metrics26_timing.py" "$JOB" "$METRICS/timing.json"
python3 "$p/graph_metrics26.py" "$JOB" "$LABELS" "$METRICS" "$METRICS/metrics.json" --check-upstream --roman "$ROMAN_OUT" --details "$METRICS/pairs.csv"
```

Omit `--roman "$ROMAN_OUT"` for a CrossMaps-only run. The scorer
rejects reordered or malformed matrices, verifies the same three E25
supplied-pair totals, checks all k=2 requests in their original order,
and optionally checks every PR sweep point and both AUC calculations
against the pinned upstream code. `--details` writes private pair-level
status rows for auditing; no images or trajectories go into this report.
