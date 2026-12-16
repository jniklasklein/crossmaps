# E16 · Paired Kimera-Multi Campus Outdoor replay · 16 Dec 2026

**Frozen before further optimization.** This is a within-cohort comparison of retrieval
and pair registration, not a replication of the full [ROMAN Table II](https://arxiv.org/html/2410.08262v2#S6),
not a comparison with the complete ROMAN system, not a map-merge test, and not a
result on six complete drives. No matcher was retuned. E13–15 and the live mapper
are unchanged. Five routes have been seen in development. Only acl_jackal2 is new.
Do not treat overlapping observations as independent trials or tune on these and
then report them as held out.

## What was paired

* [cohort.json](cohort.json): 4,076 time-matched RGB-D frames, 640×480. E15
  streams acl_jackal (290 s), hathor (260 s), thoth (180 s), plus acl_jackal2
  (230 s) at 4 Hz, with signed wheel motion, IMU and gravity; sparkal1 and
  sparkal2 use 118 E12 ROMAN sample captures each with supplied local VIO.
  Sum of local trajectory lengths ~1.34 km. This is not the full paper's
  [VIO input](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/params/kimera_multi_data/data.yaml).
  We could locate the [demo subset](https://github.com/mit-acl/roman/issues/13),
  not the exact six full input trajectories and corresponding submaps.
  Do not splice ground truth into the local pose inputs. No LiDAR cloud.
* Centre convention: remove nominal calibrated optical extrinsics from local
  camera poses. Keep the first, then >10 m XYZ chord OR >50 s since the last
  retained centre. No dropping poor centres. Tracks overlapping the interval
  from previous centre minus 50 s to next plus 50 s, within 15 m in the plane,
  nearest 40. Local and reference origins levelled to FLU yaw; original XYZ
  retained. This is an offline archive, not a causal streaming experiment.
* [pairs.json](pairs.json): fixed order, later drive into earlier; one estimate
  per pair. Of 132 centres, 4 lacked bracketing WXYZ reference poses within
  250 ms. Exclude 412/6,991 combinations as unknown, not failures or negatives.
  Of 6,579 scorable, 52 within 10 m; 44 also intersect in plan view using
  the two intrinsics and 20 m FoV triangles. This does not guarantee visibility
  or usable depth. Positive pairs by route: acl_jackal × hathor 22, × thoth 5,
  acl_jackal2 × sparkal1 4, × sparkal2 4, sparkal1 × sparkal2 9. The other ten
  combinations still contribute distractors. Reference labels choose the
  given-pair task, not the blind rankings, object inputs or fitted transforms.
* [Evaluator](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/roman/align/evaluate.py)
  conventions: inv(prediction) × reference; translation norm ≤1 m AND rotation
  angle ≤5°. Missing estimates are failures. Mean of three heading-bin rates,
  inclusive boundaries (no ties in this sample). The separate ≤0.10 m AND
  ≤5° sensitivity does not replace this rule. Nominal mount, no E15 alternate
  fits chosen on these errors. The test module has an optional upstream
  equivalence check for FoV, bins and PR, separate from solver tests.

## Results · [per-pair scores](score.json) and [summary](summary.json)

| Given pair | Returned /44 | 0–60° /27 | 60–120° /10 | 120–180° /7 | Correct /44 | Heading mean | Strict /44 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CrossMaps E13 layout with gate | 6 | 1 | 2 | 3 | 6 | 22.2% | 0 |
| CLIPPER | 15 | 5 | 2 | 4 | 11 | 31.9% | 1 |
| CLIPPER gravity | 15 | 5 | 2 | 4 | 11 | 31.9% | 1 |
| CrossMaps single RGB-D | 0 | 0 | 0 | 0 | 0 | 0% | 0 |
| SuperGlue + metric PnP | 19 | 1 | 0 | 0 | 1 | 1.2% | 0 |
| Diagnostic: raw layout before gate | 20 | 10 | 3 | 4 | 17 | 41.4% | 1 |
| Diagnostic: SuperGlue + **true scale** | 43 | 25 | 1 | 0 | 26 | 34.2% | 1 |

[Objects](objects.json): E13 upright multi-view tracks, common planar centres.
CrossMaps uses footprint width and height too; its proposal requires ≥5 matched
tracks, ≥0.4 m minor spread, ≤0.18 m RMS and ≥1.2× the rival score. No anchor
search, ground texture refinement or pose graph. In 23/44 pairs at least one
side lacks five tracks, 16 lack even three. Official MIT CLIPPER with all
correspondences, no semantic or ratio features, z=0, σ=.4, ε=.6, mindist=.2,
one uniform initialization seeded 2026, ≥3 associations, rigid fit rejecting
upside-down poses then retaining yaw. The two solvers share points, not acceptance
criteria. CLIPPER gets every gated success plus five. The gate drops 11 correct
and 3 incorrect fits among the eligible pairs. Among 6,365 pairs ≥30 m apart,
raw layout proposes 877 times, gated layout 0, CLIPPER 714 and gravity 631.
These are nonzero solver outputs, **not false merges**. Removing the gate is
not the conclusion. Opposite views have only seven cases.

[Images](images.json): give each method exactly the same 44 keys, native
target and E15 JPEG-96 + millimetre depth packet (≤8 m) from source.
Single-view verifier uses existing thresholds. SuperPoint (2,048, NMS 3),
SuperGlue outdoor (20 iterations), EPnP RANSAC (1,000, 3 pixels, .999,
≥6 supported source depths). A separate essential matrix diagnostic uses
1-pixel RANSAC, **injecting the true camera baseline length only in scoring**.
It cannot recover metric scale autonomously. 25/26 successes are same-heading.
Do not compare this row as a deployable method.

## Retrieval is not registration

[Blind retrieval](retrieval.json): E9 extraction on those 132 centres, one cold
mapper session per drive. Search the other five recordings, keeping unlabelled
distractors. Queries are the 53 distinct endpoints of the 44 positives. No-hit
queries count. Same descriptor space, deterministic tie break on key. Modelled
directory sizes including four-byte framing: 8,380–28,560 B per drive for
pooled FP16 DINO vs 135,110–439,898 B for objects. No cost or recall claim on
a combined channel.

| First eligible view | @1 | @5 | @10 | Correct layout available @5 | Correct CLIPPER available @5 |
|---|---:|---:|---:|---:|---:|
| Pooled image DINO | 31 | 48 | 49 | 10 | 17 |
| Segments | 11 | 24 | 25 | 7 | 9 |
| Objects | 11 | 24 | 25 | 7 | 9 |
| Graph | 9 | 22 | 24 | 7 | 9 |

All denominators 53. Last two columns test existence, not selection: either
endpoint may retrieve a pair, reusing its single saved registration direction.
Objects gained one @5 query over DINO while losing 25. DINO found a valid
neighbour in 38/43 queries where the gated layout had zero votes on the
restricted PR task. Good retrieval alone does not establish a metric pose.
This tests graph **ranking**, not the separate contextual veto.

Separate ROMAN-style PR: restrict both axes to known centres with a <10 m
peer, no FoV test. Best correspondence count across drives, correct <30 m,
sweep 0…20. AUC gated .200 (positive thresholds only .189), raw .420,
CLIPPER .263, gravity .225. First maximum wins even at zero; gated has 43/53
zero maxima. Do not equate this filtered metric to full-gallery recall.

Budget per unordered drive pair, per alternative: send the entire source
centre archive, reserve 256 B for *every possible* combination including
misses. Peak 282,925 B for object registration and 6,085,847 B for images;
both below E15's 22,528,921 B limit. These are serialized payload estimates,
not network timing or equal consumption. No semantic directory needed for
given-pair evaluation.

**Decision:** keep this comparison fixed. Next test whole-image proposals with
the same poses and one common acceptance rule for both solvers. Evaluate
whether contextual evidence rejects wrong proposals at matched coverage on
unseen data. Do not infer either a full-system win or safe deployment here.

## Audit and reproduction

From repository root, with the [E15 environment](../object-guided-calibration-20261216/README.md)
and ROS Humble Python:

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-kimera-paired-20261216
shasum -a 256 -c "$B/sources.sha256"
python "$P/summarize_paired.py" "$B"
```

This checks the frozen files and recomputes the summary, not inference. For
a new run use a clean work directory W, nonexistent OUT, RAW as in E15 including
acl_jackal2, and all six official NAME.csv files. DEMO is the dense E12
directory (`roman_adapter.py data/ROMAN "$DEMO" --count 118`). ROScache and
model prerequisites as in E9–E15. No robot connection required. Use one
directory per run, never mix different encoder weights. Python 3.11, NumPy
1.26.4, OpenCV 4.11, PyTorch 2.10.0, MPS for mapper, CPU for SuperGlue.
Numerical variation across machines is possible. Compare input and track
hashes, keys, predictions and per-pair errors, not only rounded means.

Build clipperpy from [MIT CLIPPER](https://github.com/mit-acl/clipper/tree/0666d38db21c9e30ea666de6d503efe32a017daa)
at that revision (includes the featureless fix). Set CLIP to the module
directory. Example in checkout on macOS, E pointing at the environment with
Eigen3, pybind11 and libomp:

```sh
/usr/bin/clang++ -std=c++17 -O3 -march=native -DNDEBUG -DCLIPPER_VERSION='"0.2.4"' \
  -I"$E/include/eigen3" -I"$E/include/python3.11" -I"$E/include" -bundle \
  -Wl,-undefined,dynamic_lookup -Wl,-rpath,"$E/lib" -L"$E/lib" -lomp -Xpreprocessor -fopenmp \
  src/{clipper,utils,dsd,sdp,maxclique}.cpp src/invariants/{euclidean_distance,pointnormal_distance,roman}.cpp \
  bindings/python/py_clipper.cpp -o clipperpy.so
```

Set SG to the models directory of [Magic Leap SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork)
under its research license. No third-party sources, weights or raw images
are included. SHA-256 of used files:

```
14b2d1bc363fef84c79653df5660389eeb505250cad8faf7507d604ced0a9fad  superglue.py
a5f7de572b1b1e86e50f3a3704c56779635ddc1a78deeb3b09212baa4042c118  superpoint.py
2f5f5e9bb3febf07b69df633c4c3ff7a17f8af26a023aae2b9303d22339195bd  weights/superglue_outdoor.pth
52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e  weights/superpoint_v1.pth
```

```sh
export PYTHONPATH="$CLIP:$SG:$P:simulation/gazebo:crossmaps_dino_experimental:crossmaps_dino_experimental/tests:$PYTHONPATH"
export OMP_NUM_THREADS=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1 ROS_LOCALHOST_ONLY=1
python -m unittest test_paired_score test_paired_clipper test_paired_metrics
for item in acl_jackal:290 acl_jackal2:230 hathor:260 thoth:180; do
  r=${item%:*}
  python "$P/kimera_extract.py" "$RAW/$r.bag" "$RAW/$r" "${item#*:}"
  python "$P/paired_prepare.py" "$RAW" "$r" "$W/data"
done
for r in sparkal1 sparkal2; do
  python "$P/paired_prepare.py" "$DEMO" "$r" "$W/data"
done
python "$P/paired_cohort.py" "$W/data" "$RAW" "$OUT"
python "$P/paired_objects.py" "$W/data" "$OUT/objects.json"
python "$P/paired_images.py" "$W/data" "$OUT/pairs.json" "$OUT/images.json"
python "$P/paired_score.py" "$W/data" "$RAW" "$OUT" "$OUT/score.json"
python "$P/paired_retrieval.py" "$W/data" "$W/survey"
python "$P/paired_retrieval.py" "$W/data" "$W/survey" --out "$OUT/retrieval.json"
python "$P/summarize_paired.py" "$OUT" --save
```
