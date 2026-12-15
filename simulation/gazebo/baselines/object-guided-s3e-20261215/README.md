# E9 · Stereo transfer to S3E Playground 2 (15 December 2026)

**Result: no verified cross-robot pose.** The 8 m reference and the
uncapped replay each produced 0/667 on the primary survey and 0/987 on
the separate all-view check. The scene and active policies got no seed
to test. This is **not** a negative finding about their discrimination, nor
a measured zero false-positive rate. No policy issued a request or a link.
No modification to either the live system or the earlier experimental rules.

[Plan](../../../../docs/object-guided-alignment/README.md) ·
[Summary](summary.json) · [Paired changes](compare.json) ·
[Sensor checks](score.json) · [Distances](distances.json)

|Verifier range|Median eligible pixels|Local /246 (gained/lost vs 8 m)|<1 s /166|Training / present / in range / stable¹|Failed at depth correspondence|Cross /987|
|---|---:|---:|---:|---:|---:|---:|
|8 m|27.90%|39 (+0/−0)|32|11603 / 10275 / 107 / 73|983|0|
|12 m|30.96%|40 (+1/−0)|33|11591 / 10263 / 148 / 73|984|0|
|16 m|32.20%|40 (+1/−0)|33|11588 / 10261 / 189 / 73|983|0|
|24 m|33.53%|39 (+1/−1)|32|11506 / 10187 / 402 / 82|981|0|
|No cap|58.06%|39 (+9/−9)|30|10700 / 9435 / 9435 / 294|931|0|

¹ Same 96 randomly sampled cross-agent pairs, seed 20261215. Counts of
training feature correspondences in the winning matcher family, excluding
held-out pixels. Presence requires ≥5 valid pixels at **both** ends.
The matcher and training split can change when more points qualify.
Each run independently rebuilds those stages. Median pixel coverage is
computed on the 251 sampled images. At full depth, 931 checks failed to
find enough depth correspondences, 52 failed robust fitting, one failed
reprojection and three failed overlap. The 8/12/16/24 m runs were repeated
with the uncapped arm added: all result fields other than source hashes
matched. These are paired diagnostics on repeated images, not independent
draws for a confidence interval.

### Why far depth is not necessarily good depth

Keep the original 8 m matcher and training pixels fixed for a second,
**uncapped** measurement of depth only. In [distances.json](distances.json),
1,328 of 11,603 lacked enough depth at either end. Of the 10,275 others,
9,842 had a median patch estimate ≥24 m on at least one side; the median
of the larger estimate was 80.5 m. Here the median is computed **before**
range filtering. These estimates include likely stereo errors and unrelated
pixel matches; they are not surveyed landmark distances.

At this working resolution, focal length times baseline (fB) is 216–227
px·m and stereo returns disparity in 1/16-pixel steps. At depth Z the
change to the next closer sample is Z²/(16 fB + Z). At 24 m that is
15.8–16.5 cm, already larger than the native patch tolerance. A uniformly
wrong patch can still pass. This explains a real incompatibility, not all
of the failures: the retrieved views may also see different places.

The separate [8 m](resolution-08.json) and [uncapped](resolution-full.json)
resolution probes compute depth at native 1,224 × 1,024 with 256 disparities,
then sample the original rays. Exact RGB agreement checked. The verifier
uses the same 987 peer and 246 local pairs. Neither arm recovered a peer
fit; local fits fell from 39 to 35 (8 m) and 39 to 14 (uncapped). The
same 5 px block and 1 px reciprocal allowance are angularly smaller at
native resolution. This tests that setting, not resolution in isolation.

**Decision:** keep full depth in the data. Use the uncapped arm as a
diagnostic, not a reason to promote noisier measurements. Next, label
co-visible and disjoint views independently, compare rotation from distant
bearings against metric translation from near or multi-view observations,
and model disparity uncertainty. Retain both baselines and require
independent support before accepting a link. Do not tune the scene test
until viable proposals reach it.

## Measurement contract

- [S3E Playground 2, v1](https://huggingface.co/datasets/PengYu-Team/S3E/tree/main/S3Ev1/S3E_Playground_2)
  ([project](https://pengyu-team.github.io/S3E/), [paper](https://arxiv.org/abs/2210.13723),
  [calibration](https://huggingface.co/datasets/PengYu-Team/S3E/tree/main/S3Ev1/Calibration)).
  One outdoor sports field, three agents, roughly 220 s apiece. The ROS 2 bag
  is 6,732,963,840 bytes. Only the two colour JPEGs and IMU for each agent are
  decoded. No LiDAR, UWB, odometry topic, GPS or reference trajectory for
  estimation, selection or verification. References enter **only** the separate
  scorer. The release includes other sensors; their payloads stay unread.
- The adapter checks ROS header time against SQLite time and pairs one-to-one
  within 5 ms, with no interpolation of images. Alpha had 37 unusable pairs.
  Each agent uses its own raw intrinsics and distortion, RIGHT.R and RIGHT.P's
  last column in **mm**. We rectify 1,224 × 1,024 to 612 × 512; SGBM uses 128
  disparities and a 5 px block. Require positive disparity and a reverse check
  within one pixel; no hole filling. Store **all** valid optical Z in metres,
  zero for unknown. The native upper bound is CrossMaps policy, not a sensor
  specification. It goes back to the two OAK rover inputs in `7360ea2`.
- One-pass stereo odometry: gyroscope rotation guides tiled point tracking
  and checks rotation, PnP estimates motion. This is **not** full inertial
  fusion: no accelerometer integration or bias estimation. Odometry uses its
  own 40 m tracking mask in every arm. Loss starts a new epoch rather than
  fabricating a relative pose. For this level course only, estimate camera
  height from the first view's lower third and hold Z there for mapping.
  Unconstrained Z spans 4.81 / 9.33 / 2.93 m respectively, so this is not a
  result on slopes. Initial 350-frame sensor checks helped develop this setup;
  this sequence is not an untouched test set.
- Every 80 paired images, keep offsets 0, 6, 12 (about 0.6 s apart within a
  burst). All 251 samples have mapped surfaces: 3,719 masks, 2,058 surface
  observations, **not** independent objects. Cold EfficientSAM, DINOv2-S/14,
  MobileCLIP2-S2; separate sessions by tracking epoch. Feed serialized E5
  features in capture order, breaking ties by rover. Use the same 320 m
  semantic grid profile. No ground-truth alignment or injected noise.
- For E8's transitive 4 m neighborhoods, retain the epoch with the most
  scheduled captures per agent (earlier on ties); reject a new pose if it
  would make the neighborhood relation nontransitive. Alpha 42/83 (40 other
  epoch, one ambiguous); Bob 84/84; Carol 45/84 (39 other epoch). This
  offline selection is pose-only, not an online throughput benchmark.
  On these **171** images, DINO top two per earlier peer yielded 667 checks;
  the limited-cache schedule used 303 of them. Run E8's 12 policies under
  each schedule. A request requires a seed fit. No scoring by RTK proximity.
- Separately, retain **all 251** samples including reset epochs for 987
  cross-agent checks without confirmation, plus 246 consecutive same-agent
  checks inside epochs. These populations overlap the main survey; **do not
  add them**. The all-view check tests whether thinning explains the outcome.
  The local checks test basic registration, not cross-agent recall. Frozen
  [E8](../object-guided-active-20261215/README.md) hashes and the order,
  retrieval and cohort checks guard against changing the decision policy.
  Range arms change only the far bound for verification (dense projections
  and 3 × 3 patches). No change to motion, DINO, features, witnesses, map
  fusion, context or live configuration. The per-point test still requires
  ≥5 depths over 0.15 m and below the bound with spread **<0.15 m**.
  Null in `max_verification_depth_m` means no upper cut, not missing data.

## What the RTK data can tell us

[Separate score](score.json). The supplied references have positions but
only identity quaternions. The unknown camera-to-antenna offset matters in
turns. Treat this as a horizontal position check, not camera-pose truth.

|Agent|paired / left|median valid ≤8 m¹|median vertical residual²|gyro intervals|resets|median absolute chord error|XY RMSE by track (samples)|
|---|---:|---:|---:|---:|---:|---:|---|
|Alpha|2,169 / 2,206|29.60%|0.98 px|2,167|1 gap|5.05 cm (41)|0.332 m (111), 0.207 m (104)|
|Bob|2,202 / 2,202|28.43%|0.16 px|2,201|0|20.30 cm (42)|3.102 m (218)|
|Carol|2,187 / 2,187|22.78%|0.39 px|2,186|3 low support|31.04 cm (41)|0.691 m (118), 0.546 m (101)|

¹ Median of all paired images for each robot, not the 251-image survey.
² Mutual SIFT matches on every 100th rectified image pair. Vertical
misalignment is neither horizontal disparity error nor metric depth error.
[One-offset pilot](vertical.json) estimated from frame zero and checked
at 10-frame intervals in a 350-frame prefix improved some residuals but
did not consistently increase near coverage. Keep the released calibration.

- Compare lengths of successive, non-overlapping ≥5 s XY displacements,
  interpolating the references over gaps ≤1.5 s, never across tracking resets.
  Five spans excluded: three outside reference support, two across resets.
  Separately, interpolate local poses to actual RTK timestamps (≤0.2 s bracket
  within one epoch) and fit a single rigid XY rotation and translation per
  track, **no scale**. At least five samples and 1 m span required. Coverage
  215/220, 218/218 and 219/219 reference positions. Per-track fitting hides
  global drift across breaks. No inference about shared accuracy or yaw.
- Of 987 cross-agent candidates, 925 had reference support. 73 were within
  5 m horizontally, 84 at 5–10, 149 at 10–20 and 619 at ≥20. Of 481 scorable
  query/earlier-peer opportunities, 104 had a prior view within 5 m and
  top-two DINO found one in 40. At 10 m: 102/197; at 20 m: 182/317. These
  are spatial proximity checks **not visibility, registration or recall labels**.
- Under 8 m verification the adjacent controls passed 25/33 with <25 cm
  horizontal displacement versus 9/206 with ≥25 cm; 5/7 with unknown
  displacement. Time and motion are confounded. Verifying stationary repeats
  does not establish depth reliability during driving.

## Prior team implementation: what transfers?

Read-only audit of `codex/s3e-evaluator-share` at `c3f10431`, paths relative to
`crossmaps_dino_experimental/`. No old map, result, pose or asset reused.

- `s3e/score.py:54–93` motivates reporting bounded interpolation, no-scale
  rigid fits and sample coverage together. `s3e/review/prepare_window.py:75`
  assumes a zero antenna lever arm by default. Keep position metrics separate.
- Its standalone and review paths are different experiments. Both use stereo
  RTAB-Map, not this gyro-guided tracker. The review uses up to 25 ms pairing
  and computes stereo before reducing resolution. Check session boundaries:
  `s3e/review/replay_stereo.py:65–105` reads node poses without map ID;
  `s3e/review/prepare_window.py:301` groups by robot. A restart could join
  unrelated origins. Geometry-summary vs MobileCLIP ranking there does not
  evaluate the DINO and scene rules here.
- `dataset_e2e.py:171–174` records a candidate on first appearance.
  `collab_backend.py:834–858,897–924` may verify that ID later. Consequently
  `s3e/review/reports.py:111–121` can undercount verified candidates even
  if final constraints are correct. Throughput also includes skipped frames
  (`dataset_e2e.py:149–153,214–221`). Count final checks and actual processed
  frames. Without the trial logs we cannot infer that either issue occurred.

## Reproduce

Use the repository root and the ROS 2 Humble environment with CDR support,
model weights and the [E5 working-tree dependencies](../object-guided-terminal-20261215/README.md).
The parent commit alone does not include that whole stack. This run used
Python 3.11.14, NumPy 1.26.4, OpenCV 4.11.0, PyTorch 2.10.0 and Apple MPS
for feature extraction. Bitwise repeatability across platforms is not
assumed. Fetch the four release files and three calibration YAMLs at the
paths in [data.sha256](data.sha256); do not substitute v2 data. Choose a
fresh, empty working directory with sufficient space. Commands below
recreate the stages serially; the recorded run pipelined extraction in the
same timestamp order. No need to start a robot or Gazebo.

```sh
P=simulation/gazebo/probes
S=data/S3E/S3Ev1
D=$S/S3E_Playground_2
B=$D/S3E_Playground_2.db3
W=$(mktemp -d)
shasum -a 256 -c simulation/gazebo/baselines/object-guided-s3e-20261215/data.sha256
python "$P/s3e_extract.py" adapt "$B" "$S/Calibration" "$W/replay" --level-track
python "$P/s3e_extract.py" features "$W/replay"
python "$P/s3e_range.py" "$W/replay" "$W/all-depth" --workers 5
python "$P/s3e_compare.py" "$W/replay" "$W/all-depth" "$W/compare.json"
python "$P/s3e_distances.py" "$W/replay" "$W/all-depth/range-08.json" "$W/distances.json"
python "$P/s3e_score.py" "$W/replay" "$W/all-depth/range-08.json" "$D" "$W/score.json"
python "$P/s3e_vertical.py" "$B" "$S/Calibration" "$W/vertical.json"
for arm in 08 full; do
  python "$P/s3e_resolution.py" "$W/replay" "$B" "$S/Calibration" "$W/all-depth/range-$arm.json" "$W/resolution-$arm.json" --workers 5
done
PYTHONPATH="$P:simulation/gazebo:crossmaps_dino_experimental" python -m unittest discover -s "$P" -p 'test_s3e*.py'
```

[Checksums](sources.sha256) bind the E9 probes and result JSON. The range
files also contain hashes of every capture, feature and frozen policy
source. Each records both schedules and raw decisions; `full` as a
**schedule** means full cache, distinct from `range-full.json` meaning
no upper depth bound. Native gate configuration: 12 inliers, overlap
0.25, maximum RMSE 0.065 m, automatic matcher. The paired range probe
changes the two depth operations in memory for verification only, checks
the upstream source manifest and restores them after joining the worker
pool. Run it in an isolated offline process, never inside a live mapper.
