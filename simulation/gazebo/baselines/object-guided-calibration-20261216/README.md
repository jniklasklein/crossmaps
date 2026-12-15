# E15 · Camera reference transfer on Kimera-Multi (16 Dec 2026)

**Decision: not consistently below 10 cm / 5°.** No change to live acceptance.
We froze a reference correction from within-drive motion on two demo recordings.
We tested on three different Campus Outdoor drives, not three different rigs.
The [maintainers](https://github.com/MIT-SPARK/Kimera-Multi-Data/issues/5)
describe a single physical vehicle. They also [flag rough external calibration](https://github.com/MIT-SPARK/Kimera-Multi-Data/issues/6).
This is an offline experiment, not a surveyed mount, a full benchmark or a measured radio link.

## Calibration independent of place matches

Use [E12](../object-guided-duo-20261215/README.md)'s 118-frame ROMAN adaptation of each
Sparkal traversal. Filter missing reference poses. At gaps of 1, 3 and 5 retained indices,
solve A X = X B with A the nominal reference relative motion and B the camera VIO motion.
Use a soft-L1 loss with scales 0.02 rad and 0.10 m. Fit each drive both rigidly and
with a nuisance translation scale. Remove each of five contiguous blocks in turn,
excluding motions touching or spanning that block. Retain a coordinate only if all
fits agree on sign, magnitude exceeds twice the delete-block SD, and conditional
sensitivity exceeds 1e-6 of the largest singular value. This is a stability heuristic,
not a confidence interval. Average the retained scale-model components equally,
not the scales. All others stay nominal. See [handeye.json](handeye.json).

- Train on Sparkal 1 → check motion on 2: 333 intervals, 35.53 cm / 1.53° → 19.70 cm / 1.17° RMSE.
- Train on Sparkal 2 → check motion on 1: 339 intervals, 28.93 cm / 1.09° → 16.79 cm / 0.97°.
- Pooled right correction: optical RDF rotation vector (−3.152°, +3.133°, 0°),
  translation (0, 0, +7.471 cm). No scale applied. Timing, drift and weak excitation
  (especially vertical displacement) limit identification. Motion errors are not
  cross-camera errors. Neither fit used the three evaluation routes.

For scoring only: `world_camera = world_ref @ FLU_RDF @ T_DEPTH_COLOR @ X`.
The original convention sets X to identity. A post-hoc sensitivity check substitutes
E10's alternative LiDAR-origin transform for the entire reference-to-camera chain.
Interpolate WXYZ CSV poses at sensor timestamps (bracket ≤250 ms; never extrapolate).
Use the same exact predictions for all three references. Never select by test error.

[Regrade of E14](demo-score.json): the nine camera pairs behind **one** opposing
street layout are development examples, not held-out. Texture vote: original
20.42 cm / 5.80°, motion correction 28.84 cm / 1.25° (both 0/9); local-only
motion-corrected 42.86 cm / 1.24°. The earlier [E14](../object-guided-dense-20261215/README.md)
9.34 cm / 1.91° used a tilt inferred from that scene and did not transfer.

## New drives · separate alternative methods

We selected time windows by inspecting reference path overlap. No per-frame
reference data enters the selection within a window, feature retrieval, local
odometry or fitting. Each side keeps exactly 118 views uniformly subsampled
from the first synchronized colour-depth pair in each 250 ms bin (640×480,
CameraInfo, undistortion and depth registration). Time is in seconds from
each first colour header, end exclusive. Use bag time for seeking only.

| Case · ACL Jackal / other | Windows (s) | Near / similarly aimed source views | Similarly aimed checks / 48 | Layout B | Direct B | Fits passing / scored | Calibrated RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| apart · Thoth | 20–60 / 20–60 | 0 / 0 | 0 | 9,758 | 9,431,262 | 0 / 0 | — |
| crossing · Thoth | 150–200 / 130–180 | 35 / 5 | 0 | 7,944 | 10,827,138 | 0 / 0 | — |
| avenue · Hathor | 210–250 / 180–220 | 82 / 77 | 24 | 9,342 | 9,314,336 | 2 / 4 | 11.24 cm / 0.82° |
| avenue_next · Hathor | 250–290 / 220–260 | 109 / 109 | 25 | 5,678 | 9,596,644 | 1 / 5 | 12.25 cm / 0.68° |

Post-hoc opportunity: a source view has a counterpart within 2 m, and for
the stricter count also ≤30° between optical axes. Checked counts use the
actual selected pairs. This is not visibility or detection recall. Missing
reference for 3/118 source views in avenue_next, none among the nine fits.
No layout estimate in any of four encounters. No verified fit in the
separated control (closest cameras 43.62 m) or crossing (0.109 m).

The nine direct fits pool to **11.82 cm / 0.75°** under the frozen correction,
3/9 within both inclusive limits, 9/9 within the angle limit. Original:
11.02 cm / 0.77°, 3/9. Post-hoc LiDAR-origin sensitivity: 3/4 and 2/5
at 10.73 and 11.31 cm. The two street sections are adjacent with the same
route pair. These are correlated camera fits, **not confirmed map links**.
We cannot infer a general success or false confirmation rate from them.

**Communication:** 22,528,921 bytes per encounter per alternative as in E14.
Do not sum or combine the two arms. Payload accounting, not transport overhead,
compute or latency. No LiDAR points or position labels used by the estimators.

- **landmark**: unchanged E13 vertical tracks and layout test: ≥5 pairs,
  ≥0.40 m narrow-axis spread on both sides, ≤0.18 m planar residual RMSE,
  score ≥1.2× rival. Only after passing: E14 upright fit and median shift from
  2 cm ground-texture cells. The first avenue had six pairs and 0.141 m
  residual but just 0.080 m spread. No texture payload was requested.
  Raw bag inputs lack ROMAN's VIO; use flat-ground signed wheel speed,
  wheel-only delay estimate and stationary-bias-corrected gyro with a centred
  3 s gravity window. First-pose-anchored local errors on the two streets
  were 1.60/2.71 m and 3.30/3.64 m with motion correction. This is not a
  controlled comparison with the demo motion source.
- **direct**: exploratory control, no odometry. Sender-only RootSIFT VLAD
  vocabulary (32 float16 words) and int8 image codes. Mutual then directional
  best, positive similarity, one use per view, at most 48 pairs. Charge
  directory, requests, headers, replies and sender evidence (metadata,
  JPEG 96, millimetre PNG up to 8 m). Receiver uses its local image. Keep the
  existing RGB-D verifier (≥12 inliers, overlap ≥0.25, fit RMSE ≤0.065 m).
  No confirmation rule applied.

## Reproduce

From repository root, verify [sources.sha256](sources.sha256) for E15 and keep
the frozen E12–E14 dependencies. The summary audits score/prediction digests,
paired inputs, budgets and fit arithmetic. Consult each `*-coverage.json`
and `*-score.json` for opportunity counts and individual errors. No raw
recordings or weights in this folder.

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-calibration-20261216
shasum -a 256 -c "$B/sources.sha256"
python "$P/summarize_kimera.py" "$B"
```

For a fresh replay use the [E14 environment](../object-guided-dense-20261215/README.md)
including NumPy, OpenCV, SciPy and rosbags. DEMO is E12's dense ROMAN directory
(`--count 118`); OUT is an empty directory. RAW is a separate working
directory with the [Campus Outdoor data](https://data.kimeramulti.com/).
For each NAME in acl_jackal, thoth, hathor, save
`https://data.kimeramulti.com/campus_outdoor_1014_compressed/10_14_NAME.bag`
as `NAME.bag` and `https://data.kimeramulti.com/ground_truth/1014/NAME_gt_odom.csv`
as `NAME.csv`. Complete compressed chunks through the requested windows plus
a few seconds suffice; incomplete final chunks are not decoded. Do not mix
cached blocks from different sources. Sensor digests in each report identify
the decoded inputs used, including wheel/IMU history.

```sh
export PYTHONPATH="$P:simulation/gazebo:crossmaps_dino_experimental:crossmaps_dino_experimental/tests"
python -m unittest test_kimera_handeye test_kimera_stream test_kimera_direct test_kimera_motion test_kimera_trial
python "$P/kimera_handeye.py" "$DEMO" pooled "$OUT/handeye.json"
python "$P/kimera_score.py" "$DEMO" "$OUT" demo "$OUT/demo-score.json"
python "$P/kimera_extract.py" "$RAW/acl_jackal.bag" "$RAW/acl_jackal" 290
python "$P/kimera_extract.py" "$RAW/thoth.bag" "$RAW/thoth" 180
python "$P/kimera_extract.py" "$RAW/hathor.bag" "$RAW/hathor" 260
for C in apart crossing avenue avenue_next
do
  python "$P/kimera_trial.py" "$RAW" "$C" landmark "$OUT/$C-landmark.json"
  python "$P/kimera_trial.py" "$RAW" "$C" direct "$OUT/$C-direct.json"
  python "$P/kimera_score.py" "$RAW" "$OUT" "$C" "$OUT/$C-score.json"
  python "$P/kimera_coverage.py" "$RAW" "$OUT" "$C"
done
python "$P/summarize_kimera.py" "$OUT"
```

Next test: verify the physical mount independently of odometry, diversify
retrieved headings and test joint fitting over short motion intervals on
unseen pairs with a separated control. Do not weaken the gates.
