# E17 · Six complete Campus Outdoor drives

**Status, 16 Dec 2026:** E16 excerpt correction measured; full-drive run started,
not yet scored. No live setting changed. Predeclare all arms before examining
full scores. Use the private plan’s [E17 section](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#outdoor)
for the supervisor summary and the reported reference numbers.

**Scope decision before full scoring (v1.18):** compare our known-pair
estimates to [published ROMAN Table II](https://arxiv.org/html/2410.08262v2#S6.T2)
first. Defer the full native replay. Keep the same six drives, thresholds,
local controls, solver diagnostic and blind tests. The closest reference is
standard ROMAN (15 m, 40 objects): 52.1 / 15.2 / 18.9% by heading, 28.7%
mean. ROMAN-L and XL use larger submaps. These are not paired comparisons:
Kimera-VIO vs wheel+IMU and empty-centre filtering can change the cohort.

## Why this test

H15: does a shortlist based on local parts/objects improve retrieval over
whole-image DINO? H16: can a failed image check be rescued by multi-view
evidence without extra wrong estimates or false two-view support? Neither test
defines a full SLAM leaderboard or an online radio budget.

## Control: map grid coverage, not new recordings

From the repository root with the E16 probe environment, run:

```sh
python simulation/gazebo/probes/full_control.py simulation/gazebo/baselines/object-guided-kimera-full-20261216
```

The two compact scores, `pilot-a.json` and `pilot-b.json`, are per-pair
estimates and per-query ranks, not raw data. Both use E16's same RGB-D
inputs and motion (two supplied visual-inertial trajectories and four
wheel+IMU prefixes), frozen layout bank and pair list. The evaluator checks
these digests and control results before comparing. `coverage.json` pairs
the input digest, surface counts and max absolute local XY per centre.

Reprocess the same 132 centre captures through the standard survey and
through `full_semantic.extract` in a fresh directory. The old grid was
320 m wide. The new width is at least 320 m, increased in 60 m steps
to contain the largest absolute estimated camera XY plus a 10 m margin.
This preserves grid phase; it uses only the local trajectory. For these six
excerpt sessions the common width was 560 m. Full drives use their own width.
All 19 centres outside the old square had no surfaces; none of 132 are
empty after expansion (1,927 → 2,366 surfaces across captures).

| Ranker | Before, hits at 1 / 5 / 10 | After | Gained / lost at 5 |
|---|---:|---:|---:|
| Whole image | 31 / 48 / 49 | 31 / 48 / 49 | 0 / 0 |
| Segments or objects | 11 / 24 / 25 | 18 / 38 / 42 | 17 / 3 |
| Graph | 9 / 22 / 24 | 12 / 39 / 41 | 17 / 0 |
| Dual | 10 / 22 / 25 | 12 / 38 / 41 | 16 / 0 |

All 53 queries have an eligible peer. DINO covers every top-five hit of
the other arms, but 48/53 retrieval hits are not 48 successful poses.
Only 10 DINO shortlists contain a correct layout estimate. There were
no passing single-image checks in 1,320 requests *per ranking policy*:
context cannot help a missing proposal. ROMAN registration on CrossMaps
features at paper settings returned 0 correct, 12 wrong, 32 misses before
and 0 correct, 24 wrong, 20 misses after. More observations do not imply
better geometric precision. Do not call this ROMAN's native performance.
The 44 pairs come from just five route combinations; 22 come from one
combination. These are dependent observations, not independent trials.

## Full-drive protocol · fixed before full scores

1. Download the six complete 10_14_NAME.bag files from
   [MIT's Campus Outdoor release](https://data.kimeramulti.com/campus_outdoor_1014_compressed/).
   Use the names in `full_extract.EXPECTED` (strip the 10_14_ prefix locally).
   Check owner, chunk count, initial stamp, length and SHA-256; validate every
   compressed input block. Previously sealed blocks can be audited in place via
   `--resume`. Re-extract only in an empty directory on any mismatch.
   One earliest exact RGB-depth pair per 1/6 s bin over the full clock; no
   interpolated images. Report missing bins and unsupported endpoints; reject
   motion gaps >250 ms. Only wheel, IMU, camera and calibration go to estimation.
2. Use the same frozen E15 gravity/gyro and wheel travel estimate on **all**
   routes. Original camera mounts. Ground truth is only for evaluation. First
   centre then >10 m chord or >50 s from the preceding centre. All methods keep
   the same centres, including empty ones, even though the ROMAN release may
   remove empties. At most 40 landmarks within 15 m, with E16 temporal windows.
3. Independent controls: E13's multi-view levelled layout (≥5 assignments,
   ≥0.4 m spread, ≤0.18 m RMS, ≥1.2× rival), raw before its acceptance gate,
   CLIPPER and its gravity variant on the same upright centroids. Do not equate
   the gravity variant with CLIPPER/Prune. Single-frame CrossMaps and SuperGlue
   share E16's source JPEG96 / 8 m depth packet. Direction with GT scale is
   labelled oracle; PnP uses measured depth. No communication cap in this
   experiment. No network performance is inferred from serialized sizes.
4. Keep only the solver diagnostic in this run. Use the semantic solver on our
   centre-derived surfaces (EfficientSAM, MobileCLIP2-S2 512-D and DINOv2;
   no refitting). **Deferred:** run released FastSAM-x, YOLOv7 filtering, ViT-L/14
   and ROMAN tracking on all retained 6 Hz captures, then its semantic solver.
   Report paper 0.85–0.95 and tagged-release 0.85–1.0 separately. Registered
   optical RGB-D instead of upstream raw sensor projection, fixed shared
   centres, invalid descriptor exclusions, float32 transport, deterministic
   solver initialization and odometry differ from publication. The deferred
   rerun would use common inputs, not exactly replicate the paper.
5. Blind ranks precede scoring. Top 1/5/10 over all other routes; independently
   two requests per query per peer in each of 30 directed encounters.
   Test whole-image and dual rankings; native RGB-D verification with and
   without the majority-history context veto. In a separate new offline
   composition only, use the accepted layout on image failures. Where supported
   by the E14 STREET test, replace that seed with its dense correction; otherwise
   keep the seed. Local point clouds use a 4.5 m neighbourhood in the existing
   temporal window. Recompute context in request direction. Two fits count as
   corroborating evidence when local transforms agree within 18 cm and 7°,
   at least one view changes ≥12 cm or ≥6°, and normalized thumbnail difference
   ≥0.12. This is not a live graph factor. Preserve the original single-frame
   first-promotion test separately. Shared archive availability implies offline
   results, not causal live latency.
6. Give all estimators the same eligible pairs separately from blind search:
   ≤10 m centre distance and intersection of the released evaluator's 20 m
   horizontal viewing triangles. Success is ≤1 m AND ≤5°, misses included.
   Report strict ≤0.10 m diagnostic without changing the rotation threshold.
   Average success in the three 60° heading bins, weighting each equally.
   Track exact-boundary cases (released code includes both adjacent endpoints).
   No macro when a bin is empty. Exclude unknown pose labels from scoring,
   not from search. The distinct association-count PR sweep filters both axes
   for a <10 m neighbour and tests the top vote against <30 m. Report forced
   zero-count choices and positive-only sensitivity. See [ROMAN Table II](https://arxiv.org/html/2410.08262v2#S6.T2),
   [evaluator](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/roman/align/evaluate.py)
   and [separate VIO requirement](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/params/kimera_multi_data/data.yaml).
   Do not compare these numbers with SLAM trajectory RMSE.

## Reproduction

This experiment uses the existing E16 working tree, including its local
survey/verification helpers (alignment_pairs, annex_*, benchmark_alignment*).
Those pre-existing untracked modules are not captured by the E17 change;
a clean clone alone does not provide the full environment.
Run from the repo root, in the E16 ROS/Python environment with offline
CrossMaps checkpoints, upstream SuperPoint/SuperGlue and the geometric
CLIPPER build on PYTHONPATH. See the [E16 setup](../object-guided-kimera-paired-20261216/README.md).
Keep recordings, reference CSVs, model files and third-party checkouts external.
The reference directory has NAME.csv in the original ROMAN WXYZ convention
for each drive. Configure JOB, BAGS, LABELS and ROMAN_SOLVER (directory
containing the second clipperpy.so) with separate absolute paths:

```sh
for n in acl_jackal acl_jackal2 sparkal1 sparkal2 hathor thoth
do
  python simulation/gazebo/probes/full_extract.py "$BAGS/$n.bag" "$JOB/raw/$n"
done
python simulation/gazebo/probes/full_runner.py "$JOB" "$LABELS" "$ROMAN_SOLVER"
```

The E17 route driver uses one local GPU process at a time. Tagged solver
CLIPPER 77d5e68 must not share a process with the geometric 0666d38.

Only for a separately requested native rerun, append
`--mapping "$JOB/profile-native.json"`. The external JSON for ROMAN has keys `weights` (absolute folder of verified
weights, hashes in `full_roman_mapping.py`), `device` (mps), and `env` with
the following entries: `TORCH_FORCE_WEIGHTS_ONLY_LOAD=1`,
`YOLO_AUTOINSTALL=false`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
`MPLBACKEND=Agg`, isolated `MPLCONFIGDIR` and `XDG_CACHE_HOME`, and an
isolated `PYTHONPATH` including the tagged clipperpy, ROMAN 767c4016,
FastSAM 4d153e9, OpenAI CLIP a1d0717, the probe paths and dependencies.
This run: Python 3.11, Torch 2.10.0, torchvision 0.25, NumPy 1.26.4,
SciPy 1.12, rosbags 0.10.11, Open3D 0.19, ultralytics 8.0.120,
yolov7-package 0.0.13, safetensors 0.7, robotdatapy 1.1.0, gtsam 4.2,
shapely 2.0.7. The earlier smoke data are never input to the full runner.

Each completed stage has its own output digest and state marker. Never
replace a running stage, bypass an incomplete marker, mix pilot and full
data, or skip a failed drive. For this run, require `state/summary.json` and
`state/combined-score.json` to be done. Verify the digests and audit
`results/score.json`, `results/summary.json` (registration, retrieval)
and `results/combined-score.json` (refinement and scene checks).
Use `registration.layout.bins.macro`, `registration.direct.bins.macro`
and `refined.bins.macro` for the known-pair comparison. Retain the three
heading counts, misses and unknowns. Keep blind results separate.
The summary's “before native ROMAN” label is expected. Neither
`results/complete.json` nor `results/report.json` is required unless
native replay is explicitly resumed. Verify all results before copying
measured aggregates into this record.
