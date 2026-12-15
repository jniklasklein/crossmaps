# E13 · Multi-view object submaps, 15 Dec 2026

**Development replays, not live acceptances.** Follow-up to [E12](../object-guided-duo-20261215/README.md).
Private handout v1.13, H9/H11/H12. E12 and earlier evidence remain frozen.
No simulator truth, room names, prior shared IDs or third-agent votes for selecting matches.
We deliberately tested **two** estimators, not an automatic switch between indoor and street perception.
The cases, imagery and failures were already known to us. These results call for held-out replication.

## Indoor verifier

- Each owner builds short, local 3D tracks. Recent policy: collapse consecutive motion below 9 cm AND 0.1 rad, retaining the last exposure, pair with any of four previous representatives 9 cm–2 m away. Evenly sample up to 16 windows, latest first. Settled policy restricts this history to stops (at least two consecutive exposures). Adaptive: use local settled windows if any survive, otherwise try recent. No messages to pick a policy. Refit a step independently with the existing RGB-D verifier; each owner needs at least 24 cm of measured motion. Never extrapolate a contact from odometry.
- Associate parts in the later camera by DINO cosine ≥0.80 and geometric mean of directed 12 cm coverage ≥0.25, greedy one-to-one on their product. Retain unmatched parts and 4 cm samples. This is short-term support, not a global ID assignment. Cache by capture identity **and contents**; a discarded pilot keyed only by reused view IDs crossed Aria room boundaries. No pilot scores are used.
- Same per-contact **payload ceilings**, not equal compute or packet counts. Use the actual E12 earliest 1 and 4 target byte totals (full instead of 4 for multi-visit routes). No pooling across contacts. First owner in sorted order sends windows ordered by persistent tracks then translation; receiver uses local history. Count the zlib stream (poses, metadata, RGB JPEG 96, 1 mm PNG depth up to 8 m, 3D samples, FP16 features), 4-byte framing per submap and reserve 256 bytes once if any sent, even on failure. No link-layer traffic, retries or latency modeling. An owner may spend bytes despite an empty receiver.
- Rank by sum of top four mutual track similarities. Check at most eight window pairs. Require direct later→later RGB-D fit, ≥3 of the 4 cross-view fits, all consistent in the later frames (18 cm at both origins, 7°), no material veto. First passing candidate per arm. Geometry removes only the requirement for a persistent shared track, **not** feature selection. Tracked adds one such track. Graph adds another patch ≥50 cm away in both submaps. Photo instead requires at least 85% of observed samples to agree on depth and colour in every tested direction.
- Grade the selected later→later measurement at 10 cm AND 5° after selection. The E12 rule graded two independent fits. E13 verifies a different unit; compare supporting measurements explicitly. A stricter rule needing truth for every fit would make all gallery results unknown. See [audit](audit.json) and [adaptive](auto.json).

| Small cap | Correct / wrong / unknown / abstain | Support correct / unknown | Sent / allowed B |
|---|---:|---:|---:|
| Adaptive, Aria (2 rooms × 3 pairs) | 6 / 0 / 0 / 0 | 20 / 0 | 6,219,217 / 7,671,360 |
| Adaptive, gallery clips | 4 / 0 / 0 / 0 | 4 / 12 | 900,569 / 4,647,825 |
| Adaptive, same full drives | 4 / 0 / 0 / 0 | 4 / 12 | 900,569 / 3,487,751 |
| Adaptive, holds + turns | 0 / 0 / 0 / 8 | — | 0 / 6,975,564 |

The twin slices overlap on four drives. Little translation means the controls cannot show rejection of moving lookalikes. Ground truth is partial. E12's best small-cache plan got 1/6 Aria, full archive 5/6 and no galleries. Recent E13 alone already got 6/6 Aria and 4/4 isolated galleries, with or without the persistent-track condition. Raw count does not prove a causal benefit from positive object evidence. Extra patch spread kept only two galleries.

**Whole drives.** The original survey + recent windows abstained four times. Using the full input history with up to 64 recent windows yielded one unscored selection, three abstentions. The two useful views were separated by a drive, e.g. 17 exposures apart, so a four-view horizon cannot reach them. Stop memory (alone and adaptive) recovered the same anchors as the clips without opening the gallery labels. These post-hoc controls change local selection and local compute, not communication. Unknown support is not counted as correct. Not an online time-to-first result.

## Ambiguity controls

Score all E12 candidate pairs; these are not denominators for true alignments. Small / larger cache, correct:wrong, zero selected unknowns, others abstained:

- Terminal 337 isolated, recent: 6:19 / 6:24. Positive track, spread and geometry counts agree. Photo 6:1 at both. Annex 17 survey + 7 held isolated: 2:9 / 0:0, photo 2:0 / 0:0. More cache can displace useful contacts from the top eight.
- Directory: within the two owners only, compare each visit to all other visits including alternatives on the same robot. E8 mean bidirectional nearest-view cosine, FP16 global DINO alone or averaged with HSV similarity. Require cosine distance at most half the rival's, reject a perfect rival. Charge full 920 B/view (384 FP16 components + 144 B histogram + 8 B indexing) to every contact before submaps, including rejects. Run expensive checks only for the union of passing cases. A separate out-of-band diagnostic probes E12's known false ticket pair 000–002; it fails both screens and enters neither decisions nor reported traffic.
- Terminal: 15 DINO, 13 material, 9 joint survivors (19 union). Under either limit the corresponding tracked counts are 5:5, 6:6, 5:3. Adding photo gives 5:0, 6:0, 5:0. Adaptive reproduces these archive counts. Both Annex lists abstain everywhere. The strong photo check on recent Aria gives just 1:0 / 0:0. No validated universal rule; no cross-dataset cherry-picked total.

## Kimera-Multi · ROMAN demo

Original 80 frames: 3 + 4 tracks, no proposal. Dense 236 frames, same E12 registered RGB-D and local VIO; LiDAR and CSV reference information never determine a match. Locate upright components in a 4 cm horizontal grid (0.3–6 m depth); track over at least two observations separated by ≥12 cm. Send anchors, shape, observation centres and plane estimates in two zlib packets. Fit a planar rigid transform with one-to-one correspondences. Require ≥5, minor-axis spread ≥40 cm, centre RMSE ≤18 cm and score ≥1.2× best rival sharing at most half the pairs. No street proposal on any of 16 overlapping indoor controls (including positives).

- 19 + 13 tracks, 59 + 44 observations. 5,770 + 4,367 bytes vs 22,528,921 offered. Nine correspondences, internal XY RMSE 11.35 cm, score 7.70 vs 5.40. First rather than median centres on the same tracks: eight correspondences at 15.13 cm. Tall-only: seven at 8.32 cm. These are internal scores, not camera errors or independent confirmations.
- Freeze the proposal before loading references. Score all nine anchor pairs. Camera translation / rotation RMSE 30.8 cm / 5.85° coarse, 26.5 cm / 5.81° ground plane and 25.4 cm / 5.80° local (refit within 12 m or fourth nearest if farther). **0/9** within 10 cm and 5° in each. Alternate reference origin 29.9 cm / 2.50°, 0/9. Separately flatten both map poses and CSV references to XYZ + yaw per [ROMAN](https://github.com/mit-acl/roman/blob/main/roman/align/submap_align.py#L100-L109). Local 21.1 cm / 1.01°, 1/9 strict and 9/9 at [1 m and 5°](https://arxiv.org/html/2410.08262v2#S6). Not a common-protocol ROMAN run or trajectory score.
- Optional 21,632 B DINO witness after geometry, 31,769 total. Median top vs rival cosine .616 vs .613 with ≥1 supporting observation per side. At ≥2: .792 vs .538, only 4/9 and 3/6 scored, 2 vs 0 above .80. Not a calibrated gate.

**Decision:** no live change. Check independent coordinate conventions, moving lookalikes, unseen routes and compute before promotion.

## Reproduction

From the repository root, no recordings required for the frozen aggregate:

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-submaps-20261215
shasum -a 256 -c "$B/sources.sha256"
python "$P/summarize_mv.py" "$B"
```

For replay use E10–E12 preparation, original working tree (including local dependencies), SciPy and the same model weights. OUT is a new empty directory, E12_K contains dense and global.npz from E12. For optional appearance, extract missing features into the prepared dense folder first; do not overwrite existing features. The E13 probes read byte budgets from the sibling frozen E12 baseline. No frames, model weights or raw features included.

```sh
python "$P/mv_replay.py" aria "$E10_DATA" "$OUT/aria.json"
python "$P/mv_replay.py" twins "$TWINS" "$OUT/twins.json"
python "$P/mv_replay.py" terminal "$TERMINAL_WIDE" "$OUT/terminal.json"
python "$P/mv_replay.py" survey "$ANNEX_DATA/survey-2" "$OUT/survey.json" --extra "$ANNEX_EXTRA"
python "$P/mv_replay.py" held "$ANNEX_DATA/held-01" "$OUT/held.json"
python "$P/mv_directory.py" survey "$ANNEX_DATA/survey-2" "$OUT/survey-directory.json" --extra "$ANNEX_EXTRA"
python "$P/mv_directory.py" held "$ANNEX_DATA/held-01" "$OUT/held-directory.json"
python "$P/mv_directory.py" terminal "$TERMINAL_WIDE" "$OUT/terminal-directory.json"
python "$P/mv_directory.py" terminal "$TERMINAL_WIDE" "$OUT/terminal-adaptive.json" --auto
python "$P/mv_audit.py" "$E10_DATA" "$TWINS" "$OUT/audit.json"
python "$P/mv_audit.py" "$E10_DATA" "$TWINS" "$OUT/continuous.json" --continuous
python "$P/mv_audit.py" "$E10_DATA" "$TWINS" "$OUT/stops.json" --stops
python "$P/mv_audit.py" "$E10_DATA" "$TWINS" "$OUT/auto.json" --auto
python "$P/mv_roman_replay.py" "$E10_DATA/roman" "$OUT/roman-sparse.json"
python "$P/mv_roman_replay.py" "$E12_K/dense" "$OUT/roman-dense.json" --descriptors "$E12_K/global.npz"
python "$P/mv_roman_controls.py" "$TWINS" "$OUT/roman-controls.json"
python "$P/s3e_extract.py" features "$E12_K/dense"
python "$P/mv_appearance.py" "$E12_K/dense" "$OUT/roman-appearance.json"
python "$P/summarize_mv.py" "$OUT" --save
```
