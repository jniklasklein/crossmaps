# E10 · Real recordings with two different sources of depth

15 Dec 2026 · H7 and H9 · Development replays, not a head-to-head comparison with MAGiC-SLAM or ROMAN. We changed input preparation, not CrossMaps verification, association, context or request thresholds. This is a camera-pair and map-link audit, not a trajectory leaderboard or a fleet map.

## Protocol

- Each recording starts a fresh mapper. No maps, identities, feature caches or votes are carried from another recording. Use the same offline EfficientSAM ViT-T, DINOv2-S/14 and MobileCLIP2-S2 weights as E9. The offline survey supplies local poses and bypasses the live pose guard, just as in E9. It does not initialize agents from the reference trajectory.
- The [E9 loader](../../probes/s3e_replay.py) checks capture and feature bindings. The primary replay keeps one continuous epoch per agent and excludes views that would make the 4 m neighborhoods nontransitive. Top two global descriptors per earlier peer; compare the E8 full and cold schedules and all their separate policy arms. In particular, “direct” requires two corroborating fits from four disjoint views in the same encounter after context checks; it is a control **without** the competing-place requirement, not the defended policy. A two-agent graph has no independent cycle. A missing competitor is not a uniqueness win.
- Reuse the [frozen E8 rules](../object-guided-active-20261215/README.md), including the original 8 m verification setting, ≥12 inliers, overlap ≥0.25, RMSE ≤0.065 m, held-out reprojection and 3×3 depth checks. Corroboration still requires motion (12 cm or 6°), thumbnail change ≥0.12 and agreement within 18 cm and 7°. No S3E range sweep here. No tuning to either recording.
- Score after saving decisions. Compare each estimated source-to-target transform to inverse(T_world_target) × T_world_source. A fit must be within **10 cm and 5°**, a selected link must pass for **both** supporting fits. A known wrong constituent falsifies a link. Missing reference → unscored otherwise. Counts are separate per policy, not independent samples. Report no precision for an empty selection. Local RMSE uses each stream's first associated camera as a rigid anchor, excluding the anchor itself and never fitting scale.
- Two additional diagnostics, never extra votes: (1) top two per earlier peer using all scheduled captures before survey exclusions; (2) the same verifier on every sampled cross-agent pair, always later query to earlier target. The latter is expensive, post hoc and only an upper bound on opportunity under this verifier, not physical ground truth. Report both the number of pairs and distinct queries with at least one correct fit. The E0 geometric visibility proxy tests ≥25% agreement in each direction using the reference camera transform, depth stride 12 and 15 cm ray tolerance. It measures common visible surfaces, not texture, object identity or universal loop-closure recall.

## Measured results

| Release | Views in survey / sampled | Full: verified / checked | Cold: verified / checked | Two-fit combinations full: raw → after context → after encounter → four distinct views | Direct links correct / selected | Rival policy selected |
|---|---:|---:|---:|---:|---:|---:|
| Aria 0 | 60 / 60 | 77 / 228 | 19 / 53 | 791 → 756 → 103 → 63 | 1 / 1 | 0 |
| Aria 1 | 60 / 60 | 174 / 228 | 5 / 18 | 2427 → 2427 → 2427 → 2202 | 3 / 3 | 0 |
| ROMAN | 51 / 80 | 0 / 97 | 0 / 64 | 0 → 0 → 0 → 0 | 0 / 0 | 0 |

No loop, request or rival-policy selection in either schedule. No wrong direct link selected. The cold schedule had no qualifying four-view combination. Counts of combinations can reuse the same images many times.

| Release | Adjacent local fits | All views: verified / checked | Exhaustive: verified / checked | Exhaustive: correct, wrong, unknown | Distinct queries recovered / verifiable | Visible pairs / scorable pairs |
|---|---:|---:|---:|---:|---:|---:|
| Aria 0 | 52 / 57 | 77 / 228 | 258 / 1200 | 258, 0, 0 | 35 / 35 | 459 / 1200 |
| Aria 1 | 53 / 57 | 174 / 228 | 656 / 1200 | 656, 0, 0 | 54 / 54 | 1030 / 1200 |
| ROMAN | 3 / 78 | 0 / 154 | 0 / 1600 | 0, 0, 0 | 0 / 0 | 3 / 1521 |

All 251 full-schedule Aria fits met the reference tolerance. The shortlist recovered all 89 queries with at least one correct match in the sampled grid, but only 251 of 914 correct pairs. This is query coverage under this verifier, not 100% retrieval recall. The numbers across arms and the exhaustive check are correlated and not additive. There was zero grade disagreement between scheduled and rechecked pairs. Primary ROMAN lost 14+15 views at the neighborhood rule; the all-view check avoids that exclusion. A zero denominator means no positive query, not zero recall.

## Sensor inputs and limits

**AriaMultiagent** · [MAGiC-SLAM release](https://huggingface.co/datasets/voviktyl/AriaMultiagent/tree/main), [author preprocessing](https://github.com/VladimirYugay/MAGiC-SLAM/blob/main/scripts/prepare_aria_room_data.py). All 6,809 files (514,123,150 bytes) checked against Hugging Face object hashes. Each room uses its three 500-frame agent clips; the additional test clips were not used. These are replay agents, not simultaneous robots. The two rooms belong to the same apartment collection. We made no cross-room negative assumption. Real head-worn colour images with **rendered optical depth** (6553.5 units/m), 512×512 pinhole images, focal length 280 px. This is a favourable geometry test, not a sensor noise benchmark. No reference poses as input. Integrate every frame with RGB-D flow + PnP, no gyro; the 30 Hz clock and initial camera height of 1.4 m are conventions. Retain frames 0,25,…,475 per clip. Neither room had a tracking reset (2,994 steps).

**Kimera-Multi via [ROMAN](https://github.com/mit-acl/roman#demo)** · [demo](https://github.com/mit-acl/roman/blob/main/demo/README.md), [sensor configuration](https://github.com/mit-acl/roman/blob/main/params/demo/data.yaml), [reference configuration](https://github.com/mit-acl/roman/blob/main/params/demo/gt_pose.yaml). Use the two camera bags, two VIO bags and two scoring CSVs only. Both camera headers identify acl_jackal2 despite the two logical names. Sessions start about 70 hours apart, so interleave elapsed replay time, not absolute timestamps. This is a cross-traversal test, not a synchronized live robot pair. Keep the true header timestamps for all source associations.

- Match D455 640×480 images by exact header stamp. Undistort RGB. Unproject rectified millimetre depth, transform to RGB with the [rig-specific calibration](https://github.com/plusk01/Kimera-Multi-Data/blob/parker/kmd_tools/src/kmd_tools/tfs/acl_jackal2.py), keep nearest Z and leave holes unknown. No inpainting. Supply local Kimera-VIO with [body-to-camera calibration](https://github.com/MIT-SPARK/Kimera-Multi/blob/main/params/D455/LeftCameraParams.yaml), preserving gravity, resetting origin and heading independently. Use 40 uniform indices per stream among VIO-covered synchronized images. Linear translation, quaternion SLERP, no extrapolation; skip brackets longer than 0.50 s for VIO and 0.25 s for reference. Long intervals between captures are not independent views by default.
- Score the CSV as WXYZ following ROMAN’s numeric column order, not the misleading header. The reference origin isn't explicit. Use the [base-link convention](https://github.com/plusk01/Kimera-Multi-Data/blob/parker/kmd_tools/src/odometry_generator.cpp) for the primary score and an alternative LiDAR-origin interpretation on exactly the same fits. The [dataset paper](https://arxiv.org/abs/2304.04362) describes LiDAR-based localization. Neither alignment nor local pose estimation reads the reference or any LiDAR scans. Treat both scores as proxies, not guarantees of centimetre-accurate truth.

## What blocked the links?

- Each Aria clip is a single 4 m neighborhood under the frozen rule. There is neither a qualifying independent cycle nor a second place against which to test uniqueness. The active policy abstains, not a 0% precision result. The pre-existing direct control links A–C in Room 0 and all three pairs in Room 1. All four selected links pass both transforms, but there is no repeated-room challenge to establish safe precision.
- The full Room 0 schedule also loses A–B and B–C at the encounter veto. The three historical vetoes share B frame 250. Neither the original image comparisons nor depth vetoed them. The estimates on the matched pairs are correct; propagating them to other views using the local motion estimates causes the conflict. [Trace](room0/history.json) the exact images and test **only that comparison** again at its reference transform, after freezing all decisions:

| Original match | Historical comparison | Matched → propagated translation error | Conflicting / testable surfaces as estimated | At reference |
|---|---|---:|---:|---:|
| B250 → A0 | B150 → A250 | 0.95 → 11.81 cm | 5 / 6 | 0 / 10 |
| C350 → B250 | C175 → B150 | 0.91 → 14.88 cm | 11 / 20 | 0 / 38 |
| C375 → B250 | C175 → B150 | 0.39 → 14.75 cm | 11 / 20 | 0 / 38 |

The last two vetoes repeat one historical comparison. No ground-truth alignment was sent back into a decision. A different pose changes which patches can be tested. The error attribution is for these three events; it does not establish how relaxing a veto would affect wrong-room precision. The no-rival rule would remain even without a single veto.

**Kimera-Multi:** 3,002 and 3,015 synchronized images, 2,394 and 2,471 covered by VIO. Of 80 sampled views, 78 have a reference camera pose under each convention. Median camera vertical disagreement vs VIO is 3.00° / 3.15° (base-link) vs 1.42° / 0.96° (LiDAR), not proof of which frame is right. Even nearby views look in opposite directions. Among cross-traversal pairs with reference camera centers <4 m apart, the angle between the optical axes is at least 80.9°, median 173.6° (90 pairs, base-link), or median 169.9° (92 pairs, LiDAR). This is a post hoc description of the sample, not a new verification rule. To reproduce, skip nulls, take the Cartesian product of the two pose lists and evaluate `degrees(arccos(clip(R_a[:,2] @ R_b[:,2],-1,1)))` for translations less than 4 m apart.

No cross-agent fit in either schedule. Of the 154 all-capture shortlist checks, 147 lacked sufficient depth correspondences, six lacked geometric inliers and one had localized or ambiguous correspondences. In the fixed 96-pair pixel audit, 5,245 training matches → 3,270 with depth at both ends → 853 in range → 590 locally stable. The camera has useful depth on many pixels, but that does not mean that matching features are nearby, on the same side of an object, or reliable enough to verify a pose.

None of the 1,600 sampled cross-traversal combinations verified even without ranking; 1,558 failed on insufficient depth correspondences, 41 on inliers and one on distribution. Only 3/1,521 scorable pairs cleared the E0 overlap proxy in the base convention (one on the shortlist), 6/1,521 with the LiDAR origin. Do not equate this with the physical route overlap. On this sample, improving the ranking alone cannot produce a camera fit. These are not measurements of ROMAN’s own submap matcher.

## Decision and next falsification

Keep the frozen rules. Test a pose-uncertainty check on transferred conflicts and an independent one-place fallback separately. Require no additional wrong links on the original alias controls and new disjoint encounters. For the reverse traversal, test object or surface constellations across several views rather than assuming two individual forward cameras see the same surface. None of these proposed interventions contributed to this baseline.

## Reproduce

From repository root, with the E9 offline ROS/Python environment and cached weights. Apple MPS for perception; CPU for verification. Keep the ROS1 reader and its dependencies in a separate environment for the ROMAN adapter (rosbags 0.10.11, SciPy 1.12.0, NumPy 1.26.4 and OpenCV). The releases are not bundled. Follow the [ROMAN demo link](https://drive.google.com/drive/folders/1ANdi4IyroWzJmd85ap1V-IMF8-I9haUB) for the six files in `data/ROMAN/`. See `roman/adapter.json` for names, Drive IDs, sizes and first-download digests. The adapter checks those digests. The Aria adapter verifies the canonical room contents from the pinned revision.

```sh
hf download --repo-type dataset voviktyl/AriaMultiagent --revision 1ac9737aea45825373495dd6a4c42a8cd1f6af12 --local-dir data/AriaMultiagent
P=simulation/gazebo/probes
W=$(mktemp -d)
python "$P/aria_adapter.py" data/AriaMultiagent/room0 "$W/room0"
python "$P/aria_adapter.py" data/AriaMultiagent/room1 "$W/room1"
# Run this line with the ROS1 bag reader environment:
python "$P/roman_adapter.py" data/ROMAN "$W/roman"
# Back in the E9 environment:
for run in room0 room1 roman; do
  python "$P/s3e_extract.py" features "$W/$run"
  python "$P/s3e_replay.py" "$W/$run" "$W/$run/replay.json" --workers 5
  python "$P/transfer_score.py" "$W/$run" --workers 5
  python "$P/transfer_history.py" "$W/$run"
done
shasum -a 256 -c simulation/gazebo/baselines/object-guided-transfer-20261215/sources.sha256
```

Per case, `adapter.json` binds acquisitions and references, `replay.json` binds the feature inputs, code and outcomes before scoring, `score.json` binds those reports and scores the selected links, all-view shortlist and exhaustive diagnostic. `history.json` traces full-schedule scene vetoes after replay. Releases, scratch captures, reference trajectories and model weights stay local. As with the preceding baselines the source manifest describes the exact research working tree, including pre-existing local dependencies. MPS inference on another platform need not yield identical feature bytes.
