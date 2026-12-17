# E28 · Frozen object-guided alignment on indoor trajectories

**17 Dec 2026 · H32 · Registered protocol.** E27 A–E plus one causal ID-history control. Do not select a different setting for each scene. The primary comparison is E (full) vs R (reset); A vs E is the total change relative to global appearance, not an isolation of persistence.

## Data

- [AriaMultiagent](https://huggingface.co/datasets/voviktyl/AriaMultiagent) room0 and room1. Three 500-frame independent clips per room with real RGB and rendered ADT depth. Previously used for development, not new held-out data. Check against the original release hashes in `aria_adapter.py`.
- [ReplicaMultiAgent Plus](https://mags-slam.github.io/dataset/) Office-2, Apart-0, Apart-2. Four agents per scene. All 4,325 + 7,792 + 9,516 synthetic RGB-D exposures across the three Table 7 scenes. This is the frozen transfer set. No ground-truth semantic, mesh, or initial pose input. Verify the archive sizes and hashes in `replica.json`. Use the original release terms.
- Reset the entire scene and all per-robot maps between scenes. Use an independent RGB-D feature tracking/PnP motion chain per agent on **every frame**, zero external motion or IMU, local axes fixed by the initial camera, arbitrary local 1.4 m vertical offset. No artificial link across a tracking reset. A reset terminates the affected trajectory and declares the scene unsuccessful across all arms.
- Use the 30 Hz release clock, ties co-released. Feed the production local semantic mapper on the frozen 1.5 Hz budget (frame 0, 20, 40, …). This is a full-route, multi-rate benchmark, not 30 Hz semantic inference. The E10 extraction profile runs EfficientSAM ViT-T, DINOv2-S/14 and MobileCLIP2-S2 with local tracking and no cross-robot IDs. As in that profile, the second pose guard is off, the grid is 320 m wide and no robot adapters or old maps are loaded. The room0 job called `s3e_extract.features` directly; the wrapper validates capture inventory and supplies the same roster for room1, extended by a fourth robot for Replica.
- Identical semantic outputs and odometry for all settings. A whole-view DINO, B local object index, C spatial reweighting, D projected conflict veto, E delay context until geometry passes. R = E with decoded track keys made capture-specific only inside the retrieval index (not the mapper), so the within-frame grouping, local segmentation, feature values, directory packets and all verifier rules stay the same. R removes recognition history from **search**, not all historical effects upstream. Subsequent requests and traffic may change.
- At most two peer keyframes per query per already publishing peer, no future views or backfill. E27 thresholds unchanged; see [E27](../object-guided-scene-20261217/README.md). Evaluate the union of actually requested native pairs once per scene from scratch; account per recipient. Check nominations at three truncated prefixes. C and D must nominate identically, D and E must agree on every non-traffic field. No finite-bandwidth simulation, measured radio traffic, or FPS claim.

## Judge

Seal the predictions (or log complete-trial tracking failure) on **all five scenes before reading any labels**. Check source, observation, motion and prediction hashes. The judge reports:

1. Correct retained query/peer pairs (≥1 transform within 10 cm and 5°); no exhaustive denominator. Count a confirmed link only when both constituent measurements qualify. First decisions per direction, direct pair coverage, transitive reachability, timing in replay seconds, number of wrong factors and bytes are separate. A team connected through incorrect constraints still gets a team error, explicitly distinguished from reachability through correct links.
2. All-frame ATE RMSE in metres, with a proper rotation and translation, no scale. The mean of independent agent fits measures tracking, not correct map merging. The pooled team fit uses a single rigid alignment and is unavailable if the team is disconnected. No primary trajectory score on incomplete tracks. Final post-optimization trajectories propagate the most recent optimized keyframe correction forward over intervening local poses. No interpolation or feedback into the online decisions.
3. [Published reference values](published.json), in **cm**, from [MAGS-SLAM Tables 2 & 7](https://arxiv.org/html/2605.10760v1). The extra every-fifth-frame Aria diagnostic approximates [MAGiC-SLAM’s mapping cadence](https://github.com/VladimirYugay/MAGiC-SLAM/blob/main/configs/AriaMultiagent/aria_multiagent.yaml), not a rerun. [Their agent](https://github.com/VladimirYugay/MAGiC-SLAM/blob/main/src/entities/agent.py#L140-L200) starts from reference poses; ours does not. [MAGS-SLAM](https://github.com/mags-slam/mags-slam) does not yet expose its full evaluator for a gauge, sampling and aggregation audit. No ranking claims. Query results within a room are correlated and are not independent replicates.

## Reproduction

Use the 17 Dec working tree (E27 base bc50cf2 plus earlier local research dependencies). The sealed job checks [source hashes](frozen.json). On an MPS-enabled Mac with the ROS Humble Python profile, GTSAM, cached model weights and E10 dependencies, put the two Aria rooms under `data/AriaMultiagent` and extract each Replica archive with `replica28.py` into `data/ReplicaMultiAgentPlus`. Keep scratch output local. Example from project root:

```sh
export PYTHONPATH=simulation/gazebo/probes:simulation/gazebo:crossmaps_dino_experimental
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
python3 -m unittest test_indoor_arms28 test_indoor_score28 test_replica28 test_scene_pipeline27 test_scene_backend27
python3 -u -m indoor_study28 "$STUDY"
python3 -m indoor_evaluate28 "$STUDY" --check "$STUDY/scores.json"
```

Set `STUDY` to an empty scratch folder. A rerun accepts sealed inputs; an interrupted stage must be inspected separately before restarting it. Preserve all earlier evidence; never splice model state from two sessions or overwrite predictions after opening labels. The aggregate contains scores, hashes and counts, never images, features, individual poses or credentials.
