# How the two-rover mapper works today

This is the running architecture on `experimental/crossmaps-collaborative`, before the proposed tracker redesign. The laptop runs inference and map reconciliation; the robots supply independent, timestamped observations. The mapping coordinator does **not** drive either robot, alter robot TF, or feed simulator truth into the estimator. See the [fleet guide](../crossmaps_dino_experimental/COLLABORATIVE.md) for commands, and the [research plan](tracking-redesign-plan.md) for what is **not implemented** here.

## 1. From two cameras to two local maps

```mermaid
flowchart TD
    A["Physical rover A or Gazebo A"] --> AD["A: ROS domain adapter"]
    B["Physical rover B or Gazebo B"] --> BD["B: ROS domain adapter"]
    AD --> I["Timestamped RGB-D, calibration and source-local camera pose"]
    BD --> I
    I --> Q["Validate source, freshness, RGB-depth sync and capture-time pose"]
    Q --> P["Per-rover processing, one shared set of model weights on laptop"]
    P --> M["EfficientSAM ViT-T masks, dense DINOv2 and per-mask descriptors, CLIP semantics"]
    M --> G{"Fresh observation and valid integration pose?"}
    G -->|No| V["Preview or diagnostics only; no map evidence"]
    G -->|Yes| L["Back-project valid measured depth; fuse into this session's local surface map"]
    L --> E["Associate surface segments with local entity hypotheses"]
    L -->|When enabled| X["Supplemental measured RGB-D detail regions and source mask tracks"]
    E --> K["Select bounded keyframes with RGB-D, pose, intrinsics and surface evidence"]
    X --> K
    K --> S["Per-session submaps and run-scoped recording"]
```

Independent adapter processes isolate the ROS domains. On hardware, compressed DDS is primary and a compressed SSH relay is a fallback; the base simulator disables the relay. The diagram shows the successful inference path, not a guarantee that every incoming image is processed or saved. In particular, RGB can remain visible while mapping is paused. The pose guard can reject a pose or supply a validated local correction. A fresh capture from either source is still processed against **that source's** identity memory.

The local mapper already tracks surfaces. The optional [source mask tracker](../crossmaps_dino_experimental/collab_mask_tracks.py) associates independently observed, depth-verified regions with compact tracks within a session. It is **not** a neural video predictor carrying a dense mask through all intermediate RGB frames. A [retained camera-ownership image](../crossmaps_dino_experimental/collab_camera_archive.py), when enabled, is for inspection, not a new verification witness.

## 2. From keyframes to shared poses and IDs

```mermaid
flowchart TD
    K["Retained keyframes from both sessions"] --> R["Retrieve candidate frame pairs: shape, scene appearance, surface DINO and CLIP"]
    R --> V["Budgeted RGB-D geometric verification"]
    V -->|Agreeing evidence| P["Optional provisional map preview"]
    V -->|Corroborated distinct views or explicit operator acceptance| C["Active inter-rover pose constraint"]
    O["Within-rover relative poses"] --> G["Robust keyframe pose graph"]
    C --> G
    G --> W["Confirmed connected poses; update submaps and rover paths"]
    K --> H["Measured surfaces and local entity IDs"]
    W --> H
    H --> J["Propose and verify object or structural links; check competing claims"]
    J -->|Accepted and still compatible| ID["Reversible shared group; source IDs retained"]
    J -->|No sufficient evidence| U["Local, uncertain, or unassigned"]
    W --> UI["Shared 3D view and camera dashboard"]
    P -.-> UI
    ID --> UI
    U --> UI
    ID --> SG["Scene graph: identity nodes and witnessed co-observation"]
    K --> SG
    SG --> UI
```

- **Place retrieval ≠ alignment.** A high descriptor score earns a geometric check, not a transform. The verification budget can leave pairs unchecked. Verified evidence can contribute to a provisional preview before distinct viewpoints support automatic confirmation. Operator-provided anchors are another explicit route to the pose graph. Provisional geometry alone cannot establish shared entity IDs.
- **Pose constraint ≠ object link.** The pose graph optimizes connected keyframe poses from within-rover motion and accepted cross-rover geometry, with robust loop residuals. It is not jointly optimizing segment labels as pose factors. Shared pose makes it possible to test which surfaces agree. It does not merge them automatically.
- **Local ID ≠ global object.** Local entity IDs are scoped by robot and session. Accepted links must still be compatible with the alignment and other owners to form shared groups. A group can change without rewriting its source observations. Depending on the profile there are additional RGB-D certificates, held-out registered views, compact-part and structural-surface checks. Rejected, uncertain or missing matches are not shared IDs.
- **Measured patch ≠ semantic part.** Two rovers may corroborate a *subset* of a measured surface without having identical mask boundaries or proving a whole-object match. The graph exports these patch correspondences separately. Its witnessed `co_observed` edges do not assert `part_of`, contact, or containment. The live shared-ID count measures confirmed groups, not ground-truth accuracy.
- **Presentation ≠ revision.** The camera can display the original local IDs or overlay currently confirmed shared IDs. Text heatmaps and entity-only CLIP queries are read-only. Source sessions, revision and capture time matter: a route-end graph is not what the robot knew earlier.

## 3. Which mode are you looking at?

| Mode | Entry / configuration | What differs |
|---|---|---|
| Physical fleet | [Fleet CLI](../crossmaps_dino_experimental/crossmaps_collaborative.py), [two-rover profile](../crossmaps_dino_experimental/config/collaborative_two_rovers.json) | Rover domains 0/1, coordinator 42, dashboard 8766. New runs default to automatic alignment. One shared EfficientSAM / DINOv2 ViT-S/14 / MobileCLIP2-S2 model set. |
| Gazebo fleet | [Simulator launcher](../simulation/gazebo/run.py), [base profile](../crossmaps_dino_experimental/config/collaborative_gazebo.json) | Isolated domains 80/81/82, simulated time, dashboard 8767. Optional manual driving or Nav2 is separate from the scripted benchmark. |
| Finder maze benchmark | [Finder command](../simulation/gazebo/start-benchmark.command), [effective-profile builder](../simulation/gazebo/benchmark_manifest.py) | The launcher overlays the base JSON. The maze enables structural and compact-object paths, boundary/identity repairs and rendezvous refinement. The Finder preset also requests perspective checks, witness search, scene-entity replay and boundary evaluation. Do not extrapolate these settings to physical runs. |
| Standalone v2 | [Standalone instructions](../README.md#run-standalone-crossmaps-v2-and-its-dashboard) | A different node/dashboard (8765), different defaults and graph export; not a third fleet process. |

**Ground-truth boundary:** in simulation the route and model geometry supply an independent evaluator. It associates predictions to simulated poses and object instances for scoring. The estimator consumes sensor observations and estimated poses, **not** Gazebo entity names, IDs, boundaries or true robot poses. Probes that explicitly use oracle inputs are diagnostics only. A recorded online decision, a chronological replay, and a retrospective route-end reconstruction are different experiments. Opening a saved dashboard checkpoint is not rerunning inference on a dense camera video.

**Where to read the code:** [adapter and transport](../crossmaps_dino_experimental/collab_transport.py) → [shared inference / pose gate](../crossmaps_dino_experimental/collab_perception.py) → [local mapper](../crossmaps_dino_experimental/crossmaps_v2_node.py) → [keyframes, retrieval and identity decisions](../crossmaps_dino_experimental/collab_backend.py) / [pose optimization](../crossmaps_dino_experimental/collab_geometry.py) → [scene graph](../crossmaps_dino_experimental/collab_scene_graph.py) / [dashboard](../crossmaps_dino_experimental/collab_dashboard.py). Also see the [evaluation protocol and recorded failure cases](../simulation/gazebo/probes/SCENE_GRAPH_EVALUATION.md).
