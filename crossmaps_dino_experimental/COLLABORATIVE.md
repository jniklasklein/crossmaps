# CrossMaps collaborative experiment

**Text search:** In **CLIP text search**, choose a rover camera or the shared
map, then **Heatmap** or **Entities only**. This is a read-only snapshot of
measured evidence, not an object-ID decision. See [text-query scope, scores
and limits](TEXT_QUERY.md).

### Inspecting IDs as a scene graph

In **Shared world**, turn on **Scene graph** (or open the dashboard with
`?graph=1`). Gold diamonds are confirmed shared identities; blue dots
are local identities. Markers sit at the means of measured surfaces, not
ground-truth object origins. Select a dot or use the **Inspect** dropdown to
see its source IDs and captures; the display emphasizes its witnessed
co-observations. Edges do not mean contact or containment. Combined uses
only confirmed-world geometry, while each rover tab uses that session's
local coordinates. The **Local nodes too** switch does not change identity
decisions. The live counter counts distinct confirmed shared IDs, not
nodes currently on screen, patches, or ground-truth successes.

Selecting a node also shows what the **latest retained camera view** says
about its last measured patch, separately for each rover. “Direct measurement”
is an observation. “Depth still fits, ID not measured” means the depth image
agrees but the current frame did not identify this object. A nearer or farther
reading, or an inconclusive check, is not a reason to delete an object or link
two IDs. This is a read-only, on-demand check, not a live detector.

In **Shared entities → Inspect scene graph**, open or download a snapshot of
the current recording. The same read-only JSON is available at
`GET /api/scene-graph` (schema `crossmaps_scene_graph_v1`). It includes local
nodes even before the rovers have aligned. A node is an object or surface
*hypothesis*, not a claim that every segment is a distinct physical object.

- `members[].id` is the immutable robot/session/local track handle.
  `source_node_id` groups supported repeat observations within that source.
  A shared node uses the canonical ID from a currently confirmed cross-rover
  group. Keep the source handles if following a node through a merge or split.
  A graph's generation and active sessions delimit its scope; do not join
  recordings by matching local numbers, coordinates or colours.
- The maze enables `backend.scene_identity_repairs`. Local floor repairs use
  witnessed, connected floor footprints. For compact objects, separate views
  must agree on overlapping measured surfaces. A repair may extend a confirmed
  shared ID to another measurement of that surface; it does not itself prove a
  cross-rover match. Competing shared groups and explicitly removed links are
  not bridged. Source captures and the raw local-ID camera view are unchanged.
  Use `--no-scene-identity-repairs` for a native-only maze control.
- `co_observed` edges need two retained captures with direct, positive-depth
  observations of both endpoints. Each edge carries witness capture IDs.
  Occlusion, missing labels and excluded sessions are not evidence of absence.
  Co-observation says nothing about physical contact, support or containment.
  Export caps and witness sample limits appear in `coverage`.
- **Matched surface patches** is a separate list of reversible
  `same_measured_patch` relations. They link only indexed samples from the
  two source segments, not whole masks or parent entities. The inspector shows
  which captures supported a link and how often the patch was measured again.
  [Recorded stability and validation results](../simulation/gazebo/baselines/maze-v1-20261130/identity-validation.md).
- Downloaded nodes include measured surface centers and extents in meters,
  separately in each rover's session frame and, only when supported by
  confirmed capture poses, in the shared world. These describe the visible
  samples, not the full dimensions of an occluded object. Capture IDs resolve
  through the export's `captures` table (nanosecond timestamps are strings).

Completed collaborative maze runs separately score ID switches, multiple
IDs on one visible instance, shared-ID agreement, and repeated co-observations
against Gazebo. The dashboard distinguishes **actually recorded** decisions,
**prefix replay** (evidence available up to each capture), and the **route-end**
graph. A missing historical decision log is unavailable, never reconstructed
as an actual past decision. See the [scoring protocol](../simulation/gazebo/probes/SCENE_GRAPH_EVALUATION.md).

Branch: **`experimental/crossmaps-collaborative`**.

The laptop observes two independent rover ROS domains, runs one shared set of
models, maintains separate local surface/entity memories, and builds a shared
map from verified or explicitly supplied relationships. The existing single-rover
v2 entry points remain available; they are not needed alongside this server.

This is an experimental mapping system, not a robot localization replacement.
It never publishes movement commands or changes either rover's TF tree.

## Start with the two rovers

On each rover, start its existing camera, depth, calibration, odometry and TF
publishers as usual. Rover A must use ROS domain **0**, and rover B domain **1**.
The Jetsons' normal SLAM launch includes sensor recovery. For a stalled feed,
use the [rover-side health check](rover_recovery/README.md) before restarting
SLAM; it distinguishes a live publisher from a sensor actually producing data.
For a rotating map with fresh sensors, see the [odometry patch and parked/turn
checks](rover_odometry/README.md). The diagnostic RF2O heading is not the
authoritative mapping pose on a rover with that patch enabled.
The laptop must be able to discover both domains over the network. Use the
existing ROS/model environment on the laptop:

```sh
conda activate ros_humble_env
cd /Users/niklasklein/Documents/Projekte/HPI/crossmaps-ws
python3 crossmaps_dino_experimental/crossmaps_collaborative.py --check
python3 crossmaps_dino_experimental/crossmaps_collaborative.py
```

The ordinary live command checks access to each configured camera relay at
startup. On this Mac it tries SSH keys first, then the Keychain entry for
that exact rover login. No special flag is needed for normal restarts.
New live runs start with **automatic alignment** enabled. To collect proposals
without accepting them automatically, add `--shadow-mode` to the live command.
Resuming or replaying a checkpoint preserves its saved mode.
For a new Mac or a changed password, run once:

```sh
python3 crossmaps_dino_experimental/crossmaps_collaborative.py --setup-relay-auth
```

Setup verifies SSH and access to the existing SLAM container before storing
the password. Entries are local generic passwords under
`org.crossmaps.collaborative.camera-relay.v1` in Keychain Access; remove them
there to forget the credentials. Password authentication requires `sshpass`
on the laptop. No password goes into command arguments, the repo, or recordings.
An interactive start without a saved credential prompts for this launch only;
`--prompt-relay-password` explicitly requests the old shared-password prompt.
First verify each Jetson's host key using your normal SSH setup; CrossMaps
refuses unknown or changed keys. An unreachable rover does not block the other.

Open **http://127.0.0.1:8766** in Safari or another WebGL-capable browser.
The dashboard is built into that one command: **do not additionally start
`crossmaps_dashboard.py` or two `crossmaps_v2_node.py` processes.** Stop any old
local perception runs first to avoid unnecessary duplicate GPU work. The rover
publishers stay running.

The server explicitly selects each domain in its own ROS context; exporting
one `ROS_DOMAIN_ID` in the laptop terminal is not how the two sources are
selected. The central diagnostic ROS domain defaults to **42**, separate from
both inputs. These values are configurable.

`--check` validates configuration, the main Python dependencies and the eSAM
checkpoint path. It does **not** connect to the rovers, validate live TF or
camera calibration, initialize every neural model, or guarantee that uncached
model weights are available. Initial model loading may take time.

### First experiment

1. Confirm both rover cards receive fresh RGB and processed observations. Check
   the actual RGB scenes and depth registration before trusting geometry.
2. Inspect **Rover A** and **Rover B** separately in the spatial viewer. Combined
   excludes submaps without a confirmed or explicitly labeled provisional pose.
   The first observed source session
   defines the shared coordinate reference; no GPS/global origin is implied.
3. Point both cameras at a common textured scene with details at several depths.
   With **Shadow mode off**, leave both parked for the first trial. Several
   strong, agreeing RGB-D matches from different captures can place the second
   rover's points in Combined as **provisional**. Do not click *Accept verified
   constraint*: that is a manual confirmation, not a requirement for preview.
4. To confirm automatically, leave one rover in place and move the other about
   20–30 cm while keeping the same details visible, then pause. Check that
   **Shared evidence saved** advances and a new keyframe is verified. An agreeing
   transform from a genuinely different measured viewpoint can now activate a
   pose-graph constraint. If you only want to collect proposals, turn **Shadow
   mode on**; neither provisional placement nor automatic confirmation is enabled.
5. Alternatively, use **Supply a measured anchor** for the known-alignment
   baseline. Enter a measured transform, not a guess from where the rover bodies
   currently appear to be. The dashboard labels it *supplied*, not automatically
   recognized. Undo removes that constraint while retaining source observations.
6. Inspect shared-entity proposals only after alignment is credible. Their
   membership remains reversible; source segment/entity IDs are not overwritten.

Turning Shadow mode off allows eligible retained evidence to produce a preview;
it does not manually accept old loop constraints. Existing eligible entity links
can activate when the coordinator re-evaluates them. Local mapping and camera
previews run in either mode.

## Configuration

The default file is
[`config/collaborative_two_rovers.json`](config/collaborative_two_rovers.json).
Use a separate JSON file with `--config path/to/config.json` for a different
setup. Missing settings inherit validated defaults from `collab_config.py`.

| Setting | Default / meaning |
| --- | --- |
| `robots[].id` | `rover_a`, `rover_b`; stable source names, independent of domain numbers |
| `robots[].domain` | `0`, `1`; each adapter has an isolated ROS context and TF buffer |
| `central_domain` | `42`; publishes `/crossmaps/collaboration/state` diagnostics |
| `dashboard` | Loopback `127.0.0.1:8766`; override the port with `--port` |
| `robots[].local_frame` | `odom`; the source-local frame used for timestamped camera poses |
| `robots[].base_frame` | `base_footprint`; body origin and +X forward direction for the rover marker, from the mount transform at capture time. Not required to integrate a frame. |
| `robots[].rgb_topic` | `/oak/rgb/image_rect/compressed` |
| `robots[].depth_topic` | `/oak/stereo/image_raw/compressedDepth` |
| `robots[].camera_info_topic` | `/oak/rgb/camera_info` |
| `robots[].depth_camera_info_topic` | `/oak/stereo/camera_info` |
| `robots[].depth_registration` | `auto`; see the calibration requirements below |
| `robots[].camera_relay` | The supplied two-Jetson profile uses `mode: auto`, the rover's `ssh_host`, `max_hz: 1.5`, and `image_stride: 4` on fallback only. Custom profiles default to `off`; `always` starts with the relay. Credentials do not belong in JSON. |
| `input.max_hz` | `2.0` prepared input packets/s per source; not a promised inference rate |
| `input.max_age_s` | `2.0`; reject stale camera frames at receipt; also bound the queue time after a measured pose is ready for inference |
| `input.tf_wait_budget_s` | `6.0`; a camera pair fresh at receipt may wait this long for its exact timestamped pose. This does not permit stale camera input or substitution of a newer pose. |
| `input.sync_slop_s` | `0.08`; maximum paired RGB/depth timestamp skew |
| `backend.shadow_mode` | `false` for new live runs; `true` opts into review. Geometric verification and corroboration are still required in automatic mode. |
| `backend.provisional_enabled` | `true`; permit a tentative display pose when shadow is off. Set false for a confirmed-only policy. **Show provisional** is a separate display filter. |
| `backend.stationary_bootstrap_keyframes` | `6`; time-spaced captures per nearby pose/calibration/model region for initial matching. Subsequent near-identical parked captures do not consume retained evidence. |
| `storage.max_total_bytes` | `4294967296` (4 GiB); aggregate recording admission budget, including measured legacy recording bytes. Not a whole-disk quota. |
| `storage.min_free_bytes` | `1073741824` (1 GiB); free-disk reserve required before retaining more evidence. |
| `storage.max_runs` | `10`; managed-recording count limit for new evidence admission. Nothing is automatically deleted to meet it. |
| `pose_guard.enabled` | `true`; pauses integration on a supported pose contradiction |
| `pose_guard.rgbd_recovery` | `true`; allows a local mapping pose to be recovered from a previously observed RGB-D view after repeated geometric and image agreement |
| `perception.parameters` | Shared v2 model/processing defaults; robot-specific non-model settings can use `robots[].parameters` |

### CLIP encoder trial

The shipped two-rover profile uses **MobileCLIP2-S2 / dfndr2b** in place of
OpenAI ViT-L/14. Both rovers share one image and text encoder on the laptop.
eSAM ViT-T, DINOv2 ViT-S/14, one context crop per mask, and the geometric
verification and identity thresholds have not changed. The standalone v2 node
and older configs that do not specify a CLIP encoder keep the baseline.

Run the normal launch for the trial, or append `--clip-preset vit-l-14` for the
baseline. Add `--check` to print the selected model and weight tag without
downloading weights. Switch encoders **only on a fresh run**: the new 512-D
descriptors and the previous 768-D descriptors are not interchangeable. Resume
and replay keep the recording's model settings; neither migrates old embeddings.

Use OpenCLIP ≥3.2 with timm FastViT support (tested: 3.2.0 / 1.0.24). The loader
uses the registered tokenizer and evaluation transform and fuses the FastViT
branches once before inference. On a new laptop, pre-cache the ~398 MB
[OpenCLIP weights](https://huggingface.co/timm/MobileCLIP2-S2-OpenCLIP)
while online so the rover LAN does not need internet:

```sh
python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download('timm/MobileCLIP2-S2-OpenCLIP', 'open_clip_model.safetensors')"
```

Once cached, prefix the live command with `HF_HUB_OFFLINE=1` on the rover LAN
to skip Hugging Face network checks entirely. Keep the usual local DINO/eSAM
weights available as before.

The weights are under [Apple's noncommercial research license](https://github.com/apple-aiml-research/ml-mobileclip/blob/main/LICENSE_MODELS).
Published zero-shot benchmarks are not rover-mask ground truth. When comparing
runs, look at query ranking and false cross-rover entity links as well as CLIP
inference time; a cosine threshold calibrated on ViT-L/14 need not transfer.

Offline trial on the project MacBook (PyTorch 2.10, MPS, FP32): 64 identical RGB
boxes projected from retained surfaces in 16 two-rover keyframes. These are crop
proxies, not the original eSAM masks. Timings are median batch times over 10
synchronized iterations after 3 warmups, including resize, encode, normalize
and return to CPU. They exclude eSAM, DINO, geometry and networking.

| Measurement | Existing ViT-L/14 | MobileCLIP2-S2 |
| --- | ---: | ---: |
| One crop | 167 ms | 14 ms |
| Eight crops | 306 ms | 56 ms |
| Model parameter storage (both towers) | 1,631 MiB | 378 MiB |
| Peak process RSS including model load (not GPU memory) | 3,617 MiB | 1,185 MiB |
| Retrieved same recorded local surface ID in another frame | 57/60 | 57/60 |

The ID check uses each rover's existing track IDs, not independent labels; it
does not test text relevance or prove that two rovers will agree on an object.
The baseline uses the historical `ViT-L-14/openai` invocation unchanged,
including OpenCLIP's QuickGELU configuration warning. To repeat with cached
weights and any completed local recording, from the repository root:

```sh
python3 crossmaps_dino_experimental/benchmark_clip.py \
  crossmaps_dino_experimental/.runtime/collaboration/RUN_ID --device mps
```

### Timestamp and calibration requirements

- Keep laptop and rover clocks synchronized. The adapter checks a paired
  depth frame's age on arrival and tracks time spent waiting for TF separately.
  Network delivery and sensor buffering also contribute to age on arrival.
- RGB/depth pairs and TF must use a consistent clock. TF is looked up at the
  observation timestamp. The adapter waits briefly for valid data; it does not
  substitute an arbitrary latest transform.
- RGB must be rectified with matching `CameraInfo`. Image and calibration frame
  IDs must agree.
- `depth_registration: "auto"` uses same-optical-frame depth only when its pixel
  grid matches RGB. Different optical frames require depth calibration and a
  valid depth-to-RGB extrinsic; depth is geometrically projected with a
  nearest-surface z-buffer. **Depth is not resized to fake registration.**
- `"project"` explicitly requests calibrated reprojection. `"registered"`
  explicitly trusts that the supplied depth already uses the RGB pixel grid;
  choose it only after confirming the camera driver's actual output convention.
- A source clock reset creates a new source session. Old segment IDs are not
  silently reused as identities from a new run.

For diagnosis from the ROS environment, inspect each domain independently, e.g.
`ROS_DOMAIN_ID=0 ros2 topic list` and `ROS_DOMAIN_ID=1 ros2 topic list`. These
commands inspect discovery only; seeing topic names does not prove advancing
frames, valid depth, or image-time TF.

## What runs where

```text
Rover A / domain 0 → input adapter A + TF buffer ─┐
                                                ├→ fair latest-frame scheduler
Rover B / domain 1 → input adapter B + TF buffer ─┘             │
                                                              ▼
                                              one shared eSAM / DINO / CLIP set
                                                  │                     │
                                           A local memory        B local memory
                                                  └─────────┬───────────┘
                                                            ▼
                                      retained RGB-D keyframes + short submaps
                                                            │
                             candidate retrieval → RGB-D verification → pose graph
                                                            │
                               source-owned evidence + reversible identity links
                                                            ▼
                                            built-in collaborative dashboard
```

The input processes subscribe only to their own source domains. Topic names and
TF frame IDs may be identical on both rovers because their TF buffers never mix.
The coordinator processes sources fairly with at most one pending observation
per rover. Older pending observations are replaced instead of accumulating an
unbounded inference backlog. RGB and depth previews use the compressed camera
streams and update independently of model completion. The depth preview uses
the camera's depth grid. Mapping uses depth registered to RGB.
The laptop watches the two compressed DDS readers separately. An endpoint
restart or a stall can rebuild the affected reader and synchronization queues.
If a discovered publisher still isn't delivering advancing images after a
reader retry, `camera_relay.mode: auto` probes that rover over SSH. If local
DDS discovery never sees its publishers, it also probes after 45 seconds.
The helper runs temporarily inside the existing SLAM container; it **only
subscribes** to compressed RGB, compressedDepth, calibration, and ROS transforms. It does not
publish, install a service, or restart the camera, Docker, or SLAM. Healthy
DDS streams stay active until the first fresh relay pair; failed SSH login
does not black out a working depth stream. A relay pair can carry the rover's
own measured `odom ← RGB optical` transform at that pair's **depth timestamp**.
This avoids waiting for a second copy of the same transform over a lossy link.
The laptop checks the timestamp, frame names and rigid transform. A missing
or invalid pose does not spoil camera preview: the adapter still tries its
ordinary timestamped ROS lookup. Neither path substitutes the latest pose.

The relay sends synchronized RGB-D pairs with their original timestamps and
optical frames. A bounded 1.5-second history of compressed acquisitions lets
a slow JPEG encoder catch up with its matching depth image and calibration;
it does not relax the RGB–depth synchronization tolerance. Stride 1 preserves
the original payloads. Stride 4 sends every
fourth pixel on each axis (1280×720 becomes 320×180) with corresponding camera intrinsics; sampled depth
values keep their original units and are not blended across object edges.
The compact path uses Pillow and NumPy inside the container; it does not
depend on the Jetson's OpenCV Python bindings.
This trades image detail for timeliness on weak Wi-Fi. Only one pair can be
in transit; slow delivery cannot create an unbounded history to replay.
Late or duplicated pairs do not refresh the dashboard. The rover card shows
the active transport. If one DDS reader stalls while its sibling stays live,
the adapter starts probing SSH after 16 s. If SSH then stops delivering, the
adapter reopens DDS after 12 s while keeping the SSH worker available, rather
than forcing both through consecutive reconnect timeouts. With fresh DDS
images but at least two expired pose lookups and no pose-complete packet for
12 s, it probes for an RGB-D pair with the original capture-time transform
from the rover. A transient TF warning alone does not switch transports.
If timestamps stop **inside the container**, inspect
the [rover camera supervisor](rover_recovery/camera/README.md) instead.
One serialized inference worker shares model objects; local v2 segmentation,
ownership and entity state are separate for each source/session.

The retained unit is a pose-anchored RGB-D keyframe in a short local submap.
Retrieval uses appearance, surface descriptors and geometric summaries; the
current scene graph is not required to be correct before finding a candidate.
Verification uses distinctive mutual visual correspondences, depth-backed robust
rigid fitting, bounded ICP, spatial support and overlap checks. Appearance alone
never establishes a shared pose. Candidate transforms, supporting observations,
acceptance state and provenance remain inspectable.

ORB is the inexpensive first pass. When it cannot initialize a pose, the
verifier proposes spatially distributed mutual RootSIFT/AKAZE features and
uses calibrated depth (including two-direction PnP when depth has holes).
The verifier reserves corresponding pixels from both image grids before fitting.
An unordered pair is evaluated once in a consistent direction; looking it up
in reverse returns the inverse transform, not a second attempt to pass. The
fallback checks held-out matches and original, mutually visible depth in
both directions. ICP can veto a pose, but cannot slide the returned
pose along a wall to improve its residual at the expense of image alignment.
The dashboard distinguishes retrieval, geometric verification, provisional
placement and confirmed alignment. A second pose-supported view is still
required for automatic confirmation. The two default verification slots consider
recent views, under-tested frames/submaps, and deferred pairs, so two similar
old frames cannot monopolize the budget. During quiet periods the live worker
can revisit one untested pair at a time without new rover motion. This is not
a new observation or corroboration. Recorded-replay dashboards remain read-only.

To compare ORB with the current verifier without touching the live run:

```sh
python3 crossmaps_dino_experimental/replay_alignment.py \
  crossmaps_dino_experimental/.runtime/collaboration/RUN --selection nearest --limit 12
```

Replace `RUN` with the recorded run directory. Use `--selection checked`
to inspect previously checked pairs, or repeat `--pair SOURCE_ID:TARGET_ID`
for a fixed comparison. The replay reports failed stages, verified camera
poses in a common direction, and deliberately mismatched controls. Agreement
across stationary frames is not a physical accuracy measurement or a map merge.

All retained keyframes participate in the pose graph. Conservatively weighted
within-source odometry edges preserve temporal structure; accepted RGB-D matches
constrain the actual matched keyframe pairs, and a supplied anchor connects
submap-origin frames. Optimized keyframe poses update submap poses **and their
internal geometry**. Affected voxel clouds and entity support are rebuilt from
the original camera-frame observations; corrected positions are not recursively
fused over already corrected points.

Rejecting a cross-source constraint recomputes the graph and geometry; a
disconnected source becomes unaligned rather than being displayed at a guessed
identity transform. Source-local views use the internally corrected submap
geometry at its original local origin; Combined uses its optimized world pose.
The latest `T_world_local` diagnostic is not a promise that one rigid transform
aligns an entire deformed trajectory. Global identities require aligned
geometric support and compatible appearance. A changed alignment can suspend an
identity link without deleting the original decision or either rover's source
observations. Keyframe/submap/source-local IDs are preserved through correction.

**When does a better match change the result?**

- **Provisional map pose (display only):** with shadow off, three strong verified
  RGB-D pairs can place one unaligned session directly against a confirmed
  session. All three must use different captures on **both** rovers, and every
  pair of transforms must agree within 10 cm and 4° (or the configured
  transform-agreement thresholds if tighter). The registration must have
  ≥ 24 inliers, ≤ 6 cm RMSE, ≥ 35% overlap in both directions, and spatially
  distributed image matches. The preview uses a representative measured
  transform, never the most similar-looking image by itself.
  A rival cluster, contradictory evidence from a changed viewpoint, a rejected
  transform or loss of recent support can withhold the preview. Turning shadow
  on hides it. In Combined, tentative points are amber-edged diamonds;
  **zero active constraints** is expected while this is all that is available.
  Provisional placement never modifies the pose graph, source maps, or identity
  evidence. No tentative pose can be used to place a third rover.
- **Confirmed map pose:** by default, automatic acceptance needs two geometrically verified pairs
  whose relative transforms agree within 18 cm and 7°. At least one rover must
  contribute a genuinely different view between pairs: 12 cm translation **or** 6°
  rotation, **and** a change in the brightness-normalized image. Additional accepted
  constraints refine the joint keyframe solution; a higher retrieval score by itself
  does not replace an accepted constraint. This never updates either robot's TF.
- **Revising a confirmed automatic pose:** each new verified measurement can
  also support a rival placement, even when it disagrees with the current map.
  Repeated images at one site are not independent votes: both captures must
  differ, and at least one rover must translate 45 cm between witnesses.
  Two independent contrary witnesses can withdraw a weak automatic alignment.
  A replacement needs a group of at least three independent witnesses, a lead
  of two over rival explanations, and **then** an independent match on newly
  captured frames from both rovers that agrees with its prediction. Delayed
  verification of old captures cannot confirm it. While unresolved, the pair
  supplies neither confirmed nor preview placement. The history under
  **Combined** explains the decision; independent graph paths and operator
  pins are protected, and shadow mode makes no automatic changes.
  [Recovery and stability results](../simulation/gazebo/baselines/reversible-merges-20261124/README.md)
  distinguish a successful correction from simply remaining unaligned.
- **Object identity:** once aligned, the default proposal gates include DINO cosine
  ≥ 0.80, CLIP cosine ≥ 0.50 when available, and ≥ 25% measured overlap in
  **each** direction (points within 12 cm). Automatic acceptance needs distinct
  views of the entity on **each** rover, among its latest five contributing
  keyframes, and shadow mode off. New retained evidence can update a proposal or
  suspend an incompatible link. A conflicting higher scorer does not automatically
  evict the original identity; local objects and their original observations survive.

### Dashboard interpretation

- **Rover cards:** camera/processed-observation ages, **Shared evidence saved**
  age, mean completed cycle time, keyframe/submap counts, source domain/session
  and pose status. Shared evidence age advances only for a new retained
  keyframe; it can grow normally while a parked rover processes duplicate views.
  Local semantic fusion is separate and is reported in the card/diagnostics.
- **Spatial view:** Combined or one rover's local frame; source coloring or
  measured RGB; orbit, pan, zoom, top view, fit and expansion. A provisional
  placement in Combined is a visual prediction, not permission to fuse objects.
  Submaps with no eligible placement are absent from Combined but available in
  their source view.
- **Rover markers and trails:** each arrow shows the last accepted position and
  forward direction, not a teleoperation or navigation pose. Use the map
  controls to hide markers or trails. Rejected poses do not move the arrow;
  breaks in tracking are not drawn as motion. Provisional overlays follow the
  same visibility rule as the point cloud. If body TF was unavailable, the
  camera position and optical forward axis are shown as a labeled proxy.
- **Camera cards:** select **Local entity IDs** to inspect each rover’s own
  labels, or **Shared entity IDs** on both cards to compare them. A confirmed
  cross-rover identity has the same `Shared …` label and color on both feeds.
  Gray `Local …` labels have no confirmed shared assignment; tentative
  ownership has a question mark, and unassigned evidence is marked separately.
  Unlinking updates the shared overlay without changing the local IDs or the
  capture time. Open `/?camera=shared_entity` to select this view on both cameras.
  The comparison line lists confirmed IDs actually colored in both displayed
  frames, not every ID in the map. The two frames need not be simultaneous.
  In the simulation furnishing treatment, a depth-supported part of a mixed local
  entity can obtain its own track. Only pixels supported by the confirmed track
  get its shared color; adjacent pixels do not inherit it. Local IDs are unchanged.
  RGB, SAM, segments, DINO, DINO similarity, CLIP and depth are
  also available. Images preserve their aspect ratio and can expand. A
  decoded preview is not proof that semantic inference or map integration is
  current; inspect the corresponding ages/status.
- **Alignment candidates:** retrieval cues, geometric verification and transform
  details, explicit acceptance/rejection and undo for supplied anchors.
- **Shared entities:** cross-source membership, proposed links, suspended links
  and reversible identity decisions. Single-source hypotheses are not counted
  as already shared entities. Select **Compare evidence** on a link to compare the
  two original camera views, switch contributing keyframes, and see which
  acceptance condition is missing. The highlights are projected samples actually
  measured for that local entity, not filled segmentation masks. Historical
  scores are marked when they no longer describe a currently compatible pair.
- **Events / checkpoint:** coordinator events and durable evidence save. The
  HTTP command interface is loopback-only, same-origin and token-protected.

## Recordings, stopping and resuming

Each normal launch creates a new run below:

```text
crossmaps_dino_experimental/.runtime/collaboration/<UTC-time>-<unique-id>/
  config.json
  ros_logs/
  evidence/
    state.json
    frame-<evidence-id>.npz
```

The exact run path is printed at startup. These generated files are ignored by
Git and do not overwrite v2 maps. Retained keyframes and graph decisions are
checkpointed during operation. **Ctrl-C** stops only this server and its own
input adapter children; the rover publishers are left alone. It attempts a final
checkpoint. If model inference cannot finish promptly during shutdown, the last
completed checkpoint remains available; an in-flight frame is not guaranteed.

To resume retained evidence, pass the existing run directory explicitly. Its
recorded configuration is selected automatically:

```sh
python3 crossmaps_dino_experimental/crossmaps_collaborative.py \
  --run-dir crossmaps_dino_experimental/.runtime/collaboration/RUN \
  --resume
```

Replace `RUN` with the actual directory name. The new adapters create new source
sessions; resuming evidence is **not** permission to assume a restarted rover has
the same odometry origin. Re-establish alignment for those sessions. An existing
run directory is rejected without `--resume`. Run directories must remain below
the experimental collaboration runtime directory. An explicitly supplied config
cannot silently change the sources, models, central domain or input conventions
of a resumed run; use a fresh run for those changes.

### Evidence retention and storage management

The shared map retains useful observations, not every processed camera frame.
Each nearby pose/calibration/model region first keeps up to **six time-spaced
bootstrap captures** (the ordinary capture interval is eight simulation/source
seconds). These allow several separate RGB-D matches while the rovers are parked;
they do not count as independent viewpoints for confirmed alignment.

After that bootstrap, elapsed time alone does not retain a near-identical view.
The default motion thresholds (15 cm or 8°), calibration/model changes, or
meaningful RGB/depth changes can still retain new evidence. **Better observations
from the same pose are retained too:** at least five percentage points more valid
depth coverage, new depth support over at least 5% of the image beyond the union
of retained nearby views, or a substantial, broadly distributed image-detail
improvement. Quality is compared with the best retained nearby measurements,
not merely the last frame, so alternating blur/dropout/exposure does not repeatedly
earn new keyframes. These are admission heuristics, not alignment verification.

Default hard graph limits remain **256 retained keyframes across all rovers,
64 submaps and 2 GiB of compressed evidence payloads**. The exact prospective
compressed frame size is checked before graph admission. Existing graph anchors,
identity witnesses and source observations are not silently evicted to create
room. Cameras, perception and local semantic fusion may continue when shared
retention is full. The dashboard shows the limiting resource and evidence counts;
fresh local-fusion timing does not mean the shared map is still growing.

The recording manager additionally checks a **4 GiB aggregate admission budget**,
a **1 GiB free-disk reserve**, and a **ten-managed-recording limit** before retaining
more evidence. Legacy recording bytes count toward storage usage. Active runs,
open replays, unfamiliar files and unsafe paths are protected from cleanup.
There is **no automatic deletion**. Starting the program normally creates a fresh
run; old maps are not imported unless `--resume` is explicitly supplied.

Use **Storage & maps** in the dashboard to inspect usage and choose an operation:

- **Rebuild current map…** previews a permanent deletion of the current run's
  retained CrossMaps evidence, alignments, identities and paths. Confirming clears
  its local semantic maps and rebuilds from fresh camera observations; queued
  pre-rebuild observations cannot enter the new map. Loaded neural models are
  retained. Robot SLAM, Gazebo, Nav2, sensor publishers and odometry origins are
  not reset.
- **Free selected old recordings…** previews only the explicitly selected,
  inactive recordings. Confirmation permanently removes those recordings; it
  does not delete the current run or a recording open elsewhere.

Both operations require a preview followed by explicit confirmation and are
irreversible. Cancel leaves data unchanged. These bounded policies are not an
unlimited lifelong-map/archive implementation.

Diagnostic logs have a separate recent-tail policy for new launches: owned
regular `.log` files are checked once per second, with **8 MiB per file and
32 MiB per run directory** thresholds. Older diagnostic lines may be compacted;
recent output is retained and append-mode writers continue. This is not a
lossless log archive or a strict per-write filesystem quota. Evidence, world
assets, unrelated files and old unmanaged simulator directories are untouched.
The recording admission budget is **not** a bound on the entire disk, model
weights, or all historical Gazebo-generated assets.

## Try the UI without robots

```sh
python3 crossmaps_dino_experimental/crossmaps_collaborative.py --demo --check
python3 crossmaps_dino_experimental/crossmaps_collaborative.py --demo
```

The synthetic two-source demo needs NumPy/OpenCV but does not initialize ROS or
neural models and does not connect to the robots. It has the same dashboard and
evidence backend. It validates plumbing and interaction, **not live perception
accuracy**. `--duration 20` is useful for a short smoke test; `--port 8767` allows
an alternative dashboard port. Run only one coordinator per configured central
domain at a time, including demos.

### Inspect E30–36 experiments in the dashboard

**Benchmark paths** compares final estimates with ground truth in the same team frame as the [research overview](../docs/object-guided-alignment/dist/index.html#trajectory-maps). It follows the selected Aria or Replica scene, but its E28 retrieval controls are independent of the current experiment method. The explorer also contains E25 Kimera drives. Other recordings have no associated benchmark overlay. Opening it does not change the active match or feed reference poses into the replay.

Open the **Match inspector** at `http://127.0.0.1:8768/inspect` to see actual
camera pairs, registered depth, local part samples and final maps. Start the
viewer from the repository root with the E28 camera directory, the original
sealed E30 prediction directories, and a separate coordinator recording for
the ordinary dashboard at `/`:

```sh
python simulation/gazebo/probes/inspect_landmark_dashboard.py \
  --indoor "$INDOOR" --runs "$OUT" --mazes "$MZ" --replay "$RUN_DIR" --port 8768
```

See the [E30 replay instructions](../simulation/gazebo/baselines/object-guided-landmarks-20261217/README.md)
for the directory layout. This viewer checks prediction seals against the
recorded reports. The reports alone do not include camera data. The inspector
does not rerun inference or registration, change the measurements or import the
coordinator map. **Scene graph** replays the retrieval history in release
order. Only eligible second choices use the part layout (G/S and their E31–34 variants).
The inspector checks the replayed winner and total support against the saved
selection and frozen scorer. The base column removes just the object term at
that same prior, not the whole experiment's placement history. **Post-fit only**
uses the measured transform for illustration and did not select the view.

Hover or click a part to highlight its projected sample hull in both cameras
and in 3D. A white outline has no counterpart in this graph. Numbers identify
proposed pairs within this check, not shared object IDs. Solid edges compare
within-camera centre separations; dashed links join candidate counterparts.
The graph stays tied to the selected check when shown on the final map.
Use **Same query** to compare methods for the same source capture, peer and
paid check index. Switch **3D · Pair fit** to **3D · Final
map** for the trajectory after optimization. A rejected fit can still be
inspected; a disconnected team has no common world frame. Try:

- **Find in 3D** searches the selected experiment across agents, including frames outside the paid checks. Try **bed** in Replica Apart-0. Enter a phrase to focus the top result in 3D. Select another result to switch observations, or use Recenter after orbiting. Choose **Segment** for that observation’s lime samples or **Whole entity** (default) for the combined trace. Camera images stay unmarked. Where no joint pose is available, the inspector uses pair geometry, a proposal or a single local cloud. A check containing this camera opens if available, even when the retrieved part has no counterpart. The graph reflects the selected replay, not the CLIP score. The top 12 distinct agent/part results (at most one per camera capture) are cosine rankings, not detection probabilities. A missing object can still return suggestions. Requires the original cached MobileCLIP2-S2 weights, PyTorch and OpenCLIP. No downloads, prompt storage, or new experiment messages.
- **Whole entity** is also available after pinning a graph part. Try **red chair** in Aria Room 0, Graph-consistent, result B · P55. Select a colored agent to isolate it; select it again to restore the others. Expand **Part IDs** for the contributing native parts (P), display-only masks (M) and check numbers. This retrospective view follows the same agent’s full part handle over the recording and includes its same-capture group members under the selected method. It adds direct pre-fit assignments from checks used in the map, plus the peer’s co-members in those captures. It never follows a second peer hop, joins by owner number across frames, or treats a preview or a post-fit pairing as a recorded match. The numbered graph still describes just the selected check. A disconnected map or a method without layout assignments stays local. This shows evidence, not a confirmed shared object ID; it does not change the replay.
- **Graph overlay** hides the 3D nodes and edges without closing the Scene graph panel or resetting the highlighted entity. **Trails & fits** controls the paths and camera links in the final map separately. Search respects the graph setting. The Part IDs panel lists repeated assignments together by agent and part, even if the query direction changes. Several checks can reuse the same frame; neither the number of matches nor the number of checks is an identity vote count.
- With `--identities "$E36"` and the preceding controls, the [E36 replay](../simulation/gazebo/baselines/object-guided-identity-20261218/README.md) shows **confirmed shared IDs** for the selected method and recording. **Two checks** requires two distinct camera pairs; **+ Stored views** can add IDs from previously unassigned tracks. Both use final map poses. A search opens the ID of the selected track if available. Its colored points come from the supporting observations only; they need not include the current capture. **Whole entity** restores the wider hypothesis, including unconfirmed parts. IDs are local to the recording. Counts are not ground-truth correctness scores.
- **Where matches drop out · Greedy** ([E35](../simulation/gazebo/baselines/object-guided-funnel-20261217/README.md)) appears with sealed E34 inputs on positive recordings. These are fixed diagnostics for the recording, independent of method and text search. Only the maze has exhaustive native camera trials and physical instance counts.
- `/inspect?scene=Apart-0&arm=GC&check=997&graph=1` — add `--assignment "$E34"` to the E33 flags below and install SciPy ([E34 replay](../simulation/gazebo/baselines/object-guided-assignment-20261217/README.md)). N/B, HG/HD and GC/GD are greedy, Hungarian and graph-consistent replays, respectively, with deferral second. Switch the **Greedy / Hungarian / Graph** columns to hold the cameras and pose fixed, or select a part to pin it. `&preview=HG` only changes this preview, not the recorded ranking. Check 997 shows a supported replacement; 1274 a disjoint replacement. On maze `20261130-133838-55392` check 137, both alternatives match another part of the same watering can.
- `/inspect?scene=Office-2&arm=N&check=511&graph=1` — add `--parts "$PARTS" --groups "$GROUPS" --independent "$E33"` ([E33 replay](../simulation/gazebo/baselines/object-guided-independent-20261217/README.md)). **New** shows two recovered pairs; **Shared cap** explains which votes draw on one parent. I/Y use original owners; N/B use composed parents. The second method in each pair defers ambiguous fits. New and removed pairs compare the old rule on the **same cameras and pose**, even if the old method picked a different camera in the full replay. Try Apart-2 N #1207 for a disjoint pair, Aria room1 N #121 for a changed camera choice.
- `/inspect?scene=room0&arm=O&check=103&graph=1&focus=0:22` — add `--parts "$PARTS" --groups "$GROUPS"` ([E32 replay](../simulation/gazebo/baselines/object-guided-consolidation-20261217/README.md)). The query’s red chair starts pinned. Use `focus=0:10` to see the wall. **Local groups** shows the original segments and attached masks, then successive stages for this exact camera pair. Only **Method** changes the scored search. D/T group duplicates, F/L also consolidate flat surfaces, O/H also compose objects; the second letter in each pair defers ambiguous fits. Colors and parent names are per camera, not shared identities.
- `/inspect?scene=Apart-0&arm=J&check=414&graph=1` — with `--parts "$PARTS"` ([E31 replay](../simulation/gazebo/baselines/object-guided-correspondence-20261217/README.md)), use **Extra** to see additional part pairs, **Shared cap** for distributed voting weights. Offline labels require the separate verified audit export. Not audited means that exact frame/part pairing is absent; unresolved means it was tested but the reference was inadequate.
- `/inspect?scene=Apart-0&arm=G&check=414&graph=1` — the object term changes the second choice.
- `/inspect?scene=Apart-0&arm=G&check=115&graph=1` — image-only choice, post-fit overlay.
- `/inspect?scene=room0&arm=G&check=103` — Aria, same query, different second views.
- `/inspect?scene=twin_6906_moving&arm=G&check=7` — different simulated rooms; compare cache only and colour check.

### Inspect a recorded run without changing it

```sh
python3 crossmaps_dino_experimental/crossmaps_collaborative.py \
  --replay crossmaps_dino_experimental/.runtime/collaboration/RUN \
  --port 8767
```

Open `http://127.0.0.1:8767`. Replay loads the retained checkpoint and source
observations without ROS connections or model initialization. The dashboard
clearly labels it **Recorded replay**. Alignment and identity decisions can be
explored in memory; the source recording is unchanged and checkpoint/save is
disabled. The camera sliders browse retained observations independently; the
map and identities stay at the replay's end state. Camera text queries still
use the last retained capture. The sliders show RGB/depth observations, not
fresh inference or a time-stepped video reconstruction. The shared-ID replay
view marks only the recorded 3-D evidence projected onto that capture; it does
not reconstruct dense masks or use benchmark ground truth. SAM/DINO/CLIP overlay
views are not regenerated in this mode. Replay uses its recorded configuration
and can use a separate dashboard port while another run is active.
For a direct link to a particular recorded proposal, append
`/#identity/<link-id>` to the replay server address. Use the proposal's
20-character link ID, not either rover's local entity ID. Opening this link
only shows the evidence; it never accepts the proposal.

## Known limits and troubleshooting

Rover status cards keep a steady height during updates. **Diagnostics** opens
the underlying error, stage, and timing measurements without chasing a changing
message. **Shared evidence saved** measures time since a new shared-map keyframe
was retained. **Local fusion completed** in Diagnostics measures the separate
local semantic-map update; the age of the input it used is shown separately.
A growing shared-evidence age is normal for unchanged parked views after the
bootstrap, but check the evidence outcome/capacity message if useful new views
are not being retained. An occasional short TF wait with recent local updates
is normal; a growing local-fusion age despite fresh RGB needs investigation.

| Symptom | Check |
| --- | --- |
| One or both rover cards receive nothing | Domain IDs, reachable DDS discovery, active camera topics, ROS environment and network/firewall settings |
| RGB and depth visible but SAM, DINO or CLIP missing | Check pairing, calibration, depth registration and the model worker. These views require a calibrated RGB-D observation. |
| Evidence store full, but cameras/perception remain live | Inspect usage in **Storage & maps**. New shared evidence has reached a graph or recording limit; existing evidence is preserved. Rebuild the current map or explicitly remove selected inactive recordings as appropriate. |
| Frame already old on arrival | Compare sensor stamps, host clocks and delivery delay. |
| Waiting for odometry TF or inconsistent visual pose | SAM, DINO and CLIP can update from registered RGB-D. Segments and Entities retain the last mapped overlays until a frame passes pose validation. |
| Depth registration rejected | Check true optical frames, matching CameraInfo and calibrated depth-to-RGB transform; do not resize depth or guess extrinsics |
| RGB live, processed age grows | Check incoming RGB-D pairs, model initialization and inference throughput. Each feed carries its own image age. |
| B absent from Combined | With shadow off, check for several strong verified matches from separate captures that agree on one transform. Without a provisional placement, confirmed constraint, or supplied anchor, B stays in its source-local view. |
| No shared identities after an anchor | Alignment alone does not prove object identity; inspect proposals, geometry/appearance and distinct viewpoints |
| `visual_odometry_contradiction` / `pose_rejected` | Measured scene evidence disagrees with supplied odometry; integration pauses rather than smearing geometry |
| Already-running/port error | Stop the previous coordinator normally or choose a different port and nonconflicting central domain for an intentionally separate run |

When odometry disagrees with the camera, local mapping can resume if multiple
RGB-D observations register reliably to the same trusted view. The checkpoint
records both the supplied and recovered poses for those observations. Set
`pose_guard.rgbd_recovery` to `false` for the original pause-on-contradiction
behavior. In simulator **scan/map mode**, the adapter also records capture-time
`map←odom` and `odom←base` if they compose to the observed body pose. If the
map frame shifts, two fresh captures with wheel, visual pose and held-out
RGB-D agreement can preserve the original mapping coordinates without
misinterpreting that shift as body motion. This does **not** fix absolute
drift or update the robot's TF. An unobservable change can still pause
integration. Inspect the recording's `sessions.*.last_rejection_onset` and
its `capture_chain.anchor_delta` to distinguish frame correction from
odometry movement; unavailable diagnostics are marked, never filled from
latest TF or simulator truth. The guard operates on the laptop. Upstream RF2O/base heading issues
still affect the rovers' own localization. Accepted visual
constraints can correct retained keyframe poses and rebuild internal submap
geometry, but only where valid evidence constrains the trajectory. Short submaps
and optimization cannot recover missing measurements or guarantee that every
false alignment is detected. Room/building inference, lidar place recognition,
distributed model inference, navigation feedback and a general multi-hypothesis
SLAM system are not implemented by this experiment.

Automated regression tests exercise isolation, transform conventions, scheduling,
verification, reversible decisions, persistence, camera transport, HTTP security
and display behavior. A synthetic demonstration or passing tests is not a
substitute for measured two-rover trials with overlap, no overlap, repeated
objects, lighting changes, motion, reconnections and clock resets.

## Validation of this implementation

The full Python suite passed **287 tests**, including real ROS adapter tests on
isolated localhost domains **86/87**, with no connections to the physical rovers.
The collaborative dashboard passed **21 JavaScript checks**; the existing v2
dashboard checks also passed. Safari was used to inspect the rendered cameras
and map, and to apply the synthetic scene's known frame alignment in read-only
replay. Recording immutability, source separation, timestamped/delayed TF,
geometry correction/rollback, and command access controls have regression tests.

From `crossmaps_dino_experimental/`, run:

```sh
CROSSMAPS_ROS_SMOKE=1 ROS_LOCALHOST_ONLY=1 \
  ROS_LOG_DIR="$PWD/.runtime/diagnostics" \
  python3 -B -m unittest discover -s tests -q
node --test tests/test_collab*.cjs
```

The environment assignments above apply only to the test command. Do not leave
`ROS_LOCALHOST_ONLY=1` exported for a live run: it prevents network discovery of
the rovers. The actual shared neural-model pipeline's two-rover throughput and
real-scene registration quality still need the first physical trial; synthetic
timings are not estimates of eSAM/DINO/CLIP performance.
