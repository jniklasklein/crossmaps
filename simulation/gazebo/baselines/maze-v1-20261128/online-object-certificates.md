# Cross-rover object certificates on actual local entity IDs

At the final atrium meeting in run `20261128-201629-80828`, local **A E50** and **B E62** now resolve to one canonical shared ID, **`6a99d910f2c5fd99b3dc`**. These are the actual saved camera images annotated by the production shared-ID renderer, not simulated object masks. Marks are sparse because only retained measured support is replayed. No recording or source ownership was changed.

![Watering can from both rover viewpoints, with the identical shared label](atrium-can-shared-ids.jpg)

**What changed.** In simulation a second, bounded verification path can supplement the pooled entity matcher. Select up to five captures per existing source-local ID. Project measured points into the *other* RGB and depth images using the optimized capture poses. In each direction, a majority of the label’s support must match peer-assigned points, visible depth and colour; contact confined to an edge is insufficient. Compare the descriptor at the measured pixels in the capture (fall back to the saved segment descriptor on older recordings). Require a clear winner at both endpoints and two pairs sharing no captures, with a viewpoint change on at least one rover. An unaligned, stale, ambiguous, conflicting or budget-saturated case cannot create a new confirmed group. This supplements the existing reversible graph; it does not invent missing local owners or assign one ID to every pixel inside a mask.

**Paired replay.** Run both integrated backends on the identical frozen captures, estimated poses, local IDs and viewpoint-diverse memory. Only `object_rgbd_certificates` changes. The independent Gazebo judge evaluates final memberships, including named physical floor/wall instances. Furnishing counts below exclude floors/walls. These four traversals are repeats of one maze, not unseen environments or causal re-estimates of the pose graph.

| Run suffix · retained captures | Distinct correctly shared furnishings, control → new | Newly recovered | Additional wrong / unscored effective links |
| --- | --- | --- | --- |
| Nov 27 14:03 · 120 | 0 → 1 | Potting crate | 0 / 0 |
| Nov 28 16:54 · 123 | 2 → 2 | None | 0 / 0 |
| Nov 28 17:02 · 115 | 2 → 3 | Toolbox | 0 / 1 |
| Nov 28 20:16 · 102 | 1 → 3 | Watering can, reading lamp | 0 / 0 |

The matched gains were the same for freshly decided graphs and for graphs seeded from identical saved terminal decisions wherever present (no Nov 27 terminal identity snapshot). No named structure or previous furnishing was lost. The latest run still contains **one inherited wrong link and one unscored link** in either arm. The 16:54 seeded control contains one inherited unscored, mixed link in both arms. No added effective witness crossed the report’s 20% second-known-target spill criterion; that is not proof of complete instance purity. Overall latest recovery is still only **3/48** jointly visible furnishings (4/65 when named physical structures are included). The underlying local ownership bottleneck is detailed in the [capture-level audit](atrium-shared-id-audit.md). In particular, B E58 mixes pot, crate and background evidence; no whole-entity link to the crate was accepted.

On these checkpoints one combined identity update took about 0.24–0.34 s vs 0.20–0.26 s for the control in one local measurement; this is **not** camera-to-match latency or end-to-end runtime. The integration preserves exclusions, current accepted competitors and pose revision handling. A false-but-consistent registration of a lookalike room is still a failure mode, not a guarantee provided by two-view colour or depth.

Reproduce the full per-arm metrics from the repository root (stdout; read-only recordings):

```sh
python simulation/gazebo/probes/score_object_certificates.py \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430 \
  simulation/gazebo/.runtime/20261128-201629-80828
```

To render the archived witnesses, specify just the last run plus `--render-pair 50 62 --image /private/tmp/atrium-observations.jpg` (new output filename). The script verifies that the *same* canonical graph ID is actually visible in both rendered JPEGs.
