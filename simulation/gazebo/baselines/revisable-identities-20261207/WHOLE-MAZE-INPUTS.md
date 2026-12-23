# Reproducing the whole-maze replay inputs

Two protocols answer different questions. Do not pool them or use a short
atrium clip as the whole-maze score.

| Input | Population | What the estimator receives |
|---|---|---|
| Nov 30 full drives, runs ending in 53854 and 55392 | Every retained keyframe at the original terminal cutoff, including the time spent travelling between rendezvous | Asynchronous original 960×540 BGR, metric depth, intrinsics and scan-based local optical poses. No original masks, graph transforms or entity assignments. |
| Fresh complete camera recording, systematic bursts | First three available paired exposures in the first 1.15 seconds of **every** 15-second simulation-time bin, from the first exposure | Original sensor arrays at their original timestamps; consecutive views inside each burst and real gaps between bursts. The local pose comes from native wheel odometry. A new map is initialized once per arm, not per burst. |

Both use the independent static-visual Gazebo instance judge on a 4-pixel
stride, including physical walls and the floor. Ground-truth world poses and
instance-label rasters stay under `evaluation/`; they are not observation
fields. The simulator route conductor knows the world poses; the mapper does not.

From the repository root, rebuild the retained drives in a new scratch directory:

```sh
scratch=$(mktemp -d)
for run in 20261130-132824-53854 20261130-133838-55392; do
  python3 simulation/gazebo/probes/export_retained_maze.py \
    "simulation/gazebo/.runtime/$run" "$scratch/$run"
done
```

The exporter requires the simulator metadata, SDF/assets, independent frozen
truth and original evidence payloads on disk. Pass `--evidence DIR` if a
recording was archived. Cutoff membership chooses the frames; an incomplete
oracle fails the export, rather than silently removing hard views. Six and nine
extra evidence files respectively were **not** at the terminal cutoff and are
not imported. There were 110 (56 A, 54 B) and 97 (49 A, 48 B) terminal frames.
Not one of the 203 within-rover gaps was ≤1.25 seconds: these runs alone cannot
test frame-to-frame propagation. The per-capture SHA-256s in each manifest
bind both the source evidence file and the copied sensor arrays. The evaluator
writes its own `evaluation/receipt.json`.

To select the prespecified bursts from a completed fresh full-camera capture:

```sh
python3 simulation/gazebo/probes/sample_maze_bursts.py "$full_camera" "$scratch/bursts"
python3 simulation/gazebo/probes/sample_maze_bursts.py "$full_camera" "$scratch/bursts" --audit-only
```

Use the original capture directory (its name is the route receipt's run ID).
Both paths must be on the same filesystem; the subset hardlinks recordings,
not recompressed duplicates. Treat both sets of files as immutable. Missing,
late or partial bursts are reported; there is no replacement from the next
bin or from a photogenic room. A fresh subset has three diagnostic artifacts:

- `evaluation/sampling.json`: the actual selected timestamps, source camera gaps,
  empty/partial bins and observations on both drives and holds, including zero.
- `evaluation/rasters.json`: hashes of independently rendered label rasters.
- `evaluation/opportunities.json` (audit): all-stream vs selected bilateral
  visibility at the existing minimum area threshold (0.075% of the judge
  grid: at 960×540 and stride 4, at least 25 depth-consistent samples in
  one camera image per rover). Repeating an observation does not add another
  unique object, and the two views need not be simultaneous. These are
  **available named-instance opportunities**, not shared-ID predictions or
  all visible matter: unsupported/dynamic geometry and unknown labels are not
  artificially promoted into objects.

The native estimator replay and scorecard run separately on these fixtures.
Freezing inputs fixes capture differences between paired algorithm arms;
different source cadences/odometry still prevent a causal comparison *across*
the two protocols.

## Frozen fresh-drive coverage (7 Dec)

The [source and burst opportunity inventory](whole-camera-opportunities.json)
and [timestamp/phase receipt](whole-camera-sampling.json) are committed-sized
sidecars; neither contains images or model predictions.

| Population | Paired captures | Unique visible on A / B | Visible on both at some time | Objects / floor and walls | Visible on both at the same time at least once |
|---|---:|---:|---:|---:|---:|
| Complete fresh camera stream | 1,460 | 68 / 70 | 66 | 48 / 18 | 55 |
| Prespecified bursts | 99 | 66 / 66 | 62 | 45 / 17 | 53 |

The resource-bounded model input retains 62/66 bilateral opportunities, not
62/66 correct IDs. Lost to subsampling: the south wall, dispatch cargo cases
2 and 3, and the south filing counter. Both cameras contributed three exposures
in all 33 bins. Each of the reading nook, pump gallery, tile atrium and atrium
return holds contributed six pairs. The short service-chicane hold had none,
but its drive-in contributed twelve. The sampling receipt distinguishes
uncovered holds from missing hardware frames: the full recording had **one**
estimated missing nominal tick and a maximum paired gap of 0.666 s.

Subset manifest SHA-256:
`3aab3256fe5e34b2dc00f9854f06ebfd1b7d0ff224a39179b6fe915c24a3c143`.

## Did the pose source itself drift?

The [source pose audit](whole-maze-odometry.json) uses measured simulator poses
only after recording. Aligning each input trajectory to the world **at its
first base pose only**, the fresh wheel-odometry inputs had 2.33 m / 19.62°
translation/yaw RMSE on A and 1.24 m / 16.65° on B. In the archived scan-pose
drives, the same source-only metric was 0.033–0.072 m and 0.31–0.87° over
the four rover trajectories. These are different runs and sampling schedules,
not a controlled scan-vs-wheel ablation.

Even a perfect, fixed cross-source transform learned at the reading nook
(120.334 s) would position B's base **0.59 m** off at the pump, **3.00 m**
off at the tile atrium and **2.88 m** off on its atrium return. The ground-
truth-implied inter-source heading changed by **34.81°, 36.11° and 34.27°**,
respectively. This is measured in each input's local frame; the results are
not errors of the graph-optimized map. They show substantial inconsistency for
a fixed alignment, not that every later visual constraint was correct or that
odometry alone explains all identity losses.
