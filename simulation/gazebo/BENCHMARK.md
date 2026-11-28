# Twin rooms: a baseline for cross-rover place recognition

**Start this stress test:** double-click [start-twin-rooms.command](start-twin-rooms.command).
The primary [benchmark launcher](start-benchmark.command) now opens the [maze course](MAZE.md).
**Stop:** double-click [stop-simulation.command](stop-simulation.command) or
press Ctrl-C in the launcher terminal. On startup, Gazebo and the
[local dashboard](http://127.0.0.1:8767) open automatically. The **Ground-truth
evaluation → Twin-room benchmark** panel follows the trial. On normal
completion the simulated rovers park; the interactive dashboard stays open
until stopped. The stop script requests shutdown of this checkout's simulator
owner; it does not kill processes by name, close Safari, contact the physical
rovers, or clear recordings. It also works with the regular simulator and Nav2
launchers started with this version.

## What the trial tests

Each rover starts inside its own furnished suite, facing the equivalent wall.
The suites are translated copies 9 m apart. A screen occludes the doorway.
The Finder launcher's default is **text-and-paint**: one sign reads
**ARCHIVE / COLLECTIONS**, the other **BIO LAB / SPECIMENS**, and the rooms
have visibly different wall paint. Furniture, sign design and floor stay the
same. The original **distinct** condition instead varies sign styling,
furniture accents and binder finishes without repainting the main walls.
The lettering is printed
on flat textures. The experiment changes neither depth geometry nor the path
to make the visual condition easier. These are visual/semantic cues; a correct
match does not prove that the model read the text.

**Starting views in the default condition** (actual 960 × 540 Gazebo RGB
frames, not illustrations). The Archive retains neutral plaster; the Bio Lab
has teal plaster. Paint is baked into the original plaster photograph so its
surface detail, UV mapping and normal map stay the same.

| Rover A · Archive | Rover B · Bio Lab |
| --- | --- |
| ![Archive sign, neutral plaster and oak cabinets](baselines/twin-rooms-v1-20261124/archive-start.jpg) | ![Bio Lab sign, teal plaster and the same oak cabinets](baselines/twin-rooms-v1-20261124/biolab-start.jpg) |

| Stage in the 18 × 12 m suite | Expected evidence |
| --- | --- |
| Hold inside the separate rooms (35 sim s) | Deliberately confusing negative pair. A nomination is permissible; a transform placing the two rooms on top of one another is wrong. |
| Exit via the two screened doors | Transit can reveal partial views. Whole-trial scoring stays active. |
| Stop at adjacent viewpoints in the shared gallery (35 sim s) | Both cameras see the same FORUM exhibit. Score time to a proposed, verified and correctly accepted constraint. |
| Separate, then return to a second viewpoint (35 sim s) | Test reacquisition, including matches to the earlier rendezvous. |

Each rover follows approximately 23.4 m of planned waypoints plus turns.
Arrival is measured, not just scheduled: both simulated bases must reach their
positions and headings before the dwell timer starts. The route driver uses
simulator feedback **only for control**, never as odometry, a TF shortcut,
a match hint, or an optimizer input. It owns motion on private localhost
domains 80/81; don't start teleop or Nav2 during a scored trial. To test Nav2
itself, use the separate navigation launcher. A stopped or failed run is not
a successful traversal.

## Compare candidate retrieval under the same conditions

| Factor | Options | What changes |
| --- | --- | --- |
| Twin-room appearance | `identical` / `text-only` / `paint-only` / `text-and-paint` | Two controlled factors: different sign wording on/off; different wall paints on/off |
| Legacy appearance | `distinct` | Original bundled appearance change; useful for replaying the initial baseline |
| Retrieval | `multicue` / `geometry` | Normal shape, appearance, DINO and CLIP cues vs the existing point-cloud shape descriptor alone |

Both arms keep the same retained-keyframe policy, diversity/backfill scheduler,
verification budget, RGB-D verifier, pose graph and acceptance rules. The
geometry arm is a **candidate-retrieval ablation**, not ICP-only SLAM and not
a speed benchmark for a system with neural inference removed. A fair
comparison to a different published SLAM system requires running that system.

Run one arm headlessly from the repo root. Each invocation starts a fresh
recording and stops the complete simulator stack when the route ends:

```sh
./simulation/gazebo/start.command --benchmark --no-gui --exit-after-route \
  --appearance distinct --retrieval-mode geometry --sensor-profile clean --noise-seed 2026
```

For a factorial experiment, run both retrieval modes on the four visual
conditions. This example runs sequentially, alternating retrieval-mode order:

```sh
(
  set -e
  for condition in identical:multicue identical:geometry text-only:geometry text-only:multicue \
                   paint-only:multicue paint-only:geometry text-and-paint:geometry text-and-paint:multicue; do
    ./simulation/gazebo/start.command --benchmark --no-gui --exit-after-route \
      --appearance "${condition%:*}" --retrieval-mode "${condition#*:}" \
      --sensor-profile clean --noise-seed 2026
  done
)
```

Compare **text-and-paint vs text-only** to isolate wall paint. Compare
**text-and-paint vs paint-only** to isolate printed lettering with paint
already present; this tests sensitivity to the letters' pixels, not language
understanding. **Identical** gives the neither-cue control. Keep the legacy
`distinct` arm separate from those four.
Change **one** factor at a time when interpreting a contrast.
Repeat with paired seeds and interleave run order to reduce warm-cache and
thermal effects. Use the same machine, camera resolution, model weights,
software environment, rendering mode and load for timing. The Gazebo and
sensor-noise seeds are set, and inputs and routes are versioned; real-time
ROS delivery, inference scheduling, physics and retained-frame selection
are not guaranteed bit-for-bit identical. Don't cherry-pick successful runs.

## Read the scorecard

- **First candidate / verified / GT-correct verification / correct automatic
  constraint:** host wall seconds since both rovers arrived at that designated
  hold. A candidate is not proof of overlap, and verification is not proof of
  a correct global transform. A correct constraint must be within **0.10 m and
  5°** of the independent Gazebo transform at the two actual capture times.
- The main dwell rows require **both** captures in that hold. A separate
  return-versus-earlier-rendezvous bucket scores revisits. Dwell is a controlled
  visibility opportunity, **not** an exact first-visible-pixel oracle. Sim-time
  capture offsets in the JSON are not wall-clock decision latencies. The row
  identifies where the **images** came from: the verifier or graph can decide
  after the rovers have left the room. Only the end of the trial cuts off all
  subsequent decisions.
- **Receipt → proposal p50/p95:** from laptop receipt of the later input to
  actual first nomination of that pair, including scheduling and inference.
  These timings are conditional on a pair being proposed. Compare sample
  counts as well as delays. Do not average missing detections as zero.
- The scheduler also nominates recent and exploratory pairs. Especially in a
  small pool, a fast nomination is not evidence that signage distinguished
  the rooms. Compare the content scores and correctness outcomes separately.
- **Descriptor score separation (AUROC):** after a clean completion the
  dashboard compares both scoring formulas on exactly the same retained
  cross-rover pairs, including pairs the online scheduler never nominated.
  Negatives are the separate twin rooms; positives are captures from the
  same gallery hold. A score of 1 means every positive outranked every
  negative; 0 means the reverse; ties count half. Sampling is deterministic
  and bounded. The JSON records the pair counts, unavailable descriptors and
  scores per class. This tests pooled score separation, not per-query rank or
  general loop-closure recall. Repeated parked captures are correlated.
- First nomination measures **responsiveness**, not whether the system distinguished
  the signs: with only a few retained captures, top-k and recent/exploration
  candidates can include nearly every available frame. Check ground-truth
  correctness and wrong automatic constraints separately.
- Whole-trial counts include pre-dwell and transit pairs, which the dwell rows
  intentionally exclude. **Wrong automatic constraints** counts distinct
  accepted frame pairs outside tolerance, not distinct room merges. Check
  the **confirmed relative pose** and graph metrics to see their map impact.
- **No detection**, **no eligible captures**, **missing truth**, **interrupted
  route** and **telemetry overflow** are different outcomes. Inspect capture
  counts, truth coverage, completion and protocol warnings. Don't click
  acceptance/anchor controls or rebuild a map during a baseline run.

## Save and compare runs

The launcher prints the CrossMaps recording directory. Each recording contains
a bounded `evidence/evaluation.json` with timings, counts, tolerance and
association coverage. Event scoring uses the route's terminal decision time.
The surrounding pose, closure and coverage metrics freeze at the first
evaluation poll observing the terminal state, not at an exact solver iteration.
Leaving the interactive dashboard open does not improve the saved score.
The simulator diagnostics under
`simulation/gazebo/.runtime/<trial>/` contain `experiment.json`, the generated
scene, config, and the final `route.json`. A protocol fingerprint covers the
route, geometry, calibration and sensor settings; a separate source fingerprint
distinguishes uncommitted code too. Fingerprints are not a substitute for
preserving the code, model weights and environment used for an experiment.

```sh
python3 simulation/gazebo/compare_trials.py RUN_DIRECTORY_A RUN_DIRECTORY_B
python3 simulation/gazebo/compare_trials.py --json RUN_DIRECTORY_A RUN_DIRECTORY_B
```

To recompute descriptor separation with the **current** scoring code on
the same saved frames, use the ROS/model Python environment (NumPy required):

```sh
python3 simulation/gazebo/probes/score_separation.py RUN_DIRECTORY --json
```

The comparison reads only the recordings you name and flags mismatched
protocols. You can also pass saved evaluation JSON files without loading
images or starting Gazebo. Keep those small reports before deleting large
recordings through dashboard storage management. New runs don't reuse old maps.

## First measured baseline (24 November 2026)

One completed, headless trial per retrieval mode, both on **distinct** rooms,
seed 2026, clean sensors, 960-pixel cameras. Both runs share the same protocol
and working-tree source fingerprints, with no operator interventions, dropped
events or unscored automatic constraints. These are individual observations,
not a speed ranking or evidence of a general semantic advantage.

| Measurement | [Multi-cue](baselines/twin-rooms-v1-20261124/multicue.json) | [Geometry retrieval](baselines/twin-rooms-v1-20261124/geometry.json) |
| --- | ---: | ---: |
| GT-associated / retained keyframes | 86 / 86 | 89 / 89 |
| First shared gallery: candidate / first GT-correct verification | 11.18 / 11.64 s | 6.41 / 6.64 s |
| Return, captures from that hold: candidate / first GT-correct verification | 6.60 / 7.00 s | 6.52 / 7.17 s |
| Whole route: correct / wrong automatic constraints | 0 / 2 | 0 / 8 |
| Confirmed cross-rover translation RMSE | 9.46 m (42 pairs) | 9.74 m (45 pairs) |

Neither system accepted a wrong constraint from a pair with both captures in
the stationary separate-room hold. Both **did** accept wrong constraints
elsewhere on the route. Both later verified correct gallery matches without
promoting a correct constraint. This is a regression target for false merges
and graph recovery, not a successful shared-map traversal.

On the exact retained pairs for the [multi-cue recording](baselines/twin-rooms-v1-20261124/multicue-scores.json)
(16 alias, 20 gallery) and [geometry recording](baselines/twin-rooms-v1-20261124/geometry-scores.json)
(12 alias, 32 gallery), **both scoring formulas had AUROC 0.0**: all
separate-room pairs scored above all same-gallery pairs. These are content
scores before scheduling or geometric verification. The evidence does **not**
yet support the claim that the present semantic cues solve this ambiguity.
Compare the visual conditions across several seeds before attributing a
difference specifically to text or claiming one method is generally better.

The two small JSON files are the original end-of-batch reports, without camera
images. The source fingerprints predate the later reporting-only terminal
freeze and separation panel, and the additional isolated paint/text treatments.
Re-score or compare estimates only with their provenance intact.

### Lettering alone versus lettering with wall paint

Two exploratory **multi-cue** runs, clean sensors and seed 2026. The route
and geometry fingerprints match. Source fingerprints differ because the
paint treatment was implemented after the lettering-only run; repeat the
factorial design on one revision before using this contrast in a paper.

| Measurement | [Text only](baselines/twin-rooms-v1-20261124/text-only.json) | [Text and paint](baselines/twin-rooms-v1-20261124/text-and-paint.json) |
| --- | ---: | ---: |
| GT-associated retained keyframes | 87 / 87 | 86 / 86 |
| Separate-room pairs: proposed / checked / incorrectly accepted | 12 / 10 / 10 | 12 / 9 / 9 |
| First real gallery: candidate / GT-correct verification | 6.85 / 6.93 s | 5.90 / 6.41 s |
| Whole route: correct / wrong automatic constraints | 0 / 16 | 0 / 18 |
| Multi-cue score separation AUROC | 0.0 (12 alias, 32 shared) | 0.0 (12 alias, 28 shared) |

The paint is visible in the starting RGB frames, but in both runs **every
checked separate-room pair was incorrectly accepted**. Counts refer to
distinct frame pairs, not distinct rooms or independent trials. The current
pipeline can verify real overlap while keeping a wrong shared map.

The [follow-up shared-map audit](baselines/alias-audit-20261124/README.md)
checks recording lineage, traces the false merge, and compares offline
appearance and graph checks against an additional noisy Gazebo run.

The [ordinary-lab scorecard and reversible-merge controls](baselines/reversible-merges-20261124/README.md)
separate the short, largely stationary shared-view result from recovery of a
deliberately false merge and preservation of a correct one under occlusion.
