# Furnished maze: instance identity and pivot localization

These are fixed-route simulation tests, not a hardware result. Do **not** feed any Gazebo pose or
instance ID to mapping. The evaluator samples the actual source IDs, displayed groups and optical
ground truth together on the first completed poll. Rover sessions and maps start empty on each run.

## Live route result

For the separate paired replay of source-local walls and their confirmed
cross-rover camera IDs, see the [wall instance and pixel audit](wall-faces.md).

For the later fresh drive and same-capture ablation, see the
[terminal identity scores](furnishing-live-validation.md) and
[rendezvous refinement, crate/can camera evidence, and neighboring-pot audit](rendezvous-registration-v1.md).

The [local segmentation and shared-ID comparison](local-segmentation.md)
uses those corrected poses as its **control**. It scores the final confirmed
IDs, including the floor and all three individual pots, on two recordings.

Same physical course, route, renderer and noise seed; **different retained captures** (123 vs 115)
and multiple estimator changes, so this is an end-to-end comparison, not a single-factor ablation.
A visible object-view is one modeled object in one retained image.

| Terminal measure | Nov 28 control | Nov 28 treatment |
| --- | ---: | ---: |
| Visible object-views with a qualifying local segment | 199/802 (24.8%) | 317/693 (45.7%) |
| Visible object-views with a local entity ID | 95/802 (11.8%) | 176/693 (25.4%) |
| Pooled local same-ID precision / same-object association recall | 96.2% / 11.8% | 90.8% / 18.7% |
| Jointly visible distinct objects with a qualifying local entity on **each** rover | 7/48 | 12/48 |
| Distinct jointly visible objects correctly linked | 3/48 | 2/48 |
| Wrong / structure-only / unscorable effective links | 0 / 1 / 1 | 0 / 1 / 0 |
| B right-turn yaw RMSE | 2.47° (12 intervals) | 0.30° (11 intervals) |
| A / B local first-pose-anchored position RMSE | 7.25 / 1.24 cm | 2.89 / 7.24 cm |
| Cross-rover relative translation / rotation RMSE | 5.75 cm / 3.06° | 7.23 cm / 0.51° |
| Accepted cross-rover pose constraints inside 10 cm / 5° | 31/31 | 21/21 |

The new run linked the electric motor and potting crate. The control linked the motor,
a reservoir and the watering can. The separate structure-only link earns no object credit;
neither run had enough accepted links to establish a reliable precision rate. In particular,
more good individual masks **did not** mean better collaborative object recall. A separate
shadow test of promoting persistent unassigned surfaces found that several nearby books
could become one identity, while a single reservoir could produce three. That rule stays
out of production. The next identity experiment should keep competing part-to-object
hypotheses, score instance boundaries and duplicate nodes, and test a different object layout.

The yaw improvement is not explained by a slip-free treatment run: the encoder at the pump
was ~21° wrong but the laser estimate stayed within 0.2°. B nevertheless accumulated XY
error on this run. A useful next positioning ablation holds straight-line scan spacing
fixed and varies only pivot scan admission, across several seeds.

## Controlled replays

- **Fresh maze with measured object tracks:** [Live results vs. fixed-capture
  comparisons, including errors and limits](furnishing-live-validation.md).
- **Can a visible object get a real source ID without merging its neighbors?** The
  [mask-track experiment with camera evidence](source-mask-tracks.md) scores the
  repeated crate, can and pot masks in the final atrium against Gazebo, including
  which objects actually gained the same shared ID across rovers.
- **Why did the atrium cameras share only the floor?** The [source-label audit](atrium-shared-id-audit.md)
  distinguishes appearance mismatches from mixed local owners. The [paired results and
  camera evidence](online-object-certificates.md) show which furnishings actually gained
  a common ID after bidirectional RGB-D verification, including wrong and unscored links.
- **Do local part merges improve the shared map?** On identical captures, fresh DINO-only,
  geometry-only and guarded matchers recovered no additional confirmed shared objects.
  DINO found parts of actual cargo cases, but also merged two neighboring reservoirs.
  [Per-run source ID and shared-link comparisons](part-group-replay/README.md) separate
  correct proposals, confirmed links, and mixed or structural supports.
- **Mask proposals.** On four predefined phase-midpoint frames from each rover in the Nov 27 trial,
  additional image-guided prompts increased one-to-one object-mask matches at IoU ≥ 0.50 from
  45/90 to 64/90. In the independently captured Nov 28 control, the same procedure gave 46/90
  to 66/90. These are object-views, not unique objects, local IDs, or verified shared entities.
  The two starts did not improve. See [mask definitions and per-robot results](../../EVALUATION.md).
- **Local membership.** Instead of losing all pre-birth observations, an earlier segment may
  inherit a later explicit ID from the *same source session and segment*. This requires a later
  witness within 20 s, matching appearance, a majority of nearby measured 3-D points in both
  directions, and no competing explicit IDs. No historical frame is overwritten. On the Nov 28
  control, this change alone increased visible object-views with an ID from 95/802 to 118/802.
  Correct same-object associations rose from 151/1,284 to 246/1,284; precision changed from
  151/157 to 246/259. Those pairs are correlated observations, not 1,284 independent experiments.
- **Across rovers.** Fine-scale geometric and appearance evidence must come from actual pairs
  of captures. Multiple different viewpoints not supporting the same match do not corroborate it.
  In a fixed Nov 27 checkpoint this suppressed the table/bookcase error and retained the crate.
  In a second checkpoint it also lost a genuine reservoir link. See the
  [shared-link and missed-ID audit](../../probes/ENTITY_EVALUATION.md) for the tradeoff.
- **Right turns.** The previous B error was largely wheel slip followed by delayed scan
  correction during an in-place pivot. An independent ROS replay of a known 20° wheel error
  left 20° error with the old scan trigger and less than 0.01° with the new trigger.
  [Reproduce the experiment](../../MAZE.md#pivot-accuracy-of-the-local-scan-slam-baseline).

## Reproduce or inspect an experiment

Open `simulation/gazebo/start-benchmark.command` for the live route and dashboard. After parking,
**Simulation evaluation → Do the mapped entities represent real objects?** distinguishes local
coverage, local association, and actual shared links. The machine-readable report is
`evidence/entity-evaluation.json` in that recording. The report travels with the recording;
removing or rebuilding its evidence also removes the score. Stop only the simulated stack with
`simulation/gazebo/stop-simulation.command`.

From the repository root, with the simulation Python environment:

```sh
python simulation/gazebo/probes/replay_membership.py simulation/gazebo/.runtime/20261128-165411-52512
python simulation/gazebo/compare_trials.py \
  crossmaps_dino_experimental/.runtime/collaboration/benchmark-20261128-165411-52512 \
  crossmaps_dino_experimental/.runtime/collaboration/benchmark-20261128-170245-54430
```
