# Cold replay: which shared IDs and poses actually recovered?

The [implementation and paper notes](ENCOUNTER-REPAIR.md) describe the method. These are paired whole-route **backend** comparisons: same chronological RGB-D, intrinsics, local poses, and native frontend masks/measurements; a new empty backend per arm. No previous map, edge, object link, simulator instance, or route phase is supplied as a prediction. The comparator refuses to pair different capture digests, retention lists, configurations, bilateral instance denominators, or local coverage.

| Cohort / independent scorecard | Stock → encounter repair (V2), judged at cutoff | Online clean / conflicting / unknown object sightings |
|---|---|---|
| [198 systematic camera captures](encounter-systematic.json), 91 retained | **0 → 17 / 62** shared physical instances. 38 had bilateral local identities in both arms. | 92 / 0 / 24 → **113 / 4 / 62**, out of 1,727 eligible sightings |
| [110 asynchronous native captures](encounter-normal.json), Nov 30 run ending in 53854 | 23 → 23 / 65. True active measurements: 23 → 40, no wrong active measurement. | 86 / 0 / 53 → **96 / 0 / 53**, out of 894 |
| [97 asynchronous native captures](encounter-normal-transfer.json), separate run ending in 55392 | 18 → 18 / 66. True active measurements: 29 → 41, no wrong active measurement. | 77 / 0 / 44 → **79 / 0 / 46**, out of 814 |

These are different drives of **one layout**; do not treat them as independent rooms or pool their percentages. In the 198-capture run, the clean objects are 14 specific books, one bookcase, one lamp and one watering can. The 4 conflicting online views concern the pump-back wall (3) and atrium bench (1); neither was a confirmed correct physical object at cutoff. Final groups are 19 agreeing / 0 judged wrong / 8 unjudgeable. Counts of group IDs, physical objects and object sightings answer different questions. Crate, adjacent pots, floor and all pump-gallery objects **remain missed** on this run. Of 45 missed, 24 did not have independently reliable local IDs on both robots; 21 did but still did not have a clean shared ID.

## Can accurate optical measurements still produce a bad map?

Yes. The initial prototype only tested a separate encounter while the first one was *still active*. On the systematic drive it was an exact no-op: the map withdrew before the second independent capture arrived. In V2 it still withdrew at 360.334 s, then reopened on new measured evidence at 375.334 s. All 16 final optical constraints and all 25 ever-active constraints were correct within 10 cm / 5°. This is measurement precision, **not trajectory accuracy**.

| Relative base pose across the same 99 paired timestamps | Stock | V2 |
|---|---:|---:|
| Available online / within 10 cm and 5° | 55 / 14 | **79 / 38** |
| Online translation RMSE / above 0.50 m | 1.87 m / 36 | **1.56 m / 36** |
| Historical paired poses after final optimization | No alignment | **99 available**; 0.90 m / 8.54° RMSE; 41 above 0.50 m |
| Final atrium-return dwell, 6 simultaneous pairs | No alignment | **6/6 within tolerance**, 2.0 cm / 0.57° online RMSE |

Online RMSE is conditional on availability. V2 added 24 good estimates, **not** a correction to the same 36 large online errors. At the end, historical starts were still about 3.09 m wrong, the pump dwell 0.65 m, and the reading-nook and atrium dwells under 2.1 cm; see all drive and dwell periods in the JSON. The asynchronous archives report *nearest retained* cross-rover camera pairs at each own capture time instead: 9.52 → 9.13 cm (56 pairs), 3.24 → 3.26 cm (49 pairs). These are not simultaneous robot-pose measures.

## Negative control: accepting a good-looking but physically impossible match

[86-capture painted twins, complete cold replay](encounter-twin.json). Looking only at the declared negative hold gives a misleading **0 of 7 frames with an active alignment** in every arm. At simulation time 38.334 s (1.434 s after leaving the hold) stock accepted a batch of 14 false edges, then grew to 18 before the first true meeting. Stationary optical pairs estimated ~3.4 mm between cameras in rooms **9 m** apart: even subtracting both guard tolerances and both camera mounts leaves over **8.21 m** of error. All 18 terminal measurements match the exact endpoints and SE(3) transforms (absolute tolerance 1e-8, invert if necessary) from the [original independently scored, all-wrong 18](../alias-audit-20261124/README.md).

V2 alone did not rescue this. Enabling the additional material contradiction veto eliminated every false publication before the real meeting (117.3 s). Two edges activated at 120.668 s inside the gallery, then withdrew. At the return: old system **8.13 m RMSE on 3 available pairs**; material veto **no alignment**, not 0 m. The checker produced 21 distinct observed contradictions and 27 non-veto decisions across evictable candidate snapshots. One missing diagnostic row is not a new successful alignment; only published geometry counts. On the systematic and 110-capture positive controls there were respectively 39 and 46 observed non-veto decisions, no observed contradictions, and identical edges, acceptance transitions, shared identities and scored poses to V2 alone.

The [independent look-alike variant, run 6906](encounter-alias-transfer.json) is a counterexample to generalization. This different recorded appearance variant also had 86 complete captures. Two changing views on each rover of the exits produced false geometric matches. At 57.334 s, before the first true meeting, all arms accepted those same two transforms from the original all-wrong frozen cohort. There was **no material veto on any of its 32 fits**; a similar color is not evidence that the rooms are the same. Return error **9.72 m / 9.47° on one available pair** persisted. Do not average this with the three-pair painted trial or claim robust recovery from arbitrary perceptual aliasing.

A [causal bootstrap shadow check](../../probes/observe_bootstrap_cycle.py) also tried the existing stricter held-view cycle at the instant those two false edges activated. They **passed immediately**, with distinct captures, measured local camera translations of **0.817 m / 0.194 m**, bidirectional nonplanar RGB-D agreement, and one pair predicting the other. Conversely, the first two *correct* edges in the systematic maze shared one endpoint. Applying the same bootstrap test would delay its first available certificate from **76.000 to 105.334 s** while not preventing the alias. [Exact causal witnesses and timestamps](encounter-bootstrap.json). This does not prove that the images are mathematically identical: it demonstrates that this particular local test cannot distinguish them. Relevant next evidence is an independent, different *place* or measured landmark layout, not more copies of the same view.

The optical matcher was never given route labels or an oracle seed. Widespread repainting, changing lights, repeated materials and movers remain separate risks. The transfer replay accepts the older, pre-terminal-flag schema only via explicit `--legacy-complete`; it verifies the complete clean route, all graded frames present, no operator intervention and no captures after the last route window.

## Final bounded-retry profile

The [five paired production scorecards](encounter-strict-retry.json) include one more experimental factor: when an otherwise geometrically strong, already verified ORB result falls short only on the count of inliers, see whether a second feature method independently reproduces its measured transform. This does not rescue rejected pairs or relax the geometric tolerance. Retry work is bounded per input epoch, place and session.

On the systematic 198 exposures, the extra confirmation made the **pump-gallery handwheel and reservoir 2** shareable in addition to the prior 17. End recall **19/62** or **19/38 conditional on good local identities on both sides**. Online correct sightings **123/1,727**, with the same four conflicts and **80 unknown**. Final shared groups: **22 agreeing / 0 known wrong / 9 unknown**. All **35/35** active optical measurements passed the independent 10 cm / 5° gate. The one post-route map is not uniformly precise: over 99 historical paired times the final relative error was **0.80 m / 7.60° RMSE**, median 4.5 cm, 18 above 0.50 m. The *causal* live estimates were available at **82/99** times, **50/99** within 10 cm / 5°, **9** over 0.50 m; estimated-only translation RMSE **0.23 m**. The pump and final atrium-return holds had six causal pairs each, at **3.52 cm / 1.12°** and **1.31 cm / 0.64°** respectively. Crate, floor and neighboring pots still did not have independently clean shared IDs.

Beyond this drive the bounded retry left the 110- and 97-capture positive controls at the same identity and geometric outcomes as the encounter repair; the 110-capture drive made two strict confirmations (0.63 seconds measured inside those calls). The painted twin control made no retries and still abstained on return. The different twin control confirmed one retry (0.33 seconds), still mislocalized by 9.72 m, and still had just one gradeable final pair. Positive RMSE and rejection precision on these fixtures do not establish SOTA or blanket generalization.

## Reproduce from the frozen sensor files

See the [full acquisition and sensor export protocol](WHOLE-MAZE-INPUTS.md). Use a new scratch output each time; a fresh replay does not occupy a simulator recording slot.

```sh
probes=simulation/gazebo/probes
# CLIP: extracted full-route fixture; STOCK: native replay_preassignment_dense.py record output.
# CONFIG: original coordinator config for the named drive.
python "$probes/encounter_repair_trial.py" "$CLIP" "$STOCK/control/shared_inputs" "$CONFIG" "$SCRATCH/stock.json"
python "$probes/encounter_repair_trial.py" "$CLIP" "$STOCK/control/shared_inputs" "$CONFIG" "$SCRATCH/recovery.json" --enable
python "$probes/encounter_repair_trial.py" "$CLIP" "$STOCK/control/shared_inputs" "$CONFIG" "$SCRATCH/both.json" --enable --material-veto
python "$probes/encounter_repair_trial.py" "$CLIP" "$STOCK/control/shared_inputs" "$CONFIG" "$SCRATCH/strict.json" --enable --material-veto --strict-retry
python "$probes/compare_encounter_trials.py" systematic "$SCRATCH/paired.json" \
  "stock=$SCRATCH/stock.json" "recovery=$SCRATCH/recovery.json" "both=$SCRATCH/both.json"
```

For retained-frame archives use `encounter_repair_trial.py CLIP NEW_INPUTS CONFIG STOCK_OUT --from-archive EVIDENCE` once to extract the original camera-surface measurements, then reuse the **same** NEW_INPUTS in the other arms without `--from-archive`. This is a geometry comparison, not a new mask-inference pass. For the alias control use `encounter_twin_negative.py RECORDING SIM CONFIG OUT` with the same variant flags; RECORDING contains `evidence/`. The original config in this control is the same ordinary auto RGB-D configuration (Nov 30, run ending in 55392) for **all** arms, not a changed retrieval setting between arms.

The JSON records per-arm report, source and configuration digests. The older immediate-only prototype is retained as a result, not exposed as a deployment option. CPU/wall ingest counters in receipts cover the backend only; overlapping processes and different activated graph work make them **not** a controlled FPS comparison. The first systematic measurement used ~155 CPU seconds for stock and ~197 for V2 over 198 observations. Do not claim this is free, that the whole route is centimetre-accurate, or that it works on physical rovers based on these trials.
