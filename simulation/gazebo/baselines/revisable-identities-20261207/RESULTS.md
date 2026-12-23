# First redesign: measure why nearby objects are separate

Follow-ups: [revisable local part membership](../../../../docs/revisable-part-membership.md) and [competing local names and cross-rover boundary repair](../../../../docs/peer-boundary-refinement.md). The local fix is available as an opt-in simulation preview; the peer experiment did not establish a natural scored gain and remains offline.

## Local object recovery: 11 December fixed-footage comparison

The final policy corroborates a current depth-connected mask against a short, source-local history and refuses to assign any pixel that already has a positive **or tentative** native ID. The experiments below do not change the two-rover registration, shared-ID assignment, masks, camera poses, or neural inference. Compare numbers **within each row**; these four routes have been used in development, not as an unseen benchmark. Each of the 322 captures has matching source, mask, native ownership, and shared-packet digests against the previously published baseline.

| Route (both rovers) | Clean object observations, native → recovery | Same clean ID after changing viewpoint | Switched to another clean ID | Lifetime furnishing mask IoU, native → recovery |
|---|---:|---:|---:|---:|
| Full maze (198 exposures) | 545 → **655** / 2,059 | 79 → **89** / 511 | 10 → 12 | .149 → **.215** |
| Curved atrium (48) | 206 → 210 / 398 | 34 → 37 / 100 | 2 → 1 | .413 → .442 |
| Oblique atrium (48) | 210 → 215 / 388 | 58 → 59 / 147 | 3 → 3 | .412 → .428 |
| Pump gallery (28) | 122 → 124 / 239 | 37 → 37 / 85 | 0 → 1 | .311 → .319 |

- No previously stable changed-view pair was spoiled in these four trials. The 2 added switched pairs in the full maze and 1 in the pump were previously unscoreable, not previously correct. Missing endpoints stay in the denominator. One existing switch became stable in the curved atrium.
- All 110 new clean full-maze observations were furnishings (269 → 379 / 1,462). Of 2,013 touching-furnishing pair-views, clean separation rose 58 → 112 and the same dominant ID fell 60 → 48. There were **no new** same-dominant-owner neighboring pairs *relative to the native predictions* on these four clips; this does not mean zero pre-existing errors. The full-maze pot stress test is still **0/102** distinct lifetime-pure pot pair-views. On oblique it was 22 → 23/127.
- The **lifetime IoU** diagnostic gives each native/recovered ID at most one true identity on a rover's whole recording. Assignment maximizes summed pixel-mask IoU across named physical objects and walls/floor, then reports the unweighted average for eligible furnishings (≥12 observed sites total). Reusing an ID on something else, splitting an object across IDs, missing observations, and painting generic structure all reduce the score. It is not a map-space/3-D IoU or a localization error. On the full maze, 17 → 23 of the 99 eligible rover/furnishing combinations reached .50. Do not equate any of these measures to distinct correctly shared objects.
- The first policy gave 690 clean full-maze observations but destroyed five stable transitions on pump: it assigned extra, geometrically correct motor and reservoir pixels a competing new ID. The second policy withheld new objects on contested native surfaces, but promoted two ambiguous boundary pixels and introduced one new neighboring same-ID result on oblique. The final policy also preserves all native uncertainty. These two earlier results are retained as evidence, not extra product modes: [first attempt](object-recovery-first-policy.json), [contested-surface veto](object-recovery-contested-surfaces.json), [final policy](object-recovery-unassigned-only.json).
- Two cold full-maze runs reproduced **identical output raster bytes** for all 198 captures. The repeat took 10.9 ms median, 12.9 ms mean and 32.2 ms p95 per frame in the extra recovery kernel (first, with concurrent short replays: 11.9/16.4/38.8 ms). Excludes base perception, shared inference, file I/O and UI rendering; does not establish a hardware FPS. [Timing and hash receipt](object-recovery-repeat.json)

To reproduce a registered cohort, first point `CLIP`, `NATIVE` (record + control proposals) and `CONTROL` (rasters + shared inputs) at the matching [frozen inputs](WHOLE-MAZE-INPUTS.md). Use a new scratch output directory outside managed recordings:

```sh
bench=simulation/gazebo/probes/benchmark_object_recovery.py
python "$bench" predict --cohort full_maze --clip "$CLIP" --native "$NATIVE" --control "$CONTROL" --out "$OUT"
python "$bench" grade --clip "$CLIP" --control "$CONTROL" --out "$OUT" --report "$OUT/scores.json"
```

For a genuinely new clip use `freeze --cohort NEW_NAME --clip "$CLIP" --native "$NATIVE" --control "$CONTROL" --out "$PROOF"` **before** running the candidate, then pass `--proof "$PROOF"` to predict. Freeze opens no ground-truth rasters; grading is separate. This cannot replace the registered reference for one of the four original cohorts.

**Chronological peer test (offline, fixed terminal geometry).** Freeze each proposed pair of local IDs at its first two reciprocal, disjoint supports from distinct viewpoints. Test *every* later eligible registered camera pair, including pairs on which neither direction finds a match. Native → recovered produced 3 → 7 proposals and 47 → 113 candidate-by-camera-pair tests. Only the watering can repeated in both arms (7 confirmations each). The recovery-only lamp and book were below the two-camera visibility threshold on all later pairs. The terracotta pot was visible in four later pairs, but a frozen local ID was absent in all four. This distinguishes a local persistence failure from no testing opportunity; nothing here publishes a shared ID. [Counts and per-candidate explanations](object-recovery-prospective-peer.json)

To reproduce, `GEOMETRY` is the frozen transform JSON from `registered_object_support.py freeze`, and `OUT` is the completed full-maze local recovery output directory above. Use new prediction and report paths; the tools do not overwrite existing reports:

```sh
peer=simulation/gazebo/probes/prospective_peer_audit.py
ref=simulation/gazebo/baselines/revisable-identities-20261207/object-recovery-unassigned-only.json
python "$peer" predict "$CLIP" "$CONTROL" "$OUT/recovery" "$GEOMETRY" "$ref" "$OUT/peer-frozen.json"
python "$peer" grade   "$CLIP" "$CONTROL" "$OUT/recovery" "$OUT/peer-frozen.json" "$ref" "$OUT/peer-score.json"
```

**Latest local-parent experiment:** [Full-route changed-view stability, neighboring pots, and the original CrossMaps confidence ablation](LOCAL-PARENTS.md).

**Primary benchmark:** see the [whole-maze evaluation](WHOLE-MAZE.md). The short trajectories below isolate particular mechanisms; their denominators (8–9 objects) are not the maze-wide number of possible shared IDs.

The strongest change was **what the mapper records as a distinct local observation**, not a new foundation model. When an existing proposal has two depth-disconnected regions, preserve the measured interiors. When the camera sees an actual depth opening between two small surfaces, keep the rival interpretations separate. A later view must match the measured geometry and DINO evidence before admitting another observation. Only the ordinary, aligned RGB-D backend can turn those source witnesses into a published shared identity. This is a bounded change to existing discovery/ownership, not the full parent-object scene-graph redesign.

## Frozen paired experiments

Each route supplied identical RGB-D, estimated poses, timestamps and native model outputs to its cold stock and redesign arms. No older map, graph or shared ID was loaded. The simulator maps instance names and world poses **only for evaluation**. The first two runs used the same atrium but different starts and turns, with 24 exposures per rover each. Compare methods **within a route**; an object missing from either rover's visibility cohort is not scored as a missed link.

| Route | Clean local object-views, stock → witnesses | Repeatably separated neighbor-pair views | Distinct objects with the correct confirmed shared ID |
|---|---:|---:|---:|
| Curved approach | 174 → **205** / 398 | 0 → **11** / 140 | 4 → **5** / 9 |
| Oblique holdout | 165 → **209** / 388 | 0 → **22** / 127 | **2 → 2** / 8 |
| Pump Gallery transfer | 107 → **122** / 239 | 0 → **2** / 75 | **3 → 3** / 9 |

The third route added **28 newly collected captures in another furnished room** with three neighboring reservoirs, a motor, handwheel, toolbox and control panel; both source maps again started empty. We froze the witness policy before seeing this room's footage. The same floor, back wall and toolbox stayed correctly shared. Reservoir spill was unchanged at 358 of 89,707 measured reservoir pixels, but three additional clean-to-clean ID switches appeared. These are three short two-rover trajectories, **not** three independent buildings or a long-route deployment. [Separate-room control and per-object grades](pump-transfer.json)

- The additional shared object on the approach was the **middle terracotta pot**. The earlier floor, wall, crate and watering can links remained. No new labeled conflicting group or increase in measured spill between the pots on either trajectory. Some published groups were insufficiently labeled, **not** known correct.
- Every one of the **288 originally stable transitions** on these two routes kept the same original ID. The redesign turned 36 previously missing transitions into stable ones and 16 into switches. The switches matter for a scene graph even though the old mapper missed those observations entirely.
- On the oblique holdout, **all eight** jointly visible objects had repeated local evidence on both rovers (stock: seven). The shared map correctly named only **the plant and watering can**. The local-to-shared conversion is still the limitation. Camera coverage, a high DINO similarity and a common physical identity are different claims.
- Removing the historical pair-motion check while keeping measured depth-gap discovery still gained the pot on the approach. The joint-history arm did somewhat better on held-out local separation. This does **not** establish that sophisticated tracking caused the shared improvement.
- A causal local patch-alias trial resolved none of the 16 added atrium switches. On eight switch events the two involved patches had even been co-visible, yet there was never a measured separating depth opening between **those two patches**. Co-visible parts of one object need not be separate physical objects. The next local design should let them retain distinct patch IDs under a single revisable physical parent, opposed by *pair-specific* negative evidence. [Alias diagnostic](contrast-alias-diagnostic.json)

[Input checksums, ground-truth isolation and cold controls](CAPTURE.md) · [Local/confirmed results, ablations and paired switch audit](contrast-witness.md)

## Two ways we tried to retain better evidence

**Whole-camera swaps:** a causal selector looked for better object views within the stock motion and byte envelope. Every preferred substitute cost more compressed bytes than its original slot; it changed no admissions and won no extra object on either new atrium trajectory or the earlier replay. This negative result motivates storing object witnesses separately, not increasing keyframe frequency indiscriminately.

**Object-only bank:** keep a few independently observed camera-space samples/appearance descriptors per candidate owner, anchored to the pose graph but collected in between keyframes. This found the correctly corresponding **middle pot on the oblique holdout** and **one missed reservoir on the transfer**; the same matcher limited to ordinary keyframes did not. Requesting the actual two cameras' RGB-D images after retrieval also yielded independent depth/color support. But another candidate remained unjudgeable, the same toolbox was matched twice, claims changed as views arrived, and fetching full-resolution evidence was not free. These are **shadow results, not published shared IDs**. [Storage, evidence, stress tests and accounting](WITNESSES.md)

## Performance and rollout

For the later whole-route experiments, see [encounter recovery and false-room controls](ENCOUNTER-REPAIR.md) and [measured local part recall](MEASURED-RECALL.md). These are separate from the short approach/holdout tests above.

We kept **EdgeTAM out**. In the separate tracker trial (`experimental/prompted-video-tracking`, `7d603af`), its learned temporal pass did not improve the confirmed shared-object count and sparse detector refreshes also hurt structural coverage. This redesign does not skip fresh eSAM, DINO or MobileCLIP evidence. Instead, it removes unnecessary work constructing MobileCLIP crops and materializing full-size ownership images. The 3,478 ordered crop inputs on the two atrium routes were **byte identical**, saving **87–100 ms mean CPU preparation per capture**. Deferring eSAM rasterization returned identical masks but was slower on MPS; it is not a live option.

On a short, interleaved **16-capture full local-perception** comparison, stock mean / median / p95 was **6.83 / 4.07 / 16.42 s** and optimized crops + witnesses **6.75 / 4.33 / 17.37 s**. Crop-only had outliers inside unchanged eSAM. The existing laptop workload remained active. This does not establish an end-to-end speedup or a live two-rover frame-rate guarantee. It supports trying the combined treatment without paying for another inference model. [Component timings, all three arms and procedure](COMPUTE.md)

To try it on this branch, start the usual Gazebo benchmark with **two additional switches**:

```sh
./simulation/gazebo/start-benchmark.command --contrast-witnesses --compute-path crops
```

Omit either switch to isolate the other change; omit both for stock. Both choices are recorded in the experiment manifest. Nothing here changes the physical-rover profile or the default launcher. The slot selector and object bank are deliberately not connected to the live graph.
