# First redesign: measure why nearby objects are separate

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

We kept **EdgeTAM out**. In the separate tracker trial (`experimental/prompted-video-tracking`, `7d603af`), its learned temporal pass did not improve the confirmed shared-object count and sparse detector refreshes also hurt structural coverage. This redesign does not skip fresh eSAM, DINO or MobileCLIP evidence. Instead, it removes unnecessary work constructing MobileCLIP crops and materializing full-size ownership images. The 3,478 ordered crop inputs on the two atrium routes were **byte identical**, saving **87–100 ms mean CPU preparation per capture**. Deferring eSAM rasterization returned identical masks but was slower on MPS; it is not a live option.

On a short, interleaved **16-capture full local-perception** comparison, stock mean / median / p95 was **6.83 / 4.07 / 16.42 s** and optimized crops + witnesses **6.75 / 4.33 / 17.37 s**. Crop-only had outliers inside unchanged eSAM. The existing laptop workload remained active. This does not establish an end-to-end speedup or a live two-rover frame-rate guarantee. It supports trying the combined treatment without paying for another inference model. [Component timings, all three arms and procedure](COMPUTE.md)

To try it on this branch, start the usual Gazebo benchmark with **two additional switches**:

```sh
./simulation/gazebo/start-benchmark.command --contrast-witnesses --compute-path crops
```

Omit either switch to isolate the other change; omit both for stock. Both choices are recorded in the experiment manifest. Nothing here changes the physical-rover profile or the default launcher. The slot selector and object bank are deliberately not connected to the live graph.
