# Do local part merges improve the shared map?

**Not on these three recordings.** DINO retrieval found real fragments of the same cargo case in **all three runs**. It also confused two separate reservoirs and attached objects to structure. Requiring measured 3-D contact, independent viewpoints, and instance-mask or overlapping-patch evidence reduced the number of bad decisions, but didn't recover another shared object. These rules are ablations / shadow hypotheses, **not** recommendations to overwrite recorded source IDs or automatically merge live entities.

## Paired experiment

Sim recordings: [Nov 27, development](20261127-140316-40803.json), [Nov 28, control](20261128-165411-52512.json), [Nov 28, held-out grouping result](20261128-170245-54430.json). The last recording's grouping outcomes were measured after freezing the estimator (`2e771845dbd9`). These are independently captured repetitions in **one** maze, not unseen layouts. The control and updated Nov 28 route recordings use different upstream settings and retain different observations; compare arms **within** each recording.

Each arm starts with existing same-source segment membership and the same frozen camera observations. It optionally adds (1) nearby DINO retrieval with mutual, unambiguous preference, (2) measured geometric patch support without appearance, or (3) the guarded combined rule. For old recordings, projected sparse segment supports query EfficientSAM instance masks recomputed on the original RGB, using the **recorded** segmentation configuration and no oracle labels. There were 13 / 8 / 16 requested captures, respectively. Sparse supports cannot reconstruct an exact historical dense mask; missing corroboration is grounds to abstain.

We ran the real shared-entity matcher independently for every arm, from an **empty** identity/link registry. Each arm sees identical source-owned geometry, *only* the 120 / 123 / 115 terminal scored capture IDs, and the same poses reconstructed from its later 126 / 130 / 122-frame checkpoint. The table is the one-pass compatibility / corroboration decision made from this common endpoint, not a reconstruction of the exact live dashboard. The matcher ordinarily retains validated earlier decisions while their current evidence is compatible. Therefore a terminal fresh score can differ from the historical report.

Ground truth is independent: project archived camera-space surface samples onto the run-matched Gazebo scene at each original capture time. Unknown, mixed, and structural surfaces do not earn physical-object credit. Local recall/precision measure **same-object associations between observations from different captures**; a split within one frame cannot score as a successful pair. Pooled counts sum numerators and denominators for both rovers, not the average of their percentages.

| Fixed captures | Treatment | Correct / predicted local associations | Local recall | Correct physical objects linked / jointly visible |
| --- | --- | ---: | ---: | ---: |
| Nov 27 (120) | Baseline | 207/244 (84.8%) | 207/1,025 (20.2%) | 0/48 |
| | DINO | 244/305 (80.0%) | 23.8% | 0/48 |
| | Geometry | 207/244 (84.8%) | 20.2% | 0/48 |
| | Guarded | 228/289 (78.9%) | 22.2% | 0/48 |
| Nov 28 control (123) | Baseline | 246/259 (95.0%) | 246/1,284 (19.2%) | 2/48 |
| | DINO | 267/281 (95.0%) | 20.8% | 2/48 |
| | Geometry | 252/269 (93.7%) | 19.6% | 2/48 |
| | Guarded | 246/259 (95.0%) | 19.2% | 2/48 |
| Nov 28 held-out (115) | Baseline | 482/531 (90.8%) | 482/2,571 (18.7%) | 2/48 |
| | DINO | 592/662 (89.4%) | 23.0% | 2/48 |
| | Geometry | 512/561 (91.3%) | 19.9% | 2/48 |
| | Guarded | 482/531 (90.8%) | 18.7% | 2/48 |

The two recovered physical objects were the electric motor and watering can in the control and the electric motor and potting crate in the held-out run. No arm changed their identities or introduced a wrong *accepted* cross-rover link. In the Nov 27 run all arms also yielded one structure-only group, counted separately. On the held-out run only 12/48 jointly visible objects had qualifying local IDs on both rovers before the extra grouping; the DINO arm raised this to 13/48. Its *pending* links had two equal physical-object labels versus one in the baseline; proposals are not recovered objects.

### What actually got grouped?

- **DINO, held-out:** of nine source-local grouping decisions, two matched the same physical object, three had different dominant endpoint labels, two were structural on both ends, and two lacked classifiable support. Correct: two cargo cases' parts. Incorrect: reservoir 0 ↔ reservoir 1, electric motor ↔ structure, and reservoir 1 ↔ structure. Fragmented (rover, object) pairs went from 8 to 9; source identities spanning multiple objects went from 1 to 2. A rising association recall can mask these mistakes.
- **Guarded:** one six-observation transfer on the development run, with mixed endpoints and **24 additional wrong vs 21 additional correct** local association pairs. No eligible merges on the other runs. Few mistakes from frequently abstaining do not demonstrate effective grouping.
- **Geometry-only:** a clean cargo-case fragment in the held-out run, adding 30 correct pairs. On the control it also made an unclassifiable transfer, adding six correct and four wrong pairs. This isn't a general win for geometry or a reason to treat contact alone as object identity.

Only 0–2 distinct shared objects are credited in each terminal arm. The same physical objects and trajectories recur across these captures; none of these denominators justify narrow confidence intervals or a general precision claim. A good next test has multiple room layouts, nearby same-model instances, and several independent runs per condition. Positive / negative hand-reviewed cases should be split by physical instance or layout before tuning.

## Reproduce

From the checkout with its simulation Python environment (local checkpoints, local EfficientSAM weights):

```sh
python simulation/gazebo/probes/replay_part_groups.py \
  simulation/gazebo/.runtime/20261128-170245-54430 --mask-witnesses
```

For a sensitivity test add `--prefix --arms baseline guarded`: identities are recomputed in retained capture receipt order while compatible earlier promotions can persist. We ran this on all three recordings. Both arms recovered exactly the same physical objects as in the table (0, 2, 2); the prefix run also retained one structure-only link in **each** recording. This illustrates why counting all accepted links would overstate object recovery. The same fixed checkpoint geometry and retrospectively selected subset of mask captures still apply: **not online latency or identical historical poses**. Scratch SAM cache is outside the recording; original keyframes, entity IDs and checkpoints are not changed.
