# Seeding adjacent surfaces together: cold two-rover evaluation

A common failure is not distinguishing two objects when one/both are unowned, even though several of the current detector's masks are usable. The redesign here uses the *relationship between proposals* to decide which measurements deserve a track. It does not change the pretrained model or pretend an observed patch proves a whole-object identity.

**What changed.** The opt-in [local witness layer](../../../../crossmaps_dino_experimental/collab_contrast_witness.py) separates depth-disconnected regions in existing masks. It seeks two disjoint silhouettes with a measured opening behind them. Missing depth and paint changes on a single plane do not count. The two parts get tentative, distinct source hypotheses. To emit evidence, each endpoint must independently win against the other old and current observations in measured 3-D and current DINO appearance. A new viewpoint must also recover a previously observed neighbor with a consistent relative displacement. A merged or missing mask does not move an ID, fill a hole, or emit last frame's outline. Hypotheses expire, IDs are not recycled, and new regions may be born on later observations.

The full profile keeps ordinary numeric owners, fills only unassigned camera pixels, and sends small current *measured* part samples to the existing shared verifier. The last step is itself reversible under the existing shared link policy; no cross-robot ID is made by this module. This is a conservative new source of witnesses, **not** a system for rewriting earlier local objects or resolving arbitrary part/whole ownership. Budgets: at most 12 regions after overlap suppression, 48 active tracks per source, 6 emitted rows per integration, 96 retained optical points per emitted part before backend normalization. No additional inference and no simulator labels in prediction.

## What changed on new footage?

| Route / measure | Unchanged mapper | Repeated neighbor witnesses | Same discovery, unary history only |
|---|---:|---:|---:|
| Calibration: clean named object-views | 174/398 | **205/398** | 205/398 |
| Same clean local owner on consecutive views | 148/375 | **161/375** | 161/375 |
| Switches where *both* views have clean owners | 1/149 | 8/169 | 8/169 |
| Repeatedly and distinctly owned visible neighboring-pot pairs | 0/140 | **11/140** | 11/140 |
| Distinct correctly shared physical instances | 4/9 | **5/9** | 5/9 |
| Held-out: clean named object-views | 165/388 | **209/388** | 207/388 |
| Same clean local owner on consecutive views | 140/362 | **163/362** | 161/362 |
| Switches where *both* views have clean owners | 2/142 | 11/174 | 11/172 |
| Repeatedly and distinctly owned visible neighboring-pot pairs | 0/127 | **22/127** | 19/127 |
| Distinct correctly shared physical instances | 2/8 | **2/8** | 2/8 |

Both clips are fresh 48-capture trajectories, two rovers observing partly overlapping views, collected in the **same** Gazebo environment; [capture provenance](CAPTURE.md). Denominators are opportunities including misses, not independent samples. A clean view needs sufficient coverage, a dominant owner and ≥80% purity among labeled pixels. A repeatedly separated pair needs two distinct owners with repeatably clean, ≥80%-pure lifetime support on their respective pot and rover. Shared counts use the cold **production** backend, retained frames only, ≥2 reliable measured samples at different captures per source, and the same canonical ID at cutoff. Ground truth was opened only after generating the predictions. [Machine-readable metrics](contrast-witness.json).

**Calibration:** all original shared objects (floor, north wall, crate, watering can) stayed linked. The newly shared middle pot had three named retained captures on each source: B's contrast track, A's existing compact/mask endpoints. Five groups were positively adjudicated and three insufficiently labeled; no conflicting group or newly measured neighbor spill (263 minority pot pixels in both arms). No pose tradeoff: same 12 keyframes, 15 active closures, same pose RMSE. Recorded evidence went from 8.320 to 8.465 MB.

**Held out:** better local ownership survived a different approach, and all eight jointly visible instances had repeated local evidence on both rovers (stock seven). Only the plant and watering can received a trustworthy common ID, just as in stock. No judged conflicting group, but six other groups remained insufficiently labeled, **not successes**. Neighbor spill remained 97 pixels in both arms. Same 18 retained captures, 16 active closures, same relative pose score. Recorded evidence went from 12.919 to 13.128 MB. More correct local coverage did **not** buy fewer ID switches. The unary ablation retains the *current* depth-opening requirement and the same candidate/point budget but removes recognition of a compatible historical pair. It got the same new shared pot on calibration. The observed benefit cannot be attributed solely to sophisticated joint matching: better acquisition and keeping the fresh local patch are important.

**Did the new switches break existing stability?** No, on these two clips. We compared the *same* named physical object, rover and two consecutive capture times in both arms. “Missing” means at least one endpoint did not have a clean local owner, not that it was outside the field of view.

| Route / stock transition | Stable with witnesses | Switched with witnesses | Missing with witnesses |
|---|---:|---:|---:|
| Calibration: stable | 148 | 0 | 0 |
| Calibration: switch | 0 | 1 | 0 |
| Calibration: missing | 13 | 7 | 206 |
| Holdout: stable | 140 | 0 | 0 |
| Holdout: switch | 0 | 2 | 0 |
| Holdout: missing | 23 | 9 | 188 |

Every previously stable pair kept the *same actual source-local name*; every original switch was unchanged. All 16 additional switches occurred on neighboring pots in newly covered intervals: 14 between two contrast IDs where neither end had a clean stock owner, and two from a contrast ID into an existing native name where the first stock endpoint lacked a clean owner. On held-out footage several of the same competing contrast IDs alternate on the same physical pot. [Full event ledger](paired-local-transitions.json).

**Can a simple alias eliminate those new switches?** We tried a separate replay-only causal intervention, not used in the reported mapper: let a newer patch borrow one absent older patch's name after reciprocal source-local DINO and measured 3-D agreement with its first and last views. No alias chains, no native renaming, no carry-forward pixels; veto and revoke if the pair ever co-occurs. It made 3 and 2 aliases over the two routes, but **resolved none of the 7 and 9 additional ID switches**; clean view counts and neighbor spill were unchanged. The lifetime-pure separated pair metric moved 11→13 and 22→23, respectively. Cross-source names were **not** retested or changed by this camera-only diagnostic; it remains off.

The veto itself exposed a distinction: in one of five calibration and seven of nine held-out contrast-to-contrast switch events, both patches were also emitted in the same picture. Reconstructing the exact original native proposal interiors, **none** of those co-emitted pairs ever had a qualifying measured depth opening *between those two patches*. Their co-presence alone is not evidence that they are different physical objects. Conversely, absence of an observed opening is not proof they belong together. The next test should keep the patch IDs and give them a candidate *common parent* that must win in an independently measured view, with actual pair-specific separating observations as cannot-link evidence. Do not hide difficult views or hold stale masks to suppress switches. [Exploratory results](contrast-alias-diagnostic.json) · [causal probe and post-hoc opening audit](../../probes/probe_contrast_alias.py).

**Cost.** The measured extra CPU pass including small-grid ownership composition averaged 33.7 ms on calibration and 30.1 ms on holdout. A separate full-resolution overlay paint took 20.9/17.9 ms mean before the palette optimization (actual fresh depth, nearest-neighbor expansion of the archived native owner grid; no displayed latency claim). These are elapsed component timings on a shared laptop, not serial live two-rover throughput. An exact signed-ID histogram fast path avoids sorting the 960×540 full owner raster on each optional paint: paired 96-camera-frame microbenchmark, three alternated trials each, identical palette and image values in every trial, **11.47→4.13 ms mean**, **20.56→6.57 ms p95** for that primitive. Sparse/extreme IDs use the bounded fallback. It does not accelerate the neural model.

## Run / reproduce

- In a copy of the simulation coordinator profile set `perception.contrast_witnesses: true`, with the existing `backend.compact_part_links: true` to allow compact measured cross-source certificates. Default off. The experimental mode does not start EdgeTAM or change the detector, pose graph or thresholds.
- For each fresh fixture, first record production features into fresh scratch with `replay_preassignment_dense.py record CLIP STOCK --config CONFIG` and compute the reference via `preassign_shared.py CLIP STOCK/control/shared_inputs --config CONFIG --output STOCK/shared.json`. Both scripts live under [probes](../../probes/).
- Run [replay_contrast_witness.py](../../probes/replay_contrast_witness.py) as `CLIP STOCK NEW_ARM --config CONFIG --stock-shared STOCK/shared.json --measure-paint`; repeat into another new arm with `--unary` for the mechanism control. Frozen native source masks and DINO tokens are read from STOCK. Captures' hashes, times, calibrations and source sessions are verified. Final local and shared states are graded independently.
- [benchmark_footprint_palette.py](../../probes/benchmark_footprint_palette.py) takes one or more stock directories and `--out NEW.json` for the isolated signed-palette benchmark.
- [paired_witness_transitions.py](../../probes/paired_witness_transitions.py) takes `CLIP STOCK/control NEW_ARM --out NEW.json` and audits adjacent same-rover captures after prediction.
