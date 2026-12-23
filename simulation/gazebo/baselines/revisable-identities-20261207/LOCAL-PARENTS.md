# Does a local part-to-object layer preserve identity across viewpoints?

**Historical experiment (11 December):** the measured local-parent overlay was tested separately from the shared matcher. It prevented some false joins, but renaming existing parts alone did not improve net changed-view stability on the whole maze. The live option was subsequently retired. The comparison and its offline replay are retained here; see the [current architecture](../../../../docs/object-recovery-architecture.md).

## What ran

The same completed 480.7-second maze route, both rovers, all 13 phases, 99 paired timestamps (198 original exposures). These are systematic bursts over the full route, **not** every video frame. All arms started with empty parent memory. They used identical camera RGB-D, intrinsics, estimated local poses, and frozen native masks/features/ownership. Only the independent judge sees simulator truth. Short transfer controls comprise 48 curved-atrium, 48 oblique-atrium, and 28 pump-gallery exposures; these are not additional independent whole mazes. No live Gazebo reset, new recording slot, or model inference was needed. [Input protocol](WHOLE-MAZE-INPUTS.md)

A local parent is a revisable interpretation of specific observations, not a renaming of a whole source segment. The layer tests whether compact, depth-connected silhouettes enclose the same measured 3-D surface from distinct source viewpoints. Positive edges must be directly supported; a measured depth gap can block a join, and A–B plus B–C cannot silently merge A with C. The live view only recolors supported current pixels; children and raw IDs remain intact. Missing evidence is not a positive observation. This arm does not replace wall/floor tracking, create a shared segment ID, or vote in the cross-rover matcher.

## Paired results

| Same full-maze inputs | Native local IDs | Group existing parts only (retired overlay) | Guarded, mask-first recovery including tentative IDs (offline) |
|---|---:|---:|---:|
| Clean object observations / 2,059 | 545 | 545 | 813 |
| Same clean ID after viewpoint change / 511 | 79 | 79 | 88 |
| Different clean ID after viewpoint change / 511 | 10 | 10 | 20 |
| Viewpoint transitions without two scoreable IDs / 511 | 422 | 422 | 403 |
| Touching furnishings cleanly separate / 2,013 pair-views | 58 | 58 | 243 |
| Touching furnishings with the same dominant ID / 2,013 | 60 | 44 | 55 |
| Two pots distinct with lifetime-pure IDs / 102 pair-views | 0 | 0 | 12 |

Eligibility is fixed, not conditioned on the mapper returning an ID. A changed view is ≥12 cm translation or ≥6° rotation since the last sampled scoring viewpoint for that physical object and rover. A clean dominant owner must cover ≥6 sites, ≥20% of target, ≥60% of claimed target sites, with ≥80% of its claimed known pixels on the target. Neighboring furnishings share an image boundary; they need not physically touch. Each observation/pair can occur repeatedly and is **not** a distinct object. Lifetime purity is stricter than a clean single frame.

- **Existing-ID layer:** 16 fewer same-ID neighbor views became distinct but impure; none became a clean separation. The two recovered changed-view transitions were offset by two new switches later on the crate. Letting a learned alias apply to every occurrence of an ID looked better (81 instead of 79) but incorrectly joined a bench and crate. We rejected that variant. A second depth-only reobservation arm was neutral on the full maze and mixed on the short clips. The scoped live-option kernel took ~7.1 ms median, 12.8 ms p95 on this replay; this excludes model inference and is not end-to-end dashboard latency. [Local scores, input/output SHA-256s, paired changes and transfers](local-parent-fixed-footage.json)
- **Why identity reassignment is not enough:** 1,323/2,059 object observations had too few confidently owned pixels, 184 relied on impure parts or needed new measurements, and only 7 had enough already-clean pixels split among parts to recover a missing dominant owner by grouping *in that frame*. That last count is **not** a ceiling on across-view continuity. Of 102 pot-pair views, only 26 had a dominant owner on both pots, 12 of which were the same ID. [Independent, post-prediction ownership audit](whole-parent-opportunity.json)
- **Measured-mask recovery:** the last column is a separate exploratory source-local substrate arm; it does not run in the dashboard. It can name *current* measured pixels after a separate view verifies the same compact depth silhouette, even if the native owner was tentative. It does not overwrite confident native pixels. Competing shapes or a strong internal material step cause abstention; that's evidence of ambiguity, not proof of two objects. Of its +9 net stable transitions, 13 were newly scoreable stable pairs and **4 previously stable pairs became unscoreable**; all 10 additional switches were formerly unscoreable. Six pot–crate joins were corrected but one new atlas–pamphlet join appeared. One of the three pots still had **zero** clean observations. This is not a production-ready solution. Allowing only measured-unassigned sites produced 710 clean observations, 86 same and 19 switched transitions, and 6/102 lifetime-pure pot pairs. These exploratory arms reused the development drive; the separate pump transfer did not establish a general stability gain. [Full local substrate A/B](whole-blank-envelopes.json) · [Transfer controls](blank-envelopes-transfer-20261211.json)
- **Unchanged collaboration:** all 198 cross-rover packets have the exact same bytes as the frozen reference (aggregate SHA-256 `f99425f5…`). One cold run of the strict encounter profile on those packets gave **19/62** correctly shared physical instances at the terminal cutoff and 123/1,727 clean online shared object observations. The watering can was shared; the potting crate and terracotta pots were not. No local-parent result can claim a shared-ID gain in this experiment. [Cold shared-backend receipt](local-parent-fixed-shared.json)

**Can we avoid creating a second ID for those recovered pixels?** We also tested a preregistered reconciliation rule on the guarded, measured-unassigned-only substrate. Before minting a new ID, check for an existing confident native owner on a matching measured envelope in an earlier, distinct view. Require another independent anchor or matching current positive pixels; withhold ambiguous or competing assignments. Native positive and tentative pixels are unchanged. On the full maze the result was **674 clean object observations, 85 stable and 14 switched changed-view pairs**, and 6/102 lifetime-pure pot pair-views. Compared with the same substrate without reconciliation (710, 86, 19, 6), **two book switches really became stable; three other switches ceased to be scoreable**. One new atlas/pamphlet false join remained inherited from the substrate. On the oblique atrium the rule repaired three individual pot switches, but it did not repair the pump transfer. This is evidence for reusing measured object identities across views, not a basis for enabling the setting globally.

[Per-route reconciliation scores, paired identity changes, compute measurements and input hashes](reconciled-envelopes-20261211.json).

## What confidence does, and doesn't, buy here

The [original CrossMaps paper, §3](https://arxiv.org/html/2606.16935v1) combines geometric observation quality, embedding agreement, temporal decay and viewpoint diversity to decide which **spatial-cell semantics** to retain. A confident observation of each of two red pots is not evidence that they are the *same* pot.

We tested a narrower adaptation: score a proposed enclosure using the two directed depth-overlap fractions, measured silhouette relief and, if available, descriptor agreement. Two distinct views and the geometric/neighbor vetoes remain mandatory. Adding this quality gate produced **identical output ownership rasters** to the corresponding unweighted arm on all four clips. This does not test the original model in full or establish that confidence is useless. A better target for confidence memory is a *part observation's membership in an object*: accumulate independent evidence for existing parents, separate uncertainty from contradiction, and revisit tentative memberships before introducing a second ID.

## Reproduce / inspect

The old optional camera overlay is no longer shipped. The ordinary local and confirmed shared ID views remain available. Archived recordings are not relabeled.

To reproduce the comparisons, use the matching `CLIP`, the frozen native feature/proposal root `NATIVE`, and the final measured-recall arm `CONTROL` (contains `rasters/` and `shared_inputs/`). Use new scratch output paths for each prediction; only compact evaluation results belong in version control:

```sh
python simulation/gazebo/probes/replay_local_parents.py predict "$CLIP" "$CONTROL" "$OUT" --native "$NATIVE" --arms history parent weighted depth depth_weighted --reference simulation/gazebo/baselines/revisable-identities-20261207/whole-measured-final-profile.json
python simulation/gazebo/probes/replay_local_parents.py grade "$CLIP" "$CONTROL" "$OUT" --arms history parent weighted depth depth_weighted --report "$OUT/scores.json"
python simulation/gazebo/probes/diagnose_parent_support.py "$CLIP" "$CONTROL"
python simulation/gazebo/probes/replay_blank_parent_envelopes.py predict "$CLIP" "$CONTROL" "$BLANK_OUT" --native "$NATIVE"
python simulation/gazebo/probes/replay_blank_parent_envelopes.py grade "$CLIP" "$CONTROL" "$BLANK_OUT" --report "$BLANK_OUT/scores.json" --compact "$BLANK_OUT/summary.json"
python simulation/gazebo/probes/replay_reconciled_parent_envelopes.py predict "$CLIP" "$CONTROL" "$RECON_OUT" --native "$NATIVE" --substrate "$BLANK_OUT/guarded_unclaimed"
python simulation/gazebo/probes/replay_reconciled_parent_envelopes.py grade "$CLIP" "$CONTROL" "$RECON_OUT" --report "$RECON_OUT/scores.json"
```
