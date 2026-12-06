# Chronological, independent measured parts (simulation experiment)

**Result:** a measured part can support an object missed by native shared IDs, without promoting its entire local owner. Both fixed maze replicates go from 20 to 28 of 48 jointly visible furnishings when counting distinct GT objects with either a native ID or a correct independently witnessed part. Seven additional objects in each replicate have at least one corroborated part with neither detected neighboring-instance spill nor conflicting track labels. **These are coverage unions, not 28 canonical object IDs.** No graphs, recordings, rendered feed IDs or simulator defaults are changed.

| Retained captures | Native reference | Confirmed part pairs | Correct furnishing pairs / distinct | Scored wrong / unscored / structural¹ | Already covered by native / duplicate parts on newly covered objects |
|---|---|---:|---:|---:|---:|
| Nov 29, 97 | Actual, 20/48 | 30 | 26 / 21 | 0 / 3 / 1 | 17 / 1 |
| Nov 28, 115 | Reconstructed same-policy reference, 20/48 | 29 | 27 / 22 | 0 / 0 / 2 | 19 / 0 |

¹ Structural or not independently jointly visible, not counted as a correct furnishing. No mixed-label track among the accepted pairs, but five pairs in each trial had a sample footprint with significant second-object support; three of the five fresh pairs, and all five repeat pairs, were majority-correct furnishing pairs. Never equate zero wrong majorities with zero bad pixels or flawless precision.

Fresh: terracotta pots 1 and 2 had separate clean measured parts; pot 2 was newly covered. Fresh had no independently corroborated crate part and its can part had spill. Repeat: pot 1 and the can were new and clean, the crate was new by majority but had spill. No pot-to-neighbor association was scored. This does not establish safety for other rooms.

## Deduplication ablation

A compact part can be part of a correct existing object. A second useful part should not create a second object ID. Veto-only experiment: project each existing source-local owner's real points onto its captured image, drop samples failing the measured depth test; mark a collision if at least eight owned points fall on the current measured part and at least 32% of that footprint lies within 2.5 stride-four pixels of those points. Do **not** fit an owner hull, transfer pixels, relabel a segment or mutate either graph.

| Policy: veto on either source | Fresh surviving / newly covered / redundant furnishing IDs² | Repeat surviving / newly covered / redundant furnishing IDs² |
|---|---:|---:|
| No veto | 30 / 8 / 18 | 29 / 8 / 19 |
| Any capture-time local owner, one contact | 0 / 0 / 0 | 0 / 0 / 0 |
| Any capture-time local owner, two contacts with same owner | 0 / 0 / 0 | 1 / 0 / 0 |
| **Terminal** confirmed canonical owner, one contact | 12 / 8 / 2 | 11 / 8 / 2 |
| **Terminal** confirmed canonical owner, two contacts with same owner | 12 / 8 / 2 | 11 / 8 / 2 |

² Redundant = all majority-correct furnishing part IDs minus the number of distinct targets added over the reference. For the terminal single-contact comparison, fresh has 10 correct furnishing pairs and 2 unscored; saved has 10 correct and 1 structural. A blanket source-local exclusion drops valid evidence simply because a source already owns that object. A currently-confirmed-canonical-only collision guard is worth investigating separately; these recordings store the terminal native registry, not a full capture-by-capture history of native acceptance and retraction. The two residual redundant part IDs per route are sufficient reason not to publish the surviving parts as new canonical objects.

## New route with actual native ownership transitions

The separate **111-capture run** `20261129-124043-21109` recorded 122 native owner deltas, digest-bound to identical capture IDs in identical order. The same previously specified single-contact exclusion ran against **actual then-active native owners**, not terminal decisions. See `causal-native-visibility-20261129-124043.json` for all witnesses, measured point votes, transitions and two digests. This file grades an offline causal stream against a new real Gazebo capture; the head did not run inside the dashboard.

* Terminal: native **16/48** distinct furnishings; nine surviving part candidates → **22/48** union. Seven furnishing pairs were correct by both their per-capture votes and the pooled measured pixel votes independently on both sources; two were unscored and none scored wrong. Six were distinct new furnishings, five without detected contact with neighboring instances. One correct part duplicated an already-supported object. Three candidates had neighbor spill, including one correct majority on a book. Without any native collision exclusion: 26/48 union but 14 redundant IDs, four unscored, and six with spill.
* Capture-time: 22 candidates were visible at some time. At first display 18 graded as correct using source pixels captured only up to that point, four unscored, none scored wrong. Three of these new part labels duplicated an already-supported native object at that instant (by both rovers' raw native source votes, not inferred retrospective membership). There were 15 visible→hidden transitions and three hidden→visible transitions under real native acceptance/retraction; neither switch creates or merges an object.
* The neighboring `terracotta_1` and `terracotta_2` each add their own clean, distinct part at the end. The watering can had a correct measured part at first display (capture 103) and later stopped needing its separate part display under the native collision veto. No new terminal crate or can part; do not credit them as extra IDs.

## Causal decision and resource scope

* Use retained frames in original arrival order. Only current RGB-D, camera matrix, capture-time local pose, source, normalized thumbnail and captured descriptor are passed to the estimator. No terminal/shared map transform, RGB-D verification history, native object IDs, simulator geometry or GT labels enter the part tracker. The frozen list of capture IDs defines the cohort; selection by the recording's retention policy is not replay of every original exposure.
* Detect compact, salient RGB-D foreground parts; discard unmeasured pixels and overlapping alternative masks, keep at most 24 per frame. Each independent source-local ID has birth and last geometry, an ambiguity margin, cap 128/source, and TTL 90 source seconds. A part mask is a sparse stride-four capture-time footprint, **not** full-resolution or whole-object ownership.
* Per incoming capture, propose at most two earlier peer images from 18 recent peer captures, by recency and frozen appearance descriptor. Recompute independent metric RGB-D registrations. Require reciprocal unambiguous bilateral measured surface contact, then agreement across **four separate captures**, viewpoint/image change, and mutually consistent transforms. Geometry and object measurements use the same sensors; these are independent captures, not guaranteed disjoint pixel support. A second corroborated competitor retracts both decisions. No competitor retraction occurred in these two trials; the competing-identity scenario is tested synthetically.
* The head may emit a reversible decision and current measured footprints before seeing the next capture. With `collect_evidence=False`, no unbounded assessment log is retained. Fixed per-trial bounds: two source sessions; 18 recent peer frames/source; 512 pending part pairs, eight small pose/thumbnail witnesses per pair; 128 corroborated pairs including conflicts. Camera registrations: fresh 46 of 186, repeat 37 of 220. Prediction cost in the recorded comparison: ~0.62 and 0.57 s/retained capture on this Mac, excluding recording load and GT grading. These are offline costs, not live latency or memory benchmarks.
* GT from the original capture time grades distinct targets and spill after predictions freeze. The existing-ID comparator for 115 is reconstructed on the same recorded measurements; **not** what the older dashboard showed live. The two routes are replicate acquisitions of the same maze, not an unseen environment.

## Reproduce (no dashboard or ROS required)

From repository root, with the collaborative-perception Python environment active:

```sh
python simulation/gazebo/probes/stream_part_collisions.py \
  simulation/gazebo/.runtime/20261129-121248-18003 \
  --baseline simulation/gazebo/baselines/maze-v1-20261128/dense-owner-binding-live-v2.json \
  --output /tmp/crossmaps-parts-fresh-comparison.json
```

For the 115-capture run substitute `20261128-170245-54430`, `dense-owner-binding-repeat-v2.json`, and a different fresh output path. Requires the preserved run, evidence directory, evaluation SDF and dependencies; the saved baseline names are used **only for evaluation**, never for matching. Output must be a new path outside recordings. No renderer, simulator, robot or network process is started.

For a *new* completed maze run, omit `--baseline` to evaluate its actual frozen native decisions. If the run includes complete digest-bound `post_capture_confirmed_owners_v1` telemetry, the `causal_native_active` arm checks contacts from raw capture-time source pixels against the native owner set that actually existed after each capture. It hides on native confirmation, can show again if the native relationship is revoked, and retracts on part-identity conflict. The JSON records the transitions plus the part's source-pixel and capture votes available at the **first visible capture**; terminal metrics are separate. A missing history, wrong ordering/size, incomplete cohort, or reconstructed native comparator gives no causal score rather than substituting terminal owners. A bad estimator-cutoff digest is rejected. With `--original` a previous same-cohort assessment can be reused; omit it for fresh point-vote diagnostics.

Checked-in results: `stream-parts-{live,repeat}.json` (individual links, their four capture witnesses, acceptance timing and scored purity); `stream-part-collisions-{live,repeat}.json` (vetoes, withdrawals and duplicate counts). Tests: `python simulation/gazebo/test_stream_measured_parts.py`. No production integration is selected.
