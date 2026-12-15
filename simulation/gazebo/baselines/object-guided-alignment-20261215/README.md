# Object-guided alignment · 15 December 2026

**Decision:** keep the existing central scheduler and rendezvous refinement. The interesting result is selective transmission when evidence is expensive, not a clear advantage from long-term IDs. Treat this as exploration on two drives of **one known maze**, not an evaluation on unseen environments.

[Living plan](../../../../docs/object-guided-alignment/dist/index.html) · [97 frames](20261130-133838-55392.json) · [110 frames](20261130-132824-53854.json) · [Track stress](tracks.json) · [Separate-room control](negative.json)

## E0 · What could have worked?

Using the terminal cutoffs (not all parked frames), order each rover's measurements by coordinator receipt. Pair each query only with earlier peer frames. Run the fixed native RGB-D verifier in auto mode on **all** such pairs. Require successful verification **and** ≤10 cm, ≤5° against the independent camera transform at the two capture times. Report a depth proxy separately: sample every 12 pixels, project with truth and require <15 cm residual for ≥25% of depth points in each direction. Low proxy is not proof of no overlap.

| Drive | Frames | No peer | Low proxy, no hit | Overlap, no correct fit | Verifiable queries | Correct / verified / all pairs |
|---|---:|---:|---:|---:|---:|---:|
| 55392 | 97 | 1 | 56 | 7 | 33 | 103 / 115 / 2,352 |
| 53854 | 110 | 1 | 64 | 14 | 31 | 86 / 106 / 3,024 |

Truth covers all 207 captures. No label, shared entity, world pose or final-graph membership feeds online ranking. Reuse original local descriptors, poses and surface IDs; start new retrieval and pose graphs. The original sensor/perception pipeline is **not** rerun. An exhaustive scratch grid memoizes expensive pair checks; the backend receives only requested results. The named offline oracle spends at most two checks on already available correct pairs in ID order: an upper bound on query recall, not on downstream accuracy.

## E1 · Ranking vs actual checks

Scores are counts out of 64 eligible queries, not independent samples. The scheduler need not follow a single ranking. The two right columns count **measurements**, not queries; multiple measurements may come from one query. No wrong loop was active at a sampled post-ingest state in these maze replays. Within-ingest transients aren't sampled.

| Policy | Hits @1 / 2 / 5 | Scheduled hits 55392 + 53854 | Checks | Correct / verified | Ever active |
|---|---|---|---:|---:|---:|
| Existing scheduler | — | 30 + 31 | 406 | 82 / 94 | 52 |
| Existing content, no scheduling | 59 / 60 / 61 | 30 + 30 | 406 | 105 / 119 | 63 |
| Global pooled DINO | 58 / 59 / 63 | 30 + 29 | 406 | 103 / 118 | 62 |
| Segment votes | 56 / 59 / 62 | 30 + 29 | 404 | 102 / 111 | 58 |
| Object memory | 55 / 59 / 62 | 30 + 29 | 404 | 102 / 111 | 58 |
| Graph | 59 / 61 / 62 | 31 + 30 | 404 | 103 / 110 | 60 |
| Hybrid | 61 / 62 / 62 | 31 + 31 | 406 | 107 / 120 | 62 |
| Hybrid + diversity | 61 / 62 / 62 | 31 + 31 | 406 | 65 / 74 | 37 |
| Hybrid + disagreement | 61 / 62 / 62 | 30 + 31 | 344 | 66 / 74 | 37 |
| Offline oracle | 64 / 64 / 64 | 33 + 31 | 111 | 111 / 111 | 62 |

Up to 24 surface observations per capture, quantized DINO/CLIP, quality and commonness weights. Objects add one-to-one votes per local track, up to three diverse prototypes and 60:40 direct vs best pooled similarity. Graph adds relative distances and depth ordering. Hybrid sums reciprocal ranks of graph and content. Second-slot policies preserve the discovery slot. The disagreement selector uses both stored RGB-D images centrally, **not** free remote evidence. Additional median hybrid nomination cost vs content was about 6 ms per query on this machine; excludes perception, checking and optimization. Runs overlapped; these are indicative timings, not throughput claims.

- Confirmation took **11.720 / 15.573 s** from the first verifiable opportunity for every arm including oracle. This is original receipt-clock time, not simulator or compute latency. No idle work. Common settings isolate ranking: perspective passes, extra rendezvous refinement, material veto and strict retry off. Two checks maximum per arrival.
- With only rendezvous refinement restored, final latest-keyframe relative translation error went from **13.1 / 15.3 cm to 1.3 / 0.4 cm** (scheduler) and **13.4 / 15.5 cm to 1.3 / 0.4 cm** (hybrid). Even then, latest-pair errors exceeded tolerance on 6/75 and 29/81 aligned updates (hybrid: 7/75 and 30/81). These are separate capture times, **not** simultaneous robot localization or trajectory RMSE. The original backend with recorded settings and direct, uncached verification reproduced the scheduler's endpoint and correct query counts.
- Delay A or B by 120 s, then by 600 s (fully sequential). Change only receipt order and regrade in the new direction. Hybrid gained 1/0 and 1/0 queries over content (A/B delay at 120 and 600 s on 55392); 2/2 and 2/2 on 53854. No losses. Correlated retrieval-only stress tests.
- Reset retrieval IDs each frame: graph still 61/64 at K=2. Simulated neighbouring track merges: 60/64. Remove about one third of patches, three seeds: 60, 56, 58 with or without track memory. Source features themselves can contain prior segment history. This does not show IDs are useless for scene graphs.


## E2 · What if every candidate agrees but is wrong?

Clean text-and-paint twin trial 10174: restrict to the certified disjoint hold, 3 + 4 frames. All 12 cross-pairs passed geometry, wrong by at least 8.21 m from the route and camera bounds. All nine policies checked ten; each had a false provisional overlay at 2/7 updates but zero confirmed loops. No rival pose emerged for disagreement ranking. The existing opt-in material contradiction check vetoed all 12 and removed false previews. It rejected 0/189 correct and only 2/32 wrong maze verifications in a separate audit. No dense twin truth, recovery intervention or moving-object conclusion.

## E3 · What fits through the link?

Two isolated indices and a simulated shared FIFO channel. Only delivered summaries are visible. Charge headers, calibration, retries, losslessly compressed RGB-D and padded result reports. A fetch can support multiple queries. Each requester replays its own checks in availability order until first native corroboration; it cannot pool the other peer's successes. Returned reports do not count as evidence. No physical link, distributed pose optimization, propagation delay, compute latency or two-way agreement claim.

Budget 2, 100 kb/s, 5,000,000 bytes per drive, deadline ten seconds after last original receipt. One distinct bulk request outstanding **per requester**. Require three summaries on each side and a reverse top-one match for a new fetch. Cache and pending hits are reusable. The compact graph retains up to eight observations, using a fixed signed sketch of 96 DINO and 32 CLIP dimensions and int8 quantization.

| Policy | Timely hits / 33 | Timely hits / 31 | First local correct confirmation from start |
|---|---:|---:|---|
| Immediate top-two, all descriptors | 0 | 0 | Neither |
| Selective global | 9 | 0 | A at 456.5 s / none |
| Selective full graph | 0 | 0 | Neither |
| Selective compact graph | 11 | 6 | B at 287.7 s / A at 300.6 s |

At 80/90/100/110/120 kb/s, global covered 10/9/9/9/6 and compact 15/14/17/12/12 of 64. One or more peers confirmed correctly in 5 vs 7 of ten reused drive-rate combinations. **At 90 kb/s compact confirmed neither drive.** Budget and arrival-order interactions matter. Without the extra byte cap, compact at 100 kb/s got 11 + 8. Don't conflate these conditions. See `radio_trials` for 95 trials/drive and `diagnostics.rates` for sensitivity.


## Reproduce locally

Starting point: `3c8d9cc` on `research/object-guided-alignment` **plus the active uncommitted mapper**. See code SHA-256s, ordered capture digests, cutoff, truth and effective settings in the receipts, not only the Git revision. The direct original backend digest starts `c95a4580`. Preserve a copy of the pre-treatment collab modules for exact native-control replay. Inputs are local, not bundled. Use Python 3.11 with NumPy and OpenCV (tested in ros_humble_env). The paths below are relative to the repository root; CLI outputs are exclusive-create.

```bash
P=simulation/gazebo/probes
S=simulation/gazebo/.runtime
C=crossmaps_dino_experimental
R=20261130-133838-55392  # repeat with 20261130-132824-53854
D="$S/$R"
F="$C/.runtime/collaboration/benchmark-$R/evidence"
W=$(mktemp -d)
G="$W/pairs.jsonl"
python "$P/alignment_pairs.py" "$D" "$F" "$G" --workers 4
python "$P/benchmark_alignment_exchange.py" "$D" "$F" "$W/flow.json" --budgets 1 2 5 --modes global segments objects graph compact --flow
python "$P/benchmark_alignment.py" "$D" "$F" "$G" "$W/main.json" --radio "$W/flow.json" --trace "$W/trace.json"
python "$P/benchmark_alignment_refinement.py" "$D" "$F" "$G" "$W/refinement.json"
python "$P/benchmark_alignment_peer.py" "$D" "$F" "$G" "$W/flow.json" "$W/peers.json"
python "$P/benchmark_alignment_rates.py" "$D" "$F" "$G" "$W/rates.json"
python "$P/benchmark_alignment_offsets.py" "$D" "$F" "$G" "$W/offsets.json"
python "$P/benchmark_alignment_tracks.py" "$W/tracks.json" --drive "$D" "$F" "$G"
PYTHONPATH="$C" python "$P/benchmark_alignment_native.py" "$D" "$F" "$W/native.json"
T=20261124-145751-10174
python "$P/benchmark_alignment_negative.py" "$S/$T" "$S/archived-recordings/benchmark-$T/evidence" "$W/negative.json"
```

Prefix the native command's PYTHONPATH with the frozen pre-change module directory to use the original backend. Repeat `--drive` for the combined track report. Saved receipts combine main (without duplicate exchange rows), native, offsets, refinement, rates, and the peer-enriched exchange rows. Only hashes and summaries are included, not pixels, raw evidence, query traces or scratch pair grids.

To opt in for a live **simulator benchmark**, add `--retrieval-mode hybrid` to the normal benchmark command; use `multicue` for the original control. Research modes disable idle/backfill work. The link budget and compact codec are offline treatments, not live ROS transport settings.

**Next test:** reserve bandwidth for a second independent witness, score withdrawal and false exposure, compare against similarly compressed whole-image and no-memory alternatives, then freeze before new layouts and physical trials. No SALAD comparison, SOTA claim or statistically independent generalization yet.
