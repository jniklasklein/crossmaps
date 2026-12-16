# E26 · Which evidence should a peer send?

17 Dec 2026 · Research replay, development data, not a coordinator change.
We froze [E25's six Outdoor drives](../object-guided-kimera-causal-20261216/README.md)
at bf4f9ce. This directory holds **aggregate** results only. There are three different tests:

* [Matcher](METRICS.md): exhaustive registration, place PR-AUC and single-thread timing.
  184/449 correct for texture then layout vs 164/449 for wide ROMAN. On the wide objects alone
  the order reverses: 12 vs 164. Neither recovered any of 29 opposite-heading pairs.
  [ROMAN inputs](ROMAN.md) describe the actual solver and the CrossMaps observations it used.
  This is not a head-to-head replay of two complete systems.
* [Exchange](exchange.json): below. Which fits survive discovery, cost and independent confirmation?
  [Peer scheduler](../../probes/graph_exchange26.py) · [packets](../../probes/graph_packets26.py)
  · [scoring](../../probes/graph_charge26.py).
* [Stress tests](STRESS.md): four-agent sparse meetings and twins on existing simulation recordings,
  bilateral **after** the survey. Remembering a contradiction helped in the hall but permissive
  confirmation failed all four moving twin negatives under their conditional bounds.
  Requiring an alternative place also discarded every isolated genuine meeting.
  Do not attribute either finding directly to the Outdoor algorithm.

## Direct pairs, not repeated votes

The first three numeric columns count distinct unordered pairs with a scored correct proof
(out of 15) at 64 / 128 / unlimited KiB credit per release and recipient. Remaining columns
are **128 only**: total decimal MB across 30 directions, proofs correct / wrong / unknown,
largest component in drives and final six-drive centre RMSE in metres (— if disconnected).
See the JSON for 256 and 512, packet breakdowns, unique factors, time to first correct
proof per pair, first decisions by direction, dense and release-time errors.

| Policy | 64 | 128 | Open | MB | Proofs | Drives | RMSE |
|---|---:|---:|---:|---:|---|---:|---:|
| frozen · Full RGB-D + both windows | 0 | 0 | 8 | 293.53 | 0 / 0 / 0 | 1 | — |
| image · DINO + RGB-D only | 0 | 0 | 1 | 295.88 | 0 / 0 / 0 | 1 | — |
| texture · Strong texture only | 3 | 8 | 8 | 169.95 | 26 / 0 / 12 | 6 | 3.95 |
| window · Both windows | 4 | 8 | 8 | 171.04 | 36 / 0 / 13 | 6 | 4.20 |
| roman · ROMAN · wide | 6 | 6 | 6 | 37.63 | 39 / 4 / 9 | 5 | — |
| roman_near · ROMAN · near | 3 | 3 | 3 | 23.29 | 11 / 0 / 0 | 3 | — |
| roman_shape · ROMAN · shape only | 6 | 6 | 6 | 7.67 | 39 / 2 / 10 | 6 | 4.38 |
| sketch · Texture sketch | 4 | 6 | 6 | 195.70 | 25 / 0 / 12 | 5 | — |
| cost · Sketch / cost | 5 | 5 | 5 | 152.55 | 25 / 0 / 12 | 5 | — |
| motion · Forecast without layout | 4 | 6 | 6 | 155.03 | 41 / 0 / 17 | 5 | — |
| active · Forecast with layout | 4 | 7 | 7 | 156.10 | 50 / 0 / 16 | 6 | 4.37 |
| reserve · Reserve discovery¹ | 4 | 7 | 7 | 197.92 | 57 / 0 / 18 | 6 | 4.36 |
| light · Reserve, no sketch¹ | 5 | 7 | 7 | 174.28 | 57 / 0 / 18 | 6 | 4.36 |
| third · Always ask for three¹ | 4 | 8 | 8 | 202.28 | 62 / 0 / 17 | 6 | 4.20 |
| extend · Optional third check¹ | 5 | 8 | 8 | 175.34 | 67 / 0 / 19 | 6 | 4.19 |
| joint · Windows + ROMAN¹ | 6 | 10 | 10 | 199.70 | 75 / 4 / 22 | 6 | 4.27 |
| four · Require four objects¹ | 6 | 10 | 10 | 199.70 | 72 / 4 / 21 | 6 | 4.26 |
| backup · On abstention¹ | 5 | 9 | 9 | 199.70 | 37 / 1 / 13 | 6 | 4.22 |
| witness · Check background¹ | 6 | 9 | 9 | 199.70 | 74 / 4 / 22 | 6 | 4.27 |
| bridge · Until the first link¹ | 6 | 10 | 10 | 195.70 | 44 / 0 / 17 | 6 | 4.25 |

¹ Exploratory after seeing earlier outcomes. No held-out site was used.
Zero scored errors is not a guarantee. A pair can have both a correct and a wrong proof.
The median first-correct time is conditional on success; missing pairs are censored,
not zero-second successes. Do not rank policies by that median alone.

### What changes the result?

* Deleting full images from the normal exchange preserves eight correct direct pairs at 128
  (171 MB) compared with unmetered E25 (1,693 MB). It does not preserve every factor.
  Strong texture alone wins final RMSE here, but provides fewer live pose estimates.
* Predicting where to look with layout helps over motion-only ranking (7 vs 6),
  not over keeping both discovery slots (8). A conditional third check raises correct
  proofs from 36 to 67 without adding a single distinct link. An always-on third slot
  costs more and gets 62. Duplicate confirmations are a poor objective.
* Wide ROMAN alongside texture and near layout finds two additional direct pairs,
  but one marginally out-of-tolerance factor (1.020 m) occurs in four proofs.
  More objects, fallback on abstention or requiring separate texture support
  did not eliminate all failures. The exploratory **bridge** buys wide ROMAN only
  until the first direct proof per direction. It preserves all eight window pairs
  and adds acl_jackal2–sparkal2 and acl_jackal–sparkal2. The ten first decisions
  comprise nine correct and one unknown; each pair eventually has a correct proof.
  Of 56 unique factors, 51 score correctly (0.379 m / 0.815° RMSE), five lack labels.
* Bridge costs 195.70 vs 171.04 MB, or 19.57 vs 21.38 MB per correct pair.
  **Coverage, not accuracy:** 4.25 vs 4.20 m final; 8.13 vs 7.97 m release-time
  relative translation RMSE on the same 684 scored opportunities (18 more unlabelled).
  Keep both controls and test transfer before adoption. See [next protocol](TRANSFER.md).

## Protocol

570 receipt-ordered centres from six recorded drives on parallel virtual clocks.
Only released summaries enter each peer catalogue, including ties on the same tick.
The E25 past-only local motion, camera inputs, trailing windows, release times,
DINO top-two schedule (5,644 directed requests before budget limits, unless ranking
changes) and incremental pose backend are fixed. The unrestricted frozen replay
must reproduce E25's rows and proofs. For forecast, reserve, extend and bridge we
remove the suffix at 25/50/75% and assert the same request trace and proofs.
Precomputed deterministic pair fits are read only for affordable requests, not used
to choose them. The scorer loads references after validating prediction hashes.
Follow-up *policy development* did see earlier scores, even though the replay is causal.

One publisher earns 64/128/256/512 KiB, or open credit, for each newly released
snapshot **per recipient**. Credit carries over independently. Charge both requests
and returned bytes to that lane. Include the DINO index, poses, timestamps, calibration,
packet headers and response lengths; full images use actual NPZ size. Other packets:
64×48 gray for the view test, near/wide vertices with backing capture IDs, compressed
8-bit SIFT codes with exact RootSIFT reconstruction, 3D points and owners, or the
solver-specific object packet. Pay for unsuccessful matches too. If insufficient
credit, skip before solving; cached payloads cost nothing to repeat. This models
instantaneous application messages and an unbounded recipient cache. It excludes
transport overhead, outages, retransmissions, actual inference latency and distribution
of graph updates. The pose backend is shared; this is not deployed decentralized SLAM.

The sketch counts distinct 16-bit words in four independent tables per descriptor.
Predict overlap within 10 m under up to three prior placements. Weight co-located
landmarks (<1 m, width difference <22 cm, height difference <45 cm) by support
n/(n+2), and reward differences across placements. Divide by estimated uncached
cost clipped to 64–128 KiB. The active arm reserves one slot for DINO; reserve/light
retain both DINO slots when no placement predicts overlap; extend appends at most one.
These heuristics order requests only. Joint policies replace wide layout with ROMAN,
never mix channels within a proof, and retain texture and near layout. Bridge stops
requesting and using ROMAN on subsequent queries in the proven direction only.

E25 requires two same-channel, same-direction fits, four distinct centres, disjoint
backing captures for submap fits, a changed view and agreement within 18 cm / 7°
at endpoints. Texture proof range ≤10 m. Score both fits at ≤1 m and ≤5°. Unknown
does not count as correct. Final trajectory uses one rigid fit without scaling over
566 labelled centres; release-time estimates use a peer no older than 500 ms, each
pose at its own exposure time. Never use final trajectory corrections for live scores.

The seals contain wall seconds per sweep arm and peak process RSS (Darwin bytes,
0.66–1.37 GiB per replay job, not model/GPU or per-robot memory). Load, batching,
precomputed predictions and pair caches vary; use the prebuilt-pair CPU sample
in METRICS for matcher cost, not this sweep for deployment throughput.

## Reproduction

Use the [E25 environment and private job](../object-guided-kimera-causal-20261216/README.md)
as JOB, with its receipt-ordered data and corrected motion. Keep BLAS and OpenMP
single-threaded. Follow [ROMAN](ROMAN.md) for ROMAN_OUT (including near, wide and
shape-only rows and serialized sizes). LABELS is the six reference CSV directory,
OUT a new working directory. Keep both out of the repo. Use the same probe imports
as E25; create OUT first and leave its subdirectories absent. From the repo root:

```sh
p=simulation/gazebo/probes
REPORT=simulation/gazebo/baselines/object-guided-kimera-exchange-20261216
python3 -m unittest test_graph_exchange26 test_graph_stream25 test_graph_rerank25 test_graph_search25 graph_roman26_tests graph_metrics26_test graph_stress26_test
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/wire" --modes frozen image texture window sketch cost active
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/motion" --modes motion --reuse "$OUT/wire"
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/reserved" --modes reserve light --reuse "$OUT/wire"
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/three" --modes extend third --reuse "$OUT/wire"
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/solver" --roman "$ROMAN_OUT" --modes roman roman_near roman_shape
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/joint" --roman "$ROMAN_OUT" --modes joint four backup witness
python3 "$p/graph_exchange26.py" "$JOB" "$OUT/bridge" --roman "$ROMAN_OUT" --modes bridge
python3 "$p/graph_charge26.py" "$JOB" "$LABELS" "$OUT/wire" "$OUT/motion" "$OUT/reserved" "$OUT/three" "$OUT/solver" "$OUT/joint" "$OUT/bridge" --check "$REPORT/exchange.json"
```

42 tests passed. The scorer rechecked all 100 combinations against the stored aggregate.
It compares the scores, cohort and references, not run-specific timings. For a new
study use `--out` at a new path rather than overwriting this development report.
The private research brief renders a compact projection: verify its 64/128/256/512/open
selector against the corresponding arms and re-run the offline builder twice.
