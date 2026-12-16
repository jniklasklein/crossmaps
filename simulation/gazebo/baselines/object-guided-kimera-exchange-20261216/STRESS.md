# E26 stress transfer · what should a pair buy after a plausible fit?

**One conclusion survives the budget sweep:** a later plausible fit should not silently erase an earlier spatial contradiction. On Transfer Hall, remembering that contradiction *for the same two local visits* removed a failure mode of repeated checking. It did not establish safety on real robots. Predicting which witness to fetch helped only under the tighter budget.

This is a **separate post-survey stress experiment**, not the causal Kimera method. Both owners have closed archives at contact. Neither sees the other's RGB-D or part samples unless charged for them. The third and fourth rovers do not vote. The replay simulates bilateral decisions, not a radio deployment, an online PGO or four independent surveys. No change to the live coordinator.

## Sparse four-rover Transfer Hall

[Nominal results](stress-terminal.json) · [2× noise](stress-double.json) · [Twin controls](stress-twins.json) · [Source](../../probes/graph_stress26.py)

Take [E5's corrected 320 m grid](../object-guided-terminal-20261215/README.md), 120 RGB-D captures at controlled stops, frozen features and 5,392 native verifier outputs. [E6](../object-guided-sparse-20261215/README.md) removes one whole visit at selected missing meetings. Reuse 74 sparse cuts, plus the full control and two disconnected controls scored separately. Impose E6 local motion noise before withholding; no refusion. A robot's poses and local part hypotheses can therefore carry effects of the original survey. Each of six unordered pairs decides once, independently, for each of ten 1× draws (seeds 0–9). No robot receives the intended topology, site ID or an inter-robot pose.

The table reports **correct / wrong** first decisions; other cases defer. A correct certificate requires **both** camera measurements within 10 cm and 5° of their respective ground truth. Sparse: 2,760 present meeting cases, 1,680 absent. Cases are heavily correlated: 444 presentations per seed collapse to 102 distinct pairs of retained archives (54 present, 48 absent), **six** genuine physical meeting sites. These are counts, not independent samples.

| Cap per pair | DINO + geometry | + parts | Rival + passive | Rival + adaptive | Passive + memory | Adaptive + memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| 2 MiB | 1,150 / 1,292 | 1,250 / 0 | 1,576 / 0 | 1,756 / 0 | 1,576 / 0 | 1,756 / 0 |
| 4 MiB | 1,362 / 2,714 | 2,048 / 502 | 2,648 / 0 | 2,474 / 40 | 2,760 / 0 | 2,760 / 0 |
| 8 MiB | 1,434 / 3,002 | 2,350 / 530 | 2,760 / 280 | 2,760 / 280 | 2,760 / 0 | 2,760 / 0 |
| Uncapped | 1,434 / 3,006 | 2,622 / 1,244 | 2,760 / 280 | 2,760 / 280 | 2,760 / 0 | 2,760 / 0 |

- At 2 MiB, adaptive + memory wins 180 net cases over passive + memory. At 4 MiB, both recover all nominal meeting cases; mean cost across present **and absent** cases is 1.398 and 1.399 MiB respectively. Without memory at 4 MiB, adaptive is worse on both counts. At 1 MiB the two-capture proof never fits.
- All 280 wrong uncapped rival-screened decisions occur where the intended meeting is absent. A costlier search can keep retrying the same place after earlier measurements contradicted it. **Exploratory follow-up:** after seeing the nominal failures, we added visit-pair memory in both arms. At 4 MiB the full control gave 60/60 correct and disconnected controls 0/120 wrong for both memory arms.
- New noise draws on the **same images**, doubled drift scale and seeds 20–29: at 2 MiB, adaptive + memory 1,302 / 0 versus passive + memory 1,188 / 0. At 4 MiB the ordering reverses: 2,622 / 0 versus 2,714 / 0. Uncapped without memory both have 280 wrong again. Scale and seed change together; this is a stress check, not an isolated drift effect.
- Deduplicating identical bilateral inputs per seed (`unique`): at 2 MiB nominal adaptive + memory wins 364 vs 339 of 540 contacts, at 4 MiB both win 540 and accept 0/480 absent. With 2× drift at 4 MiB this becomes 513 adaptive and 531 passive, both with zero wrong. Repeated inputs are not the only source of correlation: every draw reuses the same photos.

## What if there is no competing place?

[All isolated-visit controls](stress-isolated.json) · [Archived twin drives](stress-twins.json)

**Transfer Hall with one visit retained at each endpoint.** Enumerate *all* 337 cross-owner visit combinations per nominal noise draw before scoring. The six true meetings appear among 331 nonmeetings. At 4 MiB over ten draws, each of the geometry, parts, passive + memory and adaptive + memory arms recovered 60/60 true cases. The wrong counts on the 3,310 nonmeeting cases were **462, 57, 13 and 14** respectively. The strict arm prevented all mistakes by also declining every real meeting. A perfect absence of false confirmations can be vacuous.

**Twin controls.** Four historical two-rover drives, using [the archived windows](../../probes/challenge_twins.py) and [E14's moving negative envelope](../../probes/dense_twins.py). One decision per slice; the slices overlap. Uncapped:

| Slice | Passive + memory | Adaptive + memory | Require a rival |
| --- | --- | --- | --- |
| Hold | 4 deferred | 4 deferred | 4 deferred |
| Hold + 5 s turn | 2 wrong, 2 deferred | 2 wrong, 2 deferred | 4 deferred |
| Moving before exit | 3 wrong, 1 unknown | 4 wrong | 4 deferred |
| Gallery | 3 unknown, 1 deferred | 3 unknown, 1 deferred | 4 deferred |
| Route survey | 1 unknown, 3 deferred | 1 unknown, 3 deferred | 1 unknown, 3 deferred |

All moving errors already appeared by 2 MiB. The two turn errors appeared by 4 MiB. There was **one visit per owner** in every window except the route; those windows cannot pass a strict rival requirement. The route uses the E9 survey filter (168/348 captures retained; three local visits per trial, not full trajectory coverage). In particular, three gallery acceptances are **not** three successes. Telemetry is incomplete. Either wrong measurement suffices for a wrong certificate, while two known correct measurements are required for success. Moving verdicts rely on the conditional E14 bound (0.50 m/s, 0.30 s checkpoint skew and archived RPE), not dense simulator truth. Without that assumption, do not claim those measured error counts.

The key risk is an apparently self-consistent view with no contradicting surfaces or no rival visible yet. Memory helps only after a contradiction arrives, not if two bad fits agree first. This permissive transfer deliberately differs from the original E8 guard and from the Kimera lanes. It does **not** establish that the main E26 method produces these confirmations.

## Decision and cost model

1. **Catalog.** Each peer sends one serialized row per retained capture in both directions. Count the ID, owner, feature space, replay time, resolution, payload sizes, 64-bit calibration and local pose, 384 FP16 pooled DINO features and 72 FP16 HSV histogram values. Group same-owner poses within 4 m using E6's transitive-clique test. No global scene coordinates. Use the two highest-DINO earlier views of the other owner for each query, then process that menu by decreasing DINO score across directions. Sorting after contact, not online at each acquisition, is deliberate.
2. **Verify.** The requester receives a lossless compressed peer image and depth with intrinsics. As in E5, check at least 12 native RGB-D inliers, overlap ≥0.25, RMSE ≤0.065 m and all native gates. Geometry accepts only two successful checks in one direction, same two local visits, **four** different exposures and a native promotion (≤18 cm / 7° agreement, ≥12 cm or ≥6° view change on at least one side and thumbnail change ≥0.12). Stop at the first qualifying certificate. This is a DINO retrieval control, not a pure geometry method.
3. **Parts.** For every requested peer image add the E5 compressed compact part samples and owner IDs. Apply the pairwise E2 conflict triangle from the observed RGB-D and transmitted parts; require agreement between the decoded and original veto. A scene contradiction only vetoes; silence is not positive support. No history bank or depth-only veto.
4. **Rivals.** Before requesting, the passive and adaptive arms screen each candidate visit pair. Require mean bidirectional nearest-view cosine *distance* (equal DINO and color when color is measurable) ≤ half the best alternative distance from either endpoint to another retained bilateral visit. Main arms do not veto on missing alternatives. This differs from [E8](../object-guided-active-20261215/README.md), which requires a rival. The strict single-place control restores that requirement with passive + memory.
5. **Witness.** After a successful primary check all arms may request one unused corroborating pair from those visits before resuming the menu. Both exposures must change by ≥12 cm. Passive, geometry and parts use highest DINO. Adaptive uses expected 8×6 tile coverage from the requester's sparse depth under the seed fit, times (1 + smaller baseline capped at 1 m), times (1 + positive image cosine advantage over the best external visit image / 0.05), divided by incremental wire bytes. It never consults a candidate's undelivered geometry. Any paid independent anchor within these visits can support the witness.
6. **Memory.** A contradiction on a paid, verified pair stops further attempts for those same two visits in both directions. It does not withdraw earlier decisions or globally blacklist either place. This changes future purchases *as well as* eligibility. A wrong initial pose or a changed room can also create a contradiction; no permanent ban is warranted.
7. **Budget.** A bilateral cap covers catalogs, requests, image replies including optional parts, and fixed-size receipts reserving a status byte and two 3×4 double transforms. Payloads use the E5 evidence container with an identity placeholder for the pose sent separately in the directory. Include 36 B per 1,200 B fragment. Count failed requests. Cache a delivered packet only for its recipient within that decision. Truncate each policy's trace before the first transaction that would exceed credit; no partial or overshooting verification counts. These are serialized content lengths plus modeled headers, not measured network traffic, elapsed time or consensus. Scores are joined after traces are frozen. JSON counters omit zeros.

## Reproduction

Use the project's simulation Python environment, the unchanged E5 wide archive (`WIDE`) and original Gazebo archives (`RUNTIME`, including `archived-recordings`). Write to a new scratch directory `OUT`. The output contains aggregate counts, paired transitions, and blind trace/asset digests only. Archive inputs and model caches stay local.

```bash
P=simulation/gazebo/probes
python "$P/graph_stress26_test.py"
python "$P/graph_stress26.py" terminal "$WIDE" "$OUT/stress-terminal.json"
python "$P/graph_stress26.py" terminal "$WIDE" "$OUT/stress-double.json" --seed0 20 --scale 2
python "$P/graph_stress26.py" isolated "$WIDE" "$OUT/stress-isolated.json"
python "$P/graph_stress26.py" twins "$RUNTIME" "$OUT/stress-twins.json"
```

See [the transfer protocol](TRANSFER.md) before testing on new scenes. The next useful evidence is a predeclared single-place positive *and* hard negative with trustworthy camera ground truth. Treat missing rivals as uncertainty and ask for evidence outside the ambiguous locality; do not infer safety from a zero-error sweep.
