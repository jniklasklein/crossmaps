# A second look before a second download · 15 December 2026

**Decision.** Carry the cheap local recheck into the next peer experiment. It helped even with whole images. Do not yet replace the central scheduler, claim safe decentralized consensus, or deploy automatic confirmation on this basis. Test whether objects can independently propose places in visually repetitive layouts, not whether a bigger map by itself is beneficial.

[Living handout](../../../../docs/object-guided-alignment/dist/index.html) · [First pilot and input recipe](../object-guided-alignment-20261215/README.md)

## E3 · First correct local confirmation, not just a pair in the shortlist

Three recorded Gazebo maze cutoffs, [55392](20261130-133838-55392.json), [53854](20261130-132824-53854.json) and [25713](20261129-135930-25713.json). The third has a different route through the same layout. In total 313 retained views, 8,185 exhaustive cross-pairs, 96 queries with an earlier correct fit. Reuse fixed sensor measurements, local poses and local features. No ground truth for decisions; reveal only requested RGB-D checks. Grade relative transforms at the two capture times after scheduling. Require **all** the active contributing measurements at a requester's first promotion to be correct (≤10 cm and ≤5° each). No credit for a later recovery, a provisional overlay or simply receiving the other side’s report.

Two independent requesters share a simulated half-duplex FIFO. Sweep 80, 90, 100, 110 and 120 kb/s, 5,000,000 bytes total per replay, stop 10 s after last receipt. Two checks per retained local frame **including** late nominations. Replay all policies on the same captured arrivals. Each peer starts empty. No joint solver, idle checks, radio hardware, compute latency, packet loss or protocol consensus. These 15 paired settings are three drives with correlated rates, not 15 independent samples.

| Summary / policy | ≥1 correct peer /15 | Both correct /15 | Correct peers /30 | Completed checks | RGB-D deliveries | Total wire bytes |
|---|---:|---:|---:|---:|---:|---:|
| Whole image / selective | 6 | 1 | 7 | 662 | 126 | 69,827,905 |
| Whole image / nearby | 10 | 2 | 12 | 686 | 126 | 69,831,687 |
| Whole image / depth | 10 | 3 | 13 | 694 | 126 | 69,832,623 |
| Whole image / depth + fetch | 10 | 1 | 11 | 676 | 125 | 69,875,848 |
| Compact graph / selective | 11 | 2 | 13 | 644 | 120 | 70,250,227 |
| Compact graph / nearby | 15 | 9 | 24 | 668 | 120 | 70,252,432 |
| Compact graph / depth | 15 | 9 | 24 | 724 | 120 | 70,254,919 |
| Compact graph / depth + fetch | 15 | 7 | 22 | 721 | 120 | 70,664,125 |

Zero wrong first promotions in these maze exchanges. For compact / nearby vs compact / selective, correct requesters per drive: 4→9, 4→5, 5→10 (out of ten each). At 90 kb/s both Nov 30 drives recovered from no confirmation: 2/2 and 1/2 requesters. Among the 11 already successful settings, the first correct local promotion was a median **90.467 s earlier** (7 earlier, 3 tied, 1 later by 15 ms). This is conditional, replay-clock timing; report the four additional successes separately. More checks, **not** fewer bytes: 24 extra completed checks, 2,205 more bytes across all 15; partial packets and displaced transfers count.

### What changes

- **Selective** (`reciprocal`): ordinary top two from delivered summaries, require at least three summaries each side and a reverse top-one match for a new bulk fetch. Only one outstanding per requester. Coalesce pending requests; reuse delivered images. Compact uses the earlier fixed 8-patch, 96/32-D projected descriptor recipe.
- **Nearby** (`adjacent`): after a successful unconfirmed fit, reconsider local views, even ones that arrived while the peer image was in transit. Search the last four seeds. Require a changed thumbnail (normalized mean absolute difference ≥0.12) and a local move ≥12 cm or rotation ≥6°. Prefer small translation in metres plus rotation in radians. Late checks can pair an older local capture with a newer remote capture once **both** are available.
- **Depth** (`reuse`): the existing bidirectional partial RGB-D overlap predictor ranks candidates instead of pose proximity. **Depth + fetch** (`witness`): may also buy one additional frame per seed target, drawn from a candidate's frozen original top six. A follow-up fetch is an alternative to the reverse-rank discovery guard; it never bypasses the verifier.
- At most two extra local checks and one extra request per event, within original quotas. No seeding the solver with the predicted pose. The native confirmation test requires distinct observations and agreement within 18 cm and 7°; **do not confuse this with scoring**. Follow-up selection stops on the first local promotion. Ordinary transport/check opportunities continue for accounting. Reports are fixed-size placeholders, not remote proof. `forward_hits` uses chronological queries, while `any_order_hits` also allows late nominations. Not the earlier scheduler Recall@2.

## E2 · Corroboration is not proof of uniqueness

- [Two-check diagnostic](alias-risk.json), Nov 30 only: isolate every unordered pair of passing chronological fits from the same requester, with no transport history. The native cold start would promote 2,000/4,607 both-correct pairs, 0/1,469 mixed pairs and **21/122 both-wrong pairs**. Nine of those 21 reused a single peer image, six ranked first in at least one seed direction under the depth predictor. The colour veto removed none of the 21. These are possible aliases, **not an observed failure rate**.
- [Studio and exact replica](studio.json): independent ray-rendered RGB-D with two calibrated cameras, 16 views each, fixed local origins and 2 mm drift per step. Real RGB-D verifier, but HSV/gradient regions in place of neural descriptors and persistent tracks. Both requesters confirmed correctly in every static treatment. Shift the second room by 18 m in the reference only: observations are identical and every confirmation is wrong. A wider context or explicit uncertainty is necessary. Counting more near-identical views is not a solution.
- [Moved racks](moved.json): compact / selective, nearby and depth each confirmed 8/10 peers; depth + fetch reached 10/10. Whole-image selective reached 9/10, nearby 10/10. No wrong first promotion. A new fetch occasionally helped, but it is not uniformly better.

## E4 · Larger search, fixed budget

Two separate challenges, neither a multi-kilometre trajectory nor a radio test. Correct means at least one candidate within rank K with a valid native verification inside the pose tolerance. All rankings freeze before joining labels. Summary bytes measure serialized payload if the entire peer library is present; **not RAM or network traffic**. Timings are local search-only measurements, not controlled throughput. Different probes ran under different loads. Compare vectorized whole-image times from the shortlist probes, not the slower legacy Python loop.

### Recorded descriptors

[Growth](growth.json) · [Shortlist comparison](dual.json). Insert 0, 50, 100, 200 or 354 genuine same-encoder distractors (three intermediate subset seeds) as earlier captures of a disjoint site. Deduplicate RGB and pooled descriptors from 444 captures across five Nov 24 twin sessions. Preserve prefix order for two Nov 30 drives; 64 fixed eligible queries, median peer candidates 24/27.5 → 378/381.5. One added site with repeated views, not 354 different places.

| Retrieval | Top 1 / 2 / 5 at +354 | Median search ms, two drives | Median summary MB |
|---|---:|---:|---:|
| Vectorized whole image | 58 / 59 / 60 | 0.086 / 0.101 | 0.32 |
| Compact graph | 55 / 58 / 59 | 17–19 | 0.42 |
| Full graph | 55 / 59 / 62 | 31.7 / 32.9 | 2.35–2.41 |
| Content + graph | 57 / 60 / 61 | 46–48 | not encoded |
| Rerank image top 16 | 60 / 60 / 60 | 4.71 / 5.34 | 2.67–2.73 |
| Split nominations | 59 / 60 / 61 | 7.03 / 8.33 | 2.67–2.73 |

At K=2 from empty to full distractor bank: whole image 59→59, compact 59→58, graph 61→59, content 60→59, hybrid 62→60. Image shortlist ceiling 60/64, split ceiling 61/64. The extra candidate did not help at two checks. No demonstrated growing advantage.

### Rendered lookalikes

[Fixed growth](studio-growth.json) · [Paired split](studio-dual.json) · [Perturbed transfer](studio-transfer.json). B surveys first; A revisits. 16 true peer frames plus 0/64/256/512/1,024 other-room views. 16 photos per room; every fourth interior has near-identical shelving, other racks and stock vary. Disjoint negative rooms by construction. All 256 within-site pairs checked. No simulator ID, camera pose or exact room key for ranking. These are colour/gradient patches, **not learned features or tracked entities**.

The image cascade reorders only the 16 best pooled descriptors. The alternative reserves eight slots for whole images and fills the other eight using independent patch votes, backfilling with images when necessary. Use the best-quality measured patch per local track, max cosine per target frame, reward positive contrast above the peer median or 0.55 (whichever is higher), square and sum with query quality weights. The same graph scorer reranks either shortlist. Peer track pooling and cue frequency are computed within that subset, so scores need not equal exhaustive scores. Both approaches retain **both** summary banks and perform linear scans; they bound graph scoring, not memory.

| Search at 1,040 | Original top 1 / 2 / 5 of 16 | Perturbed top 1 / 2 / 5 of 14 | Perturbed wrong room at 1 | Median / p95 ms (perturbed) | Summary MB |
|---|---:|---:|---:|---:|---:|
| Whole image | 13 / 14 / 15 | 6 / 7 / 7 | 8 | 0.20 / 0.64 | 0.85 |
| Rerank image top 16 | 14 / 15 / 15 | 8 / 8 / 9 | 6 | 3.99 / 11.53 | 3.91 |
| Full graph | 16 / 16 / 16 | 9 / 11 / 12 | 2 | 113.66 / 128.94 | 3.06 |
| Split nominations | 16 / 16 / 16 | 10 / 12 / 13 | 1 | 6.49 / 7.61 | 3.91 |

The split was designed **after** seeing a correct candidate at image rank 66 on the original test. We then locked the methods, perturbed both paths (seed 20261216, ±18 cm per axis, ±8°), moved racks on B and generated 64 different distractor rooms. Of 256 new pairs, 62 were correct; 2/16 queries had no positive and are excluded, not counted as hits. With only 16 views, image beat split 13 vs 12 at K=2. At 1,040, split retained at least one correct candidate for 14/14 vs image shortlist 10/14. For top one, 5 gains and 1 loss vs whole image; of the four split misses, three were in the right room but not verifiable. Wrong-room first choices are **not wrong map merges**.

**Interpretation:** independent nominations may help under strong perceptual aliasing, not simply as a function of size. Two small, correlated in-family probes do not demonstrate statistical generalization. Next: cross library size with distractor similarity on previously unseen larger layouts, fresh drives with real DINO/CLIP, controls without track history and equal communication budgets. Include entirely disjoint sessions. Measure wrong confirmations, abstention and time to correct alignment, not just retrieval.

## Reproduce

On `research/object-guided-alignment`, starting at `35d1fdb` **plus the active research working tree**. Receipts include source digests, cutoff/grid or render hashes. This record does not include raw recordings, model weights, scratch grids or a clean checkout of the uncommitted mapper. Python 3.11, NumPy, OpenCV. Use a fresh scratch directory, as outputs are exclusive-create. From the repository root:

```bash
P=simulation/gazebo/probes
S=simulation/gazebo/.runtime
C=crossmaps_dino_experimental
W=$(mktemp -d)
drives=()
for R in 20261130-133838-55392 20261130-132824-53854 20261129-135930-25713; do
  D="$S/$R"
  F="$C/.runtime/collaboration/benchmark-$R/evidence"
  G="$W/$R.jsonl"
  python "$P/alignment_pairs.py" "$D" "$F" "$G" --workers 4
  python "$P/benchmark_alignment_second_view.py" maze "$D" "$F" "$G" "$W/$R.json"
  if [[ "$R" == 20261130* ]]; then
    drives+=(--drive "$D" "$F" "$G")
  fi
done
python "$P/benchmark_alignment_second_view.py" studio "$W/studio.json"
python "$P/benchmark_alignment_second_view.py" moved "$W/moved.json"
python "$P/benchmark_alignment_aliases.py" "$W/alias-risk.json" "${drives[@]}"
python "$P/benchmark_alignment_growth.py" "$W/growth.json" "${drives[@]}"
python "$P/benchmark_alignment_cascade.py" "$W/dual.json" "${drives[@]}"
python "$P/benchmark_studio_growth.py" "$W/studio-growth.json"
python "$P/benchmark_studio_cascade.py" "$W/studio-dual.json"
python "$P/benchmark_studio_transfer.py" "$W/studio-transfer.json"
```

The growth probes additionally require the archived Nov 24 twin sessions listed in the input inventory. Verify hashes before comparing. The experimental receiver is in `collab_retrieval_exchange.py` / `collab_second_view.py`; the two shortlists are in `collab_shortlist.py` and `collab_dual_shortlist.py`. The latter are offline retrieval treatments only. Calling `replay_exchange(..., admission='adjacent')` without a check factory uses the native uncached verifier. We spot-checked compact depth reuse at 90 kb/s on all three drives against uncached execution. No physical rover, live ROS transport, default policy, or saved mapping session changed.
