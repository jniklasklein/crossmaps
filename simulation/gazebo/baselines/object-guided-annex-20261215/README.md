# E2–E4 · Retrieval in a 17-room Gazebo archive

15 Dec 2026 · Development only · One fixed environment, one shared room, 12 correlated queries. No change to live defaults. See the [living plan](../../../../docs/object-guided-alignment/dist/index.html#e4) and [implementation gates](../../../../docs/object-guided-alignment/dist/index.html#boundaries).

**Result.** With 72 peer views, reranking the closest 16 images by measured object layout found one extra query at two checks, and reduced wrong fits from six to one. The independent 8 + 8 shortlist did not improve query coverage. When the shared room was absent, all four approaches could falsely corroborate a room containing similar shelves. More locally consistent evidence can repeat the same error. Where the index lives matters, too: sending 12 queries to the owner rather than copying all 72 summaries preserved every top-two decision while cutting cold-start traffic for the reranker.

## Experiment unit

- 85 × 8 m, 17 connected open-top rooms. One reference, eight with the same shelving but different stock and props, eight with different furnishings. Same sweep, floor, light and orientation across distractors. Seed 2601215. No replicated image files.
- Two calibrated CAD rover rigs. 8 reference poses on B, 12 reversed and jittered on A, 4 per distractor on B. Telemetry bracketed timestamp-matched RGB and depth after ≥ 400 ms of stable placement. 960 × 540 RGB-D, bridge JPEG and depth round trip. Truth is measured optical pose, not the set-pose request. Each robot and room starts a new coordinate origin with ideal commanded local motion. This **is not a drive**, SLAM evaluation or navigation trial.
- Each block starts with fresh local state. Every capture ran the native PerceptionFleet (eSAM ViT-T, DINOv2 ViT-S/14, MobileCLIP2-S2, MPS), with no inferred-frame reuse. Pose guard disabled for controlled camera placements only. No dashboard state, old map, physical ROS source, shared ID or truth-based ranking. The survey acquired B reference, A reference then the other B rooms. Replay **assumes the B archive already exists** and processes A in order. The only role of the experimental block labels before scoring is local state separation and fixed library membership.
- [score.json](score.json): check all 96 reference pairs plus the union of each method's first two choices; 117 distinct checks. A positive requires the same room, native automatic RGB-D pass and errors ≤ 10 cm **and** ≤ 5° at the optical frames. 86 correct pairs, at least one per query. All denominators here are known. Not an exhaustive ranking of wrong geometric fits in the archive.
- Frozen arms: pooled FP16 DINO image cosine; graph rerank of top 16 images (cascade); exhaustive object graph; 8 images + up to 8 distinct DINO nominations with global backfill, then graph rerank (dual). Same 2 attempts per query, not the live coordinator schedule. The graph compares quantized observed parts and local track prototypes, not ground-truth objects. Subset-specific track pooling and cue frequency can change order even when the best image is present.

## E4 · Correct queries in first two / wrong passing fits

Queries and fits have **different denominators** (12 and 24). A query can contribute to both counts. Each row keeps the same 8 true-room views.

| B library | Image | Rerank 16 | Full graph | Split |
|---|---:|---:|---:|---:|
| reference · 8 | 12 / 0 | 12 / 0 | 12 / 0 | 12 / 0 |
| similar_2 · 16 | 12 / 1 | 12 / 0 | 12 / 0 | 12 / 0 |
| similar_4 · 24 | 12 / 4 | 10 / 3 | 11 / 3 | 11 / 2 |
| similar_8 · 40 | 11 / 6 | 12 / 1 | 10 / 5 | 10 / 4 |
| varied_2 · 16 | 12 / 0 | 12 / 0 | 12 / 0 | 12 / 0 |
| varied_4 · 24 | 12 / 0 | 12 / 0 | 12 / 0 | 12 / 0 |
| varied_8 · 40 | 12 / 0 | 12 / 0 | 12 / 0 | 12 / 0 |
| combined · 72 | 11 / 6 | 12 / 1 | 12 / 1 | 11 / 3 |

With 72 views, image → rerank changed 1 miss into a hit, no losses (query `983f2a801f391b009679`, first valid rank 3 → 2). The split instead gained one and lost another (`f20c09abdbddf4484ef7`, 1 → 3). Every method had 12/12 at five in this bank. With four similar rooms the reranker actually lost two. Median ranking times at 72 were 0.025 / 14.03 / 19.15 / 15.24 ms respectively. Single pass, 12 timings each, excluding indexing, perception and verification. Not a performance guarantee.

## E2 · What if B has never seen the room?

[negative.json](negative.json) removes every true-room frame. 101 distinct checks across conditions, 39 passed incorrectly (translation errors ~5 to 75 m). Replay each A/B coordinate block separately from a cold start with native automatic confirmation, in A query then rank order. Do not mix unrelated origins. Report wrong fits out of 24 and **number of distinct tested blocks capable of a false activation**, not real-world merge probabilities.

| Distractors only | Image | Rerank 16 | Full graph | Split |
|---|---:|---:|---:|---:|
| Similar, 32 views | 17 / 2 | 18 / 2 | 16 / 2 | 19 / 2 |
| Varied, 32 views | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Both, 64 views | 17 / 2 | 18 / 2 | 18 / 5 | 18 / 2 |

[material.json](material.json): post-hoc check, same 199 unique jobs from positive and negative banks combined, deduplicated. Recomputed the same pass masks and applied the existing depth-conditioned colour veto without tuning. **0/40 wrong and 0/86 correct fits vetoed**. With the reference present in the 72-view library, the correct block could activate in all arms, plus 2 / 0 / 0 / 1 wrong blocks respectively. This independent replay does not decide which would win in a shared pose graph. Isolated two-fit combinations in the negative report are diagnostics only.

## E3 · Is it worth copying the index?

[link.json](link.json) charges a cold-start copy of the B library or assumes A already has all summaries. [remote.json](remote.json) is a follow-up designed **after** observing the overhead. Send A's serialized descriptors as they arrive, rank against B's local archive on receipt, return IDs and fetch missing evidence. The graph index at B sees only the received query prefix. Exact ordered top two and total checked jobs matched the copied-index reference across 8 libraries × 4 methods × 3 rates. Neither side reads labels to schedule transfers.

72-view bank, 500 kb/s. MB decimal, total across 12 queries (including headers). First correct time is when all evidence for the first successful pair reaches A, **not** a confirmed map.

| Method | Peer summaries MB | Unique RGB-D frames | First correct s, cold / on B | Wire MB, cold / on B | Hits by 30 s, cold / on B |
|---|---:|---:|---:|---:|---:|
| Image | 0.060 | 11 | 12.59 / 11.61 | 7.78 / 7.73 | 2 / 2 |
| Rerank 16 | 1.693 | 9 | 39.50 / 11.98 | 7.96 / 6.51 | 0 / 5 |
| Full graph | 1.633 | 7 | 38.00 / 11.47 | 6.52 / 5.13 | 0 / 8 |
| Split | 1.693 | 9 | 39.00 / 11.48 | 7.96 / 6.51 | 0 / 7 |

- Shared FIFO link, 100 / 500 / 1,000 kb/s. Query every 2 s starting at zero. 1,200-byte fragments + 36 bytes each, serialized metadata, modeled result reports, lossless compressed RGB-D sizes, coalesced requests and persistent image cache. No packet loss, propagation or compute delay. One-way revisit, not the previous two-way selective radio experiment. Final totals drain the queue, not a byte ceiling.
- With existing summaries A can skip the round trip. At 100 kb/s by 300 s reranking reached 5/12 cold, 8/12 on B, 10/12 warm. Costs depend on reuse. A faster wrong decision is not a win.
- Next: require independent context outside the repeated furniture and measure unnecessary abstentions. Vary overlap across multiple sites, revisits, dynamic clutter and direction of traffic. Test symmetric exchange, object-memory ablations, matched byte caps, failures and real drives. One room does not support a confidence interval over layouts or a scalability claim.

## Reproduction

Branch `research/object-guided-alignment`, base `23501d6` plus the experimental working tree (not a clean-checkout release). [Key source hashes](sources.sha256), input hashes in the JSON receipts. No raw photos, weights, private paths or prior maps included. Use the existing Mac simulation environment with the built `simulation/gazebo/.build/gz_capture` and offline model caches. From the repository root in an activated `ros_humble_env`:

```bash
G=simulation/gazebo
P=simulation/gazebo/probes
W=$(mktemp -d)
D="$W/survey"
python "$G/annex_capture.py" "$D"
# Viewer opens automatically. After 84/84, close it to exit the survey process.
python "$P/annex_features.py" "$D/captures" "$D/features"
python "$P/annex_score.py" "$D/captures" "$D/features" "$D/truth.json" "$D/score.json"
python "$P/annex_negative.py" "$D/captures" "$D/features" "$D/truth.json" "$D/negative.json"
python "$P/annex_material.py" "$D" "$D/material.json"
python "$P/annex_link.py" "$D/score.json" "$D/link.json"
python "$P/annex_remote.py" "$D/captures" "$D/features" "$D/truth.json" "$D/score.json" "$D/remote.json"
```

All report paths must be fresh. Timestamps, runtimes, GPU output and simulator renders may differ across surveys. Compare methods on a **single** frozen set of captures and features. Only the copied/cached link replay can run using the published score file alone in the matching working tree; preserve JSON key order.
