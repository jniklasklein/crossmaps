# E34 · Which parts should win a contested match?

17 Dec 2026 · H46–47 · Offline only. [Fixed-placement audit](audit.json) · [Replay scores](scores.json) · [Matcher timing](timing.json) · [E33 control](../object-guided-independent-20261217/README.md)

**Decision:** retain greedy assignment as the control. Both alternatives selected more pairs but fewer with geometric support. Neither improved query coverage on these development recordings. No change to the robot default.

## What changed

The [matcher](../../../../crossmaps_dino_experimental/collab_assignment34.py) changes only the one-to-one assignment of compact parts. Keep E32 O parents, E33 depth gates, the compact peer packet and the 0.09 affinity floor. Affinity is symmetric 16-point overlap × appearance × geometric mean sample quality. Additional local parts must still be mutual best against all competitors and use free endpoints. Apply the same parent vote caps and layout score after selection. The assignment objective is not an extra camera-ranking bonus.

- **N / B · greedy** (E33): take admissible pairs in descending affinity order if both endpoints are free.
- **HG / HD · Hungarian**: maximize total affinity by linear assignment. Zero-weight fillers allow unmatched endpoints and are discarded.
- **GC / GD · graph-consistent**: search for a high value of `sᵀx + xᵀQx`, with affinities `s` and binary selection `x`. Each interaction is the geometric mean affinity times E31 distance agreement, divided by the smaller active endpoint count minus one. Same-parent pairs on either side cannot reinforce; a single available endpoint needs no interaction. Start from HG and greedy, solve up to five linear updates per seed using `s + 2Qx`, and keep the best actual objective visited. This is a bounded heuristic.

The second code in each pair defers ambiguous fits without feeding that extra veto back into search.

## H46 · Fixed cameras and poses

The [audit](../../probes/assignment_audit34.py) freezes all 923 E30 G search-time placements (131 Aria, 692 Replica, 100 maze). Reproduce N's ordered pairs, affinities, votes and scores, then seal before judging the union of pairs. With reference poses, exclude the 16 affinity samples and require at least eight remaining points on each side. Support means ≥25% within 5 cm in both directions; disjoint means <5% both ways. Other pairs remain unknown.

| Assignment | Pairs | Supported | Disjoint | Unknown | Changed placements vs N | Median / p95 ms |
|---|---:|---:|---:|---:|---:|---:|
| N | 5,433 | 2,568 | 34 | 2,831 | — | 0.141 / 0.208 |
| HG | 5,472 | 2,558 | 34 | 2,880 | 55 | 0.126 / 0.179 |
| GC | 5,471 | 2,548 | 36 | 2,887 | 155 | 0.154 / 0.225 |

Relative to N, HG added 25 supported pairs and lost 35; GC added 56 and lost 76. Directly against HG, GC changed 125 placements, gained 39 supported pairs, lost 49 and added two disjoint pairs. Of 13 supported E31 J pairs still missing under E32 O and E33 N, HG restored one and GC three. This subset is retrospective.

Geometry is not identity. Maze same-instance pairs rose from 274 to 281 for both alternatives, with no known conflicts but 337 / 341 / 340 unknowns (N / HG / GC). Distinct matching IDs summed by drive stayed at 55. Replica class conflicts were 43 / 45 / 45; Aria has no identity reference here.

[Timing](../../probes/assignment_cost34.py) covers one `correspond` call on prepared parts, not the full search or SLAM. Rotate method order, warm up once, then take the median of three calls at each placement. The table summarizes those 923 medians on this host.

## H47 · Replay from empty histories

[Replay](../../probes/assignment_replay34.py) in release order with 128 KiB credit per directed peer per release. Keep the first image; only rerank up to 12 complete cached alternatives for slot two. Check identical purchases and remaining credit after every query. Consult native RGB-D fit results only after payment. [Score](../../probes/assignment_score34.py) after sealing all 18 recordings. A hit is a query–peer with a retained fit within 10 cm / 5°. Compare corroborated proofs by their four camera identities. N/B reproduced all E33 prediction hashes; HG/HD matched them byte-for-byte.

| Five indoor scenes · 3,564 queries | Hits | Team RMSE cm | Deferred hits | Deferred RMSE cm |
|---|---:|---:|---:|---:|
| N / B | 833 | 5.046 | 808 | 5.108 |
| HG / HD | 833 | 5.046 | 808 | 5.108 |
| GC / GD | 833 | 5.043 | 808 | 5.106 |

- Indoor: 5,503 checks, 376,930,187 bytes, 23/24 links, zero wrong proofs or factors in every arm. GC changed nine choices vs either control. It gained room1 #127 and lost Apart-2 #1846, both with unpaid first choices. There were 832 common hits, or 807 with deferral and the same gain and loss. Team RMSE averages scenes equally. Repeated views and development reuse preclude a superiority claim.
- Five maze drives: unchanged choices, 938 checks and 68,508,182 bytes. All three methods had 143/170 hits, seven wrong proofs, 11 wrong factors and 6.41 cm pooled RMSE. Deferral gave 140/170, zero wrong proofs or factors and 2.14 cm. Neither alternative introduced a new wrong proof identity anywhere.
- Eight twin-room clips: no eligible placements and no proofs. These clips do not test the selector.

## Reproduction

Use the [E33 environment and sealed private inputs](../object-guided-independent-20261217/README.md), including its `audit33` directory. Create an empty `E34` directory. This run used Python 3.11.14, NumPy 1.26.4, SciPy 1.12.0 and single-threaded BLAS. Replay and audit prediction can each be split by disjoint `--scenes`; complete all shards before scoring or sealing the audit.

```sh
python -m assignment_replay34 "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34"
python -m assignment_score34 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34"
python -m assignment_score34 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34"
python -m assignment_audit34 predict "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" --workers 4
python -m assignment_audit34 seal "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34"
python -m assignment_audit34 score "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" --archives "$ARCHIVES" --workers 4
python -m assignment_audit34 check "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" --archives "$ARCHIVES" --workers 4
python -m assignment_cost34 "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34"
```

The timing command verifies each score and prints fresh timings; elapsed times will vary. For the [inspector](../../../../crossmaps_dino_experimental/COLLABORATIVE.md), add `--assignment "$E34"` to the E33 launch command. Keep recordings, predictions and `labels34.json` private.
