# E33 · Select parts before limiting object votes

17 Dec 2026 · H44–45 · Offline experiment only. [Fixed-camera audit](audit.json) · [Replay scores](scores.json) · [E32 parents and controls](../object-guided-consolidation-20261217/README.md)

## Question and intervention

Can a local hierarchy limit repeated evidence without removing visible correspondences? Two matched comparisons use exactly the same purchases and wire bytes as their respective controls. The two partitions need not encode to the same compressed length.

| Parent source | Previous search | Parts first | With deferral, previous → new |
|---|---|---|---|
| Original tracks | J | I | K → Y |
| E32 duplicate, plane and object groups | O | N | H → B |

[Matcher](../../../../crossmaps_dino_experimental/collab_independent33.py): preserve the E31 capture, depth, measurement and compact-peer filters. Auxiliary masks stay out. Use one neutral key per row during depth feature extraction and assignment. Affinity is symmetric 16-point overlap × appearance × geometric mean of intrinsic sample weights. Retain the 0.09 floor. Visit compact query pairs first, in descending affinity order, taking only unused parts on both sides. Additional query parts must be mutual best against all competitors and still free. The earlier parent-aware compact seed and its missing-track penalty no longer influence discovery. This does not allow many-to-one matching. In these reports a compact selection is not necessarily a previous selection.

Only then apply the local size factor and the geometric mean of the two tracking factors (1 assigned, 0.72 otherwise). For either endpoint, the parent cap is the maximum of these strengths divided by their sum. Multiply by the smaller of the two caps. Parent sharing on either side also prevents spatial reinforcement. Retain the E31 ranking coefficients, the later independent conflict check (which still uses ownership), the RGB-D verifier and the optimizer. I→N is a **pure voting comparison on fixed pairs**, not necessarily across entire replays.

## H44 · Fixed pre-fit placements

Freeze the exact 923 cameras and poses ranked by G (823 indoor, 100 maze). Reproduce both old assignments before scoring. The [audit](../../probes/independent_audit33.py) checks one-to-one pairing, owner caps and exclusion of same-parent reinforcement. Only after sealing, evaluate the union of ordered pairs using the E31 held-back points and reference poses. At least eight remaining samples per side, ≥25% within 5 cm in both directions for support, <5% both ways for disjoint. This measures overlapping geometry, not object identity.

| Assignment | Total | Supported | Disjoint | Unknown |
|---|---:|---:|---:|---:|
| J | 5,338 | 2,560 | 31 | 2,747 |
| O | 5,260 | 2,549 | 32 | 2,679 |
| I or N | 5,433 | 2,568 | 34 | 2,831 |
| O → N additions | 244 | 42 | 3 | 199 |
| O → N removals | 71 | 23 | 1 | 47 |

I and N returned the same ordered parts and exact affinities at every placement. Grouping changed 601 votes and 263 layout scores. Of the 123 J pairs lost under O, 94 came back, but only 11 of the 24 supported losses returned (Aria 7/11, Replica 3/12, maze 1/1). For the 13 still missing, at least one endpoint was used by another match in every case. Six had a competing pair with support, seven only unresolved competitors. This is a retrospective check, not a basis for choosing among them.

Maze same-instance assignments: J 271, O 268, N 274; N has no known disagreements but 337 unresolved. The 55 distinct IDs summed by drive did not increase. Replica has semantic classes only (N: 2,369 agreements, 43 conflicts, 1,660 unresolved); Aria has no identity reference here. None of these counts establishes persistent shared IDs.

## H45 · Causal replay from empty histories

[Replay](../../probes/independent_replay33.py) with 128 KiB credit per release per directed peer, same first image and up to 12 complete cached alternatives for the second slot. Same sealed input frames; recompute histories in release order. Never query the fit memo before the request is paid. [Score](../../probes/independent_score33.py) after sealing all 18 recordings. Hits require at least one correct retained measurement per query within 10 cm / 5°. A proof requires corroboration; it is not one hit. Compare wrong proofs by their constituent camera identities.

| Indoor · 3,564 queries | Hits | Team RMSE cm | Deferred hits | Deferred RMSE cm | Bytes |
|---|---:|---:|---:|---:|---:|
| J / K | 834 | 5.043 | 809 | 5.105 | 376,929,273 |
| I / Y | 834 | 5.047 | 809 | 5.108 | 376,929,273 |
| O / H | 832 | 5.041 | 807 | 5.106 | 376,930,187 |
| N / B | 833 | 5.046 | 808 | 5.108 | 376,930,187 |

- All indoor arms: 5,503 checks, 23/24 links, zero wrong proofs or wrong factors. J→I changed four camera choices, no gains or losses. O→N changed five choices, 832 common hits, one recovery (room1 #121, first choice unpaid), no losses. H→B recovered the same query. Relative to J, N gained Apart-2 #1846 but lost #1760 and #1839. The original pose/depth control P had 835 hits; cache alone had 819. Team RMSE is the equal-scene mean. Repeated observations, small effects and development reuse prevent a superiority claim.
- Five recorded maze drives: 938 checks, 68,507,963 bytes with original parents and 68,508,182 with composed parents. No changed choices. Same 143/170 hits, seven wrong proofs, 11 wrong factors and 6.41 cm pooled RMSE without deferral; 140/170, zero wrong proofs or factors and 2.14 cm with deferral.
- Eight stationary/moving twin-room clips: no eligible layout placements, no proofs. This does not test the selector in ambiguous rooms. No new wrong proof identities anywhere.

**Decision:** keep the parts-first diagnostic and inspector, not a new default. Test competition for the same part before adding another similarity cue. Require improvement over pose and depth on unseen scenes.

## Reproduction

Use the [E32 environment, controls and private inputs](../object-guided-consolidation-20261217/README.md) with a fresh `E33` directory. Run single-threaded BLAS. Replay can be sharded by disjoint `--scenes`; complete all shards before scoring.

```sh
python -m independent_replay33 "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33"
python -m independent_score33 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33"
python -m independent_score33 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33"
python -m independent_audit33 predict "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" --workers 4
python -m independent_audit33 seal "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33"
python -m independent_audit33 score "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" --archives "$ARCHIVES" --workers 4
python -m independent_audit33 check "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" --archives "$ARCHIVES" --workers 4
```

[Inspector](../../../../crossmaps_dino_experimental/COLLABORATIVE.md): append `--parts "$PARTS" --groups "$GROUPS" --independent "$E33"`. Keep per-view predictions, private inputs and labels33.json local. The aggregate audit binds labels by digest. **New** compares the previous rule on this exact pose, not a different run's winning camera. Office-2 N #511 recovers P9/P6 and P42/P7, replacing disjoint P42/P6. Maze 53854 N #107 recovers P112/P149 with the same physical label. Apart-2 N #1207 adds a disjoint pair with conflicting categories. Room0 N #103 still shows just P22/P18 for the red chair.
