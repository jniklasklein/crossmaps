# E31 · More part correspondences, bounded influence

17 Dec 2026 · H40–H41 · Experimental replay, not live ROS. [Part audit](parts.json) · [Full replay](scores.json) · [Second requests](switches.json) · [Control protocol](../object-guided-landmarks-20261217/README.md).

## H40: fixing what the cameras saw

Freeze the 923 layout-ranked **G** checks from E30 at the search-time placement, not the verified transform or optimized poses. Preserve the 4,143 original assignments exactly. The [matcher](../../../../crossmaps_dino_experimental/collab_correspondence31.py) also admits unused, mutually best part pairs at affinity ≥0.09, even across a reused owner. Same 16-sample surface support, log colour and reliability, same DINO image directory. Local query size becomes soft; the peer still sends only compact context. A missing remote surface stays missing.

For trimmed span d metres, use affinity times min(1,d/0.07,1.25/d)² as strength. Within each owner on each side compute max strength divided by summed strength. Scale each pair by the smaller of those two fractions. Even if an owner spans several parts its combined vote is at most its best strength. Set spatial reinforcement to zero if either owner is shared. Only ranking changes; this does not create shared identities.

| Fixed E30 inputs | Existing | Extra | Geometry supports | Disjoint | Unresolved | Label agree / conflict / unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Replica | 2,932 | 1,088 | 486 | 19 | 583 | 497 / 18 / 573 semantic |
| Aria | 664 | 57 | 29 | 0 | 28 | No labels |
| Maze | 547 | 50 | 24 | 0 | 26 | 17 / 0 / 33 physical |

Last four columns evaluate **only additions**. The [part audit](../../probes/part_audit31.py) seals assignments before scoring. Reference camera poses project interior samples into a common frame. Exclude the exact 16 samples used for affinity; the remaining samples share the source observations and may have contributed to centres and colours. Require ≥8 unique points per side. At least 25% within 5 cm in both directions supports overlap; below 5% each way is disjoint; otherwise unresolved. Not a physical identity oracle. Dominant independent pixel labels need ≥8 pixels and ≥80% of all sampled pixels per part. Replica supplies semantic labels, not instance truth. Maze reference geometry includes walls and floors. Label and surface checks overlap; do not sum them.

5,338 total (+485 outside the old size range, +710 compact additions). On Gazebo, summed distinct matching physical IDs per drive rose 53→55. Within Apart-0 #414, the bed passes both checks, the white pillow passes geometry only and the plant fragment has semantic support but inconclusive geometry. This scene informed development. Repeated checks are correlated, not independent samples.

## H41: replay from empty caches

[Replay](../../probes/correspondence_replay31.py) G and S exactly; J substitutes the new part score for G, K applies S's extra deferrals to J. Independent G/J placement histories, same verifier, budget, cache contents, first choice, proof and optimizer. K never influences J's nominations. CL and P are reused sealed controls. Unrestricted E30 policies have no layout ranking and were not rerun. [Scoring](../../probes/correspondence_score31.py) retains 10 cm / 5° and compares wrong proofs by both camera pairs, not just totals.

- Indoor: 5,503 checks and 376,929,273 application bytes each. G→J 834→834 of 3,564 queries; S→K 809→809. All link 23/24 pairs; zero wrong proofs. Team RMSE 5.047→5.043 cm and 5.110→5.105 cm. P gets 835. Of 20 changed second views, 13 both correct, three neither, two gains and two losses already covered by first choices. K retains 1,025 correct factors vs 1,023 for S. [Paired diagnostic](../../probes/correspondence_switch31.py).
- Maze: 938 checks, 68,507,963 bytes per policy. No changes. G/J: 143/170 eligible hits, seven wrong proofs, 11 wrong factors, 6.41 cm pooled RMSE. S/K: 140/170, none wrong, 2.14 cm. No extra wrong proofs in any recording.
- Eight stationary/moving negatives: no eligible layout choices and no proofs. This does not establish safety on ambiguous cached places.

**Decision:** better surface coverage, not better localization. Keep experimental. Test first-choice misses with eligible alternatives on unseen sites before adoption. In particular, the soft size gate accounts for 13 of the 19 extra disjoint pairs. No new per-part model or wire cost; runtime parity was not tested.

## Reproduce

Use the E30 environment, its sealed primary RUNS and MAZES output folders, INDOOR (E28), DRIVES (E27 grids), ARCHIVES (original Replica ZIP directory) and an empty PARTS directory. Use one BLAS thread. Keep images, per-event files, references and predictions local.

```sh
python -m correspondence_replay31 "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS"
python -m correspondence_score31 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS"
python -m correspondence_score31 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS"
python -m correspondence_switch31 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS"
python -m correspondence_switch31 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS"
python -m part_audit31 predict "$INDOOR" "$RUNS" "$MAZES" "$PARTS"
python -m part_audit31 score "$INDOOR" "$RUNS" "$MAZES" "$PARTS" --archives "$ARCHIVES"
python -m part_audit31 check "$INDOOR" "$RUNS" "$MAZES" "$PARTS" --archives "$ARCHIVES"
python -m part_inspector31 "$INDOOR" "$RUNS" "$MAZES" "$PARTS" --archives "$ARCHIVES"
```

[Inspector](../../../../crossmaps_dino_experimental/COLLABORATIVE.md): add `--parts "$PARTS"` to the launch command. The optional local labels export is checked against [its digest](labels.sha256). It is joined only on the exact scene, camera pair and both part IDs after reproducing the choice. A changed J target may have no audit. In the UI “same pose” compares G-like assignments with J at **J's** selected pair and placement. This differs from freezing G for the aggregate part audit above.
