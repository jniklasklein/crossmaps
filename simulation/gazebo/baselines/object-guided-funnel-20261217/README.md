# E35 · Where do camera and part opportunities disappear?

17 Dec 2026 · H48–49 · Retrospective diagnostics on [E34](../object-guided-assignment-20261217/README.md). [Camera counts](funnel.json) · [Part counts](parts.json)

**Finding:** on the maze, all 143 queries with a reachable correct fit bought one. At fixed placements, 152 of 157 missing object matches already lacked a native representative on at least one side. These counts locate losses in the recorded run. They do not predict gains from changing the budget, admitting masks or switching matchers. No policy change.

## H48 · One query to one peer

The [camera diagnostic](../../probes/assignment_funnel35.py) verifies all 18 sealed prediction inventories. Reconstruct N's release order, packet charges, cache, placement history and paid slots before joining reference poses. Credit stays at 128 KiB per release per directed peer. An **affordable** camera could be reserved alone at query start. **Reachable** means paid or in the active shortlist of up to 12 complete cached alternatives for slot two. An unpaid first choice need not prevent a cached second choice.

Count a query once if any camera passes the indicated stage. Native means a measured RGB-D fit within 10 cm / 5°. The separate overlap proxy uses E30's 192 rays at the reference pose, requiring ≥25% depth agreement in each direction. Follow the same qualifying camera through purchase, verification and retention. Confirmation credits either constituent of a proof with two correct fits, including later corroboration.

| Scope | Available | Affordable | Reachable | Paid | Correct fit | Kept | Confirmed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Maze · native | 170 | 148 | 143 | 143 | 143 | 143 | 137 |
| Maze · overlap proxy | 299 | 277 | 240 | 239 | 142 | 142 | 136 |
| Indoor · known native | 1,136 | 900 | 846 | 834 | 834 | 833 | 812 |
| Indoor · overlap proxy | 1,347 | 1,138 | 996 | 984 | 831 | 830 | 809 |

- Five maze drives, 547 queries: the grid covers all 15,360 released pairs. Of 170 native opportunities, 22 lacked credit, four lacked cached evidence and one had geometry only. Deferral (B) retained 140 hits; 128 contributed to correct proofs.
- Five indoor scenes, 3,564 queries: sealed E28 and E30–34 checks cover only 18,447/165,159 released pairs. Native availability is a **lower bound**. In 2,321 queries there was no known correct fit but at least one unmeasured alternative; 212 remained unresolved within the reachable set. Twelve known opportunities lost at ranking. Across all queries, 295 bought nothing, 2,433 had only failed checks, two had wrong fits but no correct fit and 834 had a correct fit. B retained 808; 787 contributed to correct proofs.
- Overlap is not registration: 153 indoor queries paid for overlapping cameras but got no correct fit on those cameras. In three queries all correct paid fits fell outside the proxy. The eight twin clips supply exclusion bounds only, with no active reranking or proofs.

## H49 · One shared label per fixed placement

The [part diagnostic](../../probes/part_funnel35.py) reproduces N's assignments, affinities, votes and scores on the fixed E30 G cameras and search poses before joining labels. Count each label once per directed placement if it occupies at least eight pixels and 0.075% of **each** image. Multiple parts do not multiply a label's count. These are not the query denominators above.

| 100 maze placements · non-architectural objects | Opportunities remaining |
|---|---:|
| Visible in both views | 360 |
| At least one retained depth-consistent sample per side | 327 |
| Interior depth test | 305 |
| ≥8 interior pixels of that label on a part per side | 291 |
| Dominant label (≥80%, including unlabeled pixels in denominator) | 256 |
| Native representative on both sides; eligible query and compact peer | 208 |
| Same-label edge passes center gate and has positive overlap | 205 |
| Affinity ≥0.09 | 204 |
| Assigned, voting and spatially reinforced | 203 |

All 48 losses from dominant to native had only auxiliary masks on the missing side(s). The 203 matches covered **15 of 42 physical names** across drives. With only the eight-pixel floor the result was 203/370; at 0.5%, 203/309. Repeated views are correlated. Maze architecture was separate (10/165). Replica supplied classes only (2,148/9,665 across 692 placements); Aria and twins have no object denominator here. Stored samples cannot measure raw detector recall. Shared labels alone do not prove correspondence, persistent identity or a better camera choice.

## Reproduction

Use the [E34 environment and private inputs](../object-guided-assignment-20261217/README.md), including the sealed audit and local `labels34.json`. Set `E35` to a fresh empty directory and use single-threaded BLAS. Both checks reproduce the linked aggregates.

```sh
python -m assignment_funnel35 score "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" "$E35" --workers 4
python -m assignment_funnel35 check "$INDOOR" "$RUNS" "$DRIVES" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" "$E35" --workers 4
python -m part_funnel35 score "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" "$E35" --archives "$ARCHIVES" --workers 4
python -m part_funnel35 check "$INDOOR" "$RUNS" "$MAZES" "$PARTS" "$GROUPS" "$E33" "$E34" "$E35" --archives "$ARCHIVES" --workers 4
```
