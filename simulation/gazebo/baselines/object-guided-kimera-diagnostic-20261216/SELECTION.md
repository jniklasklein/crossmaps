# E22 · Which confirmed constraints should the optimizer keep?

**Question.** Does discounting repeated evidence help a graph-aware selector
reduce six-drive trajectory error at fixed back-end cost? Compare
graph + independence directly with graph alone at **15, 30 and 60** unique
cross-drive factors. Treat the sparse score as primary, dense as a check.
Report every cap; do not choose a cap from the scores. This is exploratory
on the same Outdoor recordings as E21.

## Result

Simple proof support produced the lowest error at each cap. At 15 edges
the pooled sparse RMSE fell from 11.841 to 11.528 m (2.6%) relative to
the full graph. The trade-off: six direct drive pairs, down from eleven.
The same six drives remained connected. A follow-up breakdown under the
joint fit showed improvements of 0.16–0.53 m per drive, not six independent
replications. At 30 and 60 edges the direction held for five of six drives.

Cells: **sparse / dense trajectory RMSE in metres (direct drive pairs)**.
All rows use the same 598 matched centres and 32,351 dense samples.

| Selection | 15 edges | 30 edges | 60 edges |
|---|---:|---:|---:|
| Proof support | 11.528 / 10.846 (6) | 11.589 / 10.892 (7) | 11.765 / 11.064 (10) |
| Spatial spread | 11.797 / 11.099 (9) | 11.923 / 11.223 (10) | 11.891 / 11.190 (11) |
| Independence | 12.329 / 11.609 (6) | 11.833 / 11.131 (10) | 11.852 / 11.149 (11) |
| Graph | 11.887 / 11.184 (10) | 11.891 / 11.188 (11) | 11.867 / 11.167 (11) |
| Graph + independence | 11.985 / 11.285 (11) | 11.876 / 11.170 (11) | 11.843 / 11.140 (11) |

Controls: seed only (5) 12.526 / 11.878 m; all 135 edges (11 pairs)
11.841 / 11.138 m. Four of 15 possible direct pairs never confirmed. The
[record](selection.json) includes omitted pairs at every cap.

Discounting reuse worked as a diversity rule, not a consistent accuracy
improvement. At 30 edges, graph + independence cut repeated track uses
from 65 to 4, repeated capture uses from 559 to 50 and descriptor repeats
from 50 to zero versus graph alone. It lowered sparse error by only 1.5 cm;
at 15 edges it raised it by 9.8 cm. At 60, the combined policy retained all
11 available pairs and finished within 2 mm of the full graph on both
scores. No deployment decision from these differences. Test support against
the full control on new routes before adopting any pruning rule.

Provenance: 66 layout and 8 margin edges used exact upright tracks, 58
texture edges used exact descriptor rows, and 3 visual edges used only
frame IDs. The full graph used 293 distinct tracks in 894 track uses,
1,352 descriptors in 2,882 uses and 2,596 captures in 9,287 uses. A strict
no-reuse scan retained 30 factors across ten pairs in this order.

## Frozen protocol

- Replay the E20 global-order confirmations, including unlabelled centres.
  Apply E21's first-proof deduplication (including reverse requests).
  Keep E21's 594 odometry factors, common five-link initialization tree,
  optimizer, anchor, factor ordering and covariances. Each cap includes
  those five links. All selections must reproduce the same starting poses.
  The two controls optimize the seed alone and all 135 confirmed edges.
- Each unique cross factor costs one slot: two centre IDs and one rigid
  transform with the fixed E21 noise model. No bandwidth claim: the
  front end has **already** paid for retrieval, verification and evidence
  storage. This is offline pruning, not online request scheduling.
- Greedily add one factor at a time; ties in original E21 order.
  **Support** counts distinct confirming centre pairs in the same proof
  channel (not the same reverse request twice). **Spread** sums distances
  from each endpoint to the nearest already represented centre on its own
  drive, measured by local odometry. **Graph** prefers largest effective
  resistance across the endpoints. Use translation precision 100 per
  odometry link and 1 per loop; update the grounded covariance after each
  addition. This approximates information gain in a scalar graph, not the
  nonlinear Pose3 Hessian.
- **Independence** discounts a witness used in *k* retained loops by
  1/(1+k), averaged first within each family, then across families and
  endpoints. **Graph + independence** multiplies resistance by that score.
  Only selection changes, not confirmation or optimization weights.
  Reconstruct exact upright track IDs and their source captures for layout
  and margin fits; replay E20's texture proposals to recover descriptor IDs
  and check their captures and transforms. A frame shared across channels
  counts as reuse; identities are scoped by drive. Direct visual fits have
  only the two centre captures archived. These are witnesses for the retained
  measurement, not a reconstruction of every veto, proof partner or common
  sensor bias. Novelty does not establish statistical independence.
- Also count how many edges an absolute ban on reuse could retain *in proof
  order* after seeding. This is a diagnostic, not an optimal packing.
  Report omitted drive pairs; a missing direct link does not imply a
  disconnected graph. All six drives must remain connected.
- Freeze every pose estimate before opening labels. Use E21's single joint
  scale-fixed rigid fit, with the same timestamps. Check the full control
  against E21 for sparse, dense and endpoint-padded scores.

## Reproduce

Use the [E20 archives and variables](../object-guided-kimera-crosscheck-20261216/README.md#reproduce),
including the E18 texture archive `E18_ANCHORS` pinned by E20's `corners.npz`.
Add E21's GTSAM and evo to that environment. From the repository root,
with the probe directory on `PYTHONPATH`:

```sh
p=simulation/gazebo/probes
d=simulation/gazebo/baselines/object-guided-kimera-diagnostic-20261216
python3 "$p/test_graph_select22.py"
python3 "$p/graph_select22.py" "$JOB" "$FLAGS" "$E19" "$E19/structure.npz" "$E19/neighbours.npz" \
  "$E20" "$LABELS" "$E18_ANCHORS" --check "$d/selection.json"
```

Use `--out <new-file>` instead of `--check` for a new run.
