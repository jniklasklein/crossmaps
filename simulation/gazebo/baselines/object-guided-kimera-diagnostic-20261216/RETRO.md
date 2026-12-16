# E22 · Use the map to choose the next check

**The map found more valid constraints, mostly in places already covered.**
At 600 extra checks, nearest estimated positions recovered 12 of the 14
additional factors available under this verifier. Global DINO recovered two.
Neither reached a new pair of drives. Sparse trajectory RMSE improved by
1.2 cm with map guidance, less than at 150 checks. Extra matches alone
did not resolve the trajectory error.

## What changed

Start with the six-drive [E21 graph](../object-guided-kimera-tables-20261216/trajectory.json):
135 unique loop factors and 594 odometry factors. Exclude every request in
the original global-order replay, successful or not, in either direction
(6,000 directed requests; 5,235 unique pairs). Rank the remaining centre
pairs separately for each of the 15 drive pairs:

- **Map:** smallest 3D centre distance in the frozen, optimized E21 graph.
- **DINO:** highest whole-image cosine similarity in the E17 FP16 index.
- **Random:** one uniform permutation without replacement, seed 20261216.

Ask for the top 10 or 40 per drive pair. These are matched counts of
additional submap comparisons, not radio bytes or time. The replay has
full-drive cached descriptors and submaps. It does not simulate their
transmission, and it cannot bootstrap a disconnected map.

Only the [E20 adaptive-near channel](../object-guided-kimera-crosscheck-20261216/README.md)
can add loops. Each confirmation requires **two newly requested** fits,
each within 10 m estimated horizontal range, with four different centres,
disjoint texture captures on both sides, a changed view on at least one
drive, and local agreement within 18 cm and 7°. The map cannot initialize,
validate or corroborate the fits. Add all confirmed factors once each and
rerun E21 with the original initialization, gauge and weights. Freeze
all arms before using references.

## Results

Each proof uses two fits; several proofs can share a factor. A proof passes
only when both measured poses pass 1 m / 5° in canonical direction. All new
proofs and confirmed factors in these replays passed; none lacked labels.
Both ATE columns are pooled six-drive rigid-alignment RMSE in metres.

| Policy | Checks | Usable fits | Proofs | Added factors | Drive pairs reinforced | Sparse ATE | Dense ATE |
|---|---:|---:|---:|---:|---:|---:|---:|
| E21 | 0 | – | – | 0 | 0 | 11.8414 | 11.1384 |
| Random | 150 / 600 | 0 / 0 | 0 | 0 | 0 | 11.8414 | 11.1384 |
| DINO | 150 | 8 | 0 | 0 | 0 | 11.8414 | 11.1384 |
| Map | 150 | 41 | 3 | 5 | 2 | 11.8261 | 11.1232 |
| DINO | 600 | 16 | 1 | 2 | 1 | 11.8341 | 11.1313 |
| Map | 600 | 67 | 7 | 12 | 4 | 11.8294 | 11.1267 |
| All remaining pairs | 142,599 | 71 | 8 | 14 | 5 | 11.8293 | 11.1266 |

**Exposure reuse.** An unrequested pair need not contain new imagery.
Of the 12 map-guided factors at 600 checks, 10 reuse a centre or texture
exposure from an earlier proof. Excluding any fit whose centre or texture
inlier matches a logged E21 proof centre or texture inlier on the same
drive leaves only two confirmed factors, even exhaustively. Map guidance
finds both at 150 and 600 (11.8330 m sparse); DINO and random find none.
This filter does not reconstruct all E19 object-track lineage, or forbid
reuse across different new proofs. The measurements remain correlated.

**Relative map error.** On all 522 reference overlaps, 484 E21 graph
relative poses passed 1 m / 5°; 485 passed with 600 map checks. Translation
RMSE fell from 0.7900 to 0.7802 m. Some of these pairs supported the fit.
Only 11 overlaps were never requested by any budgeted arm or the original
schedule. On those, all arms passed 9/11. Translation RMSE changed from
0.9145 to 0.9137 m with 600 map checks. This small, difficult remainder
is a check for direct pair reuse, not a held-out dataset.

## Reproduce

Use the [E20 cache preparation](../object-guided-kimera-crosscheck-20261216/README.md)
and E21 environment (GTSAM and evo; single-thread BLAS). From the repository
root, with the probe directory on `PYTHONPATH`, `FLAGS` pointing to E18's
confirmation caches, `FOLDER` to E19, and `STRUCTURE` and `NEIGHBOURS` to the
two E19 NPZ files:

```sh
p=simulation/gazebo/probes
b=simulation/gazebo/baselines
python3 -m unittest test_graph_retro22 test_graph_cycle20 test_graph_crosscheck20
python3 "$p/graph_retro22.py" "$JOB" "$FLAGS" "$FOLDER" "$STRUCTURE" "$NEIGHBOURS" \
  "$E20" "$LABELS" "$b/object-guided-kimera-tables-20261216/trajectory.json" \
  --check "$b/object-guided-kimera-diagnostic-20261216/retro.json"
```

Use `--out <new-file>` for a new [result file](retro.json). Suffix
`_fresh` denotes the extra exposure exclusion; numbers in arm names are
checks per drive pair. The exhaustive arm is a verifier coverage diagnostic,
not a budgeted method.
