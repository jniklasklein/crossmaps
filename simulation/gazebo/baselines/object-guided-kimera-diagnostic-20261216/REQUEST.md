# E22 · Which nearby submaps deserve the next check?

**Static graph resistance did not consistently beat proximity.** It
picked five correct factors at both budgets. At 600 extra checks, plain
proximity found twelve and local DINO reranking found nine. The three
trajectory scores differed by less than 4 mm. With prior exposures
excluded, all three recovered just two factors. Keep proximity as the
simple control.

## What is being selected?

Unlike [factor selection](SELECTION.md), this schedules comparisons before
verification. Keep all 135 original E21 factors. For each of the 15 drive
pairs, shortlist the 2K closest unrequested pairs of centres by 3D distance
in the optimized map. Choose K = 10 or 40 from this same shortlist by:

- smallest estimated distance (the [retroactive control](RETRO.md));
- largest effective resistance, a proxy for how uncertain the relative
  displacement is in the existing scalar graph;
- highest global DINO similarity **within the shortlist**, not across the
  whole archive;
- one uniform draw without replacement (seed 20261216).

For resistance, ground the first node, put weight 100 on each odometry
edge and 1 on each original cross-drive edge. For each candidate, compute
the variance of its endpoint difference under the inverse grounded
Laplacian. Unverified candidates never enter the Laplacian. This is a
static batch score, not a model of match probability or nonlinear pose
uncertainty. Increasing K also changes the shortlist: except for nearest,
the smaller budget need not be a prefix of the larger one.

Use the [same E20 verifier, reference separation and E21 optimizer as
RETRO](RETRO.md). One check is one extra comparison of archived submaps.
These counts do not measure transmission costs or runtime.

## Results

| Checks | Order inside shortlist | Usable fits | Proofs | Factors | Factors passing strict replay | Sparse ATE (m) | Dense ATE (m) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | E21 | – | – | 0 | 0 | 11.841386 | 11.138427 |
| 150 | Nearest | 41 | 3 | 5 | 2 | 11.826091 | 11.123182 |
| 150 | Resistance | 17 | 3 | 5 | 2 | 11.826091 | 11.123182 |
| 150 | DINO | 32 | 3 | 5 | 2 | 11.826091 | 11.123182 |
| 150 | Random | 34 | 1 | 2 | 0 | 11.840721 | 11.137942 |
| 600 | Nearest | 67 | 7 | 12 | 2 | 11.829362 | 11.126749 |
| 600 | Resistance | 15 | 3 | 5 | 2 | 11.826091 | 11.123182 |
| 600 | DINO | 40 | 5 | 9 | 2 | 11.825793 | 11.122847 |
| 600 | Random | 34 | 1 | 2 | 0 | 11.845985 | 11.143099 |

Both ATE columns refer to the regular E20 verification rule. In a separate
strict replay, remove any fit that reuses a known E21 proof centre or
texture capture **before** requiring two disjoint new fits. Every two-factor
strict result had sparse/dense ATE 11.833007 / 11.130038 m. With zero
additions the E21 scores stand. The guard cannot recover all earlier
object-track ancestry.

All added factors passed 1 m / 5° with no missing labels, and none connected
a previously unlinked pair of drives. Of 522 reference overlaps, 484 graph
poses passed before the extra checks, 485 for each nonrandom order at either
budget and 484 for random. Only three overlaps were never requested by any
of these policies or the baseline; all three passed throughout. This is too
small to support a generalization claim.

## Reproduce

Use the [RETRO environment and input variables](RETRO.md). The probe also
imports the scalar graph kernel from `graph_select22.py`.

```sh
p=simulation/gazebo/probes
b=simulation/gazebo/baselines
python3 -m unittest test_graph_request22 test_graph_retro22
python3 "$p/graph_request22.py" "$JOB" "$FLAGS" "$FOLDER" "$STRUCTURE" "$NEIGHBOURS" \
  "$E20" "$LABELS" "$b/object-guided-kimera-tables-20261216/trajectory.json" \
  --check "$b/object-guided-kimera-diagnostic-20261216/request.json"
```

In [the results](request.json), `pgo` means nearest; `_fresh` means strict.
Use `--out <new-file>` for another run.
