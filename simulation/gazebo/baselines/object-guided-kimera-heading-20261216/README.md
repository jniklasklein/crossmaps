# E19 · Can a street graph bridge opposite views?

## Plan before viewing E19 scores

Six E17 Outdoor drives, all 147,834 pairings. Freeze E18's conservative
`close_dino` rule and append alternatives only on abstention. Preserve each
raw observation, E17 request order, visual priority and two-view policy.
No ground truth to generate or select estimates. Grade with 1 m / 5°.
The target is improved success at 120–180° **without new wrong first
decisions or wrong agreements** on either frozen schedule. Also report
errors outside the 522 benchmark pairs. These are development replays.

- Check existing raw hypotheses using (i) 3D depth occupancy profiles,
  (ii) a consistent configuration of upright nodes at a disjoint place.
  Retain the E18 direct scene veto on these readmissions.
- Test new hypotheses. Keep the 40-node limit. Build a metric graph of
  upright tracks, consolidate near duplicates, match long edges in either
  direction and solve for rotation about gravity and translation. No
  camera-heading filter. A 15 m control tests the new solver locally. A
  30 m ground-plane version controls for larger context. The 30 m spatial
  graph adds differences in road height inferred from local camera motion,
  **not** known ground or measured object centroids. This is a reduced
  gravity-aligned model, not unconstrained 6-DoF registration.
- For each graph test the usual quality checks (≥5 matches, minor-axis
  spread ≥0.4 m, RMS residual ≤0.18 m, best score ≥1.2× rival). Primary:
  ≥6 matches and removing any one changes centre placement by ≤0.18 m
  in both directions. Compare local, planar and spatial with identical rules.
  Diagnostic: can **two disjoint triangles** also predict the pose within
  0.18 m / 3°? A second route hypothesis must not simply be a repeated
  count of one set of nodes.
- Report known-pair success by heading separately from blind search. Audit
  which opposite pairs either ranking requested. Test all agreements and
  audit whether pairs of new estimates have novel track evidence on both
  drives. Equal request counts, **not** equal communication or latency.
  Local archives can include future observations. No live changes.

## Exploratory tests after the first scores

1. Recheck the planar estimates against surface-height profiles from the
   same 30 m context. This failed to recover any new opposite pair.
2. The six successful opposite additions often had only five upright
   matches, but smaller fit residuals than distant aliases. Rather than
   require a sixth node, test rigidity directly: require **every** edge
   length to agree within the existing 18 cm tolerance and every leave-one-out
   fit to place both centres within 18 cm. Compare with requiring a matched
   landmark inside both original 15 m windows. Also test the intersection
   with disjoint-neighbour support. These are exploratory, not held-out.
3. Rigid edges alone still allowed a bad first decision with graph requests.
   The erroneous pair repeated support. Test a one-vote advantage over the
   best enumerated rival and separately discount repeated votes. Challenge
   interpretation by removing width and height in a position-only control.
   Compare the full set of pairwise distances at the tops of upright
   columns whose heights are the observed vertical spans (flat base model;
   this is not a measured world-z coordinate).

## Result · exploratory, not a held-out test

Use the graph for **proposing poses**, not as a second independent vote
for a map join. With `margin`, 137/522 supplied pairs pass instead of 122.
Of those, 130/435 are same-direction (+11), 0/52 transverse (unchanged)
and 7/35 opposite (+4). Mean of the three rates: 12.0% → 16.6%.
At 10 cm / 5° both have only five successes. Of the 522, the new rule
abstains on 385 and returns no wrong pose; **outside** this restricted
test it does return two additional wrong poses. Neither produced a wrong
confirmation. All four new opposite poses concern one drive pair and two
sets of tracks. The position-only control gets the same 7/35: measured
widths and heights help reject an alias in search, not recover more
opposite views. Neither road-height proxies nor column tops show an
additional gain. These results do not isolate a semantic advantage.

Each search uses 6,000 requests. For the graph schedule, keep the first
request; let the best surviving new graph hypothesis for that query and
peer take the second slot. New requests use graph evidence only. This
changes 24 slots for global DINO, 35 for dual. Correct distinct opposite
poses among eligible requests: 1/14 and 1/12 originally; 3/14 and 2/12
with fixed requests and `margin`; 4/15 and 4/14 when reranked. None
contributed to a first confirmation. The same ten unordered drive pairs
are confirmed. Counting directed decisions initially suggests +1 for
each ranking. Require four distinct centres and at least two fresh tracks
on each side of each graph fit relative to the other: all graph/graph
agreements disappear and the counts return to 17/30 and 16/30. This
audit does not prove independence for mixed or older estimates. Test
requests for *unseen* landmarks on another route before live use.

### Controls

Columns: correct known poses /522, correct opposite /35, additional
archive estimates correct / wrong vs E18. Search triples are **correct
first : wrong first : all wrong agreements** before discounting reused
tracks. G and D denote global DINO and dual. G2 and D2 rerank slot two.
An em dash means not reranked. See [summary.json](summary.json) for
guarded counts, unknowns, missed cases and input fingerprints.

| Rule | All | Reverse | Added | G | D | G2 | D2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `e18` | 122 | 3 | 0 / 0 | 17:0:0 | 16:0:0 | — | — |
| `structure` | 136 | 3 | 22 / 9 | 17:0:0 | 16:0:2 | — | — |
| `neighbours` | 156 | 4 | 46 / 19 | 19:0:4 | 19:0:2 | — | — |
| `local_quality` | 132 | 3 | 10 / 52 | 18:0:0 | 18:0:0 | 12:11:37 | 10:11:34 |
| `local` | 128 | 3 | 6 / 1 | 17:0:0 | 17:0:0 | 17:0:3 | 17:0:3 |
| `local_triangles` | 124 | 3 | 2 / 0 | 17:0:0 | 17:0:0 | 17:0:0 | 17:0:0 |
| `local_depth` | 124 | 3 | 2 / 0 | 17:0:0 | 16:0:0 | 17:0:0 | 16:0:0 |
| `short` | 122 | 3 | 0 / 0 | 17:0:0 | 16:0:0 | 17:0:0 | 16:0:0 |
| `flat_quality` | 253 | 9 | 203 / 303 | 19:3:23 | 17:5:23 | 5:25:274 | 4:26:229 |
| `flat` | 202 | 5 | 122 / 37 | 19:1:2 | 17:2:9 | 12:11:73 | 12:10:56 |
| `flat_triangles` | 193 | 5 | 109 / 21 | 18:2:2 | 17:2:8 | 16:7:59 | 16:6:43 |
| `flat_depth` | 147 | 3 | 41 / 1 | 20:0:0 | 16:0:0 | 20:0:6 | 18:1:6 |
| `regional_quality` | 253 | 9 | 203 / 303 | 19:3:23 | 17:5:23 | 5:25:267 | 4:26:229 |
| `regional` | 202 | 5 | 122 / 37 | 19:1:2 | 17:2:9 | 12:11:73 | 12:10:56 |
| `regional_triangles` | 193 | 5 | 109 / 21 | 18:2:2 | 17:2:8 | 16:7:59 | 16:6:43 |
| `regional_depth` | 147 | 3 | 41 / 1 | 20:0:0 | 16:0:0 | 20:0:6 | 18:1:6 |
| `position` | 136 | 7 | 28 / 5 | 18:0:0 | 17:0:0 | 18:1:1 | 17:1:1 |
| `wide` | 208 | 3 | 120 / 12 | 22:0:11 | 20:1:13 | 20:2:75 | 21:2:49 |
| `wide_stable` | 177 | 3 | 79 / 5 | 20:0:0 | 18:0:6 | 18:2:37 | 17:2:27 |
| `wide_triangles` | 173 | 3 | 72 / 5 | 20:0:0 | 18:0:5 | 18:2:35 | 17:2:26 |
| `rigid` | 137 | 7 | 32 / 5 | 18:0:0 | 17:0:0 | 18:1:1 | 17:1:1 |
| `central` | 137 | 7 | 32 / 5 | 18:0:0 | 17:0:0 | 18:1:1 | 17:1:1 |
| `disjoint` | 125 | 3 | 3 / 0 | 17:0:0 | 17:0:0 | 18:0:0 | 17:0:0 |
| `margin` | 137 | 7 | 32 / 2 | 18:0:0 | 17:0:0 | 18:0:0 | 17:0:0 |
| `caps` | 137 | 7 | 32 / 2 | 18:0:0 | 17:0:0 | 18:0:0 | 17:0:0 |

### Reproduce

Use the [E18 environment, E17 job and prediction files](../object-guided-kimera-rescue-20261216/README.md)
including the working-tree scene modules. JOB is the sealed E17 cache,
FLAGS the directory containing the E18 predictions, LABELS the external
reference root and E19 a **new empty directory** outside the repository.
Use single-threaded BLAS and the same NumPy and OpenCV versions. Only the
scorer needs reference data. Run from the repository root:

```sh
p=simulation/gazebo/probes
b=simulation/gazebo/baselines
clang++ -O3 -std=c++17 -Wall -Wextra -fPIC -shared "$p/graph_edges19.cpp" -o "$E19/edges.dylib"
python3 "$p/graph_proposal19.py" "$JOB" "$E19/edges.dylib" "$E19/regional.npz" --elevation
python3 "$p/graph_proposal19.py" "$JOB" "$E19/edges.dylib" "$E19/local.npz" --elevation --radius 15
python3 "$p/graph_proposal19.py" "$JOB" "$E19/edges.dylib" "$E19/flat.npz"
python3 "$p/graph_proposal19.py" "$JOB" "$E19/edges.dylib" "$E19/untyped.npz" --untyped
python3 "$p/graph_neighbours19.py" "$JOB" "$E19/neighbours.npz"
python3 "$p/graph_structure19.py" "$JOB" "$E19/structure.npz" --cache "$E19/depth.npz"
python3 "$p/graph_context19.py" "$JOB" "$E19" "$E19/depth.npz" "$E19/context.npz"
python3 "$p/graph_score19.py" "$JOB" "$FLAGS" "$E19" "$E19/structure.npz" "$E19/neighbours.npz" "$E19/depth.npz" "$LABELS" "$b/object-guided-kimera-rescue-20261216/summary.json" --check "$b/object-guided-kimera-heading-20261216/summary.json"
python3 -m unittest test_graph_neighbours19 test_graph_structure19 test_graph_request19 test_graph_proposal19
```

The check compares E18 controls, aggregate scores and exact input file
hashes. Different toolchains may change archive bytes. Use `--out` with
a new filename instead of `--check` to retain a separate reproduction.
