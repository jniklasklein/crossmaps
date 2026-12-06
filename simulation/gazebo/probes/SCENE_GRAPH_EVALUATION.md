# Scoring a scene graph against Gazebo

The current graph says **which measured entities were observed together**, not what rests on a table, which thing is a chair, or which two pieces touch. Gazebo names are used only by the grading code. They never select nodes, aliases, links, supporting captures or a route.

Run the following from the repository root with the simulator Python environment. A route must have a complete frozen optical-truth snapshot, a matching SHA-256-bound estimator cutoff and its original retained keyframes.

```sh
python simulation/gazebo/probes/score_scene_graph.py simulation/gazebo/.runtime/<run-id> --write-sidecar
```

The optional switch atomically publishes `scene-graph-evaluation.json` inside that specific simulator run. It does not change a map, start either rover, or replay segmentation. Without it the report goes to standard output; `--output NEW_FILE` writes a new report outside recordings. The result binds the run ID, ordered capture digest and estimator cutoff digest. An incomplete or unavailable online ledger must not be interpreted as zero matches.

### Four distinct questions

| Report field | Question |
| --- | --- |
| `local_at_capture`, `shared_at_capture` | What direct source IDs did the two cameras actually record, and which native shared IDs were confirmed just after each capture? No backfilling. |
| `actual_scene_shared_at_capture` | What *derived scene-graph* shared IDs were recorded just after each capture? Only available in runs recording a complete, digest-bound scene ledger. It is **unavailable** on both Nov 29 drives. The scene ledger includes shared IDs derived through confirmed local equivalences, unlike the native ledger. |
| `prefix_replay` | What if the production local repair rules had run on the same input up to each capture, preserving the original native decision stream? A changed display anchor is a switch. No future support is allowed. This is a counterfactual, not a claim about a historic dashboard. |
| `terminal_scene_graph`, `terminal_repaired_scene_graph` | What can the final map represent if we build a graph from the full frozen route, without/with reversible local aliases? Later evidence may correctly explain earlier observations here; that does not mean those identities were known earlier. |

### What counts

- An eligible **object-view** is a named instance in one camera capture independently occupying at least 0.075% of the depth-validated sampled image. Named walls and the parquet floor are included. Unmodeled structures and unknown or occluded pixels are not identified as named objects. Point measurements use the prior route judge's strict reprojection test; classifying an owner requires at least six known points, at least half its samples known, and a 70% majority. These are **not** dense camera-mask or boundary IoU scores.
- **Local continuity:** for each source session and physical name, compare the sets of owners with classified supporting points at successive owned observations. No common ID = a disjoint transition. Adjacent captures and reacquisition after one or more missing captures are separate. Multiple simultaneous IDs and IDs that accumulate two distinct names on at least two captures apiece are also reported; a region that is never owned cannot score a switch, so read this alongside coverage. A gap can reflect absence from the camera *or* missing named support.
- **Cross-rover capture-pair recall:** count each pair of observations of the same visible physical object, one from each rover (not necessarily simultaneous). Recover it only if classified support carried at least one identical confirmed shared ID at the respective times. Precision includes classified differently named sightings assigned a common ID. Missing IDs reduce recall; uncertain predictions are not proven negatives. Repetitions of popular sights such as the floor are correlated, not independent trials, and should not be mistaken for equally weighted distinct objects.
- **Terminal shared nodes:** each rover must independently support a name on two or more captures and with at least 70% of its classified node observations. The two names must agree. A node correct on one side but without scored support on the other is *unscored*, not known correct. Report distinct instances separately from duplicate shared IDs. A local alias safety check grades the two raw members separately and also counts differing named members visible in the same capture, before pooling can hide a neighboring-object merge.
- **Co-observed relations:** ground-truth opportunities are all distinct pairs independently visible in at least two retained captures (including pairs with no inferred nodes). For each emitted edge, independently name each endpoint from *other* classified captures, excluding the witness under test. Both current endpoints must match these names and be jointly visible in at least two of that edge's saved witnesses. A contradicted or internally inconsistent tested witness prevents a clean pass. Unknown endpoints and inadequate independent evidence are **insufficient evidence**, not correct and not evidence that the physical relationship is false. Report precision among adjudicated edges, supported fraction of **all** emitted edges, and recall over distinct physical instance pairs. One physical pair is credited once even if many fragmented edges describe it.

The relation is evaluated on the actual graph's bounded edge list and witness sample, not by constructing a second graph from ground truth. Edge, per-frame owner and witness budgets are included so clipping remains visible. Terminal endpoint naming is deliberately retrospective; do not present its numbers as online recognition. Repeated captures need not be independent viewpoints. The comparator cannot evaluate moving or unknown geometry, unobserved objects or semantic/spatial predicates that the graph does not predict.

### How to evaluate the next matcher change

1. Compare on the **same frozen captures** first. Report named local coverage, adjacent and post-gap ID loss, shared sighting recall **and** false neighboring-object joins. A method must not improve switch counts simply by withholding more IDs.
2. Keep a distinct, previously unselected drive for confirmation. Report distinct instances separately from many repeated sightings of the same wall or floor. If a shared ID never existed before leaving, retention is **not measurable**; report failure to establish the ID instead.
3. For a bad shared match, inspect the actual earlier camera witnesses, not the latest parked map. Bounded `incorrect_examples` identify the two robot sessions, capture IDs, physical names and the mistaken shared ID. A clean-looking local mask can still refer to a different neighbor across rovers.
4. Keep simulator names out of proposals and acceptance. Derive a new testable rule from measured input, run it on all eligible links (not just the error it was designed around), and record both correct links lost and cases without evidence before deploying it.

See the [first controlled return](../baselines/maze-v1-20261130/atrium-return.md) for a case that distinguishes a missing owner, a changed local ID, and an incorrect shared link.

To investigate a false identity, inspect `incorrect_examples` under the
appropriate capture-time score. Each example gives both source sessions,
capture IDs, the independently measured names and the shared ID(s) that
incorrectly connected them. `incorrect_view_pairs` counts every scored
error even if only eight examples are shown. Terminal
`wrong_shared_node_examples` are separate retrospective judgments: they
include two named witness captures per source, not evidence that the node
was accepted at those times.

### When do good local owners become a published shared ID?

[Original crate evidence, shown on three camera panels](../baselines/maze-v1-20261201/crate-competition.jpg): rover A had **two different owners in the very same capture**. E57 measured 128 crate and zero pot points there; the rival E51 measured 24 crate and 27 pot points. Orange/green comes from independently depth-checked simulator labels, not from either matcher. A fixed-estimated-pose [replay of all 110 captures](../baselines/maze-v1-20261201/reverified-incumbent-all-132824.json) retained the repeatedly reverified E57 ↔ E60 link at 109 and 110 rather than allowing a weaker pooled claim to occupy the endpoint. The [97-capture](../baselines/maze-v1-20261201/reverified-incumbent-control-133838.json) and [128-capture](../baselines/maze-v1-20261201/reverified-incumbent-control-112831.json) A/B controls had identical assignments at every step. One wrong judged link in the latter control persisted in both arms. These comparisons isolate retention; they do not increase the count of distinct shared objects.

`score_owner_conversion.py <run>` follows the recorded **scene camera ledger** in capture order. It counts a source owner once per capture, regardless of mask or point count. Its ID is repeatedly nameable only after at least two agreeing capture votes and at least 80% agreement across all votes for that ID, including unknowns. A visible instance is converted when both rovers have such an owner in the same published group and no other repeatedly named instance is in that group. Unknown group members are not evidence of correctness. A qualifying owner need not have pure mask boundaries or cover every viewpoint; multiple owners for one object are reported. This measures **map membership**, not the fraction of camera pixels with a correct overlay. Earlier captures never borrow later memberships or truth votes.

| Recorded decision at route end | [110 captures](../baselines/maze-v1-20261201/paired-funnel-132824.json) | [97 captures](../baselines/maze-v1-20261201/paired-funnel-133838.json) |
| --- | ---: | ---: |
| Jointly visible instances (including floors and walls) | 65 | 66 |
| Neither / only one rover had a repeatedly named local owner | 6 / 19 | 9 / 15 |
| Both had one, no common published ID | 17 | 24 |
| Both had one, same published ID | 23 | 18 |

The terminal RGB-D diagnostic in each report freezes estimated poses and logs the furthest stage reached by any correctly named pair for each **missed furnishing**. Across the two runs, respectively, 5/13 and 9/18 were not represented as a same-object pair in this particular matcher’s input; 3/13 and 6/18 had reciprocal pixel/depth support but no two strong independent witnesses; 2/13 and 1/18 reached those witnesses without becoming an exclusive certificate. Lowering a DINO threshold cannot repair missing measurements or resolve a competition between two similar objects. Other routes, such as compact parts and structural tracks, are not being diagnosed here.

In a separate empty-registry control on those same captures, doubling `max_entities` from 256 to 512 while leaving the verification budget unchanged reduced correctly recovered furnishings from [21 to 16](../baselines/maze-v1-20261201/capacity-132824.json) and [19 to 17](../baselines/maze-v1-20261201/capacity-133838.json). A larger roster changes which competitors get checked; it does not simply add verified links. These controls are not replayed dashboard histories. Reproduce with `compare_owner_capacity.py <run> --output <new-file>`. Do not change the live capacity based on a single missing candidate.

An additive control deliberately kept existing direct links and tested only *additional* unclaimed direct endpoints. All rivals participated in the RGB-D check before filtering occupied endpoints. Neither selecting more viewpoint-diverse evidence nor favoring views nearest the other rover’s camera position and direction added any eligible links. The larger roster added five pairs on each drive, but **zero newly named physical instances**. Of the ten extra pairs, eight were duplicate associations on already recovered objects and two could not be graded. [110-capture shadow](../baselines/maze-v1-20261201/shadow-recall-132824.json) · [97-capture shadow](../baselines/maze-v1-20261201/shadow-recall-133838.json). These controls do not change the online estimator.

The [separate split-view, size and color-contact proposal](../baselines/maze-v1-20261130/owner-cue-controls.md) also has a chronological stress test: `score_first_acquisition_prefixes.py <run> --output <new-file>`. Recompute the map poses from retained sensor captures in their original order, test every tenth capture and the last capture, and exclude all owners occupied in the original published scene at the same instant. At 11 sampled cutoffs on the [110-frame drive](../baselines/maze-v1-20261201/causal-surface-132824.json) there were seven distinct additional owner pairs, zero judged wrong, one never graded; at 10 cutoffs on the [97-frame drive](../baselines/maze-v1-20261201/causal-surface-133838.json) seven additional pairs, zero judged wrong, none left ungraded. Instances can recur across cutoffs. The final new instances on the latter drive were a handwheel, reservoir 1 and two distinct books; none was a pot. These are unpublished *proposals*. Sparse checkpoints, a single maze layout and an estimator that does not feed its experimental link decisions back into later occupancy are not a live safety/precision guarantee.
