# What stable identity means here

There are three different questions. Does a rover give the same measured surface the same local name when its mask changes? Did both rovers measure a particular piece of the same surface? Is there enough independent evidence to give their *whole objects* a common scene-graph ID? A positive answer to one is not automatically a positive answer to the next.

- [Local camera stability](steady-segments.md): saved physical camera observations, real eSAM replay, a controlled split-mask test, two simulated routes, the coverage/accuracy trade-off and reproduction commands.
- [Shared patches and revisits](patch-correspondences.md): independent instance labels, three routes, and a test that rebuilds the estimator in capture order. Includes missed returns, unscored observations and incorrectly matched individual points.
- [Text search](../../../../crossmaps_dino_experimental/TEXT_QUERY.md): separate, read-only visual search; class-level text similarity is not evidence that two similar-looking pots are the same instance.

## Whole-owner negative evidence

A particular two-view RGB-D certificate had linked one rover's first terracotta pot to the other rover's second. A 4 cm distance cutoff by itself also wrongly suppressed a correct, partially seen watering can. The replacement veto requires **both** distance disagreement and poor cross-camera visibility: in both selected capture pairs, the median measured nearest-surface distances must exceed 4 cm in both directions, **and** fewer than one third of points each way must project into the peer footprint and agree with its recorded depth. A missing or degenerate footprint is not evidence of disagreement. The convex footprint and 2 px margin are deliberately generous. This check can decline the winning match; it cannot invent a different one or promote a runner-up.

Identical recorded captures and terminal estimated poses, observed at each growing prefix. Counts below are **distinct whole-owner direct certificates**, judged from their supporting captures using simulator truth *after* matching. The same certificate can be emitted repeatedly. This is not total system precision, ground-truth geometry as an input, or a live pose-estimation comparison.

| Scored maze drive | Correct, old → new | Incorrect, old → new | Unscored, old → new |
| --- | ---: | ---: | ---: |
| [Nov 30 atrium return](peer-guard-20261130-112831-46640.json) | 7 → 7 | 1 → 0 | 2 → 2 |
| [Nov 29, 12:40](peer-guard-20261129-124043-21109.json) | 15 → 15 | 0 → 0 | 3 → 3 |
| [Nov 29, 13:59](peer-guard-20261129-135930-25713.json) | 8 → 8 | 0 → 0 | 1 → 1 |

On Nov 30 the rejected pot pair was the same wrong association at 25 prefixes, not 25 distinct false matches. The distance-only alternative would also have removed five repeated, correct watering-can decisions. The combined veto preserved them. Maze validation enables the guard; use `--no-object-residual-guard` for a control. It is **not** enabled by default on physical rovers.

Reproduce from the repository root in the simulator's Python environment (read-only, no clean-up or new slots):

```sh
python3 simulation/gazebo/probes/replay_neighbor_guard.py simulation/gazebo/.runtime/20261130-112831-46640
```

For the next accuracy comparison, count correctly shared **whole instances**, wrong neighbor merges, and return-view coverage separately from measured patch matches. A larger number of colored masks by itself is not an improvement.
