# Why did the Nov 29 run miss objects with a local ID on both rovers?

Of the 28 missed furnishings in the 97-capture run, 14 had a local owner
observed in at least two visible captures on each rover. **Two of the 14 had
actually been matched**: reservoirs 0 and 1. Their stored terminal edges
were accepted and alignment-valid, but not compatible with current evidence.
The snapshot didn't store the historical reason. Reservoir 1 became compatible
again in the later saved checkpoint; reservoir 0 remained incompatible.
**None of the other 12 had a retained correct proposal** in the 51-edge
terminal table. This does not rule out a transient candidate earlier in the
drive. No majority-correct candidate for these 14 already had an endpoint
occupied by an effective terminal link; overlapping *geometry* or ambiguous
competing owners are separate vetoes.

For diagnosis only, replay the existing direct object/compact RGB-D witness
tests on these same retained source observations. Rank owner pairs by their
furthest achieved stage. Substitute perfect Gazebo camera poses in a
separate column: a failure there cannot be fixed just by moving the shared
coordinate frame. The following refers to the **best eligible owner pair**,
not to an invented historical reject log.

| Target | Observed bottleneck |
| --- | --- |
| Outer pot 0 | At perfect pose, 8/8 capture pairs passed the broad geometric/appearance check; all eight then had fewer than six depth-, color- and proximity-consistent points in at least one direction. |
| Books 0_5 and 0_8 | 2/8 and 7/16 pairs passed the compact broad check, respectively. None passed the reciprocal measured-point count/fraction test, even at perfect pose. |
| Books 0_6 and 0_7; potted rubber plant | For the two books, all 16/16 and 8/8 best-owner pairs failed the 0.78 DINO check. The plant’s 15/15 pairs failed the object appearance gate (DINO or CLIP). This is not proof that lowering descriptor thresholds is safe. |
| Electric motor, book 1_1, ottoman | Strong matches existed with perfect poses, but they came from only 1×4, 2×1 and 1×1 distinct capture IDs, respectively. None supplied the independent two-capture correspondence required by the ordinary direct-certificate route. |
| Control panel and bookcase | Fine witnesses existed with estimated poses but no pair of strong independent witnesses; at perfect poses both gained such a pair. Alignment and sample tolerance merit investigation. A later stored graph is not the terminal transform. |
| Returns table | Its two A mask owners had 4 and 3 high-quality aligned observations (all quality ≥0.89), but neither was in the terminal-frame replay entity evidence window; its supplemental mask budget was full at 85/85. Increasing total disk storage is not a fix for this in-memory selection. |
| Reservoirs 0 and 1 | Historical links existed; hindsight searches also found independent witnesses. Diagnose compatibility and distinguish genuine contradiction from a no-longer-selected witness. |

**Limits:** the terminal file freezes exact decisions and retained source
frames, but not each optimized keyframe pose. Seven later saved loop edges
prevent exact recovery of the historical solver state. The diagnostic uses
the latest saved poses or independent oracle poses and tests direct support
without scheduling budgets, owner-competition vetoes, the native pooled
matcher, or the special one-sided registered route. A passing diagnostic
is *not* a new shared ID and never changes the run.

[Per-owner hypotheses, actual edge status, capture counts and actual predicate return sites](missed-owned-121248.json).
Reproduce with a fresh output path:

```sh
python simulation/gazebo/probes/audit_terminal_misses.py \
  simulation/gazebo/.runtime/20261129-121248-18003 \
  simulation/gazebo/baselines/maze-v1-20261129/actual-terminal-121248.json \
  --output /tmp/nov29-repeated-owner-audit.json
```
