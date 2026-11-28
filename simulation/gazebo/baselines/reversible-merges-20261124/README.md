# Ordinary lab accuracy and reversible alignment controls

## What the original pipeline achieved in the ordinary lab

The one usable ordinary (non-twin-room) [Gazebo scorecard](ordinary-original-scorecard.json)
has **18/18 capture-time ground-truth associations**. All **32/32 accepted
RGB-D loops** met both the 10 cm and 5° ground-truth thresholds. The final
shared relative camera pose had **3.88 mm translation RMSE and 0.057°
rotation RMSE** over 12 paired observations. The checkpoint had automatic
alignment enabled, no external anchors, no operator-pinned loops, and only
session-start events; these were not manual links.

Both cameras had substantial shared visibility. Across the retained captures,
rover A's local camera trajectory covered **7.05 cm**, and B's was stationary
to odometric precision. Pair timestamps are nearest-neighbour, not guaranteed
simultaneous (1.33–59.33 s apart). These are repeated measurements of one easy
scene, not 32 independent encounters. They demonstrate accurate alignment in
this setup, **not** millimetre mapping on a long drive, loop closure recall,
surface IoU, or the ability to reject other rooms. The other saved ordinary
evaluation had zero associated truth poses and supplies no accuracy estimate.

## Recovery and stability protocol

These are chronological *captures* from existing recordings, not new Gazebo
acquisitions. In the [ordinary control](regular-lab.json), deliberately seed
one true alignment; the frozen original evaluator scored all retained loops
as correct. Feed the remaining retained, verified pairs as new evidence.
Separately rerun the production RGB-D verifier after modifying one camera
in memory: (a) dim it by 30%; (b) add a colored opaque foreground rectangle
over 18.75% of its pixels with a nearer depth of 0.5 m. The seed is the same
unmodified measurement for all three arms. These are reproducible image
interventions, not a simulated person or a furniture-motion sequence.

In the [clean](painted-clean.json) and [noisy](painted-noisy.json) twins,
deliberately seed the first loop whose *both* endpoint captures are inside the
separate-room hold (all verified pairs in that hold were GT-scored wrong).
It is marked automatic, not operator-pinned. Omit any earlier edges. For each
next verified loop, run the actual revision decision code with only current
and older raw camera poses and measurements. The decider gets **no room
labels, future optimized poses, recorded decisions, or simulator truth**.
It reads correction candidates, not new retrieval, and does not run the
legacy bootstrap/extra confirmations. There is no test-time retuning of a
threshold within a trial. The ordinary verifier test is conditional on these
originally selected pairs, not a fresh end-to-end retrieval benchmark.

Store the selected edges at the end of the first gallery visit, immediately
before the return, and at the finish. Re-solve the detached graph with only
those selected loops using the native optimizer. Score it on the final
return's saved independent truth (**three A→nearest-B capture pairs per
twin-room trial**). Future local odometry is used only to propagate a selected
alignment. An empty set is an unmerged map, never zero error. Captures are
ordered by the newer endpoint, stable ID for ties. Exact verification
receipt times were not retained, so transition times are capture-order
simulation times, not time-to-recovery wall latency. Do not interpret
post-return fits as prediction of the return. These two stress-test cases
are diagnostic regression fixtures, not a validation split for model tuning.

### Results with prospective confirmation

| Seeded trial | Changed its mind? | Status at the final return |
| --- | --- | --- |
| Ordinary lab, unchanged | No; 31 subsequent verified pairs | Correct original seed retained |
| Same, 30% darker B camera | No; 31/31 pairs reverified | Original seed retained; changed fits differed by at most 5.9 mm / 0.093° from original measurements |
| Same, nearer opaque foreground | No; 31/31 pairs reverified | Original seed retained; at most 6.8 mm / 0.087° fit change |
| Deliberately false seed, clean twins | No | Still wrong: 7.70 m / 10.14° return-pose RMSE (3 pairs) |
| Deliberately false seed, noisy twins | Withdrew after 51.67 capture-time seconds | No cross-rover map; no pair to score |

The ordinary perturbations are stability tests: the original unmodified
seed was correctly scored, but similarity to the unmodified fits is not
fresh ground truth for every altered observation. On the noisy twin run the
policy did remove a bad seed without accepting a hasty replacement, but
neither twin run recovered a correct map by the final rendezvous. A useful
next improvement must **recover**, not just increase abstention.

## Reproduce

From the checkout root with the simulation Python environment:

```sh
sim=simulation/gazebo
records=crossmaps_dino_experimental/.runtime/collaboration
python3 "$sim/probes/recovery_trial.py" "$records/20261124T130335Z-254a0d" "$sim/.runtime/20261124-140331-3218"
python3 "$sim/probes/recovery_trial.py" "$records/benchmark-20261124-145751-10174" "$sim/.runtime/20261124-145751-10174"
python3 "$sim/probes/recovery_trial.py" "$records/benchmark-20261124-151001-12301" "$sim/.runtime/20261124-151001-12301"
```

Output is JSON on stdout. Original recordings must be present; the probe does
not write to them, use a rover connection, or start Gazebo.
