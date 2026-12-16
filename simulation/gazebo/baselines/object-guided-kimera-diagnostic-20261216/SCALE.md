# E23 · Can a rover check its own distance scale?

Exploratory follow-up, frozen **after** E22 and looking at reference
path lengths. All six streams used the same wheel + IMU method. Successive
centre chords total 6.7–7.4% more distance than the reference chords on
each drive. This is diagnostic information, not a calibration value.

Test before scoring: use only existing local depth-backed RootSIFT
observations. On adjacent sampled frames separated by ≥1 m, a stationary
3D point should agree in world coordinates. Project its discrepancy onto
the **body** displacement, not the camera lever arm. Require reciprocal
appearance ≥0.90, residual transverse to travel ≤0.15 m, implied distance
multiplier in [0.75, 1.25], ≥3 correspondences and ≥0.4 m spatial extent.
One median per frame pair; one median per drive; fewer than 10 pairs
means no change. No ground-truth, map residual or other rover is an input.

Primary: one scalar from the whole local drive. Controls: first quarter of
elapsed time, disjoint first/second halves, shuffled descriptor ownership,
and transferring the median from the five **other** drives. Evaluate the
same E21 measured 135 factors with the same weights, same original tree
initialization and same 598 centre / 32,351 capture scoring. Also test the
isolated two-drive group without any third drive. Never refit or rescale
the cross-rover measurements, depth or rotation. Change only local odometry
translations about the first body pose, including interpolated positions.
Score local shapes after one rigid fit per drive separately as a diagnostic.
Any reference similarity fit is evaluator-only. Do not select among controls
after reading the outcomes. This is not a full reconstruction with recalibrated
submaps, a held-out benchmark, live adaptation, or evidence of better matching.

## Follow-up chosen after the primary readout

Primary cut RMSE to 7.29 m but produced factors much closer to 1 than the
diagnostic trajectory fits. Check for dependence on noisy far depth. Keep
the nearer 3D measurement and use only the bearing at the farther view in
the residual. Test the **opposite** choice too. Reject weak parallax
(displacement component normal to the ray below 20% of its norm), retain
the E23 transverse, scale, support and extent checks. Keep other settings
and aggregate scores. Include a prefix run, descriptor-shuffle control
and sensitivity at twice the parallax floor; no choice of threshold from
the scores. No replacement of the primary or live deployment.

## Temporal check chosen after the bearing scores

The far and near order reverses in the two-drive test. Compare fixed
**first-quarter** calibration using both depths, near depth, far depth,
and the symmetric mean of the two one-depth estimates (identity on a
missing side). Use sensors exclusively. Also report full-drive symmetric
calibration as a sensitivity. Freeze factors before loading references.
On the remaining 75% of each run, without using any loop constraints,
measure length RMSE on pairs exactly ten centres apart, i.e. absolute
displacement length, not travelled distance or a 6D error. Also score the
local shape under a separate rigid fit on each suffix. The full graph
using all 135 original measurements remains a retrospective outcome even
with prefix-only calibration. Same drives, not a held-out dataset.

## Results · metres

| Calibration | Six centre | Six dense | Pair centre | Pair dense |
| --- | ---: | ---: | ---: | ---: |
| Original | 11.841 | 11.138 | 7.959 | 7.886 |
| E20 cached ratios | 8.020 | 7.599 | 6.287 | 6.194 |
| Primary · two depths | 7.288 | 6.845 | 4.531 | 4.433 |
| Primary · first quarter | 7.590 | 7.048 | 3.227 | 3.169 |
| Primary · first half | 8.315 | 7.765 | 4.637 | 4.540 |
| Primary · second half | 6.397 | 6.030 | 6.099 | 6.050 |
| Primary · other drives¹ | 6.974 | 6.560 | 4.432 | 4.338 |
| Near depth | 4.619 | 4.345 | 2.139 | 2.308 |
| Far depth | 3.008 | 2.937 | 2.827 | 2.774 |
| Near depth · stronger parallax | 4.916 | 4.861 | 6.832 | 7.132 |
| Symmetric · full drive | 2.261 | 2.176 | 1.848 | 1.897 |
| Near depth · first quarter | 3.126 | 3.087 | 3.573 | 3.491 |
| Far depth · first quarter | 5.334 | 5.207 | 4.004 | 3.906 |
| Symmetric · first quarter | 4.009 | 3.926 | 3.769 | 3.675 |

¹ Median of the other five drives, or only the other member for the
two-drive test. Not the local-only method. All rows use an identical
rigid scoring rule. The E20 row directly reuses the recorded E20 ratios,
without running the matching front end again. Shuffling assignments
caused all six drives to fall back to identity for both primary and
near-depth (zero improvement; no claim that this isolates the effect
of appearance). Primary: 40–108 valid pairs per drive, one fallback
for quarter and one for second half. Near-depth quarter: 14–22 per
drive; no fallbacks. Pairs can reuse views, so counts are not IID.

For point positions x and y in the same nominal local coordinates,
body travel d, and chosen ray direction u, use P = I − uuᵀ. Estimate
s = 1 − ⟨P(y−x), Pd⟩ / ‖Pd‖². P = I for the two-depth method.
The perpendicular check is in the projected subspace. The other
depth still contributes to selecting the nearer observation, the
input quality gate and the extent check. The symmetric version
averages two independently filtered *drive medians*, not poses.
All corrections multiply the local translations, never the truth
or the rigid trajectory alignment. No new cross-robot messages.

## Temporal control · no loops during suffix scoring

| Later displacement length error (m) | Pairs | Raw | Two depths | Near | Far | Symmetric |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| acl_jackal | 75 | 5.359 | 3.203 | 1.353 | 1.781 | 1.566 |
| acl_jackal2 | 45 | 6.337 | 4.036 | 2.283 | 3.291 | 2.775 |
| sparkal1 | 78 | 5.343 | 1.154 | 2.802 | 2.775 | 2.789 |
| sparkal2 | 87 | 5.617 | 3.954 | 0.450 | 2.375 | 1.386 |
| hathor | 73 | 5.618 | 5.618 | 0.908 | 0.829 | 0.590 |
| thoth | 28 | 5.399 | 3.544 | 0.941 | 2.283 | 0.742 |
| Pooled | 386 | 5.588 | 3.817 | 1.678 | 2.284 | 1.867 |

These are overlapping ten-centre intervals. No angular error is scored
by this length test. Suffix shape after independent rigid fits, pooled
over 447 centres: 7.668 m raw vs 2.245 m near. The prefix uses elapsed
time relative to the recorded duration, not a causal trigger. No model
was selected per drive. The symmetric full-drive result (2.261 m,
down 80.9%) is the best **exploratory** result, not a prospective score.
The ordering changes with window, route and parallax. It cannot
establish an absolute wheel defect, a superior semantic matcher,
or performance relative to a different local estimator. Next: freeze
one protocol, rebuild submaps using the recalibrated travel, and test
a new drive with no retuning.

[Primary](scale.json) · [Bearing](bearing.json) · [Temporal](temporal.json)
· [Reproduction](README.md)
