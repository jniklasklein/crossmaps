# E7 · Can a measured encounter rescue a drifting loop? (15 December 2026)

**Offline development experiment.** On the same four-rover [Transfer Hall survey](../object-guided-terminal-20261215/README.md)
and [E6 sparse replays](../object-guided-sparse-20261215/README.md), test three
changes separately: where to measure closure, how much motion uncertainty
to allow, and whether a conflicting observation should veto a whole encounter.
[Main replay](replay.json) · [Living research plan](../../../../docs/object-guided-alignment/README.md)

**Decision:** investigate encounter-level contradictions further. Under nominal
drift with image retrieval, the encounter veto and a 2 m cap recovered 844 of
2,760 true contacts with no wrong picks on the development draws. The same
fixed cap gave exactly the same per-pair outcomes as covariance propagation.
This is **not** evidence that uncertainty modeling solved drift. At twice the
drift the same rule made 52 wrong picks, and on fresh nominal draws it made
120. Prefer the conservative **50 cm** experiment for future comparisons.
No live mapper or radio policy changed.

## What changed

1. **Keep the E6 evidence fixed.** Rank up to two earlier captures per peer
   using the whole-image DINO descriptor (`image`) or eight depth-shape
   statistics (`range`). Both use the same visual RGB-D verifier, not a pure
   geometric SLAM baseline. A certificate is a possible cold confirmation
   from two scheduled fits in one direction, in order, with E5's distinct-view
   and 18 cm / 7° agreement gates. The second fit supplies the transform.
   The matcher gets neither the intended graph nor the telemetry labels.
2. **Screen the certificates before loop checking.** `raw` has no context
   veto. `scene` tests reprojected local part contradictions and nearby-view
   history; `depth` tests free-space contradictions. See the [original
   thresholds](../object-guided-context-20261215/README.md). `union` excludes
   a certificate if either veto fires on either fit. Missing support alone
   is not a veto.
3. **Exploratory encounter screens.** In [the replay](../../probes/terminal_motion_replay.py),
   `coherent` groups by the unordered pair of local visits of the **second**
   fit. If even one scheduled raw certificate for that encounter failed the
   union test, withhold every survivor from that encounter. This can suppress
   a genuine match. The alternative `exclusive` requires both fits to connect
   the same two visits and mutual one-to-one pairing of those visits for
   this rover pair, using union survivors. `rival` checks uniqueness on raw
   certificates before intersecting with union; `both` intersects rival and
   coherent. None creates a new measurement.
4. **Require a separated witness.** [Loop checks](../../probes/terminal_uncertain_cycles.py)
   enumerate simple triangles and squares in the observed graph, including
   spurious links. At each rover, all receipts on one incident edge must be
   ≥4 m from all receipts on the other. The measured proximity partition
   is used only after checking transitivity. One passing loop suffices per
   certificate. Different certificates need not share one globally consistent
   solution. A bridge in the observed graph cannot pass.

| Loop rule | Where translation is measured | Acceptance, in addition to full rotation ≤7° |
| --- | --- | --- |
| `apart` | Each rover's local origin, as in E6 | ≤18 cm |
| `camera` | Every trigger camera | ≤18 cm |
| `flat` / `wide` | Every trigger camera | Fixed ≤50 cm / ≤2 m |
| `uncertain` / `long` | Every trigger camera | Propagated test **and** ≤50 cm / ≤2 m |

A small rotation can move a distant point by a large amount. For a loop
residual `(R,t)` and camera centre `p` in the same local map, the displacement
is `‖Rp + t − p‖`, not `‖t‖`. Check both arrival and departure cameras at each
rover: six origins per triangle, eight per square. The cap applies to loop
displacement; it does **not** relax the original two-fit test or the scoring
tolerance.

[Propagation](../../probes/terminal_uncertainty.py) alternates measured RGB-D
fits with local motion between the two partner encounters. Accumulate `U`
per rover from observed horizontal chord lengths in metres plus absolute
heading changes in radians, including withheld visits. Use the same nominal
maze diffusion for every draw: 6.230 mm per horizontal axis and 0.12064° yaw
per square root of one motion unit. For each local step, translation variance
grows with `|ΔU|`. The shared yaw prefix acts on the baseline; the independent
yaw increment acts on the lever arm from the later camera to the endpoint.
Sum these first-order horizontal contributions into `Σ`. Test
`δᵀ(0.18² I + 7.8147 Σ)⁻¹δ ≤ 1` at each camera, with no added vertical
variance. This uses a nominal three-dimensional 95% ellipsoid, **not** a
calibrated probability of a true association. The estimator never reads
the injected noise scale.

## Measurements

One 120-frame survey, four-frame visits, six possible unordered rover pairs.
Withhold earlier or later visitors for each of 37 proper connected contact
graphs. These **74 sparse cuts** retain 276 true contacts per draw. At 1×
and 2×, seeds 0–9 give 4,440 pair cases each: 2,760 true contacts and 1,680
absent ones. One unperturbed draw at 0×. The full graph and two no-contact
controls are separate. The two rankings schedule the same number of checks:
624–672 per sparse cut, 47,472 across the 74 cuts per ranking; 696 full and
552 per no-contact control. These are replayed jobs, not distinct new fits.

After screening, pick at most one certificate per unordered pair: earliest
second scheduled check, then first check, then certificate index. Judge
**both** camera transforms against simulator telemetry at their own capture
times (each ≤10 cm and ≤5°). A mixed certificate counts as wrong. A deferral
can be a missed contact or a correct abstention. “Absent” below is the subset
of wrong picks on pairs with no actual meeting.

### Main sparse cuts · nominal drift · seeds 0–9

| Ranking / screen / loop | Right | Wrong | Deferred | Absent |
| --- | ---: | ---: | ---: | ---: |
| image / union / apart (E6) | 36 | 0 | 4,404 | 0 |
| image / union / camera | 88 | 52 | 4,300 | 24 |
| image / union / flat or uncertain | 390 | 524 | 3,526 | 232 |
| image / union / wide | 972 | 928 | 2,540 | 404 |
| image / union / long | 944 | 928 | 2,568 | 404 |
| image / coherent / apart or camera | 36 | 0 | 4,404 | 0 |
| image / coherent / flat or uncertain | 116 | 0 | 4,324 | 0 |
| image / coherent / wide or long | 844 | 0 | 3,596 | 0 |
| image / exclusive / wide | 624 | 186 | 3,630 | 62 |
| image / rival or both / wide | 36 | 0 | 4,404 | 0 |
| range / coherent / wide | 810 | 784 | 2,846 | 340 |
| range / coherent / long | 794 | 636 | 3,010 | 276 |

- **Paired comparison:** switching image / wide from union to coherent
  retained 586 right picks, changed 258 wrong to right, deferred 670 wrong
  and deferred 386 right. Of the original 928 errors, 524 were wrong matches
  on pairs that really did meet. Simply checking whether a link exists would
  hide them. With image / union, propagation at 2 m dropped 28 right picks
  without removing a wrong one. With range / coherent it traded 16 fewer
  right for 148 fewer wrong. No general advantage over a fixed cap.
- **Topology:** 1,200 of the 2,760 true contacts are bridges in the intended
  graph. A loop supporting such a contact must also contain a false link.
  Image / union / wide chose 256 correct bridge contacts, leaving 716 on
  genuine cycle edges. Image / coherent / wide recovered 844 of 1,560
  cycle-eligible contacts (54.1%), none on bridges, hence 30.6% overall.
  It recovered 372 in diamonds, 112 in rings and 360 in triangles with tails;
  none in chains or stars. This is post hoc scoring, not a topology prior.
- **Robustness:** image / coherent / wide gave 0–156 right picks per nominal
  draw, including two draws with none. At 0× it gave 156 right / 0 wrong /
  288 deferred. At 2×: 202 / 52 / 4,186; 24 wrong on absent pairs, all 52
  errors in seed 3. At 1× it made 42 / 0 / 18 on the full control and
  abstained on all 120 no-contact cases. These repeated cuts share captures,
  aliases and noise paths; do not treat them as independent trials.

## New noise audit · no further changes to the rules

After screening the E6 results, froze the comparisons and ran ten more
nominal drift draws on the same poses and images ([even](audit0.json),
[odd](audit1.json)). Another 770 variants × 96 arms. Sparse 1× results:

| Image ranking | Correct | Wrong | Wrong on absent | Deferred |
|---|---:|---:|---:|---:|
| union / apart | 0 | 0 | 0 | 4,440 |
| union / uncertain | 308 | 276 | 120 | 3,856 |
| coherent / uncertain | 214 | 0 | 0 | 4,226 |
| coherent / long | 852 | 120 | 52 | 3,468 |

At 50 cm, all 214 successes are on genuine cycle edges. Four draws yielded
any correct picks (10, 12, 16, 18), compared to three original draws (2, 4,
8). At 2 m, 816 of 852 are on genuine cycle edges. All 120 errors are AC
and AD in 60 cuts of seed 13. Even the full control has two errors at 2 m
(39 right); the same control at 50 cm gave 16 right, 0 wrong. Both abstain on
every empty control. Per-pair correct/wrong/defer masks for image/coherent
are identical to fixed gates of the same radii, even in this audit.
With range/coherent/uncertain the sparse audit gives 218 right, 276 wrong.
Neither the shortlist nor the choice to withhold an entire encounter is
neutral. These are **not** 4,440 independent trials of a new environment.

## Receipts and reproduction

[Plans](../../probes/terminal_motion_plans.py) rerank once per cut. Each main
draw checks the E6 bank digest, input provenance, schedule budgets, reference
code and telemetry hash. The four original screens' `apart` score vectors
and correct-pick totals must reproduce E6 for every draw, cut and ranking.
Each draw's `scores` follow `cuts` by index. For a `ranking/screen/loop` key,
`fields` first counts correct, wrong and mixed **certificates**, then true
contacts with only correct, any bad, or no support, absent links with support
and true contacts with any correct certificate. The last two integers are
**pick bitmasks**, not counts: bits 0–5 denote AB, AC, AD, BC, BD, CD in
`links` order. Population counts give right and wrong picks. Intersect the
wrong mask with the complement of `kept` for absent errors.

From the repository root, use the E5 environment and preserved `WORK/wide`
survey with geometry cache. Reuse E6's `WORK/banks` or regenerate it once
with `python "$P/terminal_sparse_bank.py" WORK/wide WORK/banks` after defining
`P`. Choose fresh output paths. The audit makes separate banks for new 1×
seeds 10–19 (even and odd respectively), not fresh camera data.

```sh
P=simulation/gazebo/probes
shasum -a 256 -c simulation/gazebo/baselines/object-guided-sparse-20261215/sources.sha256
python "$P/terminal_motion_plans.py" WORK/wide WORK/plans.json
python "$P/terminal_motion_replay.py" WORK/wide WORK/banks WORK/plans.json WORK/replay.json
mkdir WORK/audit-banks
python "$P/terminal_motion_replay.py" WORK/wide WORK/audit-banks WORK/plans.json WORK/audit0.json --audit 0
python "$P/terminal_motion_replay.py" WORK/wide WORK/audit-banks WORK/plans.json WORK/audit1.json --audit 1
PYTHONPATH="$P" python -m unittest test_terminal_uncertainty test_terminal_uncertain_cycles test_terminal_motion_replay
python "$P/summarize_terminal_motion.py" WORK --check docs/object-guided-alignment/app.js
```

The replay reuses frozen local features, segmentation and RGB-D fits. This is
synthetic drift between controlled stops, not measured continuous SLAM.
The screens were explored on the same hall; even a new seed is not a new
layout. These picks do not establish online latency, communication cost,
fleet consensus, shared-ID accuracy or the accuracy of an optimized map.
