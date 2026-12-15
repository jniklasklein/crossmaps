# E8 · Can a pair confirm a place without a third rover? (15 December 2026)

**Offline experiment, not a live mapper change.** On the same four-rover
[Transfer Hall](../object-guided-terminal-20261215/README.md) recordings,
separate two questions:

- Can two rovers identify an unusually distinctive encounter in their **existing**
  archives and corroborate it with different camera views, without a fleet loop?
- If the pair still has no answer, is it worth actively choosing one additional
  archived viewpoint instead of simply requesting the most similar image?

**Decision.** Prioritize the first idea. At nominal drift with DINO retrieval,
reusing evidence with the visit-level distinctiveness test recovered 2,346 of
2,760 real contacts, including 1,020 of 1,200 bridges, with no wrong picks.
The best evidence for active scheduling is much weaker: when initial downloads
were deliberately restricted, active selection plus a flexible anchor beat
an otherwise identical passive policy by just 20 correct picks, then 10 on
the second set of noise draws. It **lost** to passive with a fixed anchor.
Do not attribute the large recovery to the request policy or claim safety
outside this survey.

[Machine-readable results](replay.json) · [Living research plan](../../../../docs/object-guided-alignment/README.md)
· [E7 comparator](../object-guided-uncertainty-20261215/README.md)

## What is new in this experiment?

Test a proposed alignment against the **most confusable other local place**,
not just a fixed image-similarity threshold. Require geometrically consistent
observations of the proposed place and check for contradictions. If one
plausible explanation remains but lacks support, predict where a local depth
sample would land in a peer camera before asking for the image. No global
object IDs, common map frame or third rover are required for this fallback.
This is a candidate contribution to test, not a priority claim for retrieval,
ratio tests, active perception or scene graphs separately.

## Paired design

- Reuse the [E6 cuts and drift](../object-guided-sparse-20261215/README.md):
  120 calibrated RGB-D captures, 5,392 frozen pair fits, four views per visit.
  Each of 37 sparse connected layouts is replayed with the earlier or later
  visitor to missing meetings withheld. Each draw thus has 74 sparse cuts,
  one all-contact control and two no-contact controls. Withhold whole visits,
  not individual matches; the same trajectory still governs local pose drift.
- Replay once at 0×, seeds 0–9 at nominal 1× (development) and stress 2×,
  plus the prior E7 1× audit seeds 10–19. The audit perturbs the **same**
  recordings; even its noise draws were previously used for E7. These are
  correlated replay decisions, not new scenes, independent trials or measured
  driving errors. The experiment is retrospective, including the archive
  comparisons. It neither moves a rover nor acquires a new physical exposure.
- In each cut, retain the original top-two-per-earlier-peer schedules
  (`image`: pooled DINO; `range`: eight depth-shape statistics). **Both** use
  the RGB-D verifier. The range schedule changes *initial retrieval only*;
  appearance summaries are still available to the fallback and request arms.
- `full` uses that schedule unchanged (624–672 checks per sparse cut);
  `cold` admits only the first target image per requester and remote visit,
  including later checks against that same downloaded target. Local history,
  prior owner-side scene checks and the summary directory remain available.
  This is a reduced-download counterfactual, **not** a fresh sensor stream.
  Do not confuse the initial schedule `full` with the all-contact layout.
- Before grading, apply each policy to all six unordered rover pairs,
  including those that never met. After decisions, compare **both** camera
  transforms of a selected certificate against simulator telemetry at their
  capture times. Each must be within 10 cm and 5°; mixed counts as wrong.
  One pick or deferral per pair. Initial E7 picks are locked, including errors.
  This is not a jointly optimized map or an online commitment.
- A bridge is a **true** contact whose removal leaves no alternative path
  between its endpoints in the intended contact graph. Determine this only
  during scoring, never as a hint to the policy. Each nominal cohort has
  4,440 sparse decisions: 2,760 real contacts (1,200 bridges, 1,560 on
  genuine loops) and 1,680 absent pairs.

## From stored views to one additional request

[Selection](../../probes/terminal_active.py) · [Decision and score](../../probes/terminal_active_replay.py)
· [Optional pixel witness](../../probes/terminal_active_witness.py)

1. **Keep the E7 screen.** A certificate is a pair of scheduled native fits
   in one direction, with distinct-view and 18 cm / 7° agreement checks.
   Withhold an encounter if any scheduled certificate for the same trigger
   visit pair fails the scene or depth guard. Visits use measured camera
   positions (<4 m within a rover, transitivity checked). `loop` takes the
   earliest surviving certificate with a separated E7 triangle/square and
   the 50 cm uncertainty-aware loop cap. The full-schedule result must match
   E7's correct and wrong masks exactly.
2. **No-request alternatives.** Fill still-open links with the earliest
   eligible coherent certificate that uses four distinct capture IDs and
   the same pair of visits in both fits. `direct` requires only this test.
   `dino` and `reuse` also require a distinctive visit pair, respectively
   using DINO and DINO plus colour. These are parallel alternatives, not a
   cascade through `direct`. All request arms start from `reuse`.
3. **Distinctiveness.** Compare all views of the two visits with cosine on
   FP16 DINO descriptors. For `reuse`, average that with cosine on 72 FP16
   square-root histogram bins (18 hue × 4 saturation; 144 B per image,
   stride 4, saturation >48). Use DINO only when either image lacks colour
   support. The visit score is the mean of the two directed average best
   image scores. Compare either endpoint against every other retained visit
   of these two rovers, including same-rover alternatives. For the strongest
   rival score R and proposed score S require R to exist, R < 1 and
   `1 − S ≤ 0.5 (1 − R)`. Neither a similarity nor this ratio is a
   probability of overlap.
4. **Build one menu per still-unresolved link.** Require exactly one
   unblocked, distinctive visit pair with at least one successful initial
   fit. For each such seed, try a previously unchecked pairing from those
   visits, with both cameras moved ≥12 cm from the seed and the target
   captured before the query. In cold mode the target must not already be
   in that requester's cache. Without a legal pair, defer. Do not inspect
   unrequested target pixels, fit outcomes or place labels in ranking.
5. **Choose at most one request.** `passive` maximizes DINO cosine S between
   views. `active` projects local depth (16-pixel stride, 0.2–8 m) into the
   target using its calibration, estimated poses and seed transform. Score
   the fraction of occupied 8×6 tiles times
   `(1 + min(moveA, moveB, 1 m) / 1 m) × (1 + max(0, S − R) / 0.05)`,
   where R here is the strongest DINO cosine of either image to a frame
   from another retained visit of the two rovers (1 if none). This estimates
   coverage and discriminability, not true visibility or information gain.
6. **Admit or abstain.** Restore checks to chronological query order and
   recompute encounter conflicts including the new check. The plain arms
   require a surviving certificate formed by that exact seed and request.
   `_any` allows any independent checked anchor in the same visit pair.
   `_bundle` also tries other eligible local frames against the same target
   (up to four checks total); extra contradictions can block the visit.
   `_rgbd` instead adds a bidirectional test on the original seed-predicted
   pose, without refitting. Each direction samples 25 points in each of 48
   tiles, discounts missing depth and occlusion, and needs ≥300 supporting
   rays, ≥85% of tested rays, ≥12 supported tiles, ≥4 spread-out textured
   tiles and no conflicting tile. Depth tolerance is 6 cm + 1.2% of range,
   maximum per-channel colour difference 32. See the witness for exact
   interior, texture and spatial tests.

## Results · sparse layouts

### Full schedule, DINO ranking

Correct / wrong picks; bridge column counts correct picks only. All other
decisions are deferrals. The first four rows use **no additional pair checks**.

| Rule | 1× development | Bridges | 1× audit | Bridges |
|---|---:|---:|---:|---:|
| E7 loop | 116 / 0 | 0 | 214 / 0 | 0 |
| Direct | 1,881 / 839 | 812 | 1,746 / 840 | 746 |
| DINO distinctiveness | 1,950 / 0 | 840 | 1,924 / 0 | 820 |
| DINO + colour reuse | 2,346 / 0 | 1,020 | 2,208 / 0 | 960 |
| Either request, designated seed | 2,346 / 0 | 1,020 | 2,208 / 0 | 960 |
| Either request, any anchor | 2,346 / 0 | 1,020 | 2,244 / 0 | 974 |

Colour reuse gained 396 (development) and 284 (audit) correct picks over DINO
alone, losing none. It recovered **85% / 80%** of real contacts and the
same percentages of bridges. Active and passive `_any` made the same decisions:
66 / 148 extra checks, **zero** new downloads, 0 / 36 extra correct picks
over reuse. All 36 came from seed 13. The original DINO schedule already
covers all four target views of every real shared visit. An untried image
*pairing* is not necessarily a new target image.

### Cold schedule: is the active choice worth it?

No initial DINO or range policy recovered any sparse nominal links in this
restricted regime. Below, matched arms each request one new remote image
per attempt. All entries count correct picks; all had **zero wrong picks**.
Paired gains and losses compare `active_any` to `passive_any` per pair.

| Initial ranking / draws | Attempts per policy | Passive / active, designated | Passive / active, any anchor | Any-anchor bridges P / A | Gained / lost | Payload MB P / A |
|---|---:|---:|---:|---:|---:|---:|
| DINO development | 2,100 | 736 / 710 | 772 / 792 | 334 / 346 | 20 / 0 | 1,122.6 / 1,110.4 |
| DINO audit | 2,049 | 788 / 752 | 870 / 880 | 370 / 376 | 10 / 0 | 1,093.7 / 1,080.5 |
| Range development | 1,794 | 366 / 396 | 366 / 396 | 174 / 192 | 40 / 10 | 931.8 / 908.8 |
| Range audit | 1,780 | 392 / 429 | 392 / 429 | 182 / 204 | 57 / 20 | 925.0 / 905.4 |

The DINO any-anchor improvement is only 10 additional decisions on each of
seeds 2, 9 and 13, repeated across cuts. Designated-seed active selection
instead gained 20 but lost 46 on development, gained 10 but lost 46 on audit.
The extra pixel witness retained just 40 / 50 (passive / active) on DINO
development and 210 / 220 on audit. Bundling quadrupled checks in cold
mode (8,400 / 8,196 for DINO), yet produced 684 / 684 and 746 / 746
respectively. These are exploratory variants, not independent replications.

Payload is **incremental native RGB-D evidence only**, decimal MB summed
over 740 sparse variants per cohort. Count a previously unseen target once
per requester; count failed checks too. Sizes use the actual serialized
`collab_retrieval_exchange._encode_evidence` lengths on the original frames.
No directory, query, context, initial download, reply or transport overhead;
no measured radio, latency, throughput or compute costs. Equal attempts do
not mean equal bytes. The two regimes do **not** have equal initial budgets.

### Stress and negative controls

- Full schedule, **range** ranking: `loop` gave 214 / 144 and 218 / 276
  (correct / wrong); `reuse` gave 2,312 / 144 and 2,098 / 276. Of the errors
  64 and 120 respectively are on absent pairs. Both `_any` arms tied at
  2,312 / 144 and 2,134 / 276. These mistakes were already locked in the
  E7 loop stage. No additional errors does not mean safe end-to-end.
- Full schedule, DINO: without added drift `reuse` recovered 276/276
  true contacts, 120/120 bridges; at double drift 1,438/2,760 and 620/1,200.
  `active_any` at double drift gave 1,530 and 660 respectively. No errors
  observed in these conditions. On all-contact nominal controls `active_any`
  gave 51 / 60 and 49 / 60 correct picks; all other pairs deferred.
- On both empty layouts at 1×, `active_any` abstained on all 120 decisions
  in each cohort for both initial rankings and schedules. In cold DINO it
  still bought 50 and 48 additional images. The sparse absent links remain
  a separate negative control.
- The second round cannot fix errors already committed. A small archive,
  reused scene templates, view order, four prescribed offsets and material
  cues can all influence the margin. Test on independent trajectories with
  more alternatives, repeated textures, lighting and object changes.
  Compare under matched total bytes and time and allow reconsidering bad
  initial links before considering a live rollout.

## Receipts and reproduction

Use the repository root, the E5 Python environment and preserved inputs.
`WORK/wide` is the larger-grid E5 survey including captures, features,
truth and frozen geometry cache. Follow [E6](../object-guided-sparse-20261215/README.md#reproduce)
to regenerate `WORK/banks` and [E7](../object-guided-uncertainty-20261215/README.md#receipts-and-reproduction)
for `WORK/plans.json` and `WORK/audit-banks` (both offsets). Use a new
output path. Raw images, model weights and temporary banks are not part of
this report. Prior source manifests include working-tree dependencies.

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-active-20261215
shasum -a 256 -c simulation/gazebo/baselines/object-guided-sparse-20261215/sources.sha256
shasum -a 256 -c simulation/gazebo/baselines/object-guided-uncertainty-20261215/sources.sha256
shasum -a 256 -c "$B/sources.sha256"
PYTHONPATH="$P" python -m unittest test_terminal_active test_terminal_active_replay test_terminal_active_witness
python "$P/terminal_active_replay.py" WORK/wide WORK/plans.json WORK/banks WORK/audit-banks WORK/replay-e8.json --stage all
cmp "$B/replay.json" WORK/replay-e8.json
python "$P/summarize_terminal_active.py" "$B/replay.json" --check docs/object-guided-alignment/app.js
```

`--stage dev` runs only the first ten nominal draws; the summary expects
all 31. In each draw, scores follow `cuts` by index. Each ranking / initial
schedule has 12 rules. The two leading fields are **bitmasks**, not counts:
bits 0–5 are AB, AC, AD, BC, BD, CD. Then come attempts, new fetches,
incremental bytes, no fit, no certificate, failed pixel witness, extra
pair checks. The `_any` and `_bundle` variants pool failed requests under
no certificate. The [summarizer](../../probes/summarize_terminal_active.py)
checks original E7 masks, matched budgets and outcome accounting. Run it
without `--check` for the aggregate declaration used in the handout.
