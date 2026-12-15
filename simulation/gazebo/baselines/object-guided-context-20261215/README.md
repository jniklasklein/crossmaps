# Does the rest of the room agree? · E2 / H2 · 15 Dec 2026

**Offline experiment, not a deployed gate.** Test a proposed camera transform against observed parts, then against free space in earlier views. Do not assign shared object IDs to prove the alignment those IDs need. No change to retrieval, RGB-D estimation, corroboration tolerances, stored maps or the live coordinator. [Living plan](../../../../docs/object-guided-alignment/dist/index.html) · [Earlier Annex protocol](../object-guided-annex-20261215/README.md) · [Earlier maze protocol](../object-guided-witness-20261215/README.md).

## What survived the checks?

Count a fit as correct at **≤ 10 cm and ≤ 5°**, comparing the estimated transform with ground truth at the two original captures. A wrong fit can be a large alias or just outside tolerance. Count confirmation separately. A veto only withholds an already passing measurement; **it never creates one**. The scorer sees the truth, not the guard. Combined = withhold on either scene or depth contradiction, not on missing evidence.

### Two controlled Annex surveys

| Survey | Pairs audited | Correct / wrong fits originally | Wrong fits left: scene / depth / combined | Wrong first confirmations: raw → scene / depth / combined | Correct first confirmations kept |
|---|---:|---:|---:|---:|---:|
| Original | 199 | 86 / 40 | 0 / 40 / 0 | 28 → 0 / 28 / 0 | 32/32 |
| New shelf contents, toolbox moved | 240 | 36 / 38 | 0 / 36 / 0 | 20 → 0 / 20 / 0 | 16/16 |

- The direct pair graph alone retained **all 122 correct fits** and all correct first confirmations at the same check indices. Adding history changed zero of 439 decisions and cost 501 more view comparisons. Depth alone changed no first confirmations. Counting three conflicting parts without owner and spacing checks also worked on the original, but removed **all 36** correct fits on transfer. This tests that combined safeguard, not whether a triangle beats every simpler rule.
- Original = 84 retained poses from the preceding study, 96 true-room combinations plus the union of nominated controls. Transfer = 38 new Gazebo captures, seed 1736843, jittered viewpoints, new inventory, four similar and two varied distractors, one similar foreground copied. The toolbox moved ~55 cm between visits; the depth audit checked both locations. Direct graph frozen before transfer, history and depth comparisons later. The same 17-room world family, not a different building. Calibrated 960 × 540 stops with eSAM, DINO and MobileCLIP2 features, ideal within-block motion, not navigation.
- The second audit scores the entire 8 × 30 grid; only 17 distinct wrong fits were in its scheduled subset. Promotions use the original top-two schedules, **not** the entire audit grid. B is a prior archive; A arrives in order. Separate local origins per room and rover, no common world frame. One cold first activation per coordinate-block pair, library and retrieval method. The four search methods share inputs. Original: 8 positive and 3 disjoint libraries × 4 methods, 9 + 19 wrong activations. Transfer: 4 positive and 3 disjoint × 4, 5 + 15 wrong. A positive library can activate a true and an unrelated block. Never sum these counts with maze combinations.

### Five recorded maze drives

All chronological cross-rover pairs from the frozen cutoffs. The negative-control endpoint enumerates unordered pairs of different passing checks by the same requester, with native automatic confirmation from a cold start. Keep a possible promotion only if both checks survive at their own receipt times. This does **not** estimate the online failure probability or require the live scheduler to have tried those checks.

| Run suffix | Camera pairs | Correct fits kept / original | Wrong fits left: raw / scene / depth / combined | Two-fit cases | Correct promotions kept / original | Wrong promotions left: raw / scene / depth / combined |
|---|---:|---:|---:|---:|---:|---:|
| 55392 | 2,352 | 103/103 | 12 / 1 / 0 / 0 | 3,321 | 1,192/1,192 | 13 / 0 / 0 / 0 |
| 53854 | 3,024 | 86/86 | 20 / 4 / 6 / 0 | 2,877 | 808/808 | 8 / 0 / 2 / 0 |
| 25713 | 2,809 | 81/81 | 9 / 5 / 0 / 0 | 2,044 | 1,027/1,027 | 3 / 3 / 0 / 0 |
| 21109 · further test | 3,080 | 81/81 | 6 / 1 / 1 / 0 | 1,891 | 718/718 | 0 / 0 / 0 / 0 |
| 46640 · further test | 4,095 | 144/144 | 19 / 4 / 0 / 0 | 6,563 | 2,193/2,193 | 24 / 0 / 0 / 0 |

All three main checks retained 495/495 correct fits, 170/170 verifiable queries and 5,938/5,938 correct opportunities. No mixed pair promoted. Combined blocked 66/66 wrong fits and 48/48 wrong combinations. **Not 48 independent mistakes.** On 25713 three wrong combinations reused just three wall matches ~9.7 m off. This drive informed both the sparse and the depth treatments. The last two cutoffs were scored after freezing the rules; they reuse the same maze and only 46640 supplied further wrong promotions. No confidence interval over buildings or claim of zero risk.

## Decision boundaries and trade-offs

1. **Scene, direct.** Both observations retain independent local ownership, or a separate node per anonymous part. Skip recognition-only and mask/floor/wall-prefixed owners. Quality 0.5–1, ≥12 finite points at (0.12,12] m, 10th–90th percentile diagonal 0.07–1.25 m. Reproject both directions under the RGB-D pose. Check the centre and four rays ±2 pixels. All source depths must agree within 5 cm. Target tolerance 0.06 + 0.012 × predicted z metres: all rays deeper beyond tolerance means free space, all within tolerance allows appearance. Missing depth, silhouettes and occlusion are unknown. With ≥48 visible samples per direction with maximum channel >32 in both views, remove median log-colour shift and flag log-chroma norm >0.35 or log-intensity difference >0.55. A patch needs ≥10 testable samples and ≥30% coverage; flag at ≥55% disagreement. Withhold on a triangle of conflicts with distinct (side, owner) keys, all centre distances ≥35 cm and one ≥90 cm. This is a geometric graph of parts, not proof of distinct physical objects or a semantic room classifier.
2. **Scene, history.** Direct veto stands. Within the same session and 4 m of each seed, use local camera poses through receipt of the later endpoint only. Propagate the candidate to neighboring views. Require predicted camera separation ≤2 m, optical-axis cosine ≥0.5 and ≥2 total eligible patches. Rank by (4 + min(24, patches)) × cosine / (0.8 + distance). Greedily test up to five extra pairs without reusing a frame among extras. Require the full triangle and **more than half** the testable patches in a single extra pair to conflict.
3. **Depth, independent control.** Sample every 24 pixels in ≤16 views per side within 6 m, separated by ≥40 cm or ≥20° from each selected view. Project in both directions. Use minimum valid depth over a ±3° window, with missing rays preventing a conflict. Require >35 cm of clearance and contributions from ≥2 source views in each of ≥18 of 16 × 9 tiles in a single target view. Combined means either veto; no positive support requirement.
4. **Alternatives not selected.** On the first three drives, direct scene alone stopped 5/41 false fits. Transferring any triangle through uncertain motion stopped 31 but lost 20 correct fits. Conservative patch-only free space (±3°, 25 cm) stopped 15 and lost none. Majority stopped 31 without losing any. Requiring a positive edge everywhere left only 696/2,000 correct opportunities on the two Nov 30 development drives. A conditional wait when fewer than three direct patches were testable and no edge was supported looked good on development but lost a correct query and 46 combinations on 46640. Edge = distinct endpoint matches with centre errors ≤20 cm, DINO cosine ≥0.80, separations ≥50 cm, length difference ≤18 cm. These are not the combined rule.
5. **Cost.** Original / transfer direct median 4.7 / 5.5 ms per geometric pass. Five-drive validation: scene median 13.6–15.9 ms, depth 8.8–11.0 ms across drives, separately timed. Includes scene edge diagnostic; excludes initial depth preparation, perception, matching, data transfer and frontend. Concurrent load varied. Both archives are locally available here. Do not equate this with measured live latency or a distributed protocol.

The next test should freeze both rules on a separate layout, include lighting and large movable objects, compare simpler colour and depth variants, measure the online time to a correct alignment and charge for neighboring views over the link. A perfect replica without visible disagreement remains ambiguous. This does not repair an existing bad constraint.

## Reproduction

Branch `research/object-guided-alignment`, base `1afc068` plus experimental working tree, not a clean-checkout release. [Source digests](sources.sha256). Raw data, model caches and frozen camera grids stay local. Use the existing simulation environment. The two Annex outputs called `context-history.json` and `context-depth.json` per survey are stored here with annex- and transfer- prefixes. D is the original survey directory including score, negative and material reports. H is a new path. Use fresh output paths; survey pixels and timings can vary.

```bash
P=simulation/gazebo/probes
python "$P/annex_context.py" "$D" "$D/context1.json"
python simulation/gazebo/annex_transfer.py "$H"  # viewer stays open after 38/38
python simulation/gazebo/annex_transfer.py "$H" --check
python "$P/annex_features.py" "$H/captures" "$H/features"
python "$P/annex_context_transfer.py" "$H" "$H/context_transfer.json"
for report in "$D/context1.json" "$H/context_transfer.json"; do
  python "$P/annex_context_history.py" "$report"
  python "$P/annex_context_depth.py" "$report"
done
```

For each run ID N (the full prefix of each *-context.json), use the original unedited cutoff, evidence and simulator truth. The per-drive validation files are authoritative for the five-way comparison, including the native promotion indices into each check list. Pair indices refer to zero-based receipt order. W is a fresh working directory.

```bash
python "$P/alignment_pairs.py" "simulation/gazebo/.runtime/$N" \
  "crossmaps_dino_experimental/.runtime/collaboration/benchmark-$N/evidence" "$W/$N.jsonl"
python "$P/maze_context_validation.py" "$W/$N.jsonl" "$W/$N-context.json"
```

Earlier ablations use the first three grids in W plus the [previous pilot](../object-guided-witness-20261215/). The frozen baseline and promotion hashes are deliberately checked. If inputs or verifier have changed, start a new study, not a relabeling of this one.

```bash
python "$P/maze_context.py" "$W" "$W/maze-context.json"
python "$P/maze_context.py" "$W" "$W/maze-context-third.json" --third
python "$P/maze_context_history.py" "$W" "$W/maze-context-promotions.json" --freeze-ledger
for rule in exact clearance majority; do
  python "$P/maze_context_history.py" "$W" "$W/mh-$rule.json" --rule "$rule" --ledger "$W/maze-context-promotions.json"
done
python "$P/maze_third_episodes.py" "$W" "$W/mh-majority.json" "$W/maze-third-episodes.json"
python "$P/maze_context_admission.py" "$W" "$W" "$W/admission.json"
python "$P/maze_context_depth.py" "$W" "$W/mh-majority.json" "$W/maze-context-depth.json"
```
