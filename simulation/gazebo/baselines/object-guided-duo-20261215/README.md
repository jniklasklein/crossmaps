# E12 · Two agents, one place and a limited target cache

15 December 2026 · H7 / H9 / H11 · End-of-survey development replay only; no live coordinator changes. Read [E10](../object-guided-transfer-20261215/README.md) for sensors and [E11](../object-guided-fallback-20261215/README.md) for the frozen reference and historical guards. These replays use known development locations, not new independent trials.

## What changed

We re-rank the E10 observations after removing the third agent. Keep the two earlier DINO candidates per query and peer, the original RGB-D verifier, and the 10 cm **and** 5° reference test per constituent fit. Aria's 456 camera checks reproduce the previous pass/fail results. Verify hypotheses using only those two agents; no initialized cross-map pose. A link counts once per case. One wrong camera fit makes it wrong; otherwise one unknown makes it unscored. Partial historical twin truth uses the E11 conservative grader. Labels never select packets or matches.

The previous rival-place policy cannot act when both archives contain only one 4 m visit each, and a triangle is impossible with two agents. This new **single-place fallback** is not a replacement for rival verification in multi-visit routes. Do not combine the counts as if evaluating one live graph.

1. With four distinct exposures, require two measured fits even if their query directions differ. Each agent must change viewpoint by ≥12 cm or ≥6°, plus brightness-normalized thumbnail change ≥0.12. Convert the transforms to a common direction and compare at both origins and all four camera centres (≤18 cm, ≤7°).
2. Keep the E11 historical motion recheck, individual and encounter-level scene/depth vetoes and direct material check. Require at least one matched landmark edge (different parts, no repeated known owner, DINO ≥0.8, centre error ≤20 cm, spread ≥50 cm on each side and distance disagreement ≤18 cm).
3. For each endpoint sample stable depth interiors from 0.2–8 m. Require ≥40 samples consistent with the paired camera's depth to 6 cm + 1.2% of range. Project these samples into the other local exposure. Count in-frustum samples regardless of missing depth or occlusion there. Average the four fractions. Require ≤50% potentially repeated surfaces and at least one local shift ≥12 cm. Prefer the lowest repeat fraction; schedule order breaks ties. This is a geometric proxy, not a proof of independent objects.

## [Cache experiment](aria.json) · [all controls](summary.json)

One target costs the actual length of a zlib-1 evidence packet (RGB, depth, K, local pose and metadata), counted once per isolated pair and receiving direction. A packet enables all scheduled checks of that target. The cache bounds only targets for pair fitting. Both agents still own all their historical observations. We simulate scheduling, not radio traffic: FP16 descriptors, colour histograms, local poses, length advertisements, historical vetoes, surface evidence and protocol overhead are not priced as exchange. No runtime or end-to-end communications claim.

The planner sees the existing ranked list, local poses, FP16 global similarity and the E8 144-byte hue/saturation summary, never fit results. For budgets 1–4 per direction, **early** uses earliest distinct targets (early1 = E8 first). **pick** greedily prefers best appearance × (1 + minimum angular novelty, capped at 90° and scaled to one). **joint** ranks disjoint fit proposals by weaker appearance × (1 + capped sum of viewing angle changes / π + capped sum of local translations / 4 m), enforcing direction quotas. **pooled** can reallocate the same total slots across directions. **balanced** and **bounded** re-plan pick and pooled respectively under both the packet count and actual early byte ceiling of each case independently. They can leave slots unused.

| Aria policy | Targets | Bytes | Fits / checks | Correct / 6 |
|---|---:|---:|---:|---:|
| balanced1 | 11 | 6829581 | 20 / 35 | 0 |
| bounded1 | 12 | 7615921 | 20 / 56 | 1 |
| early1 | 12 | 7671360 | 24 / 71 | 0 |
| first | 12 | 7671360 | 24 / 71 | 0 |
| joint1 | 12 | 9557392 | 23 / 64 | 1 |
| pick1 | 12 | 8312665 | 27 / 63 | 0 |
| pooled1 | 12 | 9604037 | 21 / 62 | 1 |
| bounded2 | 19 | 14346432 | 43 / 104 | 1 |
| balanced2 | 20 | 14420572 | 38 / 83 | 1 |
| early2 | 24 | 15269622 | 39 / 104 | 1 |
| joint2 | 24 | 18652688 | 44 / 106 | 2 |
| pick2 | 24 | 18081378 | 41 / 91 | 1 |
| pooled2 | 24 | 18811544 | 51 / 119 | 3 |
| bounded3 | 29 | 21748715 | 62 / 134 | 3 |
| balanced3 | 30 | 22130953 | 56 / 122 | 3 |
| early3 | 36 | 22964970 | 61 / 152 | 2 |
| joint3 | 36 | 27951198 | 73 / 155 | 3 |
| pick3 | 36 | 27328695 | 62 / 143 | 4 |
| pooled3 | 36 | 27592874 | 73 / 160 | 3 |
| balanced4 | 39 | 29236425 | 63 / 146 | 4 |
| bounded4 | 39 | 29463334 | 80 / 171 | 4 |
| early4 | 48 | 30715028 | 83 / 202 | 2 |
| joint4 | 48 | 36600470 | 97 / 198 | 4 |
| pick4 | 48 | 36143961 | 79 / 184 | 5 |
| pooled4 | 48 | 36081023 | 90 / 197 | 4 |
| full | 144 | 96107575 | 251 / 456 | 5 |

Under the earliest-four cap, balanced improves 2→4 and uses fewer bytes. Under the count alone pick4 improves 2→5 at higher bytes. Full costs 96.11 MB; pick4 costs 36.14 MB. The three-agent E11 full result was 6/6. Room 0 A–B still has only four fits, all involving A0; no cache within this list can supply a second independent A exposure. The five full selections are supported by ten camera fits within 1.7 cm and 0.72° each. This is not global trajectory error.

## Failure controls

Full archive, correct / wrong (remaining eligible cases abstained). E12 requires all steps through duo. Alternate rows are diagnostics, not extra paths to acceptance.

| Policy | Aria 6 | [Twins](twins.json) 12 | [Terminal](terminal.json) 337 | [Annex](survey.json) 17 + [transfer](held.json) 7 |
|---|---:|---:|---:|---:|
| agreement · two distinct camera pairs, measurable depth support | 5 / 0 | 1 / 2 | 6 / 53 | 2 / 12 |
| guards · add scene, depth, encounter and materials | 5 / 0 | 0 / 1 | 6 / 1 | 2 / 0 |
| layout · add matched landmark edge | 5 / 0 | 0 / 1 | 6 / 1 | 2 / 0 |
| turn · layout + repeat ≤50%, no translation minimum | 5 / 0 | 0 / 1 | 2 / 0 | 0 / 0 |
| parallax · layout + translation, no repeat cap | 5 / 0 | 0 / 0 | 6 / 1 | 2 / 0 |
| duo · both requirements | 5 / 0 | 0 / 0 | 2 / 0 | 0 / 0 |

- Four completed twin-room drives contributed overlapping hold, turn and gallery slices. Four full-route replays with more than two visits were ineligible. A text-only turn (9083) still passes the surface test with 43.6% repeat, but shifts were only 1.6 and 6.1 cm. The final rule still missed all four real gallery encounters despite 104 fits. No final wrong or unscored selections under any tested budget in any group.
- Development, not validation on unseen data: the translation requirement followed the failed turn. Requiring both cameras to translate loses another Aria link. At 45% repeat Aria falls to four and terminal to zero. At 55% Aria holds five, Annex gains two, terminal gains three correct but also the false 66 m ticket-island pair (52.8% repeat). At 50% the landmark edge adds no measured gain beyond guards and viewpoint separation. No claim that positive scene evidence alone caused the improvement.
- Audit: E12 uses target, source, T_target_source for the material veto. E11’s fallback used reversed images. A separate in-memory correction of the fallback (swap those first two arguments) preserved E11 Aria selections, its exposure/order sensitivity, ROMAN decisions and native twin selections. Two raw-only twin grades became unknown on remeasurement because the historical grader requires bit-identical transforms. This was not a rerun of the synthetic trios. E11 remains frozen.

## Transfer and published context

[Aria tracking](tracking.json): pre-fusion visual RGB-D motion on all 500 frames per agent; check retained poses at stride 25, rigid SE(3) alignment per trajectory, average three translation RMSEs. Room 0 / 1 in centimetres: 3.94 / 2.08. [MAGiC-SLAM Table 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Yugay_MAGiC-SLAM_Multi-Agent_Gaussian_Globally_Consistent__SLAM_CVPR_2025_paper.pdf#page=7) reports Swarm-SLAM 6.45 / 4.78, MAGiC without loop closure 2.13 / 1.24 and full 1.15 / 0.65. [MAGS-SLAM Table 2](https://arxiv.org/html/2605.10760v1) reports MNE-SLAM 1.81 / 0.95 and RGB-only MAGS-SLAM 0.86 / 0.54. Not common-protocol reruns or link-quality comparators.

[Kimera-Multi](roman.json): baseline reproduced (0/97). Densify 40→118 views per traversal; retain every original and reproduce DINO descriptors. Adjacent fits 3/78→31/234; 0/264 survey, 0/124 cold, 0/460 unthinned and 0/460 alternative metric ORB checks. No fit to run through a link policy; no new masks required. After blind selection, 31 of 13,224 reference-covered pairs out of 13,924 have ≥25% visible depth overlap both ways. Full survey retrieved one. Testing those 31 directly without seeding verification: 25 depth-match failures, 5 geometric failures, 1 localized; alternative reference 0/64. Not an exhaustive dense fit replay. Median heading gap under 4 m: 173.6°. The [ROMAN demo](https://github.com/mit-acl/roman#demo) reports 1.2 m trajectory RMSE over 200 m combined. We do not have a connected trajectory here.

**Decision:** remain offline. Test short object submaps against single frames on new locations and opposite traversals under a frozen payload limit. Report positive recovery with false links and missing labels; abstaining everywhere is not success.

## Reproduction

From repository root, for the committed scores only:

```sh
B=simulation/gazebo/baselines/object-guided-duo-20261215
shasum -a 256 -c "$B/sources.sha256"
python simulation/gazebo/probes/summarize_duo.py "$B"
```

For fresh replay, follow E10/E11 preparation and Python environments. Set E10_DATA to the prepared E10 root, TERMINAL_WIDE, ANNEX_DATA and TWINS as in E11, ANNEX_EXTRA to the E11 missing-pair cache and OUT to a fresh empty directory. No raw captures or model weights included.

```sh
P=simulation/gazebo/probes
python "$P/duo_replay.py" aria "$E10_DATA" "$OUT/aria.json"
python "$P/duo_replay.py" terminal "$TERMINAL_WIDE" "$OUT/terminal.json"
python "$P/duo_replay.py" annex "$ANNEX_DATA/survey-2" "$OUT/survey.json" --cache "$ANNEX_EXTRA"
python "$P/duo_replay.py" annex "$ANNEX_DATA/held-01" "$OUT/held.json"
python "$P/duo_replay.py" twins "$TWINS" "$OUT/twins.json"
python "$P/summarize_duo.py" "$OUT" --save
python "$P/duo_tracking.py" data/AriaMultiagent "$E10_DATA" "$OUT/tracking.json"
python "$P/s3e_replay.py" "$E10_DATA/roman" "$OUT/baseline.json" --workers 3
python "$P/roman_adapter.py" data/ROMAN "$OUT/dense" --count 118
python "$P/duo_roman_global.py" "$OUT/dense" "$OUT/global.npz" "$E10_DATA/roman"
python "$P/duo_roman.py" "$OUT/dense" "$OUT/screen.json" --workers 3
python "$P/duo_roman_probe.py" "$OUT/dense" "$OUT/global.npz" "$OUT/probe.json" --workers 4
python "$P/duo_roman_score.py" "$OUT/dense" "$OUT/baseline.json" "$OUT/probe.json" "$OUT/screen.json" "$OUT/roman.json" --workers 3
```
