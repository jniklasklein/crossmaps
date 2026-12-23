# E37 · Can an angular graph keep Aria A–B for less traffic?

Development replay · 18 December 2026 · H51. No change to the live coordinator.

## Results · all five scenes

| Method | Slot 1 hits | Hits / 3,564 | Links / 24 | A–B (s) | Team ATE (cm) | Downloads | Directory MB | Total MB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Whole image | 971 | 1046 | 22 | — | 4.902 | 1449 | 3.08 | 659.08 |
| Full objects | 852 | 954 | 21 | — | 5.112 | 1423 | 73.98 | 716.35 |
| Full graph | 938 | 1050 | 23 | 9.33 | 4.893 | 1612 | 73.98 | 797.18 |
| Angular signs | 793 | 924 | 22 | 12.00 | 5.260 | 1365 | 2.60 | 614.13 |
| + rarity | 856 | 961 | 22 | 9.33 | 5.066 | 1456 | 2.60 | 655.77 |
| + layout | 933 | 1031 | 23 | 9.33 | 4.897 | 1651 | 2.60 | 742.53 |
| Fixed set vector | 746 | 866 | 21 | 12.00 | 5.241 | 1323 | 1.95 | 583.17 |
| Layout + detail + reuse | 944 | 1047 | 23 | 9.33 | 4.771 | 1290 | 2.60 | 639.56 |
| Compact graph + reuse | 933 | 1039 | 23 | 9.33 | 4.819 | 1270 | 2.60 | 573.03 |
| Whole image + reuse | 971 | 1047 | 23 | 14.67 | 4.776 | 1112 | 3.08 | 506.93 |

Directory excludes on-demand detail; total includes it. Slot 1 counts correct fits, not first confirmations. A–B is the first correct direct proof on the Aria Room 0 replay clock.

### How often is a known valid target near the top?

For 1146 of the 3564 queries, at least one of the ten methods found a correct fit (5753 distinct directed fits). Count a query once if its raw ranking contains any of those observed positives before cache substitution. Only two targets per method were actually tried. This diagnostic is biased toward the included methods and is **not** exhaustive recall, or a verification run with ten slots.

| Ranker | @1 | @2 | @5 | @10 |
|:--|--:|--:|--:|--:|
| Full graph | 938 | 1050 | 1114 | 1133 |
| Angular signs | 793 | 924 | 1021 | 1089 |
| Whole image | 971 | 1046 | 1095 | 1122 |
| Full objects | 852 | 954 | 1055 | 1113 |
| + rarity | 856 | 961 | 1044 | 1108 |
| Detail rerank | 944 | 1035 | 1111 | 1138 |
| Fixed set vector | 746 | 866 | 934 | 1004 |
| + layout | 933 | 1031 | 1113 | 1138 |

### Traffic if the same requests encounter cache eviction

| Method | Unlimited MB | 64 views | 32 views | 16 views | Peak unlimited geometry per robot (MB) |
|:--|--:|--:|--:|--:|--:|
| Full graph | 797.18 | 896.35 | 1008.30 | 1254.28 | 87.02 |
| Whole image | 659.08 | 728.33 | 850.37 | 1058.95 | 79.17 |
| Whole image + reuse | 506.93 | 538.96 | 652.41 | 846.63 | 58.73 |
| Compact graph + reuse | 573.03 | 632.76 | 728.14 | 948.55 | 68.54 |
| + layout | 742.53 | 839.95 | 984.70 | 1226.50 | 87.95 |

### Interpretation

- **Yes versus original images, no versus image reuse.** The compact graph with
  reuse saved 86.05 MB (13.1%) versus image top two; it gained 69 queries but
  lost 76. Versus image reuse it spent 66.10 MB more, gained 64 and lost 72.
  All three reuse settings covered the same 23 pairs; Apart-2 A–C remained
  without direct proof. All ten settings had zero wrong indoor proofs or
  optimizer factors. Angular arms ran 7,077 checks; the others ran 7,080.
- With spatial weights, rarity-only hits went from 961 to 1,031. The spatial
  directory was 2.60 MB instead of the full graph's 73.98 MB or the image
  directory's 3.08 MB. Geometry still dominated. Preferring reuse cut spatial
  downloads by 381 and added a net eight hits. Paying for detail added another
  eight net hits but required 55.76 MB in descriptor responses alone.
- Aria: image / compact reuse / image reuse got 180 / 178 / 177 hits and
  5 / 6 / 6 direct links. Replica: 866 / 861 / 870 hits and 17 links each.
  Observations within scenes are dependent. Treat differences as descriptive.
- Moving twins remain unsafe: image, compact reuse and image reuse each have
  four disproven and four unknown directional first proofs. No first proofs
  in their stationary controls. There is no scene veto in this comparison.
- Timed ranking sections per query: 0.18 ms image, 15.87 ms full graph,
  3.73 ms for all three sign variants together, 0.10 ms set, 16.47 ms extra
  for refinement. Single runs with background work, no preprocessing or
  verifier in these timers. Exact dense scans; not an ANN or throughput claim.

Keep image reuse as the traffic control. Test whether a graph should trigger
an extra request only when image search keeps repeating the same unproductive
view. Use unseen routes with an identical finite credit and eviction rule.

## Protocol

Same [E28 indoor recordings and releases](../object-guided-indoor-20261217/README.md):
AriaMultiagent Room 0/1 (three streams each) and ReplicaMultiAgent Plus
Office-2, Apart-0, Apart-2 (four each). Keep all 24,633 frames of local motion,
1,238 released views and all 3,564 view–peer queries. Clock ties are one batch.
No reference, future views or precalculated overlap during selection. This is
a retrospective test on known scenes, not an unseen benchmark or a new training run.

Each subscriber gets a private logical directory and geometry cache. At most
two distinct targets per query. No eviction, packet loss, delay or byte cap.
Bill application bytes per recipient: announcements including headers,
requests, optional detail messages and compressed grayscale/depth/calibration/
local pose on first purchase, including failed checks. Decimal MB. This is
neither network capture nor peak RAM. All arms use E28 A–C verification
(no additional scene veto), independent corroboration and trajectory solver.
Read the original sealed directed pair computation only after selection; run
the same native verifier on new pairs. Solve centrally, outside the retrieval bill.
This is not E30's fixed-credit test.

- **image, objects, graph**: authenticated E28 A/B/C. Whole-frame DINO;
  full object packets without/with edge compatibility.
- **hash**: map each normalized quantized DINO part to the signs of 192 fixed
  Gaussian projections (seed 370001). Header 2 B, row 32 B: 24 B signature,
  3 signed int16 millimetre coordinates, uint8 quality, uint8 owner within this
  frame. At most 24 parts. Estimate cosine by cos(π × Hamming / 192).
  Weight by max(0, (cosine − .55)/.45) and geometric mean quality.
  Greedily take up to six positive matches, each owner at most once per side.
- **rare**: divide each vote by 1 + the fraction of nonempty released peer
  views with a match ≥ .775 to that query part. No corpus-wide frequencies.
- **spatial**: also apply E28 edge weights on the selected correspondences:
  spacing and signed range differences. Unlike E28 C there is no cross-view
  prototype pool. These three arms share the same packet for a clean ablation.
- **set**: simplified MUVERA-inspired asymmetric encoding, not the official
  implementation. Four repetitions × eight sign cells × 16 projected values;
  sum queries, mean documents; nearest occupied cell by bit distance when
  empty. One scale and 512 int8 values per view. No explicit edges.
- **reuse / image_cache**: preserve the first spatial / image target. Use
  the highest ranked *different* previously downloaded candidate for slot two
  if one exists, else use the normal runner-up. Each policy builds its own cache.
- **refine**: spatial shortlist of up to 16, pay for complete object descriptors
  once per subscriber and target, rerank within this subset with the full graph
  scorer, then reuse as above. Detail and geometry are billed separately.

A **hit** means at least one requested native fit within 10 cm and 5° of
reference. A **link** means a distinct unordered pair with a correct direct
two-measurement proof, not a path through a third agent. Team ATE is the
unweighted mean of five all-frame team translation RMSEs after one rigid fit per
scene. Separate E27 held and moving twin clips only allow disproof; unknown
is never counted correct. First decisions on those clips are directional.

## Why Room 0 A–B survived

The compact layout ranked both supporting targets first: B260 → A20
(0.48 cm / 0.52°) and B280 → A100 (0.85 cm / 0.54°). In image search
those targets were fifth and tenth respectively. The full graph proof used
different A frames (40 and 60). The **connection**, not the exact proof,
is what survives. Image reuse instead brings B360 → A260 into slot two
and B440 → A0 into slot one. Its 14.67 s proof shows that this link is
not exclusive to graph search. These times are capture clocks, not CPU latency.

In the [post-hoc sensitivity check](seeds.json), 10/10 fixed angular seeds
370001–370010 recovered all three Room 0 links, with no wrong proofs.
Six confirmed A–B at 9.333 s, three at 12 s and one at 13.333 s.
Room 0 traffic ranged from 26.23 to 31.62 MB; hits ranged from 58 to 61
out of 150 queries. The primary replay stays at seed 370001; the seed driver
checks its full output digest. Repeated seeds are not independent routes.

## Reproduce

Use the E28 environment, complete local E28 scene folders (including sealed
predictions), E27 archived negative evidence, and a fresh writable output
directory. Set INDOOR and TRIAL to those paths, with the probes, Gazebo,
CrossMaps modules and test helpers on PYTHONPATH as in E28. Limit numerical
libraries to one thread. Never place raw observations in this report.

```sh
python -m signature_run37 "$INDOOR" "$TRIAL" room0 room1 Office-2 Apart-0 Apart-2
python -m signature_rank37 "$INDOOR" "$TRIAL" --prepare
python -m signature_run37 "$INDOOR" "$TRIAL" twin_10174_hold twin_9083_hold twin_6906_hold twin_6905_hold twin_10174_moving twin_9083_moving twin_6906_moving twin_6905_moving
mkdir "$TRIAL/controls"
python -c 'import sys
from pathlib import Path
from scene_replay27 import run
from scene_maze27 import CLIPS
out = Path(sys.argv[1])
for n in CLIPS: run(n,out,out/"controls"/n,2)' "$TRIAL"
python -m signature_score37 "$INDOOR" "$TRIAL" "$TRIAL/controls" --save "$TRIAL/scores.json"
python -m signature_rank37 "$INDOOR" "$TRIAL" --save "$TRIAL/ranks.json"
python -m signature_cache37 "$INDOOR" "$TRIAL" --save "$TRIAL/cache.json"
python -m signature_seeds37 "$INDOOR" "$TRIAL"
python -m signature_seeds37 "$INDOOR" "$TRIAL" --save "$TRIAL/seeds.json"
python -m unittest test_signature37
```

Use `--check` instead of `--save` against the same run to verify scoring.
A fresh replay has different timings and therefore different seal digests.
[scores.json](scores.json) contains aggregate and per-scene counts and hashes;
[ranks.json](ranks.json) contains secondary diagnostics, not raw predictions.
[cache.json](cache.json) independently recomputes transport costs from packed
camera packets and nominated IDs. The eviction sensitivity test charges every
refetch on the frozen schedule; a robot with a small live cache might choose
different alternatives. The peak is compressed geometry payload at one receiver,
not total memory. Geometry capacity is shared among all its peers.
