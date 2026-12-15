# Transfer Hall · E5 / H2–H3 · 15 Dec 2026

**Question.** Does challenging a plausible pose with surrounding parts and free space
transfer to an open, repetitive building? How much does that cost with more peers?
The primary test froze the earlier [Annex and maze](../object-guided-context-20261215/README.md)
decision rules before scoring. A corrective extent ablation and the joint-link tests
are follow-ups on the same footage. No live mapper policy or radio deployment changed.

## Protocol

* Fresh Gazebo Harmonic world, seed 416291. 132 × 60 m concourse, long sightlines,
  four promenades, 24 islands: tickets, baggage carousels, seating, kiosks, parcels,
  cafés. Pairs AB, AC, AD, BC, BD, CD share sites 0, 4, 8, 12, 16, 20 respectively.
  The other 18 sites have one visitor apiece. Sites 1 and 13 are duplicate ticket
  islands 66 m apart including baggage, not pixel-identical views. No artificial
  place labels. Routes and placements in [terminal_capture.py](../../terminal_capture.py).
* Four calibrated simulated RGB-D rigs (C and D clone the two existing assemblies),
  four perturbed poses per site, B and D in reverse view order, 120 distinct images.
  **Controlled stops**, not autonomous driving. Use relative commanded motion from each
  rover's own origin in a continuous local frame. Disable motion guard for surveyed jumps.
  Estimated transforms still come from RGB-D; no shared origin or inter-robot pose.
  Physics telemetry, IDs of sites, and pixel digests are for the judge. Score poses at
  the two respective captures, ≤0.10 m and ≤5°. Never select with ground truth.
* Use a fresh independent local mapper per rover (EfficientSAM, DINOv2-S/14,
  MobileCLIP2-S2; immutable weights shared), no previous run state. Full receipt order
  A,B,C,D every 2 s staggered by 0.5 s, skipping C and D after their 28th samples.
  This is a replay clock, not perception throughput. Use A+B, A+B+C, A+B+C+D
  subsets, not three independent samples. Team size and number of possible overlaps
  both increase. Test first confirmation **per directed requester/peer**; 12 directions
  but only six contain the earlier visit to the same site in the full team.
* [terminal_eval.py](../../probes/terminal_eval.py) verifies the previous code receipt,
  all sensor/pose inputs and cache integrity. No changes to auto RGB-D (≥12 inliers,
  overlap ≥.25, RMSE ≤.065 m plus native checks), MajorityHistory or Depth veto,
  18 cm / 7° agreement, distinct view (12 cm or 6° plus thumbnail change ≥.12).
  The full set of later-vs-earlier cross-rover pairs is a diagnostic only. Test every
  pair of successful fits from a cold start within each direction. These opportunities
  share images and are **not independent trials**. Separately, rank the top two earlier
  images per peer with the existing fp16 whole-image index and run the first-activation
  state machine. This is not a full live coordinator or the object retrieval treatment.

## Transfer and failure audit

The default 20 m square local semantic map covered **16/120** camera centers.
All 104 subsequent views had masks but zero eligible parts. No phantom evidence:
the guard had nothing to contradict at those locations. Keep [original](original/score.json)
as the uncorrected transfer; do not treat it as a valid full graph test.
[Controlled replay](wide/coverage.json): set grid_size_m to 320 m in the probe
only; same resolution, image digests, local poses, full grid, labels, DINO vectors
and scheduled jobs. No resetting at room changes. 120/120 views with nodes,
2,745 eligible part nodes vs 332. Test rolling submaps rather than simply allocating
a larger grid for deployment.

[Four rovers](wide/score.json), **correct / wrong**. The first two columns are
diagnostics (5,392 possible checks, 11,917 cold two-pass combinations, no mixed
activations); the last two are from the fixed 696-job schedule, not the live system.
All 24 queries with a correct fit still have one after the union guard.

| Check | All fits | Cold activations | Scheduled fits | First C / W / absent |
| --- | ---: | ---: | ---: | ---: |
| No veto | 73 / 409 | 407 / 788 | 45 / 257 | 0 / 12 / 0 |
| Original 20 m union | 73 / 313 | 407 / 600 | 45 / 190 | 2 / 10 / 0 |
| 320 m depth | 73 / 360 | 407 / 684 | 45 / 226 | 0 / 12 / 0 |
| 320 m pair or history scene | 73 / 111 | 407 / 114 | 45 / 51 | 2 / 6 / 4 |
| 320 m union | 73 / 104 | 407 / 109 | 45 / 45 | 2 / 6 / 4 |

101/104 remaining wrong fits were across different ticket islands, including ten
on the deliberately duplicated pair. Three others were at the correct site but
outside pose tolerance. All six wrong first promotions involve tickets. A→B and
C→B confirmed correctly. All six meetings were retrievable and corroboratable:
committing to the first qualifying match is the problem. A+B had 1 / 0 / 1 and
A+B+C had 2 / 3 / 1 first outcomes after union. Nested subsets are not a scaling law.

## What changes with other robots? Exploratory, after seeing the failures

One **certificate** = a scheduled two-fit opportunity that would activate in
isolation. Not two new visits or a live constraint. Preserve alternatives instead
of locking the first. Use the trigger's implied relative transform and require
18 cm / 7° agreement on the triangle at all three origins. This comparison is
sensitive to gauge offsets with rotation errors. A third rover may reuse evidence.
[Three peers](wide/cycle.json): 69 / 26 → 69 / 0 with one witness. Four:
137 / 45 → 137 / 38 with any witness → 137 / 0 through both other rovers.
Requiring no incompatible supported alternative even among good fits retains
only 96 right certificates covering four links. This is not a unique solution.


[Paired four-rover ablation](wide/ablation.json). Hold retrieval (including DINO)
fixed, vary the post-fit local check. All four keep **137 correct** through both
third parties. Joint = one mutually consistent choice on each of six links
across all four triangles, with disjoint captures and at least 4 m between all
local evidence for distinct partners. Counts include every certificate participating
in any solution, not one selected map. Joint retains **134 correct** in each arm.

| Veto | Wrong before | Any witness | Both witnesses | Joint, separated |
| --- | ---: | ---: | ---: | ---: |
| None | 444 | 425 | 413 | 0 |
| Depth | 380 | 361 | 321 | 0 |
| Scene | 50 | 43 | 0 | 0 |
| Both | 45 | 38 | 0 | 0 |

This supports the **part conflict graph with triangle checks**, not a claim
about semantic classes, long-term identities, history (no added veto here),
or superiority over global joint consistency. In [the original run](original/separation.json)
the 332 wrong after union became 239 with both witnesses, 142 with joint triangles,
43 with disjoint joint evidence, and 0 with added spatial separation. Separation alone
left 332; separate triangles through both with separation left 78. On the [corrected
run](wide/clique.json) even joint consistency without separation retained 134 / 0.
The separated joint test allows 50,352,102 overlapping assignments, not independent
votes. Its dense graph and separated meetings are particularly favorable.

## Transport assumptions

[terminal_wire.py](../../probes/terminal_wire.py) charges one reliable FIFO shared
by all senders, unicast copies, 1,200-byte fragments + 36 B each, zero propagation,
no compute, loss, collisions or retries. Fixed rates 100, 500, 1,000 and 5,000 kb/s;
cold per-receiver caches, coalesced pending fetches. Top-two nominations from the
earlier archive as of query receipt, not eventual packet delivery. Archive watermarks
and compatible clocks are assumed. Report first local acceptance on completion of
both checks, not consensus; replies cost bytes. Compare at 120 s and after drain.
Do not compare completion times to Gazebo wall time. Compare **paired decisions**
separately from changed delivery order.

* push: unicast every view, descriptor and part evidence. raw: search at peer,
  fetch selected full RGB-D, no scene test. pair: additionally fetch target parts.
  pull: fetch all required dense neighbors after a fit.
* split: verify selected images, then send compact per-view part coordinates,
  local ownership, appearance samples, depth samples and poses. Each owner checks
  against its dense local observations. Return contradiction flags and tile counts.
  Validate equality of direct / history / depth decisions and counts, not shared IDs.
  gray_split uses PNG grayscale and millimetre depth for this verifier only; full
  colour is still available for the context check on each owner. Require equality
  of all 696 decisions and reasons and all passing transforms and uncertainties.
* fleet2 limits global shortlist to two per query instead of two per peer.
  mutual adds reciprocal top-two selection (charge the return descriptors).
  [terminal_budget.py](../../probes/terminal_budget.py) keeps the colour split
  exchange but batches by 10 s; allow one or two new targets per requester,
  reuse cached images. Compare the highest single cosine with the strongest
  weaker-of-two cosine from distinct local viewpoints. Retrieval only, not a
  change to admission thresholds. Cache hits remain available. No image cap
  bounds all bytes; late replies and queued transmissions can exceed a deadline.

## Limited link results

[Extended grid](wide/wire.json) · 5 Mb/s after all deliveries. 482/482 split
decisions and 696/696 grayscale checks reproduced. Dense pull 130.70 MB vs RGB
split 131.07 MB: **no compression benefit from sparse checking alone**. Gray split
49.53 MB vs replicate 208.29 MB. Reciprocal gray with two total requests 32.84 MB
and 175 checks vs 696; retains all 24 successful queries but 32 of 45 good fits
and still 5 correct / 2 wrong first links. Gray split scales 9.86 → 26.78 → 49.53 MB;
reciprocal 8.91 → 19.39 → 32.84 MB (two, three, four). [Batch test](wide/budget.json),
one new colour target per window: 19.92 MB and 4 / 0 for best individual, 21.37 MB
and 5 / 1 for two-view reuse. Requiring reuse is not a free win.

[Timed separated joint check](wide/link-cycles.json), four peers. Charge all
certificates as soon as both fits are available, even wrong ones: 116 B index and pose,
96 B local camera positions, 36 B header to each of three peers. Assumes agreed
session and frame IDs; traffic can shift fragmentation. Count time when every peer
has the evidence for a common assignment, **not consensus**.

| Gray schedule | Total MB at 5 Mb/s | Certificates sent | Kept C / W | First at 5 Mb/s | First at 1 Mb/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two per peer | 49.66 | 182 | 134 / 0 | 73.2 s | 397.4 s |
| Two total | 35.13 | 93 | 77 / 0 | 54.3 s | 273.2 s |
| Reciprocal | 32.90 | 81 | 67 / 0 | 54.0 s | 257.9 s |

All six links supported after drain, none completed the joint test by 120 s at
≤1 Mb/s. [Original](original/link-cycles.json) reciprocal at 5 Mb/s took 50.6 s
and 25.06 MB; it undercounts working context. Not a real-time claim.
One survey, ideal relative local motion, repeated frames, asynchronous visits.
Next freeze the rules and remove contacts, add drift and test with independent
routes and actual compute/link conditions. Do not deploy the all-six requirement:
one missing contact or a single shared meeting site could leave it waiting forever.

## Reproduce

From the repository root with Gazebo Sim 8, the ROS Humble / MPS environment,
offline weights, CAD assets and **the working-tree dependencies in the manifests**.
The parent branch has additional uncommitted experiments; a base commit alone does
not identify the software used. Do not mix receipts across folders. Replace WORK
with a new empty directory. Close this survey's GUI after the completion message,
or leave it open and continue in a second shell. The capture helper now stops
readers automatically after the last capture; this was done manually on this run.

```sh
G=simulation/gazebo
P=simulation/gazebo/probes
S=WORK/run
W=WORK/wide
cmake -S "$G" -B WORK/build -DCMAKE_BUILD_TYPE=Release
cmake --build WORK/build --parallel 3
python "$G/terminal_capture.py" "$S" --helper WORK/build/gz_capture
python "$P/terminal_eval.py" "$S" --freeze
python "$P/terminal_data.py" "$S"
python "$P/terminal_extent.py" "$S" "$W"
for D in "$S" "$W"; do
  python "$P/terminal_eval.py" "$D" --out "$D/score.json"
  python "$P/terminal_wire.py" "$D" "$D/wire.json"
  python "$P/terminal_budget.py" "$D" "$D/budget.json"
  python "$P/terminal_cycle.py" "$D" "$D/cycle.json"
  python "$P/terminal_clique.py" "$D" "$D/clique.json"
  python "$P/terminal_separation.py" "$D" "$D/separation.json"
  python "$P/terminal_link_cycles.py" "$D" "$D/link-cycles.json"
done
python "$P/terminal_ablation.py" "$W" "$W/ablation.json"
python "$P/terminal_coverage.py" "$S" "$W" WORK/coverage.json
shasum -c "$G/baselines/object-guided-terminal-20261215/sources.sha256"
```

Reports and code receipts, not camera payloads, are in this directory. Regeneration
requires the sensor rig and inference environment; fresh rendering and MPS need not
be byte-identical. Use an existing capture set and its geometry cache for paired
comparisons. Links are zero-based receipt indices, not identities or room labels.
