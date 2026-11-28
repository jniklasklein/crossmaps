# Switchback Works: three independent meetings

Double-click [Start Benchmark](start-benchmark.command) to open Gazebo and the
[local dashboard](http://127.0.0.1:8767/). No RViz goals or teleoperation are
needed. Use [Stop Simulation](stop-simulation.command) before switching courses,
or to end a run early. After the route finishes the rovers park, the scores
freeze, and the dashboard stays open. The [twin rooms](BENCHMARK.md) are a
separate, opt-in aliasing test.

The 14 × 16 m course starts A at the oak archive counter and B at the blue
dispatch dock, nearly 10 m apart, facing different scenery. From there both
rovers drive their own left and right turns, stopping together at:

| Meeting | What both rovers can see |
| --- | --- |
| Reading nook | Bookcases behind a returns table, loose books and a brass desk lamp |
| Pump gallery | Pressure vessels, a toolbox and a motor with a flanged hub and valve wheel |
| Tiled winter garden | A tiled mural, a potting crate, terracotta pots and a watering can |

Each meeting is a **different place**, not a repeat of the first. A timed
meeting starts only after both bases reach their own observation positions and
headings. Views en route can overlap; they aren't labeled negative just because
the rovers haven't reached the next meeting. No place IDs, routes or simulator
poses are supplied to the matcher. The deterministic driver uses simulator
feedback for motion, not localization. Navigation accuracy is not being tested.

The Finder baseline uses detailed furnishings and parallel views. The
standalone `start.command --benchmark --course maze` retains the detailed,
wide-angle `two-view` protocol without either matching treatment.
At each shared place both rovers first stop for 14 simulated seconds looking
at the landmark, then move 43 cm along their viewing rays to the main 30-second
stop. The approach is an overlap opportunity, **not** a known negative.
The three original main stops keep their own scored windows. A pair spanning
an approach and a main stop can count for the route as a whole without being
attributed to the main stop. For a controlled comparison, vary just one of
`--maze-furnishings original|detailed` or `--maze-route single-view|two-view|parallel-view`.
Selecting both older options restores the original layout and route, not the
old RGB clip distance or the hardware/software revision.

For a matched-heading control, use
`./simulation/gazebo/start-benchmark.command`.
The rovers still start nearly 10 m apart in different rooms. At the three
galleries they view the same objects from parallel lanes 68 cm apart, then
advance the same 43 cm as on the wide-angle route. The furniture doesn't move.
The recorded manifest distinguishes the route and both optional verifier
treatments: `--perspective-checks` allows one in three unique pairs to try
extra pixel proposals if the native fit has no seed; `--witness-search` spends
an existing verification slot to test another view predicted by a previously
verified pair. The prediction is **never** passed to the geometry verifier.
To attribute improvements, vary just one flag with the same route and seed.
Use `--no-perspective-checks` or `--no-witness-search` on the Finder launcher
to disable the corresponding treatment; `--maze-route two-view` restores the
wider viewing angles without changing the furniture.

## Compare local poses, then collaborative matching

The Finder default is **laser SLAM + automatic cross-rover alignment**. Each rover
builds a fresh local map from its own scan and wheel odometry; CrossMaps looks
up that rover’s camera pose at capture time in its local map frame. This does
not retroactively reproject every previous observation after a laser loop
closure. The wheel-only arm uses capture-time odometry directly.

For a local-only A/B, run these **one at a time** from the repository root. Each
command creates a new recording and exits when its route is scored:

```sh
./simulation/gazebo/start.command --benchmark --course maze --local-pose wheel --local-only --exit-after-route
./simulation/gazebo/start.command --benchmark --course maze --local-pose scan  --local-only --exit-after-route
```

Use the same seed, sensor profile, camera width and source revision. Compare
per-rover local position and rotation RMSE, relative pose error, and truth
coverage. The local errors use each rover's own starting pose as origin: a
global merge cannot make bad local odometry look accurate. Local-only runs
still nominate and verify matches, but do not automatically add cross-rover
constraints. Leave the shadow checkbox and manual constraint buttons alone on
scored runs.

For collaborative accuracy, repeat **without** `--local-only`. Look for a
false confirmation during the separate start, time to the first *correct*
verification at each meeting, and shared relative position and orientation
error. A missing verification is not a zero delay. Compare the saved results
with `simulation/gazebo/compare_trials.py RECORDING_A RECORDING_B`; pass the
explicit recording paths printed by the launcher.

Recordings use the existing storage budget: make room in **Storage & maps**
before starting a new trial if all slots are occupied. Starting a run never
deletes another recording. Physical rover domains and maps are not used.

## First measured run (24 Nov 2026)

The [frozen scan + collaborative scorecard](baselines/maze-v1-20261124/scan-collaborative.json)
is a diagnostic baseline from the original 20 m perception grid and 64-submap
budget, not a scored test of the revised profile. Both rovers drove the complete
route. Of the 95 retained captures, all 95 had simulator ground truth:

| Local error (RMSE) | Rover A | Rover B |
| --- | ---: | ---: |
| Position | 5.7 cm | 1.1 cm |
| Rotation | 0.45° | 1.58° |

The matcher proposed 743 pairs and checked 186. It verified two incorrect
pairs, but neither became an active constraint. It verified no correct pair at
the reading nook or the pump gallery. Both rovers reached the atrium, but the
run had already used all 64 submaps: **neither rover retained a capture during
that meeting**, so there is no matcher result or time-to-match for it. Only
37.1 MiB of the 2 GiB evidence allowance was used. Deleting past recordings
would not have changed that per-run limit.

New maze runs allow 128 submaps and use a 48 m local perception grid so the
far end of the course fits within each rover's grid. The keyframe, byte and
free-disk limits still apply. The two revised settings are recorded in the
trial manifest and distinguish the new protocol from the first run. For an
apples-to-apples comparison, run both pose arms on the same protocol.

The [same-day rerun with the larger workspace](baselines/maze-v1-20261124/scan-collaborative-expanded.json)
finished with 114/114 ground-truth-associated keyframes and 77 submaps. Each
rover retained two atrium captures. Across the route, three correct and one
incorrect pair passed verification; no cross-rover constraint was automatically
accepted. None of those correct verifications was attributed to a timed
rendezvous window. This rerun still used the old 8 m color render distance;
subsequent launches use the longer color range and are a different protocol.

**Why three correct pairs did not align that run:** all three used the same
rover A frame (303.334 s). Their rover B capture timestamps differed, but their
RGB images and depth arrays were byte-identical and B's measured pose was
unchanged. All three therefore supported a single viewpoint. The other verified
pair predicted a relative translation about 4.14 m away from that group; it
was not corroboration either. Automatic confirmation needs a consistent
measurement from a visibly changed camera pose on at least one rover. The
stricter provisional preview also could not use these 18-inlier results (24
required). This is why the route now collects a second physical viewpoint
instead of treating repeated stationary images as new evidence.

## Detailed scenery and two viewpoints (27 Nov 2026)

Both rovers finished the route in the [frozen scorecard](baselines/maze-v1-20261127/scan-detailed-two-view.json).
Of 982 proposed pairs, 226 reached geometry verification. One passed but was
incorrect against simulator truth (9.70 m translation error); the coordinator
did not activate it. There were no correct verifications or automatic merges.
This run does **not** establish that the richer scenery improves alignment.

| Main meeting | Retained captures A / B | What the result tells us |
| --- | ---: | --- |
| Reading nook | 4 / 3 | Eight pairs checked live; none verified. |
| Pump gallery | 0 / 3 | No pair available during the main stop. |
| Winter garden | 0 / 3 | No pair available during the main stop. |

All 115 retained keyframes had ground truth, but only 40 came from A. Its
last retained frame was at 206 s on the pump approach: the estimated heading
was 74.49° versus 63.98° in Gazebo. The next recorded visual pose rejection
was 11.65°; A did not revalidate before the route ended. Consequently A's
local RMSE (4.3 cm, 2.40°) describes only the **retained segment**, not the
full route. B's 75 samples had 3.3 cm and 0.38° RMSE. Ground truth was used
only for evaluation, never to reset either rover's pose or approve a match.

## Side-by-side validation (27 Nov 2026)

The [terminal scorecard](baselines/maze-v1-20261127/scan-parallel-view.json)
is from a fresh run with no operator decisions. Both rovers parked after all
three meetings; all 120 retained keyframes had matched simulator truth
(A: 58, B: 62). A's local pose RMSE was 2.7 cm / 0.52°; B's was 2.1 cm /
4.05°. Combined-map relative pose RMSE was 6.6 cm / 4.19° across 62
capture pairs (capture-time skew 1.33–3.67 s, not simultaneous poses).

| Main hold | Captures A / B | Time to first correct verification¹ | Correct verifications / correct automatic accepts |
| --- | ---: | ---: | ---: |
| Reading nook | 3 / 3 | 7.5 s | 6 / 6 |
| Pump gallery | 3 / 3 | 8.4 s | 5 / 5 |
| Winter garden | 3 / 3 | 7.8 s | 6 / 0 |

¹ Wall seconds from both rovers reaching their views. A delayed decision can
fall after the hold; both input frames must be from that window. No new
constraint from the garden hold was accepted: correct pair geometry alone
is not enough to confirm a new shared-frame constraint.

Across the whole route the event log recorded 236 checks, 43 verifications
(41 correct, 2 wrong), and 26 automatic acceptances (26 correct, 0 wrong)
at the 10 cm / 5° criterion. Counts in the graph's terminal precision
panel describe the edges still retained at scoring, not every earlier event.
The first correct automatic acceptance came 96 s after observer startup.
This run changed both the viewing route and matching options: it validates
the Finder baseline, not a single-factor improvement on the wide-angle run.
It predates the follow-up change to carry a deferred witness to the next
available verification slot; do not attribute the live numbers to that change.

## Why the archived *wide-angle* run failed and what the replay establishes

The four A captures in the main reading-nook hold were pixel-identical, as
were the three B captures. The cameras faced about 42° apart. Their views did
overlap, but the native matcher found only nine geometrically consistent
training points on that view pair. Waiting longer in that pose would not have
provided new evidence.

Two **different** pairs in the saved route can establish a consistent
transform. These are forensic replay results, not live discovery times:

| Capture time (A / B, simulated seconds) | Unseeded verifier | Error vs independent optical poses |
| --- | --- | --- |
| 130 / 74 | Existing verifier; the live scheduler never checked it | 5.3 mm / 0.068° |
| 97 / 78 | Perspective-aware pixel proposals, same geometric gates | 6.6 mm / 0.069° |

Using the second measurement only to **nominate** a further pair ranked the
first pair highest among all 21 B captures then available. The resulting
local-frame transforms agree within 4 mm and 0.12°. That establishes that
useful evidence exists in the recording; it does not imply an unseeded
scheduler saw either pair live.

The scheduling bug was reproducible: the A=130 s view arrived on a turn
reserved for checking historical candidates. That protected the exploration
budget but dropped a one-time overlap opportunity. The fixed scheduler keeps
**one** pending witness nomination, rechecks that its seed is still eligible
and that no operator veto or new session intervened, then uses the next free
slot. It does not add a third full check per keyframe.

In [chronological, truth-blind replay](baselines/maze-v1-20261127/causal-corroboration-replay.json) of the 115-frame **wide-angle** recording, the ordinary retrieval
lane first found A=97.334 s / B=87 s (6.6 mm / 0.069° from Gazebo truth).
The deferred lane then checked A=130 s / B=74 s with the native verifier
(5.3 mm / 0.068°). By the 44th arrival the system had automatically accepted
both, with 84 full checks in total, no operator seed and no wrong activation
before the first alignment. Through all 115 captures it spent 226 full
checks; both correct edges remained active. One later false verification
(9.70 m error) never became active. This is an offline result on retained
captures, not a reconstruction of live inference cadence or a route-level
success rate.

For simulated scan-based poses the ingest path now distinguishes a change in
SLAM's map frame from a movement in odometry. Both transforms are sampled at
RGB-D capture time. A bounded map correction can be expressed in the existing
session coordinates if independent visual motion, wheel motion and held-out
RGB-D agree on two fresh captures. A true jump, missing evidence for a rebase
or a contradictory observation still blocks fusion. Re-expressing the frame
preserves session continuity; it does not retroactively correct historic drift.
