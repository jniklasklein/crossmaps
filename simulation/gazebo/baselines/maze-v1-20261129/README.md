# Three meetings, two independent drives: what is actually shared?

**Follow-up:** [What cross-rover evidence actually improved about the boundaries](revisable-boundaries.md),
including a further 106-capture validation drive, held-out mask completion,
and downloadable tentative versus corroborated 3-D surfaces.

Fresh maze `20261129-121248-18003`: different starting rooms, all three rendezvous completed,
97/97 retained captures scored. No previous map/identity registry or Gazebo labels were passed to the estimator.
Ground truth grades the frozen decisions. The recording and route evidence are retained;
temporary simulator processes were stopped at route completion.

**Second independent drive:** `20261129-124043-21109` completed the same three
meetings with 111/111 captures associated, 56 confirmed relative keyframe pairs
(2.56 cm / 0.47° RMSE) and all 22 accepted constraints correct. [Exact camera
pair](actual-atrium-124043.jpg) · [saved 3-D evidence and camera-mask score](actual-terminal-124043.json).

| Run | Correct furnishings¹ | Walls¹ | Floor¹ | Majority-wrong / mixed / unscored links¹ | Extra IDs¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 97 captures | 20/48 | 5/17 | 1/1 | 0 / 0 / 1 | 5 |
| 111 captures | 16/48 | 7/17 | 1/1 | 0 / 3 / 2 | 7 |

¹ Matching both **summarized 3-D endpoints** to the same named Gazebo instance.
Do not interpret an unscored/mixed link as an absent ID. In the second run the
crate visibly has a cross-rover ID, even though one endpoint mixed crate and bench
samples and the sparse evaluator withheld credit. Three-dimensional purity,
existence of a shared identity, and quantity of correctly labeled pixels are
different measurements. No whole-object ground truth feeds the mapper.

At the preselected atrium midpoint the **same actual canonical ID** covered 99.3%
and 98.4% of crate pixels sampled on A and B. Its purity was only **82.5%**
and **94.9%**, respectively: it also colored some of the bench and neighboring pots.
The exact-mask check credits **9/48 furnishings, 7/17 walls and the floor**
as consistently named from pixels, requiring agreement in the earlier and later
captures on each rover. It does not credit the crate because the earlier rover-A
captures were inconsistent. The camera and 3-D tests are complementary, not additive.

This repeat retained **losslessly compressed capture-time ownership rasters** on all
111 frames: 2.92 MB total, in the normal recording budget. No geometry or identity changes
between display arms. For the 16 credited furnishings, micro mask IoU went from **4.84%
with sparse projection to 40.73% with original masks** over the drive. Across all
48 it went from 1.74% to 14.75%. The watering can went from 6.40% to 72.75%,
with 99.55% precision on known evaluated pixels. Pixels from duplicates of the same
credited object count together here: this is not one-ID continuity.

The [time-ordered native-ID/part experiment](../maze-v1-20261128/causal-native-visibility-20261129-124043.json)
used all 111 actual capture steps and 122 changes to active native membership. An independent
part-candidate channel retained measured evidence for **6 additional furnishings**, **5**
without detected neighboring spill or conflicting track labels, including two separate
terracotta pots. The union with 3-D-credited native objects was 22/48; it was not 22
canonical shared objects. Of nine remaining part candidates seven were correct, two
unscored and one correct candidate was redundant. Three had some neighbor spill.
Withholding nine crate samples on an earlier drive was not a general fix: the separate
[occlusion-parent control](occlusion-peer-dispute-124043.json) did not add any IDs here.

### First drive in detail

| Measure | Result |
| --- | --- |
| Actual correctly shared, jointly visible instances | 20/48 furnishings, 5/17 walls, 1/1 floor |
| Effective shared links | 31 correct named, 2 unnamed structure-only, 1 unscorable; 0 majority-wrong |
| Split identities | 5 excess IDs: floor, lamp, reservoir and watering can |
| Actual camera evidence | [Crate, middle pot and can in both views](actual-atrium-121248.jpg). Neither outer pot has a correct shared ID. The floor is shared somewhere along this route, but not labeled as shared in both selected images. |
| Independent dense-scene experiment | 38/48 furnishings, 11/17 walls, 1/1 floor. These are offline predictions, **not** identities seen by the coordinator or camera. |

See the [actual graph and retained-pixel audit](actual-shared-ids.md) and [complete instance inventory](actual-terminal-121248.json).
All 22 accepted cross-rover camera constraints evaluated within 10 cm / 5°; one other verified
constraint did not. Confirmed relative keyframe pose RMSE was 3.63 cm / 0.46° on 49 pairs.
This is not perfect per-object registration. With a common first-keyframe reference, raw vs optimized
position RMSE was 7.60 vs 8.62 cm (97 poses). Rover B's turn-yaw RMSE on this drive was 0.13°
left and right (11 pairs each); that is a run measurement, not proof of a general yaw fix.

## Changes tested on identical captures

* **Reacquire a measured part, not its predicted outline.** A current RGB-D region can rejoin
  a past compact local ID after a viewpoint change if both original and recent measured
  witnesses, color, geometry and DINO agree and no similar rival is present. The source ID
  cannot expand simply because a reprojected box overlaps an object.
  Correct same-ID pairs across changed views increased **201 → 221**, **294 → 326**;
  no scored cross-object swaps on either drive. [Paired local results](../maze-v1-20261128/compact-reacquisition.md).
* **A held view can corroborate an object on a moving peer.** The exact held capture must
  participate in a valid automatic geometric closure, and the other rover must see the same
  part from a distinctly changed view. Competition, occupied geometry, and later empty
  space can still veto. With both this and reacquisition enabled, the same-capture
  furnishing comparisons were **16 → 19 / 48** and **14 → 20 / 48**, with no additional
  scored wrong/mixed links or duplicate IDs. [Four-arm results](../maze-v1-20261128/local-and-registered-graph.json).
* **Physical wall faces.** Track the actual connected vertical surface and verify it from
  both cameras; coplanarity is insufficient. On the two matched drives **0 → 3 / 17**
  and **0 → 6 / 17** physical walls received shared IDs. [Wall ablation and shifted-map negatives](../maze-v1-20261128/wall-faces.md).

These changes run by default on the simulated maze. This study does not change physical-rover defaults.
The controlled comparisons are more informative than treating yesterday's live graph and today's
different captures as an A/B. All three runs use one layout, not three independent buildings.

## Where the remaining objects go

Of the fresh run's **28 missed furnishings**, six lacked a scorable segment on at least one
rover; four had segments on both but lacked a local entity ID on at least one; four had
local IDs, but not the same one twice on both sides; **14 had a repeatedly observed local
ID on both rovers** but no correct shared ID. Each furnishing is counted once. Two sightings
may be stationary or of different object faces. A classified segment means its measured
points have enough known ground-truth support, not that its mask was complete.
The [audit of all 14 repeatedly owned misses](why-repeated-owners-still-missed.md) found
two previously accepted but currently suspended reservoir links, among other distinct causes.

One concrete counterexample to relaxing the matching threshold: a foreground slat from
the potting crate splits an outer pot into two disconnected visible patches. Joining those
parts within a rover is not the same as winning a cross-rover identity. On the 100-capture
drive the crate also claimed some of the same points. A reversible **offline** conflict test
withheld nine disputed points (all nine graded as the same outer pot) and recovered that
pot as a separate correct shared ID, with no new wrong/mixed links or duplicate IDs on
that drive. On the 115-capture repeat it removed no points and did not recover an outer pot.
The branch is not enabled in the live mapper. [Source occlusion experiment](../maze-v1-20261128/occluded-part-parents.md)
· [100-capture graph](../maze-v1-20261128/occlusion-peer-native-dispute.json)
· [115-capture graph](../maze-v1-20261128/occlusion-peer-native-dispute-repeat.json).
The 97-capture run cannot be an exact additional factor-based A/B for this rule: seven later
loop factors changed its parked checkpoint. Its actual terminal decisions above are unaffected.
New runs save a small independent estimator checkpoint alongside the evaluation.

Giving existing owners the dense experiment's predictions is not a shortcut: no new
links survived a requirement for repeated, unique, **measured** source ownership on both
rovers. [Two-drive owner-binding test](../maze-v1-20261128/dense-owner-binding.md).
The dashboard now separates actual route-end shared IDs and the breakdown of misses from
the experimental replay numbers. Neither tool paints an offline hypothesis onto a live feed.

A separate causal [measured-part experiment](../maze-v1-20261128/chronological-measured-parts.md)
on 97 and 115 captures, using freshly verified camera pairs in arrival order, found evidence
for eight additional furnishings in each drive, including outer pot 2 on the fresh run.
Seven additions on each had no detected neighboring spill or inconsistent track label.
In the [four source-camera crops](outer-pot-measured-part.jpg), the yellow dots are the
actual observed pixels on outer pot 2 through the crate slats. The untouched RGB crop
is shown next to each witness. They do not label the crate or fill in the unseen pot.
These are part candidates, not eight new live whole-object IDs. The [paired camera-area
experiment](camera-gap-audit.md) also shows why sparse ID points must not be filled by
interpolation just to make overlays look better.
