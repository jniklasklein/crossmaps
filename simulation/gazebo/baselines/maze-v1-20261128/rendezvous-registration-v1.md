# Do more accurate rendezvous poses improve object links?

Yes on this saved maze run, with a remaining pixel-ownership problem. Both arms used
the 100 terminal captures of `20261128-211856-88832`, the same source-local IDs,
descriptor values, automated alignment decisions and original pose graph factors.
The graph and identity registries were independently rebuilt in memory. The second
arm admitted four measured registration factors. No Gazebo poses, instance names
or room labels were given to either estimator.

The original session-wide gate compared each new loop with older loops at the
session origins. The five conflicting atrium measurements differed from the
incumbents by at least 27 cm in that comparison (gate: 18 cm). The map already
connected the rovers; it needed a local pose adjustment, not a new room match.
The new pass rechecks a bounded correction at the actual cameras: distinct
capture pairs must agree, measured colour and depth must improve across both
images, and a flat or repeating scene, competing pose, or operator veto can
block the change. Four measurements passed. The identity matcher and its
thresholds were the same in both replay arms.

There were six additional parked captures on disk. They were excluded,
their submap geometry rebuilt without them, and none supplied a loop factor.
The probe refuses to reconstruct a terminal graph from a later checkpoint
with additional cross-rover loops; that would not undo their decision history.

| Whole route / ground truth | Registration off | Registration on |
| --- | ---: | ---: |
| Correct **distinct furnishings** / 48 visible to both | 6 | 8 |
| Named architecture / 18 visible to both | 0 | 0 |
| Undifferentiated structural links (not named instances) | 1 | 2 |
| Wrong / unscored / mixed / duplicate IDs | 0 / 1 / 1 / 0 | 0 / 1 / 1 / 0 |

Both arms recovered the lamp, returns table, toolbox and three different reservoirs.
The second also recovered the **watering can** (A E60 • B mask:188) and **potting
crate** (A E57 • B E60); no previously recovered furnishing was lost. The single
mixed and unscored link refers to the same pair of book/bookcase local IDs.
“Mixed” requires the second named instance to account for ≥20% of known points at
an endpoint. Check the underlying counts too: none of the three individual
terracotta pots received its own confirmed ID, and the crate ID still includes
67 / 0 / 3 known points from pots 0 / 1 / 2 at A, and 78 / 23 / 9 at B.
The rubber plant had no confirmed link either. Zero classified wrong links is
not zero spill at the pixel level or proof of full object recall.

| Camera-pose RMSE (translation / rotation) | Off | On |
| --- | ---: | ---: |
| Atrium, 80 cross-rover pairs | 11.50 cm / 0.930° | 4.90 cm / 0.517° |
| Reading nook, 147 cross-rover pairs | 2.706 cm / 0.254° | 2.696 cm / 0.255° |
| Pump gallery, 95 cross-rover pairs | 2.700 cm / 0.444° | 2.676 cm / 0.434° |
| Entire route, one reference-pose anchor, 100 poses | 5.037 cm / 0.530° | 4.676 cm / 0.549° |

The whole-route translation improvement is not uniform: A improved from 6.38 to
5.15 cm while B went from 3.26 to 4.17 cm. For the atrium cohort, each camera
had to see the can or crate; the other meetings required at least one identical
named furnishing visible to both cameras. All eligible frame combinations are
included, not just links accepted by the system. They are correlated observations
from one run, not independent trials. Per-pose alignment and all retained-point
majority labels were judged only after the two matching decisions.

* [Before/after on identical watering-can camera captures](20261128-211856-88832-watering_can-6e9e293a1b0118cfea34.jpg)
* [Before/after on identical crate camera captures](20261128-211856-88832-potting_crate-eddab480e8630efa437f.jpg)
* [Full machine-readable result, including minority votes at both endpoints](rendezvous-registration-v1.json)

Reproduce from the workspace root with the project’s ROS Python:

```sh
python simulation/gazebo/probes/score_rendezvous_registration.py simulation/gazebo/.runtime/20261128-211856-88832
```

Optionally supply `--output /path/to/new.json` and/or `--render-dir /path/to/empty-directory`
outside the recording directories. The estimator does not use the rendered examples.
The images show real RGB with sparse measured labels, not regenerated dense masks.

**Negative controls.** On five saved maze drives, only this run's four
measurements passed (largest optical-pose error versus Gazebo: 0.4 cm /
0.11° for the measurements themselves, not the resulting trajectories). No
deliberately biased family passed the tested translations (±4, 8, 16 cm) or
rotations (±2°, 4°) along the three camera axes. The other four drives
abstained, including one where useful smaller corrections existed. This is
a precision/coverage trade-off, not a proof that all aliases are detected.
To repeat on available checkpoints, run
`python simulation/gazebo/probes/stress_rendezvous_field.py --all-axes`
with the timestamped run directories as positional arguments.
