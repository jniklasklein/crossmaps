# Can one directly registered view replace a second view of the same local owner?

Offline experiment only. Start from the current boundary/compact/floor treatment, keep all its
effective links, and propose additional links strictly between remaining source-local owners.
Both estimators use the identical estimated pose graph and retained images. Do not import
the terminal identity registry. Gazebo labels are only opened for scoring after the proposals.

Exactly one camera has just one usable observation of the local object in its retained evidence
window. Its exact image and one counterpart image must participate together in an active,
automatically accepted, corroborated RGB-D loop closure. Check the object pixels and depth
in both directions using the directly measured camera-to-camera transform **and** the optimized
map. Require another distinctly moved, visually changed view of the same counterpart owner to
pass the reciprocal object check in the map using that same held image. Check all plausible
unoccupied peer owner competitors for both endpoints (margin 0.10); reject patches overlapping
already occupied local geometry and abstain if the 1,400-projection-test budget is exhausted.
Current source support, color, DINO and stable local IDs are all required. No truth poses or
object labels are used for matching. Registration helps locate the held observation, but it
does not manufacture a second independent object observation on that side.

| Frozen drive | Auto-accepted corroborated camera pairs available | Unoccupied object pairs passing both registration checks | Also supported from a moved view | Distinct correctly shared furnishings / 48: deployed → offline | Majority-wrong / unscored / mixed / excess duplicate IDs (unchanged) |
| --- | ---: | ---: | ---: | ---: | --- |
| 211856, 100 captures | 28 | 9 | 2 | 16 → 18 | 0 / 1 / 1 / 1 |
| 170245, 115 captures | 21 | 6 | 2 | 14 → 16 | 0 / 1 / 0 / 2 |

Gains were `reading_nook/book_0_3` and `book_1_1` on the first drive, and
`book_1_1` and `book_1_5` on the second. Four trial-level decisions, three distinct physical
objects in one simulated layout; none of the missing neighboring pots recovered. No additional
wrong/duplicate group in this test is not a safety guarantee in other scenes or under changed
camera calibration. This report measures the original offline prototype. The bounded backend
implementation was subsequently enabled on the simulated maze (not physical rovers);
see the [same-capture ablations and fresh online run](../maze-v1-20261129/README.md).

```sh
python simulation/gazebo/probes/audit_one_sided_links.py simulation/gazebo/.runtime/20261128-211856-88832
python simulation/gazebo/probes/audit_one_sided_links.py simulation/gazebo/.runtime/20261128-170245-54430
```
