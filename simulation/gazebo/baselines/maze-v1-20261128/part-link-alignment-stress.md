# How sensitive is the identity matcher to a wrong alignment?

In each of the same three maze capture cohorts, perturb **only** rover B's estimated world transform by 8 cm or 40 cm along +X, −X, +Y or −Y (24 perturbed graphs per matcher). Leave the images, depth, scene, local poses and local IDs untouched. Recompute the identity graph from empty. Score predicted IDs against the **original** capture-time Gazebo labels. A positional perturbation is not by itself a negative object label: the same physical crate can still overlap under a shifted map.

| Conditions | Baseline: correct / wrong / structural | Parts: correct / wrong / structural | Parts + stationary anchor |
| --- | --- | --- | --- |
| No shift (3 graphs) | 4 / 0 / 1 | 3 / 0 / 1 | 3 / 0 / 1 |
| 8 cm shifts (12 graphs) | 6 / 0 / 2 | 5 / 0 / 1 | 5 / 0 / 1 |
| 40 cm shifts (12 graphs) | 1 / 0 / 6 | 1 / 0 / 1 | 1 / 0 / 1 |

Counts are **link occurrences**, not distinct physical objects or independent trials. No accepted link had unknown object labels; structure-only is not an object match. Across 12 shifts at each magnitude there would have been 16 correct baseline occurrences or 12 part-based ones if all unshifted results had been retained. Most were lost even at 8 cm. At 40 cm the one surviving correct occurrence was the potting crate under a −X shift in the 115-frame run. No originally correct endpoint was linked to another dominant object in these tests, but frequent abstention and the small set of confirmed objects prevent a strong precision claim. These results concern **confirmed links**; they do not assert that every pending proposal or every pixel of a confirmed object was correct. No PGO or alignment refit was run on the perturbations.

The independent stationary-anchor alternative required the same two raw part IDs, a compact part with a ≥9 × 4.5 cm patch of reciprocal measured support, DINO ≥0.84, and stable patch position to within 9 cm across matches. Two visibly different translated views on one rover must both match one capture on the stationary rover, and at least one must also match another exposure at that stationary pose, all after reciprocal parent-competitor veto. This tests repeatability from different moving poses; it does **not** count multiple parked images as independent viewpoints. It added no accepted object in these conditions. Real scored evidence uses no truth to make these decisions.

[Per-run directional cases, actual object IDs and frozen estimator hashes](part-link-alignment-stress.json). To reproduce with the simulator Python environment, use:

```sh
python simulation/gazebo/probes/stress_part_alignment.py \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430
```
