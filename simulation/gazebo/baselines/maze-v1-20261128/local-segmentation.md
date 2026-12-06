# From local segment to a shared identity

**Two terminal replays of the same maze, not a new live drive.** Compare
the same source captures with the same corrected rendezvous poses and empty
shared-ID registries in both arms. The count is distinct jointly visible
physical targets correctly linked on both rovers, not proposals, pairs of
frames, or a count of pixels. Furnishings include 24 individual books.

| Recording | Distinct furnishings (control → treatment) | Physical floor slabs | Majority-wrong links | Extra shared IDs for the same named object |
| --- | ---: | ---: | ---: | ---: |
| [Latest atrium, 100 captures](local-segmentation-atrium.json) | 8 → 16 / 48 | 0 → 1 / 1 | 0 → 0 | 0 → 1 |
| [Earlier drive, 115 captures](local-segmentation-repeat.json) | 2 → 14 / 48 | 0 → 1 / 1 | 0 → 0 | 0 → 2 |

The latest run retains the crate and watering can, and adds the **middle pot
and seven individual books**. In the [before/after paired camera views](local-segmentation-atrium.jpg),
the floor, crate, can and middle pot each show their own ID on both rovers.
The outer pots do not get distinct shared IDs. Some of their points still
belong to the crate's local owners, especially rover B's. No majority-wrong
link is **not** the same as perfect masks or perfect one-to-one identity:
each run also has an unscored link, the latest has a mixed endpoint, and
different parts of one reservoir got separate IDs. None of the 17 jointly
visible physical walls were recovered by name in this experiment.

## What changed

* The native segmentation checks registered color and depth before assigning
  points to a local segment. It can withhold a protruding neighboring region
  instead of adding it to a prominent face. It never uses Gazebo labels or
  assigns the rejected points to a guessed object.
* Smaller source-local masks fill a **separate, bounded** budget. A compact
  track must repeat locally; shared confirmation requires bilateral measured
  RGB-D overlap, appearance consistency and independent views, with a veto for
  competing or already-owned patches. A high DINO score alone cannot join two pots.
  Existing source IDs are preserved and older links do not lose their matching
  budget to new proposals.
* The [floor tracker](floor-ownership.md) checks the calibrated base footprint,
  connected measured support and overlap between captures. It doesn't make
  every horizontal patch or every floor in the building one ID. In the latest
  run the local tracker saw floor in **97/100** frames; the final graph could
  show its confirmed shared ID in **23/100**, including both atrium views.

A furnishing-only ablation on the 100-capture drive found sufficiently clean
source ownership on **both** rovers for **16 → 37 of 48** furnishings. This
requires a materialized local owner with a dominant physical target on each
side. It does *not* mean 37 shared IDs: 25 targets had repeated comparable
captures and 14 had two independent witnesses in the compact matcher; native
matches contribute the remaining confirmed targets. The [boundary and pot
audit](local-boundaries-and-contact-tracks.md) breaks down the misses. Of
the outer pots, one lacked a clean retained owner on B and the other lacked
repeated eligible observations under one B owner. These failures happen
before deciding whether their cross-rover DINO similarity is sufficient.

**One-sided evidence (experiment only).** Let one rover contribute just one
capture only when that exact camera pair has an accepted corroborated RGB-D
registration, the other rover sees the object again from a distinct viewpoint,
and all plausible competing owners lose a bilateral check. On these drives
this added two distinct books each (16 → 18 and 14 → 16), neither outer pot,
and no change in wrong, mixed, unscored or duplicate counts. A verified pose
is still not a second observation of the object on the held side. This rule
is **not enabled** in the maze; it needs tests with moving objects and
repeated neighbors in other layouts. Reproduce with
`python simulation/gazebo/probes/audit_one_sided_links.py <timestamped-run>`.

## Reproduction and limits

With the simulation Python environment and the cached ViT-S/14 weights, from
the repo root:

```sh
python simulation/gazebo/probes/score_local_segmentation.py simulation/gazebo/.runtime/20261128-211856-88832 --features boundaries floor compact --witness c91bc678d0dd2c2595dc 690f8bde5c09822f7427
python simulation/gazebo/probes/score_local_segmentation.py simulation/gazebo/.runtime/20261128-170245-54430 --features boundaries floor compact
python simulation/gazebo/probes/audit_furnishing_recall.py simulation/gazebo/.runtime/20261128-211856-88832 --compact
```

Omit `--compact` on the audit to get the control. On the scorer, pass
`--output <new.json>` and/or `--image <new.jpg>` to save separate artifacts.
The grader ray-projects the **new** measured support onto independently
labelled source depth after prediction. It never uses ground-truth alignment
or class names to generate an ID. The replay retains original native IDs:
its boundary ablation approximates point rejection on saved evidence, not
every eSAM/fusion call in a fresh run. Sparse saved point overlays do not
measure whole-object mask IoU. Earlier captures whose saved graph already
used a later loop closure cannot serve as a terminal control; the scorer
refuses them rather than importing future evidence.

For a new maze drive, the benchmark launcher enables the treatment by default.
Toggle `--no-local-surface-boundaries`, `--no-compact-part-links` or
`--no-structural-floor` independently. These choices are recorded in the
experiment manifest; they do not change the physical-rover defaults or
retroactively update an old recording.
