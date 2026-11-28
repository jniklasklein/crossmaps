# Appearance contradictions, offline only

Can a second check spot a false cross-rover transform even when the near-identical
room geometry passes RGB-D verification? Run this with the model/ROS Python:

```sh
python simulation/gazebo/probes/appearance_audit.py --stress PATH_TO_RECORDING [MORE_RECORDINGS...]
```

Only clean, completed twin-room recordings are supported. The probe opens
persisted camera measurements and the verifier's original
`T_targetcamera_sourcecamera`, **not** optimized map poses. It does not
rerun matching, change a graph, drive a rover, or write to the recording.

For each direction, sample source depth, back-project through source intrinsics,
transform into the other optical frame, project, and compare colors only on
in-bounds, mutually depth-consistent, adequately lit samples. Closer occluders,
missing depth, extreme brightness and off-screen regions cannot supply
evidence. Compute median log(R/G) and log(B/G) differences per spatial tile.
A directional paint-like disagreement must cover several rows and columns,
have coherent hue direction and agree in **both** projections. Sparse coverage
returns **insufficient**; **no_veto** means only that no broad disagreement was
detected. All numeric gates are emitted in the `policy` block.

- `stress_results` groups edges by **both capture times** falling in a labeled
  hold: different rooms for `alias_negative`, or shared viewing opportunity
  for a gallery hold. See corresponding frozen GT verdict totals before
  interpreting same-gallery pairs as correct. Edges spanning windows or
  captured during transit are excluded from these rows.
- `whole_retained_active_cross_rover` covers active accepted loop edges in the
  final store, **including transit**. Counts refer to frame pairs, not rooms or
  independent trials. The graph may contain checks after the terminal snapshot;
  frozen report and final store denominators are shown separately.
- `--stress` changes one camera in memory, one intervention at a time:
  identical-depth local recolor (central 25% width × 75% height), same patch
  with nearer 0.5 m depth, uniform brightness ×0.70, and global red-channel
  gain ×0.50. These synthetic counterexamples are **not** moving people or
  calibrated hardware simulations. Global white-balance drift can look like
  contradictory paint. Compare nonzero failures and abstentions as well as
  retained evidence; don't interpret labels on unscorable pairs as successes.

This is a shadow diagnostic with fixed heuristic thresholds, not a calibrated
probability or a production rejection rule. It will miss small letter changes,
struggle under color casts, and can leave enough false edges to misalign a whole
graph. Static repeated captures are correlated; performance on two simulated
suites cannot establish general reliability. A next-stage policy should model
camera white balance and require repeated disagreements on independent static
surfaces/viewpoints before downgrading a map hypothesis. Test it with measured
lighting changes and real occlusions before enabling automatic rejection.
