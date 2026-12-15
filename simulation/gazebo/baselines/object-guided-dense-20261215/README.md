# E14 · Dense refinement and moving lookalikes · 15 Dec 2026

**Offline development replays, not live acceptances.** Same contacts and payload ceilings as [E13](../object-guided-submaps-20261215/README.md), plus moving and counterfactual controls. No pooled budgets, transport overhead estimates or claims of equal compute. A measurement passes only if translation ≤10 cm **and** rotation ≤5° at that camera pair. RMSE is over all scored pairs for each street arm, not just passes.

## Indoor protocol

1. Rebuild E13 adaptive two-view submaps with a measured step ≥24 cm on each side. Freeze its first tracked selection under the small cap: direct later→later fit, ≥3/4 consistent fits, material check and persistent-track support. Reconstruct the sender's **admitted** packets by encoding and decoding in scheduler order; use the receiver's resident views. Count 4 B framing per submap and one 256 B reply when any sent. No new transfer, no retry after a veto. Terminal first debits both owners' visit directory and requires uniqueness against rivals in both DINO and material scores (9/337 eligible).
2. In each later camera, concatenate both depth clouds using the measured local step. Sample every fifth pixel in each axis, exclude depth boundaries and use 0.3–8 m. Robust point-to-plane ICP uses 12-neighbour PCA normals, Cauchy weights, normal balancing and reduced weight for repeated targets. Indoor voxel/radius/iterations: 6 cm/12 cm/6, 2.5 cm/5.5 cm/6. Require ≥80 matches and translation eigenvalue ratio ≥0.002. Hold out every fifth sample before fitting; require ≥60 check points per side, nondecreasing symmetric truncated nearest-neighbour score ≥0.10, change ≤12 cm and ≤5°. Unsupported update → keep seed, **not** abstain. These held-back points are not independent views.
3. At the resulting pose, project the later views both ways. With ≥12 supported tiles in a direction, flag a tile whose log-chromaticity offset differs from that direction's median by >0.48 in L2. **Local** veto: ≥2 flagged tiles in either direction. **Photo** veto: original E13 minimum multi-view depth/colour agreement <85%. **Combined** veto requires both. Photo here filters a fixed pick, unlike searching for the first photo-passing candidate.
4. Grade the later→later measurement after selection. Missing references for supporting views are not counted as successes. Entries below are **correct:wrong**, other cases abstain. Columns are ablations, not independent samples.

| Contacts | n | Seed or dense | Local | Photo | Combined | Sent / allowed B |
|---|---:|---:|---:|---:|---:|---:|
| Aria positives | 6 | 6:0 | 6:0 | 0:0 | 6:0 | 6,219,217 / 7,671,360 |
| Aria exact clones | 6 | 0:6 | 0:6 | 0:0 | 0:6 | 6,219,217 / 7,671,360 |
| Aria painted clones | 6 | 0:4 | 0:0 | 0:0 | 0:0 | 6,219,217 / 7,671,360 |
| Twin holds + turns | 8 | 0:0 | 0:0 | 0:0 | 0:0 | 0 / 6,975,564 |
| Twin moving | 4 | 0:2 | 0:0 | 0:0 | 0:0 | 1,166,478 / 3,487,751 |
| Shared gallery | 4 | 4:0 | 3:0 | 4:0 | 4:0 | 900,569 / 4,647,825 |
| Same whole drives | 4 | 4:0 | 3:0 | 4:0 | 4:0 | 900,569 / 3,487,751 |
| Terminal visit pairs | 337 | 5:3 | 5:0 | 5:0 | 5:0 | 22,040,289 / 210,236,770 |

- [Twin slices](twins.json), [moving control](moving-baseline.json) and [moving refinement](moving.json) use the **same four archived Gazebo drives**. Gallery and full-route picks coincide. Holds/turns lack motion. Moving uses 45 captures from 35–10 s before the exit checkpoint, measured steps on both owners. Two tracked picks (6906, 6905) are conditionally wrong by at least 2.90 and 2.35 m after refinement. The other two already abstain. Photo alone also rejects both; ICP alone does not.
- No exact per-frame truth survives there. For scoring only, bound camera distance to the logged exit centre by route guard + arrival tolerance + mount reach + 0.50 m/s × (absolute time gap + 0.30 s). Tighten via each retained camera, adding measured path length and √(kN) × consecutive translation RPE RMSE for k hops among N steps. Subtract both radii and estimated baseline length from checkpoint separation. This can only disprove a pose, conditional on the speed, timing and archive assumptions.
- [Aria control](alias-baseline.json) and [refinement](alias.json): six pairs in two rooms, rendered depth. Translate only receiver scoring poses by 9 m for clones. Painted variants additionally blend 45% BGR (25,65,240) into receiver pixels at local heights 1.10–1.55 m; refit RGB-D with depth, masks and proposal features fixed. Not new recordings. Exact clones have identical inputs to positives: the combined rule cannot separate them.
- [Terminal](terminal.json) counts all candidate pairs, not recall across ground-truth positives. Thresholds explored on known failures need independent validation.

## Kimera-Multi · ROMAN demonstration

Same 236 frames, VIO and nine correlated anchor measurements from one E13 proposal. Each alternative has **22,528,921 B** available. No LiDAR in matching. Match first, hash estimates, then score against the original camera reference.

- [Dense ICP](street.json), 1,313,848 B: cloud neighbourhoods within 4.5 m, depth <6 m, zlib sender points at 1 mm. Scales 16/40, 8/20, 4.5/10 cm (10/8/6 iterations). All updates supported internally, but local **25.38 cm / 5.80° → 34.38 cm / 6.28°**, both 0/9. [Plane diagnostics](planes.json) compare sidewalk consistency and an alternate reference convention; neither establishes calibration.
- [Uprights](upright.json), 13,414 B: robust circular footprints and regularized local yaw, 23.17 cm / 5.80°, 0/9. [Ground](ground.json), 485,085 B including uprights: high-pass grayscale orthotiles at 2 cm, ±28 cm normalized correlation. Vote = componentwise median of ≥3 positive distinct peaks in receiver coordinates. Uncorrected vote: 20.42 cm / 5.80°, 0/9.
- **Orientation sensitivity, not a validated extrinsic fix:** estimate constant tilt from each owner's first 15 frames (`_level`); `_shared` uses one mean rotation. Shared-tilt vote: 9.34 cm / 1.91°, 7/9. Excluding votes sharing either anchor: 9.72 cm / 1.91°, 7/9. Requiring >10 m separation on both sides: 12.75 cm / 1.91°, 4/9. Exclusion applies to the texture shift only; the graph and tilt still share data. No independent sub-10 cm claim.

- [Regular spacing](spacing.json), 1,130,429 B: transmit all 19 sender tiles selected at ≥5 m spacing, not just the 16 with a receiver sidewalk patch within 2.5 m of the projection. Uncorrected vote: 21.53 cm / 5.80°, 0/9. Shared tilt: 11.33 cm / 1.91°, 4/9; excluding nearby texture votes: 12.10 cm / 1.91°, 3/9. The sub-10 cm result does not survive this sampling change.

## Reproduction

From the repository root, verify [summary](summary.json) without private captures:

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-dense-20261215
shasum -a 256 -c "$B/sources.sha256"
python "$P/summarize_dense.py" "$B"
```

For fresh replay follow [E12 preparation](../object-guided-duo-20261215/README.md) and E13 dependencies (including NumPy, SciPy and OpenCV). Keep sibling E12/E13 reports present for budgets and anchor checks. `E10_DATA` contains prepared Aria rooms, `TWINS` the Gazebo runtime with drives and `archived-recordings`, `TERMINAL_WIDE` the prepared E11 visits and `E12_K/dense` the E12 ROMAN adapter output (`--count 118`). Set `OUT` to a new empty directory. No raw captures, model weights or feature caches included.

```sh
export PYTHONPATH="$P:simulation/gazebo:crossmaps_dino_experimental:crossmaps_dino_experimental/tests:${PYTHONPATH:-}"
python -m unittest test_dense_alias test_dense_twins test_dense_geometry test_dense_ground
python "$P/dense_alias.py" "$E10_DATA" "$OUT/alias-baseline.json"
python "$P/dense_twins.py" "$TWINS" "$OUT/moving-baseline.json"
python "$P/dense_indoor.py" alias "$E10_DATA" "$OUT/alias.json"
python "$P/dense_indoor.py" twins "$TWINS" "$OUT/twins.json"
python "$P/dense_indoor.py" moving "$TWINS" "$OUT/moving.json"
python "$P/dense_terminal.py" "$TERMINAL_WIDE" "$OUT/terminal.json"
python "$P/dense_street.py" "$E12_K/dense" "$OUT/street.json"
python "$P/dense_reference.py" "$E12_K/dense" "$OUT/planes.json" --street "$OUT/street.json"
python "$P/dense_upright.py" "$E12_K/dense" "$OUT/upright.json"
python "$P/dense_ground.py" "$E12_K/dense" "$OUT/ground.json"
python "$P/dense_spacing.py" "$E12_K/dense" "$OUT/spacing.json"
python "$P/summarize_dense.py" "$OUT" --save
```
