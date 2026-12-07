# New two-rover evaluation inputs

These are two **new simulator sensor recordings**, not two crops of an earlier drive. Each Gazebo instance started the static maze at a different pair of rover poses, ran a scripted approach with a turn, delivered 24 synchronized pairs at 3 Hz, and stopped. The runs used different isolated transport partitions. This is a trajectory holdout in the **same room**, not an unseen-environment benchmark. Starts and all motion commands were fixed before measuring new identity results. The following two fixture ZIPs contain 96 captures in total and do not occupy managed recording slots.

| Route | Local fixture under `simulation/gazebo/.runtime/warp-fixtures/` | ZIP SHA-256 |
|---|---|---|
| Development: curved approach | `redesign-approach-20261207.zip` | `970ea1165ab40f1001fcfc879f631ab117738d9a418cf6e1961a03fd8ab4ee4d` |
| Holdout: oblique starts, sharper reversal | `redesign-oblique-20261207.zip` | `97e371f9ec45597567860d504f17a37423a875e70a7735c964a723782fee6836` |

On the curved approach the camera optical centers traveled **0.47/0.48 m** (A/B) and both swept about **26°** in yaw. On the oblique holdout they traveled **0.55/0.56 m** and swept **35°**. These distances sum consecutive planar camera movements; the angular range uses the projected optical forward axis in independent Gazebo poses (evaluator only).

Both use the same scene asset as the detailed maze's Nov 30 configuration; **only the simulation world and static config are reused**, not stored mapping decisions, features, poses or IDs. Source inputs are the native color camera, registered metric depth, actual calibration and optical pose from wheel odometry; on the first frame both rovers have independent local origin XY = (0.066, 0) m including the camera offset. Gazebo world poses and separate stride-4 depth-checked instance rasters are reserved for the evaluator. Each cold control runs all three native models: EfficientSAM, DINO and MobileCLIP2-S2. The control evidence includes retained and nonretained observations; the shared score uses only the mapper's normally retained evidence. `control.json` reports both routes; per-frame raw sensor, model outputs and exact retained IDs are available in the local replay work directories. Bounded scratch and fixture files are outside map discovery; no historical recording was removed or modified.

To reproduce the **exact** observed runs, extract each of the two ZIPs, not an old map or the earlier atrium clip. Substitute an unmodified maze fleet profile with the **matching SHA-256** in `control.json` if the reference profile isn't installed at this path. Use the existing ROS/perception Python environment on the Mac (MPS; no model download).

```sh
scratch=$(mktemp -d)
sim=simulation/gazebo
probes=$sim/probes
config=$sim/.runtime/20261130-133838-55392/coordinator-config.json
for profile in approach oblique; do
  frames="$scratch/$profile"
  stock="$scratch/$profile-stock"
  mkdir "$frames" "$stock" || exit 1
  unzip -q "$sim/.runtime/warp-fixtures/redesign-$profile-20261207.zip" -d "$frames" || exit 1
  python "$probes/replay_preassignment_dense.py" record "$frames" "$stock" --config "$config" || exit 1
  python "$probes/preassign_shared.py" "$frames" "$stock/control/shared_inputs" --config "$config" --output "$stock/shared.json" || exit 1
done
python "$probes/score_redesign_control.py" \
  --route "$scratch/approach" "$scratch/approach-stock" "$sim/.runtime/warp-fixtures/redesign-approach-20261207.zip" \
  --route "$scratch/oblique" "$scratch/oblique-stock" "$sim/.runtime/warp-fixtures/redesign-oblique-20261207.zip" \
  --output "$scratch/control.json"
```

For **another** live capture of either route rather than an identical-input comparison:

```sh
python "$probes/record_warp_clip.py" --profile redesign-oblique --frames 24 \
  --world "$sim/.runtime/20261130-133838-55392/world/crossmaps_lab.sdf" --out "$scratch/new-oblique"
```

The Gazebo server and capture helper use a unique partition, local transport, no dashboard and no physical rover. Elapsed local times include all synchronized processing calls and exclude loading, data capture and recording/encoding of replay artifacts. Some unrelated apps and the existing desktop simulation/coordinator were running on the Mac: report the actual distributions, not guaranteed two-stream throughput or isolated hardware latency.

## Separate-room transfer

After freezing the contrast policy, a **third independent capture** started both rovers in front of the Pump Gallery, not the atrium. Its three reservoir assemblies (each tank and its own lid, valve and bands), control panel, handwheel, electric motor and toolbox already have physical-instance definitions in the unchanged simulator SDF. All seven have depth-consistent labeled pixels on both rovers. No prop was moved or labeled after seeing predictions. The 14 paired captures (28 single-camera inputs) constitute a short approach and turn, not a second building or a test of long-term revisits.

The local fixture is `redesign-pump-20261207.zip` in the same fixture folder, SHA-256 `70f71bcabf73f43675cfcc670ced1ed040e93e3d18a8d04f31b7bb6a67055944`. Its immutable manifest's older generic `mode` string mentions the atrium; its `route_profile: redesign-pump`, starts, world, captured images and separately labeled objects identify the actual Pump Gallery. The capture writer now also includes the correct room in that descriptive string. To regenerate different footage, use the capture command above with `--profile redesign-pump --frames 14`. For an exact replay, extract that ZIP as `$scratch/pump` and run the same `record` and `preassign_shared.py` commands to produce `$scratch/pump-stock` and its `shared.json`, then:

```sh
python "$probes/replay_contrast_witness.py" "$scratch/pump" "$scratch/pump-stock" \
  "$scratch/pump-contrast" --config "$config" --stock-shared "$scratch/pump-stock/shared.json" --measure-paint
python "$probes/score_pump_transfer.py" "$scratch/pump" "$scratch/pump-stock" "$scratch/pump-contrast" \
  "$sim/.runtime/warp-fixtures/redesign-pump-20261207.zip" "$scratch/pump-transfer.json"
```

The [transfer result](pump-transfer.json) uses the **same local purity/identity tests as the atrium** on the three reservoirs instead of against a meaningless zero-visible-pots denominator. The strict whole-scene shared-ID score and production backend are unchanged. The new policy increased clean local object-views **107→122 of 239**, and repeatably separate adjacent tank-pairs **0→2 of 75** while minority vessel pixels remained **358/89,707**. Consecutive same-clean views rose 83→91/219; clean-to-clean switches rose 0→3. Both arms retained the same eight keyframes and correctly shared **3/9** objects (floor, back wall, toolbox), with six insufficiently evidenced groups. This independently reproduces the local benefit, not a collaborative recall gain.
