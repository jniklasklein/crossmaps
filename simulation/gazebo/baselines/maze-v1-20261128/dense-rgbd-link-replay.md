# Reversible dense RGB-D identity links: locked maze replay

Question: can both rovers identify the same independently labelled furnishing
without requiring that the original local entity stream already promoted its
parts? This is an offline, fixed-geometry experiment, not a live deployment.

Use independently registered, multiscale masks from the RGB and measured depth
in each retained capture. Project the measured samples with the **estimated**
optimized capture pose. Build per-source tracks from reciprocal surface
coverage, robust size, colour and occlusion, allowing at most one mask per
track per capture. Cross-rover matches require two supporting pairs reusing
neither capture, motion on at least one side, agreement better than competing
distinct candidates, and positive foreground evidence on each side. Explicit
co-visible masks and close reciprocal surface support suppress duplicates
without a transitive union. Keep the actual part witnesses; weak alternatives
remain provisional. The matching layer never sees object names, oracle poses
or Gazebo geometry. DINO/CLIP are not required by this particular arm.

The Nov 27 capture was development. The two Nov 28 captures are **repeats
of the same maze**, evaluated after freezing the matcher (SHA256
`2612b0186a75dcbe193c1992c883e5c92493edb67c669e23ccd354e130a3658f`).
These are not unseen buildings. All denominators below are the original 48
jointly visible furnishings. Thresholds were not retuned on the repeats.

| Confirmed results | Nov 27 dev (120) | Nov 28 repeat (123) | Nov 28 repeat (115) |
|---|---:|---:|---:|
| Distinct correct shared objects, selected witnesses | 42 (87.5%) | 44 (91.7%) | 36 (75.0%) |
| At least one clean witness link | 40 | 43 | 34 |
| At least one IoU ≥0.5 witness mask per rover | 32 | 34 | 30 |
| Correct-majority target on both **whole source tracks** | 42 | 43 | 34 |
| Whole tracks also free of measured neighbour spill | 35 | 34 | 27 |
| Emitted links | 82 | 86 | 77 |
| Duplicate links to already-counted correct objects | 25 | 25 | 23 |
| Generic structure / unscored / different known targets | 9 / 6 / 0 | 11 / 6 / 0 | 15 / 3 / 0 |
| Distinct correct objects / all emitted links | 51.2% | 51.2% | 46.8% |

The 80% target is reached on average for **distinct confirmed
correspondences**, not uniformly per run and not for accurate full masks,
unique unfragmented scene-graph nodes or whole-track purity. Across the two
repeat runs, 80 of 96 target-run opportunities (83.3%) had at least one
correct confirmed link. Zero dissimilar-object *selected confirmed pairs*
does not mean zero local contamination. Two confirmed links in the final
repeat had a source track with differing known object majorities across
captures; 12/15/16 links had at least one mask with a ≥10% second-object
contribution (also ≥6 sampled points). The complete-track test counts only
targets for which at least one confirmed pair passes both endpoint checks.
These correspondences are reversible evidence, not permission to union masks.

![Retained camera crops from the two rovers: two adjacent books stay separate, while two matched toolbox details still produce duplicate IDs.](dense-shared-evidence.jpg)

The outlines are the predicted masks, not truth labels. Each row shows two
co-visible confirmed links, coloured consistently across the two rovers. On
top they correspond to two separate books (book_0_4 and book_0_3); below they
correspond to two details of **one** toolbox. Both toolbox comparisons are
correct, but counting the two links as two physical objects would be wrong.

Including the unconfirmed review pool gives 46/47/42 distinct targets but
369/355/304 links, with 0/4/2 wrong known-object matches respectively. These
are **not** accepted recoveries. Full mask IoU is with the **visible** instance
pixels, not hidden 3D volume. Distinct-event precision cannot be replaced by
the ratio of correct to explicitly wrong object pairs while ignoring duplicates,
unscored predictions and structures.

## What if the inter-rover registration itself is wrong?

The frozen object matcher alone can still confirm a lookalike after a bad
registration. A separate post-route guard asks whether independent scene
pixels support the *supplied* transform before using confirmed object or
structural links. It does not estimate a correction. Image thumbnail retrieval
and reciprocal SIFT descriptor matches do not use the estimated translation
or any entity labels. Estimate the dominant spatially distributed displacement
cluster from measured depth; reject when its median 3D residual exceeds
13 cm. Also require bidirectional agreement in depth **and** colour on a
fixed gradient-rich pixel lattice outside the feature endpoints. Require
distinct captures, at least 35 cm of viewpoint separation on **either** rover,
at least two supporting pairs, and ≥60% passing. Sparse/textureless overlap,
inconsistent evidence or insufficient motion cause abstention, not a forced
merge. The guard checks registration; it cannot certify semantic identity.

With the unmodified estimated transforms the checker passed 4/4, 2/3 and
3/5 disjoint capture pairs on the three trials. Median 3D residuals were
2.1, 2.7 and 1.9 cm. Shifting all estimated Rover B observations and poses
together by +0.4 m, +2 m, or +20 m along X gave **zero supporting pairs in
all nine counterfactuals**. Nominal object and floor support is not trimmed;
under a veto the experiment should downgrade the whole derived scene to
review-only. This is not a guarantee against identical rooms, rotation
errors or moving crowds; it has only been tested here with translations on
the three recorded routes. SIFT may also contribute upstream: the evidence
is independent of entity votes, not an independent physical sensor.

## Reproduce

Run from the repository root, with the project's ROS Python environment,
its NumPy and OpenCV-contrib, and the original retained simulator capture
and evidence folder. Change the run slug for each row. No ROS processes,
new driving, recording slots, API keys or network access are required.
Only disposable caches and the three specified JSON outputs are written.

```sh
slug=20261127-140316-40803
run="simulation/gazebo/.runtime/$slug"
cache=/private/tmp/crossmaps-dense-observations-v1
python simulation/gazebo/probes/replay_dense_observations.py "$run" --cache "$cache"
python simulation/gazebo/probes/replay_dense_links.py "$run" --cache-root "$cache" --out "/private/tmp/dense-$slug.json"
python simulation/gazebo/probes/score_dense_links.py "$run" --cache-root "$cache" --predictions "/private/tmp/dense-$slug.json" --output "/private/tmp/score-$slug.json"
python simulation/gazebo/probes/audit_dense_track_purity.py "$run" --cache-root "$cache" --predictions "/private/tmp/dense-$slug.json" --output "/private/tmp/tracks-$slug.json"
# Visual illustration: development recording only
python simulation/gazebo/probes/render_dense_link_witnesses.py "$run" --cache-root "$cache" --predictions "/private/tmp/dense-$slug.json" --score "/private/tmp/score-$slug.json" --out "/private/tmp/shared-witnesses-$slug.jpg"
python simulation/gazebo/probes/dense_registration_gate.py "$run" --shifts 0 0.4 2 20 --output "/private/tmp/registration-$slug.json"
```

The independent scorer only loads truth after submission of prediction
IDs and witnesses. To deploy, first bound the live track and matching budget,
replay causal alignment changes, reset/deactivate affected links when the pose
graph revises, and validate on held-out routes/worlds and real sensor data.
