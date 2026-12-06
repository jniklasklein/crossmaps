# Shared measured patch ≠ shared parent identity

The experiment emits source-scoped raw-part edges, **not parent merges**. An edge can be removed and re-evaluated without changing a local segment, entity, transform, scene graph or existing recording. It represents the hypothesis *“these measured pieces correspond”*, not *“all points of both parent objects have the same identity.”* It is a replay-only review layer.

| Maze recording | Repeated supported patch: same modeled object / structure / different or unknown | Tentative patch: same modeled object / structure / different / unknown |
| --- | --- | --- |
| Nov 27, 120 frames | 0 / 1 / 0 | 3 / 3 / 0 / 1 |
| Nov 28 control, 123 frames | 2 / 0 / 0 | 3 / 5 / 0 / 0 |
| Nov 28 repeat, 115 frames | **2 / 1 / 0** | 3 / 5 / 0 / 0 |

**The 115-frame toolbox is the useful extra result.** Raw segments 94 and 112 yielded two disjoint, spatially stable capture pairs. Gazebo assigns the actual matching points on all four captures to the toolbox. Under the *true* capture poses the median residual of the point correspondences selected using the *estimated* poses was **1.41 cm and 1.19 cm**, with 90th-percentile error **2.81 cm in both pairs**. Neither the pooled baseline nor the frozen strict part matcher had grouped the two parents. We can expose that evidence without auto-merging those parents. The other supported modeled objects were the motor and watering can in the control and the motor in the final run; their parents were already grouped. These four modeled certificates cover three unique physical objects in the same repeating map, nowhere near enough evidence to claim general precision.

One supported structural patch in the final run still had a **13.69 cm median** error in one contributing pair despite both ends being tagged structure. There is no instance GT distinguishing each wall face within the background class. Also, the sparse part correspondence and the *whole segment* are not interchangeable: both control motor captures matched the motor on the overlapping patch, but independent majority labels for the complete contributing segments were not consistently classifiable.

[View the four toolbox witness images](toolbox-part-contact.jpg). Yellow dots show the **actual reciprocal contact points** from the two measured capture pairs, not a segmentation mask. In order: B348 ↔ A313 and B333 ↔ A360. To regenerate into a new file: `python simulation/gazebo/probes/render_patch_edge.py simulation/gazebo/.runtime/20261128-170245-54430 94 112 /tmp/toolbox-part-contact.jpg`.

## Procedure and limitations

- Restart the nominal frozen part matcher from an empty cross-rover graph and keep its existing bounded raw evidence (up to 48 witnesses per parent pair). Group candidate witnesses by descriptor space and both (source-scoped parent, raw-segment) endpoints. Score relative to a competing raw part, not a competing union of entity points: both raw endpoints must rank each other first by strongest witness score with a gap of 0.04 or more.
- For a **supported** edge, require two disjoint capture pairs with the same two raw-part IDs, at least one geometrically and visually distinct source viewpoint, matched patch centers within 12 cm, DINO ≥ 0.80, at least 8 reciprocal within-6-cm samples each, ≥25% coverage on both sides, ≤4.2 cm median residual and ≥4 cm minor patch span. These criteria and cutoffs were specified before classifying the new edge outputs. All remaining raw-part edges are tentative, including competing matches. The default top 48 are a bounded returned subset, not an exhaustive nearest-neighbor search over every possible alternative. Several candidates may share a parent; **neither state** activates a parent link.
- Independently reconstruct the exact estimator-selected contacting points on both sides. At each original capture/time, classify these points and the full two archived segments separately with the ordinary depth-checked SDF instance oracle. Use ≥70% majority of known votes, ≥6 known and ≥50% known support. To call a supported part edge same-object, all certificate views must independently give the same modeled label. An unknown view is not a correct match. Only one illustrative best capture pair is scored per tentative edge if no repeated certificate exists.
- Pose residuals use the same nearest-point assignments selected under the estimated poses; we do **not** re-optimize them using ground truth. Descriptive geometric corroboration requires median ≤10 cm and p90 ≤15 cm in *each* pair: all four supported modeled edges passed; only one of the two structural edges passed. Gazebo has object instance labels, not named subpart labels: repeated overlap on the same object corroborates a patch correspondence, not a part ontology.
- The original parent-arm outcomes were already known when this additional hypothesis was designed. These repeated runs are exploratory same-layout evaluations, not an independent test set. No field inference uses simulator labels, and no underlying data were mutated.

[Full per-edge certificates, status, residuals and GT labels](patch-correspondences.json). Reproduce:

```sh
python simulation/gazebo/probes/replay_patch_edges.py \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430
```
