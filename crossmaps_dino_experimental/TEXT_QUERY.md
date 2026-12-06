# Text search in the collaborative dashboard

Enter a short phrase such as `watering can`. Choose a rover camera or the shared map, then **Heatmap** or **Entities only**. Results are explicit snapshots; querying does not assign IDs, confirm links, change robot poses or send a robot anywhere.

| Source | Heatmap | Entities only |
| --- | --- | --- |
| Camera | Compare the text with 15 overlapping square image crops in the selected retained RGB image. The color is interpolated between crop centers. This is coarse regional similarity, **not** a pixel mask or an object detector. | Compare the text with that capture's stored segment CLIP descriptions, grouped by visible, positively owned entity. Only measured, unambiguous pixels are colored. Ranked shared aliases are grouped; raw local IDs remain available. |
| Shared map | Color observed 3-D surface samples that have a matching CLIP descriptor and a confirmed world pose. Unobserved space and unaligned rovers do not receive extrapolated scores. | Rank measured entity hypotheses using capture-balanced CLIP evidence; shared IDs and still-local source IDs remain distinct. |

Scores are cosine similarities, **not probabilities**. The same fixed color interval (0–0.4; values outside it saturate) is used across queries; a weak heatmap is not automatically stretched to look like a strong match. Raw scores are also returned. The standalone mapper has confidence-weighted voxel querying, but this collaborative feature does **not** apply its confidence scale: mask ownership and map alignment decide what can be shown, not what a query means. Existing CLIP feature-view colors are not a text query.

Camera queries use the latest retained capture of that robot's current session, which need not be its most recent preview. Camera results from a live run more than 30 seconds old are not served. A replay explicitly labels a recording instead of claiming freshness. Old recordings without the exact owner raster use only depth-validated sparse ownership, not an invented dense segmentation. A visible object with no stored CLIP vector or no reliable measured owner cannot appear in an entity ranking.

The live query shares the mapper's CLIP model. A read-only replay lazily loads its **exact** packaged model/weights from the local cache; it does not download weights or substitute a different model. A feature signature mismatch, synthetic demo, missing model, or concurrent reset produces an unavailable result, not a misleading overlay. Search stores no text history or extra on-disk maps.

**Reproduce the camera sanity check** from the root on a completed atrium-return recording, in the simulator's Python environment:

```sh
python3 simulation/gazebo/probes/check_clip_query_rank.py simulation/gazebo/.runtime/20261130-112831-46640
```

This check chooses both rovers' retained captures nearest the midpoint of each atrium visit *before* evaluating three fixed phrases. The ranking uses source-local CLIP descriptors, not Gazebo labels; only the grader sees the latter. A missing visibly owned object counts as a miss. This small targeted check does not measure general language-search accuracy.

Nov 30 result: 8/12 correct at rank 1 and 10/12 within the first three. The watering can and crate each ranked first in all four views. For “terracotta pot” the best independently identified pot ranked 2nd, 8th, 4th and 3rd. The prompt denotes a class, not an instruction to distinguish three look-alike neighboring physical instances. These are midpoint captures, not the first image after returning.
