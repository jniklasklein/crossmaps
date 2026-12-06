# Cross-rover links without flattening objects: maze replay

Each cell counts **distinct physical objects** correctly linked out of 48 jointly visible objects on that run. Objects recur across recordings; do not add the columns and describe them as distinct objects. Parent precision, the correctness of an actual patch correspondence, and recovery against all visible objects are separate metrics.

| Policy | Nov 27 · 120 captures | Nov 28 control · 123 | Nov 28 repeat · 115 |
|---|---:|---:|---:|
| Existing pooled matcher | 0 | 2 | 2 |
| Match corroborated raw parts instead of pooling | 0 | 2 | 1 |
| Preserve pooled links; add archived-appearance part links at free endpoints | 0 | 2 | 2 |
| Original graph + repeatedly observed unassigned parts, one *existing* parent required | 1 | 4 | 2 |
| Exploratory layered policy below | **1** | **4** | **3** |

The new objects were **reservoir 0** in the first recording, the **toolbox and lamp** in the second, and the **toolbox** in the third. No baseline object was lost in the layered comparison. The developmental run also retained a structural link, not counted as an object. Across all 358 successive capture prefixes the layered graph contained no different-object or unscorable active parent link, and no active link triggered the descriptive mixed-witness flag (a second modeled object gets ≥20% of the labeled points at either endpoint). This doesn't imply pixel-perfect masks; the oracle sees sparse modeled surfaces only.

## What the alternatives actually tested

1. Retain the baseline's **effective**, currently compatible links. No historic decision is resurrected. Do not conflate preserving an existing decision with independently verifying it: this policy would inherit a bad active baseline link if one existed.
2. Compare raw source-private segments under their parent using reciprocal measured geometry and estimated poses. Appearance is the equally weighted cosine of two cues: stored DINO memory and unique DINO patches from **this observation's measured pixels**. Require independent evidence / reciprocal preference. A good match can be shown as a **part correspondence** while its parent entities stay separate. Never use ground-truth poses to establish contact.
3. Try unassigned segments that reappear individually: same raw segment and feature space, changing viewpoint, consistent 3-D support and DINO; ambiguous overlapping local tracks abstain. A provisional part identity cannot overwrite a real local ID. Allow an additional cross-rover link only when *exactly one* endpoint is temporary, the other is an established entity, and neither endpoint is already used. Re-evaluate without altering previous recordings, local maps or segment IDs.

The safeguards matter. Giving *both* rovers' unassigned segments unrestricted eligibility added a wrong **book 1_3 ↔ book 1_4** match on the third recording. Capture-local DINO improved the toolbox match but also lost the motor on the control if substituted everywhere. Neither higher appearance similarity nor a more liberal merge rule alone was a reliable improvement.

**Evidence and limits.** The fixed-parent and anchor methods were frozen before the two replications; the feature/eligibility ablations were also defined before scoring them. The final combined ordering was chosen **after** inspecting the ablation results; none of these runs is an unseen validation of that combined policy. Receipts and sensor arrays are original, but prefix replays reuse a fixed estimated pose solution that can include later corrections. They measure graph eligibility, not real-time latency or what the historical dashboard literally displayed. All three runs use the same maze. Test on a new route and deliberately adjacent identical instances before enabling automatic replacement of live identities.

## Inspect or reproduce

- [All four fixed-parent methods](README.md) · [contact points on the two disputed tank candidates](contact-audit.md) · [separate patch correspondences](../patch-correspondences.md) · [counterfactual map alignment offsets](../part-link-alignment-stress.md)
- Full combined results, including active and pending edge classes and witness point votes: [Nov 27](layered-20261127-140316-40803.json), [control](layered-20261128-165411-52512.json), [repeat](layered-20261128-170245-54430.json). Full feature/temporary endpoint ablations: [Nov 27](extensions-20261127-140316-40803.json), [control](extensions-20261128-165411-52512.json), [repeat](extensions-20261128-170245-54430.json).

```sh
python simulation/gazebo/probes/replay_part_extensions.py simulation/gazebo/.runtime/20261128-170245-54430
python simulation/gazebo/probes/replay_layered_parts.py simulation/gazebo/.runtime/20261128-170245-54430 --prefix
```

The second command reconstructs legacy capture-local DINO from recorded RGB using the installed model weights, without downloading weights. New simulation runs use the existing feature pass to save a bounded optional vector per part; the live mapper's DINO space and physical-rover config are unchanged. At route completion the dashboard's two new disclosures show the separate-part replay scores and reviewable part pairs. The layered row requires native capture descriptors in dashboard mode. No experimental link in that panel changes the live map.

**Recording-format check:** on the 115-capture run we reconstructed all 1,432 eligible native part vectors from saved RGB and measured supports, quantized to the recording's float16 format, and called the dashboard scorer on an in-memory copy. It again reported 2/48 pooled versus 3/48 layered, no wrong or flagged mixed links, and three reviewable repeated part correspondences. The original recording remains unchanged.
