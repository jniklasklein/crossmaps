# Which measured pixels actually corroborated each instance?

The part matcher gates each original, source-owned surface pair on reciprocal contact within **6 cm** in the *estimated* map. This independent audit reconstructs exactly those points (3 cm voxels, at most 112 points per observed surface) for the two capture pairs that triggered each two-sided decision. It verifies the recorded counts before looking at any Gazebo labels. Each point is labeled in its **own camera and capture time**; off-grid, occluded or uncertain boundary points stay unknown. These are correlated point votes, not independent samples or dense mask IoU.

| Frozen recording | Decision | Correctly labeled contact points / all contacts in the two confirming pairs | Other labels |
|---|---|---:|---:|
| Nov 27 | No accepted part link | — | — |
| Nov 28 control | Electric motor | 202 / 205 | 0; 3 unknown |
| Nov 28 control | Watering can | 221 / 225 | 0; 4 unknown |
| Nov 28 held-out | Electric motor | 235 / 240 | 0; 5 unknown |
| Nov 28 held-out | Architectural backdrop | 166 / 166 structure | No object recovered. The oracle does not name individual walls. |

**Why was the held-out crate downgraded from active in the pooled baseline to proposed in the part-only experiment?** The two corresponding segment tracks had 20 candidate capture pairs. Seventeen pairs had the same dominant crate label on both raw surfaces; three were unscorable. Fifty combinations of those 20 satisfied two-sided viewpoint independence. After filtering for stronger appearance and reciprocal metric support, only five capture pairs survived, all using the same capture (sequence 511) on one rover. Other viewpoints had DINO cosine around 0.77–0.79 on the archived descriptor. There was no second independent strong observation. Good geometric overlap alone does not invalidate that caution; it motivates testing descriptors for the actual visible part.

**Why not merge the parents whenever their part measurements are correct?** On the held-out pump-gallery proposals, all 10 fine-contact capture pairs for `b84dbcac390be9c0955c` touched reservoir 1 on **both** sides (no other classified instance in the contacting footprint). Yet one parent predominantly represents neighboring reservoir 0. Another single-pair proposal, `bddfb875932716fea475`, marked the control panel on both sides (81/84 and 34/36 classified contacts), although its second parent predominantly represents reservoir 2. The same part is visible; the parent assignments are mixed. A nonbinding part-to-part correspondence conveys more accurate information than automatically unifying those parents. Inspect either by adding `--inspect-id LINK_ID` to the command below.

To reproduce the contact counts from the exact retained source data without changing recordings:

```sh
python simulation/gazebo/probes/score_part_contacts.py \
  simulation/gazebo/.runtime/20261127-140316-40803 \
  simulation/gazebo/.runtime/20261128-165411-52512 \
  simulation/gazebo/.runtime/20261128-170245-54430
```
