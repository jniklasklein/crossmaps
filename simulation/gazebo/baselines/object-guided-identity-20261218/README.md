# E36 · Reversible object IDs after camera alignment

18 December 2026 · H50 · Development replay on the [E34](../object-guided-assignment-20261217/README.md) decisions. [Machine-readable report](scores.json).

Do repeated observations give the same physical object a shared ID more often, without merging neighbours? **Mixed.** Against accepting a single ranked correspondence, we get more repeatedly supported object–drive cases (20 vs 14) but fewer covered even once (25 vs 46). Relative to requiring two directly verified pairs, local memory adds 10 cases and 6 repeated cases. Repeats improve on all five drives vs two checks alone (+2, +1, +1, +1, +1); these are correlated repeats of one layout, not independent samples of new environments.

## What was held fixed

Replay the sealed camera decisions, component placement, and purchases for six arms: greedy, Hungarian, graph-consistent (N, HG, GC) and each with deferral (B, HD, GD). Verify input hashes and reconstruct the original ranked correspondences. No changes to camera registration, matching policy, or labels. **This is centralized, retrospective identity inference** on final map poses with both agents' local points and visual descriptors. The camera decision log inherited a 128 KiB per-release directed-peer credit. Access to both memories and extra part tests was not charged. This is not a live, causal or equal-bandwidth identity benchmark. No recovered ID feeds back into camera alignment.

[Method](../../../../crossmaps_dino_experimental/collab_identity36.py) · [replay](../../probes/identity_replay36.py) · [scoring](../../probes/identity_score36.py). The shared handle is scoped to a recording. Equal strings in different runs are not an association. No ID is assigned to an auxiliary mask. A check must participate in a corroborated camera proof; the earlier camera pair waits for its partner. Only observations attached to retained links are members.

- **control**: one pre-fit ranked assignment suffices to propose a link; enforce agent exclusivity. This deliberately permissive comparator is not the previous inspector trace, which emitted no shared IDs.
- **seeded**: two reciprocal geometric witnesses, at least one an original assignment.
- **entities** (Two checks): allow any part pair to qualify on the already corroborated camera pairs. Within each view require native quality ≥0.30, six samples each way and 25% symmetric coverage at 6 cm. DINO ≥0.80, CLIP ≥0.50 if present; for DINO ≥0.70 but <0.80 require 40% coverage and CLIP ≥0.80. Use cosine image features only. Rank by 0.65 × minimum coverage + 0.35 × DINO; require mutual best with ≥0.06 margin over eligible alternatives. Require both cameras to move ≥12 cm or rotate ≥6° and within-track consistency (DINO ≥0.70 and 25% at 12 cm). This motion test does not check image change.
- **unilateral**: rejected variant adding a locally co-grouped child after repeated contact. This mixed the crate and terracotta pot 0 in drive 46640. All other persistent variants require cross-agent links. Merge two unique compatible component partners only with co-grouping on at least two agents, DINO ≥0.80 and repeated contact within 6 cm on at least one. Named conflicting owners veto. Rebuild on revised evidence; keep the oldest surviving core, retaining an alias on composition.
- **memory** (+ Stored views): for an unclaimed reciprocal pair on a corroborated check, test up to three other moved captures per local track, released by query time. Require the same appearance, continuity, overlap and competitor margin. The first implementation let earlier fallback links displace three GC links. The final pass only adds IDs for tracks unused by the primary pass; the compact report asserts exact retention. This correction, the local-child rejection and the chair inspection used development data.

## Results · graph-consistent, no deferral

| Rule | Maze IDs | Agree / mixed / unknown | Shared / 240 | Repeated | Fragmented | Views / 3403 | Replica agree / mixed / unknown |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 131 | 63 / 0 / 68 | 46 | 14 | 18 | 222 | 182 / 19 / 40 |
| entities | 45 | 21 / 0 / 24 | 15 | 14 | 2 | 130 | 190 / 9 / 17 |
| memory | 63 | 32 / 0 / 31 | 25 | 20 | 2 | 164 | 207 / 10 / 21 |
| seeded | 15 | 8 / 0 / 7 | 7 | 7 | 1 | 66 | 148 / 8 / 11 |
| unilateral | 45 | 20 / 1 / 24 | 14 | 13 | 2 | 115 | 190 / 11 / 15 |

The two agreement columns grade IDs, including structural surfaces. Replica has semantic classes only. For maze names use independent rendered instance labels (E32 hashes). Any different known names in an ID are a conflict; one name supported by at least two agents is agreement, else unknown. In memory, 214/463 maze members lack labels and 23/32 agreeing IDs have all members known. **Zero known conflicts is not perfect precision.**

Count one object per drive if jointly visible (≥8 pixels and ≥0.075% per view). Require ≥8 interior samples and ≥80% of all supporting pixels with one nonzero label. A shared case needs a single agreeing ID observed by both; repeated requires two labeled views on each. Fragmented means multiple IDs represented one name, not necessarily simultaneously. Coverage excludes architecture (separately 5/90 shared and repeated). Among assigned names, 0/91 adjacent and 0/36 interrupted transitions had disjoint ID sets; misses and unknown observations limit that result. The crate earned repeated IDs on five drives and the watering can on two. The terracotta pots were not recovered. Eight twins lack alignment and therefore cannot independently test the identity gate.

Aria has no instance labels here. In Room 0 GC, B:P55 belongs to S37c215b5fe14 with B:P22, C:P18, A:P17 and A:P2. Replaying IdentityMemory.snapshot(through=n) at each proof release with final poses gives B↔C at 26, A at 160 and the second part pair at 170. The broader trace contains other hypotheses. This is a visual case study, not a scored correct chair.

## Reproduce

From repository root, with the original sealed E28/E32/E33/E34 inputs, local maze recordings and Replica archives. Keep the output directory new. The score audit binds the prediction inventory before reading labels.

```sh
export PYTHONPATH="simulation/gazebo/probes:simulation/gazebo:crossmaps_dino_experimental:$PYTHONPATH"
python -m identity_replay36 "$INDOOR" "$GROUPS" "$E33" "$E34" "$E36" --workers 4
python -m identity_score36 seal "$INDOOR" "$GROUPS" "$E33" "$E34" "$E36"
python -m identity_score36 score "$INDOOR" "$GROUPS" "$E33" "$E34" "$E36" --archives "$ARCHIVES" --workers 4
python -m identity_score36 check "$INDOOR" "$GROUPS" "$E33" "$E34" "$E36" --archives "$ARCHIVES" --workers 4
python -m identity_report36 "$E36" simulation/gazebo/baselines/object-guided-identity-20261218/scores.json --check
```

Append `--identities "$E36"` to the [E34 inspector](../../../../crossmaps_dino_experimental/COLLABORATIVE.md). Keep full rosters and conflict examples local. Next: test on unseen neighbouring objects with causal poses, measuring coverage and confusion under an explicit feature-exchange budget.
