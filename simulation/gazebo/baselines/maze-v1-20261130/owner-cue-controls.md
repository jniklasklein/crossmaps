# Terminal owner association: fixed controls and an experimental abstention rule

**Question.** Given two aligned local maps, how much cross-rover identity evidence are we leaving unused? This experiment evaluates *association*, not registration, eSAM detection, quality of object boundaries or a competitive external system. All inputs are saved estimates; all predictions can be reproduced without a simulator or new model inference.

We freeze the controls before scoring the second Nov 30 drive. Both use the same immutable, source-scoped local owners and same route-end optimized poses. An owner must have valid DINO and measured depth in at least two retained captures. Each capture contributes one center (median world-transformed samples) and one descriptor (average normalized mask descriptors). Across captures, take a median center and normalize the mean description. Neither spatial centering nor DINO has access to the simulator name or position. Cases without a matching feature space or without two aligned sources are not scored.

- **Geometry:** consider all cross-rover owner pairs within 0.50 m. Retain only unique mutual nearest neighbors. Do not break exact/near ties by arbitrary label order.
- **Geometry + DINO:** same vertices and candidate pairs. Instead of ranking by distance / 0.50 m alone, take the equal-weight mean of that term and cosine distance / 2, both scaled to [0,1]. This control is deliberately simple; the coefficients are not fitted to either drive.
- **Repeatable candidates (shadow only):** the full-data geometry + DINO winner must also win in **all four** even/odd subset comparisons, rotating by each source's own chronological capture index. The even and odd sets have no common frame, and each side must still have two observations per half. Shared pose and lighting errors can persist across halves: these are **not** independently calibrated sensors. When describing *additional* candidates, exclude all endpoints belonging to a recorded effective shared group. Do not overwrite or re-label conflicts.
- **Recorded comparison:** score accepted, active, still-compatible direct whole-owner pairs in a common effective group of the actual terminal ledger, restricted to the same repeated raw-owner roster; report how many fell outside the roster. The controls are not privileged with its previous local or shared identity repairs. Do not mistake this restricted comparison for the full online shared-ID/scene-graph evaluation.

**Grading.** Only *after* methods have nominated their candidates, use the simulator's independent optical poses and named mesh instances to grade. A per-capture owner is named only through original depth-consistent support using the existing evaluator. Across captures a name requires at least two agreements and ≥80% of all capture votes (unknown included). An endpoint that fails this gate is *unscored*; two background names are not a correct named-object association. Precision denominators exclude unscored/background-only outcomes; show them alongside, not as successes. A correct association still need not have perfectly pure boundaries. Distinct-object coverage uses **all independently visible-on-both names** including floors and walls, even if there is no eligible local owner in the track roster. This differs from recall on individual capture pairs.

Results for each drive are saved as `owner-cues-<run>.json` and `repeatable-owners-<run>.json`. Both include SHA-256 hashes identifying their predictor code. From the repository root, using the project's ROS Python:

```sh
python3 simulation/gazebo/probes/compare_owner_cues.py simulation/gazebo/.runtime/20261130-112831-46640
python3 simulation/gazebo/probes/shadow_repeatable_owner_cues.py simulation/gazebo/.runtime/20261130-112831-46640
```

## Result: more proposals, not a safe new merge rule

Columns show *distinct jointly visible instances recovered* and the number of *edges* in each category. Multiple correct links can cover the same instance. All candidate arms are terminal diagnostics; the recorded arm is the **restricted** eligible direct-link comparison described above, not full scene-graph coverage.

| Drive | Method | Distinct recovered | Correct named edges | Wrong | Mixed/unknown | Both coarse background |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Previous, 128 captures | Recorded direct | 10/66 | 10 | 1 | 2 | 1 |
| | Geometry | 29/66 | 38 | 2 | 20 | 5 |
| | Geometry + DINO | 29/66 | 38 | 1 | 19 | 5 |
| | Recorded + unoccupied, repeatable proposals | 15/66 | 15 | 1 | 4 | 2 |
| Fresh, 110 captures | Recorded direct | 18/65 | 19 | 0 | 2 | 3 |
| | Geometry | 30/65 | 46 | 0 | 15 | 4 |
| | Geometry + DINO | 31/65 | 44 | 1 | 11 | 5 |
| | Recorded + unoccupied, repeatable proposals | 21/65 | 27 | 1 | 3 | 4 |

The unchanged geometry+DINO ranking distinguished **all three nearby pots** on the new drive, but paired a book with its bookcase. The error persisted across all four even/odd splits. On the previous drive it removed a book/bookcase error relative to geometry but kept a different-pot error. Repeatedly nominating the same pair is not independent proof of physical identity. The geometry-only method had zero *judged* errors on the fresh drive, not necessarily zero actual errors: 15/65 proposals had mixed or insufficient truth, and four concerned coarse background.

On the fresh drive 37/65 visible instances had a repeatedly nameable owner on **both** sides of this roster, and only 33/65 could produce the same named pair inside this specific radius. On the previous drive it was 41/66 and 34/66 respectively. These are ceilings on these simple controls, **not** ceilings on the framework. Correcting fragmented or mixed local owners, supporting partial surface correspondences, and retrieving before candidate-specific geometric verification address different losses. Do not deploy the split rule as automatic identity confirmation on the strength of the previous recording: in the fresh test it added a wrong book/bookcase edge for three extra uniquely recovered objects. No map or production identities were modified.

[Previous cue control](owner-cues-20261130-112831-46640.json) · [Fresh cue control](owner-cues-20261130-132824-53854.json) · [Previous repeatability filter](repeatable-owners-20261130-112831-46640.json) · [Fresh repeatability filter](repeatable-owners-20261130-132824-53854.json)

## Dec 1: repeated owner candidates with a physical surface check (shadow only)

The split test can nominate a book and the bookcase behind it in all four comparisons. Before grading, we added two physical checks to **every** comparison: the larger two principal-axis extents (5–95th percentiles) must each agree within a factor of two, and the owners must share a color-consistent, two-dimensional measured patch within 4 cm (≥45% coverage both ways, ≥65% one way). Points must agree with their own original depth; each split/owner is reduced to ≤384 occupied 2.5 cm voxels. Sensor GT is never used to generate or filter a prediction. This tests fused surface contact, not projection into the peer's original image; the latter remains a stronger independent test for deployment.

For incremental coverage we now exclude every owner with an ID in the **actual recorded terminal scene ledger**, including source-local aliases, and use the purity policy of the paired-owner funnel to judge which instances the existing system had already named. This is a stricter comparison than the restricted native table above. Additional named links are split into genuinely new jointly visible object instances versus duplicate coverage of an already named instance:

| Trial | Published named instances | Additional correct edges | New distinct instances | Already-covered instances | Wrong / unknown / background new edges |
|---|---:|---:|---:|---:|---:|
| [Nov 30, 11:28](../maze-v1-20261201/repeatable-surface-112831.json) | 13/66 | 2 | 2 (books) | 0 | 0 / 0 / 0 |
| [Nov 30, 13:28](../maze-v1-20261201/repeatable-surface-132824.json) | 23/65 | 3 | 1 (reservoir) | 2 | 0 / 1 / 0 |
| [Nov 30, 13:38; held out](../maze-v1-20261201/repeatable-surface-133838.json) | 18/66 | 4 | 4 (handwheel, reservoir, two books) | 0 | 0 / 0 / 0 |

The different-pot mistake on Nov 30 at 11:28 was already rejected by split repeatability. The **book/bookcase** error on Nov 30 at 13:28 survived those splits but failed the added size check. The stricter surface-contact test also costs recall: on that drive the splits alone offered **three** new named objects, compared to one with the final gate. On a fourth [Nov 29 holdout](../maze-v1-20261201/repeatable-surface-135930.json) the final gate retained nine correct named edges and one coarse-background pair; no incorrect or unknown edges were scored. That recording lacks the published scene ledger, so **no incremental coverage claim** is possible there.

All measurements are terminal, using frozen estimated map poses and original capture evidence. The split windows have separate frames but shared pose/calibration errors. No production IDs were assigned. Before promotion, test chronological acquisition, incorrect merges, and survival after the next turn. Reproduce in the project Python environment:

```sh
python3 simulation/gazebo/probes/shadow_repeatable_surface_gate.py simulation/gazebo/.runtime/20261130-133838-55392
```
