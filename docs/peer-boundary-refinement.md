# Can a second rover correct an object boundary?

**11 December 2026 · decision:** enable the local competing-name fix as an **opt-in simulator preview**. Keep cross-rover boundary correction as a **reversible replay experiment**. The second camera repaired a known segmentation error, but we have not demonstrated a ground-truth improvement on an untouched route. Neither change publishes shared IDs or writes to the original observations.

## 1. Fix the regression before testing the peer

On the oblique route, rover A's middle pot acquired a competing name at 6 s. The old visible patch was still correctly named. Adding *more pixels of the right pot under the wrong name* caused its dominant ID to switch. A nearer occluding strip separated the two pieces. The [local arbitrator](../crossmaps_dino_experimental/collab_competing_names.py) reserves the contested samples instead of extending the rival ID. It can resolve a dispute when two independent earlier depth views actually measure the intervening surface. It never uses an imagined bridge across the occluder. In this example it **abstained on 218 samples**, 217 of which belonged to the pot; it did not recover the whole pot.

| Same-footage comparison | Prior local recovery (C) | First part revision | Revision with name arbitration |
|---|---:|---:|---:|
| Oblique: stable changed-view transitions / 147 | 59 | 58 | **59** |
| Whole maze: clean object observations / 2,059 | 655 | 677 | **677** |
| Whole maze: stable changed-view transitions / 511 | 89 | 91 | **91** |
| New office: stable changed-view transitions / 839 | 160 | 161 | **161** |

Across six tapes, the fixed revision lost no already stable transition and introduced no new same-owner neighboring pair relative to C. Existing mistakes remain: on the whole maze the neighboring-pot test is still **0/102** pair-views with two distinct, lifetime-pure IDs. On 40 additional captures, selected to have no repeated RGB-D content from the 198-capture maze tape, all three arms produced 23/212 stable transitions. This is a new image sample from the same world, not a new building. Cold repeated outputs matched exactly. The combined part revision and arbitration added **12.6 ms median / 38.3 ms p95 per capture** over C (CPU kernels only, not end-to-end latency).

[Six tapes](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-six-routes.json) · [Disjoint captures](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-disjoint-grade.json) · [Timing](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-repeat.json) · [Runtime parity: 198 maze captures](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-runtime.json) and [48 oblique captures including the pot dispute](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-runtime-oblique.json).

To try the local change, start `./simulation/gazebo/start-recovery-maze.command --arbitrate-local-parts` and choose **Local objects (recovered)**. This is not a switch for peer correction. The ordinary local/shared views and physical-rover defaults stay unchanged.

## 2. Transfer a measured boundary, not the peer's ID

[OpenMulti](https://arxiv.org/abs/2509.01228v1), §III-C and Fig. 3, uses complementary observations to resolve under- and oversegmentation. Here is the adaptation we actually tested:

1. Use an accepted estimated inter-camera transform. Retrieve plausible *parts* using their existing DINO features; a high cosine does not qualify as a correction. Project the calibrated 3-D depth samples into the receiving image with a z-buffer; distinguish occlusion, missing depth and contradiction.
2. **Split:** two measured peer surfaces must project into the same receiver region. Look for an intervening gap across multiple sampled lines in both views; check for competing regions and visible return paths around a hole. **Join:** the peer must have measured a continuous, non-planar connector spanning two receiver fragments. Parts of two coplanar neighboring objects touching in projection do not prove a join.
3. Before applying anything, revisit the proposed 3-D boundary in a *later*, different receiver view. A later timestamp at the same camera pose does not count. We compared requiring the later masks to support the partition with a verifier that can establish the physical gap or connector even if the later segmentation itself is ambiguous. Contradictions withdraw proposals; lack of support leaves them pending.
4. Materialize a **separate versioned set of masks**, not an ID assignment. A split keeps the residual under its original region; a join adds only unclaimed connector sites that the receiver also measured. Never paint a hidden surface into its camera. Provenance ties the edit to the source masks, registration and later observations. The original boundary remains readable, even after confirmation.

[Proposal kernel](../simulation/gazebo/probes/peer_boundary_geometry.py) · [Independent depth witness](../simulation/gazebo/probes/peer_boundary_witness.py) · [Reversible mask output](../simulation/gazebo/probes/peer_boundary_output.py)

### Results on unchanged recordings

The peer, local-only and incorrect-registration controls start with **the same receiver masks and later evidence**. The local-only alternative uses a previous capture from the receiving rover. Predictions are sealed before the grader opens Gazebo labels. We score object **boundaries**, not distinct shared IDs. A registered camera pair is not necessarily a separate physical rendezvous. These replays use fixed estimated registration rather than measuring how soon an online pose graph would have made it available.

| Footage | Outcome |
|---|---|
| [198-capture maze](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-full-measured.json), 35 registrations, 30 receiver views | Before local IDs: 2 splits and 5 joins proposed, none confirmed. After local IDs: 8 splits and 1 join proposed, none confirmed. These are separate comparisons, **not** 16 distinct objects. No change in scored boundaries. Among the rejected-for-now suggestions was a wrong book-to-bookcase join. |
| [72-capture office](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-office-measured.json), 10 registrations | No confirmed changes. |
| [40 optically disjoint maze captures](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-disjoint-measured.json), 5 registrations | One peer split applied. Neither of the two changed patches had independent instance labels (125 sampled sites total); scored IoU and boundary F1 were unchanged. Correctness is **unknown**. |
| [Additional registered views from nearby poses](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-transported-novel.json) | Of 25 synchronized pairs with an eligible earlier registration, 21 repeated already-registered image content; two of the other four lacked broad depth agreement. The [two remaining pairs](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-transport-novel-measured.json) produced no correction. |

The five proposed joins on the maze's untouched original masks did have ground-truth-compatible endpoints. That tells us retrieval found useful candidates, **not** that the later camera observed the specific connecting surface. In contrast, the local-owner pass suggested joining a book to its bookcase. Simply accepting all plausible proposals would have accepted that false join as well. On this tape the raw-mask proposal step took 35.5 ms median / 68.5 ms p95 per uncached directed camera comparison, including loading the reference frame on cache miss. This excludes neural inference and later verification, and is not a per-camera-frame overhead.

### Controlled error on real camera images

We deliberately combined two adjacent masks on the receiver, without changing its depth, the peer, or the later view. Of **85 injected merges**, the peer repaired **one**; the local-only and wrong-registration controls repaired none. They were two distinct books in the reading nook. All judged sites on the two repaired patches belonged to the appropriate book (239 and 184 sites); 220 unresolved sites kept their old region. Across the 471 eligible object observations, one-to-one mean mask IoU went **0.6783 → 0.6804**, boundary F1 **0.6528 → 0.6541**, and the count matching at IoU ≥ 0.50 rose **336 → 338**. None of the **90 injected fragmentations** was rejoined. Unit fixtures exercise a genuine connector and a later withdrawal; that is not evidence that joins work on natural scenes.

![An artificially merged receiver region, the peer's two measured books, and the recovered receiver boundaries](../simulation/gazebo/baselines/revisable-identities-20261207/peer-boundary-books-control.png)

### Where to improve next

An [evaluation-only opportunity audit](../simulation/gazebo/baselines/revisable-identities-20261207/competing-names-peer-opportunities.json) found **35 potential splits and 48 potential joins** at the original mask level, but only **10 and 1** after reducing those observations to local owners. The 10 splits all concerned the same two architectural surfaces. These are directed observations that have label and depth overlap, **not guaranteed corrections**. The actual bank gave no qualified pot–pot split. There is little to gain by tuning the verifier on that pair if the sensor input never shows the distinguishing boundary.

Keep the original candidate parts and DINO descriptors alongside the local ID. For the next experiment, retain an aligned view when it newly exposes a disputed boundary at a useful angle, then reserve a different later view for verification. Compare to the same number of ordinary captures, across the entire route. Report peer-visible part opportunities, independently judged boundary improvements, newly merged neighbors, and *finally* the downstream shared-ID change. A synthetic success or more pending proposals is not a reason to enable the peer path by default.

## Reproduce

Use the [registered inputs](../simulation/gazebo/baselines/revisable-identities-20261207/WHOLE-MAZE-INPUTS.md) and fresh output paths. For the local test, follow the [local replay recipe](revisable-part-membership.md#reproduce-the-local-test), passing `--competing-names` and predictor digest `7fd2605c5d4ea1acdba1c1cbc0dca0f295cfab4be7a7eb7099c9ff45f1fa7849`. For the peer test, `CLIP` is the recorded RGB-D clip, `NATIVE` the matching native mask/feature bank, `FIXED` the **output of that corrected local replay** (not the older C control), and `GEOMETRY` the frozen registered-camera JSON. Use separate work directories for each cohort and witness. No Gazebo restart or physical robot is needed.

```sh
bench=simulation/gazebo/probes/benchmark_peer_boundaries.py
python "$bench" predict "$CLIP" "$NATIVE" "$FIXED/recovery" "$GEOMETRY" "$FIXED/receipt.json" "$WORK" --witness measured --challenge
python "$bench" grade "$CLIP" "$WORK" "$RESULT"
# SHA is the masks-peer-under prediction digest from the independently retained sealed.json.
python simulation/gazebo/probes/peer_boundary_output.py "$WORK/masks-peer-under" "$VERSIONED" --expect-prediction-sha256 "$SHA"
```

Use `--witness strict` for the segmentation-dependent verifier. Omit `--challenge` to run only on untouched masks. `read_view(..., original=True)` reads the sealed original; ordinary reads use only eligible confirmed edits. All working data belongs outside managed recordings.
