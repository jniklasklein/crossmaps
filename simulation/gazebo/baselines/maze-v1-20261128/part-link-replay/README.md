# Match the observed parts, retain their source parents

For the follow-on experiments with **capture-local DINO and previously unassigned parts**, see [combined results and false-neighbor checks](layered-results.md). The fixed-parent comparison below isolates a different question.

Paired replay of three separate traversals of the rendezvous maze. The 120-capture Nov 27 run is for development; both Nov 28 runs are replications, the 115-capture run reserved until the part, anchor and augmentation policies were fixed. They share the same layout and recurring objects; do not interpret the three traversals as a new-world test or independent samples per keyframe.

The arms receive only original observations with a source-local parent (including the same late-bound memberships), stored descriptors, and the estimated camera poses from the same restored checkpoint. No local ownership or shared link decision is imported from another run. Local source ownership must hash identically before and after every arm. Ground truth labels predicted results after all arms finish. No image re-encoding, map reset, Gazebo launch, or on-robot changes.

- **Pooled baseline:** production cross-rover matcher on a fresh shared graph.
- **Part, two moving views:** compare observed 3-D part patches within each source parent, then require independent capture support and no competitive parent.
- **Part + stationary anchor:** also allow strong, stable support for the same measured patch with a stationary observer.
- **Additive:** preserve the current baseline links that actually group both parents; add qualified part+anchor links only at free endpoints. Other proposals can still be inspected. A previously accepted but no-longer-compatible decision never reserves an endpoint.

The location of an object in a camera image isn't proof that the measured support identifies it. The reports include two audits: (1) majority labeled sparse observations for each entire parent; (2) actual points belonging to the exact source surfaces at the witnessed captures. A multi-object-spill flag requires the second named modeled object to contribute ≥20% of all labeled support on an endpoint. This is descriptive—not a definition of correctness, a pure-IoU score or a merge criterion. Unknown / unmodeled points cannot prove purity. Repeated uses of the same capture and surface count only once for endpoint point totals.

To reproduce from the repository root in the simulator's Python environment:

```sh
python simulation/gazebo/probes/replay_part_links.py simulation/gazebo/.runtime/20261128-170245-54430
```

The terminal capture IDs and frozen source-local IDs are shared across arms. Poses are estimates reconstructed from the checkpoint and may reflect subsequent optimization; runtime is a single full matcher call on those fixed poses, not live end-to-end latency. The first-party historical dashboard can disagree with a fresh replay on a common pose solution.

## Fixed-ownership results

Part matcher `bd325c924f8f` and stationary anchor `243f5dc596e6` were frozen before control/held-out outcomes were opened. Every column below is **distinct correct / jointly visible objects** in the same terminal capture replay, not the percentage of proposals correct.

| Recording | Pooled | Parts | Parts + anchor | Additive |
|---|---:|---:|---:|---:|
| [Development · 120 captures](20261127-140316-40803.json) | 0/48 | 0/48 | 0/48 | 0/48 |
| [Control · 123 captures](20261128-165411-52512.json) | 2/48 | 2/48 | 2/48 | 2/48 |
| [Held-out · 115 captures](20261128-170245-54430.json) | 2/48 | 1/48 | 1/48 | 2/48 |

**No additional correct confirmed shared object** using these fixed local parents. All terminal runs/arms recorded zero confirmed different-object parent links, which is not evidence of perfection. The control recovers the motor and watering can. On the held-out run the standalone part rule recovers the motor but loses the crate; additive retains both original objects and adds a structure-only link. None of the available one-sided anchors yielded a new confirmed object at route end. Matcher-only fixed-cohort runtime was ~0.13–0.24 s for each standalone arm; both matchers + conflict filtering ~0.30–0.45 s. No model inference or evaluator time is included.

**Held-out pending, not accepted:** the part rule had two correct parent candidates and two wrong, versus one correct and one wrong for the pooled baseline. The second correct pending pair was the crate, which was *already accepted* by the baseline. Toolbox was a real part match in all 27 retained capture-pair examples (512/512 and 755/786 classified sparse samples on the toolbox). Neither a sufficient unrelated viewpoint nor a valid strict stationary anchor followed just from those agreeing pictures. The two wrong pending parent candidates were a control panel versus a reservoir, and two neighboring reservoirs. Their witnesses included mixed support; neither became an active part link. Matching a patch of a tank in two views does not make two mixed parent entities identical.

The held-out accepted motor was supported by 48/48 retained same-object part comparisons; the new independent capture checks preserve direct evidence to inspect. These are often repeated observations and not 48 independent experiments. See each JSON's `links[].witness` for point totals, competing labels, and exact-view classifications.

The [contact-footprint audit](contact-audit.md) goes one step finer: it labels only the samples actually within contact range, and diagnoses why the crate did not promote under the standalone part rule.

**Every-prefix sensitivity:** [development (120)](prefix-20261127-140316-40803.json), [control (123)](prefix-20261128-165411-52512.json), [held-out (115)](prefix-20261128-170245-54430.json). We recomputed current eligibility after every capture with only local membership/observations seen so far; each active parent was classified from prefix-only evidence. Zero different-object parent links were active at any of the 358 checkpoints for any fixed-parent arm. Structures were sometimes active: e.g. the control ever had four distinct structural edges under baseline/additive and none under standalone parts. The first genuine eligible link in the control appeared at capture 79 with part matching, versus 82 pooled; on the held-out both first appeared at capture 69. These are capture indices, **not** seconds saved or live detection time: future graph corrections are present in the common fixed camera poses. This check tests fresh eligibility, not historical link persistence. Reproduce with `python simulation/gazebo/probes/replay_part_links_timeline.py simulation/gazebo/.runtime/20261128-170245-54430 --step 1`.
