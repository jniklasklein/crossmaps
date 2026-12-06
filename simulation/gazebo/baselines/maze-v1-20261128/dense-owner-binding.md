# Does a dense correspondence identify an existing pair of local owners?

**No incremental shared furnishing in this strict test.** A dense mask in
two cameras means the two outlines may correspond. It does not establish
that an existing local ID in either camera owns that same footprint.

| Cohort | Confirmed dense furnishing hypotheses (not distinct objects) | Same local owner wins in ≥2 captures on at least one side | Both sides | Candidate pairs surviving occupancy/uniqueness | Correct shared furnishings |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Fresh maze, actual frozen graph, 97 captures](dense-owner-binding-live-v2.json) | 72 | 14 | 0 | 0 | 20 → 20 of 48 |
| [Earlier maze, reconstructed current furnishing control, 115 captures](dense-owner-binding-repeat-v2.json) | 74 | 24 | 2 | 0: both already shared | 20 → 20 of 48 |

Both graphs kept 0 majority-wrong, 0 mixed-endpoint and 1 unscored link.
On the fresh drive the independently scored dense shadow had evidence of
38 distinct furnishing correspondences of 48. This is **not** 38 assignable
existing IDs. Disagreement, duplicates, occlusions, and parts versus whole
objects matter. A hypothesis may be missing a repeated high-coverage owner
on one rover even though both rovers recognized the object's appearance.

The read-only probe regenerated density masks and registration checks at
the same original captures, then compared the dense witnesses with the
existing local owners' **visible, current depth-tested** samples. A per-view
win needs at least eight unique measured pixels, ≥80% of that owner's
samples inside the dense mask, ≥50% of the dense mask near those samples
(within 2.5 scoring-grid pixels), and a clear win over other owners. A
binding needs repeated wins on both sides, a changed viewpoint on at least
one side, no competing plausible local owners, and no occupied endpoint.
No ground truth is used to choose a binding; the independent judge then
scores the actual complete local owners. Sparse retained support is not
a full capture-resolution native mask: this is a test of what the stored
evidence certifies, not proof that no denser linkage could exist.

**Next direction:** keep dense observations and measured masks as named,
reversible source-local parts at capture time. Verify their own continuity
and cross-rover correspondences, then attach them to existing parent entities
when independently supported. Do not assign an entire existing local map
object on the strength of a visually correct framing.

```sh
python simulation/gazebo/probes/shadow_dense_owner_binding.py simulation/gazebo/.runtime/20261129-121248-18003
python simulation/gazebo/probes/shadow_dense_owner_binding.py simulation/gazebo/.runtime/20261128-170245-54430
```

Only derived masks in a temporary directory are created and released.
No coordinator restart, persistent identity change, or recording edit.
