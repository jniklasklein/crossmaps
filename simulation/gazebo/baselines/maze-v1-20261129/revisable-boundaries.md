# Does a second rover improve the object boundary?

**Yes, on the surface points the rovers can independently corroborate. No, not
by simply accumulating more mask pixels, and not necessarily on every object.**
We kept the original depth and source-local observations, including uncertain
ones. Neither Gazebo labels nor another rover's prediction become a source mask.

## New drive as a check, not a parameter sweep

The 111-capture development run and a fresh, 106-capture drive used separate
sessions, maps and ID dictionaries on the same three-rendezvous maze. The second
drive completed all ten route stages. All 15 accepted relative-pose constraints
passed the 10 cm / 5° test; confirmed keyframe-relative RMSE was 4.98 cm / 1.25°.
Do not compare the drives as if the keyframes and masks were identical.

| Correctly labeled furnishing samples with independent 3-D support | Own rover only | Both rovers | Precision, own → both |
| --- | ---: | ---: | ---: |
| Development, 111 captures | 73,896 | 94,056 (+27%) | 99.06% → 99.06% |
| Fresh repeat, 106 captures | 2,640 | 3,567 (+35%) | 100% → 100% |

These are **sampled camera pixels**, not unique objects or independent physical
trials per pixel. The core requires at least two other distinct viewpoints at
the same measured surface. It is smaller than the full observed silhouette.
In the first drive 544 of the 551 bench samples falsely colored as crate had
another vote for that same wrong label: corroboration is useful evidence, not
a guarantee. See [core definition and first-drive diagnostics](multiview-boundary-consensus.md)
and [fresh-drive control](boundary-consensus-135930.json).

The small second-row totals matter. In the new drive, 16/47 jointly visible
furnishings had a correctly shared ID by the 3-D endpoint test, but only 4/47
consistently carried the same correct ID in the saved camera masks. The watering
can had two correct 3-D IDs; the crate had a mixed endpoint; the floor had no
effective shared whole-floor ID. Five of 17 walls did. Fine boundaries cannot
recover an identity the graph or the capture pixels never supplied.
[Native 3-D and 2-D scores](actual-terminal-135930.json) · [camera pair](actual-atrium-135930.jpg).

## Can we also add *missing* boundary pixels?

Separately, we froze the estimated poses and canonical graph and measured
whether other views improve source masks on withheld query captures. Every
third capture on each rover plus both scheduled atrium-midpoint frames was
reserved for testing; none donated pixels or assigned the names used to score
IDs. For scoring, a native ID must have the same 70%-majority label on both
rovers in donor frames, with ≥24 known samples and ≥50% known per rover.
Unattributed groups don't earn named-object credit. This and the full-route
confidence test above have different samples and naming rules.

The completion rule checks line of sight in the donor's depth image, compatible
color and measured 3-D owner points. Two distinct donor camera origins must
support a small hole in a target outline; a previously absent ID requires
three. A measured local claim or conflicting masks veto the addition. A
positive target ID is never replaced in this arm. Re-running with revised
poses or unlinked parents rebuilds the estimate from original evidence.

| Held-out furnishing mask IoU | Native mask | Earlier own | Earlier both | Earlier + later, both |
| --- | ---: | ---: | ---: | ---: |
| Development: 39 queries, 72 donors | 22.13% | 22.13% | 22.23% | 22.52% |
| Fresh: 37 queries, 69 donors | 0.56% | 0.56% | 0.63% | 0.74% |

Across known sampled pixels of all categories, the final conservative rule
added 1,442 and 423 correct assignments respectively, without a graded wrong
addition on these two drives. The absolute furnishing coverage gain is small.
An aggressive variant improved aggregate coverage more but could replace an
already correct owner or extend crate labels onto a neighbor. Keep completions
as a separately labeled experiment, not new confirmed object IDs or a rewrite
of the cameras. All arms use the final estimated graph: *earlier* describes
available donor observations, not a causal replay of discovery or localization.
[Development arms](projective-boundaries-124043.json) · [unchanged repeat arms](projective-boundaries-135930.json).

## What changed in the system

* Local segment storage samples a bounded spatial union instead of letting a
  large new view evict an entire old face. Only retained geometry owns cells.
* The new drive recorded physical floor tracks in **49/53** A captures and
  **51/53** B captures. Three cross-rover footprint pairs had independent
  RGB-D corroboration (28, 39 and 32 supporting capture pairs). Two local
  fragments competed for the same peer. Recomputing the graph now exposes
  those overlaps under **Shared entities** without reviving or forcing a
  whole-floor identity. Two independent source-A views bridge A's fragments;
  no retained view demonstrated the corresponding bridge on B. Matching
  plane height alone cannot establish that two patches are the same floor.
* Open an accepted shared link's evidence inspector and refresh it after a map
  revision. It classifies current sparse support as tentative, corroborated
  within one rover, corroborated across rovers, or disputed. **Download measured
  surface (.ply)** exports the displayed sample in shared-world meters. This is
  on demand, not a dense ground-truth prediction. [Whole-run example](shared-boundary-map-124043/boundaries.ply).
* The maze benchmark launcher computes the optional held-out boundary comparison
  after route completion. Find it under **Simulation evaluation → Do later views
  improve object boundaries?** Skip with `--no-boundary-evaluation`.
* Another root cause is independent of the matcher: one owner per 15 cm local
  cell cannot represent two physical surfaces co-located in that cell. Adaptive
  5 cm detail at repeatedly measured boundaries lowered the *minimum possible*
  labeling errors by 63–69% for 18–20% more occupied addresses across two drives.
  That is a representation experiment, not an achieved production improvement.
  [Grid upper-bound study](local-owner-resolution.md).

To recompute the completion study, pass the actual run directory to
`simulation/gazebo/probes/evaluate_projective_evidence.py`, with `--output`
pointing to a new file outside the recording. Optional `--publish-dashboard`
writes one bounded, digest-bound derived file in the corresponding simulator
log directory, never in the source evidence. The downloadable dense map can
likewise be regenerated on demand; nothing ingests either artifact as evidence.
