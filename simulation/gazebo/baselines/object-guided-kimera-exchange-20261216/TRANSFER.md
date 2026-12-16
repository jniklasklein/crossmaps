# Transfer protocol after E26 · planned, not a result

17 Dec 2026. **No tuning on the evaluation site.** The six Outdoor drives,
the simulation recordings and every sweep in E26 are development data.
Freeze the commit, the software environment, pose calibration and all choices
before reading any new reference poses. Do not select a route, stop time or
pair because its labels, overlap or first scores look good.

## Transfer order

1. **Independent real recordings.** Inventory the complete authorized split
   of Kimera-Multi Tunnel or Hybrid, record byte sizes and SHA-256, validate
   each robot's sensor topics, extrinsics, intrinsics and reception order.
   If a subset is necessary, select by documented file-size/storage and
   sensor completeness only; register both file names before processing, call it a
   pilot, and keep the other split untouched. Do not pass an Outdoor robot
   name, scale or ground-truth clock in place of its own. New ingestion is
   required: the current replay checks six Outdoor names and bag fingerprints.
2. **Different networks, same evidence.** The two request slots and proof
   gates stay fixed. Compare the DINO + strong texture control, DINO +
   trailing windows, motion-only ranking, appearance + forecast + layout,
   the reserved-slot follow-up, and the wide ROMAN + texture + near layout
   policies with and without stopping ROMAN after the first directional proof.
   The primary contrast is this stopping policy vs both windows, with strong
   texture as a separate trajectory control. At 128 KiB per published
   centre per subscriber (primary) debit the directory and all misses as in
   E26. Also report 64/256/512 KiB and open credit separately. No third-party
   poses or solver results may influence requests. Test 2/4/all available
   agents in fixed name order; do not treat subsets as independent sites.
3. **Transport vs algorithm.** In a separate deployment test, replace
   instantaneous delivery with a reliable serialized FIFO per direction
   at 256 kbit/s, 1 and 10 Mbit/s, 50 ms one-way, plus a predeclared 30 s
   outage every 180 s. Log enqueue, arrival, inference completion, bytes
   actually delivered/retried, cache eviction, outstanding work and memory.
   Do not insert a factor before both witnesses have arrived. Measure
   quiescent and censored-at-end results separately. Repeat with
   independent processes before claiming decentralization; robot-to-robot
   consensus and distributed pose optimization are not tested by E26.
4. **Waveshare validation.** Requires operator confirmation, physical
   connectivity and independent externally measured references. Record two
   disjoint starts, two similar-looking but different rooms, a true revisit
   with opposite headings and another after moving a foreground object.
   Leave onboard localization untouched. Log deployed inference and sensor
   timestamps. Without external reference score only manually adjudicated
   place identity and explicitly report poses as unscored. No commands to
   move the rovers are part of the benchmark.

## Pass criteria

* Primary: distinct true directly linked robot pairs under the primary
  budget. Also count first correct, false, unknown and abstained by
  direction; any new scored false first join fails the safety comparison.
  Unknown is never a success. Report newly found **and lost** pairs, time
  to first correct with censoring, traffic per true pair, and number of
  separate observation supports. Do not count extra proofs of the same
  encounter as greater coverage.
* Require ≥ baseline distinct coverage with no extra false first join and
  fewer bytes or lower time on jointly found links to claim efficiency.
  Show raw per-site outcomes. Block uncertainty estimates by independent
  site or recording, not frame, noise seed or cut. A single site is descriptive.
* Repeat E25's release-time relative pose error on matched opportunities
  (≤500 ms freshness), connectivity and final centre and dense ATE under
  one global rigid fit without scaling, never just the best component.
  Keep registration within 1 m / 5°, heading-balanced success, place
  PR-AUC and single-thread registration time separate from proof correctness.
* Keep missing rivals explicit. A two-view plus context variant must be
  checked on both true single-place contacts and physically distinct but
  similar rooms. Requiring a rival to exist is an abstention policy, not
  successful disambiguation. Publish all failures and freeze any modified
  policy under a new ID before evaluating a new site.
