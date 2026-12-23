# CrossMaps | Object-guided alignment

[Private research plan](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site) · [Self-contained handout](dist/index.html)

The offline edition is v1.44 (20 Dec 2026). The hosted edition is private; see the Sites deployment record for the served version.
The [trajectory viewer](dist/index.html#trajectory-maps) shares `trajectories.js`, `trajectories.css` and `trajectories.json` with the local Match inspector. These are display samples, not new scores or inputs. E25 uses receipt-time split/nominal estimates, separately fitted to the dense and centre cohorts (XY, centimetre coordinates). E28 uses the C/A/B estimates (ZX, millimetre coordinates). Each fit is a rigid alignment of all matched team positions in 3D without rescaling, before projection and subsampling; the RMSE fields are in metres. Verify new exports against the original E25 and E28 reports, never refit individual paths or score the display samples. Keep raw recordings and poses out of the Site.
The technical overview lives in `brief.html`, with its navigation in `page.html`.
Start at `#overview`, compare `#retrieval` with `#image-first39`, then use the six
tabs at `#question`. E28 C vs A/B is a paired retrospective analysis, not a new
trial or the originally registered E vs R test. The complete historical record is in the archive.
Use `diagrams/*.mmd` to edit the diagram sources. Rerender with
`node diagrams/render.mjs /absolute/path/to/beautiful-mermaid/dist/index.js`
(beautiful-mermaid 1.1.3, optional for diagram authors only). Commit both the
Mermaid and SVG files. The dependency-free build checks each source digest and
embeds the SVG and source code with no network fonts.
Send **only** `dist/index.html` to peers who
do not have access. Double-click the file in a modern browser. It needs no
server, fonts, telemetry, external assets or packages. Following a reference
requires connectivity. Open `#film` for the animated walkthrough or `#transcript` for its text. Live coordinator steps, simulated exchange and offline scene tests are labeled separately. Start at `#primer` for A–E and expand the walkthrough for the crate example.
The four views use an illustrative 2D transform, not recorded poses.
**Present** uses ten chapters; navigate with Previous,
Next or the left/right keys, and Esc to exit. Open a protocol directly with
`#e0`, `#e1`, `#e2`, `#e3`, `#e4`, [`#e5`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e5), [`#e6`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e6), [`#e7`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e7), [`#e8`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e8), [`#e9`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e9), [`#e10`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e10), [`#e11`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e11), [`#e12`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e12) or [`#e13`](https://crossmaps-alignment-lab.spunkyloom37.chatgpt.site/#e13); see `#metrics` for definitions. Use `#question` for E37 through E30, `#results29` for E29, `#results28` for E28, `#papers28` for the reference table, `#results27` for the four E27 cohorts, `#architecture` for the
live system and its experimental scene check, `#match-flow` for the illustrated walkthrough, `#boundaries` for numerical gates,
`#field-guide` for illustrated definitions, `#tracker` for the contribution, `#hypotheses` for H1–H51, `#ledger` for the experiment record, `#chronological` for study dates or `#questions` for topics,
`#sparse-lab` for the original replay, `#uncertainty` for E7, `#active` for E8’s bridge and request comparisons, `#playground` for E9’s outdoor stereo replay and `#transfer` for E10’s Aria and Kimera-Multi tests. Jump to `#fallback` for E11’s single-place triangle evidence or `#duo` for E12’s two-agent caches, Kimera-Multi and literature comparison. Use `#submaps` for E13’s multi-view gallery, street alignment and repeated-place controls. Open `#dense` for E14’s surface refinement, [moving twins](dist/index.html#moving-twins) and mount sensitivity. See `#calibration` for E15’s motion calibration and held-out Campus Outdoor tests. See `#paired` for E16’s matched comparisons. Use `#outdoor` for E17’s grid correction and full-drive comparison with published ROMAN results. See `#rescue` for [E18’s scene evidence replay](../../simulation/gazebo/baselines/object-guided-kimera-rescue-20261216/README.md) on the same six drives. See `#reverse-views` for [E19’s street graph test](../../simulation/gazebo/baselines/object-guided-kimera-heading-20261216/README.md).
Use `#crosscheck` for [E20’s two-scale texture and landmark replay](../../simulation/gazebo/baselines/object-guided-kimera-crosscheck-20261216/README.md).
For E21–E23 see `#trajectory`, `#constraint-diagnostic` and `#travel-scale`. Follow the [replay checks](../../simulation/gazebo/baselines/object-guided-kimera-diagnostic-20261216/README.md) and [temporal controls](../../simulation/gazebo/baselines/object-guided-kimera-diagnostic-20261216/SCALE.md). Keep reference replacements separate from sensor results and prefix calibration separate from full-drive calibration.
For the cancelled E24 design and E25 recorder-time benchmark see `#e24` and `#causal`. Use the [recorded replay protocol](../../simulation/gazebo/baselines/object-guided-kimera-causal-20261216/README.md) to verify the scores. Keep current relative error, final trajectory error, coverage, and the exploratory split separate.
For E26, use `#exchange`, `#matcher26` and `#rivals26`. Follow the [controlled replay checks](../../simulation/gazebo/baselines/object-guided-kimera-exchange-20261216/README.md). Check all budget selections in the offline edition. Never conflate the controlled solver comparison with the complete ROMAN system, or the end-of-survey tests with the Kimera stream.
For E27, start at `#primer` and compare the five settings. Check the four `#results27` tabs, `#rules27`, `#e27`, H28–H31 and the per-drive table against the [paired replay and scoring instructions](../../simulation/gazebo/baselines/object-guided-scene-20261217/README.md). Never pool the Outdoor count or the negative clips with maze query coverage. The legacy diagrams under `#architecture` are not the E27 replay.
For E35, check `#parts35`, `#results35`, H48–49 and `#e35` against the [loss diagnostics](../../simulation/gazebo/baselines/object-guided-funnel-20261217/README.md). Distinguish measured camera opportunities from reference overlap, and shared simulator instances from Replica category counts. Recording-wide CLIP search is not an online decision.

For E34, check `#parts34`, `#results34`, H46–47 and `#e34` against the [assignment comparison](../../simulation/gazebo/baselines/object-guided-assignment-20261217/README.md). N/HG/GC use immediate decisions; B/HD/GD defer ambiguous fits. Keep the 923 fixed placements distinct from the 18 recording replays. Surface support, instance counts, successful queries and confirmed robot pairs have different denominators. A zero change in wrong proofs is not a zero error count.

For E33, check `#parts33`, `#results33`, H44–45 and `#e33` against the [parts-first replay](../../simulation/gazebo/baselines/object-guided-independent-20261217/README.md). Compare I to J and N to O for matched bytes. Check that grouping alone cannot change part selection at the same camera placement. Distinguish the fixed G audit from the live-order replay and the older pose/depth control.
For E32, verify `#groups32`, `#results32`, H42–43 and `#e32` against the [local grouping and replay audit](../../simulation/gazebo/baselines/object-guided-consolidation-20261217/README.md). Local group links, individual part correspondences, successful queries and correct map confirmations have different denominators. Do not equate capture-local aliases with persistent or shared IDs.
For E31, check `#parts31`, `#results31`, H40–41 and `#e31` against [the part audit and replay](../../simulation/gazebo/baselines/object-guided-correspondence-20261217/README.md). Keep the 923 fixed G placements distinct from J's own selections. Evidence for the same surface, a matching category, a matching physical instance and a correct camera alignment are four different claims.
For E30, check `#landmarks30`, the four `#cohorts30` tabs, H36–39 and `#e30` against [the equal-traffic replay](../../simulation/gazebo/baselines/object-guided-landmarks-20261217/README.md). Keep capped and unrestricted runs separate. Report the pose/depth control, ambiguous abstentions and the later re-admission test. R here is unrelated to E28’s ID reset.
For E29, use `#e29`, `#memory29`, H33–H35 and the [distributed memory protocol](../../simulation/gazebo/baselines/object-guided-memory-20261217/README.md). Check each of the six selectors against [scores.json](../../simulation/gazebo/baselines/object-guided-memory-20261217/scores.json). A now uses the same scene check as H and Q. Distinguish application bytes from credit, a useful query from a confirmed link, and wrong first decisions from optimizer factors. Keep the eight negative clips separate.

For E28, use `#e28`, H32 and [the frozen indoor protocol](../../simulation/gazebo/baselines/object-guided-indoor-20261217/README.md). R is an extra control only for E28. Compare to the paper with its initialization and evaluator caveats, never against a disconnected team as if connected. Check all six scene selectors (five scenes plus their aggregate) against [scores.json](../../simulation/gazebo/baselines/object-guided-indoor-20261217/scores.json). Sum hit, pair and byte counts; average errors equally by scene. Keep per-agent fits separate from team fits.
Offline snapshots never update
themselves.

## Change policy

This branch starts at `c574c0b`. The first [paired development replays](../../simulation/gazebo/baselines/object-guided-alignment-20261215/README.md),
[second-view and search-size tests](../../simulation/gazebo/baselines/object-guided-witness-20261215/README.md)
[17-room Annex tests](../../simulation/gazebo/baselines/object-guided-annex-20261215/README.md)
[room-context checks](../../simulation/gazebo/baselines/object-guided-context-20261215/README.md)
[four-rover terminal transfer](../../simulation/gazebo/baselines/object-guided-terminal-20261215/README.md)
[sparse contact and drift replay](../../simulation/gazebo/baselines/object-guided-sparse-20261215/README.md)
[uncertainty and encounter replay](../../simulation/gazebo/baselines/object-guided-uncertainty-20261215/README.md)
[direct links and archived requests](../../simulation/gazebo/baselines/object-guided-active-20261215/README.md)
[S3E Playground 2](../../simulation/gazebo/baselines/object-guided-s3e-20261215/README.md)
[AriaMultiagent and the ROMAN subset](../../simulation/gazebo/baselines/object-guided-transfer-20261215/README.md)
[single-place confirmations and negative controls](../../simulation/gazebo/baselines/object-guided-fallback-20261215/README.md)
[two-agent verification and cache controls](../../simulation/gazebo/baselines/object-guided-duo-20261215/README.md)
[multi-view object submaps](../../simulation/gazebo/baselines/object-guided-submaps-20261215/README.md)
and [dense refinement](../../simulation/gazebo/baselines/object-guided-dense-20261215/README.md)
use the 15 Dec 2026 working tree, including local changes. [Independent camera calibration and three new drives](../../simulation/gazebo/baselines/object-guided-calibration-20261216/README.md) and [paired outdoor registration and retrieval](../../simulation/gazebo/baselines/object-guided-kimera-paired-20261216/README.md) and the [full-drive Kimera protocol](../../simulation/gazebo/baselines/object-guided-kimera-full-20261216/README.md) use the 16 Dec 2026 working tree. Keep the actual baseline,
inputs, configuration and scorer frozen per experiment. Historical numbers are traceable to reports
named under Findings; the interactive object IDs and scores are invented.
No simulator truth may determine an online ranking.

[E37 angular retrieval](../../simulation/gazebo/baselines/object-guided-signature-20261218/README.md) compares per-part directions and set summaries on the E28 releases. Check #directions37, #budget39, H51 and #e37. Report image reuse alongside the graph; this is a two-check trial with measured spend, not E30’s equal-byte control. Rank depth uses pooled positives, not independent recall.

[E36 shared identities](../../simulation/gazebo/baselines/object-guided-identity-20261218/README.md) joins the E34 decision logs to full local memories **after** alignment. Check the compact report before updating `#parts36`, `#rules36`, `#results36`, H50 or the E36 ledger. Keep the one-sided failure and the unknown-label counts visible. This is not an online or radio-budget result.

1. Edit `page.html` first. Use the same hypothesis and experiment keys from
   proposal through decision. Update affected examples in `illustrations.js`,
   `playthrough.js` or `app.js` and keep any schematic clearly labeled. Avoid duplicating findings
   in parallel, unversioned documents. Keep the main diagram limited to the
   live workflow. Describe test-specific inputs and variants in the expandable
   notes. Lead each finding with its outcome, control and implication.
   Place a new study once, under its question, using the next E number
   and `data-date="YYYY-MM-DD"` on the study disclosure. Use its original
   study date; record follow-ups in the revision log. The chronological view
   uses those same rows and breaks date ties by numeric experiment ID.
2. On material revisions bump the overview version, its visible and ISO dates
   and prepend to `#revisions`. Preserve the history, including null results.
   For an experiment, use the following template. Do not treat a run as a claim.

   > Date / version · E… / H… · planned, implemented, measured, rejected or adopted
   > What changed, control and fixed factors · code, input and report references
   > Cohort and budget · raw counts, misses and unknowns · paired effect and uncertainty
   > What this supports / does not support · decision and next falsifying test

3. For E6, E7 and E8 data, follow the corresponding baseline READMEs to verify or regenerate the
   aggregate in `app.js`. E9 tables are in `page.html`; use the recorded `compare.json`, `summary.json` and score files in its baseline. E10 uses the `adapter.json`, `replay.json` and `score.json` per scene. For E11 run `python simulation/gazebo/probes/summarize_challenge.py simulation/gazebo/baselines/object-guided-fallback-20261215` and check its summary against the E11 tables. For E12 run `python simulation/gazebo/probes/summarize_duo.py simulation/gazebo/baselines/object-guided-duo-20261215` and check `tracking.json` and `roman.json` alongside it. For E13 run `python simulation/gazebo/probes/summarize_mv.py simulation/gazebo/baselines/object-guided-submaps-20261215` and compare `auto`, `terminal-adaptive` and `roman-dense` against the page. For E14 run `python simulation/gazebo/probes/summarize_dense.py simulation/gazebo/baselines/object-guided-dense-20261215`. Compare the E14 tables with the summary and `planes.json`, keeping the inferred-mount sensitivity separate. For E15 run `python simulation/gazebo/probes/summarize_kimera.py simulation/gazebo/baselines/object-guided-calibration-20261216` and check `handeye.json`, `demo-score.json` and the four coverage reports alongside it. Keep camera fits separate from confirmed links. For E16 run `python simulation/gazebo/probes/summarize_paired.py simulation/gazebo/baselines/object-guided-kimera-paired-20261216` and cross-check the paired tables. Never pool the scale-assisted diagnostic or literature results with metric estimates. For E17, run `python simulation/gazebo/probes/full_control.py simulation/gazebo/baselines/object-guided-kimera-full-20261216` and verify the excerpt outcomes. Do not mix them with the complete-drive report. With the sealed full job available, run `python3 simulation/gazebo/probes/summarize_full.py "$JOB" --check simulation/gazebo/baselines/object-guided-kimera-full-20261216/full-summary.json` to verify the separate aggregate. For E18, follow the baseline README and verify `full_rescue_score.py` with `--check` against its `summary.json`. Keep the initial rules separate from the exploratory follow-up. For E19, reproduce the graph variants with `graph_score19.py --check` as documented in its baseline. Separate supplied estimates, search results and confirmations after discounting repeated tracks. For E20 verify the three full replay aggregates with the baseline commands. Do not equate wide-window pose proposals with the local confirmation channel. From the repository root run `node docs/object-guided-alignment/build.mjs`.
   Inspect the updated handout, chapter links, demo cases and the experiment
   disclosures. Check that the generated file matches a second build. Commit
   both source and output. No build dependencies other than Node are required.
4. For a hosted refresh use the Sites workflow for the **existing** project in
   `.openai/hosting.json`. Open the Site source in an isolated checkout,
   reconcile any changes there and synchronize only the static page files,
   builder and manifest. Run `node build.mjs` there and compare the two outputs.
   Keep the audience private. Do not initialize a nested repository here or
   publish the CrossMaps workspace. Verify the deployment before calling it
   current. Branch commits do not automatically deploy the Site.
