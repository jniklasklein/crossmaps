# E6 · Missing rendezvous under drift (15 December 2026)

H2 / H4, measured **offline** on the corrected 320 m local-grid replay of
[the E5 terminal](../object-guided-terminal-20261215/README.md).
No change to the mapper, live graph, or radio. [Living plan](../../../../docs/object-guided-alignment/README.md)
v1.6. The test asks whether the immediate surroundings of a plausible pose
add information when there are fewer opportunities for geometric cross-checks.

## Decision

Keep the scene test for further research, **not automatic fleet deployment**.
With the same DINO retrieval, the scene veto alone cut wrong two-fit certificates
158,276 → 30,272 (−80.9%), but cut right ones 45,570 → 42,908 (−5.8%).
Depth veto alone kept 137,062 wrong ones and all right ones. Both vetoes kept
28,352 wrong and 42,908 right. All 2,760 real pair cases still had a right
choice, but 1,956 also had a wrong choice and 1,224/1,680 absent links
still had a false claim. These are repeated, correlated opportunities.

One end-of-survey pick per unordered pair, 1× drift, 74 sparse cuts × ten draws.
All rows use RGB-D. All but the first use pooled DINO to rank. “Wrong”
includes picks on pairs with no actual meeting. Deferrals include true negatives.

| Ranking / veto / support | Right | Wrong | No pick | False on absent |
| --- | ---: | ---: | ---: | ---: |
| Depth / none / two | 0 | 4440 | 0 | 1680 |
| Image / none / two | 0 | 4440 | 0 | 1680 |
| Image / depth / two | 0 | 4440 | 0 | 1680 |
| Image / scene / two | 768 | 3240 | 432 | 1248 |
| Image / both / two | 804 | 3180 | 456 | 1224 |
| Image / none / any loop | 0 | 4440 | 0 | 1680 |
| Image / both / any loop | 368 | 736 | 3336 | 320 |
| Image / none / separate loop | 339 | 2445 | 1656 | 958 |
| Image / depth / separate loop | 287 | 1521 | 2632 | 597 |
| Image / both / separate loop | 36 | 0 | 4404 | 0 |
| Image / both / joint | 0 | 0 | 4440 | 0 |

A separate loop with both vetoes recovered **36 / 2,760 (1.3%)** true
meetings. All 36 came from seed 8; the other nine draws produced no picks.
The same rule with original poses chose 144 right / 120 wrong / 180 deferred;
at 2× drift it deferred all 4,440. Thus zero errors alone are not progress.
In both disjoint cuts, 1×, both vetoes without a loop yielded 76 wrong of
120 pair cases; requiring any loop too left none. Disjoint controls are
excluded from the table, as is the fully connected control.

## Protocol and limits

- One four-rover Gazebo survey. Withhold an entire four-frame visit, not just
  the correct candidate pair. For each of 37 connected proper labelled
  subgraphs, drop the earlier visitor at all missing meetings; repeat dropping
  the later visitor. Six diamonds, three rings, twelve triangles with tails,
  twelve chains and four stars. Include the full graph once and two empty
  contact controls. Shared islands are fixed by the capture schedule; the
  matcher gets no ground truth or intended adjacency. Preserve ticket aliases.
- Compute poses before withholding. Each rover's independent planar random walk
  starts at zero. Per axis 6.230 mm and yaw 0.12064° per square root of
  accumulated metres of chord plus radians of shortest turn. Independent
  increments at camera centres. Reuse seeds 0–9 at scales 1 and 2, once
  without drift. This is correlated along a route, not iid frame jitter.
  Five previous maze drives (552 captures, pooled first-anchored 4.85 cm XY
  and 0.664° yaw RMSE) set the magnitudes, not the turn ratio. These
  were short trajectories; the terminal includes jumps up to 95 m without
  continuous odometry. Injected terminal pooled 1× RMSE 11.46 cm and 1.323°
  (draw ranges 7.47–16.30 cm and 0.71–1.89°). Synthetic stress, not measured SLAM.
- Reuse the frozen RGB-D checks and local features/owners, not a local refusion.
  Per cut, rerank against each earlier peer, two per peer, using either image
  descriptors or the existing eight depth-shape statistics. Recompute context
  decisions and cold first-promotion opportunities per drift setting. Reuse
  within each cut only when both checks survive in the right order. All
  possible history views lie inside retained visits (minimum gap 13.67 m,
  vs 4 and 6 m limits). Verify the dense unperturbed DINO control reproduces
  E5 baseline and triangle receipts exactly for all four veto combinations.
- Two fits per directed certificate, trigger transform, same original gates.
  Triangle / cycle ask for any triangle / any triangle or square closing within
  18 cm and 7° at every origin. Apart asks for a single such cycle with all
  measurements serving different partners ≥4 m apart at each rover. Local
  proximity clustering is used only if exactly equivalent to direct distances.
  Joint uses common certificate choices on all observed loops, no separation,
  no support on bridges. This differs from E5 full separated joint. Alias
  links can invent cycles (any loop on a tree necessarily uses a false link),
  or an extra inconsistent chord can force joint abstention.
- Judge camera transforms against telemetry (≤10 cm AND ≤5° each). Mixed
  counts as a bad certificate. Per unordered pair, pick the candidate with the
  earliest second receipt in scheduled order, then earliest first check. This
  diagnostic can combine incompatible solutions. Not a measurement of streaming
  commitments, shared IDs, optimized poses, time or consensus.
- Next: compare origin-based agreement with uncertainty at the actual
  overlap, retaining competing explanations. Evaluate on new continuous
  trajectories with deadline, byte and false-link budgets fixed first.

## Reproduce

From the repository root in the E5 environment. WORK/wide is the preserved E5
survey with its cache and ablation receipts; choose new outputs. Calibration
receipts and all scores are checked in, not raw frames or checkpoints.

```sh
P=simulation/gazebo/probes
B=simulation/gazebo/baselines/object-guided-sparse-20261215
shasum -a 256 -c "$B/sources.sha256"
python "$P/terminal_drift.py" simulation/gazebo/.runtime
python "$P/terminal_sparse_bank.py" WORK/wide WORK/banks
python "$P/terminal_sparse.py" WORK/wide WORK/banks WORK/replay.json
python "$P/summarize_terminal_sparse.py" "$B/replay.json" --check docs/object-guided-alignment/app.js
```

The two bank workers here used --stride 2 --offset 0 and --stride 2 --offset 1.
Run the summary script without --check for the aggregate declaration used in
the handout. In replay.json each draw's scores follow cuts by index; vector
columns are named in fields. Clean means right only, contaminated means at
least one wrong on a true contact, miss means no candidate on a true contact,
false_link counts absent pairs with evidence. Picks wrong = clean +
contaminated + false_link − pick_right. E5 source manifests include dependencies
from the working tree; a commit by itself does not pin the complete environment.
