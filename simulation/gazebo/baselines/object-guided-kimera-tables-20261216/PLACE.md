# E21 · Table II place recognition

## Plan before scoring

Freeze E20. For each cross-drive submap pair rank by the number of
associations supporting **its returned pose**, zero when absent. In
nested_graph_adaptive that means 15 m texture inliers if available,
else 30 m texture inliers, else upright assignments in the E19 rigid
fallback. Never sum channels or select a pose by its score. E19's
margin control uses the winning layout's assignment count. Count units
differ between objects and patches; these are method-specific retrieval
scores, not calibrated confidence or confirmation votes.

Use the [released place evaluator](https://github.com/mit-acl/roman/blob/a05975e01b954d5a619e179d7df6416ca7a502c6/roman/align/evaluate.py)
conventions and compare the actual sweep with upstream. Reference poses
enter only after sensor predictions and scores are fixed. Keep original
run/time order, exclude same-run matches, and filter both query and gallery
to centres with a labelled peer strictly within 10 m. Return the first
maximum. A place hit means <30 m between centres, not an accurate pose;
no camera-overlap filter. Sweep the minimum count from 0 to 20 inclusive
and integrate precision vs recall. Report ties, forced zero-score picks,
and omitting threshold 0. Check positive returns against the 1 m / 5°
pose test separately. As a sensitivity, restore all labelled distractors
on the gallery side without changing the query set.

## Recorded Outdoor result

On 399 queries the nested adaptive layout + texture proposal has a PR
area of 0.68883 (0.68672 excluding threshold zero) vs 0.65370 without
the graph fallback. There are 199 tied top scores, 125 mixed place-hit ties
and 125 queries with a maximum of zero. Of 274 positive top choices,
274 satisfy the **place** test but only 254 also satisfy **pose**
(1 m / 5°); with all labelled gallery distractors, 252 do. The raw
ungated nested graph scores 0.73400 but returns 261 correct poses among
292 positive choices. Place AUC alone is not a map-joining decision.
[All arms](place.json) · [replay](../object-guided-kimera-diagnostic-20261216/README.md).
