# Can two confirmed samples safely fill the pixels between them?

This is a display ablation on archived RGB-D captures, **not a map update**. All graph memberships, sample locations, and both frozen atrium frames are fixed. Each proposed pixel must lie between positive samples of the *same* confirmed ID on the same image, without a competing owner or detectable depth/color boundary. Interpolated pixels cannot seed more pixels. Structural floor/wall seeds are not expanded. Gazebo labels enter after prediction. Metrics count registered, scoreable samples on a stride-four grid, pooled over named furnishings with a correct known shared ID; they are not a score for all visible furnishings or the live camera segmentation.

| Capture set | Policy | Correct known samples | Wrong known samples | Micro IoU | Precision on known |
| --- | --- | ---: | ---: | ---: | ---: |
| Nov 29 / 97 | Measured only | 5,893 | 99 | 4.09% | 98.35% |
| Nov 29 / 97 | [One bracketing axis](gaps-full.json) | 13,675 | 114 | 9.49% | 99.17% |
| Nov 29 / 97 | [Two independent axes](gaps-full-two.json) | 6,929 | 99 | 4.81% | 98.59% |
| Nov 28 / 100 | Measured only | 1,968 | 586 | 5.98% | 77.06% |
| Nov 28 / 100 | [Two independent axes](gaps-previous-two.json) | 2,160 | 605 | 6.56% | 78.12% |

On the selected atrium pair, one axis roughly doubled rover B's crate IoU (6.3→12.6%), without newly painting any adjacent pot *in that pair*. Across the full route it added 15 wrong crate samples, including six on the left pot. Two axes prevented those new errors on Nov 29 but added **19 false samples on Nov 28**. Increasing apparent pixel coverage is not the same as improving object ownership. Keep interpolation off in the live dashboard and out of the graph. [The comparison image](atrium-gap-preview.jpg) is a separately requested, offline two-axis preview. Pixel precision improving on average does not make the preview ground truth.

To reproduce, run `simulation/gazebo/probes/probe_camera_gap_fill.py RUN ACTUAL_TERMINAL_JSON --axes 2 --output NEW_PATH`. Add `--pair-only --pair-image NEW_JPEG_PATH` to view the exact two reference captures from an actual terminal score with a paired illustration. Next test: retain original capture-time mask membership in a tight storage budget, then verify completeness and boundary purity independently of inferred rendering.
