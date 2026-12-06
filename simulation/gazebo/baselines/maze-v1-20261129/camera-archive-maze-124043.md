# Live maze: what the shared IDs actually painted

Run `20261129-124043-21109` finished all three meetings. All 111 retained keyframes have their lossless source-local ownership raster: **2.92 MB total**, median 23.8 kB, max 50.0 kB (192 KiB cap per capture). The [two atrium frames](actual-atrium-124043.jpg) are the retained captures nearest the scheduled midpoint on each rover, **not** selected for showing successful matches. They are 4.33 s apart. [Full frozen graph, camera metrics and raw votes](actual-terminal-124043.json).

**The crate did receive the same orange ID** (`1ad5cdc69080a091c5d5`) in both cameras. At the midpoint, it covered **99.3%** of the visible crate on A and **98.4%** on B. But its purity was **82.5% / 94.9%**: 551 bench and nine neighboring pot samples got this color on A; 115 pot samples did on B. Across the entire run the ID's paint was 81.0% crate on A and 95.7% on B. A's early views were less reliable; only two of its first five individually reached 70% crate purity. The score based on retained 3-D surface observations abstained on this link (one endpoint was a mixture of crate and bench). Saying the crate got no ID would be wrong; saying it was cleanly separated would also be wrong.

The **watering can** shared its main ID in both cameras, though its parts still used two canonical IDs across the run. Across the midpoint pair its archived masks achieved **86.8% / 78.7%** IoU, versus **5.7% / 6.5%** when reconstructed from just the sparse evidence in the *very same* keyframes. Floor IoU was **98.3% / 98.2%**. None of the three pots had a separate, bilaterally dominant shared color at the midpoint.

### Do not conflate three different measurements

| Ground-truth question | Furnishings | Walls | Floor |
| --- | ---: | ---: | ---: |
| Do both local graph endpoints identify the same named object by retained surface observations? | 16/48 | 7/17 | 1/1 |
| Does the actual color predominantly paint the same object on both rovers (pooled pixels; at least two eligible captures)? | 13/48 | 7/17 | 1/1 |
| Does that pixel assignment also hold in both earlier and later observations on each rover? | 9/48 | 7/17 | 1/1 |

The point judge found 37 effective links, zero mutually classified wrong links, three links with mixed endpoints, and two without a confident bilateral label. Seven excess IDs split named physical objects. The stricter camera judge counted 21 groups with consistent named pixel support, three groups on unnamed structure, and 13 groups ambiguous or insufficient. None confidently disagreed between sources. The camera rule requires at least 24 known stride-four samples per eligible observation (at least half the colored area must be judgeable), 70% named purity and one second of span. Its stronger arm applies 70% purity to each temporal half and requires 70% of captures within each half to agree. This is a consistency check of a frozen map, not a train/test split for the mapping system.

Holding the graph, images and truth rays fixed, exact archived masks improved pooled pixel IoU over **all 48 furnishings** from **1.74% to 14.75%** (precision 90.70% to 95.98%). For the subset of 16 furnishings credited by the point judge, IoU went from **4.84% to 40.73%**. Those particular metrics deliberately attribute colors according to the point judge; they do *not* award crate credit for the orange group. Inspect the independent `raw_pair_votes` and `group_audit` in the JSON when a camera overlay and the point score appear at odds. The previous drive's graph reached 20/48 furnishings; the difference between drives is not an isolated effect of saving display masks.

Reproduce the chronological pair and the entire same-capture comparison:

```sh
python simulation/gazebo/probes/score_recorded_shared_ids.py \
  simulation/gazebo/.runtime/20261129-124043-21109 --terminal-only --all-camera-pixels \
  --paired-phase tile_atrium --target tile_atrium/potting_crate --target tile_atrium/watering_can \
  --target tile_atrium/terracotta_0 --target tile_atrium/terracotta_1 --target tile_atrium/terracotta_2 \
  --target architecture/floor/parquet --image /tmp/maze-atrium.jpg --output /tmp/maze-terminal.json
```
