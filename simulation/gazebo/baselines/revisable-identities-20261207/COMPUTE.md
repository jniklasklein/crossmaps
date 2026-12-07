# Perception compute controls

**No model-cadence change was used.** The opt-in CPU crop path constructs each native MobileCLIP input using an exact foreground mean, tight bounds, and a 256-entry per-channel background-blending table. It changes neither which proposals are encoded nor the number of encoder passes. The detector, DINO and CLIP still consume the current capture. It preserves current frame evidence and avoids introducing new stale state. Historical profiles remain unchanged; the native parameter is `perception.parameters.clip_exact_crop_acceleration`.

| Independently captured route | Native crop inputs checked | Ordered inputs byte-identical | Native CPU prep: mean / median / p95 | Optimized prep: mean / median / p95 |
|---|---:|---:|---:|---:|
| Approach | 1,781 on 48 observations | 1,781 | 94.0 / 91.7 / 122.1 ms | 6.6 / 6.4 / 8.4 ms |
| Oblique holdout | 1,697 on 48 observations | 1,697 | 107.3 / 99.8 / 162.1 ms | 7.1 / 6.3 / 12.2 ms |

These are paired timings of native composition up to the encoder, **not** per-capture fleet speedups. We compared the sequence of image dimensions and image-byte hashes, including all RGB-D supplemental proposals. A simulated per-rover cache of the last 512 distinct raw crop inputs would have hit only **20/1,781** and **2/1,697** times respectively. This is a measurement of *exact RGB crop* redundancy on moving rovers, not a bound on semantic similarity.

**A plausible optimization that lost:** on the eight sampled approach observations, deferring eSAM's bicubic expansion until after selecting its top-scoring mask produced 232/232 identical masks and scores, but native vs deferred mean / median / p95 was **702 / 685 / 845 ms vs 828 / 743 / 1,298 ms** on MPS. Lowering intermediate pixel count did not lower measured time. The failed arm is an [offline probe](../../probes/esam_raster_trial.py), not a live configuration setting.

## What happened to total latency?

We ran **three independent cold mappers** interleaved on the first eight consecutive oblique captures from each rover (16 different observations, 48 full production-perception calls). [Machine-readable results and per-frame timings](compute.json).

| Full local mapper | Mean | Median | p95 |
|---|---:|---:|---:|
| Stock | 6.83 s | 4.07 s | 16.42 s |
| Exact crop optimization only | 10.92 s | 3.69 s | 58.15 s |
| Exact crop optimization + contrast witnesses | 6.75 s | 4.33 s | 17.37 s |

The compute-only arm had bit-identical sensor masks/scores, DINO vectors/quality, CLIP vectors, global descriptor, and displayed local ownership; native segment/entity counts were identical on **all 16** observations. The combined arm differed only in 10 displayed ownership rasters, where the experimental witness layer can change coverage. Those differences are not evidence of improved ground-truth identity by themselves.

**No full-system speedup is established.** The combined mean was similar to stock but its median and p95 were higher. For compute-only, two actual calls took 55.7 and 65.4 s, of which 49.9 and 61.4 s were inside *unchanged EfficientSAM*, before crop preparation even starts. Other arms also stalled on the last capture. We keep all outliers in the reported statistics. Mean time in the pooled DINO/CLIP stage was 889 / 833 / 801 ms (stock / crops / combined). This small, counterbalanced but hardware-contended trial is enough to confirm the component optimization and identify tail latency as an unresolved deployment issue; it does not certify performance on a real rover or an otherwise idle Mac.

## Reproduce

Use the [recording instructions](CAPTURE.md) and its frozen full-resolution sensor bank; the checks need no Gazebo ID rasters or real-rover connection. From the repository root with its inference Python, replace the uppercase placeholders with paths to those artifacts:

```sh
python simulation/gazebo/probes/bench_exact_perception.py crops CLIP STOCK_DIR CONFIG --out NEW_CROP_RESULT.json
python simulation/gazebo/probes/bench_exact_perception.py sam CLIP STOCK_DIR CONFIG --every 6 --out NEW_SAM_RESULT.json
python simulation/gazebo/probes/bench_full_exact_fleet.py HOLDOUT CONFIG --frames-per-rover 8 --include-contrast --out NEW_FLEET_RESULT.json
```

The last command starts isolated localhost nodes (ROS domain 98) inside the benchmark process only. It feeds identical consecutive captures to independent cold local mappers; only the immutable model weights and inference lock are shared. Arm order rotates. The service clock is synchronized to MPS before and after each call, includes DINO/CLIP/eSAM, local mapping and native camera diagnostics, and excludes model loading, storage serialization, collaboration backend, dashboard and camera transport. The user's existing simulation/dashboard were not stopped; their hardware load is shared, so within-route interleaved timing is more informative than comparing separate historical recordings. This is a short test, not a sustained throughput guarantee.
