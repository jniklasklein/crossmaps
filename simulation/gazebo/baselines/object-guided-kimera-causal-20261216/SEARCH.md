# E25 · Online retrieval and pair-level verification

The search question is: **which two snapshots would this rover ask each
peer for right now?** A request is neither a verified transform nor a
confirmed loop. All six sessions begin together on simulated elapsed
clocks; the recordings were not simultaneous. The replay models instant
availability on release. It does not model queueing or network delay.

## When evidence becomes available

1. A snapshot enters the search index at the release time of its motion
   estimate, not the potentially earlier camera exposure. Use elapsed
   nanoseconds from the drive's first eligible exposure. Insert all equal-time
   releases before issuing their queries.
2. Use E17's global channel alone. A single BGR image, converted to RGB,
   enters the production 518-pixel, patch-aligned DINOv2 ViT-S/14 encoder.
   Pool normalized patch tokens in proportion to their unpadded coverage;
   normalize the resulting 384-vector. No scene parsing, local-map poses,
   history, object ranking, other frames or reference labels enter this
   descriptor. The E17 space label preserves wire format; this path runs no
   CLIP or eSAM. The model weights' SHA-256 is
   `b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9`.
3. Both local and received descriptors are quantized to FP16. Rank each
   peer separately by descending cosine computed in FP32, breaking ties by
   ascending snapshot key. Ask for the best two available views, or fewer
   if the peer has fewer. No acceptance threshold, future reranking,
   whole-drive request cap or later catch-up.
4. For each requested pair, run E17's calibrated
   `verify_rgbd(matcher_mode='auto', min_inliers=12, min_overlap=.25, max_rmse=.065)`.
   Inputs are only the two immutable colour/depth frames, intrinsics and
   capture identifiers. Per-image descriptors may be cached; fits are not
   borrowed from earlier experiments. Successful transforms map the query
   camera into the target camera. The verifier applies its other internal
   checks as before. Later context checks and pose-graph updates belong to
   the decision stage.

## Reproduction

After [centre generation](../../probes/graph_centres25.py), from
`simulation/gazebo/probes` in the benchmark environment with offline DINOv2
weights and Apple MPS, run:

```sh
python graph_search25.py "$JOB"
python graph_search25.py "$JOB" --audit
python graph_search25.py "$JOB" --verify --workers 7
python -m unittest test_graph_search25
```

[Search implementation](../../probes/graph_search25.py) ·
[Regression tests](../../probes/test_graph_search25.py).
The first step produces `results/dino.npz` and `results/blind.json`
(`verified_status=not_run`, **not** zero verified pairs).
The last processing step checks all input hashes and replays the
same requests before writing `results/rgbd.json`. These files stay local.

## Measured search coverage · sensor-time arm

| Drive | Centres | Directed requests | Descriptor bytes, one copy |
|---|---:|---:|---:|
| acl_jackal | 111 | 1,092 | 93,240 |
| acl_jackal2 | 72 | 714 | 60,552 |
| sparkal1 | 113 | 1,118 | 94,694 |
| sparkal2 | 119 | 1,177 | 99,722 |
| hathor | 104 | 1,034 | 86,944 |
| thoth | 51 | 494 | 42,585 |
| **Total** | **570** | **5,629** | **477,737** |

Of 5,700 possible request slots, 71 stayed empty during startup. All
5,629 requests targeted strictly earlier releases, with median age 166.64 s.
There were no equal-time ties or duplicate unordered pairs. Descriptor
sizes include the E17 header and four-byte length field. Five unicasts
per descriptor would total 2,388,685 bytes, excluding all requests,
responses and network overhead. Independent image extraction took 69.36 s
including archive reads and hashing, excluding model initialization,
waiting for centre files, search and verification. This is not end-to-end
pipeline latency.

All 56 exposures with matching keys **and** archive SHA-256 in E17 and E25
had bit-identical FP32 global descriptors, checked only after extraction.
Truncating E25 to the first 143, 286 and 428 released centres reproduced
exactly the same first 1,359, 2,789 and 4,209 requests respectively,
including rank and cosine. Unit tests cover simultaneous release,
starved peers, FP16 ties, future arrivals and duplicate IDs.

The standard RGB-D channel alone returned **12 candidate transforms on
five directed drive pairs**, out of all 5,629 requests. Of the 5,617
rejections, 4,884 lacked correspondences, 720 lacked geometric inliers
and 13 failed the remaining checks. These are verifier outcomes, not
ground-truth successes, scene-graph matches or confirmed links. The
pair-check loop took 505.16 s with seven workers on this Mac, excluding
input loading and ranking. As a separate input-equivalence check, the
same image-only interface reproduced all 21 previously passing E17
global-channel camera transforms exactly. None were fed into E25.

## Packet-receipt sensitivity arm

[Receipt replay](../../probes/graph_rerank25.py) changes when a snapshot
becomes available to a peer. It keeps centre selection and local snapshot
contents fixed. It replaces sensor time for the global search with the
drive's elapsed ROS bag receipt clock. This is still a simulated exchange
between drives, not a measured robot-to-robot communication delay.

After generating the six receipt clocks and completing the original
RGB-D checks, run `python graph_rerank25.py "$JOB" --workers 7`. Optionally
use `--search-only` first to freeze the new requests before the checks
finish. Outputs go to `received/`; original `results/` files do not change.
All requests are reranked on the new clock, including three fresh prefix
audits. The same image descriptors are valid because the captures did
not change. A successful or rejected pair-local fit can be reused only
with matching capture hashes, verifier settings and **ordered** frame
keys. Added or reversed requests get fresh checks. No promotion or graph
decision is copied. [Tests](../../probes/test_graph_rerank25.py) cover
changed ordering, incomplete results and invalid transforms.
