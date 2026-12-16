# E25 · Recorder-time replay

Use this clock in place of the **header-time release schedule** in
[MOTION.md](MOTION.md). The camera samples and poses do not change. ROS
message header stamps say when the sensor measured something; ROS1 bag
record times say when the recorder registered it. A right motion bracket
alone does not guarantee both images have been recorded.

## What becomes available when

1. Read the six original compressed Campus Outdoor bags. For RGB, depth,
   wheel odometry, IMU and the two CameraInfo channels, retain only the
   header timestamp and ROS bag record timestamp in nanoseconds.
   Check the complete bag SHA-256 against the raw extraction manifest.
2. Replay RGB and depth **in receipt order**. The first received colour
   header defines the 6 Hz bin origin. Only exactly equal sensor
   timestamps form a pair. When a pair completes, release it immediately
   unless an earlier header in that bin has already arrived on one channel
   alone. Give each such header up to 250 ms from its first receipt for its
   counterpart. If it arrives in time, prefer the earlier complete pair;
   otherwise release on timer expiry. Overlapping waits can extend the
   total delay. A packet after a decision cannot reopen its bin.
   Reject the run if this policy selects different frames from the raw
   extraction. There are no empty interior bins on these recordings.
3. Reproduce the original motion code’s floating-point timestamp
   arithmetic exactly. Find the first IMU sample on or after the paired
   stamp, then the first wheel sample on or after that IMU sample.
   Require all preceding IMU and wheel records as well. Check each topic
   against the raw sensor archive, including all leading and trailing
   samples. Release only when the images, pairing decision, both motion
   prefixes and first CameraInfo on each channel are available. The
   original extraction verifies fixed calibration on every subsequent
   CameraInfo. Later calibration is not an estimator input.
4. Enforce release in exposure order: take the later of current readiness
   and the preceding release plus 1 ns. Express elapsed time relative to
   the later of the two image receipts for the first **accepted** pair on
   that drive. Add the first accepted image header to elapsed time to
   give the normalized release clock. No fitted clock rate, compensation
   for future drift, or cross-drive epoch synchronization is applied.

The recorder clock is a replay convention. Different drives were recorded
at different times. Their simultaneous starts are simulated. The offset
between recorder and sensor clocks is unknown, so a normalized release
minus a sensor stamp can be negative and is **not** a physical latency.
The clock includes recorded sensor delivery, waiting and ordering only;
it does not measure inference time, radio transport or a live deadline.

## Checks and measurements

The complete bag digests and raw sensor block digests matched on all six
drives. The replay matched the 32,840 original paired image timestamps
and all 2,192,139 IMU and 273,662 wheel timestamps (using the extraction's
float64 representation for motion). Five leading pairs lacked motion
support. All 32,835 remaining exposures matched the motion clock's
capture stamps and bracket choices exactly. First calibration receipts
preceded the first accepted pair on all six drives.

Depth headers stepped backwards 284 times in receipt order. There were
no reversals on RGB, IMU or wheel. In a separate audit the first pair to
complete in each bin also matched all 32,840 cached timestamps, even
without waiting for earlier unresolved headers. The reported conservative
replay still includes the waits, which delayed 135 pairing decisions.
This policy does not repair arbitrary loss or guarantee equivalence on
other recordings.

| Drive | Accepted | Depth inversions | Pair waits | Motion later than pair | Release shift vs header p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| acl_jackal | 6,956 | 61 | 31 | 87 | 29.78 / 56.20 |
| acl_jackal2 | 4,331 | 55 | 23 | 49 | 10.76 / 34.58 |
| hathor | 5,186 | 40 | 25 | 106 | 23.05 / 48.13 |
| sparkal1 | 6,319 | 53 | 17 | 35 | 15.63 / 38.41 |
| sparkal2 | 6,718 | 44 | 30 | 83 | 14.31 / 40.17 |
| thoth | 3,325 | 31 | 9 | 88 | 2.99 / 26.67 |
| **Pooled** | **32,835** | **284** | **135** | **448** | **17.29 / 46.86** |

In 32,387 of 32,835 cases the RGB-D pair finished arriving **after** the
right motion bracket. The difference between the two normalized replay
schedules ranged from −40.91 to +352.83 ms. In recorder time the wait
from pair completion to ordered release was zero for 32,118 frames,
12.93 ms at p99 and 267.34 ms at maximum. This includes motion, timers
and predecessor blocking; 137 successive releases were 1 ns apart.

For each drive the midpoint check discards every sensor record received
after the chosen release, reconstructs the schedule from that prefix
alone and compares exactly through the cutoff. All six prefixes passed
(16,422 releases in total). Regeneration from the sealed receipt tables
also matched every stored field. Eight synthetic tests cover clock offset,
no rate fit, incomplete brackets, reordered or absent counterpart images,
late motion, delayed calibration, expiry and ordering. These are checks on
input availability and schedule reproducibility, not downstream accuracy.

## Reproduce

After generating the [motion archives](MOTION.md), supply the original
bags named `<drive>.bag` and use the same Python environment.

```sh
p=simulation/gazebo/probes
python3 "$p/graph_receipt25.py" "$JOB" --bags "$BAGS" --workers 6 --decoders 2
python3 "$p/graph_receipt25.py" "$JOB"
python3 -m unittest test_graph_receipt25
```

The first command seals receipt tables in `receipts_raw/` and writes clocks
in `receipt/`; the second regenerates clocks from the tables and checks
exact equality. With `--ready`, process only completed sensor tables whose
clocks are not yet present. The benchmark can consume each drive once its
clock is sealed.

For audit, each clock contains paired `t_ns`, `release_ns`, `elapsed_ns`,
original absolute record-time `origin_ns`, ordered absolute `receipt_ns`,
first calibration receipts `info_ns`, per-image `input_ns` columns (RGB,
depth, IMU prefix, wheel prefix), RGB-D decision time `ready_ns`, original
bracketing sensor stamps `imu_ns` and `wheel_ns`, the header-only schedule
`nominal_ns` and bag digest. Only `elapsed_ns` is comparable across drives.
