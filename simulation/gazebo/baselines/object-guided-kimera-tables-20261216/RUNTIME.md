# E21 · Registration runtime

## Timing plan · fixed before running the timer, 16 December 2026

- Measure E20's `nested_graph_adaptive` proposals, not the blind
  confirmation test. No labels, success flags or precomputed cross-drive
  answers enter the timed registration algorithm. No retuning.
- **Batch:** twice, from already mapped local drives. Wall time from local
  descriptor and track caches through fresh full-drive reciprocal RootSIFT
  search, 15 and 30 m texture fits, E19 flat C++ graph matching, margin
  checks and final selection. Charge archive I/O, hashing and intermediate
  saves. Exclude compilation, initial feature extraction, robot perception,
  request scheduling and scoring. Verify both runs against E20/E19 files.
  Divide by all 147,834 unique cross-drive pairs to measure amortized
  throughput, never by returns alone.
- **Single request:** primary timing on 512 uniformly sampled cross-drive
  pairs without replacement, seed 20261216. Secondary on all 522 supplied
  requests, reported separately. Two shuffled passes, after 8 warm-ups.
  Start from in-memory local submaps only. No cached inter-drive matches:
  match local descriptors, challenge candidates against both whole drives,
  check geometry and landmarks, try 30 m then graph only on misses.
  Validate all responses including abstentions against the batch. Include
  misses in each mean. Do not equate this with submap-only access.
- Apple M4 Pro, 14 CPU cores, 24 GiB. CPU only, one BLAS/OpenMP thread,
  OpenCV single-threaded, four workers for E20's batch corner search;
  single-worker request timing. Wall-clock time on a shared laptop,
  not a reservation or latency guarantee. Report all runs.
