# Four productive renderer owners; the batch-8 trainer still waits for labels

## Matched native renderer qualification (not optimizer throughput)

Studio pin `c41ac3046c30da0a4b011f55385d4da2af7f8da1`, Mitsuba 3.9.1/DrJit 1.5.0. Same 16 requests on four spawned owners, parallel arm first, then serial submission. Each request freshly traces one 320×240 current wrist RGB at 1,024 spp, 256/pass, and computes 51 live label rows. Numbers below include ordered delivery; component times from overlapping workers must not be added as wall time.

| Four-request wave | Parallel wall s | Serial wall s | All four simultaneously in labels or RGB, s | Opens / graph captures / graph hits (each arm) |
|---|---:|---:|---:|---:|
| First source | 71.42 | 140.56 | 18.68 | 4 / 4 / 0 |
| Source +1 frame | 29.16 | 75.48 | 19.31 | 0 / 4 / 0 |
| Same pile, other recording | 2.65 | 11.58 | 1.90 | 0 / 0 / 4 |
| Return to source recording | 2.53 | 11.31 | 1.89 | 0 / 0 / 4 |

The second wave had four resident scenes **and four re-recordings**. The cheap third and fourth waves instead had real graph hits, with no opens or re-records despite target/command/pose/rim changes. The first wave's four RGB call intervals overlap by 15.80 s; this measures concurrent preparation, not hardware kernel concurrency. Parallel and serial peak simultaneous renderer parent+worker physical footprints were 19.07 and 15.86 GB (decimal). Across the entire qualification, the separate co-run sampler's maximum **trainer+renderer** sum was 27.43 GB over 675 samples; all pressure readings were code 1. Scopes and sample periods differ.

All 16 serial/parallel label sequences agreed (816 rows, including mask hashes, geometry and depth/validity); maximum RGB difference was one code in up to six channels per frame. Eight switch/return cases also matched stock full-intersection labels and passed the stock-repeat RGB gate. The parallel-to-stock maximum was one code in up to four channels. These results validate fresh current images on the measured cases, not cached images or speculative future samples.

Receipts: `$DATA/outputs/four-pile-native-corun-20261219-a/native-qualification.log` SHA-256 `2e867af5b8966af86eacbf4f64c7eade2b8876e868961d6d69c4f18acedab45d`; `corun.jsonl` `9e7c1f33905f77fdd127e724bd585d1c3185281d01178220e46e6230b7434f28`. Read JSON starting at the first `{` on lines with `arm` or `ordinal` (there are ANSI-prefixed native warnings). For host overlap, use `max(0,min(rgb_end)-max(label_begin))` across all four worker receipts; use `rgb_begin` instead for simultaneous RGB calls.

## Production batch-8 baseline

Source: `$DATA/outputs/original-entity-real-four-pile-batch8-20261219-b/sft_training.json`, **only** steps 8–10 (ordinals 21–44 inclusive). Distinguish cold startup: steps 6/7 had 3/1 scene loads, 6/2 captures and 146.99/27.49 s batch fills. The next three had 24/24 graph hits, no opens or captures, one RGB per sample, 408 label calls per batch.

| Step | Draws per logical slot (0/1/2/3) | Batch fill s | Step wall s |
|---|---|---:|---:|
| 8 | 2/3/1/2 | 12.66 | 14.71 |
| 9 | 3/2/3/0 | 13.16 | 14.24 |
| 10 | 3/5/0/0 (draw order 11111000) | 22.64 | 23.59 |

48.46 of 52.54 step-seconds (92.2%) were spent filling; 46.26 s were inside ordered `next`/receipt wait **including** CPU bridge work. Service costs across workers were 82.58 label-seconds vs 8.35 RGB-seconds. The optimizer consumed 24 samples in 52.54 s, or 0.46 samples/s during these three steps (excluding validation). The original delivery path releases a lane only when its result is received for the next ordinal. Pile skew serializes same-pile draws on that lane, and later completed ordinals can occupy other lanes. More unrelated resident piles do not fix that dependency. No evidence that raw memory was the limiting factor: through step 10 peak parent+owners was 28.07 GB, minimum available 23.87 GB. This does **not** establish headroom for four more owners.

**Test:** compare immediate completion-driven dispatch with four vs eight physical lanes, same four logical piles, exact shuffled ordinals, seeds and start state. Keep graph and scene counters per physical lane (including all duplicate cold loads), report number of ready *contiguous* ordinals and optimizer blocking seconds, and measure steady optimizer examples/s and simultaneous trainer+worker footprint. Record per-stage spans and PID/slot loads to separate head-of-line blocking, insufficient label service capacity and resource contention. Compare warm separately from startup, but include startup in overall cost. A deeper buffer can hide brief stalls, not a sustained producer deficit. If service cost stayed at the measured 3.79 worker-seconds/sample, idealized fully busy four/eight lanes would supply ~1.06/2.11 samples/s; the 4.09 s post-fill residual for 24 samples implies ~5.88 samples/s for an otherwise continuously supplied optimizer at that residual. These are **capacity illustrations**, not a worker-count prescription or an eight-lane result. Parallelism changes service time on a shared device. If warm labels remain dominant after dispatch improvements, profile pose/scene updates, first-hit queries, mask extraction and signed amodal projection separately before changing any semantics.
