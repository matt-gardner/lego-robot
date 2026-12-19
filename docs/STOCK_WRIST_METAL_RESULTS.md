# Stock online wrist RGB: host-side surface-interaction graph construction dominates this case

**Decision:** Test replay of the stock render computation graph, not reduced samples, materials, geometry or film quality. This is a proposed optimization, **not** a measured replay speedup. The supervised first-hit label work is separate: labels are absent from this benchmark.

## Measured boundaries

Native trainer owner ran three serial processes on an idle Studio GPU at a natural boundary. Stock `927ca929` source plus diagnostic script only (`60536cc5`); native Metal 3.9.1/DrJit 1.5.0. All runs used the same moving VIEW 1733 frames 50,51,52, pose digests, seeds 1158–1160, 320×240, 1,024 spp, 256/pass. No timer changes to production code, cached input image or future image. Times below are seconds. Two warm frames are a diagnostic sample, not a population-wide latency distribution.

| Stock render-call measurement | First frame | Warm median (51–52) |
|---|---:|---:|
| Plain `mi.render` inclusive wall | 6.962 | 6.709 |
| Plain `mi.render` main-thread CPU | 6.898 | 6.643 |
| History-enabled `mi.render` inclusive wall | 10.094 | 6.706 |
| History main-thread CPU | 6.903 | 6.652 |
| Recorded GPU command-buffer spans, sum | 0.071 | 0.075 |
| DrJit JIT code-emission counter | 0.564 | 0.563 |
| DrJit backend-compile counter | 3.145 | 0.000 |

* **Device:** Warm history had 27 recorded command-buffer spans per frame; all 10 JIT launches (5 unique kernel hashes) hit the cache. Mean of the two warm span sums was 74.8 ms, of which 73.6 ms came from *fused* kernels containing a ray-intersection instruction. That does not isolate time spent on hardware intersections themselves. Warm wall in history vs plain differed by +3.4 and −10.1 ms, so the profiled arm corroborates the plain timing at these poses. History tracks `GPUEndTime−GPUStartTime` of isolated command buffers; it changes submission and is not an end-to-end occupancy or critical-path profiler.
* **First observation:** History added 3.132 s vs plain on frame 50; 5/10 JIT launches hit and 3.145 s backend compilation was recorded. Do not assign that compilation cost to all first stock observations, or to warm rendering. Independent first-frame stock receipts vary with cache/process state; no kernel cache was cleared here.
* **Host and synchronization:** 6.643 s of main-thread CPU within 6.709 s of wall, corroborated by the main stack below. In plain mode, after return from the integrator: `dr.eval` ~0.003 ms, explicit `flush_thread` ~0.021 ms, explicit `sync_thread` ~0.907 ms; RGB conversion/wrapper remainder ~1.351 ms. Moving transforms ~25.0 ms separately. The integrator already evaluates each pass, develops the film and synchronizes *inside* the call. These outer timers do **not** measure total driver dispatch, internal waits or film evaluation. Those latter components have no disjoint wall times here. Do **not** subtract GPU spans and codegen from wall and label the remainder graph construction.

## Where the host worked

On frame 52 a 5 s, 5 ms interval unprivileged `/usr/bin/sample` targeted only the benchmark. There were 778 main-thread samples. A single main call-tree branch contained **683/778** in `SamplingIntegrator::render_sample → PathIntegrator::sample → drjit::detail::while_loop_impl`; **616/778 (79.2%)** in its nested `PreliminaryIntersection::compute_surface_interaction → drjit::detail::call → ad_call` path. Nested shape-instance/shape-group dispatch leads to IR node creation, gathers, reference counting and value numbering. These are inclusive, overlapping stack counts, **not exclusive stopwatch durations**. The all-threads summary includes idle workers and must not be used to attribute the main thread. The sampled frame took 7.028 s vs 6.711 s plain; do not use the sampling arm as a performance baseline.

Taken together, comparable history/plain warm wall, small measured GPU spans, all warm JIT cache hits, main-thread CPU and the sampled call tree support **host recording/construction of the polymorphic surface-interaction computation on moving frames**, rather than warm backend compilation, bitmap readback or sustained GPU ray execution, as the first target. The exact dispatch/graph/driver time partition is not identified and the 5 s sample does not cover the entire call.

## Falsification and next experiment

1. Falsify host dominance with a matched independent Metal system trace showing sustained device intervals on the critical path close to full warm wall, or repeated symbolized main stacks dominated by driver/waits rather than graph construction. Substantial history-on/off perturbation in repeated warm cases would weaken use of history spans; compilation misses on each moving pose would identify a different cause.
2. Test an **opt-in per-scene `dr.freeze` of the stock render only**, updating camera/geometry *outside* the frozen callable. Pass scene and changing seed as explicit inputs; do not close over an old scene, transform, acceleration structure, image, film state, or seed. Do not pre-render input frames. Upstream Mitsuba 3.9.1 `src/render/tests/test_freeze.py::test02b_cross_scene_rebind` documents a historical stale Metal acceleration issue; this test is not a proof for our four-pass renderer or moving rig. Fall back/reject on unsupported multipass or unbounded re-recordings, not by changing sampling parameters.
3. Gate on fresh moving observations + alternate seed/pose controls and a second scene with held/occluding parts; match per-frame poses, exact labels, prints/calibration, and compare candidate RGB against matched stock plus stock-repeat drift. Record `n_recordings`, replay mode, main CPU and full latency after setup; do not report recording cost as steady speed. A valid replay that does **not** remove most of the sampled host work or does not yield measurable end-to-end improvement falsifies the proposed remedy. No candidate authorized or adopted by this report.

## Receipts

`$DATA/outputs/wrist-metal-render-benchmark/studio-stock-20261219-0457/` (all three process receipts rc=0). Raw SHA-256: `plain.jsonl` `1b92c757d1cd822f43f647f6b46d5ffa8a9d62a7a26ef6f7c439e62ecc749464`; `history.jsonl` `c1aed8cf15468091e6e3dbe992b20bfe1846781bae9348f2259044109bb240a3`; `stacks.jsonl` `9fcb0f1d521ba827d555b3d85a5d011d873fca950832b33b5f0ed73b957f88be`; `stock-frame52.sample.txt` `99e4173f896e8a2653214daa60fd92fd7f0cd6db904c76761952c4ee9dd82744`. Use `scripts/summarize_stock_profile.py plain.jsonl history.jsonl stacks.jsonl`. Protocol, API timing semantics and historical non-comparable trace: `docs/STOCK_WRIST_METAL_ATTRIBUTION.md`.
