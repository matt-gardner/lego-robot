# Full-quality wrist renderer: decision and evidence index

**Use case:** one action-dependent calibrated 320×240 wrist RGB on a persistent native Metal scene, 1,024 samples/pixel, 256/pass, original parts and prints. No disk image cache. All linked timing reports are measured on Studio, not CPU extrapolations. Do not equate these distinct boundaries.

| Decision | Measured result | Applicability / cost |
|---|---|---|
| Reuse the stock render graph for repeated frames in one scene | Warm moving-frame medians: wrist **0.172 s**, jaw **0.220 s**, moving target **0.261 s** vs matched stock medians **8.65–12.55 s** | Two warm moving frames per case; excludes first recording (7.72–17.51 s), re-recording and scene construction. Pose, seed, jaw disocclusion, fixed-camera target change/restore and scene return checks passed; sparse one-code RGB variation comparable to stock repeats. |
| Use first-hit queries for oriented supervision | Four-image/51-label historical sample: **67.83–68.19 → 31.04 s** post-build (54.4% vs mean stock). | Exact target/destination masks, rotated box fields, depths and visibility, including 48 partially occluded poses. Separate from RGB replay, not an online or one-image trainer timing. |
| For a repeatedly revisited pair of scenes, test bounded process isolation if memory permits | Fully prewarmed VIEW return **51.989 → 0.203 s**, including transport of RGB to requester. Recording count 2→3 shared, 2→2 isolated. | Two workers, one request in flight. Aggregate sampled physical footprint **8.623 → 8.957 GB**, +0.334 GB. One ordered trial; not a recommendation to spawn a process for each pile. Does not reduce true first opening cost. |
| For first construction, exact scene-local material interning | PLACE 267 roughplastic bindings/120 distinct specs; native material objects **267 → 120**. Mean scene open **16.02 → 7.28 s**. Mean request-to-first-image **30.68 → 24.05 s**. | Isolated stock-render-path test; first render/readback 2.11 s slower on average, stock end-to-end spread 8.54 s. First-build gain robust in the measured arms; precise end-to-end percentage uncertain. All material assignments and 493,524 triangles/print colors matched. |

**Runtime:** [one-file opt-in graph replay `b8498da3`](https://github.com/matt-gardner/lego-robot/commit/b8498da3ec82fe89a96a0670dcc327b8d56132cd), [first-hit label-only `bf5141ec`](https://github.com/matt-gardner/lego-robot/commit/bf5141ec). The training owner integrated independently selectable paths at `0aa37827`; full-batch accounting added at `6920d46a`. These are source integrations, not a claim that a particular live run enabled them. The optional material-only patch is `157456be`; worker isolation was a bounded experiment, not shipped trainer behavior.

**Why these changes helped:** on stock warm moving frames the evaluated call took 6.709 s wall/6.643 s main-thread CPU; profiler recorded 0.075 s aggregate Metal buffer execution and no warm backend compile. 616/778 main-thread samples were in the polymorphic surface-interaction graph construction call. Replay targets repeated host work; neither reducing sample quality nor changing readback was needed.

**Training decision still needs a genuine sample receipt.** Historical batch-1/four-image updates changed recording in 18/24 successive sample transitions. Do not multiply a warm RGB median by an image count. Report one-current-image `data_seconds` only from a real appropriate batch-1 trainer source/configuration, with scene load/switch, recording count, warm reuse, fresh/cached labels and RGB times alongside it. `scripts/report_dense_sample_cost.py` at `f96b2db0` rejects four-image or batched surrogates. No combined label+graph speedup or optimizer throughput is implied here.

## Real one-current-image qualification (updated)

Verified `entity-current-rgb-qualification-20261219-a/qualification.json`, SHA-256 `05f57c0f7754f97db9fc5b5e29c97f590c3db7cfa13576e32abcbfd5a8d4ace2`, and source `6f6d062c41b0110c601b4a6c15eb28066c0c62d2` (`scripts/qualify_dense_current_rgb.py`). Exactly one actual wrist RGB per sample (current tick, frame-derived seed, 1024 spp, no fallback); collated shape `(1,1,3,240,320)`, motion history `(4,6)`, 50 action targets and 50 future label poses in addition to the current label. The original model ran a synchronized no-gradient forward with first-hit labels and graph reuse enabled. Every row was a new scene, computed all 51 labels and made its first graph recording (0→1).

| Qualification task | Scene load (s) | Labels (s) | Current RGB (s) | Renderer stage sum (s) | Sample verification + collation + forward wall (s) |
|---|---:|---:|---:|---:|---:|
| VIEW | 12.37 | 2.21 | 12.33 | 26.90 | 28.90 |
| PUSH | 21.00 | 3.17 | 23.01 | 47.18 | 47.61 |
| GRASP | 14.94 | 2.11 | 14.33 | 31.37 | 31.66 |
| PLACE | 14.18 | 1.34 | 13.12 | 28.64 | 28.73 |

Wall starts before `verify_sample` and ends after the synchronized forward and loss extraction, not after just `ds[i]`. Model initialization is outside it. The renderer subtotal is a sum of measured stage durations, not an independent sample-only timer. The receipt contains no backward pass, optimizer update, steady-state sample, or matched stock run. It therefore supplies genuine cold combined forward costs, not isolated data preparation time, optimizer throughput, or a training speedup ratio.

## Reproduction and immutable receipts

* [Stock component attribution and falsifiers](https://github.com/matt-gardner/lego-robot/blob/f57acb92/docs/STOCK_WRIST_METAL_RESULTS.md)
* [Warm replay, motion, scene-return quality and native receipt hashes](https://github.com/matt-gardner/lego-robot/blob/7be4bf37/docs/WRIST_GRAPH_PAIR_RESULTS.md)
* [First-hit labels, repeat-relative RGB and actual occlusion witnesses](https://github.com/matt-gardner/lego-robot/blob/5afba109/docs/WRIST_FIRST_HIT_RESULTS.md)
* [Prewarmed scene-return comparison and simultaneous memory peaks](https://github.com/matt-gardner/lego-robot/blob/cf11ddf0/docs/WRIST_COLD_REGISTRY_RESULTS.md)
* [Material-only ABBA request-to-first-image evidence](https://github.com/matt-gardner/lego-robot/blob/d229c542/docs/SCENE_LOCAL_MATERIALS.md)

Native raw artifacts are under `$DATA/outputs/wrist-metal-render-benchmark`. Reports specify exact pins, SHA-256 digests, controls and request boundaries. No new standalone trials needed for this handoff.
