# Stock wrist RGB: diagnostic protocol (not an optimization)

**Source:** `60536cc54b677fbb6788d22386ff58654b0264cc` adds only a benchmark script to corrected `927ca929`; no runtime files, first-hit optimization, material changes, trainer, model or future label generation. The native training owner schedules the check only at a natural boundary. No CPU rendering measurements are part of this comparison.

## What existing evidence can establish

The production-quality native stock receipt for VIEW 1733 (50–52, 320×240, 1,024 spp, depth 12, 256/pass) measured 6.64–6.69 s **inside the evaluated render call** on warm moving observations. That is ~99.7% of end-to-end rendering, not evidence that the GPU actually executed for 99.7% of wall time. The historical `$DATA/outputs/path-trace-profile-283/profile_283.json` has warm means 0.051815 s evaluated render, 0.013262 s JIT kernel execution and 0.004589 s codegen, 32/32 kernel cache hits. Its scope is different (64 spp, 133-part merged/static pile, earlier renderer; kernel history was counted over the entire frame). No subtraction or extrapolation from that trace to the corrected source is valid.

## Source audit and attribution limits

* Mitsuba 3.9.1 `src/render/integrator.cpp:295–387` (upstream `478e193a`) starts with synchronization; the four-pass integrator calls `render_sample`, advances the sampler and evaluates the film block per pass, then `film->put_block`, `film->develop`, `dr::eval` and `dr::sync_thread` **inside** render. Python `mi.render` also wraps the differentiable operator. Calling `dr.eval` or `sync_thread` only after return cannot time all execution/wait, and return time cannot be labeled host graph preparation.
* DrJit 1.5.0 `ext/drjit-core` pin `3b964112`, `src/metal_ts.mm` and `src/metal_core.mm`: `KernelHistory` forces a separate command buffer and flush for each JIT launch/outer history scope. `execution_time` uses `GPUEndTime-GPUStartTime` of its retained command buffer. The sum is **aggregate recorded device-buffer spans in the profiled arm**, not stock GPU occupancy, pipeline launch wall, or a disjoint additive time breakdown. Codegen and backend compile counters come from `src/eval.cpp`; they do not capture all host-side graph construction.
* Capturing process and main-thread CPU time measures real CPU consumption. It cannot alone distinguish graph recording, hash-table work, JIT compilation, driver encoding, allocation or synchronization. Process CPU can exceed wall time. Host and device can overlap. Do not assign residual `wall-device-codegen-compile` to host prep. Post-return flush is just final pending-submit time, not total dispatch duration. Render-internal film work is fused or hidden; readback/conversion remainder is a distinct, much narrower boundary.
* Optional macOS `sample` records the benchmark's main thread and other threads for a 5 s window in the final warm call; counts are samples (including blocked stacks), **not measured exclusive seconds**. Use inclusive stack counts once per sample path, do not add nested frames. No elevated sampling, binary modifications or systemwide collection. If permission/symbolization fails, mark that layer unavailable.

## Protocol / falsifiers

Use the existing host environment and read the row only. Fresh process per mode, JSONL stdout and exact rc/stderr. Optional `--sample-file` must be a new absolute path. Actual frame requests are selected *after* observing the prior RGB. Compare same pose hashes, profile, seeds and calibrated rig, first vs subsequent frames. The plain reference and historical independent stock repeats expose instrumentation effects; if history materially perturbs total call time, report the discrepancy rather than transferring its percentages blindly.

```sh
export PYTHONPATH="$PWD/src" SO101_LDRAW_SOURCE="$DATA/lego-canonical/pieces/source"
row="$DATA/outputs/overnight-20261218/E/E-000-1733-view"
"$PY" scripts/profile_stock_wrist_metal.py "$row" --mode plain
"$PY" scripts/profile_stock_wrist_metal.py "$row" --mode history
"$PY" scripts/profile_stock_wrist_metal.py "$row" --mode stacks --sample-file "$OUT/stock-frame52.sample.txt"
```

Predeclared diagnostic interpretation: a device-dominance claim needs measured GPU spans comparable to the evaluated wall and a compatible history-off timing; little main-thread CPU or predominantly waiting samples would corroborate it. Small device spans on comparable wall, high main-thread CPU and graph/VCall traversal stacks would instead support host-side work. Large backend compilation on cache misses would falsify a warm pure-execution claim. If counters/stacks disagree or capture overhead is material, report ambiguity. Seek a targeted change only after this comparison (e.g. scene-aware graph replay only for repeated-host-retracing evidence; device-side improvements only for demonstrated GPU execution dominance).
