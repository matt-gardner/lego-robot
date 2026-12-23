# Live wrist renderer

`so101.wrist_renderer.WristRenderer` renders the wrist camera for any pile and any
robot state. One instance serves a whole process. It has no image cache.

## Why it is fast

A path-traced frame needs little GPU time. The old renderer lost its time in
building a new Mitsuba scene per pile: about 270 materials at 50 ms each, then two
10-30 s Dr.Jit traces, because tracing cost grows with the number of objects.

- All bodies are one world-space triangle mesh with one material. Colours come
  from a palette texture. The compiled program is the same for every pile.
- `set_pile` replaces that mesh's vertices. `pose` moves them in one GPU kernel and
  rebuilds the ray-tracing structure. Robot links are instances.
- Unused triangles have zero area and cannot be hit.
- `visible` answers first-hit visibility for many states in one batch. Each ray is
  moved into the frame of each object it could meet, so no scene is rebuilt per
  state. A window's 51 labels cost about 50 ms.

`pose` and `visible` take plain pose arrays, so a running simulation can use them
exactly as recordings do.

## Image settings

The default is 512 samples with the `multijitter` sampler. Against a 32768-sample
reference it is less noisy than the earlier 1024 independent samples (mean error
0.97 against 1.08 of 255). `DenseRenderPool(renderer=dict(samples=..., sampler=...))`
changes it. `DenseWristScene` keeps the old one-scene-per-recording renderer as the
reference for comparisons.

## Checks and measurements

Scripts in `diag/render_speed`, on the Mac:

| Script | Question |
|---|---|
| `check_renderer.py` | Do images and masks match saved output of the old renderer? |
| `noise_study.py` | Is the difference from the old renderer only sampling noise? |
| `pattern_study.py`, `sampler_study.py` | Error, repeated patterns and time by sampler and sample count |
| `catalog_test.py` | Every training pile in one process: times, memory, retraces |
| `pool_bench.py` | Windows per second by worker count |
