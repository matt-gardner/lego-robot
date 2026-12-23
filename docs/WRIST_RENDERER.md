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

The default is 256 samples with the `multijitter` sampler, chosen by Matt from
side-by-side images. Mean error of 255 against a 32768-sample reference: 1.39 here,
0.97 with 512, and 1.08 with the earlier 1024 independent samples. The trainer
flag is `--render-samples`; elsewhere `DenseRenderPool(renderer=dict(samples=..., sampler=...))`
changes it. `DenseWristScene` keeps the old one-scene-per-recording renderer as the
reference for comparisons.

## Feeding a trainer

`NativeRolling` runs `--render-workers` processes (3) and keeps up to 96 windows
ready while the model trains. A worker starts tracing the image, then prepares the
labels on the CPU while the GPU works. The queue keeps commands in proportion to
what the pass has left, so scarce commands are spread over all its batches.

The GPU is shared. At batch 32 the model alone takes about 0.56 s per step; with 3
workers and 256 samples a step takes about 2.0 s on the M5 Ultra, of which about
0.3 s is waiting for data. 128 samples saves about 0.4 s per step.

## Checks and measurements

Scripts in `diag/render_speed`, on the Mac:

| Script | Question |
|---|---|
| `check_renderer.py` | Do images and masks match saved output of the old renderer? |
| `noise_study.py` | Is the difference from the old renderer only sampling noise? |
| `pattern_study.py`, `sampler_study.py` | Error, repeated patterns and time by sampler and sample count |
| `catalog_test.py` | Every training pile in one process: times, memory, retraces |
| `pool_bench.py`, `owner_profile.py` | Windows per second by worker count; where one worker spends time |
| `sampler_stats.py` | Windows per pass, coverage and batch mix |
| `train_bench.py` | Short training runs sharing the GPU, without checkpoints |
| `live_states.py` | New states of live piles, as RL needs |
