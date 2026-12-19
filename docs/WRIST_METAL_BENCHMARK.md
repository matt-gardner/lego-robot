# Fresh wrist renderer: matched Metal handoff

The runnable pin is `7856386ae7da7a37d001bf7532b0797fe9499ee0`, based on corrected entity trainer `927ca9297e0ae7237705daedfb49443a0f16e713`. The opt-in switches are off by default. No trainer changes. Native owner confirmed the clean host checkout at exactly this pin; no Metal timing or equivalence claim until native receipts arrive.

The `A` path retains the corrected scene's individual roughplastic materials and full shading intersection for labels. `B` reuses exactly equal roughplastic material objects within a scene (never across scenes), and uses only the first hit's instance and distance for the existing oriented mask/occlusion computation. Integrator, calibration, meshes, prints, scene poses, sampling seed, film and conversion are unchanged. Neither path reads images from disk. Every `mi.render` is 320×240, 1,024 samples/pixel, path depth 12, 256 samples/pass on Metal. Frame seeds are 1108 + source frame. Reference pixels are held only in memory to compare output, never to supply a new observation.

In a clean checkout with the native training owner's Mitsuba 3.9.1 environment, only at a separately coordinated GPU-idle boundary:

```sh
export PYTHONPATH="$PWD/src" SO101_LDRAW_SOURCE="$DATA/lego-canonical/pieces/source"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
row="$DATA/outputs/overnight-20261218/E/E-000-1733-view"
"$PY" scripts/bench_dense_metal.py "$row" --mode online --frame 53 --online-count 3 --order AAB
"$PY" scripts/bench_dense_metal.py "$row" --mode sft --frame 53 --order AB
"$PY" scripts/bench_dense_metal.py "$DATA/outputs/overnight-20261218/E/E-heldleaf-1736-place" --mode labels --frame 358 --order BA
```

Online chooses the duration of the next recorded control advance based on the fresh prior observation; it is a renderer-boundary test, not a closed-loop policy or physics step. SFT explicitly computes labels for frames 53–103 and RGB for 50–53. Repeat `BA` in a fresh process for order sensitivity; A/A measures stock repeatability, not permission to loosen the exact gate. Peak process RSS is process-wide high-water, not per-arm GPU memory. Emit measured per-frame, per-label and whole-window times; compare first observation and subsequent moving observations separately. A difference of one code or any mask/geometry difference gives final exit code 2. A missing or incomplete arm is not evidence of speed or equivalence.

## Container correctness only

On Mitsuba 3.9.1 LLVM, `scripts/bench_dense_labels.py .../E-heldleaf-1736-place --frame 358 --count 3 --order AB` returned `exact_frames=3, passed=true`. Both arms matched all two-role binary masks pixel for pixel, visible-mask and projected-center oriented box features, depths, validity and visibility. At frames 358/359/360, the visible target occupied 2,728 pixels in all three observations and the destination occupied 1,476/1,533/1,527 pixels. These are CPU correctness observations only, not a Metal performance or image-parity result. No CPU timing campaign is active.

## Source delivery

Shared immutable artifact: `outputs/wrist-metal-render-benchmark/wrist-metal-7856386ae7da.bundle` under the canonical data directory, SHA-256 `44ef982bab2e6c6a8b1652ba03288877c8488b34a223f4dbd46ecafa69b9ba26`. `git bundle verify` requires base `927ca929`. Only the existing native training owner schedules the actual Metal comparison; no deployment or trainer restart is requested.
