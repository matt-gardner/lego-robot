# Rendering a recorded observation in memory

Set `PYTHONPATH` to `src`. The renderer is CPU-only: use `mitsuba==3.9.1`, `drjit==1.5.0`, `numpy==2.2.6`, `scipy==1.18.1`; set `DRJIT_LIBLLVM_PATH` to the installed LLVM library if not found automatically. The tested ARM64 path is `/usr/lib/aarch64-linux-gnu/libLLVM.so.20.1`. Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; the rendering profile uses 4 threads. A single serial worker owns each mutable scene. Do not fork an initialized renderer; use `num_workers=0` or initialize after worker spawn. Process-level `llvm_ad_rgb` is selected by `open`.

```python
from so101.live_dense_photo import RecordedPhotoRenderer

r = RecordedPhotoRenderer.open(episode_dir)
source = r.render_source()          # uint8 RGB, (300, 400, 3), fresh array
command, binding = r.command, r.grounding    # grounded command on this source
wrist = r.render_wrist(source_observation_index)  # (240, 320, 3), fresh array
```

Pass **original recording observation indices**, not compact row numbers, controls, or timestamps. The consumer owns trimming, batching, split/family provenance and admission. No adjacent frames are assumed; repeated requests rerender the named state using the same sample seed. Source always comes from tick 0 and is cached in memory after first use. Neither API reads nor writes frame images. The module reads only `episode.npz`, `reference_receipt.json`, `public/public_command.json`, `public/source_binding.json`, LDraw CAD, and the packaged rig/profile. Immutable assets come from `$SO101_LDRAW_SOURCE/{complete.zip,ldraw/LDConfig.ldr}` or the shared default path. Select `SO101_LDRAW_SOURCE` explicitly after extracting a portable package.

`dense_arm_visual_v1.npz` is a one-time visual import from the same SO-101 fixture as the reference render. Runtime composes baked local mesh transforms and camera mount with recorded Rust link world poses; no MuJoCo, robot dynamics or pose reconstruction from actions. Source grounding uses direct named-instance ray intersections; no artificial goal for unary commands. Returned source/wrist values are sRGB, not linear floats. Hash `image.tobytes(order='C')` to compare RGB rather than container/PNG encoding.

`scripts/prove_live_dense_photo.py EPISODE RECEIPT --indices I J` opens once, requests the frozen source plus two different original states at 1024 spp, checks shape/type and that source stays frozen, and writes only a JSON proof. This is intentionally a small integration test, not a bulk image producer. For strict appearance reproducibility, keep the same Mitsuba/DrJit/platform and profile; numerical rounding can differ between hosts.
