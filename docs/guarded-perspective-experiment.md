# Guarded perspective camera — rejected, not a production speedup

## Decision and population

The isolated `so101_perspective_guarded` candidate is **rejected**. Do not select
it for training. Default `FrameRenderer` remains the installed `perspective`
plugin. Its narrow optional selector exists for reproducible experiments only.
No stored RGB, lower quality, skipped requests, model changes, physics fallback,
teacher admission or historical gate changes were used.

One completed native-Mac Metal ABBA job tested the original last-B4 workload:
16 history requests/pass, ten fresh images and six existing per-environment
batch-local cache hits; four passes, 40 workload images + eight priming images.
Original 320x240, 64spp, depth12, seed1108+frame, native04 pose tape, original
geometry/material/profile and same-host qpos/camera hashes are frozen in CPU
preflight. Zero native steps, policy/model calls or optimizer updates.

## Controlled result (all ten images / all sixteen slots per row)

| Pass | Mode | Full render ms | Update API ms | Consumed tensor pipeline ms | Camera callback ms |
|---|---|---:|---:|---:|---:|
| A0 | installed | 509.695 | 183.849 | 548.309 | 92.889 |
| B1 | guarded | 649.426 | 121.412 | 681.353 | 61.316 |
| B2 | guarded | 537.308 | 129.079 | 569.727 | 64.526 |
| A3 | installed | 417.698 | 114.103 | 450.449 | 59.648 |
| median A | installed | 463.696 | 148.976 | 499.379 | 76.268 |
| median B | guarded | 593.367 | 125.245 | 625.540 | 62.921 |

Median full render is **27.96% slower**, consumed tensor pipeline **25.26%
slower**. A lower median update-API boundary (15.93%) is not an end-to-end gain.
The warmed A3 camera is already faster than either candidate pass. The claim
that removing unchanged intrinsic recomputation materially improves this workload
is unsupported. ABBA has two passes per arm, not a statistical sweep; substantial
first-image and sequential variation are preserved, not trimmed out.

Camera, Mesh, Scene and Shape callbacks are direct disjoint timed calls. Update
API contains these calls and their notification parent loop; never add them.
Mesh totals A0/B1/B2/A3: 80.067/53.154/57.288/47.189ms (164 callbacks/pass).
Camera is ten calls/pass. All original callbacks/order remain in place. These
are opaque boundaries, not measured exclusive GPU kernel or BVH costs.

### Exact-input acceptance also fails

Compared with A0, B1 differs in 12 uint8 channels across five images, B2 in seven
channels across five images, A3 (the unmodified installed plugin repeated) in
12 channels across nine images. Every difference is magnitude one. These are
observations, **not an approved tolerance or proof of a benign cause**. The
predeclared exact image/tensor criterion remains failed. The repeated baseline
itself is not byte-repeatable on this population. No candidate action-equality
claim follows and no policy was run.

All 64 history-slot hashes are checked against the actual fresh renderer tensor
or original bounded cache entry, then against the stacked B4xH4xCx240x320 tensor.
That is a real dataset/tensor-assembly consumer, **not a model/optimizer consumer**.
The measured pipeline includes pose mapping/FK, rendering, preprocessing, record
hashing, stack and provenance verification. PNG persistence is outside it.

## Candidate and source controls

The candidate preserves original C++ ray, differential, projection and
importance implementations. It only avoids intrinsic recomputation after a sole
`to_world` update and at least one full original update. Empty, mixed and unknown
keys take the full original path; scale rejection and base notifications remain.
The first original update is retained because constructor-time constants need
not behave like subsequent opaque JIT inputs. No installed library was edited.

Pinned upstream Mitsuba3.9.1 commit `478e193a183c21723f4a8251afc3ad29a8da4c5e`,
`perspective.cpp` SHA `9e264a45f38e2bd05b979e531a7034dba8369c3662ce2f4ebafac24a453f5d8f`.
Every distributed upstream Mitsuba header matches the installed wheel. Installed
camera SHA `393d404d4fdefa48ca5528dff434bb83922aa99047198a39fd9eaefeb825aba8` matches the
old diagnostic. Compiler AppleClang21 matches wheel config; all build commands,
headers, dependency commits, library hashes and compiler version are retained.
This does **not** prove binary-identical upstream source for the installed camera;
a separately built unmodified reference controls that uncertainty on tested rays.

Scalar CPU and then Metal checks compare installed/reference/guarded cameras over
26 cases x25 pixels x25 exposed fields, including ordinary rays, ray differentials,
projection and sample-direction/importance response. They cover 13 extrinsics
updates, fov, near/far, principal offsets, film size/crop size/crop offset,
empty/unknown/mixed keys and scale rejection. All passed exact element equality
without tolerance. This comparison uses NumPy array equality, not a signed-zero
raw-byte audit. Independent double pinhole direction check has maximum scalar
error 4.35153e-8 versus an explicit 2e-6 float32 analytic bound; this separate
falsifier does not relax the triple-equality criterion. No Mitsuba inverse-render
AD gradients are consumed by this forward-RGB training path or claimed tested.

The original `_cache_mesh`, `_update_scene` and `_pixels` ASTs remain exact.
`render` differs only in the explicit sensor selector and its invalidation key.
Native package version alone was insufficient: CPU preflight rejected the adopted
native04 Mac build `b04eae...`, then pinned the frozen tape's actual bounds build
`b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c`.
No native dynamics run used either build.

## Preserved failures and launch receipts

1. Generic C++ compile options failed the scalar reference control at pixel(0,.5),
   ray.maxt 19.891157150268555 vs19.891159057617188. Exact criteria were not relaxed.
   Pinned upstream cmake-defaults establishes `-ffp-contract=fast`,
   `-fno-math-errno`, `-fno-trapping-math`, `-mcpu=apple-m1`. The final build uses
   those flags (not reassociation fast-math); the original wrapper/hash/flags and
   failure text are archived. Missing nanobind/robin-map includes were corrected
   before a usable build, without changing libraries.
2. Initial managed v1 attempt failed before any images at10.456s: dynamic Metal
   Vector2u was used for scalar film.size. The three-line **test-only** fix selects
   ScalarVector2u/ScalarPoint2u; scalar CPU output is byte-identical to pre-fix.
   Original failed job/terminal error/source bundle remain unchanged.
3. Unique managed v2 completed rc0 in18.475s. Both attempts used persistent
   `sync_gpu_dashboard.py --local --launch-command` with20-second mirroring and
   verified initial refreshes. They were shorter than20 seconds; only real initial
   and terminal mirrors exist, not an invented periodic event. Old PID was dead
   and no existing trainer found before the harness-only continuation.
4. Initial naive evaluation-coalescing idea was rejected from source inspection:
   SceneParameters.update already schedules every parameter before callbacks.
   No Metal job was spent moving that synchronization boundary.

The owned environment emits `jitc_llvm_init(): LLVM API initialization failed` on
Mitsuba import (no usable system LLVM library). No global config/error/thread
settings or library installation were changed to suppress it; scalar CPU and
Metal are explicitly selected. It is not a MuJoCo matmul-warning diagnosis.

## Durable handoff

`DATA` means `/Library/MgardnerWeb/private/data/lego-robot-data` on native Mac.

- `outputs/guarded-perspective-render-v1/`: prelaunch source bundle/archive,
  upstream archive, original generic-failure wrapper/binaries/flags/failure,
  build-v3 CPU/build identities, frozen CPU workload, failed managed v1 receipts.
- `outputs/guarded-perspective-render-v2/`: harness-fix bundle, full source archive,
  corrected CPU preflight, prepared launch JSON, terminal managed receipts/log,
  full runtime output/48 fresh PNGs, this report and final source bundle.
- Source commits: `fa0fc3f` (experiment), `b5a93ee` (test-only scalar film fix).
- CPU regression result:18 passed, four GPU/image tests deliberately deselected.
  Parent Linux portable tests are separate, not claimed executed here.

No main push. Parent independently integrates/validates/publishes. Historical
cross-host exact dynamic labels remain blocked upstream at FK; none of these
same-host render checks qualify data or establish task learning.

## Next bounded root-fix target

The unchanged warm camera path remains ~59.65ms/ten calls. Pinned upstream
`Endpoint::parameters_changed` already updates `m_to_world` and makes it opaque;
PerspectiveCamera then updates it **again**, assigning a DeviceType transform to
`field<>`. `field.h` makes a scalar mirror via recursive `dr::slice`, whose JIT
leaves call `jit_var_read`. This supplies a concrete next source-local hypothesis:
scalar-mirror transfer/redundant transform evaluation rather than constant
projection work. The exact Metal transfer cost/count still needs measurement;
32 transform leaves do not establish32 GPU transfers (literal branches exist).
A conservative contiguous mirror copy must preserve both original device graph
values and scalar mirror, all math, invalidation and callbacks. No such follow-up
optimization or GPU run is included in this rejected candidate result.
