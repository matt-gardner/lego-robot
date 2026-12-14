# Packed transform scalar mirror — real performance signal, acceptance still blocked

## Result and disposition

A distinct source-local camera fix cuts the measured ten-camera callback median
from61.972ms to4.837ms (**92.2%**), with unchanged camera math and notifications.
Within its prospectively balanced cold/warm protocol, median ten-image render
improves **13.09%**, actual sixteen-slot dataset/tensor-consumer pipeline
**12.48%**. This is a useful root-fix signal, not just moving callback time.

**Do not adopt for training yet.** The separately frozen exact-image criterion
still fails. The stock installed renderer itself also fails its repeat. No
contract was relaxed, historical gate cleared, model run, optimizer updated,
teacher data admitted or task learning claimed. `FrameRenderer` default remains
stock `perspective`; both candidate selectors are explicit experiments only.

## Exact producing-layer change

Pinned Mitsuba3.9.1's `Endpoint::parameters_changed` updates the transform,
synchronizes its scalar mirror and makes it opaque. PerspectiveCamera performs
another transform update and DeviceType assignment to `field<>`; the latter
recursively slices its32 matrix/inverse leaves into the scalar mirror. DrJit
`jit_var_read` has a literal shortcut, but evaluated leaves invoke memcpy;
Metal device-to-host memcpy stages through shared memory and flushes(wait=true).

The packed candidate retains:

- The original ProjectiveCamera/Sensor/Endpoint call and first update/opacity.
- The original scale check and second `value().update()` arithmetic.
- All original projection/differential/importance-cache recomputation. It does
  **not** repeat the failed intrinsic-cache candidate.
- Every original scene/mesh/camera notification and key/order.

It changes only the second scalar-mirror copy: evaluate the same updated leaves,
pack32 float values into one contiguous array, store to host, reconstruct the
scalar transform through the public HostType assignment, then restore the
**original DeviceType transform graph** through its public `value()` reference.
The original updated graph, including AD identities, is retained rather than
replaced with host constants. No inverse-render AD gradient is consumed by this
forward-RGB path or claimed validated. Ray differentials *are* consumed and tested.

This mechanism and measured boundary reduction support targeting scalar-mirror
synchronization. They do **not** measure an actual32-transfer count, isolated
transfer/kernel cost or claim every leaf takes the evaluated branch. No shared
library/header/plugin was patched or global thread/error/config changed.

## Prospective controlled workload and cold/warm ledger

Frozen before launch: same original native04 pose tape, original geometry/
materials,320x240,64spp,depth12,seed1108+frame. Same sixteen last-B4 requests per
pass: ten fresh images and six existing per-env bounded history-cache hits.
Same full qpos/camera hashes; original transform/pixel ASTs remain exact.

This diagnostic predeclared a **new balanced warmup protocol**: both arms receive
two scene/material primes plus the same ten fresh requests before ABBA. All24
outputs/costs are retained. The usual eight per-pass primes are also retained.
Total72 fresh PNGs =24 cold/warmup +8 per-pass prime +40 measured. No slow first
measured image is discarded. This is **not** a controlled comparison to the older
rejected candidate's different priming protocol.

| Pass / ten fresh images | Full render ms | Update API ms | Consumed tensor pipeline ms | Camera callback ms | Mesh callback ms |
|---|---:|---:|---:|---:|---:|
| A0 stock | 383.744 | 110.874 | 415.758 | 59.091 | 45.467 |
| B1 packed | 389.421 | 65.011 | 420.423 | 4.653 | 53.947 |
| B2 packed | 372.137 | 63.088 | 401.704 | 5.021 | 52.244 |
| A3 stock | 492.482 | 128.030 | 523.614 | 64.853 | 56.333 |
| Median A | 438.113 | 119.452 | 469.686 | 61.972 | 50.900 |
| Median B | 380.779 | 64.049 | 411.064 | 4.837 | 53.096 |

- Median update API46.38% lower; full scene-update boundary42.88% lower.
- Median full render13.0866% lower; tensor pipeline12.4812% lower.
- Camera callbacks:10/pass; mesh164/pass; shape30/pass; scene10/pass.
- Callback type totals are disjoint direct calls. API contains callbacks and the
  parent notification loop; do not add inclusive parent/child times.
- Two passes per arm, not a statistical sweep. B1 is slightly slower than A0
  end-to-end; substantial sequential variation remains visible in A3. This is a
  descriptive controlled signal, not an independently replicated throughput claim.

| Cold/startup component | Stock seconds | Packed seconds |
|---|---:|---:|
| Renderer constructor | .026952 | .023264 |
| All12 initial cold/warmup renders | 1.417745 | 1.637373 |
| All4 per-arm pass-prime renders | .599787 | .146140 |
| Both measured tensor pipelines | .939372 | .822127 |
| Disjoint cold+warm core total | **2.983856** | **2.628905** |

Whole producer job wall14.029903s includes ray checks, PNG persistence, dataset
setup and JSON work, which the per-arm core excludes. The managed launcher
terminal arrives at15.651329s, rc0. There are only real initial/terminal mirror
receipts because runtime is below20 seconds; no periodic event was fabricated.

Packed initial cold/warmup rendering costs an extra.219628s. Including constructor,
extra startup is.215940s, divided by.058622s median measured pipeline savings gives
~3.68 such sixteen-slot passes (**four passes**) to amortize. This extrapolation
assumes the observed warm savings persist and is **not a training throughput or
learning claim**. The separately observed pass-prime variation is not silently
folded into that simple break-even model.

## Correctness, identity and failed exact-input criterion

Scalar CPU and then Metal controls both passed **typed/raw byte equality** for
installed/reference/packed camera outputs:26 invalidation cases x25 pixels x29
fields. This strengthens the previous candidate's numeric-only comparison.
Fields include rays, ray differentials, projection, direction/importance response,
actual device world/inverse matrices and scalar camera bbox. All original case
classes remain:13 transform updates, fov/near/far/principal offsets, film/crop,
empty/unknown/mixed keys, scale rejection. The same pack/unpack executes in scalar
CPU controls, not an unexecuted JIT-only branch. Checksums of complete typed/raw
output populations are retained per case. Every value is finite. The independent
analytic pinhole falsifier remains separately bounded, not an equality relaxation.

The **strict image/tensor pair criterion still fails** against A0:

| Pass | Differing images /10 | Changed uint8 channels total | Largest change | Max changed channels/image |
|---|---:|---:|---:|---:|
| B1 packed | 6 | 11 | 1 | 3 |
| B2 packed | 8 | 18 | 1 | 3 |
| A3 stock repeat | 8 | 13 | 1 | 3 |

These populations do not demonstrate identical causes. They do falsify stock
byte-repeatability for this request population under these identities. The
separate contract proposal explicitly preserves this failed gate and calls for
independent geometry/appearance falsifiers and new prospective qualification.

All64 requested slots hash-match their actual freshly rendered or originally
allowed bounded-cache tensor, then match the stacked B4xH4xCx240x320 consumer.
No stored image fallback exists. This is actual dataset/tensor-assembly
consumption, **not an actual policy/model/optimizer input claim**. No normalization,
command/target, history, model, batch, physics or training eligibility changed.

Original native04 binary `b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c`
is pinned, not merely version0.4.0. All original geometry/profile/qpos/camera pins
match. Installed Mitsuba camera SHA393d404d... and97 distributed upstream headers
remain unchanged. Source/build/compiler/dependency/library/binary identities and
separately built reference control are included; no binary-source identity beyond
what those checks establish is invented. Owned environment's unavailable-LLVM
initialization message is retained; scalar and Metal are explicitly selected.

## Reproduction and immutable evidence

Source checkpoint **b1c593a** on `helper/live-render-8c1ea11f` in the independent
checkout `/Users/matt/lego-render-helper-8c1ea11f`. No main push/shared checkout edit.

`DATA=/Library/MgardnerWeb/private/data/lego-robot-data` on native Mac.

`DATA/outputs/packed-perspective-render-v1/` contains:

- `source-prelaunch.bundle` (delta after c8a0765), full `source-prelaunch.tar`;
- `packed-perspective-build-v3/build_identity.json`, both owned plugin binaries,
  `cpu_camera_checks.json`; `cpu_checks.txt` (20 passed, four GPU tests deselected);
- `packed-perspective-cpu-v1/cpu_preflight.json`: frozen source/request/profile/
  native identities, acceptance rules and72-image budget before launch;
- `prepared.json`, `managed/{trainer.log,local_process.json,remote_status.json,
  sync_status.json}`, `managed_launcher_output.txt` (real initial/terminal refresh);
- `runtime-output/live_input_training.json`: all raw timings/events,72-image
  ledger,64 consumer records/hashes, exact-difference populations;
- `runtime-output/metal_camera_checks.json` and all72 genuine fresh PNGs;
- `report.md`, `portable-contract-proposal.md`, final source bundle.

Build requires the pinned Mitsuba3.9.1 checkout plus the explicitly pinned
nanobind/robin-map/cmake-defaults submodules. Commands:

```sh
.venv/bin/python scripts/build_guarded_perspective.py --candidate packed \
  --upstream /path/to/clean/mitsuba391 --output outputs/owned-packed-build
.venv/bin/python scripts/check_guarded_perspective.py --candidate packed \
  --plugin-root outputs/owned-packed-build --output outputs/owned-packed-build/cpu_camera_checks.json
```

Only launch the prepared render diagnostic through persistent
`scripts/sync_gpu_dashboard.py --local --launch-command ...`, never a bare GPU
producer. Reconcile receipts/processes before any new run. These instructions do
not authorize another campaign or adoption of this candidate.

## Next boundary / decision

With camera synchronization reduced, mesh callback wall (~53.10ms median/ten
images) dominates update notifications. Tagged `Mesh::recompute_bbox` uses
`device_reduce_bbox`, which evaluates per-mesh reductions, migrates min/max and
synchronizes per mesh. This is a concrete source-level next hypothesis, **not a
measured exclusive bbox/kernel/BVH attribution or permission to skip normals**.
The next useful experiment would first isolate that reduction/readback versus
other mesh work, preserving all geometry/callbacks. No follow-up GPU experiment
or broader library patch is part of this handoff.

The immediate practical blocker is contract acceptance: see
`portable-live-render-contract-proposal.md`. Historical cross-host FK/label
identity and unclassified Accelerate warnings remain unresolved independently
of this successful same-host camera/ray control and measured performance signal.
