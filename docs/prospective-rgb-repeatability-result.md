# Prospective RGB repeatability experiment — narrow hypotheses supported, no adoption

## Result

The one commissioned **actual GPU population** completed on native Mac Metal:
27 fresh images,12 measured positive stacked-tensor slots,216 positive primary
rays and1296 source-material value checks. Every frozen experimental hypothesis
was supported on the declared three VIEW states. All deliberately wrong controls
were rejected. No image, state, seed or unfavorable result was dropped/retried.

This is **not production acceptance**, not a universal renderer-noise bound,
not model/optimizer consumption, not task learning, and not a historical gate
waiver. Old exact-image failures and cross-host exact-label/old warning blockers
remain. Even this new population is not fully byte-identical across repeats.

## Frozen population / unchanged quality

Original source familyd6c4d286... remains **TRAIN**, not VAL. FIRST/MID/FINAL of
seed101 command001 VIEW were held out **only from the previous rendering
benchmark**, not unseen task/training data. Original portable states, all17
assets, XML/material/source-frame hashes and named complete qpos mapping are
pinned. Original dynamics source Linuxnative04a84140... is recorded truthfully;
no local/foreign native snapshot restore or dynamics step was used.

Actual frames0/30/60, seeds1108/1138/1168; unchanged320x240,64spp,path depth12,
tent filter, all original material/lighting/exposure/integrator settings. Same
owned packed-camera binary measured previously, with stock perspective control.
High-precision local-operand geometry/source-arm comparisons passed CPU before
new images; rendering uses actual local FK, not the reference output.

Frozen source7224228 and protocol SHA
`e34ad6cec2093184a6a5b91fb0ac298389c189c467027e0c0ce78eb00999799e`
were published and independently inspected by the coordinator before the actual
GPU population. No ceilings/order/source/quality changes followed outcomes.

Balanced order A0stock,B1packed,B2packed,A3stock, each with FIRST/MID/FINAL and
one pre-pass FINAL prime. Eight symmetric warmup images, four primes,12 measured
positive images and three deliberate fresh negative images =27. Stale-image
negative is a comparator using already fresh in-memory images, not a training
input substitute. Actual CHWfloat32/255 tensors are checked at stacked assembly;
there are no policy/model/optimizer calls, normalization fitting or admissions.

## Every predeclared image and target-region comparison

| Comparison | FIRST changed channels | MID | FINAL | Maximum channel change | Any target ROI change |
|---|---:|---:|---:|---:|---:|
| A3stock / A0stock | 4 | 2 | 1 | 1 | 0 |
| B1packed / A0stock | 3 | 2 | 1 | 1 | 0 |
| B2packed / A3stock | 4 | 1 | 2 | 1 | 0 |
| B2packed / B1packed | 5 | 1 | 0 | 1 | 0 |

All twelve full-image comparisons AND twelve fixed target ROIs satisfy all
prospective ceilings: max1 uint8, changed fraction<=1e-4, normalized MSE<=1e-9.
These remain **experimental hypotheses**, not adopted tolerances. The small
fixed ROIs implied zero changed channels before the run; all were in fact exact.
Pairwise changed-channel counts are not independent events or a causal diagnosis.

Target ROIs, derived from all72 real local target vertices with a predeclared
2px guard, were FIRST[250,126,273,149],MID[210,124,229,146],FINAL[173,117,190,139].
No post-image mask, moved ROI, favorable pixel subset or target-size reduction.

## Independent geometry / actual source material controls

All216 fresh primary ray observations on the12 measured positive images match
frozen independently computed geom/body IDs and hit/miss status. Maximum errors:

| Quantity | Observed maximum | Predeclared experimental ceiling |
|---|---:|---:|
| Unit direction component | 1.2163331564174484e-7 | 2e-6 |
| Near-origin component | 1.1861870763407723e-8m | 2e-6m |
| World hit Euclidean | 5.026884826322446e-7m | 1e-5m |

All1296 material checks (108 values/image x12) match source roughplastic RGB,
alpha and eta as float32 values, including caps. No image similarity score is
used instead of geometry/material identity. Independent CPU intersections use
actual visible mesh triangles and analytic primitives, not tessellated sphere/
cylinder approximations or foreign captured FK operands. No edge ray was replaced.

**Executed population clarification:** the frozen source/pass logic checks
primary/material controls on the12 measured positive images. It does NOT run
those controls on eight warmups/four primes. Protocol prose saying 'every normal
image' was imprecise relative to that explicit pass quantification; do not inflate
216 rays to432 or claim those additional images independently geometry-qualified.
Their PNG/actual tensor hashes are still preserved and verified. This limitation
is disclosed, not repaired by rerendering or changing the frozen source.

## Every deliberate wrong control fails

| Negative | Full changed channels | Maximum channel change | Target changed channels | Independent falsifier |
|---|---:|---:|---:|---|
| FIRST camera worldX+1cm | 189974 | 202 | 1543 | Primary geometry fails |
| FINAL target material black | 4210 | 177 | 881 | Source-material control fails |
| FINAL target geom worldX+1cm | 9008 | 121 | 1106 | Primary geometry fails |
| FIRST RGB stale for FINAL comparator | 217676 | 166 | 1102 | Full/target repeatability fails |

Wrong camera/geom states keep qpos unchanged and are explicitly marked negative,
not accepted poses or source corrections. Black material is compared against
restored immutable source material, not the intentionally wrong input itself.
Model material arrays are restored. No negative image is passed to a genuine
model/optimizer or used to change a task grade.

## Launch receipts / preserved initial failure

Initial managedv1 attempt stopped rc1 after3.414s **before run/camera GPU gate or
any images**. Fresh CPU recomputation identified exactly two relative-versus-
absolute plugin-path strings; both binary hashes and every other protocol field
matched. No source or hypothesis change was necessary. Managedv2 uses the same
relative plugin-root argument as the frozen protocol under the same explicit
owned cwd. V1 failure/receipts/protocol remain intact; no output existed to select.

Actual managedv2 completed rc0 at22.276185s. Initial refresh at.004889s,
real20.092669s refresh and terminal mirror are all retained. Producer wall
18.652852s excludes some pre-run preparation/launcher overhead; do not substitute
it for managed elapsed time. The persistent owned dashboard launcher was used.
Producer PID16809 is dead; no GPU process remains from this experiment.

## LLVM initialization warning is PRESENT, not suppressed or 'warning-free'

Trainer log retains:

`jitc_llvm_init(): LLVM API initialization failed ..`

This is distinct from the old NumPy/Accelerate arithmetic warnings. No claim that
the entire run is warning-free, and no global library/error/thread/configuration
change was made to hide it. Read-only inspection only, no rerender:

- Mitsuba import explicitly imports DrJit.
- Pinned DrJit `src/python/main.cpp:70-76` adds compiled backend LLVM to the
  discovery mask and:246 calls `jit_init_async(backends)`.
- DrJit-core `src/llvm_core.cpp:82` contains the exact warning and returnsfalse
  for unavailable LLVM API initialization. The same string is present in the
  frozen owned `libdrjit-core.dylib`. Source inspection explains a backend-
  discovery warning path; it is not a native execution/kernel trace.
- Actual recorded camera controls select **metal_ad_rgb**. Both renderer
  constructors explicitly request that variant. The frozen `FrameRenderer.render`
  checks `mi.variant()==self.variant` on EVERY image call and raises otherwise;
  all27 return successfully. There is no source fallback/exception-retry path to
  LLVM. This verifies selected-variant consistency/no LLVM-render fallback path
  from source+receipts, not a hardware profiler attribution.

All frozen source/input/backend pins are rehashed after the bounded run. These
checks do not diagnose or clear old projection warnings, prove universal
cross-host equality, or qualify another native dynamics build.

## CPU artifact audit / recovery

`audit_live_rgb_repeatability_result.py` independently reconstructs all27 PNG pixel
hashes and all27 CHWfloat32/255 hashes,12 actual positive stacked slots, all216
positive primary metrics/IDs and1296 float32 material value comparisons. It
recomputes image/ROI decisions from exact integer squared differences rather than
trusting recorded MSE means. All checks pass. JSON material numbers roundtrip to
float32 exactly; the actual dtype assertion lives in executed source, not a
separate JSON dtype field. Negative raw outputs remain in the original result.

`DATA/outputs/prospective-live-rgb-repeatability-v2/`:

- `runtime-output/`: all27 PNGs and full `live_input_training.json`;
- `frozen_protocol.json`, `source.bundle`, `source.tar` (exact executed7224228);
- `prepared.json`, `managed/`, `managed_launcher_output.txt` (all real refreshes);
- `helper-artifact-audit.json`, `report.md`, final report/auditor source bundle.

The V1 sibling retains the pre-GPU path-spelling failure and original protocol/
source inspection. Source geometry audit checkpointe5c7851 and earlier packed
performance/rejection bundles remain separate and recoverable. No main push.

## What remains unqualified / next decision

Near-clip/occlusion/target-boundary adversarial populations, other families/tasks/
seeds/platforms and actual policy/optimizer consumption remain **UNQUALIFIED**.
The original CPU projection warning cause and historical exact-label gate remain
separate blockers. This single3-state experiment cannot commission its own
adoption, new training, further GPU qualification or universal tolerance contract.
Coordinator independently audits results and decides the next bounded stage.
