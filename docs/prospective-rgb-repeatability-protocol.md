# Prospective forward-RGB repeatability qualification EXPERIMENT v1

**Not production acceptance or adoption.** Old strict image/label failures remain.
This protocol is frozen before new Metal images. Any failed declared hypothesis
is preserved; no post-outcome favorable subset, threshold adjustment or retry to
select acceptable images. No learning/data-admission/model claim follows.

## Population and source

Exactly FIRST/MID/FINAL actual states from seed101 command001 VIEW:

| State | Actual source | Frame / render seed | Independent target ROI xyxy |
|---|---|---|---|
| FIRST | row0pre / tick0 | 0 /1108 | [250,126,273,149] |
| MID | row30pre / tick6000 | 30 /1138 | [210,124,229,146] |
| FINAL | row59post / tick12000 | 60 /1168 | [173,117,190,139] |

Source input SHA5554fdcb338ab6e52630fb5028dfe77a7febac48ca5afdca9f8c69d466fe94d0,
plus an explicit frozen frame-index companion. Original family
`d6c4d2867152aea6ce2c271fe9aa02d50d98326c526209935f7e503af52f4aa6`
remains **TRAIN**. Held out from the previous rendering diagnostic ONLY, not
fresh/unseen task data, not held-out trainingVAL. No split/grade/admission changes.

Every portable state is rehashed and checked against its exact original frame
source/endpoint. Original XML/17 assets/material references and source metadata
are pinned. Original physics source is native04 Linuxa84140..., recorded
truthfully; no native restore/step or interpretation as the local Mac binary.
Complete local float64 qpos uses the actual joint/body-name mapping and offsets.
Local real FK remains rendering input; no foreign FK/world/camera substitution.

Unchanged complete profile from the earlier controlled original renderer:
320x240,64spp,path depth12,tent filter, independent sampler, exposure1.5,
seed1108+actual frame. All other material/lighting/integrator values are included
verbatim in frozen JSON. Stock perspective versus the exact previously measured
owned packed-camera binary; no additional rendering optimization.

## CPU prerequisites and independent geometry

-80-digit local-operand reference from `camera_geometry_audit.py`, not MuJoCo FK
or NumPy/BLAS as reference. Complete body/geom/camera translation, orientation,
rotation-entry and orthogonality checks on these three poses.
-Experimental prerequisites: translation<1e-9m, orientation<1e-8rad,
rotation-entry/orthogonality<1e-9. These are experimental prerequisites, not
production tolerances or historical gate changes.
-Actual source native arm poses are COMPARISONS ONLY against that independent
reference: all six links per pose. Measured maxima before freeze are1.95e-16m
translation and3.72e-16rad orientation. No universal/native04 adoption claim.
-Target ROI derives from all72 real target-cell vertices, independently projected
and expanded by a predeclared two-pixel guard/clipped to image. Not a post-image
segmentation mask or proxy box. Every ROI is nonempty.
-Exactly18 independent primary rays per pose: fixed9-point image grid plus fixed
9-point target-ROI grid. CPU intersections use actual compiled visible mesh
triangles and analytic box/sphere/cylinder/table/light primitives, with explicit
float64 arithmetic and no approximate primitive tessellation or BLAS dot/matmul.
All54 rays are frozen with expected geom/body IDs, world hit/direction/near origin.
Target is hit by7/8/8 of those rays for FIRST/MID/FINAL respectively.
-Ten geometry tests plus eleven metric/analytic-ray tests passed CPU. The
experiment source also catches/reports failures and persists every fresh output
before any subsequent GPU control could fail. A missing-sys-import CPU harness
error was caught before rendering and fixed, not a GPU retry.

## GPU order and actual fresh consumption

Before images, rerun installed/reference/packed camera controls:26 cases x25
pixels x29 typed/raw fields including world/inverse/scalar bbox and all prior
invalidation/differential cases. No exact equality relaxation.

Warm BOTH stock and packed renderers in state order FIRST,MID,FINAL,FIRST:
eight real images, preserved. Then balanced pass order:

1. stock_A0: prime FINAL, then FIRST,MID,FINAL.
2. packed_B1: prime FINAL, then FIRST,MID,FINAL.
3. packed_B2: prime FINAL, then FIRST,MID,FINAL.
4. stock_A3: prime FINAL, then FIRST,MID,FINAL.

Twelve measured normal images plus four primes plus eight warmups=24 normal
fresh images. Three deliberately wrong fresh negatives make **27 total**.
No stored RGB input, no cross-batch/history cache or dropped requests. Every
fresh RGB is converted by actual CHWfloat32/255 preprocessing and hashed. The
normal passes consume twelve actual slots through stacked tensor assembly;
**not a policy/model/optimizer boundary**. No training or normalization fitting.

## Frozen experimental hypotheses

### Per-image AND target-region repeatability

Compare A3/A0 (stock repeat), B1/A0, B2/A3 (balanced stock/candidate), B2/B1
(packed repeat), separately for all three states: twelve image pairs and their
fixed target ROIs. Preserve exact byte status, changed-channel count/fraction,
max uint8 difference and normalized MSE, plus every original PNG.

All metrics in EVERY full image AND ROI must satisfy:

- maximum channel difference <=1;
- changed-channel fraction <=1e-4;
- mean squared(channel difference/255) <=1e-9.

These are **experimental hypotheses, not justified universal noise bounds or
production acceptance**. Any single violation falsifies this experiment.
The small fixed ROIs imply zero changed channels under these ceilings; this
strict consequence is prospective, not adjusted after seeing outputs. Whole-image
MSE also limits unit differences more tightly than the fraction bound. Neither
metric can hide a target-local failure in the larger background population.

### Independent primary-hit/depth/material control

For every normal image:18 fresh sensor rays intersect the actual Mitsuba scene,
then compare against frozen independent CPU expectations:

- exact geom AND body IDs / exact hit-miss status;
- maximum unit-direction component error <=2e-6;
- maximum near-origin component error <=2e-6m;
- world-hit Euclidean error <=1e-5m.

These Float32-versus-float64 geometry envelopes are explicit experimental
hypotheses, not hidden label tolerances. No edge pixel is dropped or replaced
if a geom-ID/rounding boundary causes a mismatch. Actual hits/origins/directions
and all per-ray results are preserved. Independently validate every visible
roughplastic/cylinder-cap source RGB/alpha/eta as exact float32 parameters,
not only a whole-image similarity score.

### Deliberately wrong negatives must fail

1. FIRST camera worldX+0.01m, keeping qpos unchanged: fresh wrong image and
   independent primary-ray controls must detect the error.
2. FINAL target material black: fresh wrong image and immutable-source material
   parameter control must detect the error. Original model values restored.
3. FINAL target geoms worldX+0.01m, keeping body/qpos unchanged: fresh wrong image
   and independent primary control must detect the error.
4. Compare FIRST fresh RGB as if stale for FINAL **in a negative comparator only**;
   never feed it to a genuine consumer/model. Per-image or ROI ceiling must fail.

Wrong states are explicitly labeled negatives, never accepted inputs or source
corrections. They do not change the normal quality/profile/operator. Normal
pinned source/model/backend files are rehashed after the bounded job.

## Limits left explicitly UNQUALIFIED

Three natural states of one VIEW trajectory do not cover near-clip, occlusion or
target-boundary adversarial populations. Those remain unqualified contract
requirements, as do other families/tasks/seeds/platforms and actual policy/
optimizer consumption. No universal repeatability contract can be adopted from
this one experiment, even if all hypotheses pass.

The original projection helper is not called, so its unclassified warnings and
historical cross-host exact-label gate remain separate blockers. New warning-free
high-precision calls cannot clear them. Nearclip/projection/material/ray checks
must not be cited as MuJoCo dynamics parity or task learning.

## Frozen artifacts and launch discipline

`DATA/outputs/prospective-live-rgb-repeatability-v1/` contains the exact source
checkpoint/bundle/archive, CPU tests, frozen protocol, owned backend/source pins
and managed prepared JSON. No new GPU execution until coordinator has the frozen
protocol/source checkpoint for inspection.

Use persistent `scripts/sync_gpu_dashboard.py --local --launch-command` with20s
mirroring, verify first real refresh and preserve terminal/initial receipts if
shorter than20s. Reconcile all old producer receipts/PIDs before launch. The
bounded job has no policy/optimizer/native dynamics and no retry/sweep permission.
