# Extended LOCAL-R3 CPU controls — four actual commands plus honest adversaries

This extends the separately preserved actual22 checkpoint. It does NOT replace
or weaken its population, historical labels/gates, source R3 component or any
training/grade/admission setting. No new GPU experiment has run in this phase.

## Exact population retained

-3 actual VIEW states,3 actual GRASP,3 actual PLACE,3 actual PUSH.
-All13 original hold states retained, not a favorable new-task subset.
-Three explicitly synthetic analytic controls, NEVER called native trajectories
  or training examples and NEVER substituted for a real scene/model.

Total28 new-schema rows,25 actual states plus3 analytic controls, all retained.
Original TRAIN assignments and source native04a84140... provenance remain as
exported. PUSH/PLACE candidate-at-export scope files remain immutable; later
parent physical qualification is separate evidence, not rewritten old metadata.
No physical qualification is treated as live sensor/admission/learning approval.

## RuntimeWarning-as-error result

All28 complete portable-qpos -> actual local FK -> NEW local-R3 sensor calls
completed with **zero RuntimeWarning events**, under RuntimeWarning-as-error.
Old projection helpers/NumPy BLAS/norm/errstate/native dynamics/RGB/model/optimizer
calls:zero. Same existing owned helper reused, no rebuild/restart/global settings.
The earlier Metal LLVM initialization warning remains separately preserved;
this CPU result is not a system-wide warning-free or old-warning-cause claim.

Source component/schema semantics unchanged from19f5b89. All finite-comparable
values agree with the independent80-digit LOCAL-model/qpos-only reference:
max center UV2.0379213045860293e-13px, depth1.2222368717479004e-16m,
bbox3.6427173743519947e-13px. Nearclip-crossing bbox is deliberately NOT counted
as numerical equality because the correct new output is unresolved/None.

## Analytic control definitions / outcomes

`live_wrist_controls.py` deterministically defines exact diagnostic XML and
complete qpos packets. Same61-degree camera convention,320x240 film and explicit
near/far calibration. Hidden dummy joints exercise the same complete-state
adapter only. They are not simplified replacements for real robot workloads.

| Control | Required / observed outcome |
|---|---|
| Target box straddles near plane | Center membershipNone; near uncertainty flag; geometry frustum-crossing flag; bboxNone; exact clipping/live evidence required |
| Opaque box occludes target | Center membershipTrue is geometric ONLY; visibility remains unresolved; independent analytic center ray hits occluder at.045m, NOT target |
| Target body origin at left image boundary | Center membershipNone and explicit image-boundary flag; geometric clipped-bound estimate is not promoted to visibility |

Two rows have boundary flags; this does NOT mean only two rows have unresolved
visibility. **All28** retain visibility-unresolved semantics until actual
occlusion/segmentation evidence is bound. Occluded control is intentionally
in-frustum with no numerical-boundary flag; the test verifies those distinct
concepts are not conflated or forced into a favorable grade.

Forty CPU tests pass:19 local-R3 sensor tests (including the three analytic
controls),10 independent FK/camera tests,11 image metric/analytic-primary tests.
No extra image samples or ambiguous states were replaced after outcomes.

## Honest CPU costs

Observed full local FK+sensor mean in this run:
VIEW1.310ms, GRASP11.758ms, PLACE11.644ms, PUSH11.292ms,
original13 hold11.590ms. Eight-vertex synthetic controls cost~.25-.29ms and
are NOT pooled with actual workloads to advertise a speedup.
Independent high-precision comparison, file serialization and setup are outside
those per-call times. No controlled old/new training throughput claim follows.

## Recovery / next stage

`DATA/outputs/live-wrist-local-R3-cpu-v1/actual28-adversarial-v1/` contains all28
NEW rows, exact source/helper/runtime pins, timings and expected analytic outcomes.
Rows SHAbe2578181a4c36d3c223a173c991088e4f8de957aba2f59f6b1a2648915291c3.

Source addition: `src/so101/live_wrist_controls.py`; validator optional flags
`--include-push --include-adversarial`. Old actual22 files remain unchanged.
Next is an immutable bounded extended GPU protocol coupling these NEW labels
to the SAME actual local data that produces fresh RGB, independent clipped ROI/
primary/material checks and explicit negatives. Source/population/settings/order
must be published before any new GPU. No packed global adoption or data-ready
promotion follows automatically from this CPU checkpoint.
