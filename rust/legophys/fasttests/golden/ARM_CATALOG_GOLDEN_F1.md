# arm_with_catalog_brick_identity golden update (F1 scope, all catalog scenes)

Old golden: f2d9944256fc8fd57cc00a2d22e71be1b8c7fd816a3240c13967847f0031a970 (0.6.6 .. 0.6.8 candidates)
New golden: eb8492f42e9c39a27953cc31f1e5512dc5250ffbb36655315091744a627a861e

Cause: F1 forced parry regeneration is scoped to manifolds whose own leaf is curved and whose
cached curved-leaf witness drifted > 5 um from the current support point, now in every catalog
scene including robot + catalog (helper/physics-a/f1-scope). Coordinator-approved.

Evidence (same scene, old vs new build):
- final joints identical to 16 significant digits:
  [0.21950442802747464, -0.46302189823716894, 0.40136657099392575,
   0.16960283796552292, 0.17551534334151056, 0.42987769757116984]
- brick drift 6.509108e-10 mm -> 6.507514e-10 mm (difference 1.6e-13 mm)
- arm_robot_only_identity: unchanged, still bit-identical (robot-only scenes untouched)
- accept arm_robot_only_8plus8 PASS, N6 52-fixture PASS (test binary b57e59b0, outputs/physics-f1/robot-scope/arm_n6)

Verified by fast-test helper: pgs-substeps-f1-6fd0d59 (native 5f436979) produces eb8492f4…, same joints, brick drift 6.507514e-10 mm; arm_robot_only_identity PASS.
