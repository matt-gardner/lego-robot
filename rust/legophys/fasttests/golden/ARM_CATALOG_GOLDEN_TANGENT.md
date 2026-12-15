# arm_with_catalog_brick_identity golden update (tangent-exact, 0.6.10)

Old golden: eb8492f42e9c39a27953cc31f1e5512dc5250ffbb36655315091744a627a861e (F1 scope .. 0.6.9 / 819d0f1 / 582420b)
New golden: 5580fc0b01778d8f39835c52fc1ff6318423009d9fcb209fa32654d397ec749f

Cause: solver friction in lib.rs solve_with now uses two sequential 1D tangent rows with
exact effective masses (Rapier), jointly clamped to the friction cone, replacing the isotropic
bound 1/(trace(K)-kn) (half the exact step for an isotropic contact). Branch
helper/physics-a/tangent-on-epa 824de8d (= 582420b epa-guard + tangent commit). Coordinator-approved
for 0.6.10.

Evidence (same scene, old = 582420b wheel, new = 824de8d wheel, fast suite f606777):
- final joints identical to 17 significant digits (both builds):
  [0.21950442802747464, -0.46302189823716894, 0.40136657099392575,
   0.16960283796552292, 0.17551534334151056, 0.42987769757116984]
- brick drift 6.507514e-10 mm -> 3.929945e-11 mm (both sub-nanometre; new is smaller)
- arm_robot_only_identity: unchanged, still bit-identical (6efe1d55...)
- arm_pick_primitive_after100 (report-only): slip 0.0226 -> 0.0229 mm
- accept arm_robot_only_8plus8 PASS, N6 52-fixture PASS
  (python-feature test binary sha 30012a3d..., built from 824de8d;
   outputs: /mnt/dockyard/lego-robot-data/outputs/physics-a-wheels/824de8d/arm_n6)
- Suite 824de8d vs 582420b: 89/103 vs 89/104 (fixed v26_s536 0.487->0.022, gen s1000;
  regressed this golden and pile_s3_b118 0.946->1.10, under investigation); all incline scenes unchanged.

Verified by fast-test helper on 824de8d (native b268fbfd): hash 5580fc0b…, joints identical to 0.6.9, brick drift 3.93e-11 mm, arm_robot_only_identity PASS (6efe1d55…). 0.6.9 (eb8492f4) now FAILS this scene by design.
