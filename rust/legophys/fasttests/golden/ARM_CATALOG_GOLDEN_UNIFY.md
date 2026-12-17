# arm_with_catalog_brick_identity golden update (arm-pile-unify, 0.6.14 → 0.6.15)

Old golden: 3abb1bff3a253d2456956ac37a9f80b4b107f7611667983678cd6d0ac3f2fdf0
New golden: 37287e40c7a330e00fe0409a16e004b4e4949b9015a166860fb8cf254fc50eef

## What changed

Arm worlds now simulate catalog parts with the production pile physics. This is branch
helper/physics-a/arm-pile-unify (e04c714 / d19d4f6; on 0.6.15 as 3245788), coordinator-approved.
The catalog brick in this scene therefore takes a different path.

Old path (the robot-only branch of `pile.rs`):
- one full-dt solve;
- an every-pair deep refresh;
- post-integration pile-pile repair.

New path, per substep (k = `substep_count()`, h = dt/k):
- the catalog gravity split and gap/bias update;
- arm prepare at the substep poses;
- one residual-stopped solve of pile rows, rolling-resistance rows and arm rows, using a 512-sweep budget split across the substeps;
- arm integrate at h, then pile substep motion;
- CC1 as for catalog worlds.

The arm itself is unchanged: `arm_robot_only_identity` is still bit-identical.

## Evidence

The scene compares the same build with and without the brick, and the hash covers the joint trajectory.

- Final joints vs the old golden build: max |Δq| ≤ 5e-6 rad.
- Brick drift: 3e-11 mm, unchanged; the brick stays put.
- arm_robot_only_identity: unchanged, PASS.
- Gated arm scenes on 0.6.15: all grasp, servo, stack and pile_pick scenes pass. Numbers are in
  `outputs/physics-a-wheels/arm-pile-unify/REPORT-0615.md`.
- Why the hash must move: the brick's contact rows are now solved per substep together with the arm rows. The
  sub-micro-radian joint differences come from that change in solve ordering and partition, not from a change in the
  arm dynamics.
