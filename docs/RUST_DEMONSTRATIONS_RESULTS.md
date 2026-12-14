# Rust demonstration pilot: actual results

Run: `/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/mixed-pilot-002`
Final audit: `summary-3f157274ffd2f142.json`
Positive/failure manifest: `benchmark-subset-3f157274ffd2f142.json`

## Population and training blocker

- 8 completed attempts, 5 original pile families; no incomplete attempts.
- 5 trajectory episodes, **481 newly Rust-generated action transitions**.
- 3 invalid resets rejected before any task command, retained separately.
- **1 numerical approach/closure hold pass**, 4 trajectory failures, 3 preflight rejections.
- Positive SFT candidates: **train 1 / validation 0**. There is no genuinely qualified family-disjoint positive train/eval pair; this remains a training blocker.
- Frozen full-population split: 4 train attempts / 4 validation attempts, across 2 train / 3 validation families. Retries and targets from the same original family never cross the split.
- All successes are narrowly scoped benchmark-only results. No unsupported lift, full-task grasp success, human approval or admission is claimed. No canonical pointer or historical admission changed.

## Exact attempts

| ID | Bodies | Actions | Initial preflight | Outcome / reason |
|---|---:|---:|---|---|
| `168e801a060b3bcd4ba4ea39` | 20 | 107 | legacy attempt | no_bilateral_low_relative_motion_hold |
| `8eb4ecd39f56cf0ab16e7a8c` | 20 | 100 | legacy attempt | **limited hold pass** |
| `919c8462359cd457c8e46dca` | 40 | 80 | legacy attempt | body_arm_self_or_obstacle_overlap, initial_scene_not_settled, no_bilateral_low_relative_motion_hold, table_or_static_obstacle_overlap |
| `a219e3e2a7259e2c7c80556c` | 20 | 99 | True | no_bilateral_low_relative_motion_hold |
| `f17dafcc5ecfd50656053368` | 20 | 95 | legacy attempt | no_bilateral_low_relative_motion_hold |
| `5922b1b57ac7b197d5cc1cf7` | 20 | 0 | False | empty_episode, initial_table_or_static_obstacle_overlap, no_bilateral_low_relative_motion_hold |
| `9c0d5665f7e2023fc4360f87` | 20 | 0 | False | empty_episode, initial_scene_not_settled, no_bilateral_low_relative_motion_hold |
| `d1f0766c20dbe329b0d0b106` | 40 | 0 | False | empty_episode, initial_scene_not_settled, no_bilateral_low_relative_motion_hold |

## Positive candidate and limitations

`episodes/8eb4ecd39f56cf0ab16e7a8c` is the canonical mixed 20-body target `brick_11` attempt with an explicit, predetermined extra 0.5 s of the final joint command. It retains all 95 original commands plus 5 new hold commands. The earlier failed 95-command attempt remains unchanged and in the same family split.

- Longest continuous native-tick bilateral low-relative-surface-motion hold: **1.475 s** (required 1 s).
- Maximum measured relative-position slip in a bilateral hold segment: **55.63 µm**.
- Maximum fresh overlap over all native ticks: **0.14461 mm**; static limit is 0.3 mm.
- Jaw loads are solver impulse/dt estimates, not measured force sensors. The global maximum relative speed also includes approach motion; the <=0.03 m/s hold rule is applied individually during the qualifying continuous segment.
- Target rise is only 0.03286 mm. It is not a lift. Mixed-scene absence-of-support forces are not validated; unsupported-lift/full-task labels remain false.

## Failure investigation preserved

For `919c8462359cd457c8e46dca` (40 bodies), initial after-settlement cold overlap was only 18.72 µm, but the motion observer was still not settled. Its older pre-preflight collector nevertheless executed 80 commands. A transient cold query at tick 32650 reported static-body/brick_0 depth **30.31966 mm**. The stricter collector now rejects this reset before task commands; its old full failure is not deleted.

`overlap-investigation-919c8462.json`, `overlap-tick-32650.snapshot` and `overlap-tick-32650-runtime.json` retain the exact poses, identities, decoded geometry/cache snapshot, native runtime hash, cold contacts and an independent source-MJCF `mj_forward`-only contact comparison. No MuJoCo dynamics was used. The source-FK comparison disagreed with the Rust depth; that alone was not used to override the grade. Physics subsequently independently recompiled the exact Rust convex proxy and found a constructive 4.107 µm upward separating translation, establishing a targeted cold-query defect candidate. **Existing failure remains unchanged pending a validated engine fix and new collection.**

The earlier `mixed-smoke-001` action-rate-only endpoint pass is superseded by this stricter native-tick pilot. It is not in the positive subset. A smoke grader floating-point boundary fix was audited append-only, preserving the original qualification and marking the disagreement; no historical outcome files were overwritten.

## Reproducibility and verified checks

- Environment: Linux aarch64, CPython 3.12; Rust source `5cc058c`, package `legophys 0.3.0`.
- Exact native SHA256: `244cb8bbf5ffaf3c7d49559b531af7b174daf39d9561c377201ef8ea0014cb5b`.
- Recoverable matching wheel: `../builds/source-5cc058c/legophys-0.3.0-cp312-cp312-manylinux_2_35_aarch64.whl` (relative to this run). Extracted wheel native hash equals the generation runtime hash. The same wheel was installed into a clean non-editable package location and exact replay retested.
- Focused suite: **22 passed**, including wrong-piece, wall/static/fixed-jaw/self-depth, nohold/unilateral/slipping/rotating-relative-state rejection, missing tick evidence, NaN fail-closed, immutable/hash-verified audits, family leakage prevention, positive/failure separation, native reset failure atomicity and four exact published same-build action-transition replays.
- No GL, bulk RGB, teacher billing, optimizer, GPU or physical hardware was used in this workstream.

See [RUST_DEMONSTRATIONS.md](RUST_DEMONSTRATIONS.md) for the schema, action alignment, snapshot compatibility, CLI, motion-based settlement, qualification rules and limitations.
