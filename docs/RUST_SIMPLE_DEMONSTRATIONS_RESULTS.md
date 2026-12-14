# Fresh simple Rust grasp scenes: measured hold train/eval pair

**Result:** two independently seeded, family-disjoint numerical **hold** positives
now exist, with the original two failed attempts retained. This is a tiny
benchmark, not a fully qualified grasp/lift dataset or production admission.

## Exact data and pins

Run root:
`/mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/simple-scenes-002/collection-001`

- `benchmark-subset-04a096dfd825e101.json`
  SHA256 `db9e32d9eee2cdc7ad458013abace6b75a75edd70895b80e04130a04ef39b512`
- `summary-04a096dfd825e101.json`
  SHA256 `69c16da19a1ff01e877498ba9a861114158bd9363e029382593c53bc7bcfe03f`
- `splits-04a096dfd825e101.json`
  SHA256 `300fa1ad2b6911c179b0e310e9b2ade7b4bdd90c78ac4da7e016c764393f8582`

The manifest pins every episode, frame stream, original qualification and native
snapshot, and separates positives, failures, preflight rejections and quarantines.
`task.kind` remains **`grasp_window`**. There are no quarantines in this fresh run.
Each original qualification agrees with the independent record regrade.

| Split | Positive episode | Independent seed | Continuous hold | Max hold-segment slip | Measured rise | Worst fresh depth |
|---|---|---:|---:|---:|---:|---:|
| Train | `5c520b6b88e1c1208df044d4` | 0 | 5.165 s | 58.60 µm | 31.377 mm | 12.43 µm |
| Validation | `ab4605ff63109bcdc1c550c1` | 1 | 5.1615 s | 149.65 µm | 31.645 mm | 17.77 µm |

Both have 110 complete pre/action/post records and evidence at every native tick.
The original train failure `b475d058af51edc6da00fde7` and original validation
failure `5aff2f82008e0ecff713e16c` also have 110 actions each. **Whole population:
4 attempts, 440 actions, 2 original independent families, 2 passes / 2 failures.**
Each family has one original failed controller attempt and one corrected
controller attempt. No sibling crosses the fixed family split. Failed attempts
are not positive imitation labels.

## Fresh scene and controller provenance

These are not old MuJoCo task resets or replayed historical command sequences.
Preparation removed every old free object from a canonical scene, retaining only
the unchanged six-hinge arm/actuators, table, cameras, assets and fixed-jaw
geometry. Each seed independently samples a new XY/yaw placement of catalog part
**3062b**, with a 4 mm constructive initial gap. The source is catalog
`release-004/parts/3062b/part.json`, SHA256
`74f5ca1425ed4366b98deb76d32e42fe1146f9286c6288a1137a8b7d0a106378`.
Its 64 explicit convex cells, local transforms, mass, COM, principal inertia and
friction are preserved. Inertia is explicitly the catalog's historical
bounding-box approximation, not a measured tensor. This is neither a whole-part
convex hull nor arbitrary native hollow-tube support.

The new scripts use actual transformed part bounds and FK/IK fixed-jaw fingertip
waypoints for approach, descent, closure, hold, a 30 mm test lift and final hold.
Rust alone settles and advances the trajectories; MuJoCo is used for FK/IK only.
A focused integration test patches `mj_step` to raise throughout task preparation.
All robot gains, force limits, timestep, table properties and part friction remain
unchanged.

Both initial states passed the complete one-second cumulative sampled-motion
observer and exact reset-state contact preflight. Worst settled surface-motion
paths were 7.57 / 7.29 µm (budget 100 µm), including the arm.

## Producer root fix, not threshold relaxation

The first new scripts were physically collected and failed honestly:

- Seed 0 never obtained bilateral contact.
- Seed 1 held for 3.475 s and rose 29.31 mm, but its closing arm/table penetration
  reached **1.701 mm**, exceeding the unchanged 0.3 mm static limit.

A full-path FK check of *all* robot geometry, including moving/fixed jaws and
visual meshes, independently found a **3.165 mm planned table intersection** in
both closing scripts. The producer now computes a height correction directly
from this worst geometry clearance plus a 1 mm positive planning margin. It
re-solves the complete script before collecting a new attempt. The correction
was 4.165 mm; minimum full-path planned clearance became **0.600 mm**. The original
failures are untouched. This is a correction to scene/expert production, not a
weakened contact/depth/hold rule, collision mask or discarded retry prefix.

Corrected task specifications are under sibling directory `simple-scenes-003`;
their new Rust attempts were appended to the same `collection-001` population so
the denominator includes both original failures.

## Scope and reproducibility limits

- `physical_pass` and `hold_observed` are true for the two corrected numerical
  **hold** benchmarks. `unsupported_lift_verified` and `full_task_success` remain
  **false**, despite the measured rise. Mixed-scene support impulses are not a
  validated force measurement. Jaw loads remain pre-integration solver estimates,
  not measured tactile sensors.
- Numerical depth is engine geometry evidence, not an external material oracle.
  A separate old mixed-scene compound/table defect is not hidden by these passes
  and no general engine certification is claimed.
- Exact runtime: Linux aarch64, CPython 3.12, `legophys 0.3.0`, native SHA256
  `244cb8bbf5ffaf3c7d49559b531af7b174daf39d9561c377201ef8ea0014cb5b`.
  The matching source-5cc058c wheel remains archived under `rust-demonstrations-v1/builds`.
  Mac/0.2 or any different binary must reject these native resets. Portable
  kinematic states still require exact scene/assets/mapping/camera identity.
- **Every one of 110 actions in each positive episode** was re-executed from its
  exact initial same-build snapshot and every pre/post body/joint/link state and
  signed velocity matched exactly. Reports are
  `replay-5c520b6b88e1c1208df044d4.json` and
  `replay-ab4605ff63109bcdc1c550c1.json`. This is not a cross-platform guarantee.
- Focused tests: **24 passed**, including strict wrong-piece/nohold/penetration
  failures, hash/immutable audit, family splits, positive/quarantine exclusion,
  exact snapshot replay and deterministic new-scene preparation without MuJoCo
  dynamics.
- No bulk images, external model billing, GPU, optimizer or physical hardware
  was used by this data workstream. No admission or human spot-check is claimed.

The earlier mixed pilot remains separate. Its affected episode
`919c8462359cd457c8e46dca` is explicitly quarantined under immutable revision
`benchmark-subset-a43a6a96242daec9.json` (SHA256
`879e1e8d9e643bd7493e4b9992f7a305418240cb2857ffb8813977892672d3a4`).
Its original failure remains unchanged; a query-only fix does not establish valid
cold-start dynamics and cannot promote that trajectory.
