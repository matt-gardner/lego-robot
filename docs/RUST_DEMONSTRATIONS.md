# Rust state-first demonstrations (v1)

`so101.rust_demonstrations` produces **new Rust transitions**, not renamed
MuJoCo rollouts. It can reuse a historical scene's initial poses and scripted
absolute-radian command sequence as a benchmark task seed. Its old acceptance,
contacts and post-states are never used as outcome evidence. This initial
controller is deliberately a command-seeded benchmark, not a claim that an old
MuJoCo expert transfers to Rust or that all catalog parts are native.

## Small bounded collection

Use an independent environment with a pinned `legophys` **0.3** build including
motion settlement. The default limits are three episodes, 120 actions each,
90 wall seconds per episode and 10 simulated seconds for initial settlement.
Collection never launches a renderer, GPU, trainer or external API.

```sh
PYTHONPATH=src .venv/bin/python -m so101.rust_demonstrations collect \
  --seed-trace /absolute/path/to/full/traces/TRACE.json \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/NEW-RUN \
  --max-episodes 1 --max-frames 120 --max-wall-s 90

PYTHONPATH=src .venv/bin/python -m so101.rust_demonstrations audit \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/NEW-RUN

PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_rust_demonstrations.py
```

Repeat `--seed-trace` for independently sourced families. The current CLI knows
the existing canonical seed trace/family layout, checks its XML hash, and resolves
its robot assets explicitly. It does not scan or mutate canonical admissions.
A completed attempt is reusable with `--resume`; an interrupted attempt is
preserved and reported, never overwritten, silently retried or trimmed into a
successful episode. Use a new named run for an intentional retry. All executed
commands and unsuccessful episodes remain in the population.

## Reader contract

Each `episodes/ID/episode.json` has:

- `schema: rust-demonstrations-v1`, `episode_id`, original `family_id`,
  `benchmark_only: true`;
- `task`: kind, exact target body name and native numeric ID, grading reference,
  scope (initially approach/closure, **not** unsupported lift or full task);
- `physics`: package version, native shared-library SHA256, source commit,
  platform/Python identity, binary snapshot ABI header, native `dt_s`;
- source XML and complete referenced asset paths/hashes, historical geometry
  provenance, body/arm/joint/qpos identity mapping;
- an explicit 640x480 pinhole camera with world position, right/up/forward axes,
  intrinsics, FOV and pixel convention; geometry names/body IDs/colors plus XML
  establish the live rendering mapping;
- `initial.snapshot` hash and a complete portable `initial_state`, after
  measured settlement; settlement criterion, window, per-body radii, motion
  bounds and population are retained;
- `frames_path`, `qualification_path`, numeric grading rules and controller seed
  provenance. Generator SHA and collection limits identify the attempt.

`frames.jsonl` has one record per action interval:

```text
{index, phase, dt_s,
 pre: {tick, time_s, body_poses_xyz_wxyz, body_velocities_m_s_rad_s,
       joint_positions_rad, joint_velocities_rad_s,
       arm_poses_xyz_wxyz, arm_velocities_m_s_rad_s},
 action: {kind: joint_position_target, units: radian,
          joint_targets_rad: [six absolute targets], ticks: N},
 post: {same complete state fields}, diagnostics: {...}}
```

Alignment is **observe pre → control absolute targets → N Rust native ticks →
observe post**. Action duration is `dt_s * action.ticks`, not `dt_s` alone.
Velocities are signed world-space COM values for objects; arm velocities are
link-origin world values. Body poses are body origins, in metres and wxyz.
`mapping.body_ids` indexes pose rows explicitly; do not assume target names are
zero-based native IDs. Consecutive post/pre states must be identical.

New records include `grading_evidence: native-tick-v1`. Diagnostics retain
per-native-tick target position/orientation relative to the fixed-jaw link,
bilateral load estimates, z position, and fresh worst overlaps. Every native
tick is checked for brick/table, brick/brick, arm/static, arm/brick and enabled
arm/self overlaps, including the fixed jaws. This evidence prevents action-rate
endpoints hiding a transient unsupported/unilateral contact or wall overlap.
End-of-action cold `current_*` contact lists are separate from jaw loads and raw
support impulses cached by the pre-integration solver. The latter are explicitly
**not a validated mixed-scene support-force measurement**.

Portable live images should restore recorded kinematic states using the identity
mapping, not simulate snapshots again. `restore_episode()` first checks package,
native binary hash and architecture and then the snapshot hash; same version
alone is not compatible. A host 0.2 or differently built 0.3 process must reject
these binary snapshots, while still being able to read kinematic JSON.

## Independent qualification and honest populations

The grader does not read controller acceptance flags. Its default rules require
one second of continuous bilateral solver load >1e-5 N on the **requested** body,
relative surface-motion bound <=0.03 m/s and <=1 mm relative-position drift.
Relative angular change is weighted by the target collision radius. Grasp-window
qualification requires all overlap evidence and the measured initial settlement.
Allowed depth is <=1 mm generally and <=0.3 mm against static geometry. Numeric
rules are stored with every episode. Exact one-second holds include a 1e-12 s
floating-point comparison tolerance, not a relaxed physical threshold.

`pinch_contact`, `hold_observed`, `physical_pass`, `unsupported_lift_verified`, and
`full_task_success` are distinct. A supported pinch/hold is never called a
successful lift. A lift task requires >=10 mm measured rise **and** validated
absence of table/neighbour support; because the current engine has no validated
mixed-scene force API, lift verification fails closed. Force/depth limitations
remain in every qualification. `physical_pass` is only a numerical benchmark
result, **not admission**. No `admission.json`, human approval, canonical pointer
or production-training eligibility is written or implied.

Settlement uses the native rolling **cumulative sampled surface-motion path**
observer over a complete one-second window, with <=0.1 mm budget for every pile
body and arm link. It includes positional correction movement, not only kinetic
energy, and cannot be replaced with a fixed elapsed time. The deadline merely
bounds work; an unsettled initial scene remains explicitly failed.

`audit` hashes and independently regrades all completed records. Immutable
`summary-HASH.json` / `splits-HASH.json` revisions contain exact completed,
incomplete, frame, family, pass, failure and per-reason counts. A changed grader
creates a new audit revision and explicitly counts disagreement with original
qualifications; original files are never rewritten. Events are append-only.

Splits use SHA256 of a fixed salt and **original pile family identity**. Every
sibling task/retry/target of one pile stays in one split. Failures are retained,
not removed before splitting. A tiny set can legitimately have no heldout family;
that is flagged, never fixed by splitting siblings. Population counts cover all
completed attempts, not an imaginary larger dataset. Future native catalog
manifests should supply their asset/scene identities and original family IDs at
the same boundary; the current collector does not pretend prototypes are ready.

### Preflight and positive-label subset

New collection attempts perform `initial_preflight` after motion-based settlement
and before **any task command**: unsettled resets, excessive static depth or
body/arm/self/obstacle overlap are rejected. Their immutable snapshots, initial
states, diagnostics and empty trajectory are stored under
`preflight-rejections/ID/` separately from usable transition tasks. Existing
failed trajectories remain untouched as historical rejection/recovery evidence.
The task does not become usable merely by hitting the settlement deadline.

Every audit also emits `benchmark-subset-HASH.json`. Its
`positive_sft_candidates.train/validation` contain only native-tick numerically
qualified hold episodes; failures and preflight rejections have separate lists
and are **not positive SFT labels**. This still confers no admission or full-grasp
success. An empty positive validation set is a real blocker, not permission to
move a sibling into validation.

An explicit `--hold-extension-s 0.5` creates a **new controller attempt** with a
predetermined continuation of the final joint command. It retains the full
original approach/closure prefix, records every new Rust transition, and uses the
same original family split. It never rewrites an earlier failed attempt. This is
useful when the original scripted trace stops just before a continuous measured
one-second hold. No load or overlap threshold is relaxed.

For exact published snapshot integration, set
`LEGO_RUST_DEMO_EPISODE=/absolute/path/to/episodes/ID` when running the focused
tests. This additionally checks initial reset-state equality and four complete
native action transitions against the recorded pre/post states on the same
build. It is intentionally not a cross-platform bitwise requirement.

## Fresh independent simple scenes (no historical command replay)

`prepare-simple` builds up to two independently seeded single-part scenes. It
retains only the canonical robot/table skeleton, removes **all** old free bodies,
and inserts one explicit convex-cell catalog part with its exact per-cell SI
transforms, mass, COM, principal axes, inertia and friction. Active geometry is
only the real cells named `__solid_`, not a whole-part visual hull. The manifest
hash and its declared (not measured) inertia model are recorded. Current scope is
converted convex cells, not arbitrary tubes or all catalog parts.

```sh
PYTHONPATH=src .venv/bin/python -m so101.rust_demonstrations prepare-simple \
  --template-xml /absolute/canonical/robot-scene/model.xml \
  --catalog-part /absolute/rust-catalog-v1/release-004/parts/3062b/part.json \
  --assets /absolute/robot-model/assets \
  --output /mnt/dockyard/lego-robot-data/outputs/rust-demonstrations-v1/NEW-SCENES \
  --seed 0 --seed 1
```

This preparation uses MuJoCo FK/position queries and SciPy IK only; a test patches
`mj_step` to throw. It never advances MuJoCo dynamics. The task producer uses
actual transformed catalog bounds (not an assumed centered origin), samples a
new reachable XY/yaw from each seed, places a new object 4 mm above the table,
and solves fixed-jaw fingertip poses for new approach/descend/closure/hold and
30 mm test-lift waypoints. All actions/durations are predetermined before any
physical outcome. All arm gains, actuator forces, table properties, timestep and
part friction remain unchanged.

Before publishing the new script, **every** planned waypoint is checked against
the actual table plane using the complete robot geometry (including both jaws,
fixed jaws and visual meshes). If necessary the producer computes a geometric
height correction from the worst clearance plus a 1 mm positive planning margin,
re-solves the trajectory and requires >=0.5 mm minimum planned clearance. This
repairs a demonstrable producer intersection; it does not relax physical grading
limits or mask contacts. The initial rejected plan's limiting geometry/clearance
and the correction are retained in task provenance.

The resulting `full/traces/*.json` files are **new task/command specifications**,
not outcomes. Feed them to `collect --seed-trace` to obtain newly Rust-settled
snapshots and state transitions with the same strict preflight/tick grader. A
family is determined by independent placement seed, source robot hash and part
manifest hash. Controller corrections for the same spawned scene retain that
family identity; failures and corrected retries cannot leak across splits.
Catalog generation stages are immutable: `simple-scenes-001` was FK preparation
against superseded catalog release 002 only, with no Rust collection. Actual
new-scene attempts use catalog release 004 under `simple-scenes-002` and the
clearance-corrected script siblings under `simple-scenes-003`.

A successful hold during a later test lift is still not silently promoted to
unsupported-lift/full-task success. Recorded rise, bilateral loads, slip, table
clearance and all limitations remain separately inspectable.

### Quarantine is not an outcome rewrite

`quarantine_episode(root, episode_id, reason)` appends a hash-bound exclusion
record under `quarantine-events/`. The next immutable audit manifest includes
`quarantined_episode_ids`, `exclusions` and hashes of the exclusion records.
Quarantined episodes remain in exact whole-population counts and family splits,
but in neither positive SFT nor ordinary evaluation/recovery lists. Original
outcomes, snapshots and prior manifests are untouched. A query-only engine fix
cannot establish valid earlier dynamics or make an affected episode usable.
Readers must reject positive/exclusion overlap and require both original and
independently recomputed qualification to pass with no outcome disagreement.
