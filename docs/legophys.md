# Rapier pile baseline

## Case4 follow-up: genuine one-coordinate hinge coverage

A separate bounded follow-up adds `arm::revolute::RevoluteJoint` (fixed-anchor,
no contact/limits/dry friction) through the actual shared articulated mass/bias,
velocity-kick and coordinate-drift core. Existing N6 robot fixture arithmetic was
proved bit-for-bit unchanged on52 existing inputs BEFORE the one case4-only
rerun. That200-step native/200-step reference run passed frozen parity against
an adequate, byte-unchanged reference fixture. The original case4 GAP remains
historical; this new narrow API closes that controlled coverage slot, not the
six-joint XML loader or articulated contact coverage. No runtime adoption.
See `rust/legophys/REFERENCE_HINGE_V1_{PLAN,PINS,OUTCOME}.md`.
Original grasp-slip RED, unsuitable sliding reference and unsupported canonical
dry friction remain unchanged. Engine NOT fully qualified.

## External controlled-dynamics slice (not runtime qualification)

**Rust engine NOT fully qualified. Original grasp-slip RED preserved.**
The first isolated MuJoCo comparative suite froze six fixtures/metrics before one
bounded CPU baseline: four Rust parity passes against adequate references
(free fall, prescribed-force translation, principal-axis torque and **controlled
six-joint dynamics; dry friction excluded**). The genuine single-hinge case has
an adequate reference but a Rust adapter GAP, not a pass. The finite kinetic
sliding case has an UNSUITABLE MuJoCo reference, so Rust is NOT ASSESSABLE there.
No adequate-reference parity failure was found; do not invent a solver fix from
this result. Canonical .052 Nm dry friction remains UNSUPPORTED/COVERAGE GAP.

This used actual native integration/articulation/contact code via test-only
adapters, 370 native and 570 reference steps, no warmup or repeat. No production
settings/laws/geometry were changed. MuJoCo is comparison-only, never a production,
collector, trainer or fallback engine. No pile creation/settling, resting/stack/
grasp stability or hardware-force authority is drawn from it. Existing REDs and
all historical evidence below remain unchanged.

Exact frozen fixture, tolerance rationale, harness and measured outcomes:
`rust/legophys/REFERENCE_SUITE_V1_{SPEC.json,FREEZE.md,PINS.md,OUTCOME.md}`.
Raw bundle root: `physics-reference-suite-v1/baseline-001/` under the external
physics output directory. Stop after the one baseline for coordinator selection;
this is not task repair, collection/training permission or engine adoption.

Run from `outputs/solid_brick_v1/after-100`:

```
cargo run --locked -j4 --release --manifest-path ../../../rust/legophys/Cargo.toml
```

Rapier 0.22 provides compound hulls, sleeping islands, joint motors and
optional serialization without Avian's ECS dependency or Jolt's native
bridge. The replay speed justifies testing it before writing a solver.
Neither alternative was timed.

On the Mac, replaying drops.json with 61 hulls per brick at 2 ms in mm
units took 6.042 s for 5.4 simulated seconds including three seconds after
the last spawn (0.89x). A subsequent ten seconds took 0.211 s. Maximum
excursions sampled every 50 ms had nearest-rank p50/90/95/max of
0.00361/0.00784/0.01179/0.06632 mm. No piece exceeded 0.1 mm.
Peak sampled manifold penetration was **1.251 mm**; sleeping can preserve
bad overlaps. This is not admission quality. Timing excludes setup.

This fixture-specific reader assumes identity mesh transforms, equal unit
masses with hull-derived inertia and a finite tabletop. It replays fixed
placements, not adaptive clearance checks. It is not a general MJCF loader.

## Decision: replace the contact solver

Append `-- --awake` to disable sleep, `-- --stiff` for 120 Hz contacts
and normalized allowed error 0.0001, or combine both flags.

| Run | Sleeping body samples / 20100 | Hold wall s | Max drift mm | Above 0.1 mm | Depth mm |
|---|---:|---:|---:|---:|---:|
| repeat | 19826 | 0.217 | 0.066 | 0 | 1.251 |
| awake | 0 | 15.849 | 9.845 | 63 | 1.255 |
| stiff | 7633 | 8.259 | 3.276 | 69 | 0.269 |
| stiff awake | 0 | 13.921 | 4.260 | 74 | 0.269 |

The apparent success depends on sleep. Stiffer contacts alone reduce
overlap but do not resolve sliding. Retain Parry geometry and replace
the dynamics with persistent, warm-started unilateral constraints and
disk-projected Coulomb friction. Keep geometric depenetration separate
from physical velocity so overlap correction cannot inject momentum.

## Custom awake replay

Append `-- --custom` to the original command. Two independent runs gave
the same sampled translation p50/90/95/max in mm:
1.25e-10 / 9.29e-10 / 1.10e-9 / 9.27e-9. No pieces exceeded 0.1 mm.
Peak sampled manifold depth was 0.005 mm. These are numerical excursions,
not physical accuracy claims: collision geometry uses f32, dynamics f64.
Drop + settle took 5.587 / 6.001 s for 5.4 s simulated; hold took
8.405 / 8.491 s for 10 s simulated. Overall and settled throughput exceed
realtime on this fixture; the active phase alone does not.

Parry tracks compound manifolds and carries world-space contact impulses
between steps. The solver applies gravity to every brick every step, then
projects normal and tangential impulses for up to 24 sweeps, stopping at
1e-6 maximum impulse change. No body sleeps. The deepest overlap per pair
above 0.005 mm drives a separate translation-only projection, not a velocity
bias. This approximation does not account for angular position corrections.
The replay uses discrete collision detection, not continuous sweep tests.

## Falsification checks

`cargo test --release --lib -- --nocapture` in the crate uses a 32 x 16 x
10 mm box and the same stepping code. At unit friction, tilting gravity
40/50 degrees produced 0.000000073/24.425 mm displacement in 200 ms.
Moving the COM from 4 mm inside to 4 mm outside the table edge changed
rotation after 80 ms from 1.1e-10 to 1.066 radians. Dropping from 50 mm
COM height gave peak post-step mechanical energy 0.999608 times initial
and final height 4.995 mm. This bounds peak energy, not monotonicity.

`-- --custom --verify` runs two complete 100-brick replays with a
50 ms push toward negative X on the rightmost brick at hold start.
The force is 20 N/kg times brick mass (20,000 mm/s²). Body 54 moved
3.898 mm; three others exceeded 0.1 mm. Maximum endpoint displacement
over the last second was zero. Pose and velocity bits matched across
both runs at every step on the same machine and build.

For `--primitives --verify --toward-neighbor`, aim the same horizontal
push at the nearest neighbor of the rightmost brick. The original -X
push moved 93 by 23.916 mm without hitting a neighbor and fails the
neighbor-motion assertion. The directed push moved 93 by 17.046 mm and
one other brick by over 0.1 mm; final-second maximum endpoint displacement
was 0.00000157 mm. Both complete replays matched all pose and velocity bits.

## SO-101 reduced grasp fixture

Append `-- --grasp /path/to/robot-model/so101.xml`. The six hinge transforms
and limits come from the canonical MJCF. The moving jaw origin is checked
against MuJoCo at `[0.2,-0.3,0.4,-0.5,0.6,0.1]`. This model uses the actual
hinged jaw, not parallel translation. It drives independent armatures with
the STS3215 position gains, damping and torque limit; only the jaw hinge
receives contact feedback. Upstream links are prescribed to the contact
solver. This is not full coupled multibody dynamics or self-collision.

Starting around a supported brick, close then raise the shoulder and hold
for 10 seconds. Only `fixed_jaw_box4` and `moving_jaw_box2` contact the
61-hull brick. At friction 1 the lift was 35.083 mm, maximum gripper-relative
translation 0.00575 mm during lift and hold, peak overlap 0.148 mm.
At zero jaw friction the lift was 0.005 mm. No attachment constraint.

## Coupled pile pick

From `outputs/solid_brick_v1/after-100`, append `-- --custom --pick
/path/to/robot-model/so101.xml` to the Cargo command. Use the canonical
`lego-canonical/piles/assets/robot-model` directory including its STL assets.
The target is one-based brick 85. The fixture positions the base relative
to this brick after settling, then commands a vertical approach, jaw close,
65 mm raise and hold. This tests contact, not perception or path planning.

All six joints share a generalized inertia matrix. The link Jacobians
include gravity, velocity bias and reaction impulses. Generalized momentum
and bias are checked against canonical MuJoCo values at nonzero rates.
The fixed camera payload uses its compiled canonical inertia. The controller
uses MJCF gains, torque clipping, joint limits and bias feedforward. The
collision compounds include box, sphere, capsule and STL convex hull shapes
on the moving links. Mesh hulls are not reduced to MuJoCo's vertex cap.
No self-collision, motor dry friction or static-base collision is modeled.

| Approach | Lift mm | Max relative movement mm | Peak arm overlap mm | Peak pile overlap mm | Wall s / 10 sim s |
|---|---:|---:|---:|---:|---:|
| `--original --unprojected` historical control | 65.077 | 0.028 | 5.947 | 0.101 | 16.38 |
| `--original` blocked collision regression | -0.002 | 55.966 | 0.02990 | 0.02498 | 9.85 |
| default screened approach | 64.516 | 0.077 | 0.02351 | 0.02418 | 7.78 |

The original moving jaw mesh (link 5, subshape 1) passed through brick 14
at 1.332 s. Even a screened path had 0.813 mm fixed-jaw tip sphere overlap
with brick 85. Velocity-only arm rows lacked the pile's geometric correction
and finite sweeps left closing velocity under high reflected inertia.
The replacement predicts closing contacts, refines both arm and supporting
contacts locally, includes torsion and rolling resistance, projects residual
closing motion in joint space and checks updated geometry. Residual arm-only
projection is not a momentum-conserving impulse. The original path now
fails to pick, as expected for a blocked approach. The default peak is the
moving jaw against the table at 1.402 s. Both regressions require arm and
pile overlap below 0.05 mm at every 2 ms narrow phase during the 10 s arm
sequence. This is not a continuous-time bound or a drop-phase guarantee.
The historical control's pile column was sampled every 50 ms.

Previously, the extra solver sweeps ended at the first layer of supporting
bricks. A blocked approach gave 0.659 mm sampled pile overlap despite
small arm overlap. The solver now follows the entire dynamic load path,
including support contacts but never connecting islands through the static
table. After integration it rechecks moved bodies, projects angular and
linear position errors, removes residual closing velocity and revisits
contacts affected by each correction. Table support uses hull vertices.
When contact sets are disjoint, the arm and pile can converge independently.

During diagnosis a cached table manifold reported 92.51 mm penetration
while the lowest transformed vertex was only 0.00785 mm below the surface.
Cached contacts deeper than 0.03 mm during arm motion are rebuilt from the
current geometry before solving and reporting; real overlaps are not
clamped. The historical control omits these corrections.

## Installable PyO3 package (0.5.0)

The supported trainer import is `from legophys import World`; the decoder ships
inside the same wheel as `legophys.mjcf_scene` (the repository's `mjcf_scene.py`
is a compatibility import). No extension symlink or script-directory
`PYTHONPATH` is needed. The wheel contains the decoder, **not** canonical robot
STLs or scene assets: pass their directory explicitly, or omit `assets` to
resolve the XML compiler's `meshdir` relative to the XML file.

Build from repository root with CPython 3.12 (the host trainer ABI), Cargo
and a Rust toolchain on PATH:

```sh
uvx --from maturin==1.12.6 maturin build --locked --release -j2 \
  --manifest-path rust/legophys/Cargo.toml \
  --interpreter "$PWD/.venv/bin/python" --out /tmp/legophys-wheels
uv pip install --python .venv/bin/python \
  /tmp/legophys-wheels/legophys-0.5.0-cp312-cp312-macosx_11_0_arm64.whl
.venv/bin/python -c 'from legophys import World; from legophys.mjcf_scene import load; print(World.primitive_3001().dt)'
```

Maturin is pinned in `pyproject.toml`; Cargo dependencies are in `Cargo.lock`
and locked builds are enabled in the backend. Runtime direct dependencies
are pinned to NumPy 2.2.6 and MuJoCo 3.17.0; Python is restricted to 3.12–3.13
(PyO3 0.24's supported range here). This is an interpreter-specific wheel,
not abi3. A Linux/GPU trainer needs a separately built Linux wheel; the
Mac ARM64 wheel cannot be copied to Linux. Transitive Python dependencies
are resolved by the installer, not claimed bit-for-bit locked. On this host
the available Rust toolchain was exposed command-locally with
`CARGO_HOME=/tmp/dockyard-cargo-994be113`,
`RUSTUP_HOME=/tmp/dockyard-rustup-994be113`, and
`PATH=/tmp/dockyard-cargo-994be113/bin:$PATH`; no global CLI settings changed.

### State, identity, control and reset contract

* `World(solids)` accepts one compound hull list in metres;
  `World.primitive_3001()` constructs the hollow 16-shape benchmark.
  `add` returns a **one-based** dynamic body ID. `poses()[id-1]` is its
  body-frame origin `[x,y,z,w,qx,qy,qz]` in world metres/wxyz. Table/static
  compound is ID 0 and is omitted from poses and velocities.
* `mapping()` returns `body_names`, `body_ids`, `qpos_offsets`,
  `joint_names`, `link_names`, `static_body_id`. Names/IDs/offsets align
  with `poses()`; offsets address each free body's seven input MJCF qpos
  values. Names come from the compiled model, not an assumed `brick_N`
  sort. Arm joint/link arrays are six canonical ordered entries, and
  `arm_poses()[i]` is the frame for `link_names[i]`. Noncompiled benchmark
  bodies use generated `body_ID` names, no MJCF qpos offsets; benchmark
  `start_pick` uses generated `joint_i`/`link_i` names.
* `dt`, `tick`, `time` are read-only properties: seconds per native tick,
  ticks advanced since construction, and `tick*dt`. `step(n)` advances
  exactly n ticks (including without an arm). The homogeneous benchmark
  uses **2 ms**; compiled scenes use the model timestep (**0.5 ms** in
  the admitted mixed scene), so 200 mixed ticks = 0.1 s = 10 Hz. Do not
  hardcode the benchmark's dt into trainer actions. `step(0)` is a no-op.
* `control(goal6)` takes absolute six-joint position targets in **radians**,
  held until changed, with the established joint-limit/torque clipping.
  It is not degrees, velocity control or a delta action. `joints()` and
  `joint_velocities()` return six signed rad/rad/s values (None without
  an arm). No extra gravity-compensation command is added by the adapter.
* `velocities()` gives `[vx,vy,vz,wx,wy,wz]` for each dynamic body:
  signed world-space **COM** m/s and angular rad/s. These are physical
  velocities, not finite differences of geometrically corrected poses.
  For a body-origin linear velocity use
  `v_origin = v_com - omega_world × (R_world * com_local)`.
  MuJoCo free-joint angular qvel uses a local frame, so rotate before
  comparing. `arm_velocities()` gives the same six components at each
  **link frame origin**, in `arm_poses()` order. `speeds()` remains the
  unsigned (COM linear norm, angular norm) convenience API.
* `save()` returns a version-framed trusted same-build snapshot including
  geometry, cached impulses, controls, solver/contact rows, last jaw loads,
  controller phase, tick and state. `World.restore(bytes)` constructs a
  new world; `world.reset(bytes)` restores in place, including dt and tick
  exactly. Invalid snapshot reset raises `ValueError` **fail-atomically**:
  the existing world, controls, clock and caches are left unchanged.
  Keep an initial snapshot for episode reset. This is **not** a portable
  or untrusted deserialization format: different builds/machines/versions
  are not guaranteed compatible. Version 0.5 explicitly rejects 0.4 and older
  snapshots: explicit annular geometry metadata changes its serialized layout
  and hollow-contact continuation. No automatic snapshot migration is provided.
  Preserve prior native builds/snapshots and create fresh worlds in a new
  environment when deliberately adopting a new engine build.
  State equality/continuation is tested on this machine/build only;
  wall-time profiling counters naturally diverge while stepping copies.
  Snapshot bytes are not a canonical state digest: reserializing a restored
  scene is not guaranteed byte-identical (including library cache metadata).
* `start_pick(path, accessible=False, paired=False)` is still the shared
  benchmark trajectory only, not the trainer action API. `pick_state()`
  is `(one-based target ID, maximum relative slip metres)` or None.

### Arm-free SI catalog-manifest bodies (0.3)

```python
import json
from pathlib import Path
from legophys import World

manifest_text = Path("3062b.json").read_text()
world = World.from_catalog_part(manifest_text, xyz=[0, 0, 0.05], wxyz=[1, 0, 0, 0])
properties = world.body_mass_properties()[0]
world.configure_settlement(0.5)
world.step(1500)  # 3 seconds, dt=0.002
result = world.settlement(criterion="envelope")
second_id = world.add_catalog_part(manifest_text, [0.02, 0, 0.05], [1, 0, 0, 0])
```

This additive constructor has **no arm or MJCF requirement**. It loads one
body (ID 1) into the unchanged finite benchmark table world: table top
z=-0.003 m, x/y extent ±0.4 m, dt=0.002 s, world gravity -9.81 m/s². Default
world pose is `[0,0,0.05]` metres and identity wxyz. `add_catalog_part` adds
another typed body to an arm-free empty/typed world and returns its one-based
ID; it rejects appending to an existing untyped benchmark population or an
arm scene. `add` does not append untyped bodies to typed worlds. Body names
are `part_id#ID`, with no input MJCF qpos offsets. Spawn clears settlement
evidence. This is a reusable part drop/compound interface, not a scene builder
for arbitrary supports, a grasp benchmark, or catalog qualification by itself.

Input is JSON text with `schema="rust-catalog-part-v1"`, `schema_version=1`:

* `units`: `length="m"`, `mass="kg"`, `inertia="kg*m^2"`.
* `frame`: `up="+Z"`, `handedness="right"`,
  `ldraw_to_body=[[1,0,0],[0,0,1],[0,-1,0]]`, `metres_per_ldu=0.0004`.
  Shapes and inertial coordinates must **already** be in body-frame metres;
  the engine does not apply the provenance LDraw transform a second time.
* `inertial`: positive `mass_kg`, `center_of_mass_m[3]`, unit
  `principal_axes_wxyz[4]` (principal frame to body), positive
  `diagonal_kg_m2[3]`, nonempty `model` label. Principal moments must obey
  the rigid-body triangle inequalities (1e-9 relative roundoff allowance).
* `material`: finite nonnegative `friction`, positive `density_kg_m3`,
  boolean `measured`. Supplied mass, COM, principal orientation and tensor
  are used directly, with the established internal reference-mass/mm scaling;
  **density does not overwrite mass/inertia**. Labels such as historical
  bounding-box approximation do not become measured inertias on import.
* `shapes`: nonempty list of strict geometry records. Each has a local
  `pose={"xyz":[x,y,z],"quat":[w,x,y,z]}`; allowed records are
  `kind="box", half_extents_m=[hx,hy,hz]`,
  `kind="cylinder", radius_m=r, half_length_m=h` (**solid**, local Z axis),
  `kind="convex_hull", vertices_m=[[x,y,z],...]` (local vertices),
  or since 0.5 `kind="annular_tube", axis="+Z", outer_radius_m=R,
  inner_radius_m=r, half_length_m=h` (explicit analytic annulus, see below).
  Local transforms are composed into the compound, not baked away incorrectly.
  Hull reconstruction is explicitly convex per cell; it is not a whole-part
  hull conversion, arbitrary mesh collision, or independent material/void audit.
* `provenance`: nonempty object retained by the **caller** with the exact source
  JSON/hash. Extra top-level labels such as geometry validation, source hashes,
  licenses and representation method are metadata, not trusted engine admission
  certificates. The constructor performs no asset/network lookups.

Geometry fields are strict: unknown kinds or fields, including a bore on a
solid `cylinder`, are rejected rather than ignored. Starting with 0.5 an explicit
`annular_tube` is supported under the bounded primitive contract below. No
shape-count/index/dimension pattern implies a hole: an unrelated 16-child
compound remains solid, even at the old benchmark dimensions. Native 3001's
creator populates its bore metadata from its own declared geometry instead.
Cavity-preserving convex cells remain supported without analytic reinterpretation.

All shape dimensions/coordinates/poses must be finite and representable by the
f32 collision geometry; quaternions must be unit within 1e-6 norm-squared.
Empty/zero-volume/degenerate hulls, nonpositive dimensions, nonfinite bounds,
COM outside the collision-compound AABB (10 nm component roundoff allowance),
unrepresentable mass/inertia and malformed SI/frame/schema records reject
before mutation. A valid annulus COM may lie in its empty bore: COM is checked
against compound bounds, not required to lie in collision material. Bounds are 64 MiB input, 4096 shapes, 100000 vertices per
hull and 1000000 total vertices. These are bounded engineering checks, not
an untrusted-input security guarantee or a proof of geometric/material fidelity.

`body_mass_properties()` returns the **actual solver** body-frame SI mass,
COM, full tensor, friction, collision radius and local collision AABB, with
body ID/name, independently of current pose. In 0.5 `annular_shapes` additionally
reports each actual tagged leaf ID, inner/outer radii, half length, explicit
`axis="+Z"` and body-frame `pose_xyz_wxyz=[x,y,z,w,qx,qy,qz]`; solids return an
empty list. These are stored collision declarations, not inferred catalog labels.
For older homogeneous benchmark
worlds it reports the established reference mass, not a manifest-based physical
mass. Snapshots preserve actual geometry/dynamics but **not** original source
JSON/provenance: episode/artifact producers must pin and retain that manifest
and native binary/build hash. Same-build continuation rules apply; 0.5 uses
snapshot frame 05 and cannot restore historical 0.4 or older snapshots.

Installed-wheel `check_catalog.py [manifest.json]` checks transformed
box/cylinder/convex geometry, SI freefall, nontrivial COM and rotated inertia,
actual property queries, typed append and settlement invalidation,
fail-atomic malformed inputs, unannotated-solid layout controls, and exact
snapshot continuation. One real 3062b manifest (64 convex cells, SHA256
`6d4d7257b15ea28ae2e644d042100a99bc61b6ed27e7670fc4957b91bbb469f3`)
was initially tested with 0.3 on Linux aarch64 CPython 3.12: 1500 native ticks (3 s), one arm-free
body, both late 0.5 s motion criteria passed (path 3.19e-11 m, envelope
1.90e-13 m), current proxy gap -4.998e-6 m. Peak solve depth during impact
was 0.0008627 m, **not terminal depth**. This scoped check certifies neither
the entire catalog nor hollow/material contact fidelity, grasping or training
readiness. Catalog geometry validation and dynamics validation stay separate.

### Explicit analytic annular primitives (0.5)

The existing `rust-catalog-part-v1` schema adds one **explicit** shape kind:

```json
{
  "kind": "annular_tube",
  "axis": "+Z",
  "pose": {"xyz": [0, 0, 0], "quat": [1, 0, 0, 0]},
  "outer_radius_m": 0.005,
  "inner_radius_m": 0.003,
  "half_length_m": 0.004
}
```

This describes a continuous analytic annular cylinder, not a faceted LDraw
profile or arbitrary mesh with holes. It belongs inside a complete part manifest
with the established SI/frame, supplied mass/COM/principal inertia, material and
provenance records. Require finite dimensions representable in collision f32,
`0 < inner_radius_m < outer_radius_m` **after conversion**, positive half length,
and explicit `axis="+Z"` before the local pose. Other attitudes use the existing
unit wxyz pose; unknown fields or axis conventions reject instead of being guessed.
The converter/producer should record minimum engine version 0.5 and independent
analytic/source evidence. No existing 16-facet sector recipe or catalog member
is promoted to an analytic circle or inherits a pass from these synthetic tests.
Old engines fail closed on the unknown shape kind.

Internally, the outer collider is only a candidate/bounds proxy. A validated
per-leaf bore map supplies actual annular semantics throughout native pile/arm
refinement, cold queries, geometric projection, benchmark geometry-derived mass
and same-build snapshots. Map entries name actual cylinder leaves; invalid IDs,
nonfinite/invalid radii and non-support-map leaves reject. Parry already rejects
nested composites, and the public manifest parser accepts only flat strict shape
records. Native 3001 explicitly declares its own bores when constructed. There
is **no permanent shape-count/index/dimension heuristic**: an unrelated 16-child
solid compound, including the old matching dimensions, stays solid. Rust helpers
use validated `collision::CollisionShape`; their internal dimensions/bore radii
are millimetres, while public Python/manifests remain SI.

Native `annular_tube` uses parallel inner/outer cylindrical-wall contacts, rim
witnesses, exact circle intersections for parallel annular end bands, and bounded
material-cap search at arbitrary attitudes. Annulus/annulus search represents
**both** operands as annular; the second bore is not replaced by a filled outer
cylinder. An outer-only manifold is never retained as proof of annular material
contact when refinement finds no material witness. `native-annular-finite-search`
identifies this path in cold and cached pile/static method reports. It includes
f32 outer-collider candidate generation and specialized refinement; it is not a
certificate for every mixed solid leaf, global nonconvex minimum distance, CCD,
force closure or arbitrary curved/hollow mesh contact.

Tilted end faces require a multi-point material patch, not one deepest cap point.
A preserved first 0.5 prototype failed a two-ring 3 s stack: 16 active rim rows at
tick 21 collapsed to one at tick 22 after only 0.0001954 rad relative tilt, then
one row persisted for 1479 ticks. Last-0.5 s path/envelope were 14.989/1.191 mm,
**both FAIL** against the unchanged 0.1 mm budget. A read-only witness diagnostic
reproduced all 1500 poses/velocities exactly, so observation did not fix the case.
The failed source/wheel/snapshot/trace remain separate historical evidence.

The corrected producer projects samples from both genuine annular end faces,
plus discovered primary witnesses, onto an actual reference plane at the true
attitude. Each witness must lie on its own material end band; negative gaps also
need a finite material-intersection witness. Gaps follow the actual planes and
normals. This preserves a support patch through small tilts instead of treating
the entire annulus as a point or filling its bore. The parallel fast-path guard
remains **axis-cross-norm < 1e-5** (approximately 1e-5 rad for small tilts);
solver prediction/contact distances, integration, iterations,
friction, damping and settlement criteria were not loosened. The new native
regression deliberately exceeds that parallel guard and checks multiple genuine
witnesses, surface radii and signed-gap consistency.

Bounded Linux aarch64 CPython 3.12.3 evidence (`check_annular.py`):

* A 5/3 mm outer/inner-radius annulus, half length 4 mm, versus a 1 mm-radius
  stud clears the bore, while its filled-cylinder negative control contacts.
  Inner wall, outer wall and rim probes reproduce about 0.200000 mm penetration.
  Arbitrary body plus child tilt/translation, wrong-transform controls, and an
  arbitrary leaf ID in a 23-child compound are checked.
* A smaller annulus placed inside the **second operand's** larger bore clears;
  filling only that second bore changes the result. Physical free fall through
  the bore also succeeds: after 3 s the larger ring rests near z=0.995 mm and
  the smaller one near z=-2.005 mm on the table inside the empty bore, with no
  inter-ring contact. This is loose-clearance passage, not a clutch/interference
  fit or assembly success claim.
* The same two-ring stack now retains roughly 17 active witnesses after impact,
  rather than one. Last-0.5 s path/envelope are 6.83e-9/2.15e-10 m, both PASS;
  peak transient solve depth is 0.22185 mm and terminal proxy gaps about 5 µm.
  A saved post-impact same-build snapshot continues exactly for 1400 ticks.
* A single 3 s annulus drop has a 1.031 mm **transient impact peak**, not terminal
  depth; terminal gap is about 5 µm. Its selected one-body last-250-tick sampled
  pose bounds are exactly zero in this build. Population/clock/radius/completion
  are checked, and the same selected annulus fails a free-fall control with
  2.1582 mm motion. Last-solver impulse balances model weight times dt. Neither
  exact-zero sampled poses nor this internal balance is an immobility proof or
  validated fresh support-force/hardware-sensor evidence.

The annular baseline has 39 release Rust tests (the observational ledger adds
four), plus installed annular, API, settlement/radius, option/inertia guard,
self/static-wall and source-regression checks. Fresh replay
of the preserved **unannotated solid** 20-part tape matches 0.4 at every one of
2800 native ticks and all 14 actual retained-lift grade dictionaries. This is a
solid-scene compatibility check, not an annular throughput or whole-training
performance claim. Native benchmark annular contacts can change because their
semantics are now explicit/corrected; older V3 jitter and Linux paired-grasp slip
failures are not retroactively fixed or requalified.

`cached_pile_contact_geometry()` is a read-only diagnostic of the **last
pre-integration solve**, not terminal contacts. It returns body-frame local
witnesses/normals, pair/leaf IDs, signed gaps, eligibility and model world-impulse
Ns estimates. Interpret its points with saved **pre-step** poses, never current
post-correction poses. It is not a fresh force sensor or lift-admission oracle.
`diagnose_annular_stack.py` records patch counts, attitude, energies and failures
without changing damping or suppressing nonfinite inputs.

The first generic public import remains arm-free `from_catalog_part` /
`add_catalog_part`. Canonical MJCF compilation still rejects unrecognized bore
annotations, and low-level compiled geometry/pose records now reject extra bore
or axis fields instead of silently ignoring them. Native annular kinds are not
accepted by that mixed-scene description. Continue explicit convex cells for
new arm/data scenes until a separately validated, hash-pinned override contract
exists. Supplied inertias are not rewritten from geometric density. General
annular grasping, arbitrary hollow material meshes, hardware calibration, clutch
and broad catalog/pile qualification remain outside this evidence. Preserve old
0.4 environments/snapshots/receipts; adopt 0.5 only via a deliberate new build,
fresh worlds and snapshot frame **05**.

### Original target52 physical-state regression (cold-cache reconstruction)

`capture_target52.py` recovers all 100 public body poses/COM velocities, six
joint positions/velocities and arm frames from a **fresh** exact original
instrumented 0.4 replay. It checks all 5000 original per-tick public digests
against `physics-grasp-target52-diagnosis/baseline04.json` before emitting
`fixtures/target52-cold-initial.json`. No incoming World snapshot is read.
The original 0.239002538 mm warm-history slip failure remains preserved.

The numeric fixture deliberately does **not** export contact caches. Its
consumer starts cold at original tick2700, with target52 fixed, the original
paired height/IK/bias-compensated PD controller, dt2ms and unchanged 5000-tick
lift/slip/depth gates (60/0.1/0.05mm). This is a new cold-cache task regression,
not exact continuation of the old warm-cache trajectory. The test-only importer
is not a production or cross-build snapshot API. Initial arm frames reconstruct
to within 3.34e-16; geometry remains the corresponding engine's primitive3001.

A bounded comparison on Linux aarch64 found:

| Engine | Lift mm | Max slip mm | Arm depth mm | Result |
|---|---:|---:|---:|---|
| Original 0.4 `b90f0dc`, cold |64.922866|0.032130364|0.029810932|PASS|
| Current 0.5 `5fac16e`, cold |65.149161|0.246357674|0.029609270|FAIL|
| Experimental 0.6 normal block, cold from start |64.932767|0.012698547|0.029609270|PASS|
| Same unchanged 0.5 prefix through pick1279, then normal block |65.050975|0.132120441|0.029609270|**FAIL**|

The original cold control therefore does not reproduce the original warm burst;
current0.5 nevertheless has a reproducible **same-target physical initial-state**
failure. At current pick1280 the fixed jaw loses its actual-contact warm row,
opposite-jaw warm rows remain and the unchanged local solve's last update
residual jumps from7.9e-7 to4.02914. A large preprojection velocity/spin error
reaches integration; the next slip sample fails. This motivates a focused
mixed actual/speculative coupled-normal investigation, not altered geometry,
cache clearing, extra solver budgets, weaker gates or a target100 substitution.
The residual is the native impulse-update metric, not force certification.

Reproduce the explicit expensive, gate-asserting regression (requires the pinned
robot XML, SHA256 `982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805`
and its original sibling assets):

```sh
LEGOPHYS_TARGET52_ROBOT="$ROBOT" cargo test --locked --release --features python \
  --manifest-path rust/legophys/Cargo.toml target52_cold_initial_qualification \
  -- --ignored --nocapture
```

Set `LEGOPHYS_TARGET52_AUDIT=1` for the existing native textual audit at
pick1279..1281. This observer does not change budgets or dynamics.

**Experimental 0.6 is not recommended for adoption yet.** The added mixed-jaw
normal block enumerates all four active sets of the exact 2x2 unilateral normal
subproblem, with tangential/rolling/twisting impulses fixed during that block.
It includes both rigid-body and generalized-arm cross responses. The subsequent
original scalar rows retain their original Coulomb/rolling/twisting laws. No
compliance, regularization, solver cutoff, force, material, geometry, timestep,
outer sweep ceiling or outcome gate changes. Each sweep now does extra block
work; there is no equal-work or performance claim. This is intentionally changed
dynamics, NOT an observational noninterference patch.

The full-from-start pass does **not** close the previously observed transition:
a predeclared same-state intervention reproduces original0.5 slip exactly with
a TEST-ONLY block bypass through pick1279, clones that **same exact test-native**
state with bincode, then enables the block for the remaining3720 ticks. This
still fails0.1mm at0.132120441mm. Both the unchanged0.5 baseline failure and this
stronger RED falsifier are retained. The test-only bypass is not serialized and
is not a public/runtime setting. Full-task pass involved earlier trajectory
changes; the remaining mixed normal/tangent/angular coupling needs diagnosis.
Run the RED falsifier explicitly with `target52_same_transition_counterfactual`
and `-- --ignored --nocapture`. Never relabel it as a pass or erase it.

The experimental package is explicitly0.6.0 with snapshot frame06. Neither old04
nor05 snapshots may be loaded into it; even matching06/version labels do not
replace exact-native identity verification. Active collection/training remains
unchanged0.4. `qualify_normal_block.py` replays existing teacher and partial real
command actions from fresh XML/qpos, validates new-native observer-off/on exact
physical transitions and model impulse accounting, and recomputes the original
unmodified teacher grader. It does not certify complete four-command collection,
general grasp reliability, arm/static/generalized/physical-angular force
accuracy, or hardware forces. Historical observational qualification scripts
remain pinned to their historical native builds and are not new0.6 assertions.

### Test-only original-law geometry elimination: numeric population, not task repair

`rust/legophys/GEOMETRY_LINEAR_MODE_PLAN.md` (frozen69bf16f) and
`GEOMETRY_LINEAR_MODE_OUTCOME.md` document a finite6x6 law-mode elimination
implemented only under cfg(test), sourcea1a0767. Audited original rigid-contact
geometry determines sliding/rolling directions for BOTH roles and BOTH signs;
original response matrices, force cones, affine momentum and ONE unchanged
native sweep decide acceptance. No geometry/operator regularization, forcedspin,
root initializer, law/tolerance/force-limit change or longer iterative solve.

The ONE frozen13-case cohort passes NUMERIC_ONLY: five hard real packets cost
17charged block units each (not equal-flop PGS equivalents), native update norms
≤2.436e-11; symmetric original no-op and seven analytic original-PGS controls
also pass at unchanged1e-6. All four finite candidates are evaluated and only
one admitted for each hard packet. Row-permutation/world-rotation velocity
errors≤5.173e-12. The previously failed baseline-prelocal packet now passes this
NUMERIC test, but every earlier failed cohort/task outcome remains preserved.
Ordinary49tests pass in both default/python configurations (overlapping, not
98unique tests); python has16ignored tests, including expensive/manual probes.

No World integration, runtime wheel/adoption, task-slip rescue or calibrated
force claim follows. The retained root still spins about[-3.08625,7.60604,.000155697]
rad/s. Active collection remains unchanged04; next eligibility/degeneracy/law-mode
falsifiers need a separate frozen phase before execution. Exact-native snapshot
isolation remains mandatory; numeric row protocols are not World snapshots.

### Test-only producing-stage finite6x6 integration: five-path protocol remains RED

`ORIGINAL52_FINITE_INTEGRATION_PLAN.md` (5095217), sourcef008ba0 in isolated
branchphysics/original52-finite-integration from parentqualifiedafeddb4, wires
the unchanged finite6x6 factory only under cfg(test,python), defaultOFF, after
unchanged24global sweeps and inside the same256local work ceiling. Trial
admission is transactional and uses only actual current rows/Body/dq, never
numeric packets/root witnesses. No production/runtime change.

The ONE frozen five-path attempt is RED: both5000tick cold06paths match parent
control exactly and each other, BUT coldON has0eligible factory attempts across
4578local stages, so provides NO finite-admission/transaction coverage. ONE
1280tick prefix is finite, but its same-build bincode clones fail the frozen
re-serialized-byte equality gate. All3reached suffixes are explicitly BLOCKED,
not executed/repaired/rerun. Actual Worldticks11280 versus planned22440; allfive
outcomes and first failure retained. Original13numeric reports/witnesses remain
byte-identical and ordinary49overlappingtests pass/python17ignored.
`ORIGINAL52_FINITE_INTEGRATION_OUTCOME.md` records exact evidence/limits.

Snapshot byte mismatch is NOT yet diagnosed as physical divergence or harmless
map ordering; no original snapshot bytes persisted. Do not waive that gate,
clear caches, normalize states, claim the reached controls reproduced, or call
coldPASS an original grasp-slip repair. A separately scoped component-level
snapshot diagnosis is needed; no runtime adoption/force certification follows.

### New1280prefix snapshot diagnostic: serialized values equal, workspace map order differs

`ORIGINAL52_PREFIX_IDENTITY_PLAN.md` (d0ce989), instrumentationa700cef in NEW
isolated77e4-derived worktree, executes exactlyONE original1280tickprefix then
only same-NEW-build serialization/inventory, no suffix/finite candidate. Five
raw/inventory states O,A1,B1,A2,B2 preserve every serializedtypedvalue/floatbit,
mapactualorder and vectororder. All499map keyedcontents/9563f64/112488f32bits
and publicgetters match;28workspace.sub_detectors maps reorderfirstclone and21
secondround. RawO→A1/B1diff349bytes;independentA1/B1equal;secondrounddiff164bytes.
All five readonlyinspection mutationguards pass. Separate observerinstanceid
changes are explicitly observational, not a hidden physicsdifference.

A clearly POST-CAPTURE independent fixedLEstream reconstruction (79fbcd6)
reproduces all five1108006-byte native streams from typedORDEREDgraphs exactly,
without writing/loading/reordering a native snapshot. Full serialized coverage
is demonstrated; private mapcapacity/hasher and process-local opaque cache
behavior remainUNRESOLVED. H1notfalsified forCAPTUREDFIELDS, NOT a harmless-
continuation/globalcache-equality or original52task-slip repair claim.
`ORIGINAL52_PREFIX_IDENTITY_OUTCOME.md` contains exact hashes/paths/scope.

Old f008fivepath remainsRED/3BLOCKED: its byte gate was NOT waived or retried.
No physicalsuffix, runtimewheel/adoption, dependency/canonicalserializer patch,
force/root/spin certification or newWorldcommission follows. Currentpython
population50nonignored/18ignored includes one newpure schema test; this phase
ran ONLY thatpuretest and oneignoredprefixcapture, not all50ordinarytests.

### Original05 live/first-restore identity harness: BUILD/PURE ONLY, not commissioned

`ORIGINAL05_LIVE_RESTORE_CONTROL_PLAN.md` (initialfreeze13fb535; current exact
plan in checkpoint) and implementation076161b add only cfg(test,python)
comparison/evidence/harness modules in a NEWdd178-derived worktree. The future
ignored experiment would keep originalO LIVE/never-deserialized, make A/Bfirst
restores once in SAMEbuild and compare fixed3720controls after one1280prefix
(max12440ticks). It has NOT been invoked or commissioned; currentWorldcalls0.

WholeWorldserializedfields inclstaticgeometry/model/material traversed every
posttick in exacttypedbytes. Onlytwo source-proved preciselytypedworkspace maps
permit entry-order differences; actualorders retained separately. Onlyscoped
observerinstanceID is observationallyexcluded and losslesslyrecorded. Allother
values/bits/map/vectororders strict; no hash-only acceptance. Staggeredfirstdiff
stops before advancing laggingcontrol; no alignment, clone-until-equal or oldgatewaiver.

Finalcompile/PURE3testsPASS + independentdecoder:24explicitpredicatecontrols,
all5ALREADYcapturedJSONprojections/actualmaporders/IDs recoveredexactly,
staticgeometrybit and realorderdeltas and3recordstream losslesslyreconstructed,
resourcecapwriters failbeforeoverrun. Fullview4,197,135B, order52,926B; no static
fields dropped. Currentpythonpopulation52nonignored/20ignored, NOTall52rerun;
onlyexplicitpurefilter(includingignoredJSONfixture)executed. Source/binary/caps/
costs and scope in `ORIGINAL05_LIVE_RESTORE_BUILD_OUTCOME.md`.

No Worldconstruction/deserialization/steps/newsolver/parameter/features/Cargo/
runtimewheel/main/shared/teacher/service change in thisbuildphase. Private/
unserialized/intrasweep states remainUNRESOLVED; no actualcontinuation result,
original52repair, calibratedforce or runtimeadoption follows. Parent must inspect
and separately commission ANYphysicalinvocation. PreviousfivepathRED/3BLOCKED intact.

Harness-only correction `1966f5b`, atop the frozen ed8c9d95 delivery, fixes two
precommission source-audit findings: exact comparison now precedes fallible
telemetry and retains simultaneous divergence/error classifications; terminal
phases/cases are ordinary-unwind guarded, with a small best-effort summary before
terminal work and a fallback after final-write failure. No lagging control is
stepped or aligned. Checkpoint-001 remains immutable; correction is separate.
Scoped locked release/python compile PASS, **five PURE tests PASS** (69 filtered),
independent decoder PASS, **zero World calls**. The five required opaque-byte
ordering fixtures, telemetry unwind, nine terminal phase success/error/unwind
combinations and case/summary recovery checks passed. Expected injected panic
hooks are caught; no universal abort/OOM/kill safety or IO atomicity claim.
Current source population54 nonignored/20 ignored, NOT full-suite execution.
New binary SHA256 `69b15511172e776dd1d8f7273ad1cdcd330f143dcef51c6b8da72aa9eb0faae7`;
exact commands/receipts in `ORIGINAL05_HARNESS_CORRECTION_OUTCOME.md`. No native
physics/serde types, solver/Cargo/features/geometry/motor/material/gates changed;
original protocol/bounds/exceptions and original grasp-slip RED remain. The
ignored physical test is still **UNCOMMISSIONED and UNINVOKED**.

### Passive producing-stage accounting: new BUILD/PURE ONLY allocation

Historical physical001 separately ran exact69b155 native once: captured-state
identity held for the sampled population while ALL three original slip gates
stayed RED. That completed commission does NOT extend to this new native/test.
Separate frozen plan d05041a, implementation19e2e95 plus final PURE protocol
coverage9beec81 adds defaultOFF cfg(test,python) passive hooks, not a solver fix.
Future design is one NEW live original05/OFF fixture1280prefix+EXACT2steps,
max1282ticks, no restores or foreign native snapshot inputs. Actual goal/motor/
bias, rows/J/response/inertia, global/local call/sweep update norms, linearized
integration/drift and paired arm/pile repairs are recorded with strict ordering,
fixed preallocated typed arenas and one shared8GiB total budget. Observer remains
OFF; native World/Body/Row/Robot/Contact serde fields unchanged. No extra queries,
sweeps, solver/settings/geometry/motor/threshold/friction/Cargo changes.

Locked compile/non-test check PASS; exact4stagePURE +5existingPURE tests PASS,
both independent decoders PASS. All are ordinary vectors/callbacks/JSON/sidecars;
**ZERO World construction/deserialization/steps in this allocation**. A bounded
reader reconstructs the first three existing ordinary control views exactly;
no fresh O has been constructed or compared in the new native. DefaultOFF
callbacks have0sideeffects; phase/cap/error/unwind and malformed streams reject.
Current population57nonignored/22ignored, NOT full-suite execution. New binary
SHA256 `6b717b329b9ad7bd8460c2a4cf4841123aef0c823626565af068fabbe07cfe63`.

Future ignored stage test is **UNCOMMISSIONED and UNINVOKED**; actual packet
cost/phase/control matches and numeric stage closure remain untested. Update
norms are not physical-law residuals or force certificates. Original grasp-slip
RED, older checkpoints and opaque-state limitations remain intact. Details and
exact reproduction: `ORIGINAL05_STAGE_ACCOUNTING_PLAN.md`,
`ORIGINAL05_STAGE_ACCOUNTING_SCHEMA.md`,
`ORIGINAL05_STAGE_ACCOUNTING_BUILD_OUTCOME.md`. Parent review and a separate
physical commission are required before any future capture; no runtime adoption.

Later narrow correction42a59c5 fixes retained/printed stage completeness after a
final-write failure. The actual harness and PURE fixtures share one small writer
helper; prior-logic extraction d0b1327 demonstrably FAILED returned-error/unwind
expectations before the one-statement flag correction. All8 finalization cases
nowPASS; final scoped5stage+5existingPURE and both decodersPASS, zero Worldcalls.
New binary SHA256 `49bc2e889f69ac010f004cd154e7bcdea6cf68fd28faff17fcbb7670d6e93c4b`.
Checkpoint001 immutable; correction in separate checkpoint002. Prior error
classifications/nonzero assertion preserved; fallback best effort, no atomicity
claim. Hooks/solver/arithmetic/serde/types/caps/predicate/input unchanged; current
population58nonignored/22ignored, not full-suite execution. Exact RED/GREEN
receipts: `ORIGINAL05_STAGE_FINALIZATION_CORRECTION.md`. No physical commission.

### Exact original-core local256 numeric reproduction (not a repair)

Independent d6c24481-derived branch `physics/original05-local256-numeric` froze
plan d0f0634 and rawbit packet pins067737e before shared-core325cee4. Original
squeeze/sweep arithmetic now has ONE shared implementation in coupled/row_sweep;
Robot::sweep retains its existing recorder hooks and delegates to it. A numeric
component loader calls the SAME core without World/Robot/model geometry loading.
Mechanical source-token audit preserves operations/order/paired/legacy/flags.

Checkout-specific locked/offline release/python compile/PURE qualification passed
before ONE allowed baseline:2PURE tests (zero native sweeps), then exactly256
original shared-core sweeps reproduced all captured Begin/End states and LocalEnd
BIT-FOR-BIT,1913binary64 numeric fields/state plus strict slot/order checks.
Final ACTUAL returned norm bits40101dd7b258c50f (=4.029143129985882) match capture;
still above1e-6, NOT solver convergence, force calibration or task repair.
New executable SHAb5658017b432877508794fef477921750c2b3807bc23b234076788b0790e012e.
World construction/deserialization/steps/FK/collision/geometry calls0; no extra
sweep/perturbation/candidate/warm removal/root initializer. Old warm/slow-PGS
history and13case numeric-only roots were recovered, not relabeled novel fixes.
No runtime adoption/push or claim for unexecuted flag/legacy/contact families.
Details: ORIGINAL05_LOCAL256_NUMERIC_PLAN.md, ORIGINAL05_LOCAL256_PACKET_PINS.md,
ORIGINAL05_LOCAL256_NUMERIC_OUTCOME.md. Source worktree separate; physical stage
capture49bc2e and original grasp-slip RED preserved. Parent qualification follows.

### Opt-in motion-window settlement (0.3)

```python
world.configure_settlement(window_s=10.0, max_motion_m=1e-4)
world.step(round(10.0 / world.dt))
path = world.settlement()                       # criterion='path', unchanged default
excursion = world.settlement(criterion='envelope')
world.clear_settlement()                       # clear evidence, retain configuration
```

Disabled by default, this is a **sampled post-step pose diagnostic**, not sleep,
freeze, an equilibrium proof or a change to any solver setting. Every native
post-step dynamic body and all six moving arm links are sampled. Velocities
are checked for finiteness, not used as a substitute for observed pose motion:
geometric projection can move poses without corresponding physical velocity.

Two intentionally different metrics share the **same** per-body 0.1 mm default
budget. The query never silently switches criteria:

* `path`: sum of translation increments plus collision radius times sum of
  shortest angular increments, over every tick of the window. Out-and-back
  travel and alternating projection jitter accumulate. It can fail for a
  body whose entire excursion fits in a tiny region.
* `envelope`: a conservative window-wide upper bound on every pair of
  sampled poses, **not an endpoint displacement**. It is
  `norm(max_xyz-min_xyz) + radius * min(pi, 4*asin(min(norm(max_q-min_q)/2, 1)))`.
  Quaternions are normalized and sign-aligned to the oldest active sample
  before taking component ranges. The shortest relative rotation is at most
  pi; the range diagonal bounds all quaternion chords. This may overestimate
  true excursion, especially near the quaternion sign boundary, but does not
  certify an underestimated pairwise range. Bounded jitter may pass even
  when cumulative path fails; slow creep or an interior out-and-back excursion
  beyond the budget fails. It is explicitly a different meaning of settlement,
  not a projection-jitter fix or a loosened threshold.

For N ticks the detector retains N+1 poses including the start and current
end. Required ticks are rounded **up** from window_s/dt. Storage is bounded to
one window, capped at 1,000,000 ticks and 5,000,000 body/link-tick samples;
oversized configuration fails atomically. Queries rebuild ranges and sums
from that active window (O(population × window ticks)), avoiding subtractive
cancellation or stale extrema after eviction. This memory/query cost is opt-in.
A full window, nonempty population and finite normalized poses/velocities
are required. Invalid states, missing samples, short windows and capacity
exhaustion cannot pass either criterion. This does not bound motion between
native samples or certify support, overlap, grasp stability or CCD.

Each radius encloses the **transformed collision compound about the tracked
body/link frame origin**, including fixed child colliders, not a COM-relative
radius or a maximum of untransformed child radii. Its origin-centred AABB
corner norm is conservative, including native hollow primitives. Mesh pieces
still use their imported convex proxies, not arbitrary native hollow bores.
Tests check transformed compound corners and actual mixed-scene collider
samples, including welded fixed-child arm geometry.

`settled`, `status`, `motion_bound_m`, `worst_index`, and `worst_motion_m` follow
`criterion`. Reports **always** include `path_status`, `envelope_status`,
`path_settled`, `envelope_settled`, `worst_path_index`, `worst_envelope_index`,
`worst_path_m`, and `worst_envelope_m`. Every body row includes identity,
radius, signed-state finiteness, translation/rotation path, `path_bound_m`,
`translation_envelope_m`, `rotation_envelope_rad`, and `envelope_bound_m`.
`status` is the diagnostic reason (`disabled`, `empty_world`,
`insufficient_time`, `nonfinite_state`, `capacity_exceeded`,
`motion_exceeded`, or `settled`). `body_count`, `observed_ticks`,
`observed_poses`, `start_tick`, `end_tick`, dt/window/required durations,
`epoch` and `last_invalidation` identify the population and evidence interval.
Indices address `bodies`; dynamic body IDs are one-based, arm link IDs zero-based.

Configure/clear, reset/restore, arm addition and new-body spawn clear all
window evidence and advance its epoch; configuration survives reset/restore,
**evidence does not**. No earlier settled result carries into a new episode or
population. `step(0)` and queries never add samples. Invalid configure/reset
is fail-atomic. Enabled/disabled same-build worlds retain exact physical
continuation, including cached contacts and controls. Snapshot framing is now
`LEGOPHYS\x00\x05`; do not install this wheel over a running 0.2/0.3/0.4 trainer or
expect its snapshots to restore. Build/install into a separate environment;
activation for a trainer requires its explicit wheel upgrade and episode reset.

Initial 0.3 Linux aarch64 CPython 3.12 validation: 19 release Rust tests plus installed
`check_settlement.py` and `check_api.py` passed. The former covers benchmark
lifecycle and the admitted 20-piece mixed scene, six links, actual 0.5 ms dt,
and detector-off/on continuation. Synthetic tests compare the envelope to
brute-force true pose pairs with q/-q, near-180-degree rotations and evicted
anchors; test bounded jitter/path divergence, creep and interior excursions.

The shared V3 placement tape was replayed unchanged on that 0.3 Linux build with
100 bodies; detector-off/on poses and signed body velocities matched at all
12,701 ticks (no historical Mac pose samples were available for comparison):

| Window | Worst envelope mm | Worst path mm | Envelope / path at 0.1 mm |
|---|---:|---:|---|
| 5.4–9 s | 1.300035 (body 81) | 1.324162 (body 81) | FAIL / FAIL |
| 15.4–25.4 s | 0.0000253488 (body 92) | 0.00228357 (body 92) | PASS / PASS |

These are **same-build sampled bounds**, not cross-platform exactness. They
are not a reproduction or repair of the separately measured host path failure:
on that host, body 6 travelled 0.261657 mm in the late window despite XYZ
ranges [0.000163609, 0.000087613, 0.000048209] mm and alternating corrections.
The host cumulative path still **fails** its 0.1 mm budget. Projection jitter
remains a separate dynamics defect, even where an explicit envelope query
passes. Neither result establishes exact immobility.

Reproduce the local comparison with a folder containing the unchanged
`demo-v3.json` copied as `demo.json` (optional same-build `poses.npz` reference):

```sh
python rust/legophys/settling.py "$folder" --motion-only \\
  --report /tmp/settlement.json --capture /tmp/settlement-poses.npz
python rust/legophys/diagnose_settlement.py \\
  /tmp/settlement-poses.npz /tmp/settlement.json --output /tmp/diagnosis.json
```

The report preserves both criteria and raw capture-derived diagnostics;
`settling.py` explicitly asserts early envelope FAIL / late envelope PASS,
never a late path pass. Its same-build detector-off control has no monitor.

### Contact timing: do not grade terminal geometry with legacy peaks

`current_contacts()`, `current_arm_contacts()` and
`current_self_contacts()` are independent **cold, read-only geometry queries
at exactly the current returned poses**, including before the first step
and after all integration/position corrections. They do not advance time,
mutate warm-start caches or report solver forces. They return one deepest
negative signed gap **in metres per overlapping pair**; zero/positive
separations are omitted. Pair IDs are `(body_id,body_id,gap)`,
`(zero-based arm_link,body_id,gap)`, and `(arm_link,arm_link,gap)` respectively.
The self query applies the compiled subshape filter. Benchmark self-contact
is unmodeled and returns no pairs. Queries cost additional narrow phases;
do not call them every solver tick unless needed.

These are current **collision-proxy** overlaps, not certified material
distances, CCD, or impact-depth/force validation. Mixed pieces remain convex
hulls (2780 proxies in the admitted 20-piece scene), not native arbitrary
hollow tubes. Primitive tube queries retain their documented finite-search
and manifold coverage limitations. Reporting no proxy overlaps is not a
proof of no material intersection.

`current_contacts_with_methods()` returns the same overlaps as
`current_contacts()`, as `(a,b,gap_m,method)` rows. Static cuboid compounds
against box/convex-polyhedral compounds use `f64-static-polyhedral-sat`:
face axes from stored proxy vertices and every edge-cross-edge axis,
with both directed interval escapes for containment. Each convex child pair
is tested separately; the reported pair depth is the maximum child-pair
penetration, **not** a hull filling compound cavities or a global minimum
translation resolving the entire nonconvex compound at once. Touching and
separated pairs are omitted. Coordinates derive from actual returned f64 poses
and stored f32 proxy vertices/child frames; this is not material-mesh precision.

Other populations are explicitly identified: homogeneous benchmark table
support uses `benchmark-table-support`; unannotated curved static pairs and
body/body pairs retain `f32-parry-manifold`. Explicit annular-leaf populations
use `native-annular-finite-search` after outer-collider candidate generation,
with the bounded material refinement described below. This is not a certificate
for every mixed leaf or for globally exact curved/hollow material depth.
Consumers requiring stronger evidence must fail closed for an unqualified
method/population, rather than treating an algorithm label as admission.

A preserved 40-piece data state (episode `919c8462359cd457c8e46dca`, stored
tick 32650, source XML SHA256
`07556d282e230fb9ae0aa858fbbf0203eb99673d2829b623741e347eb828ad0d`)
exposed a **cold manifold bug**: the old static query returned 30.319662 mm
against `brick_0`. The exact imported convex proxy, not a different material
mesh, has a constructive upward separating translation of about 4.10758 µm.
The self-contained one-body fixture `fixtures/cold_table_plate.json` reproduces
the old 30 mm result; SAT returns 4.107582 µm and independently separates after
that explicit escape. Tests include containment, skew edges whose face axes
alone miss separation, and an empty compound gap. No threshold clamp or
minimum-of-disagreeing-oracles substitution is used.

**The 0.3 query-only change was not a dynamics fix.** The exact original native
binary (SHA256 `244cb8bbf5ffaf3c7d49559b531af7b174daf39d9561c377201ef8ea0014cb5b`)
and same-build snapshot (SHA256
`88abeecede9ea6829709eb74a13197b62c77de29e882fd3255302b10793ae411`) show:

* At tick 32650 the warm solver cached pair depth was 4.10175 µm while the cold
  query falsely returned 30.319662 mm. Over the next five native ticks, solver
  peaks were 12.96–21.46 µm and the warm static pair remained about 4.11 µm.
* A **fresh cold-start reconstruction** at those same poses feeds the bad
  30.319663 mm manifold into the original solver's first solve, moving body 1's
  origin z from 0.201170 to 0.263550 mm and introducing a rotation kick.
  The 0.3 query-only repair deliberately left that physical defect unchanged;
  the scoped 0.4 contact producer below is a separate dynamics change.

Keep the original failed rollout failed. Correct static query evidence does
not certify the cold-start solver response, earlier trajectory, or grasp.
The bounded audit scripts `diagnose_contacts.py --audit-fresh-step` (fresh pose
reconstruction) and `audit_contact_snapshot.py` (requires the expected native
hash **before** same-build restore) preserve this distinction. Never restore
that old snapshot into a newer 0.3 binary just because the version matches.
No solver settings, contacts, impulses or position correction were changed
by that separate query repair. The following 0.4 change addresses the measured
source defect; the original failed trajectory is not retroactively qualified.

### Native static-face contact producer (0.4)

For **typed** pile/catalog bodies contacting a flat compound of static cuboids,
0.4 first evaluates all static/convex leaf pairs using the f64 separating axes.
When each relevant minimum axis is a static cuboid face normal, it generates
the actual native constraint patch by clipping the convex incident face
against that finite reference face's four side planes. Every witness remains
on its incident/reference feature and its signed gap is computed from those
witnesses. The patch can contain multiple support points; it is not an
artificial attachment, single-point hinge, depth clamp, or a query result used
to hide old solver rows. Static position projection calls the **same producer**
for supported contacts. Existing integration, Coulomb solver, gains, tolerances,
gravity and controls are retained.

Each convex child is handled separately, preserving voids instead of building
a whole-compound hull. Separated supported populations produce no contacts.
Non-static-face minimum axes (including edge-axis contacts), nested compounds,
curved/native-hollow populations and arm/self contacts retain the original
f32 path; 0.4 does **not** claim universally robust polyhedral/curved dynamics.
The 0.4 homogeneous native-3001 benchmark did not adopt this static-face path;
0.5 separately updates explicitly annotated annular refinement below.
`solver_contact_methods()` identifies cached pile/static row producers as
`f64-static-face-clipping`, `f32-parry-manifold`, or in 0.5
`native-annular-finite-search`. It does not report arm/self row methods. Their
candidate path remains f32, with declared annular-body refinement where present.
Cold query methods and solver producer methods are separate APIs, not
interchangeable evidence of whole-trajectory quality.

Warm impulses are matched one-to-one by both local witnesses within the existing
prediction scale and a consistent normal; a cached impulse cannot be duplicated
across newly clipped points. A producer switch explicitly clears the foreign
workspace, feature rows and warm impulses. The per-pair producer identity was
introduced in **snapshot frame 04**, package 0.4.0. Version 0.5 retains it but
adds explicit annular metadata in **frame 05**; 0.4 and older snapshots are
rejected, not migrated. Preserve original wheels, snapshots and qualification
receipts; construct fresh episodes and pin the actual binary/build hash.

Scoped Linux aarch64 CPython 3.12 evidence:

* The same 40-piece pose reconstruction above, with the loader's default zero
  velocities, now generates 4.107582 µm for static pair (0,1). Whole-scene first
  solve peak is 21.8435 µm from another pair, not the old 30.319663 mm artifact.
  Body 1's first-step origin change is 0.09232 µm and angular change
  1.05346e-5 rad, rather than the old 62.38 µm upward/rotation kick. This is
  a fresh cold-start test, **not** a restore of the old captured velocity/cache
  state. A new same-build 0.4 snapshot continues exactly for 15 native ticks.
* The exact one-body proxy fixture checks contact normals, reference/incident
  witnesses, signed gaps, multi-point support, the same projection producer,
  explicit escape and deeper translation controls. Separate tests check finite
  face clipping, one-to-one warm tracking, producer-switch invalidation,
  unsupported curved/edge identity and compound voids.
* A typed support fixture sticks under a 40° gravity load, slides under 50°,
  and releases a prior static hold after switching to the above-cone 50° load.
  This is load-driven release, not lowering friction: canonical pair friction
  remains `max(table,body)` (the table's coefficient is 1). The existing
  independent stick/slide/release solver test remains applicable too.
* The catalog release-006 3001 manifest, SHA256
  `cd661da1f68a5bcf841e6746a4875342dcb8886fe6426859398c8f758a978a8d`,
  uses 61 explicit cells. At the **same** initial z=0.010599999999999998 m
  (4 mm gap), 1500 ticks and 1 s/0.1 mm motion budget, archived 0.3 reproduces
  its old failure: 0.56888545 m peak solve depth, about -0.157614 m X/Y drift
  and 0.075 m late path. The scoped 0.4 replay gives 0.0001202004 m transient
  impact peak, about 1e-11 m X/Y endpoint drift, 5 µm terminal proxy overlap
  and both late path/envelope PASS. The impact peak is **not terminal depth**.
  No part geometry, mass/inertia, placement or grading budget was changed.

Validation includes 27 release Rust tests and an isolated Linux CPython 3.12
wheel with installed API, settlement/radius, option/inertia rejection,
self-contact/static-wall, catalog and exact source-repro checks. These are
targeted regression results, not full-catalog, mixed-pile, grasp,
clutch, material-accuracy or cross-platform certification. Keep old failed
rollouts and the separately measured Linux primitive-grasp slip defect open.
Use `check_source_contacts.py` for the stored pose reconstruction and incompatible
snapshot/continuation checks; `check_catalog.py --xyz ... --window-s ... --report`
records explicit catalog-drop inputs and results without changing old receipts.

### Immutable local-geometry preparation cache (0.4 performance only)

The native static-face producer lazily caches each typed body's **immutable local**
vertices, face topology, normals and edge directions. It still composes the current
body pose with each original child transform and applies the same floating-point
operations in the same order on every call. No world pose, signed gap, manifold,
impulse, collision threshold, solver setting or geometry approximation is cached
or changed. A strong source-shape Arc plus identity check prevents address reuse;
copy-on-write/replacement geometry takes the uncached path instead of using stale
topology. Unsupported geometry does not poison a replacement shape.

This cache is explicitly excluded from serialization. Snapshot frame/payload 04
and the seven `profile()` counters are unchanged; restore/reset starts with empty
derived caches and reconstructs them deterministically. Continue to pin the exact
native build and create fresh snapshots when changing binaries: unchanged layout
is not permission to restore a foreign-build snapshot. Python methods still hold
the GIL; this change adds no threading, batching or lower-quality collision path.

Measured first Linux aarch64 CPython 3.12.3 / NumPy 2.2.6 comparison: the exact
logged 20-part, 12-training-action + 2-held-out-action tape, each 200 ticks at
0.5 ms, took 4.487 s native step wall time before versus 3.066 s with the cache
(**1.46x simulation-component speedup**). Pile narrowphase fell from 3.782 s to
2.306 s. This is not a Mac result, a renderer/policy/optimizer speedup or a whole
training-pipeline claim. Full physical/contact/grade-input records matched exactly
at all 2800 native ticks; independent same-build reset/restore checks remain
required. Timing counters themselves are not physical-state hashes.

The measured hypothesis was confirmed before optimization: an opt-in instrumented
baseline spent 2.105 s preparing dynamic polyhedra versus 0.830 s testing SAT pairs
and 0.174 s clipping, with 6.846 million polyhedra / 41.24 million vertices /
82.64 million edges prepared. The cache-only diagnostic replay reduced dynamic
preparation to 0.919 s (55178 cache hits, 39 builds, zero identity misses). Those
nested timers added about 11% observer overhead; speedup above uses disabled
inner instrumentation, not a sum of overlapping stage timers.

For bounded attribution, set `LEGOPHYS_PROFILE_NARROW=1` **before process start**
and use `world.narrow_profile(reset=True)` immediately around native stepping.
Counters are current-thread diagnostics, include nested wall spans, and are not
serialized. Cold geometry/grading reads must remain outside the captured step
interval. `profile_narrow_replay.py` replays the combined-run portable initial
qpos and logged targets in fresh worlds, never a Mac snapshot. Its deterministic
retained-lift grader is the exact repository class extracted without importing
Torch/rendering; it records the grading source hash and separate grade digest.
No policy forward/backward or image collection is substituted by this native
replay. The training owner must remeasure the actual combined Mac loop separately.

### Earlier exact-bounds rejection (separate 0.4 performance increment)

After the cache-only candidate, a separate increment moves the **existing exact
transformed-vertex AABB comparison** ahead of normal/edge allocation and rotation.
It still transforms every original vertex and computes the same min/max, then
uses the identical predicate and prediction margin already used by `pair_axis`.
There is no approximate bounding box, added epsilon, new collision threshold,
fewer vertices, merged hull, contact clamp or quality setting. Original child
indices are retained when inactive leaves are skipped, so feature/warm-cache
identity and contact order do not change. Unsupported geometry still rejects the
entire specialized producer instead of being hidden by culling a distant leaf.

On the same Linux 20-part, 14-action tape, native step wall time was 2.144 s
versus the original first 4.487 s (about **2.1x simulation-component speedup**)
and 3.109 s for the final cache-only replay. This remains neither a Mac nor a
whole-training-pipeline claim. Full physical/cached-and-cold-contact records
matched at all 2800 ticks, with all 14 actual retained-lift grade dictionaries
identical. The unchanged scene/tape has no task-learning claim.

Optional inner counters show why: 5.156 million of 6.679 million exact-bounds
leaf tests reject before normal/edge preparation. Fully prepared polyhedra drop
from 6.846 million to 1.690 million and SAT pair invocations from 13.692 million
to 3.379 million. **Clipping calls remain exactly 1,524,833 and Parry fallback
calls exactly 19,962**, not a reduced-quality contact budget. Dynamic preparation
falls from the instrumented original 2.105 s to 0.367 s. New counters distinguish
points transformed for bounds from points in fully prepared retained polyhedra.
The 32 release Rust tests cover boundary/prediction cases, culled child IDs,
warm-row matching, unsupported leaves, cache identity/COW and the exact cold-source
regression. Installed-wheel API/source checks additionally verify reset/restore,
failed-reset atomicity and saved warm continuation with derived caches rebuilt.

Legacy APIs are retained unchanged:

* `step(n)` returns the maximum pile depth encountered during those n
  solves, in metres; it is **not** terminal/post-step depth.
* `contacts()`, `arm_contacts()`, `self_contacts()` are the last solver
  narrow-phase/preintegration records (including small positive proximity
  gaps); corrections may already have moved the returned poses away.
* `arm_depth()` is the arm's historical peak since construction/reset,
  not current depth. `jaw_loads(body_id)` estimates last-step positive
  jaw normal loads in N from solver impulses; it is not a fresh geometry
  query or an experimentally validated force sensor.
* `fresh_depth_mm()` remains the older homogeneous arm-free diagnostic;
  unlike the new current contact methods its depth unit is **millimetres**.

### Opt-in per-native-tick SI impulse/couple ledger (observational 0.5)

`configure_impulse_ledger(enabled=True)`, `clear_impulse_ledger()` and
`impulse_ledger(body_id=None)` add diagnostic bookkeeping; default disabled.
They do not change dynamics, solver settings, material, forces, grading/admission
or hardware-validation flags. The port is based directly on published0.5, not a
merge/downgrade to the older0.4 diagnostic/frozen-solver branch. Annular geometry,
material patches, caches, strict import, package0.5 and snapshot05 are retained.
A new native is still a new snapshot boundary: **SAME EXACT NATIVE BUILD ONLY**,
not merely matching package/frame. Never restore an old/Mac snapshot into it.

Read `rust/legophys/IMPULSE_LEDGER.md` for schema, producer scope and reproduction.
Pairs have typed static/pile/arm endpoints, world Ns on B (A negative), separate
pure couple Nm*s, normal/tangent components, actual application point, explicit
reference positions/moments, gap/speculation and producer/phase. FINAL solver
impulses are recorded once, not warm+final. Actual late velocity-repair impulses
are separate producing-site records. Pose/joint corrections are **not forces**;
gravity/motor/aggregate-bias have separate channels. No legacy jaw visibility
filter defines completeness; unresolved projection child IDs remain explicit.

Only the final native interval of `step(n)` is retained, never an n-tick sum;
`step(0)` preserves it. Instance/epoch/pre_tick/post_tick/dt identify evidence.
Configure/clear/spawn/arm addition/reset invalidate it; detector-only config does
not. Invalid body IDs reject (arm links have a separate namespace). Observer state
is excluded from snapshots: restore starts disabled/no evidence/new instance;
same-build reset retains receiver configuration but invalidates evidence.

`body_velocity_impulses_complete` describes dynamic-body applied-impulse
bookkeeping only. Full arm momentum, unpaired-arm static reactions and physical
angular conservation remain incomplete; no opposite static force is inferred
from arm-only dq changes. Exact child attribution is not claimed where producers
lose IDs. Body filters retain GLOBAL arm diagnostics/counts with explicit labels.
Capacity100000 is an observation cap only; dropped diagnostics invalidate
completeness and never reduce solver work. Model-only, not hardware calibrated.

Qualification:43 release Rust tests (39 baseline +4 ledger), full installed
API/settlement/catalog/option/inertia/annular/MJCF checks, exact published0.5/new
off/on teacher32600 ticks/163 transitions, solid2800 ticks/14 actual grades,
fresh primitive grasp5000 ticks, five solid force controls6200 ticks, and explicit
annular stack1500 ticks. Real self contact distinguishes arm4/arm0 from static0.
Teacher residual arrays match the older diagnostic exactly; tick57's five late
static repairs directly record Jz0.0006380670713824858Ns. Frozen-I angular/linear
bookkeeping closes; physical angular transport remains separate and unvalidated.
The0.5 primitive fixture still selects target100 and passes unchanged gates; it
is **not** a fix for old0.4 target52's preserved0.239003mm slip failure. No runtime
activation or force-validation adoption follows from these diagnostic tests.
One additional predeclared20-tick low-energy arm fixture preserves exact
published0.5/new off/on parity and153 final arm rows, but produces ZERO late
arm/body velocity-repair records. That0.5 producing-site branch remains an
explicit test coverage gap; historical0.4 target52 evidence is not substituted.
No fixture iteration, injection or solver/accounting extension followed.

### Focused verification

With the installed wheel and `$trace` pointing to the admitted
`01e402dc2401...json` trace, from repository root:

```sh
python rust/legophys/check_api.py "$trace"
python rust/legophys/check_mjcf.py "$trace"
cargo test --locked --release --manifest-path rust/legophys/Cargo.toml --lib -- --nocapture
(cd outputs/solid_brick_v1/after-100 && python ../../../rust/legophys/check_python.py "$robot_xml")
(cd outputs/solid_brick_v1/after-100 && python ../../../rust/legophys/check_python.py "$robot_xml" --primitives)
```

`check_api` checks primitive SI free-fall velocity, cold initial overlaps,
version rejection, mixed pose/link/name/qpos mapping, signed velocities,
200 ticks = 100 ms action cadence, exact restore/reset continuations,
fail-atomic invalid reset (bad header and truncated payload), and
unsupported-scene rejection, with `mj_step` patched to fail. `check_mjcf`
checks self filters and a static wall. Its added self-mask probes still
allow all cross-compound contacts (otherwise the decoder correctly rejects
them). `check_python` checks 100-body drop and mid-grasp continuation,
immediate restored jaw loads/velocities, and the existing lift/slip limits.
Host 0.2.0 verification: actual CPython 3.12.16 / macOS ARM64 wheel build,
fresh isolated install and import passed; the two focused Python scene checks
and all seven release Rust tests passed. Solid target 85 lift/slip was
64.51563/0.07689 mm; primitive paired target 67 was 65.12001/0.04842 mm.
Both retained the existing 60 mm lift, 0.1 mm slip and 0.05 mm arm-depth
assertions and exact post-snapshot pose/contact continuations, plus immediate
restored signed velocities/jaw loads.

Linux aarch64 CPython 3.12 is **not equivalent to that host result**. With the
0.3 settlement/admission changes, solid target 85 passed lift/slip
64.51181/0.08224 mm. The primitive paired benchmark selected target 52 and
**failed** the unchanged 0.1 mm slip assertion: lift/slip
65.14071/0.23900 mm. Its 100-body and mid-grasp snapshot continuations passed.
A clean separate Linux wheel built from published `496cb7d` (0.2.0) selected
the same target 52 and reproduced the same printed lift/slip and failed gate.
This bounds attribution: the failure predates these additive changes on this
platform; it does not establish a cross-platform root cause or a solver fix.
Keep the primitive grasp defect open; do not lower the threshold or use the
older Mac target-67 pass as Linux certification.

These checks do not certify general pile or grasp stability; the V3 hold
failure and late-settling evidence below remain unchanged.

## Reusing the solve of groups at rest

`LEGOPHYS_REST_REUSE=1` (off by default; `0` or unset runs none of it) lets a
group of touching pieces that is at rest keep its last contact solution while
its contacts and velocities stay as they were (`src/pile/rest.rs`). It acts in
arm worlds only. Groups the arm or a held piece touches are always solved.
Contacts are still detected every tick. `legophys.CONFIG` reports the setting
and `World.rest_counts()` the groups reused and solved.

The memory belongs to the world and is part of `save()`: other worlds in the
process do not change a result, and a restored or reset world continues bit for
bit, also in mid-grasp (0.6.20 lost the memory, a difference of rounding size).
`reset()` keeps whether the impulse ledger is on; `World.restore()` starts with
it off.

`World.last_contact_impulses(body_id)` returns one body's contacts and gravity
of the last tick with exactly the ledger's values, without exporting the rest.

Two further switches need it and are off by default as well:

- `LEGOPHYS_STILL_PAIRS=1` (`src/pile/still.rs`) keeps the contacts of a pair
  while neither piece has moved more than 2e-5 mm or turned more than 5e-7 rad
  since they were found, and both are slower than 0.01 mm/s and 0.001 rad/s.
  Every other pair is detected anew each tick.
- `LEGOPHYS_REST_LIMIT=1e-3` raises the speed below which a solved group counts
  as at rest from 1e-5 to 1e-3 mm/s (angular: a tenth of the number in rad/s);
  while such a group is reused it stands still. Loaded piles otherwise creep at
  about 0.0003 mm/s, the solver's error, and are solved for ever.

`rust/legophys/bench/rest_cases.py` on `helper/perf2/fast-pile` compares slopes
near the friction limit, tipping planks and knocked-out blocks with full solving.

## Sweeping the grip more often

`LEGOPHYS_GRIP_SWEEPS=N` (off by default; 4 is the tested value) sweeps the
arm's own contacts up to N times per sweep of the pile. A one-gram piece between
heavy jaws otherwise converges too slowly: its grip force jumps from tick to
tick and it creeps in the hand. It costs time only while the arm touches
something.

`LEGOPHYS_GRIP_TOL=v` (off by default; 1e-3 is the tested value, from 0.6.22,
only together with `LEGOPHYS_GRIP_SWEEPS=4`) ends the sweeps of a group the arm
touches once a whole sweep changes no impulse by more than v x 2.67e-6 N s. A
firmly held piece gets there after a few sweeps; a slipping or pushed one keeps
all of them.

## Rounds around the arm

`LEGOPHYS_GRIP_LOCAL=N` (off by default; 64 is the tested value, from 0.6.23)
replaces `LEGOPHYS_GRIP_SWEEPS`. After each sweep of the pile, the arm's contacts
and all contacts of the pieces it touches are swept again, up to N - 1 times or
until a round changes no impulse by more than `LEGOPHYS_GRIP_SETTLED` (1e-2
tested, default 1e-6, unit as for `LEGOPHYS_GRIP_TOL`), or until 16 rounds bring
no progress. The rounds carry momentum, which takes far fewer of them. Sweeping the arm's
contacts alone solves a push against table and neighbour contacts that stand
still, and moved some pushed pieces by 10 mm and more; it also still lost pieces
below 1.5 g far under the friction limit. `tests/test_grip_limit.py` checks the
limit on a pinched block from 0.1 to 150 g. A trusted but slow answer comes from
`LEGOPHYS_SUBSTEP_SWEEPS=2048` (default 128).

Known miss: in one push among 145 pieces (`pile_0218/traj_c3a460ca57606302c468`) the reference lets the piece
go after 17 to 18 mm in five of five shifts of at most 0.05 mm, this setting
carries it 63 mm in four of five. Only with `LEGOPHYS_GRIP_TOL` at 0 and
`LEGOPHYS_GRIP_SETTLED=1e-4` together does it agree (18 mm); that is too slow
for general use.

Weak spot: rounds that stop without settling. In three recordings with 115 to 144 pieces 3 to 4% of the calls ended
after 16 rounds without progress, in seven hard dense scenes 2 to 48%; the limit of N rounds was practically never
reached. The worst was the place in `pile_1823` (117 pieces): 48% stopped unsettled, and in 16% of all calls the last
round still changed an impulse by more than 0.005 N; in the other six scenes that was about 1% or less. The sweeps of
the whole pile go on after such a call. No failure has been traced to it, but the forces around the arm are less
accurate there. In such scenes the outcome can hang on rounding: `pile_0063`, `pile_1205` and `pile_1823` failed with
0.6.23 and succeeded with a build that differs from it by rounding only. The slow answer cannot decide them either: with
`LEGOPHYS_GRIP_SWEEPS` at 1 it failed in all three, at 4 it succeeded. Compare settings over many scenes, not one.

`LEGOPHYS_FAST_ROWS=1` (off by default; always on with rounds around the arm)
sweeps the pile with everything constant worked out beforehand
(`src/fast_rows.rs`): same rows, order and laws, results equal up to rounding,
about 1.8 times faster solving.

`LEGOPHYS_STICK_FILTER=1` (off by default) skips exact sticking solves whose
result would be thrown away because a loaded contact slides. A small solver
(`src/stick_filter.rs`) proves the sliding at about a sixth of the cost;
whenever it cannot, the exact solver runs as before. Results stay the same to the
last bit. It helps most in grasps where a pile that the arm does not touch slides.
While the arm touches something, it is asked after the first 8 sweeps of the
iterative pass, which then ends there too.

0.6.24 changes speed only: with the settings of 0.6.23 plus `LEGOPHYS_STICK_FILTER=1`, 24 whole recordings of 40 and
more pieces took 21% less time (100 and more: 24%, under 40: 4%), timed side by side. One tick from the same state
differs from 0.6.23 by at most a few 1e-6 mm, which is rounding; over a whole recording that can grow until single
pieces end up elsewhere, so a recording reproduces only in its own build. Known and left alone: the contact query
for small tubes above the table gives some gaps up to about 0.04 mm too small.

## A hand pressing on a big pile

While the hand presses on a pile, a hundred pieces hang together in one group of about 1800 contacts. A sweep passes
force only from neighbour to neighbour, so the load reaches the table after thousands of sweeps (8 such problems
needed about 400 to more than 20000 until no impulse changed by 3e-7 N s in a sweep), and every substep ran to its limit of 128, far from the answer. That is a stiff
chain, not a cycle and not a tolerance just missed. Three opt-in settings from 0.6.25; without them results are those of
0.6.24 to the last bit. **Only the last one is fit for use; the first two change pushes and must stay off.**

- `LEGOPHYS_GRIP_WIDE=N`: do not use. Up to N sweeps with momentum over the arm's whole groups (`wide` in
  `src/fast_rows.rs`) instead of 128 with rounds around the arm; while the arm presses on a piece from two sides or
  touches one below 1.5 g the 128 sweeps with rounds run as before. In the recorded push of pile_1215 it presses
  30-40% less hard with 48 sweeps and the piece ends 12 mm from the goal; 96 sweeps miss by as much. 0.6.23, 0.6.24
  and 512 plain sweeps agree with each other and end at 0.6 mm.
- `LEGOPHYS_NEAR_PAIRS=v`: do not use. Contacts are kept while no point of the region where two pieces meet has moved by
  more than v mm since they were found (`src/pile/near.rs`), also between arm and pieces. At 3e-3 the pushes of
  pile_0946 and pile_1946 miss by 12 and 73 mm, at 1e-3 that of pile_1946 by 77 mm, against 3 to 6 mm in 0.6.23,
  0.6.24 and with 512 sweeps. Finding the contacts of the arm and of all pieces it touches anew does not cure pile_1946.
- `LEGOPHYS_PAIR_THREADS=N` looks for contacts on N threads, same result to the last bit. For a single simulation with
  free cores; it gains nothing where every core has its own simulation. 4 threads: about 1.25 times as fast while the
  hand goes down and presses on pile_0113 (two runs each, alternating, on a busy machine).

Both together were compared with 0.6.24 and 0.6.23 on 78 recordings and 60 grasps of a model. Successes 0.6.24 / both /
0.6.23: recorded grasps 26/25/25 of 26, places 26/24/24 of 26, pushes 23/21/26 of 26, model grasps 30/23/24 of 60. The
recordings were made in 0.6.23, which favours it. While the hand holds its press on pile_0113 both together were no
faster than 0.6.24.

Detection of a contact between arm and piece can return millimetres of overlap where the two hardly touch (8.4 and
11.6 mm in 2 of 116 runs with both settings; looked at from nothing the same pose came out right in the case traced).
The piece is thrown off. With `LEGOPHYS_NEAR_PAIRS` such a pair is looked at again from nothing. It was never above
0.41 mm in about 250 runs of 0.6.23 and 0.6.24, which do not have this check.

Tried and dropped: a Newton solve of the whole group (50 to 300 factorisations per substep, because pieces rest on far
more contacts than needed); sweeping only the rows that still change (5% faster, and once a pile flew apart).

`LEGOPHYS_DIAG_SOLVE_DUMP=folder` writes the solver's problems while the arm touches a piece, one run of eight in every
`LEGOPHYS_DIAG_SOLVE_EVERY`, for studies outside the engine.

## Compiled MJCF scenes

With the wheel installed, from the repository root:

```sh
trace=$(find "$PILE_ROOT/sft/50d51bd1-continuous-grasp-v2-unwalled/full/traces" -name '01e402dc2401*.json')
python rust/legophys/check_mjcf.py "$trace"
python rust/legophys/replay_trace.py "$trace" --repeat
```

`mjcf_scene.load(model_xml, robot_assets_directory, qpos)` compiles XML using
MuJoCo for defaults, inertias, body frames and mesh decoding. Only legophys
advances dynamics. Static boxes (including walls) are welded to a fixed
compound with the plane backed by a finite slab. Each free body uses its
own mass, COM, principal inertia, collision transforms and friction. Named
active solid pieces are preferred; otherwise the collision mesh vertices
are hulled separately. This loader targets the canonical six-axis SO-101
and free-joint pile schema, not arbitrary MJCF. `World.control` takes six
position targets in radians without adding a second gravity compensation.

Arm self-contact uses the difference between the two point Jacobians.
Welded bodies share a compound; the self-pair list applies MJCF parent
filtering, body excludes and bidirectional contype/conaffinity tests.
`check_mjcf.py` tests a probe overlap, its disabled-mask and explicit
exclude controls, and a temporary wall. The decoder rejects explicit contact
pairs, equality constraints, tendons,
noncanonical joints/actuators/gravity, dynamic planes, unsupported shapes and custom
geom user data (including tube annotations). Mixed collision masks or body
excludes outside arm self-contact that would disable otherwise unconditional
cross-compound pairs are rejected, not silently approximated. Direct
`World.from_compiled(xml, description_json)` is a low-level trusted decoder
boundary, not a general MJCF loader or a substitute for these model checks.
MuJoCo material/contact options are not reproduced in full; the solver's
reported loads/depths retain the fidelity limitations described below.

Compiled option flags are now fail-fast checked: all nondefault disable and
all enable bits are rejected **except** `filterparent=disable`, which is
implemented by the explicit allowed self-contact-pair decoder. Explicit
`gravity=enable`/`contact=enable` defaults remain accepted. Before this guard,
six temporary canonical-scene variants (`gravity`, `contact`, `actuation`,
`constraint`, `damper` disabled and `energy` enabled) compiled successfully
but produced exactly the baseline native state after one tick. This measured
acceptance proved those requests were ignored, not that disabling them had
been implemented. `check_scene_guards.py "$trace"` now requires all six to
raise an option-flags `ValueError` before world construction; canonical tests
and the supported parent-filter/default probes remain accepted. MuJoCo
stepping is patched to fail throughout that test. The guard changes admission,
not accepted-scene controls or dynamics, and does not claim support for other
MuJoCo material/contact options merely because their flags have default values.

Compiled per-body gravity compensation must be **finite zero on every body**.
The native model has no `body_gravcomp` force term. `mjcf_scene.load` rejects
nonzero or nonfinite compiled values immediately after compilation, before
constructing a native world, with the offending body ID, name and value. It
neither implements compensation nor changes native gravity, bias, damping,
armature, geometry, material, options or accepted default-zero controls. The
low-level trusted `World.from_compiled` schema/handling is unchanged; bypassing
admission is not compensation support. Pre-fix accepted configurations remain
known unsupported-input failures, not retroactively validated physics evidence.

`check_gravity_compensation_guard.py` checks real arm and free-body `gravcomp=1`
XMLs, compiled NaN/infinity boundary fixtures, unchanged caller XML/qpos and a
live world's populated caches/physical state/observer evidence after rejection.
Current actual004/005 source XMLs are separately compiled and verified all-zero;
that check does not relabel their prior qualification or change grading flags.
MuJoCo dynamics is forbidden throughout. The guarded Python wrapper needs its
own wheel identity/install validation even when the native binary is unchanged.

Compiled moving-link inertia is also checked against the **actual native arm
reader**, not just collision/FK agreement. The compiler adapter aggregates
all bodies welded to each moving link, including visual/noncontact bodies,
into SI total mass, COM and full COM-centred tensor in that link's frame.
The low-level 0.3+ description requires six `link_inertials` descriptors; Rust
compares them to `Arm::load` before constructing a world. This is admission
evidence only: the solver still uses its established native inertials.
`src/arm/dynamics.rs::Link::read` still adds the known `camera_mount` payload
with canonical constants. Unsupported changes are rejected, not silently
substituted or claimed as arbitrary payload import.

The absolute comparison tolerances are 1e-10 kg mass, 1e-8 m maximum COM
component error, and 1e-11 kg*m² maximum tensor component error. They allow
the existing rounded canonical camera constants and compiler roundoff, not
a new solver setting or an added physical payload. A unit test independently
perturbs mass, center and tensor and rejects nonfinite inputs. Before the
guard, changed camera mass/offset/name and an extra fixed massive child all
compiled successfully; mass/offset/extra-payload variants even matched the
baseline native one-tick state despite requesting different inertias. On the
rebuilt wheel, `check_inertia_guards.py "$trace"` requires all four to raise
`compiled arm inertia mismatch`. Canonical and a zero-mass visual child remain
accepted with identical native continuation. Rotated/post-step mixed-scene
reimports are covered by `check_api.py`; no MuJoCo dynamics is stepped.

The rejection checks are **not a complete arbitrary-MJCF validator**. The
low-level description is trusted compiler input, not an untrusted alternate
scene format. Passing these checks establishes neither full MuJoCo option
fidelity nor general welded payload dynamics support. No solver settings or
accepted-scene dynamics were changed to mask either admission defect.

`replay_trace.py` verifies the XML hash and nonrobot qpos. It starts from
the trace's first pose with zero velocities, settles until five consecutive
100 ms samples are below 0.5 mm/s, then plays the recorded `goal_radians`
without feeding recorded object poses back to the engine. The frame-state
digest covers all brick poses and six joint angles. Success requires ten
terminal frames with positive normal force above 10 µN at each jaw and
target surface speed below 30 mm/s. This is not a lift test. Slip is
translation in the fixed-jaw frame over bilateral samples.

### First admitted replay and force audit

`pile_0001-01e402dc2401`, 20 mixed parts / 2780 collision meshes, brick_11:
settled in 0.8 simulated seconds, then 95 commands at 10 Hz (19000 steps).
Ten terminal bilateral frames, 0.000319 mm relative travel over bilateral
samples, 1.211 mm maximum target displacement, peak arm/pile overlap
0.02788/0.02479 mm. Two independent loads matched every frame's poses
and joint angles (digest `3bd9779f9c6df0fa5be00d65e754c208cabc153c75c865964d0edb0df68ff35d`).
Initial 32.45 s timing included self-checks incorrectly nested inside
arm-pile manifold iteration. After moving self-checks to run once per step,
the profile before performance work was 22.13 s wall for 9.5 s simulated:
0.025 broad/setup, 6.569 pile narrow phase + rows, 12.307 arm preparation
including narrow phase and self-contact, 2.677 solver, 0.004 joint
projection, 0.312 updated arm geometry projection, 0.189 integration
and pile projection; remainder Python and timing overhead.

The recorded command is -0.0784660795 rad. With kp 998.22 Nm/rad and
2.94 Nm cap neither endpoint saturates. Replaying the original integration
state and controls in MuJoCo reproduced positions within 3.1e-10. Final
angle -0.0784656475, motor -0.00043031 Nm, bias -0.00035971 Nm. Net
constraint 0.00007046 Nm at 33.43 mm lever corresponds to 0.00211 N
if entirely normal, near the measured 0.00176 N. Rust angle -0.0782818951,
motor -0.183857 Nm, bias -0.000359 Nm; 0.151383 Nm normal plus 0.032115
Nm tangential balances this, yielding 4.455 N at 33.98 mm. `jaw_balance`
reports q, dq, motor, bias, normal/tangent/rolling torque, total normal
load and load-weighted absolute lever sum (N mm). Roughly 6 micrometres
of closure explains the divergence. Torque balance alone cannot validate
either contact law physically. MuJoCo's two normal forces sum to 0.00259 N,
below the target's 0.00368 N weight even at unit sliding friction.

### Primitive display exchange

From `rust/legophys`, run `python ldraw_primitives.py /path/to/source/ldraw 3001 primitives-3001`.
The collision-only `model.xml` uses body `object_00000`, group 3, SI units.
A `tube_N` cylinder stores outer radius and half-height in `size` and
inner radius in `user[0]`. Draw annular ends and both walls. Stock MuJoCo
ignores this subtraction and therefore cannot simulate the exported bores.
3001 has five boxes (outer shell minus inverted box5), eight studs and
three open tubes. Stud and bore radii both equal 2.4 mm. `coverage.json`
counts emitted shapes, not volume accuracy. Other parts are experimental:
unmatched faces use 40 micrometre convex prisms; multiple inverted boxes
and oblique cuts are unsupported.

`Tube::tilted` queries a convex support map against circular segments
extruded along the tube axis. Each segment clips the exact outer cylinder
by a plane tangent to the bore. A finite search (12 directions plus local
refinement) approximates the union; this is a single witness, not a
certified global depth or a full resting manifold. `Tube::parallel`
computes the analytic parallel-stud gap, including diagonal rim separation.

### Primitive benchmark (experimental, not qualified for grasping)

Run `legophys --primitives` from `outputs/solid_brick_v1/after-100`, optionally
adding `--pick PATH_TO_SO101_XML` and `--original`. This mode embeds the
16-shape export, subtracts bore mass and inertia and refines Parry's outer
cylinder contacts before solving. Near-flat box faces get up to eight
ring points. Parallel sides get two axial endpoints, repeated at four
azimuths for a centered stud. This is specific to the 3001 layout (indices
5 through 7), not a general MJCF tube importer. The initial outer-cylinder
manifold is still required, so this does not certify all possible contacts.

Seven release library tests passed. `ring_and_seated_hold` checks a dynamic
3001 supported only by its three tube ends on a narrow fixed plate, then
on the same plate with three nominal zero-clearance studs. Maximum translation
plus 20 mm times rotation over all 5000 steps: 0.0000651 and 0.00000209 mm;
peak depth 0.00000572 and 0.000000954 mm respectively.

Four concurrent single-thread runs: 5.4 s drop/settle and 10 s hold took
2.77 + 5.59 s for primitives versus 5.18 + 7.97 s for 61 solids.
Maximum sampled hold drift/depth (mm) 0.011745/0.010634 vs 9.27e-9/0.005.
Original approach blocked (0.952 mm lift, arm/pile 0.02995/0.02520 mm,
11.33 s wall). Previously screened approach failed on the new pile:
0.651 mm lift, no terminal grip, arm/pile 0.06081/0.03495 mm,
11.34 s wall. Worst contact moving jaw against brick 94 at 0.892 s.
The assertion is retained; relative displacement without grasp is not slip.

Target 85 settled with local up.z = -0.75557 instead of +0.99999999.
The upright-only approach cannot accommodate that inversion; its minimum
clearance penalty rose from 0.486 to 190.35. Two paired diagnostic modes
retain the original lift/slip assertions (both currently fail):

* `--custom --swap --pick PATH_TO_SO101_XML` drops the 61 solids, preserves
  body origins and motion, swaps geometry/inertia, clears manifolds and
  advances 500 ticks before grasping. Target 85 moves 0.000738 mm but the
  whole pile does **not** stay settled: eight pieces exceed 0.1 mm, maximum
  2.108 mm, peak initial-window overlap 0.07097 mm. Lift 64.575 mm,
  slip 0.38834 mm, arm/pile overlap 0.02130/0.02189 mm in 2.85 s wall.
* `--primitives --accessible --pick PATH_TO_SO101_XML` minimizes the
  approach cost across upright candidates and both jaw orientations.
  It selects 67 (cost 0.0075). Before the wrist fix the controller always
  commanded the negative yaw branch regardless of selection and lost
  contact. Holding the selected wrist goal instead lifts 64.782 mm with
  arm/pile overlap 0.02724/0.02724 mm in 9.08 s wall. Slip 0.276 mm
  still exceeds 0.1 mm.

`--audit` emits `warm` and `row` records before and after solving. Capture
stdout and run `python rust/legophys/audit_contacts.py LOG BODY START STOP`
(half-open tick interval). Only first and last 100 hold ticks are logged
without an arm. Loaded means impulse norm above 1e-6 in solver units.
Nearby requires both local witnesses within 0.05 mm of a previous row.
Unknown feature IDs can match one another; ID equality alone proves little.

* Swap 85 [950,1300): 1262/1279 loaded points had nonzero warm impulses;
  1256 had nearby witnesses. None were within 0.05 mm of the roof seam.
  The fixed jaw contacted the roof box side and wall, the other jaw the
  opposite wall. Blanket cache loss does not explain the 0.388 mm slip.
* Before the wrist fix, accessible 67 [850,1250): all 659 fixed-jaw samples were on stud 10's
  top (518 warm), all 250 moving-jaw samples on end wall 4 (245 warm).
  These surfaces do not form an opposing pinch.
* Worst drifter 81: tube 5 against 28 had 195/200 warm, 196 nearby despite
  unknown IDs. Studs 8 and 9 on 48 against 81 had 786/792 warm. These
  samples do not exclude intermittent losses elsewhere in the pile.

`--audit` also prints `sliding` records: tick, link, final local solver
impulse-update residual, normal impulse, sliding utilization, tangential
speed (mm/s), signed normal speed, rolling and twisting utilization,
relative spin (rad/s). During ticks [950,1650), sliding utilization exceeded
0.999 in 0/2598 loaded swap rows and 2/2033 accessible rows. Local residual
exceeded 1e-6 in 2572 and 1995 rows respectively. A separate experiment
warm-starting torque by nearest link point regressed the 61-solid slip
to 1.30 mm and was discarded.

`--audit --convergence-probe` raises only the local coupled sweep ceiling
from 256 to 2048. Swap slip fell to 0.01355 mm (64.38 mm lift, 0.04895
arm / 0.02459 pile peak mm, 5.71 s wall); accessible slip fell to 0.05790
mm (65.08 mm lift, 0.02340 / 0.03040 mm, 30.09 s wall). Both grasp
assertions pass but the latter misses realtime. Mean tangential speed on
loaded rows fell from 0.08774 to 0.000210 mm/s and 0.07762 to 0.01881 mm/s.
This demonstrates sensitivity to the iteration budget, not convergence:
1398/1400 and 1400/1401 rows still saw residuals above tolerance.

### Coupled squeeze direction

`--paired` adds a coordinate solve before each scalar sweep for opposed
jaw contacts on one body. The chord between witnesses carries equal and
opposite impulses with no resultant brick wrench. Its effective inverse
mass therefore comes only from the arm. The direction must fit both unit
friction cones; on release the smaller cone slack bounds the decrement.
This bypasses the slow exchange of squeeze load through a light brick.
No grasp attachment or target ID enters the update.

With `--audit --paired`, same 256 local sweeps and 1e-6 tolerance, three
concurrent single-thread runs. Time excludes settlement. Residual columns
use the final local impulse update per loaded row in ticks [950,1650).

| case | lift/slip mm | arm/pile peak mm | wall/10 simulated s | mean residual | rows above tolerance |
|---|---|---|---|---|---|
| `--custom --swap` | 64.937 / .04385 | .02130 / .02189 | 3.01 | .03043 | 60/1714 |
| `--primitives --accessible` | 65.106 / .08510 | .02818 / .02891 | 8.85 | .01464 | 723/1784 |
| `--custom` | 65.002 / .05606 | .02351 / .02418 | 8.53 | .02609 | 52/3463 |

Both primitive cases meet the slip threshold, not the exact 2048-sweep
values. The residual is not uniformly converged. `--original` remained
blocked with solid and primitive geometry respectively (arm/pile peaks
.02990/.02498 and .02995/.02520 mm, wall 10.11 and 10.96 s).

### Resting drift attribution

One-second endpoint measurements show a settling transient. Brick 81
moved 0.011657 mm in the first second (10 s max 0.011745). The worst
piece in second two moved 0.000149 mm, and in second ten 0.00000352 mm.
For 81 in second one, the norms of integrated COM velocity and geometric
correction were 0.01613 and 0.02173 mm, partially cancelling to 0.01142 mm
net COM motion. The solid control had only 3.4e-13 mm of net correction
on its first-second worst mover. The primitive pile entered hold above
the 0.005 mm correction threshold (0.01063 mm peak), unlike the solid one.

`--hold-probe` changes only the hold velocity solve from 24 to 96 sweeps.
Same settlement, peak depth unchanged, maximum drift increased to
0.01456 mm while final-second motion fell to 9.54e-8 mm. Extra velocity
sweeps alone do not remove the initial geometric relaxation. This does
not isolate which shape pair first created the excess penetration.

### Rust pile videos

From the repo root with the release extension directory and `src` on
PYTHONPATH, run the following (use fresh output paths):

```sh
.venv/bin/python rust/legophys/demo.py /tmp/primitive-demo
.venv/bin/python rust/legophys/demo.py /tmp/mixed-demo --family "$PILES/sft/50d51bd1-continuous-grasp-v2-unwalled/families/pile_0001-01e402dc2401"
.venv/bin/python rust/legophys/check_demo.py /tmp/primitive-demo
.venv/bin/python rust/legophys/check_demo.py /tmp/mixed-demo
```

`poses.npz` contains every tick, not interpolated video poses. `demo.py`
renders `pile.mp4` at 25 fps, 1x, 9 s plus PNGs and `demo.json`. The
fixed orthographic renderer uses the collision triangles and a small C
z-buffer compiled with `cc`. MuJoCo only decodes geometry and transforms.
The mixed scene uses 20 dynamic objects with 2780 mesh hulls and new
nonoverlapping initial bounds. Its 7201 hold samples per body at 2 kHz
had bit-identical float64 xyz and quaternion values (not a velocity test).
Mixed step/render wall 12.19/2.69 s; primitive step/render 4.55/11.43 s.

The original primitive trace's peak is **not** a physical 5.679 mm
intersection. At tick 1466 (2.932 s) before integration, cached body 6
stud 1 versus body 16 box 3 returned that depth. Fresh contact on the
same poses gave 0.00782 mm on different features. Independent analytic
support intervals bound the offending feature depth to 0.000122 mm.
The arm-free path did not refresh deep cached manifolds. This bad row
was passed to the solver; the video has not been retroactively corrected.
Exact incident xyz metres and wxyz, in body order:

```
0.013117625767436239 0.021066278678054367 0.007764615065928471 -0.312036174058425 -0.5614611173879456 0.7640864249565477 -0.059722482681011824
-0.009131365368482226 0.00898365316702926 0.004994468215270144 0.629251850033154 -0.6315233138575852 -0.3209260978855001 0.31972934332052194
```

Version 2 checks suspicious cylinder/box depths against analytic support
intervals along the cylinder and box axes. Contradictions invalidate the
pair workspace and regenerate contacts before measuring or solving; no
depth is clipped. `check_demo.py` replays the original prefix and requires
the corrected warm pair to match an isolated cold query at the identical
pre-step poses. Both now report 0.007819 mm on features 9/4. The first
depth divergence from `979265a` is exactly tick 1466.

The corrected video reports 4.596 mm at 1.000 s on insertion of 41 against
39 (wall 1 / tube 5, zero-based). The same depth occurs cold. The fixed
spawn tape does not guarantee clearance in an independently evolving pile;
this metric is pre-integration. `check_demo.py` independently confirms
material overlap: the point (10.64745201, 0.91159083, -6.8) mm in body
41 is 0.400 mm inside its annular wall and 0.7996 mm inside body 39's
box. Thus separating these parts by translation requires at least 1.198
mm, without implying that the reported 4.596 mm is the minimum.
Video hold drift/depth 0.00436/0.00619 mm; separate 10 s sampled benchmark
drift/depth 0.00383/0.00608 mm, 5.30 s wall. Paired upright, matched, and
solid lifts 65.12/64.94/65.00 mm with 0.04842/0.04385/0.05606 mm slip.

Version 3: `demo.py /tmp/pile-v3 --live-clearance`, followed by
`check_demo.py /tmp/pile-v3`. This is a separate demo, not the fixed
comparison tape. It preserves all 100 IDs, times, XY and orientations.
Nine heights increased to clear the live pile and earlier same-batch
bricks. Before insertion, a separate check computes the union bounds
from oriented boxes and cylinder supports including the outer tube walls.
The minimum certified gap was 0.289 mm. All spawn poses are in `demo.json`.
The audit replays all 25 batches and compares each spawn state and final
poses exactly. Insertion depth was zero; subsequent pre-integration peak
1.689 mm at 1.716 s. During 5.4-9 s the maximum depth was 0.0991 mm
and maximum drift 0.409 mm (body 96), **above** the 0.1 mm target.
Maximum final-second drift was 0.00555 mm. Stepping took 4.87 s and
rendering/encoding 9.77 s. No contact or solver settings changed.

`settling.py /tmp/pile-v3` verifies every published trace pose through 9 s
and continues uninterrupted to 25.4 s. It prints one-second all-body
translation and angle maxima, fresh post-correction geometry depths
(not certified material distances), peak total kinetic energy, and body
96 speed, COM correction path and vertical loads in brick weights.
From 5.4 s successive translation maxima were 0.345, 0.0943, 0.0197,
0.00299 and 0.0000724 mm. First to last second, peak KE fell from
1.51e-6 to 1.07e-15 J and 96's correction path from 0.101 to 1.26e-12 mm.
The predeclared final 10 s maximum translation plus 21 mm times angle
was 0.000265 mm across all bodies (limit 0.1 mm), 0.000000498 mm for 96.
This supports late settling, not exact immobility or a pass at 5.4 s.
The audit exits nonzero with the worst body and timestamp if the final
10 s motion bound reaches 0.1 mm.
