# #266 — typed catalog append alongside MJCF arm, before code/steps

Engine NOT fully qualified; original grasp-slip RED preserved. Parent approved
native+wrapper zero-free-body support and atomic typed append; no workaround,
collector pin/adoption/main push, pile/grasp probes or old snapshot restores.
New worktree /workspace/lego-physics-arm-catalog-append-v1,
base25c8884a4ec9d1996050c16079b324e06d259370 (shipped stage2 wheel0.6.2).
Stage2 supplied inertials and clipped round geometry must remain unchanged.

## Existing producing-layer blockers

catalog::append rejects robot.is_some although scene::load ALREADY creates a
per-body Part for each MJCF free body with compiled inertials. Keep alignment
checks, remove the robot prohibition; parse/admit everything BEFORE mutating
World vectors. Native scene::load currently rejects objects.empty and the thin
Python decoder requires njnt>=7 instead of the six canonical hinges. Remove
both empty-pile restrictions, not a dummy object or Python geometry conversion.
Retain all existing gravity/inertial/control/mask/geometry admission checks.

Public native body IDs retain table0; poses()/velocities() list index is ID-1.
Native-only appended catalog bodies have NO compiled MJCF qpos address. Keep
qpos_offsets as the original compiled-body prefix; never fabricate offsets.
body_names and per-body geometry/mass/pose/velocity state cover all native bodies.
Notify the data worker of this explicit mapping boundary.

## EXACT robot-only preservation BEFORE/AFTER

Coordinator approved8 native ticks BEFORE +8 AFTER =16 total. Freeze the same
freshly constructed genuinely robot-only World, canonical compiled arm source,
q=model.qpos0, dq0, constant control equal initial q, original dt, unchanged
shapes/mass/COM/tensors/gravity/armature/damping/friction/limits/solver settings.
Record initial+each of8 ticks as ordinary typed f64/f32 HEX fields: joints,
joint rates, all link poses/rates, body/static state, contacts/depth and tick/time.
Require bitwise equality of all declared physics fields, not tolerance.
No catalog body appended to this trajectory. No extra warmup/off-ledger tick,
repeated physical attempt or production MuJoCo dynamics.

Old public scene loader cannot construct zero-body World. BEFORE instrumentation
will therefore contain a test-only EMPTY-admission flag at the FRONT DOOR ONLY,
defaultOFF and never compiled into production. Both before/after tests set it;
all actual Scene construction, Robot and World::step paths stay the existing
engine arithmetic. This constructs a genuine empty World, NOT a dummy geometry,
replacement integrator or deployed workaround. AFTER public native+Python APIs
will independently admit zero objects without the test flag. Same compiled
numeric descriptor/XML supplied to both new constructs; no old native World
snapshot restored or cross-loaded. Failure ->STOP/preserve, no repeat-until-pass.

Also run the existing52-fixture/5616f64 zero-F PURE bit packet and require exact
SHA5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f.

## PURE / actual-wheel zero-step coverage

Append box,cylinder,convex_hull,annular_tube including stage2clips, with the
manifest's authoritative mass/COM/fulltensor. Verify alignment/IDs/names,
unchanged existing MJCF Part properties and unchanged robot state when valid
append occurs, with NO tick/time advancement. Rejected malformed manifest/pose
must leave World vectors and state untouched. Test both robot-only (zero old
bodies) and robot+existing MJCF per-body Parts. Legacy homogeneous worlds with
nonempty untyped bodies may still be rejected precisely; do not silently
reinterpret their inertias or replace them with a fake new body.

Scoped locked isolated build/PURE and native hash before execution, no full suite
(Yolo commands.md absent/inapplicable). Checkout targettarget-arm-catalog-append-v1.
Before/after binaries separately retained and hashed. Final wheel unique0.6.3,
actual SO hash before import; runtime zero-step decoder/typed append/inertial and
API checks. The data worker7ed3afe5 performs its OWN authorized pile, arm and
grasp probes using fresh rebuilt piles/snapshots, never collector pin changes.

After #266 handoff, parent queued bounded Rust-only overlapping-compound drop/
rest check. #261 reporting/package remains paused/resumable in its own worktree.
