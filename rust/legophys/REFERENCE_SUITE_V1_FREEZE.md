# External reference suite v1 — pre-baseline freeze

**Rust engine NOT fully qualified; original grasp-slip RED preserved.**
MuJoCo 3.17.0 is an isolated CPU comparison backend, never runtime/collector/
trainer/fallback. No pile creation, settling, resting/stack/grasp stability,
long drift, force certification or adoption is covered. This is one authored
controlled-dynamics slice, not whole-engine or canonical-robot validation.

## Authority and immutable inputs

Scope: `physics-reference-suite-v1/SCOPE.md`, SHA256
`4e26b1f3f19c16b57fdd545196d1fae01cd545ac739f0809b8e1f303c5270b8b`.
Independent worktree `/workspace/lego-physics-reference-suite-v1`, base
`92d4c19733944b5d0629a5a4eb1c503aab3233be`. Owned edits only
`rust/legophys/**` and `docs/legophys.md`; shared source is read-only.
`REFERENCE_SUITE_V1_SPEC.json` is the authoritative numeric fixture. Full tensors
are explicit COM-frame kg m² tensors, including all off-diagonals. No tensor is
silently inferred from proxy geometry. SI in external files; native uses mm,
mm/s, radians, and masses normalized by `BRICK_KG=0.00267006731413 kg`.
Native inverse mass is BRICK_KG/m; inverse tensor is BRICK_KG*1e-6*I_SI^-1;
force impulse is F*dt*1000/BRICK_KG. These are unit conversions, not tuning.
All initial body COMs are origins, all initial orientations identity and all
initial spins zero. Robot full properties were exported without stepping from
Arm::load of the pinned canonical XML (including its existing rounded camera
merge); MJ uses these **explicit frozen exported properties**, not an assumed
cross-version mesh compilation. Compiled tensors/COM/mass are checked before run.
Metadata roundoff guard is absolute 1e-14 per numeric field; MJ property bounds
are 1e-12 kg/m/kg m². Float JSON is an ordinary comparison protocol, NOT a native
World snapshot. No World snapshot is constructed/loaded/restored.

## Actual paths and fixtures

- Cases 1/2/3/6 call `pile::advance_scene` and actual Body::apply; production
  integration, geometry/contact queries, original hard-contact solver, budgets,
  cached impulses and pose integration are unchanged. Homogeneous body path.
  The box is uniform mass 0.125 kg and half lengths (1/64,1/32,1/16) m.
  I=(m/3)diag(b²+c²,a²+c²,a²+b²). The sphere is radius 1/64 m,
  mass .125 kg, I=(2/5)mr² identity. Neither is a catalog pile.
- Both engines have the same finite slab half extents (1,1,.01)m, center
  (0,0,-.01)m for cases 1/2/3/6; its top z=0 is the plane-contact region.
  No edge is approached. Cases1–3 stay >.7m above the top. Static mass/inertia
  infinite. No-contact cases assert no native contact cache and no MJ contacts.
- Force is constant world +x, applied at COM. Principal rotation has constant
  world +z torque .001 Nm, applied in native by the exact balanced world-space
  force couple at +/-1/64 m world x (each y force +/-tau/(2*lever)); no net force.
  MJ applies the identical torque as a world body wrench. Principal axis and zero
  initial off-axis rates avoid requiring untested general gyro equivalence.
- Case4 is a genuine y-axis hinge, uniform box pendulum, zero input, damping,
  armature and friction, initial angle .3 rad, rate0, no contacts or limits.
  MJ is compared to the independently integrated scalar equation
  J*qdd=-m*g*l*sin(q), J=Iyy+m*l²; DOP853 rtol1e-12/atol1e-13.
  **Rust GAP/not assessable**: actual Arm loader requires exactly six hinges.
  No fake embedding, replacement dynamics or claim of single-hinge coverage.
- Case5 title: **controlled six-joint dynamics; dry friction excluded**.
  Canonical six-link kinematics, explicit merged mass/COM/full tensor, limits,
  .028 kg m² armature each, gravity -9.81z and 2.94 Nm torque clamps retained.
  Each link has the same simple radius .001m collision sphere in both fixtures;
  identical fixed slab centered z=-10m, no external dynamic bodies. No mass is
  inferred from spheres. Native actual Robot::driven, prepare, sweep and integrate
  are reached via advance_scene with only the distant static slab. No contacts,
  limits or geometric proxy overlap are permitted; recorded q permits independent
  all-pairs geometric clearance verification, including parent pairs excluded by
  engine collision policies. No IK, controller feedforward or pile target setup.
  Initial q=(.2,-.3,.4,-.5,.6,.04), dq=0. World/base identity.
  Constant open-loop requested u=(.05,-.1,.08,-.03,.02,.01)Nm. Native test adapter
  sends goal=q+u/998.22. Actual prepare computes control=clamp(goal,limits),
  motor=clamp(998.22*(control-q)-3.331*dq,+/-2.94), external mode adds NO bias
  feedforward; dq+=M^-1*(motor-bias)*dt. Goals must remain interior and no torque
  may saturate. A test-only default-off expected-torque slot checks all six ACTUAL
  motor values at the producing site to 1e-12 Nm and must be consumed each step.
  MJ receives qfrc_applied=u, dof_damping=3.331; full qfrc_applied+qfrc_passive
  must equal u-3.331*dq to 1e-12 Nm. Thus no different controller comparison.
  **Canonical .052 Nm dry friction is UNSUPPORTED/COVERAGE GAP.** Both authored
  fixtures explicitly start with frictionloss=0. This is not a changed canonical
  production model or passed canonical dry-friction feature. Native Arm combines
  canonical .60 joint damping+2.731 motor velocity gain as3.331; total authored
  damping matches, separate hardware laws are not certified.
- Case6 kinetic sliding only, t<=.04s, sphere initial v=(2,0,0)m/s, initial bottom
  touching the slab. Native table mu1 and homogeneous body mu.5 combine by MAX,
  effective mu1; MJ both geom sliding mu1. This material-combination distinction
  is explicit, not a hidden .5-vs1 mismatch. MJ condim3, elliptic friction cone,
  no torsional/rolling friction; native original hard impulse contact vs MJ
  compliant regularized contact (`solref=.004 1`, `solimp=.9 .95 .001 .5 2`).
  Those MJ values are fixed before first dynamics, not fitted. No restitution.
  Analytical kinetic solution: vx=2-mu*g*t; wy=m*mu*g*r*t/Iyy; x=2t-.5mu*g*t²,
  z=r. At .04s vx=1.6076, wy=62.784 rad/s, surface slip vx-r*wy=.6266m/s.
  MJ must independently pass analytic bounds and retain COM speed>1.5 and surface
  slip>.5m/s throughout. No rest/static/settling assertion. Unsuitable MJ is NOT
  Rust PASS, even if the two engines agree.

## Fixed counts and integration

Native production dt .002s retained. MJ comparison integrator Euler, eulerdamp
DISABLED to use the same explicit pre-step damping evaluation and semiimplicit
velocity-then-position update, not MJ's different default implicit damping.
This only configures the isolated authored reference, not production Rust.
MJ Newton/elliptic, iterations100,tolerance1e-12 fixed for all six cases; no
parameter/budget/timestep sweep or runtime retuning. Native solver unchanged.

|case|dt|steps Rust|steps MJ|terminal time|
|---|---:|---:|---:|---:|
|1 free fall|.002|100|100|.2s|
|2 force|.002|100|100|.2s|
|3 torque|.002|100|100|.2s|
|4 hinge GAP|.002|0|200|.4s|
|5 controlled six-joint|.002|50|50|.1s|
|6 kinetic slide|.002|20|20|.04s|
|TOTAL||370|570||

Initial and **every integrated step**, including terminal, are observation times.
No off-ledger warmup, settling prefix, diagnostic trajectories or post-terminal
steps. MJ mj_forward refreshes derived contacts only (zero integration).
Analytical scalar ODE work is not either dynamics engine and is reported separately.

## Adequacy, parity and physical rationale (all bounds predeclared)

Bounds are absolute maximum over ALL declared observations, per-component unless
rotation distance is named. No bitwise trajectory or speed parity grading.
Each case reports MJ adequacy separately from Rust parity. All six count.

- Cases1–2: MJ velocity error<=1e-8m/s; acceleration error<=1e-6m/s². Position
  allowance exactly .5*|a|max*T*dt +1e-10m, the known constant-acceleration
  semiimplicit truncation bound (.0019620001m and .0004000001m). Not pretending
  first-order position integration is exact continuous motion. Rust/MJ parity:
  <=20um position, <=.1mm/s velocity: well below LEGO/task displacement scales,
  but above floating-point units. No wall-clock performance threshold.
- Case3: MJ angular velocity<=1e-8rad/s, acceleration<=1e-6rad/s², orientation
  angle allowance .5*alpha*T*dt+1e-10=.0039321601rad, same explicit integration
  rationale. Parity rotation geodesic<=.0002rad (~.013mm at the box outer edge),
  angular velocity<=.001rad/s. No general free-rotation qualification.
- Case4: MJ versus high-accuracy scalar ODE: max q<=.005rad,dq<=.02rad/s,
  relative energy excursion<=.02. These are approximately one-step angular motion
  and first-order O(dt*sqrt(mgl/J)) energy allowances over .4s (~7.7rad/s natural
  frequency), not a long-horizon energy/stability claim. Rust has no parity pass.
- Case5: Independent geometric Jacobian physical mass assembly (including full
  rotated tensors+armature) and gravity at initial zero velocity: MJ mass error
  <=1e-10kgm², gravity bias<=1e-9Nm, initial acceleration<=1e-7rad/s². Independent
  energy from the same declared geometric properties vs trapezoidal integral of
  u·dq-3.331|dq|²: max energy/work discrepancy<=.0005J. This allows <=.25W
  one-step work defect, of order explicit stepping error for sub-Nm inputs over
  .1s, not an arbitrary engine-to-engine trajectory allowance. Must have no
  contacts, no warnings, >1um angular limit margin and >10um geometric proxy
  separation. Parity q<=20urad (<=~6um tip displacement at .3m scale),
  dq<=.0005rad/s, applied total motor<=.002Nm (>=3.331*dq allowance). Algebra
  checks independently use 1e-12Nm; torque trajectory parity tolerance is not
  an allowance for wrong requested inputs or a force certificate.
- Case6: analytical MJ vx error<=.02m/s, wy<=3.2rad/s (equivalent r*error=.05m/s),
  x<=.5mm, normal momentum<=.0025kgm/s (vz<=.02m/s), height<=.1mm. Horizontal
  impulse error .0025kgm/s is ~5% of expected .04905kgm/s friction impulse.
  Bounds permit O(g*dt) one-step and short regularization transients, not a fitted
  coefficient or long settling. Rust/MJ parity p<=.5mm,v<=.02m/s,w<=3.2rad/s.
  Any MJ bound failure ->reference UNSUITABLE and Rust NOT ASSESSABLE.

## Execution, error policy and deliverable

Checkout-specific target is `rust/legophys/target-reference-suite-v1`; never share
another worktree target. Scoped `cargo test --locked --release --lib --no-run`,
then exact PURE/schema tests by hashed executable only. `commands.md` is absent
and Yolo-specific/inapplicable; no full suite/precommit/environment installation.
Python uses the pre-existing Linux `/workspace/lego-physics-reliability/.venv/bin/python`,
no install/environment change; no renderer/GPU. `prepare` compiles six MJ models
and checks properties with zero forward dynamics/integration. This is setup only.
Record actual executable SHA after final build and verify BEFORE execution.

Before one baseline, commit this spec/harness, freeze setup XML/versions/binary
pins/commands. `run` writes exclusive STARTED before invoking native baseline once;
its native command runs cases1/2/3/(4gap)/5/6 once, flushing raw observations; MJ
then runs each declared case once. All behavioral fail/unsuitable/gap outcomes
remain counted. Any unexpected execution/instrumentation exception ->STOPPED,
preserve partial rows, no automatic retry and no second baseline. No repeat until
pass, sweeps, solver candidates, main push or adoption. Native binary may only
be used for these numeric/typed fixtures, not to load old World snapshots.

Deliver full six outcomes, raw step ledger, commits/bundle/native and package
pins/commands, first useful ADEQUATE-reference parity failure+producing-layer
proposal if one exists; otherwise explicitly do not invent one. Then STOP for
coordinator independent selection. All prior REDs/checkpoints stay immutable.
