# Case4 hinge closure — adequate reference, narrow API parity PASS

**Rust engine NOT fully qualified; original grasp-slip RED preserved.**
No dry-friction law, solver/settings/geometry shortcuts, other physical case,
production/collection/runtime adoption, main push or MuJoCo fallback. Original
six-case baseline/checkpoint and all earlier REDs remain immutable.

## What changed

Independent owned worktree `/workspace/lego-physics-reference-hinge-v1`, branch
`physics/reference-hinge-v1`, base268fcb35cd54666cf0dc3ab38919a7afa591e835.
Plan8f645e3e18375a30a1e780c3642332073ff06a18 froze counts/tolerances and N6 guard
BEFORE core extraction. Implementation freeze
**b37a8a216cc75b7e7726207a10c1fa1909b88a4b** preceded all hinge integration.

New actual public engine API `legophys::arm::revolute::RevoluteJoint` represents
ONE genuine revolute coordinate, fixed joint anchor/world identity, arbitrary
explicit local unit axis and explicit mass/COM/full COM tensor. It validates
finite/positive mass, finite state/COM, symmetric positive physical inertia,
unit axis, nonnegative armature/damping. The narrow API has the engine's existing
-9.81 worldz gravity; no contact/limits/controller/torque clamp/dry friction.
It is not a six-coordinate embedding, copied detached test integrator or special
scalar pendulum solver. Actual current-state mass/bias, velocity kick and
coordinate drift are shared with the existing Robot path; full tensors are used.
`Arm::load` remains the six-hinge XML loader. The new separate API closes this
controlled single-hinge coverage slot, not generic one-hinge scene/XML loading,
articulated contacts or all missing collection semantics.

Changes: `src/arm/dynamics.rs` const-N actual core extraction, `arm/coupled.rs`
same kick/drift calls (no law/order/settings changes), `arm.rs` public API module,
new `arm/revolute.rs`; test-only N6 exporter and isolated comparison driver.
`REFERENCE_SUITE_V1_OUTCOME.md` adds original-bound derivation clarification.

## Required N6 before/after preservation: EXACT, before any rerun

Captured original-core PURE fixture outputs at plan8f645e3 before refactor;
compiled after extraction and compared identical52 inputs:51 recorded states
from the EXISTING original case5 plus canonical Arm.check_dynamics fixture.
No Robot/World construction, contacts, MuJoCo calls or trajectory integration.
All exported input/M/bias/inverseM/motor/kick/drift f64 values are hex bits.

- Before/after packet bytes IDENTICAL:5616 f64 fields /359424 bits, SHA256
  `5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f`.
- Existing N6 Arm.check_dynamics numeric references also pass, both binaries.
- After PURE checks actual extracted kick against original producing expression
  bit-for-bit and drift at all312 inputs with shifts0,-0,+/-.001 bit-for-bit.
- Original-core actual binary SHA256
  `26b6caa0f0fa9d6c2f3cd75b7546d5ddd60e9b0d09ec81f64c86dae627aaa15f`,
  preserved as native-before with exact source-before archive.
- Shared-core final native SHA256
  `05e661bf18fec2455e83c1af4f3e2c3333dde229c655cd95284e1b68d98c990a`.
- Packet jobs command-f6da9b49-23bd-4469-a15a-f11d168dda3e (before) and
  command-d6c3e457-ec55-465b-8a5d-21cf0d958f1a (after), both exit0.

This is bit-for-bit fixture proof, not merely algebraic equivalence or a
universal floating-domain theorem. No other physical cases were rerun. Parent
received exact proof BEFORE the case4 execution.

## ONE actual case4-only paired rerun

Job **command-64316d53-b70b-49ac-b041-6cb5acda1ff0**, exit0. Exactly200 Rust
steps and200 MJ steps,201 observations each; dt.002s,time.4s; ZERO other-case,
warmup, retry or post-terminal steps. Initial+every integrated state recorded.
No unexpected runtime/instrumentation error or warnings. Output under
`/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/hinge-001-run/`.

Original numeric spec SHA256
`430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7`;
original reference driver and generated case4 XML byte-identical. Same existing
MJ3.17.0/Linux Python/library package pins, integration settings, geometry,
units,mass,COM,FULLtensor,axis,initial conditions,gravity,inputs and observation
schedule. No limits/contacts/armature/damping/dryfriction/input torque for case4.
MJ analytic adequacy checks/bounds unchanged. The reference raw trajectory ALSO
matches the original case4 file byte-for-byte; that is reference reproducibility,
not cross-engine bitwise parity grading.

|measure|observed max error|frozen bound|
|---|---:|---:|
|MJ angle vs independent scalar ODE|.0022963548611068907rad|.005rad|
|MJ rate vs independent scalar ODE|.00007136063837531736rad/s|.02rad/s|
|MJ relative energy excursion|.00768346212946275|.02|
|Rust/MJ angle parity|5.551115123125783e-17rad|.00005rad|
|Rust/MJ rate parity|4.440892098500626e-16rad/s|.0005rad/s|

**Reference ADEQUATE; Rust parity PASS for this single controlled no-contact
hinge.** Reference scalar ODE DOP853 used272 equation evaluations, same as the
original reference. No force/hardware or long-horizon stability certification.
New parity bounds were frozen in plan8f645e3 before implementation/integration:
50urad corresponds to6.25um at.125m lever; rate.5mrad/s. Existing MJ analytical
allowances are unchanged; no fitted or relaxed bound and no behavioral failure
hidden. No adequate-reference parity defect appeared in this slot.

## Original cases1–3 tolerance clarification requested by parent

The new derivation section in original OUTCOME documents pre-run provenance:
frozen spec/prose commitd20daad PRECEDES the only original baseline invocation.
Velocity-first Euler at constant acceleration gives
x[n]=x0+n*h*v0+a*h²*n*(n+1)/2 vs continuous n², hence exact truncation a*T*h/2.
For h.002,T.2: gravity9.81 -> .001962m; force.25/mass.125 -> .0004m;
principal angular acceleration.001/Izz=19.6608 -> .00393216rad.
Each original bound added1e-10 floating allowance, yielding
.0019620001m,.0004000001m,.0039321601rad BEFORE any run. Closeness to observed
errors is expected deterministic discretization behavior, NOT postfit. Original
spec/prose and their hashes remain unchanged; only OUTCOME explanation is added.
All51 original checkpoint payloads were independently rehashed unchanged.

## Verification and limitations

Scoped locked isolated build and non-test library check PASS; target exclusively
`rust/legophys/target-reference-hinge-v1`. Actual executable SHA verified before
PURE and physical invocation and postrun. Existing48test/4non-test dead-code
warnings only. Yolo commands.md absent/inapplicable; no full suite/environment
install/global config change. Static PURE hinge mass/gravity/fulltensor and10
malformed/nonfinite rejections PASS; zero engine integration in PURE. Zero-step
MJ prepare confirms exact original XML/properties and versions; zero forward calls.

Standard-library-only read-only audit PASS (0engine imports/steps): exact N6
packets, counts/finite states, parity recomputation, unchanged reference raw and
adequacy, binary/spec pins and ALL51 old checkpoint payloads.
Audit job command-1a05b696-f62c-40f4-94d0-fc6943dba25f,exit0;
auditSHA`b335a4222a87649e72310d1fc9cd11a047e786d276198e3f77bb62fb7055652d`.
Rust rawSHA`bdfe49fdbe33a378bfc7407f45aad8dcdd3cc41f5fcb9bf3137000b56ac963a5`;
MJ rawSHA`ec617a71d48754dfbbc9b2adfe1f0ca0c2a646c087c23b6a20ed779d07ca36b8`;
COMPLETE SHA`efa1ea07c455ce277ca0c84b71fedd9ba7f2fef3da1cf526fadd289b2a853bb5`.

New checkpoint packages source/bundle and BEFORE+AFTER binaries, both PURE
packets, full original unchanged spec/reference XML+versionpins, rawcase4,
plan/pins/exactcommands/build/PURE/runlogs and audit. These binaries are NOT
used to load any previous native World snapshots; ordinary typed/hex protocols
are not snapshots. No serialization or runtime adoption claim follows.

STOP after handoff for coordinator independent selection. Original grasp-slip
RED, original unsuitable sliding reference and unsupported canonical .052Nm dry
friction remain. No additional dynamics, solver candidate, collection or training.
