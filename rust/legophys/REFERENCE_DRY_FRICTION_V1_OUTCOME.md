# Dry friction: one adequate slip PASS, two unsuitable soft references

**Engine NOT fully qualified. Original grasp-slip RED preserved.**
No contact/grasp changes, retuning, collector/runtime adoption, main push or
production MuJoCo fallback. Joint/contact friction coupling remains OUT OF SCOPE.

## Committed law and actual code

New owned worktree /workspace/lego-physics-reference-dry-friction-v1, base
921695f6180480f61e8cebc6f2071333dec8507a. Law BEFORE code:
c60d63ec606d09a606c8da912e749235dc550ad0; implementationb8bd7d27f1b2a0babeeb794015fb4063fe3c057c;
full harness/command freeze BEFORE dynamicsb51bd23f91d38687e6d7299ea503e15d258539be.
Canonical XML, original full-properties spec and all earlier checkpoints unchanged.

Canonical sts3215 frictionloss.052 is a load-independent ANGULAR FORCE bound
in Nm, not contactmu, viscosity or sign(0)=0. Installed MJ3.17.0 headers and
primary public computation documentation were inspected; exact definition,
source/content pins, soft-regularization distinction and derivation are in LAW.
The canonical loader now reads.052 and N1 API accepts an explicit bound. Actual
shared Robot/N1 kick implements the COUPLED full-inverse-mass maximum-dissipation
box-impulse QP: minimize .5*p'W*p+vfree'p, |p_i|<=h*.052; then v+=W*p.
Static holding, threshold and slipping signs are set-valued, not per-joint torque
clipping. Friction is passive OUTSIDE the existing2.94Nm motor clamp; motor,
bias, friction impulse and full inverseM are separately recorded at producing site.
No external-mode bias feedforward or damping/control/limit/geometry changes.

Finite deterministic active-face calculation: at most729 faces for6DOF, strict
impulse box, partial-pivot LU free blocks, predeclared512epsilon scaled KKT test,
no tolerance increases/fallback. F0 bypasses ALL new dynamics arithmetic and
calls the original kick. Test-only observer defaults OFF. Legacy authored F0
fixtures explicitly select zero friction; new canonical-friction case restores
and verifies actual loaded.052, rather than silently stripping the reference.

## Exact preservation and PURE

All52 original robot fixtures/5616f64 fields/359424bits with F0 remain BYTE
IDENTICAL to original before-core packet, including the actual new producing
kick. PacketSHA5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f.
This is fixture-specific exact preservation, not a universal equivalence theorem.
No Robot/World construction or trajectory integration in that arithmetic export.

PURE3 PASS: +/- below/at/above threshold, zero-rate holding demand, moving-rate
sign/deceleration/no reversal, off-diagonal2DOF coupling (falsifies independent
clipping), mixed0F, zero-F exactness and malformed force/dt rejection without
state mutation. Existing N1 static PURE and legacy-schema PURE/3caught negatives
PASS. Independent Python constraint-oracle/hold/threshold PURE PASS. Three MJ
models compile with checked mass/COM/fulltensor/armature/damping/limits/F and
UNCHANGED solref(.02,1),solimp(.9,.95,.001,.5,2). Zero forward/integration in setup.
Scoped locked build/non-test check PASS. commands.md absent/inapplicable; no full
suite, install, renderer/GPU/global configuration change. One test-only observer
visibility compile error fixed BEFORE dynamics; no physical execution retry.

## ONE actual paired invocation

Jobcommand-5da1c27d-70d8-4137-8d54-f55205d189b6, exit0, native exact ignored test
PASS1/58filtered. EXACT450 Rust/450 MJ steps: hold200+slip200+arm50; dt.002,
initial+every integrated observation,0other cases/warmup/retry/post-terminal.
No unexpected runtime/instrumentation error or warnings. All metrics, softness
adequacy gates and prior unchanged parity bounds were committed before execution.
Native reported.22s; total.7264s including output/oracles, not a speed grade.

|slot|reference adequacy|Rust parity|
|---|---|---|
|HOLD q0=.3,gravity torque.0452977Nm<.052|UNSUITABLE|NOT ASSESSABLE|
|SLIP/DECEL q0=.6,initialgravity.0865491Nm>.052|ADEQUATE|PASS|
|Original controlled six-joint motion, allF.052|UNSUITABLE|NOT ASSESSABLE|

HOLD: soft MJ creeps .007101259577rad vs frozen1.25e-5rad adequacy, rate
.018275710702rad/s vs1.25e-4. Force bound/passivity pass but it is NOT a valid
rigid-hold reference. Native measured q/rate drift0 with balancing torque
.045297706677Nm; this raw analytical observation is NOT upgraded to a parityPASS
with unsuitable MJ. No Rust failure is inferred from this expected soft/hard gap.

SLIP: independent hybrid pendulum ODE qerror.001857427576rad<=.005,
rateerror5.162198899e-5rad/s<=.02, relative energy+friction-work error
.001274853280<=.02; saturated sliding-force error0<=8.145968119e-7Nm, no positive
friction work/force-bound excess. Deceleration1.512106437rad/s>=.05. Native peak
speed1.854207749rad/s, terminalq.103657059rad,rate-.342101313rad/s: still moving,
DECELERATED, not falsely reported stopped. ODE269evaluations, no engine steps.
Rust/MJ qerror7.771561172e-16rad<=UNCHANGED5e-5;
rate3.330669074e-15rad/s<=UNCHANGED5e-4 -> controlled slip/deceleration PASS.

ARM: independent physical M error1.3878e-17kgm²<=1e-10, initialgravitybias
2.7756e-16Nm<=1e-9, energy/work5.619205912e-5J<=.0005, forcebounds/passivity pass.
But soft-reference next-rate deviation from independently evaluated ideal coupled
one-step dry law .000889202057rad/s > frozen2.5e-6 -> UNSUITABLE.
Raw parity differences q.000101148145rad,rate.001100255455rad/s,motor.003664900807Nm
are reported, NOT classified Rust failures (nor passes). No contact/limits;
minimumjointmargin.214533rad and proxyclearance34.180657816mm.

No ADEQUATE-reference parity failure exists in this slice. No solver correction
is invented or reference softened/hardened to fit outcomes. Hard no-contact
joint friction is implemented and component-law checks pass; exact MuJoCo soft
trajectories, contact/friction interaction and full canonical runtime are NOT
qualified. Do not clear original slip or adopt this branch into collection.

## Pins and zero-engine raw audit

Actual executable, isolated target-reference-dry-friction-v1, SHA256
ca63d8561e191e0730c890fcb51b3ae3f875a11f25e1ef692c0376e70a919169.
LawSHA5274fddefacf9f1de202b6c9578781d6004193ac7120773070d8daa924114d2f;
sidecarSHAece2bd1929ee6bfd830ba02da6c50b9ef77a7d9a3346de377d2c858a1ea46374.
MJ3.17.0 librarySHAe2edd0204fb9229f75f332a4fcd1a32345bb9f90651dc0fddfa20ec0670db789,
existing Python3.12.3/NumPy2.2.6/SciPy1.18.1; full package pins in STARTED/setup.
Exact commands in PINS. Pre/post actual native/library hashes match. No native
World snapshot is constructed/cross-loaded; these ordinary numeric records are
not snapshots and exact N6 arithmetic does not waive same-binary snapshot rules.

Read-only standard-library audit imported0engines/ran0steps: all450 actual
impulse boxes,KKT,velocity equations,friction-work/energy,coordinate drift,motor
algebra, exactcounts and three outcome gates. Max velocityclosure8.3267e-17rad/s,
KKT4.3368e-19rad/s, energyclosure3.3881e-21J, drift0,
motoralgebra4.4888e-14Nm; no positive friction work. All51 original suite +41 hinge
checkpoint payloads rehashed unchanged. AuditSHA
dbb800757c10f89e017c66f1331c20dc9dbdf3db9febacf2f8afd96203d702a0.
COMPLETE SHA72e93f3dc428b40f16ad2a3afcea0cb5eed3ec5899f11fb23b486bbb8c5da807;
native rawSHA8e24a6cf31e955cfee02d6db797e79264ca8a72e863e71d8c7956bbe90c4349d.

New immutable checkpoint includes source/bundle/binary,pins,three raw/outcome
files,pre-run law/spec/setup,build/PURE/runlogs,N6before/zeroF packets and audit.
STOP #261 after handoff. Coordinator has separately queued #262 geometry work;
no additional #261 dynamics/fix/adoption is authorized.
