# External reference v1 — four controlled passes, two coverage limitations

**Rust engine NOT fully qualified. Original grasp-slip RED preserved.**
No solver/production settings/geometry changes, force certification, runtime
adoption, collector/trainer use, production MuJoCo fallback, main push or old
checkpoint changes. MuJoCo is ONLY the isolated comparison backend. No pile,
settling, resting/stack or grasp-hold stability authority.

## What ran and what did not

Freeze+implementation commit **d20daad3d531eb94435ad1f2adf036817b7a3cb2** was
committed before dynamics. Numeric spec SHA256
`430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7`.
Independent worktree `/workspace/lego-physics-reference-suite-v1`, branch
`physics/external-reference-suite-v1`, base92d4c19733944b5d0629a5a4eb1c503aab3233be.
Exact commands/version/library/native pins are in REFERENCE_SUITE_V1_PINS.md.

ONE actual paired baseline job `command-0c1331f6-45ae-47c6-b1f0-406d61d7d3ab`,
exit0. Raw output:
`/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/baseline-001/`.
Native exact ignored test PASS1/51filtered, reported0.09s (includes output; not a
speed grade); whole driver elapsed0.222514s. No unexpected runtime/instrumentation
errors, warnings, retries, repeated dynamics, diagnostic matrix or retuning.
Actual Rust370 steps (100+100+100+0+50+20); MJ570 (100+100+100+200+50+20).
Every initial and integrated state recorded. No warmup, off-ledger prefix,
post-terminal steps or World construction/snapshot/restore. Independent scalar
hinge ODE used272 equation evaluations, not engine integration. Zero-step setup,
PURE and post-run standard-library-only read-only audits are separate.

Native executable SHA256:
`fa33155c5c1e20eb56d2d424fb7f1fd3120f7c43a4adadbf055e6c3971c75ace`,
`rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c`.
Actual SHA checked before execution and again after. MuJoCo3.17.0, installed
Linux venv, lib SHA`e2edd0204fb9229f75f332a4fcd1a32345bb9f90651dc0fddfa20ec0670db789`.
Python3.12.3, NumPy2.2.6, SciPy1.18.1. No env install/change or renderer/GPU.

## All six declared outcomes (no aggregate GREEN)

|case|reference adequacy|Rust parity|step counts Rust/MJ|
|---|---|---|---:|
|1 No-contact free fall|ADEQUATE|PASS|100/100|
|2 Prescribed-force free translation|ADEQUATE|PASS|100/100|
|3 Principal-axis prescribed torque|ADEQUATE|PASS|100/100|
|4 Genuine single hinge in gravity|ADEQUATE|GAP / NOT ASSESSABLE|0/200|
|5 Controlled six-joint dynamics; dry friction excluded|ADEQUATE|PASS for authored fixture ONLY|50/50|
|6 Finite kinetic sliding sphere on planar slab|UNSUITABLE|NOT ASSESSABLE (NOT PASS)|20/20|

**Five adequate references, four Rust passes, one Rust adapter gap and one
unsuitable reference.** No adequate-reference parity failure exists in this
slice. Agreement is not real-world validation and does not clear original slip.

### Pre-run derivation of the close position/angle bounds (clarification #259)

These bounds were NOT fitted to the observed trajectories. They were committed
in both numeric spec and freeze prose at d20daad3d531eb94435ad1f2adf036817b7a3cb2
BEFORE the sole baseline command. Their closeness to the measured error is the
predicted behavior of velocity-first semiimplicit Euler at constant acceleration.
With v[k+1]=v[k]+a*h and x[k+1]=x[k]+h*v[k+1], after n steps T=n*h:

- x[n]=x0+T*v0+(a*h²/2)*n*(n+1).
- Exact continuous x(T)=x0+T*v0+(a*h²/2)*n².
- Hence the deterministic truncation error is a*T*h/2 (per component); its
  maximum over initial+all positive step times occurs at terminal T.

Case1: .5*9.81*.2*.002=.001962m; the pre-run bound adds1e-10m for roundoff,
result .0019620001m. Case2: a=.25/.125=2m/s², so
.5*2*.2*.002=.0004m, bound .0004000001m. Case3 has fixed principal axis,
Izz=(.125/3)*((1/64)²+(1/32)²)=.00005086263020833333kgm²,
alpha=.001/Izz=19.6608rad/s². The same derivation for omega/angle gives
.5*19.6608*.2*.002=.00393216rad, bound .0039321601rad after1e-10rad roundoff
allowance. Orientation stays below pi, so its principal z rotation angle has
no wrapping ambiguity. Off-axis dynamics are deliberately outside this case.

Thus near-equality to these bounds confirms the anticipated first-order
integration error, not independent evidence that a tolerance was postfit.
The velocity/acceleration checks and separate physically scaled Rust/MJ parity
bounds were also frozen before execution. Original spec, frozen prose, raw
baseline, checkpoint and all numerical bounds remain UNCHANGED by this clarification.

### 1 — Free fall

MJ analytical max position error .0019619999999996862m vs frozen semiimplicit
bound .0019620001m; velocity1.9984e-15m/s<=1e-8, acceleration1.5987e-14m/s²<=1e-6.
Rust/MJ max position4.4409e-16m<=20um, velocity3.1086e-15m/s<=.1mm/s.
No contact. Position truncation allowance was frozen analytically, not postfit.

### 2 — Prescribed force

MJ analytical max position .0004000000000000184m<=.0004000001m;
velocity2.7756e-16m/s<=1e-8, acceleration1.2212e-14m/s²<=1e-6. Applied .25N to
.125kg, matching2m/s². Rust/MJ position2.0817e-17m<=20um,
velocity2.7756e-16m/s<=.1mm/s. No contact.

### 3 — Principal-axis torque

Explicit full box inertia and SI torque conversion matched. MJ continuous
angle error .0039321600000005175rad<=.0039321601rad semiimplicit allowance;
angular velocity5.3291e-15rad/s<=1e-8; acceleration3.1974e-14rad/s²<=1e-6.
Rust/MJ geodesic orientation2.7756e-16rad<=.0002,
angular velocity4.4409e-16rad/s<=.001. No contact. This is principal-axis only,
not qualification of arbitrary gyroscopic dynamics.

### 4 — Single hinge: adequate reference, actual Rust adapter GAP

MJ versus independent DOP853 scalar pendulum equation: q error .002296354861rad
<=.005; dq .0000713606384rad/s<=.02; relative energy excursion .00768346213
<=.02. No contacts or limit impacts. Actual native Arm::load asserts EXACTLY six
hinges and fixed-size runtime types require six coordinates; no faithful
single-hinge adapter was available. No fake embedding, detached native integrator,
replacement test or pass. Actual Rust integration count0 remains explicitly counted.

### 5 — Controlled six-joint dynamics; dry friction excluded

This is an EXPLICITLY AUTHORED controlled fixture using actual Robot::driven /
prepare/integrate via advance_scene, canonical kinematics and frozen explicit
full merged inertias, with identical simple 1mm noncontact spheres. It is NOT
full canonical SO101 parity. **Canonical .052Nm dry friction is UNSUPPORTED /
COVERAGE GAP**; both authored fixtures explicitly declared frictionloss0 from
outset. No canonical production model was modified.

Limits,2.94Nm clamp, .028kgm² armature, gravity, total damping3.331Nm s/rad,
full mass/COM/tensor and open-loop inputs matched. Actual producing-site native
motor checked all six axes versus clamp(kp*(goal-q)-kv*dq) and expected
u-kv*dq, with NO external-mode bias feedforward. MJ applied generalized inputu
plus its actual passive damping matches this torque. Native peak applied
motor .473206753986Nm<2.94; algebra max error4.4888e-14Nm<1e-12.
No contact/limit impacts; minimum joint-limit margin .214533rad and independently
verified all-pairs geometric proxy clearance .034180657816m in both engines.

Independent SI geometric Jacobian/tensor/armature mass assembly vs MJ at initial
q,dq0: mass error1.3878e-17kgm²<=1e-10; gravity bias2.7756e-16Nm<=1e-9;
acceleration1.7764e-15rad/s²<=1e-7. Independent physical energy vs integrated
u·dq-3.331|dq|² work error .00005684022335J<=.0005J. Compiled tensor max error
1.3553e-19kgm²; mass/COM error0. All reference checks adequate in this interval.
Rust/MJ max q9.9920e-16rad<=20urad, dq8.9841e-15rad/s<=.0005,
applied motor4.4888e-14Nm<=.002. These are behavioral tolerance checks, not
bitwise grading, hardware-force certification or closed-loop controller parity.

### 6 — Reference UNSUITABLE; no Rust parity conclusion

The frozen MJ compliant elliptic-cone contact failed the declared independent
kinetic-sliding analytical checks. Native uses original hard impulse contact;
material combination difference is named (native max(table1,body.5)=1, MJ1).
Both use identical sphere/slab geometry/full inertia and effective slidingmu1.
No torsional/rolling friction, no hidden static/rest/settling assertion.

|MJ analytical metric|max error|fixed bound|
|---|---:|---:|
|vx|.416787397880m/s|.02m/s|
|wy|66.5943637436rad/s|3.2rad/s|
|x|.00948104111946m|.0005m|
|normal momentum|.0520984247351kgm/s|.0025kgm/s|
|height|.00908864111946m|.0001m|

Raw causal observation, not an internally instrumented contact-force proof:
MJ step1 vx2, vz-.01962; step2 vx1.54397260212, vz+.41678739788,
wy72.8727637436rad/s and ncon0. Only initial+step1 observations have contact;
it stays airborne through terminal step20, z .0247136411195m (radius .015625m).
No MJ warnings. Minimum surface slip .405335668626m/s also violates required>.5;
minimum COM vx1.54397260212>1.5. This is not a suitable finite sliding reference.
The internal cause of its transient is NOT proven by the saved states alone.
Do not treat divergence as a native solver failure or fit away the result.

For transparent raw context ONLY, read-only analytic native errors: vx2.3080e-7m/s,
wy3.5381e-5rad/s,x.000392401062m (semiimplicit),normal momentum2.8850e-8kgm/s,
height1.0616e-9m; native terminal surface slip .626599216377m/s. Despite these
small errors, frozen comparison outcome remains **NOT ASSESSABLE, never PASS**
because the allocated MJ reference is unsuitable. No new run or retune occurred.

## First useful adequate-reference failure and producing-layer proposal

**None found; no producing Rust layer can honestly be blamed from this suite.**
There is consequently no justified solver/settings correction proposal from an
ADEQUATE-reference mismatch. Do not select a solver candidate just to fulfill
that requested slot or call the original slip repaired.

Concrete limitations for coordinator to select separately (NOT implemented or
run, not pre-approved follow-up):

1. A genuine single-hinge native adapter needs the actual `Arm`/`Robot` model/API
   to support the declared one-coordinate articulated system, rather than a
   synthetic six-coordinate embedding or duplicated integrator. A bounded API /
   dimension-generalization plan with preserved six-joint behavior could address
   this coverage gap. It is not a defect observed by parity.
2. Canonical dry friction .052Nm is absent in actual producing articulation /
   motor dynamics. Any future support proposal must specify the dry-friction
   law and actuation/damping/clamp interaction in actual Rust dynamics and its
   separate reference-adequacy checks; it is NOT silently covered by case5PASS.
3. The case6 **comparison-backend contact setup** is inadequate, not evidence
   for a Rust contact change. Keep this result immutable. Any later suitable
   kinetic-contact reference needs a NEW independently justified predeclared
   regime/backend and fresh bounded allocation, not repeat-until-pass fitting of
   friction/timestep/solver settings or a waiver of analytical checks.

STOP after handoff for coordinator independent review/selection. No second paired
baseline, candidate fix, extra physical diagnostic or production action allocated.

## Checks, artifacts and reproducibility

Frozen-prose unit typo clarification (numeric contract UNCHANGED): its phrase
“1um angular limit margin” means **1 microradian (1e-6 rad)**, as implemented
and recorded, not a length. The frozen files remain byte-for-byte unchanged.

Scoped locked isolated build and non-test check PASS. Rust PURE1 test+3caught
schema negatives and numeric frozen robot guard PASS; Python PURE incl
unsuitable-reference cannotPASS negative PASS; six compiled property checks PASS,
all zero integration. Initial missing test cfg compile error corrected BEFORE
baseline; no unexpected runtime error. Existing dead-code warnings recorded.
Yolo commands.md absent/inapplicable; no full suite or environment sync.

Standard-library-only `audit_reference_suite_v1.py` imported0 dynamics engines,
ran0 integration steps; independently checked exact case/observation counts,
all complete/gap markers, finite raw observations, STARTED/binary/XML/package
pins, six outcome consistency, scalar parity and all-axis motor algebra,
limits and analytical sliding observations. PASS receipt SHA256
`31df46bb8c3ba3064e3d48688a8d81869ee44ad2c231bf7cfce59bf0127cc566`.
Audit job `command-13dc3215-1479-4f26-ab98-bad751195884`,exit0.
Raw Rust states SHA256
`32b3e9905785caaf0e7926c5eca30052eed87840e04d8e8c8b655509cced5e75`;
COMPLETE.json SHA256
`490a07238f558b56ab466c5009c8f30c2aef8d6585427e98907133b5974c48a7`.

Immutable checkpoint package is produced separately with source/bundle/binary,
setup/version pins, frozen commands/spec, all six raw/outcome files, zero-step
build/PURE logs and audit. No native World .bin is included or cross-loaded.
All prior target52-reliability checkpoint paths remain untouched.
