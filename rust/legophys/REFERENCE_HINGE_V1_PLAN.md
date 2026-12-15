# Case4 hinge closure — pre-change plan and frozen rerun contract (#259)

Original suite/checkpoint untouched; engine NOT fully qualified, original grasp-slip RED preserved.
No dry-friction law, other physical case, retuning, solver/geometry shortcut,
production/collection/runtime adoption, main push or MuJoCo fallback.

Base268fcb35cd54666cf0dc3ab38919a7afa591e835; independent owned worktree
/workspace/lego-physics-reference-hinge-v1, branchphysics/reference-hinge-v1.
The original immutable spec SHA430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7
and case4 MJ XML are unchanged. Only the case4 coverage slot may be rerun ONCE.

## Prior-bound clarification

OUTCOME is amended with derivation, not changed numbers. For semiimplicit Euler
constant acceleration, v[n]=v0+n*h*a, x[n]=x0+n*h*v0+a*h²*n*(n+1)/2;
continuous solution has n², hence exact truncation a*T*h/2. With h=.002,T=.2,
case1 is .001962m, case2 .0004m. Principal torque alpha=tau/Izz=19.6608rad/s²
has .00393216rad angular truncation. Add1e-10 numerical allowance in each case.
Those exact formulas/numbers were committed in spec/prose atd20daad BEFORE any
baseline and NOT fitted to measured results. Clarification leaves frozen files,
raw original baseline and checkpoint byte-identical.

## Genuine single-coordinate API and N6 guard

Prefer extraction of ACTUAL Arm Jacobian/mass/bias arithmetic into const-N core,
N6 for existing Arm and N1 for new public revolute API with explicit fulltensor,
COM, mass, axis, armature and damping. Share actual existing velocity kick and
coordinate drift arithmetic, not a copied detached test integrator or six-DOF
embedding. Keep native mm-frame/SI dynamics conversion explicit. Existing N6
links, input laws, gravity, ordering, limits, solver/settings/geometry unchanged.

Before refactoring, build a PURE export on existing recorded robot fixtures:
51 original case5 q/dq states plus original canonical Arm.check_dynamics fixture.
No Robot/World construction, contact, trajectory integration or MuJoCo calls.
Export exact f64 hex bits for inputs, M, bias, inverse M, actual motor algebra,
original velocity-kick expression and drift expression. Compile after extraction
in same checkout-specific target, hash each actual binary before execution,
produce a second packet on IDENTICAL52 inputs. Require byte/bit-for-bit identity
of all fields and compare helpers to original producing expressions. This is
arithmetic evaluation at frozen inputs, NOT rerunning case5. If any mismatch,
do not use changed N6 path; keep N1 separate as coordinator directed. No tolerance
waiver for N6. Record failures honestly and do not run physical diagnostics.

PURE tests: fulltensor/COM/axis/inertia validation, explicit numerical mass and
gravity/torque/damping algebra, shared update arithmetic exact bits, fixed limits
absence, malformed/nonfinite input rejections. No dynamics trajectory in PURE.

## ONE case4-only paired rerun, frozen before ANY hinge dynamics

Exact original fixture: uniform box half lengths(.0078125,.0078125,.125)m,
mass .125kg, COM(0,0,-.125)m, full tensor as original spec, localaxis(0,1,0),
identity anchor/base/body atq0, no contacts, limits, armature, damping, friction
or applied torque. q0=.3rad,dq0=0,gravity(0,0,-9.81)m/s².
Timestep .002s; EXACT200 integration steps per engine, terminal .4s; initial and
every integrated state observed. NO other engine cases, warmup, off-ledger prefix,
post-terminal steps, reference-parameter/budget/timestep retuning or retries.

Reference: same installed MJ3.17.0, same compiled frozen case4 XML and properties,
Euler/eulerdamp disabled, same original referenceadequacy checks/bounds:
max angle error<=.005rad,dqerror<=.02rad/s,relativeenergy<=.02 vs scalar pendulum
ODE DOP853 rtol1e-12/atol1e-13. No contacts or limit impacts. These bounds are NOT
changed. Reference inadequacy would mean UNSUITABLE/notRustPASS.

NEW Rust parity bounds frozen here before one rerun: maximum over all201 states
|qRust-qMJ|<=.00005rad (6.25um displacement at.125m lever),
|dqRust-dqMJ|<=.0005rad/s. Far above floating-point units but below necessary
small-object motion resolution; no bitwise trajectory grading between engines.
N6 *refactor-preservation* separately DOES require exact bitwise arithmetic.
Physical/numerical reference allowance remains first-order Euler over finite.4s,
not long-horizon energy/stability authority or a hardware-force certificate.

Target is rust/legophys/target-reference-hinge-v1 ONLY. Final executable SHA,
source/spec/fullfrozenMJXML pins and exact command committed before rerun.
Exclusive STARTED/partialraw outputs; unexpected execution/instrumentation error
->STOP, preservepartial, no automatic retry. Physical parityfailure remainsFAIL.
New checkpoint with before/after PURE packets, source/bundle/binary pins, all
case4 adequacy+parity outcomes and raw states, clarified original OUTCOME;
STOP for parent independent verification/selection. No old World snapshot load.
