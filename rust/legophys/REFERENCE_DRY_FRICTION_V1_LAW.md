# Canonical joint dry friction — law/spec BEFORE implementation (#261)

**Rust engine NOT fully qualified; original grasp-slip RED preserved.**
This document precedes ANY implementation change for #261. No new trainer,
collector/runtime adoption, main push, contact/grasp change or MuJoCo fallback.
Canonical joint/contact-friction interaction is explicitly OUT OF SCOPE. This
allocation covers isolated no-contact articulated dynamics only.

Base921695f6180480f61e8cebc6f2071333dec8507a, new owned worktree
/workspace/lego-physics-reference-dry-friction-v1, branchphysics/reference-dry-friction-v1.
Only rust/legophys/** and docs/legophys.md may change. Existing checkpoints stay
immutable. No dry-friction code or new dynamics has run when this law is written.
Only source/header/document inspection, arithmetic and a ZERO-step compiled MJ
joint-default inspection were performed.

## Primary definition and canonical data

Canonical XML (unchanged) SHA256
982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805:
all6 hinge joints explicitly use classsts3215; that default supplies
joint damping.60, frictionloss.052, armature.028 and motor kp998.22,kv2.731,
actuator force range[-2.94,2.94]. The unrelated so101 default frictionloss.1 and
unused backlash default0 do NOT override those6 sts3215 hinges. Frictionloss
here is an ANGULAR FORCE bound **0.052 N m**, NOT a dimensionless contact mu,
NOT scaled by normal load, and NOT an additional viscous damping coefficient.

MuJoCo primary documentation, computation/coFriction and soPrimal:
https://raw.githubusercontent.com/google-deepmind/mujoco/main/doc/computation/index.rst
Fetched content162991bytes, SHA256
75c97c673a91158a18a49a65fb5b98d72ace9e837da0538e16037009d8790b0d.
This is a pinned fetched DOCUMENT, not a claim that main is the installed engine
source commit. Documentation host returned403; no bypass was attempted. Public
source documentation and installed headers were inspected instead. Installed
engine remains exactly MuJoCo3.17.0 with prior library SHA
 e2edd0204fb9229f75f332a4fcd1a32345bb9f90651dc0fddfa20ec0670db789.
Installed mjmodel.h exposes dof_frictionloss, dof_solref and dof_solimp;
mjdata.h exposes efc_frictionloss; mjtype.h has frictionloss-constraint disablebit.

Definition: dry/static/load-independent friction is a FORCE-BOUNDED CONSTRAINT
which can oppose motion BEFORE velocity becomes nonzero. Its scalar hinge
Jacobian row is the joint's unit coordinate row, position residual is zero,
and velocity is the motion residual. Independent per-coordinate FORCE BOUNDS
do NOT imply uncoupled response: the full generalized mass matrix couples them.
The term "Coulomb" below means the ideal load-independent set-valued dry-friction
law, not MuJoCo's separate load-dependent contact-friction cone/material law.

MJ uses a SOFT constraint. Its optimization has positive diagonal regularizer R,
a velocity-stabilizing reference acceleration, and a Huber penalty whose dual
keeps friction force inside[-F,F]. Therefore the force-bound semantics match,
but finite regularization need not produce exact rigid sticking or the exact
hard maximum-dissipation discrete trajectory. It is NOT automatically an oracle.
Zero-step inspection of MJ3.17.0 defaults with frictionloss.052 found:
solref=(.02,1), solimp=(.9,.95,.001,.5,2). These defaults will remain UNCHANGED;
no softening/hardening/timestep/solver/friction tuning is permitted after a run.

## Exact target law and shared-core placement

Let qdot=v, mass M(q) positive definite, bias b(q,v) include existing gravity,
Coriolis and gyroscopic terms; u is actual motor torque AFTER its existing
controller/damping/feedforward/clamp algebra. For each hinge i with F_i=.052Nm:

  M*vdot = u - b + tau_f
  v_i >0 => tau_f_i=-F_i
  v_i <0 => tau_f_i=+F_i
  v_i =0 => tau_f_i in[-F_i,+F_i], chosen with all joint equations to stick
             if dynamically feasible (otherwise correct breakaway direction).

Static and kinetic bounds are the SAME F. There is no Stribeck curve, stiction
multiplier, sign(0)=0 shortcut, guessed motor-force certification or normal load.
At zero velocity below threshold, nonzero friction can exactly balance demand.
At exactly threshold, sticking is admissible. Friction never accelerates a
sliding coordinate in its direction of travel.

Dry friction is PASSIVE and OUTSIDE actuator +/-2.94Nm saturation; it must NOT
be subtracted inside the motor clamp. Existing native motor/damping layout is
preserved (kv total3.331), with no external-mode bias feedforward. Inputs stay
unclamped in the controlled arm fixture. Record requested u, pre-dq, actual
motor, friction torque/impulse and bias SEPARATELY. Do not call their sum a motor
force or hardware certificate. No controller/actuator/damping retuning.

### Frozen time-discrete realization (no contact constraints)

Use the existing explicit bias/motor and velocity-first position integration.
For h=.002, W=M^-1:

  vfree = v + W*(u-b)*h                 [EXACT original kick arithmetic]
  p = argmin_{-hF<=p<=hF} .5*p'W*p + vfree'p
  vplus = vfree + W*p
  qplus = q + h*vplus                   [EXACT original coordinate drift]

p is generalized angular impulse in N m s. This is a COUPLED SPD BOX QP, the
maximum-dissipation implicit-friction step. Interior p_i requires vplus_i=0;
lower-bound p_i=-hF_i requires vplus_i>=0; upper-bound requires vplus_i<=0.
It prevents a pure-friction kick from numerically reversing velocity. Per-joint
clipping of u-b, or subtracting F*sign(v) independently, is NOT this law.

Planned single bounded implementation: deterministic exhaustive active-face
solution (at most3^6=729 faces), solve free block of W for each declared face,
reject infeasible faces, select valid minimum objective with explicit KKT checks.
No iteration/budget/tolerance sweep or adaptive solver candidate. Free-face
impulses must be STRICTLY inside the declared box; no feasibility clipping.
Boundary faces assign their bound EXACTLY. Solve free blocks with deterministic
partial-pivot dense LU. KKT velocity admissibility is fixed as
512*f64_epsilon*max(1e-12rad/s, ||vfree||inf+||W||inf*||p||inf). This is an
arithmetic-roundoff bound in rad/s, not a physical speed/slip threshold. No
accepted-face fallback or tolerance increase if all faces fail; return a clear
error and STOP the allocated run. Among valid faces choose minimum objective,
ties retain deterministic enumeration order. Log p/force, velocity and KKT error.
If all F=0, bypass ALL new arithmetic and call the unchanged original kick.
Require bitwise equality on the SAME52 existing N6 fixtures and5616 raw f64
fields, plus producing shared-helper check with F0, before any paired run.

The joint dry-friction stage is only qualified here WITHOUT simultaneous joint
contact/limit constraints. Contact impulse coupling may need a later unified
constraint treatment; do NOT modify/contact/grasp code or claim this interaction
closed from this slice. No production/collector adoption is authorized.

## PURE requirements before dynamics

- Scalar rest below/at threshold: hold with balancing force of correct sign.
- Above threshold in both signs: correct slip direction and saturated friction.
- Existing motion in both signs: deceleration, no numerical reversal from friction.
- Zero-velocity hold with a nonzero external/generalized demand.
- Coupled2-coordinate SPD mass example where a nominally stationary coordinate
  needs friction because of off-diagonal inertia; independent clipping must be
  falsified, not implemented.
- Bound, dissipation and KKT checks, nonfinite/negative F rejection.
- EXACT zero-F N6 fixture preservation, not merely algebraic equivalence.

## ONE paired run: three declared slots, no retuning/retry

Keep original frozen tensors/mass/COM/geometry/units and h=.002. Exactly:

|slot|initial state/input|Rust steps|MJ steps|time|
|---|---|---:|---:|---:|
|hinge HOLD|originalcase4 q=.3rad,dq0,tau0,F.052|200|200|.4s|
|hinge SLIP/DECEL|samebody/axis, q=.6rad,dq0,tau0,F.052|200|200|.4s|
|six-joint FRICTION|originalcase5 q/u, allF.052|50|50|.1s|
|TOTAL||450|450||

No contact/grasp or other cases, warmup/off-ledger/post-terminal steps. All initial
and integrated states observed. One outer execution invocation only; unexpected
runtime/instrumentation error ->STOP, preservepartial, no automaticretry.
Reference inadequacy is UNSUITABLE/notRustFAIL; collect all three outcomes.
No native World snapshots, only ordinary numeric/typed records.

Hinge properties exactly prior spec (case4): mass.125kg, COM(0,0,-.125)m,
box half(.0078125,.0078125,.125)m, axis(0,1,0), identity anchor/world frame,
fulltensor diag(.0006535847981770834,.0006535847981770834,.000005086263020833333)kgm²,
zero offdiagonals, armature/damping0, gravity-9.81z, no limits/contacts/torque.
J=.0026067097981770835kgm²; mgl=.15328125Nm. Atq.3 gravitybias
.04529770667730845Nm <.052 => exact analytical HOLD. Atq.6 bias
.08654910412508277Nm >.052 => initialnegative SLIP. As q decreases below
asin(.052/mgl)=.34611489555972824rad, friction opposes motion more than gravity
and the joint DECELERATES; sticking is permitted when rate reaches0 and demand
is interior. The .4s horizon is fixed, not selected after observing MJ.

## Reference-adequacy criteria and UNCHANGED parity bounds

No solver/regularization/timestep fitting to enforce rigid-law parity. The
following analytical/reference gates are frozen BEFORE any new dynamics.
These are additional adequacy gates, NOT relaxation of existing parity bounds.

HOLD: compare to q=.3,dq0 exactly. Max angular drift<=1.25e-5rad,
max rate<=1.25e-4rad/s (one quarter of unchanged hinge parity budgets), force
bound |tau_f|<=.052+1e-10Nm, passive work nonpositive up to roundoff. This isolates
soft-friction creep from integration error: the exact held solution has no
Euler position error. Any softness exceeding these small physical budgets makes
MJ UNSUITABLE for rigid hold; Rust must NOT be declared failing for sticking.

SLIP/DECEL: independent high-accuracy scalar hybrid equation
J*qdd=-mgl*sin(q)-F*sign(dq), with event at zero rate and set-valued hold test;
DOP853 rtol1e-12/atol1e-13, no substitute Rust trajectory. Keep prior analytical
bounds qerror<=.005rad,dqerror<=.02rad/s and relative energy/work balance<=.02
(normalize by initial mechanical energy; include F*total angular travel).
Require negative slip occurs and terminal |dq| is at least.05rad/s below its
peak magnitude (deceleration or sticking), no contacts/limits/warnings.
At clear slip |dq|>=.02rad/s, require |tau_f+F*sign(dq)|<=8.145968119303385e-7Nm:
J*(onequarter hinge ratebudget)/T. Force bound .052+1e-10Nm throughout. These
force observations are comparison law checks, not hardware force certification.

SIX-JOINT: retain original initial independent M/gravity checks and physical
energy/work bound .0005J, including friction's measured passive work separately
from u*dq-3.331|dq|². Require actual friction force bounds, nonpositive work,
no contacts/limits/warnings and unchanged input/motor/clamp semantics. At each
recorded prestate independently evaluate the above ideal BOX-QP law from physical
M and actual non-friction generalized demand (constraint-law oracle, NOT a new
engine trajectory). Require the soft-reference next-rate vs ideal one-step
projection max difference<=2.5e-6rad/s: (.002/.1)*(.0005/4), reserving at most
one quarter rate parity budget over50steps. Softness beyond this ->UNSUITABLE.
Full metric/schema/numerical-oracle pinning occurs before paired execution;
no baseline run until those files and actual binary/pins are committed.

UNCHANGED Rust/reference parity: both hinge slots maxq5e-5rad,rate5e-4rad/s
(from#259); six-joint maxq2e-5rad,rate5e-4rad/s,actual MOTOR torque.002Nm
(from originalcase5). Friction torque is a separate passive constraint, not
silently combined into motor parity. No bound may be relaxed after results.
Adequacy and Rust parity remain separately reported for all three slots. Then
immutable checkpoint and STOP for coordinator independent selection.
