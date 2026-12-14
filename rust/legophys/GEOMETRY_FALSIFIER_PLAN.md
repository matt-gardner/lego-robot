# Frozen broader geometry-law falsifiers — no World integration

Status: method/cohort/work/expectations fixed BEFORE constructing or solving the
new population. Predecessor geometry-linear13/13 is NUMERIC_ONLY, sourcea1a0767,
checkpoint tipafeddb4; all previous RED cohorts remain untouched. This phase
uses that EXACT finite solver, not a retuned implementation. No parameter,
physical gate, law, operator, runtime/wheel or task integration changes.

## Independent manufactured original-law family

Build lossless numeric rows from analytic rigid-point operators, NOT from the
retained target52 root, candidate output or target/tick/model-instance selector.
World-coordinate body inverse mass0.8, inverse inertia diag(0.7,0.9,1.1).
Shared actual angular Jacobian A has deterministic entries
A[i,j]=0.02*(i+1)/(j+1) with an additional0.03 when j==i.
Reference point Jacobian J0[i,j]=0.015*(i+1)*(j+1), plus0.04 when j==i+3.
Joint inverse response W=diag(0.3,0.4,0.5,0.6,0.7,0.8)+0.01*v*v^T,
v=(1,-1,1,-1,1,-1). These are positive finite synthetic operators, not a
calibrated hardware model. Actual J(r)=J0-[r]cross*A, response=J(r)*W,
spin_response=A*W. k=0.8I-[r]cross*Iinv*[r]cross+J*W*J^T. Original H/B/J/k
are retained without repair during candidate solves.

Actual normal n=(0,0,1), strong arm r_s, weak arm r_w=r_s+(7,0,h).
One speculative opposite-normal fixed jaw4 at r_spec=(0,sign(speed)*3,0),
J_spec=A_spec=response_spec=spinresponse_spec=0; actuals on jaw5/body1.
Use body0static and body1dynamic. dt/normal approach is supplied as original
positive approach_speed=-n_spec dot v_spec at the verification state. If this
is not positive or any construction constraint fails, preserve BUILD_RED;
never adjust the family after observing a candidate.

Manufacture verification state with relative angular velocity(speed,0,twist),
dq as specified, body_spin=A*dq+relative_spin,
body_velocity=J_s*dq-body_spin cross r_s. Thus v_s=0 and normal velocities vanish.
The weak tangential force is opposite its computed NONZERO tangent velocity,
load L_w=2; strong impulse=L_s*n with L_s=4; speculative load6. Angular torque
per actual row is -0.5*L_i*normalize(relative_spin_tangent) plus normal twist
component. Torsion-stick cases use aggregate axial torque1.3, restored in
positive-load proportions. Torsion-saturated cases use axial torque
-5*L_i*sign(twist). Verify these expected forces/state satisfy ORIGINAL maps/
cones, then construct u_free=u_verification-B*p_verification and input current
state u_free+B*p_cached. The expected force/state file is verification-only and
NEVER an operand/seed for the finite solver. No expected spin policy is applied
to native dynamics. All assembly uses binary64; retain errors and all cases.

Six positive cases:
1. positive speed0.7, h0.02, r_s=0, dq=0, cached impulses/torques allzero.
2. negative speed-0.7, h0.02, otherwise same.
3. positive speed0.7, h-0.02, otherwise same.
4. properrotation/permutation of case1: R(x,y,z)=(z,x,y), row order(2,0,1).
5. same free problem as1, stale per-source-row caches p=(0.11,-0.07,0.09),
   torque=(0.03,-0.02,0.01) on actual rows; speculative cache=0.13*n_spec,
   torque0. These intentionally need not satisfy current cones; they are NOT
   manufactured expected root loads. No root-seeded initializer.
6. speed0.7,h0.02,r_s=(0.4,-0.3,0.2),
   dq=0.01*(1,-2,3,-4,5,-6), cacheszero.

Each must produce an original-law candidate passing actual native/affine checks
within17ordinary charged units, all four roles/signs evaluated. No structural
no-op bypass expected. Verification original-map norm<=1e-10 and cones within
operation-roundoff; generalized candidate-vs-verification state difference is
reported, NOT a uniqueness requirement. Case4 covariance and case5 cache-free
invariance to case1 must hold within1e-8 native velocity units; failure RED.

Two out-of-chart-law cases use case1geometry/speed with twist+50 and-50rad/s,
original torsion saturated as above and weak friction opposite its actual
velocity. These are independently verified original-law solutions but do NOT
satisfy this chart's torsion-sticking branch. Freeze expectation ALL4finite
candidates rejected (no native candidate sweep/no PGS fallback); if an original-
law valid alternate branch is found, preserve it and mark this expectationRED,
not falsely call it an invalid original root or silently remove the control.
No claim of global solution uniqueness/infeasibility is made.

## Eligibility/applicability falsifiers (12), no force solve on inapplicability

Derive from positive case1 using named deterministic mutations. Recompute
J/response/k for geometrically valid altered arms; do not normalize/repair bad
normals or inconsistent Jacobians. These controls are NOT physical data.

1. exact d_t0: weak arm=strong arm+(0,0,7), rigid operators recomputed.
2. exact d_n0: weak arm=strong arm+(7,0,0), rigid operators recomputed.
3. unresolved d_n: weak arm=strong arm+(7,0,32*eps*7), rigid operators recomputed.
4. inconsistent original point J: weak.jac[0,0]+=1e-5 only; no operator repair.
5. nonunit shared actual normals: both normals*=1.00001, no normalization.
6. mismatched actual normals: weak.normal.x+=1e-4 only.
7. mismatched actual angular: weak.angular[0,0]+=1e-4 only.
8. mismatched actual spinresponse: weak.spin_response[0,0]+=1e-4 only.
9. nondynamic body: inverse_mass0.
10. extra coupled row: duplicate actualstrong as fourth row.
11. different actual links: weak.slot.link=4 (strong remains5).
12. no speculative row: speculative.approach_speed=0.

Direct frozen mode factory only: structural ineligibility must have0calls and
no solution; geometric degeneracy/identity/nonunit failures must record both
role audit rejections, no LU/map candidate trials and no solution, calls2.
No original-PGS fallback, World step or independent native sweep is attempted
for deliberately malformed/inapplicable packets. These are tests of the finite
factory boundary, not claims that a general native solver must reject all
altered row systems. No outcome-dependent mutation or tolerance tuning.

## Execution/accounting/stop contract

Exactly20cases: six positive+two finite-law falsifiers+twelve inapplicability
falsifiers. Immutable new output directory, one run after generator/harness
implementation commit and compile-only success. Preserve source/verification/
per-mode results, original-map/native evidence, affine/covariance and source/
binary hashes. No retained13case solver rerun, no parameter/prefix scan.
Use the unchanged original final map/cone/affine and ONE native first-sweep
checks on admitted positive candidates. All finite factories keep both roles/
signs; initialmap1+rolesetups2+four*(assembly1+LU1+map/cone/sign1)+final1+native1
<=17units (max256declared). Inapplicability units as specified. Verification
map evaluations used only to establish manufactured test operands are reported
SEPARATELY and cannot initialize/search/repair the solver. No additional force
candidate or native repair iteration hidden in verification.

Any missing case/build/control expectation/work/original-map/cone/affine/native/
covariance failure => AGGREGATE RED. Even20/20 controls passing would qualify
only this numeric population. No World/task-slip/calibrated-force/runtime
adoption follows; any later work requires a separately frozen phase.
