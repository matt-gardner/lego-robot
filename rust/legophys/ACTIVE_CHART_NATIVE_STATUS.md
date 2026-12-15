# Test-only native normalized-velocity chart — limited basin, not qualified

The Rust10D normalized-velocity Newton/backtracking implementation preserves
original law/cones, ranks only current Coulomb utilization and tries both role
assignments. Original-law validation calls are charged to the256total bound.
No target/tick/root-seeded production selector. Module and integration hooks
are cfg(test)-ONLY; no new wheel, production promotion or native adoption.

## Actually measured

Four frozen controls pass native computation from current state, then ONE
original native sweep/cone/momentum verification:

| Start | Total charged calls | Original native first-sweep norm |
|---|---:|---:|
|Measured06 postlocal|67|8.13e-12|
|All-row permutation|67|6.64e-12|
|Proper world rotation|92|1.42e-11|
|Symmetric original root|1|0 exactly/no update|

Correct chart takes5calls; false-mode optimizer solution is rejected by original
cones/map (~27985), never a task outcome. Native physical velocity matches the
independent Python candidate to<1e-8; cone/affine errors remain roundoff.

The PREDECLARED two-case PRELOCAL cohort exposed a basin limitation:

* Original05 post-global/prelocal: FAIL,232calls; correct-mode remaining original
  map defect.315903619>1e-6. Retained as RED, not silently excluded.
*06normal-block post-global/prelocal: PASS,60calls; one original native sweep
  norm2.426e-11, coneexcess1.14e-13, affine1.25e-12.
* Aggregate two-case qualification remains RED. Python TRF also fails the first
  start (194calls; correct chart original-map residual174.69) and passes the
  second (145calls; original-map8.43e-11). This is not just a Rust port issue.

The `&&` qualification gate stopped all planned active-chart World cold/same-
transition experiments: THEY HAVE NOT RUN. The integration hooks are merely
unqualified cfg(test) scaffolding. They would charge all chart/map calls against
existing256local budget; fail-atomically rejected proposals restore body/dq/row
impulses, with only remaining PGS budget available. Already original-law roots
return their measured residual, not forcedzero. No fallback budget increase.

## Next bounded mathematical correction, not parameter retuning

The first start has a large/incorrect tangential velocity direction; the true
root has a tiny (~.05mm/s) weak-contact slip. Normalizing velocity in the active
chart is singular at a direction reversal through zero. A general dual sliding
multiplier representation avoids dividing by slip velocity:

`v_t + beta*p_t = 0`, `||p_t||=mu*load`, beta>=0;
`omega_t + gamma*tau_t = 0`, `||tau_t||=rolling_radius*total_load`, gamma>=0.

This is the SAME original active Coulomb/rolling law, not new damping/compliance,
force, material, geometry or tolerance. Beta/gamma are mathematical Lagrange
multipliers, never physical compensation forces or runtime quality knobs. Start
from current state/impulses only; finite two mode assignments and total256bound
remain. Any new multiplier-chart prototype must pass all four controls AND both
prelocal cases before any World integration. Retain the normalized-chart failure,
all prior angular/warm/baseline failures, and no uniqueness/task-success claims.
