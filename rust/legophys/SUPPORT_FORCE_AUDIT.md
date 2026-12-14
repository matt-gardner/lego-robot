# Read-only engine force-evidence audit

No physics/native API, force/grading threshold, admission flag or runtime pin was
changed. Existing binaries and fresh portable worlds only; no World snapshot
input, rendering, teacher motion or new collection. Hardware forces remain
unvalidated. Original target52 slip failure and solver-search limits stay open.

## Exact contracts traced

| Surface | Units/sign/time | Coverage and limits |
|---|---|---|
| `support_impulses(id)` | World-z component of FINAL cached pile-point linear impulses, native reference-mass*mm/s; + on pair bodyB, - onA. SI impulse = value*0.00267006731413*0.001 Ns; divide by ONE native dt for average N. | Pile/static pairs only, all point vector-z components including tangential z. No arm, pure couples, x/y, witnesses, timestamps or late velocity-repair impulses. Static0 lumps all static children; invalid positive ID silently returns[]. |
| `jaw_loads(body)` | FINAL row positive normal load*same SI factor/dt, N, links4/5 separately. | Target-specific, link4/5 only; gap<=0.1mm and force>1e-5N. Thus speculative gaps above5um can count. Not tangent, rolling/twist, other arm links, static reaction totals or post-solve repairs. BodyID is validated. |
| `current_*contacts()` | Cold POST-correction negative-overlap query only. | Does not return positive proximity gaps or measure force. Zero query count is not evidence that cached actual-contact-band rows carry no load. |
| `jaw_balance()` | q/dq BEFORE motor integration, motor/bias Nm; channels4/5/6 are signed q5 normal/tangent/couple reactions Nm;7 is all moving-jaw normalN. Raw channel8 is **N*mm**, notNm. | Last-solve mixed-unit vector, not a sensor or full generalized momentum balance. Includes static/other-body moving-jaw reactions unlike target-specific jaw_loads. Do not take its mixed-unit Euclidean norm as a physical quantity. |

Queries sum each final row once, not warm+final. Warm starting applies a guess,
then solver delta updates; the final accumulated impulse is the per-step solver
impulse. Torque impulses scale by referenceKG*1e-6 to Nm*s. The actual solver
application point is the FIRST/link witness transformed with PRE-step frames;
using the other surface witness changes friction moments across a nonzero gap.
Raw angular couples must be added to `(point-COM_pre) cross J`.

## Measured populations and results

Actual004 fresh XML+portable initial state: original a84140... and existing
read-only diagnostic b36260... match ALL32600 public state/contact/load digests
and all163 full pre/post states. No foreign snapshot. Overall digest94a8cb70... .

* Global131.726437/131.093121N peaks occur once each, tick25633, reclose020.
  They are NOT hold forces. Failed017:1200 ticks, both jaw channels exactly0.
* Hold023:2400 ticks28601..31000; jaw mean37.369984/37.369941N. Only2 loaded
  rows among8 retained rows, at POSITIVE4.296..4.883um gaps, inside unchanged
  <=5um actual-contact band. Representative tick30000 cold arm query is[].
* Hold mean net arm forcez0.0261901N, mostly tangent/frictionz0.0261849N;
  model weight0.02619336N. The small mean difference accounts for actual ΔP,
  not a changed force threshold. Opposing37N normal loads are not upward support.
* Per-tick hold linear balance max3.39e-18Ns and frozen-inertia angular balance
  max1.40e-18Nm*s. Full physical angular balance max3.64e-16Nm*s. This is
  internal NET-wrench consistency, not hardware-force or unsupported-lift admission.
  Equal/opposite squeeze multipliers can cancel in momentum balance, so this
  does not certify individual normal-load fidelity, uniqueness or convergence.
* Recomputed jaw loads differ <=5.69e-14N; q5 signed reactions <=3.56e-15Nm.
  Raw ninth-channel Nmm reconstruction differs <=3.19e-12Nmm. This mixed-unit
  channel is NOT the cause of the131N jaw_loads_N magnitudes.
* All exported target arm/body row slots unique; no duplicate loaded application points under the legacy
  gap/force eligibility filter. Four ticks have an exact coincident point/normal
  candidate, but not jointly loaded by that filter; none at the131N peak/hold.
  This is not a global compound-material duplicate-constraint certificate.

### Definitive cache-completeness counterexample

At original initial-drop tick57, there are NO cached pile pairs and NO target arm
rows. COM vz changes -0.27468→-0.0406146m/s, with nonzero spin. Independent balance
requires +0.000638067Ns vertical impulse beyond gravity, and frozen-inertia
angular impulse approximately[1.72967e-7,3.75544e-7,0]Nm*s. Existing caches report0.

Source `advance_scene` applies late static-contact velocity repairs after
integration without adding them to cached solver impulses. That is the remaining
body-velocity path here (self-contact rows use static body0, not object-ID aliases).
The residual identifies its missing net reaction, but is NOT an independently
instrumented per-point repair ledger. Do not relabel an unexplained residual as a
validated force. After subtracting known cached pile-z, tick57 is the only one
of32600 with vertical remainder above1e-12Ns. On6962 other empty-pile ticks,
arm-vector linear/frozen-angular residuals are <=6.08e-18Ns/1.63e-18Nm*s.

### Independent solid controls

Fresh04 vs05 solid controls match all4700 ticks;05 is used ONLY for its existing
raw pile-vector getter, not a teacher upgrade or annular geometry promotion.

* One4g body,200 zero-spin freefall ticks: no contacts/J, gravity balance max
  1.02e-18Ns; selected population1 with nonzero motion. This does not certify
  rotating torque-free conservation.
* Table-supported4g/8g bodies: last250-tick force0.03924/0.07848N respectively,
  confirming the CONSTANT reference-mass conversion, not multiplying body mass
  into already-normalized impulses again. Pair signs are opposite exactly.
* Tilted4g box,1500 ticks (100 with measurable angular motion): solver linear
  balance5.45e-19Ns, frozen-inertia angular3.87e-21Nm*s. However physical
  `Δ(R I R^T omega)` residual is7.41e-8Nm*s, equal to orientation-transport
  `(I_after-I_pre)omega_after`. Source freezes inertia for impulse updates and
  rotates poses without a compensating free rigid-body gyro update. Keep this
  integrator/angular-conservation limitation separate; it is not external support.

COM pose increment minus POST velocity*dt is also recorded. It mixes position
corrections and any post-integration velocity repair; it is NOT itself a force
or an isolated position-projection measurement.

## Exact missing scope for an SI vector/wrench API (proposal only)

1. Immutable per-native-tick interval/tick IDs, dt, body mapping and explicit
   coverage/completeness. Define whether step(n) returns last interval or a batch;
   current loads are LAST step only. Reset/restore must not silently turn unknown
   evidence into validated zero. Reject unknown body IDs.
2. Typed endpoints: static child/pile body/arm link/self constraint, avoiding ID
   namespace ambiguity. World vector impulseNs, pure angular coupleNm*s and
   actual application point, or moment about explicit COM/reference point. Keep
   normal/tangent and solver/speculative flags/gap/producer identity available.
3. Include final solver impulses ONCE plus separately labelled velocity-repair
   impulses/couples from pile and arm post-integration projection paths. Report
   geometric position/rotation corrections separately, never divide them into
   an invented force. Preserve equal/opposite endpoint accounting.
4. Gravity and motor/bias transfer stay separate from contact support. Full arm
   generalized-momentum validation additionally needs M(q), pre/post q/qd and
   arm stabilization contributions; q5 scalar channels alone cannot certify it.
5. Publish frozen-inertia and full physical angular balance/integration residuals
   separately. Do not absorb angular integration errors into an external wrench
   or call internal force estimates calibrated hardware sensors.

Simply multiplying support_impulses by the SI factor cannot close these gaps.
No grader/support_force_validated/unsupported_lift/full_task flag was changed.

## Smallest maintainable regression and falsifiers

Use one compiled canonical arm parked clear of one falling part, dt0.0005,
initial4mm table gap. Reuse actual004's hash-pinned model/initial portable state:
advance56 ticks, capture, step once. `audit_support_force.py --projection-probe
<actual004-root> --output <report.json>` executes this57-tick regression and has
been checked on both exact04 builds. The existing channels demonstrably miss the
late impact. A future complete ledger must close ΔP=gravity+all contact/repair
impulses and disclose its angular/integration residual; legacy caches may remain
legacy but cannot be labelled complete. No32600-tick collection/render is needed
for this minimal regression. Add4g/8g table sign/unit and freefall zero-population
controls; later add source/pair action-reaction checks including arm/static.

Falsifiers: wrong portable replay, wrong sign/mass/frame scaling, missing torque,
a late repair still absent, unexplained physical angular balance, zero inferred
only from an invalid body/population, or duplicate warm+final counting. All
unknown x/y/moments while pile cache is present remain explicitly unvalidated.
No tolerances/friction/damping/solver settings or admission thresholds are tuned.
