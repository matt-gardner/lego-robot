# ONE predeclared fresh low-energy arm-repair fixture attempt

Within observational0.5 port validation only. No solver/accounting/runtime
extension, no settings/material/force/budget/tolerance changes, no snapshots,
velocity/internal-state injection, parameter iteration, search or sweep.

## Fixed construction before execution

1. Use the already validated portable actual004 HOLD state at tick30000: joint
   positions and body poses only. Fresh XML load defaults all velocities toZERO.
   Same exact XML/assets for published5c524 and newaebdbe97 observeroff/on.
2. From the existing tick30000 teacher ledger, select the largest normal-impulse
   FINAL row for fixed jawlink4 and moving jawlink5 (body1). These records supply
   world normal/application point only, not a restored solver state or impulse.
3. Translate body1 by exactly50um toward the fixed jaw: `-n_fixed*50e-6 m`.
4. From the unmodified portable arm frames, derive moving jaw's geometric q5
   normal lever `dot(n_moving, z5 cross (point-origin5))` inmetres/radian. Rotate
   q5 by `100e-6/lever` rad so the moving jaw advances inward100um at that point.
   No IK/solver search. Both initial overlaps should be small (roughly45um after
   the original positive gaps); report actual current contacts, do not tune them.
5. Control targets equal the resulting initial joint positions except q5 adds
   `sign(delta_q5)*200e-6 rad` of further closing. Existing motors/settings remain
   unchanged. Native dt0.0005s, exactly20 ticks (10ms), no extension/retry.

## Evidence and stopping rules

All published/new off/on public physical/contact/load/depth signatures must
match exactly every tick. Observeron captures all rows and independently checks
body linear/frozen-I moment balance, pure-couple/reference sign identities and
separate geometric/physical-angular transport diagnostics. Record producer and
nonzero-impulse counts, actual initial overlaps, input hashes/poses/q/goals,
maximum speeds/kinetic energy, coverage/missing-child flags.

A successful branch exercise requires at leastONE actual
arm_coupled_body_velocity_repair pair with nonzero J, not merely a zero row or
an arm solver row. If absent, preserve the attempt and declare the exact0.5
producing-site branch coverage gap. Do NOT adjust any parameter, change fixture,
inject velocity/state, rerun a different initial condition or infer coverage
from historical0.4 target52 evidence. Original0.4 repair evidence remains
historical; original0.4 target52 slip FAIL remains unresolved.
