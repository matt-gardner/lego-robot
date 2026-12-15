# Single originalPGS path per packet — causal observations, no prefix solves

Plan1559039 and observerd3ed0da were committed before execution. Exactly ONE
unchanged ORIGINAL native PGS path was run per SAME13packets, at most existing256
and squared-update stop1e-12. All experiments disabled, no geometry/preparation/
World stepping, no root/chart/Newton/prefix candidate solve. Immutable outputs
under DATA/outputs/physics-target52-reliability/original-pgs-basin-001.

## Complete trajectory population

* All five hard real-patch paths reach256 without original convergence. Returned
  original-map norms: postlocal.0482956, permuted.0461934, rotated.0482956,
  original05prelocal4.83579,06normal-prelocal.134939.
* Symmetric original root stops after1 unchanged sweep, map0.
* Analytic normal/separation/sliding/speculative/offcentre contacts stop after2;
  saturated angular contact3; angular sticking30, final map6.50e-7<1e-6.
* Maximum affine free-velocity drift3.64e-12 native velocity units, roundoff.
* Every case has0chart calls,0prefixes tested with a chart,0Worldsteps. Every
  initial/returned point records original map/cones, current utilization/margins,
  normal slack, tangential/rolling/torsion velocities/dissipation and remaining
  solver work. Observer map evaluations are separately counted diagnostic
  overhead, not secretly free hybrid work.

## Causal two-timescale evidence

The original05prelocal path drops map480.78→39.67 by64sweeps (~12fold), torsion
velocity.665→.0576 (~11fold); its later convergence slows, map4.84at256 and
normal slack8.74mm/s. The06normal-prelocal path drops39.91→3.559by64 (~11fold)
and torsion.0330→.000593 (~56fold); later map.13494at256.

Conversely the already postlocal paths remain nearly flat throughout another256
original sweeps: map~.0483/.0462, weak-row utilization~.713, small but nonzero
slip. Additional PGS alone is not a robust budget-compatible solution. Fast
transient cleanup and slow coupled active-set force redistribution are distinct.

No universal active-set/sign-only basin detector is established. Dissipation and
slip direction evolve nonmonotonically (for example06normal-prelocal tangent
opposition becomes negative late). Therefore do not hardcode a favorable sign,
world axis, target, row ID or selected prefix. No chart was called at ANY prefix
to find a successful switch point. A bounded generic quarter-budget presmoother
is a testable work-allocation hypothesis, not a proven optimal switch.

Any hybrid must be frozen once before all13tests, retain all previous failures,
charge PGS+chart+validation within256TOTAL, and pass original-native map/cone/
momentum checks. Accurate rolling roots do not imply that old .1mm task slip
must be rescued, nor prove uniqueness or force/hardware accuracy. No World
integration or06adoption follows from this diagnostic.
