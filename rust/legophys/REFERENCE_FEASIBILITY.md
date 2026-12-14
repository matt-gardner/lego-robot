# Bounded reference-feasibility study — no engine integration

Inputs are only ORIGINAL lossless minimal fixtures1265/1266/1267. Coefficients,
Signorini normal law, Coulomb tangent law and rolling/twisting bounds stay exact.
No associated-coneQP substitution, compliance, physical damping or law-changing
regularization. World snapshots are not input to the numerical oracle.

## Acceptance / falsifiers fixed before the search

A solution witness must preserve the affine momentum response, satisfy all
normal/friction/rolling/twisting cones to explicitly reported floating roundoff,
meet the original1e-6 per-row projection-update check and ORIGINAL native first
sweep <=1e-6. Native later sweeps are measurements, never a repair to a candidate.
A low optimizer objective, optimizer success flag, or smaller residual alone is
not a solution. Ordinary original1265 converged cache must remain an exact no-op.
No full grasp, new geometry/admission replay or runtime qualification follows.

Residual normalization: generalized velocities/impulses retain original native
reference-mass/mm/s units. Diagonal effective-mass square roots rescale numerical
coordinates and row-map residuals only; their zero set is unchanged. Raw native
projection defects, cone excesses, per-component momentum errors and first
native sweep are reported separately and decide acceptance. No native tolerance
or coefficient changes when an optimizer uses a more accurate oracle stop.

## Method A: explicit loaded/sticking regimes plus convex feasibility

Enumerate all normal-loaded subsets (at most16 for these fixtures). A loaded
actual row imposes zero normal/tangent/angular relative velocities; a loaded
speculative row imposes its original normal approach condition only. Unloaded
rows have zero impulses and must have nonnegative normal slack.

Solve the affine loaded equations with a rank-revealing normalized SVD. Search
only their impulse nullspace for a nonnegative cone-feasible witness using SLSQP
with analytic constraint derivatives. Its objective selects the smallest
nullspace correction to the original guess; it does not add a physical force or
change velocities/fixed points. Since sticking velocities are explicitly zero,
a cone-feasible result satisfies the original non-dilatant Coulomb law. This is
not an associated friction-cone minimization replacing the physical normal law.

Bound: one deterministic start per loaded subset, at most1000 SLSQP iterations
per subset and90s total per fixture, stopping early only on a validated witness.
SLSQP numerical objective stop1e-12 is oracle precision, not a native quality
change. Failure does NOT exclude sliding/twisting/rolling regimes or certify
infeasibility of even the searched modes without a separate certificate.

## Method B: independent robust nonlinear projection-root solve

For unresolved fixtures, solve the original coupled projection map F(p)=0 using
SciPy trust-region-reflective least squares, analytic generalized Jacobian and
an exact dense trust-region subproblem. This changes numerical globalization,
not the law or root set. No compliance term is added to F or K; trust-region
steps are mathematical trial iterates, not physical damping.

Bound: one deterministic original-guess start per fixture, max5000 residual
calls /90s per fixture, no restart/tuning sweep. Linear loss; numerical stops
ftol/xtol/gtol1e-14; final acceptance still uses original native1e-6 and exact-law
checks above. Count residual/Jacobian/native-validation calls and wall time.
This oracle may do much more work than the original solver. No speed or equal
budget claim is made. Failure to find a root is inconclusive, not nonexistence.

Stop after feasible witnesses or these two bounded methods plus diagnosis.

## Observed bounded outcome

Search has stopped. No restarts, retuning or third method were performed.

*1265: MethodA found a cone/momentum-consistent numerical witness after4 normal
  regimes. Original native first sweep3.08034e-8 and row projection2.02929e-10,
  both below unchanged1e-6. MethodB was not run for this solved ordinary control.
  The witness was independently replayed after the searches, without searching.
*1266: all8 MethodA loaded/sticking regimes failed acceptance; this does not
  cover all sliding/rolling regimes or provide an infeasibility certificate.
  MethodB made78 residual/46 analytic Jacobian calls, then stopped on xtol with
  cost249.654 and optimality0.437718. Its success flag is REJECTED: native first
  sweep154.551, row projection137.019 and rolling-cone excess remain.
*1267: all8 MethodA regimes failed acceptance. MethodB made72 residual/36
  Jacobian calls, then stopped on xtol with cost4.50737 and optimality0.000993683.
  Its success flag is REJECTED: native first sweep22.1277, row projection6.10114,
  rolling-cone excess and a conservative momentum-roundoff check fail.

Total oracle work:689 SLSQP iterations,3096 objective calls,3114 constraint calls,
659 objective/659 constraint Jacobian calls;150 TRF residual/82 Jacobian calls.
Native validation used22 calls/4730 existing sweeps in total, never fed back as
solutions. One additional post-search replay independently checked the ordinary
witness. Measured search+validation wall times were about0.20s for these tiny
fixtures on this run, not a native performance or equal-budget claim.

At the failed MethodB points, normalized projection Jacobians have numerical
rank11/13 and11/18. The first has a nonzero singular value about8.3e-9 as well
as null directions; the second has several redundant directions. These are
post-search local diagnostics, not certificates that degeneracy uniquely causes
the failures. Merely shrinking a trust-region step satisfied xtol without
satisfying the contact equations. A generic mixed solve still needs reliable
normal/slip/rolling/twisting-boundary selection and dual-force redistribution;
we do not yet have an admissible transition reference to qualify it against.

Conclusion: ordinary control witness only;1266/1267 feasibility remains
INCONCLUSIVE. No nonexistence proof, native/runtime integration, new cache
heuristic or full-grasp fix follows. Original valid-cache exact-no-op control
passes. The frozen original candidate-admission boundary remains unchanged.
