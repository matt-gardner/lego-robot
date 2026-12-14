# Frozen mixed-contact block prototype

This is a numerical derivation/prototype, not a production solver change or a
new quality knob. The original snapshots, cache experiment and published 0.5
remain separate. Compare against original lossless numeric fixtures 1265–1267.

## Existing admissible law

For each retained row, let `n` be its unit normal, `j` its world linear impulse,
`tau` its world angular impulse, and `v,w` the relative contact linear/angular
velocities. Native units are reference mass, millimetres and seconds.

* `lambda = n.j >= 0`, `s = n.v + approach >= 0`, `lambda*s = 0`.
* Actual contact: `||j_t|| <= lambda` (unchanged mu=1), with the existing
  maximum-dissipation sticking/sliding rule. Speculative contact: `j_t = 0`.
* Actual jaw rows: rolling `||tau_t|| <= 0.5*lambda` and twisting
  `|n.tau| <= 5*lambda`, with existing sticking/sliding angular law.
  Speculative rows carry no angular impulse.

A generic quadratic minimization over a friction cone would couple its normal
stationarity to friction and can introduce dilatancy. That would not by itself
preserve the existing Signorini/Coulomb law. It is not the proposed replacement.

## A justified first branch: coupled sticking solve

Collect generalized velocities `u = [body COM v, body w, arm dq]` and retained
admissible impulse coordinates `p`. Use one normal coordinate for a speculative
row; actual jaw rows also have two tangent and three angular coordinates.
Choose an orthonormal local basis but do not change any direction/cone/radius.

The captured Jacobians and response matrices define exactly

```
u(p) = u_free + Y p
c(p) = G u(p) + a
K = G Y
```

where `a` contains existing speculative approach speeds in normal coordinates.
`Y` applies the actual body mass/inertia and arm inverse-mass responses. No
surrogate inertia, timestep, damping or friction parameter is introduced.

For an assumed loaded/sticking set A, solve the coupled equalities

```
K_AA delta = -(G_A u_current + a_A)
p_new,A = p_current,A + delta
```

with excluded impulse coordinates fixed to zero. Use diagonal normalization and
a minimum-change pseudoinverse for redundant equations; do not add compliance or
regularization. This is one small dense linear block calculation, not more
physical iterations of the original scalar sweep. Its arithmetic/work count
must be reported rather than hidden behind an unchanged outer-loop count.

The branch is valid ONLY if the resulting normal multipliers, inactive normal
slacks, friction cones and rolling/twisting bounds are all feasible. Then all
actual-contact relative tangent/angular velocities vanish, and the original
sticking law holds. Feasibility must be checked after the coupled update, not
assumed from a smaller velocity residual. If a cone is violated, this first
prototype is incomplete; silently clipping impulses would break the coupled
equalities and is not a successful solver.

A complete mixed solver would need a mathematically correct active-set or
semismooth treatment of sliding/cone boundaries and unilateral activation,
while preserving the same fixed points. That is not implied by success of this
sticking branch on a few fixtures.

## Cone-aware projection root, not a cone-QP replacement

The second standalone prototype solves `F(p)=p-P(p)=0`, where P uses the exact
existing normal update, tangent-ball projection and rolling/twisting projections.
At a zero, its normal condition remains independent of cone normal stationarity;
it therefore does not replace Coulomb contact by an associated/dilatant cone-QP.
The angular projection includes its own row's linear impulse change. Cross-row
coupling enters through the complete captured K, not additional scalar sweeps.

For a ball projection outside its radius, with `e=x/||x||`,

```
d proj(x,r) = (r/||x||) (I-ee^T) dx + e dr
```

Inside, the derivative is identity. The normal max and twist clipping use their
piecewise derivatives. This supplies an analytic generalized Jacobian; no
finite-difference Jacobian is used to solve. Independent directional differences
check the implementation away from seams. Redundant equations use a normalized
minimum-norm dense Newton solve with Armijo residual-merit globalization. The
line search changes only a mathematical trial iterate, not physical damping,
compliance, friction or the actual constraints. All dense solves, map evaluations
and backtracks are counted. The prototype stops against the original1e-6 native
update criterion with at most256 Newton updates; this is NOT a claim of equal
work to256 scalar sweeps. The original native sweep separately checks the
candidate's first residual, including its paired-coordinate update: row-wise
projection residuals alone are not assumed to certify that full operator. Its
later validation output never repairs the candidate or supplies a hidden extra
solution budget.

An already valid original cache is an exact no-op: no dense update and the
original lossless packet is returned unchanged. This control is tested using
original step1265's converged end-state.

## Observed prototype results (not engine qualification)

* The first all-sticking block reduces velocity equalities to about1e-11 native
  units but violates original cones; step1267 also demands negative normal
  multipliers. It is rejected, not silently clipped into an apparent pass.
* The cone-aware root prototype resolves the ordinary1265 control in one dense
  update. Original-native first sweep residual is7.2767e-8, below unchanged1e-6;
  cone excesses are at roundoff scale. This is not a transition/full-task pass.
* Original1266 exhausts256 dense updates and1544 map evaluations; candidate
  residual/native first sweep are about0.037247, still above1e-6. A separate
  native validation then also exhausts its256 ceiling; that later output is
  never used as the candidate. Some cone excess remains.
* Original1267 stalls its merit line search after9 dense updates/200 map
  evaluations. Native first sweep residual13.0973 still fails badly.
* Analytic-derivative directional errors for1265/66/67 are about
  5.63e-9/1.52e-8/3.67e-9 relative. Momentum response closes at floating roundoff.

Thus neither prototype resolves the mixed transition fixtures. No integration,
new engine quality knob or grasp-fix claim follows. Failure to find a root also
does not prove nonexistence of a valid contact solution or uniquely identify a
producer bug; feasibility and nonlinear convergence need further analysis.

## Falsifiers and boundaries

1. First require lossless original native replay and unchanged ordinary tick
   evidence. Otherwise the problem being solved may not be the original one.
2. If a proposed block gives smaller velocity residual but violates any original
   cone, normal complementarity or momentum response, it does not solve the law.
3. If only a changed cache history/target or additional iteration budget makes
   it pass, it is not the requested explanation or fix.
4. Even an admissible solution of these frozen rows is not a full grasp fix:
   contact candidate admission originally used sequential warm-start velocities;
   geometry, integration/projection, complete target-52 gate and other scenes
   still require independent qualification before engine integration.

The standalone prototype reports residuals, cone excesses, impulse changes,
momentum-response consistency, active-set assumptions and dense-solve work.
No native engine method uses it.
