# Frozen next phase: response-scaled ORIGINAL complementarity trust-region solve

Status: algebra/method/cohort/work contract fixed BEFORE running the new solver.
This is root-search mathematics only, initially an OFFLINE oracle. No native
producing solver, World integration, physical regularization or new wheel.
Predecessors, all six failures, and current runtime643b229 remain unchanged.

## 1. Original variables, equations and inequalities

For frozen native rows let p contain exactly their ORIGINAL admissible impulse
coordinates: speculative row normal1, each actual row world-linear3+torque3.
Retain ALL coordinates/rows, including redundant force directions. Current-state
initialization is the captured current p and current body/arm velocity u.

Each original response B_i maps its row impulse to body COM velocity/spin and
negative articulated-arm dq change. H_i maps generalized velocity to the row's
relative contact linear/angular velocity. The exact frozen affine model is

    u(p) = u_current + B (p - p_current),  A = H B.

The root function F(p) is the UNCHANGED native row projection UPDATE, not an
associated normal/friction QP or a forced active chart:

* normal: max(0, old_load - (normal_velocity + ORIGINAL approach_speed)/kn);
* tangent: original post-normal trial and Coulomb disk projection;
* angular: original relative spin AFTER that row's linear update, original
  independent twisting interval and rolling disk, ORIGINAL load bounds.

A zero satisfies original normal complementarity and friction/torque inequalities.
Negative/anti-dissipative chart minima cannot be zeros merely because a different
chart has small residual. Numerical trial p can be infeasible, but inequalities
are present in EVERY F evaluation via the original max/clamp/cap operations.
No trial impulse is applied to a World. Original row F and its analytical
piecewise/generalized Jacobian J_F are never replaced, symmetrized or softened.

Collapsed cones require an explicit derivative: in a strictly inactive normal
branch next_load=0, next linear and torque impulses are identically zero, so the
row update Jacobian is -I. Choosing an interior-disk derivative at zero radius is
not correct in this branch. Generic separating-contact derivative controls must
verify this BEFORE root qualification. This corrects oracle differentiation,
not native physics/operator/law.

## 2. Response-energy coordinate and merit scaling

D=diag(sqrt(A_ii)); positive finite diagonal is required. Form C=D^-1 A D^-1.
Use eigendecomposition of (C+C^T)/2 ONLY to select an invertible numerical basis.
Actual evaluations retain ORIGINAL A/B/H/F/J_F, including floating asymmetry.
Record reciprocity error, every eigenvalue and rank label.

Let C_sym=Q diag(lambda) Q^T. Define the numerical backward-error scale

    tau = 64 * n * binary64_epsilon * max(1, ||C_sym||_2).
    eta_j = 1/sqrt(lambda_j) when lambda_j > tau, otherwise 1.

A significantly negative eigenvalue (<-tau) is a FAILED response invariant,
not silently repaired. ALL n eigenvectors/coordinates remain: no truncated
force modes, zeroed impulses or replaced physical stiffness. Setting eta=1 in
a numerically null direction is a coordinate unit choice, NOT adding identity
to the physical response. No A+epsilon*I or physical compliance appears.

Use the invertible unknown and residual transforms

    p = T y,  T = D^-1 Q diag(eta),
    r(y) = W F(T y),  W = diag(eta) Q^T D,
    J_r = W J_F(T y) T.

The merit is phi=0.5*||r||^2. Since T,W are invertible, r=0 iff ORIGINAL F=0.
The physical operator/laws/zero set are unchanged. In a retained positive-response
mode, y_j=sqrt(lambda_j)*(Q^T D p)_j is an impulse-energy coordinate. For the
idealized sticking/Jacobi normal derivative J_F=-D^-2 A, congruence gives
W J_F T=-I on those response modes. This motivates scaling the stiff/soft
response directions instead of merely adjusting a line-search constant. This
identity is an explanatory idealization, NOT a claim the actual nonassociated
friction Jacobian equals that linear derivative or is symmetric.

Numerically null force coordinates retain ordinary dimensionless D scaling.
Their friction/inequality equations remain in F; no root uniqueness is assumed.
Final ORIGINAL raw/cone/native checks decide acceptance even if scaled merit is
small. Rank classification changes only scaling, never deletes a coordinate.

## 3. Fixed safeguarded/globalized method

SciPy1.18.1 dense trust-region-reflective least_squares, exact dense subproblem,
analytical J_r, x_scale=1 in the declared response coordinates. Use library
trust-region safeguards/default acceptance rules, NOT a line-search parameter
sweep. Numerical xtol/ftol/gtol1e-14 are oracle precision; they cannot relax the
unchanged native1e-6 update criterion. A low cost/success flag is not acceptance.

A trust-region step may internally regularize its NUMERICAL trial linear solve
to bound dy. This is not a term in A, F, a physical force, damping or compliance.
Only a final original-law root may ever become a future producing-layer update;
this offline phase never injects even a valid root into a World/trainer.

Current p_current is the ONLY start. No old root seeds, target/tick/model-instance
selector, outcome-driven mode choice, restart, parameter grid or increased bound.
The full original projected complementarity map handles its own inequality
branches, rather than trying a physically false fixed sliding/sticking chart.

## 4. Work accounting frozen before execution

Per case: maximum256 charged algebraic block work units, NOT256 PGS sweeps or an
equal-time/work claim. Explicitly charge:

* one original input-map/cone check;
* at most one dense response-basis factorization;
* EVERY search residual evaluation and EVERY analytical Jacobian evaluation,
  plus every candidate predicted ORIGINAL sequential-sweep validation;
* one final original-map/cone validation and one ACTUAL ORIGINAL native first
  sweep verification (the latter run independently, never used to repair p).

Reserve the final two units. Search callbacks share at most252 units after input
check/factorization. If the bound is exhausted, retain the best measured point as
REJECTED unless already qualified, with no restart or hidden256fallback. If an
input is already an exact original root, preserve it as a no-op; skip factorization
and optimization but still perform the independent native validation.

Candidate stop may occur when ORIGINAL raw per-row update norm<=1e-6, cones are
admissible to explicitly reported binary64 roundoff and a predicted ONE original
sequential sweep<=1e-6. That predicted sweep is charged and never fed back as a
new iterate/repair. Actual native ONE-sweep must independently confirm. A rejected
candidate does not advance physics and cannot be relabeled successful from merit.

Analytical-Jacobian finite-difference unit verification is a separate declared
math-control population, not root-search work; report its evaluations separately.
No throughput/equal-budget comparison follows from this block accounting.

## 5. Frozen qualification population

Use EXACT same six packets, not newly selected easier starts:

1. controls-001/original-source.json (measured06 postlocal),
2. controls-001/permuted_all_rows-source.json,
3. controls-001/rotated_world-source.json,
4. controls-001/symmetric_noop-source.json,
5. constraint-diagnosis-001/baseline-1280-pre_local.json,
6. constraint-diagnosis-001/normal_block-1280-pre_local.json.

Add generic analytic native-row contact controls, static arm row response, unit
body inverse mass/inertia, no target IDs or image/controller outcomes:

* loaded normal: initial v=-z, p=0; verify p=z, terminal v=0;
* separating cached: free v=+z, old p=.3z/current v=1.3z; verify unload to0;
* Coulomb sliding: initial v=(2,0,-1), p=0; verify p=(-1,0,1), v=(1,0,0);
* angular sticking: initial v=-z, omega=(.1,.2,.3), zero impulse; verify normal
  load1 and torque=-omega inside original .5rolling/5twisting bounds;
* rolling+twisting saturated: v=-z, omega=(2,0,10), zero impulse; verify load1,
  torque=(-.5,0,-5), spin=(1.5,0,5), with original dissipation signs;
* speculative normal: gap.006mm/approach3mm/s, initial v=-4z, zero impulse;
  verify normal impulse1 and v=-3z, no tangent/torque support;
* off-centre sticking: arm=x, initial v=-z, omega=+y, zero impulse; verify
  p=z/torque0 yields body v=omega=0 through exact affine moment response.

Analytic expected roots are VERIFICATION ONLY, never solver initial conditions.
Generate the original H/B/k from these declared masses/arms, and use current-state
zero/cached starts as specified. These are frozen constraint-law unit controls,
not a fabricated physical dataset/hardware/collision-geometry qualification.

## 6. Invariants and falsifier

For EVERY case record preprocessing/search/Jacobian/validation counts, raw and
scaled residuals, numerical basis errors, original normal/friction/rolling/
twisting cones, affine body+arm momentum reconstruction and ONE actual ORIGINAL
native first-sweep norm. Preserve full row permutation/world-rotation/no-op
controls; no forced spin/uniqueness/inevitability inference.

ANY same-six or analytic contact failure of256bound, original map/cones, affine
momentum or actual original native fixedpoint => AGGREGATE RED. No World
integration, producing-layer promotion, new runtime wheel, gate waiver or
attempt to rescue a candidate with extra sweeps. Preserve the predecessor
failure population and this fixed plan/results/source before choosing another
mathematically justified phase. If the original model needs a meaningful law
choice, report alternatives/evidence to parent, not a cheap parameter fix.
