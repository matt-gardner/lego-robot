# Frozen next method: audited rigid-contact geometry → finite LINEAR law modes

Status: basis derivation/method/cohort/work fixed BEFORE candidate execution.
Predecessor64PGS hybrid is preserved12/13/aggregateRED; do not retune its prefix
or quota. This distinct method eliminates the normalized-velocity chart's basin
singularity algebraically. No physical law/operator/geometry/material/tolerance
change, required-spin policy, old root seed, World integration or new wheel.

## 1. Audited ORIGINAL rigid-contact kinematics

For two actual contacts on the SAME moving link/body, with identical ORIGINAL
normal n and angular Jacobian A, define d=r_w-r_s from ORIGINAL COM-relative
world witness arms. Relative velocities are

    v_i = V_body + omega_body cross r_i - J_i*dq,
    omega = omega_body - A*dq.

The original rigid-link point identity is

    J_w-J_s = -[d]_cross A,
    v_w-v_s = omega cross d.

Audit this identity against ORIGINAL supplied matrices to binary64 operation-
scale roundoff. Do NOT overwrite J, points, normals, H/B or their response to
make it true. If it is meaningfully false, this reduction is not applicable.
Use the unchanged original operator in every force/velocity evaluation.

For the ALREADY EXISTING finite branch: both actual normals loaded; contact s
linearly sticks (v_s=0); contact w tangentially slides (n dot v_w=0); rolling
active; torsion sticks (n dot omega=0). These imply

    omega dot (d cross n)=0 and omega dot n=0,
    d_t = d - n*(n dot d),  e=d_t/||d_t||,
    omega = q*speed*e, speed>0, q in {-1,+1}.

This prescribes NO spin magnitude or policy. BOTH q signs must be solved and
checked against the ACTUALLY computed angular velocity. With d_n=n dot d,

    v_w = omega cross d = q*speed*d_n*(e cross n),
    rolling_direction(q)=q*e,
    sliding_direction(q)=sign(q*d_n)*(e cross n)/||e cross n||.

Thus the weak sliding AND rolling DIRECTIONS follow current original geometry
and an unknown finite sign, without dividing by tiny/reversing slip velocity.
Projection d_t is a mathematical basis elimination from torsion/normal equations,
NOT moving a contact point/normal or weakening geometry. Full d and ORIGINAL
H/J remain in all solved constraints. Keep its nonzero normal offset.

Reject/delegate exact/numerically unresolved d_t=0 or d_n=0 degeneracies, invalid
unit normals, failed point-Jacobian identities or singular algebra. Before any
candidate use |n dot n-1|<=64eps; require ||d_t|| and |d_n| greater than64eps||d||;
and audit the infinity-norm identity error against64eps*(||J_w||inf+||J_s||inf+
||[d]cross||inf||A||inf), with the exact-zero case handled without perturbation.
These are operation-scale roundoff/applicability checks, not physical geometry
shifts/tolerances. No invented perturbation, compliance or forced sign. Record
the bounds and actual errors; final ORIGINAL native checks dominate.

## 2. Original law parameterization reduces10 unknowns to6

Original Coulomb coefficient1, rolling radius.5mm and twisting radius5mm stay
exactly those in the native jaw rows. On each finite role/sign branch set

    p_spec = n_spec*L_spec,
    p_w = L_w*(n - sliding_direction),
    p_s = unconstrained world vector3,
    L_s = n dot p_s,  L_total=L_w+L_s,
    tau_total = n*zeta - .5*L_total*rolling_direction.

Unknown z=(L_spec,L_w,p_s.x,p_s.y,p_s.z,zeta), dimension6. This is an exact mode
law parameterization, not clipping arbitrary forces or changing the operator.
The original actual angular response is identical, so aggregate torque has the
exact Minkowski-sum interval/disk law. Restore per-row torque proportional to
ACTUAL positive normal loads; this preserves affine body+arm momentum and each
original angular cone/map. In floating point recompute loads from constructed
impulses and validate with original coefficients; no physical correction force.

Use current u and current cached impulses ONLY to form the exact original affine
free velocity u_free=u-B*p_current. This is algebraic elimination, NOT clearing
World caches or using a saved/root initializer. Any original converged point
remains a no-op before mode work. Numerical trial p is never applied to a World.

Compose each candidate response R_mode from ORIGINAL row responses:

* L_spec column: B_spec_linear*n_spec;
* L_w column: B_w_linear*(n-sliding_dir) + B_angular*(-.5*rolling_dir);
* p_s columns: B_s_linear + (B_angular*(-.5*rolling_dir))*n^T;
* zeta column: B_angular*n.

No mass/compliance regularization or operator symmetrization. For each candidate
solve the SIX ORIGINAL velocity equations

    n_spec dot v_spec + ORIGINAL approach_speed = 0,
    n dot v_w = 0,
    v_s = 0 (3 equations),
    n dot omega = 0.

With u=u_free+R_mode*z these are a6x6 LINEAR system. Column units are the square
roots of ORIGINAL positive self responses: speculative normal, weak normal,
three strong linear diagonals, aggregate-normal angular response. Normalize each
resulting equation row by its Euclidean coefficient norm. Full-pivot LU and
these invertible row/column unit scalings are numerical linear algebra only,
not a physical operator change. Do not repair rank/conditioning by adding
identity, dropping a constraint or changing force bounds. Reject zero/nonfinite
scales or failed LU. Original raw map/cones decide all accuracy acceptance.

## 3. Generic finite candidates and ORIGINAL acceptance

Eligibility is current physical structure only: one dynamic body, one normal-
only speculative row, two actual jaw rows sharing link/normal/angular response,
no coupled pile rows, original nonlegacy angular law and audited rigid identity.
No target/frame/tick, weak/strong row-ID, model instance or task-outcome selector.

Enumerate BOTH role assignments, ranked solely by current Coulomb utilization
(undefined zero-load ties use stable source order), and BOTH rolling signs.
Current rolling velocity may rank sign order, but BOTH signs are evaluated and
only the solved velocity/sign agreement can admit a branch. No requiredspin.
Record all four candidate outcomes/false modes. Choose FIRST original-law valid
candidate in this deterministic CURRENT-state order, never smallest slip/task
score. If multiple original roots exist, report that; no uniqueness claim.

Require positive solved loaded normals; actual rolling/sliding sign agrees with
candidate; strong tangent force and all twisting/rolling/Coulomb cones satisfy
ORIGINAL bounds; original full raw row-update map<=unchanged1e-6; affine body+arm
momentum and ONE ORIGINAL native first sweep<=1e-6. Actual original H/B/J/k/maps
remain authoritative even if basis identities have harmless floating roundoff.
No force/cone or state is altered to pass validation.

## 4. Work contract and complete falsifier cohort

Maximum256TOTAL charged block units, not PGS/equal-flop/performance equivalence:
initial original map/cones1; per-role original-operator/rigid-identity setup1;
per sign candidate matrix/equilibration assembly1+dense6x6pivoted solve1+
original-map/cone/sign validation1; final original map/affine check1; ONE actual
original native first sweep1. Four candidates ordinarily cost<=17units total,
with all component counts reported. Any extra numerical operation that is a
solver evaluation/factorization must be charged, not hidden.

Already-original roots stay no-ops. Ineligible single-contact/degenerate families
may use ORIGINAL PGS within only the remaining declared work, unchanged native
update stop and final original checks. Eligible but four-mode-rejected problems
stay RED—no second full solve or hidden256fallback. No prefix scan or iteration/
parameter tuning. All force candidates derive from current original coefficients,
never a frozen numerical root or analytic expected solution.

Use EXACT SAME six real/symmetry packets PLUS SAME seven analytic contacts from
response-scaled-001. Preserve all earlier failures/source. Verify false signs/
roles, permutation/rotation/no-op and body+arm affine/native checks. ANY case,
work, original-map/cone/momentum/native failure => AGGREGATE RED/no World/native
producing promotion/new wheel. Even all numeric cases passing does not prove
arbitrary contact families, force calibration or that correct rolling dynamics
must rescue the old .1mm reached-state slip. Parent/source adoption is separate.
