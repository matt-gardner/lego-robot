# Remaining target52 transition — original-law rolling root verified numerically

This extends experimental06 checkpoint643b229. **It does not enable another
production solver or change the delivered06 wheel.** Angular and projected-warm
experiments are Rust cfg(test)-ONLY, never runtime/teacher knobs. All previous
original04/current05/cold06 and same-state RED evidence remains preserved.

## Exact same-state capture and first isolation

A test-only observer captures lossless binary64 rows/body velocities/inertias/
arm dq before global, before local and after local at pick1280. No incoming
runtime snapshot, serialized World archive or foreign/native-version loading.
Both original05-bypass and06normal-block paths have EXACT equal prepared dq,
three rows and all101body numeric fields. The local island has no pile rows.
All matrices explicitly use column-major storage and native reference-mass/mm/s.

The three rows are one fixedjaw speculative normal and two movingjaw actual
linear/angular rows. The normal block reduces final native update norm from
4.02914313 to0.04619222, still far above unchanged1e-6. Isolated remaining
angular-map defect is0.04829; actual angular response condition is only1.177.
Both actual rows are rolling-saturated. They share bit-identical normals,
angular Jacobians and spin responses. The actual witness line is almost, but
not exactly, orthogonal to the common normal: n·axis=-0.00089312734.

One exact7-direction loaded/sticking solve per speculative+actual pair satisfies
its affine equations (~1e-11) but violates original rolling cones. A whole-patch
all-loaded/full-sticking conic oracle (Clarabel0.11.1, ONE mode/ONE invocation,
100iteration/30s bound,1e-10 numerical tolerance) reports PrimalInfeasible after6
iterations. The numerical dual is NOT a rigorous original-native/global friction
infeasibility certificate. It only rejects a naive forced-sticking shortcut.
A separate two-sign linear-sticking/rolling mode check is rank-deficient
(condition~1e16); those trial values are unqualified, not feasible/infeasible
native roots. No physics coefficient or cone was altered.

## Two producing-layer hypotheses tested and rejected

| Same exact05 prefix1280; remaining3720 ticks | Max slip mm | Result |
|---|---:|---|
|06normal block|0.132120441|RED|
|06normal + exact original per-row angular VI block|0.132124597|RED|
|06normal + current normal-only warm-cache projection|0.132133636|RED|

The angular solver solves the ORIGINAL fixed-load interval×rolling-disk VI via
finite axial active sets and a deterministic64-bisection disk secular root.
Two analytic tests pass (interior, rolling, twisting, both, invalid/zero load).
It is not enabled in production. Its full cold-from-start run passes0.072208mm,
but that is another earlier trajectory change, not the retained transition fix.

The warm projection retains only max(0,n·p)n in the CURRENT speculative normal
cone, never tangential/torque support. Free generalized velocity after removing
cached affine responses is invariant to8.67e-19. Its projected-cone/idempotence
unit test passes, but the same-state task remains RED. Prior failed04normal-only
cache studies remain independent and untouched. No cache disabling/reseeding,
force compensation, material/slop/timestep/grade or native sweep-ceiling change.

## Original-law root: bounded oracle and strict native first-sweep check

A finite-difference original projection-map root attempt from the measured06
postlocal state stops at its declared2000 residual-call ceiling: final raw
component defect0.02426198, REJECTED. Including finite-difference Jacobian calls
it evaluated the original map53430times; these are OFFLINE oracle calls, never
native dynamics sweeps or claimed equal-work performance.

An independently derived analytical generalized Jacobian matches central finite
differences with2.14e-9 relative error. With the SAME original postlocal start,
objective, coefficients, cones and2000-call/30s numerical bounds, the analytical
oracle converges after1867 residual/1463 Jacobian calls. Original per-row native
update-norm max is1.963e-12, below unchanged1e-6. No restart, threshold change,
associated normal-friction QP substitution or compliance term. Numerical trust-
region trial iterates are not simulated physical forces.

`pack_mixed_root_witness.py` packages this ALREADY computed result as lossless
binary64 input, without another search. The native regression rebuilds the exact
original row sweep from those numeric fields in a freshly compiled arm holder,
checks original cones and affine body+arm momentum reconstruction, disables
all experimental blocks, then invokes EXACTLY ONE original native sweep.
No extra sweeps repair a candidate. The original-native update norm is about
2.2e-12; affine reconstruction error7.36e-13 native velocity units and worst
cone excess9.1e-13 are floating roundoff. This is a genuine frozen ORIGINAL-law
root witness, not task/force/global uniqueness certification.

Importantly the accepted root still has body spin approximately
[-3.08625,7.60604,0.000156]rad/s, close to the observed surviving roll burst, NOT
zero spin. Thus merely forcing stiction/zero spin or loosening the slip gate
would change the original physical law. It does NOT prove the full-task slip is
inevitable or that the root is unique. The oracle is NOT injected into a World
or a trainer; it has not been used to claim a repaired transition or successful
task. A producing solver able to reach justified roots within unchanged budgets,
and a defended treatment of the contact-mode event, remain open.

## Reproduction

Use the separate exact numeric packet and root witness under
DATA/outputs/physics-target52-reliability/constraint-diagnosis-001. Set ROBOT to
original so101.xml with SHA256982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805.

```
LEGOPHYS_TARGET52_NUMERIC_DIR="$NEW_NUMERIC_DIR" LEGOPHYS_TARGET52_ROBOT="$ROBOT" \
 cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml \
 target52_same_transition_counterfactual -- --ignored --nocapture
# EXPECT EXIT101 / physical RED, retained.

python rust/legophys/solve_mixed_projection_root.py "$POST_LOCAL_PACKET" \
 --analytic-jacobian --output "$NEW_ORACLE_REPORT"
python rust/legophys/pack_mixed_root_witness.py --source "$POST_LOCAL_PACKET" \
 --root "$NEW_ORACLE_REPORT" --output "$NEW_WITNESS"
LEGOPHYS_TARGET52_ROOT_SOURCE="$POST_LOCAL_PACKET" \
 LEGOPHYS_TARGET52_ROOT_WITNESS="$NEW_WITNESS" LEGOPHYS_TARGET52_ROBOT="$ROBOT" \
 cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml \
 target52_original_root_one_native_sweep -- --ignored --nocapture
```

Offline oracle dependencies are NumPy2.2.6, SciPy1.18.1, Clarabel0.11.1. They are
not native/runtime dependencies. New candidate cfg(test) full cases are
`target52_angular_full_cold` (PASS), `target52_angular_same_transition` (RED),
`target52_projected_warm_same_transition` (RED). Do not erase or relabel them.

## Actual commanded-task evidence, separate claim

Final06native025ce56 off/on qualification: teacher163frames/32600ticks exact
new-native parity;128 ORIGINAL recorded posts exact, firstchanged25800; unchanged
original grader preserves pinch/hold physicalpass/fulltaskfalse. Real seed100
partial71frames/14200ticks off/on exact; qpos quaternion normalization changes
one initial component1.39e-17, so0/71 originalposts exact and difference timing
must not be attributed solely to the solver. Meaningful completed seed101VIEW
full60frame/12000tick tape has ALL60 original04posts EXACT and all12000new-native
off/on ticks exact. No new LM collection, image review or runtime adoption.

Data peer has no actual PLACE/release case proving a missing distance API;
therefore no speculative generic API is added. Current real GRASP/PUSH failures
remain teacher calibration/geometry versus engine unresolved, not misattributed.
Full generalized-arm/static/unpaired/physical-angular/hardware force validation,
Mac qualification and complete four-command reliability remain incomplete.
