# Experimental 0.6 normal block — same-state transition still RED

**Not an adoption recommendation.** Active teacher/catalog/training runtimes are
not changed. No foreign snapshot input, MuJoCo dynamics fallback, solver-setting,
geometry/material/force/budget or grade relaxation. This branch is an explicit
new dynamics checkpoint (0.6.0, snapshot06), not observational noninterference.

## Recovered fixture and measured populations

`capture_target52.py`, run under exact diagnostic04 native
`ab3b145f69c9fd8806b05b5777126ee91a0875fdb42347ef11791a94ee0e1c40`,
replayed all5000 original public tick digests exactly, retaining the original
0.2390025382858535mm warm-history failure. It exports all100 body physical public
poses/velocities, six arm joint positions/velocities/frames, target52 and sampled
original controller diagnostics. It deliberately does NOT export caches.

`fixtures/target52-cold-initial.json` is a NEW cold-cache reconstruction, not an
exact continuation of the old warm trajectory. Tests reconstruct initial arm
frames to3.33e-16 and keep native primitive geometry and original paired
height/IK/bias-compensated PD semantics, dt2ms, 5000ticks. No reselection/reseed.

| Population / intervention | Lift mm | Max slip mm | Arm depth mm | Gates |
|---|---:|---:|---:|---|
| Original04 cold, same physical fixture |64.922866|0.032130364|0.029810932|PASS|
| Current05 cold, same physical fixture |65.149161|0.246357674|0.029609270|FAIL|
| Experimental06 cold from start |64.932767|0.012698547|0.029609270|PASS|
| Exact unchanged05 prefix1280ticks; block only for remaining3720 |65.050975|0.132120441|0.029609270|**FAIL**|

Gates remain lift>=60mm, slip<0.1mm, arm depth<0.05mm. The fourth row is the
predeclared stronger falsifier, not another target or retuned run. Its off-prefix
clone reproduces the old05 maximum slip exactly before enabling the candidate.
The clone is bincode serialization/deserialization within ONE exact new test
executable. No incoming original04/05 snapshot bytes are ever read. Bypass and
counters exist ONLY under Rust cfg(test), not Python/public/runtime APIs.

## Candidate mathematics and boundaries

At current05 pick1280 the fixed jaw loses its actual-contact warm row while two
opposite-jaw rows retain warm impulses. The unchanged local solve's last update
residual jumps7.9e-7 to4.02914. A large velocity/spin error reaches integration;
slip first fails at1281. The original paired zero-body-wrench squeeze direction
is ineligible for a speculative row, which has no admissible tangent.

The candidate solves the exact2x2 normal Signorini LCP for mixed
actual/speculative opposite-jaw rows. K includes body linear/angular and
articulated-arm cross responses. It enumerates the four normal active sets
without symmetrization, regularization/compliance or changing friction law.
Tangential/torque impulses remain fixed during the normal block; subsequent
original scalar rows enforce their original Coulomb/rolling/twisting bounds.
Singular/nonfinite blocks leave the existing scalar solver in place. Outer
24+256 sweep ceilings and1e-6 native update tolerance are unchanged, but each
sweep now performs extra block operations; no equal-work/performance claim.

Three analytic tests cover all normal active sets plus the soft squeeze mode,
singular/nonfinite rejection without regularization, and mixed-row exact affine
body+arm momentum, normal complementarity and converged no-op. Full cold run
performed366406 attempted/accepted block calls. Same-state suffix performed
59188/59188. Neither zero rejected blocks nor accounting closes the remaining
coupled normal/tangent/angular convergence gap.

The full-from-start pass legitimately changes the earlier trajectory. It does
NOT establish a repair of the already-reached transition: the fourth row stays
RED. No further parameter search, geometry workaround or threshold change was
used to make the experiment pass. Preserve this distinction in review.

## Reproduction

Use a new isolated Python3.12 environment; install the delivered wheel there,
never over a live worker. `ROBOT` is the original canonical so101.xml with SHA256
`982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805`
and its original sibling assets. `OUT` must be a NEW directory.

```sh
cargo test --locked --release --manifest-path rust/legophys/Cargo.toml
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml
LEGOPHYS_TARGET52_ROBOT="$ROBOT" cargo test --locked --release --features python \
  --manifest-path rust/legophys/Cargo.toml target52_cold_initial_qualification \
  -- --ignored --nocapture
# EXPECT EXIT101 / physical FAIL: retained same-state falsifier.
LEGOPHYS_TARGET52_ROBOT="$ROBOT" cargo test --locked --release --features python \
  --manifest-path rust/legophys/Cargo.toml target52_same_transition_counterfactual \
  -- --ignored --nocapture
PYTHONPATH=src "$PY" rust/legophys/qualify_normal_block.py \
  --teacher-root "$DATA/outputs/rust-demonstrations-v1/lm-camera-teacher-v1/attempt-004-rectangular-train" \
  --actual-root "$DATA/outputs/rust-lm-behavior-v2/seed-100" \
  --actual-decisions 12 --output "$OUT"
```

Original04 control source is delivered as a separate test-only branch/bundle,
never an engine adoption. Set LEGOPHYS_TARGET52_FIXTURE to the above numeric
fixture as well as LEGOPHYS_TARGET52_ROBOT, then run its ignored qualification.
Original warm-history failure artifacts are untouched under
`DATA/outputs/physics-grasp-target52-diagnosis` and `...-frozen`.

The existing163frame/32600tick teacher replay changes dynamics after25800;
128 original recorded poststates remain exact (NOT all163). All32600
new-native observer-off/on ticks match exactly. The unchanged existing grader
retains pinch/hold physicalpass but fulltaskfalse/unsupported lift unverified.
Actual v2 decisions1..12 are a partial real command tape, NOT completed useful
view/grasp/push/place collection qualification. Additional evidence/pins are in
the handoff receipt; exact-native pins are authoritative, not package/frame alone.

## Still not covered

The RED same-state transition, original warm-history target52 under current
semantics, general piles/grasps and complete real four-command populations;
full arm generalized/static/unpaired/bias/projection-child and physical angular
force coverage; calibrated/hardware force accuracy; Mac qualification. A model
impulse accounting identity is not a force sensor or force certification.
