# Dry-friction comparison — pre-execution pins (#261)

ZERO new engine trajectory steps have run at this freeze. Original grasp-slip
RED preserved. Contact/friction interaction is explicitly out of scope.

## Prior law, implementation and physical inputs

- Exact law/spec BEFORE code: c60d63ec606d09a606c8da912e749235dc550ad0;
  REFERENCE_DRY_FRICTION_V1_LAW.md SHA256
  5274fddefacf9f1de202b6c9578781d6004193ac7120773070d8daa924114d2f.
- Implementation/native adapter/metric JSON commit
  b8bd7d27f1b2a0babeeb794015fb4063fe3c057c preceded this comparison-driver freeze.
- Numeric sidecar SHA256ece2bd1929ee6bfd830ba02da6c50b9ef77a7d9a3346de377d2c858a1ea46374.
- Original full-properties spec unchanged, SHA256
  430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7.
- Canonical XML unchanged, SHA256
  982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805.
- Three slots: holdq.3,slipq.6,originalarmq/u; F.052Nm; h.002s;
  exact200+200+50=450steps per engine, initial+all450 integrated observations,
  no warmup, off-ledger prefix, post-terminal step, other case or retry.
- ALL prior parity bounds unchanged; analytical soft-reference adequacy gates
  predeclared in law+sidecar (including quarter-budget soft-creep/one-step gates).
  MJ regularization defaults(.02,1)/(.9,.95,.001,.5,2) unchanged. Dry friction
  is passive outside motor clamp, not a velocity sign subtraction or contact mu.

## Actual binary and isolated target

Worktree /workspace/lego-physics-reference-dry-friction-v1, branch
physics/reference-dry-friction-v1, base921695f6180480f61e8cebc6f2071333dec8507a.
CARGO_TARGET_DIR=/workspace/lego-physics-reference-dry-friction-v1/rust/legophys/target-reference-dry-friction-v1.
Final actual executable:
`rust/legophys/target-reference-dry-friction-v1/release/deps/legophys-310d4d1fdeeb943c`
SHA256**ca63d8561e191e0730c890fcb51b3ae3f875a11f25e1ef692c0376e70a919169**.
Hash checked before PURE execution; recheck before ONE trajectory invocation.
Do not load ANY prior native World snapshot into it. These JSON/hex records are
ordinary comparison sidecars, not snapshots. No World snapshot used here.

## Executed zero-trajectory validation

Scoped locked release --lib build (--no-run) and non-test cargo check PASS.
No full suite/Yolo commands.md (absent/inapplicable), no environment sync/install.
Existing48test warnings and5 non-test warnings (includes unused returned friction
diagnostics outside tests). Initial full-adapter compile found test observer
visibility too narrow; corrected pub(crate) under cfg(test) BEFORE any dynamics.
No execution-error retry of physical tests occurred.

PURE friction3 PASS: below/at threshold, +/- slip, rest demand balancing,
existing-rate deceleration/no reversal, full-mass2DOF coupling (not independent
clipping), mixed0F, zero-F exact passthrough, bad force/dt rejection/state preserved.
Existing N1 static mass/gravity/tensor PURE PASS. Legacy frozen-schema PURE PASS
with3expected caught negatives and explicit test-only ZERO-friction fixture
selection (canonical default is NOT silently stripped in new friction cases).

N6 guard: same52 existing robot fixtures/5616f64/359424bits as prior before-core
packet, including actual new shared kick with F0, unchanged original motor and
drift expressions. `n6-zero-friction-final.json` is BYTE IDENTICAL bycmp to prior
pre-refactor packet, SHA256
5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f.
The canonical loader also asserts.052 in PURE. No Robot/World construction or
trajectory integration during this arithmetic export. This is exact preservation
on declared fixtures, not a whole floating-domain theorem.

Python independent-law PURE PASS (scalar threshold/sign/hold and coupled SPD
case), ZERO engine integration. Three MJ models compile with checked complete
mass/COM/tensor/damping/armature/limits/frictionloss+solref/solimp. ZERO forward
calls or integration in prepare. Diagnostic enum/view presence checked atzero
steps. Original geometry/inertials/unit/actuation setup retained, with only
predeclared friction and slip q0 changes. Source driverSHA256
5c36174ed49b6426cf93492e84f46eb68e2b9f398766b55e9025846ceaf0724a.

## Versions and reference separation

Existing /workspace/lego-physics-reliability/.venv/bin/python (Linux3.12.3),
NumPy2.2.6,SciPy1.18.1,MuJoCo3.17.0. No install or renderer/GPU.
Python executable SHAfe64b1ed12bf1c6b3fee2aa6ad1d77e57515b9771cdbc98cd97bf59272870dff;
libmujoco.so.3.17.0 SHAe2edd0204fb9229f75f332a4fcd1a32345bb9f90651dc0fddfa20ec0670db789.
Full package pins in zero-step setup receipt and later STARTED receipt.
MuJoCo finite soft-friction regularization may be UNSUITABLE for ideal rigid
stick/slip despite correct force bounds. It is not automatically reference truth;
unsuitable -> Rust NOT ASSESSABLE, never failure or pass. No forcing a result by
hardening defaults, relaxing bounds or treating motor/friction torque as hardware.

## ONE planned execution (after final harness commit)

Reconcile owned jobs (none running), then actual binary/spec/law rehash.
Working directory /workspace/lego-physics-reference-dry-friction-v1:

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/lego-physics-reliability/.venv/bin/python rust/legophys/reference_dry_friction_v1.py run --out /mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/dry-friction-001-run --binary /workspace/lego-physics-reference-dry-friction-v1/rust/legophys/target-reference-dry-friction-v1/release/deps/legophys-310d4d1fdeeb943c --binary-sha256 ca63d8561e191e0730c890fcb51b3ae3f875a11f25e1ef692c0376e70a919169
```

Exclusive STARTED precedes actual native invocation, exact ignored test
`pile::reference_dry_friction::reference_dry_friction_paired`, one invocation
for all3slots; then one MJ trajectory per declaredslot. All outcomes retained.
Unexpected runtime/instrumentation error ->STOPPED/preservepartial/NO retry.
Full measured report+new immutable checkpoint+STOP for coordinator selection.
No contact/grasp changes, main push, runtime adoption or collection/training.
