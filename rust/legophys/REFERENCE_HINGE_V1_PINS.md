# Case4 hinge follow-up — pre-rerun pins and exact command

ZERO hinge/reference integration has occurred at this freeze. Original baseline,
spec/reference XML and bounds are unchanged. No other physical cases allocated.

Plan commit8f645e3e18375a30a1e780c3642332073ff06a18 preceded the core change and
fixed case4 parity bounds q5e-5rad,dq5e-4rad/s. Existing MJ analytical bounds
q.005rad,dq.02rad/s,relativeenergy.02 and all case4 properties remain unchanged.
Plan SHA256d3cc8ae62e0156c369372b7e568d66d4d59aa754a187180b3c8f4c1ffb58452f.
Numeric original specSHA430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7.
Original freeze before first baseline remainsd20daad3d531eb94435ad1f2adf036817b7a3cb2.

## Exact N6 preservation proof BEFORE any rerun

PURE existing robot fixtures:51 original case5 recorded q/dq states + original
canonical Arm.check_dynamics fixture,52 total. ZERO Robot/World construction,
contacts or trajectory integration. Old/new M,bias,inverseM,motor,kick,drift
and input values exported as108 f64 hex fields per fixture=5616 fields total.

Artifacts under `/mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/hinge-001-build/`:
- `n6-before.json` and `n6-after.json`: byte-identical by cmp, BOTH SHA256
  `5c1699d990ec91bcceca139b1d587e1b7a3ab6f685d022b287cb9a1a4f6b756f`.
- Actual old-core executable26b6caa0f0fa9d6c2f3cd75b7546d5ddd60e9b0d09ec81f64c86dae627aaa15f
  preserved as `native-before` with source-before.tar.gz at plan8f645e3.
- Actual final shared N1/N6 executable SHA256
  `05e661bf18fec2455e83c1af4f3e2c3333dde229c655cd95284e1b68d98c990a`.
- After PURE additionally checks shared actual kick equals original expression
  bit-for-bit, and shared actual drift equals original for shift0,-0,+/-.001
  at all312 coordinate inputs. N6 M/bias unchanged52/52; no algebra-only waiver.
- Commands: exact ignored PURE test
  `arm::dynamics::reference_hinge_n6::reference_hinge_n6_packet`, environment
  HINGE_ROBOT_XML=canonical pinned so101.xml, HINGE_N6_STATES=original baseline
  rust-states.jsonl, HINGE_N6_OUTPUT=exclusive before/after packet paths.
  Before/after jobIDs command-f6da9b49-23bd-4469-a15a-f11d168dda3e and
  command-d6c3e457-ec55-465b-8a5d-21cf0d958f1a, both exit0.

This proves exact preservation on the declared existing fixtures, not a universal
float-domain equivalence theorem or a new physical case5 result. No original
captured World snapshot is loaded by either binary.

## Build and static checks (all zero engine integration)

Working directory `/workspace/lego-physics-reference-hinge-v1`.
Own target `/workspace/lego-physics-reference-hinge-v1/rust/legophys/target-reference-hinge-v1`.
Scoped locked release `cargo test --manifest-path rust/legophys/Cargo.toml --lib
--no-run` and scoped `cargo check --lib` PASS. Existing48test/4non-test dead-code
warnings; no compile/runtime error. commands.md absent/Yolo inapplicable; no full
suite/precommit/environment installation or global configuration changes.

Exact nonignored PURE test
`arm::revolute::tests::pure_revolute_mass_gravity_fulltensor_and_validation`
PASS: static one-hinge physical mass/gravity, fulltensor accepted and10 malformed/
nonfinite/state/axis/tensor/armature/damping negatives rejected. No joint.step
called by PURE. Final binary SHA checked before PURE execution. Shared core,
original Robot calls and one-coordinate public API all compile in non-test lib.

`reference_hinge_v1.py prepare` PASS: compiled original case4 fixture properties,
exact frozen XML equality, version/library/spec and parity-bound setup; ZERO
forward calls/integration. Existing Linux Python/MJ package from original pins,
no install/environment change/render/GPU. New runnerSHA
`d9731bf29ee29ecece8880cc97a58c9ad394a60ad6af3776fa27947ee72966c6`.
Original reference driver remains byte-identical to original checkpoint.

## ONE planned case4-only paired rerun (after implementation freeze commit)

Reconcile owned jobs (none running), then actual executable/spec rehash.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/lego-physics-reliability/.venv/bin/python rust/legophys/reference_hinge_v1.py run --out /mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/hinge-001-run --binary /workspace/lego-physics-reference-hinge-v1/rust/legophys/target-reference-hinge-v1/release/deps/legophys-310d4d1fdeeb943c --binary-sha256 05e661bf18fec2455e83c1af4f3e2c3333dde229c655cd95284e1b68d98c990a
```

Exclusive STARTED before native exact ignored test
`arm::revolute::tests::reference_hinge_frozen_case4`, then original unchanged
MJ case4 function. Exactly200 native +200 MJ steps,201 observations each,
timestep.002s,time.4s,0other-case steps/warmup/retry. Analytical/reference
adequacy and Rust parity remain separately reported. Unexpected error STOPPED,
preservepartial,no automaticretry. Behavioral failure remainsFAIL. Then STOP.
