# External reference v1 — pre-execution pins and commands

No dynamics baseline has run at this freeze. Original grasp-slip RED preserved.

- Numeric spec SHA256: `430806d18fe3afbae4ebb425b798b44ecb35d7b509dc215b8f5db2beaa22b6f7`.
- Freeze prose SHA256: `adeb9dbce5d0e7a9b2137c523f744ded03984daa635debcf14a798913f816307`.
- Python harness SHA256: `23fe136f8c644037126b31715b7f17f4d08e76d793458f769d246b12abe0ab3c`.
- Actual test executable (isolated target):
  `/workspace/lego-physics-reference-suite-v1/rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c`
  SHA256 `fa33155c5c1e20eb56d2d424fb7f1fd3120f7c43a4adadbf055e6c3971c75ace`.
- Base shared-core tip: `92d4c19733944b5d0629a5a4eb1c503aab3233be`.
- Canonical XML SHA256 `982c02c027ec0c62d3459d0a6eb00dfb7dc13a451992e72ce99addc71f209805`.
- Python `/workspace/lego-physics-reliability/.venv/bin/python`, existing Linux
  Python3.12.3; resolved executable SHA256
  `fe64b1ed12bf1c6b3fee2aa6ad1d77e57515b9771cdbc98cd97bf59272870dff`.
- MuJoCo3.17.0, libmujoco.so.3.17.0 SHA256
  `e2edd0204fb9229f75f332a4fcd1a32345bb9f90651dc0fddfa20ec0670db789`.
  Python __init__.py SHA256
  `24000c0b3c195f2bdb28a65420c2004b019a9bb6f6737e4caa1de798ffc064c5`;
  _functions aarch64 Linux extension SHA256
  `e062724f9a6a61bd43312c9d2362d472d9de5b547ce9f96b92217f2e1343be33`.
- NumPy2.2.6, SciPy1.18.1. No env install/sync/change, no rendering/GPU.

## Build and PURE (executed, zero dynamics)

Working directory `/workspace/lego-physics-reference-suite-v1`.

```
CARGO_TARGET_DIR=/workspace/lego-physics-reference-suite-v1/rust/legophys/target-reference-suite-v1 cargo test --locked --release --manifest-path rust/legophys/Cargo.toml --lib --no-run
CARGO_TARGET_DIR=/workspace/lego-physics-reference-suite-v1/rust/legophys/target-reference-suite-v1 cargo check --locked --release --manifest-path rust/legophys/Cargo.toml --lib
sha256sum rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c
LEGOPHYS_REFERENCE_SPEC=/workspace/lego-physics-reference-suite-v1/rust/legophys/REFERENCE_SUITE_V1_SPEC.json LEGOPHYS_REFERENCE_ROBOT_XML=/mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c --exact pile::reference_suite::reference_suite_pure_schema --nocapture
/workspace/lego-physics-reliability/.venv/bin/python rust/legophys/reference_suite_v1.py pure --spec rust/legophys/REFERENCE_SUITE_V1_SPEC.json
/workspace/lego-physics-reliability/.venv/bin/python rust/legophys/reference_suite_v1.py prepare --spec rust/legophys/REFERENCE_SUITE_V1_SPEC.json --out /mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/setup-002
```

All PASS. Rust PURE1 test with3 caught schema rejection cases; typed frozen robot
metadata guard also PASS. Python PURE includes unsuitable-reference + identical
Rust trajectory => NOT ASSESSABLE, never PASS. Six MJ models compile with checked
mass/COM/tensors and robot damping/armature/limits/frictionloss. Maximum compiled
full tensor error1.356e-19kgm²; mass/COM error0. Zero engine integration steps.
Setup001 was zero-step earlier XML; setup002 is final frozen geometry.
Initial compile found missing non-python test cfg for existing Robot::driven;
corrected before any test dynamics. Existing 48 test/4 non-test dead-code warnings.
Yolo commands.md absent/inapplicable; no full suite invoked.

## ONE planned paired baseline (only after freeze commit)

Reconcile owned jobs (none running) and rehash actual executable/spec first.
No shell loops/retries and no separate diagnostic dynamics.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /workspace/lego-physics-reliability/.venv/bin/python rust/legophys/reference_suite_v1.py run --spec rust/legophys/REFERENCE_SUITE_V1_SPEC.json --out /mnt/dockyard/lego-robot-data/outputs/physics-reference-suite-v1/baseline-001 --binary /workspace/lego-physics-reference-suite-v1/rust/legophys/target-reference-suite-v1/release/deps/legophys-310d4d1fdeeb943c --binary-sha256 fa33155c5c1e20eb56d2d424fb7f1fd3120f7c43a4adadbf055e6c3971c75ace --robot-xml /mnt/dockyard/lego-robot-data/lego-canonical/piles/assets/robot-model/so101.xml
```

Exclusive STARTED.json precedes native invocation. Native exact ignored test is
`pile::reference_suite::reference_suite_frozen_baseline --ignored --nocapture
--test-threads=1`. All six outcomes retained; unexpected error STOPPED, no retry.
Counts: Rust100+100+100+0+50+20=370; MJ100+100+100+200+50+20=570. No warmup.
Output path baseline001 is reserved for that one invocation, not a series.
The binary is NOT compatible with previously captured native World snapshots.
