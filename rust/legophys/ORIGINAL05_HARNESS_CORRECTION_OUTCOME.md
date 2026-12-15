# Original05 harness correction: BUILD/PURE PASS ONLY

Implementation `1966f5bece41325eb9a29dd4e39bfa43b4aee815`, directly atop
`ed8c9d95b6f3f0410e5b0cce58113051c8a590f9`. The original checkpoint-001 is
immutable. This correction was explicitly selected by the coordinator after
independent confirmation of the two source-only audit findings. It is NOT a
physical commission or solver/task repair.

## Exact actual results

- Locked release/python compile-only PASS, job
  `command-9050ae68-16be-4249-8cdb-fb67ff29e34f`.
- Prelisted exact `live_restore_pure_` filter: FIVE tests, no physical test;
  job `command-6daae9ef-993f-432c-9edd-124f751527cd`.
- Actual test/decoder job `command-2af4eb7e-2153-4801-a80a-ea12653a7a52`, exit0:
  **5 PURE tests PASS, 69 filtered, 2.92s**. This includes the original three
  schema/delta/ordinary captured-JSON tests and the two new orchestration tests.
- Exact compiled test executable:
  `rust/legophys/target/release/deps/legophys-20758c9fb57bc935`.
  SHA256 `69b15511172e776dd1d8f7273ad1cdcd330f143dcef51c6b8da72aa9eb0faae7`.
- Independent Python decoder PASS: all five prior ordinary-JSON World callback
  graphs, every typed field/bit, actual map order, every observation and actual
  observer ID reconstruct exactly. Geometry/order deltas and three-record log
  reconstruction PASS. View4,197,135B, order52,926B remain unchanged.
- Ignored test list checked only:20 ignored, including the still-UNCOMMISSIONED
  physical test. Source population now54 nonignored +20 ignored =74; the full
  ordinary54 and physical suite were NOT executed.
- ZERO native World constructions/deserializations/steps and physical calls.
  Physical invocation env vars, including the robot model variable, were
  explicitly removed for the PURE run. Inputs were checkpoint-001's existing
  ordinary JSON files, never native snapshot .bin inputs.

PURE output root:
`/mnt/dockyard/lego-robot-data/outputs/physics-target52-reliability/original05-live-restore-build-001/pure-hardening-001/`.
Independent decoder receipt is its sibling
`pure-hardening-001-independent-decoder.json`.

## What the actual new tests cover

`control-ordering-pure.json`: all five required fixtures pass. A-diff+IO-fail
retains BOTH at offset2 and stops with opaque callback counters[1,1,0];
B-diff+IO-fail retains both at[1,1,1]; equal+IO-fail stops[1,1,0] without invented
divergence; ordinary A-diff leaves B unadvanced; all-equal follows O/A/B order.
An injected telemetry unwind also retains the prior exact difference.

`terminal-recovery-pure.json`: all nine encode/capture success/returned-error/
ordinary-unwind combinations pass using the actual shared guarded-phase helper.
Capture is attempted despite encode failure; prior mismatch/run/telemetry errors
are retained by the actual recovery-summary builder; later callbacks and the
summary callback remain possible. Shared whole-case recovery continues to the
third case after the second callback unwinds. Summary returned-error and unwind
are caught. Deliberate panic-hook messages in the test log are expected injected
unwinds, caught successfully, NOT failed tests and NOT physical/native panics.

This validates opaque-byte/callback orchestration only. The prospective World
harness and its actual native serialization/capture/IO failure paths are compiled
and source-reviewed, not physically executed or universally qualified. No
abort/OOM/kill safety, actual IO success or IO atomicity claim.

## Source changes and retained limits

Only the harness module declaration, live_restore test harness, new
continuation_control helper/PURE fixtures, and owned documentation changed.
Native World/solver/serde physics types, Cargo/features, comparison serializer,
lossless delta/evidence writer, initial fixture and all solver flags unchanged.
The original strict two-map/single-observer exceptions, whole actual serialized
projection/public observations, exact once-only restores, staggered stopping,
12440-tick maximum and bounded8GiB/512MiB/inside1MiB evidence protocol remain.
Initial encode boundaries also compare before fallible public telemetry.
Terminal phases/cases are guarded independently; original mismatch and error
classifications remain alongside additive terminal/summary failures. A small
summary precedes terminal work; a guarded fallback follows a final-write failure.
No physical env or prospective command in the reproduction instructions grants
commission. The ignored physical test remains uninvoked and its output absent.

Original grasp-slip RED, old five-path RED/three BLOCKED, original04 collection,
opaque/unserialized/intrasweep limitations and uncalibrated force estimates are
unchanged. No runtime adoption, main/shared edits, push, wheel, dataset, renderer,
catalog or service change. Stop after checkpoint delivery for parent validation.

## Exact build/PURE reproduction (never a physical run)

From the owned worktree / source tip containing implementation1966f5b:

```bash
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml --no-run
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml live_restore_pure_ -- --list --include-ignored
mkdir /path/NEW-pure-output
env -u LEGOPHYS_LIVE_RESTORE_OUTPUT -u LEGOPHYS_LIVE_RESTORE_SOURCE \
 -u LEGOPHYS_LIVE_RESTORE_BINARY_SHA256 -u LEGOPHYS_TARGET52_ROBOT \
 LEGOPHYS_CONTINUATION_PURE_OUTPUT=/path/NEW-pure-output \
 LEGOPHYS_CONTINUATION_PURE_CAPTURE=/path/checkpoint-002/pure-json-inputs \
 cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml live_restore_pure_ -- --include-ignored --nocapture
python -B rust/legophys/decode_continuation_view.py --pure /path/NEW-pure-output \
 --capture /path/checkpoint-002/pure-json-inputs --output /path/NEW-independent-decoder.json
```

The `commands.md` pointer from generic validation guidance was absent/inapplicable;
repo AGENTS and memory index were reopened. Used existing Rust/cargo1.88.0,
Linux aarch64, CPython3.12.3, scoped locked Cargo procedure, no environment setup,
full-suite/precommit, GPU jobs or global changes.
