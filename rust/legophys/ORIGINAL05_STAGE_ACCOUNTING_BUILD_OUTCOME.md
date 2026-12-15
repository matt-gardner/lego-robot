# Passive stage accounting — BUILD/PURE PASS ONLY, ZERO World calls

Exact base e11dc54ea6bf4c8cbca2448154a6e9cd8b05adca. Plan frozen BEFORE
implementation in d05041aa5ad3e62aa23c96284d58646ba575876c, SHA256
72ba027f3e2343e7883aa2c2eb1ab3129fdf8a8e4ad89613e3c9933fec5a31d8.
Implementation19e2e95720b3c4d995e4725635c6c906e41602c8; final PURE extension
9beec81cf518bc5e6accc4bea48e36e332f7b17e adds actual ordinary control-sidecar
reader coverage, NOT a physical run.

Final exact compiled test binary:
`rust/legophys/target/release/deps/legophys-20758c9fb57bc935`
SHA256 `6b717b329b9ad7bd8460c2a4cf4841123aef0c823626565af068fabbe07cfe63`.
No code push, wheel, runtime adoption or collection/service change.

## Actual executed results, not future physical claims

Final job command-cb8e0dd9-e8a6-47cf-b9cd-0a46622f9c41, exit0:

- Locked release/python compile-only PASS (4.84s).
- Prelisted exact `stage_accounting_pure_`: FOUR PURE tests, including one
  explicitly ignored/data-dependent ordinary sidecar fixture, no physical test.
- Actual4PASS/75filtered,0.02s.
- Independent standard-library stage decoder PASS:86 opaque-vector/callback
  events, both synthetic ticks, six actual fixture solve calls/counts with
 24/256 example limits and warm flags; all86 negative-zero rawbits preserved.
- Prelisted unchanged `live_restore_pure_`: FIVE PURE tests, no physical test.
- Actual5PASS/74filtered,3.30s. All24 original strict whitelist/observation
  fixtures, delta/resource controls and five existing ordinary JSON graph replays
  remain PASS. Independent decoder all5 full graphs/actual map orders/IDs and
  geometry/order/three-record deltas PASS.
- All deliberately injected serializer/writer/callback/terminal panic-hook
  messages are expected CAUGHT unwinds, not failed tests or native physics panics.

Earlier non-test `cargo check --locked --release --features python` PASS6.35s
and scoped compile/prelists are preserved in command-71e77666-329c-4cd2-a95a-cc2dd83b0b75.
First compile-only command-3ae7e926-eb5e-43d1-90db-cda6c783455d passed with two
unused BodySample warnings; unused DTO removed before final compile (clean).
All earlier successful PURE iterations retained, not overwritten. No failed
native/World run or hidden retry in this allocation.

Additional independent ordinary-data protocol job
command-26e7c9cc-8bb6-4830-9604-8a62387bd6e7 PASS:

- Rust bounded Baseline reader first3 physical001 ordinary common-view frames
  match Python byte-for-byte,4197135/4194823/4194895B. Exact first3 delta records
  copied as7,220,776B PURE input, never a native snapshot or World instance.
- Corrupted terminal bit + IO failure independently rejected for each of those
 3 replayed frames. This tests reader/comparison plumbing, NOT matching a newly
  constructed O. A fresh O has NOT been made in this new build.
- Independent Python malformed-stage audit10/10 reject (bad magic/sequence/
  truncation/duplicate/incomplete/enum-index/envelope-type/payload cap). Receipt
 8b636c63d43e6e2cdc35d635e335d57b401a6c13c4fe431102094a532cd7b604.
  The final opaque stage fixture is byte-identical to the audited fixture;
  verified by the final independent prefix checker.
- Existing ignored tests LISTED ONLY:22, including UNCOMMISSIONED new stage test.
  Total current population57 nonignored+22ignored=79; full57 ordinary/physical
  suite NOT executed.

PURE stage detail:4 phase-path positives,44 removed/repeated/missing/out-of-order/
invalid early-return negatives; optional local/global split paths; required six
joint integration events; solve/sweep/repair pairs and tick order/count. Six
writer/serializer/event/output-cap error/unwind fixtures, plus actual payload
bound rejection before output, callback-unwind sticky status, disabled callback
counter0/no writes, unchanged opaque vector bits, vector-delta closure/tamper,
baseline expansion/shrink/3-record cap and4 malformed baseline records.

## Scope and limitations

**ZERO native World constructors/deserializations/steps, actual physics/root/
projection/factory/solver calls in current build/PURE allocation.** Test names
and synthetic step counters1280/1281 are opaque data, not physical evolution.
No native .bin inputs read or loaded. Existing captured JSON and comparison
sidecars are ordinary data. New future physical test remains ignored/uninvoked.
No physical env supplied; command explicitly removes physical output/source/
binary/model vars before tests. Prior physical001 remains historical evidence,
not execution of this new stage harness.

New hooks are cfg(test,python), defaultOFF, separate from observer/World types.
No native World/Body/Row/Robot/Contact serde fields or implementations changed;
new Passive DTOs borrow originals. No extra physics queries, sweeps, update order,
24+256 budget/tolerance, geometry/model/material/friction/threshold/motor changes.
Existing sqrt return expression only bound ONCE to log and return same value.
Test-only module/helper visibility widened for reuse. Comparison/evidence codec,
strict exceptions, initial fixture and Cargo/features/dependencies unchanged.

All schema/caps/control comparison detail in ORIGINAL05_STAGE_ACCOUNTING_SCHEMA.md.
Recorder/future native hooks and native error/recovery paths are COMPILED/source-
reviewed, NOT actually exercised on a World. Event coverage completeness is not
numerical delta closure or physical-law validity. Actual native packet sizes,
performance, IO behavior, phase completeness and strict new-build boundary
matches remain UNTESTED until separate parent commission. No abort/OOM/kill or
IO atomicity guarantee. Native snapshots remain SAME EXACT NATIVE ONLY; NEVER
load physical001 older .bin outputs into this new binary.

Future ONLY: ONE fresh live O1280prefix +EXACT2OFFsteps (max1282ticks),0restores,
strict ordinary control-sidecar comparisons at all three boundaries, original
observer OFF. No stage capture or source changes beyond this build allocation
are commissioned by this document. Original slip RED, old failures, physical001
sampled identity-only result, opaque/unserialized/intrasweep limits and force
uncertainty remain. Stop after parent handoff.

## Exact scoped reproduction (BUILD/PURE only)

Use existing Rust/cargo1.88.0, Linux aarch64, CPython3.12.3, locked environment.
Generic validation guidance commands.md pointer absent/inapplicable; repository
AGENTS/memory index reopened. No remembered full suite, setup/sync/precommit/GPU.

```bash
cargo check --locked --release --features python --manifest-path rust/legophys/Cargo.toml
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml --no-run
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml stage_accounting_pure_ -- --list --include-ignored
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml live_restore_pure_ -- --list --include-ignored
mkdir /path/NEW-stage-pure /path/NEW-comparator-pure
env -u LEGOPHYS_STAGE_OUTPUT -u LEGOPHYS_STAGE_SOURCE -u LEGOPHYS_STAGE_BINARY_SHA256 \
 -u LEGOPHYS_STAGE_BASELINE_VIEW_DELTA -u LEGOPHYS_TARGET52_ROBOT \
 -u LEGOPHYS_LIVE_RESTORE_OUTPUT -u LEGOPHYS_LIVE_RESTORE_SOURCE -u LEGOPHYS_LIVE_RESTORE_BINARY_SHA256 \
 LEGOPHYS_STAGE_PURE_OUTPUT=/path/NEW-stage-pure \
 LEGOPHYS_STAGE_PURE_CONTROL_DELTA=/path/checkpoint-001/pure-inputs/control-input-first-three.delta \
 cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml stage_accounting_pure_ -- --include-ignored --nocapture
python -B rust/legophys/decode_stage_accounting.py --input /path/NEW-stage-pure/stage-opaque-complete.typed --output /path/NEW-stage-decoder.json
# Same removed physical vars for comparator run; only ordinary JSON input env:
LEGOPHYS_CONTINUATION_PURE_OUTPUT=/path/NEW-comparator-pure \
 LEGOPHYS_CONTINUATION_PURE_CAPTURE=/path/checkpoint-001/pure-inputs/json \
 cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml live_restore_pure_ -- --include-ignored --nocapture
python -B rust/legophys/decode_continuation_view.py --pure /path/NEW-comparator-pure --capture /path/checkpoint-001/pure-inputs/json --output /path/NEW-comparator-decoder.json
```

No physical invocation command provided. Inspect exact new source/binary/PURE
receipts, then obtain a SEPARATE explicit physical commission if selected.
