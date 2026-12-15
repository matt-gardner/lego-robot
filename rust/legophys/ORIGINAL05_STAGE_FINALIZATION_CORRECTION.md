# Passive stage finalization reporting correction — BUILD/PURE ONLY

Base `2993ac66e8f649cd095ee7f9d8527c72dfdad3ab`, immutable checkpoint001
manifest `47d5b2449d1b94d3e1edc1e56f0b8a0eed4b87ce61d9af08bb12493ee02e5b51`.
Parent independently confirmed a conditional reporting inconsistency, not an
observed physical IO fault: final-write failure already made the assertion fail,
but retained/printed result.accounting_complete could stay true. No false process
PASS was observed or implied. No physics/source hooks/caps/predicate changes.

## RED proof BEFORE correction, through actual shared code

Commit `d0b1327ebb5aa9082fc069d33ba5e221860142b6` extracts the prior final-write
logic into `stage_accounting::finalize_result`, calls it from the REAL ignored
stage harness, and adds one opaque PURE regression. It deliberately does NOT fix
the flag. The helper is not a detached replica: real harness and test use it.

Compile-only/prelist command-267a4bce-8a15-424c-a819-6dbee8f64f5a passed and
selected EXACTLY the sole PURE finalization test. Original actual test command
`command-ab2dc6b3-148b-4850-873c-3bb11d9f8d80` exited101,0PASS/1FAIL/79filtered.
All eight cases ran before the final test assertion; failed expectations were:

- returned_error_clears_complete;
- ordinary_unwind_clears_complete;
- primary_and_fallback_returned_errors.

All prior run/control/boundary/recorder/terminal classifications and the original
process-assert truth table remained intact even in RED. Failure was precisely the
retained/displayed/nested-fallback flag. JSON receipt and verbatim failing stdout
are retained. Exact original RED executable SHA256:
`0438d1e5bc683582d3aa4b6d4aaf3b0f4822220546845d64ad067024c4f8fe97`.
It was copied before rebuilding; no World was constructed or stepped.

## Correction and GREEN

Fix commit `42a59c5de9906a497e2f0ad8e01cf554d3e5f631` adds ONE executable
statement to that shared helper: on primary final-write failure, assign
`result["accounting_complete"]=false` BEFORE constructing/attempting fallback.
Comments clarify the contract. Successful writes leave truthful complete or
incomplete results unchanged. All prior classification fields remain untouched.
Both final and fallback writes use existing ordinary-unwind/error guard. Their
failure outcomes remain independently available to real harness diagnostics.
Original assertion still requires precomputed completeness AND primary success;
nonzero failure behavior unchanged. Printed JSON uses the corrected SAME Value.

Actual standalone GREEN command-6a817198-6f6e-4db2-8bf9-a92078d25b0f: locked
release/python compile PASS4.89s, prelisted1PURE,1PASS/79filtered. Eight fixtures:
success-complete; returned error and unwind clearing true; success preserving
prior incomplete; error/unwind preserving all prior classifications; simultaneous
primary/fallback errors; fallback unwind. All pass, including serde Display output
and nested fallback truthfulness. Expected injected panic-hook text is caught.

Exact new test executable SHA256:
`49bc2e889f69ac010f004cd154e7bcdea6cf68fd28faff17fcbb7670d6e93c4b`.

Final command-255f1982-313a-4c6b-b5dc-e9c232376c40 prelisted5stagePURE +5existing
comparatorPURE, then executed only these: **5PASS/75filtered/0.03s and
5PASS/75filtered/3.21s**, both independent decoders PASS. Ordinary stage fixture
86events/signedzero/counters and all five existing typed JSON graph/order/ID/
delta reconstructions preserved. Inputs from immutable checkpoint001 are ordinary
comparison deltas/JSON, not native snapshots. Source population58nonignored /
22ignored=80; full ordinary/physical suite NOT executed.

## Scope and limitations

**ZERO native World construction/deserialization/steps/physical calls.** No new
prefix or actual stage capture, no Native .bin input. All ignored physical tests
remain uninvoked. Only stage_harness real finalization call, appended small helper,
one PURE test and owned docs changed. Recorder/core bytes before the appended
helper, producing hooks/solver/arithmetic, native serde/types, Cargo/features,
physics settings, source assets/fixture/caps/predicate and inputs are unchanged.
Checkpoint001 is preserved byte-for-byte; correction has separate checkpoint002.
No code push/adoption, runtime wheel, observer flag or force certification.

No IO atomicity guarantee: an already-written/partial primary file cannot be
retroactively repaired by changing the in-memory Value. Fallback is best effort;
its own returned error/unwind remains explicit. No abort/OOM/kill safety claim.
Original grasp-slip RED and all old failure/opaque-state limitations persist.
Parent must independently validate the new source/binary/PURE checkpoint and
SEPARATELY commission any physical action. Stop after delivery.

## Exact scoped reproduction only

Existing locked environment; generic commands.md guidance pointer absent /
inapplicable, repo AGENTS and memory index reopened. Rust/cargo1.88.0,
Linux aarch64/CPython3.12.3, no setup/fullsuite/GPU/global changes.

```bash
# RED: isolated checkout d0b1327, same exact sole PURE test; EXPECT exit101.
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml --no-run
cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml stage_accounting_pure_finalization_reporting -- --list --include-ignored
LEGOPHYS_STAGE_PURE_OUTPUT=/path/NEW-red-output cargo test --locked --release --features python --manifest-path rust/legophys/Cargo.toml stage_accounting_pure_finalization_reporting -- --include-ignored --nocapture
# GREEN: fixed tip containing42a59c5; EXPECT exit0, same eight cases.
# Full exact5+5PURE reproduction and ordinary inputs are as checkpoint001,
# now with the additional finalization PURE test in stage_accounting_pure_.
```

Remove physical output/source/binary/baseline/model vars as in preserved actual
commands. No physical run command is included or authorized by these instructions.
