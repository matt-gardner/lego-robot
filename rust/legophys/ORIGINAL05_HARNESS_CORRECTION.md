# Original05 harness-only correction — BUILD/PURE ONLY

Coordinator-selected correction of the two POST_DELIVERY_READONLY_AUDIT findings,
not a physical commission. Base `ed8c9d95b6f3f0410e5b0cce58113051c8a590f9`.
Checkpoint-001 stays immutable. No original05 solver, native serde/types, Cargo,
features, fixture, geometry, material, motor, eligibility, physical gate or
collection change. The ignored physical test MUST remain uninvoked.

## Correction contract

1. After each successful step/encode, exact A/B byte comparison completes
   BEFORE the fallible public telemetry callback. The result retains both the
   exact difference and an independently classified telemetry error/unwind.
   Either stops before another case advances. Initial encode boundaries use
   the same policy without changing construction, capture or restore order.
   A/B initial raw equality remains a separate strict condition.
2. Terminal encode/capture phases are separately guarded for ordinary unwinds
   and returned errors. Capture is still attempted if terminal encode fails;
   stale/incomplete views are not emitted as current. Per-case outer guards
   continue later cases without retrying any failed phase or native step.
3. A small best-effort recovery summary preserving the prior run reason,
   mismatch, telemetry failures and actual offsets is attempted BEFORE terminal
   work. Terminal errors are additive, not replacements for the run result.
   Final write is guarded; on failure a separate small fallback is attempted.
   Returned capture/recovery/summary failures prevent full-population PASS.
   All writes use the existing bounded Evidence writer and same total8GiB /
   terminal512MiB / inside-terminal1MiB final-summary reserve. No universal
   abort/OOM/kill recovery, guaranteed IO success, or IO atomicity is claimed.

Shared helper module `continuation_control.rs` accepts only opaque byte slices
and ordinary callbacks/JSON. It has NO native World type/use/import. PURE tests
exercise the actual shared compare-before-record, guarded terminal phases,
per-case continuation and recovery-summary builder with injected failures.

## Prospective physical protocol unchanged / NOT INVOKED

ONE1280-prefix live original O, never deserialized; persist O raw/full graph
before A/B; A and B each restore ONCE from the same in-process O bytes in the
same build, require Araw==Braw. Maximum3720 suffix ticks each;12440 total ticks.
O then A/compare, B only if no earlier error/difference; preserve staggered
actual offsets, never align/repeat/replace. Whole actual serde projection and
observations remain strict with only the already source-proved two map-order
exceptions and scoped observational instance-ID exclusion. Full native bytes,
full graphs and bounded lossless sidecars retained. No native external snapshot
loads, factory/scalar interval/deep clone or candidate changes. Original slip
RED and opaque/unserialized/intrasweep limitations remain unresolved.

## Validation selection

Existing locked environment/toolchain only; `commands.md` pointer from generic
validation guidance is absent/inapplicable. Repo AGENTS and memory index read.
Scoped release/python `--no-run` compiled successfully. The prelisted filter
`live_restore_pure_ -- --list --include-ignored` selects EXACTLY five PURE tests:

- control_compare_before_telemetry: required A-diff+IO-fail, B-diff+IO-fail,
  equal+IO-fail, A-diff/B-unadvanced, normal-all-equal; plus telemetry unwind.
- control_terminal_unwind_and_error: nine encode/capture success/error/unwind
  combinations; later-case continuation and simple summary/error/unwind checks.
- the original three whitelist/schema, delta/resource and existing-JSON tests.

Physical env vars are NOT supplied. Existing captured JSON is ordinary data,
not native World deserialization. Full ordinary/physical suite is NOT selected.
Actual final source/binary pins and execution receipts will be recorded in the
separate correction outcome/checkpoint after the scoped tests execute.
