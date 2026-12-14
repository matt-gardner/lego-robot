# Observational SI impulse/couple ledger prototype — bounded implementation plan

Coordinator-authorized diagnostic branch only. No dynamics, settings, tolerances,
materials, grader/admission flags or production runtime changes. Preserve all old
native pins and snapshots. No new grasp searches or angular-integrator repair.

## Falsifiers before any runs

* Enabling/disabling recording changes ANY relevant public physical/contact/load
  record: stop, observer is not observational.
* The fresh actual00456+1 tick case still lacks the measured late static reaction,
  or its observed ledger does not close independent linear/frozen-inertia angular
  momentum: stop before wider qualification.
* A guess/warm impulse and final accumulated solver impulse are both counted,
  a legacy jaw filter drops part of a complete ledger, IDs alias, a stale interval
  is presented as current, or geometric pose correction is divided into force:
  reject the prototype.
* Unresolved child attribution, arm generalized momentum/stabilization or record
  capacity loss is labelled complete: reject. Physical angular transport is a
  separate diagnostic, not contact impulse or a hidden force correction.

## Intended architecture

Opt-in per-World observer, default disabled. Derived observer state is skipped by
snapshot serialization; new restores start with unknown/no observed interval.
Reset/spawn/clear/toggle transitions invalidate evidence and advance an epoch.
step(n) retains ONLY the final native interval; step(0) preserves it. A validated
bodyID filter must not silently return validated zero for an unknown body.

A thread-local capture is active only during the owned native step. Record FINAL
pile/arm/self solver impulses ONCE after solving, not each warm/delta update.
Register arm-row endpoint/application metadata when rows are built, because self
rows otherwise use a static sentinel and lose their other arm-link identity.

Each record has typed endpoints (static/pile/arm), subshape information when the
producer actually supplies it, world application point, world linear impulseNs,
pure coupleNm*s, signed normal/tangent decomposition, gap/speculation, producer
and phase. Endpoint COM/reference moments use actual application-time references;
no silent body2-surface substitution for the actual shared application point.

Instrument late pile velocity repairs at bodies.apply, and coupled arm/body
repairs at their body impulse producer. Arm-only velocity stabilization and
joint-limit resets need separate generalized-dq diagnostics; do not invent an
opposite body force when none was applied. Full arm momentum coverage remains
explicitly incomplete without the mass/stabilization accounting needed for it.
Post-deepest projection lacks exact child IDs: preserve typed body/static/link
identity and mark child attribution unresolved rather than infer a child.

Position/rotation/joint-coordinate corrections are separate records, not force.
Gravity impulse and motor/bias generalized impulses are separate channels. Add
record counts/capacity-drop metadata; capacity overflow invalidates completeness
and must never change physical solver budgets or behavior.

## Required checkpoints

1. Implement smallest ledger + producing-site instrumentation. Build a NEW
   diagnostic wheel in a new directory/env. Fresh portable actual00457-step
   regression: close missing linear reaction, report frozen/physical angular
   residual separately, compare exact pre-ledger public state. Checkpoint source,
   wheel/native hashes and report before wider qualification.
2. Complete/declare producer coverage and lifecycle/ID tests; freefall,4g/8g
   support and two-body/static signed action-reaction controls.
3. Bit-exact observer-on/off and pre-ledger parity on actual00432600 ticks,
   original solid replay2800 ticks/14 grades and preserved primitive grasp5000
   ticks. Never restore a foreign-build snapshot. Existing target52 failure is
   expected and must not be masked. Parent independently validates before any
   integration/adoption/force-validation flag changes.

## Completed checkpoints

1. Minimal source ed7080e and native ca3da2ef were published under
   `outputs/physics-impulse-ledger-prototype/checkpoint-001` BEFORE broader work.
   Fresh tick57 directly records all five missing late static repairs; exact
   old/on/off57 ticks and independent linear/frozen-I balance passed.
2. Phase2 adds final arm/self rows, actual coupled late body repairs, separate
   joint q/dq diagnostics and motor/aggregate-bias channels. Qualified native
   cb762ba0 retains explicit incomplete full-arm/static-unpaired-arm/physical
   angular accounting. Null/unresolved projection child IDs remain visible.
3.36 Rust tests; installed API/settlement/option/inertia guards; real self-contact
   arm4/arm0 fixture and masks/excludes/wall pass. Exact original/on/off parity:
   teacher32600 ticks/163 transitions, solid2800/14 actual grades, grasp5000,
   controls6200. The original0.239003mm grasp slip FAIL is preserved.
4. Full API/schema and interpretation are in `IMPULSE_LEDGER.md`. Deliver the
   exact wheel, source bundle, reports and failed test receipts to the parent for
   independent validation; no production activation/integration is performed.
