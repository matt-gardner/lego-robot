# Observational SI ledger port onto published 0.5 — bounded plan

Base: published main6d591a742c38ab1f4f0e13456583a60651b8b8f8, independent
`/workspace/lego-physics-ledger05`, branchphysics-impulse-ledger05. Existing
0.4 diagnostic branch and performance worktree remain preserved/unchanged.

## Non-negotiable boundary

Port ONLY observational ledger and necessary producing-site metadata, never old
diagnostic/frozen/search ancestry. Preserve annuli, annular patch geometry,
materials, caches, strict import, version0.5 and snapshot05 EXACTLY. No solver,
budget, tolerance, friction, force, damping, timestep, grading/admission flags,
force-validation flags, production runtime, main push or shared source changes.
Do not optimize JSON/readout during this port. Full-arm momentum, unpaired-arm
static reactions and physical angular conservation remain incomplete; unknown
projection child IDs remain explicit. No forces invented from q/dq/pose changes.

Snapshots are SAME EXACT NATIVE BUILD ONLY, including package/frame matches.
No old0.4/0.5/Mac snapshot input. Compile/FK/visual MuJoCo only; mj_step forbidden.

## Falsifiers

* Any relevant physical/contact/load/grade mismatch against exactly pinned
  published0.5 baseline or observer off/on: reject; do not tune physics to pass.
* Annular metadata/geometry/filled-bore behavior changes, snapshot05/version
  downgrade, foreign snapshot restore or unrelated ancestry: reject.
* Minimal tick57 loses direct late-repair observation, static/arm IDs alias,
  stale interval is presented as current, warm+final counted twice, full arm or
  unknown child coverage becomes falsely complete: reject.
* New accounting/dynamics needed instead of observational metadata: stop and
  route precise scope to coordinator; do not broaden.

## Sequence

1. Add scoped observer module and metadata hooks by targeted edits onto base;
   verify no annular/material/import/solver changes. Pin a NEW0.5wheel/native in
   NEW directories/env. Run all39 baseline release Rust tests plus4 ledger tests.
2. Before broader qualification: fresh actual00456+1 minimal case against pinned
   original0.5 state/signature evidence and old original records as applicable;
   one real explicit-annular control. Checkpoint source, wheel/native hashes,
   tests and report to coordinator BEFORE broad replays.
3. Run all0.5 annular stack/bore/filled controls and installed API/settlement/
   import/option/inertia guards. Exact baseline0.5 vs new off/on: solid2800/14
   actual grades, full portable teacher32600, preserved primitive grasp5000.
   Compare old0.4 records only where appropriate; do not assume same selected
   primitive target or load old snapshots. Lifecycle/ID/force controls separately.
4. Clean bundle against publishedmainONLY; documented schema/producers/limits,
   exact pins, reproduction, unchanged failures and operational disposition.
   Parent independently validates before integration; no activation here.

## Minimal checkpoint status (before broader qualification)

Targeted port compiles as0.5.0 with snapshot05 unchanged. All43 release Rust
checks pass (39 baseline +4 ledger). New native SHA256
`aebdbe97a99ee6311a496572d21b34f983d6e38ab5ded613b09f59e5da4a183f`;
wheel SHA256 `8445836cf367d9f041f31caa99e20dee5b0e880e9dce98d20866a9b8692c94fe`.
Fresh minimal57 + explicit two-annulus stack1500 native ticks match pinned
published0.5baseline and new observeroff/on exactly. Teacher57 also matches old
original0.4 public signatures. Five late tick57 repairs totalJz
0.0006380670713824858Ns; linear residual1.0842e-19Ns, frozen angular0.
Same-new-build snapshot05/lifecycle/ID checks pass. No broad replay/installed
annular suite has yet been run on this new native at this checkpoint.

An extra ideal-height2um assertion in the NEW checkpoint harness failed on the
PUBLISHED baseline itself (not on the port). Actual terminal annular heights
retain -2.5534/-6.8106um residuals and about5um native support overlaps. Removed
that unsupported ideal-height assumption; now preserve/report measured residuals
and require bit-exact baseline parity. Existing annular acceptance tests and
all native tolerances/settings remain unchanged. Preserve failed receipt.

## Broad qualification completed on the SAME checkpoint native

After checkpoint001 delivery: full installed API/settlement/radius/catalog,
option/inertia guards, annular+mixed strict-boundary and MJCF checks pass.
Published0.5/new off/on exactly match teacher32600/163 transitions, solid2800/
14 actual grades, fresh primitive grasp5000 and force controls6200 ticks.
Full annular returned reports are exact across all three modes. Real self
link4/link0 produces a nonzero row with correct typed namespace. Source40 cold
regression and same-new-build solid/primitive snapshot continuations pass.
Teacher four residual arrays exactly match qualified0.4 diagnostics; angular
transport remains separately unvalidated. New0.5 target100 pass is unchanged,
NOT a fix for old0.4 target52. Nine sampled0.5grasp intervals contain no late
arm/body repair records; do not claim that preserved0.4 event was exercised.
No Rust changes followed the checkpoint build; subsequent changes are Python
checks/docs only. Broad harness initially compared contact tuples to JSON arrays;
canonical exact digest comparison corrects representation without changing any
native values/tolerances. Preserve receipt and all checkpoint001 artifacts.

## ONE further predeclared producing-site branch attempt — gap retained

Coordinator-scoped one fresh low-energy fixture as recorded BEFORE execution
in ARM_REPAIR_FIXTURE_PLAN.md: portable HOLD30000/zero velocities,50um body shift,
analytic100um jaw advance,200urad closing target,20 ticks. All published0.5/new
off/on signatures match. Initial overlaps45.702/45.120um; peak body kinetic
energy4.727e-7J.153 final arm solver rows, ZERO late arm/body velocity-repair
rows. The single branch exercise attempt did NOT qualify that producing site
on0.5. No second fixture, retry, parameter sweep, velocity/internal-state
injection, solver or accounting extension was performed. Preserve explicit
coverage gap and old0.4 target52 evidence as historical only.
