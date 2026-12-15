# Frozen original-core LocalBegin→256→LocalEnd NUMERIC-ONLY reproduction

Independent `/workspace/lego-physics-original05-local256-numeric`, branch
`physics/original05-local256-numeric`, exactbase
`d6c24481c5ae314560eaba1e0e4e96e828f0fb01`. Freeze BEFORE any implementation or
row-core execution. Only numeric component records, no World/Robot geometry
constructor, native state deserialize/restore, FK/collision/geometry call, World
step/prefix/capture, MuJoCo, candidate/factory/root injection or adoption.

## Prior work recovered, not rediscovered fixes

Read earlier GEOMETRY_LINEAR_MODE_PLAN/OUTCOME, ORIGINAL_PGS_BASIN_PLAN/OUTCOME,
RESPONSE_SCALED_SOLVE_OUTCOME and PGS_CHART_HYBRID_OUTCOME from preserved owned
research checkout. Original response-scaled13case method8/13/aggregateRED; five
hard PGS paths exhausted256, original05prelocal returned-map~4.83579/normal
slack8.74mm/s. Warm/fast transient then slow coupled redistribution is OLD
observation, not a new fix. Frozen64PGS→chart12/13/aggregateRED, original05prelocal
failed within256 total; no favorable prefix/search/retune permitted.

Earlier finite geometry-linear plan69bf16f/implementationa1a0767 passed13 NUMERIC
cases only (five hard, symmetric no-op, seven analytic); no engine qualification
or adoption. Hard5 worst native2.4359844646e-11, whole13 worst analytic angular
sticking6.5043663066e-7<1e-6, NOT fakezero. Its original-law root still spun about
[-3.08625,7.60604,.000155697]rad/s: no uniqueness/inevitability/task repair/force
claim. Old producing integration RED/threeBLOCKED and all original slip failures
remain; nothing transplanted into this allocation.

## Exact frozen already-captured input/expected packets

Immutable passive capture checkpoint manifest
c574460cbbe2f40c196e6083e0e8be99b2b8c558ce6b292f9ebdcf7af4cbfb25.
Stage stream41,325,304bytes SHA256
f96c9f6bc29ced96a3c568cb689056cff548097ad46a71106d6c75583d6b1bd7.
All selectors prepare_step1280; no alternate packet/frame allowed.

The already-existing TYPED event payloads ARE the frozen numeric packet source,
not native World snapshots; packet hashes are on exact bytes, not frame/package
names. Read-only pre-plan inspection job7f949264-1559-4806-9aba-eaf80e2a500f:

- Input LocalBegin sequence154 payload44,608B SHA
  e7b39ed89fe72a21a8cd47ccc3bc16c6db05810d0147493f7d770b8b28e34b02;
  header+payload SHA49f0ad774abec50a21f3b9d2aa2b6e2939ca20b1a439dd9b6e92abd508f2f2e1.
- Local solve starts155. For i=0..255, expected ArmSweepBegin sequence157+4i
  and ArmSweepEnd158+4i. All512 header+payload records in original sequence
  concatenate to SHA1aa0e4d07ef2cf002827fdb429c6e6516a5ba8a3a72a714c40e76b748a2269e5.
- Expected returned root update sequence1180 payload SHA
  e2e204975ff3ff5d9bdd540910b37b278c3ba90d931664794e4f3bac8de98ceb.
- Expected LocalEnd sequence1181 payload44,606B SHA
  b9790ad197565b8f30ca868aef8a41aa9507665db8a6156e80e9104ed27932d0;
  header+payload SHA614382124942681421f1d36df3dc8b3e5820caba37033c49e44ee05174715a4c.
- Parent independent audit validation SHA
  45cdd4275414e8c469132ca770c81e874b26606073ff5a6507f8cba60bd84490.

A deterministic extractor may materialize canonical numeric JSON from ONLY these
packets AFTER this freeze. It must retain raw packet byte provenance and publish
additional input/expected-file SHA pins BEFORE any native baseline invocation;
this is a format projection, never packet search, physics or numerical retuning.
Full arrays in private evidence packets only, compact named reports.

## Lossless numeric extraction / loader

Use ordinary typed-sidecar decoder (no legophys/native import). Raw f64 values
remain EXACT16hex-bit strings, never decimal parsing/rounding; integers typed and
range checked. Preserve matrices in actual nalgebra column-major element order.

Input: all three actual native Row numeric fields (approach/angular/spin_response/
torque/gap/slot/arm/normal/jac/response/k/impulse); all101 Body numeric fields
(velocity/spin/inverse_mass/inverse_inertia); dq6. Context q6 and target52;
paired=true,legacy=false,original=false and all actual experimental flagsOFF.
Exact ordered row slots [(4,52,4,0),(5,52,0,0),(5,52,3,0)], one speculative/two
actual. Preserve actual existing warm/global impulses and torques at LocalBegin;
no zeroing or alternative free-state initializer. No World/Robot/model load.

Each captured Begin/End must have identical immutable rows/operators/slots,
body inverse-mass/inertias, all non-target body states, q and flags versus input.
Extract only changing row p/tau, target52 v/spin and dq6 into512 expected states
AFTER proving all omitted STATIC numeric arrays exactly unchanged across capture.
Expected raw ArmSweepEnd max_update_squared per sweep, final LocalEnd and actual
SolveEnd returned norm also retained as bits. Complete static/dynamic numeric
field coverage explicit; no native snapshot equivalence inference.

Fail closed: exact schema/version/fields/lengths/counts, finite binary64, correct
row/body IDs/flags/order and matrix dimensions; reject unknown/new/missing field,
malformed/truncated/NaN/Inf/wrong identity. Fixed reasonable packet/file bounds,
no tolerant coercion, normalization or repaired coefficients. PURE fixtures use
opaque bytes/vectors/callbacks/loader data only, no actual row-core calls before
qualification; native component construction is not a World or geometry load.

## Share the REAL original core (no detached solver)

Minimal extraction in existing arm/coupled.rs: move original squeeze and sweep
arithmetic into shared functions over mutable native rows,dq and Bodies plus the
same paired/legacy flags. Robot::sweep retains original passive Begin/End hooks
and delegates to that SAME shared function; numeric harness invokes it directly
without constructing a Robot/model/World. No duplicate retained row algorithm.

Preserve exact expressions/operation and row/pair order, zero-wrench squeeze,
normal_block and angular experiment flag reads and legacy behavior; no changing
laws/friction/radii/slop/tolerance/24+256/defaults/recorder/Cargo/features. Body
apply/response methods remain original. If this requires broader change than
simple sharing/private test access, STOP and report design issue, do not copy core.

## Build/PURE then ONE allowed numeric baseline

Use explicit checkout-specific CARGO_TARGET_DIR
`/workspace/lego-physics-original05-local256-numeric/rust/legophys/target-local256`
for EVERY build/list/test. Verify final executable SHA before execution; never
share/reuse another worktree target (parent caught staleRED cache previously).
Compile-only and prelisted scoped PURE loader/driver controls first. PURE must
reject malformed/nonfinite/truncated/schema/row-ID/order/bit inconsistencies and
exercise generic first-divergence stop with dummy callbacks, no native sweeps.
No physical env/model/baseline harness vars; no full ordinary/physical suite.

After qualified compile/PURE, this allocation permits ONE numeric original-core
baseline from the frozen LocalBegin, maxEXACT256 sweeps, no warm application,
preparation/geometry/body integration or PGS extra prefix. Before each core call
compare complete state to captured ArmSweepBegin; after call compare all p/tau,
body v/spin/dq, immutable operators/mass/inertia/static arrays and actual returned
squared update to captured End. Compare final state and sqrt(last squared update)
to actual LocalEnd/SolveEnd (recorded return4.029143129985882). No extra check sweep.
Preserve source update-stop semantics: unexpected earlier stop/difference fails
and stops before another core call. NEVER continue a mismatching control to align.

Acceptance is **BIT-EXACT binary64/type/key/vector identity**, not a tolerance or
hash. First mismatch retains exact field/index/expected and actual bits, actual
completed/core-call offsets; report RED without rerun/retune. Numerical absolute/
ULP diagnostics may describe first divergence, NEVER waive it or count as PASS.
Each per-sweep receipt records exact field checks/comparison counts and norms;
hashes diagnostic/provenance only. No private arrays printed in report.

## Delivery / stop

Owned commits, frozen plan, extraction/source explanation, incremental bundle,
new exact executable SHA, raw packet provenance and rawbit numeric input/expected
artifacts, PURE output and compact256sweep comparisons/first divergence. Preserve
all previous inputs/failures. This is NUMERIC_ONLY reproduction, not new physical
run, validated new solver, force certificate or old task repair. No push/main/
shared checkout/teacher/catalog/renderer/service/GPU changes. STOP after handoff;
parent independently qualifies before any later experiment/adoption.
