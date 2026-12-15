# Passive stage schema v1 and source accounting — no physical execution

Frozen plan d05041aa5ad3e62aa23c96284d58646ba575876c precedes implementation19e2e95;
final implementation/PURE extension9beec81cf518bc5e6accc4bea48e36e332f7b17e.
Everything below describes compiled FUTURE instrumentation, not measured stages.
Current allocation BUILD/PURE ONLY, native World calls0.

## Files, fields and exact interpretation

`stage-events.typed`: magic8 bytes `LGSTG1\0\0`; records have little-endian u64
sequence, prepare_step, payload_length, then COMPLETE payload. Sequence starts0,
strictly increments; future steps1280/1281 only. Maximum65536 records; payload
<=7,864,320bytes. The payload is the unchanged generic comparison serializer's
self-describing typed stream, with root `Envelope` and supplementary unit. It is
NOT a native World archive or state loader. Fields in exact order:

`schema:str="passive-stage-event-v1", sequence:u64, prepare_step:usize,
event:Event, data:T`.

All metadata/types/names/lengths and float rawbits retained. Event DTOs have NO
map-order/observer exclusions; any nonempty exclusion telemetry aborts recording.
Independent `decode_stage_accounting.py` parses all callbacks and enforces exact
envelope/enum field types/order/name/index, phase/call/pair ordering and caps.
No quantization or hash-based acceptance. Native World comparison uses its
UNCHANGED separate two-map/single-ID predicate at three boundaries.

Event enum order/index0..27 (source `stage_accounting.rs`): TickBegin,
BeforeActuation, AfterActuation, AfterWarm, GlobalBegin, GlobalEnd, LocalBegin,
LocalEnd, ArmBegin, ArmEnd, DriftBegin, DriftEnd, RepairBegin, RepairEnd, TickEnd,
SolveBegin, SweepBegin, SweepEnd, SolveEnd, ArmSweepBegin, ArmSweepEnd,
LinearVelocity, LinearPosition, JointIntegrate, ArmRepairBegin, ArmRepairEnd,
PileRepairBegin, PileRepairEnd. Struct-variant fields:

- SolveBegin: limit:usize,tolerance:f64,warm_start:bool,contacts:usize.
- SweepEnd and ArmSweepEnd: max_update_squared:f64.
- SolveEnd: returned_update_norm:f64.
- JointIntegrate: joint:usize (exact0..5 once, in order).

Others are unit variants; their data payloads below supply state. Root solve
calls log actual sweep counts and source returned scalar. `lib.rs::solve_with`
returns sqrt(max squared impulse/arm-extra updates from LAST sweep), not an
accumulated norm or VI/complementarity residual. Arm extra itself includes linear
impulse and angular torque squared updates with different units. Never call this
a homogeneous physical-law residual, friction/force certificate or convergence
of all original laws. Early return with fewer than limit sweeps requires the
recorded returned norm<=tolerance; limit exhaustion may exceed tolerance.

`PassivePacket` data: robot:PassiveRobot, poses:Option<&[Pose]>, bodies:&[Body],
extra:T. PassiveRobot copies references to actual model,q,dq,rows,contacts,depth,
worst,target,base,origin,wrist_goal,hold,slip,original,legacy,paired. Entire current
rows preserve slot/gap/approach/normal/arm/J/angular/response/spin_response/k/
impulse/torque. Bodies preserve velocity/spin/invmass/world inverse inertia.
The latter is the ACTUAL retained matrix, not a freshly recomputed terminal tensor.
The original model/native objects are not modified or given new serde fields.

Before/AfterActuation still contain prior retained rows: current rows are only
cleared/constructed later in prepare. AfterActuation is pre-warm kinematics;
AfterWarm contains the actual NEW row set and applied warm impulses. No claim
that the prior packet was fresh current eligibility. Per-arm-sweep packets have
poses=None because sweep takes no pose argument; solve does not mutate poses,
and surrounding global/local stage packets carry them. No extra FK/query added.

### Native hook payloads (tuple order is part of schema)

| Event | data |
|---|---|
|TickBegin/TickEnd|actual World tick,robot_step|
|Before/AfterActuation|PassivePacket; extra=(t,dt,goal,mass,bias,motor), all ALREADY computed by source|
|AfterWarm|PassivePacket; extra=(t,dt)|
|GlobalBegin|PassivePacket; extra=(coupled,legacy,ContactView)|
|GlobalEnd|PassivePacket; extra=ContactView|
|LocalBegin|PassivePacket; extra=(actual limit,local ContactView)|
|LocalEnd|PassivePacket; extra=(actual returned update norm,local ContactView)|
|SolveBegin/SolveEnd|(all current Bodies,ContactView); metadata above|
|SweepBegin/SweepEnd|unit, metadata above|
|ArmSweepBegin/End|PassivePacket; poses=None,extra=unit; metadata above|
|ArmBegin/ArmEnd|PassivePacket; extra=(dt,actual corrections,project bool)|
|DriftBegin|PassivePacket; extra=(dt,actual corrections)|
|DriftEnd|PassivePacket; extra=dt|
|LinearVelocity|(before_dq,after_dq,q,row_index,closing,effective,dt)|
|LinearPosition|(Some(before_shift),after_shift,row_index,excess,effective,direction)|
|JointIntegrate|(joint,before_q,before_dq,after_q,after_dq,next,shift_component,lo,hi,dt)|
|RepairBegin/RepairEnd|PassivePacket; extra=unit|
|ArmRepairBegin|PassivePacket; extra=(pass,body,normal,point,deepest,overlap,closing,coupled,direction,scale,fraction)|
|ArmRepairEnd|PassivePacket; extra=(pass,body,before_q,before_dq)|
|PileRepairBegin|PassivePacket; extra=(pass,a,b,ra,rb,normal,overlap,inverse,closing,impulse)|
|PileRepairEnd|PassivePacket; extra=(pass,a,b,correction)|

ContactView is a NEW borrowed DTO over original Contacts, not a native Contact
serde implementation: pair,arms,normal,friction,impulse. Model/pose/body fields
use existing serde projection without changing native types/arithmetic. Repairs
are paired around actual updates; include every arm repair and pile repairs
whose actual pair contains52, even if not in old cached presolve contact set.
Before/after state plus source correction variables permit separate read-only
stage delta accounting; the recorder does NOT claim physical-law closure.

Implementation cost clarification BEFORE any native invocation: repair begin/
end currently retain complete PassivePacket including model, rows and all poses/
bodies, MORE than the small repair-DTO cost sketch in the frozen plan. No fields
or caps were relaxed. Actual native payload/cost/IO and phase behavior remain
UNTESTED; reserve/arena limits abort rather than truncate. Whole ACTUAL World
including all static geometry/material still traversed at each control boundary.

## Phase and error contract

Two ticks only; before/after actuation,warm,global,optional local,arm integration,
body drift,postrepair,tick end. Solve calls may be global joint or split; record
actual calls (bounded8 across both ticks), sweeps<=actual limit, arm-extra calls
at most once per actual root sweep; no assumed counts. Required phases, matching
repair pairs and six ordered joint integration events must close. Repeated,
missing and out-of-order required events fail. Conditional linear repairs and
complete repair pairs may repeat with strictly increasing global record sequence.

Disabled recorder never evaluates capture/serialization callbacks or writes;
normal non-test builds omit hooks. No new native numerical decisions, queries,
sweeps, budgets, field types, observer flags or solver setting changes. The
existing return sqrt expression is evaluated ONCE, bound only to log/return the
same value. Test-only module visibility and helper visibility enable reuse.

On recorder/phase/payload/budget/IO error or ordinary callback/serialization/
writer unwind: sticky error and immediate unwind out of current native tick,
no next tick. Retain reserved bytes, last attempted/written event and actual
completed/partial offsets. IO may leave partials. Prior boundary mismatch/error
survives terminal errors. Independent guarded terminal encode/raw/graph/view
attempts and preterminal/final-error best-effort summaries; no abort/OOM/kill or
IO atomicity guarantee. `accounting_complete` means EVENT/CONTROL/CAPTURE
coverage, explicitly NOT evaluated numerical stage closure or force validity.

## Memory, budget and future controls

Before World construction: two fixed Encoders (recorder and World comparison),
18MiB each including history/order/metadata, plus baseline replay7.5MiB; named
buffers43.5MiB plus Worlds/temporary full JSON graphs. Baseline orders need no
additional buffer: normalized expected whole-view already contains every strict
map/order bit; actual current allowed orders/ID telemetry persisted separately.
No unbounded event accumulation; status call list<=8. Streaming baseline span
reader checks base/new length,count,range/overlap and reads only first3 records.

8GiB total exact8589934592B partition:

- Stage routine ceiling7918845952B (includes stream header).
- Boundary/input routine134217728B.
- Terminal536870912B, with1048576B final-summary reserve INSIDE terminal.

Boundary Evidence cap671088640B/reserve536870912B plus stage ceiling sums to
original TOTAL exactly. Reserve whole record BEFORE writes, no arena growth or
silent drops. Source capacities are payload7864320B, context128, allowed entries
4096; unchanged writer/predicate modules. Actual native sizes not benchmarked.

Future expected input: first3 ordinary common-view delta records from physical001
immutable checkpoint. No native .bin or World deserialization. Current PURE
Rust reader matches independent Python bytes exactly for lengths
4197135/4194823/4194895B; packaged exact7,220,776B prefix is adequate for PURE
reproduction. This does NOT mean fresh original O has been constructed/matched.
Future comparisons use exact normalized whole-World+declared-observation bytes,
including static geometry/model/material, two narrowly typed map-order scopes
and scoped observer ID ONLY. Byte mismatch computed BEFORE fallible evidence
capture; errors and difference retained independently; stop before next tick.

Native snapshots from any future run remain SAME EXACT NATIVE ONLY. This new
binary must NOT load physical001's older .bin outputs. Ordinary comparison
sidecars are not native snapshots or authority to run an experiment.

## Later finalization-only correction (no wire/physics/cap change)

Shared `finalize_result` is called by the REAL ignored harness and opaque PURE
fixtures. On returned primary final-write error OR ordinary unwind, it first
clears the retained `accounting_complete` flag, then attempts guarded best-effort
fallback containing the corrected result and original write error. Prior run,
control, boundary, recorder and terminal classifications remain untouched.
Caller prints this same Value and retains its exact nonzero assertion condition.
Fallback error/unwind is independent; already-written primary bytes may remain
partial/stale, not an IO-atomicity claim. RED proof d0b1327 preceded fix42a59c5;
see `ORIGINAL05_STAGE_FINALIZATION_CORRECTION.md`. No stage capture executed.
