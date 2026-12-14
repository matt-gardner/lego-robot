# CPU-only native-worker overlap assessment (pinned 0.4)

## Decision and scope

Two independent physics workers materially overlap on this native Mac. In the
final counterbalanced CPU assessment, two-env barriers averaged **398.12 ms
serial versus 208.82 ms parallel** (1.907×, 47.55% less CPU barrier wall).
Excluding the first two barriers in each condition: **376.20 versus 199.73 ms**
(1.884×, 46.91% less). This is **not an end-to-end training speedup**. No renderer,
model, MPS work, SFT, GPU trainer or asynchronous actor was launched here.

The rejected vision-batching candidate stays rejected. Its strict actual MPS
failure is preserved separately; worker overlap does not rehabilitate it.

## Exact measured protocol

Implementation: `scripts/assess_rust_worker_overlap.py`; summary:
`scripts/summarize_rust_worker_overlap.py`.

- Native Mac host, own checkout `training/rust-state-reader-v1`; shared Python
  executable only. Child command-local `PYTHONPATH` puts own src and isolated
  `/tmp/lego-training-engine04-bounds/.venv/lib/python3.12/site-packages` before
  shared packages. No install/configuration/GIL/engine edits, no 0.5 adoption.
- Both workers assert **legophys 0.4.0**, native SHA256
  `b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c`.
- Each condition launches the **same topology of two subprocesses**, neither
  detached. Processes remain alive across 12 barriers, then stop and join.
  Timeout/error cleanup terminates and joins all children. Pipes have framing,
  bounded frame sizes, and exactly one outstanding action per environment.
- Every worker freshly compiles the original supported 20-object mixed scene
  from portable initial qpos, never a foreign or same-build snapshot. XML hash
  `192dc9f799df034c4a03b0bda5cb5b31ef50c732b9218bfb61c3218e3ab9836b`.
  MuJoCo is used by the MJCF importer only; a runtime tripwire rejects `mj_step`.
- Env0 gets the 12 recorded training commands from
  `rust-combined-profile-v1-baseline`; env1 gets the distinct 12-command tape
  from `rust-combined-profile-v1-native-bounds`. Both start with that tape's
  own initial qpos and named target `brick_11`. Each action is six joint targets
  and **200 Rust ticks, dt=0.0005**. Worker checks every command and pre-tick
  against its fixture. Exact per-env command hashes are respectively
  `9111e4ad389010d0d1f2cacd01262c374ad9c0c9e4179e969add26973ba37488` and
  `53c952907e4db72f7941b77c631398ea9da3c87dc27d5a7e65fbee80abeb2b4e`.
  These are replayed measured policy commands, not fresh actor outputs.
- **Serial:** send env0, receive its complete result/telemetry, send env1,
  receive its complete result/telemetry; barrier ends.
- **Parallel:** send env0 then env1 before receiving; receive env0 then env1;
  barrier ends only when both results are decoded. Next barrier cannot start
  early. Same environment ordering in both modes; no stale or asynchronous
  policy, no optimizer or rendering overlap invented.
- Conditions are **serial, parallel, parallel, serial**. Each uses fresh worlds
  and the identical per-env fixture. This small counterbalance is evidence for
  this fixed workload, not a confidence interval or universal scaling law.

Mapping is sent once at readiness. Every actual action response transports
clock/tick/dt, joint position/velocity, all body and arm poses/velocities, cached
and cold pile/arm/self contacts, jaw loads/balance, solver contact methods, actual
retained-lift diagnostic grade, peak, native identity and seven profile deltas.
It also carries bounded **four-frame state + executed-action history**. This
conservatively repeats full state/contact records and the newest state; it is
not a tiny joints-only serialization benchmark. Parent can reconstruct qpos for
fresh FK/camera from poses/joints and the once-sent mapping. No RGB is fabricated
or transferred: a future parent retains/render images itself. Camera geometry,
label cost, tokenization and image/model transfers remain unmeasured here.

Exact initial and post-barrier state/history/grade/peak digests match across all
four conditions (96 measured per-env results, 72 compared to their respective
reference results). Profile/time fields are deliberately excluded from physical
equality. Commands and full fixture are preserved, not just aggregate hashes.
This establishes serial/parallel replay equivalence here, not task learning,
corpus admission, cross-build snapshot portability or new physics certification.

## Final measured evidence

Final directory: `DATA/outputs/rust-cpu-worker-overlap-v3/`.
Earlier v1/v2 CPU measurements are also retained, not cherry-picked away. V1
added initial interval/payload measurements; v2 added transport-only probes and
current RSS; v3 separately times proof hashing and reports first/steady phases.
Across v1/v2, all-barrier serial/parallel means were about 404/207 ms and
414/205 ms, respectively. Their source hashes are in their receipts; v3 source
is archived byte-for-byte and is the authoritative protocol above.

| Condition | Both-ready startup ms | First 2 barrier mean ms | Last 10 mean ms | All 12 mean ms |
|---|---:|---:|---:|---:|
| serial 0 | 375.87 | 491.57 | 368.43 | 388.95 |
| parallel 1 | 372.67 | 255.65 | 197.74 | 207.39 |
| parallel 2 | 373.50 | 252.88 | 201.71 | 210.24 |
| serial 3 | 391.52 | 523.87 | 383.97 | 407.29 |

Per-worker native step means were 191.94/201.34/203.28/200.91 ms in that order;
child scene-load means were 216–224 ms. The two measured native step intervals
overlap **2.375 and 2.392 seconds** across the 12 parallel barriers, versus exactly
zero in serial. Timestamps use the same host's system-wide monotonic clock.
**Do not sum child step durations and call the sum critical-path wall.** Parallel
children were slightly slower on average than serial in v3; CPU scheduling/host
variation is present. No claim of superlinear native acceleration is needed.

Per real response (ranges of condition means):

- Full framed DTO payload: **47,347–47,348 bytes mean, 49,540 bytes max**;
  state alone 9,652 bytes, four-frame history 37,153 bytes. Requests ~183 bytes.
- Native readback + real grade/history assembly: **1.62–1.78 ms** per child.
- Response JSON encode **0.531–0.585 ms**; response pipe write/flush
  **0.009–0.014 ms**; parent response decode **0.286–0.322 ms**.
- These are nested portions of the measured barrier, not extra totals to add.
  Receive waits include native compute, so they are not labelled IPC latency.
- After the real tape, 20 transport-only probes per worker freshly serialize the
  last full DTO (no physics/grade/actor, no reuse as a policy observation).
  Roundtrip includes request, full response and telemetry. Condition medians
  **0.823–0.905 ms**, p95 **0.874–1.066 ms**. JSON serialization dominates:
  request encode ~0.004–0.005 ms, child decode ~0.005–0.007 ms, response encode
  ~0.512–0.576 ms, parent decode ~0.256–0.285 ms. The residual ~0.049–0.055 ms
  includes pipe scheduling, framing, validation, timers AND telemetry; it is
  **not** a measurement of pure one-way wire latency.
- Child current RSS after barriers: **438–440 MB each** (decimal); peak RSS
  **511 MB each** includes startup compilation. Parent ~29 MB. Summed process
  RSS is not unique/PSS memory because shared library pages can be counted
  twice. No GPU or model-memory measurement is implied.

Startup, proof and steady costs are distinct. Parent audit hashing of actual
results costs **12.84–13.87 ms per condition**, outside barrier timing; final
cross-condition hash-list comparison ~0.0095 ms. Initial-state readback/hashing
is included in startup. Whole condition wall (startup, barriers, digest audit,
RSS subprocesses, transport probes and cleanup) is 5.151/2.957/3.000/5.375 s.
Detailed native stage deltas, per-child intervals, framing timings and all stderr
logs remain in `measurement.json` and worker logs (v3 worker stderr is empty).

Final harness source SHA256:
`bfcdfd8421326256f20f00c22973929e117c9588b466c299ec9bad8eb3b347be`.
Portable fixture SHA256:
`0a30eb0ba2420f57d62bdf3d39f09388ae5768fa4e319f5741e3fa19d6af7927`.

## Reproduction (CPU only)

Choose a **new output directory**; existing evidence is never overwritten.

```sh
cd /tmp/lego-training-fourstreams
DATA=/Library/MgardnerWeb/private/data/lego-robot-data
PYTHONPATH="$PWD/src" /Users/matt/lego-robot/.venv/bin/python \
  scripts/assess_rust_worker_overlap.py \
  --source "$DATA/outputs/rust-combined-profile-v1-baseline" \
  --source "$DATA/outputs/rust-combined-profile-v1-native-bounds" \
  --data-root "$DATA" \
  --native-site /tmp/lego-training-engine04-bounds/.venv/lib/python3.12/site-packages \
  --output "$PWD/outputs/NEW-CPU-OUTPUT"
PYTHONPATH="$PWD/src" /Users/matt/lego-robot/.venv/bin/python \
  scripts/summarize_rust_worker_overlap.py \
  outputs/NEW-CPU-OUTPUT/measurement.json \
  --output outputs/NEW-CPU-OUTPUT/summary.json
```

## Exact prospective GPU protocol — not launched or approved by this report

Actor batch2 / SFT batch4 is a **NEW capacity workload**. Compare its serial and
parallel native-worker modes against each other, not against the prior single-env
actor-B1/SFT-B2 benchmark. In both new modes hold fixed:

1. Two fresh pinned04 worlds, fixed per-env seed/scene/initial qpos, identical
   initial model/optimizer/RNG state and renderer configuration (320×240, 64spp,
   same geometry and labels, seeded fresh cameras), unchanged trainable set,
   physics settings, history4 and ten-step real SmolVLA sampler. Keep accepted
   actions-only sampler behavior; rejected vision batching remains OFF.
2. At each barrier, the parent renders both **returned current states**, performs
   all real FK/labels, transfer/tokenization and one actor-B2 inference, and
   assigns each real action to its named environment. This is the same actor
   call/order/configuration in both native modes. No policy/optimizer/camera
   concurrently consumes a partially advanced environment.
3. Dispatch these two commands serially or concurrently as measured above; wait
   for both and preserve (barrier, env0, env1) sample/history order. No next actor
   call before both states and fresh observations are ready. No frozen/stale
   features, speculative actions, dropped steps or asynchronous policy lag.
4. After every two barriers, perform the same one real **SFT B4**
   forward/backward/AdamW update on the four ordered transitions in each mode.
   Twelve barriers mean 24 transitions and six updates in BOTH modes. Keep eval,
   clipping, normalization and target provenance fixed; no held-out fitting.
5. Measure nonoverlapping barrier/update core, plus startup and parity/replay
   proof separately. Also measure actual actor-B2/SFT-B4 costs, camera/labels,
   copies/tokenization, synchronization, parent/child memory and bounded queues.
   Verify real steps, real updates, heartbeat and terminal receipt through the
   mandatory persistent dashboard launcher. Do not start a GPU experiment until
   the coordinator has received this CPU evidence and directs the next scope.

For fixed-tape CPU physics alone, observed saved time is **189 ms per two-env
barrier** (176 ms in last-ten means). Previous *single-env* combined measurements
put physics near 194 ms/action, sampler near 206 ms/call, SFT near 375 ms/B2.
Thus overlap targets roughly one of the two serial physics intervals, **not** the
sampler/SFT work. If other costs were unchanged and contention absent, a future
two-env barrier might save roughly 0.18–0.20 s; total percentage requires actual
new-workload measurement. Do not double the known actor-B1 cost, assume actor-B2
is free, reuse B2 optimizer timing as B4, or claim model/Metal speedup from this
CPU test. Unified-memory bandwidth, Metal/CPU contention, renderer ownership and
extra model activations can reduce or erase the benefit; not assessed here.

Between the proposed two modes, synchronous ordering and update schedule cause
**no intended learning/data-order change**. Batch sizes, transition count and
optimizer sample grouping DO change versus the historical single-env workload;
learning equivalence to that workload is neither assumed nor claimed. Tiny
renderer differences previously observed also mean fresh closed-loop trajectories
need not be cross-run bitexact: fixed-tape native parity and within-call input/
action checks must remain distinct from empirical training comparisons.
