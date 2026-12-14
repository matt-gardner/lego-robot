# NEW two-env actual actorB2 / SFTB4 combined benchmark

## Result

With the **same new capacity workload in both modes**, independent native-worker
parallel dispatch reduced observed steady core from **1154.18 to 983.90 ms per
two-env barrier (−14.75%, 1.173×)**. Managed wall averaged **30.65→28.29 s
(−7.69%)**. This is measured end-to-end Rust→fresh camera→real SmolVLA→Rust plus
real SFT, not extrapolated from CPU overlap and **not compared to the historical
single-env/B2 baseline**. Two runs per condition, order S/P/P/S; a small bounded
performance benchmark, not a statistical guarantee or learning result.

All four successful runs completed **24 actual policy transitions and six real
B4 forward/backward/AdamW updates**, with finite nonzero gradients and changed
weights. Every owned launcher recorded a running 20-second heartbeat with 2 or 3
updates, then completed exit 0 with six updates. No duplicate or detached trainer
was used. Native pin remains 0.4 bounds, not 0.5.

## Identical workload and actual protocol

Implementation: `scripts/profile_rust_two_env_training.py` plus
`scripts/native_training_worker.py`; CPU framing/DTO protocol is the previously
assessed `scripts/assess_rust_worker_overlap.py`.

- Two independent fresh native04 worlds, using the same training-source scene
  and initial qpos (two clones, not different held-out families). The scene is
  the explicit supported 20-object mixed fixture. Each worker asserts native
  SHA `b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c`.
- Same shared Python executable with explicit own-src/native04 PYTHONPATH;
  isolated checkout only. Parent compiles visual models/temporary native worlds
  during startup but **never steps** those worlds. All progression and replay
  dynamics are Rust in the two owned child processes. `mj_step` is a runtime
  error in parent and children.
- Main thread owns the **one real SmolVLA model and one Metal FrameRenderer**.
  Each environment has its own visual MjData/GL label context. Their static
  renderer arrays are asserted identical; rendering is sequential on the main
  thread with the shared renderer. Every segmentation call restores GL context
  AND offscreen FBO. No parallel renderer/model copies or stale features.
- At each barrier, two independent history4 inputs are prepared through the
  production controller and concatenated only on batch axis. Every image slot
  is checked against that environment's actual observed RGB; controller state
  and executed-action histories are checked against its own log (not teacher
  labels). One actual sampler call returns shape **[2,50,32]**; first six values
  of action zero are denormalized and bounded by the production boundary.
- Production fresh per-call B2 noise is sampled from the seeded generator.
  First-barrier same-input/noise strict MPS parity verifies accepted actions-only
  sampling against the ordinary full-output sampler. All ten denoising steps
  remain. Rejected vision batching is OFF.
- Serial dispatch sends/receives env0 then env1. Parallel sends both before
  receiving env0 then env1. **This is the only workload/control-flow knob**.
  Both wait for all returned state before main-thread FK/grade checks and two
  fresh 320×240, **64spp** RGB observations. One outstanding request per worker;
  no asynchronous actor, speculative action, optimizer overlap or policy lag.
- Every two barriers, one **real B4 forward** (microbatch4, no accumulation)
  then backward/AdamW uses ordered samples (barrier0 env0/env1, barrier1
  env0/env1). Each environment has an independent OnlineTeacherDataset;
  within-update history render reuse is bounded by the existing batch2-per-env
  limit and is discarded on the next update. Current scripted targets only,
  history contains executed policy actions. Actual collated tensor hashes equal
  recorded fresh renders and actual MPS `forward_entity` inputs. Exact input
  preview: `actual_two_env_B4_input.png` in every successful run directory.
- Normalization is fixed from the original **training trace only**, not fitted
  to visited or held-out states. No expert qualification, admission, checkpoint,
  online RL, held-out task performance or task-learning assertion.

Source trace SHA256:
`2da3a4bc030638294ce56f7009640113aeeccd3051948df4859490cdf1c03c19`. Twelve runtime source-file hashes, model config, seed 64000,
normalization, native identity, renderer profile/static arrays and sampled
initial parameter hashes are identical under a pre-acting reference gate.
Trainable **103,491,801**, frozen **350,165,184**, no additional freezing. Three
initial parameter fingerprints are sampled probes, not a hash of every weight.

Every environment's executed twelve-action tape is replayed in the exact same
native build after training. Full states including velocities/cold and cached
contacts, peak and grades match **exactly** at every replayed transition. Reset
proof is separate from steady timing. No foreign snapshot migration.

## Measured critical path

Primary core is **nonoverlapping complete control-barrier wall + complete update
wall**. Exclude first two barriers and first update in each run, leaving ten
barriers and five B4 updates per run. Do NOT add nested renderer/tokenization/
model child spans to those totals or sum concurrent native child step times.

| Run (S/P/P/S order) | Core ms / two-env barrier | Worker barrier ms | Actor B2 total ms | SFT B4 total ms | Managed s |
|---|---:|---:|---:|---:|---:|
| serial-baseline | 1140.64 | 399.81 | 328.28 | 670.03 | 30.48 |
| parallel | 969.01 | 233.74 | 321.46 | 674.03 | 28.45 |
| parallel-repeat | 998.79 | 246.82 | 332.34 | 680.09 | 28.13 |
| serial-repeat | 1167.71 | 408.43 | 330.83 | 701.55 | 30.82 |

Means: worker barrier **404.12→240.28 ms**, actor **329.56→326.90 ms**, SFT
**685.79→677.06 ms**. Most of the observed 170.27 ms core reduction is associated
with 163.84 ms less worker waiting; not every change is assigned to dispatch.
Closed-loop trajectories differ slightly across runs, so native load and model
variation can affect these means. CPU fixed-tape evidence establishes exact
serial/parallel mechanics separately, not 1.9× end-to-end acceleration.

Individual children average 197.04/199.84/208.53/201.36 ms per native step in
S/P/P/S order. Their actual step intervals overlap 1.687/1.731 s across the ten
parallel steady barriers versus exactly zero in serial. The slower child, not
the average or sum, controls the barrier. Worker state/contact/grade assembly is
1.72–1.78 ms/child, JSON encode 0.59–0.61 ms, parent response decode 0.36–0.37 ms;
responses average 48.95–49.08 kB with realistic four-state/action history. The
separate CPU assessment isolates full transport roundtrip below ~1 ms; a receive
wait of 240 ms here is predominantly computation, NOT wire latency.

Actor input/history/labels/tokenization/transfer+audit costs 49–52 ms, actual B2
sampling/sync 271–280 ms. MPS same-stream spans report prefix embedding ~85–89 ms
and each of ten denoisers ~15.2–15.6 ms. These are nested diagnostics, not a fake
GPU timeline. Host Chrome trace and raw GPU durations are saved separately.

Remaining SFT cost is substantially data/rendering as well as model: fresh
history assembly/render/collate ~307–310 ms, forward/preprocess/sync 281–309 ms,
backward/sync ~55 ms, clipping/AdamW/sync ~24 ms. Post-action FK/labels/two fresh
RGB/history costs ~76–79 ms per barrier. These measured remaining costs are the
next actionable targets; no further optimization or extra GPU experiment was
run after this bounded comparison.

Both-ready/model/render startup averages **11.05 versus 11.58 s** (includes
imports, model loading and initial observations). Concurrent same-build reset
proof averages **2.83 versus 2.93 s wall**. These are NOT steady training core.
Parent peak RSS ~4.29 GB, end current RSS ~2.00 GB; workers current ~447–452 MB
each, startup peak ~507–512 MB. MPS current allocation **3,353,067,776 bytes**,
driver allocation **7,358,054,400 bytes**, identical at final sampling across
four runs. These accounting views overlap on unified memory and must not be
summed as unique physical memory. Queues are bounded to one request/worker.

## Limits and failures retained

- Initial qpos/state/camera, static geometry/profile/quality/source/config and
  sampled weights match. Actual initial RGB differs from the first serial PNG
  by **0–3 uint8 channel values, each at most 1**; normalized MSE at most
  2.0024e-10. No image replacement, tolerance relaxation or cross-run identical
  actions/trajectories claim. Exact reset replay within each run still passes.
- This comparison retains worker step/gather/serialization timings, not the
  seven native stage delta values returned in the DTO; those values are not
  persisted by this new combined adapter. Detailed native counters remain in
  the preceding CPU assessment. No new per-kernel narrowphase attribution is
  invented for these combined runs.
- Hashing/audit and synchronizations remain in both modes. Model/image hashes
  imply real device readbacks; this is instrumented performance, not a claim
  of uninstrumented production throughput. Two runs/mode provide bounded
  observed results, not confidence intervals or universal scaling.
- First attempt `rust-new2env-v1-serial-baseline` failed after 11.20 s with zero
  updates/actor transitions: the harness incorrectly concatenated controllers'
  default `None` persistent noise. Source, initial PNGs, receipt/log preserved.
  Corrected to production fresh B2 per-call noise with a CPU regression, then
  used a **new output directory** and froze source for all four successful runs.
  No hidden retry or changed model/physics/quality criterion.
- Benign-looking duplicate AVFoundation class and LLVM-init warnings are kept
  in trainer logs, not suppressed or diagnosed as model/physics faults.

## Artifacts and reproduction

Durable root: `DATA/outputs/rust-new2env-v2-comparison/`: `summary.json`,
`report.md`, `runtime_verified_source/`, and checkpoint bundle. Individual
`DATA/outputs/rust-new2env-v2-{serial-baseline,parallel,parallel-repeat,serial-repeat}/`
contain exact prepared argv/env, launch PID receipt, trainer log, sync/terminal
status, full JSON, Chrome trace, actual initial/B4 input PNGs and worker stderr.

Every launch used persistent owned `start_command` running the shared Python
`scripts/sync_gpu_dashboard.py --local --output DATA/outputs/RUN --job-id RUN
--launch-command DATA/outputs/RUN/prepared.json`. Do not replay an existing run;
reconcile PID/receipts and prepare a new directory. Non-baseline prepared files
point `--reference-run` at the completed serial baseline for the exact identity
gate. Final verification: **20 focused CPU tests pass**, plus actual four-run
MPS/input/update/replay evidence. No trainer/worker remains running after cleanup.

## Additive post-comparison telemetry repair

After freezing and archiving the `92783b1` experiment, the parent adapter now
copies the DTO's seven exact native wall-delta values into each transition as
both `native_profile_delta_s` (original order) and `native_stage_delta_s` (named).
They therefore survive the normal episode/progress JSON write. A CPU regression
uses distinct per-env values including a near-ULP decimal, checks that the input
DTO is untouched, and verifies exact values after transition→episode→JSON round
trip. All **21 focused tests** pass. No dynamics, action, update, sampler, image
or sample ordering changed. This does not retroactively add missing counters to
the archived comparison or justify another GPU run; its exact runtime source
and reported limitation remain preserved.
