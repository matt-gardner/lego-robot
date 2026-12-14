# Mitsuba update internals: opaque callbacks dominate, not final dr.eval

## Result

The single authorized render-only Metal diagnostic supports the predeclared
hypothesis: **direct `parameters_changed` callbacks total 106.641 ms of
109.367 ms complete `parameters.update()` wall — 97.51%**. The notification loop
including those callbacks is 107.509 ms; do not add it again.

The largest observed boundary is **ProjectiveCamera.parameters_changed**:
**57.812 ms across ten calls**. Mesh callbacks total **45.124 ms across 164**.
This is NOT evidence that all scene-update time is BVH construction, final
`dr.eval`, immutable Python bookkeeping or exclusive camera computation.
These compiled callbacks remain opaque and may evaluate/wait for queued work.
No optimization, cache, notification suppression or changed render operator was
implemented.

## Predeclared test and identical workload

CPU preflight pinned source, package/binary identities, original update AST and
exact geometry/profile/poses before the only GPU job. Hypothesis H1:

> Bottom-up parameters_changed callbacks own at least 50% of complete measured
> parameters.update wall; a fraction below 0.5 falsifies H1.

The result uses the **sum of disjoint direct callback types**, not their parent
loop, so nested timing cannot inflate support. No post-result threshold change.

Same immutable actual last-B4 request set from the previous diagnostics:
16 history slots, **ten fresh images and six existing per-env cache hits**;
unchanged geometry/materials, 320×240, 64spp, seed1108+frame. Native04 source
poses only, **zero native steps, model calls or optimizer updates**. One renderer,
baseline then instrumented pass, plus three actual priming renders: **23 fresh
PNGs**, no stored-RGB substitution, no dropped unique requests. All ten successive
fresh camera hashes differ exactly from their predecessor, including the first
from the priming pose; a stale/unchanged-camera shortcut is not supported.

Managed job `rust-backend-update-metal-v1` completed exit 0 in **3.248 s**.
It is shorter than twenty seconds: initial running and terminal completed
heartbeats/mirrors are preserved; no fake periodic 20-second event. Dashboard
optimizer-step count is truthfully zero, with real render-pass/PNG counts logged.
No additional GPU experiment or sweep was run.

## Internal API timing — ten fresh images / ten updates

| Boundary | Calls/visits | Total ms |
|---|---:|---:|
| Complete parameters.update API | 10 | **109.367** |
| Candidate-key/JIT dirty checks | 10 API calls; **0 candidate keys** | 0.024 |
| Schedule all parameter values | **3,890 keys** | 1.604 |
| Prepare bottom-up work list | 10 | 0.047 |
| Notification loop (contains callbacks below) | 10 | **107.509** |
| ↳ ProjectiveCamera callback | 10 | **57.812** |
| ↳ Mesh callback | 164 | **45.124** |
| ↳ Scene callback | 10 | 2.745 |
| ↳ Shape callback | 30 | 0.961 |
| Clear dirty bookkeeping | 10 | 0.023 |
| Final dr.eval | 10 | **0.032** |
| Separate diagnostic post-update sync | 10 | **0.011** |

There are **214 node callbacks**. Their concrete exposed Python types and
ordered host durations are recorded, not invented native-kernel names.
`optional_mapping_writes` is also timed (0.0028 ms total, no mapping passed).
The four direct callback rows sum to 106.641 ms; notification-loop residual is
~0.868 ms. API/loop/callback rows are nested, not additive. The 97.51% direct
fraction exceeds the frozen 50% falsifier without relying on parent-loop overhead.

Observed callback order remains original bottom-up order. In each update the
mesh/shape callbacks occur before the projective-camera callback, followed by
the scene callback. Scheduling already happened before notifications. A callback
can trigger JIT/evaluation or wait for work associated with earlier nodes. Thus
**57.812 ms is an opaque API boundary, not isolated sensor math or proof of a
particular Metal/BVH kernel**. A tiny final eval/post-sync does not mean no device
work occurred earlier.

The outer renderer probe still observes 440 geom visits, 174 changed / 266
unchanged and 368 parameter writes (164 position, 164 normal, 40 transform/sensor).
The previous CPU inventory found all 154 changed original mesh occurrences rotate;
there is no evidence to skip normal writes. Metadata remains immaterial (~0.780
ms here), consistent with the earlier predeclared rejection.

## Exact process-local instrumentation, not installed-library changes

Pinned installed cohort: **Mitsuba 3.9.1 / DrJit 1.5.0**. Six files are hashed in
CPU preflight and rechecked after the Metal job, exactly unchanged:

- Mitsuba `python/util.py`, alias extension, core extension and Metal RGB extension.
- DrJit `__init__.py` and extension.

All full hashes are in `preflight.backend.identities` and the final identical
`backend_identities_after`. util.py SHA256:
`2955eedb979d0a1063998a14e66898a82c9e8f11d4350cb1d2e924be17227cdc`.
The camera plugin was additionally identified **after** the run as
`plugins/perspective.dylib`, SHA
`393d404d4fdefa48ca5528dff434bb83922aa99047198a39fd9eaefeb825aba8`;
this auxiliary post-run pin is not retroactively called a preflight check or
source-level callback trace.

Only an instance's `update` method in the owned process is temporarily replaced
with a compiled diagnostic copy. Original candidate filtering, mapping writes,
private value lookups, schedule order/values, sorted bottom-up notification order,
`node.parameters_changed(list(keys))` arguments, returned original node/key
objects, clear operations and final eval remain intact. Removing diagnostic AST
nodes reconstructs the original method AST exactly.

The copy is compiled inside an isolated class-name context to retain Python's
original `_SceneParameters__get_value` mangling. No actual installed class,
source file, shared environment, library, global configuration or access control
is changed. The instance attribute is deleted/restored exactly on success/error,
including an already-existing instance override. Original renderer statements
and the separately reported post-update sync are unchanged from the outer probe.

CPU tests compare full operation/argument trace and return identities, including
optional mapping writes, dirty/unchanged candidates and callback list mutation.
They verify callback failure short-circuits clearing/eval as before and restores
hooks. An initial CPU test caught that the diagnostic `__scene_update_probe`
global itself is class-mangled; its namespace alias was fixed **before any GPU
launch**. That test failure is retained, not a hidden GPU retry.

## Observer and output limits

Measured partial bookkeeping: backend **0.581 ms**, outer renderer **0.499 ms**.
These are nested in their containing API/render walls. They do not completely
isolate Python context/proxy dispatch, timers, compilation/setup, extra artifact
serialization or scheduling perturbation. Source identity rehashing after the
run costs ~5.70 ms process work, outside reported render measurements. No causal
speedup or corrected-throughput estimate follows from baseline/instrumented wall.

Whole ten-image original render calls were 304.195 ms baseline and 305.270 ms
instrumented. Only one sequential pair was authorized; this is attribution, not
a benchmark of an optimization. Added synchronization must not become a proposed
production optimization.

Actual fresh output pairs: **4/10 bitexact**, remaining six differ in 1–3 uint8
channel values by at most one, **11 channels total**. Every baseline/instrumented
PNG and hash remains preserved. No tolerance relaxation, numeric root-cause
assertion, accepted renderer change or task-learning claim is made.

## Actionable next hypothesis and boundary

The remaining measured target is the **compiled projective-camera and mesh
notification paths**, not public Python final eval or metadata. Before any
optimization, a backend owner would need to distinguish their internal
transform preparation, JIT compilation/evaluation, synchronization and geometry/
acceleration work using source-level/native tooling on this pinned cohort.
Current installed camera implementation is an opaque compiled plugin; the
Python `ad/projective.py` module is not assumed to implement that callback.

Do not drop camera notifications (all ten camera poses change), alter callback
ordering to move apparent time between buckets, suppress geometry/normal writes,
cache stale features, change math operators/quality, edit the shared library or
infer BVH ownership. Native-source/backend profiling or a source-isolated build
needs a new bounded coordinator scope. No such change or extra job occurred.

## Artifacts and validation

- `scripts/profile_scene_update.py --backend-detail --backend-reference ...`
- `src/so101/control_model/backend_update_probe.py`
- `scripts/summarize_scene_update_profile.py`
- **29 focused CPU tests** including nested-summary non-double-counting.
- Durable `DATA/outputs/rust-backend-update-metal-v1/`: exact prepared launch,
  frozen CPU preflight and prior/source input copies, source archive, installed
  util.py copy and identities, full JSON, `backend_update_attribution.json`, all
  23 fresh PNGs, receipt/log and report/bundle. All trainer processes are gone.

The required owned persistent dashboard launcher was used. Previous f8601eb
and earlier performance runtime archives/results remain untouched. Data-layer
appearance/consumer/validation readiness is a separate blocked scope; this job
neither promotes data nor fits normalization nor performs training.
