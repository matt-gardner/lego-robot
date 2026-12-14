# Scene-update attribution: metadata cache rejected before implementation

## Decision

**Do not implement the proposed immutable-metadata cache.** Its measured entire
eligible block is **0.732 ms per ten-image B4 request set**, versus the
**13.639 ms predeclared materiality threshold**. Even perfect elimination is
only **0.107% of the measured complete B4 update**, before cache lookup or
invalidation cost. Including the separate 0.116 ms appearance check does not
change that conclusion. No threshold relaxation or optimization was performed.

The actual dominant scene-update bucket is the installed Mitsuba
**`SceneParameters.update()` API: 110.320 ms for ten calls**, about **91.1%** of
the 121.101 ms instrumented scene-update wall. That is not evidence that all
108 ms from the earlier diagnostic was Python or an isolated BVH kernel.

## CPU preflight and predeclaration

The source is the **last actual B4 batch** in
`rust-new2env-sft-data-diagnostic-v1/live_input_training.json`: samples
(10,env0), (10,env1), (11,env0), (11,env1), each history4. Exact request sequence:

- env0 frames 7,8,9,10; env1 frames 7,8,9,10;
- env0 frames 8,9,10 (hits),11 (fresh);
- env1 frames 8,9,10 (hits),11 (fresh).

CPU-only compilation/FK checks matched every request's recorded qpos, state ID
and camera hashes, source XML, static geometry and renderer profile. CPU dirty
counts predicted **44 visible geoms per image**, 16–19 changed transforms/image,
14–17 changed mesh geoms/image, and 25–28 unchanged geoms/image. No native world,
physics step, policy, optimizer, Metal render or GL context was created by this
preflight. The normal parent visual model is constructed with `render=False`.
The selected native04 extension hash is checked against the source identity;
there is no ABI upgrade or old snapshot interpretation.

Before the Metal job, `cpu_preflight.json` froze the source/config hashes and
criterion: eligible metadata must cost at least BOTH **2% of full B4 update**
and **10% of scene-update wall**. Prior measured reference means were 681.9556
ms/full B4 and 108.5099 ms/scene update. The threshold is therefore
**13.639112 ms**, a perfect-elimination upper bound, not an expected speedup.
The Metal process recomputed and required exact equality to the completed CPU
preflight, including the criterion and source bytes, before rendering.

## One bounded render-only Metal job

`rust-scene-update-metal-v1` completed exit 0 in **3.259 s managed wall**. Because
this bounded job ended before twenty seconds, the mandatory persistent launcher
recorded the initial running heartbeat/refresh and terminal completed heartbeat;
there is no fabricated periodic twenty-second event. Dashboard optimizer steps
remain **zero**. Actual render-pass counts and PNGs establish the work performed.

One main-thread Metal renderer, actual **320×240, 64spp**, original geometry,
materials, profile, seed1108+frame and source poses. **No model load, policy
inference, optimizer, native stepping, feature cache or quality change.**

Two explicitly declared passes each replay all sixteen recorded history
requests through the original bounded per-env image-source cache, producing ten
fresh images and six hits. Baseline then instrumented, each starts from the same
actual env1 post-observation12 pose. Three additional genuine priming renders
initialize scene/material state and restore the second pass's initial pose.
Total: **23 freshly rendered PNGs**, no stored-RGB substitution. The baseline
pixels are retained only for bounded output comparison, never supplied instead
of a fresh render. All requested unique images are rendered in both passes.

The diagnostic wraps original `_update_scene` statement groups with host timers
and counters, forwards original parameter write objects in original order, and
adds an explicitly measured `dr.sync_thread()` after `parameters.update()`.
Removing only diagnostic AST nodes reconstructs the original method AST
**exactly**, including arithmetic, branches and statement order. CPU tests also
check forwarded object identity, same resulting parameter values/transforms,
changed/unchanged branches and exception restoration. Production
`pathtrace_recordings.py` is unchanged:
`e21b5da17e249fd3dd55b223fecbe257f48b22d39b3a605a18ac44ca1f6f6af8`.

## Actual scene-update substage totals (ten fresh images)

| Stage | Calls | Total ms |
|---|---:|---:|
| Static name/material/prefix/roughness/appearance construction | 440 | **0.732** |
| Appearance dirty check and writes | 440 | 0.116 |
| Per-state pose construction/comparison | 440 | 0.881 |
| Changed-state transforms and tensor/parameter writes | 174 | 6.931 |
| Camera/setup/transform write | 10 | 0.494 |
| **Mitsuba `parameters.update()`** | **10** | **110.320** |
| Diagnostic post-update synchronization | 10 | 0.077 |

Actual counts match CPU predictions: **440 geom visits**, **174 changed / 266
unchanged**, zero dirty material groups. **368 parameter writes**: 164 vertex
position, 164 vertex normal and 40 sensor/transform writes. No change was skipped
because it was small: dirty decisions remain exact array equality, not epsilon.

A subsequent **CPU-only** rotation inventory found **all 154 changed mesh
occurrences have changed rotation matrices**; none are translation-only. A
proposal to omit their normal updates based on presumed pure translation is
therefore unsupported for this request set. The additional position/normal
writes are the renderer's original primitive/device-shape path, not missing
mesh counts.

The explicit final sync is tiny, suggesting little already-submitted work is
pending when the API returns in this case. It does NOT prove that the API's
110 ms is CPU-only or measure isolated GPU/BVH kernels. It may synchronously
notify/rebuild geometry and evaluate queued device expressions internally.
Scene/update/readback host boundaries can change with added synchronization;
do not assign asynchronous work twice or call a changed trace span a speedup.

Baseline full render total was 300.739 ms (scene125.519, trace169.099,
readback6.090 ms). Instrumented full render total was 298.322 ms
(scene121.101, trace171.140, readback6.054 ms). **No causal performance difference
is claimed** from this single sequential pair, especially with inserted timing,
proxy, sync, process/backend variation and PNG bookkeeping. PNG writes are
outside the measured original-render wall but remain diagnostic process work.

## Observer and output limits

Measured stack/event/counter bookkeeping is **0.440 ms** across the instrumented
pass. This is partial: Python context/proxy dispatch, timer perturbation, source
rewriting/setup and artifact serialization are not completely isolated. No
corrected throughput estimate or negative-overhead claim is inferred from the
slightly lower instrumented wall. Nested scopes are retained; do not sum them
with whole render or scene-update totals.

Fresh pair output comparisons: **3/10 bitexact**, seven pairs differ by one or
two uint8 channel values at most one; **eight changed channels total**. Every
actual baseline/instrumented PNG and hash is preserved. The unchanged original
AST and prior tiny renderer variation do not grant bitexact output proof here.
No relaxed tolerance, precisely diagnosed numeric cause, renderer optimization
acceptance or learning claim follows from those small differences.

## Next hypothesis, not implementation

The static-metadata cache has failed materiality and is rejected. The remaining
measured target is **inside the public Mitsuba parameter-update call**.
Read-only inspection of installed `mitsuba/python/util.py:187–234` shows:

1. Candidate-key JIT-identity/dirty checks.
2. Scheduling all scene parameter keys with `dr.schedule`.
3. Bottom-up `node.parameters_changed(keys)` notifications, including possible
   scene acceleration rebuilds documented by the API.
4. A final `dr.eval()`.

Installed source SHA256:
`2955eedb979d0a1063998a14e66898a82c9e8f11d4350cb1d2e924be17227cdc`.
It was **not modified**. The hypothesis is that node notifications/geometry or
acceleration work and/or final JIT evaluation dominates, rather than immutable
Python names or colors. This diagnostic does not split those internal buckets.
A coordinator-scoped backend API substage probe is needed before proposing a
safe optimization; avoid bypassing notifications, dropping dynamic geometry,
changing transforms/operators, global JIT settings, cache hacks or lower spp.
Any implementation would still need strict quality/output evidence plus a
matched actual full-pipeline comparison, not this render-only timing.

## Artifacts and checks

- Source: `scripts/profile_scene_update.py`,
  `src/so101/control_model/scene_update_probe.py`.
- Reaggregation: `scripts/summarize_scene_update_profile.py`.
- CPU preflight: `outputs/rust-scene-update-cpu-preflight-v1/preflight.json`.
- Durable run: `DATA/outputs/rust-scene-update-metal-v1/`: prepared launch,
  preflight, exact source archive, actual recorded input source, full JSON,
  `scene_update_attribution.json`, 23 actual PNGs, receipt/log and report.
- CPU regression suite: **26 passed**; no native subagents or global/shared
  environment edits. No trainer/worker remains. Previous training/performance
  runtime archives and failures remain untouched.

All GPU work used owned persistent `start_command` running
`sync_gpu_dashboard.py --local --output DATA/outputs/RUN --job-id RUN
--launch-command DATA/outputs/RUN/prepared.json`. Exactly one render-only GPU job
was launched for this scope; no additional training campaign or sweep.
