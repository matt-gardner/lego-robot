# Combined training profile — collision preparation is the main bottleneck

**The original run was slowest in Rust contact preparation; two routed physics
fixes have now been adopted and remeasured in the actual combined loop.** A local
sampler fix also removes unused post-action work without changing emitted actions.
Cache-only reduced observed steady core wall ~14%; the separate exact-bounds
phase reduced it a further observed ~18% versus its own cache-only controls.
These are small nonrandomized runs with explicitly reported trajectory/GPU
variation, not percentages to multiply. Fixed-action native tests isolate the
physics effect: 4.872→3.349→2.403 s with exact physical/contact/grading digests.
Model action sampling (~206 ms/decision) is now the next owned bottleneck.

## What actually ran

`scripts/profile_rust_combined_training.py` wraps the production closed-loop
entrypoint, not an unrelated concurrent renderer:

1. Actual SmolVLA action sampling consumes fresh 320×240 wrist images/history.
2. Production action units/limits decode into six absolute-radian Rust targets.
3. Native 0.4 steps **200 ticks at dt=0.5 ms** per decision in the supported
   20-object mixed scene, then cold post-state contacts/diagnostic grading run.
4. The new returned state is named/FK-mapped, actual GL segmentation labels are
   generated, and actual Metal 64-spp RGB is rendered for the next observation.
5. Every two decisions a real batch-2/history-4 MPS forward/backward/AdamW update
   consumes actual live-render tensors; loss/gradient/weight-change/input hashes
   are verified. No additional freezing, feature caching, geometry reduction,
   lower spp, stored-image fallback or task-success assertion is involved.

Each bounded run has 12 training decisions / six actual updates, then two
separate-family policy/physics decisions. Supervision is explicitly nonexpert
scripted temporal targets for **performance only**, not qualified task learning,
policy-gradient RL or an admission bypass. Native data are stepped anew during
every decision; this is not the earlier captured-state SFT test. Production
freeze policy stays 103,491,801 trainable / 350,165,184 frozen parameters.

Every launch uses persistent owned `sync_gpu_dashboard.py --local
--launch-command prepared.json`, max 600 seconds, with a successful first refresh,
20-second heartbeat and terminal receipt. No matching trainer is retried or
restarted to attach monitoring. Prepared argv/cwd/env are archived in each named
`$DATA/outputs/<run>/` folder; own `src` and isolated native04 site-packages precede
the unchanged shared Torch/MPS stack. Source native commit is
`bd056ee321babcdf843e123fe4191717308f8e8b`, binary SHA
`b04eae8707057fe1ed5042a7fc3cab0d7c69abe099bc3da3ae5633fda2e86703`.
No old02/03 snapshot is migrated.

## Timing method and populations

The recorder tracks actual nested wall stages, native per-step counter deltas,
MPS same-stream events for model subpaths, synchronized render scene/trace/readback,
actual image-transfer/hash/preprocess timings from the production loss function,
per-decision memory and process RSS. Baseline is serial: queues and IPC are zero;
no worker or overlap is invented. MPS events are read after the sampler's existing
completion wait, not by inserting a host synchronization at every denoise step.

**Do not sum parent and child stage durations.** Primary production critical cost
is exactly the sum of nonoverlapping `total_decision_seconds` plus complete
optimizer `step_seconds`, on TRAIN decisions **3–12** and their five updates.
This excludes two warmup decisions/the first update, evaluation, initial setup,
final exact-reset replay proofs and separately reported progress-JSON I/O. It
includes the whole actual per-decision physics→camera→policy workload and its
amortized data/model/optimizer cost. Secondary settled-contact population is
TRAIN decisions **7–12**, predeclared after baseline native attribution showed
initial solver transients disappearing by decision six.

Scene/model startup and the two exact snapshot/action/grade replay checks are
reported, not silently deleted to claim production speed. Initial setup overlaps
the first observation; it must not be added again to a table already containing
all observations. Train and evaluation families have very different physical
costs and are not pooled for steady-state claims. Dynamic GPU/native/contact
variation and non-bitwise-deterministic Metal pixels prevent a strict identical-
trajectory A/B claim; the action-math parity probe below is separately exact.

## First measured bottleneck and routing

Initial run `rust-combined-profile-v1-baseline`: managed exit 0 in 30.22 s,
instrumented total 23.74 s, six real finite-gradient/changed-weight updates;
20.24-second heartbeat already showed four completed updates. Nonoverlapping
whole-program categories (including startup/transient populations here):

| Category | Count | Wall |
|---|---:|---:|
| Rust action + post-grade | 14 | 5.032 s |
| Policy decisions | 14 | 4.132 s |
| Complete SFT batches | 6 | 2.683 s |
| Fresh observations | 16 | 2.457 s |
| Exact same-build reset/action/grade replay validation | 2 | 4.973 s |

Remaining setup/import/report time is not assigned to a kernel without evidence.
The replay checks are real validation overhead, not production throughput.
All exact replay/grade checks and actual model input boundaries passed.

Native `profile()` counters are cumulative **wall seconds**; the wrapper
records before/after differences for each real `step(200)`. Cold queries are
separately timed and not included in those seven counters. Across 14 actions:

- Native step wall: **5.029 s**.
- Pile narrow-phase/row preparation: **4.243 s (84.4%)**.
- Solver: 0.453 s; arm preparation: 0.213 s; remaining native stages much smaller.
- TRAIN narrow-phase remains roughly **344–354 ms per action** across all 12
  states, while solver work falls from ~89 ms to ~6.7 ms after decision six.
  TRAIN late total physics is ~361 ms/action, mostly this repeated narrow work.
- The different evaluation family is ~42 ms/action; pooling it would hide the
  training workload's bottleneck.

A concrete request was routed to physics owner
`06f31cca-3789-4f48-8023-c910d0752d24`, with exact portable initial qpos, executed
absolute-radian action tape, XML/asset paths, native/source identity, measured
seven-stage deltas and a falsifier. No Mac snapshot was passed as Linux-reset-
compatible. The owner reproduced Linux original step 4.487 s / narrow 3.782 s
(84.3%), then inner-instrumented an exact-physical/contact-digest-matching run.
Their measured breakdown identifies repeated dynamic polygon preparation:
2.105 s, SAT leaf pairs 0.830 s, clipping 0.174 s; 6.846 million polygons /
41.24 million vertices / 82.64 million edges were repeatedly prepared.

The requested candidate is an **immutable local geometry/topology cache**, not
simplified collision shapes, relaxed solver settings or annular0.5 scope changes.
The owner preserved exact pose-composition/floating order and tested per-tick
state/contact parity, cache identity/lifecycle and snapshot behavior. Parent
merged/published the cache-only candidate as `c6d8a8f3a9f8bddd7771e2112229258a30fbaebb`
and the separate exact-bounds candidate as `82f46f033d775243e630fbc88d0f3c9ce30b0144`.
This performance session built separate Mac environments and actually remeasured
the combined workload after each adoption; results follow below. The route was
not marked done merely on finding the hotspot or receiving a peer claim.

GIL fact: current native step/cold query methods hold the Python GIL. This serial
baseline has no worker queues; GIL-release/actor-learner overlap is not claimed
as a fix or requested without a measured need and a preserved policy protocol.

## Training-owned fix: stop computing outputs the control caller discards

Production `sample_actions_entity` originally does all ten flow denoising steps,
then performs another **full prefix + suffix transformer pass** and tracking head
to produce future boxes/depth/visibility. This combined control caller only uses
tuple element zero, the actions already computed before that final pass.

Detailed same-quality baseline `rust-combined-profile-v1-sampler-baseline`, TRAIN
decisions 3–12 (ten samples), measured GPU-stream spans per decision:

| Real sampler work | GPU-stream span |
|---|---:|
| Vision/language/entity prefix embedding | 48.44 ms |
| Prefix transformer prefill | 19.30 ms |
| Ten denoising suffix transformer calls | 143.25 ms |
| Unused final full tracking transformer | **30.77 ms** |
| Tracking head | 0.103 ms |

These spans are children of sampler wall time and are not added to it.
The declared hypothesis was removal of ~12% of sampler work, with no action
change; a robust >5% whole-pipeline gain was explicitly a separate falsifiable
claim because native work dominates.

The additive `return_tracking=False` flag returns `(actions,None,None,None)`
immediately after the unchanged denoising loop. Default remains `True`; all
normal tracking consumers and all SFT computation remain unchanged. It does not
cache model features, freeze anything, reduce flow steps or change image quality.
CPU tests verify the default API, exactly equal action output, unchanged denoise
counts and no tracking computation in the opt-out path.

The actual MPS variant also runs a startup-only paired probe: the **same actual
live inputs, model and fixed noise** through full and action-only modes must
produce **bit-identical action tensors**, otherwise timing stops. It passed in
both variant runs; ten denoising steps and all parameter counts stayed unchanged.
The extra probe is excluded with the two warmup decisions, not hidden in steady
figures. Every compared run has six finite/nonzero-gradient weight updates.

## Remeasurement and honest variance

All compared runs use 64 spp, 320×240, batch 2, history 4, same source scenes,
initialization seed and physics/control settings. Two sampler-instrumented
baselines and two variants give **20 measured TRAIN decisions / ten measured SFT
updates per condition**, plus their excluded warmups and separate evaluation.
Order was baseline/variant/baseline/variant; this is small and not randomized.

| Run suffix | Sampler mean, TRAIN3–12 | Core / decision, TRAIN3–12 | Core / decision, TRAIN7–12 |
|---|---:|---:|---:|
| sampler-baseline | 257.62 ms | 958.32 ms | 913.03 ms |
| actions-only | 203.82 ms | 878.42 ms | 843.53 ms |
| baseline-repeat | 306.70 ms | 1049.04 ms | 947.62 ms |
| actions-only-repeat | 210.58 ms | 864.03 ms | 826.02 ms |

Descriptive pooled means: sampler wall −26.6%, primary core wall −13.2%.
**Do not attribute all of that to the removed 30.77 ms pass.** Other GPU and native
stages varied too. The earlier, less-instrumented first baseline had 905.73 ms
core/decision, only ~3.0% above the first variant. Thus the original conservative
>5% whole-pipeline claim was not established by that initial comparison. The
certain result is elimination of measured dead GPU work with exactly preserved
action math; a larger end-to-end benefit remains subject to variability and the
subsequent native optimization. No learning or generalization conclusion
follows from these benchmark losses/updates.

Each repeat's actual batch-boundary PNG was reloaded and its normalized tensor
SHA compared exactly to both recorded render output and actual forward-input
provenance. This is now a real consumed-input preview, not a separate proof render.
The complete input checks remain active in all variants; no speedup is obtained
by removing provenance, grading, reset checks or clipping invalid segmentation.

## Artifacts and reproduction

All named suffixes above are under `$DATA/outputs/rust-combined-profile-v1-*`.
Each includes its prepared command, PID/identity receipt, trainer log, 20-second
mirror/status and six-update terminal log. Detailed event lists and raw/native
counter deltas are in `live_input_training.json` → `combined_profile`; final
`combined_profile.json`, snapshots and PNGs also live in the independent
checkout's corresponding `outputs/<run>/` directory and are archived for handoff.

`scripts/summarize_rust_combined_profile.py` and focused tests compute the defined
nonoverlapping populations, reject quality/freeze-policy changes and retain
startup/proof/eval separately. Initial sampler comparison is
`outputs/rust-combined-profile-v1-comparison/summary.json`; the separate native
comparisons are `outputs/rust-combined-profile-v1-{cache,bounds}-comparison/summary.json`.
Progress I/O and queue/IPC statements remain explicit. Source/wheel changes stay
separate tracked interventions; the next model-projection profiling loop is not
claimed implemented or finished merely because the native loops succeeded.

## Corrected controlled cache-only adoption: complete

The first native pair exposed a profiling callback bug: the parameter-hash hook
patched the defining module, not the trainer's already-imported function alias.
Both empty dictionaries were explicitly NOT treated as weight evidence. The hook
was corrected, a regression test added, and all later comparisons require three
nonempty sampled initial fingerprints (action-output, history-motion and entity-
numeric projection weights), actual config, source hashes and renderer geometry/
profile fingerprints to match before policy use. A matching fingerprint is not
a claim that every model parameter was hashed. The fixed cache-only phase ran
original/cache/original/cache under the same final profiler, with actions-only
sampling constant, 64 spp, batch 2 / history 4 and 12+2 decisions/six updates.

| Cache-only run suffix | Managed wall | Core/decision | Physics/decision | Sampler/decision |
|---|---:|---:|---:|---:|
| native-base-verified | 28.68 s | 888.75 ms | 405.68 ms | 222.67 ms |
| native-cache-verified | 25.42 s | 715.75 ms | 256.47 ms | 202.21 ms |
| native-base-verified-repeat | 27.82 s | 844.67 ms | 390.05 ms | 199.96 ms |
| native-cache-verified-repeat | 25.79 s | 777.67 ms | 292.97 ms | 224.25 ms |

Twenty measured train decisions and ten measured updates per condition. Means:
core **866.71→746.71 ms (−13.85%)**, physics **397.87→274.72 ms (−30.95%)**;
sampler 211.32→213.23 ms and SFT batch 373.81→372.61 ms were essentially unchanged.
Managed means 28.25→25.60 s; replay proof cost was separately 4.96→3.35 s.
Independent fixed-action replay on these Mac binaries gave native step
**4.872→3.349 s**, with exact full state/cached+cold-contact and grade digests.
Fresh cache binary: `b58591cb5300c72dda558c2114531d07f260741d4df086e0411453ed878dd0f4`,
source c6d8a8f3 above; 30 Rust and exact cold-source/reset checks passed.

### Seeded render differences were measured, not hidden

Actual render seeds are **1108+frame index**, fixed in all conditions. Saved
initial qpos/camera and static geometry/profile fingerprints match. A startup-only
repeat of the same pose/seed still differed in only 2–3 uint8 channel values by
one level (normalized MSE 1.33e-10–2.00e-10). Cross-build initial RGB differences
were 1–2 channel values by one. The repeated diagnostic render is never substituted
for the actual first policy image. Thus fixed seed does not imply bitwise Metal
render determinism; the precise backend rounding cause is not asserted.

One cache run and one original repeat happened to have identical initial RGB
SHA `59217f...`; matching initial sampled weights/config/noise then produced the
same full action SHA `f0ca3a...` across native builds. Other tiny RGB differences
produced different action hashes. Within-run same-input/noise action-only parity
is exact; cross-run action/trajectory equality is NOT claimed. Fixed-action
physics replay, not pretending those trajectories are identical, is the causal
isolation for engine correctness and component timing.

## Separate exact-bounds adoption: complete

The second candidate retains the same exact vertex-AABB rejection test but moves
it before unnecessary world-normal/edge preparation, preserving original leaf
IDs and clipping/Parry call populations. It is not approximate bounds, an epsilon
change, reduced geometry, relaxed solver quality, new annular shapes or a GIL
change. New isolated Mac source 82f46f0 above, native binary
`b3d27ee76ad95b870b68bc9c8eba5c933296d8cc2f7ee38482b17252f068ef5c`.
32 Rust, exact 40-body cold-source/reset and logged-action parity checks passed.
All worlds/snapshots are fresh same-build 04; old environments remain intact.

| Bounds-phase run suffix | Managed wall | Core/decision | Physics/decision | Sampler/decision |
|---|---:|---:|---:|---:|
| bounds-control (cache only) | 26.34 s | 827.49 ms | 337.60 ms | 229.15 ms |
| native-bounds | 25.13 s | 661.24 ms | 194.82 ms | 207.25 ms |
| bounds-control-repeat | 25.92 s | 776.69 ms | 297.60 ms | 215.63 ms |
| native-bounds-repeat | 22.98 s | 653.91 ms | 192.90 ms | 203.98 ms |

Again twenty measured train decisions / ten updates per condition. Means:
core **802.09→657.58 ms (−18.02% observed)**, physics **317.60→193.86 ms (−38.96%)**,
narrowphase 201.74→132.23 ms. Managed means **26.13→24.06 s (−7.95%)**;
instrumented body 19.72→16.77 s. Replay proof cost stays separate, 3.81→2.51 s.
Sampler also varied 222.39→205.61 ms and contact/solver populations differed, so
not all observed 18% is assigned to the engine. First-raster/source/weight controls
and one-level pixel variation are retained exactly as in the cache phase.

Independent identical-action native replay isolates the second change:
**3.349→2.403 s** (1.393×); original→bounds **4.872→2.403 s** (2.027×).
Across all three binaries, full physical/cached+cold-contact digest is exactly
`eed4d33ce7277dc0b66cfc106604002aec08d4d5406502504256373ceac1956c`
and actual-grade digest exactly
`c11167647eba0f9f430e1e64bd6d0dcc3713e8fad008e72b06d56686329272ec`.
This is the scoped stored 14-action case, not universal physics certification.

The remaining combined costs are now roughly model sampling **206 ms/decision**,
physics **194 ms/decision**, and SFT **375 ms/batch** (about 187 ms amortized per
decision). Denoising transformer spans account for ~130 ms of sampling. The next
owned investigation was whether repeated expert projections of the fixed prefix
within those ten denoising steps were materially redundant. No cross-decision or
optimizer-step feature reuse, SFT change or default behavior change was assumed.

## Prefix projection candidate: measured and rejected as too small

The first `projection-probe` failed before any optimizer update because tiny
per-linear MPS event pairs produced an invalid timestamp ordering error. That
receipt/log is preserved; it is a profiling failure, not a model or physics
failure. The corrected `projection-probe-v2` used only two coarse timing events
around a bounded replay of the actual projection group. Focused regressions
ensure invalid timing is never reported as zero cost or a speedup, and changed
prefix values reject the invariance claim before timing.

The successful monitored v2 completed all six real updates. Actual cross layers
1,3,...15 each performed K and V projection ten times: 16 distinct FP32 linears,
input [1,313,320], weight [320,320]. All 80 cross-layer prefix cache/key/value
object identities stayed stable, and first/last inputs AND outputs were bitwise
equal for all 16 projections. A warm coarse replay of 20 complete groups took
8.82 ms: an isolated diagnostic estimate of 4.41 ms for the ten groups in one
sampling call. This is not an exact critical-path attribution; warm locality and
instrumentation differ from the interleaved transformer.

That estimate is only ~2% of sampler wall / ~0.7% of combined core, so the proposed
complex KV memoization was NOT implemented. Mathematical invariance alone does
not justify an optimization with insufficient measured materiality. The next
measurement is actor-only same-call batching of four real history images in the
vision encoder (~46 ms total prefix embedding), default off, with strict actual
MPS action parity on both initial and mixed history. No SFT or image quality
change, stale feature reuse or gain is claimed in advance.

## Same-call history vision batching: rejected on actual MPS parity

The default-off profiling prototype batches the four actual history images into
one encoder call, then restores their original order through the unchanged prefix
builder. It retains no features across calls and does not change SFT. CPU tests
cover row ordering for actor B=2, fresh inputs/weights, eval/no-grad guards and
exception-safe restoration. These structural tests are not numerical MPS proof.

`rust-combined-profile-v1-vision-batch-trial` failed the strict bitwise action
criterion at the first initial-history decision: all 1,600 action elements
(shape 1×50×32) differed, maximum normalized absolute difference
**0.07165229320526123**. Both calls used the same actual image tensors and fixed
noise; the failure JSON preserves their hashes, action hashes and initial
parameter probes. The managed job exited 1 after 11.69 seconds, with **zero
optimizer updates and no optimized acting**. Consequently there is no
mixed-history proof or speedup result. No tolerance relaxation, retry, hardware
fault attribution or learning claim is warranted. The candidate is REJECTED;
source is preserved only as a default-off measurement prototype.

The durable trial directory under DATA/outputs contains the failure JSON,
initial input PNG, exact runtime source snapshot, prepared launch and failed
monitor receipt/log. The next scope is CPU-only assessment of two independent
pinned-0.4 native workers with a synchronous deterministic barrier. Any future
actor-B2/SFT-B4 GPU workload must be identical between serial and parallel modes
and is a NEW workload, not a speedup comparison against the single-env baseline.

CPU assessment is now complete: see `rust-worker-overlap-assessment.md` for the
exact synchronous two-worker protocol, measured IPC/startup/memory, fixed-tape
physical/history/grade parity and prospective same-workload GPU comparison plan.
No GPU trial was launched for that assessment; its CPU barrier gain is not an
end-to-end training speedup.
