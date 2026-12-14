# Combined training profile — collision preparation is the main bottleneck

**The real combined run is slowest in Rust contact preparation, followed by model
action sampling.** A training-owned fix removes an unused post-action transformer
pass without changing the emitted actions. It has been run and remeasured; the
physics owner is separately fixing the larger collision-preparation bottleneck.
Native-cache adoption and its combined remeasurement are still pending, not
claimed complete.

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
The owner is preserving exact pose-composition/floating order and will test
per-tick state/contact parity, cache identity/lifecycle and snapshot behavior.
Parent owns merge/publication. This performance session owns adopting the
verified candidate into a new isolated Mac environment and remeasuring the same
combined workload. Finding/routing the bottleneck alone is not completion.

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
pending dominant native optimization. No learning or generalization conclusion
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
startup/proof/eval separately. Current comparison is
`outputs/rust-combined-profile-v1-comparison/summary.json`. Progress I/O and
queue/IPC statements remain explicit. Source/wheel cache changes are separate
tracked interventions; this document is a checkpoint, not a claim that the
physics route has already been adopted or the profiling loop is finished.
