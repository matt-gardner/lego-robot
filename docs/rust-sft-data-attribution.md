# Single SFT B4 data/render attribution — measured before optimization

## Result and boundary

The authorized **one** managed diagnostic completed six real updates and 24
actual policy transitions, with a 20-second heartbeat at four updates and terminal
exit 0 after 26.884 s. Both environments replayed their twelve executed actions
with exact state/contact/velocity/peak/grade parity. Actual actor-B2 actions-only
parity, consumed images and real B4 gradients/weight changes passed.

This is the SAME NEW two-env actor-B2/SFT-B4/history4/320×240/**64spp**/ten-step
sampler/pinned04 protocol, parallel synchronous workers, one main-thread model
and Metal renderer. Normalization, seed, sampled initial parameters, trainable
set and renderer configuration remain fixed. Added opt-in host instrumentation
changes source identity; **do not compare this run's whole wall causally against
the old profiler or call it an optimization**. No feature cache, geometry/quality
change, skipped label, fewer fresh unique images or changed model operator.

Five post-first-update batches average **303.276 ms data time**:

| Cost | ms / B4 update | Interpretation |
|---|---:|---|
| Actual unique-image render total | **275.575** | 90.9% of data wall |
| ↳ Scene update | 108.510 | Nested part, host submission/update wall |
| ↳ Path trace/eval/sync | 160.914 | Nested part, actual 64spp tracing |
| ↳ Readback/bitmap conversion | 6.034 | Nested part |
| Everything outside renderer | 27.701 | Difference from complete data wall |

**Do not add nested rows to the renderer total.** The trace has not been made
cheaper; this measurement locates the actual cost. On average 9.6 unique images
are rendered per included update, so approximately 11.30 ms scene update,
16.76 ms trace and 0.63 ms readback per fresh image. Device work may be submitted
inside scene update and waited inside tracing: these are host boundaries, not a
claim to isolated GPU kernel ownership.

## Counts, state/history and labels

Each B4 batch requests exactly **16 history image slots**. Fresh/coalesced counts
for the six updates are **4/12, 8/8, 10/6, 10/6, 10/6, 10/6**. Startup padding and
overlap between consecutive samples explain the first two counts. Coalescing is
the existing bounded per-update/per-environment exact pose-key cache, discarded
every update. No extra inter-update or inter-environment coalescing was added.
The included five batches therefore average 9.6 fresh images, not 10 or 16.

Independently timed SFT data spans (nested where indicated):

- State restore + FK: **4.450 ms**, actual `mj_forward` alone **4.261 ms**;
  existing production records measure mapping at **4.459 ms**. There is no
  MuJoCo dynamics; `mj_step` remains a hard error.
- Four dataset items: **289.995 ms total**, including their sixteen image
  requests **287.030 ms**. Residual dataset/history/label-array construction
  excluding child image requests: **2.965 ms**.
- Existing tensor-preprocess records: **6.828 ms**. This field includes the
  production per-image hash; it is not pure tensor arithmetic. Exclusive image
  request residual after measured restore/render/hash children is **2.813 ms**,
  also including cache lookup/hit metadata, key creation and instrumentation.
- Collation: **1.268 ms**. Two dataset constructors: **0.125 ms**; rebuilding
  dataset normalization bookkeeping is not the material 300 ms bottleneck here.
- GL label assembly/segmentation during SFT data: **zero actual calls**, counted
  by scoped wrappers rather than assumed. The dataset consumes actual pose-keyed
  labels already recorded at the control observation. Main-thread control still
  performed **80 GL segmentation calls** across ten steady barriers, **164.734
  ms total** inclusive context/FBO/render/readback. No required labels are skipped
  or replaced, and GL work is not wrongly attributed to SFT data.

## Instrumentation, transfers and audit costs

The new probe uses only host timers/counts and exception-safe scoped method
wrappers, default OFF (`--sft-data-detail`). No additional device synchronization,
render invocation, model call, RNG call, tensor mutation or cached feature is
introduced. It retains metadata only, not extra image tensors.

Measured new stack/event bookkeeping is **0.0536 ms per included update**.
Startup-only 500-call no-op calibration observed ~**0.303 microseconds added per
wrapped call**. Neither number is the full causal observer effect: active checks,
patch setup/restore, snapshot aggregation, extra JSON serialization and clock
perturbation are not completely isolated. No no-probe A/B or corrected-throughput
claim is made from the one authorized run.

Existing input-provenance instrumentation is material and separately reported:

- CPU image hashes **9.202 ms** across 25.6 calls/update: 9.6 fresh-image hashes
  plus all sixteen consumed-slot checks. The outer verify call **5.043 ms** is
  nested in that total; do not add it again.
- Independent collated-batch hash **5.254 ms**. Thus these distinct data hash
  spans total ~**14.456 ms**, not renderer or label cost.
- During real supervised forward: actual image upload/sync **0.488 ms**;
  device input hash/readback **6.410 ms**; image preprocessing/tokenization/other
  transfer **5.168 ms**; prepared-input hash/readbacks **22.770 ms**; separate
  actual forward-boundary hash/readbacks **22.710 ms**. These hash checks prove
  consumption at different boundaries; they are instrumentation, not model
  math or a 50 ms image upload. They remain enabled and unchanged.

Model forward/backward/AdamW and actual camera/model inputs are unchanged. GPU
stream durations remain separate from host traces; nested spans are not added
to the nonoverlapping control+full-update core.

## Native persistence and protocol proof

The additive `7ab0698` fix is exercised here: every one of **24 transitions** has
all seven raw native stage-delta values and identical named values persisted
through the normal episode JSON. Native mean wall deltas per action (all 24,
not the steady SFT population): narrowphase 137.562 ms, solver 37.517 ms,
arm preparation 15.932 ms, residual integration/pile projection 8.048 ms,
arm geometry projection 1.796 ms, broad/nonpair 0.217 ms, joint projection
0.0061 ms. These are parts of native child steps, not extra critical-path time
and not GPU kernel durations. Cold observation queries are excluded.

Replay proof wall is separate: children report 2.227/2.699 s, performed
concurrently. MPS current/driver allocations remain 3,353,067,776 /
7,358,054,400 bytes. Parent peak RSS ~4.295 GB; end current RSS ~2.001 GB, workers
~448/452 MB. Accounting views overlap on unified memory; do not sum them as
unique physical memory. All child/trainer PIDs are reconciled after exit.

## Candidate hypothesis — no optimization implemented

The dominant measured root is **fresh 64spp rendering**, not dataset creation,
FK, CPU-to-MPS upload or repeated labels. Path tracing is ~161 ms/update and
scene update ~109 ms/update. Lowering spp, removing geometry, skipping fresh
images, stale feature reuse or dropping required labels is not an option.

A bounded candidate to investigate is **exact immutable renderer metadata
preparation**, preserving the same sequence of dynamic transforms and parameter
updates. Current `FrameRenderer._update_scene` re-reads per-geometry names,
material IDs, kinds, shape prefixes, appearance tuples and profile constants
inside every image update before its existing dirty-transform checks. Static
metadata could be prepared once with explicit invalidation when the existing
scene configuration/material/profile changes, without caching images/features
or changing floating model operators. This is a hypothesis, NOT evidence that
such Python work owns all 108 ms or that caching it will be material. The actual
`parameters.update()`/acceleration-update and transform-submission portions are
not split by this diagnostic and may dominate instead.

Before implementing a performance change, a separately scoped bounded substage
probe should distinguish immutable Python bookkeeping from real dynamic scene
updates, establish materiality, then require unchanged geometry/material/camera/
quality/seed plus strict same-input output checks. Any changed numeric operator
or cross-request render reuse needs its own falsifier; the rejected vision
batching experience must not be repeated with relaxed tolerances. An accepted
candidate would still need a matched full-pipeline comparison, not this one
attribution run. **No further GPU launches or optimization sweeps were run.**

## Reproduction and artifacts

Implementation: opt-in additions in `scripts/profile_rust_two_env_training.py`,
`src/so101/control_model/sft_data_probe.py`; summary:
`scripts/summarize_sft_data_probe.py`. CPU regressions cover unchanged return
values, inactive phases, nested timing semantics, per-env coalescing identities,
measured GL calls and exception restoration. **24 focused tests pass**.

Durable `DATA/outputs/rust-new2env-sft-data-diagnostic-v1/` contains exact prepared
argv/env, runtime source archive/hash verification, trainer/worker logs, actual
initial/B4 input PNGs, full JSON, Chrome trace, terminal/sync receipts,
`data_attribution.json`, report and checkpoint bundle. It was launched by owned
persistent `start_command` running the required local dashboard launcher.
Use a new output directory for any approved future run. The old `92783b1`
four-run runtime archive/results are untouched; this diagnostic is not backfill.
