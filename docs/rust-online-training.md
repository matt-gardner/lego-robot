# Native Rust closed-loop training diagnostic

`scripts/train_rust_online.py` advances **fresh Rust dynamics from actual production
SmolVLA model actions** between observations. It is not the earlier eight-state
prerecorded-state SFT test. The loop is:

1. Map named Rust objects and six arm links into the same compiled visual scene;
   verify FK and free-joint address parity; compute current visual entity labels.
2. Render 320×240, 64 spp with `metal_ad_rgb`. Feed history 4, encoded states and
   **previously executed policy actions** into production `sample_actions_entity`.
3. Unnormalize using fixed statistics from the training command fixture only.
   Run production `bounded_policy_action`: first five encoded joints are degrees,
   gripper is 0–100 percent, then decode into absolute six-joint radians. Arm
   corrections beyond the production refusal threshold raise; gripper clipping
   remains possible and its maximum encoded correction is logged.
4. `World.control(goal_radians)` then `World.step(ticks)`. At 10 Hz with the mixed
   scene's dt=0.5 ms, each action is exactly 200 Rust ticks. Observe/render the
   new returned state, not the command trace's next recorded state.
5. Every two decisions, freshly render the visited history states and make a real
   MPS AdamW update through production `supervised_batch_losses`. Optimize **only
   `action_loss` for the present scripted target**. Do not optimize auxiliary
   future labels or future teacher actions: the executed policy action differs
   from the teacher, so those would not be valid counterfactual labels.

## What the objective means

This is **online-collected, nonexpert scripted-target SFT**, not policy-gradient
RL, accepted demonstrations, or a task-learning proof. Scripted targets from an
old fixture are temporal commands, not a corrective expert queried at each
visited state. Thus even a lower training loss would not establish better control.
The pretrained production freeze policy is unchanged (103,491,801 trainable,
350,165,184 frozen), not full-backbone fine-tuning. No extra freezing, feature
caching, toy policy, arbitrary image labels, CPU fallback, checkpoint export,
admission record or qualified training output is used.

The entrypoint requires explicit `--benchmark-only-allow-unadmitted` and a fresh
repository `outputs/<run>` destination. It supports the known 20-object mixed
fixtures only; catalog-wide coverage is not claimed. Qualification/admission is
not bypassed for production training. A qualified-data campaign is still blocked
on accepted data and compatible native snapshot provenance.

Both training and evaluation scenes are preflighted before loading the policy.
Scene XML hashes must match command fixture provenance; explicit flags, plugins
and flex scenes are refused, in addition to the installed canonical compiler's
shape, filter, actuator and unsupported-constraint guards. `mujoco.mj_step` is
patched to raise throughout the entrypoint. MuJoCo only compiles and supplies FK
and visual labels. Metal RGB hashes are checked against observation history;
prepared tensors are observed at `sample_actions_entity`, and training tensors
at actual `forward_entity` on MPS. Training history uses executed policy actions,
never unexecuted teacher targets. Batch-local identical-history render reuse is
cleared every optimizer update; stored RGB input is forbidden.

## Reset, contacts and grading

Every episode saves an initial binary snapshot plus SHA256 and exact package /
native-extension SHA256 identity. Foreign version/build snapshots are refused.
Reset verification restores a separate same-build world, replays the **executed
model actions**, and requires exact mapped observations, final object/arm state,
clock and grade parity. It does not substitute replay results for live rollout.

The diagnostic grader matches the entity evaluator's **5 cm lift, bilateral jaw
contacts retained for one second, and no wrong-object lift** rule, but uses cold
Rust overlap queries at post-correction returned poses. It is explicitly not
canonical corpus admission, a force-closure test or an unsupported-hold test.
Native contact object IDs are one-based (`mapping.body_ids`), unlike zero-based
`poses()` array indices; static table ID zero must never count as a target grip.
Jaw link indices are 4/5. Integer observation counts avoid floating accumulation
at the one-second threshold. Cached `jaw_loads` are separately named last-solver
pre-integration force estimates, not post-pose geometry or calibrated sensors.
Solver peaks and MuJoCo contacts never grade a Rust rollout.

Evaluation uses a different scene family, no optimization, and the same locked
training normalization. Success is reported separately from loss. The short
horizon and single held-out family are only a bounded diagnostic, not a useful
estimate of task-learning generalization.

The verified host still uses installed **legophys 0.2.0**. Linux data producer
0.3 snapshots are deliberately incompatible: do not copy Linux wheels or assume
portability. A deliberate native wheel build/upgrade, fresh same-build snapshots,
and reset/task/scene validation are required before moving to 0.3. Portable
kinematic rows alone do not establish equivalent episode resets.

## Managed launch

Use the existing persistent 20-second managed mirroring path. From the independent
checkout (or the final merged repository), with the correct native interpreter:

```sh
PYTHON=/Users/matt/lego-robot/.venv/bin/python
DATA=/Library/MgardnerWeb/private/data/lego-robot-data
RUN=rust-online-training-v1-$(date +%Y%m%d-%H%M%S)
mkdir -p "$DATA/outputs/$RUN"
"$PYTHON" - "$DATA" "$RUN" <<'PY'
import json, sys
from pathlib import Path
repo = Path.cwd().resolve()
data = Path(sys.argv[1]).resolve()
run = sys.argv[2]
traces = data / 'lego-canonical/piles/sft/50d51bd1-continuous-grasp-v2-unwalled/full/traces'
prepared = {
    'argv': [sys.executable, 'scripts/train_rust_online.py',
             '--data-root', str(data),
             '--trace', str(traces / '01e402dc24012e1894a0289fe5ef5ae76a61e21232d1e25191428b543c8e40c5.json'),
             '--eval-trace', str(traces / 'e4788182720d6ffd401311e71bb201f58ae09aa84d7128541549c24e13e1e3ef.json'),
             '--output', str(repo / 'outputs' / run), '--decisions', '20',
             '--eval-decisions', '20', '--samples', '64',
             '--benchmark-only-allow-unadmitted'],
    'cwd': str(repo),
    'env': {'PYTHONPATH': str(repo / 'src'), 'HF_HOME': str(data / 'hf'),
            'HF_HUB_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
            'PYTHONUNBUFFERED': '1'},
    'max_seconds': 600,
    'log_root': str(repo / 'outputs' / run),
}
(data / 'outputs' / run / 'prepared.json').write_text(json.dumps(prepared, indent=2))
PY
"$PYTHON" scripts/sync_gpu_dashboard.py --local \
  --output "$DATA/outputs/$RUN" --job-id "$RUN" \
  --launch-command "$DATA/outputs/$RUN/prepared.json"
```

Run the final launcher as an owned persistent background command in Dockyard.
Verify first `sync_status.json` refresh, subsequent 20-second heartbeat AND actual
optimizer updates. Reconcile matching PID/command identity before any retry.
Never start a bare trainer, detach a process, or use a five-minute cron. Mirror
`live_input_training.json`/`summary.json` are monitored files, not a claim that
an existing dashboard frontend recognizes this new log kind.

## Bounded host results, 2026-12-13

Native Metal/MPS, 64 spp, 320×240, batch 2 / history 4. Shared installed 0.2 wheel
was not changed. Exact native SHA:
`7388466584dc78f2daad4552eb51a6e40f3ecfd7762981e24a01314e0a444c4b`.

- `rust-online-training-v1-20261213-214556`: six real policy transitions and three
  optimizer updates, then **failed** because the selected evaluation family was
  not a supported 20-object fixture. Receipts/logs preserved; original PID gone.
  Fix: preflight both scenes before training and choose a verified 20-object
  held-out family. This failure is not counted as a completed evaluation.
- `rust-online-training-v1-20261213-214649`: six training transitions, three real
  updates, twelve evaluation transitions. Same-build reset/state/grade replay
  passed for both episodes. Managed launcher completed in 24.99 s.
- `rust-online-training-v1-medium-20261213-214828`: twenty training transitions,
  ten real updates, twenty held-out-family evaluation transitions. This is a
  moderately longer diagnostic chosen after the short smoke, not a large run.
  Both episodes passed exact reset/state/grade replay. Managed wall 39.25 s,
  instrumented run 31.85 s (startup 3.47 s; replay checking is additional work).
  First heartbeat saw six real updates at 20.23 s, terminal mirror saw all ten.

**Held-out success: false (0/1 task, 2 simulated seconds).** No retained bilateral
lift observations in either episode. Terminal target lift was 1.91 mm training,
2.17 mm held out, far below the 50 mm diagnostic threshold. Encoded boundary
corrections reached 159.11 / 52.07 training/evaluation (gripper percentage clipping
is allowed by the production boundary); these are not unconstrained valid-action
rollouts. This diagnostic demonstrates loop plumbing, not learned grasping.

All ten updates had finite nonzero gradients and changed action-output weights:
loss range 0.951–10.083, gradient norm range 34.64–173.08, per-update max weight
change 9.25e-6–1.01e-5. Losses are not monotone and are not an evaluation metric.
The final MPS driver allocation was 5.33 GB (not a sampled peak).

| Medium-run stage | Measurement |
|---|---:|
| Model action inference, training / evaluation mean | 351.0 / 360.4 ms per decision |
| Rust action physics, training / evaluation mean | 105.2 / 19.9 ms per decision |
| Fresh observation render, training / evaluation mean | 91.2 / 118.4 ms |
| Observation scene update, training / evaluation mean | 60.5 / 58.0 ms |
| Observation path trace, training / evaluation mean | 29.7 / 59.4 ms |
| Observation readback, training / evaluation mean | 0.81 / 0.85 ms |
| FK / visual labels, training / evaluation mean | 5.84 / 5.14 ms |
| Optimizer batch wall, median of nine after first warmup | 462.6 ms |
| Batch data / fresh render, same median rule | 210.9 / 195.0 ms |
| Batch forward / backward / clipping+AdamW, same median rule | 173.3 / 53.0 / 25.0 ms |
| Queue | 0 ms; serial, no prefetch queue |

Inference and physics are now in the actual loop cost, unlike the completed
prerecorded-state SFT microbenchmark. Per-family physics cost differs materially;
there is no universal realtime claim. Batch render histories initially need
2/4 unique states and then 5 per batch of eight slots; this reflects identical
clipped startup/history overlap, not frozen features or cross-update caching.
The next useful bottleneck study is the ~350 ms action sampler plus scene updates,
not image transfer or lower-spp grain hiding. 64 spp is a measured quality baseline,
not a claim of noise-free images. GPU competition was not independently measured;
these bounded serial observations are not a throughput scaling claim.

Artifacts are under `$DATA/outputs/<run>/` (prepared commands, receipts, mirrors,
trainer logs); snapshots and detailed input evidence are under the checkout's
`outputs/<run>/`. The code is independently recoverable through the scoped Git
commit/bundle; runtime state is evidence, not the only copy of the implementation.

Focused tests:

```sh
PYTHONPATH="$PWD/src" "$PYTHON" -m pytest -q \
  tests/test_rust_online.py tests/test_live_rust_input.py
# 13 passed on the native host; optional native-only test skips without legophys.
```

### Existing-log action boundary audit (CPU only)

`scripts/audit_rust_online_actions.py` consumes the existing log and original
training trace; it does not rerun inference, physics or training. Its output is
`$DATA/outputs/rust-online-training-v1-medium-20261213-214828/action_boundary_audit.json`.
Every recorded action's encoded→radians parity passed (2e-7 rad tolerance), and
all pre/post encoded observations matched their stored measured radians exactly.
All scripted fixture commands were inside the canonical joint limits; worst
encode/decode roundtrip error was 5.96e-8 rad. The first five policy joints were
strictly interior to their limits in every recorded transition: **zero arm
clipping**. There were **5/20 training and 6/20 evaluation upper-gripper clips**.
No limits or safety thresholds were changed to get this result.

The gripper's fixed action mean/std were 50.466 / 35.866 percentage points.
Scripted gripper targets spanned 5.004–100% (normalized −1.268…1.381). The largest
policy output was reconstructed as normalized 5.817 → **259.106%** → bounded
**100%** → Rust target **1.7453292 rad**. The measured gripper moved from 54.024%
(0.8626601 rad) to 77.551% (1.3143474 rad) during those 200 ticks; its target was
not substituted for measured state. Held-out raw gripper max was 152.072%
(normalized 2.833). These are out-of-distribution fresh-policy outputs with newly
initialized entity modules and narrow fixture statistics, not a degrees/radians
swap, accepted expert behavior, or a justification to relax limits.

**Historical evidence limitation:** medium-run logs retained bounded per-joint
actions and scalar maximum correction, not the exact raw prediction tensors.
The CPU audit explicitly marks reconstruction: strict interior arm values rule
out arm clipping, and upper-gripper boundary plus scalar correction determines
the raw gripper; inferred arm values have float32 encode/decode roundtrip precision.
It does not pretend to have recovered original raw tensors. The entrypoint now
also records exact normalized prediction, denormalized target, per-joint raw and
bounded encoded values, Rust radians, and measured pre/post joints for the next
useful qualified-data run. No repeated optimizer smoke was launched just to fill
that logging gap. The next campaign requires an actual qualified demonstration
signal and separate held-out evaluation; native 0.3 migration remains explicit.
