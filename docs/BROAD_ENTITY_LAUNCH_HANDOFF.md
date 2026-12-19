# Broad dense entity policy: staged, not launched

Studio data paths below are relative to `/Library/MgardnerWeb/private/data/lego-robot-data/outputs`. Implementation through `10cc8ec74253ad9f95fefca9d54b7c7e938b5f6b` is on `helper/entity-live-admission`. No stock two-camera checkpoint belongs to this experiment.

## What can be reused

- Exact candidate membership, source exceptions and rollout-independent task evidence: `entity-broad-task-decision-20261219-a/task-decision.json`. The adjacent `collection/staging-receipt.json` lists all 34 recordings (16 VIEW, 10 PUSH, 6 GRASP, 2 PLACE), 30 seed families, 36 segments and 6,733 eligible starts. Source grades are unchanged. This receipt is **not** broad training admission.
- Frozen split, train-only scaler and input hashes: `entity-broad-task-decision-20261219-a/collection/{collection,split,normalization}.json`. Normalization used 8,675 training rows, zero validation rows. Do not mix prior optimizer/scaler state with this cohort. Preserve every frozen validation family and known shared prefix, including the two prior holdouts.
- Four representative real dataset sample checks: `entity-broad-live-sample-check-20261219-b/summary.json` and the per-record files beside it. These verify the original four-image, visible-gold tensor boundary only. They are not broad model forwards, optimizer updates, rollouts, or evidence for a one-image actor.
- The original trainer exposes independent `--dense-first-hit-labels` and `--dense-wrist-graph-reuse` options; full-quality RGB, fresh pose/seed and the blind actor boundary remain intact. Mixed-scene update accounting is implemented. No two-worker renderer or scene-block sampler is part of production training.

## What must happen before launch

1. Resolve the direct four-wrist-image constraint versus the relayed one-current-image request in the originating task. Also specify the current-box contract: wrist-visible gold vs an independently grounded causal planner box. An external-camera click is not a wrist box; hidden simulator geometry is not an allowed substitute.
2. Implement and verify the chosen contract in training, held-out validation and rollout. Keep recorded state/previous applied actions and 50 future targets separate from actor inputs. Verify real consumer compatibility on the actual resulting cohort. Version the contract and its evidence. Do not reuse the five-row qualification digest or mutate its receipts.
3. The old `scripts/stage_entity_real_run.py` and `require_dense_qualification()` are pinned to the historical five. Do **not** use the old prepared spec, fabricate admission files, or simply relax assertions. A new phase needs its own cause-specific, provenance-bound admission path, output directory and retention policy.
4. Reconcile running processes. Launch exactly one `python -m so101.train_entity_sim` through the persistent `scripts/sync_gpu_dashboard.py --local --launch-command` path. Verify the first 20-second mirror. Keep a current checkpoint and one independently verified fallback; no additional trainer or unrelated workload changes.

## First claims a successor may make

- Actual step 1: verify saved model/Adam state, nonzero parameter change, actual new recording read, digest and independent `checkpoint_receipt.json`. Under the current candidate split and seed 61000 the unmodified sampler predicts `B-broad-1773-view`, frame 29/tick 484. That prediction is not a checkpoint; re-evaluate it if configuration changes.
- Step 5 and every five updates: publish actual held-out membership/set ID, supervised components, cold/warm timing and measured throughput. Do not splice the old validation curve into the new one. Closed-loop behavior needs a separate evaluation.
- Until then the latest verified training checkpoint remains the historical step 25 at `original-entity-real-20261219-b/training/training_state.pt`, SHA-256 `3f448d96b457a652b9f13116fd1e3c7c8212e70c2ed434af6e835dae0581a9af`. Its step-25 validation did not complete. Do not restart the five-only run.
