"""Two questions before a long GRPO run (262ce8a1, Jan 1 21:25Z). Alone on the GPU; changes no file of a run.
  odd    which decisions of the kept tries were played with a plan their inputs do not give? Same seed, same noise .15, weights-3 (one cycle later than what played cycle 3: a small difference is normal, a wrong batch stands out).
         As a control the same for cycle 4 (weights-3 played it exactly) with the depth and camera entries emptied as they are missing in the kept files: must give ~0.
  times  what a batch of learning costs in parts (played-4.pt, weights-3), for batches of 8 and 16, and what a batch of 24 decisions costs
usage: grpo_bench.py odd | times"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from grpo_why import KEPT, NOISE, P, ROOT, RUN
import so101.control_model.modeling_entity_smolvla as entity
from so101.control_model import rl_update
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory

W = Path(__file__).parent
EMPTY = dict(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(4, np.float32), entity_depth_valid=np.zeros(4, bool), entity_camera_position=np.zeros((4, 3), np.float32))


def load(name, gb):
    torch.mps.set_per_process_memory_fraction(gb * 1e9 / torch.mps.recommended_max_memory())
    loaded = entity.load_entity_checkpoint(ROOT / 'outputs' / name, 'mps')
    loaded[0].float().eval()
    loaded[0].model.box_to_base = .78
    return loaded


def odd():
    loaded = load('grpo-1/weights-3', 12)
    policy, s = BatchPolicy(loaded, sizes=(8,)), loaded[2]
    z = torch.load(KEPT / 'played-4.pt', map_location='cpu', weights_only=False, mmap=True)
    d = [z['groups'][g][0].decisions[i] for g in (0, 3) for i in (0, 3, 6, 9)]
    like = {k: type(v) if not hasattr(v, 'dtype') else v.dtype for k, v in d[0]['sample'].items()}
    empty = {k: np.asarray(v).astype(d[0]['sample'][k].numpy().dtype if hasattr(d[0]['sample'][k], 'numpy') else np.asarray(d[0]['sample'][k]).dtype) for k, v in EMPTY.items()}
    for title, samples in (('whole inputs', [x['sample'] for x in d]), ('depth, camera and answer emptied', [dict(x['sample'], **empty) for x in d])):
        got = policy.decide(samples, [x['seed'] for x in d], NOISE)[0]
        print('control, cycle 4,', title, 'largest difference to the drawn plan (normalized)', float(np.abs(got - np.stack([x['latents'][-1][:, :6].numpy() for x in d])).max()))
    rows = {r['attempt']: r for r in map(json.loads, (RUN / 'attempts/attempts.jsonl').read_text().splitlines())}
    for cycle in (3, 4, 2):
        found = []
        for f in sorted((RUN / 'attempts/decisions').glob(f'u{cycle}-*.npz'))[:14]:
            a, r = np.load(f, allow_pickle=True), rows[f.stem]
            limits = np.asarray(load_trajectory(P / 'rl-starts-1/data/trajectories' / r['trajectory']).joint_limits)
            samples = [dict(empty, images=a['images'][i], roles=[str(x) for x in a['roles'][i]], task=d[0]['sample']['task'], **{k: a[k][i] for k in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}) for i in range(len(a['seed']))]
            tasks = {x.start: x.decisions[0]['sample']['task'] for g in z['groups'] for x in g[:1]}
            for x in samples:
                x['task'] = tasks.get(r['start'], next((t for n, t in tasks.items() if z['rows'][n]['command'] == r['command']), x['task']))
            for low in range(0, len(samples), 8):
                own = samples[low:low + 8]
                got = policy.decide(own, [int(v) for v in a['seed'][low:low + 8]], NOISE)[0]
                for k, chunk in enumerate(got):
                    i = low + k
                    last = (np.asarray(a['history_action'][i])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                    plan = decode_joints(decode_actions(np.asarray(chunk, np.float32), last, s), limits)[:a['plan_rad'].shape[1]]
                    found.append((float(np.degrees(np.sqrt(np.square(plan - a['plan_rad'][i]).mean()))), f.stem, i, float(a['time_s'][i])))
        v = np.array([x[0] for x in found])
        print(f'cycle {cycle}: {len(v)} decisions, plan apart median {np.median(v):.2f} deg, 99% {np.percentile(v, 99):.2f}, largest:', [(round(a, 2), b, c, round(t, 1)) for a, b, c, t in sorted(found, reverse=True)[:12]])


def times():
    from rl_sft import open_encoder
    loaded = load('grpo-1/weights-3', 34)
    model = loaded[0]
    for p in model.model.vlm_with_expert.get_vlm_model().parameters():
        p.requires_grad_(False)
    learns = {k: p for k, p in model.named_parameters() if p.requires_grad}
    learns.update(open_encoder(model, 12))
    model.model.rl_train_full_model = True
    z = torch.load(KEPT / 'played-4.pt', map_location='cpu', weights_only=False, mmap=True)
    rows = [(d, float(v)) for g, own in zip(z['groups'], z['values']) for e, v in zip(g, own) if v for d in e.decisions[::4]]
    rows = [rows[i] for i in np.random.default_rng(0).permutation(len(rows))]
    policy = BatchPolicy(loaded, sizes=(24,))
    clock = lambda: (torch.mps.synchronize(), time.perf_counter())[1]
    for batch in (8, 16, 8):
        parts, moved = [], []
        for n in range(7):
            own = rows[n * batch:(n + 1) * batch]
            try:
                t0 = clock()
                observation = policy.observation([d['sample'] for d, _ in own])
                t1 = clock()
                velocity = model.model._rl_velocity_function(observation)
                t2 = clock()
                path = rl_update.Path(torch.stack([d['latents'] for d, _ in own], 1).to('mps'), NOISE)
                steps, value = torch.tensor([d['rows'] for d, _ in own], device='mps'), torch.tensor([v for _, v in own], dtype=torch.float32, device='mps')
                old = torch.stack([d['probs'][:, :d['rows']].sum(1) for d, _ in own], 1).to('mps')
                for i, now in enumerate(rl_update.log_probs(velocity, path, steps)):
                    rl_update.clipped_losses(now, old[i], value, .2)[0].sum().backward()
                    moved.append(float((now.detach() - old[i]).abs().max()))
                t3 = clock()
                velocity.backward_prefix()
                t4 = clock()
                with torch.no_grad():
                    again = model.model._rl_velocity_function(observation)
                    t5 = clock()
                    rl_update.current_log_probs(again, path, steps)
                t6 = clock()
            except RuntimeError as problem:
                print('batch', batch, 'not possible:', str(problem)[:150])
                break
            parts.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5))
        for p in learns.values():
            p.grad = None
        if parts[2:]:
            a = np.array(parts[2:]).mean(0) / batch * 1e3
            print(f'batch {batch}: ms a decision: inputs {a[0]:.0f}, prefix forward {a[1]:.0f}, ten steps with gradient {a[2]:.0f}, prefix again with gradient {a[3]:.0f} | sum {a[:4].sum():.0f} | comparing afterwards: prefix {a[4]:.0f}, ten steps {a[5]:.0f} (+ inputs) | largest step apart from stored {max(moved):.4f} | graphics held {torch.mps.driver_allocated_memory() / 1e9:.1f} GB', flush=True)
        torch.mps.empty_cache()
    with torch.no_grad():
        for noise in (NOISE, 0.):
            took = []
            for n in range(6):
                t0 = clock()
                policy.decide([d['sample'] for d, _ in rows[n * 24:(n + 1) * 24]], list(range(24)), noise)
                took.append(clock() - t0)
            print(f'deciding for 24, noise {noise}: {np.mean(took[2:]):.2f} s')


if __name__ == '__main__':
    dict(odd=odd, times=times)[sys.argv[1]]()
