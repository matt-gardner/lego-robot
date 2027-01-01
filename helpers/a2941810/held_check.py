"""Early check on HELD-BACK distance sets (coordinator, Jan 1 04:20Z): one piece from one direction at 3-5 distances, never drawn (held-sets.json). Does the model's depth answer follow the true distance WITHIN a set, does its planned closing, and better with a ruler (two clear studs or tubes)?
FIXED BEFORE THE LESSONS: slope = mm said per mm true, within sets, without a plan (alone) and with its own plan; 1 would be right. Moved = the 95% range (over piles) of the change against step 390 lies above 0. Beside it: how far short of the right grasp the planned closing is, by true distance.
usage: held_check.py prepare (once; some pictures on the GPU) | ask WEIGHTS [mps] | show WEIGHTS [WEIGHTS-AFTER]"""
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

import byheart as b

W = Path(__file__).parent
STATES = 'held-sets-1.pkl', 'held-sets-2.pkl'


def prepare(part='1'):
    import rl_sft
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from scipy.spatial.transform import Rotation
    from so101.control_model.blind_grasps import first_good_frames
    from so101.control_model.seen_command import camera_frame
    from so101.control_model.seen_scene import wrist_rig
    from so101.corrections import CorrectionBatches
    from so101.trajectory_data import load_trajectory
    import loop_publish
    NAME, source = f'held-sets-{part}', b.P / 'loop/answered/trajectories'
    if part == '1':
        lines = [dict(r, set=k) for k, own in json.loads((W / 'held-sets.json').read_text())['lines'].items() for r in own]
    else:  # 21f1f7ff's own 28 (Jan 1 04:10Z), no told piece with any lesson.
        lines, source = [json.loads(x) for x in (b.P / 'work/sight-sets/EVALUATION-ONLY-distance-sets.jsonl').read_text().splitlines()], b.P / 'work/sight-sets/EVALUATION-ONLY-distance-sets/trajectories'
        lines = [dict(r, set=r['line'], command='grasp', source='mass') for r in lines]
        fake, never = Path('/tmp/held-2'), loop_publish.barred()
        (fake / 'loop/answered').mkdir(parents=True, exist_ok=True)
        if not (fake / 'loop/answered/trajectories').exists():
            (fake / 'loop/answered/trajectories').symlink_to(source)
    if not (rl_sft.DATA / 'corrections' / NAME).exists():
        (W / f'{NAME}.json').write_text(json.dumps(lines))
        was, sys.argv = (loop_publish.P, loop_publish.barred, loop_publish.ask_only), ['', NAME, str(W / f'{NAME}.json')]
        if part != '1':
            loop_publish.P, loop_publish.barred, loop_publish.ask_only = fake, lambda: set(), lambda pile: False  # For measuring only.
        loop_publish.main()
        loop_publish.P, loop_publish.barred, loop_publish.ask_only = was
    norm = json.loads((b.ROOT / 'outputs/c-1/weights-492-mean/metadata.json').read_text())['normalization']
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer=rl_sft.RENDERER)
    provider.seen = Errors()

    def make(root, excluded=()):
        found = EntityTrajectoryDataset(root, 50, 4, 4, normalization=norm, excluded_sources=excluded, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
        found.target_mask, found.open_table = True, 1.
        return found
    made = CorrectionBatches(rl_sft.DATA / f'corrections/{NAME}/sft', make, seed=0, workers=1, renderer=rl_sft.RENDERER)
    made.bridge.ds.blind_grasps = first_good_frames([W / f'blind-{NAME}/corrections.json'])
    of, by, rig, out = {}, {r['trajectory']: r for r in lines}, wrist_rig(), []
    for key, (_, _, segment, _, _) in made.snapshot.data.items():
        of.setdefault(made.snapshot.view.report['recordings'][made.snapshot.segments[segment][0]['recording_id']]['trajectory'], []).append(key)
    jobs = [(t, key) for t, own in sorted(of.items()) for key in sorted(own, key=lambda key: int(key.rsplit(':', 1)[1]))[:4:3]]
    samples = []
    for low in range(0, len(jobs), 16):
        samples += [p['sample'] for p in made.packets([key for _, key in jobs[low:low + 16]])]
        print(len(samples), 'of', len(jobs), flush=True)
    made.close() if hasattr(made, 'close') else None
    for (name, key), sample in zip(jobs, samples):
        t, r, frame = load_trajectory(source / name), by[name], int(key.rsplit(':', 1)[1])
        links = np.asarray(t['arm_poses_xyz_wxyz'])
        links, own = links.reshape(len(links), -1, 7), t.command['target_index']
        origin, axes = camera_frame(links[frame][rig['link']].astype(float), rig)
        pose = np.asarray(t['body_poses_xyz_wxyz'][frame], float)[own]
        joints = np.asarray(t['joint_positions_rad'])
        grasp = np.asarray(b.p.hand(joints[min(r['frames']['closes'], len(joints) - 1)]), float)
        now = np.asarray(b.p.hand(joints[frame]), float)
        sample = {k: (v.numpy() if hasattr(v, 'numpy') else v) for k, v in sample.items()}
        out.append(dict(name=name, set=r['set'], ruler=bool(r['ruler']), frame=frame, sample=sample, depth=1e3 * float((pose[:3] - origin) @ axes[:, 2]), ray=(grasp - origin) / np.linalg.norm(grasp - origin), grasp=grasp, short=1e3 * float(np.linalg.norm(grasp - now)), limits=np.asarray(t.joint_limits), first=list(map(str, sample['roles'])).index('object')))
    (W / f'{NAME}.pkl').write_bytes(pickle.dumps([dict(o, part=part) for o in out]))
    print('READY', len(out), 'moments of', len({o['name'] for o in out}), 'answers in', len({o['set'] for o in out}), 'sets; depth mm', np.percentile([o['depth'] for o in out], [5, 50, 95]).round(), flush=True)


def ask(weights, device='cpu'):
    import torch
    if device == 'cpu':
        torch.set_num_threads(6)
        torch.backends.mps.is_available = lambda: False
    else:  # Beside the loop at most 5 GB (262ce8a1, Jan 1 08:10Z): it fails rather than takes more.
        torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import NEEDED, BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints
    rows, loaded = [r for f in STATES for r in pickle.loads((W / f).read_bytes())], load_entity_checkpoint(b.ROOT / 'outputs' / weights, device)
    loaded[0].float().eval()
    policy, model, config, s, out = BatchPolicy(loaded, device, sizes=(4,)), loaded[0].model, loaded[0].config, loaded[2], []
    shape = config.chunk_size, config.max_action_dim
    for low in range(0, len(rows), 4):
        own = rows[low:low + 4]
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            alone, planned, plans = [], [], []
            for k in range(2):  # Two noises, the same for every distance.
                noise = torch.randn((1, *shape), generator=torch.Generator().manual_seed(k)).expand(len(own), *shape).to(device)
                alone.append(model.forward_entity(*seen[:5], torch.zeros_like(noise), *seen[5:], noise=noise, time=torch.ones(len(own), device=device))[2].float().exp().cpu().numpy() * 1e3)
                a, _, d, _ = model.sample_actions_entity(*seen, noise=noise)
                planned.append(d.float().exp().cpu().numpy() * 1e3), plans.append(a[..., :6].float().cpu().numpy())
        for i, r in enumerate(own):
            h, short, shut = (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32), [], []
            for a in plans:
                plan = decode_joints(decode_actions(a[i], h, s), r['limits'])
                row = int(b.closes(plan))
                shut.append(row), short.append(1e3 * float((r['grasp'] - np.asarray(b.p.hand(plan[min(row, 49)]))) @ r['ray']))
            out.append({k: r[k] for k in ('name', 'set', 'ruler', 'frame', 'depth', 'short')} | dict(alone=float(np.mean([v[i, :3, r['first']] for v in alone])), planned=float(np.mean([v[i, :3, r['first']] for v in planned])), plan_short=float(np.mean(short)), closes=float(np.mean(shut))))
    (W / f"held-{weights.replace('/', '-')}.json").write_text(json.dumps(out))
    print('ASKED', weights, len(out), flush=True)


def show(*names):
    sets = [{(r['name'], r['frame']): r for r in json.loads((W / f"held-{n.replace('/', '-')}.json").read_text())} for n in names]
    keys, rng = sorted(sets[0]), np.random.default_rng(0)
    group = np.array([sets[0][k]['set'] for k in keys])
    ruler, depth = np.array([sets[0][k]['ruler'] for k in keys]), np.array([sets[0][k]['depth'] for k in keys])
    inner = lambda v, g: v - np.array([v[g == x].mean() for x in g])
    every = {x: np.flatnonzero(group == x) for x in sorted(set(group))}

    def slope(v, pick):
        x = np.concatenate([depth[every[s]] - depth[every[s]].mean() for s in pick])
        y = np.concatenate([v[every[s]] - v[every[s]].mean() for s in pick])
        return float((x * y).sum() / (x * x).sum())
    for title, own in (('all sets', list(every)), ('with a ruler', [s for s in every if ruler[every[s][0]]]), ('without', [s for s in every if not ruler[every[s][0]]])):
        print(f'{title}: {len(own)} sets')
        picks = [rng.choice(own, len(own)) for _ in range(1000)]
        for what in ('alone', 'planned'):
            v = [np.array([s[k][what] for k in keys]) for s in sets]
            line = ' -> '.join(f'{slope(x, own):.2f}' for x in v)
            span = np.percentile([slope(v[-1], p) - (slope(v[0], p) if len(v) > 1 else 0) for p in picks], [2.5, 97.5])
            print(f"   depth answer {'without plan' if what == 'alone' else 'with its plan'}: slope {line} ({'change' if len(v) > 1 else '95%'} {span[0]:+.2f} to {span[1]:+.2f})")
        k = np.isin(group, own)
        for low, high in ((0, 80), (80, 95), (95, 150)):
            j = k & (depth >= low) & (depth < high)
            if j.sum() > 4:
                print(f'   {low}-{high} mm, {j.sum()} moments: way still to go {np.median([sets[0][q]["short"] for q in np.array(keys, object)[j].tolist() if False] or [sets[0][tuple(q)]["short"] for q in np.array(keys, object)[j]]):.0f} mm | planned closing short of the grasp, mm: ' + ' -> '.join(f"{np.median([s[tuple(q)]['plan_short'] for q in np.array(keys, object)[j]]):.1f}" for s in sets) + ' | never closes in the plan: ' + ' -> '.join(f"{np.mean([s[tuple(q)]['closes'] >= 50 for q in np.array(keys, object)[j]]):.0%}" for s in sets))


if __name__ == '__main__':
    dict(prepare=prepare, ask=ask, show=show)[sys.argv[1]](*sys.argv[2:])
