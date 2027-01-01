"""The model's own predicted depth against the true one at the first closing (262ce8a1, Jan 1). CPU only, low priority: the loop runs.
Its depth answer: distance along the camera's axis to the piece's own origin, for each of the 50 rows of the plan (row r = r+1 frames later), from pictures and plan; taught wherever a pixel of the piece shows.
For the last decision before the closing and the one before it:
  now      predicted depth one frame later, against the true one
  closing  predicted depth in the row in which its plan closes, against the true one when it really closed
usage: depth_first.py ask WEIGHTS | show WEIGHTS..."""
import json
import os
from pathlib import Path
import sys

import numpy as np

import byheart as b

W = Path(__file__).parent


def cases():
    from so101.control_model.seen_scene import wrist_rig
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    from scipy.spatial.transform import Rotation
    rig, loop = wrist_rig(), b.P / 'loop/plays'
    lines = {x['attempt']: x for x in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines())}
    for x in map(json.loads, (b.P / 'results/first-closing-axes.jsonl').read_text().splitlines()):
        if 'off_world' not in x:
            continue
        size, line = float(np.linalg.norm(x['off_world'])), lines[x['attempt']]
        kind = 'holds' if x['group'] == 'holds' else 'small miss' if size <= 10 else ('short' if x['ray'] > 0 else 'far') if abs(x['ray']) > .71 * size else 'otherwise'
        with np.load(loop / 'motion' / f"{x['attempt']}.npz") as z:
            t, body, link = z['time_s'], z['body_poses_xyz_wxyz'][:, line['target'], :3], z['arm_poses_xyz_wxyz'][:, rig['link']]
        turn = Rotation.from_quat(np.roll(link[:, 3:], -1, axis=1)).as_matrix()
        origin, basis = link[:, :3] + turn @ np.asarray(rig['pos'], float), turn @ np.asarray(rig['rot'], float)
        depth = -((body - origin) * basis[:, :, 2]).sum(1)
        with np.load(loop / 'decisions' / f"{x['attempt']}.npz") as z:
            d = {k: z[k] for k in ('time_s', 'plan_rad', 'seed', 'roles', 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
        last = int(np.searchsorted(d['time_s'], x['tick'] * .002, side='right')) - 1
        for back in (0, 1, 2):
            n = last - back
            if n < 0:
                continue
            plan, c = d['plan_rad'][n], len(d['entity_box'][n])
            sample = {k: d[k][n].copy() for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
            sample.update(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(c, np.float32), entity_depth_valid=np.zeros(c, bool), entity_camera_position=np.zeros((c, 3), np.float32), task=TASK_PROMPTS[line['command']], roles=[str(r) for r in d['roles'][n]])
            at, shut = int(abs(t - d['time_s'][n]).argmin()), int(abs(t - x['tick'] * .002).argmin())
            yield dict(attempt=x['attempt'], kind=kind, back=back, miss=size, ray=x['ray'], size=x['size'], seen=float(d['entity_visibility'][n][0]), pixels=x['look'].get('visible'), row=int(b.closes(plan)), shut_row=max(0, shut - at - 1),
                       true_now=1e3 * float(depth[min(at + 1, len(depth) - 1)]), true_closing=1e3 * float(depth[shut])), sample, int(d['seed'][n]), plan


def wide():
    """Control: of every play one random decision before the first closing with the piece's origin inside the picture, at whatever distance. Is the answer read rightly at all?"""
    from so101.control_model.seen_scene import wrist_rig
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    from scipy.spatial.transform import Rotation
    rig, loop, rng = wrist_rig(), b.P / 'loop/plays', np.random.default_rng(1)
    lines = {x['attempt']: x for x in map(json.loads, (loop / 'attempts.jsonl').read_text().splitlines())}
    for x in map(json.loads, (b.P / 'results/first-closing-axes.jsonl').read_text().splitlines()):
        if 'off_world' not in x:
            continue
        line = lines[x['attempt']]
        with np.load(loop / 'motion' / f"{x['attempt']}.npz") as z:
            t, body, link = z['time_s'], z['body_poses_xyz_wxyz'][:, line['target'], :3], z['arm_poses_xyz_wxyz'][:, rig['link']]
        turn = Rotation.from_quat(np.roll(link[:, 3:], -1, axis=1)).as_matrix()
        origin, basis = link[:, :3] + turn @ np.asarray(rig['pos'], float), turn @ np.asarray(rig['rot'], float)
        there = np.einsum('ni,nij->nj', body - origin, basis)  # Camera axes: x right, y up, looking along -z.
        depth = -there[:, 2]
        with np.load(loop / 'decisions' / f"{x['attempt']}.npz") as z:
            d = {k: z[k] for k in ('time_s', 'plan_rad', 'seed', 'roles', 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
        at = [int(abs(t - s).argmin()) + 1 for s in d['time_s']]
        good = [n for n, f in enumerate(at) if d['time_s'][n] < x['tick'] * .002 - 1 and f < len(t) and depth[f] > .03 and abs(there[f, 0]) < .5 * depth[f] and abs(there[f, 1]) < .4 * depth[f]]
        if not good:
            continue
        n = int(rng.choice(good))
        c = len(d['entity_box'][n])
        sample = {k: d[k][n].copy() for k in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
        sample.update(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(c, np.float32), entity_depth_valid=np.zeros(c, bool), entity_camera_position=np.zeros((c, 3), np.float32), task=TASK_PROMPTS[line['command']], roles=[str(r) for r in d['roles'][n]])
        yield dict(attempt=x['attempt'], kind='wide', back=0, ray=0., pixels=9999, row=int(b.closes(d['plan_rad'][n])), true_now=1e3 * float(depth[at[n]]), true_closing=0.), sample, int(d['seed'][n]), d['plan_rad'][n]


def ask(weights, cases=cases):
    import torch
    torch.set_num_threads(6)
    torch.backends.mps.is_available = lambda: False
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'cpu')
    loaded[0].float().eval()
    policy, model, config = BatchPolicy(loaded, 'cpu', sizes=(4,)), loaded[0].model, loaded[0].config
    shape, file, some = (config.chunk_size, config.max_action_dim), W / f"depth-first-{weights.replace('/', '-')}{'-wide' if cases is wide else ''}.jsonl", []
    done = {(r['attempt'], r['back']) for r in map(json.loads, file.read_text().splitlines())} if file.exists() else set()

    def answer():
        with torch.no_grad():
            noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(s)) for _, _, s, _ in some])
            log_depth = model.sample_actions_entity(*policy.observation([s for _, s, _, _ in some]), noise=noise)[2]
        with file.open('a') as f:
            for (row, *_), d in zip(some, log_depth[..., 0].exp().numpy() * 1e3):
                f.write(json.dumps(dict(row, said=[round(float(v), 1) for v in d])) + '\n')
        some.clear()
    every = [c for c in cases() if (c[0]['attempt'], c[0]['back']) not in done and c[0]['back'] < 2]
    order = np.random.default_rng(0).permutation(len(every))  # So that a broken-off run is still a fair sample.
    for i in order:
        some.append(every[i])
        if len(some) == 4:
            answer()
    if some:
        answer()
    print('ASKED', weights, len(every))


def show(*names):
    for name in names:
        rows = [json.loads(line) for line in (W / f"depth-first-{name.replace('/', '-')}.jsonl").read_text().splitlines()]
        print(f'\n{name}: {len(rows)} decisions. Error = said minus true, mm; below 0 = it thinks the piece nearer than it is')
        for back, title in ((0, 'last decision before the closing'), (1, 'the one before')):
            print(title)
            for kind in ('short', 'far', 'otherwise', 'small miss', 'holds'):
                own = [r for r in rows if r['kind'] == kind and r['back'] == back]
                if not own:
                    continue
                now = np.array([r['said'][0] - r['true_now'] for r in own])
                shut = [r for r in own if r['row'] < 50]
                then, said, true = (np.array(v) for v in ([r['said'][r['row']] - r['true_closing'] for r in shut], [r['said'][r['row']] for r in shut], [r['true_closing'] for r in shut]))
                q = lambda v: f'{np.median(v):6.1f} ({np.percentile(v, 25):6.1f} to {np.percentile(v, 75):6.1f})'
                print(f"  {kind:10} {len(own):3} | now, error {q(now)}, true {np.median([r['true_now'] for r in own]):5.0f} | at the closing, error {q(then)}; said {np.median(said):4.0f}, true {np.median(true):4.0f} | nearer by over 10 mm: {np.mean(then < -10):4.0%} | error against the ray miss, rank correlation {np.corrcoef(np.argsort(np.argsort(then)), np.argsort(np.argsort([r['ray'] for r in shut])))[0, 1]:5.2f}")


if __name__ == '__main__':
    dict(ask=ask, show=show, wide=lambda w: ask(w, wide))[sys.argv[1]](*sys.argv[2:])
