"""Does C-1 close on the way down, too high, more often than 3280 (coordinator, Jan 1 00:05Z)? Real decisions of plays, asked again of both, eight noises each.
  down-3280, down-c1   in each play of the standard test the first decision with open jaws and the hand 10-40 mm over the piece's middle, less than 30 mm beside it, before any closing: not chosen by what came of it
  high                 the decisions of rounds 1-3 in which the jaws began to close more than 10 mm too high (first-closing-where.jsonl): chosen BECAUSE the later model closed there, so it alone proves nothing
Against the suspicion: C-1 closes within the carried-out 15 rows no more often than 3280 in the two down groups together, and no higher. For it: clearly more often (95% range over piles above 0).
usage: way_down.py prepare (CPU) | ask WEIGHTS | compare WEIGHTS-BEFORE WEIGHTS-AFTER"""
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b

W, FILE = Path(__file__).parent, Path(__file__).with_name('way-down.pkl')


def prepare():
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    weights, rig, rows = b.ROOT / 'outputs/night-3/weights-3280-mean', wrist_rig(), []
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    data, loop = b.P / 'other-commands/rl-starts-1/data/trajectories', b.P / 'loop/plays'
    where = {x['attempt']: x for x in map(json.loads, (b.P / 'results/first-closing-where.jsonl').read_text().splitlines()) if (x.get('high') or 0) > 10}
    for group, base in (('down-3280', b.P / 'other-commands/standard-n3/attempts'), ('down-c1', b.P / 'other-commands/standard-c1/attempts'), ('high', loop)):
        for line in map(json.loads, (base / 'attempts.jsonl').read_text().splitlines()):
            if line['command'] not in ('grasp', 'place') or 'any' in line['start'] or group == 'high' and line['attempt'] not in where:
                continue
            m, d = (np.load(base / k / f"{line['attempt']}.npz") for k in ('motion', 'decisions'))
            own, t, q, body = line['target'], m['time_s'], m['joint_positions_rad'], m['body_poses_xyz_wxyz']
            times = d['time_s']
            told = m['requested_joint_targets_rad'][:, 5]
            tick = next((k for k in np.flatnonzero((told[1:] < -.1) & (told[:-1] >= -.1)) + 1 if k * .002 > times[0]), None)
            if group == 'high':
                k = int(np.searchsorted(times, tick * .002, side='right')) - 1
            else:
                k = None
                for j, at in enumerate(times):
                    f = int(np.argmin(abs(t - at)))
                    off = np.asarray(b.p.hand(q[f])) - body[f, own, :3]
                    if (tick is None or at < tick * .002) and q[f, 5] > .05 and .010 < off[2] < .040 and np.linalg.norm(off[:2]) < .030:
                        k = j
                        break
                if k is None:
                    continue
            f = int(np.argmin(abs(t - times[k])))
            folder = data / line['trajectory']
            s = load_trajectory(folder)
            bodies, links, joints = body[:f + 1], m['arm_poses_xyz_wxyz'][:f + 1], q[:f + 1]
            belief = believe(Belief(float(s.joint_limits[JAW, 0]), Errors()), bodies[:, own], links[:, rig['link']], rig, joints[:, JAW], joints[:, JAW])
            sample = World(folder, config, norm, {'samples': 1}, Errors()).look(f, 0, joints[-4:], joints[-4:], links, bodies, belief, 'x')  # Only for what the play did not save.
            for key in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask'):
                sample[key] = d[key][k]
            sample['roles'] = type(sample['roles'])(d['roles'][k].tolist()) if not isinstance(sample['roles'], np.ndarray) else d['roles'][k]
            rows.append(dict(group=group, attempt=line['attempt'], pile=line['trajectory'].split('/')[0], success=line['success'], sample=sample, seed=int(d['seed'][k]), plan=d['plan_rad'][k], piece=body[f, own, :3], limits=np.asarray(s.joint_limits), high=where.get(line['attempt'], {}).get('high')))
            if len(rows) % 50 == 0:
                print(len(rows), group, flush=True)
    FILE.write_bytes(pickle.dumps(rows))
    print('READY', {g: sum(r['group'] == g for r in rows) for g in ('down-3280', 'down-c1', 'high')})


def ask(weights):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.rollout_policy import BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints
    rows, out = pickle.loads(FILE.read_bytes()), []
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    s, policy = loaded[2], BatchPolicy(loaded, sizes=(16,))
    jobs, plans = [(i, n) for i in range(len(rows)) for n in range(9)], {}
    for low in range(0, len(jobs), 16):
        some = jobs[low:low + 16]
        with torch.no_grad():
            chunks = policy.decide([dict(rows[i]['sample']) for i, _ in some], [rows[i]['seed'] if n == 8 else 1000 * n + i for i, n in some])[0]
        for (i, n), c in zip(some, chunks):
            h = (np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
            plans[i, n] = decode_joints(decode_actions(np.asarray(c, np.float32), h, s), rows[i]['limits'])
    for i, r in enumerate(rows):
        found = []
        for n in range(8):
            plan = plans[i, n]
            row = int(b.closes(plan))
            found.append([row, 1e3 * float(b.p.hand(plan[min(row, 49)])[2] - r['piece'][2])])
        out.append(dict(group=r['group'], attempt=r['attempt'], pile=r['pile'], success=r['success'], same_as_played=float(np.abs(plans[i, 8] - r['plan']).max()), plans=found))
    (W / f"way-down-{weights.replace('/', '-')}.json").write_text(json.dumps(out))
    print('ASKED', weights, '| the play\'s own plan again, apart at most (radians), by group', {g: round(float(np.median([x['same_as_played'] for x in out if x['group'] == g])), 4) for g in ('down-3280', 'down-c1', 'high')})


def compare(*names):
    a, c = (json.loads((W / f"way-down-{n.replace('/', '-')}.json").read_text()) for n in names)
    rng = np.random.default_rng(0)
    for name, groups in (('down, both plays', ('down-3280', 'down-c1')), ('down in 3280\'s plays', ('down-3280',)), ('down in C-1\'s plays', ('down-c1',)), ('closed too high in the loop', ('high',))):
        at = [i for i, x in enumerate(a) if x['group'] in groups]
        piles = np.array([a[i]['pile'] for i in at])
        of = {p: np.flatnonzero(piles == p) for p in set(piles)}
        draws = [np.concatenate([of[p] for p in rng.choice(sorted(of), len(of))]) for _ in range(1000)]
        print(f'{name}: {len(at)} moments')
        for what, value in (('closes within 15 rows', lambda x: np.mean([r < 15 for r, _ in x['plans']])), ('closes within 15 rows over 15 mm above the middle', lambda x: np.mean([r < 15 and h > 15 for r, h in x['plans']])), ('closes within the plan', lambda x: np.mean([r < 50 for r, _ in x['plans']]))):
            one, two = (np.array([value(s[i]) for i in at]) for s in (a, c))
            change = [(two - one)[d].mean() for d in draws]
            print(f'   {what}: {names[0]} {one.mean():.0%}, {names[1]} {two.mean():.0%}, change {100 * (two - one).mean():+.0f} points ({100 * np.percentile(change, 2.5):+.0f} to {100 * np.percentile(change, 97.5):+.0f})')
        for n, s in zip(names, (a, c)):
            high = [h for i in at for r, h in s[i]['plans'] if r < 50]
            print(f'   height over the middle at the closing, {n}: median {np.median(high):.0f} mm')


if __name__ == '__main__':
    dict(prepare=prepare, ask=ask, compare=compare)[sys.argv[1]](*sys.argv[2:])
