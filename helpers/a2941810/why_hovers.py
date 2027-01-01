"""Matt's own tries again (play/plays): the worker's path on the recorded states, one thing changed at a time. Nothing is played. usage: why_hovers.py OUT.jsonl SETTING ...
SETTING: weights-key,half|full,place|grasp,open|walls   e.g. n2100,half,place,open"""
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
import numpy as np

import play_worker as w
from push_panel import hand

PLAYS = w.ROOT / 'play/plays'
KEYS = dict(n2100='night-3/weights-2100-mean', n2=w.BEST, n1800='night-3/weights-1800-mean', n1500='night-3/weights-1500-mean', n26='night-3/weights-900-mean')
NAMES = ('082605-1de0', '082747-0113', '082854-407d', '082925-2d61', '083133-ad47', '083212-f893', '083555-74e1', '083907-d529')


def states():
    out = []
    for name in NAMES:
        folder = PLAYS / f'20261231-{name}'
        play, m = json.loads((folder / 'play.json').read_text()), np.load(folder / 'motion.npz')
        joints, bodies, arms, times = (np.asarray(m[k], float) for k in ('joint_positions_rad', 'body_poses_xyz_wxyz', 'arm_poses_xyz_wxyz', 'time_s'))
        applied, asked = np.asarray(m['applied_joint_targets_rad'], float), np.asarray(m['requested_joint_targets_rad'], float)
        own = play['ended']['command'] and play['ended']['target']
        ticks = np.minimum(np.round((times - times[0]) / .002).astype(int), len(applied))
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        for f in range(play['first'], len(times) - 1, 15):
            point = hand(joints[f])
            piece = bodies[f, own, :3]
            out.append(dict(name=name, f=f, t=float(times[f]), play=play, own=own, joints=joints, told=told, bodies=bodies, arms=arms, asked=asked[min(ticks[f] + 1, len(asked) - 1):][:250], beside=float(np.linalg.norm((point - piece)[:2])), above=float(point[2] - piece[2]), jaw=float(joints[f, 5])))
    return out


def main():
    out, rows = Path(sys.argv[1]), states()
    near = [r for r in rows if r['beside'] < .025 and r['above'] < .06]
    chosen = []
    for name in NAMES:
        own = [r for r in near if r['name'] == name]
        chosen += [own[i] for i in sorted(set(np.linspace(0, len(own) - 1, 6).round().astype(int)))] if own else []
    first = [r for r in rows if r['f'] == r['play']['first']]
    w.say(len(rows), 'decisions,', len(near), 'near the piece; asked', len(chosen), {n: sum(r['name'] == n for r in chosen) for n in NAMES}, '| base moved', [r['play'].get('base') for r in first][:3])
    player, loaded = None, None
    for setting in sys.argv[2:]:
        key, kind, command, walls = setting.split(',')
        if loaded != (key, kind):
            player = None
            os.environ['FULL'] = '1' if kind == 'full' else '0'
            player, loaded = w.Player(KEYS[key]), (key, kind)
        found = []
        for r in chosen:
            f = r['f']
            info = dict(id='x', kind='act', episode=f"{r['name']}-{f}", first=True, model='rl', recording=r['play']['recording'], command=command, target=r['own'], goal=r['play']['ended']['goal'] if command == 'place' else None, frame=f, seed=7, **({'static_boxes': []} if walls == 'open' else {}))
            arrays = dict(joints=r['joints'][f - 3:f + 1], previous_applied=r['told'][f - 3:f + 1], arm_poses=r['arms'][:f + 1], body_poses=r['bodies'][:f + 1], since_joints=r['joints'][:f + 1], since_applied=r['told'][:f + 1], since_arm=r['arms'][:f + 1], since_piece=r['bodies'][:f + 1, r['own']])
            world = player.world(info)
            from types import SimpleNamespace
            from so101.control_model.seen_command import Errors
            from so101.rollout_policy import known_by_now
            from so101.trajectory_data import decode_actions, decode_joints, encode_joints
            limits = world.view.limits
            belief = known_by_now({}, SimpleNamespace(name='x'), arrays, limits, Errors())
            sample = world.look(f, 7, arrays['joints'], arrays['previous_applied'], arrays['arm_poses'], arrays['body_poses'], belief, 'x')
            for seed in (7, 8):
                chunk = player.policy.decide([sample], [seed])[0][0]
                plan = decode_joints(decode_actions(chunk, encode_joints(arrays['previous_applied'][-1], limits).astype(np.float32), player.policy.normalization), limits)
                path = np.array([hand(j) for j in plan])
                found.append(dict(setting=setting, name=r['name'], t=r['t'], seed=seed, beside=round(1000 * r['beside'], 1), above=round(1000 * r['above'], 1), jaw=round(r['jaw'], 3), down=round(1000 * float(path[0, 2] - path[:, 2].min()), 1), jaw_min=round(float(plan[:, 5].min()), 3), jaw_first=round(float(plan[0, 5]), 3), end=np.round(1000 * (path[-1] - r['bodies'][f, r['own'], :3]), 1).tolist(), plan=np.round(plan, 4).tolist()))
        with open(out, 'a') as log:
            for row in found:
                log.write(json.dumps(row) + '\n')
        down, shut = np.array([r['down'] for r in found]), np.array([r['jaw_first'] - r['jaw_min'] for r in found])
        w.say(setting, len(found), '| goes down mm, 10/50/90%', np.percentile(down, [10, 50, 90]).round(1).tolist(), 'over 6 mm', round(float((down > 6).mean()), 2), '| jaws close by rad', np.percentile(shut, [10, 50, 90]).round(2).tolist(), 'closes over .1:', round(float((shut > .1).mean()), 2))


if __name__ == '__main__':
    main()
