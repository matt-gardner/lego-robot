"""One of our own test tries (place from rest) sent through the play worker's code: every input and the plan against what the evaluation saved. usage: same_inputs.py [COUNT]"""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
import numpy as np

import play_worker as w

A = w.PLANNER / 'other-commands/practice-3/attempts'


def main():
    from types import SimpleNamespace
    from so101.control_model.seen_command import Errors
    from so101.rollout_policy import known_by_now
    from so101.trajectory_data import decode_actions, decode_joints, encode_joints

    rows = [r for r in map(json.loads, (A / 'attempts.jsonl').read_text().splitlines()) if r['command'] == 'place' and (w.PLANNER / 'data/trajectories' / r['trajectory']).exists()]
    w.say(len(rows), 'places whose recording the page has;', rows[0]['weights']['name'])
    player = w.Player(rows[0]['weights']['name'])
    for r in rows[:int(sys.argv[1]) if len(sys.argv) > 1 else 3]:
        d, m = np.load(A / 'decisions' / f"{r['attempt']}.npz"), np.load(A / 'motion' / f"{r['attempt']}.npz")
        joints, arms, bodies, applied, times = (np.asarray(m[k], float) for k in ('joint_positions_rad', 'arm_poses_xyz_wxyz', 'body_poses_xyz_wxyz', 'applied_joint_targets_rad', 'time_s'))
        n = np.arange(len(joints))
        ticks = np.minimum(np.round(n / 30 / .002).astype(int), len(applied))
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        for k in sorted({1, len(d['time_s']) // 3, 2 * len(d['time_s']) // 3}):
            f = int(np.argmin(np.abs(times - d['time_s'][k])))
            for walls in ('recorded', 'open'):
                info = dict(id='x', kind='act', episode='x', first=True, recording=r['trajectory'], command='place', target=r['target'], goal=r['goal'], **({'static_boxes': []} if walls == 'open' else {}))
                world = player.world(info)
                limits, own = world.view.limits, r['target']
                belief = known_by_now({}, SimpleNamespace(name='x'), dict(since_joints=joints[:f + 1], since_applied=told[:f + 1], since_arm=arms[:f + 1], since_piece=bodies[:f + 1, own]), limits, Errors())
                frame = round(float(times[f]) * 30)
                sample = world.look(frame, int(d['seed'][k]), joints[f - 3:f + 1], told[f - 3:f + 1], arms[:f + 1], bodies[:f + 1], belief, 'x')
                plan = decode_joints(decode_actions(player.policy.decide([sample], [int(d['seed'][k])])[0][0], encode_joints(told[f], limits).astype(np.float32), player.policy.normalization), limits)
                off = {key: round(float(np.abs(np.asarray(sample[key], float).reshape(d[key][k].shape) - d[key][k].astype(float)).max()), 5) for key in ('images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')}
                pixels = np.abs(np.asarray(sample['images'], float).reshape(d['images'][k].shape) - d['images'][k])
                w.say(r['attempt'], 'success' if r['success'] else 'failed', 't', round(float(d['time_s'][k]), 2), walls, '| largest difference', off, '| picture mean', round(float(pixels.mean()), 3), 'share of pixels off by >8', round(float((pixels.max(1) > 8).mean()), 4), '| roles equal', [str(x) for x in np.ravel(sample['roles'])] == [str(x) for x in d['roles'][k]], '| plan, max deg', round(float(np.degrees(np.abs(plan - d['plan_rad'][k])).max()), 2), 'in the first 0.5 s', round(float(np.degrees(np.abs(plan - d['plan_rad'][k]))[:16].max()), 2))


if __name__ == '__main__':
    main()
