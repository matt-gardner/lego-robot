"""083133: from the start, does the plan go to the piece? With the open table, with the recording's walls where they stand from the moved base, for two weights; and is the piece in the picture? usage: why_loses.py NAME [SETTING ...]"""
import json
import sys

import numpy as np

import why_hovers as h
import play_worker as w
from push_panel import hand


def main():
    from types import SimpleNamespace
    from so101.control_model.seen_command import Errors
    from so101.rollout_policy import known_by_now
    from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory

    h.NAMES = (sys.argv[1],)
    rows = h.states()
    play = rows[0]['play']
    x, y, turn = play['base']
    back = lambda p: [np.cos(turn) * (p[0] - x) + np.sin(turn) * (p[1] - y), -np.sin(turn) * (p[0] - x) + np.cos(turn) * (p[1] - y), p[2]]
    walls = []
    for centre, half, q in load_trajectory(w.PLANNER / 'data/trajectories' / play['recording']).static_boxes:
        a = np.array([np.cos(turn / 2), 0, 0, -np.sin(turn / 2)])
        walls.append([back(centre), list(half), [a[0] * q[0] - a[3] * q[3], a[0] * q[1] - a[3] * q[2], a[0] * q[2] + a[3] * q[1], a[0] * q[3] + a[3] * q[0]]])
    print('base', play['base'], '| walls from the base now', [np.round(o[0], 2).tolist() for o in walls], '| start joints, degrees', np.degrees(rows[0]['joints'][0]).round(0).tolist())
    rows = rows[:12]
    for key in ('n2100', 'n2'):
        player = w.Player(h.KEYS[key])
        for name, told in (('open', []), ('walls', walls)):
            line = []
            for r in rows:
                f = r['f']
                info = dict(recording=play['recording'], command=play['ended']['command'], target=r['own'], goal=play['ended']['goal'], static_boxes=told)
                world = player.world(info)
                limits = world.view.limits
                belief = known_by_now({}, SimpleNamespace(name='x'), dict(since_joints=r['joints'][:f + 1], since_applied=r['told'][:f + 1], since_arm=r['arms'][:f + 1], since_piece=r['bodies'][:f + 1, r['own']]), limits, Errors())
                sample = world.look(f, 7, r['joints'][f - 3:f + 1], r['told'][f - 3:f + 1], r['arms'][:f + 1], r['bodies'][:f + 1], belief, 'x')
                ends = [hand(decode_joints(decode_actions(player.policy.decide([sample], [seed])[0][0], encode_joints(r['told'][f], limits).astype(np.float32), player.policy.normalization), limits)[-1]) for seed in (7, 8, 9)]
                now, piece = hand(r['joints'][f]), r['bodies'][f, r['own'], :3]
                line.append((round(r['t'], 1), round(100 * float(np.linalg.norm(now - piece))), [round(100 * float(np.linalg.norm(e - piece))) for e in ends], 'in view' if sample['entity_box'][0][-1] > .5 or sample['entity_box'][0][2] > 0 else 'not'))
            print(key, name, '(t, cm to the piece now, after 1.7 s of three plans)', *line, sep='\n   ')
        del player


if __name__ == '__main__':
    main()
