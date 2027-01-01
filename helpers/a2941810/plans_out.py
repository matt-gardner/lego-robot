"""Where the model's plans close, four draws a state as in mine.py, for fa28182d's search of ANY fitting grasp (coordinator, Dec 31 23:2xZ). GPU, ~3 min. usage: plans_out.py WEIGHTS OUT.jsonl PKL..."""
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch

import byheart as b
import mine as m
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory


def main():
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / sys.argv[1], 'mps')
    loaded[0].float().eval()
    s, policy = loaded[2], BatchPolicy(loaded, sizes=(16,))
    with Path(sys.argv[2]).open('w') as out:
        for file in sys.argv[3:]:
            folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-') / 'before-lift/trajectories'
            rows = pickle.loads(Path(file).read_bytes())
            jobs, plans = [(i, d) for i in range(len(rows)) for d in range(m.DRAWS)], {}
            for low in range(0, len(jobs), 16):
                some = jobs[low:low + 16]
                with torch.no_grad():
                    chunks = policy.decide([dict(rows[i]['sample']) for i, _ in some], [1000 * d + i for i, d in some])[0]
                for (i, d), c in zip(some, chunks):
                    h = (np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                    plans.setdefault(i, []).append(decode_joints(decode_actions(np.asarray(c, np.float32), h, s), rows[i]['limits']))

            def pose(joints):
                b.p.hand(joints)  # Loads the robot at the first call.
                turn = np.asarray(b.p.robot.frames(joints)[4][1])
                return dict(joints_rad=np.round(joints, 5).tolist(), hand_m=np.round(b.p.hand(joints), 5).tolist(), hand_axes=np.round(turn, 5).tolist())
            for i, r in enumerate(rows):
                t = load_trajectory(folder / r['id'])
                grasps, own = m.accepted(folder, r['id']), t.command['target_index']
                out.write(json.dumps(dict(id=r['id'], folder=str(folder / r['id']), frame=r['frame'], piece=own, never_taught='fresh-stand' in file, stands=pose(r['planner'][0]), planner=pose(r['planner'][min(b.closes(r['planner']), 49)]),
                                          model=[dict(pose(q[min(b.closes(q), 49)]), closes=int(b.closes(q)) if b.closes(q) < 50 else None) for q in plans[i]], accepted=None if grasps is None else np.round(grasps, 5).tolist())) + '\n')
    print('PLANS OUT', sys.argv[2])


if __name__ == '__main__':
    main()
