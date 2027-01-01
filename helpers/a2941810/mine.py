"""Which prepared moments does the model get WRONG? For the lessons: random wrong hands are mostly known to it, its own mistakes are not (Dec 31, waver.py). 4 plans a moment.
usage: mine.py WEIGHTS mine-*.pkl ...     -> mined-NAME.json {recording: {wrong, need, ...}}, and a table by the needed turn and the number of pieces"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import byheart as b
import torch
from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints
from scipy.spatial.transform import Rotation

NEAR_MM, NEAR_DEG, DRAWS = 6., 12., 4  # A plan counts as right if it brings the hand this near to the planner's grasp by its own closing, across all three axes.


def beside(plan, row, grasps):
    """(mm, degrees) from the hand at ``row`` of a plan to the nearest of the accepted grasps [x, y, z, qw, qx, qy, qz, ...], half-turn twins included."""
    row = min(row, 49)
    at = b.p.hand(plan[row])
    hand = np.asarray(b.p.robot.frames(plan[row])[4][1])
    turned = Rotation.from_quat(grasps[:, [4, 5, 6, 3]]).as_matrix()
    deg = np.degrees(np.arccos(np.clip((np.einsum('nij,ij->n', turned, hand) - 1) / 2, -1, 1)))
    mm = 1000 * np.linalg.norm(grasps[:, :3] - at, axis=1)
    best = np.argmin(np.maximum(mm / NEAR_MM, deg / NEAR_DEG))
    return mm[best], deg[best]


def accepted(folder, name):
    grasps = json.loads((folder / name / 'trajectory.json').read_text()).get('correction', {}).get('right_grasps') if folder else None
    return np.array([g[:7] for g in grasps], float) if grasps else None


def main(weights, files):
    loaded = load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps'); loaded[0].float().eval()
    s, policy = loaded[2], BatchPolicy(loaded, sizes=(16,))
    for file in files:
        rows, out = pickle.loads(Path(file).read_bytes()), {}
        folder = b.P / 'other-commands' / Path(file).stem.removeprefix('mine-mine-').removeprefix('byheart-panel-guard-').removeprefix('byheart-panel-new-') / 'before-lift/trajectories'
        folder = folder if folder.exists() else None
        jobs, plans = [(i, d) for i in range(len(rows)) for d in range(DRAWS)], {}
        for low in range(0, len(jobs), 16):
            some = jobs[low:low + 16]
            with torch.no_grad():
                chunks = policy.decide([dict(rows[i]['sample']) for i, _ in some], [1000 * d + i for i, d in some])[0]
            for (i, d), c in zip(some, chunks):
                h = (np.asarray(rows[i]['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
                plans.setdefault(i, []).append(decode_joints(decode_actions(np.asarray(c, np.float32), h, s), rows[i]['limits']))
        for i, r in enumerate(rows):
            need = b.change(r['planner'], b.closes(r['planner']))
            own = np.array([b.change(q, b.closes(q)) for q in plans[i]])
            mm, deg = np.linalg.norm(own[:, :3] - need[:3], axis=1), np.linalg.norm(own[:, 3:] - need[3:], axis=1)
            grasps = accepted(folder, r['id'])
            if grasps is not None:  # Another accepted grasp is as right as the chosen one.
                for d, q in enumerate(plans[i]):
                    other = beside(q, b.closes(q), grasps)
                    if max(other[0] / NEAR_MM, other[1] / NEAR_DEG) < max(mm[d] / NEAR_MM, deg[d] / NEAR_DEG):
                        mm[d], deg[d] = other
            stays = (np.linalg.norm(own[:, :3], axis=1) < 4) & (np.linalg.norm(own[:, 3:], axis=1) < 6)
            wrong = (mm > NEAR_MM) | (deg > NEAR_DEG)
            out[r['id']] = dict(wrong=float(wrong.mean()), turn_wrong=float((deg > NEAR_DEG).mean()), stays=float((stays & wrong).mean()), need_mm=float(np.linalg.norm(need[:3])), need_deg=float(np.linalg.norm(need[3:])), off_mm=float(np.median(mm)), off_deg=float(np.median(deg)))
        Path(f'mined-{Path(file).stem}.json').write_text(json.dumps(out))
        v = list(out.values())
        print(file, len(v), '| wrong in 3 of 4 plans or more', sum(x['wrong'] >= .75 for x in v), '| turn wrong', sum(x['turn_wrong'] >= .75 for x in v), '| sure it is right already', sum(x['stays'] >= .75 for x in v), flush=True)
        for low, high in ((0, 10), (10, 30), (30, 60), (60, 181)):
            o = [x for x in v if low <= x['need_deg'] < high]
            if o:
                print(f'   turn {low}-{high}: {len(o)} | wrong {np.mean([x["wrong"] >= .75 for x in o]):.0%} turn wrong {np.mean([x["turn_wrong"] >= .75 for x in o]):.0%} sure already {np.mean([x["stays"] >= .75 for x in o]):.0%} | off, median {np.median([x["off_mm"] for x in o]):.1f} mm {np.median([x["off_deg"] for x in o]):.1f} deg')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
