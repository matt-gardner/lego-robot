"""Existing successful pushes in which the hand rose between two strokes although the table around it was free. One JSON line each."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = ['/workspace/lego-steer/src', '/workspace/lego-steer/scripts']
import numpy as np
import collect_trajectories as c
from so101 import arm_planner as p
from so101.sft_view import SftView, current, held_sets
from so101.trajectory_data import load_trajectory
D = Path('/mnt/dockyard/lego-robot-data/data')
arm = None


def one(folder):
    global arm
    doc = json.loads((folder / 'trajectory.json').read_bytes())
    if doc['command']['phrase'] != 'push' or doc['success'] is not True or doc['sft_exclusion']:
        return None
    arm = arm or c.load_arm(str(D / 'robot' / c.ROBOT))
    t = load_trajectory(folder)
    phase, target = t['tick_phase'], doc['command']['target_index']
    change = np.flatnonzero(np.r_[True, phase[1:] != phase[:-1]])
    names, lifts = [str(phase[i]) for i in change], []
    for k, name in enumerate(names):
        nxt = next((j for j in range(k + 1, len(names)) if names[j] == 'push'), None)
        if name != 'retract' or nxt is None:
            continue
        f = max(0, int(np.searchsorted(t.observation_ticks, change[k])) - 1)
        clouds = [p.surface_points(raw) @ p.rotation(q[3:]).T + q[:3] for raw, q in zip(t.pile.part_bytes, t['body_poses_xyz_wxyz'][f])]
        others = np.vstack([*(x for i, x in enumerate(clouds) if i != target), *(p.box_points(*w) for w in t.static_boxes)]) if len(clouds) > 1 else np.empty((0, 3))
        own = clouds[target]
        near = float(p.cKDTree(others[:, :2]).query(own[:, :2])[0].min() * 1e3) if len(others) else 999.
        q, start = t['tick_joint_positions_rad'][change[k]], t['requested_joint_targets_rad'][change[nxt]]
        free = p.around(arm, np.asarray(q, float), dict(path=[np.asarray(start, float)]), own, p.box_centre(own), others) is not None
        lifts.append(dict(near_mm=round(near), way_free=free))
    placement = doc.get('placement') or {}
    return dict(id='/'.join(folder.parts[-2:]), pile=doc['pile_id'], target=target, pieces=len(t.parts), strokes=names.count('push'), lifts=lifts, version=(doc.get('engine') or {}).get('version'))


if __name__ == '__main__':
    report = SftView(D / 'sft/revisions' / current(D / 'sft')).report
    train = {report['segments'][k]['trajectory'] for k in report['train_segments']}
    held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
    reserved = set(c.reserved_piles(D)[0])
    with Pool(1, maxtasksperchild=400) as pool, open('/tmp/feas/open-lifts.jsonl', 'w') as out:
        for r in pool.imap_unordered(one, [x.parent for x in sorted((D / 'trajectories').glob('pile_*/traj_*/trajectory.json'))], chunksize=20):
            if r:
                r['split'] = 'validation' if r['id'] in held or r['pile'] in reserved else 'training' if r['id'] in train else 'not in view'
                out.write(json.dumps(r) + '\n')
    print('finished')
