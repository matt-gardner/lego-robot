"""usage: extract.py LINKS.json OUT_DIR PROCESSES [LIMIT]. One row per correction: what the model gets at the decision, what the answer does, manners. Only reads the data."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import pickle
import sys
import traceback

import mujoco
import numpy as np

from collect_trajectories import ROBOT
from so101 import arm_planner as planner
from so101.control_model.live_amodal import sight
from so101.pose_picture import PosePicture, Shapes
from so101.trajectory_data import load_trajectory

B = Path('/mnt/data/lego-planner-takeover')
DATA = B / 'data'
STEPS = np.r_[0:51]  # Of the 30 a second that the policy plans.
state = {}


def camera(picture):
    c = picture.model.camera('wrist').id
    return picture.data.cam_xpos[c].copy(), picture.data.cam_xmat[c].reshape(3, 3).copy()


def wrist_which(picture, arm=True):
    options = mujoco.MjvOption()
    options.geomgroup[2] = arm
    r = picture.renderer
    r.enable_segmentation_rendering()
    try:
        r.update_scene(picture.data, 'wrist', options)
        seen = r.render()
    finally:
        r.disable_segmentation_rendering()
    return np.where(seen[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seen[..., 0], -1)


def rot(q):
    return planner.rotation(q)


def row_of(rid, folder):
    if 'arm' not in state:
        state['arm'] = planner.Arm(str(DATA / 'robot' / ROBOT))
        state['shapes'] = Shapes()
    arm = state['arm']
    rec = load_trajectory(Path(folder), piles=DATA / 'piles', robots=DATA / 'robot')
    doc, command = rec.doc, rec.command
    entry = doc.get('correction') or dict(decision_tick=doc['prefix_ticks'] or 0, kind='recording')  # An ordinary recording starts at the beginning, a place where its own part begins.
    d, target, goal = int(entry['decision_tick']), command['target_index'], command['goal_xy']
    asked, applied = rec['requested_joint_targets_rad'], rec['applied_joint_targets_rad']
    try:
        q = rec['tick_joint_positions_rad']
    except KeyError:  # Two old recordings have the joints only 30 times a second.
        q = np.array([np.interp(np.arange(len(asked) + 1), rec.observation_ticks, column) for column in rec['joint_positions_rad'].T]).T
    times, bodies, links, phase = rec['time_s'], rec['body_poses_xyz_wxyz'].astype(float), rec['arm_poses_xyz_wxyz'].astype(float), rec['tick_phase']
    k = int(np.searchsorted(rec.observation_ticks, d))
    k = min(k, len(times) - 1)
    ticks = np.minimum(d + np.round(STEPS / 30 * 500).astype(int), len(asked) - 1)
    back = np.maximum(d - np.round(np.arange(3, -1, -1) / 30 * 500).astype(int), 0)
    hands = np.array([arm.site(q[min(t, len(q) - 1)]) for t in ticks[::5]])
    row = dict(id=rid, folder=folder, command=command['phrase'], pile=doc['pile_id'], attempt=entry.get('attempt'), decision=entry.get('decision'), kind=entry['kind'], made=entry.get('made'), stage=entry.get('stage'), differs=entry.get('differs'),
               moment=entry.get('moment'), same=(entry.get('same_state') or {}).get('id'), old_pixels=(entry.get('same_state') or {}).get('target_pixels'), twin=entry.get('twin'), target=target, goal=goal, decision_tick=d,
               q=q[back], applied=applied[np.maximum(back - 1, 0)], plan=asked[ticks], hands=hands, seconds=(len(asked) - d) / 500, outcome=doc.get('outcome') or {})
    # Hand and piece, and the piece in the hand's frame.
    hand = arm.site(q[d])
    turn = rot(hand[3:])
    piece = bodies[k, target]
    row.update(piece_in_hand=turn.T @ (piece[:3] - hand[:3]), piece_turn=(turn.T @ rot(piece[3:])).ravel(), piece=piece, piece_path=bodies[np.minimum(k + STEPS[::5], len(bodies) - 1), target])
    # What the camera sees.
    picture = PosePicture(rec.parts, rec.static_boxes, target, 320, 240, fine=False, shapes=state.get('shapes'))
    try:
        picture.pose(bodies[k], links[k])
        seen = wrist_which(picture)
        row['pixels'] = int((seen == picture.target_geom).sum())
        row['pixels_bare'] = int((wrist_which(picture, False) == picture.target_geom).sum())
        where = np.argwhere(seen == picture.target_geom)
        row['seen_at'] = where.mean(0).tolist() if len(where) else None
        origin, basis = camera(picture)
    finally:
        picture.close()
    cloud0 = planner.surface_points(json.dumps(rec.parts[target]) if isinstance(rec.parts[target], dict) else rec.parts[target])
    cloud = cloud0 @ rot(piece[3:]).T + piece[:3]
    middle = (cloud0.min(0) + cloud0.max(0)) / 2 @ rot(piece[3:]).T + piece[:3]
    row['sight'] = np.array(sight(cloud, middle, origin, basis))
    row['centre'] = planner.box_centre(cloud)
    if goal:
        a = np.arange(64) * 2 * np.pi / 64
        g = np.array([*goal, planner.TABLE_Z if command['phrase'] == 'push' else 0.])
        row['goal_sight'] = np.array(sight(g + (.008 if command['phrase'] == 'push' else .01) * np.c_[np.cos(a), np.sin(a), 0 * a], g, origin, basis))
        row['from_goal_mm'] = float(np.linalg.norm(row['centre'][:2] - goal) * 1e3)
    row['bottom_mm'] = float((cloud[:, 2].min() - planner.TABLE_Z) * 1e3)
    raws = [json.dumps(p) if isinstance(p, dict) else p for p in rec.parts]
    row['covered'] = planner.covered(planner.Scene(tuple(raws), bodies[k], [list(w) for w in rec.static_boxes]), target)
    # Manners of the whole answer, up to the retreat.
    done = np.flatnonzero(phase[d:] == 'retract')
    end = d + int(done[0]) if len(done) else len(asked)
    some = np.arange(d, min(end, len(q) - 1), 17)
    if len(some) > 2:
        path = np.array([arm.site(q[t])[:3] for t in some])
        steps = np.linalg.norm(np.diff(path, axis=0), axis=1) / (17 / 500)
        joint = np.abs(np.diff(q[some], axis=0)) / (17 / 500)
        row.update(speed=np.quantile(steps, [.5, .9, 1.]), joint_speed=joint.max(0), length_mm=float(steps.sum() * 17 / 500 * 1e3), rise_mm=float((path[:, 2].max() - path[0, 2]) * 1e3), straight_mm=float(np.linalg.norm(path[-1] - path[0]) * 1e3), low_mm=float(path[:, 2].min() * 1e3))
    behind = np.abs(applied[d:] - q[d + 1:d + 1 + len(applied) - d])
    row.update(behind_deg=np.degrees(behind.max(0)), behind_at=(behind.argmax(0) / 500).tolist(), behind_phase=[str(phase[d + i]) for i in behind.argmax(0)], behind_begin=np.degrees(np.abs(applied[max(d - 1, 0)] - q[d])), ends_at=(end - d) / 500)
    gap = np.degrees(applied[d:] - q[d + 1:d + 1 + len(applied) - d])
    lag = []
    for j in range(5):  # Each joint where it is worst: how far command and joint went since it was within 5 degrees, and how fast the command turned.
        t = int(np.abs(gap[:, j]).argmax())
        b = t
        while b > 0 and abs(gap[b, j]) > 5:
            b -= 1
        speed = np.abs(np.degrees(asked[d + 10:, j] - asked[d:-10, j])) * 50
        lag.append(dict(worst=float(gap[t, j]), command_moves=float(np.degrees(applied[d + t, j] - applied[d + b, j])), joint_moves=float(np.degrees(q[d + t + 1, j] - q[d + b + 1, j])), over_10_s=float((np.abs(gap[:, j]) > 10).sum() / 500), fastest_command=float(speed.max(initial=0)), at_s=t / 500, since_s=b / 500, q=float(np.degrees(q[d + t + 1, j]))))
    row['lag'] = lag
    names, first = np.unique(phase[d:], return_index=True)
    row['phases'] = [str(names[i]) for i in np.argsort(first)]
    row['phase_from'] = {str(n): float(f / 500) for n, f in zip(names, first)}
    if command['phrase'] == 'place':
        jaw = asked[d:end, 5]
        let = np.flatnonzero(phase[d:] == 'release')
        row['release_s'] = float(let[0] / 500) if len(let) else None
        if len(let):
            i = min(int(np.searchsorted(rec.observation_ticks, d + let[-1])), len(bodies) - 1)  # The last release of the answer.
            starts = let[np.r_[True, np.diff(let) > 1]]
            i = min(int(np.searchsorted(rec.observation_ticks, d + starts[-1])), len(bodies) - 1)
            p = bodies[i, target]
            c = cloud0 @ rot(p[3:]).T + p[:3]
            row.update(release_off_mm=float(np.linalg.norm(planner.box_centre(c)[:2] - goal) * 1e3), release_up_mm=float((c[:, 2].min() - planner.TABLE_Z) * 1e3), releases=len(starts))
    return row


def work(item):
    try:
        return row_of(*item)
    except Exception as error:
        return dict(id=item[0], folder=item[1], error=f'{type(error).__name__}: {error}', trace=traceback.format_exc()[-600:])


def main():
    links, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    items = [(i, s.replace('/Volumes/App Storage/lego-robot/planner', str(B))) for i, s in links['link'].items()]
    items = [items[i] for i in np.random.default_rng(1).permutation(len(items))]
    if len(sys.argv) > 4:
        items = items[:int(sys.argv[4])]
    out.mkdir(exist_ok=True)
    have = {p.stem for p in out.glob('*.pkl')}
    chunks = [(n, items[n:n + 100]) for n in range(0, len(items), 100) if str(n) not in have]
    if int(sys.argv[3]) == 1:  # A pool of one hangs when its worker has done its share.
        for n, rows in chunks:
            (out / f'{n}.pkl').write_bytes(pickle.dumps([work(item) for item in rows]))
        return
    with ProcessPoolExecutor(int(sys.argv[3]), mp_context=multiprocessing.get_context('spawn'), max_tasks_per_child=8) as pool:
        for n, rows in chunks:
            rows = list(pool.map(work, rows, chunksize=5))
            (out / f'{n}.tmp').write_bytes(pickle.dumps(rows))
            (out / f'{n}.tmp').rename(out / f'{n}.pkl')
            print(n, sum('error' in r for r in rows), flush=True)


if __name__ == '__main__':
    main()
