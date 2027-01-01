"""Panel for strokes that go aside (coordinator, Dec 31: the largest group among the played failures of practice-3; there the hand itself went the wrong way in 96%).
Held back: ask-only piles, recordings not in the ordinary training set, one a pile.
  stroke:  a stroke that moves the piece 15 mm or more begins in 0.3 or 1 s. Which way does the plan carry the hand once it is low, against the goal's direction from the piece? The recording's own hand beside it.
  turned:  the last stroke has just ended, hand at the piece; the goal is put 60 mm to the left or right of the stroke instead. After 1.7 s: is the hand on the side away from the goal, and did it drag (move 8 mm or more level, away from the goal, before it had risen 8 mm)?
  taught:  the two-direction states of at-piece-batch-*, TRAINING states: the planner's own answer is known, so it says what these two measures give for a right one.
usage: aside_panel.py prepare [COUNT=40] | planner | NAME=WEIGHTS ..."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

import push_panel as p

FILE = p.W / 'aside-panel.pkl'
turned = lambda way, degrees: np.array([[np.cos(np.radians(degrees)), -np.sin(np.radians(degrees))], [np.sin(np.radians(degrees)), np.cos(np.radians(degrees))]]) @ way


def prepare(count):
    from so101 import trajectory_data
    from so101.control_model.live_policy import LivePolicy  # noqa: F401  Loads its names before the loader is replaced.
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.corrections import decision_frame
    from so101.rollout_policy import World
    from so101.sft_view import SftView, current

    data, lists = p.ROOT / 'data', json.loads((p.W / 'barred-piles.json').read_text())
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    never = set(lists['barred']) | set(report['validation_piles']) | set(json.loads((Path(os.environ['LEGO_PLANNER']) / 'results/unused-piles/probe.json').read_text()))
    taught = {row['trajectory'] for row in report['recordings'].values()}
    weights = p.ROOT / 'outputs/night-1/weights-1500-mean'
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    load, rig, rows = trajectory_data.load_trajectory, wrist_rig(), []

    def ask(kind, folder, t, frame, goal, **more):
        bodies, joints, applied, own = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['joint_positions_rad']), np.asarray(t['applied_joint_targets_rad']), t.command['target_index']
        links, ticks, limits = np.asarray(t['arm_poses_xyz_wxyz']).reshape(len(bodies), -1, 7), np.asarray(t.observation_ticks), np.asarray(t.joint_limits)
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        kept = t.command
        t.__dict__['command'] = {**kept, 'goal_xy': np.asarray(goal, float).tolist()}
        trajectory_data.load_trajectory = lambda _: t
        try:
            world = World(folder, config, norm, {'samples': 256}, Errors())
        finally:
            trajectory_data.load_trajectory = load
        assert np.allclose(world.view.live.command['goal_xy'], goal)
        belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:frame + 1, own], links[:frame + 1, rig['link']], rig, joints[:frame + 1, JAW], told[:frame + 1, JAW])
        sample = world.look(frame, 0, joints[frame - 3:frame + 1], told[frame - 3:frame + 1], links[:frame + 1], bodies[:frame + 1], belief, f'0:{folder.name}')
        t.__dict__['command'] = kept
        later = np.minimum(frame + 1 + np.arange(50), len(joints) - 1)
        rows.append(dict(kind=kind, id=f'{folder.parent.name}/{folder.name}', pile=folder.parent.name, frame=int(frame), sample=sample, limits=limits, piece=bodies[frame, own, :3], goal=np.asarray(goal, float), start=p.hand(joints[frame]),
                         recorded=np.array([p.hand(joints[f]) for f in later]) if kind != 'turned' else None, **more))

    piles = [f for f in sorted((data / 'trajectories').glob('pile_*')) if int(hashlib.sha256(f.name.encode()).hexdigest(), 16) % 5 == 0 and f.name not in never and f.name in set(lists['checked'])]
    done = {'stroke': 0, 'turned': 0}
    for pile in [piles[i] for i in np.random.default_rng(31).permutation(len(piles))]:
        if min(done.values()) >= count:
            break
        for folder in sorted(pile.glob('traj_*')):
            if f'{pile.name}/{folder.name}' in taught or json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] != 'push':
                continue
            t = load(folder)
            fits, phases = p.moments(t), [str(x) for x in t['phase']]
            bodies, goal = np.asarray(t['body_poses_xyz_wxyz'])[:, t.command['target_index'], :2], np.asarray(t.command['goal_xy'], float)
            begins = [f for f in range(20, len(phases)) if phases[f] == 'push' and phases[f - 1] != 'push']
            ends = [next((g for g in range(f, len(phases)) if phases[g] != 'push'), len(phases) - 1) for f in begins]
            strokes = [(f, e) for f, e in zip(begins, ends) if np.linalg.norm(bodies[e] - bodies[f]) >= .015 and np.linalg.norm(goal - bodies[f]) >= .02]
            if fits is None or not strokes:
                continue
            if done['stroke'] < count:
                f, e = strokes[done['stroke'] % len(strokes)]
                f += int(np.argmax(np.linalg.norm(bodies[f:e + 1] - bodies[f], axis=1) > .001))  # The piece begins to move: the phase begins about a second earlier, and until then the hand hardly moves.
                for before in (10, 30):
                    ask('stroke', folder, t, f - before, goal, before=before, moved=bodies[e] - bodies[f])
                done['stroke'] += 1
            if done['turned'] < count:
                (last, _, _), way, _ = fits
                sides = {side: bodies[last] + .06 * turned(way, side) for side in (90, -90)}
                if all(.13 < np.linalg.norm(g) < .32 for g in sides.values()):
                    for side, g in sides.items():
                        ask('turned', folder, t, last, g, side=side)
                    done['turned'] += 1
            p.say(done, folder.name)
            break  # One recording a pile.
    P = Path(os.environ['LEGO_PLANNER']) / 'other-commands'
    for file in sorted(P.glob('at-piece-batch-*/pairs.json')):
        for row in json.loads(file.read_text()):
            if row.get('kind') == 'two directions':
                for key in ('original', 'second'):
                    folder = file.parent / 'trajectories' / '/'.join(row[key].split('/')[-2:])
                    t = load(folder)
                    ask('taught', folder, t, decision_frame(t), t.command['goal_xy'], batch=file.parent.name)
    FILE.with_suffix('.part').write_bytes(pickle.dumps(rows))
    FILE.with_suffix('.part').replace(FILE)
    p.say('ASIDE PANEL READY', {k: sum(r['kind'] == k for r in rows) for k in ('stroke', 'turned', 'taught')}, 'piles', len({r['pile'] for r in rows}))


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9), -1, 1))))


def measure(row, path):
    """What one path of the hand does, the plan's or the planner's."""
    path = np.vstack([row['start'], path])
    goal = (row['goal'] - row['piece'][:2]) / np.linalg.norm(row['goal'] - row['piece'][:2])
    if row['kind'] == 'stroke':
        low = int(row['before'])  # The stroke begins here.
        way = path[min(low + 30, 50), :2] - path[low, :2]
        return dict(off=angle(way, goal) if np.linalg.norm(way) > .005 else None)
    rises = np.flatnonzero(path[:, 2] - np.minimum.accumulate(path[:, 2]) > .008)
    before = path[:(rises[0] if len(rises) else len(path)), :2]
    back = float(max(((before[0] - q) @ goal for q in before), default=0))
    return dict(behind=float((row['piece'][:2] - path[-1, :2]) @ goal) > .005, drags=back >= .008, rises=bool(len(rises)))


def apart(both):
    """Two goals from one state: how far apart the two answers put the hand after 1.7 s, along the line between the goals; the hand belongs on the other side of the piece, so mm > 0 is right. From 10 mm on they count as told apart."""
    found = []
    for (a, some), (b, others) in zip(both[::2], both[1::2]):
        line = (a['goal'] - b['goal']) / np.linalg.norm(a['goal'] - b['goal'])
        found += [1000 * float((y[-1] - x[-1])[:2] @ line) for x, y in zip(some, others)]
    return dict(told_apart=round(float(np.mean(np.array(found) >= 10)), 3), apart_mm=np.percentile(found, [20, 50, 80]).round(0).tolist())


def summary(rows, paths):
    """``paths``: for every row a list of paths."""
    out = {}
    for name, own in (('stroke in 0.3 s', lambda r: r['kind'] == 'stroke' and r['before'] == 10), ('stroke in 1 s', lambda r: r['kind'] == 'stroke' and r['before'] == 30), ('turned', lambda r: r['kind'] == 'turned'), ('taught', lambda r: r['kind'] == 'taught')):
        found = [measure(r, path) for r, some in zip(rows, paths) if own(r) for path in some]
        if not found:
            continue
        if 'off' in found[0]:
            off = [f['off'] for f in found if f['off'] is not None]
            out[name] = dict(degrees_off=np.percentile(off, [50, 80]).round(1).tolist(), over_30=round(float(np.mean(np.array(off) > 30)), 3), over_90=round(float(np.mean(np.array(off) > 90)), 3), hardly_moves=len(found) - len(off), of=len(found))
        else:
            out[name] = dict(on_the_right_side=round(float(np.mean([f['behind'] for f in found])), 3), drags=round(float(np.mean([f['drags'] for f in found])), 3), rises=round(float(np.mean([f['rises'] for f in found])), 3), **apart([(r, some) for r, some in zip(rows, paths) if own(r)]), of=len(found))
    return out


def panel(decide, s):
    from so101.trajectory_data import decode_actions, decode_joints

    began, rows, paths = time.time(), pickle.loads(FILE.read_bytes()), []
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(2):
            chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['pile']}/{r['frame']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]  # The same noise for both goals.
            both.append([np.array([p.hand(j) for j in decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32), s), r['limits'])]) for r, c in zip(some, chunks)])
        paths += list(zip(*both))
    return dict(summary(rows, paths), took_s=round(time.time() - began, 1))


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif sys.argv[1] == 'planner':
        rows = [r for r in pickle.loads(FILE.read_bytes()) if r['recorded'] is not None]
        p.say('planner', json.dumps(summary(rows, [[r['recorded']] for r in rows])))
    else:
        import torch
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy

        for word in sys.argv[1:]:
            name, weights = word.split('=')
            loaded = load_entity_checkpoint(p.ROOT / 'outputs' / weights, 'mps')
            loaded[0].float().eval()
            with torch.no_grad():
                p.say(name, json.dumps(panel(BatchPolicy(loaded, sizes=(16,)).decide, loaded[2])))
            del loaded
            torch.mps.empty_cache()
