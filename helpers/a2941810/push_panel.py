"""Panel for "is the push done?" (coordinator, Dec 30): the moments after the last stroke of recorded pushes, each asked twice. With the recorded goal (piece within 5 mm of it) the hand should leave; with the goal moved 10 to 20 mm further along the stroke, everything else the same, it should stay or come back for another one.
Ask-only piles, and only recordings that are not in the ordinary training set. Moments: at the piece (the stroke has just ended), leaving (0.4 s later), gone (hand 12 cm or more away). Nothing is taught from them.
usage: push_panel.py prepare [COUNT=30]  |  push_panel.py NAME=WEIGHTS ...  (WEIGHTS below outputs)      prepare renders (GPU, small); the rest needs the model."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
FILE, MOMENTS, MOVED = W / 'push-panel.pkl', ('at the piece', 'leaving', 'gone'), .02  # Metres the hand must move from or to the piece within the plan's 1.7 s.
say = lambda *a: print(time.strftime('%T'), *a, flush=True)
robot = None


def hand(joints):
    global robot
    if robot is None:
        from quick import Quick
        robot = Quick().robot
    place, turn = robot.frames(joints)[4]
    return np.asarray(place) + np.asarray(turn) @ robot.site_offset


def moments(trajectory):
    """The three frames after the last stroke, its direction along the table, and how far the piece lies from the goal; None if the recording does not fit."""
    import homes

    first = homes.home_of(trajectory)
    if first is None:
        return None
    bodies, joints, phases = np.asarray(trajectory['body_poses_xyz_wxyz'])[:, trajectory.command['target_index'], :3], np.asarray(trajectory['joint_positions_rad']), [str(p) for p in trajectory['phase']]
    begins = first
    while begins and phases[begins - 1] == 'push':
        begins -= 1
    way = (bodies[first] - bodies[begins])[:2]
    away = np.array([np.linalg.norm(hand(joints[f]) - bodies[f]) for f in range(first, len(bodies))])
    gone = np.flatnonzero(away >= .12)
    off = np.linalg.norm(bodies[first, :2] - np.asarray(trajectory.command['goal_xy'], float))
    if np.linalg.norm(way) < .01 or off > .005 or not len(gone) or gone[0] < 15 or first < 4:
        return None
    return (first, first + 12, first + int(gone[0])), way / np.linalg.norm(way), off


def prepare(count):
    from so101 import trajectory_data
    from so101.control_model.live_policy import LivePolicy  # noqa: F401  Loads its names before the loader is replaced.
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World
    from so101.sft_view import SftView, current

    data, lists = ROOT / 'data', json.loads((W / 'barred-piles.json').read_text())
    report = SftView(data / 'sft/revisions' / current(data / 'sft')).report
    never = set(lists['barred']) | set(report['validation_piles']) | set(json.loads((Path(os.environ['LEGO_PLANNER']) / 'results/unused-piles/probe.json').read_text()))
    taught = {row['trajectory'] for row in report['recordings'].values()}
    ask = [folder for folder in sorted((data / 'trajectories').glob('pile_*')) if int(hashlib.sha256(folder.name.encode()).hexdigest(), 16) % 5 == 0 and folder.name not in never and folder.name in set(lists['checked'])]
    weights = ROOT / 'outputs/night-1/weights-1500-mean'
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    load, rows, rig, why = trajectory_data.load_trajectory, [], wrist_rig(), {}
    for pile in [ask[i] for i in np.random.default_rng(30).permutation(len(ask))]:
        if len(rows) >= 6 * count:
            break
        for folder in sorted(pile.glob('traj_*')):
            if f'{pile.name}/{folder.name}' in taught or json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] != 'push':
                continue
            t = load(folder)
            fits = moments(t)
            if fits is None:
                why['does not fit'] = why.get('does not fit', 0) + 1
                continue
            frames, way, off = fits
            goal, more = np.asarray(t.command['goal_xy'], float), (.010, .015, .020)[len(rows) // 6 % 3]
            bodies, links, joints, applied = (np.asarray(t[name]) for name in ('body_poses_xyz_wxyz', 'arm_poses_xyz_wxyz', 'joint_positions_rad', 'applied_joint_targets_rad'))
            links = links.reshape(len(bodies), -1, 7)
            ticks, own, limits = np.asarray(t.observation_ticks), t.command['target_index'], np.asarray(t.joint_limits)
            told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
            for state, where in (('done', goal), ('short', bodies[frames[0], own, :2] + more * way)):
                t.__dict__['command'] = {**t.command, 'goal_xy': where.tolist()}
                trajectory_data.load_trajectory = lambda _: t
                world = World(folder, config, norm, {'samples': 256}, Errors())
                trajectory_data.load_trajectory = load
                assert np.allclose(world.view.live.command['goal_xy'], where)
                for moment, f in zip(MOMENTS, frames):
                    belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:f + 1, own], links[:f + 1, rig['link']], rig, joints[:f + 1, JAW], told[:f + 1, JAW])
                    sample = world.look(f, 0, joints[f - 3:f + 1], told[f - 3:f + 1], links[:f + 1], bodies[:f + 1], belief, f'0:{folder.name}')
                    later = min(f + 50, len(joints) - 1)
                    rows.append(dict(id=f'{pile.name}/{folder.name}', pile=pile.name, state=state, moment=moment, frame=int(f), sample=sample, limits=limits, piece=bodies[f, own, :3], told=told[f],
                                     off_mm=round(1000 * float(np.linalg.norm(bodies[f, own, :2] - where)), 1), now=float(np.linalg.norm(hand(joints[f]) - bodies[f, own, :3])), recorded=float(np.linalg.norm(hand(joints[later]) - bodies[f, own, :3]))))
            say(len(rows) // 6, folder.name, 'of', len(t.parts), 'pieces')
            break  # One recording a pile.
    FILE.with_suffix('.part').write_bytes(pickle.dumps(rows))
    FILE.with_suffix('.part').replace(FILE)
    for moment in MOMENTS:
        own = [r for r in rows if r['moment'] == moment]
        say(moment, len(own), 'hand from piece now, cm', np.percentile([100 * r['now'] for r in own], [10, 50, 90]).round(1), 'after 1.7 s in the recording', np.percentile([100 * r['recorded'] for r in own if r['state'] == 'done'], [10, 50, 90]).round(1), '| piece off, mm',
            {s: np.percentile([r['off_mm'] for r in own if r['state'] == s], [0, 50, 100]).tolist() for s in ('done', 'short')})
    say('PUSH PANEL READY', len(rows), 'states on', len({r['pile'] for r in rows}), 'piles', why)


def leaving_how(path, piece, now):
    """How a plan with the hand still at the piece leaves it (05e6eddd, Dec 31, 1,617 lifts of the planner): after 1.7 s the hand has gone level by 1 to 6 mm when it comes back for another stroke, by 13 to 22 mm on the way home; from the piece both are as far. Only told apart when the lift begins at once."""
    if np.linalg.norm(path[-1] - piece) - now <= MOVED:
        return 'stays'
    begins = int(np.flatnonzero(path[:, 2] - np.minimum.accumulate(path[:, 2]) > .003)[0]) if (path[:, 2] - np.minimum.accumulate(path[:, 2]) > .003).any() else len(path)
    if begins > 9:
        return 'leaves, lift too late to tell' if begins < len(path) else 'leaves without a lift'
    return 'another stroke' if np.linalg.norm(path[-1, :2] - path[begins, :2]) <= .010 else 'goes home'


def panel(decide, statistics):
    """``decide(samples, seeds)`` as BatchPolicy. Shares of the plans, two draws of noise a state."""
    from so101.trajectory_data import decode_actions, decode_joints

    began, rows, moves, how = time.time(), pickle.loads(FILE.read_bytes()), [], {}
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(2):
            chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{r['frame']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]  # The same noise for both goals.
            plans = [decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32), statistics), r['limits']) for r, c in zip(some, chunks)]
            both.append([np.linalg.norm(hand(plan[-1]) - r['piece']) - r['now'] for r, plan in zip(some, plans)])
            for r, plan in zip(some, plans):
                if r['moment'] == MOMENTS[0]:
                    kind = leaving_how(np.array([hand(j) for j in plan]), r['piece'], r['now'])
                    own = how.setdefault(r['state'], {})
                    own[kind] = own.get(kind, 0) + 1
        moves += list(zip(*both))
    moves, out = np.array(moves), {}
    for moment in MOMENTS:
        for state in ('done', 'short'):
            own = moves[[r['moment'] == moment and r['state'] == state for r in rows]]
            out[f'{state}, {moment}'] = dict(leaves=round(float((own > MOVED).mean()), 3), comes_back=round(float((own < -MOVED).mean()), 3))
    return dict(done_leaves=round(float(np.mean([out[f'done, {moment}']['leaves'] for moment in MOMENTS])), 3), short_stays=round(1 - float(np.mean([out[f'short, {moment}']['leaves'] for moment in MOMENTS[:2]])), 3),
                short_comes_back=out['short, gone']['comes_back'], done_comes_back=out['done, gone']['comes_back'], of=len(rows) // 6, parts=out, at_the_piece=how, took_s=round(time.time() - began, 1))  # Stays: hand still at the piece; comes back: hand gone already.


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    else:
        import torch
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy

        for word in sys.argv[1:]:
            name, weights = word.split('=')
            loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
            loaded[0].float().eval()
            with torch.no_grad():
                say(name, json.dumps(panel(BatchPolicy(loaded, sizes=(16,)).decide, loaded[2])))
            del loaded
            torch.mps.empty_cache()
