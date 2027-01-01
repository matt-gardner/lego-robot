"""Can short and done be learned at all? The push panel's question on the TRAINING pairs themselves (pairs.json): hand gone and leaving, piece short (should come back) and piece done (should not), one pair a recording. Shown beside the same moments with the goal exchanged: only the told goal differs then, not the picture nor the motion.
usage: pair_panel.py prepare [COUNT=40]  |  pair_panel.py NAME=WEIGHTS ...  (WEIGHTS below outputs)       prepare renders (GPU, small); a score needs the model, some 20 s. Training recordings: never a success rate, never against the ask-only panel."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np

import push_panel as p

W, ROOT, FILE = p.W, p.ROOT, p.W / 'pair-panel.pkl'


def prepare(count):
    from so101 import trajectory_data
    from so101.control_model.live_policy import LivePolicy  # noqa: F401
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.rolling_resident import Snapshot
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World

    found = json.loads((W / 'pairs.json').read_text())
    C = ROOT / 'data/corrections' / found['set']
    recordings = Snapshot(C / 'sft').view.report['recordings']
    weights = ROOT / 'outputs/night-1/weights-1500-mean'
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    load, rig, rng, rows = trajectory_data.load_trajectory, wrist_rig(), np.random.default_rng(5), []
    names = sorted(found['pairs'])
    for rid in [names[i] for i in rng.permutation(len(names))][:count]:
        one = found['pairs'][rid][rng.integers(len(found['pairs'][rid]))]
        frames = dict(short=int(one[0].rsplit(':', 1)[1]), done=int(one[1 + rng.integers(len(one) - 1)].rsplit(':', 1)[1]))
        folder = C / 'trajectories' / recordings[rid]['trajectory']
        t = load(folder)
        own, limits, ticks = t.command['target_index'], np.asarray(t.joint_limits), np.asarray(t.observation_ticks)
        bodies, links, joints, applied = (np.asarray(t[name]) for name in ('body_poses_xyz_wxyz', 'arm_poses_xyz_wxyz', 'joint_positions_rad', 'applied_joint_targets_rad'))
        links = links.reshape(len(bodies), -1, 7)
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
        goal = np.asarray(t.command['goal_xy'], float)
        off = {k: goal - bodies[f, own, :2] for k, f in frames.items()}  # From the piece to the goal, as recorded.
        for state, f in frames.items():
            for shown in ('own goal', 'goal exchanged'):
                means = state if shown == 'own goal' else dict(short='done', done='short')[state]
                where = goal if shown == 'own goal' else bodies[f, own, :2] + off[means]
                t.__dict__['command'] = {**t.command, 'goal_xy': where.tolist()}
                trajectory_data.load_trajectory = lambda _: t
                try:
                    world = World(folder, config, norm, {'samples': 256}, Errors())
                finally:
                    trajectory_data.load_trajectory = load
                belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:f + 1, own], links[:f + 1, rig['link']], rig, joints[:f + 1, JAW], told[:f + 1, JAW])
                sample = world.look(f, 0, joints[f - 3:f + 1], told[f - 3:f + 1], links[:f + 1], bodies[:f + 1], belief, f'0:{folder.name}')
                rows.append(dict(id=rid, state=means, moment=shown, picture=state, frame=f, sample=sample, limits=limits, piece=bodies[f, own, :3], told=told[f], now=float(np.linalg.norm(p.hand(joints[f]) - bodies[f, own, :3])), off_mm=1000 * float(np.linalg.norm(bodies[f, own, :2] - where))))
    FILE.write_bytes(pickle.dumps(rows))
    p.say('PAIR PANEL READY', len(rows), 'states of', len({r['id'] for r in rows}), 'training recordings of', found['set'], '| off, mm', {s: np.percentile([r['off_mm'] for r in rows if r['state'] == s], [10, 50, 90]).round(1).tolist() for s in ('done', 'short')})


def score(decide, statistics):
    from so101.trajectory_data import decode_actions, decode_joints

    rows, moves = pickle.loads(FILE.read_bytes()), []
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(2):
            chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{r['frame']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
            both.append([np.linalg.norm(p.hand(decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32), statistics), r['limits'])[-1]) - r['piece']) - r['now'] for c, r in zip(chunks, some)])
        moves += list(zip(*both))
    moves, out = np.array(moves), {}
    for shown in ('own goal', 'goal exchanged'):
        for picture in ('short', 'done'):
            own = [r['moment'] == shown and r['picture'] == picture for r in rows]
            means = next(r['state'] for r, there in zip(rows, own) if there)
            out[f'{shown}: picture of {picture}, goal says {means}'] = dict(comes_back=round(float((moves[own] < -p.MOVED).mean()), 3), leaves=round(float((moves[own] > p.MOVED).mean()), 3))
    back = {(s, m): np.mean([moves[i] < -p.MOVED for i, r in enumerate(rows) if r['state'] == s and r['moment'] == m]) for s in ('short', 'done') for m in ('own goal', 'goal exchanged')}
    return dict(gap_own_goal=round(float(back['short', 'own goal'] - back['done', 'own goal']), 3), gap_same_picture=round(float(np.mean([back['short', m] - back['done', m] for m in ('own goal', 'goal exchanged')])), 3), of=len(rows) // 4, parts=out)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    else:
        import torch
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy

        for word in sys.argv[1:]:
            name, weights = word.split('=')
            loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
            loaded[0].float().eval()
            with torch.no_grad():
                p.say(name, json.dumps(score(BatchPolicy(loaded, sizes=(16,)).decide, loaded[2])))
            del loaded
            torch.mps.empty_cache()
