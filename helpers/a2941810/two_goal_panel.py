"""The taught states with two goals (pairs.json, same state) asked again: picture, arm and motion the same to the bit, only the goal differs. How often the plan comes back when the goal says short, and when it says done. TRAINING states: says whether it can be learned, never how good it is; the push panel asks piles never taught.
usage: two_goal_panel.py prepare  |  two_goal_panel.py NAME=WEIGHTS ..."""
import hashlib
import json
import pickle
import sys

import numpy as np

import push_panel as p

W, ROOT, FILE = p.W, p.ROOT, p.W / 'two-goal-panel.pkl'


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
    s = Snapshot(C / 'sft')
    recordings = s.view.report['recordings']
    weights = ROOT / 'outputs/night-1/weights-1500-mean'
    config, norm = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization']
    rig, rows = wrist_rig(), []
    for name, own in sorted(found['pairs'].items())[:count]:
        for state, key in zip(('short', 'done'), own[0]):
            folder, f = C / 'trajectories' / recordings[s.segments[s.data[key][2]][0]['recording_id']]['trajectory'], int(key.rsplit(':', 1)[1])
            t = trajectory_data.load_trajectory(folder)
            target, limits, ticks = t.command['target_index'], np.asarray(t.joint_limits), np.asarray(t.observation_ticks)
            bodies, links, joints, applied = (np.asarray(t[n]) for n in ('body_poses_xyz_wxyz', 'arm_poses_xyz_wxyz', 'joint_positions_rad', 'applied_joint_targets_rad'))
            links = links.reshape(len(bodies), -1, 7)
            told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], joints)
            belief = believe(Belief(float(limits[JAW, 0]), Errors()), bodies[:f + 1, target], links[:f + 1, rig['link']], rig, joints[:f + 1, JAW], told[:f + 1, JAW])
            sample = World(folder, config, norm, {'samples': 256}, Errors()).look(f, 0, joints[f - 3:f + 1], told[f - 3:f + 1], links[:f + 1], bodies[:f + 1], belief, name)
            rows.append(dict(id=name, state=state, sample=sample, limits=limits, piece=bodies[f, target, :3], now=float(np.linalg.norm(p.hand(joints[f]) - bodies[f, target, :3]))))
    off = [float(np.abs(np.asarray(a['sample'][k], float) - np.asarray(b['sample'][k], float)).max()) for a, b in zip(rows[::2], rows[1::2]) for k in ('history_state', 'history_action')]
    FILE.write_bytes(pickle.dumps(rows))
    p.say('TWO GOAL PANEL READY', len(rows) // 2, 'states of', found['set'], '| arm and orders differ at most', max(off))


def score(decide, statistics):
    from so101.trajectory_data import decode_actions, decode_joints

    rows, moves = pickle.loads(FILE.read_bytes()), []
    for low in range(0, len(rows), 16):
        some, both = rows[low:low + 16], []
        for d in range(2):  # The same noise for both goals.
            chunks = decide([dict(r['sample']) for r in some], [int(hashlib.sha256(f"{r['id']}/{d}".encode()).hexdigest()[:7], 16) for r in some])[0]
            both.append([np.linalg.norm(p.hand(decode_joints(decode_actions(np.asarray(c, np.float32), (np.asarray(r['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32), statistics), r['limits'])[-1]) - r['piece']) - r['now'] for r, c in zip(some, chunks)])
        moves += list(zip(*both))
    moves = np.array(moves)
    back = {s: round(float((moves[[r['state'] == s for r in rows]] < -p.MOVED).mean()), 3) for s in ('short', 'done')}
    return dict(taught_short_comes_back=back['short'], taught_done_comes_back=back['done'], gap=round(back['short'] - back['done'], 3), of=len(rows) // 2)


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare(int(sys.argv[2]) if len(sys.argv) > 2 else 45)
    else:
        import torch
        import pair_panel
        from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
        from so101.rollout_policy import BatchPolicy

        for word in sys.argv[1:]:
            name, weights = word.split('=')
            loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
            loaded[0].float().eval()
            with torch.no_grad():
                decide = BatchPolicy(loaded, sizes=(16,)).decide
                other = pair_panel.score(decide, loaded[2])  # One load for both tests.
                p.say(name, json.dumps(dict(score(decide, loaded[2]), pairs_of_two_moments={k: other[k] for k in ('gap_own_goal', 'gap_same_picture')})))
            del loaded
            torch.mps.empty_cache()
