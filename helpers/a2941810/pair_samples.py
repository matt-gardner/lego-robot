"""What the training is given for the two recordings of a two-goal state: told directions, the answers, and everything else that differs. usage: pair_samples.py [COUNT]"""
import json
import sys

import numpy as np


def main(count):
    import push_panel as p
    from so101.control_model.dense_wrist_provider import DenseProvider
    from so101.control_model.seen_command import Errors
    from so101.control_model.simulation_dataset import EntityTrajectoryDataset
    from so101.corrections import CorrectionBatches
    from so101.trajectory_data import decode_actions, decode_joints

    statistics = json.loads((p.ROOT / 'outputs/night-2/weights-900/metadata.json').read_text())['normalization']
    found = json.loads((p.W / 'pairs.json').read_text())
    provider = DenseProvider(graph_reuse=True, simulated_command=True, partial_future_geometry=True, signed_geometry=True, renderer={'samples': 256})
    provider.seen = Errors()
    make = lambda root: EntityTrajectoryDataset(root, 50, 4, 4, normalization=statistics, wrist_rgb_provider=provider, current_rgb_only=True, seen_command=Errors())
    live = CorrectionBatches(p.ROOT / 'data/corrections' / found['set'] / 'sft', make, seed=0, workers=1, renderer={'samples': 256})
    try:
        s = live.snapshot
        for n, name in enumerate(sorted(found['pairs'])[:count]):
            own = found['pairs'][name][0][:2]
            samples = [x['sample'] for x in live.packets(own)]
            if n == 0:
                print('sample', {k: getattr(np.asarray(v), 'shape', None) for k, v in samples[0].items()})
            print('\n', name, [live.windows.state_of.get(k) is not None for k in own], 'weights/where', [live.windows.where[k] for k in own])
            for k in samples[0]:
                v = [np.asarray(x[k]) for x in samples]
                if v[0].dtype.kind in 'fiub' and v[0].shape == v[1].shape and np.abs(v[0].astype(float) - v[1].astype(float)).max() > 0:
                    print(f'   differs: {k:28} at most {np.abs(v[0].astype(float) - v[1].astype(float)).max():.4f}')
            for key, x in zip(own, samples):
                t = s.view.trajectory(s.view.report['recordings'][s.segments[s.data[key][2]][0]['recording_id']]['trajectory'])
                f, target = int(key.rsplit(':', 1)[1]), t.command['target_index']
                piece = np.asarray(t['body_poses_xyz_wxyz'][f])[target, :3]
                last = (np.asarray(x['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])).astype(np.float32)
                plan = [p.hand(q) for q in decode_joints(decode_actions(np.asarray(x['actions'], np.float32)[..., :6], last, statistics), np.asarray(t.joint_limits))]
                far = [round(100 * float(np.linalg.norm(h - piece)), 1) for h in (p.hand(np.asarray(t['joint_positions_rad'][f])), plan[0], plan[14], plan[29], plan[-1])]
                print('   ', key[-40:], 'frame', f, '| goal', np.round(t.command['goal_xy'], 3).tolist(), '| told', dict(zip([str(q) for q in x['roles'][:2]], np.asarray(x['entity_box'])[:2, :3].round(3).tolist())), '| taught hand from piece, cm: now, row 0, 14, 29, 49', far)
    finally:
        live.close()


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
