"""Do recordings with an open table, a moved base and any start pose pass the build's checks and the renderer? usage: test_elsewhere.py FOLDER/trajectories [COUNT] [OUT.png]"""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ.setdefault('CODE', os.environ['CODES'] + '/code-closing')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main():
    from so101.control_model.live_policy import LivePolicy  # noqa: F401
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.corrections import decision_frame, refusal, windows_of
    from so101.rollout_policy import World
    from so101.sft_view import SftView, current, upcoming_piles
    from so101.trajectory_data import load_trajectory
    from push_panel import hand
    R = Path(os.environ['LEGO_ROOT']); D = R / 'data'; w = R / 'outputs/night-2/weights-1006'
    main_view, waiting = SftView(D / 'sft/revisions' / current(D / 'sft')), upcoming_piles(D / 'sft').values()
    config, norm, rig, pictures = EntityModelConfig(**json.loads((w / 'entity_config.json').read_text())), json.loads((w / 'metadata.json').read_text())['normalization'], wrist_rig(), []
    folders = sorted(p.parent for p in Path(sys.argv[1]).glob('pile_*/traj_*/trajectory.json'))
    for folder in folders[:int(sys.argv[2]) if len(sys.argv) > 2 else 3]:
        t = load_trajectory(folder)
        try:
            why = refusal(t.validate(), main_view, waiting, False)
        except Exception as e:
            why = f'{type(e).__name__}: {e}'
        f, own = decision_frame(t), t.command['target_index']
        b, links, q, applied, ticks, limits = np.asarray(t['body_poses_xyz_wxyz']), np.asarray(t['arm_poses_xyz_wxyz']), np.asarray(t['joint_positions_rad']), np.asarray(t['applied_joint_targets_rad']), np.asarray(t.observation_ticks), np.asarray(t.joint_limits)
        links = links.reshape(len(b), -1, 7); told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], q)
        world = World(folder, config, norm, {'samples': 256}, Errors())
        for at in (f, min(f + 60, len(q) - 1), min(f + 110, len(q) - 1)):
            belief = believe(Belief(float(limits[JAW, 0]), Errors()), b[:at + 1, own], links[:at + 1, rig['link']], rig, q[:at + 1, JAW], told[:at + 1, JAW])
            s = world.look(at, 0, q[at - 3:at + 1], told[at - 3:at + 1], links[:at + 1], b[:at + 1], belief, 'x')
            pictures.append(np.asarray(s['images'])[0].transpose(1, 2, 0))
        print(folder.name[:13], 'refused:', repr(why), '| walls', len(t.static_boxes), '| decision frame', f, '| windows', [(str(x[0])[:30], len(x[-1])) for x in windows_of(t)][:3], '| piece cm', round(100 * float(np.linalg.norm(b[0, own, :2])), 1), 'farthest piece', round(100 * float(np.linalg.norm(b[0, :, :2], axis=1).max())), '| start', np.degrees(q[0]).round(0).tolist(), '| told box finite', bool(np.isfinite(s['entity_box']).all()))
    if len(sys.argv) > 3:
        import cv2
        n = len(pictures) // 3
        cv2.imwrite(sys.argv[3], cv2.cvtColor(np.vstack([np.hstack(pictures[3 * i:3 * i + 3]) for i in range(n)]), cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    main()
