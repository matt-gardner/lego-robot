"""Installed 0.4 static-source regression; never migrates an older snapshot."""
import argparse
import json
from pathlib import Path

import numpy as np
from legophys import World, __version__
from legophys.mjcf_scene import load
from check_api import state
from diagnose_contacts import investigate


def check(folder, episode_id, output):
    assert __version__ == '0.4.0'
    result = investigate(folder, episode_id, output, audit_fresh_step=True)
    first = result['fresh_native_first_step']
    target = first['cached_static_target']
    assert len(target) == 1 and abs(target[0][2] + 4.107582e-6) < 1e-10, target
    assert first['peak_solve_depth_m'] < 3e-5, first
    before, after = np.array(first['before_pose']), np.array(first['after_pose'])
    translation = np.linalg.norm(after[:3]-before[:3])
    chord = min(np.linalg.norm(after[3:]-before[3:]), np.linalg.norm(after[3:]+before[3:]))
    angle = 4*np.arcsin(min(chord/2, 1))
    assert translation < 1e-6 and angle < 1e-4, (translation, angle)
    assert (0, 1, 'f64-static-face-clipping') in first['solver_methods']
    episode = json.loads((folder/'episodes'/episode_id/'episode.json').read_text())
    captured = json.loads((folder/f'overlap-investigation-{episode_id[:8]}.json').read_text())['state']
    q = captured['joint_positions_rad'] + sum(captured['body_poses_xyz_wxyz'], [])
    world, _, _, _ = load(Path(episode['scene']['xml_path']), Path(episode['scene']['assets'][0]['path']).parent, q)
    world.step(1)
    snapshot = world.save()
    assert snapshot.startswith(b'LEGOPHYS\x00\x04')
    original_state = state(world)
    original_methods = world.solver_contact_methods()
    for old in (b'LEGOPHYS\x00\x02', b'LEGOPHYS\x00\x03'):
        try:
            world.reset(old + snapshot[10:])
        except ValueError:
            pass
        else:
            raise AssertionError('older version snapshot accepted')
        assert state(world) == original_state and world.save() == snapshot
        assert world.solver_contact_methods() == original_methods
    clone = World.restore(snapshot)
    assert clone.solver_contact_methods() == original_methods
    for ticks in (1, 4, 10):
        assert world.step(ticks) == clone.step(ticks)
        assert state(world) == state(clone)
        assert world.solver_contact_methods() == clone.solver_contact_methods()
    print(json.dumps(dict(test='0.4 cold-source and same-build warm continuation',
                          target_depth_m=-target[0][2], whole_scene_first_peak_m=first['peak_solve_depth_m'],
                          first_origin_change_m=float(translation), first_angle_change_rad=float(angle),
                          continuation_ticks=15, incompatible_02_03_reset_fail_atomic=True,
                          scope='one stored 40-piece pose reconstruction, not old snapshot migration or rollout requalification')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('episode_id')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    check(args.folder, args.episode_id, args.output)
