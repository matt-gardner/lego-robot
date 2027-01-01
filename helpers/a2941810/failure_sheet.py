"""Ten random failures of the standard test as pictures: for each play up to six moments, the wrist picture (told piece outlined) and beside it the table from above and from the side around the hand. At least five places.
usage: failure_sheet.py FOLDER OUT.png [COUNT=10] [SEED=1]   needs standard-FOLDER.json (standard_result.py)"""
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

os.environ.setdefault('OPEN_TABLE_PLAY', '1')
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']


def main(folder, out, count=10, seed=1):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from push_panel import hand
    from so101.arm_planner import surface_points
    from so101.control_model.modeling_entity_smolvla import EntityModelConfig
    from so101.control_model.seen_command import JAW, Belief, Errors
    from so101.control_model.seen_scene import believe, wrist_rig
    from so101.rollout_policy import World
    from so101.trajectory_data import load_trajectory
    from scipy.spatial.transform import Rotation

    W, P, ROOT = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(os.environ['LEGO_ROOT'])
    rows = {r['attempt']: r for r in map(json.loads, open(P / folder / 'attempts/attempts.jsonl'))}
    failed = [r for r in json.loads((W / f'standard-{folder}.json').read_text()) if not r['success'] and not r['own_order']]
    draw = random.Random(int(seed))
    places, grasps = ([r for r in failed if r['command'] == c] for c in ('place', 'grasp'))
    many = int(count)
    chosen = draw.sample(places, min(len(places), (many + 1) // 2 + 1)) + draw.sample(grasps, min(len(grasps), many - (many + 1) // 2 - 1))
    weights = ROOT / 'outputs/night-3/weights-3280-mean'
    config, norm, rig = EntityModelConfig(**json.loads((weights / 'entity_config.json').read_text())), json.loads((weights / 'metadata.json').read_text())['normalization'], wrist_rig()
    figure, axes = plt.subplots(2 * len(chosen), 6, figsize=(24, 7.4 * len(chosen)), squeeze=False)
    for line, s in enumerate(chosen):
        r = rows[s['attempt']]
        folder_ = P / 'rl-starts-1/data/trajectories' / r['trajectory']
        t = load_trajectory(folder_)
        m, d = (np.load(P / folder / 'attempts' / k / f"{r['attempt']}.npz") for k in ('motion', 'decisions'))
        time, q, b, links = np.asarray(m['time_s'], float), np.asarray(m['joint_positions_rad'], float), np.asarray(m['body_poses_xyz_wxyz'], float), np.asarray(m['arm_poses_xyz_wxyz'], float)
        first, own, limits = int(np.searchsorted(time, float(d['time_s'][0]) - 1e-6)), r['target'], np.asarray(t.joint_limits)
        clouds = [surface_points(raw, .003) for raw in t.pile.part_bytes]
        begin = time[first]
        shuts = [int(np.searchsorted(time, begin + x['at'])) for x in s['shuts']]
        frames = [first] + [min(f + 20, len(q) - 1) for f in shuts[:3]]
        if s['first_hold_s'] is not None:
            frames.append(int(np.searchsorted(time, begin + s['first_hold_s'] + .3)))
        more = np.linspace(first, len(q) - 1, 7).astype(int)[1:-1].tolist()
        while len(set(frames)) < 5 and more:
            frames.append(more.pop(len(more) // 2))
        frames = sorted(set(min(f, len(q) - 1) for f in frames))[:5] + [len(q) - 1]
        world = World(folder_, config, norm, {'samples': 128}, Errors())
        applied = np.asarray(m['applied_joint_targets_rad'], float)
        ticks = np.minimum(np.round(time / .002).astype(int), len(applied))
        told = np.where((ticks > 0)[:, None], applied[np.maximum(ticks, 1) - 1], q)
        for column in range(6):
            top, low = axes[2 * line][column], axes[2 * line + 1][column]
            top.axis('off')
            if column >= len(frames):
                low.axis('off')
                continue
            f = max(frames[column], 3)
            belief = believe(Belief(float(limits[JAW, 0]), Errors()), b[:f + 1, own], links[:f + 1, rig['link']], rig, q[:f + 1, JAW], told[:f + 1, JAW])
            sample = world.look(f, 0, q[f - 3:f + 1], told[f - 3:f + 1], links[:f + 1], b[:f + 1], belief, 'sheet')
            picture = np.asarray(sample['images']).reshape(3, 240, 320).transpose(1, 2, 0)
            picture = picture if picture.dtype == np.uint8 else (picture * 255).astype(np.uint8)
            scene = world.provider.scene
            mask = scene.renderer.visible(b[[f]], links[[f]], own)[0][0][0]
            top.imshow(picture)
            if mask.any():
                top.contour(mask, [.5], colors='red', linewidths=1.5)
            text = f"{time[f] - begin:.1f} s"
            top.set_title((f"{line + 1}. {r['start']} {r['command']} piece {own} of {r['pieces']}: {s['step']}\n" if column == 0 else '') + text, fontsize=11, loc='left')
            h = hand(q[f])
            for i, cloud in enumerate(clouds):
                if np.linalg.norm(b[f, i, :2] - h[:2]) > .13:
                    continue
                x = Rotation.from_quat(np.roll(b[f, i, 3:], -1)).apply(cloud) + b[f, i, :3]
                low.plot(1e3 * (x[:, 0] - h[0]), 1e3 * (x[:, 1] - h[1]), '.', ms=1.6 if i != own else 3, color='red' if i == own else plt.cm.tab20(i % 20), alpha=1. if i == own else .35, zorder=3 if i == own else 1)
            low.plot(0, 0, 'k+', ms=16, mew=2, zorder=5)
            if r.get('goal'):
                low.plot(1e3 * (r['goal'][0] - h[0]), 1e3 * (r['goal'][1] - h[1]), 'g*', ms=16, zorder=5)
            low.set_xlim(-90, 90), low.set_ylim(-70, 70), low.set_aspect('equal')
            low.set_title(f"{1e3 * (h[2] - b[f, own, 2]):.0f} mm above the middle, {1e3 * np.linalg.norm(h[:2] - b[f, own, :2]):.0f} beside, jaws {np.degrees(q[f, 5]):.0f} deg", fontsize=10)
        print(line + 1, r['start'], r['command'], r['trajectory'].split('/')[0], 'piece', own, '|', s['step'], '| empty closings', s['shuts'], '| first hold', s['first_hold_s'], '| end', s['end_s'], {k: s[k] for k in ('away_end_mm', 'away_least_mm', 'at_goal_not_opened_s', 'wrong_carried_s', 'most_moved_mm') if k in s}, flush=True)
    figure.tight_layout()
    figure.savefig(out, dpi=55)
    print(out)


if __name__ == '__main__':
    main(*sys.argv[1:])
