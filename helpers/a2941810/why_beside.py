"""WHY DO PLANNED CLOSINGS LIE BESIDE (262ce8a1, Jan 1 16:25Z)? The states of learn_check.py, the model's four plans against the planner's own plan, both read from orders.
  plan error      split along the line of sight camera -> planner's closing point, and across it (sideways in the picture, up-down in the picture)
  answer error    the model's own answer where the piece is at row 1: depth (along) and direction (across), with its plan as actions, against the label of the lesson
  follows         across states, how much of the answer's error is found again in the plan's error (slope, correlation), along and across apart
  counterfactual  plans whose answer is right within 5 mm along / 3 mm across: how far off are they still?
FIXED BEFORE MEASURING (never-drawn states, 15 mm or more to go): "sees it wrong" if correlation >= .5 and states with a right answer have at most half the median plan error; "does not use what it sees" if right-answer states still have over three quarters of it; else between.
usage: why_beside.py ask WEIGHTS | show WEIGHTS ..."""
import json
from pathlib import Path
import pickle
import sys

import numpy as np

import byheart as b
import learn_check as L

W = Path(__file__).parent


def ask(weights):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.control_model.seen_command import camera_frame
    from so101.control_model.seen_scene import wrist_rig
    from so101.rollout_policy import NEEDED, BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints, load_trajectory
    from wrist_side import beside, pose
    torch.mps.set_per_process_memory_fraction(5e9 / torch.mps.recommended_max_memory())
    rows, loaded, rig, out = list(L.states()), load_entity_checkpoint(b.ROOT / 'outputs' / weights, 'mps'), wrist_rig(), []
    loaded[0].float().eval()
    s, policy, model, config = loaded[2], BatchPolicy(loaded, sizes=(4,)), loaded[0].model, loaded[0].config
    shape = config.chunk_size, config.max_action_dim
    for low in range(0, len(rows), 4):
        own, made = rows[low:low + 4], []
        with torch.no_grad():
            seen = policy.observation([{k: r['sample'][k] for k in NEEDED if k in r['sample']} for r in own])
            for k in range(4):
                noise = torch.randn((1, *shape), generator=torch.Generator().manual_seed(k)).expand(len(own), *shape).to('mps')
                a, box, depth, _ = model.sample_actions_entity(*seen, noise=noise)
                made.append((a[..., :6].float().cpu().numpy(), box[:, 0, :, :3].float().cpu().numpy(), depth[:, 0].float().exp().cpu().numpy()))
        for i, r in enumerate(own):
            folder = next(x for x in (b.P / 'loop/answered/trajectories' / r['name'], b.P / 'work/sight-sets/EVALUATION-ONLY-distance-sets/trajectories' / r['name']) if (x / 'trajectory.json').exists())
            links = np.asarray(load_trajectory(folder)['arm_poses_xyz_wxyz'][r['frame']], float).reshape(-1, 7)
            origin, axes = camera_frame(links[rig['link']], rig)
            sample, first = r['sample'], list(r['sample']['roles']).index('object')
            h = (np.asarray(sample['history_action'])[-1] * np.asarray(s['action_std']) + np.asarray(s['action_mean'])).astype(np.float32)
            plans = []
            for a, box, depth in made:
                plan = decode_joints(decode_actions(a[i], h, s), r['limits'])
                k = int(b.closes(plan))
                plans.append(dict(closes=k, off=(1e3 * axes.T @ (np.asarray(b.p.hand(plan[min(k, 49)]), float) - r['hand'])).tolist(), turn=float(beside(pose(plan[min(k, 49)]), r['pose'])), ray=box[i, first].tolist(), depth=1e3 * float(depth[i, first])))
            future = np.asarray(sample['future_box'])[0, first]
            out.append(dict(name=r['name'], set=r['set'], group=r['group'], row=r['row'], way=1e3 * float(np.linalg.norm(r['hand'] - r['now'])), sight=(1e3 * axes.T @ (r['hand'] - origin)).tolist(),
                            true_ray=future[:3].tolist(), true_depth=1e3 * float(np.asarray(sample['future_depth_m'])[0, first]), plans=plans))
    (W / f"why-beside-{weights.replace('/', '-')}.json").write_text(json.dumps(out))
    print('ASKED', len(out))


def split(r, p):
    """Plan error and answer error of one plan, mm: along the line of sight, across sideways, across up-down. Positive along: too far."""
    sight = np.asarray(r['sight']) / np.linalg.norm(r['sight'])
    side = np.cross([0., 1., 0.], sight)
    side /= np.linalg.norm(side)
    down = np.cross(sight, side)
    off = np.asarray(p['off'])
    place = lambda ray, depth: np.asarray(ray) / max(ray[2], .2) * depth
    wrong = place(p['ray'], p['depth']) - place(r['true_ray'], r['true_depth'])
    return [off @ v for v in (sight, side, down)], [wrong @ v for v in (sight, side, down)]


def show(*names):
    rng = np.random.default_rng(0)
    for name in names:
        rows = [r for r in json.loads((W / f"why-beside-{name.replace('/', '-')}.json").read_text()) if r['row'] < 48 and r['true_depth'] > 0]
        print('==', name)
        for g in ('untaught', 'taught'):
            for low, high in ((0, 15), (15, 30), (30, 120), (15, 120)):
                own = [r for r in rows if r['group'] == g and low <= r['way'] < high]
                pairs = [[split(r, p) for p in r['plans'] if p['closes'] < 50] for r in own]
                keep = [i for i, x in enumerate(pairs) if x]
                plan, answer = (np.array([np.mean([x[j] for x in pairs[i]], 0) for i in keep]) for j in (0, 1))
                spread = np.median([np.std([x[0] for x in pairs[i]], 0) for i in keep], 0)
                sets = np.array([own[i]['set'] for i in keep])
                each = [np.flatnonzero(sets == x) for x in sorted(set(sets))]
                line = f'{g} {low}-{high} mm, {len(keep)}: plan off along {np.median(plan[:, 0]):+.1f} (abs {np.median(abs(plan[:, 0])):.1f}), sideways abs {np.median(abs(plan[:, 1])):.1f}, up-down {np.median(plan[:, 2]):+.1f} (abs {np.median(abs(plan[:, 2])):.1f}) | four plans spread {spread.round(1).tolist()} | answer off along {np.median(answer[:, 0]):+.1f} (abs {np.median(abs(answer[:, 0])):.1f}), sideways abs {np.median(abs(answer[:, 1])):.1f}, up-down abs {np.median(abs(answer[:, 2])):.1f}'
                if (low, high) == (15, 120):
                    size, seen = np.linalg.norm(plan, axis=1), (abs(answer[:, 0]) <= 5) & (np.hypot(answer[:, 1], answer[:, 2]) <= 3)
                    for k, title in enumerate(('along', 'sideways', 'up-down')):
                        x, y = answer[:, k], plan[:, k]
                        c = [np.corrcoef(x[j], y[j])[0, 1] for j in (np.concatenate([each[i] for i in rng.integers(len(each), size=len(each))]) for _ in range(1000))]
                        line += f'\n      {title}: plan error per mm of answer error {np.polyfit(x, y, 1)[0]:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.2f} (95% {np.percentile(c, 2.5):.2f} to {np.percentile(c, 97.5):.2f})'
                    line += f'\n      whole plan error, median: all {np.median(size):.1f} mm | answer right ({seen.sum()} states) {np.median(size[seen]):.1f} | answer wrong ({(~seen).sum()}) {np.median(size[~seen]):.1f}'
                    share = (plan ** 2).sum(0) / (plan ** 2).sum()
                    line += f'\n      share of the squared error: along {share[0]:.0%}, sideways {share[1]:.0%}, up-down {share[2]:.0%}'
                print('  ', line)


if __name__ == '__main__':
    dict(ask=ask, show=show)[sys.argv[1]](*sys.argv[2:])
