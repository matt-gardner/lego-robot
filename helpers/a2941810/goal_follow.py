"""Does the planned way follow the goal? Same picture, same state, same noise; only the told goal is moved by 5, 10, 20, 30 mm in four directions. States: the piece in hand, from a set of saved places (evaluation piles; a probe, nothing is trained or chosen by it).
usage: goal_follow.py SET OUT.json NAME=WEIGHTS-BELOW-OUTPUTS ... [--check]      --check: builds the inputs and compares them with those the player saved, without a model or GPU. ~2 min of GPU per model.
Follows: the planned hand's shift along the goal's, as a share of it: 1 = goes along fully, 0 = not at all."""
from collections import defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

W, ROOT = Path(__file__).parent, Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
import torch
from torch.utils.data import default_collate

from so101.control_model import seen_command as s
from so101.control_model.seen_scene import wrist_rig
from so101.off_path import robot_of
from so101.trajectory_data import decode_actions, decode_joints, load_trajectory

rig, name, rng = wrist_rig(), sys.argv[1], np.random.default_rng(0)
AHEAD, DRAWS, FAR = (15, 30, 50), 2, (5, 10, 20, 30)
MOVES = [(0., 0.)] + [(d * x, d * y) for d in FAR for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1))]
F, TEST = W / 'validation' / name, Path(os.environ['LEGO_PLANNER']) / 'other-commands/EVALUATION-ONLY-test-29-piles'
why = {f['start']: f for f in json.loads((W / f'where-place-{name}.json').read_text())}
template = pickle.loads((W / 'panels-seen/steady.pkl').read_bytes()).samples[0]
states, off = [], []
for r in map(json.loads, open(F / 'attempts.jsonl')):
    if r['command'] != 'place' or why[r['start']]['why'].startswith('grasp'):
        continue
    d, m, t = np.load(F / 'decisions' / f"{r['attempt']}.npz"), np.load(F / 'motion' / f"{r['attempt']}.npz"), load_trajectory(TEST / 'data/trajectories' / r['trajectory'])
    links, body, goal = m['arm_poses_xyz_wxyz'][:, rig['link']], m['body_poses_xyz_wxyz'][:, r['target'], :3], np.array([*r['goal'], -.003])
    fit = defaultdict(list)
    for k, second in enumerate(d['time_s']):
        i = int(abs(m['time_s'] - second).argmin())
        mm = np.linalg.norm(body[i, :2] - goal[:2]) * 1e3
        if (body[i, 2] - body[0, 2]) * 1e3 >= 5 and np.linalg.norm(s.between_jaws(links[i], rig) - body[i]) <= .06 and mm < 100:
            fit['under 30 mm' if mm < 30 else '30-100 mm'].append((k, i, mm))
    for band, some in fit.items():
        for k, i, mm in [some[j] for j in rng.permutation(len(some))[:3]]:
            roles = [str(x) for x in d['roles'][k]]
            at, (origin, axes) = roles.index('destination'), s.camera_frame(links[i], rig)
            told = []
            for x, y in MOVES:
                outline = (s.spot_points(goal + [x / 1e3, y / 1e3, 0], s.SPOT['place']) - origin) @ axes
                told.append(s.numbers(outline[0], s.box_of_spot(outline)))
            off.append(np.abs(np.array(told[0]) - d['entity_box'][k][at]).max())
            sample = dict(template, images=torch.from_numpy(d['images'][k]), roles=roles, task='place', **{q: torch.from_numpy(np.asarray(d[q][k])) for q in ('history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask')})
            states.append(dict(band=band, mm=mm, sample=sample, at=at, told=told, robot=robot_of(t), limits=t.joint_limits, goal=goal[:2] * 1e3, body=body[i, :2] * 1e3, pile=r['trajectory'].split('/')[0], start=r['start']))
print(len(states), 'states of', len({x['start'] for x in states}), 'attempts;', {b: sum(x['band'] == b for x in states) for b in ('under 30 mm', '30-100 mm')}, '| told numbers rebuilt against the saved ones: differ by at most', f'{max(off):.5f}')
moved = [np.abs(np.array(x['told'][5]) - x['told'][0])[:5].max() for x in states if x['band'] == 'under 30 mm']
print('10 mm of goal change the largest told number by, median', round(float(np.median(moved)), 3))
assert np.percentile(off, 90) < .02, 'the inputs do not fit'
if '--check' in sys.argv:
    raise SystemExit

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.train_entity_sim import isolated_evaluation, supervised_batch_losses

found = {}
for label, weights in (a.split('=') for a in sys.argv[3:]):
    policy, config, statistics = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    policy.eval()
    jobs = [(i, j, draw) for i in range(len(states)) for j in range(len(MOVES)) for draw in range(DRAWS)]
    hands = np.zeros((len(states), len(MOVES), DRAWS, len(AHEAD), 2))
    with torch.no_grad(), isolated_evaluation(policy, 'mps'):
        for low in range(0, len(jobs), 32):
            some, samples = jobs[low:low + 32], []
            for i, j, _ in some:
                box = states[i]['sample']['entity_box'].clone()
                box[states[i]['at']] = torch.tensor(states[i]['told'][j], dtype=box.dtype)
                samples.append(dict(states[i]['sample'], entity_box=box))
            part = default_collate(samples)
            part['images'] = part['images'].float().div_(255)
            chunks = supervised_batch_losses(policy, part, config, 'mps', 'blind', False, 1., 1., 1., .1, micro_batch_size=32, window_seeds=[9000 + 100 * i + 1000003 * draw for i, _, draw in some], sample_actions=True).float().cpu().numpy()
            for (i, j, draw), chunk in zip(some, chunks, strict=True):
                x = states[i]
                last = np.asarray(x['sample']['history_action'])[-1] * np.asarray(statistics['action_std']) + np.asarray(statistics['action_mean'])
                rows = decode_joints(decode_actions(chunk, last.astype(np.float32), statistics), x['limits'])
                hands[i, j, draw] = [x['robot'].hand(np.clip(rows[a - 1], x['limits'][:, 0], x['limits'][:, 1]))[:2] * 1e3 for a in AHEAD]
    shift = hands[:, 1:] - hands[:, :1]
    move = np.array(MOVES[1:])
    share = (shift * move[None, :, None, None]).sum(-1) / (move ** 2).sum(-1)[None, :, None, None]
    print('==', label)
    for band in ('under 30 mm', '30-100 mm'):
        mine = np.array([x['band'] == band for x in states])
        piles = np.array([x['pile'] for x in states])[mine]
        for d in FAR:
            own = share[mine][:, np.hypot(*move.T).round() == d].mean((1, 2))
            again = [np.mean(np.concatenate([own[piles == p] for p in rng.choice(np.unique(piles), len(np.unique(piles)))]), 0)[2] for _ in range(1000)]
            print(f'   {band:12} goal moved {d:2} mm: follows after 0.5, 1, 1.7 s', own.mean(0).round(2).tolist(), f'| 1.7 s, 95% over {len(np.unique(piles))} piles {np.percentile(again, 2.5):.2f} to {np.percentile(again, 97.5):.2f} | median {np.median(own[:, 2]):.2f}')
    found[label] = dict(share=share.round(3).tolist(), bands=[x['band'] for x in states], starts=[x['start'] for x in states], mm=[float(x['mm']) for x in states])
    del policy
    torch.mps.empty_cache()
Path(sys.argv[2]).write_text(json.dumps(found))
