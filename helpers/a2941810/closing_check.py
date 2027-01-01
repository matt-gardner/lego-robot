"""Does the model still decide to close when the hand is there? Asked on stored inputs, nothing is played. 21f1f7ff's definition: the first decision at which the hand is within 15 mm beside and 15 mm above the
nearest grasp; the plan (50 rows, 1.67 s) closes if a jaw order lies below -0.1 rad. The inputs are what the winner saw there, with the same noise.
usage: closing_check.py play|setup NAME=WEIGHTS-BELOW-OUTPUTS ...      play: the winner's own attempts on TRAINING piles, may steer training; setup: its 106 validation attempts, only to check this script (85 of 106)
Prints per model the closing share, each plan's roll 1.67 s ahead against the winner's, and the change against the winner on the same states with a range over piles. The last line is JSON."""
import json
import os
from pathlib import Path
import sys

W, ROOT, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np
import torch

from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
from so101.control_model.simulation_dataset import TASK_PROMPTS
from so101.rollout_policy import BatchPolicy
from so101.trajectory_data import decode_actions, decode_joints, encode_joints, load_trajectory

BELOW, SIZE, RIGHT = -.1, 16, 15.
KEYS = 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask'
mode, results = sys.argv[1], P / 'results/r1-compare'
if mode == 'setup':
    table, hands = {W / 'validation/clean-exact': json.loads((results / 'first-approach.json').read_text())['clean-exact']}, ['hands-all.json']
else:
    table = {P / 'other-commands' / name / 'attempts': own for name, own in json.loads((results / 'first-approach-play.json').read_text()).items()}
    hands = sorted(path.name for path in results.glob('hands-play-*.json'))
turned = {row['attempt']: (row.get('nearest') or {}).get('turn') for name in hands for row in json.loads((results / name).read_text())}  # How far the hand is turned from the nearest grasp there. Only up to RIGHT degrees is closing the right answer.
if mode == 'setup':  # There the attempts were looked at beyond the first approach, so the turn stands at the listed decision.
    turned = {row['attempt']: row['plans'][number]['hand']['turn'] for row in json.loads((results / 'hands-all.json').read_text()) for number in [next(iter(table.values())).get(row['attempt'])] if number is not None}
near = results / 'near-right-play.json'
if mode == 'play' and near.exists():  # Every decision before the first closing with the hand near and turned right, several of one attempt.
    table, turned = {P / 'other-commands' / name / 'attempts': own for name, own in json.loads(near.read_text()).items()}, None
states = []
for folder, own in table.items():
    rows = {row['attempt']: row for row in map(json.loads, (folder / 'attempts.jsonl').read_text().splitlines())}
    for attempt, number in ((attempt, n) for attempt, some in own.items() for n in (some if isinstance(some, list) else [some])):
        if number is None or rows[attempt]['command'] != 'grasp':
            continue
        with np.load(folder / 'decisions' / f'{attempt}.npz') as z:
            sample = {key: z[key][number] for key in KEYS}
            count = len(sample['entity_box'])
            sample.update(actions=np.zeros((50, 6), np.float32), entity_depth_m=np.zeros(count, np.float32), entity_depth_valid=np.zeros(count, bool), entity_camera_position=np.zeros((count, 3), np.float32),
                          task=TASK_PROMPTS['grasp'], roles=[str(role) for role in z['roles'][number]])
            states.append(dict(run=folder.parent.name, decision=int(number), pile=rows[attempt]['pile'], attempt=attempt, sample=sample, seed=int(z['seed'][number]), applied=z['applied_before_rad'][number], plan=z['plan_rad'][number], trajectory=rows[attempt]['trajectory']))
limits = {name: load_trajectory(ROOT / 'data/trajectories' / name).joint_limits if (ROOT / 'data/trajectories' / name).exists() else None for name in {s['trajectory'] for s in states}}
common = next(value for value in limits.values() if value is not None)
stored = np.array([(s['plan'][:, 5] < BELOW).any() for s in states])
print(f'{len(states)} first approaches on {len({s["pile"] for s in states})} piles; closing in the plans as played {stored.sum()} = {100 * stored.mean():.0f}%', flush=True)
found, dumped = {'as played': (stored, np.array([np.degrees(s['plan'][-1, 4] - s['applied'][4]) for s in states]))}, {}
for label, weights in (word.split('=') for word in sys.argv[2:]):
    loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
    loaded[0].float().eval()
    policy, plans = BatchPolicy(loaded, sizes=(SIZE,)), []
    for i in range(0, len(states), SIZE):
        some = states[i:i + SIZE]
        chunks, _ = policy.decide([s['sample'] for s in some], [s['seed'] for s in some])
        for s, chunk in zip(some, chunks, strict=True):
            bounds = limits[s['trajectory']]
            bounds = common if bounds is None else bounds
            plans.append(decode_joints(decode_actions(chunk, encode_joints(s['applied'], bounds).astype(np.float32), loaded[2]), bounds))
    plans = np.array(plans)
    closes, turn = (plans[:, :, 5] < BELOW).any(1), np.degrees(plans[:, -1, 4] - np.array([s['applied'][4] for s in states]))
    off = np.degrees(np.abs(plans - np.array([s['plan'] for s in states]))[:, :, :5])
    found[label], dumped[label] = (closes, turn), plans
    print(f'{label:12} closes in {closes.sum()} of {len(states)} = {100 * closes.mean():.0f}% | plans against those as played: {np.median(off):.2f} deg in the middle, {np.percentile(off, 95):.1f} at the 95th', flush=True)
    del loaded, policy
    torch.mps.empty_cache()
if os.environ.get('DUMP'):  # Every plan in radians, 50 x 6, for whoever wants to look at single states.
    np.savez_compressed(os.environ['DUMP'], run=[s['run'] for s in states], attempt=[s['attempt'] for s in states], decision=[s['decision'] for s in states], applied=[s['applied'] for s in states], **{'plan ' + label: plans for label, plans in dumped.items()})
base = 'winner' if 'winner' in found else 'as played'
turns = np.zeros(len(states)) if turned is None else np.array([np.nan if turned.get(s['attempt']) is None else abs(turned[s['attempt']]) for s in states])
every, rng, out = np.array([s['pile'] for s in states]), np.random.default_rng(0), {}
for part, keep in (('hand turned right', turns <= RIGHT), ('hand turned wrong', turns > RIGHT)):
    if not keep.any():
        continue
    piles, names = every[keep], sorted(set(every[keep]))
    print(f'{part} (up to {RIGHT:.0f} degrees: closing is right; above: it is not) | {keep.sum()} states on {len(names)} piles')
    out[part] = {}
    for label, (closes, turn) in found.items():
        change = [closes[keep][piles == name].astype(float) - found[base][0][keep][piles == name] for name in names]
        picks = rng.integers(len(names), size=(4000, len(names)))
        total, size = np.array([c.sum() for c in change]), np.array([len(c) for c in change])
        spread = 100 * total[picks].sum(1) / size[picks].sum(1)
        own = out[part][label] = dict(states=int(keep.sum()), closes=int(closes[keep].sum()), share=round(100 * float(closes[keep].mean()), 1), change=round(100 * float(total.sum() / size.sum()), 1), range=[round(float(np.percentile(spread, q)), 1) for q in (2.5, 97.5)],
                                      roll_ahead_abs=round(float(np.abs(turn[keep]).mean()), 1), roll_off_winner=round(float(np.sqrt(np.mean((turn[keep] - found[base][1][keep]) ** 2))), 1))
        print(f"  {label:12} {own['closes']} = {own['share']}% | against {base} {own['change']:+} points {own['range']} | planned roll 1.67 s ahead {own['roll_ahead_abs']} deg on average (median {np.median(np.abs(turn[keep])):.1f}, upper quarter from {np.percentile(np.abs(turn[keep]), 75):.1f}, over 10 deg {(np.abs(turn[keep]) > 10).sum()}), {own['roll_off_winner']} off the winner's (rms)")
print(json.dumps(out))
