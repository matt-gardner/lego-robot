"""Does the model learn the corrections, and does it carry over (coordinator, Dec 28 03:47Z)? At the start of each correction: the plan of a model against the planner's answer, on the inputs stored when the winner played there.
usage: carry_over.py prepare                          reads corrections and stored inputs -> carry-over.pkl (CPU)
       carry_over.py plans NAME=WEIGHTS-BELOW-OUTPUTS ...   GPU: every plan with FRESH noise, the same for all models (the played noise made the failure, so any other model would seem to move away from it) -> carry-over-NAME.npy
       carry_over.py report NAME ...                  against 'winner' (CPU)
Compared at the row where the planner closes (grasp) or opens (place) if that is within the plan, else after 1.5 s: the hand's position in mm and the jaws' direction in degrees (alike after half a turn).
moved: (model - winner) along (planner - winner), as a share of its length: 0 = as the winner, 1 = the planner's answer. Only where winner and planner are 10 mm (10 degrees) or more apart; median per pile, then over piles; range over piles.
Fixed before any result: trained moved < 30% = trained too weakly; trained >= 50% and unseen < 15% = learnt by heart; unseen >= 30% without better grasps = the corrections answer the wrong moments."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import pickle
import sys

W, ROOT, O = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER']) / 'other-commands'
sys.path[:0] = [os.environ['CODES'] + '/code-seen/src']
import numpy as np

from so101.off_path import robot_of
from so101.trajectory_data import load_trajectory

KEYS = 'images', 'history_state', 'history_action', 'entity_box', 'entity_visibility', 'entity_mask'
SIZE, ROWS, LATE, APART, CLOSED = 16, 50, 45, 10., -.1
TICKS = 1 / 30 / .002  # Of one row.
IN_R2 = 'dagger-1/before-lift', 'dagger-1/places-after-pick', 'dagger-1/before-lift-rest', 'dagger-2/before-lift', 'dagger-2/places-after-pick', 'dagger-2/pushes-views'
file = W / 'carry-over.pkl'


def answer(motion, tick, offset=0):
    """The planner's orders for the 50 rows from ``tick`` on. A plan's row i is the order asked for at tick + i / 30 s (checked on the winner's own plans in the recordings: difference 0)."""
    orders = motion['requested_joint_targets_rad']
    return orders[np.minimum(np.round(tick + (np.arange(ROWS) + offset) * TICKS).astype(int), len(orders) - 1)]


def prepare():
    states, skipped, fit = [], Counter(), defaultdict(list)
    parts = list(zip((W / 'parts3/F').read_text().split(), (W / 'parts3/U').read_text().split('|'), strict=True))
    parts += [('other-commands/' + word, None) for word in os.environ.get('MORE', '').split()]
    for folder, use in parts:
        folder = O / folder.removeprefix('other-commands/')
        name, used = str(folder.relative_to(O)), set() if use is None else {line.split()[0] for line in Path(use).read_text().splitlines() if line.strip()}
        found = set()
        for path in sorted((folder / 'trajectories').glob('*/*/trajectory.json')):
            trajectory = load_trajectory(path.parent)
            doc = trajectory.doc
            made, words = doc['correction'], {doc['recording_id'], doc['trajectory_id'], f"{doc['pile_id']}/{doc['trajectory_id']}", str(path.parent), path.parent.name}
            hit = words & used
            found |= hit
            played, number = O / folder.parent.name / 'attempts', made['policy']['decision']
            decisions = played / 'decisions' / f"{made['policy']['attempt']}.npz"
            if not decisions.exists():
                skipped[name, 'no decisions'] += 1
                continue
            with np.load(decisions) as z:
                if abs(z['time_s'][number] - made['decision_tick'] * .002) > .003:
                    skipped[name, 'another moment'] += 1
                    continue
                sample = {key: z[key][number] for key in KEYS}
                sample['roles'], applied, plan, seed = [str(role) for role in z['roles'][number]], z['applied_before_rad'][number], z['plan_rad'][number], int(z['seed'][number])
                before = z['plan_rad'][number - 1] if number else None
            motion = {key: trajectory[key] for key in ('applied_joint_targets_rad', 'requested_joint_targets_rad')}
            if before is not None:  # Which row of a plan is which tick: the winner's own last plan stands in the recording before the correction.
                rows = 15
                own = before[:rows]
                for offset in (0, 1, 2):
                    fit[offset].append(np.abs(answer(motion, made['decision_tick'] - round(rows * TICKS), offset)[:rows] - own).mean())
            states.append(dict(part=name, used=bool(hit), command=doc['command']['phrase'], pile=doc['pile_id'], attempt=f"{folder.parent.name}/{made['policy']['attempt']}", decision=number, id=doc['recording_id'], made=made.get('made'),
                               sample=sample, seed=seed, applied=applied, played=plan, wanted=answer(motion, made['decision_tick']), jump=float(np.abs(motion['applied_joint_targets_rad'][made['decision_tick'] - 1] - applied).max()),
                               limits=np.asarray(trajectory.joint_limits), robot=str(trajectory._robots / f"robot-{doc['robot_sha256']}.json"), weights=(made.get('weights') or {}).get('sha256', '')[:8]))
        if used - found:
            skipped[name, 'in the list, not found'] += len(used - found)
    file.write_bytes(pickle.dumps(states))
    print(len(states), 'states,', sum(s['used'] for s in states), 'trained |', dict(skipped))
    print('played by', Counter(s['weights'] for s in states), '| own last plan against the recording, mean rad by offset', {k: round(float(np.median(v)), 5) for k, v in fit.items()}, '| orders at the start against the input', round(max(s['jump'] for s in states), 5))
    print(Counter((s['part'], s['command'], s['used']) for s in states))


def plans(pairs):
    import torch
    from so101.control_model.modeling_entity_smolvla import load_entity_checkpoint
    from so101.control_model.simulation_dataset import TASK_PROMPTS
    from so101.rollout_policy import BatchPolicy
    from so101.trajectory_data import decode_actions, decode_joints, encode_joints

    states = pickle.loads(file.read_bytes())
    for s in states:
        count = len(s['sample']['entity_box'])
        s['sample'].update(actions=np.zeros((ROWS, 6), np.float32), entity_depth_m=np.zeros(count, np.float32), entity_depth_valid=np.zeros(count, bool), entity_camera_position=np.zeros((count, 3), np.float32), task=TASK_PROMPTS[s['command']])
    fresh = [int(np.random.SeedSequence([20261228, s['seed'], s['decision']]).generate_state(1)[0]) & 0x7fffffff for s in states]
    for label, weights in (pair.split('=') for pair in pairs):
        loaded = load_entity_checkpoint(ROOT / 'outputs' / weights, 'mps')
        loaded[0].float().eval()
        policy, found = BatchPolicy(loaded, sizes=(SIZE,)), []

        def ask(some, seeds):
            chunks, _ = policy.decide([s['sample'] for s in some], seeds)
            return [decode_joints(decode_actions(chunk, encode_joints(s['applied'], s['limits']).astype(np.float32), loaded[2]), s['limits']) for s, chunk in zip(some, chunks, strict=True)]
        if label == 'winner':  # With the played noise it must give the plans as played.
            off = np.degrees(np.abs(np.array(ask(states[:SIZE], [s['seed'] for s in states[:SIZE]])) - [s['played'] for s in states[:SIZE]]))
            print(f'winner against the plans as played: {np.median(off):.3f} deg in the middle, {off.max():.2f} at most', flush=True)
        for i in range(0, len(states), SIZE):
            found += ask(states[i:i + SIZE], fresh[i:i + SIZE])
        np.save(W / f'carry-over-{label}.npy', np.array(found))
        print(label, len(found), 'plans', flush=True)
        del loaded, policy
        torch.mps.empty_cache()


def between(a, b):
    return (np.asarray(a) - b + 90) % 180 - 90


def report(labels):
    from so101.off_path import robot_geometry

    states, rng, robots = pickle.loads(file.read_bytes()), np.random.default_rng(0), {}
    if 'winner' not in labels:
        labels = ['winner', *labels]

    def hands(rows_of):  # [state, joints] of one row each -> positions in mm, directions in degrees
        where, way = [], []
        for s, q in zip(states, rows_of, strict=True):
            robot = robots.setdefault(s['robot'], None) or robot_geometry(s['robot'])
            robots[s['robot']] = robot
            q = np.clip(q, s['limits'][:, 0], s['limits'][:, 1])
            turn = robot.frames(q)[4][1]
            where.append(1e3 * np.asarray(robot.hand(q)))
            way.append(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))
        return np.array(where), np.array(way)
    moment = []
    for s in states:  # The planner's closing or opening within the plan, else 1.5 s.
        jaw = s['wanted'][:, 5]
        done = np.flatnonzero(jaw < CLOSED) if s['command'] == 'grasp' else np.flatnonzero(jaw > jaw[0] + .2) if s['command'] == 'place' else []
        moment.append(int(done[0]) if len(done) else LATE - 1)
    pick = lambda all_: [rows[k] for rows, k in zip(all_, moment, strict=True)]
    loaded = {label: np.load(W / f'carry-over-{label}.npy') for label in labels}
    hand = {label: hands(pick(some)) for label, some in loaded.items()}
    goal = hands(pick([s['wanted'] for s in states]))
    way_mm, way_deg = goal[0] - hand['winner'][0], between(goal[1], hand['winner'][1])
    far_mm, far_deg = np.linalg.norm(way_mm, axis=1), np.abs(way_deg)

    def over_piles(values, keep):
        by = defaultdict(list)
        for i in np.flatnonzero(keep):
            by[states[i]['pile']].append(values[i])
        own = np.array([np.median(v) for v in by.values()])
        if len(own) < 5:
            return f'{keep.sum():4} on {len(own):3} piles: too few'
        spread = np.median(own[rng.integers(len(own), size=(4000, len(own)))], axis=1)
        return f'{keep.sum():4} on {len(own):3} piles {100 * np.median(own):4.0f}% ({100 * np.percentile(spread, 2.5):.0f} to {100 * np.percentile(spread, 97.5):.0f})'
    out, command = {}, np.array([s['command'] for s in states])
    for label in labels:
        if label == 'winner':
            continue
        mine = np.array([s['used'] and (s['part'] in IN_R2 if label.startswith('R2') else label.startswith('R3')) for s in states])
        attempts, piles = {s['attempt'] for s, m in zip(states, mine) if m}, {s['pile'] for s, m in zip(states, mine) if m}
        if label[:2] in ('R2', 'R3'):
            groups = {'trained': mine, 'unseen, attempt known': np.array([not m and s['attempt'] in attempts for s, m in zip(states, mine)]),
                      'unseen, new attempt on a known pile': np.array([s['attempt'] not in attempts and s['pile'] in piles for s in states]), 'unseen, new pile': np.array([s['pile'] not in piles for s in states])}
            groups['unseen, accepted ones only'] = ~mine & np.array([s['used'] for s in states])
            groups['unseen, corrections of R4'] = np.array([s['part'].startswith('dagger-4') for s in states])
        else:
            groups = {'none was trained': np.ones(len(states), bool), 'accepted': np.array([s['used'] for s in states]), 'held back': ~np.array([s['used'] for s in states])}
        mm = ((hand[label][0] - hand['winner'][0]) * way_mm).sum(1) / np.maximum(far_mm, 1e-9) ** 2
        deg = between(hand[label][1], hand['winner'][1]) * way_deg / np.maximum(far_deg, 1e-9) ** 2
        off_mm, off_deg = np.linalg.norm(hand[label][0] - goal[0], axis=1), np.abs(between(hand[label][1], goal[1]))
        print(f'\n{label}')
        for group, keep in groups.items():
            for what in ('all', 'grasp', 'place', 'push'):
                own = keep & ((command == what) | (what == 'all'))
                if own.sum() < 8:
                    continue
                closes = '' if what != 'grasp' else ' | plan closes: planner %.0f%% winner %.0f%% model %.0f%%' % tuple(100 * np.mean([(some[i][:, 5] < CLOSED).any() for i in np.flatnonzero(own)]) for some in ([s['wanted'] for s in states], loaded['winner'], loaded[label]))
                print(f'  {group:36} {what:6} MOVED mm {over_piles(mm, own & (far_mm >= APART))} | turn {over_piles(deg, own & (far_deg >= APART))} | off the planner, median: winner {np.median(far_mm[own]):.0f} mm {np.median(far_deg[own]):.0f} deg, model {np.median(off_mm[own]):.0f} mm {np.median(off_deg[own]):.0f} deg{closes}')


if __name__ == '__main__':
    dict(prepare=lambda _: prepare(), plans=plans, report=report)[sys.argv[1]](sys.argv[2:])
