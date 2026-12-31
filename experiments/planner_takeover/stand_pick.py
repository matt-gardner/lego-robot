"""Failed grasps in which the hand stands free at the piece with open jaws and only plans to close: which moments to correct. usage: stand_pick.py DATA ATTEMPTS OUT [--most 4]

a2941810's rule (31 Dec): the hand point under 30 mm beside and 35 mm over the piece's origin, jaws open, the piece not lifted yet, nothing touched but that piece; counted in all, so small moves in between don't end it. From 2 s in all on, at a
decision while it stands there:
stands ready    the piece is between the open jaws and the hand is still: close at once from this very state, nothing else is tried
right already   otherwise: to the grasp nearest to the hand, by the shortest correction; it may close where it stands
Up to two a try, 1 s apart; if one is of the first kind, it goes first and the other is of the second. Hands that touch something are left to practice_pick.py. OUT is a set for own_attempts.py with RANKS, moments in before-lift/chosen.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import new_starts
import numpy as np
from own_attempts import lift_tick
from practice_pick import last, write
from rl_starts import ask_only
from scipy.spatial import cKDTree
from so101 import arm_planner as planner
from so101.pile_state import load_pile

DT, SHUT, BESIDE, OVER, STOOD, APART, STEP = .002, -.1, .030, .035, 2., 1., 25
ONLY_CLOSE = False  # "stands ready" is not used: in ways-a closing on the spot failed 11 times of 11 (31 Dec), such hands stand a little wrong. "right already" closes there too if the grasp is right, and otherwise corrects.


def look(arm, folder, line, part, skip=0):
    """``(seconds stood free, seconds stood touching, moments)`` of one failed try. ``skip``: so many decisions at its start are not the policy's."""
    name, target, rows = line['attempt'], line['target'], line['outcome']['touches']['rows']
    with np.load(folder / 'motion' / f'{name}.npz') as file:
        motion = {key: file[key] for key in ('tick_joint_positions_rad', 'requested_joint_targets_rad', 'body_poses_xyz_wxyz', 'time_s')}
    with np.load(folder / 'decisions' / f'{name}.npz') as decisions:
        ticks = [round(float(time) / DT) for time in decisions['time_s']]
    joints, told, poses = (motion[key].astype(float) for key in ('tick_joint_positions_rad', 'requested_joint_targets_rad', 'body_poses_xyz_wxyz'))
    first, lifted, cloud = line['outcome']['late_start']['tick'], lift_tick(motion, part, target), planner.surface_points(part)
    body = lambda tick: poses[min(len(poses) - 1, int(np.searchsorted(motion['time_s'], tick * DT - 1e-6))), target]

    def there(tick):
        hand, piece = arm.site(joints[tick])[:3], body(tick)[:3]
        return told[max(0, tick - 1), 5] >= SHUT and np.linalg.norm(hand[:2] - piece[:2]) < BESIDE and hand[2] - piece[2] < OVER
    first = max(first, ticks[skip]) if skip < len(ticks) else len(joints)
    held = lambda tick: any(piece != target for _, piece, *_ in last(rows, tick))  # Touching the told piece itself is no hindrance.
    known = [tick for tick in range(first, min(len(joints), lifted or len(joints)), STEP) if there(tick)]
    stood = np.array([tick for tick in known if not held(tick)])
    found = []
    for k, tick in enumerate(ticks):
        if tick < first + 50 or tick >= min(len(joints), lifted or len(joints)) or not there(tick) or held(tick) or (stood <= tick).sum() * STEP * DT < STOOD:
            continue
        hand, piece = arm.site(joints[tick]), body(tick)
        ready = False
        if np.linalg.norm(hand[:3] - arm.site(joints[tick - 50])[:3]) < .002:
            meets = arm.contact(hand[:3], planner.rotation(hand[3:]), cKDTree(cloud @ planner.rotation(piece[3:]).T + piece[:3]))
            ready = meets is not None and joints[tick][5] >= meets
        found.append((k, tick, ready))
    chosen = [next((row for row in found if row[2]), None)]
    chosen = [(chosen[0][0], chosen[0][1], 'stands ready' if ONLY_CLOSE else 'right already')] if chosen[0] else []
    for k, tick, _ in found:
        if len(chosen) < 2 and all(abs(tick - other) * DT >= APART for _, other, _ in chosen):
            chosen.append((k, tick, 'right already'))
    return len(stood) * STEP * DT, (len(known) - len(stood)) * STEP * DT, [(k, name) for k, _, name in chosen]


def places_left(results, most):
    """``left(task)``: how many more corrections a task (pile, piece) may get, by the closed sets of the policy's own tries."""
    before = Counter()
    for folder in results.glob('r*-*'):
        if folder.name.startswith(('rl-', 'rest-')) and (folder / 'CLOSED').exists() and (folder / 'rows.jsonl').exists():
            use = set((folder / 'use.txt').read_text().split())
            before.update((row['pile'], row['target']) for row in map(json.loads, (folder / 'rows.jsonl').read_text().splitlines()) if row.get('id') in use)
    return lambda task: max(0, most - before[task])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('attempts', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--not-piles', type=Path, nargs='*', default=[])
    parser.add_argument('--most', type=int, default=4)
    parser.add_argument('--skip', type=int, default=0, help='decisions at the start of every try that are not the policy\'s, 2 in any-n3')
    args = parser.parse_args()
    arm, tasks, chosen, times, rows = new_starts.begin(args.data), defaultdict(list), {}, {}, []
    other = args.data.parent / 'other-commands'
    barred = set(json.loads((other / 'dagger-7/barred-piles.json').read_text())['barred']) | set((other / 'short-winner/piles.txt').read_text().split()) | set().union(*(path.read_text().split() for path in args.not_piles))
    for line in map(json.loads, (args.attempts / 'attempts.jsonl').read_text().rpartition('\n')[0].splitlines()):
        pile = line['trajectory'].split('/')[0]
        if line['command'] == 'grasp' and not line['success'] and pile not in barred and not ask_only(pile):
            tasks[pile, line['target']].append(line)
    left, full = places_left(args.data.parent / 'results', args.most), 0
    for (pile, target), lines in sorted(tasks.items()):
        if not left((pile, target)):
            full += 1
            continue
        part, some = load_pile(args.data / 'piles' / pile).part_bytes[target], []
        for line in lines:
            free, touching, moments = look(arm, args.attempts, line, part, args.skip)
            times[line['attempt']] = dict(free_s=free, touching_s=touching, moments=moments)
            if moments:
                chosen[line['attempt']] = moments
                some += [(rank, line['attempt'], rank + 2) for rank in range(len(moments))]
        rows += sorted(some)  # More than the task has places left for: some give no recording.
    write(args.out, args.attempts, [row[1:] for row in sorted(rows)], chosen)
    (args.out / 'stands.json').write_text(json.dumps(times, indent=0))
    print(sum(map(len, tasks.values())), 'failed grasps of', len(tasks), 'tasks,', full, 'of them full already; of the others stood free 2 s or more', sum(row['free_s'] >= STOOD for row in times.values()), '; touching 2 s or more', sum(row['touching_s'] >= STOOD for row in times.values()))
    print(args.out.name, len(rows), 'moments', dict(Counter(chosen[name][rank - 2][1] for _, name, rank in rows)))


if __name__ == '__main__':
    main()
