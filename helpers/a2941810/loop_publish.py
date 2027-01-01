"""Newly answered recordings of the continuous loop (planner/loop, see its FORMAT.txt) as one small set of corrections, checked like any other. In a process of its own, so the trainer neither waits nor holds the main view.
usage: loop_publish.py NAME LINES.json      LINES: lines of answered*.jsonl. Writes data/corrections/NAME, blind-NAME/corrections.json and prints one line of JSON {used: {trajectory: recording id}, refused: {trajectory: why}}."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

W, P, DATA = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT']) / 'data'
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
TURN = 15.  # As merge_seen_winner.py: a grasp that turns this far before it sees the piece teaches no roll until then.


def barred():
    """Piles nothing may be learned from: every list make_loop_starts.py keeps out, and the reserved ones."""
    read = lambda f: json.loads(Path(f).read_text())
    found = set(read(W / 'barred-piles.json')['barred']) | set(read(P / 'results/turn-data/guard-piles-short-60.json')['piles']) | set(read(P / 'results/unused-piles/probe.json'))
    found |= {word for line in (P / 'results/reserved-not-to-be-used.txt').read_text().splitlines() for word in line.split() if word.startswith('pile_')}
    found |= {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)}
    for f in (P / 'other-commands').glob('standard-*/STARTS.json'):
        found |= {row['trajectory'].split('/')[0] for row in read(f)}
    if (tests := P / 'work/matt-queue/test-piles.txt').exists():  # Every third pile Matt plays is a test (262ce8a1, Jan 1 01:10Z).
        found |= {word for word in tests.read_text().replace(',', ' ').split() if word.startswith('pile_')}
    for f in (P / 'results').glob('fresh-crowded-*.txt'):
        found |= {word for word in f.read_text().split() if word.startswith('pile_')}
    for pattern in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*'):
        found |= {f.name for f in P.glob(pattern + '/trajectories/pile_*')} | {f.name for f in P.glob(pattern + '/data/trajectories/pile_*')}
    return found


def ask_only(pile):
    return int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0


def main():
    from so101.control_model.rolling_resident import Snapshot
    from so101.corrections import open_main, publish_corrections
    from so101.trajectory_data import load_trajectory
    name, lines = sys.argv[1], json.loads(Path(sys.argv[2]).read_text())
    dest, never, refused, taken = DATA / 'corrections' / name, barred(), {}, {}
    assert not dest.exists(), 'choose a new name'
    for line in lines:
        trajectory = line['trajectory']
        pile = trajectory.split('/')[0]
        why = 'its pile is barred' if pile in never else 'its pile is ask-only' if ask_only(pile) else ''
        folder = P / 'loop/answered/trajectories' / trajectory
        if not why and not all((folder / f).exists() for f in ('trajectory.json', 'motion.npz')):
            why = 'files missing'
        if not why and json.loads((folder / 'trajectory.json').read_text())['command']['phrase'] == 'grasp' and not {'seen', 'start', 'closes'} <= set(line.get('frames') or {}):
            why = 'a grasp without frames'
        if why:
            refused[trajectory] = why
            continue
        taken[trajectory] = line
        link = dest / 'trajectories' / trajectory
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(folder.resolve())
    used = {}
    if taken:
        try:
            view, skipped = publish_corrections(dest, open_main(DATA), newest=dict.fromkeys(taken, 'live'))
        except ValueError as error:
            if 'no usable correction' not in str(error):
                raise
            refused.update(dict.fromkeys(taken, str(error)[-200:]))
        else:
            rows, blind = view.report['recordings'], {}
            used = {row['trajectory']: rid for rid, row in rows.items()}
            refused.update({t: str(skipped.get(t) or skipped.get(t.split('/')[1]) or 'no usable window') for t in taken if t not in used})
            for trajectory, rid in used.items():
                if rows[rid]['command'] != 'grasp':
                    continue
                frames = taken[trajectory]['frames']
                roll = np.degrees(np.asarray(load_trajectory(dest / 'trajectories' / trajectory)['joint_positions_rad'])[:, 4])
                sight = frames['closes'] if frames['seen'] is None else frames['seen']  # Never well in view before it closes: no roll until then (Dec 31 23:58Z; was taught until now).
                turned = float(roll[min(sight, len(roll) - 1)] - roll[frames['start']])
                blind[rid] = dict(frames, blind=turned is not None and abs(turned) >= TURN)
            if float(os.environ.get('NO_EARLY_ROLL', 0)):
                from no_early_roll import of_new
                for trajectory, rid in used.items():
                    if rows[rid]['command'] in ('grasp', 'place'):
                        row = of_new(rid, dest / 'trajectories' / trajectory, rows[rid]['command'], int((view.report['corrections'][rid] or {}).get('decision_frame') or 0), blind.get(rid))
                        if row:
                            blind[rid] = row
            (W / f'blind-{name}').mkdir()
            (W / f'blind-{name}/corrections.json').write_text(json.dumps(blind))
            Snapshot(dest / 'sft')  # Builds the table of rows and checks each.
    print('RESULT', json.dumps(dict(used=used, refused=refused)))


if __name__ == '__main__':
    main()
