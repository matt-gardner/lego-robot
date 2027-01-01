"""usage: dagger_audit.py OUT ROWS_DIR LEAVE.txt [SECONDS]  (run by run.sh) The automatic audit of live corrections. Reads new answers of OUT/states, keeps their rows in ROWS_DIR, writes the ids to leave out.

Left out, by CRITERIA.md: let go over 10 mm from the goal or over 10 mm up; an arm joint over 20 degrees behind its order, or standing still 10 to 20 behind; an order over 180 degrees a second;
a way over twice the shortest; a piece that no input shows; in a place another piece carried along over 80 mm after the decision; a push of a piece with something on top at the decision; a reserved pile.
Only listed for a look by eye (OUT/look.txt): a push after which another piece lies over 80 mm from where it was, as most of these are swept along ahead of the pushed one. With SECONDS it goes on until OUT/DONE is there and all is read.
"""
from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

from broken import row_of as strokes_of
from collect_trajectories import reserved_piles
from covered_all import on_top
from droplist_rules import given_up
from extract import DATA, work
from so101 import arm_planner as planner
from so101.trajectory_data import load_trajectory

out, kept, leave = map(Path, sys.argv[1:4])
kept.mkdir(exist_ok=True)
names = set(reserved_piles(DATA)[0]) | set((DATA.parent / 'other-commands/short-winner/piles.txt').read_text().split()) | set((DATA.parent / 'results/unused-piles/PROBE-NEVER-TAUGHT.txt').read_text().split())  # The fixed guard for every new model (coordinator, 28 December): no new data from its piles.


def reasons(r):
    why = []
    if 'error' in r:
        return ['cannot be read: ' + r['error'][:60]]
    worst = max(r['lag'], key=lambda x: abs(x['worst']))
    if abs(worst['worst']) > 20 or abs(worst['worst']) > 10 and abs(worst['joint_moves']) < .5 * abs(worst['command_moves']):
        why.append('a joint far behind its order')
    if max(x['fastest_command'] for x in r['lag']) > 180.2:  # The planner's own limit is 180; .2 for rounding (coordinator, 28 December).
        why.append('an order faster than 180 deg/s')
    if (r.get('release_off_mm') or 0) > 10 or (r.get('release_up_mm') or 0) > 10:
        why.append('let go over 10 mm from the goal')
    if r['pixels'] < 30 and (not np.isfinite(r['sight']).all() or not np.abs(r['sight']).sum()):
        why.append('piece not shown by any input')
    if r['command'] in ('place', 'push') and r.get('length_mm', 0) > 60:
        hand, piece = r['hands'][0, :3] * 1e3, r['piece'][:3] * 1e3
        held = r['stage'] in ('holding', 'gripped')
        least = (0 if held else np.linalg.norm(hand - piece)) + np.linalg.norm(piece[:2] - np.asarray(r['goal']) * 1e3) + (80 if r['command'] == 'push' else 120 if held else 240)
        if r['length_mm'] / least > 2:
            why.append('way over twice the shortest')
    if r['command'] == 'push':
        strokes = r['strokes']
        if any(s['moved_mm'] < 3 and s['start_mm'] > 8 for s in strokes):
            why.append('a stroke leaves the piece where it was')
        if any(given_up(s) for s in strokes):
            why.append('a stroke given up')
        if any(s['moved_mm'] >= 3 and s['left_mm'] > 8 and s['hand_mm'] - s['moved_mm'] > 20 for s in strokes):
            why.append('the hand slips past the piece')
    if r['command'] == 'push' and r.get('bump_mm', 0) > (5 if r['stage'].startswith('touching') and r['stage'] != 'touching others' else 2):  # A hand that lies at the piece already shifts it a little when it leaves.
        why.append('the piece is moved before the first stroke')
    if r['command'] == 'push' and r.get('bottom_mm', 0) > 5:
        why.append('the piece to be pushed lies over 5 mm up on others')
    if r['command'] == 'place' and r['along_mm'] > 80:
        why.append('another piece carried along')
    if r['command'] == 'push' and (r['covered'] > 0 or r.get('on_top', (0, 0))[1] > 0):
        why.append('something lies on the piece to be pushed')
    if r['pile'] in names:
        why.append('RESERVED PILE')
    return why


def row_of(folder):
    path = kept / f'{folder.name}.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    doc = json.loads((folder / 'trajectory.json').read_text())
    row = work((doc['recording_id'], str(folder)))
    if 'error' not in row:
        if row['command'] == 'push':
            row['strokes'] = strokes_of((row['id'], str(folder)))['strokes']
        with np.load(folder / 'motion.npz', allow_pickle=False) as file:
            k = max(int(np.searchsorted(file['time_s'], row['decision_tick'] * .002 - 1e-6)) - 1, 0)
            row['along_mm'] = float(np.delete(planner.carried_along(file['arm_poses_xyz_wxyz'][k:, 4], file['body_poses_xyz_wxyz'][k:], row['target']), row['target']).max(initial=0) * 1e3)
            if row['command'] == 'push':
                begun = row['decision_tick'] + np.flatnonzero(file['tick_phase'][row['decision_tick']:] == 'push')
                first = min(int(np.searchsorted(file['time_s'], begun[0] * .002 - 1e-6)), len(file['time_s']) - 1) if len(begun) else len(file['time_s']) - 1  # Without any stroke it may not move at all.
                at = file['body_poses_xyz_wxyz'][k:first + 1, row['target'], :2].astype(float)
                row['bump_mm'] = float(np.linalg.norm(at - at[0], axis=1).max() * 1e3) if len(at) else 0.
            if row['command'] == 'push':  # Nothing is held: any other piece that ends far from where it lay was pushed along.
                moved = np.linalg.norm(file['body_poses_xyz_wxyz'][-1, :, :2] - file['body_poses_xyz_wxyz'][k, :, :2], axis=1)
                row['along_mm'] = max(row['along_mm'], float(np.delete(moved, row['target']).max(initial=0) * 1e3))
                parts = load_trajectory(folder, piles=DATA / 'piles', robots=DATA / 'robot').parts
                row['on_top'] = on_top([p if isinstance(p, str) else p.decode() if isinstance(p, bytes) else json.dumps(p) for p in parts], file['body_poses_xyz_wxyz'][k].astype(float), row['target'])
    path.write_bytes(pickle.dumps(row))
    return row


while True:
    done, rows, asked, attempts = (out / 'DONE').exists(), {}, Counter(), Counter()
    for path in sorted((out / 'states').glob('*.json')):
        result = json.loads(path.read_text())
        attempts['error: ' + result['error'][:80] if result.get('error') else f"{len(result['states'])} moments"] += 1
        for state in result['states']:
            for answer in state['rows']:
                asked[state.get('made'), 'saved' if answer.get('saved') else str(answer.get('left_out') or answer.get('why'))[:60]] += 1
                if answer.get('saved'):
                    rows[Path(answer['saved'])] = row_of(Path(answer['saved']))
    if done or len(sys.argv) < 5:
        break
    time.sleep(float(sys.argv[4]))
bad = {folder.name: why for folder, row in rows.items() if (why := reasons(row))}
leave.write_text(''.join(f'{name}\n' for name in sorted(bad)))
leave.with_suffix('.why.json').write_text(json.dumps(bad, indent=1))
print('attempts', dict(attempts))
for key, count in sorted(asked.items(), key=str):
    print('  ', *key, count)
print(len(rows), 'answers;', len(bad), 'left out:', dict(Counter(w for why in bad.values() for w in why)))
good = [r for f, r in rows.items() if f.name not in bad]
look = sorted(f'{f.parent.name}/{f.name}' for f, r in rows.items() if f.name not in bad and r['command'] == 'push' and (r.get('along_mm', 0) > 80 or r.get('on_top', (0, 0))[0] > 0))
leave.with_name('look.txt').write_text(''.join(f'{name}\n' for name in look))
print(len(look), 'to look at, another piece moved over 80 mm or reaches over the pushed one:', *look)
print(len(good), 'good:', dict(Counter((r['command'], r['made'], r['kind']) for r in good)), 'piles', len({r['pile'] for r in good}))
final = [r['outcome'].get('goal_error_mm') for r in good if r['outcome'].get('goal_error_mm') is not None]
if final:
    print('final error mm 10/50/90 %', np.percentile(final, (10, 50, 90)).round(1), '; seconds of an answer', np.percentile([r['seconds'] for r in good], (10, 50, 90)).round(1))
