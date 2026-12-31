"""Audit of the sets of displaced_hands.py and own_attempts.py, and their hand-over. usage: next_set_audit.py DATA RESULTS_DIR SET [SET ...] [--processes 1]

Rules as for the other correction sets, each recording for itself; fixed before the first set was made:
out of place     the jaws begin to close over 4 mm or 10 degrees from the nearest fitting grasp
early            started 10 mm or more over the closing height and still has over 10 degrees or 8 mm to go at 3 mm over it; or the told piece is pushed over 3 mm before the jaws close
moves another    another piece moves over 3 mm before the jaws close
through itself   an ordered way leads through the arm itself
behind           a joint over 20 degrees behind its order
not up first     a held-up hand (C, and own attempts that stand on something) goes over 1.5 mm level before it has risen 3 mm
long way round   the hand's way is over 1.4 times the straight one, where that is over 15 mm; not for held-up hands, which must go up first (the coordinator's rule of 27 Dec).
                 Over 1.4 is still fine (28 Dec) for "over, then down": at most 1.6 times the straight way, at most 1.15 times (level + height distance), no reversal in height over 3 mm, at most 6 mm beside the straight line seen from above
larger turn      the wrist rolls over 20 degrees more than it would to the same grasp with the jaws the other way round, although that lies within its limits: the one rule for the side is the smaller turn from where the hand is
waits            part E only: after its first 0.3 s the hand is nearly still (under 5 mm/s and 5 degrees/s) for over 0.5 s before the jaws close. Recordings stop for 0.2 to 0.3 s over the piece
reserved         a pile kept for validation or evaluation
stays            a hand put beside or over the grasp on purpose (A, B, E) that closes within 0.3 s where it stands: another place on the piece happened to fit, but this is the mistake to unlearn
turns though right   own attempts begun with the hand right already ("right already"): the wrist turns over 10 degrees to its closing
RESULTS_DIR gets rows.jsonl (grows), use.txt and drop.txt (recording ids), use.json {id: {set, trajectory, made, side_mm, high_mm, turn_deg, pieces, size_mm, closes_s}}, sha256.txt
"""
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing
from pathlib import Path
import traceback

import other_targets
import place_error
import numpy as np

from audit_early import one as early
from audit_rows import manners
from from_rest import Judge
from guard import guard_piles
from side_rule import EVEN, verdict
from so101.trajectory_data import load_trajectory
import audit_early
from arrival import with_arrival

load_trajectory = audit_early.load_trajectory = with_arrival(load_trajectory)

RULES = 'out of place', 'early', 'moves another', 'through itself', 'behind', 'not up first', 'long way round', 'larger turn', 'waits', 'reserved'


def way_shape(way, detour):
    """What the way rule asks beyond 1.4. ``way``: positions of the hand in mm from the decision to the closing; ``detour``: its length over the straight one."""
    steps = way - way[-1]
    straight, level, height, z = np.linalg.norm(steps[0]), np.linalg.norm(steps[0, :2]), abs(steps[0, 2]), way[:, 2]
    rise, fall = (z - np.minimum.accumulate(z)).max(), (np.maximum.accumulate(z) - z).max()
    corner, reversal = detour * straight / max(1e-9, level + height), min(rise, fall)
    sideways = np.abs(steps[:, 0] * steps[0, 1] - steps[:, 1] * steps[0, 0]).max() / max(1e-9, level)
    fails = [name for name, bad in (('corner', corner > 1.15), ('reversal', reversal > 3), ('1.6', detour > 1.6), ('sideways', sideways > 6)) if bad]
    return dict(corner=float(corner), reversal=float(reversal), sideways=float(sideways), rise=float(rise), level=float(level), height=float(height), fails=fails)


def study(job):
    folder = Path(job['folder'])
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    doc, phases, arm = recording.doc, recording['tick_phase'], place_error.ARM
    entry, target = doc['correction'], recording.command['target_index']
    begin, report, note = entry['decision_tick'], entry['tries'][-1], entry.get('miss') or {}
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    way, down = manners(recording, begin, close, Judge(recording, target), len(phases) - 1), early(dict(folder=str(folder), set='', early=False))
    sites = np.array([arm.site(q)[:3] for q in recording['tick_joint_positions_rad'][begin:close + 1:5].astype(float)])
    shape = way_shape(np.array([arm.site(q)[:3] for q in recording['tick_joint_positions_rad'][begin:close + 1:10].astype(float)]) * 1e3, way['detour'] or 0)
    away = np.flatnonzero(np.linalg.norm(sites[:, :2] - sites[0, :2], axis=1) > .0015)
    up = not len(away) or sites[:away[0] + 1, 2].max() - sites[0, 2] >= .003
    held = note.get('held_up') or note.get('part') == 'C'
    low, high = np.degrees(np.asarray(arm.world.arm_limits(), float)[4])
    turn, other = verdict(*(float(np.degrees(recording['requested_joint_targets_rad'][tick, 4])) for tick in (begin - 1, close)), low, high)
    names, hashes = other_targets.reserved_piles(place_error.DATA)
    names = names | guard_piles(place_error.DATA)
    named = [rule for rule, test in zip(RULES, (
        way['off_level'] is not None and (np.hypot(way['off_level'], way['off_high']) > 4 or way['off_turn'] > 10), down['start_up'] >= 10 and (down['turn_3'] > 10 or down['level_3'] > 8) or down['piece'] > 3, down['others'] > 3,
        not arm.passes_itself(recording['requested_joint_targets_rad'][begin::25].astype(float)), report.get('behind_deg', 0) > 20, bool(held) and not up, not held and (way['detour'] or 0) > 1.4 and bool(shape['fails']), other is not None and abs(turn) - abs(other) >= EVEN, note.get('part') == 'E' and way['pause'] > .5, doc['pile_id'] in names or doc['pile_sha256'] in hashes)) if test]
    return dict(job, id=doc['recording_id'], sha256=doc['recording_sha256'], named=named, made=entry.get('made') or ('piece turned' if entry.get('turned') else entry['moment']), kind=entry['kind'], note=note, no_grasp_known=way['off_level'] is None, closes_s=way['closes_s'], detour=way['detour'], shape=shape, pause=way['pause'],
                start_side=down['start_level'], start_high=down['start_up'], start_turn=abs(turn), others=down['others'], pieces=len(recording.pile.part_bytes), pile=doc['pile_id'], target=target, start=[doc['correction']['recording'], begin, target])


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(job, error=traceback.format_exc()[-400:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('sets', type=Path, nargs='+')
    parser.add_argument('--processes', type=int, default=1)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    jobs = [dict(folder=row['saved'], set=one_set.name) for one_set in args.sets for path in sorted((one_set / 'states').glob('*.json')) for state in json.loads(path.read_text())['states'] for row in state.get('rows', ()) if row.get('saved')]
    for one_set in args.sets:
        if not (one_set / 'states').exists():  # A published set: only its recordings.
            jobs += [dict(folder=str(path.parent), set=one_set.name) for path in sorted((one_set / 'trajectories').glob('*/*/trajectory.json'))]
    log = args.results / 'rows.jsonl'
    done = {row['folder']: row for line in (log.read_text().splitlines() if log.exists() else ()) for row in [json.loads(line)] if 'error' not in row}
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool, log.open('a') as file:
        for row in pool.imap_unordered(one, [job for job in jobs if job['folder'] not in done]):
            file.write(json.dumps(row) + '\n')
            file.flush()
            done[row['folder']] = row
    rows = [done[job['folder']] for job in jobs]
    for row in rows:  # Not one of its measurements, but what the start was made for.
        if 'error' not in row and row['note'].get('part') in ('A', 'B', 'E') and not row['made'].endswith('right') and row['closes_s'] < .3 and 'stays' not in row['named']:
            row['named'].append('stays')
        if 'error' not in row and 'right already' in row['made'] and row['start_turn'] > 10 and 'turns though right' not in row['named']:
            row['named'].append('turns though right')
    wrong, rows = [row for row in rows if 'error' in row], [row for row in rows if 'error' not in row]
    good = [row for row in rows if not row['named']]
    (args.results / 'use.txt').write_text(''.join(row['id'] + '\n' for row in good))
    (args.results / 'drop.txt').write_text(''.join(f"{row['id']} {', '.join(row['named'])}\n" for row in rows if row['named']))
    (args.results / 'use.json').write_text(json.dumps({row['id']: dict(set=row['set'], folder=row['folder'], trajectory='/'.join(Path(row['folder']).parts[-2:]), made=row['made'], side_mm=row['start_side'], high_mm=row['start_high'], turn_deg=row['start_turn'], pieces=row['pieces'], size_mm=row['note'].get('size_mm'), closes_s=row['closes_s']) for row in good}, indent=0))
    digest = hashlib.sha256(''.join(f"{row['id']} {row['sha256']}\n" for row in sorted(good, key=lambda row: row['id'])).encode()).hexdigest()
    (args.results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    print(f"{len(jobs)} recordings, not measured {len(wrong)}, {len(good)} to use from {len({row['pile'] for row in good})} piles with {len({(row['pile'], row['target']) for row in good})} different pieces; same start twice {len(rows) - len({row['folder'] for row in rows})}; no fitting grasp known {sum(row['no_grasp_known'] for row in rows)}", wrong[:1])
    print('named:', Counter(word for row in rows for word in row['named']).most_common(), 'sha256', digest)
    for name in sorted({row['set'] for row in good}):  # Against the grasp that the answer really takes, not the one the start was drawn from.
        turns = np.array([row['start_turn'] for row in good if row['set'] == name])
        print(f"  {name}, to use {len(turns)}: wrist right already (up to 3 degrees) {np.mean(turns <= 3):.0%}, 3 to 15 {np.mean((turns > 3) & (turns < 15)):.0%}, 15 or more to turn {np.mean(turns >= 15):.0%}")
    q = lambda some, key: np.percentile([row[key] for row in some if row[key] is not None] or [0], [10, 50, 90]).round(1).tolist()
    for name in sorted({(row['set'], row['made']) for row in rows}):
        some = [row for row in rows if (row['set'], row['made']) == name]
        print(f"  {name[0]} | {name[1]}: {len(some)}, named {sum(bool(row['named']) for row in some)}; from where it closes: sideways {q(some, 'start_side')} high {q(some, 'start_high')} mm, turn {q(some, 'start_turn')}; closes after {q(some, 'closes_s')} s; detour {q(some, 'detour')}")


if __name__ == '__main__':
    main()
