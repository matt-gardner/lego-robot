"""The audit rules for the look-first grasps, and what failed, by pile size and piece. usage: look_first_audit.py DATA OUT RESULTS_DIR [--processes 5]

OUT is what look_first_replan.py wrote. Rules as in the audit of the correction sets (audit_rules.py, audit_lists.py list B), each recording for itself:
out of place     the jaws begin to close over 4 mm or 10 degrees from the nearest fitting grasp
early            with over 10 degrees or 8 mm still to go at 3 mm over the closing height, or the told piece pushed over 3 mm before the jaws close
through itself   an ordered way leads through the arm itself
behind           a joint over 20 degrees behind its order
turned before    the wrist roll moves 1 degree or more before the piece is seen
RESULTS_DIR gets rows.jsonl (grows), drop.txt (pile/trajectory of the new recordings that a rule names), failed.json (starts without a recording, and why) and seen.json.
"""
import argparse
from collections import Counter, defaultdict
import json
import multiprocessing
from pathlib import Path
import traceback

import place_error
import numpy as np

from audit_early import one as early
from audit_rows import manners
from from_rest import Judge
from so101.trajectory_data import load_trajectory

RULES = 'out of place', 'early', 'through itself', 'behind', 'turned before'
CROWDS = (0, 20, 40, 80, 10 ** 6)


def study(job):
    folder = Path(job['folder'])
    recording = load_trajectory(folder, piles=place_error.DATA / 'piles', robots=place_error.DATA / 'robot')
    entry, phases = recording.doc['correction'], recording['tick_phase']
    begin, target, report = entry['decision_tick'], recording.command['target_index'], entry['tries'][-1]
    close = begin + int(np.flatnonzero(phases[begin:] == 'close')[0])
    way, down = manners(recording, begin, close, Judge(recording, target), len(phases) - 1), early(dict(job, set='look first', early=False))
    seen, roll = report['look']['seen_tick'], np.degrees(recording['tick_joint_positions_rad'][begin:, 4].astype(float))
    orders = recording['requested_joint_targets_rad'][begin::25].astype(float)
    named = [rule for rule, test in zip(RULES, (
        way['off_level'] is not None and (np.hypot(way['off_level'], way['off_high']) > 4 or way['off_turn'] > 10), down['turn_3'] > 10 or down['level_3'] > 8 or down['piece'] > 3,
        not place_error.ARM.passes_itself(orders), report['behind_deg'] > 20, np.ptp(roll[:seen - begin + 1]) >= 1)) if test]
    return dict(job, named=named, no_grasp_known=way['off_level'] is None, seen_tick=seen, seen_frame=report['look']['seen_frame'], look_height_mm=report['look']['look_height_mm'], looks=len(report['look']['looks']), kind=report['kind'], tries=len(entry['tries']),
                closes_s=way['closes_s'], detour=way['detour'], pause=way['pause'], turn=float(roll[close - begin] - roll[0]), others_moved_mm=down['others'], pieces=len(recording.pile.part_bytes))


def one(job):
    try:
        return study(job)
    except Exception:
        return dict(job, error=traceback.format_exc()[-300:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('results', type=Path)
    parser.add_argument('--processes', type=int, default=5)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    jobs, failed = [], []
    for path in sorted((args.out / 'states').glob('*.json')):
        result = json.loads(path.read_text())
        rows = [row for state in result['states'] for row in state.get('rows', ())]
        name = result.get('name') or result['states'][0]['recording']
        if rows and rows[0].get('saved'):
            jobs.append(dict(old=name, folder=rows[0]['saved']))
        else:
            why = str(result.get('error')) if not rows else str(rows[0].get('left_out') or rows[0]['why'])
            pieces = len(json.loads((args.data / 'trajectories' / name / 'trajectory.json').read_text()).get('parts') or ()) or None
            failed.append(dict(old=name, why=why, tries=[row.get('why') for row in rows[0]['tries']] if rows else [], pieces=pieces))
    log = args.results / 'rows.jsonl'
    done = {row['folder']: row for line in (log.read_text().splitlines() if log.exists() else ()) for row in [json.loads(line)] if 'error' not in row}
    with multiprocessing.get_context('spawn').Pool(args.processes, place_error.begin, (args.data,)) as pool, log.open('a') as file:
        for row in pool.imap_unordered(one, [job for job in jobs if job['folder'] not in done], chunksize=2):
            file.write(json.dumps(row) + '\n')
            file.flush()
            done[row['folder']] = row
    rows = [done[job['folder']] for job in jobs]
    wrong, rows = [row for row in rows if 'error' in row], [row for row in rows if 'error' not in row]
    short = lambda folder: '/'.join(Path(folder).parts[-2:])
    # The number of pieces of a failed start, from its first frame.
    for row in failed:
        if row['pieces'] is None:
            with np.load(args.data / 'trajectories' / row['old'] / 'motion.npz') as file:
                row['pieces'] = int(file['body_poses_xyz_wxyz'].shape[1])
    (args.results / 'drop.txt').write_text(''.join(short(row['folder']) + '\n' for row in rows if row['named']))
    (args.results / 'failed.json').write_text(json.dumps(failed, indent=0))
    (args.results / 'seen.json').write_text(json.dumps({short(row['folder']): {key: row[key] for key in ('old', 'seen_frame', 'seen_tick', 'look_height_mm', 'looks', 'turn', 'pieces')} for row in rows}, indent=0))
    print(f'{len(rows) + len(wrong) + len(failed)} starts, {len(rows) + len(wrong)} recordings, {len(failed)} without; not measured {len(wrong)}', wrong[:1])
    print('why without:', Counter(row['why'][:60] for row in failed).most_common())
    print('named by a rule:', sum(bool(row['named']) for row in rows), Counter(word for row in rows for word in row['named']), '; no fitting grasp known:', sum(row['no_grasp_known'] for row in rows), '; kinds', Counter(row['kind'] for row in rows), '; more than one try', sum(row['tries'] > 1 for row in rows))
    by = defaultdict(lambda: [0, 0, 0])
    for some, k in ((rows, 0), (failed, 1)):
        for row in some:
            by[int(np.searchsorted(CROWDS, row['pieces'], side='left'))][k] += 1
    for row in rows:
        by[int(np.searchsorted(CROWDS, row['pieces'], side='left'))][2] += bool(row['named'])
    for k, (good, bad, named) in sorted(by.items()):
        print(f'  piles of {CROWDS[k - 1] + 1} to {CROWDS[k] if CROWDS[k] < 10 ** 6 else "more"} pieces: {good + bad} starts, without a recording {bad} ({bad / (good + bad):.0%}), named by a rule {named} ({named / max(1, good):.0%})')
    lower = [row for row in rows if row['looks'] > 1 and row['look_height_mm'] < 70]
    (args.results / 'closer-look.json').write_text(json.dumps([{key: row[key] for key in ('old', 'folder', 'look_height_mm', 'looks', 'closes_s', 'named')} for row in lower], indent=0))
    twice = [row for row in rows if row['looks'] > 1 and row['look_height_mm'] >= 70]
    print(f'second look: from 60 mm, as the piece was in full view but small: {len(lower)}, named by a rule {sum(bool(row["named"]) for row in lower)} (closer-look.json); from 85 mm, as it was cut off or covered: {len(twice)}, named {sum(bool(row["named"]) for row in twice)}')
    q = lambda key: np.percentile([row[key] for row in rows if row[key] is not None], [5, 50, 95]).round(2).tolist()
    if rows:
        print('closes after, s', q('closes_s'), 'detour', q('detour'), 'pause', q('pause'), 'another piece moved, mm', q('others_moved_mm'))


if __name__ == '__main__':
    main()
