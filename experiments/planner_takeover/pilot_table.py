"""Old recordings of whole grasps against the planner's own from the same start. usage: pilot_table.py DATA PILOT_DIR [--processes 4]

PILOT_DIR holds list.txt and out/ of continue_commands.py --whole. Limits fixed before any pair was looked at: advise against redoing everything if
- under 90% of the starts give a recording, or the failures gather in one kind of piece;
- the new motion is less smooth in over 10% of the pairs: it pauses over 0.3 s where the old one does not, or its way is over 20% longer, or its greatest order step within a camera frame is over 1 degree larger;
- among look-alike starts the new grasps differ as often as the old ones.
Another grasp: the jaws face over 20 degrees apart, or meet the piece over 8 mm apart.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path

from audit_rows import height_readable, one
import numpy as np
from scipy.spatial import cKDTree

from audit_table import differ, numbers, wrap


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('data', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--processes', type=int, default=4)
    args = parser.parse_args()
    asked, pairs, failed, seconds, behind = (args.folder / 'list.txt').read_text().split(), {}, {}, [], []
    results = {}
    for path in (args.folder / 'out' / 'states').glob('*.json'):
        result = json.loads(path.read_text())
        results[result.get('name') or result['states'][0]['recording']] = result
    for name in asked:
        result = results.get(name)
        if result is None:
            failed[name] = 'not finished'
            continue
        rows = [row for state in result['states'] for row in state.get('rows', ())]
        seconds.append(result.get('seconds') or 0)
        if not rows:
            failed[name] = 'not started: ' + str(result.get('error', '')).strip().splitlines()[-1][:90]
        elif rows[0].get('saved'):
            pairs[name] = rows[0]['saved']
            behind.append(rows[0]['tries'][-1].get('behind_deg') or 0)
        else:
            failed[name] = str(rows[0].get('left_out') or rows[0]['why'])
    print(f"{len(asked)} starts, {len(pairs)} new recordings ({len(pairs) / len(asked):.1%}); process time {np.sum(seconds) / 60:.0f} min, {np.sum(seconds) / 60 / max(1, len(seconds)) * 100:.0f} min per 100 on one process")
    print('failed:', Counter(failed.values()).most_common())
    for name, why in failed.items():
        print('  ', name, why)
    print('arm behind its orders in the new ones, middle and greatest:', np.percentile(behind, [50, 95, 100]).round(1).tolist(), 'deg')
    jobs = [dict(set=which, folder=str(folder), whole=True, pair=name) for name, new in pairs.items() for which, folder in (('old', args.data / 'trajectories' / name), ('new', new))]
    with multiprocessing.get_context('spawn').Pool(args.processes, height_readable.begin, (args.data,)) as pool:
        found = pool.map(one, jobs, chunksize=4)
    table, everything = {}, {'old': [], 'new': []}
    for job, rows in zip(jobs, found):
        if rows and 'error' not in rows[0]:
            table[job['pair'], job['set']] = rows
            everything[job['set']] += rows
        else:
            print('not measured', job['pair'], job['set'], rows and rows[0]['error'][-80:])
    both = [name for name in pairs if (name, 'old') in table and (name, 'new') in table]
    other, rough, lines = [], [], []
    for name in both:
        a, b = (table[name, which][0] for which in ('old', 'new'))
        m, n = a['manners'], b['manners']
        turn, place = abs(float(wrap(a['grasp_facing'] - b['grasp_facing']))), float(np.linalg.norm(np.subtract(a['grasp_mm'], b['grasp_mm'])))
        words = [word for word, test in (('pauses', n['pause'] > .3 >= m['pause']), ('longer way', (n['detour'] or 0) > 1.2 * (m['detour'] or 9)), ('larger step', n['step'] > m['step'] + 1)) if test]
        other += [name] * (turn > 20 or place > 8)
        rough += [name] * bool(words)
        lines.append(dict(name=name, new=pairs[name], turn=turn, place=place, less_smooth=words, old=m, planner=n))
    print(f'\n{len(both)} pairs; another grasp {len(other)} ({len(other) / len(both):.0%}); less smooth {len(rough)} ({len(rough) / len(both):.1%})', Counter(word for line in lines for word in line['less_smooth']))
    q = lambda v: np.percentile(v, [5, 50, 95]).round(2).tolist()
    for key in ('closes_s', 'pause', 'detour', 'rise', 'peak', 'mean_speed', 'step', 'slides', 'off_level', 'off_high', 'off_turn', 'low_turn', 'low_level'):
        print(f'  {key:<11}', *(f"{which} {q([line[which][key] for line in lines if line[which].get(key) is not None])}" for which in ('old', 'planner')))
    print('  turn of the wrist from the start to the grasp, deg:', *(f"{which} {q([abs(table[name, which][0]['turn_end']) for name in both])}" for which in ('old', 'new')), '(first 1.67 s)')
    for size in (1., 2.):
        for which, rows in everything.items():
            points = np.array([numbers(row) for row in rows]) / size
            some = [(rows[i], rows[j]) for i, j in cKDTree(points).query_pairs(1., p=np.inf) if rows[i]['id'] != rows[j]['id'] and rows[i]['truth'] and rows[j]['truth'] and abs(wrap(rows[i]['truth']['turn'] - rows[j]['truth']['turn'])) <= 20]
            print(f'look-alikes ({size:.0f} x the usual width), {which}: {len(some)} pairs of moments, differ', '-' if not some else f'{np.mean([bool(differ(a, b)) for a, b in some]):.0%}')
    (args.folder / 'pairs.json').write_text(json.dumps(lines))


if __name__ == '__main__':
    main()
