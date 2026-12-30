"""Existing tilted grasps that are not taught yet: candidates, then the hand-over after next_set_audit.py and turned_blind.py.

usage: tilt_harvest.py pick  FREE.json TILTS.jsonl POPULATION.txt OUT_DIR [--per-piece 8]      links in OUT_DIR/trajectories
       tilt_harvest.py lists RESULTS SET TILTS.jsonl POPULATION.txt [--not-ids USE.txt ...]    use.txt, kinds.json, groups.json, tilt.json, frames.json, drop.txt, sha256.txt, and SET/trajectories

pick   leaves out what stands right already (no single stays), scenes with a turned piece (only right together with their other lies), the down batches, and starts that are taught already.
lists  at most 4 per told piece, larger tilts first; left out: what the audit names, turns before the piece is seen (BLIND of turned_blind.py), and starts that move under 5 mm and 10 degrees.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

MOST = 4


def start_of(folder):
    doc = json.loads((Path(folder) / 'trajectory.json').read_text())
    entry = doc.get('correction') or {}
    return doc, (entry.get('recording'), entry.get('decision_tick'), doc['command'].get('target_index'), json.dumps(entry.get('turned'), sort_keys=True))


def taught_of(population):
    return {words[2]: words for words in (line.split() for line in Path(population).open() if line[0] != '#')}


def taught_rows(tilts, population):
    taught, found = taught_of(population), {}
    for row in map(json.loads, Path(tilts).open()):
        if row.get('id') in taught and row['id'] not in found:
            found[row['id']] = row
    return found


def pick(free, tilts, population, out, most):
    known = taught_rows(tilts, population)
    starts, pieces = set(), Counter()
    for row in known.values():
        if row['correction']:
            starts.add(start_of(row['folder'])[1])
    for row in known.values():
        if row.get('command') == 'grasp':
            pieces[row['pile'], row['target']] += 1
    left, tasks, why = [], Counter(), Counter()
    for row in json.loads(Path(free).read_text()):
        source = row['folder'].split('/trajectories/')[0].split('/')[-1]
        if source.startswith(('grasp-turned', 'grasp-down')):
            why['turned piece' if 'turned' in source else 'down batch'] += 1
            continue
        doc, start = start_of(row['folder'])
        if not doc.get('correction') or doc['command'].get('phrase') != 'grasp':
            why['no correction of a grasp'] += 1
        elif start in starts:
            why['this start is taught'] += 1
        elif doc['correction'].get('turned'):
            why['turned piece'] += 1
        else:
            starts.add(start)
            left.append(row)
    left.sort(key=lambda row: (pieces[row['pile'], row['target']], row['size'] == 'under 40', -row['tilt_deg']))
    chosen = []
    for row in left:
        if tasks[row['pile'], row['target']] < most:
            tasks[row['pile'], row['target']] += 1
            chosen.append(row)
            link = Path(out) / 'trajectories' / '/'.join(Path(row['folder']).parts[-2:])
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                link.symlink_to(row['folder'])
    print('left out', dict(why), ';', len(left), 'different starts,', len(chosen), 'chosen from', len(tasks), 'pieces in', len({pile for pile, _ in tasks}), 'piles;', Counter(row['size'] for row in chosen))


def lists(results, out, tilts, population, earlier):
    rows = {row['id']: row for row in map(json.loads, (results / 'rows.jsonl').read_text().splitlines()) if 'error' not in row}
    sight = {row['id']: row for row in map(json.loads, (results / 'sight.jsonl').read_text().splitlines())}
    tilt, before = {}, {}
    for row in map(json.loads, Path(tilts).open()):
        if row.get('id') in rows and 'tilt_deg' in row:
            tilt[row['id']] = row
        if row.get('id') in earlier:
            before[row['id']] = row['pile'], row['target']
    why, use, tasks = {}, {}, Counter(before.values())  # At most four of a piece over all batches.
    for key, row in sorted(rows.items(), key=lambda item: (-tilt[item[0]]['tilt_deg'], item[0])):
        seen = sight.get(key, {'error': 'missing'})
        turn, first = abs(seen.get('turn') or 0), seen.get('seen150')
        reason = ', '.join(row['named']) or ('in an earlier list' if key in earlier else '') or ('sight not measured' if 'error' in seen else '')
        reason = reason or ('no fitting grasp known' if row['no_grasp_known'] else '') or ('stands right already' if row['start_side'] < 5 and row['start_high'] < 5 and row['start_turn'] < 10 else '')
        reason = reason or ('piece never seen before the closing' if first is None else '') or ('turns before the piece is seen' if turn >= 15 and (seen.get('done150') or 0) > .5 else '') or ('over 4 of this piece' if tasks[row['pile'], row['target']] >= MOST else '')
        if reason:
            why[key] = reason
            continue
        tasks[row['pile'], row['target']] += 1
        use[key] = row
    for row in use.values():
        there = out / 'trajectories' / '/'.join(Path(row['folder']).parts[-2:])
        if not there.exists():
            partial = there.with_name(there.name + '.partial')
            shutil.rmtree(partial, ignore_errors=True)
            shutil.copytree(row['folder'], partial)
            partial.rename(there)
    extra = {'/'.join(path.parent.parts[-2:]) for path in (out / 'trajectories').glob('*/*/trajectory.json')} - {'/'.join(Path(row['folder']).parts[-2:]) for row in use.values()}
    assert not extra, extra
    digest = hashlib.sha256(''.join(f"{key} {rows[key]['sha256']}\n" for key in sorted(use)).encode()).hexdigest()
    band = lambda value: '10-20' if value < 20 else '20-30' if value < 30 else '30-45'
    parts = dict(kinds={key: 'tilted ' + band(tilt[key]['tilt_deg']) for key in use}, groups={key: key for key in use},
                 tilt={key: dict(tilt_deg=tilt[key]['tilt_deg'], lean_deg=tilt[key]['lean_deg'], start_tilt_deg=tilt[key]['start_tilt_deg'], made=row['made'], source=Path(row['folder']).resolve().parts[-4], pieces=row['pieces']) for key, row in use.items()},
                 frames={key: dict(seen=sight[key].get('seen150'), start=sight[key]['start'], closes=sight[key]['closes'], turn=sight[key].get('turn'), done150=sight[key].get('done150')) for key in use})
    for name, value in parts.items():
        (results / f'{name}.json').write_text(json.dumps(value, indent=0))
    for name, lines in (('use.txt', use), ('drop.txt', [f'{key} {reason}' for key, reason in why.items()])):
        (results / name).write_text(''.join(line + '\n' for line in lines))
    (results / 'sha256.txt').write_text(f'{digest}  of the lines "recording_id recording_sha256" of use.txt, sorted by id\n')
    size = lambda row: '80+' if row['pieces'] >= 80 else '40-79' if row['pieces'] >= 40 else 'under 40'
    print(len(rows), 'audited,', len(use), 'to use,', len({(row['pile'], row['target']) for row in use.values()}), 'pieces in', len({row['pile'] for row in use.values()}), 'piles;', dict(Counter(parts['kinds'].values())), dict(Counter(map(size, use.values()))))
    print('size and tilt', dict(Counter((size(row), parts['kinds'][key]) for key, row in use.items())))
    print('left out:', Counter(why.values()).most_common(12))
    print('from', Counter(item['source'] for item in parts['tilt'].values()).most_common(12))
    print('sha256', digest)


if __name__ == '__main__':
    if sys.argv[1] == 'pick':
        pick(*sys.argv[2:6], int(sys.argv[7]) if len(sys.argv) > 7 else 8)
    else:
        lists(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], {line.split()[0] for path in sys.argv[7:] for line in Path(path).read_text().splitlines() if line.strip()})
