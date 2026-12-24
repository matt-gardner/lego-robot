"""Final check of every recording and log row: loads fully, logged, not half-written. Counts by command."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = ['/workspace/lego-data/src']
import numpy as np
from so101.trajectory_data import load_trajectory
D = Path('/mnt/dockyard/lego-robot-data/data')
T = D / 'trajectories'


def one(folder):
    name = '/'.join(folder.parts[-2:])
    try:
        t = load_trajectory(folder)
        for key in t:
            t[key]
        t.validate(), t.command
        doc = t.doc
        return name, doc['command']['phrase'], len(t.parts), doc['success'], bool(doc['sft_exclusion']), doc.get('source') == 'scripts/collect_trajectories.py', ''
    except Exception as error:
        return name, '?', 0, None, None, None, repr(error)[:200]


if __name__ == '__main__':
    with Pool(2, maxtasksperchild=500) as pool:
        rows = pool.map(one, [p for p in sorted(T.glob('pile_*/*')) if p.is_dir()], chunksize=50)
    saved = {r[0] for r in rows}
    bad = [r for r in rows if r[6]]
    print(len(rows), 'recordings', len(bad), 'unreadable', bad[:10])
    logged = {}
    for log in ('dense', 'simple', 'validation'):
        text = (D / f'collection-logs/{log}.jsonl').read_text()
        lines = [json.loads(l) for l in text.splitlines()]
        good = [r for r in lines if r.get('success')]
        print(log, 'rows', len(lines), 'successes', len(good), 'errors', sum('error' in r for r in lines), 'ends cleanly', text.endswith('\n'), 'by command', {c: f"{sum(r['command'] == c for r in good)}/{sum(r['command'] == c for r in lines if r.get('success') is not None)}" for c in ('view', 'grasp', 'push', 'place')})
        for r in good:
            logged['/'.join(r['folder'].split('/')[-2:])] = log
    print('logged successes without a recording', [k for k in logged if k not in saved])
    mine = [r for r in rows if r[5]]
    print('recorder files without a log row', sum(r[0] not in logged for r in mine), [r[0] for r in mine if r[0] not in logged][:5])
    print('recorder, usable, by command and size', sorted(Counter((r[1], '70+' if r[2] >= 70 else 'under 70') for r in mine if r[3] and not r[4]).items()))
    print('everything on disk, successful and not excluded', Counter(r[1] for r in rows if r[3] and not r[4]))
    print('left-over temporary folders', [str(p) for p in T.glob('pile_*/.new-*')])
