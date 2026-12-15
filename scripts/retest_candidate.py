"""Re-run the admission check for a set of parts on a candidate engine, writing
only into a separate directory (never touches results2/ or published lists).
Usage: PYTHONPATH=<unpacked>:src:scripts retest_candidate.py OUT_DIR PARTS.json ROWS.jsonl..."""
import json, sys, collections
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import pile_eligible_277 as pe

out = Path(sys.argv[1]); ids = set(json.load(open(sys.argv[2])))
(out/'results').mkdir(parents=True, exist_ok=True)
rows = {}
for f in sys.argv[3:]:
    for l in open(f):
        if l.strip():
            r = json.loads(l)
            if r['part_id'] in ids and r.get('status') == 'passed':
                rows[r['part_id']] = r


def run(row):
    pe.OUT = out; pe.RES = out/'results'
    return pe.check(row)


if __name__ == '__main__':
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(run, rows.values()))
    c = collections.Counter(('eligible' if r['eligible'] else r.get('failure_class', '?'),
                             r.get('drop_settled'), r.get('tipped_all_passed')) for r in res)
    summ = {'tested': len(res), 'missing_rows': sorted(ids-set(rows)), 'eligible': sorted(r['part_id'] for r in res if r['eligible']),
            'failing': {r['part_id']: {'upright_settled': r.get('drop_settled'),
                                       'tipped_failed': [t['orientation'] for t in r.get('tipped_settle', []) if not t['passed']],
                                       'class': r.get('failure_class'), 'error': r.get('error')} for r in res if not r['eligible']},
            'counts': {str(k): v for k, v in c.items()}}
    (out/'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ['counts']), 'eligible', len(summ['eligible']), 'of', len(res))
