"""Old, page and new rules on the same fresh pieces. usage: compare.py FOLDER"""
import collections
import glob
import json
import sys

import numpy as np

rows = {}
for path in glob.glob(sys.argv[1] + '/states/*.json'):
    r = json.load(open(path))
    rows.setdefault((r['pile'], r['target']), {})[r['rules']] = r
whole = {k: v for k, v in rows.items() if len(v) == 3}
print(len(rows), 'pieces begun,', len(whole), 'with all three; errors', [(k, x, r['error'][:80]) for k, v in rows.items() for x, r in v.items() if 'error' in r])
for size, some in (('all', whole), ('80+', {k: v for k, v in whole.items() if v['old']['pieces'] >= 80}), ('40-79', {k: v for k, v in whole.items() if v['old']['pieces'] < 80})):
    print(size, len(some), {x: sum(v[x]['success'] for v in some.values()) for x in ('old', 'page', 'new')})
print(collections.Counter(tuple(x for x in ('old', 'page', 'new') if v[x]['success']) for v in whole.values()))
for x in ('old', 'page', 'new'):
    run = [sum(t.get('run_s', 0) + t.get('plan_s', 0) for t in v[x]['tries']) for v in whole.values()]
    tries = [sum('run_s' in t for t in v[x]['tries']) for v in whole.values()]
    good = [v[x]['tries'][-1]['shift_mm'] for v in whole.values() if v[x]['success']]
    print(x, 'processor s a piece: median, mean', np.median(run).round(), np.mean(run).round(), '; tries', np.mean(tries).round(2))
    if good:
        print('   largest shift 50/75/100%', np.percentile([s['largest'][0] for s in good], [50, 75, 100]).round(1), 'moved over 5 mm', np.percentile([s['moved'] for s in good], [50, 75, 100]), 'slip', max((v[x].get('held', {}).get('slides_mm', 0) for v in whole.values()), default=0))
extra = [v['new']['tries'][-1]['shift_mm'] for v in whole.values() if v['new']['success'] and not v['old']['success']]
if extra:
    print('gained over old:', len(extra), 'largest shift', sorted(s['largest'][0] for s in extra), 'moved', sorted(s['moved'] for s in extra))
print('new steps that worked', collections.Counter(v['new']['tries'][-1]['level'][:40] for v in whole.values() if v['new']['success']))
for k, v in whole.items():
    if not v['new']['success']:
        print(*k, v['new']['pieces'], 'page', v['page']['success'], [(t['level'][:12], t['why'][:34]) for t in v['new']['tries'] if 'run_s' in t] or v['new']['tries'][-1]['why'])
