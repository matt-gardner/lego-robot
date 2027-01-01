"""compare_counts.py BEFORE.jsonl... -- AFTER.jsonl... : the same pieces before and after."""
import json, sys
import numpy as np
cut = sys.argv.index('--'); read = lambda files: {(r['pile'], r['target']): r for f in files for r in map(json.loads, open(f))}
before, after = read(sys.argv[1:cut]), read(sys.argv[cut + 1:]); same = [k for k in before if k in after]
kind = lambda r: 'found' if r['found'] else 'missed (a hand holds)' if r['held'] else 'no hand known'
print('pieces in both', len(same), '| only before', len(before) - len(same))
for name, rows in (('before', before), ('after', after)):
    some = [rows[k] for k in same]; s = [r['plan_s'] for r in some]
    print(name, {w: sum(kind(r) == w for r in some) for w in ('found', 'missed (a hand holds)', 'no hand known')}, 'cut off at 120 s and not found', sum(r['patience'] and not r['found'] for r in some), '| planner s: median', np.median(s), 'total', round(sum(s)), '| of the found ones median', np.median([r['plan_s'] for r in some if r['found']]))
for k in same:
    if kind(before[k]) != kind(after[k]) or not after[k]['found']: print(*k, before[k]['name'][:30], '|', kind(before[k]), before[k]['plan_s'], '->', kind(after[k]), after[k]['plan_s'], after[k]['why'] or '')
