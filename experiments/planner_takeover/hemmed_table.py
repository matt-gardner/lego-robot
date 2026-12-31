"""What hemmed.jsonl and a folder of hemmed_try.py say so far. usage: hemmed_table.py [FOLDER ...]"""
import collections
import glob
import json
import sys

import numpy as np

D = '/mnt/data/lego-planner-takeover/work/crowded-grasp/'
R = [json.loads(line) for line in open(D + 'hemmed.jsonl')]
print(len(R), 'pieces, errors', collections.Counter(r['error'][:80] for r in R if 'error' in r))
R = [r for r in R if 'error' not in r]
S = ['2 mm', '6 mm', '8 mm', '10 mm', '12 mm', '15 mm']
K = ['camera', 'soft way', 'leans', 'twist', 'jaws', 'slope', 'width', 'shallow', 'deeper shove', 'all']
print(collections.Counter(next((s for s in S if s in r and r[s] is None), 'none') for r in R))
N = [r for r in R if r.get('15 mm')]
print(len(N), 'not by shoving; singly:', {k: sum(r[k] is None for r in N) for k in K})
print(collections.Counter(tuple(k for k in K[:-1] if r[k] is None) for r in N).most_common())
for folder in sys.argv[1:]:
    rows = [json.load(open(path)) for path in sorted(glob.glob(folder + '/states/*.json'))]
    print(folder, len(rows), 'done, errors', [r['error'][:100] for r in rows if 'error' in r])
    for rules in sorted({r['rules'] for r in rows}):
        some = [r for r in rows if r['rules'] == rules]
        good = [r for r in some if r['success']]
        print(rules, len(good), 'of', len(some), '; minutes a piece', np.percentile([r['seconds'] / 60 for r in some], [50, 100]).round(1), '; tries', np.mean([sum('run_s' in t for t in r['tries']) for r in some]).round(1))
        print('  by need', {least: (sum(r['success'] for r in some if r.get('least') == least), sum(r.get('least') == least for r in some)) for least in ('2 mm', *S[1:], 'none')})
        tried = collections.defaultdict(list)
        for r in some:
            for t in r['tries']:
                if 'run_s' in t:
                    tried[t['level']].append('works' if t['success'] else t['why'].split(':')[0])
        for level, words in tried.items():
            print('   ', level[:110], dict(collections.Counter(words)))
        if good:
            last = [r['tries'][-1]['shift_mm'] for r in good]
            print('  other pieces, largest shift mm', np.percentile([s['largest'][0] for s in last], [0, 25, 50, 75, 100]).round(1), 'moved over 5 mm', np.percentile([s['moved'] for s in last], [0, 50, 100]), 'median shift', np.percentile([s['median'] for s in last], [50, 100]).round(2))
            print('  held 2 s more:', [(h.get('slides_mm'), h.get('turns_deg'), h.get('pressed')) if 'error' not in h else h['error'][:40] for h in (r.get('held', {'error': 'none'}) for r in good)])
