"""Is a set made by extend_set.py the same as the one made by the whole build? usage: same_set.py A B"""
from collections import Counter
import json
import os
from pathlib import Path
import sys


def report(name):
    view = Path(os.environ['LEGO_ROOT']) / 'data/corrections' / name / 'sft'
    return json.loads((view / 'revisions' / json.loads((view / 'CURRENT.json').read_text())['revision'] / 'collection.json').read_text())


a, b = map(report, sys.argv[1:3])
print('names of the newest sets', Counter(str(e.get('newest')) for e in b['corrections'].values()))
for one in (a, b):
    for entry in one['corrections'].values():
        entry['newest'] = bool(entry.get('newest'))
print('parts that differ:', [k for k in a.keys() | b.keys() if (sorted(a[k]) != sorted(b[k]) if k == 'train_segments' else a.get(k) != b.get(k))], '| summaries', a['summary'], b['summary'])
