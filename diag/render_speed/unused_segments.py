"""Which training segments does a pass never use, and why? CPU only. usage: DATA"""
from collections import Counter, defaultdict
from pathlib import Path
import sys

from so101.control_model.rolling_resident import RollingResident, Snapshot

s = Snapshot(Path(sys.argv[1]) / 'sft')
hit, passes = Counter(), 60
frames = defaultdict(set)
starts = Counter()
for epoch in range(passes):
    q = RollingResident.__new__(RollingResident)
    q.__dict__.update(staged=None, jobs={}, snap=s, expected=[], used=[], universe={}, ready={}, debt=[], epoch=epoch)
    q.extend(s)
    for k in q.expected:
        hit[s.data[k][2]] += 1
        starts[k] += 1
print('segments', len(s.segments), 'never used in', passes, 'passes:', sum(k not in hit for k in s.segments))
print('distinct starts used', len(starts), 'of', len(s.data))
owner = defaultdict(set)
for k in s.data:
    for i in s.intervals(k):
        owner[i].add(s.data[k][2])
for key, (md, rows) in s.segments.items():
    if key in hit:
        continue
    mine = {i for k, v in s.data.items() if v[2] == key for i in s.intervals(k)}
    others = Counter(o for i in mine for o in owner[i] if o != key)
    offsets = [v[3] for v in s.data.values() if v[2] == key]
    print(key, md['task'], 'rows', len(rows), 'starts', len(offsets), 'intervals', len(mine), 'also in', dict(others))
