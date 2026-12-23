"""Windows per pass, coverage of starts and segments, and batch mix, without rendering. usage: DATA PASSES"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from so101.control_model.rolling_native_loader import TASKS
from so101.control_model.rolling_resident import RollingResident, Snapshot

s = Snapshot(Path(sys.argv[1]) / 'sft')
q = RollingResident(s, capacity=96, produce=lambda *_: None)
seen, segments, frames = set(), Counter(), []
every = {i for k in s.data for i in s.intervals(k)}
mixes, sizes = [], []
for number in range(int(sys.argv[2])):
    tasks = Counter(s.data[k][1] for k in q.expected)
    covered = set().union(*(s.intervals(k) for k in q.expected))
    sizes.append((len(q.expected), *(tasks[t] for t in TASKS)))
    frames.append(len(covered) / len(every))
    while q.todo:
        batch = q.take()
        if batch is None:
            break
        mixes.append([Counter(s.data[k][1] for k, _ in batch)[t] for t in TASKS])
        for k, _ in batch:
            seen.add(k)
            segments[s.data[k][2]] += 1
        q.commit(q.last_step + 1)
    if number == 0 or number == 9:
        print('after pass', number + 1, 'segments used', len(segments), 'of', len(s.segments), 'starts used', len(seen), 'of', len(s.data))
    assert q.next_pass()
q.close()
print('after all', 'segments used', len(segments), 'of', len(s.segments), 'fewest uses', min(segments.values()), 'starts used', len(seen), 'of', len(s.data))
print('windows per pass (total,', *TASKS, ') first 8', sizes[:8], 'mean', np.mean(sizes, 0).round(1))
print('share of recorded motion covered per pass', np.round([min(frames), np.mean(frames), max(frames)], 3))
m = np.array(mixes)
print('batches', len(m), 'mean mix', dict(zip(TASKS, m.mean(0).round(2))), 'min', m.min(0), 'max', m.max(0), 'mean shortfall', np.maximum(8 - m, 0).sum(1).mean().round(2),
      'batches with all four commands', (m.min(1) > 0).mean().round(3), 'largest share of one command', m.max())
