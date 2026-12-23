"""How many windows does each pile yield between scene builds? CPU only."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from so101.control_model.rolling_resident import RollingResident, Snapshot

began = time.time()
snapshot = Snapshot(Path(sys.argv[1]) / 'sft')
queue = RollingResident(snapshot)
print('snapshot seconds', round(time.time() - began, 1))
piles, tasks = defaultdict(Counter), Counter()
for key in queue.expected:
    pile, task, *_ = snapshot.data[key]
    piles[pile][task] += 1
    tasks[task] += 1
counts = np.array([sum(c.values()) for c in piles.values()])
print('all starts', len(snapshot.data), 'pass windows', len(queue.expected), 'piles', len(piles), 'by command', dict(tasks))
print('windows per pile per pass: min/median/mean/max', counts.min(), np.median(counts), counts.mean().round(2), counts.max())
print('histogram', sorted(Counter(counts.tolist()).items()))
print('command sets per pile', Counter('+'.join(sorted(c)) for c in piles.values()))
bodies = [len(snapshot.view.trajectory(r['trajectory']).parts) for r in snapshot.view.report['recordings'].values()]
print('bodies per scene min/median/max', min(bodies), np.median(bodies), max(bodies))
queue.close()
