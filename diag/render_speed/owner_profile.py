"""Where one render worker spends its time on real pass windows. usage: DATA SAMPLES [WINDOWS]"""
import cProfile
from pathlib import Path
import pstats
import sys
import time

import numpy as np

from so101.control_model.dense_render_owner import Owner
from so101.control_model.rolling_resident import RollingResident, Snapshot
sys.path.insert(0, str(Path(__file__).parent))
from owner_bench import request

snapshot = Snapshot(Path(sys.argv[1]) / 'sft')
queue = RollingResident(snapshot)
order = [queue._next(0) for _ in range(len(queue.todo))]
queue.close()
owner = Owner(snapshot.root, dict(samples=int(sys.argv[2])))
count = int(sys.argv[3]) if len(sys.argv) > 3 else 96
rows, profiler = [], cProfile.Profile()
for i, k in enumerate(order[:32 + count]):
    pile, _, key, offset, _ = snapshot.data[k]
    r = dict(request(snapshot.view, pile, key, offset), audit_masks=False)
    if i >= 32:
        profiler.enable()
    began = time.monotonic()
    t = owner(r)['telemetry']
    total = time.monotonic() - began
    profiler.disable()
    if i >= 32:
        rows.append((total, t['bind_seconds'], t['rgb_begin'] - t['label_begin'], t['rgb_end'] - t['rgb_begin']))
print('mean ms: total, bind, labels, pose+rgb', (np.mean(rows, 0) * 1e3).round(1))
pstats.Stats(profiler).sort_stats('tottime').print_stats(32)
