"""What the sampler will draw from a corrections view: shares by command and moment. CPU, no pictures. usage: draw_mix.py VIEW-FOLDER [STEPS] [CLOSING] [AT_DECISION]"""
from collections import Counter
import sys, time
from pathlib import Path
sys.path[:0] = ['/Users/matt/lego-robot-sft-next/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
folder, steps, closing, at = Path(sys.argv[1]), int((sys.argv + [0] * 3)[2] or 500), *(float(x) if x != '-' else None for x in (sys.argv[3:5] + ['0.3', '0.8'])[:2])
t = time.time(); s = Snapshot(folder); entries = s.view.report['corrections']; w = CorrectionWindows(s, 61000, at if at is not None else .5, 2, closing); print(f'{folder}: {len(entries)} recordings, opened in {time.time() - t:.0f} s')
c, m, first, used = Counter(), Counter(), 0, Counter()
for _ in range(steps):
    for key in w.draw(16):
        _, command, segment, _, _ = s.data[key]; rid, frame = s.segments[segment][0]['recording_id'], int(key.rsplit(':', 1)[1]); e = entries[rid]; c[command] += 1; m[command, e.get('moment')] += 1; first += frame == e['decision_frame']; used[rid] += 1
n = sum(c.values()); print('commands', {k: f'{v / n:.0%}' for k, v in c.most_common()}, '| begin at the decision', f'{first / n:.0%}', '| different recordings', len(used), 'most often', max(used.values())); print({f'{a} {b}': f'{v / n:.0%}' for (a, b), v in sorted(m.items())})
