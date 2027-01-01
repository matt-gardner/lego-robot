"""How many push windows begin before the first push stroke? Phases of a random sample of the push recordings trained on, every possible window counted once. CPU, one recording at a time. An estimate: the draw doesn't weight all windows alike."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.sft_view import SftView
from so101.trajectory_data import load_trajectory

R, rng = Path(os.environ['LEGO_ROOT']) / 'data', np.random.default_rng(3)
for name, root, folder in (('ordinary', R / 'sft-audited-20261226', R / 'trajectories'), ('corrections', R / 'corrections/round-4-B-without-faulty/sft', R / 'corrections/round-4-B-without-faulty/trajectories')):
    revision = 'b2f42160517b8cd80cd606010efab69713e50177a238ceb2a2f25745eef29743' if name == 'ordinary' else json.loads((root / 'CURRENT.json').read_text())['revision']
    report = SftView(root / 'revisions' / revision).report
    by = {r['trajectory']: r['command'] for r in report['recordings'].values()}
    pushes = sorted({(report['segments'][k]['trajectory'], tuple(report['segments'][k]['range'])) for k in report['train_segments'] if by[report['segments'][k]['trajectory']] == 'push'})
    del report
    counts, phases_seen = Counter(), Counter()
    for i in rng.permutation(len(pushes))[:250]:
        path, (low, high) = pushes[i]
        t = load_trajectory(folder / path)
        phase, ticks = np.asarray(t['tick_phase']).astype(str), t.observation_ticks[low:high]
        phases_seen.update(phase[np.minimum(ticks, len(phase) - 1)].tolist())
        stroke = np.flatnonzero(phase == 'push')
        if not len(stroke):
            counts['no phase called push'] += len(ticks)
            continue
        ahead = (stroke[0] - ticks) * .002
        counts.update(np.where(ahead > 3, 'more than 3 s before', np.where(ahead > 1, '1 to 3 s before', np.where(ahead > 0, 'up to 1 s before', 'after the first stroke began'))).tolist())
    n = sum(counts.values())
    print(name, len(pushes), 'push pieces; windows of 250:', {k: f'{v / n:.0%}' for k, v in counts.most_common()}, '| phases', dict(phases_seen.most_common(8)), flush=True)
