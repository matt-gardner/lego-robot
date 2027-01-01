"""The corrections finished runs really drew: the trainer's own drawing replayed with the run's seed and settings on the set it used. CPU, writes nothing. usage: draw_past.py RUN ..."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [str(ROOT / 'outputs/scratch-a2941810/code-mask/src')]
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows

for name in sys.argv[1:]:
    argv = json.loads((ROOT / 'outputs' / name / 'prepared.json').read_text())['argv']
    value = lambda flag, other=None: argv[len(argv) - 1 - argv[::-1].index(flag) + 1] if flag in argv else other
    log = json.loads((ROOT / 'outputs' / name / 'training/sft_training.json').read_text())
    first, last = int(value('--validation-from')), log['steps'][-1]['step']
    snap = Snapshot(Path(value('--corrections')))
    closing = value('--corrections-closing')
    w = CorrectionWindows(snap, seed=int(value('--seed')), at_decision=float(value('--corrections-at-decision', .5)), groups=int(value('--corrections-groups')), closing=float(closing) if closing else None,
                          turned=int(value('--corrections-turned', 0)), newest=float(value('--corrections-newest', 0)))
    rid_of = {segment: about[0]['recording_id'] for segment, about in snap.segments.items()}
    same, recordings = Counter(), set()
    for _ in range(last - first):
        for key in w.draw(int(value('--corrections-batch'))):
            same[key] += 1
            recordings.add(rid_of[snap.data[key][2]])
    total = sum(same.values())
    print(f"{name}: set {value('--corrections').split('/')[-2]} {snap.revision[:8]}, {last - first} steps, {total} windows, {len(recordings)} of {len(rid_of) and len(snap.view.report['recordings'])} recordings")
    print('    share of the draws that are a window shown', {f'over {n} times': f'{sum(v for v in same.values() if v > n) / total:.1%}' for n in (5, 10, 20, 50)}, '| most', same.most_common(1)[0][1], '| windows over 20 times:', sum(v > 20 for v in same.values()), flush=True)
