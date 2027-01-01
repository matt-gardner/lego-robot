"""What the draw of corrections gives a step, by command and by the size of the pile, under other settings. CPU. usage: (. rl-options.sh; shares.py rlN "PUSH_SHARE=.33 DOWN_GIVES=2" "PUSH_SHARE=.28 DOWN_GIVES=0" ...)"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
import draws

s = Snapshot(Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}/sft')
R, steps, sizes = s.view.report['recordings'], 200, {}


def pieces(trajectory):
    pile = trajectory.split('/')[0]
    if pile not in sizes:
        sizes[pile] = s.view.trajectory(trajectory)['body_poses_xyz_wxyz'].shape[1]
    return sizes[pile]


for setting in sys.argv[2:]:
    os.environ.update(x.split('=') for x in setting.split())
    w = CorrectionWindows(s, 2, .5, 2, None, 0, float(os.environ['NEWEST']), None, None)
    draw, own = draws.Draw(w.draw, s, 2, float(os.environ['UPRIGHT'])), Counter()
    for _ in range(steps):
        for key in draw(32):
            r = R[s.segments[s.data[key][2]][0]['recording_id']]
            own[r['command']] += 1
            own[r['command'] + ' 40+'] += pieces(r['trajectory']) >= 40
    print(setting, {k: round(v / steps, 1) for k, v in sorted(own.items())}, {k: round(v / steps, 2) for k, v in draw.tally.items() if 'pair' in k or 'gave' in k or 'tilted' in k or 'stands' in k}, flush=True)
