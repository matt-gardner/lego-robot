"""The draw with pairs, on the real set. usage: PAIRS=2 PUSH_SHARE=.33 HOMEWARD=2.5 NEWEST=.8 UPRIGHT=.75 test_pairs.py rlN"""
from collections import Counter
import os
from pathlib import Path
import sys

sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot
from so101.corrections import CorrectionWindows
import draws

s = Snapshot(Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}/sft')
R = s.view.report['recordings']
of = lambda key: s.segments[s.data[key][2]][0]['recording_id']
n = int(os.environ['PAIRS'])
for pairs in (0, n):
    os.environ['PAIRS'] = str(pairs)
    windows = CorrectionWindows(s, 2, .5, 2, None, 0, float(os.environ['NEWEST']), None, None)
    draw, commands, used, pushes = draws.Draw(windows.draw, s, 2, float(os.environ['UPRIGHT'])), Counter(), Counter(), 0
    for _ in range(60):
        keys = draw(32)
        assert len(keys) == 32
        assert all(k in windows.command and k in windows.where for k in keys)  # batch() asks for both.
        if pairs:
            assert all((of(keys[2 * i]) == of(keys[2 * i + 1]) or windows.state_of.get(keys[2 * i]) is not None and windows.state_of.get(keys[2 * i]) == windows.state_of.get(keys[2 * i + 1])) and R[of(keys[2 * i])]['command'] == 'push' for i in range(pairs))  # One recording, or one state with two goals: that gets one noise, too.
            used.update(of(keys[2 * i]) for i in range(pairs))
        commands.update(R[of(k)]['command'] for k in keys)
    print('PAIRS', pairs, {k: round(v / 60, 1) for k, v in commands.items()}, '| recordings of pairs', len(used), 'at most', max(used.values(), default=0), 'times | tally', draw.tally.get('pairs, short and done'))
