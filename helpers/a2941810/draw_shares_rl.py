"""How often what is drawn from a set, 100 steps, with the draw of the lessons (draws.py). usage: [NEWEST=.8 UPRIGHT=.4] draw_shares_rl.py rlN"""
import os, sys
from collections import Counter
from pathlib import Path
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.corrections import CorrectionWindows
from so101.control_model.rolling_resident import Snapshot
import draws
s = Snapshot(Path(os.environ['LEGO_ROOT']) / f'data/corrections/round-{sys.argv[1]}/sft'); print('open', flush=True)
E, R = s.view.report['corrections'], s.view.report['recordings']
draw = draws.Draw(CorrectionWindows(s, 2, .5, 2, None, 0, float(os.environ.get('NEWEST', .7)), None, None).draw, s, 2, float(os.environ.get('UPRIGHT', 1)))
sets, commands, each, tilted = Counter(), Counter(), {}, Counter()
for i in range(100):
    keys = draw(32)
    assert len(keys) == 32
    for k in keys:
        rid = s.segments[s.data[k][2]][0]['recording_id']
        name = str(E[rid].get('newest') or 'older')
        sets[name] += 1; commands[R[rid]['command']] += 1; each.setdefault(name, Counter())[rid] += 1
        tilted[name] += draw.tilted(rid)
print('commands, of 32 a step', {k: round(v / 100, 2) for k, v in commands.most_common()}, '| grasps tilted over 10 degrees', round(sum(tilted.values()) / 100, 2), f"= {sum(tilted.values()) / commands['grasp']:.0%} of the grasps")
print('by set, of 32 a step', {k: round(v / 100, 2) for k, v in sets.most_common()}); print('tilted by set', {k: round(v / 100, 2) for k, v in tilted.most_common() if v})
for name in each:
    print(f'{name}: recordings drawn {len(each[name])}, how often each in 100 steps', sorted(Counter(each[name].values()).items()))
