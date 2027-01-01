"""Prints courses second by second for labelling. usage: course_print.py FOLDER push|place failed|won [START ...]
off = piece to goal mm; hand = hand to piece mm; hi = hand over the table mm; v = hand mm/s; c = newtons on the piece (. none), T on the table, O on others; plan = what the plan wants in 1.7 s: along the goal's way / up / hand to piece then."""
import json
from pathlib import Path
import sys

rows = json.loads((Path(__file__).parent / f'{sys.argv[1]}-courses.json').read_text())
rows = [c for c in rows if c['command'] == sys.argv[2] and c['success'] == (sys.argv[3] == 'won') and (len(sys.argv) < 5 or c['start'].split('_')[0] in sys.argv[4:])]
for c in sorted(rows, key=lambda c: c['off'][-1]):
    print(f"== {c['start']} need {c['need_mm']:.0f} | {c['pieces']} pieces | half sizes {c['half_mm']} | {c['failure']}, {c['furthest']} | limit {c['limit_s']:.0f} s, ran {c['t'][-1]:.0f} | off by the check {c['progress'].get('final_goal_error_mm', -1):.1f}, best {c['progress'].get('best_goal_error_mm', -1):.1f}")
    step = 10 if c['t'][-1] < 26 else 15
    first = next((i for i, a in enumerate(c['away']) if a < 60), 0)
    for i in range(max(0, first - step), len(c['t']), step):
        near = min(c['plans'], key=lambda p: abs(p['t'] - c['t'][i]))
        part = slice(max(0, i - step // 2), i + step // 2)
        own, table, other = max(c['own'][part]), max(c['table'][part]), max(c['other'][part])
        print(f"  {c['t'][i]:5.1f}s off {c['off'][i]:5.0f} (along {c['along'][i]:4.0f} side {c['aside'][i]:4.0f}) hand {c['away'][i]:3.0f} behind {c['behind'][i]:4.0f} hi {c['high'][i]:3.0f} v {c['speed'][i]:3.0f} jaw {c['jaw'][i]:3.0f} c {own if own >= 0 else '.'} T {table} O {other} tip {c['tip'][i]:.0f} lift {c['lift'][i]:.0f} | plan {near['toward_goal']:4.0f} / {near['aside']:4.0f} / up {near['up']:4.0f} / hand {near['piece_then']:3.0f}")
