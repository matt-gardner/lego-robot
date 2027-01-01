"""lift_told.py FILE   What ``lift_replay.py`` found, counted: kept and changed verdicts, and each changed one in a line."""
import json
import sys
from collections import Counter

rows = [json.loads(line) for line in open(sys.argv[1])]
print(len(rows), 'plays; errors:', [(r['attempt'], r['error']) for r in rows if 'error' in r])
rows = [r for r in rows if 'error' not in r]
print('not bit for bit:', [(r['attempt'], r['joints_off_rad']) for r in rows if r['joints_off_rad']])
for (why, old, new), count in sorted(Counter((r['why'], r['old'], r['new']) for r in rows).items()):
    print(f'{count:3}  {why}: {"done" if old else "failed"} -> {"done" if new else "failed"}')
print('furthest:', Counter(' -> '.join(r['furthest']) for r in rows if r['furthest'][0] != r['furthest'][1]))
print('SUCCESS LOST:', [r['attempt'] for r in rows if r['old'] and not r['new']])
for r in rows:
    if r['old'] != r['new'] or r['why'] == 'missed lift' or abs(r['old_lift_mm'] - r['new_lift_mm']) > 1:
        first = r['first_lift'] or {}
        print(r['attempt'], r['why'], '|', r['old'], '->', r['new'], '| lift mm', round(r['old_lift_mm'], 1), '->', round(r['new_lift_mm'], 1), '| lay over start', r['lay_over_start_mm'], '| lifted frames', r['lifted_frames'], 'first at s', round(first.get('s', 0), 1),
              'over start', round(first.get('over_start_mm', 0), 1), 'links', r['links_while_lifted'], 'share', r['most_share_while_lifted'], '| off goal', r['final_goal_error_mm'] and round(r['final_goal_error_mm'], 1))
print('carriers us', round(sum(r['carriers_us'] for r in rows) / len(rows)), 'of tick us', round(sum(r['tick_us'] for r in rows) / len(rows)))
