"""State of the replacement pushes; rewrites the lists for the coordinator: replaced, rejected and (once finished) missing."""
import sys
from collections import Counter
sys.path.insert(0, '/tmp/feas')
import numpy as np
import verdicts as v
rows, logs = v.rows(), v.D / 'collection-logs'
name_of = lambda r: '/'.join(r['folder'].split('/')[-2:])
known = v.verdicts(rows)
listed = v.replace_pushes.wanted((logs / 'pushes-open-table-lift.txt').read_text(), 'training')
good = {r['replaces']: r for r in rows if r.get('success') and not known[name_of(r)]['reason']}
rejected = [r for r in rows if r.get('success') and known[name_of(r)]['reason']]
tried = Counter(r['replaces'] for r in rows)
def failure(r):
    if r.get('success'):
        return 'lifted on open table' if 'lift(s)' in known[name_of(r)]['reason'] else known[name_of(r)]['reason']
    if 'error' in r:
        return 'error'
    return 'no plan' if 'outcome' not in r else r['outcome'].get('failure') or ('pinched' if r['outcome'].get('pinched_ticks') else 'missed the goal')
print('attempts', len(rows), '| originals', len(listed), 'tried', len(tried), 'replaced', len(good), 'of the same piece', sum(r['same_piece'] for r in good.values()), '| errors', [r['error'] for r in rows if 'error' in r][:3])
print('attempts that do not count', Counter(failure(r) for r in rows if not (r.get('success') and not known[name_of(r)]['reason'])))
print('other problems than lifts', [(name_of(r), known[name_of(r)]['reason']) for r in rejected if 'lift(s)' not in known[name_of(r)]['reason']])
print('rejected', len(rejected), 'of', len({r['replaces'] for r in rejected}), 'originals; still without a good one', len({r['replaces'] for r in rejected} - set(good)))
print('strokes', Counter(known[name_of(r)]['strokes'] for r in good.values()), 'lifts in clutter', sum(len(known[name_of(r)]['lifts']) for r in good.values()), 'goal error median/90%', np.percentile([r['outcome']['goal_error_mm'] for r in good.values()], [50, 90]).round(1))
(logs / 'push-replacements.txt').write_text('# original -> replacement, confirmed successes without a lift on open table only\n' + ''.join(f"{n} -> {name_of(r)}{'' if r['same_piece'] else ' (another piece)'}\n" for n, r in sorted(good.items())))
(logs / 'push-replacements-rejected.txt').write_text('# Recorded as a replacement, but does not count. Columns: recording, original it was made for, reason\n' + ''.join(f"{name_of(r)} {r['replaces']} {known[name_of(r)]['reason']}\n" for r in rejected))
if '--final' in sys.argv:
    missing = [n for n, _ in listed if n not in good]
    (logs / 'push-replacements-missing.txt').write_text('# Originals without a replacement after all tries, with what happened in the tries\n' + ''.join(f"{n} {', '.join(f'{k} {c}x' for k, c in Counter(failure(r) for r in rows if r['replaces'] == n).items()) or 'not tried'}\n" for n in missing))
    print('missing', len(missing))
