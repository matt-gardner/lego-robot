"""One folder of links to exactly the chosen round-two recordings, for combine_corrections.py. usage: round2_links.py DEST [SET-OF-05e6eddd...]   (without copies, without what is to be left out)"""
from collections import Counter
import json, os, sys
from pathlib import Path
B, W = Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path(__file__).parent; O = B / 'other-commands'
dest = Path(sys.argv[1]) / 'trajectories'; extra = [O / a for a in sys.argv[2:]]
source = (W / 'final_counts.py').read_text().splitlines(); S = eval(next(l for l in source if l.startswith('S = '))[4:])
out = {(s, x['id']) for s, v in json.loads((B / 'results/round-two/twice-quick2.json').read_text())['leave_out'].items() for x in v}  # The same id may stay in another set.
lists = [('round-2-1322', 'leave-out-of-1322-when-addition-A-is-used.txt'), ('round-2-1322', 'leave-out-of-1322-more-when-addition-A-is-used.txt'), ('round-2-addition-B', 'leave-out-of-addition-B-when-addition-A-is-used.txt')]
if any('addition-A' in e.name for e in extra): out |= {(s, l.split()[0].split('/')[-1]) for s, name in lists for l in (O / name).read_text().splitlines() if l.strip()}
folders = [f.parent for r in [B / 'corrections' / s for s in S] + extra for f in sorted((r / 'trajectories').glob('pile_*/*/trajectory.json'))] + [Path(l.split()[0].replace('/mnt/data/', '/Users/matt/data/dockyard/')) for l in (O / 'round-1/view.txt').read_text().splitlines() if l.strip()]
seen, count, piles = set(), Counter(), set()
for f in folders:
    d = json.loads((f / 'trajectory.json').read_text()); key = d['pile_sha256'], d['motion_sha256'], d['correction']['decision_tick'], json.dumps(d['command'], sort_keys=True)
    if (f.parents[2].name, f.name) in out or key in seen: count['left out'] += 1; continue
    assert d['correction'].get('use') != 'evaluation only', f
    seen.add(key); link = dest / f.parent.name / f.name; link.parent.mkdir(parents=True, exist_ok=True); link.symlink_to(f.resolve()); count[d['command']['phrase']] += 1; piles.add(d['pile_id'])
print(dict(count), 'together', len(seen), 'on', len(piles), 'piles')
