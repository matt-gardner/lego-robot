"""usage: work_close.py NAME MOST_A_PILE WORK [WORK...]   Closes the audited and shown answers of held_states.py / play_places.py folders other-commands/WORK as other-commands/NAME:
trajectories (links), use.txt, kinds.json (what the state is), groups.json (answers from one state), report.txt and, last, CLOSED. MOST_A_PILE 0: no limit.
Needs WORK/audit/left-out.txt (held_as_states.py, rl_sheets2.sh audit N) and /tmp/sheets-WORK-audit/shown.txt; what is not shown is left out and counted. By eye: /tmp/audit/loop-by-eye.txt."""
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

B, A = Path('/mnt/data/lego-planner-takeover'), Path('/tmp/audit')
O, name, most = B / 'other-commands', sys.argv[1], int(sys.argv[2])
out = O / name
names = lambda text: set(re.findall(r'pile_\d+', text))
never = __import__('barred_piles').never()
eye = dict(line.split(' ', 1) for line in (A / 'loop-by-eye.txt').read_text().splitlines() if line)
if out.exists():
    raise SystemExit(f'{out} is there already')
use, kinds, groups, count, piles, asked = [], {}, defaultdict(list), Counter(), Counter(), Counter()
given = {key for earlier in os.environ.get('AFTER', '').split() for key in (O / earlier / 'use.txt').read_text().split()}  # Answers of earlier sets: left out, but they fill their piles.
piles.update(key.split('/')[0] for key in given)
for work in sys.argv[3:]:
    left, shown = set((O / work / 'audit/left-out.txt').read_text().split()), set(Path(f'/tmp/sheets-{work}-audit/shown.txt').read_text().split())
    rows = [row for path in sorted((O / work / 'states').glob('*.json')) for row in json.loads(path.read_text())['rows']]
    for i in np.random.default_rng(1).permutation(len(rows)):  # Which ones a full pile keeps is chance.
        row = rows[i]
        asked[row['result'][:60]] += 1
        if 'saved' not in row:
            continue
        saved = Path(row['saved'])
        pile = saved.parent.name
        why = 'by the audit' if saved.name in left else 'a pile that is never taught' if pile in never else 'by eye' if saved.name in eye else 'not shown' if saved.name not in shown else 'given before' if f'{pile}/{saved.name}' in given else 'its pile is full' if most and piles[pile] >= most else None
        if why:
            count['left out ' + why] += 1
            continue
        doc = json.loads((saved / 'trajectory.json').read_text())
        assert doc['success'] and pile == doc['pile_id'] and pile not in never and int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 and not doc['correction'].get('use'), saved
        piles[pile] += 1
        use.append((f'{pile}/{saved.name}', saved))
        kinds[doc['recording_id']] = doc['correction']['made']
        groups[doc['correction']['same_state']['id']].append(f'{pile}/{saved.name}')
        count[doc['correction']['made']] += 1
for key, saved in use:
    there = out / 'trajectories' / key
    there.parent.mkdir(parents=True, exist_ok=True)
    there.symlink_to(os.path.relpath(saved, there.parent))
for link in ('piles', 'robot'):
    (out / link).symlink_to(os.path.relpath(B / 'data' / link, out))
report = f'{len(use)} whole answers from {len(groups)} states on {len({key.split("/")[0] for key, _ in use})} piles; ' + ', '.join(f'{key}: {n}' for key, n in sorted(count.items())) + f'\nasked: {dict(asked)}'
(out / 'kinds.json').write_text(json.dumps(kinds, indent=1))
(out / 'groups.json').write_text(json.dumps(groups, indent=1))
(out / 'use.txt').write_text(''.join(f'{key}\n' for key, _ in sorted(use)))
(out / 'report.txt').write_text(report + '\n')
(out / 'CLOSED').write_text('')
print(out, report)
