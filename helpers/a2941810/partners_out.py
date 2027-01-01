"""Of a pair with the same state and two goals, both or none: the partners of originals that 05e6eddd's list leaves out (Dec 30, pushes dragged back between strokes). Read by build_rl.sh. usage: partners_out.py > leave-out-partners.txt"""
import json
import os
from pathlib import Path

P = Path(os.environ['LEGO_PLANNER'])
drop = {line.split()[0].split('/')[-1] for line in (P / 'results/content-audit/drop/pushes-dragged-back.txt').read_text().splitlines() if line.strip()}
for file in sorted([*(P / 'other-commands').glob('two-goals-batch-*/pairs.json'), *(P / 'other-commands').glob('at-piece-batch-*/pairs.json')]):
    rows = json.loads(file.read_text())
    for row in rows if isinstance(rows, list) else rows.values():
        if 'second' in row:
            both = [row[key].split('/')[-1] for key in ('original', 'second')]
            if drop & set(both):
                print(*(row[key] for key, name in zip(('original', 'second'), both) if name not in drop), sep='\n')
