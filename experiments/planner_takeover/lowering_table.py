"""What a folder of --lowering holds. usage: lowering_table.py OUT [OUT ...]"""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

for out in map(Path, sys.argv[1:]):
    files = [json.loads(path.read_text()) for path in sorted((out / 'states').glob('*.json'))]
    states = [state for file in files for state in file['states']]
    rows = [row for state in states for row in state['rows']]
    saved = [row for row in rows if row.get('saved')]
    print(f'{out.name}: {len(files)} files, errors {Counter(str(file["error"])[:70] for file in files if file.get("error")).most_common(6)}')
    print(f'  {len(states)} states on {len({state["recording"].split("/")[0] for state in states})} piles, {sum(any(r.get("saved") for r in state["rows"]) for state in states)} with an answer, {sum(sum(bool(r.get("saved")) for r in state["rows"]) > 1 for state in states)} with two or more; not held {sum(not state["lifted"] for state in states)}')
    print(f'  {len(rows)} asked, {sum(row["success"] for row in rows)} worked, {len(saved)} saved; own {sum(row["differs"] == "own" for row in saved)}')
    print('  not saved:', Counter((row.get('left_out') or str(row['why']))[:75] for row in rows if not row.get('saved')).most_common(9))
    off = np.array([(row['from_goal_mm']['out'], row['from_goal_mm']['side'], row['from_goal_mm']['up']) for row in saved]).reshape(-1, 3)
    if len(off):
        far, angle = np.hypot(off[:, 0], off[:, 1]), np.degrees(np.arctan2(off[:, 1], off[:, 0])) % 360
        away = far >= 3
        print('  piece off its goal mm, 10/50/90%', np.percentile(far, [10, 50, 90]).round(1).tolist(), '; height', np.percentile(off[:, 2], [10, 50, 90]).round(1).tolist())
        print('  directions (45 degrees each, first is outward):', np.bincount(((angle[away] + 22.5) // 45 % 8).astype(int), minlength=8).tolist(), 'and', int((~away).sum()), 'under 3 mm')
