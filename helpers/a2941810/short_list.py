"""The fixed short play every new model has to pass before the 106 or the 148: the first 60 whole grasps of dagger-4's list that are ready on sft-heaps-11 (training piles, never a score, never corrected or trained on).
Written once; for another model only copied, so that starts, numbers, seeds and order stay the same. usage: short_list.py FOLDER"""
import json
import os
from pathlib import Path
import sys

P, fixed = Path(os.environ['LEGO_PLANNER']) / 'other-commands', Path(__file__).with_name('short-60.json')
if not fixed.exists():
    ready = json.loads(Path('servers/sft-heaps-11/starts.json').read_text())
    rows = [r for r in json.loads((P / 'dagger-4/STARTS.json').read_text()) if r['command'] == 'grasp' and r['test_kind'] == 'whole' and ready.get(r['name']) == 'ready'][:60]
    assert len(rows) == 60 and all(r['use'] == 'training' for r in rows)
    fixed.write_text(json.dumps(rows))
folder = P / sys.argv[1]
folder.mkdir(exist_ok=False)
(folder / 'STARTS.json').write_text(fixed.read_text())
print(folder, len(json.loads(fixed.read_text())))
