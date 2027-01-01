"""Beside the play of practice-4 (262ce8a1, Dec 30): when all first tries are over and at least 25 of them failed, no new tries begin; the running ones end. usage: enough_failures.py FOLDER [FAILURES=25]"""
import json
import os
from pathlib import Path
import sys
import time

W = Path(__file__).parent
folder, least = Path(os.environ['LEGO_PLANNER']) / 'other-commands' / sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 25
wanted = {r['name'] for r in json.loads((W / f'ready-{sys.argv[1]}.json').read_text()) if r['number'] == 0}
out = folder / 'attempts'
while not (out / 'CLOSED').exists():
    text = (out / 'attempts.jsonl').read_text() if (out / 'attempts.jsonl').exists() else ''
    first = {r['start']: r['success'] for r in map(json.loads, text[:text.rfind('\n') + 1].splitlines()) if r['number'] == 0 and r['success'] is not None}
    if wanted <= set(first):
        failed = sum(not s for s in first.values())
        print(time.strftime('%T'), 'first tries', len(first), 'failed', failed, flush=True)
        if failed >= least:
            (W / 'rollouts_finish').touch()
            print('ENOUGH: no new tries')
        break
    time.sleep(2)
