"""loop_publish.py ATTEMPT...   Hands over answers of loop plays that a corrected rule now lets through and that were looked at. Same form as loop_worker.publish; leaves out what is published already."""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

L, O = Path('/mnt/data/lego-planner-takeover/loop'), Path('/mnt/data/lego-planner-takeover/other-commands')
plays = {row['attempt']: row for row in map(json.loads, (L / 'plays/attempts.jsonl').read_text().splitlines())}
done = {json.loads(line)['trajectory'] for line in (L / 'answered-held.jsonl').read_text().splitlines()}
for name in sys.argv[1:]:
    works = [work for part in ('.', '1', '2', '1s', '2s') if ((work := O / 'loop-held-work' / name / part) / 'left-out.why.json').exists()]
    checked = ''.join(subprocess.run(['bash', '/tmp/audit/run.sh', '/tmp/audit/loop_one.py', 'check', str(work)], capture_output=True, text=True, check=True).stdout for work in works)
    for answer in map(json.loads, checked.splitlines()):
        if not answer['saved'] or answer['why']:
            continue
        saved = Path(answer['saved'])
        key = f"{answer['pile']}/{saved.name}"
        if key in done:
            continue
        there, partial = L / 'answered/trajectories' / key, L / 'answered/trajectories' / answer['pile'] / f'.{saved.name}.part'
        there.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(saved, partial)
        os.rename(partial, there)
        row = plays[name]
        with open(L / 'answered-held.jsonl', 'a') as file:
            file.write(json.dumps(dict(trajectory=key, command=answer['command'], kind=answer['kind'], source='play', from_attempt=name, made_at=round(time.time()), target=answer['target'], round=row.get('round'), step=row.get('step'))) + '\n')
        print('published', key, answer['kind'])
