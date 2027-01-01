"""matt_done.py SET...   Writes work/matt-queue/ID.place.json for the jobs marked "test" that have none: nothing from the play, and the like cases on other piles that the loop really has (answered-held.jsonl) of these closed sets."""
import json
import os
import sys
import time
from pathlib import Path

B = Path('/mnt/data/lego-planner-takeover')
Q, L = B / 'work/matt-queue', B / 'loop'
out = {row['trajectory'] for path in L.glob('withdrawn*.jsonl') for row in map(json.loads, path.read_text().splitlines()) if row.get('trajectory')}
rows = [row for row in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()) if row.get('set') in sys.argv[1:] and row['trajectory'] not in out]
for path in sorted(Q.glob('20*.json')):
    if path.name.count('.') > 1 or path.with_suffix('.place.json').exists():
        continue
    job = json.loads(path.read_text())
    if job.get('use') != 'test':  # A play that is taught: what was answered of it is in the set elsewhere-place-loop-matt-<end of its name>.
        own = [row for row in map(json.loads, (L / 'answered-held.jsonl').read_text().splitlines()) if row.get('set') == f'elsewhere-place-loop-matt-{path.stem[-4:]}']
        if not own:
            print(path.name, 'left: nothing of it is answered yet')
            continue
        path.with_suffix('.place.json').write_text(json.dumps(dict(
            play=path.stem, use=job['use'], at=time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime()), answers_from_the_play=[row['trajectory'] for row in own], like_cases=[row['trajectory'] for row in rows], kinds_made=sorted({row['kind'] for row in rows})), indent=1))
        print(path.name, len(own), 'from the play,', len(rows), 'like cases')
        continue
    assert not any(row['trajectory'].startswith(job['pile'] + '/') for row in rows)
    path.with_suffix('.place.json').write_text(json.dumps(dict(
        play=path.stem, use='test', at=time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime()), answers_from_the_play=[], like_cases=[row['trajectory'] for row in rows], kinds_made=sorted({row['kind'] for row in rows}),
        note=os.environ.get('NOTE') or 'The same like cases for all of these plays: whole places from rest on an open table, robot anywhere, goal or piece 26 to 33 cm out, on other piles. The kinds before the lift are in ID.grasp.json.'), indent=1))
    print(path.stem, len(rows), 'like cases')
