"""fell_merge.py WORK OUT   The single answers of fell.sh (other-commands/WORK/ATTEMPT/states) as one folder other-commands/OUT in the form that look_all.sh, work_close.py and mass_publish.py read. May be run again as more come."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

O = Path('/mnt/data/lego-planner-takeover/other-commands')
work, out, count = O / sys.argv[1], O / sys.argv[2], Counter()
(out / 'states').mkdir(parents=True, exist_ok=True)
for folder in sorted(work.iterdir()):
    for path in (folder / 'states').glob('*.json') if (folder / 'states').exists() else ():
        rows = []
        for state in json.loads(path.read_text())['states']:
            for row in state['rows']:
                if row.get('saved'):
                    saved = Path(row['saved'])
                    link = out / 'trajectories' / saved.parent.name / saved.name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.exists():
                        link.symlink_to(os.path.relpath(saved, link.parent))
                    rows.append(dict(saved=str(link), result='saved', held='fell on the way'))
                else:
                    rows.append(dict(result='not answered: ' + str(row.get('why') or row.get('left_out'))[:120], held='fell on the way'))
                count[rows[-1]['result']] += 1
        for row in rows:
            row['id'] = folder.name
        (out / 'states' / f'{folder.name}.json').write_text(json.dumps(dict(rows=rows)))
print(dict(count))
