"""The marked list of held-up answers: only those that audit and label agree on, with what the coordinator asked. usage: held_list.py REPORT.json OUT.json"""
from collections import Counter
import json
from pathlib import Path
import sys

E = Path('/mnt/data/lego-planner-takeover')
held = [row for row in json.loads(Path(sys.argv[1]).read_text())['held'] if 'left' not in row]
marked = [row for row in held if row['made'].endswith('held up')]
print(len(held), 'asked,', len(marked), 'of them marked held up')
for name in sorted({row['on'] for row in marked}):
    some = [row for row in marked if row['on'] == name]
    print(f'  {name}: {len(some)}, solved {sum(row["success"] for row in some)}, passed {sum(row["used"] for row in some)}')
print('  not solved:', Counter(row['why'].split('{')[0][:40] for row in marked if not row['success']).most_common())
print('  solved', sum(row['success'] for row in marked), ', solved but not usable:', Counter(tuple(row['named'] or ['no recording']) for row in marked if row['success'] and not row['used']).most_common())
rows = []
for row in marked:
    if row['used']:
        audited = next(one for one in map(json.loads, (E / f"results/dagger-{row['round']}-held-only/rows.jsonl").read_text().splitlines()) if one['id'] == row['recording'])
        assert not audited['named']
        rows.append(dict(id=row['recording'], sha256=audited['sha256'], folder=audited['folder'], kind='held up', touches=row['on'], made=row['made'], side_mm=audited['start_side'], turn_deg=audited['start_turn'],
                         **{key: row[key] for key in ('most_up_mm', 'level_mm', 'closes_s')}))
near = [row for row in rows if row['side_mm'] < 8.5 and row['turn_deg'] < 5]
print(len(rows), 'in the list;', len(near), 'of them stand within 8.5 mm and 5 degrees of their grasp; most up', sorted(row['most_up_mm'] for row in near))
barred = set(json.loads((E / 'other-commands/dagger-7/barred-piles.json').read_text())['barred'])
guard = set((E / 'other-commands/short-winner/piles.txt').read_text().split())
print('guard piles', [row['id'] for row in rows if row['id'].split('-')[0] in guard], '; barred', [row['id'] for row in rows if row['id'].split('-')[0] in barred])
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
