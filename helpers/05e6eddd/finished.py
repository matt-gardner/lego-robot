"""finished.py   Top folders of other-commands that nothing found here reads any more: not in the trainer's draw list, no link from outside, no path in a list of tasks, starts, tests, plays or tools. Only reads.

Writes ret/finished.json. A folder that links INTO others is fine to lose; one that is linked FROM outside stays.
"""
import json
import os
import re
from collections import defaultdict
from pathlib import Path

B = Path('/mnt/data/lego-planner-takeover')
O, A = B / 'other-commands', Path('/tmp/audit')
LIVE = Path('/mnt/dockyard/lego-robot-data')
size = {line.split('\t')[1].split('/')[-1]: int(line.split('\t')[0]) for line in (A / 'ret/du-oc.txt').read_text().splitlines()}
why = defaultdict(set)
drawn = (B / 'results/draw-reads-0101.tsv').read_text()
for name in re.findall(r'other-commands/([\w.-]+)', drawn):
    why[name].add('draw list')
for line in (A / 'ret/who-uses.txt').read_text().splitlines():
    if ' MB ' in line and not line.endswith('NOBODY'):
        name, by = line.split(' MB ')[1].split(' | ')[0].split('/')[0], line.split(' | ', 2)[2]
        outside = [x for x in re.findall(r"'([^']+)'", by) if not x.startswith(f'other-commands/{name}/') and x != f'other-commands/{name}']
        if outside:
            why[name].add('linked from ' + ', '.join(sorted({'/'.join(x.split('/')[:2]) for x in outside})[:3]))
names = sorted(size, key=len, reverse=True)
word = re.compile(r'(?<![\w.-])(' + '|'.join(map(re.escape, names)) + r')(?![\w-])')


def told(path, label, most=40_000_000):
    try:
        if path.is_symlink() or path.stat().st_size > most:
            return
        for name in set(word.findall(path.read_text(errors='ignore'))):
            why[name].add(label)
    except OSError:
        pass


for path in [*(B / 'loop').glob('*'), *(B / 'loop/tasks').glob('*'), *(B / 'loop/plays').glob('*.json*')]:
    if path.is_file():
        told(path, f'loop/{path.name}' if path.suffix != '.json' or 'tasks' not in path.parts else 'loop tasks', 400_000_000)
for folder in ('work/far-test', 'work/matt-queue', 'work/loop-worker', 'work/sight-sets', 'work/held-sets.json', 'work/panel-EVALUATION-ONLY'):
    top = B / folder
    for path in [top] if top.is_file() else [p for p in top.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.txt', '.py', '.sh', '.tsv')]:
        told(path, folder)
for path in (B / 'work').glob('*'):
    if path.is_file() and path.suffix in ('.json', '.jsonl', '.txt', '.sh', '.py'):
        told(path, f'work/{path.name}')
for path in O.glob('rl-starts*/*.json'):
    told(path, f'{path.parent.name}/{path.name}')
for path in O.glob('*/*.sh'):
    told(path, str(path.relative_to(O)))
for path in LIVE.glob('data/**/*.txt') if (LIVE / 'data/corrections').exists() else ():
    if len(path.relative_to(LIVE).parts) < 5:
        told(path, 'live data lists')
for path in [*A.glob('*.py'), *A.glob('*.sh')]:
    told(path, f'tool {path.name}')
for top in ('lego-loop8', 'lego-goalturn', 'lego-loop5', 'lego-liftmain'):
    for path in [*Path('/workspace', top, 'scripts').glob('*'), *Path('/workspace', top, 'src/so101').glob('*.py')]:
        if path.is_file():
            told(path, f'code {top}')
rows = [dict(name=name, mb=size[name], why=sorted(why.get(name, ()))) for name in size]
(A / 'ret/finished.json').write_text(json.dumps(rows, indent=1))
free = [r for r in rows if not r['why']]
print(len(rows), 'folders', round(sum(size.values()) / 1024, 1), 'GB; nothing reads', len(free), round(sum(r['mb'] for r in free) / 1024, 1), 'GB')
for r in free:
    print(f"{r['mb']:6d} {r['name']}")
print('ONLY TOOLS NAME THEM:')
for r in rows:
    if r['why'] and all(x.startswith('tool') for x in r['why']):
        print(f"{r['mb']:6d} {r['name']} {r['why'][:5]}")
print('KEPT, over 300 MB:')
for r in rows:
    if r['mb'] > 300 and r['why'] and not all(x.startswith('tool') for x in r['why']):
        print(f"{r['mb']:6d} {r['name']} {[x for x in r['why'] if not x.startswith('tool')][:4]}")
