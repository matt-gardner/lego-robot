"""Old staged sets round-rl1 to round-rl37 (and their -new-part): deleted if nothing that stays links into them. usage: clean_sets.py [go]"""
from collections import Counter
import os
from pathlib import Path
import re
import shutil
import sys

W, C = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'data/corrections'
old = [C / f'round-rl{n}{part}' for n in range(1, 38) for part in ('', '-new-part')]
old = [p for p in old if p.is_dir() and not p.is_symlink()]
names, into, seen = {p.name for p in old}, Counter(), Counter()


def links(folder, depth=0):
    with os.scandir(folder) as entries:
        for e in entries:
            if e.is_symlink():
                yield os.readlink(e.path)
            elif e.is_dir(follow_symlinks=False) and e.name not in ('revisions', 'indexes') and depth < 5:
                yield from links(e.path, depth + 1)


for kept in sorted(C.iterdir()):
    if kept.name in names or not kept.is_dir():
        continue
    for target in links(kept):
        found = re.search(r'corrections/([^/]+)', target)
        seen[kept.name] += 1
        if any(f'/{name}/' in target or target.startswith(f'../{name}/') or f'/{name}' == target[-len(name) - 1:] for name in ([found.group(1)] if found else names)) and (not found or found.group(1) in names):
            into[found.group(1) if found else target] += 1
print('links looked at in', len(seen), 'sets that stay:', sum(seen.values()), '| into the old ones:', dict(into))
print('rl39 links to', links and Counter(re.sub(r'(.*?/(?:corrections|other-commands|trajectories))/.*', r'\1', t) for t in links(C / 'round-rl39')).most_common(5))
free = [p for p in old if p.name not in into]
words = ' '.join(f.read_text(errors='ignore') for f in list(W.glob('*.sh')) + list(W.glob('*.py')) if f.name != Path(__file__).name)
print('named in my scripts:', sorted(p.name for p in free if re.search(rf'\b{p.name}\b(?!-)', words)))
print(len(free), 'folders free')
if sys.argv[1:] == ['go']:
    for p in free:
        assert p.parent == C and re.fullmatch(r'round-rl([1-9]|[12]\d|3[0-7])(-new-part)?', p.name)
        shutil.rmtree(p)  # Links inside are only unlinked, what they lead to stays.
        with open(W / 'deleted-1230.txt', 'a') as log:
            log.write(f'deleted {p}\n')
    print('DELETED')
