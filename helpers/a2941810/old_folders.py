"""Before anything old is deleted (262ce8a1, Jan 1 01:10Z): size of each candidate, links from outside that point into it, and files that name it. Reads only. usage: old_folders.py"""
import os
from pathlib import Path
import re
import subprocess

R, W, P = Path(os.environ['LEGO_ROOT']), Path(__file__).parent, Path(os.environ['LEGO_PLANNER'])
O, E = R / 'outputs', R / 'data/collection-logs/episode-tests'
patterns = ('rl-test-1', 'lessons-1', 'rl-sft-1', 'dagger-*', 'look-first-*', 'clean-corrections*', 'mix-dump*', 'turn-4*', 'place-endings*', 'seen-exact*', 'turn-mix-5*')
found = [f for p in patterns for f in sorted(O.glob(p))] + [f for p in ('rl-13-train', 'sft-eval-*', 'sft-heaps-18', 'rl-18-rt') for f in sorted(E.glob(p))] + [O / 'c-1' / n for n in ('weights-150', 'weights-300', 'weights-450', 'weights-150-mean', 'weights-300-mean', 'weights-450-mean', 'state-previous.pt')]
found = [f for f in found if f.exists()]
links = []  # Everything that is a link under outputs, corrections, planner (two levels of trajectories are links by the thousand: only distinct targets' beginnings).
for base in (O, R / 'data/corrections', E, P / 'other-commands', P / 'corrections', W):
    out = subprocess.run(['find', str(base), '-maxdepth', '5', '-type', 'l', '-print0'], capture_output=True).stdout.split(b'\0')
    for name in filter(None, out):
        try:
            links.append((name.decode(), os.path.realpath(name.decode())))
        except OSError:
            pass
print(len(links), 'links looked at')
texts = {f: f.read_text(errors='ignore') for f in [*W.glob('*.sh'), *W.glob('*.py'), *W.glob('*.md')] if f.stat().st_size < 400_000}
texts.update({f: f.read_text(errors='ignore') for f in O.glob('*/prepared.json')} | {f: f.read_text(errors='ignore') for f in O.glob('*/*/metadata.json')} | {f: f.read_text(errors='ignore') for f in O.glob('*/metadata.json')})
total = 0
for f in found:
    size = int(subprocess.run(['du', '-sk', str(f)], capture_output=True, text=True).stdout.split()[0]) / 1e6
    total += size
    real = os.path.realpath(f)
    into = [a for a, b in links if (b == real or b.startswith(real + '/')) and not a.startswith(str(f))]
    hard = subprocess.run(['find', str(f), '-type', 'f', '-links', '+1', '-size', '+10M'], capture_output=True, text=True).stdout.split('\n')
    word = f'{f.parent.name}/{f.name}' if f.parent.name == 'c-1' else f.name
    named = sorted({t.name if t.parent == W else str(t.relative_to(O)) for t, s in texts.items() if re.search(r'(?<![\w-])' + re.escape(word) + r'(?![\w-])', s)})
    used = subprocess.run(['lsof', '+D', str(f)], capture_output=True, text=True).stdout.count('\n') if f.is_dir() and size < 30 else 0
    print(f'{size:6.1f} GB {f.relative_to(R)} | links into it {len(into)} {into[:2]} | big files with a second name {len([h for h in hard if h])} | open {used} | named in {named[:9]}{" ..." if len(named) > 9 else ""}')
print('together', round(total, 1), 'GB')
