"""Clean-up of Dec 31, 04:1xZ (asked by 262ce8a1): only what is listed here, each by its full path, refused if a program has it open or something links to it. Logged in deleted-1231.txt. usage: clean_1231.py [go]"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

W, L, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
O, C = L / 'outputs', L / 'data/corrections'
KEEP = [O / name for name in ('rl-test-1/state.pt', 'rl-test-1/attempts', 'rl-sft-1/state.pt', 'rl-sft-1/attempts', 'rl-sft-1/weights-10-mean', 'rl-sft-2/attempts', 'night-2/state.pt', 'night-2/weights-1006', 'night-2/weights-1006-mean', 'night-3/state.pt', 'night-3/weights-3280', 'night-3/weights-3280-mean', 'night-3/weights-2400', 'night-3/weights-2100-mean')] + [C / 'round-rl48', C / 'round-rl49']
names = [O / f'night-3/weights-{n}' for n in (2700, 2949, 3000, 3228)] + [O / f'night-3/weights-{n}-mean' for n in (150, 300, 450, 600, 750, 900, 1160, 1200, 1500, 1800, 2099, 2400, 2700, 2949, 3000, 3228)] + [O / 'night-3/state-previous.pt', O / 'byheart-1/weights', O / 'byheart-2/weights']
names = [p for p in names if p.exists() and not p.is_symlink()]
assert not any(k == p or p in k.parents or k in p.parents for k in KEEP for p in names) and all(len(p.parts) > 6 for p in names)
opened = {line[1:] for line in subprocess.run(['lsof', '-Fn', '-u', str(os.getuid())], capture_output=True, text=True).stdout.splitlines() if line.startswith('n/Volumes')}
links = set()
for top in [*(run for run in O.iterdir() if run.is_dir()), C, P / 'other-commands', P / 'results', P / 'work', W]:
    for folder, own, there in os.walk(top):
        for name in own + there:
            f = Path(folder) / name
            if f.is_symlink():
                links.add(os.path.normpath(os.path.join(folder, os.readlink(f)).replace('/mnt/dockyard/lego-robot-data', str(L)).replace('/mnt/data/lego-planner-takeover', str(P))))
print(len(links), 'links,', len(opened), 'open files looked at')
total = 0
for p in names:
    inside = [x for x in links | opened if x == str(p) or x.startswith(f'{p}/')]
    if inside:
        print('LEFT, in use or linked:', p, inside[:2])
        continue
    own = sum(f.lstat().st_blocks * 512 for f in p.rglob('*') if not f.is_dir()) if p.is_dir() else p.stat().st_blocks * 512
    total += own
    print(round(own / 1e9, 2), 'GB', p.relative_to(L))
    if sys.argv[1:] == ['go']:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
        with open(W / 'deleted-1231.txt', 'a') as log:
            log.write(f'deleted {p}\n')
print('in all', round(total / 1e9, 1), 'GB', 'DELETED' if sys.argv[1:] == ['go'] else '(only counted)')
