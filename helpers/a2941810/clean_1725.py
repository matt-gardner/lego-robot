"""Clean-up of Dec 30, 17:2xZ (asked by 262ce8a1): only what is listed here, each by its full path, refused if a program has it open or something links to it. Logged in deleted-1230.txt. usage: clean_1725.py [go]"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

W, O, P = Path(__file__).parent, Path(os.environ['LEGO_ROOT']) / 'outputs', Path(os.environ['LEGO_PLANNER']) / 'other-commands'
KEEP = {O / 'rl-test-1/state.pt', O / 'rl-sft-1/state.pt', O / 'night-2', O / 'rl-test-1/weights-5', O / 'rl-test-1/weights-5-mean', O / 'rl-test-1/weights-3', O / 'night-1/weights-1500-mean'}
files = [f for n in (1, 2, 3) for f in sorted((P / f'rl-measure-{n}/attempts/states').glob('*.states'))]  # 40 fixed tasks: attempts, motion and decisions stay.
files += [O / name for name in ('night-1/state.pt', 'lessons-1/state.pt', 'rl-sft-2/state.pt', 'rl-test-1/state-previous.pt', 'turn-mix-6/state.pt', 'turn-mix-7/state.pt')]
files += [O / f'turn-mix-6/kept/{n}.pt' for n in ('000500', '001000', '001500', '002000', '002114')] + [O / f'turn-mix-7/kept/{n}.pt' for n in ('000500', '001000', '001500', '002000', '002469')]
folders = [O / name for name in ('rl-test-1/weights-1', 'rl-test-1/weights-1-mean', 'rl-test-1/weights-2', 'rl-test-1/weights-2-mean', 'rl-test-1/weights-4', 'rl-test-1/weights-4-mean', 'rl-test-1/weights-3-mean',
                                 'lessons-1/weights-500', 'rl-sft-1/weights-1', 'rl-sft-2/weights-3', 'mix-dump')]
size = lambda p: sum(f.stat().st_size for f in p.rglob('*') if f.is_file() and not f.is_symlink()) if p.is_dir() else p.stat().st_size
names = [p for p in files + folders if p.exists() and not p.is_symlink()]
assert not KEEP & set(names) and all(len(p.parts) > 6 and (O in p.parents or P in p.parents) for p in names)
opened = {line[1:] for line in subprocess.run(['lsof', '-Fn', '-u', str(os.getuid())], capture_output=True, text=True).stdout.splitlines() if line.startswith('n/Volumes')}
links = {str((Path(folder) / name).resolve()) for run in O.iterdir() if run.is_dir() and not run.name.startswith('scratch') for folder, own, there in os.walk(run) for name in own + there if (Path(folder) / name).is_symlink()}
total = 0
for p in names:
    if any(o == str(p) or o.startswith(f'{p}/') for o in opened) or any(link == str(p) or link.startswith(f'{p}/') for link in links):
        print('LEFT, in use or linked:', p)
        continue
    own = size(p)
    total += own
    if p.suffix != '.states':
        print(round(own / 1e9, 2), 'GB', p.relative_to(O))
    if sys.argv[1:] == ['go']:
        if p == O / 'rl-sft-2/state.pt':  # Which tasks were played: small, read by practice_list.py and rl_test_list.py.
            import torch
            (W / 'rl-sft-2-tasks-used.json').write_text(json.dumps([str(x) for x in torch.load(p, map_location='cpu', weights_only=False, mmap=True)['tasks']['used']]))
        shutil.rmtree(p) if p.is_dir() else p.unlink()
        with open(W / 'deleted-1230.txt', 'a') as log:
            log.write(f'deleted {p}\n')
print('states of the measurements', sum(p.suffix == '.states' for p in names), '| in all', round(total / 1e9, 1), 'GB', 'DELETED' if sys.argv[1:] == ['go'] else '(only counted)')
