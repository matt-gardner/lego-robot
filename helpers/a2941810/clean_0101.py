"""Old weights and exchange folders go (262ce8a1, Jan 1 01:10Z). Each by its full path; of runs only files over 50 MB, so that what the dashboard reads stays. usage: clean_0101.py list | delete"""
import os
from pathlib import Path
import shutil
import sys

R = Path('/Volumes/App Storage/lego-robot/data')
RUNS = ('lessons-1', 'dagger-1', 'dagger-2', 'dagger-3', 'look-first-and-clean', 'look-first-and-stay', 'clean-corrections', 'mix-dump', 'turn-4', 'place-endings', 'seen-exact-data-of-g', 'turn-mix-5')
C1 = ('weights-150', 'weights-300', 'weights-450', 'weights-150-mean', 'weights-300-mean', 'weights-450-mean')
SERVERS = ('rl-13-train', 'sft-heaps-18', 'rl-18-rt', *(f'sft-eval-{k}' for k in range(1, 30)))
KEEP = ('averaged', 'EVALUATION-ONLY')
do, freed = sys.argv[1] == 'delete', 0
assert (R / 'outputs/c-1/weights-492-mean/model.pt').exists() and (R / 'outputs/c-1/state.pt').exists()


def gone(path):
    global freed
    size = path.stat().st_size if path.is_file() else sum(f.lstat().st_size for f in path.rglob('*') if not f.is_dir())
    freed += size
    print(f'{size / 1e9:6.2f} GB {path}', flush=True)
    if do:
        path.unlink() if path.is_file() else shutil.rmtree(path)


for run in RUNS:
    for f in sorted((R / 'outputs' / run).rglob('*')):
        if f.is_file() and not f.is_symlink() and f.stat().st_size > 50e6:
            if any(word in str(f) for word in KEEP):
                print('KEPT', f)
                continue
            gone(f)
for name in C1:
    if (R / 'outputs/c-1' / name).is_dir():
        gone(R / 'outputs/c-1' / name)
if (R / 'outputs/c-1/state-previous.pt').is_file():
    gone(R / 'outputs/c-1/state-previous.pt')
for name in SERVERS:
    folder = R / 'data/collection-logs/episode-tests' / name
    if folder.is_dir() and not folder.is_symlink():
        gone(folder)
print('DELETED' if do else 'WOULD GO', round(freed / 1e9, 1), 'GB')
