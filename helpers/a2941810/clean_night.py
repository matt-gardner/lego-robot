"""Clean-up asked for by the coordinator (Dec 30 04:08Z). Every file by its full path, listed in deleted-1230.txt. usage: clean_night.py motions|states|night [go]
motions: of the ended servers rl-9 to rl-12, only where a run holds the same bytes.  states: of practice-1, all but those 21f1f7ff works with.  night: raw weights of night-1 with a mean beside them, and all saves but the last three (means stay)."""
import filecmp
import os
from pathlib import Path
import sys
import time

ROOT, P = Path(os.environ['LEGO_ROOT']), Path(os.environ['LEGO_PLANNER'])
E, what, go = ROOT / 'data/collection-logs/episode-tests', sys.argv[1], sys.argv[2:] == ['go']
files, kept = [], []
if what == 'motions':
    homes = [ROOT / 'outputs/rl-sft-2/attempts/motion', ROOT / 'outputs/rl-sft-1/attempts/motion', P / 'other-commands/practice-1/attempts/motion']
    for server in ('rl-9-train', 'rl-10-train', 'rl-11-train', 'rl-12-train'):
        quiet = (time.time() - max(f.stat().st_mtime for f in (E / server).rglob('*'))) / 60
        assert quiet > 30, (server, quiet)
        for f in sorted((E / server / 'motion').glob('*')):
            same = f.is_file() and any((home / f.name).exists() and filecmp.cmp(f, home / f.name, shallow=False) for home in homes)
            (files if same else kept).append(f)
elif what == 'states':
    in_use = set((P / 'work/displaced/keep-states-practice-1.txt').read_text().split())
    found = sorted((P / 'other-commands/practice-1/attempts/states').glob('*.states'))
    assert in_use and in_use <= {f.stem for f in found}
    files, kept = [f for f in found if f.stem not in in_use], [f for f in found if f.stem in in_use]
elif what == 'night':
    O = ROOT / 'outputs/night-1'
    raw = sorted((d for d in O.glob('weights-*') if not d.name.endswith('-mean')), key=lambda d: int(d.name.split('-')[1]))
    for d in raw[:-1]:  # The newest raw one stays; state.pt holds the raw weights too.
        if (O / f'{d.name}-mean/model.pt').exists():
            files += sorted(f for f in d.rglob('*') if f.is_file())
print(what, len(files), 'files,', round(sum(f.stat().st_size for f in files) / 1e9, 1), 'GB | kept', len(kept), round(sum(f.stat().st_size for f in kept if f.is_file()) / 1e9, 1), 'GB')
if go:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    print('deleted')
