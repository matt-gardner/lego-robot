"""Clean-up of rl-sft-2 asked for by the coordinator (Dec 30 01:10Z). Every file by its full path, listed in deleted-1230.txt. usage: clean_1230.py [go]
Kept: weights 3, 6-mean, 10, 10-mean; state.pt; attempts.jsonl, motion, decisions; the 34 states 21f1f7ff still uses. SERVERS='rl-9-train ...' adds dead servers. A motion of a dead server goes only if the run holds the same bytes."""
import filecmp
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ['LEGO_ROOT'])
O, E, go = ROOT / 'outputs/rl-sft-2', ROOT / 'data/collection-logs/episode-tests', sys.argv[1:] == ['go']
files, kept = [], []
for name in ('weights-3-mean', 'weights-5', 'weights-5-mean', 'weights-6'):
    files += [f for f in sorted((O / name).rglob('*')) if f.is_file()]
files.append(O / 'state-previous.pt')
assert (O / 'state.pt').stat().st_size > 3e9 and all((O / name / 'model.pt').exists() for name in ('weights-3', 'weights-6-mean', 'weights-10', 'weights-10-mean'))
in_use = set((Path(os.environ['LEGO_PLANNER']) / 'work/displaced/keep-states-rl-sft-2.txt').read_text().split())  # 21f1f7ff works with these; everything else both helpers have released.
states = sorted((O / 'attempts/states').glob('*.states'))
assert len(in_use) == 34 and in_use <= {f.stem for f in states}
files += [f for f in states if f.stem not in in_use]
other = {}
for server in os.environ.get('SERVERS', '').split():
    quiet = (time.time() - max(f.stat().st_mtime for f in (E / server).rglob('*'))) / 60  # Ended says the coordinator; nothing written for half an hour agrees.
    print(server, 'last written', round(quiet), 'min ago')
    assert quiet > 30, server
    for f in sorted((E / server).rglob('*')):
        if not f.is_file():
            continue
        if f.parent.name == 'motion':
            own = [o for o in (O / 'attempts/motion' / f.name, ROOT / 'outputs/rl-sft-1/attempts/motion' / f.name) if o.exists()]
            (files if any(filecmp.cmp(f, o, shallow=False) for o in own) else kept).append(f)
        else:
            other[f.parent.name if f.parent != E / server else 'top'] = other.get(f.parent.name if f.parent != E / server else 'top', 0) + f.stat().st_size
size = {}
for f in files:
    part = 'states' if f.suffix == '.states' else 'server motions' if f.parent.name == 'motion' else 'weights and state'
    size[part] = size.get(part, 0) + f.stat().st_size / 1e9
print(len(files), 'files', {k: round(v, 1) for k, v in size.items()}, 'GB | server motions kept, no equal copy', len(kept), '| other server files kept, GB', {k: round(v / 1e9, 2) for k, v in other.items()})
if go:
    with open(Path(__file__).parent / 'deleted-1230.txt', 'a') as log:
        for f in files:
            f.unlink()
            log.write(f'deleted {f}\n')
    for name in ('weights-3-mean', 'weights-5', 'weights-5-mean', 'weights-6'):
        for folder in sorted((p for p in (O / name).rglob('*') if p.is_dir()), reverse=True):
            folder.rmdir()
        (O / name).rmdir()
    print('deleted')
