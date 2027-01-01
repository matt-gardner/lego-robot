"""pushed.py   Whether everything that runs here is checked in: the scripts of /tmp/audit against helpers/05e6eddd on origin, and every checkout they name (clean, its commit on origin). Exit 1 if not. Run it before anything that goes on for hours.

pushed.py --copy FOLDER   Copies what is needed into FOLDER (helpers/05e6eddd of a worktree), to be committed and pushed."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

A, BRANCH, FOLDER = Path('/tmp/audit'), 'origin/helper/tools-05e6eddd', 'helpers/05e6eddd'
DATA = ['never.txt', 'far-test-piles.txt', 'loop-by-eye.txt']  # Read by the scripts and made by hand.
REPOSITORY = '/workspace/lego-tools'


def git(where, *args):
    return subprocess.run(['git', '-C', str(where), *args], capture_output=True, text=True)


needed = [line.split()[0] for line in subprocess.run([sys.executable, str(A / 'needed.py')], capture_output=True, text=True, check=True).stdout.splitlines() if not line.startswith('MISSING')] + DATA
if '--copy' in sys.argv:
    out = Path(sys.argv[-1])
    out.mkdir(parents=True, exist_ok=True)
    for name in needed:
        shutil.copy2(A / name, out / Path(name).name)
    print(len(needed), 'files copied')
    raise SystemExit
git(REPOSITORY, 'fetch', '-q', 'origin')
bad = [f'{name}: not as pushed' for name in needed if git(REPOSITORY, 'show', f'{BRANCH}:{FOLDER}/{Path(name).name}').stdout != (A / name).read_text()]
checkouts = set(re.findall(r'/workspace/[a-z0-9-]+', ' '.join((A / name).read_text() for name in needed if name not in DATA))) | {'/workspace/lego-nearlist2'}
for where in sorted(checkouts):
    if not Path(where).is_dir():
        bad.append(f'{where}: not there')
        continue
    commit = git(where, 'rev-parse', 'HEAD').stdout.strip()
    if git(where, 'status', '--short').stdout.strip():
        bad.append(f'{where}: changed since its commit')
    if not git(where, 'branch', '-r', '--contains', commit).stdout.strip():
        bad.append(f'{where}: {commit[:8]} is not on origin')
print(len(needed), 'files and', len(checkouts), 'checkouts looked at;', 'all pushed' if not bad else '\n'.join(['NOT PUSHED:', *bad]))
raise SystemExit(bool(bad))
