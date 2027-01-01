"""Piles that must not be used for new training scenes, whatever their size -> /tmp/planner/banned-any-size.txt. skip-further.txt bans all piles under 40 pieces only because they were not wanted there."""
import hashlib
import json
from pathlib import Path

E = Path('/mnt/data/lego-planner-takeover')
O = E / 'other-commands'
read = lambda path: set(Path(path).read_text().split())
size = lambda name: len(json.loads((E / 'data/piles' / name / 'pile.json').read_text())['plan'])
piles = [path.name for path in (E / 'data/piles').glob('pile_*')]
skip = read(E / 'work/displaced/skip-further.txt')
probe = (E / 'results/unused-piles/probe.json').read_text()
banned = read(E / 'work/displaced/test-piles.txt') | read(O / 'short-winner/piles.txt') | set(json.loads((O / 'dagger-7/barred-piles.json').read_text())['barred'])
banned |= {name for name in piles if int(hashlib.sha256(name.encode()).hexdigest(), 16) % 5 == 0 or f'"{name}"' in probe}
banned |= {name for name in skip if (E / 'data/piles' / name).exists() and size(name) >= 40}
banned |= set().union(*(read(E / 'work' / name) for name in ('matt-queue/test-piles.txt', 'sight-sets/EVALUATION-ONLY-piles.txt', 'far-test/piles.txt')))  # Test piles chosen later.
banned |= read(Path(__file__).with_name('banned-any-size.txt'))  # What is banned stays banned: 19 piles of 40 pieces and more (pile_1010 ...) were added by hand.
Path('/tmp/planner/banned-any-size.txt').write_text('\n'.join(sorted(banned)) + '\n')
small = [name for name in piles if size(name) < 40]
print(len(piles), 'piles,', len(banned), 'banned; under 40:', len(small), 'of these allowed', sum(name not in banned for name in small), '; 40 and more allowed', sum(name not in banned for name in piles if name not in set(small)))
