"""Which piles has no lesson used yet, and how many pieces do they have? (coordinator, Dec 31: crowded ones for A, 30 held back for the fresh from-rest measure)
usage: crowded_unused.py [write]      write: results/fresh-crowded-30.txt once"""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import random
import sys

W, P, ROOT = Path(__file__).parent, Path(os.environ['LEGO_PLANNER']), Path(os.environ['LEGO_ROOT'])
sys.path[:0] = [os.environ['CODES'] + '/code-closing/src']
from so101.control_model.rolling_resident import Snapshot

read = lambda f: json.loads(Path(f).read_text())
used, barred = set(), set()
ordinary = Snapshot(ROOT / 'data/sft-audited-20261226').view.report
for name in [ROOT / 'data/sft-audited-20261226', *(ROOT / 'data/corrections' / n / 'sft' for n in ('round-rl50', 'turns-live', 'turns-live-3', 'round-turns-live-3'))]:
    if name.exists():
        report = Snapshot(name).view.report
        used |= {report['segments'][k]['trajectory'].split('/')[0] for k in report['train_segments']}
        print(name.parent.name if name.name == 'sft' else name.name, len(used), 'piles used so far')
for d in P.glob('other-commands/*'):  # Closed or running corrections that no set holds yet.
    if d.name.startswith(('at-piece-', 'elsewhere-', 'rl-', 'crowd-', 'rest-', 'two-goals', 'hover-', 'stretch-')) and 'EVALUATION' not in d.name and not d.name.startswith('rl-starts'):
        for top in (d / 'before-lift/trajectories', d / 'trajectories'):
            used |= {f.name for f in top.glob('pile_*')} if top.exists() else set()
barred |= {ordinary['segments'][k]['trajectory'].split('/')[0] for k in ordinary['validation_segments']} | set(ordinary['validation_piles'])
barred |= set(read(P / 'results/turn-data/guard-piles-short-60.json')['piles']) | set(read(P / 'results/unused-piles/probe.json')) | set(read(P / 'results/unused-piles/reserved-without-recordings.json'))
barred |= {json.loads(line)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for line in open(f)} | set(read(W / 'barred-piles.json')['barred'])
for pattern in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*', 'corrections/*/*EVALUATION-ONLY*', 'other-commands/*/*EVALUATION-ONLY*'):
    barred |= {f.name for f in P.glob(pattern + '/trajectories/pile_*')} | {f.name for f in P.glob(pattern + '/data/trajectories/pile_*')}
reserved = {r['pile_sha256'] for r in ordinary['reserved_entries']}
barred |= set((P / 'results/reserved-not-to-be-used.txt').read_text().split())  # Reserved by their sha, missing in barred-piles.json until Dec 31 16:44Z.
ask_only = lambda pile: int(hashlib.sha256(pile.encode()).hexdigest(), 16) % 5 == 0
training = set((P / 'results/training-piles-never-used.txt').read_text().split())
panel = set((P / 'results/panel-piles-never-taught.txt').read_text().split())
tasks = {row['trajectory'].split('/')[0] for n in ('loop-1', 'loop-2') for row in read(P / f'other-commands/{n}/STARTS.json')}
pieces, shown = {}, 0
for f in sorted((ROOT / 'data/piles').glob('pile_*/pile.json')):
    doc = read(f)
    if not shown:
        shown = print('pile.json holds', {k: type(v).__name__ for k, v in doc.items()}) or 1
    parts = next(doc[k] for k in ('final_poses_xyzwxyz',) if isinstance(doc.get(k), list))
    pieces[f.parent.name] = len(parts)
size = lambda some: dict(Counter('80+' if pieces[p] >= 80 else '40-79' if pieces[p] >= 40 else 'under 40' for p in some if p in pieces))
free = {p for p in pieces if p not in used and p not in barred}
print('piles', len(pieces), size(pieces), '| barred', len(barred & pieces.keys()), '| used by a lesson', len(used))
print('neither used nor barred', len(free), size(free), '| ask-only', size(p for p in free if ask_only(p)), '| for training', size(p for p in free if not ask_only(p)))
print('list of 246', len(training), size(training), '| already used', len(training & used), '| barred', len(training & barred), '| for training but not on the list', size(p for p in free - training if not ask_only(p)))
print('panel of 52', size(panel), '| used', len(panel & used), 'barred', len(panel & barred))
crowded = sorted(p for p in free if not ask_only(p) and pieces[p] >= 40)
print('CROWDED, never used, for training:', len(crowded), '| of them tasks of loop-1/2', len(set(crowded) & tasks), '| used already:', size(p for p in used - barred if p in pieces))
if sys.argv[1:] == ['write']:
    target = P / 'results/fresh-crowded-30.txt'
    assert not target.exists(), 'fixed already'
    from_ask = sorted(p for p in free if ask_only(p) and pieces[p] >= 40)
    chosen = random.Random(20261231).sample(from_ask, min(30, len(from_ask)))
    target.write_text(''.join(f'{p}\n' for p in sorted(chosen)))
    print('held back', len(chosen), 'of', len(from_ask), 'ask-only crowded ones;', size(chosen))
