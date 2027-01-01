"""The set for round three: round two's corrections without the answers to be left out, plus the newest sets, by links; with its own leak check. Copies and changes nothing.

usage: assemble3.py DEST NEWEST-SET...      DEST is a new name below data/corrections; sets as paths below the planner's folder"""
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path[:0] = ['/Users/matt/lego-robot-turned/src', '/Users/matt/lego-robot-turned/scripts']
from combine_corrections import choose
from so101.corrections import open_main, publish_corrections
from so101.sft_view import upcoming_piles

DATA, P, W = Path(os.environ['LEGO_ROOT']) / 'data', Path('/Users/matt/data/dockyard/lego-planner-takeover'), Path(__file__).parent
dest, new = DATA / 'corrections' / sys.argv[1], [P / name for name in sys.argv[2:]]
assert not dest.exists(), 'choose a new name'
out = {line.split('/')[-1].strip() for path in P.glob('other-commands/round-3-addition-*/leave-out-of-older-lists.txt') for line in path.read_text().splitlines() if line.strip()}
old, repeated = choose([DATA / 'corrections/round-2-with-C'])
left = {name for name in old if name.split('/')[1] in out}
print('older', len(old), '| to be left out', len(out), 'found', len(left), '| not found', sorted(out - {n.split('/')[1] for n in left})[:5])
older = {name: folder for name, folder in old.items() if name not in left}
key = lambda folder: (lambda d: (d['pile_sha256'], d['correction']['decision_tick'], d['motion_sha256'], json.dumps(d['command'], sort_keys=True)))(json.loads((folder / 'trajectory.json').read_text()))
seen, fresh, where, doubles = {key(f) for f in older.values()}, {}, {}, Counter()
for root in new:
    found, again = choose([root])
    doubles[root.name] += again
    for name, folder in found.items():
        if name in older or name in fresh or key(folder) in seen:
            doubles[root.name] += 1
            continue
        seen.add(key(folder))
        fresh[name], where[name] = folder, root.name
main = open_main(DATA)
report, upcoming = main.report, upcoming_piles(DATA / 'sft')
held = {report['segments'][k]['trajectory'] for k in report['validation_segments']}
names = {n.split('/')[0] for n in held} | set(report['validation_piles']) | set(upcoming)
shas = {r['pile_sha256'] for r in report['reserved_entries']} | {r['pile_sha256'] for r in report['recordings'].values() if r['trajectory'] in held} | set(report['validation_piles'].values()) | set(upcoming.values())
judged = {json.loads(l)['pile'] for f in (W / 'validation').glob('*/attempts.jsonl') for l in open(f)} | {f.name for g in ('*EVALUATION-ONLY*', 'corrections/*EVALUATION-ONLY*', 'other-commands/*EVALUATION-ONLY*') for f in P.glob(f'{g}/trajectories/pile_*')}
leak = Counter()
for name, folder in [*older.items(), *fresh.items()]:
    d = json.loads((folder / 'trajectory.json').read_text())
    if d['pile_id'] in names | judged or d['pile_sha256'] in shas or d['correction'].get('use') or 'EVALUATION' in str(folder.resolve()):
        leak[where.get(name, 'older')] += 1
print('LEAK CHECK against', len(names), 'held, validation and upcoming piles,', len(report['reserved_entries']), 'reserved entries and', len(judged), 'piles that judged weights:', 'OK, none' if not leak else f'PROBLEM {dict(leak)}')
if leak:
    raise SystemExit(1)
for name, folder in [*older.items(), *fresh.items()]:
    link = dest / 'trajectories' / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(folder.resolve())
view, skipped = publish_corrections(dest, main, newest=dict(where))
kept = {row['trajectory']: rid for rid, row in view.report['recordings'].items()}
print('used', len(kept), '| newest', sum(bool(e.get('newest')) for e in view.report['corrections'].values()), '| refused', dict(Counter(skipped.values())))
command = {name: view.report['recordings'][rid]['command'] for name, rid in kept.items()}
for group in ('older', *(r.name for r in new)):
    own = [n for n in kept if where.get(n, 'older') == group]
    print(f'  {group:36} {len(own):6} on {len({n.split("/")[0] for n in own}):4} piles', dict(Counter(command[n] for n in own)), '| repeated, left out', doubles[group])
print('view', dest / 'sft', view.revision[:12], '| turned scenes', len({e['turned'] for e in view.report['corrections'].values() if e.get('turned')}))
